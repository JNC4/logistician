//! Thread pool for Lazy SMP.
//!
//! The pool owns the TT and the workers. `start` returns at once; the search runs on its
//! own threads, and `on_done` (which prints `bestmove`) runs on a search thread after
//! every worker has stopped. The UCI thread keeps reading stdin meanwhile.
//!
//! Protocol of one search:
//!   1. wait for any previous search; tt.new_search(); reset counters and the stop flag;
//!      build the TimeManager from the job.
//!   2. run worker 0 (main) and workers 1..n (helpers) on the same root, each on a
//!      thread with at least 16 MiB of stack.
//!   3. when the main worker returns: set stop, join the helpers.
//!   4. if limits.infinite, wait until stop() is called before going on (UCI: no
//!      bestmove during `go infinite` until `stop`).
//!   5. take the main worker's result, with `nodes` set to the total over all workers, and
//!      call on_done(&result).
//!
//! Shape. While idle the pool holds its workers directly. `start` moves them into a new
//! driver thread, which runs worker 0 itself and the helpers on scoped threads, and hands
//! the workers back when it ends; `wait` joins the driver and takes them back. So no lock
//! is held while a search runs, and nothing can touch a worker that is searching. The
//! UCI thread shares only atomics with a running search: `stop()` sets two flags and
//! unparks the driver, and never blocks. A thread is spawned per `go` and per helper.

use std::panic;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::board::Position;
use crate::clock::Instant;
use crate::limits::Limits;
use crate::search::history::SharedHistories;
use crate::search::{Counter, IterationInfo, SearchContext, SearchResult, Worker};
use crate::time::{GameTime, TimeManager};
use crate::tt::TranspositionTable;

pub type InfoFn = Arc<dyn Fn(&IterationInfo) + Send + Sync>;
pub type DoneFn = Box<dyn FnOnce(&SearchResult) + Send>;

/// Stack of every search thread. Reserved address space, not
/// committed memory: pages are touched only as deep as the search recurses.
const STACK_BYTES: usize = 16 << 20;

/// One `go`.
#[derive(Clone)]
pub struct SearchJob {
    pub root: Position,
    /// Keys of the game's positions before root, oldest first, root excluded.
    pub game_keys: Vec<u64>,
    pub limits: Limits,
    pub move_overhead_ms: u64,
    /// Plies since the game's start position (for the time manager).
    pub game_ply: u32,
    /// When `go` was received.
    pub start: Instant,
}

/// Flags shared by the UCI thread and the running search.
#[derive(Default)]
struct Flags {
    /// The search's stop flag (SearchContext::stop): set by the main worker when its
    /// limits are reached, by the driver when the main worker returns, and by `stop()`.
    stop: AtomicBool,
    /// Set only by `stop()`. Ends the wait of step 4 in an infinite search, which the
    /// main worker's own `stop` (e.g. after reaching MAX_PLY, or with no legal move)
    /// must not end.
    stop_requested: AtomicBool,
}

pub struct ThreadPool {
    tt: Arc<TranspositionTable>,
    /// The workers while idle; empty while a search runs (the driver owns them then).
    workers: Vec<Worker>,
    /// Number of workers, also while they are away searching.
    threads: usize,
    hash_mb: usize,
    flags: Arc<Flags>,
    /// The current or last search's driver, until `wait` joins it. It returns the workers.
    driver: Option<JoinHandle<Vec<Worker>>>,
    /// What the time manager carries from move to move; reset by `new_game`.
    game_time: Arc<Mutex<GameTime>>,
}

impl ThreadPool {
    pub fn new(threads: usize, hash_mb: usize) -> ThreadPool {
        let threads = threads.max(1);
        let hash_mb = hash_mb.max(1);
        ThreadPool {
            tt: Arc::new(TranspositionTable::new(hash_mb)),
            workers: new_workers(0..threads, &SharedHistories::new(threads)),
            threads,
            hash_mb,
            flags: Arc::new(Flags::default()),
            driver: None,
            game_time: Arc::new(Mutex::new(GameTime::NEW)),
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn hash_mb(&self) -> usize {
        self.hash_mb
    }

    /// Waits for a running search first. Keeps existing workers' histories where possible.
    pub fn set_threads(&mut self, n: usize) {
        self.wait();
        let n = n.max(1);
        // The shared histories are sized by the thread count: new (cleared) tables when
        // the size changes, else the same ones for the new workers too.
        let shared = match self.workers.first() {
            Some(w) if w.hist.shared().fits(n) => Arc::clone(w.hist.shared()),
            _ => SharedHistories::new(n),
        };
        if n < self.workers.len() {
            self.workers.truncate(n);
        } else {
            let first_new = self.workers.len();
            self.workers.extend(new_workers(first_new..n, &shared));
        }
        for w in &mut self.workers {
            w.hist.share(&shared);
        }
        self.threads = n;
    }

    /// Waits first. Reallocates and clears the TT.
    pub fn set_hash(&mut self, mb: usize) {
        self.wait();
        let mb = mb.max(1);
        // The driver held the only other reference and has been joined, so get_mut
        // succeeds; the fallback only keeps this correct if that ever changes.
        match Arc::get_mut(&mut self.tt) {
            Some(tt) => tt.resize(mb),
            None => self.tt = Arc::new(TranspositionTable::new(mb)),
        }
        self.hash_mb = mb;
    }

    /// ucinewgame: waits first, clears the TT (using all threads) and every worker.
    pub fn new_game(&mut self) {
        self.wait();
        self.tt.clear(self.threads);
        for w in &mut self.workers {
            w.clear();
        }
        *self.game_time.lock().unwrap_or_else(|e| e.into_inner()) = GameTime::NEW;
    }

    /// Start a search and return at once. `on_info` gets the main worker's iterations
    /// (None = silent). `on_done` gets the final result exactly once.
    pub fn start(&mut self, job: SearchJob, on_info: Option<InfoFn>, on_done: DoneFn) {
        // Step 1, on the caller's thread: a stop() that arrives after start() returns
        // must never be undone by a reset on the driver thread.
        self.wait();
        self.tt.new_search();
        self.flags.stop.store(false, Ordering::SeqCst);
        self.flags.stop_requested.store(false, Ordering::SeqCst);
        let time = if job.limits.infinite {
            // Search until stop, whatever else came with `go infinite`.
            TimeManager::unlimited(job.start)
        } else {
            TimeManager::in_game(
                &job.limits,
                job.root.side_to_move(),
                job.game_ply,
                job.move_overhead_ms,
                job.start,
                &self.game_time,
            )
        };
        let workers = std::mem::take(&mut self.workers);
        let tt = Arc::clone(&self.tt);
        let flags = Arc::clone(&self.flags);
        let driver = thread::Builder::new()
            .name("search-0".into())
            .stack_size(STACK_BYTES)
            .spawn(move || drive(workers, &tt, &flags, &job, &time, on_info, on_done))
            .expect("cannot spawn the search thread");
        self.driver = Some(driver);
    }

    /// The browser build (wasm32) has no threads: run the whole search on the caller's
    /// thread with the pool's one worker. The same steps as `start` + `wait`.
    #[cfg(target_arch = "wasm32")]
    pub fn search_inline(&mut self, job: SearchJob, on_info: Option<InfoFn>) -> SearchResult {
        assert_eq!(self.threads, 1, "the browser build searches with one thread");
        self.tt.new_search();
        self.flags.stop.store(false, Ordering::SeqCst);
        self.flags.stop_requested.store(false, Ordering::SeqCst);
        let time = TimeManager::in_game(
            &job.limits,
            job.root.side_to_move(),
            job.game_ply,
            job.move_overhead_ms,
            job.start,
            &self.game_time,
        );
        let (tx, rx) = mpsc::channel();
        let workers = std::mem::take(&mut self.workers);
        self.workers = drive(
            workers,
            &self.tt,
            &self.flags,
            &job,
            &time,
            on_info,
            Box::new(move |r: &SearchResult| {
                let _ = tx.send(r.clone());
            }),
        );
        rx.recv().expect("the search ended without calling on_done")
    }

    /// Ask the running search to stop. Non-blocking; no-op if idle.
    pub fn stop(&self) {
        if let Some(driver) = &self.driver {
            self.flags.stop.store(true, Ordering::SeqCst);
            self.flags.stop_requested.store(true, Ordering::SeqCst);
            driver.thread().unpark();
        }
    }

    /// Block until the running search (if any) has finished and on_done has returned.
    pub fn wait(&mut self) {
        if let Err(payload) = self.join_driver() {
            // A search thread panicked: a bug. Release builds abort before getting here;
            // in tests, re-raise it on the caller's thread so the test fails instead of
            // hanging or carrying on with a broken result.
            panic::resume_unwind(payload);
        }
    }

    pub fn is_searching(&self) -> bool {
        self.driver.as_ref().is_some_and(|d| !d.is_finished())
    }

    /// start + wait; returns the result (bench, tests).
    pub fn search_sync(&mut self, job: SearchJob, on_info: Option<InfoFn>) -> SearchResult {
        let (tx, rx) = mpsc::channel();
        self.start(
            job,
            on_info,
            Box::new(move |r: &SearchResult| {
                // The receiver lives until after wait(), so this cannot fail.
                let _ = tx.send(r.clone());
            }),
        );
        self.wait();
        rx.recv().expect("the search ended without calling on_done")
    }

    /// Join the driver, if any, and take the workers back. On a panic in the search, the
    /// pool gets fresh workers (theirs were lost) and the panic payload is returned.
    fn join_driver(&mut self) -> thread::Result<()> {
        let Some(driver) = self.driver.take() else { return Ok(()) };
        match driver.join() {
            Ok(workers) => {
                debug_assert_eq!(workers.len(), self.threads);
                self.workers = workers;
                Ok(())
            }
            Err(payload) => {
                self.workers = new_workers(0..self.threads, &SharedHistories::new(self.threads));
                Err(payload)
            }
        }
    }
}

impl Drop for ThreadPool {
    /// No search thread outlives the pool: stop the search and join it.
    fn drop(&mut self) {
        self.stop();
        // Already reported by the panicking thread; re-raising here could abort.
        let _ = self.join_driver();
    }
}

/// Workers `ids` of a pool whose histories are `shared`.
fn new_workers(ids: std::ops::Range<usize>, shared: &Arc<SharedHistories>) -> Vec<Worker> {
    ids.map(|id| Worker::with_shared(id, shared)).collect()
}

/// Sets the stop flag when dropped, also while unwinding: helpers end even if the main
/// worker panics or a helper cannot be spawned, so the thread scope can join them.
struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Body of the driver thread: steps 2 to 5 of one search. Returns the workers.
fn drive(
    mut workers: Vec<Worker>,
    tt: &TranspositionTable,
    flags: &Flags,
    job: &SearchJob,
    time: &TimeManager,
    on_info: Option<InfoFn>,
    on_done: DoneFn,
) -> Vec<Worker> {
    let counters: Vec<Counter> = workers.iter().map(|_| Counter::default()).collect();
    let report = on_info.as_deref().map(|f| f as &(dyn Fn(&IterationInfo) + Sync));
    let ctx = SearchContext { limits: &job.limits, time, tt, stop: &flags.stop, counters: &counters, report };
    let (main, helpers) = workers.split_first_mut().expect("the pool has at least one worker");

    // Steps 2 and 3.
    let result = thread::scope(|s| {
        let stop_guard = StopOnDrop(&flags.stop);
        let handles: Vec<_> = helpers
            .iter_mut()
            .map(|w| {
                let ctx = &ctx;
                thread::Builder::new()
                    .name(format!("search-{}", w.id))
                    .stack_size(STACK_BYTES)
                    .spawn_scoped(s, move || w.search(&job.root, &job.game_keys, ctx).nodes)
                    .expect("cannot spawn a search thread")
            })
            .collect();
        let mut result = main.search(&job.root, &job.game_keys, &ctx);
        drop(stop_guard);
        for h in handles {
            match h.join() {
                Ok(nodes) => result.nodes += nodes,
                Err(payload) => panic::resume_unwind(payload),
            }
        }
        result
    });

    // Step 4. stop() sets the flag before unparking us, and an unpark that comes before
    // the park makes it return at once, so no stop is missed; the loop absorbs spurious
    // wake-ups.
    if job.limits.infinite {
        while !flags.stop_requested.load(Ordering::SeqCst) {
            thread::park();
        }
    }

    // Step 5. `result.nodes` is already the total: the main worker's own count plus each
    // helper's, as returned by their searches (exact, unlike the counters, which may lag
    // by up to 1024 nodes per worker).
    debug_assert!(result.nodes >= counters.iter().map(|c| c.nodes.load(Ordering::Relaxed)).sum());
    on_done(&result);
    workers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workers_share_one_set_of_histories_sized_by_the_thread_count() {
        let shares = |pool: &ThreadPool, shared: &Arc<SharedHistories>| {
            pool.workers.iter().all(|w| Arc::ptr_eq(w.hist.shared(), shared))
        };
        let mut pool = ThreadPool::new(2, 1);
        let two = Arc::clone(pool.workers[0].hist.shared());
        assert!(shares(&pool, &two) && two.fits(2) && !two.fits(1));
        pool.set_threads(2);
        assert!(shares(&pool, &two));
        pool.set_threads(1);
        let one = Arc::clone(pool.workers[0].hist.shared());
        assert!(!Arc::ptr_eq(&one, &two) && one.fits(1) && shares(&pool, &one));
    }
}
