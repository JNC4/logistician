//! The thread pool and the search protocol. Uses up to 4 search threads briefly; fine on
//! one core.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use logistician::board::Position;
use logistician::limits::Limits;
use logistician::movegen;
use logistician::search::SearchResult;
use logistician::threads::{DoneFn, SearchJob, ThreadPool};
use logistician::types::Move;

const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
/// Black to move, stalemated: no legal move.
const STALEMATE: &str = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1";

fn job(fen: &str, limits: Limits) -> SearchJob {
    SearchJob {
        root: Position::from_fen(fen).unwrap(),
        game_keys: vec![],
        limits,
        move_overhead_ms: 10,
        game_ply: 0,
        start: Instant::now(),
    }
}

#[test]
fn multi_thread_search_returns_legal_move() {
    logistician::init();
    let mut pool = ThreadPool::new(4, 16);
    let r = pool.search_sync(job(KIWIPETE, Limits { depth: Some(7), ..Limits::default() }), None);
    assert!(movegen::is_legal(&Position::from_fen(KIWIPETE).unwrap(), r.best_move));
    assert!(r.depth >= 7);
}

#[test]
fn node_limit_counts_all_threads() {
    logistician::init();
    let mut pool = ThreadPool::new(2, 16);
    let infos = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&infos);
    let on_info: logistician::threads::InfoFn = Arc::new(move |i| sink.lock().unwrap().push(i.nodes));
    let r =
        pool.search_sync(job(KIWIPETE, Limits { nodes: Some(200_000), ..Limits::default() }), Some(on_info));
    assert!(r.best_move.is_some());
    let last = *infos.lock().unwrap().last().unwrap();
    assert!(last <= 200_000 + 50_000, "reported {last} nodes for a 200k limit");
}

#[test]
fn infinite_waits_for_stop_and_reports_once() {
    logistician::init();
    let mut pool = ThreadPool::new(2, 16);
    let done = Arc::new(AtomicUsize::new(0));
    let result: Arc<Mutex<Option<SearchResult>>> = Arc::new(Mutex::new(None));
    let (d, r) = (Arc::clone(&done), Arc::clone(&result));
    pool.start(
        job(KIWIPETE, Limits { infinite: true, ..Limits::default() }),
        None,
        Box::new(move |res| {
            d.fetch_add(1, Ordering::SeqCst);
            *r.lock().unwrap() = Some(res.clone());
        }),
    );
    std::thread::sleep(Duration::from_millis(200));
    assert!(pool.is_searching());
    assert_eq!(done.load(Ordering::SeqCst), 0, "bestmove before stop in infinite mode");
    let t = Instant::now();
    pool.stop();
    pool.wait();
    assert!(t.elapsed() < Duration::from_millis(500), "stop took {:?}", t.elapsed());
    assert_eq!(done.load(Ordering::SeqCst), 1);
    assert!(result.lock().unwrap().as_ref().unwrap().best_move.is_some());
    assert!(!pool.is_searching());
}

#[test]
fn options_between_searches() {
    logistician::init();
    let mut pool = ThreadPool::new(1, 16);
    pool.set_threads(3);
    pool.set_hash(32);
    assert_eq!((pool.threads(), pool.hash_mb()), (3, 32));
    pool.new_game();
    let r = pool.search_sync(job(KIWIPETE, Limits { depth: Some(5), ..Limits::default() }), None);
    assert!(r.best_move.is_some());
    pool.set_threads(1);
    let r = pool.search_sync(job(KIWIPETE, Limits { movetime: Some(100), ..Limits::default() }), None);
    assert!(r.best_move.is_some());
}

#[test]
fn one_thread_fixed_nodes_is_deterministic() {
    logistician::init();
    let limits = Limits { nodes: Some(50_000), ..Limits::default() };
    let mut a = ThreadPool::new(1, 16);
    let mut b = ThreadPool::new(1, 16);
    let ra = a.search_sync(job(KIWIPETE, limits.clone()), None);
    let rb = b.search_sync(job(KIWIPETE, limits), None);
    assert_eq!((ra.best_move, ra.score, ra.nodes), (rb.best_move, rb.score, rb.nodes));
}

// The edges of the search protocol.

/// An on_done that counts its calls, keeps the result, and fails the test if it runs on
/// the thread that started the search (it must run on a search thread).
fn counting_done() -> (Arc<AtomicUsize>, Arc<Mutex<Option<SearchResult>>>, DoneFn) {
    let caller = std::thread::current().id();
    let done = Arc::new(AtomicUsize::new(0));
    let result = Arc::new(Mutex::new(None));
    let (d, r) = (Arc::clone(&done), Arc::clone(&result));
    let on_done: DoneFn = Box::new(move |res: &SearchResult| {
        assert_ne!(std::thread::current().id(), caller, "on_done ran on the caller's thread");
        d.fetch_add(1, Ordering::SeqCst);
        *r.lock().unwrap() = Some(res.clone());
    });
    (done, result, on_done)
}

/// Far above any case's normal run time, even on a loaded machine: it only turns a hang
/// (a lost stop) into a failure. The timing checks are the asserts inside the cases.
const HANG_LIMIT: Duration = Duration::from_secs(300);

/// Runs `f` on its own thread and fails if it does not finish within `limit`, so a lost
/// stop shows as a failure, not as a hung test.
fn within<T: Send + 'static>(limit: Duration, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(limit) {
        Ok(v) => v,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("still running after {limit:?}: a stop was lost"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("failed (see the panic above)"),
    }
}

#[test]
fn stop_right_after_start_is_never_lost() {
    within(HANG_LIMIT, || {
        logistician::init();
        let root = Position::from_fen(KIWIPETE).unwrap();
        for threads in [1, 4] {
            let mut pool = ThreadPool::new(threads, 16);
            for _ in 0..20 {
                let (done, result, on_done) = counting_done();
                pool.start(job(KIWIPETE, Limits { infinite: true, ..Limits::default() }), None, on_done);
                pool.stop();
                pool.wait();
                assert_eq!(done.load(Ordering::SeqCst), 1);
                assert!(movegen::is_legal(&root, result.lock().unwrap().as_ref().unwrap().best_move));
                assert!(!pool.is_searching());
            }
        }
    });
}

#[test]
fn infinite_without_legal_moves_still_waits_for_stop() {
    // The main worker returns at once here; bestmove must still wait for stop.
    within(HANG_LIMIT, || {
        logistician::init();
        let mut pool = ThreadPool::new(2, 16);
        let (done, result, on_done) = counting_done();
        pool.start(job(STALEMATE, Limits { infinite: true, ..Limits::default() }), None, on_done);
        std::thread::sleep(Duration::from_millis(200));
        assert!(pool.is_searching());
        assert_eq!(done.load(Ordering::SeqCst), 0, "bestmove before stop in infinite mode");
        pool.stop();
        pool.wait();
        assert_eq!(done.load(Ordering::SeqCst), 1);
        assert_eq!(result.lock().unwrap().as_ref().unwrap().best_move, Move::NONE);
    });
}

#[test]
fn stop_while_idle_does_not_cut_the_next_search() {
    within(HANG_LIMIT, || {
        logistician::init();
        let mut pool = ThreadPool::new(2, 16);
        pool.stop();
        let r = pool.search_sync(job(KIWIPETE, Limits { depth: Some(5), ..Limits::default() }), None);
        assert!(r.depth >= 5, "stopped at depth {}", r.depth);
        pool.stop();
        let r = pool.search_sync(job(KIWIPETE, Limits { depth: Some(5), ..Limits::default() }), None);
        assert!(r.depth >= 5, "a stale stop cut the next search at depth {}", r.depth);
    });
}

#[test]
fn start_waits_for_the_previous_search() {
    within(HANG_LIMIT, || {
        logistician::init();
        let mut pool = ThreadPool::new(2, 16);
        let (first, _, on_done) = counting_done();
        pool.start(job(KIWIPETE, Limits { movetime: Some(200), ..Limits::default() }), None, on_done);
        let (second, result, on_done) = counting_done();
        pool.start(job(KIWIPETE, Limits { depth: Some(3), ..Limits::default() }), None, on_done);
        assert_eq!(first.load(Ordering::SeqCst), 1, "a new search started before the last one ended");
        pool.wait();
        assert_eq!((first.load(Ordering::SeqCst), second.load(Ordering::SeqCst)), (1, 1));
        assert!(result.lock().unwrap().as_ref().unwrap().depth >= 3);
    });
}

#[test]
fn result_nodes_cover_every_worker() {
    logistician::init();
    let mut pool = ThreadPool::new(4, 16);
    let infos = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&infos);
    let on_info: logistician::threads::InfoFn = Arc::new(move |i| sink.lock().unwrap().push(i.nodes));
    let r = pool.search_sync(job(KIWIPETE, Limits { depth: Some(6), ..Limits::default() }), Some(on_info));
    // Reports sum the workers' published counters; the result sums their exact counts.
    let last = *infos.lock().unwrap().last().unwrap();
    assert!(r.nodes >= last, "result {} nodes < last report {last}", r.nodes);
}

#[test]
fn dropping_the_pool_ends_its_search() {
    within(HANG_LIMIT, || {
        logistician::init();
        let (done, _, on_done) = counting_done();
        let mut pool = ThreadPool::new(4, 16);
        pool.start(job(KIWIPETE, Limits { infinite: true, ..Limits::default() }), None, on_done);
        std::thread::sleep(Duration::from_millis(100));
        let t = Instant::now();
        drop(pool);
        assert!(t.elapsed() < Duration::from_millis(500), "drop took {:?}", t.elapsed());
        assert_eq!(done.load(Ordering::SeqCst), 1);
    });
}
