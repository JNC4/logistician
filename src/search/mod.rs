//! Search.
//!
//! One `Worker` per thread. Worker 0 is the main worker: it alone checks time, reports
//! iterations, and sets `stop` when its limits are reached. Helpers search the same root
//! (Lazy SMP) until `stop`. Workers persist between searches (histories carry over
//! within a game) and are reset by `clear()` on ucinewgame.

mod cuckoo;
pub mod history;
pub mod movepick;
mod negamax;
pub mod see;
mod stack;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::board::Position;
use crate::limits::Limits;
use crate::movegen::{self, GenKind, MoveList, MAX_MOVES};
use crate::nnue::Nnue;
use crate::syzygy;
use crate::time::{IterationStats, TimeManager};
use crate::tt::TranspositionTable;
use crate::types::*;

use history::{Histories, SharedHistories};
use stack::{PvTable, StackEntry, STACK_SIZE};

/// Per-thread counters, padded to a cache line. Workers add to their own counter
/// (relaxed) at least every 1024 nodes and at the end of every iteration; anyone may read
/// the sum. With Threads = 1 the main worker uses its exact local count for limits.
#[derive(Default)]
#[repr(C, align(64))]
pub struct Counter {
    pub nodes: AtomicU64,
    pub tbhits: AtomicU64,
}

/// Everything shared by the workers of one search. Built by the thread pool.
pub struct SearchContext<'a> {
    pub limits: &'a Limits,
    pub time: &'a TimeManager,
    pub tt: &'a TranspositionTable,
    /// Set by the main worker when done, or by the pool on `stop`. Every worker polls it.
    pub stop: &'a AtomicBool,
    /// One per worker, index = worker id.
    pub counters: &'a [Counter],
    /// Called by the main worker after each completed iteration. None = silent (bench).
    pub report: Option<&'a (dyn Fn(&IterationInfo) + Sync)>,
}

impl SearchContext<'_> {
    pub fn total_nodes(&self) -> u64 {
        self.counters.iter().map(|c| c.nodes.load(std::sync::atomic::Ordering::Relaxed)).sum()
    }

    pub fn total_tbhits(&self) -> u64 {
        self.counters.iter().map(|c| c.tbhits.load(std::sync::atomic::Ordering::Relaxed)).sum()
    }
}

/// One completed iteration (or an aspiration fail, with bound Upper/Lower), for `info`.
#[derive(Clone, Debug, Default)]
pub struct IterationInfo {
    pub depth: Depth,
    pub seldepth: Depth,
    pub score: Value,
    pub bound: Bound,
    /// All threads.
    pub nodes: u64,
    pub time_ms: u64,
    pub hashfull: u32,
    pub tbhits: u64,
    pub pv: Vec<Move>,
}

#[derive(Clone, Debug, Default)]
pub struct SearchResult {
    /// Move::NONE only if the root has no legal move.
    pub best_move: Move,
    /// Second PV move, or NONE.
    pub ponder_move: Move,
    pub score: Value,
    /// Last completed depth (0 if none completed).
    pub depth: Depth,
    pub seldepth: Depth,
    pub pv: Vec<Move>,
    /// This worker's nodes.
    pub nodes: u64,
}

const TT_CREDIT_SLOTS: usize = 4096;
const EMPTY_TT_CREDIT: (u64, Move, Depth) = (0, Move::NONE, 0);

pub struct Worker {
    pub id: usize,
    pub nnue: Nnue,
    /// Move-ordering and correction histories.
    pub hist: Box<Histories>,
    /// Most recently credited TT fail-high in each slot for this root search.
    tt_credits: Box<[(u64, Move, Depth); TT_CREDIT_SLOTS]>,
    /// Zobrist keys of the game before the root, then of the search path (repetitions).
    pub(crate) keys: Vec<u64>,
    /// Index of the root in the key path once its first move has been made.
    root_key_index: usize,
    pub(crate) nodes: u64,
    pub(crate) seldepth: usize,
    pub(crate) tbhits: u64,
    /// Per-ply facts of the current line, indexed by ply. A fixed length, so that indices
    /// the compiler can bound need no bounds check.
    pub(crate) stack: Box<[StackEntry; STACK_SIZE]>,
    pub(crate) pv: PvTable,
    /// The search must unwind: stop flag seen, or a node or time limit reached.
    pub(crate) stopped: bool,
    /// Null moves are off below this ply (a null-move verification search runs).
    pub(crate) nmp_min_ply: usize,
    /// Depth of the current iteration.
    pub(crate) root_depth: Depth,
    /// The previous iteration's principal variation.
    pub(crate) last_pv: Vec<Move>,
    /// The previous score looks like a mate in reach: search for it.
    pub(crate) seek_mate: bool,
    /// With one worker, the node limit, checked before every make (else u64::MAX).
    pub(crate) exact_node_limit: u64,
    /// The time manager has limits (only then does the main worker look at the clock).
    timed: bool,
    /// Iterations started while the time manager said not to deepen (Stockfish's
    /// searchAgainCounter): each four lower the aspiration search's depth by three.
    search_again: Depth,
    root: RootState,
}

/// Root bookkeeping for the current iteration (results, stats for the time manager).
struct RootState {
    /// Every legal move at the root.
    moves: MoveList,
    /// Nodes spent below each of `moves` in this iteration (same index).
    nodes: Box<[u64]>,
    /// Node count when this iteration started.
    iteration_start: u64,
    /// Best root move so far in this iteration. Starts as the previous iteration's best
    /// (NONE at depth 1) and is searched first at the root, also after an aspiration
    /// fail high made another move best.
    best: Move,
    previous_best: Move,
    provisional: Option<RootChoice>,
    best_changes: u32,
    /// Aspiration fail-lows in this iteration (for the time manager).
    fail_lows: u32,
    /// Per root move (same index as `moves`), over the whole search: nodes spent, and
    /// moving averages of its score and of its signed squared score.
    effort: Box<[u64]>,
    average: Box<[Value]>,
    mean_squared: Box<[i64]>,
}

/// A finished root child, retained across aspiration retries at this depth.
struct RootChoice {
    mv: Move,
    score: Value,
    bound: Bound,
    depth: Depth,
    seldepth: Depth,
    pv: Vec<Move>,
}

/// Worker 0 checks time and limits, reports, and sets `stop`.
pub const MAIN_WORKER: usize = 0;

/// Deepest iteration: the search stops descending at ply MAX_PLY - 1.
const MAX_SEARCH_DEPTH: Depth = MAX_PLY as Depth - 1;

/// How often (in nodes) a worker publishes its count and the main worker checks the
/// clock and the shared node limit.
pub(crate) const POLL_NODES: u64 = 1024;

/// No score average yet.
const NO_AVERAGE: Value = -VALUE_INFINITE;

/// Aspiration fails are reported (bound Upper/Lower) only this long into a search.
const FAIL_REPORT_AFTER_MS: u64 = 2000;

impl Worker {
    /// A worker with histories of its own.
    pub fn new(id: usize) -> Worker {
        Self::with_shared(id, &SharedHistories::new(1))
    }

    /// A worker of a pool whose workers share `shared`'s histories.
    pub fn with_shared(id: usize, shared: &std::sync::Arc<SharedHistories>) -> Worker {
        cuckoo::init();
        Worker {
            id,
            nnue: Nnue::new(),
            hist: Histories::with_shared(std::sync::Arc::clone(shared)),
            tt_credits: vec![EMPTY_TT_CREDIT; TT_CREDIT_SLOTS].into_boxed_slice().try_into().unwrap(),
            keys: Vec::with_capacity(1024),
            root_key_index: 0,
            nodes: 0,
            seldepth: 0,
            tbhits: 0,
            stack: vec![StackEntry::EMPTY; STACK_SIZE].into_boxed_slice().try_into().unwrap(),
            pv: PvTable::new(),
            stopped: false,
            nmp_min_ply: 0,
            root_depth: 0,
            last_pv: Vec::new(),
            seek_mate: false,
            exact_node_limit: u64::MAX,
            timed: false,
            search_again: 0,
            root: RootState {
                moves: MoveList::new(),
                nodes: vec![0; MAX_MOVES].into_boxed_slice(),
                iteration_start: 0,
                best: Move::NONE,
                previous_best: Move::NONE,
                provisional: None,
                best_changes: 0,
                fail_lows: 0,
                effort: vec![0; MAX_MOVES].into_boxed_slice(),
                average: vec![NO_AVERAGE; MAX_MOVES].into_boxed_slice(),
                mean_squared: vec![0; MAX_MOVES].into_boxed_slice(),
            },
        }
    }

    /// New game: clear histories and any other per-game state.
    pub fn clear(&mut self) {
        self.hist.clear();
    }

    /// Iterative deepening from `root` under `ctx`. `game_keys` = keys of the positions
    /// before `root` in the game, oldest first, root excluded.
    ///
    /// Guarantees: returns a legal best move whenever one exists, even if stopped at once
    /// (`go nodes 1`); with Threads = 1 the result and node count are a pure function of
    /// (root, game_keys, limits without time, TT and history contents).
    pub fn search(&mut self, root: &Position, game_keys: &[u64], ctx: &SearchContext) -> SearchResult {
        let result = self.iterative_deepening(root, game_keys, ctx);
        self.publish(ctx);
        if self.id == MAIN_WORKER {
            ctx.stop.store(true, Ordering::Relaxed);
        }
        result
    }

    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    fn iterative_deepening(
        &mut self,
        root: &Position,
        game_keys: &[u64],
        ctx: &SearchContext,
    ) -> SearchResult {
        self.begin(root, game_keys, ctx);
        let main = self.id == MAIN_WORKER;

        if self.root.moves.is_empty() {
            let score = if root.in_check() { mated_in(0) } else { VALUE_DRAW };
            return SearchResult { score, nodes: self.nodes, ..SearchResult::default() };
        }
        if main {
            if let Some(result) = self.root_tablebase(root, ctx) {
                return result;
            }
        }

        // Until an iteration completes: the first legal move.
        let first = self.root.moves[0];
        let mut best = SearchResult { best_move: first, pv: vec![first], ..SearchResult::default() };
        let max_depth = match ctx.limits.depth {
            Some(d) if main => d.clamp(1, MAX_SEARCH_DEPTH),
            _ => MAX_SEARCH_DEPTH,
        };

        for depth in 1..=max_depth {
            if !ctx.time.increase_depth() {
                self.search_again += 1;
            }
            self.begin_iteration(if best.depth > 0 { best.best_move } else { Move::NONE });
            self.root_depth = depth;
            let threshold = (750 + 220_000 / (depth * depth)) * 92 / 100;
            self.seek_mate = best.depth > 0 && best.score.abs() >= threshold;
            self.last_pv.clear();
            if best.depth > 0 {
                self.last_pv.extend_from_slice(&best.pv);
            }
            let score = self.aspiration(ctx, root, depth, best.score, &best.pv);

            if self.stopped {
                if let Some(choice) = self.root.provisional.take() {
                    debug_assert_eq!(choice.depth, depth);
                    best.best_move = choice.mv;
                    best.score = choice.score;
                    best.ponder_move = choice.pv.get(1).copied().unwrap_or(Move::NONE);
                    best.pv = choice.pv;
                    best.seldepth = choice.seldepth;
                }
                break;
            }

            let pv = self.pv.line(0);
            debug_assert!(!pv.is_empty(), "a completed iteration has a PV");
            if let Some(&mv) = pv.first() {
                best.best_move = mv;
                best.ponder_move = pv.get(1).copied().unwrap_or(Move::NONE);
                best.pv = pv.to_vec();
            }
            best.score = score;
            best.depth = depth;
            best.seldepth = self.seldepth as Depth;
            self.publish(ctx);

            if main {
                self.report(ctx, depth, score, Bound::Exact, &best.pv);
                if self.iteration_ends_search(ctx, &best) {
                    break;
                }
            }
        }

        best.nodes = self.nodes;
        if main {
            if best.depth > 0 {
                let average = self
                    .root_move_index(best.best_move)
                    .map(|i| self.root.average[i])
                    .filter(|&a| a != NO_AVERAGE);
                ctx.time.end_search(best.score, average);
            }
        }
        best
    }

    /// Reset the per-search state.
    fn begin(&mut self, root: &Position, game_keys: &[u64], ctx: &SearchContext) {
        self.nodes = 0;
        self.tbhits = 0;
        self.seldepth = 0;
        self.stopped = false;
        let single = ctx.counters.len() == 1 && self.id == MAIN_WORKER;
        self.exact_node_limit = match ctx.limits.nodes {
            Some(n) if single => n,
            _ => u64::MAX,
        };
        self.timed = ctx.time.soft_limit_ms().is_some() || ctx.time.hard_limit_ms().is_some();
        self.search_again = 0;

        self.keys.clear();
        self.keys.reserve(game_keys.len() + STACK_SIZE);
        self.keys.extend_from_slice(game_keys);
        self.root_key_index = game_keys.len();
        self.tt_credits.fill(EMPTY_TT_CREDIT);
        self.stack.fill(StackEntry::EMPTY);
        self.pv.clear(0);
        self.nmp_min_ply = 0;
        self.root.effort.fill(0);
        self.root.average.fill(NO_AVERAGE);
        self.root.mean_squared.fill(0);
        self.hist.new_search();
        self.nnue.reset(root);

        self.root.moves.clear();
        movegen::generate(root, GenKind::All, &mut self.root.moves);
        self.publish(ctx);
    }

    fn begin_iteration(&mut self, previous_best: Move) {
        self.seldepth = 0;
        self.root.iteration_start = self.nodes;
        self.root.nodes.fill(0);
        self.root.best = previous_best;
        self.root.previous_best = previous_best;
        self.root.provisional = None;
        self.root.best_changes = 0;
        self.root.fail_lows = 0;
    }

    /// One root search at `depth` inside an aspiration window around the best root
    /// move's score average, widened by 49/128 per fail; a fail high retries one ply
    /// shallower per fail within this iteration.
    /// Returns the exact score, or anything if the search was stopped.
    fn aspiration(
        &mut self,
        ctx: &SearchContext,
        root: &Position,
        depth: Depth,
        _prev_score: Value,
        prev_pv: &[Move],
    ) -> Value {
        let index = self.root_move_index(self.root.best);
        let (average, mean_squared) = match index {
            Some(i) if self.root.average[i] != NO_AVERAGE => {
                (self.root.average[i], self.root.mean_squared[i])
            }
            _ => (NO_AVERAGE, 0),
        };
        let mut delta = 5 + (self.id % 8) as Value + (mean_squared.unsigned_abs() / 10_278) as Value;
        let (mut alpha, mut beta) = if average == NO_AVERAGE {
            (-VALUE_INFINITE, VALUE_INFINITE)
        } else {
            ((average - delta).max(-VALUE_INFINITE), (average + delta).min(VALUE_INFINITE))
        };
        let mut failed_high = 0;

        loop {
            let adjusted = (depth - failed_high - 3 * (self.search_again + 1) / 4).max(1);
            let score = self.negamax::<true>(ctx, root, 0, adjusted, alpha, beta, false);
            if self.stopped {
                return score;
            }
            let bound = if score <= alpha {
                Bound::Upper
            } else if score >= beta {
                Bound::Lower
            } else {
                break score;
            };
            self.report_fail(ctx, depth, score, bound, prev_pv);
            if bound == Bound::Upper {
                self.root.fail_lows += 1;
                beta = alpha;
                alpha = (score - delta).max(-VALUE_INFINITE);
                failed_high = 0;
            } else {
                alpha = (beta - delta).max(alpha);
                beta = (score + delta).min(VALUE_INFINITE);
                failed_high += 1;
            }
            delta += 49 * delta / 128;
            if alpha >= beta {
                alpha = -VALUE_INFINITE;
                beta = VALUE_INFINITE;
            }
        }
    }

    /// Main worker, after a completed iteration: has a node or time limit been reached?
    fn iteration_ends_search(&self, ctx: &SearchContext, best: &SearchResult) -> bool {
        if let Some(limit) = ctx.limits.nodes {
            if ctx.total_nodes() >= limit {
                return true;
            }
        }
        let iteration_nodes = self.nodes - self.root.iteration_start;
        let index = self.root_move_index(best.best_move);
        let best_nodes = index.map_or(0, |i| self.root.nodes[i]);
        let best_effort = index.map_or(0, |i| self.root.effort[i]);
        let stats = IterationStats {
            depth: best.depth,
            score: best.score,
            best_move: best.best_move,
            best_move_changes: self.root.best_changes,
            best_move_node_fraction: if iteration_nodes > 0 {
                best_nodes as f64 / iteration_nodes as f64
            } else {
                0.0
            },
            best_move_effort: if self.nodes > 0 { best_effort as f64 / self.nodes as f64 } else { 0.0 },
            root_fail_lows: self.root.fail_lows,
            root_moves: self.root.moves.len() as u32,
        };
        // Called without limits too: the time manager keeps its stop-rule state (`scale`)
        // current in every search; without a time limit it never stops one.
        ctx.time.stop_after_iteration(&stats) && self.timed
    }

    /// Main worker: a tablebase root position is answered from the tables, unsearched.
    fn root_tablebase(&mut self, root: &Position, ctx: &SearchContext) -> Option<SearchResult> {
        if root.piece_count() > syzygy::max_pieces() {
            return None;
        }
        let (mv, wdl) = syzygy::probe_root(root)?;
        if !self.root.moves.contains(mv) {
            return None;
        }
        self.tbhits += 1;
        let score = match wdl {
            syzygy::Wdl::Win => VALUE_TB_WIN,
            syzygy::Wdl::Loss => -VALUE_TB_WIN,
            syzygy::Wdl::Draw => VALUE_DRAW,
            syzygy::Wdl::CursedWin => VALUE_DRAW + 1,
            syzygy::Wdl::BlessedLoss => VALUE_DRAW - 1,
        };
        let result = SearchResult {
            best_move: mv,
            score,
            depth: 1,
            pv: vec![mv],
            nodes: self.nodes,
            ..SearchResult::default()
        };
        self.publish(ctx);
        self.report(ctx, 1, score, Bound::Exact, &result.pv);
        Some(result)
    }

    /// Store this worker's counts where the pool and the main worker can read them.
    fn publish(&self, ctx: &SearchContext) {
        let counter = &ctx.counters[self.id];
        counter.nodes.store(self.nodes, Ordering::Relaxed);
        counter.tbhits.store(self.tbhits, Ordering::Relaxed);
    }

    /// Every POLL_NODES nodes: publish, and (main worker) check the clock and the node
    /// limit shared by several workers. Sets `stopped` and the stop flag when done.
    pub(crate) fn poll(&mut self, ctx: &SearchContext) {
        self.publish(ctx);
        if self.id != MAIN_WORKER {
            return;
        }
        let out_of_time = self.timed && ctx.time.stop_now();
        let out_of_nodes = self.exact_node_limit == u64::MAX
            && ctx.limits.nodes.is_some_and(|limit| ctx.total_nodes() >= limit);
        if out_of_time || out_of_nodes {
            self.stopped = true;
            ctx.stop.store(true, Ordering::Relaxed);
        }
    }

    fn report(&self, ctx: &SearchContext, depth: Depth, score: Value, bound: Bound, pv: &[Move]) {
        let Some(report) = ctx.report else { return };
        report(&IterationInfo {
            depth,
            seldepth: self.seldepth as Depth,
            score,
            bound,
            nodes: ctx.total_nodes(),
            time_ms: ctx.time.elapsed_ms(),
            hashfull: ctx.tt.hashfull(),
            tbhits: ctx.total_tbhits(),
            pv: pv.to_vec(),
        });
    }

    /// An aspiration fail, reported only in long searches. A fail high shows the move
    /// that failed high; a fail low the previous iteration's line.
    fn report_fail(&self, ctx: &SearchContext, depth: Depth, score: Value, bound: Bound, prev_pv: &[Move]) {
        if self.id != MAIN_WORKER || ctx.report.is_none() || ctx.time.elapsed_ms() < FAIL_REPORT_AFTER_MS {
            return;
        }
        self.publish(ctx);
        let line = self.pv.line(0);
        let pv = if bound == Bound::Lower && !line.is_empty() { line } else { prev_pv };
        self.report(ctx, depth, score, bound, pv);
    }

    fn root_move_index(&self, mv: Move) -> Option<usize> {
        self.root.moves.iter().position(|&m| m == mv)
    }

    /// Root only: `mv` was searched with `nodes` nodes and scored `value` (any bound).
    /// Updates its moving averages, weighted by this search's share of its effort.
    pub(crate) fn update_root_move_stats(&mut self, mv: Move, value: Value, nodes: u64) {
        let Some(i) = self.root_move_index(mv) else { return };
        self.root.effort[i] += nodes;
        let n = nodes;
        let e_prev = (self.root.effort[i] - n).max(1);
        let w = ((32 * n * 2) / (n * 2 + 3 * e_prev).max(1)).clamp(12, 24) as i64;
        let w_mss = w.min(16);
        let v = i64::from(value);
        let v2 = v * v.abs();
        if self.root.average[i] == NO_AVERAGE {
            self.root.average[i] = value;
            self.root.mean_squared[i] = v2;
        } else {
            self.root.average[i] = ((v * w + i64::from(self.root.average[i]) * (32 - w)) / 32) as Value;
            self.root.mean_squared[i] = (v2 * w_mss + self.root.mean_squared[i] * (32 - w_mss)) / 32;
        }
    }

    /// Root only: account the nodes just spent below `mv`.
    pub(crate) fn add_root_move_nodes(&mut self, mv: Move, nodes: u64) {
        if let Some(i) = self.root_move_index(mv) {
            self.root.nodes[i] += nodes;
        }
    }

    /// Root only: `mv` raised alpha with `score`.
    fn on_new_root_best(&mut self, mv: Move, score: Value, beta: Value, depth: Depth) {
        let bound = if score >= beta { Bound::Lower } else { Bound::Exact };
        // The first move in a retry gets no new comparison. Refresh its snapshot
        // only if its completed search is consistent with the saved bound.
        let retain = self
            .root
            .provisional
            .as_ref()
            .is_some_and(|old| old.mv == mv && old.bound == Bound::Lower && score >= old.score);
        if mv != self.root.previous_best && (mv != self.root.best || retain) {
            self.root.provisional = Some(RootChoice {
                mv,
                score,
                bound,
                depth,
                seldepth: self.seldepth as Depth,
                pv: self.pv.line(0).to_vec(),
            });
        } else {
            self.root.provisional = None;
        }

        if mv != self.root.best {
            if self.root.best.is_some() {
                self.root.best_changes += 1;
            }
            self.root.best = mv;
        }
    }
}
