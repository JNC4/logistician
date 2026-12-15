//! The search, driving one Worker directly without the thread pool. No test here depends on
//! the evaluation.
mod common;

use std::sync::atomic::AtomicBool;
use std::sync::Mutex;
use std::time::Instant;

use common::*;
use logistician::board::Position;
use logistician::limits::Limits;
use logistician::movegen;
use logistician::search::{Counter, IterationInfo, SearchContext, SearchResult, Worker};
use logistician::time::TimeManager;
use logistician::tt::TranspositionTable;
use logistician::types::*;

fn run(
    fen: &str,
    game_keys: &[u64],
    limits: Limits,
    infos: Option<&Mutex<Vec<IterationInfo>>>,
) -> SearchResult {
    logistician::init();
    let root = Position::from_fen(fen).unwrap();
    let tt = TranspositionTable::new(16);
    let stop = AtomicBool::new(false);
    let counters = [Counter::default()];
    let tm = TimeManager::unlimited(Instant::now());
    let report = |i: &IterationInfo| {
        if let Some(m) = infos {
            m.lock().unwrap().push(i.clone());
        }
    };
    let ctx = SearchContext {
        limits: &limits,
        time: &tm,
        tt: &tt,
        stop: &stop,
        counters: &counters,
        report: Some(&report),
    };
    let mut w = Worker::new(0);
    w.clear();
    w.search(&root, game_keys, &ctx)
}

fn depth(d: i32) -> Limits {
    Limits { depth: Some(d), ..Limits::default() }
}

#[test]
fn finds_mates() {
    let r = run(MATE_IN_1.0, &[], depth(5), None);
    assert!(MATE_IN_1.1.contains(&r.best_move.to_uci().as_str()), "{:?}", r.best_move);
    assert_eq!(r.score, mate_in(1));
    // Depth means less with Stockfish-style reductions: the lone reply at an expected cut
    // node is searched two plies shallower, so the mate shows from depth 9.
    let r = run(MATE_IN_2.0, &[], depth(10), None);
    assert!(MATE_IN_2.1.contains(&r.best_move.to_uci().as_str()), "{:?}", r.best_move);
    assert_eq!(r.score, mate_in(3));
}

#[test]
fn no_legal_moves_gives_no_move() {
    for fen in [CHECKMATED, STALEMATE] {
        let r = run(fen, &[], depth(4), None);
        assert_eq!(r.best_move, Move::NONE, "{fen}");
    }
}

#[test]
fn always_returns_a_legal_move() {
    let p = Position::startpos();
    let r = run(logistician::board::START_FEN, &[], Limits { nodes: Some(1), ..Limits::default() }, None);
    assert!(movegen::is_legal(&p, r.best_move));
    for fen in logistician::bench::BENCH_FENS {
        let r = run(fen, &[], depth(4), None);
        assert!(movegen::is_legal(&Position::from_fen(fen).unwrap(), r.best_move), "{fen}");
        assert_eq!(r.depth, 4, "{fen}");
    }
}

#[test]
fn fixed_nodes_is_deterministic_and_exact() {
    let fen = PERFT_CASES[1].0;
    let limits = Limits { nodes: Some(30_000), ..Limits::default() };
    let a = run(fen, &[], limits.clone(), None);
    let b = run(fen, &[], limits, None);
    assert_eq!((a.best_move, a.score, a.nodes), (b.best_move, b.score, b.nodes));
    assert!(a.nodes <= 30_000 && a.nodes > 25_000, "nodes {}", a.nodes);
}

#[test]
fn reports_each_iteration_with_a_legal_pv() {
    let infos = Mutex::new(Vec::new());
    let fen = PERFT_CASES[1].0;
    let r = run(fen, &[], depth(6), Some(&infos));
    let infos = infos.into_inner().unwrap();
    let exact: Vec<&IterationInfo> = infos.iter().filter(|i| i.bound == Bound::Exact).collect();
    assert_eq!(exact.iter().map(|i| i.depth).collect::<Vec<_>>(), (1..=6).collect::<Vec<_>>());
    let last = exact.last().unwrap();
    assert_eq!(last.pv[0], r.best_move);
    let mut p = Position::from_fen(fen).unwrap();
    for &m in &last.pv {
        assert!(movegen::is_legal(&p, m), "illegal PV move {m:?}");
        p = p.make_move(m);
    }
    assert!(infos.windows(2).all(|w| w[0].nodes <= w[1].nodes));
}

/// White's only move (a1b1) reaches a position for the third time: the score must be a draw,
/// whatever the evaluation says.
#[test]
fn repetition_with_game_history_is_a_draw() {
    logistician::init();
    let history = [
        "7k/8/8/8/8/p7/P7/1K6 b - - 7 18",
        "6k1/8/8/8/8/p7/P7/1K6 w - - 8 19",
        "6k1/8/8/8/8/p7/P7/K7 b - - 9 19",
        "7k/8/8/8/8/p7/P7/K7 w - - 10 20",
        "7k/8/8/8/8/p7/P7/1K6 b - - 11 20",
        "6k1/8/8/8/8/p7/P7/1K6 w - - 12 21",
        "6k1/8/8/8/8/p7/P7/K7 b - - 13 21",
    ];
    let keys: Vec<u64> = history.iter().map(|f| Position::from_fen(f).unwrap().key()).collect();
    let r = run("7k/8/8/8/8/p7/P7/K7 w - - 14 22", &keys, depth(8), None);
    // Draw scores carry a jitter of one unit (against three-fold blindness).
    assert_eq!(r.best_move.to_uci(), "a1b1");
    assert!((r.score - VALUE_DRAW).abs() <= 1, "{}", r.score);
}

/// White's only move reaches the 100th quiet ply without mate: a draw.
#[test]
fn fifty_move_rule_is_a_draw() {
    let r = run("7k/8/8/8/8/p7/P7/K7 w - - 99 60", &[], depth(8), None);
    assert_eq!(r.best_move.to_uci(), "a1b1");
    assert!((r.score - VALUE_DRAW).abs() <= 1, "{}", r.score);
}

/// Mate given on the 100th quiet ply is still mate: checkmate beats the 50-move rule.
#[test]
fn mate_on_the_hundredth_ply_beats_the_fifty_move_rule() {
    let r = run("6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 60", &[], depth(4), None);
    assert_eq!((r.best_move.to_uci().as_str(), r.score), ("a1a8", mate_in(1)));
}

/// Black's only move (a8b8) allows Rh8 mate: the side to move is mated in 2 plies.
#[test]
fn being_mated_is_scored_from_the_loser_s_side() {
    let r = run("k7/8/1K6/8/8/8/8/7R b - - 0 1", &[], depth(5), None);
    assert_eq!((r.best_move.to_uci().as_str(), r.score), ("a8b8", mated_in(2)));
}

/// One worker, `go nodes N`: exactly N nodes (the search cannot finish earlier here), and
/// the count is published to the worker's counter.
#[test]
fn node_limit_is_exact_and_published() {
    logistician::init();
    let root = Position::from_fen(PERFT_CASES[1].0).unwrap();
    for limit in [1, 2, 1000, 12_345] {
        let limits = Limits { nodes: Some(limit), ..Limits::default() };
        let tt = TranspositionTable::new(16);
        let stop = AtomicBool::new(false);
        let counters = [Counter::default()];
        let tm = TimeManager::unlimited(Instant::now());
        let ctx = SearchContext {
            limits: &limits,
            time: &tm,
            tt: &tt,
            stop: &stop,
            counters: &counters,
            report: None,
        };
        let mut w = Worker::new(0);
        w.clear();
        let r = w.search(&root, &[], &ctx);
        assert_eq!(r.nodes, limit);
        assert_eq!(w.nodes(), limit);
        assert_eq!(ctx.total_nodes(), limit);
        assert!(movegen::is_legal(&root, r.best_move));
        assert!(stop.load(std::sync::atomic::Ordering::Relaxed), "the main worker sets stop when done");
    }
}

/// A search that is stopped before it starts still returns a legal move.
#[test]
fn stopped_before_the_first_node_still_moves() {
    logistician::init();
    let root = Position::from_fen(PERFT_CASES[1].0).unwrap();
    let limits = Limits { infinite: true, ..Limits::default() };
    let tt = TranspositionTable::new(16);
    let stop = AtomicBool::new(true);
    let counters = [Counter::default()];
    let tm = TimeManager::unlimited(Instant::now());
    let ctx =
        SearchContext { limits: &limits, time: &tm, tt: &tt, stop: &stop, counters: &counters, report: None };
    let mut w = Worker::new(0);
    w.clear();
    let r = w.search(&root, &[], &ctx);
    assert!(movegen::is_legal(&root, r.best_move));
    assert_eq!((r.depth, r.nodes), (0, 0));
}
