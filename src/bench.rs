//! `bench`: a fixed search over fixed positions, printing total nodes and speed.
//!
//! The node count is the engine's signature, so it must be deterministic: same binary,
//! same count, every run.
//! - Threads = 1, Hash = 16 MiB unless told otherwise, no tablebases.
//! - Fresh state once at the start (as after ucinewgame); positions are searched in
//!   order, with the TT and histories carried from one to the next (as in a game).
//! - Depth limit only. Nothing may depend on the clock.
//! - The summary goes to stdout in exactly this form:
//!       ===========================
//!       Total time (ms) : 1234
//!       Nodes searched  : 5678901
//!       Nodes/second    : 4602026
//!       5678901 nodes 4602026 nps

use crate::board::Position;
use crate::clock::Instant;
use crate::limits::Limits;
use crate::threads::{SearchJob, ThreadPool};
use crate::types::{Color, Depth};

/// The bench's depth. Changing it changes the signature.
pub const BENCH_DEPTH: Depth = 17;

/// The positions searched by bench. Changing this list changes the signature.
/// The start position; the perft-suite positions (CPW "Perft Results" 2-6); one opening;
/// 37 positions from self-play games out of 8 openings; 6 hand-set endgames.
pub const BENCH_FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "rnb1kb1r/1p3pp1/p2ppn1p/8/3NPP1B/q1N5/P1PQ2PP/1R2KB1R w Kkq - 2 11",
    "rnb1k2r/1p1n1pp1/p3p2p/2b1q3/3NN3/4Q1B1/2P1B1PP/3RK2R b Kkq - 3 17",
    "r1br2k1/1pBn2p1/p1n1p2p/5p2/1q2N3/6Q1/2PRB1PP/5RK1 w - - 2 24",
    "r1bBQR2/1p4pk/p3p2p/4n2B/1q2pn2/8/2PR2PP/6K1 b - - 11 30",
    "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4",
    "r1bq1rk1/pp3ppp/n3p3/1N1n4/Qbp5/2N3P1/PP2PPBP/R1B2RK1 w - - 4 11",
    "R4rk1/pp3ppp/n7/2b5/b1p2B2/6P1/PP2PPBP/R5K1 b - - 0 17",
    "8/p4pkp/6p1/3B4/b7/4P1P1/Pr5P/R5K1 w - - 2 24",
    "6B1/p6p/6p1/1b2kp2/8/P3P1P1/5K1P/8 b - - 2 30",
    "rnbqkb1r/ppp2ppp/5n2/3Pp3/8/2N3P1/PP1PPP1P/R1BQKBNR b KQkq - 0 4",
    "r1bqr1k1/1pp1bppp/1nn5/p3p3/1P6/P1NP1NP1/4PPBP/R1BQ1RK1 w - - 0 11",
    "r1bqr1k1/1pp2ppp/1n6/1Pn1P3/p7/P1N1P1P1/5PBP/R1BQ1RK1 b - - 0 17",
    "3rrqk1/1pp2p1p/1n2nP2/1P5Q/p1b1P3/P5P1/5PBP/1RB2RK1 w - - 1 24",
    "rnbr2k1/pp3ppp/4pq2/2p5/3P4/3Q1N2/PPP2PPP/2KR1B1R w - - 2 11",
    "r5k1/pQ1b1ppp/4p3/8/3N1q2/8/PPP3PP/1K5R b - - 2 17",
    "3r2k1/1b4pp/3q1p2/8/4p3/1PQ2N2/P1P3PP/1K2R3 w - - 0 24",
    "6k1/qbQ4p/5pp1/8/1K2p2N/1P1P2P1/P6P/8 b - - 4 30",
    "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4",
    "rn2kb1r/pp1bpppp/8/3Q4/3P4/5N2/Pq1BPPPP/2R1KB1R w Kkq - 2 11",
    "4kb1r/1p1b1ppp/2n1p3/1B6/3PP3/5N2/r2B1PPP/2R2RK1 b k - 0 17",
    "r2nk2r/1p1b3p/5pp1/2bB1N2/4P3/8/3B1PPP/1R3RK1 w k - 0 24",
    "r2nkr2/4P2p/2p3pN/2b2p2/8/8/3B1PPP/1R2R1K1 b - - 0 30",
    "r1bq1rk1/2p1bppp/p4n2/np2p3/3Pp3/2P2N2/PPB2PPP/RNBQR1K1 w - - 0 11",
    "r3r1k1/5ppp/3bbn2/nppqN1B1/3Pp3/2P5/1PBN1PPP/R2QR1K1 b - - 1 17",
    "r3rk2/2q2p1p/3bbp2/np2N3/8/4R3/2BN1PPP/2RQ2K1 w - - 6 24",
    "3rr3/4kp1N/1q6/np6/2b1B3/4P3/3N1QPP/2R3K1 b - - 2 30",
    "3qrk2/5p2/5r2/1p6/2bn3Q/4PN2/2B3PP/2R3K1 w - - 0 37",
    "rn1qkbnr/pp2pppp/2p5/3p4/2P3b1/5NP1/PP1PPPBP/RNBQK2R b KQkq - 0 4",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/P1N2BP1/1P2PP1P/R1BQ1RK1 w - - 1 11",
    "r4r1k/pp2bpp1/2nnp3/8/8/P1NBB1P1/1P3P1P/3R1RK1 b - - 2 17",
    "r6k/5pp1/2p1pb2/2B5/1p6/P5P1/5P1P/3R2K1 w - - 0 24",
    "8/5p2/r1pBpbk1/6p1/1P6/3K2PP/5P2/2R5 b - - 0 30",
    "rn1qkbnr/pp2pppp/2p5/3pPb2/3P4/5N2/PPP2PPP/RNBQKB1R b KQkq - 2 4",
    "r3kb1r/pp2nppp/2n1p3/2p1Pb2/2pP4/1N2BN2/Pq2BPPP/R2Q1RK1 w kq - 0 11",
    "1k1r3r/pp2bppp/2B1p1b1/3nP1N1/3p4/1N3Q2/Pq1B1PPP/2R2RK1 b - - 0 17",
    "1kr5/p3bppp/4p3/2pnP2P/3p4/1q6/P2B1PP1/2R2RK1 w - - 0 24",
    "8/pr2bppp/8/RkpnPp1P/3p4/1P3R2/3B2P1/6K1 b - - 3 30",
    "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1",
    "8/8/8/2k5/8/8/3QK3/7r w - - 0 1",
    "8/6pk/8/8/8/8/P5K1/8 w - - 0 1",
    "8/8/8/4k3/8/8/3KP3/8 w - - 0 1",
    "8/3k4/8/2pPp3/2P1P3/3K4/8/8 b - - 0 1",
    "6k1/5p1p/6p1/8/2B5/1P3PP1/r6P/4R1K1 w - - 0 1",
];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BenchResult {
    pub nodes: u64,
    pub time_ms: u64,
    pub nps: u64,
}

/// Search every BENCH_FENS position to `depth`. `verbose` prints one line per position
/// ("Position 3/50: <fen> nodes N"); info lines from the search are never printed.
pub fn run(depth: Depth, threads: usize, hash_mb: usize, verbose: bool) -> BenchResult {
    let mut pool = ThreadPool::new(threads, hash_mb);
    pool.new_game();
    let limits = Limits { depth: Some(depth), ..Limits::default() };
    let started = Instant::now();
    let mut nodes = 0;
    for (i, fen) in BENCH_FENS.iter().enumerate() {
        let root = Position::from_fen(fen).unwrap_or_else(|e| panic!("bench position {}: {e}", i + 1));
        let game_ply =
            2 * root.fullmove_number().saturating_sub(1) + (root.side_to_move() == Color::Black) as u32;
        let job = SearchJob {
            root,
            game_keys: Vec::new(),
            limits: limits.clone(),
            move_overhead_ms: 0,
            game_ply,
            start: Instant::now(),
        };
        let result = pool.search_sync(job, None);
        nodes += result.nodes;
        if verbose {
            // stderr, so that stdout is exactly the summary (module doc).
            eprintln!("Position {}/{}: {fen} nodes {}", i + 1, BENCH_FENS.len(), result.nodes);
        }
    }
    let time_ms = started.elapsed().as_millis() as u64;
    let nps = (nodes as u128 * 1000 / time_ms.max(1) as u128) as u64;
    BenchResult { nodes, time_ms, nps }
}

/// The summary block, exactly as in the module doc.
pub fn print_summary(r: &BenchResult) {
    println!("===========================");
    println!("Total time (ms) : {}", r.time_ms);
    println!("Nodes searched  : {}", r.nodes);
    println!("Nodes/second    : {}", r.nps);
    println!("{} nodes {} nps", r.nodes, r.nps);
}
