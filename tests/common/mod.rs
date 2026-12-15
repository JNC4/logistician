//! Shared helpers for the integration tests.
#![allow(dead_code)]

/// Perft positions with verified counts: (FEN, [(depth, nodes)]), checked against
/// Stockfish's `go perft`. Sources: Chess Programming Wiki "Perft Results" (positions 1-6)
/// and a public collection of edge cases (en passant pins, castling through or into check,
/// promotions, stalemate).
pub const PERFT_CASES: &[(&str, &[(u32, u64)])] = &[
    (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        &[(1, 20), (2, 400), (3, 8902), (4, 197281), (5, 4865609), (6, 119060324)],
    ),
    // Kiwipete
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        &[(1, 48), (2, 2039), (3, 97862), (4, 4085603), (5, 193690690)],
    ),
    (
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        &[(1, 14), (2, 191), (3, 2812), (4, 43238), (5, 674624), (6, 11030083)],
    ),
    (
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        &[(1, 6), (2, 264), (3, 9467), (4, 422333), (5, 15833292)],
    ),
    (
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        &[(1, 6), (2, 264), (3, 9467), (4, 422333), (5, 15833292)],
    ),
    (
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        &[(1, 44), (2, 1486), (3, 62379), (4, 2103487), (5, 89941194)],
    ),
    (
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        &[(1, 46), (2, 2079), (3, 89890), (4, 3894594), (5, 164075551)],
    ),
    // en passant must not expose the king
    ("3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", &[(6, 1134888)]),
    ("8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1", &[(6, 1015133)]),
    // en passant capture gives check
    ("8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", &[(6, 1440467)]),
    // castling gives check
    ("5k2/8/8/8/8/8/8/4K2R w K - 0 1", &[(6, 661072)]),
    ("3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", &[(6, 803711)]),
    // castling rights lost by captures and moves
    ("r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", &[(4, 1274206)]),
    // castling prevented by attacked squares
    ("r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", &[(4, 1720476)]),
    // promote out of check
    ("2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", &[(6, 3821001)]),
    // discovered check
    ("8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1", &[(5, 1004658)]),
    // promote to give check
    ("4k3/1P6/8/8/8/8/K7/8 w - - 0 1", &[(6, 217342)]),
    // under-promote to give check
    ("8/P1k5/K7/8/8/8/8/8 w - - 0 1", &[(6, 92683)]),
    // self stalemate
    ("K1k5/8/P7/8/8/8/8/8 w - - 0 1", &[(6, 2217)]),
    // stalemate and checkmate
    ("8/k1P5/8/1K6/8/8/8/8 w - - 0 1", &[(7, 567584)]),
    // double check
    ("8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1", &[(4, 23527)]),
];

/// The FENs of PERFT_CASES.
pub fn perft_fens() -> Vec<&'static str> {
    PERFT_CASES.iter().map(|(f, _)| *f).collect()
}

/// A few positions with known search answers: (FEN, every move that mates fastest),
/// enumerated with python-chess.
pub const MATE_IN_1: (&str, &[&str]) = ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", &["a1a8"]);
pub const MATE_IN_2: (&str, &[&str]) = ("k7/8/2K5/8/8/8/8/7R w - - 0 1", &["c6b6", "c6c7"]);
pub const CHECKMATED: &str = "R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1";
pub const STALEMATE: &str = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1";

/// The colour-flipped FEN: ranks reversed, piece letters' case swapped, side to move
/// swapped, castling letters swapped (kept in KQkq order), ep rank mirrored, clocks kept.
pub fn mirror_fen(fen: &str) -> String {
    let parts: Vec<&str> = fen.split_whitespace().collect();
    let swap = |c: char| {
        if c.is_ascii_uppercase() {
            c.to_ascii_lowercase()
        } else {
            c.to_ascii_uppercase()
        }
    };
    let board: Vec<String> = parts[0].split('/').rev().map(|r| r.chars().map(swap).collect()).collect();
    let stm = if parts[1] == "w" { "b" } else { "w" };
    let castling = if parts[2] == "-" {
        "-".to_string()
    } else {
        let swapped: Vec<char> = parts[2].chars().map(swap).collect();
        "KQkq".chars().filter(|c| swapped.contains(c)).collect()
    };
    let ep = if parts[3] == "-" {
        "-".to_string()
    } else {
        let b = parts[3].as_bytes();
        format!("{}{}", b[0] as char, if b[1] == b'3' { '6' } else { '3' })
    };
    let mut out = format!("{} {} {} {}", board.join("/"), stm, castling, ep);
    for p in &parts[4..] {
        out.push(' ');
        out.push_str(p);
    }
    out
}

/// SplitMix64: a fixed-seed PRNG so every test run is the same.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in 0..n (n > 0).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Sparse random bitboard (AND of three draws).
    pub fn sparse(&mut self) -> u64 {
        self.next_u64() & self.next_u64() & self.next_u64()
    }
}
