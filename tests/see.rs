//! Static exchange evaluation: hand-checked exchanges.
//!
//! Each case states the exchange's value with P = 100, N = 375, B = 397, R = 613, Q = 1220;
//! the comment gives the line the value comes from. `see_ge` must hold at that value and
//! fail one unit above it, and the colour-flipped position must give the same value.
mod common;

use common::*;
use logistician::board::Position;
use logistician::movegen;
use logistician::search::history::{Histories, CONT_SENTINEL};
use logistician::search::movepick::MovePicker;
use logistician::search::see::{see_ge, see_value};
use logistician::types::*;

const P: Value = 100;
const N: Value = 375;
const B: Value = 397;
const R: Value = 613;
const Q: Value = 1220;

const CASES: &[(&str, &str, Value, &str)] = &[
    // Plain captures.
    ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", P, "free pawn"),
    ("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", 0, "PxP, PxP"),
    ("4k3/8/2p5/3p4/8/8/8/3RK3 w - - 0 1", "d1d5", P - R, "RxP, PxR"),
    ("4k3/8/2p5/3p4/4P3/2N5/8/4K3 w - - 0 1", "c3d5", P - N + P, "NxP, PxN, PxP"),
    ("4k3/8/4p3/3n4/8/1B6/8/4K3 w - - 0 1", "b3d5", N - B, "BxN, PxB"),
    ("4k3/8/4p3/3n4/2P5/8/8/3QK3 w - - 0 1", "c4d5", N - P + P, "PxN, PxP, QxP"),
    ("4k3/8/4p3/3n4/2P5/8/8/3QK3 w - - 0 1", "d1d5", N - Q + P, "QxN, PxQ, PxP"),
    (
        "6k1/8/2nb4/4p3/2N5/5N2/8/6K1 w - - 0 1",
        "f3e5",
        P - N,
        "two knights against knight and bishop: stop after NxN",
    ),
    // X-rays: sliders behind the capturer join in.
    ("3rk3/8/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5", P, "doubled rooks: RxP, RxR, RxR"),
    ("3rk3/8/8/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5", P - R, "single rook: RxP, RxR"),
    ("4k3/8/6p1/5n2/8/8/2B5/1Q2K3 w - - 0 1", "c2f5", N - B + P, "queen behind bishop: BxN, PxB, QxP"),
    ("4r1k1/4r3/8/4p3/8/8/4R3/4R1K1 w - - 0 1", "e2e5", P - R, "rooks against rooks: black ends it"),
    ("3rk3/8/8/3n4/8/8/3R4/3QK3 w - - 0 1", "d2d5", N, "queen behind rook: RxN, RxR, QxR"),
    ("3rk3/8/8/3n4/8/8/3Q4/3RK3 w - - 0 1", "d2d5", N - Q + R, "rook behind queen: QxN, RxQ, RxR"),
    ("3qk3/3r4/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5", P - R, "black queen behind black rook"),
    ("4k3/8/4p3/3n4/2P5/1B6/8/4K3 w - - 0 1", "c4d5", N, "bishop behind pawn: PxN, PxP, BxP"),
    // Pins.
    ("4k3/8/6p1/4n3/7N/8/4R3/K7 w - - 0 1", "h4g6", P, "defending knight pinned to its king"),
    ("4r2k/8/8/4N3/2p5/3bR3/8/4K3 w - - 0 1", "e5d3", B - N, "NxB, PxN; the knight's move pins our rook"),
    // Kings.
    ("4k3/8/8/8/8/8/3p4/4K3 w - - 0 1", "e1d2", P, "king takes a free pawn"),
    ("8/8/4k3/3p4/8/2N5/8/4K3 w - - 0 1", "c3d5", P - N, "NxP, KxN"),
    ("8/8/4k3/3p4/2P5/2N5/8/4K3 w - - 0 1", "c3d5", P, "the king cannot take a defended knight"),
    ("1r6/8/4k3/3p4/8/1BN5/8/1K6 w - - 0 1", "c3d5", P, "a pinned bishop still keeps the king out"),
    ("4k3/8/5n2/3pK3/8/2N5/8/8 w - - 0 1", "c3d5", P - N + N, "our king takes last"),
    ("3rk3/8/5n2/3pK3/8/2N5/8/8 w - - 0 1", "c3d5", P - N, "our king may not take: the rook covers d5"),
    // Promotions.
    ("8/4P3/8/8/8/8/k7/2K5 w - - 0 1", "e7e8q", Q - P, "free queen promotion"),
    ("8/4P3/8/8/8/8/k7/2K5 w - - 0 1", "e7e8n", N - P, "free knight promotion"),
    ("3r4/4P3/8/8/8/8/k7/2K5 w - - 0 1", "e7e8q", Q - P - Q, "promote, RxQ"),
    ("3r4/4P3/8/8/8/8/k7/2K5 w - - 0 1", "e7e8n", N - P - N, "underpromote, RxN"),
    ("3r4/4P3/8/8/8/8/k7/2K5 w - - 0 1", "e7d8q", R + Q - P, "capture-promotion, nothing takes back"),
    ("2rn3k/4P3/8/8/8/8/8/K2Q4 w - - 0 1", "d1d8", N, "QxN; RxQ would lose to PxR=Q"),
    ("2rn3k/4P3/8/8/8/8/8/K2Q4 w - - 0 1", "e7d8q", N + Q - P - Q + R, "PxN=Q, RxQ, QxR"),
    // En passant.
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", P, "free en passant"),
    ("4k3/2p5/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", 0, "en passant, PxP"),
    ("3rk3/8/8/3pP3/8/8/8/3RK3 w - d6 0 1", "e5d6", P, "the captured pawn's square opens the d-file"),
    ("3rk3/8/8/8/3Pp3/8/8/3RK3 b - d3 0 1", "e4d3", P, "the same for black"),
    // Quiet moves and castling.
    ("4k3/8/8/2p5/8/8/2N5/4K3 w - - 0 1", "c2d4", -N, "knight to a pawn-attacked square"),
    ("4k3/8/8/2p5/8/8/2N5/4K3 w - - 0 1", "c2a3", 0, "knight to a safe square"),
    ("4k3/8/8/2p5/8/4P3/2N5/4K3 w - - 0 1", "c2d4", -N + P, "knight lost, pawn taken back"),
    ("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", 0, "castling"),
];

fn mirror_move(mv: Move) -> Move {
    Move::new(mv.from().flip_rank(), mv.to().flip_rank(), mv.flag())
}

/// The largest t with see_ge(t), searched over a range wide enough for any exchange.
fn see_value_of(pos: &Position, mv: Move) -> Value {
    let (mut lo, mut hi) = (-4 * Q, 4 * Q);
    assert!(see_ge(pos, mv, lo) && !see_ge(pos, mv, hi + 1));
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        if see_ge(pos, mv, mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

#[test]
fn values_are_the_ones_the_cases_assume() {
    let want = [(PieceType::Pawn, P), (PieceType::Knight, N), (PieceType::Bishop, B)];
    for (pt, v) in want.into_iter().chain([(PieceType::Rook, R), (PieceType::Queen, Q)]) {
        assert_eq!(see_value(pt), v, "{pt:?}");
    }
}

#[test]
fn hand_checked_exchanges() {
    logistician::init();
    assert!(CASES.len() >= 30);
    for &(fen, uci, value, why) in CASES {
        let pos = Position::from_fen(fen).unwrap();
        let mv = movegen::parse_uci(&pos, uci).unwrap_or_else(|| panic!("{fen}: {uci} is not legal"));
        assert!(see_ge(&pos, mv, value), "{fen} {uci} ({why}): see_ge({value}) should hold");
        assert!(!see_ge(&pos, mv, value + 1), "{fen} {uci} ({why}): see_ge({}) should fail", value + 1);

        let flipped = Position::from_fen(&mirror_fen(fen)).unwrap();
        let fmv = mirror_move(mv);
        assert!(movegen::is_legal(&flipped, fmv), "{fen}: mirrored {uci} not legal");
        assert_eq!(see_value_of(&flipped, fmv), value, "{fen} {uci} ({why}) mirrored");
    }
}

#[test]
fn monotone_in_the_threshold_on_the_perft_positions() {
    logistician::init();
    let mut rng = Rng(17);
    for (fen, _) in PERFT_CASES {
        let root = Position::from_fen(fen).unwrap();
        let mut positions = vec![root];
        for _ in 0..40 {
            let p = positions[rng.below(positions.len())];
            let moves = movegen::legal_moves(&p);
            if !moves.is_empty() {
                positions.push(p.make_move(moves[rng.below(moves.len())]));
            }
        }
        for p in positions {
            for &mv in movegen::legal_moves(&p).iter() {
                let v = see_value_of(&p, mv);
                assert!(v.abs() <= Q + Q, "{} {mv}: implausible exchange value {v}", p.to_fen());
                for t in [v - 250, v - 1, v] {
                    assert!(see_ge(&p, mv, t), "{} {mv}: not monotone at {t} (value {v})", p.to_fen());
                }
                for t in [v + 1, v + 250] {
                    assert!(!see_ge(&p, mv, t), "{} {mv}: not monotone at {t} (value {v})", p.to_fen());
                }
                if mv.is_noisy() && !mv.is_promotion() {
                    // A capture never loses more than the capturer.
                    let capturer = see_value(p.moved_piece(mv).piece_type()).min(Q);
                    assert!(v >= -capturer, "{} {mv}: loses {v}", p.to_fen());
                }
            }
        }
    }
}

#[test]
fn pickers_yield_every_noisy_move_once() {
    logistician::init();
    let hist = Histories::new();
    let mut rng = Rng(1717);
    for (fen, _) in PERFT_CASES {
        let mut p = Position::from_fen(fen).unwrap();
        for _ in 0..30 {
            let legal = movegen::legal_moves(&p);
            if legal.is_empty() {
                break;
            }
            for depth in [0, 3] {
                let mut picker = MovePicker::new(&p, Move::NONE, depth, 0, [CONT_SENTINEL; 6]);
                let mut got = Vec::new();
                while let Some(mv) = picker.next(&p, &hist) {
                    got.push(mv);
                }
                let noisy: Vec<Move> = got.iter().copied().filter(|m| m.is_noisy()).collect();
                let want = legal.iter().filter(|m| m.is_noisy()).count();
                assert_eq!(noisy.len(), want, "{} depth {depth}: {got:?}", p.to_fen());
            }
            p = p.make_move(legal[rng.below(legal.len())]);
        }
    }
}
