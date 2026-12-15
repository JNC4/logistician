//! Position: Zobrist keys, FEN, make_move and invariants.
mod common;

use common::*;
use logistician::board::zobrist::KEYS;
use logistician::board::Position;
use logistician::types::*;

#[test]
fn zobrist_reference_values() {
    assert_eq!(KEYS.piece_square[0][0], 0x9AD6_F549_5199_A75C);
    assert_eq!(KEYS.piece_square[11][63], 0xF5C8_4B27_DE8A_01F8);
    assert_eq!(KEYS.side, 0x0CA6_0764_DC19_2954);
    assert_eq!(KEYS.castling[0], 0);
    assert_eq!(KEYS.castling[15], 0x7703_4D24_EDDA_4367);
    assert_eq!(KEYS.ep_file[7], 0x5051_6788_9691_BC6D);
}

#[test]
fn startpos_key() {
    logistician::init();
    let p = Position::startpos();
    assert_eq!(p.key(), 0x518B_2CEA_78E3_0FE9);
    assert_eq!(p.compute_keys().0, p.key());
    p.validate().unwrap();
}

#[test]
fn fen_roundtrip() {
    logistician::init();
    for fen in perft_fens().into_iter().chain(logistician::bench::BENCH_FENS.iter().copied()) {
        let p = Position::from_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e}"));
        assert_eq!(p.to_fen(), fen);
        p.validate().unwrap_or_else(|e| panic!("{fen}: {e}"));
    }
    // 4-field FEN gets default clocks.
    let p = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - -").unwrap();
    assert_eq!(p.to_fen(), "4k3/8/8/8/8/8/8/4K3 w - - 0 1");
}

#[test]
fn ep_square_rule() {
    logistician::init();
    // No white pawn attacks e6: the ep square is dropped.
    let p = Position::from_fen("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2").unwrap();
    assert_eq!(p.ep_square(), None);
    assert_eq!(p.to_fen(), "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
    // e5 attacks f6: kept.
    let p = Position::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3").unwrap();
    assert_eq!(p.ep_square(), Some(Square::F6));
}

#[test]
fn bad_fens_rejected_and_castling_repaired() {
    logistician::init();
    for bad in [
        "",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1",
        "rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKKNR w KQkq - 0 1",
        "P3k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/4R1K1 w - - 0 1",
        "8/8/8/8/8/8/8/KR5k w - - 0 1",
    ] {
        assert!(Position::from_fen(bad).is_err(), "accepted: {bad:?}");
    }
    let p = Position::from_fen("r3k2r/8/8/8/8/8/8/4K3 w KQkq - 0 1").unwrap();
    assert_eq!(p.castling(), CastlingRights(CastlingRights::BLACK_KING | CastlingRights::BLACK_QUEEN));
}

/// (FEN before, move, FEN after) with FENs from python-chess.
const MOVES: &[(&str, u8, u8, u16, &str)] = &[
    (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        12,
        28,
        Move::DOUBLE_PUSH,
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    ),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        4,
        6,
        Move::CASTLE_KING,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R4RK1 b kq - 1 1",
    ),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        4,
        2,
        Move::CASTLE_QUEEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/2KR3R b kq - 1 1",
    ),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        36,
        53,
        Move::CAPTURE,
        "r3k2r/p1ppqNb1/bn2pnp1/3P4/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    ),
    (
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        36,
        45,
        Move::EN_PASSANT,
        "rnbqkbnr/ppp1p1pp/5P2/3p4/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3",
    ),
    ("8/P6k/8/8/8/8/8/K7 w - - 0 1", 48, 56, Move::PROMO_QUEEN, "Q7/7k/8/8/8/8/8/K7 b - - 0 1"),
    ("1r5k/P7/8/8/8/8/8/K7 w - - 0 1", 48, 57, Move::PROMO_CAPTURE_KNIGHT, "1N5k/8/8/8/8/8/8/K7 b - - 0 1"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 0, 56, Move::CAPTURE, "R3k2r/8/8/8/8/8/8/4K2R b Kk - 0 1"),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        8,
        24,
        Move::DOUBLE_PUSH,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/Pp2P3/2N2Q1p/1PPBBPPP/R3K2R b KQkq a3 0 1",
    ),
];

#[test]
fn make_move_hand_cases() {
    logistician::init();
    for &(before, from, to, flag, after) in MOVES {
        let p = Position::from_fen(before).unwrap();
        let m = Move::new(Square::from_index(from as usize), Square::from_index(to as usize), flag);
        let c = p.make_move(m);
        assert_eq!(c.to_fen(), after, "{before} {m}");
        c.validate().unwrap_or_else(|e| panic!("{before} {m}: {e}"));
        assert_eq!(c, Position::from_fen(after).unwrap(), "{before} {m}: state differs from parsed FEN");
    }
}

#[test]
fn null_move_and_checkers() {
    logistician::init();
    let p = Position::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3").unwrap();
    let n = p.make_null();
    assert_eq!(n.side_to_move(), Color::Black);
    assert_eq!(n.ep_square(), None);
    n.validate().unwrap();
    let p = Position::from_fen("4k3/8/8/8/8/8/8/4R1K1 b - - 0 1").unwrap();
    assert_eq!(p.checkers(), Square::E1.bb());
    assert!(p.in_check());
    assert!(p.is_attacked_by(Square::E8, Color::White));
    assert!(!p.is_attacked_by(Square::D8, Color::White));
}

#[test]
fn mirror_matches_mirrored_fen() {
    logistician::init();
    for fen in perft_fens() {
        let p = Position::from_fen(fen).unwrap();
        let m = p.mirror();
        assert_eq!(m.to_fen(), mirror_fen(fen));
        assert_eq!(m, Position::from_fen(&mirror_fen(fen)).unwrap());
        assert_eq!(m.mirror(), p);
    }
}

#[test]
fn insufficient_material() {
    logistician::init();
    for (fen, expect) in [
        ("8/8/8/8/8/8/8/K6k w - - 0 1", true),
        ("8/8/8/8/8/8/8/KN5k w - - 0 1", true),
        ("8/8/8/8/8/8/8/K5bk w - - 0 1", true),
        ("8/8/8/8/8/8/8/KR5k b - - 0 1", false),
        ("8/8/8/8/8/8/P7/K6k w - - 0 1", false),
        ("8/8/8/8/8/8/8/KNN4k w - - 0 1", false),
    ] {
        assert_eq!(Position::from_fen(fen).unwrap().has_insufficient_material(), expect, "{fen}");
    }
}
