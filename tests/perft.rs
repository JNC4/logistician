//! Move generation: perft counts, legality and invariants. perft_deep is ignored (slow):
//! `cargo test --release --test perft -- --ignored`.
mod common;

use common::*;
use logistician::board::Position;
use logistician::movegen::{self, GenKind, MoveList};
use logistician::perft::{divide, perft};
use logistician::types::*;

/// Every count up to this many nodes runs in `cargo test`.
const SHALLOW_LIMIT: u64 = 5_000_000;

#[test]
fn perft_shallow() {
    logistician::init();
    for (fen, counts) in PERFT_CASES {
        let p = Position::from_fen(fen).unwrap();
        for &(d, n) in counts.iter().filter(|(_, n)| *n <= SHALLOW_LIMIT) {
            assert_eq!(perft(&p, d), n, "{fen} depth {d}");
        }
    }
}

#[test]
#[ignore = "slow: cargo test --release --test perft -- --ignored"]
fn perft_deep() {
    logistician::init();
    let mut leaves = 0;
    let mut elapsed = std::time::Duration::ZERO;
    for (fen, counts) in PERFT_CASES {
        let p = Position::from_fen(fen).unwrap();
        for &(d, n) in counts.iter().filter(|(_, n)| *n > SHALLOW_LIMIT) {
            let start = std::time::Instant::now();
            let actual = perft(&p, d);
            elapsed += start.elapsed();
            assert_eq!(actual, n, "{fen} depth {d}");
            leaves += actual;
        }
    }
    eprintln!(
        "{leaves} deep leaves in {elapsed:.3?} ({:.2} Mnodes/s)",
        leaves as f64 / elapsed.as_secs_f64() / 1e6
    );
}

#[test]
fn divide_sums_to_perft() {
    logistician::init();
    let p = Position::from_fen(PERFT_CASES[1].0).unwrap();
    assert_eq!(perft(&p, 0), 1);
    assert!(divide(&p, 0).is_empty());
    let moves = movegen::legal_moves(&p);
    assert!(divide(&p, 1).iter().copied().eq(moves.iter().map(|&mv| (mv, 1))));
    let d = divide(&p, 3);
    assert_eq!(d.len(), 48);
    assert_eq!(d.iter().map(|(_, n)| n).sum::<u64>(), 97862);
}

fn walk(p: &Position, depth: u32, f: &mut impl FnMut(&Position)) {
    f(p);
    if depth == 0 {
        return;
    }
    for &m in movegen::legal_moves(p).iter() {
        walk(&p.make_move(m), depth - 1, f);
    }
}

#[test]
fn kinds_partition_and_flags_are_right() {
    logistician::init();
    for (fen, _) in PERFT_CASES {
        let root = Position::from_fen(fen).unwrap();
        let mut appended = MoveList::new();
        appended.push(Move::NULL);
        movegen::generate(&root, GenKind::All, &mut appended);
        assert_eq!(appended[0], Move::NULL);
        assert_eq!(&appended.as_slice()[1..], movegen::legal_moves(&root).as_slice());
        walk(&root, 2, &mut |p| {
            let all = movegen::legal_moves(p);
            let (mut noisy, mut quiet) = (MoveList::new(), MoveList::new());
            movegen::generate(p, GenKind::Noisy, &mut noisy);
            movegen::generate(p, GenKind::Quiet, &mut quiet);
            assert_eq!(noisy.len() + quiet.len(), all.len(), "{}", p.to_fen());
            for &m in noisy.iter() {
                assert!(m.is_noisy() && all.contains(m), "{} {m:?}", p.to_fen());
            }
            for &m in quiet.iter() {
                assert!(!m.is_noisy() && all.contains(m), "{} {m:?}", p.to_fen());
            }
            for &m in all.iter() {
                // Flags agree with the board.
                assert_eq!(m.is_capture(), p.captured_piece(m).is_some(), "{} {m:?}", p.to_fen());
                assert_eq!(p.moved_piece(m).color(), p.side_to_move());
                assert_eq!(
                    m.is_castle(),
                    p.moved_piece(m).piece_type() == PieceType::King
                        && (m.from().file() as i32 - m.to().file() as i32).abs() == 2
                );
            }
        });
    }
}

#[test]
fn is_legal_agrees_with_generation() {
    logistician::init();
    let mut rng = Rng(7);
    let mut checked = 0u64;
    for (fen, _) in PERFT_CASES {
        walk(&Position::from_fen(fen).unwrap(), 2, &mut |p| {
            let all = movegen::legal_moves(p);
            for &m in all.iter() {
                assert!(movegen::is_legal(p, m), "{} {m:?} generated but not is_legal", p.to_fen());
            }
            // Random 16-bit values, and every from/to pair with every flag on a sample.
            for _ in 0..200 {
                let m = Move::from_raw(rng.next_u64() as u16);
                assert_eq!(movegen::is_legal(p, m), all.contains(m), "{} {m:?}", p.to_fen());
                checked += 1;
            }
            if rng.below(64) == 0 {
                for raw in 0..=u16::MAX {
                    let m = Move::from_raw(raw);
                    assert_eq!(movegen::is_legal(p, m), all.contains(m), "{} {m:?}", p.to_fen());
                }
            }
        });
    }
    assert!(checked > 0);
}

#[test]
fn make_move_keeps_invariants() {
    logistician::init();
    for (fen, _) in PERFT_CASES {
        walk(&Position::from_fen(fen).unwrap(), 3, &mut |p| {
            p.validate().unwrap_or_else(|e| panic!("{}: {e}", p.to_fen()));
            assert_eq!(Position::from_fen(&p.to_fen()).unwrap(), *p, "{}", p.to_fen());
        });
    }
}

#[test]
fn parse_uci_roundtrip() {
    logistician::init();
    for (fen, _) in PERFT_CASES {
        let p = Position::from_fen(fen).unwrap();
        for &m in movegen::legal_moves(&p).iter() {
            assert_eq!(movegen::parse_uci(&p, &m.to_uci()), Some(m));
        }
        assert_eq!(movegen::parse_uci(&p, "a1a1"), None);
        assert_eq!(movegen::parse_uci(&p, "zz"), None);
    }
}

#[test]
fn pawn_check_evasions() {
    logistician::init();
    for (fen, from, to, flag) in [
        // Take the checking pawn off a different square from the destination.
        ("7k/8/8/3pP3/4K3/8/8/8 w - d6 0 1", Square::E5, Square::D6, Move::EN_PASSANT),
        // Interpose on the f8-b4 diagonal by en passant.
        ("k4b2/8/8/3pP3/1K6/8/8/8 w - d6 0 1", Square::E5, Square::D6, Move::EN_PASSANT),
        // Interpose on the h8-a1 diagonal with the second step of a double push.
        ("k6b/8/8/8/8/8/3P4/K7 w - - 0 1", Square::D2, Square::D4, Move::DOUBLE_PUSH),
    ] {
        for (fen, us) in [(fen.to_owned(), Color::White), (mirror_fen(fen), Color::Black)] {
            let p = Position::from_fen(&fen).unwrap();
            let mv = Move::new(from.relative(us), to.relative(us), flag);
            assert!(p.in_check());
            assert!(movegen::is_legal(&p, mv));
            assert!(movegen::legal_moves(&p).contains(mv));
        }
    }
}

#[test]
fn mirrored_positions_have_mirrored_moves() {
    logistician::init();
    for (fen, counts) in PERFT_CASES {
        let p = Position::from_fen(fen).unwrap();
        let m = Position::from_fen(&mirror_fen(fen)).unwrap();
        let d = counts[0].0.min(3);
        assert_eq!(perft(&p, d), perft(&m, d), "{fen}");
    }
}
