//! The transposition table.
mod common;

use std::sync::Arc;

use common::*;
use logistician::tt::*;
use logistician::types::*;

fn mv(raw: u16) -> Move {
    Move::from_raw(raw)
}

#[test]
fn store_probe_roundtrip() {
    let tt = TranspositionTable::new(1);
    tt.new_search();
    let key = 0x1234_5678_9ABC_DEF0u64;
    assert_eq!(tt.probe(key, 0), None);
    tt.store(key, mv(0x1234), -57, 31, 9, Bound::Lower, true, 3);
    let h = tt.probe(key, 3).expect("hit");
    assert_eq!(
        h,
        TtHit { mv: mv(0x1234), score: -57, eval: 31, depth: 9, bound: Bound::Lower, was_pv: true }
    );
    // Quiescence depths and VALUE_NONE eval survive.
    tt.store(key ^ 0xFFFF_0000_0000_0000, Move::NONE, 12, VALUE_NONE, -1, Bound::Upper, false, 0);
    let h = tt.probe(key ^ 0xFFFF_0000_0000_0000, 0).expect("hit");
    assert_eq!((h.depth, h.eval, h.bound), (-1, VALUE_NONE, Bound::Upper));
}

#[test]
fn mate_scores_are_ply_relative() {
    assert_eq!(value_from_tt(value_to_tt(mate_in(7), 5), 3), mate_in(5));
    assert_eq!(value_from_tt(value_to_tt(mated_in(8), 6), 2), mated_in(4));
    assert_eq!(value_from_tt(value_to_tt(VALUE_TB_WIN - 4, 4), 1), VALUE_TB_WIN - 1);
    assert_eq!(value_to_tt(123, 9), 123);
    assert_eq!(value_to_tt(VALUE_NONE, 9), VALUE_NONE);
    let tt = TranspositionTable::new(1);
    tt.new_search();
    tt.store(77, mv(5), mate_in(7), 0, 4, Bound::Exact, false, 5);
    assert_eq!(tt.probe(77, 3).unwrap().score, mate_in(5));
}

#[test]
fn one_bucket_holds_three_positions() {
    // Keys that differ only in the low 16 bits share a bucket (index uses the high bits).
    let tt = TranspositionTable::new(1);
    tt.new_search();
    let base = 0xDEAD_BEEF_0000_0000u64;
    for i in 1..=3u64 {
        tt.store(base + i, mv(i as u16), i as Value, 0, 5, Bound::Exact, false, 0);
    }
    for i in 1..=3u64 {
        assert_eq!(tt.probe(base + i, 0).map(|h| h.mv), Some(mv(i as u16)), "entry {i}");
    }
    // A fourth position replaces one of them, and is itself findable.
    tt.store(base + 4, mv(4), 4, 0, 9, Bound::Exact, false, 0);
    assert_eq!(tt.probe(base + 4, 0).map(|h| h.mv), Some(mv(4)));
    // Same position, NONE move: the old move is kept.
    tt.store(base + 4, Move::NONE, 5, 0, 12, Bound::Exact, false, 0);
    assert_eq!(tt.probe(base + 4, 0).map(|h| (h.mv, h.depth)), Some((mv(4), 12)));
}

#[test]
fn hashfull_clear_resize() {
    let mut tt = TranspositionTable::new(2);
    assert_eq!(tt.size_mb(), 2);
    tt.new_search();
    assert_eq!(tt.hashfull(), 0);
    let mut rng = Rng(3);
    for _ in 0..200_000 {
        tt.store(rng.next_u64(), mv(1), 0, 0, 3, Bound::Exact, false, 0);
    }
    assert!(tt.hashfull() > 500, "hashfull {}", tt.hashfull());
    tt.new_search();
    assert_eq!(tt.hashfull(), 0, "hashfull counts only the current generation");
    tt.clear(2);
    let mut rng = Rng(3);
    assert!((0..1000).all(|_| tt.probe(rng.next_u64(), 0).is_none()));
    tt.resize(4);
    assert_eq!(tt.size_mb(), 4);
}

#[test]
fn concurrent_access_is_consistent() {
    // Two threads hammer a tiny table. Every hit must be an entry some thread stored for
    // that exact key (move and score derive from the key), i.e. tears are detected.
    let tt = Arc::new(TranspositionTable::new(1));
    tt.new_search();
    let handles: Vec<_> = (0..2)
        .map(|t| {
            let tt = Arc::clone(&tt);
            std::thread::spawn(move || {
                let mut rng = Rng(t);
                let mut bad = 0;
                for _ in 0..300_000 {
                    let key = (rng.next_u64() % 50_000).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let m = mv((key >> 40) as u16 | 1);
                    let s = ((key >> 20) % 1000) as Value;
                    if rng.below(2) == 0 {
                        tt.store(key, m, s, s, 4, Bound::Exact, false, 0);
                    } else if let Some(h) = tt.probe(key, 0) {
                        if h.mv != m || h.score != s || h.eval != s {
                            bad += 1;
                        }
                    }
                }
                bad
            })
        })
        .collect();
    let bad: u32 = handles.into_iter().map(|h| h.join().unwrap()).sum();
    assert!(bad <= 1, "{bad} inconsistent hits");
}
