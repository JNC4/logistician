//! The staged move picker yields exactly the right set of moves, once each, whatever the TT
//! move, and `skip_quiets` drops only quiets.
mod common;

use std::collections::HashSet;

use common::*;
use logistician::board::Position;
use logistician::movegen::{self, GenKind, MoveList};
use logistician::search::history::{Histories, CONT_SENTINEL};
use logistician::search::movepick::{CheckInfo, MovePicker};
use logistician::search::see::see_ge;
use logistician::types::*;

const NO_CONT: [u32; 6] = [CONT_SENTINEL; 6];

fn drain(mp: &mut MovePicker, p: &Position, h: &Histories) -> Vec<Move> {
    let mut v = Vec::new();
    while let Some(m) = mp.next(p, h) {
        v.push(m);
        assert!(v.len() <= 256, "picker does not terminate");
    }
    v
}

fn as_set(v: &[Move], fen: &str) -> HashSet<Move> {
    let s: HashSet<Move> = v.iter().copied().collect();
    assert_eq!(s.len(), v.len(), "duplicate move from picker in {fen}: {v:?}");
    s
}

fn positions() -> Vec<Position> {
    let mut out = Vec::new();
    for (fen, _) in PERFT_CASES {
        let p = Position::from_fen(fen).unwrap();
        out.push(p);
        for &m in movegen::legal_moves(&p).iter() {
            let c = p.make_move(m);
            out.push(c);
            for &m2 in movegen::legal_moves(&c).iter().take(6) {
                out.push(c.make_move(m2));
            }
        }
    }
    out
}

fn candidates(rng: &mut Rng, legal: &MoveList, other: &MoveList) -> [Move; 4] {
    [
        Move::NONE,
        Move::from_raw(rng.next_u64() as u16),
        other[rng.below(other.len())],
        if legal.is_empty() { Move::NONE } else { legal[rng.below(legal.len())] },
    ]
}

#[test]
fn main_picker_yields_every_legal_move_once() {
    logistician::init();
    let mut rng = Rng(99);
    let hist = Histories::new();
    let other = Position::from_fen(PERFT_CASES[1].0).unwrap();
    let other_moves = movegen::legal_moves(&other);
    for p in positions() {
        let fen = p.to_fen();
        let legal = movegen::legal_moves(&p);
        let legal_set: HashSet<Move> = legal.iter().copied().collect();
        for tt in candidates(&mut rng, &legal, &other_moves) {
            let depth = 1 + rng.below(12) as Depth;
            let ply = rng.below(8);
            let got = drain(&mut MovePicker::new(&p, tt, depth, ply, NO_CONT), &p, &hist);
            assert_eq!(as_set(&got, &fen), legal_set, "{fen} tt {tt}");
            if legal_set.contains(&tt) {
                assert_eq!(got[0], tt, "{fen}: the TT move comes first");
            }
        }
    }
}

#[test]
fn qsearch_picker_yields_noisy_or_evasions() {
    logistician::init();
    let mut rng = Rng(5);
    let hist = Histories::new();
    let other = Position::from_fen(PERFT_CASES[1].0).unwrap();
    let other_moves = movegen::legal_moves(&other);
    for p in positions() {
        let fen = p.to_fen();
        let legal = movegen::legal_moves(&p);
        for tt in candidates(&mut rng, &legal, &other_moves) {
            let got = drain(&mut MovePicker::new(&p, tt, 0, 0, NO_CONT), &p, &hist);
            let mut want: HashSet<Move> = if p.in_check() {
                legal.iter().copied().collect()
            } else {
                let mut noisy = MoveList::new();
                movegen::generate(&p, GenKind::Noisy, &mut noisy);
                noisy.iter().copied().collect()
            };
            if legal.contains(tt) {
                want.insert(tt);
            }
            assert_eq!(as_set(&got, &fen), want, "{fen} tt {tt}");
        }
    }
}

#[test]
fn skip_quiets_drops_only_quiets() {
    logistician::init();
    let hist = Histories::new();
    let mut rng = Rng(11);
    for p in positions().into_iter().step_by(7) {
        if p.in_check() {
            continue;
        }
        let fen = p.to_fen();
        let legal = movegen::legal_moves(&p);
        let tt = if legal.is_empty() { Move::NONE } else { legal[rng.below(legal.len())] };
        let reference = drain(&mut MovePicker::new(&p, tt, 5, 0, NO_CONT), &p, &hist);
        // The search skips quiets only after its first move, the TT move if there is one.
        for cut in 1..=reference.len() {
            let mut picker = MovePicker::new(&p, tt, 5, 0, NO_CONT);
            let mut got = Vec::new();
            for _ in 0..cut {
                got.push(picker.next(&p, &hist).unwrap());
            }
            picker.skip_quiets();
            let rest = drain(&mut picker, &p, &hist);
            assert!(rest.iter().all(|m| m.is_noisy()), "{fen}: a quiet after skip_quiets");
            let want: HashSet<Move> = reference[cut..].iter().copied().filter(|m| m.is_noisy()).collect();
            assert_eq!(as_set(&rest, &fen), want, "{fen} cut {cut}");
            got.extend(rest);
            as_set(&got, &fen);
        }
    }
}

#[test]
fn probcut_picker_yields_captures_above_its_threshold() {
    logistician::init();
    let hist = Histories::new();
    for p in positions().into_iter().step_by(3) {
        if p.in_check() {
            continue;
        }
        let fen = p.to_fen();
        for threshold in [-200, 0, 100, 400] {
            let got = drain(&mut MovePicker::probcut(&p, Move::NONE, threshold), &p, &hist);
            let mut noisy = MoveList::new();
            movegen::generate(&p, GenKind::Noisy, &mut noisy);
            let want: HashSet<Move> = noisy.iter().copied().filter(|&m| see_ge(&p, m, threshold)).collect();
            assert_eq!(as_set(&got, &fen), want, "{fen} threshold {threshold}");
        }
    }
}

#[test]
fn check_info_agrees_with_making_the_move() {
    logistician::init();
    let mut checks = 0;
    for p in positions() {
        let info = CheckInfo::of(&p);
        for &m in movegen::legal_moves(&p).iter() {
            let want = p.make_move(m).in_check();
            assert_eq!(info.gives_check(&p, m), want, "{} {m}", p.to_fen());
            checks += want as usize;
        }
    }
    assert!(checks > 500, "{checks}");
}
