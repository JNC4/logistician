//! Self-tests of the shared test helpers.
mod common;

use common::*;

#[test]
fn mirror_fen_is_an_involution() {
    for fen in perft_fens() {
        assert_eq!(mirror_fen(&mirror_fen(fen)), fen);
    }
    for fen in logistician::bench::BENCH_FENS {
        assert_eq!(mirror_fen(&mirror_fen(fen)), *fen);
    }
    assert_eq!(
        mirror_fen("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w Kq e6 0 2"),
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b Qk e3 0 2"
    );
}

#[test]
fn rng_is_fixed() {
    let mut r = Rng(0);
    assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
}

#[test]
fn bench_list_is_well_formed() {
    let fens = logistician::bench::BENCH_FENS;
    assert_eq!(fens.len(), 50);
    let mut seen = std::collections::HashSet::new();
    for f in fens {
        assert_eq!(f.split_whitespace().count(), 6, "{f}");
        assert!(seen.insert(*f), "duplicate bench FEN {f}");
    }
}
