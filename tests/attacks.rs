//! Attack lookups, the ray-walking reference and board geometry.
mod common;

use common::*;
use logistician::attacks::*;
use logistician::types::*;

#[test]
fn sliders_match_reference() {
    logistician::init();
    let mut rng = Rng(42);
    for sq in Square::all() {
        for i in 0..3000 {
            let occ = match i % 3 {
                0 => rng.sparse(),
                1 => rng.next_u64(),
                _ => rng.next_u64() & rng.next_u64(),
            };
            assert_eq!(
                bishop_attacks(sq, occ),
                slider_attacks_slow(PieceType::Bishop, sq, occ),
                "B {sq} {occ:#x}"
            );
            assert_eq!(
                rook_attacks(sq, occ),
                slider_attacks_slow(PieceType::Rook, sq, occ),
                "R {sq} {occ:#x}"
            );
            assert_eq!(
                queen_attacks(sq, occ),
                slider_attacks_slow(PieceType::Queen, sq, occ),
                "Q {sq} {occ:#x}"
            );
        }
    }
}

#[test]
fn leapers_and_lines() {
    logistician::init();
    assert_eq!(knight_attacks(Square::A1), Square::B3.bb() | Square::C2.bb());
    assert_eq!(popcount(knight_attacks(Square::E4)), 8);
    assert_eq!(popcount(king_attacks(Square::E1)), 5);
    assert_eq!(popcount(king_attacks(Square::H8)), 3);
    assert_eq!(pawn_attacks(Color::White, Square::E4), Square::D5.bb() | Square::F5.bb());
    assert_eq!(pawn_attacks(Color::White, Square::A2), Square::B3.bb());
    assert_eq!(pawn_attacks(Color::Black, Square::H7), Square::G6.bb());
    assert_eq!(pawn_attacks(Color::White, Square::E8), 0);
    assert_eq!(
        pawn_attacks_bb(Color::White, Square::A2.bb() | Square::H2.bb()),
        Square::B3.bb() | Square::G3.bb()
    );
    assert_eq!(rook_attacks(Square::A1, 0), (FILE_A | RANK_1) & !Square::A1.bb());
    assert_eq!(popcount(between(Square::A1, Square::H8)), 6);
    assert_eq!(between(Square::E1, Square::E8), FILE_E & !(RANK_1 | RANK_8));
    assert_eq!(between(Square::A1, Square::B3), 0);
    assert_eq!(between(Square::A1, Square::B2), 0);
    assert_eq!(line(Square::A1, Square::C3), (0..8).map(|i| Square::new(i, i).bb()).fold(0, |a, b| a | b));
    assert_eq!(line(Square::A1, Square::B3), 0);
    assert_eq!(line(Square::D4, Square::D4), 0);
    assert_eq!(line(Square::B1, Square::G1), RANK_1);
}

#[test]
fn between_and_line_are_symmetric() {
    logistician::init();
    for a in Square::all() {
        for b in Square::all() {
            assert_eq!(between(a, b), between(b, a));
            assert_eq!(line(a, b), line(b, a));
            if line(a, b) != 0 {
                assert_eq!(between(a, b) & !line(a, b), 0);
                assert!(line(a, b) & a.bb() != 0 && line(a, b) & b.bb() != 0);
            }
        }
    }
}

#[test]
fn sliders_include_the_first_blocker() {
    logistician::init();
    let origin = Square::D4;
    let diagonal = Square::E5.bb() | Square::C5.bb() | Square::E3.bb() | Square::C3.bb();
    let orthogonal = Square::D5.bb() | Square::D3.bb() | Square::E4.bb() | Square::C4.bb();
    assert_eq!(bishop_attacks(origin, diagonal), diagonal);
    assert_eq!(rook_attacks(origin, orthogonal), orthogonal);
    assert_eq!(queen_attacks(origin, !0), diagonal | orthogonal);
}

#[test]
fn setwise_pawn_attacks_match_single_pawns() {
    logistician::init();
    let mut rng = Rng(17);
    for color in Color::ALL {
        for _ in 0..256 {
            let pawns = rng.next_u64();
            let expected = squares(pawns).fold(0, |attacks, sq| attacks | pawn_attacks(color, sq));
            assert_eq!(pawn_attacks_bb(color, pawns), expected);
        }
    }
}

#[test]
fn every_slider_blocker_subset_matches_the_ray_walk() {
    logistician::init();
    for sq in Square::all() {
        for pt in [PieceType::Bishop, PieceType::Rook] {
            // Include edge blockers as well, independent of the lookup table's masks.
            let rays = slider_attacks_slow(pt, sq, 0);
            let mut subset = 0u64;
            loop {
                assert_eq!(
                    piece_attacks(pt, Color::White, sq, subset),
                    slider_attacks_slow(pt, sq, subset),
                    "{pt:?} {sq} {subset:#x}"
                );
                subset = subset.wrapping_sub(rays) & rays;
                if subset == 0 {
                    break;
                }
            }
        }
    }
}
