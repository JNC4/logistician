//! Attack tables: compile-time statics, so no initialisation and no branch on the hot path.
//!
//! Sliders use fancy magic bitboards by default (fast on every x86-64-v3 CPU, including AMD
//! Zen 1/2 where PEXT is microcoded and slow). The `pext` cargo feature switches the slider
//! lookups to PEXT with the same table layout. `generate_magics.rs` makes the multipliers.

mod geometry;
mod magic;
mod multipliers;

use crate::types::*;

/// Squares a pawn of colour `c` on `sq` attacks (captures only, no pushes).
#[inline(always)]
pub fn pawn_attacks(c: Color, sq: Square) -> Bitboard {
    geometry::PAWNS[c.idx()][sq.idx()]
}

/// Set-wise pawn attacks of all pawns in `pawns` for colour `c`.
#[inline(always)]
pub fn pawn_attacks_bb(c: Color, pawns: Bitboard) -> Bitboard {
    match c {
        Color::White => ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9),
        Color::Black => ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7),
    }
}

#[inline(always)]
pub fn knight_attacks(sq: Square) -> Bitboard {
    geometry::KNIGHTS[sq.idx()]
}

#[inline(always)]
pub fn king_attacks(sq: Square) -> Bitboard {
    geometry::KINGS[sq.idx()]
}

/// Diagonal attacks from `sq` given occupancy `occ` (blockers included in the result).
#[inline(always)]
pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    magic::bishop(sq, occ)
}

/// Orthogonal attacks from `sq` given occupancy `occ` (blockers included in the result).
#[inline(always)]
pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    magic::rook(sq, occ)
}

#[inline(always)]
pub fn queen_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

/// Attacks of a piece of type `pt` and colour `c` on `sq` (colour matters for pawns only;
/// pawn = captures only).
#[inline(always)]
pub fn piece_attacks(pt: PieceType, c: Color, sq: Square, occ: Bitboard) -> Bitboard {
    match pt {
        PieceType::Pawn => pawn_attacks(c, sq),
        PieceType::Knight => knight_attacks(sq),
        PieceType::Bishop => bishop_attacks(sq, occ),
        PieceType::Rook => rook_attacks(sq, occ),
        PieceType::Queen => queen_attacks(sq, occ),
        PieceType::King => king_attacks(sq),
    }
}

/// Squares strictly between `a` and `b` if they share a rank, file or diagonal; else 0.
#[inline(always)]
pub fn between(a: Square, b: Square) -> Bitboard {
    geometry::PAIRS.0[a.idx()][b.idx()]
}

/// The whole line (edge to edge) through `a` and `b`, including both, if they share a
/// rank, file or diagonal; else 0. `line(a, a)` = 0.
#[inline(always)]
pub fn line(a: Square, b: Square) -> Bitboard {
    geometry::PAIRS.1[a.idx()][b.idx()]
}

/// Reference slider attacks by walking rays, for tests only (slow). `pt` is Bishop,
/// Rook or Queen.
pub fn slider_attacks_slow(pt: PieceType, sq: Square, occ: Bitboard) -> Bitboard {
    match pt {
        PieceType::Bishop => geometry::walk(sq, occ, &geometry::DIAGONALS),
        PieceType::Rook => geometry::walk(sq, occ, &geometry::ORTHOGONALS),
        PieceType::Queen => {
            geometry::walk(sq, occ, &geometry::DIAGONALS) | geometry::walk(sq, occ, &geometry::ORTHOGONALS)
        }
        _ => panic!("expected a slider"),
    }
}
