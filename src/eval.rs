//! Static evaluation used by search.
//!
//! The net output is adjusted for king distance in equal-material queenless endings,
//! damped by the 50-move counter and clamped to [-VALUE_EVAL_MAX,
//! VALUE_EVAL_MAX]. Every adjustment must keep evaluate == evaluate_fresh and the
//! colour-flip symmetry.

use crate::board::Position;
use crate::nnue::{self, Nnue};
use crate::types::*;

/// Side-to-move view. `nnue`'s top slot must belong to `pos`.
#[inline]
pub fn evaluate(pos: &Position, nnue: &mut Nnue) -> Value {
    finish(pos, nnue.evaluate(pos))
}

/// The same value computed from scratch. For tests, the UCI `eval` command and debugging.
pub fn evaluate_fresh(pos: &Position) -> Value {
    finish(pos, nnue::evaluate_fresh(pos))
}

/// Everything after the net's raw output, shared by both paths so they cannot differ:
/// the score shrinks towards a draw as the 50-move counter runs (by 1/189 per quiet ply,
/// Stockfish's damping), so the search prefers lines that make progress.
#[inline(always)]
fn finish(pos: &Position, net: i32) -> Value {
    let mut value = net;
    if pos.pieces(PieceType::Queen) == 0 {
        let pawns = pos.pieces(PieceType::Pawn);
        if pawns != 0 {
            let minors = pos.pieces(PieceType::Knight) | pos.pieces(PieceType::Bishop);
            let rooks = pos.pieces(PieceType::Rook);
            let material = |color| {
                let side = pos.color_bb(color);
                3 * (side & minors).count_ones() + 5 * (side & rooks).count_ones()
            };
            if material(Color::White) == material(Color::Black) {
                let us = pos.side_to_move();
                let distance = |color| nearest_pawn(pos.king_square(color), pawns);
                let d = distance(us.flip()) - distance(us);
                value += d.signum() * (24 * (d.abs() - 1)).clamp(0, 72);
            }
        }
    }
    let damped = value - value * pos.halfmove_clock() as i32 / 189;
    damped.clamp(-VALUE_EVAL_MAX, VALUE_EVAL_MAX)
}

/// For each king square, rings at distances one through seven.
static KING_RINGS: [[Bitboard; 7]; 64] = {
    let mut rings = [[0; 7]; 64];
    let mut king: usize = 0;
    while king < 64 {
        let mut target = 0;
        while target < 64 {
            if king != target {
                let files = (king % 8).abs_diff(target % 8);
                let ranks = (king / 8).abs_diff(target / 8);
                let distance = if files > ranks { files } else { ranks };
                rings[king][distance - 1] |= 1 << target;
            }
            target += 1;
        }
        king += 1;
    }
    rings
};

fn nearest_pawn(king: Square, pawns: Bitboard) -> i32 {
    // With at least one pawn, missing the first six rings implies distance seven.
    KING_RINGS[king.idx()][..6].iter().position(|ring| ring & pawns != 0).unwrap_or(6) as i32 + 1
}
