//! Count leaf nodes of the legal move tree.
use crate::board::Position;
use crate::movegen::legal_moves;
use crate::types::Move;

/// Leaf count at `depth`. Count the final ply without making its moves.
pub fn perft(pos: &Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = legal_moves(pos);
    if depth == 1 {
        return moves.len() as u64;
    }
    moves.iter().map(|&mv| perft(&pos.make_move(mv), depth - 1)).sum()
}

/// Per-root-move counts in generation order. Depth zero has no root moves.
pub fn divide(pos: &Position, depth: u32) -> Vec<(Move, u64)> {
    if depth == 0 {
        return Vec::new();
    }
    legal_moves(pos)
        .iter()
        .map(|&mv| (mv, if depth == 1 { 1 } else { perft(&pos.make_move(mv), depth - 1) }))
        .collect()
}
