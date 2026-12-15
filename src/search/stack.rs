//! Per-ply search state: the search stack and the triangular PV table. Both are allocated
//! once per worker (heap) and indexed by ply, the distance from the root.

use crate::types::*;

/// Stack slots below the root: the root's entry is slot OFF, so a node can read the
/// entries of the moves up to OFF plies before it (they hold "no move" before the root).
pub(crate) const OFF: usize = 8;

/// Entries in the search stack: the slots before the root, every ply a node can sit at
/// (0..MAX_PLY), and room for a child's and grandchild's entries.
pub(crate) const STACK_SIZE: usize = OFF + MAX_PLY + 8;

/// What the search knows about the node at one ply of the current line (slot ply + OFF).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct StackEntry {
    /// Corrected static eval of the node; in check, the one two plies up.
    pub static_eval: Value,
    /// The net's eval before correction (VALUE_NONE in check).
    pub raw_eval: Value,
    /// The move being searched from this node (Move::NULL for a null move).
    pub current_move: Move,
    /// The piece `current_move` moves.
    pub moved_piece: Option<Piece>,
    /// A move the node must skip (singular-extension searches); NONE otherwise.
    pub excluded: Move,
    pub in_check: bool,
    /// The node is on the principal variation or its TT entry was stored by one.
    pub tt_pv: bool,
    pub tt_hit: bool,
    /// The node lies on the previous iteration's principal variation.
    pub follow_pv: bool,
    /// Moves picked so far at this node.
    pub move_count: i32,
    /// History score of `current_move` (LMR).
    pub stat_score: i32,
    /// Plies by which the search of `current_move` was reduced (while it runs).
    pub reduction: i32,
    /// Fail highs among this node's children.
    pub cutoff_cnt: i32,
    /// Null-move fail highs at this node so far.
    pub prior_nmp_fail_high: i32,
    /// Continuation-history row of `current_move` (history::cont_row).
    pub cont_row: u32,
    /// Continuation-correction row of `current_move`.
    pub cont_corr_row: u32,
    /// `current_move` captures on a square the opponent attacks.
    pub capture_to_attacked: bool,
    /// What `current_move` captured.
    pub captured: Option<PieceType>,
    /// The node's correction-table slots (history::Histories::corr_slots).
    pub corr_slots: [u32; 4],
}

impl StackEntry {
    pub const EMPTY: StackEntry = StackEntry {
        static_eval: VALUE_NONE,
        raw_eval: VALUE_NONE,
        current_move: Move::NONE,
        moved_piece: None,
        excluded: Move::NONE,
        in_check: false,
        tt_pv: false,
        tt_hit: false,
        follow_pv: false,
        move_count: 0,
        stat_score: 0,
        reduction: 0,
        cutoff_cnt: 0,
        prior_nmp_fail_high: 0,
        cont_row: super::history::CONT_SENTINEL,
        cont_corr_row: super::history::CORR_SENTINEL,
        capture_to_attacked: false,
        captured: None,
        corr_slots: [0; 4],
    };
}

/// Triangular PV table: row `ply` holds the best line found from the node at `ply`.
/// A row is valid only right after its node returned; every node empties its own row on
/// entry, so a parent never copies a stale line.
pub(crate) struct PvTable {
    moves: Vec<Move>,
    len: Vec<usize>,
}

/// Longest line a row can hold (the root row: one move per ply up to MAX_PLY).
const PV_WIDTH: usize = MAX_PLY + 1;

impl PvTable {
    pub fn new() -> PvTable {
        PvTable { moves: vec![Move::NONE; PV_WIDTH * PV_WIDTH], len: vec![0; PV_WIDTH + 1] }
    }

    #[inline(always)]
    pub fn clear(&mut self, ply: usize) {
        self.len[ply] = 0;
    }

    /// Row `ply` becomes `mv` followed by row `ply + 1` (the line of the child just
    /// searched).
    #[inline]
    pub fn update(&mut self, ply: usize, mv: Move) {
        let child_len = self.len[ply + 1].min(PV_WIDTH - 1 - ply);
        let (head, tail) = self.moves.split_at_mut((ply + 1) * PV_WIDTH);
        let row = &mut head[ply * PV_WIDTH..];
        row[0] = mv;
        row[1..=child_len].copy_from_slice(&tail[..child_len]);
        self.len[ply] = child_len + 1;
    }

    pub fn line(&self, ply: usize) -> &[Move] {
        &self.moves[ply * PV_WIDTH..ply * PV_WIDTH + self.len[ply]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(raw: u16) -> Move {
        Move::from_raw(raw)
    }

    #[test]
    fn pv_rows_chain_from_child_to_parent() {
        let mut pv = PvTable::new();
        pv.clear(3);
        pv.update(2, mv(300));
        assert_eq!(pv.line(2), &[mv(300)]);
        pv.update(1, mv(200));
        pv.update(0, mv(100));
        assert_eq!(pv.line(0), &[mv(100), mv(200), mv(300)]);
        // A new child line at ply 1 replaces the old one entirely.
        pv.clear(2);
        pv.update(1, mv(201));
        pv.update(0, mv(101));
        assert_eq!(pv.line(0), &[mv(101), mv(201)]);
    }

    #[test]
    fn pv_handles_the_deepest_rows() {
        let mut pv = PvTable::new();
        pv.clear(MAX_PLY);
        for ply in (0..MAX_PLY).rev() {
            pv.update(ply, mv(ply as u16 + 1));
        }
        assert_eq!(pv.line(0).len(), MAX_PLY);
        assert_eq!(pv.line(0)[MAX_PLY - 1], mv(MAX_PLY as u16));
    }
}
