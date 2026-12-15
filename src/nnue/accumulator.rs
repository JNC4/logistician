//! The accumulator stack used by search, one slot per ply. Search calls, in step with its
//! own make/unmake:
//!   reset(root) at the root,
//!   push(before, mv, after) after making a move, push_null() after a null move,
//!   pop() when leaving the child.
//! `evaluate(pos)` equals `Net::evaluate_fresh(pos)` for the position on top.
//!
//! Updates are lazy: `push` only records the piece-square rows the move adds and removes and
//! saves the child's pieces. `evaluate` walks down to the nearest computed slot and brings
//! every slot above it up to date: for each slot and perspective, one pass of
//! `new = parent + adds - subs` over the piece-square rows and the threat and pawn-pair rows
//! that changed (found from the parent's attack map, kept in its slot). A child that is never
//! evaluated costs nothing.
//!
//! A king move that changes its own side's key (bucket or mirroring) changes every
//! piece-square input of that perspective. That perspective then swaps the old key's piece
//! rows for the new key's, both taken from the refresh cache: one saved sum of piece rows per
//! perspective and key, with the pieces it was computed for, brought to the current pieces by
//! adding and subtracting the difference. The threat and pair rows do not depend on the key.

use super::simd::Rows;
use super::threats::{AttackMap, Board, Lists};
use super::{head, king_key, psq_feature, simd, Accumulator, Net, HIDDEN, KEYS};
use crate::board::Position;
use crate::types::*;

/// The piece-square rows a move adds and removes, per perspective (White = 0).
#[derive(Clone, Copy, Default)]
struct Delta {
    /// True once the slot's accumulator is up to date.
    computed: bool,
    /// Consecutive null plies that share this slot.
    nulls: u16,
    /// Per perspective: its king changed key, so swap its piece rows through the refresh
    /// cache instead of applying the rows below.
    rebuild: [bool; 2],
    n_add: u8,
    n_sub: u8,
    add: [[u16; 2]; 2],
    sub: [[u16; 2]; 2],
}

impl Delta {
    #[inline(always)]
    fn add(&mut self, keys: [usize; 2], pc: Piece, sq: Square) {
        let k = self.n_add as usize;
        self.add[0][k] = psq_feature(keys[0], Color::White, pc, sq) as u16;
        self.add[1][k] = psq_feature(keys[1], Color::Black, pc, sq) as u16;
        self.n_add += 1;
    }

    #[inline(always)]
    fn sub(&mut self, keys: [usize; 2], pc: Piece, sq: Square) {
        let k = self.n_sub as usize;
        self.sub[0][k] = psq_feature(keys[0], Color::White, pc, sq) as u16;
        self.sub[1][k] = psq_feature(keys[1], Color::Black, pc, sq) as u16;
        self.n_sub += 1;
    }
}

/// The pieces of a position, `[colour][piece type]`.
type Pieces = [[Bitboard; 6]; 2];

/// One entry of the refresh cache: the bias plus the piece rows of `pieces`.
#[derive(Clone)]
#[repr(C, align(64))]
struct Entry {
    acc: [i16; HIDDEN],
    pieces: Pieces,
}

pub struct Nnue {
    stack: Vec<Accumulator>,
    deltas: Vec<Delta>,
    /// The pieces of each slot's position.
    boards: Vec<Board>,
    /// Each slot's attack map.
    attacks: Vec<AttackMap>,
    top: usize,
    net: &'static Net,
    /// `cache[perspective * KEYS + key]`.
    cache: Vec<Entry>,
    /// The threat and pair rows an update adds and removes.
    lists: Box<Lists>,
    /// The output layers' working space, reused by every evaluation.
    scratch: Box<head::Scratch>,
}

impl Nnue {
    /// A stack with MAX_PLY + 8 slots, for the loaded net.
    pub fn new() -> Nnue {
        let net = super::net();
        let slots = MAX_PLY + 8;
        // An entry with no pieces is the bias.
        let empty = Entry { acc: *net.bias(), pieces: [[0; 6]; 2] };
        Nnue {
            stack: vec![Accumulator { vals: [[0; HIDDEN]; 2] }; slots],
            deltas: vec![Delta::default(); slots],
            boards: vec![Board::EMPTY; slots],
            attacks: vec![AttackMap::default(); slots],
            top: 0,
            net,
            cache: vec![empty; 2 * KEYS],
            lists: Lists::new(),
            scratch: head::Scratch::new(),
        }
    }

    /// Full refresh of slot 0 from `root`; top = 0.
    pub fn reset(&mut self, root: &Position) {
        self.top = 0;
        self.net.refresh(root, &mut self.stack[0]);
        self.boards[0] = Board::of(root);
        self.attacks[0] = AttackMap::of(&self.boards[0]);
        self.deltas[0] = Delta { computed: true, ..Delta::default() };
    }

    /// `after` = `before.make_move(mv)`. New top slot = old top + the move's rows.
    pub fn push(&mut self, before: &Position, mv: Move, after: &Position) {
        let us = before.side_to_move();
        let (from, to) = (mv.from(), mv.to());
        let moved = before.moved_piece(mv);
        let mut d = Delta::default();
        let mut keys = [0; 2];
        for c in Color::ALL {
            keys[c.idx()] = king_key(c, after.king_square(c));
        }
        if moved.piece_type() == PieceType::King && king_key(us, from) != keys[us.idx()] {
            d.rebuild[us.idx()] = true;
        }
        if mv.is_castle() {
            // Encoded as the king's move; the rook goes from the corner to the square the
            // king crossed.
            let rank = from.rank();
            let (rook_from, rook_to) = if mv.flag() == Move::CASTLE_KING {
                (Square::new(7, rank), Square::new(5, rank))
            } else {
                (Square::new(0, rank), Square::new(3, rank))
            };
            let rook = Piece::new(us, PieceType::Rook);
            d.add(keys, moved, to);
            d.add(keys, rook, rook_to);
            d.sub(keys, moved, from);
            d.sub(keys, rook, rook_from);
            debug_assert_eq!(after.piece_on(rook_to), Some(rook));
        } else {
            let placed = match mv.promotion() {
                Some(pt) => Piece::new(us, pt),
                None => moved,
            };
            d.add(keys, placed, to);
            d.sub(keys, moved, from);
            if mv.is_en_passant() {
                d.sub(keys, Piece::new(!us, PieceType::Pawn), Square::new(to.file(), from.rank()));
            } else if mv.is_capture() {
                let captured = before.piece_on(to).expect("push: capture of an empty square");
                d.sub(keys, captured, to);
            }
            debug_assert_eq!(after.piece_on(to), Some(placed));
        }
        debug_assert!(after.piece_on(from).is_none() || mv.is_castle());
        self.boards[self.top + 1] = Board::of(after);
        self.top += 1;
        debug_assert!(self.top < self.stack.len(), "nnue: stack overflow");
        self.deltas[self.top] = d;
    }

    /// After `make_null`: the pieces are unchanged, so the top slot serves the child too.
    pub fn push_null(&mut self) {
        self.deltas[self.top].nulls += 1;
    }

    pub fn pop(&mut self) {
        if self.deltas[self.top].nulls != 0 {
            self.deltas[self.top].nulls -= 1;
            return;
        }
        debug_assert!(self.top > 0, "nnue: pop below the root");
        self.top -= 1;
    }

    /// Net output for the position on top of the stack, from `pos.side_to_move()`'s view.
    /// `pos` must be the position the top slot belongs to.
    pub fn evaluate(&mut self, pos: &Position) -> i32 {
        self.update_top();
        self.net.output_in(&self.stack[self.top], pos, &mut self.scratch)
    }

    /// Bring the top slot up to date from the nearest computed slot below it.
    #[inline]
    fn update_top(&mut self) {
        if self.deltas[self.top].computed {
            return;
        }
        let mut k = self.top;
        while !self.deltas[k].computed {
            assert!(k > 0, "nnue: evaluate before reset");
            k -= 1;
        }
        for i in k + 1..=self.top {
            self.compute(i);
        }
    }

    /// Slot i = slot i - 1 + deltas[i] + the change in threat and pair rows, in one pass per
    /// perspective. Slot i - 1 must be computed.
    fn compute(&mut self, i: usize) {
        let d = self.deltas[i];
        let l = &mut *self.lists;
        self.attacks[i] = self.attacks[i - 1].after(&self.boards[i - 1], &self.boards[i], l);
        let (old, new) = (&self.boards[i - 1].pieces, &self.boards[i].pieces);
        super::pairs::diff([old[0][0], old[1][0]], [new[0][0], new[1][0]], l);
        let (below, above) = self.stack.split_at_mut(i);
        let (src, dst) = (&below[i - 1], &mut above[0]);
        let (psq, rows8) = (self.net.psq.get(), self.net.rows8.get());
        for p in 0..2 {
            let (add8, sub8) = (&l.adds[p][..l.n_adds[p]], &l.subs[p][..l.n_subs[p]]);
            if d.rebuild[p] {
                // The parent - the old key's cache entry (brought to the parent's pieces) + the
                // new key's (brought to the child's) + the change in threat and pair rows.
                // Every step wraps in i16, so the sum is exactly the refresh's.
                let side = Color::ALL[p];
                let king = PieceType::King.idx();
                let (old, new) = (&self.boards[i - 1], &self.boards[i]);
                let old_key = king_key(side, lsb(old.pieces[p][king]));
                let key = king_key(side, lsb(new.pieces[p][king]));
                debug_assert_ne!(old_key, key);
                let at = p * KEYS;
                let t = &mut dst.vals[p];
                rebuild(&mut self.cache[at + old_key], t, psq, old_key, side, &old.pieces);
                rebuild(&mut self.cache[at + key], t, psq, key, side, &new.pieces);
                let rows = Rows { w16: &[], add16: &[], sub16: &[], w8: rows8, add8, sub8 };
                let (add, sub) = (&self.cache[at + key].acc, &self.cache[at + old_key].acc);
                simd::rekey(t, &src.vals[p], add, sub, rows);
                continue;
            }
            let rows = Rows {
                w16: psq,
                add16: &d.add[p][..d.n_add as usize],
                sub16: &d.sub[p][..d.n_sub as usize],
                w8: rows8,
                add8,
                sub8,
            };
            simd::update_rows(&mut dst.vals[p], &src.vals[p], rows);
        }
        self.deltas[i].computed = true;
    }
}

/// Bring `entry` to `board` for `persp` (whose king has `key`) and copy it to `dst`.
fn rebuild(
    entry: &mut Entry,
    dst: &mut [i16; HIDDEN],
    w: &[[i16; HIDDEN]],
    key: usize,
    persp: Color,
    board: &Pieces,
) {
    // At most 64 pieces even in odd FENs.
    let (mut adds, mut subs) = ([0u16; 64], [0u16; 64]);
    let (mut na, mut ns) = (0, 0);
    for c in Color::ALL {
        for pt in PieceType::ALL {
            let pc = Piece::new(c, pt);
            let (now, was) = (board[c.idx()][pt.idx()], entry.pieces[c.idx()][pt.idx()]);
            let (mut on, mut off) = (now & !was, was & !now);
            while on != 0 {
                adds[na] = psq_feature(key, persp, pc, pop_lsb(&mut on)) as u16;
                na += 1;
            }
            while off != 0 {
                subs[ns] = psq_feature(key, persp, pc, pop_lsb(&mut off)) as u16;
                ns += 1;
            }
        }
    }
    entry.pieces = *board;
    simd::patch(&mut entry.acc, dst, w, &adds[..na], &subs[..ns]);
}

impl Default for Nnue {
    fn default() -> Self {
        Nnue::new()
    }
}
