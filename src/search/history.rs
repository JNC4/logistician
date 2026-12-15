//! Move-ordering and correction histories, modelled on Stockfish's.
//!
//! Every table is a set of i16 entries kept within its own limit by "gravity": a bonus `b`
//! (first clamped to the limit) moves an entry `v` to `v + b - v * |b| / limit`.
//!
//! Move ordering:
//! - main: `[colour][move]` (the 16-bit move), limit 7183; decays to 720/1024 at every search.
//! - low ply: `[ply < 5][move]`, limit 7183, refilled with 105 at every search.
//! - capture: `[piece][to][to is attacked][captured type or none]`, limit 10692.
//! - continuation: rows `[node in check][move is a capture][piece][to]` of a move earlier in
//!   the line, each holding `[piece][to]` of the move that followed, limit 30000. One row
//!   (no piece) serves as the row of "no move" and is never updated.
//! - pawn: `[pawn key][piece][to]`, limit 8192.
//! - tt move: a single entry, limit 8192: how often the TT move turned out best.
//!
//! Correction of the static eval (all limit 1024): one table of bundles indexed by any of
//! the position's keys (pawn, split by whether queens remain; minor pieces; each colour's
//! non-pawn pieces), plus a continuation table `[piece][to]` rows of `[piece][to]`. Entries
//! hold the side to move's view and are shared by both sides.
//!
//! Shared between threads, as Stockfish's shared histories: the continuation, pawn
//! and correction tables live in one `SharedHistories` that every worker of a pool holds,
//! the pawn and correction tables sized by P = the next power of two >= the thread count
//! (P = 1: the sizes above). Entries are relaxed atomics read and written with a plain load
//! and store, so concurrent updates can be lost, as in Stockfish. The main, low-ply, capture,
//! continuation-correction and tt-move histories stay per worker.

use std::sync::atomic::{AtomicI16, Ordering::Relaxed};
use std::sync::Arc;

use super::stack::{StackEntry, OFF, STACK_SIZE};
use crate::board::Position;
use crate::types::*;

pub const MAIN_LIMIT: i32 = 7183;
pub const CAPTURE_LIMIT: i32 = 10692;
pub const CONT_LIMIT: i32 = 30000;
pub const PAWN_LIMIT: i32 = 8192;
pub const CORR_LIMIT: i32 = 1024;
pub const TT_MOVE_LIMIT: i32 = 8192;
pub const LOW_PLY_SIZE: usize = 5;

const MOVES: usize = 1 << 16;
const PAWN_SIZE: usize = 8192;
const CORR_SIZE: usize = 1 << 17;
/// The bits a correction slot keeps (bit 31 of the pawn slot says whether queens remain);
/// the table's own mask, sized by the thread count, takes the low ones.
const SLOT_BITS: usize = 0x7FFF_FFFF;
/// Piece index meaning "no piece" in row indices.
pub const NO_PIECE: usize = 12;
const ROW_PIECES: usize = 13;
/// "No captured piece" in the capture table (a quiet queen promotion, en passant).
const NO_VICTIM: usize = 6;
/// Rows of the continuation table: `[node in check][capture][piece or none][to]`.
const CONT_ROWS: usize = 4 * ROW_PIECES * 64;
/// Rows of the continuation-correction table: `[piece or none][to]`.
const CORR_ROWS: usize = ROW_PIECES * 64;

/// One `[piece][to]` row.
pub type PieceTo = [[i16; 64]; 12];
/// One `[piece][to]` row of a shared table.
pub type SharedPieceTo = [[AtomicI16; 64]; 12];

/// Entry `at` (= piece * 64 + to) of a shared row, for readers that hold the row.
#[inline(always)]
pub fn shared_at(row: &SharedPieceTo, at: usize) -> i32 {
    i32::from(row.as_flattened()[at].load(Relaxed))
}

/// The tables have fixed lengths and are indexed with values the compiler can bound (a
/// square's index masked to 0..64, a key masked to the table), so most reads and writes
/// need no bounds check.
#[inline(always)]
fn sq(s: Square) -> usize {
    s.idx() & 63
}

/// A zeroed table of `N` `T`s on the heap, built without a copy on the stack.
fn table<T: Clone, const N: usize>(zero: T) -> Box<[T; N]> {
    match vec![zero; N].into_boxed_slice().try_into() {
        Ok(t) => t,
        Err(_) => unreachable!("vec! gives exactly N elements"),
    }
}

/// Index of a continuation-history row.
#[inline(always)]
pub fn cont_row(in_check: bool, capture: bool, piece: usize, to: usize) -> u32 {
    (((in_check as usize * 2 + capture as usize) * ROW_PIECES + piece) * 64 + to) as u32
}
/// The row of "no move" (root, null move).
pub const CONT_SENTINEL: u32 = (NO_PIECE * 64) as u32;

#[inline(always)]
pub fn corr_row(piece: usize, to: usize) -> u32 {
    (piece * 64 + to) as u32
}
pub const CORR_SENTINEL: u32 = (NO_PIECE * 64) as u32;

#[inline(always)]
pub fn gravity(entry: &mut i16, bonus: i32, limit: i32) {
    let b = bonus.clamp(-limit, limit);
    let v = i32::from(*entry);
    *entry = (v + b - v * b.abs() / limit) as i16;
}

/// `gravity` on a shared entry: a plain load and store, so a concurrent update can be lost.
#[inline(always)]
fn gravity_shared(entry: &AtomicI16, bonus: i32, limit: i32) {
    let mut v = entry.load(Relaxed);
    gravity(&mut v, bonus, limit);
    entry.store(v, Relaxed);
}

fn shared_rows(n: usize) -> Arc<[SharedPieceTo]> {
    (0..n).map(|_| std::array::from_fn(|_| std::array::from_fn(|_| AtomicI16::new(0)))).collect()
}

/// The continuation, pawn and correction histories of one pool, shared by its workers.
/// Each worker's `Histories` holds its own handles to the tables and their masks, so a
/// lookup costs no more pointer hops than a table of its own. The continuation table's
/// length does not depend on the thread count, so it keeps its fixed length.
pub struct SharedHistories {
    cont: Arc<[SharedPieceTo; CONT_ROWS]>,
    pawn: Arc<[SharedPieceTo]>,
    corr: Arc<[[AtomicI16; 5]]>,
    pawn_mask: usize,
    corr_mask: usize,
}

impl SharedHistories {
    /// Tables for `threads` threads, cleared.
    pub fn new(threads: usize) -> Arc<SharedHistories> {
        let p = Self::scale(threads);
        let shared = SharedHistories {
            cont: match shared_rows(CONT_ROWS).try_into() {
                Ok(t) => t,
                Err(_) => unreachable!("shared_rows gives exactly CONT_ROWS rows"),
            },
            pawn: shared_rows(PAWN_SIZE * p),
            corr: (0..CORR_SIZE * p).map(|_| std::array::from_fn(|_| AtomicI16::new(0))).collect(),
            pawn_mask: PAWN_SIZE * p - 1,
            corr_mask: CORR_SIZE * p - 1,
        };
        shared.clear();
        Arc::new(shared)
    }

    /// P: the size multiple of the pawn and correction tables for `threads` threads.
    pub fn scale(threads: usize) -> usize {
        threads.max(1).next_power_of_two()
    }

    /// Whether these tables are sized for `threads` threads.
    pub fn fits(&self, threads: usize) -> bool {
        self.corr_mask + 1 == CORR_SIZE * Self::scale(threads)
    }

    /// New game.
    pub fn clear(&self) {
        let fill = |rows: &[SharedPieceTo], v: i16| {
            rows.iter().flatten().flatten().for_each(|e| e.store(v, Relaxed));
        };
        fill(&self.pawn, -1292);
        fill(&*self.cont, -553);
        self.corr.iter().flatten().for_each(|e| e.store(-5, Relaxed));
    }
}

/// Bundle fields of the correction table.
const C_PAWN: usize = 0; // and 1: with queens
const C_MINOR: usize = 2;
const C_NPW: usize = 3;
const C_NPB: usize = 4;

/// `[piece][to][to is attacked][captured type or none]`.
type CaptureTable = [[[[i16; 7]; 2]; 64]; 12];

pub struct Histories {
    main: Box<[[i16; MOVES]; 2]>,
    low_ply: Box<[[i16; MOVES]; LOW_PLY_SIZE]>,
    capture: Box<CaptureTable>,
    cont_corr: Box<[PieceTo; CORR_ROWS]>,
    pub tt_move: i16,
    /// The shared tables (`shared`'s, held directly) and their masks.
    cont: Arc<[SharedPieceTo; CONT_ROWS]>,
    pawn: Arc<[SharedPieceTo]>,
    corr: Arc<[[AtomicI16; 5]]>,
    pawn_mask: usize,
    corr_mask: usize,
    shared: Arc<SharedHistories>,
}

#[inline(always)]
fn capture_entry(
    t: &mut CaptureTable,
    piece: Piece,
    to: Square,
    attacked: bool,
    victim: Option<PieceType>,
) -> &mut i16 {
    &mut t[piece.idx()][sq(to)][attacked as usize][victim.map_or(NO_VICTIM, |v| v.idx())]
}

/// A hash of the knights and bishops of both colours (the minor-piece correction key).
#[inline]
pub fn minor_key(pos: &Position) -> u64 {
    let n = pos.pieces(PieceType::Knight);
    let b = pos.pieces(PieceType::Bishop);
    let w = pos.color_bb(Color::White);
    mix((n & w) ^ 0x9E37_79B9_7F4A_7C15)
        ^ mix((n & !w) ^ 0xC2B2_AE3D_27D4_EB4F).rotate_left(17)
        ^ mix((b & w) ^ 0x1656_67B1_9E37_79F9).rotate_left(31)
        ^ mix((b & !w) ^ 0x27D4_EB2F_1656_67C5).rotate_left(47)
}

#[inline(always)]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 31;
    x = x.wrapping_mul(0x7FB5_D329_728E_A185);
    x ^= x >> 27;
    x = x.wrapping_mul(0x81DA_DEF4_BC2D_D44D);
    x ^ (x >> 33)
}

/// The pawn history's index of `pos`, before the table's own mask.
#[inline(always)]
pub fn pawn_index(pos: &Position) -> usize {
    (pos.pawn_key() >> 1) as usize
}

/// Stack slot `s` (at least `OFF - 1`: a node's or its parent's), with its range made
/// known to the compiler so that `stack[s - 6..=s]` needs no bounds checks. Changes nothing.
#[inline(always)]
fn slot(s: usize) -> usize {
    debug_assert!((OFF - 1..STACK_SIZE).contains(&s));
    s.clamp(6, STACK_SIZE - 1)
}

#[inline(always)]
fn is_ok(mv: Move) -> bool {
    mv.is_some() && mv != Move::NULL
}

impl Histories {
    /// Histories of their own (one thread), cleared.
    pub fn new() -> Box<Histories> {
        Self::with_shared(SharedHistories::new(1))
    }

    /// Histories that use `shared`'s tables (left as they are); the rest cleared.
    pub fn with_shared(shared: Arc<SharedHistories>) -> Box<Histories> {
        let mut h = Box::new(Histories {
            main: table([0; MOVES]),
            low_ply: table([0; MOVES]),
            capture: Box::new([[[[0; 7]; 2]; 64]; 12]),
            cont_corr: table([[0; 64]; 12]),
            tt_move: 0,
            cont: Arc::clone(&shared.cont),
            pawn: Arc::clone(&shared.pawn),
            corr: Arc::clone(&shared.corr),
            pawn_mask: shared.pawn_mask,
            corr_mask: shared.corr_mask,
            shared,
        });
        h.clear_own();
        h
    }

    /// Use `shared`'s tables from now on (the pool's, when its thread count changes).
    pub fn share(&mut self, shared: &Arc<SharedHistories>) {
        self.cont = Arc::clone(&shared.cont);
        self.pawn = Arc::clone(&shared.pawn);
        self.corr = Arc::clone(&shared.corr);
        self.pawn_mask = shared.pawn_mask;
        self.corr_mask = shared.corr_mask;
        self.shared = Arc::clone(shared);
    }

    pub fn shared(&self) -> &Arc<SharedHistories> {
        &self.shared
    }

    /// New game: this thread's tables and the shared ones.
    pub fn clear(&mut self) {
        self.clear_own();
        self.shared.clear();
    }

    /// This thread's tables only.
    pub fn clear_own(&mut self) {
        self.main.as_flattened_mut().fill(-5);
        self.capture.as_flattened_mut().as_flattened_mut().as_flattened_mut().fill(-731);
        self.tt_move = -40;
        self.cont_corr.fill([[5; 64]; 12]);
        self.low_ply.as_flattened_mut().fill(105);
    }

    /// Start of every search.
    pub fn new_search(&mut self) {
        self.low_ply.as_flattened_mut().fill(105);
        for v in self.main.as_flattened_mut().iter_mut() {
            *v = (i32::from(*v) * 720 / 1024) as i16;
        }
    }

    // ---- reads -------------------------------------------------------------------------

    #[inline(always)]
    pub fn main(&self, us: Color, mv: Move) -> i32 {
        i32::from(self.main[us.idx()][mv.raw() as usize])
    }
    #[inline(always)]
    pub fn low_ply(&self, ply: usize, mv: Move) -> i32 {
        i32::from(self.low_ply[ply][mv.raw() as usize])
    }
    #[inline(always)]
    pub fn capture(&self, piece: Piece, to: Square, attacked: bool, victim: Option<PieceType>) -> i32 {
        i32::from(self.capture[piece.idx()][sq(to)][attacked as usize][victim.map_or(NO_VICTIM, |v| v.idx())])
    }
    #[inline(always)]
    pub fn cont(&self, row: u32, piece: Piece, to: Square) -> i32 {
        i32::from(self.cont[row as usize][piece.idx()][sq(to)].load(Relaxed))
    }

    /// Whole rows, for a reader that looks up many moves' entries in the same rows (the
    /// picker's quiet scoring): `[move]` of the main and low-ply tables, `[piece][to]` of
    /// the continuation and pawn tables (shared: read their entries with `shared_at`).
    #[inline(always)]
    pub fn main_row(&self, us: Color) -> &[i16; MOVES] {
        &self.main[us.idx()]
    }
    #[inline(always)]
    pub fn low_ply_row(&self, ply: usize) -> &[i16; MOVES] {
        &self.low_ply[ply]
    }
    #[inline(always)]
    pub fn cont_row(&self, row: u32) -> &SharedPieceTo {
        &self.cont[row as usize]
    }
    #[inline(always)]
    pub fn pawn_row(&self, index: usize) -> &SharedPieceTo {
        &self.pawn[index & self.pawn_mask]
    }

    #[inline(always)]
    pub fn pawn(&self, index: usize, piece: Piece, to: Square) -> i32 {
        i32::from(self.pawn[index & self.pawn_mask][piece.idx()][sq(to)].load(Relaxed))
    }

    // ---- writes ------------------------------------------------------------------------

    #[inline(always)]
    pub fn update_main(&mut self, us: Color, mv: Move, bonus: i32) {
        gravity(&mut self.main[us.idx()][mv.raw() as usize], bonus, MAIN_LIMIT);
    }
    #[inline(always)]
    pub fn update_capture(
        &mut self,
        piece: Piece,
        to: Square,
        attacked: bool,
        victim: Option<PieceType>,
        bonus: i32,
    ) {
        gravity(capture_entry(&mut self.capture, piece, to, attacked, victim), bonus, CAPTURE_LIMIT);
    }
    #[inline(always)]
    pub fn update_pawn(&mut self, index: usize, piece: Piece, to: Square, bonus: i32) {
        gravity_shared(&self.pawn[index & self.pawn_mask][piece.idx()][sq(to)], bonus, PAWN_LIMIT);
    }
    #[inline(always)]
    pub fn update_tt_move(&mut self, bonus: i32) {
        gravity(&mut self.tt_move, bonus, TT_MOVE_LIMIT);
    }

    /// The continuation entries of (`piece`, `to`) played at stack slot `s`, after the moves
    /// 1, 2, 3, 4 and 6 plies before it (only 1 and 2 if that node was in check), with
    /// per-ply weights and more weight the more of them already agree.
    pub(crate) fn update_cont(
        &mut self,
        stack: &[StackEntry; STACK_SIZE],
        s: usize,
        piece: Piece,
        to: Square,
        bonus: i32,
    ) {
        const PLIES: [(usize, i64); 5] = [(1, 511), (2, 345), (3, 151), (4, 257), (6, 203)];
        const AGREE: [i64; 6] = [95, 98, 113, 108, 123, 119];
        let s = slot(s);
        let mut positive = 0;
        for (i, weight) in PLIES {
            if stack[s].in_check && i > 2 {
                break;
            }
            let prev = &stack[s - i];
            if is_ok(prev.current_move) {
                let entry = &self.cont[prev.cont_row as usize][piece.idx()][sq(to)];
                let mut v = entry.load(Relaxed);
                if v > 0 {
                    positive += 1;
                }
                let b =
                    (i64::from(bonus) * weight * AGREE[positive] / 65536) as i32 + if i < 2 { 73 } else { 0 };
                gravity(&mut v, b, CONT_LIMIT);
                entry.store(v, Relaxed);
            }
        }
    }

    /// A quiet move's bonus or malus at the node in stack slot `s` (ply `s - OFF`).
    pub(crate) fn update_quiet(
        &mut self,
        pos: &Position,
        stack: &[StackEntry; STACK_SIZE],
        s: usize,
        mv: Move,
        bonus: i32,
    ) {
        let us = pos.side_to_move();
        self.update_main(us, mv, bonus);
        let ply = s - OFF;
        if ply < LOW_PLY_SIZE {
            gravity(&mut self.low_ply[ply][mv.raw() as usize], bonus * 734 / 1024, MAIN_LIMIT);
        }
        let piece = pos.moved_piece(mv);
        self.update_cont(stack, s, piece, mv.to(), bonus * 795 / 1024);
        let scale = if bonus > -5 { 1056 } else { 423 };
        self.update_pawn(pawn_index(pos), piece, mv.to(), bonus * scale / 1024);
    }

    // ---- correction --------------------------------------------------------------------

    /// Where `pos` sits in the correction table, before the table's own mask: pawn (top
    /// bit: queens remain), minor, White's and Black's non-pawn entries. Computed once per
    /// node.
    #[inline(always)]
    pub(crate) fn corr_slots(pos: &Position) -> [u32; 4] {
        Self::slots_with_minor(pos, Self::minor_slot(pos))
    }

    /// `corr_slots` of `child`, reached from `parent` (whose slots are `parent_slots`) by
    /// a move or a pass. The minor-piece key is four hashes from scratch; when the knights
    /// and bishops stand where they stood, it is the parent's, and only the side to move
    /// (the slot's lowest bit) changes.
    #[inline(always)]
    pub(crate) fn corr_slots_after(parent: &Position, parent_slots: [u32; 4], child: &Position) -> [u32; 4] {
        let minors = |p: &Position| {
            let n = p.pieces(PieceType::Knight);
            let b = p.pieces(PieceType::Bishop);
            (n, b, (n | b) & p.color_bb(Color::White))
        };
        // The three bitboards determine all four inputs of `minor_key`.
        let minor = if minors(child) == minors(parent) {
            debug_assert_eq!(child.side_to_move(), parent.side_to_move().flip());
            parent_slots[1] ^ 1
        } else {
            Self::minor_slot(child)
        };
        Self::slots_with_minor(child, minor)
    }

    // The side to move flips the lowest bit of each slot: each side learns its own
    // corrections.
    #[inline(always)]
    fn minor_slot(pos: &Position) -> u32 {
        ((minor_key(pos) as usize ^ pos.side_to_move().idx()) & SLOT_BITS) as u32
    }

    #[inline(always)]
    fn slots_with_minor(pos: &Position, minor: u32) -> [u32; 4] {
        let m = SLOT_BITS;
        let queens = (pos.pieces(PieceType::Queen) != 0) as u32;
        let stm = pos.side_to_move().idx();
        [
            ((pos.pawn_key() as usize ^ stm) & m) as u32 | queens << 31,
            minor,
            ((pos.non_pawn_key(Color::White) as usize ^ stm) & m) as u32,
            ((pos.non_pawn_key(Color::Black) as usize ^ stm) & m) as u32,
        ]
    }

    /// The correction of the node at stack slot `s`, in 1/131072 eval units.
    pub(crate) fn correction_value(
        &self,
        pos: &Position,
        slots: [u32; 4],
        stack: &[StackEntry; STACK_SIZE],
        s: usize,
    ) -> i32 {
        let s = slot(s);
        // The mask also drops the queens bit of the pawn slot.
        let [p, mi, w, b] = slots.map(|x| x as usize & self.corr_mask);
        let queens = (slots[0] >> 31) as usize;
        let at = |i: usize, field: usize| i32::from(self.corr[i][field].load(Relaxed));
        let pcv = at(p, C_PAWN + queens);
        let micv = at(mi, C_MINOR);
        let wnpcv = at(w, C_NPW);
        let bnpcv = at(b, C_NPB);
        let m = stack[s - 1].current_move;
        let cntcv = if is_ok(m) {
            match pos.piece_on(m.to()) {
                Some(pc) => {
                    let at = |back: usize| {
                        i32::from(
                            self.cont_corr[stack[s - back].cont_corr_row as usize][pc.idx()][sq(m.to())],
                        )
                    };
                    8335 * at(2) + 8337 * at(4) + 6237 * at(6)
                }
                None => 76511,
            }
        } else {
            76511
        };
        14120 * pcv + 9650 * micv + 12401 * (wnpcv + bnpcv) + cntcv
    }

    pub(crate) fn update_correction(
        &mut self,
        pos: &Position,
        stack: &[StackEntry; STACK_SIZE],
        s: usize,
        bonus: i32,
    ) {
        let s = slot(s);
        let slots = stack[s].corr_slots;
        let [p, mi, w, b] = slots.map(|x| x as usize & self.corr_mask);
        let queens = (slots[0] >> 31) as usize;
        gravity_shared(&self.corr[p][C_PAWN + queens], bonus, CORR_LIMIT);
        gravity_shared(&self.corr[mi][C_MINOR], bonus * 144 / 128, CORR_LIMIT);
        gravity_shared(&self.corr[w][C_NPW], bonus * 179 / 128, CORR_LIMIT);
        gravity_shared(&self.corr[b][C_NPB], bonus * 179 / 128, CORR_LIMIT);
        let m = stack[s - 1].current_move;
        if is_ok(m) {
            if let Some(pc) = pos.piece_on(m.to()) {
                let to = m.to().idx();
                for (back, scale) in [(2, 124), (4, 70), (6, 32)] {
                    let row = stack[s - back].cont_corr_row as usize;
                    gravity(&mut self.cont_corr[row][pc.idx()][to], bonus * scale / 128, CORR_LIMIT);
                }
            }
        }
    }
}

/// The static eval `raw` corrected by `cv` (from `correction_value`), kept off the
/// decisive range.
#[inline(always)]
pub fn corrected(raw: Value, cv: i32) -> Value {
    (raw + cv / 131072).clamp(-VALUE_EVAL_MAX, VALUE_EVAL_MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gravity_stays_within_its_limit() {
        let mut e = 0i16;
        for sign in [1, -1, 1] {
            for _ in 0..500 {
                gravity(&mut e, sign * 100_000, MAIN_LIMIT);
                assert!(i32::from(e).abs() <= MAIN_LIMIT);
            }
            assert_eq!(i32::from(e), sign * MAIN_LIMIT);
        }
    }
}
