//! Staged move picker, modelled on Stockfish's.
//!
//! Main search, not in check: the TT move (if legal); captures and queen promotions by
//! capture history + 7 x the victim's value, each yielded only if its SEE clears
//! -score/18 (else set aside as bad); quiets by their histories (main, pawn, continuation
//! at 1, 2, 3, 4 and 6 plies, low ply) plus terms for escaping or entering a square
//! attacked by a lesser piece and for a safe direct check, the best sorted first; quiets
//! scoring at most -14000 are set aside too; then the bad captures and the bad quiets.
//! `skip_quiets` drops every quiet not yet yielded.
//!
//! In check: every evasion, captures first by victim, then quiets by main and the first
//! continuation history. Quiescence, not in check: every capture and queen promotion,
//! sorted, good or bad. ProbCut: captures whose SEE clears a threshold.
//!
//! The picker holds no references: the position and histories are passed to `next`.

use crate::attacks;
use crate::board::Position;
use crate::movegen::{self, GenKind, MoveList};
use crate::types::*;
use std::mem::MaybeUninit;
use std::ptr::addr_of_mut;

use super::history::{pawn_index, shared_at, Histories, LOW_PLY_SIZE};
use super::see::see_ge;

/// Stockfish's piece values (P N B R Q K), the scale of its move-ordering terms.
pub const PIECE_VALUE: [i32; 6] = [208, 781, 825, 1276, 2538, 0];

#[inline(always)]
pub fn piece_value(pt: Option<PieceType>) -> i32 {
    pt.map_or(0, |p| PIECE_VALUE[p.idx()])
}

/// Stockfish SEE units (pawn 208) to ours (pawn 100).
#[inline(always)]
pub const fn see_units(v: i32) -> i32 {
    v * 100 / 208
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Tt,
    Init,
    GoodCapture,
    GoodQuiet,
    BadMoves,
    QSearch,
    Evasion,
    ProbCut,
}

/// The squares the opponent attacks, gathered by attacker value: `[pawns, pawns and minors,
/// pawns, minors and rooks, every piece]`. The last is "does the opponent attack this
/// square?" for every square at once (attacks are symmetric: a piece on `a` attacks `b`
/// exactly when the same kind of piece on `b` would attack `a`, the pawn's direction
/// reversed).
fn threats_of(pos: &Position) -> [Bitboard; 4] {
    let them = pos.side_to_move().flip();
    let occ = pos.occupied();
    let pawns = attacks::pawn_attacks_bb(them, pos.pieces_of(them, PieceType::Pawn));
    let mut minors = pawns;
    for sq in squares(pos.pieces_of(them, PieceType::Knight)) {
        minors |= attacks::knight_attacks(sq);
    }
    for sq in squares(pos.pieces_of(them, PieceType::Bishop)) {
        minors |= attacks::bishop_attacks(sq, occ);
    }
    let mut rooks = minors;
    for sq in squares(pos.pieces_of(them, PieceType::Rook)) {
        rooks |= attacks::rook_attacks(sq, occ);
    }
    let mut all = rooks | attacks::king_attacks(pos.king_square(them));
    for sq in squares(pos.pieces_of(them, PieceType::Queen)) {
        all |= attacks::bishop_attacks(sq, occ) | attacks::rook_attacks(sq, occ);
    }
    [pawns, minors, rooks, all]
}

/// Does `mv` (legal in `pos`) give check?
pub(crate) fn gives_check(pos: &Position, mv: Move) -> bool {
    if mv.is_castle() || mv.is_en_passant() {
        return pos.make_move(mv).in_check();
    }
    let us = pos.side_to_move();
    let king = pos.king_square(us.flip()).bb();
    let (from, to) = (mv.from(), mv.to());
    let occ = (pos.occupied() & !from.bb()) | to.bb();
    let piece = mv.promotion().unwrap_or_else(|| pos.moved_piece(mv).piece_type());
    if attacks::piece_attacks(piece, us, to, occ) & king != 0 {
        return true;
    }
    let ours = pos.color_bb(us) & !from.bb();
    let queens = pos.pieces(PieceType::Queen);
    let diagonal = ours & (pos.pieces(PieceType::Bishop) | queens);
    let straight = ours & (pos.pieces(PieceType::Rook) | queens);
    let ksq = lsb(king);
    attacks::bishop_attacks(ksq, occ) & diagonal != 0 || attacks::rook_attacks(ksq, occ) & straight != 0
}

/// What it takes to give check in a position: the squares from which each piece type
/// attacks the enemy king, and our pieces whose move uncovers one of our sliders.
#[derive(Clone, Copy)]
pub struct CheckInfo {
    pub squares: [Bitboard; 6],
    blockers: Bitboard,
    king: Square,
}

impl CheckInfo {
    pub fn of(pos: &Position) -> CheckInfo {
        let us = pos.side_to_move();
        let them = us.flip();
        let king = pos.king_square(them);
        let occ = pos.occupied();
        let diagonal = attacks::bishop_attacks(king, occ);
        let straight = attacks::rook_attacks(king, occ);
        let ours = pos.color_bb(us);
        let first = ours & (diagonal | straight);
        let xray = occ ^ first;
        let queens = pos.pieces(PieceType::Queen);
        let snipers = ours
            & ((attacks::bishop_attacks(king, xray) & (queens | pos.pieces(PieceType::Bishop)))
                | (attacks::rook_attacks(king, xray) & (queens | pos.pieces(PieceType::Rook))));
        let mut blockers = 0;
        for slider in squares(snipers) {
            blockers |= attacks::between(king, slider) & first;
        }
        CheckInfo {
            squares: [
                attacks::pawn_attacks(them, king),
                attacks::knight_attacks(king),
                diagonal,
                straight,
                diagonal | straight,
                0,
            ],
            blockers,
            king,
        }
    }

    /// Does `mv` (legal in `pos`) give check?
    #[inline]
    pub fn gives_check(&self, pos: &Position, mv: Move) -> bool {
        if mv.is_castle() || mv.is_en_passant() || mv.is_promotion() {
            return gives_check(pos, mv);
        }
        let (from, to) = (mv.from(), mv.to());
        let pt = pos.moved_piece(mv).piece_type();
        self.squares[pt.idx()] & to.bb() != 0
            || (self.blockers & from.bb() != 0 && attacks::line(from, self.king) & to.bb() == 0)
    }
}

// Compare both halves of each bitonic merge in parallel. The lane pattern and
// direction are compile-time constants, allowing SIMD shuffles and min/max.
#[inline(always)]
fn compare_lanes<const N: usize, const WIDTH: usize, const GAP: usize>(a: [i32; N]) -> [i32; N] {
    std::array::from_fn(|i| {
        let other = a[i ^ GAP];
        if (i & WIDTH == 0) == (i & GAP == 0) {
            a[i].min(other)
        } else {
            a[i].max(other)
        }
    })
}

fn sort_keys<const N: usize>(keys: &mut [i32]) {
    let mut a = [i32::MAX; N];
    a[..keys.len()].copy_from_slice(keys);
    a = compare_lanes::<N, 2, 1>(a);
    a = compare_lanes::<N, 4, 2>(a);
    a = compare_lanes::<N, 4, 1>(a);
    if N >= 8 {
        a = compare_lanes::<N, 8, 4>(a);
        a = compare_lanes::<N, 8, 2>(a);
        a = compare_lanes::<N, 8, 1>(a);
    }
    if N >= 16 {
        a = compare_lanes::<N, 16, 8>(a);
        a = compare_lanes::<N, 16, 4>(a);
        a = compare_lanes::<N, 16, 2>(a);
        a = compare_lanes::<N, 16, 1>(a);
    }
    if N >= 32 {
        a = compare_lanes::<N, 32, 16>(a);
        a = compare_lanes::<N, 32, 8>(a);
        a = compare_lanes::<N, 32, 4>(a);
        a = compare_lanes::<N, 32, 2>(a);
        a = compare_lanes::<N, 32, 1>(a);
    }
    keys.copy_from_slice(&a[..keys.len()]);
}

pub struct MovePicker {
    stage: Stage,
    first: Stage,
    tt_move: Move,
    depth: Depth,
    ply: usize,
    threshold: Value,
    cont: [u32; 6],
    skip_quiets: bool,
    moves: MoveList,
    /// The ordering key of each move-list index. Left uninitialised by `make` (zeroing
    /// 1 KB at every node costs more than the scoring). Invariant: every key is written
    /// before it is read. `0..end` by the scorer of the stage that set `end` (`Init`, the
    /// quiets from `cur`), and the set-aside prefix `0..end_bad` by `set_aside`, which only
    /// writes below `cur`; `BadMoves` reads `0..end_bad` and `skip_quiets` only lowers both.
    order: [MaybeUninit<i32>; movegen::MAX_MOVES],
    cur: usize,
    end: usize,
    end_bad: usize,
    end_bad_captures: usize,
    checks: Option<CheckInfo>,
    /// `threats_of` the picker's position, computed when first needed.
    threats: Option<[Bitboard; 4]>,
    prev_sq: Option<Square>,
}

impl MovePicker {
    /// Main search (depth > 0) or quiescence (depth <= 0). `cont` = continuation rows of
    /// the moves 1..=6 plies before the node.
    pub fn new(pos: &Position, tt_move: Move, depth: Depth, ply: usize, cont: [u32; 6]) -> MovePicker {
        let first = if pos.in_check() {
            Stage::Evasion
        } else if depth > 0 {
            Stage::GoodCapture
        } else {
            Stage::QSearch
        };
        let use_tt = tt_move.is_some() && movegen::is_legal(pos, tt_move);
        Self::make(if use_tt { Stage::Tt } else { Stage::Init }, first, tt_move, depth, ply, 0, cont)
    }

    /// ProbCut: captures with SEE >= `threshold` (our SEE units). Not in check.
    pub fn probcut(pos: &Position, tt_move: Move, threshold: Value) -> MovePicker {
        let use_tt = tt_move.is_some() && tt_move.is_noisy() && movegen::is_legal(pos, tt_move);
        let stage = if use_tt { Stage::Tt } else { Stage::Init };
        Self::make(stage, Stage::ProbCut, tt_move, 0, 0, threshold, [0; 6])
    }

    fn make(
        stage: Stage,
        first: Stage,
        tt_move: Move,
        depth: Depth,
        ply: usize,
        threshold: Value,
        cont: [u32; 6],
    ) -> MovePicker {
        // Every field but `order` is written. A struct literal would give `order` as an
        // uninitialised constant, and the compiler would zero it in one memset with the
        // fields after it.
        let mut mp = MaybeUninit::<MovePicker>::uninit();
        let p = mp.as_mut_ptr();
        // SAFETY: each field is written through a raw pointer to it (no reference to
        // uninitialised memory is made); `order` is an array of `MaybeUninit` and may stay
        // uninitialised, so after these writes the picker is initialised.
        unsafe {
            addr_of_mut!((*p).stage).write(stage);
            addr_of_mut!((*p).first).write(first);
            addr_of_mut!((*p).tt_move).write(tt_move);
            addr_of_mut!((*p).depth).write(depth);
            addr_of_mut!((*p).ply).write(ply);
            addr_of_mut!((*p).threshold).write(threshold);
            addr_of_mut!((*p).cont).write(cont);
            addr_of_mut!((*p).skip_quiets).write(false);
            addr_of_mut!((*p).moves).write(MoveList::new());
            addr_of_mut!((*p).cur).write(0);
            addr_of_mut!((*p).end).write(0);
            addr_of_mut!((*p).end_bad).write(0);
            addr_of_mut!((*p).end_bad_captures).write(0);
            addr_of_mut!((*p).checks).write(None);
            addr_of_mut!((*p).threats).write(None);
            addr_of_mut!((*p).prev_sq).write(None);
            mp.assume_init()
        }
    }

    /// Does the opponent attack `sq` in `pos` (the picker's position)? Answered from the
    /// node's attack map, built once: a node asks for each capture it scores and again for
    /// each capture or check it searches.
    #[inline]
    pub fn attacked(&mut self, pos: &Position, sq: Square) -> bool {
        let attacked = self.threats(pos)[3] & sq.bb() != 0;
        debug_assert_eq!(attacked, pos.is_attacked_by(sq, pos.side_to_move().flip()));
        attacked
    }

    #[inline]
    fn threats(&mut self, pos: &Position) -> &[Bitboard; 4] {
        self.threats.get_or_insert_with(|| threats_of(pos))
    }

    /// The check squares and blockers of `pos` (the picker's position), computed once.
    #[inline]
    pub fn checks(&mut self, pos: &Position) -> &CheckInfo {
        self.checks.get_or_insert_with(|| CheckInfo::of(pos))
    }

    pub(crate) fn set_previous_destination(&mut self, prev_sq: Option<Square>) {
        self.prev_sq = prev_sq;
    }

    pub fn skip_quiets(&mut self) {
        self.skip_quiets = true;
        if matches!(self.stage, Stage::GoodQuiet | Stage::BadMoves) {
            self.end_bad = self.end_bad_captures;
            self.end = self.end_bad_captures;
        }
    }

    /// Inlined into the search's move loops: with the stage changes out of line (`init`,
    /// `start_quiets`) the per-move part is small, and a call costs more than it.
    #[inline(always)]
    pub fn next(&mut self, pos: &Position, hist: &Histories) -> Option<Move> {
        loop {
            match self.stage {
                Stage::Tt => {
                    self.stage = Stage::Init;
                    return Some(self.tt_move);
                }
                Stage::Init => self.init(pos, hist),
                Stage::GoodCapture => {
                    while self.cur < self.end {
                        let (mv, score) = self.ranked_move();
                        self.cur += 1;
                        if mv == self.tt_move {
                            continue;
                        }
                        if see_ge(pos, mv, see_units(-score / 18)) {
                            return Some(mv);
                        }
                        self.set_aside(mv);
                    }
                    self.end_bad_captures = self.end_bad;
                    if self.skip_quiets {
                        self.start_bad();
                    } else {
                        self.start_quiets(pos, hist);
                    }
                }
                Stage::GoodQuiet => {
                    while self.cur < self.end {
                        let (mv, score) = self.ranked_move();
                        self.cur += 1;
                        if mv == self.tt_move {
                            continue;
                        }
                        if score > -14000 {
                            return Some(mv);
                        }
                        self.set_aside(mv);
                    }
                    self.start_bad();
                }
                Stage::BadMoves => {
                    if self.cur >= self.end {
                        return None;
                    }
                    let mv = Move::from_raw(self.key(self.cur) as u16);
                    self.cur += 1;
                    return Some(mv);
                }
                Stage::QSearch | Stage::Evasion => {
                    while self.cur < self.end {
                        let (mv, _) = self.ranked_move();
                        self.cur += 1;
                        if mv != self.tt_move {
                            return Some(mv);
                        }
                    }
                    return None;
                }
                Stage::ProbCut => {
                    while self.cur < self.end {
                        let (mv, _) = self.ranked_move();
                        self.cur += 1;
                        if mv != self.tt_move && see_ge(pos, mv, self.threshold) {
                            return Some(mv);
                        }
                    }
                    return None;
                }
            }
        }
    }

    /// Generate, score and sort the stage's first moves (the captures, or the evasions).
    /// Not inlined, like `start_quiets`: each runs once per node, and inside `next`, which
    /// runs once per move, their code would make every call save more registers.
    #[inline(never)]
    fn init(&mut self, pos: &Position, hist: &Histories) {
        self.moves.clear();
        if self.first == Stage::Evasion {
            movegen::generate(pos, GenKind::All, &mut self.moves);
            self.score_evasions(pos, hist);
        } else {
            movegen::generate(pos, GenKind::Noisy, &mut self.moves);
            if self.first == Stage::QSearch {
                self.score_qsearch_captures(pos);
            } else {
                self.score_captures(pos, hist);
            }
        }
        self.cur = 0;
        self.end_bad = 0;
        self.end = self.moves.len();
        self.sort(0, self.end, i32::MIN);
        self.stage = self.first;
    }

    /// Generate, score and sort the quiets after the good captures.
    #[inline(never)]
    fn start_quiets(&mut self, pos: &Position, hist: &Histories) {
        self.moves.truncate(self.end_bad);
        // Never in check here (evasions have their own stage), as `generate_quiets` needs.
        let attacked = self.threats(pos)[3];
        movegen::generate_quiets(pos, attacked, &mut self.moves);
        self.cur = self.end_bad;
        self.end = self.moves.len();
        self.score_quiets(pos, hist);
        self.sort(self.cur, self.end, -3560 * self.depth);
        self.stage = Stage::GoodQuiet;
    }

    /// The key at index `i < end` (see `order`).
    #[inline(always)]
    fn key(&self, i: usize) -> i32 {
        debug_assert!(i < self.end);
        // SAFETY: indices below `end` hold written keys (the invariant on `order`).
        unsafe { self.order[i].assume_init() }
    }

    /// The keys `begin..end`, all written (the invariant on `order`).
    #[inline(always)]
    fn keys_mut(&mut self, begin: usize, end: usize) -> &mut [i32] {
        debug_assert!(end <= self.end);
        let keys = &mut self.order[begin..end];
        // SAFETY: indices below `end` hold written keys, and `MaybeUninit<i32>` has the
        // layout of `i32`.
        unsafe { &mut *(keys as *mut [MaybeUninit<i32>] as *mut [i32]) }
    }

    #[inline]
    fn ranked_move(&self) -> (Move, i32) {
        let key = self.key(self.cur);
        (self.moves[key as u8 as usize], -(key >> 8))
    }

    #[inline]
    fn set_aside(&mut self, mv: Move) {
        // The consumed prefix can hold deferred moves directly, even after the next
        // generation stage reuses the move list.
        self.order[self.end_bad] = MaybeUninit::new(i32::from(mv.raw()));
        self.end_bad += 1;
    }

    fn start_bad(&mut self) {
        self.cur = 0;
        self.end = self.end_bad;
        self.stage = Stage::BadMoves;
    }

    /// Sort `begin..end` so that the moves scoring at least `limit` come first, best first.
    fn sort(&mut self, begin: usize, end: usize, limit: i32) {
        let order = self.keys_mut(begin, end);
        let mut count = order.len();
        if limit != i32::MIN {
            count = 0;
            // All generator indices fit in the low byte of an ordering key.
            let last_key = limit.saturating_mul(-256) | 255;
            for p in 0..order.len() {
                let qualifies = order[p] <= last_key;
                let destination = std::hint::select_unpredictable(qualifies, count, p);
                order.swap(destination, p);
                count += usize::from(qualifies);
            }
        }
        let prefix = &mut order[..count];
        match count {
            0 | 1 => {}
            2 => {
                if prefix[0] > prefix[1] {
                    prefix.swap(0, 1);
                }
            }
            3..=4 => sort_keys::<4>(prefix),
            5..=8 => sort_keys::<8>(prefix),
            9..=16 => sort_keys::<16>(prefix),
            17..=32 => sort_keys::<32>(prefix),
            _ => prefix.sort_unstable(),
        }
    }

    /// Scores fit in signed 24 bits. The generator index breaks ties, so an unstable
    /// sort gives exactly the same order as a stable descending sort of the scores.
    #[inline]
    fn rank(score: i32, i: usize) -> i32 {
        const { assert!(movegen::MAX_MOVES <= 256) };
        debug_assert!(score.abs() < 1 << 23 && i < 256);
        (-score << 8) | i as i32
    }

    fn score_captures(&mut self, pos: &Position, hist: &Histories) {
        if self.moves.is_empty() {
            return;
        }
        let attacked = self.threats(pos)[3];
        for i in 0..self.moves.len() {
            let mv = self.moves[i];
            let to = mv.to();
            let victim = pos.piece_on(to).map(|p| p.piece_type());
            let score = hist.capture(pos.moved_piece(mv), to, attacked & to.bb() != 0, victim)
                + 7 * piece_value(victim);
            self.order[i] = MaybeUninit::new(Self::rank(score, i));
        }
    }

    fn score_qsearch_captures(&mut self, pos: &Position) {
        for (i, &mv) in self.moves.iter().enumerate() {
            let victim = piece_value(pos.captured_piece(mv));
            let attacker = PIECE_VALUE[pos.moved_piece(mv).piece_type().idx()];
            let recapture = if Some(mv.to()) == self.prev_sq { 800 } else { 0 };
            self.order[i] = MaybeUninit::new(Self::rank(4 * victim - attacker / 8 + recapture, i));
        }
    }

    fn score_evasions(&mut self, pos: &Position, hist: &Histories) {
        let us = pos.side_to_move();
        for i in 0..self.moves.len() {
            let mv = self.moves[i];
            let score = if mv.is_noisy() {
                piece_value(pos.piece_on(mv.to()).map(|p| p.piece_type())) + (1 << 20)
            } else {
                hist.main(us, mv) + hist.cont(self.cont[0], pos.moved_piece(mv), mv.to())
            };
            self.order[i] = MaybeUninit::new(Self::rank(score, i));
        }
    }

    fn score_quiets(&mut self, pos: &Position, hist: &Histories) {
        let us = pos.side_to_move();
        // For each of our piece types, the squares a less valuable enemy piece attacks.
        let [pawns, minors, rooks, _] = *self.threats(pos);
        let lesser = [0, pawns, pawns, minors, rooks, 0];
        let check_squares = self.checks(pos).squares;
        // The rows every quiet move of the node reads, looked up once.
        let main = hist.main_row(us);
        let pawn = hist.pawn_row(pawn_index(pos));
        let cont = [0, 1, 2, 3, 5].map(|back| hist.cont_row(self.cont[back]));
        let low_ply = (self.ply < LOW_PLY_SIZE).then(|| hist.low_ply_row(self.ply));
        for i in self.cur..self.end {
            let mv = self.moves[i];
            let (from, to) = (mv.from(), mv.to());
            let pc = pos.moved_piece(mv);
            let pt = pc.piece_type().idx();
            // One offset into each piece-to row, computed once for the six rows read.
            let at = pc.idx() * 64 + to.idx();
            let mut v = 2 * i32::from(main[mv.raw() as usize]) + 2 * shared_at(pawn, at);
            for row in cont {
                v += shared_at(row, at);
            }
            let threat = 20 * ((lesser[pt] & from.bb() != 0) as i32 - (lesser[pt] & to.bb() != 0) as i32);
            v += PIECE_VALUE[pt] * threat;
            if let Some(row) = low_ply {
                v += 8 * i32::from(row[mv.raw() as usize]) / (1 + self.ply as i32);
            }
            if check_squares[pt] & to.bb() != 0 && see_ge(pos, mv, see_units(-75)) {
                v += 16384;
            }
            self.order[i] = MaybeUninit::new(Self::rank(v, i));
        }
    }
}
