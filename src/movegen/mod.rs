//! Legal move generation.
//!
//! - The generator produces fully LEGAL moves (pin and check masks), so search never
//!   plays an illegal move and never needs a separate legality test for generated moves.
//! - Kinds partition the legal moves: `Noisy` = moves with `Move::is_noisy()` (captures,
//!   en passant, capture-promotions, quiet queen promotions); `Quiet` = all others
//!   (quiet moves, double pushes, castling, quiet under-promotions); `All` = both.
//! - In check, the same kinds apply to the evasions (there is no separate Evasions kind).
//! - `generate` APPENDS to the list; it never clears it.
//! - Standard chess only (no Chess960).

mod rules;

use crate::attacks::{king_attacks, pawn_attacks, piece_attacks};
use crate::board::Position;
use crate::types::*;
use rules::{castle, ep_safe, king_safe_on, pawn_pushes, Masks};
use std::mem::MaybeUninit;

/// Upper bound on legal moves in any chess position (the known maximum is 218).
pub const MAX_MOVES: usize = 256;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum GenKind {
    All,
    Noisy,
    Quiet,
}

/// A fixed-capacity list of moves, on the stack. The storage past `len` is never read, so
/// it is left uninitialised: every node builds a list, and zeroing it would cost more than
/// the moves it holds.
#[derive(Clone)]
pub struct MoveList {
    /// Invariant: `moves[..len]` are initialised.
    moves: [MaybeUninit<Move>; MAX_MOVES],
    len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> MoveList {
        // Only `len` is written. A struct literal would be a constant whose uninitialised
        // bytes the compiler fills with zeros, to make one memset of the whole list.
        let mut list = MaybeUninit::<MoveList>::uninit();
        let p = list.as_mut_ptr();
        // SAFETY: `len` is written through a raw pointer to its field (no reference to
        // uninitialised memory is made), and `moves` may stay uninitialised.
        unsafe {
            std::ptr::addr_of_mut!((*p).len).write(0);
            list.assume_init()
        }
    }

    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        debug_assert!(self.len < MAX_MOVES);
        self.moves[self.len] = MaybeUninit::new(m);
        self.len += 1;
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        let init = &self.moves[..self.len];
        // SAFETY: `moves[..len]` are initialised (every entry below `len` was written by
        // `push`; `truncate` and `clear` only lower `len`), and `MaybeUninit<Move>` has the
        // layout of `Move`.
        unsafe { &*(init as *const [MaybeUninit<Move>] as *const [Move]) }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        let init = &mut self.moves[..self.len];
        // SAFETY: as in `as_slice`; writes through the slice keep the entries initialised.
        unsafe { &mut *(init as *mut [MaybeUninit<Move>] as *mut [Move]) }
    }

    #[inline(always)]
    pub fn iter(&self) -> std::slice::Iter<'_, Move> {
        self.as_slice().iter()
    }

    pub fn contains(&self, m: Move) -> bool {
        self.as_slice().contains(&m)
    }
}

impl Default for MoveList {
    fn default() -> Self {
        MoveList::new()
    }
}

impl std::ops::Index<usize> for MoveList {
    type Output = Move;
    #[inline(always)]
    fn index(&self, i: usize) -> &Move {
        &self.as_slice()[i]
    }
}

impl<'a> IntoIterator for &'a MoveList {
    type Item = &'a Move;
    type IntoIter = std::slice::Iter<'a, Move>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

// Traverse both colours' moves in the same order relative to the side to move.
fn move_squares(bb: Bitboard, us: Color) -> impl Iterator<Item = Square> {
    let relative = if us == Color::White { bb } else { bb.swap_bytes() };
    squares(relative).map(move |sq| sq.relative(us))
}

/// `generate`'s kind as a compile-time constant, so each kind gets its own code (Stockfish
/// generates each kind with its own instantiation; ours is written from that idea).
const ALL: u8 = 0;
const NOISY: u8 = 1;
const QUIET: u8 = 2;

/// Append every legal move of `kind` in `pos` to `list`.
pub fn generate(pos: &Position, kind: GenKind, list: &mut MoveList) {
    match kind {
        GenKind::All => generate_kind::<ALL>(pos, list, None),
        GenKind::Noisy => generate_kind::<NOISY>(pos, list, None),
        GenKind::Quiet => generate_kind::<QUIET>(pos, list, None),
    }
}

/// `generate(pos, GenKind::Quiet, list)` for a caller that already has `attacked`, the
/// squares the opponent attacks with the current occupancy: the king's moves and castling
/// read their safety from it instead of looking up attackers square by square. `pos` must
/// not be in check. Then no enemy slider's line runs through our king, so lifting the king
/// off the board (as `king_safe_on` does) adds no attacked square, and the two agree.
pub fn generate_quiets(pos: &Position, attacked: Bitboard, list: &mut MoveList) {
    debug_assert!(!pos.in_check());
    generate_kind::<QUIET>(pos, list, Some(attacked));
}

/// The flag of an ordinary (not pawn, not castling) move to `to`.
#[inline(always)]
fn plain_flag<const K: u8>(enemy: Bitboard, to: Square) -> u16 {
    match K {
        NOISY => Move::CAPTURE,
        QUIET => Move::QUIET,
        _ => ((enemy >> to.idx()) as u16 & 1) * Move::CAPTURE,
    }
}

/// The moves, in this order: king; castling (king side, queen side); pawns one by one in
/// side-relative square order, each with its pushes (single, double) and then its captures
/// (towards the a-file first); en passant; knights, bishops, rooks, queens, each piece's
/// destinations in side-relative square order. Search results depend on this order.
#[inline(always)]
fn generate_kind<const K: u8>(pos: &Position, list: &mut MoveList, attacked: Option<Bitboard>) {
    let us = pos.side_to_move();
    let enemy = pos.color_bb(!us);
    let occ = pos.occupied();
    let targets = match K {
        ALL => !pos.color_bb(us),
        QUIET => !occ,
        _ => enemy,
    };
    let king = pos.king_square(us);
    let safe = |to: Square| attacked.map_or_else(|| king_safe_on(pos, to), |a| a & to.bb() == 0);
    for to in move_squares(king_attacks(king) & targets & !attacked.unwrap_or(0), us) {
        if attacked.is_some() || king_safe_on(pos, to) {
            list.push(Move::new(king, to, plain_flag::<K>(enemy, to)));
        }
    }
    if more_than_one(pos.checkers()) {
        return;
    }
    if K != NOISY {
        for flag in [Move::CASTLE_KING, Move::CASTLE_QUEEN] {
            if let Some(mv) = castle(pos, flag, safe) {
                list.push(mv);
            }
        }
    }
    let masks = Masks::new(pos);
    pawn_moves::<K>(pos, us, enemy, &masks, list);
    if K != QUIET {
        if let Some(to) = pos.ep_square() {
            let candidates = pawn_attacks(!us, to) & pos.pieces_of(us, PieceType::Pawn);
            for from in move_squares(candidates, us) {
                if ep_safe(pos, from, to) {
                    list.push(Move::new(from, to, Move::EN_PASSANT));
                }
            }
        }
    }
    piece_moves::<K>(pos, us, PieceType::Knight, targets, enemy, &masks, list);
    piece_moves::<K>(pos, us, PieceType::Bishop, targets, enemy, &masks, list);
    piece_moves::<K>(pos, us, PieceType::Rook, targets, enemy, &masks, list);
    piece_moves::<K>(pos, us, PieceType::Queen, targets, enemy, &masks, list);
}

/// Moves of `us`'s pieces of type `pt` (a knight or slider; a constant at each call).
#[inline(always)]
fn piece_moves<const K: u8>(
    pos: &Position,
    us: Color,
    pt: PieceType,
    targets: Bitboard,
    enemy: Bitboard,
    masks: &Masks,
    list: &mut MoveList,
) {
    let occ = pos.occupied();
    for from in move_squares(pos.pieces_of(us, pt), us) {
        let moves = piece_attacks(pt, us, from, occ) & targets & masks.targets(from);
        for to in move_squares(moves, us) {
            list.push(Move::new(from, to, plain_flag::<K>(enemy, to)));
        }
    }
}

/// Pawn pushes and captures. The destinations of all pawns are found set-wise (as Stockfish
/// does), then each pawn that has one is visited in side-relative order and its moves are
/// appended in the order `generate` documents.
#[inline(always)]
fn pawn_moves<const K: u8>(pos: &Position, us: Color, enemy: Bitboard, masks: &Masks, list: &mut MoveList) {
    let pawns = pos.pieces_of(us, PieceType::Pawn);
    let empty = !pos.occupied();
    let white = us == Color::White;
    let up = |bb: Bitboard| if white { bb << 8 } else { bb >> 8 };
    let down = |bb: Bitboard| if white { bb >> 8 } else { bb << 8 };
    let promoting = pawns & if white { RANK_7 } else { RANK_2 };
    let third = if white { RANK_3 } else { RANK_6 };
    // Single and double push destinations (before pins and check evasions).
    let single = up(if K == NOISY { promoting } else { pawns }) & empty;
    let double = if K == NOISY { 0 } else { up(single & third) & empty };
    let mut movers = down(single) | down(down(double));
    if K != QUIET {
        // Pawns attacking an enemy piece: the squares an enemy pawn would attack them from.
        movers |= crate::attacks::pawn_attacks_bb(!us, enemy) & pawns;
    }
    let step: isize = if white { 8 } else { -8 };
    for from in move_squares(movers, us) {
        let allowed = masks.targets(from);
        let promotes = promoting & from.bb() != 0;
        let one = Square::from_index((from.idx() as isize + step) as usize);
        if (K != NOISY || promotes) && single & allowed & one.bb() != 0 {
            pawn_push::<K>(list, from, one, promotes);
        }
        if K != NOISY && !promotes {
            let two = Square::from_index((one.idx() as isize + step) as usize);
            if double & allowed & two.bb() != 0 {
                list.push(Move::new(from, two, Move::DOUBLE_PUSH));
            }
        }
        if K != QUIET {
            // Both captures stand on one rank, so lowest square first is towards the a-file
            // for either side.
            for to in squares(pawn_attacks(us, from) & enemy & allowed) {
                if promotes {
                    for flag in Move::PROMO_CAPTURE_KNIGHT..=Move::PROMO_CAPTURE_QUEEN {
                        list.push(Move::new(from, to, flag));
                    }
                } else {
                    list.push(Move::new(from, to, Move::CAPTURE));
                }
            }
        }
    }
}

/// A single push: plain, or the promotions of `K` (all four, the queen's alone as noisy, the
/// under-promotions as quiet), knight first.
#[inline(always)]
fn pawn_push<const K: u8>(list: &mut MoveList, from: Square, to: Square, promotes: bool) {
    if !promotes {
        list.push(Move::new(from, to, Move::QUIET));
        return;
    }
    let (first, last) = match K {
        ALL => (Move::PROMO_KNIGHT, Move::PROMO_QUEEN),
        NOISY => (Move::PROMO_QUEEN, Move::PROMO_QUEEN),
        _ => (Move::PROMO_KNIGHT, Move::PROMO_ROOK),
    };
    for flag in first..=last {
        list.push(Move::new(from, to, flag));
    }
}

/// All legal moves.
pub fn legal_moves(pos: &Position) -> MoveList {
    let mut list = MoveList::new();
    generate(pos, GenKind::All, &mut list);
    list
}

/// True iff `mv` is in `legal_moves(pos)`. Reject invalid encodings before doing
/// king-safety work. This examines just the supplied move.
pub fn is_legal(pos: &Position, mv: Move) -> bool {
    let us = pos.side_to_move();
    let from = mv.from();
    let to = mv.to();
    let Some(pc) = pos.piece_on(from) else { return false };
    if pc.color() != us || pos.color_bb(us) & to.bb() != 0 {
        return false;
    }
    let pt = pc.piece_type();
    if mv.is_castle() {
        return pt == PieceType::King && castle(pos, mv.flag(), |sq| king_safe_on(pos, sq)) == Some(mv);
    }
    if mv.is_en_passant() {
        return pt == PieceType::Pawn && !more_than_one(pos.checkers()) && ep_safe(pos, from, to);
    }
    let capture = pos.color_bb(!us) & to.bb() != 0;
    let base_flag = if capture { Move::CAPTURE } else { Move::QUIET };
    if pt == PieceType::Pawn {
        let geometry = if capture { pawn_attacks(us, from) } else { pawn_pushes(pos, from) };
        if geometry & to.bb() == 0 {
            return false;
        }
        let flag = if to.relative(us).rank() == 7 {
            // All four promotion choices are legal on the same squares.
            base_flag | Move::PROMO_KNIGHT | (mv.flag() & 3)
        } else if from.rank().abs_diff(to.rank()) == 2 {
            Move::DOUBLE_PUSH
        } else {
            base_flag
        };
        if mv.flag() != flag {
            return false;
        }
    } else {
        if mv.flag() != base_flag || piece_attacks(pt, us, from, pos.occupied()) & to.bb() == 0 {
            return false;
        }
        if pt == PieceType::King {
            return king_safe_on(pos, to);
        }
    }
    !more_than_one(pos.checkers()) && Masks::new(pos).targets(from) & to.bb() != 0
}

/// The legal move whose UCI text is `s` ("e2e4", "e7e8q", "e1g1"), or None.
pub fn parse_uci(pos: &Position, s: &str) -> Option<Move> {
    let from = Square::parse(s.get(..2)?)?;
    let to = Square::parse(s.get(2..4)?)?;
    let promotion = match s.get(4..)? {
        "" => None,
        "n" => Some(PieceType::Knight),
        "b" => Some(PieceType::Bishop),
        "r" => Some(PieceType::Rook),
        "q" => Some(PieceType::Queen),
        _ => return None,
    };
    legal_moves(pos)
        .iter()
        .copied()
        .find(|mv| mv.from() == from && mv.to() == to && mv.promotion() == promotion)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-pawn-at-a-time generator: the reference for the order of the moves.
    fn append_pawn_reference(list: &mut MoveList, kind: GenKind, from: Square, to: Square, capture: bool) {
        if to.rank() == 0 || to.rank() == 7 {
            let first = if capture { Move::PROMO_CAPTURE_KNIGHT } else { Move::PROMO_KNIGHT };
            for flag in first..first + 4 {
                let mv = Move::new(from, to, flag);
                if kind == GenKind::All || (kind == GenKind::Noisy) == mv.is_noisy() {
                    list.push(mv);
                }
            }
        } else {
            let flag = if capture {
                Move::CAPTURE
            } else if from.rank().abs_diff(to.rank()) == 2 {
                Move::DOUBLE_PUSH
            } else {
                Move::QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    fn generate_reference(pos: &Position, kind: GenKind, list: &mut MoveList) {
        let us = pos.side_to_move();
        let enemy = pos.color_bb(!us);
        let targets = match kind {
            GenKind::All => !pos.color_bb(us),
            GenKind::Quiet => !pos.occupied(),
            GenKind::Noisy => enemy,
        };
        let king = pos.king_square(us);
        for to in move_squares(king_attacks(king) & targets, us) {
            if king_safe_on(pos, to) {
                let flag = if enemy & to.bb() != 0 { Move::CAPTURE } else { Move::QUIET };
                list.push(Move::new(king, to, flag));
            }
        }
        if more_than_one(pos.checkers()) {
            return;
        }
        if kind != GenKind::Noisy {
            for flag in [Move::CASTLE_KING, Move::CASTLE_QUEEN] {
                if let Some(mv) = castle(pos, flag, |sq| king_safe_on(pos, sq)) {
                    list.push(mv);
                }
            }
        }
        let masks = Masks::new(pos);
        for from in move_squares(pos.pieces_of(us, PieceType::Pawn), us) {
            let allowed = masks.targets(from);
            if kind != GenKind::Noisy || from.relative(us).rank() == 6 {
                for to in move_squares(pawn_pushes(pos, from) & allowed, us) {
                    append_pawn_reference(list, kind, from, to, false);
                }
            }
            if kind != GenKind::Quiet {
                for to in move_squares(pawn_attacks(us, from) & enemy & allowed, us) {
                    append_pawn_reference(list, kind, from, to, true);
                }
            }
        }
        if kind != GenKind::Quiet {
            if let Some(to) = pos.ep_square() {
                let candidates = pawn_attacks(!us, to) & pos.pieces_of(us, PieceType::Pawn);
                for from in move_squares(candidates, us) {
                    if ep_safe(pos, from, to) {
                        list.push(Move::new(from, to, Move::EN_PASSANT));
                    }
                }
            }
        }
        for pt in [PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen] {
            for from in move_squares(pos.pieces_of(us, pt), us) {
                let moves = piece_attacks(pt, us, from, pos.occupied()) & targets & masks.targets(from);
                for to in move_squares(moves, us) {
                    let flag = if enemy & to.bb() != 0 { Move::CAPTURE } else { Move::QUIET };
                    list.push(Move::new(from, to, flag));
                }
            }
        }
    }

    /// Every kind gives the reference's moves in the reference's order, at every node of
    /// small perft trees from positions with promotions, en passant, castling, pins and checks.
    #[test]
    fn same_moves_in_the_same_order_as_the_reference() {
        crate::init();
        fn walk(pos: &Position, depth: u32, checked: &mut u64) {
            for kind in [GenKind::All, GenKind::Noisy, GenKind::Quiet] {
                let (mut new, mut reference) = (MoveList::new(), MoveList::new());
                generate(pos, kind, &mut new);
                generate_reference(pos, kind, &mut reference);
                assert_eq!(new.as_slice(), reference.as_slice(), "{kind:?} in {}", pos.to_fen());
                *checked += 1;
            }
            if !pos.in_check() {
                let them = !pos.side_to_move();
                let attacked = (0..64).map(Square::from_index).filter(|&sq| pos.is_attacked_by(sq, them));
                let attacked = attacked.fold(0, |bb, sq| bb | sq.bb());
                let (mut with, mut plain) = (MoveList::new(), MoveList::new());
                generate_quiets(pos, attacked, &mut with);
                generate(pos, GenKind::Quiet, &mut plain);
                assert_eq!(
                    with.as_slice(),
                    plain.as_slice(),
                    "quiets with the attack map in {}",
                    pos.to_fen()
                );
            }
            if depth > 0 {
                for &mv in legal_moves(pos).iter() {
                    walk(&pos.make_move(mv), depth - 1, checked);
                }
            }
        }
        let fens = [
            crate::board::START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1",
            "4k3/8/8/K2pP2q/8/8/8/8 w - d6 0 1",
        ];
        let mut checked = 0;
        for fen in fens {
            walk(&Position::from_fen(fen).unwrap(), 3, &mut checked);
        }
        assert!(checked > 500_000, "{checked}");
    }

    #[test]
    fn promotion_flags_by_kind() {
        crate::init();
        for (to, capture, kind, flags) in [
            (Square::E8, false, GenKind::Quiet, &[8, 9, 10][..]),
            (Square::E8, false, GenKind::Noisy, &[11]),
            (Square::F8, true, GenKind::Quiet, &[]),
            (Square::F8, true, GenKind::Noisy, &[12, 13, 14, 15]),
        ] {
            let mut list = MoveList::new();
            append_pawn_reference(&mut list, kind, Square::E7, to, capture);
            assert!(list.iter().map(|mv| mv.flag()).eq(flags.iter().copied()));
        }
    }
}
