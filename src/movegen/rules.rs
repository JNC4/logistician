//! King safety and pawn geometry shared by generation and single-move validation.
use crate::attacks::{between, bishop_attacks, line, pawn_attacks, rook_attacks};
use crate::board::Position;
use crate::types::*;

pub(super) struct Masks {
    king: Square,
    evasions: Bitboard,
    pinned: Bitboard,
}

impl Masks {
    /// Called for non-king moves after ruling out double check.
    pub(super) fn new(pos: &Position) -> Self {
        let us = pos.side_to_move();
        let king = pos.king_square(us);
        let checkers = pos.checkers();
        let evasions = if checkers == 0 { !0 } else { checkers | between(king, lsb(checkers)) };

        // With friendly pieces transparent the first enemy on each ray can pin.
        // Exactly one friendly blocker between that slider and the king is pinned.
        let enemy = pos.color_bb(!us);
        let queens = pos.pieces(PieceType::Queen);
        let diagonal = bishop_attacks(king, enemy) & (pos.pieces(PieceType::Bishop) | queens);
        let straight = rook_attacks(king, enemy) & (pos.pieces(PieceType::Rook) | queens);
        let mut pinned = 0;
        for slider in squares((diagonal | straight) & enemy) {
            let blockers = between(king, slider) & pos.color_bb(us);
            if !more_than_one(blockers) {
                pinned |= blockers;
            }
        }
        Self { king, evasions, pinned }
    }

    pub(super) fn targets(&self, from: Square) -> Bitboard {
        if self.pinned & from.bb() == 0 {
            self.evasions
        } else {
            self.evasions & line(self.king, from)
        }
    }
}

pub(super) fn king_safe_on(pos: &Position, to: Square) -> bool {
    let us = pos.side_to_move();
    let occ = pos.occupied() ^ pos.king_square(us).bb();
    pos.attackers_to(to, occ) & pos.color_bb(!us) == 0
}

/// `safe(sq)`: would our king stand safely on `sq` (`king_safe_on`, or an equivalent the
/// caller already knows)? Asked only when not in check.
pub(super) fn castle(pos: &Position, flag: u16, safe: impl Fn(Square) -> bool) -> Option<Move> {
    let us = pos.side_to_move();
    let (right, rook, transit, dest) = match flag {
        Move::CASTLE_KING => (CastlingRights::WHITE_KING, Square::H1, Square::F1, Square::G1),
        Move::CASTLE_QUEEN => (CastlingRights::WHITE_QUEEN, Square::A1, Square::D1, Square::C1),
        _ => return None,
    };
    if !pos.castling().has(right << (2 * us.idx())) || pos.in_check() {
        return None;
    }
    // Position maintains rights only for a king and rook on their home squares.
    let from = Square::E1.relative(us);
    let to = dest.relative(us);
    if between(from, rook.relative(us)) & pos.occupied() != 0 || !safe(transit.relative(us)) || !safe(to) {
        return None;
    }
    Some(Move::new(from, to, flag))
}

/// Unobstructed forward destinations. A double push may interpose even when the
/// single push does not, so the caller applies its evasion mask after this step.
pub(super) fn pawn_pushes(pos: &Position, from: Square) -> Bitboard {
    let us = pos.side_to_move();
    let step = us.sign() * 8;
    let single = Square::from_index((from.raw() as i32 + step) as usize);
    if pos.occupied() & single.bb() != 0 {
        return 0;
    }
    if from.relative(us).rank() == 1 {
        let double = Square::from_index((single.raw() as i32 + step) as usize);
        single.bb() | (double.bb() & !pos.occupied())
    } else {
        single.bb()
    }
}

/// En passant can remove a checking pawn, interpose, or expose a slider through
/// either vacated square. Test attacks with the exact resulting occupancy.
pub(super) fn ep_safe(pos: &Position, from: Square, to: Square) -> bool {
    let us = pos.side_to_move();
    if pos.ep_square() != Some(to) || pawn_attacks(us, from) & to.bb() == 0 {
        return false;
    }
    let victim = Square::new(to.file(), from.rank());
    if to.relative(us).rank() != 5
        || pos.piece_on(to).is_some()
        || pos.piece_on(victim) != Some(Piece::new(!us, PieceType::Pawn))
    {
        return false;
    }
    let taken = victim.bb();
    let occ = (pos.occupied() & !(taken | from.bb())) | to.bb();
    pos.attackers_to(pos.king_square(us), occ) & pos.color_bb(!us) & !taken == 0
}
