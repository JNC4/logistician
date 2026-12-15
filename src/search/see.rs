//! Static exchange evaluation.
//!
//! `see_ge(pos, mv, threshold)` answers "does `mv` win at least `threshold` material once
//! both sides have finished capturing on its destination square?". Each side may stop
//! capturing whenever that suits it better, and always recaptures with its least valuable
//! piece. Sliders hidden behind a capturing piece join in as soon as it leaves (x-rays,
//! through `Position::attackers_to` with a shrinking occupancy).
//!
//! Details:
//! - Promotions: the moving pawn becomes the promoted piece (it gains the difference and
//!   that piece is what the opponent can take back), and a pawn recapturing on the first
//!   or eighth rank becomes a queen.
//! - En passant takes a pawn from beside the destination; that pawn's square empties too.
//! - Pins: a piece pinned to its own king by a slider that is still on the board may only
//!   capture along the pin line. Pins are read from the current occupancy at every step,
//!   so they appear and disappear as pieces leave. A king may capture only if the other
//!   side then has no piece, pinned or not, that attacks the square.
//! - Castling exchanges nothing: its value is 0.
//! - Values are `SEE_VALUE` (a pawn is 100).

use crate::attacks;
use crate::board::Position;
use crate::types::*;

/// Material values for exchanges, indexed by `PieceType::idx()`: Stockfish's piece values
/// (208/781/825/1276/2538) scaled to a pawn of 100, so the search's thresholds, converted
/// from Stockfish's by 100/208, keep their meaning for every piece. The king's value only
/// orders it last among capturers: it is never captured.
pub const SEE_VALUE: [Value; 6] = [100, 375, 397, 613, 1220, 20_000];

/// The exchange value of a piece type.
#[inline(always)]
pub const fn see_value(pt: PieceType) -> Value {
    SEE_VALUE[pt.idx()]
}

const PROMO_GAIN: Value = SEE_VALUE[PieceType::Queen.idx()] - SEE_VALUE[PieceType::Pawn.idx()];

/// Least valuable first: the order in which a side commits its capturers.
const BY_VALUE: [PieceType; 6] = [
    PieceType::Pawn,
    PieceType::Knight,
    PieceType::Bishop,
    PieceType::Rook,
    PieceType::Queen,
    PieceType::King,
];

/// True if the static exchange that `mv` starts gains at least `threshold` for the side
/// to move. `mv` must be legal in `pos`; quiet moves are allowed (they gain nothing and
/// may lose the moved piece).
pub fn see_ge(pos: &Position, mv: Move, threshold: Value) -> bool {
    if mv.is_castle() {
        return 0 >= threshold;
    }
    let us = pos.side_to_move();
    let from = mv.from();
    let to = mv.to();
    let to_bb = to.bb();

    let mut occ = (pos.occupied() ^ from.bb()) | to_bb;
    let mut gain = 0;
    if mv.is_en_passant() {
        occ ^= Square::new(to.file(), from.rank()).bb();
        gain = see_value(PieceType::Pawn);
    } else if let Some(victim) = pos.piece_on(to) {
        gain = see_value(victim.piece_type());
    }
    // The piece that now stands on `to`, for the opponent to take.
    let mut on_to = pos.moved_piece(mv).piece_type();
    if let Some(promo) = mv.promotion() {
        gain += see_value(promo) - see_value(PieceType::Pawn);
        on_to = promo;
    }

    // Only pawns reaching the first or eighth rank promote, so only there can a recapture
    // gain more than the piece it takes.
    let promo_rank = to_bb & (RANK_1 | RANK_8) != 0;
    let max_bonus = if promo_rank { PROMO_GAIN } else { 0 };

    // The exchange as a game. `side` is to move; `margin` is how far `side` is past its
    // goal if it stops now: us wants gain >= threshold, them wants gain <= threshold - 1,
    // so the two views are related by m_them = -m_us - 1. `victim` is the value of the
    // piece on `to`.
    let mut side = !us;
    let mut margin = threshold - gain - 1;
    let mut victim = see_value(on_to);
    // The loop's first two tests, before the attackers are looked up: many calls end here.
    if margin >= 0 {
        return side == us;
    }
    if margin + victim + max_bonus < 0 {
        return side != us;
    }
    let mut attackers = pos.attackers_to(to, occ);
    let diagonal = pos.pieces(PieceType::Bishop) | pos.pieces(PieceType::Queen);
    let orthogonal = pos.pieces(PieceType::Rook) | pos.pieces(PieceType::Queen);

    loop {
        // Stopping already meets `side`'s goal.
        if margin >= 0 {
            return side == us;
        }
        // Even taking the piece on `to` (and promoting) cannot meet it: the opponent
        // would stop right after.
        if margin + victim + max_bonus < 0 {
            return side != us;
        }

        // With no attacker left, `side` stops whatever the pins are (no scan).
        let mine = attackers & pos.color_bb(side);
        if mine == 0 {
            return side != us;
        }
        let mine = mine & !pinned_off_line(pos, side, to, occ, diagonal, orthogonal);
        let Some((sq, pt)) = least_valuable(pos, mine) else {
            return side != us;
        };

        occ ^= sq.bb();
        attackers |= match pt {
            PieceType::Pawn | PieceType::Bishop => attacks::bishop_attacks(to, occ) & diagonal,
            PieceType::Rook => attacks::rook_attacks(to, occ) & orthogonal,
            PieceType::Queen | PieceType::King => {
                (attacks::bishop_attacks(to, occ) & diagonal) | (attacks::rook_attacks(to, occ) & orthogonal)
            }
            PieceType::Knight => 0,
        };
        attackers &= occ;

        if pt == PieceType::King && attackers & pos.color_bb(!side) != 0 {
            // The king would step into check: it cannot take, and `side` has nothing else.
            return side != us;
        }

        let promotes = pt == PieceType::Pawn && promo_rank;
        let bonus = if promotes { PROMO_GAIN } else { 0 };
        margin = -(margin + victim + bonus) - 1;
        victim = if promotes { see_value(PieceType::Queen) } else { see_value(pt) };
        side = !side;
    }
}

/// The least valuable piece in `set` (all of one colour) and its type.
#[inline]
fn least_valuable(pos: &Position, set: Bitboard) -> Option<(Square, PieceType)> {
    if set == 0 {
        return None;
    }
    for pt in BY_VALUE {
        let bb = set & pos.pieces(pt);
        if bb != 0 {
            return Some((lsb(bb), pt));
        }
    }
    None
}

/// `side`'s pieces that are pinned to their king, with occupancy `occ`, by an enemy slider
/// still on the board, and so may not move to `to`: it is off their pin line.
#[inline]
fn pinned_off_line(
    pos: &Position,
    side: Color,
    to: Square,
    occ: Bitboard,
    diagonal: Bitboard,
    orthogonal: Bitboard,
) -> Bitboard {
    let king = pos.king_square(side);
    // Pieces that captured have left their squares (occ); `to` holds whichever piece
    // captured last, never an original slider of this position.
    let enemy = pos.color_bb(!side) & occ & !to.bb();
    let snipers = enemy
        & ((attacks::rook_attacks(king, 0) & orthogonal) | (attacks::bishop_attacks(king, 0) & diagonal));
    let mut off_line = 0;
    for sniper in squares(snipers) {
        let blockers = attacks::between(king, sniper) & occ;
        if blockers != 0
            && !more_than_one(blockers)
            && blockers & pos.color_bb(side) != 0
            && attacks::line(king, sniper) & to.bb() == 0
        {
            off_line |= blockers;
        }
    }
    off_line
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen;

    #[test]
    fn values_order_pieces() {
        for w in BY_VALUE.windows(2) {
            assert!(see_value(w[0]) <= see_value(w[1]));
        }
        assert_eq!(PROMO_GAIN, 1120);
    }

    #[test]
    fn every_legal_move_has_a_finite_answer() {
        crate::init();
        let pos = Position::from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
            .unwrap();
        for &mv in movegen::legal_moves(&pos).iter() {
            // Monotone in the threshold.
            let mut last = true;
            for t in (-1000..=1000).step_by(50) {
                let now = see_ge(&pos, mv, t);
                assert!(last || !now, "{mv}: see_ge not monotone at {t}");
                last = now;
            }
        }
    }
}
