//! FEN parsing and printing.
//!
//! Accepts the 6-field FEN and also the 4-field form (no clocks: halfmove 0, fullmove 1).
//! Extra whitespace between fields is fine.
//! Rejects (Err): wrong rank/file counts, unknown letters, not exactly one king per side,
//! pawns on rank 1 or 8, the side not to move in check, bad side/castling/ep syntax.
//! Repairs silently (a GUI may send these; refusing a position mid-game is worse):
//! castling rights whose king or rook is not on its start square are dropped; an ep
//! square is kept only under the ep rule in board/mod.rs. So `to_fen` may differ from
//! the input in those two fields only.

use std::fmt::Write;

use super::{FenError, Position};
use crate::types::*;

impl Position {
    pub fn from_fen(fen: &str) -> Result<Position, FenError> {
        let fields: Vec<_> = fen.split_whitespace().collect();
        let (placement, side, castling, ep, halfmove, fullmove) = match fields.as_slice() {
            &[pieces, side, rights, ep] => (pieces, side, rights, ep, 0, 1),
            &[pieces, side, rights, ep, half, full] => {
                let half = parse_clock(half)?;
                let full = parse_clock(full)?;
                if full == 0 {
                    return Err(FenError("fullmove number must be positive".into()));
                }
                (pieces, side, rights, ep, half, full)
            }
            _ => return Err(FenError("expected four or six fields".into())),
        };
        let stm = match side {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err(FenError("invalid side to move".into())),
        };
        let mut pos = Position { stm, halfmove, fullmove, ..Self::empty() };
        let mut ranks = placement.split('/');
        for rank in (0..8).rev() {
            let row = ranks.next().ok_or_else(|| FenError("missing rank".into()))?;
            let mut file = 0;
            let mut after_digit = false;
            for ch in row.chars() {
                if ('1'..='8').contains(&ch) && !after_digit {
                    file += ch as u8 - b'0';
                    after_digit = true;
                } else if let Some(piece) = Piece::from_char(ch) {
                    if file >= 8 {
                        return Err(FenError("too many files".into()));
                    }
                    pos.put(Square::new(file, rank), piece);
                    file += 1;
                    after_digit = false;
                } else {
                    return Err(FenError(format!("invalid placement character {ch}")));
                }
                if file > 8 {
                    return Err(FenError("too many files".into()));
                }
            }
            if file != 8 {
                return Err(FenError("rank must contain eight files".into()));
            }
        }
        if ranks.next().is_some() {
            return Err(FenError("too many ranks".into()));
        }
        pos.check_placement().map_err(FenError)?;

        if castling != "-" {
            for ch in castling.chars() {
                let bit = match ch {
                    'K' => CastlingRights::WHITE_KING,
                    'Q' => CastlingRights::WHITE_QUEEN,
                    'k' => CastlingRights::BLACK_KING,
                    'q' => CastlingRights::BLACK_QUEEN,
                    _ => return Err(FenError("invalid castling field".into())),
                };
                if pos.castling.has(bit) {
                    return Err(FenError("duplicate castling right".into()));
                }
                pos.castling.0 |= bit;
            }
            pos.castling.0 &= pos.supported_rights().0;
        }
        if ep != "-" {
            let sq = Square::parse(ep)
                .filter(|s| matches!(s.rank(), 2 | 5))
                .ok_or_else(|| FenError("invalid en passant square".into()))?;
            pos.ep = Some(sq).filter(|&s| pos.can_capture_ep(s));
        }
        pos.key ^= pos.state_key();
        pos.checkers = pos.current_checkers();
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut fen = String::with_capacity(90);
        for rank in (0..8).rev() {
            if rank < 7 {
                fen.push('/');
            }
            let mut empty = 0;
            for file in 0..8 {
                if let Some(piece) = self.piece_on(Square::new(file, rank)) {
                    if empty > 0 {
                        fen.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    fen.push(piece.to_char());
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                fen.push((b'0' + empty) as char);
            }
        }
        let side = if self.stm == Color::White { 'w' } else { 'b' };
        write!(fen, " {side} {} ", self.castling).unwrap();
        if let Some(sq) = self.ep {
            write!(fen, "{sq}").unwrap();
        } else {
            fen.push('-');
        }
        write!(fen, " {} {}", self.halfmove, self.fullmove).unwrap();
        fen
    }
}

fn parse_clock(field: &str) -> Result<u16, FenError> {
    if !field.bytes().all(|b| b.is_ascii_digit()) {
        return Err(FenError(format!("invalid clock {field}")));
    }
    field.parse().map_err(|_| FenError(format!("clock out of range: {field}")))
}
