//! Reversible-move key table for spotting a repetition one move ahead (method of Marcel van
//! Kervinck, "The design and implementation of the upcoming repetition detector"; Stockfish uses
//! it in search and quiescence). Every move of a knight, bishop, rook, queen or king between two
//! squares on an empty board changes the Zobrist key by `piece_square[pc][a] ^ piece_square[pc][b]
//! ^ side`, whichever way it goes. If the key of the current position XOR the key of an earlier
//! one (the opponent to move there) is such a value, a single move of that piece may reach it.
//!
//! The table is an open-addressed set of those 3668 values (linear probing, under half full).

use std::sync::OnceLock;

use crate::attacks;
use crate::board::zobrist::KEYS;
use crate::types::*;

const SIZE: usize = 8192;
const MASK: usize = SIZE - 1;

pub(crate) struct Entry {
    pub piece: Piece,
    pub a: Square,
    pub b: Square,
}

struct Table {
    /// 0 marks an empty slot (no move key is 0: each XORs three distinct random keys).
    keys: Vec<u64>,
    moves: Vec<(u8, u8, u8)>,
}

fn build() -> Table {
    let mut t = Table { keys: vec![0; SIZE], moves: vec![(0, 0, 0); SIZE] };
    let mut count = 0;
    for piece in Piece::ALL {
        let pt = piece.piece_type();
        if pt == PieceType::Pawn {
            continue;
        }
        for a in 0..64 {
            let from = Square::from_index(a);
            let reach = attacks::piece_attacks(pt, piece.color(), from, 0);
            for to in squares(reach) {
                let b = to.idx();
                if b <= a {
                    continue;
                }
                let key = KEYS.piece_square[piece.idx()][a] ^ KEYS.piece_square[piece.idx()][b] ^ KEYS.side;
                let mut i = key as usize & MASK;
                while t.keys[i] != 0 {
                    i = (i + 1) & MASK;
                }
                t.keys[i] = key;
                t.moves[i] = (piece.idx() as u8, a as u8, b as u8);
                count += 1;
            }
        }
    }
    debug_assert_eq!(count, 3668);
    t
}

fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(build)
}

/// The reversible move whose key change (side included) is `diff`, if any.
#[inline]
pub(crate) fn lookup(diff: u64) -> Option<Entry> {
    let t = table();
    let mut i = diff as usize & MASK;
    loop {
        let k = t.keys[i];
        if k == diff {
            let (p, a, b) = t.moves[i];
            return Some(Entry {
                piece: Piece::from_index(p as usize),
                a: Square::from_index(a as usize),
                b: Square::from_index(b as usize),
            });
        }
        if k == 0 {
            return None;
        }
        i = (i + 1) & MASK;
    }
}

/// Build the table now (first use would otherwise pay for it inside a search).
pub fn init() {
    table();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_every_reversible_move_once() {
        let t = table();
        assert_eq!(t.keys.iter().filter(|&&k| k != 0).count(), 3668);
        let wn = Piece::new(Color::White, PieceType::Knight);
        let key = KEYS.piece_square[wn.idx()][Square::G1.idx()]
            ^ KEYS.piece_square[wn.idx()][Square::F3.idx()]
            ^ KEYS.side;
        let e = lookup(key).expect("Ng1-f3 is reversible");
        assert_eq!((e.piece, e.a, e.b), (wn, Square::G1, Square::F3));
        assert!(lookup(key ^ 1).is_none());
    }
}
