//! Board geometry shared by the lookup tables and the ray walker.

use crate::types::{Bitboard, Square};

pub(super) const DIAGONALS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
pub(super) const ORTHOGONALS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

const fn leapers(steps: &[(i8, i8)]) -> [Bitboard; 64] {
    let mut attacks = [0; 64];
    let mut i = 0;
    while i < 64 {
        let sq = Square::from_index(i);
        let mut j = 0;
        while j < steps.len() {
            let (df, dr) = steps[j];
            if let Some(target) = sq.try_offset(df, dr) {
                attacks[i] |= target.bb();
            }
            j += 1;
        }
        i += 1;
    }
    attacks
}

pub(super) static PAWNS: [[Bitboard; 64]; 2] = [leapers(&[(-1, 1), (1, 1)]), leapers(&[(-1, -1), (1, -1)])];
pub(super) static KNIGHTS: [Bitboard; 64] =
    leapers(&[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]);
pub(super) static KINGS: [Bitboard; 64] =
    leapers(&[(1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1)]);

const fn ray(sq: Square, df: i8, dr: i8, occ: Bitboard) -> Bitboard {
    let mut attacks = 0;
    let mut current = sq;
    while let Some(next) = current.try_offset(df, dr) {
        attacks |= next.bb();
        if occ & next.bb() != 0 {
            break;
        }
        current = next;
    }
    attacks
}

pub(super) const fn walk(sq: Square, occ: Bitboard, directions: &[(i8, i8); 4]) -> Bitboard {
    let mut attacks = 0;
    let mut i = 0;
    while i < directions.len() {
        let (df, dr) = directions[i];
        attacks |= ray(sq, df, dr, occ);
        i += 1;
    }
    attacks
}

type PairTable = [[Bitboard; 64]; 64];

const fn pair_tables() -> (PairTable, PairTable) {
    let mut between = [[0; 64]; 64];
    let mut lines = [[0; 64]; 64];
    let mut a = 0;
    while a < 64 {
        let origin = Square::from_index(a);
        let mut dir = 0;
        while dir < 8 {
            let (df, dr) = if dir < 4 { DIAGONALS[dir] } else { ORTHOGONALS[dir - 4] };
            let line = ray(origin, df, dr, 0) | origin.bb() | ray(origin, -df, -dr, 0);
            let mut current = origin;
            let mut passed = 0;
            while let Some(b) = current.try_offset(df, dr) {
                between[a][b.idx()] = passed;
                lines[a][b.idx()] = line;
                passed |= b.bb();
                current = b;
            }
            dir += 1;
        }
        a += 1;
    }
    (between, lines)
}

pub(super) static PAIRS: (PairTable, PairTable) = pair_tables();

/// Occupancy on the last square of each ray cannot change the attack set.
pub(super) const fn relevant_mask(sq: Square, directions: &[(i8, i8); 4]) -> Bitboard {
    let mut mask = 0;
    let mut i = 0;
    while i < directions.len() {
        let (df, dr) = directions[i];
        let mut current = sq;
        while let Some(next) = current.try_offset(df, dr) {
            if next.try_offset(df, dr).is_some() {
                mask |= next.bb();
            }
            current = next;
        }
        i += 1;
    }
    mask
}
