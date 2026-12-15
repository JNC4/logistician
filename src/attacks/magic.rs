//! One contiguous attack table per slider, partitioned by square.

use super::{geometry, multipliers};
use crate::types::{Bitboard, Square};

#[derive(Clone, Copy)]
struct Entry {
    mask: Bitboard,
    multiplier: u64,
    offset: u32,
    shift: u32,
}

impl Entry {
    const fn end(self) -> usize {
        self.offset as usize + (1 << (64 - self.shift))
    }

    const fn magic_index(self, masked: Bitboard) -> usize {
        (masked.wrapping_mul(self.multiplier) >> self.shift) as usize
    }

    #[inline(always)]
    fn index(self, occ: Bitboard) -> usize {
        #[cfg(not(feature = "pext"))]
        let local = self.magic_index(occ & self.mask);
        #[cfg(feature = "pext")]
        let local = {
            const { assert!(cfg!(target_feature = "bmi2"), "pext requires a BMI2 target") };
            // SAFETY: the compile-time assertion guarantees BMI2 is enabled.
            unsafe { core::arch::x86_64::_pext_u64(occ, self.mask) as usize }
        };
        self.offset as usize + local
    }
}

const fn entries(directions: &[(i8, i8); 4], multipliers: &[u64; 64]) -> [Entry; 64] {
    let mut output = [Entry { mask: 0, multiplier: 0, offset: 0, shift: 0 }; 64];
    let mut i = 0;
    let mut offset = 0;
    while i < 64 {
        let mask = geometry::relevant_mask(Square::from_index(i), directions);
        let shift = 64 - mask.count_ones();
        output[i] = Entry { mask, multiplier: multipliers[i], offset, shift };
        offset = output[i].end() as u32;
        i += 1;
    }
    output
}

const BISHOPS: [Entry; 64] = entries(&geometry::DIAGONALS, &multipliers::BISHOP);
const ROOKS: [Entry; 64] = entries(&geometry::ORTHOGONALS, &multipliers::ROOK);

const fn table<const N: usize>(entries: &[Entry; 64], directions: &[(i8, i8); 4]) -> [Bitboard; N] {
    let mut result = [0; N];
    let mut i = 0;
    while i < 64 {
        let sq = Square::from_index(i);
        let entry = entries[i];

        // Add one possible blocker at a time, lowest bit first. Each new subset attacks
        // exactly the intersection of its old attacks and those with the new blocker alone.
        let mut dense = [0; 1 << 12]; // twelve relevant squares at most (corner rook)
        dense[0] = geometry::walk(sq, 0, directions);
        let mut count = 1;
        let mut remaining = entry.mask;
        while remaining != 0 {
            let bit = remaining & remaining.wrapping_neg();
            let reachable = geometry::walk(sq, bit, directions);
            let mut j = 0;
            while j < count {
                dense[count + j] = dense[j] & reachable;
                j += 1;
            }
            remaining ^= bit;
            count *= 2;
        }

        // The dense order already matches PEXT. Permute it for the multiply/shift build.
        let mut j = 0;
        let mut subset = 0u64;
        while j < count {
            let slot = if cfg!(feature = "pext") { j } else { entry.magic_index(subset) };
            result[entry.offset as usize + slot] = dense[j];
            subset = subset.wrapping_sub(entry.mask) & entry.mask;
            j += 1;
        }
        i += 1;
    }
    result
}

static BISHOP_ATTACKS: [Bitboard; BISHOPS[63].end()] = table(&BISHOPS, &geometry::DIAGONALS);
static ROOK_ATTACKS: [Bitboard; ROOKS[63].end()] = table(&ROOKS, &geometry::ORTHOGONALS);

#[inline(always)]
pub(super) fn bishop(sq: Square, occ: Bitboard) -> Bitboard {
    BISHOP_ATTACKS[BISHOPS[sq.idx()].index(occ)]
}

#[inline(always)]
pub(super) fn rook(sq: Square, occ: Bitboard) -> Bitboard {
    ROOK_ATTACKS[ROOKS[sq.idx()].index(occ)]
}
