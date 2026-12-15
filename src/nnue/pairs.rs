//! Pawn-pair inputs, after Stockfish 19's `PP_3Wide` feature set (reimplemented, with our own
//! index and weights).
//!
//! One binary input for every unordered pair of pawns whose files differ by at most one (the
//! same or an adjacent file, ranks 2 to 7). From a perspective P, P's pawns are "own" and
//! squares are rank-mirrored when P is Black, as the threat rows see them; there is no king
//! mirroring, so a king move never refreshes them.
//!
//! A pawn's id is `side * 48 + square - 8` (side 0 own, 1 opponent; square from P, a2 = 8 ..
//! h7 = 55). Of the C(96, 2) id pairs only the 1,488 that can occur (distinct squares, files at
//! most one apart) have a row, numbered by (hi, lo), hi > lo, in increasing order. The rows
//! follow the 7,680 threat rows, so row `r` of a pair is row `threats::THREATS + r` of the
//! i8 table.
use super::threats::{Lists, THREATS};
use crate::types::Color;

pub const PAIRS: usize = 1488;
/// At most 16 pawns, so at most C(16, 2) = 120 active pairs, per perspective.
pub const MAX_ACTIVE: usize = 120;
const NONE: u16 = u16::MAX;

/// `TABLE[a][b]`: the row of pawn ids a and b (either order), or NONE.
static TABLE: [[u16; 96]; 96] = {
    let mut t = [[NONE; 96]; 96];
    let mut n = 0u16;
    let mut hi = 0usize;
    while hi < 96 {
        let mut lo = 0;
        while lo < hi {
            let (sh, sl) = (hi % 48 + 8, lo % 48 + 8);
            if sh != sl && (sh % 8).abs_diff(sl % 8) <= 1 {
                t[hi][lo] = n;
                t[lo][hi] = n;
                n += 1;
            }
            lo += 1;
        }
        hi += 1;
    }
    assert!(n as usize == PAIRS);
    t
};

/// `BAND[s]`: the squares on ranks 2-7 of s's file and its neighbours, except s.
static BAND: [u64; 64] = {
    let mut b = [0u64; 64];
    let mut s = 0usize;
    while s < 64 {
        let mut t = 8usize;
        while t < 56 {
            if t != s && (s % 8).abs_diff(t % 8) <= 1 {
                b[s] |= 1 << t;
            }
            t += 1;
        }
        s += 1;
    }
    b
};

/// The pair row of two pawn ids, if they form a pair.
#[cfg(test)]
fn index(a: usize, b: usize) -> Option<usize> {
    let r = TABLE[a][b];
    (r != NONE).then_some(r as usize)
}

/// The id of a `white`-or-not pawn on `sq` (a1 = 0) from perspective `p` (0 White).
#[inline(always)]
fn id(white_pawn: bool, sq: usize, p: usize) -> usize {
    let own = white_pawn == (p == 0);
    let rel = if p == 0 { sq } else { sq ^ 56 };
    (!own as usize) * 48 + rel - 8
}

/// The threat-table row of the pair (a, b) of pawns for perspective `p` (0 White).
#[inline(always)]
fn row(pawns_white: u64, a: usize, b: usize, p: usize) -> u16 {
    let (wa, wb) = (pawns_white >> a & 1 != 0, pawns_white >> b & 1 != 0);
    THREATS as u16 + TABLE[id(wa, a, p)][id(wb, b, p)]
}

/// The same for White's and Black's perspective (spelled out: `[0, 1].map` was not inlined).
#[inline(always)]
fn rows(pawns_white: u64, a: usize, b: usize) -> [u16; 2] {
    [row(pawns_white, a, b, 0), row(pawns_white, a, b, 1)]
}

/// The threat-table row of every active pair of `pawns` ([white, black]) for `persp`,
/// appended to `out` from `n`; returns the new length.
pub fn active(pawns: [u64; 2], persp: Color, out: &mut [u16], mut n: usize) -> usize {
    let p = persp.idx();
    let all = (pawns[0] | pawns[1]) & 0x00ff_ffff_ffff_ff00;
    let mut rest = all;
    while rest != 0 {
        let a = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        let mut partners = BAND[a] & rest;
        while partners != 0 {
            let b = partners.trailing_zeros() as usize;
            partners &= partners - 1;
            out[n] = row(pawns[0], a, b, p);
            n += 1;
        }
    }
    n
}

/// Append to `lists`, for both perspectives, the pair rows that go from the pawns `old` to
/// `new` ([white, black] each): every pair with a pawn that appeared is added, every pair with
/// one that disappeared removed, each pair once.
#[inline]
pub fn diff(old: [u64; 2], new: [u64; 2], lists: &mut Lists) {
    if old == new {
        return;
    }
    // (pawns of the position, pawns that changed in it): pairs with a changed pawn.
    let mut each = |pawns: [u64; 2], changed: u64, add: bool| {
        let all = (pawns[0] | pawns[1]) & 0x00ff_ffff_ffff_ff00;
        let changed = changed & all;
        let unchanged = all & !changed;
        let mut u = changed;
        while u != 0 {
            let a = u.trailing_zeros() as usize;
            u &= u - 1;
            let mut partners = BAND[a] & (unchanged | u);
            while partners != 0 {
                let b = partners.trailing_zeros() as usize;
                partners &= partners - 1;
                let r = rows(pawns[0], a, b);
                for p in 0..2 {
                    if add {
                        lists.adds[p][lists.n_adds[p]] = r[p];
                        lists.n_adds[p] += 1;
                    } else {
                        lists.subs[p][lists.n_subs[p]] = r[p];
                        lists.n_subs[p] += 1;
                    }
                }
            }
        }
    };
    each(new, (new[0] & !old[0]) | (new[1] & !old[1]), true);
    each(old, (old[0] & !new[0]) | (old[1] & !new[1]), false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_count_and_bounds() {
        let mut seen = std::collections::BTreeSet::new();
        for a in 0..96 {
            for b in 0..96 {
                if let Some(r) = index(a, b) {
                    assert_eq!(index(b, a), Some(r));
                    seen.insert(r);
                }
            }
        }
        assert_eq!(seen.len(), PAIRS);
        assert_eq!(*seen.last().unwrap(), PAIRS - 1);
        // own a2-b2 a pair, own a2-c2 not, own a2 and opponent a2 not, own a2 and opponent h7
        // not, own a2 and opponent b7 a pair
        assert!(index(0, 1).is_some());
        assert!(index(0, 2).is_none());
        assert!(index(0, 48).is_none());
        assert!(index(0, 48 + 47).is_none());
        assert!(index(0, 48 + 41).is_some());
    }

    /// Every pair from the definition, for perspective p.
    fn slow(pawns: [u64; 2], p: usize) -> Vec<u16> {
        let mut list = Vec::new();
        for c in 0..2 {
            for s in 8..56usize {
                if pawns[c] >> s & 1 != 0 {
                    list.push((c, s));
                }
            }
        }
        let mut out = Vec::new();
        for (i, &(ca, a)) in list.iter().enumerate() {
            for &(cb, b) in &list[..i] {
                if (a % 8).abs_diff(b % 8) <= 1 {
                    let r = index(id(ca == 0, a, p), id(cb == 0, b, p)).unwrap();
                    out.push((THREATS + r) as u16);
                }
            }
        }
        out.sort_unstable();
        out
    }

    fn act(pawns: [u64; 2], p: Color) -> Vec<u16> {
        // the random placements below may hold more than 16 pawns
        let mut out = vec![0; 48 * 47];
        let n = active(pawns, p, &mut out, 0);
        out.truncate(n);
        out.sort_unstable();
        out
    }

    #[test]
    fn active_and_diff_match_the_definition() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut lists = Lists::new();
        for _ in 0..2000 {
            let (a, b, c, d) = (next(), next(), next(), next());
            // about 12 white and 6 black pawns on ranks 2-7
            let w = a & b & 0x00ff_ffff_ffff_ff00;
            let old = [w, a & !b & d & 0x00ff_ffff_ffff_ff00];
            // a move: flip a few pawn bits in either colour
            let mut new = old;
            new[(c & 1) as usize] ^= 1 << (8 + (c >> 8) % 48);
            if c & 2 != 0 {
                new[((c >> 1) & 1) as usize] ^= 1 << (8 + (c >> 20) % 48);
            }
            new[1] &= !new[0];
            for p in [Color::White, Color::Black] {
                let (o, n) = (act(old, p), act(new, p));
                assert_eq!(o, slow(old, p.idx()));
                assert_eq!(n, slow(new, p.idx()));
                lists.n_adds = [0; 2];
                lists.n_subs = [0; 2];
                diff(old, new, &mut lists);
                let i = p.idx();
                // old - subs + adds = new, as multisets
                let mut m: std::collections::BTreeMap<u16, i32> = Default::default();
                for &r in &o {
                    *m.entry(r).or_default() += 1;
                }
                for &r in &lists.subs[i][..lists.n_subs[i]] {
                    *m.entry(r).or_default() -= 1;
                }
                for &r in &lists.adds[i][..lists.n_adds[i]] {
                    *m.entry(r).or_default() += 1;
                }
                m.retain(|_, v| *v != 0);
                let want: std::collections::BTreeMap<u16, i32> = n.iter().map(|&r| (r, 1)).collect();
                assert_eq!(m, want);
                assert!(m.values().all(|&v| v == 1));
            }
        }
    }
}
