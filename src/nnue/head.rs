//! The output layers: Stockfish's layer stack (its `nnue_architecture.h` and
//! `transform_perspective`), reimplemented, in 192 stacks of which one runs per evaluation.
//!
//! The float function, per perspective h_p[j] = clamp(acc_p[j], 0, 1) clamp(acc_p[j + 512], 0, 1),
//! x = [h_stm, h_ntm]; o0 = l1w[s] x + l1b[s]; a0 = [clamp(o0, 0, 1)^2, clamp(o0, 0, 1)];
//! o1 = l2w[s] a0 + l2b[s]; a1 likewise; y = l3w[s] [a0, a1] + l3b[s] + o0[30] - o0[31];
//! eval = 400 y.
//!
//! The integers (every step exact within the bounds the loader checks; Rust `>>` is an
//! arithmetic shift, so each rounding below is half up):
//!
//!   acc[p][i] = the accumulator                                      i16, 1.0 = 256
//!   x[512h+j] = (clamp(acc_h[j], 0, 256) clamp(acc_h[j+512], 0, 256) + 256) >> 9
//!                                                                    u8 0..128, 1.0 = 128
//!   d[k]      = l1b[s][k] + sum_c x[c] l1w[s][c][k]                  i32, 1.0 = 8,192 x 2^e[k]
//!   o0[k]     = (d[k] + (2^e[k] >> 1)) >> e[k]                       i32, 1.0 = 8,192
//!   a0[k]     = (clamp(o0, 0, 8192)^2 + 2^18) >> 19,  a0[32 + k] = (clamp(o0, 0, 8192) + 32) >> 6
//!                                                                    u8 0..128, 1.0 = 128
//!   o1, a1    = the same with l2w, l2b on a0's 64
//!   y         = l3b[s] + sum_c [a0, a1][c] l3w[s][c] + 64 (o0[30] - o0[31])   i64, 1.0 = 2^19
//!   output    = clamp((400 y + 2^18) >> 19, -2^20, 2^20)
//!
//! l1w is i8 at scale 64 x 2^e per output column, e = l1e[s][k] in 0..=3. l2w is i8 at 64, l2b
//! i32 at 8,192, l3w i32 at 4,096, l3b i32 at 2^19. The activations are at most 128 and the
//! weights at most 127 in magnitude, so a `vpmaddubsw` pair sum is at most 2 x 128 x 127 =
//! 32,512 < 2^15: the AVX2 kernel is exact (simd.rs `sf_affine`). 1.0 is 128 rather than
//! Stockfish's 127 so that the clamps at 1 are exact.
//!
//! File (after the bias): `l1w` [1024][S x 32] i8, `l1b` [S x 32] i32, `l2w` [64][S x 32] i8,
//! `l2b` [S x 32] i32, `l3w` [128][S] i32, `l3b` [S] i32, `l1e` [S x 32] u8; column-major,
//! stack s owning columns s x 32 ...
use super::{simd, Accumulator, HIDDEN};
use crate::board::Position;
use crate::types::*;

/// The output stacks.
pub const STACKS: usize = 192;
/// Each accumulator half's pairs: unit j multiplies unit j + 512.
pub const SF_HALF: usize = HIDDEN / 2;
/// fc_0's inputs: both perspectives' products, the side to move's first.
pub const SF_IN: usize = HIDDEN;
pub const SF_QUADS: usize = SF_IN / 4;
/// fc_0's and fc_1's outputs.
pub const SF_OUT: usize = 32;
/// fc_1's inputs (the dual activations of fc_0) and their quads.
const SF_IN1: usize = 2 * SF_OUT;
const SF_QUADS1: usize = SF_IN1 / 4;
/// fc_2's inputs: [sqr0, clip0, sqr1, clip1].
const SF_IN2: usize = 4 * SF_OUT;
/// The accumulator's 1.0, where the product clamps.
pub const SF_ONE_FT: i32 = 256;
/// fc_0 and fc_1 outputs: 1.0 = 128 (activations) x 64 (weights) = 8,192.
const SF_DOT_ONE: i32 = 128 * 64;
/// y: 1.0 = 128 x 4,096 (fc_2's weights) = 2^19.
const SF_Y_SHIFT: u32 = 19;
const SF_MAX_W: i32 = 127;
const SF_MAX_BIAS: i32 = 1 << 28;
const SF_MAX_L3W: i32 = 1 << 24;
const SF_MAX_L3B: i32 = 1 << 30;
const SF_MAX_OUTPUT: i64 = 1 << 20;
/// The largest per-column fc_0 scale exponent (`l1e`).
const SF_MAX_SHIFT: i32 = 3;
const _: () = assert!(SF_DOT_ONE == 1 << 13 && SF_QUADS == 256 && SF_QUADS1 == 16 && SF_IN2 == 128);
// fc_0's dot product: |d| <= 1,024 x 128 x 127 < 2^24; plus a bias it stays below 2^29.
const _: () = assert!((SF_IN as i64) * 128 * 127 + SF_MAX_BIAS as i64 <= i32::MAX as i64);

/// The head's tensors in the file: (name, count, bytes per value, lower bound, upper bound).
const TENSORS: [(&str, usize, usize, i32, i32); 7] = [
    ("l1w", SF_IN * STACKS * SF_OUT, 1, -SF_MAX_W, SF_MAX_W),
    ("l1b", STACKS * SF_OUT, 4, -SF_MAX_BIAS, SF_MAX_BIAS),
    ("l2w", SF_IN1 * STACKS * SF_OUT, 1, -SF_MAX_W, SF_MAX_W),
    ("l2b", STACKS * SF_OUT, 4, -SF_MAX_BIAS, SF_MAX_BIAS),
    ("l3w", SF_IN2 * STACKS, 4, -SF_MAX_L3W, SF_MAX_L3W),
    ("l3b", STACKS, 4, -SF_MAX_L3B, SF_MAX_L3B),
    ("l1e", STACKS * SF_OUT, 1, 0, SF_MAX_SHIFT),
];

/// The head's bytes in the file.
pub const BYTES: usize = {
    let mut n = 0;
    let mut i = 0;
    while i < TENSORS.len() {
        n += TENSORS[i].1 * TENSORS[i].2;
        i += 1;
    }
    n
};
const _: () = assert!(BYTES == STACKS * 35_620);

/// One quad's row of a dense layer: `[k][t]` is the weight of the quad's input t into output k.
pub type L1Row<const W: usize> = [[i8; 4]; W];

/// The head in memory, laid out for the kernels: fc_0's and fc_1's rows by input quad (one
/// 128-byte row of 32 outputs x 4 inputs per quad), so the sparse kernel reads one row per
/// non-zero quad.
#[repr(C, align(64))]
pub struct Head {
    l1: [[L1Row<SF_OUT>; SF_QUADS]; STACKS],
    l1b: [[i32; SF_OUT]; STACKS],
    l2: [[L1Row<SF_OUT>; SF_QUADS1]; STACKS],
    l2b: [[i32; SF_OUT]; STACKS],
    l3: [[i32; SF_IN2]; STACKS],
    l3b: [i32; STACKS],
    /// fc_0's scale exponent per output (`l1e`).
    l1e: [[u32; SF_OUT]; STACKS],
}

// SAFETY: Head is repr(C) and holds only integer arrays: all-zero bytes are a valid value.
unsafe impl super::Zeroable for Head {}

/// Every quad of fc_1's 64 inputs (fc_1 runs dense).
const ALL_QUADS1: [u16; SF_QUADS1] = {
    let mut q = [0u16; SF_QUADS1];
    let mut i = 0;
    while i < SF_QUADS1 {
        q[i] = i as u16;
        i += 1;
    }
    q
};

impl Head {
    /// The head from its bytes in the file (`TENSORS`), each value checked against its bounds.
    pub fn from_bytes(bytes: &[u8]) -> Result<Box<Head>, String> {
        assert_eq!(bytes.len(), BYTES);
        let mut t: Vec<Vec<i32>> = Vec::with_capacity(TENSORS.len());
        let mut at = 0;
        for (name, count, width, lo, hi) in TENSORS {
            let raw = &bytes[at..at + count * width];
            at += count * width;
            let vals: Vec<i32> = match width {
                1 => raw.iter().map(|&b| b as i8 as i32).collect(),
                _ => raw.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            };
            if let Some(v) = vals.iter().find(|&&v| v < lo || v > hi) {
                return Err(format!("{name} holds {v}, outside [{lo}, {hi}]"));
            }
            t.push(vals);
        }
        Ok(Head::from_tensors(&t))
    }

    /// The head from its tensors (`TENSORS` order, values already checked).
    fn from_tensors(t: &[Vec<i32>]) -> Box<Head> {
        const S: usize = STACKS;
        assert!(
            t.len() == 7 && t[0].len() == SF_IN * S * SF_OUT && t[5].len() == S && t[6].len() == S * SF_OUT
        );
        let mut h = super::zeroed_box::<Head>();
        for s in 0..S {
            for o in 0..SF_OUT {
                for c in 0..SF_IN {
                    h.l1[s][c / 4][o][c % 4] = t[0][c * S * SF_OUT + s * SF_OUT + o] as i8;
                }
                h.l1b[s][o] = t[1][s * SF_OUT + o];
                h.l1e[s][o] = t[6][s * SF_OUT + o] as u32;
                for c in 0..SF_IN1 {
                    h.l2[s][c / 4][o][c % 4] = t[2][c * S * SF_OUT + s * SF_OUT + o] as i8;
                }
                h.l2b[s][o] = t[3][s * SF_OUT + o];
            }
            for c in 0..SF_IN2 {
                h.l3[s][c] = t[4][c * S + s];
            }
            h.l3b[s] = t[5][s];
        }
        h
    }

    /// The output of stack `s` for `stm` to move, through the build's kernels.
    #[inline]
    pub fn output_in(&self, acc: &Accumulator, stm: Color, s: usize, scratch: &mut Scratch) -> i32 {
        let act = &mut scratch.act;
        let n = simd::sf_activate(&acc.vals[stm.idx()], &acc.vals[(!stm).idx()], act, &mut scratch.nz);
        let mut d = [0i32; SF_OUT];
        simd::sf_affine::<SF_QUADS>(&act[..], &scratch.nz[..n], &self.l1[s], &mut d);
        self.tail(s, &d, |a, w, d| simd::sf_affine::<SF_QUADS1>(a, &ALL_QUADS1, w, d))
    }

    /// The same through the scalar reference kernels only, for an accumulator whose first half
    /// is the side to move's (tests: every kernel set must equal it).
    #[cfg(test)]
    fn output_scalar(&self, acc: &Accumulator, s: usize) -> i32 {
        let mut scratch = Scratch::new();
        let act = &mut scratch.act;
        let n = simd::scalar::sf_activate(&acc.vals[0], &acc.vals[1], act, &mut scratch.nz);
        let mut d = [0i32; SF_OUT];
        simd::scalar::sf_affine::<SF_QUADS>(&act[..], &scratch.nz[..n], &self.l1[s], &mut d);
        self.tail(s, &d, |a, w, d| simd::scalar::sf_affine::<SF_QUADS1>(a, &ALL_QUADS1, w, d))
    }

    /// From fc_0's dot products to the output (module doc), fc_1 by `affine`.
    #[inline(always)]
    fn tail(
        &self,
        s: usize,
        d: &[i32; SF_OUT],
        affine: impl Fn(&[u8], &[L1Row<SF_OUT>; SF_QUADS1], &mut [i32; SF_OUT]),
    ) -> i32 {
        let e = &self.l1e[s];
        let o0: [i32; SF_OUT] = std::array::from_fn(|k| (d[k] + self.l1b[s][k] + ((1 << e[k]) >> 1)) >> e[k]);
        let a0 = dual(&o0);
        let mut d1 = [0i32; SF_OUT];
        affine(&a0, &self.l2[s], &mut d1);
        let o1: [i32; SF_OUT] = std::array::from_fn(|k| d1[k] + self.l2b[s][k]);
        let a1 = dual(&o1);
        let w = &self.l3[s];
        let mut y = i64::from(self.l3b[s]) + (i64::from(o0[30] - o0[31]) << (SF_Y_SHIFT - 13));
        // |sum| <= 128 x 128 x 2^24 + ... needs i64.
        for c in 0..SF_IN1 {
            y += i64::from(a0[c]) * i64::from(w[c]) + i64::from(a1[c]) * i64::from(w[SF_IN1 + c]);
        }
        (((y * 400) + (1 << (SF_Y_SHIFT - 1))) >> SF_Y_SHIFT).clamp(-SF_MAX_OUTPUT, SF_MAX_OUTPUT) as i32
    }
}

/// Stockfish's SqrClippedReLU and ClippedReLU of 32 values at 1.0 = 8,192, concatenated, as u8
/// at 1.0 = 128 (module doc).
#[inline(always)]
fn dual(o: &[i32; SF_OUT]) -> [u8; SF_IN1] {
    let mut a = [0u8; SF_IN1];
    for k in 0..SF_OUT {
        let c = o[k].clamp(0, SF_DOT_ONE);
        a[k] = ((c * c + (1 << 18)) >> 19) as u8;
        a[SF_OUT + k] = ((c + 32) >> 6) as u8;
    }
    a
}

const QUEEN_SIDE: Bitboard = FILE_A | FILE_B | FILE_C | FILE_D;

/// The stack of `pos`: Stockfish's layer-stack features nested under a material band.
///
///   band   = (pieces - 2) / 4, at most 7
///   queens = 2 x (side to move has a queen) + (the other side has one)       0..3
///   layout = 0 pawns (either colour) on both halves, files a-d and e-h; 1 on one half; 2 none
///   many   = max over sides of officers >= 2, officers = pieces other than pawns and kings
///   stack  = 8 (2 (3 queens + layout) + many) + band                        0..191
#[inline(always)]
pub fn stack(pos: &Position) -> usize {
    let band = ((popcount(pos.occupied()) as usize).saturating_sub(2) / 4).min(7);
    let stm = pos.side_to_move();
    let queens = pos.pieces(PieceType::Queen);
    let q = 2 * usize::from(queens & pos.color_bb(stm) != 0) + usize::from(queens & pos.color_bb(!stm) != 0);
    let pawns = pos.pieces(PieceType::Pawn);
    let layout = if pawns == 0 {
        2
    } else if pawns & QUEEN_SIDE != 0 && pawns & !QUEEN_SIDE != 0 {
        0
    } else {
        1
    };
    let officers = !(pawns | pos.pieces(PieceType::King));
    let many = usize::from(
        popcount(pos.color_bb(Color::White) & officers).max(popcount(pos.color_bb(Color::Black) & officers))
            >= 2,
    );
    let sub = (q * 3 + layout) * 2 + many;
    8 * sub + band
}

/// Room in `Scratch::nz` for the kernels' 8-wide stores past the last quad.
pub const NZ_CAP: usize = SF_QUADS + 16;

/// Scratch space for one evaluation: the activations and the list of non-zero quads.
#[repr(C, align(64))]
pub struct Scratch {
    act: [u8; SF_IN],
    nz: [u16; NZ_CAP],
}

impl Scratch {
    pub fn new() -> Box<Scratch> {
        Box::new(Scratch { act: [0; SF_IN], nz: [0; NZ_CAP] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn range(&mut self, lo: i32, hi: i32) -> i32 {
            lo + (self.next() % (hi - lo + 1) as u64) as i32
        }
    }

    /// A head with every tensor in the given ranges.
    fn head(rng: &mut Rng, w: i32, b: i32, l3: i32, l3b: i32) -> Box<Head> {
        let t: Vec<Vec<i32>> = TENSORS
            .iter()
            .map(|&(name, count, ..)| {
                let m = match name {
                    "l1w" | "l2w" => w,
                    "l1b" | "l2b" => b,
                    "l3w" => l3,
                    "l1e" => return (0..count).map(|_| rng.range(0, SF_MAX_SHIFT)).collect(),
                    _ => l3b,
                };
                (0..count).map(|_| rng.range(-m, m)).collect()
            })
            .collect();
        Head::from_tensors(&t)
    }

    /// The build's kernels equal the scalar reference on random accumulators and heads: small
    /// and extreme weights, biases that push fc_0 and fc_1 into both clamps, accumulators from
    /// all zero to all saturated (both perspectives, both sides to move).
    #[test]
    fn kernels_match_the_scalar_reference() {
        let mut rng = Rng(0x5f);
        let heads = [head(&mut rng, 4, 3000, 5000, 1 << 18), head(&mut rng, 127, 1 << 20, 1 << 20, 1 << 28)];
        let mut scratch = Scratch::new();
        let mut moved = 0;
        for (i, h) in heads.iter().enumerate() {
            for trial in 0..300 {
                let mut acc = Accumulator { vals: [[0; HIDDEN]; 2] };
                let density = trial % 101;
                let (lo, hi) = [(-300, 300), (-40, 600), (-32768, 32767), (200, 300)][trial % 4];
                for v in acc.vals.iter_mut().flatten() {
                    if rng.range(0, 99) < density as i32 {
                        *v = rng.range(lo, hi) as i16;
                    }
                }
                let s = rng.range(0, STACKS as i32 - 1) as usize;
                let want = h.output_scalar(&acc, s);
                assert_eq!(h.output_in(&acc, Color::White, s, &mut scratch), want, "head {i} trial {trial}");
                let mut swapped = acc.clone();
                swapped.vals.swap(0, 1);
                assert_eq!(
                    h.output_in(&swapped, Color::Black, s, &mut scratch),
                    want,
                    "head {i} trial {trial}"
                );
                moved += usize::from(want != 0);
            }
        }
        assert!(moved > 300);
    }

    /// The clamps and roundings of the module doc, on hand-set values.
    #[test]
    fn activations_and_rounding() {
        let o: [i32; SF_OUT] =
            std::array::from_fn(|k| [-5, 0, 31, 32, 4096, 8191, 8192, 9000, 1 << 26][k % 9]);
        let a = dual(&o);
        // sqr: (c^2 + 2^18) >> 19 for c = 0, 0, 31, 32, 4096, 8191, 8192, 8192, 8192
        assert_eq!(a[..9], [0, 0, 0, 0, 32, 128, 128, 128, 128]);
        // clip: (c + 32) >> 6
        assert_eq!(a[32..41], [0, 0, 0, 1, 64, 128, 128, 128, 128]);
        let mut acc = Accumulator { vals: [[0; HIDDEN]; 2] };
        let mut s = Scratch::new();
        // (x y + 256) >> 9 with x, y clamped to 0..256
        for (x, y, want) in [
            (256, 256, 128),
            (300, 999, 128),
            (-5, 256, 0),
            (16, 16, 1),
            (16, 17, 1),
            (15, 16, 0),
            (128, 256, 64),
        ] {
            acc.vals[0][7] = x;
            acc.vals[0][7 + SF_HALF] = y;
            acc.vals[1][3] = y;
            acc.vals[1][3 + SF_HALF] = x;
            for kernels in 0..2 {
                let a = &mut s.act;
                let n = if kernels == 0 {
                    simd::scalar::sf_activate(&acc.vals[0], &acc.vals[1], a, &mut s.nz)
                } else {
                    simd::sf_activate(&acc.vals[0], &acc.vals[1], a, &mut s.nz)
                };
                assert_eq!((a[7], a[SF_HALF + 3]), (want, want), "{x} {y}");
                assert_eq!(n, if want == 0 { 0 } else { 2 });
                if want != 0 {
                    assert_eq!(s.nz[..2], [1, (SF_HALF + 3) as u16 / 4]);
                }
            }
        }
    }

    fn sub(fen: &str) -> usize {
        stack(&Position::from_fen(fen).unwrap()) / 8
    }

    #[test]
    fn stack_features() {
        crate::init();
        let start = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
        assert_eq!(stack(&start), 8 * 19 + 7);
        assert_eq!(sub("4k3/6p1/8/8/8/8/5P2/3QK3 b - - 0 1"), (1 * 3 + 1) * 2);
        assert_eq!(sub("4k3/6p1/8/8/8/8/5P2/3QK3 w - - 0 1"), (2 * 3 + 1) * 2);
        assert_eq!(sub("4k3/8/8/8/8/8/8/2RNK3 w - - 0 1"), (0 * 3 + 2) * 2 + 1);
        assert_eq!(sub("4k3/p7/8/8/8/8/7P/4K3 w - - 0 1"), 0);
        // A queen is an officer: Q + N is two.
        assert_eq!(sub("4k3/8/8/8/8/8/8/2QNK3 w - - 0 1"), (2 * 3 + 2) * 2 + 1);
    }
}
