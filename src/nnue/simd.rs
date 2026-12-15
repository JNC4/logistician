//! SIMD kernels for the accumulator and the output layers.
//!
//! Selection is at compile time with cfg(target_feature = ...): AVX-512 (avx512f + avx512bw),
//! AVX-VNNI, AVX2 (the baseline), or WebAssembly SIMD128; no runtime dispatch. A scalar
//! version of every kernel is always compiled and is the reference: the tests compare each
//! SIMD kernel with it bit for bit. `unsafe` is used in this file only, around intrinsics.
//!
//! The kernels:
//! - `refresh`: `dst = bias + sum of the given piece-square rows`.
//! - `update_rows`: `dst = src + added rows - subtracted rows`, i16 and i8 rows.
//! - `rekey`: the same on `src + add - sub` (a king's change of key).
//! - `patch`: `acc += some rows - other rows`, written to `acc` and a copy (the refresh cache).
//! - `sf_activate`, `sf_affine`: the output layers' pairwise product and sparse dense layers
//!   (head.rs).
//!
//! All i16 arithmetic in the accumulator wraps (two's complement), in every kernel, so
//! incremental updates equal a refresh.

use super::HIDDEN;

/// One accumulator half, or one column of the feature transformer.
pub type Col = [i16; HIDDEN];
/// One i8 column of the feature transformer (threat inputs), added sign-extended.
pub type Col8 = [i8; HIDDEN];

/// Columns to add to and subtract from an accumulator half: i16 columns of `w16` and i8
/// columns of `w8`, by index.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub w16: &'a [Col],
    pub add16: &'a [u16],
    pub sub16: &'a [u16],
    pub w8: &'a [Col8],
    pub add8: &'a [u16],
    pub sub8: &'a [u16],
}

// --------------------------------------------------------------------------------------
// Scalar reference kernels (always compiled)
// --------------------------------------------------------------------------------------

// Where the vector kernels are selected (the cfg below), only the tests call these.
#[cfg_attr(
    any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    allow(dead_code)
)]
pub mod scalar {
    use super::{Col, Rows, HIDDEN};

    /// `dst = bias + sum of weights[f] for f in features`, wrapping i16.
    pub fn refresh(dst: &mut Col, bias: &Col, weights: &[Col], features: &[u16]) {
        *dst = *bias;
        for &f in features {
            let col = &weights[f as usize];
            for j in 0..HIDDEN {
                dst[j] = dst[j].wrapping_add(col[j]);
            }
        }
    }

    /// `dst = src + the added columns - the subtracted ones`, i8 columns sign-extended,
    /// wrapping i16.
    pub fn update_rows(dst: &mut Col, src: &Col, r: Rows<'_>) {
        *dst = *src;
        for j in 0..HIDDEN {
            for &a in r.add16 {
                dst[j] = dst[j].wrapping_add(r.w16[a as usize][j]);
            }
            for &s in r.sub16 {
                dst[j] = dst[j].wrapping_sub(r.w16[s as usize][j]);
            }
            for &a in r.add8 {
                dst[j] = dst[j].wrapping_add(r.w8[a as usize][j] as i16);
            }
            for &s in r.sub8 {
                dst[j] = dst[j].wrapping_sub(r.w8[s as usize][j] as i16);
            }
        }
    }

    /// `dst = src + add - sub + the rows' added columns - their subtracted ones`, wrapping i16.
    pub fn rekey(dst: &mut Col, src: &Col, add: &Col, sub: &Col, r: Rows<'_>) {
        let mut base = [0i16; HIDDEN];
        for j in 0..HIDDEN {
            base[j] = src[j].wrapping_add(add[j]).wrapping_sub(sub[j]);
        }
        update_rows(dst, &base, r);
    }

    /// `acc += sum of weights[a] for a in adds - sum of weights[s] for s in subs`, wrapping
    /// i16; then `out = acc`.
    pub fn patch(acc: &mut Col, out: &mut Col, weights: &[Col], adds: &[u16], subs: &[u16]) {
        for &a in adds {
            let col = &weights[a as usize];
            for j in 0..HIDDEN {
                acc[j] = acc[j].wrapping_add(col[j]);
            }
        }
        for &r in subs {
            let col = &weights[r as usize];
            for j in 0..HIDDEN {
                acc[j] = acc[j].wrapping_sub(col[j]);
            }
        }
        *out = *acc;
    }

    use crate::nnue::head::{L1Row, NZ_CAP, SF_HALF, SF_IN, SF_ONE_FT, SF_OUT, SF_QUADS};

    /// Stockfish's pairwise product (its `transform_perspective`; head.rs): for each half h
    /// (`us`, then `them`) and j < 512, `a[512 h + j] = (clamp(x[j], 0, 256) x clamp(x[j + 512],
    /// 0, 256) + 256) >> 9` (u8, 1.0 = 128, at most 128). Writes the indices of the quads
    /// `a[4q .. 4q + 4]` that are not all zero to `nz`, in increasing order; returns how many.
    pub fn sf_activate(us: &Col, them: &Col, a: &mut [u8; SF_IN], nz: &mut [u16; NZ_CAP]) -> usize {
        for (h, x) in [us, them].into_iter().enumerate() {
            for j in 0..SF_HALF {
                let p = i32::from(x[j]).clamp(0, SF_ONE_FT) * i32::from(x[j + SF_HALF]).clamp(0, SF_ONE_FT);
                a[h * SF_HALF + j] = ((p + 256) >> 9) as u8;
            }
        }
        let mut n = 0;
        for q in 0..SF_QUADS {
            if a[4 * q..4 * q + 4].iter().any(|&x| x != 0) {
                nz[n] = q as u16;
                n += 1;
            }
        }
        n
    }

    /// The Stockfish head's dense layers, dense: `d[j] = sum over all c < 4 Q of a[c] x
    /// w[c / 4][j][c % 4]` (the SIMD kernels visit only the quads in `nz`).
    pub fn sf_affine<const Q: usize>(a: &[u8], _nz: &[u16], w: &[L1Row<SF_OUT>; Q], d: &mut [i32; SF_OUT]) {
        assert!(a.len() >= 4 * Q);
        for (j, dj) in d.iter_mut().enumerate() {
            let mut s = 0i32;
            for c in 0..4 * Q {
                s += i32::from(a[c]) * i32::from(w[c / 4][j][c % 4]);
            }
            *dj = s;
        }
    }
}

// --------------------------------------------------------------------------------------
// Vector primitives, one module per instruction set, same names in each
// --------------------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
mod isa {
    use std::arch::x86_64::*;

    pub type V = __m512i;
    /// i16 lanes per vector.
    pub const LANES: usize = 32;

    // SAFETY (whole module): this module is compiled only with cfg(target_feature =
    // "avx512f", "avx512bw"), so every intrinsic used here is supported by the CPU the
    // binary was built for. Loads and stores are unaligned and the callers keep
    // `p .. p + LANES` inside one `[i16; HIDDEN]`.

    #[inline(always)]
    pub fn zero() -> V {
        // SAFETY: the cfg on this module guarantees the target feature.
        unsafe { _mm512_setzero_si512() }
    }
    /// SAFETY: `p .. p + LANES` must be readable i16s.
    #[inline(always)]
    pub unsafe fn load(p: *const i16) -> V {
        // SAFETY: see the function doc and the module note.
        unsafe { _mm512_loadu_si512(p.cast()) }
    }
    /// SAFETY: `p .. p + LANES` must be writable i16s.
    #[inline(always)]
    pub unsafe fn store(p: *mut i16, v: V) {
        // SAFETY: see the function doc and the module note.
        unsafe { _mm512_storeu_si512(p.cast(), v) }
    }
    /// SAFETY: `p .. p + LANES` must be readable i8s.
    #[inline(always)]
    pub unsafe fn load8(p: *const i8) -> V {
        // SAFETY: see the function doc and the module note.
        unsafe { _mm512_cvtepi8_epi16(_mm256_loadu_si256(p.cast())) }
    }
    #[inline(always)]
    pub fn add16(a: V, b: V) -> V {
        // SAFETY: the cfg on this module guarantees the target feature.
        unsafe { _mm512_add_epi16(a, b) }
    }
    #[inline(always)]
    pub fn sub16(a: V, b: V) -> V {
        // SAFETY: the cfg on this module guarantees the target feature.
        unsafe { _mm512_sub_epi16(a, b) }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
mod isa {
    use std::arch::x86_64::*;

    pub type V = __m256i;
    /// i16 lanes per vector.
    pub const LANES: usize = 16;

    // SAFETY (whole module): this module is compiled only with cfg(target_feature =
    // "avx2"), so every intrinsic used here is supported by the CPU the binary was built
    // for. Loads and stores are unaligned and the callers keep
    // `p .. p + LANES` inside one `[i16; HIDDEN]`.

    #[inline(always)]
    pub fn zero() -> V {
        // SAFETY: the cfg on this module guarantees the target feature.
        unsafe { _mm256_setzero_si256() }
    }
    /// SAFETY: `p .. p + LANES` must be readable i16s.
    #[inline(always)]
    pub unsafe fn load(p: *const i16) -> V {
        // SAFETY: see the function doc and the module note.
        unsafe { _mm256_loadu_si256(p.cast()) }
    }
    /// SAFETY: `p .. p + LANES` must be writable i16s.
    #[inline(always)]
    pub unsafe fn store(p: *mut i16, v: V) {
        // SAFETY: see the function doc and the module note.
        unsafe { _mm256_storeu_si256(p.cast(), v) }
    }
    /// SAFETY: `p .. p + LANES` must be readable i8s.
    #[inline(always)]
    pub unsafe fn load8(p: *const i8) -> V {
        // SAFETY: see the function doc and the module note.
        unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p.cast())) }
    }
    #[inline(always)]
    pub fn add16(a: V, b: V) -> V {
        // SAFETY: the cfg on this module guarantees the target feature.
        unsafe { _mm256_add_epi16(a, b) }
    }
    #[inline(always)]
    pub fn sub16(a: V, b: V) -> V {
        // SAFETY: the cfg on this module guarantees the target feature.
        unsafe { _mm256_sub_epi16(a, b) }
    }
}

// --------------------------------------------------------------------------------------
// SIMD kernels, written once over `isa`
// --------------------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub mod vector {
    use super::isa::{self, LANES};
    use super::{Col, Rows, HIDDEN};

    /// Vectors held in registers per tile in `refresh`: 8 of the 16 (AVX2) or 32
    /// (AVX-512) vector registers, leaving room for the column loads.
    const TILE: usize = 8;
    const TILE_LANES: usize = TILE * LANES;
    const _: () = assert!(HIDDEN % TILE_LANES == 0 && HIDDEN % (2 * LANES) == 0);

    /// Same result as `scalar::refresh`.
    #[inline]
    pub fn refresh(dst: &mut Col, bias: &Col, weights: &[Col], features: &[u16]) {
        for t in (0..HIDDEN).step_by(TILE_LANES) {
            let mut r = [isa::zero(); TILE];
            for (k, reg) in r.iter_mut().enumerate() {
                // SAFETY: t + k * LANES + LANES <= HIDDEN (TILE_LANES divides HIDDEN).
                *reg = unsafe { isa::load(bias.as_ptr().add(t + k * LANES)) };
            }
            for &f in features {
                let col = &weights[f as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    // SAFETY: as above.
                    *reg = isa::add16(*reg, unsafe { isa::load(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for (k, reg) in r.iter().enumerate() {
                // SAFETY: as above.
                unsafe { isa::store(dst.as_mut_ptr().add(t + k * LANES), *reg) };
            }
        }
    }

    /// Sum two signed byte columns at once. Interleaving corresponding bytes
    /// puts a pair of weights beside each other. Multiplication by two unsigned
    /// ones then widens and sums it exactly: each signed result is in -256..=254.
    #[cfg(not(any(target_feature = "avxvnni", target_feature = "avx512f")))]
    fn paired_threat_rows(dst: &mut Col, src: &Col, rows: Rows<'_>) {
        use std::arch::x86_64::*;
        for tile in (0..HIDDEN).step_by(TILE_LANES) {
            // SAFETY: the AVX2 module supplies these instructions. Each tile
            // spans TILE_LANES features within a validated HIDDEN-element row.
            unsafe {
                let mut r = [isa::zero(); TILE];
                for (k, v) in r.iter_mut().enumerate() {
                    *v = isa::load(src.as_ptr().add(tile + k * LANES));
                }
                for (indices, subtract) in [(rows.add16, false), (rows.sub16, true)] {
                    for &index in indices {
                        let row = &rows.w16[index as usize];
                        for (k, v) in r.iter_mut().enumerate() {
                            let w = isa::load(row.as_ptr().add(tile + k * LANES));
                            *v = if subtract { isa::sub16(*v, w) } else { isa::add16(*v, w) };
                        }
                    }
                }
                for (indices, subtract) in [(rows.add8, false), (rows.sub8, true)] {
                    if let [index] = indices.chunks_exact(2).remainder() {
                        let row = &rows.w8[*index as usize];
                        for (k, v) in r.iter_mut().enumerate() {
                            let w = isa::load8(row.as_ptr().add(tile + k * LANES));
                            *v = if subtract { isa::sub16(*v, w) } else { isa::add16(*v, w) };
                        }
                    }
                }
                // AVX2 interleaves inside each 128-bit lane. Move the accumulators
                // into that lane order once for all byte pairs in this tile.
                for v in r.chunks_exact_mut(2) {
                    let (a, b) = (v[0], v[1]);
                    v[0] = _mm256_permute2x128_si256::<0x20>(a, b);
                    v[1] = _mm256_permute2x128_si256::<0x31>(a, b);
                }
                let ones = _mm256_set1_epi8(1);
                for (indices, subtract) in [(rows.add8, false), (rows.sub8, true)] {
                    for pair in indices.chunks_exact(2) {
                        let a = &rows.w8[pair[0] as usize];
                        let b = &rows.w8[pair[1] as usize];
                        for (k, v) in r.chunks_exact_mut(2).enumerate() {
                            let i = tile + k * 32;
                            let x = _mm256_loadu_si256(a.as_ptr().add(i).cast());
                            let y = _mm256_loadu_si256(b.as_ptr().add(i).cast());
                            let low = _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(x, y));
                            let high = _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(x, y));
                            if subtract {
                                v[0] = isa::sub16(v[0], low);
                                v[1] = isa::sub16(v[1], high);
                            } else {
                                v[0] = isa::add16(v[0], low);
                                v[1] = isa::add16(v[1], high);
                            }
                        }
                    }
                }
                for (k, v) in r.chunks_exact(2).enumerate() {
                    let i = tile + k * 32;
                    isa::store(dst.as_mut_ptr().add(i), _mm256_permute2x128_si256::<0x20>(v[0], v[1]));
                    isa::store(
                        dst.as_mut_ptr().add(i + LANES),
                        _mm256_permute2x128_si256::<0x31>(v[0], v[1]),
                    );
                }
            }
        }
    }

    /// Same result as `scalar::update_rows`: one tile of registers at a time, as `refresh`.
    #[inline]
    pub fn update_rows(dst: &mut Col, src: &Col, rows: Rows<'_>) {
        #[cfg(not(any(target_feature = "avxvnni", target_feature = "avx512f")))]
        if rows.add8.len() / 2 + rows.sub8.len() / 2 >= 2 {
            return paired_threat_rows(dst, src, rows);
        }
        for t in (0..HIDDEN).step_by(TILE_LANES) {
            let mut r = [isa::zero(); TILE];
            // SAFETY (every load and store below): t + k * LANES + LANES <= HIDDEN
            // (TILE_LANES divides HIDDEN), inside one column or accumulator half.
            for (k, reg) in r.iter_mut().enumerate() {
                *reg = unsafe { isa::load(src.as_ptr().add(t + k * LANES)) };
            }
            for &a in rows.add16 {
                let col = &rows.w16[a as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    *reg = isa::add16(*reg, unsafe { isa::load(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for &s in rows.sub16 {
                let col = &rows.w16[s as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    *reg = isa::sub16(*reg, unsafe { isa::load(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for &a in rows.add8 {
                let col = &rows.w8[a as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    *reg = isa::add16(*reg, unsafe { isa::load8(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for &s in rows.sub8 {
                let col = &rows.w8[s as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    *reg = isa::sub16(*reg, unsafe { isa::load8(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for (k, reg) in r.iter().enumerate() {
                unsafe { isa::store(dst.as_mut_ptr().add(t + k * LANES), *reg) };
            }
        }
    }

    /// Same result as `scalar::rekey`: one tile of registers at a time, as `update_rows`.
    #[inline]
    pub fn rekey(dst: &mut Col, src: &Col, add: &Col, sub: &Col, rows: Rows<'_>) {
        for t in (0..HIDDEN).step_by(TILE_LANES) {
            let mut r = [isa::zero(); TILE];
            // SAFETY (every load and store below): t + k * LANES + LANES <= HIDDEN
            // (TILE_LANES divides HIDDEN), inside one column or accumulator half.
            for (k, reg) in r.iter_mut().enumerate() {
                let i = t + k * LANES;
                let (s, a) = unsafe { (isa::load(src.as_ptr().add(i)), isa::load(add.as_ptr().add(i))) };
                *reg = isa::sub16(isa::add16(s, a), unsafe { isa::load(sub.as_ptr().add(i)) });
            }
            for &a in rows.add16 {
                let col = &rows.w16[a as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    *reg = isa::add16(*reg, unsafe { isa::load(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for &s in rows.sub16 {
                let col = &rows.w16[s as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    *reg = isa::sub16(*reg, unsafe { isa::load(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for &a in rows.add8 {
                let col = &rows.w8[a as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    *reg = isa::add16(*reg, unsafe { isa::load8(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for &s in rows.sub8 {
                let col = &rows.w8[s as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    *reg = isa::sub16(*reg, unsafe { isa::load8(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for (k, reg) in r.iter().enumerate() {
                unsafe { isa::store(dst.as_mut_ptr().add(t + k * LANES), *reg) };
            }
        }
    }

    /// Same result as `scalar::patch`: one tile of registers at a time, as `refresh`.
    #[inline]
    pub fn patch(acc: &mut Col, out: &mut Col, weights: &[Col], adds: &[u16], subs: &[u16]) {
        for t in (0..HIDDEN).step_by(TILE_LANES) {
            let mut r = [isa::zero(); TILE];
            for (k, reg) in r.iter_mut().enumerate() {
                // SAFETY: t + k * LANES + LANES <= HIDDEN (TILE_LANES divides HIDDEN).
                *reg = unsafe { isa::load(acc.as_ptr().add(t + k * LANES)) };
            }
            for &a in adds {
                let col = &weights[a as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    // SAFETY: as above.
                    *reg = isa::add16(*reg, unsafe { isa::load(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for &s in subs {
                let col = &weights[s as usize];
                for (k, reg) in r.iter_mut().enumerate() {
                    // SAFETY: as above.
                    *reg = isa::sub16(*reg, unsafe { isa::load(col.as_ptr().add(t + k * LANES)) });
                }
            }
            for (k, reg) in r.iter().enumerate() {
                // SAFETY: as above.
                unsafe {
                    isa::store(acc.as_mut_ptr().add(t + k * LANES), *reg);
                    isa::store(out.as_mut_ptr().add(t + k * LANES), *reg);
                }
            }
        }
    }

    use crate::nnue::head::{L1Row, NZ_CAP, SF_HALF, SF_IN, SF_ONE_FT, SF_OUT};
    use std::arch::x86_64::*;

    /// For each 8-bit mask, the positions of its set bits in increasing order (the rest 0).
    static NZ_LUT: [[u16; 8]; 256] = {
        let mut t = [[0u16; 8]; 256];
        let mut m = 0;
        while m < 256 {
            let (mut k, mut b) = (0, 0);
            while b < 8 {
                if m & (1 << b) != 0 {
                    t[m][k] = b as u16;
                    k += 1;
                }
                b += 1;
            }
            m += 1;
        }
        t
    };

    /// Same result as `scalar::sf_activate`, 32 products per step in 256-bit registers (AVX-512
    /// builds too). Stockfish's `transform_perspective` multiplies with `mulhi` after a shift;
    /// here `mulhrs` rounds: with x, y in 0..=256, `mulhrs(x << 6, y)` = (64 x y + 2^14) >> 15
    /// = (x y + 256) >> 9 exactly (x << 6 <= 16,384 fits a signed word, x y <= 65,536 is exact
    /// in mulhrs's 32-bit product), at most 128, which packus keeps; the permute undoes
    /// packus's lane interleaving.
    ///
    /// The quad list: a quad is one 32-bit lane of the packed bytes, non-zero iff not equal to
    /// zero. The indices of a step's 8 non-zero quads come from a 256-entry table, offset by
    /// the step's first quad and stored 8 at a time; the count advances by how many there are.
    #[inline]
    pub fn sf_activate(us: &Col, them: &Col, a: &mut [u8; SF_IN], nz: &mut [u16; NZ_CAP]) -> usize {
        const _: () = assert!(NZ_CAP >= SF_IN / 4 + 8 && SF_HALF % 32 == 0);
        let mut n = 0usize;
        // SAFETY: AVX2 is guaranteed by this module's cfg. Each load reads 16 i16 at j or
        // j + 512 with j + 16 <= 512, inside `us` or `them`; the store writes 32 u8 at
        // 512 h + i + 32 <= SF_IN, inside `a`; the list store writes 8 u16 at n, where n
        // counts non-zero quads among those before this step, so n + 8 <= SF_IN / 4 + 8 <= NZ_CAP.
        unsafe {
            let zero = _mm256_setzero_si256();
            let one = _mm256_set1_epi16(SF_ONE_FT as i16);
            let eight = _mm_set1_epi16(8);
            let mut base = _mm_setzero_si128();
            for (h, src) in [us, them].into_iter().enumerate() {
                let p = src.as_ptr();
                let prod = |j: usize| {
                    let x =
                        _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(p.add(j).cast()), zero), one);
                    let y = _mm256_min_epi16(
                        _mm256_max_epi16(_mm256_loadu_si256(p.add(j + SF_HALF).cast()), zero),
                        one,
                    );
                    _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(x), y)
                };
                for i in (0..SF_HALF).step_by(32) {
                    let v =
                        _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(prod(i), prod(i + 16)));
                    _mm256_storeu_si256(a.as_mut_ptr().add(h * SF_HALF + i).cast(), v);
                    let zeros = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))) as usize;
                    let m = !zeros & 0xff;
                    let idx = _mm_add_epi16(_mm_loadu_si128(NZ_LUT[m].as_ptr().cast()), base);
                    _mm_storeu_si128(nz.as_mut_ptr().add(n).cast(), idx);
                    base = _mm_add_epi16(base, eight);
                    n += m.count_ones() as usize;
                }
            }
        }
        n
    }

    /// Same result as `scalar::sf_affine` when `nz` lists every non-zero quad of `a` (indices
    /// below Q): each listed quad adds its four activations times its row (32 outputs x 4
    /// weights, 128 bytes). The activations are at most 128 and the weights at most 127 in
    /// magnitude (head.rs checks), so on plain AVX2 every signed-word pair of `vpmaddubsw` is
    /// at most 2 x 128 x 127 = 32,512 < 2^15: Stockfish's sparse affine step (`maddubs`, then
    /// `madd` with ones; src/nnue/layers/affine_transform_sparse_input.h) is exact for any
    /// such weights, with no certificate. AVX-VNNI and AVX-512 VNNI use `vpdpbusd`. The sums
    /// are exact in any order: |d| <= 1,024 x 128 x 127 < 2^24.
    #[inline]
    pub fn sf_affine<const Q: usize>(a: &[u8], nz: &[u16], w: &[L1Row<SF_OUT>; Q], d: &mut [i32; SF_OUT]) {
        assert!(a.len() >= 4 * Q && Q.is_power_of_two());
        // The four activations of quad q (masked to 0..Q) as one u32 lane.
        let quad = |q: u16| {
            // SAFETY: 4 (q mod Q) + 4 <= 4 Q <= a.len(): an unaligned 4-byte read inside `a`.
            unsafe { a.as_ptr().add(4 * (usize::from(q) & (Q - 1))).cast::<i32>().read_unaligned() }
        };
        let row = |q: u16| w[usize::from(q) & (Q - 1)].as_ptr().cast::<i8>();
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512vnni"))]
        // SAFETY: the cfg guarantees the instructions; each row load reads 64 bytes at 64 r <
        // 128 inside the quad's row; the stores write d's 32 i32.
        unsafe {
            const U: usize = 4;
            let (quads, rest) = nz.as_chunks::<U>();
            let step = |acc: &mut [__m512i; 2], q: u16| {
                let v = _mm512_set1_epi32(quad(q));
                let r = row(q);
                for (k, x) in acc.iter_mut().enumerate() {
                    *x = _mm512_dpbusd_epi32(*x, v, _mm512_loadu_si512(r.add(64 * k).cast()));
                }
            };
            let mut acc = [[_mm512_setzero_si512(); 2]; U];
            for q in quads {
                for k in 0..U {
                    step(&mut acc[k], q[k]);
                }
            }
            for &q in rest {
                step(&mut acc[0], q);
            }
            for k in 0..2 {
                let s = _mm512_add_epi32(
                    _mm512_add_epi32(acc[0][k], acc[1][k]),
                    _mm512_add_epi32(acc[2][k], acc[3][k]),
                );
                _mm512_storeu_si512(d.as_mut_ptr().add(16 * k).cast(), s);
            }
        }
        #[cfg(all(
            target_feature = "avxvnni",
            not(all(target_feature = "avx512f", target_feature = "avx512vnni"))
        ))]
        // SAFETY: the cfg guarantees the instructions; each row load reads 32 bytes at 32 r <
        // 128 inside the quad's row; the stores write d's 32 i32.
        unsafe {
            const U: usize = 2;
            let (quads, rest) = nz.as_chunks::<U>();
            let step = |acc: &mut [__m256i; 4], q: u16| {
                let v = _mm256_set1_epi32(quad(q));
                let r = row(q);
                for (k, x) in acc.iter_mut().enumerate() {
                    *x = _mm256_dpbusd_avx_epi32(*x, v, _mm256_loadu_si256(r.add(32 * k).cast()));
                }
            };
            let mut acc = [[_mm256_setzero_si256(); 4]; U];
            for q in quads {
                for k in 0..U {
                    step(&mut acc[k], q[k]);
                }
            }
            for &q in rest {
                step(&mut acc[0], q);
            }
            for k in 0..4 {
                _mm256_storeu_si256(d.as_mut_ptr().add(8 * k).cast(), _mm256_add_epi32(acc[0][k], acc[1][k]));
            }
        }
        #[cfg(not(any(
            target_feature = "avxvnni",
            all(target_feature = "avx512f", target_feature = "avx512vnni")
        )))]
        // SAFETY: the cfg guarantees AVX2; each row load reads 32 bytes at 32 r < 128 inside
        // the quad's row; the stores write d's 32 i32.
        unsafe {
            const U: usize = 2;
            let ones = _mm256_set1_epi16(1);
            let (quads, rest) = nz.as_chunks::<U>();
            let step = |acc: &mut [__m256i; 4], q: u16| {
                let v = _mm256_set1_epi32(quad(q));
                let r = row(q);
                for (k, x) in acc.iter_mut().enumerate() {
                    let pair = _mm256_maddubs_epi16(v, _mm256_loadu_si256(r.add(32 * k).cast()));
                    *x = _mm256_add_epi32(*x, _mm256_madd_epi16(pair, ones));
                }
            };
            let mut acc = [[_mm256_setzero_si256(); 4]; U];
            for q in quads {
                for k in 0..U {
                    step(&mut acc[k], q[k]);
                }
            }
            for &q in rest {
                step(&mut acc[0], q);
            }
            for k in 0..4 {
                _mm256_storeu_si256(d.as_mut_ptr().add(8 * k).cast(), _mm256_add_epi32(acc[0][k], acc[1][k]));
            }
        }
    }
}

// --------------------------------------------------------------------------------------
// WebAssembly SIMD128 kernels (the browser build, web/)
// --------------------------------------------------------------------------------------

/// The browser build's kernels. Each gives exactly the scalar reference's result: i16 sums
/// wrap in both, in any order, and the head's products and sums are exact in i32 (at most
/// 1,024 products of 128 x 127). tools/web_check.mjs checks them end to end against the
/// native engine's bench.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod wasm {
    use core::arch::wasm32::*;

    use super::{Col, Col8, Rows, HIDDEN};
    use crate::nnue::head::{L1Row, NZ_CAP, SF_HALF, SF_IN, SF_ONE_FT, SF_OUT};

    /// i16 lanes in a vector.
    const LANES: usize = 8;
    /// Vectors held per pass over the columns.
    const TILE: usize = 8;
    const TILE_LANES: usize = TILE * LANES;
    const _: () = assert!(HIDDEN % TILE_LANES == 0 && SF_HALF % 16 == 0 && SF_OUT % 4 == 0);

    #[inline(always)]
    fn load(c: &Col, i: usize) -> v128 {
        assert!(i + LANES <= HIDDEN);
        // SAFETY: lanes i..i + 8 are inside the column (checked above); v128_load takes any
        // alignment. simd128 is guaranteed by this module's cfg.
        unsafe { v128_load(c.as_ptr().add(i).cast()) }
    }

    /// Eight i8 lanes of an i8 column from `i`, sign-extended to i16.
    #[inline(always)]
    fn load8(c: &Col8, i: usize) -> v128 {
        assert!(i + LANES <= HIDDEN);
        // SAFETY: bytes i..i + 8 are inside the column (checked above).
        unsafe { i16x8_load_extend_i8x8(c.as_ptr().add(i)) }
    }

    #[inline(always)]
    fn store(c: &mut Col, i: usize, v: v128) {
        assert!(i + LANES <= HIDDEN);
        // SAFETY: lanes i..i + 8 are inside the column (checked above).
        unsafe { v128_store(c.as_mut_ptr().add(i).cast(), v) }
    }

    /// One tile of `base`, as vectors.
    #[inline(always)]
    fn tile(base: &Col, t: usize) -> [v128; TILE] {
        std::array::from_fn(|k| load(base, t + k * LANES))
    }

    #[inline(always)]
    fn add(v: &mut [v128; TILE], c: &Col, t: usize) {
        for (k, x) in v.iter_mut().enumerate() {
            *x = i16x8_add(*x, load(c, t + k * LANES));
        }
    }

    #[inline(always)]
    fn sub(v: &mut [v128; TILE], c: &Col, t: usize) {
        for (k, x) in v.iter_mut().enumerate() {
            *x = i16x8_sub(*x, load(c, t + k * LANES));
        }
    }

    #[inline(always)]
    fn rows(v: &mut [v128; TILE], r: &Rows<'_>, t: usize) {
        for &a in r.add16 {
            add(v, &r.w16[a as usize], t);
        }
        for &s in r.sub16 {
            sub(v, &r.w16[s as usize], t);
        }
        for &a in r.add8 {
            let c = &r.w8[a as usize];
            for (k, x) in v.iter_mut().enumerate() {
                *x = i16x8_add(*x, load8(c, t + k * LANES));
            }
        }
        for &s in r.sub8 {
            let c = &r.w8[s as usize];
            for (k, x) in v.iter_mut().enumerate() {
                *x = i16x8_sub(*x, load8(c, t + k * LANES));
            }
        }
    }

    #[inline(always)]
    fn put(dst: &mut Col, t: usize, v: &[v128; TILE]) {
        for (k, x) in v.iter().enumerate() {
            store(dst, t + k * LANES, *x);
        }
    }

    /// Same result as `scalar::refresh`.
    pub fn refresh(dst: &mut Col, bias: &Col, weights: &[Col], features: &[u16]) {
        for t in (0..HIDDEN).step_by(TILE_LANES) {
            let mut v = tile(bias, t);
            for &f in features {
                add(&mut v, &weights[f as usize], t);
            }
            put(dst, t, &v);
        }
    }

    /// Same result as `scalar::update_rows`.
    pub fn update_rows(dst: &mut Col, src: &Col, r: Rows<'_>) {
        for t in (0..HIDDEN).step_by(TILE_LANES) {
            let mut v = tile(src, t);
            rows(&mut v, &r, t);
            put(dst, t, &v);
        }
    }

    /// Same result as `scalar::rekey`.
    pub fn rekey(dst: &mut Col, src: &Col, add_col: &Col, sub_col: &Col, r: Rows<'_>) {
        for t in (0..HIDDEN).step_by(TILE_LANES) {
            let mut v = tile(src, t);
            add(&mut v, add_col, t);
            sub(&mut v, sub_col, t);
            rows(&mut v, &r, t);
            put(dst, t, &v);
        }
    }

    /// Same result as `scalar::patch`.
    pub fn patch(acc: &mut Col, out: &mut Col, weights: &[Col], adds: &[u16], subs: &[u16]) {
        for t in (0..HIDDEN).step_by(TILE_LANES) {
            let mut v = tile(acc, t);
            for &a in adds {
                add(&mut v, &weights[a as usize], t);
            }
            for &s in subs {
                sub(&mut v, &weights[s as usize], t);
            }
            put(acc, t, &v);
            put(out, t, &v);
        }
    }

    /// Same result as `scalar::sf_activate`: 16 products at a time, through i32 (a product
    /// of two clamped values reaches 65,536), rounded, narrowed to u8 (at most 128), and
    /// the non-zero quads listed as they are written, in increasing order.
    pub fn sf_activate(us: &Col, them: &Col, a: &mut [u8; SF_IN], nz: &mut [u16; NZ_CAP]) -> usize {
        let zero = i16x8_splat(0);
        let one = i16x8_splat(SF_ONE_FT as i16);
        let round = i32x4_splat(256);
        let clamp = |x: v128| i16x8_min(i16x8_max(x, zero), one);
        let mut n = 0;
        for (h, x) in [us, them].into_iter().enumerate() {
            for j in (0..SF_HALF).step_by(16) {
                let (p0, p1) = (clamp(load(x, j)), clamp(load(x, j + 8)));
                let (q0, q1) = (clamp(load(x, SF_HALF + j)), clamp(load(x, SF_HALF + j + 8)));
                let shift = |v: v128| i32x4_shr(i32x4_add(v, round), 9);
                let lo = i16x8_narrow_i32x4(
                    shift(i32x4_extmul_low_i16x8(p0, q0)),
                    shift(i32x4_extmul_high_i16x8(p0, q0)),
                );
                let hi = i16x8_narrow_i32x4(
                    shift(i32x4_extmul_low_i16x8(p1, q1)),
                    shift(i32x4_extmul_high_i16x8(p1, q1)),
                );
                let bytes = u8x16_narrow_i16x8(lo, hi);
                let at = h * SF_HALF + j;
                let out: &mut [u8; 16] = (&mut a[at..at + 16]).try_into().unwrap();
                // SAFETY: `out` is 16 bytes of `a`; simd128 is guaranteed by the module's cfg.
                unsafe { v128_store(out.as_mut_ptr().cast(), bytes) };
                let mut mask = i32x4_bitmask(i32x4_ne(bytes, zero));
                while mask != 0 {
                    nz[n] = (at / 4) as u16 + mask.trailing_zeros() as u16;
                    n += 1;
                    mask &= mask - 1;
                }
            }
        }
        n
    }

    /// Same result as `scalar::sf_affine`, over the quads in `nz` only (the others are zero):
    /// each quad's four inputs against four outputs' four weights at a time, as i16 dot
    /// products into i32, the pairs of lanes added at the end.
    pub fn sf_affine<const Q: usize>(a: &[u8], nz: &[u16], w: &[L1Row<SF_OUT>; Q], d: &mut [i32; SF_OUT]) {
        const BLOCKS: usize = SF_OUT / 4;
        assert!(a.len() >= 4 * Q);
        let mut acc = [[i32x4_splat(0); 2]; BLOCKS];
        for &q in nz {
            let q = q as usize;
            let quad = u32::from_le_bytes(a[4 * q..4 * q + 4].try_into().unwrap());
            // a0 a1 a2 a3 a0 a1 a2 a3, as i16 (each at most 128).
            let x = u16x8_extend_low_u8x16(u32x4_splat(quad));
            let row: &L1Row<SF_OUT> = &w[q];
            for (b, pair) in acc.iter_mut().enumerate() {
                // SAFETY: bytes 16 b .. 16 b + 16 of the 128-byte row; simd128 by the cfg.
                let wv = unsafe { v128_load(row.as_ptr().add(4 * b).cast()) };
                pair[0] = i32x4_add(pair[0], i32x4_dot_i16x8(i16x8_extend_low_i8x16(wv), x));
                pair[1] = i32x4_add(pair[1], i32x4_dot_i16x8(i16x8_extend_high_i8x16(wv), x));
            }
        }
        for (b, [lo, hi]) in acc.into_iter().enumerate() {
            // lo: outputs 4b and 4b + 1 as two halves each; hi: 4b + 2 and 4b + 3.
            let s = i32x4_add(i32x4_shuffle::<0, 2, 4, 6>(lo, hi), i32x4_shuffle::<1, 3, 5, 7>(lo, hi));
            for k in 0..4 {
                d[4 * b + k] = i32x4_extract_lane_dyn(s, k);
            }
        }
    }

    #[inline(always)]
    fn i32x4_extract_lane_dyn(v: v128, k: usize) -> i32 {
        match k {
            0 => i32x4_extract_lane::<0>(v),
            1 => i32x4_extract_lane::<1>(v),
            2 => i32x4_extract_lane::<2>(v),
            _ => i32x4_extract_lane::<3>(v),
        }
    }
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub use scalar::{patch, refresh, rekey, sf_activate, sf_affine, update_rows};
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub use vector::{patch, refresh, rekey, sf_activate, sf_affine, update_rows};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use wasm::{patch, refresh, rekey, sf_activate, sf_affine, update_rows};

/// Which kernels this build uses, for `info string` and reports.
pub const KERNELS: &str = if cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
)) {
    "avx512-vnni"
} else if cfg!(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")) {
    "avx512"
} else if cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "avxvnni")) {
    "avx2-vnni"
} else if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
    "avx2"
} else if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) {
    "wasm-simd128"
} else {
    "scalar"
};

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
        /// Uniform in [-m, m].
        fn small(&mut self, m: i64) -> i16 {
            ((self.next() % (2 * m as u64 + 1)) as i64 - m) as i16
        }
        fn col(&mut self, m: i64) -> Box<Col> {
            let mut c = Box::new([0i16; HIDDEN]);
            for v in c.iter_mut() {
                *v = self.small(m);
            }
            c
        }
    }

    #[test]
    fn kernels_name() {
        // Guards against a build silently falling back to scalar on x86-64-v3 or newer.
        println!("nnue kernels: {KERNELS}");
        if cfg!(target_feature = "avx2") {
            assert_ne!(KERNELS, "scalar");
        }
    }

    #[test]
    fn refresh_matches_scalar() {
        let mut rng = Rng(7);
        let weights: Vec<Col> = (0..64).map(|_| *rng.col(600)).collect();
        for round in 0..50 {
            let bias = rng.col(if round % 2 == 0 { 300 } else { 32767 });
            let n = (rng.next() % 40) as usize;
            let features: Vec<u16> = (0..n).map(|_| (rng.next() % 64) as u16).collect();
            let (mut a, mut b) = (Box::new([0i16; HIDDEN]), Box::new([1i16; HIDDEN]));
            scalar::refresh(&mut a, &bias, &weights, &features);
            refresh(&mut b, &bias, &weights, &features);
            assert!(a[..] == b[..], "round {round}");
        }
    }

    #[test]
    fn update_rows_matches_scalar() {
        let mut rng = Rng(10);
        for round in 0..50 {
            let m = if round % 2 == 0 { 600 } else { 32767 };
            let w16: Vec<Col> = (0..64).map(|_| *rng.col(m)).collect();
            // i8 columns over the whole i8 range, so sign extension is exercised.
            let w8: Vec<super::Col8> = (0..64).map(|_| (*rng.col(127)).map(|x| x as i8)).collect();
            let src = rng.col(m);
            let mut list = |max: u64| -> Vec<u16> {
                let n = (rng.next() % max) as usize;
                (0..n).map(|_| (rng.next() % 64) as u16).collect()
            };
            let (add16, sub16, add8, sub8) = (list(5), list(5), list(40), list(40));
            let rows = Rows { w16: &w16, add16: &add16, sub16: &sub16, w8: &w8, add8: &add8, sub8: &sub8 };
            let (mut a, mut b) = (Box::new([0i16; HIDDEN]), Box::new([1i16; HIDDEN]));
            scalar::update_rows(&mut a, &src, rows);
            update_rows(&mut b, &src, rows);
            assert!(a[..] == b[..], "round {round}");
        }
    }

    #[test]
    fn rekey_matches_scalar() {
        let mut rng = Rng(11);
        for round in 0..50 {
            let m = if round % 2 == 0 { 600 } else { 32767 };
            let w16: Vec<Col> = (0..64).map(|_| *rng.col(m)).collect();
            let w8: Vec<super::Col8> = (0..64).map(|_| (*rng.col(127)).map(|x| x as i8)).collect();
            let (src, add, sub) = (rng.col(m), rng.col(m), rng.col(m));
            let mut list = |max: u64| -> Vec<u16> {
                let n = (rng.next() % max) as usize;
                (0..n).map(|_| (rng.next() % 64) as u16).collect()
            };
            let (add16, sub16, add8, sub8) = (list(3), list(3), list(20), list(20));
            let rows = Rows { w16: &w16, add16: &add16, sub16: &sub16, w8: &w8, add8: &add8, sub8: &sub8 };
            let (mut a, mut b) = (Box::new([0i16; HIDDEN]), Box::new([1i16; HIDDEN]));
            scalar::rekey(&mut a, &src, &add, &sub, rows);
            rekey(&mut b, &src, &add, &sub, rows);
            assert!(a[..] == b[..], "round {round}");
            // The definition: src + add - sub, then the rows.
            let base: Col = std::array::from_fn(|j| src[j].wrapping_add(add[j]).wrapping_sub(sub[j]));
            scalar::update_rows(&mut b, &base, rows);
            assert!(a[..] == b[..], "round {round}");
        }
    }

    #[test]
    fn patch_matches_scalar() {
        let mut rng = Rng(9);
        for round in 0..50 {
            let m = if round % 2 == 0 { 600 } else { 32767 };
            let weights: Vec<Col> = (0..64).map(|_| *rng.col(m)).collect();
            let start = rng.col(m);
            let (na, ns) = ((rng.next() % 40) as usize, (rng.next() % 40) as usize);
            let adds: Vec<u16> = (0..na).map(|_| (rng.next() % 64) as u16).collect();
            let subs: Vec<u16> = (0..ns).map(|_| (rng.next() % 64) as u16).collect();
            let (mut a, mut b) = (start.clone(), start.clone());
            let (mut oa, mut ob) = (Box::new([0i16; HIDDEN]), Box::new([1i16; HIDDEN]));
            scalar::patch(&mut a, &mut oa, &weights, &adds, &subs);
            patch(&mut b, &mut ob, &weights, &adds, &subs);
            assert!(a[..] == b[..] && oa[..] == ob[..] && a[..] == oa[..], "round {round}");
        }
    }
}
