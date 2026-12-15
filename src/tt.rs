//! Transposition table.
//!
//! Layout (fixed):
//! - Bucket = 32 bytes, 32-byte aligned, 3 entries, stored as 4 `AtomicU64` words. All
//!   access is through relaxed atomic loads and stores: no `unsafe`, no data races in the
//!   Rust sense. Racing threads can tear a bucket; the check below detects it.
//! - Word 0 holds the three 16-bit check tags: bits 16*i..16*i+16 = tag of entry i.
//!   Bits 48..64 are reserved (0).
//! - Words 1..4 hold the entries' data, one u64 each:
//!     bits  0..16  move (Move::raw)
//!     bits 16..32  score as i16, mate/TB scores made ply-independent by value_to_tt
//!     bits 32..48  static eval as i16 (VALUE_NONE if not computed)
//!     bits 48..56  depth + DEPTH_OFFSET as u8 (0 = empty slot)
//!     bits 56..58  bound (types::Bound)
//!     bit  58      was_pv
//!     bits 59..64  generation (5 bits, wraps at 32)
//! - Index: bucket = ((key as u128 * buckets as u128) >> 64). The tag uses the LOW 16 bits
//!   of the key, which the index does not depend on.
//! - Tag stored = (key & 0xFFFF) ^ fold16(data), fold16(d) = (d ^ d>>16 ^ d>>32 ^ d>>48) as u16.
//!   A probe hits slot i iff tag_i == (key & 0xFFFF) ^ fold16(data_i) and depth byte != 0.
//!   A torn read (tag from one store, data from another) then fails with probability
//!   about 1 - 2^-16. TT moves are still checked with movegen::is_legal before use.
//! - Size: Hash MiB * 2^20 / 32 buckets (no power-of-two requirement).
//!
//! Replacement policy:
//! - Slot choice: the slot holding the same position, else an empty slot, else the slot
//!   with the lowest (depth byte + 2 * was_pv - 8 * age), age = (generation - entry
//!   generation) mod 32.
//! - Same position: write if the new bound is Exact, or new depth + 4 + 2 * was_pv > old
//!   depth, or the entry is from an older generation; otherwise keep it but take the new
//!   move, if any. When writing with a NONE move, keep the old move.
//! - Different position: always write.
//!
//! Memory: the buckets live in one block from `alloc_zeroed`, owned by `BucketArray`. A
//! new table is never written by us: for large sizes the allocator maps fresh pages that
//! the kernel zeroes on first touch. `clear` (multi-threaded) is only for later resets.
//! Tables of 2 MiB and more start on a 2 MiB boundary and are advised to the kernel as
//! huge-page memory (`madvise`, Linux), which cuts the TLB misses of random probes where
//! transparent huge pages are enabled only on request. The only `unsafe` here
//! is that allocation, the advice and `prefetch`.

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::mem::{align_of, size_of};
use std::ptr::NonNull;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU64, AtomicU8};

use crate::board::Position;
use crate::types::*;

/// Added to the depth before storing it in a u8. Depths from -(DEPTH_OFFSET - 1) to
/// 255 - DEPTH_OFFSET can be stored; byte 0 means "empty".
pub const DEPTH_OFFSET: i32 = 8;

/// Replacement credit, in depth units, of an entry stored by a node that is or was on the
/// principal variation: such entries are worth keeping a little longer.
const PV_DEPTH_BONUS: i32 = 2;

/// What a probe returns. `score` is already converted back with value_from_tt.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TtHit {
    pub mv: Move,
    pub score: Value,
    pub eval: Value,
    pub depth: Depth,
    pub bound: Bound,
    pub was_pv: bool,
}

#[repr(C, align(32))]
struct Bucket {
    words: [AtomicU64; 4],
}

const _: () = assert!(size_of::<Bucket>() == 32 && align_of::<Bucket>() == 32);

/// Entries per bucket.
const SLOTS: usize = 3;
/// Buckets per MiB of hash.
const BUCKETS_PER_MB: usize = (1 << 20) / size_of::<Bucket>();
/// The generation is 5 bits.
const GENERATION_MASK: u8 = 31;
/// Smallest and largest storable depth bytes (0 marks an empty slot).
const DEPTH_BYTE_MIN: i32 = 1;
const DEPTH_BYTE_MAX: i32 = u8::MAX as i32;

pub struct TranspositionTable {
    buckets: BucketArray,
    /// Current generation, 0..32.
    generation: AtomicU8,
}

impl TranspositionTable {
    /// A cleared table of `mb` MiB (at least 1).
    pub fn new(mb: usize) -> TranspositionTable {
        TranspositionTable { buckets: BucketArray::zeroed(bucket_count(mb)), generation: AtomicU8::new(0) }
    }

    /// Reallocate to `mb` MiB; contents are lost. Only called between searches.
    pub fn resize(&mut self, mb: usize) {
        let len = bucket_count(mb);
        // Free the old block before allocating the new one, so two big tables never
        // coexist.
        self.buckets = BucketArray::zeroed(1);
        self.buckets = BucketArray::zeroed(len);
        self.generation.store(0, Relaxed);
    }

    /// Zero every bucket, splitting the work over up to `threads` threads. Only called
    /// between searches (ucinewgame, bench start).
    ///
    /// Also resets the generation, so a cleared table behaves exactly like a new one.
    pub fn clear(&self, threads: usize) {
        let buckets = self.buckets.as_slice();
        let threads = threads.clamp(1, buckets.len());
        let mut parts = buckets.chunks(buckets.len().div_ceil(threads));
        let first = parts.next();
        std::thread::scope(|s| {
            for part in parts {
                s.spawn(move || zero_buckets(part));
            }
            if let Some(part) = first {
                zero_buckets(part);
            }
        });
        self.generation.store(0, Relaxed);
    }

    /// Advance the generation. Called once at the start of every `go`.
    pub fn new_search(&self) {
        let g = self.generation.load(Relaxed);
        self.generation.store(g.wrapping_add(1) & GENERATION_MASK, Relaxed);
    }

    /// Look up `key`. `ply` is the distance from the root, used to convert mate scores.
    /// Inlined: every node probes, and a call costs more than the probe's own work
    /// (inlining `store`, which is larger, costs more than it saves).
    #[inline(always)]
    pub fn probe(&self, key: u64, ply: usize) -> Option<TtHit> {
        let bucket = self.bucket(key);
        let tags = bucket.words[0].load(Relaxed);
        for slot in 0..SLOTS {
            let data = bucket.words[1 + slot].load(Relaxed);
            if holds(tags, data, slot, key) {
                return Some(decode(data, ply));
            }
        }
        None
    }

    /// Store a search result. `score` is from the side to move's view at this node;
    /// it is converted with value_to_tt(score, ply). `eval` may be VALUE_NONE.
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        key: u64,
        mv: Move,
        score: Value,
        eval: Value,
        depth: Depth,
        bound: Bound,
        was_pv: bool,
        ply: usize,
    ) {
        let bucket = self.bucket(key);
        let generation = self.generation.load(Relaxed);
        let tags = bucket.words[0].load(Relaxed);
        let data: [u64; SLOTS] = std::array::from_fn(|slot| bucket.words[1 + slot].load(Relaxed));
        let depth_byte = (depth + DEPTH_OFFSET).clamp(DEPTH_BYTE_MIN, DEPTH_BYTE_MAX) as u8;

        let mut mv = mv;
        let slot = match (0..SLOTS).find(|&slot| holds(tags, data[slot], slot, key)) {
            Some(slot) => {
                let old = data[slot];
                let write = bound == Bound::Exact
                    || depth_byte as i32 + 4 + PV_DEPTH_BONUS * was_pv as i32 > depth_byte_of(old) as i32
                    || generation_of(old) != generation;
                if !write {
                    // Keep the entry, but take a new move for it.
                    let mut data = old;
                    if mv != Move::NONE && mv.raw() != old as u16 {
                        data = (data & !0xFFFF) | mv.raw() as u64;
                    }
                    // Secondary aging (Stockfish's): a kept bound that claims a mate or TB
                    // result at depth >= 5 loses a ply each time a store passes it by, so
                    // stale decisive bounds give way.
                    let old_depth = depth_byte_of(old) as i32 - DEPTH_OFFSET;
                    let old_bound = (old >> 56) & 3;
                    let old_score = (old >> 16) as u16 as i16 as Value;
                    if old_depth >= 5 && old_bound != Bound::Exact as u64 && is_decisive(old_score) {
                        data -= 1 << 48;
                    }
                    if data != old {
                        bucket.words[1 + slot].store(data, Relaxed);
                        let shift = 16 * slot;
                        let tags = bucket.words[0].load(Relaxed) & !(0xFFFF << shift);
                        bucket.words[0].store(tags | (tag(key, data) as u64) << shift, Relaxed);
                    }
                    return;
                }
                if mv == Move::NONE {
                    mv = Move::from_raw(old as u16);
                }
                slot
            }
            None => (0..SLOTS)
                .find(|&slot| depth_byte_of(data[slot]) == 0)
                .or_else(|| (0..SLOTS).min_by_key(|&slot| worth(data[slot], generation)))
                .unwrap_or(0),
        };

        let stored = value_to_tt(score, ply);
        debug_assert!(i16::try_from(stored).is_ok(), "tt: score {score} at ply {ply} does not fit");
        debug_assert!(i16::try_from(eval).is_ok(), "tt: eval {eval} does not fit");
        let new = mv.raw() as u64
            | (stored as i16 as u16 as u64) << 16
            | (eval as i16 as u16 as u64) << 32
            | (depth_byte as u64) << 48
            | (bound as u8 as u64) << 56
            | (was_pv as u64) << 58
            | (generation as u64) << 59;
        bucket.words[1 + slot].store(new, Relaxed);
        // Reload the tag word just before writing it, to keep the window in which a racing
        // store to another slot of this bucket can be undone as short as possible. A lost
        // tag only makes that slot miss (its tag no longer matches its data).
        let shift = 16 * slot;
        let tags = bucket.words[0].load(Relaxed) & !(0xFFFF << shift);
        bucket.words[0].store(tags | (tag(key, new) as u64) << shift, Relaxed);
    }

    /// The entry for `key`, if present, loses `1` of stored depth: its bound pointed the
    /// wrong way for a cutoff that its depth would have allowed.
    pub fn penalize(&self, key: u64) {
        let bucket = self.bucket(key);
        let tags = bucket.words[0].load(Relaxed);
        for slot in 0..SLOTS {
            let data = bucket.words[1 + slot].load(Relaxed);
            if holds(tags, data, slot, key) {
                let byte = depth_byte_of(data);
                if byte > DEPTH_BYTE_MIN as u8 + 1 {
                    let new = (data & !(0xFF << 48)) | ((byte - 1) as u64) << 48;
                    bucket.words[1 + slot].store(new, Relaxed);
                    let shift = 16 * slot;
                    let tags = bucket.words[0].load(Relaxed) & !(0xFFFF << shift);
                    bucket.words[0].store(tags | (tag(key, new) as u64) << shift, Relaxed);
                }
                return;
            }
        }
    }

    /// Hint the CPU to load the bucket for `key` (x86 prefetcht0). Never faults.
    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let p = (self.bucket(key) as *const Bucket).cast::<i8>();
            // SAFETY: a prefetch is only a hint to the cache: it never faults and changes
            // no program state, whatever the address (here a live bucket). SSE, which
            // provides it, is part of the x86-64 baseline.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(p) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    /// Permille of used entries of the current generation, sampled over the first 1000
    /// buckets (or all, if fewer). For UCI `info hashfull`.
    pub fn hashfull(&self) -> u32 {
        let buckets = self.buckets.as_slice();
        let sample = &buckets[..buckets.len().min(1000)];
        let generation = self.generation.load(Relaxed);
        let used = sample
            .iter()
            .flat_map(|bucket| &bucket.words[1..])
            .map(|word| word.load(Relaxed))
            .filter(|&data| depth_byte_of(data) != 0 && generation_of(data) == generation)
            .count();
        (used * 1000 / (sample.len() * SLOTS)) as u32
    }

    pub fn size_mb(&self) -> usize {
        self.buckets.as_slice().len() / BUCKETS_PER_MB
    }

    /// The bucket for `key`.
    #[inline(always)]
    fn bucket(&self, key: u64) -> &Bucket {
        let buckets = self.buckets.as_slice();
        &buckets[((key as u128 * buckets.len() as u128) >> 64) as usize]
    }
}

/// Mate and TB scores are stored relative to the node, not the root:
/// v >= VALUE_TB_WIN_IN_MAX_PLY -> v + ply; v <= -VALUE_TB_WIN_IN_MAX_PLY -> v - ply;
/// otherwise v. VALUE_NONE passes through unchanged.
pub fn value_to_tt(v: Value, ply: usize) -> Value {
    if v == VALUE_NONE {
        v
    } else if v >= VALUE_TB_WIN_IN_MAX_PLY {
        v + ply as Value
    } else if v <= -VALUE_TB_WIN_IN_MAX_PLY {
        v - ply as Value
    } else {
        v
    }
}

/// Inverse of value_to_tt.
pub fn value_from_tt(v: Value, ply: usize) -> Value {
    if v == VALUE_NONE {
        v
    } else if v >= VALUE_TB_WIN_IN_MAX_PLY {
        v - ply as Value
    } else if v <= -VALUE_TB_WIN_IN_MAX_PLY {
        v + ply as Value
    } else {
        v
    }
}

/// The key the table files a position under: its Zobrist key, changed every 8 plies of the
/// 50-move counter from 14 on, so entries do not carry scores across very different
/// distances to a 50-move draw (as Stockfish's table does).
#[inline(always)]
pub fn table_key(key: u64, halfmove: u32) -> u64 {
    if halfmove < 14 {
        key
    } else {
        key ^ (u64::from((halfmove - 14) / 8) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
}

/// `table_key` of a position.
#[inline(always)]
pub fn position_key(pos: &Position) -> u64 {
    table_key(pos.key(), pos.halfmove_clock())
}

/// Buckets in a table of `mb` MiB (at least 1).
fn bucket_count(mb: usize) -> usize {
    mb.max(1).checked_mul(BUCKETS_PER_MB).expect("tt: hash size overflows usize")
}

/// The XOR of the four 16-bit quarters of `d`. Computed with two rotations: the low 16 bits
/// of `x = d ^ (d rotated by 32)` are quarters 0 ^ 2, and those of `x` rotated by 16 are
/// quarters 1 ^ 3. A rotation takes no register copy (BMI2's `rorx`), so this is four
/// operations instead of the shifts' six plus copies.
#[inline(always)]
fn fold16(d: u64) -> u16 {
    let x = d ^ d.rotate_right(32);
    (x ^ x.rotate_right(16)) as u16
}

/// The check tag stored for `key` with entry data `data`.
#[inline(always)]
fn tag(key: u64, data: u64) -> u16 {
    key as u16 ^ fold16(data)
}

/// Whether slot `slot`, with tag word `tags` and entry data `data`, holds `key`.
#[inline(always)]
fn holds(tags: u64, data: u64, slot: usize, key: u64) -> bool {
    depth_byte_of(data) != 0 && (tags >> (16 * slot)) as u16 == tag(key, data)
}

#[inline(always)]
fn depth_byte_of(data: u64) -> u8 {
    (data >> 48) as u8
}

#[inline(always)]
fn generation_of(data: u64) -> u8 {
    (data >> 59) as u8
}

/// Replacement worth of an occupied slot: the lowest is replaced first.
#[inline(always)]
fn worth(data: u64, generation: u8) -> i32 {
    let age = generation.wrapping_sub(generation_of(data)) & GENERATION_MASK;
    depth_byte_of(data) as i32 + PV_DEPTH_BONUS * was_pv_of(data) as i32 - 8 * age as i32
}

#[inline(always)]
fn was_pv_of(data: u64) -> bool {
    data >> 58 & 1 != 0
}

#[inline(always)]
fn decode(data: u64, ply: usize) -> TtHit {
    TtHit {
        mv: Move::from_raw(data as u16),
        score: value_from_tt((data >> 16) as u16 as i16 as Value, ply),
        eval: (data >> 32) as u16 as i16 as Value,
        depth: depth_byte_of(data) as Depth - DEPTH_OFFSET,
        bound: Bound::from_bits((data >> 56) as u8),
        was_pv: was_pv_of(data),
    }
}

fn zero_buckets(buckets: &[Bucket]) {
    for bucket in buckets {
        for word in &bucket.words {
            word.store(0, Relaxed);
        }
    }
}

/// Owner of the bucket storage: `len` buckets in one zeroed block, freed on drop.
///
/// The block is requested with 8-byte alignment and spare bytes, and the buckets start at
/// its first boundary of `table_align(len)` (32 bytes, or 2 MiB for tables that span a huge
/// page). Requesting that alignment would be simpler, but for alignments above 16 std's
/// allocator implements `alloc_zeroed` as an aligned allocation plus a memset, which writes
/// the whole table on one thread. With 8-byte alignment it uses `calloc`, which for large
/// blocks maps pages the kernel zeroes lazily. The spare bytes are never touched, so they
/// cost address space, not memory.
struct BucketArray {
    block: NonNull<u8>,
    layout: Layout,
    first: NonNull<Bucket>,
    len: usize,
}

impl BucketArray {
    const BLOCK_ALIGN: usize = align_of::<AtomicU64>();
    /// The x86-64 huge page size.
    const HUGE_PAGE: usize = 2 << 20;

    /// Where the buckets start: on a huge-page boundary if the table spans a huge page,
    /// else on a bucket boundary.
    fn table_align(len: usize) -> usize {
        if len.saturating_mul(size_of::<Bucket>()) >= Self::HUGE_PAGE {
            Self::HUGE_PAGE
        } else {
            align_of::<Bucket>()
        }
    }

    /// `len` (at least 1) zeroed buckets.
    fn zeroed(len: usize) -> BucketArray {
        assert!(len > 0);
        let align = Self::table_align(len);
        let spare = align - Self::BLOCK_ALIGN;
        let table_bytes = len.checked_mul(size_of::<Bucket>()).expect("tt: hash size overflows usize");
        let bytes = table_bytes.checked_add(spare).expect("tt: hash size overflows usize");
        let layout = Layout::from_size_align(bytes, Self::BLOCK_ALIGN).expect("tt: hash size too large");
        // SAFETY: the layout has a non-zero size.
        let block = unsafe { alloc_zeroed(layout) };
        let Some(block) = NonNull::new(block) else { handle_alloc_error(layout) };
        // The block is BLOCK_ALIGN-aligned, so the next `align` boundary is at most
        // `spare` bytes in, and `len` buckets fit after it.
        let offset = block.as_ptr().addr().wrapping_neg() & (align - 1);
        assert!(offset <= spare);
        let first = NonNull::new(block.as_ptr().wrapping_add(offset).cast::<Bucket>()).unwrap();
        if align == Self::HUGE_PAGE {
            advise_huge_pages(first.as_ptr().cast(), table_bytes);
        }
        BucketArray { block, layout, first, len }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[Bucket] {
        // SAFETY: `first` is 32-byte aligned and is followed by `len * 32` bytes of the
        // block, which `self` owns and keeps allocated until drop. The allocator zeroed the
        // bytes, and all-zero bytes are a valid `[AtomicU64; 4]`. All later access goes
        // through the atomics, so handing out shared references is sound.
        unsafe { std::slice::from_raw_parts(self.first.as_ptr(), self.len) }
    }
}

impl Drop for BucketArray {
    fn drop(&mut self) {
        // SAFETY: `block` came from `alloc_zeroed(self.layout)` and is freed only here.
        unsafe { dealloc(self.block.as_ptr(), self.layout) }
    }
}

/// Ask the kernel to back `bytes` bytes from `start` (2 MiB aligned, inside a live
/// allocation) with transparent huge pages. Only advice: where huge pages are off or
/// unavailable the call fails or does nothing, and the table works the same.
#[cfg(target_os = "linux")]
fn advise_huge_pages(start: *mut u8, bytes: usize) {
    use std::ffi::{c_int, c_void};
    extern "C" {
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    /// From the Linux uapi headers (`asm-generic/mman-common.h`), the same on every arch.
    const MADV_HUGEPAGE: c_int = 14;
    // SAFETY: madvise(MADV_HUGEPAGE) changes neither the contents nor the validity of
    // the range, which is page-aligned and lies inside our own allocation; it only tells
    // the kernel how to back pages that are faulted in later. Its result is ignored on
    // purpose: failure leaves ordinary pages.
    unsafe { madvise(start.cast::<c_void>(), bytes, MADV_HUGEPAGE) };
}

#[cfg(not(target_os = "linux"))]
fn advise_huge_pages(_start: *mut u8, _bytes: usize) {}

// SAFETY: a BucketArray owns its block exclusively, like a Box<[Bucket]>, and the
// buckets are atomics (Send and Sync), so it can move to and be shared by other threads.
unsafe impl Send for BucketArray {}
unsafe impl Sync for BucketArray {}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(raw: u16) -> Move {
        Move::from_raw(raw)
    }

    #[test]
    fn fold16_is_the_xor_of_the_four_quarters() {
        let mut d = 0x0123_4567_89AB_CDEFu64;
        for _ in 0..10_000 {
            assert_eq!(fold16(d), (d ^ d >> 16 ^ d >> 32 ^ d >> 48) as u16);
            d = d.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17) ^ 0xD1B5_4A32_D192_ED03;
        }
    }

    /// Keys sharing the bucket of `0xDEAD_BEEF_0000_0000` (they differ in the low bits).
    const BASE: u64 = 0xDEAD_BEEF_0000_0000;

    #[test]
    fn buckets_are_aligned_and_sized() {
        for mb in [0, 1, 3, 16] {
            let tt = TranspositionTable::new(mb);
            let buckets = tt.buckets.as_slice();
            assert_eq!(buckets.as_ptr().addr() % 32, 0);
            // Tables of 2 MiB and more start on a huge-page boundary.
            if mb >= 2 {
                assert_eq!(buckets.as_ptr().addr() % (2 << 20), 0);
            }
            assert_eq!(buckets.len(), mb.max(1) * 32768);
            assert_eq!(tt.size_mb(), mb.max(1));
            assert!(buckets.iter().all(|b| b.words.iter().all(|w| w.load(Relaxed) == 0)));
        }
    }

    #[test]
    fn depths_are_clamped() {
        let tt = TranspositionTable::new(1);
        tt.store(BASE + 1, mv(1), 0, 0, 1000, Bound::Exact, false, 0);
        tt.store(BASE + 2, mv(2), 0, 0, -1000, Bound::Exact, false, 0);
        tt.store(BASE + 3, mv(3), 0, 0, -DEPTH_OFFSET, Bound::Exact, false, 0);
        assert_eq!(tt.probe(BASE + 1, 0).unwrap().depth, 255 - DEPTH_OFFSET);
        assert_eq!(tt.probe(BASE + 2, 0).unwrap().depth, 1 - DEPTH_OFFSET);
        assert_eq!(tt.probe(BASE + 3, 0).unwrap().depth, 1 - DEPTH_OFFSET);
    }

    #[test]
    fn every_bit_pattern_round_trips() {
        let tt = TranspositionTable::new(1);
        for generation in 0..32 {
            for (i, bound) in [Bound::None, Bound::Upper, Bound::Lower, Bound::Exact].into_iter().enumerate()
            {
                let key = BASE ^ (generation as u64) << 8 ^ i as u64;
                let hit = TtHit {
                    mv: mv(0xFFFF - i as u16),
                    score: -VALUE_EVAL_MAX + i as Value,
                    eval: VALUE_EVAL_MAX - i as Value,
                    depth: 255 - DEPTH_OFFSET - i as Depth,
                    bound,
                    was_pv: i % 2 == 0,
                };
                tt.store(key, hit.mv, hit.score, hit.eval, hit.depth, hit.bound, hit.was_pv, 7);
                assert_eq!(tt.probe(key, 7), Some(hit));
            }
            tt.new_search();
        }
    }

    #[test]
    fn same_position_keeps_deeper_entry_of_this_search() {
        let tt = TranspositionTable::new(1);
        tt.store(BASE, mv(1), 10, 0, 10, Bound::Lower, false, 0);
        // Not Exact, not deep enough (5 + 4 <= 10), same generation: kept, but the move is
        // taken.
        tt.store(BASE, mv(2), 20, 0, 5, Bound::Upper, false, 0);
        assert_eq!(tt.probe(BASE, 0).map(|h| (h.mv, h.score, h.depth)), Some((mv(2), 10, 10)));
        // A NONE move changes nothing.
        tt.store(BASE, Move::NONE, 25, 0, 5, Bound::Upper, false, 0);
        assert_eq!(tt.probe(BASE, 0).map(|h| (h.mv, h.score, h.depth)), Some((mv(2), 10, 10)));
        // 7 + 4 > 10: written.
        tt.store(BASE, mv(3), 30, 0, 7, Bound::Upper, false, 0);
        assert_eq!(tt.probe(BASE, 0).map(|h| (h.mv, h.depth)), Some((mv(3), 7)));
        // Exact always writes.
        tt.store(BASE, mv(4), 40, 0, 1, Bound::Exact, false, 0);
        assert_eq!(tt.probe(BASE, 0).map(|h| (h.mv, h.depth)), Some((mv(4), 1)));
        // Older generation: written, however shallow.
        tt.store(BASE, mv(5), 50, 0, 20, Bound::Lower, false, 0);
        tt.new_search();
        tt.store(BASE, Move::NONE, 60, 0, 0, Bound::Upper, false, 0);
        assert_eq!(tt.probe(BASE, 0).map(|h| (h.mv, h.score, h.depth)), Some((mv(5), 60, 0)));
    }

    #[test]
    fn replacement_prefers_shallow_and_old_entries() {
        let tt = TranspositionTable::new(1);
        tt.store(BASE + 1, mv(1), 0, 0, 20, Bound::Exact, false, 0);
        tt.store(BASE + 2, mv(2), 0, 0, 6, Bound::Exact, false, 0);
        tt.store(BASE + 3, mv(3), 0, 0, 10, Bound::Exact, false, 0);
        // Lowest depth (6) goes.
        tt.store(BASE + 4, mv(4), 0, 0, 1, Bound::Exact, false, 0);
        assert!(tt.probe(BASE + 2, 0).is_none());
        assert!([1, 3, 4].iter().all(|&i| tt.probe(BASE + i, 0).is_some()));
        // Two searches later the depth-20 entry is worth 28 - 16 = 12, the others
        // (depth 10 and 1) are worth 2 and -7, so the depth-1 one goes.
        tt.new_search();
        tt.new_search();
        tt.store(BASE + 5, mv(5), 0, 0, 3, Bound::Exact, false, 0);
        assert!(tt.probe(BASE + 4, 0).is_none());
        // Refresh 3 and 5 in the current search; now the old depth-20 entry (12) is the
        // lowest against 18 and 15.
        tt.store(BASE + 3, mv(3), 0, 0, 10, Bound::Exact, false, 0);
        tt.store(BASE + 5, mv(5), 0, 0, 7, Bound::Exact, false, 0);
        tt.store(BASE + 6, mv(6), 0, 0, 1, Bound::Exact, false, 0);
        assert!(tt.probe(BASE + 1, 0).is_none());
        assert!([3, 5, 6].iter().all(|&i| tt.probe(BASE + i, 0).is_some()));
    }

    #[test]
    fn pv_entries_are_kept_longer() {
        let tt = TranspositionTable::new(1);
        tt.store(BASE + 1, mv(1), 0, 0, 6, Bound::Exact, true, 0);
        tt.store(BASE + 2, mv(2), 0, 0, 7, Bound::Exact, false, 0);
        tt.store(BASE + 3, mv(3), 0, 0, 9, Bound::Exact, false, 0);
        // Worth 6 + 2 against 7 and 9: the depth-7 entry goes, not the shallower PV one.
        tt.store(BASE + 4, mv(4), 0, 0, 1, Bound::Exact, false, 0);
        assert!(tt.probe(BASE + 2, 0).is_none());
        assert!([1, 3, 4].iter().all(|&i| tt.probe(BASE + i, 0).is_some()));
        // Same position: a PV store 5 plies shallower overwrites (5 + 4 + 2 > 10); a
        // non-PV one does not.
        tt.store(BASE + 3, mv(3), 0, 0, 10, Bound::Lower, false, 0);
        tt.store(BASE + 3, mv(5), 0, 0, 5, Bound::Upper, false, 0);
        assert_eq!(tt.probe(BASE + 3, 0).map(|h| h.depth), Some(10));
        tt.store(BASE + 3, mv(5), 0, 0, 5, Bound::Upper, true, 0);
        assert_eq!(tt.probe(BASE + 3, 0).map(|h| (h.depth, h.was_pv)), Some((5, true)));
    }

    #[test]
    fn torn_entries_miss() {
        let tt = TranspositionTable::new(1);
        tt.store(BASE + 1, mv(1), 1, 1, 5, Bound::Exact, false, 0);
        let bucket = tt.bucket(BASE + 1);
        assert_eq!(bucket.words[0].load(Relaxed) >> 48, 0, "reserved bits stay zero");
        // Data from another store under this slot's tag: the fold no longer matches.
        let data = bucket.words[1].load(Relaxed);
        bucket.words[1].store(data ^ 1 << 20, Relaxed);
        assert!(tt.probe(BASE + 1, 0).is_none());
        bucket.words[1].store(data, Relaxed);
        assert!(tt.probe(BASE + 1, 0).is_some());
    }

    #[test]
    fn generation_wraps_and_clear_resets_it() {
        let tt = TranspositionTable::new(1);
        for _ in 0..32 {
            tt.new_search();
        }
        assert_eq!(tt.generation.load(Relaxed), 0);
        tt.new_search();
        tt.store(BASE, mv(1), 0, 0, 3, Bound::Exact, false, 0);
        assert_eq!(generation_of(tt.bucket(BASE).words[1].load(Relaxed)), 1);
        tt.clear(1);
        assert_eq!(tt.generation.load(Relaxed), 0);
        assert!(tt.probe(BASE, 0).is_none());
    }

    #[test]
    fn clear_handles_any_thread_count() {
        let tt = TranspositionTable::new(1);
        for threads in [0, 1, 3, 7] {
            let mut key = 1u64;
            for _ in 0..10_000 {
                key = key.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(threads as u64 + 1);
                tt.store(key, mv(1), 0, 0, 3, Bound::Exact, false, 0);
            }
            tt.clear(threads);
            let buckets = tt.buckets.as_slice();
            assert!(buckets.iter().all(|b| b.words.iter().all(|w| w.load(Relaxed) == 0)));
        }
    }

    #[test]
    fn prefetch_any_key() {
        let tt = TranspositionTable::new(1);
        for key in [0, 1, u64::MAX, BASE] {
            tt.prefetch(key);
        }
    }
}
