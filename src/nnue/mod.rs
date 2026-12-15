//! NNUE evaluation.
//!
//! Each perspective has 1,024 hidden units, the sum of the bias and the rows of its active
//! inputs:
//! - 768 piece-square inputs under 32 king buckets, mirrored so that the perspective's king
//!   stands on files a-d (`king_key`), i16 rows;
//! - 7,680 threat inputs (`threats.rs`) and 1,488 pawn-pair inputs (`pairs.rs`), i8 rows.
//!
//! The output comes from one of 192 stacks with Stockfish's layer layout (`head.rs`). Every
//! step is integer and exact. The accumulator wraps in i16, so incremental updates (`Nnue`)
//! always equal a refresh.

mod accumulator;
mod head;
mod pairs;
mod simd;
mod threats;

pub use accumulator::Nnue;
pub use simd::KERNELS;

#[cfg(not(target_arch = "wasm32"))]
use std::sync::LazyLock;

use crate::board::Position;
use crate::types::*;

/// Piece-square inputs per king bucket.
pub const INPUTS: usize = 768;
/// Hidden units per perspective.
pub const HIDDEN: usize = 1024;
/// King buckets: one per square of files a-d.
const BUCKETS: usize = 32;
/// King keys: a bucket, mirrored or not.
const KEYS: usize = 2 * BUCKETS;

/// The file: a 64-byte header (this text, then zeros), the piece-square rows, the threat and
/// pawn-pair rows, the bias and the head.
const HEADER: &[u8] = b"logistician k32thrbp-s192-sf v1\n";
const FILE_BYTES: usize = 64
    + 2 * BUCKETS * INPUTS * HIDDEN
    + (threats::THREATS + pairs::PAIRS) * HIDDEN
    + 2 * HIDDEN
    + head::BYTES;
const _: () = assert!(FILE_BYTES == 66_560_832);
/// The loader rejects piece-square weights outside +-this.
const MAX_PSQ_WEIGHT: i32 = 960;

/// The embedded net file, chosen by build.rs. The browser build embeds none: the page fetches
/// the net and hands it to `load`.
#[cfg(not(target_arch = "wasm32"))]
static NET_BYTES: &[u8] = include_bytes!(env!("NET_FILE"));

/// Weight structs that may be allocated zero-filled.
///
/// # Safety
/// Implement only for `repr(C)` structs made of integer arrays, for which all-zero bytes are
/// a valid value.
pub(crate) unsafe trait Zeroable {}

/// A zero-filled `T` allocated directly on the heap (the weights are megabytes: never on the
/// stack).
pub(crate) fn zeroed_box<T: Zeroable>() -> Box<T> {
    let layout = std::alloc::Layout::new::<T>();
    assert!(layout.size() > 0);
    // SAFETY: `T: Zeroable`, so all-zero bytes are a valid `T`. The layout has non-zero
    // size (checked). A null return is handled before use. `Box::from_raw` takes memory
    // from the global allocator with exactly `Layout::new::<T>()`, which is how `Box<T>`
    // frees it.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout).cast::<T>();
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(ptr)
    }
}

/// Rows of `HIDDEN` values starting on a 64-byte boundary, so that no vector load of a row
/// is split across two cache lines.
struct AlignedRows<T> {
    rows: Vec<T>,
    at: usize,
}

impl<T: Copy + Default> AlignedRows<T> {
    fn new(n: usize) -> Self {
        let pad = 64 / std::mem::size_of::<T>();
        let mut rows: Vec<T> = Vec::with_capacity(n * HIDDEN + pad);
        let at = rows.as_ptr().align_offset(64);
        assert!(at < pad, "row buffer cannot be 64-byte aligned");
        rows.resize(at, T::default());
        AlignedRows { rows, at }
    }

    /// Append a row. Never past the capacity `new` reserved, so the buffer never moves.
    fn push(&mut self, row: &[T; HIDDEN]) {
        assert!(self.rows.len() + HIDDEN <= self.rows.capacity());
        self.rows.extend_from_slice(row);
    }

    fn get(&self) -> &[[T; HIDDEN]] {
        self.rows[self.at..].as_chunks::<HIDDEN>().0
    }
}

/// For each perspective and square of its own king, which block of piece-square inputs is in
/// use: `key = 2 * bucket + mirrored`. The king's square is seen from the perspective (Black's
/// rank-mirrored) and mirrored left to right if it is on files e-h; the bucket is then that
/// square, `rank * 4 + file`.
static KING_KEYS: [[u8; 64]; 2] = {
    let mut key = [[0u8; 64]; 2];
    let mut p = 0;
    while p < 2 {
        let mut sq = 0;
        while sq < 64 {
            let k = if p == 0 { sq } else { sq ^ 56 };
            let flip = if k % 8 > 3 { 1 } else { 0 };
            let file = if flip == 1 { 7 - k % 8 } else { k % 8 };
            key[p][sq] = (2 * ((k / 8) * 4 + file) + flip) as u8;
            sq += 1;
        }
        p += 1;
    }
    key
};

/// The key of `perspective` with its own king on `king`.
#[inline(always)]
fn king_key(perspective: Color, king: Square) -> usize {
    KING_KEYS[perspective.idx()][king.idx()] as usize
}

/// The piece-square input of `piece` on `sq` for `perspective`, whose king's key is `key`.
#[inline(always)]
fn psq_feature(key: usize, perspective: Color, piece: Piece, sq: Square) -> usize {
    INPUTS * (key >> 1) + (feature_index(perspective, piece, sq) ^ (7 * (key & 1)))
}

/// The piece-square input of `piece` on `sq` for `perspective` within a king bucket: the
/// perspective's own pieces first, and Black sees the board rank-mirrored.
#[inline(always)]
pub fn feature_index(perspective: Color, piece: Piece, sq: Square) -> usize {
    (piece.color() != perspective) as usize * 384
        + piece.piece_type().idx() * 64
        + sq.relative(perspective).idx()
}

/// Per-perspective hidden values, indexed by Color (White = 0).
#[derive(Clone)]
#[repr(C, align(64))]
pub struct Accumulator {
    pub vals: [[i16; HIDDEN]; 2],
}

pub struct Net {
    /// Piece-square rows, `INPUTS * bucket + feature` (`psq_feature`).
    psq: AlignedRows<i16>,
    bias: AlignedRows<i16>,
    /// The threat rows, then the pawn-pair rows.
    rows8: AlignedRows<i8>,
    head: Box<head::Head>,
}

impl Net {
    /// Parse and check a net file. Errors say what is wrong with the bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Net, String> {
        if bytes.len() != FILE_BYTES {
            return Err(format!("the net has {} bytes, not {FILE_BYTES}", bytes.len()));
        }
        if bytes[..HEADER.len()] != *HEADER || bytes[HEADER.len()..64].iter().any(|&b| b != 0) {
            return Err("the net does not start with Logistician's header".into());
        }
        let (psq_bytes, rest) = bytes[64..].split_at(2 * BUCKETS * INPUTS * HIDDEN);
        let (rows8_bytes, rest) = rest.split_at((threats::THREATS + pairs::PAIRS) * HIDDEN);
        let (bias_bytes, head_bytes) = rest.split_at(2 * HIDDEN);
        let i16_row = |b: &[u8]| -> [i16; HIDDEN] {
            std::array::from_fn(|i| i16::from_le_bytes([b[2 * i], b[2 * i + 1]]))
        };

        let mut psq = AlignedRows::new(BUCKETS * INPUTS);
        for encoded in psq_bytes.chunks_exact(2 * HIDDEN) {
            let row = i16_row(encoded);
            if row.iter().any(|&w| i32::from(w).abs() > MAX_PSQ_WEIGHT) {
                return Err("out-of-range piece-square weight".into());
            }
            psq.push(&row);
        }
        let mut rows8 = AlignedRows::new(threats::THREATS + pairs::PAIRS);
        for (r, encoded) in rows8_bytes.chunks_exact(HIDDEN).enumerate() {
            let row: [i8; HIDDEN] = std::array::from_fn(|i| encoded[i] as i8);
            if r >= threats::THREATS && row.contains(&i8::MIN) {
                return Err("out-of-range pawn-pair weight".into());
            }
            rows8.push(&row);
        }
        let mut bias = AlignedRows::new(1);
        bias.push(&i16_row(bias_bytes));
        let head = head::Head::from_bytes(head_bytes)?;
        Ok(Net { psq, bias, rows8, head })
    }

    fn bias(&self) -> &[i16; HIDDEN] {
        &self.bias.get()[0]
    }

    /// Both accumulator halves of `pos` from scratch.
    pub fn refresh(&self, pos: &Position, acc: &mut Accumulator) {
        for p in Color::ALL {
            // At most 64 pieces even in odd FENs; 32 in chess.
            let mut feats = [0u16; 64];
            let mut n = 0;
            let key = king_key(p, pos.king_square(p));
            let mut occ = pos.occupied();
            while occ != 0 {
                let sq = pop_lsb(&mut occ);
                let pc = pos.piece_on(sq).expect("refresh: occupied square without a piece");
                feats[n] = psq_feature(key, p, pc, sq) as u16;
                n += 1;
            }
            simd::refresh(&mut acc.vals[p.idx()], self.bias(), self.psq.get(), &feats[..n]);
        }
        let board = threats::Board::of(pos);
        let attacks = threats::Threats::of(&board);
        for p in Color::ALL {
            let mut active = [0; threats::MAX_LIST];
            let mut n = threats::active(&board, &attacks, p, &mut active, 0);
            n = pairs::active([board.pieces[0][0], board.pieces[1][0]], p, &mut active, n);
            let base = acc.vals[p.idx()];
            let rows = simd::Rows {
                w16: &[],
                add16: &[],
                sub16: &[],
                w8: self.rows8.get(),
                add8: &active[..n],
                sub8: &[],
            };
            simd::update_rows(&mut acc.vals[p.idx()], &base, rows);
        }
    }

    /// The net's output for `pos`'s side to move from `pos`'s computed accumulator.
    #[inline(always)]
    pub fn output_in(&self, acc: &Accumulator, pos: &Position, scratch: &mut head::Scratch) -> i32 {
        self.head.output_in(acc, pos.side_to_move(), head::stack(pos), scratch)
    }

    /// refresh + output.
    pub fn evaluate_fresh(&self, pos: &Position) -> i32 {
        let mut acc = Accumulator { vals: [[0; HIDDEN]; 2] };
        self.refresh(pos, &mut acc);
        self.output_in(&acc, pos, &mut head::Scratch::new())
    }
}

#[cfg(not(target_arch = "wasm32"))]
static NET: LazyLock<Net> = LazyLock::new(|| {
    Net::from_bytes(NET_BYTES)
        .unwrap_or_else(|e| panic!("embedded net: {e}; rebuild with EVALFILE=<a net file>"))
});

/// Check and load the embedded net. Called once by `crate::init()`.
#[cfg(not(target_arch = "wasm32"))]
pub fn init() {
    LazyLock::force(&NET);
}

/// The loaded net. Only valid after `crate::init()` (it loads the net if needed).
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn net() -> &'static Net {
    &NET
}

/// The browser build's net: set once by `load`, from the file the page fetched.
#[cfg(target_arch = "wasm32")]
static NET: std::sync::OnceLock<Net> = std::sync::OnceLock::new();

/// The browser build loads its net with `load`, not here.
#[cfg(target_arch = "wasm32")]
pub fn init() {}

/// Check and load a net file's bytes (the browser build). Err on a bad file, or if a net is
/// already loaded.
#[cfg(target_arch = "wasm32")]
pub fn load(bytes: &[u8]) -> Result<(), String> {
    let net = Net::from_bytes(bytes)?;
    NET.set(net).map_err(|_| "a net is already loaded".to_string())
}

/// The loaded net. Only valid after `load`.
#[cfg(target_arch = "wasm32")]
#[inline]
pub fn net() -> &'static Net {
    NET.get().expect("no net loaded")
}

/// The loaded net's value of `pos` for its side to move, computed from scratch.
pub fn evaluate_fresh(pos: &Position) -> i32 {
    net().evaluate_fresh(pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_net_loads() {
        crate::init();
        assert_eq!(net().psq.get().len(), BUCKETS * INPUTS);
        assert_eq!(net().rows8.get().len(), threats::THREATS + pairs::PAIRS);
        assert!(net().psq.get().iter().flatten().any(|&w| w != 0));
    }

    #[test]
    fn rejects_wrong_size_and_header() {
        let mut bytes = NET_BYTES.to_vec();
        assert!(Net::from_bytes(&bytes[..FILE_BYTES - 64]).err().unwrap().contains("bytes"));
        bytes[3] ^= 1;
        assert!(Net::from_bytes(&bytes).err().unwrap().contains("header"));
    }

    #[test]
    fn king_keys() {
        let sq = |s: &str| Square::parse(s).unwrap();
        let (w, b) = (Color::White, Color::Black);
        for (king, persp, bucket, flip) in [
            ("a1", w, 0, 0),
            ("g1", w, 1, 1),
            ("e1", w, 3, 1),
            ("c2", w, 6, 0),
            ("e4", w, 15, 1),
            ("h8", w, 28, 1),
            ("e8", b, 3, 1),
            ("b7", b, 5, 0),
            ("h1", b, 28, 1),
        ] {
            assert_eq!(king_key(persp, sq(king)), 2 * bucket + flip, "{king} {persp:?}");
        }
        for persp in Color::ALL {
            let mut seen = [false; KEYS];
            for s in 0..64 {
                seen[king_key(persp, Square::from_index(s))] = true;
            }
            assert!(seen.iter().all(|&k| k), "every key occurs");
        }
    }

    #[test]
    fn psq_feature_mirrors_the_file() {
        let sq = |s: &str| Square::parse(s).unwrap();
        let (w, b, n) = (Color::White, Color::Black, Piece::WhiteKnight);
        // Key 2 * 3 + 1, bucket 3 mirrored: a knight on b1 is the input of one on g1.
        assert_eq!(psq_feature(7, w, n, sq("b1")), 3 * INPUTS + feature_index(w, n, sq("g1")));
        assert_eq!(psq_feature(6, w, n, sq("b1")), 3 * INPUTS + feature_index(w, n, sq("b1")));
        assert_eq!(psq_feature(0, b, n, sq("b1")), feature_index(b, n, sq("b1")));
    }
}
