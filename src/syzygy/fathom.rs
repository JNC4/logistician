use std::ffi::CString;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::RwLock;

use super::{embedded, ffi, Wdl};
use crate::board::Position;
use crate::movegen;
use crate::types::{CastlingRights, Color, Move, PieceType, Square};

// All C calls take this lock. WDL probes may share it; root probing, loading,
// and freeing tables require exclusive access to Fathom's process-wide state.
enum Source {
    Pending,
    Embedded,
    ExternalOrUnavailable,
}
static TABLES: RwLock<Source> = RwLock::new(Source::Pending);
// The search checks this at every node, including when no tables are loaded.
static LARGEST: AtomicU32 = AtomicU32::new(0);

/// Load a colon-separated list of directories between searches. An empty path
/// or "<empty>" unloads the tables. Returns the greatest available piece count.
pub fn init(path: &str) -> u32 {
    let mut tables = TABLES.write().unwrap();
    let path = path.trim_matches(':');
    *tables =
        if path.is_empty() || path == "<empty>" { Source::Pending } else { Source::ExternalOrUnavailable };
    let path = CString::new(path).ok().filter(|_| !path.is_empty() && path != "<empty>");
    // SAFETY: We hold exclusive access. tb_init copies the NUL-terminated path
    // before returning. TB_LARGEST is read while still holding the lock.
    let largest = unsafe {
        match path {
            Some(path) if ffi::tb_init(path.as_ptr()) => ffi::TB_LARGEST,
            _ => {
                ffi::tb_free();
                0
            }
        }
    };
    LARGEST.store(largest, Ordering::Relaxed);
    largest
}

/// Largest piece count available (zero when no tables are loaded).
#[inline]
pub fn max_pieces() -> u32 {
    LARGEST.load(Ordering::Relaxed)
}

fn decode_wdl(value: u32) -> Option<Wdl> {
    match value {
        0 => Some(Wdl::Loss),
        1 => Some(Wdl::BlessedLoss),
        2 => Some(Wdl::Draw),
        3 => Some(Wdl::CursedWin),
        4 => Some(Wdl::Win),
        _ => None,
    }
}

/// Probe WDL after a zeroing move below the root. Safe to call from all workers.
pub fn probe_wdl(pos: &Position) -> Option<Wdl> {
    if pos.halfmove_clock() != 0 || pos.castling() != CastlingRights::NONE {
        return None;
    }
    let _tables = TABLES.read().unwrap();
    if pos.piece_count() > max_pieces() {
        return None;
    }
    let input = ffi::ProbePosition::from(pos);
    // SAFETY: input has the wrapper's C layout and lives through the call.
    // Fathom's threaded WDL prober may share this read lock with other probes.
    decode_wdl(unsafe { ffi::tb_probe_wdl(&input) })
}

/// Probe DTZ on the main worker at the root. Returns a legal move and its WDL
/// under the 50-move rule, or None for a terminal or unavailable position.
pub fn probe_root(pos: &Position) -> Option<(Move, Wdl)> {
    if pos.castling() != CastlingRights::NONE || pos.piece_count() > max_pieces() {
        return None;
    }
    let result = {
        let _tables = TABLES.write().unwrap();
        if pos.piece_count() > max_pieces() {
            return None;
        }
        let input = ffi::ProbePosition::from(pos);
        // SAFETY: The write lock excludes all other Fathom calls. The C
        // wrapper consumes this valid input synchronously and requests no array.
        unsafe { ffi::tb_probe_root(&input) }
    };

    // tbprobe.h: FAILED has an invalid WDL nibble; CHECKMATE and STALEMATE
    // contain only the WDL nibble, with no move.
    let wdl = decode_wdl(result & 0xf)?;
    if result == 4 || result == 2 {
        return None;
    }
    let from = Square::from_index(((result >> 10) & 63) as usize);
    let to = Square::from_index(((result >> 4) & 63) as usize);
    let capture = if pos.piece_on(to).is_some() { Move::CAPTURE } else { Move::QUIET };
    let flag = match (result >> 16) & 7 {
        0 if result & (1 << 19) != 0 => Move::EN_PASSANT,
        0 if (pos.pieces(PieceType::Pawn) & from.bb()) != 0 && from.rank().abs_diff(to.rank()) == 2 => {
            Move::DOUBLE_PUSH
        }
        0 => capture,
        1 => Move::PROMO_QUEEN | capture,
        2 => Move::PROMO_ROOK | capture,
        3 => Move::PROMO_BISHOP | capture,
        4 => Move::PROMO_KNIGHT | capture,
        _ => return None,
    };
    let mv = Move::new(from, to, flag);
    movegen::is_legal(pos, mv).then_some((mv, wdl))
}

/// Only a clock-zero unconditional draw can cut off a nonzero-clock search.
pub fn certified_draw(pos: &Position) -> bool {
    if pos.piece_count() > 5
        || pos.pieces(PieceType::Pawn) | pos.pieces(PieceType::Queen) != 0
        || pos.castling() != CastlingRights::NONE
    {
        return false;
    }
    // Encode each side's rook, bishop and knight counts in separate base-four digits.
    let material = |side| {
        let bb = pos.color_bb(side);
        16 * (bb & pos.pieces(PieceType::Rook)).count_ones()
            + 4 * (bb & pos.pieces(PieceType::Bishop)).count_ones()
            + (bb & pos.pieces(PieceType::Knight)).count_ones()
    };
    let w = material(Color::White);
    let b = material(Color::Black);
    if !matches!((w.max(b), w.min(b)), (20 | 17, 16 | 0) | (16, 16 | 4 | 1 | 0) | (4 | 2 | 1, 0)) {
        return false;
    }

    let mut tables = TABLES.read().unwrap();
    if matches!(*tables, Source::Pending) {
        drop(tables);
        let mut state = TABLES.write().unwrap();
        if matches!(*state, Source::Pending) {
            // SAFETY: the path lives through tb_init and we hold the exclusive Fathom lock.
            *state = if embedded::path().is_some_and(|path| unsafe { ffi::tb_init(path.as_ptr()) }) {
                Source::Embedded
            } else {
                Source::ExternalOrUnavailable
            };
        }
        drop(state);
        tables = TABLES.read().unwrap();
    }
    if !matches!(*tables, Source::Embedded) {
        return false;
    }
    let mut input = ffi::ProbePosition::from(pos);
    input.rule50 = 0;
    // SAFETY: the read guard keeps the tables loaded throughout this thread-safe probe.
    decode_wdl(unsafe { ffi::tb_probe_wdl(&input) }) == Some(Wdl::Draw)
}
