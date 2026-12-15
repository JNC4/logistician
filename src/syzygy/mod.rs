//! Syzygy tablebase probing through the vendored Fathom library. Eleven small WDL tables
//! are built in to recognise drawn endings when no `SyzygyPath` is set.

/// Win/draw/loss from the side to move's view. Cursed wins and blessed losses
/// are draws under the 50-move rule.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Wdl {
    Loss,
    BlessedLoss,
    Draw,
    CursedWin,
    Win,
}

#[cfg(feature = "syzygy")]
mod embedded;
#[cfg(feature = "syzygy")]
mod fathom;
#[cfg(feature = "syzygy")]
mod ffi;
#[cfg(feature = "syzygy")]
pub use fathom::{certified_draw, init, max_pieces, probe_root, probe_wdl};

#[cfg(not(feature = "syzygy"))]
mod disabled {
    use super::Wdl;
    use crate::{board::Position, types::Move};

    pub fn init(_path: &str) -> u32 {
        0
    }

    pub fn max_pieces() -> u32 {
        0
    }

    pub fn certified_draw(_pos: &Position) -> bool {
        false
    }

    pub fn probe_wdl(_pos: &Position) -> Option<Wdl> {
        None
    }

    pub fn probe_root(_pos: &Position) -> Option<(Move, Wdl)> {
        None
    }
}

#[cfg(not(feature = "syzygy"))]
pub use disabled::{certified_draw, init, max_pieces, probe_root, probe_wdl};
