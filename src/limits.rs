//! Search limits from a UCI `go` command.
//!
//! The UCI layer fills it; the time manager and the search read it. All times are in
//! milliseconds. A limit that was not given is `None`. Negative clock values from a GUI
//! are clamped to 0 by the parser.

use crate::types::Color;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    /// Moves until the next time control, for repeating controls such as 40 moves in
    /// 15 minutes. `movestogo 1` means this move is the last one before the clock is
    /// topped up.
    pub movestogo: Option<u32>,
    /// Maximum iterative-deepening depth.
    pub depth: Option<i32>,
    /// Maximum nodes, summed over all threads.
    pub nodes: Option<u64>,
    /// Exact time to think for this move.
    pub movetime: Option<u64>,
    /// `go infinite`, or a bare `go`: search until `stop`.
    pub infinite: bool,
}

impl Limits {
    /// Remaining clock time of `c`, if given.
    pub fn time(&self, c: Color) -> Option<u64> {
        match c {
            Color::White => self.wtime,
            Color::Black => self.btime,
        }
    }

    /// Increment of `c` (0 if not given).
    pub fn inc(&self, c: Color) -> u64 {
        match c {
            Color::White => self.winc,
            Color::Black => self.binc,
        }
        .unwrap_or(0)
    }

    /// True if the search must stop on its own (anything but `infinite` with no limit).
    pub fn is_limited(&self) -> bool {
        !self.infinite
            && (self.wtime.is_some()
                || self.btime.is_some()
                || self.depth.is_some()
                || self.nodes.is_some()
                || self.movetime.is_some())
    }
}
