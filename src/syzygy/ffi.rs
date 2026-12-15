//! Hand-written bindings to Fathom and its two inline API wrappers in fathom.c.

use std::ffi::{c_char, c_uint};

use crate::board::Position;
use crate::types::{Color, PieceType};

#[repr(C)]
pub(super) struct ProbePosition {
    white: u64,
    black: u64,
    kings: u64,
    queens: u64,
    rooks: u64,
    bishops: u64,
    knights: u64,
    pawns: u64,
    pub(super) rule50: c_uint,
    castling: c_uint,
    ep: c_uint,
    white_to_move: bool,
}

impl From<&Position> for ProbePosition {
    fn from(pos: &Position) -> Self {
        Self {
            white: pos.color_bb(Color::White),
            black: pos.color_bb(Color::Black),
            kings: pos.pieces(PieceType::King),
            queens: pos.pieces(PieceType::Queen),
            rooks: pos.pieces(PieceType::Rook),
            bishops: pos.pieces(PieceType::Bishop),
            knights: pos.pieces(PieceType::Knight),
            pawns: pos.pieces(PieceType::Pawn),
            // Fathom stores the counter in a byte. A draw is claimable at 100.
            rule50: pos.halfmove_clock().min(100),
            castling: u32::from(pos.castling().0),
            ep: pos.ep_square().map_or(0, |sq| u32::from(sq.raw())),
            white_to_move: pos.side_to_move() == Color::White,
        }
    }
}

unsafe extern "C" {
    pub(super) fn tb_init(path: *const c_char) -> bool;
    pub(super) fn tb_free();
    pub(super) static mut TB_LARGEST: c_uint;
    #[link_name = "logistician_probe_wdl"]
    pub(super) fn tb_probe_wdl(pos: *const ProbePosition) -> c_uint;
    #[link_name = "logistician_probe_root"]
    pub(super) fn tb_probe_root(pos: *const ProbePosition) -> c_uint;
}
