//! Logistician, a UCI chess engine.

pub mod attacks;
pub mod bench;
pub mod board;
pub mod clock;
pub mod eval;
pub mod limits;
pub mod movegen;
pub mod nnue;
pub mod perft;
pub mod search;
pub mod syzygy;
pub mod threads;
pub mod time;
pub mod tt;
pub mod types;
pub mod uci;
/// The browser build's interface (web/): compiled only for wasm32.
#[cfg(target_arch = "wasm32")]
pub mod web;

pub const ENGINE_NAME: &str = "Logistician";
pub const ENGINE_AUTHOR: &str = "Julius Chandler";
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// One-time global initialisation (the net). Idempotent and thread-safe. Call it before
/// searching or evaluating.
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        nnue::init();
    });
}
