//! The browser build's interface (wasm32 only; `web/engine.js` is the other side).
//!
//! The page talks to the engine in text, the way a GUI talks UCI, one command per call:
//!
//!   position startpos|fen <FEN> [moves ...]  set the game
//!   go movetime <ms> | depth <d> | nodes <n>  search it: info lines, then `bestmove`
//!   ucinewgame                               clear the hash and the histories
//!   legal                                    `legal <move> ...`: the legal moves, in UCI
//!   status                                   `status <state> check <0|1> fen <FEN>`, where
//!                                            state is playing, checkmate, stalemate,
//!                                            threefold, fifty or material
//!   eval                                     `eval <cp>`: the static evaluation (side to move)
//!   bench                                    the native `bench` (same positions, depth and
//!                                            hash), so the browser build can be checked
//!                                            against the native one's node count
//!
//! Every line goes to the page through the import `env.emit`, during a search too, so the
//! page can show the search as it runs. This build embeds no net: the page fetches the net
//! file and hands it over with `web_start` first. One thread, no tablebases.

use std::cell::RefCell;
use std::sync::Arc;

use crate::clock::Instant;
use crate::movegen::legal_moves;
use crate::search::IterationInfo;
use crate::threads::{InfoFn, SearchJob, ThreadPool};
use crate::uci::{format_info, parse_go, parse_position, Game};

#[link(wasm_import_module = "env")]
extern "C" {
    /// One line of output: `len` bytes of UTF-8 at `ptr`, valid only during the call.
    fn emit(ptr: *const u8, len: usize);
}

fn say(line: &str) {
    // SAFETY: the pointer and length describe `line`, which outlives the call; the page
    // copies the bytes out before returning.
    unsafe { emit(line.as_ptr(), line.len()) }
}

struct Session {
    pool: ThreadPool,
    game: Game,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// A buffer of `len` bytes for the page to write a net file or a command into. Ownership
/// passes back with `web_start` or `web_command`, which free it.
#[no_mangle]
pub extern "C" fn web_alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()) as *mut u8
}

/// Take back a buffer from `web_alloc`.
///
/// SAFETY: `ptr` and `len` must be exactly what `web_alloc` returned and was given, and the
/// buffer must not be used again.
unsafe fn take(ptr: *mut u8, len: usize) -> Box<[u8]> {
    Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len))
}

/// Load the net file the page fetched (`len` bytes at `ptr`, from `web_alloc`; freed here)
/// and start the engine with `hash_mb` MiB of hash. Returns 0 when ready, 1 if the net was
/// refused (the reason is emitted as an `info string`).
///
/// # Safety
/// `ptr` and `len` must come from one `web_alloc(len)`, not used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn web_start(ptr: *mut u8, len: usize, hash_mb: usize) -> u32 {
    std::panic::set_hook(Box::new(|info| say(&format!("info string panic: {info}"))));
    let bytes = take(ptr, len);
    let loaded = crate::nnue::load(&bytes);
    drop(bytes);
    if let Err(e) = loaded {
        say(&format!("info string net refused: {e}"));
        return 1;
    }
    crate::init();
    let game = parse_position(&["startpos"]).expect("startpos parses").0;
    let session = Session { pool: ThreadPool::new(1, hash_mb), game };
    SESSION.with(|s| *s.borrow_mut() = Some(session));
    0
}

/// Run one command (`len` bytes of UTF-8 at `ptr`, from `web_alloc`; freed here).
///
/// # Safety
/// `ptr` and `len` must come from one `web_alloc(len)`, not used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn web_command(ptr: *mut u8, len: usize) {
    let bytes = take(ptr, len);
    let line = String::from_utf8_lossy(&bytes).into_owned();
    drop(bytes);
    SESSION.with(|s| match s.borrow_mut().as_mut() {
        Some(session) => session.handle(&line),
        None => say("info string the engine has not started"),
    });
}

impl Session {
    fn handle(&mut self, line: &str) {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        match tokens.first().copied() {
            Some("position") => match parse_position(&tokens[1..]) {
                Ok((game, illegal)) => {
                    if let Some(m) = illegal {
                        say(&format!("info string illegal move {m}"));
                    }
                    self.game = game;
                }
                Err(e) => say(&format!("info string {e}")),
            },
            Some("go") => self.go(&tokens[1..]),
            Some("bench") => bench(),
            Some("eval") => say(&format!("eval {}", crate::eval::evaluate_fresh(&self.game.pos))),
            Some("ucinewgame") => self.pool.new_game(),
            Some("legal") => {
                let moves: Vec<String> = legal_moves(&self.game.pos).iter().map(|m| m.to_uci()).collect();
                say(&format!("legal {}", moves.join(" ")));
            }
            Some("status") => say(&format!(
                "status {} check {} fen {}",
                self.state(),
                u8::from(self.game.pos.in_check()),
                self.game.pos.to_fen()
            )),
            Some(other) => say(&format!("info string unknown command '{other}'")),
            None => {}
        }
    }

    fn go(&mut self, args: &[&str]) {
        let received = Instant::now();
        let limits = parse_go(args);
        // Nothing can stop a search here once it runs, so it must have a limit.
        if !limits.is_limited() {
            say("info string go: needs movetime, depth, nodes or a clock");
            return;
        }
        let job = SearchJob {
            root: self.game.pos,
            game_keys: self.game.keys.clone(),
            limits,
            move_overhead_ms: 0,
            game_ply: self.game.ply,
            start: received,
        };
        let on_info: InfoFn = Arc::new(|info: &IterationInfo| say(&format_info(info)));
        let result = self.pool.search_inline(job, Some(on_info));
        say(&format!("info depth {} nodes {}", result.depth, result.nodes));
        say(&format!("bestmove {}", result.best_move));
    }

    /// Whether the game is over, by the rules (not by the engine's view of the position).
    fn state(&self) -> &'static str {
        let pos = &self.game.pos;
        if legal_moves(pos).is_empty() {
            return if pos.in_check() { "checkmate" } else { "stalemate" };
        }
        if pos.halfmove_clock() >= 100 {
            return "fifty";
        }
        let key = pos.key();
        if self.game.keys.iter().filter(|&&k| k == key).count() >= 2 {
            return "threefold";
        }
        if insufficient_material(&pos.to_fen()) {
            return "material";
        }
        "playing"
    }
}

/// `bench::run(BENCH_DEPTH, 1, 16, false)` with the search on this thread: a fresh pool of
/// 16 MiB, cleared once, then every bench position in order to the bench depth.
fn bench() {
    use crate::bench::{BENCH_DEPTH, BENCH_FENS};
    use crate::board::Position;
    use crate::limits::Limits;
    use crate::types::Color;

    let mut pool = ThreadPool::new(1, 16);
    pool.new_game();
    let limits = Limits { depth: Some(BENCH_DEPTH), ..Limits::default() };
    let started = Instant::now();
    let mut nodes = 0;
    for fen in BENCH_FENS {
        let root = Position::from_fen(fen).expect("bench positions parse");
        let game_ply =
            2 * root.fullmove_number().saturating_sub(1) + (root.side_to_move() == Color::Black) as u32;
        let job = SearchJob {
            root,
            game_keys: Vec::new(),
            limits: limits.clone(),
            move_overhead_ms: 0,
            game_ply,
            start: Instant::now(),
        };
        let n = pool.search_inline(job, None).nodes;
        say(&format!("info string bench position nodes {n}"));
        nodes += n;
    }
    let time_ms = started.elapsed().as_millis() as u64;
    say(&format!("bench nodes {nodes} time {time_ms} nps {}", nodes * 1000 / time_ms.max(1)));
}

/// No sequence of legal moves can mate: kings alone, a king and one minor piece against
/// a king, or kings with bishops all on squares of one colour.
fn insufficient_material(fen: &str) -> bool {
    let board = fen.split(' ').next().unwrap_or("");
    let mut minors = 0;
    let mut knights = 0;
    let mut bishop_colours = [false; 2];
    for (rank, row) in board.split('/').enumerate() {
        let mut file = 0;
        for c in row.chars() {
            if let Some(n) = c.to_digit(10) {
                file += n as usize;
                continue;
            }
            match c.to_ascii_lowercase() {
                'k' => {}
                'n' => {
                    minors += 1;
                    knights += 1;
                }
                'b' => {
                    minors += 1;
                    bishop_colours[(rank + file) % 2] = true;
                }
                _ => return false,
            }
            file += 1;
        }
    }
    minors <= 1 || (knights == 0 && !(bishop_colours[0] && bishop_colours[1]))
}
