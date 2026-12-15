//! UCI protocol.
//!
//! Options (exact names, types and ranges):
//!   option name Hash type spin default 16 min 1 max 65536
//!   option name Threads type spin default 1 min 1 max 256
//!   option name Move Overhead type spin default 10 min 0 max 5000
//!   option name SyzygyPath type string default <empty>
//! No Ponder option: pondering is off. `ponderhit` is ignored.
//!
//! Commands: uci, isready, ucinewgame, setoption, position, go, stop, quit, ponderhit,
//! plus the non-standard d, eval, bench [depth], perft N (also `go perft N`).
//!
//! Threading: this loop owns the `ThreadPool`. `go` starts a search and returns to
//! reading stdin at once; the search thread prints `info` and `bestmove`. Only
//! `setoption` (Hash, Threads, SyzygyPath), `ucinewgame` and `quit` wait for a running
//! search. A search that cannot end on its own (`go infinite`, bare `go`) is stopped
//! before such a wait, so a GUI that skips `stop` cannot hang the engine.
//! While a search runs, stdout carries only `info …`, `bestmove …` and `readyok`.

use std::fmt::Write as _;
use std::io::{self, BufRead, Write};
use std::sync::{Arc, Mutex};

use crate::board::Position;
use crate::clock::Instant;
use crate::limits::Limits;
use crate::search::{IterationInfo, SearchResult};
use crate::threads::{SearchJob, ThreadPool};
use crate::types::*;

const HASH_DEFAULT: usize = 16;
/// The `Hash` option's largest value, MB; `logistician bench HASH THREADS DEPTH` takes the
/// same range.
pub const HASH_MAX: usize = 65536;
const THREADS_DEFAULT: usize = 1;
/// The `Threads` option's largest value, also bench's.
pub const THREADS_MAX: usize = 256;
const OVERHEAD_DEFAULT: u64 = 10;
const OVERHEAD_MAX: u64 = 5000;
/// Evaluation units per pawn, for printing centipawns.
const UCI_PAWN_UNITS: i64 = 250;

/// Write one line to stdout and flush it. Errors (a GUI that closed the pipe) are
/// ignored: the read loop ends on EOF soon after.
fn say(line: &str) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

/// Read stdin line by line until `quit` or EOF.
pub fn run() {
    let mut session = Session::new();
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let read = input.read_until(b'\n', &mut buf);
        // Taken as soon as the line is read: the clock of a `go` starts here.
        let received = Instant::now();
        match read {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let line = String::from_utf8_lossy(&buf);
        if !session.handle(&line, received) {
            break;
        }
    }
    session.quit();
}

/// The UCI loop's state: the pool, the current game and the option values.
struct Session {
    pool: ThreadPool,
    /// Set by `position`; its final position is the root of the next `go`.
    game: Game,
    move_overhead_ms: u64,
    syzygy_path: String,
    /// The running (or last) search was started without any limit: it ends only on
    /// `stop`, so commands that must wait for it stop it first.
    unlimited: bool,
}

impl Session {
    fn new() -> Session {
        Session {
            pool: ThreadPool::new(THREADS_DEFAULT, HASH_DEFAULT),
            game: Game::new(Position::startpos()),
            move_overhead_ms: OVERHEAD_DEFAULT,
            syzygy_path: String::new(),
            unlimited: false,
        }
    }

    /// Handle one input line. Returns false on `quit`.
    fn handle(&mut self, line: &str, received: Instant) -> bool {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else { return true };
        let args = &tokens[1..];
        match cmd {
            "uci" => self.cmd_uci(),
            "isready" => say("readyok"),
            "ucinewgame" => {
                self.finish_search();
                self.pool.new_game();
            }
            "setoption" => self.cmd_setoption(line),
            "position" => self.cmd_position(args),
            "go" => self.cmd_go(args, received),
            "stop" => self.pool.stop(),
            "ponderhit" => {}
            "quit" => return false,
            "d" | "eval" | "perft" | "bench" if self.pool.is_searching() => {
                say(&format!("info string {cmd}: ignored during a search"));
            }
            "d" => {
                for l in self.game.pos.to_string().lines() {
                    say(l);
                }
            }
            "eval" => {
                say(&format!("Evaluation: {} (side to move)", crate::eval::evaluate_fresh(&self.game.pos)))
            }
            "perft" => self.cmd_perft(args),
            "bench" => self.cmd_bench(args),
            _ => say(&format!("info string unknown command {cmd}")),
        }
        true
    }

    /// Before a command that waits for the search: stop it if it would never end by
    /// itself, then wait.
    fn finish_search(&mut self) {
        if self.unlimited {
            self.pool.stop();
        }
        self.pool.wait();
    }

    /// `quit` or EOF: stop, wait, return (exit status 0).
    fn quit(&mut self) {
        self.pool.stop();
        self.pool.wait();
    }

    fn cmd_uci(&self) {
        say(&format!("id name {} {}", crate::ENGINE_NAME, crate::ENGINE_VERSION));
        say(&format!("id author {}", crate::ENGINE_AUTHOR));
        say(&format!("option name Hash type spin default {HASH_DEFAULT} min 1 max {HASH_MAX}"));
        say(&format!("option name Threads type spin default {THREADS_DEFAULT} min 1 max {THREADS_MAX}"));
        say(&format!(
            "option name Move Overhead type spin default {OVERHEAD_DEFAULT} min 0 max {OVERHEAD_MAX}"
        ));
        say("option name SyzygyPath type string default <empty>");
        say("uciok");
    }

    /// `setoption name <name…> value <value…>`; names are case-insensitive, the value is
    /// the rest of the line (paths may contain spaces).
    fn cmd_setoption(&mut self, line: &str) {
        let Some((name, value)) = parse_setoption(line) else {
            say("info string setoption: expected 'setoption name <name> [value <value>]'");
            return;
        };
        match name.to_ascii_lowercase().as_str() {
            "hash" => {
                let Some(mb) = parse_spin(&value, 1, HASH_MAX as i64) else {
                    say(&format!("info string Hash: bad value '{value}'"));
                    return;
                };
                self.finish_search();
                if mb as usize != self.pool.hash_mb() {
                    self.pool.set_hash(mb as usize);
                }
            }
            "threads" => {
                let Some(n) = parse_spin(&value, 1, THREADS_MAX as i64) else {
                    say(&format!("info string Threads: bad value '{value}'"));
                    return;
                };
                self.finish_search();
                if n as usize != self.pool.threads() {
                    self.pool.set_threads(n as usize);
                }
            }
            "move overhead" => match parse_spin(&value, 0, OVERHEAD_MAX as i64) {
                Some(ms) => self.move_overhead_ms = ms as u64,
                None => say(&format!("info string Move Overhead: bad value '{value}'")),
            },
            "syzygypath" => {
                self.finish_search();
                let path = if value == "<empty>" { String::new() } else { value };
                let pieces = crate::syzygy::init(&path);
                if pieces > 0 {
                    say(&format!("info string Syzygy tablebases up to {pieces} pieces"));
                } else if !path.is_empty() {
                    say(&format!("info string no Syzygy tablebases found in {path}"));
                }
                self.syzygy_path = path;
            }
            _ => say(&format!("info string unknown option '{name}'")),
        }
    }

    /// `position startpos|fen <FEN> [moves m1 m2 …]`. A bad FEN keeps the old position.
    fn cmd_position(&mut self, args: &[&str]) {
        match parse_position(args) {
            Ok((game, illegal)) => {
                if let Some(m) = illegal {
                    say(&format!("info string illegal move {m}"));
                }
                self.game = game;
            }
            Err(e) => say(&format!("info string {e}")),
        }
    }

    fn cmd_go(&mut self, args: &[&str], received: Instant) {
        if args.first() == Some(&"perft") {
            if self.pool.is_searching() {
                say("info string perft: ignored during a search");
            } else {
                self.cmd_perft(&args[1..]);
            }
            return;
        }
        let limits = parse_go(args);
        // A GUI should not send `go` during a search; if it does, an unlimited search
        // would never let `start` (which waits for it) return.
        if self.unlimited && self.pool.is_searching() {
            self.pool.stop();
        }
        self.unlimited = !limits.is_limited();
        let job = SearchJob {
            root: self.game.pos,
            game_keys: self.game.keys.clone(),
            limits,
            move_overhead_ms: self.move_overhead_ms,
            game_ply: self.game.ply,
            start: received,
        };
        let last_exact_nodes = Arc::new(Mutex::new(None));
        let reported = Arc::clone(&last_exact_nodes);
        let on_info: crate::threads::InfoFn = Arc::new(move |info: &IterationInfo| {
            *reported.lock().unwrap() = (info.bound == Bound::Exact).then_some(info.nodes);
            say(&format_info(info));
        });
        let on_done: crate::threads::DoneFn = Box::new(move |result: &SearchResult| {
            // After joining the helpers, the pool has the exact count and the line it chose.
            if result.best_move.is_some() && *last_exact_nodes.lock().unwrap() != Some(result.nodes) {
                say(&format_search_info(
                    result.depth,
                    result.seldepth,
                    (result.depth > 0).then_some((result.score, Bound::Exact)),
                    result.nodes,
                    received.elapsed().as_millis() as u64,
                    None,
                    &result.pv,
                ));
            }
            say(&format!("bestmove {}", result.best_move));
        });
        self.pool.start(job, Some(on_info), on_done);
    }

    /// `perft N`: divide lines, a blank line, the total.
    fn cmd_perft(&self, args: &[&str]) {
        let Some(depth) = args.first().and_then(|d| d.parse::<u32>().ok()) else {
            say("info string perft: expected a depth");
            return;
        };
        let mut total = 1;
        if depth > 0 {
            total = 0;
            for (mv, n) in crate::perft::divide(&self.game.pos, depth) {
                say(&format!("{mv}: {n}"));
                total += n;
            }
        }
        say("");
        say(&format!("Nodes searched: {total}"));
    }

    /// `bench [depth]`: the same bench as `logistician bench`, with tablebases unloaded for
    /// its duration.
    fn cmd_bench(&mut self, args: &[&str]) {
        let depth = match args.first() {
            None => crate::bench::BENCH_DEPTH,
            Some(d) => match d.parse::<Depth>() {
                Ok(d) => d,
                Err(_) => {
                    say(&format!("info string bench: bad depth '{d}'"));
                    return;
                }
            },
        };
        let tablebases = crate::syzygy::max_pieces() > 0;
        if tablebases {
            crate::syzygy::init("");
        }
        let r = crate::bench::run(depth, 1, 16, true);
        crate::bench::print_summary(&r);
        if tablebases {
            crate::syzygy::init(&self.syzygy_path);
        }
    }
}

/// The game as set by `position`: the search root and what leads to it.
pub(crate) struct Game {
    pub(crate) pos: Position,
    /// Keys of every position of the game before `pos`, oldest first.
    pub(crate) keys: Vec<u64>,
    /// Plies since the game's start position: `2·(fullmove − 1) + (Black to move)` of
    /// the FEN plus the moves played.
    pub(crate) ply: u32,
}

impl Game {
    fn new(pos: Position) -> Game {
        let black = (pos.side_to_move() == Color::Black) as u32;
        Game { pos, keys: Vec::new(), ply: 2 * pos.fullmove_number().saturating_sub(1) + black }
    }
}

/// Parse the tokens after `position`. Err (bad syntax or FEN) = nothing usable. Moves are
/// applied up to the first illegal or unparsable one, which is returned with the game.
pub(crate) fn parse_position(args: &[&str]) -> Result<(Game, Option<String>), String> {
    let moves_at = args.iter().position(|&t| t == "moves").unwrap_or(args.len());
    let pos = match args.first() {
        Some(&"startpos") if moves_at == 1 => Position::startpos(),
        Some(&"fen") => {
            Position::from_fen(&args[1..moves_at].join(" ")).map_err(|e| format!("invalid fen: {e}"))?
        }
        _ => return Err("position: expected 'startpos' or 'fen <FEN>', then optionally 'moves …'".into()),
    };
    let mut game = Game::new(pos);
    for &text in args.get(moves_at + 1..).unwrap_or(&[]) {
        let Some(mv) = crate::movegen::parse_uci(&game.pos, text) else {
            return Ok((game, Some(text.to_string())));
        };
        game.keys.push(game.pos.key());
        game.pos = game.pos.make_move(mv);
        game.ply += 1;
    }
    Ok((game, None))
}

/// Split `setoption name <name…> [value <value…>]` into (name, value). The name is its
/// words joined by single spaces; the value is the rest of the line after `value`,
/// trimmed. None without a name.
fn parse_setoption(line: &str) -> Option<(String, String)> {
    // Byte offset of each token, so the value keeps its inner spacing.
    let tokens: Vec<(usize, &str)> =
        line.split_whitespace().map(|t| (t.as_ptr() as usize - line.as_ptr() as usize, t)).collect();
    if tokens.first().map(|t| t.1) != Some("setoption") || tokens.get(1).map(|t| t.1) != Some("name") {
        return None;
    }
    let value_at = tokens.iter().skip(2).position(|t| t.1 == "value").map(|i| i + 2);
    let name_end = value_at.unwrap_or(tokens.len());
    let name = tokens[2..name_end].iter().map(|t| t.1).collect::<Vec<_>>().join(" ");
    if name.is_empty() {
        return None;
    }
    let value = match value_at {
        Some(i) => {
            let (off, word) = tokens[i];
            line[off + word.len()..].trim().to_string()
        }
        None => String::new(),
    };
    Some((name, value))
}

/// A spin value, clamped into [min, max]; None if it is not an integer.
fn parse_spin(value: &str, min: i64, max: i64) -> Option<i64> {
    let v: i128 = value.parse().ok()?;
    Some(v.clamp(min as i128, max as i128) as i64)
}

/// An integer token, clamped into [0, max]; None if it is not an integer.
fn parse_clamped(token: &str, max: u64) -> Option<u64> {
    let v: i128 = token.parse().ok()?;
    Some(v.clamp(0, max as i128) as u64)
}

/// Parse the tokens after `go` (e.g. ["wtime", "1000", "btime", "900", "movestogo", "40"]).
/// Unknown tokens are ignored; negative times become 0; a `go` with no limit is infinite.
pub fn parse_go(tokens: &[&str]) -> Limits {
    let mut l = Limits::default();
    let mut i = 0;
    while i < tokens.len() {
        let key = tokens[i];
        i += 1;
        if key == "infinite" {
            l.infinite = true;
            continue;
        }
        let max = match key {
            "wtime" | "btime" | "winc" | "binc" | "movetime" | "nodes" => u64::MAX,
            "movestogo" => u32::MAX as u64,
            "depth" => MAX_PLY as u64 - 1,
            _ => continue,
        };
        // A keyword without a number is ignored, and the next token is read as a keyword.
        let Some(v) = tokens.get(i).and_then(|t| parse_clamped(t, max)) else { continue };
        i += 1;
        match key {
            "wtime" => l.wtime = Some(v),
            "btime" => l.btime = Some(v),
            "winc" => l.winc = Some(v),
            "binc" => l.binc = Some(v),
            "movetime" => l.movetime = Some(v),
            "nodes" => l.nodes = Some(v),
            "movestogo" => l.movestogo = Some(v as u32),
            "depth" => l.depth = Some(v as i32),
            _ => unreachable!(),
        }
    }
    if !l.is_limited() {
        l.infinite = true;
    }
    l
}

/// "cp 31", "mate 3", "mate -2" (mate in moves, not plies; negative = we are mated).
pub fn format_score(v: Value) -> String {
    if is_mate_score(v) {
        let plies = VALUE_MATE - v.abs();
        let moves = (plies + 1) / 2;
        // Being mated at the root (0 plies) prints "mate 0", not "mate -0".
        format!("mate {}", if v > 0 { moves } else { -moves })
    } else {
        format!("cp {}", i64::from(v) * 100 / UCI_PAWN_UNITS)
    }
}

/// One `info` line: depth, seldepth, score (+ lowerbound/upperbound), nodes, nps,
/// hashfull, tbhits, time, pv.
pub fn format_info(info: &IterationInfo) -> String {
    format_search_info(
        info.depth,
        info.seldepth,
        Some((info.score, info.bound)),
        info.nodes,
        info.time_ms,
        Some((info.hashfull, info.tbhits)),
        &info.pv,
    )
}

/// The final result has no table counters. A stop before depth one can also leave
/// only a legal fallback move, without a completed score for adjudication.
fn format_search_info(
    depth: Depth,
    seldepth: Depth,
    score: Option<(Value, Bound)>,
    nodes: u64,
    time_ms: u64,
    table_stats: Option<(u32, u64)>,
    pv: &[Move],
) -> String {
    let mut s = format!("info depth {depth} seldepth {seldepth} multipv 1");
    if let Some((value, bound)) = score {
        let suffix = match bound {
            Bound::Lower => " lowerbound",
            Bound::Upper => " upperbound",
            Bound::Exact | Bound::None => "",
        };
        write!(s, " score {}{suffix}", format_score(value)).unwrap();
    }
    let nps = u128::from(nodes) * 1000 / u128::from(time_ms.max(1));
    write!(s, " nodes {nodes} nps {nps}").unwrap();
    if let Some((hashfull, tbhits)) = table_stats {
        write!(s, " hashfull {hashfull} tbhits {tbhits}").unwrap();
    }
    write!(s, " time {time_ms}").unwrap();
    if !pv.is_empty() {
        s.push_str(" pv");
        for mv in pv {
            s.push(' ');
            s.push_str(&mv.to_uci());
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setoption_name_and_value() {
        let p = |l: &str| parse_setoption(l);
        assert_eq!(p("setoption name Hash value 32"), Some(("Hash".into(), "32".into())));
        assert_eq!(
            p("setoption name  Move   Overhead value 30\n"),
            Some(("Move Overhead".into(), "30".into()))
        );
        assert_eq!(
            p("setoption name SyzygyPath value /tb/a b:/tb/c\r\n"),
            Some(("SyzygyPath".into(), "/tb/a b:/tb/c".into()))
        );
        assert_eq!(p("setoption name SyzygyPath value"), Some(("SyzygyPath".into(), "".into())));
        assert_eq!(p("setoption name Clear Hash"), Some(("Clear Hash".into(), "".into())));
        assert_eq!(p("setoption name value 3"), None);
        assert_eq!(p("setoption Hash 3"), None);
    }

    #[test]
    fn spin_values_clamp() {
        assert_eq!(parse_spin("0", 1, 65536), Some(1));
        assert_eq!(parse_spin("100000", 1, 65536), Some(65536));
        assert_eq!(parse_spin("-5", 0, 5000), Some(0));
        assert_eq!(parse_spin("abc", 0, 5000), None);
    }

    #[test]
    fn go_edge_cases() {
        // Missing or bad numbers are skipped; the next token is still read.
        assert_eq!(parse_go(&["wtime", "btime", "100"]), Limits { btime: Some(100), ..Limits::default() });
        assert_eq!(parse_go(&["depth"]), Limits { infinite: true, ..Limits::default() });
        // Increments or movestogo alone set no limit: infinite.
        assert_eq!(
            parse_go(&["winc", "10", "movestogo", "5"]),
            Limits { winc: Some(10), movestogo: Some(5), infinite: true, ..Limits::default() }
        );
        assert_eq!(parse_go(&["nodes", "99999999999999999999999"]).nodes, Some(u64::MAX));
        assert_eq!(parse_go(&["depth", "-3"]).depth, Some(0));
        assert_eq!(parse_go(&["depth", "100000"]).depth, Some(MAX_PLY as i32 - 1));
        assert_eq!(
            parse_go(&["infinite", "depth", "5"]),
            Limits { depth: Some(5), infinite: true, ..Limits::default() }
        );
    }

    #[test]
    fn score_edges() {
        assert_eq!(format_score(mated_in(0)), "mate 0");
        assert_eq!(format_score(mate_in(200)), "mate 100");
        assert_eq!(format_score(VALUE_MATE_IN_MAX_PLY - 1), "cp 12719");
    }

    #[test]
    fn position_tracks_keys_and_ply() {
        crate::init();
        let start = Position::startpos();
        let (g, bad) = parse_position(&["startpos"]).unwrap();
        assert_eq!((g.pos, g.keys.len(), g.ply, bad), (start, 0, 0, None));

        // Knights out and back: the final position repeats the first.
        let (g, bad) = parse_position(&["startpos", "moves", "g1f3", "g8f6", "f3g1", "f6g8"]).unwrap();
        assert_eq!(bad, None);
        assert_eq!(g.ply, 4);
        assert_eq!(g.keys.len(), 4);
        assert_eq!(g.keys[0], start.key());
        assert_eq!(g.pos.key(), start.key());
        assert_ne!(g.keys[1], start.key());

        // FEN with Black to move at move 10, castling and a capture in the moves.
        let fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 10";
        let mut args = vec!["fen"];
        args.extend(fen.split(' '));
        args.extend(["moves", "e8g8", "f3e5", "c6e5"]);
        let (g, bad) = parse_position(&args).unwrap();
        assert_eq!(bad, None);
        assert_eq!(g.ply, 2 * 9 + 1 + 3);
        assert_eq!(g.keys.len(), 3);
        assert_eq!(g.pos.to_fen(), "r1bq1rk1/pppp1ppp/5n2/2b1n3/2B1P3/8/PPPP1PPP/RNBQ1RK1 w - - 0 12");

        // An illegal move stops the list there; the moves before it count.
        let (g, bad) = parse_position(&["startpos", "moves", "e2e4", "e2e4", "d7d5"]).unwrap();
        assert_eq!(bad.as_deref(), Some("e2e4"));
        assert_eq!((g.ply, g.keys.len()), (1, 1));

        // Four-field FEN (no clocks): move 1.
        let (g, _) = parse_position(&["fen", "8/8/8/4k3/8/8/3KP3/8", "b", "-", "-"]).unwrap();
        assert_eq!(g.ply, 1);

        assert!(parse_position(&["fen", "not", "a", "fen"]).is_err());
        assert!(parse_position(&["startpos", "e2e4"]).is_err());
        assert!(parse_position(&[]).is_err());
    }

    #[test]
    fn info_without_pv_has_no_pv_token() {
        let s = format_info(&IterationInfo { depth: 1, ..IterationInfo::default() });
        assert!(!s.contains(" pv"), "{s}");
        assert!(s.contains("nps 0 "), "{s}");
    }
}
