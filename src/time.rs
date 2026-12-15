//! Time manager, modelled on Stockfish's (its `TimeManagement::init` and the stop rule of
//! its iterative deepening).
//!
//! Two limits per move:
//! - soft (Stockfish's "optimum"): after each completed iteration the main worker asks
//!   `stop_after_iteration`, which scales it by the iteration's signals (below);
//! - hard (Stockfish's "maximum"): the main worker polls `stop_now` every 1024 nodes; it
//!   says stop once the hard limit is reached. The hard limit never lets the clock run out.
//!
//! `movetime` gives soft = hard = movetime − overhead (at least 1 ms). depth, nodes and
//! infinite alone give no time limits.
//!
//! Allocation on a clock (all times in ms; `ply` = plies since the game's start position):
//!
//! ```text
//! mtg       = movestogo sent ? min(movestogo, 50) : 50; sudden death under 1 s: time / 20
//! timeLeft  = max(1, time + inc·(mtg − 1) − overhead·(2 + mtg))
//! sudden death (with or without increment):
//!   adjust  = 0.3272·log10(timeLeft) − 0.4141, fixed on the game's first timed move
//!   optC    = min(0.0029869 + 0.00033554·log10(time/1000), 0.004905)
//!   maxC    = max(3.3744 + 3.0608·log10(time/1000), 3.1441)
//!   optScale = min(0.012112 + (ply + 3.22713)^0.46866 · optC, 0.19404·time/timeLeft) · adjust
//!   maxScale = min(6.873, maxC + ply/12.352)
//! movestogo (repeating controls such as 40 moves in 15 minutes):
//!   optScale = min((0.88 + ply/116.4)/mtg, 0.88·time/timeLeft);  maxScale = 1.3 + 0.11·mtg
//! behind on the clock (not on the last move of a period):
//!   optScale ·= 1 + 0.9·min(0, (time − oppTime)/(1 + time + oppTime))
//! soft = max(1, optScale·timeLeft)
//! hard = max(soft, min(0.8097·time − overhead, maxScale·soft)), then capped by `flag_cap`
//! ```
//!
//! Stop rule after each completed iteration on a clock: stop when elapsed exceeds
//! min(soft · scale, hard), scale = fallingEval · reduction · instability · effort:
//! - fallingEval = (11.48 + 2.30·(prevAverage − score) + 1.1·(score four iterations ago −
//!   score)) / 100 in Stockfish's eval units (ours / 0.92), clamped to [0.576, 1.728]:
//!   `prevAverage` is the previous move's best-move average score (none on a game's first
//!   move: the maximum). A level score gives the low end: settled moves are short.
//! - reduction = (1.468 + previous move's timeReduction) / (2.284 · timeReduction), with
//!   timeReduction = clamp(interpolate(depth − depth the best move last changed, 4.96 → 0.639,
//!   18.79 → 1.712), 0.629, 1.544): a best move held for many plies takes less.
//! - instability = 1.077 + 2.229 · changes, where `changes` sums each iteration's best-move
//!   changes and is halved every iteration.
//! - effort = clamp(interpolate(share of the search's nodes spent on the best move ·
//!   100000, 75800 → 0.969, 104510 → 0.714), 0.693, 0.838).
//! Past half of soft · scale the next iteration does not deepen (`increase_depth`; the
//! search then re-searches at an adjusted depth, as Stockfish's "search again"). With one
//! legal move the search stops after the first iteration.
//!
//! The previous move's score, average and timeReduction and the game's time adjustment are
//! `GameTime`, kept by the thread pool and reset by ucinewgame.

use std::sync::{Arc, Mutex};

use crate::clock::Instant;
use crate::limits::Limits;
use crate::types::*;

/// Longest planning horizon (Stockfish's): also the sudden-death horizon.
const MAX_MTG: u64 = 50;
/// Most of the usable clock (remaining − overhead) one move may take, in percent, while
/// more moves follow before the clock is topped up (or in sudden death). A safety cap on
/// top of Stockfish's maximum (which allows 0.81 of the clock); it binds only on very
/// short clocks with a large overhead.
const HARD_CAP_PCT: u64 = 75;
/// The same on the last move of a period (`movestogo 1`).
const LAST_MOVE_HARD_CAP_PCT: u64 = 90;
/// One Stockfish eval unit in ours.
const SF_UNIT: f64 = 0.92;
/// `previous_time_reduction` at the start of a game (Stockfish's).
const NEW_GAME_TIME_REDUCTION: f64 = 0.85;

/// Facts the main worker reports after each completed iteration.
#[derive(Clone, Debug, Default)]
pub struct IterationStats {
    pub depth: Depth,
    pub score: Value,
    pub best_move: Move,
    /// How many times the best root move changed during this iteration.
    pub best_move_changes: u32,
    /// Fraction of this iteration's nodes spent below the best move (0.0 if unknown).
    pub best_move_node_fraction: f64,
    /// Fraction of the whole search's nodes so far spent below the best move (0.0 if
    /// unknown): Stockfish's "nodes effort".
    pub best_move_effort: f64,
    /// Aspiration fail-lows at the root during this iteration.
    pub root_fail_lows: u32,
    /// Legal moves at the root (0 if unknown).
    pub root_moves: u32,
}

/// What the time manager carries from one move of a game to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GameTime {
    /// Stockfish's `originalTimeAdjust`, fixed on the first timed move of the game.
    pub original_time_adjust: Option<f64>,
    /// The previous search's best score and that move's average score.
    pub previous_score: Option<Value>,
    pub previous_average: Option<Value>,
    /// The previous search's last timeReduction (1 if it had no clock).
    pub previous_time_reduction: f64,
}

impl GameTime {
    pub const NEW: GameTime = GameTime {
        original_time_adjust: None,
        previous_score: None,
        previous_average: None,
        previous_time_reduction: NEW_GAME_TIME_REDUCTION,
    };
}

impl Default for GameTime {
    fn default() -> GameTime {
        GameTime::NEW
    }
}

/// What `stop_after_iteration` remembers between the iterations of one search.
#[derive(Clone, Copy, Debug, PartialEq)]
struct History {
    /// Best move of the last completed iteration, and the depth at which it became best.
    best: Move,
    best_depth: Depth,
    /// Best-move changes, summed over iterations and halved every iteration.
    changes: f64,
    /// Scores of the last four completed iterations (a ring; `next` is the oldest).
    scores: [Value; 4],
    next: usize,
    /// This search's latest timeReduction (1 until an iteration on a clock sets it).
    time_reduction: f64,
    /// False once half of the scaled soft limit is used: do not deepen.
    increase_depth: bool,
    /// The scale after the last completed iteration (0 before the first).
    scale: f64,
}

impl History {
    fn new(previous_score: Option<Value>) -> History {
        History {
            best: Move::NONE,
            best_depth: 0,
            changes: 0.0,
            scores: [previous_score.unwrap_or(0); 4],
            next: 0,
            time_reduction: 1.0,
            increase_depth: true,
            scale: 0.0,
        }
    }
}

#[derive(Debug)]
pub struct TimeManager {
    start: Instant,
    soft_ms: Option<u64>,
    hard_ms: Option<u64>,
    /// Limits from a clock (not movetime): only then is soft scaled and one legal move
    /// answered at once. A movetime search uses its whole time.
    clock: bool,
    /// The game's carried state as this search began.
    prev: GameTime,
    /// Where this search's results go for the next move (None: nowhere).
    game: Option<Arc<Mutex<GameTime>>>,
    /// Only the main worker writes it, so the lock is never contended.
    history: Mutex<History>,
}

impl Clone for TimeManager {
    fn clone(&self) -> TimeManager {
        TimeManager {
            start: self.start,
            soft_ms: self.soft_ms,
            hard_ms: self.hard_ms,
            clock: self.clock,
            prev: self.prev,
            game: self.game.clone(),
            history: Mutex::new(self.history()),
        }
    }
}

/// Linear interpolation through (x0, y0) and (x1, y1), as Stockfish's `interpolate`.
fn interpolate(x: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

/// A score difference in Stockfish's eval units, finite even for mate scores.
fn sf_units(diff: i64) -> f64 {
    diff as f64 / SF_UNIT
}

impl TimeManager {
    /// A search outside any game (tests, tools): a fresh `GameTime`, results not kept.
    pub fn new(
        limits: &Limits,
        stm: Color,
        game_ply: u32,
        move_overhead_ms: u64,
        start: Instant,
    ) -> TimeManager {
        let mut game = GameTime::NEW;
        TimeManager::build(limits, stm, game_ply, move_overhead_ms, start, &mut game, None)
    }

    /// A search in a game: reads the previous move's state from `game` (and fixes the
    /// game's time adjustment on its first timed move); `end_search` writes this one's.
    ///
    /// `game_ply`: plies played since the game's start position (0 at move 1 with White to
    /// move). `start` is when `go` was received. `infinite` gives no limits whatever else
    /// is sent. `movetime` wins over a clock, but when the side to move's clock is also
    /// given the movetime is capped so that it cannot flag. A clock is only the side to
    /// move's: with `go wtime …` alone and Black to move there is no time limit.
    pub fn in_game(
        limits: &Limits,
        stm: Color,
        game_ply: u32,
        move_overhead_ms: u64,
        start: Instant,
        game: &Arc<Mutex<GameTime>>,
    ) -> TimeManager {
        let mut state = *game.lock().unwrap_or_else(|e| e.into_inner());
        let tm = TimeManager::build(limits, stm, game_ply, move_overhead_ms, start, &mut state, Some(game));
        game.lock().unwrap_or_else(|e| e.into_inner()).original_time_adjust = state.original_time_adjust;
        tm
    }

    fn build(
        limits: &Limits,
        stm: Color,
        game_ply: u32,
        move_overhead_ms: u64,
        start: Instant,
        game: &mut GameTime,
        sink: Option<&Arc<Mutex<GameTime>>>,
    ) -> TimeManager {
        let prev = *game;
        let unlimited = |game: Option<&Arc<Mutex<GameTime>>>| TimeManager {
            start,
            soft_ms: None,
            hard_ms: None,
            clock: false,
            prev,
            game: game.cloned(),
            history: Mutex::new(History::new(prev.previous_score)),
        };
        if limits.infinite {
            return unlimited(sink);
        }
        let mtg = horizon(limits.movestogo);
        let clock = limits.time(stm);
        let (soft, hard) = match (limits.movetime, clock) {
            (Some(movetime), _) => {
                let mut limit = movetime.saturating_sub(move_overhead_ms).max(1);
                if let Some(time) = clock {
                    limit = limit.min(flag_cap(time, move_overhead_ms, mtg));
                }
                (limit, limit)
            }
            (None, Some(time)) => clock_limits(
                time,
                limits.inc(stm),
                limits.movestogo.filter(|&n| n > 0),
                limits.time(stm.flip()),
                game_ply,
                move_overhead_ms,
                &mut game.original_time_adjust,
            ),
            (None, None) => return unlimited(sink),
        };
        debug_assert!(1 <= soft && soft <= hard);
        TimeManager {
            start,
            soft_ms: Some(soft),
            hard_ms: Some(hard),
            clock: limits.movetime.is_none(),
            prev,
            game: sink.cloned(),
            history: Mutex::new(History::new(prev.previous_score)),
        }
    }

    /// No time limits (depth, nodes, infinite, bench).
    pub fn unlimited(start: Instant) -> TimeManager {
        TimeManager {
            start,
            soft_ms: None,
            hard_ms: None,
            clock: false,
            prev: GameTime::NEW,
            game: None,
            history: Mutex::new(History::new(None)),
        }
    }

    pub fn start(&self) -> Instant {
        self.start
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    pub fn soft_limit_ms(&self) -> Option<u64> {
        self.soft_ms
    }

    pub fn hard_limit_ms(&self) -> Option<u64> {
        self.hard_ms
    }

    /// Main worker, after each completed iteration (with or without limits): true = do not
    /// start another. Updates the signals of the stop rule (module doc) in every search, so
    /// that `scale` is known also without a clock.
    pub fn stop_after_iteration(&self, stats: &IterationStats) -> bool {
        let (scale, time_reduction) = {
            let mut h = self.history.lock().unwrap_or_else(|e| e.into_inner());
            if stats.best_move != h.best {
                h.best = stats.best_move;
                h.best_depth = stats.depth;
            }
            let score = i64::from(stats.score);
            let falling = match self.prev.previous_average {
                None => 1.728,
                Some(avg) => {
                    let older = i64::from(h.scores[h.next]);
                    ((11.48 + 2.30 * sf_units(i64::from(avg) - score) + 1.1 * sf_units(older - score))
                        / 100.0)
                        .clamp(0.576, 1.728)
                }
            };
            let time_reduction =
                interpolate(f64::from(stats.depth - h.best_depth), 4.96, 18.79, 0.639, 1.712)
                    .clamp(0.629, 1.544);
            let reduction = (1.468 + self.prev.previous_time_reduction) / (2.284 * time_reduction);
            h.changes = h.changes / 2.0 + f64::from(stats.best_move_changes);
            let instability = 1.077 + 2.229 * h.changes;
            let effort =
                if stats.best_move_effort.is_finite() { stats.best_move_effort.max(0.0) } else { 0.0 };
            let effort =
                interpolate(effort * 100_000.0, 75_800.0, 104_510.0, 0.969, 0.714).clamp(0.693, 0.838);
            let scale = falling * reduction * instability * effort;
            h.scale = scale;
            let next = h.next;
            h.scores[next] = stats.score;
            h.next = (next + 1) & 3;
            (scale, time_reduction)
        };
        let Some(soft) = self.soft_ms else { return false };
        if !self.clock {
            return self.elapsed_ms() >= soft;
        }
        self.history.lock().unwrap_or_else(|e| e.into_inner()).time_reduction = time_reduction;
        if stats.root_moves == 1 {
            return true;
        }
        let hard = self.hard_ms.unwrap_or(u64::MAX) as f64;
        let total = soft as f64 * scale;
        let elapsed = self.elapsed_ms() as f64;
        if elapsed > total.min(hard) {
            return true;
        }
        self.history.lock().unwrap_or_else(|e| e.into_inner()).increase_depth = elapsed <= total * 0.5;
        false
    }

    /// False once the last completed iteration used half of the scaled soft limit: the
    /// next iteration re-searches instead of deepening.
    pub fn increase_depth(&self) -> bool {
        self.history().increase_depth
    }

    /// The stop rule's scale after the last completed iteration (0 before the first).
    pub fn scale(&self) -> f64 {
        self.history().scale
    }

    /// Main worker, once the search is over: the best move's score and average score, for
    /// the next move of the game.
    pub fn end_search(&self, score: Value, average: Option<Value>) {
        if let Some(game) = &self.game {
            let time_reduction = self.history().time_reduction;
            let mut g = game.lock().unwrap_or_else(|e| e.into_inner());
            g.previous_score = Some(score);
            g.previous_average = Some(average.unwrap_or(score));
            g.previous_time_reduction = time_reduction;
        }
    }

    fn history(&self) -> History {
        *self.history.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Main worker, every 1024 nodes: true = stop the search now.
    #[inline]
    pub fn stop_now(&self) -> bool {
        match self.hard_ms {
            Some(hard) => self.elapsed_ms() >= hard,
            None => false,
        }
    }
}

/// Moves to plan over, for the flag cap: `movestogo` if sent (and not 0), else MAX_MTG.
fn horizon(movestogo: Option<u32>) -> u64 {
    match movestogo {
        Some(n) if n > 0 => u64::from(n).min(MAX_MTG),
        _ => MAX_MTG,
    }
}

/// `x · p / 100` for `p ≤ 100`, without overflow.
fn percent(x: u64, p: u64) -> u64 {
    debug_assert!(p <= 100);
    (u128::from(x) * u128::from(p) / 100) as u64
}

/// The most one move may take on a clock of `time` ms so that it plus the overhead stays
/// below `time` (at least 1 ms, so the invariant needs time ≥ overhead + 2).
fn flag_cap(time: u64, overhead: u64, mtg: u64) -> u64 {
    let usable = time.saturating_sub(overhead).max(1);
    let p = if mtg == 1 { LAST_MOVE_HARD_CAP_PCT } else { HARD_CAP_PCT };
    percent(usable, p).max(1)
}

/// (soft, hard) in ms for the side to move's clock (module doc): `time` left, `inc` per
/// move, `movestogo` if a period is being played, the opponent's clock if known.
fn clock_limits(
    time: u64,
    inc: u64,
    movestogo: Option<u32>,
    opponent: Option<u64>,
    ply: u32,
    overhead: u64,
    original_time_adjust: &mut Option<f64>,
) -> (u64, u64) {
    let t = time as f64;
    let ply = f64::from(ply);
    let mut mtg = movestogo.map_or(MAX_MTG, |n| u64::from(n).min(MAX_MTG)) as f64;
    if time < 1000 && movestogo.is_none() {
        mtg = (t * 0.05).floor().max(1.0);
    }
    let time_left = (t + inc as f64 * (mtg - 1.0) - overhead as f64 * (2.0 + mtg)).max(1.0);
    let (mut opt_scale, max_scale) = match movestogo {
        None => {
            // Kept once positive, as Stockfish's (which recomputes while it is negative).
            let adjust = match *original_time_adjust {
                Some(a) if a >= 0.0 => a,
                _ => {
                    let a = 0.3272 * time_left.log10() - 0.4141;
                    *original_time_adjust = Some(a);
                    a
                }
            };
            let log_time = (t.max(1.0) / 1000.0).log10();
            let opt_c = (0.0029869 + 0.00033554 * log_time).min(0.004905);
            let max_c = (3.3744 + 3.0608 * log_time).max(3.1441);
            let opt =
                (0.012112 + (ply + 3.22713).powf(0.46866) * opt_c).min(0.19404 * t / time_left) * adjust;
            (opt, (max_c + ply / 12.352).min(6.873))
        }
        Some(_) => (((0.88 + ply / 116.4) / mtg).min(0.88 * t / time_left), 1.3 + 0.11 * mtg),
    };
    if movestogo != Some(1) {
        if let Some(opp) = opponent {
            let advantage = (t - opp as f64) / (1.0 + t + opp as f64);
            opt_scale *= 1.0 + 0.9 * advantage.min(0.0);
        }
    }
    let to_ms = |x: f64| if x.is_finite() { x.clamp(1.0, u64::MAX as f64) as u64 } else { 1 };
    let optimum = (opt_scale * time_left).max(1.0);
    let maximum = optimum.max((0.8097 * t - overhead as f64).min(max_scale * optimum));
    let hard = to_ms(maximum).min(flag_cap(time, overhead, horizon(movestogo))).max(1);
    let soft = to_ms(optimum).min(hard);
    (soft, hard)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn clock(rem: u64) -> Limits {
        Limits { wtime: Some(rem), btime: Some(rem), winc: Some(100), binc: Some(100), ..Limits::default() }
    }

    /// A clock search started `elapsed_ms` ago at game ply 20, after a previous move whose
    /// best move averaged `previous` (None: the game's first move).
    fn searching(rem: u64, elapsed_ms: u64, previous: Option<Value>) -> TimeManager {
        let start = Instant::now() - Duration::from_millis(elapsed_ms);
        let game = Arc::new(Mutex::new(GameTime {
            previous_score: previous,
            previous_average: previous,
            previous_time_reduction: 1.0,
            ..GameTime::NEW
        }));
        TimeManager::in_game(&clock(rem), Color::White, 20, 10, start, &game)
    }

    const SETTLED: Move = Move::new(Square::G1, Square::F3, Move::QUIET);
    const OTHER: Move = Move::new(Square::D2, Square::D4, Move::DOUBLE_PUSH);

    fn iteration(depth: Depth, mv: Move, score: Value, changes: u32, effort: f64) -> IterationStats {
        IterationStats {
            depth,
            score,
            best_move: mv,
            best_move_changes: changes,
            best_move_effort: effort,
            root_moves: 20,
            ..IterationStats::default()
        }
    }

    /// Iterations 1..=depth, the best move SETTLED from depth 1, the given score throughout.
    fn settle(tm: &TimeManager, depth: Depth, score: Value) {
        for d in 1..depth {
            tm.stop_after_iteration(&iteration(d, SETTLED, score, 0, 0.95));
        }
    }

    #[test]
    fn allocation_at_ten_seconds_plus_a_tenth() {
        // 10+0.1 at ply 20: Stockfish's optimum is about 360 ms and its maximum 6.87x that.
        let tm = TimeManager::new(&clock(10_000), Color::White, 20, 10, Instant::now());
        let (soft, hard) = (tm.soft_limit_ms().unwrap(), tm.hard_limit_ms().unwrap());
        assert!((330..=400).contains(&soft), "soft {soft}");
        assert!((2_200..=2_600).contains(&hard), "hard {hard}");
        // Behind on the clock: less.
        let l = Limits { btime: Some(14_000), ..clock(10_000) };
        assert!(TimeManager::new(&l, Color::White, 20, 10, Instant::now()).soft_limit_ms().unwrap() < soft);
        // 40 moves in 15 minutes, 40 to go: about 0.88/40 of the clock.
        let l = Limits { movestogo: Some(40), winc: None, binc: None, ..clock(900_000) };
        let soft40 = TimeManager::new(&l, Color::White, 20, 10, Instant::now()).soft_limit_ms().unwrap();
        assert!((22_000..=25_000).contains(&soft40), "soft {soft40}");
    }

    #[test]
    fn the_game_fixes_its_time_adjustment_once() {
        let game = Arc::new(Mutex::new(GameTime::NEW));
        let now = Instant::now();
        let first = TimeManager::in_game(&clock(10_000), Color::White, 20, 10, now, &game);
        let adjust = game.lock().unwrap().original_time_adjust.unwrap();
        assert!((0.9..1.0).contains(&adjust), "{adjust}");
        // Later moves keep the first move's adjustment, whatever their clock.
        let later = TimeManager::in_game(&clock(2_000), Color::White, 22, 10, now, &game);
        assert_eq!(game.lock().unwrap().original_time_adjust, Some(adjust));
        assert!(later.soft_limit_ms() < first.soft_limit_ms());
        // end_search hands the score, average and timeReduction to the next move.
        later.stop_after_iteration(&iteration(1, SETTLED, 30, 0, 0.9));
        later.end_search(30, Some(25));
        let g = *game.lock().unwrap();
        assert_eq!((g.previous_score, g.previous_average), (Some(30), Some(25)));
        assert!((0.629..=1.544).contains(&g.previous_time_reduction));
        // A search outside a game keeps nothing.
        let free = TimeManager::new(&clock(10_000), Color::White, 20, 10, now);
        free.end_search(99, Some(99));
    }

    #[test]
    fn settled_moves_stop_early_and_unsettled_ones_late() {
        let soft = searching(10_000, 0, Some(20)).soft_limit_ms().unwrap();
        // A move settled since depth 1, level score, nearly all the nodes: stops well
        // before soft (scale about 0.576 · 0.8 · 1.077 · 0.69).
        let tm = searching(10_000, soft / 2, Some(20));
        settle(&tm, 20, 20);
        assert!(tm.stop_after_iteration(&iteration(20, SETTLED, 20, 0, 0.99)));
        assert!(tm.scale() < 0.5, "scale {}", tm.scale());
        // The best move just changed twice, with rivals taking the nodes: carries on past
        // twice soft.
        let tm = searching(10_000, 2 * soft, Some(20));
        settle(&tm, 20, 20);
        assert!(!tm.stop_after_iteration(&iteration(20, OTHER, 20, 2, 0.5)));
        assert!(tm.scale() > 4.0, "scale {}", tm.scale());
        // But never past the hard limit.
        let hard = tm.hard_limit_ms().unwrap();
        let tm = searching(10_000, hard + 5, Some(20));
        settle(&tm, 20, 20);
        assert!(tm.stop_after_iteration(&iteration(20, OTHER, 20, 2, 0.5)));
    }

    #[test]
    fn falling_scores_and_the_first_move_take_longer() {
        let soft = searching(10_000, 0, Some(20)).soft_limit_ms().unwrap();
        let at = soft * 7 / 10;
        let level = searching(10_000, at, Some(20));
        settle(&level, 12, 20);
        let falling = searching(10_000, at, Some(20));
        settle(&falling, 12, 20);
        let first = searching(10_000, at, None);
        settle(&first, 12, 20);
        level.stop_after_iteration(&iteration(12, SETTLED, 20, 0, 0.9));
        falling.stop_after_iteration(&iteration(12, SETTLED, -80, 0, 0.9));
        first.stop_after_iteration(&iteration(12, SETTLED, 20, 0, 0.9));
        assert!(falling.scale() > 2.5 * level.scale(), "{} vs {}", falling.scale(), level.scale());
        assert!((first.scale() - falling.scale()).abs() < 1e-9);
    }

    #[test]
    fn past_half_the_scaled_soft_limit_the_search_does_not_deepen() {
        let soft = searching(10_000, 0, Some(20)).soft_limit_ms().unwrap();
        let tm = searching(10_000, 0, Some(20));
        assert!(tm.increase_depth());
        settle(&tm, 3, 20);
        assert!(tm.increase_depth());
        let late = searching(10_000, 4 * soft, Some(20));
        settle(&late, 6, 20);
        assert!(!late.stop_after_iteration(&iteration(6, OTHER, 20, 3, 0.4)));
        assert!(!late.increase_depth(), "scale {}", late.scale());
    }

    #[test]
    fn one_legal_move_stops_after_the_first_iteration() {
        let only = IterationStats { root_moves: 1, ..IterationStats::default() };
        assert!(searching(20_000, 0, None).stop_after_iteration(&only));
        // Not with movetime (its whole time is used) or without limits.
        let l = Limits { movetime: Some(1_000), ..Limits::default() };
        assert!(!TimeManager::new(&l, Color::White, 0, 0, Instant::now()).stop_after_iteration(&only));
        assert!(!TimeManager::unlimited(Instant::now()).stop_after_iteration(&only));
        // movetime still stops at its limit.
        let past = Instant::now() - Duration::from_millis(1_000);
        assert!(TimeManager::new(&l, Color::White, 0, 0, past).stop_after_iteration(&only));
        // Without limits the scale is still computed.
        let tm = TimeManager::unlimited(Instant::now());
        tm.stop_after_iteration(&iteration(1, SETTLED, 0, 0, 1.0));
        assert!(tm.scale() > 0.0);
    }
}
