//! The time manager, with a clock simulator: the engine spends its soft limit on most moves
//! and its whole hard limit on every 4th move, and the GUI or OS adds a lag equal to Move
//! Overhead. The clock must never run out.
use std::time::Instant;

use logistician::limits::Limits;
use logistician::time::TimeManager;
use logistician::types::*;

struct Clock {
    period_moves: u32, // 0 = no movestogo sent (sudden death, maybe with increment)
    base_ms: u64,
    inc_ms: u64,
}

fn limits(rem: u64, inc: u64, mtg: Option<u32>) -> Limits {
    Limits {
        wtime: Some(rem),
        btime: Some(rem),
        winc: Some(inc),
        binc: Some(inc),
        movestogo: mtg,
        ..Limits::default()
    }
}

/// Returns, per completed period, the fraction of the period's time used.
fn simulate(c: &Clock, overhead: u64, lag: u64, moves: u32, hard_every: Option<u32>) -> Vec<f64> {
    let mut remaining = c.base_ms;
    let mut mtg = c.period_moves;
    let mut used_in_period = 0u64;
    let mut fractions = Vec::new();
    for i in 0..moves {
        let mtg_sent = if c.period_moves > 0 { Some(mtg) } else { None };
        let tm = TimeManager::new(
            &limits(remaining, c.inc_ms, mtg_sent),
            Color::White,
            2 * i,
            overhead,
            Instant::now(),
        );
        let hard = tm.hard_limit_ms().expect("timed search needs a hard limit");
        let soft = tm.soft_limit_ms().expect("timed search needs a soft limit");
        assert!(soft <= hard, "soft {soft} > hard {hard}");
        let use_hard = hard_every.is_some_and(|k| i % k == k - 1);
        let spent = if use_hard { hard } else { soft } + lag;
        assert!(
            spent < remaining,
            "flag at move {i}: remaining {remaining} ms, movestogo {mtg_sent:?}, soft {soft}, hard {hard}, lag {lag}"
        );
        remaining = remaining - spent + c.inc_ms;
        used_in_period += spent;
        if c.period_moves > 0 {
            mtg -= 1;
            if mtg == 0 {
                fractions.push(used_in_period as f64 / c.base_ms as f64);
                used_in_period = 0;
                remaining += c.base_ms;
                mtg = c.period_moves;
            }
        }
    }
    fractions
}

const REPEATING: &[(u32, u64)] = &[(40, 10_000), (40, 60_000), (40, 900_000), (20, 5_000)];

#[test]
fn hard_limit_invariant() {
    for rem in [20, 50, 100, 300, 1_000, 5_000, 60_000, 900_000] {
        for mtg in [None, Some(1), Some(2), Some(5), Some(10), Some(20), Some(40)] {
            for inc in [0, 10, 1_000] {
                for overhead in [0, 10, 50, 100] {
                    if rem < overhead + 10 {
                        continue;
                    }
                    let tm =
                        TimeManager::new(&limits(rem, inc, mtg), Color::Black, 40, overhead, Instant::now());
                    let (soft, hard) = (tm.soft_limit_ms().unwrap(), tm.hard_limit_ms().unwrap());
                    assert!(
                        1 <= soft && soft <= hard && hard + overhead < rem,
                        "rem {rem} mtg {mtg:?} inc {inc} overhead {overhead}: soft {soft} hard {hard}"
                    );
                }
            }
        }
    }
}

#[test]
fn repeating_controls_never_flag() {
    for &(moves, base) in REPEATING {
        for overhead in [10, 50, 100] {
            if base / (moves as u64) < 5 * overhead {
                continue; // not a playable combination
            }
            let c = Clock { period_moves: moves, base_ms: base, inc_ms: 0 };
            simulate(&c, overhead, overhead, 3 * moves + 7, Some(4));
        }
    }
}

#[test]
fn repeating_controls_use_their_time() {
    // Stopping at the soft limit, the engine should still spend a real share of each
    // period (this only catches a broken allocation).
    for &(moves, base) in REPEATING {
        let c = Clock { period_moves: moves, base_ms: base, inc_ms: 0 };
        for f in simulate(&c, 10, 0, 3 * moves, None) {
            assert!(f > 0.5, "{moves}/{base}: used only {:.0}% of a period", f * 100.0);
        }
    }
}

#[test]
fn increment_controls_never_flag() {
    for (base, inc) in [(10_000, 100), (60_000, 600), (180_000, 2_000), (3_000, 30)] {
        let c = Clock { period_moves: 0, base_ms: base, inc_ms: inc };
        simulate(&c, 10, 10, 300, Some(4));
    }
}

#[test]
fn sudden_death_soft_never_flags() {
    let c = Clock { period_moves: 0, base_ms: 60_000, inc_ms: 0 };
    simulate(&c, 10, 10, 120, None);
}

#[test]
fn last_move_of_period_and_movetime() {
    // movestogo 1 with little time left: must answer inside the remaining time.
    let tm = TimeManager::new(&limits(300, 0, Some(1)), Color::White, 78, 50, Instant::now());
    assert!(tm.hard_limit_ms().unwrap() + 50 < 300);
    // movetime: both limits = movetime - overhead.
    let l = Limits { movetime: Some(1000), ..Limits::default() };
    let tm = TimeManager::new(&l, Color::Black, 10, 30, Instant::now());
    assert_eq!(tm.hard_limit_ms(), Some(970));
    assert_eq!(tm.soft_limit_ms(), Some(970));
    // depth / nodes / infinite: no time limits.
    for l in [
        Limits { depth: Some(9), ..Limits::default() },
        Limits { nodes: Some(1000), ..Limits::default() },
        Limits { infinite: true, ..Limits::default() },
    ] {
        let tm = TimeManager::new(&l, Color::White, 0, 10, Instant::now());
        assert_eq!((tm.soft_limit_ms(), tm.hard_limit_ms()), (None, None));
        assert!(!tm.stop_now());
    }
}

#[test]
fn hard_limit_invariant_dense() {
    // The invariant holds whenever the clock has at least overhead + 2 ms.
    for overhead in [0, 1, 10, 50, 100, 1_000] {
        let rems = (overhead + 2..overhead + 400).chain([5_000, 77_777, 900_000, 10_800_000]);
        for rem in rems {
            for mtg in std::iter::once(None).chain((0..=60).map(Some)) {
                for inc in [0, 1, 7, 100, 5_000] {
                    let tm =
                        TimeManager::new(&limits(rem, inc, mtg), Color::White, 0, overhead, Instant::now());
                    let (soft, hard) = (tm.soft_limit_ms().unwrap(), tm.hard_limit_ms().unwrap());
                    assert!(
                        1 <= soft && soft <= hard && hard + overhead < rem,
                        "rem {rem} mtg {mtg:?} inc {inc} overhead {overhead}: soft {soft} hard {hard}"
                    );
                }
            }
        }
    }
}

#[test]
fn edge_cases_of_the_go_command() {
    let now = Instant::now();
    let both = |tm: &TimeManager| (tm.soft_limit_ms(), tm.hard_limit_ms());
    // infinite overrides a clock and a movetime.
    let l = Limits { infinite: true, movetime: Some(500), ..limits(60_000, 0, None) };
    assert_eq!(both(&TimeManager::new(&l, Color::White, 0, 10, now)), (None, None));
    // Only the side to move's clock counts.
    let l = Limits { wtime: Some(60_000), ..Limits::default() };
    assert_eq!(both(&TimeManager::new(&l, Color::Black, 1, 10, now)), (None, None));
    let l = Limits { wtime: Some(1_000), btime: Some(600_000), ..Limits::default() };
    assert!(TimeManager::new(&l, Color::Black, 1, 10, now).soft_limit_ms().unwrap() > 1_000);
    // movestogo 0 plans like sudden death, not like a last move.
    assert_eq!(
        both(&TimeManager::new(&limits(60_000, 0, Some(0)), Color::White, 0, 10, now)),
        both(&TimeManager::new(&limits(60_000, 0, None), Color::White, 0, 10, now)),
    );
    // movetime with a short clock: capped so that it cannot flag.
    let l = Limits { movetime: Some(5_000), ..limits(1_000, 0, None) };
    let tm = TimeManager::new(&l, Color::White, 0, 10, now);
    assert_eq!(tm.soft_limit_ms(), tm.hard_limit_ms());
    assert!(tm.hard_limit_ms().unwrap() + 10 < 1_000);
    // movetime shorter than the overhead: 1 ms.
    let l = Limits { movetime: Some(5), ..Limits::default() };
    assert_eq!(both(&TimeManager::new(&l, Color::White, 0, 10, now)), (Some(1), Some(1)));
    // An empty clock: 1 ms, the least the interface allows.
    assert_eq!(both(&TimeManager::new(&limits(0, 0, None), Color::White, 0, 10, now)), (Some(1), Some(1)));
    // Absurd values do not overflow.
    let l = limits(u64::MAX, u64::MAX, Some(u32::MAX));
    let tm = TimeManager::new(&l, Color::White, u32::MAX, u64::MAX, now);
    assert!(tm.soft_limit_ms().unwrap() <= tm.hard_limit_ms().unwrap());
    let tm = TimeManager::new(&limits(u64::MAX, u64::MAX, None), Color::White, 0, 0, now);
    assert!(1 <= tm.soft_limit_ms().unwrap() && tm.soft_limit_ms() <= tm.hard_limit_ms());
    let l = Limits { movetime: Some(u64::MAX), ..Limits::default() };
    assert_eq!(TimeManager::new(&l, Color::White, 0, 0, now).hard_limit_ms(), Some(u64::MAX));
}

#[test]
fn stop_rules_follow_the_limits() {
    let stats = logistician::time::IterationStats::default();
    let ago = |ms: u64| Instant::now() - std::time::Duration::from_millis(ms);
    // A clock whose soft and hard limits are far apart.
    let l = limits(20_000, 0, None);
    let tm = TimeManager::new(&l, Color::White, 0, 0, Instant::now());
    let (soft, hard) = (tm.soft_limit_ms().unwrap(), tm.hard_limit_ms().unwrap());
    assert!(soft + 500 < hard, "soft {soft} hard {hard}");
    assert!(!tm.stop_after_iteration(&stats) && !tm.stop_now());
    // Between the two: no new iteration, but the current one may finish.
    let tm = TimeManager::new(&l, Color::White, 0, 0, ago((soft + hard) / 2));
    assert!(tm.elapsed_ms() >= (soft + hard) / 2);
    assert!(tm.stop_after_iteration(&stats) && !tm.stop_now());
    // Past the hard limit: stop now.
    let tm = TimeManager::new(&l, Color::White, 0, 0, ago(hard));
    assert!(tm.stop_after_iteration(&stats) && tm.stop_now());
    // No limits: never stop on time.
    let tm = TimeManager::unlimited(ago(10_000));
    assert!(!tm.stop_after_iteration(&stats) && !tm.stop_now());
}
