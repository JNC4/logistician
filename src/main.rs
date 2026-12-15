//! Entry point.
//!
//!   logistician                            UCI loop on stdin/stdout
//!   logistician bench [DEPTH]              run the bench, print the summary, exit 0
//!   logistician bench HASH THREADS DEPTH   the same with Hash = HASH MB, Threads = THREADS
//!
//! Any other `bench` form prints a message on stderr and exits 2.

use logistician::bench::BENCH_DEPTH;
use logistician::types::{Depth, MAX_PLY};
use logistician::uci::{HASH_MAX, THREADS_MAX};

fn main() {
    logistician::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("bench") {
        let (hash_mb, threads, depth) = match bench_args(&args[1..]) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("logistician: {e}");
                eprintln!("usage: logistician bench [DEPTH] | logistician bench HASH THREADS DEPTH");
                std::process::exit(2);
            }
        };
        let r = logistician::bench::run(depth, threads, hash_mb, true);
        logistician::bench::print_summary(&r);
        return;
    }
    logistician::uci::run();
}

/// `bench`'s arguments as (Hash MB, Threads, depth): none, `DEPTH`, or `HASH THREADS DEPTH`,
/// each a whole number in its range.
fn bench_args(args: &[String]) -> Result<(usize, usize, Depth), String> {
    let depth = |s: &str| number(s, "DEPTH", 1, MAX_PLY - 1).map(|d| d as Depth);
    match args {
        [] => Ok((16, 1, BENCH_DEPTH)),
        [d] => Ok((16, 1, depth(d)?)),
        [h, t, d] => Ok((number(h, "HASH", 1, HASH_MAX)?, number(t, "THREADS", 1, THREADS_MAX)?, depth(d)?)),
        _ => Err(format!("bench takes 0, 1 or 3 arguments, not {}", args.len())),
    }
}

fn number(s: &str, what: &str, min: usize, max: usize) -> Result<usize, String> {
    match s.parse::<usize>() {
        Ok(v) if (min..=max).contains(&v) => Ok(v),
        _ => Err(format!("bench {what} must be a whole number from {min} to {max}, not '{s}'")),
    }
}
