//! The bench: determinism, its positions and the binary's `bench` arguments. The node count
//! itself is checked by tools/bench_check.sh.

#[test]
fn bench_is_deterministic() {
    logistician::init();
    let a = logistician::bench::run(5, 1, 16, false);
    let b = logistician::bench::run(5, 1, 16, false);
    assert!(a.nodes > 0);
    assert_eq!(a.nodes, b.nodes, "bench node count differs between two runs");
    let deeper = logistician::bench::run(6, 1, 16, false);
    assert!(deeper.nodes > a.nodes);
}

#[test]
fn bench_positions_are_valid() {
    logistician::init();
    assert_eq!(logistician::bench::BENCH_FENS.len(), 50);
    for (i, fen) in logistician::bench::BENCH_FENS.iter().enumerate() {
        let pos = logistician::board::Position::from_fen(fen)
            .unwrap_or_else(|e| panic!("bench position {}: {e}: {fen}", i + 1));
        assert!(pos.validate().is_ok(), "bench position {} invalid: {fen}", i + 1);
        assert!(
            !logistician::movegen::legal_moves(&pos).is_empty(),
            "bench position {} has no move: {fen}",
            i + 1
        );
    }
}

/// `logistician` (this build's binary) with the given arguments: exit status, stdout, stderr.
fn logistician(args: &[&str]) -> (std::process::ExitStatus, String, String) {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_logistician"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("run logistician");
    (
        out.status,
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The `Nodes searched` count of a bench run's stdout.
fn nodes_searched(stdout: &str) -> u64 {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("Nodes searched  : "))
        .and_then(|n| n.trim().parse().ok())
        .unwrap_or_else(|| panic!("no Nodes searched line in:\n{stdout}"))
}

#[test]
fn bench_hash_threads_depth_matches_bench_depth() {
    // `bench 16 1 D` benches exactly as `bench D`.
    let (status, short, _) = logistician(&["bench", "4"]);
    assert!(status.success());
    let (status, long, _) = logistician(&["bench", "16", "1", "4"]);
    assert!(status.success());
    assert_eq!(nodes_searched(&long), nodes_searched(&short));
    let (status, deeper, _) = logistician(&["bench", "16", "1", "5"]);
    assert!(status.success());
    assert!(nodes_searched(&deeper) > nodes_searched(&short), "DEPTH is the third argument");
    // More threads and another hash size run (the count then measures speed only).
    let (status, smp, _) = logistician(&["bench", "32", "2", "3"]);
    assert!(status.success());
    assert!(nodes_searched(&smp) > 0);
}

#[test]
fn a_wrong_bench_form_fails_without_benching() {
    for args in [
        &["bench", "16", "1"][..],
        &["bench", "16", "1", "4", "positions.epd", "depth"],
        &["bench", "x"],
        &["bench", "4.5"],
        &["bench", "-3"],
        &["bench", "0"],
        &["bench", "200"],
        &["bench", "0", "1", "4"],
        &["bench", "65537", "1", "4"],
        &["bench", "16", "0", "4"],
        &["bench", "16", "257", "4"],
        &["bench", "16", "1", "0"],
        &["bench", "16", "one", "4"],
    ] {
        let (status, stdout, stderr) = logistician(args);
        assert!(!status.success(), "{args:?} succeeded");
        assert!(!stdout.contains("Nodes searched"), "{args:?} benched:\n{stdout}");
        assert!(stderr.contains("bench"), "{args:?}: no message on stderr");
    }
}
