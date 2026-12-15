//! UCI parsing and formatting, and the final info line of a node-limited search.
use logistician::limits::Limits;
use logistician::search::IterationInfo;
use logistician::types::*;
use logistician::uci::{format_info, format_score, parse_go};

#[test]
fn go_parsing() {
    let l = parse_go(&["wtime", "1000", "btime", "-5", "winc", "10", "binc", "20", "movestogo", "40"]);
    assert_eq!(
        l,
        Limits {
            wtime: Some(1000),
            btime: Some(0),
            winc: Some(10),
            binc: Some(20),
            movestogo: Some(40),
            ..Limits::default()
        }
    );
    assert_eq!(parse_go(&[]), Limits { infinite: true, ..Limits::default() });
    assert_eq!(parse_go(&["infinite"]), Limits { infinite: true, ..Limits::default() });
    assert_eq!(parse_go(&["depth", "7"]), Limits { depth: Some(7), ..Limits::default() });
    assert_eq!(parse_go(&["nodes", "5000"]), Limits { nodes: Some(5000), ..Limits::default() });
    assert_eq!(parse_go(&["movetime", "250"]), Limits { movetime: Some(250), ..Limits::default() });
    // Unknown tokens are ignored; ponder is off, so `ponder` changes nothing.
    assert_eq!(parse_go(&["ponder", "depth", "3", "bogus"]), Limits { depth: Some(3), ..Limits::default() });
}

#[test]
fn score_formatting() {
    assert_eq!(format_score(0), "cp 0");
    assert_eq!(format_score(31), "cp 12");
    assert_eq!(format_score(-31), "cp -12");
    assert_eq!(format_score(250), "cp 100");
    assert_eq!(format_score(-250), "cp -100");
    assert_eq!(format_score(mate_in(1)), "mate 1");
    assert_eq!(format_score(mate_in(3)), "mate 2");
    assert_eq!(format_score(mated_in(2)), "mate -1");
    assert_eq!(format_score(mated_in(4)), "mate -2");
}

#[test]
fn info_line_has_the_fields_guis_need() {
    let info = IterationInfo {
        depth: 7,
        seldepth: 11,
        score: 25,
        bound: Bound::Exact,
        nodes: 123_456,
        time_ms: 100,
        hashfull: 12,
        tbhits: 0,
        pv: vec![Move::new(Square::E2, Square::E4, Move::DOUBLE_PUSH)],
    };
    let s = format_info(&info);
    for want in [
        "info ",
        "depth 7",
        "seldepth 11",
        "score cp 10",
        "nodes 123456",
        "nps 1234560",
        "time 100",
        "hashfull 12",
        "pv e2e4",
    ] {
        assert!(s.contains(want), "missing {want:?} in {s:?}");
    }
    let lower = format_info(&IterationInfo { bound: Bound::Lower, ..info.clone() });
    assert!(lower.contains("score cp 10 lowerbound"), "{lower}");
}

#[test]
fn node_limit_reports_the_final_count_and_best_line() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    for limit in [1, 20_000] {
        let mut engine = Command::new(env!("CARGO_BIN_EXE_logistician"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        // ucinewgame waits for a limited search before quit can stop it.
        writeln!(engine.stdin.take().unwrap(), "position startpos\ngo nodes {limit}\nucinewgame\nquit")
            .unwrap();
        let output = engine.wait_with_output().unwrap();
        assert!(output.status.success());
        let stdout = String::from_utf8(output.stdout).unwrap();
        let mut lines = stdout.lines().rev();
        let best = lines.next().unwrap().strip_prefix("bestmove ").unwrap();
        let info = lines.next().expect("missing final info line");
        assert!(info.starts_with("info depth "), "{info}");
        assert!(info.contains(&format!(" nodes {limit} ")), "{info}");
        assert_eq!(info.split_once(" pv ").unwrap().1.split_whitespace().next(), Some(best));
        assert_eq!(info.contains(" score "), limit > 1, "{info}");
    }
}
