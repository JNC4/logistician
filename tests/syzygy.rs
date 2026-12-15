//! Syzygy probing. SYZYGY_PATH (3-4-5 piece tables) enables the table checks; with
//! `--ignored` they require it.
use std::sync::Mutex;

use logistician::board::Position;
use logistician::syzygy;

// Both test entry points change Fathom's process-wide path.
static TABLES_TEST: Mutex<()> = Mutex::new(());

#[test]
fn probes_known_endings() {
    let _guard = TABLES_TEST.lock().unwrap();
    logistician::init();
    assert_eq!(syzygy::init(""), 0);
    assert_eq!(syzygy::max_pieces(), 0);
    let kqk = Position::from_fen("4k3/8/8/8/8/8/8/4KQ2 w - - 0 1").unwrap();
    assert_eq!(syzygy::probe_wdl(&kqk), None, "no tables loaded");
    assert_eq!(syzygy::probe_root(&kqk), None);

    #[cfg(feature = "syzygy")]
    if let Ok(path) = std::env::var("SYZYGY_PATH") {
        check_tables(&path);
    } else {
        eprintln!("Set SYZYGY_PATH to also run the 3-4-5 piece checks.");
    }

    #[cfg(not(feature = "syzygy"))]
    {
        assert_eq!(syzygy::init(&std::env::var("SYZYGY_PATH").unwrap_or_default()), 0);
        assert_eq!(syzygy::probe_wdl(&kqk), None);
        assert_eq!(syzygy::probe_root(&kqk), None);
    }
}

#[cfg(feature = "syzygy")]
#[test]
#[ignore = "requires SYZYGY_PATH to point to 3-4-5 piece tables"]
fn required_table_checks() {
    let _guard = TABLES_TEST.lock().unwrap();
    logistician::init();
    let path = std::env::var("SYZYGY_PATH").expect("set SYZYGY_PATH to 3-4-5 piece Syzygy tables");
    check_tables(&path);
}

#[cfg(feature = "syzygy")]
fn check_tables(path: &str) {
    use logistician::{movegen, syzygy::Wdl};

    assert!(syzygy::init(path) >= 5);
    // Let two workers first touch the same five-piece table together.
    let five = Position::from_fen("7k/8/8/8/8/8/8/K1QQR3 w - - 0 1").unwrap();
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                start.wait();
                assert_eq!(syzygy::probe_wdl(&five), Some(Wdl::Win));
            });
        }
    });
    let kqk = Position::from_fen("4k3/8/8/8/8/8/8/4KQ2 w - - 0 1").unwrap();
    assert_eq!(syzygy::probe_wdl(&kqk), Some(Wdl::Win));
    let kqk_b = Position::from_fen("4k3/8/8/8/8/8/8/4KQ2 b - - 0 1").unwrap();
    assert_eq!(syzygy::probe_wdl(&kqk_b), Some(Wdl::Loss));
    let kbk = Position::from_fen("4k3/8/8/8/8/8/8/4KB2 w - - 0 1").unwrap();
    assert_eq!(syzygy::probe_wdl(&kbk), Some(Wdl::Draw));
    let castle = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1").unwrap();
    assert_eq!(syzygy::probe_wdl(&castle), None);
    assert_eq!(syzygy::probe_root(&castle), None);
    let (m, wdl) = syzygy::probe_root(&kqk).expect("root probe");
    assert!(movegen::is_legal(&kqk, m));
    assert_eq!(wdl, Wdl::Win);
    assert_eq!(syzygy::probe_root(&kqk.make_move(m)).unwrap().1, Wdl::Loss);
    assert_eq!(syzygy::probe_wdl(&Position::startpos()), None);
    assert_eq!(syzygy::probe_root(&Position::startpos()), None);

    // Without the en passant right Black catches the pawn. In the Saavedra
    // ending queen promotion allows a stalemate defence; a rook wins.
    let no_ep = Position::from_fen("7k/8/8/3pP3/8/8/8/K7 w - - 0 1").unwrap();
    assert_eq!(syzygy::probe_wdl(&no_ep), Some(Wdl::Draw));
    for (fen, uci) in [
        ("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1", "e5d6"),
        ("8/2P5/8/8/3r4/8/2K5/k7 w - - 0 1", "c7c8r"),
        ("1r5k/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"),
        ("8/8/8/8/6k1/8/P7/7K w - - 0 1", "a2a4"),
    ] {
        let pos = Position::from_fen(fen).unwrap();
        let mv = movegen::parse_uci(&pos, uci).unwrap();
        assert_eq!(syzygy::probe_wdl(&pos), Some(Wdl::Win), "{fen}");
        assert_eq!(syzygy::probe_root(&pos), Some((mv, Wdl::Win)), "{fen}");
    }

    for (fen, expected) in [
        ("4k3/8/8/8/8/8/8/4KQ2 w - - 99 1", Wdl::CursedWin),
        ("4k3/8/8/8/8/8/8/4KQ2 b - - 99 1", Wdl::BlessedLoss),
    ] {
        let pos = Position::from_fen(fen).unwrap();
        assert_eq!(syzygy::probe_wdl(&pos), None);
        assert_eq!(syzygy::probe_root(&pos).unwrap().1, expected);
    }
    for fen in ["7k/6Q1/5K2/8/8/8/8/8 b - - 0 1", "7k/5Q2/5K2/8/8/8/8/8 b - - 0 1"] {
        assert_eq!(syzygy::probe_root(&Position::from_fen(fen).unwrap()), None);
    }

    assert_eq!(syzygy::init("<empty>"), 0);
    assert_eq!(syzygy::probe_wdl(&kqk), None);
    assert!(syzygy::init(&format!(":{path}:")) >= 5);
    assert_eq!(syzygy::probe_wdl(&kqk), Some(Wdl::Win));
    assert_eq!(syzygy::init("bad\0path"), 0);
    assert_eq!(syzygy::max_pieces(), 0);
}

#[cfg(feature = "syzygy")]
#[test]
fn embedded_draw_with_nonzero_clock() {
    let _guard = TABLES_TEST.lock().unwrap();
    logistician::init();
    syzygy::init("");
    let drawn = Position::from_fen("6k1/5r2/8/8/8/8/2R5/1K6 w - - 38 50").unwrap();
    let winning = Position::from_fen("4k3/8/8/8/8/8/r7/R3K3 w - - 38 50").unwrap();
    assert!(syzygy::certified_draw(&drawn));
    assert!(!syzygy::certified_draw(&winning));
    assert_eq!(syzygy::probe_root(&drawn), None);
}
