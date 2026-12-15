//! The evaluation: colour-flip symmetry, incremental == from scratch, feature layout.
mod common;

use common::*;
use logistician::board::Position;
use logistician::nnue::{self, Nnue};
use logistician::types::*;
use logistician::{eval, movegen};

fn all_fens() -> Vec<&'static str> {
    perft_fens().into_iter().chain(logistician::bench::BENCH_FENS.iter().copied()).collect()
}

#[test]
fn feature_layout() {
    logistician::init();
    use nnue::feature_index as fi;
    assert_eq!(fi(Color::White, Piece::WhitePawn, Square::A1), 0);
    assert_eq!(fi(Color::Black, Piece::BlackPawn, Square::A8), 0);
    assert_eq!(fi(Color::White, Piece::WhiteKing, Square::H8), 5 * 64 + 63);
    assert_eq!(fi(Color::White, Piece::BlackKing, Square::H8), 384 + 5 * 64 + 63);
    assert_eq!(fi(Color::Black, Piece::WhiteKing, Square::H1), 384 + 5 * 64 + 63);
    assert_eq!(fi(Color::White, Piece::WhiteKnight, Square::C3), 64 + 18);
    assert_eq!(fi(Color::Black, Piece::BlackKnight, Square::C6), 64 + 18);
}

#[test]
fn colour_flip_same_eval() {
    logistician::init();
    for fen in all_fens() {
        let p = Position::from_fen(fen).unwrap();
        let m = Position::from_fen(&mirror_fen(fen)).unwrap();
        assert_eq!(nnue::evaluate_fresh(&p), nnue::evaluate_fresh(&m), "net: {fen}");
        assert_eq!(eval::evaluate_fresh(&p), eval::evaluate_fresh(&m), "eval: {fen}");
        assert_eq!(eval::evaluate_fresh(&p), eval::evaluate_fresh(&p.mirror()), "mirror(): {fen}");
    }
}

#[test]
fn incremental_matches_fresh() {
    logistician::init();
    let mut rng = Rng(2026);
    let mut nn = Nnue::new();
    let mut checked = 0;
    for fen in all_fens() {
        let root = Position::from_fen(fen).unwrap();
        nn.reset(&root);
        let mut stack = vec![root];
        for _ in 0..80 {
            let p = *stack.last().unwrap();
            let moves = movegen::legal_moves(&p);
            // Sometimes go back up, as search does.
            if stack.len() > 1 && (moves.is_empty() || rng.below(5) == 0) {
                stack.pop();
                nn.pop();
            } else if moves.is_empty() {
                break;
            } else if !p.in_check() && rng.below(10) == 0 {
                stack.push(p.make_null());
                nn.push_null();
            } else {
                let m = moves[rng.below(moves.len())];
                let c = p.make_move(m);
                nn.push(&p, m, &c);
                stack.push(c);
            }
            if stack.len() >= logistician::types::MAX_PLY {
                break;
            }
            let top = *stack.last().unwrap();
            assert_eq!(nn.evaluate(&top), nnue::evaluate_fresh(&top), "{}", top.to_fen());
            assert_eq!(eval::evaluate(&top, &mut nn), eval::evaluate_fresh(&top), "{}", top.to_fen());
            checked += 1;
        }
    }
    assert!(checked > 2000);
}

#[test]
fn eval_is_bounded() {
    logistician::init();
    for fen in all_fens() {
        let v = eval::evaluate_fresh(&Position::from_fen(fen).unwrap());
        assert!(v.abs() <= VALUE_EVAL_MAX, "{fen}: {v}");
    }
}

/// Speed report, not a check.
#[test]
#[ignore = "speed report: cargo test --release --test eval -- --ignored --nocapture eval_speed"]
fn eval_speed() {
    use std::hint::black_box;
    use std::time::Instant;
    logistician::init();
    let roots: Vec<Position> = all_fens().iter().map(|f| Position::from_fen(f).unwrap()).collect();
    let children: Vec<Vec<(Move, Position)>> = roots
        .iter()
        .map(|p| movegen::legal_moves(p).iter().map(|&m| (m, p.make_move(m))).collect())
        .collect();
    let mut sink = 0i64;

    let (mut n, t) = (0u64, Instant::now());
    while t.elapsed().as_secs_f64() < 1.0 {
        for p in &roots {
            sink += nnue::evaluate_fresh(black_box(p)) as i64;
        }
        n += roots.len() as u64;
    }
    let fresh = n as f64 / t.elapsed().as_secs_f64();

    // What search does per child: push, evaluate, pop. Each root's children are visited
    // 20 times per reset, so the root refresh is a negligible part of the time.
    let mut nn = Nnue::new();
    let (mut n, t) = (0u64, Instant::now());
    while t.elapsed().as_secs_f64() < 1.0 {
        for (root, kids) in roots.iter().zip(&children) {
            nn.reset(root);
            for _ in 0..20 {
                for (m, c) in kids {
                    nn.push(root, *m, c);
                    sink += nn.evaluate(black_box(c)) as i64;
                    nn.pop();
                }
                n += kids.len() as u64;
            }
        }
    }
    let incremental = n as f64 / t.elapsed().as_secs_f64();
    println!(
        "nnue kernels {}: fresh {:.2} M evals/s, incremental (push + evaluate + pop) {:.2} M evals/s [{sink}]",
        nnue::KERNELS,
        fresh / 1e6,
        incremental / 1e6
    );
}
