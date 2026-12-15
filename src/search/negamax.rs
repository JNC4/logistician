//! Alpha-beta (PVS) and quiescence, modelled on Stockfish's search: its node types,
//! pruning, reductions, extensions and history updates, with its margins converted to our
//! units (one Stockfish eval unit is about 0.92 of ours; its SEE pawn is 208 against our
//! 100; one pawn of our eval is about 191 of our SEE units' 100).
//!
//! Scores are fail-soft. A search that was stopped returns 0 and leaves the TT, the PV and
//! the histories untouched from that node up: every caller checks `self.stopped` right
//! after a child returns.

use std::sync::atomic::Ordering;

use super::history::{
    cont_row, corr_row, corrected, pawn_index, Histories, CONT_SENTINEL, CORR_LIMIT, CORR_SENTINEL,
};
use super::movepick::{piece_value, see_units, MovePicker, PIECE_VALUE};
use super::see::see_ge;
use super::stack::OFF;
use super::{SearchContext, Worker};
use crate::attacks;
use crate::board::Position;
use crate::movegen;
use crate::types::*;
use crate::{eval, syzygy};

/// TT depth of quiescence entries, and of entries holding only a static eval.
pub(crate) const DEPTH_QS: Depth = 0;
pub(crate) const DEPTH_UNSEARCHED: Depth = -2;

/// Stockfish eval units to ours.
#[inline(always)]
const fn ev(v: i32) -> i32 {
    v * 92 / 100
}

/// Our eval units to our SEE units (a pawn: 191 -> 100).
#[inline(always)]
const fn eval_to_see(v: i32) -> i32 {
    v * 100 / 191
}

/// The stack slot of the node at `ply`. Every node sits below `MAX_PLY` (a node at
/// `MAX_PLY - 1` returns before it makes a move), so the `min` changes nothing; it tells
/// the compiler that the slot and its neighbours within `OFF` lie inside the stack, so
/// their bounds checks go.
#[inline(always)]
fn stack_slot(ply: usize) -> usize {
    debug_assert!(ply < MAX_PLY);
    ply.min(MAX_PLY - 1) + OFF
}

#[inline(always)]
fn is_ok(mv: Move) -> bool {
    mv.is_some() && mv != Move::NULL
}

#[inline(always)]
fn is_win(v: Value) -> bool {
    v >= VALUE_TB_WIN_IN_MAX_PLY
}

#[inline(always)]
fn is_loss(v: Value) -> bool {
    v <= -VALUE_TB_WIN_IN_MAX_PLY
}

/// A TT mate or tablebase score that the 50-move rule may forbid (more plies to go from
/// this node than the counter leaves) is cut to the largest ordinary win, as Stockfish does.
#[inline(always)]
fn reachable(v: Value, ply: usize, halfmove: u32) -> Value {
    if v == VALUE_NONE || !(is_win(v) || is_loss(v)) {
        return v;
    }
    let left = 100 - halfmove as Value;
    let node_v = v.abs() + ply as Value; // the score seen from this node
    let too_far = if node_v >= VALUE_MATE_IN_MAX_PLY {
        VALUE_MATE - node_v > left
    } else {
        VALUE_TB_WIN - node_v > left
    };
    if !too_far {
        v
    } else if v > 0 {
        VALUE_TB_WIN_IN_MAX_PLY - 1
    } else {
        -VALUE_TB_WIN_IN_MAX_PLY + 1
    }
}

/// Not an evaluation: a mate or tablebase score, or a window bound at infinity.
#[inline(always)]
fn decisive(v: Value) -> bool {
    is_win(v) || is_loss(v)
}

#[inline(always)]
fn valid(v: Value) -> bool {
    v != VALUE_NONE
}

/// Does `bound` hold a lower bound (`lower`) or an upper one?
#[inline(always)]
fn has(bound: Bound, lower: bool) -> bool {
    (bound as u8) & if lower { 2 } else { 1 } != 0
}

/// Base reductions, 1024 per ply.
static REDUCTIONS: std::sync::LazyLock<[i32; movegen::MAX_MOVES]> = std::sync::LazyLock::new(|| {
    let mut t = [0; movegen::MAX_MOVES];
    for (i, r) in t.iter_mut().enumerate().skip(1) {
        *r = (2872.0 / 128.0 * (i as f64).ln()) as i32;
    }
    t
});

#[inline(always)]
fn reduction(improving: bool, depth: Depth, move_count: i32) -> i32 {
    let r = &*REDUCTIONS;
    let scale = r[(depth as usize).min(movegen::MAX_MOVES - 1)]
        * r[(move_count as usize).min(movegen::MAX_MOVES - 1)];
    scale + if improving { 0 } else { scale * 193 / 512 } + 961
}

#[inline(always)]
fn lmr_divisor(depth: Depth) -> i32 {
    let d = depth.min(16);
    2989 + 6 * (d - 9) * (d - 8)
}

/// Stockfish's non-pawn material of `c`.
fn non_pawn_material(pos: &Position, c: Color) -> i32 {
    [PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen]
        .iter()
        .map(|&pt| popcount(pos.pieces_of(c, pt)) as i32 * PIECE_VALUE[pt.idx()])
        .sum()
}

/// At a halfmove clock of 100 or more: a draw unless the side to move is checkmated.
#[cold]
#[inline(never)]
fn fifty_move_draw(pos: &Position) -> bool {
    !pos.in_check() || !movegen::legal_moves(pos).is_empty()
}

/// Lists of moves searched at a node that did not turn out best (history maluses).
struct Searched {
    moves: [Move; 32],
    len: usize,
}

impl Searched {
    fn new() -> Self {
        Searched { moves: [Move::NONE; 32], len: 0 }
    }
    fn push(&mut self, mv: Move) {
        if self.len < 32 {
            self.moves[self.len] = mv;
            self.len += 1;
        }
    }
    fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

impl Worker {
    fn credit_tt_cutoff(&mut self, key: u64, mv: Move, stored_depth: Depth) -> bool {
        let slot = &mut self.tt_credits[key as usize & (super::TT_CREDIT_SLOTS - 1)];
        let credit = (key, mv, stored_depth);
        if *slot == credit {
            return false;
        }
        *slot = credit;
        true
    }

    #[inline(always)]
    fn value_draw(&self) -> Value {
        VALUE_DRAW - 1 + (self.nodes & 2) as Value
    }

    /// Principal variation search. `PV`: a PV node (full window); otherwise
    /// `beta == alpha + 1`. `cut_node`: a non-PV node expected to fail high.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn negamax<const PV: bool>(
        &mut self,
        ctx: &SearchContext,
        pos: &Position,
        ply: usize,
        depth: Depth,
        mut alpha: Value,
        mut beta: Value,
        cut_node: bool,
    ) -> Value {
        debug_assert!(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
        debug_assert!(PV || alpha + 1 == beta);
        debug_assert!(!(PV && cut_node));

        if depth <= 0 {
            return self.qsearch::<PV>(ctx, pos, ply, alpha, beta);
        }
        let mut depth = depth.min(MAX_PLY as Depth - 1);
        self.pv.clear(ply);
        if self.poll_stop(ctx) {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);

        let root = ply == 0;

        // A reversible move back to a recent position: a draw is in hand.
        if !root && alpha < VALUE_DRAW && self.upcoming_repetition(pos, ply) {
            alpha = self.value_draw();
            if alpha >= beta {
                return alpha;
            }
        }

        let all_node = !(PV || cut_node);
        let s = stack_slot(ply);
        let in_check = pos.in_check();
        let us = pos.side_to_move();

        // Step 1. Initialise the node.
        self.stack[s].in_check = in_check;
        self.stack[s].move_count = 0;
        let prior_capture = self.stack[s - 1].captured.is_some();
        self.stack[s].follow_pv = root
            || (self.stack[s - 1].follow_pv
                && ply - 1 < self.last_pv.len()
                && self.stack[s - 1].current_move == self.last_pv[ply - 1]);
        let mut best_value = -VALUE_INFINITE;
        let mut max_value = VALUE_INFINITE;

        if !root {
            // Step 2. Draws and the ply cap.
            if self.is_draw(pos) {
                return self.value_draw();
            }
            if self.stack[s].excluded.is_none() && pos.piece_count() <= 5 && syzygy::certified_draw(pos) {
                self.tbhits += 1;
                return VALUE_DRAW;
            }
            if ply >= MAX_PLY - 1 {
                return if in_check { VALUE_DRAW } else { eval::evaluate(pos, &mut self.nnue) };
            }
            // Step 3. Mate distance pruning.
            alpha = alpha.max(mated_in(ply));
            beta = beta.min(mate_in(ply + 1));
            if alpha >= beta {
                return alpha;
            }
        }

        let prev_move = self.stack[s - 1].current_move;
        let prev_sq = if is_ok(prev_move) { Some(prev_move.to()) } else { None };
        let mut best_move = Move::NONE;
        let prior_reduction = self.stack[s - 1].reduction;
        self.stack[s - 1].reduction = 0;
        self.stack[s].stat_score = 0;
        self.stack[s + 2].cutoff_cnt = 0;
        self.stack[s + 1].prior_nmp_fail_high = 0;
        // Set by `make` / `make_null` below the root.
        if root {
            self.stack[s].corr_slots = Histories::corr_slots(pos);
        }
        let slots = self.stack[s].corr_slots;
        debug_assert_eq!(slots, Histories::corr_slots(pos));
        let correction_value = self.hist.correction_value(pos, slots, &self.stack, s);

        // Step 4. Transposition table.
        let excluded = self.stack[s].excluded;
        let key = crate::tt::position_key(pos);
        let tt_hit = ctx.tt.probe(key, ply);
        self.stack[s].tt_hit = tt_hit.is_some();
        let tt_move = if root {
            self.root.best
        } else {
            // A stored move from another position (a key collision) is no move here.
            tt_hit.map_or(Move::NONE, |h| h.mv)
        };
        let tt_move =
            if pos.piece_on(tt_move.from()).is_some_and(|p| p.color() == us) { tt_move } else { Move::NONE };
        let tt_value = tt_hit.map_or(VALUE_NONE, |h| reachable(h.score, ply, pos.halfmove_clock()));
        let tt_depth = tt_hit.map_or(-3, |h| h.depth);
        let tt_bound = tt_hit.map_or(Bound::None, |h| h.bound);
        let mut tt_pv =
            if excluded.is_some() { self.stack[s].tt_pv } else { PV || tt_hit.is_some_and(|h| h.was_pv) };
        self.stack[s].tt_pv = tt_pv;
        let tt_capture = tt_move.is_some() && tt_move.is_noisy();

        // Step 5. Static evaluation.
        let mut unadjusted = VALUE_NONE;
        let mut eval;
        if in_check {
            eval = self.stack[s - 2].static_eval;
            self.stack[s].static_eval = eval;
        } else if excluded.is_some() {
            unadjusted = self.stack[s].raw_eval;
            eval = self.stack[s].static_eval;
        } else if let Some(hit) = tt_hit {
            unadjusted = if hit.eval != VALUE_NONE { hit.eval } else { eval::evaluate(pos, &mut self.nnue) };
            eval = corrected(unadjusted, correction_value);
            self.stack[s].static_eval = eval;
            if valid(tt_value) && has(tt_bound, tt_value > eval) {
                eval = tt_value;
            }
        } else {
            unadjusted = eval::evaluate(pos, &mut self.nnue);
            eval = corrected(unadjusted, correction_value);
            self.stack[s].static_eval = eval;
            ctx.tt.store(key, Move::NONE, VALUE_NONE, unadjusted, DEPTH_UNSEARCHED, Bound::None, tt_pv, ply);
        }
        self.stack[s].raw_eval = unadjusted;
        let static_eval = self.stack[s].static_eval;

        let mut improving = static_eval > self.stack[s - 2].static_eval;
        let opponent_worsening = static_eval > -self.stack[s - 1].static_eval;

        // Hindsight: the parent reduced this node a lot and the eval did not drop.
        if prior_reduction >= 3 && !opponent_worsening {
            depth += 1;
        }
        if prior_reduction >= 2 && depth >= 2 && static_eval + self.stack[s - 1].static_eval > ev(166) {
            depth -= 1;
        }

        // Step 6. TT cutoff at non-PV nodes.
        if !PV && excluded.is_none() && valid(tt_value) && tt_depth > depth - (tt_value <= beta) as Depth {
            let fail_high = tt_value >= beta;
            if has(tt_bound, fail_high) && (cut_node == fail_high || depth > 4) {
                if tt_move.is_some() && fail_high && self.credit_tt_cutoff(key, tt_move, tt_depth) {
                    if !tt_capture {
                        self.hist.update_quiet(pos, &self.stack, s, tt_move, 142 * depth);
                    }
                    if let Some(psq) = prev_sq {
                        if self.stack[s - 1].move_count < 5 && !prior_capture {
                            if let Some(pc) = pos.piece_on(psq) {
                                self.hist.update_cont(&self.stack, s - 1, pc, psq, -2240);
                            }
                        }
                    }
                }
                if pos.halfmove_clock() < 96 {
                    if depth >= 7
                        && tt_move.is_some()
                        && !decisive(tt_value)
                        && movegen::is_legal(pos, tt_move)
                    {
                        let next = pos.make_move(tt_move);
                        match ctx.tt.probe(crate::tt::position_key(&next), ply + 1) {
                            Some(h) if valid(h.score) => {
                                if fail_high == (-h.score >= beta) {
                                    return tt_value;
                                }
                            }
                            _ => return tt_value,
                        }
                    } else {
                        return tt_value;
                    }
                }
            } else if depth > 5 {
                ctx.tt.penalize(key);
            }
        }

        // Step 7. Tablebases.
        if !root
            && excluded.is_none()
            && pos.halfmove_clock() == 0
            && pos.castling() == CastlingRights::NONE
            && pos.piece_count() <= syzygy::max_pieces()
        {
            if let Some(wdl) = syzygy::probe_wdl(pos) {
                self.tbhits += 1;
                let (value, bound) = match wdl {
                    syzygy::Wdl::Win => (VALUE_TB_WIN - ply as Value, Bound::Lower),
                    syzygy::Wdl::Loss => (-VALUE_TB_WIN + ply as Value, Bound::Upper),
                    syzygy::Wdl::Draw => (VALUE_DRAW, Bound::Exact),
                    syzygy::Wdl::CursedWin => (VALUE_DRAW + 1, Bound::Exact),
                    syzygy::Wdl::BlessedLoss => (VALUE_DRAW - 1, Bound::Exact),
                };
                if bound == Bound::Exact
                    || (bound == Bound::Lower && value >= beta)
                    || (bound == Bound::Upper && value <= alpha)
                {
                    ctx.tt.store(
                        key,
                        Move::NONE,
                        value,
                        VALUE_NONE,
                        (depth + 6).min(MAX_PLY as Depth - 1),
                        bound,
                        tt_pv,
                        ply,
                    );
                    return value;
                }
                if PV {
                    if bound == Bound::Lower {
                        best_value = value;
                        alpha = alpha.max(value);
                    } else {
                        max_value = value;
                    }
                }
            }
        }

        if !in_check {
            // The eval swing of the opponent's last quiet move teaches its histories.
            if is_ok(prev_move) && !self.stack[s - 1].in_check && !prior_capture {
                let swing = -(self.stack[s - 1].static_eval + static_eval) * 100 / 92;
                let eval_diff = swing.clamp(-191, 177) + 60;
                self.hist.update_main(us.flip(), prev_move, eval_diff * 10);
                if let (Some(psq), Some(pc)) = (prev_sq, prev_sq.and_then(|q| pos.piece_on(q))) {
                    if tt_hit.is_none() && pc.piece_type() != PieceType::Pawn && !prev_move.is_promotion() {
                        self.hist.update_pawn(pawn_index(pos), pc, psq, eval_diff * 14);
                    }
                }
            }

            // Step 8. Razoring.
            if all_node && eval < alpha - ev(339) * depth && !self.seek_mate {
                let saved_entry = self.stack[s];
                let value = self.qsearch::<false>(ctx, pos, ply, alpha, beta);
                if self.stopped || value <= alpha || excluded.is_some() {
                    return value;
                }
                // The probe cleared alpha. Resume the ordinary search at this ply.
                self.stack[s] = saved_entry;
                self.pv.clear(ply);
            }

            // Step 9. Reverse futility pruning.
            if !tt_pv
                && depth < if self.seek_mate { 6 } else { 19 }
                && eval >= beta
                && (tt_move.is_none() || tt_capture)
                && !is_loss(beta)
                && !is_win(eval)
            {
                let mult = (45 + depth * 4).min(87) - 20 * (tt_hit.is_none() as i32);
                let margin = mult * depth
                    - (2790 * improving as i32 + 316 * opponent_worsening as i32) * mult / 1024
                    + correction_value.abs() / 187260;
                if eval - ev(margin) >= beta {
                    return (702 * beta + 322 * eval) / 1024;
                }
            }

            // Step 10. Null move, with verification at high depth.
            if cut_node
                && static_eval + ev(50) * self.stack[s].prior_nmp_fail_high
                    >= beta - ev(14) * depth - ev(46) * improving as i32 + ev(368)
                && excluded.is_none()
                && pos.has_non_pawn_material(us)
                && ply >= self.nmp_min_ply
                && beta >= -ev(2028)
            {
                let mut r = 7 + depth / 3 + ((static_eval - beta) / ev(261)).clamp(0, ply as i32 / 2)
                    - (self.id & 1) as i32;
                if self.seek_mate {
                    r -= r / 2;
                }
                if self.node_limit_hit() {
                    return 0;
                }
                let child = self.make_null(ctx, pos, ply);
                let null_value =
                    -self.negamax::<false>(ctx, &child, ply + 1, depth - r, -beta, -beta + 1, false);
                self.unmake();
                if self.stopped {
                    return 0;
                }
                if null_value >= beta && !is_win(null_value) {
                    if self.nmp_min_ply != 0 || depth < 16 {
                        self.stack[s].prior_nmp_fail_high += 1;
                        return null_value;
                    }
                    self.nmp_min_ply = ply + 3 * (depth - r).max(0) as usize / 4;
                    let v = self.negamax::<false>(ctx, pos, ply, depth - r, beta - 1, beta, false);
                    self.nmp_min_ply = 0;
                    if self.stopped {
                        return 0;
                    }
                    if v >= beta {
                        self.stack[s].prior_nmp_fail_high += 1;
                        return null_value;
                    }
                } else if null_value < beta && null_value >= beta - ev(57) && depth >= 2 {
                    depth -= 1;
                }
            }

            improving |= static_eval >= beta;

            // Step 11. Internal iterative reduction.
            if !self.stack[s].follow_pv && !all_node && depth >= 6 && tt_move.is_none() {
                depth -= 1;
            }

            // Step 12. ProbCut.
            let pc_beta = beta + ev(242 - 66 * improving as i32);
            if !root && depth >= 3 && !decisive(beta) && !(valid(tt_value) && tt_value < pc_beta) {
                let mut mp = MovePicker::probcut(pos, tt_move, eval_to_see(pc_beta - static_eval));
                let pc_depth = depth - if improving { 5 } else { 3 };
                while let Some(mv) = mp.next(pos, &self.hist) {
                    if mv == excluded {
                        continue;
                    }
                    if self.node_limit_hit() {
                        return 0;
                    }
                    let attacked = mp.attacked(pos, mv.to());
                    let child = self.make(ctx, pos, mv, ply, true, attacked, None);
                    let mut value = -self.qsearch::<false>(ctx, &child, ply + 1, -pc_beta, -pc_beta + 1);
                    if value >= pc_beta && pc_depth > 0 && !self.stopped {
                        value = -self.negamax::<false>(
                            ctx,
                            &child,
                            ply + 1,
                            pc_depth,
                            -pc_beta,
                            -pc_beta + 1,
                            !cut_node,
                        );
                    }
                    self.unmake();
                    if self.stopped {
                        return 0;
                    }
                    if value >= pc_beta {
                        if excluded.is_none() {
                            ctx.tt.store(key, mv, value, unadjusted, pc_depth + 1, Bound::Lower, tt_pv, ply);
                        }
                        if !decisive(value) {
                            return value - (pc_beta - beta);
                        }
                    }
                }
            }
        }

        // Step 13. A TT lower bound far above beta.
        let small_pc_beta = beta + ev(404);
        if !root
            && has(tt_bound, true)
            && tt_depth >= depth - 4
            && valid(tt_value)
            && tt_value >= small_pc_beta
            && !decisive(beta)
            && !decisive(tt_value)
            && !self.seek_mate
        {
            return small_pc_beta;
        }

        // Step 14. The moves.
        let cont = std::array::from_fn(|i| self.stack[s - 1 - i].cont_row);
        let mut mp = MovePicker::new(pos, tt_move, depth, ply, cont);
        let pawn_ix = pawn_index(pos);
        let npm_us = non_pawn_material(pos, us);
        let mut move_count = 0i32;
        let mut quiets = Searched::new();
        let mut captures = Searched::new();
        let mut value = best_value;

        while let Some(mv) = mp.next(pos, &self.hist) {
            if mv == excluded {
                continue;
            }
            move_count += 1;
            self.stack[s].move_count = move_count;

            let mut extension = 0;
            let capture = mv.is_noisy();
            let moved = pos.moved_piece(mv);
            let to = mv.to();
            let check = mp.checks(pos).gives_check(pos, mv);
            let mut new_depth = depth - 1;
            let mut r = reduction(improving, depth, move_count);
            if PV {
                r -= 532;
            }
            if tt_pv {
                r += 958;
            }
            let to_attacked = capture && mp.attacked(pos, to);
            let victim = if mv.is_en_passant() { None } else { pos.piece_on(to).map(|p| p.piece_type()) };

            // Step 15. Pruning at shallow depth.
            if !root && npm_us != 0 && !is_loss(best_value) {
                if move_count >= (3 + depth * depth) / (2 - improving as i32) {
                    mp.skip_quiets();
                }
                let mut lmr_depth = new_depth - r / 1024;
                if capture || check {
                    let attacked = to_attacked || (!capture && mp.attacked(pos, to));
                    let capt_hist = self.hist.capture(moved, to, attacked, victim);
                    if !check && lmr_depth < 8 {
                        let futility = static_eval
                            + ev(234 + 238 * lmr_depth + piece_value(victim) + 117 * capt_hist / 1024);
                        if futility <= alpha {
                            continue;
                        }
                    }
                    let margin = see_units(173 * depth + capt_hist * 33 / 1024);
                    if (alpha >= VALUE_DRAW || npm_us != PIECE_VALUE[moved.piece_type().idx()])
                        && !see_ge(pos, mv, -margin)
                    {
                        continue;
                    }
                } else if !self.stack[s].follow_pv || !PV {
                    let mut history = (961 * self.hist.cont(cont[0], moved, to)
                        + 923 * self.hist.cont(cont[1], moved, to)
                        + 1012 * self.hist.pawn(pawn_ix, moved, to))
                        / 1024;
                    if history < -4346 * depth {
                        continue;
                    }
                    history += 69 * self.hist.main(us, mv) / 32;
                    lmr_depth += history / lmr_divisor(depth);
                    let futility =
                        static_eval + ev(112 * lmr_depth + 86 * (static_eval > alpha) as i32 + 152);
                    if !in_check && lmr_depth < 12 && futility <= alpha {
                        if best_value <= futility && !is_win(futility) {
                            best_value = futility;
                        }
                        continue;
                    }
                    lmr_depth = lmr_depth.max(0);
                    if !see_ge(pos, mv, -see_units(25 * lmr_depth * lmr_depth)) {
                        continue;
                    }
                }
            }

            // Step 16. Singular extensions, multi-cut and negative extensions.
            if !root
                && mv == tt_move
                && excluded.is_none()
                && depth >= 6 + tt_pv as Depth
                && valid(tt_value)
                && !decisive(tt_value)
                && has(tt_bound, true)
                && tt_depth >= depth - 3
                && !self.is_shuffling(pos, mv, s)
                && !self.seek_mate
            {
                let singular_beta = tt_value - ev((947 * depth + 970 * (tt_pv && !PV) as i32 * depth) / 1024);
                let singular_depth = new_depth / 2;
                self.stack[s].excluded = mv;
                let v = self.negamax::<false>(
                    ctx,
                    pos,
                    ply,
                    singular_depth,
                    singular_beta - 1,
                    singular_beta,
                    cut_node,
                );
                self.stack[s].excluded = Move::NONE;
                // As in Stockfish, the node's move count stays the excluded search's while
                // the TT move is searched, and a fail low there may have set ttPv.
                tt_pv = self.stack[s].tt_pv;
                if self.stopped {
                    return 0;
                }
                if v < singular_beta {
                    let corr_adj = correction_value.abs() / 201447;
                    let deep = (ply as Depth > self.root_depth) as i32;
                    let double_margin = -2 + 191 * PV as i32
                        - 161 * (!tt_capture) as i32
                        - corr_adj
                        - 383 * i32::from(self.hist.tt_move) / 32768
                        - deep * 37;
                    let triple_margin = 70 + 267 * PV as i32 - 198 * (!tt_capture) as i32 + 79 * tt_pv as i32
                        - corr_adj
                        - deep * 42;
                    extension = 1
                        + (v < singular_beta - ev(double_margin)) as Depth
                        + (v < singular_beta - ev(triple_margin)) as Depth;
                    depth += 1;
                } else if v >= beta && !decisive(v) {
                    self.hist.update_tt_move(-396 - 102 * depth);
                    if !in_check && v > static_eval {
                        let bonus = ((v - static_eval) * 704 / 1024).clamp(-CORR_LIMIT / 4, CORR_LIMIT / 4);
                        self.hist.update_correction(pos, &self.stack, s, 1098 * bonus / 1024);
                    }
                    return v;
                } else if tt_value >= beta || cut_node {
                    extension = -3;
                }
            }

            // Step 17. Make the move.
            if self.node_limit_hit() {
                return 0;
            }
            let nodes_before = self.nodes;
            let child = self.make(ctx, pos, mv, ply, capture, to_attacked, Some(check));
            new_depth += extension;

            // Step 18. Late-move reductions.
            if PV || depth > 1 {
                if tt_pv {
                    r -= 3188
                        + PV as i32 * 986
                        + (valid(tt_value) && tt_value > alpha) as i32 * 889
                        + (tt_depth >= depth) as i32 * (834 + cut_node as i32 * 933);
                }
                r += 696;
                r -= move_count * 70;
                r -= correction_value.abs() / 25622;
                if cut_node {
                    r += 4267 + 1031 * tt_move.is_none() as i32;
                }
                if tt_capture {
                    r += 1057;
                }
                let child_cutoffs = self.stack[s + 1].cutoff_cnt;
                if child_cutoffs > 1 {
                    r += 257 + 1061 * (child_cutoffs > 2) as i32 + 1154 * all_node as i32;
                } else if mv == tt_move {
                    r -= 1909;
                }
                let stat_score = if capture {
                    let taken = if mv.is_en_passant() { Some(PieceType::Pawn) } else { victim };
                    (973 * piece_value(taken)
                        + 124 * self.hist.capture(moved, to, self.stack[s].capture_to_attacked, taken))
                        / 128
                } else {
                    (2236 * self.hist.main(us, mv)
                        + 1160 * self.hist.cont(cont[0], moved, to)
                        + 1082 * self.hist.cont(cont[1], moved, to))
                        / 1024
                };
                self.stack[s].stat_score = stat_score;
                r -= stat_score * 429 / 4096;
                if !capture && !decisive(alpha) {
                    r += 3 * ((alpha - eval) * 100 / 92).clamp(-64, 96);
                }
                if all_node {
                    r += r * 268 / (256 * depth + 286);
                }
                if self.seek_mate && r > 0 {
                    r += if check { -r } else { r } / 4;
                }
            }

            if depth >= 2 && move_count > 1 {
                let cap = if (ply as Depth) < 2 * self.root_depth { 2 } else { 0 };
                let d = (new_depth + (-r / 1024).min(cap)).max(1) + PV as Depth;
                self.stack[s].reduction = new_depth - d;
                value = -self.negamax::<false>(ctx, &child, ply + 1, d, -(alpha + 1), -alpha, true);
                self.stack[s].reduction = 0;
                if value > alpha && !self.stopped {
                    let deeper = d < new_depth && value > best_value + ev(58);
                    let shallower = value < best_value + ev(8);
                    new_depth += deeper as Depth - shallower as Depth;
                    if new_depth > d {
                        value = -self.negamax::<false>(
                            ctx,
                            &child,
                            ply + 1,
                            new_depth,
                            -(alpha + 1),
                            -alpha,
                            !cut_node,
                        );
                    }
                    self.hist.update_cont(&self.stack, s, moved, to, 1305);
                }
            } else if !PV || move_count > 1 {
                // Step 19. Full-depth null-window search when LMR is skipped.
                if tt_move.is_none() {
                    r += 1244;
                }
                let d = new_depth - (r > 5114) as Depth - (r > 5309 && new_depth > 2) as Depth;
                value = -self.negamax::<false>(ctx, &child, ply + 1, d, -(alpha + 1), -alpha, !cut_node);
            }

            // Step 20. PV search of the first move, or after a fail high.
            if PV && (move_count == 1 || value > alpha) && !self.stopped {
                if (root && self.root_depth >= 2)
                    || (mv == tt_move
                        && ((valid(tt_value) && decisive(tt_value) && tt_depth > 0) || tt_depth > 1))
                {
                    new_depth = new_depth.max(1);
                }
                value = -self.negamax::<true>(ctx, &child, ply + 1, new_depth, -beta, -alpha, false);
            }

            // Step 21. Undo.
            self.unmake();
            if root {
                self.add_root_move_nodes(mv, self.nodes - nodes_before);
            }
            if self.stopped {
                return 0;
            }

            // Step 22. New best move?
            if root {
                self.update_root_move_stats(mv, value, self.nodes - nodes_before);
                if move_count > 1 && value <= alpha {
                    // A retry searches the saved move first; its fail low can refute the
                    // score that justified replacing the previous iteration's move.
                    if self.root.provisional.as_ref().is_some_and(|old| old.mv == mv && value < old.score) {
                        self.root.provisional = None;
                    }
                }
            }
            let inc = (value == best_value
                && ply as Depth + 2 >= self.root_depth
                && (self.nodes as i32 & 14) == 0
                && !is_win(value.abs() + 1)) as Value;
            if value + inc > best_value {
                best_value = value;
                if value + inc > alpha {
                    best_move = mv;
                    if PV {
                        self.pv.update(ply, mv);
                    }
                    if root {
                        self.on_new_root_best(mv, value, beta, self.root_depth);
                    }
                    if value >= beta {
                        self.stack[s].cutoff_cnt += (extension < 2 || PV) as i32;
                        break;
                    }
                    if depth > 3 && depth < 12 && !decisive(value) {
                        depth -= 3;
                    }
                    alpha = value;
                }
            }
            if mv != best_move && move_count <= 32 {
                if capture {
                    captures.push(mv);
                } else {
                    quiets.push(mv);
                }
            }
        }

        // Step 23. Mate, stalemate, and the stats.
        if best_value >= beta && !decisive(best_value) && !decisive(alpha) {
            best_value = (best_value * depth + beta) / (depth + 1);
        }
        if move_count == 0 {
            best_value = if excluded.is_some() {
                alpha
            } else if in_check {
                mated_in(ply)
            } else {
                VALUE_DRAW
            };
        } else if best_move.is_some() {
            let stats_depth = depth + (!in_check && static_eval <= best_value) as Depth;
            self.update_all_stats(
                pos,
                s,
                best_move,
                prev_sq,
                prior_capture,
                &quiets,
                &captures,
                stats_depth,
                tt_move,
                &mut mp,
            );
            if !PV {
                self.hist.update_tt_move(if best_move == tt_move { 948 } else { -786 });
            }
        } else if let Some(psq) = prev_sq {
            if let Some(prev_piece) = pos.piece_on(psq) {
                if !prior_capture {
                    let parent = self.stack[s - 1];
                    let mut scale = -235 - parent.stat_score / 109 + (59 * depth).min(431);
                    scale += 200 * (parent.move_count > 8) as i32;
                    scale += 152 * (!in_check && best_value <= static_eval - ev(111)) as i32;
                    scale += 153 * (!parent.in_check && best_value <= -parent.static_eval - ev(64)) as i32;
                    let scale = scale.max(0) as i64;
                    let scaled = (148 * depth as i64 - 83).min(1217) * scale;
                    self.hist.update_cont(&self.stack, s - 1, prev_piece, psq, (scaled * 286 / 16384) as i32);
                    self.hist.update_main(us.flip(), prev_move, (scaled * 212 / 32768) as i32);
                    if prev_piece.piece_type() != PieceType::Pawn && !prev_move.is_promotion() {
                        self.hist.update_pawn(pawn_index(pos), prev_piece, psq, (scaled * 329 / 8192) as i32);
                    }
                } else {
                    let parent = self.stack[s - 1];
                    self.hist.update_capture(
                        prev_piece,
                        psq,
                        parent.capture_to_attacked,
                        parent.captured,
                        847,
                    );
                }
            }
        }

        if PV {
            best_value = best_value.min(max_value);
        }
        if best_value <= alpha {
            self.stack[s].tt_pv = tt_pv || self.stack[s - 1].tt_pv;
        }

        // Step 24. TT store and correction history.
        if excluded.is_none() {
            let bound = if best_value >= beta {
                Bound::Lower
            } else if PV && best_move.is_some() {
                Bound::Exact
            } else {
                Bound::Upper
            };
            let store_depth = if move_count != 0 { depth } else { (depth + 6).min(MAX_PLY as Depth - 1) };
            ctx.tt.store(
                key,
                best_move,
                best_value,
                unadjusted,
                store_depth,
                bound,
                self.stack[s].tt_pv,
                ply,
            );
        }
        if !in_check
            && !(best_move.is_some() && best_move.is_capture())
            && (best_value > static_eval) == best_move.is_some()
        {
            let rate = if best_move.is_some() { 12 } else { 19 };
            let bonus =
                ((best_value - static_eval) * depth * rate / 128).clamp(-CORR_LIMIT / 4, CORR_LIMIT / 4);
            self.hist.update_correction(pos, &self.stack, s, 1057 * bonus / 1024);
        }
        best_value
    }

    #[allow(clippy::too_many_arguments)]
    fn update_all_stats(
        &mut self,
        pos: &Position,
        s: usize,
        best: Move,
        prev_sq: Option<Square>,
        prior_capture: bool,
        quiets: &Searched,
        captures: &Searched,
        depth: Depth,
        tt_move: Move,
        mp: &mut MovePicker,
    ) {
        let mut bonus = (133 * depth - 85).min(1379)
            + 378 * (best == tt_move) as i32
            + 38 * self.stack[s - 1].stat_score / 1024;
        let malus = (968 * depth - 235).min(2244);
        bonus += bonus * (quiets.len + captures.len) as i32 / 256;
        if !best.is_noisy() {
            self.hist.update_quiet(pos, &self.stack, s, best, bonus * 903 / 1024);
            let mut actual = malus * 1168 / 1024;
            for &mv in quiets.as_slice() {
                actual = actual * 922 / 1024;
                self.hist.update_quiet(pos, &self.stack, s, mv, -actual);
            }
        } else {
            let to = best.to();
            let victim = pos.piece_on(to).map(|p| p.piece_type());
            self.hist.update_capture(
                pos.moved_piece(best),
                to,
                mp.attacked(pos, to),
                victim,
                bonus * 1423 / 1024,
            );
        }
        let parent = self.stack[s - 1];
        if parent.move_count == 1 + parent.tt_hit as i32 && !prior_capture {
            if let Some(psq) = prev_sq {
                if let Some(pc) = pos.piece_on(psq) {
                    self.hist.update_cont(&self.stack, s - 1, pc, psq, -malus * 704 / 1024);
                }
            }
        }
        for &mv in captures.as_slice() {
            let to = mv.to();
            let victim = pos.piece_on(to).map(|p| p.piece_type());
            self.hist.update_capture(
                pos.moved_piece(mv),
                to,
                mp.attacked(pos, to),
                victim,
                -malus * 1380 / 1024,
            );
        }
    }

    /// A quiet move that shuffles a piece back and forth late in a long reversible stretch.
    fn is_shuffling(&self, pos: &Position, mv: Move, s: usize) -> bool {
        if mv.is_noisy() || pos.halfmove_clock() < 10 || s - OFF < 20 {
            return false;
        }
        // Fewer than six plies since a pass: not shuffling (as Stockfish's repetition window).
        if self.stack[s - 6..s].iter().any(|e| e.current_move == Move::NULL) {
            return false;
        }
        let m2 = self.stack[s - 2].current_move;
        let m4 = self.stack[s - 4].current_move;
        is_ok(m2) && is_ok(m4) && mv.from() == m2.to() && m2.from() == m4.to()
    }

    /// Quiescence: stand pat and captures when not in check, evasions in check.
    pub(crate) fn qsearch<const PV: bool>(
        &mut self,
        ctx: &SearchContext,
        pos: &Position,
        ply: usize,
        mut alpha: Value,
        beta: Value,
    ) -> Value {
        debug_assert!(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
        debug_assert!(PV || alpha + 1 == beta);
        debug_assert!(ply > 0, "the root is never a quiescence node");

        let incoming_alpha = alpha;
        self.pv.clear(ply);
        if alpha < VALUE_DRAW && self.upcoming_repetition(pos, ply) {
            alpha = self.value_draw();
            if alpha >= beta {
                return alpha;
            }
        }
        if self.poll_stop(ctx) {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        let s = stack_slot(ply);
        let in_check = pos.in_check();
        self.stack[s].in_check = in_check;

        if self.is_draw(pos) {
            return VALUE_DRAW;
        }
        if pos.piece_count() <= 5 && syzygy::certified_draw(pos) {
            self.tbhits += 1;
            return VALUE_DRAW;
        }
        if ply >= MAX_PLY - 1 {
            return if in_check { VALUE_DRAW } else { eval::evaluate(pos, &mut self.nnue) };
        }

        let key = crate::tt::position_key(pos);
        let tt_hit = ctx.tt.probe(key, ply);
        self.stack[s].tt_hit = tt_hit.is_some();
        let tt_move = tt_hit.map_or(Move::NONE, |h| h.mv);
        let tt_value = tt_hit.map_or(VALUE_NONE, |h| reachable(h.score, ply, pos.halfmove_clock()));
        let tt_bound = tt_hit.map_or(Bound::None, |h| h.bound);
        let pv_hit = tt_hit.is_some_and(|h| h.was_pv);
        if !PV
            && tt_hit.is_some_and(|h| h.depth >= DEPTH_QS)
            && valid(tt_value)
            && has(tt_bound, tt_value >= beta)
        {
            return tt_value;
        }

        let mut unadjusted = VALUE_NONE;
        let mut best_value;
        let futility_base;
        if in_check {
            best_value = -VALUE_INFINITE;
            futility_base = -VALUE_INFINITE;
            self.stack[s].static_eval = VALUE_NONE;
        } else {
            let slots = self.stack[s].corr_slots;
            debug_assert_eq!(slots, Histories::corr_slots(pos));
            let cv = self.hist.correction_value(pos, slots, &self.stack, s);
            let static_eval;
            if let Some(hit) = tt_hit {
                unadjusted =
                    if hit.eval != VALUE_NONE { hit.eval } else { eval::evaluate(pos, &mut self.nnue) };
                static_eval = corrected(unadjusted, cv);
                best_value = static_eval;
                if valid(tt_value) && !decisive(tt_value) && has(tt_bound, tt_value > best_value) {
                    best_value = tt_value;
                }
            } else {
                unadjusted = eval::evaluate(pos, &mut self.nnue);
                static_eval = corrected(unadjusted, cv);
                best_value = static_eval;
            }
            self.stack[s].static_eval = static_eval;
            if best_value >= beta {
                if !decisive(best_value) {
                    best_value = (478 * best_value + 546 * beta) / 1024;
                }
                if tt_hit.is_none() {
                    ctx.tt.store(
                        key,
                        Move::NONE,
                        VALUE_NONE,
                        unadjusted,
                        DEPTH_UNSEARCHED,
                        Bound::Lower,
                        false,
                        ply,
                    );
                }
                return best_value;
            }
            alpha = alpha.max(best_value);
            futility_base = static_eval + ev(316);
        }

        let prev = self.stack[s - 1].current_move;
        let prev_sq = if is_ok(prev) { Some(prev.to()) } else { None };
        let mut cont = [CONT_SENTINEL; 6];
        cont[0] = self.stack[s - 1].cont_row;
        let mut mp = MovePicker::new(pos, tt_move, DEPTH_QS, ply, cont);
        mp.set_previous_destination(prev_sq);
        let mut best_move = Move::NONE;
        let mut move_count = 0;
        let mut extra_quiet_used = false;

        while let Some(mv) = mp.next(pos, &self.hist) {
            let check = mp.checks(pos).gives_check(pos, mv);
            let capture = mv.is_noisy();
            move_count += 1;

            if !is_loss(best_value) {
                if !check && Some(mv.to()) != prev_sq && !is_loss(futility_base) {
                    if move_count > 2 {
                        continue;
                    }
                    let victim =
                        if mv.is_en_passant() { None } else { pos.piece_on(mv.to()).map(|p| p.piece_type()) };
                    let futility = futility_base + ev(piece_value(victim));
                    if futility <= alpha {
                        best_value = best_value.max(futility);
                        continue;
                    }
                    if !see_ge(pos, mv, eval_to_see(alpha - futility_base)) {
                        best_value = best_value.max(alpha.min(futility_base));
                        continue;
                    }
                }
                if !capture {
                    if !in_check || extra_quiet_used || decisive(best_value) || best_value > incoming_alpha {
                        continue;
                    }
                    extra_quiet_used = true;
                } else if !see_ge(pos, mv, see_units(-74)) {
                    continue;
                }
            }

            if self.node_limit_hit() {
                return 0;
            }
            // Quiescence scores no capture by it, so one direct test beats building the map.
            let to_attacked = capture && pos.is_attacked_by(mv.to(), pos.side_to_move().flip());
            let child = self.make(ctx, pos, mv, ply, capture, to_attacked, Some(check));
            let value = -self.qsearch::<PV>(ctx, &child, ply + 1, -beta, -alpha);
            self.unmake();
            if self.stopped {
                return 0;
            }

            if value > best_value {
                best_value = value;
                if value > alpha {
                    best_move = mv;
                    if PV {
                        self.pv.update(ply, mv);
                    }
                    if value < beta {
                        alpha = value;
                    } else {
                        break;
                    }
                }
            }
        }

        if move_count == 0 {
            if in_check {
                return mated_in(ply);
            }
            // Only pawns and a king, none able to push, after a capture of a piece: maybe
            // stalemate.
            let us = pos.side_to_move();
            let last_capture = self.stack[s - 1].captured;
            if last_capture.is_some_and(|c| c != PieceType::Pawn)
                && !pos.has_non_pawn_material(us)
                && movegen::legal_moves(pos).is_empty()
            {
                best_value = VALUE_DRAW;
            }
        }

        if !decisive(best_value) && best_value > beta {
            best_value = (482 * best_value + 542 * beta) / 1024;
        }
        let bound = if best_value >= beta { Bound::Lower } else { Bound::Upper };
        ctx.tt.store(key, best_move, best_value, unadjusted, DEPTH_QS, bound, pv_hit, ply);
        best_value
    }

    /// Play `mv` from `pos` (the node at `ply`): counts the node, updates the accumulator
    /// stack, the key path and the stack entry, and every 1024 nodes publishes the count
    /// and checks limits. `gives_check`: whether `mv` checks, if the caller knows. Pair with
    /// `unmake`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn make(
        &mut self,
        ctx: &SearchContext,
        pos: &Position,
        mv: Move,
        ply: usize,
        capture: bool,
        to_attacked: bool,
        gives_check: Option<bool>,
    ) -> Position {
        let child = match gives_check {
            Some(check) => pos.make_move_with_check(mv, check),
            None => pos.make_move(mv),
        };
        ctx.tt.prefetch(crate::tt::position_key(&child));
        self.nodes += 1;
        let s = stack_slot(ply);
        let slots = Histories::corr_slots_after(pos, self.stack[s].corr_slots, &child);
        debug_assert_eq!(slots, Histories::corr_slots(&child));
        self.stack[s + 1].corr_slots = slots;
        self.nnue.push(pos, mv, &child);
        self.keys.push(pos.key());
        let piece = pos.moved_piece(mv);
        let to = mv.to();
        let e = &mut self.stack[s];
        e.current_move = mv;
        e.moved_piece = Some(piece);
        e.cont_row = cont_row(e.in_check, capture, piece.idx(), to.idx());
        e.cont_corr_row = corr_row(piece.idx(), to.idx());
        e.capture_to_attacked = to_attacked;
        e.captured = if mv.is_en_passant() {
            Some(PieceType::Pawn)
        } else if mv.is_capture() {
            pos.piece_on(to).map(|p| p.piece_type())
        } else {
            None
        };
        if self.nodes.is_multiple_of(super::POLL_NODES) {
            self.poll(ctx);
        }
        child
    }

    /// Pass at the node at `ply`, like `make`.
    #[inline]
    fn make_null(&mut self, ctx: &SearchContext, pos: &Position, ply: usize) -> Position {
        let child = pos.make_null();
        ctx.tt.prefetch(crate::tt::position_key(&child));
        self.nodes += 1;
        let s = stack_slot(ply);
        let slots = Histories::corr_slots_after(pos, self.stack[s].corr_slots, &child);
        debug_assert_eq!(slots, Histories::corr_slots(&child));
        self.stack[s + 1].corr_slots = slots;
        self.nnue.push_null();
        self.keys.push(pos.key());
        let e = &mut self.stack[s];
        e.current_move = Move::NULL;
        e.moved_piece = None;
        e.cont_row = CONT_SENTINEL;
        e.cont_corr_row = CORR_SENTINEL;
        e.capture_to_attacked = false;
        e.captured = None;
        if self.nodes.is_multiple_of(super::POLL_NODES) {
            self.poll(ctx);
        }
        child
    }

    #[inline]
    pub(crate) fn unmake(&mut self) {
        self.nnue.pop();
        self.keys.pop();
    }

    /// True if the search must unwind now: a stop was requested or a limit was hit.
    #[inline]
    pub(crate) fn poll_stop(&mut self, ctx: &SearchContext) -> bool {
        if !self.stopped && ctx.stop.load(Ordering::Relaxed) {
            self.stopped = true;
        }
        self.stopped
    }

    /// Single-worker node limit, checked before every make so that the search stops at
    /// exactly the limit. Sets `stopped`.
    #[inline]
    pub(crate) fn node_limit_hit(&mut self) -> bool {
        if self.nodes >= self.exact_node_limit {
            self.stopped = true;
        }
        self.stopped
    }

    /// Draw by the 50-move rule (unless checkmated), insufficient material or repetition.
    /// Never asked at the root. Inlined: at most nodes the clock is short and the material
    /// sufficient, and an out-of-line call costs more than these tests (its frame holds the
    /// move list of the rare 50-move case).
    #[inline(always)]
    pub(crate) fn is_draw(&self, pos: &Position) -> bool {
        if pos.halfmove_clock() >= 100 && fifty_move_draw(pos) {
            return true;
        }
        // A repetition needs four plies at least, all reversible.
        pos.has_insufficient_material() || (pos.halfmove_clock() >= 4 && self.is_repetition(pos))
    }

    /// A match strictly below the root closes a search cycle. At or before the root
    /// the current position must be the third occurrence. A null move breaks the line.
    #[inline(never)]
    pub(crate) fn is_repetition(&self, pos: &Position) -> bool {
        let n = self.keys.len();
        let window = (pos.halfmove_clock() as usize).min(n);
        let key = pos.key();
        let mut matched = false;
        // A plain loop: `(4..=window).step_by(2)` compiles to several times the work per key.
        let mut back = 4;
        while back <= window {
            let index = n - back;
            back += 2;
            if self.keys[index] != key {
                continue;
            }
            let from = index.saturating_sub(self.root_key_index);
            let ply = n - self.root_key_index;
            if self.stack[OFF + from..OFF + ply].iter().any(|entry| entry.current_move == Move::NULL) {
                break;
            }
            if index > self.root_key_index || matched {
                return true;
            }
            matched = true;
        }
        false
    }
}

impl Worker {
    /// True if the side to move has a reversible move to a position of the recent past: one
    /// inside the search (a draw by the search's rule), or one at or before the root that
    /// already occurred twice. Stockfish raises alpha to a draw score on this (upcoming
    /// repetition, after Marcel van Kervinck).
    pub(crate) fn upcoming_repetition(&self, pos: &Position, ply: usize) -> bool {
        let n = self.keys.len();
        let mut end = (pos.halfmove_clock() as usize).min(n);
        if end < 3 {
            return false;
        }
        // A pass inside the search ends the stretch of comparable positions.
        for back in 1..end.min(ply) + 1 {
            if self.stack[OFF + ply - back].current_move == Move::NULL {
                end = back - 1;
                break;
            }
        }
        let key = pos.key();
        let side = crate::board::zobrist::KEYS.side;
        // XOR of the opponent's own key changes since position `i`: zero when its pieces
        // stand where they stood there, the only case one move of ours can restore.
        let mut theirs = key ^ self.keys[n - 1] ^ side;
        let mut i = 3;
        while i <= end {
            theirs ^= self.keys[n - i + 1] ^ self.keys[n - i] ^ side;
            i += 2;
            if theirs != 0 {
                continue;
            }
            let back = i - 2;
            let Some(e) = super::cuckoo::lookup(key ^ self.keys[n - back]) else { continue };
            let (on_a, on_b) = (pos.piece_on(e.a), pos.piece_on(e.b));
            let ours = (on_a == Some(e.piece) && on_b.is_none()) || (on_b == Some(e.piece) && on_a.is_none());
            if !ours
                || e.piece.color() != pos.side_to_move()
                || attacks::between(e.a, e.b) & pos.occupied() != 0
            {
                continue;
            }
            if ply > back || self.occurred_before(n - back, n - end) {
                return true;
            }
        }
        false
    }

    /// Whether the position with key `keys[index]` also stands earlier, no further back than
    /// `floor`, an even number of plies apart.
    fn occurred_before(&self, index: usize, floor: usize) -> bool {
        let key = self.keys[index];
        (floor..index.saturating_sub(3)).rev().step_by(2).any(|j| self.keys[j] == key)
    }
}

#[cfg(test)]
mod repetition_tests {
    use super::*;

    #[test]
    fn count_matches_on_each_side_of_the_root() {
        crate::init();
        let pos = Position::from_fen("7k/8/8/8/8/p7/P7/1K6 b - - 9 8").unwrap();
        let mut worker = Worker::new(0);
        worker.keys = vec![0; 12];
        worker.keys[8] = pos.key();
        worker.root_key_index = 7;
        assert!(worker.is_repetition(&pos), "a match inside the search");
        worker.root_key_index = 8;
        assert!(!worker.is_repetition(&pos), "the root itself counts as game history");
        worker.root_key_index = 11;
        assert!(!worker.is_repetition(&pos), "one pre-root match");
        worker.keys[2] = pos.key();
        assert!(!worker.is_repetition(&pos), "the older match predates the halfmove window");
        worker.keys[4] = pos.key();
        assert!(worker.is_repetition(&pos), "two pre-root matches");
        worker.stack[OFF].current_move = Move::NULL;
        assert!(!worker.is_repetition(&pos), "no repetitions across a search pass");
    }

    /// Knights out and back: the side to move can return to a position of four plies ago.
    #[test]
    fn upcoming_repetition_sees_a_move_back() {
        crate::init();
        let line = ["g1f3", "b8c6", "f3g1", "c6b8", "g1f3", "b8c6", "f3g1"];
        let mut pos = Position::startpos();
        let mut keys = Vec::new();
        for uci in line {
            keys.push(pos.key());
            let mv = movegen::parse_uci(&pos, uci).unwrap();
            pos = pos.make_move(mv);
        }
        // Black to move; ...Nb8 restores the position three plies back (keys[4]).
        let mut worker = Worker::new(0);
        worker.keys = keys.clone();
        worker.root_key_index = keys.len();
        assert!(worker.upcoming_repetition(&pos, 4), "inside the search");
        assert!(worker.upcoming_repetition(&pos, 1), "before the root, seen twice already");
        worker.keys = keys[4..].to_vec();
        let late = Position::from_fen(&pos.to_fen().replace(" 7 ", " 3 ")).unwrap();
        assert!(!worker.upcoming_repetition(&late, 1), "before the root, seen once");
        assert!(worker.upcoming_repetition(&late, 4), "inside the search, once is enough");
        worker.stack[OFF + 2].current_move = Move::NULL;
        assert!(!worker.upcoming_repetition(&late, 4), "not across a pass");
        worker.stack[OFF + 2].current_move = Move::NONE;
        let other =
            Position::from_fen("r1bqkbnr/pppppppp/2n5/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 3 2").unwrap();
        assert!(!worker.upcoming_repetition(&other, 4), "different position");
    }

    #[test]
    fn reduction_table_grows() {
        assert!(reduction(true, 10, 10) > reduction(true, 2, 2));
        assert!(reduction(false, 10, 10) > reduction(true, 10, 10));
    }
}
