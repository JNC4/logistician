//! Threat inputs: 7,680 binary inputs, one for every non-king piece V and every attacker
//! kind (side a, type t) with at least one such piece attacking V's square. From a perspective
//! P (P's pieces "own", squares rank-mirrored when P is Black), the input's row is
//!
//!   (((a * 6 + t) * 2 + v) * 5 + u) * 64 + s
//!
//! a, v: attacker's and victim's side (0 own, 1 opponent); t: attacker type (pawn 0 .. king 5);
//! u: victim type (pawn 0 .. queen 4); s: the victim's square from P. Attacks are the ordinary
//! capture patterns on the current occupancy: pawns diagonally forward for their colour, knight
//! and king steps, rays up to and including the first occupied square. Defences count; no
//! x-rays, en passant or pins; kings are never victims.
//!
//! The relations do not depend on the perspective, only their rows do. A move changes an input
//! where a kind's attacked set gains or loses a square, or where the piece on a square in the
//! set changes (a capture, the moved piece); `AttackMap::after` lists exactly those.
//!
//! The threat rows are i8 (piece-square rows are i16): a move changes about three times as many
//! threat rows as piece-square rows, and i8 halves the bytes each one moves.

use crate::attacks;
use crate::board::Position;
use crate::types::*;

/// 2 attacker sides x 6 attacker types x 2 victim sides x 5 victim types x 64 squares.
pub const THREATS: usize = 2 * 6 * 2 * 5 * 64;

/// The most rows that can change in one update, and the most active in one position, per
/// perspective, in any position the engine accepts (not only legal chess): every square holds
/// at most one victim, attacked by at most 12 kinds; plus 64; plus the pawn pairs
/// (`pairs::MAX_ACTIVE`, which also bounds the pairs one update changes).
pub const MAX_LIST: usize = 12 * 64 + 64 + super::pairs::MAX_ACTIVE;

/// The row of attacker side `a`, type `t`, victim side `v`, type `u` on square `s` (all from
/// the perspective).
#[inline(always)]
pub const fn threat_row(a: usize, t: usize, v: usize, u: usize, s: usize) -> usize {
    (((a * 6 + t) * 2 + v) * 5 + u) * 64 + s
}

/// The threat row of a `kind` (colour, type) piece attacking `victim` on `sq`, for `persp`.
#[inline(always)]
pub fn feature(persp: Color, kind: (Color, PieceType), victim: Piece, sq: Square) -> usize {
    threat_row(
        (kind.0 != persp) as usize,
        kind.1.idx(),
        (victim.color() != persp) as usize,
        victim.piece_type().idx(),
        sq.relative(persp).idx(),
    )
}

/// What the threat features need of a position: its pieces `[colour][type]` and the piece on
/// each square.
#[derive(Clone, Copy)]
pub struct Board {
    pub pieces: [[Bitboard; 6]; 2],
    colors: [Bitboard; 2],
    pub on: [Option<Piece>; 64],
}

impl Board {
    pub const EMPTY: Board = Board { pieces: [[0; 6]; 2], colors: [0; 2], on: [None; 64] };

    pub fn of(pos: &Position) -> Board {
        let mut pieces = [[0; 6]; 2];
        for c in Color::ALL {
            for pt in PieceType::ALL {
                pieces[c.idx()][pt.idx()] = pos.pieces_of(c, pt);
            }
        }
        Board { pieces, colors: pos.by_color, on: pos.board }
    }

    /// The victim on `sq`: a piece other than a king, which must be there.
    #[inline(always)]
    fn victim(&self, sq: Square) -> Piece {
        let v = self.on[sq.idx()];
        debug_assert!(v.is_some_and(|v| v.piece_type() != PieceType::King), "threats: no victim on {sq:?}");
        // The attack sets are masked by the victims, so the fallback is never taken.
        v.unwrap_or(Piece::new(Color::White, PieceType::Pawn))
    }
}

/// The union of `f(square)` over the squares of `bb`.
#[inline(always)]
fn each(mut bb: Bitboard, f: impl Fn(Square) -> Bitboard) -> Bitboard {
    let mut a = 0;
    while bb != 0 {
        a |= f(pop_lsb(&mut bb));
    }
    a
}

/// Per attacker kind `[colour][type]`: the squares of non-king pieces (either side) that some
/// piece of that kind attacks.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Threats(pub [[Bitboard; 6]; 2]);

impl Threats {
    pub fn of(b: &Board) -> Threats {
        let p = &b.pieces;
        let occ = p[0].iter().chain(&p[1]).fold(0, |a, b| a | b);
        let victims = occ & !(p[0][PieceType::King.idx()] | p[1][PieceType::King.idx()]);
        let mut t = [[0; 6]; 2];
        for c in Color::ALL {
            let mine = &p[c.idx()];
            t[c.idx()] = [
                attacks::pawn_attacks_bb(c, mine[0]) & victims,
                each(mine[1], attacks::knight_attacks) & victims,
                each(mine[2], |s| attacks::bishop_attacks(s, occ)) & victims,
                each(mine[3], |s| attacks::rook_attacks(s, occ)) & victims,
                each(mine[4], |s| attacks::queen_attacks(s, occ)) & victims,
                each(mine[5], attacks::king_attacks) & victims,
            ];
        }
        Threats(t)
    }
}

/// Attack unions include empty squares, so a changed blocker is visible in a
/// slider's old attacks. For equal-coloured, equal-type attackers the union
/// handles two pieces defending the same victim as one feature.
#[derive(Clone, Copy, Default)]
pub(super) struct AttackMap([[Bitboard; 6]; 2]);

impl AttackMap {
    #[inline(always)]
    fn attacks(pt: PieceType, c: Color, pieces: Bitboard, occ: Bitboard) -> Bitboard {
        match pt {
            PieceType::Pawn => attacks::pawn_attacks_bb(c, pieces),
            PieceType::Knight => each(pieces, attacks::knight_attacks),
            PieceType::Bishop => each(pieces, |s| attacks::bishop_attacks(s, occ)),
            PieceType::Rook => each(pieces, |s| attacks::rook_attacks(s, occ)),
            PieceType::Queen => each(pieces, |s| attacks::queen_attacks(s, occ)),
            PieceType::King => each(pieces, attacks::king_attacks),
        }
    }

    pub(super) fn of(b: &Board) -> Self {
        let occ = b.colors[0] | b.colors[1];
        Self(std::array::from_fn(|c| {
            std::array::from_fn(|t| Self::attacks(PieceType::ALL[t], Color::ALL[c], b.pieces[c][t], occ))
        }))
    }

    /// Build the child map and emit exactly the features that this move changes.
    pub(super) fn after(&self, old: &Board, new: &Board, lists: &mut Lists) -> Self {
        let before = old.colors[0] | old.colors[1];
        let after = new.colors[0] | new.colors[1];
        let s = Step {
            after,
            blockers: before ^ after,
            // At a capture destination occupancy stays set, but its colour changes.
            changed: (old.colors[0] ^ new.colors[0]) | (old.colors[1] ^ new.colors[1]),
            old_victims: before & !(old.pieces[0][5] | old.pieces[1][5]),
            new_victims: after & !(new.pieces[0][5] | new.pieces[1][5]),
        };
        let mut result = *self;
        let (mut na, mut ns) = (0, 0);
        for c in Color::ALL {
            let mut update = |pt| self.update(&mut result, &s, c, pt, old, new, lists, &mut na, &mut ns);
            update(PieceType::Pawn);
            update(PieceType::Knight);
            update(PieceType::Bishop);
            update(PieceType::Rook);
            update(PieceType::Queen);
            update(PieceType::King);
        }
        lists.n_subs = [ns; 2];
        lists.n_adds = [na; 2];
        result
    }

    /// `after` for one attacker kind: its new attacks into `result`, and the features it
    /// loses and gains appended to `lists`. Inlined into `after`'s unrolled loop, so every
    /// test on `pt` is resolved at compile time.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn update(
        &self,
        result: &mut Self,
        s: &Step,
        c: Color,
        pt: PieceType,
        old: &Board,
        new: &Board,
        lists: &mut Lists,
        na: &mut usize,
        ns: &mut usize,
    ) {
        let ci = c.idx();
        let ti = pt.idx();
        let prev = self.0[ci][ti];
        let pieces = new.pieces[ci][ti];
        let slider = matches!(pt, PieceType::Bishop | PieceType::Rook | PieceType::Queen);
        // If a first blocker disappears or a new one cuts a ray, that
        // square lies in the old attack union (first blockers included).
        let next = if old.pieces[ci][ti] != pieces || (slider && prev & s.blockers != 0) {
            Self::attacks(pt, c, pieces, s.after)
        } else {
            prev
        };
        result.0[ci][ti] = next;
        let mut removed = prev & s.old_victims & (!next | s.changed);
        let mut added = next & s.new_victims & (!prev | s.changed);
        let base = &FEATURE_BASE[ci * 6 + ti];
        while removed != 0 {
            let sq = pop_lsb(&mut removed);
            let pair = base[old.victim(sq).idx()];
            lists.subs[0][*ns] = pair[0] + sq.idx() as u16;
            lists.subs[1][*ns] = pair[1] + (sq.idx() ^ 56) as u16;
            *ns += 1;
        }
        while added != 0 {
            let sq = pop_lsb(&mut added);
            let pair = base[new.victim(sq).idx()];
            lists.adds[0][*na] = pair[0] + sq.idx() as u16;
            lists.adds[1][*na] = pair[1] + (sq.idx() ^ 56) as u16;
            *na += 1;
        }
    }
}

/// What every attacker kind's step of `AttackMap::after` shares.
struct Step {
    after: Bitboard,
    blockers: Bitboard,
    changed: Bitboard,
    old_victims: Bitboard,
    new_victims: Bitboard,
}

// Starting row for a pair of coloured piece kinds, for each perspective.
// Kings can attack but the victim masks exclude them.
const FEATURE_BASE: [[[u16; 2]; 12]; 12] = {
    let mut bases = [[[0; 2]; 12]; 12];
    let mut a = 0;
    while a < 12 {
        let mut v = 0;
        while v < 12 {
            let mut p = 0;
            while p < 2 {
                bases[a][v][p] = threat_row((a / 6) ^ p, a % 6, (v / 6) ^ p, v % 6, 0) as u16;
                p += 1;
            }
            v += 1;
        }
        a += 1;
    }
    bases
};

/// The threat row of every active threat feature of a position for `persp`, appended to `out`
/// from `n`; returns the new length.
pub fn active(b: &Board, t: &Threats, persp: Color, out: &mut [u16], mut n: usize) -> usize {
    for c in Color::ALL {
        for pt in PieceType::ALL {
            let mut bb = t.0[c.idx()][pt.idx()];
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                out[n] = feature(persp, (c, pt), b.victim(sq), sq) as u16;
                n += 1;
            }
        }
    }
    n
}

/// Threat rows to add and remove, per perspective (White = 0).
pub struct Lists {
    pub adds: [[u16; MAX_LIST]; 2],
    pub subs: [[u16; MAX_LIST]; 2],
    pub n_adds: [usize; 2],
    pub n_subs: [usize; 2],
}

impl Lists {
    pub fn new() -> Box<Lists> {
        Box::new(Lists { adds: [[0; MAX_LIST]; 2], subs: [[0; MAX_LIST]; 2], n_adds: [0; 2], n_subs: [0; 2] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slow reference: walk each attack square by square on a grid.
    fn slow(pos: &Position, persp: Color) -> Vec<usize> {
        let mut out = Vec::new();
        for from in squares(pos.occupied()) {
            let pc = pos.piece_on(from).unwrap();
            let (f0, r0) = (from.file() as i32, from.rank() as i32);
            let mut targets = Vec::new();
            let on = |f: i32, r: i32| (0..8).contains(&f) && (0..8).contains(&r);
            let steps: &[(i32, i32)] = match pc.piece_type() {
                PieceType::Knight => {
                    &[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
                }
                PieceType::King => &[(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)],
                PieceType::Pawn if pc.color() == Color::White => &[(-1, 1), (1, 1)],
                PieceType::Pawn => &[(-1, -1), (1, -1)],
                _ => &[],
            };
            for &(df, dr) in steps {
                if on(f0 + df, r0 + dr) {
                    targets.push(Square::new((f0 + df) as u8, (r0 + dr) as u8));
                }
            }
            let mut rays = Vec::new();
            if matches!(pc.piece_type(), PieceType::Bishop | PieceType::Queen) {
                rays.extend([(1, 1), (1, -1), (-1, 1), (-1, -1)]);
            }
            if matches!(pc.piece_type(), PieceType::Rook | PieceType::Queen) {
                rays.extend([(1, 0), (-1, 0), (0, 1), (0, -1)]);
            }
            for (df, dr) in rays {
                let (mut f, mut r) = (f0 + df, r0 + dr);
                while on(f, r) {
                    let s = Square::new(f as u8, r as u8);
                    targets.push(s);
                    if pos.piece_on(s).is_some() {
                        break;
                    }
                    f += df;
                    r += dr;
                }
            }
            for s in targets {
                if let Some(v) = pos.piece_on(s) {
                    if v.piece_type() != PieceType::King {
                        let (a, vs) = ((pc.color() != persp) as usize, (v.color() != persp) as usize);
                        out.push(threat_row(
                            a,
                            pc.piece_type().idx(),
                            vs,
                            v.piece_type().idx(),
                            s.relative(persp).idx(),
                        ));
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    const FENS: [&str; 6] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
        "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - - 99 50",
        "2r3k1/1q3ppp/p2p4/1p1Pn3/4P3/1P2QN2/P4PPP/2R3K1 b - - 0 26",
        "r4rk1/1b2qppp/p1n1p3/1pb5/4P3/P1N1BN2/1PB2PPP/R2Q1RK1 w - - 0 15",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    ];

    #[test]
    fn row_layout() {
        assert_eq!(threat_row(0, 0, 0, 0, 0), 0);
        assert_eq!(threat_row(1, 5, 1, 4, 63), THREATS - 1);
        assert_eq!(threat_row(0, 0, 0, 1, 0), 64);
        assert_eq!(threat_row(0, 0, 1, 0, 0), 5 * 64);
        assert_eq!(threat_row(0, 1, 0, 0, 0), 10 * 64);
        assert_eq!(threat_row(1, 0, 0, 0, 0), 60 * 64);
    }

    #[test]
    fn matches_the_slow_walk_and_counts_the_start_position() {
        crate::init();
        for fen in FENS {
            let pos = Position::from_fen(fen).unwrap();
            let (p, t) = (Board::of(&pos), Threats::of(&Board::of(&pos)));
            for persp in Color::ALL {
                let mut out = vec![0u16; MAX_LIST];
                let n = active(&p, &t, persp, &mut out, 0);
                let mut ours: Vec<usize> = out[..n].iter().map(|&f| f as usize).collect();
                ours.sort_unstable();
                assert_eq!(ours, slow(&pos, persp), "{fen} {persp:?}");
            }
        }
        // By hand: 19 threat inputs a side in the start position (each side's own defences).
        let start = Position::from_fen(FENS[0]).unwrap();
        let mut out = vec![0u16; MAX_LIST];
        let p = Board::of(&start);
        assert_eq!(active(&p, &Threats::of(&p), Color::White, &mut out, 0), 38);
    }
}
