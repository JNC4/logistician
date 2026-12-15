//! Position: bitboards plus a mailbox, copy-make.
//!
//! - Copy-make. `Position` is `Copy` (about 200 bytes). `make_move` returns the child;
//!   there is no unmake. Search keeps one Position per ply.
//! - Representation: 6 piece-type bitboards (both colours), 2 colour bitboards, and a
//!   64-entry mailbox of `Option<Piece>`. All three are kept in sync by `make_move`.
//! - En passant square: stored only if a pawn of the side to move attacks it (a
//!   pseudo-legal ep capture exists). Applies to FEN input too. The Zobrist key includes
//!   the ep file only when the square is stored.
//! - `checkers` (enemy pieces giving check to the side to move) is computed in
//!   `make_move`, `make_null` and `from_fen`.
//! - Keys are maintained incrementally: `key` (everything), `pawn_key` (pawns of both
//!   colours, piece-square keys only), `non_pawn_keys[c]` (c's knights, bishops, rooks,
//!   queens and king, piece-square keys only). The last two feed correction histories.

pub mod fen;
pub mod zobrist;

use std::fmt;

use crate::{attacks, types::*};
use zobrist::KEYS;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FenError(pub String);

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "bad FEN: {}", self.0)
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Position {
    pub(crate) by_type: [Bitboard; 6],
    pub(crate) by_color: [Bitboard; 2],
    pub(crate) board: [Option<Piece>; 64],
    pub(crate) stm: Color,
    pub(crate) castling: CastlingRights,
    pub(crate) ep: Option<Square>,
    pub(crate) halfmove: u16,
    pub(crate) fullmove: u16,
    pub(crate) key: u64,
    pub(crate) pawn_key: u64,
    pub(crate) non_pawn_keys: [u64; 2],
    pub(crate) checkers: Bitboard,
}

impl Position {
    // --------------------------------------------------------------------------------
    // Accessors
    // --------------------------------------------------------------------------------

    #[inline(always)]
    pub fn side_to_move(&self) -> Color {
        self.stm
    }

    #[inline(always)]
    pub fn castling(&self) -> CastlingRights {
        self.castling
    }

    #[inline(always)]
    pub fn ep_square(&self) -> Option<Square> {
        self.ep
    }

    /// Plies since the last capture or pawn move (the 50-move counter).
    #[inline(always)]
    pub fn halfmove_clock(&self) -> u32 {
        self.halfmove as u32
    }

    #[inline(always)]
    pub fn fullmove_number(&self) -> u32 {
        self.fullmove as u32
    }

    #[inline(always)]
    pub fn key(&self) -> u64 {
        self.key
    }

    #[inline(always)]
    pub fn pawn_key(&self) -> u64 {
        self.pawn_key
    }

    #[inline(always)]
    pub fn non_pawn_key(&self, c: Color) -> u64 {
        self.non_pawn_keys[c.idx()]
    }

    /// Enemy pieces that give check to the side to move.
    #[inline(always)]
    pub fn checkers(&self) -> Bitboard {
        self.checkers
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.checkers != 0
    }

    #[inline(always)]
    pub fn piece_on(&self, sq: Square) -> Option<Piece> {
        self.board[sq.idx()]
    }

    /// Pieces of this type, both colours.
    #[inline(always)]
    pub fn pieces(&self, pt: PieceType) -> Bitboard {
        self.by_type[pt.idx()]
    }

    /// All pieces of colour `c`.
    #[inline(always)]
    pub fn color_bb(&self, c: Color) -> Bitboard {
        self.by_color[c.idx()]
    }

    #[inline(always)]
    pub fn pieces_of(&self, c: Color, pt: PieceType) -> Bitboard {
        self.by_type[pt.idx()] & self.by_color[c.idx()]
    }

    #[inline(always)]
    pub fn occupied(&self) -> Bitboard {
        self.by_color[0] | self.by_color[1]
    }

    #[inline(always)]
    pub fn king_square(&self, c: Color) -> Square {
        lsb(self.pieces_of(c, PieceType::King))
    }

    #[inline(always)]
    pub fn piece_count(&self) -> u32 {
        popcount(self.occupied())
    }

    /// True if `c` has a knight, bishop, rook or queen (null-move pruning guard).
    #[inline(always)]
    pub fn has_non_pawn_material(&self, c: Color) -> bool {
        self.color_bb(c) & !(self.pieces(PieceType::Pawn) | self.pieces(PieceType::King)) != 0
    }

    /// The piece on the move's from-square. The move must be legal here.
    #[inline(always)]
    pub fn moved_piece(&self, mv: Move) -> Piece {
        self.board[mv.from().idx()].expect("moved_piece: empty from-square")
    }

    fn empty() -> Self {
        Self {
            by_type: [0; 6],
            by_color: [0; 2],
            board: [None; 64],
            stm: Color::White,
            castling: CastlingRights::NONE,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            key: 0,
            pawn_key: 0,
            non_pawn_keys: [0; 2],
            checkers: 0,
        }
    }

    // Inserting and removing a piece have the same XOR effect on bitboards and keys.
    #[inline]
    fn toggle_piece(&mut self, sq: Square, piece: Piece) {
        let kind = piece.piece_type();
        let color = piece.color().idx();
        self.by_type[kind.idx()] ^= sq.bb();
        self.by_color[color] ^= sq.bb();
        let key = KEYS.piece_square[piece.idx()][sq.idx()];
        self.key ^= key;
        if kind == PieceType::Pawn {
            self.pawn_key ^= key;
        } else {
            self.non_pawn_keys[color] ^= key;
        }
    }

    #[inline]
    fn put(&mut self, sq: Square, piece: Piece) {
        debug_assert!(self.piece_on(sq).is_none());
        self.board[sq.idx()] = Some(piece);
        self.toggle_piece(sq, piece);
    }

    #[inline]
    fn take(&mut self, sq: Square) -> Piece {
        let piece = self.board[sq.idx()].take().expect("occupied square");
        self.toggle_piece(sq, piece);
        piece
    }

    // A right can only exist while both of its original pieces are still at home.
    fn supported_rights(&self) -> CastlingRights {
        let mut rights = 0;
        for c in Color::ALL {
            if self.piece_on(Square::E1.relative(c)) == Some(Piece::new(c, PieceType::King)) {
                for home in [Square::H1, Square::A1] {
                    let sq = home.relative(c);
                    if self.piece_on(sq) == Some(Piece::new(c, PieceType::Rook)) {
                        rights |= home_rights(sq);
                    }
                }
            }
        }
        CastlingRights(rights)
    }

    fn can_capture_ep(&self, target: Square) -> bool {
        target.relative(self.stm).rank() == 5
            && self.piece_on(target).is_none()
            && self.piece_on(Square::new(target.file(), Square::E5.relative(self.stm).rank()))
                == Some(Piece::new(!self.stm, PieceType::Pawn))
            && attacks::pawn_attacks(!self.stm, target) & self.pieces_of(self.stm, PieceType::Pawn) != 0
    }

    fn state_key(&self) -> u64 {
        let side = if self.stm == Color::Black { KEYS.side } else { 0 };
        side ^ KEYS.castling[self.castling.idx()] ^ self.ep.map_or(0, |sq| KEYS.ep_file[sq.file() as usize])
    }

    #[inline]
    fn current_checkers(&self) -> Bitboard {
        self.attackers_to(self.king_square(self.stm), self.occupied()) & self.color_bb(!self.stm)
    }

    fn check_placement(&self) -> Result<(), String> {
        for c in Color::ALL {
            if self.pieces_of(c, PieceType::King).count_ones() != 1 {
                return Err(format!("expected one {c:?} king"));
            }
        }
        if self.pieces(PieceType::Pawn) & (RANK_1 | RANK_8) != 0 {
            return Err("pawn on first or eighth rank".into());
        }
        if self.is_attacked_by(self.king_square(!self.stm), self.stm) {
            return Err("side not to move is in check".into());
        }
        Ok(())
    }

    pub fn startpos() -> Position {
        Position::from_fen(START_FEN).expect("start FEN")
    }

    /// Pieces of both colours that attack `sq`, with occupancy `occ` (lets SEE and
    /// x-ray code pass a modified occupancy).
    pub fn attackers_to(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let queens = self.pieces(PieceType::Queen);
        let attackers = (attacks::pawn_attacks(Color::White, sq)
            & self.pieces_of(Color::Black, PieceType::Pawn))
            | (attacks::pawn_attacks(Color::Black, sq) & self.pieces_of(Color::White, PieceType::Pawn))
            | (attacks::knight_attacks(sq) & self.pieces(PieceType::Knight))
            | (attacks::king_attacks(sq) & self.pieces(PieceType::King))
            | (attacks::bishop_attacks(sq, occ) & (queens | self.pieces(PieceType::Bishop)))
            | (attacks::rook_attacks(sq, occ) & (queens | self.pieces(PieceType::Rook)));
        attackers & occ
    }

    /// True if any piece of colour `by` attacks `sq` (current occupancy).
    pub fn is_attacked_by(&self, sq: Square, by: Color) -> bool {
        self.attackers_to(sq, self.occupied()) & self.color_bb(by) != 0
    }

    /// Type of the piece the move captures (Pawn for en passant), or None.
    pub fn captured_piece(&self, mv: Move) -> Option<PieceType> {
        if mv.is_en_passant() {
            Some(PieceType::Pawn)
        } else if mv.is_capture() {
            self.piece_on(mv.to()).map(Piece::piece_type)
        } else {
            None
        }
    }

    /// The position after `mv`. Precondition: `mv` is legal in `self` (from movegen, or
    /// checked with `movegen::is_legal`). Updates pieces, mailbox, side, castling rights,
    /// ep square (see module doc), clocks, all three keys and checkers.
    #[inline]
    pub fn make_move(&self, mv: Move) -> Position {
        self.play(mv, None)
    }

    /// `make_move` when the caller already knows whether `mv` gives check (as the search
    /// does): the checkers are looked for only after a checking move, else they are none
    /// (Stockfish's do_move takes the same hint).
    #[inline]
    pub fn make_move_with_check(&self, mv: Move, gives_check: bool) -> Position {
        self.play(mv, Some(gives_check))
    }

    #[inline(always)]
    fn play(&self, mv: Move, gives_check: Option<bool>) -> Position {
        let mut child = *self;
        let from = mv.from();
        let to = mv.to();
        let mover = child.take(from);
        if mv.is_capture() {
            let victim = if mv.is_en_passant() { Square::new(to.file(), from.rank()) } else { to };
            child.take(victim);
        }
        child.put(to, mv.promotion().map_or(mover, |pt| Piece::new(self.stm, pt)));
        if mv.is_castle() {
            let (rook_from, rook_to) = if mv.flag() == Move::CASTLE_KING {
                (Square::H1, Square::F1)
            } else {
                (Square::A1, Square::D1)
            };
            let rook = child.take(rook_from.relative(self.stm));
            child.put(rook_to.relative(self.stm), rook);
        }

        // Most moves touch no home square, and then rights and key stay as they are.
        let lost = home_rights(from) | home_rights(to);
        if lost != 0 {
            child.castling = self.castling.remove(lost);
            child.key ^= KEYS.castling[self.castling.idx()] ^ KEYS.castling[child.castling.idx()];
        }
        child.pass_turn();
        if mv.is_double_push() {
            let target = Square::new(from.file(), (from.rank() + to.rank()) / 2);
            if child.can_capture_ep(target) {
                child.ep = Some(target);
                child.key ^= KEYS.ep_file[target.file() as usize];
            }
        }
        if mover.piece_type() == PieceType::Pawn || mv.is_capture() {
            child.halfmove = 0;
        }
        child.checkers = if gives_check == Some(false) {
            debug_assert_eq!(child.current_checkers(), 0, "{mv} gives check in {self}");
            0
        } else {
            child.current_checkers()
        };
        child
    }

    /// The position after passing. Precondition: not in check. Clears ep, flips side,
    /// increments the halfmove clock, updates the key.
    pub fn make_null(&self) -> Position {
        debug_assert!(!self.in_check());
        let mut child = *self;
        child.pass_turn();
        // The side that passed was not in check, so it gives none: the side now to move
        // could only be in check in an illegal position.
        debug_assert_eq!(child.current_checkers(), 0);
        child.checkers = 0;
        child
    }

    #[inline]
    fn pass_turn(&mut self) {
        if let Some(old) = self.ep.take() {
            self.key ^= KEYS.ep_file[old.file() as usize];
        }
        self.halfmove = self.halfmove.saturating_add(1);
        if self.stm == Color::Black {
            self.fullmove = self.fullmove.saturating_add(1);
        }
        self.stm = !self.stm;
        self.key ^= KEYS.side;
    }

    /// The colour-flipped position: ranks mirrored (a1 <-> a8), piece colours swapped,
    /// side to move swapped, castling rights swapped, ep square mirrored, clocks kept.
    /// Keys recomputed. Evaluation and search results must be identical (from the side
    /// to move's view) for `p` and `p.mirror()`.
    pub fn mirror(&self) -> Position {
        let mut flipped = Position {
            stm: !self.stm,
            ep: self.ep.map(Square::flip_rank),
            castling: self.castling.flip(),
            halfmove: self.halfmove,
            fullmove: self.fullmove,
            ..Self::empty()
        };
        for sq in squares(self.occupied()) {
            flipped.put(sq.flip_rank(), self.piece_on(sq).unwrap().flip_color());
        }
        flipped.key ^= flipped.state_key();
        flipped.checkers = flipped.current_checkers();
        flipped
    }

    /// Draw by insufficient material: KvK, KNvK, KBvK (either side).
    pub fn has_insufficient_material(&self) -> bool {
        let minors = self.pieces(PieceType::Knight) | self.pieces(PieceType::Bishop);
        self.occupied() == (minors | self.pieces(PieceType::King)) && !more_than_one(minors)
    }

    /// (key, pawn_key, non_pawn_keys) computed from scratch, for tests and debug asserts.
    pub fn compute_keys(&self) -> (u64, u64, [u64; 2]) {
        let mut pawns = 0;
        let mut non_pawns = [0; 2];
        for sq in Square::all() {
            if let Some(piece) = self.piece_on(sq) {
                let key = KEYS.piece_square[piece.idx()][sq.idx()];
                if piece.piece_type() == PieceType::Pawn {
                    pawns ^= key;
                } else {
                    non_pawns[piece.color().idx()] ^= key;
                }
            }
        }
        (pawns ^ non_pawns[0] ^ non_pawns[1] ^ self.state_key(), pawns, non_pawns)
    }

    /// Checks every invariant (bitboards vs mailbox, one king each, keys vs
    /// compute_keys, checkers, ep rule, no pawns on ranks 1/8). For tests and debug.
    pub fn validate(&self) -> Result<(), String> {
        let mut types = [0; 6];
        let mut colors = [0; 2];
        for sq in Square::all() {
            if let Some(piece) = self.piece_on(sq) {
                types[piece.piece_type().idx()] |= sq.bb();
                colors[piece.color().idx()] |= sq.bb();
            }
        }
        if colors != self.by_color || types != self.by_type {
            return Err("bitboards disagree with mailbox".into());
        }
        self.check_placement()?;
        if self.castling.0 & !self.supported_rights().0 != 0 {
            return Err("castling right without home king and rook".into());
        }
        if self.ep.is_some_and(|sq| !self.can_capture_ep(sq)) {
            return Err("no pseudo-legal en passant capture".into());
        }
        if self.fullmove == 0 {
            return Err("fullmove number must be positive".into());
        }
        if self.compute_keys() != (self.key, self.pawn_key, self.non_pawn_keys) {
            return Err("Zobrist keys disagree with position".into());
        }
        if self.checkers != self.current_checkers() {
            return Err("incorrect checkers".into());
        }
        Ok(())
    }
}

impl fmt::Display for Position {
    /// ASCII board (rank 8 first), then "Fen: ...", "Key: 0x...", "Checkers: ...".
    /// Used by the UCI `d` command.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for rank in (0..8).rev() {
            write!(f, "{}", rank + 1)?;
            for file in 0..8 {
                write!(f, " {}", self.piece_on(Square::new(file, rank)).map_or('.', Piece::to_char))?;
            }
            writeln!(f)?;
        }
        writeln!(f, "  a b c d e f g h")?;
        writeln!(f, "Fen: {}", self.to_fen())?;
        writeln!(f, "Key: 0x{:016X}", self.key)?;
        write!(f, "Checkers:")?;
        for sq in squares(self.checkers) {
            write!(f, " {sq}")?;
        }
        Ok(())
    }
}

/// The castling rights that need a king or rook at home on each square: lost when a
/// piece moves from or to it.
const HOME_RIGHTS: [u8; 64] = {
    use CastlingRights as R;
    let mut t = [0; 64];
    t[Square::E1.idx()] = R::WHITE_KING | R::WHITE_QUEEN;
    t[Square::H1.idx()] = R::WHITE_KING;
    t[Square::A1.idx()] = R::WHITE_QUEEN;
    t[Square::E8.idx()] = R::BLACK_KING | R::BLACK_QUEEN;
    t[Square::H8.idx()] = R::BLACK_KING;
    t[Square::A8.idx()] = R::BLACK_QUEEN;
    t
};

#[inline(always)]
fn home_rights(sq: Square) -> u8 {
    HOME_RIGHTS[sq.idx()]
}
