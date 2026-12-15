//! Core types: colours, pieces, squares, bitboards, castling rights, the 16-bit move,
//! score constants and bounds.

use std::fmt;

// ------------------------------------------------------------------------------------
// Colour
// ------------------------------------------------------------------------------------

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    pub const ALL: [Color; 2] = [Color::White, Color::Black];

    #[inline(always)]
    pub const fn idx(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    /// +1 for White, -1 for Black.
    #[inline(always)]
    pub const fn sign(self) -> i32 {
        match self {
            Color::White => 1,
            Color::Black => -1,
        }
    }
}

impl std::ops::Not for Color {
    type Output = Color;
    #[inline(always)]
    fn not(self) -> Color {
        self.flip()
    }
}

// ------------------------------------------------------------------------------------
// Piece type and piece
// ------------------------------------------------------------------------------------

/// Order is fixed: it is used for array indexing, NNUE feature indices and move flags.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u8)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl PieceType {
    pub const ALL: [PieceType; 6] = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ];

    #[inline(always)]
    pub const fn idx(self) -> usize {
        self as usize
    }

    /// Panics if `i > 5`.
    #[inline(always)]
    pub const fn from_index(i: usize) -> PieceType {
        PieceType::ALL[i]
    }

    /// Lowercase letter: p n b r q k.
    pub const fn to_char(self) -> char {
        [b'p', b'n', b'b', b'r', b'q', b'k'][self as usize] as char
    }

    /// Accepts either case.
    pub fn from_char(c: char) -> Option<PieceType> {
        match c.to_ascii_lowercase() {
            'p' => Some(PieceType::Pawn),
            'n' => Some(PieceType::Knight),
            'b' => Some(PieceType::Bishop),
            'r' => Some(PieceType::Rook),
            'q' => Some(PieceType::Queen),
            'k' => Some(PieceType::King),
            _ => None,
        }
    }
}

/// A coloured piece. Index = colour * 6 + piece type (0..12). `Option<Piece>` is one byte.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u8)]
pub enum Piece {
    WhitePawn = 0,
    WhiteKnight = 1,
    WhiteBishop = 2,
    WhiteRook = 3,
    WhiteQueen = 4,
    WhiteKing = 5,
    BlackPawn = 6,
    BlackKnight = 7,
    BlackBishop = 8,
    BlackRook = 9,
    BlackQueen = 10,
    BlackKing = 11,
}

impl Piece {
    pub const ALL: [Piece; 12] = [
        Piece::WhitePawn,
        Piece::WhiteKnight,
        Piece::WhiteBishop,
        Piece::WhiteRook,
        Piece::WhiteQueen,
        Piece::WhiteKing,
        Piece::BlackPawn,
        Piece::BlackKnight,
        Piece::BlackBishop,
        Piece::BlackRook,
        Piece::BlackQueen,
        Piece::BlackKing,
    ];

    #[inline(always)]
    pub const fn new(c: Color, pt: PieceType) -> Piece {
        Piece::ALL[c as usize * 6 + pt as usize]
    }

    #[inline(always)]
    pub const fn idx(self) -> usize {
        self as usize
    }

    /// Panics if `i > 11`.
    #[inline(always)]
    pub const fn from_index(i: usize) -> Piece {
        Piece::ALL[i]
    }

    #[inline(always)]
    pub const fn color(self) -> Color {
        if (self as u8) < 6 {
            Color::White
        } else {
            Color::Black
        }
    }

    #[inline(always)]
    pub const fn piece_type(self) -> PieceType {
        PieceType::ALL[self as usize % 6]
    }

    /// The same piece type in the other colour.
    #[inline(always)]
    pub const fn flip_color(self) -> Piece {
        Piece::ALL[(self as usize + 6) % 12]
    }

    /// FEN letter: uppercase for White.
    pub const fn to_char(self) -> char {
        let c = self.piece_type().to_char();
        match self.color() {
            Color::White => c.to_ascii_uppercase(),
            Color::Black => c,
        }
    }

    pub fn from_char(c: char) -> Option<Piece> {
        let pt = PieceType::from_char(c)?;
        let color = if c.is_ascii_uppercase() { Color::White } else { Color::Black };
        Some(Piece::new(color, pt))
    }
}

// ------------------------------------------------------------------------------------
// Square: 0..64, a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63.
// file = index & 7 (a = 0), rank = index >> 3 (rank 1 = 0).
// ------------------------------------------------------------------------------------

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Square(u8);

macro_rules! square_consts {
    ($($name:ident = $v:expr),* $(,)?) => {
        impl Square { $(pub const $name: Square = Square($v);)* }
    };
}

square_consts! {
    A1 = 0, B1 = 1, C1 = 2, D1 = 3, E1 = 4, F1 = 5, G1 = 6, H1 = 7,
    A2 = 8, B2 = 9, C2 = 10, D2 = 11, E2 = 12, F2 = 13, G2 = 14, H2 = 15,
    A3 = 16, B3 = 17, C3 = 18, D3 = 19, E3 = 20, F3 = 21, G3 = 22, H3 = 23,
    A4 = 24, B4 = 25, C4 = 26, D4 = 27, E4 = 28, F4 = 29, G4 = 30, H4 = 31,
    A5 = 32, B5 = 33, C5 = 34, D5 = 35, E5 = 36, F5 = 37, G5 = 38, H5 = 39,
    A6 = 40, B6 = 41, C6 = 42, D6 = 43, E6 = 44, F6 = 45, G6 = 46, H6 = 47,
    A7 = 48, B7 = 49, C7 = 50, D7 = 51, E7 = 52, F7 = 53, G7 = 54, H7 = 55,
    A8 = 56, B8 = 57, C8 = 58, D8 = 59, E8 = 60, F8 = 61, G8 = 62, H8 = 63,
}

impl Square {
    /// `file` and `rank` in 0..8.
    #[inline(always)]
    pub const fn new(file: u8, rank: u8) -> Square {
        debug_assert!(file < 8 && rank < 8);
        Square(rank * 8 + file)
    }

    /// `i` in 0..64.
    #[inline(always)]
    pub const fn from_index(i: usize) -> Square {
        debug_assert!(i < 64);
        Square(i as u8)
    }

    #[inline(always)]
    pub const fn idx(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    pub const fn raw(self) -> u8 {
        self.0
    }

    #[inline(always)]
    pub const fn file(self) -> u8 {
        self.0 & 7
    }

    #[inline(always)]
    pub const fn rank(self) -> u8 {
        self.0 >> 3
    }

    #[inline(always)]
    pub const fn bb(self) -> Bitboard {
        1u64 << self.0
    }

    /// Mirror top to bottom: a1 <-> a8 (index ^ 56). Used for colour flips.
    #[inline(always)]
    pub const fn flip_rank(self) -> Square {
        Square(self.0 ^ 56)
    }

    /// Mirror left to right: a1 <-> h1 (index ^ 7).
    #[inline(always)]
    pub const fn flip_file(self) -> Square {
        Square(self.0 ^ 7)
    }

    /// The square as seen from `c`'s side: unchanged for White, `flip_rank` for Black.
    #[inline(always)]
    pub const fn relative(self, c: Color) -> Square {
        match c {
            Color::White => self,
            Color::Black => self.flip_rank(),
        }
    }

    /// The square `df` files and `dr` ranks away, or None if off the board.
    #[inline]
    pub const fn try_offset(self, df: i8, dr: i8) -> Option<Square> {
        let f = self.file() as i8 + df;
        let r = self.rank() as i8 + dr;
        if f >= 0 && f < 8 && r >= 0 && r < 8 {
            Some(Square::new(f as u8, r as u8))
        } else {
            None
        }
    }

    /// Parse "e4". Returns None for anything else.
    pub fn parse(s: &str) -> Option<Square> {
        let b = s.as_bytes();
        if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
            return None;
        }
        Some(Square::new(b[0] - b'a', b[1] - b'1'))
    }

    /// All 64 squares, a1 first.
    pub fn all() -> impl Iterator<Item = Square> {
        (0u8..64).map(Square)
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}{}", (b'a' + self.file()) as char, (b'1' + self.rank()) as char)
    }
}

impl fmt::Debug for Square {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

// ------------------------------------------------------------------------------------
// Bitboard: bit i set <=> square i (same numbering as Square).
// ------------------------------------------------------------------------------------

pub type Bitboard = u64;

pub const FILE_A: Bitboard = 0x0101_0101_0101_0101;
pub const FILE_B: Bitboard = FILE_A << 1;
pub const FILE_C: Bitboard = FILE_A << 2;
pub const FILE_D: Bitboard = FILE_A << 3;
pub const FILE_E: Bitboard = FILE_A << 4;
pub const FILE_F: Bitboard = FILE_A << 5;
pub const FILE_G: Bitboard = FILE_A << 6;
pub const FILE_H: Bitboard = FILE_A << 7;
pub const RANK_1: Bitboard = 0xFF;
pub const RANK_2: Bitboard = RANK_1 << 8;
pub const RANK_3: Bitboard = RANK_1 << 16;
pub const RANK_4: Bitboard = RANK_1 << 24;
pub const RANK_5: Bitboard = RANK_1 << 32;
pub const RANK_6: Bitboard = RANK_1 << 40;
pub const RANK_7: Bitboard = RANK_1 << 48;
pub const RANK_8: Bitboard = RANK_1 << 56;
pub const FILES: [Bitboard; 8] = [FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H];
pub const RANKS: [Bitboard; 8] = [RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8];

/// Lowest set square. `bb` must be non-zero.
#[inline(always)]
pub fn lsb(bb: Bitboard) -> Square {
    debug_assert!(bb != 0);
    Square(bb.trailing_zeros() as u8)
}

/// Highest set square. `bb` must be non-zero.
#[inline(always)]
pub fn msb(bb: Bitboard) -> Square {
    debug_assert!(bb != 0);
    Square(63 - bb.leading_zeros() as u8)
}

/// Remove and return the lowest set square. `bb` must be non-zero.
#[inline(always)]
pub fn pop_lsb(bb: &mut Bitboard) -> Square {
    let s = lsb(*bb);
    *bb &= *bb - 1;
    s
}

#[inline(always)]
pub fn popcount(bb: Bitboard) -> u32 {
    bb.count_ones()
}

#[inline(always)]
pub fn more_than_one(bb: Bitboard) -> bool {
    bb & bb.wrapping_sub(1) != 0
}

/// Iterate over the set squares, lowest first: `for sq in squares(bb) { ... }`.
#[inline(always)]
pub fn squares(bb: Bitboard) -> SquareIter {
    SquareIter(bb)
}

pub struct SquareIter(Bitboard);

impl Iterator for SquareIter {
    type Item = Square;
    #[inline(always)]
    fn next(&mut self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            Some(pop_lsb(&mut self.0))
        }
    }
}

// ------------------------------------------------------------------------------------
// Castling rights: 4 bits. K = 1, Q = 2, k = 4, q = 8. Standard chess only (no Chess960).
// ------------------------------------------------------------------------------------

#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
pub struct CastlingRights(pub u8);

impl CastlingRights {
    pub const NONE: CastlingRights = CastlingRights(0);
    pub const WHITE_KING: u8 = 1;
    pub const WHITE_QUEEN: u8 = 2;
    pub const BLACK_KING: u8 = 4;
    pub const BLACK_QUEEN: u8 = 8;
    pub const ALL: CastlingRights = CastlingRights(15);

    #[inline(always)]
    pub const fn idx(self) -> usize {
        self.0 as usize
    }

    /// True if every bit of `bits` is set.
    #[inline(always)]
    pub const fn has(self, bits: u8) -> bool {
        self.0 & bits == bits
    }

    #[inline(always)]
    pub const fn remove(self, bits: u8) -> CastlingRights {
        CastlingRights(self.0 & !bits)
    }

    /// The same rights with colours swapped (K <-> k, Q <-> q).
    #[inline(always)]
    pub const fn flip(self) -> CastlingRights {
        CastlingRights(((self.0 & 3) << 2) | ((self.0 >> 2) & 3))
    }
}

impl fmt::Display for CastlingRights {
    /// FEN field: "KQkq", a subset of it, or "-".
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.0 == 0 {
            return write!(f, "-");
        }
        for (bit, ch) in [(1, 'K'), (2, 'Q'), (4, 'k'), (8, 'q')] {
            if self.0 & bit != 0 {
                write!(f, "{ch}")?;
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------
// Move: 16 bits.
//   bits 0..6   from square
//   bits 6..12  to square (for castling: the king's destination, g1/c1/g8/c8)
//   bits 12..16 flag:
//      0 quiet             4 capture            8 promo N    12 capture + promo N
//      1 double pawn push  5 en passant         9 promo B    13 capture + promo B
//      2 castle king side  6 (unused)          10 promo R    14 capture + promo R
//      3 castle queen side 7 (unused)          11 promo Q    15 capture + promo Q
//   flag bit 2 (value 4) = capture, flag bit 3 (value 8) = promotion,
//   promotion piece = Knight + (flag & 3).
// Move::NONE (0, "a1a1") is "no move". Move::NULL (65, "b1b1") marks a null move in
// search stacks. Neither is ever a legal move.
// ------------------------------------------------------------------------------------

#[derive(Copy, Clone, PartialEq, Eq, Hash, Default)]
pub struct Move(u16);

impl Move {
    pub const NONE: Move = Move(0);
    pub const NULL: Move = Move(65);

    pub const QUIET: u16 = 0;
    pub const DOUBLE_PUSH: u16 = 1;
    pub const CASTLE_KING: u16 = 2;
    pub const CASTLE_QUEEN: u16 = 3;
    pub const CAPTURE: u16 = 4;
    pub const EN_PASSANT: u16 = 5;
    pub const PROMO_KNIGHT: u16 = 8;
    pub const PROMO_BISHOP: u16 = 9;
    pub const PROMO_ROOK: u16 = 10;
    pub const PROMO_QUEEN: u16 = 11;
    pub const PROMO_CAPTURE_KNIGHT: u16 = 12;
    pub const PROMO_CAPTURE_BISHOP: u16 = 13;
    pub const PROMO_CAPTURE_ROOK: u16 = 14;
    pub const PROMO_CAPTURE_QUEEN: u16 = 15;

    #[inline(always)]
    pub const fn new(from: Square, to: Square, flag: u16) -> Move {
        debug_assert!(flag < 16);
        Move(from.0 as u16 | (to.0 as u16) << 6 | flag << 12)
    }

    /// Any u16 is accepted (e.g. from the TT); check legality before playing it.
    #[inline(always)]
    pub const fn from_raw(raw: u16) -> Move {
        Move(raw)
    }

    #[inline(always)]
    pub const fn raw(self) -> u16 {
        self.0
    }

    #[inline(always)]
    pub const fn from(self) -> Square {
        Square((self.0 & 63) as u8)
    }

    #[inline(always)]
    pub const fn to(self) -> Square {
        Square(((self.0 >> 6) & 63) as u8)
    }

    #[inline(always)]
    pub const fn flag(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn is_some(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        self.flag() & Move::CAPTURE != 0
    }

    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        self.flag() & 8 != 0
    }

    #[inline(always)]
    pub const fn promotion(self) -> Option<PieceType> {
        if self.is_promotion() {
            Some(PieceType::ALL[1 + (self.flag() & 3) as usize])
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn is_castle(self) -> bool {
        self.flag() == Move::CASTLE_KING || self.flag() == Move::CASTLE_QUEEN
    }

    #[inline(always)]
    pub const fn is_en_passant(self) -> bool {
        self.flag() == Move::EN_PASSANT
    }

    #[inline(always)]
    pub const fn is_double_push(self) -> bool {
        self.flag() == Move::DOUBLE_PUSH
    }

    /// Captures (including en passant and capture-promotions) and queen promotions.
    /// This is exactly the set that movegen's `GenKind::Noisy` produces.
    #[inline(always)]
    pub const fn is_noisy(self) -> bool {
        self.is_capture() || self.flag() == Move::PROMO_QUEEN
    }

    /// UCI text: "e2e4", "e7e8q", castling as the king's move "e1g1". NONE and NULL print "0000".
    pub fn to_uci(self) -> String {
        self.to_string()
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if *self == Move::NONE || *self == Move::NULL {
            return write!(f, "0000");
        }
        write!(f, "{}{}", self.from(), self.to())?;
        if let Some(pt) = self.promotion() {
            write!(f, "{}", pt.to_char())?;
        }
        Ok(())
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}[{}]", self, self.flag())
    }
}

// ------------------------------------------------------------------------------------
// Scores, depth, bounds
// ------------------------------------------------------------------------------------

/// A score in centipawn-like units from the side to move's point of view.
pub type Value = i32;
/// Search depth in plies. Negative inside quiescence.
pub type Depth = i32;

/// Longest line the search may reach (ply index bound for stacks and tables).
pub const MAX_PLY: usize = 200;

pub const VALUE_ZERO: Value = 0;
pub const VALUE_DRAW: Value = 0;
pub const VALUE_MATE: Value = 32000;
pub const VALUE_INFINITE: Value = 32001;
/// "No value", e.g. a TT entry without a static eval. Fits in i16.
pub const VALUE_NONE: Value = 32002;
/// Scores at or above this are "mate in N plies" with N <= MAX_PLY.
pub const VALUE_MATE_IN_MAX_PLY: Value = VALUE_MATE - MAX_PLY as Value;
/// A tablebase win at the root; reduced by one per ply like mate scores.
pub const VALUE_TB_WIN: Value = VALUE_MATE_IN_MAX_PLY - 1;
pub const VALUE_TB_WIN_IN_MAX_PLY: Value = VALUE_TB_WIN - MAX_PLY as Value;
/// Static evaluations are clamped to [-VALUE_EVAL_MAX, VALUE_EVAL_MAX].
pub const VALUE_EVAL_MAX: Value = VALUE_TB_WIN_IN_MAX_PLY - 1;

/// Score for giving mate `ply` plies from the root.
#[inline(always)]
pub const fn mate_in(ply: usize) -> Value {
    VALUE_MATE - ply as Value
}

/// Score for being mated `ply` plies from the root.
#[inline(always)]
pub const fn mated_in(ply: usize) -> Value {
    -VALUE_MATE + ply as Value
}

/// A real mate score (not NONE/INFINITE).
#[inline(always)]
pub const fn is_mate_score(v: Value) -> bool {
    v.abs() >= VALUE_MATE_IN_MAX_PLY && v.abs() <= VALUE_MATE
}

/// A mate or tablebase score: not an evaluation.
#[inline(always)]
pub const fn is_decisive(v: Value) -> bool {
    v.abs() >= VALUE_TB_WIN_IN_MAX_PLY && v.abs() <= VALUE_MATE
}

/// Bound type of a search score. Values are the TT encoding (2 bits).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u8)]
pub enum Bound {
    #[default]
    None = 0,
    /// Score is an upper bound (fail low: score <= alpha).
    Upper = 1,
    /// Score is a lower bound (fail high: score >= beta).
    Lower = 2,
    Exact = 3,
}

impl Bound {
    #[inline(always)]
    pub const fn from_bits(b: u8) -> Bound {
        match b & 3 {
            1 => Bound::Upper,
            2 => Bound::Lower,
            3 => Bound::Exact,
            _ => Bound::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_encoding_roundtrip() {
        let m = Move::new(Square::E7, Square::E8, Move::PROMO_CAPTURE_QUEEN);
        assert_eq!(m.from(), Square::E7);
        assert_eq!(m.to(), Square::E8);
        assert!(m.is_capture() && m.is_promotion() && m.is_noisy());
        assert_eq!(m.promotion(), Some(PieceType::Queen));
        assert_eq!(m.to_uci(), "e7e8q");
        assert_eq!(Move::NONE.to_uci(), "0000");
        assert!(!Move::new(Square::A7, Square::A8, Move::PROMO_KNIGHT).is_noisy());
        assert!(Move::new(Square::E5, Square::D6, Move::EN_PASSANT).is_capture());
        assert!(Move::new(Square::E1, Square::G1, Move::CASTLE_KING).is_castle());
    }

    #[test]
    fn square_and_piece_basics() {
        assert_eq!(Square::parse("e4"), Some(Square::E4));
        assert_eq!(Square::E4.to_string(), "e4");
        assert_eq!(Square::A1.flip_rank(), Square::A8);
        assert_eq!(Square::H1.relative(Color::Black), Square::H8);
        assert_eq!(Piece::new(Color::Black, PieceType::Queen), Piece::BlackQueen);
        assert_eq!(Piece::BlackQueen.to_char(), 'q');
        assert_eq!(Piece::from_char('N'), Some(Piece::WhiteKnight));
        assert_eq!(Piece::WhiteKing.flip_color(), Piece::BlackKing);
        assert_eq!(std::mem::size_of::<Option<Piece>>(), 1);
        assert_eq!(CastlingRights(0b0110).flip(), CastlingRights(0b1001));
        assert_eq!(CastlingRights::ALL.to_string(), "KQkq");
        let v: Vec<Square> = squares(Square::A1.bb() | Square::H8.bb()).collect();
        assert_eq!(v, vec![Square::A1, Square::H8]);
    }
}
