//! Zobrist keys: a compile-time table from SplitMix64 seeded with `SEED`, drawn in this
//! order: piece_square[piece][square] (piece 0..12, square 0..64), side (XORed in when Black
//! is to move), castling[1..16] (castling[0] = 0), ep_file[0..8].

pub const SEED: u64 = 0x5EED_C0DE_2026_1205;

pub struct Keys {
    pub piece_square: [[u64; 64]; 12],
    pub side: u64,
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
}

const fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const fn generate() -> Keys {
    let mut keys = Keys { piece_square: [[0; 64]; 12], side: 0, castling: [0; 16], ep_file: [0; 8] };
    let mut state = SEED;
    let mut piece = 0;
    while piece < 12 {
        let mut square = 0;
        while square < 64 {
            keys.piece_square[piece][square] = next(&mut state);
            square += 1;
        }
        piece += 1;
    }
    keys.side = next(&mut state);
    let mut rights = 1;
    while rights < 16 {
        keys.castling[rights] = next(&mut state);
        rights += 1;
    }
    let mut file = 0;
    while file < 8 {
        keys.ep_file[file] = next(&mut state);
        file += 1;
    }
    keys
}

pub static KEYS: Keys = generate();
