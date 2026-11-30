use std::sync::OnceLock;

pub struct ZobristKeys {
    pub pieces: [[u64; 64]; 12],
    pub side: u64,
    pub castling: [u64; 16],
    pub ep: [u64; 8],
}

static ZOBRIST: OnceLock<ZobristKeys> = OnceLock::new();

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

pub fn zobrist() -> &'static ZobristKeys {
    ZOBRIST.get_or_init(|| {
        let mut rng = SplitMix64(0x4F42_4C49_5649_4F4E); // "OBLIVION"
        let mut pieces = [[0u64; 64]; 12];
        for p in &mut pieces {
            for sq in p.iter_mut() {
                *sq = rng.next();
            }
        }
        let side = rng.next();
        let mut castling = [0u64; 16];
        for c in &mut castling {
            *c = rng.next();
        }
        let mut ep = [0u64; 8];
        for e in &mut ep {
            *e = rng.next();
        }
        ZobristKeys {
            pieces,
            side,
            castling,
            ep,
        }
    })
}
