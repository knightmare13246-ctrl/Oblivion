use std::sync::OnceLock;

use crate::bitboard::Bitboard;
use crate::types::{Color, Square};

#[derive(Copy, Clone, Default)]
struct MagicEntry {
    mask: u64,
    magic: u64,
    shift: u8,
    offset: usize,
}

pub struct AttackTables {
    pawn_attacks: [[Bitboard; 64]; 2],
    knight_attacks: [Bitboard; 64],
    king_attacks: [Bitboard; 64],
    rook_magics: [MagicEntry; 64],
    bishop_magics: [MagicEntry; 64],
    rook_table: Vec<Bitboard>,
    bishop_table: Vec<Bitboard>,
    between: [[Bitboard; 64]; 64],
}

static ATTACKS: OnceLock<AttackTables> = OnceLock::new();

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn sparse_u64(&mut self) -> u64 {
        self.next_u64() & self.next_u64() & self.next_u64()
    }
}

fn rook_mask(sq: usize) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut mask = 0u64;
    for rr in (r + 1)..7 {
        mask |= 1u64 << (rr * 8 + f);
    }
    for rr in 1..r {
        mask |= 1u64 << (rr * 8 + f);
    }
    for ff in (f + 1)..7 {
        mask |= 1u64 << (r * 8 + ff);
    }
    for ff in 1..f {
        mask |= 1u64 << (r * 8 + ff);
    }
    mask
}

fn bishop_mask(sq: usize) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut mask = 0u64;
    for &(dr, df) in &[(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let mut rr = r + dr;
        let mut ff = f + df;
        while rr > 0 && rr < 7 && ff > 0 && ff < 7 {
            mask |= 1u64 << (rr * 8 + ff);
            rr += dr;
            ff += df;
        }
    }
    mask
}

fn sliding_attacks_slow(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> Bitboard {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut att = 0u64;
    for &(dr, df) in dirs {
        let mut rr = r + dr;
        let mut ff = f + df;
        while (0..8).contains(&rr) && (0..8).contains(&ff) {
            let bit = 1u64 << (rr * 8 + ff);
            att |= bit;
            if (occ & bit) != 0 {
                break;
            }
            rr += dr;
            ff += df;
        }
    }
    Bitboard(att)
}

fn find_magic(
    sq: usize,
    is_rook: bool,
    rng: &mut Rng,
    table: &mut Vec<Bitboard>,
) -> MagicEntry {
    let mask = if is_rook { rook_mask(sq) } else { bishop_mask(sq) };
    let bits = mask.count_ones() as u8;
    let shift = 64 - bits;
    let size = 1usize << bits;
    let dirs: &[(i32, i32)] = if is_rook {
        &[(1, 0), (-1, 0), (0, 1), (0, -1)]
    } else {
        &[(1, 1), (1, -1), (-1, 1), (-1, -1)]
    };

    let mut occupancies = Vec::with_capacity(size);
    let mut attacks = Vec::with_capacity(size);
    let mut sub = 0u64;
    loop {
        occupancies.push(sub);
        attacks.push(sliding_attacks_slow(sq, sub, dirs));
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }

    let mut used = vec![Bitboard::EMPTY; size];
    let mut epoch = vec![0u32; size];
    let mut cur_epoch = 0u32;

    loop {
        let magic = rng.sparse_u64();
        if (mask.wrapping_mul(magic) & 0xFF00_0000_0000_0000).count_ones() < 6 {
            continue;
        }
        cur_epoch += 1;
        let mut fail = false;
        for i in 0..size {
            let idx = (occupancies[i].wrapping_mul(magic) >> shift) as usize;
            if epoch[idx] != cur_epoch {
                epoch[idx] = cur_epoch;
                used[idx] = attacks[i];
            } else if used[idx] != attacks[i] {
                fail = true;
                break;
            }
        }
        if !fail {
            let offset = table.len();
            table.extend_from_slice(&used);
            return MagicEntry {
                mask,
                magic,
                shift,
                offset,
            };
        }
    }
}

fn init_tables() -> AttackTables {
    let mut pawn_attacks = [[Bitboard::EMPTY; 64]; 2];
    let mut knight_attacks = [Bitboard::EMPTY; 64];
    let mut king_attacks = [Bitboard::EMPTY; 64];

    for sq in 0..64 {
        let bb = Bitboard(1u64 << sq);
        pawn_attacks[0][sq] = bb.north_east() | bb.north_west();
        pawn_attacks[1][sq] = bb.south_east() | bb.south_west();

        let r = (sq / 8) as i32;
        let f = (sq % 8) as i32;

        let mut kn = 0u64;
        for &(dr, df) in &[
            (2, 1), (2, -1), (-2, 1), (-2, -1),
            (1, 2), (1, -2), (-1, 2), (-1, -2),
        ] {
            let rr = r + dr;
            let ff = f + df;
            if (0..8).contains(&rr) && (0..8).contains(&ff) {
                kn |= 1u64 << (rr * 8 + ff);
            }
        }
        knight_attacks[sq] = Bitboard(kn);

        let mut kg = 0u64;
        for dr in -1..=1 {
            for df in -1..=1 {
                if dr == 0 && df == 0 {
                    continue;
                }
                let rr = r + dr;
                let ff = f + df;
                if (0..8).contains(&rr) && (0..8).contains(&ff) {
                    kg |= 1u64 << (rr * 8 + ff);
                }
            }
        }
        king_attacks[sq] = Bitboard(kg);
    }

    let mut rng = Rng(1070372);
    let mut rook_magics = [MagicEntry::default(); 64];
    let mut bishop_magics = [MagicEntry::default(); 64];
    let mut rook_table = Vec::with_capacity(102400);
    let mut bishop_table = Vec::with_capacity(5248);

    for sq in 0..64 {
        rook_magics[sq] = find_magic(sq, true, &mut rng, &mut rook_table);
        bishop_magics[sq] = find_magic(sq, false, &mut rng, &mut bishop_table);
    }

    let mut between = [[Bitboard::EMPTY; 64]; 64];
    for s1 in 0..64 {
        for s2 in 0..64 {
            if s1 == s2 {
                continue;
            }
            let r1 = (s1 / 8) as i32;
            let f1 = (s1 % 8) as i32;
            let r2 = (s2 / 8) as i32;
            let f2 = (s2 % 8) as i32;
            let dr = (r2 - r1).signum();
            let df = (f2 - f1).signum();
            if r1 == r2 || f1 == f2 || (r2 - r1).abs() == (f2 - f1).abs() {
                let mut rr = r1 + dr;
                let mut ff = f1 + df;
                let mut bb = 0u64;
                while rr != r2 || ff != f2 {
                    bb |= 1u64 << (rr * 8 + ff);
                    rr += dr;
                    ff += df;
                }
                between[s1][s2] = Bitboard(bb);
            }
        }
    }

    AttackTables {
        pawn_attacks,
        knight_attacks,
        king_attacks,
        rook_magics,
        bishop_magics,
        rook_table,
        bishop_table,
        between,
    }
}

#[inline(always)]
pub fn tables() -> &'static AttackTables {
    ATTACKS.get_or_init(init_tables)
}

#[inline(always)]
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    tables().pawn_attacks[color.index()][sq.index()]
}

#[inline(always)]
pub fn knight_attacks(sq: Square) -> Bitboard {
    tables().knight_attacks[sq.index()]
}

#[inline(always)]
pub fn king_attacks(sq: Square) -> Bitboard {
    tables().king_attacks[sq.index()]
}

#[inline(always)]
pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let t = tables();
    let e = t.rook_magics[sq.index()];
    let idx = ((occ.0 & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
    t.rook_table[e.offset + idx]
}

#[inline(always)]
pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let t = tables();
    let e = t.bishop_magics[sq.index()];
    let idx = ((occ.0 & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
    t.bishop_table[e.offset + idx]
}

#[inline(always)]
pub fn queen_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

#[inline(always)]
pub fn between_bb(s1: Square, s2: Square) -> Bitboard {
    tables().between[s1.index()][s2.index()]
}
