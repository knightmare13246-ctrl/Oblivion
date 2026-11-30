use crate::bitboard::Bitboard;
use crate::eval::pst::TaperedScore;

const PAWN_HASH_SIZE: usize = 16_384;

#[derive(Copy, Clone, Default)]
pub struct PawnEntry {
    pub key: u64,
    pub score: TaperedScore,
    pub passed: [Bitboard; 2],
}

pub struct PawnHashTable {
    entries: Vec<PawnEntry>,
}

impl Default for PawnHashTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PawnHashTable {
    pub fn new() -> Self {
        PawnHashTable {
            entries: vec![PawnEntry::default(); PAWN_HASH_SIZE],
        }
    }

    pub fn clear(&mut self) {
        self.entries.fill(PawnEntry::default());
    }

    #[inline(always)]
    pub fn probe(&self, key: u64) -> Option<&PawnEntry> {
        let idx = (key as usize) & (PAWN_HASH_SIZE - 1);
        let e = &self.entries[idx];
        if e.key == key && key != 0 {
            Some(e)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn store(&mut self, entry: PawnEntry) {
        let idx = (entry.key as usize) & (PAWN_HASH_SIZE - 1);
        self.entries[idx] = entry;
    }
}
