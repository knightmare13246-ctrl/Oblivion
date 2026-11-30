use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::types::{MATE_THRESHOLD, Move};

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[repr(u8)]
pub enum Bound {
    None = 0,
    Upper = 1,
    Lower = 2,
    Exact = 3,
}

#[derive(Copy, Clone, Default)]
pub struct TTEntry {
    pub best_move: Move,
    pub score: i16,
    pub static_eval: i16,
    pub depth: u8,
    pub bound_age: u8,
}

impl TTEntry {
    #[inline(always)]
    pub fn bound(self) -> Bound {
        match self.bound_age & 0x03 {
            1 => Bound::Upper,
            2 => Bound::Lower,
            3 => Bound::Exact,
            _ => Bound::None,
        }
    }

    #[inline(always)]
    fn pack(self) -> u64 {
        (self.best_move.0 as u64)
            | ((self.score as u16 as u64) << 16)
            | ((self.static_eval as u16 as u64) << 32)
            | ((self.depth as u64) << 48)
            | ((self.bound_age as u64) << 56)
    }

    #[inline(always)]
    fn unpack(data: u64) -> Self {
        TTEntry {
            best_move: Move(data as u16),
            score: ((data >> 16) as u16) as i16,
            static_eval: ((data >> 32) as u16) as i16,
            depth: (data >> 48) as u8,
            bound_age: (data >> 56) as u8,
        }
    }
}

struct AtomicTTSlot {
    data: AtomicU64,
    key: AtomicU64,
}

impl Default for AtomicTTSlot {
    fn default() -> Self {
        AtomicTTSlot {
            data: AtomicU64::new(0),
            key: AtomicU64::new(0),
        }
    }
}

#[derive(Default)]
struct AtomicTTBucket {
    slots: [AtomicTTSlot; 2],
}

pub struct TranspositionTable {
    entries: Vec<AtomicTTBucket>,
    age: AtomicU8,
}

impl TranspositionTable {
    pub fn new(size_mb: usize) -> Self {
        let mut tt = TranspositionTable {
            entries: Vec::new(),
            age: AtomicU8::new(0),
        };
        tt.resize(size_mb);
        tt
    }

    pub fn resize(&mut self, size_mb: usize) {
        let bytes = size_mb.max(1) * 1024 * 1024;
        let count = (bytes / std::mem::size_of::<AtomicTTBucket>()).max(1024);
        self.entries = (0..count).map(|_| AtomicTTBucket::default()).collect();
    }

    pub fn clear(&self) {
        for b in &self.entries {
            for s in &b.slots {
                s.data.store(0, Ordering::Relaxed);
                s.key.store(0, Ordering::Relaxed);
            }
        }
        self.age.store(0, Ordering::Relaxed);
    }

    pub fn new_search(&self) {
        let cur = self.age.load(Ordering::Relaxed);
        self.age.store((cur.wrapping_add(1)) & 0x3F, Ordering::Relaxed);
    }

    #[inline(always)]
    fn index(&self, key: u64) -> usize {
        ((key as u128 * self.entries.len() as u128) >> 64) as usize
    }

    #[inline(always)]
    pub fn probe(&self, key: u64) -> Option<TTEntry> {
        let b = &self.entries[self.index(key)];
        for s in &b.slots {
            let data = s.data.load(Ordering::Relaxed);
            let stored_key = s.key.load(Ordering::Relaxed);
            if (stored_key ^ data) == key {
                let entry = TTEntry::unpack(data);
                if entry.bound() != Bound::None {
                    return Some(entry);
                }
            }
        }
        None
    }

    #[inline(always)]
    pub fn store(
        &self,
        key: u64,
        best_move: Move,
        score: i16,
        static_eval: i16,
        depth: u8,
        bound: Bound,
    ) {
        let idx = self.index(key);
        let b = &self.entries[idx];
        let cur_age = self.age.load(Ordering::Relaxed);

        let mut target_idx = 0usize;
        let mut best_replace_score = i32::MAX;
        let mut same_key = false;
        let mut existing_best_move = Move::NONE;

        for (i, s) in b.slots.iter().enumerate() {
            let old_data = s.data.load(Ordering::Relaxed);
            let old_key = s.key.load(Ordering::Relaxed);
            let existing = TTEntry::unpack(old_data);
            if (old_key ^ old_data) == key {
                same_key = true;
                existing_best_move = existing.best_move;
                target_idx = i;
                let existing_age = existing.bound_age >> 2;
                let replace = existing_age != cur_age
                    || bound == Bound::Exact
                    || depth as i32 + 2 >= existing.depth as i32;
                if !replace {
                    return;
                }
                break;
            }
            let existing_age = existing.bound_age >> 2;
            let age_penalty = if existing_age != cur_age { 16 } else { 0 };
            let r_score = if existing.bound() == Bound::None {
                -1000
            } else {
                existing.depth as i32 - age_penalty
            };
            if r_score < best_replace_score {
                best_replace_score = r_score;
                target_idx = i;
            }
        }

        let kept_move = if best_move.is_none() && same_key {
            existing_best_move
        } else {
            best_move
        };
        let new_entry = TTEntry {
            best_move: kept_move,
            score,
            static_eval,
            depth,
            bound_age: (bound as u8) | (cur_age << 2),
        };
        let packed = new_entry.pack();
        let slot = &b.slots[target_idx];
        slot.data.store(packed, Ordering::Relaxed);
        slot.key.store(key ^ packed, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn score_to_tt(score: i32, ply: usize) -> i16 {
    if score >= MATE_THRESHOLD {
        (score + ply as i32) as i16
    } else if score <= -MATE_THRESHOLD {
        (score - ply as i32) as i16
    } else {
        score as i16
    }
}

#[inline(always)]
pub fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_THRESHOLD {
        score - ply as i32
    } else if score <= -MATE_THRESHOLD {
        score + ply as i32
    } else {
        score
    }
}
