use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::types::Color;

#[derive(Clone, Default)]
pub struct SearchLimits {
    pub depth: Option<u8>,
    pub nodes: Option<u64>,
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub movestogo: Option<u32>,
    pub infinite: bool,
}

pub struct TimeManager {
    start: Instant,
    soft_limit_ms: u64,
    hard_limit_ms: u64,
    node_limit: u64,
    stop_flag: Arc<AtomicBool>,
}

impl TimeManager {
    pub fn new(limits: &SearchLimits, stm: Color, stop_flag: Arc<AtomicBool>) -> Self {
        let (soft, hard) = if limits.infinite || (limits.depth.is_some() && limits.movetime.is_none() && limits.wtime.is_none() && limits.btime.is_none()) {
            (u64::MAX, u64::MAX)
        } else if let Some(mt) = limits.movetime {
            let safe = mt.saturating_sub(15).max(1);
            (safe, safe)
        } else {
            let (rem, inc) = match stm {
                Color::White => (limits.wtime.unwrap_or(60_000), limits.winc.unwrap_or(0)),
                Color::Black => (limits.btime.unwrap_or(60_000), limits.binc.unwrap_or(0)),
            };
            let default_mtg = if inc == 0 { 30 } else { 25 };
            let mtg = limits.movestogo.unwrap_or(default_mtg).max(1) as u64;
            let base = rem / mtg + (inc * 3) / 4;
            let hard = (rem / 2).min(base * 5 / 2).saturating_sub(20).max(5);
            let soft = (base * 3 / 5).min(hard).max(5);
            (soft, hard)
        };

        TimeManager {
            start: Instant::now(),
            soft_limit_ms: soft,
            hard_limit_ms: hard,
            node_limit: limits.nodes.unwrap_or(u64::MAX),
            stop_flag,
        }
    }

    #[inline(always)]
    pub fn is_stopped(&self) -> bool {
        self.stop_flag.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    #[inline(always)]
    pub fn check_hard_stop(&self, nodes: u64) -> bool {
        if self.is_stopped() {
            return true;
        }
        if nodes >= self.node_limit || self.elapsed_ms() >= self.hard_limit_ms {
            self.stop_flag.store(true, Ordering::Relaxed);
            return true;
        }
        false
    }

    pub fn can_start_next_depth(&self, stable_count: u32, score_drop: i32) -> bool {
        if self.is_stopped() {
            return false;
        }
        if self.soft_limit_ms == u64::MAX {
            return true;
        }
        let scale = if score_drop >= 35 {
            135
        } else if stable_count >= 4 && score_drop <= 10 {
            75
        } else if stable_count >= 3 {
            85
        } else {
            100
        };
        let target = ((self.soft_limit_ms * scale) / 100).min(self.hard_limit_ms * 85 / 100);
        self.elapsed_ms() < target
    }
}
