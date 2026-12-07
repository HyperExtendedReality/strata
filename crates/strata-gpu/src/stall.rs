//! Frame-stall attribution (`stall.rs`).
//!
//! Classifies CPU/GPU stalls exceeding a configurable hitch threshold into
//! actionable buckets (shader compile, write-watch, VRAM eviction, present wait,
//! descriptor sync).

use std::collections::HashMap;

/// Root-cause category for a frame stall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StallReason {
    ShaderCompile,
    WriteWatchScan,
    VramEviction,
    PresentWait,
    DescriptorSync,
    FenceWait,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StallRecord {
    pub frame_index: u64,
    pub reason: StallReason,
    pub duration_us: u64,
}

/// Frame-stall attribution tracker.
#[derive(Debug)]
pub struct StallAttributor {
    pub threshold_us: u64,
    totals_by_reason: HashMap<StallReason, u64>,
    worst: Option<StallRecord>,
    pub stall_count: u64,
}

impl Default for StallAttributor {
    fn default() -> Self {
        Self::new(8_000) // 8 ms default hitch threshold
    }
}

impl StallAttributor {
    pub fn new(threshold_us: u64) -> Self {
        Self {
            threshold_us,
            totals_by_reason: HashMap::new(),
            worst: None,
            stall_count: 0,
        }
    }

    pub fn observe(&mut self, frame_index: u64, reason: StallReason, duration_us: u64) -> bool {
        if duration_us < self.threshold_us {
            return false;
        }
        self.stall_count += 1;
        *self.totals_by_reason.entry(reason).or_insert(0) += duration_us;
        if self.worst.is_none_or(|w| duration_us > w.duration_us) {
            self.worst = Some(StallRecord {
                frame_index,
                reason,
                duration_us,
            });
        }
        true
    }

    pub fn total_us(&self, reason: StallReason) -> u64 {
        self.totals_by_reason.get(&reason).copied().unwrap_or(0)
    }

    pub fn worst_stall(&self) -> Option<StallRecord> {
        self.worst
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attributes_stalls_above_threshold_and_tracks_worst() {
        let mut attr = StallAttributor::new(5_000);
        assert!(!attr.observe(1, StallReason::FenceWait, 2_000));
        assert!(attr.observe(2, StallReason::ShaderCompile, 12_000));
        assert!(attr.observe(3, StallReason::VramEviction, 25_000));
        assert_eq!(attr.stall_count, 2);
        assert_eq!(attr.total_us(StallReason::ShaderCompile), 12_000);
        assert_eq!(
            attr.worst_stall().unwrap().reason,
            StallReason::VramEviction
        );
    }
}
