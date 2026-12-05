//! Sampled texture/descriptor marks (`STRATA_SAMPLED_MARKS`).
//!
//! Records which texture VAs and descriptor slots were actually sampled in a
//! frame to feed room-weighted eviction and residency diagnostics.

use std::collections::HashMap;

/// Tracks sampled texture marks per frame (`STRATA_SAMPLED_MARKS`).
#[derive(Debug)]
pub struct SampledMarksTracker {
    pub enabled: bool,
    last_sampled_frame: HashMap<u64, u64>,
    sample_hits: HashMap<u64, u64>,
}

impl Default for SampledMarksTracker {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_SAMPLED_MARKS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self::new(enabled)
    }
}

impl SampledMarksTracker {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            last_sampled_frame: HashMap::new(),
            sample_hits: HashMap::new(),
        }
    }

    pub fn mark_sampled(&mut self, resource_va: u64, frame: u64) {
        if !self.enabled {
            return;
        }
        self.last_sampled_frame.insert(resource_va, frame);
        *self.sample_hits.entry(resource_va).or_insert(0) += 1;
    }

    pub fn last_frame(&self, resource_va: u64) -> Option<u64> {
        self.last_sampled_frame.get(&resource_va).copied()
    }

    pub fn hit_count(&self, resource_va: u64) -> u64 {
        self.sample_hits.get(&resource_va).copied().unwrap_or(0)
    }

    /// Return resources not sampled for at least `idle_frames`.
    pub fn cold_resources(&self, current_frame: u64, idle_frames: u64) -> Vec<u64> {
        self.last_sampled_frame
            .iter()
            .filter(|&(_, &f)| current_frame.saturating_sub(f) >= idle_frames)
            .map(|(&va, _)| va)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_sampled_marks_and_finds_cold_resources() {
        let mut marks = SampledMarksTracker::new(true);
        marks.mark_sampled(0x1000, 1);
        marks.mark_sampled(0x2000, 10);
        marks.mark_sampled(0x2000, 11);
        assert_eq!(marks.hit_count(0x2000), 2);
        assert_eq!(marks.cold_resources(12, 5), vec![0x1000]);
    }
}
