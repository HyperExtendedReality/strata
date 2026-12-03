//! Per-list-kind GPU timing meter (`cardmeter.rs`).
//!
//! Aggregates GPU execution time by command-list kind (graphics, async compute,
//! copy/card-pull, raytracing, present) for per-frame telemetry.

use std::collections::HashMap;

/// Category of GPU command list measured by `CardMeter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CommandListKind {
    Graphics,
    AsyncCompute,
    CopyCardPull,
    Raytracing,
    Present,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ListKindTiming {
    pub submissions: u64,
    pub total_us: u64,
    pub max_us: u64,
}

impl ListKindTiming {
    pub fn avg_us(&self) -> f64 {
        if self.submissions == 0 {
            0.0
        } else {
            self.total_us as f64 / self.submissions as f64
        }
    }
}

/// Per-list-kind GPU timing accumulator.
#[derive(Debug, Default)]
pub struct CardMeter {
    stats: HashMap<CommandListKind, ListKindTiming>,
}

impl CardMeter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, kind: CommandListKind, duration_us: u64) {
        let entry = self.stats.entry(kind).or_default();
        entry.submissions += 1;
        entry.total_us = entry.total_us.saturating_add(duration_us);
        entry.max_us = entry.max_us.max(duration_us);
    }

    pub fn get(&self, kind: CommandListKind) -> ListKindTiming {
        self.stats.get(&kind).copied().unwrap_or_default()
    }

    pub fn reset(&mut self) {
        self.stats.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_per_list_kind_gpu_timings() {
        let mut meter = CardMeter::new();
        meter.record(CommandListKind::Graphics, 4000);
        meter.record(CommandListKind::Graphics, 6000);
        meter.record(CommandListKind::AsyncCompute, 1200);

        let gfx = meter.get(CommandListKind::Graphics);
        assert_eq!(gfx.submissions, 2);
        assert_eq!(gfx.max_us, 6000);
        assert!((gfx.avg_us() - 5000.0).abs() < 1e-6);
    }
}
