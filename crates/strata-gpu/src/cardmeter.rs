//! Per-list-kind GPU timing meter (`cardmeter.rs`).
//!
//! Aggregates GPU execution time by command-list kind (graphics, async compute,
//! copy/card-pull, raytracing, present) for per-frame telemetry.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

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

// ============================================================================
// Optional Zero-Wait Frame-Wait / Submit Latency Breakdown (`AFTER_PRESENT[48]`
// + Fence Signal-to-Reached Latency)
// ============================================================================

/// Number of 1 ms histogram buckets tracking submit/execute arrival time since last present.
pub const AFTER_PRESENT_BUCKETS: usize = 48;

/// Whether optional frame-wait/submit latency breakdown is enabled (`STRATA_FRAME_WAITS=1`).
pub fn frame_waits_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    get("STRATA_FRAME_WAITS")
        .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
}

pub fn frame_waits_enabled() -> bool {
    frame_waits_enabled_from(|k| crate::envx::var(k).ok())
}

/// Immutable snapshot of [`FrameWaitBreakdown`] counters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameWaitSnapshot {
    /// Histogram of draw/execute submissions bucketed by `ms` since last present (`0..47`, `47` = `>=47 ms`).
    pub after_present: [u64; AFTER_PRESENT_BUCKETS],
    /// Number of observed fence signal-to-reached latency samples.
    pub fence_samples: u64,
    /// Cumulative fence signal-to-reached latency in microseconds.
    pub fence_total_us: u64,
    /// Maximum fence signal-to-reached latency in microseconds.
    pub fence_max_us: u64,
}

impl FrameWaitSnapshot {
    pub fn fence_avg_us(&self) -> f64 {
        if self.fence_samples == 0 {
            0.0
        } else {
            self.fence_total_us as f64 / self.fence_samples as f64
        }
    }

    pub fn total_submits(&self) -> u64 {
        self.after_present.iter().sum()
    }
}

/// Lock-free, zero-wait diagnostic histogram of submit timestamps after present
/// (`AFTER_PRESENT[48]`) and fence signal-to-reached latency. Does not alter
/// submission semantics and incurs zero overhead when disabled.
#[derive(Debug)]
pub struct FrameWaitBreakdown {
    enabled: bool,
    last_present_us: AtomicU64,
    after_present: [AtomicU64; AFTER_PRESENT_BUCKETS],
    fence_samples: AtomicU64,
    fence_total_us: AtomicU64,
    fence_max_us: AtomicU64,
}

impl Default for FrameWaitBreakdown {
    fn default() -> Self {
        Self::new(false)
    }
}

impl FrameWaitBreakdown {
    pub fn from_env() -> Self {
        Self::new(frame_waits_enabled())
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            last_present_us: AtomicU64::new(0),
            after_present: std::array::from_fn(|_| AtomicU64::new(0)),
            fence_samples: AtomicU64::new(0),
            fence_total_us: AtomicU64::new(0),
            fence_max_us: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Marks the timestamp (in microseconds) of a completed present.
    #[inline]
    pub fn record_present(&self, now_us: u64) {
        if !self.enabled {
            return;
        }
        self.last_present_us.store(now_us, Ordering::Relaxed);
    }

    /// Records a draw/execute submission timestamp (in microseconds) into
    /// `AFTER_PRESENT[48]` by whole milliseconds elapsed since the last present.
    #[inline]
    pub fn record_submit_after_present(&self, now_us: u64) {
        if !self.enabled {
            return;
        }
        let prev = self.last_present_us.load(Ordering::Relaxed);
        let delta_ms = now_us.saturating_sub(prev) / 1000;
        let bucket = (delta_ms as usize).min(AFTER_PRESENT_BUCKETS - 1);
        self.after_present[bucket].fetch_add(1, Ordering::Relaxed);
    }

    /// Records the observed latency from GPU fence signal (`signal_us`) to CPU
    /// fence observation (`reached_us`).
    #[inline]
    pub fn record_fence_signal_to_reached(&self, signal_us: u64, reached_us: u64) {
        if !self.enabled {
            return;
        }
        let latency_us = reached_us.saturating_sub(signal_us);
        self.fence_samples.fetch_add(1, Ordering::Relaxed);
        self.fence_total_us.fetch_add(latency_us, Ordering::Relaxed);
        self.fence_max_us.fetch_max(latency_us, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> FrameWaitSnapshot {
        let mut buckets = [0u64; AFTER_PRESENT_BUCKETS];
        for (dst, src) in buckets.iter_mut().zip(self.after_present.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        FrameWaitSnapshot {
            after_present: buckets,
            fence_samples: self.fence_samples.load(Ordering::Relaxed),
            fence_total_us: self.fence_total_us.load(Ordering::Relaxed),
            fence_max_us: self.fence_max_us.load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        for slot in &self.after_present {
            slot.store(0, Ordering::Relaxed);
        }
        self.fence_samples.store(0, Ordering::Relaxed);
        self.fence_total_us.store(0, Ordering::Relaxed);
        self.fence_max_us.store(0, Ordering::Relaxed);
    }

    pub fn format_summary(&self) -> String {
        let snap = self.snapshot();
        format!(
            "framewaits: submits={} fence_n={} fence_avg={:.1}us fence_max={}us",
            snap.total_submits(),
            snap.fence_samples,
            snap.fence_avg_us(),
            snap.fence_max_us,
        )
    }
}

#[cfg(test)]
mod frame_wait_tests {
    use super::*;

    #[test]
    fn buckets_submits_after_present_and_tracks_fence_signal_to_reached() {
        assert!(frame_waits_enabled_from(
            |k| (k == "STRATA_FRAME_WAITS").then(|| "1".into())
        ));
        assert!(!frame_waits_enabled_from(|_| None));

        let fw = FrameWaitBreakdown::new(true);
        fw.record_present(10_000);
        fw.record_submit_after_present(10_500); // 0 ms -> bucket 0
        fw.record_submit_after_present(15_200); // 5 ms -> bucket 5
        fw.record_submit_after_present(80_000); // 70 ms -> clamped to bucket 47
        fw.record_fence_signal_to_reached(20_000, 20_350);
        fw.record_fence_signal_to_reached(30_000, 30_850);

        let snap = fw.snapshot();
        assert_eq!(snap.after_present[0], 1);
        assert_eq!(snap.after_present[5], 1);
        assert_eq!(snap.after_present[47], 1);
        assert_eq!(snap.total_submits(), 3);
        assert_eq!(snap.fence_samples, 2);
        assert_eq!(snap.fence_max_us, 850);
        assert!((snap.fence_avg_us() - 600.0).abs() < 1e-6);

        // Disabled breakdown is a zero-cost no-op.
        let off = FrameWaitBreakdown::new(false);
        off.record_present(10_000);
        off.record_submit_after_present(15_000);
        off.record_fence_signal_to_reached(10_000, 12_000);
        assert_eq!(off.snapshot().total_submits(), 0);
        assert_eq!(off.snapshot().fence_samples, 0);
    }
}
