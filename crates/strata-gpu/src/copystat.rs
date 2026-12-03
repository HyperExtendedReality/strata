//! Copy-vs-sift breakdown telemetry for host-to-GPU transfers.
//!
//! Distinguishes raw bulk copies (`copy`) from dirty-page/subrange sifting
//! (`sift`) so bottlenecks in write-watch scanning vs memcpy/DMA are visible.

/// Per-frame copy vs sift timing and byte counters.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CopySiftFrame {
    pub copy_calls: u32,
    pub copy_bytes: u64,
    pub copy_us: u64,
    pub sift_calls: u32,
    pub sift_pages_scanned: u64,
    pub sift_pages_dirty: u64,
    pub sift_us: u64,
}

impl CopySiftFrame {
    /// Fraction of transfer time spent in sifting (0.0..=1.0).
    pub fn sift_time_ratio(&self) -> f64 {
        let total = self.copy_us.saturating_add(self.sift_us);
        if total == 0 {
            0.0
        } else {
            self.sift_us as f64 / total as f64
        }
    }

    /// Fraction of scanned pages that were actually dirty (0.0..=1.0).
    pub fn dirty_hit_ratio(&self) -> f64 {
        if self.sift_pages_scanned == 0 {
            0.0
        } else {
            self.sift_pages_dirty as f64 / self.sift_pages_scanned as f64
        }
    }

    pub fn format_line(&self, frame_index: u64) -> String {
        format!(
            "copystat frame={} copy={} ({:.2} MiB, {} us) sift={} ({}/{} pages {:.1}%, {} us, sift_share={:.1}%)",
            frame_index,
            self.copy_calls,
            self.copy_bytes as f64 / (1024.0 * 1024.0),
            self.copy_us,
            self.sift_calls,
            self.sift_pages_dirty,
            self.sift_pages_scanned,
            self.dirty_hit_ratio() * 100.0,
            self.sift_us,
            self.sift_time_ratio() * 100.0,
        )
    }
}

/// Accumulator for copy-vs-sift telemetry.
#[derive(Debug, Default)]
pub struct CopyStatTracker {
    current: CopySiftFrame,
    cumulative_copy_bytes: u64,
    cumulative_copy_us: u64,
    cumulative_sift_us: u64,
}

impl CopyStatTracker {
    pub fn record_copy(&mut self, bytes: u64, elapsed_us: u64) {
        self.current.copy_calls = self.current.copy_calls.saturating_add(1);
        self.current.copy_bytes = self.current.copy_bytes.saturating_add(bytes);
        self.current.copy_us = self.current.copy_us.saturating_add(elapsed_us);
        self.cumulative_copy_bytes = self.cumulative_copy_bytes.saturating_add(bytes);
        self.cumulative_copy_us = self.cumulative_copy_us.saturating_add(elapsed_us);
    }

    pub fn record_sift(&mut self, pages_scanned: u64, pages_dirty: u64, elapsed_us: u64) {
        self.current.sift_calls = self.current.sift_calls.saturating_add(1);
        self.current.sift_pages_scanned = self
            .current
            .sift_pages_scanned
            .saturating_add(pages_scanned);
        self.current.sift_pages_dirty = self.current.sift_pages_dirty.saturating_add(pages_dirty);
        self.current.sift_us = self.current.sift_us.saturating_add(elapsed_us);
        self.cumulative_sift_us = self.cumulative_sift_us.saturating_add(elapsed_us);
    }

    pub fn take_frame(&mut self) -> CopySiftFrame {
        std::mem::take(&mut self.current)
    }

    pub fn cumulative_totals(&self) -> (u64, u64, u64) {
        (
            self.cumulative_copy_bytes,
            self.cumulative_copy_us,
            self.cumulative_sift_us,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_copy_vs_sift_ratios() {
        let mut tracker = CopyStatTracker::default();
        tracker.record_copy(4 * 1024 * 1024, 600);
        tracker.record_sift(1000, 250, 400);
        let frame = tracker.take_frame();
        assert!((frame.sift_time_ratio() - 0.4).abs() < 1e-6);
        assert!((frame.dirty_hit_ratio() - 0.25).abs() < 1e-6);
        let line = frame.format_line(10);
        assert!(line.contains("frame=10"));
        assert!(line.contains("sift_share=40.0%"));
        assert_eq!(tracker.cumulative_totals(), (4 * 1024 * 1024, 600, 400));
    }
}
