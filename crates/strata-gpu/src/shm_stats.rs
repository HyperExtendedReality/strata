//! Zero-alloc cross-process shared-memory stats ring (`512 × 64 u64`, Item 59).

use std::sync::atomic::{AtomicU64, Ordering};

pub const SHM_RING_SLOTS: usize = 512;
pub const SHM_METRIC_WORDS: usize = 64;
pub const SHM_MAGIC: u64 = 0x5354_5241_5441_5348; // "STRATASH"
pub const SHM_VERSION: u64 = 1;

/// Fixed-size zero-alloc metric sample written per frame into the SHM ring.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShmFrameSample {
    pub frame_index: u64,
    pub timestamp_ns: u64,
    pub frame_time_us: u64,
    pub gpu_steps_us: u64,
    pub gpu_prelude_us: u64,
    pub gpu_title_us: u64,
    pub gpu_compare_us: u64,
    pub draw_count: u64,
    pub dispatch_count: u64,
    pub vram_used_bytes: u64,
    pub vram_budget_bytes: u64,
    pub first_mesh_hash: u64,
    pub first_pixel_hash: u64,
    pub reserved: [u64; SHM_METRIC_WORDS - 13],
}

impl Default for ShmFrameSample {
    fn default() -> Self {
        Self {
            frame_index: 0,
            timestamp_ns: 0,
            frame_time_us: 0,
            gpu_steps_us: 0,
            gpu_prelude_us: 0,
            gpu_title_us: 0,
            gpu_compare_us: 0,
            draw_count: 0,
            dispatch_count: 0,
            vram_used_bytes: 0,
            vram_budget_bytes: 0,
            first_mesh_hash: 0,
            first_pixel_hash: 0,
            reserved: [0; SHM_METRIC_WORDS - 13],
        }
    }
}

/// Lock-free `512 × 64 u64` ring buffer suitable for cross-process shared memory.
#[repr(C)]
pub struct ShmStatsRing {
    pub magic: u64,
    pub version: u64,
    pub write_seq: AtomicU64,
    pub slots: [ShmFrameSample; SHM_RING_SLOTS],
}

impl ShmStatsRing {
    pub fn new_boxed() -> Box<Self> {
        let mut ring = Box::new(Self {
            magic: SHM_MAGIC,
            version: SHM_VERSION,
            write_seq: AtomicU64::new(0),
            slots: [ShmFrameSample::default(); SHM_RING_SLOTS],
        });
        ring.magic = SHM_MAGIC;
        ring
    }

    /// Publishes one frame sample without allocating.
    pub fn push(&mut self, sample: ShmFrameSample) {
        let seq = self.write_seq.load(Ordering::Relaxed);
        let idx = (seq as usize) % SHM_RING_SLOTS;
        self.slots[idx] = sample;
        self.write_seq.store(seq.wrapping_add(1), Ordering::Release);
    }

    /// Reads the latest published sample, if any.
    pub fn latest(&self) -> Option<ShmFrameSample> {
        let seq = self.write_seq.load(Ordering::Acquire);
        if seq == 0 {
            return None;
        }
        Some(self.slots[((seq - 1) as usize) % SHM_RING_SLOTS])
    }

    /// Formats the latest sample as a CSV row.
    pub fn latest_csv(&self) -> Option<String> {
        let s = self.latest()?;
        Some(format!(
            "{},{},{},{},{},{},{},{},{},{},{:#x},{:#x}",
            s.frame_index,
            s.frame_time_us,
            s.gpu_steps_us,
            s.gpu_prelude_us,
            s.gpu_title_us,
            s.gpu_compare_us,
            s.draw_count,
            s.dispatch_count,
            s.vram_used_bytes,
            s.vram_budget_bytes,
            s.first_mesh_hash,
            s.first_pixel_hash
        ))
    }
}

// ============================================================================
// D3: Runtime Telemetry (Drop Report, Texture Stream, Upload/WC, CopyStat, HangWatch)
// ============================================================================

/// Reason a draw or dispatch was dropped at runtime (D3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DropReason {
    MissingPipeline,
    InvalidIndirect,
    PredicatedOut,
    BlacklistedPipeline,
    VramOom,
    Other,
}

/// Aggregated dropped-draw/dispatch report (D3).
#[derive(Debug, Default, Clone)]
pub struct DropReport {
    counts: [u64; 6],
}

impl DropReport {
    fn idx(reason: DropReason) -> usize {
        match reason {
            DropReason::MissingPipeline => 0,
            DropReason::InvalidIndirect => 1,
            DropReason::PredicatedOut => 2,
            DropReason::BlacklistedPipeline => 3,
            DropReason::VramOom => 4,
            DropReason::Other => 5,
        }
    }

    pub fn record(&mut self, reason: DropReason) {
        self.counts[Self::idx(reason)] += 1;
    }

    pub fn count(&self, reason: DropReason) -> u64 {
        self.counts[Self::idx(reason)]
    }

    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }

    pub fn summary(&self) -> String {
        format!(
            "drops={} (missing_pso={} invalid_ind={} pred={} blacklist={} oom={} other={})",
            self.total(),
            self.counts[0],
            self.counts[1],
            self.counts[2],
            self.counts[3],
            self.counts[4],
            self.counts[5]
        )
    }
}

/// Per-frame texture stream telemetry (D3).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TextureStreamTelemetry {
    pub uploads: u64,
    pub upload_bytes: u64,
    pub evictions: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

/// Upload / Write-Combined (WC) memory accounting & refresh copy-vs-sift profiling (D3).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct UploadWcAccounting {
    pub upload_heap_bytes: u64,
    pub wc_mapped_bytes: u64,
    pub refresh_copy_us: u64,
    pub refresh_sift_us: u64,
}

/// Copy-statistics profiler (`copystat`-style, D3).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CopyStatProfiler {
    pub copy_ops: u64,
    pub total_bytes: u64,
    pub small_copies_lt_64k: u64,
    pub medium_copies_lt_4m: u64,
    pub large_copies_ge_4m: u64,
}

impl CopyStatProfiler {
    pub fn record_copy(&mut self, bytes: u64) {
        self.copy_ops += 1;
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        if bytes < 64 * 1024 {
            self.small_copies_lt_64k += 1;
        } else if bytes < 4 * 1024 * 1024 {
            self.medium_copies_lt_4m += 1;
        } else {
            self.large_copies_ge_4m += 1;
        }
    }
}

/// `STRATA_HANG_WATCH_S` watchdog detecting stalled frames for thread-dump diagnostics (D3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HangWatchConfig {
    pub timeout_secs: u64,
    pub dumps_triggered: u64,
}

impl HangWatchConfig {
    pub fn new(timeout_secs: u64) -> Self {
        Self {
            timeout_secs,
            dumps_triggered: 0,
        }
    }

    pub fn from_env() -> Option<Self> {
        let secs = crate::envx::var("STRATA_HANG_WATCH_S")
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()?;
        (secs > 0).then(|| Self::new(secs))
    }

    pub fn check_stalled(&mut self, elapsed_secs: u64) -> bool {
        if self.timeout_secs > 0 && elapsed_secs >= self.timeout_secs {
            self.dumps_triggered += 1;
            true
        } else {
            false
        }
    }
}

// ============================================================================
// D5: Switch-Doc CI Gate & Offline Diagnostic Census Tools
// ============================================================================

/// Registry of documented `STRATA_*` environment switches for CI switch-doc gating (D5).
#[derive(Debug, Default, Clone)]
pub struct SwitchDocRegistry {
    documented: std::collections::BTreeMap<String, String>,
}

impl SwitchDocRegistry {
    pub fn register(&mut self, name: impl Into<String>, doc: impl Into<String>) {
        self.documented.insert(name.into(), doc.into());
    }

    /// Returns any `STRATA_*` switches discovered in source that are missing documentation.
    pub fn audit_undocumented<'a>(&self, discovered: &'a [&'a str]) -> Vec<&'a str> {
        discovered
            .iter()
            .copied()
            .filter(|s| s.starts_with("STRATA_") && !self.documented.contains_key(*s))
            .collect()
    }
}

/// Offline diagnostic census for G-buffer pass formats & extents (D5).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct GbufferCensus {
    pub passes: u64,
    pub max_width: u32,
    pub max_height: u32,
    pub total_rt_attachments: u64,
}

impl GbufferCensus {
    pub fn record(&mut self, width: u32, height: u32, rt_count: u32) {
        self.passes += 1;
        self.max_width = self.max_width.max(width);
        self.max_height = self.max_height.max(height);
        self.total_rt_attachments += u64::from(rt_count);
    }
}

/// Offline diagnostic census for navmesh cell fit & root-signature spill analysis (D5).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RootSpillCensus {
    pub shaders_scanned: u64,
    pub shaders_with_root_spill: u64,
    pub max_spill_dwords: u32,
}

impl RootSpillCensus {
    pub fn record(&mut self, spill_dwords: u32) {
        self.shaders_scanned += 1;
        if spill_dwords > 0 {
            self.shaders_with_root_spill += 1;
            self.max_spill_dwords = self.max_spill_dwords.max(spill_dwords);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shm_ring_size_and_wraparound() {
        assert_eq!(
            std::mem::size_of::<ShmFrameSample>(),
            SHM_METRIC_WORDS * std::mem::size_of::<u64>()
        );
        let mut ring = ShmStatsRing::new_boxed();
        for i in 0..(SHM_RING_SLOTS as u64 + 5) {
            ring.push(ShmFrameSample {
                frame_index: i,
                frame_time_us: 16_666,
                draw_count: 250,
                first_mesh_hash: 0xDEAD_BEEF,
                first_pixel_hash: 0xCAFE_BABE,
                ..Default::default()
            });
        }
        let latest = ring.latest().unwrap();
        assert_eq!(latest.frame_index, SHM_RING_SLOTS as u64 + 4);
        assert!(ring.latest_csv().unwrap().contains("0xdeadbeef"));
    }

    #[test]
    fn d3_telemetry_and_d5_switch_doc_and_census() {
        let mut drops = DropReport::default();
        drops.record(DropReason::MissingPipeline);
        drops.record(DropReason::InvalidIndirect);
        assert_eq!(drops.total(), 2);
        assert!(drops.summary().contains("missing_pso=1"));

        let mut cp = CopyStatProfiler::default();
        cp.record_copy(1024);
        cp.record_copy(512 * 1024);
        cp.record_copy(8 * 1024 * 1024);
        assert_eq!(cp.copy_ops, 3);
        assert_eq!(cp.small_copies_lt_64k, 1);
        assert_eq!(cp.medium_copies_lt_4m, 1);
        assert_eq!(cp.large_copies_ge_4m, 1);

        let mut hw = HangWatchConfig::new(10);
        assert!(!hw.check_stalled(5));
        assert!(hw.check_stalled(10));
        assert_eq!(hw.dumps_triggered, 1);

        let mut reg = SwitchDocRegistry::default();
        reg.register("STRATA_FRAME_GEN", "Enable frame generation");
        let missing = reg.audit_undocumented(&["STRATA_FRAME_GEN", "STRATA_UNDOC_FLAG"]);
        assert_eq!(missing, vec!["STRATA_UNDOC_FLAG"]);

        let mut gb = GbufferCensus::default();
        gb.record(1920, 1080, 4);
        assert_eq!(gb.passes, 1);
        assert_eq!(gb.total_rt_attachments, 4);

        let mut spill = RootSpillCensus::default();
        spill.record(0);
        spill.record(12);
        assert_eq!(spill.shaders_scanned, 2);
        assert_eq!(spill.shaders_with_root_spill, 1);
        assert_eq!(spill.max_spill_dwords, 12);
    }
}
