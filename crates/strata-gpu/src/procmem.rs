//! Upload and write-combined (WC) process memory census.
//!
//! Tracks host-visible upload heaps, write-combined BAR slabs, staging rings,
//! and readback buffers so memory pressure diagnostics can distinguish GPU
//! upload/WC commit from general process RAM.

use std::collections::BTreeMap;

/// Category of GPU-visible process memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemBucket {
    UploadHeap,
    WriteCombinedBar,
    StagingRing,
    ReadbackBuffer,
    DescriptorHeap,
    ShaderCache,
}

impl MemBucket {
    pub const fn label(self) -> &'static str {
        match self {
            Self::UploadHeap => "upload_heap",
            Self::WriteCombinedBar => "wc_bar",
            Self::StagingRing => "staging_ring",
            Self::ReadbackBuffer => "readback",
            Self::DescriptorHeap => "descriptor_heap",
            Self::ShaderCache => "shader_cache",
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BucketUsage {
    pub live_allocs: u64,
    pub live_bytes: u64,
    pub peak_bytes: u64,
}

/// Size-bucket breakdown for write-combined (WC) upload host memory (4.4).
///
/// Distinguishes 64 MiB pool blocks from spare scratch chunks, copy sources,
/// and per-list uploads so upload-memory diagnostics pinpoint what is holding
/// write-combined commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WcSizeBucket {
    /// `>= 64 MiB` — 64 MiB upload/WC pool blocks.
    PoolBlock64M,
    /// `1 MiB .. 64 MiB` — spare scratch chunks.
    SpareScratchChunk,
    /// `64 KiB .. 1 MiB` — copy sources.
    CopySource,
    /// `< 64 KiB` — per-list uploads.
    PerListUpload,
}

impl WcSizeBucket {
    pub const POOL_BLOCK_THRESHOLD: u64 = 64 * 1024 * 1024;
    pub const SCRATCH_CHUNK_THRESHOLD: u64 = 1024 * 1024;
    pub const COPY_SOURCE_THRESHOLD: u64 = 64 * 1024;

    pub const fn classify(bytes: u64) -> Self {
        if bytes >= Self::POOL_BLOCK_THRESHOLD {
            Self::PoolBlock64M
        } else if bytes >= Self::SCRATCH_CHUNK_THRESHOLD {
            Self::SpareScratchChunk
        } else if bytes >= Self::COPY_SOURCE_THRESHOLD {
            Self::CopySource
        } else {
            Self::PerListUpload
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::PoolBlock64M => "pool_64m",
            Self::SpareScratchChunk => "scratch_chunk",
            Self::CopySource => "copy_src",
            Self::PerListUpload => "per_list",
        }
    }
}

/// Process-wide upload/WC memory census.
#[derive(Debug, Default)]
pub struct ProcMemCensus {
    buckets: BTreeMap<MemBucket, BucketUsage>,
    wc_size_buckets: BTreeMap<WcSizeBucket, BucketUsage>,
}

impl ProcMemCensus {
    pub fn record_alloc(&mut self, bucket: MemBucket, bytes: u64) {
        let entry = self.buckets.entry(bucket).or_default();
        entry.live_allocs = entry.live_allocs.saturating_add(1);
        entry.live_bytes = entry.live_bytes.saturating_add(bytes);
        entry.peak_bytes = entry.peak_bytes.max(entry.live_bytes);

        if matches!(bucket, MemBucket::UploadHeap | MemBucket::WriteCombinedBar) {
            let size_bucket = WcSizeBucket::classify(bytes);
            let wc = self.wc_size_buckets.entry(size_bucket).or_default();
            wc.live_allocs = wc.live_allocs.saturating_add(1);
            wc.live_bytes = wc.live_bytes.saturating_add(bytes);
            wc.peak_bytes = wc.peak_bytes.max(wc.live_bytes);
        }
    }

    pub fn record_free(&mut self, bucket: MemBucket, bytes: u64) {
        let entry = self.buckets.entry(bucket).or_default();
        entry.live_allocs = entry.live_allocs.saturating_sub(1);
        entry.live_bytes = entry.live_bytes.saturating_sub(bytes);

        if matches!(bucket, MemBucket::UploadHeap | MemBucket::WriteCombinedBar) {
            let size_bucket = WcSizeBucket::classify(bytes);
            let wc = self.wc_size_buckets.entry(size_bucket).or_default();
            wc.live_allocs = wc.live_allocs.saturating_sub(1);
            wc.live_bytes = wc.live_bytes.saturating_sub(bytes);
        }
    }

    pub fn usage(&self, bucket: MemBucket) -> BucketUsage {
        self.buckets.get(&bucket).copied().unwrap_or_default()
    }

    pub fn wc_size_usage(&self, bucket: WcSizeBucket) -> BucketUsage {
        self.wc_size_buckets
            .get(&bucket)
            .copied()
            .unwrap_or_default()
    }

    pub fn total_live_bytes(&self) -> u64 {
        self.buckets.values().map(|u| u.live_bytes).sum()
    }

    pub fn format_upload_breakdown_line(&self) -> String {
        let total_wc: u64 = self.wc_size_buckets.values().map(|u| u.live_bytes).sum();
        let mut parts = Vec::with_capacity(5);
        parts.push(format!(
            "upload_wc total={:.2} MiB",
            total_wc as f64 / (1024.0 * 1024.0)
        ));
        for bucket in [
            WcSizeBucket::PoolBlock64M,
            WcSizeBucket::SpareScratchChunk,
            WcSizeBucket::CopySource,
            WcSizeBucket::PerListUpload,
        ] {
            let u = self.wc_size_usage(bucket);
            parts.push(format!(
                "{}={:.2} MiB (peak {:.2}, n={})",
                bucket.label(),
                u.live_bytes as f64 / (1024.0 * 1024.0),
                u.peak_bytes as f64 / (1024.0 * 1024.0),
                u.live_allocs
            ));
        }
        parts.join(" | ")
    }

    pub fn format_census_line(&self) -> String {
        let mut parts = Vec::with_capacity(self.buckets.len() + 1);
        parts.push(format!(
            "procmem total={:.2} MiB",
            self.total_live_bytes() as f64 / (1024.0 * 1024.0)
        ));
        for (bucket, usage) in &self.buckets {
            parts.push(format!(
                "{}={:.2} MiB (peak {:.2}, n={})",
                bucket.label(),
                usage.live_bytes as f64 / (1024.0 * 1024.0),
                usage.peak_bytes as f64 / (1024.0 * 1024.0),
                usage.live_allocs
            ));
        }
        parts.join(" | ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_live_and_peak_bytes_per_bucket() {
        let mut census = ProcMemCensus::default();
        census.record_alloc(MemBucket::WriteCombinedBar, 64 * 1024 * 1024);
        census.record_alloc(MemBucket::UploadHeap, 16 * 1024 * 1024);
        census.record_free(MemBucket::WriteCombinedBar, 32 * 1024 * 1024);

        let wc = census.usage(MemBucket::WriteCombinedBar);
        assert_eq!(wc.live_bytes, 32 * 1024 * 1024);
        assert_eq!(wc.peak_bytes, 64 * 1024 * 1024);
        assert_eq!(census.total_live_bytes(), 48 * 1024 * 1024);
        let line = census.format_census_line();
        assert!(line.contains("wc_bar=32.00 MiB (peak 64.00"));
        assert!(line.contains("upload_heap=16.00 MiB"));
    }

    #[test]
    fn breaks_down_upload_wc_memory_by_size_bucket() {
        let mut census = ProcMemCensus::default();
        census.record_alloc(MemBucket::WriteCombinedBar, 64 * 1024 * 1024);
        census.record_alloc(MemBucket::UploadHeap, 8 * 1024 * 1024);
        census.record_alloc(MemBucket::UploadHeap, 256 * 1024);
        census.record_alloc(MemBucket::UploadHeap, 16 * 1024);

        assert_eq!(
            census.wc_size_usage(WcSizeBucket::PoolBlock64M).live_allocs,
            1
        );
        assert_eq!(
            census
                .wc_size_usage(WcSizeBucket::SpareScratchChunk)
                .live_allocs,
            1
        );
        assert_eq!(
            census.wc_size_usage(WcSizeBucket::CopySource).live_allocs,
            1
        );
        assert_eq!(
            census
                .wc_size_usage(WcSizeBucket::PerListUpload)
                .live_allocs,
            1
        );

        let breakdown = census.format_upload_breakdown_line();
        assert!(breakdown.contains("pool_64m=64.00 MiB"));
        assert!(breakdown.contains("scratch_chunk=8.00 MiB"));
        assert!(breakdown.contains("copy_src=0.25 MiB"));
        assert!(breakdown.contains("per_list=0.02 MiB"));
    }
}

// ============================================================================
// 4.16 Memory Census by Owner, Named Object, and Card Segment
// (`STRATA_MEMORY_CENSUS=1` / `STRATA_MEMORY_CENSUS=1`)
// ============================================================================

/// Card memory segment attribution (`4.16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CardSegment {
    /// Device-local VRAM.
    LocalVram,
    /// Host/system non-local VRAM (GTT / WDDM shared).
    NonLocalVram,
    /// Host CPU system RAM (outside GPU segments).
    SystemRam,
}

impl CardSegment {
    pub const fn label(self) -> &'static str {
        match self {
            Self::LocalVram => "local_vram",
            Self::NonLocalVram => "non_local_vram",
            Self::SystemRam => "system_ram",
        }
    }
}

/// Whether detailed owner/object/segment memory census is enabled (`4.16`).
pub fn memory_census_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    get("STRATA_MEMORY_CENSUS")
        .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
}

pub fn memory_census_enabled() -> bool {
    memory_census_enabled_from(|k| crate::envx::var(k).ok())
}

/// Detailed memory census attributing live/peak bytes by owner, named object,
/// and card segment (`STRATA_MEMORY_CENSUS=1`, `4.16`).
#[derive(Debug, Default)]
pub struct DetailedMemoryCensus {
    pub enabled: bool,
    by_owner: BTreeMap<String, BucketUsage>,
    by_object: BTreeMap<String, BucketUsage>,
    by_segment: BTreeMap<CardSegment, BucketUsage>,
}

impl DetailedMemoryCensus {
    pub fn from_env() -> Self {
        Self {
            enabled: memory_census_enabled(),
            ..Self::default()
        }
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    pub fn record_alloc(
        &mut self,
        owner: &str,
        object_name: &str,
        segment: CardSegment,
        bytes: u64,
    ) {
        if !self.enabled {
            return;
        }
        Self::bump_alloc(self.by_owner.entry(owner.to_string()).or_default(), bytes);
        Self::bump_alloc(
            self.by_object.entry(object_name.to_string()).or_default(),
            bytes,
        );
        Self::bump_alloc(self.by_segment.entry(segment).or_default(), bytes);
    }

    pub fn record_free(
        &mut self,
        owner: &str,
        object_name: &str,
        segment: CardSegment,
        bytes: u64,
    ) {
        if !self.enabled {
            return;
        }
        if let Some(u) = self.by_owner.get_mut(owner) {
            Self::bump_free(u, bytes);
        }
        if let Some(u) = self.by_object.get_mut(object_name) {
            Self::bump_free(u, bytes);
        }
        if let Some(u) = self.by_segment.get_mut(&segment) {
            Self::bump_free(u, bytes);
        }
    }

    fn bump_alloc(u: &mut BucketUsage, bytes: u64) {
        u.live_allocs = u.live_allocs.saturating_add(1);
        u.live_bytes = u.live_bytes.saturating_add(bytes);
        u.peak_bytes = u.peak_bytes.max(u.live_bytes);
    }

    fn bump_free(u: &mut BucketUsage, bytes: u64) {
        u.live_allocs = u.live_allocs.saturating_sub(1);
        u.live_bytes = u.live_bytes.saturating_sub(bytes);
    }

    pub fn owner_usage(&self, owner: &str) -> BucketUsage {
        self.by_owner.get(owner).copied().unwrap_or_default()
    }

    pub fn object_usage(&self, object_name: &str) -> BucketUsage {
        self.by_object.get(object_name).copied().unwrap_or_default()
    }

    pub fn segment_usage(&self, segment: CardSegment) -> BucketUsage {
        self.by_segment.get(&segment).copied().unwrap_or_default()
    }

    pub fn format_summary(&self) -> String {
        let local = self.segment_usage(CardSegment::LocalVram).live_bytes;
        let non_local = self.segment_usage(CardSegment::NonLocalVram).live_bytes;
        let sys = self.segment_usage(CardSegment::SystemRam).live_bytes;
        format!(
            "memory_census local_vram={:.2} MiB non_local_vram={:.2} MiB system_ram={:.2} MiB owners={} objects={}",
            local as f64 / (1024.0 * 1024.0),
            non_local as f64 / (1024.0 * 1024.0),
            sys as f64 / (1024.0 * 1024.0),
            self.by_owner.len(),
            self.by_object.len(),
        )
    }
}

#[cfg(test)]
mod detailed_census_tests {
    use super::*;

    #[test]
    fn detailed_memory_census_tracks_owner_object_and_segment() {
        assert!(memory_census_enabled_from(|k| (k
            == "STRATA_MEMORY_CENSUS")
            .then(|| "1".into())));
        assert!(!memory_census_enabled_from(|_| None));

        let mut census = DetailedMemoryCensus::new(true);
        census.record_alloc(
            "texture_pool",
            "albedo_atlas",
            CardSegment::LocalVram,
            32 << 20,
        );
        census.record_alloc(
            "shadow_pool",
            "staging_ring",
            CardSegment::NonLocalVram,
            16 << 20,
        );
        census.record_free(
            "texture_pool",
            "albedo_atlas",
            CardSegment::LocalVram,
            8 << 20,
        );

        assert_eq!(census.owner_usage("texture_pool").live_bytes, 24 << 20);
        assert_eq!(census.object_usage("albedo_atlas").peak_bytes, 32 << 20);
        assert_eq!(
            census.segment_usage(CardSegment::LocalVram).live_bytes,
            24 << 20
        );
        assert_eq!(
            census.segment_usage(CardSegment::NonLocalVram).live_bytes,
            16 << 20
        );
        let summary = census.format_summary();
        assert!(summary.contains("local_vram=24.00 MiB"));
        assert!(summary.contains("non_local_vram=16.00 MiB"));
    }
}

// ============================================================================
// Periodic 60s ProcMemCensus + Tier 0–3 UMA Delta Attribution Line
// ============================================================================

/// Default cadence for the periodic process memory + 4-Tier UMA attribution line.
pub const MEM_ATTRIBUTION_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);

/// Live byte totals across Strata's 4-Tier UMA model.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct UmaTierSnapshot {
    /// Tier 0: ReBAR direct (`DEVICE_LOCAL | HOST_VISIBLE`, WC).
    pub tier0_rebar_bytes: u64,
    /// Tier 1: Zero-copy imported host RAM (`VK_EXT_external_memory_host`).
    pub tier1_zerocopy_bytes: u64,
    /// Tier 2: Device-local VRAM mirror.
    pub tier2_vram_mirror_bytes: u64,
    /// Tier 3: 64 KiB sparse-resident tile pool.
    pub tier3_sparse_bytes: u64,
}

impl UmaTierSnapshot {
    pub const fn total_bytes(self) -> u64 {
        self.tier0_rebar_bytes
            .saturating_add(self.tier1_zerocopy_bytes)
            .saturating_add(self.tier2_vram_mirror_bytes)
            .saturating_add(self.tier3_sparse_bytes)
    }
}

/// Combined snapshot of `ProcMemCensus` buckets and 4-Tier UMA residency.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ProcMemAttributionSnapshot {
    pub procmem_total_bytes: u64,
    pub upload_wc_bytes: u64,
    pub descriptor_bytes: u64,
    pub shader_cache_bytes: u64,
    pub uma: UmaTierSnapshot,
}

impl ProcMemAttributionSnapshot {
    pub fn capture(census: &ProcMemCensus, uma: UmaTierSnapshot) -> Self {
        let upload_wc_bytes = census
            .usage(MemBucket::UploadHeap)
            .live_bytes
            .saturating_add(census.usage(MemBucket::WriteCombinedBar).live_bytes);
        Self {
            procmem_total_bytes: census.total_live_bytes(),
            upload_wc_bytes,
            descriptor_bytes: census.usage(MemBucket::DescriptorHeap).live_bytes,
            shader_cache_bytes: census.usage(MemBucket::ShaderCache).live_bytes,
            uma,
        }
    }
}

/// Emits a once-a-minute `ProcMemCensus` + Tier 0–3 UMA delta attribution line.
#[derive(Debug)]
pub struct PeriodicMemAttribution {
    interval: std::time::Duration,
    last_emit: Option<std::time::Instant>,
    prev: Option<ProcMemAttributionSnapshot>,
}

impl Default for PeriodicMemAttribution {
    fn default() -> Self {
        Self::new(MEM_ATTRIBUTION_INTERVAL)
    }
}

impl PeriodicMemAttribution {
    pub fn new(interval: std::time::Duration) -> Self {
        Self {
            interval,
            last_emit: None,
            prev: None,
        }
    }

    /// Formats a single attribution line with current MiB values and signed deltas
    /// since `prev` (if any).
    pub fn format_delta_line(
        prev: Option<ProcMemAttributionSnapshot>,
        cur: ProcMemAttributionSnapshot,
    ) -> String {
        fn fmt_mib(cur: u64, prev: Option<u64>) -> String {
            let cur_mib = cur as f64 / (1024.0 * 1024.0);
            if let Some(p) = prev {
                let delta_mib = (cur as i128 - p as i128) as f64 / (1024.0 * 1024.0);
                format!("{cur_mib:.1}M({delta_mib:+.1})")
            } else {
                format!("{cur_mib:.1}M")
            }
        }
        format!(
            "mem-census: procmem={} wc={} desc={} scache={} | uma[T0_rebar={} T1_host={} T2_vram={} T3_sparse={}] vk allocations {} (peak {})",
            fmt_mib(cur.procmem_total_bytes, prev.map(|p| p.procmem_total_bytes)),
            fmt_mib(cur.upload_wc_bytes, prev.map(|p| p.upload_wc_bytes)),
            fmt_mib(cur.descriptor_bytes, prev.map(|p| p.descriptor_bytes)),
            fmt_mib(cur.shader_cache_bytes, prev.map(|p| p.shader_cache_bytes)),
            fmt_mib(
                cur.uma.tier0_rebar_bytes,
                prev.map(|p| p.uma.tier0_rebar_bytes)
            ),
            fmt_mib(
                cur.uma.tier1_zerocopy_bytes,
                prev.map(|p| p.uma.tier1_zerocopy_bytes)
            ),
            fmt_mib(
                cur.uma.tier2_vram_mirror_bytes,
                prev.map(|p| p.uma.tier2_vram_mirror_bytes)
            ),
            fmt_mib(
                cur.uma.tier3_sparse_bytes,
                prev.map(|p| p.uma.tier3_sparse_bytes)
            ),
            crate::memcount::live().0,
            crate::memcount::live().1
        )
    }

    /// Polls at `now`; returns `Some(line)` on the first call or whenever at least
    /// `self.interval` has elapsed since the previous emission.
    pub fn poll_emit_at(
        &mut self,
        now: std::time::Instant,
        census: &ProcMemCensus,
        uma: UmaTierSnapshot,
    ) -> Option<String> {
        if let Some(last) = self.last_emit
            && now.saturating_duration_since(last) < self.interval
        {
            return None;
        }
        let cur = ProcMemAttributionSnapshot::capture(census, uma);
        let line = Self::format_delta_line(self.prev, cur);
        self.prev = Some(cur);
        self.last_emit = Some(now);
        Some(line)
    }

    /// Convenience wrapper using `Instant::now()`.
    pub fn poll_emit(&mut self, census: &ProcMemCensus, uma: UmaTierSnapshot) -> Option<String> {
        self.poll_emit_at(std::time::Instant::now(), census, uma)
    }
}

#[cfg(test)]
mod periodic_attribution_tests {
    use super::*;

    #[test]
    fn emits_once_per_interval_with_signed_uma_deltas() {
        let mut census = ProcMemCensus::default();
        census.record_alloc(MemBucket::WriteCombinedBar, 32 << 20);
        census.record_alloc(MemBucket::DescriptorHeap, 4 << 20);
        let t0 = std::time::Instant::now();
        let mut tracker = PeriodicMemAttribution::new(std::time::Duration::from_secs(60));
        let uma1 = UmaTierSnapshot {
            tier0_rebar_bytes: 64 << 20,
            tier1_zerocopy_bytes: 512 << 20,
            tier2_vram_mirror_bytes: 256 << 20,
            tier3_sparse_bytes: 16 << 20,
        };
        let line1 = tracker
            .poll_emit_at(t0, &census, uma1)
            .expect("first tick emits");
        assert!(line1.contains("T0_rebar=64.0M"));
        assert!(line1.contains("T1_host=512.0M"));
        assert!(line1.contains("T2_vram=256.0M"));
        assert!(line1.contains("T3_sparse=16.0M"));

        // Before 60s elapses, nothing is emitted.
        assert!(
            tracker
                .poll_emit_at(t0 + std::time::Duration::from_secs(30), &census, uma1)
                .is_none()
        );

        // At 60s, delta line reflects +16M Tier 2 and -8M WC.
        census.record_free(MemBucket::WriteCombinedBar, 8 << 20);
        let uma2 = UmaTierSnapshot {
            tier2_vram_mirror_bytes: 272 << 20,
            ..uma1
        };
        let line2 = tracker
            .poll_emit_at(t0 + std::time::Duration::from_secs(60), &census, uma2)
            .expect("second tick emits at 60s");
        assert!(line2.contains("wc=24.0M(-8.0)"));
        assert!(line2.contains("T2_vram=272.0M(+16.0)"));
    }
}
