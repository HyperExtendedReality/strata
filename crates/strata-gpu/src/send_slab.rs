//! Pre-warmed 128 MiB `SEND_OWN` upload slab + `CREATE_NOT_ZEROED` + 4-worker
//! copy-queue upload-ahead (#13), WC subrange copy-back elision + `copy-plain` /
//! `physical-scatter-runs` (#14), and VRAM-gated ReBAR direct mode (>=16 GiB) +
//! `GPUUploadHeapSupported` pre-flight check (#15).

use std::collections::VecDeque;

/// Default pre-warmed `SEND_OWN` upload slab size (128 MiB).
pub const DEFAULT_SEND_OWN_SLAB_MB: u64 = 128;
/// Default scan window for 4-worker copy-queue upload-ahead.
pub const UPLOAD_AHEAD_SCAN_WINDOW: usize = 16_384;
/// Partial-map retry cap (~1.4 s) for copy-queue upload-ahead.
pub const UPLOAD_AHEAD_RETRY_CAP_MS: u64 = 1_400;
/// Minimum VRAM (16 GiB) required to safely enable ReBAR direct mode.
pub const REBAR_DIRECT_MIN_VRAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Pre-warmed `SEND_OWN` ring slab allocator with `CREATE_NOT_ZEROED` flag (#13).
#[derive(Debug, Clone)]
pub struct SendOwnSlab {
    pub capacity_bytes: u64,
    pub create_not_zeroed: bool,
    cursor: u64,
    pub allocations: u64,
    pub wraps: u64,
}

impl SendOwnSlab {
    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }

    pub fn parse_from<F>(get: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let mb = get("STRATA_SEND_OWN_SLAB_MB")
            .or_else(|| get("VESPER_SEND_OWN_SLAB_MB"))
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_SEND_OWN_SLAB_MB)
            .max(16);
        Self {
            capacity_bytes: mb * 1024 * 1024,
            create_not_zeroed: true,
            cursor: 0,
            allocations: 0,
            wraps: 0,
        }
    }

    /// Sub-allocates `bytes` aligned to `align` from the pre-warmed slab.
    /// Returns `Some(offset)` or `None` if `bytes > capacity_bytes`.
    pub fn alloc(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let align = align.max(1);
        if bytes == 0 || bytes > self.capacity_bytes {
            return None;
        }
        let aligned = (self.cursor + align - 1) & !(align - 1);
        if aligned + bytes <= self.capacity_bytes {
            self.cursor = aligned + bytes;
            self.allocations += 1;
            Some(aligned)
        } else {
            self.cursor = bytes;
            self.allocations += 1;
            self.wraps += 1;
            Some(0)
        }
    }
}

/// 4-worker copy-queue upload-ahead scheduler with 16,384-slot scan window and
/// ~1.4 s partial-map retry cap (#13).
#[derive(Debug, Clone)]
pub struct CopyQueueUploadAhead {
    pub worker_count: usize,
    pub scan_window: usize,
    pub retry_cap_ms: u64,
    pending: VecDeque<(u64, u64)>, // (texture_id, elapsed_retry_ms)
}

impl Default for CopyQueueUploadAhead {
    fn default() -> Self {
        Self {
            worker_count: 4,
            scan_window: UPLOAD_AHEAD_SCAN_WINDOW,
            retry_cap_ms: UPLOAD_AHEAD_RETRY_CAP_MS,
            pending: VecDeque::new(),
        }
    }
}

impl CopyQueueUploadAhead {
    pub fn enqueue(&mut self, texture_id: u64) {
        if self.pending.len() < self.scan_window {
            self.pending.push_back((texture_id, 0));
        }
    }

    /// Pops up to `worker_count` jobs, dropping any partial-map retries that
    /// exceeded `retry_cap_ms`.
    pub fn dispatch_batch(&mut self, dt_ms: u64) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.worker_count);
        while out.len() < self.worker_count {
            let Some((id, elapsed)) = self.pending.pop_front() else {
                break;
            };
            if elapsed.saturating_add(dt_ms) <= self.retry_cap_ms {
                out.push(id);
            }
        }
        out
    }

    /// Requeues a partially-mapped texture with accumulated retry time.
    /// Returns `false` if the retry cap (~1.4 s) was exceeded and the job was dropped.
    pub fn requeue_partial(&mut self, texture_id: u64, elapsed_ms: u64) -> bool {
        if elapsed_ms >= self.retry_cap_ms || self.pending.len() >= self.scan_window {
            return false;
        }
        self.pending.push_back((texture_id, elapsed_ms));
        true
    }
}

/// Write-combined subrange copy-back elision policy (#14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WcSubrangeElisionConfig {
    pub subrange_no_back: bool,
    pub min_elide_bytes: u64,
    pub copy_plain: bool,
}

impl WcSubrangeElisionConfig {
    pub fn parse_from<F>(get: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let first = |a: &str, b: &str| get(a).or_else(|| get(b));
        let subrange_no_back = get("STRATA_WC_SUBRANGE_NO_BACK").is_none_or(|v| v.trim() != "0");
        let min_kb = first("STRATA_WC_NO_BACK_MIN_KB", "WC_NO_BACK_MIN_KB")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(4);
        let copy_plain =
            first("STRATA_COPY_PLAIN", "KELVAROQ_COPY_PLAIN").is_none_or(|v| v.trim() != "0");
        Self {
            subrange_no_back,
            min_elide_bytes: min_kb * 1024,
            copy_plain,
        }
    }

    /// Returns `true` if the WC subrange copy-back can be safely elided.
    pub const fn should_elide_copy_back(&self, write_bytes: u64, gpu_reads_only: bool) -> bool {
        self.subrange_no_back && gpu_reads_only && write_bytes >= self.min_elide_bytes
    }

    /// Returns `true` if an in-process `copy-plain` copy can be eliminated because
    /// source and destination share direct physical backing with matching layout.
    pub const fn can_elide_plain_copy(
        &self,
        same_physical_backing: bool,
        linear_layout: bool,
    ) -> bool {
        self.copy_plain && same_physical_backing && linear_layout
    }
}

/// A physical page run `(phys_addr, byte_len)` for `physical-scatter-runs` coalescing (#14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalRun {
    pub phys_addr: u64,
    pub byte_len: u64,
}

/// Coalesces adjacent physical scatter runs into contiguous spans to minimize
/// scatter-gather descriptor and copy overhead.
pub fn coalesce_physical_scatter_runs(runs: &[PhysicalRun]) -> Vec<PhysicalRun> {
    let mut out: Vec<PhysicalRun> = Vec::with_capacity(runs.len());
    for &run in runs {
        if run.byte_len == 0 {
            continue;
        }
        if let Some(last) = out.last_mut()
            && last.phys_addr.saturating_add(last.byte_len) == run.phys_addr
        {
            last.byte_len = last.byte_len.saturating_add(run.byte_len);
        } else {
            out.push(run);
        }
    }
    out
}

/// VRAM-gated ReBAR direct mode (>=16 GiB safety gate) & `GPUUploadHeapSupported`
/// pre-flight diagnostic (#15).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RebarPreflightReport {
    pub requested: bool,
    pub gpu_upload_heap_supported: bool,
    pub vram_bytes: u64,
    pub enabled: bool,
    pub reason: &'static str,
}

impl RebarPreflightReport {
    pub fn evaluate(requested: bool, gpu_upload_heap_supported: bool, vram_bytes: u64) -> Self {
        if !requested {
            return Self {
                requested,
                gpu_upload_heap_supported,
                vram_bytes,
                enabled: false,
                reason: "disabled by user",
            };
        }
        if !gpu_upload_heap_supported {
            return Self {
                requested,
                gpu_upload_heap_supported,
                vram_bytes,
                enabled: false,
                reason: "GPUUploadHeapSupported / ReBAR BAR not exposed by adapter",
            };
        }
        if vram_bytes < REBAR_DIRECT_MIN_VRAM_BYTES {
            return Self {
                requested,
                gpu_upload_heap_supported,
                vram_bytes,
                enabled: false,
                reason: "gated off on <16 GiB VRAM to prevent OOM",
            };
        }
        Self {
            requested,
            gpu_upload_heap_supported,
            vram_bytes,
            enabled: true,
            reason: "ReBAR direct mode active (>=16 GiB VRAM + GPUUploadHeapSupported)",
        }
    }

    pub fn from_env_and_adapter<F>(get: F, gpu_upload_heap_supported: bool, vram_bytes: u64) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let requested = get("STRATA_REBAR_DIRECT")
            .or_else(|| get("KLBF_REBAR_DIRECT"))
            .is_some_and(|v| v.trim() == "1");
        Self::evaluate(requested, gpu_upload_heap_supported, vram_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn send_own_slab_allocates_wraps_and_uses_not_zeroed() {
        let mut slab =
            SendOwnSlab::parse_from(|k| (k == "VESPER_SEND_OWN_SLAB_MB").then(|| "128".into()));
        assert_eq!(slab.capacity_bytes, 128 * 1024 * 1024);
        assert!(slab.create_not_zeroed);
        assert_eq!(slab.alloc(64 * 1024 * 1024, 4096), Some(0));
        assert_eq!(slab.alloc(64 * 1024 * 1024, 4096), Some(64 * 1024 * 1024));
        assert_eq!(slab.alloc(4096, 4096), Some(0));
        assert_eq!(slab.wraps, 1);
    }

    #[test]
    fn upload_ahead_4_workers_and_retry_cap() {
        let mut ahead = CopyQueueUploadAhead::default();
        assert_eq!(ahead.worker_count, 4);
        assert_eq!(ahead.scan_window, 16_384);
        for id in 1..=6 {
            ahead.enqueue(id);
        }
        assert_eq!(ahead.dispatch_batch(10), vec![1, 2, 3, 4]);
        assert!(ahead.requeue_partial(1, 500));
        assert!(!ahead.requeue_partial(2, 1_400));
    }

    #[test]
    fn wc_subrange_elision_copy_plain_and_scatter_coalesce() {
        let cfg = WcSubrangeElisionConfig::parse_from(|_| None);
        assert!(cfg.should_elide_copy_back(4096, true));
        assert!(!cfg.should_elide_copy_back(2048, true));
        assert!(!cfg.should_elide_copy_back(8192, false));
        assert!(cfg.can_elide_plain_copy(true, true));

        let runs = coalesce_physical_scatter_runs(&[
            PhysicalRun {
                phys_addr: 0x1000,
                byte_len: 0x1000,
            },
            PhysicalRun {
                phys_addr: 0x2000,
                byte_len: 0x2000,
            },
            PhysicalRun {
                phys_addr: 0x8000,
                byte_len: 0x1000,
            },
        ]);
        assert_eq!(
            runs,
            vec![
                PhysicalRun {
                    phys_addr: 0x1000,
                    byte_len: 0x3000
                },
                PhysicalRun {
                    phys_addr: 0x8000,
                    byte_len: 0x1000
                },
            ]
        );
    }

    #[test]
    fn rebar_direct_is_gated_to_16gb_vram_and_upload_heap_support() {
        let r8 = RebarPreflightReport::evaluate(true, true, 8 << 30);
        assert!(!r8.enabled);
        let r_no_bar = RebarPreflightReport::evaluate(true, false, 24 << 30);
        assert!(!r_no_bar.enabled);
        let r16 = RebarPreflightReport::evaluate(true, true, 16 << 30);
        assert!(r16.enabled);
    }
}

// ============================================================================
// Item 1.18: Fill-Forward Constant/Buffer Staging Without Flight Waits (STRATA_FILL_FORWARD)
// ============================================================================

/// Default maximum byte size eligible for fill-forward staging without flight waits (4 KiB).
pub const DEFAULT_FILL_FORWARD_MAX_BYTES: usize = 4096;

/// Policy for forwarding small fill bytes directly to staging without waiting on
/// in-flight GPU submissions (`STRATA_FILL_FORWARD` / `VESPER_FILL_FORWARD`, Item 1.18).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FillForwardPolicy {
    pub enabled: bool,
    pub max_bytes: usize,
}

impl Default for FillForwardPolicy {
    fn default() -> Self {
        Self::from_lookup(|k| crate::envx::var(k).ok())
    }
}

impl FillForwardPolicy {
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let enabled = get("STRATA_FILL_FORWARD")
            .or_else(|| get("VESPER_FILL_FORWARD"))
            .is_none_or(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"));
        Self {
            enabled,
            max_bytes: DEFAULT_FILL_FORWARD_MAX_BYTES,
        }
    }

    /// Returns `true` if a fill of `byte_len` bytes can be forwarded directly into
    /// staging without waiting on an in-flight GPU submission.
    #[inline]
    pub const fn can_fill_forward(&self, byte_len: usize) -> bool {
        self.enabled && byte_len > 0 && byte_len <= self.max_bytes
    }
}

#[cfg(test)]
mod fill_forward_tests {
    use super::*;

    #[test]
    fn fill_forward_skips_flight_waits_for_small_fills() {
        let pol = FillForwardPolicy::from_lookup(|_| None);
        assert!(pol.can_fill_forward(256));
        assert!(pol.can_fill_forward(4096));
        assert!(!pol.can_fill_forward(4097));

        let off =
            FillForwardPolicy::from_lookup(|k| (k == "VESPER_FILL_FORWARD").then(|| "0".into()));
        assert!(!off.can_fill_forward(256));
    }
}

// ============================================================================
// 4.8 Resizable-BAR (ReBAR) Staging & Direct Upload Window
// (`STRATA_REBAR_UPLOAD`, `STRATA_REBAR_STAGING`, `STRATA_REBAR_WINDOW_MB`)
// ============================================================================

/// Default ReBAR direct upload window size (256 MiB, `4.8`).
pub const DEFAULT_REBAR_WINDOW_MB: u64 = 256;

/// Configuration for Resizable-BAR staging and direct upload window (`4.8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RebarUploadConfig {
    pub direct_upload: bool,
    pub rebar_staging: bool,
    pub window_bytes: u64,
}

impl Default for RebarUploadConfig {
    fn default() -> Self {
        Self {
            direct_upload: false,
            rebar_staging: false,
            window_bytes: DEFAULT_REBAR_WINDOW_MB * 1024 * 1024,
        }
    }
}

impl RebarUploadConfig {
    pub fn parse_from<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let first = |a: &str, b: &str| get(a).or_else(|| get(b));
        let bool_or = |a: &str, b: &str, def: bool| match first(a, b).as_deref().map(str::trim) {
            Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            _ => def,
        };
        let window_mb = first("STRATA_REBAR_WINDOW_MB", "VESPER_REBAR_WINDOW_MB")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .unwrap_or(DEFAULT_REBAR_WINDOW_MB);
        Self {
            direct_upload: bool_or("STRATA_REBAR_UPLOAD", "VESPER_REBAR_UPLOAD", false),
            rebar_staging: bool_or("STRATA_REBAR_STAGING", "VESPER_REBAR_STAGING", false),
            window_bytes: window_mb.saturating_mul(1024 * 1024),
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }

    /// Returns `true` if a direct upload of `bytes` fits within the ReBAR window.
    pub const fn can_direct_upload(&self, used_window_bytes: u64, bytes: u64) -> bool {
        self.direct_upload
            && bytes > 0
            && used_window_bytes.saturating_add(bytes) <= self.window_bytes
    }
}

// ============================================================================
// 4.9 Clean-Page Upload Skip (`STRATA_UPLOAD_SKIP_CLEAN` / `VESPER_UPLOAD_SKIP_CLEAN`)
// ============================================================================

/// Policy for skipping clean (unmodified) pages during host-to-GPU upload (`4.9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CleanPageUploadSkipPolicy {
    pub enabled: bool,
    pub page_bytes: usize,
}

impl Default for CleanPageUploadSkipPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            page_bytes: 4096,
        }
    }
}

impl CleanPageUploadSkipPolicy {
    pub fn parse_from<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let enabled = get("STRATA_UPLOAD_SKIP_CLEAN")
            .or_else(|| get("VESPER_UPLOAD_SKIP_CLEAN"))
            .is_none_or(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"));
        Self {
            enabled,
            page_bytes: 4096,
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }

    /// Filters `[0..src.len())` into coalesced dirty page runs `(offset, len)`
    /// by comparing `src` against `last_uploaded` in `page_bytes` chunks.
    /// When disabled, returns the entire `[0, len)` range.
    pub fn dirty_upload_runs(&self, src: &[u8], last_uploaded: &[u8]) -> Vec<(usize, usize)> {
        let len = src.len().min(last_uploaded.len());
        if len == 0 {
            return Vec::new();
        }
        if !self.enabled {
            return vec![(0, len)];
        }
        let step = self.page_bytes.max(64);
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut off = 0usize;
        while off < len {
            let end = (off + step).min(len);
            if src[off..end] != last_uploaded[off..end] {
                if let Some(last) = runs.last_mut()
                    && last.0 + last.1 == off
                {
                    last.1 += end - off;
                } else {
                    runs.push((off, end - off));
                }
            }
            off = end;
        }
        runs
    }
}

#[cfg(test)]
mod rebar_and_clean_skip_tests {
    use super::*;

    #[test]
    fn rebar_upload_config_parses_and_checks_window() {
        let cfg = RebarUploadConfig::parse_from(|k| match k {
            "STRATA_REBAR_UPLOAD" => Some("1".into()),
            "STRATA_REBAR_STAGING" => Some("1".into()),
            "STRATA_REBAR_WINDOW_MB" => Some("64".into()),
            _ => None,
        });
        assert!(cfg.direct_upload);
        assert!(cfg.rebar_staging);
        assert_eq!(cfg.window_bytes, 64 * 1024 * 1024);
        assert!(cfg.can_direct_upload(0, 16 * 1024 * 1024));
        assert!(!cfg.can_direct_upload(60 * 1024 * 1024, 8 * 1024 * 1024));
    }

    #[test]
    fn clean_page_upload_skip_emits_only_dirty_pages() {
        let pol = CleanPageUploadSkipPolicy::parse_from(|_| None);
        let mut src = vec![0u8; 4096 * 4];
        let prev = vec![0u8; 4096 * 4];
        src[4096 + 10] = 0x42;
        src[4096 * 3 + 5] = 0x99;
        assert_eq!(
            pol.dirty_upload_runs(&src, &prev),
            vec![(4096, 4096), (12288, 4096)]
        );

        let off = CleanPageUploadSkipPolicy::parse_from(|k| {
            (k == "STRATA_UPLOAD_SKIP_CLEAN").then(|| "0".into())
        });
        assert_eq!(off.dirty_upload_runs(&src, &prev), vec![(0, 16384)]);
    }
}
