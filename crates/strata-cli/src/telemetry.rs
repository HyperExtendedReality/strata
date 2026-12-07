//! Submission, signal, texture-stream telemetry, upload census, and live `--monitor` feed.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Environment variable enabling per-fence signal/wait statistics (`STRATA_SIGNAL_STATS=1`).
pub const SIGNAL_STATS_ENV: &str = "STRATA_SIGNAL_STATS";

/// 4-way submission wall-time split (microseconds).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SubmissionSplitUs {
    pub record_us: u64,
    pub translate_us: u64,
    pub barrier_us: u64,
    pub submit_us: u64,
}

impl SubmissionSplitUs {
    pub fn total_us(self) -> u64 {
        self.record_us + self.translate_us + self.barrier_us + self.submit_us
    }

    pub fn format_line(self) -> String {
        let total = self.total_us().max(1) as f64;
        format!(
            "submit_split: rec={:.1}% xlat={:.1}% bar={:.1}% sub={:.1}% ({} us)",
            self.record_us as f64 * 100.0 / total,
            self.translate_us as f64 * 100.0 / total,
            self.barrier_us as f64 * 100.0 / total,
            self.submit_us as f64 * 100.0 / total,
            self.total_us()
        )
    }
}

/// Memory copy & upload census (`rep movsb` / `SAFE_COPY` direct vs kernel fallback + size buckets, Item 7.2).
#[derive(Debug, Default)]
pub struct MemoryCopyCensus {
    pub rep_movsb_calls: AtomicU64,
    pub rep_movsb_bytes: AtomicU64,
    pub rpm_calls: AtomicU64,
    pub rpm_bytes: AtomicU64,
    pub safe_copy_direct_calls: AtomicU64,
    pub safe_copy_direct_bytes: AtomicU64,
    pub safe_copy_kernel_calls: AtomicU64,
    pub safe_copy_kernel_bytes: AtomicU64,
    pub safe_copy_faults: AtomicU64,
    pub upload_small_le_4k: AtomicU64,
    pub upload_med_le_64k: AtomicU64,
    pub upload_large_le_1m: AtomicU64,
    pub upload_huge_gt_1m: AtomicU64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryCopyCensusSnapshot {
    pub rep_movsb_calls: u64,
    pub rep_movsb_bytes: u64,
    pub rpm_calls: u64,
    pub rpm_bytes: u64,
    pub safe_copy_direct_calls: u64,
    pub safe_copy_direct_bytes: u64,
    pub safe_copy_kernel_calls: u64,
    pub safe_copy_kernel_bytes: u64,
    pub safe_copy_faults: u64,
    pub upload_small_le_4k: u64,
    pub upload_med_le_64k: u64,
    pub upload_large_le_1m: u64,
    pub upload_huge_gt_1m: u64,
}

#[allow(dead_code)]
impl MemoryCopyCensus {
    pub fn record_rep_movsb(&self, bytes: u64) {
        self.rep_movsb_calls.fetch_add(1, Ordering::Relaxed);
        self.rep_movsb_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.safe_copy_direct_calls.fetch_add(1, Ordering::Relaxed);
        self.safe_copy_direct_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        self.bucket_upload(bytes);
    }

    pub fn record_rpm(&self, bytes: u64) {
        self.rpm_calls.fetch_add(1, Ordering::Relaxed);
        self.rpm_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.safe_copy_kernel_calls.fetch_add(1, Ordering::Relaxed);
        self.safe_copy_kernel_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        self.bucket_upload(bytes);
    }

    /// Record a direct `SAFE_COPY` (`rep movsb`) transfer without faulting.
    pub fn record_safe_copy_direct(&self, bytes: u64) {
        self.safe_copy_direct_calls.fetch_add(1, Ordering::Relaxed);
        self.safe_copy_direct_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        self.bucket_upload(bytes);
    }

    /// Record a `SAFE_COPY` fallback to kernel copy (`ReadProcessMemory`), optionally counting a fault.
    pub fn record_safe_copy_kernel_fallback(&self, bytes: u64, faulted: bool) {
        self.safe_copy_kernel_calls.fetch_add(1, Ordering::Relaxed);
        self.safe_copy_kernel_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        if faulted {
            self.safe_copy_faults.fetch_add(1, Ordering::Relaxed);
        }
        self.bucket_upload(bytes);
    }

    fn bucket_upload(&self, bytes: u64) {
        if bytes <= 4 * 1024 {
            self.upload_small_le_4k.fetch_add(1, Ordering::Relaxed);
        } else if bytes <= 64 * 1024 {
            self.upload_med_le_64k.fetch_add(1, Ordering::Relaxed);
        } else if bytes <= 1024 * 1024 {
            self.upload_large_le_1m.fetch_add(1, Ordering::Relaxed);
        } else {
            self.upload_huge_gt_1m.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn snapshot(&self) -> MemoryCopyCensusSnapshot {
        MemoryCopyCensusSnapshot {
            rep_movsb_calls: self.rep_movsb_calls.load(Ordering::Relaxed),
            rep_movsb_bytes: self.rep_movsb_bytes.load(Ordering::Relaxed),
            rpm_calls: self.rpm_calls.load(Ordering::Relaxed),
            rpm_bytes: self.rpm_bytes.load(Ordering::Relaxed),
            safe_copy_direct_calls: self.safe_copy_direct_calls.load(Ordering::Relaxed),
            safe_copy_direct_bytes: self.safe_copy_direct_bytes.load(Ordering::Relaxed),
            safe_copy_kernel_calls: self.safe_copy_kernel_calls.load(Ordering::Relaxed),
            safe_copy_kernel_bytes: self.safe_copy_kernel_bytes.load(Ordering::Relaxed),
            safe_copy_faults: self.safe_copy_faults.load(Ordering::Relaxed),
            upload_small_le_4k: self.upload_small_le_4k.load(Ordering::Relaxed),
            upload_med_le_64k: self.upload_med_le_64k.load(Ordering::Relaxed),
            upload_large_le_1m: self.upload_large_le_1m.load(Ordering::Relaxed),
            upload_huge_gt_1m: self.upload_huge_gt_1m.load(Ordering::Relaxed),
        }
    }
}

/// Per-frame submission refresh telemetry splitting actual copy time vs. sifting overhead (Item 7.2).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SubmissionRefreshTelemetry {
    pub copy_us: u64,
    pub sift_us: u64,
    pub total_copies: u64,
    pub total_bytes: u64,
}

#[allow(dead_code)]
impl SubmissionRefreshTelemetry {
    pub fn total_us(self) -> u64 {
        self.copy_us.saturating_add(self.sift_us)
    }

    /// Formats the per-frame `copies_line` splitting submission refresh into copy vs. sift
    /// alongside direct `SAFE_COPY` vs. kernel fallback bytes and fault counts.
    pub fn copies_line(self, census: &MemoryCopyCensusSnapshot) -> String {
        let total = self.total_us().max(1) as f64;
        let copy_pct = self.copy_us as f64 * 100.0 / total;
        let sift_pct = self.sift_us as f64 * 100.0 / total;
        format!(
            "copies: n={} {:.2} MiB | refresh={} us (copy={} us {:.1}%, sift={} us {:.1}%) | safe_copy: direct={:.2} MiB ({}) kernel={:.2} MiB ({}) faults={}",
            self.total_copies,
            self.total_bytes as f64 / (1024.0 * 1024.0),
            self.total_us(),
            self.copy_us,
            copy_pct,
            self.sift_us,
            sift_pct,
            census.safe_copy_direct_bytes as f64 / (1024.0 * 1024.0),
            census.safe_copy_direct_calls,
            census.safe_copy_kernel_bytes as f64 / (1024.0 * 1024.0),
            census.safe_copy_kernel_calls,
            census.safe_copy_faults,
        )
    }
}

/// Single-line texture streaming telemetry snapshot.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TextureStreamTelemetry {
    pub resident_bytes: u64,
    pub budget_bytes: u64,
    pub upload_bytes_per_sec: u64,
    pub evictions: u64,
    pub stalls: u64,
}

impl TextureStreamTelemetry {
    pub fn format_one_line(self) -> String {
        format!(
            "tex_stream: resident={:.1} MiB budget={:.1} MiB upload={:.1} MiB/s evict={} stalls={}",
            self.resident_bytes as f64 / (1024.0 * 1024.0),
            self.budget_bytes as f64 / (1024.0 * 1024.0),
            self.upload_bytes_per_sec as f64 / (1024.0 * 1024.0),
            self.evictions,
            self.stalls
        )
    }
}

/// Fence signal/wait statistics gated by `STRATA_SIGNAL_STATS=1`.
#[derive(Debug, Default)]
pub struct SignalStats {
    pub signals: AtomicU64,
    pub waits: AtomicU64,
    pub early_signals: AtomicU64,
    pub wait_us_total: AtomicU64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalStatsSnapshot {
    pub enabled: bool,
    pub signals: u64,
    pub waits: u64,
    pub early_signals: u64,
    pub wait_us_total: u64,
}

impl SignalStats {
    pub fn enabled_from_env() -> bool {
        std::env::var(SIGNAL_STATS_ENV).as_deref() == Ok("1")
    }

    pub fn record_signal(&self, early: bool) {
        self.signals.fetch_add(1, Ordering::Relaxed);
        if early {
            self.early_signals.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[allow(dead_code)]
    pub fn record_wait(&self, wait_us: u64) {
        self.waits.fetch_add(1, Ordering::Relaxed);
        self.wait_us_total.fetch_add(wait_us, Ordering::Relaxed);
    }

    pub fn snapshot(&self, enabled: bool) -> SignalStatsSnapshot {
        SignalStatsSnapshot {
            enabled,
            signals: self.signals.load(Ordering::Relaxed),
            waits: self.waits.load(Ordering::Relaxed),
            early_signals: self.early_signals.load(Ordering::Relaxed),
            wait_us_total: self.wait_us_total.load(Ordering::Relaxed),
        }
    }
}

/// One live `--monitor` telemetry sample.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorSample {
    pub elapsed_s: f64,
    pub frame: u64,
    pub rendered_fps: f64,
    pub fg_fps: f64,
    pub frametime_ms: f64,
    pub submit_split: SubmissionSplitUs,
    pub tex_stream: TextureStreamTelemetry,
}

/// Live `--monitor` console/JSONL performance monitor.
pub struct LiveMonitor {
    enabled: bool,
    start: Instant,
    last_emit: Instant,
    jsonl: Option<BufWriter<File>>,
    pub samples_emitted: u64,
}

impl LiveMonitor {
    pub fn new(enabled: bool, jsonl_path: Option<&Path>) -> Result<Self, String> {
        let jsonl = match jsonl_path {
            Some(p) => {
                let f = File::create(p)
                    .map_err(|e| format!("failed to create monitor log {}: {e}", p.display()))?;
                Some(BufWriter::new(f))
            }
            None => None,
        };
        let now = Instant::now();
        Ok(Self {
            enabled,
            start: now,
            last_emit: now,
            jsonl,
            samples_emitted: 0,
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Emits a live monitor line at most once per second (or immediately if `force` is true).
    pub fn tick(
        &mut self,
        frame: u64,
        rendered_fps: f64,
        fg_fps: f64,
        frametime_ms: f64,
        submit_split: SubmissionSplitUs,
        tex_stream: TextureStreamTelemetry,
        force: bool,
    ) {
        if !self.enabled {
            return;
        }
        if !force && self.last_emit.elapsed().as_secs_f64() < 1.0 {
            return;
        }
        self.last_emit = Instant::now();
        let sample = MonitorSample {
            elapsed_s: self.start.elapsed().as_secs_f64(),
            frame,
            rendered_fps,
            fg_fps,
            frametime_ms,
            submit_split,
            tex_stream,
        };
        eprintln!(
            "[monitor t={:.1}s f={}] {:.1} FPS (FG {:.1}) {:.2}ms | {} | {}",
            sample.elapsed_s,
            sample.frame,
            sample.rendered_fps,
            sample.fg_fps,
            sample.frametime_ms,
            sample.submit_split.format_line(),
            sample.tex_stream.format_one_line()
        );
        if let Some(writer) = &mut self.jsonl {
            if let Ok(line) = serde_json::to_string(&sample) {
                let _ = writeln!(writer, "{line}");
                let _ = writer.flush();
            }
        }
        self.samples_emitted += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submission_split_and_texture_stream_format() {
        let split = SubmissionSplitUs {
            record_us: 400,
            translate_us: 300,
            barrier_us: 100,
            submit_us: 200,
        };
        assert_eq!(split.total_us(), 1000);
        let line = split.format_line();
        assert!(line.contains("rec=40.0%"));
        assert!(line.contains("sub=20.0%"));

        let tex = TextureStreamTelemetry {
            resident_bytes: 512 * 1024 * 1024,
            budget_bytes: 1024 * 1024 * 1024,
            upload_bytes_per_sec: 64 * 1024 * 1024,
            evictions: 3,
            stalls: 1,
        };
        let tline = tex.format_one_line();
        assert!(tline.contains("resident=512.0 MiB"));
        assert!(tline.contains("evict=3"));
    }

    #[test]
    fn memory_copy_census_and_signal_stats() {
        let census = MemoryCopyCensus::default();
        census.record_rep_movsb(2048);
        census.record_rpm(2 * 1024 * 1024);
        let snap = census.snapshot();
        assert_eq!(snap.rep_movsb_calls, 1);
        assert_eq!(snap.rpm_calls, 1);
        assert_eq!(snap.upload_small_le_4k, 1);
        assert_eq!(snap.upload_huge_gt_1m, 1);

        let sig = SignalStats::default();
        sig.record_signal(true);
        sig.record_wait(120);
        let ssnap = sig.snapshot(true);
        assert_eq!(ssnap.signals, 1);
        assert_eq!(ssnap.early_signals, 1);
        assert_eq!(ssnap.wait_us_total, 120);
    }

    #[test]
    fn submission_refresh_copies_line_splits_copy_vs_sift_and_safe_copy() {
        let census = MemoryCopyCensus::default();
        census.record_safe_copy_direct(1024 * 1024);
        census.record_safe_copy_kernel_fallback(512 * 1024, true);
        let snap = census.snapshot();
        assert_eq!(snap.safe_copy_direct_calls, 1);
        assert_eq!(snap.safe_copy_kernel_calls, 1);
        assert_eq!(snap.safe_copy_faults, 1);

        let refresh = SubmissionRefreshTelemetry {
            copy_us: 300,
            sift_us: 100,
            total_copies: 12,
            total_bytes: 1536 * 1024,
        };
        let line = refresh.copies_line(&snap);
        assert!(line.contains("copy=300 us 75.0%"));
        assert!(line.contains("sift=100 us 25.0%"));
        assert!(line.contains("faults=1"));
    }
}
