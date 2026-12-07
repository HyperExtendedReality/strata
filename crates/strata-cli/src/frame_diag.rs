//! Deep frame and visual diagnostics:
//! - `watchdraw` (`STRATA_WATCHDRAW`): draw-call filter & capture log
//! - `lightprobe` (`STRATA_LIGHTPROBE`): irradiance/SH probe NaN/Inf monitor
//! - `bake` / `texlate` (`STRATA_TEXLATE`): pipeline bake stalls & texture mip-streaming latency
//! - Unified summary for `flash`, `cardmeter`, `stall`, and `facewatch` events

use serde::{Deserialize, Serialize};

pub const WATCHDRAW_ENV: &str = "STRATA_WATCHDRAW";
pub const LIGHTPROBE_ENV: &str = "STRATA_LIGHTPROBE";
pub const TEXLATE_ENV: &str = "STRATA_TEXLATE";
/// Opt-in per-frame trace switch (`STRATA_FRAME_TRACE=1`, Item 7.1).
pub const FRAME_TRACE_ENV: &str = "STRATA_FRAME_TRACE";
/// Opt-in runtime XMem allocation census switch (`STRATA_CENSUS=1`, Item 7.1).
pub const CENSUS_ENV: &str = "STRATA_CENSUS";
/// Opt-in slow-frame (>150 ms) wait breakdown logger (`STRATA_SLOW_FRAMES=1`, Item 7.9).
pub const SLOW_FRAMES_ENV: &str = "STRATA_SLOW_FRAMES";
/// Threshold in milliseconds above which a frame is logged as a slow frame (Item 7.9).
pub const SLOW_FRAME_THRESHOLD_MS: f64 = 150.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchDrawHit {
    pub frame: u64,
    pub draw_index: u32,
    pub pso_hash: u64,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightProbeEvent {
    pub frame: u64,
    pub probe_id: u32,
    pub has_nan_or_inf: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TexLateEvent {
    pub resource_hash: u64,
    pub requested_frame: u64,
    pub resident_frame: u64,
    pub latency_frames: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrameDiagReport {
    pub watchdraw_filter: Option<String>,
    pub watchdraw_hits: Vec<WatchDrawHit>,
    pub lightprobe_events: Vec<LightProbeEvent>,
    pub texlate_events: Vec<TexLateEvent>,
    pub bake_stalls_ms: Vec<f64>,
    pub flash_anomalies: u64,
    pub cardmeter_peak_ms: f64,
    pub stall_count: u64,
    pub facewatch_alerts: u64,
}

#[allow(dead_code)]
#[derive(Debug, Default)]
pub struct FrameDiagSession {
    pub watchdraw_filter: Option<String>,
    pub lightprobe_enabled: bool,
    pub texlate_enabled: bool,
    pub report: FrameDiagReport,
}

#[allow(dead_code)]
impl FrameDiagSession {
    pub fn from_env() -> Self {
        let watchdraw_filter = std::env::var(WATCHDRAW_ENV)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let lightprobe_enabled = std::env::var(LIGHTPROBE_ENV).as_deref() == Ok("1");
        let texlate_enabled = std::env::var(TEXLATE_ENV).as_deref() == Ok("1");
        Self {
            report: FrameDiagReport {
                watchdraw_filter: watchdraw_filter.clone(),
                ..Default::default()
            },
            watchdraw_filter,
            lightprobe_enabled,
            texlate_enabled,
        }
    }

    pub fn record_watchdraw(&mut self, frame: u64, draw_index: u32, pso_hash: u64, note: &str) {
        if self.watchdraw_filter.is_none() {
            return;
        }
        self.report.watchdraw_hits.push(WatchDrawHit {
            frame,
            draw_index,
            pso_hash,
            note: note.to_string(),
        });
    }

    pub fn record_lightprobe(&mut self, frame: u64, probe_id: u32, samples: &[f32]) {
        if !self.lightprobe_enabled {
            return;
        }
        let has_nan_or_inf = samples.iter().any(|v| !v.is_finite());
        self.report.lightprobe_events.push(LightProbeEvent {
            frame,
            probe_id,
            has_nan_or_inf,
        });
    }

    pub fn record_texlate(
        &mut self,
        resource_hash: u64,
        requested_frame: u64,
        resident_frame: u64,
    ) {
        if !self.texlate_enabled {
            return;
        }
        let latency_frames = resident_frame.saturating_sub(requested_frame);
        self.report.texlate_events.push(TexLateEvent {
            resource_hash,
            requested_frame,
            resident_frame,
            latency_frames,
        });
    }

    pub fn record_bake_stall(&mut self, stall_ms: f64) {
        if stall_ms > 0.0 {
            self.report.bake_stalls_ms.push(stall_ms);
            if stall_ms >= 16.0 {
                self.report.stall_count += 1;
            }
        }
    }

    pub fn record_frame_health(
        &mut self,
        frametime_ms: f64,
        flash_detected: bool,
        face_alert: bool,
    ) {
        if frametime_ms > self.report.cardmeter_peak_ms {
            self.report.cardmeter_peak_ms = frametime_ms;
        }
        if frametime_ms > 50.0 {
            self.report.stall_count += 1;
        }
        if flash_detected {
            self.report.flash_anomalies += 1;
        }
        if face_alert {
            self.report.facewatch_alerts += 1;
        }
    }
}

/// Opt-in per-frame trace entry (`STRATA_FRAME_TRACE=1`, Item 7.1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameTraceEntry {
    pub frame: u64,
    pub total_ms: f64,
    pub draw_count: u32,
    pub dispatch_count: u32,
    pub barrier_count: u32,
    pub present_mode: String,
}

/// Opt-in per-frame trace session (`STRATA_FRAME_TRACE=1`, Item 7.1).
#[allow(dead_code)]
#[derive(Debug, Default)]
pub struct FrameTraceSession {
    pub enabled: bool,
    pub entries: Vec<FrameTraceEntry>,
}

#[allow(dead_code)]
impl FrameTraceSession {
    pub fn from_env() -> Self {
        let enabled = std::env::var(FRAME_TRACE_ENV)
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
            .unwrap_or(false);
        Self {
            enabled,
            entries: Vec::new(),
        }
    }

    pub fn record(&mut self, entry: FrameTraceEntry) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let line = format!(
            "[frame-trace] f={} total={:.2}ms draws={} dispatches={} barriers={} present={}",
            entry.frame,
            entry.total_ms,
            entry.draw_count,
            entry.dispatch_count,
            entry.barrier_count,
            entry.present_mode,
        );
        self.entries.push(entry);
        Some(line)
    }
}

/// Runtime XMem allocation census bucket (`STRATA_CENSUS=1`, Item 7.1).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct XmemBucketStats {
    pub alloc_count: u64,
    pub free_count: u64,
    pub live_bytes: u64,
    pub peak_bytes: u64,
}

/// Runtime XMem allocation census (`STRATA_CENSUS=1`, Item 7.1).
#[allow(dead_code)]
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct RuntimeXmemCensus {
    pub enabled: bool,
    pub buckets: std::collections::BTreeMap<String, XmemBucketStats>,
}

#[allow(dead_code)]
impl RuntimeXmemCensus {
    pub fn from_env() -> Self {
        let enabled = std::env::var(CENSUS_ENV)
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
            .unwrap_or(false);
        Self {
            enabled,
            buckets: std::collections::BTreeMap::new(),
        }
    }

    pub fn record_alloc(&mut self, category: &str, bytes: u64) {
        if !self.enabled {
            return;
        }
        let entry = self.buckets.entry(category.to_string()).or_default();
        entry.alloc_count += 1;
        entry.live_bytes = entry.live_bytes.saturating_add(bytes);
        if entry.live_bytes > entry.peak_bytes {
            entry.peak_bytes = entry.live_bytes;
        }
    }

    pub fn record_free(&mut self, category: &str, bytes: u64) {
        if !self.enabled {
            return;
        }
        let entry = self.buckets.entry(category.to_string()).or_default();
        entry.free_count += 1;
        entry.live_bytes = entry.live_bytes.saturating_sub(bytes);
    }

    pub fn total_live_bytes(&self) -> u64 {
        self.buckets.values().map(|b| b.live_bytes).sum()
    }

    pub fn format_summary(&self) -> String {
        let mut parts = Vec::new();
        for (k, v) in &self.buckets {
            parts.push(format!(
                "{}={:.2}MiB(peak {:.2}MiB, +{} -{})",
                k,
                v.live_bytes as f64 / (1024.0 * 1024.0),
                v.peak_bytes as f64 / (1024.0 * 1024.0),
                v.alloc_count,
                v.free_count
            ));
        }
        format!(
            "[xmem-census] total={:.2}MiB | {}",
            self.total_live_bytes() as f64 / (1024.0 * 1024.0),
            parts.join(", ")
        )
    }
}

/// Formats the startup build-version + executable SHA-256 banner (Item 7.1).
#[allow(dead_code)]
pub fn format_startup_banner(
    exe_path: &std::path::Path,
    build_version: &str,
) -> Result<String, String> {
    let bytes = std::fs::read(exe_path)
        .map_err(|e| format!("failed to read {}: {e}", exe_path.display()))?;
    let digest = crate::preflight::sha256_hex(&bytes);
    let name = exe_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown");
    Ok(format!(
        "[strata] version={} exe={} sha256={}",
        build_version.trim(),
        name,
        digest
    ))
}

/// Structured device-loss diagnostic report flushed unconditionally before exit (Item 7.4).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceLossReport {
    pub frame: u64,
    pub reason: String,
    pub vk_result: i32,
    pub last_pso_hash: Option<u64>,
    pub vram_used_mib: u64,
}

/// Writes, flushes, and syncs a device-loss diagnostic log unconditionally before exit (Item 7.4).
#[allow(dead_code)]
pub fn flush_device_loss_report(
    log_path: &std::path::Path,
    report: &DeviceLossReport,
) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)?;
    let line = serde_json::to_string(report).unwrap_or_else(|_| {
        format!(
            "{{\"frame\":{},\"reason\":\"{}\"}}",
            report.frame, report.reason
        )
    });
    writeln!(file, "{line}")?;
    file.flush()?;
    file.sync_all()?;
    Ok(())
}

/// Itemized wait causes for a slow frame (`> 150 ms`, `STRATA_SLOW_FRAMES=1`, Item 7.9).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SlowFrameCauses {
    pub resident_new_bytes: u64,
    pub card_mapped_new_bytes: u64,
    pub pipelines_loaded: u32,
    pub pipelines_compiled: u32,
    pub page_faults: u32,
}

/// Slow-frame (>150 ms) wait breakdown logger with a 10 s rolling average baseline (Item 7.9).
#[allow(dead_code)]
#[derive(Debug, Default)]
pub struct SlowFrameLogger {
    pub enabled: bool,
    pub threshold_ms: f64,
    /// `(timestamp_s, frame_ms)` samples within the 10-second rolling window.
    rolling_window: std::collections::VecDeque<(f64, f64)>,
    pub logged_lines: Vec<String>,
}

#[allow(dead_code)]
impl SlowFrameLogger {
    pub fn from_env() -> Self {
        let enabled = std::env::var(SLOW_FRAMES_ENV)
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
            .unwrap_or(false);
        Self {
            enabled,
            threshold_ms: SLOW_FRAME_THRESHOLD_MS,
            rolling_window: std::collections::VecDeque::new(),
            logged_lines: Vec::new(),
        }
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            threshold_ms: SLOW_FRAME_THRESHOLD_MS,
            rolling_window: std::collections::VecDeque::new(),
            logged_lines: Vec::new(),
        }
    }

    /// Computes the current 10-second rolling average frame time (ms).
    pub fn rolling_avg_ms(&self) -> f64 {
        if self.rolling_window.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.rolling_window.iter().map(|(_, ms)| *ms).sum();
        sum / self.rolling_window.len() as f64
    }

    /// Records a frame sample; if `enabled` and `frame_ms > threshold_ms`, logs and returns the breakdown line.
    pub fn record_frame(
        &mut self,
        frame: u64,
        elapsed_s: f64,
        frame_ms: f64,
        causes: SlowFrameCauses,
    ) -> Option<String> {
        let cutoff = elapsed_s - 10.0;
        while let Some(&(t, _)) = self.rolling_window.front() {
            if t < cutoff {
                self.rolling_window.pop_front();
            } else {
                break;
            }
        }
        let baseline_ms = self.rolling_avg_ms();
        self.rolling_window.push_back((elapsed_s, frame_ms));

        if !self.enabled || frame_ms <= self.threshold_ms {
            return None;
        }
        let line = format!(
            "[slow-frame] f={} {:.1}ms (10s_avg={:.1}ms) | resident_new={:.2}MiB card_mapped_new={:.2}MiB pso_load={} pso_compile={} page_faults={}",
            frame,
            frame_ms,
            baseline_ms,
            causes.resident_new_bytes as f64 / (1024.0 * 1024.0),
            causes.card_mapped_new_bytes as f64 / (1024.0 * 1024.0),
            causes.pipelines_loaded,
            causes.pipelines_compiled,
            causes.page_faults,
        );
        self.logged_lines.push(line.clone());
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_diag_records_watchdraw_lightprobe_texlate_and_health() {
        let mut sess = FrameDiagSession {
            watchdraw_filter: Some("pso:0x1234".into()),
            lightprobe_enabled: true,
            texlate_enabled: true,
            report: FrameDiagReport {
                watchdraw_filter: Some("pso:0x1234".into()),
                ..Default::default()
            },
        };
        sess.record_watchdraw(10, 4, 0x1234, "shadow-pass");
        sess.record_lightprobe(10, 1, &[1.0, f32::NAN, 0.5]);
        sess.record_texlate(0xdeadbeef, 10, 14);
        sess.record_bake_stall(22.5);
        sess.record_frame_health(55.0, true, false);

        assert_eq!(sess.report.watchdraw_hits.len(), 1);
        assert!(sess.report.lightprobe_events[0].has_nan_or_inf);
        assert_eq!(sess.report.texlate_events[0].latency_frames, 4);
        assert_eq!(sess.report.stall_count, 2);
        assert_eq!(sess.report.flash_anomalies, 1);
        assert_eq!(sess.report.cardmeter_peak_ms, 55.0);
    }

    #[test]
    fn frame_trace_xmem_census_and_startup_banner_work() {
        let mut trace = FrameTraceSession {
            enabled: true,
            entries: Vec::new(),
        };
        let line = trace
            .record(FrameTraceEntry {
                frame: 42,
                total_ms: 16.5,
                draw_count: 120,
                dispatch_count: 14,
                barrier_count: 22,
                present_mode: "FIFO".into(),
            })
            .expect("trace line");
        assert!(line.contains("f=42"));
        assert!(line.contains("draws=120"));

        let mut census = RuntimeXmemCensus {
            enabled: true,
            buckets: std::collections::BTreeMap::new(),
        };
        census.record_alloc("gpu_va", 4 * 1024 * 1024);
        census.record_alloc("gpu_va", 2 * 1024 * 1024);
        census.record_free("gpu_va", 2 * 1024 * 1024);
        assert_eq!(census.total_live_bytes(), 4 * 1024 * 1024);
        assert_eq!(census.buckets["gpu_va"].peak_bytes, 6 * 1024 * 1024);
        let summary = census.format_summary();
        assert!(summary.contains("gpu_va=4.00MiB"));

        let tmp = std::env::temp_dir().join(format!("strata_banner_{}.exe", std::process::id()));
        std::fs::write(&tmp, b"strata-test-exe").unwrap();
        let banner = format_startup_banner(&tmp, "0.1.0-test").unwrap();
        assert!(banner.contains("version=0.1.0-test"));
        assert!(banner.contains("sha256="));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn slow_frame_logger_and_device_loss_flush_work() {
        let mut logger = SlowFrameLogger::new(true);
        assert!(
            logger
                .record_frame(1, 1.0, 16.0, SlowFrameCauses::default())
                .is_none()
        );
        assert!(
            logger
                .record_frame(2, 2.0, 18.0, SlowFrameCauses::default())
                .is_none()
        );
        let line = logger
            .record_frame(
                3,
                3.0,
                185.5,
                SlowFrameCauses {
                    resident_new_bytes: 8 * 1024 * 1024,
                    card_mapped_new_bytes: 4 * 1024 * 1024,
                    pipelines_loaded: 2,
                    pipelines_compiled: 1,
                    page_faults: 7,
                },
            )
            .expect("slow frame line");
        assert!(line.contains("f=3 185.5ms"));
        assert!(line.contains("10s_avg=17.0ms"));
        assert!(line.contains("page_faults=7"));

        let tmp = std::env::temp_dir().join(format!("strata_devloss_{}.log", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        flush_device_loss_report(
            &tmp,
            &DeviceLossReport {
                frame: 99,
                reason: "VK_ERROR_DEVICE_LOST".into(),
                vk_result: -4,
                last_pso_hash: Some(0xdeadbeef),
                vram_used_mib: 6144,
            },
        )
        .unwrap();
        let contents = std::fs::read_to_string(&tmp).unwrap();
        assert!(contents.contains("VK_ERROR_DEVICE_LOST"));
        let _ = std::fs::remove_file(&tmp);
    }
}
