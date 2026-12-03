use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use strata_gpu::perf::{self, FrameCounters};

/// Benchmark summary of successive visible-frame intervals.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BenchmarkSummary {
    pub frames: usize,
    pub median_fps: Option<f64>,
    pub p1_low_fps: Option<f64>,
    pub p5_low_fps: Option<f64>,
    pub freeze_count: usize,
    pub digest_hex: String,
}

impl BenchmarkSummary {
    pub fn from_frame_times_ms(ms: &[f64]) -> Self {
        if ms.is_empty() {
            return Self {
                frames: 0,
                median_fps: None,
                p1_low_fps: None,
                p5_low_fps: None,
                freeze_count: 0,
                digest_hex: "0000000000000000".into(),
            };
        }
        let mut sorted = ms.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let med_ms = (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0;
        let p99_ms = sorted[(n as f64 * 0.99).ceil() as usize - 1];
        let p95_ms = sorted[(n as f64 * 0.95).ceil() as usize - 1];
        let freeze_count = sorted.iter().filter(|&&t| t > 100.0).count();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &t in ms {
            for b in t.to_bits().to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        Self {
            frames: n,
            median_fps: Some(1000.0 / med_ms.max(0.001)),
            p1_low_fps: Some(1000.0 / p99_ms.max(0.001)),
            p5_low_fps: Some(1000.0 / p95_ms.max(0.001)),
            freeze_count,
            digest_hex: format!("{h:016x}"),
        }
    }
}

/// Standardized `BM-v1` benchmark report schema for cross-build comparisons.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BmV1Report {
    pub schema: String,
    pub build_id: String,
    pub adapter: String,
    pub scene: String,
    pub frames: usize,
    pub median_fps: Option<f64>,
    pub p1_low_fps: Option<f64>,
    pub p5_low_fps: Option<f64>,
    pub freeze_count: usize,
    pub digest_hex: String,
}

impl BmV1Report {
    pub const SCHEMA_VERSION: &'static str = "BM-v1";

    pub fn from_summary(
        build_id: impl Into<String>,
        adapter: impl Into<String>,
        scene: impl Into<String>,
        summary: &BenchmarkSummary,
    ) -> Self {
        Self {
            schema: Self::SCHEMA_VERSION.to_string(),
            build_id: build_id.into(),
            adapter: adapter.into(),
            scene: scene.into(),
            frames: summary.frames,
            median_fps: summary.median_fps,
            p1_low_fps: summary.p1_low_fps,
            p5_low_fps: summary.p5_low_fps,
            freeze_count: summary.freeze_count,
            digest_hex: summary.digest_hex.clone(),
        }
    }
}

/// Timed A/B switch toggle parsed from `STRATA_AB=<seconds>`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct TimedAbToggle {
    pub interval_secs: u64,
    pub enabled_a: bool,
}

#[allow(dead_code)]
impl TimedAbToggle {
    pub fn from_env() -> Option<Self> {
        let secs = std::env::var("STRATA_AB").ok()?.parse::<u64>().ok()?;
        (secs > 0).then_some(Self {
            interval_secs: secs,
            enabled_a: true,
        })
    }
}

pub struct RunMetrics {
    start: Instant,
    last_present: Option<f64>,
    first_visible: Option<f64>,
    native_intervals: Vec<f64>,
    last_native: Option<(u64, u64)>,
    shown: u64,
    pub peak_texture_heap_usage_bytes: u64,
    pub peak_texture_resident_bytes: u64,
    pub present_sampled_work: FrameCounters,
    pub ab_toggle: Option<TimedAbToggle>,
    pub no_draws_mode: bool,
    csv: Option<File>,
    pub csv_error: Option<io::Error>,
}

impl RunMetrics {
    pub fn new(csv: Option<&Path>) -> io::Result<Self> {
        let ab_toggle = TimedAbToggle::from_env();
        let no_draws_mode = strata_gpu::graphics::no_draws_enabled();
        let csv = csv.map(|path| {
            let mut file = File::create_new(path)?;
            writeln!(file, "present,elapsed_ms,interval_ms,shown,preparation_ns,fence_wait_ns,graphics_gpu_ns,upload_bytes,readback_bytes,pipeline_creation_ns,pipeline_errors,binding_errors,predicated_commands,present_errors,texture_heap_usage_bytes,texture_heap_budget_bytes,commit_available_bytes,texture_resident_bytes,oldest_upload_ms,native_queued,generated_queued,windowed_skips,native_queue_interval_ms")?;
            Ok::<_, io::Error>(file)
        }).transpose()?;
        Ok(Self {
            start: Instant::now(),
            last_present: None,
            first_visible: None,
            native_intervals: Vec::new(),
            last_native: None,
            shown: 0,
            peak_texture_heap_usage_bytes: 0,
            peak_texture_resident_bytes: 0,
            present_sampled_work: FrameCounters::default(),
            ab_toggle,
            no_draws_mode,
            csv,
            csv_error: None,
        })
    }

    /// Returns `true` when `STRATA_NO_DRAWS=1` CPU ceiling profiling is active.
    #[allow(dead_code)]
    pub fn cpu_ceiling_profiler_active(&self) -> bool {
        self.no_draws_mode
    }

    #[allow(dead_code)]
    pub fn ab_is_variant_a(&self) -> Option<bool> {
        let ab = self.ab_toggle?;
        let elapsed = self.start.elapsed().as_secs();
        Some(((elapsed / ab.interval_secs.max(1)) % 2) == 0)
    }

    pub fn present(
        &mut self,
        frame: u64,
        shown: u64,
        events: strata_hle::thunks::PresentEventCounts,
    ) {
        let elapsed = self.start.elapsed().as_secs_f64() * 1_000.0;
        let interval = self
            .last_present
            .replace(elapsed)
            .map(|last| elapsed - last);
        let visible = shown > self.shown;
        if visible {
            self.first_visible.get_or_insert(elapsed);
            self.shown = shown;
        }
        let mut native_interval = None;
        if let Some(timestamp) = events.last_native_queued_ns
            && self
                .last_native
                .is_none_or(|(previous, _)| events.native_queued > previous)
        {
            let prior = self.last_native.replace((events.native_queued, timestamp));
            if let Some((previous, then)) = prior
                && events.native_queued == previous + 1
                && timestamp > then
            {
                let milliseconds = (timestamp - then) as f64 / 1_000_000.0;
                self.native_intervals.push(milliseconds);
                native_interval = Some(milliseconds);
            }
        }
        let counters = perf::sample();
        self.present_sampled_work.add_sample(&counters);
        let pressure = strata_hle::pipeline_cache::streaming_stats();
        self.peak_texture_heap_usage_bytes =
            self.peak_texture_heap_usage_bytes.max(pressure.heap_usage);
        self.peak_texture_resident_bytes = self
            .peak_texture_resident_bytes
            .max(pressure.resident_bytes);
        if let Some(csv) = &mut self.csv {
            let FrameCounters {
                preparation_ns,
                fence_wait_ns,
                graphics_gpu_ns,
                upload_bytes,
                readback_bytes,
                pipeline_creation_ns,
                pipeline_errors,
                binding_errors,
                predicated_commands,
                present_errors,
            } = counters;
            let interval = interval.map_or_else(String::new, |ms| format!("{ms:.6}"));
            let native_interval = native_interval.map_or_else(String::new, |ms| format!("{ms:.6}"));
            let row = format!(
                "{frame},{elapsed:.6},{interval},{},{preparation_ns},{fence_wait_ns},{graphics_gpu_ns},{upload_bytes},{readback_bytes},{pipeline_creation_ns},{pipeline_errors},{binding_errors},{predicated_commands},{present_errors},{},{},{},{},{},{},{},{},{native_interval}\n",
                u8::from(visible),
                pressure.heap_usage,
                pressure.heap_budget,
                pressure.commit_available,
                pressure.resident_bytes,
                pressure.oldest_upload_ms,
                events.native_queued,
                events.generated_queued,
                events.windowed_skips,
            );
            if let Err(error) = csv.write_all(row.as_bytes()) {
                self.csv_error = Some(error);
                self.csv = None;
            }
        }
    }

    pub fn first_visible_ms(&self) -> Option<f64> {
        self.first_visible
    }

    pub fn native_intervals(&self) -> &[f64] {
        &self.native_intervals
    }
}

/// Minimum draw calls per frame to classify as active gameplay (Item 62).
#[allow(dead_code)]
pub const GAMEPLAY_DRAWS_MIN: u64 = 200;

/// Returns `true` when a frame has enough draws to count as active gameplay.
#[allow(dead_code)]
pub const fn is_gameplay_frame(draw_count: u64) -> bool {
    draw_count >= GAMEPLAY_DRAWS_MIN
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_summary_and_ab_toggle() {
        let times = [16.0, 16.0, 16.0, 16.0, 120.0];
        let s1 = BenchmarkSummary::from_frame_times_ms(&times);
        let s2 = BenchmarkSummary::from_frame_times_ms(&times);
        assert_eq!(s1.frames, 5);
        assert_eq!(s1.freeze_count, 1);
        assert_eq!(s1.digest_hex, s2.digest_hex);
        assert_eq!(s1.median_fps, Some(62.5));
        assert_eq!(BenchmarkSummary::from_frame_times_ms(&[]).median_fps, None);
        assert_eq!(
            BenchmarkSummary::from_frame_times_ms(&[10.0, 30.0]).median_fps,
            Some(50.0)
        );

        let _ = TimedAbToggle::from_env();
    }

    #[test]
    fn bm_v1_report_round_trip() {
        let times = [16.0, 16.0, 16.0, 16.0, 120.0];
        let summary = BenchmarkSummary::from_frame_times_ms(&times);
        let report = BmV1Report::from_summary("0.1.0", "MockGPU", "scene_a.exe", &summary);
        assert_eq!(report.schema, BmV1Report::SCHEMA_VERSION);
        assert_eq!(report.schema, "BM-v1");
        assert_eq!(report.build_id, "0.1.0");
        assert_eq!(report.adapter, "MockGPU");
        assert_eq!(report.scene, "scene_a.exe");
        assert_eq!(report.frames, summary.frames);
        assert_eq!(report.median_fps, summary.median_fps);
        assert_eq!(report.p1_low_fps, summary.p1_low_fps);
        assert_eq!(report.p5_low_fps, summary.p5_low_fps);
        assert_eq!(report.freeze_count, summary.freeze_count);
        assert_eq!(report.digest_hex, summary.digest_hex);

        let json = serde_json::to_string(&report).expect("serialize BmV1Report");
        let decoded: BmV1Report = serde_json::from_str(&json).expect("deserialize BmV1Report");
        assert_eq!(decoded.schema, "BM-v1");
        assert_eq!(decoded.frames, 5);
        assert_eq!(decoded.freeze_count, 1);
        assert_eq!(decoded.digest_hex, summary.digest_hex);

        let empty_summary = BenchmarkSummary::from_frame_times_ms(&[]);
        let empty_report =
            BmV1Report::from_summary("0.1.0", "unknown", "empty.exe", &empty_summary);
        assert_eq!(empty_report.frames, 0);
        assert_eq!(empty_report.median_fps, None);
    }
}
