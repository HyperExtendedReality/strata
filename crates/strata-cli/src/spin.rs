//! Automated camera spin / spin-cycle bench (`STRATA_SPIN`, `STRATA_SPIN_CYCLE`)
//! and housekeeper / pool-mirror timeline spans (Item 7.5).

use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

pub const SPIN_ENV: &str = "STRATA_SPIN";
pub const SPIN_CYCLE_ENV: &str = "STRATA_SPIN_CYCLE";

/// Active phase in a spin-cycle benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpinPhase {
    Still,
    Spin,
}

/// Configuration for synthetic camera spin benchmarking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinBenchConfig {
    pub enabled: bool,
    /// Horizontal right-stick deflection in `[-1.0, 1.0]`.
    pub yaw_rate: f32,
    /// Optional alternating cycle duration (seconds per Spin/Still phase). `None` = continuous spin.
    pub cycle_secs: Option<f64>,
}

impl Default for SpinBenchConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            yaw_rate: 0.65,
            cycle_secs: None,
        }
    }
}

impl SpinBenchConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var(SPIN_ENV) {
            let trimmed = v.trim();
            if matches!(trimmed, "1" | "true" | "TRUE" | "on") {
                cfg.enabled = true;
            } else if let Ok(rate) = trimmed.parse::<f32>() {
                if rate.abs() > 0.0 {
                    cfg.enabled = true;
                    cfg.yaw_rate = rate.clamp(-1.0, 1.0);
                }
            }
        }
        if let Ok(v) =
            std::env::var(SPIN_CYCLE_ENV)
        {
            if let Ok(secs) = v.trim().parse::<f64>() {
                if secs > 0.0 {
                    cfg.enabled = true;
                    cfg.cycle_secs = Some(secs);
                }
            }
        }
        cfg
    }
}

/// Stateful synthetic camera-spin controller.
#[derive(Debug)]
pub struct SpinBenchController {
    cfg: SpinBenchConfig,
    start: Instant,
    last_phase: SpinPhase,
}

impl SpinBenchController {
    pub fn new(cfg: SpinBenchConfig) -> Self {
        Self {
            cfg,
            start: Instant::now(),
            last_phase: SpinPhase::Still,
        }
    }

    pub fn from_env() -> Self {
        Self::new(SpinBenchConfig::from_env())
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    /// Evaluates the current synthetic right-stick `(x, y)` deflection at `elapsed`.
    pub fn sample_at(&mut self, elapsed: Duration) -> (SpinPhase, f32, f32) {
        if !self.cfg.enabled {
            self.last_phase = SpinPhase::Still;
            return (SpinPhase::Still, 0.0, 0.0);
        }
        let phase = match self.cfg.cycle_secs {
            Some(period) if period > 0.0 => {
                let bucket = (elapsed.as_secs_f64() / period).floor() as u64;
                if bucket % 2 == 0 {
                    SpinPhase::Spin
                } else {
                    SpinPhase::Still
                }
            }
            _ => SpinPhase::Spin,
        };
        self.last_phase = phase;
        match phase {
            SpinPhase::Spin => (phase, self.cfg.yaw_rate, 0.0),
            SpinPhase::Still => (phase, 0.0, 0.0),
        }
    }

    pub fn tick(&mut self) -> (SpinPhase, f32, f32) {
        self.sample_at(self.start.elapsed())
    }
}

/// Category for runtime timeline spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimelineSpanKind {
    Housekeeper,
    PoolMirror,
    SpinPhase,
}

/// A single recorded timeline span (microseconds from session start).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineSpan {
    pub kind: TimelineSpanKind,
    pub name: String,
    pub start_us: u64,
    pub dur_us: u64,
}

/// Bounded recorder for housekeeper, pool-mirror, and spin-phase timeline spans.
#[derive(Debug, Default)]
pub struct TimelineSpanRecorder {
    spans: Vec<TimelineSpan>,
    max_spans: usize,
}

impl TimelineSpanRecorder {
    pub fn new(max_spans: usize) -> Self {
        Self {
            spans: Vec::new(),
            max_spans: max_spans.max(1),
        }
    }

    pub fn record(&mut self, kind: TimelineSpanKind, name: impl Into<String>, start_us: u64, dur_us: u64) {
        if self.spans.len() >= self.max_spans {
            self.spans.remove(0);
        }
        self.spans.push(TimelineSpan {
            kind,
            name: name.into(),
            start_us,
            dur_us,
        });
    }

    pub fn spans(&self) -> &[TimelineSpan] {
        &self.spans
    }

    /// Exports recorded spans as a Chrome Trace Event Format JSON string.
    pub fn to_chrome_trace_json(&self) -> String {
        let events: Vec<serde_json::Value> = self
            .spans
            .iter()
            .map(|s| {
                let cat = match s.kind {
                    TimelineSpanKind::Housekeeper => "housekeeper",
                    TimelineSpanKind::PoolMirror => "pool_mirror",
                    TimelineSpanKind::SpinPhase => "spin_bench",
                };
                serde_json::json!({
                    "name": s.name,
                    "cat": cat,
                    "ph": "X",
                    "ts": s.start_us,
                    "dur": s.dur_us,
                    "pid": 1,
                    "tid": 1
                })
            })
            .collect();
        serde_json::to_string_pretty(&serde_json::json!({ "traceEvents": events }))
            .unwrap_or_else(|_| "{\"traceEvents\":[]}".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_cycle_alternates_between_spin_and_still() {
        let mut ctrl = SpinBenchController::new(SpinBenchConfig {
            enabled: true,
            yaw_rate: 0.5,
            cycle_secs: Some(5.0),
        });
        assert_eq!(ctrl.sample_at(Duration::from_secs(1)), (SpinPhase::Spin, 0.5, 0.0));
        assert_eq!(ctrl.sample_at(Duration::from_secs(6)), (SpinPhase::Still, 0.0, 0.0));
        assert_eq!(ctrl.sample_at(Duration::from_secs(11)), (SpinPhase::Spin, 0.5, 0.0));
    }

    #[test]
    fn timeline_recorder_exports_chrome_trace() {
        let mut rec = TimelineSpanRecorder::new(4);
        rec.record(TimelineSpanKind::Housekeeper, "evict_lru", 1000, 250);
        rec.record(TimelineSpanKind::PoolMirror, "sync_staging", 1500, 420);
        let json = rec.to_chrome_trace_json();
        assert!(json.contains("\"housekeeper\""));
        assert!(json.contains("\"pool_mirror\""));
        assert!(json.contains("\"evict_lru\""));
    }
}
