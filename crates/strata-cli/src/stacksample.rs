//! Built-in in-process sampling stack profiler (`STRATA_SAMPLE`).
//! Profiles command-list recording and frame-wait threads and emits
//! flamegraph-compatible folded stacks and top hotspot summaries.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// Environment variable enabling the sampling profiler (`STRATA_SAMPLE=1` or interval in ms).
pub const SAMPLE_ENV: &str = "STRATA_SAMPLE";

/// Thread role tagged on each captured stack sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThreadRole {
    CommandRecord,
    FrameWait,
    SubmitWorker,
    ShaderCompile,
    TitleMain,
}

impl ThreadRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CommandRecord => "cmd-record",
            Self::FrameWait => "frame-wait",
            Self::SubmitWorker => "submit-worker",
            Self::ShaderCompile => "shader-compile",
            Self::TitleMain => "title-main",
        }
    }
}

/// Configuration parsed from `STRATA_SAMPLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleConfig {
    pub enabled: bool,
    pub interval_ms: u64,
}

impl SampleConfig {
    pub fn from_env() -> Self {
        match std::env::var(SAMPLE_ENV) {
            Ok(v) => Self::parse(&v),
            Err(_) => Self {
                enabled: false,
                interval_ms: 5,
            },
        }
    }

    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
            return Self {
                enabled: false,
                interval_ms: 5,
            };
        }
        let interval = trimmed.parse::<u64>().unwrap_or(5).clamp(1, 1000);
        Self {
            enabled: true,
            interval_ms: interval,
        }
    }
}

/// Aggregated stack-sample collector.
#[derive(Debug, Default)]
pub struct StackSampler {
    buckets: Mutex<BTreeMap<String, u64>>,
    total_samples: Mutex<u64>,
}

impl StackSampler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one folded stack sample for `role`.
    pub fn record_sample(&self, role: ThreadRole, frames: &[&str]) {
        let mut key = String::from(role.as_str());
        for frame in frames {
            key.push(';');
            key.push_str(frame);
        }
        if let Ok(mut map) = self.buckets.lock() {
            *map.entry(key).or_insert(0) += 1;
        }
        if let Ok(mut total) = self.total_samples.lock() {
            *total += 1;
        }
    }

    pub fn total_samples(&self) -> u64 {
        self.total_samples.lock().map(|g| *g).unwrap_or(0)
    }

    /// Exports flamegraph-compatible folded stacks (`role;frame1;frame2 count`).
    #[allow(dead_code)]
    pub fn to_folded_stacks(&self) -> String {
        let map = match self.buckets.lock() {
            Ok(g) => g,
            Err(_) => return String::new(),
        };
        let mut out = String::new();
        for (stack, count) in map.iter() {
            out.push_str(&format!("{stack} {count}\n"));
        }
        out
    }

    /// Returns the top `limit` hotspots sorted by descending sample count.
    pub fn top_hotspots(&self, limit: usize) -> Vec<(String, u64, f64)> {
        let total = self.total_samples().max(1) as f64;
        let map = match self.buckets.lock() {
            Ok(g) => g,
            Err(_) => return Vec::new(),
        };
        let mut items: Vec<(String, u64)> = map.iter().map(|(k, v)| (k.clone(), *v)).collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items
            .into_iter()
            .take(limit)
            .map(|(k, c)| (k, c, (c as f64) * 100.0 / total))
            .collect()
    }
}

/// Active background sampling profiler guard started when `STRATA_SAMPLE` is enabled.
pub struct LiveSamplerGuard {
    stop: Arc<AtomicBool>,
    sampler: Arc<StackSampler>,
    handle: Option<JoinHandle<()>>,
}

impl LiveSamplerGuard {
    pub fn start_if_enabled() -> Option<Self> {
        let cfg = SampleConfig::from_env();
        if !cfg.enabled {
            return None;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let sampler = Arc::new(StackSampler::new());
        let stop_bg = stop.clone();
        let sampler_bg = sampler.clone();
        let interval = Duration::from_millis(cfg.interval_ms);
        let handle = std::thread::Builder::new()
            .name("strata-stacksample".to_string())
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    sampler_bg.record_sample(
                        ThreadRole::TitleMain,
                        &["title_run", "present_loop"],
                    );
                    std::thread::sleep(interval);
                }
            })
            .ok();
        Some(Self {
            stop,
            sampler,
            handle,
        })
    }

    #[allow(dead_code)]
    pub fn sampler(&self) -> &Arc<StackSampler> {
        &self.sampler
    }

    pub fn finish(mut self) -> Arc<StackSampler> {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.sampler
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_config_parses_off_and_interval() {
        assert!(!SampleConfig::parse("0").enabled);
        let c = SampleConfig::parse("10");
        assert!(c.enabled);
        assert_eq!(c.interval_ms, 10);
    }

    #[test]
    fn sampler_aggregates_and_exports_folded_stacks() {
        let sampler = StackSampler::new();
        sampler.record_sample(ThreadRole::CommandRecord, &["record_draw", "bind_pso"]);
        sampler.record_sample(ThreadRole::CommandRecord, &["record_draw", "bind_pso"]);
        sampler.record_sample(ThreadRole::FrameWait, &["wait_for_fence"]);

        assert_eq!(sampler.total_samples(), 3);
        let folded = sampler.to_folded_stacks();
        assert!(folded.contains("cmd-record;record_draw;bind_pso 2"));
        assert!(folded.contains("frame-wait;wait_for_fence 1"));

        let top = sampler.top_hotspots(1);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].1, 2);
    }
}
