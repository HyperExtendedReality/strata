//! Hot A/B switch file (`STRATA_HOT_AB`) for live runtime toggling without restart.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Environment variable pointing to the hot-reloaded A/B switch file.
pub const HOT_AB_ENV: &str = "STRATA_HOT_AB";
/// Environment variable enabling in-session async compute A/B toggling (`STRATA_ASYNC_AB=<secs>`, Item 7.8).
pub const ASYNC_AB_ENV: &str = "STRATA_ASYNC_AB";
/// Minimum phase duration in seconds for `STRATA_ASYNC_AB`.
pub const ASYNC_AB_MIN_INTERVAL_SECS: u64 = 5;

/// Diff entry emitted when a hot A/B switch changes value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchChange {
    pub key: String,
    pub old_value: Option<String>,
    pub new_value: Option<String>,
}

/// Live-reloading key=value switch table backed by a file on disk.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct HotAbSwitches {
    path: PathBuf,
    last_mtime: Option<SystemTime>,
    values: BTreeMap<String, String>,
    active_side_b: bool,
}

#[allow(dead_code)]
impl HotAbSwitches {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            last_mtime: None,
            values: BTreeMap::new(),
            active_side_b: false,
        }
    }

    pub fn from_env() -> Option<Self> {
        let raw = std::env::var(HOT_AB_ENV).ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(Self::new(trimmed))
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn toggle_side(&mut self) -> bool {
        self.active_side_b = !self.active_side_b;
        self.active_side_b
    }

    pub fn is_side_b(&self) -> bool {
        self.active_side_b
    }

    /// Parses `KEY=VALUE` lines (ignoring `#` comments and blank lines).
    pub fn parse_contents(contents: &str) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        for line in contents.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = trimmed.split_once('=') {
                let key = k.trim().to_string();
                let val = v.trim().to_string();
                if !key.is_empty() {
                    map.insert(key, val);
                }
            }
        }
        map
    }

    /// Reloads the file if its mtime changed (or on first load), returning all changed keys.
    pub fn poll_reload(&mut self) -> Result<Vec<SwitchChange>, String> {
        let meta = std::fs::metadata(&self.path)
            .map_err(|e| format!("failed to stat {}: {e}", self.path.display()))?;
        let mtime = meta.modified().ok();
        if self.last_mtime.is_some() && mtime == self.last_mtime {
            return Ok(Vec::new());
        }
        let raw = std::fs::read_to_string(&self.path)
            .map_err(|e| format!("failed to read {}: {e}", self.path.display()))?;
        let next = Self::parse_contents(&raw);
        let mut changes = Vec::new();
        for (k, v) in &next {
            let old = self.values.get(k);
            if old != Some(v) {
                changes.push(SwitchChange {
                    key: k.clone(),
                    old_value: old.cloned(),
                    new_value: Some(v.clone()),
                });
            }
        }
        for (k, old_v) in &self.values {
            if !next.contains_key(k) {
                changes.push(SwitchChange {
                    key: k.clone(),
                    old_value: Some(old_v.clone()),
                    new_value: None,
                });
            }
        }
        self.values = next;
        self.last_mtime = mtime;
        Ok(changes)
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(|s| s.as_str())
    }

    pub fn get_bool(&self, key: &str, default: bool) -> bool {
        match self.get(key) {
            Some("1") | Some("true") | Some("TRUE") | Some("on") => true,
            Some("0") | Some("false") | Some("FALSE") | Some("off") => false,
            _ => default,
        }
    }
}

/// Per-phase summary for in-session async compute A/B toggling (`STRATA_ASYNC_AB`, Item 7.8).
#[derive(Debug, Clone, PartialEq)]
pub struct AsyncAbPhaseStats {
    pub frames: usize,
    pub avg_fps: f64,
    pub ten_pct_low_fps: f64,
    pub one_pct_low_fps: f64,
    pub avg_draws_per_frame: f64,
}

/// In-session async compute A/B toggling session (`STRATA_ASYNC_AB=<secs>`, Item 7.8).
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct AsyncComputeAbSession {
    pub interval_secs: u64,
    pub async_compute_enabled: bool,
    last_toggle_s: f64,
    off_frametimes_ms: Vec<f64>,
    off_draws: Vec<u32>,
    on_frametimes_ms: Vec<f64>,
    on_draws: Vec<u32>,
}

#[allow(dead_code)]
impl AsyncComputeAbSession {
    pub fn from_env() -> Option<Self> {
        let raw = std::env::var(ASYNC_AB_ENV).ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
            return None;
        }
        let secs = trimmed
            .parse::<u64>()
            .unwrap_or(ASYNC_AB_MIN_INTERVAL_SECS)
            .max(ASYNC_AB_MIN_INTERVAL_SECS);
        Some(Self::new(secs))
    }

    pub fn new(interval_secs: u64) -> Self {
        Self {
            interval_secs: interval_secs.max(ASYNC_AB_MIN_INTERVAL_SECS),
            async_compute_enabled: false,
            last_toggle_s: 0.0,
            off_frametimes_ms: Vec::new(),
            off_draws: Vec::new(),
            on_frametimes_ms: Vec::new(),
            on_draws: Vec::new(),
        }
    }

    /// Records a frame and toggles async compute if `elapsed_s - last_toggle_s >= interval_secs`.
    /// Returns `Some(new_state)` when a phase toggle occurs.
    pub fn record_frame(&mut self, elapsed_s: f64, frametime_ms: f64, draws: u32) -> Option<bool> {
        if frametime_ms > 0.0 {
            if self.async_compute_enabled {
                self.on_frametimes_ms.push(frametime_ms);
                self.on_draws.push(draws);
            } else {
                self.off_frametimes_ms.push(frametime_ms);
                self.off_draws.push(draws);
            }
        }
        if elapsed_s - self.last_toggle_s >= self.interval_secs as f64 {
            self.last_toggle_s = elapsed_s;
            self.async_compute_enabled = !self.async_compute_enabled;
            return Some(self.async_compute_enabled);
        }
        None
    }

    fn summarize_phase(times: &[f64], draws: &[u32]) -> Option<AsyncAbPhaseStats> {
        if times.is_empty() {
            return None;
        }
        let avg_ms = times.iter().sum::<f64>() / times.len() as f64;
        let mut desc = times.to_vec();
        desc.sort_by(|a, b| b.total_cmp(a));
        let n_10 = ((desc.len() + 9) / 10).max(1);
        let n_1 = ((desc.len() + 99) / 100).max(1);
        let ten_pct_ms = desc[..n_10].iter().sum::<f64>() / n_10 as f64;
        let one_pct_ms = desc[..n_1].iter().sum::<f64>() / n_1 as f64;
        let avg_draws = if draws.is_empty() {
            0.0
        } else {
            draws.iter().map(|&d| d as f64).sum::<f64>() / draws.len() as f64
        };
        Some(AsyncAbPhaseStats {
            frames: times.len(),
            avg_fps: 1000.0 / avg_ms,
            ten_pct_low_fps: 1000.0 / ten_pct_ms,
            one_pct_low_fps: 1000.0 / one_pct_ms,
            avg_draws_per_frame: avg_draws,
        })
    }

    pub fn stats_off(&self) -> Option<AsyncAbPhaseStats> {
        Self::summarize_phase(&self.off_frametimes_ms, &self.off_draws)
    }

    pub fn stats_on(&self) -> Option<AsyncAbPhaseStats> {
        Self::summarize_phase(&self.on_frametimes_ms, &self.on_draws)
    }

    pub fn format_summary(&self) -> String {
        let fmt = |label: &str, s: Option<AsyncAbPhaseStats>| match s {
            Some(v) => format!(
                "{label}: avg={:.1}fps 10%={:.1}fps 1%={:.1}fps draws/f={:.1} (n={})",
                v.avg_fps, v.ten_pct_low_fps, v.one_pct_low_fps, v.avg_draws_per_frame, v.frames
            ),
            None => format!("{label}: no samples"),
        };
        format!(
            "[async-ab interval={}s] {} | {}",
            self.interval_secs,
            fmt("async=OFF", self.stats_off()),
            fmt("async=ON", self.stats_on()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hot_ab_polls_and_diffs_changes() {
        let dir = std::env::temp_dir().join(format!(
            "strata_hot_ab_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let file = dir.join("hot_ab.cfg");
        std::fs::write(&file, "# comment\nSTRATA_CAS=1\nSTRATA_FG=0\n").unwrap();

        let mut hot = HotAbSwitches::new(&file);
        let c1 = hot.poll_reload().unwrap();
        assert_eq!(c1.len(), 2);
        assert!(hot.get_bool("STRATA_CAS", false));
        assert!(!hot.get_bool("STRATA_FG", true));

        assert!(!hot.is_side_b());
        assert!(hot.toggle_side());
        assert!(hot.is_side_b());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_compute_ab_toggles_and_summarizes_phases() {
        let mut sess = AsyncComputeAbSession::new(2); // clamped to 5s
        assert_eq!(sess.interval_secs, 5);
        assert!(!sess.async_compute_enabled);
        assert_eq!(sess.record_frame(1.0, 20.0, 100), None);
        assert_eq!(sess.record_frame(5.0, 25.0, 110), Some(true));
        assert!(sess.async_compute_enabled);
        assert_eq!(sess.record_frame(6.0, 16.0, 120), None);
        assert_eq!(sess.record_frame(10.0, 18.0, 130), Some(false));

        let off = sess.stats_off().unwrap();
        let on = sess.stats_on().unwrap();
        assert_eq!(off.frames, 2);
        assert_eq!(on.frames, 2);
        assert!(on.avg_fps > off.avg_fps);
        let line = sess.format_summary();
        assert!(line.contains("async=OFF:"));
        assert!(line.contains("async=ON:"));
    }
}
