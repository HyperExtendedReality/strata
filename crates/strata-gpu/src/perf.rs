//! Opt-in, **strictly local-only** debugging counters sampled at the title's
//! PresentX boundary. Strata never transmits telemetry, metrics, or crash data
//! over any network; all reports stay on the local machine and scrub user paths.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static GRAPHICS_PIPELINES: Mutex<BTreeMap<u64, PipelineTiming>> = Mutex::new(BTreeMap::new());

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct PipelineTiming {
    pub draws: u64,
    pub timed_draws: u64,
    pub gpu_ns: u64,
}

/// Categorized GPU timestamp profiling bucket (`Builder`/`Walks`/`Other`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub enum GpuWorkCategory {
    Builder,
    Walks,
    Other,
}

/// 27-kind log2-nanosecond stall histogram for `report.json`.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct StallHistograms {
    pub buckets: [[u64; 32]; 27],
}

impl StallHistograms {
    pub fn record(&mut self, kind: usize, ns: u64) {
        if kind >= 27 {
            return;
        }
        let b = if ns == 0 {
            0
        } else {
            (63 - ns.leading_zeros()).min(31) as usize
        };
        self.buckets[kind][b] = self.buckets[kind][b].saturating_add(1);
    }
}

/// Head+tail bounded run log (10 MiB default: preserves first 25% startup
/// lines and keeps the latest 75% rolling tail).
#[derive(Debug, Clone)]
pub struct BoundedRunLog {
    head_cap: usize,
    tail_cap: usize,
    head: Vec<u8>,
    tail: std::collections::VecDeque<u8>,
}

impl Default for BoundedRunLog {
    fn default() -> Self {
        Self::new(10 * 1024 * 1024)
    }
}

impl BoundedRunLog {
    pub fn new(total_bytes: usize) -> Self {
        let head_cap = total_bytes / 4;
        let tail_cap = total_bytes.saturating_sub(head_cap);
        Self {
            head_cap,
            tail_cap,
            head: Vec::new(),
            tail: std::collections::VecDeque::new(),
        }
    }

    pub fn push_bytes(&mut self, data: &[u8]) {
        for &b in data {
            if self.head.len() < self.head_cap {
                self.head.push(b);
            } else if self.tail_cap > 0 {
                if self.tail.len() >= self.tail_cap {
                    self.tail.pop_front();
                }
                self.tail.push_back(b);
            }
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.head.len() + self.tail.len());
        out.extend_from_slice(&self.head);
        out.extend(self.tail.iter().copied());
        out
    }
}

fn profile_components(profile: &str) -> Option<Vec<&str>> {
    let parts: Vec<&str> = profile
        .split(['/', '\\'])
        .filter(|part| !part.is_empty())
        .collect();
    (parts.len() >= 2).then_some(parts)
}

fn component_end(text: &str, component: &str) -> Option<usize> {
    let mut rest = text.char_indices();
    let mut end = 0;
    for wanted in component.chars() {
        let (at, found) = rest.next()?;
        if !found.to_lowercase().eq(wanted.to_lowercase()) {
            return None;
        }
        end = at + found.len_utf8();
    }
    Some(end)
}

fn ends_profile_component(rest: &str) -> bool {
    let mut chars = rest.chars();
    match chars.next() {
        None => true,
        Some('.') => chars.next().is_none_or(char::is_whitespace),
        Some(c) => {
            c.is_whitespace()
                || matches!(
                    c,
                    '/' | '\\'
                        | '"'
                        | '\''
                        | '\0'
                        | ':'
                        | ','
                        | ';'
                        | ')'
                        | ']'
                        | '}'
                        | '<'
                        | '>'
                        | '|'
                        | '?'
                        | '*'
                )
        }
    }
}

fn redact_profile_path(input: &str, profile: &str) -> String {
    let Some(parts) = profile_components(profile) else {
        return input.to_owned();
    };
    let sep = ['/', '\\'];
    let mut out = String::with_capacity(input.len());
    let mut copied = 0;
    for (start, _) in input.char_indices() {
        if start < copied {
            continue;
        }
        if input[..start].ends_with(char::is_alphanumeric) {
            continue;
        }
        let mut at = start;
        let mut name_start = start;
        let mut matched = true;
        for (i, part) in parts.iter().enumerate() {
            if i > 0 {
                let after = input[at..].trim_start_matches(sep);
                if after.len() == input.len() - at {
                    matched = false;
                    break;
                }
                at = input.len() - after.len();
            }
            name_start = at;
            match component_end(&input[at..], part) {
                Some(len) => at += len,
                None => {
                    matched = false;
                    break;
                }
            }
        }
        if !matched || !ends_profile_component(&input[at..]) {
            continue;
        }
        out.push_str(&input[copied..name_start]);
        out.push_str("<USER>");
        copied = at;
    }
    out.push_str(&input[copied..]);
    out
}

fn own_profile_dir() -> Option<&'static str> {
    static PROFILE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    PROFILE
        .get_or_init(|| {
            std::env::var("USERPROFILE")
                .ok()
                .filter(|p| !p.trim().is_empty())
                .or_else(|| std::env::var("HOME").ok().filter(|p| !p.trim().is_empty()))
        })
        .as_deref()
}

/// Scrubs the user's exact `profile` directory (if supplied) as well as common
/// Windows (`C:\Users\<name>\`, JSON-escaped `\\Users\\<name>\\`) and Unix
/// (`/Users/<name>/`, `/home/<name>/`) usernames from crash/report logs.
pub fn scrub_sensitive_paths_with_profile(input: &str, profile: Option<&str>) -> String {
    let stage1 = match profile {
        Some(p) => redact_profile_path(input, p),
        None => input.to_owned(),
    };
    let mut out = String::with_capacity(stage1.len());
    let mut rest = stage1.as_str();
    while !rest.is_empty() {
        let next = ["\\\\Users\\\\", "\\Users\\", "/Users/", "/home/"]
            .iter()
            .filter_map(|marker| {
                let pos = rest.as_bytes().windows(marker.len()).position(|part| {
                    if *marker == "\\Users\\" || *marker == "\\\\Users\\\\" {
                        part.eq_ignore_ascii_case(marker.as_bytes())
                    } else {
                        part == marker.as_bytes()
                    }
                })?;
                Some((pos, marker.len()))
            })
            .min_by_key(|&(pos, _)| pos);
        let Some((pos, prefix_len)) = next else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..pos + prefix_len]);
        let after = &rest[pos + prefix_len..];
        let end = after
            .find(['\\', '/', '\n', '\r', '"', '\''])
            .unwrap_or(after.len());
        out.push_str("<USER>");
        rest = &after[end..];
    }
    out
}

/// Scrubs Windows (`C:\Users\<name>\`, custom `USERPROFILE`) and Unix
/// (`/home/<name>/`) usernames from crash/report logs before bundling.
pub fn scrub_sensitive_paths(input: &str) -> String {
    scrub_sensitive_paths_with_profile(input, own_profile_dir())
}

/// Optional interval (seconds) for aggregating dropped GPU work in local debug
/// reports (`STRATA_DROP_REPORT_SECONDS`).
pub fn drop_report_interval_secs() -> Option<u64> {
    crate::envx::var("STRATA_DROP_REPORT_SECONDS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v > 0)
}

pub fn record_graphics_pipeline(key: u64, gpu_ms: Option<f64>) {
    if !enabled() {
        return;
    }
    let mut timings = GRAPHICS_PIPELINES.lock().unwrap();
    if timings.len() >= 4096 && !timings.contains_key(&key) {
        return;
    }
    let timing = timings.entry(key).or_default();
    timing.draws += 1;
    if let Some(ms) = gpu_ms {
        timing.timed_draws += 1;
        timing.gpu_ns = timing.gpu_ns.saturating_add((ms * 1_000_000.0) as u64);
    }
}

pub fn graphics_pipeline_timings() -> BTreeMap<u64, PipelineTiming> {
    GRAPHICS_PIPELINES.lock().unwrap().clone()
}

#[derive(Debug, Default, serde::Serialize)]
pub struct FrameCounters {
    pub preparation_ns: u64,
    pub fence_wait_ns: u64,
    pub graphics_gpu_ns: u64,
    pub upload_bytes: u64,
    pub readback_bytes: u64,
    pub pipeline_creation_ns: u64,
    pub pipeline_errors: u64,
    pub binding_errors: u64,
    pub predicated_commands: u64,
    pub present_errors: u64,
}

macro_rules! frame_counters {
    ($($field:ident),+ $(,)?) => {
        #[allow(non_upper_case_globals)]
        mod counters {
            use super::AtomicU64;
            $(pub(super) static $field: AtomicU64 = AtomicU64::new(0);)+
        }

        $(pub fn $field(value: u64) {
            if enabled() {
                counters::$field.fetch_add(value, Relaxed);
            }
        })+

        pub fn sample() -> FrameCounters {
            FrameCounters { $($field: counters::$field.swap(0, Relaxed)),+ }
        }

        impl FrameCounters {
            pub fn add_sample(&mut self, sample: &Self) {
                $(self.$field = self.$field.saturating_add(sample.$field);)+
            }
        }
    };
}

frame_counters!(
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
);

pub fn enable() {
    ENABLED.store(true, Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

pub fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

/// Breakdown of >150 ms slow frames across residency, mapping, pipelines, and page faults.
#[derive(Debug, Default, Clone, Copy)]
pub struct SlowFrameBlame {
    pub total_ms: f64,
    pub residency_ms: f64,
    pub mapping_ms: f64,
    pub pipelines_ms: f64,
    pub page_faults: u64,
}

impl SlowFrameBlame {
    pub const SLOW_FRAME_THRESHOLD_MS: f64 = 150.0;

    pub fn is_slow(&self) -> bool {
        self.total_ms >= Self::SLOW_FRAME_THRESHOLD_MS
    }
}

/// Scrubs usernames and home/profile paths from a structured JSON report string.
pub fn build_scrubbed_report_json(raw_json: &str) -> String {
    fn scrub(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::String(text) => *text = scrub_sensitive_paths(text),
            serde_json::Value::Array(values) => values.iter_mut().for_each(scrub),
            serde_json::Value::Object(fields) => fields.values_mut().for_each(scrub),
            _ => {}
        }
    }
    let Ok(mut value) = serde_json::from_str(raw_json) else {
        return scrub_sensitive_paths(raw_json);
    };
    scrub(&mut value);
    value.to_string()
}

/// Writes a scrubbed JSON diagnostic report to `path`.
pub fn write_scrubbed_report(path: &std::path::Path, raw_json: &str) -> std::io::Result<()> {
    let scrubbed = build_scrubbed_report_json(raw_json);
    std::fs::write(path, scrubbed)
}

/// One pending GPU timestamp query pair in the 3-second-delayed non-blocking ring.
#[derive(Debug, Clone, Copy)]
pub struct PendingTimestampQuery {
    pub category: GpuWorkCategory,
    pub start_query: u32,
    pub end_query: u32,
    pub submitted_at: std::time::Instant,
}

/// Non-blocking 3-second-delayed `VkQueryPool(TIMESTAMP)` ring buffer that
/// avoids `VK_QUERY_RESULT_WAIT_BIT` stalls on the present thread.
#[derive(Debug)]
pub struct NonBlockingTimestampRing {
    pub capacity: u32,
    pub delay: std::time::Duration,
    next_query: u32,
    pending: std::collections::VecDeque<PendingTimestampQuery>,
    pub totals_us: [u64; 6],
}

impl NonBlockingTimestampRing {
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity: capacity.max(2) & !1,
            delay: std::time::Duration::from_secs(3),
            next_query: 0,
            pending: std::collections::VecDeque::new(),
            totals_us: [0; 6],
        }
    }

    pub fn allocate_pair(&mut self, category: GpuWorkCategory) -> (u32, u32) {
        let start = self.next_query;
        let end = (start + 1) % self.capacity;
        self.next_query = (start + 2) % self.capacity;
        self.pending.push_back(PendingTimestampQuery {
            category,
            start_query: start,
            end_query: end,
            submitted_at: std::time::Instant::now(),
        });
        (start, end)
    }

    /// Harvests all query pairs older than `self.delay` using `read_pair`
    /// (which performs a non-blocking `vkGetQueryPoolResults` without `WAIT_BIT`).
    pub fn harvest_ready<F>(&mut self, mut read_pair: F) -> usize
    where
        F: FnMut(u32, u32) -> Option<u64>,
    {
        let mut harvested = 0usize;
        while let Some(front) = self.pending.front().copied() {
            if front.submitted_at.elapsed() < self.delay {
                break;
            }
            self.pending.pop_front();
            if let Some(us) = read_pair(front.start_query, front.end_query) {
                let idx = (front.category as usize).min(self.totals_us.len() - 1);
                self.totals_us[idx] = self.totals_us[idx].saturating_add(us);
                harvested += 1;
            }
        }
        harvested
    }
}

/// Live background hang-watch thread that triggers `on_hang` when no frame
/// heartbeat arrives within `timeout`.
pub struct HangWatchdog {
    heartbeat: std::sync::Arc<std::sync::atomic::AtomicU64>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl HangWatchdog {
    pub fn spawn<F>(timeout: std::time::Duration, on_hang: F) -> Self
    where
        F: Fn() + Send + 'static,
    {
        let heartbeat = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hb = std::sync::Arc::clone(&heartbeat);
        let st = std::sync::Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name("strata-hang-watch".into())
            .spawn(move || {
                let mut last_beat = hb.load(std::sync::atomic::Ordering::Acquire);
                let mut last_change = std::time::Instant::now();
                let poll = (timeout / 4).clamp(
                    std::time::Duration::from_millis(10),
                    std::time::Duration::from_millis(500),
                );
                while !st.load(std::sync::atomic::Ordering::Acquire) {
                    std::thread::sleep(poll);
                    let now_beat = hb.load(std::sync::atomic::Ordering::Acquire);
                    if now_beat != last_beat {
                        last_beat = now_beat;
                        last_change = std::time::Instant::now();
                    } else if last_change.elapsed() >= timeout {
                        on_hang();
                        last_change = std::time::Instant::now();
                    }
                }
            })
            .ok();
        Self {
            heartbeat,
            stop,
            handle,
        }
    }

    pub fn beat(&self) {
        self.heartbeat
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

impl Drop for HangWatchdog {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// 24-stage CPU cost breakdown profiler (Item 60).
#[derive(Debug, Default, Clone)]
pub struct StageCostProfiler {
    pub stage_us: [u64; 24],
    pub stage_calls: [u64; 24],
}

impl StageCostProfiler {
    pub fn record(&mut self, stage: usize, us: u64) {
        if stage < 24 {
            self.stage_us[stage] = self.stage_us[stage].saturating_add(us);
            self.stage_calls[stage] = self.stage_calls[stage].saturating_add(1);
        }
    }

    pub fn reset(&mut self) {
        self.stage_us = [0; 24];
        self.stage_calls = [0; 24];
    }
}

/// Dropped-draw tracker (`lost.rs` equivalent, Item 60).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DroppedDrawTracker {
    pub missing_pso: u64,
    pub invalid_view: u64,
    pub budget_clamped: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_frame_blame_and_scrubbed_report_json() {
        let fast = SlowFrameBlame {
            total_ms: 16.6,
            ..Default::default()
        };
        assert!(!fast.is_slow());
        let slow = SlowFrameBlame {
            total_ms: 150.0,
            residency_ms: 80.0,
            mapping_ms: 20.0,
            pipelines_ms: 50.0,
            page_faults: 42,
        };
        assert!(slow.is_slow());

        let raw =
            r#"{"exe":"C:\\uSeRs\\Alice Smith\\Games\\title.exe","home":"/home/alice/strata"}"#;
        let scrubbed = build_scrubbed_report_json(raw);
        assert!(!scrubbed.contains("Alice"));
        assert!(!scrubbed.contains("alice"));
        let result: serde_json::Value = serde_json::from_str(&scrubbed).unwrap();
        assert_eq!(result["exe"], r"C:\uSeRs\<USER>\Games\title.exe");
    }

    #[test]
    fn custom_profile_and_escaped_paths_are_redacted_with_boundary_checks() {
        let profile = r"D:\Profiles\Alice";
        for (input, expected) in [
            (
                r"cache D:\Profiles\Alice\AppData\Local\strata",
                r"cache D:\Profiles\<USER>\AppData\Local\strata",
            ),
            (r"d:/profiles/ALICE/x", r"d:/profiles/<USER>/x"),
            (
                r#"{"path":"D:\\Profiles\\Alice\\file"}"#,
                r#"{"path":"D:\\Profiles\\<USER>\\file"}"#,
            ),
            (
                r"D:\Profiles\Alice: access denied",
                r"D:\Profiles\<USER>: access denied",
            ),
            (r"D:\Profiles\Alice", r"D:\Profiles\<USER>"),
            (r"left D:\Profiles\Alice.", r"left D:\Profiles\<USER>."),
        ] {
            let out = scrub_sensitive_paths_with_profile(input, Some(profile));
            assert_eq!(out, expected);
            // Idempotent on already-redacted text.
            assert_eq!(
                scrub_sensitive_paths_with_profile(&out, Some(profile)),
                expected
            );
        }

        for untouched in [
            r"D:\Profiles\Alice2\file",
            r"D:\Profiles\Alice.bak\file",
            r"D:\Profiles\Alice_old",
            r"XD:\Profiles\Alice\file",
            r"D:\Profiles2\Alice\file",
            r"D:\Profiles",
        ] {
            assert_eq!(
                scrub_sensitive_paths_with_profile(untouched, Some(profile)),
                untouched
            );
        }

        // Unicode profile names and root-only profiles.
        assert_eq!(
            scrub_sensitive_paths_with_profile(
                r"x:\хранилище\ЖЕНЯ\play.log",
                Some(r"X:\Хранилище\Женя")
            ),
            r"x:\хранилище\<USER>\play.log"
        );
        for root_only in ["", "Alice", r"D:\", "/"] {
            assert_eq!(
                scrub_sensitive_paths_with_profile(r"D:\ Alice D:\Alice", Some(root_only)),
                r"D:\ Alice D:\Alice"
            );
        }

        // JSON-escaped \Users\ without prior JSON parsing.
        assert_eq!(
            scrub_sensitive_paths_with_profile(r#"{"p":"C:\\Users\\Bob\\log"}"#, None),
            r#"{"p":"C:\\Users\\<USER>\\log"}"#
        );
    }
}
