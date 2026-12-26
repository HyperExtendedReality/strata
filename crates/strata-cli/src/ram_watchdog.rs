//! Runtime System-RAM Watchdog (Item 73).
//!
//! Watches the PC's free memory, what Windows can still promise, and the room on the
//! system drive (where it pages to), and ends the run before any of them is gone: a PC
//! that runs out does not lose the game but Windows. On unless `STRATA_RAM_WATCHDOG=0`;
//! `STRATA_RAM_MIN_FREE_GB` and `STRATA_RAM_MAX_GB` move the limits. A limit has to hold
//! for `SAMPLES_HELD` looks: a level being loaded dips under for a moment.
//! The figures go to the log, which is what is left to read after a crash of the PC.

// Linux telemetry parsers are only reachable on Linux (and in tests).
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub const RAM_WATCHDOG_ENV: &str = "STRATA_RAM_WATCHDOG";
pub const RAM_MAX_GB_ENV: &str = "STRATA_RAM_MAX_GB";
pub const RAM_MIN_FREE_GB_ENV: &str = "STRATA_RAM_MIN_FREE_GB";

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct RamSample {
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
}

impl RamSample {
    pub fn used_gb(&self) -> f64 {
        self.used_bytes as f64 / GIB
    }

    pub fn free_gb(&self) -> f64 {
        self.free_bytes as f64 / GIB
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RamWatchdogConfig {
    pub enabled: bool,
    pub max_used_gb: f64,
    pub min_free_gb: f64,
    pub poll_interval: Duration,
}

/// Looks in a row a limit must be passed at before the run is ended.
const SAMPLES_HELD: u32 = 3;
/// The least Windows must still be able to promise, and the least room on its drive.
const MIN_COMMIT_GB: f64 = 1.5;
const MIN_DISK_GB: f64 = 2.0;
/// Seconds between the figures in the log.
const NOTE_EVERY: u64 = 10;

/// What Windows can still promise and the room on its drive, in GiB; none where unknown.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Room {
    commit_gb: Option<f64>,
    disk_gb: Option<f64>,
}

impl Room {
    fn now() -> Self {
        Self {
            commit_gb: strata_gpu::residency::available_commit_bytes().map(|b| b as f64 / GIB),
            disk_gb: system_drive_free().map(|b| b as f64 / GIB),
        }
    }

    fn short(self) -> Option<String> {
        if let Some(gb) = self.commit_gb.filter(|gb| *gb <= MIN_COMMIT_GB) {
            return Some(format!("Windows can promise only {gb:.2} GiB more memory"));
        }
        self.disk_gb
            .filter(|gb| *gb <= MIN_DISK_GB)
            .map(|gb| format!("the system drive has only {gb:.2} GiB left"))
    }
}

#[cfg(windows)]
fn system_drive_free() -> Option<u64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            dir: *const u16,
            avail: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let drive = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into());
    let path: Vec<u16> = format!("{drive}\\\0").encode_utf16().collect();
    let mut avail = 0u64;
    // SAFETY: a path ended by 0 and one figure to fill; the others may be null.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            path.as_ptr(),
            &mut avail,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(avail)
}

#[cfg(not(windows))]
fn system_drive_free() -> Option<u64> {
    None
}

/// Counts looks in a row that were short, and says when to stop.
#[derive(Default)]
struct Held(u32);

impl Held {
    fn look(&mut self, short: bool) -> bool {
        self.0 = if short { self.0 + 1 } else { 0 };
        self.0 >= SAMPLES_HELD
    }
}

impl Default for RamWatchdogConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            // What is used says little by itself: the title's memory is most of a PC's.
            max_used_gb: f64::INFINITY,
            min_free_gb: 0.75,
            poll_interval: Duration::from_secs(1),
        }
    }
}

impl RamWatchdogConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var(RAM_WATCHDOG_ENV) {
            cfg.enabled = !matches!(v.trim(), "0" | "false" | "FALSE" | "off");
        }
        if let Ok(v) = std::env::var(RAM_MAX_GB_ENV) {
            if let Ok(parsed) = v.trim().parse::<f64>() {
                if parsed.is_finite() && parsed > 0.0 {
                    cfg.max_used_gb = parsed;
                }
            }
        }
        if let Ok(v) = std::env::var(RAM_MIN_FREE_GB_ENV) {
            if let Ok(parsed) = v.trim().parse::<f64>() {
                if parsed.is_finite() && parsed >= 0.0 {
                    cfg.min_free_gb = parsed;
                }
            }
        }
        cfg
    }

    /// Returns `Some(reason)` when the sample breaches either threshold.
    pub fn evaluate(&self, sample: RamSample) -> Option<String> {
        let used_gb = sample.used_gb();
        let free_gb = sample.free_gb();
        if used_gb >= self.max_used_gb {
            return Some(format!(
                "system RAM used {:.2} GiB >= limit {:.2} GiB",
                used_gb, self.max_used_gb
            ));
        }
        if free_gb <= self.min_free_gb {
            return Some(format!(
                "system RAM free {:.2} GiB <= floor {:.2} GiB",
                free_gb, self.min_free_gb
            ));
        }
        None
    }
}

#[cfg(windows)]
fn sample_windows_ram() -> Option<RamSample> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        return None;
    }
    let used = status.ull_total_phys.saturating_sub(status.ull_avail_phys);
    Some(RamSample {
        total_bytes: status.ull_total_phys,
        used_bytes: used,
        free_bytes: status.ull_avail_phys,
    })
}

/// Parses `/proc/meminfo` text into a [`RamSample`].
/// Returns `None` when `MemTotal` is missing/zero or neither `MemAvailable`
/// nor `MemFree` is present, preventing false OOM exits under restricted `/proc`.
pub fn parse_proc_meminfo(text: &str) -> Option<RamSample> {
    fn parse_kb(rest: &str) -> Option<u64> {
        let mut fields = rest.split_whitespace();
        let value = fields.next()?.parse::<u64>().ok()?;
        if fields.next()? != "kB" || fields.next().is_some() {
            return None;
        }
        // Reject values that cannot be represented in bytes instead of
        // saturating them into a plausible but inaccurate health sample.
        value.checked_mul(1024)?;
        Some(value)
    }
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    let mut free_kb: Option<u64> = None;
    let mut buffers_kb: u64 = 0;
    let mut cached_kb: u64 = 0;

    for line in text.lines().take(256) {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if total_kb.is_some() {
                return None;
            }
            total_kb = Some(parse_kb(rest)?);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if avail_kb.is_some() {
                return None;
            }
            avail_kb = Some(parse_kb(rest)?);
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            if free_kb.is_some() {
                return None;
            }
            free_kb = Some(parse_kb(rest)?);
        } else if let Some(rest) = line.strip_prefix("Buffers:") {
            buffers_kb = parse_kb(rest)?;
        } else if let Some(rest) = line.strip_prefix("Cached:") {
            cached_kb = parse_kb(rest)?;
        }
    }

    let total_kb = total_kb.filter(|&v| v > 0)?;
    let effective_avail_kb = avail_kb
        .or_else(|| free_kb.map(|f| f.saturating_add(buffers_kb).saturating_add(cached_kb)))?
        .min(total_kb);
    let total = total_kb.checked_mul(1024)?;
    let free = effective_avail_kb.checked_mul(1024)?;
    Some(RamSample {
        total_bytes: total,
        used_bytes: total.saturating_sub(free),
        free_bytes: free,
    })
}

/// Why host RAM telemetry is unavailable. Reported instead of a guessed
/// sample so restricted containers do not look healthy by accident.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RamTelemetryError {
    /// No RAM telemetry backend exists for this platform.
    Unsupported,
    /// The OS memory query failed.
    QueryFailed,
    /// A telemetry file could not be read (permissions, missing mount, size limit).
    Unreadable {
        path: String,
        kind: std::io::ErrorKind,
    },
    /// A telemetry file was read but its contents were not understood.
    Malformed { path: String },
    /// A memory limit exists but the matching usage could not be read, so the
    /// remaining headroom is unknown.
    LimitWithoutUsage { path: String },
}

impl std::fmt::Display for RamTelemetryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported => write!(f, "no RAM telemetry backend on this platform"),
            Self::QueryFailed => write!(f, "the OS memory query failed"),
            Self::Unreadable { path, kind } => write!(f, "cannot read {path}: {kind}"),
            Self::Malformed { path } => write!(f, "unrecognized contents in {path}"),
            Self::LimitWithoutUsage { path } => write!(
                f,
                "memory limit in {path} has no readable usage counter; container headroom unknown"
            ),
        }
    }
}

impl std::error::Error for RamTelemetryError {}

/// Parses a cgroup memory value: `Ok(None)` for `max` (no limit), `Ok(Some)`
/// for a byte count, `Err` for anything else.
pub fn parse_cgroup_memory_value(text: &str) -> Result<Option<u64>, ()> {
    let text = text.trim();
    if text == "max" {
        return Ok(None);
    }
    text.parse::<u64>().map(Some).map_err(|_| ())
}

/// Applies a cgroup v2 memory cap (`memory.max`, `memory.current`) to a host
/// [`RamSample`] when running inside a memory-limited container.
/// Unparseable input leaves the sample unchanged; use
/// [`try_apply_cgroup_limit`] to detect it.
pub fn apply_cgroup_v2_limit(
    host: RamSample,
    mem_max_text: &str,
    mem_current_text: &str,
) -> RamSample {
    match (
        parse_cgroup_memory_value(mem_max_text),
        parse_cgroup_memory_value(mem_current_text),
    ) {
        (Ok(Some(limit)), Ok(Some(current))) => clamp_to_limit(host, limit, current),
        _ => host,
    }
}

/// Like [`apply_cgroup_v2_limit`], but a numeric limit with a malformed usage
/// value is an error rather than silently ignored.
pub fn try_apply_cgroup_limit(
    host: RamSample,
    limit_text: &str,
    usage_text: &str,
    path: &str,
) -> Result<RamSample, RamTelemetryError> {
    let malformed = || RamTelemetryError::Malformed {
        path: path.to_string(),
    };
    let Some(limit) = parse_cgroup_memory_value(limit_text).map_err(|()| malformed())? else {
        return Ok(host);
    };
    match parse_cgroup_memory_value(usage_text) {
        Ok(Some(current)) => Ok(clamp_to_limit(host, limit, current)),
        _ => Err(RamTelemetryError::LimitWithoutUsage {
            path: path.to_string(),
        }),
    }
}

fn clamp_to_limit(host: RamSample, limit: u64, current: u64) -> RamSample {
    if limit >= host.total_bytes {
        return RamSample {
            free_bytes: host.free_bytes.min(limit.saturating_sub(current)),
            ..host
        };
    }
    // The container can run out of host-available memory before reaching its
    // own cap. Never report more headroom than either constraint permits.
    let free = limit.saturating_sub(current).min(host.free_bytes);
    RamSample {
        total_bytes: limit,
        used_bytes: current.min(limit),
        free_bytes: free,
    }
}

/// Find the process's unified cgroup relative to a cgroup v2 mount root.
/// Reject traversal components rather than trusting procfs text as a path.
#[cfg(any(target_os = "linux", test))]
fn cgroup_v2_relative_path(cgroup: &str) -> Option<&str> {
    let path = cgroup
        .lines()
        .take(256)
        .find_map(|line| line.strip_prefix("0::"))?;
    checked_relative(path)
}

/// Find the process's cgroup v1 `memory` controller path, if any.
#[cfg(any(target_os = "linux", test))]
fn cgroup_v1_memory_path(cgroup: &str) -> Option<&str> {
    cgroup.lines().take(256).find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let (_, controllers, path) = (parts.next()?, parts.next()?, parts.next()?);
        controllers
            .split(',')
            .any(|c| c == "memory")
            .then(|| checked_relative(path))
            .flatten()
    })
}

#[cfg(any(target_os = "linux", test))]
fn checked_relative(path: &str) -> Option<&str> {
    if !path.starts_with('/') || path.split('/').any(|part| part == ".." || part == ".") {
        return None;
    }
    Some(path.trim_start_matches('/'))
}

/// Reads one optional telemetry file: missing files are `Ok(None)`, any other
/// failure (permission denied, size limit) is an error.
#[cfg(any(target_os = "linux", test))]
fn read_optional(
    read: &impl Fn(&std::path::Path, u64) -> std::io::Result<String>,
    path: &std::path::Path,
    limit: u64,
) -> Result<Option<String>, RamTelemetryError> {
    match read(path, limit) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(RamTelemetryError::Unreadable {
            path: path.display().to_string(),
            kind: e.kind(),
        }),
    }
}

/// Applies one cgroup level's limit. A level without a limit file (controller
/// not enabled there) is skipped; a limit without readable usage is an error.
#[cfg(any(target_os = "linux", test))]
fn apply_level(
    read: &impl Fn(&std::path::Path, u64) -> std::io::Result<String>,
    sample: RamSample,
    dir: &std::path::Path,
    limit_file: &str,
    usage_file: &str,
) -> Result<RamSample, RamTelemetryError> {
    let limit_path = dir.join(limit_file);
    let Some(limit) = read_optional(read, &limit_path, 128)? else {
        return Ok(sample);
    };
    let usage_path = dir.join(usage_file);
    let usage = match read_optional(read, &usage_path, 128) {
        Ok(Some(text)) => text,
        Ok(None) | Err(_) => {
            // Distinguish "max" (nothing to apply) from a real limit.
            return match parse_cgroup_memory_value(&limit) {
                Ok(None) => Ok(sample),
                Ok(Some(_)) => Err(RamTelemetryError::LimitWithoutUsage {
                    path: limit_path.display().to_string(),
                }),
                Err(()) => Err(RamTelemetryError::Malformed {
                    path: limit_path.display().to_string(),
                }),
            };
        }
    };
    try_apply_cgroup_limit(sample, &limit, &usage, &limit_path.display().to_string())
}

/// Linux RAM telemetry over an injectable reader, so restricted `/proc`,
/// missing cgroup mounts and permission failures can be tested anywhere.
/// `/proc/meminfo` is required; cgroup v2 limits are applied at every level
/// from the process's cgroup up to the mount root. Cgroup v1 `memory`
/// limits are also sampled at each visible ancestor, conservatively accounting
/// for hierarchical limits shared with other processes.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn sample_linux_with(
    read: impl Fn(&std::path::Path, u64) -> std::io::Result<String>,
) -> Result<RamSample, RamTelemetryError> {
    use std::path::Path;
    let meminfo = Path::new("/proc/meminfo");
    let text = read(meminfo, 64 * 1024).map_err(|e| RamTelemetryError::Unreadable {
        path: meminfo.display().to_string(),
        kind: e.kind(),
    })?;
    let host = parse_proc_meminfo(&text).ok_or_else(|| RamTelemetryError::Malformed {
        path: meminfo.display().to_string(),
    })?;

    let Some(cgroup) = read_optional(&read, Path::new("/proc/self/cgroup"), 64 * 1024)? else {
        return Ok(host);
    };
    let mut sample = host;
    if let Some(relative) = cgroup_v2_relative_path(&cgroup) {
        // A process may live below the cgroup mount root. Each ancestor can
        // impose a tighter limit, including one shared with sibling containers.
        let root = Path::new("/sys/fs/cgroup");
        let mut path = root.join(relative);
        loop {
            sample = apply_level(&read, sample, &path, "memory.max", "memory.current")?;
            if path == root || !path.pop() || !path.starts_with(root) {
                break;
            }
        }
    } else if let Some(relative) = cgroup_v1_memory_path(&cgroup) {
        let root = Path::new("/sys/fs/cgroup/memory");
        let nested = root.join(relative);
        // With a cgroup namespace or a container-private mount, the host path
        // in /proc/self/cgroup does not exist and the mount root is our cgroup.
        let mut dir = if relative.is_empty()
            || read_optional(&read, &nested.join("memory.limit_in_bytes"), 128)?.is_some()
        {
            nested
        } else {
            root.to_path_buf()
        };
        loop {
            sample = apply_level(
                &read,
                sample,
                &dir,
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
            )?;
            if dir == root || !dir.pop() || !dir.starts_with(root) {
                break;
            }
        }
    }
    Ok(sample)
}

#[cfg(target_os = "linux")]
pub(crate) fn read_bounded(path: &std::path::Path, limit: u64) -> std::io::Result<String> {
    use std::io::{Error, ErrorKind, Read};
    let mut text = String::new();
    std::fs::File::open(path)?
        .take(limit + 1)
        .read_to_string(&mut text)?;
    if text.len() as u64 > limit {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "telemetry exceeds size limit",
        ));
    }
    Ok(text)
}

#[cfg(target_os = "linux")]
pub fn try_sample_system_ram() -> Result<RamSample, RamTelemetryError> {
    sample_linux_with(read_bounded)
}

#[cfg(windows)]
pub fn try_sample_system_ram() -> Result<RamSample, RamTelemetryError> {
    sample_windows_ram().ok_or(RamTelemetryError::QueryFailed)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn try_sample_system_ram() -> Result<RamSample, RamTelemetryError> {
    Err(RamTelemetryError::Unsupported)
}

/// Host RAM sample, or `None` when telemetry is unavailable; see
/// [`try_sample_system_ram`] for the reason.
pub fn sample_system_ram() -> Option<RamSample> {
    try_sample_system_ram().ok()
}

/// Active background RAM watchdog guard; stops cleanly on drop.
pub struct RamWatchdogGuard {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl RamWatchdogGuard {
    pub fn start_if_enabled() -> Option<Self> {
        let cfg = RamWatchdogConfig::from_env();
        if !cfg.enabled {
            return None;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = stop.clone();
        let handle = thread::Builder::new()
            .name("strata-ram-watchdog".into())
            .spawn(move || {
                let mut unavailable = false;
                let mut held = Held::default();
                let (mut least, mut looks) = (f64::INFINITY, 0u64);
                while !stop_flag.load(Ordering::Relaxed) {
                    match try_sample_system_ram() {
                        Ok(sample) => {
                            if unavailable {
                                eprintln!("[strata-ram-watchdog] RAM telemetry recovered; monitoring resumed");
                                unavailable = false;
                            }
                            let room = Room::now();
                            least = least.min(sample.free_gb());
                            if looks % NOTE_EVERY == 0 {
                                eprintln!(
                                    "[strata-ram-watchdog] free: memory {:.1} GiB (least {least:.1}), promised {:.1}, system drive {:.1}",
                                    sample.free_gb(),
                                    room.commit_gb.unwrap_or(-1.0),
                                    room.disk_gb.unwrap_or(-1.0),
                                );
                            }
                            looks += 1;
                            let short = cfg.evaluate(sample).or_else(|| room.short());
                            if held.look(short.is_some()) {
                                eprintln!(
                                    "[strata-ram-watchdog] EMERGENCY: {} - ending the run before Windows runs out",
                                    short.unwrap_or_default()
                                );
                                std::process::exit(137);
                            }
                        }
                        Err(reason) if !unavailable => {
                            eprintln!("[strata-ram-watchdog] RAM telemetry unavailable ({reason}); memory thresholds cannot be monitored");
                            unavailable = true;
                        }
                        Err(_) => {}
                    }
                    thread::sleep(cfg.poll_interval);
                }
            })
            .ok()?;
        Some(Self {
            stop,
            handle: Some(handle),
        })
    }
}

impl Drop for RamWatchdogGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchdog_triggers_on_high_used_or_low_free() {
        let cfg = RamWatchdogConfig {
            max_used_gb: 27.0,
            min_free_gb: 1.5,
            ..Default::default()
        };
        let ok_sample = RamSample {
            total_bytes: 32 * (1024u64.pow(3)),
            used_bytes: 16 * (1024u64.pow(3)),
            free_bytes: 16 * (1024u64.pow(3)),
        };
        assert!(cfg.evaluate(ok_sample).is_none());

        let high_used = RamSample {
            total_bytes: 32 * (1024u64.pow(3)),
            used_bytes: 28 * (1024u64.pow(3)),
            free_bytes: 4 * (1024u64.pow(3)),
        };
        assert!(cfg.evaluate(high_used).unwrap().contains("used"));

        let low_free = RamSample {
            total_bytes: 16 * (1024u64.pow(3)),
            used_bytes: 15 * (1024u64.pow(3)),
            free_bytes: 1 * (1024u64.pow(3)),
        };
        assert!(cfg.evaluate(low_free).unwrap().contains("free"));
    }

    #[test]
    fn on_by_itself_and_stops_only_when_a_shortage_lasts() {
        let cfg = RamWatchdogConfig::default();
        assert!(cfg.enabled);
        let gib = 1024u64.pow(3);
        let full = RamSample {
            total_bytes: 32 * gib,
            used_bytes: 32 * gib - gib / 2,
            free_bytes: gib / 2,
        };
        assert!(cfg.evaluate(full).is_some());
        // Much used with room left is how the title runs.
        let busy = RamSample {
            used_bytes: 30 * gib,
            free_bytes: 2 * gib,
            ..full
        };
        assert!(cfg.evaluate(busy).is_none());

        let mut held = Held::default();
        assert!(!held.look(true) && !held.look(true) && !held.look(false));
        assert!(!held.look(true) && !held.look(true) && held.look(true));

        let room = |c, d| Room {
            commit_gb: Some(c),
            disk_gb: Some(d),
        };
        assert!(room(9.0, 80.0).short().is_none());
        assert!(room(1.0, 80.0).short().unwrap().contains("promise"));
        assert!(room(9.0, 1.0).short().unwrap().contains("drive"));
        assert!(Room::default().short().is_none());
        #[cfg(windows)]
        assert!(system_drive_free().is_some_and(|b| b > 0));
    }

    #[test]
    fn sample_system_ram_returns_nonzero_total_or_a_reason() {
        // Restricted CI containers may legitimately lack telemetry; they must
        // say why instead of producing a zero sample.
        match try_sample_system_ram() {
            Ok(sample) => assert!(sample.total_bytes > 0),
            Err(reason) => assert!(!reason.to_string().is_empty()),
        }
    }

    type Files = std::collections::HashMap<&'static str, Result<&'static str, std::io::ErrorKind>>;

    fn fake_reader(files: Files) -> impl Fn(&std::path::Path, u64) -> std::io::Result<String> {
        move |path, limit| {
            let key = path.to_string_lossy().replace('\\', "/");
            match files.get(key.as_str()) {
                Some(Ok(text)) if text.len() as u64 > limit => {
                    Err(std::io::ErrorKind::InvalidData.into())
                }
                Some(Ok(text)) => Ok((*text).to_string()),
                Some(Err(kind)) => Err((*kind).into()),
                None => Err(std::io::ErrorKind::NotFound.into()),
            }
        }
    }

    const MEMINFO: &str = "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n";
    const GIB_U: u64 = 1024 * 1024 * 1024;

    #[test]
    fn linux_sampling_reports_restricted_and_missing_sources() {
        use std::io::ErrorKind;
        // Host only: no cgroup file at all (e.g. minimal chroot).
        let s =
            sample_linux_with(fake_reader(Files::from([("/proc/meminfo", Ok(MEMINFO))]))).unwrap();
        assert_eq!(s.total_bytes, 16 * GIB_U);

        // /proc/meminfo hidden by a sandbox: explicit unreadable state.
        let err = sample_linux_with(fake_reader(Files::from([(
            "/proc/meminfo",
            Err(ErrorKind::PermissionDenied),
        )])))
        .unwrap_err();
        assert!(matches!(
            err,
            RamTelemetryError::Unreadable {
                kind: ErrorKind::PermissionDenied,
                ..
            }
        ));
        assert!(err.to_string().contains("/proc/meminfo"));
        let err = sample_linux_with(fake_reader(Files::from([("/proc/meminfo", Ok("garbage"))])))
            .unwrap_err();
        assert!(matches!(err, RamTelemetryError::Malformed { .. }));

        // Unreadable /proc/self/cgroup means the container cap is unknown.
        let err = sample_linux_with(fake_reader(Files::from([
            ("/proc/meminfo", Ok(MEMINFO)),
            ("/proc/self/cgroup", Err(ErrorKind::PermissionDenied)),
        ])))
        .unwrap_err();
        assert!(err.to_string().contains("/proc/self/cgroup"));
    }

    #[test]
    fn linux_sampling_applies_nested_v2_limits_and_rejects_partial_ones() {
        use std::io::ErrorKind;
        let base = [
            ("/proc/meminfo", Ok(MEMINFO)),
            ("/proc/self/cgroup", Ok("0::/pod/ctr\n")),
            ("/sys/fs/cgroup/pod/ctr/memory.max", Ok("max\n")),
            ("/sys/fs/cgroup/pod/ctr/memory.current", Ok("1\n")),
            ("/sys/fs/cgroup/pod/memory.max", Ok("4294967296\n")),
            ("/sys/fs/cgroup/pod/memory.current", Ok("1073741824\n")),
        ];
        let s = sample_linux_with(fake_reader(Files::from(base))).unwrap();
        assert_eq!(s.total_bytes, 4 * GIB_U);
        assert_eq!(s.free_bytes, 3 * GIB_U);

        // A limit whose usage counter is hidden is not silently ignored.
        let mut files = Files::from(base);
        files.insert(
            "/sys/fs/cgroup/pod/memory.current",
            Err(ErrorKind::PermissionDenied),
        );
        let err = sample_linux_with(fake_reader(files)).unwrap_err();
        assert!(
            matches!(err, RamTelemetryError::LimitWithoutUsage { .. }),
            "{err}"
        );

        let mut files = Files::from(base);
        files.insert("/sys/fs/cgroup/pod/memory.max", Ok("lots"));
        assert!(matches!(
            sample_linux_with(fake_reader(files)).unwrap_err(),
            RamTelemetryError::Malformed { .. }
        ));
        let mut files = Files::from(base);
        files.insert(
            "/sys/fs/cgroup/pod/memory.max",
            Err(ErrorKind::PermissionDenied),
        );
        assert!(matches!(
            sample_linux_with(fake_reader(files)).unwrap_err(),
            RamTelemetryError::Unreadable { .. }
        ));
        // Oversized telemetry is rejected by the bounded reader.
        let huge: &'static str = Box::leak("9".repeat(4096).into_boxed_str());
        let mut files = Files::from(base);
        files.insert("/sys/fs/cgroup/pod/memory.max", Ok(huge));
        assert!(sample_linux_with(fake_reader(files)).is_err());
    }

    #[test]
    fn linux_sampling_reads_cgroup_v1_memory_controller() {
        // Namespaced container: the host path is absent, the mount root is ours.
        let s = sample_linux_with(fake_reader(Files::from([
            ("/proc/meminfo", Ok(MEMINFO)),
            (
                "/proc/self/cgroup",
                Ok("12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n"),
            ),
            (
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                Ok("2147483648\n"),
            ),
            (
                "/sys/fs/cgroup/memory/memory.usage_in_bytes",
                Ok("1073741824\n"),
            ),
        ])))
        .unwrap();
        assert_eq!(s.total_bytes, 2 * GIB_U);
        assert_eq!(s.free_bytes, GIB_U);
        // The v1 "unlimited" sentinel exceeds host RAM and leaves the host sample.
        let s = sample_linux_with(fake_reader(Files::from([
            ("/proc/meminfo", Ok(MEMINFO)),
            ("/proc/self/cgroup", Ok("4:memory:/\n")),
            (
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                Ok("9223372036854771712\n"),
            ),
            (
                "/sys/fs/cgroup/memory/memory.usage_in_bytes",
                Ok("1073741824\n"),
            ),
        ])))
        .unwrap();
        assert_eq!(s.total_bytes, 16 * GIB_U);
        assert_eq!(cgroup_v1_memory_path("4:memory:/../x\n"), None);
        assert_eq!(cgroup_v1_memory_path("4:memory_extra:/x\n"), None);
    }

    #[test]
    fn linux_sampling_applies_v1_ancestor_limits() {
        use std::io::ErrorKind;
        let base = [
            ("/proc/meminfo", Ok(MEMINFO)),
            ("/proc/self/cgroup", Ok("4:memory:/pod/ctr\n")),
            (
                "/sys/fs/cgroup/memory/pod/ctr/memory.limit_in_bytes",
                Ok("8589934592\n"),
            ),
            (
                "/sys/fs/cgroup/memory/pod/ctr/memory.usage_in_bytes",
                Ok("1073741824\n"),
            ),
            (
                "/sys/fs/cgroup/memory/pod/memory.limit_in_bytes",
                Ok("4294967296\n"),
            ),
            (
                "/sys/fs/cgroup/memory/pod/memory.usage_in_bytes",
                Ok("3221225472\n"),
            ),
        ];
        let sample = sample_linux_with(fake_reader(Files::from(base))).unwrap();
        assert_eq!(sample.total_bytes, 4 * GIB_U);
        assert_eq!(sample.free_bytes, GIB_U);

        let mut files = Files::from(base);
        files.insert(
            "/sys/fs/cgroup/memory/pod/memory.usage_in_bytes",
            Err(ErrorKind::PermissionDenied),
        );
        assert!(matches!(
            sample_linux_with(fake_reader(files)),
            Err(RamTelemetryError::LimitWithoutUsage { .. })
        ));
    }

    #[test]
    fn parse_proc_meminfo_handles_available_fallback_and_restricted_inputs() {
        let normal = "MemTotal:       16384000 kB\nMemFree:         2000000 kB\nMemAvailable:    8192000 kB\n";
        let s = parse_proc_meminfo(normal).expect("normal meminfo");
        assert_eq!(s.total_bytes, 16384000 * 1024);
        assert_eq!(s.free_bytes, 8192000 * 1024);
        assert_eq!(s.used_bytes, (16384000 - 8192000) * 1024);

        // Older kernel without MemAvailable falls back to MemFree + Buffers + Cached.
        let legacy = "MemTotal:       10000 kB\nMemFree:         2000 kB\nBuffers:         1000 kB\nCached:          3000 kB\n";
        let s2 = parse_proc_meminfo(legacy).expect("legacy meminfo");
        assert_eq!(s2.free_bytes, 6000 * 1024);
        assert_eq!(s2.used_bytes, 4000 * 1024);

        // Restricted/empty /proc/meminfo returns None instead of 0-byte sample.
        assert!(parse_proc_meminfo("").is_none());
        assert!(parse_proc_meminfo("MemTotal: 0 kB\nMemAvailable: 0 kB\n").is_none());
        assert!(parse_proc_meminfo("MemTotal: 16384000 kB\n").is_none());
        assert!(parse_proc_meminfo("MemTotal: 100 kB\nMemAvailable: 1 MB\n").is_none());
        assert!(
            parse_proc_meminfo("MemTotal: 100 kB\nMemAvailable: 1 kB\nMemAvailable: 0 kB\n")
                .is_none()
        );
        assert!(
            parse_proc_meminfo("MemTotal: 18446744073709551615 kB\nMemAvailable: 1 kB\n").is_none()
        );

        // Cgroup v2 container limit clamps host RAM.
        let capped = apply_cgroup_v2_limit(s, "4294967296\n", "1073741824\n");
        assert_eq!(capped.total_bytes, 4 * 1024 * 1024 * 1024);
        assert_eq!(capped.used_bytes, 1024 * 1024 * 1024);
        assert_eq!(capped.free_bytes, 3 * 1024 * 1024 * 1024);
        assert_eq!(apply_cgroup_v2_limit(s, "max\n", "1024\n"), s);
        let zero = apply_cgroup_v2_limit(s, "0", "0");
        assert_eq!(zero.total_bytes, 0);
        assert_eq!(zero.free_bytes, 0);
        assert!(RamWatchdogConfig::default().evaluate(zero).is_some());
        let constrained_host = RamSample {
            total_bytes: 16,
            used_bytes: 14,
            free_bytes: 2,
        };
        let constrained = apply_cgroup_v2_limit(constrained_host, "8", "1");
        assert_eq!(constrained.free_bytes, 2);
        assert_eq!(constrained.used_bytes, 1);
        let parent = apply_cgroup_v2_limit(constrained, "16", "15");
        assert_eq!(parent.total_bytes, 8);
        assert_eq!(parent.free_bytes, 1);
    }

    #[test]
    fn identifies_nested_unified_cgroup_and_rejects_traversal() {
        assert_eq!(
            cgroup_v2_relative_path("0::/user.slice/session.scope\n"),
            Some("user.slice/session.scope")
        );
        assert_eq!(cgroup_v2_relative_path("0::/\n"), Some(""));
        assert_eq!(cgroup_v2_relative_path("0::/../../outside\n"), None);
        assert_eq!(cgroup_v2_relative_path("2:memory:/legacy\n"), None);
    }
}
