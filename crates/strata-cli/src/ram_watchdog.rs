//! Runtime System-RAM Watchdog (Item 73).
//!
//! Monitors host physical RAM usage during gameplay and warns or gracefully terminates
//! before system RAM exhaustion (>27 GB used or <1.5 GB free by default).
//! Configured via `STRATA_RAM_WATCHDOG=1`, `STRATA_RAM_MAX_GB`, and `STRATA_RAM_MIN_FREE_GB`.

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

impl Default for RamWatchdogConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_used_gb: 27.0,
            min_free_gb: 1.5,
            poll_interval: Duration::from_secs(2),
        }
    }
}

impl RamWatchdogConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var(RAM_WATCHDOG_ENV) {
            cfg.enabled = matches!(v.trim(), "1" | "true" | "TRUE" | "on");
        }
        if let Ok(v) = std::env::var(RAM_MAX_GB_ENV) {
            if let Ok(parsed) = v.trim().parse::<f64>() {
                if parsed > 0.0 {
                    cfg.max_used_gb = parsed;
                }
            }
        }
        if let Ok(v) = std::env::var(RAM_MIN_FREE_GB_ENV) {
            if let Ok(parsed) = v.trim().parse::<f64>() {
                if parsed >= 0.0 {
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
pub fn sample_system_ram() -> Option<RamSample> {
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
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    let mut free_kb: Option<u64> = None;
    let mut buffers_kb: u64 = 0;
    let mut cached_kb: u64 = 0;

    for line in text.lines().take(256) {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            free_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("Buffers:") {
            buffers_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("Cached:") {
            cached_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
        }
    }

    let total_kb = total_kb.filter(|&v| v > 0)?;
    let effective_avail_kb = avail_kb
        .or_else(|| free_kb.map(|f| f.saturating_add(buffers_kb).saturating_add(cached_kb)))?
        .min(total_kb);
    let total = total_kb.saturating_mul(1024);
    let free = effective_avail_kb.saturating_mul(1024);
    Some(RamSample {
        total_bytes: total,
        used_bytes: total.saturating_sub(free),
        free_bytes: free,
    })
}

/// Applies a cgroup v2 memory cap (`memory.max`, `memory.current`) to a host
/// [`RamSample`] when running inside a memory-limited container.
pub fn apply_cgroup_v2_limit(
    host: RamSample,
    mem_max_text: &str,
    mem_current_text: &str,
) -> RamSample {
    let Ok(limit) = mem_max_text.trim().parse::<u64>() else {
        return host; // "max" or unreadable -> no container cap
    };
    let Ok(current) = mem_current_text.trim().parse::<u64>() else {
        return host;
    };
    if limit >= host.total_bytes {
        return host;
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

#[cfg(not(windows))]
pub fn sample_system_ram() -> Option<RamSample> {
    use std::io::Read;
    let mut file = std::fs::File::open("/proc/meminfo").ok()?;
    let mut buf = String::new();
    file.take(64 * 1024).read_to_string(&mut buf).ok()?;
    let host = parse_proc_meminfo(&buf)?;
    if let (Ok(max_txt), Ok(cur_txt)) = (
        std::fs::read_to_string("/sys/fs/cgroup/memory.max"),
        std::fs::read_to_string("/sys/fs/cgroup/memory.current"),
    ) {
        return Some(apply_cgroup_v2_limit(host, &max_txt, &cur_txt));
    }
    Some(host)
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
                while !stop_flag.load(Ordering::Relaxed) {
                    if let Some(sample) = sample_system_ram() {
                        if let Some(reason) = cfg.evaluate(sample) {
                            eprintln!(
                                "[strata-ram-watchdog] EMERGENCY: {reason} — exiting cleanly to prevent OS OOM freeze"
                            );
                            std::process::exit(137);
                        }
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
        let cfg = RamWatchdogConfig::default();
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
    fn sample_system_ram_returns_nonzero_total() {
        let sample = sample_system_ram().expect("system RAM query should succeed");
        assert!(sample.total_bytes > 0);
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
        let constrained_host = RamSample { total_bytes: 16, used_bytes: 14, free_bytes: 2 };
        let constrained = apply_cgroup_v2_limit(constrained_host, "8", "1");
        assert_eq!(constrained.free_bytes, 2);
        assert_eq!(constrained.used_bytes, 1);
    }
}
