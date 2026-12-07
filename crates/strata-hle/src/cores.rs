//! Physical-core-first thread affinity (`spread`), lock-free chunked
//! parallel iteration (`wide_each`) with `STRATA_WIDE_THREADS` override,
//! and dedicated `STRATA_LANE_CORE` pinning (including uniform 8+ core CPUs).

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::cpu_topology::{HostCpu, host_order};

/// Helper-thread priority level controlled by `STRATA_HELPER_PRIORITY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelperPriority {
    /// Win32 `THREAD_PRIORITY_LOWEST` (-2).
    Lowest,
    /// Win32 `THREAD_PRIORITY_BELOW_NORMAL` (-1).
    BelowNormal,
    /// Win32 `THREAD_PRIORITY_NORMAL` (0).
    Normal,
}

impl HelperPriority {
    pub const fn win32_value(self) -> i32 {
        match self {
            Self::Lowest => -2,
            Self::BelowNormal => -1,
            Self::Normal => 0,
        }
    }
}

/// Parses `STRATA_HELPER_PRIORITY` (`lowest`/`-2`, `below_normal`/`-1`/`1`, `normal`/`0`/`off`).
pub fn parse_helper_priority(raw: Option<&str>, physical_cores: usize) -> HelperPriority {
    if let Some(s) = raw.map(str::trim) {
        if s.eq_ignore_ascii_case("lowest") || s == "-2" {
            return HelperPriority::Lowest;
        }
        if s.eq_ignore_ascii_case("below_normal")
            || s.eq_ignore_ascii_case("below-normal")
            || s == "-1"
            || s == "1"
            || s.eq_ignore_ascii_case("true")
            || s.eq_ignore_ascii_case("on")
        {
            return HelperPriority::BelowNormal;
        }
        if s.eq_ignore_ascii_case("normal")
            || s == "0"
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("off")
        {
            return HelperPriority::Normal;
        }
    }
    // Default: lower helper-thread priority on 6-8 core CPUs to reduce audio stutter.
    if (6..=8).contains(&physical_cores) {
        HelperPriority::BelowNormal
    } else {
        HelperPriority::Normal
    }
}

/// Returns the effective helper-thread priority from `STRATA_HELPER_PRIORITY` and host topology.
pub fn helper_priority_from_env() -> HelperPriority {
    let mut distinct_cores: Vec<u8> = host_order().iter().map(|c| c.core).collect();
    distinct_cores.sort_unstable();
    distinct_cores.dedup();
    let env = crate::envx::var("STRATA_HELPER_PRIORITY").ok();
    parse_helper_priority(env.as_deref(), distinct_cores.len())
}

/// Applies [`helper_priority_from_env`] to the current thread. Returns `true` if applied.
pub fn apply_helper_priority_for_current_thread() -> bool {
    let prio = helper_priority_from_env();
    if prio == HelperPriority::Normal {
        return false;
    }
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut c_void;
            fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
        }
        unsafe { SetThreadPriority(GetCurrentThread(), prio.win32_value()) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = prio;
        false
    }
}

/// Parses a `STRATA_WIDE_THREADS` value into a positive worker count.
pub fn parse_wide_threads(raw: &str) -> Option<usize> {
    let n = raw.trim().parse::<usize>().ok()?;
    (n > 0).then_some(n)
}

/// Returns the `STRATA_WIDE_THREADS` worker override if set to a positive integer.
pub fn wide_threads_override() -> Option<usize> {
    crate::envx::var("STRATA_WIDE_THREADS")
        .ok()
        .as_deref()
        .and_then(parse_wide_threads)
}

/// Resolves the effective worker count for [`wide_each`], applying
/// `STRATA_WIDE_THREADS` when configured.
pub fn effective_wide_threads(requested: usize) -> usize {
    wide_threads_override().unwrap_or(requested).max(1)
}

/// Selects a dedicated logical CPU index for background lane pinning
/// (`STRATA_LANE_CORE`).
///
/// Selection order:
/// - Explicit `"0"` / `"false"` / `"off"` disables pinning (`None`).
/// - Explicit numeric logical CPU index pins to that CPU if present in `cpus`.
/// - Otherwise (auto / `"1"` / `"true"`):
///   1. Hybrid P/E topology: first logical processor of the lowest efficiency class.
///   2. Multi-CCD / multi-L3 topology: first logical processor on a secondary L3 domain.
///   3. Uniform 8+ physical-core topology: first logical processor of the highest
///      physical core (outside the 7-core console game partition).
pub fn select_lane_core(override_val: Option<&str>, cpus: &[HostCpu]) -> Option<u8> {
    if cpus.is_empty() {
        return None;
    }
    if let Some(raw) = override_val {
        let s = raw.trim();
        if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") {
            return None;
        }
        if let Ok(idx) = s.parse::<u8>() {
            return cpus.iter().find(|c| c.index == idx).map(|c| c.index);
        }
    }

    // 1. Hybrid P/E: pick an E-core (lowest efficiency_class).
    let min_eff = cpus.iter().map(|c| c.efficiency_class).min()?;
    let max_eff = cpus.iter().map(|c| c.efficiency_class).max()?;
    if min_eff != max_eff {
        return cpus
            .iter()
            .filter(|c| c.efficiency_class == min_eff)
            .min_by_key(|c| (c.core, c.index))
            .map(|c| c.index);
    }

    // 2. Multi-L3 / dual-CCD: pick first logical processor on a secondary L3 domain.
    let primary_l3 = cpus.first()?.l3_cache_index;
    if let Some(secondary) = cpus
        .iter()
        .filter(|c| c.l3_cache_index != primary_l3)
        .min_by_key(|c| (c.core, c.index))
    {
        return Some(secondary.index);
    }

    // 3. Uniform 8+ physical cores: reserve the highest physical core outside the
    //    7-core console game partition.
    let mut distinct_cores: Vec<u8> = cpus.iter().map(|c| c.core).collect();
    distinct_cores.sort_unstable();
    distinct_cores.dedup();
    if distinct_cores.len() >= 8 {
        let target_core = *distinct_cores.last()?;
        return cpus
            .iter()
            .filter(|c| c.core == target_core)
            .min_by_key(|c| c.index)
            .map(|c| c.index);
    }

    None
}

/// Returns the selected lane core for the host CPU topology, honoring `STRATA_LANE_CORE`.
pub fn lane_core() -> Option<u8> {
    let env = crate::envx::var("STRATA_LANE_CORE").ok();
    select_lane_core(env.as_deref(), host_order())
}

/// Pins the current thread to [`lane_core`] if one is selected.
/// Returns `Some(cpu_index)` if pinning succeeded.
pub fn pin_current_thread_to_lane_core() -> Option<u8> {
    let cpu = lane_core()?;
    if cpu >= 64 {
        return None;
    }
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut c_void;
            fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
        }
        let mask = 1usize << (cpu as usize);
        if unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) } != 0 {
            return Some(cpu);
        }
        None
    }
    #[cfg(not(windows))]
    {
        let _ = cpu;
        None
    }
}

/// Orders logical CPU indices so that all physical cores are assigned first
/// before any SMT/hyperthreading sibling is used (`spread` policy).
pub fn physical_core_first_order(physical_cores: &[usize], smt_siblings: &[usize]) -> Vec<usize> {
    let mut order = Vec::with_capacity(physical_cores.len() + smt_siblings.len());
    order.extend_from_slice(physical_cores);
    for &sib in smt_siblings {
        if !order.contains(&sib) {
            order.push(sib);
        }
    }
    order
}

/// Lock-free chunked parallel `for_each` over `items`.
///
/// Workers claim contiguous chunks of `chunk_size` elements via a single
/// `AtomicUsize::fetch_add`, eliminating mutex contention while preserving
/// cache locality. Honors `STRATA_WIDE_THREADS` when set.
pub fn wide_each<T, F>(items: &[T], chunk_size: usize, workers: usize, f: F)
where
    T: Sync,
    F: Fn(usize, &T) + Sync,
{
    if items.is_empty() {
        return;
    }
    let chunk_size = chunk_size.max(1);
    let workers = effective_wide_threads(workers).min(items.len().div_ceil(chunk_size));
    if workers == 1 {
        for (i, item) in items.iter().enumerate() {
            f(i, item);
        }
        return;
    }

    let cursor = AtomicUsize::new(0);
    let len = items.len();
    let f_ref = &f;
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let start = cursor.fetch_add(chunk_size, Ordering::Relaxed);
                    if start >= len {
                        break;
                    }
                    let end = (start + chunk_size).min(len);
                    for (offset, item) in items[start..end].iter().enumerate() {
                        f_ref(start + offset, item);
                    }
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_puts_physical_cores_before_smt_siblings() {
        let order = physical_core_first_order(&[0, 2, 4, 6], &[1, 3, 5, 7, 2]);
        assert_eq!(order, vec![0, 2, 4, 6, 1, 3, 5, 7]);
    }

    #[test]
    fn wide_each_visits_every_element_once() {
        let data: Vec<usize> = (0..257).collect();
        let sum = AtomicUsize::new(0);
        wide_each(&data, 16, 4, |idx, &val| {
            assert_eq!(idx, val);
            sum.fetch_add(val, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 256 * 257 / 2);
    }

    #[test]
    fn parse_wide_threads_validates_positive_integers() {
        assert_eq!(parse_wide_threads("4"), Some(4));
        assert_eq!(parse_wide_threads(" 12 "), Some(12));
        assert_eq!(parse_wide_threads("0"), None);
        assert_eq!(parse_wide_threads("-2"), None);
        assert_eq!(parse_wide_threads("abc"), None);
    }

    #[test]
    fn select_lane_core_supports_uniform_8_plus_cores() {
        // 8 physical cores, 16 threads (uniform L3 and efficiency class)
        let uniform8: Vec<HostCpu> = (0..16u8)
            .map(|i| HostCpu {
                index: i,
                core: i / 2,
                l3_cache_index: 0,
                efficiency_class: 0,
            })
            .collect();
        // Should pick first logical processor of core 7 -> index 14.
        assert_eq!(select_lane_core(None, &uniform8), Some(14));
        assert_eq!(select_lane_core(Some("0"), &uniform8), None);
        assert_eq!(select_lane_core(Some("6"), &uniform8), Some(6));

        // 6 physical cores (uniform) -> no spare core outside 7-core console partition.
        let uniform6: Vec<HostCpu> = (0..12u8)
            .map(|i| HostCpu {
                index: i,
                core: i / 2,
                l3_cache_index: 0,
                efficiency_class: 0,
            })
            .collect();
        assert_eq!(select_lane_core(None, &uniform6), None);
    }

    #[test]
    fn select_lane_core_prefers_ecore_or_secondary_ccd() {
        let hybrid = vec![
            HostCpu {
                index: 0,
                core: 0,
                l3_cache_index: 0,
                efficiency_class: 1,
            },
            HostCpu {
                index: 1,
                core: 1,
                l3_cache_index: 0,
                efficiency_class: 1,
            },
            HostCpu {
                index: 2,
                core: 2,
                l3_cache_index: 0,
                efficiency_class: 0,
            },
        ];
        assert_eq!(select_lane_core(None, &hybrid), Some(2));

        let dual_ccd = vec![
            HostCpu {
                index: 0,
                core: 0,
                l3_cache_index: 0,
                efficiency_class: 0,
            },
            HostCpu {
                index: 1,
                core: 1,
                l3_cache_index: 1,
                efficiency_class: 0,
            },
        ];
        assert_eq!(select_lane_core(None, &dual_ccd), Some(1));
    }
}
