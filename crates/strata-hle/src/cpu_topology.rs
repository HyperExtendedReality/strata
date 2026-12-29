//! Console CPU layout on the host's processors.
//!
//! A title pins threads with console processor numbers (the Series X|S game
//! partition: 7 cores, 14 logical processors with SMT). Strata maps console
//! processor `i` onto the host's `i`-th logical processor in this order:
//! performance cores before efficiency cores (CPU set `EfficiencyClass`),
//! the first logical processor of each physical core before SMT siblings.
//! So console cores land on distinct, fast host cores when the host has
//! them; with fewer host processors the mapping wraps.

use std::ffi::c_void;
use std::sync::OnceLock;

/// Logical processors the console gives a title.
pub const CONSOLE_PROCESSORS: u32 = 14;

/// One host logical processor (processor group 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostCpu {
    pub index: u8,
    pub core: u8,
    pub l3_cache_index: u8,
    pub efficiency_class: u8,
}

/// Host logical processors in mapping order (largest-L3 CCD first when detected).
pub fn host_order() -> &'static [HostCpu] {
    static O: OnceLock<Vec<HostCpu>> = OnceLock::new();
    O.get_or_init(|| order_with_preferred_mask(enumerate(), detect_largest_l3_ccd_mask()))
}

/// On Linux, warns when `RLIMIT_NICE` prevents deprioritizing background
/// worker threads. Returns `None` on Windows or when `RLIMIT_NICE` is sufficient.
pub fn check_linux_rlimit_nice_warning() -> Option<&'static str> {
    #[cfg(target_os = "linux")]
    {
        if crate::envx::var("STRATA_IGNORE_RLIMIT_NICE").is_ok_and(|v| v == "1") {
            return None;
        }
        if let Ok(limits) = std::fs::read_to_string("/proc/self/limits") {
            for line in limits.lines() {
                if line.starts_with("Max nice priority") {
                    let soft = line
                        .split_whitespace()
                        .nth(3)
                        .and_then(|s| s.parse::<u32>().ok());
                    if soft.is_some_and(|v| v >= 20) {
                        return None;
                    }
                }
            }
        }
        return Some(
            "Linux RLIMIT_NICE may prevent deprioritizing background workers; consider raising nice limit in /etc/security/limits.conf",
        );
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Puts performance cores first, one logical processor per core first.
/// When `STRATA_TITLE_AFFINITY=spread` is set, delegates to [`spread_affinity_order`]
/// so physical cores are filled before SMT siblings across L3/CCD boundaries.
pub fn order(mut cpus: Vec<HostCpu>) -> Vec<HostCpu> {
    if title_affinity_spread_enabled() {
        return spread_affinity_order(cpus);
    }
    // Rank of each logical processor within its core (0 = first sibling).
    let mut rank = vec![0u8; cpus.len()];
    let mut sorted = cpus.clone();
    sorted.sort_by_key(|c| (c.core, c.index));
    for (i, c) in sorted.iter().enumerate() {
        let r = sorted[..i].iter().filter(|o| o.core == c.core).count() as u8;
        if let Some(p) = cpus.iter().position(|x| x == c) {
            rank[p] = r;
        }
    }
    let mut keyed: Vec<(HostCpu, u8)> = cpus.drain(..).zip(rank).collect();
    keyed.sort_by_key(|(c, r)| {
        (
            c.l3_cache_index,
            std::cmp::Reverse(c.efficiency_class),
            *r,
            c.core,
            c.index,
        )
    });
    keyed.into_iter().map(|(c, _)| c).collect()
}

/// Returns whether `STRATA_TITLE_AFFINITY=spread` is requested.
///
/// When enabled, console logical processors `0..7` are spread across distinct
/// physical cores first (even across L3/CCD boundaries) instead of packing SMT
/// siblings on a single 4-core cluster.
pub fn title_affinity_spread_enabled() -> bool {
    crate::envx::var("STRATA_TITLE_AFFINITY")
        .map(|v| v.trim().eq_ignore_ascii_case("spread"))
        .unwrap_or(false)
}

/// Orders host logical processors in physical-core spread order: first logical
/// processor of every physical core (highest efficiency class first) before any
/// SMT sibling.
pub fn spread_affinity_order(mut cpus: Vec<HostCpu>) -> Vec<HostCpu> {
    let mut rank = vec![0u8; cpus.len()];
    let mut sorted = cpus.clone();
    sorted.sort_by_key(|c| (c.core, c.index));
    for (i, c) in sorted.iter().enumerate() {
        let r = sorted[..i].iter().filter(|o| o.core == c.core).count() as u8;
        if let Some(p) = cpus.iter().position(|x| x == c) {
            rank[p] = r;
        }
    }
    let mut keyed: Vec<(HostCpu, u8)> = cpus.drain(..).zip(rank).collect();
    keyed.sort_by_key(|(c, r)| (*r, std::cmp::Reverse(c.efficiency_class), c.core, c.index));
    keyed.into_iter().map(|(c, _)| c).collect()
}

/// Orders host CPUs, preferring logical processors inside `preferred_l3_mask`
/// (from `GetLogicalProcessorInformationEx(RelationCache)` largest-L3 CCD detection)
/// when available and non-empty.
pub fn order_with_preferred_mask(
    cpus: Vec<HostCpu>,
    preferred_l3_mask: Option<u64>,
) -> Vec<HostCpu> {
    let ordered = order(cpus);
    let Some(mask) = preferred_l3_mask.filter(|&m| m != 0) else {
        return ordered;
    };
    if title_affinity_spread_enabled() {
        return ordered;
    }
    let (mut primary, mut secondary): (Vec<HostCpu>, Vec<HostCpu>) = ordered
        .into_iter()
        .partition(|c| c.index < 64 && (mask & (1u64 << c.index)) != 0);
    primary.append(&mut secondary);
    primary
}

/// Given `(cache_size_bytes, group0_processor_mask)` entries for all L3 caches,
/// returns the union mask of logical processors sharing the largest L3 cache(s).
pub fn select_largest_l3_ccd_mask(l3_caches: &[(u32, u64)]) -> u64 {
    let Some(max_size) = l3_caches.iter().map(|&(sz, _)| sz).max().filter(|&s| s > 0) else {
        return 0;
    };
    l3_caches
        .iter()
        .filter(|&&(sz, _)| sz == max_size)
        .fold(0u64, |acc, &(_, mask)| acc | mask)
}

/// Queries Windows `GetLogicalProcessorInformationEx(RelationCache)` to detect
/// the logical processor mask of the largest L3 cache domain (e.g. the V-Cache
/// CCD on dual-CCD X3D CPUs).
#[cfg(windows)]
pub fn detect_largest_l3_ccd_mask() -> Option<u64> {
    static MASK: OnceLock<Option<u64>> = OnceLock::new();
    *MASK.get_or_init(|| {
        const RELATION_CACHE: u32 = 2;
        const ENTRY_MIN: usize = 56;
        unsafe extern "system" {
            fn GetLogicalProcessorInformationEx(
                relationship: u32,
                buffer: *mut u8,
                returned_len: *mut u32,
            ) -> i32;
        }
        let mut len = 0u32;
        unsafe { GetLogicalProcessorInformationEx(RELATION_CACHE, std::ptr::null_mut(), &mut len) };
        if len == 0 {
            return None;
        }
        let mut words = vec![0u64; (len as usize).div_ceil(8)];
        if unsafe {
            GetLogicalProcessorInformationEx(RELATION_CACHE, words.as_mut_ptr().cast(), &mut len)
        } == 0
        {
            return None;
        }
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), len as usize) };
        let mut caches = Vec::new();
        let mut at = 0usize;
        while at + 8 <= bytes.len() {
            let rel = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
            if size < 8 || at + size > bytes.len() {
                break;
            }
            if rel == RELATION_CACHE && size >= ENTRY_MIN {
                // CACHE_RELATIONSHIP: Level at +8, CacheSize (u32) at +12,
                // GroupMask.Mask (u64) at +40, GroupMask.Group (u16) at +48.
                let level = bytes[at + 8];
                let group = u16::from_le_bytes(bytes[at + 48..at + 50].try_into().unwrap());
                if level == 3 && group == 0 {
                    let cache_size =
                        u32::from_le_bytes(bytes[at + 12..at + 16].try_into().unwrap());
                    let mask = u64::from_le_bytes(bytes[at + 40..at + 48].try_into().unwrap());
                    if mask != 0 {
                        caches.push((cache_size, mask));
                    }
                }
            }
            at += size;
        }
        let mask = select_largest_l3_ccd_mask(&caches);
        (mask != 0).then_some(mask)
    })
}

/// Returns whether `scx_lavd` (`sched_ext`) is active on Linux so single-core
/// pinning yields to the kernel's latency-aware virtual-deadline scheduler.
pub fn is_scx_lavd_active() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/sys/kernel/sched_ext/root/ops")
            .map(|s| s.trim().contains("lavd"))
            .unwrap_or(false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Best-effort Linux EEVDF fair time-slice hint via `SYS_sched_setattr` (nr 314).
/// `slice_us`: `200` for prompt/present threads, `500` for frame threads, `0` for default.
pub fn set_linux_eevdf_slice_us(slice_us: u64) -> bool {
    #[cfg(target_os = "linux")]
    {
        const SYS_SCHED_SETATTR: i64 = 314;
        #[repr(C)]
        struct SchedAttr {
            size: u32,
            sched_policy: u32,
            sched_flags: u64,
            sched_nice: i32,
            sched_priority: u32,
            sched_runtime: u64,
            sched_deadline: u64,
            sched_period: u64,
            sched_util_min: u32,
            sched_util_max: u32,
        }
        let attr = SchedAttr {
            size: std::mem::size_of::<SchedAttr>() as u32,
            sched_policy: 0, // SCHED_OTHER
            sched_flags: 0,
            sched_nice: 0,
            sched_priority: 0,
            sched_runtime: slice_us.saturating_mul(1000),
            sched_deadline: 0,
            sched_period: 0,
            sched_util_min: 0,
            sched_util_max: 0,
        };
        unsafe extern "C" {
            fn syscall(num: i64, ...) -> i64;
        }
        unsafe { syscall(SYS_SCHED_SETATTR, 0i32, &attr as *const SchedAttr, 0u32) == 0 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = slice_us;
        false
    }
}

/// Parses Linux sysfs `/sys/devices/system/cpu/cpuN` topology (core_id + L3 cache id).
#[cfg(target_os = "linux")]
pub fn probe_linux_sysfs_topology() -> Vec<HostCpu> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") else {
        return out;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        let Some(idx_str) = s.strip_prefix("cpu") else {
            continue;
        };
        let Ok(index) = idx_str.parse::<u8>() else {
            continue;
        };
        let base = entry.path();
        let core = std::fs::read_to_string(base.join("topology/core_id"))
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(index);
        let l3 = std::fs::read_to_string(base.join("cache/index3/id"))
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0);
        out.push(HostCpu {
            index,
            core,
            efficiency_class: 0,
            l3_cache_index: l3,
        });
    }
    out.sort_by_key(|c| c.index);
    out
}

#[cfg(not(windows))]
pub fn detect_largest_l3_ccd_mask() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        if is_scx_lavd_active() {
            return None;
        }
        let cpus = probe_linux_sysfs_topology();
        let mask = primary_ccd_affinity_mask(&cpus);
        (mask != 0).then_some(mask)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Returns the affinity bitmask of logical processors sharing the primary (first)
/// L3 cache / CCD domain, keeping GPU submit/prep threads on the V-Cache CCD on
/// dual-CCD X3D CPUs.
pub fn primary_ccd_affinity_mask(cpus: &[HostCpu]) -> u64 {
    let Some(primary_l3) = cpus.first().map(|c| c.l3_cache_index) else {
        return 0;
    };
    let mut mask = 0u64;
    for c in cpus {
        if c.l3_cache_index == primary_l3 && c.index < 64 {
            mask |= 1u64 << c.index;
        }
    }
    mask
}

/// Applies the primary (largest-L3) CCD affinity mask to the current thread and
/// publishes it to `strata-gpu` worker threads.
pub fn apply_primary_ccd_affinity() -> bool {
    let mask = detect_largest_l3_ccd_mask()
        .filter(|&m| m != 0)
        .unwrap_or_else(|| primary_ccd_affinity_mask(host_order()));
    if mask == 0 {
        return false;
    }
    strata_gpu::async_submit::set_primary_ccd_affinity_mask(mask);
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut c_void;
            fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
        }
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask as usize) != 0 }
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(windows)]
fn enumerate() -> Vec<HostCpu> {
    unsafe extern "system" {
        fn GetSystemCpuSetInformation(
            info: *mut u8,
            len: u32,
            returned: *mut u32,
            process: *mut c_void,
            flags: u32,
        ) -> i32;
    }
    let mut len = 0u32;
    // SAFETY: a size query, then a buffer of that size.
    unsafe {
        GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut len, std::ptr::null_mut(), 0)
    };
    if len == 0 {
        return fallback();
    }
    let mut buf = vec![0u8; len as usize];
    if unsafe {
        GetSystemCpuSetInformation(buf.as_mut_ptr(), len, &mut len, std::ptr::null_mut(), 0)
    } == 0
    {
        return fallback();
    }
    // SYSTEM_CPU_SET_INFORMATION: Size u32, Type u32, then CpuSet { Id u32,
    // Group u16, LogicalProcessorIndex u8, CoreIndex u8, LastLevelCacheIndex u8,
    // NumaNodeIndex u8, EfficiencyClass u8, ... }.
    let mut out = Vec::new();
    let mut at = 0usize;
    while at + 20 <= buf.len() {
        let size = u32::from_le_bytes(buf[at..at + 4].try_into().unwrap()) as usize;
        let ty = u32::from_le_bytes(buf[at + 4..at + 8].try_into().unwrap());
        if size == 0 {
            break;
        }
        let group = u16::from_le_bytes(buf[at + 12..at + 14].try_into().unwrap());
        if ty == 0 && group == 0 {
            out.push(HostCpu {
                index: buf[at + 14],
                core: buf[at + 15],
                l3_cache_index: buf[at + 16],
                efficiency_class: buf[at + 18],
            });
        }
        at += size;
    }
    if out.is_empty() { fallback() } else { out }
}

#[cfg(not(windows))]
fn enumerate() -> Vec<HostCpu> {
    fallback()
}

fn fallback() -> Vec<HostCpu> {
    let n = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(64);
    (0..n)
        .map(|i| HostCpu {
            index: i as u8,
            core: i as u8,
            l3_cache_index: 0,
            efficiency_class: 0,
        })
        .collect()
}

/// The host logical processor console processor `i` runs on.
pub fn host_processor(i: u32, order: &[HostCpu]) -> u32 {
    if order.is_empty() {
        return i;
    }
    u32::from(order[i as usize % order.len()].index)
}

/// A console affinity mask as a host mask (group 0).
pub fn host_mask(console: u64, order: &[HostCpu]) -> u64 {
    let mut m = 0u64;
    for i in 0..64u32 {
        if console & (1 << i) != 0 {
            m |= 1 << (host_processor(i, order) & 63);
        }
    }
    if m == 0 { console } else { m }
}

/// `GROUP_AFFINITY` layout (Windows x64).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GroupAffinity {
    pub mask: usize,
    pub group: u16,
    pub reserved: [u16; 3],
}

#[cfg(windows)]
unsafe extern "system" {
    #[link_name = "SetThreadAffinityMask"]
    fn host_set_thread_affinity_mask(thread: *mut c_void, mask: usize) -> usize;
    #[link_name = "SetThreadGroupAffinity"]
    fn host_set_thread_group_affinity(
        thread: *mut c_void,
        group_affinity: *const GroupAffinity,
        previous_group_affinity: *mut GroupAffinity,
    ) -> i32;
    #[link_name = "SetThreadIdealProcessor"]
    fn host_set_thread_ideal_processor(thread: *mut c_void, ideal: u32) -> u32;
    #[link_name = "SetProcessAffinityMask"]
    fn host_set_process_affinity_mask(process: *mut c_void, mask: usize) -> i32;
}

/// Remaps a guest `SetThreadAffinityMask` call onto the host physical-core /
/// largest-L3 layout (or passes through if `STRATA_RAW_AFFINITY` is set).
#[cfg(windows)]
pub unsafe extern "win64" fn set_thread_affinity_mask_remapped(
    thread: *mut c_void,
    mask: usize,
) -> usize {
    if unpin_affinity_enabled() {
        let all = primary_ccd_affinity_mask(host_order());
        let wide = if all != 0 { all as usize } else { mask };
        return unsafe { host_set_thread_affinity_mask(thread, wide) };
    }
    let m = if crate::envx::var_os("STRATA_RAW_AFFINITY").is_some() {
        mask
    } else {
        host_mask(mask as u64, host_order()) as usize
    };
    unsafe { host_set_thread_affinity_mask(thread, m) }
}

/// Remaps a guest `SetThreadGroupAffinity` call onto the host physical-core /
/// largest-L3 layout (avoiding SMT sibling crowding on Windows).
#[cfg(windows)]
pub unsafe extern "win64" fn set_thread_group_affinity_remapped(
    thread: *mut c_void,
    group_affinity: *const c_void,
    previous_group_affinity: *mut c_void,
) -> i32 {
    if group_affinity.is_null() {
        return 0;
    }
    let mut ga = unsafe { *(group_affinity as *const GroupAffinity) };
    if ga.group == 0 && crate::envx::var_os("STRATA_RAW_AFFINITY").is_none() {
        if unpin_affinity_enabled() {
            let ccd = detect_largest_l3_ccd_mask()
                .filter(|&m| m != 0)
                .unwrap_or_else(|| primary_ccd_affinity_mask(host_order()));
            if ccd != 0 {
                ga.mask = ccd as usize;
            }
        } else {
            ga.mask = host_mask(ga.mask as u64, host_order()) as usize;
        }
    }
    unsafe {
        host_set_thread_group_affinity(thread, &ga, previous_group_affinity as *mut GroupAffinity)
    }
}

#[cfg(not(windows))]
pub unsafe extern "win64" fn set_thread_affinity_mask_remapped(
    _thread: *mut c_void,
    mask: usize,
) -> usize {
    mask
}

#[cfg(not(windows))]
pub unsafe extern "win64" fn set_thread_group_affinity_remapped(
    _thread: *mut c_void,
    group_affinity: *const c_void,
    _previous_group_affinity: *mut c_void,
) -> i32 {
    if group_affinity.is_null() { 0 } else { 1 }
}

#[cfg(windows)]
unsafe extern "win64" fn set_thread_ideal_processor(thread: *mut c_void, ideal: u32) -> u32 {
    // MAXIMUM_PROCESSORS (32) queries the current ideal processor.
    let host = if ideal >= 32 {
        ideal
    } else {
        host_processor(ideal, host_order())
    };
    unsafe { host_set_thread_ideal_processor(thread, host) }
}

#[cfg(windows)]
unsafe extern "win64" fn set_process_affinity_mask(process: *mut c_void, mask: usize) -> i32 {
    let m = host_mask(mask as u64, host_order()) as usize;
    unsafe { host_set_process_affinity_mask(process, m) }
}

/// `XSetThreadProcessor(thread, processor)`: the thread runs on that console
/// processor (an ideal processor plus a one-processor affinity).
#[cfg(windows)]
unsafe extern "win64" fn x_set_thread_processor(thread: *mut c_void, processor: u32) -> u32 {
    let host = host_processor(processor, host_order());
    unsafe {
        host_set_thread_ideal_processor(thread, host);
        host_set_thread_affinity_mask(thread, 1usize << (host & 63));
    }
    0
}

/// Affinity exports remapped onto the host layout across `kernelx`, `kernel32`,
/// `kernelbase`, and `api-ms-win-core-processtopology-*`.
pub fn resolve(dll: &str, func: &str) -> Option<usize> {
    if crate::envx::var_os("STRATA_RAW_AFFINITY").is_some() {
        return None;
    }
    let dll_lower = dll.to_ascii_lowercase();
    let is_kernelx = dll_lower == "kernelx.dll";
    let is_affinity_dll = is_kernelx
        || matches!(dll_lower.as_str(), "kernel32.dll" | "kernelbase.dll")
        || dll_lower.starts_with("api-ms-win-core-processtopology-")
        || dll_lower.starts_with("api-ms-win-core-processthreads-");
    if !is_affinity_dll {
        return None;
    }
    #[cfg(windows)]
    {
        let p = |f: *const ()| Some(f as usize);
        match func {
            "SetThreadAffinityMask" => p(set_thread_affinity_mask_remapped as *const ()),
            "SetThreadGroupAffinity" => p(set_thread_group_affinity_remapped as *const ()),
            "SetThreadIdealProcessor" if is_kernelx => p(set_thread_ideal_processor as *const ()),
            "SetProcessAffinityMask" if is_kernelx => p(set_process_affinity_mask as *const ()),
            "XSetThreadProcessor" if is_kernelx => p(x_set_thread_processor as *const ()),
            _ => None,
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (func, is_kernelx);
        None
    }
}

/// `STRATA_UNPIN_AFFINITY=1` unpins guest `SetThreadAffinityMask` so recorders aren't starved (Item 56).
pub fn unpin_affinity_enabled() -> bool {
    crate::envx::var("STRATA_UNPIN_AFFINITY").is_ok_and(|v| v == "1")
}

/// Optional dual-CCD Ryzen worker placement (`STRATA_CCD`, Item 56).
pub fn ccd_override() -> Option<usize> {
    crate::envx::var("STRATA_CCD")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
}

/// Non-invasive low-FPS simulation max-step delta-time cap (`STRATA_MAX_STEP_MS`, Item 56).
pub fn clamp_sim_step_ms(dt_ms: f64) -> f64 {
    let cap = crate::envx::var("STRATA_MAX_STEP_MS")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|&v| v > 0.0)
        .unwrap_or(100.0);
    dt_ms.min(cap)
}

/// Complete physical-core-first, X3D CCD-aware, GPU-lane-isolated affinity plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffinityPlan {
    /// Ordered host logical processor indices for title worker threads
    /// (one logical processor per physical core first, before SMT siblings).
    pub title_workers: Vec<u8>,
    /// Bitmask of all CPUs available to the title.
    pub title_mask: u64,
    /// Dedicated GPU submission lane CPU index (`STRATA_LANE_CORE`), if isolated.
    pub gpu_lane_cpu: Option<u8>,
    /// Bitmask for the isolated GPU submission lane (0 if not isolated).
    pub gpu_lane_mask: u64,
    /// Number of cores reported to the guest (`STRATA_REPORT_CORES`).
    pub reported_cores: usize,
}

impl AffinityPlan {
    /// Returns the host affinity mask for pinned console worker `worker_idx` (0..).
    pub fn worker_mask(&self, worker_idx: usize) -> u64 {
        if self.title_workers.is_empty() {
            return 0;
        }
        let cpu = self.title_workers[worker_idx % self.title_workers.len()];
        if cpu < 64 { 1u64 << cpu } else { 0 }
    }
}

/// Builds a physical-core-first affinity plan with optional X3D CCD pinning
/// (`own_cpus_mask`, `report_cores`) and GPU lane isolation (`lane_core`).
pub fn build_affinity_plan(
    cpus: &[HostCpu],
    report_cores: Option<usize>,
    own_cpus_mask: Option<u64>,
    lane_core: Option<u8>,
) -> AffinityPlan {
    let ordered = order(cpus.to_vec());
    let mut filtered: Vec<HostCpu> = if let Some(mask) = own_cpus_mask.filter(|&m| m != 0) {
        ordered
            .into_iter()
            .filter(|c| c.index < 64 && (mask & (1u64 << c.index)) != 0)
            .collect()
    } else {
        ordered
    };

    let (gpu_lane_cpu, gpu_lane_mask) = if let Some(lane) = lane_core {
        if lane < 64 && filtered.len() > 1 {
            filtered.retain(|c| c.index != lane);
            (Some(lane), 1u64 << lane)
        } else if lane < 64 {
            (Some(lane), 1u64 << lane)
        } else {
            (None, 0)
        }
    } else {
        (None, 0)
    };

    let title_workers: Vec<u8> = filtered.iter().map(|c| c.index).collect();
    let mut title_mask = 0u64;
    for &idx in &title_workers {
        if idx < 64 {
            title_mask |= 1u64 << idx;
        }
    }

    let reported_cores = report_cores
        .unwrap_or_else(|| title_workers.len().clamp(1, CONSOLE_PROCESSORS as usize))
        .clamp(1, 64);

    AffinityPlan {
        title_workers,
        title_mask,
        gpu_lane_cpu,
        gpu_lane_mask,
        reported_cores,
    }
}

fn parse_env_u64_hex_or_dec(names: &[&str]) -> Option<u64> {
    for name in names {
        if let Ok(raw) = crate::envx::var(name) {
            let trimmed = raw.trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                if let Ok(v) = u64::from_str_radix(hex, 16) {
                    return Some(v);
                }
            } else if let Ok(v) = trimmed.parse::<u64>() {
                return Some(v);
            }
        }
    }
    None
}

/// Reads `STRATA_REPORT_CORES`,
/// `STRATA_OWN_CPUS`, and `STRATA_LANE_CORE`
/// from the environment and builds an [`AffinityPlan`].
pub fn affinity_plan_from_env() -> AffinityPlan {
    let report_cores = parse_env_u64_hex_or_dec(&["STRATA_REPORT_CORES", "STRATA_REPORT_CORES"])
        .map(|v| v as usize);
    let own_cpus = parse_env_u64_hex_or_dec(&["STRATA_OWN_CPUS", "STRATA_OWN_CPUS"]);
    let lane_core =
        parse_env_u64_hex_or_dec(&["STRATA_LANE_CORE", "STRATA_LANE_CORE"]).map(|v| v as u8);
    build_affinity_plan(host_order(), report_cores, own_cpus, lane_core)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu(index: u8, core: u8, efficiency_class: u8) -> HostCpu {
        HostCpu {
            index,
            core,
            l3_cache_index: 0,
            efficiency_class,
        }
    }

    #[test]
    fn performance_cores_and_first_siblings_come_first() {
        // Two P-cores with SMT (0/1, 2/3) and two E-cores (4, 5).
        let host = vec![
            cpu(0, 0, 1),
            cpu(1, 0, 1),
            cpu(2, 1, 1),
            cpu(3, 1, 1),
            cpu(4, 2, 0),
            cpu(5, 3, 0),
        ];
        let o = order(host);
        let idx: Vec<u8> = o.iter().map(|c| c.index).collect();
        assert_eq!(idx, [0, 2, 1, 3, 4, 5]);
        assert_eq!(
            host_processor(1, &o),
            2,
            "console core 1 on the second P-core"
        );
        assert_eq!(host_mask(0b11, &o), 0b101);
        assert_eq!(host_processor(7, &o), 2, "wraps on a small host");
    }

    #[test]
    fn the_host_has_processors() {
        assert!(!host_order().is_empty());
        #[cfg(windows)]
        assert!(check_linux_rlimit_nice_warning().is_none());
    }

    #[test]
    fn primary_ccd_affinity_mask_groups_vcache_ccd() {
        let dual_ccd = vec![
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
                l3_cache_index: 1,
                efficiency_class: 1,
            },
            HostCpu {
                index: 3,
                core: 3,
                l3_cache_index: 1,
                efficiency_class: 1,
            },
        ];
        assert_eq!(primary_ccd_affinity_mask(&dual_ccd), 0b0011);
    }

    #[test]
    fn affinity_plan_spreads_8_workers_across_physical_cores_and_isolates_lane() {
        // 8-core SMT CPU: physical cores 0..8 have logical siblings (0,1), (2,3), ..., (14,15).
        let mut cpus = Vec::new();
        for core in 0..8u8 {
            cpus.push(HostCpu {
                index: core * 2,
                core,
                l3_cache_index: 0,
                efficiency_class: 1,
            });
            cpus.push(HostCpu {
                index: core * 2 + 1,
                core,
                l3_cache_index: 0,
                efficiency_class: 1,
            });
        }
        let plan = build_affinity_plan(&cpus, Some(8), None, Some(15));
        assert_eq!(plan.reported_cores, 8);
        assert_eq!(plan.gpu_lane_cpu, Some(15));
        assert_eq!(plan.gpu_lane_mask, 1u64 << 15);
        assert!(!plan.title_workers.contains(&15));
        // First 8 workers must land on distinct physical cores (0,2,4,6,8,10,12,14).
        let first_eight: Vec<u8> = plan.title_workers[..8].to_vec();
        assert_eq!(first_eight, vec![0, 2, 4, 6, 8, 10, 12, 14]);
        assert_eq!(plan.worker_mask(1), 1u64 << 2);
    }

    #[test]
    fn affinity_plan_respects_own_cpus_mask_for_x3d_ccd() {
        let mut cpus = Vec::new();
        for core in 0..8u8 {
            cpus.push(HostCpu {
                index: core,
                core,
                l3_cache_index: 0,
                efficiency_class: 1,
            });
        }
        for core in 8..16u8 {
            cpus.push(HostCpu {
                index: core,
                core,
                l3_cache_index: 1,
                efficiency_class: 1,
            });
        }
        // Pin exclusively to CCD0 (bits 0..8).
        let plan = build_affinity_plan(&cpus, Some(8), Some(0xFF), None);
        assert_eq!(plan.title_mask, 0xFF);
        assert_eq!(plan.title_workers.len(), 8);
    }

    #[test]
    fn select_largest_l3_ccd_mask_picks_vcache_ccd() {
        // Dual-CCD X3D: CCD0 has 32 MiB L3 (bits 0..8), CCD1 has 96 MiB V-Cache L3 (bits 8..16).
        let caches = [(32 << 20, 0x00FFu64), (96 << 20, 0xFF00u64)];
        assert_eq!(select_largest_l3_ccd_mask(&caches), 0xFF00);
        // Symmetric dual-CCD: both have 32 MiB L3 -> union of both.
        let sym = [(32 << 20, 0x00FFu64), (32 << 20, 0xFF00u64)];
        assert_eq!(select_largest_l3_ccd_mask(&sym), 0xFFFF);
        assert_eq!(select_largest_l3_ccd_mask(&[]), 0);
    }

    #[cfg(windows)]
    #[test]
    fn resolves_affinity_apis_across_kernel_dlls() {
        for dll in ["kernelx.dll", "kernel32.dll", "kernelbase.dll"] {
            assert!(resolve(dll, "SetThreadAffinityMask").is_some(), "{dll}");
            assert!(resolve(dll, "SetThreadGroupAffinity").is_some(), "{dll}");
        }
        assert!(resolve("user32.dll", "SetThreadAffinityMask").is_none());
    }
}
