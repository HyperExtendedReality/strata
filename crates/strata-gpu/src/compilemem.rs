//! Driver shader-compile commit-floor memory guard and private-bytes cost estimator.
//!
//! Vulkan/D3D driver shader compilers run in-process on pipeline worker threads
//! and can allocate gigabytes of scratch memory per large shader. If system
//! commit is exhausted inside a driver DLL, the process aborts with an
//! uncatchable OOM error. This guard prevents starting a new compile unless
//! available system commit minus the expected cost of in-flight compiles stays
//! above the hard commit floor (default 4 GiB, `STRATA_COMMIT_FLOOR_MB`).
//!
//! Free physical memory is a soft throttle (default 4 GiB,
//! `STRATA_MEMORY_FLOOR_MB`): below it, compiles serialize one at a time so
//! loading still progresses without refusing compiles.
//!
//! While any compile is in flight, process private bytes are sampled every
//! 250 ms so transient compiler scratch peaks are observed and fed back into
//! [`CompileCostEstimator`]. `STRATA_COMPILE_MEMORY=0` disables admission
//! gating while still recording measurements.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

const MB: u64 = 1 << 20;

/// Default soft floor of free physical memory (4 GiB): compiles already running
/// go on growing below it, and the RAM watchdog ends the run at 0.75 GiB (run G349:
/// eight compiles of a minute each took 14 GiB).
pub const DEFAULT_PHYSICAL_FLOOR_MB: u64 = 4096;
/// Default hard floor of remaining system commit (4 GiB).
pub const DEFAULT_COMMIT_FLOOR_MB: u64 = 4096;

/// Initial expected memory cost of one shader compile before samples exist (1 GiB).
pub const FIRST_GUESS_BYTES: u64 = 1 << 30;
/// Minimum clamped learned compile cost (256 MiB).
pub const MIN_ESTIMATE_BYTES: u64 = 256 * MB;
/// Maximum clamped learned compile cost (6 GiB).
pub const MAX_ESTIMATE_BYTES: u64 = 6 << 30;
/// Number of completed compiles before the learned estimate replaces [`FIRST_GUESS_BYTES`].
pub const TRUSTED_AFTER_SAMPLES: u64 = 4;
/// Interval between process private-bytes samples while compiles are running.
pub const SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
/// Maximum wait for a background pipeline worker before deferring a compile.
pub const WAIT_WORKER: Duration = Duration::from_secs(10);
/// Maximum wait for a non-worker thread (e.g., draw thread) before deferring.
pub const WAIT_OTHER: Duration = Duration::from_millis(1000);
/// How long a background worker waits for other compiles to give their memory
/// back while system commit or free physical memory is under its floor. Compiling regardless after
/// [`WAIT_WORKER`] is what let commit run out (runs G236 and G238).
pub const WAIT_WORKER_COMMIT: Duration = Duration::from_secs(120);

/// Snapshot of host physical and commit memory headroom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryFigures {
    pub physical: u64,
    pub free_physical: u64,
    pub free_commit: u64,
}

/// Configured physical (soft) and commit (hard) memory floors in bytes.
/// A floor of `0` disables that check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryFloors {
    pub physical: u64,
    pub commit: u64,
}

impl Default for MemoryFloors {
    fn default() -> Self {
        Self {
            physical: DEFAULT_PHYSICAL_FLOOR_MB * MB,
            commit: DEFAULT_COMMIT_FLOOR_MB * MB,
        }
    }
}

/// Admission verdict for starting one more driver shader compile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompileVerdict {
    /// Proceed immediately.
    Allow,
    /// Free physical memory is below the soft floor; serialize compiles (1 at a time).
    Throttle,
    /// Remaining system commit would drop below the hard floor; defer compile.
    Commit,
}

impl CompileVerdict {
    /// Returns `true` when the compile must be deferred (only for commit floor).
    pub const fn refuses(self) -> bool {
        matches!(self, Self::Commit)
    }
}

/// Parses floor overrides (in MiB) from optional strings; invalid values fall back to defaults.
pub fn floors_of(physical_mb: Option<&str>, commit_mb: Option<&str>) -> MemoryFloors {
    let parse_mb = |v: Option<&str>, default: u64| {
        v.and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(default)
            .saturating_mul(MB)
    };
    MemoryFloors {
        physical: parse_mb(physical_mb, DEFAULT_PHYSICAL_FLOOR_MB),
        commit: parse_mb(commit_mb, DEFAULT_COMMIT_FLOOR_MB),
    }
}

/// Evaluates whether `projected_bytes` more memory may be committed.
/// Unknown figures (`None`) return [`CompileVerdict::Allow`].
pub fn decide(
    projected_bytes: u64,
    figures: Option<MemoryFigures>,
    floors: MemoryFloors,
) -> CompileVerdict {
    let Some(f) = figures else {
        return CompileVerdict::Allow;
    };
    if floors.commit > 0 && f.free_commit.saturating_sub(projected_bytes) < floors.commit {
        return CompileVerdict::Commit;
    }
    if floors.physical > 0 && f.free_physical.saturating_sub(projected_bytes) < floors.physical {
        return CompileVerdict::Throttle;
    }
    CompileVerdict::Allow
}

/// Evaluates whether one more compile may start given `running` active compiles
/// each expected to consume `expected` bytes, plus whether an allocation just
/// failed with OOM (`just_failed`).
pub fn admit(
    figures: Option<MemoryFigures>,
    floors: MemoryFloors,
    running: usize,
    expected: u64,
    just_failed: bool,
) -> CompileVerdict {
    let verdict = decide((running as u64).saturating_mul(expected), figures, floors);
    if verdict == CompileVerdict::Allow && just_failed && running > 0 {
        CompileVerdict::Throttle
    } else {
        verdict
    }
}

/// Learned per-compile memory cost estimator driven by 250 ms private-bytes sampling.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompileCostEstimator {
    samples: u64,
    mean: f64,
    peak: f64,
}

impl CompileCostEstimator {
    pub fn record(&mut self, bytes: u64) {
        let b = bytes as f64;
        self.samples += 1;
        self.mean = if self.samples == 1 {
            b
        } else {
            self.mean * 0.8 + b * 0.2
        };
        self.peak = (self.peak * 0.95).max(b);
    }

    /// Expected bytes one compile will consume.
    pub fn expected(&self) -> u64 {
        if self.samples < TRUSTED_AFTER_SAMPLES {
            return FIRST_GUESS_BYTES
                .max(self.peak as u64)
                .min(MAX_ESTIMATE_BYTES);
        }
        ((self.mean * 1.5).max(self.peak * 0.5) as u64)
            .clamp(MIN_ESTIMATE_BYTES, MAX_ESTIMATE_BYTES)
    }

    pub const fn samples(&self) -> u64 {
        self.samples
    }
}

/// Queries current Windows system physical and commit memory headroom.
pub fn system_memory_figures() -> Option<MemoryFigures> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
            return Some(MemoryFigures {
                physical: status.total_phys,
                free_physical: status.avail_phys,
                free_commit: status.avail_page_file,
            });
        }
    }
    None
}

/// Queries the current process's private committed bytes (`PrivateUsage`).
pub fn process_private_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCountersEx {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
            private_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCountersEx,
                cb: u32,
            ) -> i32;
        }
        let mut counters = std::mem::MaybeUninit::<ProcessMemoryCountersEx>::zeroed();
        let cb = std::mem::size_of::<ProcessMemoryCountersEx>() as u32;
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), counters.as_mut_ptr(), cb) } != 0 {
            let c = unsafe { counters.assume_init() };
            return Some(c.private_usage as u64);
        }
    }
    None
}

/// Returns whether compile memory admission is enabled (`STRATA_COMPILE_MEMORY != "0"`).
pub fn compile_memory_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::envx::var_os("STRATA_COMPILE_MEMORY").is_none_or(|v| v != "0"))
}

/// Returns the configured memory floors for this process.
pub fn configured_floors() -> MemoryFloors {
    static FLOORS: OnceLock<MemoryFloors> = OnceLock::new();
    *FLOORS.get_or_init(|| {
        floors_of(
            crate::envx::var("STRATA_MEMORY_FLOOR_MB").ok().as_deref(),
            crate::envx::var("STRATA_COMMIT_FLOOR_MB").ok().as_deref(),
        )
    })
}

struct RunningCompile {
    id: u64,
    start_private: u64,
    peak_private: u64,
    max_concurrent: usize,
}

struct GuardState {
    next_id: u64,
    running: Vec<RunningCompile>,
    estimator: CompileCostEstimator,
    deferred_count: u64,
}

/// Coordinates concurrent driver shader compiles against the commit floor and
/// samples process private bytes every 250 ms while compiles are active.
pub struct CompileMemoryGuard {
    state: Arc<(Mutex<GuardState>, Condvar)>,
    floors: MemoryFloors,
    enabled: bool,
    sampler_started: AtomicBool,
    samples_taken: Arc<AtomicU64>,
}

/// RAII token representing an admitted shader compile. Dropping it releases the
/// slot and records the observed peak private-bytes delta in the estimator.
pub struct CompileGuardToken {
    id: u64,
    state: Arc<(Mutex<GuardState>, Condvar)>,
}

impl Drop for CompileGuardToken {
    fn drop(&mut self) {
        let (lock, cv) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let now_private = process_private_bytes().unwrap_or(0);
        if let Some(pos) = guard.running.iter().position(|r| r.id == self.id) {
            let entry = guard.running.swap_remove(pos);
            let peak = entry.peak_private.max(now_private);
            let delta = peak.saturating_sub(entry.start_private);
            if delta > 0 {
                let share = delta / (entry.max_concurrent.max(1) as u64);
                guard.estimator.record(share);
            }
        }
        cv.notify_all();
    }
}

impl CompileMemoryGuard {
    pub fn new(floors: MemoryFloors, enabled: bool) -> Self {
        Self {
            state: Arc::new((
                Mutex::new(GuardState {
                    next_id: 1,
                    running: Vec::new(),
                    estimator: CompileCostEstimator::default(),
                    deferred_count: 0,
                }),
                Condvar::new(),
            )),
            floors,
            enabled,
            sampler_started: AtomicBool::new(false),
            samples_taken: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Global process-wide compile memory guard.
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<CompileMemoryGuard> = OnceLock::new();
        GLOBAL.get_or_init(|| Self::new(configured_floors(), compile_memory_enabled()))
    }

    fn ensure_sampler(&self) {
        if !self.sampler_started.swap(true, Ordering::AcqRel) {
            let state = Arc::clone(&self.state);
            let samples = Arc::clone(&self.samples_taken);
            let _ = std::thread::Builder::new()
                .name("strata-compilemem-sampler".into())
                .spawn(move || {
                    loop {
                        let (lock, cv) = &*state;
                        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        let mut guard = cv
                            .wait_while(guard, |s| s.running.is_empty())
                            .unwrap_or_else(|e| e.into_inner());
                        if let Some(priv_bytes) = process_private_bytes() {
                            for r in &mut guard.running {
                                if priv_bytes > r.peak_private {
                                    r.peak_private = priv_bytes;
                                }
                            }
                            samples.fetch_add(1, Ordering::Relaxed);
                        }
                        drop(guard);
                        std::thread::sleep(SAMPLE_INTERVAL);
                    }
                });
        }
    }

    /// Attempts to admit a shader compile, waiting up to [`WAIT_WORKER`] or
    /// [`WAIT_OTHER`] if memory is tight. Returns `None` if deferred.
    pub fn try_begin(&self, is_worker: bool, just_failed: bool) -> Option<CompileGuardToken> {
        let timeout = if is_worker { WAIT_WORKER } else { WAIT_OTHER };
        self.try_begin_with_kind(timeout, just_failed, false, system_memory_figures)
    }

    /// Attempts to admit a fast graphics pipeline compile. Under soft physical
    /// `Throttle`, graphics compiles are not serialized behind slow compute
    /// compiles; hard `Commit` floor deferral is still strictly enforced.
    pub fn try_begin_graphics(
        &self,
        is_worker: bool,
        just_failed: bool,
    ) -> Option<CompileGuardToken> {
        let timeout = if is_worker { WAIT_WORKER } else { WAIT_OTHER };
        self.try_begin_with_kind(timeout, just_failed, true, system_memory_figures)
    }

    /// Testable admission entry point with injectable memory figures and timeout.
    pub fn try_begin_with<F>(
        &self,
        timeout: Duration,
        just_failed: bool,
        read_figures: F,
    ) -> Option<CompileGuardToken>
    where
        F: FnMut() -> Option<MemoryFigures>,
    {
        self.try_begin_with_kind(timeout, just_failed, false, read_figures)
    }

    /// Testable admission entry point distinguishing fast graphics compiles.
    pub fn try_begin_with_kind<F>(
        &self,
        timeout: Duration,
        just_failed: bool,
        is_graphics: bool,
        mut read_figures: F,
    ) -> Option<CompileGuardToken>
    where
        F: FnMut() -> Option<MemoryFigures>,
    {
        self.ensure_sampler();
        let (lock, cv) = &*self.state;
        let began = Instant::now();
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());

        loop {
            if self.enabled {
                let expected = guard.estimator.expected();
                let running = guard.running.len();
                let verdict = admit(read_figures(), self.floors, running, expected, just_failed);
                let blocked = match verdict {
                    CompileVerdict::Allow => false,
                    // Fast graphics pipelines (0-20 ms from driver cache) bypass
                    // soft physical throttle so they never stall 4-13 s behind
                    // slow compute compiles; compute compiles cap at 2.
                    CompileVerdict::Throttle => !is_graphics && running >= 2,
                    // Every caller compiles when the wait ends, admitted or
                    // not: with none running, waiting only delayed it (run
                    // 151: each compile after the menu waited the full 1 s,
                    // one at a time, while free commit was under the floor).
                    // Below the floor compiles run one at a time.
                    CompileVerdict::Commit => running > 0,
                };
                if blocked {
                    let limit = if timeout >= WAIT_WORKER {
                        timeout.max(WAIT_WORKER_COMMIT)
                    } else {
                        timeout
                    };
                    let left = limit.saturating_sub(began.elapsed());
                    if left.is_zero() {
                        guard.deferred_count += 1;
                        return None;
                    }
                    let wait = left.min(SAMPLE_INTERVAL);
                    let (g, _) = cv
                        .wait_timeout(guard, wait)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = g;
                    continue;
                }
            }

            let id = guard.next_id;
            guard.next_id += 1;
            let start_private = process_private_bytes().unwrap_or(0);
            let new_count = guard.running.len() + 1;
            for r in &mut guard.running {
                r.max_concurrent = r.max_concurrent.max(new_count);
            }
            guard.running.push(RunningCompile {
                id,
                start_private,
                peak_private: start_private,
                max_concurrent: new_count,
            });
            cv.notify_all();
            return Some(CompileGuardToken {
                id,
                state: Arc::clone(&self.state),
            });
        }
    }

    pub fn running_count(&self) -> usize {
        self.state
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .running
            .len()
    }

    /// Abandons a lost worker's compile permit without recording a misleading cost
    /// sample (used by the VEH compiler-crash survival guard, Item 1.4).
    /// Returns `true` if the permit was found and released.
    pub fn abandon(&self, compile_id: u64) -> bool {
        let (lock, cv) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.running.iter().position(|r| r.id == compile_id) {
            guard.running.swap_remove(pos);
            cv.notify_all();
            true
        } else {
            false
        }
    }

    pub fn deferred_count(&self) -> u64 {
        self.state
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .deferred_count
    }

    pub fn expected_bytes(&self) -> u64 {
        self.state
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .estimator
            .expected()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decide_enforces_commit_hard_floor_and_physical_soft_throttle() {
        let floors = MemoryFloors::default();
        let plenty = Some(MemoryFigures {
            physical: 32 << 30,
            free_physical: 10 << 30,
            free_commit: 16 << 30,
        });
        assert_eq!(decide(1 << 30, plenty, floors), CompileVerdict::Allow);

        let low_phys = Some(MemoryFigures {
            physical: 32 << 30,
            free_physical: 1500 * MB,
            free_commit: 16 << 30,
        });
        let v = decide(1 << 30, low_phys, floors);
        assert_eq!(v, CompileVerdict::Throttle);
        assert!(!v.refuses());

        let low_commit = Some(MemoryFigures {
            physical: 32 << 30,
            free_physical: 10 << 30,
            free_commit: 4500 * MB,
        });
        let v = decide(1 << 30, low_commit, floors);
        assert_eq!(v, CompileVerdict::Commit);
        assert!(v.refuses());

        assert_eq!(decide(1 << 30, None, floors), CompileVerdict::Allow);
    }

    #[test]
    fn estimator_transitions_from_first_guess_to_learned_cost() {
        let mut est = CompileCostEstimator::default();
        assert_eq!(est.expected(), FIRST_GUESS_BYTES);
        for _ in 0..TRUSTED_AFTER_SAMPLES {
            est.record(512 * MB);
        }
        assert_eq!(est.expected(), 768 * MB);
    }

    #[test]
    fn guard_defers_under_commit_floor_and_serializes_under_throttle() {
        let guard = CompileMemoryGuard::new(MemoryFloors::default(), true);
        let low_commit = || {
            Some(MemoryFigures {
                physical: 16 << 30,
                free_physical: 8 << 30,
                free_commit: 2 << 30,
            })
        };
        // Under the commit floor compiles run one at a time: the first at
        // once, a second waits.
        let only = guard
            .try_begin_with(Duration::from_millis(10), false, low_commit)
            .expect("one compile runs under the commit floor");
        assert!(
            guard
                .try_begin_with(Duration::from_millis(10), false, low_commit)
                .is_none()
        );
        assert_eq!(guard.deferred_count(), 1);
        drop(only);

        let low_phys = || {
            Some(MemoryFigures {
                physical: 16 << 30,
                free_physical: 512 * MB,
                free_commit: 12 << 30,
            })
        };
        let first = guard
            .try_begin_with(Duration::from_millis(20), false, low_phys)
            .expect("first compile allowed under soft throttle");
        assert_eq!(guard.running_count(), 1);
        let second = guard
            .try_begin_with(Duration::from_millis(20), false, low_phys)
            .expect("second compile allowed under soft throttle so fast graphics don't stall behind compute");
        assert_eq!(guard.running_count(), 2);
        assert!(
            guard
                .try_begin_with(Duration::from_millis(10), false, low_phys)
                .is_none(),
            "third compute compile serialized under soft throttle"
        );
        let gfx = guard
            .try_begin_with_kind(Duration::from_millis(10), false, true, low_phys)
            .expect("graphics compile bypasses soft throttle behind compute");
        assert_eq!(guard.running_count(), 3);
        drop(gfx);
        drop(second);
        drop(first);
        assert_eq!(guard.running_count(), 0);
    }
}

/// More of where memory went, appended to the 10 s compile line (the
/// runtime sets it: the title's allocations, its physical pages).
pub static MEMORY_NOTE: std::sync::OnceLock<fn() -> String> = std::sync::OnceLock::new();

/// The device's instance and physical device, for [`heap_budget_note`]:
/// those of the newest runner, until it goes ([`forget_budget_device`]).
static BUDGET_DEVICE: std::sync::RwLock<Option<(ash::Instance, ash::vk::PhysicalDevice)>> =
    std::sync::RwLock::new(None);

pub(crate) fn note_budget_device(instance: &ash::Instance, pdev: ash::vk::PhysicalDevice) {
    *BUDGET_DEVICE.write().unwrap_or_else(|e| e.into_inner()) = Some((instance.clone(), pdev));
}

/// `instance` is about to be destroyed; waits for a query of it to end.
pub(crate) fn forget_budget_device(instance: &ash::Instance) {
    let mut device = BUDGET_DEVICE.write().unwrap_or_else(|e| e.into_inner());
    if device
        .as_ref()
        .is_some_and(|d| d.0.handle() == instance.handle())
    {
        *device = None;
    }
}

/// "; VRAM used/budget MiB, system heap used/budget MiB" from
/// `VK_EXT_memory_budget` (empty before the device exists).
/// Bytes in use and the budget of memory type `ty`'s heap; with `None` of
/// the largest heap in system memory, the one title memory is imported in.
pub fn heap_figures(ty: Option<u32>) -> Option<(u64, u64)> {
    use ash::vk;
    let device = BUDGET_DEVICE.read().unwrap_or_else(|e| e.into_inner());
    let (instance, pdev) = device.as_ref()?;
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: as in [`heap_budget_note`].
    unsafe { instance.get_physical_device_memory_properties2(*pdev, &mut props) };
    let props = props.memory_properties;
    let heap = match ty {
        Some(ty) => props.memory_types_as_slice().get(ty as usize)?.heap_index as usize,
        None => {
            props
                .memory_heaps_as_slice()
                .iter()
                .enumerate()
                .filter(|(_, h)| !h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .max_by_key(|(_, h)| h.size)?
                .0
        }
    };
    let figures = (budget.heap_usage[heap], budget.heap_budget[heap]);
    (figures.1 != 0).then_some(figures)
}

pub fn heap_budget_note() -> String {
    use ash::vk;
    let device = BUDGET_DEVICE.read().unwrap_or_else(|e| e.into_inner());
    let Some((instance, pdev)) = device.as_ref() else {
        return String::new();
    };
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: a valid physical device of an instance that lives while the
    // lock is held; plain queries.
    unsafe { instance.get_physical_device_memory_properties2(*pdev, &mut props) };
    let heaps = props.memory_properties.memory_heaps_as_slice().to_vec();
    let mut s = String::new();
    for (i, h) in heaps.iter().enumerate() {
        let kind = if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            "VRAM"
        } else {
            "system"
        };
        s.push_str(&format!(
            "; heap {i} {kind} {}/{} MiB",
            budget.heap_usage[i] >> 20,
            budget.heap_budget[i] >> 20
        ));
    }
    s
}
