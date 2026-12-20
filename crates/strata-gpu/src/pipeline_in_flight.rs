//! Lock-free in-flight Vulkan pipeline compilation tracker.
//!
//! Records which thread is currently inside `vkCreateComputePipelines` or
//! `vkCreateGraphicsPipelines` (along with shader hashes and stage mask) in a
//! fixed-size atomic table so crash handlers (`unhandled`, `VK_ERROR_DEVICE_LOST`)
//! and hang watchdogs (`STRATA_HANG_WATCH_S`) can name the exact compiling
//! pipeline without taking any locks.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Number of concurrent pipeline-compilation slots tracked lock-free.
pub const SLOT_COUNT: usize = 64;

/// Elapsed duration above which a finished pipeline compile emits a slow-compile notice.
pub const SLOW_COMPILE_THRESHOLD: Duration = Duration::from_secs(2);

/// Pipeline category being compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PipelineKind {
    Compute = 1,
    Graphics = 2,
    Mesh = 3,
}

impl PipelineKind {
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Compute,
            3 => Self::Mesh,
            _ => Self::Graphics,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Graphics => "graphics",
            Self::Mesh => "mesh",
        }
    }
}

struct InFlightSlot {
    /// Non-zero OS thread ID (or fallback counter) when occupied; `0` when free.
    active_tid: AtomicU64,
    /// Lower 32 bits: stage mask; upper 8 bits (`>> 32`): [`PipelineKind`].
    kind_and_stages: AtomicU64,
    hash_a: AtomicU64,
    hash_b: AtomicU64,
    /// Milliseconds since process-start epoch when compilation began.
    started_ms: AtomicU64,
}

impl InFlightSlot {
    const fn new() -> Self {
        Self {
            active_tid: AtomicU64::new(0),
            kind_and_stages: AtomicU64::new(0),
            hash_a: AtomicU64::new(0),
            hash_b: AtomicU64::new(0),
            started_ms: AtomicU64::new(0),
        }
    }
}

static SLOTS: [InFlightSlot; SLOT_COUNT] = [const { InFlightSlot::new() }; SLOT_COUNT];

fn monotonic_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn current_tid() -> u64 {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
        }
        let tid = unsafe { GetCurrentThreadId() } as u64;
        if tid != 0 {
            return tid;
        }
    }
    static FALLBACK: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static LOCAL_TID: u64 = FALLBACK.fetch_add(1, Ordering::Relaxed);
    }
    LOCAL_TID.with(|&id| id.max(1))
}

/// Snapshot of a single in-flight pipeline compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InFlightPipelineEntry {
    pub tid: u64,
    pub kind: PipelineKind,
    pub stage_mask: u32,
    pub hash_a: u64,
    pub hash_b: u64,
    pub elapsed_ms: u64,
}

/// RAII guard that registers an in-flight pipeline compilation and clears its
/// slot on drop.
pub struct PipelineInFlightGuard {
    slot: Option<usize>,
    started: Instant,
    kind: PipelineKind,
    hash_a: u64,
    hash_b: u64,
    _driver_job: DriverJob,
}

impl PipelineInFlightGuard {
    /// Claims a free slot in the lock-free table for the duration of a Vulkan
    /// pipeline creation call. Best-effort: if all 64 slots are busy, returns a
    /// no-op guard without blocking.
    pub fn enter(kind: PipelineKind, stage_mask: u32, hash_a: u64, hash_b: u64) -> Self {
        let driver_job = DriverJob::acquire();
        let tid = current_tid();
        let now_ms = monotonic_ms();
        let packed = (u64::from(kind as u8) << 32) | u64::from(stage_mask);
        let mut claimed = None;
        for (idx, slot) in SLOTS.iter().enumerate() {
            if slot
                .active_tid
                .compare_exchange(0, tid, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                slot.kind_and_stages.store(packed, Ordering::Relaxed);
                slot.hash_a.store(hash_a, Ordering::Relaxed);
                slot.hash_b.store(hash_b, Ordering::Relaxed);
                slot.started_ms.store(now_ms, Ordering::Release);
                claimed = Some(idx);
                break;
            }
        }
        Self {
            slot: claimed,
            started: Instant::now(),
            kind,
            hash_a,
            hash_b,
            _driver_job: driver_job,
        }
    }
}

/// Driver pipeline compiles allowed in flight across every pool (0: no
/// limit). AMD's Windows driver compiler can crash with more than eight
/// jobs at once (vodka `pipeline/make.rs`, larp #208); Strata's precompile
/// workers (8), draw-time graphics builds (4) and compute builds (4) each
/// capped only themselves, up to 16 together.
static DRIVER_JOB_CAP: AtomicUsize = AtomicUsize::new(0);
static DRIVER_JOBS: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
static DRIVER_JOB_FREED: std::sync::Condvar = std::sync::Condvar::new();

/// Sets the process-wide driver compile job cap (`STRATA_DRIVER_JOBS`
/// overrides `default`; 0 lifts it).
pub fn set_driver_job_cap(default: usize) {
    let cap = crate::envx::var("STRATA_DRIVER_JOBS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default);
    DRIVER_JOB_CAP.store(cap, Ordering::Relaxed);
}

struct DriverJob(bool);

impl DriverJob {
    fn acquire() -> Self {
        let cap = DRIVER_JOB_CAP.load(Ordering::Relaxed);
        if cap == 0 {
            return Self(false);
        }
        let mut jobs = DRIVER_JOBS.lock().unwrap_or_else(|e| e.into_inner());
        while *jobs >= cap {
            jobs = DRIVER_JOB_FREED
                .wait(jobs)
                .unwrap_or_else(|e| e.into_inner());
        }
        *jobs += 1;
        Self(true)
    }
}

impl Drop for DriverJob {
    fn drop(&mut self) {
        if self.0 {
            let mut jobs = DRIVER_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            *jobs = jobs.saturating_sub(1);
            DRIVER_JOB_FREED.notify_one();
        }
    }
}

impl Drop for PipelineInFlightGuard {
    fn drop(&mut self) {
        if let Some(idx) = self.slot {
            SLOTS[idx].active_tid.store(0, Ordering::Release);
        }
        let elapsed = self.started.elapsed();
        if elapsed >= SLOW_COMPILE_THRESHOLD {
            eprintln!(
                "[strata] slow {} pipeline compile: {:.2}s (hash_a={:#018x}, hash_b={:#018x})",
                self.kind.as_str(),
                elapsed.as_secs_f64(),
                self.hash_a,
                self.hash_b,
            );
        }
    }
}

/// Returns a lock-free snapshot of all pipelines currently being compiled.
///
/// Safe to invoke from crash handlers and hang watchdogs.
pub fn snapshot_in_flight() -> Vec<InFlightPipelineEntry> {
    let now_ms = monotonic_ms();
    let mut out = Vec::new();
    for slot in &SLOTS {
        let tid = slot.active_tid.load(Ordering::Acquire);
        if tid == 0 {
            continue;
        }
        let started_ms = slot.started_ms.load(Ordering::Acquire);
        let packed = slot.kind_and_stages.load(Ordering::Relaxed);
        let hash_a = slot.hash_a.load(Ordering::Relaxed);
        let hash_b = slot.hash_b.load(Ordering::Relaxed);
        // Re-check `active_tid` so we don't report a slot that was freed mid-read.
        if slot.active_tid.load(Ordering::Acquire) != tid {
            continue;
        }
        out.push(InFlightPipelineEntry {
            tid,
            kind: PipelineKind::from_u8(((packed >> 32) & 0xFF) as u8),
            stage_mask: (packed & 0xFFFF_FFFF) as u32,
            hash_a,
            hash_b,
            elapsed_ms: now_ms.saturating_sub(started_ms),
        });
    }
    out
}

/// Formats a compact human-readable summary of all currently compiling pipelines,
/// or `None` if no pipeline compilation is in flight.
pub fn format_in_flight_summary() -> Option<String> {
    format_in_flight_summary_for_tid(None)
}

/// Formats a compact human-readable summary of all currently compiling pipelines,
/// highlighting the thread matching `faulting_tid` when present.
pub fn format_in_flight_summary_for_tid(faulting_tid: Option<u64>) -> Option<String> {
    let entries = snapshot_in_flight();
    if entries.is_empty() {
        return None;
    }
    let mut s = format!("in-flight Vulkan pipelines ({}):", entries.len());
    for e in entries {
        let marker = if faulting_tid == Some(e.tid) {
            " [FAULTING THREAD]"
        } else {
            ""
        };
        s.push_str(&format!(
            "\n  tid={}{} kind={} stages={:#x} hash_a={:#018x} hash_b={:#018x} elapsed={}ms",
            e.tid,
            marker,
            e.kind.as_str(),
            e.stage_mask,
            e.hash_a,
            e.hash_b,
            e.elapsed_ms,
        ));
    }
    Some(s)
}

/// Kind of host Vulkan call recorded in the lock-free [`HostCallGuard`] table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HostCallKind {
    CreateGraphicsPipeline = 1,
    CreateComputePipeline = 2,
    QueueSubmit = 3,
    QueuePresent = 4,
    DeviceWaitIdle = 5,
    AllocateMemory = 6,
    BuildAccelStruct = 7,
    Other = 8,
}

impl HostCallKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CreateGraphicsPipeline => "vkCreateGraphicsPipelines",
            Self::CreateComputePipeline => "vkCreateComputePipelines",
            Self::QueueSubmit => "vkQueueSubmit",
            Self::QueuePresent => "vkQueuePresentKHR",
            Self::DeviceWaitIdle => "vkDeviceWaitIdle",
            Self::AllocateMemory => "vkAllocateMemory",
            Self::BuildAccelStruct => "vkCmdBuildAccelerationStructuresKHR",
            Self::Other => "vulkan_call",
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::CreateGraphicsPipeline,
            2 => Self::CreateComputePipeline,
            3 => Self::QueueSubmit,
            4 => Self::QueuePresent,
            5 => Self::DeviceWaitIdle,
            6 => Self::AllocateMemory,
            7 => Self::BuildAccelStruct,
            _ => Self::Other,
        }
    }
}

const HOST_CALL_SLOTS: usize = 64;

struct HostCallSlot {
    active_tid: AtomicU64,
    kind: AtomicU64,
    tag: AtomicU64,
    started_ms: AtomicU64,
}

impl HostCallSlot {
    const fn empty() -> Self {
        Self {
            active_tid: AtomicU64::new(0),
            kind: AtomicU64::new(0),
            tag: AtomicU64::new(0),
            started_ms: AtomicU64::new(0),
        }
    }
}

static HOST_CALL_TABLE: [HostCallSlot; HOST_CALL_SLOTS] =
    [const { HostCallSlot::empty() }; HOST_CALL_SLOTS];

/// Snapshot of an active host Vulkan call across threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveHostCall {
    pub tid: u64,
    pub kind: HostCallKind,
    pub tag: u64,
    pub elapsed_ms: u64,
}

/// RAII guard recording an active host Vulkan call in the lock-free 64-slot table.
pub struct HostCallGuard {
    slot: Option<usize>,
}

impl HostCallGuard {
    pub fn enter(kind: HostCallKind, tag: u64) -> Self {
        let tid = current_tid();
        let now_ms = monotonic_ms();
        let mut chosen = None;
        for (idx, slot) in HOST_CALL_TABLE.iter().enumerate() {
            if slot
                .active_tid
                .compare_exchange(0, tid, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                slot.kind.store(kind as u64, Ordering::Relaxed);
                slot.tag.store(tag, Ordering::Relaxed);
                slot.started_ms.store(now_ms, Ordering::Release);
                chosen = Some(idx);
                break;
            }
        }
        Self { slot: chosen }
    }
}

impl Drop for HostCallGuard {
    fn drop(&mut self) {
        if let Some(idx) = self.slot {
            HOST_CALL_TABLE[idx].active_tid.store(0, Ordering::Release);
        }
    }
}

/// Lock-free snapshot of all active host Vulkan calls (safe in crash handlers).
pub fn snapshot_host_calls() -> Vec<ActiveHostCall> {
    let now_ms = monotonic_ms();
    let mut out = Vec::new();
    for slot in &HOST_CALL_TABLE {
        let tid = slot.active_tid.load(Ordering::Acquire);
        if tid == 0 {
            continue;
        }
        let started_ms = slot.started_ms.load(Ordering::Acquire);
        let kind = HostCallKind::from_u8(slot.kind.load(Ordering::Relaxed) as u8);
        let tag = slot.tag.load(Ordering::Relaxed);
        if slot.active_tid.load(Ordering::Acquire) != tid {
            continue;
        }
        out.push(ActiveHostCall {
            tid,
            kind,
            tag,
            elapsed_ms: now_ms.saturating_sub(started_ms),
        });
    }
    out
}

/// Formats active host Vulkan calls for crash/hang reports, highlighting `faulting_tid`.
pub fn format_active_host_calls(faulting_tid: Option<u64>) -> Option<String> {
    let entries = snapshot_host_calls();
    if entries.is_empty() {
        return None;
    }
    let mut s = format!("active host Vulkan calls ({}):", entries.len());
    for e in entries {
        let marker = if faulting_tid == Some(e.tid) {
            " [FAULTING THREAD]"
        } else {
            ""
        };
        s.push_str(&format!(
            "\n  tid={}{} call={} tag={:#018x} elapsed={}ms",
            e.tid,
            marker,
            e.kind.as_str(),
            e.tag,
            e.elapsed_ms,
        ));
    }
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_registers_and_clears_slot() {
        let g = PipelineInFlightGuard::enter(PipelineKind::Compute, 0x1, 0xDEAD_BEEF, 0xCAFE_BABE);
        assert!(g.slot.is_some());
        let snap = snapshot_in_flight();
        assert!(snap.iter().any(|e| {
            e.kind == PipelineKind::Compute
                && e.stage_mask == 0x1
                && e.hash_a == 0xDEAD_BEEF
                && e.hash_b == 0xCAFE_BABE
        }));
        let summary = format_in_flight_summary().expect("summary present while guard held");
        assert!(summary.contains("kind=compute"));
        assert!(summary.contains("0x00000000deadbeef"));
        let tid = current_tid();
        let highlighted = format_in_flight_summary_for_tid(Some(tid)).unwrap();
        assert!(highlighted.contains("[FAULTING THREAD]"));
        let hc = HostCallGuard::enter(HostCallKind::QueueSubmit, 0x1234);
        let calls = format_active_host_calls(Some(tid)).unwrap();
        assert!(calls.contains("vkQueueSubmit"));
        assert!(calls.contains("[FAULTING THREAD]"));
        drop(hc);
        drop(g);
        let after = snapshot_in_flight();
        assert!(
            !after
                .iter()
                .any(|e| e.hash_a == 0xDEAD_BEEF && e.hash_b == 0xCAFE_BABE)
        );
    }

    #[test]
    fn slot_reuse_works_after_drop() {
        let mut guards = Vec::new();
        for i in 0..4u64 {
            guards.push(PipelineInFlightGuard::enter(
                PipelineKind::Graphics,
                0x3,
                0x1000 + i,
                0x2000 + i,
            ));
        }
        assert!(guards.iter().all(|g| g.slot.is_some()));
        drop(guards);
        let g = PipelineInFlightGuard::enter(PipelineKind::Mesh, 0x7, 0xAAAA, 0xBBBB);
        assert!(g.slot.is_some());
        drop(g);
    }
}
