//! Frame-stall attribution (`stall.rs`).
//!
//! Classifies CPU/GPU stalls exceeding a configurable hitch threshold into
//! actionable buckets (shader compile, write-watch, VRAM eviction, present wait,
//! descriptor sync).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Root-cause category for a frame stall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StallReason {
    ShaderCompile,
    WriteWatchScan,
    VramEviction,
    PresentWait,
    DescriptorSync,
    FenceWait,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StallRecord {
    pub frame_index: u64,
    pub reason: StallReason,
    pub duration_us: u64,
}

/// Frame-stall attribution tracker.
#[derive(Debug)]
pub struct StallAttributor {
    pub threshold_us: u64,
    totals_by_reason: HashMap<StallReason, u64>,
    worst: Option<StallRecord>,
    pub stall_count: u64,
}

impl Default for StallAttributor {
    fn default() -> Self {
        Self::new(8_000) // 8 ms default hitch threshold
    }
}

impl StallAttributor {
    pub fn new(threshold_us: u64) -> Self {
        Self {
            threshold_us,
            totals_by_reason: HashMap::new(),
            worst: None,
            stall_count: 0,
        }
    }

    pub fn observe(&mut self, frame_index: u64, reason: StallReason, duration_us: u64) -> bool {
        if duration_us < self.threshold_us {
            return false;
        }
        self.stall_count += 1;
        *self.totals_by_reason.entry(reason).or_insert(0) += duration_us;
        if self.worst.is_none_or(|w| duration_us > w.duration_us) {
            self.worst = Some(StallRecord {
                frame_index,
                reason,
                duration_us,
            });
        }
        true
    }

    pub fn total_us(&self, reason: StallReason) -> u64 {
        self.totals_by_reason.get(&reason).copied().unwrap_or(0)
    }

    pub fn worst_stall(&self) -> Option<StallRecord> {
        self.worst
    }
}

// ============================================================================
// Lock-free 256-slot cache-line-aligned atomic stall / deadlock watchdog
// ============================================================================

/// Fixed number of per-thread lock-free watchdog slots.
pub const WATCHDOG_SLOTS: usize = 256;

/// Default stall/deadlock warning threshold in seconds (`STRATA_STALL_S=20`).
pub const DEFAULT_STALL_THRESHOLD_SECS: u64 = 20;

/// Coarse monotonic clock tick interval (100 ms) used by the 1 Hz monitor thread.
pub const COARSE_TICK_MS: u64 = 100;

/// What a thread is currently blocked on inside the GPU backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WaitKind {
    Idle = 0,
    FenceWait = 1,
    QueueLock = 2,
    UmaSyncLock = 3,
    ShaderCompile = 4,
    SparseBind = 5,
    PresentWait = 6,
}

impl WaitKind {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::FenceWait,
            2 => Self::QueueLock,
            3 => Self::UmaSyncLock,
            4 => Self::ShaderCompile,
            5 => Self::SparseBind,
            6 => Self::PresentWait,
            _ => Self::Idle,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::FenceWait => "fence_wait",
            Self::QueueLock => "queue_lock",
            Self::UmaSyncLock => "uma_sync_lock",
            Self::ShaderCompile => "shader_compile",
            Self::SparseBind => "sparse_bind",
            Self::PresentWait => "present_wait",
        }
    }
}

/// Cache-line-aligned (`64 B`) per-thread wait slot so concurrent threads never
/// false-share when entering or leaving guarded wait regions.
#[repr(align(64))]
#[derive(Debug)]
pub struct WatchdogSlot {
    /// Non-zero owner thread tag while claimed, `0` when free.
    tid: AtomicU64,
    /// Current [`WaitKind`] (`0` = `Idle`).
    kind: AtomicU8,
    /// Monotonic coarse millisecond timestamp when the current wait began (`0` = idle).
    started_ms: AtomicU64,
    /// Target identifier (fence handle, mutex address, shader hash, or resource VA).
    target: AtomicU64,
    /// Optional lock-holder thread tag if known (`0` if unknown).
    holder_tid: AtomicU64,
}

impl WatchdogSlot {
    const fn new() -> Self {
        Self {
            tid: AtomicU64::new(0),
            kind: AtomicU8::new(WaitKind::Idle as u8),
            started_ms: AtomicU64::new(0),
            target: AtomicU64::new(0),
            holder_tid: AtomicU64::new(0),
        }
    }
}

/// Snapshot of a single stalled thread observed by the lock-free watchdog scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StallSnapshot {
    pub slot_index: usize,
    pub tid: u64,
    pub kind: WaitKind,
    pub target: u64,
    pub elapsed_ms: u64,
    pub holder_tid: u64,
}

/// Monotonic per-thread numeric identifier (never `0`).
fn current_thread_tag() -> u64 {
    static NEXT_TID: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static MY_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
    }
    MY_TID.with(|&id| id)
}

/// Reads `STRATA_STALL_S` (default 20 s; `0` disables automatic alerts).
pub fn stall_threshold_from_env() -> Duration {
    stall_threshold_from(|k| crate::envx::var(k).ok())
}

pub fn stall_threshold_from<F: Fn(&str) -> Option<String>>(get: F) -> Duration {
    match get("STRATA_STALL_S") {
        None => Duration::from_secs(DEFAULT_STALL_THRESHOLD_SECS),
        Some(v) => match v.trim().parse::<u64>() {
            Ok(secs) => Duration::from_secs(secs),
            Err(_) => Duration::from_secs(DEFAULT_STALL_THRESHOLD_SECS),
        },
    }
}

/// Lock-free 256-slot stall & deadlock watchdog.
///
/// Threads publish their current wait reason, target address/handle, and start
/// timestamp into a dedicated `#[repr(align(64))]` atomic slot without ever
/// acquiring a mutex. The 1 Hz monitor thread scans all 256 slots lock-free and
/// dumps every thread blocked past `threshold_ms`.
pub struct StallWatchdog {
    slots: Box<[WatchdogSlot; WATCHDOG_SLOTS]>,
    epoch: Instant,
    coarse_ms: AtomicU64,
    threshold_ms: AtomicU64,
    stop: AtomicBool,
    reports_emitted: AtomicU64,
}

impl std::fmt::Debug for StallWatchdog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StallWatchdog")
            .field("slots", &WATCHDOG_SLOTS)
            .field("coarse_ms", &self.coarse_ms.load(Ordering::Relaxed))
            .field("threshold_ms", &self.threshold_ms.load(Ordering::Relaxed))
            .field(
                "reports_emitted",
                &self.reports_emitted.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl StallWatchdog {
    pub fn new(threshold: Duration) -> Arc<Self> {
        let slots: Vec<WatchdogSlot> = (0..WATCHDOG_SLOTS).map(|_| WatchdogSlot::new()).collect();
        let slots: Box<[WatchdogSlot; WATCHDOG_SLOTS]> = slots
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("WATCHDOG_SLOTS length is fixed"));
        Arc::new(Self {
            slots,
            epoch: Instant::now(),
            coarse_ms: AtomicU64::new(1),
            threshold_ms: AtomicU64::new(threshold.as_millis() as u64),
            stop: AtomicBool::new(false),
            reports_emitted: AtomicU64::new(0),
        })
    }

    /// Global process-wide watchdog configured from `STRATA_STALL_S`.
    pub fn global() -> &'static Arc<Self> {
        static GLOBAL: OnceLock<Arc<StallWatchdog>> = OnceLock::new();
        GLOBAL.get_or_init(|| Self::new(stall_threshold_from_env()))
    }

    /// Returns the current monotonic millisecond clock (always `>= 1`), refreshing
    /// `coarse_ms` so callers do not depend on the monitor thread being active.
    #[inline]
    pub fn now_ms(&self) -> u64 {
        let elapsed = (self.epoch.elapsed().as_millis() as u64).max(1);
        let prev = self.coarse_ms.load(Ordering::Relaxed);
        if elapsed > prev {
            self.coarse_ms.store(elapsed, Ordering::Relaxed);
            elapsed
        } else {
            prev
        }
    }

    /// Advances the coarse clock explicitly (used by the 100 ms ticker and deterministic tests).
    #[inline]
    pub fn advance_coarse_ms(&self, ms: u64) {
        self.coarse_ms.fetch_max(ms.max(1), Ordering::Release);
    }

    pub fn threshold_ms(&self) -> u64 {
        self.threshold_ms.load(Ordering::Acquire)
    }

    pub fn set_threshold(&self, threshold: Duration) {
        self.threshold_ms
            .store(threshold.as_millis() as u64, Ordering::Release);
    }

    pub fn reports_emitted(&self) -> u64 {
        self.reports_emitted.load(Ordering::Acquire)
    }

    /// Claims a free slot for `tid` (or reuses an existing slot already owned by `tid`).
    fn acquire_slot_for(&self, tid: u64) -> Option<usize> {
        let start = (tid as usize) % WATCHDOG_SLOTS;
        // Pass 1: Scan for an existing slot already owned by this thread before
        // claiming a newly freed slot, so displaced nested `enter()` calls never
        // double-register the same thread across two slots.
        for offset in 0..WATCHDOG_SLOTS {
            let idx = (start + offset) % WATCHDOG_SLOTS;
            if self.slots[idx].tid.load(Ordering::Acquire) == tid {
                return Some(idx);
            }
        }
        // Pass 2: Claim the first free slot.
        for offset in 0..WATCHDOG_SLOTS {
            let idx = (start + offset) % WATCHDOG_SLOTS;
            if self.slots[idx].tid.load(Ordering::Acquire) == 0
                && self.slots[idx]
                    .tid
                    .compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                return Some(idx);
            }
        }
        None
    }

    /// Enters a lock-free wait guard for `kind` targeting `target`.
    #[inline]
    pub fn enter(&self, kind: WaitKind, target: u64) -> StallGuard<'_> {
        self.enter_with_holder(kind, target, 0)
    }

    /// Enters a lock-free wait guard with an optional known lock-holder thread tag.
    pub fn enter_with_holder(
        &self,
        kind: WaitKind,
        target: u64,
        holder_tid: u64,
    ) -> StallGuard<'_> {
        let tid = current_thread_tag();
        let Some(slot_index) = self.acquire_slot_for(tid) else {
            return StallGuard {
                watchdog: self,
                slot_index: None,
                prev_kind: WaitKind::Idle,
                prev_started_ms: 0,
                prev_target: 0,
                prev_holder_tid: 0,
            };
        };
        let slot = &self.slots[slot_index];
        let prev_kind = WaitKind::from_u8(slot.kind.load(Ordering::Relaxed));
        let prev_started_ms = slot.started_ms.load(Ordering::Relaxed);
        let prev_target = slot.target.load(Ordering::Relaxed);
        let prev_holder_tid = slot.holder_tid.load(Ordering::Relaxed);

        let now = self.now_ms();
        if prev_kind != WaitKind::Idle {
            // Transition through Idle with Release before mutating fields on nested
            // enter so concurrent `scan_stalled_at` readers never see a torn snapshot.
            slot.kind.store(WaitKind::Idle as u8, Ordering::Release);
        }
        slot.target.store(target, Ordering::Relaxed);
        slot.holder_tid.store(holder_tid, Ordering::Relaxed);
        slot.started_ms.store(now, Ordering::Relaxed);
        slot.kind.store(kind as u8, Ordering::Release);

        StallGuard {
            watchdog: self,
            slot_index: Some(slot_index),
            prev_kind,
            prev_started_ms,
            prev_target,
            prev_holder_tid,
        }
    }

    /// Lock-free scan of all 256 slots at `now_ms`, returning every thread blocked
    /// for at least `threshold_ms`.
    pub fn scan_stalled_at(&self, now_ms: u64, threshold_ms: u64) -> Vec<StallSnapshot> {
        if threshold_ms == 0 {
            return Vec::new();
        }
        let mut stalled = Vec::new();
        for (slot_index, slot) in self.slots.iter().enumerate() {
            let kind = WaitKind::from_u8(slot.kind.load(Ordering::Acquire));
            if kind == WaitKind::Idle {
                continue;
            }
            let started = slot.started_ms.load(Ordering::Acquire);
            if started == 0 {
                continue;
            }
            let elapsed_ms = now_ms.saturating_sub(started);
            if elapsed_ms >= threshold_ms {
                let tid = slot.tid.load(Ordering::Relaxed);
                let target = slot.target.load(Ordering::Relaxed);
                let holder_tid = slot.holder_tid.load(Ordering::Relaxed);
                // Re-check kind to avoid torn snapshots when a thread just exited.
                if WaitKind::from_u8(slot.kind.load(Ordering::Acquire)) == kind {
                    stalled.push(StallSnapshot {
                        slot_index,
                        tid,
                        kind,
                        target,
                        elapsed_ms,
                        holder_tid,
                    });
                }
            }
        }
        stalled.sort_by_key(|a| std::cmp::Reverse(a.elapsed_ms));
        stalled
    }

    /// Scans all 256 slots against the current coarse clock and configured threshold.
    pub fn scan_stalled(&self) -> Vec<StallSnapshot> {
        let now = self.now_ms();
        let threshold = self.threshold_ms();
        self.scan_stalled_at(now, threshold)
    }

    /// Formats a human-readable dump of all stalled threads (oldest first).
    pub fn format_dump(stalled: &[StallSnapshot]) -> String {
        let mut out = format!("[strata-stall] {} thread(s) stalled:\n", stalled.len());
        for s in stalled {
            if s.holder_tid != 0 {
                out.push_str(&format!(
                    "  slot={} tid={} kind={} target={:#x} elapsed={}ms holder_tid={}\n",
                    s.slot_index,
                    s.tid,
                    s.kind.as_str(),
                    s.target,
                    s.elapsed_ms,
                    s.holder_tid
                ));
            } else {
                out.push_str(&format!(
                    "  slot={} tid={} kind={} target={:#x} elapsed={}ms\n",
                    s.slot_index,
                    s.tid,
                    s.kind.as_str(),
                    s.target,
                    s.elapsed_ms
                ));
            }
        }
        out
    }

    /// Signals the background monitor thread (if started) to stop.
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    /// Spawns a 1 Hz background monitor thread (with 100 ms coarse clock updates)
    /// that dumps stalled threads without acquiring any GPU mutex.
    pub fn start_monitor(self: &Arc<Self>) -> StallMonitorHandle {
        self.stop.store(false, Ordering::Release);
        let wd = Arc::clone(self);
        let join = std::thread::Builder::new()
            .name("strata-stall-watchdog".into())
            .spawn(move || {
                let mut sub_ticks = 0u32;
                while !wd.stop.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(COARSE_TICK_MS));
                    let now = wd.now_ms();
                    sub_ticks += 1;
                    // 10 * 100 ms = 1 Hz scan cadence.
                    if sub_ticks >= 10 {
                        sub_ticks = 0;
                        let threshold = wd.threshold_ms();
                        let stalled = wd.scan_stalled_at(now, threshold);
                        if !stalled.is_empty() {
                            wd.reports_emitted.fetch_add(1, Ordering::Relaxed);
                            eprint!("{}", Self::format_dump(&stalled));
                        }
                    }
                }
            })
            .ok();
        StallMonitorHandle {
            watchdog: Arc::clone(self),
            join,
        }
    }
}

/// RAII guard returned by [`StallWatchdog::enter`]; restores the previous slot
/// state on drop (supporting nested wait guards on the same thread).
pub struct StallGuard<'a> {
    watchdog: &'a StallWatchdog,
    slot_index: Option<usize>,
    prev_kind: WaitKind,
    prev_started_ms: u64,
    prev_target: u64,
    prev_holder_tid: u64,
}

impl Drop for StallGuard<'_> {
    fn drop(&mut self) {
        let Some(idx) = self.slot_index else {
            return;
        };
        let slot = &self.watchdog.slots[idx];
        // Clear `kind` to Idle with Release *before* clearing/restoring
        // `target`/`holder_tid`/`started_ms`, so concurrent `scan_stalled_at`
        // readers cannot observe a torn snapshot (e.g. `target=0`) that passes
        // their `kind` re-check.
        slot.kind.store(WaitKind::Idle as u8, Ordering::Release);
        slot.target.store(self.prev_target, Ordering::Relaxed);
        slot.holder_tid
            .store(self.prev_holder_tid, Ordering::Relaxed);
        slot.started_ms
            .store(self.prev_started_ms, Ordering::Relaxed);
        if self.prev_kind == WaitKind::Idle {
            slot.tid.store(0, Ordering::Release);
        } else {
            slot.kind.store(self.prev_kind as u8, Ordering::Release);
        }
    }
}

/// Handle owning the 1 Hz stall-watchdog monitor thread; stops and joins on drop.
pub struct StallMonitorHandle {
    watchdog: Arc<StallWatchdog>,
    join: Option<JoinHandle<()>>,
}

impl Drop for StallMonitorHandle {
    fn drop(&mut self) {
        self.watchdog.request_stop();
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

/// Convenience helper: enters a lock-free wait guard on the global watchdog.
#[inline]
pub fn enter_wait(kind: WaitKind, target: u64) -> StallGuard<'static> {
    StallWatchdog::global().enter(kind, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attributes_stalls_above_threshold_and_tracks_worst() {
        let mut attr = StallAttributor::new(5_000);
        assert!(!attr.observe(1, StallReason::FenceWait, 2_000));
        assert!(attr.observe(2, StallReason::ShaderCompile, 12_000));
        assert!(attr.observe(3, StallReason::VramEviction, 25_000));
        assert_eq!(attr.stall_count, 2);
        assert_eq!(attr.total_us(StallReason::ShaderCompile), 12_000);
        assert_eq!(
            attr.worst_stall().unwrap().reason,
            StallReason::VramEviction
        );
    }

    #[test]
    fn watchdog_slot_is_cache_line_aligned() {
        assert_eq!(std::mem::align_of::<WatchdogSlot>(), 64);
        assert!(std::mem::size_of::<WatchdogSlot>() >= 64);
        assert_eq!(WATCHDOG_SLOTS, 256);
    }

    #[test]
    fn watchdog_detects_stalled_guards_and_clears_on_drop() {
        let wd = StallWatchdog::new(Duration::from_secs(10));
        let start_ms = wd.now_ms();
        let guard = wd.enter_with_holder(WaitKind::QueueLock, 0xDEAD_BEEF, 42);
        // Before threshold: no stall reported.
        assert!(wd.scan_stalled_at(start_ms + 5_000, 10_000).is_empty());

        // Past threshold: stall snapshot reported with reason, target, and holder.
        let stalled = wd.scan_stalled_at(start_ms + 12_500, 10_000);
        assert_eq!(stalled.len(), 1);
        assert_eq!(stalled[0].kind, WaitKind::QueueLock);
        assert_eq!(stalled[0].target, 0xDEAD_BEEF);
        assert_eq!(stalled[0].holder_tid, 42);
        assert!(stalled[0].elapsed_ms >= 10_000);

        let dump = StallWatchdog::format_dump(&stalled);
        assert!(dump.contains("queue_lock"));
        assert!(dump.contains("0xdeadbeef"));
        assert!(dump.contains("holder_tid=42"));

        drop(guard);
        assert!(wd.scan_stalled_at(start_ms + 30_000, 10_000).is_empty());
    }

    #[test]
    fn watchdog_supports_nested_guards_and_covers_all_wait_kinds() {
        let wd = StallWatchdog::new(Duration::from_millis(50));
        let t0 = wd.now_ms();
        let outer = wd.enter(WaitKind::UmaSyncLock, 0x1000);
        {
            let inner = wd.enter(WaitKind::ShaderCompile, 0x2000);
            let stalled = wd.scan_stalled_at(t0 + 100, 50);
            assert_eq!(stalled.len(), 1);
            assert_eq!(stalled[0].kind, WaitKind::ShaderCompile);
            assert_eq!(stalled[0].target, 0x2000);
            drop(inner);
        }
        // Restores outer guard after inner drops.
        let stalled = wd.scan_stalled_at(t0 + 100, 50);
        assert_eq!(stalled.len(), 1);
        assert_eq!(stalled[0].kind, WaitKind::UmaSyncLock);
        assert_eq!(stalled[0].target, 0x1000);
        drop(outer);
        assert!(wd.scan_stalled_at(t0 + 200, 50).is_empty());
    }

    #[test]
    fn displaced_nested_enter_reuses_existing_slot_without_double_reporting() {
        let wd = StallWatchdog::new(Duration::from_millis(10));
        let tid = current_thread_tag();
        let home = (tid as usize) % WATCHDOG_SLOTS;
        let displaced = (home + 1) % WATCHDOG_SLOTS;

        // Occupy this thread's preferred home slot with another thread tag.
        wd.slots[home]
            .tid
            .store(tid.wrapping_add(1).max(1), Ordering::Release);

        let t0 = wd.now_ms();
        let outer = wd.enter(WaitKind::FenceWait, 0xAAAA);
        assert_eq!(outer.slot_index, Some(displaced));

        // Now free the home slot before entering a nested guard on the same thread.
        wd.slots[home].tid.store(0, Ordering::Release);

        let inner = wd.enter(WaitKind::QueueLock, 0xBBBB);
        assert_eq!(
            inner.slot_index,
            Some(displaced),
            "nested enter must reuse displaced slot instead of claiming newly freed home slot"
        );
        let stalled = wd.scan_stalled_at(t0 + 100, 10);
        assert_eq!(stalled.len(), 1);
        assert_eq!(stalled[0].slot_index, displaced);
        assert_eq!(stalled[0].kind, WaitKind::QueueLock);
        assert_eq!(stalled[0].target, 0xBBBB);

        drop(inner);
        drop(outer);
        assert!(wd.scan_stalled_at(t0 + 200, 10).is_empty());
    }

    #[test]
    fn concurrent_drop_never_exposes_torn_zero_target_snapshot() {
        use std::sync::atomic::AtomicBool;
        let wd = Arc::new(StallWatchdog::new(Duration::from_millis(1)));
        let done = Arc::new(AtomicBool::new(false));
        let wd_writer = Arc::clone(&wd);
        let done_writer = Arc::clone(&done);
        let writer = std::thread::spawn(move || {
            for _ in 0..20_000 {
                let guard = wd_writer.enter_with_holder(WaitKind::QueueLock, 0xDEAD_BEEF, 77);
                std::hint::black_box(&guard);
                drop(guard);
            }
            done_writer.store(true, Ordering::Release);
        });
        while !done.load(Ordering::Acquire) {
            for snap in wd.scan_stalled_at(u64::MAX, 1) {
                assert_eq!(snap.kind, WaitKind::QueueLock);
                assert_eq!(snap.target, 0xDEAD_BEEF, "observed torn target=0 snapshot");
                assert_eq!(snap.holder_tid, 77, "observed torn holder_tid snapshot");
            }
        }
        writer.join().unwrap();
    }
}
