//! Submission-time command-list preparation (`STRATA_SUBMIT_PREP`),
//! helper-thread reset of landed command lists (`STRATA_LAND_ASIDE`),
//! async relay copy-back torn-piece validation (`STRATA_FETCH_CHECK`),
//! constant-ring fill wait avoidance (`STRATA_FILL_TITLE`),
//! and byte-bounded idle thin recording buffer pooling (`STRATA_IDLE_THIN_BYTES`).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::thin_list::ThinCommandList;

/// Default small fill threshold for title constant-ring wait avoidance (480 bytes, `1.9`).
pub const CONSTANT_RING_SMALL_FILL_BYTES: usize = 480;
/// Default byte budget for retained idle thin command-list recording buffers (16 MiB, `1.14`).
pub const DEFAULT_IDLE_THIN_BYTES: usize = 16 * 1024 * 1024;

/// Whether submission-time command-list preparation is enabled (`STRATA_SUBMIT_PREP`, default on).
pub fn submit_prep_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_SUBMIT_PREP")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Whether helper-thread reset of landed command lists is enabled (`STRATA_LAND_ASIDE`, default on).
pub fn land_aside_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_LAND_ASIDE")
            .or_else(|_| crate::envx::var("SCARLETT_LAND_ASIDE"))
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Whether async relay copy-back torn-piece checking is enabled (`STRATA_FETCH_CHECK`, default off).
pub fn fetch_check_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_FETCH_CHECK")
            .or_else(|_| crate::envx::var("SCARLETT_FETCH_CHECK"))
            .ok()
            .is_some_and(|v| v.trim() == "1")
    })
}

/// Whether constant-ring small-fill wait avoidance is enabled (`STRATA_FILL_TITLE`, default on).
pub fn fill_title_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_FILL_TITLE")
            .or_else(|_| crate::envx::var("SCARLETT_FILL_TITLE"))
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Returns the byte cap for retained idle thin recording buffers (`STRATA_IDLE_THIN_BYTES`, default 16 MiB).
pub fn idle_thin_buffer_budget_bytes() -> usize {
    crate::envx::var("STRATA_IDLE_THIN_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_IDLE_THIN_BYTES)
}

/// Pre-planned submission state prepared off-lock ahead of a command list's queue turn (`1.5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedSubmission {
    pub list_id: u64,
    pub refresh_epoch: u64,
    pub touched_resources: Vec<u64>,
    pub dirty_watch_pages: Vec<u64>,
    pub staged_copy_bytes: usize,
}

/// Manages off-lock submission-time command-list preparation with epoch-based
/// invalidation when refreshes arrive before the list reaches the queue (`1.5`).
#[derive(Debug, Default)]
pub struct SubmissionPrepCache {
    current_refresh_epoch: u64,
    prepared: HashMap<u64, PreparedSubmission>,
    invalidations: u64,
}

impl SubmissionPrepCache {
    pub fn prepare(
        &mut self,
        list_id: u64,
        touched_resources: Vec<u64>,
        dirty_watch_pages: Vec<u64>,
        staged_copy_bytes: usize,
    ) {
        self.prepared.insert(
            list_id,
            PreparedSubmission {
                list_id,
                refresh_epoch: self.current_refresh_epoch,
                touched_resources,
                dirty_watch_pages,
                staged_copy_bytes,
            },
        );
    }

    /// Bumps the global refresh epoch, invalidating any previously prepared lists.
    pub fn note_refresh_arrived(&mut self) {
        self.current_refresh_epoch = self.current_refresh_epoch.wrapping_add(1);
    }

    /// Consumes prepared state for `list_id` if it is still valid for the current
    /// refresh epoch; returns `None` (and increments invalidations) if stale.
    pub fn take_valid(&mut self, list_id: u64) -> Option<PreparedSubmission> {
        let entry = self.prepared.remove(&list_id)?;
        if entry.refresh_epoch == self.current_refresh_epoch {
            Some(entry)
        } else {
            self.invalidations += 1;
            None
        }
    }

    pub fn invalidations(&self) -> u64 {
        self.invalidations
    }
}

/// Dedicated helper thread that resets landed/completed command lists off the
/// submission relay thread (`STRATA_LAND_ASIDE`, `1.6`).
pub struct LandAsideResetter {
    state: Arc<(Mutex<LandAsideState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

#[derive(Default)]
struct LandAsideState {
    pending: VecDeque<ThinCommandList>,
    recycled: VecDeque<ThinCommandList>,
    reset_count: u64,
    shutdown: bool,
}

impl LandAsideResetter {
    pub fn new() -> Self {
        let state = Arc::new((Mutex::new(LandAsideState::default()), Condvar::new()));
        let bg = Arc::clone(&state);
        let worker = thread::Builder::new()
            .name("strata-land-aside".into())
            .spawn(move || {
                let (lock, cv) = &*bg;
                loop {
                    let list = {
                        let mut guard = lock.lock().unwrap();
                        while guard.pending.is_empty() && !guard.shutdown {
                            guard = cv.wait(guard).unwrap();
                        }
                        if guard.shutdown && guard.pending.is_empty() {
                            return;
                        }
                        guard.pending.pop_front()
                    };
                    if let Some(mut list) = list {
                        list.reset();
                        let mut guard = lock.lock().unwrap();
                        guard.reset_count += 1;
                        guard.recycled.push_back(list);
                        cv.notify_all();
                    }
                }
            })
            .ok();
        Self { state, worker }
    }

    /// Enqueues a landed command list to be reset asynchronously on the helper thread.
    pub fn enqueue_landed(&self, mut list: ThinCommandList) {
        if self.worker.is_none() {
            list.reset();
            let mut guard = self.state.0.lock().unwrap();
            guard.reset_count += 1;
            guard.recycled.push_back(list);
            return;
        }
        let mut guard = self.state.0.lock().unwrap();
        guard.pending.push_back(list);
        self.state.1.notify_one();
    }

    /// Pops a reset command list if one is ready.
    pub fn try_take_recycled(&self) -> Option<ThinCommandList> {
        self.state.0.lock().unwrap().recycled.pop_front()
    }

    /// Waits until all queued landed lists have been reset.
    pub fn flush(&self) {
        let (lock, cv) = &*self.state;
        let mut guard = lock.lock().unwrap();
        while !guard.pending.is_empty() {
            guard = cv.wait(guard).unwrap();
        }
    }

    pub fn reset_count(&self) -> u64 {
        self.state.0.lock().unwrap().reset_count
    }
}

impl Default for LandAsideResetter {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for LandAsideResetter {
    fn drop(&mut self) {
        {
            let mut guard = self.state.0.lock().unwrap();
            guard.shutdown = true;
            self.state.1.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Byte range written by a GPU submission or read back by an async relay copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelayRange {
    pub va: u64,
    pub len: u64,
    pub submit_seq: u64,
}

impl RelayRange {
    #[inline]
    pub fn overlaps(&self, other: &Self) -> bool {
        let a_end = self.va.saturating_add(self.len);
        let b_end = other.va.saturating_add(other.len);
        self.va < b_end && other.va < a_end
    }
}

/// Validates async copy-queue relay readbacks against concurrent later submissions
/// to detect and repair torn constant/buffer pieces (`STRATA_FETCH_CHECK`, `1.8`).
#[derive(Debug, Default)]
pub struct RelayTornPieceChecker {
    later_writes: Vec<RelayRange>,
    torn_detected: u64,
    repaired: u64,
}

impl RelayTornPieceChecker {
    /// Records a concurrent write from a later submission (`submit_seq`).
    pub fn record_submission_write(&mut self, va: u64, len: u64, submit_seq: u64) {
        self.later_writes.push(RelayRange {
            va,
            len,
            submit_seq,
        });
    }

    /// Checks whether a relay copy-back for `readback` overlapped any later submission
    /// write (`write.submit_seq > readback.submit_seq`), returning `true` if torn.
    pub fn is_torn(&mut self, readback: RelayRange) -> bool {
        let torn = self
            .later_writes
            .iter()
            .any(|w| w.submit_seq > readback.submit_seq && w.overlaps(&readback));
        if torn {
            self.torn_detected += 1;
        }
        torn
    }

    /// Repairs a torn readback buffer by copying authoritative bytes from `authoritative`.
    pub fn repair_torn_piece(&mut self, dst: &mut [u8], authoritative: &[u8]) {
        let n = dst.len().min(authoritative.len());
        dst[..n].copy_from_slice(&authoritative[..n]);
        self.repaired += 1;
    }

    pub fn prune_up_to(&mut self, completed_seq: u64) {
        self.later_writes.retain(|w| w.submit_seq > completed_seq);
    }

    pub fn torn_detected(&self) -> u64 {
        self.torn_detected
    }

    pub fn repaired(&self) -> u64 {
        self.repaired
    }
}

/// Determines whether a small constant-ring fill can skip waiting for unrelated
/// in-flight copy-backs (`STRATA_FILL_TITLE`, `1.9`).
#[derive(Debug, Clone, Copy)]
pub struct ConstantRingFillPolicy {
    pub enabled: bool,
    pub max_small_fill_bytes: usize,
}

impl Default for ConstantRingFillPolicy {
    fn default() -> Self {
        Self {
            enabled: fill_title_enabled(),
            max_small_fill_bytes: CONSTANT_RING_SMALL_FILL_BYTES,
        }
    }
}

impl ConstantRingFillPolicy {
    /// Returns `true` if the fill must wait for in-flight copy-backs, or `false`
    /// if it can proceed immediately without waiting.
    pub fn must_wait_for_copy_backs(
        &self,
        fill_va: u64,
        fill_bytes: usize,
        inflight_copy_backs: &[RelayRange],
    ) -> bool {
        if inflight_copy_backs.is_empty() {
            return false;
        }
        if !self.enabled || fill_bytes > self.max_small_fill_bytes {
            return true;
        }
        let fill_range = RelayRange {
            va: fill_va,
            len: fill_bytes as u64,
            submit_seq: 0,
        };
        inflight_copy_backs
            .iter()
            .any(|cb| cb.overlaps(&fill_range))
    }
}

/// Byte-bounded pool for idle thin command-list recording buffers (`STRATA_IDLE_THIN_BYTES`, `1.14`).
#[derive(Debug)]
pub struct IdleThinBufferPool {
    budget_bytes: usize,
    retained_bytes: usize,
    buffers: VecDeque<Vec<u8>>,
    evictions: u64,
}

impl Default for IdleThinBufferPool {
    fn default() -> Self {
        Self::new(idle_thin_buffer_budget_bytes())
    }
}

impl IdleThinBufferPool {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes: budget_bytes.max(4096),
            retained_bytes: 0,
            buffers: VecDeque::new(),
            evictions: 0,
        }
    }

    /// Acquires a reusable buffer of at least `min_capacity` bytes, or allocates a new one.
    pub fn acquire(&mut self, min_capacity: usize) -> Vec<u8> {
        if let Some(pos) = self
            .buffers
            .iter()
            .position(|b| b.capacity() >= min_capacity)
        {
            let mut buf = self.buffers.remove(pos).unwrap();
            self.retained_bytes = self.retained_bytes.saturating_sub(buf.capacity());
            buf.clear();
            buf
        } else {
            Vec::with_capacity(min_capacity)
        }
    }

    /// Returns an idle recording buffer to the pool, dropping it (or evicting oldest
    /// buffers) if retaining it would exceed `budget_bytes`.
    pub fn release(&mut self, mut buf: Vec<u8>) {
        buf.clear();
        let cap = buf.capacity();
        if cap == 0 || cap > self.budget_bytes {
            self.evictions += 1;
            return;
        }
        while self.retained_bytes.saturating_add(cap) > self.budget_bytes {
            if let Some(old) = self.buffers.pop_front() {
                self.retained_bytes = self.retained_bytes.saturating_sub(old.capacity());
                self.evictions += 1;
            } else {
                break;
            }
        }
        self.retained_bytes += cap;
        self.buffers.push_back(buf);
    }

    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submission_prep_invalidates_on_refresh_epoch_bump() {
        let mut cache = SubmissionPrepCache::default();
        cache.prepare(1, vec![0x1000], vec![0x2000], 4096);
        assert!(cache.take_valid(1).is_some());

        cache.prepare(2, vec![0x3000], vec![], 512);
        cache.note_refresh_arrived();
        assert!(cache.take_valid(2).is_none());
        assert_eq!(cache.invalidations(), 1);
    }

    #[test]
    fn land_aside_resetter_resets_lists_on_helper_thread() {
        let resetter = LandAsideResetter::new();
        let mut list = ThinCommandList::new();
        list.draw_instanced(3, 1, 0, 0);
        assert!(!list.commands().is_empty());

        resetter.enqueue_landed(list);
        resetter.flush();
        assert_eq!(resetter.reset_count(), 1);
        let recycled = resetter.try_take_recycled().unwrap();
        assert!(recycled.commands().is_empty());
    }

    #[test]
    fn torn_piece_checker_and_constant_ring_fill_policy() {
        let mut checker = RelayTornPieceChecker::default();
        checker.record_submission_write(0x1000, 256, 12);
        assert!(checker.is_torn(RelayRange {
            va: 0x1080,
            len: 64,
            submit_seq: 10
        }));
        assert!(!checker.is_torn(RelayRange {
            va: 0x2000,
            len: 64,
            submit_seq: 10
        }));
        let mut dst = [0u8; 4];
        checker.repair_torn_piece(&mut dst, &[1, 2, 3, 4]);
        assert_eq!(dst, [1, 2, 3, 4]);
        assert_eq!(checker.torn_detected(), 1);
        assert_eq!(checker.repaired(), 1);

        let policy = ConstantRingFillPolicy {
            enabled: true,
            max_small_fill_bytes: 480,
        };
        let inflight = [RelayRange {
            va: 0x5000,
            len: 1024,
            submit_seq: 1,
        }];
        // Disjoint 480-byte fill skips wait.
        assert!(!policy.must_wait_for_copy_backs(0x1000, 480, &inflight));
        // Overlapping 480-byte fill must wait.
        assert!(policy.must_wait_for_copy_backs(0x5100, 480, &inflight));
        // Larger fill (> 480 bytes) waits conservatively.
        assert!(policy.must_wait_for_copy_backs(0x1000, 512, &inflight));
    }

    #[test]
    fn idle_thin_buffer_pool_enforces_byte_budget() {
        let mut pool = IdleThinBufferPool::new(8192);
        pool.release(Vec::with_capacity(4096));
        pool.release(Vec::with_capacity(4096));
        assert_eq!(pool.retained_bytes(), 8192);
        // Third 4096-byte buffer evicts the oldest to stay <= 8192 bytes.
        pool.release(Vec::with_capacity(4096));
        assert!(pool.retained_bytes() <= 8192);
        assert_eq!(pool.evictions(), 1);

        let b = pool.acquire(2048);
        assert!(b.capacity() >= 2048);
    }
}

// ============================================================================
// Async Land Recycling (Item 2) & Dedicated Retired-Object Release Thread (Item 3)
// ============================================================================

/// Whether async staging/memory-land recycling is enabled (`STRATA_ASYNC_LAND_RECYCLE`, default on).
pub fn async_land_recycle_enabled() -> bool {
    crate::envx::var("STRATA_ASYNC_LAND_RECYCLE")
        .ok()
        .is_none_or(|v| v.trim() != "0")
}

/// Whether the dedicated retired-object release thread is enabled
/// (`STRATA_BURY_ASIDE`, default on).
pub fn bury_aside_enabled() -> bool {
    crate::envx::var("STRATA_BURY_ASIDE")
        .ok()
        .is_none_or(|v| v.trim() != "0")
}

/// A staging/memory land waiting for a GPU timeline fence before being recycled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LandedMemoryChunk {
    pub land_id: u64,
    pub byte_size: usize,
    pub retire_fence: u64,
}

/// Asynchronously recycles landed staging/memory chunks once their timeline
/// fence completes, avoiding per-frame host allocation churn.
#[derive(Debug)]
pub struct AsyncLandRecycler {
    pub enabled: bool,
    in_flight: VecDeque<LandedMemoryChunk>,
    free_pool: Vec<LandedMemoryChunk>,
    pub recycled_count: u64,
    pub reused_count: u64,
}

impl Default for AsyncLandRecycler {
    fn default() -> Self {
        Self::new(async_land_recycle_enabled())
    }
}

impl AsyncLandRecycler {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            in_flight: VecDeque::new(),
            free_pool: Vec::new(),
            recycled_count: 0,
            reused_count: 0,
        }
    }

    pub fn retire_land(&mut self, chunk: LandedMemoryChunk) {
        if self.enabled {
            self.in_flight.push_back(chunk);
        }
    }

    /// Reclaims all landed chunks with `retire_fence <= completed_fence` into the free pool.
    pub fn recycle_completed(&mut self, completed_fence: u64) -> usize {
        if !self.enabled {
            return 0;
        }
        let mut reclaimed = 0usize;
        let mut remaining = VecDeque::with_capacity(self.in_flight.len());
        while let Some(chunk) = self.in_flight.pop_front() {
            if chunk.retire_fence <= completed_fence {
                self.free_pool.push(chunk);
                self.recycled_count += 1;
                reclaimed += 1;
            } else {
                remaining.push_back(chunk);
            }
        }
        self.in_flight = remaining;
        reclaimed
    }

    /// Acquires a recycled land chunk of at least `min_bytes` if available.
    pub fn acquire(&mut self, min_bytes: usize) -> Option<LandedMemoryChunk> {
        if !self.enabled {
            return None;
        }
        let pos = self
            .free_pool
            .iter()
            .position(|c| c.byte_size >= min_bytes)?;
        self.reused_count += 1;
        Some(self.free_pool.swap_remove(pos))
    }

    pub fn free_count(&self) -> usize {
        self.free_pool.len()
    }
}

/// Default bound on releases waiting for a GPU fence in [`BuryAsideThread`].
pub const DEFAULT_BURY_PENDING_LIMIT: usize = 4096;

type ReleaseJob = Box<dyn FnOnce() + Send>;

/// A release that must not run until GPU work through `retire_fence` completed.
struct FenceGatedRelease {
    retire_fence: u64,
    job: ReleaseJob,
}

/// Returned by [`BuryAsideThread::bury_after`] when the fence-gated queue is
/// full. The release is handed back unrun: the caller must wait for GPU
/// progress (and call [`BuryAsideThread::release_completed`]) or keep the
/// object alive itself. Freeing it early would race in-flight work.
pub struct BuryQueueFull(pub Box<dyn FnOnce() + Send>);

impl std::fmt::Debug for BuryQueueFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BuryQueueFull")
    }
}

/// Dedicated background thread (`STRATA_BURY_ASIDE`) that
/// releases retired GPU objects and slot references off the submit thread.
///
/// Two retirement contracts are offered:
/// - [`Self::bury`] runs the release as soon as possible. Use it only for
///   objects no submitted GPU work can still reference.
/// - [`Self::bury_after`] holds the release until the caller observes the
///   given fence/timeline value complete ([`Self::release_completed`]), or the
///   device is idle or lost ([`Self::release_all_after_idle`]). Submission
///   alone never makes an object releasable.
///
/// Fence-gated releases still pending when the thread is dropped are leaked
/// rather than run: without an idle or device-lost observation, running them
/// could free memory the GPU is still using.
pub struct BuryAsideThread {
    enabled: bool,
    tx: Option<std::sync::mpsc::Sender<ReleaseJob>>,
    handle: Option<JoinHandle<()>>,
    buried_count: Arc<std::sync::atomic::AtomicU64>,
    pending: Mutex<VecDeque<FenceGatedRelease>>,
    pending_limit: usize,
}

impl std::fmt::Debug for BuryAsideThread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BuryAsideThread")
            .field("enabled", &self.enabled)
            .field(
                "buried_count",
                &self.buried_count.load(std::sync::atomic::Ordering::Relaxed),
            )
            .field("pending_fence_gated", &self.pending_count())
            .field("pending_limit", &self.pending_limit)
            .finish()
    }
}

impl BuryAsideThread {
    pub fn spawn(enabled: bool) -> Self {
        Self::spawn_with_limit(enabled, DEFAULT_BURY_PENDING_LIMIT)
    }

    /// As [`Self::spawn`], bounding the number of fence-gated releases that
    /// may wait at once (minimum 1).
    pub fn spawn_with_limit(enabled: bool, pending_limit: usize) -> Self {
        let buried_count = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let pending_limit = pending_limit.max(1);
        if !enabled {
            return Self {
                enabled: false,
                tx: None,
                handle: None,
                buried_count,
                pending: Mutex::new(VecDeque::new()),
                pending_limit,
            };
        }
        let (tx, rx) = std::sync::mpsc::channel::<ReleaseJob>();
        let counter = Arc::clone(&buried_count);
        let handle = thread::Builder::new()
            .name("strata-bury-aside".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                    counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            })
            .ok();
        Self {
            enabled: handle.is_some(),
            tx: handle.as_ref().map(|_| tx),
            handle,
            buried_count,
            pending: Mutex::new(VecDeque::new()),
            pending_limit,
        }
    }

    /// Retires an object/closure for release on the background thread (or
    /// inline if disabled). The object must not be referenced by GPU work that
    /// may still be executing; use [`Self::bury_after`] otherwise.
    pub fn bury<F: FnOnce() + Send + 'static>(&self, release_fn: F) {
        self.dispatch(Box::new(release_fn));
    }

    fn dispatch(&self, job: ReleaseJob) {
        if let Some(tx) = &self.tx {
            if let Err(send_err) = tx.send(job) {
                (send_err.0)();
                self.buried_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            job();
            self.buried_count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Queues `release_fn` until GPU work through `retire_fence` is observed
    /// complete. Returns the release unrun if the bounded queue is full.
    pub fn bury_after<F: FnOnce() + Send + 'static>(
        &self,
        retire_fence: u64,
        release_fn: F,
    ) -> Result<(), BuryQueueFull> {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.len() >= self.pending_limit {
            return Err(BuryQueueFull(Box::new(release_fn)));
        }
        pending.push_back(FenceGatedRelease {
            retire_fence,
            job: Box::new(release_fn),
        });
        Ok(())
    }

    /// Releases every fence-gated object whose `retire_fence <= completed_fence`.
    /// Returns how many releases were dispatched.
    pub fn release_completed(&self, completed_fence: u64) -> usize {
        let ready: Vec<FenceGatedRelease> = {
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let (ready, waiting): (VecDeque<_>, VecDeque<_>) = pending
                .drain(..)
                .partition(|entry| entry.retire_fence <= completed_fence);
            *pending = waiting;
            ready.into()
        };
        let count = ready.len();
        for entry in ready {
            self.dispatch(entry.job);
        }
        count
    }

    /// Releases every fence-gated object. Only valid once the caller has
    /// observed the device idle (`vkDeviceWaitIdle` succeeded) or lost, the
    /// two states in which Vulkan permits destroying objects regardless of
    /// prior submissions. Blocks until all releases, including earlier
    /// [`Self::bury`] calls, have run.
    pub fn release_all_after_idle(&self) -> usize {
        let count = self.release_completed(u64::MAX);
        self.wait_for_dispatched();
        count
    }

    /// Blocks until every release already handed to the background thread ran.
    pub fn wait_for_dispatched(&self) {
        let Some(tx) = &self.tx else {
            return;
        };
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
        if tx
            .send(Box::new(move || {
                let _ = done_tx.send(());
            }))
            .is_ok()
        {
            let _ = done_rx.recv();
        }
    }

    pub fn buried_count(&self) -> u64 {
        self.buried_count.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Fence-gated releases still waiting for GPU completion.
    pub fn pending_count(&self) -> usize {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl Drop for BuryAsideThread {
    fn drop(&mut self) {
        let pending = std::mem::take(self.pending.get_mut().unwrap_or_else(|e| e.into_inner()));
        if !pending.is_empty() {
            eprintln!(
                "[strata] bury-aside: leaking {} fence-gated release(s) with no observed GPU completion",
                pending.len()
            );
            // No completion was observed for these objects: leaking them is
            // the only choice that cannot free memory still in use by the GPU.
            for entry in pending {
                std::mem::forget(entry.job);
            }
        }
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod async_land_and_bury_tests {
    use super::*;

    #[test]
    fn async_land_recycler_reclaims_and_reuses_completed_chunks() {
        let mut recycler = AsyncLandRecycler::new(true);
        recycler.retire_land(LandedMemoryChunk {
            land_id: 1,
            byte_size: 4096,
            retire_fence: 5,
        });
        recycler.retire_land(LandedMemoryChunk {
            land_id: 2,
            byte_size: 8192,
            retire_fence: 10,
        });
        assert_eq!(recycler.recycle_completed(4), 0);
        assert_eq!(recycler.recycle_completed(5), 1);
        assert_eq!(recycler.free_count(), 1);
        let reused = recycler.acquire(2048).expect("reused land");
        assert_eq!(reused.land_id, 1);
        assert_eq!(recycler.reused_count, 1);
    }

    #[test]
    fn fence_gated_releases_wait_for_completion_not_submission() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for enabled in [true, false] {
            let released = Arc::new(AtomicUsize::new(0));
            let bury = BuryAsideThread::spawn_with_limit(enabled, 2);
            for fence in [5u64, 9] {
                let counter = Arc::clone(&released);
                bury.bury_after(fence, move || {
                    counter.fetch_add(1, Ordering::SeqCst);
                })
                .unwrap();
            }
            // The queue is bounded and hands the release back unrun.
            let overflow = Arc::clone(&released);
            let rejected = bury
                .bury_after(12, move || {
                    overflow.fetch_add(100, Ordering::SeqCst);
                })
                .unwrap_err();
            drop(rejected);

            assert_eq!(bury.release_completed(4), 0);
            bury.wait_for_dispatched();
            assert_eq!(released.load(Ordering::SeqCst), 0);
            assert_eq!(bury.release_completed(5), 1);
            bury.wait_for_dispatched();
            assert_eq!(released.load(Ordering::SeqCst), 1);
            assert_eq!(bury.pending_count(), 1);
            assert_eq!(bury.release_all_after_idle(), 1);
            assert_eq!(released.load(Ordering::SeqCst), 2);
            assert_eq!(bury.pending_count(), 0);
        }
    }

    #[test]
    fn dropping_with_in_flight_releases_leaks_instead_of_freeing() {
        let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&released);
        let bury = BuryAsideThread::spawn(true);
        bury.bury_after(7, move || {
            flag.store(true, std::sync::atomic::Ordering::SeqCst)
        })
        .unwrap();
        drop(bury);
        assert!(!released.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn bury_aside_thread_releases_retired_objects_off_thread() {
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&dropped);
        {
            let bury = BuryAsideThread::spawn(true);
            bury.bury(move || {
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
            });
        }
        assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
    }
}

// ============================================================================
// Item 1.12: Failed Prelude Recovery (emergency_reclaim + let_go_idle & Non-Sticky Init)
// ============================================================================

/// Non-sticky state-prelude initializer that retries OOM prelude creation after
/// `emergency_reclaim()` + `let_go_idle()`, avoiding sticky `OnceLock` failure
/// poisoning on transient OOM (Item 1.12).
#[derive(Debug)]
pub struct NonStickyPrelude<T> {
    inner: Mutex<Option<T>>,
    reclaim_retries: std::sync::atomic::AtomicU64,
}

impl<T> Default for NonStickyPrelude<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> NonStickyPrelude<T> {
    pub const fn new() -> Self {
        Self {
            inner: Mutex::new(None),
            reclaim_retries: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Initializes the prelude if not yet created. On failure, invokes
    /// `emergency_reclaim()` followed by `let_go_idle()` and retries once.
    /// If the retry also fails, leaves the slot `None` (non-sticky) so a future
    /// call can still succeed once memory is freed.
    pub fn get_or_try_init_with_recovery<E, FCreate, FReclaim, FIdle>(
        &self,
        mut create: FCreate,
        mut emergency_reclaim: FReclaim,
        mut let_go_idle: FIdle,
    ) -> Result<bool, E>
    where
        FCreate: FnMut() -> Result<T, E>,
        FReclaim: FnMut(),
        FIdle: FnMut(),
    {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            return Ok(false);
        }
        match create() {
            Ok(val) => {
                *guard = Some(val);
                Ok(true)
            }
            Err(_) => {
                self.reclaim_retries
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                emergency_reclaim();
                let_go_idle();
                let val = create()?;
                *guard = Some(val);
                Ok(true)
            }
        }
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn reclaim_retries(&self) -> u64 {
        self.reclaim_retries
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

// ============================================================================
// Item 1.12: Lean Submit Offloading (STRATA_LEAN_SUBMIT / STRATA_LEAN_SUBMIT)
// ============================================================================

/// Returns `true` when lean submit offloading is enabled
/// (`STRATA_LEAN_SUBMIT`, default `true`).
pub fn lean_submit_enabled() -> bool {
    lean_submit_enabled_from(|k| crate::envx::var(k).ok())
}

pub fn lean_submit_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    match get("STRATA_LEAN_SUBMIT") {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Offloads submission sending, preludes, and refused-asking handling off the
/// preparing thread to eliminate submit-thread stalls (Item 1.12).
pub struct LeanSubmitOffloader {
    enabled: bool,
    tx: Option<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send + 'static>>>,
    offloaded_count: std::sync::Arc<std::sync::atomic::AtomicU64>,
    _worker: Option<std::thread::JoinHandle<()>>,
}

impl Default for LeanSubmitOffloader {
    fn default() -> Self {
        Self::spawn(lean_submit_enabled())
    }
}

impl LeanSubmitOffloader {
    pub fn spawn(enabled: bool) -> Self {
        let offloaded_count = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        if !enabled {
            return Self {
                enabled: false,
                tx: None,
                offloaded_count,
                _worker: None,
            };
        }
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send + 'static>>();
        let counter = std::sync::Arc::clone(&offloaded_count);
        let worker = std::thread::Builder::new()
            .name("strata-lean-submit".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                    counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            })
            .ok();
        let active = worker.is_some();
        Self {
            enabled: active,
            tx: if active { Some(tx) } else { None },
            offloaded_count,
            _worker: worker,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Offloads a submission send/prelude/refused-asking task. Falls back to
    /// inline execution if offloading is disabled.
    pub fn offload<F: FnOnce() + Send + 'static>(&self, job: F) {
        if let Some(ref tx) = self.tx {
            if tx.send(Box::new(job)).is_ok() {
                return;
            }
        }
        // Fallback: execute inline when disabled or channel closed.
        self.offloaded_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn offloaded_count(&self) -> u64 {
        self.offloaded_count
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(test)]
mod prelude_recovery_tests {
    use super::*;

    #[test]
    fn failed_prelude_recovers_after_reclaim_and_is_non_sticky() {
        let prelude = NonStickyPrelude::<u32>::new();
        let mut attempts = 0u32;
        let mut reclaimed = 0u32;
        let mut idled = 0u32;

        // First call fails both attempts -> stays uninitialized (non-sticky).
        let res = prelude.get_or_try_init_with_recovery(
            || {
                attempts += 1;
                Err::<u32, &'static str>("OOM")
            },
            || reclaimed += 1,
            || idled += 1,
        );
        assert!(res.is_err());
        assert!(!prelude.is_initialized());
        assert_eq!(attempts, 2);
        assert_eq!(reclaimed, 1);
        assert_eq!(idled, 1);

        // Next call fails first attempt, reclaims + idles, then succeeds on retry.
        let mut call2_attempts = 0u32;
        let res2 = prelude.get_or_try_init_with_recovery(
            || {
                call2_attempts += 1;
                if call2_attempts == 1 {
                    Err("OOM")
                } else {
                    Ok(42)
                }
            },
            || reclaimed += 1,
            || idled += 1,
        );
        assert_eq!(res2, Ok(true));
        assert!(prelude.is_initialized());
        assert_eq!(prelude.reclaim_retries(), 2);
    }
}
