//! Multi-threaded thin-command-list translation pool, async submission
//! pipeline, and ahead-of-time texture upload queue.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::thin_list::{ThinCommand, ThinCommandList};

static PRIMARY_CCD_AFFINITY_MASK: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Configures the primary CCD/L3 affinity mask for GPU submit/prep worker threads.
pub fn set_primary_ccd_affinity_mask(mask: u64) {
    PRIMARY_CCD_AFFINITY_MASK.store(mask, std::sync::atomic::Ordering::Release);
}

/// Returns the configured primary CCD/L3 affinity mask (0 = unconstrained).
pub fn primary_ccd_affinity_mask() -> u64 {
    PRIMARY_CCD_AFFINITY_MASK.load(std::sync::atomic::Ordering::Acquire)
}

/// Pins the current thread to the configured primary CCD affinity mask when non-zero.
pub(crate) fn apply_primary_ccd_affinity() -> bool {
    let mask = primary_ccd_affinity_mask();
    if mask == 0 {
        return false;
    }
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadAffinityMask(thread: *mut std::ffi::c_void, mask: usize) -> usize;
        }
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask as usize) != 0 }
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Result of translating a batch of [`ThinCommandList`]s on background workers.
#[derive(Debug, Clone)]
pub struct TranslatedBatch {
    pub ticket: u64,
    pub op_count: usize,
    pub draw_count: usize,
    pub dispatch_count: usize,
    pub coalesced_barriers: usize,
    pub ops: Vec<ThinCommand>,
    pub hoisted_clamps: Vec<(u64, u32, u32)>,
}

/// Multi-threaded worker pool that flattens and prepares thin command lists
/// off the title's rendering threads.
pub struct ThinTranslationPool {
    workers: usize,
}

impl ThinTranslationPool {
    pub fn new(workers: usize) -> Self {
        Self {
            workers: workers.max(1),
        }
    }

    /// Translate multiple recorded thin command lists in parallel, preserving
    /// submission order in the returned batches.
    pub fn translate_parallel(&self, lists: Vec<ThinCommandList>) -> Vec<TranslatedBatch> {
        let count = lists.len();
        if count <= 1 || self.workers == 1 {
            return lists
                .into_iter()
                .enumerate()
                .map(|(i, l)| translate_one(i as u64, l))
                .collect();
        }
        let chunk_size = count.div_ceil(self.workers);
        let mut results: Vec<Option<TranslatedBatch>> = vec![None; count];
        let indexed: Vec<(u64, ThinCommandList)> = lists
            .into_iter()
            .enumerate()
            .map(|(i, l)| (i as u64, l))
            .collect();

        thread::scope(|s| {
            let mut handles = Vec::new();
            let mut remaining = indexed;
            while !remaining.is_empty() {
                let split = remaining.len().min(chunk_size);
                let chunk: Vec<_> = remaining.drain(..split).collect();
                handles.push(s.spawn(move || {
                    chunk
                        .into_iter()
                        .map(|(id, l)| translate_one(id, l))
                        .collect::<Vec<_>>()
                }));
            }
            for h in handles {
                for b in h
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                {
                    let idx = b.ticket as usize;
                    results[idx] = Some(b);
                }
            }
        });

        results.into_iter().flatten().collect()
    }
}

/// D3D12 resource state bits that imply write access (UAV, RTV, DSV write,
/// copy/resolve dest, stream-out, video writes). Same-state barriers containing
/// any of these bits represent real memory/execution dependencies and must not
/// be elided.
const D3D12_WRITE_STATE_MASK: u32 = 0x0004 // RENDER_TARGET
    | 0x0008 // UNORDERED_ACCESS
    | 0x0010 // DEPTH_WRITE
    | 0x0200 // STREAM_OUT
    | 0x0400 // COPY_DEST
    | 0x1000 // RESOLVE_DEST
    | 0x0002_0000 // VIDEO_DECODE_WRITE
    | 0x0008_0000 // VIDEO_PROCESS_WRITE
    | 0x0080_0000; // VIDEO_ENCODE_WRITE

#[inline]
fn is_pure_read_state(state: u32) -> bool {
    state != 0 && (state & D3D12_WRITE_STATE_MASK) == 0
}

fn translate_one(ticket: u64, list: ThinCommandList) -> TranslatedBatch {
    let (raw_ops, hoisted_clamps) = list.into_recording();
    let mut ops = Vec::with_capacity(raw_ops.len());
    let mut draw_count = 0usize;
    let mut dispatch_count = 0usize;
    let mut coalesced_barriers = 0usize;
    for op in raw_ops {
        match &op {
            ThinCommand::DrawInstanced { .. }
            | ThinCommand::DrawIndexedInstanced { .. }
            | ThinCommand::DrawIndirect { .. } => {
                draw_count += 1;
            }
            ThinCommand::Dispatch { .. } | ThinCommand::DispatchIndirect { .. } => {
                dispatch_count += 1;
            }
            ThinCommand::ResourceBarrier {
                resource_va,
                state_before,
                state_after,
            } => {
                // Parallel barrier coalescing:
                // 1. Only drop same-state barriers when the state is strictly read-only.
                //    Same-state write barriers (e.g. UAV->UAV, RT->RT) carry real
                //    memory/execution dependencies and must be preserved.
                if state_before == state_after && is_pure_read_state(*state_before) {
                    coalesced_barriers += 1;
                    continue;
                }
                // 2. Only fold adjacent barriers on the same resource when their
                //    intermediate states match (`prev_after == state_before`).
                if let Some(ThinCommand::ResourceBarrier {
                    resource_va: prev_va,
                    state_after: prev_after,
                    ..
                }) = ops.last_mut()
                    && *prev_va == *resource_va
                    && *prev_after == *state_before
                {
                    *prev_after = *state_after;
                    coalesced_barriers += 1;
                    continue;
                }
            }
            _ => {}
        }
        ops.push(op);
    }
    TranslatedBatch {
        ticket,
        op_count: ops.len(),
        draw_count,
        dispatch_count,
        coalesced_barriers,
        ops,
        hoisted_clamps,
    }
}

/// Maximum coalesced submissions per relay batch (`1.7`: cap joined submissions at 4).
pub const MAX_COALESCED_SUBMITS: usize = 4;

/// Returns the configured maximum joined submissions cap (`STRATA_MAX_JOINED_SUBMISSIONS`,
/// default and upper bound 4).
pub fn max_joined_submissions() -> usize {
    std::env::var("STRATA_MAX_JOINED_SUBMISSIONS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(1, MAX_COALESCED_SUBMITS))
        .unwrap_or(MAX_COALESCED_SUBMITS)
}

/// Maximum time a draw/dispatch thread will wait on a background pipeline
/// compile before proceeding with a fallback/async path (80 ms).
pub const PIPELINE_WAIT_CAP: std::time::Duration = std::time::Duration::from_millis(80);

/// Returns the configured pipeline-wait cap (`STRATA_PIPELINE_WAIT_CAP_MS`, default 80 ms).
pub fn pipeline_wait_cap() -> std::time::Duration {
    let ms = std::env::var("STRATA_PIPELINE_WAIT_CAP_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(PIPELINE_WAIT_CAP.as_millis() as u64);
    std::time::Duration::from_millis(ms)
}

/// Bounded wait helper for background PSO readiness: returns `true` if `ready`
/// becomes true within [`PIPELINE_WAIT_CAP`] (or `cap`), otherwise `false`.
pub fn wait_for_pipeline_bounded<F: FnMut() -> bool>(
    mut is_ready: F,
    cap: std::time::Duration,
) -> bool {
    if is_ready() {
        return true;
    }
    let deadline = std::time::Instant::now() + cap;
    while std::time::Instant::now() < deadline {
        if is_ready() {
            return true;
        }
        std::thread::yield_now();
    }
    is_ready()
}

/// Returns whether per-fence relay signaling is enabled (`STRATA_RELAY_EACH`, default on).
pub fn relay_each_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("STRATA_RELAY_EACH")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Coalesces GPU submissions up to [`MAX_COALESCED_SUBMITS`] (4) and signals
/// the title immediately on the first completed fence when `relay_each` is on.
#[derive(Debug, Clone)]
pub struct SubmitRelayBatcher {
    relay_each: bool,
    max_coalesced: usize,
    pending_fences: VecDeque<u64>,
    last_signaled_fence: u64,
}

impl SubmitRelayBatcher {
    pub fn new(relay_each: bool, max_coalesced: usize) -> Self {
        let cap = max_coalesced.clamp(1, max_joined_submissions());
        Self {
            relay_each,
            max_coalesced: cap,
            pending_fences: VecDeque::new(),
            last_signaled_fence: 0,
        }
    }

    /// Attempts to coalesce `fence` into the current batch. Returns `false`
    /// when the batch has reached its cap (`<= 4` under `STRATA_RELAY_EACH`)
    /// and must be flushed first.
    pub fn push_fence(&mut self, fence: u64) -> bool {
        if self.pending_fences.len() >= self.max_coalesced {
            return false;
        }
        self.pending_fences.push_back(fence);
        true
    }

    /// Processes GPU completion up to `completed_fence` and returns the fence
    /// value to signal to the title (immediately on the first completed fence
    /// when `relay_each` is enabled).
    pub fn poll_signal(&mut self, completed_fence: u64) -> Option<u64> {
        let mut to_signal = None;
        while let Some(&front) = self.pending_fences.front() {
            if front <= completed_fence {
                self.pending_fences.pop_front();
                to_signal = Some(front);
                if self.relay_each {
                    break;
                }
            } else {
                break;
            }
        }
        if let Some(f) = to_signal {
            self.last_signaled_fence = self.last_signaled_fence.max(f);
        }
        to_signal
    }

    pub fn pending_count(&self) -> usize {
        self.pending_fences.len()
    }

    pub fn last_signaled_fence(&self) -> u64 {
        self.last_signaled_fence
    }
}

/// Request queued for ahead-of-time texture upload on a dedicated copy queue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureUploadTicket {
    pub descriptor_hash: u64,
    pub src_addr: u64,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub ready_fence: u64,
    /// The T# to prepare.
    pub words: [u32; 8],
}

/// Maximum queued ahead-of-time texture uploads before backpressure applies.
pub const MAX_AHEAD_QUEUE: usize = 512;

/// Asynchronous copy-queue staging list for ahead-of-time texture uploads.
pub struct TextureAheadQueue {
    inner: Arc<(Mutex<VecDeque<TextureUploadTicket>>, Condvar)>,
    capacity: usize,
}

impl Default for TextureAheadQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureAheadQueue {
    pub fn new() -> Self {
        Self::with_capacity(MAX_AHEAD_QUEUE)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Arc::new((Mutex::new(VecDeque::new()), Condvar::new())),
            capacity: capacity.max(1),
        }
    }

    /// Enqueue a ticket if below capacity; returns `false` under backpressure.
    pub fn try_enqueue(&self, ticket: TextureUploadTicket) -> bool {
        let (lock, cv) = &*self.inner;
        let mut q = lock.lock().unwrap();
        if q.len() >= self.capacity {
            return false;
        }
        q.push_back(ticket);
        cv.notify_one();
        true
    }

    pub fn enqueue(&self, ticket: TextureUploadTicket) {
        let _ = self.try_enqueue(ticket);
    }

    pub fn drain_ready(&self, max_items: usize) -> Vec<TextureUploadTicket> {
        let (lock, _) = &*self.inner;
        let mut q = lock.lock().unwrap();
        let n = q.len().min(max_items);
        q.drain(..n).collect()
    }

    pub fn pending(&self) -> usize {
        self.inner.0.lock().unwrap().len()
    }

    /// [`Self::drain_ready`], blocking up to `timeout` for the first ticket.
    pub fn wait_drain(
        &self,
        max_items: usize,
        timeout: std::time::Duration,
    ) -> Vec<TextureUploadTicket> {
        let (lock, cv) = &*self.inner;
        let q = lock.lock().unwrap();
        let (mut q, _) = cv.wait_timeout_while(q, timeout, |q| q.is_empty()).unwrap();
        let n = q.len().min(max_items);
        q.drain(..n).collect()
    }

    fn wake(&self) {
        self.inner.1.notify_all();
    }
}

/// Dedicated background texture-heap worker (inspired by `Strata-Fast`'s
/// `heap_worker.rs`): drains [`TextureAheadQueue`] off title recording threads
/// while allowing urgent material/bake uploads to bypass the queue.
pub struct HeapTextureWorker {
    queue: Arc<TextureAheadQueue>,
    processed: Arc<std::sync::atomic::AtomicU64>,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl HeapTextureWorker {
    /// Transfer-queue batching caps: 16 MiB / 12 ms per batch.
    pub const BATCH_MAX_BYTES: usize = 16 * 1024 * 1024;
    pub const BATCH_MAX_WAIT: std::time::Duration = std::time::Duration::from_millis(12);

    pub fn spawn<F>(queue: Arc<TextureAheadQueue>, on_upload: F) -> Self
    where
        F: Fn(&TextureUploadTicket) + Send + 'static,
    {
        let processed = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let q = Arc::clone(&queue);
        let p = Arc::clone(&processed);
        let s = Arc::clone(&shutdown);
        let handle = thread::Builder::new()
            .name("strata-heap-worker".into())
            .spawn(move || {
                apply_primary_ccd_affinity();
                while !s.load(std::sync::atomic::Ordering::Acquire) {
                    let batch = q.wait_drain(16, Self::BATCH_MAX_WAIT);
                    for ticket in &batch {
                        on_upload(ticket);
                        p.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            })
            .ok();
        Self {
            queue,
            processed,
            shutdown,
            handle,
        }
    }

    pub fn enqueue(&self, ticket: TextureUploadTicket) {
        self.queue.enqueue(ticket);
    }

    pub fn processed_count(&self) -> u64 {
        self.processed.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for HeapTextureWorker {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Release);
        self.queue.wake();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Asynchronous background PSO compiler queue: lets title threads enqueue
/// SPIR-V shader blobs to be warmed on worker threads without stalling draws.
pub struct AsyncPsoCompiler {
    pending: Arc<(Mutex<VecDeque<(u64, Vec<u32>)>>, Condvar)>,
    compiled_count: Arc<std::sync::atomic::AtomicU64>,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    workers: Vec<thread::JoinHandle<()>>,
}

/// Bounded eager pipeline queue cap so background PSO compilation never
/// accumulates unbounded SPIR-V buffers.
pub const MAX_EAGER_PSO_QUEUE: usize = 256;

impl AsyncPsoCompiler {
    /// Spawns `num_workers` background compilation threads (with a 64 MiB stack
    /// via [`crate::graphics::spawn_compiler_thread`]) invoking `compile_fn`.
    pub fn spawn<F>(num_workers: usize, compile_fn: F) -> Self
    where
        F: Fn(u64, &[u32]) + Send + Sync + 'static,
    {
        let pending = Arc::new((
            Mutex::new(VecDeque::<(u64, Vec<u32>)>::new()),
            Condvar::new(),
        ));
        let compiled_count = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let compile_fn = Arc::new(compile_fn);
        let mut workers = Vec::new();
        for _ in 0..num_workers.max(1) {
            let p = Arc::clone(&pending);
            let c = Arc::clone(&compiled_count);
            let s = Arc::clone(&shutdown);
            let f = Arc::clone(&compile_fn);
            if let Ok(h) = crate::graphics::spawn_compiler_thread(move || {
                loop {
                    let job = {
                        let (lock, cv) = &*p;
                        let mut q = lock.lock().unwrap();
                        while q.is_empty() && !s.load(std::sync::atomic::Ordering::Acquire) {
                            q = cv.wait(q).unwrap();
                        }
                        if q.is_empty() && s.load(std::sync::atomic::Ordering::Acquire) {
                            break;
                        }
                        q.pop_front()
                    };
                    if let Some((key, words)) = job {
                        f(key, &words);
                        c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }) {
                workers.push(h);
            }
        }
        Self {
            pending,
            compiled_count,
            shutdown,
            workers,
        }
    }

    /// Enqueues a PSO compile job unless the bounded queue (`MAX_EAGER_PSO_QUEUE`) is full.
    pub fn try_enqueue(&self, key: u64, spirv: Vec<u32>) -> bool {
        let (lock, cv) = &*self.pending;
        let mut q = lock.lock().unwrap();
        if q.len() >= MAX_EAGER_PSO_QUEUE {
            return false;
        }
        q.push_back((key, spirv));
        cv.notify_one();
        true
    }

    pub fn enqueue(&self, key: u64, spirv: Vec<u32>) {
        let _ = self.try_enqueue(key, spirv);
    }

    pub fn compiled_count(&self) -> u64 {
        self.compiled_count
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn pending_count(&self) -> usize {
        self.pending.0.lock().unwrap().len()
    }
}

impl Drop for AsyncPsoCompiler {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Release);
        self.pending.1.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_thin_lists_in_parallel_preserving_order() {
        let mut l0 = ThinCommandList::new();
        l0.dispatch(4, 1, 1, [64, 1, 1], false);
        let mut l1 = ThinCommandList::new();
        l1.draw_instanced(3, 1, 0, 0);
        l1.draw_indirect(4096, 6, 1);

        let pool = ThinTranslationPool::new(4);
        let batches = pool.translate_parallel(vec![l0, l1]);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].ticket, 0);
        assert_eq!(batches[0].dispatch_count, 1);
        assert_eq!(batches[1].ticket, 1);
        assert_eq!(batches[1].draw_count, 2);
        assert_eq!(batches[1].hoisted_clamps, [(4096, 6, 1)]);
    }

    #[test]
    fn texture_ahead_queue_fifo() {
        let q = TextureAheadQueue::new();
        q.enqueue(TextureUploadTicket {
            descriptor_hash: 0x11,
            src_addr: 0x1000,
            width: 256,
            height: 256,
            mip_levels: 9,
            ready_fence: 1,
            words: [0; 8],
        });
        q.enqueue(TextureUploadTicket {
            descriptor_hash: 0x22,
            src_addr: 0x2000,
            width: 512,
            height: 512,
            mip_levels: 10,
            ready_fence: 2,
            words: [0; 8],
        });
        assert_eq!(q.pending(), 2);
        let first = q.drain_ready(1);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].descriptor_hash, 0x11);
        assert_eq!(q.pending(), 1);
    }

    #[test]
    fn submit_relay_batcher_caps_coalescing_at_four_and_signals_first() {
        let mut batcher = SubmitRelayBatcher::new(true, 16);
        assert!(batcher.push_fence(10));
        assert!(batcher.push_fence(11));
        assert!(batcher.push_fence(12));
        assert!(batcher.push_fence(13));
        // Capped at MAX_COALESCED_SUBMITS (4) when relay_each is true
        assert!(!batcher.push_fence(14));
        assert_eq!(batcher.pending_count(), 4);

        // Even if GPU completed up to 12, relay_each signals the first completed fence (10) first
        assert_eq!(batcher.poll_signal(12), Some(10));
        assert_eq!(batcher.last_signaled_fence(), 10);
        assert_eq!(batcher.poll_signal(12), Some(11));
        assert_eq!(batcher.poll_signal(12), Some(12));
        assert_eq!(batcher.poll_signal(12), None);
        assert_eq!(batcher.pending_count(), 1);
    }

    #[test]
    fn pipeline_wait_cap_defaults_to_80ms_and_bounds_wait() {
        assert_eq!(PIPELINE_WAIT_CAP, std::time::Duration::from_millis(80));
        let mut polls = 0u32;
        assert!(wait_for_pipeline_bounded(
            || {
                polls += 1;
                polls >= 2
            },
            std::time::Duration::from_millis(20),
        ));
        assert!(!wait_for_pipeline_bounded(
            || false,
            std::time::Duration::from_millis(2),
        ));
    }

    #[test]
    fn card_step_batch_prelude_and_submit_split_pipeline() {
        let mut batch = CardStepBatch::new();
        batch.push_fill(0x1000, 256, 0xABCD_1234);
        batch.push_copy(0x2000, 0x3000, 512);
        batch.push_compare_rehash(0x4000, 1024, 0xCAFE);
        assert_eq!(batch.len(), 3);
        assert_eq!(batch.recommended_dispatch_groups(64), 1);

        let mut prelude = PreludeBatch::default();
        prelude.add_upload(0x5000, 4096);
        prelude.add_barrier(0x5000);
        assert_eq!(prelude.upload_count(), 1);
        assert_eq!(prelude.drain_uploads().len(), 1);

        let mut split = SubmitSplitPipeline::new(true);
        assert!(split.split_enabled);
        for fence in 1..=4 {
            assert!(split.enqueue(fence));
        }
        // Capped at MAX_COALESCED_SUBMITS (4)
        assert!(!split.enqueue(5));
        assert_eq!(split.signal_ready(2), vec![1, 2]);
    }
}

// ============================================================================
// G6: GPU-Side `CARD_STEPS`, Batched Compare/Rehash, PreludeBatch & Submit Split
// ============================================================================

/// A single GPU-side card step executed in a batched compute dispatch (`STRATA_CARD_BATCH`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardStep {
    Fill {
        dst_va: u64,
        byte_len: u32,
        pattern: u32,
    },
    Copy {
        src_va: u64,
        dst_va: u64,
        byte_len: u32,
    },
    CompareRehash {
        va: u64,
        byte_len: u32,
        expected_hash: u64,
    },
}

/// Batches GPU-side `CARD_STEPS` fill, copy, and compare/rehash operations into
/// a single compute dispatch.
#[derive(Debug, Default, Clone)]
pub struct CardStepBatch {
    steps: Vec<CardStep>,
}

impl CardStepBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_fill(&mut self, dst_va: u64, byte_len: u32, pattern: u32) {
        if byte_len > 0 {
            self.steps.push(CardStep::Fill {
                dst_va,
                byte_len,
                pattern,
            });
        }
    }

    pub fn push_copy(&mut self, src_va: u64, dst_va: u64, byte_len: u32) {
        if byte_len > 0 {
            self.steps.push(CardStep::Copy {
                src_va,
                dst_va,
                byte_len,
            });
        }
    }

    pub fn push_compare_rehash(&mut self, va: u64, byte_len: u32, expected_hash: u64) {
        if byte_len > 0 {
            self.steps.push(CardStep::CompareRehash {
                va,
                byte_len,
                expected_hash,
            });
        }
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn recommended_dispatch_groups(&self, threads_per_group: u32) -> u32 {
        (self.steps.len() as u32).div_ceil(threads_per_group.max(1))
    }

    pub fn drain_steps(&mut self) -> Vec<CardStep> {
        std::mem::take(&mut self.steps)
    }
}

/// Collects submission-prelude uploads and barriers (`PreludeBatch`) to execute
/// ahead of main command lists on the same submission.
#[derive(Debug, Default)]
pub struct PreludeBatch {
    uploads: Vec<(u64, u64)>,
    barriers: Vec<u64>,
}

impl PreludeBatch {
    pub fn add_upload(&mut self, va: u64, len: u64) {
        if len > 0 {
            self.uploads.push((va, len));
        }
    }

    pub fn add_barrier(&mut self, resource_va: u64) {
        self.barriers.push(resource_va);
    }

    pub fn upload_count(&self) -> usize {
        self.uploads.len()
    }

    pub fn drain_uploads(&mut self) -> Vec<(u64, u64)> {
        std::mem::take(&mut self.uploads)
    }

    pub fn drain_barriers(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.barriers)
    }
}

/// Submission pipelining controller (`STRATA_SUBMIT_SPLIT=1`) with bounded max-4
/// submission coalescing and immediate earlier-completion signaling.
#[derive(Debug)]
pub struct SubmitSplitPipeline {
    pub split_enabled: bool,
    batcher: SubmitRelayBatcher,
}

impl SubmitSplitPipeline {
    pub fn new(split_enabled: bool) -> Self {
        Self {
            split_enabled,
            batcher: SubmitRelayBatcher::new(true, MAX_COALESCED_SUBMITS),
        }
    }

    pub fn from_env() -> Self {
        let split = std::env::var("STRATA_SUBMIT_SPLIT").is_ok_and(|v| v.trim() == "1");
        Self::new(split)
    }

    pub fn enqueue(&mut self, fence: u64) -> bool {
        self.batcher.push_fence(fence)
    }

    /// Drain all fences `<= completed_fence` in order so earlier submissions signal promptly.
    pub fn signal_ready(&mut self, completed_fence: u64) -> Vec<u64> {
        let mut signaled = Vec::new();
        while let Some(f) = self.batcher.poll_signal(completed_fence) {
            signaled.push(f);
        }
        signaled
    }
}


/// Overlapped submission pipeline & frame-queueing configuration
/// (`STRATA_SUBMIT_SPLIT`, `STRATA_ASK_FIRST`, `STRATA_OFF_LINE`,
/// `STRATA_SUBMIT_FRAMES`, `STRATA_TELL_FIRST`, `STRATA_SIGNAL_EARLY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlappedSubmitConfig {
    /// Prepare the next submission while the current one is sending.
    pub submit_split: bool,
    /// Query write-watch alongside first card steps.
    pub ask_first: bool,
    /// Move card-step slot work off the main thread.
    pub off_line: bool,
    /// Maximum queued frames ahead for async present (default 2, max 3).
    pub max_frames_ahead: u32,
    /// Number of submission frames in flight (`STRATA_SUBMIT_FRAMES`, default 3).
    pub submit_frames: u32,
    /// Signal queue progress before waiting on host work (`STRATA_TELL_FIRST`).
    pub tell_first: bool,
    /// Signal fence early as soon as command lists are handed off (`STRATA_SIGNAL_EARLY`).
    pub signal_early: bool,
    /// Missing-shader synchronous wait cap in milliseconds (80 ms, down from 500 ms).
    pub missing_shader_wait_cap_ms: u32,
}

impl Default for OverlappedSubmitConfig {
    fn default() -> Self {
        let env_bool = |k: &str, default: bool| {
            std::env::var(k)
                .map(|v| v.trim() != "0")
                .unwrap_or(default)
        };
        let submit_frames = std::env::var("STRATA_SUBMIT_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(3)
            .clamp(1, 4);
        Self {
            submit_split: env_bool("STRATA_SUBMIT_SPLIT", true),
            ask_first: env_bool("STRATA_ASK_FIRST", true),
            off_line: env_bool("STRATA_OFF_LINE", true),
            max_frames_ahead: 2,
            submit_frames,
            tell_first: env_bool("STRATA_TELL_FIRST", true),
            signal_early: env_bool("STRATA_SIGNAL_EARLY", true),
            missing_shader_wait_cap_ms: 80,
        }
    }
}

/// Bounded reaper queue preventing unbounded deferred-destruction buildup.
#[derive(Debug)]
pub struct BoundedReaperQueue<T> {
    items: std::collections::VecDeque<(u64, T)>,
    pub max_capacity: usize,
    pub forced_drains: u64,
}

impl<T> BoundedReaperQueue<T> {
    pub fn new(max_capacity: usize) -> Self {
        Self {
            items: std::collections::VecDeque::new(),
            max_capacity: max_capacity.max(1),
            forced_drains: 0,
        }
    }

    /// Push a deferred item tagged with `fence_value`. If the queue is at
    /// capacity, returns `Some(oldest)` to force immediate retirement.
    pub fn push(&mut self, fence_value: u64, item: T) -> Option<(u64, T)> {
        let evicted = if self.items.len() >= self.max_capacity {
            self.forced_drains += 1;
            self.items.pop_front()
        } else {
            None
        };
        self.items.push_back((fence_value, item));
        evicted
    }

    /// Retire all items with `fence_value <= completed_fence`.
    pub fn reap(&mut self, completed_fence: u64) -> Vec<T> {
        let mut out = Vec::new();
        while self
            .items
            .front()
            .is_some_and(|(f, _)| *f <= completed_fence)
        {
            if let Some((_, item)) = self.items.pop_front() {
                out.push(item);
            }
        }
        out
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Checks whether two submission parts can be joined without introducing an
/// in-place write hazard (`host::joinable` fix: never join a part reading title
/// memory with a part writing the same range).
pub fn host_parts_joinable(
    prev_reads: &[(u64, u64)],
    prev_writes: &[(u64, u64)],
    next_reads: &[(u64, u64)],
    next_writes: &[(u64, u64)],
) -> bool {
    let overlaps = |a: (u64, u64), b: (u64, u64)| {
        let a_end = a.0.saturating_add(a.1);
        let b_end = b.0.saturating_add(b.1);
        a.0 < b_end && b.0 < a_end
    };
    for &w in prev_writes {
        if next_reads.iter().any(|&r| overlaps(w, r)) {
            return false;
        }
    }
    for &r in prev_reads {
        if next_writes.iter().any(|&w| overlaps(r, w)) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod overlapped_submit_tests {
    use super::*;

    #[test]
    fn overlapped_config_and_bounded_reaper() {
        let cfg = OverlappedSubmitConfig::default();
        assert_eq!(cfg.missing_shader_wait_cap_ms, 80);
        assert_eq!(cfg.max_frames_ahead, 2);

        let mut reaper = BoundedReaperQueue::new(2);
        assert!(reaper.push(1, "a").is_none());
        assert!(reaper.push(2, "b").is_none());
        assert_eq!(reaper.push(3, "c"), Some((1, "a")));
        assert_eq!(reaper.forced_drains, 1);
        assert_eq!(reaper.reap(2), vec!["b"]);
        assert_eq!(reaper.len(), 1);
    }

    #[test]
    fn host_joinable_blocks_read_write_hazard() {
        assert!(host_parts_joinable(&[(0x1000, 64)], &[], &[(0x2000, 64)], &[(0x3000, 64)]));
        assert!(!host_parts_joinable(&[(0x1000, 64)], &[], &[], &[(0x1020, 64)]));
        assert!(!host_parts_joinable(&[], &[(0x1000, 64)], &[(0x1000, 32)], &[]));
    }
}

#[cfg(test)]
mod barrier_coalescing_safety_tests {
    use super::*;

    #[test]
    fn preserves_same_state_write_barriers_and_mismatched_chains() {
        let mut list = ThinCommandList::new();
        // 1. Same-state UAV->UAV (0x8 -> 0x8) MUST be preserved.
        list.resource_barrier(0x1000, 0x8, 0x8);
        // 2. Same-state SRV->SRV (0x40 -> 0x40, pure read) MAY be elided.
        list.resource_barrier(0x2000, 0x40, 0x40);
        // 3. Mismatched adjacent chain (0x1 -> 0x4, then 0x8 -> 0x40) MUST NOT fold.
        list.resource_barrier(0x3000, 0x1, 0x4);
        list.resource_barrier(0x3000, 0x8, 0x40);
        // 4. Valid adjacent chain (0x1 -> 0x4, then 0x4 -> 0x40) MAY fold into 0x1 -> 0x40.
        list.resource_barrier(0x4000, 0x1, 0x4);
        list.resource_barrier(0x4000, 0x4, 0x40);

        let batch = translate_one(0, list);
        assert_eq!(batch.coalesced_barriers, 2);
        assert_eq!(batch.ops.len(), 4);
        assert!(matches!(
            batch.ops[0],
            ThinCommand::ResourceBarrier {
                resource_va: 0x1000,
                state_before: 0x8,
                state_after: 0x8
            }
        ));
        assert!(matches!(
            batch.ops[1],
            ThinCommand::ResourceBarrier {
                resource_va: 0x3000,
                state_before: 0x1,
                state_after: 0x4
            }
        ));
        assert!(matches!(
            batch.ops[2],
            ThinCommand::ResourceBarrier {
                resource_va: 0x3000,
                state_before: 0x8,
                state_after: 0x40
            }
        ));
        assert!(matches!(
            batch.ops[3],
            ThinCommand::ResourceBarrier {
                resource_va: 0x4000,
                state_before: 0x1,
                state_after: 0x40
            }
        ));
    }
}
