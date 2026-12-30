//! Deferred submission of a command list's draws and dispatches.
//!
//! On a console a command list runs on the GPU from start to end with no
//! CPU in between. Strata used to submit each draw and dispatch on its own
//! and wait for its fence: thousands of `vkQueueSubmit`s and CPU waits per
//! frame. With a batch open (`STRATA_BATCH_SUBMIT=1`) the thread replaying a
//! list records its draws and dispatches into command buffers that stay
//! pending, and they go to the GPU in one submission:
//!
//! - Only a submission made inside [`ComputeRunner::deferrable`] (the title's
//!   own draws and dispatches, without queries) is put off. Every other
//!   submission on the thread takes the pending command buffers with it,
//!   ahead of its own, in one `vkQueueSubmit`, and waits as before; so does
//!   [`ComputeRunner::flush_batch`], which the replay calls before anything
//!   that reads or writes on the CPU what pending GPU work may touch.
//! - Code here was written for a GPU that is idle when a call returns, and
//!   frees what a submission used right after it. While work is pending,
//!   descriptor sets, BDA buffers, images and samplers freed on the batch's thread are
//!   kept until that work is done.
//! - Pipeline barriers order work across command buffers of one submission
//!   as they do across submissions, so the GPU sees the same order.

use std::cell::{Cell, RefCell};

use ash::vk;

use crate::context::GpuError;
use crate::images::GpuImage;
use crate::runner::{BdaBuffer, ComputeRunner};

/// Whether this thread's work is being recorded ahead of the draws.
pub fn recording_ahead() -> bool {
    AHEAD.get().is_some()
}

/// Why a group of [`ComputeRunner::ahead`] work ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AheadEnd {
    /// The next draw has other targets.
    Targets = 0,
    /// A barrier, the title's or ours.
    Barrier = 1,
    /// Other compute work, a copy or a clear.
    Work = 2,
    /// The batch was submitted (a full arena, a read-back, a present).
    Submit = 3,
}

static AHEAD_ENDS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Groups ended since start-up by [`AheadEnd`].
pub fn ahead_ends() -> [u64; 4] {
    AHEAD_ENDS
        .each_ref()
        .map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

static AHEAD_GROUPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static AHEAD_PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Groups of work recorded ahead of draws ([`ComputeRunner::ahead`]) since
/// start-up, and the compute passes in them.
pub fn ahead_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (AHEAD_GROUPS.load(Relaxed), AHEAD_PASSES.load(Relaxed))
}

/// Maximum deferred operations recorded into one open command buffer before
/// auto-flushing, preventing a single `vkQueueSubmit` from exceeding the
/// Windows WDDM 2-second TDR limit on discrete GPUs (especially Polaris/RX 580).
/// Every batch's end waits for all its work and, where shaders wrote blocks on
/// the card, compares them ([`crate::card_back`]): at 512 a frame of run G296
/// ended some 28 batches for being full, beside the title's own submissions.
/// `STRATA_MAX_BATCH_OPS=512` for that size.
const DEFAULT_MAX_BATCH_OPS: usize = 2048;

/// Maximum async batches kept in flight (`STRATA_MAX_IN_FLIGHT_BATCHES`,
/// default `24`, clamped to `4..=64`).
fn max_in_flight_batches_from(val: Option<&str>) -> usize {
    val.and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(24, |n| n.clamp(4, 64))
}

fn max_in_flight_batches() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        max_in_flight_batches_from(
            crate::envx::var("STRATA_MAX_IN_FLIGHT_BATCHES")
                .ok()
                .as_deref(),
        )
    })
}

/// Batches sent because they were full.
static FULL_BATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since last asked.
pub(crate) fn full_batches() -> u64 {
    FULL_BATCHES.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Why the card was made to wait for all work before going on.
#[derive(Clone, Copy)]
enum Wait {
    TitleDispatch,
    OwnDispatch,
    PassEnd,
    Copy,
}

/// Copies, fills and updates recorded with no wait after the one before.
static JOINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Most stretches a group of copies remembers; it waits and starts anew past
/// that, so that looking through them stays cheap.
const MOST_TOUCHES: usize = 1024;

/// A stretch of a buffer a copy, fill or update reads or writes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Touch {
    pub(crate) buffer: vk::Buffer,
    pub(crate) at: u64,
    pub(crate) len: u64,
    pub(crate) write: bool,
}

impl Touch {
    /// Whether `self` and `other` must run in the order recorded, as far as
    /// one buffer can tell: two buffers may still show the same memory, which
    /// only the caller of [`ComputeRunner::copies_together`] can rule out.
    fn clashes(&self, other: &Touch) -> bool {
        (self.write || other.write)
            && self.buffer == other.buffer
            && self.at < other.at.saturating_add(other.len)
            && other.at < self.at.saturating_add(self.len)
    }
}

/// What [`ComputeRunner::record_transfer_in_batch`] records.
pub(crate) enum Transfer<'a> {
    /// Copies, fills and updates, and all they touch.
    Touches(&'a [Touch]),
    /// Work with barriers of its own on both sides (the compare of
    /// [`crate::card_back`], whose first waits for all before it).
    OwnBarriers,
}

/// Whether copies of one [`ComputeRunner::copies_together`] group run with no
/// wait between them (`STRATA_COPY_GROUPS=0`: each waits, and so does the
/// compare that sends the card's writes back, once more than it needs).
fn copy_groups() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_COPY_GROUPS")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

thread_local! {
    /// The `copies_together` scope this thread is in; 0 outside one.
    static TOGETHER: Cell<u64> = const { Cell::new(0) };
    static SCOPES: Cell<u64> = const { Cell::new(0) };
}

static WAITS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn count_wait(why: Wait) {
    WAITS[why as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The waits since last asked, for the report of the card's time: each costs
/// some 9 us on an RX 580 besides what it holds up.
pub(crate) fn waits_said() -> String {
    let [title, own, passes, copies] = WAITS
        .each_ref()
        .map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed));
    let joined = JOINED.swap(0, std::sync::atomic::Ordering::Relaxed);
    let unasked = UNASKED.swap(0, std::sync::atomic::Ordering::Relaxed);
    format!(
        "waits: {title} before the title's dispatches ({unasked} for an image, not asked for), {own} before Strata's own, {passes} after render passes, {copies} around copies ({joined} more copies joined the one before)"
    )
}

fn max_batch_ops() -> usize {
    static MAX_OPS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_OPS.get_or_init(|| {
        crate::envx::var("STRATA_MAX_BATCH_OPS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(DEFAULT_MAX_BATCH_OPS, |n| n.clamp(64, 16384))
    })
}

fn force_compute_barriers() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Default ON: Strata binds all buffers via 64-bit BDA without descriptor
    // hazard tracking, so omitting inter-dispatch compute barriers risks
    // racing producer->consumer dispatches (indirect args, light grids, culling,
    // skinning, probes). Set `STRATA_FORCE_COMPUTE_BARRIERS=0` or
    // `STRATA_SKIP_COMPUTE_BARRIERS=1` to opt out.
    *FORCE.get_or_init(|| match crate::envx::var("STRATA_FORCE_COMPUTE_BARRIERS") {
        Ok(v) => v.trim() != "0",
        Err(_) => true,
    })
}

fn skip_compute_barriers() -> bool {
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SKIP.get_or_init(|| {
        crate::envx::var("STRATA_SKIP_COMPUTE_BARRIERS")
            .ok()
            .is_some_and(|v| v.trim() == "1")
    })
}

/// Most title dispatches in a row without a wait, as many as a run of
/// indirect ones (`STRATA_DISPATCHES_BESIDE_MAX`, default `128`, clamped `16..=512`).
fn max_dispatches_beside() -> u32 {
    static MAX: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        crate::envx::var("STRATA_DISPATCHES_BESIDE_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(128, |n| n.clamp(16, 512))
    })
}

/// Whether the title's dispatches wait only where the title does
/// (`STRATA_DISPATCHES_BESIDE=0`: before each, as Strata's own work).
fn title_dispatches_beside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_DISPATCHES_BESIDE")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Whether a dispatch waits for the work before it: after other than compute
/// work (`!prev_was_compute`), where a wait was `asked` for, and where Strata
/// waits before every one (`forced`) unless it is one of the title's
/// following the title's own (`title`: how many in a row before it).
fn waits(prev_was_compute: bool, asked: bool, forced: bool, title: Option<u32>) -> bool {
    let follows = title.is_some_and(|run| run > 0 && run < max_dispatches_beside());
    !prev_was_compute || asked || (forced && !follows)
}

thread_local! {
    /// The dispatch being recorded is one of the title's.
    static TITLE: Cell<bool> = const { Cell::new(false) };
}

/// The images a dispatch of the title's reads and writes, by address.
#[derive(Clone, Copy, Default)]
pub struct DispatchImages<'a> {
    pub program: u64,
    pub reads: &'a [u64],
    pub writes: &'a [u64],
}

thread_local! {
    static IMAGES: std::cell::RefCell<(u64, Vec<u64>, Vec<u64>)> =
        const { std::cell::RefCell::new((0, Vec::new(), Vec::new())) };
}

/// The program that wrote one of `reads` since the last wait.
fn unwaited_writer(run_writes: &[(u64, u64)], reads: &[u64]) -> Option<(u64, u64)> {
    run_writes.iter().find(|w| reads.contains(&w.0)).copied()
}

/// Waits put in because a dispatch read what one before it wrote, with none
/// of the title's between them; the first of each pair of programs is logged.
static UNASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_unasked((image, writer): (u64, u64), reader: u64) {
    UNASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 64 && !seen.contains(&(writer, reader)) {
        seen.push((writer, reader));
        eprintln!(
            "[strata-gpu] dispatch {reader:016x} reads image {image:#x}, which {writer:016x} wrote with no wait of the title's between: waited for"
        );
    }
}

/// An open dynamic rendering pass inside `Pending::open_cmd`, allowing
/// consecutive draws to the same color/depth attachments to share a single
/// `vkCmdBeginRendering` / `vkCmdEndRendering` and one pre/post barrier pair.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ActiveRenderPass {
    pub color_views: [vk::ImageView; 8],
    pub color_count: u8,
    pub depth_view: vk::ImageView,
    pub width: u32,
    pub height: u32,
    pub attachments: [(vk::Image, vk::ImageAspectFlags); 9],
    pub attachment_count: u8,
}

/// Dynamic graphics state cached on `Pending` to skip redundant `cmd_set_*`
/// calls inside a merged render pass.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct LastGfxState {
    pub viewport0: [u32; 6],
    pub extra_vp_count: u8,
    pub scissor0: [i32; 4],
    pub extra_sc_count: u8,
    pub stencil_ref: u32,
    pub stencil_ref_back: u32,
    pub blend_constants: [u32; 4],
}

/// GPU-side conditional rendering predicate (`VK_EXT_conditional_rendering`).
#[derive(Clone, Copy, Debug)]
pub struct PredicateBinding {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub inverted: bool,
}

/// A submitted batch waiting on its GPU fence asynchronously.
pub(crate) struct AsyncBatch {
    pub(crate) fence: vk::Fence,
    pub(crate) submission_id: u64,
    /// Timeline semaphore value signaled when this batch finishes (`0` when disabled).
    pub(crate) timeline_value: u64,
    pub(crate) pending: Pending,
}

// SAFETY: `AsyncBatch` is exclusively owned inside `ComputeRunner::async_batches`
// (behind a `Mutex`) and its held Vulkan resources are only freed after its GPU
// fence has signaled.
unsafe impl Send for AsyncBatch {}

/// What a batch holds until its work is done.
pub(crate) struct Pending {
    runner: usize,
    active: bool,
    pub(crate) open_cmd: Option<vk::CommandBuffer>,
    ops: usize,
    transfers: usize,
    last_transfer: bool,
    /// The `copies_together` scope the last wait before a copy was made in,
    /// and what the copies since have touched.
    group_scope: u64,
    group: Vec<Touch>,
    needs_host_barrier: bool,
    compute_barrier_needed: bool,
    /// Title dispatches recorded in a row, the last compute work among them;
    /// 0 when the last dispatch was Strata's own.
    title_run: u32,
    /// The images those wrote since the last wait, and the program of each.
    run_writes: Vec<(u64, u64)>,
    pub(crate) active_rp: Option<ActiveRenderPass>,
    pub(crate) last_compute_bind: Option<(vk::Pipeline, vk::DescriptorSet)>,
    pub(crate) last_gfx_bind: Option<(vk::Pipeline, vk::DescriptorSet)>,
    pub(crate) last_gfx_state: Option<LastGfxState>,
    pub(crate) last_index_buffer: Option<(vk::Buffer, u64, vk::IndexType)>,
    pub(crate) last_depth_bounds: Option<[u32; 2]>,
    pub(crate) last_shading_rate: Option<([u32; 2], [u32; 2])>,
    pub(crate) cmds: Vec<vk::CommandBuffer>,
    /// The open group of work that runs ahead of `open_cmd`
    /// ([`ComputeRunner::ahead`]): one buffer per [`Ahead`] step.
    ahead: Option<[vk::CommandBuffer; STEPS]>,
    /// GPU timestamps by label (`STRATA_GPU_TIMES`).
    pub(crate) stamps: Option<crate::gpu_times::Stamps>,
    sets: Vec<vk::DescriptorSet>,
    buffers: Vec<BdaBuffer>,
    /// Upload arena pieces the recorded copies read.
    pieces: Vec<crate::upload_arena::Piece>,
    images: Vec<GpuImage>,
    samplers: Vec<vk::Sampler>,
}

impl Pending {
    fn new(runner: usize) -> Self {
        Self {
            runner,
            active: false,
            open_cmd: None,
            ops: 0,
            transfers: 0,
            last_transfer: false,
            group_scope: 0,
            group: Vec::new(),
            needs_host_barrier: false,
            compute_barrier_needed: true,
            title_run: 0,
            run_writes: Vec::new(),
            active_rp: None,
            last_compute_bind: None,
            last_gfx_bind: None,
            last_gfx_state: None,
            last_index_buffer: None,
            last_depth_bounds: None,
            last_shading_rate: None,
            cmds: Vec::new(),
            ahead: None,
            stamps: None,
            sets: Vec::new(),
            buffers: Vec::new(),
            pieces: Vec::new(),
            images: Vec::new(),
            samplers: Vec::new(),
        }
    }
}

/// The steps of work recorded ahead of the draws that use it. Work of one
/// step runs side by side; each step waits for the one before, and the draws
/// for the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Ahead {
    /// Indirect arguments and cleared index ranges.
    Arguments = 0,
    /// The passes that expand meshlets into them.
    Expand = 1,
    /// The passes that take triangles out of what those made.
    Select = 2,
    /// The passes that close the gaps that leaves.
    Gather = 3,
}

const STEPS: usize = 4;

thread_local! {
    static AHEAD: Cell<Option<Ahead>> = const { Cell::new(None) };
    static BESIDE: Cell<bool> = const { Cell::new(false) };
    static BATCH: RefCell<Option<Pending>> = const { RefCell::new(None) };
    static DEFERRABLE: Cell<bool> = const { Cell::new(false) };
    static CURRENT_PREDICATE: Cell<Option<PredicateBinding>> = const { Cell::new(None) };
}

/// Restores the thread's active GPU conditional-rendering predicate.
struct PredicateGuard(Option<PredicateBinding>);

impl Drop for PredicateGuard {
    fn drop(&mut self) {
        CURRENT_PREDICATE.set(self.0);
    }
}

pub(crate) fn current_predicate() -> Option<PredicateBinding> {
    CURRENT_PREDICATE.get()
}

/// Whether this thread is running a title's draw or dispatch
/// ([`ComputeRunner::deferrable`]): its new pipelines may be built in the
/// background while it is skipped.
pub(crate) fn in_title_work() -> bool {
    DEFERRABLE.get()
}

/// Batched command-list submission (default on; `STRATA_BATCH_SUBMIT=0` to disable).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_BATCH_SUBMIT").is_ok_and(|v| v.trim() == "0"))
}

static SUBMISSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEFERRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FLUSH_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Async batches in flight over every runner (each runner's
/// `async_in_flight_count`, summed).
static ASYNC_IN_FLIGHT_ALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether any runner has an async batch the GPU has not finished. A
/// submission that has not finished still writes memory: what the CPU
/// remembers about its writes must outlive [`flush_epoch`] until then.
pub fn any_async_in_flight() -> bool {
    ASYNC_IN_FLIGHT_ALL.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// Whether this thread has recorded work it has not submitted, for any
/// runner. [`flush_epoch`] counts every thread's submissions: another
/// thread's says nothing about the work recorded here.
pub fn thread_has_unsubmitted() -> bool {
    BATCH.with(|b| {
        b.borrow()
            .as_ref()
            .is_some_and(|p| !p.cmds.is_empty() || p.open_cmd.is_some())
    })
}

thread_local! {
    static SENT: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// How many batches this thread has sent to the card, and the submission
/// number of the last.
pub fn thread_sent() -> (u64, u64) {
    SENT.get()
}

/// This thread's batch goes to the card as submission `id`.
pub(crate) fn note_sent(id: u64) {
    SENT.set((SENT.get().0 + 1, id));
    if let Some(slot) = REPLAYS.get() {
        REPLAYED[slot].store(id, std::sync::atomic::Ordering::Release);
    }
}

/// Threads that replay the title's lists, told apart; any more share the last.
const REPLAY_THREADS: usize = 32;
/// The last submission of each.
static REPLAYED: [std::sync::atomic::AtomicU64; REPLAY_THREADS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; REPLAY_THREADS];

thread_local! {
    static REPLAYS: Cell<Option<usize>> = const { Cell::new(None) };
}

/// This thread replays a list of the title's.
pub fn note_replays() {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if REPLAYS.get().is_none() {
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        REPLAYS.set(Some(n.min(REPLAY_THREADS - 1)));
    }
}

/// Whether work of the title's lists that another thread sent still runs. What
/// a thread notes of its writes is known to that thread alone.
pub fn others_replay_unfinished(runner: &ComputeRunner) -> bool {
    let mine = REPLAYS.get();
    let newest = REPLAYED
        .iter()
        .enumerate()
        .filter(|(i, _)| Some(*i) != mine)
        .map(|(_, id)| id.load(std::sync::atomic::Ordering::Acquire))
        .max()
        .unwrap_or(0);
    newest != 0 && newest >= runner.finished_submissions()
}

/// Monotonic counter incremented on every queue submission/flush.
pub fn flush_epoch() -> u64 {
    FLUSH_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

/// `(queue submissions made, draws and dispatches deferred into them)`.
pub fn counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (SUBMISSIONS.load(Relaxed), DEFERRED.load(Relaxed))
}

// Parallel Vulkan tests share the process totals. Measure only the issuing
// thread in the batch ordering test so other runners cannot change its delta.
#[cfg(test)]
thread_local! {
    static TEST_COUNTS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    /// Copies of this thread that joined the one before.
    static TEST_JOINED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(crate) fn note_submission() {
    #[cfg(test)]
    TEST_COUNTS.with(|c| {
        let (submitted, deferred) = c.get();
        c.set((submitted + 1, deferred));
    });
    SUBMISSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    FLUSH_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// An open batch; dropping it submits what is pending asynchronously.
/// Callers requiring CPU-visible GPU writes must call `flush_batch()` explicitly.
pub struct BatchScope<'a> {
    runner: Option<&'a ComputeRunner>,
    thread_bound: std::marker::PhantomData<*const ()>,
}

impl Drop for BatchScope<'_> {
    fn drop(&mut self) {
        if let Some(runner) = self.runner {
            if let Err(error) = runner.flush_batch_async() {
                eprintln!("[STRATA] batched submission failed: {error}");
            }
            if let Some(p) = BATCH.with(|b| b.borrow_mut().take())
                && p.active
            {
                runner
                    .open_batches
                    .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            }
        }
    }
}

/// Restores the thread's deferrable flag.
pub(crate) struct DeferrableGuard(bool);

impl Drop for DeferrableGuard {
    fn drop(&mut self) {
        DEFERRABLE.set(self.0);
    }
}

impl ComputeRunner {
    fn id(&self) -> usize {
        self as *const Self as usize
    }

    /// Opens a batch on this thread (when enabled and none is open).
    pub fn open_batch(&self) -> BatchScope<'_> {
        if !enabled() {
            return BatchScope {
                runner: None,
                thread_bound: std::marker::PhantomData,
            };
        }
        self.open_batch_always()
    }

    /// [`Self::open_batch`] whatever `STRATA_BATCH_SUBMIT` says.
    pub fn open_batch_always(&self) -> BatchScope<'_> {
        let opened = BATCH.with(|b| {
            let mut b = b.borrow_mut();
            if b.is_some() {
                return false;
            }
            *b = Some(Pending::new(self.id()));
            true
        });
        BatchScope {
            runner: opened.then_some(self),
            thread_bound: std::marker::PhantomData,
        }
    }

    /// Runs `f` with its submissions allowed to stay pending in this
    /// thread's batch. Only the submission of a draw or dispatch whose
    /// results nothing reads before the batch is flushed may be put off.
    pub fn deferrable<R>(&self, f: impl FnOnce() -> R) -> R {
        let _restore = DeferrableGuard(DEFERRABLE.replace(true));
        f()
    }

    /// Runs `f` with an active GPU conditional-rendering predicate
    /// (`VK_EXT_conditional_rendering`).
    pub fn with_predicate<R>(&self, pred: Option<PredicateBinding>, f: impl FnOnce() -> R) -> R {
        let _restore = PredicateGuard(CURRENT_PREDICATE.replace(pred));
        f()
    }

    /// Opens a persistent cross-list batch on this thread (if enabled and none
    /// is open) without a `BatchScope` drop-flush.
    pub fn open_persistent_batch(&self) {
        if !enabled() {
            return;
        }
        BATCH.with(|b| {
            let mut b = b.borrow_mut();
            if b.is_none() {
                *b = Some(Pending::new(self.id()));
            }
        });
    }

    /// Number of deferred draw/dispatch ops recorded in this thread's open batch.
    pub fn pending_ops(&self) -> usize {
        let me = self.id();
        BATCH.with(|b| {
            b.borrow()
                .as_ref()
                .filter(|p| p.runner == me)
                .map_or(0, |p| p.ops)
        })
    }

    /// Checks whether `state` matches the last dynamic graphics state set in
    /// the current open batch (only deduplicating single-viewport/scissor
    /// states), updating it on mismatch.
    pub(crate) fn check_and_update_gfx_state(&self, state: LastGfxState) -> bool {
        let me = self.id();
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                if state.extra_vp_count == 0
                    && state.extra_sc_count == 0
                    && p.last_gfx_state == Some(state)
                {
                    return true;
                }
                p.last_gfx_state = Some(state);
            }
            false
        })
    }

    pub(crate) fn check_and_update_index_buffer(
        &self,
        key: (vk::Buffer, u64, vk::IndexType),
    ) -> bool {
        let me = self.id();
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                if p.last_index_buffer == Some(key) {
                    return true;
                }
                p.last_index_buffer = Some(key);
            }
            false
        })
    }

    pub(crate) fn check_and_update_depth_bounds(&self, bounds: [u32; 2]) -> bool {
        let me = self.id();
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                if p.last_depth_bounds == Some(bounds) {
                    return true;
                }
                p.last_depth_bounds = Some(bounds);
            }
            false
        })
    }

    pub(crate) fn invalidate_gfx_cache(&self) {
        let me = self.id();
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                p.last_gfx_bind = None;
                p.last_gfx_state = None;
                p.last_index_buffer = None;
                p.last_depth_bounds = None;
                p.last_shading_rate = None;
            }
        });
    }

    pub(crate) fn check_and_update_shading_rate(&self, rate: ([u32; 2], [u32; 2])) -> bool {
        let me = self.id();
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                if p.last_shading_rate == Some(rate) {
                    return true;
                }
                p.last_shading_rate = Some(rate);
            }
            false
        })
    }

    /// While the guard lives nothing is put off (a draw that reads its
    /// queries back right after its submission).
    pub(crate) fn hold_off_deferral(&self) -> DeferrableGuard {
        DeferrableGuard(DEFERRABLE.replace(false))
    }

    /// Takes `cmd` (recorded, from `cmd_pool`) into this thread's batch
    /// instead of submitting it, when that is allowed here.
    pub(crate) fn defer_submission(&self, cmd: vk::CommandBuffer) -> bool {
        if !DEFERRABLE.get() {
            return false;
        }
        self.end_ahead(AheadEnd::Work);
        let me = self.id();
        let taken = BATCH.with(|b| match b.borrow_mut().as_mut() {
            Some(p) if p.runner == me => {
                if !p.active {
                    p.active = true;
                    self.open_batches
                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                }
                p.cmds.push(cmd);
                p.last_compute_bind = None;
                true
            }
            _ => false,
        });
        if taken {
            #[cfg(test)]
            TEST_COUNTS.with(|c| {
                let (submitted, deferred) = c.get();
                c.set((submitted, deferred + 1));
            });
            DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        taken
    }

    /// Records commands into this thread's single open batch command buffer
    /// when deferrable, or into a one-shot primary command buffer and submits
    /// it immediately otherwise.
    ///
    /// # Safety
    /// The caller holds `cmd_pool_lock`.
    pub(crate) unsafe fn record_or_submit(
        &self,
        wait: Option<vk::Semaphore>,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), GpuError> {
        self.end_ahead(AheadEnd::Work);
        if wait.is_none() && DEFERRABLE.get() {
            let me = self.id();
            let needs_flush = BATCH.with(|b| {
                b.borrow()
                    .as_ref()
                    .is_some_and(|p| p.runner == me && p.ops >= max_batch_ops())
            });
            if needs_flush {
                self.send_full_batch()?;
            }
            let existing = BATCH.with(|b| match b.borrow().as_ref() {
                Some(p) if p.runner == me => Some(p.open_cmd),
                _ => None,
            });
            if let Some(open) = existing {
                let cmd = match open {
                    Some(cmd) => cmd,
                    None => {
                        let cmd = unsafe { self.take_main_cmd()? };
                        if let Err(error) = unsafe {
                            self.device.begin_command_buffer(
                                cmd,
                                &vk::CommandBufferBeginInfo::default()
                                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                            )
                        } {
                            unsafe { self.device.free_command_buffers(self.cmd_pool, &[cmd]) };
                            return Err(error.into());
                        }
                        BATCH.with(|b| {
                            if let Some(p) = b.borrow_mut().as_mut()
                                && p.runner == me
                            {
                                if !p.active {
                                    p.active = true;
                                    self.open_batches
                                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                                }
                                p.open_cmd = Some(cmd);
                            }
                        });
                        cmd
                    }
                };
                let prev_rp = BATCH.with(|b| {
                    b.borrow_mut()
                        .as_mut()
                        .filter(|p| p.runner == me)
                        .and_then(|p| p.active_rp.take())
                });
                if let Some(rp) = prev_rp {
                    unsafe { self.end_active_render_pass(cmd, &rp) };
                }
                BATCH.with(|b| {
                    if let Some(p) = b.borrow_mut().as_mut()
                        && p.runner == me
                    {
                        // SAFETY: `cmd` is this batch's, recording.
                        unsafe { crate::gpu_times::mark(&self.device, &mut p.stamps, cmd, false) };
                    }
                });
                record(&self.device, cmd);
                BATCH.with(|b| {
                    if let Some(p) = b.borrow_mut().as_mut()
                        && p.runner == me
                    {
                        p.ops += 1;
                        p.last_transfer = false;
                        p.last_compute_bind = None;
                        p.last_gfx_bind = None;
                        p.last_gfx_state = None;
                        p.last_index_buffer = None;
                        p.last_depth_bounds = None;
                        p.last_shading_rate = None;
                        p.needs_host_barrier = true;
                    }
                });
                #[cfg(test)]
                TEST_COUNTS.with(|c| {
                    let (submitted, deferred) = c.get();
                    c.set((submitted, deferred + 1));
                });
                DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(());
            }
        }
        let cmd = unsafe { self.take_main_cmd()? };
        let res = unsafe {
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .and_then(|()| {
                    record(&self.device, cmd);
                    self.device.end_command_buffer(cmd)
                })
        };
        if let Err(error) = res {
            unsafe { self.device.free_command_buffers(self.cmd_pool, &[cmd]) };
            return Err(error.into());
        }
        crate::submit_sites::timed(|| unsafe { self.submit_command_buffer_and_wait(cmd, wait) })
    }

    /// Runs `f`, whose copies, fills and updates wait for the work before them
    /// once: each after the first joins it unless it reads or writes a
    /// stretch of a buffer the others wrote, or writes one they read.
    ///
    /// The caller promises what cannot be told from the buffers: that no two
    /// *different* buffers it names in `f` show the same memory where one of
    /// them is written (or that the same bytes are written both times).
    pub(crate) fn copies_together<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Restore(u64);
        impl Drop for Restore {
            fn drop(&mut self) {
                TOGETHER.set(self.0);
            }
        }
        let before = TOGETHER.get();
        let _restore = Restore(before);
        if before == 0 {
            SCOPES.set(SCOPES.get() + 1);
            TOGETHER.set(SCOPES.get());
        }
        f()
    }

    /// Records a lightweight buffer transfer (`vkCmdCopyBuffer` / `Fill` / `Update`)
    /// into this thread's open batch command buffer with coalesced transfer-only
    /// barriers and without tripping `MAX_BATCH_OPS` TDR flushes.
    ///
    /// # Safety
    /// The caller holds `cmd_pool_lock`.
    pub(crate) unsafe fn record_transfer_in_batch(
        &self,
        what: Transfer<'_>,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<bool, GpuError> {
        const MAX_BATCH_TRANSFERS: usize = 4096;
        if !DEFERRABLE.get() {
            return Ok(false);
        }
        if let Some(step) = AHEAD.get()
            && current_predicate().is_none()
        {
            let Some(cmd) = (unsafe { self.ahead_cmd(step)? }) else {
                return Ok(false);
            };
            record(&self.device, cmd);
            self.count_ahead(false);
            return Ok(true);
        }
        self.end_ahead(AheadEnd::Work);
        let me = self.id();
        let needs_flush = BATCH.with(|b| {
            b.borrow()
                .as_ref()
                .is_some_and(|p| p.runner == me && p.transfers >= MAX_BATCH_TRANSFERS)
        });
        if needs_flush {
            self.send_full_batch()?;
        }
        let state = BATCH.with(|b| match b.borrow().as_ref() {
            Some(p) if p.runner == me => Some((p.open_cmd, p.last_transfer)),
            _ => None,
        });
        let Some((open, was_transfer)) = state else {
            return Ok(false);
        };
        let cmd = match open {
            Some(cmd) => cmd,
            None => {
                let cmd = unsafe { self.take_main_cmd()? };
                if let Err(error) = unsafe {
                    self.device.begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                } {
                    unsafe { self.device.free_command_buffers(self.cmd_pool, &[cmd]) };
                    return Err(error.into());
                }
                BATCH.with(|b| {
                    if let Some(p) = b.borrow_mut().as_mut()
                        && p.runner == me
                    {
                        if !p.active {
                            p.active = true;
                            self.open_batches
                                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                        }
                        p.open_cmd = Some(cmd);
                    }
                });
                cmd
            }
        };
        let prev_rp = BATCH.with(|b| {
            b.borrow_mut()
                .as_mut()
                .filter(|p| p.runner == me)
                .and_then(|p| p.active_rp.take())
        });
        if let Some(rp) = prev_rp {
            unsafe { self.end_active_render_pass(cmd, &rp) };
        }
        let scope = TOGETHER.get();
        let touches = match what {
            Transfer::Touches(touches) => Some(touches),
            Transfer::OwnBarriers => None,
        };
        let joins = was_transfer
            && scope != 0
            && copy_groups()
            && touches.is_some_and(|touches| {
                BATCH.with(|b| {
                    b.borrow().as_ref().is_some_and(|p| {
                        p.runner == me
                            && p.group_scope == scope
                            && p.group.len() + touches.len() <= MOST_TOUCHES
                            && !touches.iter().any(|t| p.group.iter().any(|g| g.clashes(t)))
                    })
                })
            });
        let own = touches.is_none() && copy_groups();
        let before = if was_transfer {
            [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
                .dst_access_mask(
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                )]
        } else {
            [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                )
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
                .dst_access_mask(
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                )]
        };
        if joins {
            JOINED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            #[cfg(test)]
            TEST_JOINED.set(TEST_JOINED.get() + 1);
        } else if !own {
            unsafe {
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&before),
                );
            }
            count_wait(Wait::Copy);
        }
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                // SAFETY: `cmd` is this batch's, recording.
                unsafe {
                    crate::gpu_times::mark_as(
                        &self.device,
                        &mut p.stamps,
                        cmd,
                        crate::gpu_times::transfer_label(),
                    )
                };
            }
        });
        record(&self.device, cmd);
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                p.transfers += 1;
                // After work with its own barriers, the next copy waits.
                p.last_transfer = !own;
                if !joins {
                    p.group.clear();
                    p.group_scope = scope;
                }
                if scope != 0 {
                    p.group.extend_from_slice(touches.unwrap_or_default());
                }
                p.last_compute_bind = None;
                p.last_gfx_bind = None;
                p.last_gfx_state = None;
                p.needs_host_barrier = true;
            }
        });
        #[cfg(test)]
        TEST_COUNTS.with(|c| {
            let (submitted, deferred) = c.get();
            c.set((submitted, deferred + 1));
        });
        DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(true)
    }

    /// Ends `rp` (`cmd_end_rendering`) and emits a single batched post-pass
    /// GPU-only barrier for all of its attachments.
    ///
    /// # Safety
    /// `cmd` is currently recording inside `rp`.
    unsafe fn end_active_render_pass(&self, cmd: vk::CommandBuffer, rp: &ActiveRenderPass) {
        unsafe { self.device.cmd_end_rendering(cmd) };
        count_wait(Wait::PassEnd);
        let count = rp.attachment_count as usize;
        if count == 0 {
            return;
        }
        let mut barriers = [vk::ImageMemoryBarrier2::default(); 9];
        for i in 0..count {
            let (image, aspect) = rp.attachments[i];
            let (mut src_stage, mut src_access, mut dst_access) = (
                vk::PipelineStageFlags2::NONE,
                vk::AccessFlags2::NONE,
                vk::AccessFlags2::SHADER_READ
                    | vk::AccessFlags2::TRANSFER_READ
                    | vk::AccessFlags2::TRANSFER_WRITE,
            );
            if aspect.contains(vk::ImageAspectFlags::COLOR) {
                src_stage |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
                src_access |= vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
                dst_access |= vk::AccessFlags2::SHADER_WRITE
                    | vk::AccessFlags2::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
            }
            if aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
                src_stage |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
                src_access |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
                dst_access |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
            }
            if src_stage == vk::PipelineStageFlags2::NONE {
                src_stage = vk::PipelineStageFlags2::ALL_GRAPHICS;
                src_access = vk::AccessFlags2::MEMORY_WRITE;
                dst_access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            }
            barriers[i] = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ALL_GRAPHICS
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::COPY
                        | vk::PipelineStageFlags2::CLEAR,
                )
                .dst_access_mask(dst_access)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspect)
                        .level_count(vk::REMAINING_MIP_LEVELS)
                        .layer_count(vk::REMAINING_ARRAY_LAYERS),
                );
        }
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers[..count]),
            );
        }
    }

    /// Records a draw into the open batch command buffer, merging consecutive
    /// draws that target the same [`ActiveRenderPass`] into a single dynamic
    /// rendering pass when `!force_new_pass`.
    ///
    /// # Safety
    /// The caller holds `cmd_pool_lock`.
    pub(crate) unsafe fn record_draw_in_batch(
        &self,
        rp: &ActiveRenderPass,
        pipeline: vk::Pipeline,
        set: vk::DescriptorSet,
        force_new_pass: bool,
        begin_rp: impl FnOnce(&ash::Device, vk::CommandBuffer),
        record_draw: impl FnOnce(&ash::Device, vk::CommandBuffer, bool),
    ) -> Result<bool, GpuError> {
        if !DEFERRABLE.get() {
            return Ok(false);
        }
        let me = self.id();
        let needs_flush = BATCH.with(|b| {
            b.borrow()
                .as_ref()
                .is_some_and(|p| p.runner == me && p.ops >= max_batch_ops())
        });
        if needs_flush {
            self.send_full_batch()?;
        }
        let existing = BATCH.with(|b| match b.borrow().as_ref() {
            Some(p) if p.runner == me => Some((p.open_cmd, p.active_rp, p.last_gfx_bind)),
            _ => None,
        });
        let Some((open, current_rp, last_gfx)) = existing else {
            return Ok(false);
        };
        let cmd = match open {
            Some(cmd) => cmd,
            None => {
                let cmd = unsafe { self.take_main_cmd()? };
                if let Err(error) = unsafe {
                    self.device.begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                } {
                    unsafe { self.device.free_command_buffers(self.cmd_pool, &[cmd]) };
                    return Err(error.into());
                }
                BATCH.with(|b| {
                    if let Some(p) = b.borrow_mut().as_mut()
                        && p.runner == me
                    {
                        if !p.active {
                            p.active = true;
                            self.open_batches
                                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                        }
                        p.open_cmd = Some(cmd);
                    }
                });
                cmd
            }
        };
        let reuse = !force_new_pass && current_rp.as_ref() == Some(rp);
        if !reuse {
            if let Some(prev) = current_rp {
                unsafe { self.end_active_render_pass(cmd, &prev) };
            }
            BATCH.with(|b| {
                if let Some(p) = b.borrow_mut().as_mut()
                    && p.runner == me
                {
                    p.last_gfx_state = None;
                    p.last_index_buffer = None;
                    p.last_depth_bounds = None;
                    p.last_shading_rate = None;
                }
            });
            // A later draw of this pass may be predicated, and no barrier
            // goes inside it.
            unsafe { self.predicate_barrier(cmd) };
            begin_rp(&self.device, cmd);
        }
        let already_bound = reuse && last_gfx == Some((pipeline, set));
        let cond = current_predicate().zip(self.ext_conditional_rendering.as_ref());
        if let Some((pred, cr)) = cond {
            let flags = if pred.inverted {
                vk::ConditionalRenderingFlagsEXT::INVERTED
            } else {
                vk::ConditionalRenderingFlagsEXT::empty()
            };
            let info = vk::ConditionalRenderingBeginInfoEXT::default()
                .buffer(pred.buffer)
                .offset(pred.offset)
                .flags(flags);
            unsafe {
                (cr.fp().cmd_begin_conditional_rendering_ext)(cmd, &info);
            }
        }
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                // SAFETY: `cmd` is this batch's, recording.
                unsafe { crate::gpu_times::mark(&self.device, &mut p.stamps, cmd, false) };
            }
        });
        record_draw(&self.device, cmd, already_bound);
        if let Some((_, cr)) = cond {
            unsafe { (cr.fp().cmd_end_conditional_rendering_ext)(cmd) };
        }
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                p.active_rp = Some(*rp);
                p.ops += 1;
                p.last_transfer = false;
                p.last_compute_bind = None;
                p.last_gfx_bind = Some((pipeline, set));
                p.needs_host_barrier = true;
                p.compute_barrier_needed = true;
            }
        });
        #[cfg(test)]
        TEST_COUNTS.with(|c| {
            let (submitted, deferred) = c.get();
            c.set((submitted, deferred + 1));
        });
        DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(true)
    }

    /// Records the compute passes and buffer fills of `f` ahead of the draws that follow them,
    /// outside their render pass. Each such draw is a clamp, a fill, an expansion and the draw;
    /// recorded in that order, every one waited for the one before and broke the render pass. The
    /// expansion passes read title memory over the bus and leave most of the GPU idle while they
    /// wait (about 9 ms a draw, one draw at a time: run G259); a group of them runs at once here.
    ///
    /// `f`'s work may read only what was written before the group began and
    /// what the step before it wrote, and no two of them the same memory.
    /// The group ends at any other compute work, copy, barrier or
    /// submission, and at [`Self::end_ahead`].
    pub fn ahead<R>(&self, step: Option<Ahead>, f: impl FnOnce() -> R) -> R {
        struct Restore(Option<Ahead>);
        impl Drop for Restore {
            fn drop(&mut self) {
                AHEAD.set(self.0);
            }
        }
        let _restore = Restore(AHEAD.replace(step));
        f()
    }

    /// The dispatches `f` records are the title's own. Where nothing but
    /// other such dispatches was recorded since the last wait, they run
    /// beside each other: the title asks for a wait (a resource barrier,
    /// [`Self::mark_compute_barrier_needed`]) where one needs the other, and
    /// Strata's own copies, clears, draws and dispatches in between each
    /// bring their own. Run G286 waited before every one, and the card sat
    /// idle behind small dispatches.
    ///
    /// A dispatch that reads one of `images` another wrote since the last wait
    /// waits whether the title asked or not: its 16-pixel material masks were
    /// made from a depth image still being written, and whole tiles of the
    /// screen kept an older picture (run G298).
    pub fn title_dispatch<R>(&self, images: DispatchImages<'_>, f: impl FnOnce() -> R) -> R {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                TITLE.set(self.0);
            }
        }
        IMAGES.with_borrow_mut(|(program, reads, writes)| {
            *program = images.program;
            reads.clear();
            reads.extend_from_slice(images.reads);
            writes.clear();
            writes.extend_from_slice(images.writes);
        });
        let _restore = Restore(TITLE.replace(true));
        f()
    }

    /// Records the dispatches of `f` without the wait Strata puts before each
    /// ([`force_compute_barriers`]): the title orders none between them and
    /// the work before. One asked for ([`Self::mark_compute_barrier_needed`])
    /// still goes in.
    pub fn beside<R>(&self, beside: bool, f: impl FnOnce() -> R) -> R {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                BESIDE.set(self.0);
            }
        }
        let _restore = Restore(BESIDE.replace(beside));
        f()
    }

    /// Whether a predicate covers the work recorded now.
    pub fn predicated(&self) -> bool {
        current_predicate().is_some()
    }

    /// Ends the open group of [`Self::ahead`] work: what follows may depend
    /// on the draws recorded so far.
    pub fn end_ahead(&self, cause: AheadEnd) {
        let me = self.id();
        let open = BATCH.with(|b| {
            let b = b.borrow();
            b.as_ref()
                .is_some_and(|p| p.runner == me && p.ahead.is_some())
        });
        if !open {
            return;
        }
        let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
                && let Some(steps) = p.ahead.take()
            {
                AHEAD_ENDS[cause as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                for cmd in steps {
                    if cmd == vk::CommandBuffer::null() {
                        continue;
                    }
                    // SAFETY: begun on this thread, and sealed here for the
                    // submission. `open_cmd`, which follows, is still open.
                    let _ = unsafe { self.device.end_command_buffer(cmd) };
                    p.cmds.push(cmd);
                }
            }
        });
    }

    /// Whether groups of [`Self::ahead`] work have the steps from
    /// [`Ahead::Select`] on; said once, before the first of them: without them
    /// they are two buffers and two waits shorter.
    pub fn select_ahead(&self, on: bool) {
        self.select_step
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// A recording one-time command buffer.
    ///
    /// # Safety
    /// The caller holds `cmd_pool_lock`.
    unsafe fn begun_cmd(&self) -> Result<vk::CommandBuffer, GpuError> {
        let cmd = unsafe { self.take_main_cmd()? };
        if let Err(error) = unsafe {
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        } {
            unsafe { self.device.free_command_buffers(self.cmd_pool, &[cmd]) };
            return Err(error.into());
        }
        Ok(cmd)
    }

    /// The command buffer of `step` in the open group, beginning a group
    /// when none is open; `None` without a batch on this thread.
    ///
    /// # Safety
    /// The caller holds `cmd_pool_lock`.
    unsafe fn ahead_cmd(&self, step: Ahead) -> Result<Option<vk::CommandBuffer>, GpuError> {
        let me = self.id();
        if BATCH.with(|b| {
            b.borrow()
                .as_ref()
                .is_some_and(|p| p.runner == me && p.ops >= max_batch_ops())
        }) {
            self.send_full_batch()?;
        }
        let state = BATCH.with(|b| match b.borrow().as_ref() {
            Some(p) if p.runner == me => Some(p.ahead),
            _ => None,
        });
        match state {
            None => return Ok(None),
            Some(Some(steps)) => return Ok(Some(steps[step as usize])),
            Some(None) => {}
        }
        let selects = self.select_step.load(std::sync::atomic::Ordering::Relaxed);
        debug_assert!(selects || step < Ahead::Select, "no such step in the group");
        let count = if selects {
            STEPS
        } else {
            Ahead::Select as usize
        };
        let mut made = Vec::with_capacity(count + 1);
        for _ in 0..=count {
            match unsafe { self.begun_cmd() } {
                Ok(cmd) => made.push(cmd),
                Err(e) => {
                    unsafe { self.device.free_command_buffers(self.cmd_pool, &made) };
                    return Err(e);
                }
            }
        }
        let main = made[count];
        let mut steps = [vk::CommandBuffer::null(); STEPS];
        steps[..count].copy_from_slice(&made[..count]);
        // One wait before each step, and one before the draws. The first is for everything before
        // the group. The others are for the step before them, compute work and fills, as full
        // UAV barriers: they waited for everything too, which empties the colour and depth caches
        // in the middle of compute work, and that is where the card stopped, all work before the
        // wait done and none after it begun (runs G267, G269, G272 and G274).
        for (n, cmd) in made.into_iter().enumerate() {
            let all = [vk::MemoryBarrier2::default()
                .src_stage_mask(if n == 0 {
                    vk::PipelineStageFlags2::ALL_COMMANDS
                } else {
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::COPY
                        | vk::PipelineStageFlags2::CLEAR
                })
                .src_access_mask(if n == 0 {
                    vk::AccessFlags2::MEMORY_WRITE
                } else {
                    vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE
                })
                .dst_stage_mask(if (1..count).contains(&n) {
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::DRAW_INDIRECT
                        | vk::PipelineStageFlags2::COPY
                        | vk::PipelineStageFlags2::CLEAR
                } else {
                    vk::PipelineStageFlags2::ALL_COMMANDS
                })
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            unsafe {
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&all),
                );
            }
        }
        let (before, rp) = BATCH.with(|b| {
            let mut b = b.borrow_mut();
            let p = b.as_mut().expect("this thread's batch, seen above");
            (p.open_cmd.take(), p.active_rp.take())
        });
        if let Some(cmd) = before {
            if let Some(rp) = rp {
                unsafe { self.end_active_render_pass(cmd, &rp) };
            }
            let _ = unsafe { self.device.end_command_buffer(cmd) };
        }
        BATCH.with(|b| {
            let mut b = b.borrow_mut();
            let p = b.as_mut().expect("this thread's batch, seen above");
            if !p.active {
                p.active = true;
                self.open_batches
                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            }
            p.cmds.extend(before);
            p.open_cmd = Some(main);
            p.ahead = Some(steps);
            p.last_transfer = false;
            p.last_compute_bind = None;
            p.last_gfx_bind = None;
            p.last_gfx_state = None;
            p.last_index_buffer = None;
            p.last_depth_bounds = None;
            p.last_shading_rate = None;
            p.needs_host_barrier = true;
            p.compute_barrier_needed = true;
            for (cmd, what) in [
                (steps[0], "mesh arguments, grouped"),
                (steps[1], "mesh expansion, grouped"),
                (steps[2], "triangle selection, grouped"),
                (steps[3], "triangle gathering, grouped"),
                (main, "after mesh expansion"),
            ] {
                if cmd == vk::CommandBuffer::null() {
                    continue;
                }
                // SAFETY: all record; the draws' stamps come after them.
                unsafe {
                    crate::gpu_times::mark_as(
                        &self.device,
                        &mut p.stamps,
                        cmd,
                        crate::gpu_times::named(what),
                    )
                };
            }
        });
        AHEAD_GROUPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Some(steps[step as usize]))
    }

    /// Counts one operation recorded ahead.
    fn count_ahead(&self, dispatch: bool) {
        let me = self.id();
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                p.ops += usize::from(dispatch);
            }
        });
        if dispatch {
            AHEAD_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(test)]
        TEST_COUNTS.with(|c| {
            let (submitted, deferred) = c.get();
            c.set((submitted, deferred + 1));
        });
        DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Marks that the next compute dispatch in this thread's open batch must
    /// emit a compute-to-compute memory barrier (e.g. after an explicit UAV or
    /// resource barrier).
    pub fn mark_compute_barrier_needed(&self) {
        if AHEAD.get().is_some() {
            return; // the group waits once for each step
        }
        self.end_ahead(AheadEnd::Barrier);
        let me = self.id();
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                p.compute_barrier_needed = true;
            }
        });
    }

    /// Makes earlier writes visible to the predicate read of conditional
    /// rendering: a title's `SetPredication` value is often GPU-written.
    ///
    /// # Safety
    /// `cmd` is recording, outside a render pass.
    unsafe fn predicate_barrier(&self, cmd: vk::CommandBuffer) {
        if self.ext_conditional_rendering.is_none() {
            return;
        }
        let writes = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::CONDITIONAL_RENDERING_EXT)
            .dst_access_mask(vk::AccessFlags2::CONDITIONAL_RENDERING_READ_EXT)];
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&writes),
            );
        }
    }

    /// Records a compute dispatch into the open batch command buffer, closing
    /// any active render pass first and telling `record` whether `(pipeline,
    /// set)` is already bound in this command buffer and whether a memory
    /// barrier is required before dispatching.
    ///
    /// # Safety
    /// The caller holds `cmd_pool_lock`.
    pub(crate) unsafe fn record_compute_in_batch(
        &self,
        pipeline: vk::Pipeline,
        set: vk::DescriptorSet,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer, bool, bool, bool),
    ) -> Result<bool, GpuError> {
        if !DEFERRABLE.get() {
            return Ok(false);
        }
        if let Some(step) = AHEAD.get()
            && current_predicate().is_none()
        {
            let Some(cmd) = (unsafe { self.ahead_cmd(step)? }) else {
                return Ok(false);
            };
            record(&self.device, cmd, false, true, false);
            self.count_ahead(true);
            return Ok(true);
        }
        self.end_ahead(AheadEnd::Work);
        let me = self.id();
        let needs_flush = BATCH.with(|b| {
            b.borrow()
                .as_ref()
                .is_some_and(|p| p.runner == me && p.ops >= max_batch_ops())
        });
        if needs_flush {
            self.send_full_batch()?;
        }
        let existing = BATCH.with(|b| match b.borrow().as_ref() {
            Some(p) if p.runner == me => Some((
                p.open_cmd,
                p.active_rp,
                p.last_compute_bind,
                p.compute_barrier_needed,
                p.title_run,
            )),
            _ => None,
        });
        let Some((open, current_rp, last_bind, barrier_flag, title_run)) = existing else {
            return Ok(false);
        };
        let cmd = match open {
            Some(cmd) => cmd,
            None => {
                let cmd = unsafe { self.take_main_cmd()? };
                if let Err(error) = unsafe {
                    self.device.begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                } {
                    unsafe { self.device.free_command_buffers(self.cmd_pool, &[cmd]) };
                    return Err(error.into());
                }
                BATCH.with(|b| {
                    if let Some(p) = b.borrow_mut().as_mut()
                        && p.runner == me
                    {
                        if !p.active {
                            p.active = true;
                            self.open_batches
                                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                        }
                        p.open_cmd = Some(cmd);
                    }
                });
                cmd
            }
        };
        if let Some(prev) = current_rp {
            unsafe { self.end_active_render_pass(cmd, &prev) };
        }
        let already_bound = open.is_some() && last_bind == Some((pipeline, set));
        let prev_was_compute = open.is_some() && last_bind.is_some();
        let title = TITLE.get() && title_dispatches_beside();
        let forced = force_compute_barriers() && !skip_compute_barriers() && !BESIDE.get();
        // Asked whatever the title's own waits: those say `barrier_flag`.
        let unasked = title && !barrier_flag && prev_was_compute && {
            let found = IMAGES.with_borrow(|(program, reads, _)| {
                BATCH.with(|b| {
                    let b = b.borrow();
                    let p = b.as_ref()?;
                    Some((unwaited_writer(&p.run_writes, reads)?, *program))
                })
            });
            if let Some((write, reader)) = found {
                note_unasked(write, reader);
            }
            found.is_some()
        };
        let need_barrier = waits(
            prev_was_compute,
            barrier_flag || unasked,
            forced,
            title.then_some(title_run),
        );
        if need_barrier {
            count_wait(if TITLE.get() {
                Wait::TitleDispatch
            } else {
                Wait::OwnDispatch
            });
        }
        let cond = current_predicate().zip(self.ext_conditional_rendering.as_ref());
        if let Some((pred, cr)) = cond {
            let flags = if pred.inverted {
                vk::ConditionalRenderingFlagsEXT::INVERTED
            } else {
                vk::ConditionalRenderingFlagsEXT::empty()
            };
            let info = vk::ConditionalRenderingBeginInfoEXT::default()
                .buffer(pred.buffer)
                .offset(pred.offset)
                .flags(flags);
            unsafe {
                self.predicate_barrier(cmd);
                (cr.fp().cmd_begin_conditional_rendering_ext)(cmd, &info);
            }
        }
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                // SAFETY: `cmd` is this batch's, recording.
                unsafe { crate::gpu_times::mark(&self.device, &mut p.stamps, cmd, false) };
            }
        });
        record(
            &self.device,
            cmd,
            already_bound,
            prev_was_compute,
            need_barrier,
        );
        if let Some((_, cr)) = cond {
            unsafe { (cr.fp().cmd_end_conditional_rendering_ext)(cmd) };
        }
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                p.active_rp = None;
                p.ops += 1;
                p.last_transfer = false;
                p.last_compute_bind = Some((pipeline, set));
                p.last_gfx_bind = None;
                p.last_gfx_state = None;
                p.needs_host_barrier = true;
                p.compute_barrier_needed = false;
                p.title_run = match title {
                    false => 0,
                    true if need_barrier => 1,
                    true => title_run + 1,
                };
                if need_barrier || !title {
                    p.run_writes.clear();
                }
                if title {
                    IMAGES.with_borrow(|(program, _, writes)| {
                        p.run_writes.extend(writes.iter().map(|&w| (w, *program)));
                    });
                }
            }
        });
        #[cfg(test)]
        TEST_COUNTS.with(|c| {
            let (submitted, deferred) = c.get();
            c.set((submitted, deferred + 1));
        });
        DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(true)
    }

    /// The pending command buffers and what they use, leaving the batch
    /// open and empty.
    pub(crate) fn take_pending(&self) -> Option<Pending> {
        let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.end_ahead(AheadEnd::Submit);
        let me = self.id();
        BATCH.with(|b| match b.borrow_mut().as_mut() {
            Some(p) if p.runner == me && (!p.cmds.is_empty() || p.open_cmd.is_some()) => {
                if let Some(cmd) = p.open_cmd.take() {
                    if let Some(rp) = p.active_rp.take() {
                        unsafe { self.end_active_render_pass(cmd, &rp) };
                    }
                    if p.needs_host_barrier {
                        let host_read = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                            .dst_stage_mask(
                                vk::PipelineStageFlags2::HOST
                                    | vk::PipelineStageFlags2::ALL_COMMANDS,
                            )
                            .dst_access_mask(
                                vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ,
                            )];
                        unsafe {
                            self.device.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().memory_barriers(&host_read),
                            );
                        }
                    }
                    // SAFETY: `cmd` was begun on this thread and is now sealed for submission.
                    // SAFETY: the batch's open buffer, still recording.
                    unsafe { crate::gpu_times::mark(&self.device, &mut p.stamps, cmd, true) };
                    let _ = unsafe { self.device.end_command_buffer(cmd) };
                    p.cmds.push(cmd);
                }
                let taken = std::mem::replace(p, Pending::new(me));
                if taken.active {
                    self.open_batches
                        .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                }
                Some(taken)
            }
            _ => None,
        })
    }

    /// Keeps something a pending submission may use until it is done.
    /// Gives it back when nothing is pending on this thread.
    fn keep_while_pending<T>(
        &self,
        item: T,
        slot: impl FnOnce(&mut Pending) -> &mut Vec<T>,
    ) -> Option<T> {
        let me = self.id();
        BATCH.with(|b| match b.borrow_mut().as_mut() {
            Some(p) if p.runner == me && (!p.cmds.is_empty() || p.open_cmd.is_some()) => {
                slot(p).push(item);
                None
            }
            _ => Some(item),
        })
    }

    /// [`Self::keep_while_pending`], and with no batch open, while submitted
    /// ones still run: with the newest of them, the last that can use `item`
    /// (an image went at once, under the work reading it).
    fn keep_while_used<T>(&self, item: T, slot: impl Fn(&mut Pending) -> &mut Vec<T>) -> Option<T> {
        let item = self.keep_while_pending(item, &slot)?;
        if self.has_in_flight() {
            let mut q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(last) = q.back_mut() {
                slot(&mut last.pending).push(item);
                return None;
            }
        }
        Some(item)
    }

    pub(crate) fn keep_set_while_pending(
        &self,
        set: vk::DescriptorSet,
    ) -> Option<vk::DescriptorSet> {
        self.keep_while_pending(set, |p| &mut p.sets)
    }

    pub(crate) fn keep_buffer_while_pending(&self, buf: BdaBuffer) -> Option<BdaBuffer> {
        self.keep_while_pending(buf, |p| &mut p.buffers)
    }

    pub(crate) fn keep_piece_while_pending(
        &self,
        piece: crate::upload_arena::Piece,
    ) -> Option<crate::upload_arena::Piece> {
        self.keep_while_pending(piece, |p| &mut p.pieces)
    }

    pub(crate) fn keep_image_while_pending(&self, img: GpuImage) -> Option<GpuImage> {
        let img = self.keep_while_used(img, |p| &mut p.images)?;
        self.bury(crate::bury::Grave::Image(Box::new(img)));
        None
    }

    pub(crate) fn keep_sampler_while_pending(&self, sampler: vk::Sampler) -> Option<vk::Sampler> {
        let s = self.keep_while_used(sampler, |p| &mut p.samplers)?;
        self.bury(crate::bury::Grave::Sampler(s));
        None
    }

    /// Frees what a completed (or failed) batch held; its command buffers
    /// are freed by the next holder of the pool lock.
    pub(crate) fn release_pending(&self, mut p: Pending) {
        if let Some(stamps) = p.stamps.take() {
            crate::gpu_times::land(
                &self.device,
                stamps,
                self.timestamp_period,
                self.timestamp_bits,
            );
        }
        // SAFETY: the submission using these descriptor acquisitions is complete.
        unsafe { self.free_completed_image_sets(&p.sets) };
        for buf in p.buffers {
            if buf.is_host_staging() && buf.size <= Self::MAX_POOLED_SIZE {
                self.pool_idle_buffer(buf);
            } else {
                self.bury(crate::bury::Grave::Buffer(buf));
            }
        }
        for piece in p.pieces {
            self.release_piece(piece);
        }
        for img in p.images {
            // Destroyed for good: asked again, the batch being recorded by
            // now (which cannot use it) took it over, and so did the next.
            self.destroy_image_now(img);
        }
        for sampler in p.samplers {
            self.destroy_sampler_now(sampler);
        }
        self.retired_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(p.cmds);
    }

    /// Reuses completed primary command buffers from the main pool. The pool
    /// permits individual reset; beginning an executable buffer resets it.
    ///
    /// # Safety
    /// The caller holds `cmd_pool_lock`.
    pub(crate) unsafe fn take_main_cmd(&self) -> Result<vk::CommandBuffer, vk::Result> {
        // A batch flushed without holding the pool lock can retire more than
        // the cache limit; trim it once the next recorder owns the lock.
        unsafe { self.trim_retired_cmds() };
        if let Some(cmd) = self
            .retired_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
        {
            return Ok(cmd);
        }
        unsafe {
            Ok(self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0])
        }
    }

    /// Keep a bounded cache of completed command buffers; free any excess.
    /// The caller holds `cmd_pool_lock`.
    pub(crate) unsafe fn trim_retired_cmds(&self) {
        const MAX_IDLE: usize = 512;
        let excess = {
            let mut cmds = self.retired_cmds.lock().unwrap_or_else(|e| e.into_inner());
            if cmds.len() <= MAX_IDLE {
                return;
            }
            cmds.split_off(MAX_IDLE)
        };
        unsafe { self.device.free_command_buffers(self.cmd_pool, &excess) };
    }

    /// Submits what this thread's batch holds and waits for it (and any
    /// earlier async in-flight batches).
    pub fn flush_batch(&self) -> Result<(), GpuError> {
        if !self.batch_pending() {
            return self.wait_in_flight();
        }
        // SAFETY: an empty list of the caller's own; the pending ones go first.
        crate::submit_sites::timed(|| unsafe { self.submit_buffers_and_wait(&[], None) })
    }

    /// A mark for "everything submitted so far": every submission made
    /// before this call has an id below it.
    pub fn submission_mark(&self) -> u64 {
        self.next_submission_id
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Every submission numbered below this has finished.
    pub fn finished_submissions(&self) -> u64 {
        self.finished_below()
    }

    /// Minimum gap between unsuccessful non-blocking fence reap polls in
    /// [`Self::submissions_done_before`].
    const REAP_POLL_INTERVAL_NS: u64 = 100_000;

    fn reap_clock_ns() -> u64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_nanos() as u64
    }

    /// Whether every async batch submitted before `mark`
    /// ([`Self::submission_mark`]) has finished on the GPU, without waiting.
    /// Batches submitted and waited for at once are finished when their
    /// call returns.
    pub fn submissions_done_before(&self, mark: u64) -> bool {
        if self.finished_below() >= mark {
            return true;
        }
        if !self.has_in_flight() {
            return self.finished_below() >= mark;
        }
        self.reap_completed_async_batches_throttled();
        // Not by the list of batches: one another thread waits for has left
        // it and still runs.
        self.finished_below() >= mark
    }

    /// Waits until every async batch submitted before `mark` has finished,
    /// oldest first, and no other: a scratch ring that needs its oldest
    /// arena back waits for that arena's work only, where `flush_batch`
    /// emptied the whole queue (run G57: 14.5% of the replay thread waiting
    /// in `mesh_scratch` <- `flush_batch` <- `wait_in_flight`).
    /// Waits for `b` to finish on the GPU (via timeline semaphore when
    /// `b.fence` is null, else binary fence) and recycles/destroys `b.fence`
    /// when non-null.
    unsafe fn wait_and_recycle_batch_sync(&self, b: &AsyncBatch) -> Result<(), vk::Result> {
        if b.fence == vk::Fence::null() {
            if let Some((sem, _)) = &self.batch_timeline
                && b.timeline_value != 0
            {
                return unsafe { self.wait_timeline_sliced(*sem, b.timeline_value) };
            }
            return Ok(());
        }
        let wait = unsafe { self.wait_fence_sliced(b.fence) };
        if wait.is_ok() && unsafe { self.device.reset_fences(&[b.fence]) }.is_ok() {
            self.idle_fences
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(b.fence);
        } else {
            unsafe { self.device.destroy_fence(b.fence, None) };
        }
        wait
    }

    pub fn wait_submissions_before(&self, mark: u64) -> Result<(), GpuError> {
        // Fast path: when timeline batching is active, wait once for the highest
        // timeline value below `mark` instead of looping over N binary fences.
        if let Some((sem, _)) = &self.batch_timeline {
            let max_val = {
                let q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
                let mut hi = 0u64;
                for b in q.iter() {
                    if b.submission_id >= mark {
                        break;
                    }
                    if b.timeline_value != 0 {
                        hi = hi.max(b.timeline_value);
                    }
                }
                hi
            };
            if max_val != 0 {
                let wait = unsafe { self.wait_timeline_sliced(*sem, max_val) };
                if let Err(e) = wait {
                    return Err(e.into());
                }
                self.reap_completed_async_batches();
            }
        }
        loop {
            let oldest = {
                let mut q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
                match q.front() {
                    Some(b) if b.submission_id < mark => q.pop_front(),
                    _ => None,
                }
            };
            let Some(b) = oldest else {
                self.others_done_below(mark);
                return Ok(());
            };
            let wait = unsafe { self.wait_and_recycle_batch_sync(&b) };
            self.finish_in_flight_submission(b.submission_id);
            // Not before: until here it runs.
            self.async_in_flight_count
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            ASYNC_IN_FLIGHT_ALL.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            self.release_pending(b.pending);
            wait?;
        }
    }

    /// Waits for what other threads took out of the list to wait for, and it
    /// still runs.
    fn others_done_below(&self, mark: u64) {
        let start = std::time::Instant::now();
        while self.finished_below() < mark && !self.is_device_lost() {
            if start.elapsed() > std::time::Duration::from_secs(10) {
                eprintln!("[strata-gpu] work another thread waits for has not ended in 10 s");
                return;
            }
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }

    /// Whether any asynchronously submitted batches are currently in flight.
    pub fn has_in_flight(&self) -> bool {
        self.async_in_flight_count
            .load(std::sync::atomic::Ordering::Acquire)
            != 0
    }

    /// Non-blocking reap throttled so repeated negative `submissions_done_before`
    /// checks do not hammer `vkGetFenceStatus`.
    pub(crate) fn reap_completed_async_batches_throttled(&self) {
        if !self.has_in_flight() {
            return;
        }
        let now = Self::reap_clock_ns().max(1);
        let last = self.reap_poll_ns.load(std::sync::atomic::Ordering::Relaxed);
        if last != 0 && now.saturating_sub(last) < Self::REAP_POLL_INTERVAL_NS {
            return;
        }
        if self.reap_completed_async_batches_inner() {
            self.reap_poll_ns
                .store(0, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.reap_poll_ns
                .store(now, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Non-blocking reap of any completed async batches from the front of the queue.
    pub(crate) fn reap_completed_async_batches(&self) {
        if !self.has_in_flight() {
            return;
        }
        self.reap_completed_async_batches_inner();
    }

    fn reap_completed_async_batches_inner(&self) -> bool {
        let mut reaped = false;
        let timeline_done = self
            .batch_timeline
            .as_ref()
            .and_then(|(sem, _)| unsafe { self.device.get_semaphore_counter_value(*sem) }.ok());
        loop {
            // Looked at and taken under one lock: between two, another thread
            // took the finished batch, and this one the next, its command
            // buffers recorded anew while the card ran them.
            let batch = {
                let mut q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
                let done = q.front().is_some_and(|b| {
                    if let Some(done_val) = timeline_done
                        && b.timeline_value != 0
                    {
                        b.timeline_value <= done_val
                    } else {
                        unsafe { self.device.get_fence_status(b.fence) }.unwrap_or(false)
                    }
                });
                if !done {
                    return reaped;
                }
                q.pop_front()
            };
            if let Some(b) = batch {
                reaped = true;
                self.async_in_flight_count
                    .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                ASYNC_IN_FLIGHT_ALL.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                self.finish_in_flight_submission(b.submission_id);
                if b.fence != vk::Fence::null() {
                    if unsafe { self.device.reset_fences(&[b.fence]) }.is_ok() {
                        self.idle_fences
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(b.fence);
                    } else {
                        unsafe { self.device.destroy_fence(b.fence, None) };
                    }
                }
                self.release_pending(b.pending);
            }
        }
    }

    /// Record coalesced Synchronization2 barriers inline into the currently
    /// open batch command buffer, ending any active dynamic render pass first.
    /// Returns `Ok(true)` if recorded inline, or `Ok(false)` if no command
    /// buffer is currently open for this runner.
    pub(crate) fn record_barriers_in_batch(
        &self,
        coalescer: &mut crate::barriers::BarrierCoalescer,
    ) -> Result<bool, GpuError> {
        let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.end_ahead(AheadEnd::Work);
        let me = self.id();
        let open = BATCH.with(|b| match b.borrow().as_ref() {
            Some(p) if p.runner == me => p.open_cmd.map(|cmd| (cmd, p.active_rp)),
            _ => None,
        });
        let Some((cmd, current_rp)) = open else {
            return Ok(false);
        };
        if let Some(prev) = current_rp {
            unsafe { self.end_active_render_pass(cmd, &prev) };
        }
        unsafe {
            coalescer.flush(&self.device, cmd);
        }
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                p.active_rp = None;
                p.last_transfer = false;
            }
        });
        Ok(true)
    }

    /// Submits a batch that has reached its size.
    fn send_full_batch(&self) -> Result<(), GpuError> {
        FULL_BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.flush_batch_async()
    }

    /// Submits what this thread's batch holds asynchronously without blocking
    /// the CPU, allowing CPU recording of the next command list to overlap GPU
    /// execution. Caps in-flight batches at 16 to bound memory and stay under
    /// Windows WDDM 2-second TDR limits.
    pub fn flush_batch_async(&self) -> Result<(), GpuError> {
        let max_in_flight = max_in_flight_batches();
        const SUBMIT_TRIES: u32 = 8;
        let out_of_memory = |r: Result<(), vk::Result>| {
            matches!(
                r,
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY)
            )
        };
        self.reap_completed_async_batches();
        self.unbury(false);
        let _sending = self.sending();
        let ops = self.pending_ops();
        let Some(mut pending) = self.take_pending() else {
            return Ok(());
        };
        if pending.cmds.is_empty() {
            self.release_pending(pending);
            return Ok(());
        }
        if let Some((cmd, list)) = self.card_back_tail(ops, Some(&mut pending.stamps)) {
            pending.cmds.push(cmd);
            pending.buffers.push(list);
        }
        while self
            .async_in_flight_count
            .load(std::sync::atomic::Ordering::Acquire)
            >= max_in_flight
        {
            let oldest = {
                let mut q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
                q.pop_front()
            };
            let Some(b) = oldest else {
                break;
            };
            let wait = unsafe { self.wait_and_recycle_batch_sync(&b) };
            self.finish_in_flight_submission(b.submission_id);
            // Not before: until here it runs.
            self.async_in_flight_count
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            ASYNC_IN_FLIGHT_ALL.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            self.release_pending(b.pending);
            if let Err(e) = wait {
                self.release_pending(pending);
                return Err(e.into());
            }
        }
        if self.is_device_lost() {
            self.release_pending(pending);
            return Err(vk::Result::ERROR_DEVICE_LOST.into());
        }
        // When timeline batching is active, pass `vk::Fence::null()` to
        // `vkQueueSubmit2` so we never race `vkResetFences` against a
        // timeline semaphore becoming visible before the binary fence signals
        // (`VUID-vkResetFences-pFences-01123`).
        let fence = if self.batch_timeline.is_some() {
            vk::Fence::null()
        } else {
            let cached = self
                .idle_fences
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop();
            match cached {
                Some(f) => f,
                None => unsafe {
                    self.device
                        .create_fence(&vk::FenceCreateInfo::default(), None)?
                },
            }
        };
        let submission_id = self.begin_submission(pending.cmds.len());
        note_sent(submission_id);
        let mut cmd_infos_stack = [vk::CommandBufferSubmitInfo::default(); 8];
        let mut cmd_infos_heap = Vec::new();
        let cmd_infos: &[vk::CommandBufferSubmitInfo<'_>] = if pending.cmds.len() <= 8 {
            for (dst, &cb) in cmd_infos_stack.iter_mut().zip(&pending.cmds) {
                *dst = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
            }
            &cmd_infos_stack[..pending.cmds.len()]
        } else {
            cmd_infos_heap.extend(
                pending
                    .cmds
                    .iter()
                    .map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb)),
            );
            &cmd_infos_heap
        };
        let cmd_count = pending.cmds.len();
        let mut pending_opt = Some(pending);
        let mut send = || -> Result<(), vk::Result> {
            let _queue = self.lock_queue();
            let pending_ref = pending_opt.as_ref().expect("pending present before ok");
            // Allocate the timeline value strictly inside `lock_queue()` and
            // advance the counter + push `AsyncBatch` ONLY on `Ok(())`, so
            // concurrent threads can never signal timeline values out of order
            // (`VUID-vkQueueSubmit2-value-03877`) or leak unsignaled values.
            let timeline_val = self.batch_timeline.as_ref().map(|(sem, counter)| {
                (*sem, counter.load(std::sync::atomic::Ordering::Acquire) + 1)
            });
            let signal_infos = timeline_val.map(|(sem, val)| {
                [vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem)
                    .value(val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)]
            });
            let mut submit_info = vk::SubmitInfo2::default().command_buffer_infos(cmd_infos);
            if let Some(ref sigs) = signal_infos {
                submit_info = submit_info.signal_semaphore_infos(sigs);
            }
            let submit = [submit_info];
            crate::pipeline_refused::work::sent(
                pending_ref.cmds.iter().map(|&c| vk::Handle::as_raw(c)),
            );
            let r = unsafe { self.device.queue_submit2(self.queue, &submit, fence) };
            if r.is_ok() {
                if let (Some((_, counter)), Some((_, val))) = (&self.batch_timeline, timeline_val) {
                    counter.store(val, std::sync::atomic::Ordering::Release);
                }
                let p = pending_opt.take().expect("pending present");
                self.async_batches
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push_back(AsyncBatch {
                        fence,
                        submission_id,
                        timeline_value: timeline_val.map_or(0, |(_, v)| v),
                        pending: p,
                    });
                self.async_in_flight_count
                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                ASYNC_IN_FLIGHT_ALL.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            }
            r
        };
        let mut submitted = send();
        // Refused for want of memory, the batch and the queue are as they
        // were: sent again once the work before it is done and unused memory
        // is given back. Dropped instead, its frame was lost and whatever it
        // set up for later ones with it (run G263, 60,000 errors a quarter
        // minute from the first refusal on).
        for tries in 0..SUBMIT_TRIES {
            if !out_of_memory(submitted) {
                break;
            }
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
                eprintln!(
                    "[strata-gpu] submission of {cmd_count} command buffers refused for want of memory (try {tries}): {}; live allocations {}",
                    crate::compilemem::heap_budget_note(),
                    crate::memcount::live().0,
                );
            }
            if let Err(e) = self.wait_submissions_before(submission_id) {
                eprintln!("[strata-gpu] waiting for the work before it: {e}");
            }
            if tries == 1
                && let Some(on_oom) = crate::runner::ON_SUBMIT_OOM.get()
            {
                on_oom();
            }
            self.emergency_reclaim();
            if tries != 0 {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            submitted = send();
        }
        if let Err(e) = submitted {
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.log_device_fault();
            }
            self.finish_in_flight_submission(submission_id);
            if fence != vk::Fence::null() {
                unsafe { self.device.destroy_fence(fence, None) };
            }
            if let Some(p) = pending_opt {
                self.release_pending(p);
            }
            return Err(e.into());
        }
        note_submission();
        Ok(())
    }

    /// Waits for all asynchronously submitted batches to complete and releases
    /// their held resources.
    pub fn wait_in_flight(&self) -> Result<(), GpuError> {
        let mark = self.submission_mark();
        let mut first_err: Option<GpuError> = None;
        loop {
            let next = {
                let mut q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
                q.pop_front()
            };
            let Some(b) = next else {
                break;
            };
            let wait = unsafe { self.wait_and_recycle_batch_sync(&b) };
            self.finish_in_flight_submission(b.submission_id);
            // Not before: until here it runs.
            self.async_in_flight_count
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            ASYNC_IN_FLIGHT_ALL.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            self.release_pending(b.pending);
            if let Err(e) = wait {
                first_err.get_or_insert_with(|| e.into());
            }
        }
        self.others_done_below(mark);
        self.unbury(false);
        first_err.map_or(Ok(()), Err)
    }

    /// Whether this thread holds deferred work for this runner.
    pub fn batch_pending(&self) -> bool {
        let me = self.id();
        BATCH.with(|b| {
            b.borrow()
                .as_ref()
                .is_some_and(|p| p.runner == me && (!p.cmds.is_empty() || p.open_cmd.is_some()))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_words() -> Vec<u32> {
        strata_runtime_shaders::SCATTER_UPLOAD_SPV
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    }

    /// Dispatch `i` fills the first `n - i` dwords with `i`: the result shows
    /// whether the dispatches ran in order.
    fn run_fills(runner: &ComputeRunner, dst: u64, n: u32, k: u32, batched: bool) {
        let words = fill_words();
        let _batch = batched.then(|| runner.open_batch_always());
        for i in 0..k {
            let mut pc = Vec::with_capacity(32);
            pc.extend_from_slice(&dst.to_le_bytes());
            pc.extend_from_slice(&0u64.to_le_bytes());
            for v in [n - i, 1, i, 0] {
                pc.extend_from_slice(&v.to_le_bytes());
            }
            // A buffer freed while the batch may still use it is kept.
            let scratch = runner.alloc_bda_buffer(256).unwrap();
            runner
                .deferrable(|| runner.dispatch_spirv(&words, &pc, [(n - i).div_ceil(64), 1, 1]))
                .unwrap();
            runner.mark_compute_barrier_needed();
            runner.free_bda_buffer(scratch);
        }
    }

    /// An image let go with no batch open, while one that may read it still
    /// runs, goes with that batch; and it goes then, not to the batch opened
    /// next.
    #[test]
    fn an_image_lives_as_long_as_the_batches_in_flight() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let words = fill_words();
        let hash = crate::runner::spirv_hash(&words);
        let n: u32 = 64 * 65_535;
        let out = runner.alloc_bda_buffer(u64::from(n) * 4).unwrap();
        let mut pc = Vec::with_capacity(32);
        pc.extend_from_slice(&out.bda.to_le_bytes());
        pc.extend_from_slice(&0u64.to_le_bytes());
        for v in [n, 1, 7, 0] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        let fill = || {
            runner
                .deferrable(|| {
                    runner.dispatch_internal_spirv_hashed(hash, &words, &pc, [65_535, 1, 1])
                })
                .unwrap();
        };
        let image = runner
            .create_image(&crate::images::ImageSpec {
                format: vk::Format::R8G8B8A8_UNORM,
                width: 4,
                height: 4,
                shape: crate::images::ImageShape::D2 { layers: 1 },
                mips: 1,
                storage: false,
                components: vk::ComponentMapping::default(),
            })
            .unwrap();
        let _batch = runner.open_batch_always();
        for _ in 0..32 {
            fill();
        }
        runner.flush_batch_async().unwrap();
        assert!(!runner.batch_pending() && runner.has_in_flight());
        runner.destroy_image(image);
        let kept = |runner: &ComputeRunner| -> usize {
            let q = runner.async_batches.lock().unwrap();
            q.iter().map(|b| b.pending.images.len()).sum()
        };
        assert_eq!(kept(&runner), 1, "kept by the batch in flight");
        // The next batch is open when that one's work is done.
        fill();
        runner.wait_in_flight().unwrap();
        assert_eq!(kept(&runner), 0);
        runner.flush_batch_async().unwrap();
        assert_eq!(kept(&runner), 0, "not handed on to the next batch");
        runner.flush_batch().unwrap();
        runner.wait_in_flight().unwrap();
        runner.free_bda_buffer(out);
    }

    /// Two threads asking what is done while a third submits, as the fence
    /// completer beside the replay thread: "done" means the card wrote it.
    /// (One of them took a batch still running, and its command buffers were
    /// recorded anew.)
    #[test]
    fn done_is_done_whoever_asks() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let words = fill_words();
        let hash = crate::runner::spirv_hash(&words);
        const ROUNDS: usize = 400;
        const N: u32 = 32 * 1024;
        let mut out = runner
            .alloc_bda_buffer(ROUNDS as u64 * u64::from(N) * 4)
            .unwrap();
        unsafe { out.as_mut_slice::<u32>(ROUNDS * N as usize) }.fill(0);
        let base = out.ptr as usize;
        let marks: Vec<std::sync::atomic::AtomicU64> = (0..ROUNDS).map(|_| 0.into()).collect();
        let early = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    for (i, m) in marks.iter().enumerate() {
                        let mark = loop {
                            match m.load(std::sync::atomic::Ordering::Acquire) {
                                0 => std::hint::spin_loop(),
                                m => break m,
                            }
                        };
                        while !runner.submissions_done_before(mark) {
                            std::hint::spin_loop();
                        }
                        let last = (i + 1) * N as usize - 1;
                        // SAFETY: inside the mapping, which outlives the scope.
                        let v = unsafe { (base as *const u32).add(last).read_volatile() };
                        if v == 0 {
                            early.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                });
            }
            for (i, m) in marks.iter().enumerate() {
                {
                    let _batch = runner.open_batch_always();
                    let mut pc = Vec::with_capacity(32);
                    let at = out.bda + i as u64 * u64::from(N) * 4;
                    pc.extend_from_slice(&at.to_le_bytes());
                    pc.extend_from_slice(&0u64.to_le_bytes());
                    for v in [N, 1, 7, 0] {
                        pc.extend_from_slice(&v.to_le_bytes());
                    }
                    runner
                        .deferrable(|| {
                            runner.dispatch_internal_spirv_hashed(
                                hash,
                                &words,
                                &pc,
                                [N.div_ceil(64), 1, 1],
                            )
                        })
                        .unwrap();
                }
                m.store(
                    runner.submission_mark(),
                    std::sync::atomic::Ordering::Release,
                );
            }
        });
        runner.wait_in_flight().unwrap();
        assert_eq!(early.into_inner(), 0, "said done before it was");
        runner.free_bda_buffer(out);
    }

    #[test]
    fn work_ahead_of_draws_runs_in_its_steps_and_ends_at_other_work() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let words = fill_words();
        let hash = crate::runner::spirv_hash(&words);
        let out = runner.alloc_bda_buffer(4096).unwrap();
        let fill = |step: Option<Ahead>, n: u32, value: u32| {
            let mut pc = Vec::with_capacity(32);
            pc.extend_from_slice(&out.bda.to_le_bytes());
            pc.extend_from_slice(&0u64.to_le_bytes());
            for v in [n, 1, value, 0] {
                pc.extend_from_slice(&v.to_le_bytes());
            }
            runner.ahead(step, || {
                runner
                    .deferrable(|| {
                        runner.dispatch_internal_spirv_hashed(
                            hash,
                            &words,
                            &pc,
                            [n.div_ceil(64), 1, 1],
                        )
                    })
                    .unwrap();
                // Within a group this asks for nothing more.
                runner.mark_compute_barrier_needed();
            });
        };
        runner.select_ahead(true);
        let _batch = runner.open_batch_always();
        fill(None, 64, 1);
        fill(Some(Ahead::Gather), 6, 7);
        fill(Some(Ahead::Select), 8, 6);
        // Recorded the wrong way round: the steps set the order.
        fill(Some(Ahead::Expand), 16, 3);
        fill(Some(Ahead::Arguments), 32, 2);
        // Other work ends the group and comes after it.
        fill(None, 4, 4);
        // So the next group comes after that work again.
        fill(Some(Ahead::Arguments), 1, 5);
        runner.flush_batch().unwrap();
        let got = unsafe { out.as_slice::<u32>(64) };
        let want: Vec<u32> = (0..64)
            .map(|i| match i {
                0 => 5,
                1..4 => 4,
                4..6 => 7,
                6..8 => 6,
                8..16 => 3,
                16..32 => 2,
                _ => 1,
            })
            .collect();
        assert_eq!(got, &want[..]);
        assert!(!runner.batch_pending());
        drop(_batch);
        runner.free_bda_buffer(out);
    }

    /// What indirect passes with nothing to do cost, as the expansions of mesh
    /// draws the title culled to nothing.
    #[test]
    #[ignore = "a measurement"]
    fn cost_of_empty_indirect_passes() {
        const N: u32 = 1900;
        let runner = ComputeRunner::new().unwrap();
        let args = runner.alloc_vram_bda_buffer(4096 * 36, &[]).unwrap();
        runner.fill_buffer(args.buffer, 0, 4096 * 36, 0).unwrap();
        runner.flush_batch().unwrap();
        let words: Vec<u32> = strata_runtime_shaders::CARD_BACK_SPV
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        for (what, passes, group) in [
            ("nothing", 0, N),
            ("in one group", N, N),
            ("in groups of 26", N, 26),
        ] {
            let mut best = [f64::MAX; 2];
            for _ in 0..8 {
                let start = std::time::Instant::now();
                let batch = runner.open_batch_always();
                runner.fill_buffer(args.buffer, 0, 4, 0).unwrap();
                for i in 0..passes {
                    if i % group == 0 {
                        runner.mark_compute_barrier_needed();
                    }
                    runner.ahead(Some(Ahead::Expand), || {
                        runner.deferrable(|| {
                            runner
                                .dispatch_spirv_indirect_bound(
                                    0x5150,
                                    &words,
                                    &[0u8; 16],
                                    &Default::default(),
                                    args.buffer,
                                    u64::from(i) * 36,
                                    1,
                                    36,
                                )
                                .unwrap()
                        })
                    });
                }
                let recorded = start.elapsed();
                drop(batch);
                runner.flush_batch().unwrap();
                runner.wait_in_flight().unwrap();
                let all = start.elapsed();
                for (b, t) in best.iter_mut().zip([recorded, all - recorded]) {
                    *b = b.min(t.as_secs_f64() * 1000.0);
                }
            }
            eprintln!(
                "{passes} empty indirect passes {what}: recorded in {:.2} ms, run in {:.2} ms",
                best[0], best[1]
            );
        }
        runner.free_bda_buffer(args);
    }

    #[test]
    fn copies_clash_only_where_one_writes_what_the_other_touches() {
        let t = |b: u64, at, len, write| Touch {
            buffer: ash::vk::Handle::from_raw(b),
            at,
            len,
            write,
        };
        assert!(t(1, 0, 8, true).clashes(&t(1, 4, 8, false)));
        assert!(t(1, 4, 8, false).clashes(&t(1, 0, 8, true)));
        assert!(t(1, 0, 8, true).clashes(&t(1, 0, 8, true)));
        assert!(t(1, 0, u64::MAX, true).clashes(&t(1, 4096, 4, true)));
        assert!(!t(1, 0, 8, false).clashes(&t(1, 0, 8, false)));
        assert!(!t(1, 0, 8, true).clashes(&t(1, 8, 8, true)));
        assert!(!t(1, 0, 8, true).clashes(&t(2, 0, 8, true)));
    }

    /// The order of copies that touch the same memory holds within a group,
    /// others share its wait, and groups do not run into each other.
    #[test]
    fn grouped_copies_wait_where_they_must() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        const N: u64 = 1 << 20;
        let a = runner.alloc_bda_buffer(N).unwrap();
        let b = runner.alloc_bda_buffer(N).unwrap();
        let c = runner.alloc_bda_buffer(N).unwrap();
        let joined = || TEST_JOINED.get();
        let batch = runner.open_batch_always();
        let fill = |buffer, at, len, v| {
            runner
                .deferrable(|| runner.fill_buffer(buffer, at, len, v))
                .unwrap();
        };
        let copy = |from, to, at_from, at_to, len| {
            runner
                .deferrable(|| runner.copy_buffer_regions(from, to, &[(at_from, at_to, len)]))
                .unwrap();
        };
        // Outside a group, each waits.
        let before = joined();
        fill(a.buffer, 0, N, 1);
        fill(b.buffer, 0, N, 0);
        assert_eq!(joined(), before);
        // Apart, one wait: fills of two buffers and two halves of one.
        runner.copies_together(|| {
            fill(a.buffer, 0, N / 2, 2);
            fill(a.buffer, N / 2, N / 2, 3);
            fill(c.buffer, 0, N, 4);
        });
        assert_eq!(joined(), before + 2);
        // Read after write, write after read and write after write wait.
        let before = joined();
        runner.copies_together(|| {
            fill(a.buffer, 0, N, 5);
            copy(a.buffer, b.buffer, 0, 0, N);
            fill(a.buffer, 0, N, 6);
            fill(a.buffer, 0, N, 7);
            copy(a.buffer, c.buffer, 0, 0, N);
        });
        assert_eq!(joined(), before);
        // A group after a group starts with a wait, however far apart.
        runner.copies_together(|| fill(c.buffer, 0, 4, 8));
        assert_eq!(joined(), before);
        runner.flush_batch().unwrap();
        drop(batch);
        let words =
            |x: &crate::runner::BdaBuffer| unsafe { x.as_slice::<u32>((N / 4) as usize).to_vec() };
        assert!(words(&a).iter().all(|&w| w == 7));
        assert!(words(&b).iter().all(|&w| w == 5));
        let c_words = words(&c);
        assert_eq!(c_words[0], 8);
        assert!(c_words[1..].iter().all(|&w| w == 7));
        for x in [a, b, c] {
            runner.free_bda_buffer(x);
        }
    }

    #[test]
    fn a_title_dispatch_waits_only_where_it_must() {
        use super::{max_dispatches_beside, waits};
        // After the title's own, no wait; one asked for still goes in.
        assert!(!waits(true, false, true, Some(1)));
        assert!(waits(true, true, true, Some(1)));
        // After a copy or a draw, after Strata's own dispatch, at the bound.
        assert!(waits(false, false, true, Some(1)));
        assert!(waits(true, false, true, Some(0)));
        assert!(waits(true, false, true, Some(max_dispatches_beside())));
        // Strata's own dispatch waits as before.
        assert!(waits(true, false, true, None));
    }

    #[test]
    fn a_dispatch_waits_for_the_image_it_reads() {
        use super::unwaited_writer;
        let run = [(0x1139_ee00, 7), (0x1106_2d00, 8)];
        assert_eq!(unwaited_writer(&run, &[0x10, 0x1106_2d00]), Some(run[1]));
        assert_eq!(unwaited_writer(&run, &[0x10]), None);
        assert_eq!(unwaited_writer(&[], &[0x1139_ee00]), None);
    }

    #[test]
    fn batched_dispatches_run_in_order_in_one_submission() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let (n, k) = (4096u32, 200u32);
        let out = runner.alloc_bda_buffer(u64::from(n) * 4).unwrap();
        let expect: Vec<u32> = (0..n).map(|j| (k - 1).min(n - j - 1)).collect();

        let start = std::time::Instant::now();
        run_fills(&runner, out.bda, n, k, false);
        let one_by_one = start.elapsed();
        assert_eq!(unsafe { out.as_slice::<u32>(n as usize) }, &expect[..]);
        unsafe {
            std::ptr::write_bytes(
                out.as_slice::<u32>(n as usize).as_ptr() as *mut u32,
                0xff,
                n as usize,
            )
        };

        let (submissions, deferred) = TEST_COUNTS.get();
        let start = std::time::Instant::now();
        run_fills(&runner, out.bda, n, k, true);
        runner.flush_batch().unwrap();
        let batched = start.elapsed();
        let (submissions_after, deferred_after) = TEST_COUNTS.get();
        assert_eq!(unsafe { out.as_slice::<u32>(n as usize) }, &expect[..]);
        assert_eq!(deferred_after - deferred, u64::from(k));
        // Other tests may submit meanwhile; this batch adds exactly one.
        assert!(submissions_after - submissions >= 1);
        assert!(!runner.batch_pending());
        eprintln!("{k} dispatches: one by one {one_by_one:?}, batched {batched:?}");
        runner.free_bda_buffer(out);
    }

    #[test]
    fn a_waiting_submission_takes_the_batch_with_it() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let n = 256u32;
        let out = runner.alloc_bda_buffer(u64::from(n) * 4).unwrap();
        let words = fill_words();
        let _batch = runner.open_batch_always();
        let mut pc = Vec::with_capacity(32);
        pc.extend_from_slice(&out.bda.to_le_bytes());
        pc.extend_from_slice(&0u64.to_le_bytes());
        for v in [n, 1, 7, 0] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        runner
            .deferrable(|| runner.dispatch_spirv(&words, &pc, [n / 64, 1, 1]))
            .unwrap();
        assert!(runner.batch_pending());
        // Not deferrable: submits the pending dispatch first and waits.
        pc[24..28].copy_from_slice(&9u32.to_le_bytes());
        pc[16..20].copy_from_slice(&1u32.to_le_bytes());
        runner.dispatch_spirv(&words, &pc, [1, 1, 1]).unwrap();
        assert!(!runner.batch_pending());
        let got = unsafe { out.as_slice::<u32>(n as usize) };
        assert_eq!(got[0], 9);
        assert!(got[1..].iter().all(|&v| v == 7));
        drop(_batch);
        runner.free_bda_buffer(out);
    }

    #[test]
    fn submissions_done_before_fast_paths_when_idle_or_finished() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let mark = runner.submission_mark();
        assert!(!runner.has_in_flight());
        assert!(runner.submissions_done_before(mark));
        runner
            .reap_poll_ns
            .store(12345, std::sync::atomic::Ordering::Relaxed);
        runner.reap_completed_async_batches_throttled();
        assert_eq!(
            runner
                .reap_poll_ns
                .load(std::sync::atomic::Ordering::Relaxed),
            12345,
            "throttled reap must skip without touching reap_poll_ns when idle"
        );
    }

    #[test]
    fn max_in_flight_batches_clamps_bounds() {
        assert_eq!(max_in_flight_batches_from(None), 24);
        assert_eq!(max_in_flight_batches_from(Some("1")), 4);
        assert_eq!(max_in_flight_batches_from(Some("128")), 64);
        assert_eq!(max_in_flight_batches_from(Some("32")), 32);
        assert_eq!(max_in_flight_batches_from(Some("invalid")), 24);
    }

    #[test]
    fn timeline_batch_reaps_without_error() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let words = fill_words();
        let out = runner.alloc_bda_buffer(1024).unwrap();
        let mut pc = Vec::with_capacity(32);
        pc.extend_from_slice(&out.bda.to_le_bytes());
        pc.extend_from_slice(&0u64.to_le_bytes());
        for v in [256u32, 1, 42, 0] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        let _batch = runner.open_batch_always();
        runner
            .deferrable(|| runner.dispatch_spirv(&words, &pc, [4, 1, 1]))
            .unwrap();
        let mark = runner.submission_mark() + 1;
        runner.flush_batch_async().unwrap();
        runner.wait_submissions_before(mark).unwrap();
        assert!(!runner.has_in_flight());
        assert_eq!(unsafe { out.as_slice::<u32>(4) }, &[42, 42, 42, 42]);
        drop(_batch);
        runner.free_bda_buffer(out);
    }
}
