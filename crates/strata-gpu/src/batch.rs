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

/// Maximum deferred operations recorded into one open command buffer before
/// auto-flushing, preventing a single `vkQueueSubmit` from exceeding the
/// Windows WDDM 2-second TDR limit on discrete GPUs (especially Polaris/RX 580).
const DEFAULT_MAX_BATCH_OPS: usize = 512;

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
    *FORCE.get_or_init(|| {
        crate::envx::var("STRATA_FORCE_COMPUTE_BARRIERS")
            .ok()
            .is_some_and(|v| v.trim() == "1")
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
    pub(crate) pending: Pending,
}

// SAFETY: `AsyncBatch` is exclusively owned inside `ComputeRunner::async_batches`
// (behind a `Mutex`) and its held Vulkan resources are only freed after its GPU
// fence has signaled.
unsafe impl Send for AsyncBatch {}

/// What a batch holds until its work is done.
pub(crate) struct Pending {
    runner: usize,
    pub(crate) open_cmd: Option<vk::CommandBuffer>,
    ops: usize,
    transfers: usize,
    last_transfer: bool,
    needs_host_barrier: bool,
    compute_barrier_needed: bool,
    pub(crate) active_rp: Option<ActiveRenderPass>,
    pub(crate) last_compute_bind: Option<(vk::Pipeline, vk::DescriptorSet)>,
    pub(crate) last_gfx_bind: Option<(vk::Pipeline, vk::DescriptorSet)>,
    pub(crate) last_gfx_state: Option<LastGfxState>,
    pub(crate) last_index_buffer: Option<(vk::Buffer, u64, vk::IndexType)>,
    pub(crate) last_depth_bounds: Option<[u32; 2]>,
    pub(crate) last_shading_rate: Option<([u32; 2], [u32; 2])>,
    pub(crate) cmds: Vec<vk::CommandBuffer>,
    /// GPU timestamps by label (`STRATA_GPU_TIMES`).
    pub(crate) stamps: Option<crate::gpu_times::Stamps>,
    sets: Vec<vk::DescriptorSet>,
    buffers: Vec<BdaBuffer>,
    images: Vec<GpuImage>,
    samplers: Vec<vk::Sampler>,
}

impl Pending {
    fn new(runner: usize) -> Self {
        Self {
            runner,
            open_cmd: None,
            ops: 0,
            transfers: 0,
            last_transfer: false,
            needs_host_barrier: false,
            compute_barrier_needed: true,
            active_rp: None,
            last_compute_bind: None,
            last_gfx_bind: None,
            last_gfx_state: None,
            last_index_buffer: None,
            last_depth_bounds: None,
            last_shading_rate: None,
            cmds: Vec::new(),
            stamps: None,
            sets: Vec::new(),
            buffers: Vec::new(),
            images: Vec::new(),
            samplers: Vec::new(),
        }
    }
}

thread_local! {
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
            BATCH.with(|b| b.borrow_mut().take());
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
    pub(crate) fn open_batch_always(&self) -> BatchScope<'_> {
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
        let me = self.id();
        let taken = BATCH.with(|b| match b.borrow_mut().as_mut() {
            Some(p) if p.runner == me => {
                p.cmds.push(cmd);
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
        if wait.is_none() && DEFERRABLE.get() {
            let me = self.id();
            let needs_flush = BATCH.with(|b| {
                b.borrow()
                    .as_ref()
                    .is_some_and(|p| p.runner == me && p.ops >= max_batch_ops())
            });
            if needs_flush {
                self.flush_batch_async()?;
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

    /// Records a lightweight buffer transfer (`vkCmdCopyBuffer` / `Fill` / `Update`)
    /// into this thread's open batch command buffer with coalesced transfer-only
    /// barriers and without tripping `MAX_BATCH_OPS` TDR flushes.
    ///
    /// # Safety
    /// The caller holds `cmd_pool_lock`.
    pub(crate) unsafe fn record_transfer_in_batch(
        &self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<bool, GpuError> {
        const MAX_BATCH_TRANSFERS: usize = 4096;
        if !DEFERRABLE.get() {
            return Ok(false);
        }
        let me = self.id();
        let needs_flush = BATCH.with(|b| {
            b.borrow()
                .as_ref()
                .is_some_and(|p| p.runner == me && p.transfers >= MAX_BATCH_TRANSFERS)
        });
        if needs_flush {
            self.flush_batch_async()?;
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
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&before),
            );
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
                        crate::gpu_times::TRANSFERS,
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
                p.last_transfer = true;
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
        let count = rp.attachment_count as usize;
        if count == 0 {
            return;
        }
        let mut barriers = [vk::ImageMemoryBarrier2::default(); 9];
        for i in 0..count {
            let (image, aspect) = rp.attachments[i];
            barriers[i] = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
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
            self.flush_batch_async()?;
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

    /// Marks that the next compute dispatch in this thread's open batch must
    /// emit a compute-to-compute memory barrier (e.g. after an explicit UAV or
    /// resource barrier).
    pub fn mark_compute_barrier_needed(&self) {
        let me = self.id();
        BATCH.with(|b| {
            if let Some(p) = b.borrow_mut().as_mut()
                && p.runner == me
            {
                p.compute_barrier_needed = true;
            }
        });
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
        let me = self.id();
        let needs_flush = BATCH.with(|b| {
            b.borrow()
                .as_ref()
                .is_some_and(|p| p.runner == me && p.ops >= max_batch_ops())
        });
        if needs_flush {
            self.flush_batch_async()?;
        }
        let existing = BATCH.with(|b| match b.borrow().as_ref() {
            Some(p) if p.runner == me => Some((
                p.open_cmd,
                p.active_rp,
                p.last_compute_bind,
                p.compute_barrier_needed,
            )),
            _ => None,
        });
        let Some((open, current_rp, last_bind, barrier_flag)) = existing else {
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
        let need_barrier = !prev_was_compute
            || barrier_flag
            || (force_compute_barriers() && !skip_compute_barriers());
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
                Some(std::mem::replace(p, Pending::new(me)))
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

    pub(crate) fn keep_set_while_pending(
        &self,
        set: vk::DescriptorSet,
    ) -> Option<vk::DescriptorSet> {
        self.keep_while_pending(set, |p| &mut p.sets)
    }

    pub(crate) fn keep_buffer_while_pending(&self, buf: BdaBuffer) -> Option<BdaBuffer> {
        self.keep_while_pending(buf, |p| &mut p.buffers)
    }

    pub(crate) fn keep_image_while_pending(&self, img: GpuImage) -> Option<GpuImage> {
        self.keep_while_pending(img, |p| &mut p.images)
    }

    pub(crate) fn keep_sampler_while_pending(&self, sampler: vk::Sampler) -> Option<vk::Sampler> {
        self.keep_while_pending(sampler, |p| &mut p.samplers)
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
            self.recycle_or_free_staging_buffer(buf);
        }
        for img in p.images {
            self.destroy_image(img);
        }
        for sampler in p.samplers {
            self.destroy_sampler(sampler);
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

    /// Whether every async batch submitted before `mark`
    /// ([`Self::submission_mark`]) has finished on the GPU, without waiting.
    /// Batches submitted and waited for at once are finished when their
    /// call returns.
    pub fn submissions_done_before(&self, mark: u64) -> bool {
        self.reap_completed_async_batches();
        self.async_batches
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .front()
            .is_none_or(|b| b.submission_id >= mark)
    }

    /// Waits until every async batch submitted before `mark` has finished,
    /// oldest first, and no other: a scratch ring that needs its oldest
    /// arena back waits for that arena's work only, where `flush_batch`
    /// emptied the whole queue (run G57: 14.5% of the replay thread waiting
    /// in `mesh_scratch` <- `flush_batch` <- `wait_in_flight`).
    pub fn wait_submissions_before(&self, mark: u64) -> Result<(), GpuError> {
        loop {
            let oldest = {
                let mut q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
                match q.front() {
                    Some(b) if b.submission_id < mark => q.pop_front(),
                    _ => None,
                }
            };
            let Some(b) = oldest else {
                return Ok(());
            };
            self.async_in_flight_count
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            ASYNC_IN_FLIGHT_ALL.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            let wait = unsafe { self.wait_fence_sliced(b.fence) };
            self.finish_in_flight_submission(b.submission_id);
            if wait.is_ok() && unsafe { self.device.reset_fences(&[b.fence]) }.is_ok() {
                self.idle_fences
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(b.fence);
            } else {
                unsafe { self.device.destroy_fence(b.fence, None) };
            }
            self.release_pending(b.pending);
            wait?;
        }
    }

    /// Whether any asynchronously submitted batches are currently in flight.
    pub fn has_in_flight(&self) -> bool {
        self.async_in_flight_count
            .load(std::sync::atomic::Ordering::Acquire)
            != 0
    }

    /// Non-blocking reap of any completed async batches from the front of the queue.
    pub(crate) fn reap_completed_async_batches(&self) {
        loop {
            let front_fence = {
                let q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
                match q.front() {
                    Some(b) => b.fence,
                    None => return,
                }
            };
            let signaled = unsafe { self.device.get_fence_status(front_fence) }.unwrap_or(false);
            if !signaled {
                return;
            }
            let batch = {
                let mut q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
                q.pop_front()
            };
            if let Some(b) = batch {
                self.async_in_flight_count
                    .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                ASYNC_IN_FLIGHT_ALL.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                self.finish_in_flight_submission(b.submission_id);
                if unsafe { self.device.reset_fences(&[b.fence]) }.is_ok() {
                    self.idle_fences
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(b.fence);
                } else {
                    unsafe { self.device.destroy_fence(b.fence, None) };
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
                p.compute_barrier_needed = false;
            }
        });
        Ok(true)
    }

    /// Submits what this thread's batch holds asynchronously without blocking
    /// the CPU, allowing CPU recording of the next command list to overlap GPU
    /// execution. Caps in-flight batches at 16 to bound memory and stay under
    /// Windows WDDM 2-second TDR limits.
    pub fn flush_batch_async(&self) -> Result<(), GpuError> {
        const MAX_IN_FLIGHT_BATCHES: usize = 16;
        self.reap_completed_async_batches();
        let Some(pending) = self.take_pending() else {
            return Ok(());
        };
        if pending.cmds.is_empty() {
            self.release_pending(pending);
            return Ok(());
        }
        while self
            .async_in_flight_count
            .load(std::sync::atomic::Ordering::Acquire)
            >= MAX_IN_FLIGHT_BATCHES
        {
            let oldest = {
                let mut q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
                q.pop_front()
            };
            let Some(b) = oldest else {
                break;
            };
            self.async_in_flight_count
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            ASYNC_IN_FLIGHT_ALL.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            let wait = unsafe { self.wait_fence_sliced(b.fence) };
            self.finish_in_flight_submission(b.submission_id);
            if wait.is_ok() && unsafe { self.device.reset_fences(&[b.fence]) }.is_ok() {
                self.idle_fences
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(b.fence);
            } else {
                unsafe { self.device.destroy_fence(b.fence, None) };
            }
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
        let fence = {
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
        let submission_id = self
            .next_submission_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let submit = [vk::SubmitInfo::default().command_buffers(&pending.cmds)];
        let submitted = {
            let _queue = self.queue_lock.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { self.device.queue_submit(self.queue, &submit, fence) }
        };
        if let Err(e) = submitted {
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.log_device_fault();
            }
            unsafe { self.device.destroy_fence(fence, None) };
            self.release_pending(pending);
            return Err(e.into());
        }
        note_submission();
        let hint = self
            .last_bound_pipeline
            .load(std::sync::atomic::Ordering::Relaxed);
        self.record_in_flight_submission(
            submission_id,
            pending.cmds.len(),
            (hint != 0).then_some(hint),
        );
        self.async_batches
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(AsyncBatch {
                fence,
                submission_id,
                pending,
            });
        self.async_in_flight_count
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        ASYNC_IN_FLIGHT_ALL.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Ok(())
    }

    /// Waits for all asynchronously submitted batches to complete and releases
    /// their held resources.
    pub fn wait_in_flight(&self) -> Result<(), GpuError> {
        let mut first_err: Option<GpuError> = None;
        loop {
            let next = {
                let mut q = self.async_batches.lock().unwrap_or_else(|e| e.into_inner());
                q.pop_front()
            };
            let Some(b) = next else {
                break;
            };
            self.async_in_flight_count
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            ASYNC_IN_FLIGHT_ALL.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            let wait = unsafe { self.wait_fence_sliced(b.fence) };
            self.finish_in_flight_submission(b.submission_id);
            if wait.is_ok() && unsafe { self.device.reset_fences(&[b.fence]) }.is_ok() {
                self.idle_fences
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(b.fence);
            } else {
                unsafe { self.device.destroy_fence(b.fence, None) };
            }
            self.release_pending(b.pending);
            if let Err(e) = wait {
                first_err.get_or_insert_with(|| e.into());
            }
        }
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
}
