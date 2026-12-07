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

/// What a batch holds until its work is done.
pub(crate) struct Pending {
    runner: usize,
    pub(crate) cmds: Vec<vk::CommandBuffer>,
    sets: Vec<vk::DescriptorSet>,
    buffers: Vec<BdaBuffer>,
    images: Vec<GpuImage>,
    samplers: Vec<vk::Sampler>,
}

impl Pending {
    fn new(runner: usize) -> Self {
        Self {
            runner,
            cmds: Vec::new(),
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
}

/// `STRATA_BATCH_SUBMIT=1`: open a batch while a command list is replayed.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_BATCH_SUBMIT").is_ok_and(|v| v == "1"))
}

static SUBMISSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEFERRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(queue submissions made, draws and dispatches deferred into them)`.
pub fn counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (SUBMISSIONS.load(Relaxed), DEFERRED.load(Relaxed))
}

pub(crate) fn note_submission() {
    SUBMISSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// An open batch; dropping it submits what is pending and waits.
pub struct BatchScope<'a> {
    runner: Option<&'a ComputeRunner>,
    thread_bound: std::marker::PhantomData<*const ()>,
}

impl Drop for BatchScope<'_> {
    fn drop(&mut self) {
        if let Some(runner) = self.runner {
            if let Err(error) = runner.flush_batch() {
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
            DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        taken
    }

    /// The pending command buffers and what they use, leaving the batch
    /// open and empty.
    pub(crate) fn take_pending(&self) -> Option<Pending> {
        let me = self.id();
        BATCH.with(|b| match b.borrow_mut().as_mut() {
            Some(p) if p.runner == me && !p.cmds.is_empty() => {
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
            Some(p) if p.runner == me && !p.cmds.is_empty() => {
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
    pub(crate) fn release_pending(&self, p: Pending) {
        // SAFETY: the submission using these descriptor acquisitions is complete.
        unsafe { self.free_completed_image_sets(&p.sets) };
        for buf in p.buffers {
            self.free_bda_buffer(buf);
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
        const MAX_IDLE: usize = 64;
        let excess = {
            let mut cmds = self.retired_cmds.lock().unwrap_or_else(|e| e.into_inner());
            if cmds.len() <= MAX_IDLE {
                return;
            }
            cmds.split_off(MAX_IDLE)
        };
        unsafe { self.device.free_command_buffers(self.cmd_pool, &excess) };
    }

    /// Submits what this thread's batch holds and waits for it.
    pub fn flush_batch(&self) -> Result<(), GpuError> {
        if !self.batch_pending() {
            return Ok(());
        }
        // SAFETY: an empty list of the caller's own; the pending ones go first.
        unsafe { self.submit_buffers_and_wait(&[], None) }
    }

    /// Whether this thread holds deferred work for this runner.
    pub fn batch_pending(&self) -> bool {
        let me = self.id();
        BATCH.with(|b| {
            b.borrow()
                .as_ref()
                .is_some_and(|p| p.runner == me && !p.cmds.is_empty())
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

        let (submissions, deferred) = counts();
        let start = std::time::Instant::now();
        run_fills(&runner, out.bda, n, k, true);
        let batched = start.elapsed();
        let (submissions_after, deferred_after) = counts();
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
