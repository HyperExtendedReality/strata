//! What shaders write to blocks of title memory living on the card
//! ([`crate::card_home`]) goes back to title memory with the batch that wrote
//! it, before anyone can wait for that batch.
//!
//! A CPU merge would fetch the pieces that differ and store only what the card changed, the title
//! writing between it meanwhile. Title memory is imported here, so one pass on the card does all of
//! it (`card_back.slang`): what differs is stored straight into title memory.
//!
//! Writers name ranges before they are recorded ([`written`]); the blocks
//! among them that live on the card are looked up when the batch closes, so a
//! block that moved meanwhile is taken where it is.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner, PUSH_STAGES};

/// Groups that compare one block.
const GROUPS: u32 = 64;
/// A flush may come from inside the recording of the very work a range was
/// named for. Ranges named within this many operations of a batch's end are
/// looked at again at the end of the next.
const NEAR: usize = 8;

/// Device addresses of a block: the card's copy, its reference, the import of
/// its title memory.
pub(crate) type Pair = [u64; 3];

/// The blocks on the card that shaders write, by title address.
#[derive(Default)]
pub struct CardBack {
    owned: std::sync::Mutex<BTreeMap<u64, Pair>>,
    pipeline: std::sync::OnceLock<vk::Pipeline>,
}

/// Title memory a thread's unsubmitted work writes.
#[derive(Default)]
struct Written {
    /// First and last block, with the operations recorded when named last.
    ranges: HashMap<(u64, u64), usize>,
    /// Named near the end of the batch before.
    again: Vec<(u64, u64)>,
    /// A shader that may write anywhere ran.
    anywhere: bool,
}

thread_local! {
    /// By runner (tests make several).
    static WRITTEN: RefCell<HashMap<usize, Written>> = RefCell::new(HashMap::new());
}

static RUNS: AtomicU64 = AtomicU64::new(0);
static BLOCKS: AtomicU64 = AtomicU64::new(0);

/// `(compares, blocks compared)` since last asked.
pub(crate) fn counts() -> (u64, u64) {
    (RUNS.swap(0, Relaxed), BLOCKS.swap(0, Relaxed))
}

/// Whether blocks shaders write may live on the card
/// (`STRATA_CARD_HOME_WRITES`, on unless `0`): without it they stay in title
/// memory, and nothing is compared.
fn writes_on_card(set: Option<&str>) -> bool {
    set.is_none_or(|v| v.trim() != "0")
}

/// Each block once: one shown at two addresses is owned at both.
fn once(mut pairs: Vec<Pair>) -> Vec<Pair> {
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

impl ComputeRunner {
    fn written<R>(&self, f: impl FnOnce(&mut Written) -> R) -> R {
        let me = std::ptr::from_ref(self) as usize;
        WRITTEN.with(|w| f(w.borrow_mut().entry(me).or_default()))
    }

    /// Work about to be recorded on this thread writes these blocks (title
    /// addresses, the first and the end).
    pub(crate) fn blocks_written(&self, r: Range<u64>) {
        let ops = self.pending_ops();
        self.written(|w| w.ranges.insert((r.start, r.end), ops));
    }

    /// Work about to be recorded on this thread may write anywhere.
    pub fn anything_written(&self) {
        if self.owns_blocks() {
            self.written(|w| w.anywhere = true);
        }
    }

    fn owned(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, Pair>> {
        self.card_back
            .owned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    pub(crate) fn blocks_owned(&self) -> usize {
        self.owned().len()
    }

    fn owns_blocks(&self) -> bool {
        !self.owned().is_empty()
    }

    /// Whether what shaders write can be sent back at all.
    pub(crate) fn can_send_back(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| {
            writes_on_card(crate::envx::var("STRATA_CARD_HOME_WRITES").ok().as_deref())
        }) {
            return false;
        }
        if self.card_back.pipeline.get().is_some() {
            return true;
        }
        let words: Vec<u32> = strata_runtime_shaders::CARD_BACK_SPV
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        match self.pipeline_for_now(&words, None) {
            Ok(p) => {
                let _ = self.card_back.pipeline.set(p);
                true
            }
            Err(_) => false,
        }
    }

    pub(crate) fn own_block(&self, block: u64, pair: Pair) {
        self.owned().insert(block, pair);
    }

    pub(crate) fn disown_block(&self, block: u64) {
        self.owned().remove(&block);
    }

    /// The blocks to compare now; `ops` were recorded since the batch opened.
    fn blocks_to_send_back(&self, ops: usize) -> Vec<Pair> {
        let owned = self.owned();
        self.written(|w| {
            let named = std::mem::take(&mut w.ranges);
            let mut ranges = std::mem::take(&mut w.again);
            w.again = named
                .iter()
                .filter(|(_, at)| **at + NEAR >= ops)
                .map(|(&r, _)| r)
                .collect();
            ranges.extend(named.into_keys());
            if std::mem::take(&mut w.anywhere) {
                return once(owned.values().copied().collect());
            }
            // In order, each block once.
            ranges.sort_unstable();
            let (mut pairs, mut from) = (Vec::new(), 0);
            for (start, end) in ranges {
                let start = start.max(from);
                if start < end {
                    pairs.extend(owned.range(start..end).map(|(_, p)| *p));
                    from = end;
                }
            }
            once(pairs)
        })
    }

    fn list_of(&self, pairs: &[Pair]) -> Result<BdaBuffer, GpuError> {
        let mut list = self.alloc_bda_buffer(size_of_val(pairs) as u64)?;
        // SAFETY: a fresh host-visible buffer of that many addresses.
        unsafe { list.as_mut_slice::<u64>(pairs.len() * 3) }.copy_from_slice(pairs.as_flattened());
        RUNS.fetch_add(1, Relaxed);
        BLOCKS.fetch_add(pairs.len() as u64, Relaxed);
        Ok(list)
    }

    /// # Safety
    /// `cmd` is recording outside a render pass; `list` lives until it ran.
    unsafe fn record_card_back(&self, cmd: vk::CommandBuffer, list: &BdaBuffer, blocks: u32) {
        let Some(&pipeline) = self.card_back.pipeline.get() else {
            return;
        };
        let barrier = |src: vk::MemoryBarrier2<'static>| [src];
        let before = barrier(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE),
        );
        let after = barrier(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                )
                .dst_access_mask(
                    vk::AccessFlags2::MEMORY_READ
                        | vk::AccessFlags2::MEMORY_WRITE
                        | vk::AccessFlags2::HOST_READ,
                ),
        );
        // SAFETY: the caller's contract.
        unsafe {
            let dev = &self.device;
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            if self.empty_image_set != vk::DescriptorSet::null() {
                self.bind_image_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.empty_image_set);
            }
            dev.cmd_push_constants(
                cmd,
                self.pipe_layout,
                PUSH_STAGES,
                0,
                &list.bda.to_le_bytes(),
            );
            dev.cmd_dispatch(cmd, GROUPS, blocks, 1);
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        }
    }

    /// The last command buffer of a submission of this thread: what its work
    /// wrote to the card's blocks goes to title memory. `None`: nothing did.
    pub(crate) fn card_back_tail(
        &self,
        ops: usize,
        stamps: Option<&mut Option<crate::gpu_times::Stamps>>,
    ) -> Option<(vk::CommandBuffer, BdaBuffer)> {
        let pairs = self.blocks_to_send_back(ops);
        if pairs.is_empty() {
            return None;
        }
        let made = (|| -> Result<_, GpuError> {
            let list = self.list_of(&pairs)?;
            let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: a buffer of the main pool, whose lock is held; the
            // caller keeps the list until the submission is done.
            unsafe {
                let cmd = self.take_main_cmd()?;
                self.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                // Timed: this buffer follows the batch's last stamp.
                if let Some(stamps) = stamps {
                    let label = crate::gpu_times::named("card back");
                    crate::gpu_times::mark_as(&self.device, stamps, cmd, label);
                    self.record_card_back(cmd, &list, pairs.len() as u32);
                    crate::gpu_times::mark(&self.device, stamps, cmd, true);
                } else {
                    self.record_card_back(cmd, &list, pairs.len() as u32);
                }
                self.device.end_command_buffer(cmd)?;
                Ok((cmd, list))
            }
        })();
        made.inspect_err(|e| {
            eprintln!("[strata-gpu] card home: writes of a batch not sent back yet: {e}");
            // The references still differ: any later compare finds them.
            self.written(|w| w.anywhere = true);
        })
        .ok()
    }

    /// Sends back what this thread's recorded work wrote, before what is
    /// recorded next (a label the title waits for, a block sent again).
    pub(crate) fn card_back_now(&self) -> Result<(), GpuError> {
        if !self.written(|w| w.anywhere || !w.ranges.is_empty() || !w.again.is_empty()) {
            return Ok(());
        }
        // (Work not recorded in a batch has sent its own back.)
        if !self.batch_pending() {
            return Ok(());
        }
        let pairs = self.blocks_to_send_back(self.pending_ops());
        if pairs.is_empty() {
            return Ok(());
        }
        let list = self.list_of(&pairs)?;
        let _as = crate::gpu_times::transfers_as("card back");
        let recorded = {
            let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the pool lock is held; the list is kept while pending.
            self.deferrable(|| unsafe {
                self.record_transfer_in_batch(|_, cmd| {
                    self.record_card_back(cmd, &list, pairs.len() as u32);
                })
            })
        };
        self.free_bda_buffer(list);
        if !matches!(recorded, Ok(true)) {
            self.written(|w| w.anywhere = true);
        }
        recorded.map(|_| ())
    }
}

#[cfg(test)]
mod switch_tests {
    #[test]
    fn written_blocks_go_to_the_card_unless_told() {
        assert!(super::writes_on_card(None));
        assert!(super::writes_on_card(Some("1")));
        assert!(!super::writes_on_card(Some(" 0 ")));
    }
}
