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
use crate::runner::{BdaBuffer, ComputeRunner, KeptBuffer, PUSH_STAGES};

/// Groups that compare one block.
const GROUPS: u32 = 16;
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
    /// 16-byte pieces the compares found changed, ever (wrapping), and how
    /// much of it was told. In memory the CPU reads.
    changed: std::sync::OnceLock<KeptBuffer>,
    told: std::sync::atomic::AtomicU32,
    /// By the shader that named them: blocks to compare, since last told.
    writers: std::sync::Mutex<HashMap<u64, u64>>,
}

impl CardBack {
    /// The counter, to destroy with the runner.
    pub(crate) fn changed_buffer(&mut self) -> Option<BdaBuffer> {
        self.changed.take().map(|b| b.0)
    }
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
/// Compares by what asked for them: a label, a block sent again, the rest
/// ([`counts`]'s) being a batch's end.
static AT_LABEL: AtomicU64 = AtomicU64::new(0);
static BEFORE_COPY: AtomicU64 = AtomicU64::new(0);

/// `(at labels, before a copy)` compares since last asked.
pub(crate) fn causes() -> (u64, u64) {
    (AT_LABEL.swap(0, Relaxed), BEFORE_COPY.swap(0, Relaxed))
}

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

/// `STRATA_CARD_BACK_ALL=1`: a block sent again has everything unsent
/// compared first, as before.
fn all_back_on_send() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_CARD_BACK_ALL").is_ok_and(|v| v.trim() == "1"))
}

/// `STRATA_LABEL_BACK_AGAIN=1`: what a label compared is compared again at the
/// batch's end if it was named shortly before the label, as before.
fn back_again_after_labels() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_LABEL_BACK_AGAIN").is_ok_and(|v| v.trim() == "1"))
}

thread_local! {
    /// The shader whose stores are being named ([`naming`]); 0: none.
    static WRITER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Ranges named on this thread from now are stored by shader `spirv` (0:
/// none again), for the log.
pub(crate) fn naming(spirv: u64) {
    WRITER.set(spirv);
}

/// Each block once: one shown at two addresses is owned at both.
fn once(mut pairs: Vec<Pair>) -> Vec<Pair> {
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

/// The ranges to compare now, taken from `w`. A batch's end (`ops` recorded
/// since it opened) may come from inside the recording of the work a range was
/// named for, so ranges named near it are kept for the next compare. A label
/// (`None`) is a command of its own: all that was named before it is recorded,
/// and the compare covers it. Kept there too, the blocks were compared again
/// at the batch's end with nothing written in between.
fn take_ranges(w: &mut Written, ops: Option<usize>) -> Vec<(u64, u64)> {
    let named = std::mem::take(&mut w.ranges);
    let mut ranges = std::mem::take(&mut w.again);
    if let Some(ops) = ops {
        w.again = named
            .iter()
            .filter(|(_, at)| **at + NEAR >= ops)
            .map(|(&r, _)| r)
            .collect();
    }
    ranges.extend(named.into_keys());
    ranges
}

/// The owned blocks in `ranges` (title addresses), each once.
fn owned_in(owned: &BTreeMap<u64, Pair>, mut ranges: Vec<(u64, u64)>) -> Vec<Pair> {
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
}

/// Of `pairs`, those whose card copy is at one of `cards`.
fn only(mut pairs: Vec<Pair>, cards: &[u64]) -> Vec<Pair> {
    let mut cards = cards.to_vec();
    cards.sort_unstable();
    pairs.retain(|p| cards.binary_search(&p[0]).is_ok());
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
        let new = self.written(|w| w.ranges.insert((r.start, r.end), ops).is_none());
        // Once a batch for each range, as it is compared.
        let writer = WRITER.get();
        if new && writer != 0 {
            let blocks = self.owned().range(r).count() as u64;
            if blocks != 0 {
                let mut writers = self.card_back.writers.lock();
                let writers = writers.as_mut().map_err(|e| e.get_mut());
                let writers = writers.unwrap_or_else(|e| e);
                *writers.entry(writer).or_default() += blocks;
            }
        }
    }

    /// Bytes of title memory the compares found changed since last asked (in
    /// whole 16-byte pieces), from the compares that have run.
    pub(crate) fn changed_bytes(&self) -> u64 {
        let Some(KeptBuffer(buffer)) = self.card_back.changed.get() else {
            return 0;
        };
        // SAFETY: a mapped word only the GPU writes.
        let now = unsafe { buffer.ptr.cast::<u32>().read_volatile() };
        u64::from(now.wrapping_sub(self.card_back.told.swap(now, Relaxed))) * 16
    }

    /// The shaders that named the most blocks to compare since last asked,
    /// with the blocks.
    pub(crate) fn top_writers(&self, most: usize) -> Vec<(u64, u64)> {
        let mut writers = self.card_back.writers.lock();
        let writers = writers.as_mut().map_err(|e| e.get_mut());
        let mut all: Vec<(u64, u64)> = std::mem::take(&mut **writers.unwrap_or_else(|e| e))
            .into_iter()
            .collect();
        all.sort_unstable_by_key(|&(spirv, blocks)| (std::cmp::Reverse(blocks), spirv));
        all.truncate(most);
        all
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
        let Ok(mut changed) = self.alloc_readback_buffer(4) else {
            return false;
        };
        // SAFETY: a fresh mapped buffer.
        unsafe { changed.as_mut_slice::<u32>(1)[0] = 0 };
        if let Err(unused) = self.card_back.changed.set(KeptBuffer(changed)) {
            self.free_readback_buffer(unused.0);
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

    /// The blocks to compare now ([`take_ranges`]).
    fn blocks_to_send_back(&self, ops: Option<usize>) -> Vec<Pair> {
        let owned = self.owned();
        self.written(|w| {
            let ranges = take_ranges(w, ops);
            if std::mem::take(&mut w.anywhere) {
                return once(owned.values().copied().collect());
            }
            owned_in(&owned, ranges)
        })
    }

    /// Of the blocks with writes not sent back yet, those whose card copy is
    /// at one of `cards`. Nothing is taken: the batch's end compares them all.
    fn blocks_unsent_among(&self, cards: &[u64]) -> Vec<Pair> {
        let owned = self.owned();
        self.written(|w| {
            let pairs = if w.anywhere {
                once(owned.values().copied().collect())
            } else {
                let again = w.again.iter().copied();
                owned_in(&owned, again.chain(w.ranges.keys().copied()).collect())
            };
            only(pairs, cards)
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
        let (Some(&pipeline), Some(KeptBuffer(changed))) =
            (self.card_back.pipeline.get(), self.card_back.changed.get())
        else {
            return;
        };
        let mut push = [0u8; 16];
        push[..8].copy_from_slice(&list.bda.to_le_bytes());
        push[8..].copy_from_slice(&changed.bda.to_le_bytes());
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
            dev.cmd_push_constants(cmd, self.pipe_layout, PUSH_STAGES, 0, &push);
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
        let pairs = self.blocks_to_send_back(Some(ops));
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

    /// Whether this thread's recorded work has writes to send back.
    /// (Work not recorded in a batch has sent its own back.)
    fn has_unsent(&self) -> bool {
        self.written(|w| w.anywhere || !w.ranges.is_empty() || !w.again.is_empty())
            && self.batch_pending()
    }

    /// Sends back what this thread's recorded work wrote, before what is
    /// recorded next (a label the title waits for).
    pub(crate) fn card_back_now(&self) -> Result<(), GpuError> {
        if !self.has_unsent() {
            return Ok(());
        }
        let ops = back_again_after_labels().then(|| self.pending_ops());
        let pairs = self.blocks_to_send_back(ops);
        AT_LABEL.fetch_add(u64::from(!pairs.is_empty()), Relaxed);
        self.record_back_now(&pairs)
    }

    /// As [`Self::card_back_now`] for the blocks with a card copy at one of
    /// `cards` only, before they are copied over. The others wait for the
    /// batch's end, which is before anyone can see that the batch ran.
    /// (All of them here cost a compare for every list that sent a block
    /// again: run G295, `card back` 20 ms of GPU time a frame.)
    pub(crate) fn card_back_of(&self, cards: &[u64]) -> Result<(), GpuError> {
        if !self.has_unsent() {
            return Ok(());
        }
        let pairs = if all_back_on_send() {
            self.blocks_to_send_back(Some(self.pending_ops()))
        } else {
            self.blocks_unsent_among(cards)
        };
        BEFORE_COPY.fetch_add(u64::from(!pairs.is_empty()), Relaxed);
        self.record_back_now(&pairs)
    }

    fn record_back_now(&self, pairs: &[Pair]) -> Result<(), GpuError> {
        if pairs.is_empty() {
            return Ok(());
        }
        let list = self.list_of(pairs)?;
        let _as = crate::gpu_times::transfers_as("card back");
        let recorded = {
            let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the pool lock is held; the list is kept while pending.
            self.deferrable(|| unsafe {
                self.record_transfer_in_batch(crate::batch::Transfer::OwnBarriers, |_, cmd| {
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
    fn a_block_sent_again_compares_itself_only() {
        let owned: std::collections::BTreeMap<u64, super::Pair> = [1u64, 2, 3, 9]
            .into_iter()
            .map(|b| (b << 16, [b * 100, b * 100 + 1, b * 100 + 2]))
            .collect();
        // Named twice over, and not the fourth.
        let named = super::owned_in(&owned, vec![(2 << 16, 4 << 16), (1 << 16, 3 << 16)]);
        assert_eq!(named.len(), 3);
        let sent = super::only(named, &[900, 200]);
        assert_eq!(sent, [[200, 201, 202]]);
    }

    #[test]
    fn a_labels_compare_leaves_nothing_to_compare_again() {
        let named = |ops| {
            let mut w = super::Written::default();
            w.ranges.insert((0, 1), ops);
            w
        };
        // A batch's end may be inside the recording of that work: kept.
        let mut w = named(100);
        assert_eq!(super::take_ranges(&mut w, Some(100)), [(0, 1)]);
        assert_eq!(super::take_ranges(&mut w, Some(0)), [(0, 1)]);
        assert!(super::take_ranges(&mut w, Some(0)).is_empty());
        // A label is after all of it: once is enough.
        let mut w = named(100);
        assert_eq!(super::take_ranges(&mut w, None), [(0, 1)]);
        assert!(super::take_ranges(&mut w, Some(100)).is_empty());
        // What an earlier batch's end kept is compared at the label too.
        let mut w = named(100);
        super::take_ranges(&mut w, Some(100));
        assert_eq!(super::take_ranges(&mut w, None), [(0, 1)]);
        assert!(super::take_ranges(&mut w, Some(0)).is_empty());
    }

    #[test]
    fn written_blocks_go_to_the_card_unless_told() {
        assert!(super::writes_on_card(None));
        assert!(super::writes_on_card(Some("1")));
        assert!(!super::writes_on_card(Some(" 0 ")));
    }
}

#[cfg(test)]
mod gpu_tests {
    use crate::runner::ComputeRunner;

    /// Every dword that differs from the reference reaches title memory, no
    /// other one does, the reference takes them, and the count of 16-byte
    /// pieces is theirs.
    #[test]
    fn a_compare_sends_every_change_and_counts_it() {
        const BLOCKS: u64 = 3;
        const WORDS: usize = (BLOCKS << 16) as usize / 4;
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        assert!(runner.can_send_back());
        let buffer = || runner.alloc_bda_buffer(BLOCKS << 16).unwrap();
        let (mut card, mut was, mut title) = (buffer(), buffer(), buffer());
        // SAFETY: fresh mapped buffers of that many words, no work on them.
        let (c, w, t) = unsafe {
            (
                card.as_mut_slice::<u32>(WORDS),
                was.as_mut_slice::<u32>(WORDS),
                title.as_mut_slice::<u32>(WORDS),
            )
        };
        let (mut expected, mut pieces) = (vec![0u32; WORDS], 0u64);
        for i in 0..WORDS {
            (c[i], w[i], t[i]) = (i as u32, i as u32, !(i as u32));
            expected[i] = t[i];
        }
        // One word, two of a piece, a whole piece, the last word of a block
        // and the first of the next, and a run over many waves.
        let changes = [1, 4096, 4098, 8192, 8193, 8194, 8195, 16383, 16384];
        for i in changes.into_iter().chain(20_000..21_000).chain([WORDS - 1]) {
            c[i] = 0x5000_0000 + i as u32;
            expected[i] = c[i];
        }
        for p in 0..WORDS / 4 {
            pieces += u64::from((4 * p..4 * p + 4).any(|i| c[i] != w[i]));
        }
        let pairs: Vec<super::Pair> = (0..BLOCKS)
            .map(|b| [card.bda, was.bda, title.bda].map(|a| a + (b << 16)))
            .collect();
        for round in 0..2 {
            let batch = runner.open_batch_always();
            runner.record_back_now(&pairs).unwrap();
            drop(batch);
            runner.flush_batch().unwrap();
            runner.wait_in_flight().unwrap();
            // SAFETY: the work has finished.
            let (w, t) = unsafe {
                (
                    was.as_mut_slice::<u32>(WORDS),
                    title.as_mut_slice::<u32>(WORDS),
                )
            };
            assert_eq!(t, &expected[..], "title memory");
            // SAFETY: as above.
            assert_eq!(w, unsafe { card.as_mut_slice::<u32>(WORDS) }, "reference");
            assert_eq!(
                runner.changed_bytes(),
                if round == 0 { pieces * 16 } else { 0 }
            );
        }
        for b in [card, was, title] {
            runner.free_bda_buffer(b);
        }
    }

    /// The log's ranking: the blocks each shader named, once a batch for a
    /// range, only those on the card.
    #[test]
    fn writers_are_ranked_by_the_blocks_they_give_the_compare() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        for block in 0..4u64 {
            runner.own_block(block << 16, [1, 2, 3]);
        }
        super::naming(7);
        runner.blocks_written(0..2 << 16);
        runner.blocks_written(0..2 << 16);
        super::naming(9);
        runner.blocks_written(0..8 << 16);
        super::naming(0);
        runner.blocks_written(1 << 16..3 << 16);
        assert_eq!(runner.top_writers(8), [(9, 4), (7, 2)]);
        assert!(runner.top_writers(8).is_empty());
    }

    /// What a compare costs by how much of the blocks changed:
    /// `cargo test -p strata-gpu --lib card_back::gpu_tests -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn cost_of_a_compare() {
        const BLOCKS: u64 = 336; // 21 MiB
        const TIMES: u32 = 100;
        let runner = ComputeRunner::new().unwrap();
        assert!(runner.can_send_back());
        let local = || runner.alloc_vram_bda_buffer(BLOCKS << 16, &[]).unwrap();
        let (card, was) = (local(), local());
        // In main memory, as title memory is.
        let title = runner.alloc_bda_buffer(BLOCKS << 16).unwrap();
        let pairs: Vec<super::Pair> = (0..BLOCKS)
            .map(|b| [card.bda, was.bda, title.bda].map(|a| a + (b << 16)))
            .collect();
        for eighths in [0u64, 1, 8] {
            for b in [&card, &was] {
                runner.fill_buffer(b.buffer, 0, BLOCKS << 16, 0).unwrap();
            }
            runner.flush_batch().unwrap();
            let run = |compare: bool| {
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let start = std::time::Instant::now();
                    let batch = runner.open_batch_always();
                    for n in 1..=TIMES {
                        if eighths > 0 {
                            let len = (BLOCKS << 16) * eighths / 8;
                            runner.fill_buffer(card.buffer, 0, len, n).unwrap();
                        }
                        if compare {
                            runner.record_back_now(&pairs).unwrap();
                        }
                    }
                    drop(batch);
                    runner.flush_batch().unwrap();
                    runner.wait_in_flight().unwrap();
                    best = best.min(start.elapsed().as_secs_f64() * 1000.0 / f64::from(TIMES));
                }
                best
            };
            let without = run(false);
            runner.changed_bytes();
            let ms = run(true) - without;
            eprintln!(
                "21 MiB, {eighths}/8 changed: {ms:.3} ms a compare ({} MiB counted each)",
                runner.changed_bytes() / u64::from(4 * TIMES) >> 20
            );
        }
        // What the bus does at best, for comparison.
        let start = std::time::Instant::now();
        let batch = runner.open_batch_always();
        for _ in 0..TIMES {
            runner
                .copy_buffer_regions(card.buffer, title.buffer, &[(0, 0, BLOCKS << 16)])
                .unwrap();
        }
        drop(batch);
        runner.flush_batch().unwrap();
        runner.wait_in_flight().unwrap();
        let ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(TIMES);
        eprintln!("21 MiB copied whole: {ms:.3} ms");
        for b in [card, was, title] {
            runner.free_bda_buffer(b);
        }
    }
}
