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
//!
//! Blocks of memory only the card uses ([`crate::card_only`]) are owed instead
//! ([`Owing`]): they go back when they leave the card or the title writes to
//! them.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use strata_shader::fast_hash::HashMap;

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

/// A [`Pair`] and the word its writers set when they store to the block
/// ([`crate::store_marks`]); 0: it is compared whether they did or not.
type Entry = [u64; 4];

/// Blocks one pick can hold; more are compared without one (512 MiB).
const MOST_PICKED: usize = 1 << 13;

/// Whether a block on the card has deferred (`card_only`) writes not yet in
/// title memory, and whether that memory is still live or was given back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OweState {
    None,
    Live,
    Dead,
}

/// The blocks on the card that shaders write, by title address.
#[derive(Default)]
pub struct CardBack {
    owned: std::sync::Mutex<BTreeMap<u64, Pair>>,
    /// Owned blocks by the word they are marked with. One word for two
    /// blocks says nothing: clearing it for one would lose the other.
    slots: std::sync::Mutex<HashMap<usize, u16>>,
    pub(crate) marking: crate::store_marks::Marking,
    /// The words, on the card.
    marks: std::sync::OnceLock<KeptBuffer>,
    /// What a pick leaves, and the groups of its compare. One for all
    /// batches: they run one after the other, each compare behind its pick.
    picked: std::sync::OnceLock<(KeptBuffer, vk::Pipeline)>,
    pipeline: std::sync::OnceLock<vk::Pipeline>,
    /// 16-byte pieces the compares found changed, ever (wrapping), and how
    /// much of it was told. In memory the CPU reads.
    changed: std::sync::OnceLock<KeptBuffer>,
    told: std::sync::atomic::AtomicU32,
    merge: std::sync::OnceLock<vk::Pipeline>,
    owing: std::sync::Mutex<Owing>,
    /// Changes of `owned`.
    owned_changes: AtomicU64,
    /// By the shader that named them: blocks to compare, since last told.
    writers: std::sync::Mutex<HashMap<u64, u64>>,
}

/// Blocks whose writes wait on the card, as the title does not read them
/// there ([`crate::card_only`]). By the address of the card's copy.
#[derive(Default)]
struct Owing {
    /// The owned blocks only the card uses, with their title addresses, as of
    /// `at` (changes of what the title said, changes of what is owned).
    quiet: HashMap<u64, Vec<u64>>,
    at: Option<(u64, u64)>,
    owed: HashMap<u64, Owed>,
    /// Blocks (by their import) somebody's CPU read or wrote after all: sent
    /// back with each batch.
    loud: strata_shader::fast_hash::HashSet<u64>,
    /// Owed ones to send back with the next batch.
    wanted: Vec<u64>,
}

struct Owed {
    pair: Pair,
    va: Vec<u64>,
    /// Its memory was given back: what was written is nobody's.
    dead: bool,
}

impl Owing {
    fn defers(&self, card: u64, title: u64) -> bool {
        self.quiet.contains_key(&card) && !self.loud.contains(&title)
    }

    fn owe(&mut self, pair: Pair) {
        let va = self.quiet.get(&pair[0]).cloned().unwrap_or_default();
        crate::card_only::set_behind(&va, true);
        let new = Owed {
            pair,
            va,
            dead: false,
        };
        if let Some(old) = self.owed.insert(pair[0], new) {
            crate::card_only::set_behind(&old.va, false);
        }
    }

    /// `card` is owed no more; its block where there is something to send.
    fn settle(&mut self, card: u64) -> Option<Pair> {
        let o = self.owed.remove(&card)?;
        crate::card_only::set_behind(&o.va, false);
        (!o.dead).then_some(o.pair)
    }
}

impl CardBack {
    /// Its buffers, to destroy with the runner.
    pub(crate) fn take_buffers(&mut self) -> impl Iterator<Item = BdaBuffer> + use<> {
        let picked = self.picked.take().map(|p| p.0);
        [self.changed.take(), self.marks.take(), picked]
            .into_iter()
            .flatten()
            .map(|b| b.0)
    }
}

/// Title memory a thread's unsubmitted work writes.
#[derive(Default)]
struct Written {
    /// By shaders that do not say which blocks they store to.
    whole: Named,
    /// By shaders that mark them.
    marked: Named,
    /// A shader that may write anywhere ran.
    anywhere: bool,
}

#[derive(Default)]
struct Named {
    /// First and last block, with the operations recorded when named last.
    ranges: HashMap<(u64, u64), usize>,
    /// Named near the end of the batch before.
    again: Vec<(u64, u64)>,
}

impl Named {
    fn is_empty(&self) -> bool {
        self.ranges.is_empty() && self.again.is_empty()
    }

    fn all(&self) -> Vec<(u64, u64)> {
        let again = self.again.iter().copied();
        again.chain(self.ranges.keys().copied()).collect()
    }
}

thread_local! {
    /// By runner (tests make several).
    static WRITTEN: RefCell<HashMap<usize, Written>> = RefCell::new(HashMap::default());
}

static RUNS: AtomicU64 = AtomicU64::new(0);
static BLOCKS: AtomicU64 = AtomicU64::new(0);
/// Compares by what asked for them: a label, a block sent again, the rest
/// ([`counts`]'s) being a batch's end.
static AT_LABEL: AtomicU64 = AtomicU64::new(0);
static BEFORE_COPY: AtomicU64 = AtomicU64::new(0);
/// Blocks left owed by a batch, and sent back later.
static DEFERRED: AtomicU64 = AtomicU64::new(0);
static MERGED: AtomicU64 = AtomicU64::new(0);

/// `(blocks not sent back with their batch, sent back later)` since last
/// asked.
pub(crate) fn deferred() -> (u64, u64) {
    (DEFERRED.swap(0, Relaxed), MERGED.swap(0, Relaxed))
}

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
    /// Whether it marks the blocks it stores to.
    static MARKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the shader named with [`naming`] marks what it stores.
pub(crate) fn naming_marked(marks: bool) {
    MARKS.set(marks);
}

pub(crate) fn names_marked() -> bool {
    MARKS.get()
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
fn take_ranges(w: &mut Named, ops: Option<usize>) -> Vec<(u64, u64)> {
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

/// The owned blocks in `whole`, and of those in `marked` the others, with the
/// word at `table` that says whether they were stored to.
fn entries(
    owned: &BTreeMap<u64, Pair>,
    whole: Vec<(u64, u64)>,
    marked: &[(u64, u64)],
    table: u64,
    slots: &HashMap<usize, u16>,
) -> Vec<Entry> {
    let whole = owned_in(owned, whole);
    // (By address: a block shown at two is marked at the one stored through.)
    let blocks: BTreeMap<u64, Pair> = marked
        .iter()
        .filter(|(start, end)| start < end)
        .flat_map(|&(start, end)| owned.range(start..end))
        .map(|(&va, &p)| (va, p))
        .collect();
    let marked = blocks
        .into_iter()
        .filter(|(_, p)| whole.binary_search(p).is_err())
        .map(|(va, [card, was, title])| {
            let slot = crate::store_marks::slot(va);
            let alone = table != 0 && slots.get(&slot) == Some(&1);
            let word = if alone { table + 4 * slot as u64 } else { 0 };
            [card, was, title, word]
        });
    let mut all: Vec<Entry> = whole.iter().map(|&[a, b, c]| [a, b, c, 0]).collect();
    all.extend(marked);
    all
}

/// Of `pairs`, those whose card copy is at one of `cards`.
fn only(mut pairs: Vec<Entry>, cards: &[u64]) -> Vec<Entry> {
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
        let new = self.written(|w| {
            let named = if MARKS.get() {
                &mut w.marked
            } else {
                &mut w.whole
            };
            named.ranges.insert((r.start, r.end), ops).is_none()
        });
        // Once a batch for each range, as it is compared.
        let writer = WRITER.get();
        if new && writer != 0 {
            let blocks = self.owned().range(r).count() as u64;
            if blocks != 0 {
                let mut writers = self.card_back.writers.lock();
                let writers = writers.as_mut().map_err(|e| e.get_mut());
                let writers = writers.unwrap_or_else(|e| e);
                *writers.entry(writer).or_default() += blocks;
                self.card_back.marking.note(writer, blocks);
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
                // (Without it nothing is left owed.)
                let merge: Vec<u32> = strata_runtime_shaders::CARD_BACK_MERGE_SPV
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect();
                if let Ok(m) = self.pipeline_for_now(&merge, None) {
                    let _ = self.card_back.merge.set(m);
                }
                let _ = self.card_back.pipeline.set(p);
                true
            }
            Err(_) => false,
        }
    }

    pub(crate) fn own_block(&self, block: u64, pair: Pair) {
        let mut owned = self.owned();
        self.card_back.owned_changes.fetch_add(1, Relaxed);
        if owned.insert(block, pair).is_none() {
            *self
                .slots()
                .entry(crate::store_marks::slot(block))
                .or_default() += 1;
        }
    }

    pub(crate) fn disown_block(&self, block: u64) {
        let mut owned = self.owned();
        self.card_back.owned_changes.fetch_add(1, Relaxed);
        if let Some(pair) = owned.remove(&block) {
            if let Some(n) = self.slots().get_mut(&crate::store_marks::slot(block)) {
                *n -= 1;
            }
            self.owing().settle(pair[0]);
        }
    }

    fn owing(&self) -> std::sync::MutexGuard<'_, Owing> {
        self.card_back
            .owing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// [`Self::owing`] as the title's memory is now.
    fn owing_now(&self, owned: &BTreeMap<u64, Pair>) -> std::sync::MutexGuard<'_, Owing> {
        use crate::card_only;
        let mut o = self.owing();
        if self.card_back.merge.get().is_none() {
            return o;
        }
        let at = (
            card_only::changes(),
            self.card_back.owned_changes.load(Relaxed),
        );
        if o.at == Some(at) {
            return o;
        }
        o.at = Some(at);
        for (start, end) in card_only::gone() {
            for p in owned.range(start & !0xffff..end).map(|(_, p)| p) {
                o.loud.remove(&p[2]);
                if let Some(owed) = o.owed.get_mut(&p[0])
                    && !owed.dead
                {
                    owed.dead = true;
                    card_only::set_behind(&std::mem::take(&mut owed.va), false);
                }
            }
        }
        let mut shown: HashMap<u64, Vec<u64>> = HashMap::default();
        for (&va, p) in owned {
            shown.entry(p[0]).or_default().push(va);
        }
        shown.retain(|_, va| card_only::block(va));
        o.quiet = shown;
        o
    }

    /// The CPU is about to read `[va, va + len)`: of what shaders wrote there
    /// and is owed, true; those blocks go back with every batch from now.
    pub fn cpu_wants(&self, va: u64, len: u64) -> bool {
        if !crate::card_only::behind(va, len) {
            return false;
        }
        let blocks = va & !(crate::card_home::BLOCK - 1)..va.saturating_add(len);
        let cards: Vec<Pair> = self.owned().range(blocks).map(|(_, p)| *p).collect();
        let mut o = self.owing();
        let mut any = false;
        for p in cards {
            if o.owed.get(&p[0]).is_some_and(|o| !o.dead) {
                any = true;
                if o.loud.insert(p[2]) {
                    o.wanted.push(p[0]);
                }
            }
        }
        any
    }

    /// [`Self::cpu_wants`], and brings them back before it returns.
    pub fn bring_back(&self, va: u64, len: u64) -> Result<(), GpuError> {
        if !self.cpu_wants(va, len) {
            return Ok(());
        }
        let wanted: Vec<Entry> = {
            let mut o = self.owing();
            let cards = std::mem::take(&mut o.wanted);
            let owed = cards.into_iter().filter_map(|c| o.settle(c));
            owed.map(|[a, b, c]| [a, b, c, 0]).collect()
        };
        let batch = self.open_batch_always();
        self.record_back_now(&wanted, false)?;
        self.flush_batch()?;
        drop(batch);
        Ok(())
    }

    /// `(blocks only the card uses, of them owed, read or written by a CPU
    /// after all)`.
    pub(crate) fn owing_counts(&self) -> (usize, usize, usize) {
        let o = self.owing();
        (o.quiet.len(), o.owed.len(), o.loud.len())
    }

    /// Refreshes `owing` against any `card_only::gone()` ranges freed since
    /// the last batch closed.
    pub(crate) fn refresh_owing(&self) {
        let owned = self.owned();
        drop(self.owing_now(&owned));
    }

    /// Whether title memory may be behind the copy at `card`, and whether that
    /// `card_only` range is still live or was already given back.
    pub(crate) fn owe_state(&self, card: u64) -> OweState {
        match self.owing().owed.get(&card) {
            None => OweState::None,
            Some(o) if o.dead => OweState::Dead,
            Some(_) => OweState::Live,
        }
    }

    /// Whether title memory may be behind the copy at `card` for now.
    pub(crate) fn owes(&self, card: u64) -> bool {
        !matches!(self.owe_state(card), OweState::None)
    }

    fn slots(&self) -> std::sync::MutexGuard<'_, HashMap<usize, u16>> {
        self.card_back
            .slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// The table shaders mark stored blocks in, all clear at first.
    pub(crate) fn marks_table(&self) -> Option<u64> {
        if let Some(KeptBuffer(b)) = self.card_back.marks.get() {
            return Some(b.bda);
        }
        let clear = vec![0u8; crate::store_marks::SLOTS * 4];
        let made = self
            .alloc_vram_bda_buffer(clear.len() as u64, &clear)
            .ok()?;
        if let Err(unused) = self.card_back.marks.set(KeptBuffer(made)) {
            self.free_bda_buffer(unused.0);
        }
        self.card_back.marks.get().map(|b| b.0.bda)
    }

    /// The buffer of a pick's result and its pipeline.
    fn picker(&self) -> Option<&(KeptBuffer, vk::Pipeline)> {
        if self.card_back.picked.get().is_none() {
            let words: Vec<u32> = strata_runtime_shaders::CARD_BACK_PICK_SPV
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            let pipeline = self.pipeline_for_now(&words, None).ok()?;
            let size = (MOST_PICKED * size_of::<Entry>() + 16) as u64;
            let buffer = self.alloc_vram_bda_buffer(size, &[]).ok()?;
            let made = (KeptBuffer(buffer), pipeline);
            if let Err(unused) = self.card_back.picked.set(made) {
                self.free_bda_buffer(unused.0.0);
            }
        }
        self.card_back.picked.get()
    }

    /// The blocks to compare now ([`take_ranges`]).
    fn blocks_to_send_back(&self, ops: Option<usize>) -> Vec<Entry> {
        let owned = self.owned();
        let mut all = self.written(|w| {
            let mut whole = take_ranges(&mut w.whole, ops);
            let marked = take_ranges(&mut w.marked, ops);
            if std::mem::take(&mut w.anywhere) {
                whole = vec![(0, u64::MAX)];
            }
            entries(&owned, whole, &marked, self.marks_made(), &self.slots())
        });
        let mut o = self.owing_now(&owned);
        if o.quiet.is_empty() && o.owed.is_empty() {
            return all;
        }
        let before = all.len();
        all.retain_mut(|e| {
            if o.defers(e[0], e[2]) {
                o.owe([e[0], e[1], e[2]]);
                return false;
            }
            // Its own mark says nothing of what was owed before.
            if o.owed.contains_key(&e[0]) {
                o.settle(e[0]);
                e[3] = 0;
            }
            true
        });
        DEFERRED.fetch_add((before - all.len()) as u64, Relaxed);
        for card in std::mem::take(&mut o.wanted) {
            if let Some([a, b, c]) = o.settle(card) {
                all.push([a, b, c, 0]);
            }
        }
        all
    }

    fn marks_made(&self) -> u64 {
        self.card_back.marks.get().map_or(0, |b| b.0.bda)
    }

    /// Of the blocks with writes not sent back yet, those whose card copy is
    /// at one of `cards`. Nothing is taken: the batch's end compares them all.
    fn blocks_unsent_among(&self, cards: &[u64]) -> Vec<Entry> {
        let owned = self.owned();
        self.written(|w| {
            let whole = if w.anywhere {
                vec![(0, u64::MAX)]
            } else {
                w.whole.all()
            };
            let marked = w.marked.all();
            let all = entries(&owned, whole, &marked, self.marks_made(), &self.slots());
            only(all, cards)
        })
    }

    fn list_of(&self, pairs: &[Entry]) -> Result<BdaBuffer, GpuError> {
        let mut list = self.alloc_bda_buffer(size_of_val(pairs) as u64)?;
        // SAFETY: a fresh host-visible buffer of that many words.
        unsafe { list.as_mut_slice::<u64>(pairs.len() * 4) }.copy_from_slice(pairs.as_flattened());
        RUNS.fetch_add(1, Relaxed);
        BLOCKS.fetch_add(pairs.len() as u64, Relaxed);
        Ok(list)
    }

    /// # Safety
    /// `cmd` is recording outside a render pass; `list` lives until it ran.
    unsafe fn record_card_back(
        &self,
        cmd: vk::CommandBuffer,
        list: &BdaBuffer,
        pairs: &[Entry],
        merge: bool,
    ) {
        let pipeline = if merge {
            self.card_back.merge.get()
        } else {
            self.card_back.pipeline.get()
        };
        let (Some(&pipeline), Some(KeptBuffer(changed))) = (pipeline, self.card_back.changed.get())
        else {
            return;
        };
        // Only where some block may be left out: a pick is a wait of its own.
        let pick = (pairs.len() <= MOST_PICKED && pairs.iter().any(|p| p[3] != 0))
            .then(|| self.picker())
            .flatten();
        let args_at = (MOST_PICKED * size_of::<Entry>()) as u64;
        let from = pick.map_or(list.bda, |(b, _)| b.0.bda);
        let mut push = [0u8; 16];
        push[..8].copy_from_slice(&from.to_le_bytes());
        push[8..].copy_from_slice(&changed.bda.to_le_bytes());
        let barrier = |src: vk::MemoryBarrier2<'static>| [src];
        let before = barrier(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::COPY,
                )
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::UNIFORM_READ
                        | vk::AccessFlags2::SHADER_WRITE
                        | vk::AccessFlags2::TRANSFER_WRITE,
                ),
        );
        let counted = barrier(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::UNIFORM_READ
                        | vk::AccessFlags2::SHADER_WRITE,
                ),
        );
        let picked = barrier(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::DRAW_INDIRECT,
                )
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::UNIFORM_READ
                        | vk::AccessFlags2::INDIRECT_COMMAND_READ,
                ),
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
            if self.empty_image_set != vk::DescriptorSet::null() {
                self.bind_image_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.empty_image_set);
            }
            if let Some((KeptBuffer(kept), picker)) = pick {
                let args: Vec<u8> = [GROUPS, 0, 1]
                    .iter()
                    .flat_map(|v: &u32| v.to_le_bytes())
                    .collect();
                dev.cmd_update_buffer(cmd, kept.buffer, args_at, &args);
                let info = vk::DependencyInfo::default().memory_barriers(&counted);
                dev.cmd_pipeline_barrier2(cmd, &info);
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, *picker);
                let mut push = [0u8; 32];
                push[..8].copy_from_slice(&list.bda.to_le_bytes());
                push[8..16].copy_from_slice(&kept.bda.to_le_bytes());
                push[16..24].copy_from_slice(&(kept.bda + args_at).to_le_bytes());
                push[24..28].copy_from_slice(&(pairs.len() as u32).to_le_bytes());
                dev.cmd_push_constants(cmd, self.pipe_layout, PUSH_STAGES, 0, &push);
                dev.cmd_dispatch(cmd, (pairs.len() as u32).div_ceil(64), 1, 1);
                let info = vk::DependencyInfo::default().memory_barriers(&picked);
                dev.cmd_pipeline_barrier2(cmd, &info);
            }
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_push_constants(cmd, self.pipe_layout, PUSH_STAGES, 0, &push);
            match pick {
                Some((b, _)) => dev.cmd_dispatch_indirect(cmd, b.0.buffer, args_at),
                None => dev.cmd_dispatch(cmd, GROUPS, pairs.len() as u32, 1),
            }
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
                    self.record_card_back(cmd, &list, &pairs, false);
                    crate::gpu_times::mark(&self.device, stamps, cmd, true);
                } else {
                    self.record_card_back(cmd, &list, &pairs, false);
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
        self.written(|w| w.anywhere || !w.whole.is_empty() || !w.marked.is_empty())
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
        self.record_back_now(&pairs, false)
    }

    /// As [`Self::card_back_now`] for the blocks with a card copy at one of
    /// `cards` only, before they are copied over. The others wait for the
    /// batch's end, which is before anyone can see that the batch ran.
    /// (All of them here cost a compare for every list that sent a block
    /// again: run G295, `card back` 20 ms of GPU time a frame.)
    ///
    /// What is owed of them goes too, but where the title wrote since.
    /// `title_wrote`: it did, and may read there as well.
    pub(crate) fn card_back_of(&self, cards: &[u64], title_wrote: bool) -> Result<(), GpuError> {
        let mut pairs = if !self.has_unsent() {
            Vec::new()
        } else if all_back_on_send() {
            self.blocks_to_send_back(Some(self.pending_ops()))
        } else {
            self.blocks_unsent_among(cards)
        };
        let mut owed: Vec<Entry> = Vec::new();
        {
            let owned = self.owned();
            let mut o = self.owing_now(&owned);
            pairs.retain(|e| {
                let defers = o.defers(e[0], e[2]);
                if defers {
                    owed.push([e[0], e[1], e[2], 0]);
                }
                !defers
            });
            for &card in cards {
                let title = o.owed.get(&card).map(|o| o.pair[2]);
                if let Some([a, b, c]) = o.settle(card) {
                    owed.push([a, b, c, 0]);
                }
                if title_wrote
                    && let Some(title) = title
                    && o.quiet.contains_key(&card)
                {
                    o.loud.insert(title);
                }
            }
        }
        owed.sort_unstable();
        owed.dedup();
        BEFORE_COPY.fetch_add(u64::from(!pairs.is_empty() || !owed.is_empty()), Relaxed);
        MERGED.fetch_add(owed.len() as u64, Relaxed);
        self.record_back_now(&pairs, false)?;
        if owed.is_empty() {
            return Ok(());
        }
        // (A block may leave with no batch open.)
        let _batch = self.open_batch_always();
        self.record_back_now(&owed, true)
    }

    fn record_back_now(&self, pairs: &[Entry], merge: bool) -> Result<(), GpuError> {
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
                    self.record_card_back(cmd, &list, pairs, merge);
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
        let named = vec![(2 << 16, 4 << 16), (1 << 16, 3 << 16)];
        let named = super::entries(&owned, named, &[], 0, &Default::default());
        assert_eq!(named.len(), 3);
        let sent = super::only(named, &[900, 200]);
        assert_eq!(sent, [[200, 201, 202, 0]]);
    }

    #[test]
    fn a_labels_compare_leaves_nothing_to_compare_again() {
        let named = |ops| {
            let mut w = super::Named::default();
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
        // And vertices, of which every fourth word stays, or three do.
        let vertices = (24_576..28_672).filter(|i| i % 4 != 3);
        let vertices = vertices.chain((28_672..32_768).filter(|i| i % 4 == 1));
        let runs = (20_000..21_000).chain(vertices).chain([WORDS - 1]);
        for i in changes.into_iter().chain(runs) {
            c[i] = 0x5000_0000 + i as u32;
            expected[i] = c[i];
        }
        for p in 0..WORDS / 4 {
            pieces += u64::from((4 * p..4 * p + 4).any(|i| c[i] != w[i]));
        }
        let pairs: Vec<super::Entry> = (0..BLOCKS)
            .map(|b| {
                let [c, w, t] = [card.bda, was.bda, title.bda].map(|a| a + (b << 16));
                [c, w, t, 0]
            })
            .collect();
        for round in 0..2 {
            let batch = runner.open_batch_always();
            runner.record_back_now(&pairs, false).unwrap();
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

    /// What a compare costs by which words of its blocks changed (as
    /// [`cost_of_a_compare`]): a vertex with one word that stays goes over
    /// the bus in more pieces than a whole one.
    #[test]
    #[ignore = "a measurement"]
    fn cost_of_a_compare_by_pattern() {
        const BLOCKS: u64 = 336; // 21 MiB
        const WORDS: usize = (BLOCKS << 16) as usize / 4;
        const TIMES: usize = 16;
        type Changed = fn(usize) -> bool;
        let patterns: [(&str, Changed); 8] = [
            ("nothing", |_| false),
            ("all", |_| true),
            ("3 words of 4", |i| i % 4 != 3),
            ("2 words of 4", |i| i % 4 < 2),
            ("1 word of 4", |i| i % 4 == 0),
            ("7 words of 9", |i| i % 9 < 7),
            ("4 words of 16", |i| i % 16 < 4),
            ("random halves", |i| {
                (i as u32).wrapping_mul(0x9E37_79B1) >> 31 == 0
            }),
        ];
        let runner = ComputeRunner::new().unwrap();
        assert!(runner.can_send_back());
        let local = || runner.alloc_vram_bda_buffer(BLOCKS << 16, &[]).unwrap();
        let (card, was) = (local(), local());
        let title = runner.alloc_bda_buffer(BLOCKS << 16).unwrap();
        let pairs: Vec<super::Entry> = (0..BLOCKS)
            .map(|b| {
                let [c, w, t] = [card.bda, was.bda, title.bda].map(|a| a + (b << 16));
                [c, w, t, 0]
            })
            .collect();
        for (what, changed) in patterns {
            // Two versions of the blocks, in turn.
            let versions: Vec<_> = (0..2u32)
                .map(|v| {
                    let words: Vec<u8> = (0..WORDS)
                        .flat_map(|i| if changed(i) { v } else { 9 }.to_le_bytes())
                        .collect();
                    runner.alloc_vram_bda_buffer(BLOCKS << 16, &words).unwrap()
                })
                .collect();
            let run = |compare: bool| {
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let start = std::time::Instant::now();
                    let batch = runner.open_batch_always();
                    for n in 0..TIMES {
                        let whole = [(0, 0, BLOCKS << 16)];
                        runner
                            .copy_buffer_regions(versions[n % 2].buffer, card.buffer, &whole)
                            .unwrap();
                        if compare {
                            runner.record_back_now(&pairs, false).unwrap();
                        }
                    }
                    drop(batch);
                    runner.flush_batch().unwrap();
                    runner.wait_in_flight().unwrap();
                    best = best.min(start.elapsed().as_secs_f64() * 1000.0 / TIMES as f64);
                }
                best
            };
            let without = run(false);
            let ms = run(true) - without;
            eprintln!("21 MiB, {what} changed: {ms:.3} ms a compare");
            for b in versions {
                runner.free_bda_buffer(b);
            }
        }
        for b in [card, was, title] {
            runner.free_bda_buffer(b);
        }
    }

    fn words_of(spv: &[u8]) -> Vec<u32> {
        spv.chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    }

    /// A shader that marks what it stores names a large view and stores to
    /// some blocks of it: those reach title memory, and no other is looked
    /// at. A second run, a second batch: the marks were cleared and count
    /// again. (The shader is the compare itself, which stores by address
    /// what differs between its first two buffers into its third.)
    #[test]
    fn only_the_blocks_a_marking_shader_stored_to_are_compared() {
        const BLOCKS: u64 = 40;
        const WORDS: usize = (BLOCKS << 16) as usize / 4;
        const HASH: u64 = 0x77;
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        assert!(runner.can_send_back());
        let host = |blocks: u64| {
            let mut b = runner.alloc_bda_buffer(blocks << 16).unwrap();
            let len = (blocks << 16) as usize / 4;
            // SAFETY: a fresh mapped buffer of that many words.
            unsafe { b.as_mut_slice::<u32>(len) }.fill(0);
            b
        };
        let (mut from, before, was, title) =
            (host(BLOCKS), host(BLOCKS), host(BLOCKS), host(BLOCKS));
        let mut counter = host(1);
        // The blocks "on the card", at whole block addresses as title memory.
        let card = host(BLOCKS + 1);
        let first = card.bda.next_multiple_of(1 << 16);
        for b in 0..BLOCKS {
            let at = b << 16;
            let pair = [first + at, was.bda + at, title.bda + at];
            runner.own_block(first + at, pair);
        }
        let shader = words_of(strata_runtime_shaders::CARD_BACK_SPV);
        runner.mark_from_now(HASH, &shader);
        let mut list = host(1);
        // SAFETY: fresh mapped buffers, no work on them.
        unsafe {
            let l = list.as_mut_slice::<u64>(BLOCKS as usize * 4);
            for b in 0..BLOCKS as usize {
                let at = (b as u64) << 16;
                l[4 * b..4 * b + 3].copy_from_slice(&[from.bda + at, before.bda + at, first + at]);
            }
            counter.as_mut_slice::<u32>(1)[0] = 0;
        }
        let word = |b: usize, i: usize| (b << 14) + i;
        let rounds: [&[usize]; 2] = [
            &[word(3, 5), word(17, 16383), word(18, 0)],
            &[word(3, 6), word(39, 8000)],
        ];
        let mut expected = vec![0u32; WORDS];
        for (round, stored) in rounds.into_iter().enumerate() {
            for &i in stored {
                // SAFETY: mapped, and no work is running.
                let words = unsafe { from.as_mut_slice::<u32>(WORDS) };
                words[i] = 0x100 + i as u32;
                expected[i] = 0x100 + i as u32;
            }
            // Something no marking shader wrote: stays where it is.
            // SAFETY: as above, within the buffer.
            unsafe {
                let skip = (first - card.bda) as usize / 4;
                (card.ptr as *mut u32)
                    .add(skip + word(25, 100))
                    .write_volatile(7);
            }
            let batch = runner.open_batch_always();
            super::naming_marked(true);
            runner.blocks_written(first..first + (BLOCKS << 16));
            super::naming_marked(false);
            let mut push = [0u8; 16];
            push[..8].copy_from_slice(&list.bda.to_le_bytes());
            push[8..].copy_from_slice(&counter.bda.to_le_bytes());
            runner
                .deferrable(|| {
                    runner.dispatch_spirv_bound_batch(
                        HASH,
                        &shader,
                        &[(&push[..], [super::GROUPS, BLOCKS as u32, 1])],
                        &Default::default(),
                    )
                })
                .unwrap();
            drop(batch);
            runner.flush_batch().unwrap();
            runner.wait_in_flight().unwrap();
            // SAFETY: mapped, and the work has finished.
            let t = unsafe { std::slice::from_raw_parts(title.ptr as *const u32, WORDS) };
            let wrong: Vec<_> = (0..WORDS).filter(|&i| t[i] != expected[i]).collect();
            assert!(wrong.is_empty(), "round {round}: words {wrong:?}");
            assert_eq!(runner.changed_bytes(), 16 * stored.len() as u64);
        }
        for b in [from, before, was, title, counter, card, list] {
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
        let pairs: Vec<super::Entry> = (0..BLOCKS)
            .map(|b| {
                let [c, w, t] = [card.bda, was.bda, title.bda].map(|a| a + (b << 16));
                [c, w, t, 0]
            })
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
                            runner.record_back_now(&pairs, false).unwrap();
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
        // Blocks named by shaders that mark, none of them stored to.
        let table = runner.marks_table().unwrap();
        let clear: Vec<super::Entry> = (0u64..)
            .zip(&pairs)
            .map(|(n, &[c, w, t, _])| [c, w, t, table + 4 * n])
            .collect();
        let mut took = f64::MAX;
        for _ in 0..4 {
            let start = std::time::Instant::now();
            let batch = runner.open_batch_always();
            for _ in 0..TIMES {
                runner.record_back_now(&clear, false).unwrap();
            }
            drop(batch);
            runner.flush_batch().unwrap();
            runner.wait_in_flight().unwrap();
            took = took.min(start.elapsed().as_secs_f64() * 1000.0 / f64::from(TIMES));
        }
        eprintln!("21 MiB named, no block marked: {took:.3} ms a compare");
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
