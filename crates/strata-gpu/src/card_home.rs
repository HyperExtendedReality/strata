//! Title memory the GPU reads lives in the card's memory while it does.
//!
//! The console has one memory, fast for its CPU and its GPU. Here an import of
//! title memory is one memory too, but the GPU reads it over PCIe: on an
//! RX 580 scattered reads of 4 MiB take 15.2 ms there and 1.6 ms from the
//! card's own memory. So each 64 KiB block of title memory has a home, moved
//! by what is done with it:
//!
//! - read by shaders and not changed for a second: its bytes are copied to the
//!   card, and the block's place in the reservation's [`crate::span`] is bound
//!   to that copy. The device address stays, so descriptors and pointers the
//!   title made hold, and shaders are not changed;
//! - written by the CPU (its page is left read-only and the write faults, as
//!   for the texture cache): copied again, in the command stream, before the
//!   next work; one written all the time goes back;
//! - written by the GPU: on the card too, beside a reference of what title
//!   memory holds. What a batch wrote is compared with the reference at the
//!   batch's end and stored in title memory ([`crate::card_back`]), before
//!   anyone can wait for the batch. (Kept in title memory until run G282, the
//!   ~45 MiB pool of skinned vertices made every skinning run read over PCIe);
//! - its import renewed or freed: goes back first.
//!
//! A page shown at two addresses (the title's transient GPU heaps: the
//! buffers of its networks, meshlet culling and light binning) is one block,
//! followed at the first address seen; its other addresses
//! ([`Block::twins`]) are bound to the same copy.
//!
//! So title memory holds every byte whenever the title may look at it.
//!
//! Whole host copies of title buffers would keep the same division; binding at the title's own
//! address replaces such a copy and its lookups.
//!
//! `STRATA_CARD_HOME=0` turns it off; `STRATA_CARD_HOME_MB` is the most card
//! memory it takes (1024).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};
use strata_shader::fast_hash::HashMap;

use ash::vk;

use crate::runner::{BdaBuffer, ComputeRunner};

pub const BLOCK: u64 = 64 << 10;
const SLAB: u64 = 16 << 20;
const SLOTS: u32 = (SLAB / BLOCK) as u32;
/// How long a block is watched unchanged before it moves.
const QUIET: Duration = Duration::from_secs(1);
/// Time between looks for blocks to move.
const EVERY: Duration = Duration::from_millis(50);
/// Blocks watched, or moved, in one look.
const STEP: usize = 256;
/// A block changed this many times, each within a second of the last, goes
/// back.
const RESTLESS: u32 = 8;
/// A shader-written block that keeps faulting this many times within a second
/// goes back unless exclusively card-only, stopping page-fault/re-arm storms.
const RESTLESS_WRITTEN: u32 = 32;
/// A block shaders write goes back once it could not be watched this many
/// times running.
const REFUSED: u32 = 64;
/// Addresses followed beside a block's own.
const MOST_TWINS: usize = 15;
/// A block nobody was seen to read for this long gives its slot to another.
const UNUSED: Duration = Duration::from_secs(20);
/// A block the GPU wrote this lately is written by it, and moves with nothing
/// running ([`CardHome::move_written`]).
const WRITTEN: Duration = Duration::from_secs(20);
/// Time between two such moves, each of which waits for the GPU, and the most
/// blocks in one.
const EVERY_WRITTEN: Duration = Duration::from_secs(2);
const STEP_WRITTEN: usize = 2048;
/// Views reaching further say little about what is read.
const LARGEST_VIEW: u64 = 64 << 20;
/// Card memory left to everything else.
const LEAVE: u64 = 1024 << 20;
const TIGHT: u64 = 256 << 20;

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_CARD_HOME").is_ok_and(|v| v.trim() == "0"))
}

fn most_slabs() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let mb = crate::envx::var("STRATA_CARD_HOME_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024);
        ((mb << 20) / SLAB) as usize
    })
}

const CELLS: usize = 1 << 16;
/// How many followed blocks share a cell: lets a write elsewhere pass without
/// a lock.
static FOLLOWED: [AtomicU16; CELLS] = [const { AtomicU16::new(0) }; CELLS];
static CHANGED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static ANY_CHANGED: AtomicBool = AtomicBool::new(false);

fn cell(block: u64) -> &'static AtomicU16 {
    &FOLLOWED[(block / BLOCK) as usize % CELLS]
}

/// The title's memory in the block holding `va` changes, or is no longer
/// watched. Safe inside a fault handler: it takes no lock but its own.
pub fn changed(va: u64) {
    let block = va & !(BLOCK - 1);
    if cell(block).load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return;
    }
    let mut c = CHANGED.lock().unwrap_or_else(|e| e.into_inner());
    if c.last() != Some(&block) {
        c.push(block);
    }
    ANY_CHANGED.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether a block of `[va, va + len)` may be followed (title addresses).
fn may_follow(va: u64, len: u64) -> bool {
    let (first, last) = (va / BLOCK, va.saturating_add(len.max(1) - 1) / BLOCK);
    last - first >= CELLS as u64 || (first..=last).any(|b| cell(b * BLOCK).load(Relaxed) != 0)
}

static MOVED: AtomicU64 = AtomicU64::new(0);
static AGAIN: AtomicU64 = AtomicU64::new(0);
static BACK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static UNTRACKED: AtomicU64 = AtomicU64::new(0);

/// A shader ran that may write anywhere: what it wrote to a block on the card
/// would be lost to the title. All blocks shaders are known to write are
/// compared at the batch's end; the others are looked at now and then
/// ([`CardHome::check`]).
pub fn wrote_untracked(runner: Option<&ComputeRunner>) {
    UNTRACKED.fetch_add(1, Relaxed);
    if let Some(r) = runner {
        r.anything_written();
    }
}

/// What this thread names as written from now is stored by shader `spirv` (0:
/// none again): the log ranks shaders by what they give the compare.
pub fn stores_of(spirv: u64) {
    crate::card_back::naming(spirv);
    crate::card_back::naming_marked(false);
}

/// As [`stores_of`], for a shader whose runs from now mark the blocks they
/// store to ([`ComputeRunner::marks_stores`]).
pub fn marked_stores_of(spirv: u64) {
    crate::card_back::naming(spirv);
    crate::card_back::naming_marked(true);
}

/// Why a block goes back.
#[derive(Clone, Copy, Debug)]
enum Why {
    GpuWrites = 0,
    Restless = 1,
    Import = 2,
    Room = 3,
}

impl Why {
    fn stay(self) -> Stay {
        match self {
            Why::GpuWrites => Stay::Gpu,
            Why::Restless => Stay::Cpu,
            Why::Import | Why::Room => Stay::Room,
        }
    }
}

/// Why a block read by shaders is in title memory.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stay {
    /// Not looked at yet.
    New = 0,
    /// Writes to its page cannot be told.
    Unwatched = 1,
    /// The CPU wrote it.
    Cpu = 2,
    /// The GPU writes it.
    Gpu = 3,
    /// No import or room for it.
    Room = 4,
}

/// Blocks a run reads: on the card, and in title memory by [`Stay`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Seen {
    card: u32,
    title: [u32; 5],
    /// MiB of views too large to follow.
    large: u32,
}

impl std::ops::AddAssign for Seen {
    fn add_assign(&mut self, o: Self) {
        self.card += o.card;
        self.title
            .iter_mut()
            .zip(o.title)
            .for_each(|(a, b)| *a += b);
        self.large = self.large.saturating_add(o.large);
    }
}

/// What the runs looked at read, by shader, since last told.
static READERS: Mutex<BTreeMap<u64, (u32, Seen)>> = Mutex::new(BTreeMap::new());

/// A run of the shader with that SPIR-V hash reads `at`.
pub fn note_reader(spirv: u64, at: Seen) {
    if at.card == 0 && at.large == 0 && at.title == [0; 5] {
        return;
    }
    let mut r = READERS.lock().unwrap_or_else(|e| e.into_inner());
    let e = r.entry(spirv).or_default();
    e.0 += 1;
    e.1 += at;
}

/// Blocks not watched when asked, since last told: no fault would tell of
/// their writes, shown at too many addresses, another block has the memory.
static NOT_WATCHED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

type Slot = (u32, u32);

#[derive(Debug, Clone, Copy, PartialEq)]
enum At {
    /// In title memory, not watched until then.
    Title(Instant),
    /// In title memory, watched since then (`None`: about to be).
    Watched(Option<Instant>),
    /// Its bytes are on their way.
    Copying(Slot, Mark),
    Card(Slot),
}

/// When GPU work recorded by a thread is done.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Mark {
    thread: std::thread::ThreadId,
    /// Known once the work is submitted.
    id: Option<u64>,
}

impl Mark {
    pub(crate) fn now() -> Self {
        Self {
            thread: std::thread::current().id(),
            id: None,
        }
    }

    pub(crate) fn done(&mut self, runner: &ComputeRunner) -> bool {
        if self.id.is_none()
            && self.thread == std::thread::current().id()
            && !crate::batch::thread_has_unsubmitted()
        {
            self.id = Some(runner.submission_mark());
        }
        self.id.is_some_and(|m| runner.submissions_done_before(m))
    }
}

struct Block {
    at: At,
    seen: u32,
    seen_at: Instant,
    /// Times it changed or could not be watched before it moved.
    fails: u32,
    changes: u32,
    changed_at: Instant,
    stay: Stay,
    /// When shaders were last about to write it.
    written_at: Option<Instant>,
    /// On the card and written by shaders: what title memory holds.
    reference: Option<Slot>,
    /// Times running it could not be watched again while shaders write it.
    refused: u32,
    /// The other addresses its memory is shown at, while it is watched or on
    /// the card.
    twins: Vec<u64>,
}

impl Block {
    /// Changes to it are not asked for any more.
    fn unfollow(&mut self, block: u64) {
        for at in std::iter::once(block).chain(self.twins.drain(..)) {
            cell(at).fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    fn written(&self, now: Instant) -> bool {
        self.written_at
            .is_some_and(|t| now.saturating_duration_since(t) < WRITTEN)
    }

    fn count(&self, at: &mut Seen) {
        match self.at {
            At::Card(_) => at.card += 1,
            _ => at.title[self.stay as usize] += 1,
        }
    }

    /// Stays in title memory for a while.
    fn fail(&mut self, block: u64, now: Instant, stay: Stay) {
        self.fails += 1;
        self.stay = stay;
        self.at = At::Title(now + Duration::from_secs(1 << self.fails.min(6)));
        self.unfollow(block);
    }
}

/// Where a block's bytes are: in the title's import and in its span.
#[derive(Clone, Copy)]
pub(crate) struct Place {
    pub import: vk::Buffer,
    /// The import's device address at the block.
    pub import_bda: u64,
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub span: vk::Buffer,
    pub span_offset: u64,
}

#[derive(Default)]
pub struct CardHome {
    blocks: BTreeMap<u64, Block>,
    /// Other addresses of followed blocks, to the block's. Holds only while
    /// that block names the address among its [`Block::twins`].
    others: BTreeMap<u64, u64>,
    slabs: Vec<Option<BdaBuffer>>,
    free: Vec<Slot>,
    /// Slots earlier work may still read.
    leaving: Vec<(Slot, Mark)>,
    binds: Vec<vk::Fence>,
    views: HashMap<(u64, u64), Instant>,
    last: Option<Instant>,
    said: Option<Instant>,
    checks: Option<(BdaBuffer, Vec<u64>, Mark, Instant)>,
    check_from: u64,
    /// When the last such copy was begun.
    checked: Option<Instant>,
    moved_written: Option<Instant>,
    /// Ranges named by [`Self::gpu_writes`] since the last look: their blocks
    /// are where shaders may write them.
    told: strata_shader::fast_hash::HashSet<(u64, u64)>,
    /// Consecutive `check()` runs that found unseen card-vs-title diffs.
    unseen_strikes: u32,
    /// Work wrote to the card's copies unseen: not used any more.
    off: bool,
}

/// What [`CardHome::plan`] asks to be watched (outside every lock).
pub struct Watch {
    pub block: u64,
    again: bool,
}

type Find<'a> = &'a dyn Fn(u64) -> Option<Place>;

/// Whether every write to a block will be told, and the other addresses the
/// title has its memory at (`None`: it will not).
pub type Watched = Option<Vec<u64>>;

impl CardHome {
    fn usable(&self) -> bool {
        enabled() && !self.off
    }

    /// The block that follows the memory at `block`.
    fn home(&self, block: u64) -> u64 {
        match self.others.get(&block) {
            Some(&h)
                if self
                    .blocks
                    .get(&h)
                    .is_some_and(|b| b.twins.contains(&block)) =>
            {
                h
            }
            _ => block,
        }
    }

    /// Blocks other than those in `range` whose memory is shown there too.
    fn homes_of(&self, range: std::ops::Range<u64>) -> Vec<u64> {
        self.others
            .range(range)
            .map(|(&t, _)| (t, self.home(t)))
            .filter(|(t, h)| t != h)
            .map(|(_, h)| h)
            .collect()
    }

    /// `block` follows the memory at `twins` as well. False: another block
    /// does already.
    fn claim(&mut self, block: u64, twins: Vec<u64>) -> bool {
        let taken = |t: &u64| {
            let h = self.home(*t);
            (h != *t && h != block)
                || self
                    .blocks
                    .get(t)
                    .is_some_and(|b| !matches!(b.at, At::Title(_) | At::Watched(None)))
        };
        if twins.len() > MOST_TWINS {
            NOT_WATCHED[1].fetch_add(1, Relaxed);
            return false;
        }
        if twins.iter().any(taken) {
            NOT_WATCHED[2].fetch_add(1, Relaxed);
            return false;
        }
        for &t in &twins {
            cell(t).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.others.insert(t, block);
            let Some(mut o) = self.blocks.remove(&t) else {
                continue;
            };
            if matches!(o.at, At::Watched(_)) {
                o.unfollow(t);
            }
            if let Some(b) = self.blocks.get_mut(&block) {
                b.seen_at = b.seen_at.max(o.seen_at);
                b.written_at = b.written_at.max(o.written_at);
            }
        }
        if let Some(b) = self.blocks.get_mut(&block) {
            b.twins = twins;
        }
        true
    }

    /// Where a block and its other addresses are shown, to bind them.
    fn shown(&self, block: u64, find: Find<'_>) -> Vec<Place> {
        let twins = self.blocks.get(&block).map_or(&[][..], |b| &b.twins);
        std::iter::once(&block)
            .chain(twins)
            .filter_map(|&b| find(b))
            .collect()
    }

    fn own_all(&self, runner: &ComputeRunner, block: u64, pair: [u64; 3]) {
        let twins = self.blocks.get(&block).map_or(&[][..], |b| &b.twins);
        for &at in std::iter::once(&block).chain(twins) {
            runner.own_block(at, pair);
        }
    }

    /// A shader reads `[va, va + len)` (title addresses).
    pub(crate) fn reads(&mut self, va: u64, len: u64) -> Seen {
        let mut at = Seen::default();
        if !self.usable() || len == 0 {
            return at;
        }
        if len > LARGEST_VIEW {
            at.large = (len >> 20).min(1 << 20) as u32;
            return at;
        }
        let now = Instant::now();
        // Looked at twice a second.
        if self.views.len() > 16384 {
            self.views.clear();
        }
        let look = match self.views.entry((va, len)) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let look = now.duration_since(*e.get()) >= Duration::from_millis(500);
                if look {
                    e.insert(now);
                }
                look
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(now);
                true
            }
        };
        if !look {
            return at;
        }
        let mut block = va & !(BLOCK - 1);
        while block < va + len {
            let home = self.home(block);
            let b = self.blocks.entry(home).or_insert(Block {
                at: At::Title(now),
                seen: 0,
                seen_at: now,
                fails: 0,
                changes: 0,
                changed_at: now,
                stay: Stay::New,
                written_at: None,
                reference: None,
                refused: 0,
                twins: Vec::new(),
            });
            b.seen = b.seen.saturating_add(1);
            b.seen_at = now;
            b.count(&mut at);
            block += BLOCK;
        }
        at
    }

    /// The blocks to watch now, or to watch again since they changed. `None`:
    /// nothing to do.
    pub(crate) fn plan(&mut self, runner: &ComputeRunner, find: Find<'_>) -> Option<Vec<Watch>> {
        if self.blocks.is_empty() {
            return None;
        }
        let now = Instant::now();
        let look = self.last.is_none_or(|l| now.duration_since(l) >= EVERY);
        let any = ANY_CHANGED.swap(false, std::sync::atomic::Ordering::AcqRel);
        if !look && !any {
            return None;
        }
        let mut watch = Vec::new();
        let mut back = Vec::new();
        if any {
            let mut c = std::mem::take(&mut *CHANGED.lock().unwrap_or_else(|e| e.into_inner()));
            for block in &mut c {
                *block = self.home(*block);
            }
            c.sort_unstable();
            c.dedup();
            for block in c {
                let Some(b) = self.blocks.get_mut(&block) else {
                    continue;
                };
                match b.at {
                    At::Title(_) => {}
                    At::Watched(_) => b.fail(block, now, Stay::Cpu),
                    At::Copying(slot, _) => {
                        self.leaving.push((slot, Mark::now()));
                        b.fail(block, now, Stay::Cpu);
                    }
                    At::Card(_) => {
                        let soon = now.duration_since(b.changed_at) < Duration::from_secs(1);
                        b.changes = if soon { b.changes + 1 } else { 1 };
                        b.changed_at = now;
                        // (One shaders write as well stays briefly: going back
                        // waits for the GPU, sending it again does not. Past
                        // `RESTLESS_WRITTEN` consecutive changes, demote it
                        // unless it is exclusively card-only.)
                        let demote_written = b.changes >= RESTLESS_WRITTEN && {
                            if b.twins.is_empty() {
                                !crate::card_only::block(&[block])
                            } else {
                                let mut at = Vec::with_capacity(1 + b.twins.len());
                                at.push(block);
                                at.extend_from_slice(&b.twins);
                                !crate::card_only::block(&at)
                            }
                        };
                        if (b.changes >= RESTLESS && b.reference.is_none()) || demote_written {
                            back.push(block);
                        } else {
                            watch.push(Watch { block, again: true });
                        }
                    }
                }
            }
        }
        if look && self.usable() {
            let mut n = 0;
            for (&block, b) in &mut self.blocks {
                if let At::Title(until) = b.at
                    && b.seen >= 2
                    && now >= until
                    && now.duration_since(b.seen_at) < UNUSED
                    && n < STEP
                {
                    // Followed from before it is watched: no write is missed.
                    cell(block).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    b.at = At::Watched(None);
                    watch.push(Watch {
                        block,
                        again: false,
                    });
                    n += 1;
                }
            }
        }
        self.go_back(runner, &back, Why::Restless, find);
        Some(watch)
    }

    /// Goes on with what [`Self::plan`] asked for: `watched` says of each
    /// block whether a write to it will be told.
    pub(crate) fn apply(
        &mut self,
        runner: &ComputeRunner,
        watched: Vec<(Watch, Watched)>,
        find: Find<'_>,
    ) {
        self.told.clear();
        let now = Instant::now();
        let (mut again, mut back) = (Vec::new(), Vec::new());
        // Kept beside `again`: a look through all blocks for them on every
        // list was most of this function's own time (run G288).
        let mut both = Vec::new();
        for (w, twins) in watched {
            let new = matches!(
                self.blocks.get(&w.block),
                Some(b) if matches!(b.at, At::Watched(None))
            );
            let ok = match twins {
                Some(t) if new => self.claim(w.block, t),
                // (Shown elsewhere since: goes back, and moves with that.)
                Some(t) => self.blocks.get(&w.block).is_some_and(|b| {
                    t.len() == b.twins.len() && t.iter().all(|t| b.twins.contains(t))
                }),
                None => {
                    NOT_WATCHED[0].fetch_add(1, Relaxed);
                    false
                }
            };
            let Some(b) = self.blocks.get_mut(&w.block) else {
                continue;
            };
            match b.at {
                At::Watched(None) if ok => b.at = At::Watched(Some(now)),
                At::Watched(None) => b.fail(w.block, now, Stay::Unwatched),
                At::Card(slot) if w.again => match find(w.block) {
                    Some(p) if ok => {
                        b.refused = 0;
                        again.push((p, slot));
                        both.extend(b.reference.map(|r| (slot, r)));
                    }
                    // Not watched this time: sent anyway, and looked at again
                    // next time. Going back waits for all GPU work.
                    Some(p) if b.reference.is_some() && b.refused < REFUSED => {
                        b.refused += 1;
                        again.push((p, slot));
                        both.extend(b.reference.map(|r| (slot, r)));
                        changed(w.block);
                    }
                    _ => back.push(w.block),
                },
                _ => {}
            }
        }
        AGAIN.fetch_add(again.len() as u64, Relaxed);
        if !self.send_again(runner, &again, &both) {
            back.extend(self.on_card());
        }
        self.go_back(runner, &back, Why::Restless, find);
        if self.last.is_some_and(|l| now.duration_since(l) < EVERY) {
            return;
        }
        self.last = Some(now);
        self.free_slots(runner);
        self.arrive(runner, find);
        self.make_room(runner, now, find);
        self.send(runner, now, find);
        self.move_written(runner, now, find);
        self.check(runner, now, find);
        self.tell(runner, now);
        if self.blocks.len() > 65536 {
            self.blocks.retain(|_, b| {
                !matches!(b.at, At::Title(_)) || now.duration_since(b.seen_at) < UNUSED
            });
        }
        if self.others.len() > 65536 {
            let blocks = &self.blocks;
            self.others
                .retain(|t, h| blocks.get(h).is_some_and(|b| b.twins.contains(t)));
        }
    }

    fn on_card(&self) -> Vec<u64> {
        self.blocks
            .iter()
            .filter(|(_, b)| matches!(b.at, At::Card(_)))
            .map(|(&va, _)| va)
            .collect()
    }

    /// Records copies of title memory into slots, in order with other work.
    fn copy(&self, runner: &ComputeRunner, list: &[(Place, Slot)]) -> bool {
        type Copies = HashMap<(vk::Buffer, u32), Vec<(u64, u64, u64)>>;
        let mut by: Copies = HashMap::default();
        for &(p, (slab, i)) in list {
            by.entry((p.import, slab))
                .or_default()
                .push((p.offset, u64::from(i) * BLOCK, BLOCK));
        }
        let _as = crate::gpu_times::transfers_as("card home copies");
        // One wait for all: they read title memory and write slots, which
        // are memory of the card's own.
        runner.copies_together(|| {
            by.into_iter().all(|((from, slab), regions)| {
                let Some(to) = self.slabs[slab as usize].as_ref() else {
                    return false;
                };
                runner
                    .deferrable(|| runner.copy_buffer_regions(from, to.buffer, &regions))
                    .is_ok()
            })
        })
    }

    /// Sends blocks the title wrote again. What this thread's work wrote to
    /// them and has not sent back yet goes first, or it would be lost. `both`:
    /// of those shaders write, the slot and its reference.
    fn send_again(
        &self,
        runner: &ComputeRunner,
        list: &[(Place, Slot)],
        both: &[(Slot, Slot)],
    ) -> bool {
        if list.is_empty() {
            return true;
        }
        let cards: Vec<u64> = both.iter().map(|&(slot, _)| self.slot_bda(slot)).collect();
        if !both.is_empty() && runner.card_back_of(&cards, true).is_err() {
            return false;
        }
        // The reference from the card's copy, not from title memory: read
        // twice, a write of the title between the reads would pass for one of
        // the card.
        self.copy(runner, list) && self.copy_slots(runner, both)
    }

    /// Records copies between slots, in order with other work.
    fn copy_slots(&self, runner: &ComputeRunner, list: &[(Slot, Slot)]) -> bool {
        let mut by: HashMap<(u32, u32), Vec<(u64, u64, u64)>> = HashMap::default();
        for &((from, i), (to, k)) in list {
            by.entry((from, to)).or_default().push((
                u64::from(i) * BLOCK,
                u64::from(k) * BLOCK,
                BLOCK,
            ));
        }
        let _as = crate::gpu_times::transfers_as("card home copies");
        // Slabs are memory of the card's own, no two the same.
        runner.copies_together(|| {
            by.into_iter().all(|((from, to), regions)| {
                let (Some(from), Some(to)) = (
                    self.slabs[from as usize].as_ref(),
                    self.slabs[to as usize].as_ref(),
                ) else {
                    return false;
                };
                runner
                    .deferrable(|| runner.copy_buffer_regions(from.buffer, to.buffer, &regions))
                    .is_ok()
            })
        })
    }

    fn slot_bda(&self, (slab, i): Slot) -> u64 {
        self.slabs[slab as usize]
            .as_ref()
            .map_or(0, |s| s.bda + u64::from(i) * BLOCK)
    }

    /// The card's copies of those of `blocks` that shaders write.
    fn written_cards<'a>(&self, blocks: impl Iterator<Item = &'a u64>) -> Vec<u64> {
        blocks
            .filter_map(|b| match self.blocks.get(b)? {
                Block {
                    at: At::Card(slot),
                    reference: Some(_),
                    ..
                } => Some(self.slot_bda(*slot)),
                _ => None,
            })
            .collect()
    }

    /// Moves blocks shaders write, with nothing running: a copy made beside
    /// work that writes them would miss what lands in title memory after it.
    fn move_written(&mut self, runner: &ComputeRunner, now: Instant, find: Find<'_>) {
        if !self.usable()
            || self
                .moved_written
                .is_some_and(|t| now.saturating_duration_since(t) < EVERY_WRITTEN)
        {
            return;
        }
        let ready: Vec<u64> = self
            .blocks
            .iter()
            .filter(|(_, b)| {
                matches!(b.at, At::Watched(Some(_)))
                    && b.written(now)
                    && now.saturating_duration_since(b.seen_at) < UNUSED
            })
            .map(|(&va, _)| va)
            .take(STEP_WRITTEN)
            .collect();
        if ready.is_empty() || !runner.can_send_back() {
            return;
        }
        self.moved_written = Some(now);
        // Room first: with none, the wait below stopped both processors every
        // two seconds for nothing (run G315: 4-6 % of the replay's time).
        let mut placed = Vec::new();
        for block in ready {
            if find(block).is_none() {
                let b = self.blocks.get_mut(&block).expect("listed above");
                b.fail(block, now, Stay::Room);
                continue;
            }
            let Some(slot) = self.slot(runner) else {
                break;
            };
            let Some(reference) = self.slot(runner) else {
                self.free.push(slot);
                break;
            };
            placed.push((block, slot, reference));
        }
        if placed.is_empty() {
            return;
        }
        if runner.flush_batch().is_err() || !runner.nothing_recorded() {
            self.free.extend(placed.iter().flat_map(|p| [p.1, p.2]));
            return;
        }
        let (mut up, mut refs, mut binds, mut moved) = (vec![], vec![], vec![], vec![]);
        for (block, slot, reference) in placed {
            let Some(p) = find(block) else {
                self.free.extend([slot, reference]);
                continue;
            };
            let memory = self.slabs[slot.0 as usize]
                .as_ref()
                .map(|s| s.memory)
                .expect("a slot of it was given");
            up.push((p, slot));
            refs.push((slot, reference));
            for p in self.shown(block, find) {
                binds.push((p.span, p.span_offset, memory, u64::from(slot.1) * BLOCK));
            }
            moved.push((block, slot, reference, p.import_bda));
        }
        let ok = self.copy(runner, &up)
            && self.copy_slots(runner, &refs)
            && runner.flush_batch().is_ok()
            && self.bind(runner, &binds, true);
        for (block, slot, reference, title) in moved {
            let b = self.blocks.get_mut(&block).expect("listed above");
            if ok {
                b.at = At::Card(slot);
                b.reference = Some(reference);
                (b.changes, b.changed_at) = (0, now);
                MOVED.fetch_add(1, Relaxed);
                let pair = [self.slot_bda(slot), self.slot_bda(reference), title];
                self.own_all(runner, block, pair);
            } else {
                b.fail(block, now, Stay::Room);
                self.leaving.push((slot, Mark::now()));
                self.leaving.push((reference, Mark::now()));
            }
        }
        if !ok {
            // Some may be bound to the card, with title memory newer.
            self.off = true;
            eprintln!("[strata-gpu] card home: blocks shaders write could not move, off");
        }
    }

    /// Gives a block on the card its reference, before the first work of
    /// shaders that writes it. False: it has to go back.
    fn own(&mut self, runner: &ComputeRunner, block: u64, find: Find<'_>) -> bool {
        let Some(At::Card(slot)) = self.blocks.get(&block).map(|b| b.at) else {
            return false;
        };
        if self.off || !runner.can_send_back() {
            return false;
        }
        let (Some(p), Some(reference)) = (find(block), self.slot(runner)) else {
            return false;
        };
        if !self.copy_slots(runner, &[(slot, reference)]) {
            self.leaving.push((reference, Mark::now()));
            return false;
        }
        self.blocks.get_mut(&block).expect("found above").reference = Some(reference);
        let pair = [self.slot_bda(slot), self.slot_bda(reference), p.import_bda];
        self.own_all(runner, block, pair);
        true
    }

    /// Shows blocks whose bytes have arrived on the card there.
    fn arrive(&mut self, runner: &ComputeRunner, find: Find<'_>) {
        let mut ready = Vec::new();
        for (&block, b) in &mut self.blocks {
            if let At::Copying(slot, mark) = &mut b.at
                && mark.done(runner)
            {
                ready.push((block, *slot));
            }
        }
        // One of them may have changed since: looked at first, the next time.
        if ready.is_empty() || ANY_CHANGED.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let (mut binds, mut found) = (Vec::new(), 0);
        for &(block, (slab, i)) in &ready {
            let Some(s) = self.slabs[slab as usize].as_ref() else {
                continue;
            };
            if find(block).is_some() {
                found += 1;
            }
            for p in self.shown(block, find) {
                binds.push((p.span, p.span_offset, s.memory, u64::from(i) * BLOCK));
            }
        }
        let ok = found == ready.len() && self.bind(runner, &binds, false);
        let now = Instant::now();
        for (block, slot) in ready {
            let b = self.blocks.get_mut(&block).expect("found above");
            if ok {
                b.at = At::Card(slot);
                (b.changes, b.changed_at) = (0, now);
                MOVED.fetch_add(1, Relaxed);
            } else {
                self.leaving.push((slot, Mark::now()));
                b.fail(block, now, Stay::Room);
            }
        }
    }

    /// Sends blocks watched long enough to the card.
    fn send(&mut self, runner: &ComputeRunner, now: Instant, find: Find<'_>) {
        if !self.usable() {
            return;
        }
        let ready: Vec<u64> = self
            .blocks
            .iter()
            .filter(|(_, b)| {
                matches!(b.at, At::Watched(Some(since)) if now.duration_since(since) >= QUIET)
                    && !b.written(now)
                    && now.duration_since(b.seen_at) < UNUSED
            })
            .map(|(&va, _)| va)
            .take(STEP)
            .collect();
        let mut list = Vec::new();
        for block in ready {
            let Some(place) = find(block) else {
                let b = self.blocks.get_mut(&block).expect("found above");
                b.fail(block, now, Stay::Room);
                continue;
            };
            let Some(slot) = self.slot(runner) else {
                break;
            };
            self.blocks.get_mut(&block).expect("found above").at = At::Copying(slot, Mark::now());
            list.push((place, slot));
        }
        if !self.copy(runner, &list) {
            self.off = true;
            eprintln!("[strata-gpu] card home: a copy failed, off");
        }
    }

    fn slot(&mut self, runner: &ComputeRunner) -> Option<Slot> {
        if self.free.is_empty() {
            let used = self.slabs.iter().flatten().count();
            let room = runner
                .texture_heap_budget()
                .is_none_or(|(used, budget)| budget.saturating_sub(used) >= LEAVE + SLAB);
            if used >= most_slabs() || !room {
                return None;
            }
            let slab = runner.alloc_vram_bda_buffer(SLAB, &[]).ok()?;
            let at = self
                .slabs
                .iter()
                .position(Option::is_none)
                .unwrap_or_else(|| {
                    self.slabs.push(None);
                    self.slabs.len() - 1
                });
            self.slabs[at] = Some(slab);
            self.free.extend((0..SLOTS).rev().map(|i| (at as u32, i)));
        }
        self.free.pop()
    }

    fn free_slots(&mut self, runner: &ComputeRunner) {
        let free = &mut self.free;
        self.leaving.retain_mut(|(slot, mark)| {
            let done = mark.done(runner);
            if done {
                free.push(*slot);
            }
            !done
        });
    }

    /// Takes the slots of blocks nobody reads any more, and gives whole slabs
    /// up while the card's memory is nearly full.
    fn make_room(&mut self, runner: &ComputeRunner, now: Instant, find: Find<'_>) {
        for (at, slab) in self.slabs.iter_mut().enumerate() {
            let whole = self.free.iter().filter(|s| s.0 == at as u32).count() == SLOTS as usize;
            if whole && let Some(s) = slab.take() {
                self.free.retain(|s| s.0 != at as u32);
                runner.free_bda_buffer(s);
            }
        }
        runner.refresh_owing();
        let mut dead_owed = Vec::new();
        let slabs = &self.slabs;
        let slot_bda = |(slab, i): Slot| {
            slabs[slab as usize]
                .as_ref()
                .map_or(0, |s| s.bda + u64::from(i) * BLOCK)
        };
        // Blocks shaders write no more need no reference, unless they still
        // hold deferred `card_only` writes (`owes`): disowning a live owed
        // block would drop its owed entry while `card != title`, causing
        // `check()` to flag an unseen write and shut down `card_home`.
        for (&block, b) in &mut self.blocks {
            if let At::Card(slot) = b.at {
                match runner.owe_state(slot_bda(slot)) {
                    crate::card_back::OweState::Dead => {
                        dead_owed.push(block);
                        continue;
                    }
                    crate::card_back::OweState::Live => continue,
                    crate::card_back::OweState::None => {}
                }
            }
            if !b.written(now)
                && let Some(reference) = b.reference.take()
            {
                for &at in std::iter::once(&block).chain(&b.twins) {
                    runner.disown_block(at);
                }
                self.leaving.push((reference, Mark::now()));
            }
        }
        let full = self.free.is_empty() && self.slabs.iter().flatten().count() >= most_slabs();
        let mut back: Vec<u64> = if full {
            self.blocks
                .iter()
                .filter(|(_, b)| {
                    matches!(b.at, At::Card(_)) && now.duration_since(b.seen_at) >= UNUSED
                })
                .map(|(&va, _)| va)
                .take(STEP)
                .collect()
        } else {
            Vec::new()
        };
        if !dead_owed.is_empty() {
            back.extend(dead_owed);
            back.sort_unstable();
            back.dedup();
        }
        if self.slabs.iter().any(Option::is_some)
            && runner
                .texture_heap_budget()
                .is_some_and(|(used, budget)| budget.saturating_sub(used) < TIGHT)
            && let Some(last) = self.slabs.iter().rposition(Option::is_some)
        {
            back.extend(self.blocks.iter().filter_map(|(&va, b)| match b.at {
                At::Card((slab, _))
                    if slab == last as u32
                        || b.reference.is_some_and(|(slab, _)| slab == last as u32) =>
                {
                    Some(va)
                }
                _ => None,
            }));
            back.sort_unstable();
            back.dedup();
        }
        self.go_back(runner, &back, Why::Room, find);
    }

    /// The GPU is about to write `[va, va + len)`, on this thread. (The whole
    /// view of a shader that stores: mostly far more than it writes.)
    pub(crate) fn gpu_writes(&mut self, runner: &ComputeRunner, va: u64, len: u64, find: Find<'_>) {
        if self.blocks.is_empty() || len == 0 || !may_follow(va, len) {
            return;
        }
        let now = Instant::now();
        let mut first = Vec::new();
        let range = va & !(BLOCK - 1)..va.saturating_add(len);
        // The runs of a pass name the same large view again and again.
        if !self.told.insert((va, len)) {
            runner.blocks_written(range);
            return;
        }
        let mut hit: Vec<u64> = self.blocks.range(range.clone()).map(|(&b, _)| b).collect();
        hit.extend(self.homes_of(range.clone()));
        for block in hit {
            let Some(b) = self.blocks.get_mut(&block) else {
                continue;
            };
            b.written_at = Some(now);
            match b.at {
                At::Title(_) => b.stay = Stay::Gpu,
                At::Watched(_) => {}
                // The copy on its way will miss this write.
                At::Copying(slot, _) => {
                    self.leaving.push((slot, Mark::now()));
                    b.at = At::Watched(Some(now));
                }
                At::Card(_) if b.reference.is_none() => first.push(block),
                At::Card(_) => {}
            }
        }
        // (Written through two of its addresses.)
        first.sort_unstable();
        first.dedup();
        first.retain(|&block| !self.own(runner, block, find));
        self.go_back(runner, &first, Why::GpuWrites, find);
        runner.blocks_written(range);
    }

    /// Where the reference of a block shaders write is, for `va` in it.
    pub(crate) fn reference(&self, va: u64) -> Option<(vk::Buffer, u64)> {
        let (slab, i) = self.blocks.get(&self.home(va & !(BLOCK - 1)))?.reference?;
        let slab = self.slabs[slab as usize].as_ref()?;
        Some((slab.buffer, u64::from(i) * BLOCK + va % BLOCK))
    }

    /// Shows `blocks` in title memory again, before it returns.
    fn go_back(&mut self, runner: &ComputeRunner, blocks: &[u64], why: Why, find: Find<'_>) {
        if blocks.is_empty() {
            return;
        }
        // What shaders wrote first, and nothing of it still running.
        let written = self.written_cards(blocks.iter());
        if !written.is_empty()
            && let Err(e) = runner
                .card_back_of(&written, false)
                .and_then(|()| runner.flush_batch())
        {
            eprintln!("[strata-gpu] card home: waiting for writes of shaders: {e}");
        }
        let binds: Vec<_> = blocks
            .iter()
            .flat_map(|&b| self.shown(b, find))
            .map(|p| (p.span, p.span_offset, p.memory, p.offset))
            .collect();
        let ok = self.bind(runner, &binds, true);
        if !ok {
            eprintln!(
                "[strata-gpu] card home: {} blocks not taken back",
                binds.len()
            );
            self.off = true;
        }
        let now = Instant::now();
        for block in blocks {
            let Some(b) = self.blocks.get_mut(block) else {
                continue;
            };
            if let At::Card(slot) = b.at {
                // One that could not be taken back is still read there.
                if ok {
                    self.leaving.push((slot, Mark::now()));
                    if let Some(reference) = b.reference.take() {
                        self.leaving.push((reference, Mark::now()));
                        for &at in std::iter::once(block).chain(&b.twins) {
                            runner.disown_block(at);
                        }
                    }
                }
                b.fail(*block, now, why.stay());
                if matches!(why, Why::GpuWrites) {
                    b.fails = b.fails.max(4);
                    b.at = At::Title(now + Duration::from_secs(16));
                }
                BACK[why as usize].fetch_add(1, Relaxed);
            }
        }
    }

    /// The import of `[va, va + size)` is about to be bound anew or taken
    /// away, all of it: nothing of it is on the card after.
    pub(crate) fn forget(&mut self, runner: &ComputeRunner, va: u64, size: u64, find: Find<'_>) {
        if self.blocks.is_empty() {
            return;
        }
        self.told.clear();
        self.settle(runner);
        let range = va..va.saturating_add(size);
        // Memory shown outside of it too is title memory again there.
        let mut back = self.homes_of(range.clone());
        let two = self.blocks.range(range.clone());
        back.extend(two.filter(|(_, b)| !b.twins.is_empty()).map(|(&b, _)| b));
        back.sort_unstable();
        back.dedup();
        back.retain(|b| matches!(self.blocks.get(b), Some(b) if matches!(b.at, At::Card(_))));
        self.go_back(runner, &back, Why::Import, find);
        let written = self.written_cards(self.blocks.range(range.clone()).map(|(b, _)| b));
        if !written.is_empty() {
            let _ = runner.card_back_of(&written, false);
            let _ = runner.flush_batch();
        }
        let gone: Vec<u64> = self.blocks.range(range).map(|(&b, _)| b).collect();
        for block in gone {
            let mut b = self.blocks.remove(&block).expect("just listed");
            if let Some(reference) = b.reference {
                self.leaving.push((reference, Mark::now()));
                for &at in std::iter::once(&block).chain(&b.twins) {
                    runner.disown_block(at);
                }
            }
            match b.at {
                At::Title(_) => continue,
                At::Watched(_) => {}
                At::Copying(slot, _) => self.leaving.push((slot, Mark::now())),
                At::Card(slot) => {
                    self.leaving.push((slot, Mark::now()));
                    BACK[Why::Import as usize].fetch_add(1, Relaxed);
                }
            }
            b.unfollow(block);
        }
    }

    /// Waits for the binds made so far: two of one place may else run in any
    /// order.
    fn settle(&mut self, runner: &ComputeRunner) {
        if self.binds.is_empty() {
            return;
        }
        // SAFETY: fences of binds this made, each returned to the pool or destroyed once.
        unsafe {
            for f in self.binds.drain(..) {
                let waited = if runner.is_device_lost() {
                    Err(vk::Result::ERROR_DEVICE_LOST)
                } else {
                    runner.wait_fence_sliced(f)
                };
                if waited == Err(vk::Result::ERROR_DEVICE_LOST) {
                    runner.log_device_fault();
                }
                let mut idle = runner.idle_fences.lock().unwrap_or_else(|e| e.into_inner());
                if waited.is_ok() && idle.len() < 8 && runner.device.reset_fences(&[f]).is_ok() {
                    idle.push(f);
                } else {
                    runner.device.destroy_fence(f, None);
                }
            }
        }
    }

    /// Binds `(buffer, offset, memory, memory offset)` blocks.
    fn bind(
        &mut self,
        runner: &ComputeRunner,
        list: &[(vk::Buffer, u64, vk::DeviceMemory, u64)],
        wait: bool,
    ) -> bool {
        self.settle(runner);
        let mut by: HashMap<vk::Buffer, Vec<vk::SparseMemoryBind>> = HashMap::default();
        for &(buffer, at, memory, from) in list {
            by.entry(buffer).or_default().push(
                vk::SparseMemoryBind::default()
                    .resource_offset(at)
                    .size(BLOCK)
                    .memory(memory)
                    .memory_offset(from),
            );
        }
        if by.is_empty() {
            return true;
        }
        let ok = match runner.bind_sparse_buffers(&by) {
            Ok(fence) => {
                self.binds.push(fence);
                true
            }
            Err(_) => false,
        };
        if wait {
            self.settle(runner);
        }
        ok
    }

    /// Compares a few blocks a second with title memory: a difference while
    /// neither changed by the CPU says a shader wrote to the card's copy
    /// unseen, and the title would never see it.
    fn check(&mut self, runner: &ComputeRunner, now: Instant, find: Find<'_>) {
        const N: usize = 16;
        if let Some((buffer, blocks, mut mark, begun)) = self.checks.take() {
            if !mark.done(runner) {
                self.checks = Some((buffer, blocks, mark, begun));
                return;
            }
            runner.refresh_owing();
            let quiet = !ANY_CHANGED.load(std::sync::atomic::Ordering::Acquire);
            let mut wrong = Vec::new();
            for (i, &block) in blocks.iter().enumerate() {
                let same = self.blocks.get(&block).is_some_and(|b| {
                    // (What shaders wrote since is not in this copy.)
                    let quiet = b
                        .written_at
                        .is_none_or(|t| t + Duration::from_millis(500) < begun);
                    let owed = matches!(b.at, At::Card(s) if runner.owes(self.slot_bda(s)));
                    matches!(b.at, At::Card(_)) && b.changed_at < begun && quiet && !owed
                });
                if !quiet || !same || find(block).is_none() {
                    continue;
                }
                // SAFETY: the copies are done; the block's import is alive, so
                // its title memory is committed and readable.
                let equal = unsafe {
                    std::slice::from_raw_parts(buffer.ptr.add(i * BLOCK as usize), BLOCK as usize)
                        == std::slice::from_raw_parts(block as *const u8, BLOCK as usize)
                };
                if !equal && !ANY_CHANGED.load(std::sync::atomic::Ordering::Acquire) {
                    wrong.push(block);
                }
            }
            runner.free_readback_buffer(buffer);
            if !wrong.is_empty() {
                self.unseen_strikes = self.unseen_strikes.saturating_add(1);
                if self.unseen_strikes >= 4 {
                    eprintln!(
                        "[strata-gpu] card home: {} of {} blocks differ from title memory ({:#x} first), written unseen (strike {}); off",
                        wrong.len(),
                        blocks.len(),
                        wrong[0],
                        self.unseen_strikes,
                    );
                    self.off = true;
                    let all = self.on_card();
                    self.go_back(runner, &all, Why::GpuWrites, find);
                } else {
                    eprintln!(
                        "[strata-gpu] card home: {} of {} blocks differ from title memory ({:#x} first), demoting affected blocks (strike {}/4)",
                        wrong.len(),
                        blocks.len(),
                        wrong[0],
                        self.unseen_strikes,
                    );
                    self.go_back(runner, &wrong, Why::GpuWrites, find);
                    let hold = now + Duration::from_secs(3600);
                    for &block in &wrong {
                        if let Some(b) = self.blocks.get_mut(&block) {
                            b.at = At::Title(hold);
                        }
                    }
                }
            }
            return;
        }
        // Once a second: the copy is read from memory the CPU reads slowly, and
        // on every look it was a tenth of this thread's card home time.
        let second = Duration::from_secs(1);
        if self.said.is_none_or(|s| now.duration_since(s) < second)
            || self.checked.is_some_and(|t| now.duration_since(t) < second)
        {
            return;
        }
        let mut pick: Vec<(u64, Slot)> = self
            .blocks
            .range(self.check_from..)
            .filter_map(|(&va, b)| match b.at {
                At::Card(slot)
                    if b.written_at
                        .is_none_or(|t| t + Duration::from_millis(500) < now)
                        && !runner.owes(self.slot_bda(slot)) =>
                {
                    Some((va, slot))
                }
                _ => None,
            })
            .take(N)
            .collect();
        pick.dedup();
        self.check_from = pick.last().map_or(0, |p| p.0 + BLOCK);
        if pick.is_empty() {
            return;
        }
        // Memory the CPU reads fast: through the card's window a megabyte took
        // it 11 ms (a hundredth of the replay's time in run G308).
        let Ok(buffer) = runner.alloc_readback_buffer(N as u64 * BLOCK) else {
            return;
        };
        for (i, &(_, (slab, s))) in pick.iter().enumerate() {
            if let Some(from) = &self.slabs[slab as usize] {
                let r = [(u64::from(s) * BLOCK, i as u64 * BLOCK, BLOCK)];
                let _ = runner
                    .deferrable(|| runner.copy_buffer_regions(from.buffer, buffer.buffer, &r));
            }
        }
        let blocks = pick.iter().map(|p| p.0).collect();
        self.checks = Some((buffer, blocks, Mark::now(), now));
        self.checked = Some(now);
    }

    fn tell(&mut self, runner: &ComputeRunner, now: Instant) {
        if self
            .said
            .is_some_and(|s| now.duration_since(s) < Duration::from_secs(15))
        {
            return;
        }
        self.said = Some(now);
        let mut n = [0usize; 4];
        // Of those in title memory: read lately, by why they stay.
        let mut stay = [0usize; 5];
        let written = self.blocks.values().filter(|b| b.reference.is_some());
        let written = written.count();
        let twice = self.blocks.values();
        let twice = twice
            .filter(|b| matches!(b.at, At::Card(_)) && !b.twins.is_empty())
            .count();
        let (compares, compared) = crate::card_back::counts();
        let (at_labels, before_copies) = crate::card_back::causes();
        let full = crate::batch::full_batches();
        for b in self.blocks.values() {
            if matches!(b.at, At::Title(_)) && now.duration_since(b.seen_at) < UNUSED {
                stay[b.stay as usize] += 1;
            }
            n[match b.at {
                At::Title(_) => 0,
                At::Watched(_) => 1,
                At::Copying(..) => 2,
                At::Card(_) => 3,
            }] += 1;
        }
        let back: Vec<u64> = BACK.iter().map(|b| b.swap(0, Relaxed)).collect();
        eprintln!(
            "[strata-gpu] card home{}: {} MiB of title memory on the card ({} shown twice, {} written by shaders; {compares} compares of {} MiB in all, {at_labels} of them at labels and {before_copies} before a copy; {full} batches sent full; {} slabs), {} MiB not (read lately: {} not looked at yet, {} not to be watched, {} written by the CPU, {} by the GPU, {} no room), watched {}, on the way {}; since: moved {}, copied again {}, back {} written by the GPU / {} restless / {} import / {} room; runs that may write anywhere {}; watching refused: {} no faults / {} at too many addresses / {} already followed",
            if self.off { " (off)" } else { "" },
            n[3] / 16,
            twice / 16,
            written / 16,
            compared / 16,
            self.slabs.iter().flatten().count(),
            n[0] / 16,
            stay[0] / 16,
            stay[1] / 16,
            stay[2] / 16,
            stay[3] / 16,
            stay[4] / 16,
            n[1],
            n[2],
            MOVED.swap(0, Relaxed),
            AGAIN.swap(0, Relaxed),
            back[0],
            back[1],
            back[2],
            back[3],
            UNTRACKED.swap(0, Relaxed),
            NOT_WATCHED[0].swap(0, Relaxed),
            NOT_WATCHED[1].swap(0, Relaxed),
            NOT_WATCHED[2].swap(0, Relaxed),
        );
        let writers: Vec<String> = runner
            .top_writers(8)
            .into_iter()
            .map(|(spirv, blocks)| format!("{spirv:016x} {}", blocks / 16))
            .collect();
        eprintln!(
            "[strata-gpu] card home compares found {} MiB changed; MiB named to compare, by shader: {}",
            runner.changed_bytes() >> 20,
            writers.join(", ")
        );
        let (pools, buffers, mib) = crate::card_only::known();
        let (quiet, owed, loud) = runner.owing_counts();
        let (kept, later) = crate::card_back::deferred();
        eprintln!(
            "[strata-gpu] card home: memory only the card uses: {pools} pools and {buffers} buffers, {mib} MiB; {} MiB of it on the card, {} not in title memory yet, {} read or written by the CPU after all; {} MiB not sent back with their batch, {} sent later",
            quiet / 16,
            owed / 16,
            loud / 16,
            kept / 16,
            later / 16,
        );
        let mut readers: Vec<(u64, (u32, Seen))> =
            std::mem::take(&mut *READERS.lock().unwrap_or_else(|e| e.into_inner()))
                .into_iter()
                .collect();
        readers.sort_by_key(|(_, (_, at))| std::cmp::Reverse(at.title.iter().sum::<u32>()));
        let kib = |blocks: u32, runs: u32| u64::from(blocks) * (BLOCK >> 10) / u64::from(runs);
        for (spirv, (runs, at)) in readers.into_iter().take(12) {
            let t = at.title.map(|t| kib(t, runs));
            eprintln!(
                "[strata-gpu] card home reader {spirv:016x}: {runs} runs looked at, each {} KiB on the card; in title memory {} new, {} not to be watched, {} CPU-written, {} GPU-written, {} no room; {} MiB in views too large",
                kib(at.card, runs),
                t[0],
                t[1],
                t[2],
                t[3],
                t[4],
                at.large / runs,
            );
        }
    }

    /// Frees the card memory; every block's import is gone and the GPU idle.
    pub(crate) fn destroy(&mut self, runner: &ComputeRunner) {
        // (Memory shown twice is bound nowhere else any more either.)
        self.forget(runner, 0, u64::MAX, &|_| None);
        self.settle(runner);
        if let Some((b, ..)) = self.checks.take() {
            runner.free_bda_buffer(b);
        }
        for s in std::mem::take(&mut self.slabs).into_iter().flatten() {
            runner.free_bda_buffer(s);
        }
        *self = Self::default();
    }
}

/// Coalesces contiguous sparse binds with the same backing memory and flags
/// into fewer `VkSparseMemoryBind` entries.
pub(crate) fn coalesce_sparse_binds(
    binds: &mut [vk::SparseMemoryBind],
) -> Vec<vk::SparseMemoryBind> {
    if binds.is_empty() {
        return Vec::new();
    }
    binds.sort_by_key(|b| b.resource_offset);
    let mut out: Vec<vk::SparseMemoryBind> = Vec::with_capacity(binds.len());
    for &b in binds.iter() {
        if let Some(last) = out.last_mut() {
            let contiguous_res =
                last.resource_offset.checked_add(last.size) == Some(b.resource_offset);
            let same_mem = last.memory == b.memory && last.flags == b.flags;
            let contiguous_mem = b.memory == vk::DeviceMemory::null()
                || last.memory_offset.checked_add(last.size) == Some(b.memory_offset);
            if contiguous_res && same_mem && contiguous_mem {
                last.size = last.size.saturating_add(b.size);
                continue;
            }
        }
        out.push(b);
    }
    out
}

impl ComputeRunner {
    /// Binds places of sparse buffers in one call; the fence says when they
    /// hold.
    fn bind_sparse_buffers(
        &self,
        by: &HashMap<vk::Buffer, Vec<vk::SparseMemoryBind>>,
    ) -> Result<vk::Fence, crate::context::GpuError> {
        if self.is_device_lost() {
            return Err(vk::Result::ERROR_DEVICE_LOST.into());
        }
        let coalesced: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = by
            .iter()
            .map(|(&b, l)| {
                let mut copy = l.clone();
                (b, coalesce_sparse_binds(&mut copy))
            })
            .collect();
        let binds: Vec<_> = coalesced
            .iter()
            .map(|(b, l)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(*b)
                    .binds(l)
            })
            .collect();
        let info = [vk::BindSparseInfo::default().buffer_binds(&binds)];
        // SAFETY: live sparse buffers and memory, whole 64 KiB blocks inside
        // both; the queue is locked for the call.
        unsafe {
            let cached = self
                .idle_fences
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop();
            let fence = match cached {
                Some(f) => f,
                None => self
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)?,
            };
            let bound = match self.transfer.as_ref().filter(|t| t.binds_sparse) {
                Some(t) => {
                    let queue = t.queue.lock().unwrap_or_else(|e| e.into_inner());
                    self.device.queue_bind_sparse(*queue, &info, fence)
                }
                None => {
                    let _queue = self.lock_queue();
                    self.device.queue_bind_sparse(self.queue, &info, fence)
                }
            };
            if let Err(e) = bound {
                if e == vk::Result::ERROR_DEVICE_LOST {
                    self.log_device_fault();
                }
                let mut idle = self.idle_fences.lock().unwrap_or_else(|e| e.into_inner());
                if e != vk::Result::ERROR_DEVICE_LOST
                    && idle.len() < 8
                    && self.device.reset_fences(&[fence]).is_ok()
                {
                    idle.push(fence);
                } else {
                    self.device.destroy_fence(fence, None);
                }
                return Err(e.into());
            }
            Ok(fence)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_sparse_binds_merges_contiguous_runs_only() {
        use ash::vk::Handle;
        let mem_a = vk::DeviceMemory::from_raw(1);
        let mem_b = vk::DeviceMemory::from_raw(2);
        let mut binds = [
            vk::SparseMemoryBind::default()
                .resource_offset(BLOCK)
                .size(BLOCK)
                .memory(mem_a)
                .memory_offset(BLOCK),
            vk::SparseMemoryBind::default()
                .resource_offset(0)
                .size(BLOCK)
                .memory(mem_a)
                .memory_offset(0),
            vk::SparseMemoryBind::default()
                .resource_offset(2 * BLOCK)
                .size(BLOCK)
                .memory(mem_b)
                .memory_offset(0),
            vk::SparseMemoryBind::default()
                .resource_offset(4 * BLOCK)
                .size(BLOCK)
                .memory(vk::DeviceMemory::null()),
            vk::SparseMemoryBind::default()
                .resource_offset(5 * BLOCK)
                .size(BLOCK)
                .memory(vk::DeviceMemory::null()),
        ];
        let out = coalesce_sparse_binds(&mut binds);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].resource_offset, 0);
        assert_eq!(out[0].size, 2 * BLOCK);
        assert_eq!(out[1].resource_offset, 2 * BLOCK);
        assert_eq!(out[1].size, BLOCK);
        assert_eq!(out[2].resource_offset, 4 * BLOCK);
        assert_eq!(out[2].size, 2 * BLOCK);
    }

    /// A live `card_only` owed block must keep its reference and owed state
    /// when `make_room` runs after `WRITTEN` expires; once `card_only::give_back`
    /// marks it dead, `make_room` must evict it cleanly without writing stale
    /// card bytes to title memory.
    #[test]
    fn make_room_preserves_live_owed_and_evicts_dead_owed() {
        let _ranges = crate::card_only::ONE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if !runner.can_send_back() {
            return;
        }
        let va: u64 = 0x7100_0000_0000;
        crate::card_only::take(va, BLOCK);

        let mut home = CardHome::default();
        let slot = home.slot(&runner).unwrap();
        let reference = home.slot(&runner).unwrap();
        let card_bda = home.slot_bda(slot);
        let ref_bda = home.slot_bda(reference);
        let title_bda = va;
        let past = Instant::now() - WRITTEN - Duration::from_secs(5);
        home.blocks.insert(
            va,
            Block {
                at: At::Card(slot),
                seen: 2,
                seen_at: Instant::now(),
                fails: 0,
                changes: 0,
                changed_at: past,
                stay: Stay::New,
                written_at: Some(past),
                reference: Some(reference),
                refused: 0,
                twins: Vec::new(),
            },
        );
        runner.own_block(va, [card_bda, ref_bda, title_bda]);
        // Simulate a batch recording a real GPU op and a write to `va` so
        // `card_back` defers it into `owed`.
        let scratch = runner.alloc_bda_buffer(64).unwrap();
        let slab_buf = home.slabs[slot.0 as usize].as_ref().unwrap().buffer;
        let dst_off = u64::from(slot.1) * BLOCK;
        let batch = runner.open_batch_always();
        runner
            .deferrable(|| {
                runner.copy_buffer_regions(scratch.buffer, slab_buf, &[(0, dst_off, 64)])
            })
            .unwrap();
        runner.blocks_written(va..va + BLOCK);
        drop(batch);
        runner.flush_batch().unwrap();
        runner.free_bda_buffer(scratch);
        assert_eq!(
            runner.owe_state(card_bda),
            crate::card_back::OweState::Live,
            "live card_only block must be owed"
        );

        // `make_room` past `WRITTEN` must NOT strip `reference` or disown a live owed block.
        home.make_room(&runner, Instant::now(), &|_| None);
        assert!(home.blocks[&va].reference.is_some());
        assert_eq!(runner.owe_state(card_bda), crate::card_back::OweState::Live);

        // Once the title gives the buffer back, `make_room` must evict it cleanly.
        crate::card_only::give_back(va);
        home.make_room(&runner, Instant::now(), &|_| None);
        assert!(home.blocks[&va].reference.is_none());
        assert!(matches!(home.blocks[&va].at, At::Title(_)));
        assert_eq!(runner.owe_state(card_bda), crate::card_back::OweState::None);

        home.destroy(&runner);
    }

    /// What a frame's constants cost where they lie: runs that each follow a
    /// table to a record to constants of their own (`STRATA_TEST_SPV`: the
    /// SPIR-V of `measure/frame_data.slang`), in memory of the CPU's and of
    /// the card's. On an RX 580 2.7 ms and 2.4 ms for 5,000 runs: moving them
    /// to the card each frame is not worth it.
    #[test]
    #[ignore = "a measurement"]
    fn what_a_frames_own_data_costs_over_the_bus() {
        let runner = ComputeRunner::new().unwrap();
        let spv = std::fs::read(crate::envx::var("STRATA_TEST_SPV").unwrap()).unwrap();
        let words = crate::passes::spirv_words(&spv);
        const RUNS: u64 = 5000;
        const EACH: u64 = 1664;
        let mut data = vec![0u32; (RUNS * EACH / 4) as usize];
        for r in data.chunks_exact_mut(EACH as usize / 4) {
            (r[0], r[64 / 4]) = (64, 256);
            r[1] = 1;
        }
        // SAFETY: plain words.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        let mut own = runner.alloc_readback_buffer(bytes.len() as u64).unwrap();
        // SAFETY: mapped for the CPU, that long.
        unsafe { own.as_mut_slice::<u8>(bytes.len()) }.copy_from_slice(bytes);
        let card = runner
            .alloc_vram_bda_buffer(bytes.len() as u64, bytes)
            .unwrap();
        let out = runner.alloc_vram_bda_buffer(RUNS * 64, &[]).unwrap();
        // Alone, and with a wait every so many runs, as passes have them.
        for (each, group) in [(0u32, RUNS), (0, 25), (1, RUNS), (1, 25)] {
            let mut best = [Duration::MAX; 2];
            for _ in 0..6 {
                for (from, best) in [own.bda, card.bda].into_iter().zip(&mut best) {
                    let batch = runner.open_batch_always();
                    for r in 0..RUNS {
                        if r % group == 0 {
                            runner.mark_compute_barrier_needed();
                        }
                        let mut pc = Vec::new();
                        pc.extend_from_slice(&(from + r * EACH).to_le_bytes());
                        pc.extend_from_slice(&(out.bda + r * 64).to_le_bytes());
                        pc.extend_from_slice(&1024u32.to_le_bytes());
                        pc.extend_from_slice(&each.to_le_bytes());
                        runner
                            .deferrable(|| runner.dispatch_internal_spirv(&words, &pc, [1; 3]))
                            .unwrap();
                    }
                    let t = Instant::now();
                    drop(batch);
                    runner.flush_batch().unwrap();
                    runner.wait_in_flight().unwrap();
                    *best = (*best).min(t.elapsed());
                }
            }
            eprintln!(
                "rows for each lane {each}, a wait every {group}: system memory {:?}, the card {:?}",
                best[0], best[1]
            );
        }
        runner.free_readback_buffer(own);
        for b in [card, out] {
            runner.free_bda_buffer(b);
        }
    }
}
