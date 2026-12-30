//! The host side of the looked-up table ([`strata_shader::resource::dynamic`]):
//! the T#s shaders find by their words as they run, ported, with their images
//! in the shared table.
//!
//! An entry is a T#, the class it is read as, and the slot of its image. The
//! host enters a T# when a shader asked for it, or before a draw whose shader
//! picks from a descriptor table it can read. From then on nothing is done
//! for it per draw: it is looked at again when something happened to its
//! memory (`TextureCache::touch`: an image made, dropped, or written; a
//! write-back owed or paid; a write the watch saw), and a few at a time in
//! turn, for what no event tells.
//!
//! Work recorded earlier and not finished must keep reading what its entries
//! named then (two images take turns in one memory within a frame), so an
//! entry that changes does so in a copy of the table, which later draws use
//! ([`LookupTable::fork`]); one that is new is written in place.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::*;
use crate::runner::BdaBuffer;
use crate::shared_images::NULL_SLOT;
use strata_shader::resource::dynamic::{
    ASK, BANKS, CELLS, GROUP, GROUP_BYTES, GROUPS, HEADER, MAX_REQUESTS, PROBES, RECORD,
    REQUEST_BYTES, REQUESTED, REQUESTED_BITS, REQUESTS, STORAGE, bank_of, hash, tag,
};
use strata_shader::resource::{DYN_SLOTS, TABLE_SLOTS};
use strata_shader::spirv::IMAGE_DIMS;

/// Entries at most: past them an eighth goes, those least missed first
/// ([`Worth`]; one still in use is asked for again). With that eighth
/// they fit the image slots of one class, so none is ever without: run G263
/// had 12,000 entries for 8,192 slots, and black frames.
const MAX_ENTRIES: usize = (strata_shader::resource::SHARED_IMAGES / 8 * 7) as usize;
const _: () = assert!(MAX_ENTRIES <= (GROUPS * CELLS * 3 / 8) as usize);
/// How often [`TURNS`] entries are looked at that no event named: one takes
/// about 10 us, and at one round a ms they were a sixth of the time.
const TURN_EVERY: Duration = Duration::from_millis(16);
const TURNS: usize = 16;
/// How often the entries whose memory the title wrote are looked at. It
/// writes near the same ones all the time, and the watch sees 64 KiB blocks:
/// at once a millisecond that was 770 entries a frame of a still scene, all
/// but a few unchanged (run G301).
const WRITTEN_EVERY: Duration = Duration::from_millis(16);
/// Copies of the table alive at most.
const MAX_COPIES: usize = 24;
/// Times an entry's image is filled again, with nobody asking for the T#,
/// before the entry goes: one of memory long given to something else would
/// be copied for ever. It is this many times more each time it comes back.
const REFILLS: u32 = 4;
/// How often, and for how long, images are made for T#s no shader asked for
/// yet, and how many new ones wait for it at most.
const SOON_EVERY: Duration = Duration::from_millis(16);
const SOON_FOR: Duration = Duration::from_millis(3);
const SOON_MOST: usize = 4096;
/// With more than so many waiting, this long instead.
const SOON_MANY: usize = 32;
const SOON_FOR_MANY: Duration = Duration::from_millis(12);
/// An entry whose memory was given back and written again is made again after
/// this long (the title writes a texture in pieces).
const REUSED_AFTER: Duration = Duration::from_millis(30);
/// An entry whose T# the title gave other levels goes after this long: a
/// shader that still reads the old one asks for it.
const LEAVES_AFTER: Duration = Duration::from_secs(1);

/// An entry on its way out goes when no shader asked for it for this long, in
/// at least so many submissions done (a frame has some 30). Until then it is
/// read as before: dropped at once, one still in use read as black for the two
/// or three frames until it was back, again and again (run G307: 50 in 15 s
/// of a scene standing still).
const UNASKED_FOR: Duration = Duration::from_secs(3);
const UNASKED_SUBMISSIONS: u64 = 120;

static ENTRIES: AtomicU64 = AtomicU64::new(0);
static CHECKS: AtomicU64 = AtomicU64::new(0);
static FORKS: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
/// Checks asked for by something the cache did to the memory, and by a write
/// the watch saw.
static TOUCHED: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static ASKED: AtomicU64 = AtomicU64::new(0);
/// Descriptors a draw named by number, new or changed ([`TextureCache::lookup_picked`]).
static PICKED: AtomicU64 = AtomicU64::new(0);
/// Of those asked for, the ones that had been given up.
static ASKED_AGAIN: AtomicU64 = AtomicU64::new(0);
/// Entries given up as filled again too often.
static REFILLED_OUT: AtomicU64 = AtomicU64::new(0);
/// Entries on their way out that a shader still used, and so stay.
static KEPT: AtomicU64 = AtomicU64::new(0);
/// Looks at what was written that could only say "all memory".
static ALL_MEMORY: AtomicU64 = AtomicU64::new(0);

/// Entries now, then since the last call: T#s shaders asked for, entries
/// looked at again, copies of the table made, entries dropped; and
/// of the entries looked at, those touched and those whose memory was written;
/// then the times all memory was looked at again.
pub fn lookup_counts() -> [u64; 8] {
    [
        ENTRIES.load(Relaxed),
        ASKED.swap(0, Relaxed),
        CHECKS.swap(0, Relaxed),
        FORKS.swap(0, Relaxed),
        DROPPED.swap(0, Relaxed),
        TOUCHED.swap(0, Relaxed),
        WRITTEN.swap(0, Relaxed),
        ALL_MEMORY.swap(0, Relaxed),
    ]
}

/// Since the last call: T#s asked for that had been given up, entries given
/// up as filled again too often, entries on their way out found in use, and
/// descriptors draws named by number.
pub fn lookup_losses() -> [u64; 4] {
    [&ASKED_AGAIN, &REFILLED_OUT, &KEPT, &PICKED].map(|n| n.swap(0, Relaxed))
}

/// Where a draw's shaders read the table: the uniform block holding its
/// addresses, and which copy of the table that is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupRef {
    pub(crate) buffer: vk::Buffer,
    pub(crate) offset: u64,
    /// Never the same for two copies of the process.
    pub(crate) id: u64,
}

type Key = (u32, [u32; 8]);

/// Entries by index and `age`, which no other entry ever has.
pub(super) type Names = Vec<(u32, u64)>;
/// Stands for one that is not there.
const NOT_THERE: (u32, u64) = (u32::MAX, u64::MAX);

/// Fast 64-bit hash over a descriptor slice for O(1) negative checks before
/// comparing all 512 bytes of a table entry. Processes 64-bit chunks with two
/// independent accumulators to break serial multiply latency.
#[inline]
fn words_hash<const N: usize>(words: &[u32; N]) -> u64 {
    let mut h0 = 0xcbf2_9ce4_8422_2325u64;
    let mut h1 = 0x8422_2325_cbf2_9ce4u64;
    let chunks = words.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        let lo = u64::from(c[0]) | (u64::from(c[1]) << 32);
        let hi = u64::from(c[2]) | (u64::from(c[3]) << 32);
        h0 = (h0 ^ lo).wrapping_mul(0x0100_0000_01b3);
        h1 = (h1 ^ hi).wrapping_mul(0x0100_0000_01b3);
    }
    for &w in rem {
        h0 = (h0 ^ u64::from(w)).wrapping_mul(0x0100_0000_01b3);
    }
    h0 ^ h1.rotate_left(29)
}

/// What a descriptor or a table of them put in: its words then, the entries,
/// and [`LookupTable::drops`] when they were last seen to be there.
struct Entered<const N: usize> {
    hash: u64,
    words: [u32; N],
    names: Names,
    drops: u64,
}

struct Held {
    key: Key,
    /// The byte of its tag in the table; `None`: no cell was free.
    cell: Option<u32>,
    slot: u32,
    /// Its memory: start and end.
    range: (u64, u64),
    /// Its image is the cache's own of this T#, not another of its memory.
    own: bool,
    /// Its image is still being uploaded: a placeholder stands in.
    waiting: bool,
    /// Times it was filled again since anyone asked for it.
    refills: u32,
    /// The title gave its memory back since anyone asked for it.
    freed: bool,
    /// It went before and a shader asked for it again.
    returned: bool,
    /// It reads the image of its texture's other levels, its own not made.
    stand_in: bool,
    /// On its way out ([`LookupTable::retire`]): the submission being made
    /// then.
    retired: Option<u64>,
    /// Something happened to its memory since.
    stale: bool,
    /// Once more is made of its memory, now there is something else in it.
    again: bool,
    age: u64,
    /// Global watch epoch when `e.watch` was last verified (`0` = unverified).
    watch_epoch: u64,
    /// Last `clock_sec` reported to `evictor.on_gpu_read`.
    evict_sec: u64,
    /// [`LookupTable::age`] when it last turned out to be in use.
    seen: u64,
}

/// What an entry is worth keeping, least first. Which entries a frame reads
/// is not known here, only which are asked for: one that came back after it
/// was dropped is in use. By age alone what a scene began with went first,
/// its main characters, for the junk words of others (run G278: 3,600
/// entries at once, and heads and arms black for the shots that followed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Worth {
    /// Reads zeros in the table or out of it: junk words, or no image.
    Nothing,
    /// Its memory was given back.
    Freed,
    Unknown,
    InUse,
}

impl Held {
    fn worth(&self) -> Worth {
        if self.slot == NULL_SLOT && !self.waiting {
            Worth::Nothing
        } else if self.freed || self.retired.is_some() {
            Worth::Freed
        } else if self.returned {
            Worth::InUse
        } else {
            Worth::Unknown
        }
    }
}

/// Which of `entries` (worth, age, index) go when one of every `part` does.
fn least_missed(mut entries: Vec<(Worth, u64, u32)>, part: usize) -> Vec<u32> {
    let n = entries.len() / part;
    if n == 0 {
        return Vec::new();
    }
    entries.select_nth_unstable(n - 1);
    entries.truncate(n);
    entries.into_iter().map(|e| e.2).collect()
}

struct TableCopy {
    groups: BdaBuffer,
    id: u64,
    /// A draw was given it.
    used: bool,
    /// Replaced when the next submission had this id.
    retired: Option<u64>,
}

pub(super) struct LookupTable {
    /// What the current copy holds (its memory is write-combined).
    shadow: Vec<u32>,
    copies: Vec<TableCopy>,
    cur: usize,
    requests: BdaBuffer,
    addresses: BdaBuffer,
    /// The count of the next request to take.
    taken: u32,
    held: Vec<Option<Held>>,
    free: Vec<u32>,
    by_key: HashMap<Key, u32>,
    /// How often an entry given up may be filled again when it comes back.
    refills: HashMap<Key, u32>,
    /// Entries with an image that went for want of room.
    went: std::collections::HashSet<Key>,
    /// Storage T#s by position.
    storage: Vec<[u32; 8]>,
    /// The entries waiting for an upload, and maybe some that no longer are:
    /// `held` is not walked for them (run G279: once a ms, a tenth of the
    /// time).
    waiting: Vec<u32>,
    /// Entries by memory, and the largest end so far.
    ranges: Vec<Row>,
    ends: Vec<u64>,
    /// The largest end in each [`BLOCK_ROWS`] rows of `ranges`: a search
    /// passes over the blocks that end before what it looks for.
    blocks: Vec<u64>,
    /// The other list of the two that take turns as the cache's `touched`.
    spare: Vec<(u64, u64)>,
    /// Reusable index scratch for `catch_up` (avoids per-draw `Vec::new()`).
    again_spare: Vec<u32>,
    /// Room for the ranges of the images being drawn to.
    later: Vec<(u64, u64)>,
    /// Target base addresses associated with `later` so consecutive draws in
    /// the same render pass hit the O(1) `catch_up` fast path.
    later_bases: [u64; 16],
    later_bases_len: usize,
    ranges_stale: bool,
    /// Entries made since `ranges` was last brought up to date.
    fresh: Vec<u32>,
    /// Descriptor tables entered.
    tables: HashMap<(u64, u32), Entered<{ 8 * TABLE_SLOTS as usize }>>,
    /// Single descriptors ([`TextureCache::lookup_picked`]).
    picked: HashMap<(u64, u32), Entered<8>>,
    drops: u64,
    age: u64,
    /// Whose turn it is, and since when.
    turn: usize,
    turn_at: Instant,
    written_at: Instant,
    /// When the entries waiting for an upload were last looked at.
    waited_at: Instant,
    /// Cheap cycle counter gating `waited_at` `Instant::now()` calls.
    waited_tick: crate::tick::Tick,
    /// Cheap cycle counter gating `lookup_begin` `t.take()` / `enter_written` polls.
    take_tick: crate::tick::Tick,
    /// When entries last went for want of memory.
    relieved: Instant,
    /// What the watch gave last ([`super::WatchFns::changes`]).
    changes: u64,
    changed: Vec<(u64, u64)>,
    named_full: bool,
    /// T#s to make images for ([`TextureCache::enter_written`]).
    soon: std::collections::VecDeque<Key>,
    soon_at: Instant,
    /// Cheap cycle counter gating `soon_at` `Instant::now()` calls.
    soon_tick: crate::tick::Tick,
    /// Entries whose T# was written over, and when.
    leaving: std::collections::VecDeque<(Instant, Key)>,
    /// Entries whose memory was given back and written again, and when.
    reused: std::collections::VecDeque<(Instant, Key)>,
    /// Entries on their way out: since when, and since which submission.
    retired: std::collections::VecDeque<(Instant, u64, Key)>,
    heaps: super::heaps::HeapLooker,
}

// SAFETY: the mappings live as long as the buffers, and the table is used by
// one thread at a time (it is the texture cache's).
unsafe impl Send for LookupTable {}

/// Whether T# `t` names no image: such a use reads zeros.
pub(super) fn null(t: &[u32; 8]) -> bool {
    let format = (t[1] >> 20) & 0x1ff;
    format == 0 || format >= 256 || t[3] >> 28 < 8 || t[1] & 0xff >= 0x80
}

impl LookupTable {
    fn new(runner: &ComputeRunner, look: Option<super::SharedReadFn>) -> Result<Self, GpuError> {
        let requests = runner.alloc_bda_buffer(u64::from(REQUEST_BYTES))?;
        let addresses = runner.alloc_bda_buffer_with_usage(
            256 * MAX_COPIES as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        // SAFETY: mapped for its size.
        unsafe { requests.ptr.write_bytes(0, REQUEST_BYTES as usize) };
        let mut t = Self {
            shadow: vec![0; GROUP_BYTES as usize / 4],
            copies: Vec::new(),
            cur: 0,
            requests,
            addresses,
            taken: 0,
            held: Vec::new(),
            free: Vec::new(),
            by_key: HashMap::default(),
            refills: HashMap::default(),
            went: Default::default(),
            storage: Vec::new(),
            waiting: Vec::new(),
            ranges: Vec::new(),
            ends: Vec::new(),
            blocks: Vec::new(),
            spare: Vec::new(),
            again_spare: Vec::new(),
            later: Vec::new(),
            later_bases: [0; 16],
            later_bases_len: 0,
            ranges_stale: false,
            fresh: Vec::new(),
            tables: HashMap::default(),
            picked: HashMap::default(),
            drops: 0,
            age: 0,
            turn: 0,
            turn_at: Instant::now(),
            written_at: Instant::now(),
            waited_at: Instant::now(),
            waited_tick: crate::tick::Tick::now(),
            take_tick: crate::tick::Tick::now(),
            relieved: Instant::now(),
            changes: 0,
            changed: Vec::new(),
            named_full: false,
            soon: Default::default(),
            soon_at: Instant::now(),
            soon_tick: crate::tick::Tick::now(),
            leaving: Default::default(),
            reused: Default::default(),
            retired: Default::default(),
            heaps: super::heaps::HeapLooker::new(look),
        };
        t.add_copy(runner)?;
        t.fill_copy(0);
        Ok(t)
    }

    fn add_copy(&mut self, runner: &ComputeRunner) -> Result<usize, GpuError> {
        let groups = runner.alloc_small_mapped(u64::from(GROUP_BYTES))?;
        let i = self.copies.len();
        // SAFETY: `addresses` has 256 bytes for each of the MAX_COPIES.
        unsafe {
            let a = self.addresses.ptr.add(256 * i).cast::<u64>();
            a.write_volatile(groups.bda);
            a.add(1).write_volatile(self.requests.bda);
        }
        self.copies.push(TableCopy {
            groups,
            id: next_id(),
            used: false,
            retired: None,
        });
        Ok(i)
    }

    /// Writes the whole table into copy `i`.
    fn fill_copy(&mut self, i: usize) {
        // SAFETY: both hold GROUP_BYTES.
        unsafe {
            self.copies[i]
                .groups
                .ptr
                .copy_from_nonoverlapping(self.shadow.as_ptr().cast(), GROUP_BYTES as usize);
        }
    }

    /// Goes on in a new copy of the table if work not finished may read the
    /// current one: called before an entry changes or goes.
    fn fork(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        if !self.copies[self.cur].used {
            return Ok(());
        }
        if !runner.batch_pending()
            && !runner.has_in_flight()
            && runner
                .open_batches
                .load(std::sync::atomic::Ordering::Acquire)
                == 0
        {
            return Ok(());
        }
        self.copies[self.cur].retired = Some(runner.submission_mark());
        // As a mesh scratch arena: the batch being recorded is submission
        // `mark`, which has to be made and finished too.
        let idle = self.copies.iter().position(|c| {
            c.retired.is_some_and(|m| {
                runner.submission_mark() > m && runner.submissions_done_before(m + 1)
            })
        });
        let next = match idle {
            Some(i) => i,
            None if self.copies.len() < MAX_COPIES => self.add_copy(runner)?,
            None => {
                let (i, mark) = self
                    .copies
                    .iter()
                    .enumerate()
                    .filter_map(|(i, c)| Some((i, c.retired?)))
                    .min_by_key(|&(_, m)| m)
                    .expect("every other copy is retired");
                if runner.submission_mark() <= mark {
                    runner.flush_batch_async()?;
                }
                runner.wait_submissions_before(mark + 1)?;
                i
            }
        };
        let c = &mut self.copies[next];
        c.retired = None;
        c.used = false;
        // The same addresses, so sets made for the copy before stay right.
        self.cur = next;
        self.fill_copy(next);
        FORKS.fetch_add(1, Relaxed);
        Ok(())
    }

    fn put(&mut self, byte: u32, value: u32) {
        self.shadow[byte as usize / 4] = value;
        // SAFETY: inside the mapping; shaders may read the dword meanwhile.
        unsafe {
            self.copies[self.cur]
                .groups
                .ptr
                .add(byte as usize)
                .cast::<u32>()
                .write_volatile(value);
        }
    }

    /// A free cell for `key`, by the byte of its tag. `None` where all are
    /// taken, or one has the same tag and would answer for it.
    fn cell(&self, key: &Key) -> Option<u32> {
        let first = hash(key.0, &key.1) & (GROUPS - 1);
        let wanted = tag(key.0, &key.1);
        let mut free = None;
        for p in 0..PROBES {
            for c in 0..CELLS {
                let at = (first + p) * GROUP + 4 * c;
                if self.shadow[at as usize / 4 + CELLS as usize] == 0 {
                    free = free.or(Some(at));
                } else if self.shadow[at as usize / 4] == wanted {
                    return None;
                }
            }
        }
        free
    }

    /// Fills the cell of `key` with `value`: the value last.
    fn fill(&mut self, at: u32, key: &Key, value: u32) {
        self.put(at, tag(key.0, &key.1));
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.put(at + 4 * CELLS, value);
    }

    fn request_dword(&self, byte: u32) -> u32 {
        // SAFETY: inside the mapping; the GPU may write it meanwhile, so it
        // is read once, as it is.
        unsafe {
            self.requests
                .ptr
                .add(byte as usize)
                .cast::<u32>()
                .read_volatile()
        }
    }

    /// The requests shaders finished writing since the last take, the
    /// malformed left out: from the ring up to the first record not yet
    /// holding its request's tag. Hash bits are cleared when any request was
    /// found, so words a shader still misses are asked for again.
    fn take(&mut self) -> Vec<Key> {
        let count = self.request_dword(HEADER);
        if count == self.taken {
            return Vec::new();
        }
        if count.wrapping_sub(self.taken) > MAX_REQUESTS {
            self.taken = count.wrapping_sub(MAX_REQUESTS);
        }
        let mut keys = Vec::new();
        while self.taken != count {
            let at = REQUESTS + (self.taken & (MAX_REQUESTS - 1)) * RECORD;
            let number = self.taken.wrapping_add(1);
            if self.request_dword(at) != number {
                break;
            }
            let shape = self.request_dword(at + 4);
            let words = std::array::from_fn(|k| self.request_dword(at + 8 + 4 * k as u32));
            if self.request_dword(at) != number
                || self.request_dword(HEADER).wrapping_sub(self.taken) > MAX_REQUESTS
            {
                break;
            }
            if shape & 0xFF < BANKS && shape >> 8 == 8 {
                keys.push((shape & 0xFF, words));
            }
            self.taken = number;
        }
        for w in 0..REQUESTED_BITS / 32 {
            // SAFETY: inside the mapping.
            unsafe {
                self.requests
                    .ptr
                    .add((REQUESTED + 4 * w) as usize)
                    .cast::<u32>()
                    .write_volatile(0);
            }
        }
        ASKED.fetch_add(keys.len() as u64, Relaxed);
        keys
    }

    /// Entry `i` goes unless a shader still uses it: it is read as it is, and
    /// shaders that do are to ask for it ([`ASK`]).
    fn retire(&mut self, runner: &ComputeRunner, i: u32) -> Result<(), GpuError> {
        let Some(h) = &mut self.held[i as usize] else {
            return Ok(());
        };
        if h.retired.is_some() {
            return Ok(());
        }
        let Some(at) = h.cell.filter(|_| h.slot > NULL_SLOT) else {
            return self.drop_entry(runner, i);
        };
        let mark = runner.submission_mark();
        h.retired = Some(mark);
        let (key, slot) = (h.key, h.slot);
        self.retired.push_back((Instant::now(), mark, key));
        // The same image: work recorded earlier may see it.
        self.put(at + 4 * CELLS, slot | ASK);
        Ok(())
    }

    /// Entry `i` was filled again more than `limit` times with nobody asking.
    fn give_up(&mut self, runner: &ComputeRunner, i: u32, limit: u32) -> Result<(), GpuError> {
        let Some(h) = &self.held[i as usize] else {
            return Ok(());
        };
        if self.refills.len() >= 65_536 {
            self.refills.clear();
        }
        self.refills.insert(h.key, limit.saturating_mul(16));
        REFILLED_OUT.fetch_add(1, Relaxed);
        self.retire(runner, i)
    }

    /// Entry `i` is in use after all. Whether it has to be looked at.
    fn keep(&mut self, i: u32) -> bool {
        let Some(h) = &mut self.held[i as usize] else {
            return false;
        };
        h.refills = 0;
        let was_freed = std::mem::replace(&mut h.freed, false);
        let was_stale = std::mem::replace(&mut h.stale, false);
        h.again = false;
        if h.retired.take().is_none() {
            return was_freed || was_stale;
        }
        KEPT.fetch_add(1, Relaxed);
        // The last to be tried again.
        h.returned = true;
        self.age += 1;
        h.seen = self.age;
        if let Some(at) = h.cell {
            let slot = h.slot;
            self.put(at + 4 * CELLS, slot);
        }
        was_freed || was_stale
    }

    /// Drops the entries on their way out nobody asked for.
    fn drop_unasked(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        while let Some(&(at, mark, key)) = self.retired.front() {
            let i = self.by_key.get(&key).copied().filter(|&i| {
                self.held[i as usize]
                    .as_ref()
                    .is_some_and(|h| h.retired == Some(mark))
            });
            if let Some(i) = i {
                let last = mark + UNASKED_SUBMISSIONS;
                if at.elapsed() < UNASKED_FOR
                    || runner.submission_mark() <= last
                    || !runner.submissions_done_before(last + 1)
                {
                    break;
                }
                self.drop_entry(runner, i)?;
            }
            self.retired.pop_front();
        }
        Ok(())
    }

    /// Enters `key` with the image entry `old` reads, if it reads one. Its range
    /// is that of its own levels at its own address. With the old one's, the
    /// title giving back what the texture moved from, or the levels it dropped,
    /// took the new entry for one of memory given back too: no image of its own
    /// was made, and what went there next was drawn into the one it showed (run
    /// G324: skin and clothes in squares of other textures).
    fn stand_in(&mut self, runner: &ComputeRunner, old: u32, key: Key) {
        let Some(h) = &self.held[old as usize] else {
            return;
        };
        if h.stale || h.retired.is_some() {
            return;
        }
        let slot = h.slot;
        let base = ImageDescriptor::decode(key.1).base_address;
        let len = TextureCache::model(&key.1, None)
            .and_then(|m| m.footprint())
            .map_or(0x1_0000, |n| n as u64);
        let range = (base, base.saturating_add(len.max(1)));
        let dim = IMAGE_DIMS[key.0 as usize];
        if self.by_key.len() >= MAX_ENTRIES
            || h.waiting
            || slot == NULL_SLOT
            || !runner.shared.as_ref().is_some_and(|s| s.again(dim, slot))
        {
            return;
        }
        let cell = self.cell(&key);
        let i = self.free.pop().unwrap_or_else(|| {
            self.held.push(None);
            self.held.len() as u32 - 1
        });
        self.age += 1;
        self.held[i as usize] = Some(Held {
            key,
            cell,
            slot,
            range,
            own: false,
            waiting: false,
            refills: 0,
            freed: false,
            returned: self.went.remove(&key),
            stand_in: true,
            retired: None,
            stale: false,
            again: false,
            age: self.age,
            seen: self.age,
            watch_epoch: 0,
            evict_sec: 0,
        });
        self.by_key.insert(key, i);
        self.fresh.push(i);
        self.ranges_stale = true;
        if let Some(at) = cell {
            self.fill(at, &key, slot);
        }
    }

    /// Entry `i` goes.
    fn drop_entry(&mut self, runner: &ComputeRunner, i: u32) -> Result<(), GpuError> {
        if self.held[i as usize].is_none() {
            return Ok(());
        }
        self.fork(runner)?;
        let h = self.held[i as usize].take().expect("checked above");
        if let Some(at) = h.cell {
            self.put(at + 4 * CELLS, 0);
            self.put(at, 0);
        }
        if let Some(s) = &runner.shared {
            s.release(runner, IMAGE_DIMS[h.key.0 as usize], h.slot);
        }
        self.by_key.remove(&h.key);
        self.free.push(i);
        self.ranges_stale = true;
        self.drops += 1;
        DROPPED.fetch_add(1, Relaxed);
        Ok(())
    }

    /// The entry of `key`, as [`Self::still_there`] asks for it.
    fn name(&self, key: &Key) -> (u32, u64) {
        let named = self.by_key.get(key).and_then(|&i| {
            let h = self.held[i as usize].as_ref()?;
            Some((i, h.age))
        });
        named.unwrap_or(NOT_THERE)
    }

    /// Whether all of `names` are there and none is on its way out; if so
    /// they count as asked for, as [`Self::keep`] has it. Any entry's going
    /// used to send every table and material through `enter` again: 1,900
    /// went in 15 s of run G318, and 84,000 materials were entered anew.
    fn still_there(&mut self, names: &[(u32, u64)]) -> bool {
        let there = names.iter().all(|&(i, age)| {
            let h = self.held.get(i as usize).and_then(Option::as_ref);
            h.is_some_and(|h| h.age == age && h.retired.is_none())
        });
        if there {
            for &(i, _) in names {
                if let Some(h) = &mut self.held[i as usize] {
                    h.refills = 0;
                    h.freed = false;
                }
            }
        }
        there
    }

    /// Closes the gaps once most of `held` is gaps: what walks it would
    /// go on paying for the largest scene so far.
    fn compact(&mut self) {
        if self.held.len() < 1024 || self.free.len() * 2 < self.held.len() {
            return;
        }
        self.held.retain(Option::is_some);
        self.held.shrink_to(2 * self.held.len());
        self.free.clear();
        self.waiting.clear();
        for (i, h) in (0u32..).zip(self.held.iter().flatten()) {
            self.by_key.insert(h.key, i);
            if h.waiting {
                self.waiting.push(i);
            }
        }
        self.turn = 0;
        // Every index changed: all rows are made anew.
        self.ranges.clear();
        self.fresh = (0..self.held.len() as u32).collect();
        self.ranges_stale = true;
    }

    /// As [`Self::drop_least`], but none a shader still reads: each is on its
    /// way out ([`Self::retire`]) and stays if one asks for it. Dropped at
    /// once, for want of memory, those in use read as black for the two or
    /// three frames until they were back, 1 in 32 of all every second (run
    /// G315: 6,400 in 15 s, and objects flashed black).
    fn retire_least(&mut self, runner: &ComputeRunner, part: usize) -> Result<(), GpuError> {
        let all: Vec<(Worth, u64, u32)> = (0u32..)
            .zip(&self.held)
            .filter_map(|(i, h)| {
                let h = h.as_ref().filter(|h| h.retired.is_none())?;
                Some((h.worth(), h.seen, i))
            })
            .collect();
        for i in least_missed(all, part) {
            self.retire(runner, i)?;
        }
        Ok(())
    }

    /// One of every `part` entries goes, those least missed.
    fn drop_least(&mut self, runner: &ComputeRunner, part: usize) -> Result<(), GpuError> {
        let all: Vec<(Worth, u64, u32)> = (0u32..)
            .zip(&self.held)
            .filter_map(|(i, h)| h.as_ref().map(|h| (h.worth(), h.seen, i)))
            .collect();
        let of = |w: Worth| all.iter().filter(|e| e.0 == w).count();
        let kinds = [Worth::Nothing, Worth::Freed, Worth::Unknown, Worth::InUse].map(of);
        let gone = least_missed(all, part);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if part < 32 && SAID.fetch_add(1, Relaxed) < 32 {
            eprintln!(
                "[strata-gpu] looked-up T#s: {} go; of all, {} read nothing, {} freed, {} once \
                 asked for, {} asked for again",
                gone.len(),
                kinds[0],
                kinds[1],
                kinds[2],
                kinds[3]
            );
        }
        for i in gone {
            if let Some(h) = &self.held[i as usize]
                && h.worth() > Worth::Freed
            {
                if self.went.len() >= 4 * MAX_ENTRIES {
                    self.went.clear();
                }
                self.went.insert(h.key);
            }
            self.drop_entry(runner, i)?;
        }
        Ok(())
    }

    /// The entries whose memory overlaps `base..base + len`, into `out`.
    fn over(&mut self, base: u64, len: u64, out: &mut Vec<u32>) {
        if std::mem::take(&mut self.ranges_stale) {
            let held = &self.held;
            refresh_rows(&mut self.ranges, &mut self.ends, &mut self.fresh, |i| {
                let h = held.get(i as usize)?.as_ref()?;
                Some((h.range.0, h.range.1, h.age))
            });
            block_ends(&self.ranges, &mut self.blocks);
        }
        rows_over(&self.ranges, &self.ends, &self.blocks, base, len, out);
    }

    fn free_buffers(self, runner: &ComputeRunner) {
        if let Some(s) = &runner.shared {
            for h in self.held.iter().flatten() {
                s.release(runner, IMAGE_DIMS[h.key.0 as usize], h.slot);
            }
        }
        for b in self
            .copies
            .into_iter()
            .map(|c| c.groups)
            .chain([self.requests, self.addresses])
        {
            runner.free_bda_buffer(b);
        }
    }
}

/// Ranges noted at most, each once, before all memory counts as touched.
/// 4,096 with repeats were too few for one frame of run G287: every entry
/// was looked at again in each.
const MAX_TOUCHED: usize = 1 << 16;

fn note_touched(touched: &mut Vec<(u64, u64)>, base: u64, len: u64) {
    if touched.len() >= 4096 && touched.len().is_power_of_two() {
        touched.sort_unstable();
        touched.dedup();
        if touched.len() >= MAX_TOUCHED {
            // Nothing looked T#s up for long: all of them, then.
            touched.clear();
            touched.push((0, u64::MAX));
        }
    }
    touched.push((base, len));
}

/// An entry's memory: start, end, index, and the entry's `age`, which no
/// other entry has.
type Row = (u64, u64, u32, u64);

/// Brings `rows`, in order of their starts, and `ends`, the largest end up
/// to each, up to date: rows of entries that went leave, the others take the
/// entry's end (an entry's start never changes), and those of the entries in
/// `fresh` come in. Sorting all of them again at every change was a twentieth
/// of the replay thread with 47,000 entries (run G295).
fn refresh_rows(
    rows: &mut Vec<Row>,
    ends: &mut Vec<u64>,
    fresh: &mut Vec<u32>,
    entry: impl Fn(u32) -> Option<(u64, u64, u64)>,
) {
    rows.retain_mut(|r| match entry(r.2) {
        Some((_, end, age)) if age == r.3 => {
            r.1 = end;
            true
        }
        _ => false,
    });
    if !fresh.is_empty() {
        fresh.sort_unstable();
        fresh.dedup();
        let old = rows.len();
        for i in fresh.drain(..) {
            if let Some((start, end, age)) = entry(i) {
                rows.push((start, end, i, age));
            }
        }
        rows[old..].sort_unstable_by_key(|r| r.0);
        // Two ordered runs: the stable sort merges them.
        rows.sort_by_key(|r| r.0);
    }
    ends.clear();
    let mut most = 0;
    ends.extend(rows.iter().map(|r| {
        most = most.max(r.1);
        most
    }));
}

const BLOCK_ROWS: usize = 64;

fn block_ends(rows: &[Row], blocks: &mut Vec<u64>) {
    blocks.clear();
    blocks.extend(
        rows.chunks(BLOCK_ROWS)
            .map(|c| c.iter().fold(0, |most, r| most.max(r.1))),
    );
}

/// The index of each row that overlaps `base..base + len`, the last first,
/// into `out`. One entry of a gigabyte early in the list (junk words name
/// such) keeps `ends` high for all that follow, and each search then walked
/// every row: a block none of whose rows reaches `base` is passed over.
fn rows_over(rows: &[Row], ends: &[u64], blocks: &[u64], base: u64, len: u64, out: &mut Vec<u32>) {
    let end = base.saturating_add(len.max(1));
    let mut i = rows.partition_point(|r| r.0 < end);
    while i > 0 && ends[i - 1] > base {
        let block = (i - 1) / BLOCK_ROWS;
        let first = block * BLOCK_ROWS;
        if blocks[block] > base {
            out.extend(
                rows[first..i]
                    .iter()
                    .rev()
                    .filter(|r| r.1 > base)
                    .map(|r| r.2),
            );
        }
        i = first;
    }
}

/// Moves the ranges of the images being drawn to (those starting at `bases`)
/// from `touched` to `later`, each once. Every draw of a pass touches all its
/// targets again: kept as often as that, the list was thousands long by the
/// end of a pass of a thousand draws, and each draw went through it.
fn set_aside(touched: &mut Vec<(u64, u64)>, bases: &[u64], later: &mut Vec<(u64, u64)>) {
    touched.retain(|r| {
        let target = bases.contains(&r.0);
        if target && !later.contains(r) {
            later.push(*r);
        }
        !target
    });
}

/// Sorts `ranges` and makes one of those that overlap or touch: a row
/// overlaps one of the result exactly where it overlapped one of `ranges`.
fn unite(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, kept| {
        let kept_end = kept.0.saturating_add(kept.1.max(1));
        if next.0 > kept_end {
            return false;
        }
        kept.1 = kept_end.max(next.0.saturating_add(next.1.max(1))) - kept.0;
        true
    });
}

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Relaxed)
}

impl TextureCache {
    /// Something happened to `base..base + len` that may change which image
    /// a T# of that memory reads.
    pub(super) fn touch(&mut self, base: u64, len: u64) {
        self.stamps.note(base, len);
        if !self.lookup_on || self.touched.last() == Some(&(base, len)) {
            return;
        }
        note_touched(&mut self.touched, base, len);
    }

    /// Drains `self.lookup_freed` and marks overlapping table entries as freed.
    fn apply_lookup_freed(&mut self, t: &mut LookupTable) {
        let mut gone: Vec<u32> = Vec::new();
        for (base, len) in std::mem::take(&mut self.lookup_freed) {
            t.over(base, len, &mut gone);
        }
        for i in gone {
            if let Some(h) = &mut t.held[i as usize] {
                h.freed = true;
            }
        }
    }

    /// Takes what shaders asked for since the last draw. Called before a
    /// draw or dispatch that looks T#s up, and [`Self::lookup_ref`] after its
    /// other images are bound.
    pub fn lookup_begin(
        &mut self,
        runner: &ComputeRunner,
        read: ReadFn<'_>,
    ) -> Result<(), GpuError> {
        let mut t = match self.lookup.take() {
            Some(t) => t,
            None => {
                self.lookup_on = true;
                Box::new(LookupTable::new(runner, self.heap_read.clone())?)
            }
        };
        // Apply pending frees before `enter_written` so a recycled address's
        // old free notification cannot poison a newly entered stand-in.
        let had_frees = !self.lookup_freed.is_empty();
        if had_frees {
            self.apply_lookup_freed(&mut t);
        }
        let has_same = super::heaps::has_same();
        if !cfg!(test)
            && !had_frees
            && !has_same
            && t.take_tick.elapsed() < Duration::from_micros(250)
        {
            self.lookup = Some(t);
            return Ok(());
        }
        t.take_tick = crate::tick::Tick::now();
        let mut done = Ok(());
        for key in t.take() {
            if !t.by_key.contains_key(&key)
                && (t.went.contains(&key) || t.refills.contains_key(&key))
            {
                ASKED_AGAIN.fetch_add(1, Relaxed);
            }
            if done.is_ok() {
                done = self.enter(runner, read, &mut t, key);
            }
        }
        let needs_written = has_same
            || t.heaps.has_pending()
            || !t.leaving.is_empty()
            || !t.reused.is_empty()
            || !t.soon.is_empty();
        if done.is_ok() && needs_written {
            done = self.enter_written(runner, read, &mut t);
        }
        self.lookup = Some(t);
        done
    }

    /// Takes in the streamed T#s the title put in its descriptor heaps since
    /// the last look ([`super::heaps`]), before a shader asks for them. One
    /// that names a texture in use by other levels reads the image that is
    /// there until its own is made; the images are made in turn, for a share
    /// of the time ([`SOON_FOR`]).
    fn enter_written(
        &mut self,
        runner: &ComputeRunner,
        read: ReadFn<'_>,
        t: &mut LookupTable,
    ) -> Result<(), GpuError> {
        // Told first: a look that finds the same ones finds them entered.
        let mut news = super::heaps::told();
        news.extend(t.heaps.due(read));
        for super::heaps::News {
            change: c,
            new,
            same,
        } in news
        {
            let mut replaced = false;
            if same {
                for bank in (0..BANKS).filter(|&b| b != STORAGE) {
                    let Some(&old) = t.by_key.get(&(bank, c.was)) else {
                        continue;
                    };
                    replaced = true;
                    if let Some(h) = &mut t.held[old as usize] {
                        h.freed = true;
                    }
                    t.leaving.push_back((Instant::now(), (bank, c.was)));
                    let key = (bank, c.is);
                    if t.by_key.contains_key(&key) {
                        // In use again.
                        self.enter(runner, read, t, key)?;
                    } else {
                        super::heaps::entered(true);
                        t.stand_in(runner, old, key);
                        // One that moved goes first: the image it shows is
                        // the next texture's once its old memory has one.
                        if c.was[0] == c.is[0] {
                            t.soon.push_back(key);
                        } else {
                            t.soon.push_front(key);
                        }
                    }
                }
            }
            // Written into a heap again: it is in use, whatever became of its
            // memory in between.
            for bank in (0..BANKS).filter(|&b| b != STORAGE) {
                let key = (bank, c.is);
                let gone = |h: &Held| h.freed || h.retired.is_some();
                if let Some(&i) = t.by_key.get(&key)
                    && t.held[i as usize].as_ref().is_some_and(gone)
                {
                    self.enter(runner, read, t, key)?;
                }
            }
            if replaced || !new {
                continue;
            }
            let dim = match ImageDescriptor::decode(c.is).kind {
                ImageKind::Tex2D => strata_shader::resource::ImageDim::D2,
                ImageKind::Tex2DArray => strata_shader::resource::ImageDim::D2Array,
                _ => continue,
            };
            if self.pressure || t.by_key.len() >= MAX_ENTRIES / 4 * 3 || t.soon.len() >= SOON_MOST {
                super::heaps::passed_over();
                continue;
            }
            t.soon.push_back((bank_of(dim), c.is));
        }
        if t.soon_tick.elapsed() < SOON_EVERY {
            return Ok(());
        }
        let now = Instant::now();
        if now.duration_since(t.soon_at) < SOON_EVERY {
            return Ok(());
        }
        while let Some(&(at, key)) = t.leaving.front()
            && now.duration_since(at) >= LEAVES_AFTER
        {
            t.leaving.pop_front();
            if let Some(&i) = t.by_key.get(&key)
                && t.held[i as usize].as_ref().is_some_and(|h| h.freed)
            {
                t.retire(runner, i)?;
            }
        }
        t.drop_unasked(runner)?;
        // Where a scene begins hundreds wait, and those not made in time are
        // black until asked for (run G322: 200 to 400): more of the time then.
        let share = if t.soon.len() + t.reused.len() > SOON_MANY {
            SOON_FOR_MANY
        } else {
            SOON_FOR
        };
        while let Some(&(at, key)) = t.reused.front()
            && now.duration_since(at) >= REUSED_AFTER
            && now.elapsed() < share / 2
        {
            t.reused.pop_front();
            let Some(&i) = t.by_key.get(&key) else {
                continue;
            };
            let Some(h) = t.held[i as usize].as_mut().filter(|h| h.again) else {
                continue;
            };
            h.stale = false;
            self.check_entry(runner, read, t, i)?;
            // Nothing to read there: a shader that does asks.
            if let Some(h) = &mut t.held[i as usize]
                && h.retired.is_some()
                && h.slot == NULL_SLOT
            {
                t.drop_entry(runner, i)?;
            }
        }
        while let Some(key) = t.soon.pop_front() {
            match t.by_key.get(&key).copied() {
                Some(i) => {
                    let h = t.held[i as usize].as_ref();
                    match h.filter(|h| h.stand_in).map(|h| h.freed) {
                        Some(false) => self.check_entry(runner, read, t, i)?,
                        // Given back before its image was made: a shader that
                        // still reads it asks, and it is looked at then.
                        Some(true) => {
                            if let Some(h) = &mut t.held[i as usize] {
                                h.stale = true;
                            }
                            t.retire(runner, i)?;
                        }
                        None => {}
                    }
                }
                None => {
                    super::heaps::entered(false);
                    self.enter(runner, read, t, key)?;
                }
            }
            if now.elapsed() >= share {
                break;
            }
        }
        t.soon_at = Instant::now();
        t.soon_tick = crate::tick::Tick::now();
        Ok(())
    }

    /// Enters the T#s among `words`, the descriptor table at `addr` a shader
    /// reads images of class `dim` from.
    pub fn lookup_table(
        &mut self,
        runner: &ComputeRunner,
        read: ReadFn<'_>,
        dim: ImageDim,
        addr: u64,
        words: &[u32; 8 * TABLE_SLOTS as usize],
    ) -> Result<(), GpuError> {
        let mut t = self.lookup.take().expect("after lookup_begin");
        let at = (addr, bank_of(dim));
        let mut done = Ok(());
        let drops = t.drops;
        let h = words_hash(words);
        // Fast path: unchanged table with valid drops generation — borrow
        // `e.names` directly with zero Vec take/re-insert or double lookup.
        if let Some(e) = t
            .tables
            .get(&at)
            .filter(|e| e.hash == h && e.drops == drops && e.words == *words)
        {
            self.note_run_entries(&e.names);
            self.lookup = Some(t);
            return Ok(());
        }
        let same = t
            .tables
            .get_mut(&at)
            .filter(|e| e.hash == h && e.words == *words);
        let known = same.map(|e| std::mem::take(&mut e.names));
        let names = match known {
            Some(names) if t.still_there(&names) => names,
            _ => {
                let mut keys = Vec::with_capacity(TABLE_SLOTS as usize);
                for w in words.as_chunks::<8>().0 {
                    if !null(w) && done.is_ok() {
                        done = self.enter(runner, read, &mut t, (at.1, *w));
                        if at.1 != STORAGE {
                            keys.push((at.1, *w));
                        }
                    }
                }
                if t.tables.len() >= 8192 {
                    t.tables.clear();
                }
                let e = Entered {
                    hash: h,
                    words: *words,
                    names: Names::new(),
                    drops: 0,
                };
                t.tables.insert(at, e);
                keys.iter().map(|k| t.name(k)).collect()
            }
        };
        self.note_run_entries(&names);
        let drops = t.drops;
        if done.is_err() {
            t.tables.remove(&at);
        } else if let Some(e) = t.tables.get_mut(&at) {
            (e.names, e.drops) = (names, drops);
        }
        self.lookup = Some(t);
        done
    }

    /// Enters T# `t`, which stands at `addr` and the next draw's shader will
    /// pick by a number the host read too. (Left to the shader to ask for, a
    /// material not seen before is black for its first two or three frames:
    /// the doors and windows of run G311, metal of no colour.)
    pub fn lookup_picked(
        &mut self,
        runner: &ComputeRunner,
        read: ReadFn<'_>,
        dim: ImageDim,
        addr: u64,
        t: &[u32; 8],
    ) -> Result<(), GpuError> {
        let mut table = self.lookup.take().expect("after lookup_begin");
        let at = (addr, bank_of(dim));
        let mut done = Ok(());
        let drops = table.drops;
        let h = words_hash(t);
        let known = table
            .picked
            .get(&at)
            .filter(|e| e.hash == h && e.words == *t);
        let mut there = known.is_some_and(|e| e.drops == drops);
        if let Some(name) = known.filter(|_| !there).map(|e| e.names.first().copied()) {
            there = table.still_there(name.as_slice());
            if let Some(e) = table.picked.get_mut(&at).filter(|_| there) {
                e.drops = drops;
            }
        }
        if !there {
            let mut names = Names::new();
            if !null(t) && super::implausible_sampled_t(t).is_none() {
                PICKED.fetch_add(1, Relaxed);
                done = self.enter(runner, read, &mut table, (at.1, *t));
                if at.1 != STORAGE {
                    names = vec![table.name(&(at.1, *t))];
                }
            }
            if table.picked.len() >= 1 << 16 {
                table.picked.clear();
            }
            let e = Entered {
                hash: h,
                words: *t,
                names,
                drops: table.drops,
            };
            table.picked.insert(at, e);
        }
        self.lookup = Some(table);
        done
    }

    /// How often an entry went: one a draw put in is there while this stands.
    pub(super) fn lookup_drops(&self) -> u64 {
        self.lookup.as_ref().map_or(0, |t| t.drops)
    }

    /// Whether the entries a draw's tables put in still are, though others
    /// went.
    pub(super) fn lookup_still_there(&mut self, names: &[(u32, u64)]) -> bool {
        match &mut self.lookup {
            Some(t) => t.still_there(names),
            None => names.is_empty(),
        }
    }

    /// As if memory ran short: one of every `part` entries is put on its way
    /// out (tests).
    #[doc(hidden)]
    pub fn relieve_looked_up(
        &mut self,
        runner: &ComputeRunner,
        part: usize,
    ) -> Result<(), GpuError> {
        match &mut self.lookup {
            Some(t) => t.retire_least(runner, part),
            None => Ok(()),
        }
    }

    /// Puts every entry on its way out (tests).
    #[doc(hidden)]
    pub fn retire_looked_up(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        if let Some(t) = &mut self.lookup {
            for i in 0..t.held.len() as u32 {
                t.retire(runner, i)?;
            }
        }
        Ok(())
    }

    /// What a shader that looks T# `words` up gets (captures).
    pub fn looked_up_state(&self, dim: ImageDim, words: [u32; 8]) -> &'static str {
        let held = self.lookup.as_ref().and_then(|t| {
            let i = *t.by_key.get(&(bank_of(dim), words))?;
            t.held[i as usize].as_ref()
        });
        match held {
            None => "not entered",
            Some(h) if h.waiting => "placeholder, upload under way",
            Some(h) if h.slot == NULL_SLOT => "null view",
            Some(h) if h.slot == 0 => "not filled",
            Some(_) => "image",
        }
    }

    /// The storage T#s shaders looked up, by position.
    pub fn lookup_storage(&self) -> &[[u32; 8]] {
        self.lookup.as_ref().map_or(&[], |t| &t.storage)
    }

    /// Brings the table up to date and gives what the draw's set points at.
    /// `targets`: T#s the draw renders to; an entry of the same memory waits
    /// until something else is drawn (a draw does not read its own target).
    pub fn lookup_ref(
        &mut self,
        runner: &ComputeRunner,
        read: ReadFn<'_>,
        targets: &[[u32; 8]],
    ) -> Result<LookupRef, GpuError> {
        let mut t = self.lookup.take().expect("after lookup_begin");
        let done = self.catch_up(runner, read, &mut t, targets);
        let c = &mut t.copies[t.cur];
        c.used = true;
        let r = LookupRef {
            buffer: t.addresses.buffer,
            offset: 256 * t.cur as u64,
            id: c.id,
        };
        self.lookup = Some(t);
        done.map(|()| r)
    }

    fn enter(
        &mut self,
        runner: &ComputeRunner,
        read: ReadFn<'_>,
        t: &mut LookupTable,
        key: Key,
    ) -> Result<(), GpuError> {
        self.lookup_check_seq = self.lookup_check_seq.wrapping_add(1);
        if key.0 == STORAGE {
            if t.storage.contains(&key.1) || t.storage.len() >= DYN_SLOTS as usize {
                return Ok(());
            }
            if let Some(at) = t.cell(&key) {
                t.storage.push(key.1);
                t.fill(at, &key, t.storage.len() as u32);
            }
            return Ok(());
        }
        if let Some(&i) = t.by_key.get(&key) {
            return if t.keep(i) {
                self.check_entry(runner, read, t, i)
            } else {
                Ok(())
            };
        }
        if t.by_key.len() >= MAX_ENTRIES {
            t.drop_least(runner, 8)?;
        }
        let i = t.free.pop().unwrap_or_else(|| {
            t.held.push(None);
            t.held.len() as u32 - 1
        });
        let cell = t.cell(&key);
        if cell.is_none() && !std::mem::replace(&mut t.named_full, true) {
            eprintln!(
                "[strata-gpu] no cell for looked-up T# {:08x?} ({} entries)",
                key.1,
                t.by_key.len()
            );
        }
        t.age += 1;
        let base = ImageDescriptor::decode(key.1).base_address;
        t.held[i as usize] = Some(Held {
            key,
            cell,
            slot: 0,
            range: (base, base.saturating_add(0x1_0000)),
            own: false,
            waiting: false,
            refills: 0,
            freed: false,
            returned: t.went.remove(&key),
            stand_in: false,
            retired: None,
            stale: false,
            again: false,
            age: t.age,
            seen: t.age,
            watch_epoch: 0,
            evict_sec: 0,
        });
        t.by_key.insert(key, i);
        t.fresh.push(i);
        t.ranges_stale = true;
        self.check_entry(runner, read, t, i)
    }

    /// Finds the image entry `i` reads now, and names it in the table.
    fn check_entry(
        &mut self,
        runner: &ComputeRunner,
        read: ReadFn<'_>,
        t: &mut LookupTable,
        i: u32,
    ) -> Result<(), GpuError> {
        let Some(h) = &mut t.held[i as usize] else {
            return Ok(());
        };
        h.stand_in = false;
        CHECKS.fetch_add(1, Relaxed);
        let (bank, words) = h.key;
        let dim = IMAGE_DIMS[bank as usize];
        let new = h.slot == 0;
        let k = key(&words, None);
        // Fast path: already-bound clean entry with unchanged watch and no
        // overlapping late write-backs. Skips `sampled_view` and the
        // `shared.acquire` + `shared.release` mutex round-trip.
        let cur_watch_ep = super::current_watch_epoch();
        let fast_slot = if !new
            && h.own
            && h.slot > NULL_SLOT
            && !h.waiting
            && !h.freed
            && h.retired.is_none()
            && let Some(e) = self.textures.get(&k)
            && !e.dirty
            && e.clean_epoch == self.bind_epoch
            && e.pending.is_none()
            && match (e.watch, WATCH.get().copied()) {
                (Some((tok, _)), Some(w)) => {
                    (cur_watch_ep != 0 && (tok & 1) == 0 && h.watch_epoch == cur_watch_ep)
                        || (w.token)(e.base_address, e.footprint as u64) == Some(tok)
                }
                (None, Some(_)) => false,
                (_, None) => true,
            }
            && (self.late_write_backs.is_empty()
                || e.base_address >= self.late_wb_max
                || e.base_address.saturating_add(e.footprint as u64) <= self.late_wb_min)
        {
            Some(e.slot)
        } else {
            None
        };
        if let Some(slot) = fast_slot {
            h.watch_epoch = cur_watch_ep;
            if h.evict_sec != self.clock_sec {
                h.evict_sec = self.clock_sec;
                self.evictor.on_gpu_read(slot, self.clock_sec);
            }
            return Ok(());
        }
        // Its image was evicted: made again at once while there is room (the
        // shaders that read it would show black first), else only if a shader
        // still asks.
        let evicted = h.own && !self.textures.contains_key(&k);
        if evicted && (self.pressure || h.freed || h.retired.is_some()) {
            return t.drop_entry(runner, i);
        }
        let state = |e: &Entry| (e.reuploads, e.wb_synced_gen);
        let before = self.textures.get(&k).map(state);
        let junk = super::implausible_sampled_t(&words);
        if let (true, false, Some(why)) = (new, null(&words), junk) {
            super::note_refused_t(&words, why);
        }
        let view = if null(&words) || junk.is_some() {
            None
        } else {
            self.sampled_view(runner, words, dim, read, false).ok()
        };
        let entry = self.textures.get(&k);
        let filled = evicted || before.is_some() && entry.map(state) != before;
        let limit = *t.refills.get(&(bank, words)).unwrap_or(&REFILLS);
        let h = t.held[i as usize].as_mut().expect("checked above");
        if filled {
            h.refills += 1;
        }
        let too_often = filled && h.refills > limit;
        h.own = entry.is_some();
        let was_waiting =
            std::mem::replace(&mut h.waiting, entry.is_some_and(|e| e.pending.is_some()));
        if h.waiting && !was_waiting {
            t.waiting.push(i);
        }
        let len = match entry {
            Some(e) => (e.footprint as u64).max(e.tight_len),
            None if new && view.is_some() => Self::model(&words, None)
                .and_then(|m| self.span(&m))
                .map_or(0x1_0000, |n| n as u64),
            None => h.range.1 - h.range.0,
        };
        let range = (h.range.0, h.range.0.saturating_add(len.max(1)));
        if range != h.range {
            h.range = range;
            t.ranges_stale = true;
        }
        let (at, old) = (h.cell, h.slot);
        let slot = match (view, &runner.shared) {
            (Some(v), Some(s)) => match s.acquire(runner, v, dim) {
                Some(slot) => slot,
                None => {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| eprintln!("[strata-gpu] the shared image table is full"));
                    // Looked at again in its turn; not at every draw.
                    NULL_SLOT
                }
            },
            _ => NULL_SLOT,
        };
        if slot == old {
            // Named once by this entry, as before.
            if let Some(s) = &runner.shared {
                s.release(runner, dim, slot);
            }
            return if too_often {
                t.give_up(runner, i, limit)
            } else {
                Ok(())
            };
        }
        // Better than a placeholder for the draws before too.
        if !new && !was_waiting && old != NULL_SLOT {
            t.fork(runner)?;
        }
        let h = t.held[i as usize].as_mut().expect("checked above");
        h.slot = slot;
        let ask = if h.retired.is_some() && slot > NULL_SLOT {
            ASK
        } else {
            0
        };
        if let Some(at) = at {
            t.fill(at, &(bank, words), slot | ask);
        }
        if let Some(s) = &runner.shared {
            s.release(runner, dim, old);
        }
        if too_often {
            return t.give_up(runner, i, limit);
        }
        Ok(())
    }

    /// Looks again at the entries something happened to.
    fn catch_up(
        &mut self,
        runner: &ComputeRunner,
        read: ReadFn<'_>,
        t: &mut LookupTable,
        targets: &[[u32; 8]],
    ) -> Result<(), GpuError> {
        let logged = match &self.dirty {
            Some(q) => !q.is_empty(),
            None => crate::dirty_log::sharded_generation() != self.last_dirty_gen,
        };
        let mut bases = [0u64; 16];
        let bases_len = targets.len().min(bases.len());
        for (b, w) in bases[..bases_len].iter_mut().zip(targets) {
            *b = ImageDescriptor::decode(*w).base_address;
        }
        let bases_slice = &bases[..bases_len];
        let same_later_targets =
            t.later.is_empty() || &t.later_bases[..t.later_bases_len] == bases_slice;
        // Fast path: nothing logged, no touched ranges, no pressure, no pending
        // frees, `later` still belongs to the same render-pass targets, and
        // `whose_turn` is not due yet.
        if !logged
            && self.touched.is_empty()
            && same_later_targets
            && !self.pressure
            && self.lookup_freed.is_empty()
            && t.waiting.is_empty()
            && t.waited_tick.elapsed() < Duration::from_millis(1)
        {
            ENTRIES.store(t.by_key.len() as u64, Relaxed);
            return Ok(());
        }
        if logged {
            self.apply_dirty_log();
        }
        self.lookup_check_seq = self.lookup_check_seq.wrapping_add(1);
        // Entries keep their images from going idle, used or not. Short of
        // memory, the least missed go: a shader still using one asks for it, and
        // the image is there unless it was idle.
        if self.pressure && t.relieved.elapsed() >= Duration::from_secs(1) {
            t.relieved = Instant::now();
            t.retire_least(runner, 32)?;
        }
        t.compact();
        if !self.lookup_freed.is_empty() {
            self.apply_lookup_freed(t);
        }
        let mut later = std::mem::take(&mut t.later);
        if !later.is_empty() {
            self.touched.append(&mut later);
        }
        let mut again = std::mem::take(&mut t.again_spare);
        again.clear();
        // Checking an entry may drop another's image.
        for round in 0..4 {
            // The two lists keep their room: a new one at each draw grew
            // by reallocation each time.
            let mut touched = std::mem::take(&mut t.spare);
            std::mem::swap(&mut touched, &mut self.touched);
            set_aside(&mut touched, bases_slice, &mut later);
            unite(&mut touched);
            for &(base, len) in &touched {
                t.over(base, len, &mut again);
            }
            touched.clear();
            t.spare = touched;
            TOUCHED.fetch_add(again.len() as u64, Relaxed);
            if round == 0 {
                self.whose_turn(t, &mut again);
            }
            if again.is_empty() {
                break;
            }
            again.sort_unstable();
            again.dedup();
            for i in again.drain(..) {
                // The title gave this memory back, or the T# other levels,
                // and something else is written there now: it was copied for
                // nobody, again and again (run G301: 22,000 copies in 15 s).
                // It stays as it was until it is known whether a shader still
                // reads the T#.
                let Some(h) = &mut t.held[i as usize] else {
                    continue;
                };
                if h.waiting && !h.freed {
                    self.check_entry(runner, read, t, i)?;
                } else if h.freed || h.retired.is_some() {
                    h.stale = true;
                    // Mostly it is another texture of the same size and
                    // format, and the shaders of the next frame read it: read
                    // as it was until they asked, it was the old one for two
                    // or three frames (run G322: 100 in 15 s where the scene
                    // changes). Once, when its memory is quiet.
                    if !h.again {
                        h.again = true;
                        t.reused.push_back((Instant::now(), h.key));
                    }
                    let k = key(&h.key.1, None);
                    if h.own && !self.textures.contains_key(&k) {
                        t.drop_entry(runner, i)?;
                    } else {
                        t.retire(runner, i)?;
                    }
                } else {
                    self.check_entry(runner, read, t, i)?;
                }
            }
        }
        again.clear();
        t.again_spare = again;
        t.later = later;
        t.later_bases[..bases_len].copy_from_slice(bases_slice);
        t.later_bases_len = bases_len;
        ENTRIES.store(t.by_key.len() as u64, Relaxed);
        Ok(())
    }

    /// The entries no event names: those whose memory the watch saw written,
    /// uploads not done, and a few of all in turn.
    fn whose_turn(&mut self, t: &mut LookupTable, out: &mut Vec<u32>) {
        if t.held.is_empty() || t.waited_tick.elapsed() < Duration::from_millis(1) {
            return;
        }
        let now = Instant::now();
        t.waited_tick = crate::tick::Tick::now();
        if now.duration_since(t.waited_at) < Duration::from_millis(1) {
            return;
        }
        t.waited_at = now;
        if let Some(w) = WATCH.get()
            && now.duration_since(t.written_at) >= WRITTEN_EVERY
        {
            t.written_at = now;
            let mut changed = std::mem::take(&mut t.changed);
            t.changes = (w.changes)(t.changes, &mut changed);
            if changed.iter().any(|&(_, len)| len == u64::MAX) {
                ALL_MEMORY.fetch_add(1, Relaxed);
            }
            unite(&mut changed);
            let n = out.len();
            for (base, len) in changed.drain(..) {
                t.over(base, len, out);
            }
            t.changed = changed;
            WRITTEN.fetch_add((out.len() - n) as u64, Relaxed);
        }
        let held = &t.held;
        t.waiting.retain(|&i| {
            let h = held.get(i as usize).and_then(|h| h.as_ref());
            h.is_some_and(|h| h.waiting)
        });
        out.extend(&t.waiting);
        if now.duration_since(t.turn_at) < TURN_EVERY {
            return;
        }
        t.turn_at = now;
        for _ in 0..TURNS.min(t.held.len()) {
            t.turn = (t.turn + 1) % t.held.len();
            if t.held[t.turn].is_some() {
                out.push(t.turn as u32);
            }
        }
    }

    /// Lets the table go (its images are about to).
    pub(super) fn destroy_lookup(&mut self, runner: &ComputeRunner) {
        if let Some(t) = self.lookup.take() {
            t.free_buffers(runner);
        }
        self.lookup_on = false;
        self.touched.clear();
        self.lookup_freed.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_of_many_draws_keeps_each_target_once() {
        let mut touched = Vec::new();
        let mut later = Vec::new();
        for draw in 0..1000 {
            touched.extend([(0x1000, 16), (0x2000, 16), (0x9000 + draw, 4)]);
            later.clear();
            set_aside(&mut touched, &[0x1000, 0x2000], &mut later);
            assert_eq!(touched, [(0x9000 + draw, 4)]);
            touched.clear();
            touched.append(&mut later);
            assert_eq!(touched, [(0x1000, 16), (0x2000, 16)]);
        }
        // Another pass begins: they are looked at now.
        set_aside(&mut touched, &[0x3000], &mut later);
        assert_eq!(touched.len(), 2);
        assert!(later.is_empty());
    }

    #[test]
    fn rows_follow_entries_that_come_grow_and_go() {
        // (start, end, age) by index, as `held` has them.
        type Held = Vec<Option<(u64, u64, u64)>>;
        fn check(held: &Held, rows: &mut Vec<Row>, ends: &mut Vec<u64>, fresh: &mut Vec<u32>) {
            refresh_rows(rows, ends, fresh, |i| {
                held.get(i as usize).copied().flatten()
            });
            assert!(rows.windows(2).all(|w| w[0].0 <= w[1].0), "by start");
            let mut got: Vec<Row> = rows.clone();
            got.sort_unstable();
            let mut all: Vec<Row> = (0u32..)
                .zip(held)
                .filter_map(|(i, h)| h.map(|(s, e, a)| (s, e, i, a)))
                .collect();
            all.sort_unstable();
            assert_eq!(got, all);
            let mut most = 0;
            for (r, &e) in rows.iter().zip(ends.iter()) {
                most = most.max(r.1);
                assert_eq!(e, most);
            }
            assert_eq!(rows.len(), ends.len());
        }
        let (mut held, mut rows, mut ends, mut fresh): (Held, Vec<Row>, Vec<u64>, Vec<u32>) =
            Default::default();
        let mut age = 0;
        let mut x = 1u64;
        for _ in 0..400 {
            for _ in 0..8 {
                x = x.wrapping_mul(0x2545_f491_4f6c_dd1d).rotate_left(17) ^ 0x9e37;
                let i = (x % 64) as usize;
                if held.len() <= i {
                    held.resize(i + 1, None);
                }
                match held[i] {
                    // Grows or shrinks, or goes.
                    Some((s, _, a)) if x & 0x100 != 0 => {
                        held[i] = Some((s, s + 1 + (x >> 32) % 0x5000, a));
                    }
                    Some(_) => held[i] = None,
                    // Made, at times of an index whose old row is still there.
                    None => {
                        age += 1;
                        let s = (x >> 20) % 0x40000;
                        held[i] = Some((s, s + 0x1000, age));
                        fresh.push(i as u32);
                    }
                }
                if x & 0x200 != 0 && held[i].is_some() {
                    // Gone and made again between two looks.
                    age += 1;
                    let s = (x >> 8) % 0x40000;
                    held[i] = Some((s, s + 0x800, age));
                    fresh.push(i as u32);
                }
            }
            check(&held, &mut rows, &mut ends, &mut fresh);
        }
        // Closing the gaps renumbers: all anew.
        held.retain(Option::is_some);
        rows.clear();
        fresh = (0..held.len() as u32).collect();
        check(&held, &mut rows, &mut ends, &mut fresh);
    }

    /// `cargo test --release -p strata-gpu rows_refresh_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn rows_refresh_cost() {
        const N: u64 = 47_000;
        // As large as `held`'s entries, at addresses in no order of index.
        let held: Vec<[u64; 11]> = (0..N)
            .map(|i| {
                let s = (i.wrapping_mul(0x9e37_79b9) % N) * 0x4000;
                let mut h = [0; 11];
                h[..3].copy_from_slice(&[s, s + 0x4000, i + 1]);
                h
            })
            .collect();
        let entry = |i: u32| held.get(i as usize).map(|h| (h[0], h[1], h[2]));
        let (mut rows, mut ends) = (Vec::new(), Vec::new());
        refresh_rows(&mut rows, &mut ends, &mut (0..N as u32).collect(), entry);
        for new in [0, 16] {
            let t = Instant::now();
            for _ in 0..200 {
                let mut fresh: Vec<u32> = (0..new).map(|k| k * 2011).collect();
                rows.retain(|r| !fresh.contains(&r.2) || new == 0);
                refresh_rows(&mut rows, &mut ends, &mut fresh, entry);
            }
            println!("in place, {new} new: {:?} each", t.elapsed() / 200);
        }
        let t = Instant::now();
        for _ in 0..200 {
            rows.clear();
            rows.extend((0u32..).zip(&held).map(|(i, h)| (h[0], h[1], i, h[2])));
            rows.sort_unstable_by_key(|r| (r.0, r.1, r.2));
            ends.clear();
            let mut most = 0;
            for r in &rows {
                most = most.max(r.1);
                ends.push(most);
            }
            std::hint::black_box(&ends);
        }
        println!("all sorted again: {:?} each", t.elapsed() / 200);
    }

    /// The rows a search finds, and the ranges made one, are those the plain
    /// walk over every row found.
    #[test]
    fn a_search_by_blocks_finds_what_every_row_would() {
        let mut x = 7u64;
        let mut next = move |m: u64| {
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d).rotate_left(17) ^ 0x9e37;
            x % m
        };
        for round in 0..50 {
            let n = next(600) as u32 + 1;
            let mut rows: Vec<Row> = (0..n)
                .map(|i| {
                    let s = next(1 << 20);
                    // A few huge ones, as junk words make.
                    let len = if next(50) == 0 {
                        1 << 30
                    } else {
                        1 + next(4096)
                    };
                    (s, s + len, i, u64::from(i))
                })
                .collect();
            rows.sort_by_key(|r| r.0);
            let mut most = 0;
            let ends: Vec<u64> = rows
                .iter()
                .map(|r| {
                    most = most.max(r.1);
                    most
                })
                .collect();
            let mut blocks = Vec::new();
            block_ends(&rows, &mut blocks);
            let queries: Vec<(u64, u64)> = (0..1 + next(40))
                .map(|_| (next(1 << 21), next(2000 + round * 100)))
                .collect();
            let every = |base: u64, len: u64| -> Vec<u32> {
                let end = base.saturating_add(len.max(1));
                rows.iter()
                    .rev()
                    .filter(|r| r.0 < end && r.1 > base)
                    .map(|r| r.2)
                    .collect()
            };
            let mut want = Vec::new();
            for &(base, len) in &queries {
                let mut got = Vec::new();
                rows_over(&rows, &ends, &blocks, base, len, &mut got);
                assert_eq!(got, every(base, len));
                want.extend(got);
            }
            let mut one = queries.clone();
            unite(&mut one);
            assert!(one.windows(2).all(|w| w[0].0 + w[0].1.max(1) < w[1].0));
            let mut got = Vec::new();
            for &(base, len) in &one {
                rows_over(&rows, &ends, &blocks, base, len, &mut got);
            }
            for v in [&mut want, &mut got] {
                v.sort_unstable();
                v.dedup();
            }
            assert_eq!(got, want);
        }
        let mut all = vec![(100, 1), (0, u64::MAX), (u64::MAX, 5)];
        unite(&mut all);
        assert_eq!(all, [(0, u64::MAX)]);
    }

    /// `cargo test --release -p strata-gpu search_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn search_cost() {
        const N: u64 = 40_000;
        // 64 KiB apart, and one of a gigabyte at the start.
        let rows: Vec<Row> = (0..N)
            .map(|i| {
                let s = i * 0x1_0000;
                let len = if i == 3 { 1 << 40 } else { 0x1_0000 };
                (s, s + len, i as u32, i)
            })
            .collect();
        let mut most = 0;
        let ends: Vec<u64> = rows
            .iter()
            .map(|r| {
                most = most.max(r.1);
                most
            })
            .collect();
        let mut blocks = Vec::new();
        block_ends(&rows, &mut blocks);
        // 64 blocks written in a row, as a streamed texture.
        let written: Vec<(u64, u64)> = (0..64)
            .map(|k| ((N / 2 + k) * 0x1_0000, 0x1_0000))
            .collect();
        let mut out = Vec::new();
        let t = Instant::now();
        for _ in 0..50 {
            out.clear();
            for &(base, len) in &written {
                let end = base + len;
                let n = rows.partition_point(|r| r.0 < end);
                for i in (0..n).rev() {
                    if ends[i] <= base {
                        break;
                    }
                    if rows[i].1 > base {
                        out.push(rows[i].2);
                    }
                }
            }
            std::hint::black_box(&out);
        }
        println!("every row, 64 ranges: {:?} each", t.elapsed() / 50);
        let t = Instant::now();
        for _ in 0..50 {
            out.clear();
            for &(base, len) in &written {
                rows_over(&rows, &ends, &blocks, base, len, &mut out);
            }
            std::hint::black_box(&out);
        }
        println!("by blocks, 64 ranges: {:?} each", t.elapsed() / 50);
        let t = Instant::now();
        for _ in 0..50 {
            out.clear();
            let mut one = written.clone();
            unite(&mut one);
            for &(base, len) in &one {
                rows_over(&rows, &ends, &blocks, base, len, &mut out);
            }
            std::hint::black_box(&out);
        }
        println!("by blocks, ranges made one: {:?} each", t.elapsed() / 50);
    }

    #[test]
    fn a_busy_frame_names_what_it_touched_not_all_memory() {
        let mut t = Vec::new();
        for i in 0..100_000u64 {
            note_touched(&mut t, 0x1000 * (i % 3000), 0x1000);
        }
        assert!(t.len() < 10_000 && !t.contains(&(0, u64::MAX)));
        t.sort_unstable();
        t.dedup();
        assert_eq!(t.len(), 3000);
        for i in 0..200_000u64 {
            note_touched(&mut t, 0x1000 * i, 1);
        }
        assert!(t.len() <= MAX_TOUCHED && t.contains(&(0, u64::MAX)));
    }

    #[test]
    fn junk_and_freed_entries_go_before_what_shaders_ask_for_again() {
        // The oldest are in use, as a scene's main characters are.
        let entries = |junk: u32| -> Vec<(Worth, u64, u32)> {
            (0..64u32)
                .map(|i| {
                    let worth = match i {
                        0..16 => Worth::InUse,
                        16..40 => Worth::Unknown,
                        _ if i < 40 + junk => Worth::Nothing,
                        _ => Worth::Freed,
                    };
                    (worth, u64::from(i), i)
                })
                .collect()
        };
        let sorted = |mut v: Vec<u32>| {
            v.sort_unstable();
            v
        };
        assert_eq!(
            sorted(least_missed(entries(12), 8)),
            (40..48).collect::<Vec<_>>()
        );
        // Too little junk: the freed next, by age.
        assert_eq!(
            sorted(least_missed(entries(4), 8)),
            (40..48).collect::<Vec<_>>()
        );
        // Neither left: the oldest nobody asked for twice.
        let live: Vec<_> = entries(0).into_iter().filter(|e| e.2 < 40).collect();
        assert_eq!(sorted(least_missed(live, 8)), (16..21).collect::<Vec<_>>());
        assert!(least_missed(entries(0)[..7].to_vec(), 8).is_empty());
    }

    /// One entry goes: only what named it is entered again.
    #[test]
    fn what_a_table_put_in_is_known_while_others_go() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if runner.shared.is_none() {
            return;
        }
        let texture = |k: u64| {
            let mut d = ImageDescriptor::decode([0; 8]);
            (d.width, d.height, d.depth, d.sw_mode) = (16, 16, 1, 0);
            (d.format, d.kind) = (56, ImageKind::Tex2D);
            d.base_address = 0x20_0000 + 0x1_0000 * k;
            d.select = [Select::X, Select::Y, Select::Z, Select::W];
            d.encode()
        };
        let dim = strata_shader::resource::ImageDim::D2;
        let read = |_: u64, n: usize| Some(vec![5u8; n]);
        let mut cache = TextureCache::new();
        cache.lookup_begin(&runner, &read).unwrap();
        let mut words = [0u32; 8 * TABLE_SLOTS as usize];
        for k in 0..3 {
            words[8 * k..][..8].copy_from_slice(&texture(k as u64));
        }
        let (one, other) = (texture(8), texture(9));
        let bind = |c: &mut TextureCache| {
            c.lookup_table(&runner, &read, dim, 0x1000, &words).unwrap();
            c.lookup_picked(&runner, &read, dim, 0x2000, &one).unwrap();
        };
        cache.run_begin();
        bind(&mut cache);
        let mut answers = cache.run_end().unwrap();
        assert_eq!(answers.entries.len(), 3, "the table's, not the material");
        cache
            .lookup_picked(&runner, &read, dim, 0x3000, &other)
            .unwrap();
        let go = |c: &mut TextureCache, w: [u32; 8]| {
            let mut t = c.lookup.take().unwrap();
            let i = t.by_key[&(0, w)];
            t.drop_entry(&runner, i).unwrap();
            c.lookup = Some(t);
        };
        let age = |c: &TextureCache| c.lookup.as_ref().unwrap().age;
        let before = age(&cache);
        go(&mut cache, other);
        assert!(cache.run_holds(&mut answers) && answers.renewed);
        bind(&mut cache);
        assert_eq!(age(&cache), before, "nothing entered anew");
        // Another takes the place of the one that went: not the same.
        cache
            .lookup_picked(&runner, &read, dim, 0x3000, &other)
            .unwrap();
        assert_eq!(cache.looked_up_state(dim, other), "image");
        go(&mut cache, texture(1));
        cache
            .lookup_picked(&runner, &read, dim, 0x4000, &texture(20))
            .unwrap();
        assert!(!cache.run_holds(&mut answers));
        bind(&mut cache);
        assert_eq!(cache.looked_up_state(dim, texture(1)), "image");
        // One on its way out is asked for again.
        let mut t = cache.lookup.take().unwrap();
        let i = t.by_key[&(0, texture(2))];
        t.retire(&runner, i).unwrap();
        cache.lookup = Some(t);
        go(&mut cache, other);
        bind(&mut cache);
        let t = cache.lookup.as_ref().unwrap();
        assert!(t.held[i as usize].as_ref().unwrap().retired.is_none());
        cache.destroy(&runner);
    }

    /// The title streams a level in and writes the new T# where the old one
    /// was: its image is there before a shader asks.
    #[test]
    fn a_t_sharp_written_over_one_in_use_is_entered_before_it_is_asked_for() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if runner.shared.is_none() {
            return;
        }
        let texture = |base: u64, size: u32, format: u16| {
            let mut d = ImageDescriptor::decode([0; 8]);
            (d.width, d.height, d.sw_mode) = (size, size, 27);
            d.format = format.into();
            d.kind = ImageKind::Tex2D;
            d.depth = 1;
            d.base_address = base;
            d.select = [Select::X, Select::Y, Select::Z, Select::W];
            d.encode()
        };
        let heap_at = 0x3_5111_0000u64;
        let heap = std::cell::RefCell::new(vec![[0u32; 8]; 1024]);
        let read = |at: u64, n: usize| {
            if at >= heap_at && at + n as u64 <= heap_at + 32 * 1024 {
                let bytes: Vec<u8> = heap
                    .borrow()
                    .iter()
                    .flatten()
                    .flat_map(|w| w.to_le_bytes())
                    .collect();
                return Some(bytes[(at - heap_at) as usize..][..n].to_vec());
            }
            Some(vec![5u8; n])
        };
        let mut cache = TextureCache::new();
        cache.title_paths = true;
        super::super::heaps::note_heap(heap_at, 1024);
        let look = |cache: &mut TextureCache| {
            std::thread::sleep(Duration::from_millis(45));
            cache.lookup_begin(&runner, &read).unwrap();
        };
        let mut d = ImageDescriptor::decode(texture(0x20_0000, 128, 109));
        d.sw_mode = 5;
        (d.base_level, d.last_level) = (1, 7);
        // As the title's: 8 levels in memory.
        let chain = |d: &ImageDescriptor| {
            let mut w = d.encode();
            w[5] = super::super::TRAILER_MAGIC | super::super::TRAILER_CONSOLE_SWIZZLE | 7 << 4;
            w
        };
        let small = chain(&d);
        d.base_level = 0;
        let large = chain(&d);
        let (new, other) = (texture(0x60_0000, 128, 121), texture(0x80_0000, 128, 56));
        heap.borrow_mut()[3] = small;
        look(&mut cache);
        let mut t = cache.lookup.take().unwrap();
        cache.enter(&runner, &read, &mut t, (0, small)).unwrap();
        cache.lookup = Some(t);
        let state = |cache: &TextureCache, w| {
            cache.looked_up_state(strata_shader::resource::ImageDim::D2, w)
        };
        assert_eq!(state(&cache, large), "not entered");
        (heap.borrow_mut()[3], heap.borrow_mut()[9]) = (large, new);
        heap.borrow_mut()[10] = other;
        look(&mut cache);
        assert_eq!(state(&cache, large), "image");
        // The budget may end after the first: a later turn makes the rest.
        look(&mut cache);
        look(&mut cache);
        assert_eq!(state(&cache, new), "image");
        assert_eq!(state(&cache, other), "not entered", "no streamed texture");
        let t = cache.lookup.as_ref().unwrap();
        let held = |w| t.held[t.by_key[&(0, w)] as usize].as_ref().unwrap();
        assert!(!held(large).stand_in && held(large).own, "its own image");
        assert_ne!(held(large).slot, held(small).slot);
        // A copy elsewhere in the heap is nothing new; the old levels go.
        let entries = t.by_key.len();
        (heap.borrow_mut()[20], heap.borrow_mut()[21]) = (new, large);
        std::thread::sleep(LEAVES_AFTER);
        look(&mut cache);
        // They are read until it is known that no shader does.
        assert_eq!(state(&cache, small), "image");
        let mut t = cache.lookup.take().unwrap();
        assert_eq!(t.by_key.len(), entries);
        let i = t.by_key[&(0, small)];
        let value = |t: &LookupTable| {
            let at = t.held[i as usize].as_ref().unwrap().cell.unwrap();
            t.shadow[at as usize / 4 + CELLS as usize]
        };
        assert_eq!(value(&t) & ASK, ASK);
        cache.enter(&runner, &read, &mut t, (0, small)).unwrap();
        assert_eq!(value(&t) & ASK, 0, "asked for: it stays");
        t.drop_entry(&runner, i).unwrap();
        cache.lookup = Some(t);
        // Back to the levels before, before any image is made for them: the
        // image that is there stands in.
        let mut t = cache.lookup.take().unwrap();
        let old = t.by_key[&(0, large)];
        t.stand_in(&runner, old, (0, small));
        let slot = |t: &LookupTable, w| t.held[t.by_key[&(0, w)] as usize].as_ref().unwrap().slot;
        assert_eq!(slot(&t, small), slot(&t, large));
        assert_ne!(slot(&t, small), NULL_SLOT);
        // Not over the levels it has no more: their memory is another's soon.
        let range = |w| t.held[t.by_key[&(0, w)] as usize].as_ref().unwrap().range;
        assert_eq!(range(small).0, range(large).0);
        assert!(range(small).1 < range(large).1);
        cache.lookup = Some(t);
        // The title moves it: known at the next draw, with no look, and its
        // image is there from then on. Told of another texture, none is.
        let [there, elsewhere] = [0x20_0000u64, 0x30_0000].map(|va| {
            let mut m = chain(&d);
            let at = ImageDescriptor::decode(texture(va, 128, 109)).encode();
            (m[0], m[1]) = (at[0], m[1] & !0xff | at[1] & 0xff);
            m
        });
        assert_eq!(there, large);
        let held_slot = |cache: &TextureCache, w| {
            let t = cache.lookup.as_ref().unwrap();
            t.held[t.by_key[&(0, w)] as usize].as_ref().unwrap().slot
        };
        // A stale free queued for the destination before the move must not
        // poison the new stand-in entry.
        cache.lookup_freed.push((0x30_0000, 0x1_0000));
        super::super::heaps::note_same(large, elsewhere);
        cache.lookup_begin(&runner, &read).unwrap();
        assert_eq!(state(&cache, elsewhere), "image");
        {
            let t = cache.lookup.as_ref().unwrap();
            let h = t.held[t.by_key[&(0, elsewhere)] as usize].as_ref().unwrap();
            assert!(
                !h.freed,
                "stale free before move must not mark stand-in freed"
            );
        }
        // Its old memory goes to another: it reads its own image, as before.
        let there = held_slot(&cache, large);
        cache.lookup_freed.push((0x20_0000, 0x1_0000));
        cache.touch(0x20_0000, 0x1_0000);
        let mut t = cache.lookup.take().unwrap();
        cache.catch_up(&runner, &read, &mut t, &[]).unwrap();
        cache.lookup = Some(t);
        for _ in 0..3 {
            look(&mut cache);
        }
        let t = cache.lookup.as_ref().unwrap();
        let h = t.held[t.by_key[&(0, elsewhere)] as usize].as_ref().unwrap();
        assert!(h.own && !h.stand_in && !h.freed, "its own image");
        assert_ne!(h.slot, there);
        super::super::heaps::note_same(elsewhere, new);
        assert!(super::super::heaps::told().iter().all(|n| !n.same));
        super::super::heaps::note_heap(heap_at, 0);
        cache.destroy(&runner);
    }

    #[test]
    fn keep_rechecks_freed_unretired_entry() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut t = LookupTable::new(&runner, None).unwrap();
        let key: Key = (0, [1, 2, 3, 4, 5, 6, 7, 8]);
        t.held.push(Some(Held {
            key,
            cell: None,
            slot: 0,
            range: (0x10_0000, 0x11_0000),
            own: true,
            waiting: false,
            refills: 2,
            freed: true,
            returned: false,
            stand_in: false,
            retired: None,
            stale: false,
            again: false,
            age: 1,
            seen: 1,
            watch_epoch: 0,
            evict_sec: 0,
        }));
        assert!(
            t.keep(0),
            "a freed-but-unretired entry must be re-checked when reused"
        );
        let h = t.held[0].as_ref().unwrap();
        assert!(!h.freed && !h.stale && h.refills == 0);
        assert!(!t.keep(0), "a clean active entry does not need re-checking");
        t.free_buffers(&runner);
    }
}
