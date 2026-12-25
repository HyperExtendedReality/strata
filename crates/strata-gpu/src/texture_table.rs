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
    BANKS, CELLS, GROUP, GROUP_BYTES, GROUPS, HEADER, MAX_REQUESTS, PROBES, RECORD, REQUEST_BYTES,
    REQUESTED, REQUESTED_BITS, REQUESTS, STORAGE, bank_of, hash, tag,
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
/// Copies of the table alive at most.
const MAX_COPIES: usize = 24;
/// Times an entry's image is filled again, with nobody asking for the T#,
/// before the entry goes: one of memory long given to something else would
/// be copied for ever. It is this many times more each time it comes back.
const REFILLS: u32 = 4;

static ENTRIES: AtomicU64 = AtomicU64::new(0);
static CHECKS: AtomicU64 = AtomicU64::new(0);
static FORKS: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
/// Checks asked for by something the cache did to the memory, and by a write
/// the watch saw.
static TOUCHED: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static ASKED: AtomicU64 = AtomicU64::new(0);

/// Entries now, then since the last call: T#s shaders asked for, entries
/// looked at again, copies of the table made, entries dropped; and
/// of the entries looked at, those touched and those whose memory was written.
pub fn lookup_counts() -> [u64; 7] {
    [
        ENTRIES.load(Relaxed),
        ASKED.swap(0, Relaxed),
        CHECKS.swap(0, Relaxed),
        FORKS.swap(0, Relaxed),
        DROPPED.swap(0, Relaxed),
        TOUCHED.swap(0, Relaxed),
        WRITTEN.swap(0, Relaxed),
    ]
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
    age: u64,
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
        } else if self.freed {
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
    /// Entries by memory: start, end, index; and the largest end so far.
    ranges: Vec<(u64, u64, u32)>,
    ends: Vec<u64>,
    ranges_stale: bool,
    /// Descriptor tables entered: their dwords then, and `drops` then.
    tables: HashMap<(u64, u32), ([u32; 8 * TABLE_SLOTS as usize], u64)>,
    drops: u64,
    age: u64,
    /// Whose turn it is, and since when.
    turn: usize,
    turn_at: Instant,
    /// When the entries waiting for an upload were last looked at.
    waited_at: Instant,
    /// When entries last went for want of memory.
    relieved: Instant,
    /// What the watch gave last ([`super::WatchFns::changes`]).
    changes: u64,
    changed: Vec<(u64, u64)>,
    named_full: bool,
}

// SAFETY: the mappings live as long as the buffers, and the table is used by
// one thread at a time (it is the texture cache's).
unsafe impl Send for LookupTable {}

/// Whether T# `t` names no image: such a use reads zeros.
fn null(t: &[u32; 8]) -> bool {
    let format = (t[1] >> 20) & 0x1ff;
    format == 0 || format >= 256 || t[3] >> 28 < 8 || t[1] & 0xff >= 0x80
}

impl LookupTable {
    fn new(runner: &ComputeRunner) -> Result<Self, GpuError> {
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
            ranges_stale: false,
            tables: HashMap::default(),
            drops: 0,
            age: 0,
            turn: 0,
            turn_at: Instant::now(),
            waited_at: Instant::now(),
            relieved: Instant::now(),
            changes: 0,
            changed: Vec::new(),
            named_full: false,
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
        self.ranges_stale = true;
    }

    /// One of every `part` entries goes, those least missed.
    fn drop_least(&mut self, runner: &ComputeRunner, part: usize) -> Result<(), GpuError> {
        let all: Vec<(Worth, u64, u32)> = (0u32..)
            .zip(&self.held)
            .filter_map(|(i, h)| h.as_ref().map(|h| (h.worth(), h.age, i)))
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
            self.ranges.clear();
            self.ranges.extend(
                self.held
                    .iter()
                    .enumerate()
                    .filter_map(|(i, h)| h.as_ref().map(|h| (h.range.0, h.range.1, i as u32))),
            );
            self.ranges.sort_unstable();
            self.ends.clear();
            let mut most = 0;
            for r in &self.ranges {
                most = most.max(r.1);
                self.ends.push(most);
            }
        }
        let end = base.saturating_add(len.max(1));
        let n = self.ranges.partition_point(|r| r.0 < end);
        for i in (0..n).rev() {
            if self.ends[i] <= base {
                break;
            }
            if self.ranges[i].1 > base {
                out.push(self.ranges[i].2);
            }
        }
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
                Box::new(LookupTable::new(runner)?)
            }
        };
        let mut done = Ok(());
        for key in t.take() {
            if done.is_ok() {
                done = self.enter(runner, read, &mut t, key);
            }
        }
        self.lookup = Some(t);
        done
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
        let bank = bank_of(dim);
        let mut done = Ok(());
        if t.tables
            .get(&(addr, bank))
            .is_none_or(|(w, drops)| *drops != t.drops || w != words)
        {
            for w in words.chunks_exact(8) {
                let w: [u32; 8] = w.try_into().expect("eight dwords");
                if !null(&w) && done.is_ok() {
                    done = self.enter(runner, read, &mut t, (bank, w));
                }
            }
            if t.tables.len() >= 8192 {
                t.tables.clear();
            }
            let drops = t.drops;
            t.tables.insert((addr, bank), (*words, drops));
        }
        self.lookup = Some(t);
        done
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
            if let Some(h) = &mut t.held[i as usize] {
                h.refills = 0;
                h.freed = false;
            }
            return Ok(());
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
            age: t.age,
        });
        t.by_key.insert(key, i);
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
        let Some(h) = &t.held[i as usize] else {
            return Ok(());
        };
        CHECKS.fetch_add(1, Relaxed);
        let (bank, words) = h.key;
        let dim = IMAGE_DIMS[bank as usize];
        let new = h.slot == 0;
        let k = key(&words, None);
        // Its image was evicted: made again only if a shader still asks.
        if h.own && !self.textures.contains_key(&k) {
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
            self.texture_dim(runner, words, false, dim, read).ok()
        };
        let entry = self.textures.get(&k);
        let filled = before.is_some() && entry.map(state) != before;
        let limit = *t.refills.get(&(bank, words)).unwrap_or(&REFILLS);
        let h = t.held[i as usize].as_mut().expect("checked above");
        if filled {
            h.refills += 1;
            if h.refills > limit {
                if t.refills.len() >= 65_536 {
                    t.refills.clear();
                }
                t.refills.insert((bank, words), limit.saturating_mul(16));
                return t.drop_entry(runner, i);
            }
        }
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
            return Ok(());
        }
        // Better than a placeholder for the draws before too.
        if !new && !was_waiting && old != NULL_SLOT {
            t.fork(runner)?;
        }
        t.held[i as usize].as_mut().expect("checked above").slot = slot;
        if let Some(at) = at {
            t.fill(at, &(bank, words), slot);
        }
        if let Some(s) = &runner.shared {
            s.release(runner, dim, old);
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
        if logged {
            self.apply_dirty_log();
        }
        // Entries keep their images from going idle, used or not. Short of
        // memory, the least missed go: a shader still using one asks for it, and
        // the image is there unless it was idle.
        if self.pressure && t.relieved.elapsed() >= Duration::from_secs(1) {
            t.relieved = Instant::now();
            t.drop_least(runner, 32)?;
        }
        t.compact();
        let mut gone: Vec<u32> = Vec::new();
        for (base, len) in std::mem::take(&mut self.lookup_freed) {
            t.over(base, len, &mut gone);
        }
        for i in gone {
            if let Some(h) = &mut t.held[i as usize] {
                h.freed = true;
            }
        }
        let bases: Vec<u64> = targets
            .iter()
            .map(|w| ImageDescriptor::decode(*w).base_address)
            .collect();
        let mut later = Vec::new();
        let mut again: Vec<u32> = Vec::new();
        // Checking an entry may drop another's image.
        for round in 0..4 {
            let mut touched = std::mem::take(&mut self.touched);
            touched.sort_unstable();
            touched.dedup();
            for (base, len) in touched {
                if bases.contains(&base) {
                    later.push((base, len));
                } else {
                    t.over(base, len, &mut again);
                }
            }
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
                self.check_entry(runner, read, t, i)?;
            }
        }
        self.touched.append(&mut later);
        ENTRIES.store(t.by_key.len() as u64, Relaxed);
        Ok(())
    }

    /// The entries no event names: those whose memory the watch saw written,
    /// uploads not done, and a few of all in turn.
    fn whose_turn(&mut self, t: &mut LookupTable, out: &mut Vec<u32>) {
        let now = Instant::now();
        if t.held.is_empty() || now.duration_since(t.waited_at) < Duration::from_millis(1) {
            return;
        }
        t.waited_at = now;
        if let Some(w) = WATCH.get() {
            let mut changed = std::mem::take(&mut t.changed);
            t.changes = (w.changes)(t.changes, &mut changed);
            changed.sort_unstable();
            changed.dedup();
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
}
