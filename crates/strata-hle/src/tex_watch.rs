//! Which title memory was written since a cache of it (a texture) was
//! checked, so an unchanged texture is used again without reading it.
//!
//! The design follows `strata_gpu::guard_blocks`: once a cache has checked a range, its 64 KiB
//! blocks are left read-only (*armed*), and the first write to one faults. [`on_write_fault`] (from
//! Strata's vectored handler) gives the block its access back, counts the write in the block's
//! *epoch*, and the write runs again. A cache keeps the [`token`] of what it checked (the blocks'
//! memory and epochs); while every block stays armed and the token is the same, nothing wrote
//! there.
//!
//! A physical page is the same memory at each of its views and its section's
//! home (`phys_section`), so a block of a view is armed at all of them, and its
//! epoch is the page's. A new view of an armed page, a slot that changes and a
//! protection the title sets disarm the page first (`phys_section` calls
//! [`slot_changing`] and [`page_showing`]).
//!
//! What page protection does not see is reported: system calls that write
//! title memory open the blocks first ([`open`]: the `ReadFile` wrappers,
//! and GPU imports, which may refuse read-only pages); GPU copies count in
//! the epochs of their destination ([`gpu_wrote`]); shaders that may store
//! through raw pointers count in `strata_gpu::dirty_log::gpu_raw_stores`,
//! which the texture cache keeps beside the token.
//!
//! Memory of XMem reservations is watched that way (every change to it goes
//! through `phys_section`). Committed `XMemVirtualAlloc` memory is
//! allocated with `MEM_WRITE_WATCH` instead, and its written pages are
//! taken from `GetWriteWatch` (it sees system calls' writes too).
//! `STRATA_TEX_WATCH=0` turns it off.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use strata_shader::fast_hash::{HashMap, HashSet};

const BLOCK: u64 = crate::phys_section::PAGE;
/// How long blocks an asynchronous system call writes stay unarmed.
const HOLD: Duration = Duration::from_secs(5);
/// Short hold window while a GPU host-memory import (`vkAllocateMemory`) is in flight.
const IMPORT_HOLD: Duration = Duration::from_millis(250);

/// A block's memory: `(section, index)` of a physical page, `(0, address)`
/// of a private page.
type Key = (usize, u64);

struct Armed {
    /// Every address of the memory, with its protection before arming.
    at: Vec<(u64, u32)>,
}

/// Write-watched 2 MiB cold chunk size (32 × 64 KiB blocks) and 8 MiB
/// coalesced `GetWriteWatch` poll window.
const COLD_CHUNK: u64 = 2 << 20;
const WW_WINDOW: u64 = 8 << 20;
const WW_COALESCE_INTERVAL: Duration = Duration::from_millis(2);

#[derive(Default)]
struct State {
    epochs: HashMap<Key, u64>,
    /// Per-2 MiB chunk write count for write-watched allocations; a zero entry
    /// means all 32 blocks in the chunk have epoch 0 and hash in O(1).
    chunk_epochs: HashMap<u64, u64>,
    /// Last coalesced `GetWriteWatch` poll per 8 MiB window: `(generation, when)`.
    ww_polled: HashMap<u64, (u64, Instant)>,
    armed: HashMap<Key, Armed>,
    /// Armed addresses, to the memory they show.
    by_address: HashMap<u64, Key>,
    /// Blocks an asynchronous system call may still write, until when.
    held: HashMap<u64, Instant>,
    /// Write-watched allocations: base to (length, generation).
    allocs: std::collections::BTreeMap<u64, (u64, u64)>,
    next_gen: u64,
    /// Block addresses previously confirmed to be committed `PAGE_READWRITE`
    /// (`0x04`), so re-arms can skip `VirtualQuery`.
    known_rw: HashSet<u64>,
}

const MAX_KNOWN_RW: usize = 262_144;

fn note_known_rw(s: &mut State, at: u64, old: u32) {
    if old == 0x04 {
        if s.known_rw.len() >= MAX_KNOWN_RW {
            s.known_rw.clear();
        }
        s.known_rw.insert(at);
    } else {
        s.known_rw.remove(&at);
    }
}

fn clear_known_rw_range(s: &mut State, base: u64, len: u64) {
    if s.known_rw.is_empty() || len == 0 {
        return;
    }
    let first = base & !(BLOCK - 1);
    let end = base.saturating_add(len);
    if end.saturating_sub(first) / BLOCK > s.known_rw.len() as u64 {
        s.known_rw.retain(|&a| a < first || a >= end);
        return;
    }
    let mut at = first;
    while at < end {
        s.known_rw.remove(&at);
        at += BLOCK;
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static HANDLER_READY: AtomicBool = AtomicBool::new(false);
static WATCH_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Lock-free per-64 KiB-block epoch table so `TOKEN_CACHE` validates cached
/// tokens with pure atomic loads and zero mutex contention.
const REGION_SHIFT: u32 = 16;
const REGION_SLOTS: usize = 1 << 19;
const REGION_MASK: usize = REGION_SLOTS - 1;
const REGION_MAX_BLOCKS: u64 = 4096;
static REGION_EPOCHS: [AtomicU64; REGION_SLOTS] = [const { AtomicU64::new(0) }; REGION_SLOTS];
static GLOBAL_EPOCH: AtomicU64 = AtomicU64::new(0);

/// The slot of 64 KiB block `blk`. The slots cover 32 GiB; the title's heap
/// (from 0x10_0000_0000) and its streamed memory (16 GiB from
/// 0x48_0000_0000) get a half each, so a write to one is none to the other.
fn region_slot(blk: u64) -> usize {
    let half = (blk >> REGION_SLOTS.trailing_zeros() & 1) as usize * (REGION_SLOTS / 2);
    (blk as usize & REGION_MASK) ^ half
}

fn bump_epoch() {
    let ep = WATCH_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
    GLOBAL_EPOCH.fetch_max(ep, Ordering::Release);
    strata_gpu::texture::bump_watch_epoch();
    note_change(0, u64::MAX);
}

/// The last writes seen, for who asks what changed ([`changes`]) instead of
/// asking of each thing it holds whether it did.
struct Changes {
    ring: [(u64, u64); CHANGES_KEPT],
    /// What [`changes`] last gave out.
    given: u64,
}
/// 4,096 of them are a fraction of a second of a title streaming, and past
/// them all memory counts as written: every texture looked at again.
const CHANGES_KEPT: usize = 1 << 16;
/// How many of the latest are looked at for one a new write can join.
const JOIN_WITH: u64 = 8;
static CHANGES: Mutex<Changes> = Mutex::new(Changes {
    ring: [(0, 0); CHANGES_KEPT],
    given: 0,
});
/// Writes noted so far.
static CHANGED: AtomicU64 = AtomicU64::new(0);

/// (Takes no memory: called while a write fault is handled.)
fn note_change(va: u64, len: u64) {
    let mut c = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
    let n = CHANGED.load(Ordering::Relaxed);
    let end = va.saturating_add(len);
    // One not yet told that this one overlaps or follows on: both as one
    // range, so a run of blocks written takes one place.
    for i in (c.given.max(n.saturating_sub(JOIN_WITH))..n).rev() {
        let (at, size) = c.ring[i as usize % CHANGES_KEPT];
        let at_end = at.saturating_add(size);
        if va <= at_end && at <= end {
            let from = at.min(va);
            c.ring[i as usize % CHANGES_KEPT] = (from, at_end.max(end) - from);
            return;
        }
    }
    c.ring[n as usize % CHANGES_KEPT] = (va, len);
    CHANGED.store(n + 1, Ordering::Release);
}

/// Adds the ranges written since a call gave `since` to `out`, all memory if
/// they are no longer known, and gives the number for the next call.
pub fn changes(since: u64, out: &mut Vec<(u64, u64)>) -> u64 {
    if CHANGED.load(Ordering::Acquire) == since {
        return since;
    }
    let mut c = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
    let n = CHANGED.load(Ordering::Relaxed);
    if n - since > CHANGES_KEPT as u64 {
        out.push((0, u64::MAX));
    } else {
        out.extend((since..n).map(|i| c.ring[i as usize % CHANGES_KEPT]));
    }
    c.given = n;
    n
}

/// A page written, by every address it shows at; all memory if none is known.
fn bump_shown(at: &[u64]) {
    if at.is_empty() {
        bump_epoch();
    }
    for &at in at {
        bump_epoch_range(at, BLOCK);
    }
}

fn bump_epoch_range(va: u64, len: u64) {
    let ep = WATCH_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
    strata_gpu::texture::bump_watch_epoch();
    let end = va.saturating_add(len.max(1));
    let first = va >> REGION_SHIFT;
    let last = end.saturating_sub(1) >> REGION_SHIFT;
    if last.saturating_sub(first) >= REGION_MAX_BLOCKS {
        GLOBAL_EPOCH.fetch_max(ep, Ordering::Release);
    } else {
        for blk in first..=last {
            REGION_EPOCHS[region_slot(blk)].fetch_max(ep, Ordering::Release);
        }
    }
    // The blocks whole, as they are watched.
    let from = first << REGION_SHIFT;
    note_change(from, ((last + 1) << REGION_SHIFT).saturating_sub(from));
}
static FAULTS: AtomicU64 = AtomicU64::new(0);
static ARMS: AtomicU64 = AtomicU64::new(0);
/// Why [`arm`] gave no token: not reservation memory, a slot changed, a
/// block held, a block's protection or layout.
static MISSES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn missed(why: usize) -> Option<u64> {
    MISSES[why].fetch_add(1, Ordering::Relaxed);
    None
}

/// Writes, arms and misses since the last call (for the stats line).
pub fn take_counts() -> String {
    format!(
        "watch: {} writes, {} arms, misses {} not reserved / {} changing / {} held / {} protection; page answers forgotten (all, a range's) and questions to Windows {:?}",
        FAULTS.swap(0, Ordering::Relaxed),
        ARMS.swap(0, Ordering::Relaxed),
        MISSES[0].swap(0, Ordering::Relaxed),
        MISSES[1].swap(0, Ordering::Relaxed),
        MISSES[2].swap(0, Ordering::Relaxed),
        MISSES[3].swap(0, Ordering::Relaxed),
        crate::d3d12x::take_page_questions(),
    )
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(s.get_or_insert_with(State::default))
}

/// Strata's vectored handler forwards write faults here (nothing is armed
/// before: an unhandled fault would end the title).
pub fn handler_installed(ready: bool) {
    HANDLER_READY.store(ready, Ordering::Release);
    if ready {
        strata_gpu::texture::bump_watch_epoch();
    }
}

/// Whether the watch is wanted (`STRATA_TEX_WATCH`, on by default).
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_TEX_WATCH").map_or(true, |v| v.trim() != "0"))
}

fn enabled() -> bool {
    HANDLER_READY.load(Ordering::Acquire) && wanted()
}

/// A committed `XMemVirtualAlloc` allocation (write-watched when the
/// watch is wanted).
pub fn allocated(base: u64, len: u64) {
    if !wanted() || !strata_gpu::uma::WRITE_WATCH_COMMITTED.load(Ordering::Relaxed) {
        return;
    }
    with(|s| {
        s.next_gen += 1;
        let g = s.next_gen;
        s.allocs.insert(base, (len, g));
        clear_chunk_range(s, base, len);
        clear_known_rw_range(s, base, len);
        disarm_range(s, base, len);
    });
    bump_epoch_range(base, len);
}

/// The allocation at `base` is freed.
pub fn freed(base: u64) {
    if !wanted() {
        return;
    }
    let removed = with(|s| {
        let removed = s.allocs.remove(&base);
        // Other memory may be there next, with nothing to open it.
        if let Some((len, _)) = removed {
            clear_chunk_range(s, base, len);
            clear_known_rw_range(s, base, len);
            disarm_range(s, base, len);
        }
        removed
    });
    if let Some((len, _)) = removed {
        bump_epoch_range(base, len);
    }
}

/// The generation of the write-watched allocation holding all of
/// `[va, end)`.
fn alloc_of(s: &State, va: u64, end: u64) -> Option<(u64, u64)> {
    let (&b, &(l, g)) = s.allocs.range(..=va).next_back()?;
    (end <= b + l).then_some((b, g))
}

fn clear_chunk_range(s: &mut State, base: u64, len: u64) {
    if len == 0 {
        return;
    }
    let end = base.saturating_add(len);
    if !s.chunk_epochs.is_empty() {
        let first_c = base & !(COLD_CHUNK - 1);
        s.chunk_epochs.retain(|&c, _| c < first_c || c >= end);
    }
    if !s.ww_polled.is_empty() {
        let first_w = base & !(WW_WINDOW - 1);
        s.ww_polled.retain(|&w, _| w < first_w || w >= end);
    }
}

fn note_written_pages(s: &mut State, pages: &[u64]) {
    for &page in pages {
        let blk = page & !(BLOCK - 1);
        *s.epochs.entry((0, blk)).or_default() += 1;
        *s.chunk_epochs.entry(blk & !(COLD_CHUNK - 1)).or_default() += 1;
    }
}

/// Computes the write-watched token for `[first, end)` using O(1) folding for
/// untouched 2 MiB chunks and falling back to per-block epochs for dirty chunks.
fn write_watched_token(s: &State, first: u64, end: u64, generation: u64) -> u64 {
    let mut t = mix(0, (usize::MAX, generation), 0);
    let mut at = first;
    while at < end {
        if at & (COLD_CHUNK - 1) == 0
            && at.saturating_add(COLD_CHUNK) <= end
            && s.chunk_epochs.get(&at).copied().unwrap_or(0) == 0
        {
            t = mix(t, (usize::MAX - 1, at), 0);
            at += COLD_CHUNK;
            continue;
        }
        t = mix(t, (0, at), s.epochs.get(&(0, at)).copied().unwrap_or(0));
        at += BLOCK;
    }
    t | 1
}

/// Takes the pages written in `[first, end)` (block aligned, inside one
/// write-watched allocation `[alloc_base, alloc_base + alloc_len)`) since the
/// last look into the blocks' epochs, and gives the range's token. Coalesces
/// non-forced polls across the enclosing 8 MiB window to cut `GetWriteWatch`
/// syscall overhead. Called under the lock: looks are ordered.
fn write_watched(
    s: &mut State,
    alloc_base: u64,
    alloc_len: u64,
    first: u64,
    end: u64,
    generation: u64,
    force_poll: bool,
) -> Option<u64> {
    let alloc_end = alloc_base.saturating_add(alloc_len);
    let win_start = (first & !(WW_WINDOW - 1)).max(alloc_base);
    let win_end = (end.next_multiple_of(WW_WINDOW)).min(alloc_end);
    let now = Instant::now();
    let skip_poll = !force_poll
        && win_end.saturating_sub(win_start) <= WW_WINDOW
        && s.ww_polled.get(&win_start).is_some_and(|&(g, at)| {
            g == generation && now.duration_since(at) < WW_COALESCE_INTERVAL
        });
    if !skip_poll {
        let (poll_start, poll_end) = if win_end.saturating_sub(win_start) <= WW_WINDOW {
            (win_start, win_end)
        } else {
            (first, end)
        };
        let mut written = Vec::new();
        if !os::take_written(poll_start, poll_end - poll_start, &mut written) {
            return None;
        }
        note_written_pages(s, &written);
        if poll_end.saturating_sub(poll_start) <= WW_WINDOW {
            if s.ww_polled.len() >= 4096 {
                s.ww_polled.clear();
            }
            s.ww_polled.insert(poll_start, (generation, now));
        }
    }
    Some(write_watched_token(s, first, end, generation))
}

/// Writes and arms so far (for the stats line).
pub fn counts() -> (u64, u64) {
    (FAULTS.load(Ordering::Relaxed), ARMS.load(Ordering::Relaxed))
}

/// Disarms the blocks armed in `[base, base + len)`.
fn disarm_range(s: &mut State, base: u64, len: u64) {
    clear_known_rw_range(s, base, len);
    if s.by_address.is_empty() {
        return;
    }
    let mut at = base & !(BLOCK - 1);
    while at < base.saturating_add(len) {
        if let Some(key) = s.by_address.get(&at).copied() {
            disarm(s, key);
        }
        at += BLOCK;
    }
}

/// Gives every address of `key` its protection back and counts a write.
fn disarm(s: &mut State, key: Key) {
    // Each address by itself: a page shown twice has them gigabytes apart, and
    // the span between counted as a write to all memory (run G287 looked at
    // 18,000 looked-up textures again some seven times a frame).
    let mut shown = Vec::new();
    if let Some(a) = s.armed.remove(&key) {
        for (at, old) in a.at {
            s.by_address.remove(&at);
            strata_gpu::card_home::changed(at);
            os::protect(at, old);
            shown.push(at);
        }
    }
    *s.epochs.entry(key).or_default() += 1;
    bump_shown(&shown);
}

/// A write fault at `addr`: `true` when it was an armed block, writable now
/// (run the write again).
pub fn on_write_fault(addr: u64) -> bool {
    if !HANDLER_READY.load(Ordering::Acquire) {
        return false;
    }
    // The holder of this lock never writes title memory, so a fault cannot
    // wait on itself.
    with(
        |s| match s.by_address.get(&(addr & !(BLOCK - 1))).copied() {
            Some(key) => {
                disarm(s, key);
                FAULTS.fetch_add(1, Ordering::Relaxed);
                true
            }
            // Opened by another thread between this write and here: writable
            // now, so the write can run (it faults again if armed again).
            None => matches!(os::protection(addr), Some(0x04 | 0x40)),
        },
    )
}

/// Slot `at` of a reservation changes (another page, a private page, a
/// placeholder, or a protection the title sets). Called by `phys_section`
/// under its lock.
pub fn slot_changing(at: u64) {
    if !enabled() {
        return;
    }
    with(|s| {
        s.known_rw.remove(&at);
        if let Some(key) = s.by_address.get(&at).copied() {
            disarm(s, key);
        }
        // A private page there now or before: new memory.
        *s.epochs.entry((0, at)).or_default() += 1;
    });
    strata_gpu::card_home::changed(at);
    bump_epoch_range(at, BLOCK);
}

/// Watches the 64 KiB block at `block` for `strata_gpu::card_home`: when
/// every write to it from now on is told by a fault, the other addresses the
/// title has the page at (a new one disarms it first, which is told too).
/// `None`: not told. Not what `GetWriteWatch` tells about only when asked,
/// nor video planes.
pub fn watch_block(block: u64) -> Option<Vec<u64>> {
    if !enabled() {
        return None;
    }
    if !crate::phys_section::read_under_way(block, BLOCK) {
        // Fast path: block is already armed and not held. Avoids extra locks,
        // `Instant::now()`, and `phys_section::memory_of` allocation.
        let fast = with(|s| {
            let key = *s.by_address.get(&block)?;
            let armed = s.armed.get(&key)?;
            if !s.held.is_empty() && s.held.contains_key(&block) {
                return None;
            }
            if armed.at.len() == 1 && armed.at[0].0 == block {
                return Some(Vec::new());
            }
            Some(armed.at.iter().map(|&(at, _)| at).collect())
        });
        if let Some(at) = fast {
            if at.is_empty() {
                return Some(Vec::new());
            }
            if at.contains(&block) {
                return Some(
                    at.into_iter()
                        .filter(|&a| a != block && crate::phys_section::managed(a))
                        .collect(),
                );
            }
        }
    }
    if let Some(armed) = watch_allocated(block) {
        return armed.then(Vec::new);
    }
    // A slot elsewhere changing during the look refuses it: looked at again,
    // as a block refused goes back to title memory, behind a wait for the
    // GPU when shaders write it (a tenth of G283's time).
    (0..8).find_map(|_| arm(block, BLOCK))?;
    let at: Vec<u64> = with(|s| {
        s.by_address
            .get(&block)
            .and_then(|key| s.armed.get(key))
            .map_or_else(Vec::new, |a| a.at.iter().map(|&(at, _)| at).collect())
    });
    // Its section's home is no place of the title's, and not imported.
    // (Asked without this module's lock: `phys_section` calls in here with
    // its own.)
    at.contains(&block).then(|| {
        at.into_iter()
            .filter(|&a| a != block && crate::phys_section::managed(a))
            .collect()
    })
}

/// Batched [`watch_block`] for `card_home` (`settle_card`): resolves all
/// already-armed, non-held blocks under a single `STATE` lock acquisition and
/// falls back to `watch_block` only for blocks not yet armed.
pub fn watch_blocks(blocks: &[u64]) -> Vec<Option<Vec<u64>>> {
    if !enabled() || blocks.is_empty() {
        return vec![None; blocks.len()];
    }
    let mut out: Vec<Option<Option<Vec<u64>>>> = vec![None; blocks.len()];
    with(|s| {
        for (i, &block) in blocks.iter().enumerate() {
            if crate::phys_section::read_under_way(block, BLOCK) {
                continue;
            }
            if !s.held.is_empty() && s.held.contains_key(&block) {
                continue;
            }
            let Some(&key) = s.by_address.get(&block) else {
                continue;
            };
            let Some(armed) = s.armed.get(&key) else {
                continue;
            };
            if armed.at.len() == 1 && armed.at[0].0 == block {
                out[i] = Some(Some(Vec::new()));
            } else if armed.at.iter().any(|&(a, _)| a == block) {
                let twins: Vec<u64> = armed
                    .at
                    .iter()
                    .map(|&(a, _)| a)
                    .filter(|&a| a != block)
                    .collect();
                out[i] = Some(Some(twins));
            }
        }
    });
    out.into_iter()
        .enumerate()
        .map(|(i, res)| match res {
            Some(Some(twins)) if !twins.is_empty() => Some(
                twins
                    .into_iter()
                    .filter(|&a| crate::phys_section::managed(a))
                    .collect(),
            ),
            Some(v) => v,
            None => watch_block(blocks[i]),
        })
        .collect()
}

/// [`watch_block`] in an `XMemVirtualAlloc` allocation, whose writes are
/// otherwise asked for (`GetWriteWatch`), not told: armed as a page shown
/// once is. `None`: the block is in none.
fn watch_allocated(block: u64) -> Option<bool> {
    if !enabled() {
        return None;
    }
    let reading = crate::phys_section::read_under_way(block, BLOCK);
    with(|s| {
        alloc_of(s, block, block + BLOCK)?;
        if !s.held.is_empty() {
            let now = Instant::now();
            s.held.retain(|_, until| *until > now);
            if s.held.contains_key(&block) {
                return Some(false);
            }
        }
        if reading {
            return Some(false);
        }
        let key = (0, block);
        if s.armed.contains_key(&key) {
            return Some(true);
        }
        let armed_old = if s.known_rw.contains(&block) {
            match os::arm_known_rw(block) {
                Some(old) => Some(old),
                None => {
                    s.known_rw.remove(&block);
                    os::arm(block)
                }
            }
        } else {
            os::arm(block)
        };
        let Some(old) = armed_old else {
            return Some(false);
        };
        note_known_rw(s, block, old);
        s.by_address.insert(block, key);
        s.armed.insert(
            key,
            Armed {
                at: vec![(block, old)],
            },
        );
        ARMS.fetch_add(1, Ordering::Relaxed);
        Some(true)
    })
}

/// Physical page `key` is getting a new view (writable): its other views
/// are not kept read-only.
pub fn page_showing(key: Key) {
    if !enabled() {
        return;
    }
    with(|s| {
        if let Some(armed) = s.armed.get(&key) {
            for &(a, _) in &armed.at {
                s.known_rw.remove(&a);
            }
            disarm(s, key);
        }
    });
}

/// A system call (or a GPU import) is about to write or pin
/// `[va, va + len)`: its blocks are opened. `asynchronous`: it may write
/// after it returns, so they are not armed again for a while.
pub fn open(va: u64, len: u64, asynchronous: bool) {
    if len == 0 || !HANDLER_READY.load(Ordering::Acquire) {
        return;
    }
    let first = va & !(BLOCK - 1);
    let end = va.saturating_add(len);
    with(|s| {
        if s.by_address.is_empty() && !asynchronous {
            return;
        }
        let until = Instant::now() + HOLD;
        let mut at = first;
        while at < end {
            if let Some(key) = s.by_address.get(&at).copied() {
                disarm(s, key);
            }
            if asynchronous {
                s.held.insert(at, until);
            }
            at += BLOCK;
        }
    });
    bump_epoch_range(first, end.saturating_sub(first).max(BLOCK));
}

/// Opens `[va, va + len)` before a `VK_EXT_external_memory_host` import and
/// holds the blocks unarmed briefly (`IMPORT_HOLD`) so another thread cannot
/// re-arm them to `PAGE_READONLY` before `vkAllocateMemory` completes.
pub fn open_for_import(va: u64, len: u64) {
    if len == 0 || !HANDLER_READY.load(Ordering::Acquire) {
        return;
    }
    let first = va & !(BLOCK - 1);
    let end = va.saturating_add(len);
    with(|s| {
        let until = Instant::now() + IMPORT_HOLD;
        let mut at = first;
        while at < end {
            if let Some(key) = s.by_address.get(&at).copied() {
                disarm(s, key);
            }
            s.held.insert(at, until);
            at += BLOCK;
        }
    });
    bump_epoch_range(first, end.saturating_sub(first).max(BLOCK));
}

/// Disarms all currently-armed blocks and briefly holds them writable. Called
/// on `vkQueueSubmit` `OUT_OF_DEVICE_MEMORY` so Windows WDDM `MakeResident`
/// cannot stay wedged on a `PAGE_READONLY` host-imported page.
pub fn disarm_all() -> usize {
    if !HANDLER_READY.load(Ordering::Acquire) {
        return 0;
    }
    let n = with(|s| {
        if s.armed.is_empty() {
            return 0;
        }
        let keys: Vec<Key> = s.armed.keys().copied().collect();
        let until = Instant::now() + IMPORT_HOLD;
        let mut count = 0usize;
        for key in keys {
            if let Some(a) = s.armed.remove(&key) {
                count += a.at.len();
                for (at, old) in a.at {
                    s.by_address.remove(&at);
                    strata_gpu::card_home::changed(at);
                    os::protect(at, old);
                    s.held.insert(at, until);
                }
            }
            *s.epochs.entry(key).or_default() += 1;
        }
        count
    });
    if n > 0 {
        bump_epoch();
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::crash::log_line(&format!(
                "tex_watch: disarmed {n} armed block(s) on submit OOM"
            ));
        }
    }
    n
}

/// A section (`phys_section`) is unmapped: its pages' addresses are
/// forgotten without touching them (they are going away).
pub fn section_gone(section: usize) {
    with(|s| {
        let keys: Vec<Key> = s.armed.keys().filter(|k| k.0 == section).copied().collect();
        for key in keys {
            if let Some(a) = s.armed.remove(&key) {
                for (at, _) in a.at {
                    s.by_address.remove(&at);
                    strata_gpu::card_home::changed(at);
                }
            }
        }
    });
    bump_epoch();
}

/// The title closed a write lock on `[va, va + len)`: the memory holds the
/// resource's contents now, so its textures are read again at their next use.
pub fn lock_written(va: u64, len: u64) {
    gpu_wrote(va, len);
}

/// The GPU copied into `[va, va + len)`.
pub fn gpu_wrote(va: u64, len: u64) {
    if len == 0 || !HANDLER_READY.load(Ordering::Acquire) {
        return;
    }
    let first = va & !(BLOCK - 1);
    let end = va.saturating_add(len);
    let touched = with(|s| {
        if s.by_address.is_empty() && s.allocs.is_empty() {
            return false;
        }
        let in_alloc = alloc_of(s, first, end).is_some();
        let mut hit = in_alloc;
        let mut at = first;
        while at < end {
            if let Some(key) = s.by_address.get(&at).copied() {
                *s.epochs.entry(key).or_default() += 1;
                strata_gpu::card_home::changed(at);
                hit = true;
            }
            if in_alloc || s.epochs.contains_key(&(0, at)) {
                *s.epochs.entry((0, at)).or_default() += 1;
                hit = true;
            }
            at += BLOCK;
        }
        hit
    });
    if touched {
        bump_epoch_range(first, end.saturating_sub(first).max(BLOCK));
    }
}

/// Video planes the title's player told were written: start to (end, epoch,
/// when). They are never armed: the decoder rewrites every block of a plane each
/// frame, and a fault per block (with its aliases' protection changes) and arming
/// them again at each read made a 4K movie run at 5 frames a second. Their token
/// is the epoch of the last write-back instead.
static VIDEO: Mutex<std::collections::BTreeMap<u64, (u64, u64, Instant)>> =
    Mutex::new(std::collections::BTreeMap::new());
static HAS_VIDEO: AtomicBool = AtomicBool::new(false);
/// A plane not written back for this long is watched as other memory again
/// (the movie ended or is paused; its memory may be something else now).
const VIDEO_STALE: Duration = Duration::from_secs(2);

/// The player wrote a decoded frame's plane at `[va, va + len)`: its
/// textures are read again at their next use, and its blocks are not armed.
pub fn video_written(va: u64, len: u64) {
    if len == 0 || !enabled() {
        return;
    }
    let end = va.saturating_add(len);
    let fresh = {
        let mut v = VIDEO.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let epoch = match v.get(&va) {
            Some(&(e, epoch, _)) if e == end => epoch + 1,
            _ => {
                // Another plane there before: forget every overlapping one.
                let over: Vec<u64> = v
                    .range(..end)
                    .filter(|(_, (e, _, _))| *e > va)
                    .map(|(&k, _)| k)
                    .collect();
                for k in over {
                    v.remove(&k);
                }
                1
            }
        };
        v.insert(va, (end, epoch, now));
        HAS_VIDEO.store(true, Ordering::Release);
        epoch == 1
    };
    bump_epoch_range(va, len);
    // Blocks armed before the plane was known: given their access back.
    if fresh {
        open(va, len, false);
    }
}

/// The token of `[va, end)` when it lies in a video plane written back
/// lately.
fn video_token(va: u64, end: u64) -> Option<u64> {
    if !HAS_VIDEO.load(Ordering::Acquire) {
        return None;
    }
    let v = VIDEO.lock().unwrap_or_else(|e| e.into_inner());
    let (&start, &(e, epoch, when)) = v.range(..=va).next_back()?;
    (end <= e && when.elapsed() < VIDEO_STALE).then(|| mix(0x7669_6465_6f00, (1, start), epoch) | 1)
}

/// Whether `va` lies in a video plane written back lately.
pub fn is_video(va: u64) -> bool {
    video_token(va, va + 1).is_some()
}

/// Whether `addr` is in an armed block, and the protection it had then.
pub fn armed_protection(addr: u64) -> Option<u32> {
    if !HANDLER_READY.load(Ordering::Acquire) {
        return None;
    }
    let block = addr & !(BLOCK - 1);
    let s = STATE.try_lock().ok()?;
    let s = s.as_ref()?;
    let key = s.by_address.get(&block)?;
    s.armed
        .get(key)?
        .at
        .iter()
        .find(|(a, _)| *a == block)
        .map(|&(_, p)| p)
}

/// Makes `[at, at + len)` (inside one block) writable when the title itself
/// made it read-only, and gives its protection for [`restore_read_only`].
/// `None`: writable, or read-only for the watch (a write there faults and is
/// noted). Look and change are one step under the lock: decided apart, a
/// block disarmed in between was made read-only again with nobody left to
/// open it, and the title's next write there ended it (G283).
pub fn lift_read_only(at: u64, len: u64) -> Option<u32> {
    with(|s| {
        if s.by_address.contains_key(&(at & !(BLOCK - 1))) {
            return None;
        }
        let writable = match os::protection(at)? {
            0x02 => 0x04,
            0x20 => 0x40,
            _ => return None,
        };
        os::protect_range(at, len, writable)
    })
}

/// Ends [`lift_read_only`]. A block armed meanwhile keeps the watch's
/// protection.
pub fn restore_read_only(at: u64, len: u64, protection: u32) {
    with(|s| {
        if !s.by_address.contains_key(&(at & !(BLOCK - 1))) {
            os::protect_range(at, len, protection);
        }
    });
}

/// The protection of the page at `va` when it is read-only and not for the
/// watch (for the tests).
#[doc(hidden)]
pub fn stray_page(va: u64) -> Option<u32> {
    with(|s| {
        if s.by_address.contains_key(&(va & !(BLOCK - 1))) {
            return None;
        }
        os::protection(va).filter(|p| matches!(p, 0x02 | 0x20))
    })
}

/// A write fault at `va`, in a slot whose memory the title may write, on a
/// page left read-only by nobody the watch knows: opens it and counts the
/// write.
pub fn stray_fault(va: u64) -> bool {
    let page = va & !0xfff;
    let opened = with(|s| {
        !s.by_address.contains_key(&(va & !(BLOCK - 1)))
            && match os::protection(page) {
                Some(0x02) => os::protect_range(page, 0x1000, 0x04).is_some(),
                Some(0x20) => os::protect_range(page, 0x1000, 0x40).is_some(),
                _ => false,
            }
    });
    if opened {
        gpu_wrote(page, 0x1000);
        strata_gpu::card_home::changed(va & !(BLOCK - 1));
    }
    opened
}

fn mix(token: u64, key: Key, epoch: u64) -> u64 {
    let mut h = token ^ 0x9e37_79b9_7f4a_7c15;
    for v in [key.0 as u64, key.1, epoch] {
        h = (h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29);
    }
    h
}

#[derive(Default)]
struct TokenCache {
    epoch: u64,
    /// `(va, len) -> (token, verified_epoch)` validated lazily against `INVALIDATIONS`.
    guard: strata_shader::fast_hash::HashMap<(u64, u64), (u64, u64)>,
    ww: strata_shader::fast_hash::HashMap<(u64, u64), (u64, Instant, u64)>,
}

const TOKEN_CACHE_CAP: usize = 65536;

/// Grows with every write and change the watch sees.
pub fn epoch() -> u64 {
    WATCH_EPOCH.load(Ordering::Acquire)
}

/// Whether the watch saw `[va, va + len)` written since [`epoch`] gave
/// `since` (a block sharing its slot counts too).
#[cfg(test)]
fn written_since(va: u64, len: u64, since: u64) -> bool {
    range_invalidated_between(va, len, since, epoch())
}

fn range_invalidated_between(va: u64, len: u64, since_ep: u64, cur_ep: u64) -> bool {
    if cur_ep <= since_ep {
        return false;
    }
    if GLOBAL_EPOCH.load(Ordering::Acquire) > since_ep {
        return true;
    }
    let end = va.saturating_add(len.max(1));
    let first = va >> REGION_SHIFT;
    let last = end.saturating_sub(1) >> REGION_SHIFT;
    if last.saturating_sub(first) >= REGION_MAX_BLOCKS {
        return true;
    }
    for blk in first..=last {
        if REGION_EPOCHS[region_slot(blk)].load(Ordering::Acquire) > since_ep {
            return true;
        }
    }
    false
}

thread_local! {
    static TOKEN_CACHE: std::cell::RefCell<TokenCache> =
        std::cell::RefCell::new(TokenCache::default());
}

/// The token of `[va, va + len)` if every block of it is armed: equal to
/// the one [`arm`] gave while nothing wrote there.
pub fn token(va: u64, len: u64) -> Option<u64> {
    if !enabled() || len == 0 {
        return None;
    }
    let ep = WATCH_EPOCH.load(Ordering::Acquire);
    let cached = TOKEN_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(&mut (tok, ref mut entry_ep)) = c.guard.get_mut(&(va, len)) {
            if *entry_ep == ep {
                return Some(tok);
            }
            if !range_invalidated_between(va, len, *entry_ep, ep) {
                *entry_ep = ep;
                return Some(tok);
            }
            c.guard.remove(&(va, len));
        }
        if c.epoch != ep {
            if GLOBAL_EPOCH.load(Ordering::Acquire) > c.epoch {
                c.ww.clear();
            }
            c.epoch = ep;
        }
        if let Some(&mut (tok, when, ref mut entry_ep)) = c.ww.get_mut(&(va, len)) {
            if when.elapsed() < Duration::from_millis(8) {
                if *entry_ep == ep {
                    return Some(tok);
                }
                if !range_invalidated_between(va, len, *entry_ep, ep) {
                    *entry_ep = ep;
                    return Some(tok);
                }
            }
            c.ww.remove(&(va, len));
        }
        None
    });
    if cached.is_some() {
        return cached;
    }
    let first = va & !(BLOCK - 1);
    let end = va.checked_add(len)?;
    if let Some(t) = video_token(va, end) {
        TOKEN_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.ww.len() >= TOKEN_CACHE_CAP {
                c.ww.clear();
            }
            c.ww.insert((va, len), (t, Instant::now(), ep));
        });
        return Some(t);
    }
    let (tok, is_ww) = with(|s| {
        if let Some((b, generation)) = alloc_of(s, va, end) {
            let l = s.allocs[&b].0;
            let wend = end.next_multiple_of(BLOCK).min(b + l);
            return (
                write_watched(s, b, l, first.max(b), wend, generation, false),
                true,
            );
        }
        let mut t = 0u64;
        let mut at = first;
        while at < end {
            let Some(&key) = s.by_address.get(&at) else {
                return (None, false);
            };
            t = mix(t, key, s.epochs.get(&key).copied().unwrap_or(0));
            at += BLOCK;
        }
        (Some(t & !1), false)
    });
    if let Some(t) = tok {
        TOKEN_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if is_ww {
                if c.ww.len() >= TOKEN_CACHE_CAP {
                    c.ww.clear();
                }
                c.ww.insert((va, len), (t, Instant::now(), ep));
            } else {
                if c.guard.len() >= TOKEN_CACHE_CAP {
                    c.guard.clear();
                }
                c.guard.insert((va, len), (t, ep));
            }
        });
    }
    tok
}

/// Arms every block of `[va, va + len)` (at all addresses of its memory)
/// and gives its token, before the caller reads it: a write while it reads
/// counts against the token. `None` when some block cannot be watched.
pub fn arm(va: u64, len: u64) -> Option<u64> {
    if !enabled() || len == 0 {
        return None;
    }
    // A kernel read into these bytes is under way ([`open`] disarmed them for
    // it): arming now would make its write fail. Not watched this time; read
    // again.
    if crate::phys_section::read_under_way(va, len) {
        return missed(2);
    }
    {
        static ARM_LOG_TICKS: AtomicU64 = AtomicU64::new(0);
        if ARM_LOG_TICKS.fetch_add(1, Ordering::Relaxed) & 0x3ff == 0 {
            static LAST: Mutex<Option<Instant>> = Mutex::new(None);
            if let Ok(mut last) = LAST.try_lock() {
                let now = Instant::now();
                match *last {
                    None => *last = Some(now),
                    Some(t) if now.duration_since(t) >= Duration::from_secs(10) => {
                        *last = Some(now);
                        crate::crash::log_line(&take_counts());
                    }
                    Some(_) => {}
                }
            }
        }
    }
    if let Some(end) = va.checked_add(len)
        && let Some(t) = video_token(va, end)
    {
        return Some(t);
    }
    if let Some(end) = va.checked_add(len) {
        let watched = with(|s| {
            let (b, generation) = alloc_of(s, va, end)?;
            let l = s.allocs[&b].0;
            let first = (va & !(BLOCK - 1)).max(b);
            let wend = end.next_multiple_of(BLOCK).min(b + l);
            Some(write_watched(s, b, l, first, wend, generation, true))
        });
        if let Some(t) = watched {
            if t.is_some() {
                ARMS.fetch_add(1, Ordering::Relaxed);
            } else {
                MISSES[3].fetch_add(1, Ordering::Relaxed);
            }
            return t;
        }
    }
    if !crate::phys_section::enabled() {
        return missed(0);
    }
    // Fast path: if every 64 KiB block in `[va, va + len)` is already armed
    // and not held, compute the token under a single lock without calling
    // `phys_section::memory_of` (which locks phys_section and allocates a Vec).
    if let Some(end) = va.checked_add(len) {
        let first = va & !(BLOCK - 1);
        let n_blocks = end.saturating_sub(first).div_ceil(BLOCK);
        if n_blocks <= 64 {
            let fast_token = with(|s| {
                if !s.held.is_empty() {
                    let now = Instant::now();
                    s.held.retain(|_, until| *until > now);
                }
                let mut t = 0u64;
                let mut at = first;
                while at < end {
                    if !s.held.is_empty() && s.held.contains_key(&at) {
                        return None;
                    }
                    let key = *s.by_address.get(&at)?;
                    let armed = s.armed.get(&key)?;
                    if !s.held.is_empty() && armed.at.iter().any(|(a, _)| s.held.contains_key(a)) {
                        return None;
                    }
                    t = mix(t, key, s.epochs.get(&key).copied().unwrap_or(0));
                    at += BLOCK;
                }
                Some(t & !1)
            });
            if let Some(t) = fast_token {
                return Some(t);
            }
        }
    }
    let changes = crate::phys_section::changes();
    let Some(blocks) = crate::phys_section::memory_of(va, len) else {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 6 {
            crate::crash::log_line(&format!(
                "watch: {va:#x}+{len:#x} is not reservation memory: managed {} / {}, reserved (xmem) {}",
                crate::phys_section::managed(va),
                crate::phys_section::managed(va + len - 1),
                crate::xmem_reserve::range_tracked(va, len),
            ));
        }
        return missed(0);
    };
    with(|s| {
        // A slot changed since the look: try again at the next check.
        if crate::phys_section::changes() != changes {
            return missed(1);
        }
        if !s.held.is_empty() {
            let now = Instant::now();
            s.held.retain(|_, until| *until > now);
        }
        let mut t = 0u64;
        for (at, key, addresses) in &blocks {
            if s.held.contains_key(at) || addresses.iter().any(|a| s.held.contains_key(a)) {
                return missed(2);
            }
            if !s.armed.contains_key(key) {
                let mut done = Vec::with_capacity(addresses.len());
                for &a in addresses {
                    let armed_old = if s.known_rw.contains(&a) {
                        match os::arm_known_rw(a) {
                            Some(old) => Some(old),
                            None => {
                                s.known_rw.remove(&a);
                                os::arm(a)
                            }
                        }
                    } else {
                        os::arm(a)
                    };
                    match armed_old {
                        Some(old) => {
                            note_known_rw(s, a, old);
                            done.push((a, old));
                        }
                        None => {
                            for (a, old) in done {
                                os::protect(a, old);
                            }
                            return missed(3);
                        }
                    }
                }
                for &(a, _) in &done {
                    s.by_address.insert(a, *key);
                }
                s.armed.insert(*key, Armed { at: done });
                ARMS.fetch_add(1, Ordering::Relaxed);
            }
            t = mix(t, *key, s.epochs.get(key).copied().unwrap_or(0));
        }
        Some(t & !1)
    })
}

#[cfg(windows)]
pub(crate) mod os {
    use super::BLOCK;
    use std::ffi::c_void;

    /// `MEMORY_BASIC_INFORMATION` (also `crate::phys_section`'s).
    #[repr(C)]
    pub(crate) struct Mbi {
        pub base: usize,
        pub allocation_base: usize,
        pub allocation_protect: u32,
        pub partition: u16,
        pub region_size: usize,
        pub state: u32,
        pub protect: u32,
        pub kind: u32,
    }

    unsafe extern "system" {
        fn VirtualQuery(addr: *const c_void, info: *mut Mbi, len: usize) -> usize;
        fn VirtualProtect(a: *mut c_void, n: usize, p: u32, old: *mut u32) -> i32;
    }

    const MEM_COMMIT: u32 = 0x1000;

    unsafe extern "system" {
        fn GetWriteWatch(
            flags: u32,
            base: *mut c_void,
            size: usize,
            addresses: *mut *mut c_void,
            count: *mut usize,
            granularity: *mut u32,
        ) -> u32;
    }

    /// The pages written in `[at, at + len)` since the last call (into
    /// `out`), resetting them; `false` when the range is not write-watched.
    pub fn take_written(at: u64, len: u64, out: &mut Vec<u64>) -> bool {
        const RESET: u32 = 1;
        let mut buf: Vec<*mut c_void> =
            vec![std::ptr::null_mut(); (len / 4096 + 1).min(1 << 16) as usize];
        let mut cur = at;
        let end = at + len;
        while cur < end {
            let mut count = buf.len();
            let mut gran = 0u32;
            // SAFETY: `buf` holds `count` entries.
            let r = unsafe {
                GetWriteWatch(
                    RESET,
                    cur as *mut c_void,
                    (end - cur) as usize,
                    buf.as_mut_ptr(),
                    &mut count,
                    &mut gran,
                )
            };
            if r != 0 {
                return false;
            }
            out.extend(buf[..count].iter().map(|p| *p as u64));
            if count < buf.len() {
                break;
            }
            // Full: the rest after the last page reported.
            cur = buf[count - 1] as u64 + u64::from(gran.max(4096));
        }
        true
    }

    /// Whether `[at, at + len)` is committed and readable in one region.
    pub fn readable(at: u64, len: u64) -> bool {
        let mut info = std::mem::MaybeUninit::<Mbi>::zeroed();
        // SAFETY: a query only.
        let n = unsafe {
            VirtualQuery(
                at as *const c_void,
                info.as_mut_ptr(),
                std::mem::size_of::<Mbi>(),
            )
        };
        if n == 0 {
            return false;
        }
        // SAFETY: filled by VirtualQuery.
        let info = unsafe { info.assume_init() };
        let end = info.base as u64 + info.region_size as u64;
        info.state == MEM_COMMIT
            && info.protect & 0x101 == 0
            && info.protect != 0
            && at + len <= end
    }

    /// Whether all of `[at, at + len)` is committed for reading and writing.
    pub fn all_writable(at: u64, len: u64) -> bool {
        let end = at + len;
        let mut at = at;
        while at < end {
            let mut info = std::mem::MaybeUninit::<Mbi>::zeroed();
            // SAFETY: a query only, into a buffer of its size.
            let info = unsafe {
                let n = VirtualQuery(
                    at as *const c_void,
                    info.as_mut_ptr(),
                    std::mem::size_of::<Mbi>(),
                );
                if n == 0 {
                    return false;
                }
                info.assume_init()
            };
            if info.state != MEM_COMMIT || info.protect != 0x04 {
                return false;
            }
            at = info.base as u64 + info.region_size as u64;
        }
        true
    }

    pub fn protect(at: u64, protection: u32) {
        let mut old = 0;
        // SAFETY: a block of title memory armed by us.
        unsafe { VirtualProtect(at as *mut c_void, BLOCK as usize, protection, &mut old) };
    }

    /// The protection of the committed page at `at`.
    pub fn protection(at: u64) -> Option<u32> {
        let mut info = std::mem::MaybeUninit::<Mbi>::zeroed();
        // SAFETY: a query only.
        let n = unsafe {
            VirtualQuery(
                at as *const c_void,
                info.as_mut_ptr(),
                std::mem::size_of::<Mbi>(),
            )
        };
        if n == 0 {
            return None;
        }
        // SAFETY: filled by VirtualQuery.
        let info = unsafe { info.assume_init() };
        (info.state == MEM_COMMIT).then_some(info.protect)
    }

    /// Sets the protection of the pages of `[at, at + len)`; what the first
    /// had before.
    pub fn protect_range(at: u64, len: u64, protection: u32) -> Option<u32> {
        let mut old = 0;
        // SAFETY: committed title memory.
        (unsafe { VirtualProtect(at as *mut c_void, len as usize, protection, &mut old) } != 0)
            .then_some(old)
    }

    /// Makes block `at` read-only when it is committed and writable as one
    /// region; its protection before.
    pub fn arm(at: u64) -> Option<u32> {
        let mut info = std::mem::MaybeUninit::<Mbi>::zeroed();
        // SAFETY: a query only.
        let n = unsafe {
            VirtualQuery(
                at as *const c_void,
                info.as_mut_ptr(),
                std::mem::size_of::<Mbi>(),
            )
        };
        if n == 0 {
            return None;
        }
        // SAFETY: filled by VirtualQuery.
        let info = unsafe { info.assume_init() };
        if info.state != MEM_COMMIT || info.base as u64 != at || (info.region_size as u64) < BLOCK {
            return None;
        }
        let read_only = match info.protect {
            0x04 => 0x02, // read/write -> read-only
            0x40 => 0x20, // execute read/write -> execute read
            _ => return None,
        };
        let mut old = 0;
        // SAFETY: a committed block of title memory, as queried.
        (unsafe { VirtualProtect(at as *mut c_void, BLOCK as usize, read_only, &mut old) } != 0)
            .then_some(old)
    }

    /// Fast path for a block previously confirmed to be committed `PAGE_READWRITE`
    /// (`0x04`): skips `VirtualQuery` and calls `VirtualProtect` directly. If the
    /// prior protection is no longer `0x04`, restores `old` and returns `None` so
    /// the caller falls back to [`arm`].
    pub fn arm_known_rw(at: u64) -> Option<u32> {
        let mut old = 0;
        // SAFETY: previously confirmed committed block of title memory; if its
        // protection changed we restore it immediately and fall back to `arm`.
        if unsafe { VirtualProtect(at as *mut c_void, BLOCK as usize, 0x02, &mut old) } == 0 {
            return None;
        }
        if old == 0x04 {
            return Some(old);
        }
        let mut _ignored = 0;
        unsafe { VirtualProtect(at as *mut c_void, BLOCK as usize, old, &mut _ignored) };
        None
    }
}

#[cfg(not(windows))]
pub(crate) mod os {
    pub fn readable(_at: u64, _len: u64) -> bool {
        false
    }
    pub fn take_written(_at: u64, _len: u64, _out: &mut Vec<u64>) -> bool {
        false
    }
    pub fn all_writable(_at: u64, _len: u64) -> bool {
        true
    }
    pub fn protect(_at: u64, _protection: u32) {}
    pub fn arm(_at: u64) -> Option<u32> {
        None
    }
    pub fn arm_known_rw(_at: u64) -> Option<u32> {
        None
    }
    pub fn protection(_at: u64) -> Option<u32> {
        None
    }
    pub fn protect_range(_at: u64, _len: u64, _protection: u32) -> Option<u32> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_changed_is_told_once_and_all_of_it_when_too_much_did() {
        // (Other tests write at the same time.)
        let (a, b) = (0x10_5550_0000u64, 0x10_5560_0000u64);
        let mut out = Vec::new();
        // From a call's answer, as who asks does: what is not yet told may
        // still be added to.
        let since = changes(0, &mut out);
        bump_epoch_range(a + 0x10, 16);
        bump_epoch_range(b, 0x2_0000);
        out.clear();
        let next = changes(since, &mut out);
        // (Within one range told, maybe with another test's beside it.)
        let told = |out: &[(u64, u64)], at: u64, len: u64| {
            out.iter()
                .any(|&(b, l)| b <= at && at + len <= b.saturating_add(l))
        };
        assert!(told(&out, a, 0x1_0000) && told(&out, b, 0x2_0000));
        // Written again after it was told: told again.
        bump_epoch_range(b, 0x2_0000);
        out.clear();
        let next = changes(next, &mut out);
        assert!(told(&out, b, 0x2_0000) && !out.contains(&(a, 0x1_0000)));
        // (Apart, or they would be made one.)
        for i in 0..=CHANGES_KEPT as u64 {
            bump_epoch_range(a + (i % 16) * 0x10_0000, 1);
        }
        out.clear();
        changes(next, &mut out);
        assert_eq!(out, [(0, u64::MAX)]);
    }

    #[test]
    fn blocks_written_one_after_another_take_one_place() {
        let a = 0x10_7770_0000u64;
        let mut out = Vec::new();
        let since = changes(0, &mut out);
        out.clear();
        // More of them than are kept, over and over the same sixteen.
        for i in 0..3 * CHANGES_KEPT as u64 {
            note_change(a + (i % 16) * 0x1_0000, 0x1_0000);
        }
        let next = changes(since, &mut out);
        // Far fewer places taken than writes, and every block written lies in
        // a range told. (Other tests may tell of all memory meanwhile.)
        assert!(out.len() < CHANGES_KEPT, "{}", out.len());
        for k in 0..16 {
            let at = a + k * 0x1_0000;
            assert!(
                out.iter()
                    .any(|&(b, l)| b <= at && at + 0x1_0000 <= b.saturating_add(l)),
                "block {k}"
            );
        }
        // Told ones are not added to: the next write is told anew.
        note_change(a, 0x1_0000);
        out.clear();
        changes(next, &mut out);
        assert!(
            out.iter()
                .any(|&(b, l)| b <= a && a + 0x1_0000 <= b.saturating_add(l))
        );
    }

    #[test]
    fn a_page_shown_twice_is_a_write_to_its_two_addresses_only() {
        let slot = |va: u64| &REGION_EPOCHS[region_slot(va >> REGION_SHIFT)];
        let (heap, streamed) = (0x10_3a51_0000u64, 0x4b_9d17_0000u64);
        let other = [0x10_9d17_0000u64, 0x48_3a51_0000, 0x4b_9d18_0000];
        let before = other.map(|va| slot(va).load(Ordering::Acquire));
        let since = epoch();
        bump_shown(&[heap, streamed]);
        assert!(written_since(heap, 16, since) && written_since(streamed, 16, since));
        assert_eq!(other.map(|va| slot(va).load(Ordering::Acquire)), before);
    }

    #[test]
    fn video_written_invalidates_all_four_cached_planes() {
        handler_installed(true);
        let planes = [
            (0x2_0000_0000u64, 0x0080_0000u64),
            (0x2_0100_0000u64, 0x0020_0000u64),
            (0x2_0200_0000u64, 0x0020_0000u64),
            (0x2_0300_0000u64, 0x0080_0000u64),
        ];
        for &(va, len) in &planes {
            video_written(va, len);
        }
        let before: Vec<_> = planes.iter().map(|&(va, len)| token(va, len)).collect();
        for &(va, len) in &planes {
            video_written(va, len);
        }
        let after: Vec<_> = planes.iter().map(|&(va, len)| token(va, len)).collect();
        for i in 0..planes.len() {
            assert!(before[i].is_some(), "plane {i} should have initial token");
            assert_ne!(
                before[i], after[i],
                "plane {i} token must update immediately after sequential video_written"
            );
        }
    }

    #[test]
    fn known_rw_tracks_rw_blocks_and_clears_ranges() {
        let mut s = State::default();
        note_known_rw(&mut s, 0x1000_0000, 0x04);
        note_known_rw(&mut s, 0x1001_0000, 0x04);
        note_known_rw(&mut s, 0x1002_0000, 0x40);
        assert!(s.known_rw.contains(&0x1000_0000));
        assert!(s.known_rw.contains(&0x1001_0000));
        assert!(!s.known_rw.contains(&0x1002_0000));
        // Non-RW replaces RW entry.
        note_known_rw(&mut s, 0x1001_0000, 0x40);
        assert!(!s.known_rw.contains(&0x1001_0000));
        // Range clear removes overlapping entries only (including huge ranges).
        note_known_rw(&mut s, 0x1003_0000, 0x04);
        clear_known_rw_range(&mut s, 0x1000_0000, BLOCK);
        assert!(!s.known_rw.contains(&0x1000_0000));
        assert!(s.known_rw.contains(&0x1003_0000));
        clear_known_rw_range(&mut s, 0x1000_0000, 1 << 40);
        assert!(s.known_rw.is_empty());
    }

    #[test]
    fn cold_2mib_chunk_hash_invalidates_on_single_page_write() {
        let mut s = State::default();
        let base = 0x20_0000_0000u64; // 2 MiB aligned
        let end = base + COLD_CHUNK;
        let t_cold1 = write_watched_token(&s, base, end, 7);
        let t_cold2 = write_watched_token(&s, base, end, 7);
        assert_eq!(t_cold1, t_cold2);
        // Touch a single 64 KiB page inside the 2 MiB chunk.
        note_written_pages(&mut s, &[base + 5 * BLOCK]);
        let t_dirty = write_watched_token(&s, base, end, 7);
        assert_ne!(
            t_cold1, t_dirty,
            "single page write must invalidate cold chunk token"
        );
        // An unrelated chunk remains cold and clearing removes journal entries.
        let other = base + COLD_CHUNK;
        assert_eq!(s.chunk_epochs.get(&other).copied().unwrap_or(0), 0);
        clear_chunk_range(&mut s, base, COLD_CHUNK);
        assert!(!s.chunk_epochs.contains_key(&base));
        assert_eq!(
            write_watched_token(&s, base, end, 8),
            write_watched_token(&s, base, end, 8)
        );
    }
}
