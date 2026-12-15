//! Which title memory was written since a cache of it (a texture) was
//! checked, so an unchanged texture is used again without reading it.
//!
//! The design is CNF-Larp's and MiniXS's `watch.rs` (the guarded part), as
//! `strata_gpu::guard_blocks` already ports it for mirrors: once a cache has
//! checked a range, its 64 KiB blocks are left read-only (*armed*), and the
//! first write to one faults. [`on_write_fault`] (from Strata's vectored
//! handler) gives the block its access back, counts the write in the block's
//! *epoch*, and the write runs again. A cache keeps the [`token`] of what it
//! checked (the blocks' memory and epochs); while every block stays armed
//! and the token is the same, nothing wrote there.
//!
//! A physical page is the same memory at each of its views and its
//! section's home (`phys_section`), so a block of a view is armed at all of
//! them (MiniXS `protect_aliases`), and its epoch is the page's. A new view
//! of an armed page, a slot that changes and a protection the title sets
//! disarm the page first (`phys_section` calls [`slot_changing`] and
//! [`page_showing`]).
//!
//! What page protection does not see is reported: system calls that write
//! title memory open the blocks first ([`open`]: the `ReadFile` wrappers,
//! and GPU imports, which may refuse read-only pages); GPU copies count in
//! the epochs of their destination ([`gpu_wrote`]); shaders that may store
//! through raw pointers count in `strata_gpu::dirty_log::gpu_raw_stores`,
//! which the texture cache keeps beside the token.
//!
//! Memory of XMem reservations is watched that way (every change to it
//! goes through `phys_section`). Committed `XMemVirtualAlloc` memory is
//! allocated with `MEM_WRITE_WATCH` instead, and its written pages are
//! taken from `GetWriteWatch` (MiniXS's way for plain memory; it sees
//! system calls' writes too). `STRATA_TEX_WATCH=0` turns it off.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const BLOCK: u64 = crate::phys_section::PAGE;
/// How long blocks an asynchronous system call writes stay unarmed.
const HOLD: Duration = Duration::from_secs(5);

/// A block's memory: `(section, index)` of a physical page, `(0, address)`
/// of a private page.
type Key = (usize, u64);

struct Armed {
    /// Every address of the memory, with its protection before arming.
    at: Vec<(u64, u32)>,
}

#[derive(Default)]
struct State {
    epochs: HashMap<Key, u64>,
    armed: HashMap<Key, Armed>,
    /// Armed addresses, to the memory they show.
    by_address: HashMap<u64, Key>,
    /// Blocks an asynchronous system call may still write, until when.
    held: HashMap<u64, Instant>,
    /// Write-watched allocations: base to (length, generation).
    allocs: std::collections::BTreeMap<u64, (u64, u64)>,
    next_gen: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static HANDLER_READY: AtomicBool = AtomicBool::new(false);
static WATCH_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Lock-free per-64 KiB-block epoch table (modeled on vodka `watch.rs`) so
/// `TOKEN_CACHE` validates cached tokens with pure atomic loads and zero
/// mutex contention.
const REGION_SHIFT: u32 = 16;
const REGION_SLOTS: usize = 1 << 16;
const REGION_MASK: usize = REGION_SLOTS - 1;
const REGION_MAX_BLOCKS: u64 = 4096;
static REGION_EPOCHS: [AtomicU64; REGION_SLOTS] = [const { AtomicU64::new(0) }; REGION_SLOTS];
static GLOBAL_EPOCH: AtomicU64 = AtomicU64::new(0);

fn bump_epoch() {
    let ep = WATCH_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
    GLOBAL_EPOCH.fetch_max(ep, Ordering::Release);
}

fn bump_epoch_range(va: u64, len: u64) {
    let ep = WATCH_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
    let end = va.saturating_add(len.max(1));
    let first = va >> REGION_SHIFT;
    let last = end.saturating_sub(1) >> REGION_SHIFT;
    if last.saturating_sub(first) >= REGION_MAX_BLOCKS {
        GLOBAL_EPOCH.fetch_max(ep, Ordering::Release);
        return;
    }
    for blk in first..=last {
        REGION_EPOCHS[(blk as usize) & REGION_MASK].fetch_max(ep, Ordering::Release);
    }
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
        "watch: {} writes, {} arms, misses {} not reserved / {} changing / {} held / {} protection",
        FAULTS.swap(0, Ordering::Relaxed),
        ARMS.swap(0, Ordering::Relaxed),
        MISSES[0].swap(0, Ordering::Relaxed),
        MISSES[1].swap(0, Ordering::Relaxed),
        MISSES[2].swap(0, Ordering::Relaxed),
        MISSES[3].swap(0, Ordering::Relaxed),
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
    });
    bump_epoch_range(base, len);
}

/// The allocation at `base` is freed.
pub fn freed(base: u64) {
    if !wanted() {
        return;
    }
    let removed = with(|s| s.allocs.remove(&base));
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

/// Takes the pages written in `[first, end)` (block aligned, inside one
/// write-watched allocation) since the last look into the blocks' epochs,
/// and gives the range's token. Called under the lock: looks are ordered.
fn write_watched(s: &mut State, first: u64, end: u64, generation: u64) -> Option<u64> {
    let mut written = Vec::new();
    if !os::take_written(first, end - first, &mut written) {
        return None;
    }
    for page in written {
        *s.epochs.entry((0, page & !(BLOCK - 1))).or_default() += 1;
    }
    let mut t = mix(0, (usize::MAX, generation), 0);
    let mut at = first;
    while at < end {
        t = mix(t, (0, at), s.epochs.get(&(0, at)).copied().unwrap_or(0));
        at += BLOCK;
    }
    Some(t)
}

/// Writes and arms so far (for the stats line).
pub fn counts() -> (u64, u64) {
    (FAULTS.load(Ordering::Relaxed), ARMS.load(Ordering::Relaxed))
}

/// Gives every address of `key` its protection back and counts a write.
fn disarm(s: &mut State, key: Key) {
    let mut min_va = u64::MAX;
    let mut max_end = 0u64;
    if let Some(a) = s.armed.remove(&key) {
        for (at, old) in a.at {
            s.by_address.remove(&at);
            os::protect(at, old);
            min_va = min_va.min(at);
            max_end = max_end.max(at.saturating_add(BLOCK));
        }
    }
    *s.epochs.entry(key).or_default() += 1;
    if min_va < max_end {
        bump_epoch_range(min_va, max_end - min_va);
    } else {
        bump_epoch();
    }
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
            None => false,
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
        if let Some(key) = s.by_address.get(&at).copied() {
            disarm(s, key);
        }
        // A private page there now or before: new memory.
        *s.epochs.entry((0, at)).or_default() += 1;
    });
    bump_epoch_range(at, BLOCK);
}

/// Physical page `key` is getting a new view (writable): its other views
/// are not kept read-only.
pub fn page_showing(key: Key) {
    if !enabled() {
        return;
    }
    with(|s| {
        if s.armed.contains_key(&key) {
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

/// A section (`phys_section`) is unmapped: its pages' addresses are
/// forgotten without touching them (they are going away).
pub fn section_gone(section: usize) {
    with(|s| {
        let keys: Vec<Key> = s.armed.keys().filter(|k| k.0 == section).copied().collect();
        for key in keys {
            if let Some(a) = s.armed.remove(&key) {
                for (at, _) in a.at {
                    s.by_address.remove(&at);
                }
            }
        }
    });
    bump_epoch();
}

/// The title closed a write lock on `[va, va + len)` (`crate::tex_locks`,
/// MiniXS `lock_written`): the memory holds the resource's contents now,
/// so its textures are read again at their next use.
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

/// Video planes the title's player told were written (`crate::bink_planes`,
/// MiniXS/vodka texture events `video_written`): start to (end, epoch, when).
/// They are never armed: the decoder rewrites every block of a plane each
/// frame, and a fault per block (with its aliases' protection changes) and
/// arming them again at each read made a 4K movie run at 5 frames a second.
/// Their token is the epoch of the last write-back instead.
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
    (end <= e && when.elapsed() < VIDEO_STALE).then(|| mix(0x7669_6465_6f00, (1, start), epoch))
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
    guard: HashMap<(u64, u64), (u64, u64)>,
    ww: HashMap<(u64, u64), (u64, Instant, u64)>,
}

const TOKEN_CACHE_CAP: usize = 65536;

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
        if REGION_EPOCHS[(blk as usize) & REGION_MASK].load(Ordering::Acquire) > since_ep {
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
            return (write_watched(s, first.max(b), wend, generation), true);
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
        (Some(t), false)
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
    // A kernel read into these bytes is under way ([`open`] disarmed them
    // for it): arming now would make its write fail (MiniXS keeps guards
    // open across a read in place). Not watched this time; read again.
    if crate::phys_section::read_under_way(va, len) {
        return missed(2);
    }
    {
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
            Some(write_watched(s, first, wend, generation))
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
        let now = Instant::now();
        s.held.retain(|_, until| *until > now);
        let mut t = 0u64;
        for (at, key, addresses) in &blocks {
            if s.held.contains_key(at) || addresses.iter().any(|a| s.held.contains_key(a)) {
                return missed(2);
            }
            if !s.armed.contains_key(key) {
                let mut done = Vec::with_capacity(addresses.len());
                for &a in addresses {
                    match os::arm(a) {
                        Some(old) => done.push((a, old)),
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
        Some(t)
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

    pub fn protect(at: u64, protection: u32) {
        let mut old = 0;
        // SAFETY: a block of title memory armed by us.
        unsafe { VirtualProtect(at as *mut c_void, BLOCK as usize, protection, &mut old) };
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
}

#[cfg(not(windows))]
pub(crate) mod os {
    pub fn readable(_at: u64, _len: u64) -> bool {
        false
    }
    pub fn take_written(_at: u64, _len: u64, _out: &mut Vec<u64>) -> bool {
        false
    }
    pub fn protect(_at: u64, _protection: u32) {}
    pub fn arm(_at: u64) -> Option<u32> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
