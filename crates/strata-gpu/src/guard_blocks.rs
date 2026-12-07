//! Title writes to memory that cannot be write-watched, found by 64 KiB
//! blocks left read-only after the GPU's copy took them.
//!
//! Windows records writes (`MEM_WRITE_WATCH`) only for memory reserved with
//! it, and title memory at fixed addresses is not: XMem reservations are
//! committed into placeholders, which do not take the flag. Such memory is
//! Tier 1 (the GPU reads it over the bus) unless something else says what
//! the title wrote. This is that something, as CNF-Larp's `watch.rs` does
//! for its physical-page views:
//!
//! - A [`GuardedRange`] covers one committed host range in 64 KiB blocks
//!   (the console's page; finer blocks cost more checks than they save).
//! - A block the GPU's copy is current for is read-only (*armed*). The
//!   first CPU write to it faults; [`on_write_fault`], called from Strata's
//!   vectored handler, gives the block its write access back, notes it
//!   written, and the write runs again.
//! - Before GPU work, [`GuardedRange::take_written`] re-arms each written
//!   block *before* the caller copies it, so a write during the copy faults
//!   and counts for the next pass instead of being lost.
//! - The kernel does not fault on a read-only page; a system call that
//!   writes into an armed block fails. Strata's own wrappers of such calls
//!   ([`open_for_kernel`]) open the blocks first; an asynchronous write is
//!   *held* open (and reported written at every pass) until it is surely done.
//!
//! The handler takes the registry's read lock and the range's own lock;
//! neither is held by anything that writes title memory, so a fault cannot
//! wait on itself.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// The tracked unit: the console's 64 KiB page.
pub const BLOCK: usize = 64 * 1024;

/// How long a block an asynchronous kernel write targets stays open.
pub const HOLD: Duration = Duration::from_secs(5);

/// The GPU's copy is current; the block is read-only.
const ARMED: u8 = 0;
/// Written since the last pass; the block is writable.
const WRITTEN: u8 = 1;
/// Open for a kernel write that may still be running; writable, and
/// reported written at every pass until its hold ends.
const HELD: u8 = 2;

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualProtect(addr: *mut std::ffi::c_void, size: usize, new: u32, old: *mut u32) -> i32;
}

const PAGE_READONLY: u32 = 0x02;
const PAGE_READWRITE: u32 = 0x04;

/// Whether Strata's vectored handler forwards write faults here; ranges are
/// only armed once it does (an unhandled fault would end the title).
static HANDLER_READY: AtomicBool = AtomicBool::new(false);

static RANGES: RwLock<Vec<Arc<GuardedRange>>> = RwLock::new(Vec::new());

static FAULTS: AtomicU64 = AtomicU64::new(0);
static REARMED: AtomicU64 = AtomicU64::new(0);

/// `STRATA_GUARDED_MIRRORS=1`: give committed XMem reservation chunks a VRAM
/// copy tracked by guarded blocks instead of letting shaders read them over
/// the bus (Tier 1).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_GUARDED_MIRRORS").is_ok_and(|v| v == "1"))
}

/// Called once the vectored handler that calls [`on_write_fault`] is in place.
pub fn handler_installed(ready: bool) {
    HANDLER_READY.store(ready, Ordering::Release);
}

pub fn handler_ready() -> bool {
    HANDLER_READY.load(Ordering::Acquire)
}

/// `(write faults taken, blocks re-armed)` since the start.
pub fn counts() -> (u64, u64) {
    (
        FAULTS.load(Ordering::Relaxed),
        REARMED.load(Ordering::Relaxed),
    )
}

/// One committed host range tracked by blocks.
pub struct GuardedRange {
    base: usize,
    size: usize,
    state: Box<[AtomicU8]>,
    /// When each held block's hold ends (only read under `lock`).
    held_until: Mutex<Vec<Option<Instant>>>,
    /// Serialises protection changes with their state changes.
    lock: Mutex<()>,
}

impl GuardedRange {
    fn new(base: usize, size: usize) -> Self {
        let blocks = size.div_ceil(BLOCK);
        Self {
            base,
            size,
            // Writable and written until the first pass arms it.
            state: (0..blocks).map(|_| AtomicU8::new(WRITTEN)).collect(),
            held_until: Mutex::new(vec![None; blocks]),
            lock: Mutex::new(()),
        }
    }

    pub fn base(&self) -> usize {
        self.base
    }

    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    fn contains(&self, addr: usize) -> bool {
        addr >= self.base && addr - self.base < self.size
    }

    /// The bytes of block `i`: `(offset, len)`.
    fn block(&self, i: usize) -> (usize, usize) {
        let off = i * BLOCK;
        (off, BLOCK.min(self.size - off))
    }

    fn protect(&self, i: usize, protection: u32) -> bool {
        let (off, len) = self.block(i);
        protect(self.base + off, len, protection)
    }

    /// A write fault at `addr`, inside this range: opens its block.
    fn fault(&self, addr: usize) -> bool {
        thread_local! {
            /// The block this thread last found already open at a fault.
            static OPEN_AT_FAULT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        let i = (addr - self.base) / BLOCK;
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.state[i].load(Ordering::Acquire) != ARMED {
            // Opened by another thread meanwhile: the write can run again.
            // Faulting twice on an open block is a fault of another kind
            // (the title's own protection): not ours to take.
            let block = self.base + i * BLOCK;
            return OPEN_AT_FAULT.with(|seen| seen.replace(block) != block);
        }
        OPEN_AT_FAULT.with(|seen| seen.set(0));
        if !self.protect(i, PAGE_READWRITE) {
            return false;
        }
        self.state[i].store(WRITTEN, Ordering::Release);
        FAULTS.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// The byte ranges `(offset, len)` written since the last pass, joined,
    /// with their blocks armed again (held blocks are reported, not armed,
    /// until their hold ends). Copy them only after this returns.
    pub fn take_written(&self) -> Vec<(usize, usize)> {
        let now = Instant::now();
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut held = self.held_until.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<(usize, usize)> = Vec::new();
        for i in 0..self.state.len() {
            let state = self.state[i].load(Ordering::Acquire);
            if state == ARMED {
                continue;
            }
            let still_held = state == HELD && held[i].is_some_and(|t| now < t);
            if !still_held {
                held[i] = None;
                if self.protect(i, PAGE_READONLY) {
                    self.state[i].store(ARMED, Ordering::Release);
                    REARMED.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.state[i].store(WRITTEN, Ordering::Release);
                }
            }
            let (off, len) = self.block(i);
            match out.last_mut() {
                Some(last) if last.0 + last.1 == off => last.1 += len,
                _ => out.push((off, len)),
            }
        }
        out
    }

    /// Forgets writes to blocks wholly inside `offset..offset + len` (bytes
    /// Strata itself brought back from the GPU), arming them again. Blocks
    /// only partly inside stay written: the title's own bytes may share them.
    pub fn forget(&self, offset: usize, len: usize) {
        let end = offset.saturating_add(len).min(self.size);
        let first = offset.div_ceil(BLOCK);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        for i in first..self.state.len() {
            let (off, n) = self.block(i);
            if off + n > end {
                break;
            }
            if self.state[i].load(Ordering::Acquire) == WRITTEN && self.protect(i, PAGE_READONLY) {
                self.state[i].store(ARMED, Ordering::Release);
            }
        }
    }

    /// Opens the blocks of `addr..addr + len` (clamped to this range) for a
    /// kernel write; `hold` keeps them open until it surely ended.
    fn open(&self, addr: usize, len: usize, hold: Option<Instant>) {
        let range_end = self.base.saturating_add(self.size);
        let start = addr.max(self.base).saturating_sub(self.base);
        let end = addr
            .saturating_add(len)
            .min(range_end)
            .saturating_sub(self.base);
        if start >= end {
            return;
        }
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut held = self.held_until.lock().unwrap_or_else(|e| e.into_inner());
        for i in start / BLOCK..end.div_ceil(BLOCK) {
            if self.state[i].load(Ordering::Acquire) == ARMED && !self.protect(i, PAGE_READWRITE) {
                continue;
            }
            match hold {
                Some(until) => {
                    held[i] = Some(held[i].map_or(until, |t| t.max(until)));
                    self.state[i].store(HELD, Ordering::Release);
                }
                None if self.state[i].load(Ordering::Acquire) != HELD => {
                    self.state[i].store(WRITTEN, Ordering::Release);
                }
                None => {}
            }
        }
    }

    /// Makes every block writable again (before the range is released).
    fn disarm(&self) {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        for i in 0..self.state.len() {
            if self.state[i].swap(WRITTEN, Ordering::AcqRel) == ARMED {
                self.protect(i, PAGE_READWRITE);
            }
        }
    }
}

#[cfg(windows)]
fn protect(addr: usize, len: usize, protection: u32) -> bool {
    let mut old = 0u32;
    // SAFETY: a committed range a `GuardedRange` covers.
    unsafe { VirtualProtect(addr as *mut std::ffi::c_void, len, protection, &mut old) != 0 }
}

#[cfg(not(windows))]
fn protect(addr: usize, len: usize, protection: u32) -> bool {
    unsafe extern "C" {
        fn mprotect(addr: *mut std::ffi::c_void, len: usize, prot: i32) -> i32;
    }
    let prot = if protection == PAGE_READONLY { 1 } else { 3 };
    // SAFETY: a committed, page-aligned range a `GuardedRange` covers.
    unsafe { mprotect(addr as *mut std::ffi::c_void, len, prot) == 0 }
}

/// Starts tracking `base..base + size` (committed, 64 KiB aligned). Its
/// blocks start written; the first [`GuardedRange::take_written`] arms them.
/// `None` when no handler takes the faults or the range overlaps another.
pub fn track(base: usize, size: usize) -> Option<Arc<GuardedRange>> {
    let end = base.checked_add(size)?;
    if !handler_ready() || base % BLOCK != 0 || size == 0 {
        return None;
    }
    let range = Arc::new(GuardedRange::new(base, size));
    let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
    let at = ranges.partition_point(|r| r.base < base);
    let overlaps_prev = at > 0 && ranges[at - 1].base.saturating_add(ranges[at - 1].size) > base;
    let overlaps_next = ranges.get(at).is_some_and(|r| r.base < end);
    if overlaps_prev || overlaps_next {
        return None;
    }
    ranges.insert(at, Arc::clone(&range));
    Some(range)
}

/// Stops tracking `range` and leaves its memory writable.
pub fn untrack(range: &Arc<GuardedRange>) {
    {
        let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
        ranges.retain(|r| !Arc::ptr_eq(r, range));
    }
    range.disarm();
}

fn find(addr: usize) -> Option<Arc<GuardedRange>> {
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    let at = ranges.partition_point(|r| r.base <= addr);
    at.checked_sub(1)
        .map(|i| &ranges[i])
        .filter(|r| r.contains(addr))
        .cloned()
}

/// A write fault at `addr`. `true` when it was an armed block of a tracked
/// range, now writable: the handler continues execution and the write runs
/// again. `false`: not ours.
pub fn on_write_fault(addr: usize) -> bool {
    match find(addr) {
        Some(range) => range.fault(addr),
        None => false,
    }
}

/// Opens every tracked block in `addr..addr + len` before a system call
/// writes there. `asynchronous`: the call may write after it returns
/// (overlapped I/O), so the blocks stay open for [`HOLD`].
pub fn open_for_kernel(addr: usize, len: usize, asynchronous: bool) {
    if len == 0 {
        return;
    }
    let end = addr.saturating_add(len);
    let ranges: Vec<_> = {
        let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
        if ranges.is_empty() {
            return;
        }
        ranges
            .iter()
            .filter(|r| r.base < end && addr < r.base.saturating_add(r.size))
            .cloned()
            .collect()
    };
    let hold = asynchronous.then(|| Instant::now() + HOLD);
    for range in ranges {
        range.open(addr, len, hold);
    }
}

/// A vectored handler for tests, as Strata's own forwards write faults.
#[cfg(all(test, windows))]
pub(crate) mod test_support {
    use super::*;

    unsafe extern "system" {
        fn AddVectoredExceptionHandler(
            first: u32,
            h: unsafe extern "system" fn(*mut Pointers) -> i32,
        ) -> *mut std::ffi::c_void;
        fn RemoveVectoredExceptionHandler(h: *mut std::ffi::c_void) -> u32;
    }

    #[repr(C)]
    struct Record {
        code: u32,
        flags: u32,
        record: *mut Record,
        address: *mut std::ffi::c_void,
        count: u32,
        info: [usize; 15],
    }

    #[repr(C)]
    struct Pointers {
        record: *mut Record,
        context: *mut std::ffi::c_void,
    }

    unsafe extern "system" fn handler(p: *mut Pointers) -> i32 {
        let r = unsafe { &*(*p).record };
        if r.code == 0xC000_0005 && r.count >= 2 && r.info[0] == 1 && on_write_fault(r.info[1]) {
            return -1;
        }
        0
    }

    /// The handler, installed while this lives; tests that guard memory
    /// run one at a time.
    pub(crate) struct Installed {
        handle: *mut std::ffi::c_void,
        _serial: std::sync::MutexGuard<'static, ()>,
    }

    pub(crate) fn install() -> Installed {
        static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
        let serial = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let handle = unsafe { AddVectoredExceptionHandler(1, handler) };
        assert!(!handle.is_null());
        handler_installed(true);
        Installed {
            handle,
            _serial: serial,
        }
    }

    impl Drop for Installed {
        fn drop(&mut self) {
            unsafe { RemoveVectoredExceptionHandler(self.handle) };
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    unsafe extern "system" {
        fn VirtualAlloc(
            addr: *mut std::ffi::c_void,
            size: usize,
            kind: u32,
            prot: u32,
        ) -> *mut std::ffi::c_void;
        fn VirtualFree(addr: *mut std::ffi::c_void, size: usize, kind: u32) -> i32;
    }

    fn with_range(blocks: usize, f: impl FnOnce(*mut u8, &Arc<GuardedRange>)) {
        let _handler = test_support::install();
        let size = blocks * BLOCK;
        let p = unsafe { VirtualAlloc(std::ptr::null_mut(), size, 0x3000, 0x04) } as *mut u8;
        assert!(!p.is_null());
        let range = track(p as usize, size).expect("tracked");
        f(p, &range);
        untrack(&range);
        unsafe { VirtualFree(p.cast(), 0, 0x8000) };
    }

    #[test]
    fn writes_after_arming_are_found_by_block_and_the_rest_stay_armed() {
        with_range(4, |p, range| {
            assert_eq!(
                range.take_written(),
                vec![(0, 4 * BLOCK)],
                "new memory is all written"
            );
            assert!(range.take_written().is_empty());
            unsafe {
                p.add(BLOCK + 7).write_volatile(1);
                p.add(BLOCK + 9).write_volatile(2);
                p.add(3 * BLOCK).write_volatile(3);
            }
            assert_eq!(
                range.take_written(),
                vec![(BLOCK, BLOCK), (3 * BLOCK, BLOCK)]
            );
            assert!(range.take_written().is_empty());
            unsafe { p.add(2 * BLOCK).write_volatile(4) };
            unsafe { p.add(3 * BLOCK).write_volatile(5) };
            assert_eq!(range.take_written(), vec![(2 * BLOCK, 2 * BLOCK)]);
            assert_eq!(unsafe { p.add(3 * BLOCK).read_volatile() }, 5);
        });
    }

    #[test]
    fn kernel_writes_open_their_blocks_and_held_blocks_report_each_pass() {
        with_range(3, |p, range| {
            range.take_written();
            open_for_kernel(p as usize + 10, 20, false);
            open_for_kernel(p as usize + 2 * BLOCK, 1, true);
            // Writable without a fault: what the kernel needs.
            unsafe { p.add(10).write_volatile(1) };
            let (faults, _) = counts();
            unsafe { p.add(2 * BLOCK).write_volatile(1) };
            assert_eq!(counts().0, faults);
            assert_eq!(range.take_written(), vec![(0, BLOCK), (2 * BLOCK, BLOCK)]);
            assert_eq!(range.take_written(), vec![(2 * BLOCK, BLOCK)], "held");
        });
    }

    #[test]
    fn forgetting_arms_only_whole_blocks() {
        with_range(2, |p, range| {
            range.take_written();
            unsafe {
                p.write_volatile(1);
                p.add(BLOCK).write_volatile(1);
            }
            range.forget(0, BLOCK + 10);
            assert_eq!(range.take_written(), vec![(BLOCK, BLOCK)]);
        });
    }

    #[test]
    fn overlapping_ranges_are_refused() {
        with_range(2, |p, _| {
            assert!(track(p as usize + BLOCK, BLOCK).is_none());
        });
    }

    #[test]
    fn overflowing_range_is_refused() {
        let _handler = test_support::install();
        let high_base = usize::MAX - (BLOCK - 1);
        assert!(track(high_base, BLOCK).is_none());
    }
}
