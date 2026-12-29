//! Host pages whose CPU writes Windows records (`MEM_WRITE_WATCH`).
//!
//! The console's CPU and GPU share memory; a PC's do not. A Tier 2 mirror
//! keeps the title's bytes in host pages like these and a copy in VRAM:
//! before GPU work only the pages the title wrote since the last look are
//! uploaded, page-exact, instead of hashing or re-sending whole buffers.

#[cfg(windows)]
use std::ffi::c_void;

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
    fn GetWriteWatch(
        flags: u32,
        base: *mut c_void,
        size: usize,
        addresses: *mut *mut c_void,
        count: *mut usize,
        granularity: *mut u32,
    ) -> u32;
    fn ResetWriteWatch(base: *mut c_void, size: usize) -> u32;
    fn VirtualProtect(
        addr: *mut c_void,
        size: usize,
        new_protect: u32,
        old_protect: *mut u32,
    ) -> i32;
}

#[cfg(windows)]
const MEM_COMMIT_RESERVE_WATCH: u32 = 0x1000 | 0x2000 | 0x20_0000;
#[cfg(windows)]
const MEM_RELEASE: u32 = 0x8000;
#[cfg(windows)]
const PAGE_READWRITE: u32 = 0x04;
#[cfg(windows)]
const PAGE_GUARD: u32 = 0x100;
#[cfg(windows)]
const WRITE_WATCH_FLAG_RESET: u32 = 1;
pub const PAGE: usize = 4096;

/// Lock-free 2-level atomic dirty-page bitmap for O(dirty) page draining.
pub struct DirtyRadix {
    words: Vec<std::sync::atomic::AtomicU64>,
    pages: usize,
}

impl DirtyRadix {
    pub fn new(pages: usize) -> Self {
        let n_words = pages.div_ceil(64).max(1);
        let words = (0..n_words)
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect();
        Self { words, pages }
    }

    #[inline]
    pub fn mark(&self, page_idx: usize) {
        if page_idx < self.pages {
            self.words[page_idx / 64].fetch_or(
                1u64 << (page_idx % 64),
                std::sync::atomic::Ordering::Release,
            );
        }
    }

    /// Drains all marked page byte-offsets `(offset, len)` joined into contiguous runs.
    pub fn drain_ranges(&self, reset: bool) -> Vec<(usize, usize)> {
        let mut offsets = Vec::new();
        for (wi, atom) in self.words.iter().enumerate() {
            let mut bits = if reset {
                atom.swap(0, std::sync::atomic::Ordering::AcqRel)
            } else {
                atom.load(std::sync::atomic::Ordering::Acquire)
            };
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let page_idx = wi * 64 + bit;
                if page_idx < self.pages {
                    offsets.push(page_idx * PAGE);
                }
                bits &= bits - 1;
            }
        }
        join_pages(&offsets, PAGE)
    }
}

/// Probes whether Linux `SYS_userfaultfd` (user-mode-only) is permitted by the kernel.
pub fn probe_linux_pagemap_scan() -> bool {
    #[cfg(target_os = "linux")]
    {
        const SYS_USERFAULTFD: i64 = 323;
        const O_CLOEXEC: i64 = 0x80000;
        const O_NONBLOCK: i64 = 0x800;
        const UFFD_USER_MODE_ONLY: i64 = 1;
        unsafe extern "C" {
            fn syscall(num: i64, ...) -> i64;
            fn close(fd: i32) -> i32;
        }
        let fd = unsafe {
            syscall(
                SYS_USERFAULTFD,
                O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY,
            )
        } as i32;
        if fd >= 0 {
            unsafe { close(fd) };
            return true;
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Minimum contiguous all-zero modified span (64 KiB) to coalesce into a
/// `vkCmdFillBuffer(..., 0)` instead of staging a host copy.
pub const MIN_ZERO_FILL_BYTES: usize = 64 * 1024;

/// `STRATA_ZERO_FILL_COALESCE`: coalesce modified >=64 KiB all-zero spans into
/// `vkCmdFillBuffer` (default on; `0`/`off`/`false` disables).
pub fn zero_fill_coalesce_enabled() -> bool {
    !matches!(
        crate::envx::var("STRATA_ZERO_FILL_COALESCE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Word-granular dirty upload operation produced by [`diff_dirty_words_and_zeros`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirtyOp {
    Copy { offset: usize, len: usize },
    ZeroFill { offset: usize, len: usize },
}

/// Diffs `current` against `baseline` at 4-byte word granularity so unchanged
/// words inside a dirty page are skipped (avoiding clobbering adjacent GPU
/// writes). When `coalesce_zeros` is true, contiguous modified all-zero runs
/// of at least [`MIN_ZERO_FILL_BYTES`] emit [`DirtyOp::ZeroFill`].
pub fn diff_dirty_words_and_zeros(
    current: &[u8],
    baseline: &[u8],
    coalesce_zeros: bool,
) -> Vec<DirtyOp> {
    let n = current.len().min(baseline.len());
    let mut ops = Vec::new();
    let words = n / 4;
    let mut i = 0usize;
    while i < words {
        let off = i * 4;
        let cur = u32::from_ne_bytes(current[off..off + 4].try_into().unwrap());
        let old = u32::from_ne_bytes(baseline[off..off + 4].try_into().unwrap());
        if cur == old {
            i += 1;
            continue;
        }
        let run_start = i;
        if coalesce_zeros && cur == 0 {
            let mut z = i;
            while z < words {
                let o = z * 4;
                let c = u32::from_ne_bytes(current[o..o + 4].try_into().unwrap());
                let b = u32::from_ne_bytes(baseline[o..o + 4].try_into().unwrap());
                if c == 0 && b != 0 {
                    z += 1;
                } else {
                    break;
                }
            }
            let z_bytes = (z - run_start) * 4;
            if z_bytes >= MIN_ZERO_FILL_BYTES {
                ops.push(DirtyOp::ZeroFill {
                    offset: run_start * 4,
                    len: z_bytes,
                });
                i = z;
                continue;
            }
        }
        while i < words {
            let o = i * 4;
            let c = u32::from_ne_bytes(current[o..o + 4].try_into().unwrap());
            let b = u32::from_ne_bytes(baseline[o..o + 4].try_into().unwrap());
            if c == b {
                break;
            }
            i += 1;
        }
        let copy_off = run_start * 4;
        let copy_len = (i - run_start) * 4;
        if let Some(DirtyOp::Copy { offset, len }) = ops.last_mut()
            && *offset + *len == copy_off
        {
            *len += copy_len;
        } else {
            ops.push(DirtyOp::Copy {
                offset: copy_off,
                len: copy_len,
            });
        }
    }
    let tail_start = words * 4;
    if tail_start < n && current[tail_start..n] != baseline[tail_start..n] {
        let tail_len = n - tail_start;
        if let Some(DirtyOp::Copy { offset, len }) = ops.last_mut()
            && *offset + *len == tail_start
        {
            *len += tail_len;
        } else {
            ops.push(DirtyOp::Copy {
                offset: tail_start,
                len: tail_len,
            });
        }
    }
    ops
}

/// Default gap threshold (8 MiB) for coalescing nearby `GetWriteWatch` queries
/// into a single kernel call (eliminating 30–70 µs per-buffer syscall overhead).
pub const WATCH_AHEAD_GAP: u64 = 8 * 1024 * 1024;

/// Coalesces `(base, len)` watch query spans whose gap is `<= max_gap` into
/// larger batched spans so callers issue fewer `GetWriteWatch` syscalls.
pub fn coalesce_watch_queries(ranges: &[(u64, u64)], max_gap: u64) -> Vec<(u64, u64)> {
    let mut sorted: Vec<(u64, u64)> = ranges.iter().copied().filter(|&(_, len)| len > 0).collect();
    if sorted.len() <= 1 {
        return sorted;
    }
    sorted.sort_unstable_by_key(|&(start, _)| start);
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(sorted.len());
    for (start, len) in sorted {
        let end = start.saturating_add(len);
        if let Some(last) = out.last_mut() {
            let last_end = last.0.saturating_add(last.1);
            if start <= last_end.saturating_add(max_gap) {
                let merged_end = last_end.max(end);
                last.1 = merged_end.saturating_sub(last.0);
                continue;
            }
        }
        out.push((start, len));
    }
    out
}

/// Pages told apart from what they last held, where the system records no
/// writes for us: a page written with the bytes it had counts as not written,
/// which leaves nothing to send.
#[cfg(any(test, not(windows)))]
struct LastSeen(std::sync::Mutex<Vec<u8>>);

#[cfg(any(test, not(windows)))]
impl LastSeen {
    /// Of `size` bytes, a whole number of pages, all zero.
    fn new(size: usize) -> Self {
        Self(std::sync::Mutex::new(vec![0; size]))
    }

    /// The runs of pages of the memory at `ptr` that hold something else than
    /// last seen; seen now, with `reset`.
    ///
    /// # Safety
    /// `ptr` must be readable for the size this was made with.
    unsafe fn changed(&self, ptr: *const u8, reset: bool) -> Vec<(usize, usize)> {
        let mut seen = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut offsets = Vec::new();
        for (i, seen) in seen.as_chunks_mut::<PAGE>().0.iter_mut().enumerate() {
            // The title may be writing: judged and kept is one and the same
            // copy, so a write after it is found the next time.
            let mut now = [0u8; PAGE];
            // SAFETY: the caller's; `i` pages are before this one.
            unsafe {
                std::ptr::copy_nonoverlapping(ptr.add(i * PAGE), now.as_mut_ptr(), PAGE);
            }
            if now != *seen {
                offsets.push(i * PAGE);
                if reset {
                    *seen = now;
                }
            }
        }
        join_pages(&offsets, PAGE)
    }

    /// What `start..end` (whole pages) holds now is not news.
    ///
    /// # Safety
    /// As [`Self::changed`].
    unsafe fn forget(&self, ptr: *const u8, start: usize, end: usize) {
        let mut seen = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let to = &mut seen[start..end];
        // SAFETY: the caller's; `end` is inside `seen`, as long as the memory.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.add(start), to.as_mut_ptr(), to.len());
        }
    }
}

/// A block of write-watched, committed, read-write host memory.
pub struct WatchedPages {
    ptr: *mut u8,
    size: usize,
    /// Reusable page-address scratch buffer so `dirty_ranges` avoids
    /// per-submission heap allocations.
    #[cfg(windows)]
    scratch: std::sync::Mutex<Vec<usize>>,
    #[cfg(not(windows))]
    seen: LastSeen,
}

// SAFETY: plain process memory; access is synchronised by the owner.
unsafe impl Send for WatchedPages {}

impl WatchedPages {
    /// `size` rounded up to whole pages, zeroed.
    #[cfg(windows)]
    pub fn new(size: usize) -> Option<Self> {
        let size = size.max(1).next_multiple_of(PAGE);
        // SAFETY: a fresh allocation.
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                size,
                MEM_COMMIT_RESERVE_WATCH,
                PAGE_READWRITE,
            )
        };
        (!ptr.is_null()).then(|| Self {
            ptr: ptr as *mut u8,
            size,
            scratch: std::sync::Mutex::new(Vec::new()),
        })
    }

    /// `size` rounded up to whole pages, zeroed.
    #[cfg(not(windows))]
    pub fn new(size: usize) -> Option<Self> {
        let size = size.max(1).checked_next_multiple_of(PAGE)?;
        // SAFETY: the layout's size is not 0.
        let ptr = unsafe { std::alloc::alloc_zeroed(Self::layout(size)?) };
        (!ptr.is_null()).then(|| Self {
            ptr,
            size,
            seen: LastSeen::new(size),
        })
    }

    /// At 64 KiB, as Windows places such memory: what a driver may ask of
    /// memory it imports.
    #[cfg(not(windows))]
    fn layout(size: usize) -> Option<std::alloc::Layout> {
        std::alloc::Layout::from_size_align(size, 0x1_0000).ok()
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Byte ranges `(offset, len)` the CPU wrote since the last reset,
    /// adjacent pages joined. `reset` clears the record as it reads it.
    #[cfg(windows)]
    pub fn dirty_ranges(&self, reset: bool) -> Vec<(usize, usize)> {
        let pages = self.size / PAGE;
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() < pages {
            guard.resize(pages, 0);
        }
        let mut count = pages;
        let mut granularity = 0u32;
        // SAFETY: `guard` holds at least `pages` pointer-sized slots; the range is ours.
        let failed = unsafe {
            GetWriteWatch(
                if reset { WRITE_WATCH_FLAG_RESET } else { 0 },
                self.ptr as *mut c_void,
                self.size,
                guard.as_mut_ptr() as *mut *mut c_void,
                &mut count,
                &mut granularity,
            )
        } != 0;
        if failed {
            // Unknown: treat everything as written.
            return vec![(0, self.size)];
        }
        if count == 0 {
            return Vec::new();
        }
        let page = (granularity as usize).max(PAGE);
        let base = self.ptr as usize;
        let mut offsets: Vec<usize> = guard[..count]
            .iter()
            .map(|&a| a.saturating_sub(base))
            .collect();
        drop(guard);
        offsets.sort_unstable();
        join_pages(&offsets, page)
    }

    /// Byte ranges `(offset, len)` the CPU changed since the last reset,
    /// adjacent pages joined. `reset` clears the record as it reads it.
    #[cfg(not(windows))]
    pub fn dirty_ranges(&self, reset: bool) -> Vec<(usize, usize)> {
        // SAFETY: our own allocation, of the size `seen` was made with.
        unsafe { self.seen.changed(self.ptr, reset) }
    }

    /// Forgets writes in `offset..offset+len` (e.g. bytes Strata itself
    /// copied in from the GPU).
    #[cfg(not(windows))]
    pub fn reset_range(&self, offset: usize, len: usize) {
        let start = offset / PAGE * PAGE;
        let end = (offset + len).next_multiple_of(PAGE).min(self.size);
        if start < end {
            // SAFETY: as above.
            unsafe { self.seen.forget(self.ptr, start, end) };
        }
    }

    /// Forgets writes in `offset..offset+len` (e.g. bytes Strata itself
    /// copied in from the GPU).
    #[cfg(windows)]
    pub fn reset_range(&self, offset: usize, len: usize) {
        let start = offset / PAGE * PAGE;
        let end = (offset + len).next_multiple_of(PAGE).min(self.size);
        if start < end {
            // SAFETY: a sub-range of our allocation.
            unsafe { ResetWriteWatch(self.ptr.add(start) as *mut c_void, end - start) };
        }
    }

    /// Queries dirty ranges capped to `policy.max_dirty_mip_spans` by coalescing
    /// tail spans, preventing unbounded dirty-span bursts during texture refresh.
    pub fn dirty_ranges_hardened(
        &self,
        reset: bool,
        policy: &WriteWatchHardeningPolicy,
    ) -> Vec<(usize, usize)> {
        let mut ranges = self.dirty_ranges(reset);
        let max_spans = policy.max_dirty_mip_spans.max(1);
        if ranges.len() > max_spans {
            let tail_start = ranges[max_spans - 1].0;
            let tail_end = ranges
                .last()
                .map(|&(off, len)| off.saturating_add(len))
                .unwrap_or(tail_start);
            ranges.truncate(max_spans - 1);
            ranges.push((tail_start, tail_end.saturating_sub(tail_start)));
        }
        ranges
    }

    /// Resets write-watch for `offset..offset+len` only if `observed_epoch` is
    /// still current in `guard`, preventing stale `CleanCache` races.
    pub fn reset_range_if_epoch_current(
        &self,
        offset: usize,
        len: usize,
        guard: &CleanCacheEpochGuard,
        observed_epoch: u64,
    ) -> bool {
        if !guard.is_epoch_current(observed_epoch) {
            return false;
        }
        self.reset_range(offset, len);
        true
    }
}

impl Drop for WatchedPages {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: allocated by `new`.
        unsafe {
            VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE);
        }
        #[cfg(not(windows))]
        if let Some(layout) = Self::layout(self.size) {
            // SAFETY: allocated by `new` with this layout.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }
}

/// Sorted page offsets -> `(offset, len)` runs of adjacent pages.
pub fn join_pages(offsets: &[usize], page: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &off in offsets {
        match out.last_mut() {
            Some((start, len)) if *start + *len == off => *len += page,
            _ => out.push((off, page)),
        }
    }
    out
}

/// `PAGE_GUARD`-based dirty-page tracker for arbitrary title memory ranges
/// that were not allocated with `MEM_WRITE_WATCH`.
pub struct PageGuardTracker {
    base: usize,
    size: usize,
    dirty_pages: std::sync::Mutex<Vec<usize>>,
}

impl PageGuardTracker {
    pub fn new(base: usize, size: usize) -> Self {
        Self {
            base,
            size: size.next_multiple_of(PAGE),
            dirty_pages: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Arms `PAGE_GUARD` on every page in this range so the next CPU write
    /// raises `STATUS_GUARD_PAGE_VIOLATION` and notifies [`Self::record_fault`].
    #[cfg(windows)]
    pub fn arm_guards(&self) -> bool {
        if self.base == 0 || self.size == 0 {
            return false;
        }
        let mut old = 0u32;
        unsafe {
            VirtualProtect(
                self.base as *mut c_void,
                self.size,
                PAGE_READWRITE | PAGE_GUARD,
                &mut old,
            ) != 0
        }
    }

    /// Records a `PAGE_GUARD` fault address if it falls inside this tracker's range.
    pub fn record_fault(&self, fault_addr: usize) -> bool {
        if fault_addr < self.base || fault_addr >= self.base.saturating_add(self.size) {
            return false;
        }
        let page_off = (fault_addr - self.base) & !(PAGE - 1);
        self.dirty_pages.lock().unwrap().push(page_off);
        true
    }

    /// Drains all faulted pages since the last check, coalesced into contiguous ranges.
    pub fn drain_dirty_ranges(&self) -> Vec<(usize, usize)> {
        let mut guard = self.dirty_pages.lock().unwrap();
        if guard.is_empty() {
            return Vec::new();
        }
        guard.sort_unstable();
        guard.dedup();
        let ranges = join_pages(&guard, PAGE);
        guard.clear();
        ranges
    }
}

/// Snapshot of a watched console VA region and its currently dirty byte ranges.
#[derive(Debug, Clone)]
pub struct WatchedRegionSnapshot {
    pub console_va: u64,
    pub size: u64,
    pub dirty_ranges: Vec<(u64, u64)>,
}

/// Planned refresh work for a single command list.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ListRefreshPlan {
    pub list_index: usize,
    pub ranges: Vec<(u64, u64)>,
}

/// Shared `RwLock`-guarded watch registry allowing parallel per-command-list
/// refresh planning under a single shared read lock with per-block atomic claims.
#[derive(Debug, Default)]
pub struct SharedWatchRegistry {
    regions: std::sync::RwLock<Vec<WatchedRegionSnapshot>>,
    claimed_blocks: std::sync::RwLock<Vec<std::sync::atomic::AtomicBool>>,
}

impl SharedWatchRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update_regions(&self, regions: Vec<WatchedRegionSnapshot>) {
        let count = regions.len();
        let mut guard = self.regions.write().unwrap_or_else(|e| e.into_inner());
        *guard = regions;
        let mut claims = self
            .claimed_blocks
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *claims = (0..count)
            .map(|_| std::sync::atomic::AtomicBool::new(false))
            .collect();
    }

    /// Atomically claims a watched block index under the shared guard lock so
    /// parallel refresh planners do not double-refresh the same dirty block.
    pub fn try_claim_block(&self, block_idx: usize) -> bool {
        let claims = self
            .claimed_blocks
            .read()
            .unwrap_or_else(|e| e.into_inner());
        claims.get(block_idx).is_some_and(|flag| {
            flag.compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_ok()
        })
    }

    /// Resets all per-block claims for the next submission/refresh epoch.
    pub fn reset_claims(&self) {
        let claims = self
            .claimed_blocks
            .read()
            .unwrap_or_else(|e| e.into_inner());
        for flag in claims.iter() {
            flag.store(false, std::sync::atomic::Ordering::Release);
        }
    }

    /// Plan dirty-range refreshes for multiple command lists in parallel while
    /// holding a single shared `RwLock` read guard.
    pub fn plan_parallel_refreshes(
        &self,
        list_requests: &[Vec<(u64, u64)>],
    ) -> Vec<ListRefreshPlan> {
        let guard = self.regions.read().unwrap_or_else(|e| e.into_inner());
        let regions = guard.as_slice();
        if list_requests.len() <= 1 {
            return list_requests
                .iter()
                .enumerate()
                .map(|(idx, reqs)| plan_one_list(idx, reqs, regions))
                .collect();
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = list_requests
                .iter()
                .enumerate()
                .map(|(idx, reqs)| scope.spawn(move || plan_one_list(idx, reqs, regions)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("refresh planner thread panicked"))
                .collect()
        })
    }
}

fn plan_one_list(
    list_index: usize,
    requests: &[(u64, u64)],
    regions: &[WatchedRegionSnapshot],
) -> ListRefreshPlan {
    let mut ranges = Vec::new();
    for &(req_va, req_len) in requests {
        if req_len == 0 {
            continue;
        }
        let req_end = req_va.saturating_add(req_len);
        for reg in regions {
            let reg_end = reg.console_va.saturating_add(reg.size);
            if reg.console_va >= req_end || reg_end <= req_va {
                continue;
            }
            for &(d_va, d_len) in &reg.dirty_ranges {
                let d_end = d_va.saturating_add(d_len);
                let start = d_va.max(req_va);
                let end = d_end.min(req_end);
                if start < end {
                    ranges.push((start, end - start));
                }
            }
        }
    }
    ranges.sort_unstable();
    ranges.dedup();
    ListRefreshPlan { list_index, ranges }
}

#[cfg(test)]
mod last_seen_tests {
    use super::*;

    #[test]
    fn pages_are_told_apart_from_what_they_last_held() {
        let mut memory = vec![0u8; 8 * PAGE];
        let seen = LastSeen::new(memory.len());
        // SAFETY: `m` is as long as `seen`, in every call.
        let changed = |m: &[u8], reset| unsafe { seen.changed(m.as_ptr(), reset) };
        assert!(changed(&memory, true).is_empty());
        memory[PAGE + 5] = 1;
        memory[2 * PAGE] = 2;
        memory[8 * PAGE - 1] = 3;
        let all = [(PAGE, 2 * PAGE), (7 * PAGE, PAGE)];
        // Only looked at, it stays news.
        assert_eq!(changed(&memory, false), all);
        assert_eq!(changed(&memory, true), all);
        assert!(changed(&memory, true).is_empty());
        // What Strata wrote itself is none; the page beside it still is.
        memory[3 * PAGE] = 4;
        memory[4 * PAGE] = 5;
        // SAFETY: as above.
        unsafe { seen.forget(memory.as_ptr(), 3 * PAGE, 4 * PAGE) };
        assert_eq!(changed(&memory, true), [(4 * PAGE, PAGE)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_rwlock_plans_parallel_per_list_refreshes() {
        let reg = SharedWatchRegistry::new();
        reg.update_regions(vec![
            WatchedRegionSnapshot {
                console_va: 0x1000_0000,
                size: 0x4000,
                dirty_ranges: vec![(0x1000_0000, 0x1000), (0x1000_2000, 0x1000)],
            },
            WatchedRegionSnapshot {
                console_va: 0x2000_0000,
                size: 0x2000,
                dirty_ranges: vec![(0x2000_1000, 0x1000)],
            },
        ]);
        let plans = reg.plan_parallel_refreshes(&[
            vec![(0x1000_0000, 0x1800)],
            vec![(0x1000_2000, 0x2000), (0x2000_0000, 0x2000)],
            vec![(0x3000_0000, 0x1000)],
        ]);
        assert_eq!(plans.len(), 3);
        assert_eq!(plans[0].ranges, vec![(0x1000_0000, 0x1000)]);
        assert_eq!(
            plans[1].ranges,
            vec![(0x1000_2000, 0x1000), (0x2000_1000, 0x1000)]
        );
        assert!(plans[2].ranges.is_empty());
        assert!(reg.try_claim_block(0));
        assert!(!reg.try_claim_block(0));
        reg.reset_claims();
        assert!(reg.try_claim_block(0));
    }

    #[test]
    fn reports_exactly_the_pages_written() {
        let pages = WatchedPages::new(8 * PAGE).unwrap();
        assert!(pages.dirty_ranges(true).is_empty() || pages.dirty_ranges(true).is_empty());
        unsafe {
            *pages.as_ptr() = 1;
            *pages.as_ptr().add(PAGE + 5) = 2;
            *pages.as_ptr().add(5 * PAGE) = 3;
        }
        assert_eq!(pages.dirty_ranges(false), [(0, 2 * PAGE), (5 * PAGE, PAGE)]);
        pages.reset_range(5 * PAGE, 1);
        assert_eq!(pages.dirty_ranges(true), [(0, 2 * PAGE)]);
        assert!(pages.dirty_ranges(false).is_empty());
    }

    #[test]
    fn joins_adjacent_pages_only() {
        assert_eq!(
            join_pages(&[0, 4096, 12288], 4096),
            [(0, 8192), (12288, 4096)]
        );
        assert!(join_pages(&[], 4096).is_empty());
    }
}

/// Per-reservation write-watch, shadow window sizing, dirty-mip span limit,
/// `CleanCache` epoch hardening, and 200 ms watch hot-rest spiral prevention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteWatchHardeningPolicy {
    /// Shadow window size in bytes (256 KiB on `<24 GiB` RAM PCs, 1 MiB otherwise).
    pub shadow_window_bytes: u64,
    /// Maximum dirty-mip spans emitted per texture refresh.
    pub max_dirty_mip_spans: usize,
    /// Minimum cooldown in milliseconds before re-entering hot-rest (200 ms).
    pub hot_rest_cooldown_ms: u64,
    /// Separate sparse shadow refresh requests from dense uploads.
    pub separate_sparse_refresh: bool,
    /// Apply host pressure to idle CPU snapshots.
    pub pressure_on_idle_snapshots: bool,
}

impl WriteWatchHardeningPolicy {
    pub const LOW_RAM_THRESHOLD_GIB: u64 = 24;

    pub fn for_system_ram_gib(ram_gib: u64) -> Self {
        let shadow_window_bytes = if ram_gib < Self::LOW_RAM_THRESHOLD_GIB {
            256 * 1024
        } else {
            1024 * 1024
        };
        Self {
            shadow_window_bytes,
            max_dirty_mip_spans: 16,
            hot_rest_cooldown_ms: 200,
            separate_sparse_refresh: true,
            pressure_on_idle_snapshots: true,
        }
    }

    /// Returns `true` if a hot-rest transition is allowed (prevents 200 ms spiral).
    pub fn allow_hot_rest(&self, elapsed_since_last_rest_ms: u64) -> bool {
        elapsed_since_last_rest_ms >= self.hot_rest_cooldown_ms
    }
}

/// Monotonic `CleanCache` epoch guard preventing stale invalidations from
/// racing with newer writes.
#[derive(Debug, Default)]
pub struct CleanCacheEpochGuard {
    current_epoch: std::sync::atomic::AtomicU64,
}

impl CleanCacheEpochGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn advance_epoch(&self) -> u64 {
        self.current_epoch
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1
    }

    pub fn is_epoch_current(&self, observed_epoch: u64) -> bool {
        self.current_epoch
            .load(std::sync::atomic::Ordering::Acquire)
            == observed_epoch
    }
}

/// Batched submission view-memory write-watch guard (4.7).
///
/// Coalesces all view-memory ranges refreshed by a submission into a single
/// guarded pass and computes the refresh helper count once per submission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedSubmissionWatchGuard {
    pub coalesced_ranges: Vec<(u64, u64)>,
    pub helper_count: usize,
    pub total_guarded_bytes: u64,
}

impl BatchedSubmissionWatchGuard {
    /// Builds a batched guard for all view-memory ranges in a submission,
    /// coalescing overlapping/adjacent spans and computing `helper_count` once.
    pub fn prepare(raw_ranges: &[(u64, u64)], max_helpers: usize) -> Self {
        let mut coalesced: Vec<(u64, u64)> = raw_ranges
            .iter()
            .copied()
            .filter(|&(_, len)| len > 0)
            .collect();
        crate::dirty_log::compact_ranges(&mut coalesced);
        let total_guarded_bytes: u64 = coalesced.iter().map(|&(_, len)| len).sum();
        let helper_count =
            Self::compute_helper_count(coalesced.len(), total_guarded_bytes, max_helpers);
        Self {
            coalesced_ranges: coalesced,
            helper_count,
            total_guarded_bytes,
        }
    }

    /// Computes refresh helper concurrency once per submission based on
    /// coalesced range count and total byte volume.
    pub fn compute_helper_count(range_count: usize, total_bytes: u64, max_helpers: usize) -> usize {
        if range_count <= 1 || max_helpers <= 1 || total_bytes < 256 * 1024 {
            return 1;
        }
        let by_ranges = range_count.div_ceil(4);
        let by_bytes = (total_bytes / (256 * 1024)) as usize;
        by_ranges.min(by_bytes).clamp(1, max_helpers)
    }

    /// Guards all coalesced ranges in `dirty_log` in a single batched pass.
    pub fn arm_in_dirty_log(&self) -> usize {
        crate::dirty_log::watch_batch(&self.coalesced_ranges)
    }
}

/// Per-reservation OS write-watch entry (4.8).
///
/// Tracks an OS virtual-memory reservation so `GetWriteWatch` is queried once
/// per reservation per submission instead of once per individual buffer/texture range.
#[derive(Debug, Clone)]
pub struct ReservationWatchEntry {
    pub reservation_id: u64,
    pub base_va: u64,
    pub size: u64,
    pub last_queried_submission: u64,
    pub cached_dirty_ranges: Vec<(u64, u64)>,
}

/// Per-reservation OS write-watch registry (4.8).
#[derive(Debug, Default)]
pub struct ReservationWatchRegistry {
    reservations: std::collections::HashMap<u64, ReservationWatchEntry>,
    pub os_queries: u64,
    pub cache_hits: u64,
}

impl ReservationWatchRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_reservation(&mut self, reservation_id: u64, base_va: u64, size: u64) {
        self.reservations.insert(
            reservation_id,
            ReservationWatchEntry {
                reservation_id,
                base_va,
                size,
                last_queried_submission: 0,
                cached_dirty_ranges: Vec::new(),
            },
        );
    }

    /// Queries the OS write-watch at most once per `submission_id` for
    /// `reservation_id` using `query_fn`, then slices the cached dirty spans
    /// intersecting `[range_va, range_va + range_len)`.
    pub fn dirty_ranges_for_subrange<F>(
        &mut self,
        reservation_id: u64,
        submission_id: u64,
        range_va: u64,
        range_len: u64,
        query_fn: F,
    ) -> Vec<(u64, u64)>
    where
        F: FnOnce(u64, u64) -> Vec<(u64, u64)>,
    {
        if range_len == 0 {
            return Vec::new();
        }
        let Some(entry) = self.reservations.get_mut(&reservation_id) else {
            return Vec::new();
        };
        if entry.last_queried_submission != submission_id {
            let mut dirty = query_fn(entry.base_va, entry.size);
            crate::dirty_log::compact_ranges(&mut dirty);
            entry.cached_dirty_ranges = dirty;
            entry.last_queried_submission = submission_id;
            self.os_queries += 1;
        } else {
            self.cache_hits += 1;
        }
        let req_end = range_va.saturating_add(range_len);
        let mut out = Vec::new();
        for &(d_va, d_len) in &entry.cached_dirty_ranges {
            let d_end = d_va.saturating_add(d_len);
            let start = d_va.max(range_va);
            let end = d_end.min(req_end);
            if start < end {
                out.push((start, end - start));
            }
        }
        out
    }
}

#[cfg(test)]
mod write_watch_hardening_tests {
    use super::*;

    #[test]
    fn shadow_window_sizing_hot_rest_and_epoch_guard() {
        let low = WriteWatchHardeningPolicy::for_system_ram_gib(16);
        assert_eq!(low.shadow_window_bytes, 256 * 1024);
        let high = WriteWatchHardeningPolicy::for_system_ram_gib(32);
        assert_eq!(high.shadow_window_bytes, 1024 * 1024);

        assert!(!low.allow_hot_rest(150));
        assert!(low.allow_hot_rest(200));

        let guard = CleanCacheEpochGuard::new();
        let e1 = guard.advance_epoch();
        assert!(guard.is_epoch_current(e1));
        let e2 = guard.advance_epoch();
        assert!(!guard.is_epoch_current(e1));
        assert!(guard.is_epoch_current(e2));
    }

    #[test]
    fn batched_submission_watch_guard_and_per_reservation_query() {
        let batch = BatchedSubmissionWatchGuard::prepare(
            &[
                (0x1000_0000, 0x40000),
                (0x1004_0000, 0x40000),
                (0x2000_0000, 0x40000),
                (0x3000_0000, 0x40000),
                (0x4000_0000, 0x40000),
                (0x5000_0000, 0x40000),
            ],
            4,
        );
        assert_eq!(batch.coalesced_ranges.len(), 5);
        assert!(batch.helper_count >= 2 && batch.helper_count <= 4);

        let mut reg = ReservationWatchRegistry::new();
        reg.register_reservation(1, 0x1000_0000, 0x10_0000);
        let r1 = reg.dirty_ranges_for_subrange(1, 42, 0x1000_0000, 0x2000, |_, _| {
            vec![(0x1000_1000, 0x1000), (0x1000_8000, 0x1000)]
        });
        assert_eq!(r1, vec![(0x1000_1000, 0x1000)]);
        // Second subrange in same submission hits cache (no second OS query).
        let r2 = reg.dirty_ranges_for_subrange(1, 42, 0x1000_8000, 0x2000, |_, _| {
            panic!("should not re-query OS write watch in same submission")
        });
        assert_eq!(r2, vec![(0x1000_8000, 0x1000)]);
        assert_eq!(reg.os_queries, 1);
        assert_eq!(reg.cache_hits, 1);
    }

    #[test]
    fn coalesce_watch_queries_merges_within_ahead_gap() {
        let merged = coalesce_watch_queries(
            &[
                (0x1000_0000, 0x10_0000),
                (0x1020_0000, 0x10_0000), // 1 MiB gap <= 8 MiB
                (0x2000_0000, 0x10_0000), // far away
                (0x1040_0000, 0),         // zero-len ignored
            ],
            WATCH_AHEAD_GAP,
        );
        assert_eq!(
            merged,
            vec![(0x1000_0000, 0x30_0000), (0x2000_0000, 0x10_0000)]
        );
    }

    #[test]
    fn diff_dirty_words_skips_unchanged_and_coalesces_large_zeros() {
        let mut base = vec![0x55u8; MIN_ZERO_FILL_BYTES + 16];
        let mut cur = base.clone();
        // Modify 1 word at offset 4, leave offset 0 and 8 untouched.
        cur[4..8].copy_from_slice(&0x1234_5678u32.to_ne_bytes());
        // Zero-fill a 64 KiB region starting at offset 16.
        cur[16..16 + MIN_ZERO_FILL_BYTES].fill(0);

        let ops = diff_dirty_words_and_zeros(&cur, &base, true);
        assert_eq!(
            ops,
            vec![
                DirtyOp::Copy { offset: 4, len: 4 },
                DirtyOp::ZeroFill {
                    offset: 16,
                    len: MIN_ZERO_FILL_BYTES
                },
            ]
        );

        // With coalescing disabled, the zeroed region becomes a Copy.
        let ops_no_zero = diff_dirty_words_and_zeros(&cur, &base, false);
        assert_eq!(
            ops_no_zero,
            vec![
                DirtyOp::Copy { offset: 4, len: 4 },
                DirtyOp::Copy {
                    offset: 16,
                    len: MIN_ZERO_FILL_BYTES
                },
            ]
        );
        let _ = &mut base;
    }
}
