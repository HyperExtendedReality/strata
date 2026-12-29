//! VA-only `XMemVirtualAlloc` reservations (`MEM_RESERVE` without `MEM_COMMIT`).
//!
//! Titles reserve multi-GiB ranges (`MEM_RESERVE | MEM_PHYSICAL`) and later map
//! 64 KiB physical pages into them with `XMemMapPhysicalPages`. Committing and
//! importing the whole range up front fails on real hosts (a 16–24 GiB
//! `VK_EXT_external_memory_host` import), so the range is only reserved here.
//! When pages are mapped or committed, the touched chunks become Tier 1
//! zero-copy UMA memory: committed in place and imported into a 64-bit BDA, so
//! the console address stays the host pointer for both CPU and GPU.
//!
//! Chunks are [`crate::xmem_phys::section_split_bytes_from_env`] bytes
//! (`STRATA_SECTION_MB`, default 64 MiB) to keep the number of Vulkan imports
//! bounded. A materialized chunk stays committed until the reservation is
//! released, because its GPU import needs the pages.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// `XMEM`/`VirtualAlloc` `MEM_PHYSICAL`: the range is for physical-page mapping.
pub const MEM_PHYSICAL: u32 = 0x0040_0000;

#[derive(Debug)]
struct Reservation {
    /// Unique per insert; distinguishes a reservation from a later one at the same base.
    generation: u64,
    len: u64,
    chunk: u64,
    /// Commit chunks lazily on first access instead of upfront.
    demand_commit: bool,
    /// The title only reserved it (`XMemVirtualAlloc` without a commit):
    /// what it commits there it commits itself, so a chunk made ready for a
    /// GPU import shows unmapped slots as the filler page
    /// (`crate::phys_section::fill`) instead of committing them.
    reserve_only: bool,
    /// Chunk bases already committed and imported as Tier 1.
    materialized: BTreeSet<u64>,
    /// Chunk bases claimed by a materializer that has not finished yet.
    in_flight: BTreeSet<u64>,
}

/// Chunks a caller must commit and import, claimed exclusively.
///
/// Finish each chunk with [`ReservationTable::complete_chunk`] (success) or
/// [`ReservationTable::abort_chunk`] (commit/import failed). If `busy` is set,
/// some chunks in the range are being materialized by someone else and the
/// range is not usable until they complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkClaim {
    pub base: u64,
    pub generation: u64,
    pub chunks: Vec<(u64, u64)>,
    pub busy: bool,
}

/// Outcome of [`ReservationTable::try_remove`].
#[derive(Debug, PartialEq, Eq)]
pub enum RemoveOutcome {
    /// No reservation starts at that base.
    Unknown,
    /// Chunks are mid-materialization; releasing the VA now would pull pages
    /// out from under a Vulkan import. Retry after they complete or abort.
    Busy { in_flight: usize },
    /// Removed: its length and the materialized chunk bases whose imports to free.
    Removed { len: u64, materialized: Vec<u64> },
}

/// Telemetry snapshot of the reservation table.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReservationStats {
    pub reservations: usize,
    pub reserved_bytes: u64,
    pub materialized_bytes: u64,
    pub in_flight_chunks: usize,
}

#[derive(Debug, Default)]
pub struct ReservationTable {
    by_base: BTreeMap<u64, Reservation>,
    next_generation: u64,
}

impl ReservationTable {
    pub const fn new() -> Self {
        Self {
            by_base: BTreeMap::new(),
            next_generation: 0,
        }
    }

    /// Tracks `[base, base + len)` with materialization chunks of `chunk` bytes.
    /// Returns `false` (tracking nothing, keeping any existing entry intact) for
    /// an empty or wrapping range or one overlapping a tracked reservation.
    pub fn insert(&mut self, base: u64, len: u64, chunk: u64) -> bool {
        let Some(end) = base.checked_add(len).filter(|_| len > 0) else {
            return false;
        };
        if let Some((&pb, p)) = self.by_base.range(..=base).next_back()
            && pb.saturating_add(p.len) > base
        {
            return false;
        }
        if self.by_base.range(base..end).next().is_some() {
            return false;
        }
        self.next_generation += 1;
        self.by_base.insert(
            base,
            Reservation {
                generation: self.next_generation,
                len,
                chunk: chunk.max(1),
                demand_commit: false,
                reserve_only: false,
                materialized: BTreeSet::new(),
                in_flight: BTreeSet::new(),
            },
        );
        true
    }

    /// Marks the reservation at `base` as demand-committed.
    pub fn mark_reserve_only(&mut self, base: u64) {
        if let Some(r) = self.by_base.get_mut(&base) {
            r.reserve_only = true;
        }
    }

    /// Whether `va` lies in a reserve-only reservation.
    pub fn is_reserve_only(&self, va: u64) -> bool {
        self.by_base
            .range(..=va)
            .next_back()
            .is_some_and(|(&b, r)| va < b + r.len && r.reserve_only)
    }

    pub fn mark_demand_commit(&mut self, base: u64) {
        if let Some(r) = self.by_base.get_mut(&base) {
            r.demand_commit = true;
        }
    }

    /// Whether `va` lies inside a demand-committed reservation.
    pub fn is_demand_commit(&self, va: u64) -> bool {
        self.is_demand_commit_range(va, 1)
    }

    /// Whether `[va, va + len)` lies inside one demand-committed reservation.
    pub fn is_demand_commit_range(&self, va: u64, len: u64) -> bool {
        let Some(base) = self.containing(va, len) else {
            return false;
        };
        self.by_base.get(&base).is_some_and(|r| r.demand_commit)
    }

    /// Returns `(chunk_base, chunk_len)` covering `va` if inside a demand-committed reservation.
    pub fn demand_chunk_at(&self, va: u64) -> Option<(u64, u64)> {
        let base = self.containing(va, 1)?;
        let r = self.by_base.get(&base)?;
        if !r.demand_commit {
            return None;
        }
        let chunk_idx = (va - base) / r.chunk;
        let chunk_base = base + chunk_idx * r.chunk;
        let chunk_len = (base + r.len - chunk_base).min(r.chunk);
        Some((chunk_base, chunk_len))
    }

    /// The chunk of a reservation holding `va` when it is not imported for
    /// the GPU (committed for the CPU only, or not at all) and no
    /// materializer is working on it.
    pub fn unpinned_chunk_at(&self, va: u64) -> Option<(u64, u64)> {
        let base = self.containing(va, 1)?;
        let r = self.by_base.get(&base)?;
        let chunk_base = base + (va - base) / r.chunk * r.chunk;
        if r.materialized.contains(&chunk_base) || r.in_flight.contains(&chunk_base) {
            return None;
        }
        Some((chunk_base, (base + r.len - chunk_base).min(r.chunk)))
    }

    /// The chunk of a reservation holding `va` whenever it is not yet
    /// materialized for the GPU (including chunks currently `in_flight` on
    /// another thread so callers can wait instead of binding null).
    pub fn needs_materialize_at(&self, va: u64) -> Option<(u64, u64)> {
        let base = self.containing(va, 1)?;
        let r = self.by_base.get(&base)?;
        let chunk_base = base + (va - base) / r.chunk * r.chunk;
        if r.materialized.contains(&chunk_base) {
            return None;
        }
        Some((chunk_base, (base + r.len - chunk_base).min(r.chunk)))
    }

    /// The length of the reservation starting at `base`.
    pub fn len_of(&self, base: u64) -> Option<u64> {
        self.by_base.get(&base).map(|r| r.len)
    }

    /// The reservation base containing all of `[va, va + len)`, if any.
    pub fn containing(&self, va: u64, len: u64) -> Option<u64> {
        let end = va.checked_add(len.max(1))?;
        let (&base, r) = self.by_base.range(..=va).next_back()?;
        (end <= base.checked_add(r.len)?).then_some(base)
    }

    fn covering(r: &Reservation, base: u64, va: u64, len: u64) -> impl Iterator<Item = u64> {
        let chunk = r.chunk;
        let first = (va - base) / chunk;
        let last = (va + len.max(1) - 1 - base) / chunk;
        (first..=last).map(move |i| base + i * chunk)
    }

    /// Chunks `(chunk_base, chunk_len)` covering `[va, va + len)` that are neither
    /// materialized nor being materialized, or `None` when the range is not inside
    /// one reservation. The last chunk is clipped to the reservation end. This
    /// does not claim anything; concurrent materializers should use
    /// [`Self::claim_chunks`].
    pub fn pending_chunks(&self, va: u64, len: u64) -> Option<Vec<(u64, u64)>> {
        let base = self.containing(va, len)?;
        let r = &self.by_base[&base];
        let res_end = base + r.len;
        Some(
            Self::covering(r, base, va, len)
                .filter(|c| !r.materialized.contains(c) && !r.in_flight.contains(c))
                .map(|c| (c, (res_end - c).min(r.chunk)))
                .collect(),
        )
    }

    /// Atomically claims the not-yet-materialized chunks covering the range so
    /// two threads never commit/import the same chunk.
    pub fn claim_chunks(&mut self, va: u64, len: u64) -> Option<ChunkClaim> {
        let base = self.containing(va, len)?;
        let r = self.by_base.get_mut(&base)?;
        let res_end = base + r.len;
        let covered: Vec<u64> = Self::covering(r, base, va, len).collect();
        let busy = covered.iter().any(|c| r.in_flight.contains(c));
        let mut chunks = Vec::new();
        for c in covered {
            if !r.materialized.contains(&c) && r.in_flight.insert(c) {
                chunks.push((c, (res_end - c).min(r.chunk)));
            }
        }
        Some(ChunkClaim {
            base,
            generation: r.generation,
            chunks,
            busy,
        })
    }

    fn reservation_mut(&mut self, claim_base: u64, generation: u64) -> Option<&mut Reservation> {
        self.by_base
            .get_mut(&claim_base)
            .filter(|r| r.generation == generation)
    }

    /// Marks a claimed chunk materialized. Returns `false` if the claim is stale
    /// (reservation gone or replaced) or the chunk was not claimed; the caller
    /// must then free the import it just made.
    pub fn complete_chunk(&mut self, base: u64, generation: u64, chunk_base: u64) -> bool {
        match self.reservation_mut(base, generation) {
            Some(r) => {
                let claimed = r.in_flight.remove(&chunk_base);
                if claimed {
                    r.materialized.insert(chunk_base);
                }
                claimed
            }
            None => false,
        }
    }

    /// Gives up a claimed chunk (commit or import failed) so it can be retried.
    pub fn abort_chunk(&mut self, base: u64, generation: u64, chunk_base: u64) {
        if let Some(r) = self.reservation_mut(base, generation) {
            r.in_flight.remove(&chunk_base);
        }
    }

    pub fn mark_materialized(&mut self, chunk_base: u64) {
        if let Some(base) = self.containing(chunk_base, 1)
            && let Some(r) = self.by_base.get_mut(&base)
        {
            r.in_flight.remove(&chunk_base);
            r.materialized.insert(chunk_base);
        }
    }

    /// Marks `chunk_base` as no longer materialized (e.g. after reclaiming an
    /// idle 16 MiB chunk), returning `true` if it was materialized and not
    /// currently in flight.
    pub fn unmaterialize_chunk(&mut self, chunk_base: u64) -> bool {
        if let Some(base) = self.containing(chunk_base, 1)
            && let Some(r) = self.by_base.get_mut(&base)
            && !r.in_flight.contains(&chunk_base)
        {
            return r.materialized.remove(&chunk_base);
        }
        false
    }

    /// Forgets the reservation at exactly `base`, returning its length and the
    /// materialized chunk bases whose Tier 1 imports must be freed. Unconditional:
    /// prefer [`Self::try_remove`] when materialization can run concurrently.
    pub fn remove(&mut self, base: u64) -> Option<(u64, Vec<u64>)> {
        let r = self.by_base.remove(&base)?;
        Some((r.len, r.materialized.into_iter().collect()))
    }

    /// Like [`Self::remove`] but refuses while chunks are mid-materialization.
    pub fn try_remove(&mut self, base: u64) -> RemoveOutcome {
        match self.by_base.get(&base) {
            None => RemoveOutcome::Unknown,
            Some(r) if !r.in_flight.is_empty() => RemoveOutcome::Busy {
                in_flight: r.in_flight.len(),
            },
            Some(_) => {
                let r = self.by_base.remove(&base).expect("checked above");
                RemoveOutcome::Removed {
                    len: r.len,
                    materialized: r.materialized.into_iter().collect(),
                }
            }
        }
    }

    pub fn is_base(&self, base: u64) -> bool {
        self.by_base.contains_key(&base)
    }

    /// The `n` reservations with the most materialized bytes: (base, len,
    /// chunk, materialized bytes, demand-committed).
    /// Every reservation as `(base, len)`.
    pub fn ranges(&self) -> Vec<(u64, u64)> {
        self.by_base
            .iter()
            .map(|(&base, r)| (base, r.len))
            .collect()
    }

    pub fn largest(&self, n: usize) -> Vec<(u64, u64, u64, u64, bool)> {
        let mut v: Vec<_> = self
            .by_base
            .iter()
            .map(|(&base, r)| {
                let m = r
                    .materialized
                    .iter()
                    .map(|&c| (base + r.len - c).min(r.chunk))
                    .sum();
                (base, r.len, r.chunk, m, r.demand_commit)
            })
            .collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.3));
        v.truncate(n);
        v
    }

    pub fn stats(&self) -> ReservationStats {
        let mut st = ReservationStats::default();
        for (&base, r) in &self.by_base {
            st.reservations += 1;
            st.reserved_bytes = st.reserved_bytes.saturating_add(r.len);
            st.in_flight_chunks += r.in_flight.len();
            for &c in &r.materialized {
                st.materialized_bytes = st
                    .materialized_bytes
                    .saturating_add((base + r.len - c).min(r.chunk));
            }
        }
        st
    }
}

pub static RESERVATIONS: Mutex<ReservationTable> = Mutex::new(ReservationTable::new());

pub fn with_table<R>(f: impl FnOnce(&mut ReservationTable) -> R) -> R {
    f(&mut RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Marks the reservation at `base` as demand-committed.
pub fn mark_demand_commit(base: u64) {
    with_table(|t| t.mark_demand_commit(base));
}

/// Whether `va` lies inside a demand-committed reservation.
pub fn is_demand_commit(va: u64) -> bool {
    with_table(|t| t.is_demand_commit(va))
}

/// Whether `[va, va + len)` lies inside one demand-committed reservation.
pub fn is_demand_commit_range(va: u64, len: u64) -> bool {
    with_table(|t| t.is_demand_commit_range(va, len))
}

/// Returns `(chunk_base, chunk_len)` covering `va` if inside a demand-committed reservation.
pub fn demand_chunk_at(va: u64) -> Option<(u64, u64)> {
    with_table(|t| t.demand_chunk_at(va))
}

/// Whether all of `[va, va + len)` lies inside one reservation.
pub fn is_reserved_range(va: u64, len: u64) -> bool {
    with_table(|t| t.containing(va, len).is_some())
}

/// Commits `[va, va + len)` for the CPU only (no GPU import), when it lies
/// inside one reservation; `None` when it does not.
pub fn commit_for_cpu(va: u64, len: u64) -> Option<bool> {
    if !is_reserved_range(va, len) {
        return None;
    }
    let start = va & !(0xFFFF);
    let end = (va + len).next_multiple_of(0x1_0000);
    // The CPU touches it: real memory, never the filler.
    Some(os::commit(start, (end - start) as usize))
}

/// See [`ReservationTable::unpinned_chunk_at`]. Never waits: a lookup on a
/// thread that holds the table (or one waiting for it) answers `None`.
pub fn unpinned_chunk_at(va: u64) -> Option<(u64, u64)> {
    RESERVATIONS.try_lock().ok()?.unpinned_chunk_at(va)
}

/// See [`ReservationTable::needs_materialize_at`]. Never waits on the table
/// lock; returns `Some` for both unpinned and currently `in_flight` chunks.
pub fn needs_materialize_at(va: u64) -> Option<(u64, u64)> {
    RESERVATIONS.try_lock().ok()?.needs_materialize_at(va)
}

/// `PAGE_READWRITE`: what every XMem allocation starts out as.
pub const PAGE_READWRITE: u32 = 0x04;
/// Page granularity of `XMemVirtualProtect`.
pub const PROTECT_PAGE: u64 = 0x1000;

/// Whether `protect` is one `XMemVirtualProtect` accepts: exactly one of the
/// eight base `PAGE_*` values plus only `PAGE_GUARD`/`PAGE_NOCACHE`/
/// `PAGE_WRITECOMBINE`.
pub fn valid_protection(protect: u32) -> bool {
    (protect & 0xFF).is_power_of_two() && protect & !0x7FF == 0
}

/// Logical page protections of XMem memory, as runs `start -> (end, protect)`.
/// Unlisted memory is `PAGE_READWRITE`. The host mapping stays read/write: the
/// GPU sync and write-watch machinery read and write it directly.
#[derive(Debug, Default)]
pub struct ProtectionMap {
    runs: BTreeMap<u64, (u64, u32)>,
}

impl ProtectionMap {
    pub const fn new() -> Self {
        Self {
            runs: BTreeMap::new(),
        }
    }

    /// Protection of the page containing `addr`.
    pub fn get(&self, addr: u64) -> u32 {
        match self.runs.range(..=addr).next_back() {
            Some((_, &(end, p))) if addr < end => p,
            _ => PAGE_READWRITE,
        }
    }

    /// Forgets every run's overlap with `[start, end)` (back to the default).
    pub fn clear(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let hit: Vec<u64> = self
            .runs
            .range(..end)
            .rev()
            .take_while(|(_, v)| v.0 > start)
            .map(|(&s, _)| s)
            .collect();
        for s in hit {
            let (e, p) = self.runs.remove(&s).expect("run listed above");
            if s < start {
                self.runs.insert(s, (start, p));
            }
            if e > end {
                self.runs.insert(end, (e, p));
            }
        }
    }

    /// Records `protect` for `[start, end)`.
    pub fn set(&mut self, start: u64, end: u64, protect: u32) {
        self.clear(start, end);
        if start < end && protect != PAGE_READWRITE {
            self.runs.insert(start, (end, protect));
        }
    }
}

/// Live `XMemVirtualAlloc` allocations (`base -> len`) that are not VA-only
/// reservations; lets decommit/protect tell owned ranges from stray ones.
#[derive(Debug, Default)]
pub struct AllocTable {
    by_base: BTreeMap<u64, u64>,
}

impl AllocTable {
    pub const fn new() -> Self {
        Self {
            by_base: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, base: u64, len: u64) {
        self.by_base.insert(base, len);
    }

    pub fn remove(&mut self, base: u64) -> Option<u64> {
        self.by_base.remove(&base)
    }

    /// Bytes held by all tracked allocations.
    pub fn total(&self) -> u64 {
        self.by_base
            .values()
            .fold(0u64, |a, &l| a.saturating_add(l))
    }

    /// Whether all of `[va, va + len)` lies inside one tracked allocation.
    pub fn contains(&self, va: u64, len: u64) -> bool {
        let Some(end) = va.checked_add(len.max(1)) else {
            return false;
        };
        self.by_base
            .range(..=va)
            .next_back()
            .and_then(|(&b, &l)| b.checked_add(l))
            .is_some_and(|alloc_end| end <= alloc_end)
    }
}

static ALLOCS: Mutex<AllocTable> = Mutex::new(AllocTable::new());
static PROTECTIONS: Mutex<ProtectionMap> = Mutex::new(ProtectionMap::new());

fn allocs() -> std::sync::MutexGuard<'static, AllocTable> {
    ALLOCS.lock().unwrap_or_else(|e| e.into_inner())
}

fn protections() -> std::sync::MutexGuard<'static, ProtectionMap> {
    PROTECTIONS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records a freshly allocated Tier 1 range.
pub fn track_alloc(base: u64, len: u64) {
    crate::tex_watch::allocated(base, len);
    allocs().insert(base, len);
    protections().clear(base, base.saturating_add(len));
}

/// Bytes of live `XMemVirtualAlloc` allocations (what the title holds in
/// Tier 1 memory), for the working-set statistics.
pub fn tracked_bytes() -> u64 {
    allocs().total()
}

/// Whether `[va, va + len)` lies inside one live tracked allocation (not a
/// VA-only reservation): committing there again is a no-op success.
pub fn alloc_contains(va: u64, len: u64) -> bool {
    allocs().contains(va, len)
}

/// Forgets the allocation at `base` and its protections.
pub fn untrack_alloc(base: u64) {
    if let Some(len) = allocs().remove(base) {
        crate::tex_watch::freed(base);
        protections().clear(base, base.saturating_add(len));
    }
}

/// Forgets protections of a released reservation.
pub fn clear_protection(start: u64, len: u64) {
    protections().clear(start, start.saturating_add(len));
}

/// Whether `[va, va + len)` lies inside a tracked allocation or reservation.
pub fn range_tracked(va: u64, len: u64) -> bool {
    allocs().contains(va, len) || with_table(|t| t.containing(va, len).is_some())
}

/// The protection of the page at `addr`.
pub fn protection_at(addr: u64) -> u32 {
    protections().get(addr)
}

/// Records a new protection for `[start, end)`.
pub fn set_protection(start: u64, end: u64, protect: u32) {
    protections().set(start, end, protect);
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut c_void, size: usize, ty: u32, protect: u32) -> *mut c_void;
        fn VirtualFree(addr: *mut c_void, size: usize, ty: u32) -> i32;
    }

    // With physical pages as sections, a reservation is a placeholder whose
    // 64 KiB slots become views or private pages (`crate::phys_section`).
    pub fn reserve(addr: u64, size: usize) -> u64 {
        if crate::phys_section::enabled() {
            return crate::phys_section::reserve(addr, size as u64);
        }
        // SAFETY: reserves address space only; nothing is accessible yet.
        unsafe { VirtualAlloc(addr as *mut c_void, size, MEM_RESERVE, PAGE_NOACCESS) as u64 }
    }

    pub fn commit(addr: u64, size: usize) -> bool {
        if crate::phys_section::enabled() && crate::phys_section::managed(addr) {
            return crate::phys_section::commit(addr, size as u64);
        }
        crate::commit_retry::commit("reservation", || {
            // SAFETY: `addr..addr + size` lies inside a reservation this module owns.
            unsafe {
                !VirtualAlloc(addr as *mut c_void, size, MEM_COMMIT, PAGE_READWRITE).is_null()
            }
        })
    }

    pub fn release(base: u64) {
        if crate::phys_section::enabled() && crate::phys_section::release(base) {
            return;
        }
        // SAFETY: `base` is a reservation base this module created.
        unsafe {
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

#[cfg(target_os = "linux")]
mod os {
    use std::ffi::c_void;
    use std::sync::Mutex;

    const PROT_NONE: i32 = 0;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MAP_NORESERVE: i32 = 0x4000;
    const MAP_FAILED: isize = -1;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    static RESERVATIONS: std::sync::OnceLock<Mutex<std::collections::HashMap<u64, usize>>> =
        std::sync::OnceLock::new();

    fn map() -> &'static Mutex<std::collections::HashMap<u64, usize>> {
        RESERVATIONS.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
    }

    pub fn reserve(addr: u64, size: usize) -> u64 {
        let p = unsafe {
            mmap(
                addr as *mut c_void,
                size,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p as isize == MAP_FAILED {
            return 0;
        }
        let base = p as u64;
        map()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(base, size);
        base
    }

    pub fn commit(addr: u64, size: usize) -> bool {
        let ok = unsafe { mprotect(addr as *mut c_void, size, PROT_READ | PROT_WRITE) == 0 };
        if ok {
            unsafe {
                let _ = strata_gpu::far_pages::promote_hugepages(addr as *mut u8, size);
            }
        }
        ok
    }

    pub fn release(base: u64) {
        if crate::phys_section::enabled() && crate::phys_section::release(base) {
            return;
        }
        if let Some(size) = map()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&base)
        {
            unsafe { munmap(base as *mut c_void, size) };
        }
    }
}

#[cfg(all(not(windows), not(target_os = "linux")))]
mod os {
    pub fn reserve(_addr: u64, _size: usize) -> u64 {
        0
    }
    pub fn commit(_addr: u64, _size: usize) -> bool {
        false
    }
    pub fn release(_base: u64) {}
}

/// Reserves `size` bytes of address space (at `addr` when non-zero) and tracks
/// it. Returns the base, or `None` if the OS refuses.
pub fn reserve(addr: u64, size: usize) -> Option<u64> {
    track_reserved(os::reserve(addr, size), size)
}

/// As [`reserve`] at an address of the host's choosing whose whole range ends
/// at or below `highest` (32-bit graphics memory: `u32::MAX`).
pub fn reserve_below(highest: u64, size: usize) -> Option<u64> {
    reserve_below_aligned(highest, size, 0)
}

/// Like [`reserve_below`], honoring a base `alignment` (e.g. 2 MiB for
/// `XMEM_2MB_ALIGN` / 2 MiB pages).
pub fn reserve_below_aligned(highest: u64, size: usize, alignment: usize) -> Option<u64> {
    reserve_in_range_aligned(0, highest, size, alignment)
}

/// Like [`reserve_below_aligned`], with an explicit `lowest` VA bound.
pub fn reserve_in_range_aligned(
    lowest: u64,
    highest: u64,
    size: usize,
    alignment: usize,
) -> Option<u64> {
    let chunk = crate::xmem_phys::section_split_bytes_from_env() as u64;
    reserve_in_range_aligned_chunk(lowest, highest, size, alignment, chunk)
}

/// Like [`reserve_in_range_aligned`], with an explicit materialization `chunk` size.
pub fn reserve_in_range_aligned_chunk(
    lowest: u64,
    highest: u64,
    size: usize,
    alignment: usize,
    chunk: u64,
) -> Option<u64> {
    let base = if crate::phys_section::enabled() {
        let base =
            strata_gpu::uma::os_reserve_placeholder_in_range(lowest, highest, size, alignment)
                as u64;
        crate::phys_section::adopt(base, size as u64);
        base
    } else {
        strata_gpu::uma::os_alloc_host_pages_in_range(lowest, highest, size, alignment, false)
            as u64
    };
    track_reserved_with_chunk(base, size, chunk)
}

fn track_reserved(base: u64, size: usize) -> Option<u64> {
    let chunk = crate::xmem_phys::section_split_bytes_from_env() as u64;
    track_reserved_with_chunk(base, size, chunk)
}

fn track_reserved_with_chunk(base: u64, size: usize, chunk: u64) -> Option<u64> {
    if base == 0 {
        return None;
    }
    if !with_table(|t| t.insert(base, size as u64, chunk)) {
        // Untrackable (overlaps a stale entry): give the address space back
        // instead of leaking an unfreeable reservation.
        os::release(base);
        return None;
    }
    Some(base)
}

/// Commits one chunk in place. The caller imports it afterwards.
pub fn commit_chunk(chunk_base: u64, chunk_len: u64) -> bool {
    let reserve_only = with_table(|t| t.is_reserve_only(chunk_base));
    // The streaming arena's chunks hold real pages from the start: a filler
    // page swapped for one later needs the import renewed (`pager::Strata::ready`).
    if reserve_only
        && !crate::pager::in_arena(chunk_base as usize, 1)
        && filler_wanted()
        && crate::phys_section::enabled()
        && crate::phys_section::managed(chunk_base)
    {
        return crate::phys_section::fill(chunk_base, chunk_len);
    }
    os::commit(chunk_base, chunk_len as usize)
}

/// Commits exactly `[va, va + len)` (64 KiB slots): the title's own commit
/// inside a reserve-only reservation, before its chunks are made ready.
pub fn commit_exact(va: u64, len: u64) -> bool {
    let start = va & !0xFFFF;
    let end = (va + len).next_multiple_of(0x1_0000);
    os::commit(start, (end - start) as usize)
}

/// Marks the reservation at `base` as reserve-only.
pub fn mark_reserve_only(base: u64) {
    with_table(|t| t.mark_reserve_only(base));
}

/// Whether reserve-only reservations take the filler page
/// (`STRATA_SECTION_FILLER=0`: private pages, as before).
pub fn filler_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_SECTION_FILLER").map_or(true, |v| v != "0"))
}

/// Releases the address space of a reservation already removed from the table.
pub fn release_os(base: u64) {
    os::release(base);
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn pending_chunks_cover_range_and_skip_materialized() {
        let mut t = ReservationTable::new();
        let base = 0x10_0000_0000;
        t.insert(base, 200 * MIB, 64 * MIB);
        // Range spanning chunk 0 and 1.
        let c = t.pending_chunks(base + 60 * MIB, 8 * MIB).unwrap();
        assert_eq!(c, vec![(base, 64 * MIB), (base + 64 * MIB, 64 * MIB)]);
        t.mark_materialized(base);
        let c = t.pending_chunks(base + 60 * MIB, 8 * MIB).unwrap();
        assert_eq!(c, vec![(base + 64 * MIB, 64 * MIB)]);
        // The last chunk is clipped to the reservation end.
        let c = t.pending_chunks(base + 199 * MIB, MIB).unwrap();
        assert_eq!(c, vec![(base + 192 * MIB, 8 * MIB)]);
    }

    #[test]
    fn ranges_outside_or_straddling_are_not_owned() {
        let mut t = ReservationTable::new();
        let base = 0x20_0000_0000;
        t.insert(base, 128 * MIB, 64 * MIB);
        assert!(t.pending_chunks(base - 0x1_0000, 0x1_0000).is_none());
        assert!(t.pending_chunks(base + 127 * MIB, 2 * MIB).is_none());
        assert!(t.pending_chunks(u64::MAX - 10, 100).is_none());
        assert_eq!(t.containing(base + MIB, 0x1_0000), Some(base));
    }

    #[test]
    fn remove_returns_materialized_chunks() {
        let mut t = ReservationTable::new();
        let base = 0x30_0000_0000;
        t.insert(base, 256 * MIB, 64 * MIB);
        t.mark_materialized(base + 128 * MIB);
        assert!(t.is_base(base));
        assert_eq!(t.remove(base), Some((256 * MIB, vec![base + 128 * MIB])));
        assert!(!t.is_base(base));
        assert!(t.remove(base).is_none());
    }

    #[test]
    fn protection_validation_accepts_one_base_and_known_modifiers() {
        for ok in [
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x104, 0x204, 0x404,
        ] {
            assert!(valid_protection(ok), "{ok:#x}");
        }
        for bad in [0, 0x06, 0x0C, 0x800, 0x1_0004, 0x100] {
            assert!(!valid_protection(bad), "{bad:#x}");
        }
    }

    #[test]
    fn protection_map_splits_and_restores_runs() {
        let mut m = ProtectionMap::new();
        assert_eq!(m.get(0x5000), PAGE_READWRITE);
        m.set(0x1000, 0x5000, 0x02);
        assert_eq!(m.get(0x0FFF), PAGE_READWRITE);
        assert_eq!(m.get(0x1000), 0x02);
        assert_eq!(m.get(0x4FFF), 0x02);
        assert_eq!(m.get(0x5000), PAGE_READWRITE);
        // A hole in the middle splits the run in two.
        m.set(0x2000, 0x3000, 0x20);
        assert_eq!(
            (m.get(0x1000), m.get(0x2000), m.get(0x3000)),
            (0x02, 0x20, 0x02)
        );
        // Setting READWRITE is the default: it erases the overlap.
        m.set(0x1000, 0x2000, PAGE_READWRITE);
        assert_eq!((m.get(0x1800), m.get(0x2800)), (PAGE_READWRITE, 0x20));
        m.clear(0, u64::MAX);
        assert_eq!(m.get(0x2800), PAGE_READWRITE);
    }

    #[test]
    fn alloc_table_owns_only_whole_ranges_inside_one_allocation() {
        let mut t = AllocTable::new();
        t.insert(0x10_0000, 0x4000);
        assert!(t.contains(0x10_0000, 0x4000));
        assert!(t.contains(0x10_3FFF, 1));
        assert!(!t.contains(0x10_3000, 0x2000));
        assert!(!t.contains(0xF_F000, 0x2000));
        assert!(!t.contains(u64::MAX - 1, 16));
        assert_eq!(t.remove(0x10_0000), Some(0x4000));
        assert!(!t.contains(0x10_0000, 1));
    }

    #[test]
    fn claims_are_exclusive_and_completions_are_generation_checked() {
        let mut t = ReservationTable::new();
        let base = 0x40_0000_0000;
        assert!(t.insert(base, 128 * MIB, 64 * MIB));
        let a = t.claim_chunks(base + MIB, MIB).unwrap();
        assert_eq!(a.chunks, vec![(base, 64 * MIB)]);
        assert!(!a.busy);
        // A racing materializer gets nothing to do but is told to wait.
        let b = t.claim_chunks(base + 2 * MIB, MIB).unwrap();
        assert!(b.chunks.is_empty() && b.busy);
        assert!(t.pending_chunks(base, MIB).unwrap().is_empty());
        // Removal is refused while a chunk is in flight.
        assert_eq!(t.try_remove(base), RemoveOutcome::Busy { in_flight: 1 });
        // Failure releases the claim so it can be retried.
        t.abort_chunk(base, a.generation, base);
        let c = t.claim_chunks(base, MIB).unwrap();
        assert_eq!(c.chunks.len(), 1);
        assert!(t.complete_chunk(base, c.generation, base));
        assert!(
            !t.complete_chunk(base, c.generation, base),
            "double complete"
        );
        let s = t.stats();
        assert_eq!(
            (s.reservations, s.materialized_bytes, s.in_flight_chunks),
            (1, 64 * MIB, 0)
        );
        // Free, then a new reservation at the same base: stale completions fail.
        let d = t.claim_chunks(base + 64 * MIB, MIB).unwrap();
        t.abort_chunk(base, d.generation, base + 64 * MIB);
        assert_eq!(
            t.try_remove(base),
            RemoveOutcome::Removed {
                len: 128 * MIB,
                materialized: vec![base]
            }
        );
        assert_eq!(t.try_remove(base), RemoveOutcome::Unknown);
        assert!(t.insert(base, 128 * MIB, 64 * MIB));
        assert!(!t.complete_chunk(base, c.generation, base + 64 * MIB));
        let fresh = t.claim_chunks(base, 1).unwrap();
        assert_ne!(fresh.generation, c.generation);
        assert_eq!(t.stats().materialized_bytes, 0);
    }

    #[test]
    fn insert_rejects_overlap_empty_and_wrapping_ranges() {
        let mut t = ReservationTable::new();
        let base = 0x50_0000_0000;
        assert!(t.insert(base, 64 * MIB, 16 * MIB));
        t.mark_materialized(base);
        assert!(!t.insert(base, 64 * MIB, 16 * MIB), "same base");
        assert!(!t.insert(base + MIB, MIB, MIB), "inside");
        assert!(!t.insert(base - MIB, 2 * MIB, MIB), "straddles start");
        assert!(!t.insert(base - MIB, 128 * MIB, MIB), "swallows");
        assert!(!t.insert(0x60_0000_0000, 0, MIB), "empty");
        assert!(!t.insert(u64::MAX - 5, 100, MIB), "wraps");
        assert!(t.insert(base + 64 * MIB, MIB, MIB), "adjacent is fine");
        // The original entry kept its materialized state.
        assert_eq!(t.stats().materialized_bytes, 16 * MIB);
        assert!(t.claim_chunks(u64::MAX - 1, 8).is_none());
    }

    #[test]
    fn partial_claims_clip_last_chunk_and_skip_materialized() {
        let mut t = ReservationTable::new();
        let base = 0x70_0000_0000;
        assert!(t.insert(base, 100 * MIB, 64 * MIB));
        t.mark_materialized(base);
        let c = t.claim_chunks(base + 10 * MIB, 90 * MIB).unwrap();
        assert_eq!(c.chunks, vec![(base + 64 * MIB, 36 * MIB)]);
        assert!(t.complete_chunk(c.base, c.generation, base + 64 * MIB));
        assert_eq!(t.stats().materialized_bytes, 100 * MIB);
    }

    #[test]
    fn demand_commit_tracks_ranges_and_chunk_bounds() {
        let mut t = ReservationTable::new();
        let base = 0x80_0000_0000;
        assert!(t.insert(base, 40 * MIB, 16 * MIB));
        assert!(!t.is_demand_commit(base));
        assert!(!t.is_demand_commit_range(base, 32 * MIB));
        assert!(t.demand_chunk_at(base).is_none());

        t.mark_demand_commit(base);
        assert!(t.is_demand_commit(base + MIB));
        assert!(t.is_demand_commit_range(base + MIB, 32 * MIB));
        assert!(!t.is_demand_commit_range(base + 30 * MIB, 16 * MIB));
        assert_eq!(t.demand_chunk_at(base + MIB), Some((base, 16 * MIB)));
        assert_eq!(
            t.demand_chunk_at(base + 35 * MIB),
            Some((base + 32 * MIB, 8 * MIB))
        );
    }

    #[cfg(windows)]
    #[test]
    fn os_reservation_commits_chunks_lazily() {
        let size = 16usize << 30; // 16 GiB of address space, no commit charge.
        let base = reserve(0, size).expect("16 GiB VA reservation");
        let chunks = with_table(|t| t.pending_chunks(base + 0x10_0000, 0x1_0000)).unwrap();
        assert_eq!(chunks.len(), 1);
        let (cb, cl) = chunks[0];
        assert!(commit_chunk(cb, cl));
        // SAFETY: the chunk was just committed read/write.
        unsafe {
            *((base + 0x10_0000) as *mut u32) = 0xDEAD_BEEF;
            assert_eq!(*((base + 0x10_0000) as *const u32), 0xDEAD_BEEF);
        }
        let (len, _) = with_table(|t| t.remove(base)).unwrap();
        assert_eq!(len, size as u64);
        release_os(base);
    }
}
