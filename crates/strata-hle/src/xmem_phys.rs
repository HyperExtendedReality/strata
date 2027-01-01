//! Console `xmem.dll` 64 KiB Physical Page Pool & Scatter Mapper.
//!
//! Emulates `XMemAllocatePhysicalPages`, `XMemFreePhysicalPages`,
//! `XMemMapPhysicalPages`, and `XMemMapPhysicalPagesScatter` by tracking 64 KiB
//! physical page frames and registering every aliased virtual view inside
//! `strata_gpu::memory::AddressSpace`.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use strata_gpu::memory::AddressSpace;

pub const XMEM_PAGE_BYTES: usize = 64 * 1024;
/// `XMEM_LARGE_PAGES` flag (`0x20000000`): 2 MiB alignment, committed in ordinary memory.
pub const XMEM_LARGE_PAGES: u32 = 0x2000_0000;
pub const XMEM_LARGE_PAGE_BYTES: usize = 2 * 1024 * 1024;
/// Default below-4 GiB 32-bit address space reservation for console pointers (512 MiB).
pub const BELOW_4GIB_RESERVE_BYTES: usize = 512 * 1024 * 1024;
pub const FOUR_GIB_CEILING: u64 = 0x1_0000_0000;
/// Xbox Series X|S 21-bit PFN ceiling (64 KiB pages -> 128 GiB address space).
pub const MAX_PFN_21BIT: u64 = (1u64 << 21) - 1;

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of 16: the
/// title keeps them as 21-bit `number >> 4` and rebuilds them with `<< 4`.
/// Consecutive numbers made sixteen pages one (pages 0x37f0..0x37ff all came
/// back as 0x37f0), which copied views hid and views of one memory do not.
pub const PFN_STRIDE: u64 = 16;

/// The highest page number the title can keep.
pub const MAX_PFN: u64 = MAX_PFN_21BIT * PFN_STRIDE;

const MEM_COMMIT: u32 = 0x0000_1000;
const MEM_RESERVE: u32 = 0x0000_2000;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
pub const MEM_RELEASE: u32 = 0x0000_8000;
pub const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
const MEM_TOP_DOWN: u32 = 0x0010_0000;
const ALLOCATION_TYPE_MASK: u32 = MEM_COMMIT | MEM_RESERVE | MEM_TOP_DOWN;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_GUARD: u32 = 0x100;
const PAGE_PROTECTIONS: [u32; 8] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80];

/// Title-exported `__XMemAllocationHooks__` callbacks (used by Fortnite and newer retail titles
/// to back descriptor heaps and display targets).
pub type XMemHookAllocFn = unsafe extern "C" fn(size: usize, attributes: u64) -> *mut c_void;
pub type XMemHookFreeFn = unsafe extern "C" fn(ptr: *mut c_void, attributes: u64);

#[derive(Debug, Clone, Copy)]
pub struct XMemAllocationHooks {
    pub alloc: Option<XMemHookAllocFn>,
    pub free: Option<XMemHookFreeFn>,
}

static XMEM_HOOK_ALLOC: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static XMEM_HOOK_FREE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static XMEM_HOOKS_REGISTERED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Registers the title's `__XMemAllocationHooks__` export callbacks (lock-free).
pub fn register_xmem_allocation_hooks(hooks: XMemAllocationHooks) {
    use std::sync::atomic::Ordering;
    let alloc = hooks.alloc.map_or(0, |f| f as usize);
    let free = hooks.free.map_or(0, |f| f as usize);
    XMEM_HOOK_ALLOC.store(alloc, Ordering::Release);
    XMEM_HOOK_FREE.store(free, Ordering::Release);
    XMEM_HOOKS_REGISTERED.store(true, Ordering::Release);
}

/// Clears any registered `__XMemAllocationHooks__` (lock-free).
pub fn clear_xmem_allocation_hooks() {
    use std::sync::atomic::Ordering;
    XMEM_HOOKS_REGISTERED.store(false, Ordering::Release);
    XMEM_HOOK_ALLOC.store(0, Ordering::Release);
    XMEM_HOOK_FREE.store(0, Ordering::Release);
}

/// Returns the currently registered `__XMemAllocationHooks__`, if any (lock-free).
pub fn current_xmem_allocation_hooks() -> Option<XMemAllocationHooks> {
    use std::sync::atomic::Ordering;
    if !XMEM_HOOKS_REGISTERED.load(Ordering::Acquire) {
        return None;
    }
    let alloc_addr = XMEM_HOOK_ALLOC.load(Ordering::Acquire);
    let free_addr = XMEM_HOOK_FREE.load(Ordering::Acquire);
    // SAFETY: addresses stored by `register_xmem_allocation_hooks` came from valid fn pointers.
    let alloc = (alloc_addr != 0)
        .then(|| unsafe { std::mem::transmute::<usize, XMemHookAllocFn>(alloc_addr) });
    let free = (free_addr != 0)
        .then(|| unsafe { std::mem::transmute::<usize, XMemHookFreeFn>(free_addr) });
    Some(XMemAllocationHooks { alloc, free })
}

/// Invokes the title's `__XMemAllocationHooks__` allocator if registered (lock-free fast path).
pub unsafe fn xmem_hook_alloc(size: usize, attributes: u64) -> Option<*mut c_void> {
    use std::sync::atomic::Ordering;
    if !XMEM_HOOKS_REGISTERED.load(Ordering::Acquire) {
        return None;
    }
    let addr = XMEM_HOOK_ALLOC.load(Ordering::Acquire);
    if addr == 0 {
        return None;
    }
    let func: XMemHookAllocFn = unsafe { std::mem::transmute(addr) };
    Some(unsafe { func(size, attributes) })
}

/// Invokes the title's `__XMemAllocationHooks__` free callback if registered (lock-free fast path).
pub unsafe fn xmem_hook_free(ptr: *mut c_void, attributes: u64) -> bool {
    use std::sync::atomic::Ordering;
    if !XMEM_HOOKS_REGISTERED.load(Ordering::Acquire) {
        return false;
    }
    let addr = XMEM_HOOK_FREE.load(Ordering::Acquire);
    if addr == 0 {
        return false;
    }
    let func: XMemHookFreeFn = unsafe { std::mem::transmute(addr) };
    unsafe { func(ptr, attributes) };
    true
}

#[derive(Debug, Clone)]
struct PlaceholderRegion {
    end: usize,
    placeholder: bool,
    /// The base of the reservation the region was cut from; shared by its pieces.
    backing_id: Arc<u64>,
}

/// Tracks `VirtualAlloc` / `VirtualAlloc2` placeholder reservations (`MEM_RESERVE_PLACEHOLDER`),
/// splitting (`MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`), coalescing (`MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS`),
/// and replacement (`MEM_REPLACE_PLACEHOLDER`) at 64 KiB granularity.
#[derive(Debug, Default)]
pub struct PlaceholderTable {
    regions: BTreeMap<usize, PlaceholderRegion>,
    /// Bases of reservations whose last piece was released, for the caller to
    /// give their address space back (`take_released`).
    released: Vec<usize>,
}

impl PlaceholderTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserves a new placeholder region `[base, base + aligned_size)`.
    pub fn reserve_placeholder(
        &mut self,
        base: usize,
        size: usize,
        flags: u32,
        protect: u32,
    ) -> Result<usize, &'static str> {
        if flags & MEM_RESERVE_PLACEHOLDER == 0
            || flags & (MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER) != MEM_RESERVE
            || protect != PAGE_NOACCESS
            || size == 0
        {
            return Err("invalid placeholder reservation flags or protection");
        }
        let aligned = round_up_aligned(size, XMEM_PAGE_BYTES).ok_or("size overflow")?;
        if base % XMEM_PAGE_BYTES != 0 {
            return Err("placeholder base must be 64 KiB aligned");
        }
        let end = base.checked_add(aligned).ok_or("address overflow")?;
        if self
            .regions
            .range(..end)
            .next_back()
            .is_some_and(|(_, r)| r.end > base)
        {
            return Err("placeholder overlaps existing region");
        }
        self.regions.insert(
            base,
            PlaceholderRegion {
                end,
                placeholder: true,
                backing_id: Arc::new(base as u64),
            },
        );
        Ok(base)
    }

    /// Replaces an exact placeholder region with a committed/reserved allocation.
    pub fn replace_placeholder(
        &mut self,
        base: usize,
        size: usize,
        flags: u32,
    ) -> Result<usize, &'static str> {
        // `MEM_COMMIT | MEM_REPLACE_PLACEHOLDER` replaces too, as Windows takes it.
        if flags & MEM_REPLACE_PLACEHOLDER == 0
            || flags & (MEM_RESERVE | MEM_COMMIT) == 0
            || size == 0
        {
            return Err("invalid replace_placeholder flags");
        }
        let aligned = round_up_aligned(size, XMEM_PAGE_BYTES).ok_or("size overflow")?;
        let expected_end = base.checked_add(aligned).ok_or("address overflow")?;
        let region = self
            .regions
            .get_mut(&base)
            .filter(|r| r.placeholder && r.end == expected_end)
            .ok_or("no matching placeholder at base/size")?;
        region.placeholder = false;
        Ok(base)
    }

    /// Handles `VirtualFree(addr, size, flags)` for placeholder splitting, coalescing, or release.
    /// Returns `Ok(true)` if handled by the placeholder table, `Ok(false)` if not a tracked region.
    pub fn free_placeholder(
        &mut self,
        base: usize,
        size: usize,
        flags: u32,
    ) -> Result<bool, &'static str> {
        let Some((&start, region)) = self
            .regions
            .range(..=base)
            .next_back()
            .filter(|(_, r)| base < r.end)
        else {
            return Ok(false);
        };
        let region = region.clone();

        // Split an existing placeholder with MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER.
        if flags == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) && region.placeholder {
            if size == 0 || base % XMEM_PAGE_BYTES != 0 || size % XMEM_PAGE_BYTES != 0 {
                return Err("split must be non-zero and 64 KiB aligned");
            }
            let end = base.checked_add(size).ok_or("address overflow")?;
            if end > region.end {
                return Err("split exceeds placeholder bounds");
            }
            self.regions.remove(&start);
            if start < base {
                self.regions.insert(
                    start,
                    PlaceholderRegion {
                        end: base,
                        placeholder: true,
                        backing_id: Arc::clone(&region.backing_id),
                    },
                );
            }
            self.regions.insert(
                base,
                PlaceholderRegion {
                    end,
                    placeholder: true,
                    backing_id: Arc::clone(&region.backing_id),
                },
            );
            if end < region.end {
                self.regions.insert(
                    end,
                    PlaceholderRegion {
                        end: region.end,
                        placeholder: true,
                        backing_id: region.backing_id,
                    },
                );
            }
            return Ok(true);
        }

        // A replaced piece given back whole, keeping the placeholder: it is one again.
        if flags == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) && !region.placeholder {
            if base != start || (size != 0 && base.checked_add(size) != Some(region.end)) {
                return Err("a replaced piece is given back whole");
            }
            if let Some(r) = self.regions.get_mut(&start) {
                r.placeholder = true;
            }
            return Ok(true);
        }

        // Coalesce contiguous placeholders belonging to the same backing reservation.
        if flags == (MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) {
            if size == 0 || base != start || size % XMEM_PAGE_BYTES != 0 {
                return Err("coalesce must start at a region boundary with 64 KiB size");
            }
            let target_end = base.checked_add(size).ok_or("address overflow")?;
            let mut cursor = base;
            let mut to_remove = Vec::new();
            while cursor < target_end {
                let Some(r) = self.regions.get(&cursor) else {
                    return Err("gap in coalesce range");
                };
                if !r.placeholder || !Arc::ptr_eq(&r.backing_id, &region.backing_id) {
                    return Err("coalesce range contains non-placeholder or foreign backing");
                }
                to_remove.push(cursor);
                cursor = r.end;
            }
            if cursor != target_end {
                return Err("coalesce end does not match region boundary");
            }
            for k in to_remove {
                self.regions.remove(&k);
            }
            self.regions.insert(
                base,
                PlaceholderRegion {
                    end: target_end,
                    placeholder: true,
                    backing_id: region.backing_id,
                },
            );
            return Ok(true);
        }

        // Full release of a region.
        if flags == MEM_RELEASE && base == start && (size == 0 || base + size == region.end) {
            self.regions.remove(&start);
            // The region map held the other reference: none of its pieces is left.
            if Arc::strong_count(&region.backing_id) == 1 {
                self.released.push(*region.backing_id as usize);
            }
            return Ok(true);
        }

        Err("unsupported placeholder free operation")
    }

    /// Bases of reservations all of whose pieces were released since the last call.
    pub fn take_released(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.released)
    }

    pub fn region_count(&self) -> usize {
        self.regions.len()
    }
}

/// Per-call lock serializing physical page mapping/unmapping without holding the global HLE lock.
static PAGE_MAP_LOCK: Mutex<()> = Mutex::new(());

/// Decoded Xbox ERA `XMemVirtualAlloc` attributes bitfield.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EraFields {
    pub object_type: u16,
    pub allocator_id: u8,
    pub flags: u8,
    /// Upper 32 bits are reserved on ERA and must be zero.
    pub reserved: u32,
}

impl EraFields {
    pub const fn decode(attributes: u64) -> Self {
        Self {
            object_type: (attributes & 0xFFFF) as u16,
            allocator_id: ((attributes >> 16) & 0xFF) as u8,
            flags: ((attributes >> 24) & 0xFF) as u8,
            reserved: (attributes >> 32) as u32,
        }
    }
}

/// Validates `XMemVirtualAlloc` flags, ERA reserved bits, and protection, returning
/// `(host_allocation_type, host_protect, alignment_bytes)`.
/// `XMEM_LARGE_PAGES` (`0x20000000`) is stripped from `host_allocation_type` and mapped
/// to a 2 MiB alignment fallback in ordinary memory.
pub fn validate_xmem_virtual_alloc(
    kind: u32,
    attributes: u64,
    protect: u32,
) -> Result<(u32, u32, usize), &'static str> {
    if EraFields::decode(attributes).reserved != 0 {
        return Err("non-zero ERA reserved attribute bits");
    }
    let host_kind = kind & ALLOCATION_TYPE_MASK;
    if host_kind & (MEM_COMMIT | MEM_RESERVE) == 0 {
        return Err("allocation type must include MEM_COMMIT or MEM_RESERVE");
    }
    let base_protect = protect & 0xFF;
    if !PAGE_PROTECTIONS.contains(&base_protect) {
        return Err("invalid PAGE_* protection");
    }
    let host_protect = base_protect | (protect & PAGE_GUARD);
    let alignment = if kind & XMEM_LARGE_PAGES != 0 {
        XMEM_LARGE_PAGE_BYTES
    } else {
        XMEM_PAGE_BYTES
    };
    Ok((host_kind, host_protect, alignment))
}

/// Rounds `value` up to a multiple of power-of-two `unit`.
pub const fn round_up_aligned(value: usize, unit: usize) -> Option<usize> {
    match value.checked_add(unit - 1) {
        Some(v) => Some(v & !(unit - 1)),
        None => None,
    }
}

/// A 512 MiB (or custom size) virtual address reservation strictly below 4 GiB so
/// 32-bit console pointer offsets remain valid on 64-bit hosts.
#[derive(Debug)]
pub struct Below4GiBReservation {
    base: usize,
    size: usize,
}

/// Returns the descending fallback reservation sizes (`preferred`, 384 MiB, 256 MiB)
/// used when ASLR fragmentation prevents a single large contiguous low-4 GiB hole.
pub fn below_4gib_fallback_sizes(preferred: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(3);
    for candidate in [preferred, 384 * 1024 * 1024, 256 * 1024 * 1024] {
        if candidate > 0 && candidate <= preferred && !out.contains(&candidate) {
            out.push(candidate);
        }
    }
    out
}

impl Below4GiBReservation {
    /// Attempts [`Self::reserve`] with a size fallback cascade (`preferred -> 384 MiB -> 256 MiB`).
    pub fn reserve_with_fallback(preferred_size: usize) -> Option<Self> {
        for size in below_4gib_fallback_sizes(preferred_size) {
            if let Some(res) = Self::reserve(size) {
                return Some(res);
            }
        }
        None
    }

    /// Reserves `size` bytes below `0x1_0000_0000` (4 GiB) using `VirtualAlloc(MEM_RESERVE)`.
    pub fn reserve(size: usize) -> Option<Self> {
        if size == 0 || (size as u64) >= FOUR_GIB_CEILING {
            return None;
        }
        #[cfg(windows)]
        {
            const PAGE_NOACCESS: u32 = 0x01;
            unsafe extern "system" {
                fn VirtualAlloc(
                    lp_address: *mut std::ffi::c_void,
                    dw_size: usize,
                    fl_allocation_type: u32,
                    fl_protect: u32,
                ) -> *mut std::ffi::c_void;
                fn GetLastError() -> u32;
                fn SetLastError(err: u32);
            }
            let saved_err = unsafe { GetLastError() };
            // Scan downward from 3.5 GiB in 64 MiB steps so we stay well below 4 GiB.
            let step: usize = 64 * 1024 * 1024;
            let mut candidate: usize =
                (FOUR_GIB_CEILING as usize).saturating_sub(size) & !(step - 1);
            let mut found = None;
            while candidate >= 0x1000_0000 {
                let ptr = unsafe {
                    VirtualAlloc(
                        candidate as *mut std::ffi::c_void,
                        size,
                        MEM_RESERVE,
                        PAGE_NOACCESS,
                    )
                };
                if !ptr.is_null() {
                    let addr = ptr as usize;
                    if (addr as u64) + (size as u64) <= FOUR_GIB_CEILING {
                        found = Some(Self { base: addr, size });
                        break;
                    }
                    // Unlikely, but if OS placed it above 4 GiB, release and keep scanning.
                    Self { base: addr, size }.release();
                }
                candidate = candidate.saturating_sub(step);
            }
            unsafe { SetLastError(saved_err) };
            found
        }
        #[cfg(not(windows))]
        {
            let _ = size;
            None
        }
    }

    pub fn base(&self) -> u64 {
        self.base as u64
    }

    pub fn size(&self) -> usize {
        self.size
    }

    fn release(&mut self) {
        #[cfg(windows)]
        if self.base != 0 {
            const MEM_RELEASE: u32 = 0x8000;
            unsafe extern "system" {
                fn VirtualFree(
                    lp_address: *mut std::ffi::c_void,
                    dw_size: usize,
                    dw_free_type: u32,
                ) -> i32;
            }
            unsafe {
                let _ = VirtualFree(self.base as *mut std::ffi::c_void, 0, MEM_RELEASE);
            }
            self.base = 0;
        }
    }
}

impl Drop for Below4GiBReservation {
    fn drop(&mut self) {
        self.release();
    }
}

/// Process-wide low-4 GiB VA reservation acquired at startup before vendor
/// Vulkan/ICD DLLs load (M1), keeping `< 4 GiB` address space available for
/// 32-bit console pointer offsets.
static LOW_4GIB_STARTUP_RESERVATION: Mutex<Option<Below4GiBReservation>> = Mutex::new(None);

/// Reserves the `< 4 GiB` VA region once at process startup before Vulkan/ICD
/// DLLs are loaded. Size defaults to [`BELOW_4GIB_RESERVE_BYTES`] (512 MiB)
/// and can be overridden via `STRATA_LOW_4GIB_RESERVE_MB`.
///
/// Returns `Some((base, size))` if reserved (or already reserved), `None` if
/// unavailable on this platform or if the reservation failed.
pub fn reserve_low_4gib_before_icd() -> Option<(u64, usize)> {
    let mut guard = LOW_4GIB_STARTUP_RESERVATION
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.as_ref() {
        return Some((existing.base(), existing.size()));
    }
    let size = crate::envx::var("STRATA_LOW_4GIB_RESERVE_MB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&mb| mb > 0 && mb <= 3072)
        .map(|mb| mb * 1024 * 1024)
        .unwrap_or(BELOW_4GIB_RESERVE_BYTES);
    let res = Below4GiBReservation::reserve_with_fallback(size)?;
    let range = (res.base(), res.size());
    *guard = Some(res);
    Some(range)
}

/// Returns the `(base, size)` of the active startup low-4 GiB reservation, if any.
pub fn low_4gib_reservation_range() -> Option<(u64, usize)> {
    let guard = LOW_4GIB_STARTUP_RESERVATION
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map(|r| (r.base(), r.size()))
}

/// Releases the startup low-4 GiB reservation (primarily for shutdown/tests).
pub fn release_low_4gib_reservation() -> bool {
    let mut guard = LOW_4GIB_STARTUP_RESERVATION
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.take().is_some()
}

/// Commit state of a 64 KiB physical page under lazy VEH commit (M8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageCommitState {
    /// Reserved in VA space without OS commit backing.
    Reserved,
    /// Committed on first CPU fault (VEH).
    Committed,
    /// Locally released back to uncommitted state.
    Released,
}

/// Lazy physical page commit table (M8): defers OS physical page commit until
/// first CPU fault (saving ~5.4 GiB OS commit on typical titles) and supports
/// per-page-ID local physical page release.
#[derive(Debug, Default)]
pub struct LazyCommitPageTable {
    next_page_id: u64,
    pages: BTreeMap<u64, PageCommitState>,
    committed_count: usize,
    fault_commits: u64,
    local_releases: u64,
}

impl LazyCommitPageTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserves `count` 64 KiB physical pages without committing OS backing.
    pub fn reserve_pages(&mut self, count: usize) -> Vec<u64> {
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            let id = self.next_page_id;
            self.next_page_id += 1;
            self.pages.insert(id, PageCommitState::Reserved);
            ids.push(id);
        }
        ids
    }

    /// Handles a first-touch CPU VEH fault on `page_id`, transitioning it from
    /// `Reserved` or `Released` to `Committed`. Returns `true` if newly committed.
    pub fn on_cpu_fault_commit(&mut self, page_id: u64) -> bool {
        let Some(state) = self.pages.get_mut(&page_id) else {
            return false;
        };
        if *state == PageCommitState::Committed {
            return false;
        }
        *state = PageCommitState::Committed;
        self.committed_count += 1;
        self.fault_commits += 1;
        true
    }

    /// Releases a single physical page locally by `page_id`, returning its OS
    /// commit without tearing down the rest of the allocation.
    pub fn release_local_page(&mut self, page_id: u64) -> bool {
        let Some(state) = self.pages.get_mut(&page_id) else {
            return false;
        };
        if *state == PageCommitState::Committed {
            self.committed_count = self.committed_count.saturating_sub(1);
        } else if *state == PageCommitState::Released {
            return false;
        }
        *state = PageCommitState::Released;
        self.local_releases += 1;
        true
    }

    pub fn state(&self, page_id: u64) -> Option<PageCommitState> {
        self.pages.get(&page_id).copied()
    }

    /// Home lookup for a physical `page_id`: rejects locally released page IDs
    /// (`PageCommitState::Released`) by returning `None`, keeping physical page
    /// release strictly local to the released page ID.
    pub fn home_lookup(&self, page_id: u64) -> Option<PageCommitState> {
        match self.pages.get(&page_id).copied() {
            Some(PageCommitState::Released) | None => None,
            Some(active) => Some(active),
        }
    }

    pub fn committed_bytes(&self) -> u64 {
        (self.committed_count as u64) * (XMEM_PAGE_BYTES as u64)
    }

    /// Bytes saved by keeping reserved/released pages uncommitted.
    pub fn saved_commit_bytes(&self) -> u64 {
        let uncommitted = self.pages.len().saturating_sub(self.committed_count) as u64;
        uncommitted * (XMEM_PAGE_BYTES as u64)
    }

    pub fn fault_commits(&self) -> u64 {
        self.fault_commits
    }

    pub fn local_releases(&self) -> u64 {
        self.local_releases
    }
}

/// A contiguous run of sequential physical pages mapped to sequential virtual addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescedPfnRun {
    pub base_va: u64,
    pub start_pfn: u64,
    pub page_count: usize,
}

/// Coalesces adjacent sequential PFNs into contiguous GPU page-mapping runs to reduce
/// per-page mapping overhead.
pub fn coalesce_pfn_runs(base_va: u64, pfns: &[u64]) -> Vec<CoalescedPfnRun> {
    let mut runs: Vec<CoalescedPfnRun> = Vec::new();
    for (i, &pfn) in pfns.iter().enumerate() {
        let va = base_va + (i as u64) * (XMEM_PAGE_BYTES as u64);
        if let Some(last) = runs.last_mut()
            && last.start_pfn + (last.page_count as u64) * PFN_STRIDE == pfn
            && last.base_va + (last.page_count as u64) * (XMEM_PAGE_BYTES as u64) == va
        {
            last.page_count += 1;
            continue;
        }
        runs.push(CoalescedPfnRun {
            base_va: va,
            start_pfn: pfn,
            page_count: 1,
        });
    }
    runs
}

/// Acquires the per-call page-mapping lock and runs `f`.
pub fn with_page_map_lock<R>(f: impl FnOnce() -> R) -> R {
    let _guard = PAGE_MAP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    f()
}

/// Returns whether single-lock page-mapping copies (`STRATA_MAP_HELD`, default `true`)
/// are enabled. Acquiring the page-mapping lock once per call instead of per-page
/// speeds up title-thread streaming by 20-24%.
pub fn map_held_enabled() -> bool {
    crate::envx::var("STRATA_MAP_HELD")
        .or_else(|_| crate::envx::var("MAP_HELD"))
        .ok()
        .map(|v| {
            let s = v.trim();
            !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        })
        .unwrap_or(true)
}

/// Maps a batch of `(va, pfn)` pairs into `soft_table` (and records breakdown stats)
/// under a single [`PAGE_MAP_LOCK`] acquisition when `STRATA_MAP_HELD` is enabled.
pub fn map_pages_held(
    soft_table: &mut crate::xmem_soft::SoftPageTable,
    breakdown: Option<&mut crate::xmem_breakdown::XMemBreakdown>,
    mappings: &[(u64, u64)],
) -> usize {
    let mut mapped = 0usize;
    let apply = |table: &mut crate::xmem_soft::SoftPageTable, pairs: &[(u64, u64)]| -> usize {
        let mut count = 0usize;
        for &(va, pfn) in pairs {
            if pfn_within_21bit_ceiling(pfn) {
                count += table.map_pages(va, &[pfn], crate::xmem_soft::SoftPageProtect::ReadWrite);
            }
        }
        count
    };
    if map_held_enabled() {
        with_page_map_lock(|| {
            mapped = apply(soft_table, mappings);
        });
    } else {
        for pair in mappings {
            with_page_map_lock(|| {
                mapped += apply(soft_table, std::slice::from_ref(pair));
            });
        }
    }
    if let Some(bd) = breakdown
        && mapped > 0
    {
        bd.record_alloc(
            crate::xmem_breakdown::XMemCategory::TitleHeap,
            (mapped as u64).saturating_mul(64 * 1024),
        );
    }
    mapped
}

pub const fn pfn_within_21bit_ceiling(pfn: u64) -> bool {
    pfn <= MAX_PFN
}

/// Default bounded lazy `SEC_RESERVE` section size in MiB (`STRATA_SECTION_MB`).
/// Splitting large title-memory sections avoids Windows per-section kernel view-list lock contention.
pub const DEFAULT_SECTION_MB: usize = 64;

/// Reads `STRATA_SECTION_MB`, defaulting to [`DEFAULT_SECTION_MB`] (64 MiB), and
/// returns the bounded section size in bytes aligned to [`XMEM_PAGE_BYTES`].
pub fn section_split_bytes_from_env() -> usize {
    let mb = crate::envx::var("STRATA_SECTION_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&m| m >= 1)
        .unwrap_or(DEFAULT_SECTION_MB)
        .min(4096);
    (mb * 1024 * 1024).max(XMEM_PAGE_BYTES)
}

/// One bounded `SEC_RESERVE` section slice produced by [`split_lazy_reserve_sections`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LazySectionChunk {
    pub section_index: usize,
    pub offset: u64,
    pub size: usize,
}

/// Splits a large lazy `SEC_RESERVE` title-memory allocation of `total_bytes` into
/// bounded chunks of at most `max_section_bytes` (aligned to [`XMEM_PAGE_BYTES`])
/// to avoid Windows kernel per-section view-list lock stalls.
pub fn split_lazy_reserve_sections(
    total_bytes: u64,
    max_section_bytes: usize,
) -> Vec<LazySectionChunk> {
    if total_bytes == 0 {
        return Vec::new();
    }
    let chunk_cap = ((max_section_bytes / XMEM_PAGE_BYTES).max(1) * XMEM_PAGE_BYTES) as u64;
    let mut chunks = Vec::new();
    let mut offset = 0u64;
    let mut section_index = 0usize;
    while offset < total_bytes {
        let remaining = total_bytes - offset;
        let size = remaining.min(chunk_cap) as usize;
        chunks.push(LazySectionChunk {
            section_index,
            offset,
            size,
        });
        offset += size as u64;
        section_index += 1;
    }
    chunks
}

#[derive(Debug, Default)]
pub struct PhysicalPagePool {
    next_pfn: u64,
    free_pfns: Vec<u64>,
    /// Physical Frame Number (PFN) -> allocated backing size in pages (always 1 per 64 KiB frame).
    allocated: HashMap<u64, bool>,
    /// Per-page lazy commit state tracker (wired to `release_local_page`).
    lazy_commit: LazyCommitPageTable,
}

/// Statistics returned by [`PhysicalPagePool::remap_scatter_coalesced`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RemapStats {
    pub skipped_unchanged: usize,
    pub mapped_pages: usize,
    pub coalesced_runs: usize,
}

/// Reads `STRATA_MAP_THREADS` (or legacy `MAP_THREADS`), defaulting to `1`
/// (single-threaded coalesced mapping).
pub fn map_threads_from_env() -> usize {
    crate::envx::var("STRATA_MAP_THREADS")
        .or_else(|_| crate::envx::var("MAP_THREADS"))
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(1)
}

/// `BTreeMap`-backed physical/virtual split-hole tracker with O(log N)
/// allocation, lead/tail hole splitting, and adjacent-hole coalescing.
#[derive(Debug, Default, Clone)]
pub struct SplitHoleMap {
    /// `start -> len` of free holes (non-overlapping, coalesced).
    holes: BTreeMap<u64, u64>,
}

impl SplitHoleMap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or frees `[base, base + len)`, coalescing with adjacent holes.
    pub fn free_hole(&mut self, mut base: u64, mut len: u64) {
        if len == 0 {
            return;
        }
        // Coalesce with preceding hole if adjacent.
        if let Some((&prev_base, &prev_len)) = self.holes.range(..=base).next_back() {
            if prev_base.saturating_add(prev_len) >= base {
                let end = prev_base
                    .saturating_add(prev_len)
                    .max(base.saturating_add(len));
                base = prev_base;
                len = end - base;
                self.holes.remove(&prev_base);
            }
        }
        // Coalesce with any following overlapping/adjacent holes.
        let mut end = base.saturating_add(len);
        let to_merge: Vec<(u64, u64)> = self
            .holes
            .range(base..=end)
            .map(|(&k, &v)| (k, v))
            .collect();
        for (next_base, next_len) in to_merge {
            self.holes.remove(&next_base);
            end = end.max(next_base.saturating_add(next_len));
        }
        self.holes.insert(base, end - base);
    }

    /// Allocates `size` bytes aligned to `align` (power of two), splitting any
    /// lead and tail remainders back into the `BTreeMap`.
    pub fn alloc_hole(&mut self, size: u64, align: u64) -> Option<u64> {
        if size == 0 {
            return None;
        }
        let align = align.max(1);
        let found = self.holes.iter().find_map(|(&h_base, &h_len)| {
            let aligned = h_base.checked_next_multiple_of(align)?;
            let lead = aligned - h_base;
            if lead.checked_add(size)? <= h_len {
                Some((h_base, h_len, aligned))
            } else {
                None
            }
        })?;
        let (h_base, h_len, aligned) = found;
        self.holes.remove(&h_base);
        let lead = aligned - h_base;
        if lead > 0 {
            self.holes.insert(h_base, lead);
        }
        let tail_start = aligned + size;
        let h_end = h_base + h_len;
        if tail_start < h_end {
            self.holes.insert(tail_start, h_end - tail_start);
        }
        Some(aligned)
    }

    pub fn hole_count(&self) -> usize {
        self.holes.len()
    }

    pub fn total_free_bytes(&self) -> u64 {
        self.holes.values().sum()
    }
}

impl PhysicalPagePool {
    pub fn new() -> Self {
        Self {
            next_pfn: PFN_STRIDE,
            free_pfns: Vec::new(),
            allocated: HashMap::new(),
            lazy_commit: LazyCommitPageTable::new(),
        }
    }

    pub fn lazy_commit(&self) -> &LazyCommitPageTable {
        &self.lazy_commit
    }

    pub fn lazy_commit_mut(&mut self) -> &mut LazyCommitPageTable {
        &mut self.lazy_commit
    }

    /// Allocate `count` 64 KiB physical page frame numbers (`XMemAllocatePhysicalPages`).
    /// Enforces the 21-bit console PFN ceiling (`<= MAX_PFN_21BIT`).
    pub fn alloc_pages(&mut self, count: usize) -> Vec<u64> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let pfn = if let Some(reused) = self.free_pfns.pop() {
                reused
            } else {
                let id = self.next_pfn;
                if !pfn_within_21bit_ceiling(id) {
                    break;
                }
                self.next_pfn += PFN_STRIDE;
                id
            };
            if !pfn_within_21bit_ceiling(pfn) {
                continue;
            }
            self.allocated.insert(pfn, true);
            self.lazy_commit
                .pages
                .insert(pfn, PageCommitState::Reserved);
            out.push(pfn);
        }
        out
    }

    /// Free physical page frame numbers (`XMemFreePhysicalPages`).
    pub fn free_pages(&mut self, pfns: &[u64]) {
        for &pfn in pfns {
            if self.allocated.remove(&pfn).is_some() {
                self.lazy_commit.release_local_page(pfn);
                self.free_pfns.push(pfn);
            }
        }
    }

    pub fn is_allocated(&self, pfn: u64) -> bool {
        self.allocated.contains_key(&pfn)
    }

    /// Commit a validated guest scatter in order under one mapping lock. Zero
    /// removes a view, and repeated virtual slots take the last requested PFN.
    pub fn apply_guest_scatter(&self, space: &mut AddressSpace, mappings: &[(u64, u64)]) {
        with_page_map_lock(|| {
            for &(va, pfn) in mappings {
                if pfn == 0 {
                    space.unmap_physical_view(va);
                } else {
                    space.map_physical_view(pfn, va);
                }
            }
        });
    }

    /// Advises the OS that freed physical-page host backing `[ptr, ptr + len)`
    /// no longer needs to be preserved (`MEM_RESET` on Windows), reducing commit
    /// pressure on 16 GB RAM systems.
    pub fn advise_mem_reset(ptr: *mut std::ffi::c_void, len: usize) {
        if ptr.is_null() || len == 0 {
            return;
        }
        #[cfg(windows)]
        {
            const MEM_RESET: u32 = 0x0008_0000;
            const PAGE_READWRITE: u32 = 0x04;
            unsafe extern "system" {
                fn VirtualAlloc(
                    lp_address: *mut std::ffi::c_void,
                    dw_size: usize,
                    fl_allocation_type: u32,
                    fl_protect: u32,
                ) -> *mut std::ffi::c_void;
                fn VirtualUnlock(lp_address: *const std::ffi::c_void, dw_size: usize) -> i32;
            }
            unsafe {
                // Windows rejects `MEM_RESET` on `MapViewOfFile` shared-section
                // views; fall back to `VirtualUnlock` working-set trimming.
                if VirtualAlloc(ptr, len, MEM_RESET, PAGE_READWRITE).is_null() {
                    let _ = VirtualUnlock(ptr.cast_const(), len);
                }
            }
        }
        #[cfg(not(windows))]
        let _ = (ptr, len);
    }

    /// Map a list of PFNs into contiguous 64 KiB slots starting at `base_va`
    /// (`XMemMapPhysicalPagesScatter`), recording every aliased view in `AddressSpace`.
    /// Serialized under [`with_page_map_lock`].
    pub fn map_scatter(
        &self,
        address_space: &mut AddressSpace,
        base_va: u64,
        pfns: &[u64],
    ) -> usize {
        with_page_map_lock(|| {
            let mut mapped = 0usize;
            for (i, &pfn) in pfns.iter().enumerate() {
                if pfn_within_21bit_ceiling(pfn) && self.allocated.contains_key(&pfn) {
                    let va = base_va + (i as u64) * (XMEM_PAGE_BYTES as u64);
                    address_space.map_physical_view(pfn, va);
                    mapped += 1;
                }
            }
            mapped
        })
    }

    /// Unmap `num_pages` contiguous 64 KiB virtual views starting at `base_va`
    /// (`XMemUnmapPhysicalPages`), returning how many views were removed.
    /// Serialized under [`with_page_map_lock`].
    pub fn unmap_range(
        &self,
        address_space: &mut AddressSpace,
        base_va: u64,
        num_pages: usize,
    ) -> usize {
        with_page_map_lock(|| {
            let mut unmapped = 0usize;
            for i in 0..num_pages {
                let va = base_va + (i as u64) * (XMEM_PAGE_BYTES as u64);
                if address_space.unmap_physical_view(va) {
                    unmapped += 1;
                }
            }
            unmapped
        })
    }

    /// Coalesced scatter mapping under the per-call page-mapping lock, returning
    /// `(mapped_pages, coalesced_run_count)`.
    pub fn map_scatter_coalesced(
        &self,
        address_space: &mut AddressSpace,
        base_va: u64,
        pfns: &[u64],
    ) -> (usize, usize) {
        with_page_map_lock(|| {
            let runs = coalesce_pfn_runs(base_va, pfns);
            let mut mapped = 0usize;
            for run in &runs {
                for offset in 0..run.page_count {
                    let pfn = run.start_pfn + offset as u64 * PFN_STRIDE;
                    if pfn_within_21bit_ceiling(pfn) && self.allocated.contains_key(&pfn) {
                        let va = run.base_va + (offset as u64) * (XMEM_PAGE_BYTES as u64);
                        address_space.map_physical_view(pfn, va);
                        mapped += 1;
                    }
                }
            }
            (mapped, runs.len())
        })
    }

    pub fn active_pages(&self) -> usize {
        self.allocated.len()
    }

    /// Runs a serialized `xmem` arrange/remap operation under the physical
    /// page-mapping lock (M9).
    pub fn arrange_under_lock<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        with_page_map_lock(|| f(self))
    }

    /// Single-threaded (`MAP_THREADS=1`) scatter remap that skips pages whose
    /// VA is already mapped to the requested PFN and coalesces the remaining
    /// changed pages into contiguous runs under [`with_page_map_lock`].
    pub fn remap_scatter_coalesced(
        &mut self,
        address_space: &mut AddressSpace,
        base_va: u64,
        pfns: &[u64],
    ) -> RemapStats {
        with_page_map_lock(|| {
            let mut stats = RemapStats::default();
            let mut run_start_va = 0u64;
            let mut run_start_pfn = 0u64;
            let mut run_len = 0usize;

            let flush_run = |address_space: &mut AddressSpace,
                             stats: &mut RemapStats,
                             start_va: u64,
                             start_pfn: u64,
                             len: usize| {
                if len == 0 {
                    return;
                }
                stats.coalesced_runs += 1;
                for offset in 0..len {
                    let va = start_va + (offset as u64) * (XMEM_PAGE_BYTES as u64);
                    let pfn = start_pfn + offset as u64 * PFN_STRIDE;
                    address_space.map_physical_view(pfn, va);
                    stats.mapped_pages += 1;
                }
            };

            for (i, &pfn) in pfns.iter().enumerate() {
                if !pfn_within_21bit_ceiling(pfn) || !self.allocated.contains_key(&pfn) {
                    flush_run(
                        address_space,
                        &mut stats,
                        run_start_va,
                        run_start_pfn,
                        run_len,
                    );
                    run_len = 0;
                    continue;
                }
                let va = base_va + (i as u64) * (XMEM_PAGE_BYTES as u64);
                if address_space.physical_page_at(va) == Some(pfn) {
                    flush_run(
                        address_space,
                        &mut stats,
                        run_start_va,
                        run_start_pfn,
                        run_len,
                    );
                    run_len = 0;
                    stats.skipped_unchanged += 1;
                    continue;
                }
                if run_len > 0
                    && va == run_start_va + (run_len as u64) * (XMEM_PAGE_BYTES as u64)
                    && pfn == run_start_pfn + run_len as u64 * PFN_STRIDE
                {
                    run_len += 1;
                } else {
                    flush_run(
                        address_space,
                        &mut stats,
                        run_start_va,
                        run_start_pfn,
                        run_len,
                    );
                    run_start_va = va;
                    run_start_pfn = pfn;
                    run_len = 1;
                }
            }
            flush_run(
                address_space,
                &mut stats,
                run_start_va,
                run_start_pfn,
                run_len,
            );
            stats
        })
    }

    /// Releases local physical pages: unmaps all virtual views referencing
    /// `pfns` from `address_space` and returns the freed frames to the pool
    /// under [`with_page_map_lock`].
    pub fn release_local_physical_pages(
        &mut self,
        address_space: &mut AddressSpace,
        pfns: &[u64],
    ) -> usize {
        with_page_map_lock(|| {
            let mut released = 0usize;
            for &pfn in pfns {
                if self.allocated.remove(&pfn).is_some() {
                    address_space.unmap_physical_page(pfn);
                    self.lazy_commit.release_local_page(pfn);
                    self.free_pfns.push(pfn);
                    released += 1;
                }
            }
            released
        })
    }

    /// Clears all holes in a [`SplitHoleMap`] when a backing pool or region is
    /// freed so stale hole ranges cannot be reused across releases.
    pub fn clear_holes_on_free(&self, holes: &mut SplitHoleMap) {
        with_page_map_lock(|| {
            holes.holes.clear();
        });
    }

    /// Maps a batch of `(va, pfn)` pairs under a single lock acquisition per call.
    pub fn map_pages_single_lock(
        &mut self,
        address_space: &mut AddressSpace,
        mappings: &[(u64, u64)],
    ) -> usize {
        with_page_map_lock(|| {
            let mut mapped = 0usize;
            for &(va, pfn) in mappings {
                if self.allocated.contains_key(&pfn) {
                    address_space.map_physical_view(pfn, va);
                    mapped += 1;
                }
            }
            mapped
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_lock_maps_physical_pages_to_virtual_views() {
        let mut pool = PhysicalPagePool::new();
        let mut space = AddressSpace::new();
        let page = pool.alloc_pages(1)[0];
        let va = 0x1_0000_0000;
        assert_eq!(pool.map_pages_single_lock(&mut space, &[(va, page)]), 1);
        assert_eq!(space.views_of_physical_page(page), &[va]);
        space.mark_gpu_write(va, 17);
        assert_eq!(space.cpu_read_hazard_epoch(va, 16), 17);
    }

    #[test]
    fn scatter_maps_aliased_views_of_same_physical_page() {
        let mut pool = PhysicalPagePool::new();
        let mut space = AddressSpace::new();
        let pfns = pool.alloc_pages(2);

        assert_eq!(pool.map_scatter(&mut space, 0x1_0000_0000, &pfns), 2);
        assert_eq!(pool.map_scatter(&mut space, 0x2_0000_0000, &pfns), 2);

        // Both virtual views must be tracked under PFN 0 so write guards stay coherent.
        assert_eq!(
            space.views_of_physical_page(pfns[0]),
            &[0x1_0000_0000, 0x2_0000_0000]
        );
        assert_eq!(pool.unmap_range(&mut space, 0x2_0000_0000, 2), 2);
        assert_eq!(space.views_of_physical_page(pfns[0]), &[0x1_0000_0000]);
        pool.free_pages(&pfns);
        assert_eq!(pool.active_pages(), 0);
    }

    #[test]
    fn enforces_21bit_pfn_ceiling() {
        let pool = PhysicalPagePool::new();
        let mut space = AddressSpace::new();
        assert!(pfn_within_21bit_ceiling(MAX_PFN));
        assert!(!pfn_within_21bit_ceiling(MAX_PFN + 1));
        // Out-of-ceiling PFNs must not be mapped.
        assert_eq!(
            pool.map_scatter(&mut space, 0x3_0000_0000, &[MAX_PFN + PFN_STRIDE]),
            0
        );
    }

    #[test]
    fn page_numbers_survive_the_titles_21_bit_packing() {
        let mut pool = PhysicalPagePool::new();
        let pages = pool.alloc_pages(40);
        let mut seen = std::collections::HashSet::new();
        for &p in &pages {
            assert_eq!((p >> 4) << 4, p, "{p:#x} is not a multiple of 16");
            assert!((p >> 4) <= MAX_PFN_21BIT);
            assert!(seen.insert(p));
        }
    }

    #[test]
    fn validates_large_pages_fallback_and_era_reserved_bits() {
        // XMEM_LARGE_PAGES (0x20000000) maps to 2 MiB alignment in ordinary memory.
        let (kind, protect, align) = validate_xmem_virtual_alloc(
            MEM_COMMIT | MEM_RESERVE | XMEM_LARGE_PAGES,
            0x0001_0002,
            0x04,
        )
        .expect("valid large page alloc");
        assert_eq!(kind, MEM_COMMIT | MEM_RESERVE);
        assert_eq!(protect, 0x04);
        assert_eq!(align, XMEM_LARGE_PAGE_BYTES);

        // Non-zero ERA reserved bits (upper 32 bits) must be rejected.
        assert!(validate_xmem_virtual_alloc(MEM_COMMIT | MEM_RESERVE, 1u64 << 32, 0x04).is_err());
        assert_eq!(
            round_up_aligned(1, XMEM_LARGE_PAGE_BYTES),
            Some(XMEM_LARGE_PAGE_BYTES)
        );
    }

    #[test]
    fn coalesces_sequential_pfn_runs_and_maps_under_lock() {
        let mut pool = PhysicalPagePool::new();
        let mut space = AddressSpace::new();
        let pfns = pool.alloc_pages(5); // 16, 32, 48, 64, 80
        let scattered = [pfns[0], pfns[1], pfns[2], pfns[4]];
        let runs = coalesce_pfn_runs(0x4_0000_0000, &scattered);
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].page_count, 3);
        assert_eq!(runs[1].page_count, 1);

        let (mapped, run_count) = pool.map_scatter_coalesced(&mut space, 0x4_0000_0000, &scattered);
        assert_eq!(mapped, 4);
        assert_eq!(run_count, 2);
    }

    #[test]
    #[cfg(windows)]
    fn reserves_512mb_below_4gib() {
        let res = Below4GiBReservation::reserve(BELOW_4GIB_RESERVE_BYTES)
            .expect("should reserve 512 MiB below 4 GiB");
        assert!(res.base() > 0);
        assert!(res.base() + (res.size() as u64) <= FOUR_GIB_CEILING);
    }

    #[test]
    fn placeholder_reserve_split_replace_coalesce_and_release() {
        let mut tbl = PlaceholderTable::new();
        let base = 0x1_0000_0000usize;
        let len = 4 * XMEM_PAGE_BYTES;
        tbl.reserve_placeholder(
            base,
            len,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
        )
        .expect("reserve placeholder");
        assert_eq!(tbl.region_count(), 1);

        // Split middle 64 KiB page -> 3 placeholders.
        assert_eq!(
            tbl.free_placeholder(
                base + XMEM_PAGE_BYTES,
                XMEM_PAGE_BYTES,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            ),
            Ok(true)
        );
        assert_eq!(tbl.region_count(), 3);

        // Replace middle placeholder.
        tbl.replace_placeholder(
            base + XMEM_PAGE_BYTES,
            XMEM_PAGE_BYTES,
            MEM_RESERVE | MEM_REPLACE_PLACEHOLDER,
        )
        .expect("replace middle placeholder");

        // Coalescing across a replaced region must fail.
        assert!(
            tbl.free_placeholder(base, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)
                .is_err()
        );

        // Release middle region, then release remaining.
        assert_eq!(
            tbl.free_placeholder(base + XMEM_PAGE_BYTES, 0, MEM_RELEASE),
            Ok(true)
        );
        assert_eq!(tbl.region_count(), 2);
    }

    /// The title's graphics regions with a tail behind them
    /// (`STRATA_FIX_CONSTANT_HEAP`): the last region takes the whole rest, so the
    /// tail is split off before it, and its chunks one by one later.
    #[test]
    fn regions_and_the_chunks_of_a_tail_take_their_places() {
        const SPLIT: u32 = MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER;
        const TAKE: u32 = MEM_RESERVE | MEM_REPLACE_PLACEHOLDER;
        let (base, chunk) = (0x4000_0000usize, 64 * XMEM_PAGE_BYTES);
        let regions = [3, 5, 7, 11, 13].map(|n| n * XMEM_PAGE_BYTES);
        let size: usize = regions.iter().sum();
        let mut tbl = PlaceholderTable::new();
        let flags = MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
        tbl.reserve_placeholder(base, size + 2 * chunk, flags, PAGE_NOACCESS)
            .expect("reserve");
        let mut at = base;
        for len in &regions[..4] {
            assert_eq!(tbl.free_placeholder(at, *len, SPLIT), Ok(true));
            at += len;
        }
        assert!(tbl.replace_placeholder(at, regions[4], TAKE).is_err());
        let tail = at + regions[4];
        assert_eq!(tbl.free_placeholder(tail, 2 * chunk, SPLIT), Ok(true));
        at = base;
        for len in regions {
            assert_eq!(tbl.replace_placeholder(at, len, TAKE), Ok(at));
            at += len;
        }
        assert_eq!(tbl.free_placeholder(tail, chunk, SPLIT), Ok(true));
        for at in [tail, tail + chunk] {
            assert_eq!(tbl.replace_placeholder(at, chunk, TAKE), Ok(at));
        }
    }

    #[test]
    fn xmem_allocation_hooks_register_and_invoke() {
        unsafe extern "C" fn fake_alloc(size: usize, _attrs: u64) -> *mut c_void {
            (0xDEAD_0000usize + size) as *mut c_void
        }
        unsafe extern "C" fn fake_free(_ptr: *mut c_void, _attrs: u64) {}

        register_xmem_allocation_hooks(XMemAllocationHooks {
            alloc: Some(fake_alloc),
            free: Some(fake_free),
        });
        let ptr = unsafe { xmem_hook_alloc(64, 0) }.expect("hook should return pointer");
        assert_eq!(ptr as usize, 0xDEAD_0040);
        assert!(unsafe { xmem_hook_free(ptr, 0) });
        clear_xmem_allocation_hooks();
        assert!(current_xmem_allocation_hooks().is_none());
    }

    #[test]
    fn lazy_commit_defers_os_commit_and_releases_per_page_id() {
        let mut tbl = LazyCommitPageTable::new();
        let ids = tbl.reserve_pages(16);
        assert_eq!(tbl.committed_bytes(), 0);
        assert_eq!(tbl.saved_commit_bytes(), 16 * XMEM_PAGE_BYTES as u64);

        assert!(tbl.on_cpu_fault_commit(ids[3]));
        assert!(!tbl.on_cpu_fault_commit(ids[3])); // already committed
        assert_eq!(tbl.state(ids[3]), Some(PageCommitState::Committed));
        assert_eq!(tbl.committed_bytes(), XMEM_PAGE_BYTES as u64);
        assert_eq!(tbl.fault_commits(), 1);

        assert!(tbl.release_local_page(ids[3]));
        assert_eq!(tbl.state(ids[3]), Some(PageCommitState::Released));
        assert_eq!(tbl.committed_bytes(), 0);
        assert_eq!(tbl.local_releases(), 1);
    }

    #[test]
    fn arrange_under_lock_serializes_pool_mutations() {
        let mut pool = PhysicalPagePool::new();
        let count = pool.arrange_under_lock(|p| {
            let pfns = p.alloc_pages(4);
            p.free_pages(&pfns[..2]);
            p.active_pages()
        });
        assert_eq!(count, 2);
    }

    #[test]
    #[cfg(windows)]
    fn startup_low_4gib_reservation_is_idempotent_and_releasable() {
        let first = reserve_low_4gib_before_icd().expect("reserve below 4 GiB");
        let second = reserve_low_4gib_before_icd().expect("idempotent second call");
        assert_eq!(first, second);
        assert_eq!(low_4gib_reservation_range(), Some(first));
        assert!(first.0 + (first.1 as u64) <= FOUR_GIB_CEILING);
        assert!(release_low_4gib_reservation());
        assert_eq!(low_4gib_reservation_range(), None);
    }

    #[test]
    fn remap_scatter_coalesced_skips_unchanged_and_releases_local_pages() {
        let mut pool = PhysicalPagePool::new();
        let mut space = AddressSpace::new();
        let pfns = pool.alloc_pages(4);
        let base_va = 0x4_0000_0000u64;

        let first = pool.remap_scatter_coalesced(&mut space, base_va, &pfns);
        assert_eq!(first.mapped_pages, 4);
        assert_eq!(first.skipped_unchanged, 0);
        assert_eq!(first.coalesced_runs, 1);

        // Second remap with identical PFNs skips all 4 pages.
        let second = pool.remap_scatter_coalesced(&mut space, base_va, &pfns);
        assert_eq!(second.mapped_pages, 0);
        assert_eq!(second.skipped_unchanged, 4);
        assert_eq!(second.coalesced_runs, 0);

        // Replace middle two pages; outer two are skipped.
        let extra = pool.alloc_pages(2);
        let updated = [pfns[0], extra[0], extra[1], pfns[3]];
        let third = pool.remap_scatter_coalesced(&mut space, base_va, &updated);
        assert_eq!(third.skipped_unchanged, 2);
        assert_eq!(third.mapped_pages, 2);
        assert_eq!(third.coalesced_runs, 1);

        // Local physical page release unmaps views and returns frames to pool.
        assert_eq!(pool.release_local_physical_pages(&mut space, &extra), 2);
        assert!(space.views_of_physical_page(extra[0]).is_empty());
        assert_eq!(pool.active_pages(), 4);
    }

    #[test]
    fn split_hole_map_splits_and_coalesces_neighbors() {
        let mut holes = SplitHoleMap::new();
        holes.free_hole(0x1000_0000, 0x40_0000);
        assert_eq!(holes.hole_count(), 1);

        // Allocate 64 KiB aligned to 2 MiB -> splits into lead + tail holes.
        let addr = holes.alloc_hole(0x1_0000, 0x20_0000).expect("aligned hole");
        assert_eq!(addr % 0x20_0000, 0);
        assert_eq!(holes.total_free_bytes(), 0x40_0000 - 0x1_0000);

        // Freeing it back coalesces to a single hole again.
        holes.free_hole(addr, 0x1_0000);
        assert_eq!(holes.hole_count(), 1);
        assert_eq!(holes.total_free_bytes(), 0x40_0000);
    }

    #[test]
    fn home_lookup_rejects_released_ids_and_single_lock_maps_pages() {
        let mut tbl = LazyCommitPageTable::new();
        let ids = tbl.reserve_pages(3);
        assert_eq!(tbl.home_lookup(ids[0]), Some(PageCommitState::Reserved));
        assert!(tbl.on_cpu_fault_commit(ids[1]));
        assert_eq!(tbl.home_lookup(ids[1]), Some(PageCommitState::Committed));
        assert!(tbl.release_local_page(ids[1]));
        assert_eq!(tbl.home_lookup(ids[1]), None);
        // Other page IDs remain unaffected.
        assert_eq!(tbl.home_lookup(ids[0]), Some(PageCommitState::Reserved));
        assert_eq!(tbl.home_lookup(ids[2]), Some(PageCommitState::Reserved));

        let mut pool = PhysicalPagePool::new();
        let mut space = AddressSpace::new();
        let pfns = pool.alloc_pages(2);
        let mapped = pool.map_pages_single_lock(
            &mut space,
            &[(0x4000_0000, pfns[0]), (0x4001_0000, pfns[1])],
        );
        assert_eq!(mapped, 2);

        let mut holes = SplitHoleMap::new();
        holes.free_hole(0x1000_0000, 0x10_0000);
        assert_eq!(holes.hole_count(), 1);
        pool.clear_holes_on_free(&mut holes);
        assert_eq!(holes.hole_count(), 0);
    }

    #[test]
    fn split_lazy_reserve_sections_bounds_chunks_to_section_mb() {
        let max_chunk = DEFAULT_SECTION_MB * 1024 * 1024;
        let total = (200 * 1024 * 1024) as u64;
        let chunks = split_lazy_reserve_sections(total, max_chunk);
        assert_eq!(chunks.len(), 4);
        assert_eq!(
            chunks[0],
            LazySectionChunk {
                section_index: 0,
                offset: 0,
                size: max_chunk
            }
        );
        assert_eq!(chunks[1].offset, max_chunk as u64);
        assert_eq!(chunks[2].size, max_chunk);
        assert_eq!(chunks[3].size, 8 * 1024 * 1024);
        assert_eq!(chunks.iter().map(|c| c.size as u64).sum::<u64>(), total);
        assert!(split_lazy_reserve_sections(0, max_chunk).is_empty());
    }

    #[test]
    fn release_local_physical_pages_updates_lazy_commit_tracker() {
        let mut pool = PhysicalPagePool::new();
        let mut space = AddressSpace::new();
        let pfns = pool.alloc_pages(2);
        assert!(pool.lazy_commit_mut().on_cpu_fault_commit(pfns[0]));
        assert_eq!(
            pool.lazy_commit().home_lookup(pfns[0]),
            Some(PageCommitState::Committed)
        );
        let released = pool.release_local_physical_pages(&mut space, &[pfns[0]]);
        assert_eq!(released, 1);
        assert_eq!(pool.lazy_commit().home_lookup(pfns[0]), None);
        assert_eq!(pool.lazy_commit().local_releases(), 1);
        assert_eq!(
            pool.lazy_commit().home_lookup(pfns[1]),
            Some(PageCommitState::Reserved)
        );
    }
}
