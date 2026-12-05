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
    len: u64,
    chunk: u64,
    /// Chunk bases already committed and imported as Tier 1.
    materialized: BTreeSet<u64>,
}

#[derive(Debug, Default)]
pub struct ReservationTable {
    by_base: BTreeMap<u64, Reservation>,
}

impl ReservationTable {
    pub const fn new() -> Self {
        Self {
            by_base: BTreeMap::new(),
        }
    }

    /// Tracks `[base, base + len)` with materialization chunks of `chunk` bytes.
    pub fn insert(&mut self, base: u64, len: u64, chunk: u64) {
        self.by_base.insert(
            base,
            Reservation {
                len,
                chunk: chunk.max(1),
                materialized: BTreeSet::new(),
            },
        );
    }

    /// The reservation base containing all of `[va, va + len)`, if any.
    pub fn containing(&self, va: u64, len: u64) -> Option<u64> {
        let end = va.checked_add(len.max(1))?;
        let (&base, r) = self.by_base.range(..=va).next_back()?;
        (end <= base.checked_add(r.len)?).then_some(base)
    }

    /// Chunks `(chunk_base, chunk_len)` covering `[va, va + len)` that are not
    /// yet materialized, or `None` when the range is not inside one reservation.
    /// The last chunk is clipped to the reservation end.
    pub fn pending_chunks(&self, va: u64, len: u64) -> Option<Vec<(u64, u64)>> {
        let base = self.containing(va, len)?;
        let r = &self.by_base[&base];
        let res_end = base + r.len;
        let first = (va - base) / r.chunk;
        let last = (va + len.max(1) - 1 - base) / r.chunk;
        Some(
            (first..=last)
                .map(|i| base + i * r.chunk)
                .filter(|c| !r.materialized.contains(c))
                .map(|c| (c, (res_end - c).min(r.chunk)))
                .collect(),
        )
    }

    pub fn mark_materialized(&mut self, chunk_base: u64) {
        if let Some(base) = self.containing(chunk_base, 1)
            && let Some(r) = self.by_base.get_mut(&base)
        {
            r.materialized.insert(chunk_base);
        }
    }

    /// Forgets the reservation at exactly `base`, returning its length and the
    /// materialized chunk bases whose Tier 1 imports must be freed.
    pub fn remove(&mut self, base: u64) -> Option<(u64, Vec<u64>)> {
        let r = self.by_base.remove(&base)?;
        Some((r.len, r.materialized.into_iter().collect()))
    }

    pub fn is_base(&self, base: u64) -> bool {
        self.by_base.contains_key(&base)
    }
}

pub static RESERVATIONS: Mutex<ReservationTable> = Mutex::new(ReservationTable::new());

pub fn with_table<R>(f: impl FnOnce(&mut ReservationTable) -> R) -> R {
    f(&mut RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()))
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

    pub fn reserve(addr: u64, size: usize) -> u64 {
        // SAFETY: reserves address space only; nothing is accessible yet.
        unsafe { VirtualAlloc(addr as *mut c_void, size, MEM_RESERVE, PAGE_NOACCESS) as u64 }
    }

    pub fn commit(addr: u64, size: usize) -> bool {
        // SAFETY: `addr..addr + size` lies inside a reservation this module owns.
        unsafe {
            !VirtualAlloc(addr as *mut c_void, size, MEM_COMMIT, PAGE_READWRITE).is_null()
        }
    }

    pub fn release(base: u64) {
        // SAFETY: `base` is a reservation base this module created.
        unsafe {
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

#[cfg(not(windows))]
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
    let base = os::reserve(addr, size);
    if base == 0 {
        return None;
    }
    let chunk = crate::xmem_phys::section_split_bytes_from_env() as u64;
    with_table(|t| t.insert(base, size as u64, chunk));
    Some(base)
}

/// Commits one chunk in place. The caller imports it afterwards.
pub fn commit_chunk(chunk_base: u64, chunk_len: u64) -> bool {
    os::commit(chunk_base, chunk_len as usize)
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
