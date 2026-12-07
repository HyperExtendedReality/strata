//! XMem soft-page batched streaming copies (`read_write_run`), physical-lock
//! serialized `BTreeMap` split-hole allocator, and coalesced consecutive page
//! mapping helpers.

use std::collections::BTreeMap;
use std::sync::Mutex;

/// Standard 4 KiB page size for soft-page runs.
pub const PAGE_SIZE: usize = 4096;

/// Coalesces sorted or unsorted physical page numbers into contiguous `(start_page, count)` runs.
pub fn coalesce_page_runs(pages: &[u64]) -> Vec<(u64, usize)> {
    if pages.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut run_start = pages[0];
    let mut run_len = 1usize;
    for &p in &pages[1..] {
        if p == run_start.saturating_add(run_len as u64) {
            run_len += 1;
        } else {
            runs.push((run_start, run_len));
            run_start = p;
            run_len = 1;
        }
    }
    runs.push((run_start, run_len));
    runs
}

/// Batched soft-page streaming copy (`read_write_run`): copies `len` bytes
/// across a sparse virtual-to-backing page map by coalescing contiguous
/// backing-store runs instead of copying page-by-page.
///
/// `backing` is the flat backing buffer, `page_map` maps virtual page index ->
/// backing page index. When `write` is `true`, copies `buf -> backing`; when
/// `false`, copies `backing -> buf`.
///
/// Returns total bytes copied (0 for zero-length ranges).
pub fn read_write_run(
    backing: &mut [u8],
    page_map: &BTreeMap<usize, usize>,
    virt_offset: usize,
    buf: &mut [u8],
    write: bool,
) -> usize {
    if buf.is_empty() {
        return 0;
    }
    let mut copied = 0usize;
    let total = buf.len();
    while copied < total {
        let cur_va = virt_offset + copied;
        let vpage = cur_va / PAGE_SIZE;
        let page_off = cur_va % PAGE_SIZE;
        let Some(&first_bpage) = page_map.get(&vpage) else {
            // Unmapped page: advance to next page boundary (zero-fill on read).
            let step = (PAGE_SIZE - page_off).min(total - copied);
            if !write {
                buf[copied..copied + step].fill(0);
            }
            copied += step;
            continue;
        };

        // Coalesce consecutive virtual pages that map to consecutive backing pages.
        let mut run_bytes = (PAGE_SIZE - page_off).min(total - copied);
        let mut next_vpage = vpage + 1;
        let mut expected_bpage = first_bpage + 1;
        while copied + run_bytes < total {
            match page_map.get(&next_vpage) {
                Some(&bp) if bp == expected_bpage => {
                    let add = PAGE_SIZE.min(total - copied - run_bytes);
                    run_bytes += add;
                    next_vpage += 1;
                    expected_bpage += 1;
                }
                _ => break,
            }
        }

        let back_start = first_bpage * PAGE_SIZE + page_off;
        let back_end = back_start.saturating_add(run_bytes);
        if back_end <= backing.len() {
            if write {
                backing[back_start..back_end].copy_from_slice(&buf[copied..copied + run_bytes]);
            } else {
                buf[copied..copied + run_bytes].copy_from_slice(&backing[back_start..back_end]);
            }
        }
        copied += run_bytes;
    }
    copied
}

/// Physical-lock serialized XMem allocator with `BTreeMap` split-hole tracking.
///
/// Tracks free intervals as `base -> len` in a `BTreeMap` under a single
/// serialization lock, splitting holes on allocation and coalescing adjacent
/// holes on free.
pub struct PhysicalHoleAllocator {
    /// Serialized map of `free_base -> free_len`.
    holes: Mutex<BTreeMap<u64, u64>>,
}

impl PhysicalHoleAllocator {
    /// Create a new allocator managing `[base, base + size)`.
    pub fn new(base: u64, size: u64) -> Self {
        let mut map = BTreeMap::new();
        if size > 0 {
            map.insert(base, size);
        }
        Self {
            holes: Mutex::new(map),
        }
    }

    /// Allocate `size` bytes (returns `None` if `size == 0` or no hole fits).
    pub fn alloc(&self, size: u64) -> Option<u64> {
        if size == 0 {
            return None;
        }
        let mut holes = self.holes.lock().unwrap();
        let (&hole_base, &hole_len) = holes.iter().find(|&(_, &len)| len >= size)?;
        holes.remove(&hole_base);
        let rem = hole_len - size;
        if rem > 0 {
            holes.insert(hole_base + size, rem);
        }
        Some(hole_base)
    }

    /// Free `[base, base + size)` and coalesce with adjacent left/right holes.
    pub fn free(&self, base: u64, size: u64) {
        if size == 0 {
            return;
        }
        let mut holes = self.holes.lock().unwrap();
        let mut new_base = base;
        let mut new_len = size;

        // Coalesce with preceding hole if contiguous.
        if let Some((&prev_base, &prev_len)) = holes.range(..base).next_back() {
            if prev_base.saturating_add(prev_len) == base {
                holes.remove(&prev_base);
                new_base = prev_base;
                new_len = new_len.saturating_add(prev_len);
            }
        }

        // Coalesce with following hole if contiguous.
        let end = new_base.saturating_add(new_len);
        if let Some(&next_len) = holes.get(&end) {
            holes.remove(&end);
            new_len = new_len.saturating_add(next_len);
        }

        holes.insert(new_base, new_len);
    }

    /// Number of disjoint free holes currently tracked.
    pub fn hole_count(&self) -> usize {
        self.holes.lock().unwrap().len()
    }

    /// Allocates `size` bytes aligned to `align` (power of two), splitting
    /// any leading alignment gap and trailing remainder into separate `BTreeMap`
    /// holes under the physical lock (M9).
    pub fn alloc_aligned(&self, size: u64, align: u64) -> Option<u64> {
        if size == 0 || !align.is_power_of_two() {
            return None;
        }
        let mut holes = self.holes.lock().unwrap();
        let mut chosen: Option<(u64, u64, u64)> = None;
        for (&hole_base, &hole_len) in holes.iter() {
            let aligned = (hole_base.checked_add(align - 1)?) & !(align - 1);
            let lead = aligned.saturating_sub(hole_base);
            if lead.checked_add(size).is_some_and(|need| need <= hole_len) {
                chosen = Some((hole_base, hole_len, aligned));
                break;
            }
        }
        let (hole_base, hole_len, aligned) = chosen?;
        holes.remove(&hole_base);
        let lead = aligned - hole_base;
        if lead > 0 {
            holes.insert(hole_base, lead);
        }
        let tail_start = aligned + size;
        let hole_end = hole_base + hole_len;
        if tail_start < hole_end {
            holes.insert(tail_start, hole_end - tail_start);
        }
        Some(aligned)
    }

    /// Executes an `xmem` arrange operation serialized under the physical hole lock (M9).
    pub fn arrange_serialized<R>(&self, f: impl FnOnce(&mut BTreeMap<u64, u64>) -> R) -> R {
        let mut holes = self.holes.lock().unwrap();
        f(&mut holes)
    }
}

/// Memory-pressure-aware idle CPU snapshot return policy (M9): returns idle
/// CPU snapshot buffers to the OS sooner when free physical RAM is low.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdleCpuSnapshotPolicy {
    pub normal_idle_secs: u64,
    pub mild_idle_secs: u64,
    pub critical_idle_secs: u64,
}

impl Default for IdleCpuSnapshotPolicy {
    fn default() -> Self {
        Self {
            normal_idle_secs: 60,
            mild_idle_secs: 15,
            critical_idle_secs: 3,
        }
    }
}

impl IdleCpuSnapshotPolicy {
    pub const fn should_release_snapshot(&self, idle_secs: u64, free_ram_gib: u64) -> bool {
        let threshold = if free_ram_gib < 2 {
            self.critical_idle_secs
        } else if free_ram_gib < 6 {
            self.mild_idle_secs
        } else {
            self.normal_idle_secs
        };
        idle_secs >= threshold
    }
}

/// Returns whether `STRATA_SOFT_PAGES` GPU software page-table backing is enabled.
pub fn soft_pages_enabled() -> bool {
    crate::envx::var("STRATA_SOFT_PAGES")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Protection state for a software-backed GPU page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftPageProtect {
    NoAccess,
    ReadOnly,
    ReadWrite,
    GpuOnly,
}

/// A single entry in [`SoftPageTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoftPageEntry {
    pub pfn: u64,
    pub backing_page: usize,
    pub protect: SoftPageProtect,
    pub dirty: bool,
}

/// Full GPU software page-table backing (`STRATA_SOFT_PAGES`).
///
/// Maps guest virtual pages (`va / PAGE_SIZE`) to physical page IDs and a
/// contiguous host backing buffer managed by [`PhysicalHoleAllocator`], with
/// coalesced streaming reads/writes and dirty-page tracking for GPU upload sync.
pub struct SoftPageTable {
    page_size: usize,
    backing: Vec<u8>,
    holes: PhysicalHoleAllocator,
    entries: BTreeMap<usize, SoftPageEntry>,
    fault_count: u64,
}

impl SoftPageTable {
    /// Creates a software page table with `backing_pages` slots of `PAGE_SIZE` bytes.
    pub fn new(backing_pages: usize) -> Self {
        let total_bytes = backing_pages.saturating_mul(PAGE_SIZE);
        Self {
            page_size: PAGE_SIZE,
            backing: vec![0u8; total_bytes],
            holes: PhysicalHoleAllocator::new(0, backing_pages as u64),
            entries: BTreeMap::new(),
            fault_count: 0,
        }
    }

    /// Maps `pfns` starting at virtual address `va_base` (must be page-aligned).
    /// Returns the number of pages successfully mapped.
    pub fn map_pages(&mut self, va_base: u64, pfns: &[u64], protect: SoftPageProtect) -> usize {
        let start_vpage = (va_base as usize) / self.page_size;
        let mut mapped = 0usize;
        for (i, &pfn) in pfns.iter().enumerate() {
            let vpage = start_vpage + i;
            if let Some(prev) = self.entries.remove(&vpage) {
                self.holes.free(prev.backing_page as u64, 1);
            }
            let Some(slot) = self.holes.alloc(1) else {
                break;
            };
            let bpage = slot as usize;
            let start = bpage * self.page_size;
            self.backing[start..start + self.page_size].fill(0);
            self.entries.insert(
                vpage,
                SoftPageEntry {
                    pfn,
                    backing_page: bpage,
                    protect,
                    dirty: false,
                },
            );
            mapped += 1;
        }
        mapped
    }

    /// Unmaps `page_count` virtual pages starting at `va_base` and returns
    /// their backing slots to the hole allocator.
    pub fn unmap_range(&mut self, va_base: u64, page_count: usize) -> usize {
        let start_vpage = (va_base as usize) / self.page_size;
        let mut unmapped = 0usize;
        for i in 0..page_count {
            if let Some(entry) = self.entries.remove(&(start_vpage + i)) {
                self.holes.free(entry.backing_page as u64, 1);
                unmapped += 1;
            }
        }
        unmapped
    }

    /// Translates a guest virtual address to `(pfn, backing_byte_offset)`.
    pub fn translate(&self, va: u64) -> Option<(u64, usize)> {
        let vpage = (va as usize) / self.page_size;
        let offset = (va as usize) % self.page_size;
        let entry = self.entries.get(&vpage)?;
        Some((entry.pfn, entry.backing_page * self.page_size + offset))
    }

    /// Reads bytes from guest virtual memory into `dst`, zero-filling unmapped
    /// pages and counting faults on `NoAccess` pages.
    pub fn read(&mut self, va: u64, dst: &mut [u8]) -> usize {
        let mut page_map = BTreeMap::new();
        let start_vpage = (va as usize) / self.page_size;
        let end_vpage = ((va as usize)
            .saturating_add(dst.len())
            .saturating_add(self.page_size - 1))
            / self.page_size;
        for vp in start_vpage..end_vpage {
            if let Some(e) = self.entries.get(&vp) {
                if e.protect == SoftPageProtect::NoAccess {
                    self.fault_count += 1;
                } else {
                    page_map.insert(vp, e.backing_page);
                }
            }
        }
        read_write_run(&mut self.backing, &page_map, va as usize, dst, false)
    }

    /// Writes `src` into guest virtual memory, marking written writable pages dirty.
    pub fn write(&mut self, va: u64, src: &[u8]) -> usize {
        let mut page_map = BTreeMap::new();
        let start_vpage = (va as usize) / self.page_size;
        let end_vpage = ((va as usize)
            .saturating_add(src.len())
            .saturating_add(self.page_size - 1))
            / self.page_size;
        for vp in start_vpage..end_vpage {
            if let Some(e) = self.entries.get_mut(&vp) {
                if e.protect == SoftPageProtect::ReadWrite {
                    e.dirty = true;
                    page_map.insert(vp, e.backing_page);
                } else {
                    self.fault_count += 1;
                }
            }
        }
        let mut copy = src.to_vec();
        read_write_run(&mut self.backing, &page_map, va as usize, &mut copy, true)
    }

    /// Returns sorted virtual page indices currently marked dirty.
    pub fn dirty_pages(&self) -> Vec<usize> {
        self.entries
            .iter()
            .filter_map(|(&vp, e)| e.dirty.then_some(vp))
            .collect()
    }

    /// Clears all dirty bits after GPU upload synchronization.
    pub fn clear_dirty(&mut self) {
        for e in self.entries.values_mut() {
            e.dirty = false;
        }
    }

    pub fn mapped_pages(&self) -> usize {
        self.entries.len()
    }

    pub fn backing_bytes(&self) -> usize {
        self.backing.len()
    }

    pub fn fault_count(&self) -> u64 {
        self.fault_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesces_consecutive_page_runs() {
        assert_eq!(
            coalesce_page_runs(&[10, 11, 12, 20, 21, 30]),
            vec![(10, 3), (20, 2), (30, 1)]
        );
        assert!(coalesce_page_runs(&[]).is_empty());
    }

    #[test]
    fn read_write_run_streams_across_coalesced_and_disjoint_pages() {
        let mut backing = vec![0u8; PAGE_SIZE * 4];
        let mut map = BTreeMap::new();
        map.insert(0, 1); // vpage 0 -> bpage 1
        map.insert(1, 2); // vpage 1 -> bpage 2 (contiguous with vpage 0!)
        map.insert(2, 0); // vpage 2 -> bpage 0 (disjoint)

        let mut src = vec![0u8; PAGE_SIZE * 2 + 128];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let written = read_write_run(&mut backing, &map, 64, &mut src, true);
        assert_eq!(written, src.len());

        let mut dst = vec![0u8; src.len()];
        let read = read_write_run(&mut backing, &map, 64, &mut dst, false);
        assert_eq!(read, src.len());
        assert_eq!(dst, src);

        // Zero-length guard
        let mut empty = [];
        assert_eq!(read_write_run(&mut backing, &map, 0, &mut empty, false), 0);
    }

    #[test]
    fn physical_hole_allocator_splits_and_coalesces() {
        let alloc = PhysicalHoleAllocator::new(0x10000, 0x4000);
        assert_eq!(alloc.alloc(0), None);
        let a = alloc.alloc(0x1000).unwrap();
        let b = alloc.alloc(0x1000).unwrap();
        let c = alloc.alloc(0x2000).unwrap();
        assert_eq!((a, b, c), (0x10000, 0x11000, 0x12000));
        assert_eq!(alloc.hole_count(), 0);

        alloc.free(a, 0x1000);
        alloc.free(c, 0x2000);
        assert_eq!(alloc.hole_count(), 2);

        // Freeing middle block coalesces all three back into 1 hole
        alloc.free(b, 0x1000);
        assert_eq!(alloc.hole_count(), 1);
        assert_eq!(alloc.alloc(0x4000), Some(0x10000));
    }

    #[test]
    fn aligned_hole_alloc_splits_lead_and_tail_and_snapshot_policy_adapts() {
        let alloc = PhysicalHoleAllocator::new(0x1000, 0x10000);
        // 0x1000 is not 0x4000-aligned -> allocates at 0x4000, leaving lead [0x1000..0x4000)
        // and tail [0x6000..0x11000).
        let base = alloc.alloc_aligned(0x2000, 0x4000).expect("aligned alloc");
        assert_eq!(base, 0x4000);
        assert_eq!(alloc.hole_count(), 2);

        let total_free = alloc.arrange_serialized(|holes| holes.values().copied().sum::<u64>());
        assert_eq!(total_free, 0x10000 - 0x2000);

        let pol = IdleCpuSnapshotPolicy::default();
        assert!(!pol.should_release_snapshot(10, 12));
        assert!(pol.should_release_snapshot(60, 12));
        assert!(pol.should_release_snapshot(15, 4));
        assert!(pol.should_release_snapshot(3, 1));
    }

    #[test]
    fn soft_page_table_maps_reads_writes_tracks_dirty_and_unmaps() {
        let mut spt = SoftPageTable::new(8);
        assert_eq!(spt.backing_bytes(), 8 * PAGE_SIZE);
        let base = 0x20000u64;
        assert_eq!(
            spt.map_pages(base, &[10, 11], SoftPageProtect::ReadWrite),
            2
        );
        assert_eq!(spt.mapped_pages(), 2);
        assert!(spt.translate(base + 128).is_some());

        let payload = vec![0xA5u8; PAGE_SIZE + 64];
        spt.write(base + 32, &payload);
        assert_eq!(spt.dirty_pages().len(), 2);

        let mut out = vec![0u8; payload.len()];
        spt.read(base + 32, &mut out);
        assert_eq!(out, payload);

        spt.clear_dirty();
        assert!(spt.dirty_pages().is_empty());

        assert_eq!(spt.unmap_range(base, 2), 2);
        assert_eq!(spt.mapped_pages(), 0);
        assert!(spt.translate(base).is_none());
    }
}
