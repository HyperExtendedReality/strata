//! Full GPU Software Page-Table Backing (`STRATA_SOFT_PAGES`).
//!
//! Provides a 64 KiB software page table mapping guest GPU virtual addresses to
//! host backing allocations, with contiguous run coalescing, dirty-page tracking,
//! cold-page eviction, fault resolution, and per-address-range locking via
//! [`crate::rangelock::RangeLockTable`].

use std::collections::BTreeMap;

use crate::rangelock::RangeLockTable;

/// GPU software page size (64 KiB, matching Xbox Series X / Vulkan sparse tile granularity).
pub const SOFT_PAGE_SIZE: u64 = 64 * 1024;
/// Bit shift for [`SOFT_PAGE_SIZE`] (`1 << 16`).
pub const SOFT_PAGE_SHIFT: u32 = 16;

/// Residency state of a single 64 KiB software page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftPageState {
    Resident {
        backing_id: u64,
        backing_offset: u64,
    },
    Evicted {
        last_backing_id: u64,
    },
}

/// Entry in [`SoftPageTable`] for one 64 KiB virtual page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoftPageEntry {
    pub state: SoftPageState,
    pub dirty: bool,
    pub pinned: bool,
    pub generation: u64,
    pub last_touch_frame: u64,
}

/// A coalesced contiguous run of mapped virtual pages pointing to contiguous
/// offsets within the same backing allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoftPageRun {
    pub va: u64,
    pub backing_id: u64,
    pub backing_offset: u64,
    pub size_bytes: u64,
}

/// Software GPU virtual-to-backing page table (`STRATA_SOFT_PAGES`).
#[derive(Debug)]
pub struct SoftPageTable {
    pub enabled: bool,
    pages: BTreeMap<u64, SoftPageEntry>,
    generation: u64,
    total_mapped_bytes: u64,
    fault_count: u64,
    coalesced_runs: u64,
}

impl Default for SoftPageTable {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_SOFT_PAGES")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self::new(enabled)
    }
}

impl SoftPageTable {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            pages: BTreeMap::new(),
            generation: 0,
            total_mapped_bytes: 0,
            fault_count: 0,
            coalesced_runs: 0,
        }
    }

    #[inline]
    pub const fn page_index(va: u64) -> u64 {
        va >> SOFT_PAGE_SHIFT
    }

    #[inline]
    pub const fn page_offset(va: u64) -> u64 {
        va & (SOFT_PAGE_SIZE - 1)
    }

    pub fn total_mapped_bytes(&self) -> u64 {
        self.total_mapped_bytes
    }

    pub fn mapped_page_count(&self) -> usize {
        self.pages
            .values()
            .filter(|e| matches!(e.state, SoftPageState::Resident { .. }))
            .count()
    }

    /// Counts resident mapped bytes across `[start_va, end_va)` even when the
    /// first and/or last pages of the streaming texture range are uncommitted (`4.4`).
    pub fn mapped_bytes_in_range(&self, start_va: u64, end_va: u64) -> u64 {
        if end_va <= start_va {
            return 0;
        }
        let first_page = Self::page_index(start_va);
        let last_page = Self::page_index(end_va - 1);
        let mut bytes = 0u64;
        for (&page_idx, entry) in self.pages.range(first_page..=last_page) {
            if !matches!(entry.state, SoftPageState::Resident { .. }) {
                continue;
            }
            let p_start = page_idx << SOFT_PAGE_SHIFT;
            let p_end = p_start.saturating_add(SOFT_PAGE_SIZE);
            let ov_start = p_start.max(start_va);
            let ov_end = p_end.min(end_va);
            bytes = bytes.saturating_add(ov_end.saturating_sub(ov_start));
        }
        bytes
    }

    /// Returns coalesced resident byte subranges `(start, end)` within `[start_va, end_va)`,
    /// handling uncommitted endpoint pages cleanly (`4.4`).
    pub fn resident_subranges_in_range(&self, start_va: u64, end_va: u64) -> Vec<(u64, u64)> {
        if end_va <= start_va {
            return Vec::new();
        }
        let first_page = Self::page_index(start_va);
        let last_page = Self::page_index(end_va - 1);
        let mut out: Vec<(u64, u64)> = Vec::new();
        for (&page_idx, entry) in self.pages.range(first_page..=last_page) {
            if !matches!(entry.state, SoftPageState::Resident { .. }) {
                continue;
            }
            let p_start = (page_idx << SOFT_PAGE_SHIFT).max(start_va);
            let p_end = ((page_idx << SOFT_PAGE_SHIFT).saturating_add(SOFT_PAGE_SIZE)).min(end_va);
            if p_end <= p_start {
                continue;
            }
            if let Some(last) = out.last_mut()
                && last.1 == p_start
            {
                last.1 = p_end;
            } else {
                out.push((p_start, p_end));
            }
        }
        out
    }

    pub fn fault_count(&self) -> u64 {
        self.fault_count
    }

    pub fn coalesced_runs(&self) -> u64 {
        self.coalesced_runs
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Maps `[va, va + size)` to `[backing_offset, backing_offset + size)` on `backing_id`.
    /// Returns the number of 64 KiB pages mapped.
    pub fn map_range(
        &mut self,
        va: u64,
        size: u64,
        backing_id: u64,
        backing_offset: u64,
        frame: u64,
    ) -> usize {
        if !self.enabled || size == 0 {
            return 0;
        }
        let start_page = Self::page_index(va);
        let end_page = Self::page_index(va.saturating_add(size.saturating_sub(1)));
        let base_off = backing_offset & !(SOFT_PAGE_SIZE - 1);
        self.generation = self.generation.saturating_add(1);
        let page_gen = self.generation;

        let mut count = 0usize;
        for (i, page) in (start_page..=end_page).enumerate() {
            let off = base_off.saturating_add((i as u64) * SOFT_PAGE_SIZE);
            let prev = self.pages.insert(
                page,
                SoftPageEntry {
                    state: SoftPageState::Resident {
                        backing_id,
                        backing_offset: off,
                    },
                    dirty: false,
                    pinned: false,
                    generation: page_gen,
                    last_touch_frame: frame,
                },
            );
            if !matches!(prev.map(|p| p.state), Some(SoftPageState::Resident { .. })) {
                self.total_mapped_bytes = self.total_mapped_bytes.saturating_add(SOFT_PAGE_SIZE);
            }
            count += 1;
        }
        count
    }

    /// Unmaps `[va, va + size)`. Returns the number of previously resident pages removed.
    pub fn unmap_range(&mut self, va: u64, size: u64) -> usize {
        if !self.enabled || size == 0 {
            return 0;
        }
        let start_page = Self::page_index(va);
        let end_page = Self::page_index(va.saturating_add(size.saturating_sub(1)));
        self.generation = self.generation.saturating_add(1);

        let mut removed = 0usize;
        for page in start_page..=end_page {
            if let Some(prev) = self.pages.remove(&page)
                && matches!(prev.state, SoftPageState::Resident { .. })
            {
                self.total_mapped_bytes = self.total_mapped_bytes.saturating_sub(SOFT_PAGE_SIZE);
                removed += 1;
            }
        }
        removed
    }

    /// Translates a guest GPU VA to `(backing_id, backing_offset)`.
    pub fn translate(&self, va: u64) -> Option<(u64, u64)> {
        if !self.enabled {
            return None;
        }
        let page = Self::page_index(va);
        let off = Self::page_offset(va);
        match self.pages.get(&page)?.state {
            SoftPageState::Resident {
                backing_id,
                backing_offset,
            } => Some((backing_id, backing_offset.saturating_add(off))),
            SoftPageState::Evicted { .. } => None,
        }
    }

    /// Coalesces `[va, va + size)` into contiguous `(backing_id, backing_offset, size_bytes)` runs.
    pub fn coalesce_runs(&mut self, va: u64, size: u64) -> Vec<SoftPageRun> {
        if !self.enabled || size == 0 {
            return Vec::new();
        }
        let start_page = Self::page_index(va);
        let end_page = Self::page_index(va.saturating_add(size.saturating_sub(1)));
        let mut runs: Vec<SoftPageRun> = Vec::new();

        for page in start_page..=end_page {
            let Some(entry) = self.pages.get(&page) else {
                continue;
            };
            let SoftPageState::Resident {
                backing_id,
                backing_offset,
            } = entry.state
            else {
                continue;
            };
            let page_va = page << SOFT_PAGE_SHIFT;
            if let Some(last) = runs.last_mut()
                && last.backing_id == backing_id
                && last.va.saturating_add(last.size_bytes) == page_va
                && last.backing_offset.saturating_add(last.size_bytes) == backing_offset
            {
                last.size_bytes = last.size_bytes.saturating_add(SOFT_PAGE_SIZE);
                continue;
            }
            runs.push(SoftPageRun {
                va: page_va,
                backing_id,
                backing_offset,
                size_bytes: SOFT_PAGE_SIZE,
            });
        }
        self.coalesced_runs = self.coalesced_runs.saturating_add(runs.len() as u64);
        runs
    }

    /// Marks resident pages overlapping `[va, va + size)` as dirty and updates `last_touch_frame`.
    pub fn mark_dirty_range(&mut self, va: u64, size: u64, frame: u64) -> usize {
        if !self.enabled || size == 0 {
            return 0;
        }
        let start_page = Self::page_index(va);
        let end_page = Self::page_index(va.saturating_add(size.saturating_sub(1)));
        let mut marked = 0usize;
        for page in start_page..=end_page {
            if let Some(entry) = self.pages.get_mut(&page)
                && matches!(entry.state, SoftPageState::Resident { .. })
            {
                entry.dirty = true;
                entry.last_touch_frame = frame;
                marked += 1;
            }
        }
        marked
    }

    /// Drains all dirty resident pages into coalesced [`SoftPageRun`]s and clears their dirty bit.
    pub fn drain_dirty_runs(&mut self) -> Vec<SoftPageRun> {
        let mut runs: Vec<SoftPageRun> = Vec::new();
        for (&page, entry) in self.pages.iter_mut() {
            if !entry.dirty {
                continue;
            }
            entry.dirty = false;
            let SoftPageState::Resident {
                backing_id,
                backing_offset,
            } = entry.state
            else {
                continue;
            };
            let page_va = page << SOFT_PAGE_SHIFT;
            if let Some(last) = runs.last_mut()
                && last.backing_id == backing_id
                && last.va.saturating_add(last.size_bytes) == page_va
                && last.backing_offset.saturating_add(last.size_bytes) == backing_offset
            {
                last.size_bytes = last.size_bytes.saturating_add(SOFT_PAGE_SIZE);
                continue;
            }
            runs.push(SoftPageRun {
                va: page_va,
                backing_id,
                backing_offset,
                size_bytes: SOFT_PAGE_SIZE,
            });
        }
        runs
    }

    /// Pins or unpins pages in `[va, va + size)` so cold eviction skips them.
    pub fn set_pinned(&mut self, va: u64, size: u64, pinned: bool) {
        if !self.enabled || size == 0 {
            return;
        }
        let start_page = Self::page_index(va);
        let end_page = Self::page_index(va.saturating_add(size.saturating_sub(1)));
        for page in start_page..=end_page {
            if let Some(entry) = self.pages.get_mut(&page) {
                entry.pinned = pinned;
            }
        }
    }

    /// Evicts up to `max_pages` unpinned resident pages that have been idle for
    /// at least `min_idle_frames`. Returns the evicted page-aligned virtual addresses.
    pub fn evict_cold_pages(
        &mut self,
        current_frame: u64,
        min_idle_frames: u64,
        max_pages: usize,
    ) -> Vec<u64> {
        if !self.enabled || max_pages == 0 {
            return Vec::new();
        }
        let mut candidates: Vec<(u64, u64)> = self
            .pages
            .iter()
            .filter_map(|(&page, e)| {
                if !e.pinned
                    && matches!(e.state, SoftPageState::Resident { .. })
                    && current_frame.saturating_sub(e.last_touch_frame) >= min_idle_frames
                {
                    Some((e.last_touch_frame, page))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_unstable();

        let mut evicted_vas = Vec::new();
        for (_, page) in candidates.into_iter().take(max_pages) {
            if let Some(entry) = self.pages.get_mut(&page)
                && let SoftPageState::Resident { backing_id, .. } = entry.state
            {
                entry.state = SoftPageState::Evicted {
                    last_backing_id: backing_id,
                };
                entry.dirty = false;
                self.total_mapped_bytes = self.total_mapped_bytes.saturating_sub(SOFT_PAGE_SIZE);
                evicted_vas.push(page << SOFT_PAGE_SHIFT);
            }
        }
        evicted_vas
    }

    /// Resolves a page fault at `va` by binding it to `(backing_id, backing_offset)`.
    /// Returns `true` if the page transitioned from unmapped/evicted to resident.
    pub fn resolve_fault(
        &mut self,
        va: u64,
        backing_id: u64,
        backing_offset: u64,
        frame: u64,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        let page = Self::page_index(va);
        let aligned_off = backing_offset & !(SOFT_PAGE_SIZE - 1);
        let was_resident = self
            .pages
            .get(&page)
            .is_some_and(|e| matches!(e.state, SoftPageState::Resident { .. }));
        if was_resident {
            return false;
        }
        self.generation = self.generation.saturating_add(1);
        self.fault_count = self.fault_count.saturating_add(1);
        self.pages.insert(
            page,
            SoftPageEntry {
                state: SoftPageState::Resident {
                    backing_id,
                    backing_offset: aligned_off,
                },
                dirty: true,
                pinned: false,
                generation: self.generation,
                last_touch_frame: frame,
            },
        );
        self.total_mapped_bytes = self.total_mapped_bytes.saturating_add(SOFT_PAGE_SIZE);
        true
    }

    /// Translates `va` while holding the striped per-address-range read lock in `locks`.
    pub fn translate_locked(&self, locks: &RangeLockTable, va: u64) -> Option<(u64, u64)> {
        let _guard = locks.read_va(va);
        self.translate(va)
    }

    /// Maps `[va, va + size)` while holding the striped per-address-range write lock for `va`.
    pub fn map_range_locked(
        &mut self,
        locks: &RangeLockTable,
        va: u64,
        size: u64,
        backing_id: u64,
        backing_offset: u64,
        frame: u64,
    ) -> usize {
        let _guard = locks.write_va(va);
        self.map_range(va, size, backing_id, backing_offset, frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_translates_and_coalesces_contiguous_runs() {
        let mut pt = SoftPageTable::new(true);
        let base_va = 0x1_0000_0000u64;
        assert_eq!(
            pt.map_range(base_va, 3 * SOFT_PAGE_SIZE, 7, 0x20_0000, 1),
            3
        );
        assert_eq!(pt.total_mapped_bytes(), 3 * SOFT_PAGE_SIZE);
        assert_eq!(pt.translate(base_va + 0x1234), Some((7, 0x20_1234)));

        let runs = pt.coalesce_runs(base_va, 3 * SOFT_PAGE_SIZE);
        assert_eq!(
            runs,
            vec![SoftPageRun {
                va: base_va,
                backing_id: 7,
                backing_offset: 0x20_0000,
                size_bytes: 3 * SOFT_PAGE_SIZE,
            }]
        );
    }

    #[test]
    fn dirty_drain_eviction_and_fault_resolution() {
        let mut pt = SoftPageTable::new(true);
        let locks = RangeLockTable::new(true);
        let base_va = 0x2_0000_0000u64;
        pt.map_range_locked(&locks, base_va, 4 * SOFT_PAGE_SIZE, 11, 0, 10);
        pt.set_pinned(base_va, SOFT_PAGE_SIZE, true);

        assert_eq!(pt.mark_dirty_range(base_va, 2 * SOFT_PAGE_SIZE, 12), 2);
        let dirty = pt.drain_dirty_runs();
        assert_eq!(dirty.len(), 1);
        assert_eq!(dirty[0].size_bytes, 2 * SOFT_PAGE_SIZE);
        assert!(pt.drain_dirty_runs().is_empty());

        // Evict cold unpinned pages (page 0 is pinned, pages 2 & 3 last touched at frame 10).
        let evicted = pt.evict_cold_pages(20, 8, 2);
        assert_eq!(evicted.len(), 2);
        assert!(pt.translate_locked(&locks, evicted[0]).is_none());

        // Resolve fault on the first evicted page.
        assert!(pt.resolve_fault(evicted[0], 11, 0x80_0000, 21));
        assert_eq!(pt.fault_count(), 1);
        assert_eq!(pt.translate(evicted[0]), Some((11, 0x80_0000)));
    }

    #[test]
    fn mapped_bytes_counts_interior_pages_across_unmapped_endpoints() {
        let mut pt = SoftPageTable::new(true);
        // Map only pages 1 and 2 inside a 4-page [0, 4*64KiB) texture range
        pt.map_range(SOFT_PAGE_SIZE, 2 * SOFT_PAGE_SIZE, 1, 0, 1);
        assert_eq!(
            pt.mapped_bytes_in_range(0, 4 * SOFT_PAGE_SIZE),
            2 * SOFT_PAGE_SIZE
        );
        assert_eq!(
            pt.resident_subranges_in_range(0, 4 * SOFT_PAGE_SIZE),
            vec![(SOFT_PAGE_SIZE, 3 * SOFT_PAGE_SIZE)]
        );
    }
}
