//! Small optimal-tiled `VkImage` suballocator (Item 10).
//!
//! Pools non-dedicated images `<= 8 MiB` into 8–16 MiB device-memory pages with
//! 8 size classes per power of two (`<= 12.5%` internal padding) and deferred
//! retirement slot reuse to prevent driver mapping exhaustion (~16k streamed images).

use std::collections::{HashMap, VecDeque};

/// Maximum image allocation eligible for suballocation (8 MiB).
pub const MAX_POOLED_IMAGE_BYTES: u64 = 8 * 1024 * 1024;

/// Formats that must stay isolated from alias-pool sharing.
#[inline]
pub const fn alias_pool_isolated(format: ash::vk::Format) -> bool {
    matches!(format, ash::vk::Format::B10G11R11_UFLOAT_PACK32)
}
/// Default backing page size (16 MiB).
pub const DEFAULT_PAGE_BYTES: u64 = 16 * 1024 * 1024;
/// Minimum suballocation quantum (4 KiB).
pub const MIN_SLOT_BYTES: u64 = 4 * 1024;
/// Maximum texture size eligible for 4 KiB small-texture sub-placement (`STRATA_POOL_SMALL`).
pub const SMALL_TEXTURE_4K_THRESHOLD_BYTES: u64 = 64 * 1024;

/// Configuration for 4 KiB small-texture sub-placement (`STRATA_POOL_SMALL`, 4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolSmallConfig {
    pub enabled: bool,
    pub max_small_bytes: u64,
}

impl Default for PoolSmallConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_small_bytes: SMALL_TEXTURE_4K_THRESHOLD_BYTES,
        }
    }
}

impl PoolSmallConfig {
    pub fn parse_from<F>(get: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut cfg = Self::default();
        if let Some(v) = get("STRATA_POOL_SMALL") {
            let t = v.trim();
            cfg.enabled = t != "0" && !t.eq_ignore_ascii_case("false");
        }
        cfg
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }

    /// Returns the effective alignment for a texture of `size` bytes:
    /// 4 KiB when `STRATA_POOL_SMALL` is enabled and `size <= max_small_bytes`,
    /// otherwise the caller's `default_alignment`.
    pub const fn effective_alignment(&self, size: u64, default_alignment: u64) -> u64 {
        if self.enabled && size > 0 && size <= self.max_small_bytes {
            MIN_SLOT_BYTES
        } else {
            default_alignment
        }
    }
}

/// Computes the 8-classes-per-power-of-two size class (`<= 12.5%` padding).
pub fn size_class_bytes(size: u64) -> u64 {
    let clamped = size.max(MIN_SLOT_BYTES);
    let log2 = 63 - clamped.leading_zeros();
    let base = 1u64 << log2;
    let step = (base >> 3).max(MIN_SLOT_BYTES);
    let rem = clamped.saturating_sub(base);
    let bucket = rem.div_ceil(step);
    base + bucket * step
}

/// Handle to a suballocated image slot inside a pooled `VkDeviceMemory` page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PooledImageSlot {
    pub page_id: u32,
    pub offset: u64,
    pub size: u64,
    pub memory_type_index: u32,
}

#[derive(Debug)]
struct Page {
    id: u32,
    memory_type_index: u32,
    capacity: u64,
    cursor: u64,
    free_by_class: HashMap<u64, Vec<u64>>,
    live_slots: HashMap<u64, u64>,
    live_allocations: u32,
}

/// Planned live texture evacuation from a sparse page being emptied into a fuller page (M3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DefragMove {
    pub from: PooledImageSlot,
    pub to: PooledImageSlot,
}

/// Live texture pool defragmentation & empty-page trim policy (`STRATA_POOL_MOVE`, M3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolDefragConfig {
    pub enabled: bool,
    /// Maximum bytes to evacuate per defrag step (e.g. 16 MiB/s budget).
    pub budget_bytes_per_step: u64,
    /// Maximum empty pages to retain as spare before trimming excess back to Vulkan.
    pub max_spare_empty_pages: usize,
}

impl Default for PoolDefragConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            budget_bytes_per_step: 16 * 1024 * 1024,
            max_spare_empty_pages: 1,
        }
    }
}

impl PoolDefragConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = crate::envx::var("STRATA_POOL_MOVE") {
            cfg.enabled = v != "0" && !v.eq_ignore_ascii_case("false");
        }
        cfg
    }
}

/// Pure-policy suballocator for small optimal-tiled `VkImage`s.
#[derive(Debug, Default)]
pub struct SmallImageSuballocator {
    next_page_id: u32,
    pages: Vec<Page>,
    deferred_retire: VecDeque<(u64, PooledImageSlot)>,
    vram_full: bool,
    pub cross_class_reuses: u64,
}

/// Outcome of a pooled small-image allocation attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolAllocOutcome {
    /// Placed into an existing or newly opened pool page.
    Placed(PooledImageSlot),
    /// Image size is not eligible for the small-image suballocator.
    NotPooled,
    /// Pool is at capacity under no-grow / VRAM-full mode; caller should defer
    /// rather than falling back to a dedicated `vkAllocateMemory` storm.
    Deferred,
}

impl SmallImageSuballocator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables or disables VRAM-full mode, which allows cross-class hole reuse
    /// from larger retired size classes before opening a new backing page.
    pub fn set_vram_full(&mut self, full: bool) {
        self.vram_full = full;
    }

    pub fn is_vram_full(&self) -> bool {
        self.vram_full
    }

    /// Returns `true` if an image of `size` bytes should use the pool rather than dedicated memory.
    pub const fn eligible(size: u64) -> bool {
        size > 0 && size <= MAX_POOLED_IMAGE_BYTES
    }

    /// Attempts to allocate from existing pool pages only (no new `VkDeviceMemory`
    /// page allocation). Returns [`PoolAllocOutcome::Deferred`] if no hole or
    /// existing page space fits.
    pub fn try_allocate_existing_only(
        &mut self,
        size: u64,
        alignment: u64,
        memory_type_index: u32,
    ) -> PoolAllocOutcome {
        self.try_allocate_outcome(size, alignment, memory_type_index, false)
    }

    /// Allocates a slot with explicit control over whether a new 16 MiB backing
    /// page may be opened when existing pages are full.
    pub fn try_allocate_outcome(
        &mut self,
        size: u64,
        alignment: u64,
        memory_type_index: u32,
        allow_grow: bool,
    ) -> PoolAllocOutcome {
        if !Self::eligible(size) {
            return PoolAllocOutcome::NotPooled;
        }
        let class_size = size_class_bytes(size).max(alignment);
        let align = alignment.max(1);

        // 1. Try free list in an existing page of the same memory type.
        for page in &mut self.pages {
            if page.memory_type_index != memory_type_index {
                continue;
            }
            if let Some(list) = page.free_by_class.get_mut(&class_size) {
                if let Some(pos) = list.iter().position(|&off| off % align == 0) {
                    let offset = list.swap_remove(pos);
                    page.live_allocations += 1;
                    page.live_slots.insert(offset, class_size);
                    return PoolAllocOutcome::Placed(PooledImageSlot {
                        page_id: page.id,
                        offset,
                        size: class_size,
                        memory_type_index,
                    });
                }
            }
        }

        // 1b. Under VRAM-full or no-grow pressure, reuse the smallest larger free
        // hole across size classes in an existing page before bumping.
        if self.vram_full || !allow_grow {
            let mut best: Option<(usize, u64, usize)> = None;
            for (p_idx, page) in self.pages.iter().enumerate() {
                if page.memory_type_index != memory_type_index {
                    continue;
                }
                for (&hole_class, list) in &page.free_by_class {
                    if hole_class <= class_size {
                        continue;
                    }
                    if let Some(pos) = list.iter().position(|&off| off % align == 0) {
                        if best.is_none_or(|(_, best_class, _)| hole_class < best_class) {
                            best = Some((p_idx, hole_class, pos));
                        }
                    }
                }
            }
            if let Some((p_idx, hole_class, pos)) = best {
                let page = &mut self.pages[p_idx];
                let offset = page
                    .free_by_class
                    .get_mut(&hole_class)
                    .unwrap()
                    .swap_remove(pos);
                page.live_allocations += 1;
                page.live_slots.insert(offset, hole_class);
                self.cross_class_reuses += 1;
                return PoolAllocOutcome::Placed(PooledImageSlot {
                    page_id: page.id,
                    offset,
                    size: hole_class,
                    memory_type_index,
                });
            }
        }

        // 2. Bump-allocate in an existing page with room.
        for page in &mut self.pages {
            if page.memory_type_index != memory_type_index {
                continue;
            }
            let aligned = page.cursor.next_multiple_of(align);
            if aligned + class_size <= page.capacity {
                page.cursor = aligned + class_size;
                page.live_allocations += 1;
                page.live_slots.insert(aligned, class_size);
                return PoolAllocOutcome::Placed(PooledImageSlot {
                    page_id: page.id,
                    offset: aligned,
                    size: class_size,
                    memory_type_index,
                });
            }
        }

        if !allow_grow || self.vram_full {
            return PoolAllocOutcome::Deferred;
        }

        PoolAllocOutcome::Placed(self.open_new_page_slot(class_size, memory_type_index))
    }

    fn open_new_page_slot(&mut self, class_size: u64, memory_type_index: u32) -> PooledImageSlot {
        let id = self.next_page_id;
        self.next_page_id += 1;
        let capacity = DEFAULT_PAGE_BYTES.max(class_size);
        let mut live_slots = HashMap::new();
        live_slots.insert(0, class_size);
        let page = Page {
            id,
            memory_type_index,
            capacity,
            cursor: class_size,
            free_by_class: HashMap::new(),
            live_slots,
            live_allocations: 1,
        };
        self.pages.push(page);
        PooledImageSlot {
            page_id: id,
            offset: 0,
            size: class_size,
            memory_type_index,
        }
    }

    /// Allocates a slot for an image of `size` bytes with `alignment` on `memory_type_index`.
    pub fn allocate(
        &mut self,
        size: u64,
        alignment: u64,
        memory_type_index: u32,
    ) -> PooledImageSlot {
        match self.try_allocate_outcome(size, alignment, memory_type_index, true) {
            PoolAllocOutcome::Placed(slot) => slot,
            PoolAllocOutcome::NotPooled | PoolAllocOutcome::Deferred => {
                let class_size = size_class_bytes(size).max(alignment);
                self.open_new_page_slot(class_size, memory_type_index)
            }
        }
    }

    /// Defers retirement of `slot` until GPU fence `retire_fence` completes.
    pub fn retire(&mut self, retire_fence: u64, slot: PooledImageSlot) {
        self.deferred_retire.push_back((retire_fence, slot));
    }

    /// Reclaims all retired slots whose fence `<= completed_fence`.
    pub fn collect(&mut self, completed_fence: u64) -> usize {
        let mut reclaimed = 0usize;
        while let Some(&(fence, _)) = self.deferred_retire.front() {
            if fence > completed_fence {
                break;
            }
            let (_, slot) = self.deferred_retire.pop_front().unwrap();
            if let Some(page) = self.pages.iter_mut().find(|p| p.id == slot.page_id) {
                page.live_allocations = page.live_allocations.saturating_sub(1);
                page.live_slots.remove(&slot.offset);
                page.free_by_class
                    .entry(slot.size)
                    .or_default()
                    .push(slot.offset);
                reclaimed += 1;
            }
        }
        reclaimed
    }

    /// Plans live texture evacuations (`STRATA_POOL_MOVE`, M3) out of the sparsest
    /// non-empty page(s) into fuller pages of the same `memory_type_index`, bounded
    /// by `budget_bytes`. The caller copies each `from -> to` on the GPU and then
    /// retires `from` at the copy's completion fence.
    pub fn plan_defrag_moves(&mut self, budget_bytes: u64) -> Vec<DefragMove> {
        if budget_bytes == 0 || self.pages.len() < 2 {
            return Vec::new();
        }
        let mut moves = Vec::new();
        let mut moved_bytes = 0u64;

        // Sort candidate source pages by fewest live bytes first (sparsest first),
        // breaking ties by higher page_id so newer pages empty into older pages.
        let mut page_order: Vec<(usize, u64, u32)> = self
            .pages
            .iter()
            .enumerate()
            .filter(|(_, p)| p.live_allocations > 0)
            .map(|(i, p)| (i, p.live_slots.values().copied().sum::<u64>(), p.id))
            .collect();
        page_order.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.cmp(&a.2)));

        let mut dst_pages = std::collections::HashSet::new();
        let mut src_pages = std::collections::HashSet::new();

        for (src_idx, _, src_id) in page_order {
            if moved_bytes >= budget_bytes || dst_pages.contains(&src_id) {
                continue;
            }
            let mem_type = self.pages[src_idx].memory_type_index;
            let slots: Vec<(u64, u64)> = self.pages[src_idx]
                .live_slots
                .iter()
                .map(|(&off, &sz)| (off, sz))
                .collect();

            for (off, sz) in slots {
                if moved_bytes.saturating_add(sz) > budget_bytes {
                    continue;
                }
                // Find a different, fuller page of the same memory type with room
                // that is not itself being evacuated in this pass.
                let dst_slot = self.allocate_in_other_page(src_id, &src_pages, sz, mem_type);
                if let Some(to) = dst_slot {
                    let from = PooledImageSlot {
                        page_id: src_id,
                        offset: off,
                        size: sz,
                        memory_type_index: mem_type,
                    };
                    src_pages.insert(src_id);
                    dst_pages.insert(to.page_id);
                    moves.push(DefragMove { from, to });
                    moved_bytes = moved_bytes.saturating_add(sz);
                }
            }
        }
        moves
    }

    fn allocate_in_other_page(
        &mut self,
        exclude_page_id: u32,
        evacuating_pages: &std::collections::HashSet<u32>,
        class_size: u64,
        memory_type_index: u32,
    ) -> Option<PooledImageSlot> {
        for page in &mut self.pages {
            if page.id == exclude_page_id
                || evacuating_pages.contains(&page.id)
                || page.memory_type_index != memory_type_index
            {
                continue;
            }
            if let Some(list) = page.free_by_class.get_mut(&class_size)
                && let Some(offset) = list.pop()
            {
                page.live_allocations += 1;
                page.live_slots.insert(offset, class_size);
                return Some(PooledImageSlot {
                    page_id: page.id,
                    offset,
                    size: class_size,
                    memory_type_index,
                });
            }
            if page.cursor.saturating_add(class_size) <= page.capacity {
                let offset = page.cursor;
                page.cursor += class_size;
                page.live_allocations += 1;
                page.live_slots.insert(offset, class_size);
                return Some(PooledImageSlot {
                    page_id: page.id,
                    offset,
                    size: class_size,
                    memory_type_index,
                });
            }
        }
        None
    }

    /// Trims excess empty pages (`live_allocations == 0` and no pending deferred
    /// retires referencing them) beyond `max_spare_empty`, returning their `page_id`s
    /// so the caller can free the underlying `VkDeviceMemory` (M3).
    pub fn trim_empty_pages(&mut self, max_spare_empty: usize) -> Vec<u32> {
        let mut kept_empty = 0usize;
        let mut trimmed = Vec::new();
        let deferred = &self.deferred_retire;
        self.pages.retain(|page| {
            let has_pending = deferred.iter().any(|(_, s)| s.page_id == page.id);
            if page.live_allocations == 0 && !has_pending {
                if kept_empty < max_spare_empty {
                    kept_empty += 1;
                    true
                } else {
                    trimmed.push(page.id);
                    false
                }
            } else {
                true
            }
        });
        trimmed
    }

    pub fn page_count(&self) -> usize {
        self.pages.len()
    }
}

// ============================================================================
// #6: Best-Fit Texture Pool Allocator (`STRATA_POOL_TIGHTEST=1` / `STRATA_POOL_TIGHTEST=1`)
// #7: Zero-Pinned Pool A Whole-Section Heaps & VRAM-Full Pool-Hole Reuse
// ============================================================================

/// Whether tightest-fit (best-fit) texture pool allocation is enabled.
pub fn pool_tightest_enabled_from<F>(get: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    get("STRATA_POOL_TIGHTEST").is_some_and(|v| v.trim() == "1")
}

/// A free hole inside a texture pool heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolHole {
    pub heap_id: u32,
    pub offset: u64,
    pub size: u64,
    pub pinned: bool,
}

/// Best-fit texture pool allocator with zero-pinned Pool A whole-section heaps
/// and VRAM-full hole reuse (reduces 1.1–1.9 GB stranded hole fragmentation).
#[derive(Debug, Default)]
pub struct BestFitTexturePool {
    pub tightest: bool,
    pub vram_full: bool,
    /// Pool A whole-section heaps (zero-pinned so OS/driver can page under pressure).
    pool_a_heaps: Vec<(u32, u64)>,
    next_heap_id: u32,
    holes: Vec<PoolHole>,
    pub hole_reuses_under_vram_full: u64,
}

impl BestFitTexturePool {
    pub fn new(tightest: bool) -> Self {
        Self {
            tightest,
            ..Default::default()
        }
    }

    /// Registers a zero-pinned Pool A whole-section heap of `section_bytes`.
    pub fn add_pool_a_section(&mut self, section_bytes: u64) -> u32 {
        let id = self.next_heap_id;
        self.next_heap_id += 1;
        self.pool_a_heaps.push((id, section_bytes));
        self.holes.push(PoolHole {
            heap_id: id,
            offset: 0,
            size: section_bytes,
            pinned: false,
        });
        id
    }

    /// Returns the number of zero-pinned Pool A whole-section heaps.
    pub fn pool_a_section_count(&self) -> usize {
        self.pool_a_heaps.len()
    }

    /// Pack non-overlapping transient render targets / depth / UAVs into
    /// aliased physical-page intervals (`ALIAS_TARGETS`).
    pub fn pack_transient_aliases(
        &self,
        aliaser: &mut crate::alias_rt::TransientTargetAliaser,
        targets: &[crate::alias_rt::TransientTargetLifetime],
    ) -> Vec<crate::alias_rt::AliasedPlacement> {
        aliaser.pack(targets)
    }

    /// Releases a previously allocated range back into the free hole list,
    /// coalescing adjacent holes in the same heap.
    pub fn free_hole(&mut self, heap_id: u32, offset: u64, size: u64) {
        self.holes.push(PoolHole {
            heap_id,
            offset,
            size,
            pinned: false,
        });
        self.holes.sort_by_key(|h| (h.heap_id, h.offset));
        let mut merged: Vec<PoolHole> = Vec::with_capacity(self.holes.len());
        for hole in self.holes.drain(..) {
            if let Some(last) = merged.last_mut()
                && last.heap_id == hole.heap_id
                && last.offset + last.size == hole.offset
            {
                last.size += hole.size;
            } else {
                merged.push(hole);
            }
        }
        self.holes = merged;
    }

    /// Allocates `size` aligned to `align`.
    /// - When `tightest` is enabled, picks the smallest hole `>= aligned_size` (best-fit).
    /// - Otherwise picks the first fitting hole (first-fit).
    /// - When `vram_full` is set, tracks hole reuses without growing new heaps.
    pub fn allocate(&mut self, size: u64, align: u64) -> Option<(u32, u64, u64)> {
        let align = align.max(1);
        let mut best_idx: Option<usize> = None;
        let mut best_waste = u64::MAX;

        for (idx, hole) in self.holes.iter().enumerate() {
            let aligned_off = (hole.offset + align - 1) & !(align - 1);
            let pad = aligned_off.saturating_sub(hole.offset);
            let needed = pad.saturating_add(size);
            if hole.size >= needed {
                let waste = hole.size - needed;
                if self.tightest {
                    if waste < best_waste {
                        best_waste = waste;
                        best_idx = Some(idx);
                    }
                } else {
                    best_idx = Some(idx);
                    break;
                }
            }
        }

        let idx = best_idx?;
        let hole = self.holes.remove(idx);
        let aligned_off = (hole.offset + align - 1) & !(align - 1);
        let pad = aligned_off - hole.offset;
        let tail_off = aligned_off + size;
        let tail_size = hole.size - pad - size;
        if pad > 0 {
            self.holes.push(PoolHole {
                heap_id: hole.heap_id,
                offset: hole.offset,
                size: pad,
                pinned: false,
            });
        }
        if tail_size > 0 {
            self.holes.push(PoolHole {
                heap_id: hole.heap_id,
                offset: tail_off,
                size: tail_size,
                pinned: false,
            });
        }
        if self.vram_full {
            self.hole_reuses_under_vram_full += 1;
        }
        Some((hole.heap_id, aligned_off, size))
    }
}

#[cfg(test)]
mod best_fit_tests {
    use super::*;

    #[test]
    fn tightest_fit_picks_smallest_hole_and_pool_a_reuses_under_vram_full() {
        let mut pool = BestFitTexturePool::new(true);
        let h0 = pool.add_pool_a_section(1024 * 1024);
        assert_eq!(pool.pool_a_section_count(), 1);
        let (_, o0, _) = pool.allocate(512 * 1024, 4096).unwrap();
        let (_, _o1, _) = pool.allocate(384 * 1024, 4096).unwrap();
        let (_, o2, _) = pool.allocate(128 * 1024, 4096).unwrap();

        // Free two non-adjacent holes: 512 KiB at o0 and 128 KiB at o2.
        pool.free_hole(h0, o0, 512 * 1024);
        pool.free_hole(h0, o2, 128 * 1024);

        // Tightest-fit should pick the 128 KiB hole at o2 for a 96 KiB request,
        // leaving the 512 KiB hole intact.
        pool.vram_full = true;
        let (_, chosen, _) = pool.allocate(96 * 1024, 4096).unwrap();
        assert_eq!(chosen, o2);
        assert_eq!(pool.hole_reuses_under_vram_full, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes_stay_within_12_5_percent_padding() {
        for &sz in &[4096u64, 5000, 65537, 131_073, 1_000_000, 7_500_000] {
            let cls = size_class_bytes(sz);
            assert!(cls >= sz);
            assert!(cls <= sz + sz / 8 + MIN_SLOT_BYTES);
        }
    }

    #[test]
    fn suballocator_reuses_retired_slots_after_fence() {
        let mut pool = SmallImageSuballocator::new();
        let a = pool.allocate(64 * 1024, 4096, 0);
        let b = pool.allocate(64 * 1024, 4096, 0);
        assert_eq!(pool.page_count(), 1);
        assert_ne!(a.offset, b.offset);
        pool.retire(10, a);
        assert_eq!(pool.collect(9), 0);
        assert_eq!(pool.collect(10), 1);
        let c = pool.allocate(64 * 1024, 4096, 0);
        assert_eq!(c.offset, a.offset);
    }

    #[test]
    fn vram_full_reuses_cross_class_hole() {
        let mut pool = SmallImageSuballocator::new();
        let big = pool.allocate(256 * 1024, 4096, 0);
        pool.retire(1, big);
        assert_eq!(pool.collect(1), 1);

        pool.set_vram_full(true);
        let small = pool.allocate(64 * 1024, 4096, 0);
        assert_eq!(small.offset, big.offset);
        assert_eq!(small.size, big.size);
        assert_eq!(pool.cross_class_reuses, 1);
    }

    #[test]
    fn defrag_evacuates_sparse_page_and_trim_removes_excess_empty_pages() {
        let mut pool = SmallImageSuballocator::new();
        // Fill page 0 with two 8 MiB slots, then open page 1 with one 8 MiB slot.
        let a = pool.allocate(8 * 1024 * 1024, 4096, 0);
        let b = pool.allocate(8 * 1024 * 1024, 4096, 0);
        let c = pool.allocate(8 * 1024 * 1024, 4096, 0);
        assert_eq!(pool.page_count(), 2);
        assert_eq!(a.page_id, 0);
        assert_eq!(b.page_id, 0);
        assert_eq!(c.page_id, 1);

        // Retire `b` on page 0 so page 0 has an 8 MiB free hole.
        pool.retire(1, b);
        assert_eq!(pool.collect(1), 1);

        // Defrag should plan moving `c` from page 1 into page 0 (within 16 MiB budget).
        let moves = pool.plan_defrag_moves(16 * 1024 * 1024);
        assert_eq!(moves.len(), 1);
        assert_eq!(moves[0].from.page_id, 1);
        assert_eq!(moves[0].to.page_id, 0);

        // Retire old `c` slot after copy completes, collect, then trim empty pages keeping 0 spares.
        pool.retire(2, moves[0].from);
        assert_eq!(pool.collect(2), 1);
        let trimmed = pool.trim_empty_pages(0);
        assert_eq!(trimmed, vec![1]);
        assert_eq!(pool.page_count(), 1);
    }
}

// ============================================================================
// Item 16: Pooled Texture Hole Credit in `room()` + Sparse-vs-Dense Heap Draining
// Item 29: `from_env()` wiring `pool_tightest_enabled_from`
// ============================================================================

impl BestFitTexturePool {
    /// Constructs a `BestFitTexturePool` reading `STRATA_POOL_TIGHTEST`.
    pub fn from_env() -> Self {
        Self::new(pool_tightest_enabled_from(|k| crate::envx::var(k).ok()))
    }

    /// Total bytes available in reusable pooled texture holes across all heaps.
    pub fn reusable_hole_bytes(&self) -> u64 {
        self.holes.iter().map(|h| h.size).sum()
    }

    /// Computes effective available VRAM room, crediting reusable pooled texture holes
    /// so `room()` does not falsely report OOM when pool holes can satisfy allocations.
    pub fn room(&self, vram_budget_bytes: u64, vram_used_bytes: u64) -> u64 {
        vram_budget_bytes
            .saturating_sub(vram_used_bytes)
            .saturating_add(self.reusable_hole_bytes())
    }

    /// Drains sparse pooled heaps first while protecting dense heaps whose occupancy
    /// ratio meets or exceeds `dense_threshold_ratio` (e.g. `0.5`).
    /// Returns `(drained_heap_ids, reclaimed_bytes)`.
    pub fn drain_sparse_heaps_first(
        &mut self,
        target_reclaim_bytes: u64,
        dense_threshold_ratio: f32,
    ) -> (Vec<u32>, u64) {
        let mut candidates: Vec<(u32, u64, f32)> = self
            .pool_a_heaps
            .iter()
            .map(|&(heap_id, total_bytes)| {
                let free_bytes: u64 = self
                    .holes
                    .iter()
                    .filter(|h| h.heap_id == heap_id)
                    .map(|h| h.size)
                    .sum();
                let used = total_bytes.saturating_sub(free_bytes);
                let density = if total_bytes == 0 {
                    1.0
                } else {
                    used as f32 / total_bytes as f32
                };
                (heap_id, total_bytes, density)
            })
            .filter(|&(_, _, density)| density < dense_threshold_ratio)
            .collect();
        // Sparsest heaps drained first.
        candidates.sort_by(|a, b| a.2.total_cmp(&b.2));

        let mut drained = Vec::new();
        let mut reclaimed = 0u64;
        for (heap_id, total_bytes, _) in candidates {
            if reclaimed >= target_reclaim_bytes {
                break;
            }
            drained.push(heap_id);
            reclaimed = reclaimed.saturating_add(total_bytes);
        }
        if !drained.is_empty() {
            self.pool_a_heaps.retain(|(id, _)| !drained.contains(id));
            self.holes.retain(|h| !drained.contains(&h.heap_id));
        }
        (drained, reclaimed)
    }
}

#[cfg(test)]
mod pool_room_and_sparse_drain_tests {
    use super::*;

    #[test]
    fn room_credits_reusable_holes_and_drains_sparse_heaps_first() {
        let mut pool = BestFitTexturePool::new(true);
        let h_sparse = pool.add_pool_a_section(1024);
        let h_dense = pool.add_pool_a_section(1024);
        // Simulate h_dense being 75% used (only 256 bytes free).
        pool.holes.retain(|h| h.heap_id != h_dense);
        pool.holes.push(PoolHole {
            heap_id: h_dense,
            offset: 768,
            size: 256,
            pinned: false,
        });

        assert_eq!(pool.reusable_hole_bytes(), 1024 + 256);
        assert_eq!(pool.room(2048, 2048), 1280);

        let (drained, reclaimed) = pool.drain_sparse_heaps_first(1024, 0.5);
        assert_eq!(drained, vec![h_sparse]);
        assert_eq!(reclaimed, 1024);
        assert_eq!(pool.pool_a_section_count(), 1);
    }

    #[test]
    fn pool_small_4k_subplacement_config() {
        let on = PoolSmallConfig::parse_from(|k| (k == "STRATA_POOL_SMALL").then(|| "1".into()));
        assert_eq!(on.effective_alignment(16 * 1024, 64 * 1024), 4 * 1024);
        assert_eq!(on.effective_alignment(128 * 1024, 64 * 1024), 64 * 1024);

        let off = PoolSmallConfig::parse_from(|k| (k == "STRATA_POOL_SMALL").then(|| "0".into()));
        assert_eq!(off.effective_alignment(16 * 1024, 64 * 1024), 64 * 1024);
    }
}
