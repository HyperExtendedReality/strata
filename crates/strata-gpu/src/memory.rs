//! Console Virtual Address -> Host 64-bit BDA (`VkDeviceAddress`) mapper
//! and per-page epoch hazard tracker for pipelined async submissions.

use std::collections::BTreeMap;

static SPACE_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Changes with every region and view: what a kept look-up is good for.
pub fn space_gen() -> u64 {
    SPACE_GEN.load(std::sync::atomic::Ordering::Acquire)
}

fn space_moved() {
    SPACE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackingKind {
    /// Tier 0: Direct-mapped ReBAR VRAM (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`).
    RebarDirect,
    /// Tier 1: Zero-copy host memory (`VK_EXT_external_memory_host`).
    ZeroCopyHost,
    /// Tier 2: GPU-resident VRAM mirror (updated via async copy queue / dirty hash).
    VramMirror,
}

#[derive(Debug, Clone, Copy)]
pub struct MemoryRegion {
    pub console_base: u64,
    pub size: u64,
    pub host_bda: u64,
    pub kind: BackingKind,
    pub last_gpu_write_epoch: u64,
}

/// Error returned when registering a memory region that is invalid or overlaps
/// an existing registered range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryRegisterError {
    ZeroSize,
    AddressOverflow,
    OverlapsExisting {
        existing_base: u64,
        existing_size: u64,
    },
}

/// Maps contiguous console memory ranges to real 64-bit Vulkan BDA addresses,
/// and tracks aliased virtual views sharing the same physical console page.
///
/// Live contracts (used by `uma.rs` and `strata-hle` `xmem_phys.rs`):
/// - Registered ranges never overlap. [`Self::try_register`] rejects overlap;
///   [`Self::register`] retires every overlapping range first, together with
///   the physical views no surviving range covers, so a reused address never
///   inherits an old range's aliases.
/// - [`Self::remove_region`] takes the exact registered base. Any other
///   address is a no-op and returns `false`.
/// - Physical-view operations take any address inside a [`Self::PAGE_SIZE`]
///   page and act on the whole page. A virtual page maps at most one physical
///   page at a time.
///
/// Non-production: the write-epoch hazard methods ([`Self::mark_gpu_write`],
/// [`Self::cpu_read_hazard_epoch`], [`Self::retire_completed_epochs`]) have no
/// production caller. Live GPU submissions wait on their fence before
/// returning, so no GPU write is outstanding when control returns to the
/// guest and there is nothing for these epochs to order. They remain a tested
/// bookkeeping model for a future pipelined submission path, which must call
/// them (and wait on the returned epoch) before relying on them.
#[derive(Debug, Default)]
pub struct AddressSpace {
    regions: BTreeMap<u64, MemoryRegion>,
    /// Physical console page number -> all mapped virtual addresses aliasing that page.
    phys_views: BTreeMap<u64, Vec<u64>>,
    /// Virtual page address -> physical page, for rebinding and range retirement.
    virtual_pages: BTreeMap<u64, u64>,
    /// Per-physical-page GPU write epoch for alias-aware hazard tracking.
    phys_page_epochs: BTreeMap<u64, u64>,
}

impl AddressSpace {
    /// Console virtual page size used for alias hazard tracking (64 KiB).
    pub const PAGE_SIZE: u64 = 64 * 1024;

    pub fn new() -> Self {
        Self::default()
    }

    /// Strict registration that rejects zero-size, overflowing, or overlapping ranges.
    pub fn try_register(&mut self, region: MemoryRegion) -> Result<(), MemoryRegisterError> {
        if region.size == 0 {
            return Err(MemoryRegisterError::ZeroSize);
        }
        let end = region
            .console_base
            .checked_add(region.size)
            .ok_or(MemoryRegisterError::AddressOverflow)?;

        if let Some((&prev_base, prev)) = self.regions.range(..=region.console_base).next_back() {
            let prev_end = prev_base.saturating_add(prev.size);
            if prev_end > region.console_base {
                return Err(MemoryRegisterError::OverlapsExisting {
                    existing_base: prev_base,
                    existing_size: prev.size,
                });
            }
        }
        if let Some((&next_base, next)) = self.regions.range(region.console_base..).next() {
            if next_base < end {
                return Err(MemoryRegisterError::OverlapsExisting {
                    existing_base: next_base,
                    existing_size: next.size,
                });
            }
        }

        space_moved();
        self.regions.insert(region.console_base, region);
        Ok(())
    }

    /// Register `region`, replacing any overlapping prior regions and cleaning up
    /// their stale physical-view mappings so address reuse cannot inherit old aliases.
    pub fn register(&mut self, region: MemoryRegion) {
        if region.size == 0 {
            return;
        }
        let Some(end) = region.console_base.checked_add(region.size) else {
            return;
        };
        let overlapping: Vec<u64> = self
            .regions
            .iter()
            .filter(|&(&base, reg)| {
                let reg_end = base.saturating_add(reg.size);
                base < end && reg_end > region.console_base
            })
            .map(|(&base, _)| base)
            .collect();
        for base in overlapping {
            self.remove_region(base);
        }
        space_moved();
        self.regions.insert(region.console_base, region);
    }

    /// Retire the translation before its Vulkan allocation can be destroyed,
    /// and clean up any physical-view mappings pointing into the retired range.
    /// Returns whether a range registered exactly at `console_base` existed.
    /// Pending physical write epochs are kept until retired by completion.
    pub fn remove_region(&mut self, console_base: u64) -> bool {
        let Some(removed) = self.regions.remove(&console_base) else {
            return false;
        };
        space_moved();
        let end = console_base.saturating_add(removed.size);
        let first_page = console_base & !(Self::PAGE_SIZE - 1);
        let retired: Vec<_> = self
            .virtual_pages
            .range(first_page..end)
            .filter_map(|(&view, _)| {
                let page_end = view.saturating_add(Self::PAGE_SIZE);
                // A page can contain multiple disjoint regions. Retain the view
                // while any surviving region still intersects it.
                let used = self
                    .regions
                    .range(..page_end)
                    .next_back()
                    .is_some_and(|(&base, region)| base.saturating_add(region.size) > view);
                (!used).then_some(view)
            })
            .collect();
        for view in retired {
            self.unmap_physical_view(view);
        }
        true
    }

    /// Record a virtual page mapping. Rebinding a virtual page replaces its old
    /// physical mapping; unmapping does not by itself complete pending writes.
    /// Any address within the virtual page identifies the same mapping.
    pub fn map_physical_view(&mut self, phys_page: u64, view_va: u64) {
        let view_va = view_va & !(Self::PAGE_SIZE - 1);
        if self.virtual_pages.get(&view_va) == Some(&phys_page) {
            return;
        }
        space_moved();
        self.unmap_physical_view(view_va);
        self.virtual_pages.insert(view_va, phys_page);
        self.phys_views.entry(phys_page).or_default().push(view_va);
    }

    /// Remove the virtual page containing `view_va` from its physical mapping.
    pub fn unmap_physical_view(&mut self, view_va: u64) -> bool {
        let view_va = view_va & !(Self::PAGE_SIZE - 1);
        let Some(phys_page) = self.virtual_pages.remove(&view_va) else {
            return false;
        };
        space_moved();
        let views = self
            .phys_views
            .get_mut(&phys_page)
            .expect("indexed physical views");
        views.retain(|&v| v != view_va);
        if views.is_empty() {
            self.phys_views.remove(&phys_page);
        }
        true
    }

    /// Remove every view inside `[va, va + len)`: the address range was
    /// released, so a write naming those physical pages must not land there.
    pub fn unmap_views_in(&mut self, va: u64, len: u64) -> usize {
        let end = va.saturating_add(len);
        let start = va & !(Self::PAGE_SIZE - 1);
        let gone: Vec<u64> = self
            .virtual_pages
            .range(start..end)
            .map(|(&v, _)| v)
            .collect();
        for v in &gone {
            self.unmap_physical_view(*v);
        }
        gone.len()
    }

    /// Remove the views of a released PFN. Outstanding write epochs still
    /// belong to GPU completion and are retained until explicitly retired.
    pub fn unmap_physical_page(&mut self, phys_page: u64) {
        space_moved();
        if let Some(views) = self.phys_views.remove(&phys_page) {
            for view in views {
                self.virtual_pages.remove(&view);
            }
        }
    }

    /// Forget physical write epochs only after the corresponding GPU work has
    /// completed. In particular, unmapping the last view is not a completion.
    pub fn retire_completed_epochs(&mut self, completed_epoch: u64) {
        self.phys_page_epochs
            .retain(|_, epoch| *epoch > completed_epoch);
    }

    /// Return every virtual address aliasing `phys_page` so guards apply to all views atomically.
    pub fn views_of_physical_page(&self, phys_page: u64) -> &[u64] {
        self.phys_views.get(&phys_page).map_or(&[], Vec::as_slice)
    }

    /// The physical page the virtual page containing `view_va` shows, if any.
    pub fn physical_page_at(&self, view_va: u64) -> Option<u64> {
        let view_va = view_va & !(Self::PAGE_SIZE - 1);
        self.virtual_pages.get(&view_va).copied()
    }

    /// Does the range contain a secondary mapping? Search only mapped pages,
    /// avoiding a UMA lookup for each 64 KiB of an unaliased texture.
    pub fn has_secondary_view(&self, va: u64, len: u64) -> bool {
        if len == 0 || self.virtual_pages.is_empty() {
            return false;
        }
        let page = va & !(Self::PAGE_SIZE - 1);
        self.virtual_pages
            .range(page..va.saturating_add(len))
            .any(|(&view, &pfn)| {
                self.views_of_physical_page(pfn)
                    .first()
                    .is_some_and(|&first| first != view)
            })
    }

    /// Expand `[va, va + len)` into the original range plus exact intra-page
    /// subranges for every other virtual view aliasing the same physical page(s).
    ///
    /// Used so streamed or CPU writes through one VA view invalidate placed
    /// textures cached under an aliased VA view without disturbing unrelated
    /// neighbors on the same 64 KiB page.
    pub fn aliased_subranges(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
        if len == 0 {
            return Vec::new();
        }
        let mut out = vec![(va, len)];
        if self.virtual_pages.is_empty() {
            return out;
        }
        let page_mask = Self::PAGE_SIZE - 1;
        let end = va.saturating_add(len);
        let mut cur = va;
        while cur < end {
            let page = cur & !page_mask;
            let off = cur - page;
            let page_end = page.saturating_add(Self::PAGE_SIZE);
            let chunk = end.min(page_end) - cur;
            if let Some(phys) = self.virtual_pages.get(&page).copied() {
                for &other_page in self.views_of_physical_page(phys) {
                    if other_page != page {
                        out.push((other_page.saturating_add(off), chunk));
                    }
                }
            }
            if page_end <= cur {
                break;
            }
            cur = page_end;
        }
        out
    }

    /// Translate a console GPU/UMA address to its host 64-bit `VkDeviceAddress`.
    pub fn translate(&self, console_va: u64) -> Option<u64> {
        let found = self
            .regions
            .range(..=console_va)
            .next_back()
            .and_then(|(&base, reg)| {
                let off = console_va - base;
                (off < reg.size)
                    .then(|| reg.host_bda.checked_add(off))
                    .flatten()
            });
        if found.is_none() {
            crate::pin_demand::missed(console_va);
        }
        found
    }

    /// Record that submission `epoch` may write to `console_va`, propagating
    /// the write epoch to all virtual views aliasing the same physical page.
    pub fn mark_gpu_write(&mut self, console_va: u64, epoch: u64) {
        if let Some((&base, reg)) = self.regions.range_mut(..=console_va).next_back() {
            if console_va - base < reg.size {
                reg.last_gpu_write_epoch = reg.last_gpu_write_epoch.max(epoch);
            }
        }
        let page_va = console_va & !(Self::PAGE_SIZE - 1);
        let mut aliased_vas = Vec::new();
        for (&phys_page, views) in &self.phys_views {
            if views
                .iter()
                .any(|&v| v == console_va || (v & !(Self::PAGE_SIZE - 1)) == page_va)
            {
                let entry = self.phys_page_epochs.entry(phys_page).or_insert(0);
                *entry = (*entry).max(epoch);
                aliased_vas.extend_from_slice(views);
            }
        }
        for alias_va in aliased_vas {
            // A physical view covers a whole page, and registered ranges may
            // start within that page. Record the epoch for every overlapping
            // range so unmapping the view cannot erase an outstanding hazard.
            let page_end = alias_va.saturating_add(Self::PAGE_SIZE);
            for (&base, reg) in self.regions.range_mut(..page_end) {
                if base.saturating_add(reg.size) > alias_va {
                    reg.last_gpu_write_epoch = reg.last_gpu_write_epoch.max(epoch);
                }
            }
        }
    }

    /// Returns the fence epoch the CPU must wait on before reading `console_va`
    /// (0 if no pending GPU write hazard exists), checking both the region and
    /// any aliased physical page.
    pub fn cpu_read_hazard_epoch(&self, console_va: u64, completed_epoch: u64) -> u64 {
        let mut hazard = 0u64;
        if let Some((&base, reg)) = self.regions.range(..=console_va).next_back() {
            if console_va - base < reg.size && reg.last_gpu_write_epoch > completed_epoch {
                hazard = hazard.max(reg.last_gpu_write_epoch);
            }
        }
        let page_va = console_va & !(Self::PAGE_SIZE - 1);
        for (&phys_page, views) in &self.phys_views {
            if views
                .iter()
                .any(|&v| v == console_va || (v & !(Self::PAGE_SIZE - 1)) == page_va)
            {
                if let Some(&page_epoch) = self.phys_page_epochs.get(&phys_page) {
                    if page_epoch > completed_epoch {
                        hazard = hazard.max(page_epoch);
                    }
                }
            }
        }
        hazard
    }
}

// ============================================================================
// 4.17 Wired Memory, Residency, Readback & VRAM Subsystem Coordinator
// ============================================================================

/// Wires `CopyStatTracker`, `HotPieceCardCompareTracker`,
/// `AdaptivePageMigrationBudget`, `ResidencyManager::evict_orphaned_placed_textures`,
/// `SystemRamTextureFallback`, and `plan_rebar_safe_bar_sweep` into one
/// cohesive runtime surface (`4.17`).
#[derive(Debug)]
pub struct MemorySubsystemRuntime {
    pub copy_stat: crate::copystat::CopyStatTracker,
    pub hot_piece_compare: crate::readback::HotPieceCardCompareTracker,
    pub page_migration_budget: crate::residency::AdaptivePageMigrationBudget,
    pub residency: crate::residency::ResidencyManager,
    pub sysram_fallback: crate::texture::SystemRamTextureFallback,
    pub eviction_policy: crate::vram::RoomWeightedEvictionPolicy,
}

impl MemorySubsystemRuntime {
    pub fn new(vram_budget_bytes: u64) -> Self {
        Self {
            copy_stat: crate::copystat::CopyStatTracker::default(),
            hot_piece_compare: crate::readback::HotPieceCardCompareTracker::new(
                crate::readback::CardCompareHotConfig::default(),
            ),
            page_migration_budget: crate::residency::AdaptivePageMigrationBudget::default(),
            residency: crate::residency::ResidencyManager::new(vram_budget_bytes),
            sysram_fallback: crate::texture::SystemRamTextureFallback::from_env(),
            eviction_policy: crate::vram::RoomWeightedEvictionPolicy::default(),
        }
    }

    pub fn record_copy_and_sift(
        &mut self,
        copy_bytes: u64,
        copy_us: u64,
        pages_scanned: u64,
        pages_dirty: u64,
        sift_us: u64,
    ) {
        self.copy_stat.record_copy(copy_bytes, copy_us);
        self.copy_stat
            .record_sift(pages_scanned, pages_dirty, sift_us);
    }

    pub fn should_defer_hot_card_compare(
        &mut self,
        va: u64,
        len: u64,
        submission_seq: u64,
    ) -> bool {
        self.hot_piece_compare.record_touch(va, len, submission_seq)
    }

    pub fn step_frame_residency(
        &mut self,
        frame: u64,
        migration_us: u64,
        present_interval_us: u64,
    ) -> (u64, Vec<u64>) {
        let budget = self
            .page_migration_budget
            .update(migration_us, present_interval_us);
        let evicted_orphans = self.residency.evict_orphaned_placed_textures(frame);
        (budget, evicted_orphans)
    }

    pub fn fallback_texture_to_sysram(&mut self, resource_id: u64, bytes: u64, frame: u64) -> bool {
        self.sysram_fallback
            .place_in_system_ram(resource_id, bytes, frame)
    }

    pub fn plan_bar_sweep(
        &self,
        entries: &[(u64, u64, u64, bool)],
        bar_budget_bytes: u64,
        current_frame: u64,
        min_idle_frames: u64,
    ) -> Vec<u64> {
        self.eviction_policy.plan_rebar_safe_bar_sweep(
            entries,
            bar_budget_bytes,
            current_frame,
            min_idle_frames,
        )
    }
}

#[cfg(test)]
mod memory_subsystem_wiring_tests {
    use super::*;

    #[test]
    fn memory_subsystem_runtime_wires_all_4_17_helpers() {
        let mut rt = MemorySubsystemRuntime::new(64 * 1024 * 1024);
        rt.record_copy_and_sift(4096, 100, 16, 4, 50);
        let frame_stat = rt.copy_stat.take_frame();
        assert_eq!(frame_stat.copy_bytes, 4096);
        assert_eq!(frame_stat.sift_pages_dirty, 4);

        assert!(!rt.should_defer_hot_card_compare(0x1000, 4096, 1));
        assert!(!rt.should_defer_hot_card_compare(0x1000, 4096, 2));
        assert!(rt.should_defer_hot_card_compare(0x1000, 4096, 3));

        rt.residency.register(7, 4 * 1024 * 1024, 1);
        rt.residency
            .orphan_tracker
            .mark_orphaned(7, 4 * 1024 * 1024, 10);
        let (budget, evicted) = rt.step_frame_residency(20, 500, 16_000);
        assert!(budget >= rt.page_migration_budget.min_budget_bytes);
        assert_eq!(evicted, vec![7]);

        assert!(rt.fallback_texture_to_sysram(99, 8 * 1024 * 1024, 20));
        let sweep = rt.plan_bar_sweep(
            &[(1, 60, 1, false), (2, 60, 2, true), (3, 60, 3, true)],
            100,
            20,
            5,
        );
        assert!(!sweep.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_console_va_to_host_bda_and_tracks_hazards() {
        let mut space = AddressSpace::new();
        space.register(MemoryRegion {
            console_base: 0x0000_0400_0000_0000,
            size: 16 * 1024 * 1024,
            host_bda: 0x0000_7F00_0000_0000,
            kind: BackingKind::ZeroCopyHost,
            last_gpu_write_epoch: 0,
        });

        assert_eq!(
            space.translate(0x0000_0400_0000_1234),
            Some(0x0000_7F00_0000_1234)
        );
        assert_eq!(space.translate(0x0000_0500_0000_0000), None);

        space.mark_gpu_write(0x0000_0400_0000_1234, 42);
        assert_eq!(space.cpu_read_hazard_epoch(0x0000_0400_0000_1234, 40), 42);
        assert_eq!(space.cpu_read_hazard_epoch(0x0000_0400_0000_1234, 42), 0);
    }
}

#[cfg(test)]
mod address_space_alias_hazard_tests {
    use super::*;

    #[test]
    fn unaligned_mapping_rebinds_and_unmaps_the_entire_virtual_page() {
        let mut space = AddressSpace::new();
        space.map_physical_view(7, 0x1000_1234);
        space.mark_gpu_write(0x1000_4321, 42);
        assert_eq!(space.views_of_physical_page(7), &[0x1000_0000]);

        space.map_physical_view(8, 0x1000_abcd);
        assert!(space.views_of_physical_page(7).is_empty());
        assert_eq!(space.cpu_read_hazard_epoch(0x1000_4321, 0), 0);
        assert!(space.unmap_physical_view(0x1000_ffff));
        assert!(space.views_of_physical_page(8).is_empty());
        assert!(!space.unmap_physical_view(0x1000_0001));

        space.map_physical_view(7, 0x2000_5678);
        assert_eq!(space.cpu_read_hazard_epoch(0x2000_9876, 41), 42);
        space.retire_completed_epochs(42);
        assert_eq!(space.cpu_read_hazard_epoch(0x2000_9876, 42), 0);
    }

    #[test]
    fn retiring_unaligned_regions_preserves_shared_page_until_last_region() {
        let mut space = AddressSpace::new();
        for base in [0x1000_1000, 0x1000_3000] {
            space
                .try_register(MemoryRegion {
                    console_base: base,
                    size: 0x1000,
                    host_bda: base,
                    kind: BackingKind::VramMirror,
                    last_gpu_write_epoch: 0,
                })
                .unwrap();
        }
        space.map_physical_view(7, 0x1000_1234);
        space.remove_region(0x1000_1000);
        assert_eq!(space.views_of_physical_page(7), &[0x1000_0000]);
        space.remove_region(0x1000_3000);
        assert!(space.views_of_physical_page(7).is_empty());
    }

    #[test]
    fn remapping_preserves_pending_physical_write_until_completion() {
        let mut space = AddressSpace::new();
        let va = 0x1000_0000;
        let other_va = 0x2000_0000;
        space.map_physical_view(7, va);
        space.mark_gpu_write(va, 42);
        space.map_physical_view(8, va);
        assert!(space.views_of_physical_page(7).is_empty());
        assert_eq!(space.cpu_read_hazard_epoch(va, 0), 0);
        space.map_physical_view(7, other_va);
        assert_eq!(space.cpu_read_hazard_epoch(other_va, 41), 42);
        space.unmap_physical_view(other_va);
        space.retire_completed_epochs(41);
        space.map_physical_view(7, other_va);
        assert_eq!(space.cpu_read_hazard_epoch(other_va, 41), 42);
        space.retire_completed_epochs(42);
        assert_eq!(space.cpu_read_hazard_epoch(other_va, 0), 0);
    }

    fn region(console_base: u64, size: u64) -> MemoryRegion {
        MemoryRegion {
            console_base,
            size,
            host_bda: console_base.wrapping_add(0xA000_0000),
            kind: BackingKind::VramMirror,
            last_gpu_write_epoch: 0,
        }
    }

    #[test]
    fn secondary_view_lookup_handles_partial_pages_and_removal() {
        let mut space = AddressSpace::new();
        space.map_physical_view(7, 0x10000);
        space.map_physical_view(7, 0x30000);
        assert!(!space.has_secondary_view(0x10001, 0x1ffff));
        assert!(space.has_secondary_view(0x2ffff, 2));
        assert!(space.has_secondary_view(0x30001, 1));
        assert!(!space.has_secondary_view(0x30001, 0));
        space.unmap_physical_view(0x10000);
        assert!(!space.has_secondary_view(0x30001, 1));
    }

    #[test]
    fn alias_write_marks_all_unaligned_ranges_in_page_before_unmap() {
        let mut space = AddressSpace::new();
        space.try_register(region(0x1000_1000, 0x1000)).unwrap();
        space.try_register(region(0x2000_1000, 0x1000)).unwrap();
        space.try_register(region(0x2000_4000, 0x1000)).unwrap();
        space.try_register(region(0x2001_1000, 0x1000)).unwrap();
        space.map_physical_view(7, 0x1000_1000);
        space.map_physical_view(7, 0x2000_1000);
        space.mark_gpu_write(0x1000_1000, 42);
        space.unmap_physical_view(0x2000_1000);
        assert_eq!(space.cpu_read_hazard_epoch(0x2000_1000, 41), 42);
        assert_eq!(space.cpu_read_hazard_epoch(0x2000_4000, 41), 42);
        assert_eq!(space.cpu_read_hazard_epoch(0x2001_1000, 41), 0);
        assert_eq!(space.cpu_read_hazard_epoch(0x2000_4000, 42), 0);
    }

    #[test]
    fn re_registration_replaces_overlaps_without_inheriting_aliases() {
        let mut space = AddressSpace::new();
        space.register(region(0x1000_0000, 0x2_0000));
        space.register(region(0x1002_0000, 0x1_0000));
        space.map_physical_view(7, 0x1000_0000);
        space.map_physical_view(8, 0x1002_0000);
        // Overlaps both earlier ranges: both retire, with their views.
        space.register(region(0x1001_0000, 0x2_0000));
        assert_eq!(space.translate(0x1000_0000), None);
        assert_eq!(
            space.translate(0x1001_0000),
            Some(0xA000_0000 + 0x1001_0000)
        );
        assert!(space.views_of_physical_page(7).is_empty());
        assert!(space.views_of_physical_page(8).is_empty());
        // The replacement range starts with no aliases.
        assert_eq!(space.cpu_read_hazard_epoch(0x1002_0000, 0), 0);
    }

    #[test]
    fn remove_region_requires_exact_base_and_keeps_pending_epochs() {
        let mut space = AddressSpace::new();
        space.try_register(region(0x2000_0000, 0x1_0000)).unwrap();
        space.map_physical_view(9, 0x2000_0000);
        space.mark_gpu_write(0x2000_0010, 5);
        assert!(!space.remove_region(0x2000_0010));
        assert_eq!(space.views_of_physical_page(9), &[0x2000_0000]);
        assert!(space.remove_region(0x2000_0000));
        assert!(!space.remove_region(0x2000_0000));
        assert!(space.views_of_physical_page(9).is_empty());
        // Reusing the physical page elsewhere still sees the pending write
        // until its epoch completes.
        space.try_register(region(0x3000_0000, 0x1_0000)).unwrap();
        space.map_physical_view(9, 0x3000_0000);
        assert_eq!(space.cpu_read_hazard_epoch(0x3000_0000, 4), 5);
        space.retire_completed_epochs(5);
        assert_eq!(space.cpu_read_hazard_epoch(0x3000_0000, 4), 0);
    }

    #[test]
    fn zero_sized_and_overflowing_registrations_are_rejected() {
        let mut space = AddressSpace::new();
        assert_eq!(
            space.try_register(region(0x1000, 0)),
            Err(MemoryRegisterError::ZeroSize)
        );
        assert_eq!(
            space.try_register(region(u64::MAX - 1, 4)),
            Err(MemoryRegisterError::AddressOverflow)
        );
        space.register(region(u64::MAX - 1, 4));
        assert_eq!(space.translate(u64::MAX - 1), None);
    }

    #[test]
    fn translation_handles_host_address_overflow() {
        let mut space = AddressSpace::new();
        space.register(MemoryRegion {
            console_base: 0x10000,
            size: 0x10000,
            host_bda: u64::MAX - 4,
            kind: BackingKind::VramMirror,
            last_gpu_write_epoch: 0,
        });
        assert_eq!(space.translate(0x10004), Some(u64::MAX));
        assert_eq!(space.translate(0x10005), None);
    }

    #[test]
    fn rejects_overlap_propagates_alias_write_epochs_and_cleans_views_on_remove() {
        let mut space = AddressSpace::new();
        let reg_a = MemoryRegion {
            console_base: 0x1000_0000,
            size: 0x2_0000,
            host_bda: 0xA000_0000,
            kind: BackingKind::VramMirror,
            last_gpu_write_epoch: 0,
        };
        let reg_b = MemoryRegion {
            console_base: 0x2000_0000,
            size: 0x2_0000,
            host_bda: 0xB000_0000,
            kind: BackingKind::VramMirror,
            last_gpu_write_epoch: 0,
        };
        space.try_register(reg_a).unwrap();
        space.try_register(reg_b).unwrap();

        // Overlapping range must be rejected by try_register.
        let overlap = MemoryRegion {
            console_base: 0x1001_0000,
            size: 0x1_0000,
            host_bda: 0xC000_0000,
            kind: BackingKind::VramMirror,
            last_gpu_write_epoch: 0,
        };
        assert!(matches!(
            space.try_register(overlap),
            Err(MemoryRegisterError::OverlapsExisting { .. })
        ));

        // Map both virtual regions to the same physical page 7.
        space.map_physical_view(7, 0x1000_0000);
        space.map_physical_view(7, 0x2000_0000);

        // GPU write through view A must create a CPU read hazard on aliased view B.
        space.mark_gpu_write(0x1000_0000, 42);
        assert_eq!(space.cpu_read_hazard_epoch(0x2000_0000, 41), 42);
        assert_eq!(space.cpu_read_hazard_epoch(0x2000_0000, 42), 0);

        // Removing region A must also clean up its physical view mapping.
        space.remove_region(0x1000_0000);
        assert_eq!(space.views_of_physical_page(7), &[0x2000_0000]);
    }
}

// ============================================================================
// 4.1 Coherent Set with Diff-Only & Narrow Block Tracking
// (`STRATA_POOL_COHERENT`, `STRATA_POOL_COHERENT_DIFF`, `STRATA_POOL_COHERENT_NARROW`)
// ============================================================================

/// Default block granularity (4 KiB) for narrow coherent-set CPU write tracking (`4.1`).
pub const COHERENT_NARROW_BLOCK_BYTES: usize = 4096;

/// Configuration for coherent pool CPU-to-mirror synchronization (`4.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoherentPoolConfig {
    /// Enable coherent-set tracking for shader-writable ranges (`STRATA_POOL_COHERENT`).
    pub coherent: bool,
    /// Push only changed dwords rather than full blocks (`STRATA_POOL_COHERENT_DIFF`).
    pub diff_only: bool,
    /// Restrict CPU compare to the narrow set of blocks with observed CPU writes (`STRATA_POOL_COHERENT_NARROW`).
    pub narrow_blocks: bool,
    /// Block size in bytes used for narrow tracking.
    pub block_bytes: usize,
}

impl Default for CoherentPoolConfig {
    fn default() -> Self {
        Self {
            coherent: true,
            diff_only: true,
            narrow_blocks: true,
            block_bytes: COHERENT_NARROW_BLOCK_BYTES,
        }
    }
}

impl CoherentPoolConfig {
    pub fn parse_from<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let flag = |primary: &str, fallback: &str, default: bool| -> bool {
            match get(primary).or_else(|| get(fallback)) {
                None => default,
                Some(v) => {
                    let t = v.trim();
                    t != "0" && !t.eq_ignore_ascii_case("false") && !t.eq_ignore_ascii_case("off")
                }
            }
        };
        Self {
            coherent: flag("STRATA_POOL_COHERENT", "STRATA_POOL_COHERENT", true),
            diff_only: flag(
                "STRATA_POOL_COHERENT_DIFF",
                "STRATA_POOL_COHERENT_DIFF",
                true,
            ),
            narrow_blocks: flag(
                "STRATA_POOL_COHERENT_NARROW",
                "STRATA_POOL_COHERENT_NARROW",
                true,
            ),
            block_bytes: COHERENT_NARROW_BLOCK_BYTES,
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }
}

/// Telemetry from a coherent-set CPU-to-mirror synchronization pass (`4.1`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CoherentSyncStats {
    pub blocks_scanned: usize,
    pub dwords_compared: usize,
    pub dwords_pushed: usize,
    pub bytes_pushed: usize,
}

/// Tracks title CPU writes over shader-writable ranges and synchronizes only
/// changed dwords over the narrow set of blocks where CPU writes were observed,
/// avoiding GPU copy-back (`4.1`).
#[derive(Debug, Clone)]
pub struct CoherentSetTracker {
    cfg: CoherentPoolConfig,
    /// Block indices (`byte_offset / block_bytes`) observed to have CPU writes.
    narrow_written_blocks: std::collections::BTreeSet<usize>,
}

impl CoherentSetTracker {
    pub fn new(cfg: CoherentPoolConfig) -> Self {
        Self {
            cfg,
            narrow_written_blocks: std::collections::BTreeSet::new(),
        }
    }

    pub fn from_env() -> Self {
        Self::new(CoherentPoolConfig::from_env())
    }

    pub fn config(&self) -> CoherentPoolConfig {
        self.cfg
    }

    /// Record a title CPU write covering `[byte_offset, byte_offset + len)`.
    pub fn note_cpu_write(&mut self, byte_offset: usize, len: usize) {
        if !self.cfg.coherent || len == 0 {
            return;
        }
        let block = self.cfg.block_bytes.max(4);
        let first = byte_offset / block;
        let last = byte_offset.saturating_add(len - 1) / block;
        for idx in first..=last {
            self.narrow_written_blocks.insert(idx);
        }
    }

    /// Number of narrow blocks currently tracked as CPU-written.
    pub fn narrow_block_count(&self) -> usize {
        self.narrow_written_blocks.len()
    }

    /// Synchronize `cpu_src` into `mirror_dst` according to `CoherentPoolConfig`.
    /// When `narrow_blocks` is enabled, only blocks in `narrow_written_blocks` are scanned.
    /// When `diff_only` is enabled, only dwords that differ from `mirror_dst` are written.
    pub fn sync_to_mirror(&self, cpu_src: &[u8], mirror_dst: &mut [u8]) -> CoherentSyncStats {
        let mut stats = CoherentSyncStats::default();
        if !self.cfg.coherent {
            return stats;
        }
        let len = cpu_src.len().min(mirror_dst.len());
        if len == 0 {
            return stats;
        }
        let block = self.cfg.block_bytes.max(4);
        let total_blocks = len.div_ceil(block);

        let sync_block = |blk_idx: usize, stats: &mut CoherentSyncStats, dst: &mut [u8]| {
            let start = blk_idx.saturating_mul(block);
            if start >= len {
                return;
            }
            let end = start.saturating_add(block).min(len);
            stats.blocks_scanned += 1;
            if !self.cfg.diff_only {
                dst[start..end].copy_from_slice(&cpu_src[start..end]);
                let bytes = end - start;
                stats.bytes_pushed += bytes;
                stats.dwords_pushed += bytes.div_ceil(4);
                return;
            }
            let mut off = start;
            while off + 4 <= end {
                stats.dwords_compared += 1;
                if cpu_src[off..off + 4] != dst[off..off + 4] {
                    dst[off..off + 4].copy_from_slice(&cpu_src[off..off + 4]);
                    stats.dwords_pushed += 1;
                    stats.bytes_pushed += 4;
                }
                off += 4;
            }
            if off < end && cpu_src[off..end] != dst[off..end] {
                dst[off..end].copy_from_slice(&cpu_src[off..end]);
                stats.bytes_pushed += end - off;
            }
        };

        if self.cfg.narrow_blocks {
            for &blk_idx in &self.narrow_written_blocks {
                sync_block(blk_idx, &mut stats, mirror_dst);
            }
        } else {
            for blk_idx in 0..total_blocks {
                sync_block(blk_idx, &mut stats, mirror_dst);
            }
        }
        stats
    }
}

#[cfg(test)]
mod coherent_pool_tests {
    use super::*;

    #[test]
    fn coherent_set_diff_only_and_narrow_blocks_push_only_changed_dwords() {
        let cfg = CoherentPoolConfig::parse_from(|k| match k {
            "STRATA_POOL_COHERENT" => Some("1".into()),
            "STRATA_POOL_COHERENT_DIFF" => Some("1".into()),
            "STRATA_POOL_COHERENT_NARROW" => Some("1".into()),
            _ => None,
        });
        assert!(cfg.coherent && cfg.diff_only && cfg.narrow_blocks);

        let mut tracker = CoherentSetTracker::new(cfg);
        let mut cpu = vec![0u8; 4 * COHERENT_NARROW_BLOCK_BYTES];
        let mut mirror = vec![0u8; 4 * COHERENT_NARROW_BLOCK_BYTES];

        // Mutate 1 dword in block 1 and record CPU write only for block 1.
        let off = COHERENT_NARROW_BLOCK_BYTES + 16;
        cpu[off..off + 4].copy_from_slice(&0xDEADBEEFu32.to_le_bytes());
        tracker.note_cpu_write(off, 4);
        // Unrecorded write in block 3 should be skipped in narrow mode.
        cpu[3 * COHERENT_NARROW_BLOCK_BYTES] = 0xAA;

        let stats = tracker.sync_to_mirror(&cpu, &mut mirror);
        assert_eq!(stats.blocks_scanned, 1);
        assert_eq!(stats.dwords_pushed, 1);
        assert_eq!(stats.bytes_pushed, 4);
        assert_eq!(&mirror[off..off + 4], &0xDEADBEEFu32.to_le_bytes());
        assert_eq!(mirror[3 * COHERENT_NARROW_BLOCK_BYTES], 0);
    }
}

// ============================================================================
// Tier -> Vulkan memory-type selection (pure; testable with fake heap tables)
// ============================================================================

use ash::vk;

/// Memory tiers of the 3-Tier Hybrid UMA, as seen by memory-type selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTier {
    /// Tier 0: `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (ReBAR / SAM / UMA)
    /// write-combined direct mapping.
    RebarDirect,
    /// Tier 2: GPU-resident mirror in the fastest device-local memory.
    VramMirror,
    /// CPU-written upload/staging memory (write-combined, never CACHED if avoidable).
    HostUpload,
    /// CPU-read readback memory (`HOST_CACHED` preferred).
    HostReadback,
}

/// Physical memory topology class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryClass {
    /// Dedicated VRAM behind PCIe (NVIDIA/AMD/Intel Arc), with or without ReBAR.
    Discrete,
    /// iGPU/APU/SoC: the GPU shares system RAM; device-local is not a separate pool.
    Integrated,
}

/// Result of selecting a memory type for a tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierChoice {
    pub type_index: u32,
    pub heap_index: u32,
    /// `true` when the tier's preferred pool was unavailable for this request
    /// and a lower tier's memory was chosen instead.
    pub demoted: bool,
}

/// Legacy Resizable-BAR window: heaps at or below this are not real ReBAR.
pub const LEGACY_BAR_BYTES: u64 = 256 * 1024 * 1024;

/// Flags whose types must never serve ordinary buffer/image placement.
fn excluded_flags() -> vk::MemoryPropertyFlags {
    vk::MemoryPropertyFlags::LAZILY_ALLOCATED
        | vk::MemoryPropertyFlags::PROTECTED
        | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD
        | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD
        | vk::MemoryPropertyFlags::RDMA_CAPABLE_NV
}

/// Heap/type table with tier-aware selection. Built from real
/// `VkPhysicalDeviceMemoryProperties` or a synthetic one in tests.
#[derive(Clone, Copy)]
pub struct HeapTopology {
    mp: vk::PhysicalDeviceMemoryProperties,
    class: MemoryClass,
}

impl std::fmt::Debug for HeapTopology {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeapTopology")
            .field("class", &self.class)
            .field("types", &self.mp.memory_type_count)
            .field("heaps", &self.mp.memory_heap_count)
            .finish()
    }
}

impl HeapTopology {
    /// `integrated_hint` is `device_type == INTEGRATED_GPU`; a table whose every
    /// heap is device-local is also treated as integrated.
    pub fn new(mp: vk::PhysicalDeviceMemoryProperties, integrated_hint: bool) -> Self {
        let heaps = &mp.memory_heaps[..(mp.memory_heap_count as usize).min(16)];
        let all_local = !heaps.is_empty()
            && heaps
                .iter()
                .all(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
        let class = if integrated_hint || all_local {
            MemoryClass::Integrated
        } else {
            MemoryClass::Discrete
        };
        Self { mp, class }
    }

    pub fn class(&self) -> MemoryClass {
        self.class
    }

    fn type_count(&self) -> usize {
        (self.mp.memory_type_count as usize).min(32)
    }

    fn heap_size(&self, heap_index: u32) -> u64 {
        if heap_index < self.mp.memory_heap_count.min(16) {
            self.mp.memory_heaps[heap_index as usize].size
        } else {
            0
        }
    }

    fn types(&self) -> impl Iterator<Item = (u32, vk::MemoryPropertyFlags, u32)> + '_ {
        (0..self.type_count()).filter_map(move |i| {
            let t = self.mp.memory_types[i];
            // A type referencing a nonexistent heap is a corrupt table: skip it.
            (t.heap_index < self.mp.memory_heap_count.min(16)
                && !t.property_flags.intersects(excluded_flags()))
            .then_some((i as u32, t.property_flags, t.heap_index))
        })
    }

    /// Size of the largest `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` heap.
    pub fn bar_heap_bytes(&self) -> u64 {
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        self.types()
            .filter(|(_, f, _)| f.contains(want))
            .map(|(_, _, h)| self.heap_size(h))
            .max()
            .unwrap_or(0)
    }

    /// Largest device-local heap (the VRAM pool on a discrete GPU).
    pub fn vram_heap_bytes(&self) -> u64 {
        (0..self.mp.memory_heap_count.min(16) as usize)
            .filter(|&i| {
                self.mp.memory_heaps[i]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|i| self.mp.memory_heaps[i].size)
            .max()
            .unwrap_or(0)
    }

    /// Tier 0 is available: a coherent device-local host-visible heap larger
    /// than the legacy 256 MiB BAR window (Arc, ReBAR/SAM, or any UMA).
    pub fn rebar_available(&self) -> bool {
        match self.class {
            MemoryClass::Integrated => self.bar_heap_bytes() > 0,
            MemoryClass::Discrete => self.bar_heap_bytes() > LEGACY_BAR_BYTES,
        }
    }

    /// Budget for the Tier-0 direct-mapped pool: half of a partial BAR (so staging
    /// keeps working), a quarter of a full-VRAM BAR (capped 4 GiB) so the BAR
    /// never starves device-local mirrors. Zero when Tier 0 is unavailable.
    pub fn rebar_direct_budget_bytes(&self) -> u64 {
        if !self.rebar_available() {
            return 0;
        }
        let bar = self.bar_heap_bytes();
        let vram = self.vram_heap_bytes().max(1);
        if bar >= vram - vram / 4 {
            (bar / 4).min(4 << 30)
        } else {
            bar / 2
        }
    }

    /// Selects the best memory type for `tier` among `type_bits`
    /// (from `VkMemoryRequirements::memoryTypeBits`). `None` only when no
    /// acceptable type exists at all, so callers return an error, never panic.
    pub fn select(&self, tier: MemoryTier, type_bits: u32) -> Option<TierChoice> {
        use vk::MemoryPropertyFlags as F;
        let discrete = self.class == MemoryClass::Discrete;
        let best = |req: F, score: &dyn Fn(F, u32) -> u32| -> Option<(u32, u32)> {
            self.types()
                .filter(|&(i, f, _)| type_bits & (1u32 << i) != 0 && f.contains(req))
                .map(|(i, f, h)| (score(f, h), self.heap_size(h), std::cmp::Reverse(i), h))
                .max()
                .map(|(_, _, std::cmp::Reverse(i), h)| (i, h))
        };
        let pick = |c: Option<(u32, u32)>, demoted: bool| {
            c.map(|(type_index, heap_index)| TierChoice {
                type_index,
                heap_index,
                demoted,
            })
        };
        let b = |c: bool, n: u32| if c { n } else { 0 };
        match tier {
            MemoryTier::RebarDirect => {
                let req = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
                let bar_ok = |h: u32| !discrete || self.heap_size(h) > LEGACY_BAR_BYTES;
                let c = best(req, &|f, h| {
                    b(bar_ok(h), 8) + b(!f.contains(F::HOST_CACHED), 1)
                });
                pick(c.filter(|&(_, h)| bar_ok(h)), false)
            }
            MemoryTier::VramMirror => {
                if discrete {
                    // Keep the (possibly tiny) BAR heap for Tier 0/staging: pure VRAM first.
                    let c = best(F::DEVICE_LOCAL, &|f, _| b(!f.contains(F::HOST_VISIBLE), 4));
                    if c.is_some() {
                        return pick(c, false);
                    }
                    let c = best(F::HOST_VISIBLE | F::HOST_COHERENT, &|f, _| {
                        b(!f.contains(F::HOST_CACHED), 1)
                    });
                    pick(c, true)
                } else {
                    // APU carve-out: a device-local heap far smaller than the shared pool is
                    // not where a zero-copy mirror belongs; use the big coherent pool instead.
                    let local = best(F::DEVICE_LOCAL, &|_, _| 0);
                    let shared = best(F::HOST_VISIBLE | F::HOST_COHERENT, &|f, _| {
                        b(f.contains(F::DEVICE_LOCAL), 1)
                    });
                    match (local, shared) {
                        (Some((_, lh)), Some((_, sh)))
                            if self.heap_size(lh) < self.heap_size(sh) / 4 =>
                        {
                            pick(shared, false)
                        }
                        (Some(_), _) => pick(local, false),
                        (None, s) => pick(s, true),
                    }
                }
            }
            MemoryTier::HostUpload => {
                let req = F::HOST_VISIBLE | F::HOST_COHERENT;
                let c = best(req, &|f, _| {
                    b(!discrete || !f.contains(F::DEVICE_LOCAL), 4)
                        + b(!f.contains(F::HOST_CACHED), 2)
                });
                let demoted = discrete
                    && c.is_some_and(|(i, _)| {
                        self.mp.memory_types[i as usize]
                            .property_flags
                            .contains(F::DEVICE_LOCAL)
                    });
                pick(c, demoted)
            }
            MemoryTier::HostReadback => {
                let c = best(F::HOST_VISIBLE, &|f, _| {
                    b(f.contains(F::HOST_CACHED), 8)
                        + b(!discrete || !f.contains(F::DEVICE_LOCAL), 4)
                        + b(f.contains(F::HOST_COHERENT), 1)
                });
                let demoted = c.is_some_and(|(i, _)| {
                    !self.mp.memory_types[i as usize]
                        .property_flags
                        .contains(F::HOST_CACHED)
                });
                pick(c, demoted)
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod fake_heaps {
    use ash::vk;
    use vk::MemoryPropertyFlags as F;

    pub const MIB: u64 = 1 << 20;
    pub const GIB: u64 = 1 << 30;

    pub fn table(heaps: &[(u64, bool)], types: &[(F, u32)]) -> vk::PhysicalDeviceMemoryProperties {
        let mut mp = vk::PhysicalDeviceMemoryProperties::default();
        mp.memory_heap_count = heaps.len() as u32;
        for (i, &(size, local)) in heaps.iter().enumerate() {
            mp.memory_heaps[i] = vk::MemoryHeap {
                size,
                flags: if local {
                    vk::MemoryHeapFlags::DEVICE_LOCAL
                } else {
                    vk::MemoryHeapFlags::empty()
                },
            };
        }
        mp.memory_type_count = types.len() as u32;
        for (i, &(flags, heap_index)) in types.iter().enumerate() {
            mp.memory_types[i] = vk::MemoryType {
                property_flags: flags,
                heap_index,
            };
        }
        mp
    }

    const DL: F = F::DEVICE_LOCAL;
    const HV: F = F::HOST_VISIBLE;
    const HC: F = F::HOST_COHERENT;
    const CA: F = F::HOST_CACHED;

    /// NVIDIA discrete, no ReBAR: 8 GiB VRAM, 246 MiB BAR heap, 16 GiB host.
    pub fn nvidia_no_rebar() -> vk::PhysicalDeviceMemoryProperties {
        table(
            &[(8 * GIB, true), (16 * GIB, false), (246 * MIB, true)],
            &[(DL, 0), (HV | HC, 1), (HV | HC | CA, 1), (DL | HV | HC, 2)],
        )
    }

    /// AMD discrete with SAM: BAR heap == VRAM size, plus AMD special types.
    pub fn amd_sam() -> vk::PhysicalDeviceMemoryProperties {
        table(
            &[(16 * GIB, true), (32 * GIB, false), (16 * GIB, true)],
            &[
                (DL, 0),
                (HV | HC, 1),
                (HV | HC | CA, 1),
                (DL | HV | HC | F::DEVICE_COHERENT_AMD, 2),
                (DL | HV | HC, 2),
            ],
        )
    }

    /// Intel Arc with ReBAR: single VRAM heap holding a host-visible type.
    pub fn arc_rebar() -> vk::PhysicalDeviceMemoryProperties {
        table(
            &[(16 * GIB, true), (24 * GIB, false)],
            &[(DL, 0), (DL | HV | HC, 0), (HV | HC, 1), (HV | HC | CA, 1)],
        )
    }

    /// Intel Arc without ReBAR: 256 MiB host-visible window only.
    pub fn arc_no_rebar() -> vk::PhysicalDeviceMemoryProperties {
        table(
            &[(16 * GIB, true), (24 * GIB, false), (256 * MIB, true)],
            &[(DL, 0), (HV | HC, 1), (HV | HC | CA, 1), (DL | HV | HC, 2)],
        )
    }

    /// iGPU: one device-local, host-visible heap.
    pub fn igpu() -> vk::PhysicalDeviceMemoryProperties {
        table(
            &[(12 * GIB, true)],
            &[(DL, 0), (DL | HV | HC, 0), (DL | HV | HC | CA, 0)],
        )
    }

    /// APU with a 512 MiB carve-out and a large GTT pool.
    pub fn apu_carveout() -> vk::PhysicalDeviceMemoryProperties {
        table(
            &[(512 * MIB, true), (16 * GIB, false)],
            &[(DL, 0), (HV | HC, 1), (HV | HC | CA, 1)],
        )
    }
}

#[cfg(test)]
mod tier_select_tests {
    use super::fake_heaps::*;
    use super::*;

    fn all_bits() -> u32 {
        u32::MAX
    }

    #[test]
    fn nvidia_without_rebar_has_no_tier0_and_keeps_bar_free() {
        let t = HeapTopology::new(nvidia_no_rebar(), false);
        assert_eq!(t.class(), MemoryClass::Discrete);
        assert!(!t.rebar_available());
        assert_eq!(t.rebar_direct_budget_bytes(), 0);
        assert!(t.select(MemoryTier::RebarDirect, all_bits()).is_none());
        // Mirror goes to pure VRAM (type 0), never the 246 MiB BAR heap.
        let m = t.select(MemoryTier::VramMirror, all_bits()).unwrap();
        assert_eq!((m.type_index, m.demoted), (0, false));
        // Upload prefers uncached host memory.
        let u = t.select(MemoryTier::HostUpload, all_bits()).unwrap();
        assert_eq!((u.type_index, u.demoted), (1, false));
        // Readback prefers cached host memory.
        let r = t.select(MemoryTier::HostReadback, all_bits()).unwrap();
        assert_eq!((r.type_index, r.demoted), (2, false));
    }

    #[test]
    fn amd_sam_skips_device_coherent_types_and_budgets_quarter() {
        let t = HeapTopology::new(amd_sam(), false);
        assert!(t.rebar_available());
        let c = t.select(MemoryTier::RebarDirect, all_bits()).unwrap();
        assert_eq!(
            c.type_index, 4,
            "DEVICE_COHERENT_AMD type 3 must be skipped"
        );
        assert_eq!(t.rebar_direct_budget_bytes(), 4 * GIB);
    }

    #[test]
    fn arc_rebar_uses_same_heap_and_arc_without_rebar_does_not() {
        let t = HeapTopology::new(arc_rebar(), false);
        assert!(t.rebar_available());
        assert_eq!(
            t.select(MemoryTier::RebarDirect, all_bits())
                .unwrap()
                .type_index,
            1
        );
        // Mirrors still prefer the non-host-visible type in the same heap.
        assert_eq!(
            t.select(MemoryTier::VramMirror, all_bits())
                .unwrap()
                .type_index,
            0
        );
        let n = HeapTopology::new(arc_no_rebar(), false);
        assert!(!n.rebar_available());
        assert!(n.select(MemoryTier::RebarDirect, all_bits()).is_none());
    }

    #[test]
    fn type_bits_restrict_and_demote() {
        let t = HeapTopology::new(nvidia_no_rebar(), false);
        // Only the BAR type allowed for a mirror: the BAR heap is still device-local.
        let m = t.select(MemoryTier::VramMirror, 1 << 3).unwrap();
        assert_eq!((m.type_index, m.demoted), (3, false));
        // Only a host type allowed: mirror demotes to host memory.
        let m = t.select(MemoryTier::VramMirror, 1 << 1).unwrap();
        assert_eq!((m.type_index, m.demoted), (1, true));
        // Readback with only uncached memory is flagged demoted.
        let r = t.select(MemoryTier::HostReadback, 1 << 1).unwrap();
        assert!(r.demoted);
        // No type bits -> error path (None), never a panic.
        assert!(t.select(MemoryTier::VramMirror, 0).is_none());
    }

    #[test]
    fn integrated_topologies() {
        let g = HeapTopology::new(igpu(), false);
        assert_eq!(g.class(), MemoryClass::Integrated);
        assert!(g.rebar_available());
        assert_eq!(
            g.select(MemoryTier::VramMirror, all_bits())
                .unwrap()
                .type_index,
            0
        );
        let a = HeapTopology::new(apu_carveout(), true);
        assert_eq!(a.class(), MemoryClass::Integrated);
        // Tiny carve-out loses to the shared pool for the zero-copy mirror.
        let m = a.select(MemoryTier::VramMirror, all_bits()).unwrap();
        assert_eq!((m.heap_index, m.demoted), (1, false));
        assert!(!a.rebar_available());
    }

    #[test]
    fn corrupt_tables_are_tolerated() {
        let mut mp = nvidia_no_rebar();
        mp.memory_types[0].heap_index = 9; // nonexistent heap
        mp.memory_type_count = 40; // beyond array
        let t = HeapTopology::new(mp, false);
        assert!(t.select(MemoryTier::HostUpload, all_bits()).is_some());
        assert!(
            HeapTopology::new(vk::PhysicalDeviceMemoryProperties::default(), false)
                .select(MemoryTier::VramMirror, all_bits())
                .is_none()
        );
    }

    #[test]
    fn aliased_subranges_fan_out_exact_intrapage_writes_without_disturbing_neighbors() {
        let mut space = AddressSpace::new();
        let view_a = 0x1000_0000u64;
        let view_b = 0x2000_0000u64;
        let phys = 0x0001_0000u64;
        space.map_physical_view(phys, view_a);
        space.map_physical_view(phys, view_b);

        // Write 512 bytes at offset 0x1000 in view_a.
        let ranges = space.aliased_subranges(view_a + 0x1000, 512);
        assert_eq!(ranges.len(), 2);
        assert!(ranges.contains(&(view_a + 0x1000, 512)));
        assert!(ranges.contains(&(view_b + 0x1000, 512)));
        // Neighbor at offset 0x4000 in view_b is untouched.
        let neighbor_start = view_b + 0x4000;
        let neighbor_end = neighbor_start + 512;
        assert!(
            !ranges
                .iter()
                .any(|&(s, l)| s < neighbor_end && s + l > neighbor_start)
        );
    }

    #[test]
    fn buffer_interval_index_matches_linear_scan_on_nested_and_disjoint_ranges() {
        let intervals = vec![
            (0x1000u64, 0x5000u64),
            (0x1000, 0x2000),
            (0x2000, 0x3000),
            (0x6000, 0x7000),
        ];
        let idx = BufferIntervalIndex::build(intervals.iter().copied());
        for va in [
            0x0fff, 0x1000, 0x1500, 0x1fff, 0x2000, 0x2800, 0x3000, 0x4fff, 0x5000, 0x6000, 0x6fff,
            0x7000,
        ] {
            let expected = intervals
                .iter()
                .copied()
                .filter(|&(b, e)| b <= va && va < e)
                .min_by_key(|&(b, e)| (e - b, b));
            assert_eq!(idx.lookup(va), expected, "mismatch at va={va:#x}");
        }
    }
}

/// O(log n) augmented max-end segment tree for nested/overlapping buffer VA
/// lookups.
#[derive(Debug, Default, Clone)]
pub struct BufferIntervalIndex {
    /// Sorted by `(base, end)` with `base < end`.
    intervals: Vec<(u64, u64)>,
    /// Power-of-two leaf count.
    leaf_base: usize,
    /// Segment tree storing the maximum `end` in each subtree.
    max_end: Vec<u64>,
}

impl BufferIntervalIndex {
    pub fn build(iter: impl IntoIterator<Item = (u64, u64)>) -> Self {
        let mut intervals: Vec<(u64, u64)> = iter.into_iter().filter(|&(b, e)| b < e).collect();
        if intervals.is_empty() {
            return Self::default();
        }
        intervals.sort_unstable();
        let leaf_base = intervals.len().next_power_of_two();
        let mut max_end = vec![0u64; leaf_base * 2];
        for (i, &(_, end)) in intervals.iter().enumerate() {
            max_end[leaf_base + i] = end;
        }
        for i in (1..leaf_base).rev() {
            max_end[i] = max_end[i * 2].max(max_end[i * 2 + 1]);
        }
        Self {
            intervals,
            leaf_base,
            max_end,
        }
    }

    /// Returns the smallest (innermost) interval `(base, end)` containing `va`
    /// (`base <= va && va < end`), or `None` if no interval covers `va`.
    pub fn lookup(&self, va: u64) -> Option<(u64, u64)> {
        if self.intervals.is_empty() {
            return None;
        }
        let upper = self.intervals.partition_point(|&(b, _)| b <= va);
        if upper == 0 {
            return None;
        }
        let mut best: Option<(u64, u64)> = None;
        self.visit_matching(1, 0, self.leaf_base, upper, va, &mut best);
        best
    }

    fn visit_matching(
        &self,
        node: usize,
        lo: usize,
        hi: usize,
        upper: usize,
        va: u64,
        best: &mut Option<(u64, u64)>,
    ) {
        if lo >= upper || self.max_end[node] <= va {
            return;
        }
        if node >= self.leaf_base {
            let idx = node - self.leaf_base;
            if idx < self.intervals.len() {
                let cand = self.intervals[idx];
                if cand.0 <= va && va < cand.1 {
                    let cand_len = cand.1 - cand.0;
                    if best.is_none_or(|b| (cand_len, cand.0) < (b.1 - b.0, b.0)) {
                        *best = Some(cand);
                    }
                }
            }
            return;
        }
        let mid = (lo + hi) / 2;
        self.visit_matching(node * 2 + 1, mid, hi, upper, va, best);
        self.visit_matching(node * 2, lo, mid, upper, va, best);
    }
}

/// Cache-line-aligned seqlock publishing a live `[min, max)` address span so
/// parallel command-list translation threads can fast-reject out-of-range GPU
/// addresses without taking an `RwLock` (zero atomic RMWs on readers).
#[repr(align(64))]
#[derive(Debug, Default)]
pub struct SeqlockBounds {
    seq: std::sync::atomic::AtomicU64,
    min: std::sync::atomic::AtomicU64,
    max: std::sync::atomic::AtomicU64,
}

impl SeqlockBounds {
    pub const fn new() -> Self {
        Self {
            seq: std::sync::atomic::AtomicU64::new(0),
            min: std::sync::atomic::AtomicU64::new(u64::MAX),
            max: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Publishes a new `[min, max)` span (use `min >= max` to represent empty).
    /// Callers must serialize concurrent writers (e.g., under the table write lock).
    pub fn publish(&self, min: u64, max: u64) {
        use std::sync::atomic::Ordering;
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        self.min.store(min, Ordering::Relaxed);
        self.max.store(max, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Lock-free check returning `false` when `addr` is definitely outside the
    /// published `[min, max)` span.
    pub fn might_contain(&self, addr: u64) -> bool {
        use std::sync::atomic::Ordering;
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let min = self.min.load(Ordering::Relaxed);
            let max = self.max.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return min < max && addr >= min && addr < max;
            }
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod seqlock_bounds_tests {
    use super::SeqlockBounds;

    #[test]
    fn seqlock_bounds_fast_rejects_empty_and_out_of_range() {
        let b = SeqlockBounds::new();
        assert!(!b.might_contain(0x1000));
        b.publish(0x1000, 0x5000);
        assert!(!b.might_contain(0x0FFF));
        assert!(b.might_contain(0x1000));
        assert!(b.might_contain(0x4FFF));
        assert!(!b.might_contain(0x5000));
        b.publish(u64::MAX, 0);
        assert!(!b.might_contain(0x2000));
    }
}
