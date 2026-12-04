//! Console Virtual Address -> Host 64-bit BDA (`VkDeviceAddress`) mapper
//! and per-page epoch hazard tracker for pipelined async submissions.

use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackingKind {
    /// Zero-copy host memory (`VK_EXT_external_memory_host`).
    ZeroCopyHost,
    /// GPU-resident VRAM mirror (updated via async copy queue / dirty hash).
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
    OverlapsExisting { existing_base: u64, existing_size: u64 },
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
        {
            let end = console_base.saturating_add(removed.size);
            let regions = &self.regions;
            let mut empty_pages = Vec::new();
            for (&page, views) in &mut self.phys_views {
                views.retain(|&v| {
                    let page_end = v.saturating_add(Self::PAGE_SIZE);
                    if v >= end || page_end <= console_base {
                        return true;
                    }
                    // A page can contain more than one registered range. Keep
                    // its mapping while any surviving range still uses it.
                    regions.iter().any(|(&base, region)| {
                        base < page_end && base.saturating_add(region.size) > v
                    })
                });
                if views.is_empty() {
                    empty_pages.push(page);
                }
            }
            for page in empty_pages {
                self.phys_views.remove(&page);
            }
        }
        true
    }

    /// Record a virtual page mapping. Rebinding a virtual page replaces its old
    /// physical mapping; unmapping does not by itself complete pending writes.
    /// Any address within the virtual page identifies the same mapping.
    pub fn map_physical_view(&mut self, phys_page: u64, view_va: u64) {
        let view_va = view_va & !(Self::PAGE_SIZE - 1);
        self.unmap_physical_view(view_va);
        let views = self.phys_views.entry(phys_page).or_default();
        if !views.contains(&view_va) {
            views.push(view_va);
        }
    }

    /// Remove the virtual page containing `view_va` from its physical mapping.
    pub fn unmap_physical_view(&mut self, view_va: u64) -> bool {
        let view_va = view_va & !(Self::PAGE_SIZE - 1);
        let mut removed = false;
        self.phys_views.retain(|_, views| {
            let before = views.len();
            views.retain(|&v| v != view_va);
            if views.len() != before {
                removed = true;
            }
            !views.is_empty()
        });
        removed
    }

    /// Forget physical write epochs only after the corresponding GPU work has
    /// completed. In particular, unmapping the last view is not a completion.
    pub fn retire_completed_epochs(&mut self, completed_epoch: u64) {
        self.phys_page_epochs.retain(|_, epoch| *epoch > completed_epoch);
    }

    /// Return every virtual address aliasing `phys_page` so guards apply to all views atomically.
    pub fn views_of_physical_page(&self, phys_page: u64) -> &[u64] {
        self.phys_views.get(&phys_page).map_or(&[], Vec::as_slice)
    }

    /// Translate a console GPU/UMA address to its host 64-bit `VkDeviceAddress`.
    pub fn translate(&self, console_va: u64) -> Option<u64> {
        let (&base, reg) = self.regions.range(..=console_va).next_back()?;
        let off = console_va - base;
        if off < reg.size {
            reg.host_bda.checked_add(off)
        } else {
            None
        }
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
        self.hot_piece_compare
            .record_touch(va, len, submission_seq)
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
        rt.residency.orphan_tracker.mark_orphaned(7, 4 * 1024 * 1024, 10);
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
            space.try_register(MemoryRegion {
                console_base: base,
                size: 0x1000,
                host_bda: base,
                kind: BackingKind::VramMirror,
                last_gpu_write_epoch: 0,
            }).unwrap();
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
        assert_eq!(space.translate(0x1001_0000), Some(0xA000_0000 + 0x1001_0000));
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
        assert_eq!(space.try_register(region(0x1000, 0)), Err(MemoryRegisterError::ZeroSize));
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
        space.register(MemoryRegion { console_base: 0x10000, size: 0x10000,
            host_bda: u64::MAX - 4, kind: BackingKind::VramMirror,
            last_gpu_write_epoch: 0 });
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
            diff_only: flag("STRATA_POOL_COHERENT_DIFF", "STRATA_POOL_COHERENT_DIFF", true),
            narrow_blocks: flag(
                "STRATA_POOL_COHERENT_NARROW",
                "STRATA_POOL_COHERENT_NARROW",
                true,
            ),
            block_bytes: COHERENT_NARROW_BLOCK_BYTES,
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| std::env::var(k).ok())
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
