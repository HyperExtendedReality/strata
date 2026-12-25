//! Fence-gated, content-addressed Bindless Descriptor Slot Manager.
//!
//! Solves two major issues identified in Strata-7900XTX and strata-fork:
//! 1. Deduplicates console 4-dword hardware T#/V#/S# descriptors so we never
//!    rebuild or scan 400,000 mostly-empty descriptor slots per frame.
//! 2. `STRATA_SHOW_AFTER` pattern: textures uploaded on the dedicated async
//!    Copy Queue remain invisible (bound to fallback slot 0) until their upload
//!    fence completes, eliminating mid-upload page-fault device losses.

use std::collections::{HashMap, VecDeque};

/// Raw 128-bit console hardware descriptor (T# / V# / S#).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HardwareDesc(pub [u32; 4]);

impl HardwareDesc {
    /// Zeroes uninitialized/reserved upper bits so logically identical
    /// descriptors hash identically and do not leak bindless cache entries.
    pub fn normalized(mut self) -> Self {
        if self.0 == [0; 4] {
            return self;
        }
        // Clear reserved top bits of word 1 (bits 31:30 are unused in V# stride/swizzle)
        // when word 3 indicates a null/empty descriptor.
        if self.0[0] == 0 && self.0[1] == 0 && self.0[2] == 0 {
            self.0[3] = 0;
        }
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindlessSlot(pub u32);

/// Slot 0 is reserved for a safe fallback descriptor (null / transparent black).
pub const FALLBACK_SLOT: BindlessSlot = BindlessSlot(0);

#[derive(Debug, Clone, Copy)]
struct SlotRecord {
    slot: BindlessSlot,
    ready_copy_fence: u64,
    last_used_frame: u64,
}

/// Minimum number of frames a freed bindless slot is held before it can be
/// returned to the free list, ensuring in-flight command lists referencing it
/// have been submitted and retired.
pub const SLOT_FREE_FRAME_HOLD: u64 = 3;

/// Computes the swapchain-depth- and frame-generation-aware bindless slot
/// retirement hold (`max(swapchain_buffers, 3) + 1 + frame_gen`).
#[inline]
pub const fn slot_free_frame_hold(swapchain_buffers: u64, frame_gen_active: bool) -> u64 {
    let base = if swapchain_buffers > SLOT_FREE_FRAME_HOLD {
        swapchain_buffers
    } else {
        SLOT_FREE_FRAME_HOLD
    };
    base + 1 + if frame_gen_active { 1 } else { 0 }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DeferredSlotFree {
    slot: BindlessSlot,
    freed_frame: u64,
    retire_fence: u64,
}

#[derive(Debug)]
pub struct BindlessManager {
    capacity: u32,
    next_slot: u32,
    free_slots: Vec<BindlessSlot>,
    /// Freed host slots held until both `SLOT_FREE_FRAME_HOLD` frames have
    /// elapsed and their in-flight `retire_fence` has completed.
    deferred_frees: VecDeque<DeferredSlotFree>,
    cache: HashMap<HardwareDesc, SlotRecord>,
    /// Slots waiting on an async copy-queue fence before becoming visible:
    /// `(descriptor, upload_fence, enqueued_frame)`.
    pending_uploads: Vec<(HardwareDesc, u64, u64)>,
    /// Slots pinned by active in-place / Raw Twin views (never evicted by LRU).
    inplace_active: std::collections::BTreeSet<u32>,
    /// Relaxed-format-cast mirrors: maps an aliased view descriptor to the
    /// canonical target descriptor whose resident bindless slot it shares.
    relaxed_mirrors: HashMap<HardwareDesc, HardwareDesc>,
    /// Reverse index from placed target GPU VA to persistent bindless slots
    /// so target creation/destruction can immediately invalidate stale views.
    placed_target_slots: HashMap<u64, Vec<BindlessSlot>>,
}

impl BindlessManager {
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity,
            next_slot: 1, // slot 0 = FALLBACK_SLOT
            free_slots: Vec::new(),
            deferred_frees: VecDeque::new(),
            cache: HashMap::new(),
            pending_uploads: Vec::new(),
            inplace_active: std::collections::BTreeSet::new(),
            relaxed_mirrors: HashMap::new(),
            placed_target_slots: HashMap::new(),
        }
    }

    /// Registers a relaxed-format-cast target mirror so `aliased_cast` shares
    /// `canonical`'s bindless slot without duplicating the underlying image.
    /// Returns the mirrored [`BindlessSlot`] if `canonical` is already resident
    /// and ready at `completed_copy_fence`.
    pub fn mirror_relaxed_cast(
        &mut self,
        canonical: HardwareDesc,
        aliased_cast: HardwareDesc,
        completed_copy_fence: u64,
        frame: u64,
    ) -> Option<BindlessSlot> {
        self.mirror_relaxed_cast_with_mips(canonical, aliased_cast, 1, completed_copy_fence, frame)
    }

    /// Registers a relaxed-format-cast target mirror with an explicit mip-level
    /// hazard guard: multi-mip targets (`mip_levels != 1`) are refused because
    /// prefilter passes that read mip N via SRV while writing mip N+1 via UAV
    /// hazard under whole-resource state tracking.
    pub fn mirror_relaxed_cast_with_mips(
        &mut self,
        canonical: HardwareDesc,
        aliased_cast: HardwareDesc,
        mip_levels: u32,
        completed_copy_fence: u64,
        frame: u64,
    ) -> Option<BindlessSlot> {
        if mip_levels != 1 {
            return None;
        }
        let canonical = canonical.normalized();
        let aliased_cast = aliased_cast.normalized();
        let rec = self.cache.get_mut(&canonical)?;
        rec.last_used_frame = frame;
        self.relaxed_mirrors.insert(aliased_cast, canonical);
        if completed_copy_fence >= rec.ready_copy_fence {
            Some(rec.slot)
        } else {
            Some(FALLBACK_SLOT)
        }
    }

    /// Associates a persistent bindless `slot` with a placed target at `target_va`.
    pub fn track_placed_target_slot(&mut self, target_va: u64, slot: BindlessSlot) {
        if target_va == 0 || slot == FALLBACK_SLOT {
            return;
        }
        let entry = self.placed_target_slots.entry(target_va).or_default();
        if !entry.contains(&slot) {
            entry.push(slot);
        }
    }

    /// Invalidates all persistent bindless slots and relaxed-cast mirrors
    /// referencing `target_va` when a host-written target is created or destroyed,
    /// routing the retired slots through [`deferred_frees`] with `current_frame`
    /// and `retire_fence` so in-flight command buffers never observe slot reuse.
    pub fn invalidate_placed_target_va_deferred(
        &mut self,
        target_va: u64,
        current_frame: u64,
        retire_fence: u64,
    ) -> Vec<BindlessSlot> {
        let Some(slots) = self.placed_target_slots.remove(&target_va) else {
            return Vec::new();
        };
        let slot_set: std::collections::HashSet<BindlessSlot> = slots.iter().copied().collect();
        let removed_descs: std::collections::HashSet<HardwareDesc> = self
            .cache
            .iter()
            .filter_map(|(&d, rec)| slot_set.contains(&rec.slot).then_some(d))
            .collect();
        self.cache.retain(|d, _| !removed_descs.contains(d));
        self.relaxed_mirrors
            .retain(|k, v| !removed_descs.contains(k) && !removed_descs.contains(v));
        for &slot in &slots {
            self.deferred_frees.push_back(DeferredSlotFree {
                slot,
                freed_frame: current_frame,
                retire_fence,
            });
        }
        slots
    }

    /// Invalidates all persistent bindless slots and relaxed-cast mirrors
    /// referencing `target_va` when a host-written target is created or destroyed.
    pub fn invalidate_placed_target_va(&mut self, target_va: u64) -> Vec<BindlessSlot> {
        self.invalidate_placed_target_va_deferred(target_va, 0, 0)
    }

    /// Purges any placed-target tracking entries whose VA falls inside a
    /// destroyed guest descriptor heap `[gpu_va, gpu_va + size)` to prevent
    /// ABA stale hits when the VA is later reused.
    pub fn forget_descriptor_heap(&mut self, gpu_va: u64, size: u64) -> usize {
        if gpu_va == 0 || size == 0 {
            return 0;
        }
        let end = gpu_va.saturating_add(size);
        let vas: Vec<u64> = self
            .placed_target_slots
            .keys()
            .copied()
            .filter(|&va| va >= gpu_va && va < end)
            .collect();
        let mut removed = 0usize;
        for va in vas {
            removed += self.invalidate_placed_target_va(va).len();
        }
        removed
    }

    pub fn relaxed_mirror_count(&self) -> usize {
        self.relaxed_mirrors.len()
    }

    /// Marks or unmarks a bindless slot as pinned by an active in-place / Raw Twin view.
    pub fn set_inplace_active(&mut self, slot: BindlessSlot, active: bool) {
        if active {
            self.inplace_active.insert(slot.0);
        } else {
            self.inplace_active.remove(&slot.0);
        }
    }

    /// Register or look up a hardware descriptor, gating visibility on `upload_fence`.
    /// Returns `FALLBACK_SLOT` if the descriptor's async copy-queue upload hasn't
    /// reached `completed_copy_fence` yet.
    pub fn resolve(
        &mut self,
        desc: HardwareDesc,
        upload_fence: u64,
        completed_copy_fence: u64,
        frame: u64,
    ) -> BindlessSlot {
        let desc = desc.normalized();
        let lookup = self.relaxed_mirrors.get(&desc).copied().unwrap_or(desc);
        if let Some(rec) = self.cache.get_mut(&lookup) {
            rec.last_used_frame = frame;
            return if completed_copy_fence >= rec.ready_copy_fence {
                rec.slot
            } else {
                FALLBACK_SLOT
            };
        }

        let slot = self.alloc_slot(frame, completed_copy_fence);
        if slot == FALLBACK_SLOT {
            return FALLBACK_SLOT;
        }
        self.cache.insert(
            desc,
            SlotRecord {
                slot,
                ready_copy_fence: upload_fence,
                last_used_frame: frame,
            },
        );
        if upload_fence > completed_copy_fence {
            self.pending_uploads.push((desc, upload_fence, frame));
            FALLBACK_SLOT
        } else {
            slot
        }
    }

    /// Default frame age after which stalled or orphaned pending uploads are trimmed.
    pub const DEFAULT_STALE_UPLOAD_MAX_AGE_FRAMES: u64 = 1800;

    /// Trims pending uploads that have aged past `max_age_frames` without
    /// completing or whose descriptor was already evicted from `cache`.
    pub fn trim_stale_pending_uploads(&mut self, current_frame: u64, max_age_frames: u64) -> usize {
        let before = self.pending_uploads.len();
        let cache = &self.cache;
        self.pending_uploads
            .retain(|&(desc, _fence, enqueued_frame)| {
                cache.contains_key(&desc)
                    && current_frame.saturating_sub(enqueued_frame) < max_age_frames
            });
        before.saturating_sub(self.pending_uploads.len())
    }

    /// Advance the completed copy-queue fence and return all descriptors that
    /// just became safe to publish into the live Vulkan bindless heap.
    pub fn publish_ready(
        &mut self,
        completed_copy_fence: u64,
    ) -> Vec<(HardwareDesc, BindlessSlot)> {
        let mut ready = Vec::new();
        self.pending_uploads
            .retain(|&(desc, fence, _enqueued_frame)| {
                if completed_copy_fence >= fence {
                    if let Some(rec) = self.cache.get(&desc) {
                        ready.push((desc, rec.slot));
                    }
                    false
                } else {
                    true
                }
            });
        ready
    }

    fn alloc_slot(&mut self, current_frame: u64, completed_copy_fence: u64) -> BindlessSlot {
        if let Some(s) = self.free_slots.pop() {
            return s;
        }
        if self.next_slot < self.capacity {
            let s = BindlessSlot(self.next_slot);
            self.next_slot += 1;
            return s;
        }
        // Evict the oldest unused slot (LRU) so the table never overflows,
        // never evicting slots pinned by active in-place / Raw Twin views.
        let oldest = self
            .cache
            .iter()
            .filter(|(_, r)| {
                r.last_used_frame < current_frame
                    && r.ready_copy_fence <= completed_copy_fence
                    && !self.inplace_active.contains(&r.slot.0)
            })
            .min_by_key(|(_, r)| r.last_used_frame)
            .map(|(&k, &v)| (k, v.slot));
        if let Some((k, s)) = oldest {
            self.cache.remove(&k);
            self.pending_uploads.retain(|&(desc, _, _)| desc != k);
            self.relaxed_mirrors.retain(|_, canonical| *canonical != k);
            return s;
        }
        FALLBACK_SLOT
    }

    pub fn active_count(&self) -> usize {
        self.cache.len()
    }

    /// Removes `desc` from the live cache and defers returning its host slot to
    /// the free pool until both [`SLOT_FREE_FRAME_HOLD`] frames have elapsed
    /// and `retire_fence` has completed on the GPU.
    pub fn defer_free(
        &mut self,
        desc: HardwareDesc,
        current_frame: u64,
        retire_fence: u64,
    ) -> Option<BindlessSlot> {
        let desc = desc.normalized();
        let rec = self.cache.remove(&desc)?;
        self.pending_uploads.retain(|&(d, _, _)| d != desc);
        self.relaxed_mirrors
            .retain(|&alias, canonical| alias != desc && *canonical != desc);
        self.inplace_active.remove(&rec.slot.0);
        if rec.slot != FALLBACK_SLOT {
            self.deferred_frees.push_back(DeferredSlotFree {
                slot: rec.slot,
                freed_frame: current_frame,
                retire_fence,
            });
        }
        Some(rec.slot)
    }

    /// Defers returning a raw bindless slot until [`SLOT_FREE_FRAME_HOLD`]
    /// frames have elapsed and `retire_fence` has completed.
    pub fn defer_free_slot(&mut self, slot: BindlessSlot, current_frame: u64, retire_fence: u64) {
        if slot == FALLBACK_SLOT {
            return;
        }
        self.inplace_active.remove(&slot.0);
        self.deferred_frees.push_back(DeferredSlotFree {
            slot,
            freed_frame: current_frame,
            retire_fence,
        });
    }

    /// Reclaims all deferred-free slots whose frame hold (`>= SLOT_FREE_FRAME_HOLD`)
    /// and GPU `retire_fence` have both completed, returning them to `free_slots`
    /// and reporting the reclaimed slots so callers can clear host descriptors.
    pub fn reclaim_retired_frees(
        &mut self,
        current_frame: u64,
        completed_fence: u64,
    ) -> Vec<BindlessSlot> {
        self.reclaim_retired_frees_with_hold(current_frame, completed_fence, SLOT_FREE_FRAME_HOLD)
    }

    /// Reclaims deferred-free slots held for at least `min_frame_hold` frames
    /// (see [`slot_free_frame_hold`]) once their GPU `retire_fence` completes.
    pub fn reclaim_retired_frees_with_hold(
        &mut self,
        current_frame: u64,
        completed_fence: u64,
        min_frame_hold: u64,
    ) -> Vec<BindlessSlot> {
        let mut reclaimed = Vec::new();
        let mut remaining = VecDeque::with_capacity(self.deferred_frees.len());
        while let Some(entry) = self.deferred_frees.pop_front() {
            let frames_elapsed = current_frame.saturating_sub(entry.freed_frame);
            if frames_elapsed >= min_frame_hold && completed_fence >= entry.retire_fence {
                self.free_slots.push(entry.slot);
                reclaimed.push(entry.slot);
            } else {
                remaining.push_back(entry);
            }
        }
        self.deferred_frees = remaining;
        reclaimed
    }

    pub fn deferred_free_count(&self) -> usize {
        self.deferred_frees.len()
    }

    pub fn is_slot_deferred(&self, slot: BindlessSlot) -> bool {
        self.deferred_frees.iter().any(|e| e.slot == slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_never_records_fallback_as_resident_or_evicts_unfinished_upload() {
        let mut mgr = BindlessManager::new(2);
        let first = HardwareDesc([1; 4]);
        let second = HardwareDesc([2; 4]);
        assert_eq!(mgr.resolve(first, 10, 0, 1), FALLBACK_SLOT);
        assert_eq!(mgr.resolve(second, 11, 0, 2), FALLBACK_SLOT);
        assert_eq!(mgr.active_count(), 1);
        assert_eq!(mgr.resolve(second, 11, 10, 3), FALLBACK_SLOT);
        assert!(mgr.publish_ready(10).is_empty());
        assert_eq!(mgr.publish_ready(11), vec![(second, BindlessSlot(1))]);
    }

    #[test]
    fn hides_texture_slot_until_copy_queue_fence_completes() {
        let mut mgr = BindlessManager::new(1024);
        let desc = HardwareDesc([0x11, 0x22, 0x33, 0x44]);

        // Upload scheduled for copy fence 10, currently at fence 7 -> must return FALLBACK_SLOT.
        assert_eq!(mgr.resolve(desc, 10, 7, 1), FALLBACK_SLOT);
        assert!(mgr.publish_ready(9).is_empty());

        // Copy fence 10 completes -> slot is published and returned on subsequent resolves.
        let published = mgr.publish_ready(10);
        assert_eq!(published.len(), 1);
        assert_ne!(published[0].1, FALLBACK_SLOT);
        assert_eq!(mgr.resolve(desc, 10, 10, 2), published[0].1);
    }

    #[test]
    fn relaxed_cast_mirror_shares_canonical_slot() {
        let mut mgr = BindlessManager::new(16);
        let canonical = HardwareDesc([0xAA, 0xBB, 0xCC, 0x01]);
        let srgb_cast = HardwareDesc([0xAA, 0xBB, 0xCC, 0x02]);
        let slot = mgr.resolve(canonical, 1, 1, 1);
        assert_ne!(slot, FALLBACK_SLOT);
        let mirrored = mgr.mirror_relaxed_cast(canonical, srgb_cast, 1, 2);
        assert_eq!(mirrored, Some(slot));
        assert_eq!(mgr.resolve(srgb_cast, 1, 1, 3), slot);
        assert_eq!(mgr.active_count(), 1);
        assert_eq!(mgr.relaxed_mirror_count(), 1);
    }

    #[test]
    fn defer_free_holds_slot_until_frame_hold_and_fence_complete() {
        let mut mgr = BindlessManager::new(2); // slot 0 = fallback, slot 1 = only allocatable slot
        let d1 = HardwareDesc([1, 2, 3, 4]);
        let d2 = HardwareDesc([5, 6, 7, 8]);

        let s1 = mgr.resolve(d1, 1, 1, 10);
        assert_eq!(s1, BindlessSlot(1));
        assert_eq!(mgr.active_count(), 1);

        // Free d1 at frame 10 with retire_fence 50.
        assert_eq!(mgr.defer_free(d1, 10, 50), Some(s1));
        assert_eq!(mgr.active_count(), 0);
        assert_eq!(mgr.deferred_free_count(), 1);
        assert!(mgr.is_slot_deferred(s1));

        // Slot is held: new resolve cannot reuse slot 1 yet.
        assert_eq!(mgr.resolve(d2, 1, 1, 11), FALLBACK_SLOT);

        // Fence completed, but fewer than SLOT_FREE_FRAME_HOLD frames elapsed -> still held.
        assert!(mgr.reclaim_retired_frees(12, 50).is_empty());
        assert_eq!(mgr.deferred_free_count(), 1);

        // Enough frames elapsed, but fence not yet completed -> still held.
        assert!(
            mgr.reclaim_retired_frees(10 + SLOT_FREE_FRAME_HOLD, 49)
                .is_empty()
        );
        assert_eq!(mgr.deferred_free_count(), 1);

        // Both frame hold and fence satisfied -> reclaimed and reusable.
        let reclaimed = mgr.reclaim_retired_frees(10 + SLOT_FREE_FRAME_HOLD, 50);
        assert_eq!(reclaimed, vec![s1]);
        assert_eq!(mgr.deferred_free_count(), 0);
        assert!(!mgr.is_slot_deferred(s1));

        let s2 = mgr.resolve(d2, 1, 1, 10 + SLOT_FREE_FRAME_HOLD);
        assert_eq!(s2, s1);
    }

    #[test]
    fn defer_free_clears_relaxed_mirrors_and_inplace_pin() {
        let mut mgr = BindlessManager::new(8);
        let canonical = HardwareDesc([0x10, 0x20, 0x30, 0x01]);
        let alias = HardwareDesc([0x10, 0x20, 0x30, 0x02]);
        let slot = mgr.resolve(canonical, 1, 1, 1);
        mgr.set_inplace_active(slot, true);
        assert_eq!(mgr.mirror_relaxed_cast(canonical, alias, 1, 1), Some(slot));
        assert_eq!(mgr.relaxed_mirror_count(), 1);

        assert_eq!(mgr.defer_free(canonical, 1, 5), Some(slot));
        assert_eq!(mgr.relaxed_mirror_count(), 0);
        assert_eq!(
            mgr.reclaim_retired_frees(1 + SLOT_FREE_FRAME_HOLD, 5),
            vec![slot]
        );
    }
}

// ============================================================================
// Item 1.8: Mirror Bindless Relaxed-Cast Targets & Reuse Pool Holes When VRAM Full
// ============================================================================

/// Mirrors bindless relaxed-cast render/UAV targets so shaders sampling a relaxed-cast
/// alias see the latest written contents (Item 1.8).
#[derive(Debug, Default)]
pub struct RelaxedCastMirrorTable {
    /// `primary_resource_va -> Vec<(cast_format, mirror_resource_id)>`
    mirrors: std::collections::HashMap<u64, Vec<(u32, u64)>>,
    pub sync_count: u64,
}

impl RelaxedCastMirrorTable {
    pub fn register_mirror(&mut self, primary_va: u64, cast_format: u32, mirror_id: u64) {
        let entry = self.mirrors.entry(primary_va).or_default();
        if !entry
            .iter()
            .any(|&(fmt, id)| fmt == cast_format && id == mirror_id)
        {
            entry.push((cast_format, mirror_id));
        }
    }

    /// Returns all mirror resource IDs that must be synced after `primary_va` is written.
    pub fn mirrors_to_sync(&mut self, primary_va: u64) -> Vec<u64> {
        let Some(list) = self.mirrors.get(&primary_va) else {
            return Vec::new();
        };
        self.sync_count += list.len() as u64;
        list.iter().map(|&(_, id)| id).collect()
    }
}

/// Pooled heap metadata for crediting reusable pool holes in `room()` and draining
/// sparse pooled heaps while protecting dense heaps when VRAM is full (Item 1.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PooledHeapEntry {
    pub heap_id: u64,
    pub total_bytes: u64,
    pub live_bytes: u64,
    pub reusable_hole_bytes: u64,
}

impl PooledHeapEntry {
    /// Occupancy ratio in permille (0..=1000). Heaps below 500 permille are considered sparse.
    #[inline]
    pub const fn occupancy_permille(&self) -> u32 {
        if self.total_bytes == 0 {
            return 0;
        }
        ((self.live_bytes.saturating_mul(1000)) / self.total_bytes) as u32
    }

    #[inline]
    pub const fn is_sparse(&self) -> bool {
        self.occupancy_permille() < 500
    }
}

/// Computes effective VRAM headroom (`room()`) crediting reusable pooled texture holes,
/// and selects sparse pooled heaps to drain while protecting dense heaps (Item 1.8).
pub fn vram_room_with_pool_holes(
    budget_bytes: u64,
    used_bytes: u64,
    heaps: &[PooledHeapEntry],
) -> u64 {
    let hole_credit: u64 = heaps.iter().map(|h| h.reusable_hole_bytes).sum();
    budget_bytes
        .saturating_sub(used_bytes)
        .saturating_add(hole_credit)
}

/// Returns heap IDs of sparse pooled heaps ordered from lowest occupancy first,
/// protecting dense heaps (`occupancy >= 50%`) from being drained.
pub fn select_sparse_heaps_to_drain(heaps: &[PooledHeapEntry]) -> Vec<u64> {
    let mut sparse: Vec<PooledHeapEntry> =
        heaps.iter().copied().filter(|h| h.is_sparse()).collect();
    sparse.sort_by_key(|h| h.occupancy_permille());
    sparse.into_iter().map(|h| h.heap_id).collect()
}

#[cfg(test)]
mod relaxed_cast_and_pool_hole_tests {
    use super::*;

    #[test]
    fn relaxed_cast_mirrors_and_sparse_heap_drain() {
        let mut tbl = RelaxedCastMirrorTable::default();
        tbl.register_mirror(0x1000, 28, 101);
        tbl.register_mirror(0x1000, 29, 102);
        assert_eq!(tbl.mirrors_to_sync(0x1000), vec![101, 102]);
        assert_eq!(tbl.sync_count, 2);

        let heaps = [
            PooledHeapEntry {
                heap_id: 1,
                total_bytes: 100,
                live_bytes: 80,
                reusable_hole_bytes: 10,
            },
            PooledHeapEntry {
                heap_id: 2,
                total_bytes: 100,
                live_bytes: 20,
                reusable_hole_bytes: 60,
            },
            PooledHeapEntry {
                heap_id: 3,
                total_bytes: 100,
                live_bytes: 10,
                reusable_hole_bytes: 80,
            },
        ];
        // Used == budget (0 raw room), but reusable holes credit 150 bytes.
        assert_eq!(vram_room_with_pool_holes(300, 300, &heaps), 150);
        // Only sparse heaps (3 then 2) are drained; dense heap 1 is protected.
        assert_eq!(select_sparse_heaps_to_drain(&heaps), vec![3, 2]);
    }
}
