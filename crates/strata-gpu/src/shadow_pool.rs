//! Descriptor-slot immediate texture creation & first-list buffer sync (`1.10`),
//! decoupled `AlignedSlab` arena & unaligned `StructuredBuffer` / `RWBuffer` UAV fixes (`1.11`),
//! fence-quarantined `shadow::exact()` buffer pool (`1.12`),
//! copy-queue upload buffer reuse (`1.13`),
//! view invalidation & mirror drain before `Resource` drop (`1.15`),
//! aliasing barrier guard before aliased reuse (`1.16`),
//! translucent back-light clear when RT is off (`1.18`),
//! and RDNA4/RX 9000 dynamic raw view size clamping (`1.19`).

use std::collections::{HashMap, HashSet, VecDeque};

/// Whether translucent back-light clear after final gather (when RT is off) is active
/// (`STRATA_TRANSLUCENT_BACKLIGHT`, opt-out via `=1`, default clear enabled, `1.18`).
pub fn translucent_backlight_clear_enabled() -> bool {
    static CLEAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CLEAR.get_or_init(|| {
        crate::envx::var("STRATA_TRANSLUCENT_BACKLIGHT")
            .or_else(|_| crate::envx::var("SCARLETT_TRANSLUCENT_BACKLIGHT"))
            .ok()
            .is_none_or(|v| v.trim() != "1")
    })
}

/// Returns `true` if translucent back-light should be cleared after final gather (`1.18`).
#[inline]
pub fn should_clear_translucent_backlight(rt_active: bool) -> bool {
    !rt_active && translucent_backlight_clear_enabled()
}

/// Whether RDNA4 / RX 9000 dynamic raw view size clamping is enabled
/// (`STRATA_RAW_VIEW_CLAMP`, default on, `1.19`).
pub fn raw_view_clamp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_RAW_VIEW_CLAMP")
            .or_else(|_| crate::envx::var("SCARLETT_RAW_VIEW_CLAMP"))
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Bounds a dynamic raw buffer view to its host buffer size so RX 9000 / RDNA4
/// does not fault on out-of-bounds raw descriptors (`1.19`).
#[inline]
pub fn clamp_dynamic_raw_view_size(
    host_buffer_bytes: u64,
    view_offset: u64,
    requested_bytes: u64,
) -> u64 {
    if !raw_view_clamp_enabled() {
        return requested_bytes;
    }
    let available = host_buffer_bytes.saturating_sub(view_offset);
    requested_bytes.min(available)
}

/// Descriptor-slot write trigger for immediate texture creation and moved-texture
/// mip-level tracking (`1.10`).
#[derive(Debug, Default)]
pub struct ImmediateDescriptorTextureTracker {
    /// `slot_index -> (texture_va, resident_mip_mask)`
    slots: HashMap<u32, (u64, u32)>,
    immediate_creations: u64,
}

impl ImmediateDescriptorTextureTracker {
    /// Called immediately when a descriptor slot is written; returns `true` if a new
    /// texture creation was triggered immediately (eliminating gray stand-in delay).
    pub fn on_descriptor_slot_write(
        &mut self,
        slot_index: u32,
        texture_va: u64,
        present_mip_mask: u32,
    ) -> bool {
        let prev = self
            .slots
            .insert(slot_index, (texture_va, present_mip_mask));
        let created = prev.is_none_or(|(old_va, _)| old_va != texture_va);
        if created {
            self.immediate_creations += 1;
        }
        created
    }

    /// Updates a moved texture's mip mask to only the mip levels present at its new placement.
    pub fn on_texture_moved(
        &mut self,
        old_va: u64,
        new_va: u64,
        new_present_mip_mask: u32,
    ) -> usize {
        let mut updated = 0usize;
        for (va, mip_mask) in self.slots.values_mut() {
            if *va == old_va {
                *va = new_va;
                *mip_mask = new_present_mip_mask;
                updated += 1;
            }
        }
        updated
    }

    pub fn slot_state(&self, slot_index: u32) -> Option<(u64, u32)> {
        self.slots.get(&slot_index).copied()
    }

    pub fn immediate_creations(&self) -> u64 {
        self.immediate_creations
    }
}

/// Synchronizes heap buffer views with the *first list submitted* that reads them
/// rather than whichever worker thread translated first (`1.10`).
#[derive(Debug, Default)]
pub struct FirstSubmittedListSync {
    /// `buffer_va -> lowest submit_order that reads it`
    first_reader_submit_order: HashMap<u64, u64>,
}

impl FirstSubmittedListSync {
    pub fn note_reader(&mut self, buffer_va: u64, submit_order: u64) {
        self.first_reader_submit_order
            .entry(buffer_va)
            .and_modify(|cur| *cur = (*cur).min(submit_order))
            .or_insert(submit_order);
    }

    pub fn sync_target_submit_order(&self, buffer_va: u64) -> Option<u64> {
        self.first_reader_submit_order.get(&buffer_va).copied()
    }
}

/// Decoupled `AlignedSlab` arena that sub-allocates aligned host-visible slices,
/// sealing `ShadowLoose`/`CompanionState` use-after-free (`1.11`).
#[derive(Debug)]
pub struct AlignedSlabArena {
    slab_bytes: usize,
    slabs: Vec<Vec<u8>>,
    cursor: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabAllocation {
    pub slab_index: usize,
    pub offset: usize,
    pub len: usize,
}

impl AlignedSlabArena {
    pub fn new(slab_bytes: usize) -> Self {
        let slab_bytes = slab_bytes.max(4096);
        Self {
            slab_bytes,
            slabs: vec![vec![0u8; slab_bytes]],
            cursor: 0,
        }
    }

    pub fn alloc(&mut self, len: usize, align: usize) -> SlabAllocation {
        let align = align.max(1).next_power_of_two();
        let aligned = (self.cursor + align - 1) & !(align - 1);
        if aligned + len > self.slab_bytes {
            let new_size = self.slab_bytes.max(len);
            self.slabs.push(vec![0u8; new_size]);
            self.cursor = len;
            return SlabAllocation {
                slab_index: self.slabs.len() - 1,
                offset: 0,
                len,
            };
        }
        self.cursor = aligned + len;
        SlabAllocation {
            slab_index: self.slabs.len() - 1,
            offset: aligned,
            len,
        }
    }

    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }
}

/// Sanitized descriptor view for unaligned `StructuredBuffer` and PSV0 `RWBuffer` UAV atomics (`1.11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SanitizedBufferView {
    pub base_va: u64,
    pub byte_offset: u64,
    pub stride: u32,
    pub element_count: u32,
    pub is_raw_fallback: bool,
}

/// Prevents unaligned `StructuredBuffer` descriptors from collapsing to NULL by
/// falling back to a byte-addressed raw view while preserving offset & size (`1.11`).
pub fn sanitize_structured_buffer_view(
    base_va: u64,
    byte_offset: u64,
    stride: u32,
    element_count: u32,
) -> Option<SanitizedBufferView> {
    if base_va == 0 || stride == 0 || element_count == 0 {
        return None;
    }
    let aligned = byte_offset % u64::from(stride) == 0;
    Some(SanitizedBufferView {
        base_va,
        byte_offset,
        stride: if aligned { stride } else { 4 },
        element_count: if aligned {
            element_count
        } else {
            (u64::from(element_count).saturating_mul(u64::from(stride)) / 4) as u32
        },
        is_raw_fallback: !aligned,
    })
}

/// Fence-quarantined exact-size shadow upload buffer pool (`1.12`).
#[derive(Debug, Default)]
pub struct ShadowExactPool {
    quarantined: VecDeque<(u64, Vec<u8>)>,
    ready: HashMap<usize, Vec<Vec<u8>>>,
    recycled_hits: u64,
}

impl ShadowExactPool {
    /// Retires an exact-size shadow buffer behind `fence_value`.
    pub fn retire(&mut self, fence_value: u64, buf: Vec<u8>) {
        self.quarantined.push_back((fence_value, buf));
    }

    /// Reclaims all quarantined buffers whose GPU fence `<= completed_fence`.
    pub fn reclaim(&mut self, completed_fence: u64) -> usize {
        let mut reclaimed = 0usize;
        while let Some(&(fence, _)) = self.quarantined.front() {
            if fence <= completed_fence {
                let (_, buf) = self.quarantined.pop_front().unwrap();
                self.ready.entry(buf.len()).or_default().push(buf);
                reclaimed += 1;
            } else {
                break;
            }
        }
        reclaimed
    }

    /// Acquires an exact-size buffer from the recycled pool or allocates a fresh one.
    pub fn acquire_exact(&mut self, size: usize) -> Vec<u8> {
        if let Some(list) = self.ready.get_mut(&size)
            && let Some(buf) = list.pop()
        {
            self.recycled_hits += 1;
            return buf;
        }
        vec![0u8; size]
    }

    pub fn recycled_hits(&self) -> u64 {
        self.recycled_hits
    }
}

/// Reuses size-matching staging/upload buffers on the copy queue (`1.13`).
#[derive(Debug, Default)]
pub struct CopyQueueUploadPool {
    available: HashMap<usize, Vec<u64>>,
    next_handle: u64,
    reuses: u64,
}

impl CopyQueueUploadPool {
    pub fn acquire(&mut self, size_bytes: usize) -> u64 {
        if let Some(list) = self.available.get_mut(&size_bytes)
            && let Some(handle) = list.pop()
        {
            self.reuses += 1;
            return handle;
        }
        self.next_handle += 1;
        self.next_handle
    }

    pub fn release(&mut self, size_bytes: usize, handle: u64) {
        self.available.entry(size_bytes).or_default().push(handle);
    }

    pub fn reuses(&self) -> u64 {
        self.reuses
    }
}

/// Explicitly invalidates all descriptor views referencing a `Resource` and drains
/// mirror entries before dropping the underlying GPU resource (`1.15`).
#[derive(Debug, Default)]
pub struct ResourceDropSanitizer {
    /// `resource_id -> set of descriptor slot indices`
    views_by_resource: HashMap<u64, HashSet<u32>>,
    /// `resource_id -> mirror entry keys`
    mirrors_by_resource: HashMap<u64, Vec<u64>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceDropSummary {
    pub invalidated_views: usize,
    pub drained_mirrors: usize,
}

impl ResourceDropSanitizer {
    pub fn bind_view(&mut self, resource_id: u64, slot: u32) {
        self.views_by_resource
            .entry(resource_id)
            .or_default()
            .insert(slot);
    }

    pub fn register_mirror(&mut self, resource_id: u64, mirror_va: u64) {
        self.mirrors_by_resource
            .entry(resource_id)
            .or_default()
            .push(mirror_va);
    }

    /// Invalidates all views and drains all mirrors for `resource_id` prior to drop.
    pub fn prepare_drop(&mut self, resource_id: u64) -> ResourceDropSummary {
        let invalidated_views = self
            .views_by_resource
            .remove(&resource_id)
            .map_or(0, |s| s.len());
        let drained_mirrors = self
            .mirrors_by_resource
            .remove(&resource_id)
            .map_or(0, |v| v.len());
        ResourceDropSummary {
            invalidated_views,
            drained_mirrors,
        }
    }
}

/// Guards aliased transient resource reuse with an explicit aliasing barrier and
/// async refresh-buffer sync across queues (`1.16`).
#[derive(Debug, Default)]
pub struct AliasingBarrierGuard {
    /// `physical_page_id -> last active resource_id`
    last_owner_by_page: HashMap<u64, u64>,
    barriers_emitted: u64,
}

impl AliasingBarrierGuard {
    /// Checks whether activating `resource_id` on `physical_page_id` aliases a
    /// different prior owner, returning `true` when an explicit aliasing barrier
    /// + async refresh sync must be emitted.
    pub fn require_aliasing_barrier(&mut self, physical_page_id: u64, resource_id: u64) -> bool {
        let prev = self
            .last_owner_by_page
            .insert(physical_page_id, resource_id);
        let needs_barrier = prev.is_some_and(|old| old != resource_id);
        if needs_barrier {
            self.barriers_emitted += 1;
        }
        needs_barrier
    }

    pub fn barriers_emitted(&self) -> u64 {
        self.barriers_emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immediate_descriptor_trigger_and_first_list_sync() {
        let mut tracker = ImmediateDescriptorTextureTracker::default();
        assert!(tracker.on_descriptor_slot_write(7, 0x1000, 0b111));
        assert!(!tracker.on_descriptor_slot_write(7, 0x1000, 0b111));
        assert_eq!(tracker.on_texture_moved(0x1000, 0x2000, 0b011), 1);
        assert_eq!(tracker.slot_state(7), Some((0x2000, 0b011)));

        let mut sync = FirstSubmittedListSync::default();
        // Worker translated list 5 before list 2, but sync targets first submitted list (2).
        sync.note_reader(0x9000, 5);
        sync.note_reader(0x9000, 2);
        assert_eq!(sync.sync_target_submit_order(0x9000), Some(2));
    }

    #[test]
    fn aligned_slab_and_unaligned_structured_buffer_view() {
        let mut arena = AlignedSlabArena::new(4096);
        let a = arena.alloc(100, 64);
        let b = arena.alloc(100, 64);
        assert_eq!(a.offset, 0);
        assert_eq!(b.offset, 128);

        let view = sanitize_structured_buffer_view(0x1000, 4, 16, 10).unwrap();
        assert!(view.is_raw_fallback);
        assert_eq!(view.stride, 4);
        assert_eq!(view.element_count, 40);
    }

    #[test]
    fn shadow_exact_pool_and_copy_queue_reuse() {
        let mut pool = ShadowExactPool::default();
        let buf = pool.acquire_exact(1024);
        pool.retire(10, buf);
        assert_eq!(pool.reclaim(9), 0);
        assert_eq!(pool.reclaim(10), 1);
        let _reused = pool.acquire_exact(1024);
        assert_eq!(pool.recycled_hits(), 1);

        let mut copy_pool = CopyQueueUploadPool::default();
        let h1 = copy_pool.acquire(4096);
        copy_pool.release(4096, h1);
        let h2 = copy_pool.acquire(4096);
        assert_eq!(h1, h2);
        assert_eq!(copy_pool.reuses(), 1);
    }

    #[test]
    fn resource_drop_sanitizer_aliasing_guard_backlight_and_raw_clamp() {
        let mut drop_san = ResourceDropSanitizer::default();
        drop_san.bind_view(42, 1);
        drop_san.bind_view(42, 2);
        drop_san.register_mirror(42, 0x8000);
        let summary = drop_san.prepare_drop(42);
        assert_eq!(summary.invalidated_views, 2);
        assert_eq!(summary.drained_mirrors, 1);

        let mut alias = AliasingBarrierGuard::default();
        assert!(!alias.require_aliasing_barrier(100, 1));
        assert!(!alias.require_aliasing_barrier(100, 1));
        assert!(alias.require_aliasing_barrier(100, 2));
        assert_eq!(alias.barriers_emitted(), 1);

        assert!(should_clear_translucent_backlight(false));
        assert!(!should_clear_translucent_backlight(true));

        assert_eq!(clamp_dynamic_raw_view_size(1024, 512, 2048), 512);
        assert_eq!(clamp_dynamic_raw_view_size(1024, 2048, 256), 0);
    }
}

// ============================================================================
// 4.6 Configurable CPU-Mapped VRAM BAR Window Line
// (`STRATA_WINDOWS_BAR_LINE` / `WINDOWS_BAR_LINE`, default 80)
// ============================================================================

/// Default threshold for CPU-mapped device-local VRAM BAR windows (`4.6`).
pub const DEFAULT_WINDOWS_BAR_LINE: usize = 80;

/// Returns the configured CPU-mapped VRAM BAR window line (`4.6`).
pub fn windows_bar_line_from<F: Fn(&str) -> Option<String>>(get: F) -> usize {
    get("STRATA_WINDOWS_BAR_LINE")
        .or_else(|| get("WINDOWS_BAR_LINE"))
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_WINDOWS_BAR_LINE)
}

pub fn windows_bar_line() -> usize {
    windows_bar_line_from(|k| crate::envx::var(k).ok())
}

// ============================================================================
// 4.7 Shadow Memory Budget Counting Live Bytes Only (`by_address`)
// ============================================================================

/// Tracks live shadow placements keyed by guest VA (`by_address`) so shadow
/// budget accounting counts only currently live bytes rather than cumulative
/// ever-placed bytes, preventing premature eviction (`4.7`).
#[derive(Debug, Default, Clone)]
pub struct ShadowLiveBudget {
    by_address: HashMap<u64, u64>,
    live_bytes: u64,
    peak_live_bytes: u64,
    budget_bytes: u64,
}

impl ShadowLiveBudget {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            by_address: HashMap::new(),
            live_bytes: 0,
            peak_live_bytes: 0,
            budget_bytes,
        }
    }

    /// Records or replaces a live shadow placement at `va` of `bytes`.
    pub fn insert(&mut self, va: u64, bytes: u64) {
        if let Some(prev) = self.by_address.insert(va, bytes) {
            self.live_bytes = self.live_bytes.saturating_sub(prev);
        }
        self.live_bytes = self.live_bytes.saturating_add(bytes);
        self.peak_live_bytes = self.peak_live_bytes.max(self.live_bytes);
    }

    /// Removes a live shadow placement at `va`.
    pub fn remove(&mut self, va: u64) -> Option<u64> {
        let removed = self.by_address.remove(&va)?;
        self.live_bytes = self.live_bytes.saturating_sub(removed);
        Some(removed)
    }

    pub fn live_bytes(&self) -> u64 {
        self.live_bytes
    }

    pub fn peak_live_bytes(&self) -> u64 {
        self.peak_live_bytes
    }

    pub fn live_count(&self) -> usize {
        self.by_address.len()
    }

    pub fn is_over_budget(&self) -> bool {
        self.budget_bytes > 0 && self.live_bytes > self.budget_bytes
    }

    pub fn over_budget_bytes(&self) -> u64 {
        self.live_bytes.saturating_sub(self.budget_bytes)
    }
}

// ============================================================================
// 4.11 Fused / Wide Shadow Under-Diff Scanning
// (`STRATA_UNDER_FUSED`, `STRATA_UNDER_WIDE`, `STRATA_UNDER_THREADS`, `STRATA_UNDER_WORDS`)
// ============================================================================

/// Configuration for fused / wide shadow under-diff scanning (`4.11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowUnderDiffConfig {
    pub fused: bool,
    pub wide: bool,
    pub threads: usize,
    pub words_per_chunk: usize,
}

impl Default for ShadowUnderDiffConfig {
    fn default() -> Self {
        Self {
            fused: true,
            wide: true,
            threads: 4,
            words_per_chunk: 1024,
        }
    }
}

impl ShadowUnderDiffConfig {
    pub fn parse_from<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let first = |a: &str, b: &str| get(a).or_else(|| get(b));
        let bool_or = |a: &str, b: &str, def: bool| match first(a, b).as_deref().map(str::trim) {
            Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            _ => def,
        };
        let usize_or = |a: &str, b: &str, def: usize| {
            first(a, b)
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(def)
        };
        let def = Self::default();
        Self {
            fused: bool_or("STRATA_UNDER_FUSED", "VESPER_UNDER_FUSED", def.fused),
            wide: bool_or("STRATA_UNDER_WIDE", "VESPER_UNDER_WIDE", def.wide),
            threads: usize_or("STRATA_UNDER_THREADS", "VESPER_UNDER_THREADS", def.threads),
            words_per_chunk: usize_or(
                "STRATA_UNDER_WORDS",
                "VESPER_UNDER_WORDS",
                def.words_per_chunk,
            ),
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }
}

/// Scans `current` against `under_shadow` using 64-bit wide word comparison
/// (when `cfg.wide`) and optionally fuses the shadow update in the same pass
/// (when `cfg.fused`), returning coalesced dirty byte ranges `(start, end)` (`4.11`).
pub fn scan_shadow_under_diff(
    current: &[u8],
    under_shadow: &mut [u8],
    cfg: ShadowUnderDiffConfig,
) -> Vec<(usize, usize)> {
    let len = current.len().min(under_shadow.len());
    if len == 0 {
        return Vec::new();
    }
    let step = if cfg.wide { 8 } else { 4 };
    let aligned_len = (len / step) * step;
    let mut dirty: Vec<(usize, usize)> = Vec::new();

    let mut off = 0usize;
    while off < aligned_len {
        if current[off..off + step] != under_shadow[off..off + step] {
            if cfg.fused {
                under_shadow[off..off + step].copy_from_slice(&current[off..off + step]);
            }
            if let Some(last) = dirty.last_mut()
                && last.1 == off
            {
                last.1 = off + step;
            } else {
                dirty.push((off, off + step));
            }
        }
        off += step;
    }
    for i in aligned_len..len {
        if current[i] != under_shadow[i] {
            if cfg.fused {
                under_shadow[i] = current[i];
            }
            if let Some(last) = dirty.last_mut()
                && last.1 == i
            {
                last.1 = i + 1;
            } else {
                dirty.push((i, i + 1));
            }
        }
    }
    dirty
}

#[cfg(test)]
mod shadow_category4_tests {
    use super::*;

    #[test]
    fn windows_bar_line_defaults_and_overrides() {
        assert_eq!(windows_bar_line_from(|_| None), 80);
        assert_eq!(
            windows_bar_line_from(|k| (k == "WINDOWS_BAR_LINE").then(|| "128".into())),
            128
        );
        assert_eq!(
            windows_bar_line_from(|k| (k == "STRATA_WINDOWS_BAR_LINE").then(|| "64".into())),
            64
        );
    }

    #[test]
    fn shadow_live_budget_counts_live_bytes_only() {
        let mut budget = ShadowLiveBudget::new(4096);
        budget.insert(0x1000, 2048);
        budget.insert(0x2000, 2048);
        assert!(!budget.is_over_budget());
        // Replacing existing VA does not double-count
        budget.insert(0x1000, 1024);
        assert_eq!(budget.live_bytes(), 3072);
        // Removing frees live bytes
        assert_eq!(budget.remove(0x2000), Some(2048));
        assert_eq!(budget.live_bytes(), 1024);
        assert_eq!(budget.peak_live_bytes(), 4096);
    }

    #[test]
    fn shadow_under_diff_fused_and_wide_scan() {
        let cfg = ShadowUnderDiffConfig::parse_from(|k| match k {
            "STRATA_UNDER_FUSED" => Some("1".into()),
            "STRATA_UNDER_WIDE" => Some("1".into()),
            "STRATA_UNDER_THREADS" => Some("2".into()),
            "STRATA_UNDER_WORDS" => Some("512".into()),
            _ => None,
        });
        assert!(cfg.fused && cfg.wide);
        assert_eq!(cfg.threads, 2);
        assert_eq!(cfg.words_per_chunk, 512);

        let mut cur = vec![0u8; 64];
        let mut shadow = vec![0u8; 64];
        cur[8] = 0xAA;
        cur[16] = 0xBB;
        let ranges = scan_shadow_under_diff(&cur, &mut shadow, cfg);
        assert_eq!(ranges, vec![(8, 24)]);
        // Fused mode updated shadow in-place
        assert_eq!(shadow, cur);
        assert!(scan_shadow_under_diff(&cur, &mut shadow, cfg).is_empty());
    }
}
