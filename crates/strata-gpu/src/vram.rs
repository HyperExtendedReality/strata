//! 64 KiB Sparse Tile Pool for Console-Aliased Render Targets, Depth & UAVs.
//!
//! Xbox Series X|S titles place transient render targets and UAV textures at
//! overlapping console virtual addresses and expect them to alias the same
//! physical memory. Backed by Vulkan sparse residency (`vkQueueBindSparse`),
//! each 64 KiB console page maps to exactly one 64 KiB VRAM tile shared by
//! every target covering that address—keeping VRAM ~3 GB instead of 15+ GB.

#[allow(unused_imports)]
use crate::memcount::Counted as _;
use std::collections::HashMap;

pub const TILE_BYTES: u64 = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileId(pub u32);

#[derive(Debug)]
struct TileEntry {
    tile: TileId,
    ref_count: u32,
}

/// Idle grace window (`IDLE_US = 2s`) before issuing `vkQueueBindSparse` unmaps
/// for unreferenced sparse chunks, eliminating frame-to-frame bind/unbind churn.
pub const SPARSE_UNMAP_IDLE_US: u64 = 2_000_000;

/// Hysteresis tracker that defers `vkQueueBindSparse` unmaps until a sparse
/// page/chunk has remained unreferenced for at least [`SPARSE_UNMAP_IDLE_US`] (2s).
#[derive(Debug, Default, Clone)]
pub struct SparseIdleUnmapQueue {
    idle_since_us: HashMap<u64, u64>,
}

impl SparseIdleUnmapQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks `key` (page index or resource VA) as unreferenced starting at `now_us`.
    pub fn mark_idle(&mut self, key: u64, now_us: u64) {
        self.idle_since_us.entry(key).or_insert(now_us);
    }

    /// Cancels a pending idle unmap when `key` is referenced again before the
    /// 2-second grace window expires. Returns `true` if a pending unmap was canceled.
    pub fn touch_active(&mut self, key: u64) -> bool {
        self.idle_since_us.remove(&key).is_some()
    }

    /// Drains all keys whose idle duration has reached [`SPARSE_UNMAP_IDLE_US`].
    pub fn drain_ready_unmaps(&mut self, now_us: u64) -> Vec<u64> {
        let mut ready: Vec<u64> = self
            .idle_since_us
            .iter()
            .filter_map(|(&key, &since)| {
                (now_us.saturating_sub(since) >= SPARSE_UNMAP_IDLE_US).then_some(key)
            })
            .collect();
        ready.sort_unstable();
        for key in &ready {
            self.idle_since_us.remove(key);
        }
        ready
    }

    pub fn pending_count(&self) -> usize {
        self.idle_since_us.len()
    }
}

/// Pure-logic 64 KiB page-to-VRAM-tile allocator (decoupled from Vulkan handles for unit testing).
#[derive(Debug, Default)]
pub struct SparseTilePool {
    next_tile: u32,
    free_tiles: Vec<TileId>,
    /// Console 64 KiB page index (`console_va >> 16`) -> active VRAM tile.
    mapped: HashMap<u64, TileEntry>,
    tile_refs: HashMap<TileId, usize>,
    heap_tiles: HashMap<(u64, u32), TileId>,
    pub idle_unmaps: SparseIdleUnmapQueue,
    pub eviction_policy: RoomWeightedEvictionPolicy,
}

impl SparseTilePool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when >50% of allocated pool tiles are free and the sparse
    /// pool should be drained to reclaim VRAM headroom.
    pub fn should_drain_pool(&self) -> bool {
        let total_bytes = u64::from(self.next_tile) * TILE_BYTES;
        let free_bytes = (self.free_tiles.len() as u64) * TILE_BYTES;
        self.eviction_policy
            .should_drain_sparse_pool(free_bytes, total_bytes)
    }

    /// Computes the city VRAM reservation in MiB for the given adapter budget.
    pub fn city_reservation_mib(&self, budget_mib: u64) -> u64 {
        self.eviction_policy.city_reservation_mib(budget_mib)
    }

    /// Selects the tightest non-resting free hole in a pool for `requested_bytes`.
    pub fn select_hole(&self, holes: &[PoolHole], requested_bytes: u64) -> Option<usize> {
        select_tightest_hole(holes, requested_bytes)
    }

    /// Acquire (or alias) all 64 KiB tiles covering `[console_va, console_va + size_bytes)`.
    pub fn acquire_range(&mut self, console_va: u64, size_bytes: u64) -> Vec<(u64, TileId)> {
        let Some(end) = size_bytes
            .checked_sub(1)
            .and_then(|n| console_va.checked_add(n))
        else {
            return Default::default();
        };
        let first_page = console_va / TILE_BYTES;
        let last_page = end / TILE_BYTES;
        let mut out = Vec::with_capacity((last_page - first_page + 1) as usize);

        for page in first_page..=last_page {
            self.idle_unmaps.touch_active(page);
            if !self.mapped.contains_key(&page) {
                let tile = self.new_tile();
                self.mapped.insert(page, TileEntry { tile, ref_count: 0 });
            }
            let entry = self.mapped.get_mut(&page).unwrap();
            entry.ref_count += 1;
            out.push((page, entry.tile));
        }

        out
    }

    /// Decrements refcounts for `[console_va, console_va + size_bytes)`, deferring
    /// actual tile unmapping for 2 seconds ([`SPARSE_UNMAP_IDLE_US`]) when a page's
    /// refcount reaches 0 so short-lived re-uses avoid `vkQueueBindSparse` churn.
    pub fn release_range_deferred(&mut self, console_va: u64, size_bytes: u64, now_us: u64) {
        let Some(end) = size_bytes
            .checked_sub(1)
            .and_then(|n| console_va.checked_add(n))
        else {
            return;
        };
        let first_page = console_va / TILE_BYTES;
        let last_page = end / TILE_BYTES;

        for page in first_page..=last_page {
            if let Some(entry) = self.mapped.get_mut(&page) {
                entry.ref_count = entry.ref_count.saturating_sub(1);
                if entry.ref_count == 0 {
                    self.idle_unmaps.mark_idle(page, now_us);
                }
            }
        }
    }

    /// Unmaps and returns tiles for all pages that have been idle for at least
    /// [`SPARSE_UNMAP_IDLE_US`] (2s). Returns the list of unmapped page indices.
    pub fn flush_idle_unmaps(&mut self, now_us: u64) -> Vec<u64> {
        let ready = self.idle_unmaps.drain_ready_unmaps(now_us);
        let mut unmapped = Vec::with_capacity(ready.len());
        for page in ready {
            if let Some(entry) = self.mapped.get(&page)
                && entry.ref_count == 0
            {
                let tile = entry.tile;
                self.mapped.remove(&page);
                self.release_tile(tile);
                unmapped.push(page);
            }
        }
        unmapped
    }

    /// Release a target's references to `[console_va, console_va + size_bytes)`.
    /// Tiles whose refcount hits 0 return to the free pool for reuse.
    pub fn release_range(&mut self, console_va: u64, size_bytes: u64) {
        let Some(end) = size_bytes
            .checked_sub(1)
            .and_then(|n| console_va.checked_add(n))
        else {
            return Default::default();
        };
        let first_page = console_va / TILE_BYTES;
        let last_page = end / TILE_BYTES;

        for page in first_page..=last_page {
            if let Some(entry) = self.mapped.get_mut(&page) {
                entry.ref_count = entry.ref_count.saturating_sub(1);
                if entry.ref_count == 0 {
                    let tile = entry.tile;
                    self.mapped.remove(&page);
                    self.release_tile(tile);
                }
            }
        }
    }

    fn new_tile(&mut self) -> TileId {
        let tile = self.free_tiles.pop().unwrap_or_else(|| {
            let id = TileId(self.next_tile);
            self.next_tile += 1;
            id
        });
        self.tile_refs.insert(tile, 1);
        tile
    }

    /// Install mappings into a logical heap, retaining backing across unmaps.
    pub fn map_heap_range(
        &mut self,
        base: u64,
        tile_count: u32,
        heap: u64,
        heap_start: u32,
    ) -> usize {
        self.map_heap_range_with_reuse(base, tile_count, heap, heap_start, false)
    }

    pub fn map_heap_range_with_reuse(
        &mut self,
        base: u64,
        tile_count: u32,
        heap: u64,
        heap_start: u32,
        reuse_single_tile: bool,
    ) -> usize {
        let first = base / TILE_BYTES;
        let count = u64::from(tile_count)
            .min(u64::MAX / TILE_BYTES - first + 1)
            .min(if reuse_single_tile {
                u64::MAX
            } else {
                u64::from(u32::MAX - heap_start) + 1
            });
        for index in 0..count {
            let page = first + index;
            let key = (
                heap,
                heap_start + if reuse_single_tile { 0 } else { index as u32 },
            );
            let tile = if let Some(&tile) = self.heap_tiles.get(&key) {
                tile
            } else {
                let tile = self.new_tile();
                self.heap_tiles.insert(key, tile);
                tile
            };
            *self.tile_refs.get_mut(&tile).unwrap() += 1;
            if let Some(old) = self.mapped.insert(page, TileEntry { tile, ref_count: 1 }) {
                self.release_tile(old.tile);
            }
        }
        count as usize
    }

    pub fn release_heap(&mut self, heap: u64) {
        let keys: Vec<_> = self
            .heap_tiles
            .keys()
            .copied()
            .filter(|&(id, _)| id == heap)
            .collect();
        for key in keys {
            let tile = self.heap_tiles.remove(&key).unwrap();
            self.release_tile(tile);
        }
    }

    fn release_tile(&mut self, tile: TileId) {
        let pages = self.tile_refs.get_mut(&tile).expect("a page owns the tile");
        *pages -= 1;
        if *pages == 0 {
            self.tile_refs.remove(&tile);
            self.free_tiles.push(tile);
        }
    }

    /// Install a binding once. Repeating a mapping does not add owners.
    pub fn map_range(&mut self, base: u64, tile_count: u32) -> usize {
        let first = base / TILE_BYTES;
        let mut mapped = 0;
        for index in 0..u64::from(tile_count) {
            let Some(address) = (first + index).checked_mul(TILE_BYTES) else {
                break;
            };
            if !self.mapped.contains_key(&(first + index)) {
                self.acquire_range(address, TILE_BYTES);
            }
            mapped += 1;
        }
        mapped
    }

    /// Snapshot bindings before replacing any destinations, including overlapping copies.
    pub fn copy_range(&mut self, dst: u64, src: u64, tile_count: u32) -> usize {
        let dst = dst / TILE_BYTES;
        let src = src / TILE_BYTES;
        let max_page = u64::MAX / TILE_BYTES;
        let count = u64::from(tile_count)
            .min(max_page - dst + 1)
            .min(max_page - src + 1);
        let bindings: Vec<_> = (0..count)
            .map(|index| self.mapped.get(&(src + index)).map(|entry| entry.tile))
            .collect();
        // Retain every incoming tile before dropping a possibly overlapping destination.
        for tile in bindings.iter().flatten() {
            *self.tile_refs.get_mut(tile).unwrap() += 1;
        }
        let mut mapped = 0;
        for (index, tile) in bindings.into_iter().enumerate() {
            let page = dst + index as u64;
            let previous = self.mapped.remove(&page);
            if let Some(tile) = tile {
                let ref_count = previous.as_ref().map_or(1, |entry| entry.ref_count);
                self.mapped.insert(page, TileEntry { tile, ref_count });
                mapped += 1;
            }
            if let Some(previous) = previous {
                self.release_tile(previous.tile);
            }
        }
        mapped
    }

    pub fn active_tile_count(&self) -> usize {
        self.tile_refs.len()
    }

    pub fn active_vram_bytes(&self) -> u64 {
        self.tile_refs.len() as u64 * TILE_BYTES
    }
}

// ============================================================================
// Active VRAM Budget Polling, 8%-Gap Hysteresis, Fullest-First & Low-VRAM Profile
// ============================================================================

/// Minimum percentage-point gap between the drain target and admission ceiling.
pub const LEAST_VRAM_GAP: u64 = 3;
/// Default drain target (%) when 8%-gap hysteresis is enabled.
pub const DEFAULT_VRAM_TARGET_PERCENT: u64 = 85;
/// Default admission ceiling (%) when 8%-gap hysteresis is enabled.
pub const DEFAULT_VRAM_ROOM_PERCENT: u64 = 93;
/// Active budget poll interval when the OS budget recently changed.
pub const VRAM_POLL_CHANGED_MS: u64 = 100;
/// Steady-state budget poll interval.
pub const VRAM_POLL_STEADY_MS: u64 = 1000;

/// Hardware VRAM tier profile (4 GB / 8 GB / 12 GB standard / 16 GB high-VRAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramProfile {
    LowVram4Gb,
    LowVram8Gb,
    Standard,
    /// Dedicated 16 GB+ VRAM budget tier (4.12).
    HighVram16Gb,
}

/// Maps total adapter VRAM (GiB) to its dedicated residency budget tier (`4`, `8`, `12`, `16` GiB).
pub const fn vram_budget_tier_gib(total_vram_gib: u64) -> u64 {
    if total_vram_gib >= 16 {
        16
    } else if total_vram_gib >= 12 {
        12
    } else if total_vram_gib >= 8 {
        8
    } else {
        4
    }
}

impl VramProfile {
    pub const fn from_budget_bytes(budget_bytes: u64) -> Self {
        const GIB: u64 = 1 << 30;
        if budget_bytes <= 4 * GIB {
            Self::LowVram4Gb
        } else if budget_bytes <= 8 * GIB {
            Self::LowVram8Gb
        } else if budget_bytes >= 14 * GIB {
            Self::HighVram16Gb
        } else {
            Self::Standard
        }
    }

    /// Default `(target_percent, room_percent)` maintaining an 8%-point hysteresis gap.
    pub const fn default_watermarks(self, gap_enabled: bool) -> VramWatermarks {
        if !gap_enabled {
            return VramWatermarks {
                target_percent: 90,
                room_percent: 90,
            };
        }
        match self {
            Self::LowVram4Gb => VramWatermarks {
                target_percent: 78,
                room_percent: 86,
            },
            Self::LowVram8Gb => VramWatermarks {
                target_percent: 82,
                room_percent: 90,
            },
            Self::Standard => VramWatermarks {
                target_percent: DEFAULT_VRAM_TARGET_PERCENT,
                room_percent: DEFAULT_VRAM_ROOM_PERCENT,
            },
            Self::HighVram16Gb => VramWatermarks {
                target_percent: 88,
                room_percent: 95,
            },
        }
    }
}

/// Drain target and admission ceiling percentages of the active VRAM budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramWatermarks {
    pub target_percent: u64,
    pub room_percent: u64,
}

impl VramWatermarks {
    /// Computes clamped watermarks enforcing at least [`LEAST_VRAM_GAP`] points
    /// between `target_percent` and `room_percent` when `gap_enabled` is true.
    pub fn resolve(
        profile: VramProfile,
        gap_enabled: bool,
        target_override: Option<u64>,
        room_override: Option<u64>,
    ) -> Self {
        let base = profile.default_watermarks(gap_enabled);
        let target = target_override.unwrap_or(base.target_percent).clamp(60, 94);
        let mut room = room_override.unwrap_or(base.room_percent).clamp(50, 97);
        if gap_enabled {
            room = room.max(target.saturating_add(LEAST_VRAM_GAP)).min(97);
        }
        Self {
            target_percent: target,
            room_percent: room,
        }
    }
}

/// Summary of a texture/memory block for fullest-first placement and sparsest-first draining.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramBlockInfo {
    pub id: u64,
    pub capacity_bytes: u64,
    pub live_bytes: u64,
    pub free_bytes: u64,
}

/// Active VRAM budget poller with 8%-gap hysteresis and block-draining helpers.
#[derive(Debug, Clone)]
pub struct VramBudgetPolicy {
    pub budget_bytes: u64,
    pub used_bytes: u64,
    pub profile: VramProfile,
    pub watermarks: VramWatermarks,
    pub budget_changed_recently: bool,
    last_poll_ms: u64,
}

impl VramBudgetPolicy {
    pub fn new(budget_bytes: u64, gap_enabled: bool) -> Self {
        let profile = VramProfile::from_budget_bytes(budget_bytes);
        let watermarks = VramWatermarks::resolve(profile, gap_enabled, None, None);
        Self {
            budget_bytes,
            used_bytes: 0,
            profile,
            watermarks,
            budget_changed_recently: false,
            last_poll_ms: 0,
        }
    }

    /// Returns `true` when it is time to re-poll the OS/Vulkan VRAM budget.
    pub fn poll_due(&self, now_ms: u64) -> bool {
        let interval = if self.budget_changed_recently {
            VRAM_POLL_CHANGED_MS
        } else {
            VRAM_POLL_STEADY_MS
        };
        now_ms.saturating_sub(self.last_poll_ms) >= interval
    }

    /// Records a newly polled budget and usage snapshot.
    pub fn update_sample(&mut self, now_ms: u64, budget_bytes: u64, used_bytes: u64) {
        self.budget_changed_recently = budget_bytes != self.budget_bytes;
        self.budget_bytes = budget_bytes;
        self.used_bytes = used_bytes;
        self.last_poll_ms = now_ms;
    }

    /// Usage percentage (`0..=100+`).
    pub fn usage_percent(&self) -> u64 {
        if self.budget_bytes == 0 {
            return 100;
        }
        self.used_bytes.saturating_mul(100) / self.budget_bytes
    }

    /// Whether background draining should evict sparse blocks toward `target_percent`.
    pub fn should_drain(&self) -> bool {
        self.usage_percent() > self.watermarks.target_percent
    }

    /// Whether new texture allocations still have room below `room_percent`.
    pub fn can_admit_texture(&self) -> bool {
        self.usage_percent() < self.watermarks.room_percent
    }

    /// Picks the **fullest** block that still has at least `needed_bytes` free,
    /// concentrating allocations so sparse blocks naturally drain to empty.
    pub fn fullest_first_block(blocks: &[VramBlockInfo], needed_bytes: u64) -> Option<usize> {
        blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.free_bytes >= needed_bytes)
            .max_by_key(|(_, b)| b.live_bytes)
            .map(|(idx, _)| idx)
    }

    /// Orders block indices for eviction: sparsest (fewest `live_bytes`) first
    /// so entire blocks can be emptied and returned to VRAM.
    pub fn drain_order(blocks: &[VramBlockInfo]) -> Vec<usize> {
        let mut indices: Vec<usize> = (0..blocks.len())
            .filter(|&i| blocks[i].live_bytes > 0)
            .collect();
        indices.sort_by_key(|&i| blocks[i].live_bytes);
        indices
    }
}

/// Per-heap-class VRAM residency priority (M5). Higher priority stays resident
/// longer under VRAM pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeapClass {
    RenderTarget,
    DepthStencil,
    UavBuffer,
    StaticMesh,
    StreamedTexture,
    Scratch,
    StagingUpload,
}

impl HeapClass {
    /// Residency priority (`0..=255`, higher = more important to keep resident).
    pub const fn residency_priority(self) -> u8 {
        match self {
            Self::RenderTarget | Self::DepthStencil => 240,
            Self::UavBuffer => 200,
            Self::StaticMesh => 160,
            Self::StreamedTexture => 100,
            Self::Scratch => 60,
            Self::StagingUpload => 20,
        }
    }
}

/// Host-pressure-aware VRAM & staging budget rules (M5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPressureBudget {
    /// Reserved VRAM headroom for texture copies (512 MiB).
    pub texture_copy_headroom_bytes: u64,
    /// Local VRAM reservation (2 GiB headroom on >= 16 GiB GPUs, 512 MiB otherwise).
    pub local_vram_headroom_bytes: u64,
    /// Maximum staging blocks (2 on <= 32 GiB host RAM, 4 otherwise).
    pub max_staging_blocks: usize,
    /// Shadow window slice size (256 KiB on < 24 GiB RAM hosts, 1 MiB otherwise).
    pub shadow_window_slice_bytes: usize,
}

impl HostPressureBudget {
    pub const VRAM_TEXTURE_COPY_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
    pub const LARGE_GPU_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

    pub const fn compute(total_vram_bytes: u64, total_host_ram_bytes: u64) -> Self {
        const GIB: u64 = 1 << 30;
        let local_vram_headroom_bytes = if total_vram_bytes >= 16 * GIB {
            Self::LARGE_GPU_HEADROOM_BYTES
        } else {
            Self::VRAM_TEXTURE_COPY_HEADROOM_BYTES
        };
        let max_staging_blocks = if total_host_ram_bytes <= 32 * GIB {
            2
        } else {
            4
        };
        let shadow_window_slice_bytes = if total_host_ram_bytes < 24 * GIB {
            256 * 1024
        } else {
            1024 * 1024
        };
        Self {
            texture_copy_headroom_bytes: Self::VRAM_TEXTURE_COPY_HEADROOM_BYTES,
            local_vram_headroom_bytes,
            max_staging_blocks,
            shadow_window_slice_bytes,
        }
    }

    /// Effective usable local VRAM budget after subtracting local headroom.
    pub const fn usable_vram_bytes(&self, total_vram_bytes: u64) -> u64 {
        total_vram_bytes.saturating_sub(self.local_vram_headroom_bytes)
    }
}

/// 4 GB / 8 GB Low-VRAM & Series S auto-profile defaults (M10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LowVramAutoProfile {
    pub profile: VramProfile,
    /// Maximum texture dimension cap (`256` on 4 GB, `512` on 8 GB, `0` = uncapped).
    pub max_dim: u32,
    /// Shadow/streaming window size in KiB (`256` on 4 GB / 8 GB, `1024` on Standard).
    pub window_kb: u32,
    /// Window idle trim timeout in milliseconds (`1000` on 4 GB, `2000` on 8 GB, `5000` on Standard).
    pub window_idle_ms: u64,
    /// Pipeline/texture library idle trim timeout in milliseconds (`15000` on 4 GB / 8 GB, `60000` on Standard).
    pub library_idle_ms: u64,
    /// Whether Xbox Series S fallback defaults are active (`<= 6 GiB` VRAM or forced).
    pub series_s_fallback: bool,
}

impl LowVramAutoProfile {
    pub const fn detect(vram_bytes: u64, force_series_s: bool) -> Self {
        const GIB: u64 = 1 << 30;
        let profile = VramProfile::from_budget_bytes(vram_bytes);
        let series_s_fallback = force_series_s || vram_bytes <= 6 * GIB;
        match profile {
            VramProfile::LowVram4Gb => Self {
                profile,
                max_dim: 256,
                window_kb: 256,
                window_idle_ms: 1000,
                library_idle_ms: 15_000,
                series_s_fallback,
            },
            VramProfile::LowVram8Gb => Self {
                profile,
                max_dim: 512,
                window_kb: 256,
                window_idle_ms: 2000,
                library_idle_ms: 15_000,
                series_s_fallback,
            },
            VramProfile::Standard | VramProfile::HighVram16Gb => Self {
                profile,
                max_dim: 0,
                window_kb: 1024,
                window_idle_ms: 5000,
                library_idle_ms: 60_000,
                series_s_fallback,
            },
        }
    }

    /// Reads optional `STRATA_CARD_WINDOW_IDLE_MS`
    /// override for card window idle eviction timeout.
    pub fn card_window_idle_ms_override() -> Option<u64> {
        crate::envx::var("STRATA_CARD_WINDOW_IDLE_MS")
            .or_else(|_| crate::envx::var("CARD_WINDOW_IDLE_MS"))
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    }

    /// Detects the low-VRAM profile and applies `STRATA_CARD_WINDOW_IDLE_MS`
    /// and `STRATA_TEXTURE_MAX` environment overrides if set.
    pub fn detect_with_env(vram_bytes: u64, force_series_s: bool) -> Self {
        let mut p = Self::detect(vram_bytes, force_series_s);
        if let Some(ms) = Self::card_window_idle_ms_override() {
            p.window_idle_ms = ms;
        }
        if let Some(cap) = texture_max_dim_override() {
            p.max_dim = cap;
        }
        p
    }
}

/// Optional `STRATA_TEXTURE_MAX` / `TEXTURE_MAX` texture dimension cap (e.g. 512 or 1024).
pub fn texture_max_dim_override() -> Option<u32> {
    crate::envx::var("STRATA_TEXTURE_MAX")
        .or_else(|_| crate::envx::var("TEXTURE_MAX"))
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&v| v > 0)
}

/// Optional `STRATA_TEXTURE_KEEP_PERCENT` / `TEXTURE_KEEP_PERCENT` (clamped to `40..=95`).
pub fn texture_keep_percent_from_env() -> u32 {
    crate::envx::var("STRATA_TEXTURE_KEEP_PERCENT")
        .or_else(|_| crate::envx::var("TEXTURE_KEEP_PERCENT"))
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(80)
        .clamp(40, 95)
}

/// Whether OS local VRAM reservation (`SetVideoMemoryReservation` /
/// `STRATA_ASK_RESERVATION` / `SCARLETT_ASK_RESERVATION`) is enabled.
pub fn ask_vram_reservation_enabled() -> bool {
    crate::envx::var("STRATA_ASK_RESERVATION")
        .or_else(|_| crate::envx::var("SCARLETT_ASK_RESERVATION"))
        .ok()
        .is_some_and(|v| v.trim() != "0" && !v.trim().is_empty())
}

/// OS local VRAM reservation state (`SetVideoMemoryReservation` / `SCARLETT_ASK_RESERVATION`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OsVramReservation {
    pub enabled: bool,
    pub requested_bytes: u64,
    pub granted_bytes: u64,
}

impl OsVramReservation {
    /// Request an OS local VRAM reservation clamped to 85% of `budget_bytes`.
    pub fn request(budget_bytes: u64, desired_bytes: u64) -> Self {
        let enabled = ask_vram_reservation_enabled();
        Self::request_with_flag(enabled, budget_bytes, desired_bytes)
    }

    pub fn request_with_flag(enabled: bool, budget_bytes: u64, desired_bytes: u64) -> Self {
        if !enabled || budget_bytes == 0 {
            return Self {
                enabled,
                requested_bytes: desired_bytes,
                granted_bytes: 0,
            };
        }
        let max_reservable = (budget_bytes.saturating_mul(85)) / 100;
        let granted = desired_bytes.min(max_reservable);
        Self {
            enabled: true,
            requested_bytes: desired_bytes,
            granted_bytes: granted,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_budget_policy_hysteresis_profiles_and_block_order() {
        let low4 = VramBudgetPolicy::new(4 << 30, true);
        assert_eq!(low4.profile, VramProfile::LowVram4Gb);
        assert_eq!(low4.watermarks.target_percent, 78);
        assert_eq!(low4.watermarks.room_percent, 86);

        let mut std_pol = VramBudgetPolicy::new(12 << 30, true);
        assert_eq!(std_pol.profile, VramProfile::Standard);
        // 88% is above target (85%) -> drain, but below room (93%) -> still admit!
        std_pol.update_sample(1000, 12 << 30, (12 << 30) * 88 / 100);
        assert!(std_pol.should_drain());
        assert!(std_pol.can_admit_texture());
        // Budget didn't change -> steady 1000ms poll interval
        assert!(!std_pol.poll_due(1500));
        assert!(std_pol.poll_due(2000));

        // Budget changed -> fast 100ms poll interval
        std_pol.update_sample(2000, 10 << 30, (10 << 30) * 95 / 100);
        assert!(std_pol.budget_changed_recently);
        assert!(!std_pol.can_admit_texture());
        assert!(std_pol.poll_due(2100));

        let blocks = [
            VramBlockInfo {
                id: 1,
                capacity_bytes: 64,
                live_bytes: 10,
                free_bytes: 54,
            },
            VramBlockInfo {
                id: 2,
                capacity_bytes: 64,
                live_bytes: 48,
                free_bytes: 16,
            },
            VramBlockInfo {
                id: 3,
                capacity_bytes: 64,
                live_bytes: 60,
                free_bytes: 4,
            },
        ];
        // Fullest block with >= 16 bytes free is index 1 (live=48)
        assert_eq!(VramBudgetPolicy::fullest_first_block(&blocks, 16), Some(1));
        // Drain order: sparsest first (live=10, 48, 60)
        assert_eq!(VramBudgetPolicy::drain_order(&blocks), vec![0, 1, 2]);
    }

    #[test]
    fn heap_backing_outlives_unmap_and_drops_after_last_owner() {
        let mut pool = SparseTilePool::new();
        pool.map_heap_range(0, 1, 0x1234, 4);
        let first = pool.mapped[&0].tile;
        pool.release_range(0, TILE_BYTES);
        assert_eq!(pool.active_tile_count(), 1);
        pool.map_heap_range(TILE_BYTES, 1, 0x1234, 4);
        assert_eq!(pool.mapped[&1].tile, first);
        pool.release_heap(0x1234);
        assert_eq!(pool.active_tile_count(), 1);
        pool.release_range(TILE_BYTES, TILE_BYTES);
        assert_eq!(pool.active_tile_count(), 0);
    }

    #[test]
    fn overlapping_copy_retains_tile_ids_and_repeated_map_is_idempotent() {
        let mut pool = SparseTilePool::new();
        let original = pool.acquire_range(0, 2 * TILE_BYTES);
        assert_eq!(pool.map_range(0, 2), 2);
        assert_eq!(pool.copy_range(TILE_BYTES, 0, 2), 2);
        assert_eq!(pool.mapped[&1].tile, original[0].1);
        assert_eq!(pool.mapped[&2].tile, original[1].1);
        assert_eq!(pool.active_tile_count(), 2);
        pool.release_range(0, TILE_BYTES);
        assert_eq!(pool.active_tile_count(), 2);
        pool.release_range(TILE_BYTES, 2 * TILE_BYTES);
        assert_eq!(pool.active_tile_count(), 0);
        assert_eq!(pool.copy_range(TILE_BYTES, 0, 0), 0);
    }

    #[test]
    fn aliased_targets_share_exact_same_tiles() {
        let mut pool = SparseTilePool::new();
        let a = pool.acquire_range(0x1000_0000, 256 * 1024);
        let b = pool.acquire_range(0x1002_0000, 256 * 1024);

        // Pages 2 & 3 overlap -> 6 unique tiles total, not 8.
        assert_eq!(pool.active_tile_count(), 6);
        assert_eq!(a[2].1, b[0].1);
        assert_eq!(a[3].1, b[1].1);

        pool.release_range(0x1000_0000, 256 * 1024);
        assert_eq!(pool.active_tile_count(), 4);

        pool.release_range(0x1002_0000, 256 * 1024);
        assert_eq!(pool.active_tile_count(), 0);
    }

    #[test]
    fn heap_class_priority_host_pressure_budget_and_low_vram_auto_profile() {
        assert!(
            HeapClass::RenderTarget.residency_priority()
                > HeapClass::StreamedTexture.residency_priority()
        );
        assert!(
            HeapClass::StreamedTexture.residency_priority()
                > HeapClass::StagingUpload.residency_priority()
        );

        let low_host = HostPressureBudget::compute(8 << 30, 16 << 30);
        assert_eq!(low_host.texture_copy_headroom_bytes, 512 << 20);
        assert_eq!(low_host.max_staging_blocks, 2);
        assert_eq!(low_host.shadow_window_slice_bytes, 256 * 1024);

        let big_gpu = HostPressureBudget::compute(24 << 30, 64 << 30);
        assert_eq!(big_gpu.local_vram_headroom_bytes, 2 << 30);
        assert_eq!(big_gpu.max_staging_blocks, 4);
        assert_eq!(big_gpu.usable_vram_bytes(24 << 30), 22 << 30);

        let p4 = LowVramAutoProfile::detect(4 << 30, false);
        assert_eq!(p4.max_dim, 256);
        assert_eq!(p4.window_kb, 256);
        assert_eq!(p4.window_idle_ms, 1000);
        assert_eq!(p4.library_idle_ms, 15_000);
        assert!(p4.series_s_fallback);

        let p8 = LowVramAutoProfile::detect(8 << 30, false);
        assert_eq!(p8.max_dim, 512);
        assert!(!p8.series_s_fallback);
    }
}

// ============================================================================
// #8: Card-First Texture Allocation with `E_OUTOFMEMORY` Cold Eviction
// ============================================================================

/// Outcome of a card-first texture allocation attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardFirstOutcome {
    /// Allocated directly on the GPU card without eviction.
    AllocatedDirect,
    /// Initial GPU allocation returned OOM; evicted `evicted_count` coldest copies
    /// (`evicted_bytes` total) and succeeded on retry.
    AllocatedAfterEviction {
        evicted_count: usize,
        evicted_bytes: u64,
    },
    /// Still OOM even after exhausting all evictable cold copies.
    OutOfMemory,
}

/// A resident texture entry tracked for LRU cold eviction on `E_OUTOFMEMORY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardResidentEntry {
    pub id: u64,
    pub bytes: u64,
    pub last_used_frame: u64,
    pub pinned: bool,
}

/// Card-first texture allocator: asks the GPU first for every host texture and
/// evicts coldest unpinned copies only when the GPU returns `E_OUTOFMEMORY`.
#[derive(Debug, Default)]
pub struct CardFirstVramAllocator {
    entries: Vec<CardResidentEntry>,
}

impl CardFirstVramAllocator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_resident(&mut self, id: u64, bytes: u64, frame: u64, pinned: bool) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.id == id) {
            e.last_used_frame = frame;
            e.pinned = pinned;
        } else {
            self.entries.push(CardResidentEntry {
                id,
                bytes,
                last_used_frame: frame,
                pinned,
            });
        }
    }

    /// Asks the GPU first via `try_gpu_alloc(bytes)`. Only if it returns `Err(())`
    /// (simulating `E_OUTOFMEMORY` / `VK_ERROR_OUT_OF_DEVICE_MEMORY`), evicts
    /// coldest unpinned entries via `on_evict(id, bytes)` until retry succeeds or
    /// no evictable entries remain.
    pub fn allocate_card_first<FAlloc, FEvict>(
        &mut self,
        new_id: u64,
        bytes: u64,
        frame: u64,
        mut try_gpu_alloc: FAlloc,
        mut on_evict: FEvict,
    ) -> CardFirstOutcome
    where
        FAlloc: FnMut(u64) -> Result<(), ()>,
        FEvict: FnMut(u64, u64),
    {
        if try_gpu_alloc(bytes).is_ok() {
            self.register_resident(new_id, bytes, frame, false);
            return CardFirstOutcome::AllocatedDirect;
        }

        let mut evicted_count = 0usize;
        let mut evicted_bytes = 0u64;
        loop {
            let coldest_idx = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_used_frame)
                .map(|(i, _)| i);
            let Some(idx) = coldest_idx else {
                return CardFirstOutcome::OutOfMemory;
            };
            let victim = self.entries.remove(idx);
            on_evict(victim.id, victim.bytes);
            evicted_count += 1;
            evicted_bytes += victim.bytes;

            if try_gpu_alloc(bytes).is_ok() {
                self.register_resident(new_id, bytes, frame, false);
                return CardFirstOutcome::AllocatedAfterEviction {
                    evicted_count,
                    evicted_bytes,
                };
            }
        }
    }
}

#[cfg(test)]
mod card_first_tests {
    use super::*;

    #[test]
    fn card_first_evicts_coldest_only_on_oom() {
        let mut alloc = CardFirstVramAllocator::new();
        let used_vram = std::cell::Cell::new(800u64);
        let capacity = 1000u64;
        alloc.register_resident(1, 300, 10, false); // coldest
        alloc.register_resident(2, 300, 50, false);
        alloc.register_resident(3, 200, 5, true); // pinned, must not evict

        // 150 fits directly -> no eviction
        let r1 = alloc.allocate_card_first(
            4,
            150,
            60,
            |sz| {
                let u = used_vram.get();
                if u + sz <= capacity {
                    used_vram.set(u + sz);
                    Ok(())
                } else {
                    Err(())
                }
            },
            |_, sz| used_vram.set(used_vram.get() - sz),
        );
        assert_eq!(r1, CardFirstOutcome::AllocatedDirect);

        // 250 triggers OOM -> evicts coldest unpinned (id=1, 300 bytes) and succeeds
        let mut evicted = Vec::new();
        let r2 = alloc.allocate_card_first(
            5,
            250,
            61,
            |sz| {
                let u = used_vram.get();
                if u + sz <= capacity {
                    used_vram.set(u + sz);
                    Ok(())
                } else {
                    Err(())
                }
            },
            |id, sz| {
                evicted.push(id);
                used_vram.set(used_vram.get() - sz);
            },
        );
        assert_eq!(
            r2,
            CardFirstOutcome::AllocatedAfterEviction {
                evicted_count: 1,
                evicted_bytes: 300,
            }
        );
        assert_eq!(evicted, vec![1]);
    }
}

/// 256 MiB real-budget headroom guard (`STRATA_ROOM_REAL`).
pub const ROOM_REAL_HEADROOM_BYTES: u64 = 256 * 1024 * 1024;

/// Unified room-weighted texture eviction & RAM ladder sweep policy
/// (`STRATA_EVICT_AS_ROOM`, `STRATA_RAM_LADDER`, `STRATA_VRAM_MARGIN_MB`,
/// `STRATA_TEXTURE_KEEP_PERCENT`, `STRATA_TEXTURE_MAX`, `STRATA_ROOM_REAL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoomWeightedEvictionPolicy {
    pub evict_as_room: bool,
    pub ram_ladder_enabled: bool,
    pub vram_margin_mib: u64,
    pub texture_keep_percent: u32,
    pub texture_max_dim: Option<u32>,
    pub room_real_guard: bool,
}

impl Default for RoomWeightedEvictionPolicy {
    fn default() -> Self {
        let evict_as_room = crate::envx::var("STRATA_EVICT_AS_ROOM")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let ram_ladder_enabled = crate::envx::var("STRATA_RAM_LADDER")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let vram_margin_mib = crate::envx::var("STRATA_VRAM_MARGIN_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(512);
        let room_real_guard = crate::envx::var("STRATA_ROOM_REAL")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self {
            evict_as_room,
            ram_ladder_enabled,
            vram_margin_mib,
            texture_keep_percent: texture_keep_percent_from_env(),
            texture_max_dim: texture_max_dim_override(),
            room_real_guard,
        }
    }
}

impl RoomWeightedEvictionPolicy {
    /// City reservation formula: `(budget_mib - margin_mib - 2780).max(128)` MiB.
    pub fn city_reservation_mib(&self, budget_mib: u64) -> u64 {
        budget_mib
            .saturating_sub(self.vram_margin_mib)
            .saturating_sub(2780)
            .max(128)
    }

    /// Texture keep-budget in bytes (`budget_bytes * texture_keep_percent / 100`).
    pub fn texture_keep_budget_bytes(&self, budget_bytes: u64) -> u64 {
        budget_bytes.saturating_mul(u64::from(self.texture_keep_percent)) / 100
    }

    /// Real-budget 256 MiB headroom guard (`STRATA_ROOM_REAL`): returns `false`
    /// when granting `request_bytes` would breach the 256 MiB headroom below
    /// `adapter_budget_bytes`.
    pub fn has_real_room(
        &self,
        used_bytes: u64,
        adapter_budget_bytes: u64,
        request_bytes: u64,
    ) -> bool {
        if !self.room_real_guard || adapter_budget_bytes == 0 {
            return true;
        }
        let ceiling = adapter_budget_bytes.saturating_sub(ROOM_REAL_HEADROOM_BYTES);
        used_bytes.saturating_add(request_bytes) <= ceiling
    }

    /// Returns `true` if a sparse pool has `>50%` free space and should be drained.
    pub fn should_drain_sparse_pool(&self, free_bytes: u64, total_bytes: u64) -> bool {
        total_bytes > 0 && free_bytes.saturating_mul(2) > total_bytes
    }

    /// ReBAR-safe BAR sweep eviction: skips active BAR-mapped ranges while
    /// evicting idle non-BAR entries first, then oldest unpinned BAR entries
    /// only if still over `bar_budget_bytes`.
    pub fn plan_rebar_safe_bar_sweep(
        &self,
        entries: &[(u64, u64, u64, bool)], // (id, size_bytes, last_frame, is_bar_mapped)
        bar_budget_bytes: u64,
        current_frame: u64,
        min_idle_frames: u64,
    ) -> Vec<u64> {
        let total_bar: u64 = entries.iter().filter(|e| e.3).map(|e| e.1).sum();
        if total_bar <= bar_budget_bytes {
            return Vec::new();
        }
        let mut need = total_bar - bar_budget_bytes;
        let mut candidates: Vec<(u64, u64, u64)> = entries
            .iter()
            .filter(|e| e.3 && current_frame.saturating_sub(e.2) >= min_idle_frames)
            .map(|e| (e.0, e.1, e.2))
            .collect();
        candidates.sort_by_key(|c| c.2);
        let mut evicted = Vec::new();
        for (id, sz, _) in candidates {
            if need == 0 {
                break;
            }
            evicted.push(id);
            need = need.saturating_sub(sz);
        }
        evicted
    }

    /// Plans a direct write-combined BAR copy (`DirectBarCopyPlanner` / `STRATA_WC_BAR`)
    /// for a host-to-VRAM upload of `bytes` given `rebar` capabilities.
    pub fn plan_direct_bar_upload(
        planner: &mut crate::mem_defense::DirectBarCopyPlanner,
        rebar: crate::mem_defense::RebarCapabilities,
        bytes: u64,
        is_sequential_write: bool,
    ) -> crate::mem_defense::CopyRoute {
        planner.plan_copy(rebar, bytes, is_sequential_write)
    }

    /// RAM ladder sweep rungs: returns `true` at every rung (including top rung)
    /// when card pressure is active so cold mapped copies are always evicted.
    pub fn sweep_cold_mapped_at_rung(&self, _rung: u8, card_pressured: bool) -> bool {
        self.ram_ladder_enabled && card_pressured
    }
}

/// Candidate free hole in a VRAM pool for tightest-hole-first allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolHole {
    pub offset: u64,
    pub size_bytes: u64,
    /// Resting pieces awaiting fence retirement are excluded from free-room accounting.
    pub resting: bool,
}

/// Selects the tightest non-resting hole that fits `requested_bytes`.
pub fn select_tightest_hole(holes: &[PoolHole], requested_bytes: u64) -> Option<usize> {
    holes
        .iter()
        .enumerate()
        .filter(|(_, h)| !h.resting && h.size_bytes >= requested_bytes)
        .min_by_key(|(_, h)| h.size_bytes)
        .map(|(i, _)| i)
}

#[cfg(test)]
mod room_eviction_tests {
    use super::*;

    #[test]
    fn city_reservation_sparse_drain_and_tightest_hole() {
        let policy = RoomWeightedEvictionPolicy {
            evict_as_room: true,
            ram_ladder_enabled: true,
            vram_margin_mib: 512,
            ..Default::default()
        };
        assert_eq!(policy.city_reservation_mib(4096), 804);
        assert_eq!(policy.city_reservation_mib(2048), 128);
        assert!(policy.should_drain_sparse_pool(600, 1000));
        assert!(!policy.should_drain_sparse_pool(400, 1000));
        assert!(policy.sweep_cold_mapped_at_rung(4, true));

        let holes = [
            PoolHole {
                offset: 0,
                size_bytes: 2048,
                resting: false,
            },
            PoolHole {
                offset: 4096,
                size_bytes: 1024,
                resting: true,
            },
            PoolHole {
                offset: 8192,
                size_bytes: 1536,
                resting: false,
            },
        ];
        assert_eq!(select_tightest_hole(&holes, 1024), Some(2));
    }

    #[test]
    fn high_vram_16gb_tier_and_pool_tile_kind_census() {
        assert_eq!(vram_budget_tier_gib(16), 16);
        assert_eq!(vram_budget_tier_gib(12), 12);
        assert_eq!(
            VramProfile::from_budget_bytes(16u64 << 30),
            VramProfile::HighVram16Gb
        );
        let wm = VramProfile::HighVram16Gb.default_watermarks(true);
        assert_eq!(wm.target_percent, 88);
        assert_eq!(wm.room_percent, 95);

        let mut census = PoolTileKindCensus::new(4);
        census.mark_texture(0);
        census.mark_buffer(1);
        census.mark_texture(2);
        census.mark_buffer(2);
        let summary = census.summarize();
        assert_eq!(summary.textures_only, 1);
        assert_eq!(summary.buffers_only, 1);
        assert_eq!(summary.both, 1);
        assert_eq!(summary.unused, 1);
        assert!(census.format_layout_dump().contains("TBM."));
    }
}

// ============================================================================
// 4.15 Pool Mirror Tile-Kind Census & Arena Layout Dump
// ============================================================================

/// Returns `true` when pool-mirror tile-kind census is enabled
/// (`STRATA_POOL_TILE_KINDS`).
pub fn pool_tile_kinds_enabled() -> bool {
    crate::envx::var("STRATA_POOL_TILE_KINDS")
        .ok()
        .is_some_and(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
}

/// Optional arena tile layout dump file path (`STRATA_TILE_KINDS_FILE` /
/// `STRATA_TILE_KINDS_FILE`).
pub fn tile_kinds_file_from_env() -> Option<std::path::PathBuf> {
    crate::envx::var("STRATA_TILE_KINDS_FILE")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolTileKindSummary {
    pub total_tiles: usize,
    pub unused: usize,
    pub textures_only: usize,
    pub buffers_only: usize,
    pub both: usize,
}

/// Counts pool-mirror tiles by usage kind (textures alone vs. buffers/views vs. both)
/// and dumps the arena tile layout for VRAM footprint diagnosis (4.15).
#[derive(Debug, Clone)]
pub struct PoolTileKindCensus {
    /// Bit 0 = texture usage, Bit 1 = buffer/view usage.
    tile_flags: Vec<u8>,
}

impl PoolTileKindCensus {
    const FLAG_TEXTURE: u8 = 1;
    const FLAG_BUFFER: u8 = 2;

    pub fn new(tile_count: usize) -> Self {
        Self {
            tile_flags: vec![0u8; tile_count],
        }
    }

    pub fn mark_texture(&mut self, tile_idx: usize) {
        if let Some(slot) = self.tile_flags.get_mut(tile_idx) {
            *slot |= Self::FLAG_TEXTURE;
        }
    }

    pub fn mark_buffer(&mut self, tile_idx: usize) {
        if let Some(slot) = self.tile_flags.get_mut(tile_idx) {
            *slot |= Self::FLAG_BUFFER;
        }
    }

    pub fn summarize(&self) -> PoolTileKindSummary {
        let mut s = PoolTileKindSummary {
            total_tiles: self.tile_flags.len(),
            ..Default::default()
        };
        for &f in &self.tile_flags {
            match f {
                0 => s.unused += 1,
                Self::FLAG_TEXTURE => s.textures_only += 1,
                Self::FLAG_BUFFER => s.buffers_only += 1,
                _ => s.both += 1,
            }
        }
        s
    }

    /// Formats a human-readable census and compact tile layout map
    /// (`.` unused, `T` textures-only, `B` buffers-only, `M` mixed).
    pub fn format_layout_dump(&self) -> String {
        let s = self.summarize();
        let mut out = format!(
            "total={} unused={} textures_only={} buffers_only={} both={}\n",
            s.total_tiles, s.unused, s.textures_only, s.buffers_only, s.both
        );
        for (i, &f) in self.tile_flags.iter().enumerate() {
            let ch = match f {
                0 => '.',
                Self::FLAG_TEXTURE => 'T',
                Self::FLAG_BUFFER => 'B',
                _ => 'M',
            };
            out.push(ch);
            if (i + 1) % 64 == 0 {
                out.push('\n');
            }
        }
        out
    }

    /// Writes the arena tile layout dump to `path` (or `STRATA_TILE_KINDS_FILE`).
    pub fn dump_to_file(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.format_layout_dump())
    }
}

// ============================================================================
// Sparse Mapping Order, Failed-Signal Recovery & Deferred Unmap Retirement
// ============================================================================

/// Outcome of a sparse tile mapping submission tracked by [`SparseMappingOrderTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseMapStatus {
    /// Sparse bind submitted on the sparse queue; consumers must wait until `submit_seq`.
    Pending { submit_seq: u64 },
    /// Sparse bind succeeded and signaled `submit_seq`.
    Mapped { ready_seq: u64 },
    /// Sparse bind or fence signal failed (`MappingUnmarked`); consumers must not deadlock.
    Failed { submit_seq: u64 },
}

/// Error returned when a consumer attempts to synchronize on a sparse page whose
/// mapping failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseConsumerWaitError {
    /// The sparse bind or timeline signal failed; waiting would deadlock.
    MappingFailed { page: u64, submit_seq: u64 },
}

/// Tracks sparse tile mapping order, failed-signal recovery (`MappingUnmarked`),
/// consumer wait enforcement, and fence-gated unmap retirement so unmap/reuse
/// cannot race in-flight GPU consumers.
#[derive(Debug, Default)]
pub struct SparseMappingOrderTracker {
    pages: HashMap<u64, SparseMapStatus>,
    /// Deferred unmaps: `(page, retire_after_seq)` waiting for in-flight consumers.
    pending_unmaps: Vec<(u64, u64)>,
}

impl SparseMappingOrderTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that a sparse bind for `pages` was submitted at `submit_seq`.
    pub fn begin_map(&mut self, pages: &[u64], submit_seq: u64) {
        for &page in pages {
            self.pages
                .insert(page, SparseMapStatus::Pending { submit_seq });
        }
    }

    /// Mark all pages pending on `submit_seq` as successfully mapped.
    pub fn signal_map_succeeded(&mut self, submit_seq: u64) -> usize {
        let mut updated = 0;
        for status in self.pages.values_mut() {
            if matches!(*status, SparseMapStatus::Pending { submit_seq: s } if s == submit_seq) {
                *status = SparseMapStatus::Mapped {
                    ready_seq: submit_seq,
                };
                updated += 1;
            }
        }
        updated
    }

    /// Failed-signal recovery (`MappingUnmarked`): mark all pages pending on
    /// `submit_seq` as failed so consumers are unblocked with an explicit error
    /// instead of deadlocking on a fence that will never signal.
    pub fn signal_map_failed(&mut self, submit_seq: u64) -> usize {
        let mut failed = 0;
        for status in self.pages.values_mut() {
            if matches!(*status, SparseMapStatus::Pending { submit_seq: s } if s == submit_seq) {
                *status = SparseMapStatus::Failed { submit_seq };
                failed += 1;
            }
        }
        failed
    }

    /// Returns the fence sequence a consumer queue must wait on before accessing
    /// `page` (`Ok(None)` if already ready or unmapped, `Ok(Some(seq))` if the
    /// consumer must wait for `seq`, or `Err` if the mapping failed).
    pub fn consumer_wait_seq(
        &self,
        page: u64,
        completed_sparse_seq: u64,
    ) -> Result<Option<u64>, SparseConsumerWaitError> {
        match self.pages.get(&page).copied() {
            None => Ok(None),
            Some(SparseMapStatus::Pending { submit_seq }) => {
                if completed_sparse_seq >= submit_seq {
                    Ok(None)
                } else {
                    Ok(Some(submit_seq))
                }
            }
            Some(SparseMapStatus::Mapped { ready_seq }) => {
                if completed_sparse_seq >= ready_seq {
                    Ok(None)
                } else {
                    Ok(Some(ready_seq))
                }
            }
            Some(SparseMapStatus::Failed { submit_seq }) => {
                Err(SparseConsumerWaitError::MappingFailed { page, submit_seq })
            }
        }
    }

    /// Defer unmapping/reusing `page` until `last_consumer_seq` has completed.
    pub fn defer_unmap(&mut self, page: u64, last_consumer_seq: u64) {
        self.pending_unmaps.push((page, last_consumer_seq));
    }

    /// Reclaim all deferred unmaps whose `last_consumer_seq <= completed_consumer_seq`.
    pub fn reclaim_retired_unmaps(&mut self, completed_consumer_seq: u64) -> Vec<u64> {
        let mut reclaimed = Vec::new();
        self.pending_unmaps.retain(|&(page, retire_seq)| {
            if completed_consumer_seq >= retire_seq {
                self.pages.remove(&page);
                reclaimed.push(page);
                false
            } else {
                true
            }
        });
        reclaimed
    }
}

#[cfg(test)]
mod sparse_mapping_order_tests {
    use super::*;

    #[test]
    fn consumer_waits_for_mapping_and_recovers_from_failed_signal() {
        let mut tracker = SparseMappingOrderTracker::new();
        tracker.begin_map(&[10, 11], 5);

        // Consumer must wait for seq 5 while pending.
        assert_eq!(tracker.consumer_wait_seq(10, 4), Ok(Some(5)));
        assert_eq!(tracker.signal_map_succeeded(5), 2);
        assert_eq!(tracker.consumer_wait_seq(10, 5), Ok(None));

        // Failed signal unblocks consumer with explicit error instead of deadlock.
        tracker.begin_map(&[20], 6);
        assert_eq!(tracker.signal_map_failed(6), 1);
        assert_eq!(
            tracker.consumer_wait_seq(20, 4),
            Err(SparseConsumerWaitError::MappingFailed {
                page: 20,
                submit_seq: 6
            })
        );
    }

    #[test]
    fn deferred_unmap_waits_for_in_flight_consumer_completion() {
        let mut tracker = SparseMappingOrderTracker::new();
        tracker.begin_map(&[30], 1);
        tracker.signal_map_succeeded(1);
        tracker.defer_unmap(30, 9);

        assert!(tracker.reclaim_retired_unmaps(8).is_empty());
        assert_eq!(tracker.reclaim_retired_unmaps(9), vec![30]);
        assert_eq!(tracker.consumer_wait_seq(30, 9), Ok(None));
    }
}

// ============================================================================
// 4.8 Resizable-BAR (ReBAR) Staging & Direct Upload Window
// (`STRATA_REBAR_UPLOAD`, `STRATA_REBAR_STAGING`, `STRATA_REBAR_WINDOW_MB`)
// 4.9 Clean-Page Upload Skip (`STRATA_UPLOAD_SKIP_CLEAN`)
// ============================================================================

/// Default ReBAR direct/staging upload window budget in MiB (`4.8`).
pub const DEFAULT_REBAR_WINDOW_MB: u64 = 256;

/// Configuration for ReBAR direct upload and staging window routing (`4.8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RebarUploadConfig {
    /// Allow direct CPU writes into device-local HOST_VISIBLE BAR memory (`STRATA_REBAR_UPLOAD`).
    pub direct_upload: bool,
    /// Allow ReBAR staging buffers before device-local copy (`STRATA_REBAR_STAGING`).
    pub rebar_staging: bool,
    /// Maximum ReBAR window budget in bytes (`STRATA_REBAR_WINDOW_MB`).
    pub window_bytes: u64,
}

impl Default for RebarUploadConfig {
    fn default() -> Self {
        Self {
            direct_upload: true,
            rebar_staging: true,
            window_bytes: DEFAULT_REBAR_WINDOW_MB * 1024 * 1024,
        }
    }
}

impl RebarUploadConfig {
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
        let window_mb = get("STRATA_REBAR_WINDOW_MB")
            .or_else(|| get("VESPER_REBAR_WINDOW_MB"))
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_REBAR_WINDOW_MB);
        Self {
            direct_upload: flag("STRATA_REBAR_UPLOAD", "VESPER_REBAR_UPLOAD", true),
            rebar_staging: flag("STRATA_REBAR_STAGING", "VESPER_REBAR_STAGING", true),
            window_bytes: window_mb.saturating_mul(1024 * 1024),
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }
}

/// Selected upload path for a host-to-GPU transfer (`4.8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebarUploadRoute {
    /// Write directly into CPU-mapped device-local BAR memory.
    DirectBar,
    /// Stage into a ReBAR HOST_VISIBLE device-local staging slice, then copy.
    RebarStaging,
    /// Fall back to system-RAM HOST_VISIBLE staging buffer.
    SystemStaging,
}

/// Plans ReBAR direct vs. staging uploads within the configured BAR window budget (`4.8`).
#[derive(Debug, Clone)]
pub struct RebarUploadPlanner {
    cfg: RebarUploadConfig,
    used_window_bytes: u64,
}

impl RebarUploadPlanner {
    pub fn new(cfg: RebarUploadConfig) -> Self {
        Self {
            cfg,
            used_window_bytes: 0,
        }
    }

    pub fn from_env() -> Self {
        Self::new(RebarUploadConfig::from_env())
    }

    pub fn used_window_bytes(&self) -> u64 {
        self.used_window_bytes
    }

    /// Choose and reserve an upload route for `bytes`.
    pub fn plan_upload(
        &mut self,
        bytes: u64,
        rebar_supported: bool,
        direct_eligible: bool,
    ) -> RebarUploadRoute {
        if !rebar_supported || bytes == 0 || self.cfg.window_bytes == 0 {
            return RebarUploadRoute::SystemStaging;
        }
        let next = self.used_window_bytes.saturating_add(bytes);
        if next > self.cfg.window_bytes {
            return RebarUploadRoute::SystemStaging;
        }
        if direct_eligible && self.cfg.direct_upload {
            self.used_window_bytes = next;
            RebarUploadRoute::DirectBar
        } else if self.cfg.rebar_staging {
            self.used_window_bytes = next;
            RebarUploadRoute::RebarStaging
        } else {
            RebarUploadRoute::SystemStaging
        }
    }

    /// Release `bytes` back to the ReBAR window after upload retirement.
    pub fn release_window_bytes(&mut self, bytes: u64) {
        self.used_window_bytes = self.used_window_bytes.saturating_sub(bytes);
    }
}

/// Whether clean-page upload skipping is enabled (`STRATA_UPLOAD_SKIP_CLEAN` / `VESPER_UPLOAD_SKIP_CLEAN`, default `true`, `4.9`).
pub fn upload_skip_clean_enabled() -> bool {
    upload_skip_clean_enabled_from(|k| crate::envx::var(k).ok())
}

pub fn upload_skip_clean_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    match get("STRATA_UPLOAD_SKIP_CLEAN").or_else(|| get("VESPER_UPLOAD_SKIP_CLEAN")) {
        None => true,
        Some(v) => {
            let t = v.trim();
            t != "0" && !t.eq_ignore_ascii_case("false") && !t.eq_ignore_ascii_case("off")
        }
    }
}

/// Summary of a clean-page upload filter pass (`4.9`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CleanPageUploadPlan {
    /// Byte ranges `(offset, len)` of pages that differ from `last_uploaded` and must be uploaded.
    pub dirty_spans: Vec<(usize, usize)>,
    pub pages_total: usize,
    pub pages_skipped: usize,
}

/// Filters a host upload payload against `last_uploaded` at `page_size` granularity,
/// skipping unchanged pages when `skip_clean` is enabled (`4.9`).
pub fn plan_clean_page_upload(
    src: &[u8],
    last_uploaded: &[u8],
    page_size: usize,
    skip_clean: bool,
) -> CleanPageUploadPlan {
    let page = page_size.max(1);
    let mut plan = CleanPageUploadPlan::default();
    if src.is_empty() {
        return plan;
    }
    let pages = src.len().div_ceil(page);
    plan.pages_total = pages;
    if !skip_clean || last_uploaded.len() != src.len() {
        plan.dirty_spans.push((0, src.len()));
        return plan;
    }
    for p in 0..pages {
        let start = p * page;
        let end = (start + page).min(src.len());
        if src[start..end] == last_uploaded[start..end] {
            plan.pages_skipped += 1;
        } else if let Some(last) = plan.dirty_spans.last_mut()
            && last.0 + last.1 == start
        {
            last.1 += end - start;
        } else {
            plan.dirty_spans.push((start, end - start));
        }
    }
    plan
}

#[cfg(test)]
mod rebar_and_skip_clean_tests {
    use super::*;

    #[test]
    fn rebar_planner_respects_window_and_route_switches() {
        let cfg = RebarUploadConfig::parse_from(|k| match k {
            "STRATA_REBAR_UPLOAD" => Some("1".into()),
            "STRATA_REBAR_STAGING" => Some("1".into()),
            "STRATA_REBAR_WINDOW_MB" => Some("1".into()),
            _ => None,
        });
        let mut planner = RebarUploadPlanner::new(cfg);
        assert_eq!(
            planner.plan_upload(512 * 1024, true, true),
            RebarUploadRoute::DirectBar
        );
        assert_eq!(
            planner.plan_upload(512 * 1024, true, false),
            RebarUploadRoute::RebarStaging
        );
        // Window full -> system staging fallback.
        assert_eq!(
            planner.plan_upload(4096, true, true),
            RebarUploadRoute::SystemStaging
        );
        planner.release_window_bytes(512 * 1024);
        assert_eq!(
            planner.plan_upload(4096, true, true),
            RebarUploadRoute::DirectBar
        );
    }

    #[test]
    fn clean_page_upload_skips_unchanged_pages_and_coalesces_dirty_spans() {
        let last = vec![0u8; 4 * 4096];
        let mut src = last.clone();
        src[4096 + 8] = 1;
        src[2 * 4096 + 16] = 2;

        let plan = plan_clean_page_upload(&src, &last, 4096, true);
        assert_eq!(plan.pages_total, 4);
        assert_eq!(plan.pages_skipped, 2);
        assert_eq!(plan.dirty_spans, vec![(4096, 8192)]);

        let full = plan_clean_page_upload(&src, &last, 4096, false);
        assert_eq!(full.pages_skipped, 0);
        assert_eq!(full.dirty_spans, vec![(0, 4 * 4096)]);
    }
}

// ============================================================================
// Fullest-Heap Sub-Allocation Placement Pool (128 MiB blocks, 64 KiB granularity,
// 1-spare retention, mutex never held across vkAllocateMemory / vkFreeMemory)
// ============================================================================

/// Default backing block size (128 MiB) for sub-allocated placement heaps.
pub const PLACEMENT_BLOCK_BYTES: u64 = 128 * 1024 * 1024;

/// Sub-allocation granularity (64 KiB) matching Vulkan sparse/placed alignment.
pub const PLACEMENT_GRANULARITY_BYTES: u64 = 64 * 1024;

/// Number of empty spare blocks retained per memory type to avoid boundary thrash.
pub const PLACEMENT_SPARE_HEAPS: usize = 1;

/// Handle to a sub-allocation carved from a [`PlacementPool`] block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlacementSuballoc<H> {
    pub block_id: u64,
    pub memory_type: u32,
    pub handle: H,
    pub offset: u64,
    pub size_bytes: u64,
}

#[derive(Debug)]
struct PlacementBlock<H> {
    id: u64,
    memory_type: u32,
    handle: H,
    size_bytes: u64,
    /// Sorted, non-overlapping, coalesced free `(offset, len)` ranges.
    free_spans: Vec<(u64, u64)>,
    used_bytes: u64,
    /// Retired allocations waiting for GPU timeline completion: `(retire_fence, offset, len)`.
    retired_pending: Vec<(u64, u64, u64)>,
}

impl<H> PlacementBlock<H> {
    fn new(id: u64, memory_type: u32, handle: H, size_bytes: u64) -> Self {
        Self {
            id,
            memory_type,
            handle,
            size_bytes,
            free_spans: vec![(0, size_bytes)],
            used_bytes: 0,
            retired_pending: Vec::new(),
        }
    }

    /// Checked round-up to a non-zero alignment (never panics on `u64::MAX`).
    fn checked_round_up(value: u64, align: u64) -> Option<u64> {
        if align <= 1 {
            return Some(value);
        }
        let rem = value % align;
        if rem == 0 {
            Some(value)
        } else {
            value.checked_add(align - rem)
        }
    }

    /// Finds the first aligned span that fits `size_bytes`.
    fn find_fit(&self, size_bytes: u64, alignment: u64) -> Option<(usize, u64)> {
        let align = alignment.max(PLACEMENT_GRANULARITY_BYTES);
        for (idx, &(start, len)) in self.free_spans.iter().enumerate() {
            let Some(aligned) = Self::checked_round_up(start, align) else {
                continue;
            };
            let pad = aligned.saturating_sub(start);
            let Some(need) = pad.checked_add(size_bytes) else {
                continue;
            };
            if len >= need {
                return Some((idx, aligned));
            }
        }
        None
    }

    fn carve(&mut self, span_idx: usize, aligned_offset: u64, size_bytes: u64) {
        let (start, len) = self.free_spans.remove(span_idx);
        let end = start + len;
        let alloc_end = aligned_offset + size_bytes;
        let mut insert_at = span_idx;
        if aligned_offset > start {
            self.free_spans
                .insert(insert_at, (start, aligned_offset - start));
            insert_at += 1;
        }
        if alloc_end < end {
            self.free_spans
                .insert(insert_at, (alloc_end, end - alloc_end));
        }
        self.used_bytes = self.used_bytes.saturating_add(size_bytes);
    }

    fn return_span(&mut self, offset: u64, size_bytes: u64) {
        self.used_bytes = self.used_bytes.saturating_sub(size_bytes);
        let pos = self
            .free_spans
            .binary_search_by_key(&offset, |&(s, _)| s)
            .unwrap_or_else(|i| i);
        self.free_spans.insert(pos, (offset, size_bytes));
        // Coalesce with next span.
        if pos + 1 < self.free_spans.len() {
            let (s0, l0) = self.free_spans[pos];
            let (s1, l1) = self.free_spans[pos + 1];
            if s0 + l0 == s1 {
                self.free_spans[pos].1 = l0 + l1;
                self.free_spans.remove(pos + 1);
            }
        }
        // Coalesce with previous span.
        if pos > 0 {
            let (s0, l0) = self.free_spans[pos - 1];
            let (s1, l1) = self.free_spans[pos];
            if s0 + l0 == s1 {
                self.free_spans[pos - 1].1 = l0 + l1;
                self.free_spans.remove(pos);
            }
        }
    }

    fn is_completely_empty(&self) -> bool {
        self.used_bytes == 0
            && self.retired_pending.is_empty()
            && self.free_spans.len() == 1
            && self.free_spans[0] == (0, self.size_bytes)
    }
}

#[derive(Debug)]
struct PlacementPoolInner<H> {
    next_block_id: u64,
    block_bytes: u64,
    spare_heaps: usize,
    blocks: Vec<PlacementBlock<H>>,
}

/// Fullest-heap sub-allocation placement pool with 1-spare retention.
///
/// Packs short-lived upload/readback/RT-scratch/sparse-tile sub-allocations into
/// 128 MiB blocks (64 KiB granularity), always choosing the **fullest** fitting
/// heap so sparser heaps drain and return to Vulkan. Retains 1 empty spare heap
/// per memory type to avoid boundary thrash. Releases only after GPU timeline
/// retirement and **never holds its internal mutex across `alloc_block`/`free_block`**.
#[derive(Debug)]
pub struct PlacementPool<H> {
    inner: std::sync::Mutex<PlacementPoolInner<H>>,
}

impl<H> Default for PlacementPool<H> {
    fn default() -> Self {
        Self::new(PLACEMENT_BLOCK_BYTES, PLACEMENT_SPARE_HEAPS)
    }
}

impl<H> PlacementPool<H> {
    pub fn new(block_bytes: u64, spare_heaps: usize) -> Self {
        Self {
            inner: std::sync::Mutex::new(PlacementPoolInner {
                next_block_id: 1,
                block_bytes: block_bytes.max(PLACEMENT_GRANULARITY_BYTES),
                spare_heaps,
                blocks: Vec::new(),
            }),
        }
    }

    /// Allocates a sub-range of `size_bytes` (rounded up to 64 KiB granularity)
    /// from the fullest fitting block of `memory_type`. If no existing block fits,
    /// releases the pool mutex before invoking `alloc_block(memory_type, block_bytes)`.
    pub fn allocate<E, F>(
        &self,
        memory_type: u32,
        size_bytes: u64,
        alignment: u64,
        alloc_block: F,
    ) -> Result<PlacementSuballoc<H>, E>
    where
        H: Copy,
        F: FnOnce(u32, u64) -> Result<H, E>,
    {
        let aligned_size =
            PlacementBlock::<H>::checked_round_up(size_bytes.max(1), PLACEMENT_GRANULARITY_BYTES)
                .unwrap_or(u64::MAX - PLACEMENT_GRANULARITY_BYTES + 1);
        let align = alignment.max(PLACEMENT_GRANULARITY_BYTES);

        let block_size = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            // Fullest-heap packing: pick the fitting block with the highest `used_bytes`.
            let best = guard
                .blocks
                .iter()
                .enumerate()
                .filter(|(_, b)| b.memory_type == memory_type)
                .filter_map(|(b_idx, b)| {
                    b.find_fit(aligned_size, align)
                        .map(|(s_idx, off)| (b.used_bytes, b_idx, s_idx, off))
                })
                .max_by_key(|&(used, _, _, _)| used);

            if let Some((_, b_idx, s_idx, off)) = best {
                let block = &mut guard.blocks[b_idx];
                block.carve(s_idx, off, aligned_size);
                return Ok(PlacementSuballoc {
                    block_id: block.id,
                    memory_type,
                    handle: block.handle,
                    offset: off,
                    size_bytes: aligned_size,
                });
            }
            guard.block_bytes.max(aligned_size)
        };
        // Mutex is DROPPED here before calling `vkAllocateMemory` / `alloc_block`.
        let handle = alloc_block(memory_type, block_size)?;

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = guard.next_block_id;
        guard.next_block_id += 1;
        let mut block = PlacementBlock::new(id, memory_type, handle, block_size);
        let (s_idx, off) = block
            .find_fit(aligned_size, align)
            .expect("freshly allocated block fits aligned_size");
        block.carve(s_idx, off, aligned_size);
        guard.blocks.push(block);
        Ok(PlacementSuballoc {
            block_id: id,
            memory_type,
            handle,
            offset: off,
            size_bytes: aligned_size,
        })
    }

    /// Retires a sub-allocation behind `retire_fence`; its span will not be reused
    /// until [`Self::reclaim_completed`] observes `completed_fence >= retire_fence`.
    pub fn retire(&self, suballoc: PlacementSuballoc<H>, retire_fence: u64) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(block) = guard.blocks.iter_mut().find(|b| b.id == suballoc.block_id) {
            block
                .retired_pending
                .push((retire_fence, suballoc.offset, suballoc.size_bytes));
        }
    }

    /// Reclaims all retired sub-allocations with `retire_fence <= completed_fence`,
    /// retains up to `spare_heaps` (default 1) empty blocks per memory type, and
    /// releases the pool mutex BEFORE invoking `free_block` on excess empty blocks.
    pub fn reclaim_completed<F>(&self, completed_fence: u64, mut free_block: F) -> usize
    where
        F: FnMut(H),
    {
        let to_free: Vec<H> = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            for block in &mut guard.blocks {
                let mut i = 0;
                while i < block.retired_pending.len() {
                    if block.retired_pending[i].0 <= completed_fence {
                        let (_, off, len) = block.retired_pending.swap_remove(i);
                        block.return_span(off, len);
                    } else {
                        i += 1;
                    }
                }
            }
            let spare_limit = guard.spare_heaps;
            let mut empty_seen_per_type: HashMap<u32, usize> = HashMap::new();
            let mut freed = Vec::new();
            let mut kept = Vec::with_capacity(guard.blocks.len());
            for block in guard.blocks.drain(..) {
                if block.is_completely_empty() {
                    let count = empty_seen_per_type.entry(block.memory_type).or_insert(0);
                    if *count < spare_limit {
                        *count += 1;
                        kept.push(block);
                    } else {
                        freed.push(block.handle);
                    }
                } else {
                    kept.push(block);
                }
            }
            guard.blocks = kept;
            freed
        };
        // Mutex is DROPPED here before calling `vkFreeMemory` / `free_block`.
        let freed_count = to_free.len();
        for handle in to_free {
            free_block(handle);
        }
        freed_count
    }

    pub fn block_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .blocks
            .len()
    }
}

/// Vulkan `VkDeviceMemory`-backed placement pool alias.
pub type VkPlacementPool = PlacementPool<ash::vk::DeviceMemory>;

impl VkPlacementPool {
    /// Allocates from the placement pool, calling `vkAllocateMemory` outside the pool mutex.
    pub fn allocate_vk(
        &self,
        device: &ash::Device,
        memory_type: u32,
        size_bytes: u64,
        alignment: u64,
    ) -> Result<PlacementSuballoc<ash::vk::DeviceMemory>, ash::vk::Result> {
        self.allocate(memory_type, size_bytes, alignment, |mt, block_bytes| {
            let ci = ash::vk::MemoryAllocateInfo::default()
                .allocation_size(block_bytes)
                .memory_type_index(mt);
            // SAFETY: Plain Vulkan memory allocation; pool mutex is NOT held.
            unsafe { device.allocate_memory_counted(&ci, None) }
        })
    }

    /// Reclaims completed sub-allocations, calling `vkFreeMemory` outside the pool mutex.
    pub fn reclaim_vk(&self, device: &ash::Device, completed_fence: u64) -> usize {
        self.reclaim_completed(completed_fence, |mem| {
            // SAFETY: Block is empty and all GPU fences have completed; pool mutex is NOT held.
            unsafe { device.free_memory_counted(mem, None) };
        })
    }
}

#[cfg(test)]
mod placement_pool_and_sparse_hysteresis_tests {
    use super::*;

    #[test]
    fn fullest_heap_packing_1_spare_retention_and_unlocked_callbacks() {
        let pool = PlacementPool::<u64>::default();
        let next_handle = std::sync::atomic::AtomicU64::new(1);

        // Allocate 64 MiB + 64 MiB -> fills block 1 (128 MiB).
        let a = pool
            .allocate(0, 64 << 20, 64 << 10, |_, _| {
                // Verify mutex is NOT held during alloc_block by checking try_lock!
                assert!(pool.inner.try_lock().is_ok(), "mutex held during alloc");
                Ok::<u64, ()>(next_handle.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
            })
            .unwrap();
        let b = pool
            .allocate(0, 64 << 20, 64 << 10, |_, _| {
                Ok::<u64, ()>(next_handle.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
            })
            .unwrap();
        assert_eq!(a.block_id, b.block_id);
        assert_eq!(pool.block_count(), 1);

        // Allocate 32 MiB -> spills to block 2.
        let c = pool
            .allocate(0, 32 << 20, 64 << 10, |_, _| {
                Ok::<u64, ()>(next_handle.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
            })
            .unwrap();
        assert_ne!(c.block_id, a.block_id);
        assert_eq!(pool.block_count(), 2);

        // Retire `b` (64 MiB in block 1) at fence 5. Before fence 5, not reused.
        pool.retire(b, 5);
        assert_eq!(pool.reclaim_completed(4, |_| {}), 0);
        assert_eq!(pool.reclaim_completed(5, |_| {}), 0);

        // Now block 1 has 64 MiB used, block 2 has 32 MiB used.
        // Fullest-heap packing MUST choose block 1 (64 MiB used > 32 MiB used)!
        let d = pool
            .allocate(0, 16 << 20, 64 << 10, |_, _| Ok::<u64, ()>(999))
            .unwrap();
        assert_eq!(d.block_id, a.block_id);

        // Retire everything at fence 10 -> 2 empty blocks -> retains 1 spare, frees 1!
        pool.retire(a, 10);
        pool.retire(c, 10);
        pool.retire(d, 10);
        let mut freed = Vec::new();
        let n = pool.reclaim_completed(10, |h| {
            assert!(pool.inner.try_lock().is_ok(), "mutex held during free");
            freed.push(h);
        });
        assert_eq!(n, 1);
        assert_eq!(freed.len(), 1);
        assert_eq!(pool.block_count(), 1);
    }

    #[test]
    fn sparse_idle_unmap_hysteresis_waits_2s_and_cancels_on_reuse() {
        let mut pool = SparseTilePool::new();
        let _ = pool.acquire_range(0x10_0000, TILE_BYTES * 2);
        assert_eq!(pool.active_tile_count(), 2);

        // Release deferred at t = 1_000_000 us.
        pool.release_range_deferred(0x10_0000, TILE_BYTES * 2, 1_000_000);
        // At t = 2_500_000 us (1.5s elapsed < 2s), nothing unmapped yet.
        assert!(pool.flush_idle_unmaps(2_500_000).is_empty());
        assert_eq!(pool.active_tile_count(), 2);

        // Re-touch first page at t = 2_600_000 us -> cancels its pending unmap.
        let _ = pool.acquire_range(0x10_0000, TILE_BYTES);

        // At t = 3_000_000 us (2.0s elapsed), only the second page unmaps.
        let unmapped = pool.flush_idle_unmaps(3_000_000);
        assert_eq!(unmapped, vec![(0x10_0000 / TILE_BYTES) + 1]);
        assert_eq!(pool.active_tile_count(), 1);
    }
}
