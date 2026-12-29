//! Vendor-agnostic `VK_KHR_acceleration_structure` BLAS/TLAS manager.
//!
//! Manages 64 MiB acceleration-structure memory slabs, a 64K-entry open-addressed
//! guest-VA → host-AS-BDA hash table, dynamic BLAS refitting vs rebuild policy,
//! and an async static BLAS compaction queue.

use std::collections::{BTreeSet, HashMap, VecDeque};

/// Canonical Vulkan 1.3 `VK_KHR_synchronization2` pre-build barrier for in-place
/// `VK_KHR_acceleration_structure` BLAS/TLAS builds and refits.
///
/// Orders prior shader ray-query reads (WAR) and prior AS builds/writes (WAW)
/// before overwriting an acceleration structure in place.
pub fn as_build_pre_barrier() -> ash::vk::MemoryBarrier2<'static> {
    use ash::vk::{AccessFlags2, MemoryBarrier2, PipelineStageFlags2};
    MemoryBarrier2::default()
        .src_stage_mask(
            PipelineStageFlags2::COMPUTE_SHADER
                | PipelineStageFlags2::ALL_GRAPHICS
                | PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR,
        )
        .src_access_mask(
            AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                | AccessFlags2::SHADER_READ
                | AccessFlags2::SHADER_WRITE,
        )
        .dst_stage_mask(PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .dst_access_mask(
            AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                | AccessFlags2::SHADER_READ
                | AccessFlags2::UNIFORM_READ
                | AccessFlags2::SHADER_WRITE,
        )
}

/// Canonical Vulkan 1.3 `VK_KHR_synchronization2` post-build barrier for
/// `VK_KHR_acceleration_structure` BLAS/TLAS builds and refits.
///
/// Makes newly built AS data visible to subsequent AS builds (e.g. TLAS reading
/// BLAS), compaction/postbuild copies, and compute/graphics ray-query shaders.
pub fn as_build_post_barrier() -> ash::vk::MemoryBarrier2<'static> {
    use ash::vk::{AccessFlags2, MemoryBarrier2, PipelineStageFlags2};
    MemoryBarrier2::default()
        .src_stage_mask(PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .src_access_mask(
            AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR | AccessFlags2::SHADER_WRITE,
        )
        .dst_stage_mask(
            PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR
                | PipelineStageFlags2::COMPUTE_SHADER
                | PipelineStageFlags2::ALL_GRAPHICS,
        )
        .dst_access_mask(
            AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                | AccessFlags2::SHADER_READ
                | AccessFlags2::UNIFORM_READ
                | AccessFlags2::SHADER_WRITE
                | AccessFlags2::TRANSFER_READ,
        )
}

/// Default acceleration-structure slab size (64 MiB).
pub const AS_SLAB_BYTES: u64 = 64 * 1024 * 1024;
/// Reclaimable tiered acceleration-structure slab size (8 MiB, `R1`).
pub const AS_RECLAIMABLE_SLAB_BYTES: u64 = 8 * 1024 * 1024;
/// Tight-VRAM acceleration-structure slab size (2 MiB).
pub const AS_TIGHT_SLAB_BYTES: u64 = 2 * 1024 * 1024;

/// Checks whether a full AS build requiring `required_bytes` fits inside a destination reservation
/// of `dest_range_bytes`, preventing fallback rebuilds from overwriting neighboring compacted
/// BLASes.
#[inline]
pub const fn build_room_fits(dest_range_bytes: u64, required_bytes: u64) -> bool {
    required_bytes > 0 && required_bytes <= dest_range_bytes
}
/// Frames a static BVH arena may remain untouched before `GetWriteWatch` is skipped (`R4`).
pub const BVH_COLD_ARENA_FRAMES: u64 = 120;
/// Required Vulkan `VK_KHR_acceleration_structure` buffer offset alignment (256 bytes).
pub const AS_ALIGN_BYTES: u64 = 256;
/// Required Vulkan `minAccelerationStructureScratchOffsetAlignment` (256 bytes, conservative across vendors).
pub const AS_SCRATCH_ALIGN_BYTES: u64 = 256;
/// Number of buckets in the GPU-readable BLAS-VA hash table (power of 2).
pub const BLAS_HASH_BUCKETS: usize = 65_536;
/// Maximum byte length of a BVH compacted-size copy eligible for post-list deferral.
pub const LATE_SIZE_COPY_MAX_BYTES: usize = 64;
/// 4 KiB page size used to track BVH builder size-output pages.
pub const BVH_SIZE_PAGE_BYTES: u64 = 4096;
/// 64 KiB directory page size for BVH arena capacity budgeting.
pub const BVH_DIR_PAGE_BYTES: u64 = 64 * 1024;
/// Frames a retired BVH slice waits in quarantine before its memory may be reused.
pub const BVH_RETIRE_FRAMES: u64 = 4;
/// Frames a non-packed BVH entry may sit untouched before emergency cold reclamation.
pub const BVH_COLD_FRAMES: u64 = 600;
/// Minimum frames between emergency reclaim scans when usage remains at or above cap.
pub const BVH_RECLAIM_BACKOFF_FRAMES: u64 = 8;

/// Returns the configured BVH arena cap in 64 KiB pages (`STRATA_BVH_MAX_MB`,
/// default 1536 MiB, clamped to 512..=3072 MiB).
pub fn max_bvh_pages() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let mb = crate::envx::var("STRATA_BVH_MAX_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1536)
            .clamp(512, 3072);
        ((mb << 20) / BVH_DIR_PAGE_BYTES) as usize
    })
}

/// Whether BVH compacted-size copy deferral is enabled (`STRATA_BVH_SIZE_COPY`, default on).
pub fn bvh_size_copies_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_BVH_SIZE_COPY")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Whether the unified single raw-UAV BVH arena pool is enabled (`STRATA_BVH_ONE_ARENA=1`
/// or `STRATA_BVH_ONE_ARENA=1`, `R4`).
pub fn bvh_one_arena_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_BVH_ONE_ARENA")
            .ok()
            .is_some_and(|v| v.trim() == "1")
    })
}

/// Whether the title is to trace rays: as `STRATA_RT_MODE` says (`hw`, `sw`,
/// `native`, `dual`, `on` or `1`; `off` or `0`), else whether the card has
/// ray tracing hardware. Off, the title sees a device without ray tracing, and
/// the screen-space indirect light ([`crate::ambient_rt`]) stands in; on, that
/// one stays out.
pub fn enabled() -> bool {
    static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| asked(crate::envx::var("STRATA_RT_MODE").ok().as_deref()));
    asked.unwrap_or_else(|| {
        look_at_card(None);
        card_traces()
    })
}

/// What the mode asks for; `None`: nothing, the card decides.
fn asked(mode: Option<&str>) -> Option<bool> {
    match mode?.trim().to_ascii_lowercase().as_str() {
        "hw" | "sw" | "native" | "dual" | "on" | "1" => Some(true),
        "off" | "0" | "none" | "false" => Some(false),
        _ => None,
    }
}

const NOT_LOOKED: u8 = 0;
const NO_RAYS: u8 = 1;
const RAYS: u8 = 2;
/// Whether the device in use can trace rays itself (whatever [`enabled`] says).
static CARD_TRACES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(NOT_LOOKED);

pub(crate) fn note_card(traces: bool) {
    let known = if traces { RAYS } else { NO_RAYS };
    CARD_TRACES.store(known, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the device in use has ray tracing hardware.
pub fn card_traces() -> bool {
    CARD_TRACES.load(std::sync::atomic::Ordering::Relaxed) == RAYS
}

/// Looks whether the card the title will run on (`selector` as for
/// `ComputeRunner::new_on`) has ray tracing hardware, unless that is known:
/// which of the title's DLLs are loaded depends on it, before the device is
/// made. The device made later has the last word.
pub fn look_at_card(selector: Option<&str>) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if CARD_TRACES.load(std::sync::atomic::Ordering::Relaxed) != NOT_LOOKED {
            return;
        }
        // SAFETY: the instance is destroyed after its last use.
        let found = unsafe { first_card_traces(selector) }.unwrap_or(false);
        let _ = CARD_TRACES.compare_exchange(
            NOT_LOOKED,
            if found { RAYS } else { NO_RAYS },
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        );
    });
}

unsafe fn first_card_traces(selector: Option<&str>) -> Option<bool> {
    use ash::vk;
    unsafe {
        let entry = ash::Entry::load().ok()?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = entry.create_instance(&info, None).ok()?;
        let traces =
            crate::context::physical_device_candidates(&instance, selector, &mut Vec::new())
                .ok()
                .and_then(|c| c.first().copied())
                .map(|card| {
                    let has = instance
                        .enumerate_device_extension_properties(card)
                        .is_ok_and(|exts| {
                            [
                                ash::khr::acceleration_structure::NAME,
                                ash::khr::deferred_host_operations::NAME,
                                ash::khr::ray_query::NAME,
                            ]
                            .iter()
                            .all(|n| {
                                exts.iter()
                                    .any(|e| e.extension_name_as_c_str().is_ok_and(|e| e == *n))
                            })
                        });
                    if !has {
                        return false;
                    }
                    let mut build = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
                    let mut query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
                    let mut all = vk::PhysicalDeviceFeatures2::default()
                        .push_next(&mut build)
                        .push_next(&mut query);
                    instance.get_physical_device_features2(card, &mut all);
                    let props = instance.get_physical_device_properties(card);
                    build.acceleration_structure == vk::TRUE
                        && query.ray_query == vk::TRUE
                        && in_hardware(
                            props.vendor_id,
                            &props
                                .device_name_as_c_str()
                                .unwrap_or_default()
                                .to_string_lossy(),
                        )
                });
        instance.destroy_instance(None);
        traces
    }
}

/// Whether a card whose driver offers ray queries does them in hardware:
/// NVIDIA's offers them on the GTX 10 and 16 series, in shaders.
pub(crate) fn in_hardware(vendor: u32, name: &str) -> bool {
    vendor != 0x10de || !name.to_ascii_uppercase().contains("GTX")
}

#[cfg(test)]
mod mode_tests {
    #[test]
    fn the_card_decides_unless_a_mode_is_named() {
        for card in [None, Some(""), Some("auto"), Some("nonsense")] {
            assert_eq!(super::asked(card), None, "{card:?}");
        }
        for off in ["0", "off", " OFF "] {
            assert_eq!(super::asked(Some(off)), Some(false), "{off}");
        }
        for on in ["hw", "SW", " native ", "dual", "on", "1"] {
            assert_eq!(super::asked(Some(on)), Some(true), "{on}");
        }
    }

    #[test]
    fn rays_in_shaders_are_not_hardware() {
        assert!(!super::in_hardware(0x10de, "NVIDIA GeForce GTX 1660 Ti"));
        assert!(super::in_hardware(0x10de, "NVIDIA GeForce RTX 3060"));
        assert!(super::in_hardware(0x1002, "AMD Radeon RX 6700 XT"));
    }

    /// The look before the device is made and the device agree.
    #[test]
    fn the_look_ahead_agrees_with_the_device() {
        let Ok(_runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        // SAFETY: as in `look_at_card`.
        let ahead = unsafe { super::first_card_traces(None) };
        assert_eq!(ahead, Some(super::card_traces()));
    }
}

static HW_RT_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Marks whether hardware ray tracing (DXR / `VK_KHR_acceleration_structure`) is active (`R2`).
pub fn set_hw_rt_active(active: bool) {
    HW_RT_ACTIVE.store(active, std::sync::atomic::Ordering::Relaxed);
}

/// Returns whether hardware ray tracing is currently active (`R2`).
pub fn is_hw_rt_active() -> bool {
    HW_RT_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Guard disabling UNIFIED copy-back when hardware RT is active to prevent DXR flicker (`R2`).
#[inline]
pub const fn allow_unified_copy_back(hw_rt_active: bool) -> bool {
    !hw_rt_active
}

/// Live process-wide check for whether UNIFIED copy-back is permitted (`R2`).
#[inline]
pub fn unified_copy_back_allowed() -> bool {
    allow_unified_copy_back(is_hw_rt_active())
}

/// Owned DXR build recipe whose `build_dest` must be retargeted when cloned (`R3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DxrBuildRecipe {
    pub build_dest: u64,
    pub source_va: u64,
    pub scratch_va: u64,
    pub primitive_count: u32,
    pub allow_update: bool,
    pub flags: u32,
}

impl DxrBuildRecipe {
    /// Clones this recipe and retargets `build_dest` to `new_dest` so copying a
    /// DXR build recipe never silently overwrites the source acceleration structure (`R3`).
    #[inline]
    pub const fn clone_retargeted(&self, new_dest: u64) -> Self {
        Self {
            build_dest: new_dest,
            source_va: self.source_va,
            scratch_va: self.scratch_va,
            primitive_count: self.primitive_count,
            allow_update: self.allow_update,
            flags: self.flags,
        }
    }
}

/// Per-arena metadata tracked inside [`UnifiedBvhArenaPool`] (`R4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhArenaRecord {
    pub id: u32,
    pub offset: u64,
    pub size: u64,
    pub device_address: u64,
    pub is_static: bool,
    pub last_write_frame: u64,
    pub dirty: bool,
}

/// Single reserved raw-UAV pool for BVH arenas with cold-arena write-watch skipping
/// and backoff-protected reclamation (`R4`).
pub struct UnifiedBvhArenaPool {
    base_bda: u64,
    capacity: u64,
    cursor: u64,
    arenas: HashMap<u32, BvhArenaRecord>,
    free_ranges: Vec<(u64, u64)>,
    next_reclaim_frame: u64,
    reclaim_thrash_skips: u64,
}

impl UnifiedBvhArenaPool {
    pub fn new(base_bda: u64, capacity: u64) -> Self {
        Self {
            base_bda,
            capacity,
            cursor: 0,
            arenas: HashMap::new(),
            free_ranges: Vec::new(),
            next_reclaim_frame: 0,
            reclaim_thrash_skips: 0,
        }
    }

    pub fn free_bytes(&self) -> u64 {
        let free_list: u64 = self.free_ranges.iter().map(|&(_, len)| len).sum();
        self.capacity
            .saturating_sub(self.cursor)
            .saturating_add(free_list)
    }

    pub fn reclaim_thrash_skips(&self) -> u64 {
        self.reclaim_thrash_skips
    }

    pub fn arena_count(&self) -> usize {
        self.arenas.len()
    }

    /// Sub-allocates a 256-byte-aligned BVH arena from the unified raw-UAV pool.
    pub fn alloc_arena(
        &mut self,
        id: u32,
        size: u64,
        is_static: bool,
        frame: u64,
    ) -> Option<BvhArenaRecord> {
        let aligned = align_up(size.max(AS_ALIGN_BYTES), AS_ALIGN_BYTES);
        let offset = if let Some((idx, &(off, len))) = self
            .free_ranges
            .iter()
            .enumerate()
            .filter(|(_, (_, len))| *len >= aligned)
            .min_by_key(|(_, (_, len))| *len)
        {
            self.free_ranges.swap_remove(idx);
            let rem = len - aligned;
            if rem >= AS_ALIGN_BYTES {
                self.free_ranges.push((off + aligned, rem));
            }
            off
        } else {
            let off = align_up(self.cursor, AS_ALIGN_BYTES);
            if off.saturating_add(aligned) > self.capacity {
                return None;
            }
            self.cursor = off + aligned;
            off
        };
        let rec = BvhArenaRecord {
            id,
            offset,
            size: aligned,
            device_address: self.base_bda.saturating_add(offset),
            is_static,
            last_write_frame: frame,
            dirty: false,
        };
        if let Some(old) = self.arenas.insert(id, rec) {
            self.free_ranges.push((old.offset, old.size));
        }
        Some(rec)
    }

    /// Marks an arena as written on `frame`, re-enabling write-watch until it cools again.
    pub fn mark_arena_written(&mut self, id: u32, frame: u64) {
        if let Some(rec) = self.arenas.get_mut(&id) {
            rec.last_write_frame = frame;
            rec.dirty = true;
        }
    }

    /// Clears the dirty flag after syncing an arena.
    pub fn clear_arena_dirty(&mut self, id: u32) {
        if let Some(rec) = self.arenas.get_mut(&id) {
            rec.dirty = false;
        }
    }

    /// Returns `true` when `GetWriteWatch` can be skipped for a cold static arena (`R4`).
    pub fn should_skip_write_watch(&self, id: u32, current_frame: u64) -> bool {
        let Some(rec) = self.arenas.get(&id) else {
            return false;
        };
        rec.is_static
            && !rec.dirty
            && current_frame.saturating_sub(rec.last_write_frame) >= BVH_COLD_ARENA_FRAMES
    }

    /// Reclaims cold arenas with thrash-backoff so VRAM pressure never deadlocks (`R4`).
    pub fn reclaim_cold_arenas(&mut self, current_frame: u64, min_free_bytes: u64) -> usize {
        if self.free_bytes() >= min_free_bytes {
            self.next_reclaim_frame = 0;
            return 0;
        }
        if self.next_reclaim_frame != 0
            && current_frame != u64::MAX
            && current_frame < self.next_reclaim_frame
        {
            self.reclaim_thrash_skips += 1;
            return 0;
        }
        let cutoff = current_frame.saturating_sub(BVH_COLD_ARENA_FRAMES);
        let cold: Vec<u32> = self
            .arenas
            .iter()
            .filter_map(|(&id, rec)| (rec.last_write_frame <= cutoff).then_some(id))
            .collect();
        let reclaimed = cold.len();
        for id in cold {
            if let Some(rec) = self.arenas.remove(&id) {
                self.free_ranges.push((rec.offset, rec.size));
            }
        }
        self.next_reclaim_frame = if self.free_bytes() < min_free_bytes {
            current_frame.saturating_add(BVH_RECLAIM_BACKOFF_FRAMES)
        } else {
            0
        };
        reclaimed
    }
}

/// Deferred small copy of a BVH compacted size into CPU-visible title memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeferredSizeCopy {
    pub dst_va: u64,
    pub src_va: u64,
    pub len: usize,
}

/// Saved recipe for a reclaimed BLAS so it can be rehydrated without losing
/// its primitive count or update flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RehydrateRecipe {
    pub guest_va: u64,
    pub primitive_count: u32,
    pub allow_update: bool,
    pub last_size: u64,
}

/// Quarantined AS slice awaiting [`BVH_RETIRE_FRAMES`] before reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiredAsSlice {
    pub slice: AsSlabSlice,
    pub retired_frame: u64,
}

/// Sub-allocation inside a 64 MiB AS memory slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsSlabSlice {
    pub slab_index: u32,
    pub offset: u64,
    pub size: u64,
    pub device_address: u64,
}

/// Sub-allocation inside an AS build/update scratch buffer slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchSlice {
    pub slab_index: u32,
    pub offset: u64,
    pub size: u64,
    pub device_address: u64,
}

#[derive(Debug)]
struct AsSlab {
    base_bda: u64,
    capacity: u64,
    cursor: u64,
}

/// Tracked BLAS entry mapped from a console guest BVH address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlasEntry {
    pub guest_va: u64,
    pub slice: AsSlabSlice,
    pub primitive_count: u32,
    pub allow_update: bool,
    pub compacted: bool,
    pub last_used_frame: u64,
}

/// GPU-side 16-byte hash table bucket mapping `guest_va` → `host_as_bda`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BlasHashBucket {
    pub guest_va: u64,
    pub host_as_bda: u64,
}

/// Pending static BLAS compaction request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactRequest {
    pub guest_va: u64,
    pub compacted_size: u64,
}

/// Acceleration-structure manager stats.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RtStats {
    pub slab_count: usize,
    pub blas_count: usize,
    pub refits: u64,
    pub rebuilds: u64,
    pub compactions: u64,
    pub total_allocated_bytes: u64,
    pub blas_dedup_hits: u64,
    pub ptlas_partitions_skipped: u64,
    pub omm_geometries_built: u64,
    pub clas_clusters_built: u64,
}

/// Maximum cached `(as_type, num_descs) -> max_bytes` prebuild size entries.
pub const MAX_PREBUILD_CACHE_ENTRIES: usize = 8192;

/// Vendor-agnostic `VK_KHR_acceleration_structure` BLAS/TLAS slab & hash-table manager.
pub struct AccelStructManager {
    slabs: Vec<AsSlab>,
    scratch_slabs: Vec<AsSlab>,
    blas_by_guest: std::collections::BTreeMap<u64, BlasEntry>,
    /// 1 MiB VA bucket occupancy counts (`guest_va >> 20 -> count`) for O(1)
    /// empty-bucket fast-path on [`Self::invalidate_guest_range`].
    va_buckets: HashMap<u64, u32>,
    /// Lock-free 16 KiB L1-resident `4096 x AtomicU32` 1 MiB VA bucket filter
    /// so memory-free callers can skip locking `AccelStructManager` on the
    /// common miss path.
    atomic_va_buckets: std::sync::Arc<AtomicVaBuckets>,
    hash_table: Vec<BlasHashBucket>,
    dirty_buckets: Vec<usize>,
    prebuild_cache: HashMap<(u32, u32), u64>,
    compact_queue: VecDeque<CompactRequest>,
    /// 4 KiB pages where BVH size-query shaders write compacted sizes.
    size_pages: BTreeSet<u64>,
    /// Small compacted-size copies deferred until after command-list completion.
    deferred_size_copies: Vec<DeferredSizeCopy>,
    /// Quarantined slices waiting [`BVH_RETIRE_FRAMES`] before reuse.
    retired_slices: VecDeque<RetiredAsSlice>,
    /// Free reusable slices that have cleared quarantine.
    reusable_slices: Vec<AsSlabSlice>,
    /// Saved recipes of reclaimed BLASes for fast rehydration.
    rehydrate_recipes: std::collections::BTreeMap<u64, RehydrateRecipe>,
    /// Next frame on which an emergency reclaim scan is allowed (thrash backoff).
    next_reclaim_frame: u64,
    /// Last observed frame index (used for retiring slices during compaction).
    current_frame: u64,
    tlas_bda: u64,
    /// Staged TLAS BDAs keyed by recording command-list ID, promoted to `tlas_bda`
    /// only when the building command list is submitted so parallel lists never
    /// traverse unbuilt `VK_KHR_acceleration_structure` memory.
    pending_tlas_by_list: HashMap<u64, u64>,
    stats: RtStats,
    /// Round-2 resident BLAS compaction/eviction tracker (`rt_diff`).
    pub round2: crate::rt_diff::ResidentBlasRound2,
    /// Single-pass Fast Build Tree (FBT) BVH4 builder (`rt_diff`).
    pub fbt_builder: crate::rt_diff::SinglePassFbtBuilder,
    /// 30-second GC grace tracker for compacted static BLASes.
    pub static_blas_gc: StaticBlasGcGraceTracker,
    /// Live ray-tracing diff validator (`RtDiffConfig` / `RtSampleHit` / `RtDiffReport`).
    pub diff_validator: RtDiffValidator,
    /// Most recent live RT diff report.
    pub last_diff_report: Option<RtDiffReport>,
    /// BVH traversal page sampler & loop probe (`STRATA_PAGE_SAMPLE` / `STRATA_LOOP_PROBE`).
    pub loop_probe: BvhLoopProbe,
    /// Static BLAS content-hash deduplication cache.
    pub blas_dedup: crate::rt_ext::BlasDedupCache,
    /// PTLAS / RT-MLAS spatial & static/dynamic TLAS partition planner.
    pub ptlas: crate::rt_ext::PartitionedTlasManager,
    /// CLAS cluster planner for dynamic/skinned BLASes.
    pub clas: crate::rt_ext::ClusterBlasManager,
    /// Opacity MicroMap (`VK_EXT_opacity_micromap`) builder & cache.
    pub omm: crate::rt_ext::OpacityMicromapManager,
}

impl Default for AccelStructManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AccelStructManager {
    pub fn new() -> Self {
        Self {
            slabs: Vec::new(),
            scratch_slabs: Vec::new(),
            blas_by_guest: std::collections::BTreeMap::new(),
            va_buckets: HashMap::new(),
            atomic_va_buckets: std::sync::Arc::new(AtomicVaBuckets::new()),
            hash_table: vec![BlasHashBucket::default(); BLAS_HASH_BUCKETS],
            dirty_buckets: Vec::new(),
            prebuild_cache: HashMap::new(),
            compact_queue: VecDeque::new(),
            size_pages: BTreeSet::new(),
            deferred_size_copies: Vec::new(),
            retired_slices: VecDeque::new(),
            reusable_slices: Vec::new(),
            rehydrate_recipes: std::collections::BTreeMap::new(),
            next_reclaim_frame: 0,
            current_frame: 0,
            tlas_bda: 0,
            pending_tlas_by_list: HashMap::new(),
            stats: RtStats::default(),
            round2: crate::rt_diff::ResidentBlasRound2::new(
                (max_bvh_pages() as u64).saturating_mul(BVH_DIR_PAGE_BYTES),
            ),
            fbt_builder: crate::rt_diff::SinglePassFbtBuilder::new(),
            static_blas_gc: StaticBlasGcGraceTracker::default(),
            diff_validator: RtDiffValidator::new(RtDiffConfig::from_env()),
            last_diff_report: None,
            loop_probe: BvhLoopProbe::from_env(),
            blas_dedup: crate::rt_ext::BlasDedupCache::new(),
            ptlas: crate::rt_ext::PartitionedTlasManager::default(),
            clas: crate::rt_ext::ClusterBlasManager::new(),
            omm: crate::rt_ext::OpacityMicromapManager::new(),
        }
    }

    /// Build a BVH4 Fast Build Tree (FBT) in a single bottom-up pass and
    /// return the root node index.
    pub fn build_single_pass_fbt(&mut self, triangles: &[([f32; 3], [f32; 3], [f32; 3])]) -> u32 {
        self.fbt_builder.build(triangles)
    }

    /// Live RT submission entry point that builds a single-pass FBT for `guest_va`
    /// and updates the current frame counter.
    pub fn submit_fbt_blas(
        &mut self,
        guest_va: u64,
        triangles: &[([f32; 3], [f32; 3], [f32; 3])],
        frame: u64,
    ) -> u32 {
        self.current_frame = self.current_frame.max(frame);
        let root = self.build_single_pass_fbt(triangles);
        self.loop_probe.record_bvh_page(guest_va >> 12);
        root
    }

    /// Live RT diff/probe validation hook invoked during RT submission when
    /// `STRATA_RT_DIFF` is enabled.
    pub fn validate_rt_submission(
        &mut self,
        reference_hits: &[RtSampleHit],
        candidate_hits: &[RtSampleHit],
    ) -> Option<&RtDiffReport> {
        if !self.diff_validator.config.enabled {
            return None;
        }
        let report =
            self.diff_validator
                .validate_frame(self.current_frame, reference_hits, candidate_hits);
        self.last_diff_report = Some(report);
        self.last_diff_report.as_ref()
    }

    /// Register a resident BLAS in Round-2 compaction/eviction tracking,
    /// compact it, and evict cold entries if over budget.
    pub fn register_round2_blas(
        &mut self,
        guest_va: u64,
        uncompacted_bytes: u64,
        compacted_bytes: u64,
        frame: u64,
        min_idle_frames: u64,
    ) -> Vec<u64> {
        self.round2.register(guest_va, uncompacted_bytes, frame);
        let _ = self.round2.compact(guest_va, compacted_bytes);
        self.static_blas_gc
            .record_use(guest_va, frame.saturating_mul(16), true);
        self.round2.evict_cold(frame, min_idle_frames)
    }

    /// Dual-dispatch diff comparing SW-BVH vs native HW RT ray results.
    pub fn diff_dual_dispatch(
        sw_results: &[crate::rt_diff::RtRayResult],
        native_results: &[crate::rt_diff::RtRayResult],
        t_epsilon: f32,
    ) -> crate::rt_diff::RtDiffReport {
        crate::rt_diff::diff_sw_vs_native_rt(sw_results, native_results, t_epsilon)
    }

    pub fn stats(&self) -> RtStats {
        RtStats {
            blas_dedup_hits: self.blas_dedup.hits,
            ptlas_partitions_skipped: self.ptlas.total_skipped,
            omm_geometries_built: self.omm.built_count,
            clas_clusters_built: self.clas.clusters_built,
            ..self.stats
        }
    }

    pub fn tlas_bda(&self) -> u64 {
        self.tlas_bda
    }

    /// Returns the currently published (submitted) TLAS BDA safe for ray traversal.
    pub fn shown_tlas_bda(&self) -> u64 {
        self.tlas_bda
    }

    pub fn set_tlas_bda(&mut self, bda: u64) {
        self.tlas_bda = bda;
    }

    /// Stages a TLAS BDA built by command list `list_id` without publishing it
    /// to concurrent readers until [`Self::publish_tlas_for_submit`] is called.
    pub fn stage_tlas_bda(&mut self, list_id: u64, bda: u64) {
        self.pending_tlas_by_list.insert(list_id, bda);
    }

    /// Publishes any TLAS BDA staged by `list_id` upon command-list submission.
    pub fn publish_tlas_for_submit(&mut self, list_id: u64) -> Option<u64> {
        let bda = self.pending_tlas_by_list.remove(&list_id)?;
        self.tlas_bda = bda;
        Some(bda)
    }

    /// Drops a staged TLAS BDA if its recording command list is reset or discarded.
    pub fn discard_staged_tlas(&mut self, list_id: u64) {
        self.pending_tlas_by_list.remove(&list_id);
    }

    /// Synchronous compacted-size query answer for a tracked BLAS (0 if unknown).
    pub fn synchronous_compacted_size(&self, guest_va: u64) -> u64 {
        self.blas_by_guest
            .get(&guest_va)
            .map(|e| e.slice.size)
            .unwrap_or(0)
    }

    /// Retargets a copied BVH build recipe from `old_dest` to `new_dest`.
    pub fn retarget_copied_recipe_dest(&mut self, old_dest: u64, new_dest: u64) -> bool {
        if let Some(mut entry) = self.blas_by_guest.remove(&old_dest) {
            self.remove_hash(old_dest);
            entry.guest_va = new_dest;
            self.insert_hash(new_dest, entry.slice.device_address);
            if let Some(replaced) = self.blas_by_guest.insert(new_dest, entry) {
                self.retire_slice(replaced.slice, self.current_frame);
            } else {
                self.atomic_va_buckets.inc_va(new_dest);
            }
            self.stats.blas_count = self.blas_by_guest.len();
            true
        } else {
            false
        }
    }

    /// GPU-written `blas_last_epoch` UAV liveness sweep: evicts BLAS entries
    /// whose GPU epoch is older than `current_epoch.saturating_sub(grace_epochs)`.
    pub fn sweep_by_gpu_epoch(
        &mut self,
        gpu_epochs: &HashMap<u64, u64>,
        current_epoch: u64,
        grace_epochs: u64,
    ) -> usize {
        self.current_frame = self.current_frame.max(current_epoch);
        let cutoff = current_epoch.saturating_sub(grace_epochs);
        let stale: Vec<u64> = self
            .blas_by_guest
            .iter()
            .filter_map(|(&va, entry)| {
                let last = gpu_epochs
                    .get(&va)
                    .copied()
                    .unwrap_or(entry.last_used_frame);
                (last < cutoff).then_some(va)
            })
            .collect();
        let evicted = stale.len();
        for va in stale {
            if let Some(entry) = self.blas_by_guest.remove(&va) {
                self.remove_hash(va);
                self.retire_slice(entry.slice, current_epoch);
            }
        }
        self.stats.blas_count = self.blas_by_guest.len();
        evicted
    }

    /// Returns `true` when RT is disabled and BVH/skinning build passes can be skipped.
    pub const fn should_skip_bvh_pass(rt_enabled: bool) -> bool {
        !rt_enabled
    }

    /// Bounded async static BVH4 build quota check per frame.
    pub const fn within_async_bvh4_quota(built_this_frame: usize, max_per_frame: usize) -> bool {
        built_this_frame < max_per_frame
    }

    /// Filters late CPU writebacks targeting active BLAS guest VAs.
    pub fn is_late_writeback_filtered(&self, guest_va: u64) -> bool {
        self.blas_by_guest.contains_key(&guest_va)
    }

    /// Register a newly allocated 64 MiB Vulkan AS backing slab with its base BDA.
    pub fn add_slab(&mut self, base_bda: u64, capacity: u64) -> u32 {
        let idx = self.slabs.len() as u32;
        self.slabs.push(AsSlab {
            base_bda,
            capacity,
            cursor: 0,
        });
        self.stats.slab_count = self.slabs.len();
        idx
    }

    /// Register a newly allocated Vulkan AS build/update scratch slab with its base BDA.
    pub fn add_scratch_slab(&mut self, base_bda: u64, capacity: u64) -> u32 {
        let idx = self.scratch_slabs.len() as u32;
        self.scratch_slabs.push(AsSlab {
            base_bda,
            capacity,
            cursor: 0,
        });
        idx
    }

    /// Sub-allocate a scratch buffer slice aligned to `align.max(AS_SCRATCH_ALIGN_BYTES)`.
    pub fn alloc_scratch(&mut self, size: u64, align: u64) -> Option<ScratchSlice> {
        let eff_align = align.max(AS_SCRATCH_ALIGN_BYTES).next_power_of_two();
        let aligned_size = align_up(size.max(eff_align), eff_align);
        for (i, slab) in self.scratch_slabs.iter_mut().enumerate() {
            let off = align_up(slab.cursor, eff_align);
            if off.saturating_add(aligned_size) <= slab.capacity {
                slab.cursor = off + aligned_size;
                return Some(ScratchSlice {
                    slab_index: i as u32,
                    offset: off,
                    size: aligned_size,
                    device_address: slab.base_bda + off,
                });
            }
        }
        None
    }

    /// Resets all scratch slab cursors (called after build/update command submission completes).
    pub fn reset_scratch(&mut self) {
        for slab in &mut self.scratch_slabs {
            slab.cursor = 0;
        }
    }

    /// Total bytes currently consumed across all scratch slabs.
    pub fn scratch_used_bytes(&self) -> u64 {
        self.scratch_slabs.iter().map(|s| s.cursor).sum()
    }

    /// Total bytes currently available in the reusable (post-quarantine) free pool.
    pub fn reusable_bytes(&self) -> u64 {
        self.reusable_slices.iter().map(|s| s.size).sum()
    }

    /// Number of slices currently waiting in retirement quarantine.
    pub fn retired_count(&self) -> usize {
        self.retired_slices.len()
    }

    /// Sub-allocate a 256-byte-aligned AS slice using best-fit over cleared
    /// quarantine slices (splitting any 256-byte-aligned remainder) before
    /// bumping slab cursors.
    pub fn alloc_slice(&mut self, size: u64) -> Option<AsSlabSlice> {
        let aligned_size = align_up(size.max(AS_ALIGN_BYTES), AS_ALIGN_BYTES);
        if let Some((pos, _)) = self
            .reusable_slices
            .iter()
            .enumerate()
            .filter(|(_, s)| s.size >= aligned_size)
            .min_by_key(|(_, s)| s.size)
        {
            let slice = self.reusable_slices.swap_remove(pos);
            let remainder = slice.size - aligned_size;
            if remainder >= AS_ALIGN_BYTES {
                self.reusable_slices.push(AsSlabSlice {
                    slab_index: slice.slab_index,
                    offset: slice.offset + aligned_size,
                    size: remainder,
                    device_address: slice.device_address + aligned_size,
                });
            }
            return Some(AsSlabSlice {
                slab_index: slice.slab_index,
                offset: slice.offset,
                size: aligned_size,
                device_address: slice.device_address,
            });
        }
        for (i, slab) in self.slabs.iter_mut().enumerate() {
            let off = align_up(slab.cursor, AS_ALIGN_BYTES);
            if off.saturating_add(aligned_size) <= slab.capacity {
                slab.cursor = off + aligned_size;
                self.stats.total_allocated_bytes += aligned_size;
                return Some(AsSlabSlice {
                    slab_index: i as u32,
                    offset: off,
                    size: aligned_size,
                    device_address: slab.base_bda + off,
                });
            }
        }
        None
    }

    /// Records 4 KiB pages written by BVH compacted-size query shaders.
    pub fn record_size_pages(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        let first = addr / BVH_SIZE_PAGE_BYTES;
        let last = addr.saturating_add(len - 1) / BVH_SIZE_PAGE_BYTES;
        for page in first..=last {
            self.size_pages.insert(page);
        }
    }

    /// Returns `true` if `[addr, addr + len)` overlaps any recorded BVH size page.
    pub fn in_size_pages(&self, addr: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let first = addr / BVH_SIZE_PAGE_BYTES;
        let last = addr.saturating_add(len - 1) / BVH_SIZE_PAGE_BYTES;
        self.size_pages.range(first..=last).next().is_some()
    }

    /// Determines whether a small copy (`len <= 64`) from `src_va` to `dst_va`
    /// must be deferred until after command-list execution so compaction does
    /// not read a stale size and overrun adjacent AS memory.
    pub fn should_defer_size_copy(
        &self,
        dst_has_host_copy: bool,
        src_va: u64,
        src_written_by_shader: bool,
        len: usize,
    ) -> bool {
        if !bvh_size_copies_enabled() || len == 0 || len > LATE_SIZE_COPY_MAX_BYTES {
            return false;
        }
        if dst_has_host_copy {
            return false;
        }
        src_written_by_shader || self.in_size_pages(src_va, len as u64)
    }

    /// Queues a compacted-size copy to be executed once the enclosing list finishes.
    pub fn defer_size_copy(&mut self, dst_va: u64, src_va: u64, len: usize) {
        self.deferred_size_copies.push(DeferredSizeCopy {
            dst_va,
            src_va,
            len,
        });
    }

    /// Drains all deferred compacted-size copies after command-list completion.
    pub fn drain_deferred_size_copies(&mut self) -> Vec<DeferredSizeCopy> {
        std::mem::take(&mut self.deferred_size_copies)
    }

    /// Quarantines a freed AS slice for [`BVH_RETIRE_FRAMES`] so in-flight GPU
    /// rays never read overwritten bytes.
    pub fn retire_slice(&mut self, slice: AsSlabSlice, current_frame: u64) {
        self.current_frame = self.current_frame.max(current_frame);
        self.retired_slices.push_back(RetiredAsSlice {
            slice,
            retired_frame: current_frame,
        });
    }

    /// Moves quarantined slices whose retirement age has reached
    /// [`BVH_RETIRE_FRAMES`] into the reusable pool and coalesces adjacent
    /// free slices within the same slab.
    pub fn pump_retired_slices(&mut self, current_frame: u64) -> usize {
        self.current_frame = self.current_frame.max(current_frame);
        let mut released = 0usize;
        while let Some(front) = self.retired_slices.front() {
            if current_frame.saturating_sub(front.retired_frame) >= BVH_RETIRE_FRAMES {
                let item = self.retired_slices.pop_front().unwrap();
                self.reusable_slices.push(item.slice);
                released += 1;
            } else {
                break;
            }
        }
        if released > 0 && self.reusable_slices.len() > 1 {
            self.coalesce_reusable_slices();
        }
        released
    }

    fn coalesce_reusable_slices(&mut self) {
        self.reusable_slices
            .sort_unstable_by_key(|s| (s.slab_index, s.offset));
        let mut merged: Vec<AsSlabSlice> = Vec::with_capacity(self.reusable_slices.len());
        for s in self.reusable_slices.drain(..) {
            if let Some(last) = merged.last_mut()
                && last.slab_index == s.slab_index
                && last.offset.saturating_add(last.size) == s.offset
            {
                last.size += s.size;
                continue;
            }
            merged.push(s);
        }
        self.reusable_slices = merged;
    }

    /// Prepares rehydration of a previously reclaimed BLAS by returning its
    /// saved recipe and clearing the pending rehydrate record.
    pub fn prepare_rehydrate(&mut self, guest_va: u64) -> Option<RehydrateRecipe> {
        self.rehydrate_recipes.remove(&guest_va)
    }

    /// Emergency cold-BLAS reclamation with backoff (`BVH_RECLAIM_BACKOFF_FRAMES`)
    /// to prevent reclaim-thrash and VRAM deadlocks when usage stays at or above `cap_entries`.
    pub fn reclaim_cold_for_room(&mut self, current_frame: u64, cap_entries: usize) -> usize {
        // Always pump expired retired slices first so already-quarantined memory
        // becomes reusable without deadlocking or triggering unnecessary evictions (R4).
        let _ = self.pump_retired_slices(current_frame);
        if self.blas_by_guest.len() < cap_entries {
            return 0;
        }
        if self.next_reclaim_frame != 0
            && current_frame != u64::MAX
            && current_frame < self.next_reclaim_frame
        {
            return 0;
        }
        let cutoff = current_frame.saturating_sub(BVH_COLD_FRAMES);
        let cold: Vec<u64> = self
            .blas_by_guest
            .iter()
            .filter_map(|(&va, entry)| (entry.last_used_frame < cutoff).then_some(va))
            .collect();
        let reclaimed = cold.len();
        for va in cold {
            if let Some(entry) = self.blas_by_guest.remove(&va) {
                self.remove_hash(va);
                self.rehydrate_recipes.insert(
                    va,
                    RehydrateRecipe {
                        guest_va: va,
                        primitive_count: entry.primitive_count,
                        allow_update: entry.allow_update,
                        last_size: entry.slice.size,
                    },
                );
                self.retire_slice(entry.slice, current_frame);
            }
        }
        self.stats.blas_count = self.blas_by_guest.len();
        self.next_reclaim_frame = if self.blas_by_guest.len() >= cap_entries {
            current_frame.saturating_add(BVH_RECLAIM_BACKOFF_FRAMES)
        } else {
            0
        };
        reclaimed
    }

    /// Returns whether an in-place `PERFORM_UPDATE` refit is valid for `guest_va`.
    pub fn can_perform_update(&self, guest_va: u64, required_bytes: u64) -> bool {
        self.blas_by_guest
            .get(&guest_va)
            .is_some_and(|e| e.allow_update && build_room_fits(e.slice.size, required_bytes))
    }

    /// Register or update a BLAS for `guest_va`.
    /// Returns `true` if an existing dynamic BLAS can be refitted in-place.
    pub fn register_blas(
        &mut self,
        guest_va: u64,
        required_bytes: u64,
        primitive_count: u32,
        allow_update: bool,
        frame: u64,
    ) -> Option<(BlasEntry, bool)> {
        self.current_frame = self.current_frame.max(frame);
        if let Some(existing) = self.blas_by_guest.get_mut(&guest_va) {
            if existing.allow_update
                && allow_update
                && existing.primitive_count == primitive_count
                && required_bytes <= existing.slice.size
            {
                existing.last_used_frame = frame;
                self.stats.refits += 1;
                return Some((*existing, true));
            }
        }
        let slice = self.alloc_slice(required_bytes)?;
        let entry = BlasEntry {
            guest_va,
            slice,
            primitive_count,
            allow_update,
            compacted: false,
            last_used_frame: frame,
        };
        if let Some(old_entry) = self.blas_by_guest.insert(guest_va, entry) {
            self.retire_slice(old_entry.slice, frame);
        } else {
            self.atomic_va_buckets.inc_va(guest_va);
        }
        self.insert_hash(guest_va, slice.device_address);
        self.stats.blas_count = self.blas_by_guest.len();
        self.stats.rebuilds += 1;
        Some((entry, false))
    }

    /// Queue a static BLAS for asynchronous compaction once its queried compacted size is known.
    pub fn enqueue_compaction(&mut self, guest_va: u64, compacted_size: u64) {
        if let Some(entry) = self.blas_by_guest.get(&guest_va) {
            if !entry.allow_update && !entry.compacted && compacted_size < entry.slice.size {
                self.compact_queue.push_back(CompactRequest {
                    guest_va,
                    compacted_size,
                });
            }
        }
    }

    /// Process up to `budget` pending BLAS compactions, updating the GPU hash table
    /// and retiring the old uncompacted slices.
    pub fn process_compactions(&mut self, budget: usize) -> usize {
        let mut done = 0usize;
        while done < budget {
            let Some(req) = self.compact_queue.pop_front() else {
                break;
            };
            if !self.blas_by_guest.contains_key(&req.guest_va) {
                continue;
            }
            let Some(new_slice) = self.alloc_slice(req.compacted_size) else {
                self.compact_queue.push_front(req);
                break;
            };
            let old_slice = {
                let entry = self.blas_by_guest.get_mut(&req.guest_va).unwrap();
                let old = entry.slice;
                entry.slice = new_slice;
                entry.compacted = true;
                old
            };
            self.retire_slice(old_slice, self.current_frame);
            self.insert_hash(req.guest_va, new_slice.device_address);
            self.stats.compactions += 1;
            done += 1;
        }
        done
    }

    /// Lookup a host `VkAccelerationStructureKHR` device address by guest BVH VA.
    pub fn lookup_host_bda(&self, guest_va: u64) -> Option<u64> {
        let mask = BLAS_HASH_BUCKETS - 1;
        let mut idx = hash_va(guest_va) & mask;
        for _ in 0..64 {
            let b = self.hash_table[idx];
            if b.guest_va == guest_va {
                return Some(b.host_as_bda);
            }
            if b.guest_va == 0 {
                return None;
            }
            idx = (idx + 1) & mask;
        }
        self.blas_by_guest
            .get(&guest_va)
            .map(|e| e.slice.device_address)
    }

    /// Raw GPU-uploadable hash table slice (`65536 * 16 B = 1 MiB`).
    pub fn hash_table_slice(&self) -> &[BlasHashBucket] {
        &self.hash_table
    }

    /// Drains coalesced dirty VA-table bucket indices since the last upload.
    pub fn take_dirty_buckets(&mut self) -> Vec<usize> {
        let mut out = std::mem::take(&mut self.dirty_buckets);
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Caches a prebuild max-size answer keyed by `(as_type, num_descs)`.
    /// Bounded to [`MAX_PREBUILD_CACHE_ENTRIES`] to prevent unbounded growth.
    pub fn cache_prebuild_size(&mut self, as_type: u32, num_descs: u32, max_bytes: u64) {
        if self.prebuild_cache.len() >= MAX_PREBUILD_CACHE_ENTRIES
            && !self.prebuild_cache.contains_key(&(as_type, num_descs))
        {
            self.prebuild_cache.clear();
        }
        self.prebuild_cache.insert((as_type, num_descs), max_bytes);
    }

    /// O(1) BLAS eviction on heap/guest VA free: removes `guest_va` from the
    /// active BLAS map, rehydration recipes, hash table, and retires its slice.
    pub fn evict_blas(&mut self, guest_va: u64) -> bool {
        self.rehydrate_recipes.remove(&guest_va);
        let Some(entry) = self.blas_by_guest.remove(&guest_va) else {
            return false;
        };
        let bucket = guest_va >> 20;
        if let Some(count) = self.va_buckets.get_mut(&bucket) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.va_buckets.remove(&bucket);
            }
        }
        self.atomic_va_buckets.dec_va(guest_va);
        self.remove_hash(guest_va);
        self.retired_slices.push_back(RetiredAsSlice {
            slice: entry.slice,
            retired_frame: self.current_frame,
        });
        self.stats.blas_count = self.blas_by_guest.len();
        true
    }

    /// Range-invalidates all BLASes in `[lo, hi)` with an O(1) 1 MiB bucket
    /// fast-path when no resident BLASes overlap the freed range.
    pub fn invalidate_guest_range(&mut self, lo: u64, hi: u64) -> usize {
        if lo >= hi || self.blas_by_guest.is_empty() || !self.atomic_va_buckets.may_overlap(lo, hi)
        {
            return 0;
        }
        let first_bucket = lo >> 20;
        let last_bucket = hi.saturating_sub(1) >> 20;
        if !self.va_buckets.is_empty() {
            let mut any_occupied = false;
            for b in first_bucket..=last_bucket {
                if self.va_buckets.contains_key(&b) {
                    any_occupied = true;
                    break;
                }
            }
            if !any_occupied {
                return 0;
            }
        }
        let vas: Vec<u64> = self
            .blas_by_guest
            .range(lo..hi)
            .map(|(&va, _)| va)
            .collect();
        let mut evicted = 0usize;
        for va in vas {
            if self.evict_blas(va) {
                evicted += 1;
            }
        }
        evicted
    }

    /// Returns a lock-free handle to the 16 KiB `AtomicVaBuckets` filter.
    pub fn va_buckets(&self) -> std::sync::Arc<AtomicVaBuckets> {
        std::sync::Arc::clone(&self.atomic_va_buckets)
    }

    /// Looks up a previously cached prebuild max-size answer.
    pub fn lookup_prebuild_size(&self, as_type: u32, num_descs: u32) -> Option<u64> {
        self.prebuild_cache.get(&(as_type, num_descs)).copied()
    }

    /// GPU `blas_last_epoch` liveness sweep: evicts BLAS entries whose effective
    /// last-used epoch (max of CPU `last_used_frame` and GPU-written `blas_last_epoch`)
    /// is older than `current_epoch - grace_epochs`.
    pub fn sweep_stale_blas(
        &mut self,
        current_epoch: u64,
        grace_epochs: u64,
        gpu_last_epoch: &HashMap<u64, u64>,
    ) -> usize {
        self.current_frame = self.current_frame.max(current_epoch);
        let cutoff = current_epoch.saturating_sub(grace_epochs);
        let now_ms = current_epoch.saturating_mul(16);
        let stale: Vec<u64> = self
            .blas_by_guest
            .iter()
            .filter_map(|(&va, entry)| {
                let eff = entry
                    .last_used_frame
                    .max(gpu_last_epoch.get(&va).copied().unwrap_or(0));
                if eff >= cutoff {
                    return None;
                }
                if !self.static_blas_gc.can_collect(va, now_ms) {
                    return None;
                }
                Some(va)
            })
            .collect();
        let count = stale.len();
        for va in stale {
            if let Some(entry) = self.blas_by_guest.remove(&va) {
                self.remove_hash(va);
                self.retire_slice(entry.slice, current_epoch);
            }
        }
        self.stats.blas_count = self.blas_by_guest.len();
        count
    }

    /// Retargets a copied BVH build recipe's destination to `dst_guest_va` and
    /// publishes the updated mapping into the VA hash table + `dirty_buckets`.
    pub fn retarget_copied_recipe(
        &mut self,
        src_guest_va: u64,
        dst_guest_va: u64,
        frame: u64,
    ) -> Option<BlasEntry> {
        let mut entry = self.blas_by_guest.get(&src_guest_va).copied()?;
        entry.guest_va = dst_guest_va;
        entry.last_used_frame = frame;
        if self.blas_by_guest.insert(dst_guest_va, entry).is_none() {
            self.atomic_va_buckets.inc_va(dst_guest_va);
        }
        self.insert_hash(dst_guest_va, entry.slice.device_address);
        Some(entry)
    }

    /// Clones a DXR build recipe with `build_dest` retargeted to `new_dest` and
    /// registers the destination BLAS without mutating the source entry (`R3`).
    pub fn clone_recipe_to_dest(
        &mut self,
        recipe: &DxrBuildRecipe,
        new_dest: u64,
        required_bytes: u64,
        frame: u64,
    ) -> Option<(DxrBuildRecipe, BlasEntry)> {
        let retargeted = recipe.clone_retargeted(new_dest);
        let (entry, _) = self.register_blas(
            retargeted.build_dest,
            required_bytes,
            retargeted.primitive_count,
            retargeted.allow_update,
            frame,
        )?;
        Some((retargeted, entry))
    }

    /// Reclaims completely empty AS slabs (no live BLASes and no quarantined slices
    /// referencing them), resetting their cursors and purging their reusable fragments (`R1`).
    pub fn reclaim_empty_slabs(&mut self) -> usize {
        let mut reclaimed = 0usize;
        for slab_idx in 0..self.slabs.len() {
            let idx = slab_idx as u32;
            if self.slabs[slab_idx].cursor == 0 {
                continue;
            }
            let has_live = self
                .blas_by_guest
                .values()
                .any(|e| e.slice.slab_index == idx);
            let has_retired = self
                .retired_slices
                .iter()
                .any(|r| r.slice.slab_index == idx);
            if !has_live && !has_retired {
                let freed = self.slabs[slab_idx].cursor;
                self.slabs[slab_idx].cursor = 0;
                self.reusable_slices.retain(|s| s.slab_index != idx);
                self.stats.total_allocated_bytes =
                    self.stats.total_allocated_bytes.saturating_sub(freed);
                reclaimed += 1;
            }
        }
        reclaimed
    }

    /// Answers a BVH compacted-size query synchronously using the registered
    /// slice size so late GPU writebacks cannot corrupt neighbor memory.
    pub fn sync_compacted_size(&self, guest_va: u64) -> Option<u64> {
        self.blas_by_guest.get(&guest_va).map(|e| e.slice.size)
    }

    fn insert_hash(&mut self, guest_va: u64, host_as_bda: u64) {
        let mask = BLAS_HASH_BUCKETS - 1;
        let mut idx = hash_va(guest_va) & mask;
        for _ in 0..64 {
            let b = &mut self.hash_table[idx];
            if b.guest_va == 0 || b.guest_va == guest_va {
                b.guest_va = guest_va;
                b.host_as_bda = host_as_bda;
                self.dirty_buckets.push(idx);
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Removes `guest_va` from the open-addressed GPU hash table using
    /// backward-shift deletion so linear-probe chains remain intact.
    fn remove_hash(&mut self, guest_va: u64) {
        let mask = BLAS_HASH_BUCKETS - 1;
        let mut idx = hash_va(guest_va) & mask;
        let mut found = None;
        for _ in 0..64 {
            let b = self.hash_table[idx];
            if b.guest_va == guest_va {
                found = Some(idx);
                break;
            }
            if b.guest_va == 0 {
                return;
            }
            idx = (idx + 1) & mask;
        }
        let Some(mut hole) = found else {
            return;
        };
        let mut cur = (hole + 1) & mask;
        for _ in 0..64 {
            let entry = self.hash_table[cur];
            if entry.guest_va == 0 {
                break;
            }
            let home = hash_va(entry.guest_va) & mask;
            // Shift `entry` back into `hole` if `hole` lies cyclically in `[home, cur)`.
            let dist_to_cur = cur.wrapping_sub(home) & mask;
            let dist_to_hole = hole.wrapping_sub(home) & mask;
            if dist_to_hole < dist_to_cur {
                self.hash_table[hole] = entry;
                self.dirty_buckets.push(hole);
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        self.hash_table[hole] = BlasHashBucket::default();
        self.dirty_buckets.push(hole);
    }
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn hash_va(va: u64) -> usize {
    let mut x = va ^ (va >> 33);
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x as usize
}

/// SW-BVH residency guard (Item 44): checks that the page-directory copy number is
/// non-zero (`copy != 0`) for both the BVH box head (`0..64`) and tail (`64..128`)
/// before accepting hits, preventing false origin intersections on unmapped zero pages.
#[inline]
pub fn bvh_box_is_resident(head_page_copy: u32, tail_page_copy: u32) -> bool {
    head_page_copy != 0 && tail_page_copy != 0
}

/// Checks residency of a 128-byte BVH box node spanning `[node_va, node_va + 128)`
/// against a 64 KiB page-directory lookup function returning the page copy number.
#[inline]
pub fn bvh_node_span_is_resident<F>(node_va: u64, page_copy_of: F) -> bool
where
    F: Fn(u64) -> u32,
{
    let head_page = node_va >> 16;
    let tail_page = (node_va.saturating_add(127)) >> 16;
    let head_copy = page_copy_of(head_page);
    let tail_copy = if tail_page == head_page {
        head_copy
    } else {
        page_copy_of(tail_page)
    };
    bvh_box_is_resident(head_copy, tail_copy)
}

/// Configuration for the in-frame dual-dispatch `rt_diff` validator comparing
/// SW-BVH traversal outputs against Hardware RayQuery outputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtDiffConfig {
    /// Maximum allowed absolute difference in hit distance `t`.
    pub t_tolerance: f32,
    /// Maximum allowed absolute difference in barycentric coordinates `(u, v)`.
    pub bary_tolerance: f32,
    /// Maximum fraction of mismatched rays (`0.0..=1.0`) before the frame fails validation.
    pub max_mismatch_ratio: f32,
    /// Whether dual-dispatch validation is enabled.
    pub enabled: bool,
}

impl Default for RtDiffConfig {
    fn default() -> Self {
        Self {
            t_tolerance: 1e-3,
            bary_tolerance: 1e-3,
            max_mismatch_ratio: 0.01,
            enabled: false,
        }
    }
}

impl RtDiffConfig {
    /// Reads `STRATA_RT_DIFF=1` from the environment to enable in-frame dual-dispatch validation.
    pub fn from_env() -> Self {
        let enabled = crate::envx::var("STRATA_RT_DIFF")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self {
            enabled,
            ..Self::default()
        }
    }
}

/// Normalized ray-query hit record produced by either the SW-BVH or HW RayQuery dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtSampleHit {
    pub hit: bool,
    pub primitive: u32,
    pub t: f32,
    pub barycentrics: [f32; 2],
}

impl RtSampleHit {
    pub const fn miss(t_max: f32) -> Self {
        Self {
            hit: false,
            primitive: u32::MAX,
            t: t_max,
            barycentrics: [0.0, 0.0],
        }
    }

    pub const fn hit(primitive: u32, t: f32, barycentrics: [f32; 2]) -> Self {
        Self {
            hit: true,
            primitive,
            t,
            barycentrics,
        }
    }
}

impl From<Option<crate::ray_probe::TriangleHit>> for RtSampleHit {
    fn from(value: Option<crate::ray_probe::TriangleHit>) -> Self {
        match value {
            Some(h) => Self::hit(h.primitive, h.t, h.barycentrics),
            None => Self::miss(f32::INFINITY),
        }
    }
}

/// A single ray divergence between SW-BVH and HW RayQuery outputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtDiffMismatch {
    pub ray_index: usize,
    pub sw: RtSampleHit,
    pub hw: RtSampleHit,
    pub t_delta: f32,
}

/// Summary of an in-frame dual-dispatch `rt_diff` comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct RtDiffReport {
    pub frame_index: u64,
    pub total_rays: usize,
    pub matched_rays: usize,
    pub mismatches: Vec<RtDiffMismatch>,
    pub max_t_delta: f32,
    pub passed: bool,
}

/// In-frame dual-dispatch `rt_diff` validator comparing SW-BVH vs Hardware RayQuery outputs.
#[derive(Debug, Clone, Copy)]
pub struct RtDiffValidator {
    pub config: RtDiffConfig,
}

impl RtDiffValidator {
    pub const fn new(config: RtDiffConfig) -> Self {
        Self { config }
    }

    /// Compares `sw_outputs` against `hw_outputs` for `frame_index`.
    pub fn validate_frame(
        &self,
        frame_index: u64,
        sw_outputs: &[RtSampleHit],
        hw_outputs: &[RtSampleHit],
    ) -> RtDiffReport {
        let total_rays = sw_outputs.len().max(hw_outputs.len());
        let paired = sw_outputs.len().min(hw_outputs.len());
        let mut mismatches = Vec::new();
        let mut matched_rays = 0usize;
        let mut max_t_delta = 0.0f32;

        for i in 0..paired {
            let sw = sw_outputs[i];
            let hw = hw_outputs[i];
            let t_delta = if sw.hit && hw.hit {
                (sw.t - hw.t).abs()
            } else if sw.hit != hw.hit {
                f32::INFINITY
            } else {
                0.0
            };
            if t_delta.is_finite() {
                max_t_delta = max_t_delta.max(t_delta);
            }
            let bary_ok = !sw.hit
                || ((sw.barycentrics[0] - hw.barycentrics[0]).abs() <= self.config.bary_tolerance
                    && (sw.barycentrics[1] - hw.barycentrics[1]).abs()
                        <= self.config.bary_tolerance);
            let same_hit = sw.hit == hw.hit
                && (!sw.hit
                    || (sw.primitive == hw.primitive
                        && t_delta <= self.config.t_tolerance
                        && bary_ok));
            if same_hit {
                matched_rays += 1;
            } else {
                mismatches.push(RtDiffMismatch {
                    ray_index: i,
                    sw,
                    hw,
                    t_delta,
                });
            }
        }

        // Any length discrepancy counts as mismatches.
        for i in paired..total_rays {
            let sw = sw_outputs.get(i).copied().unwrap_or(RtSampleHit::miss(0.0));
            let hw = hw_outputs.get(i).copied().unwrap_or(RtSampleHit::miss(0.0));
            mismatches.push(RtDiffMismatch {
                ray_index: i,
                sw,
                hw,
                t_delta: f32::INFINITY,
            });
        }

        let mismatch_ratio = if total_rays == 0 {
            0.0
        } else {
            mismatches.len() as f32 / total_rays as f32
        };
        let passed = mismatch_ratio <= self.config.max_mismatch_ratio;

        RtDiffReport {
            frame_index,
            total_rays,
            matched_rays,
            mismatches,
            max_t_delta,
            passed,
        }
    }

    /// Executes both the SW-BVH and HW RayQuery dispatches in-frame and validates their outputs.
    pub fn dual_dispatch_validate<FSw, FHw>(
        &self,
        frame_index: u64,
        dispatch_sw: FSw,
        dispatch_hw: FHw,
    ) -> RtDiffReport
    where
        FSw: FnOnce() -> Vec<RtSampleHit>,
        FHw: FnOnce() -> Vec<RtSampleHit>,
    {
        let sw_outputs = dispatch_sw();
        let hw_outputs = dispatch_hw();
        self.validate_frame(frame_index, &sw_outputs, &hw_outputs)
    }
}

// ============================================================================
// GPU-Side BVH4 `tri1` & 64-Matrix OBB Decompression Pass
// ============================================================================

/// Number of precomputed orthonormal 3x3 rotation matrices in the BVH4 OBB table.
pub const OBB_MATRIX_COUNT: usize = 64;
/// Default compute workgroup size for GPU-side BVH4 decompression dispatches.
pub const BVH4_DECOMPRESS_WORKGROUP_SIZE: u32 = 64;

/// Row-major 3x3 orthonormal rotation matrix used by BVH4 quantized OBB nodes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObbMatrix3x3 {
    pub rows: [[f32; 3]; 3],
}

/// Maximum finite magnitude accepted for guest 3x4 / 3x3 BVH instance transforms.
pub const MAX_GUEST_TRANSFORM_ABS: f32 = 1.0e10;

/// Returns `true` when every element of a guest 3x4 instance transform matrix is
/// finite and within `[-1e10, 1e10]`, preventing degenerate TLAS AABBs / TDRs.
pub fn is_valid_guest_transform_3x4(m: &[[f32; 4]; 3]) -> bool {
    m.iter()
        .flatten()
        .all(|v| v.is_finite() && v.abs() <= MAX_GUEST_TRANSFORM_ABS)
}

impl ObbMatrix3x3 {
    pub const IDENTITY: Self = Self {
        rows: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    /// Returns `true` when all 9 matrix elements are finite and within `[-1e10, 1e10]`.
    pub fn is_valid(&self) -> bool {
        self.rows
            .iter()
            .flatten()
            .all(|v| v.is_finite() && v.abs() <= MAX_GUEST_TRANSFORM_ABS)
    }

    /// Transforms an OBB-local AABB `(min, max)` into a conservative world-space AABB,
    /// returning `None` if the matrix or input bounds contain NaN/Inf/extreme values.
    pub fn try_transform_aabb(&self, min: [f32; 3], max: [f32; 3]) -> Option<([f32; 3], [f32; 3])> {
        if !self.is_valid()
            || !min
                .iter()
                .chain(max.iter())
                .all(|v| v.is_finite() && v.abs() <= MAX_GUEST_TRANSFORM_ABS)
        {
            return None;
        }
        Some(self.transform_aabb(min, max))
    }

    /// Transforms a 3D point by `self` (row-vector * matrix or matrix * column-vector).
    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        [
            self.rows[0][0] * p[0] + self.rows[0][1] * p[1] + self.rows[0][2] * p[2],
            self.rows[1][0] * p[0] + self.rows[1][1] * p[1] + self.rows[1][2] * p[2],
            self.rows[2][0] * p[0] + self.rows[2][1] * p[1] + self.rows[2][2] * p[2],
        ]
    }

    /// Transforms an OBB-local AABB `(min, max)` into a conservative world-space AABB.
    pub fn transform_aabb(&self, min: [f32; 3], max: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        let mut out_min = [0.0f32; 3];
        let mut out_max = [0.0f32; 3];
        for r in 0..3 {
            let mut mn = 0.0f32;
            let mut mx = 0.0f32;
            for c in 0..3 {
                let m = self.rows[r][c];
                let a = m * min[c];
                let b = m * max[c];
                mn += a.min(b);
                mx += a.max(b);
            }
            out_min[r] = mn;
            out_max[r] = mx;
        }
        (out_min, out_max)
    }
}

/// Builds the 64-entry orthonormal OBB rotation matrix table used by GPU-side
/// BVH4 OBB decompression. Entry 0 is always identity; entries 1..64 cover
/// discrete yaw/pitch orientations around the unit sphere.
pub fn obb_rotation_table() -> [ObbMatrix3x3; OBB_MATRIX_COUNT] {
    let mut table = [ObbMatrix3x3::IDENTITY; OBB_MATRIX_COUNT];
    for idx in 1..OBB_MATRIX_COUNT {
        let yaw = ((idx & 7) as f32) * (std::f32::consts::FRAC_PI_4 * 0.5);
        let pitch = (((idx >> 3) & 7) as f32) * (std::f32::consts::FRAC_PI_4 * 0.5);
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        // R = Ry(yaw) * Rx(pitch), guaranteed orthonormal.
        table[idx] = ObbMatrix3x3 {
            rows: [
                [cy, sy * sp, sy * cp],
                [0.0, cp, -sp],
                [-sy, cy * sp, cy * cp],
            ],
        };
    }
    table
}

/// Compressed BVH4 `tri1` leaf encoding (base vertex + quantized edge deltas).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompressedBvh4Tri1 {
    pub base_vertex: [f32; 3],
    pub scale: f32,
    pub edge1_q: [i16; 3],
    pub edge2_q: [i16; 3],
    pub geometry_index: u32,
    pub primitive_index: u32,
    pub flags: u32,
}

/// Decompressed triangle output produced by the BVH4 `tri1` decompression pass.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecompressedTriangle {
    pub v0: [f32; 3],
    pub v1: [f32; 3],
    pub v2: [f32; 3],
    pub geometry_index: u32,
    pub primitive_index: u32,
    pub flags: u32,
}

/// Compressed BVH4 4-wide OBB box node referencing one of the 64 OBB matrices.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompressedBvh4ObbBox {
    pub child_ptrs: [u32; 4],
    pub obb_matrix_idx: u8,
    pub origin: [f32; 3],
    pub scale: [f32; 3],
    pub child_min_q: [[i16; 3]; 4],
    pub child_max_q: [[i16; 3]; 4],
}

/// Decompressed 4-wide world-space AABB box node.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecompressedBvh4Box {
    pub child_ptrs: [u32; 4],
    pub child_min: [[f32; 3]; 4],
    pub child_max: [[f32; 3]; 4],
}

/// GPU-side BVH4 `tri1` & 64-matrix OBB decompression pass coordinator.
#[derive(Debug, Clone)]
pub struct Bvh4GpuDecompressPass {
    obb_table: [ObbMatrix3x3; OBB_MATRIX_COUNT],
    pub tri1_decompressed: u64,
    pub obb_boxes_decompressed: u64,
    pub dispatches: u64,
}

impl Default for Bvh4GpuDecompressPass {
    fn default() -> Self {
        Self::new()
    }
}

impl Bvh4GpuDecompressPass {
    pub fn new() -> Self {
        Self {
            obb_table: obb_rotation_table(),
            tri1_decompressed: 0,
            obb_boxes_decompressed: 0,
            dispatches: 0,
        }
    }

    /// Returns the 64-entry OBB rotation matrix table for GPU SSBO/UBO upload.
    pub fn obb_table(&self) -> &[ObbMatrix3x3; OBB_MATRIX_COUNT] {
        &self.obb_table
    }

    /// Computes the number of compute workgroups needed for `node_count` nodes.
    pub fn dispatch_groups(node_count: u32) -> u32 {
        node_count.div_ceil(BVH4_DECOMPRESS_WORKGROUP_SIZE)
    }

    /// Decompresses a batch of `tri1` nodes (GPU compute shader reference / fallback).
    pub fn decompress_tri1_batch(
        &mut self,
        nodes: &[CompressedBvh4Tri1],
    ) -> Vec<DecompressedTriangle> {
        const INV_Q15: f32 = 1.0 / 32767.0;
        let mut out = Vec::with_capacity(nodes.len());
        for n in nodes {
            let v0 = n.base_vertex;
            let s = n.scale * INV_Q15;
            let v1 = [
                v0[0] + f32::from(n.edge1_q[0]) * s,
                v0[1] + f32::from(n.edge1_q[1]) * s,
                v0[2] + f32::from(n.edge1_q[2]) * s,
            ];
            let v2 = [
                v0[0] + f32::from(n.edge2_q[0]) * s,
                v0[1] + f32::from(n.edge2_q[1]) * s,
                v0[2] + f32::from(n.edge2_q[2]) * s,
            ];
            out.push(DecompressedTriangle {
                v0,
                v1,
                v2,
                geometry_index: n.geometry_index,
                primitive_index: n.primitive_index,
                flags: n.flags,
            });
        }
        if !nodes.is_empty() {
            self.tri1_decompressed += nodes.len() as u64;
            self.dispatches += 1;
        }
        out
    }

    /// Decompresses a batch of 64-matrix OBB box nodes into world-space AABBs.
    pub fn decompress_obb_box_batch(
        &mut self,
        boxes: &[CompressedBvh4ObbBox],
    ) -> Vec<DecompressedBvh4Box> {
        const INV_Q15: f32 = 1.0 / 32767.0;
        let mut out = Vec::with_capacity(boxes.len());
        for b in boxes {
            let mat = &self.obb_table[(b.obb_matrix_idx as usize) % OBB_MATRIX_COUNT];
            let mut child_min = [[0.0f32; 3]; 4];
            let mut child_max = [[0.0f32; 3]; 4];
            for slot in 0..4 {
                if b.child_ptrs[slot] == u32::MAX {
                    continue;
                }
                let local_min = [
                    f32::from(b.child_min_q[slot][0]) * INV_Q15 * b.scale[0],
                    f32::from(b.child_min_q[slot][1]) * INV_Q15 * b.scale[1],
                    f32::from(b.child_min_q[slot][2]) * INV_Q15 * b.scale[2],
                ];
                let local_max = [
                    f32::from(b.child_max_q[slot][0]) * INV_Q15 * b.scale[0],
                    f32::from(b.child_max_q[slot][1]) * INV_Q15 * b.scale[1],
                    f32::from(b.child_max_q[slot][2]) * INV_Q15 * b.scale[2],
                ];
                let (rot_min, rot_max) = mat.transform_aabb(local_min, local_max);
                for a in 0..3 {
                    child_min[slot][a] = b.origin[a] + rot_min[a];
                    child_max[slot][a] = b.origin[a] + rot_max[a];
                }
            }
            out.push(DecompressedBvh4Box {
                child_ptrs: b.child_ptrs,
                child_min,
                child_max,
            });
        }
        if !boxes.is_empty() {
            self.obb_boxes_decompressed += boxes.len() as u64;
            self.dispatches += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_refits_compacts_and_hashes_blas() {
        let mut mgr = AccelStructManager::new();
        mgr.add_slab(0x1000_0000, AS_SLAB_BYTES);

        // Dynamic BLAS: build then refit in-place
        let (b1, refit1) = mgr.register_blas(0xDEAD_0000, 4096, 128, true, 1).unwrap();
        assert!(!refit1);
        assert_eq!(
            mgr.lookup_host_bda(0xDEAD_0000),
            Some(b1.slice.device_address)
        );

        let (b2, refit2) = mgr.register_blas(0xDEAD_0000, 4096, 128, true, 2).unwrap();
        assert!(refit2);
        assert_eq!(b1.slice.device_address, b2.slice.device_address);

        // Static BLAS: build then compact
        let (s1, _) = mgr.register_blas(0xBEEF_0000, 8192, 512, false, 1).unwrap();
        mgr.enqueue_compaction(0xBEEF_0000, 2048);
        assert_eq!(mgr.process_compactions(4), 1);
        let compacted_bda = mgr.lookup_host_bda(0xBEEF_0000).unwrap();
        assert_ne!(compacted_bda, s1.slice.device_address);
        assert_eq!(mgr.stats().refits, 1);
        assert_eq!(mgr.stats().compactions, 1);
    }

    #[test]
    fn compacted_size_copy_deferral_rehydrate_and_reclaim_backoff() {
        let mut mgr = AccelStructManager::new();
        mgr.add_slab(0x2000_0000, AS_SLAB_BYTES);

        // Size-page tracking & deferral
        mgr.record_size_pages(0x4000_1000, 16);
        assert!(mgr.should_defer_size_copy(false, 0x4000_1000, false, 8));
        assert!(!mgr.should_defer_size_copy(true, 0x4000_1000, false, 8));
        assert!(!mgr.should_defer_size_copy(false, 0x4000_1000, false, 128));
        mgr.defer_size_copy(0x5000_0000, 0x4000_1000, 8);
        assert_eq!(mgr.drain_deferred_size_copies().len(), 1);

        // Cold reclaim + quarantine + rehydrate + backoff
        let (cold, _) = mgr.register_blas(0x1111_0000, 4096, 64, false, 10).unwrap();
        let _hot = mgr
            .register_blas(0x2222_0000, 4096, 64, false, 700)
            .unwrap();

        // Cap = 1: reclaims `cold` (last_used 10 < 700 - 600), leaves `hot`, still at cap -> sets backoff
        assert_eq!(mgr.reclaim_cold_for_room(700, 1), 1);
        // Backoff prevents immediate thrash on frame 701 even if another cold entry exists
        assert_eq!(mgr.reclaim_cold_for_room(701, 1), 0);

        // Rehydrate recipe preserved
        let recipe = mgr
            .prepare_rehydrate(0x1111_0000)
            .expect("rehydrate recipe");
        assert_eq!(recipe.primitive_count, 64);
        assert_eq!(recipe.last_size, cold.slice.size);

        // Quarantined slice not reusable until BVH_RETIRE_FRAMES have elapsed
        assert_eq!(mgr.pump_retired_slices(700 + BVH_RETIRE_FRAMES - 1), 0);
        assert_eq!(mgr.pump_retired_slices(700 + BVH_RETIRE_FRAMES), 1);
        let reused = mgr.alloc_slice(4096).unwrap();
        assert_eq!(reused.device_address, cold.slice.device_address);
    }

    #[test]
    fn sw_bvh_residency_guard_rejects_unmapped_head_or_tail() {
        assert!(bvh_box_is_resident(1, 1));
        assert!(!bvh_box_is_resident(0, 1));
        assert!(!bvh_box_is_resident(1, 0));

        // Node straddling a 64 KiB page boundary: head on page 1 (resident), tail on page 2 (unmapped).
        let straddle_va = (1u64 << 16) + 65_500;
        let lookup = |page: u64| if page == 1 { 3 } else { 0 };
        assert!(!bvh_node_span_is_resident(straddle_va, lookup));
        // Node wholly inside page 1 is resident.
        assert!(bvh_node_span_is_resident(1u64 << 16, lookup));
    }

    #[test]
    fn rt_diff_dual_dispatch_validator_detects_mismatches_and_passes_within_tolerance() {
        let validator = RtDiffValidator::new(RtDiffConfig {
            t_tolerance: 1e-3,
            bary_tolerance: 1e-3,
            max_mismatch_ratio: 0.0,
            enabled: true,
        });
        let report = validator.dual_dispatch_validate(
            42,
            || {
                vec![
                    RtSampleHit::hit(0, 2.0, [0.25, 0.25]),
                    RtSampleHit::miss(10.0),
                ]
            },
            || {
                vec![
                    RtSampleHit::hit(0, 2.0005, [0.2504, 0.2497]),
                    RtSampleHit::miss(10.0),
                ]
            },
        );
        assert!(report.passed);
        assert_eq!(report.frame_index, 42);
        assert_eq!(report.matched_rays, 2);
        assert!(report.mismatches.is_empty());

        let bad = validator.validate_frame(
            43,
            &[RtSampleHit::hit(0, 2.0, [0.25, 0.25])],
            &[RtSampleHit::hit(1, 2.5, [0.25, 0.25])],
        );
        assert!(!bad.passed);
        assert_eq!(bad.mismatches.len(), 1);
        assert_eq!(bad.mismatches[0].ray_index, 0);
    }

    #[test]
    fn bvh4_gpu_decompress_tri1_and_64_matrix_obb() {
        let mut pass = Bvh4GpuDecompressPass::new();
        assert_eq!(pass.obb_table().len(), OBB_MATRIX_COUNT);
        assert_eq!(Bvh4GpuDecompressPass::dispatch_groups(0), 0);
        assert_eq!(Bvh4GpuDecompressPass::dispatch_groups(65), 2);

        // Verify all 64 OBB matrices are orthonormal (rows unit length & mutually orthogonal).
        for mat in pass.obb_table() {
            for r in 0..3 {
                let len_sq: f32 = mat.rows[r].iter().map(|v| v * v).sum();
                assert!((len_sq - 1.0).abs() < 1e-5);
            }
            let dot01 = mat.rows[0][0] * mat.rows[1][0]
                + mat.rows[0][1] * mat.rows[1][1]
                + mat.rows[0][2] * mat.rows[1][2];
            assert!(dot01.abs() < 1e-5);
        }

        // Decompress a tri1 leaf
        let tris = pass.decompress_tri1_batch(&[CompressedBvh4Tri1 {
            base_vertex: [1.0, 2.0, 3.0],
            scale: 4.0,
            edge1_q: [32767, 0, 0],
            edge2_q: [0, 32767, 0],
            geometry_index: 2,
            primitive_index: 7,
            flags: 1,
        }]);
        assert_eq!(tris.len(), 1);
        assert!((tris[0].v1[0] - 5.0).abs() < 1e-4);
        assert!((tris[0].v2[1] - 6.0).abs() < 1e-4);
        assert_eq!(tris[0].geometry_index, 2);
        assert_eq!(tris[0].primitive_index, 7);

        // Decompress a rotated OBB box node
        let boxes = pass.decompress_obb_box_batch(&[CompressedBvh4ObbBox {
            child_ptrs: [0, u32::MAX, u32::MAX, u32::MAX],
            obb_matrix_idx: 9,
            origin: [10.0, 0.0, 0.0],
            scale: [2.0, 2.0, 2.0],
            child_min_q: [[-16384, -16384, -16384], [0; 3], [0; 3], [0; 3]],
            child_max_q: [[16384, 16384, 16384], [0; 3], [0; 3], [0; 3]],
        }]);
        assert_eq!(boxes.len(), 1);
        for a in 0..3 {
            assert!(boxes[0].child_min[0][a] < boxes[0].child_max[0][a]);
        }
        assert_eq!(pass.tri1_decompressed, 1);
        assert_eq!(pass.obb_boxes_decompressed, 1);
        assert_eq!(pass.dispatches, 2);
    }

    #[test]
    fn best_fit_splitting_and_coalescing_prevent_slab_fragmentation() {
        let mut mgr = AccelStructManager::new();
        mgr.add_slab(0x1000_0000, 16 * 1024);

        let a = mgr.alloc_slice(4096).unwrap();
        let b = mgr.alloc_slice(4096).unwrap();
        assert_eq!(b.offset, a.offset + 4096);

        // Retire both adjacent slices; once quarantined frames elapse they coalesce into 8 KiB.
        mgr.retire_slice(a, 1);
        mgr.retire_slice(b, 1);
        assert_eq!(mgr.retired_count(), 2);
        assert_eq!(mgr.pump_retired_slices(1 + BVH_RETIRE_FRAMES), 2);
        assert_eq!(mgr.reusable_bytes(), 8192);

        // Allocating 2 KiB splits the 8 KiB coalesced block into 2 KiB + 6 KiB remainder.
        let c = mgr.alloc_slice(2048).unwrap();
        assert_eq!(c.offset, a.offset);
        assert_eq!(c.size, 2048);
        assert_eq!(mgr.reusable_bytes(), 6144);

        // A 6 KiB allocation fits exactly into the split remainder without bumping the slab cursor.
        let d = mgr.alloc_slice(6144).unwrap();
        assert_eq!(d.offset, a.offset + 2048);
        assert_eq!(d.size, 6144);
        assert_eq!(mgr.reusable_bytes(), 0);
        assert_eq!(mgr.stats().total_allocated_bytes, 8192);
    }

    #[test]
    fn scratch_allocator_enforces_alignment_and_resets() {
        let mut mgr = AccelStructManager::new();
        mgr.add_scratch_slab(0x8000_0000, 16 * 1024);

        let s1 = mgr.alloc_scratch(100, 64).unwrap();
        assert_eq!(s1.offset, 0);
        assert_eq!(s1.size, AS_SCRATCH_ALIGN_BYTES);
        assert_eq!(s1.device_address % AS_SCRATCH_ALIGN_BYTES, 0);

        let s2 = mgr.alloc_scratch(512, 1024).unwrap();
        assert_eq!(s2.offset, 1024);
        assert_eq!(s2.size, 1024);
        assert_eq!(s2.device_address % 1024, 0);
        assert_eq!(mgr.scratch_used_bytes(), 2048);

        mgr.reset_scratch();
        assert_eq!(mgr.scratch_used_bytes(), 0);
        let s3 = mgr.alloc_scratch(256, 256).unwrap();
        assert_eq!(s3.offset, 0);
    }

    #[test]
    fn eviction_rebuild_and_compaction_retire_slices_and_clear_hash_table() {
        let mut mgr = AccelStructManager::new();
        mgr.add_slab(0x3000_0000, AS_SLAB_BYTES);

        // Register, then rebuild with larger size -> old slice retired.
        let _ = mgr.register_blas(0xAAA0_0000, 4096, 64, true, 1).unwrap();
        assert_eq!(mgr.retired_count(), 0);
        let _ = mgr.register_blas(0xAAA0_0000, 8192, 128, true, 2).unwrap();
        assert_eq!(mgr.retired_count(), 1);

        // Static BLAS compaction retires old uncompacted slice.
        let _ = mgr.register_blas(0xBBB0_0000, 8192, 256, false, 2).unwrap();
        mgr.enqueue_compaction(0xBBB0_0000, 2048);
        assert_eq!(mgr.process_compactions(4), 1);
        assert_eq!(mgr.retired_count(), 2);

        // sweep_stale_blas clears hash table entry, updates blas_count, and retires slice.
        let evicted = mgr.sweep_stale_blas(100, 10, &HashMap::new());
        assert_eq!(evicted, 2);
        assert_eq!(mgr.stats().blas_count, 0);
        assert_eq!(mgr.lookup_host_bda(0xAAA0_0000), None);
        assert_eq!(mgr.lookup_host_bda(0xBBB0_0000), None);
        assert_eq!(mgr.retired_count(), 4);
        assert!(!mgr.take_dirty_buckets().is_empty());

        // retarget_copied_recipe_dest moves hash table entry from old_dest to new_dest.
        let (moved, _) = mgr
            .register_blas(0xCCC0_0000, 4096, 64, false, 101)
            .unwrap();
        assert!(mgr.retarget_copied_recipe_dest(0xCCC0_0000, 0xDDD0_0000));
        assert_eq!(mgr.lookup_host_bda(0xCCC0_0000), None);
        assert_eq!(
            mgr.lookup_host_bda(0xDDD0_0000),
            Some(moved.slice.device_address)
        );
    }

    #[test]
    fn r2_disables_unified_copy_back_under_active_hw_rt() {
        assert!(allow_unified_copy_back(false));
        assert!(!allow_unified_copy_back(true));
        set_hw_rt_active(true);
        assert!(is_hw_rt_active());
        assert!(!unified_copy_back_allowed());
        set_hw_rt_active(false);
        assert!(unified_copy_back_allowed());
    }

    #[test]
    fn r3_clone_recipe_retargets_build_dest_without_mutating_source() {
        let mut mgr = AccelStructManager::new();
        mgr.add_slab(0x4000_0000, AS_RECLAIMABLE_SLAB_BYTES);
        let src = DxrBuildRecipe {
            build_dest: 0x1000_0000,
            source_va: 0x0800_0000,
            scratch_va: 0x0900_0000,
            primitive_count: 128,
            allow_update: false,
            flags: 0x10,
        };
        let (src_entry, _) = mgr
            .register_blas(src.build_dest, 4096, src.primitive_count, false, 1)
            .unwrap();
        let (cloned, dst_entry) = mgr
            .clone_recipe_to_dest(&src, 0x2000_0000, 4096, 2)
            .unwrap();
        assert_eq!(src.build_dest, 0x1000_0000);
        assert_eq!(cloned.build_dest, 0x2000_0000);
        assert_eq!(dst_entry.guest_va, 0x2000_0000);
        assert_ne!(
            src_entry.slice.device_address,
            dst_entry.slice.device_address
        );
        assert_eq!(
            mgr.lookup_host_bda(0x1000_0000),
            Some(src_entry.slice.device_address)
        );
        assert_eq!(
            mgr.lookup_host_bda(0x2000_0000),
            Some(dst_entry.slice.device_address)
        );
    }

    #[test]
    fn r1_and_r4_reclaim_empty_slabs_and_unified_bvh_arena_pool() {
        // R1: empty slab reclamation after quarantine expires.
        let mut mgr = AccelStructManager::new();
        mgr.add_slab(0x5000_0000, AS_RECLAIMABLE_SLAB_BYTES);
        let _ = mgr.register_blas(0x7000_0000, 4096, 32, false, 1).unwrap();
        assert_eq!(mgr.reclaim_empty_slabs(), 0);
        assert_eq!(mgr.sweep_stale_blas(100, 10, &HashMap::new()), 1);
        assert_eq!(mgr.reclaim_empty_slabs(), 0); // still quarantined
        assert_eq!(mgr.pump_retired_slices(100 + BVH_RETIRE_FRAMES), 1);
        assert_eq!(mgr.reclaim_empty_slabs(), 1);
        assert_eq!(mgr.stats().total_allocated_bytes, 0);

        // R4: unified BVH arena pool, cold-arena write-watch skip, and reclaim backoff.
        let mut pool = UnifiedBvhArenaPool::new(0x6000_0000, 16 * 1024);
        let a0 = pool.alloc_arena(1, 8192, true, 10).unwrap();
        assert_eq!(a0.device_address, 0x6000_0000);
        assert!(!pool.should_skip_write_watch(1, 10 + BVH_COLD_ARENA_FRAMES - 1));
        assert!(pool.should_skip_write_watch(1, 10 + BVH_COLD_ARENA_FRAMES));

        // Writing to the arena re-enables write-watch until cleared and cold again.
        pool.mark_arena_written(1, 200);
        assert!(!pool.should_skip_write_watch(1, 400));
        pool.clear_arena_dirty(1);
        assert!(pool.should_skip_write_watch(1, 200 + BVH_COLD_ARENA_FRAMES));

        // Reclaim backoff prevents thrashing when capacity remains below target.
        let _ = pool.alloc_arena(2, 8192, false, 300).unwrap();
        assert_eq!(pool.reclaim_cold_arenas(305, 16 * 1024), 0);
        assert_eq!(pool.reclaim_cold_arenas(306, 16 * 1024), 0);
        assert_eq!(pool.reclaim_thrash_skips(), 1);
        // Once cold, arena 1 is reclaimed cleanly.
        assert_eq!(pool.reclaim_cold_arenas(350, 8192), 1);
        assert_eq!(pool.free_bytes(), 8192);
    }

    #[test]
    fn bvh_sparse_tile_slot0_leaf_guards_30s_gc_and_native_rt_parity() {
        // 3.1: Sparse tile binding into unified raw-UAV descriptor slot 0.
        let mut pool = UnifiedBvhArenaPool::new(0x8000_0000, 2 * 1024 * 1024 * 1024);
        let rec = pool.alloc_arena(7, AS_SLAB_BYTES, true, 1).unwrap();
        let bind = pool.bind_sparse_tile_slot0(7, 0xCAFE_0000).unwrap();
        assert_eq!(bind.descriptor_slot, 0);
        assert_eq!(bind.resource_offset, rec.offset);
        assert_eq!(bind.tile_bytes, AS_SLAB_BYTES);
        assert_eq!(pool.descriptor_slot_0_bda(), 0x8000_0000);

        // 3.2: BVH4 leaf header & degenerate triangle guards + 30s compacted static BLAS GC grace.
        assert!(validate_bvh4_leaf_header(16, 4, 256));
        assert!(!validate_bvh4_leaf_header(0, 4, 256));
        assert!(!validate_bvh4_leaf_header(300, 4, 256));
        assert!(is_degenerate_triangle(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0]
        ));
        assert!(is_degenerate_triangle(
            [f32::NAN, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ));
        assert!(!is_degenerate_triangle(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ));

        let mut gc = StaticBlasGcGraceTracker::default();
        gc.mark_compacted_static(0x1000, 100);
        assert_eq!(gc.collect_expired(129), Vec::<u64>::new());
        assert_eq!(gc.collect_expired(130), vec![0x1000]);

        // 3.3: Native HW RT parity check.
        let report = NativeRtParityValidator::validate(0x1000_0100, 0, 1000, 1000);
        assert!(report.passed);
        let bad = NativeRtParityValidator::validate(0x1000_0004, 2, 1000, 900);
        assert!(!bad.passed);
    }
}

/// 30-second GC grace period for compacted static BLAS entries so `missing_blas`
/// stays 0 during camera cuts (`3.2`).
pub const STATIC_BLAS_GC_GRACE_SECS: u64 = 30;

/// Vulkan sparse tile binding record targeting unified raw-UAV descriptor slot 0 (`3.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhSparseTileBinding {
    pub descriptor_slot: u32,
    pub arena_id: u32,
    pub resource_offset: u64,
    pub tile_bytes: u64,
    pub memory_handle: u64,
}

impl UnifiedBvhArenaPool {
    /// Returns the base BDA bound to descriptor slot 0 (`ArenaPool 0`, `3.1`).
    #[inline]
    pub const fn descriptor_slot_0_bda(&self) -> u64 {
        self.base_bda
    }

    /// Produces a Vulkan sparse tile binding descriptor for `arena_id` into the
    /// unified 2 GiB raw-UAV pool at descriptor slot 0 (`3.1`).
    pub fn bind_sparse_tile_slot0(
        &self,
        arena_id: u32,
        memory_handle: u64,
    ) -> Option<BvhSparseTileBinding> {
        let rec = self.arenas.get(&arena_id)?;
        Some(BvhSparseTileBinding {
            descriptor_slot: 0,
            arena_id,
            resource_offset: rec.offset,
            tile_bytes: rec.size,
            memory_handle,
        })
    }
}

/// Validates a BVH4 leaf node header against corrupt or out-of-range offsets (`3.2`).
#[inline]
pub const fn validate_bvh4_leaf_header(
    node_offset: u64,
    prim_count: u32,
    arena_bytes: u64,
) -> bool {
    if node_offset == 0 || prim_count == 0 || prim_count > 64 {
        return false;
    }
    let prim_bytes = (prim_count as u64).saturating_mul(36);
    node_offset.saturating_add(prim_bytes) <= arena_bytes
}

/// Returns `true` if a triangle has non-finite vertices or zero/degenerate area (`3.2`).
#[inline]
pub fn is_degenerate_triangle(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> bool {
    for v in [v0, v1, v2] {
        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
            return true;
        }
    }
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let cx = e1[1] * e2[2] - e1[2] * e2[1];
    let cy = e1[2] * e2[0] - e1[0] * e2[2];
    let cz = e1[0] * e2[1] - e1[1] * e2[0];
    let area2 = cx * cx + cy * cy + cz * cz;
    !area2.is_finite() || area2 <= 1e-12
}

/// Tracks 30-second GC grace periods for compacted static BLAS entries (`3.2`).
#[derive(Debug, Default)]
pub struct StaticBlasGcGraceTracker {
    /// `guest_va -> last_seen_secs`
    last_seen_secs: HashMap<u64, u64>,
}

impl StaticBlasGcGraceTracker {
    pub fn mark_compacted_static(&mut self, guest_va: u64, now_secs: u64) {
        self.last_seen_secs.insert(guest_va, now_secs);
    }

    pub fn record_use(&mut self, guest_va: u64, now_ms: u64, compacted_static: bool) {
        if compacted_static {
            self.last_seen_secs.insert(guest_va, now_ms / 1000);
        }
    }

    /// Returns `true` if `guest_va` is either not tracked as a compacted static
    /// BLAS or has exceeded the 30-second grace window.
    pub fn can_collect(&self, guest_va: u64, now_ms: u64) -> bool {
        match self.last_seen_secs.get(&guest_va) {
            None => true,
            Some(&last_secs) => {
                (now_ms / 1000).saturating_sub(last_secs) >= STATIC_BLAS_GC_GRACE_SECS
            }
        }
    }

    /// Returns compacted static BLAS entries that have been unused for at least
    /// [`STATIC_BLAS_GC_GRACE_SECS`] (30 s) and removes them from tracking.
    pub fn collect_expired(&mut self, now_secs: u64) -> Vec<u64> {
        let mut expired = Vec::new();
        self.last_seen_secs.retain(|&va, &mut last| {
            if now_secs.saturating_sub(last) >= STATIC_BLAS_GC_GRACE_SECS {
                expired.push(va);
                false
            } else {
                true
            }
        });
        expired
    }
}

/// BVH traversal page residency sampler & shader-hash loop probe
/// (`STRATA_PAGE_SAMPLE` / `STRATA_LOOP_PROBE=<hash>`).
#[derive(Debug, Clone, Default)]
pub struct BvhLoopProbe {
    pub page_sample_enabled: bool,
    pub target_shader_hash: Option<u64>,
    pub sampled_pages: BTreeSet<u64>,
    pub probe_hits: u64,
}

impl BvhLoopProbe {
    pub fn from_env() -> Self {
        let page_sample_enabled = crate::envx::var("STRATA_PAGE_SAMPLE")
            .ok()
            .is_some_and(|v| v.trim() != "0" && !v.trim().is_empty());
        let target_shader_hash = crate::envx::var("STRATA_LOOP_PROBE").ok().and_then(|v| {
            let s = v.trim();
            let hex = s
                .strip_prefix("0x")
                .or_else(|| s.strip_prefix("0X"))
                .unwrap_or(s);
            u64::from_str_radix(hex, 16)
                .ok()
                .or_else(|| s.parse::<u64>().ok())
        });
        Self {
            page_sample_enabled,
            target_shader_hash,
            sampled_pages: BTreeSet::new(),
            probe_hits: 0,
        }
    }

    pub fn matches_shader(&self, shader_hash: u64) -> bool {
        self.target_shader_hash == Some(shader_hash)
    }

    pub fn record_bvh_page(&mut self, page_index: u64) {
        if self.page_sample_enabled || self.target_shader_hash.is_some() {
            self.sampled_pages.insert(page_index);
            self.probe_hits = self.probe_hits.saturating_add(1);
        }
    }
}

/// Summary of native hardware ray tracing parity validation (`3.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeRtParityReport {
    pub tlas_aligned: bool,
    pub missing_blas: u64,
    pub matched_rays: u64,
    pub total_rays: u64,
    pub passed: bool,
}

/// Validates title-level native hardware ray tracing parity (`3.3`).
pub struct NativeRtParityValidator;

impl NativeRtParityValidator {
    pub fn validate(
        tlas_bda: u64,
        missing_blas: u64,
        total_rays: u64,
        matched_rays: u64,
    ) -> NativeRtParityReport {
        let tlas_aligned = tlas_bda != 0 && (tlas_bda % AS_ALIGN_BYTES == 0);
        let passed = tlas_aligned && missing_blas == 0 && matched_rays == total_rays;
        NativeRtParityReport {
            tlas_aligned,
            missing_blas,
            matched_rays,
            total_rays,
            passed,
        }
    }
}

// ============================================================================
// Item 3.1: Dead RT Pass & Gather-Copy Pipeline Skipping
// (`STRATA_RT_SKIP_DEAD`, `STRATA_RT_SKIP_GATHER_COPY`)
// ============================================================================

/// Semantic skipping policy for dead RT passes and RT gather-copy dispatches when
/// ray tracing is disabled or bypassed (Item 3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtDeadPassSkipPolicy {
    pub skip_dead_rt: bool,
    pub skip_gather_copy: bool,
}

impl Default for RtDeadPassSkipPolicy {
    fn default() -> Self {
        Self::from_lookup(|k| crate::envx::var(k).ok())
    }
}

impl RtDeadPassSkipPolicy {
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let flag = |a: &str, b: &str, default: bool| -> bool {
            get(a).or_else(|| get(b)).map_or(default, |v| {
                let t = v.trim();
                t != "0" && !t.eq_ignore_ascii_case("false") && !t.eq_ignore_ascii_case("off")
            })
        };
        Self {
            skip_dead_rt: flag("STRATA_RT_SKIP_DEAD", "STRATA_RT_SKIP_DEAD", true),
            skip_gather_copy: flag(
                "STRATA_RT_SKIP_GATHER_COPY",
                "STRATA_RT_SKIP_GATHER_COPY",
                true,
            ),
        }
    }

    /// Returns `true` if a pass/dispatch named `pass_name` should be skipped when RT is off.
    pub fn should_skip_pass(&self, rt_enabled: bool, pass_name: &str) -> bool {
        if rt_enabled {
            return false;
        }
        let lower = pass_name.to_ascii_lowercase();
        if self.skip_gather_copy && (lower.contains("gather_copy") || lower.contains("gathercopy"))
        {
            return true;
        }
        if self.skip_dead_rt
            && (lower.contains("raytrace")
                || lower.contains("rt_pass")
                || lower.contains("bvh_build")
                || lower.contains("cs_ray"))
        {
            return true;
        }
        false
    }
}

// ============================================================================
// Item 3.3: Ensure memory_ready and UAV Barrier Before Hardware BVH64 Reads
// ============================================================================

/// Guards hardware BVH64 reads (`STRATA_RADV_BVH64`) by requiring an explicit
/// `memory_ready` residency check and a UAV barrier after any pending BVH write
/// before a ray-tracing / BVH64 read executes (Item 3.3).
#[derive(Debug, Default)]
pub struct Bvh64ReadBarrierGuard {
    resident_vas: BTreeSet<u64>,
    dirty_uav_vas: BTreeSet<u64>,
    pub barriers_emitted: u64,
    pub residency_promotions: u64,
}

impl Bvh64ReadBarrierGuard {
    /// Marks `bvh_va` as written by a BVH builder/compute shader (requires UAV barrier before read).
    pub fn mark_bvh_written(&mut self, bvh_va: u64) {
        self.dirty_uav_vas.insert(bvh_va);
    }

    /// Ensures `bvh_va` is memory-ready (resident) and returns `(promoted_residency, need_uav_barrier)`
    /// before issuing a hardware BVH64 read.
    pub fn ensure_memory_ready_for_bvh64_read(&mut self, bvh_va: u64) -> (bool, bool) {
        let promoted = self.resident_vas.insert(bvh_va);
        if promoted {
            self.residency_promotions += 1;
        }
        let need_barrier = self.dirty_uav_vas.remove(&bvh_va);
        if need_barrier {
            self.barriers_emitted += 1;
        }
        (promoted, need_barrier)
    }

    pub fn is_memory_ready(&self, bvh_va: u64) -> bool {
        self.resident_vas.contains(&bvh_va)
    }
}

// ============================================================================
// Item 3.6: Reflections: Run Transparent-Layer Miss Program, Skip Only Opaque Miss
// ============================================================================

/// Reflection pass layer classification for miss-program execution (Item 3.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReflectionMissLayer {
    Opaque,
    Transparent,
}

/// Returns `true` if the reflection miss program should execute for `layer`.
/// Transparent-layer reflections always run their miss program; only the opaque
/// miss program is skipped when `skip_opaque_miss` is enabled.
#[inline]
pub const fn should_run_reflection_miss_program(
    layer: ReflectionMissLayer,
    skip_opaque_miss: bool,
) -> bool {
    match layer {
        ReflectionMissLayer::Transparent => true,
        ReflectionMissLayer::Opaque => !skip_opaque_miss,
    }
}

// ============================================================================
// Item 3.7: Granular Ray-Tracing Shader Toggles
// ============================================================================

/// Granular RT shader toggles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtShaderToggles {
    pub rt_hair_vb: bool,
    pub rt_skin: bool,
    pub skip_rt_shadow: bool,
    pub rt_miss: bool,
    pub rt_resolve: bool,
    pub rt_trace: bool,
}

impl Default for RtShaderToggles {
    fn default() -> Self {
        Self::from_env()
    }
}

impl RtShaderToggles {
    pub fn from_env() -> Self {
        Self::from_lookup(|k| crate::envx::var(k).ok())
    }

    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let flag = |key: &str, default: bool| -> bool {
            match get(key) {
                Some(v) => !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no"
                ),
                None => default,
            }
        };
        Self {
            rt_hair_vb: flag("STRATA_RT_HAIR_VB", true),
            rt_skin: flag("STRATA_RT_SKIN", true),
            skip_rt_shadow: flag("STRATA_SKIP_RT_SHADOW", false),
            rt_miss: flag("STRATA_RT_MISS", true),
            rt_resolve: flag("STRATA_RT_RESOLVE", true),
            rt_trace: flag("STRATA_RT_TRACE", true),
        }
    }
}

// ============================================================================
// Item 3.8: BVH Quarantine & Ray Intersection Telemetry
// ============================================================================

/// Returns `true` when BVH quarantine is enabled (`STRATA_BVH_QUARANTINE`).
pub fn bvh_quarantine_enabled() -> bool {
    bvh_quarantine_enabled_from(|k| crate::envx::var(k).ok())
}

pub fn bvh_quarantine_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    match get("STRATA_BVH_QUARANTINE") {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => false,
    }
}

/// Returns `true` when ray intersection telemetry capture is enabled
/// (`STRATA_CAPTURE_RAY_INTERSECTIONS`).
pub fn capture_ray_intersections_enabled() -> bool {
    capture_ray_intersections_enabled_from(|k| crate::envx::var(k).ok())
}

pub fn capture_ray_intersections_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    match get("STRATA_CAPTURE_RAY_INTERSECTIONS") {
        Some(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        None => false,
    }
}

/// Quarantines malformed or hang-inducing BVH acceleration structure VAs so
/// ray-trace dispatches skip them instead of triggering GPU TDRs (Item 3.8).
#[derive(Debug, Default)]
pub struct BvhQuarantineTable {
    pub enabled: bool,
    quarantined: BTreeSet<u64>,
    pub skipped_dispatches: u64,
}

impl BvhQuarantineTable {
    pub fn from_env() -> Self {
        Self::new(bvh_quarantine_enabled())
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            quarantined: BTreeSet::new(),
            skipped_dispatches: 0,
        }
    }

    pub fn quarantine(&mut self, bvh_va: u64) {
        if self.enabled {
            self.quarantined.insert(bvh_va);
        }
    }

    pub fn is_quarantined(&mut self, bvh_va: u64) -> bool {
        if self.enabled && self.quarantined.contains(&bvh_va) {
            self.skipped_dispatches += 1;
            true
        } else {
            false
        }
    }
}

/// Captures per-dispatch ray intersection telemetry when
/// `STRATA_CAPTURE_RAY_INTERSECTIONS=1` (Item 3.8).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RayIntersectionSample {
    pub frame: u64,
    pub shader_hash: u64,
    pub rays_traced: u64,
    pub box_tests: u64,
    pub tri_tests: u64,
    pub hits: u64,
}

#[derive(Debug, Default)]
pub struct RayIntersectionTelemetry {
    pub enabled: bool,
    samples: Vec<RayIntersectionSample>,
}

impl RayIntersectionTelemetry {
    pub fn from_env() -> Self {
        Self::new(capture_ray_intersections_enabled())
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            samples: Vec::new(),
        }
    }

    pub fn record(&mut self, sample: RayIntersectionSample) {
        if self.enabled {
            self.samples.push(sample);
        }
    }

    pub fn samples(&self) -> &[RayIntersectionSample] {
        &self.samples
    }
}

#[cfg(test)]
mod rt_skip_and_bvh64_barrier_tests {
    use super::*;

    #[test]
    fn rt_dead_pass_skip_and_bvh64_memory_ready_barrier() {
        let pol = RtDeadPassSkipPolicy::from_lookup(|_| None);
        assert!(pol.should_skip_pass(false, "CS_RayTrace_Reflections"));
        assert!(pol.should_skip_pass(false, "CS_RT_GatherCopy"));
        assert!(!pol.should_skip_pass(true, "CS_RayTrace_Reflections"));
        assert!(!pol.should_skip_pass(false, "CS_ToneMap"));

        let mut guard = Bvh64ReadBarrierGuard::default();
        guard.mark_bvh_written(0x7000_0000);
        let (promoted, barrier) = guard.ensure_memory_ready_for_bvh64_read(0x7000_0000);
        assert!(promoted);
        assert!(barrier);
        assert!(guard.is_memory_ready(0x7000_0000));
        // Second read without intervening write needs neither residency promotion nor barrier.
        assert_eq!(
            guard.ensure_memory_ready_for_bvh64_read(0x7000_0000),
            (false, false)
        );
    }

    #[test]
    fn deferred_tlas_publication_and_transform_sanity_check() {
        let mut mgr = AccelStructManager::new();
        mgr.set_tlas_bda(0x1000);
        mgr.stage_tlas_bda(42, 0x2000);
        // Concurrent readers still see the previously published TLAS until submit.
        assert_eq!(mgr.shown_tlas_bda(), 0x1000);
        assert_eq!(mgr.publish_tlas_for_submit(42), Some(0x2000));
        assert_eq!(mgr.shown_tlas_bda(), 0x2000);
        assert_eq!(mgr.publish_tlas_for_submit(42), None);

        let good = [
            [1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, -5.0],
            [0.0, 0.0, 1.0, 2.5],
        ];
        assert!(is_valid_guest_transform_3x4(&good));
        let mut bad_nan = good;
        bad_nan[1][2] = f32::NAN;
        assert!(!is_valid_guest_transform_3x4(&bad_nan));
        let mut bad_huge = good;
        bad_huge[0][3] = 1.0e11;
        assert!(!is_valid_guest_transform_3x4(&bad_huge));

        assert!(
            ObbMatrix3x3::IDENTITY
                .try_transform_aabb([-1.0; 3], [1.0; 3])
                .is_some()
        );
        let bad_obb = ObbMatrix3x3 {
            rows: [[f32::INFINITY, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        };
        assert!(bad_obb.try_transform_aabb([-1.0; 3], [1.0; 3]).is_none());
    }

    #[test]
    fn as_build_pre_and_post_barriers_cover_war_waw_and_raw_hazards() {
        use ash::vk::{AccessFlags2, PipelineStageFlags2};

        let pre = as_build_pre_barrier();
        assert!(
            pre.src_stage_mask
                .contains(PipelineStageFlags2::COMPUTE_SHADER)
        );
        assert!(
            pre.src_stage_mask
                .contains(PipelineStageFlags2::ALL_GRAPHICS)
        );
        assert!(
            pre.src_stage_mask
                .contains(PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        );
        assert!(
            pre.src_access_mask
                .contains(AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)
        );
        assert!(
            pre.src_access_mask
                .contains(AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        );
        assert!(pre.src_access_mask.contains(AccessFlags2::SHADER_READ));
        assert!(pre.src_access_mask.contains(AccessFlags2::SHADER_WRITE));
        assert_eq!(
            pre.dst_stage_mask,
            PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
        );
        assert!(
            pre.dst_access_mask
                .contains(AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)
        );
        assert!(
            pre.dst_access_mask
                .contains(AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        );
        assert!(pre.dst_access_mask.contains(AccessFlags2::SHADER_READ));

        let post = as_build_post_barrier();
        assert_eq!(
            post.src_stage_mask,
            PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
        );
        assert!(
            post.src_access_mask
                .contains(AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        );
        assert!(post.src_access_mask.contains(AccessFlags2::SHADER_WRITE));
        assert!(
            post.dst_stage_mask
                .contains(PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR)
        );
        assert!(
            post.dst_stage_mask
                .contains(PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        );
        assert!(
            post.dst_stage_mask
                .contains(PipelineStageFlags2::COMPUTE_SHADER)
        );
        assert!(
            post.dst_stage_mask
                .contains(PipelineStageFlags2::ALL_GRAPHICS)
        );
        assert!(
            post.dst_access_mask
                .contains(AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)
        );
        assert!(
            post.dst_access_mask
                .contains(AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        );
    }

    #[test]
    fn atomic_va_buckets_and_amd_whole_rt_as_policy() {
        let buckets = AtomicVaBuckets::new();
        assert!(!buckets.may_overlap(0x1000_0000, 0x1010_0000));
        buckets.inc_range(0x1000_0000, 0x1020_0000);
        assert!(buckets.may_overlap(0x1000_0000, 0x1000_1000));
        assert!(buckets.may_overlap(0x1010_0000, 0x1010_1000));
        assert!(!buckets.may_overlap(0x1020_0000, 0x1030_0000));
        buckets.dec_range(0x1000_0000, 0x1020_0000);
        assert!(!buckets.may_overlap(0x1000_0000, 0x1020_0000));

        assert!(prefer_whole_rt_as_backing(AMD_VENDOR_ID));
        assert!(!prefer_whole_rt_as_backing(0x10DE));
        assert!(!prefer_whole_rt_as_backing(0x8086));
    }
}

/// PCI vendor ID for AMD GPUs.
pub const AMD_VENDOR_ID: u32 = 0x1002;

/// Maximum decoded index-buffer entries retained in RT caches.
pub const MAX_DECODED_IBS: usize = 8_192;

/// Maximum validated index-buffer entries retained in RT caches.
pub const MAX_VALIDATED_IBS: usize = 16_384;

/// Returns `true` when ray-tracing acceleration structure buffers should use whole
/// (non-sparse) committed memory instead of sparse residency to avoid AMD RDNA
/// `DEVICE_HUNG` faults at world entry.
pub fn prefer_whole_rt_as_backing(vendor_id: u32) -> bool {
    vendor_id == AMD_VENDOR_ID
}

/// Lock-free 16 KiB L1-resident `4096 × AtomicU32` 1 MiB VA bucket filter
///.
pub struct AtomicVaBuckets {
    buckets: Box<[std::sync::atomic::AtomicU32; 4096]>,
}

impl std::fmt::Debug for AtomicVaBuckets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtomicVaBuckets")
            .field("buckets", &4096usize)
            .finish()
    }
}

impl Default for AtomicVaBuckets {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicVaBuckets {
    pub fn new() -> Self {
        let v: Vec<std::sync::atomic::AtomicU32> = (0..4096)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect();
        let boxed: Box<[std::sync::atomic::AtomicU32; 4096]> = v
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        Self { buckets: boxed }
    }

    #[inline]
    fn idx(va: u64) -> usize {
        ((va >> 20) & 0xfff) as usize
    }

    pub fn inc_va(&self, va: u64) {
        self.buckets[Self::idx(va)].fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    pub fn dec_va(&self, va: u64) {
        let slot = &self.buckets[Self::idx(va)];
        let _ = slot.try_update(
            std::sync::atomic::Ordering::Release,
            std::sync::atomic::Ordering::Relaxed,
            |v| Some(v.saturating_sub(1)),
        );
    }

    pub fn inc_range(&self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        let first = lo >> 20;
        let last = hi.saturating_sub(1) >> 20;
        let span = last.saturating_sub(first).min(4095);
        for off in 0..=span {
            let idx = ((first.wrapping_add(off)) & 0xfff) as usize;
            self.buckets[idx].fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    pub fn dec_range(&self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        let first = lo >> 20;
        let last = hi.saturating_sub(1) >> 20;
        let span = last.saturating_sub(first).min(4095);
        for off in 0..=span {
            let idx = ((first.wrapping_add(off)) & 0xfff) as usize;
            let _ = self.buckets[idx].try_update(
                std::sync::atomic::Ordering::Release,
                std::sync::atomic::Ordering::Relaxed,
                |v| Some(v.saturating_sub(1)),
            );
        }
    }

    pub fn may_overlap(&self, lo: u64, hi: u64) -> bool {
        if lo >= hi {
            return false;
        }
        let first = lo >> 20;
        let last = hi.saturating_sub(1) >> 20;
        if last.saturating_sub(first) >= 4096 {
            return true;
        }
        for b in first..=last {
            if self.buckets[(b & 0xfff) as usize].load(std::sync::atomic::Ordering::Acquire) != 0 {
                return true;
            }
        }
        false
    }
}
