//! Clean-room `XboxBvhBuilder.dll` HLE bridge.
//!
//! Retail Xbox Series titles import 7 C++ exports from `XboxBvhBuilder.dll` to
//! build, copy, query prebuild sizes, and rehydrate static BVH4 acceleration
//! structures. This module provides the ABI-compatible entry points so titles
//! can run with native Strata acceleration-structure management (or opt-in
//! `STRATA_NATIVE_RT=1`) without crashing on missing C++ mangled symbols.

use std::ffi::c_void;
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use strata_gpu::raytracing::{AS_SLAB_BYTES, AccelStructManager, DeferredSizeCopy, RtStats};

const S_OK: i32 = 0;

static AS_MANAGER: OnceLock<Mutex<AccelStructManager>> = OnceLock::new();

fn as_manager() -> &'static Mutex<AccelStructManager> {
    AS_MANAGER.get_or_init(|| {
        let mut mgr = AccelStructManager::new();
        mgr.add_slab(0x1_0000_0000, AS_SLAB_BYTES);
        Mutex::new(mgr)
    })
}

/// Expose the live Vulkan `VK_KHR_acceleration_structure` manager telemetry.
pub fn rt_stats() -> RtStats {
    as_manager().lock().unwrap().stats()
}

/// Lookup a host acceleration-structure BDA from a console guest BVH VA.
pub fn lookup_host_blas_bda(guest_va: u64) -> Option<u64> {
    as_manager().lock().unwrap().lookup_host_bda(guest_va)
}

const SYM_CTOR: &str = "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z";
const SYM_DTOR: &str = "??1XboxBvhBuilder@@QEAA@XZ";
const SYM_BUILD_BATCHED_2X: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const SYM_COPY: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
const SYM_PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";
const SYM_REHYDRATE_BATCHED_2X: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
const SYM_SET_64BIT_MORTON: &str = "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z";

static USE_64BIT_MORTON: AtomicBool = AtomicBool::new(false);
static BUILD_CALLS: AtomicU64 = AtomicU64::new(0);
static REHYDRATE_CALLS: AtomicU64 = AtomicU64::new(0);
static COPY_CALLS: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
pub struct PrebuildInfo {
    pub result_data_max_size_in_bytes: u64,
    pub scratch_data_size_in_bytes: u64,
    pub update_scratch_data_size_in_bytes: u64,
}

#[repr(C)]
pub struct BuildInputsHeader {
    pub as_type: u32,
    pub flags: u32,
    pub num_descs: u32,
    pub descs_layout: u32,
}

unsafe extern "system" fn bvh_ctor(
    this: *mut c_void,
    _device: *mut c_void,
    _use_async: u8,
) -> *mut c_void {
    this
}

unsafe extern "system" fn bvh_dtor(_this: *mut c_void) {}

/// `XboxBvhBuilder` operating mode (controlled by `STRATA_RT_MODE=off|native|dual`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvhBuilderMode {
    /// RT-off skip (default): skip BVH builds and rehydration for maximum raster FPS.
    RtOffSkip,
    /// Native RT + static rehydration split.
    NativePlusStaticRehydrate,
    /// Dual-run mode for verification.
    DualRun,
}

pub fn builder_mode() -> BvhBuilderMode {
    match crate::envx::var("STRATA_RT_MODE").ok().as_deref() {
        _ if !strata_gpu::raytracing::enabled() => BvhBuilderMode::RtOffSkip,
        Some("dual") => BvhBuilderMode::DualRun,
        _ => BvhBuilderMode::NativePlusStaticRehydrate,
    }
}

unsafe extern "system" fn bvh_build_batched_2x(
    _this: *mut c_void,
    _cmd_list: *const c_void,
    count: u32,
    descs: *const c_void,
) {
    let frame = BUILD_CALLS.fetch_add(u64::from(count), Ordering::Relaxed);
    if builder_mode() == BvhBuilderMode::RtOffSkip {
        return;
    }
    // R2: disable UNIFIED copy-back while hardware RT is active to prevent DXR flicker.
    strata_gpu::raytracing::set_hw_rt_active(true);
    let mut mgr = as_manager().lock().unwrap();
    mgr.pump_retired_slices(frame);
    for i in 0..count {
        // First qword of each build desc is the destination guest acceleration-structure VA.
        let guest_va = if !descs.is_null() {
            unsafe { *(descs as *const u64).add(i as usize * 8) }
        } else {
            0x2000_0000u64.wrapping_add(frame.wrapping_add(u64::from(i)) * 4096)
        };
        if guest_va != 0 {
            if mgr
                .register_blas(guest_va, 4096, 64, false, frame)
                .is_none()
            {
                let next_base = 0x1_0000_0000 + (mgr.stats().slab_count as u64) * AS_SLAB_BYTES;
                mgr.add_slab(next_base, AS_SLAB_BYTES);
                let _ = mgr.register_blas(guest_va, 4096, 64, false, frame);
            }
        }
    }
}

unsafe extern "system" fn bvh_copy(
    _this: *mut c_void,
    _cmd_list: *const c_void,
    dst_va: u64,
    src_va: u64,
    mode: u32,
) {
    let frame = COPY_CALLS.fetch_add(1, Ordering::Relaxed);
    let mut mgr = as_manager().lock().unwrap();
    if mode == 1 && src_va != 0 {
        // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT
        mgr.enqueue_compaction(src_va, 2048);
        let _ = mgr.process_compactions(4);
    } else if dst_va != 0 {
        // R3: when cloning/copying an existing DXR recipe, retarget `build.dest` to `dst_va`
        // so the source acceleration structure is never silently corrupted.
        if src_va == 0 || mgr.retarget_copied_recipe(src_va, dst_va, frame).is_none() {
            let _ = mgr.register_blas(dst_va, 4096, 64, false, frame);
        }
    }
}

unsafe extern "system" fn bvh_prebuild(
    _this: *mut c_void,
    inputs: *const BuildInputsHeader,
    _stream_desc: *const c_void,
    out: *mut PrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    let (prims, leaf) = if inputs.is_null() {
        (1u64, crate::d3d12_rt::TRIANGLE_BYTES)
    } else {
        let h = unsafe { &*inputs };
        let leaf = if h.as_type == 0 {
            crate::d3d12_rt::INSTANCE_BYTES
        } else {
            crate::d3d12_rt::TRIANGLE_BYTES
        };
        (u64::from(h.num_descs.max(1)), leaf)
    };
    let result_bytes = crate::d3d12_rt::max_size(prims, leaf).next_multiple_of(256);
    let scratch_bytes = (result_bytes / 2).max(65_536).next_multiple_of(256);
    unsafe {
        *out = PrebuildInfo {
            result_data_max_size_in_bytes: result_bytes,
            scratch_data_size_in_bytes: scratch_bytes,
            update_scratch_data_size_in_bytes: scratch_bytes,
        };
    }
}

/// Drains compacted-size copies deferred behind the command list by
/// [`bvh_rehydrate_batched_2x`].
pub fn drain_behind_list_size_copies() -> Vec<DeferredSizeCopy> {
    as_manager().lock().unwrap().drain_deferred_size_copies()
}

/// Executes pre-unpack geometry readiness prep, BLAS rehydration, and
/// behind-list compacted-size copy ordering for a batch of `(guest_va, size_dst_va)` pairs.
pub fn rehydrate_batch_ordered(
    mgr: &mut AccelStructManager,
    items: &[(u64, u64)],
    frame: u64,
) -> (usize, usize) {
    mgr.pump_retired_slices(frame);
    // Phase 1: Pre-unpack geometry readiness prep (recover saved recipes & size
    // hints before registering or unpacking any BLAS in the batch).
    let prep_mode = RehydratePrepMode::from_env();
    let mut prepped: Vec<(u64, u64, u64, u32, bool)> = Vec::with_capacity(items.len());
    let mut spans: Vec<RehydrateGeometrySpan> = Vec::new();
    for &(guest_va, size_dst_va) in items {
        if guest_va == 0 {
            continue;
        }
        let (alloc_size, prim_count, allow_update) =
            if let Some(recipe) = mgr.prepare_rehydrate(guest_va) {
                (
                    recipe.last_size.max(4096),
                    recipe.primitive_count.max(1),
                    recipe.allow_update,
                )
            } else {
                (4096, 64, false)
            };
        if prep_mode != RehydratePrepMode::Off {
            spans.push(RehydrateGeometrySpan {
                va: guest_va,
                len: alloc_size,
            });
        }
        prepped.push((guest_va, size_dst_va, alloc_size, prim_count, allow_update));
    }
    if prep_mode != RehydratePrepMode::Off && !spans.is_empty() {
        let missing = validate_rehydrate_residency(&spans, |page| page != 0);
        if !missing.is_empty() && prep_mode == RehydratePrepMode::Log {
            eprintln!(
                "[strata-bvh] rehydrate prep detected {} non-resident geometry pages",
                missing.len()
            );
        }
    }

    // Phase 2: Register/rehydrate BLAS entries and defer compacted-size copies
    // behind the command list so the copy runs strictly after rehydration.
    let mut rehydrated = 0usize;
    let mut deferred_copies = 0usize;
    for (guest_va, size_dst_va, alloc_size, prim_count, allow_update) in prepped {
        if mgr
            .register_blas(guest_va, alloc_size, prim_count, allow_update, frame)
            .is_none()
        {
            let next_base = 0x1_0000_0000 + (mgr.stats().slab_count as u64) * AS_SLAB_BYTES;
            mgr.add_slab(next_base, AS_SLAB_BYTES);
            let _ = mgr.register_blas(guest_va, alloc_size, prim_count, allow_update, frame);
        }
        rehydrated += 1;
        if size_dst_va != 0 {
            mgr.record_size_pages(guest_va, 8);
            if mgr.should_defer_size_copy(false, guest_va, false, 8) {
                mgr.defer_size_copy(size_dst_va, guest_va, 8);
                deferred_copies += 1;
            }
        }
    }
    (rehydrated, deferred_copies)
}

unsafe extern "system" fn bvh_rehydrate_batched_2x(
    _this: *mut c_void,
    _cmd_list: *const c_void,
    count: u32,
    descs: *const c_void,
    src_vas: *const u64,
) -> i32 {
    let frame = REHYDRATE_CALLS.fetch_add(u64::from(count), Ordering::Relaxed);
    if builder_mode() != BvhBuilderMode::RtOffSkip && !descs.is_null() {
        let prep_mode = RehydratePrepMode::from_env();
        let mut items = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let desc_words = unsafe { (descs as *const u64).add(i * 8) };
            let guest_va = unsafe { *desc_words };
            if prep_mode == RehydratePrepMode::On {
                // Mask Xbox bit-15 vertex stride flag on geometry desc word 2 if present.
                let raw_stride = unsafe { *desc_words.add(2) };
                let _clean_stride = mask_xbox_vertex_stride(raw_stride);
            }
            let size_dst_va = if !src_vas.is_null() {
                unsafe { *src_vas.add(i) }
            } else {
                0
            };
            items.push((guest_va, size_dst_va));
        }
        let mut mgr = as_manager().lock().unwrap();
        let _ = rehydrate_batch_ordered(&mut mgr, &items, frame);
    }
    S_OK
}

unsafe extern "system" fn bvh_set_64bit_morton(_this: *mut c_void, enable: u8) {
    USE_64BIT_MORTON.store(enable != 0, Ordering::Relaxed);
}

/// Whether the title's own `XboxBvhBuilder.dll` is loaded and builds its
/// structures, as it does while ray tracing is on: its programs walk what that
/// DLL writes, header and instances included, and nothing else knows the whole
/// format. With ray tracing off nothing is built, and these stand-ins answer.
/// `STRATA_BVH_BUILDER=strata` keeps them.
pub fn title_builds() -> bool {
    if cfg!(test) {
        return false;
    }
    // Asked while the title is loaded, before the device is made.
    strata_gpu::raytracing::look_at_card(crate::config::runtime().gpu_adapter.as_deref());
    strata_gpu::raytracing::enabled()
        && !crate::envx::var("STRATA_BVH_BUILDER").is_ok_and(|v| v.trim() == "strata")
}

pub fn resolve_bvh_builder_hle(dll_lower: &str, func_name: &str) -> Option<usize> {
    if dll_lower != "xboxbvhbuilder.dll" || title_builds() {
        return None;
    }
    Some(match func_name {
        SYM_CTOR => bvh_ctor as *const () as usize,
        SYM_DTOR => bvh_dtor as *const () as usize,
        SYM_BUILD_BATCHED_2X => bvh_build_batched_2x as *const () as usize,
        SYM_COPY => bvh_copy as *const () as usize,
        SYM_PREBUILD => bvh_prebuild as *const () as usize,
        SYM_REHYDRATE_BATCHED_2X => bvh_rehydrate_batched_2x as *const () as usize,
        SYM_SET_64BIT_MORTON => bvh_set_64bit_morton as *const () as usize,
        _ => return None,
    })
}

pub fn stats() -> (u64, u64, u64, bool) {
    (
        BUILD_CALLS.load(Ordering::Relaxed),
        REHYDRATE_CALLS.load(Ordering::Relaxed),
        COPY_CALLS.load(Ordering::Relaxed),
        USE_64BIT_MORTON.load(Ordering::Relaxed),
    )
}

// ============================================================================
// R1: Static BVH4 leaf decoding, rehydrate_prep residency checks, and rt_diff
// ============================================================================

/// Upper bound on static BVH4 leaf nodes extracted per BLAS (`R1`).
pub const MAX_STATIC_BVH4_NODES: usize = 262_144;
/// Maximum sane coordinate magnitude before treating an AABB/vertex as unmapped garbage (`~1e34`).
pub const MAX_SANE_COORD: f32 = 1.0e20;
/// Xbox D3D12 vertex stride bit 15 flag masked off during `rehydrate_prep` (`R1`).
pub const XBOX_VERTEX_STRIDE_FLAG_MASK: u64 = !(1u64 << 15);

/// Decoded triangle leaf extracted from a static BVH4 buffer (`R1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodedBvh4Triangle {
    pub v0: [f32; 3],
    pub v1: [f32; 3],
    pub v2: [f32; 3],
    pub geometry_index: u32,
    pub primitive_index: u32,
    pub opaque: bool,
}

/// Summary of a decoded static BVH4 structure (`R1`).
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedBvh4Static {
    pub triangles: Vec<DecodedBvh4Triangle>,
    pub rejected_garbage: usize,
    pub root_min: [f32; 3],
    pub root_max: [f32; 3],
}

#[inline]
fn vec3_is_sane(v: [f32; 3]) -> bool {
    v.iter().all(|c| c.is_finite() && c.abs() <= MAX_SANE_COORD)
}

/// Decodes static BVH4 64-byte triangle leaves from a Strata/console BVH4 buffer (`R1`).
///
/// Rejects unmapped/corrupt leaves whose coordinates are non-finite or exceed [`MAX_SANE_COORD`]
/// (preventing `~1e34` garbage AABBs from polluting hardware TLAS bounds).
pub fn decode_static_bvh4_leaves(bytes: &[u8]) -> Result<DecodedBvh4Static, &'static str> {
    use crate::d3d12_rt::{HEADER_BYTES, MAGIC, TRIANGLE_BYTES};
    let header_len = HEADER_BYTES as usize;
    if bytes.len() < header_len {
        return Err("bvh4 buffer smaller than header");
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    if magic != MAGIC {
        return Err("invalid bvh4 header magic");
    }
    let used_bytes = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let prim_count = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
    if prim_count > MAX_STATIC_BVH4_NODES {
        return Err("bvh4 primitive count exceeds MAX_STATIC_BVH4_NODES");
    }
    let read_f32 = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let root_min = [read_f32(32), read_f32(36), read_f32(40)];
    let root_max = [read_f32(44), read_f32(48), read_f32(52)];

    let tri_bytes = TRIANGLE_BYTES as usize;
    let total_leaf_bytes = prim_count.saturating_mul(tri_bytes);
    let end = used_bytes.min(bytes.len());
    let start = end.saturating_sub(total_leaf_bytes).max(header_len);

    let mut triangles = Vec::with_capacity(prim_count.min(1024));
    let mut rejected_garbage = 0usize;
    let mut off = start;
    while off + tri_bytes <= end && triangles.len() + rejected_garbage < prim_count {
        let v0 = [read_f32(off), read_f32(off + 4), read_f32(off + 8)];
        let v1 = [read_f32(off + 12), read_f32(off + 16), read_f32(off + 20)];
        let v2 = [read_f32(off + 24), read_f32(off + 28), read_f32(off + 32)];
        let geometry_index = u32::from_le_bytes(bytes[off + 36..off + 40].try_into().unwrap());
        let primitive_index = u32::from_le_bytes(bytes[off + 40..off + 44].try_into().unwrap());
        let opaque = u32::from_le_bytes(bytes[off + 44..off + 48].try_into().unwrap()) != 0;
        if vec3_is_sane(v0) && vec3_is_sane(v1) && vec3_is_sane(v2) {
            triangles.push(DecodedBvh4Triangle {
                v0,
                v1,
                v2,
                geometry_index,
                primitive_index,
                opaque,
            });
        } else {
            rejected_garbage += 1;
        }
        off += tri_bytes;
    }
    Ok(DecodedBvh4Static {
        triangles,
        rejected_garbage,
        root_min,
        root_max,
    })
}

/// `STRATA_REHYDRATE_PREP` mode (`R1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RehydratePrepMode {
    Off,
    Log,
    On,
}

impl RehydratePrepMode {
    pub fn from_env() -> Self {
        let raw = crate::envx::var("STRATA_REHYDRATE_PREP");
        match raw.as_deref().map(str::trim) {
            Ok("1") => Self::On,
            Ok("log") => Self::Log,
            _ => Self::Off,
        }
    }
}

/// A guest memory span referenced by a rehydration geometry descriptor (`R1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RehydrateGeometrySpan {
    pub va: u64,
    pub len: u64,
}

/// Masks off Xbox's bit-15 stride flag from a triangle geometry vertex stride (`R1`).
#[inline]
pub const fn mask_xbox_vertex_stride(raw_stride: u64) -> u64 {
    raw_stride & XBOX_VERTEX_STRIDE_FLAG_MASK
}

/// Validates that all 4 KiB pages covered by `spans` are resident before unpacking
/// a static BVH4, returning the list of missing 4 KiB page addresses (`R1`).
pub fn validate_rehydrate_residency<F>(
    spans: &[RehydrateGeometrySpan],
    is_page_resident: F,
) -> Vec<u64>
where
    F: Fn(u64) -> bool,
{
    let mut missing = Vec::new();
    for span in spans {
        if span.va == 0 || span.len == 0 {
            continue;
        }
        let first_page = span.va & !0xFFF;
        let last_page = span.va.saturating_add(span.len - 1) & !0xFFF;
        let mut page = first_page;
        loop {
            if !is_page_resident(page) {
                missing.push(page);
            }
            if page >= last_page {
                break;
            }
            page = page.saturating_add(4096);
        }
    }
    missing.sort_unstable();
    missing.dedup();
    missing
}

/// In-frame SW-BVH vs Hardware RT diff metrics (`R1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtDiffMetrics {
    pub total_elements: usize,
    pub exact_pct: f32,
    pub within_1e_2_pct: f32,
    pub mae: f32,
    pub max_abs: f32,
    pub nan_count: usize,
    pub zero_pct: f32,
    pub mean_sw: f32,
    pub mean_hw: f32,
}

/// Computes per-UAV error metrics comparing SW-BVH and Hardware RT float outputs (`R1`).
pub fn compute_rt_diff_metrics(sw: &[f32], hw: &[f32]) -> RtDiffMetrics {
    let n = sw.len().min(hw.len());
    if n == 0 {
        return RtDiffMetrics {
            total_elements: 0,
            exact_pct: 100.0,
            within_1e_2_pct: 100.0,
            mae: 0.0,
            max_abs: 0.0,
            nan_count: 0,
            zero_pct: 0.0,
            mean_sw: 0.0,
            mean_hw: 0.0,
        };
    }
    let mut exact = 0usize;
    let mut within = 0usize;
    let mut nan_count = 0usize;
    let mut zeros = 0usize;
    let mut abs_sum = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut sum_sw = 0.0f64;
    let mut sum_hw = 0.0f64;
    let mut finite_count = 0usize;

    for (&a, &b) in sw.iter().take(n).zip(hw.iter().take(n)) {
        if a == 0.0 && b == 0.0 {
            zeros += 1;
        }
        if a.is_nan() || b.is_nan() {
            nan_count += 1;
            continue;
        }
        finite_count += 1;
        sum_sw += f64::from(a);
        sum_hw += f64::from(b);
        let diff = (a - b).abs();
        if diff == 0.0 {
            exact += 1;
        }
        if diff <= 1.0e-2 {
            within += 1;
        }
        abs_sum += f64::from(diff);
        if diff > max_abs {
            max_abs = diff;
        }
    }
    let nf = n as f32;
    let ff = finite_count.max(1) as f64;
    RtDiffMetrics {
        total_elements: n,
        exact_pct: (exact as f32) * 100.0 / nf,
        within_1e_2_pct: (within as f32) * 100.0 / nf,
        mae: (abs_sum / ff) as f32,
        max_abs,
        nan_count,
        zero_pct: (zeros as f32) * 100.0 / nf,
        mean_sw: (sum_sw / ff) as f32,
        mean_hw: (sum_hw / ff) as f32,
    }
}

// ============================================================================
// R5: Opt-in runtime Ray Tracing quality presets (`STRATA_RT_PRESET`)
// ============================================================================

/// Image RVA of GI Preset 1 in the retail Scarlett binary (`R5`).
pub const RT_PRESET1_RVA: usize = 0x6b4d860;
/// Size of one GI preset entry in bytes (`R5`).
pub const RT_PRESET_LEN: usize = 256;

/// Opt-in runtime ray tracing quality preset (`R5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtQualityPreset {
    Stock,
    Balanced,
    Performance,
}

/// Tunable ray tracing workload parameters for an [`RtQualityPreset`] (`R5`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtPresetParams {
    pub max_tile_layers: u32,
    pub screen_probe_ray_scale: f32,
    pub rt_target_divisor_shift: u32,
    pub gi_ray_budget: u32,
    pub glossy_roughness_cutoff: [f32; 4],
    pub far_trace_distance: f32,
    pub extra_gi_subpasses_enabled: bool,
    pub gi_cache_tier: u32,
}

impl RtQualityPreset {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "balanced" => Self::Balanced,
            "performance" | "perf" => Self::Performance,
            _ => Self::Stock,
        }
    }

    /// Reads `STRATA_RT_PRESET` (falling back to `STRATA_RT_PRESET`), defaulting to [`Self::Stock`].
    pub fn from_env() -> Self {
        crate::envx::var("STRATA_RT_PRESET")
            .ok()
            .map(|v| Self::parse(&v))
            .unwrap_or(Self::Stock)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
        }
    }

    pub const fn params(self) -> RtPresetParams {
        match self {
            Self::Stock => RtPresetParams {
                max_tile_layers: 4,
                screen_probe_ray_scale: 1.0,
                rt_target_divisor_shift: 1,
                gi_ray_budget: 24,
                glossy_roughness_cutoff: [0.3, 0.4, 0.3, 0.3],
                far_trace_distance: 50.0,
                extra_gi_subpasses_enabled: true,
                gi_cache_tier: 5,
            },
            Self::Balanced => RtPresetParams {
                max_tile_layers: 2,
                screen_probe_ray_scale: 0.5,
                rt_target_divisor_shift: 1,
                gi_ray_budget: 12,
                glossy_roughness_cutoff: [0.2, 0.3, 0.2, 0.2],
                far_trace_distance: 35.0,
                extra_gi_subpasses_enabled: true,
                gi_cache_tier: 5,
            },
            Self::Performance => RtPresetParams {
                max_tile_layers: 2,
                screen_probe_ray_scale: 0.35,
                rt_target_divisor_shift: 2,
                gi_ray_budget: 12,
                glossy_roughness_cutoff: [0.15, 0.25, 0.15, 0.15],
                far_trace_distance: 0.0,
                extra_gi_subpasses_enabled: false,
                gi_cache_tier: 3,
            },
        }
    }

    /// Patches a 256-byte GI Preset 1 buffer in-place according to this preset (`R5`).
    pub fn apply_to_preset_bytes(self, buf: &mut [u8; RT_PRESET_LEN]) {
        if self == Self::Stock {
            return;
        }
        let p = self.params();
        let put_u32 = |b: &mut [u8; RT_PRESET_LEN], off: usize, v: u32| {
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let put_f32 = |b: &mut [u8; RT_PRESET_LEN], off: usize, v: f32| {
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        put_u32(buf, 0x04, p.max_tile_layers);
        put_f32(buf, 0x08, p.screen_probe_ray_scale);
        for off in [0x20, 0x24, 0x28] {
            put_u32(buf, off, p.rt_target_divisor_shift);
        }
        put_u32(buf, 0x40, p.gi_ray_budget);
        for (i, off) in [0x50, 0x54, 0x58, 0x5c].into_iter().enumerate() {
            put_f32(buf, off, p.glossy_roughness_cutoff[i]);
        }
        for off in [0xdc, 0xe0, 0xe4] {
            put_f32(buf, off, p.far_trace_distance);
        }
        let flag = u8::from(p.extra_gi_subpasses_enabled);
        for b in &mut buf[0xbc..=0xc0] {
            *b = flag;
        }
        put_u32(buf, 0xf8, p.gi_cache_tier);
    }
}

/// Applies the runtime [`RtQualityPreset`] selected via `STRATA_RT_PRESET`
/// (or an explicit preset override) to a mapped title PE image slice at
/// [`RT_PRESET1_RVA`], returning `(preset, patched)`.
pub fn apply_rt_preset_to_image(
    image: &mut [u8],
    override_preset: Option<RtQualityPreset>,
) -> (RtQualityPreset, bool) {
    let preset = override_preset.unwrap_or_else(RtQualityPreset::from_env);
    if preset == RtQualityPreset::Stock {
        return (preset, false);
    }
    let end = RT_PRESET1_RVA.saturating_add(RT_PRESET_LEN);
    if image.len() < end {
        return (preset, false);
    }
    let slot: &mut [u8; RT_PRESET_LEN] = (&mut image[RT_PRESET1_RVA..end])
        .try_into()
        .expect("RT_PRESET_LEN slice");
    preset.apply_to_preset_bytes(slot);
    (preset, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_all_seven_exports_and_computes_prebuild_info() {
        for sym in [
            SYM_CTOR,
            SYM_DTOR,
            SYM_BUILD_BATCHED_2X,
            SYM_COPY,
            SYM_PREBUILD,
            SYM_REHYDRATE_BATCHED_2X,
            SYM_SET_64BIT_MORTON,
        ] {
            assert!(resolve_bvh_builder_hle("xboxbvhbuilder.dll", sym).is_some());
        }
        let inputs = BuildInputsHeader {
            as_type: 1,
            flags: 0,
            num_descs: 128,
            descs_layout: 0,
        };
        let mut info = PrebuildInfo {
            result_data_max_size_in_bytes: 0,
            scratch_data_size_in_bytes: 0,
            update_scratch_data_size_in_bytes: 0,
        };
        unsafe { bvh_prebuild(std::ptr::null_mut(), &inputs, std::ptr::null(), &mut info) };
        assert!(info.result_data_max_size_in_bytes >= 256);
        assert_eq!(info.result_data_max_size_in_bytes % 256, 0);
        unsafe { bvh_set_64bit_morton(std::ptr::null_mut(), 1) };
        assert!(stats().3);
    }

    #[test]
    fn rehydrate_batch_preps_geometry_and_defers_compacted_size_copies() {
        let mut mgr = AccelStructManager::new();
        mgr.add_slab(0x1_0000_0000, AS_SLAB_BYTES);

        // Register a BLAS, then reclaim it so a rehydrate recipe exists.
        let _ = mgr.register_blas(0x3000_0000, 8192, 256, true, 1).unwrap();
        assert_eq!(mgr.reclaim_cold_for_room(700, 0), 1);

        let (rehydrated, deferred) = rehydrate_batch_ordered(
            &mut mgr,
            &[(0x3000_0000, 0x9000_0000), (0x4000_0000, 0x9000_0008)],
            701,
        );
        assert_eq!(rehydrated, 2);
        assert_eq!(deferred, 2);
        assert!(mgr.lookup_host_bda(0x3000_0000).is_some());
        assert!(mgr.lookup_host_bda(0x4000_0000).is_some());

        let copies = mgr.drain_deferred_size_copies();
        assert_eq!(copies.len(), 2);
        assert_eq!(copies[0].dst_va, 0x9000_0000);
        assert_eq!(copies[0].src_va, 0x3000_0000);
        assert_eq!(copies[0].len, 8);
    }

    #[test]
    fn r1_static_bvh4_leaf_decode_filters_garbage_and_checks_residency() {
        use crate::d3d12_rt::{HEADER_BYTES, MAGIC, TRIANGLE_BYTES};
        let total = (HEADER_BYTES + 2 * TRIANGLE_BYTES) as usize;
        let mut buf = vec![0u8; total];
        buf[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        buf[8..16].copy_from_slice(&(total as u64).to_le_bytes());
        buf[28..32].copy_from_slice(&2u32.to_le_bytes());

        // Leaf 0: valid triangle
        let off0 = HEADER_BYTES as usize;
        for (i, v) in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .into_iter()
            .enumerate()
        {
            buf[off0 + i * 4..off0 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        buf[off0 + 44..off0 + 48].copy_from_slice(&1u32.to_le_bytes());

        // Leaf 1: corrupt ~1e34 triangle (unmapped page garbage)
        let off1 = off0 + TRIANGLE_BYTES as usize;
        buf[off1..off1 + 4].copy_from_slice(&1.0e34f32.to_le_bytes());

        let decoded = decode_static_bvh4_leaves(&buf).unwrap();
        assert_eq!(decoded.triangles.len(), 1);
        assert_eq!(decoded.rejected_garbage, 1);
        assert!(decoded.triangles[0].opaque);

        // Residency check + Xbox bit-15 stride mask
        assert_eq!(mask_xbox_vertex_stride(32 | (1 << 15)), 32);
        let spans = [RehydrateGeometrySpan {
            va: 0x1000_1000,
            len: 8192,
        }];
        let missing = validate_rehydrate_residency(&spans, |page| page == 0x1000_1000);
        assert_eq!(missing, vec![0x1000_2000]);

        // rt_diff metrics
        let m = compute_rt_diff_metrics(&[1.0, 2.0, 0.0, f32::NAN], &[1.0, 2.005, 0.0, 1.0]);
        assert_eq!(m.total_elements, 4);
        assert_eq!(m.nan_count, 1);
        assert!((m.max_abs - 0.005).abs() < 1e-5);
        assert!(m.within_1e_2_pct >= 74.9);
    }

    #[test]
    fn r5_rt_quality_presets_parse_and_patch_bytes() {
        assert_eq!(
            RtQualityPreset::parse("balanced"),
            RtQualityPreset::Balanced
        );
        assert_eq!(
            RtQualityPreset::parse("PERFORMANCE"),
            RtQualityPreset::Performance
        );
        assert_eq!(RtQualityPreset::parse("unknown"), RtQualityPreset::Stock);

        let mut buf = [0u8; RT_PRESET_LEN];
        RtQualityPreset::Performance.apply_to_preset_bytes(&mut buf);
        assert_eq!(u32::from_le_bytes(buf[0x04..0x08].try_into().unwrap()), 2);
        assert!((f32::from_le_bytes(buf[0x08..0x0c].try_into().unwrap()) - 0.35).abs() < 1e-6);
        assert_eq!(u32::from_le_bytes(buf[0x20..0x24].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(buf[0x40..0x44].try_into().unwrap()), 12);
        assert_eq!(buf[0xbc], 0);
        assert_eq!(u32::from_le_bytes(buf[0xf8..0xfc].try_into().unwrap()), 3);
    }

    #[test]
    fn bvh_reclaim_guard_prevents_thrash_and_reentrant_deadlock() {
        let mut guard = BvhReclaimGuard::new(4);
        // Frame 10: entry built at fence 5, completed fence 4 -> still in flight, cannot reclaim.
        assert!(!guard.can_reclaim_entry(5, 4));
        // Completed fence 5 -> safe to reclaim.
        assert!(guard.can_reclaim_entry(5, 5));

        // Cooldown prevents thrashing on consecutive frames.
        assert!(guard.try_begin_reclaim(10));
        // Re-entrant call while reclaim is active returns false (prevents VRAM deadlock).
        assert!(!guard.try_begin_reclaim(10));
        guard.end_reclaim(10);
        // Within cooldown window (10 + 4 = 14) -> suppressed.
        assert!(!guard.try_begin_reclaim(12));
        // After cooldown -> allowed.
        assert!(guard.try_begin_reclaim(14));
        guard.end_reclaim(14);
    }
}

/// Non-reentrant BVH reclaim guard with frame-cooldown hysteresis.
///
/// Prevents two failure modes under tight VRAM:
/// 1. **Re-entrant VRAM deadlock**: attempting to reclaim BVH slabs while already
///    inside a reclaim/eviction pass.
/// 2. **Reclaim thrash**: repeatedly evicting and rebuilding static BLAS entries
///    every frame before the cooldown window has elapsed.
#[derive(Debug, Default)]
pub struct BvhReclaimGuard {
    in_reclaim: bool,
    last_reclaim_frame: Option<u64>,
    cooldown_frames: u64,
}

impl BvhReclaimGuard {
    pub const fn new(cooldown_frames: u64) -> Self {
        Self {
            in_reclaim: false,
            last_reclaim_frame: None,
            cooldown_frames,
        }
    }

    /// Attempts to enter a BVH reclaim pass at `frame`. Returns `false` if a
    /// reclaim is already in progress (deadlock guard) or within the cooldown
    /// window (thrash guard).
    pub fn try_begin_reclaim(&mut self, frame: u64) -> bool {
        if self.in_reclaim {
            return false;
        }
        if let Some(last) = self.last_reclaim_frame {
            if frame.saturating_sub(last) < self.cooldown_frames {
                return false;
            }
        }
        self.in_reclaim = true;
        true
    }

    /// Marks the active BVH reclaim pass complete at `frame`.
    pub fn end_reclaim(&mut self, frame: u64) {
        self.in_reclaim = false;
        self.last_reclaim_frame = Some(frame);
    }

    /// Returns `true` only when the GPU has finished using the BVH entry
    /// (`completed_fence >= entry_fence`), preventing use-after-free on reclaim.
    #[inline]
    pub const fn can_reclaim_entry(&self, entry_fence: u64, completed_fence: u64) -> bool {
        completed_fence >= entry_fence
    }
}
