//! Hardware ray-tracing extensions & planners:
//! - `VK_NV_partitioned_acceleration_structure` (PTLAS) FFI + `PartitionedTlasManager`
//! - `VK_NV_cluster_acceleration_structure` (CLAS) FFI + `ClusterBlasManager`
//! - `VK_EXT_opacity_micromap` (OMM) 2-state / 4-state builder + `OpacityMicromapManager`
//! - `VK_KHR_cooperative_matrix` capability probe helper
//! - `BlasDedupCache` static BLAS content-hash deduplication

use std::collections::HashMap;
use std::ffi::{CStr, c_void};

use ash::vk;

/// `VK_NV_partitioned_acceleration_structure` extension name.
pub const VK_NV_PARTITIONED_ACCELERATION_STRUCTURE_NAME: &CStr =
    c"VK_NV_partitioned_acceleration_structure";
/// `VK_NV_cluster_acceleration_structure` extension name.
pub const VK_NV_CLUSTER_ACCELERATION_STRUCTURE_NAME: &CStr =
    c"VK_NV_cluster_acceleration_structure";

/// Spec-exact `VkStructureType` values for NV PTLAS & CLAS extensions.
pub const STYPE_PHYSICAL_DEVICE_CLUSTER_AS_FEATURES_NV: vk::StructureType =
    vk::StructureType::from_raw(1_000_569_000);
pub const STYPE_PHYSICAL_DEVICE_CLUSTER_AS_PROPERTIES_NV: vk::StructureType =
    vk::StructureType::from_raw(1_000_569_001);
pub const STYPE_PHYSICAL_DEVICE_PARTITIONED_AS_FEATURES_NV: vk::StructureType =
    vk::StructureType::from_raw(1_000_570_000);
pub const STYPE_PHYSICAL_DEVICE_PARTITIONED_AS_PROPERTIES_NV: vk::StructureType =
    vk::StructureType::from_raw(1_000_570_001);

/// `VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PhysicalDevicePartitionedAccelerationStructureFeaturesNV {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub partitioned_acceleration_structure: vk::Bool32,
}

impl Default for PhysicalDevicePartitionedAccelerationStructureFeaturesNV {
    fn default() -> Self {
        Self {
            s_type: STYPE_PHYSICAL_DEVICE_PARTITIONED_AS_FEATURES_NV,
            p_next: std::ptr::null_mut(),
            partitioned_acceleration_structure: vk::FALSE,
        }
    }
}

/// `VkPhysicalDeviceClusterAccelerationStructureFeaturesNV`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PhysicalDeviceClusterAccelerationStructureFeaturesNV {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub cluster_acceleration_structure: vk::Bool32,
}

impl Default for PhysicalDeviceClusterAccelerationStructureFeaturesNV {
    fn default() -> Self {
        Self {
            s_type: STYPE_PHYSICAL_DEVICE_CLUSTER_AS_FEATURES_NV,
            p_next: std::ptr::null_mut(),
            cluster_acceleration_structure: vk::FALSE,
        }
    }
}

/// Dynamically loaded `VK_NV_partitioned_acceleration_structure` device function table.
#[derive(Clone, Copy)]
pub struct NvPtlasDevice {
    pub get_build_sizes: vk::PFN_vkVoidFunction,
    pub cmd_build: vk::PFN_vkVoidFunction,
}

impl NvPtlasDevice {
    /// Loads NV PTLAS device entry points via `vkGetDeviceProcAddr`.
    ///
    /// # Safety
    /// `instance` and `device` must be valid Vulkan handles with the extension enabled.
    pub unsafe fn load(instance: &ash::Instance, device: vk::Device) -> Self {
        Self {
            get_build_sizes: unsafe {
                instance.get_device_proc_addr(
                    device,
                    c"vkGetPartitionedAccelerationStructuresBuildSizesNV".as_ptr(),
                )
            },
            cmd_build: unsafe {
                instance.get_device_proc_addr(
                    device,
                    c"vkCmdBuildPartitionedAccelerationStructuresNV".as_ptr(),
                )
            },
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.get_build_sizes.is_some() && self.cmd_build.is_some()
    }
}

/// Dynamically loaded `VK_NV_cluster_acceleration_structure` device function table.
#[derive(Clone, Copy)]
pub struct NvClasDevice {
    pub get_build_sizes: vk::PFN_vkVoidFunction,
    pub cmd_build_indirect: vk::PFN_vkVoidFunction,
}

impl NvClasDevice {
    /// Loads NV CLAS device entry points via `vkGetDeviceProcAddr`.
    ///
    /// # Safety
    /// `instance` and `device` must be valid Vulkan handles with the extension enabled.
    pub unsafe fn load(instance: &ash::Instance, device: vk::Device) -> Self {
        Self {
            get_build_sizes: unsafe {
                instance.get_device_proc_addr(
                    device,
                    c"vkGetClusterAccelerationStructureBuildSizesNV".as_ptr(),
                )
            },
            cmd_build_indirect: unsafe {
                instance.get_device_proc_addr(
                    device,
                    c"vkCmdBuildClusterAccelerationStructureIndirectNV".as_ptr(),
                )
            },
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.get_build_sizes.is_some() && self.cmd_build_indirect.is_some()
    }
}

/// Probes whether a physical device supports 16×16×16 FP16/FP16/FP32 or FP16/FP16/FP16
/// `VK_KHR_cooperative_matrix` compute operations.
///
/// # Safety
/// `instance` and `pdev` must be valid Vulkan handles with `VK_KHR_cooperative_matrix`.
pub unsafe fn probe_coop_matrix_16x16x16_f16(
    entry: &ash::Entry,
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
) -> bool {
    let loader = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    let Ok(props) = (unsafe { loader.get_physical_device_cooperative_matrix_properties(pdev) })
    else {
        return false;
    };
    props.iter().any(|p| {
        p.scope == vk::ScopeKHR::SUBGROUP
            && p.m_size == 16
            && p.n_size == 16
            && p.k_size == 16
            && p.a_type == vk::ComponentTypeKHR::FLOAT16
            && p.b_type == vk::ComponentTypeKHR::FLOAT16
            && matches!(
                p.c_type,
                vk::ComponentTypeKHR::FLOAT16 | vk::ComponentTypeKHR::FLOAT32
            )
            && matches!(
                p.result_type,
                vk::ComponentTypeKHR::FLOAT16 | vk::ComponentTypeKHR::FLOAT32
            )
    })
}

/// Instance descriptor fed into [`PartitionedTlasManager`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TlasInstanceInput {
    pub blas_va: u64,
    pub transform: [f32; 12],
    pub instance_id: u32,
    pub mask: u8,
    pub flags: u8,
    pub is_dynamic: bool,
}

impl TlasInstanceInput {
    fn fnv_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&self.blas_va.to_le_bytes());
        for f in &self.transform {
            mix(&f.to_bits().to_le_bytes());
        }
        mix(&self.instance_id.to_le_bytes());
        mix(&[self.mask, self.flags, u8::from(self.is_dynamic)]);
        h
    }

    fn spatial_partition(&self, cell_size: f32, max_static_partitions: u32) -> u32 {
        if self.is_dynamic || max_static_partitions == 0 {
            return max_static_partitions; // Last partition is always the dynamic partition.
        }
        let inv = 1.0 / cell_size.max(1.0);
        let gx = (self.transform[3] * inv).floor() as i64;
        let gz = (self.transform[11] * inv).floor() as i64;
        let key = (gx.wrapping_mul(73_856_093) ^ gz.wrapping_mul(19_349_663)) as u64;
        (key % u64::from(max_static_partitions)) as u32
    }
}

/// Result of planning a PTLAS / RT-MLAS frame update.
#[derive(Debug, Clone, Default)]
pub struct PartitionUpdatePlan {
    pub dirty_partitions: Vec<u32>,
    pub skipped_partitions: u32,
    pub total_instances: usize,
}

/// PTLAS / RT-MLAS spatial + static/dynamic TLAS partition planner.
#[derive(Debug)]
pub struct PartitionedTlasManager {
    cell_size: f32,
    max_static_partitions: u32,
    partition_hashes: HashMap<u32, u64>,
    pub total_skipped: u64,
    pub total_dirty: u64,
}

impl Default for PartitionedTlasManager {
    fn default() -> Self {
        Self::new(64.0, 256)
    }
}

impl PartitionedTlasManager {
    pub fn new(cell_size: f32, max_static_partitions: u32) -> Self {
        Self {
            cell_size,
            max_static_partitions,
            partition_hashes: HashMap::new(),
            total_skipped: 0,
            total_dirty: 0,
        }
    }

    /// Partitions `instances` and identifies only the partitions whose contents changed.
    pub fn plan_frame(&mut self, instances: &[TlasInstanceInput]) -> PartitionUpdatePlan {
        let mut buckets: HashMap<u32, u64> = HashMap::new();
        for inst in instances {
            let pid = inst.spatial_partition(self.cell_size, self.max_static_partitions);
            let entry = buckets.entry(pid).or_insert(0xcbf2_9ce4_8422_2325);
            *entry ^= inst.fnv_hash();
            *entry = entry.wrapping_mul(0x0100_0000_01b3);
        }
        let mut dirty = Vec::new();
        let mut skipped = 0u32;
        for (&pid, &hash) in &buckets {
            if self.partition_hashes.get(&pid).copied() == Some(hash) {
                skipped += 1;
            } else {
                dirty.push(pid);
            }
        }
        // Any previously occupied partition that became empty is also dirty.
        for &old_pid in self.partition_hashes.keys() {
            if !buckets.contains_key(&old_pid) {
                dirty.push(old_pid);
            }
        }
        dirty.sort_unstable();
        self.partition_hashes = buckets;
        self.total_skipped += u64::from(skipped);
        self.total_dirty += dirty.len() as u64;
        PartitionUpdatePlan {
            dirty_partitions: dirty,
            skipped_partitions: skipped,
            total_instances: instances.len(),
        }
    }
}

/// Maximum triangles per CLAS cluster (`VK_NV_cluster_acceleration_structure`).
pub const MAX_CLUSTER_TRIS: u32 = 128;
/// Maximum vertices per CLAS cluster.
pub const MAX_CLUSTER_VERTS: u32 = 64;

/// A single triangle cluster slice for CLAS template / BLAS builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterSlice {
    pub first_triangle: u32,
    pub triangle_count: u32,
    pub vertex_count: u32,
    pub template_hash: u64,
}

/// CLAS cluster planner for dynamic/skinned BLASes.
#[derive(Debug, Default)]
pub struct ClusterBlasManager {
    pub clusters_built: u64,
    templates: HashMap<u64, u32>,
}

impl ClusterBlasManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Splits a mesh of `triangle_count` triangles into bounded CLAS clusters.
    pub fn plan_clusters(&mut self, geom_hash: u64, triangle_count: u32) -> Vec<ClusterSlice> {
        let mut out = Vec::new();
        let mut first = 0u32;
        while first < triangle_count {
            let count = (triangle_count - first).min(MAX_CLUSTER_TRIS);
            let verts = (count * 3).min(MAX_CLUSTER_VERTS);
            let template_hash = geom_hash
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(u64::from(first));
            *self.templates.entry(template_hash).or_insert(0) += 1;
            out.push(ClusterSlice {
                first_triangle: first,
                triangle_count: count,
                vertex_count: verts,
                template_hash,
            });
            first += count;
        }
        self.clusters_built += out.len() as u64;
        out
    }
}

/// 2-state / 4-state `VK_EXT_opacity_micromap` packed data for a triangle geometry.
#[derive(Debug, Clone)]
pub struct BuiltOpacityMicromap {
    pub subdivision_level: u32,
    pub four_state: bool,
    pub triangle_count: u32,
    pub packed_bits: Vec<u8>,
}

/// Opacity MicroMap builder & content-hash cache (`VK_EXT_opacity_micromap`).
#[derive(Debug, Default)]
pub struct OpacityMicromapManager {
    cache: HashMap<(u64, u64), BuiltOpacityMicromap>,
    pub built_count: u64,
    pub cache_hits: u64,
}

impl OpacityMicromapManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds (or retrieves cached) 2-state or 4-state OMM bitfields for alpha-tested triangles.
    ///
    /// Each triangle's `uv` is `[[u0, v0], [u1, v1], [u2, v2]]` in `[0, 1]`.
    /// `alpha` is an `alpha_w × alpha_h` row-major alpha mask (`0..=255`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_or_get(
        &mut self,
        geom_hash: u64,
        alpha_hash: u64,
        triangle_uvs: &[[[f32; 2]; 3]],
        alpha: &[u8],
        alpha_w: u32,
        alpha_h: u32,
        alpha_threshold: u8,
        subdivision_level: u32,
        four_state: bool,
    ) -> &BuiltOpacityMicromap {
        let key = (geom_hash, alpha_hash);
        if self.cache.contains_key(&key) {
            self.cache_hits += 1;
            return &self.cache[&key];
        }
        let level = subdivision_level.clamp(1, 5);
        let micro_tris = 1usize << (2 * level);
        let bits_per_micro = if four_state { 2usize } else { 1usize };
        let total_bits = triangle_uvs.len() * micro_tris * bits_per_micro;
        let mut packed = vec![0u8; total_bits.div_ceil(8)];
        let side = 1usize << level;
        let mut bit_cursor = 0usize;

        for tri in triangle_uvs {
            for m in 0..micro_tris {
                // Uniform barycentric sampling over subdivided micro-triangle `m`.
                let row = m / side;
                let col = m % side;
                let u = ((col as f32 + 0.5) / side as f32).clamp(0.0, 1.0);
                let v = ((row as f32 + 0.5) / side as f32).clamp(0.0, 1.0);
                let (bu, bv) = if u + v > 1.0 {
                    (1.0 - u, 1.0 - v)
                } else {
                    (u, v)
                };
                let bw = (1.0 - bu - bv).max(0.0);
                let tu = tri[0][0] * bw + tri[1][0] * bu + tri[2][0] * bv;
                let tv = tri[0][1] * bw + tri[1][1] * bu + tri[2][1] * bv;
                let px = ((tu.clamp(0.0, 1.0) * (alpha_w.saturating_sub(1)) as f32).round() as u32)
                    .min(alpha_w.saturating_sub(1));
                let py = ((tv.clamp(0.0, 1.0) * (alpha_h.saturating_sub(1)) as f32).round() as u32)
                    .min(alpha_h.saturating_sub(1));
                let a = alpha
                    .get((py * alpha_w + px) as usize)
                    .copied()
                    .unwrap_or(255);
                // 2-state: 0 = transparent, 1 = opaque.
                // 4-state: 0 = transparent, 1 = opaque, 2 = unknown-transparent, 3 = unknown-opaque.
                let state: u8 = if four_state {
                    if a == 0 {
                        0
                    } else if a == 255 {
                        1
                    } else if a < alpha_threshold {
                        2
                    } else {
                        3
                    }
                } else {
                    u8::from(a >= alpha_threshold)
                };
                for b in 0..bits_per_micro {
                    if (state >> b) & 1 != 0 {
                        packed[bit_cursor / 8] |= 1u8 << (bit_cursor % 8);
                    }
                    bit_cursor += 1;
                }
            }
        }
        self.built_count += 1;
        self.cache.insert(
            key,
            BuiltOpacityMicromap {
                subdivision_level: level,
                four_state,
                triangle_count: triangle_uvs.len() as u32,
                packed_bits: packed,
            },
        );
        &self.cache[&key]
    }
}

/// Content-hash deduplication cache for static BLASes (`qZIxNnZzNgI` / `bJnvn43SBaQ`).
#[derive(Debug, Default)]
pub struct BlasDedupCache {
    by_content: HashMap<u64, (u64, u64, u32)>, // content_hash -> (canonical_bda, bytes, refcount)
    pub hits: u64,
    pub bytes_saved: u64,
}

impl BlasDedupCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Looks up or registers a static BLAS by its geometry content hash.
    /// Returns `(canonical_bda, was_dedup_hit)`.
    pub fn lookup_or_insert(&mut self, content_hash: u64, bda: u64, bytes: u64) -> (u64, bool) {
        if let Some(entry) = self.by_content.get_mut(&content_hash) {
            entry.2 = entry.2.saturating_add(1);
            self.hits += 1;
            self.bytes_saved += bytes;
            return (entry.0, true);
        }
        self.by_content.insert(content_hash, (bda, bytes, 1));
        (bda, false)
    }

    pub fn len(&self) -> usize {
        self.by_content.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_content.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partitioned_tlas_skips_clean_static_partitions() {
        let mut mgr = PartitionedTlasManager::new(32.0, 64);
        let static_a = TlasInstanceInput {
            blas_va: 0x1000,
            transform: [1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 10.0],
            instance_id: 1,
            mask: 0xFF,
            flags: 0,
            is_dynamic: false,
        };
        let mut dyn_b = TlasInstanceInput {
            blas_va: 0x2000,
            transform: [1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0],
            instance_id: 2,
            mask: 0xFF,
            flags: 0,
            is_dynamic: true,
        };
        let p1 = mgr.plan_frame(&[static_a, dyn_b]);
        assert_eq!(p1.dirty_partitions.len(), 2);
        assert_eq!(p1.skipped_partitions, 0);

        // Move only the dynamic instance: static partition must be skipped.
        dyn_b.transform[3] = 6.0;
        let p2 = mgr.plan_frame(&[static_a, dyn_b]);
        assert_eq!(p2.skipped_partitions, 1);
        assert_eq!(p2.dirty_partitions, vec![64]);
    }

    #[test]
    fn cluster_blas_splits_within_limits() {
        let mut mgr = ClusterBlasManager::new();
        let clusters = mgr.plan_clusters(0xABCD, 300);
        assert_eq!(clusters.len(), 3);
        assert_eq!(clusters[0].triangle_count, 128);
        assert_eq!(clusters[1].triangle_count, 128);
        assert_eq!(clusters[2].triangle_count, 44);
        assert!(clusters.iter().all(|c| c.vertex_count <= MAX_CLUSTER_VERTS));
    }

    #[test]
    fn omm_builder_encodes_2state_and_4state_and_caches() {
        let mut mgr = OpacityMicromapManager::new();
        let uvs = [[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]];
        let opaque_alpha = vec![255u8; 16];
        let omm = mgr.build_or_get(1, 10, &uvs, &opaque_alpha, 4, 4, 128, 1, false);
        assert_eq!(omm.packed_bits.len(), 1);
        assert_eq!(omm.packed_bits[0] & 0xF, 0xF);
        // Second call hits cache.
        let _ = mgr.build_or_get(1, 10, &uvs, &opaque_alpha, 4, 4, 128, 1, false);
        assert_eq!(mgr.cache_hits, 1);

        // 4-state with mid-alpha (unknown-opaque = 3 = 0b11).
        let mid_alpha = vec![200u8; 16];
        let omm4 = mgr.build_or_get(2, 20, &uvs, &mid_alpha, 4, 4, 128, 1, true);
        assert_eq!(omm4.packed_bits[0], 0xFF);
    }

    #[test]
    fn blas_dedup_cache_reuses_identical_static_geometry() {
        let mut cache = BlasDedupCache::new();
        assert_eq!(
            cache.lookup_or_insert(0x42, 0x10000, 8192),
            (0x10000, false)
        );
        assert_eq!(cache.lookup_or_insert(0x42, 0x20000, 8192), (0x10000, true));
        assert_eq!(cache.hits, 1);
        assert_eq!(cache.bytes_saved, 8192);
    }
}
