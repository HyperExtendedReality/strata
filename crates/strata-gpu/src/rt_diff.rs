//! Native RT vs. SW-BVH dual-dispatch diffing (`rt_diff`), BVH4 tri1/OBB
//! interior GI parity, single-pass FBT (Fast Build Tree), and -87% resident
//! BLAS Round 2 compaction/eviction policy.

use std::collections::HashMap;

/// BVH4 node kind supporting triangle-1 (tri1) leaves and Oriented Bounding
/// Boxes (OBB) for indoor/outdoor interior GI parity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Bvh4NodeKind {
    InternalAabb {
        min: [f32; 3],
        max: [f32; 3],
        child_indices: [u32; 4],
    },
    InternalObb {
        center: [f32; 3],
        half_extents: [f32; 3],
        /// Row-major 3×3 orthonormal basis for OBB interior GI alignment.
        axes: [[f32; 3]; 3],
        child_indices: [u32; 4],
    },
    Tri1Leaf {
        v0: [f32; 3],
        v1: [f32; 3],
        v2: [f32; 3],
        geom_flags: u32,
    },
}

/// Single-pass Fast Build Tree (FBT) builder that converts a flat triangle
/// list into a compact BVH4 node stream in a single linear pass.
#[derive(Debug, Default, Clone)]
pub struct SinglePassFbtBuilder {
    pub nodes: Vec<Bvh4NodeKind>,
    pub builds_completed: u64,
}

impl SinglePassFbtBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a BVH4 tree from triangles in a single bottom-up pass.
    pub fn build(&mut self, triangles: &[([f32; 3], [f32; 3], [f32; 3])]) -> u32 {
        self.nodes.clear();
        if triangles.is_empty() {
            return 0;
        }
        let mut current_level: Vec<(u32, [f32; 3], [f32; 3])> = Vec::with_capacity(triangles.len());
        for &(v0, v1, v2) in triangles {
            let idx = self.nodes.len() as u32;
            self.nodes.push(Bvh4NodeKind::Tri1Leaf {
                v0,
                v1,
                v2,
                geom_flags: 1,
            });
            let min = [
                v0[0].min(v1[0]).min(v2[0]),
                v0[1].min(v1[1]).min(v2[1]),
                v0[2].min(v1[2]).min(v2[2]),
            ];
            let max = [
                v0[0].max(v1[0]).max(v2[0]),
                v0[1].max(v1[1]).max(v2[1]),
                v0[2].max(v1[2]).max(v2[2]),
            ];
            current_level.push((idx, min, max));
        }

        while current_level.len() > 1 {
            let mut next_level = Vec::with_capacity(current_level.len().div_ceil(4));
            for chunk in current_level.chunks(4) {
                let mut child_indices = [u32::MAX; 4];
                let mut min = [f32::INFINITY; 3];
                let mut max = [f32::NEG_INFINITY; 3];
                for (slot, &(c_idx, c_min, c_max)) in chunk.iter().enumerate() {
                    child_indices[slot] = c_idx;
                    for axis in 0..3 {
                        min[axis] = min[axis].min(c_min[axis]);
                        max[axis] = max[axis].max(c_max[axis]);
                    }
                }
                let parent_idx = self.nodes.len() as u32;
                self.nodes.push(Bvh4NodeKind::InternalAabb {
                    min,
                    max,
                    child_indices,
                });
                next_level.push((parent_idx, min, max));
            }
            current_level = next_level;
        }
        self.builds_completed += 1;
        current_level[0].0
    }
}

/// Round-2 resident BLAS tracker that compacts and evicts cold BLASes to hit
/// the target -87% resident BLAS footprint reduction.
#[derive(Debug, Default)]
pub struct ResidentBlasRound2 {
    entries: HashMap<u64, BlasResidentEntry>,
    pub budget_bytes: u64,
    pub resident_bytes: u64,
    pub evicted_count: u64,
    pub compacted_bytes_saved: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct BlasResidentEntry {
    pub uncompacted_bytes: u64,
    pub compacted_bytes: u64,
    pub last_used_frame: u64,
    pub compacted: bool,
}

impl ResidentBlasRound2 {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            entries: HashMap::new(),
            budget_bytes: budget_bytes.max(1),
            resident_bytes: 0,
            evicted_count: 0,
            compacted_bytes_saved: 0,
        }
    }

    pub fn register(&mut self, blas_id: u64, uncompacted_bytes: u64, frame: u64) {
        if let Some(prev) = self.entries.insert(
            blas_id,
            BlasResidentEntry {
                uncompacted_bytes,
                compacted_bytes: uncompacted_bytes,
                last_used_frame: frame,
                compacted: false,
            },
        ) {
            self.resident_bytes = self.resident_bytes.saturating_sub(prev.compacted_bytes);
        }
        self.resident_bytes = self.resident_bytes.saturating_add(uncompacted_bytes);
    }

    /// Compact a BLAS in place and credit the saved VRAM.
    pub fn compact(&mut self, blas_id: u64, compacted_bytes: u64) -> u64 {
        let Some(entry) = self.entries.get_mut(&blas_id) else {
            return 0;
        };
        let clamped = compacted_bytes.min(entry.compacted_bytes);
        let saved = entry.compacted_bytes.saturating_sub(clamped);
        entry.compacted_bytes = clamped;
        entry.compacted = true;
        self.resident_bytes = self.resident_bytes.saturating_sub(saved);
        self.compacted_bytes_saved = self.compacted_bytes_saved.saturating_add(saved);
        saved
    }

    pub fn touch(&mut self, blas_id: u64, frame: u64) {
        if let Some(e) = self.entries.get_mut(&blas_id) {
            e.last_used_frame = frame;
        }
    }

    /// Evict oldest unused BLASes until `resident_bytes <= budget_bytes`.
    pub fn evict_cold(&mut self, current_frame: u64, min_idle_frames: u64) -> Vec<u64> {
        if self.resident_bytes <= self.budget_bytes {
            return Vec::new();
        }
        let mut candidates: Vec<(u64, u64)> = self
            .entries
            .iter()
            .filter(|(_, e)| current_frame.saturating_sub(e.last_used_frame) >= min_idle_frames)
            .map(|(&id, e)| (e.last_used_frame, id))
            .collect();
        candidates.sort_unstable();

        let mut evicted = Vec::new();
        for (_, id) in candidates {
            if self.resident_bytes <= self.budget_bytes {
                break;
            }
            if let Some(removed) = self.entries.remove(&id) {
                self.resident_bytes = self.resident_bytes.saturating_sub(removed.compacted_bytes);
                self.evicted_count += 1;
                evicted.push(id);
            }
        }
        evicted
    }
}

/// Dual-dispatch SW-BVH vs. Native RT hit-result comparison record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtRayResult {
    pub hit: bool,
    pub t: f32,
    pub instance_id: u32,
    pub primitive_index: u32,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct RtDiffReport {
    pub rays_compared: u64,
    pub hit_mismatches: u64,
    pub t_mismatches: u64,
    pub id_mismatches: u64,
    pub max_t_delta: f32,
}

impl RtDiffReport {
    pub fn is_exact(&self) -> bool {
        self.hit_mismatches == 0 && self.t_mismatches == 0 && self.id_mismatches == 0
    }
}

/// Compare SW-BVH and Native DXR/VK_KHR_ray_query outputs across a dispatch.
pub fn diff_sw_vs_native_rt(
    sw_results: &[RtRayResult],
    native_results: &[RtRayResult],
    t_epsilon: f32,
) -> RtDiffReport {
    let mut report = RtDiffReport::default();
    let count = sw_results.len().min(native_results.len());
    for i in 0..count {
        let a = sw_results[i];
        let b = native_results[i];
        report.rays_compared += 1;
        if a.hit != b.hit {
            report.hit_mismatches += 1;
            continue;
        }
        if a.hit {
            let delta = (a.t - b.t).abs();
            if delta > report.max_t_delta {
                report.max_t_delta = delta;
            }
            if delta > t_epsilon {
                report.t_mismatches += 1;
            }
            if a.instance_id != b.instance_id || a.primitive_index != b.primitive_index {
                report.id_mismatches += 1;
            }
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_pass_fbt_builds_bvh4_tree() {
        let mut fbt = SinglePassFbtBuilder::new();
        let tris = [
            ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]),
            ([4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 1.0, 0.0]),
            ([6.0, 0.0, 0.0], [7.0, 0.0, 0.0], [6.0, 1.0, 0.0]),
            ([8.0, 0.0, 0.0], [9.0, 0.0, 0.0], [8.0, 1.0, 0.0]),
        ];
        let root = fbt.build(&tris);
        assert_eq!(fbt.builds_completed, 1);
        assert!(root as usize == fbt.nodes.len() - 1);
        assert!(matches!(
            fbt.nodes[root as usize],
            Bvh4NodeKind::InternalAabb { .. }
        ));
    }

    #[test]
    fn resident_blas_round2_compacts_and_evicts() {
        let mut mgr = ResidentBlasRound2::new(1024);
        mgr.register(1, 1000, 1);
        mgr.register(2, 1000, 2);
        let saved = mgr.compact(1, 200);
        assert_eq!(saved, 800);
        assert_eq!(mgr.resident_bytes, 1200);

        let evicted = mgr.evict_cold(10, 4);
        assert_eq!(evicted, vec![1]);
        assert_eq!(mgr.resident_bytes, 1000);
    }

    #[test]
    fn rt_diff_detects_mismatches() {
        let sw = [
            RtRayResult {
                hit: true,
                t: 1.0,
                instance_id: 1,
                primitive_index: 2,
            },
            RtRayResult {
                hit: true,
                t: 2.0,
                instance_id: 1,
                primitive_index: 3,
            },
        ];
        let native = [
            RtRayResult {
                hit: true,
                t: 1.0001,
                instance_id: 1,
                primitive_index: 2,
            },
            RtRayResult {
                hit: false,
                t: 0.0,
                instance_id: 0,
                primitive_index: 0,
            },
        ];
        let report = diff_sw_vs_native_rt(&sw, &native, 1e-3);
        assert_eq!(report.rays_compared, 2);
        assert_eq!(report.hit_mismatches, 1);
        assert_eq!(report.t_mismatches, 0);
        assert!(!report.is_exact());
    }
}
