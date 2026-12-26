//! Cross-format placed-view copy propagation (`STRATA_PLACED_COPIED`).
//!
//! When `CopyTextureRegion` or `CopyResource` writes into a texture aliased by
//! placed views in another block format (e.g., BC3 -> BC7), propagates the bytes
//! through a staging-buffer `twin_copy` to all `placed_twins` and marks
//! `host_written_view` to prevent stale overwrite (fixes missing character
//! makeup, stubble, tattoos, and clothing prints).

use std::collections::{HashMap, HashSet};

/// Whether cross-format placed-view copy propagation is enabled.
pub fn placed_copied_enabled_from<F>(get: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    get("STRATA_PLACED_COPIED").is_none_or(|v| v.trim() != "0")
}

/// Whether individual GPU-written mip levels are preserved through deferred uploads
/// (`STRATA_KEEP_GPU_WRITTEN`, default on).
pub fn keep_gpu_written_enabled_from<F>(get: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    get("STRATA_KEEP_GPU_WRITTEN").is_none_or(|v| v.trim() != "0")
}

pub fn keep_gpu_written_enabled() -> bool {
    keep_gpu_written_enabled_from(|k| crate::envx::var(k).ok())
}

/// Identifies a placed texture view aliasing a backing heap range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlacedViewKey {
    pub heap_va: u64,
    pub offset: u64,
    pub dxgi_format: u32,
    pub width: u32,
    pub height: u32,
}

/// A scheduled staging-buffer propagation from a written source texture to an
/// aliased cross-format placed twin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwinCopyOp {
    pub src_resource_id: u64,
    pub dst_twin_id: u64,
    pub src_format: u32,
    pub dst_format: u32,
    pub byte_size: u64,
}

/// Registry tracking placed texture twins, `host_written_view` protection,
/// and per-mip GPU-written preservation (`STRATA_KEEP_GPU_WRITTEN`).
#[derive(Debug, Default)]
pub struct PlacedCopyTracker {
    pub enabled: bool,
    pub keep_gpu_written: bool,
    /// `(heap_va, offset)` -> list of `(resource_id, dxgi_format, byte_size)`.
    placed_twins: HashMap<(u64, u64), Vec<(u64, u32, u64)>>,
    /// Reverse lookup: `resource_id -> (heap_va, offset, dxgi_format, byte_size)`.
    by_resource: HashMap<u64, (u64, u64, u32, u64)>,
    /// Views written by host copy propagation, protected from stale CPU shadow overwrites.
    host_written_views: HashSet<u64>,
    /// Individual mip levels written on the GPU (`resource_id -> set of mip indices`).
    gpu_written_mips: HashMap<u64, HashSet<u32>>,
}

impl PlacedCopyTracker {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            keep_gpu_written: keep_gpu_written_enabled(),
            ..Default::default()
        }
    }

    /// Marks `mip_level` of `resource_id` as GPU-written so deferred CPU uploads
    /// preserve it when `STRATA_KEEP_GPU_WRITTEN` is enabled.
    pub fn mark_mip_gpu_written(&mut self, resource_id: u64, mip_level: u32) {
        self.gpu_written_mips
            .entry(resource_id)
            .or_default()
            .insert(mip_level);
    }

    /// Returns `true` if a deferred CPU upload should skip `mip_level` because it
    /// was already written on the GPU and `keep_gpu_written` is enabled.
    pub fn should_skip_deferred_mip_upload(&self, resource_id: u64, mip_level: u32) -> bool {
        self.keep_gpu_written
            && self
                .gpu_written_mips
                .get(&resource_id)
                .is_some_and(|mips| mips.contains(&mip_level))
    }

    /// Clears GPU-written mip tracking for `resource_id` (e.g. on texture destruction).
    pub fn clear_gpu_written_mips(&mut self, resource_id: u64) {
        self.gpu_written_mips.remove(&resource_id);
    }

    /// Registers a placed texture view aliasing `(heap_va, offset)`.
    pub fn register_placed_view(
        &mut self,
        resource_id: u64,
        heap_va: u64,
        offset: u64,
        dxgi_format: u32,
        byte_size: u64,
    ) {
        self.by_resource
            .insert(resource_id, (heap_va, offset, dxgi_format, byte_size));
        let entry = self.placed_twins.entry((heap_va, offset)).or_default();
        if !entry.iter().any(|(id, _, _)| *id == resource_id) {
            entry.push((resource_id, dxgi_format, byte_size));
        }
    }

    /// Unregisters a destroyed placed texture view.
    pub fn unregister_placed_view(&mut self, resource_id: u64) {
        if let Some((heap_va, offset, _, _)) = self.by_resource.remove(&resource_id)
            && let Some(list) = self.placed_twins.get_mut(&(heap_va, offset))
        {
            list.retain(|(id, _, _)| *id != resource_id);
            if list.is_empty() {
                self.placed_twins.remove(&(heap_va, offset));
            }
        }
        self.host_written_views.remove(&resource_id);
    }

    /// Evicts all placed texture views overlapping `[heap_va + offset, +len)` when
    /// the pager unmaps the backing range, returning evicted resource IDs.
    pub fn evict_unmapped_range(&mut self, heap_va: u64, offset: u64, len: u64) -> Vec<u64> {
        if len == 0 {
            return Vec::new();
        }
        let range_end = offset.saturating_add(len);
        let mut evicted = Vec::new();
        let keys: Vec<(u64, u64)> = self
            .placed_twins
            .keys()
            .copied()
            .filter(|&(hv, _)| hv == heap_va)
            .collect();
        for key in keys {
            if let Some(list) = self.placed_twins.get_mut(&key) {
                let (_, base_off) = key;
                list.retain(|&(id, _, byte_size)| {
                    let end = base_off.saturating_add(byte_size);
                    let overlaps = base_off < range_end && offset < end;
                    if overlaps {
                        evicted.push(id);
                        self.by_resource.remove(&id);
                        self.host_written_views.remove(&id);
                    }
                    !overlaps
                });
                if list.is_empty() {
                    self.placed_twins.remove(&key);
                }
            }
        }
        evicted
    }

    /// Plans staging-buffer `twin_copy` operations when `dst_resource_id` is written
    /// by `CopyTextureRegion` / `CopyResource`, propagating to all cross-format twins
    /// at the same `(heap_va, offset)` and marking them `host_written_view`.
    pub fn on_texture_copy_write(&mut self, dst_resource_id: u64) -> Vec<TwinCopyOp> {
        if !self.enabled {
            return Vec::new();
        }
        let Some(&(heap_va, offset, src_format, src_bytes)) =
            self.by_resource.get(&dst_resource_id)
        else {
            return Vec::new();
        };
        let Some(twins) = self.placed_twins.get(&(heap_va, offset)) else {
            return Vec::new();
        };
        let mut ops = Vec::new();
        for &(twin_id, twin_format, twin_bytes) in twins {
            if twin_id == dst_resource_id || twin_format == src_format {
                continue;
            }
            let copy_bytes = src_bytes.min(twin_bytes);
            if copy_bytes > 0 {
                self.host_written_views.insert(twin_id);
                ops.push(TwinCopyOp {
                    src_resource_id: dst_resource_id,
                    dst_twin_id: twin_id,
                    src_format,
                    dst_format: twin_format,
                    byte_size: copy_bytes,
                });
            }
        }
        ops
    }

    /// Returns `true` if `resource_id` was updated by cross-format twin copy propagation
    /// and should be protected from stale shadow overwrite.
    pub fn is_host_written_view(&self, resource_id: u64) -> bool {
        self.host_written_views.contains(&resource_id)
    }

    /// Clears `host_written_view` after a full explicit guest overwrite.
    pub fn clear_host_written_view(&mut self, resource_id: u64) {
        self.host_written_views.remove(&resource_id);
    }

    /// Canonical WAR + RAW `MemoryBarrier2` bracketing a format-alias copy destination
    /// so stale L2/TCC texels cannot leak.
    pub fn alias_copy_dst_barriers() -> [ash::vk::MemoryBarrier2<'static>; 2] {
        use ash::vk::{AccessFlags2, MemoryBarrier2, PipelineStageFlags2};
        let war = MemoryBarrier2::default()
            .src_stage_mask(PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(AccessFlags2::SHADER_READ | AccessFlags2::TRANSFER_READ)
            .dst_stage_mask(PipelineStageFlags2::TRANSFER)
            .dst_access_mask(AccessFlags2::TRANSFER_WRITE);
        let raw = MemoryBarrier2::default()
            .src_stage_mask(PipelineStageFlags2::TRANSFER)
            .src_access_mask(AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(
                AccessFlags2::SHADER_READ
                    | AccessFlags2::UNIFORM_READ
                    | AccessFlags2::TRANSFER_READ,
            );
        [war, raw]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_format_placed_copy_propagates_bc3_to_bc7_and_marks_host_written() {
        const DXGI_FORMAT_BC3_UNORM: u32 = 77;
        const DXGI_FORMAT_BC7_UNORM: u32 = 98;

        let mut tracker = PlacedCopyTracker::new(true);
        tracker.register_placed_view(10, 0x8000_0000, 0x1000, DXGI_FORMAT_BC3_UNORM, 65536);
        tracker.register_placed_view(11, 0x8000_0000, 0x1000, DXGI_FORMAT_BC7_UNORM, 65536);
        tracker.register_placed_view(12, 0x8000_0000, 0x1000, DXGI_FORMAT_BC3_UNORM, 65536);

        let ops = tracker.on_texture_copy_write(10);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].src_resource_id, 10);
        assert_eq!(ops[0].dst_twin_id, 11);
        assert_eq!(ops[0].src_format, DXGI_FORMAT_BC3_UNORM);
        assert_eq!(ops[0].dst_format, DXGI_FORMAT_BC7_UNORM);
        assert_eq!(ops[0].byte_size, 65536);
        assert!(tracker.is_host_written_view(11));
        assert!(!tracker.is_host_written_view(12));

        tracker.clear_host_written_view(11);
        assert!(!tracker.is_host_written_view(11));
    }

    #[test]
    fn placed_copied_env_defaults_on_and_respects_zero() {
        assert!(placed_copied_enabled_from(|_| None));
        assert!(!placed_copied_enabled_from(|k| {
            (k == "STRATA_PLACED_COPIED").then(|| "0".into())
        }));
    }

    #[test]
    fn evict_unmapped_range_and_alias_barriers() {
        let mut tracker = PlacedCopyTracker::new(true);
        tracker.register_placed_view(1, 0x1000, 0x0, 77, 0x2000);
        tracker.register_placed_view(2, 0x1000, 0x4000, 77, 0x1000);
        tracker.register_placed_view(3, 0x9000, 0x0, 77, 0x2000);
        let evicted = tracker.evict_unmapped_range(0x1000, 0x1000, 0x1000);
        assert_eq!(evicted, vec![1]);
        let [war, raw] = PlacedCopyTracker::alias_copy_dst_barriers();
        assert_eq!(war.dst_stage_mask, ash::vk::PipelineStageFlags2::TRANSFER);
        assert_eq!(raw.src_stage_mask, ash::vk::PipelineStageFlags2::TRANSFER);
    }
}
