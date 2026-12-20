//! Live sparse image aliasing for identically laid out RGBA8 color tiles.

#[allow(unused_imports)]
use crate::memcount::Counted as _;
use std::sync::Arc;

use ash::vk;

use crate::{context::GpuError, runner::ComputeRunner, vram::TILE_BYTES};

const EXTENT: u32 = 256;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TileKey {
    Private(u64, u32),
    Heap(u64, u32),
}

pub(crate) struct SparseTile {
    device: ash::Device,
    memory: vk::DeviceMemory,
    memory_type: u32,
    key: TileKey,
}

impl Drop for SparseTile {
    fn drop(&mut self) {
        unsafe { self.device.free_memory_counted(self.memory, None) };
    }
}

/// Specification for a Tier-3 sparse aliased guest RT, depth-stencil, or color image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseAliasSpec {
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub usage: vk::ImageUsageFlags,
}

impl SparseAliasSpec {
    fn supported_shape(&self) -> bool {
        self.width != 0
            && self.height != 0
            && self.array_layers >= 1
            && self.mip_levels != 0
            && self.mip_levels <= u32::BITS - self.width.max(self.height).leading_zeros()
    }

    pub fn rgba8_256() -> Self {
        Self {
            format: vk::Format::R8G8B8A8_UNORM,
            width: EXTENT,
            height: EXTENT,
            mip_levels: 1,
            array_layers: 1,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        }
    }

    pub fn color_rt(format: vk::Format, width: u32, height: u32, mip_levels: u32) -> Self {
        Self {
            format,
            width: width.max(1),
            height: height.max(1),
            mip_levels: mip_levels.max(1),
            array_layers: 1,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        }
    }

    pub fn color_array(
        format: vk::Format,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_layers: u32,
    ) -> Self {
        Self {
            format,
            width: width.max(1),
            height: height.max(1),
            mip_levels: mip_levels.max(1),
            array_layers: array_layers.max(1),
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        }
    }

    pub fn depth_stencil(format: vk::Format, width: u32, height: u32) -> Self {
        Self {
            format,
            width,
            height,
            mip_levels: 1,
            array_layers: 1,
            usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        }
    }
}

/// Public snapshot of a live Tier-3 sparse aliased image for guest render-target integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseImageInfo {
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub aspect: vk::ImageAspectFlags,
    pub mip_levels: u32,
    pub tiled_tile_count: u32,
    pub opaque_tail_tile_count: u32,
    pub has_metadata: bool,
}

/// Maps linear 64 KiB tile indices across array layers (`0..array_layers`),
/// tiled mip levels (`0..mip_tail_first_lod`), and multi-tile opaque mip tails
/// (`mip_tail_first_lod..mip_levels`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseMipLayout {
    pub extent: vk::Extent3D,
    pub granularity: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    /// Number of tiles per tiled mip level (`0..mip_tail_first_lod`) for a single array layer.
    pub mip_tile_counts: Vec<u32>,
    /// Number of tiled mip tiles in a single array layer.
    pub per_layer_tiled_tile_count: u32,
    /// Total number of image-bound tiles across all array layers and tiled mip levels.
    pub tiled_tile_count: u32,
    /// Number of 64 KiB tiles in the opaque mip tail across all array layers (0 if none).
    pub opaque_tail_tile_count: u32,
}

impl SparseMipLayout {
    /// Build a single-layer layout from image extent, sparse block granularity,
    /// mip count, `image_mip_tail_first_lod`, and `image_mip_tail_size`.
    pub fn new(
        extent: vk::Extent3D,
        granularity: vk::Extent3D,
        mip_levels: u32,
        mip_tail_first_lod: u32,
        opaque_tail_size: u64,
    ) -> Self {
        Self::new_layered(
            extent,
            granularity,
            mip_levels,
            1,
            mip_tail_first_lod,
            opaque_tail_size,
        )
    }

    /// Build a multi-layer (texture array / cubemap) layout from image extent,
    /// sparse block granularity, mip count, array layer count,
    /// `image_mip_tail_first_lod`, and per-layer `image_mip_tail_size`.
    pub fn new_layered(
        extent: vk::Extent3D,
        granularity: vk::Extent3D,
        mip_levels: u32,
        array_layers: u32,
        mip_tail_first_lod: u32,
        opaque_tail_size: u64,
    ) -> Self {
        let mips = mip_levels.max(1);
        let layers = array_layers.max(1);
        let tiled_mips = mip_tail_first_lod.min(mips);
        let mut mip_tile_counts = Vec::with_capacity(tiled_mips as usize);
        let mut per_layer_tiled_tile_count = 0u32;
        let gw = granularity.width.max(1);
        let gh = granularity.height.max(1);
        for lod in 0..tiled_mips {
            let mw = (extent.width >> lod).max(1);
            let mh = (extent.height >> lod).max(1);
            let count = mw.div_ceil(gw).saturating_mul(mh.div_ceil(gh));
            mip_tile_counts.push(count);
            per_layer_tiled_tile_count = per_layer_tiled_tile_count.saturating_add(count);
        }
        let tiled_tile_count = per_layer_tiled_tile_count.saturating_mul(layers);
        let opaque_tail_tile_count = if mip_tail_first_lod < mips {
            ((opaque_tail_size / TILE_BYTES) as u32).saturating_mul(layers)
        } else {
            0
        };
        Self {
            extent,
            granularity,
            mip_levels: mips,
            array_layers: layers,
            mip_tile_counts,
            per_layer_tiled_tile_count,
            tiled_tile_count,
            opaque_tail_tile_count,
        }
    }

    pub fn total_tiles(&self) -> usize {
        (self.tiled_tile_count as usize).saturating_add(self.opaque_tail_tile_count as usize)
    }

    /// Resolve a linear tile index into `(array_layer, mip_level, offset, extent)`
    /// or `None` if it falls into the opaque mip tail.
    pub fn resolve_tiled_layered(
        &self,
        tile_index: u32,
    ) -> Option<(u32, u32, vk::Offset3D, vk::Extent3D)> {
        if tile_index >= self.tiled_tile_count || self.per_layer_tiled_tile_count == 0 {
            return None;
        }
        let array_layer = tile_index / self.per_layer_tiled_tile_count;
        let mut rem = tile_index % self.per_layer_tiled_tile_count;
        let gw = self.granularity.width.max(1);
        let gh = self.granularity.height.max(1);
        for (lod, &count) in self.mip_tile_counts.iter().enumerate() {
            if rem < count {
                let mw = (self.extent.width >> lod).max(1);
                let mh = (self.extent.height >> lod).max(1);
                let cols = mw.div_ceil(gw);
                let x = (rem % cols) * gw;
                let y = (rem / cols) * gh;
                return Some((
                    array_layer,
                    lod as u32,
                    vk::Offset3D {
                        x: x as i32,
                        y: y as i32,
                        z: 0,
                    },
                    vk::Extent3D {
                        width: gw.min(mw.saturating_sub(x)),
                        height: gh.min(mh.saturating_sub(y)),
                        depth: 1,
                    },
                ));
            }
            rem -= count;
        }
        None
    }

    /// Resolve a linear tile index into `(mip_level, offset, extent)` or `None`
    /// if it falls into the opaque mip tail.
    pub fn resolve_tiled(&self, tile_index: u32) -> Option<(u32, vk::Offset3D, vk::Extent3D)> {
        let (_, lod, offset, extent) = self.resolve_tiled_layered(tile_index)?;
        Some((lod, offset, extent))
    }
}

/// Pure-policy planner for multi-tile opaque mip-tail and metadata sparse binds.
pub fn plan_sparse_opaque_binds(
    opaque_tail_offset: Option<u64>,
    opaque_tail_size: u64,
    metadata_region: Option<(u64, u64)>,
    start_tile: u32,
    memories: &[vk::DeviceMemory],
    metadata_memory: Option<vk::DeviceMemory>,
) -> Vec<vk::SparseMemoryBind> {
    let mut binds = Vec::new();
    if let Some(base_offset) = opaque_tail_offset {
        let max_tiles = (opaque_tail_size / TILE_BYTES) as usize;
        for (i, &mem) in memories.iter().enumerate() {
            let tile_idx = start_tile as usize + i;
            if tile_idx >= max_tiles {
                break;
            }
            binds.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(base_offset + (tile_idx as u64) * TILE_BYTES)
                    .size(TILE_BYTES)
                    .memory(mem),
            );
        }
    }
    if let (Some((meta_offset, meta_size)), Some(meta_mem)) = (metadata_region, metadata_memory) {
        if meta_size > 0 {
            binds.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(meta_offset)
                    .size(meta_size)
                    .memory(meta_mem)
                    .flags(vk::SparseMemoryBindFlags::METADATA),
            );
        }
    }
    binds
}

/// A sparse image and the tile allocations referenced by its current bindings.
pub struct LiveSparseImage {
    device: ash::Device,
    image: vk::Image,
    format: vk::Format,
    granularity: vk::Extent3D,
    opaque_tail_offset: Option<u64>,
    opaque_tail_size: u64,
    metadata_region: Option<(u64, u64)>,
    metadata_tile: Option<Arc<SparseTile>>,
    aspect: vk::ImageAspectFlags,
    extent: vk::Extent3D,
    mip_levels: u32,
    mip_layout: SparseMipLayout,
    memory_type: u32,
    tiles: Vec<Option<Arc<SparseTile>>>,
}

impl LiveSparseImage {
    pub fn info(&self) -> SparseImageInfo {
        SparseImageInfo {
            image: self.image,
            format: self.format,
            extent: self.extent,
            aspect: self.aspect,
            mip_levels: self.mip_levels,
            tiled_tile_count: self.mip_layout.tiled_tile_count,
            opaque_tail_tile_count: self.mip_layout.opaque_tail_tile_count,
            has_metadata: self.metadata_region.is_some(),
        }
    }
}

impl Drop for LiveSparseImage {
    fn drop(&mut self) {
        // The bindings own their memory and are released after the image.
        unsafe { self.device.destroy_image(self.image, None) };
    }
}

// ============================================================================
// Item 1.15: Live-Page-Table Reserved Textures, MappingUnmarked Recovery & Consumer Wait
// ============================================================================

/// Returns `true` when live-page-table reserved textures are enabled
/// (`STRATA_LIVE_RESERVED` or `XCL_LIVE_RESERVED`, default `true`).
pub fn live_reserved_enabled() -> bool {
    live_reserved_enabled_from(|k| crate::envx::var(k).ok())
}

pub fn live_reserved_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    match get("STRATA_LIVE_RESERVED").or_else(|| get("XCL_LIVE_RESERVED")) {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Signal state of a sparse tile-mapping operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileMappingSignalState {
    /// Tile mapping submitted and signaled at `fence`.
    MappingSignaled(u64),
    /// Tile mapping `Signal()` failed. Consumers are not left waiting on a
    /// fence that will never signal, and they are not told the mapping is
    /// valid either: [`LiveReservedTexturePool::required_consumer_wait`]
    /// reports [`ConsumerMappingWait::MappingFailed`].
    MappingUnmarked,
}

/// What a consumer of a reserved texture must do before using its tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsumerMappingWait {
    /// No mapping is pending (none recorded, or its fence already completed).
    Ready,
    /// Wait for this fence value before reading or writing the tiles.
    WaitFor(u64),
    /// The last mapping failed to signal; its tiles are not known to be bound.
    /// The consumer must fail or remap explicitly instead of proceeding.
    MappingFailed,
}

/// A reserved texture returned to the spare pool, reusable once GPU work
/// through `last_use_fence` completed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SpareReservedTexture {
    resource_va: u64,
    last_use_fence: u64,
}

/// Manages a spare pool of live-page-table reserved textures, tracks tile-mapping
/// signal recovery (`MappingUnmarked`), and enforces consumer mapping waits before
/// texture uploads.
///
/// Live-path status: owned by `GpuSubmissionRuntime`, which has no production
/// driver; the live sparse bind path ([`ComputeRunner::bind_sparse_heap_range`])
/// instead waits for each bind under the queue lock before returning.
#[derive(Debug, Default)]
pub struct LiveReservedTexturePool {
    pub enabled: bool,
    /// Spare reserved textures available for live page-table reuse.
    spare_pool: Vec<SpareReservedTexture>,
    /// Per-resource tile-mapping signal state.
    mapping_states: std::collections::HashMap<u64, TileMappingSignalState>,
    pub failed_signals_recovered: u64,
    pub consumer_waits_enforced: u64,
}

impl LiveReservedTexturePool {
    pub fn from_env() -> Self {
        Self::new(live_reserved_enabled())
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            spare_pool: Vec::new(),
            mapping_states: std::collections::HashMap::new(),
            failed_signals_recovered: 0,
            consumer_waits_enforced: 0,
        }
    }

    /// Returns a reserved texture to the spare pool when `enabled`. It is not
    /// handed out again until GPU work through `last_use_fence` completed. Its
    /// mapping state is forgotten: a new owner must record its own mapping.
    pub fn release_to_spare_pool(&mut self, resource_va: u64, last_use_fence: u64) {
        if self.enabled {
            self.mapping_states.remove(&resource_va);
            self.spare_pool.push(SpareReservedTexture {
                resource_va,
                last_use_fence,
            });
        }
    }

    /// Acquires a spare reserved texture whose previous use completed by
    /// `completed_fence`. Textures still referenced by in-flight work are skipped.
    pub fn acquire_spare(&mut self, completed_fence: u64) -> Option<u64> {
        if !self.enabled {
            return None;
        }
        let pos = self
            .spare_pool
            .iter()
            .rposition(|spare| spare.last_use_fence <= completed_fence)?;
        Some(self.spare_pool.remove(pos).resource_va)
    }

    /// Spare textures waiting in the pool, including ones still in flight.
    pub fn spare_count(&self) -> usize {
        self.spare_pool.len()
    }

    /// Records the result of a tile-mapping `Signal(fence)` call.
    /// If `signal_ok` is `false`, transitions the resource to [`TileMappingSignalState::MappingUnmarked`]
    /// so subsequent consumers fail explicitly instead of hanging.
    pub fn record_tile_mapping_signal(
        &mut self,
        resource_va: u64,
        fence: u64,
        signal_ok: bool,
    ) -> TileMappingSignalState {
        let state = if signal_ok {
            TileMappingSignalState::MappingSignaled(fence)
        } else {
            self.failed_signals_recovered += 1;
            TileMappingSignalState::MappingUnmarked
        };
        self.mapping_states.insert(resource_va, state);
        state
    }

    /// Enforces consumer mapping wait before a texture upload/read on `resource_va`.
    pub fn required_consumer_wait(
        &mut self,
        resource_va: u64,
        completed_fence: u64,
    ) -> ConsumerMappingWait {
        match self.mapping_states.get(&resource_va).copied() {
            Some(TileMappingSignalState::MappingSignaled(fence)) if fence > completed_fence => {
                self.consumer_waits_enforced += 1;
                ConsumerMappingWait::WaitFor(fence)
            }
            Some(TileMappingSignalState::MappingUnmarked) => ConsumerMappingWait::MappingFailed,
            _ => ConsumerMappingWait::Ready,
        }
    }

    pub fn mapping_state(&self, resource_va: u64) -> Option<TileMappingSignalState> {
        self.mapping_states.get(&resource_va).copied()
    }
}

/// Gates copy-queue writes behind graphics/sparse-bind timeline semaphore signals
/// and applies 2-second idle hysteresis ([`crate::vram::SPARSE_UNMAP_IDLE_US`])
/// before issuing `vkQueueBindSparse` unmaps.
#[derive(Debug, Default)]
pub struct SparseCopyTimelineGate {
    /// Latest graphics/sparse-bind timeline value signaled per sparse resource VA.
    resource_bind_timeline: std::collections::HashMap<u64, u64>,
    /// Global latest sparse-bind timeline value.
    latest_bind_timeline: u64,
    /// Pending unmaps waiting for the 2s idle grace window.
    idle_unmaps: crate::vram::SparseIdleUnmapQueue,
}

impl SparseCopyTimelineGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records that `vkQueueBindSparse` (or a graphics queue transition) signaled
    /// `timeline_value` for `resource_va`.
    pub fn record_sparse_bind_signal(&mut self, resource_va: u64, timeline_value: u64) {
        self.idle_unmaps.touch_active(resource_va);
        let entry = self.resource_bind_timeline.entry(resource_va).or_insert(0);
        *entry = (*entry).max(timeline_value);
        self.latest_bind_timeline = self.latest_bind_timeline.max(timeline_value);
    }

    /// Returns the timeline semaphore value the copy queue MUST wait on before
    /// writing to `resource_va`, or `None` if `copy_observed_value` already covers it.
    pub fn required_copy_queue_wait(
        &self,
        resource_va: u64,
        copy_observed_value: u64,
    ) -> Option<u64> {
        let req = self
            .resource_bind_timeline
            .get(&resource_va)
            .copied()
            .unwrap_or(0);
        (req > copy_observed_value).then_some(req)
    }

    /// Builds a `VkSemaphoreSubmitInfo` (`COPY` stage) gating a copy-queue write
    /// behind the sparse-bind timeline semaphore when needed.
    pub fn build_copy_wait_semaphore_info(
        &self,
        timeline_semaphore: vk::Semaphore,
        resource_va: u64,
        copy_observed_value: u64,
    ) -> Option<vk::SemaphoreSubmitInfo<'static>> {
        let value = self.required_copy_queue_wait(resource_va, copy_observed_value)?;
        Some(
            vk::SemaphoreSubmitInfo::default()
                .semaphore(timeline_semaphore)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::COPY),
        )
    }

    /// Schedules an unreferenced sparse resource for unmap after `SPARSE_UNMAP_IDLE_US` (2s).
    pub fn schedule_unmap_idle(&mut self, resource_va: u64, now_us: u64) {
        self.idle_unmaps.mark_idle(resource_va, now_us);
    }

    /// Cancels a pending idle unmap if the resource becomes active again within 2s.
    pub fn cancel_unmap_idle(&mut self, resource_va: u64) -> bool {
        self.idle_unmaps.touch_active(resource_va)
    }

    /// Drains all sparse resources whose 2-second idle hysteresis window has elapsed.
    pub fn drain_due_unmaps(&mut self, now_us: u64) -> Vec<u64> {
        let due = self.idle_unmaps.drain_ready_unmaps(now_us);
        for va in &due {
            self.resource_bind_timeline.remove(va);
        }
        due
    }

    pub fn latest_bind_timeline(&self) -> u64 {
        self.latest_bind_timeline
    }
}

/// Orders queue synchronization around a sparse tile bind submission:
/// when `has_unmaps` is true, in-flight copy-queue and async-compute work must
/// be ordered before `submit_bind` so unmapped tiles are never freed under live
/// transfers; pure fresh maps only mark the sparse bind before submitting.
pub fn order_sparse_tile_submit(
    has_unmaps: bool,
    wait_for_copies: impl FnOnce(),
    order_graphics_after_compute: impl FnOnce(),
    mark_sparse_bind: impl FnOnce(),
    submit_bind: impl FnOnce(),
) {
    if has_unmaps {
        wait_for_copies();
        order_graphics_after_compute();
    } else {
        mark_sparse_bind();
    }
    submit_bind();
}

#[cfg(test)]
mod sparse_copy_timeline_gate_tests {
    use super::*;

    #[test]
    fn copy_queue_waits_on_sparse_bind_timeline_and_honors_2s_unmap_hysteresis() {
        let mut gate = SparseCopyTimelineGate::new();
        gate.record_sparse_bind_signal(0x5000_0000, 42);
        assert_eq!(gate.required_copy_queue_wait(0x5000_0000, 41), Some(42));
        assert_eq!(gate.required_copy_queue_wait(0x5000_0000, 42), None);
        let info = gate
            .build_copy_wait_semaphore_info(vk::Semaphore::null(), 0x5000_0000, 10)
            .expect("must emit wait info");
        assert_eq!(info.value, 42);
        assert_eq!(info.stage_mask, vk::PipelineStageFlags2::COPY);

        gate.schedule_unmap_idle(0x5000_0000, 100);
        assert!(gate.drain_due_unmaps(100 + 1_999_999).is_empty());
        assert_eq!(
            gate.drain_due_unmaps(100 + crate::vram::SPARSE_UNMAP_IDLE_US),
            vec![0x5000_0000]
        );
    }

    #[test]
    fn sparse_tile_submit_orders_copy_and_compute_only_before_unmaps() {
        let run = |has_unmaps| {
            let calls = std::cell::RefCell::new(Vec::new());
            let record = |step| calls.borrow_mut().push(step);
            order_sparse_tile_submit(
                has_unmaps,
                || record("wait_for_copies"),
                || record("order_graphics_after_compute"),
                || record("mark_sparse_bind"),
                || record("submit_bind"),
            );
            calls.into_inner()
        };
        assert_eq!(
            run(true),
            [
                "wait_for_copies",
                "order_graphics_after_compute",
                "submit_bind"
            ]
        );
        assert_eq!(run(false), ["mark_sparse_bind", "submit_bind"]);
    }
}

#[cfg(test)]
mod live_reserved_pool_tests {
    use super::*;

    #[test]
    fn spare_reuse_waits_for_in_flight_work() {
        let mut pool = LiveReservedTexturePool::new(true);
        pool.release_to_spare_pool(0x8000, 10);
        pool.release_to_spare_pool(0x9000, 4);
        assert_eq!(pool.acquire_spare(3), None);
        assert_eq!(pool.acquire_spare(4), Some(0x9000));
        assert_eq!(pool.acquire_spare(9), None);
        assert_eq!(pool.spare_count(), 1);
        assert_eq!(pool.acquire_spare(10), Some(0x8000));
        assert!(
            LiveReservedTexturePool::new(false)
                .acquire_spare(u64::MAX)
                .is_none()
        );
    }

    #[test]
    fn failed_mapping_signal_is_reported_not_treated_as_ready() {
        let mut pool = LiveReservedTexturePool::new(true);
        assert_eq!(
            pool.required_consumer_wait(0x8000, 0),
            ConsumerMappingWait::Ready
        );
        pool.record_tile_mapping_signal(0x8000, 5, false);
        assert_eq!(pool.failed_signals_recovered, 1);
        assert_eq!(
            pool.required_consumer_wait(0x8000, u64::MAX),
            ConsumerMappingWait::MappingFailed
        );
        // A later successful mapping replaces the failure.
        pool.record_tile_mapping_signal(0x8000, 9, true);
        assert_eq!(
            pool.required_consumer_wait(0x8000, 5),
            ConsumerMappingWait::WaitFor(9)
        );
        assert_eq!(
            pool.required_consumer_wait(0x8000, 9),
            ConsumerMappingWait::Ready
        );
        // Returning the texture forgets its mapping; reuse needs a new mapping.
        pool.release_to_spare_pool(0x8000, 9);
        assert_eq!(pool.mapping_state(0x8000), None);
    }
}

impl ComputeRunner {
    /// The private mapping used by authored fixtures.
    pub fn bind_sparse_tiles(
        &self,
        resource_va: u64,
        start_tile: u32,
        tile_count: u32,
        unbind: bool,
    ) -> Result<bool, GpuError> {
        self.bind_sparse_heap_tiles(resource_va, start_tile, tile_count, 0, start_tile, unbind)
    }

    /// Map a straight range of resource tiles to a straight range of heap tiles.
    /// A zero heap address keeps the mapping private to the resource.
    pub fn bind_sparse_heap_tiles(
        &self,
        resource_va: u64,
        start_tile: u32,
        tile_count: u32,
        heap_va: u64,
        heap_start_tile: u32,
        unbind: bool,
    ) -> Result<bool, GpuError> {
        self.bind_sparse_heap_range(
            resource_va,
            start_tile,
            tile_count,
            heap_va,
            heap_start_tile,
            unbind,
            false,
        )
    }

    /// Bind straight RGBA8 tiles, optionally reusing one heap tile for all destinations.
    pub fn bind_sparse_heap_range(
        &self,
        resource_va: u64,
        start_tile: u32,
        tile_count: u32,
        heap_va: u64,
        heap_start_tile: u32,
        unbind: bool,
        reuse_single_tile: bool,
    ) -> Result<bool, GpuError> {
        let keys = |tile| {
            if unbind {
                None
            } else if heap_va == 0 {
                Some(TileKey::Private(resource_va, start_tile + tile))
            } else {
                Some(TileKey::Heap(
                    heap_va,
                    heap_start_tile + if reuse_single_tile { 0 } else { tile },
                ))
            }
        };
        if !unbind
            && heap_va != 0
            && !reuse_single_tile
            && heap_start_tile
                .checked_add(tile_count.saturating_sub(1))
                .is_none()
        {
            return Ok(false);
        }
        self.update_sparse_tiles(resource_va, start_tile, tile_count, |map, _| {
            let heaps = self.sparse_heap_tiles.lock().unwrap();
            Some(
                (0..tile_count)
                    .map(|tile| {
                        keys(tile).map(|key| {
                            let bound = match key {
                                TileKey::Heap(heap, index) => heaps.get(&(heap, index)).cloned(),
                                TileKey::Private(..) => map
                                    .values()
                                    .flat_map(|image| image.tiles.iter().flatten())
                                    .find(|tile| tile.key == key)
                                    .cloned(),
                            };
                            (key, bound)
                        })
                    })
                    .collect(),
            )
        })
    }

    /// Copy mappings, taking a snapshot of the source before updating the destination.
    pub fn copy_sparse_tiles(
        &self,
        dst_va: u64,
        src_va: u64,
        tile_count: u32,
    ) -> Result<bool, GpuError> {
        self.copy_sparse_tile_range(dst_va, 0, src_va, 0, tile_count)
    }

    pub fn copy_sparse_tile_range(
        &self,
        dst_va: u64,
        dst_tile: u32,
        src_va: u64,
        src_tile: u32,
        tile_count: u32,
    ) -> Result<bool, GpuError> {
        let Some(src_end) = src_tile.checked_add(tile_count) else {
            return Ok(false);
        };
        self.update_sparse_tiles(dst_va, dst_tile, tile_count, |map, tiles_per_image| {
            if let Some(source) = map.get(&src_va) {
                Some(
                    source
                        .tiles
                        .get(src_tile as usize..src_end as usize)?
                        .iter()
                        .map(|tile| tile.as_ref().map(|tile| (tile.key, Some(Arc::clone(tile)))))
                        .collect(),
                )
            } else if src_end as usize <= tiles_per_image {
                // Unmapped images may have been retired after their last unbind.
                Some(vec![None; tile_count as usize])
            } else {
                None
            }
        })
    }

    fn update_sparse_tiles(
        &self,
        resource_va: u64,
        start_tile: u32,
        tile_count: u32,
        resolve: impl FnOnce(
            &std::collections::HashMap<u64, LiveSparseImage>,
            usize,
        ) -> Option<Vec<Option<(TileKey, Option<Arc<SparseTile>>)>>>,
    ) -> Result<bool, GpuError> {
        if !self.sparse_aliased_images || tile_count == 0 {
            return Ok(false);
        }
        // Work batched on this thread goes to the queue first.
        self.flush_batch()?;
        let Some(end_tile) = start_tile.checked_add(tile_count) else {
            return Ok(false);
        };
        let mut map = self.sparse_images.lock().unwrap_or_else(|e| e.into_inner());
        let pending_image = if map.contains_key(&resource_va) {
            None
        } else {
            let Some(image) = self.create_sparse_rgba8()? else {
                return Ok(false);
            };
            Some(image)
        };
        let live = map.get(&resource_va).or(pending_image.as_ref()).unwrap();
        if end_tile as usize > live.tiles.len() {
            return Ok(false);
        }
        let Some(resolved) = resolve(&map, live.tiles.len()) else {
            return Ok(false);
        };
        if pending_image.is_some() && resolved.iter().all(Option::is_none) {
            return Ok(false);
        }
        let mut tiles = Vec::with_capacity(tile_count as usize);
        let mut allocated_heap_tiles = std::collections::HashMap::new();
        for entry in resolved {
            let tile = match entry {
                None => None,
                Some((_, Some(tile))) if tile.memory_type == live.memory_type => Some(tile),
                Some((_, Some(_))) => return Ok(false),
                Some((key, None)) => {
                    if let TileKey::Heap(heap, index) = key
                        && let Some(tile) = allocated_heap_tiles.get(&(heap, index))
                    {
                        tiles.push(Some(Arc::clone(tile)));
                        continue;
                    }
                    let memory = unsafe {
                        self.device.allocate_memory_counted(
                            &vk::MemoryAllocateInfo::default()
                                .allocation_size(TILE_BYTES)
                                .memory_type_index(live.memory_type),
                            None,
                        )?
                    };
                    let tile = Arc::new(SparseTile {
                        device: self.device.clone(),
                        memory,
                        memory_type: live.memory_type,
                        key,
                    });
                    if let TileKey::Heap(heap, index) = key {
                        allocated_heap_tiles.insert((heap, index), Arc::clone(&tile));
                    }
                    Some(tile)
                }
            };
            tiles.push(tile);
        }
        let mut binds = Vec::new();
        let mut opaque_memories = Vec::new();
        let mut opaque_start_tile: Option<u32> = None;
        for (index, tile) in (start_tile..end_tile).zip(&tiles) {
            let mem = tile
                .as_ref()
                .map_or(vk::DeviceMemory::null(), |tile| tile.memory);
            if let Some((array_layer, mip_level, offset, extent)) =
                live.mip_layout.resolve_tiled_layered(index)
            {
                binds.push(vk::SparseImageMemoryBind {
                    subresource: vk::ImageSubresource {
                        aspect_mask: live.aspect,
                        mip_level,
                        array_layer,
                    },
                    offset,
                    extent,
                    memory: mem,
                    ..Default::default()
                });
            } else {
                let tail_idx = index.saturating_sub(live.mip_layout.tiled_tile_count);
                opaque_start_tile.get_or_insert(tail_idx);
                opaque_memories.push(mem);
            }
        }
        let images = [vk::SparseImageMemoryBindInfo::default()
            .image(live.image)
            .binds(&binds)];
        let opaque = plan_sparse_opaque_binds(
            live.opaque_tail_offset,
            live.opaque_tail_size,
            live.metadata_region,
            opaque_start_tile.unwrap_or(0),
            &opaque_memories,
            live.metadata_tile.as_ref().map(|t| t.memory),
        );
        let opaque_images = [vk::SparseImageOpaqueMemoryBindInfo::default()
            .image(live.image)
            .binds(&opaque)];
        let info = [if !opaque.is_empty() && binds.is_empty() {
            vk::BindSparseInfo::default().image_opaque_binds(&opaque_images)
        } else if !opaque.is_empty() {
            vk::BindSparseInfo::default()
                .image_binds(&images)
                .image_opaque_binds(&opaque_images)
        } else {
            vk::BindSparseInfo::default().image_binds(&images)
        }];
        if self.is_device_lost() {
            return Err(vk::Result::ERROR_DEVICE_LOST.into());
        }
        let waited = {
            let _queue = self.queue_lock.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let fence = self
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)?;
                let ready = match self
                    .device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                {
                    Ok(ready) => ready,
                    Err(error) => {
                        self.device.destroy_fence(fence, None);
                        return Err(error.into());
                    }
                };
                let waits = [ready];
                let marker = [vk::SubmitInfo::default().signal_semaphores(&waits)];
                // The marker signals after earlier graphics work. The bind
                // waits on it, and the host keeps later consumers behind the
                // queue lock until the bind fence has finished.
                let submitted = self
                    .device
                    .queue_submit(self.queue, &marker, vk::Fence::null());
                if submitted == Err(vk::Result::ERROR_DEVICE_LOST) {
                    self.log_device_fault();
                }
                let outcome = submitted.and_then(|()| {
                    let info = [info[0].wait_semaphores(&waits)];
                    match self.device.queue_bind_sparse(self.queue, &info, fence) {
                        Ok(()) => Ok(self.wait_submitted_fence(self.queue, fence)),
                        Err(error) => {
                            if error == vk::Result::ERROR_DEVICE_LOST {
                                self.log_device_fault();
                            }
                            // A submitted marker still owns the semaphore.
                            let _ = self.drain_queue_idle(self.queue);
                            Err(error)
                        }
                    }
                });
                self.device.destroy_semaphore(ready, None);
                self.device.destroy_fence(fence, None);
                outcome?
            }
        };
        // Here the bind was accepted. `waited` is `Ok` once its fence completed
        // (see `wait_submitted_fence`) and `ERROR_DEVICE_LOST` otherwise. On
        // device loss the binding state is undefined, but Vulkan permits
        // freeing memory, so the replaced tiles are released either way and
        // the error is reported after the bookkeeping matches the request.
        // A failed submit or bind returned above, after draining the queue,
        // without touching the live tiles.
        self.sparse_heap_tiles
            .lock()
            .unwrap()
            .extend(allocated_heap_tiles);
        if let Some(image) = pending_image {
            map.insert(resource_va, image);
        }
        let live = map.get_mut(&resource_va).unwrap();
        for (previous, next) in live.tiles[start_tile as usize..end_tile as usize]
            .iter_mut()
            .zip(&mut tiles)
        {
            std::mem::swap(previous, next);
        }
        let retired = if live.tiles.iter().all(Option::is_none) {
            map.remove(&resource_va)
        } else {
            None
        };
        drop(map);
        drop(retired);
        drop(tiles);
        waited?;
        Ok(true)
    }

    /// Drop heap ownership after all mappings have acquired their own references.
    pub fn release_sparse_heap(&self, heap_va: u64) {
        let map = self.sparse_images.lock().unwrap_or_else(|e| e.into_inner());
        let retired: Vec<_> = self
            .sparse_heap_tiles
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extract_if(|&(address, _), _| address == heap_va)
            .collect();
        drop(map);
        drop(retired);
    }

    /// Retire a sparse image before its guest VA can be reused.
    pub fn release_sparse_resource(&self, resource_va: u64) -> Result<(), GpuError> {
        let mut map = self.sparse_images.lock().unwrap_or_else(|e| e.into_inner());
        if !map.contains_key(&resource_va) {
            return Ok(());
        }
        let queue = self.queue_lock.lock().unwrap_or_else(|e| e.into_inner());
        let idle = unsafe { self.drain_queue_idle(self.queue) };
        let retired = map.remove(&resource_va);
        drop(queue);
        drop(map);
        drop(retired);
        idle.map_err(GpuError::from)
    }

    /// Physical layout of the supported straight, single-mip sparse RGBA8 image.
    pub fn sparse_rgba8_tiling(&self) -> Result<Option<([u32; 3], u32, bool)>, GpuError> {
        if !self.sparse_aliased_images {
            return Ok(None);
        }
        Ok(self.create_sparse_rgba8()?.map(|image| {
            let g = image.granularity;
            (
                [g.width, g.height, g.depth],
                image.tiles.len() as u32,
                image.opaque_tail_offset.is_some(),
            )
        }))
    }

    /// Register a guest color RT or depth-stencil target at `resource_va` using
    /// a custom [`SparseAliasSpec`] so subsequent `bind_sparse_*` calls alias its
    /// tiled mips, multi-tile opaque mip tail, and metadata aspect.
    pub fn register_sparse_render_target(
        &self,
        resource_va: u64,
        spec: SparseAliasSpec,
    ) -> Result<bool, GpuError> {
        if !self.sparse_aliased_images || !spec.supported_shape() {
            return Ok(false);
        }
        let mut map = self.sparse_images.lock().unwrap_or_else(|e| e.into_inner());
        if map.contains_key(&resource_va) {
            return Ok(true);
        }
        let Some(live) = self.create_sparse_aliased_image(&spec)? else {
            return Ok(false);
        };
        map.insert(resource_va, live);
        Ok(true)
    }

    /// Look up the live Vulkan image and sparse tiling metadata for a guest RT VA.
    pub fn sparse_image_info(&self, resource_va: u64) -> Option<SparseImageInfo> {
        self.sparse_images
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&resource_va)
            .map(LiveSparseImage::info)
    }

    fn create_sparse_rgba8(&self) -> Result<Option<LiveSparseImage>, GpuError> {
        self.create_sparse_aliased_image(&SparseAliasSpec::rgba8_256())
    }

    /// Creates a Tier-3 sparse aliased image for guest color RT or depth-stencil aliasing,
    /// supporting multi-tile opaque mip tails and `VK_IMAGE_ASPECT_METADATA_BIT`.
    pub fn create_sparse_aliased_image(
        &self,
        spec: &SparseAliasSpec,
    ) -> Result<Option<LiveSparseImage>, GpuError> {
        if !spec.supported_shape() {
            return Ok(None);
        }
        let mip_levels = spec.mip_levels;
        let ci = vk::ImageCreateInfo::default()
            .flags(
                vk::ImageCreateFlags::SPARSE_BINDING
                    | vk::ImageCreateFlags::SPARSE_RESIDENCY
                    | vk::ImageCreateFlags::SPARSE_ALIASED,
            )
            .image_type(vk::ImageType::TYPE_2D)
            .format(spec.format)
            .extent(vk::Extent3D {
                width: spec.width,
                height: spec.height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(spec.array_layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage);
        let image = match unsafe { self.device.create_image(&ci, None) } {
            Ok(image) => image,
            Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let aspect = if spec
            .usage
            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let extent = vk::Extent3D {
            width: spec.width,
            height: spec.height,
            depth: 1,
        };
        let mut live = LiveSparseImage {
            device: self.device.clone(),
            image,
            format: spec.format,
            granularity: vk::Extent3D::default(),
            opaque_tail_offset: None,
            opaque_tail_size: 0,
            metadata_region: None,
            metadata_tile: None,
            aspect,
            extent,
            mip_levels,
            mip_layout: SparseMipLayout::new_layered(
                extent,
                vk::Extent3D::default(),
                mip_levels,
                spec.array_layers,
                0,
                0,
            ),
            memory_type: 0,
            tiles: Vec::new(),
        };
        let sparse = unsafe { self.device.get_image_sparse_memory_requirements(image) };
        let Some(primary) = sparse
            .iter()
            .find(|r| r.format_properties.aspect_mask.contains(aspect))
        else {
            return Ok(None);
        };
        let g = primary.format_properties.image_granularity;
        if let Some(meta) = sparse.iter().find(|r| {
            r.format_properties
                .aspect_mask
                .contains(vk::ImageAspectFlags::METADATA)
        }) {
            live.metadata_region = Some((meta.image_mip_tail_offset, meta.image_mip_tail_size));
        }
        let has_opaque_tail = primary.image_mip_tail_first_lod < mip_levels;
        if has_opaque_tail {
            if primary.image_mip_tail_size == 0
                || !primary.image_mip_tail_size.is_multiple_of(TILE_BYTES)
                || !primary.image_mip_tail_offset.is_multiple_of(TILE_BYTES)
            {
                return Ok(None);
            }
            live.opaque_tail_offset = Some(primary.image_mip_tail_offset);
            live.opaque_tail_size = primary.image_mip_tail_size;
        }
        if primary.image_mip_tail_first_lod > 0 && (g.depth != 1 || g.width == 0 || g.height == 0) {
            return Ok(None);
        }
        let mip_layout = SparseMipLayout::new_layered(
            extent,
            g,
            mip_levels,
            spec.array_layers,
            primary.image_mip_tail_first_lod,
            live.opaque_tail_size,
        );
        let tiles = mip_layout.total_tiles();
        let req = unsafe { self.device.get_image_memory_requirements(image) };
        if req.alignment != TILE_BYTES
            || live
                .opaque_tail_offset
                .is_some_and(|offset| offset.saturating_add(live.opaque_tail_size) > req.size)
        {
            return Ok(None);
        }
        let props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.pdev)
        };
        let Some(memory_type) = (0..props.memory_type_count).find(|&i| {
            req.memory_type_bits & (1 << i) != 0
                && props.memory_types[i as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        }) else {
            return Ok(None);
        };
        if let Some((_, meta_size)) = live.metadata_region {
            if meta_size > 0 {
                let meta_mem = unsafe {
                    self.device.allocate_memory_counted(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(meta_size.max(TILE_BYTES))
                            .memory_type_index(memory_type),
                        None,
                    )?
                };
                live.metadata_tile = Some(Arc::new(SparseTile {
                    device: self.device.clone(),
                    memory: meta_mem,
                    memory_type,
                    key: TileKey::Private(0, 0),
                }));
            }
        }
        live.granularity = g;
        live.mip_layout = mip_layout;
        live.memory_type = memory_type;
        live.tiles.resize(tiles, None);
        Ok(Some(live))
    }
}

struct AliasResources<'a> {
    runner: &'a ComputeRunner,
    images: [vk::Image; 2],
    target: vk::ImageView,
    tile: vk::DeviceMemory,
}

impl Drop for AliasResources<'_> {
    fn drop(&mut self) {
        self.runner
            .forget_descriptors(&[ash::vk::Handle::as_raw(self.target)]);
        unsafe {
            self.runner.device.destroy_image_view(self.target, None);
            for image in self.images {
                self.runner.device.destroy_image(image, None);
            }
            self.runner.device.free_memory_counted(self.tile, None);
        }
    }
}

impl ComputeRunner {
    /// Bind one shared 64 KiB tile in two sparse color-attachment images,
    /// clear the first alias as a render target, and read through the second.
    pub fn verify_sparse_tile_aliasing(&self) -> Result<(u64, vk::Extent3D), GpuError> {
        let families = unsafe {
            self.instance
                .get_physical_device_queue_family_properties(self.pdev)
        };
        if !self.sparse_aliased_images
            || !families[self.queue_family as usize]
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS)
        {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT.into());
        }
        let extent = vk::Extent3D {
            width: 256,
            height: 256,
            depth: 1,
        };
        let flags = vk::ImageCreateFlags::SPARSE_BINDING
            | vk::ImageCreateFlags::SPARSE_RESIDENCY
            | vk::ImageCreateFlags::SPARSE_ALIASED;
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
        let ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(extent)
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        let mut resources = AliasResources {
            runner: self,
            images: [vk::Image::null(); 2],
            target: vk::ImageView::null(),
            tile: vk::DeviceMemory::null(),
        };
        let dev = &self.device;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let granularity = unsafe {
            let properties = self.instance.get_physical_device_image_format_properties(
                self.pdev,
                ci.format,
                ci.image_type,
                ci.tiling,
                ci.usage,
                ci.flags,
            )?;
            if properties.max_extent.width < extent.width
                || properties.max_extent.height < extent.height
            {
                return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED.into());
            }
            for image in &mut resources.images {
                *image = dev.create_image(&ci, None)?;
            }
            let [first, second] = resources.images;
            let req = dev.get_image_memory_requirements(first);
            let second_req = dev.get_image_memory_requirements(second);
            let sparse = dev.get_image_sparse_memory_requirements(first);
            let other = dev.get_image_sparse_memory_requirements(second);
            let get_granularity = |requirements: &[vk::SparseImageMemoryRequirements]| {
                let [req] = requirements else { return None };
                (req.format_properties.aspect_mask == vk::ImageAspectFlags::COLOR
                    && req.image_mip_tail_first_lod > 0)
                    .then_some(req.format_properties.image_granularity)
            };
            let gran = get_granularity(&sparse).ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
            if req.alignment != TILE_BYTES
                || second_req.alignment != TILE_BYTES
                || get_granularity(&other) != Some(gran)
                || gran.depth != 1
                || gran.width > extent.width
                || gran.height > extent.height
                || u64::from(gran.width) * u64::from(gran.height) * 4 != TILE_BYTES
            {
                return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED.into());
            }
            let memory_type_index =
                self.device_local_type(req.memory_type_bits & second_req.memory_type_bits)?;
            resources.tile = dev.allocate_memory_counted(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(TILE_BYTES)
                    .memory_type_index(memory_type_index),
                None,
            )?;
            let bind = [vk::SparseImageMemoryBind::default()
                .subresource(
                    vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::COLOR),
                )
                .extent(gran)
                .memory(resources.tile)];
            let images = resources.images.map(|image| {
                vk::SparseImageMemoryBindInfo::default()
                    .image(image)
                    .binds(&bind)
            });
            let info = [vk::BindSparseInfo::default().image_binds(&images)];
            let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let result = {
                let _queue = self.queue_lock.lock().unwrap_or_else(|e| e.into_inner());
                dev.queue_bind_sparse(self.queue, &info, fence)
                    .and_then(|()| self.wait_submitted_fence(self.queue, fence))
            };
            dev.destroy_fence(fence, None);
            result?;
            resources.target = dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(first)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(ci.format)
                    .subresource_range(range),
                None,
            )?;
            gran
        };

        let staging = self.alloc_bda_buffer(TILE_BYTES)?;
        let tile_bytes = TILE_BYTES as usize;
        let result = self
            .one_shot(|dev, cmd| unsafe {
                for image in resources.images {
                    let barrier = [vk::ImageMemoryBarrier2::default()
                        .image(image)
                        .subresource_range(range)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(
                            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                        )];
                    dev.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&barrier),
                    );
                }
                let copy = vk::BufferImageCopy::default()
                    .image_extent(granularity)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    );
                let attachments = [vk::RenderingAttachmentInfo::default()
                    .image_view(resources.target)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [1.0, 0.0, 1.0, 1.0],
                        },
                    })];
                dev.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default()
                        .render_area(vk::Rect2D::default().extent(vk::Extent2D {
                            width: granularity.width,
                            height: granularity.height,
                        }))
                        .layer_count(1)
                        .color_attachments(&attachments),
                );
                dev.cmd_end_rendering(cmd);
                let visibility = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&visibility),
                );
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    resources.images[1],
                    vk::ImageLayout::GENERAL,
                    staging.buffer,
                    &[copy],
                );
                let host = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&host),
                );
            })
            .and_then(|()| {
                let bytes = unsafe { staging.as_slice::<u8>(tile_bytes) };
                if !bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|pixel| *pixel == [255, 0, 255, 255])
                {
                    return Err(GpuError::Io(
                        "sparse aliases returned different texels".into(),
                    ));
                }
                Ok((TILE_BYTES, granularity))
            });
        self.free_bda_buffer(staging);
        result
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sparse_shape_rejects_unmappable_layers_and_invalid_mips() {
        let mut spec = super::SparseAliasSpec::rgba8_256();
        assert!(spec.supported_shape());
        spec.mip_levels = 9;
        assert!(spec.supported_shape());
        spec.mip_levels = 10;
        assert!(!spec.supported_shape());
        spec.mip_levels = 1;
        spec.array_layers = 2;
        assert!(spec.supported_shape());
        spec.array_layers = 6; // cubemap
        assert!(spec.supported_shape());
        spec.array_layers = 0;
        assert!(!spec.supported_shape());
        spec.array_layers = 1;
        spec.width = 0;
        assert!(!spec.supported_shape());
    }
    use super::*;

    #[test]
    fn explicit_heap_tiles_and_copied_maps_share_allocation_until_last_unbind() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("SKIPPED sparse aliasing: no Vulkan device");
            return;
        };
        let [a, b, c] = [0x10000, 0x20000, 0x30000];
        if !runner
            .bind_sparse_heap_tiles(a, 0, 1, 0x40000, 11, false)
            .unwrap()
        {
            eprintln!("SKIPPED sparse aliasing: adapter cannot bind RGBA8 tiles");
            return;
        }
        if !runner
            .bind_sparse_heap_tiles(b, 1, 1, 0x40000, 11, false)
            .unwrap()
        {
            eprintln!("SKIPPED offset sparse aliasing: adapter uses a single tile");
            return;
        }
        assert!(runner.copy_sparse_tile_range(c, 0, b, 1, 1).unwrap());
        let invalid_source = runner.sparse_images.lock().unwrap()[&b].tiles.len() as u32;
        assert!(
            !runner
                .copy_sparse_tile_range(c, 0, b, invalid_source, 1)
                .unwrap()
        );
        assert!(runner.bind_sparse_tiles(a, 0, 1, true).unwrap());
        {
            let map = runner.sparse_images.lock().unwrap();
            assert!(!map.contains_key(&a));
            assert!(Arc::ptr_eq(
                map[&b].tiles[1].as_ref().unwrap(),
                map[&c].tiles[0].as_ref().unwrap(),
            ));
        }
        assert!(runner.bind_sparse_tiles(b, 1, 1, true).unwrap());
        assert!(runner.bind_sparse_tiles(c, 0, 1, true).unwrap());
        assert!(runner.sparse_images.lock().unwrap().is_empty());
        let heap = (0x40000, 11);
        let first_memory = runner.sparse_heap_tiles.lock().unwrap()[&heap].memory;
        assert!(
            runner
                .bind_sparse_heap_tiles(a, 0, 1, heap.0, heap.1, false)
                .unwrap()
        );
        assert_eq!(
            runner.sparse_images.lock().unwrap()[&a].tiles[0]
                .as_ref()
                .unwrap()
                .memory,
            first_memory
        );
        runner.release_sparse_heap(heap.0);
        assert!(runner.sparse_heap_tiles.lock().unwrap().is_empty());
        assert!(runner.sparse_images.lock().unwrap()[&a].tiles[0].is_some());
        runner.release_sparse_resource(a).unwrap();
    }

    #[test]
    fn sparse_copy_checks_the_source_layout_not_the_destination_layout() {
        let unavailable = |reason: &str| {
            assert!(
                !crate::context::require_gpu_from_env(),
                "sparse test unavailable: {reason}"
            );
            eprintln!("SKIPPED sparse copy test: {reason}");
        };
        let runner = match ComputeRunner::new() {
            Ok(runner) => runner,
            Err(error) => {
                unavailable(&format!("no Vulkan device: {error}"));
                return;
            }
        };
        let props = unsafe { runner.instance.get_physical_device_properties(runner.pdev) };
        let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) };
        eprintln!("sparse copy test adapter: {}", name.to_string_lossy());
        let (src, dst) = (0x51000, 0x52000);
        let mut spec = SparseAliasSpec::rgba8_256();
        spec.width = 1024;
        spec.height = 1024;
        if !runner.register_sparse_render_target(src, spec).unwrap() {
            unavailable("large sparse image unsupported");
            return;
        }
        if !runner.bind_sparse_tiles(dst, 0, 1, false).unwrap() {
            unavailable("default sparse image unsupported");
            return;
        }
        let (source_count, dest_count) = {
            let map = runner.sparse_images.lock().unwrap();
            (map[&src].tiles.len(), map[&dst].tiles.len())
        };
        if source_count <= dest_count {
            unavailable("adapter did not expose different tile counts");
            return;
        }
        let source_tile = dest_count as u32;
        assert!(
            runner
                .bind_sparse_tiles(src, source_tile, 1, false)
                .unwrap()
        );
        assert!(
            runner
                .copy_sparse_tile_range(dst, 0, src, source_tile, 1)
                .unwrap()
        );
        let original = {
            let map = runner.sparse_images.lock().unwrap();
            let original = Arc::clone(map[&src].tiles[source_tile as usize].as_ref().unwrap());
            assert!(Arc::ptr_eq(&original, map[&dst].tiles[0].as_ref().unwrap()));
            original
        };
        // The same offset is outside the smaller source, even though it is
        // valid in the larger destination. Rejection must preserve its tile.
        assert!(
            !runner
                .copy_sparse_tile_range(src, source_tile, dst, source_tile, 1)
                .unwrap()
        );
        let map = runner.sparse_images.lock().unwrap();
        assert!(Arc::ptr_eq(
            &original,
            map[&src].tiles[source_tile as usize].as_ref().unwrap()
        ));
    }

    #[test]
    fn one_heap_tile_can_back_multiple_destinations_in_a_single_bind() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if !runner
            .bind_sparse_heap_range(0x10000, 0, 2, 0x80000, 7, false, true)
            .unwrap()
        {
            eprintln!("SKIPPED repeated sparse binding: two-tile RGBA8 layout unavailable");
            return;
        }
        let map = runner.sparse_images.lock().unwrap();
        let tiles = &map[&0x10000].tiles;
        assert!(Arc::ptr_eq(
            tiles[0].as_ref().unwrap(),
            tiles[1].as_ref().unwrap()
        ));
        assert_eq!(runner.sparse_heap_tiles.lock().unwrap().len(), 1);
    }

    #[test]
    fn sparse_mapping_rejects_overflow_and_retires_after_last_unbind() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("SKIPPED sparse binding: no Vulkan device");
            return;
        };
        let address = 0x10000;
        assert!(
            !runner
                .bind_sparse_tiles(address, u32::MAX, 2, false)
                .unwrap()
        );
        if !runner.bind_sparse_tiles(address, 0, 2, false).unwrap() {
            eprintln!("SKIPPED sparse binding: adapter cannot bind two straight RGBA8 tiles");
            return;
        }
        assert!(runner.bind_sparse_tiles(address, 1, 1, true).unwrap());
        assert!(runner.bind_sparse_tiles(address, 1, 1, false).unwrap());
        assert!(runner.bind_sparse_tiles(address, 0, 2, true).unwrap());
        assert!(runner.sparse_images.lock().unwrap().is_empty());
        assert!(!runner.bind_sparse_tiles(address, 0, 1, true).unwrap());
    }

    #[test]
    fn multi_tile_mip_tail_and_metadata_plan_binds() {
        use ash::vk::Handle;
        let m0 = vk::DeviceMemory::from_raw(101);
        let m1 = vk::DeviceMemory::from_raw(102);
        let meta = vk::DeviceMemory::from_raw(201);
        let binds = plan_sparse_opaque_binds(
            Some(TILE_BYTES * 2),
            TILE_BYTES * 4,
            Some((TILE_BYTES * 8, TILE_BYTES)),
            1,
            &[m0, m1],
            Some(meta),
        );
        assert_eq!(binds.len(), 3);
        assert_eq!(binds[0].resource_offset, TILE_BYTES * 3);
        assert_eq!(binds[0].memory, m0);
        assert_eq!(binds[1].resource_offset, TILE_BYTES * 4);
        assert_eq!(binds[1].memory, m1);
        assert_eq!(binds[2].resource_offset, TILE_BYTES * 8);
        assert_eq!(binds[2].flags, vk::SparseMemoryBindFlags::METADATA);
        assert_eq!(binds[2].memory, meta);

        let ds = SparseAliasSpec::depth_stencil(vk::Format::D32_SFLOAT, 512, 512);
        assert!(
            ds.usage
                .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        );

        let rt = SparseAliasSpec::color_rt(vk::Format::R16G16B16A16_SFLOAT, 512, 512, 4);
        assert!(rt.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert_eq!(rt.mip_levels, 4);

        // Hybrid tiled mips (LOD 0 = 512x512 -> 16 tiles, LOD 1 = 256x256 -> 4 tiles)
        // + 2-tile opaque mip tail (LODs 2..4).
        let layout = SparseMipLayout::new(
            vk::Extent3D {
                width: 512,
                height: 512,
                depth: 1,
            },
            vk::Extent3D {
                width: 128,
                height: 128,
                depth: 1,
            },
            4,
            2,
            TILE_BYTES * 2,
        );
        assert_eq!(layout.tiled_tile_count, 20);
        assert_eq!(layout.opaque_tail_tile_count, 2);
        assert_eq!(layout.total_tiles(), 22);
        let (lod0, off0, ext0) = layout.resolve_tiled(5).unwrap();
        assert_eq!(
            (lod0, off0.x, off0.y, ext0.width, ext0.height),
            (0, 128, 128, 128, 128)
        );
        let (lod1, off1, ext1) = layout.resolve_tiled(17).unwrap();
        assert_eq!(
            (lod1, off1.x, off1.y, ext1.width, ext1.height),
            (1, 128, 0, 128, 128)
        );
        assert!(layout.resolve_tiled(20).is_none());
    }

    #[test]
    fn sparse_mip_layout_supports_array_layers_and_cubemaps() {
        let cube_spec = SparseAliasSpec::color_array(vk::Format::R8G8B8A8_UNORM, 256, 256, 3, 6);
        assert!(cube_spec.supported_shape());
        assert_eq!(cube_spec.array_layers, 6);

        // 256x256, 6 layers (cubemap), granularity 128x128:
        // LOD 0 = 4 tiles/layer, LOD 1 = 1 tile/layer => 5 tiled tiles/layer * 6 = 30 tiled tiles.
        // Opaque tail = 1 tile/layer * 6 = 6 opaque tail tiles.
        let layout = SparseMipLayout::new_layered(
            vk::Extent3D {
                width: 256,
                height: 256,
                depth: 1,
            },
            vk::Extent3D {
                width: 128,
                height: 128,
                depth: 1,
            },
            3,
            6,
            2,
            TILE_BYTES,
        );
        assert_eq!(layout.per_layer_tiled_tile_count, 5);
        assert_eq!(layout.tiled_tile_count, 30);
        assert_eq!(layout.opaque_tail_tile_count, 6);
        assert_eq!(layout.total_tiles(), 36);

        // Layer 0, LOD 0, tile (1, 0)
        let (layer, lod, off, ext) = layout.resolve_tiled_layered(1).unwrap();
        assert_eq!(
            (layer, lod, off.x, off.y, ext.width, ext.height),
            (0, 0, 128, 0, 128, 128)
        );
        // Layer 3, LOD 1, tile (0, 0) => index = 3 * 5 + 4 = 19
        let (layer, lod, off, ext) = layout.resolve_tiled_layered(19).unwrap();
        assert_eq!(
            (layer, lod, off.x, off.y, ext.width, ext.height),
            (3, 1, 0, 0, 128, 128)
        );
        // Layer 5, LOD 0, tile (1, 1) => index = 5 * 5 + 3 = 28
        let (layer, lod, off, ext) = layout.resolve_tiled_layered(28).unwrap();
        assert_eq!(
            (layer, lod, off.x, off.y, ext.width, ext.height),
            (5, 0, 128, 128, 128, 128)
        );
        // Index 30 falls into opaque mip tail.
        assert!(layout.resolve_tiled_layered(30).is_none());
    }
}
