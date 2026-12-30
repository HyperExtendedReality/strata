//! Deferred Vulkan Synchronization2 (`vkCmdPipelineBarrier2`) barrier coalescer.
//!
//! Batches consecutive UAV/memory, buffer, and image layout barriers into minimal
//! `vkCmdPipelineBarrier2` calls and deduplicates equivalent memory barriers.

use ash::vk;

/// Telemetry counters for barrier coalescing efficiency.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BarrierStats {
    pub requests: u64,
    pub coalesced_uav: u64,
    pub dropped_noop: u64,
    pub flushes: u64,
    /// Provably redundant UAV barriers (resource had no write since prior UAV barrier, Item 13).
    pub redundant_uav: u64,
    pub aliasing_barriers: u64,
    /// Aliasing barriers elided because neither resource is a placed/aliased allocation.
    pub elided_committed_aliasing: u64,
    /// Read-only copy-source layout transitions folded to keep textures in `GENERAL`.
    pub folded_readonly_copy_src: u64,
}

/// Inline 8-element resource ID set that spills to `HashSet<u64>` only for large batches (Item 13).
#[derive(Debug, Default)]
pub struct SmallResourceSet {
    inline: [u64; 8],
    inline_len: usize,
    overflow: Option<strata_shader::fast_hash::HashSet<u64>>,
}

impl SmallResourceSet {
    pub fn insert(&mut self, id: u64) -> bool {
        if let Some(set) = &mut self.overflow {
            return set.insert(id);
        }
        if self.inline[..self.inline_len].contains(&id) {
            return false;
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = id;
            self.inline_len += 1;
            return true;
        }
        let mut set: strata_shader::fast_hash::HashSet<u64> = self.inline.iter().copied().collect();
        let inserted = set.insert(id);
        self.overflow = Some(set);
        inserted
    }

    pub fn contains(&self, id: u64) -> bool {
        if let Some(set) = &self.overflow {
            set.contains(&id)
        } else {
            self.inline[..self.inline_len].contains(&id)
        }
    }

    pub fn clear(&mut self) {
        self.inline_len = 0;
        if let Some(set) = &mut self.overflow {
            set.clear();
        }
    }
}

/// One `vkCmdPipelineBarrier2` worth of barriers, sealed so later barriers
/// are ordered after it.
#[derive(Debug, Default)]
struct SealedBatch {
    memory: Vec<vk::MemoryBarrier2<'static>>,
    buffer: Vec<vk::BufferMemoryBarrier2<'static>>,
    image: Vec<vk::ImageMemoryBarrier2<'static>>,
}

/// Deferred Synchronization2 barrier recorder for a single command buffer.
///
/// Callers must flush before recording any work that the pending barriers
/// protect; everything pushed between flushes is treated as having no
/// intervening work. Barriers in one `vkCmdPipelineBarrier2` are unordered
/// with respect to each other, so an image barrier that overlaps a pending
/// one but cannot be folded into it seals the pending batch, and `flush`
/// emits the batches in order.
#[derive(Debug, Default)]
pub struct BarrierCoalescer {
    sealed: Vec<SealedBatch>,
    memory_barriers: Vec<vk::MemoryBarrier2<'static>>,
    buffer_barriers: Vec<vk::BufferMemoryBarrier2<'static>>,
    image_barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
    /// Resources written since the last UAV or full memory barrier.
    written_resources: SmallResourceSet,
    stats: BarrierStats,
}

const WRITE_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::SHADER_WRITE.as_raw()
        | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::TRANSFER_WRITE.as_raw()
        | vk::AccessFlags2::HOST_WRITE.as_raw()
        | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
);

impl BarrierCoalescer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stats(&self) -> BarrierStats {
        self.stats
    }

    pub fn is_empty(&self) -> bool {
        self.sealed.is_empty()
            && self.memory_barriers.is_empty()
            && self.buffer_barriers.is_empty()
            && self.image_barriers.is_empty()
    }

    /// Deduplicate equivalent scopes without broadening stage/access dependencies.
    pub fn push_memory(
        &mut self,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        self.stats.requests += 1;
        if self.memory_barriers.iter().any(|existing| {
            existing.src_stage_mask == src_stage
                && existing.src_access_mask == src_access
                && existing.dst_stage_mask == dst_stage
                && existing.dst_access_mask == dst_access
        }) {
            self.stats.coalesced_uav += 1;
        } else {
            self.written_resources.clear();
            self.memory_barriers.push(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access),
            );
        }
    }

    /// Convenience helper for a compute/shader UAV barrier.
    pub fn push_uav(&mut self) {
        self.push_memory(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::UNIFORM_READ
                | vk::AccessFlags2::SHADER_WRITE,
        );
    }

    /// Marks `resource_id` as having received a GPU write since the last barrier.
    pub fn mark_written(&mut self, resource_id: u64) {
        self.written_resources.insert(resource_id);
    }

    /// Emits a UAV barrier only if `resource_id` was marked written since the
    /// last memory/UAV barrier; otherwise elides it and increments `redundant_uav`.
    pub fn push_uav_for_resource(&mut self, resource_id: u64) -> bool {
        if !self.written_resources.contains(resource_id) {
            self.stats.requests += 1;
            self.stats.dropped_noop += 1;
            self.stats.redundant_uav += 1;
            return false;
        }
        self.push_uav();
        true
    }

    /// Narrowed compute-to-compute UAV barrier (`COMPUTE_SHADER -> COMPUTE_SHADER`).
    pub fn push_compute_uav(&mut self) {
        self.push_memory(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::UNIFORM_READ
                | vk::AccessFlags2::SHADER_WRITE,
        );
    }

    /// Record a D3D12 aliasing barrier, eliding it on the fast path when
    /// neither resource is placed/aliased (committed textures own dedicated
    /// backing memory and cannot alias another resource).
    /// Returns `true` if a Vulkan memory barrier was queued, `false` if elided.
    pub fn push_aliasing(&mut self, before_placed: bool, after_placed: bool) -> bool {
        if !before_placed && !after_placed {
            self.stats.requests += 1;
            self.stats.dropped_noop += 1;
            self.stats.elided_committed_aliasing += 1;
            return false;
        }
        self.stats.aliasing_barriers += 1;
        self.push_memory(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
        true
    }

    /// Deduplicate equivalent buffer barriers without merging different scopes.
    pub fn push_buffer(&mut self, barrier: vk::BufferMemoryBarrier2<'static>) {
        self.stats.requests += 1;
        if self.buffer_barriers.iter().any(|b| {
            b.buffer == barrier.buffer
                && b.offset == barrier.offset
                && b.size == barrier.size
                && b.src_queue_family_index == barrier.src_queue_family_index
                && b.dst_queue_family_index == barrier.dst_queue_family_index
                && b.src_stage_mask == barrier.src_stage_mask
                && b.src_access_mask == barrier.src_access_mask
                && b.dst_stage_mask == barrier.dst_stage_mask
                && b.dst_access_mask == barrier.dst_access_mask
                && b.p_next.is_null()
                && barrier.p_next.is_null()
        }) {
            self.stats.coalesced_uav += 1;
            return;
        }
        self.buffer_barriers.push(barrier);
    }

    /// Record an image layout transition barrier.
    ///
    /// A barrier is dropped only when it changes no layout, transfers no queue
    /// ownership and orders no write on either side (read-after-read needs no
    /// dependency; write-after-read still needs the execution dependency).
    /// `A -> B` followed by `B -> C` on the identical subresource range folds
    /// into `A -> C` with the union of both scopes, which is equivalent because
    /// no work is recorded between pushes. Any other overlap with a pending
    /// barrier on the same image seals the pending batch to keep the order.
    pub fn push_image(&mut self, barrier: vk::ImageMemoryBarrier2<'static>) {
        self.stats.requests += 1;
        let ownership_transfer = barrier.src_queue_family_index != barrier.dst_queue_family_index;
        if barrier.old_layout == barrier.new_layout
            && !barrier.src_access_mask.intersects(WRITE_ACCESS)
            && !barrier.dst_access_mask.intersects(WRITE_ACCESS)
            && !ownership_transfer
        {
            self.stats.dropped_noop += 1;
            return;
        }
        let last_overlap = self.image_barriers.iter().rposition(|b| {
            b.image == barrier.image
                && ranges_overlap(b.subresource_range, barrier.subresource_range)
        });
        if let Some(index) = last_overlap {
            let prev = &mut self.image_barriers[index];
            let foldable = !ownership_transfer
                && prev.src_queue_family_index == prev.dst_queue_family_index
                && same_subresource_range(prev.subresource_range, barrier.subresource_range)
                && prev.new_layout == barrier.old_layout
                && prev.p_next.is_null()
                && barrier.p_next.is_null();
            let only_overlap = self.image_barriers[..index].iter().all(|b| {
                b.image != barrier.image
                    || !ranges_overlap(b.subresource_range, barrier.subresource_range)
            });
            if foldable && only_overlap {
                let prev = &mut self.image_barriers[index];
                prev.new_layout = barrier.new_layout;
                prev.src_stage_mask |= barrier.src_stage_mask;
                prev.src_access_mask |= barrier.src_access_mask;
                prev.dst_stage_mask |= barrier.dst_stage_mask;
                prev.dst_access_mask |= barrier.dst_access_mask;
                self.stats.coalesced_uav += 1;
                return;
            }
            self.seal();
        }
        self.image_barriers.push(barrier);
    }

    /// Read-only copy-source layout folding: when a shader-read texture is
    /// already in `GENERAL` and an upscaler / frame-gen / readback copy requests
    /// `TRANSFER_SRC_OPTIMAL`, keep the image in `GENERAL` so no bracketing
    /// `GENERAL -> TRANSFER_SRC_OPTIMAL -> GENERAL` barriers are needed.
    ///
    /// - If neither side is a write and there is no queue ownership transfer,
    ///   the transition folds into a complete no-op (`returns false`).
    /// - If a prior write must be made visible to the copy, the layout stays
    ///   `GENERAL` while preserving the Synchronization2 execution/memory barrier.
    pub fn push_readonly_copy_source_image(
        &mut self,
        mut barrier: vk::ImageMemoryBarrier2<'static>,
    ) -> bool {
        let folded = fold_readonly_copy_source_layout(barrier.old_layout, barrier.new_layout);
        if folded != barrier.new_layout {
            barrier.new_layout = folded;
            self.stats.folded_readonly_copy_src += 1;
        }
        let before_dropped = self.stats.dropped_noop;
        self.push_image(barrier);
        self.stats.dropped_noop == before_dropped
    }

    /// Close the pending batch so later barriers are emitted after it.
    fn seal(&mut self) {
        self.sealed.push(SealedBatch {
            memory: std::mem::take(&mut self.memory_barriers),
            buffer: std::mem::take(&mut self.buffer_barriers),
            image: std::mem::take(&mut self.image_barriers),
        });
    }

    /// Returns whether a draw/clear/copy write -> shader read sync must be
    /// preserved across an intervening compute pass.
    #[inline]
    pub const fn should_keep_sync_after_compute(
        prev_wrote: bool,
        compute_intervened: bool,
        next_reads: bool,
    ) -> bool {
        prev_wrote && compute_intervened && next_reads
    }

    /// Number of `vkCmdPipelineBarrier2` calls the next flush will record.
    pub fn pending_batches(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            self.sealed.len() + 1
        }
    }

    /// Flush all queued barriers into `cmd`, one `vkCmdPipelineBarrier2` per
    /// sealed batch in push order (normally a single call).
    pub unsafe fn flush(&mut self, device: &ash::Device, cmd: vk::CommandBuffer) {
        if self.is_empty() {
            return;
        }
        for batch in std::mem::take(&mut self.sealed) {
            let dep = vk::DependencyInfo::default()
                .memory_barriers(&batch.memory)
                .buffer_memory_barriers(&batch.buffer)
                .image_memory_barriers(&batch.image);
            unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
        }
        if !(self.memory_barriers.is_empty()
            && self.buffer_barriers.is_empty()
            && self.image_barriers.is_empty())
        {
            let dep = vk::DependencyInfo::default()
                .memory_barriers(&self.memory_barriers)
                .buffer_memory_barriers(&self.buffer_barriers)
                .image_memory_barriers(&self.image_barriers);
            unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
        }
        self.memory_barriers.clear();
        self.buffer_barriers.clear();
        self.image_barriers.clear();
        self.written_resources.clear();
        self.stats.flushes += 1;
    }

    /// Clear pending barriers without issuing Vulkan commands (for unit tests or reset).
    pub fn take_counts(&mut self) -> (usize, usize, usize) {
        let mut counts = (
            self.memory_barriers.len(),
            self.buffer_barriers.len(),
            self.image_barriers.len(),
        );
        for batch in self.sealed.drain(..) {
            counts.0 += batch.memory.len();
            counts.1 += batch.buffer.len();
            counts.2 += batch.image.len();
        }
        self.memory_barriers.clear();
        self.buffer_barriers.clear();
        self.image_barriers.clear();
        if counts != (0, 0, 0) {
            self.stats.flushes += 1;
        }
        counts
    }

    /// Convenience helper for committed-vs-placed texture aliasing barriers (Item 1.10).
    /// Returns `true` if an aliasing barrier was queued, `false` if elided because both
    /// textures are committed (non-aliased).
    pub fn push_aliasing_for_textures(
        &mut self,
        before_committed: bool,
        after_committed: bool,
    ) -> bool {
        self.push_aliasing(!before_committed, !after_committed)
    }
}

/// Configuration for consecutive resource barrier coalescing (Item 1.1).
///
/// Reads `STRATA_JOIN_BARRIERS` (default on), `STRATA_JOIN_BARRIERS_MORE` /
/// `STRATA_JOIN_BARRIERS_MORE`, `STRATA_JOIN_CLAMP_BARRIERS`,
/// and `STRATA_TARGET_BARRIERS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarrierJoinConfig {
    pub join_barriers: bool,
    pub join_more: bool,
    pub join_clamp: bool,
    pub target_barriers: bool,
}

impl Default for BarrierJoinConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl BarrierJoinConfig {
    pub fn from_env() -> Self {
        Self::from_lookup(|k| crate::envx::var(k).ok())
    }

    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let flag = |primary: &str, fallback: Option<&str>, default: bool| -> bool {
            let val = get(primary).or_else(|| fallback.and_then(|fb| get(fb)));
            match val {
                None => default,
                Some(v) => {
                    let t = v.trim();
                    t != "0" && !t.eq_ignore_ascii_case("false") && !t.eq_ignore_ascii_case("off")
                }
            }
        };
        Self {
            join_barriers: flag("STRATA_JOIN_BARRIERS", Some("STRATA_JOIN_BARRIERS"), true),
            join_more: flag(
                "STRATA_JOIN_BARRIERS_MORE",
                Some("STRATA_JOIN_BARRIERS_MORE"),
                false,
            ),
            join_clamp: flag(
                "STRATA_JOIN_CLAMP_BARRIERS",
                Some("STRATA_JOIN_CLAMP_BARRIERS"),
                false,
            ),
            target_barriers: flag(
                "STRATA_TARGET_BARRIERS",
                Some("STRATA_TARGET_BARRIERS"),
                false,
            ),
        }
    }
}

/// Returns whether `STRATA_JOIN_BARRIERS` is enabled (default `true`, Item 1.1).
pub fn join_barriers_enabled() -> bool {
    BarrierJoinConfig::from_env().join_barriers
}

/// A resource transition entry for consecutive barrier batching without reordering
/// or merging same-resource transitions (Item 1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceTransition {
    pub resource_id: u64,
    pub subresource: u32,
    pub before_state: u32,
    pub after_state: u32,
    pub is_committed: bool,
}

/// Batches consecutive resource barriers without reordering or merging same-resource
/// transitions (Item 1.1). When a second transition touches a resource already present
/// in the current batch, the batch is flushed first to preserve exact ordering.
#[derive(Debug, Default)]
pub struct ConsecutiveBarrierBatcher {
    config: BarrierJoinConfig,
    pending: Vec<ResourceTransition>,
    seen_resources: SmallResourceSet,
    pub batches_flushed: u64,
    pub barriers_batched: u64,
    pub aliasing_elided: u64,
}

impl ConsecutiveBarrierBatcher {
    pub fn new(config: BarrierJoinConfig) -> Self {
        Self {
            config,
            pending: Vec::new(),
            seen_resources: SmallResourceSet::default(),
            batches_flushed: 0,
            barriers_batched: 0,
            aliasing_elided: 0,
        }
    }

    pub fn config(&self) -> BarrierJoinConfig {
        self.config
    }

    /// Push a resource transition. If `join_barriers` is disabled, flushes immediately
    /// as a single-item batch. If the same resource is already in the current batch,
    /// flushes the current batch first so same-resource transitions are never reordered
    /// or merged.
    pub fn push_transition(&mut self, tr: ResourceTransition) -> Option<Vec<ResourceTransition>> {
        if tr.before_state == tr.after_state {
            return None;
        }
        if !self.config.join_barriers {
            self.batches_flushed += 1;
            self.barriers_batched += 1;
            return Some(vec![tr]);
        }
        let flushed = if self.seen_resources.contains(tr.resource_id) {
            self.flush()
        } else {
            None
        };
        self.seen_resources.insert(tr.resource_id);
        self.pending.push(tr);
        self.barriers_batched += 1;
        flushed
    }

    /// Record an aliasing barrier between two resources; skips it when both are committed
    /// textures (Item 1.10).
    pub fn should_emit_aliasing(&mut self, before_committed: bool, after_committed: bool) -> bool {
        if before_committed && after_committed {
            self.aliasing_elided += 1;
            false
        } else {
            true
        }
    }

    /// Flush all pending transitions in submission order.
    pub fn flush(&mut self) -> Option<Vec<ResourceTransition>> {
        if self.pending.is_empty() {
            return None;
        }
        self.seen_resources.clear();
        self.batches_flushed += 1;
        Some(std::mem::take(&mut self.pending))
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

// ============================================================================ Item 1.7: Smart
// Resource Barrier Elision
// ============================================================================

/// Returns `true` when smart resource barrier elision is enabled.
pub fn smart_barriers_enabled() -> bool {
    smart_barriers_enabled_from(|k| crate::envx::var(k).ok())
}

pub fn smart_barriers_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    match get("STRATA_SMART_BARRIERS") {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Tracked state of a resource subresource for smart barrier elision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackedSubresourceState {
    pub state: u32,
    pub dirty_write: bool,
}

/// Tracks per-`(resource_id, subresource)` state during command-buffer recording
/// to elide redundant pipeline barriers and unnecessary layout/access transitions.
#[derive(Debug, Default)]
pub struct SmartBarrierTracker {
    pub enabled: bool,
    states: strata_shader::fast_hash::HashMap<(u64, u32), TrackedSubresourceState>,
    pub elided_count: u64,
    pub emitted_count: u64,
}

impl SmartBarrierTracker {
    pub fn from_env() -> Self {
        Self::new(smart_barriers_enabled())
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            states: strata_shader::fast_hash::HashMap::default(),
            elided_count: 0,
            emitted_count: 0,
        }
    }

    /// Evaluates whether transitioning `(resource_id, subresource)` to `target_state`
    /// (with `is_write` indicating a write/UAV/RT access) requires emitting a barrier.
    /// Returns `true` if a barrier must be emitted, `false` if elided.
    pub fn should_emit_transition(
        &mut self,
        resource_id: u64,
        subresource: u32,
        target_state: u32,
        is_write: bool,
    ) -> bool {
        let key = (resource_id, subresource);
        if !self.enabled {
            self.states.insert(
                key,
                TrackedSubresourceState {
                    state: target_state,
                    dirty_write: is_write,
                },
            );
            self.emitted_count += 1;
            return true;
        }

        if let Some(prev) = self.states.get(&key).copied() {
            // Same state and neither previous nor next is a write -> safe to elide.
            if prev.state == target_state && !prev.dirty_write && !is_write {
                self.elided_count += 1;
                return false;
            }
        }

        self.states.insert(
            key,
            TrackedSubresourceState {
                state: target_state,
                dirty_write: is_write,
            },
        );
        self.emitted_count += 1;
        true
    }

    /// Resets tracked state at command-buffer boundary.
    pub fn reset(&mut self) {
        self.states.clear();
    }
}

/// Whether two subresource ranges share any subresource. `REMAINING` counts
/// are treated as extending to the end of the image.
fn ranges_overlap(a: vk::ImageSubresourceRange, b: vk::ImageSubresourceRange) -> bool {
    fn span(base: u32, count: u32) -> (u64, u64) {
        let end = if count == vk::REMAINING_MIP_LEVELS {
            u64::MAX
        } else {
            u64::from(base) + u64::from(count)
        };
        (u64::from(base), end)
    }
    let overlap = |(a0, a1): (u64, u64), (b0, b1): (u64, u64)| a0 < b1 && b0 < a1;
    same_subresource_range(a, b)
        || a.aspect_mask.intersects(b.aspect_mask)
            && overlap(
                span(a.base_mip_level, a.level_count),
                span(b.base_mip_level, b.level_count),
            )
            && overlap(
                span(a.base_array_layer, a.layer_count),
                span(b.base_array_layer, b.layer_count),
            )
}

fn same_subresource_range(a: vk::ImageSubresourceRange, b: vk::ImageSubresourceRange) -> bool {
    a.aspect_mask == b.aspect_mask
        && a.base_mip_level == b.base_mip_level
        && a.level_count == b.level_count
        && a.base_array_layer == b.base_array_layer
        && a.layer_count == b.layer_count
}

/// Returns `true` if `layout` can be sampled directly as a Vulkan copy/blit
/// source without an extra layout transition.
#[inline]
pub const fn is_readonly_copy_source_compatible(layout: vk::ImageLayout) -> bool {
    matches!(
        layout,
        vk::ImageLayout::GENERAL | vk::ImageLayout::TRANSFER_SRC_OPTIMAL
    )
}

/// Folds `GENERAL -> TRANSFER_SRC_OPTIMAL` back into `GENERAL` so read-only
/// copy consumers (upscaler, frame-gen, readback) avoid bracketing transitions.
#[inline]
pub const fn fold_readonly_copy_source_layout(
    current_layout: vk::ImageLayout,
    requested_layout: vk::ImageLayout,
) -> vk::ImageLayout {
    if matches!(current_layout, vk::ImageLayout::GENERAL)
        && matches!(requested_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
    {
        vk::ImageLayout::GENERAL
    } else {
        requested_layout
    }
}

/// Returns the preferred read-only image layout when copy-source consumers
/// (upscaler, frame-gen, readback) may sample the texture alongside shaders.
#[inline]
pub const fn preferred_readonly_copy_layout(has_copy_src_consumers: bool) -> vk::ImageLayout {
    if has_copy_src_consumers {
        vk::ImageLayout::GENERAL
    } else {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_compute_uav_is_narrow_and_distinct_from_all_commands() {
        let mut c = BarrierCoalescer::new();
        c.push_compute_uav();
        c.push_compute_uav();
        let (mem, _, _) = c.take_counts();
        assert_eq!(mem, 1);
        assert_eq!(c.stats().coalesced_uav, 1);
        c.push_compute_uav();
        assert_eq!(
            c.memory_barriers[0].src_stage_mask,
            vk::PipelineStageFlags2::COMPUTE_SHADER
        );
        assert_eq!(
            c.memory_barriers[0].dst_stage_mask,
            vk::PipelineStageFlags2::COMPUTE_SHADER
        );
        c.push_uav();
        assert_eq!(c.memory_barriers.len(), 2);
    }

    #[test]
    fn push_uav_for_resource_elides_clean_and_clears_on_barrier() {
        let mut c = BarrierCoalescer::new();
        assert!(!c.push_uav_for_resource(0x1000));
        assert_eq!(c.stats().redundant_uav, 1);
        assert_eq!(c.stats().dropped_noop, 1);
        c.mark_written(0x1000);
        assert!(c.push_uav_for_resource(0x1000));
        // The UAV barrier cleared `written_resources`, so repeating elides.
        assert!(!c.push_uav_for_resource(0x1000));
        assert_eq!(c.stats().redundant_uav, 2);
    }

    #[test]
    fn preserves_distinct_memory_scopes() {
        let mut c = BarrierCoalescer::new();
        c.push_uav();
        c.push_memory(
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::VERTEX_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );
        c.push_uav();
        assert_eq!(c.take_counts(), (2, 0, 0));
        assert_eq!(c.stats().coalesced_uav, 1);
    }

    #[test]
    fn coalesces_uav_and_drops_noop_image_barriers() {
        let mut c = BarrierCoalescer::new();
        c.push_uav();
        c.push_uav();
        c.push_uav();

        // No-op read-only transition should be dropped
        c.push_image(
            vk::ImageMemoryBarrier2::default()
                .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_access_mask(vk::AccessFlags2::SHADER_READ)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ),
        );

        // Chained layout transition A -> B -> C should fold to A -> C
        c.push_image(
            vk::ImageMemoryBarrier2::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE),
        );
        c.push_image(
            vk::ImageMemoryBarrier2::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ),
        );

        let (m, b, i) = c.take_counts();
        assert_eq!((m, b, i), (1, 0, 1));
        let st = c.stats();
        assert_eq!(st.requests, 6);
        assert_eq!(st.coalesced_uav, 3);
        assert_eq!(st.dropped_noop, 1);
        assert_eq!(st.flushes, 1);
    }

    fn image_barrier(
        old: vk::ImageLayout,
        new: vk::ImageLayout,
        src: vk::AccessFlags2,
        dst: vk::AccessFlags2,
        mips: (u32, u32),
    ) -> vk::ImageMemoryBarrier2<'static> {
        vk::ImageMemoryBarrier2::default()
            .image(ash::vk::Handle::from_raw(0x1234))
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(src)
            .dst_access_mask(dst)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: mips.0,
                level_count: mips.1,
                base_array_layer: 0,
                layer_count: vk::REMAINING_ARRAY_LAYERS,
            })
    }

    #[test]
    fn same_layout_write_after_read_barrier_is_kept() {
        use vk::{AccessFlags2 as A, ImageLayout as L};
        let mut c = BarrierCoalescer::new();
        c.push_image(image_barrier(
            L::GENERAL,
            L::GENERAL,
            A::SHADER_READ,
            A::SHADER_WRITE,
            (0, 1),
        ));
        assert_eq!(c.take_counts(), (0, 0, 1));
        c.push_image(image_barrier(
            L::GENERAL,
            L::GENERAL,
            A::SHADER_READ,
            A::SHADER_READ,
            (0, 1),
        ));
        assert_eq!(c.take_counts(), (0, 0, 0));
    }

    #[test]
    fn overlapping_unfoldable_image_barriers_are_split_in_order() {
        use vk::{AccessFlags2 as A, ImageLayout as L};
        let mut c = BarrierCoalescer::new();
        // Whole image to TRANSFER_DST, then only mip 0 onward: ranges differ.
        c.push_image(image_barrier(
            L::UNDEFINED,
            L::TRANSFER_DST_OPTIMAL,
            A::NONE,
            A::TRANSFER_WRITE,
            (0, vk::REMAINING_MIP_LEVELS),
        ));
        c.push_image(image_barrier(
            L::TRANSFER_DST_OPTIMAL,
            L::GENERAL,
            A::TRANSFER_WRITE,
            A::SHADER_READ,
            (0, 1),
        ));
        assert_eq!(c.pending_batches(), 2);
        // Disjoint mip on the same image stays in the current batch.
        c.push_image(image_barrier(
            L::UNDEFINED,
            L::GENERAL,
            A::NONE,
            A::SHADER_WRITE,
            (5, 1),
        ));
        assert_eq!(c.pending_batches(), 2);
        // Identical range chained after the split folds into the latest batch.
        c.push_image(image_barrier(
            L::GENERAL,
            L::SHADER_READ_ONLY_OPTIMAL,
            A::SHADER_WRITE,
            A::SHADER_READ,
            (0, 1),
        ));
        assert_eq!(c.pending_batches(), 2);
        assert_eq!(c.take_counts(), (0, 0, 3));
        assert_eq!(c.pending_batches(), 0);
    }

    #[test]
    fn queue_ownership_transfers_are_never_folded_or_dropped() {
        use vk::{AccessFlags2 as A, ImageLayout as L};
        let mut c = BarrierCoalescer::new();
        let mut release = image_barrier(L::GENERAL, L::GENERAL, A::NONE, A::NONE, (0, 1));
        release.src_queue_family_index = 1;
        release.dst_queue_family_index = 0;
        c.push_image(release);
        c.push_image(image_barrier(
            L::GENERAL,
            L::SHADER_READ_ONLY_OPTIMAL,
            A::SHADER_WRITE,
            A::SHADER_READ,
            (0, 1),
        ));
        assert_eq!(c.pending_batches(), 2);
        assert_eq!(c.take_counts(), (0, 0, 2));
    }

    #[test]
    fn committed_texture_aliasing_barrier_fast_path_elides_non_placed() {
        let mut c = BarrierCoalescer::new();
        // Committed -> committed: cannot alias, elided on fast path.
        assert!(!c.push_aliasing(false, false));
        assert_eq!(c.take_counts(), (0, 0, 0));
        assert_eq!(c.stats().elided_committed_aliasing, 1);
        assert_eq!(c.stats().aliasing_barriers, 0);

        // Placed -> committed or placed -> placed: must emit aliasing barrier.
        assert!(c.push_aliasing(true, false));
        assert_eq!(c.take_counts(), (1, 0, 0));
        assert_eq!(c.stats().aliasing_barriers, 1);

        // Texture helper: committed -> committed is elided.
        assert!(!c.push_aliasing_for_textures(true, true));
        assert_eq!(c.stats().elided_committed_aliasing, 2);
    }

    #[test]
    fn consecutive_barrier_batcher_respects_order_and_same_resource_split() {
        let cfg = BarrierJoinConfig::from_lookup(|k| match k {
            "STRATA_JOIN_BARRIERS" => Some("1".into()),
            "STRATA_JOIN_BARRIERS_MORE" => Some("1".into()),
            _ => None,
        });
        assert!(cfg.join_barriers);
        assert!(cfg.join_more);
        assert!(!cfg.join_clamp);

        let mut b = ConsecutiveBarrierBatcher::new(cfg);
        let t1 = ResourceTransition {
            resource_id: 1,
            subresource: 0,
            before_state: 1,
            after_state: 2,
            is_committed: true,
        };
        let t2 = ResourceTransition {
            resource_id: 2,
            subresource: 0,
            before_state: 1,
            after_state: 4,
            is_committed: true,
        };
        let t3 = ResourceTransition {
            resource_id: 1,
            subresource: 0,
            before_state: 2,
            after_state: 8,
            is_committed: true,
        };
        assert!(b.push_transition(t1).is_none());
        assert!(b.push_transition(t2).is_none());
        // Same resource_id=1 flushes [t1, t2] before queueing t3
        let flushed = b.push_transition(t3).expect("must flush prior batch");
        assert_eq!(flushed, vec![t1, t2]);
        let tail = b.flush().expect("must flush tail");
        assert_eq!(tail, vec![t3]);
        assert!(!b.should_emit_aliasing(true, true));
        assert!(b.should_emit_aliasing(true, false));
        assert_eq!(b.aliasing_elided, 1);
    }

    #[test]
    fn readonly_copy_source_layout_folding_avoids_bracketing_barriers() {
        use vk::{AccessFlags2 as A, ImageLayout as L};
        assert!(is_readonly_copy_source_compatible(L::GENERAL));
        assert!(is_readonly_copy_source_compatible(L::TRANSFER_SRC_OPTIMAL));
        assert!(!is_readonly_copy_source_compatible(
            L::COLOR_ATTACHMENT_OPTIMAL
        ));
        assert_eq!(
            fold_readonly_copy_source_layout(L::GENERAL, L::TRANSFER_SRC_OPTIMAL),
            L::GENERAL
        );
        assert_eq!(preferred_readonly_copy_layout(true), L::GENERAL);
        assert_eq!(
            preferred_readonly_copy_layout(false),
            L::SHADER_READ_ONLY_OPTIMAL
        );

        let mut c = BarrierCoalescer::new();
        // Pure read-only copy source in GENERAL -> folded to complete no-op.
        let emitted = c.push_readonly_copy_source_image(image_barrier(
            L::GENERAL,
            L::TRANSFER_SRC_OPTIMAL,
            A::SHADER_READ,
            A::TRANSFER_READ,
            (0, 1),
        ));
        assert!(!emitted);
        assert_eq!(c.stats().folded_readonly_copy_src, 1);
        assert_eq!(c.stats().dropped_noop, 1);
        assert_eq!(c.take_counts(), (0, 0, 0));

        // Prior write in GENERAL -> stays in GENERAL (no layout transition) while keeping barrier.
        let emitted_raw = c.push_readonly_copy_source_image(image_barrier(
            L::GENERAL,
            L::TRANSFER_SRC_OPTIMAL,
            A::SHADER_WRITE,
            A::TRANSFER_READ,
            (0, 1),
        ));
        assert!(emitted_raw);
        assert_eq!(c.stats().folded_readonly_copy_src, 2);
        assert_eq!(c.image_barriers.len(), 1);
        assert_eq!(c.image_barriers[0].new_layout, L::GENERAL);
    }

    #[test]
    fn enhanced_barrier_scope_normalization_enforces_sync_invariants() {
        // SYNC_ALL must stand alone (never OR'd with other sync bits).
        assert_eq!(
            normalize_enhanced_barrier_scope(ENHANCED_SYNC_ALL | 0x4, 0x2),
            (ENHANCED_SYNC_ALL, 0x2)
        );
        // SYNC_NONE is valid with NO_ACCESS or 0.
        assert_eq!(
            normalize_enhanced_barrier_scope(ENHANCED_SYNC_NONE, ENHANCED_ACCESS_NO_ACCESS),
            (ENHANCED_SYNC_NONE, ENHANCED_ACCESS_NO_ACCESS)
        );
        // SYNC_NONE with real access bits widens conservatively to SYNC_ALL.
        assert_eq!(
            normalize_enhanced_barrier_scope(ENHANCED_SYNC_NONE, 0x10),
            (ENHANCED_SYNC_ALL, 0x10)
        );
        // Normal non-empty sync/access passes through unchanged.
        assert_eq!(normalize_enhanced_barrier_scope(0x8, 0x20), (0x8, 0x20));
    }

    #[test]
    fn keep_sync_after_compute_requires_all_three() {
        assert!(BarrierCoalescer::should_keep_sync_after_compute(
            true, true, true
        ));
        assert!(!BarrierCoalescer::should_keep_sync_after_compute(
            true, false, true
        ));
        assert!(!BarrierCoalescer::should_keep_sync_after_compute(
            false, true, true
        ));
        assert!(!BarrierCoalescer::should_keep_sync_after_compute(
            true, true, false
        ));
    }

    #[test]
    fn compute_queue_layout_and_barrier_sanitization_matches_reference() {
        // DIRECT_QUEUE_* (18..=23) maps to COMPUTE_QUEUE_* (24..=29).
        assert_eq!(sanitize_compute_queue_layout(18), 24);
        assert_eq!(sanitize_compute_queue_layout(23), 29);
        assert_eq!(sanitize_compute_queue_layout(26), 26);
        // Video encode (16, 17) and graphics-only layouts map to COMMON.
        assert_eq!(sanitize_compute_queue_layout(16), ENHANCED_LAYOUT_COMMON);
        assert_eq!(sanitize_compute_queue_layout(17), ENHANCED_LAYOUT_COMMON);
        assert_eq!(sanitize_compute_queue_layout(2), ENHANCED_LAYOUT_COMMON); // RENDER_TARGET
        assert_eq!(sanitize_compute_queue_layout(4), ENHANCED_LAYOUT_COMMON); // DEPTH_STENCIL_WRITE
        // Expanding ACCESS_COMMON on non-COMMON layout fills valid accesses & sync.
        let (sync, access, layout) = sanitize_compute_queue_barrier(
            ENHANCED_SYNC_COMPUTE_SHADING,
            ENHANCED_ACCESS_COMMON,
            ENHANCED_LAYOUT_GENERIC_READ,
        );
        assert_eq!(layout, ENHANCED_LAYOUT_GENERIC_READ);
        assert_eq!(
            access,
            ENHANCED_ACCESS_SHADER_RESOURCE | ENHANCED_ACCESS_COPY_SOURCE
        );
        assert_ne!(sync & ENHANCED_SYNC_COPY, 0);
        assert_ne!(sync & ENHANCED_SYNC_COMPUTE_SHADING, 0);
    }
}

/// D3D12 Enhanced Barrier `SYNC_NONE` (no stage synchronization).
pub const ENHANCED_SYNC_NONE: u32 = 0x0;
/// D3D12 Enhanced Barrier `SYNC_ALL` (all pipeline stages; must stand alone).
pub const ENHANCED_SYNC_ALL: u32 = 0x1;
/// D3D12 Enhanced Barrier `SYNC_COMPUTE_SHADING`.
pub const ENHANCED_SYNC_COMPUTE_SHADING: u32 = 0x80;
/// D3D12 Enhanced Barrier `SYNC_ALL_SHADING`.
pub const ENHANCED_SYNC_ALL_SHADING: u32 = 0x1000;
/// D3D12 Enhanced Barrier `SYNC_COPY`.
pub const ENHANCED_SYNC_COPY: u32 = 0x200;
/// D3D12 Enhanced Barrier `SYNC_EXECUTE_INDIRECT`.
pub const ENHANCED_SYNC_EXECUTE_INDIRECT: u32 = 0x800;
/// D3D12 Enhanced Barrier `SYNC_SPLIT`.
pub const ENHANCED_SYNC_SPLIT: u32 = 0x8000_0000;
/// D3D12 Enhanced Barrier `ACCESS_COMMON`.
pub const ENHANCED_ACCESS_COMMON: u32 = 0x0;
/// D3D12 Enhanced Barrier `ACCESS_UNORDERED_ACCESS`.
pub const ENHANCED_ACCESS_UNORDERED_ACCESS: u32 = 0x10;
/// D3D12 Enhanced Barrier `ACCESS_SHADER_RESOURCE`.
pub const ENHANCED_ACCESS_SHADER_RESOURCE: u32 = 0x80;
/// D3D12 Enhanced Barrier `ACCESS_COPY_DEST`.
pub const ENHANCED_ACCESS_COPY_DEST: u32 = 0x400;
/// D3D12 Enhanced Barrier `ACCESS_COPY_SOURCE`.
pub const ENHANCED_ACCESS_COPY_SOURCE: u32 = 0x800;
/// D3D12 Enhanced Barrier `ACCESS_NO_ACCESS`.
pub const ENHANCED_ACCESS_NO_ACCESS: u32 = 0x8000_0000;

/// D3D12 Enhanced Barrier `LAYOUT_UNDEFINED`.
pub const ENHANCED_LAYOUT_UNDEFINED: u32 = u32::MAX;
/// D3D12 Enhanced Barrier `LAYOUT_COMMON`.
pub const ENHANCED_LAYOUT_COMMON: u32 = 0;
/// D3D12 Enhanced Barrier `LAYOUT_GENERIC_READ`.
pub const ENHANCED_LAYOUT_GENERIC_READ: u32 = 1;
/// D3D12 Enhanced Barrier `LAYOUT_UNORDERED_ACCESS`.
pub const ENHANCED_LAYOUT_UNORDERED_ACCESS: u32 = 3;
/// D3D12 Enhanced Barrier `LAYOUT_SHADER_RESOURCE`.
pub const ENHANCED_LAYOUT_SHADER_RESOURCE: u32 = 6;
/// D3D12 Enhanced Barrier `LAYOUT_COPY_SOURCE`.
pub const ENHANCED_LAYOUT_COPY_SOURCE: u32 = 7;
/// D3D12 Enhanced Barrier `LAYOUT_COPY_DEST`.
pub const ENHANCED_LAYOUT_COPY_DEST: u32 = 8;

/// Normalizes invalid Enhanced Barrier `(sync, access)` scopes before Vulkan
/// `synchronization2` translation:
/// - `SYNC_ALL` must stand alone (strip any OR'd extra sync bits).
/// - `SYNC_NONE` is only valid with `ACCESS_NO_ACCESS` (or `0`); otherwise
///   conservatively widen `sync` to `SYNC_ALL`.
pub fn normalize_enhanced_barrier_scope(sync: u32, access: u32) -> (u32, u32) {
    let norm_sync = if (sync & ENHANCED_SYNC_ALL) != 0 {
        ENHANCED_SYNC_ALL
    } else if sync == ENHANCED_SYNC_NONE && access != 0 && access != ENHANCED_ACCESS_NO_ACCESS {
        ENHANCED_SYNC_ALL
    } else {
        sync
    };
    (norm_sync, access)
}

/// Maps an enhanced-barrier `D3D12_BARRIER_LAYOUT` value to a layout valid on an
/// async-compute queue. `DIRECT_QUEUE_*` (`18..=23`) maps to `COMPUTE_QUEUE_*`
/// (`24..=29`); video encode layouts (`16..=17`) and graphics-only layouts map to
/// `LAYOUT_COMMON`.
pub const fn sanitize_compute_queue_layout(layout: u32) -> u32 {
    match layout {
        ENHANCED_LAYOUT_UNDEFINED
        | ENHANCED_LAYOUT_COMMON
        | ENHANCED_LAYOUT_GENERIC_READ
        | ENHANCED_LAYOUT_UNORDERED_ACCESS
        | ENHANCED_LAYOUT_SHADER_RESOURCE
        | ENHANCED_LAYOUT_COPY_SOURCE
        | ENHANCED_LAYOUT_COPY_DEST
        | 24..=29 => layout,
        18..=23 => layout + 6,
        _ => ENHANCED_LAYOUT_COMMON,
    }
}

/// Sanitizes one `(sync, access, layout)` side of an enhanced texture barrier for
/// an async-compute queue so requested waits are never dropped and
/// `ACCESS_COMMON` is never paired with a non-COMMON layout.
pub fn sanitize_compute_queue_barrier(sync: u32, access: u32, layout: u32) -> (u32, u32, u32) {
    let layout = sanitize_compute_queue_layout(layout);
    if layout == ENHANCED_LAYOUT_UNDEFINED {
        return (ENHANCED_SYNC_NONE, ENHANCED_ACCESS_NO_ACCESS, layout);
    }
    const VALID_SYNC: u32 = ENHANCED_SYNC_ALL
        | ENHANCED_SYNC_COMPUTE_SHADING
        | 0x100
        | ENHANCED_SYNC_COPY
        | ENHANCED_SYNC_EXECUTE_INDIRECT
        | ENHANCED_SYNC_ALL_SHADING
        | 0x2000
        | 0x4000
        | 0x8000
        | 0x80_0000
        | 0x100_0000
        | ENHANCED_SYNC_SPLIT;
    let mut norm_sync = if sync == ENHANCED_SYNC_NONE || sync == ENHANCED_SYNC_ALL {
        sync
    } else if (sync & ENHANCED_SYNC_ALL) != 0 {
        ENHANCED_SYNC_ALL
    } else {
        let kept = sync & VALID_SYNC;
        if (sync & !VALID_SYNC) != 0 {
            kept | ENHANCED_SYNC_COMPUTE_SHADING
        } else {
            kept
        }
    };
    if norm_sync == ENHANCED_SYNC_NONE || access == ENHANCED_ACCESS_NO_ACCESS {
        return (norm_sync, ENHANCED_ACCESS_NO_ACCESS, layout);
    }
    let layout_mask = match layout {
        ENHANCED_LAYOUT_GENERIC_READ | 25 => {
            ENHANCED_ACCESS_SHADER_RESOURCE | ENHANCED_ACCESS_COPY_SOURCE
        }
        ENHANCED_LAYOUT_UNORDERED_ACCESS | 26 => ENHANCED_ACCESS_UNORDERED_ACCESS,
        ENHANCED_LAYOUT_SHADER_RESOURCE | 27 => ENHANCED_ACCESS_SHADER_RESOURCE,
        ENHANCED_LAYOUT_COPY_SOURCE | 28 => ENHANCED_ACCESS_COPY_SOURCE,
        ENHANCED_LAYOUT_COPY_DEST | 29 => ENHANCED_ACCESS_COPY_DEST,
        _ => {
            ENHANCED_ACCESS_SHADER_RESOURCE
                | ENHANCED_ACCESS_UNORDERED_ACCESS
                | ENHANCED_ACCESS_COPY_SOURCE
                | ENHANCED_ACCESS_COPY_DEST
        }
    };
    let is_common_layout = matches!(layout, ENHANCED_LAYOUT_COMMON | 24);
    let kept_access = if access == ENHANCED_ACCESS_COMMON && !is_common_layout {
        layout_mask
    } else {
        access & layout_mask
    };
    if kept_access == 0 && !is_common_layout {
        return (ENHANCED_SYNC_NONE, ENHANCED_ACCESS_NO_ACCESS, layout);
    }
    if !matches!(norm_sync, ENHANCED_SYNC_ALL | ENHANCED_SYNC_SPLIT) {
        if (kept_access & (ENHANCED_ACCESS_COPY_SOURCE | ENHANCED_ACCESS_COPY_DEST)) != 0 {
            norm_sync |= ENHANCED_SYNC_COPY;
        }
        let shading = ENHANCED_SYNC_COMPUTE_SHADING | ENHANCED_SYNC_ALL_SHADING | 0x100;
        if ((kept_access & ENHANCED_ACCESS_SHADER_RESOURCE) != 0
            && (norm_sync & (shading | 0x80_0000)) == 0)
            || ((kept_access & ENHANCED_ACCESS_UNORDERED_ACCESS) != 0
                && (norm_sync & (shading | 0x4000 | 0x8000)) == 0)
        {
            norm_sync |= ENHANCED_SYNC_COMPUTE_SHADING;
        }
    }
    (norm_sync, kept_access, layout)
}
