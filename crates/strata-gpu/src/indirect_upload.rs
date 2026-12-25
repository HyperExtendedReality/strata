//! `ExecuteIndirect` command signatures, dedicated Copy/Upload staging ring
//! queue, and persistent `PipelineLibrary` cache.

use std::collections::{HashMap, VecDeque};
use std::path::Path;

// ============================================================================
// ExecuteIndirect Command Signature
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndirectArgKind {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
    VertexBufferView {
        slot: u32,
    },
    IndexBufferView,
    Constant {
        root_param_idx: u32,
        dest_offset_dwords: u32,
        num_dwords: u32,
    },
    ConstantBufferView {
        root_param_idx: u32,
    },
    ShaderResourceView {
        root_param_idx: u32,
    },
    UnorderedAccessView {
        root_param_idx: u32,
    },
}

#[derive(Debug, Clone)]
pub struct CommandSignature {
    pub id: u64,
    pub byte_stride: u32,
    pub args: Vec<IndirectArgKind>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodedIndirectCommand {
    Draw {
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchMesh {
        x: u32,
        y: u32,
        z: u32,
    },
}

impl CommandSignature {
    /// Decode up to `max_count` indirect commands from title argument buffer bytes.
    pub fn decode_buffer(&self, arg_bytes: &[u8], max_count: usize) -> Vec<DecodedIndirectCommand> {
        let stride = self.byte_stride as usize;
        if stride == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for i in 0..max_count {
            let base = i * stride;
            if base + stride > arg_bytes.len() {
                break;
            }
            let slice = &arg_bytes[base..base + stride];
            let mut off = 0usize;
            let read_u32 = |o: &mut usize| -> u32 {
                let v = slice
                    .get(*o..*o + 4)
                    .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                *o += 4;
                v
            };
            for &arg in &self.args {
                match arg {
                    IndirectArgKind::Draw => {
                        out.push(DecodedIndirectCommand::Draw {
                            vertex_count: read_u32(&mut off),
                            instance_count: read_u32(&mut off),
                            start_vertex: read_u32(&mut off),
                            start_instance: read_u32(&mut off),
                        });
                    }
                    IndirectArgKind::DrawIndexed => {
                        out.push(DecodedIndirectCommand::DrawIndexed {
                            index_count: read_u32(&mut off),
                            instance_count: read_u32(&mut off),
                            start_index: read_u32(&mut off),
                            base_vertex: read_u32(&mut off) as i32,
                            start_instance: read_u32(&mut off),
                        });
                    }
                    IndirectArgKind::Dispatch => {
                        out.push(DecodedIndirectCommand::Dispatch {
                            x: read_u32(&mut off),
                            y: read_u32(&mut off),
                            z: read_u32(&mut off),
                        });
                    }
                    IndirectArgKind::DispatchMesh => {
                        out.push(DecodedIndirectCommand::DispatchMesh {
                            x: read_u32(&mut off),
                            y: read_u32(&mut off),
                            z: read_u32(&mut off),
                        });
                    }
                    IndirectArgKind::VertexBufferView { .. } | IndirectArgKind::IndexBufferView => {
                        off += 16
                    }
                    IndirectArgKind::Constant { num_dwords, .. } => {
                        off += (num_dwords as usize) * 4
                    }
                    IndirectArgKind::ConstantBufferView { .. }
                    | IndirectArgKind::ShaderResourceView { .. }
                    | IndirectArgKind::UnorderedAccessView { .. } => off += 8,
                }
            }
        }
        out
    }
}

/// Kind of coalesced indirect draw/dispatch batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndirectBatchKind {
    Draw,
    DrawIndexed,
    Dispatch,
}

/// Coalesced multi-count indirect batch produced by merging consecutive
/// contiguous single-record indirect commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergedIndirectBatch {
    pub kind: IndirectBatchKind,
    pub base_offset: u64,
    pub count: u32,
    pub stride: u32,
}

/// Coalesces consecutive contiguous single-record indirect draws/dispatches
/// into multi-count `vkCmdDraw*Indirect` batches.
pub fn merge_consecutive_indirect(
    cmds: &[(u64, u32, DecodedIndirectCommand)],
) -> Vec<MergedIndirectBatch> {
    let mut out: Vec<MergedIndirectBatch> = Vec::new();
    for &(offset, stride, cmd) in cmds {
        let kind = match cmd {
            DecodedIndirectCommand::Draw { .. } => IndirectBatchKind::Draw,
            DecodedIndirectCommand::DrawIndexed { .. } => IndirectBatchKind::DrawIndexed,
            DecodedIndirectCommand::Dispatch { .. }
            | DecodedIndirectCommand::DispatchMesh { .. } => IndirectBatchKind::Dispatch,
        };
        if let Some(last) = out.last_mut() {
            let expected = last
                .base_offset
                .saturating_add(u64::from(last.count) * u64::from(last.stride));
            if last.kind == kind && last.stride == stride && offset == expected {
                last.count += 1;
                continue;
            }
        }
        out.push(MergedIndirectBatch {
            kind,
            base_offset: offset,
            count: 1,
            stride,
        });
    }
    out
}

/// Tracks untouched CPU upload buffers so intra-list placed-copy fills can be
/// forwarded directly on CPU (`PORT_RT`), eliminating GPU→CPU stalls.
#[derive(Debug, Default)]
pub struct PlacedCopyForwarder {
    untouched_cpu_uploads: std::collections::BTreeSet<u64>,
}

impl PlacedCopyForwarder {
    pub fn mark_cpu_upload(&mut self, va: u64) {
        self.untouched_cpu_uploads.insert(va);
    }

    pub fn mark_gpu_written(&mut self, va: u64) {
        self.untouched_cpu_uploads.remove(&va);
    }

    pub fn can_forward_on_cpu(&self, src_va: u64) -> bool {
        self.untouched_cpu_uploads.contains(&src_va)
    }

    /// Computes groupshared-equivalent prefix-sum clamped indirect draw counts.
    pub fn prefix_sum_indirect_clamp(counts: &[u32], max_draws: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(counts.len());
        let mut acc = 0u32;
        for &c in counts {
            let rem = max_draws.saturating_sub(acc);
            let clamped = c.min(rem);
            out.push(clamped);
            acc = acc.saturating_add(clamped);
        }
        out
    }
}

/// 32-shard birth-fence tracker (`image_fence`) ensuring descriptor publication
/// waits on an image's birth fence without a global lock.
pub struct ImagePublicationFence {
    shards: [std::sync::Mutex<HashMap<u64, u64>>; 32],
}

impl Default for ImagePublicationFence {
    fn default() -> Self {
        Self::new()
    }
}

impl ImagePublicationFence {
    pub fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| std::sync::Mutex::new(HashMap::new())),
        }
    }

    #[inline]
    fn shard_idx(image_va: u64) -> usize {
        ((image_va >> 12) as usize) & 31
    }

    pub fn record_birth(&self, image_va: u64, fence: u64) {
        self.shards[Self::shard_idx(image_va)]
            .lock()
            .unwrap()
            .insert(image_va, fence);
    }

    pub fn birth_fence(&self, image_va: u64) -> u64 {
        self.shards[Self::shard_idx(image_va)]
            .lock()
            .unwrap()
            .get(&image_va)
            .copied()
            .unwrap_or(0)
    }

    pub fn is_published(&self, image_va: u64, completed_fence: u64) -> bool {
        completed_fence >= self.birth_fence(image_va)
    }

    pub fn retire(&self, image_va: u64) {
        self.shards[Self::shard_idx(image_va)]
            .lock()
            .unwrap()
            .remove(&image_va);
    }
}

// ============================================================================
// Dedicated Copy / Upload Queue & Staging Ring
// ============================================================================

#[derive(Debug, Clone)]
pub struct UploadJob {
    pub dst_va: u64,
    pub data: Vec<u8>,
    pub fence_value: u64,
}

#[derive(Debug, Default)]
pub struct UploadQueue {
    next_fence: u64,
    pub completed_fence: u64,
    pending: VecDeque<UploadJob>,
    pub total_bytes_uploaded: u64,
}

impl UploadQueue {
    pub fn enqueue_copy(&mut self, dst_va: u64, data: Vec<u8>) -> u64 {
        self.next_fence += 1;
        let fence = self.next_fence;
        self.pending.push_back(UploadJob {
            dst_va,
            data,
            fence_value: fence,
        });
        fence
    }

    /// Execute queued host-to-UMA/BDA copies and advance `completed_fence`.
    pub fn flush(&mut self, mut sink: impl FnMut(u64, &[u8])) -> u64 {
        while let Some(job) = self.pending.pop_front() {
            self.total_bytes_uploaded += job.data.len() as u64;
            sink(job.dst_va, &job.data);
            self.completed_fence = job.fence_value;
        }
        self.completed_fence
    }
}

// ============================================================================
// Persistent Pipeline Library Cache (`ID3D12PipelineLibrary`)
// ============================================================================

const LIB_MAGIC: &[u8; 4] = b"SPLB";

#[derive(Debug, Clone, Default)]
pub struct PipelineLibrary {
    entries: HashMap<String, Vec<u8>>,
}

impl PipelineLibrary {
    pub fn store(&mut self, name: impl Into<String>, blob: Vec<u8>) {
        self.entries.insert(name.into(), blob);
    }

    pub fn load(&self, name: &str) -> Option<&[u8]> {
        self.entries.get(name).map(Vec::as_slice)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(LIB_MAGIC);
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (name, blob) in &self.entries {
            let nb = name.as_bytes();
            out.extend_from_slice(&(nb.len() as u32).to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            out.extend_from_slice(blob);
        }
        out
    }

    pub fn deserialize(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 8 || &bytes[0..4] != LIB_MAGIC {
            return None;
        }
        let count = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
        // Every entry contains at least two length fields. Bound allocation by
        // the input before trusting the guest-controlled count.
        if count > (bytes.len() - 8) / 8 {
            return None;
        }
        let mut cur = 8usize;
        let mut entries = HashMap::with_capacity(count);
        for _ in 0..count {
            let nlen =
                u32::from_le_bytes(bytes.get(cur..cur.checked_add(4)?)?.try_into().ok()?) as usize;
            cur += 4;
            let name = std::str::from_utf8(bytes.get(cur..cur.checked_add(nlen)?)?)
                .ok()?
                .to_string();
            cur += nlen;
            let blen =
                u32::from_le_bytes(bytes.get(cur..cur.checked_add(4)?)?.try_into().ok()?) as usize;
            cur += 4;
            let blob = bytes.get(cur..cur.checked_add(blen)?)?.to_vec();
            cur += blen;
            if entries.insert(name, blob).is_some() {
                return None;
            }
        }
        (cur == bytes.len()).then_some(Self { entries })
    }

    pub fn save_atomic(&self, path: &Path) -> std::io::Result<()> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, self.serialize())?;
        std::fs::rename(tmp, path)
    }
}

/// Maximum mesh-shader indirect dispatch dimension per axis (Item 24).
pub const INDIRECT_MESH_DIM_MAX: u32 = 65_535;

/// Task/Amplification-stage indirect mesh launch clamping & work-budget debit (Item 24).
///
/// Mirrors the tiny `VK_EXT_mesh_shader` task shader that reads a 3-word indirect record
/// `(x, y, z)` on GPU, normalizes `(X, 0, 0) -> (X, 1, 1)`, clamps each axis to `65_535`,
/// and debits the total group count against `remaining_budget`—eliminating pre-draw
/// compute clamp passes and full-GPU barrier drains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectMeshLaunchResult {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub groups_launched: u64,
    pub remaining_budget: u64,
}

pub fn clamp_and_debit_mesh_launch(
    raw_x: u32,
    raw_y: u32,
    raw_z: u32,
    remaining_budget: u64,
) -> IndirectMeshLaunchResult {
    if raw_x == 0 || remaining_budget == 0 {
        return IndirectMeshLaunchResult {
            x: 0,
            y: 0,
            z: 0,
            groups_launched: 0,
            remaining_budget,
        };
    }
    let (norm_y, norm_z) = if raw_y == 0 && raw_z == 0 {
        (1, 1)
    } else {
        (raw_y, raw_z)
    };
    if norm_y == 0 || norm_z == 0 {
        return IndirectMeshLaunchResult {
            x: 0,
            y: 0,
            z: 0,
            groups_launched: 0,
            remaining_budget,
        };
    }
    let y = norm_y.min(INDIRECT_MESH_DIM_MAX);
    let z = norm_z.min(INDIRECT_MESH_DIM_MAX);
    let plane = (y as u64) * (z as u64);
    let max_x_for_budget = (remaining_budget / plane).min(INDIRECT_MESH_DIM_MAX as u64) as u32;
    let x = raw_x.min(INDIRECT_MESH_DIM_MAX).min(max_x_for_budget);
    let groups_launched = (x as u64) * plane;
    IndirectMeshLaunchResult {
        x,
        y: if x == 0 { 0 } else { y },
        z: if x == 0 { 0 } else { z },
        groups_launched,
        remaining_budget: remaining_budget.saturating_sub(groups_launched),
    }
}

/// Validates that `count` indirect records of `stride` bytes starting at
/// `offset` fit inside the original `buffer_bytes` using checked 64-bit math (no
/// 32-bit scratch truncation).
#[inline]
pub fn validate_indirect_record_bounds(
    buffer_bytes: u64,
    offset: u64,
    stride: u64,
    count: u32,
) -> bool {
    if count == 0 {
        return true;
    }
    if stride == 0 {
        return false;
    }
    u64::from(count)
        .checked_mul(stride)
        .and_then(|span| offset.checked_add(span))
        .is_some_and(|end| end <= buffer_bytes)
}

/// Splits an oversized 1D indirect dispatch (`groups_x > max_per_part`, e.g. `> 65,535`
/// on TrailMap/InScattering passes) into `(base_group_x, count_x)` parts.
pub fn split_oversized_dispatch_1d(groups_x: u32, max_per_part: u32) -> Vec<(u32, u32)> {
    let limit = max_per_part.max(1);
    let mut out = Vec::new();
    let mut base = 0u32;
    let mut rem = groups_x;
    while rem > 0 {
        let take = rem.min(limit);
        out.push((base, take));
        base = base.saturating_add(take);
        rem -= take;
    }
    out
}

/// Batched indirect clamp planner (Item 25): groups up to `max_batch` (64..=1024)
/// single-record non-mesh indirect draws/dispatches into a single prefix-sum clamp
/// dispatch + single barrier.
#[derive(Debug, Clone)]
pub struct BatchedIndirectClampPlanner {
    max_batch: usize,
    pending_records: Vec<(u64, u32)>,
}

impl BatchedIndirectClampPlanner {
    pub fn new(max_batch: usize) -> Self {
        Self {
            max_batch: max_batch.clamp(64, 1024),
            pending_records: Vec::new(),
        }
    }

    pub fn push(&mut self, arg_va: u64, stride: u32) -> Option<Vec<(u64, u32)>> {
        self.pending_records.push((arg_va, stride));
        if self.pending_records.len() >= self.max_batch {
            Some(self.flush())
        } else {
            None
        }
    }

    pub fn flush(&mut self) -> Vec<(u64, u32)> {
        std::mem::take(&mut self.pending_records)
    }

    pub fn pending_len(&self) -> usize {
        self.pending_records.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_signature_decodes_indirect_dispatches() {
        let sig = CommandSignature {
            id: 1,
            byte_stride: 12,
            args: vec![IndirectArgKind::Dispatch],
        };
        let mut buf = Vec::new();
        for w in [8u32, 4, 2, 16, 1, 1] {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        let cmds = sig.decode_buffer(&buf, 4);
        assert_eq!(
            cmds,
            vec![
                DecodedIndirectCommand::Dispatch { x: 8, y: 4, z: 2 },
                DecodedIndirectCommand::Dispatch { x: 16, y: 1, z: 1 },
            ]
        );
    }

    #[test]
    fn pipeline_library_serializes_and_roundtrips() {
        let mut lib = PipelineLibrary::default();
        lib.store("pso_main", vec![1, 2, 3, 4]);
        let bytes = lib.serialize();
        let loaded = PipelineLibrary::deserialize(&bytes).unwrap();
        assert_eq!(loaded.load("pso_main"), Some(&[1, 2, 3, 4][..]));
    }

    #[test]
    fn pipeline_library_rejects_malformed_data_without_large_allocation() {
        let mut huge_count = b"SPLB".to_vec();
        huge_count.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(PipelineLibrary::deserialize(&huge_count).is_none());

        let mut lib = PipelineLibrary::default();
        lib.store("test", vec![1, 2, 3]);
        let bytes = lib.serialize();
        for len in 0..bytes.len() {
            assert!(PipelineLibrary::deserialize(&bytes[..len]).is_none());
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(PipelineLibrary::deserialize(&trailing).is_none());
        let mut duplicate = b"SPLB".to_vec();
        duplicate.extend_from_slice(&2u32.to_le_bytes());
        duplicate.extend_from_slice(&bytes[8..]);
        duplicate.extend_from_slice(&bytes[8..]);
        assert!(PipelineLibrary::deserialize(&duplicate).is_none());
    }

    #[test]
    fn indirect_merge_fill_forwarder_and_image_publication_fence() {
        let cmds = vec![
            (
                0x1000,
                16,
                DecodedIndirectCommand::Draw {
                    vertex_count: 3,
                    instance_count: 1,
                    start_vertex: 0,
                    start_instance: 0,
                },
            ),
            (
                0x1010,
                16,
                DecodedIndirectCommand::Draw {
                    vertex_count: 6,
                    instance_count: 1,
                    start_vertex: 0,
                    start_instance: 0,
                },
            ),
            (
                0x2000,
                12,
                DecodedIndirectCommand::Dispatch { x: 1, y: 1, z: 1 },
            ),
        ];
        let merged = merge_consecutive_indirect(&cmds);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].kind, IndirectBatchKind::Draw);
        assert_eq!(merged[0].count, 2);
        assert_eq!(merged[1].kind, IndirectBatchKind::Dispatch);

        let mut fwd = PlacedCopyForwarder::default();
        fwd.mark_cpu_upload(0x4000);
        assert!(fwd.can_forward_on_cpu(0x4000));
        fwd.mark_gpu_written(0x4000);
        assert!(!fwd.can_forward_on_cpu(0x4000));

        let fence = ImagePublicationFence::default();
        fence.record_birth(0x8000, 10);
        assert!(!fence.is_published(0x8000, 9));
        assert!(fence.is_published(0x8000, 10));
        fence.retire(0x8000);
        assert_eq!(fence.birth_fence(0x8000), 0);
    }

    #[test]
    fn task_stage_mesh_launch_normalizes_clamps_and_debits_budget() {
        // (X, 0, 0) -> (X, 1, 1)
        let r1 = clamp_and_debit_mesh_launch(100, 0, 0, 500);
        assert_eq!((r1.x, r1.y, r1.z), (100, 1, 1));
        assert_eq!(r1.groups_launched, 100);
        assert_eq!(r1.remaining_budget, 400);

        // Clamp > 65535 and debit against remaining budget
        let r2 = clamp_and_debit_mesh_launch(100_000, 2, 1, 200);
        assert_eq!((r2.x, r2.y, r2.z), (100, 2, 1));
        assert_eq!(r2.groups_launched, 200);
        assert_eq!(r2.remaining_budget, 0);

        // Zero budget yields empty launch
        let r3 = clamp_and_debit_mesh_launch(16, 1, 1, 0);
        assert_eq!(r3.groups_launched, 0);
        assert_eq!((r3.x, r3.y, r3.z), (0, 0, 0));
    }

    #[test]
    fn batched_indirect_clamp_planner_flushes_at_cap() {
        let mut planner = BatchedIndirectClampPlanner::new(64);
        for i in 0..63u64 {
            assert!(planner.push(0x1000 + i * 16, 16).is_none());
        }
        assert_eq!(planner.pending_len(), 63);
        let batch = planner.push(0x1000 + 63 * 16, 16).unwrap();
        assert_eq!(batch.len(), 64);
        assert_eq!(planner.pending_len(), 0);
    }

    #[test]
    fn indirect_count_guard_zeroes_bogus_dispatch_and_draw_counts() {
        let mut guard = IndirectCountGuard::default();
        // Normal dispatch passes through untouched.
        let ok = guard.guard_command(DecodedIndirectCommand::Dispatch {
            x: 240,
            y: 135,
            z: 1,
        });
        assert_eq!(
            ok,
            DecodedIndirectCommand::Dispatch {
                x: 240,
                y: 135,
                z: 1
            }
        );
        assert_eq!(guard.clamped_count(), 0);

        // Bogus float-bits (1.0f = 0x3F80_0000 = 1,065,353,216 groups) is zeroed to prevent TDR.
        let bad = guard.guard_command(DecodedIndirectCommand::Dispatch {
            x: 0x3F80_0000,
            y: 1,
            z: 1,
        });
        assert_eq!(bad, DecodedIndirectCommand::Dispatch { x: 0, y: 0, z: 0 });
        assert_eq!(guard.clamped_count(), 1);

        // Bogus draw vertex count is also zeroed.
        let bad_draw = guard.guard_command(DecodedIndirectCommand::Draw {
            vertex_count: 0x4000_0000,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        });
        assert_eq!(
            bad_draw,
            DecodedIndirectCommand::Draw {
                vertex_count: 0,
                instance_count: 0,
                start_vertex: 0,
                start_instance: 0,
            }
        );
        assert_eq!(guard.clamped_count(), 2);
    }
}

/// Anti-TDR guard for `ExecuteIndirect` arguments: zeroes out-of-range dispatch
/// group counts or draw vertex/instance counts (e.g., corrupted float bits in
/// GPU-written indirect buffers) before submission.
#[derive(Debug, Clone)]
pub struct IndirectCountGuard {
    pub enabled: bool,
    pub dispatch_only: bool,
    pub max_dispatch_groups: u64,
    pub max_vertices: u32,
    pub max_instances: u32,
    clamped_count: u64,
}

impl Default for IndirectCountGuard {
    fn default() -> Self {
        Self {
            enabled: true,
            dispatch_only: false,
            max_dispatch_groups: 4 * 1024 * 1024, // 4 Mi groups
            max_vertices: 64 * 1024 * 1024,
            max_instances: 1024 * 1024,
            clamped_count: 0,
        }
    }
}

impl IndirectCountGuard {
    /// Builds a guard configured from `STRATA_INDIRECT_GUARD` (`0` disables, `dispatch` checks
    /// only dispatches) and `STRATA_INDIRECT_MAX_GROUPS`.
    pub fn from_env() -> Self {
        let mut g = Self::default();
        if let Ok(val) = crate::envx::var("STRATA_INDIRECT_GUARD") {
            match val.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "off" => g.enabled = false,
                "dispatch" => g.dispatch_only = true,
                _ => {}
            }
        }
        if let Ok(max) = crate::envx::var("STRATA_INDIRECT_MAX_GROUPS")
            && let Ok(parsed) = max.trim().parse::<u64>()
            && parsed > 0
        {
            g.max_dispatch_groups = parsed;
        }
        g
    }

    pub fn clamped_count(&self) -> u64 {
        self.clamped_count
    }

    /// Validates a decoded indirect command, zeroing counts that exceed safe anti-TDR caps.
    pub fn guard_command(&mut self, cmd: DecodedIndirectCommand) -> DecodedIndirectCommand {
        if !self.enabled {
            return cmd;
        }
        match cmd {
            DecodedIndirectCommand::Dispatch { x, y, z } => {
                let total = (x as u64).saturating_mul(y as u64).saturating_mul(z as u64);
                if total > self.max_dispatch_groups {
                    self.clamped_count += 1;
                    DecodedIndirectCommand::Dispatch { x: 0, y: 0, z: 0 }
                } else {
                    cmd
                }
            }
            DecodedIndirectCommand::Draw {
                vertex_count,
                instance_count,
                ..
            } if !self.dispatch_only => {
                if vertex_count > self.max_vertices || instance_count > self.max_instances {
                    self.clamped_count += 1;
                    DecodedIndirectCommand::Draw {
                        vertex_count: 0,
                        instance_count: 0,
                        start_vertex: 0,
                        start_instance: 0,
                    }
                } else {
                    cmd
                }
            }
            DecodedIndirectCommand::DrawIndexed {
                index_count,
                instance_count,
                ..
            } if !self.dispatch_only => {
                if index_count > self.max_vertices || instance_count > self.max_instances {
                    self.clamped_count += 1;
                    DecodedIndirectCommand::DrawIndexed {
                        index_count: 0,
                        instance_count: 0,
                        start_index: 0,
                        base_vertex: 0,
                        start_instance: 0,
                    }
                } else {
                    cmd
                }
            }
            _ => cmd,
        }
    }
}

impl CommandSignature {
    /// Decode up to `max_count` indirect commands and clamp any out-of-range counts via `guard`.
    pub fn decode_buffer_guarded(
        &self,
        arg_bytes: &[u8],
        max_count: usize,
        guard: &mut IndirectCountGuard,
    ) -> Vec<DecodedIndirectCommand> {
        self.decode_buffer(arg_bytes, max_count)
            .into_iter()
            .map(|cmd| guard.guard_command(cmd))
            .collect()
    }
}

// ============================================================================
// G2: GPU Indirect Draw/Dispatch Argument Guard Shader & Split-Chain Guarding
// ============================================================================

/// Push-constant / UBO descriptor for the GPU indirect argument guard compute shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IndirectGuardShaderParams {
    pub arg_buffer_va: u64,
    pub count_buffer_va: u64,
    pub max_commands: u32,
    pub byte_stride: u32,
    pub max_vertices_or_indices: u32,
    pub max_instances: u32,
    pub max_dispatch_dim: u32,
    pub kind_flags: u32,
}

/// A single guarded segment in a split-chain indirect execution plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitChainSegment {
    pub segment_index: u32,
    pub byte_offset: u64,
    pub command_count: u32,
    pub guard_workgroups: u32,
}

/// Splits large indirect draw/dispatch chains into bounded guarded segments so
/// GPU-side argument clamping stays within workgroup and TDR limits.
#[derive(Debug, Clone, Copy)]
pub struct SplitChainGuard {
    pub max_commands_per_segment: u32,
    pub threads_per_group: u32,
}

impl Default for SplitChainGuard {
    fn default() -> Self {
        Self {
            max_commands_per_segment: 4096,
            threads_per_group: 64,
        }
    }
}

impl SplitChainGuard {
    /// Plan guarded segments for `total_commands` starting at `base_offset` with `byte_stride`.
    pub fn plan_segments(
        &self,
        base_offset: u64,
        total_commands: u32,
        byte_stride: u32,
    ) -> Vec<SplitChainSegment> {
        if total_commands == 0 || byte_stride == 0 {
            return Vec::new();
        }
        let seg_cap = self.max_commands_per_segment.max(1);
        let tpg = self.threads_per_group.max(1);
        let mut out = Vec::new();
        let mut remaining = total_commands;
        let mut offset = base_offset;
        let mut idx = 0u32;
        while remaining > 0 {
            let count = remaining.min(seg_cap);
            out.push(SplitChainSegment {
                segment_index: idx,
                byte_offset: offset,
                command_count: count,
                guard_workgroups: count.div_ceil(tpg),
            });
            remaining -= count;
            offset = offset.saturating_add(u64::from(count) * u64::from(byte_stride));
            idx += 1;
        }
        out
    }

    /// Reference CPU simulation of the GPU indirect argument guard shader:
    /// validates and zeroes malformed draw/draw-indexed/dispatch arguments in-place.
    pub fn clamp_raw_indirect_buffer(
        args: &mut [u8],
        stride: usize,
        kind: IndirectBatchKind,
        max_verts_or_indices: u32,
        max_instances: u32,
        max_dispatch_dim: u32,
    ) -> u32 {
        if stride == 0 {
            return 0;
        }
        let mut zeroed = 0u32;
        for chunk in args.chunks_exact_mut(stride) {
            match kind {
                IndirectBatchKind::Draw if chunk.len() >= 16 => {
                    let verts = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
                    let insts = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
                    if verts > max_verts_or_indices || insts > max_instances {
                        chunk[0..16].fill(0);
                        zeroed += 1;
                    }
                }
                IndirectBatchKind::DrawIndexed if chunk.len() >= 20 => {
                    let indices = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
                    let insts = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
                    if indices > max_verts_or_indices || insts > max_instances {
                        chunk[0..20].fill(0);
                        zeroed += 1;
                    }
                }
                IndirectBatchKind::Dispatch if chunk.len() >= 12 => {
                    let x = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
                    let y = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
                    let z = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
                    if x > max_dispatch_dim || y > max_dispatch_dim || z > max_dispatch_dim {
                        chunk[0..12].fill(0);
                        zeroed += 1;
                    }
                }
                _ => {}
            }
        }
        zeroed
    }
}

// ============================================================================
// G13: Wine/Proton Null-Blob Empty Pipeline Library Fix
// ============================================================================

/// Action to take when creating a pipeline library from a possibly empty/null blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineLibraryBlobAction<'a> {
    /// Pass the non-empty blob bytes to `CreatePipelineLibrary` / `vkCreatePipelineCache`.
    UseBlob(&'a [u8]),
    /// Under Wine/Proton, passing a null/empty blob can fail; create an empty
    /// library without passing a null pointer or skip the blob load cleanly.
    CreateEmptyWithoutBlob,
}

/// Sanitizes a pipeline library blob before passing it to the host driver,
/// preventing Wine/Proton null-blob empty pipeline library failures.
pub fn sanitize_pipeline_library_blob(blob: Option<&[u8]>) -> PipelineLibraryBlobAction<'_> {
    match blob {
        Some(bytes) if !bytes.is_empty() => PipelineLibraryBlobAction::UseBlob(bytes),
        _ => PipelineLibraryBlobAction::CreateEmptyWithoutBlob,
    }
}

#[cfg(test)]
mod g2_g13_tests {
    use super::*;

    #[test]
    fn split_chain_guard_plans_segments_and_clamps_malformed_args() {
        let guard = SplitChainGuard {
            max_commands_per_segment: 100,
            threads_per_group: 64,
        };
        let segs = guard.plan_segments(0x1000, 250, 16);
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].command_count, 100);
        assert_eq!(segs[0].guard_workgroups, 2);
        assert_eq!(segs[2].command_count, 50);
        assert_eq!(segs[2].byte_offset, 0x1000 + 200 * 16);

        let mut buf = vec![0u8; 32];
        // Valid draw: 36 verts, 1 instance
        buf[0..4].copy_from_slice(&36u32.to_le_bytes());
        buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        // Malformed draw: 0xFFFF_FFFF verts, 1 instance
        buf[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        buf[20..24].copy_from_slice(&1u32.to_le_bytes());

        let zeroed = SplitChainGuard::clamp_raw_indirect_buffer(
            &mut buf,
            16,
            IndirectBatchKind::Draw,
            1_000_000,
            65_536,
            65_535,
        );
        assert_eq!(zeroed, 1);
        assert_eq!(u32::from_le_bytes(buf[0..4].try_into().unwrap()), 36);
        assert_eq!(u32::from_le_bytes(buf[16..20].try_into().unwrap()), 0);
    }

    #[test]
    fn wine_proton_null_blob_pipeline_library_sanitized() {
        assert_eq!(
            sanitize_pipeline_library_blob(None),
            PipelineLibraryBlobAction::CreateEmptyWithoutBlob
        );
        assert_eq!(
            sanitize_pipeline_library_blob(Some(&[])),
            PipelineLibraryBlobAction::CreateEmptyWithoutBlob
        );
        let data = [1u8, 2, 3, 4];
        assert_eq!(
            sanitize_pipeline_library_blob(Some(&data)),
            PipelineLibraryBlobAction::UseBlob(&data)
        );
    }
}

// ============================================================================
// Indirect Command Batching + UAV -> INDIRECT_ARGUMENT Coalescing (Item 5)
// ============================================================================

/// A deferred indirect command record queued in [`IndirectBatchRecorder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectBatchRecord {
    pub signature_id: u64,
    pub arg_buffer_va: u64,
    pub count_buffer_va: Option<u64>,
    pub max_count: u32,
    pub is_dispatch: bool,
}

/// Flushed batch of indirect commands with coalesced `UAV -> INDIRECT_ARGUMENT`
/// transition targets (deduplicated per argument/count buffer VA).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedIndirectFlush {
    pub uav_to_indirect_barriers: Vec<u64>,
    pub records: Vec<IndirectBatchRecord>,
}

/// Defers indirect command flushes and coalesces trailing `UAV -> INDIRECT_ARGUMENT`
/// resource transitions across consecutive indirect draws/dispatches.
#[derive(Debug, Default)]
pub struct IndirectBatchRecorder {
    pending: Vec<IndirectBatchRecord>,
    pending_uav_vas: Vec<u64>,
    pub total_records: u64,
    pub total_flushes: u64,
    pub barriers_coalesced: u64,
}

impl IndirectBatchRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records an indirect command and marks its argument/count buffers for
    /// coalesced `UAV -> INDIRECT_ARGUMENT` transition on flush.
    pub fn record_rec(&mut self, rec: IndirectBatchRecord) {
        self.pending_uav_vas.push(rec.arg_buffer_va);
        if let Some(cnt_va) = rec.count_buffer_va {
            self.pending_uav_vas.push(cnt_va);
        }
        self.pending.push(rec);
        self.total_records += 1;
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Flushes all pending indirect records with a single deduplicated set of
    /// `UAV -> INDIRECT_ARGUMENT` barriers.
    pub fn flush(&mut self) -> Option<CoalescedIndirectFlush> {
        if self.pending.is_empty() {
            return None;
        }
        let raw_barriers = self.pending_uav_vas.len();
        self.pending_uav_vas.sort_unstable();
        self.pending_uav_vas.dedup();
        let deduped = self.pending_uav_vas.len();
        self.barriers_coalesced += (raw_barriers - deduped) as u64;
        self.total_flushes += 1;
        Some(CoalescedIndirectFlush {
            uav_to_indirect_barriers: std::mem::take(&mut self.pending_uav_vas),
            records: std::mem::take(&mut self.pending),
        })
    }
}

#[cfg(test)]
mod indirect_batch_tests {
    use super::*;

    #[test]
    fn indirect_batch_recorder_coalesces_uav_to_indirect_barriers() {
        let mut batch = IndirectBatchRecorder::new();
        batch.record_rec(IndirectBatchRecord {
            signature_id: 1,
            arg_buffer_va: 0x1000,
            count_buffer_va: Some(0x2000),
            max_count: 16,
            is_dispatch: false,
        });
        batch.record_rec(IndirectBatchRecord {
            signature_id: 1,
            arg_buffer_va: 0x1000,
            count_buffer_va: Some(0x2000),
            max_count: 8,
            is_dispatch: false,
        });
        let flushed = batch.flush().expect("flushed batch");
        assert_eq!(flushed.records.len(), 2);
        assert_eq!(flushed.uav_to_indirect_barriers, vec![0x1000, 0x2000]);
        assert_eq!(batch.barriers_coalesced, 2);
    }
}

// ============================================================================
// Item 1.16: Split-Chain Indirect Guard & Slicer-Write Visibility
// ============================================================================

/// Ensures subsequent pieces of a split indirect command chain can read what the
/// slicer compute pass wrote by emitting a UAV/memory visibility barrier between
/// slicer writes and each guarded indirect segment (Item 1.16).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SplitChainSlicerVisibility {
    pub slicer_writes_pending: bool,
    pub visibility_barriers_emitted: u64,
}

impl SplitChainSlicerVisibility {
    /// Records that the slicer wrote indirect arguments for a split chain.
    pub fn record_slicer_write(&mut self) {
        self.slicer_writes_pending = true;
    }

    /// Consumes pending slicer writes before executing a subsequent split-chain piece,
    /// returning `true` when a `UAV -> INDIRECT_ARGUMENT` visibility barrier must be emitted.
    pub fn ensure_piece_visibility(&mut self) -> bool {
        if self.slicer_writes_pending {
            self.slicer_writes_pending = false;
            self.visibility_barriers_emitted += 1;
            true
        } else {
            false
        }
    }
}

// ============================================================================
// Item 1.20: Indirect Mesh Dispatch 1D Layout (n, 0, 0) -> (n, 1, 1) (STRATA_MESH_ONE_DIM)
// ============================================================================

/// Returns whether 1D indirect mesh dispatch normalization `(n, 0, 0) -> (n, 1, 1)`
/// is enabled (`STRATA_MESH_ONE_DIM`, default on, Item 1.20).
pub fn mesh_one_dim_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    get("STRATA_MESH_ONE_DIM")
        .is_none_or(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"))
}

pub fn mesh_one_dim_enabled() -> bool {
    mesh_one_dim_enabled_from(|k| crate::envx::var(k).ok())
}

/// Normalizes terrain tessellation `DISPATCH_MESH_X` indirect records `(n, 0, 0)`
/// to `(n, 1, 1)` so they do not execute zero groups (fixes black sand, Item 1.20).
#[inline]
/// A console mesh dispatch has one dimension: the hardware runs `x` groups
/// whatever `y` and `z` hold, so a non-empty one becomes `(x, 1, 1)`.
pub const fn normalize_dispatch_mesh_1d(x: u32, y: u32, z: u32, enabled: bool) -> (u32, u32, u32) {
    if enabled && x > 0 {
        (x, 1, 1)
    } else {
        (x, y, z)
    }
}

// ============================================================================
// Item 1.16: Runtime Compute & Two-Pass Mesh Dispatch-Chain Splitting Execution
// ============================================================================

/// Kind of split dispatch chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchChainKind {
    /// Large compute shader split into sequential cut pieces.
    ComputeChain,
    /// Two-pass mesh producer (pass 0: geometry/cull compute -> pass 1: mesh/draw).
    TwoPassMeshProducer,
}

/// One compiled piece in a split dispatch chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchChainPiece {
    pub piece_index: u32,
    pub shader_hash: u64,
    pub groups: [u32; 3],
    pub writes_scratch_uav: bool,
}

/// Execution summary returned after running a split dispatch chain.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DispatchChainExecution {
    pub pieces_dispatched: usize,
    pub uav_barriers_emitted: u64,
}

/// Runtime executor for split compute and two-pass mesh dispatch chains (Item 1.16).
#[derive(Debug, Clone)]
pub struct SplitDispatchChain {
    pub kind: DispatchChainKind,
    pub pieces: Vec<DispatchChainPiece>,
}

impl SplitDispatchChain {
    pub fn new(kind: DispatchChainKind, pieces: Vec<DispatchChainPiece>) -> Self {
        Self { kind, pieces }
    }

    /// Executes each piece in order, inserting a scratch-UAV visibility barrier
    /// whenever the previous piece wrote to the inter-piece scratch/LDS spillover
    /// buffer (via [`SplitChainSlicerVisibility`]).
    pub fn execute<FDispatch, FBarrier>(
        &self,
        mut on_dispatch: FDispatch,
        mut on_uav_barrier: FBarrier,
    ) -> DispatchChainExecution
    where
        FDispatch: FnMut(&DispatchChainPiece),
        FBarrier: FnMut(),
    {
        let mut vis = SplitChainSlicerVisibility::default();
        let mut exec = DispatchChainExecution::default();
        for piece in &self.pieces {
            if vis.ensure_piece_visibility() {
                on_uav_barrier();
            }
            on_dispatch(piece);
            exec.pieces_dispatched += 1;
            if piece.writes_scratch_uav {
                vis.record_slicer_write();
            }
        }
        exec.uav_barriers_emitted = vis.visibility_barriers_emitted;
        exec
    }
}

#[cfg(test)]
mod split_chain_and_mesh_1d_tests {
    use super::*;

    #[test]
    fn split_chain_slicer_visibility_and_mesh_one_dim() {
        let mut vis = SplitChainSlicerVisibility::default();
        assert!(!vis.ensure_piece_visibility());
        vis.record_slicer_write();
        assert!(vis.ensure_piece_visibility());
        assert!(!vis.ensure_piece_visibility());
        assert_eq!(vis.visibility_barriers_emitted, 1);

        assert!(mesh_one_dim_enabled_from(|_| None));
        assert!(!mesh_one_dim_enabled_from(
            |k| (k == "STRATA_MESH_ONE_DIM").then(|| "0".into())
        ));
        assert_eq!(normalize_dispatch_mesh_1d(128, 0, 0, true), (128, 1, 1));
        assert_eq!(normalize_dispatch_mesh_1d(128, 7, 0, true), (128, 1, 1));
        assert_eq!(normalize_dispatch_mesh_1d(128, 2, 3, true), (128, 1, 1));
        assert_eq!(normalize_dispatch_mesh_1d(0, 0, 0, true), (0, 0, 0));
        assert_eq!(normalize_dispatch_mesh_1d(128, 0, 0, false), (128, 0, 0));
    }

    #[test]
    fn indirect_window_fit_zero_does_not_read_past_buffer_end() {
        assert_eq!(indirect_window_record_count(12, 16, 8), (0, 16));
        assert_eq!(indirect_window_record_count(0, 16, 8), (0, 16));
        assert_eq!(indirect_window_record_count(48, 16, 8), (3, 16));
        assert_eq!(indirect_window_record_count(256, 16, 4), (4, 16));
        assert_eq!(indirect_window_record_count(64, 0, 4), (0, 0));
    }

    #[test]
    fn validate_bounds_and_split_oversized_dispatch() {
        assert!(validate_indirect_record_bounds(64, 0, 16, 4));
        assert!(!validate_indirect_record_bounds(64, 4, 16, 4));
        assert!(!validate_indirect_record_bounds(u64::MAX, 0, u64::MAX, 2));
        assert!(validate_indirect_record_bounds(0, 0, 0, 0));
        assert!(!validate_indirect_record_bounds(64, 0, 0, 1));
        assert_eq!(
            split_oversized_dispatch_1d(131_072, 65_535),
            vec![(0, 65_535), (65_535, 65_535), (131_070, 2)]
        );
    }
}

/// Computes `(record_count, stride)` for a walked indirect argument window
/// without reading past the end of the buffer.
///
/// When fewer than one full `arg_stride` bytes remain (`fit == 0`), returns
/// `(0, arg_stride)` rather than clamping `fit` to `1`.
pub fn indirect_window_record_count(
    buf_remaining_bytes: u64,
    arg_stride: u64,
    requested_max: u32,
) -> (u32, u64) {
    if arg_stride == 0 {
        return (0, 0);
    }
    let fit = buf_remaining_bytes / arg_stride;
    if fit == 0 {
        return (0, arg_stride);
    }
    (fit.min(u64::from(requested_max)) as u32, arg_stride)
}
