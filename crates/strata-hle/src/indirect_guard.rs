//! Indirect-dispatch / split-dispatch-chain guard and D3D12.X API sanitizations
//! (residency priority, fence flags, command-signature `nodeMask`, and
//! `ResolveQueryData` bounds).

/// Bounds enforced by the indirect-dispatch / indirect-draw guard to prevent
/// garbage GPU-written counts from causing Vulkan/RADV ring timeouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectGuardLimits {
    pub max_dispatch_x: u32,
    pub max_dispatch_y: u32,
    pub max_dispatch_z: u32,
    pub max_total_groups: u64,
    pub max_draw_vertices: u32,
    pub max_draw_instances: u32,
    pub max_command_count: u32,
}

impl Default for IndirectGuardLimits {
    fn default() -> Self {
        Self {
            max_dispatch_x: 65_535,
            max_dispatch_y: 65_535,
            max_dispatch_z: 65_535,
            max_total_groups: 4_194_304,
            max_draw_vertices: 16_777_216,
            max_draw_instances: 65_535,
            max_command_count: 65_535,
        }
    }
}

/// Indirect compute dispatch arguments (`D3D12_DISPATCH_ARGUMENTS` / `VkDispatchIndirectCommand`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DispatchIndirectArgs {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// Indirect draw arguments (`D3D12_DRAW_ARGUMENTS` / `VkDrawIndirectCommand`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrawIndirectArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub start_vertex: u32,
    pub start_instance: u32,
}

/// Result of guarding a single indirect argument tuple.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardAction {
    Passed,
    ZeroedOutOfRange,
}

/// Validates and clamps a `DispatchIndirectArgs` tuple; garbage counts exceeding
/// `limits` are zeroed out so the GPU skips the corrupt dispatch safely.
pub fn guard_dispatch_args(
    args: &mut DispatchIndirectArgs,
    limits: &IndirectGuardLimits,
) -> GuardAction {
    let total = (args.x as u64)
        .saturating_mul(args.y as u64)
        .saturating_mul(args.z as u64);
    if args.x > limits.max_dispatch_x
        || args.y > limits.max_dispatch_y
        || args.z > limits.max_dispatch_z
        || total > limits.max_total_groups
    {
        *args = DispatchIndirectArgs::default();
        GuardAction::ZeroedOutOfRange
    } else {
        GuardAction::Passed
    }
}

/// Validates and clamps a `DrawIndirectArgs` tuple.
pub fn guard_draw_args(args: &mut DrawIndirectArgs, limits: &IndirectGuardLimits) -> GuardAction {
    if args.vertex_count > limits.max_draw_vertices
        || args.instance_count > limits.max_draw_instances
    {
        args.vertex_count = 0;
        args.instance_count = 0;
        GuardAction::ZeroedOutOfRange
    } else {
        GuardAction::Passed
    }
}

/// Guards a split dispatch chain (multiple indirect dispatch links chained across
/// split command lists) so every link is validated before GPU execution.
#[derive(Debug, Default)]
pub struct SplitDispatchChainGuard {
    pub limits: IndirectGuardLimits,
    pub links_checked: u64,
    pub links_zeroed: u64,
}

impl SplitDispatchChainGuard {
    pub fn new(limits: IndirectGuardLimits) -> Self {
        Self {
            limits,
            links_checked: 0,
            links_zeroed: 0,
        }
    }

    /// Guards every dispatch link in `chain`, returning how many links were zeroed.
    pub fn guard_chain(&mut self, chain: &mut [DispatchIndirectArgs]) -> usize {
        let mut zeroed = 0usize;
        for link in chain.iter_mut() {
            self.links_checked += 1;
            if guard_dispatch_args(link, &self.limits) == GuardAction::ZeroedOutOfRange {
                self.links_zeroed += 1;
                zeroed += 1;
            }
        }
        zeroed
    }
}

/// Returns the DXC `cs_6_0` HLSL source for the indirect-dispatch guard compute
/// shader (uses `RWByteAddressBuffer::Load3`/`Store3`, avoiding Wine's
/// `d3dcompiler` `cs_5_0` `Load3` limitation).
pub const fn dxc_guard_hlsl_source() -> &'static str {
    r#"
cbuffer GuardParams : register(b0) {
    uint maxX;
    uint maxY;
    uint maxZ;
    uint maxTotal;
    uint strideBytes;
    uint countOffset;
    uint maxCount;
};
RWByteAddressBuffer argsBuf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= maxCount) return;
    uint off = tid.x * strideBytes;
    uint3 d = argsBuf.Load3(off);
    bool bad = (d.x > maxX) || (d.y > maxY) || (d.z > maxZ) || ((uint64_t)d.x * d.y * d.z > maxTotal);
    if (bad) {
        argsBuf.Store3(off, uint3(0, 0, 0));
    }
}
"#
}

// ============================================================================
// D3D12.X Residency, Fence, Command-Signature nodeMask & Query Sanitizations
// ============================================================================

pub const D3D12_RESIDENCY_PRIORITY_MINIMUM: u32 = 0x2800_0000;
pub const D3D12_RESIDENCY_PRIORITY_LOW: u32 = 0x5000_0000;
pub const D3D12_RESIDENCY_PRIORITY_NORMAL: u32 = 0x7800_0000;
pub const D3D12_RESIDENCY_PRIORITY_HIGH: u32 = 0xA001_0000;
pub const D3D12_RESIDENCY_PRIORITY_MAXIMUM: u32 = 0xC800_0000;

/// Sanitizes console D3D12.X residency priority values to valid PC D3D12
/// `D3D12_RESIDENCY_PRIORITY` tiers.
pub fn sanitize_residency_priority(raw: u32) -> u32 {
    if raw <= D3D12_RESIDENCY_PRIORITY_MINIMUM {
        D3D12_RESIDENCY_PRIORITY_MINIMUM
    } else if raw <= D3D12_RESIDENCY_PRIORITY_LOW {
        D3D12_RESIDENCY_PRIORITY_LOW
    } else if raw <= D3D12_RESIDENCY_PRIORITY_NORMAL {
        D3D12_RESIDENCY_PRIORITY_NORMAL
    } else if raw <= D3D12_RESIDENCY_PRIORITY_HIGH {
        D3D12_RESIDENCY_PRIORITY_HIGH
    } else {
        D3D12_RESIDENCY_PRIORITY_MAXIMUM
    }
}

/// Valid PC `D3D12_FENCE_FLAGS` mask (`SHARED | SHARED_CROSS_ADAPTER | NON_MONITORED`).
const VALID_PC_FENCE_FLAGS: u32 = 0x1 | 0x2 | 0x4;

/// Strips Xbox-only fence creation flags so `CreateFence` never fails with `E_INVALIDARG`.
pub fn sanitize_fence_flags(raw: u32) -> u32 {
    raw & VALID_PC_FENCE_FLAGS
}

/// Sanitizes `D3D12_COMMAND_SIGNATURE_DESC::NodeMask` for single-adapter PC devices
/// (maps any non-zero/multi-node mask to `0`).
pub fn sanitize_command_signature_node_mask(node_mask: u32) -> u32 {
    let _ = node_mask;
    0
}

/// Validates `CreateCommandSignature` pointer arguments (guarding null `riid`
/// or null output pointer with `E_POINTER = 0x80004003`) and clamps `NodeMask`
/// for single-adapter PC devices.
pub fn validate_command_signature_args(
    riid_is_null: bool,
    ppv_is_null: bool,
    node_mask: u32,
) -> Result<u32, u32> {
    const E_POINTER: u32 = 0x8000_4003;
    if riid_is_null || ppv_is_null {
        return Err(E_POINTER);
    }
    Ok(sanitize_command_signature_node_mask(node_mask))
}

/// Exact per-query byte size for `D3D12_QUERY_TYPE` in `ResolveQueryData`.
pub const fn d3d12_query_byte_size(query_type: u32) -> Option<u64> {
    match query_type {
        0 | 1 | 2 | 9 => Some(8), // OCCLUSION, BINARY_OCCLUSION, TIMESTAMP, COPY_QUEUE_TIMESTAMP
        3 => Some(88),            // PIPELINE_STATISTICS (11 x u64)
        4..=8 => Some(16),        // SO_STATISTICS_STREAM0..=3, VIDEO_DECODE_STATISTICS
        10 => Some(112),          // PIPELINE_STATISTICS1 (14 x u64)
        _ => None,
    }
}

/// Clamps `ResolveQueryData` parameters so `dst_offset + num_queries * query_stride`
/// never exceeds `dst_buffer_size`. Returns `None` if `dst_offset >= dst_buffer_size`
/// or `query_stride == 0` or `num_queries == 0`.
pub fn sanitize_resolve_query_data(
    start_index: u32,
    num_queries: u32,
    query_stride: u64,
    dst_offset: u64,
    dst_buffer_size: u64,
) -> Option<(u32, u32)> {
    if num_queries == 0 || query_stride == 0 || dst_offset >= dst_buffer_size {
        return None;
    }
    let avail = dst_buffer_size - dst_offset;
    let max_fit = (avail / query_stride).min(u32::MAX as u64) as u32;
    let clamped = num_queries.min(max_fit);
    if clamped == 0 {
        None
    } else {
        Some((start_index, clamped))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_dispatch_chain_guard_zeroes_garbage_counts() {
        let mut guard = SplitDispatchChainGuard::new(IndirectGuardLimits::default());
        let mut chain = [
            DispatchIndirectArgs { x: 64, y: 1, z: 1 },
            DispatchIndirectArgs {
                x: 0xDEAD_BEEF,
                y: 1,
                z: 1,
            },
            DispatchIndirectArgs {
                x: 4096,
                y: 4096,
                z: 1,
            }, // 16M > 4M max_total_groups
        ];
        let zeroed = guard.guard_chain(&mut chain);
        assert_eq!(zeroed, 2);
        assert_eq!(chain[0], DispatchIndirectArgs { x: 64, y: 1, z: 1 });
        assert_eq!(chain[1], DispatchIndirectArgs::default());
        assert_eq!(chain[2], DispatchIndirectArgs::default());
        assert_eq!(guard.links_checked, 3);
        assert_eq!(guard.links_zeroed, 2);
        assert!(dxc_guard_hlsl_source().contains("argsBuf.Load3"));
    }

    #[test]
    fn d3d12x_sanitizations_clamp_residency_fence_nodemask_and_queries() {
        assert_eq!(
            sanitize_residency_priority(0),
            D3D12_RESIDENCY_PRIORITY_MINIMUM
        );
        assert_eq!(
            sanitize_residency_priority(0x7800_0000),
            D3D12_RESIDENCY_PRIORITY_NORMAL
        );
        assert_eq!(
            sanitize_residency_priority(0xFFFF_FFFF),
            D3D12_RESIDENCY_PRIORITY_MAXIMUM
        );

        assert_eq!(sanitize_fence_flags(0x8000_0005), 0x5);
        assert_eq!(sanitize_command_signature_node_mask(0xF), 0);
        assert_eq!(
            validate_command_signature_args(true, false, 1),
            Err(0x8000_4003)
        );
        assert_eq!(
            validate_command_signature_args(false, true, 1),
            Err(0x8000_4003)
        );
        assert_eq!(validate_command_signature_args(false, false, 0x3), Ok(0));

        assert_eq!(d3d12_query_byte_size(0), Some(8));
        assert_eq!(d3d12_query_byte_size(3), Some(88));
        assert_eq!(d3d12_query_byte_size(4), Some(16));
        assert_eq!(d3d12_query_byte_size(10), Some(112));
        assert_eq!(d3d12_query_byte_size(99), None);

        // Buffer has room for only 3 8-byte queries at offset 16 (total 40 bytes).
        assert_eq!(sanitize_resolve_query_data(4, 10, 8, 16, 40), Some((4, 3)));
        assert_eq!(sanitize_resolve_query_data(0, 4, 8, 40, 40), None);
    }
}
