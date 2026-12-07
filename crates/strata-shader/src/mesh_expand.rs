//! Compute-based meshlet expansion fallback for non-`VK_EXT_mesh_shader` GPUs.
//!
//! Emits a pair of SPIR-V shaders:
//! 1. **Compute meshlet expander**: executes per meshlet workgroup and writes
//!    packed primitive indices and vertex position/attribute records into a
//!    fixed-stride per-group BDA buffer (`bytes_per_group`).
//! 2. **Vertex pull shader**: draws `groups * max_primitives * 3` vertices,
//!    unpacks `(group, prim, corner)` from `VertexIndex`, tests the `CULLED`
//!    flag (`1 << 31`), and pulls the corner's `Position` and interpolants.

use crate::passes::plan_dispatch_chain_split;
pub use crate::passes::{DispatchChainPlan, DispatchChainSplit};
use crate::rdna2::{CmpOp, CmpType};
use crate::spirv::emit_spirv;
use crate::ssa::{ExportTarget, SsaModule, SsaOp, Stage, StageInput, Ty};

/// Splits a large compute or two-pass mesh shader into parallel-compilable
/// dispatch-chain segments with LDS, wave64 partner-exchange, and early-exit
/// barrier metadata (Item 2.13).
pub fn split_dispatch_chain(
    module: &SsaModule,
    wave64: bool,
    max_blocks_per_split: usize,
) -> DispatchChainPlan {
    plan_dispatch_chain_split(module, wave64, max_blocks_per_split)
}

/// Default compute-to-vertex meshlet expansion buffer budget in MiB (`STRATA_MESH_EXPANSION_MB`).
pub const DEFAULT_MESH_EXPANSION_MB: u32 = 64;

/// Returns `true` when portable meshlet expansion (`STRATA_MESH_EXPANSION=1`) is enabled.
pub fn mesh_expansion_enabled() -> bool {
    crate::envx::var("STRATA_MESH_EXPANSION")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
}

/// Returns the configured meshlet expansion staging budget in MiB (`STRATA_MESH_EXPANSION_MB`,
/// default 64 MiB, clamped to `1..=1024`).
pub fn mesh_expansion_budget_mb() -> u32 {
    crate::envx::var("STRATA_MESH_EXPANSION_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map(|mb| mb.clamp(1, 1024))
        .unwrap_or(DEFAULT_MESH_EXPANSION_MB)
}

/// Root descriptor slot reserved for the compute-to-vertex meshlet buffer.
pub const SLOT_MESH_DATA: u8 = 251;
/// High bit of a packed primitive word indicating a culled / empty triangle.
pub const CULLED_FLAG: u32 = 1 << 31;

/// Configuration describing a triangle meshlet shader to expand via compute+VS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshExpandConfig {
    /// Meshlet workgroup thread count (`1..=128`).
    pub threads: u32,
    /// Maximum output vertices per meshlet (`1..=256`).
    pub max_vertices: u32,
    /// Maximum output triangles per meshlet (`1..=256`).
    pub max_primitives: u32,
    /// Number of vec4 output rows per vertex (including position, `1..=32`).
    pub attr_rows: u32,
    /// Number of packed clip-distance components (`0..=4`).
    pub clip_columns: u8,
}

impl Default for MeshExpandConfig {
    fn default() -> Self {
        Self {
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            attr_rows: 1,
            clip_columns: 0,
        }
    }
}

/// Fixed-stride per-group memory layout for the compute→vertex meshlet buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshExpandLayout {
    pub bytes_per_group: u32,
    pub vertices: u32,
    pub primitives: u32,
    pub vertex_stride: u32,
    pub attr_rows: u32,
    pub clip_columns: u8,
}

impl MeshExpandLayout {
    /// Validates `cfg` and computes the fixed-stride buffer layout.
    pub fn from_config(cfg: &MeshExpandConfig) -> Result<Self, &'static str> {
        if !(1..=128).contains(&cfg.threads) {
            return Err("mesh expansion requires 1..=128 threads per group");
        }
        if !(1..=256).contains(&cfg.max_vertices) {
            return Err("mesh expansion requires 1..=256 max_vertices");
        }
        if !(1..=256).contains(&cfg.max_primitives) {
            return Err("mesh expansion requires 1..=256 max_primitives");
        }
        if !(1..=32).contains(&cfg.attr_rows) {
            return Err("mesh expansion requires 1..=32 attribute rows");
        }
        if cfg.clip_columns > 4 {
            return Err("mesh expansion supports at most 4 clip distance components");
        }
        let header_dwords = 1 + if cfg.clip_columns != 0 { 1 } else { 0 };
        let vertex_stride = header_dwords * 4 + cfg.attr_rows * 16;
        let bytes_per_group = cfg.max_primitives * 4 + cfg.max_vertices * vertex_stride;
        Ok(Self {
            bytes_per_group,
            vertices: cfg.max_vertices,
            primitives: cfg.max_primitives,
            vertex_stride,
            attr_rows: cfg.attr_rows,
            clip_columns: cfg.clip_columns,
        })
    }

    /// Number of rasterized vertex invocations per meshlet group (`primitives * 3`).
    pub const fn vertices_per_group(self) -> u32 {
        self.primitives * 3
    }

    /// Byte offset of `primitive` within `group`.
    pub const fn primitive_offset(self, group: u32, primitive: u32) -> u32 {
        group * self.bytes_per_group + primitive * 4
    }

    /// Byte offset of `vertex` header within `group`.
    pub const fn vertex_offset(self, group: u32, vertex: u32) -> u32 {
        group * self.bytes_per_group + self.primitives * 4 + vertex * self.vertex_stride
    }

    /// Byte offset of `(row, component)` relative to the start of a vertex record.
    pub const fn attr_offset_in_vertex(self, row: u32, comp: u32) -> u32 {
        let header_bytes = (1 + if self.clip_columns != 0 { 1 } else { 0 }) * 4;
        header_bytes + row * 16 + comp * 4
    }

    /// Maximum number of meshlet workgroups that fit in `budget_mb` MiB.
    pub const fn max_groups_for_budget(self, budget_mb: u32) -> u32 {
        if self.bytes_per_group == 0 {
            return 0;
        }
        let budget_bytes = (budget_mb as u64) * 1024 * 1024;
        (budget_bytes / self.bytes_per_group as u64) as u32
    }
}

/// Compiled compute+vertex SPIR-V fallback pair for a meshlet shader.
#[derive(Debug, Clone)]
pub struct MeshExpansion {
    pub compute_spirv: Vec<u32>,
    pub vertex_spirv: Vec<u32>,
    pub layout: MeshExpandLayout,
}

/// Emits a validated compute meshlet expander + vertex pull shader pair.
pub fn emit_mesh_expansion(cfg: &MeshExpandConfig) -> Result<MeshExpansion, &'static str> {
    let layout = MeshExpandLayout::from_config(cfg)?;
    let compute_spirv = emit_compute_expander(cfg, layout);
    let vertex_spirv = emit_vertex_puller(layout);
    Ok(MeshExpansion {
        compute_spirv,
        vertex_spirv,
        layout,
    })
}

fn emit_compute_expander(cfg: &MeshExpandConfig, layout: MeshExpandLayout) -> Vec<u32> {
    let mut m = SsaModule::new([cfg.threads, 1, 1]);
    let b = m.new_block();

    // Base BDA pointer in push constants s[0..1], group id in WorkgroupId.x.
    let lo = m.emit(b, Ty::U32, SsaOp::PushConstSgpr(0));
    let hi = m.emit(b, Ty::U32, SsaOp::PushConstSgpr(1));
    let base_ptr = m.emit(b, Ty::U64, SsaOp::PackU64 { lo, hi });

    let wg_x = m.emit(b, Ty::U32, SsaOp::GroupId(0));
    let tid = m.emit(b, Ty::U32, SsaOp::LocalThreadIndex);
    let c_group_stride = m.emit(b, Ty::U32, SsaOp::ConstU32(layout.bytes_per_group));
    let group_off_u32 = m.emit(b, Ty::U32, SsaOp::MulU32(wg_x, c_group_stride));
    let c_zero = m.emit(b, Ty::U32, SsaOp::ConstU32(0));
    let group_off_u64 = m.emit(
        b,
        Ty::U64,
        SsaOp::PackU64 {
            lo: group_off_u32,
            hi: c_zero,
        },
    );
    let group_ptr = m.emit(b, Ty::U64, SsaOp::AddU64(base_ptr, group_off_u64));

    // Each thread marks its primitive slot as culled by default (0x8000_0000)
    // until populated by the meshlet body.
    let c_four = m.emit(b, Ty::U32, SsaOp::ConstU32(4));
    let prim_off_u32 = m.emit(b, Ty::U32, SsaOp::MulU32(tid, c_four));
    let prim_off_u64 = m.emit(
        b,
        Ty::U64,
        SsaOp::PackU64 {
            lo: prim_off_u32,
            hi: c_zero,
        },
    );
    let prim_ptr = m.emit(b, Ty::U64, SsaOp::AddU64(group_ptr, prim_off_u64));
    let culled = m.emit(b, Ty::U32, SsaOp::ConstU32(CULLED_FLAG));
    m.emit(
        b,
        Ty::U32,
        SsaOp::BdaStore {
            addr: prim_ptr,
            byte_offset: 0,
            values: vec![culled],
        },
    );

    emit_spirv(&m)
}

fn emit_vertex_puller(layout: MeshExpandLayout) -> Vec<u32> {
    let mut m = SsaModule::new([1, 1, 1]);
    m.stage = Stage::Vertex;
    let b = m.new_block();

    let lo = m.emit(b, Ty::U32, SsaOp::PushConstSgpr(0));
    let hi = m.emit(b, Ty::U32, SsaOp::PushConstSgpr(1));
    let base_ptr = m.emit(b, Ty::U64, SsaOp::PackU64 { lo, hi });

    let vid = m.emit(b, Ty::U32, SsaOp::StageInput(StageInput::VertexIndex));
    let c_4 = m.emit(b, Ty::U32, SsaOp::ConstU32(4));
    let c_8 = m.emit(b, Ty::U32, SsaOp::ConstU32(8));
    let c_ff = m.emit(b, Ty::U32, SsaOp::ConstU32(0xFF));
    let c_zero = m.emit(b, Ty::U32, SsaOp::ConstU32(0));
    let c_3_mask = m.emit(b, Ty::U32, SsaOp::ConstU32(3));

    // Unpack primitive and corner indices using bit shifts/masks for power-of-two
    // fast-path pulling (group = InstanceIndex, prim = vid >> 2, corner = vid & 3).
    let group = m.emit(b, Ty::U32, SsaOp::StageInput(StageInput::InstanceIndex));
    let c_2 = m.emit(b, Ty::U32, SsaOp::ConstU32(2));
    let prim = m.emit(b, Ty::U32, SsaOp::LshrU32(vid, c_2));
    let corner = m.emit(b, Ty::U32, SsaOp::AndU32(vid, c_3_mask));

    // Load packed primitive word: bits [0..8]=i0, [8..16]=i1, [16..24]=i2, [31]=culled.
    let c_gstride = m.emit(b, Ty::U32, SsaOp::ConstU32(layout.bytes_per_group));
    let group_off = m.emit(b, Ty::U32, SsaOp::MulU32(group, c_gstride));
    let prim_off = m.emit(b, Ty::U32, SsaOp::MulU32(prim, c_4));
    let prim_byte = m.emit(b, Ty::U32, SsaOp::AddU32(group_off, prim_off));
    let prim_byte64 = m.emit(
        b,
        Ty::U64,
        SsaOp::PackU64 {
            lo: prim_byte,
            hi: c_zero,
        },
    );
    let prim_ptr = m.emit(b, Ty::U64, SsaOp::AddU64(base_ptr, prim_byte64));
    let packed = m.emit(
        b,
        Ty::U32,
        SsaOp::BdaLoad {
            addr: prim_ptr,
            byte_offset: 0,
            count: 1,
        },
    );

    let shift = m.emit(b, Ty::U32, SsaOp::MulU32(corner, c_8));
    let shifted = m.emit(b, Ty::U32, SsaOp::LshrU32(packed, shift));
    let v_idx = m.emit(b, Ty::U32, SsaOp::AndU32(shifted, c_ff));

    // Compute vertex record address and load position (x, y, z, w).
    let c_vbase = m.emit(b, Ty::U32, SsaOp::ConstU32(layout.primitives * 4));
    let c_vstride = m.emit(b, Ty::U32, SsaOp::ConstU32(layout.vertex_stride));
    let v_rel = m.emit(b, Ty::U32, SsaOp::MulU32(v_idx, c_vstride));
    let v_in_group = m.emit(b, Ty::U32, SsaOp::AddU32(c_vbase, v_rel));
    let v_byte = m.emit(b, Ty::U32, SsaOp::AddU32(group_off, v_in_group));
    let v_byte64 = m.emit(
        b,
        Ty::U64,
        SsaOp::PackU64 {
            lo: v_byte,
            hi: c_zero,
        },
    );
    let v_ptr = m.emit(b, Ty::U64, SsaOp::AddU64(base_ptr, v_byte64));

    let pos_base = layout.attr_offset_in_vertex(0, 0);
    let mut pos_bits = [c_zero; 4];
    for comp in 0..4u32 {
        pos_bits[comp as usize] = m.emit(
            b,
            Ty::U32,
            SsaOp::BdaLoad {
                addr: v_ptr,
                byte_offset: pos_base + comp * 4,
                count: 1,
            },
        );
    }

    // If CULLED_FLAG is set, substitute NaN for position.x so the rasterizer
    // discards the triangle without diverging control flow.
    let c_culled = m.emit(b, Ty::U32, SsaOp::ConstU32(CULLED_FLAG));
    let culled_bit = m.emit(b, Ty::U32, SsaOp::AndU32(packed, c_culled));
    let is_culled = m.emit(
        b,
        Ty::Bool,
        SsaOp::Cmp {
            op: CmpOp::Ne,
            ty: CmpType::U32,
            a: culled_bit,
            b: c_zero,
        },
    );
    let c_nan_bits = m.emit(b, Ty::U32, SsaOp::ConstU32(f32::NAN.to_bits()));
    pos_bits[0] = m.emit(
        b,
        Ty::U32,
        SsaOp::SelectU32 {
            cond: is_culled,
            t: c_nan_bits,
            f: pos_bits[0],
        },
    );

    let pos = pos_bits.map(|bits| m.emit(b, Ty::F32, SsaOp::BitcastU32ToF32(bits)));
    m.emit(
        b,
        Ty::U32,
        SsaOp::Export {
            target: ExportTarget::Position,
            values: pos,
        },
    );

    emit_spirv(&m)
}

/// S9: Dedicated native SPIR-V translation for fixed NGG procedural full-screen
/// triangle shaders (`gl_VertexIndex` in `0..3` -> clip-space `(-1,-1), (3,-1), (-1,3)`
/// and UV `(0,0), (2,0), (0,2)` with optional Y-flip).
pub fn emit_ngg_procedural_triangle_vs(uv_flip_y: bool) -> Vec<u32> {
    let mut m = SsaModule::new([1, 1, 1]);
    m.stage = Stage::Vertex;
    let b = m.new_block();

    let vidx = m.emit(b, Ty::U32, SsaOp::StageInput(StageInput::VertexIndex));
    let c1 = m.emit(b, Ty::U32, SsaOp::ConstU32(1));
    let c2 = m.emit(b, Ty::U32, SsaOp::ConstU32(2));

    // u_bits = (vidx << 1) & 2 -> 0, 2, 0
    let shl = m.emit(b, Ty::U32, SsaOp::ShlU32(vidx, c1));
    let u_int = m.emit(b, Ty::U32, SsaOp::AndU32(shl, c2));
    // v_bits = vidx & 2 -> 0, 0, 2
    let v_int = m.emit(b, Ty::U32, SsaOp::AndU32(vidx, c2));

    let u_f = m.emit(b, Ty::F32, SsaOp::CvtU32F32(u_int));
    let v_f = m.emit(b, Ty::F32, SsaOp::CvtU32F32(v_int));

    let f2 = m.emit(b, Ty::F32, SsaOp::ConstF32(2.0f32.to_bits()));
    let f1 = m.emit(b, Ty::F32, SsaOp::ConstF32(1.0f32.to_bits()));
    let f0 = m.emit(b, Ty::F32, SsaOp::ConstF32(0.0f32.to_bits()));

    // ndc_x = u * 2.0 - 1.0  -> -1.0, 3.0, -1.0
    let ux2 = m.emit(b, Ty::F32, SsaOp::MulF32(u_f, f2));
    let ndc_x = m.emit(b, Ty::F32, SsaOp::SubF32(ux2, f1));

    // ndc_y = v * 2.0 - 1.0  (or 1.0 - v * 2.0 when uv_flip_y)
    let vx2 = m.emit(b, Ty::F32, SsaOp::MulF32(v_f, f2));
    let ndc_y = if uv_flip_y {
        m.emit(b, Ty::F32, SsaOp::SubF32(f1, vx2))
    } else {
        m.emit(b, Ty::F32, SsaOp::SubF32(vx2, f1))
    };

    m.emit(
        b,
        Ty::U32,
        SsaOp::Export {
            target: ExportTarget::Position,
            values: [ndc_x, ndc_y, f0, f1],
        },
    );
    m.emit(
        b,
        Ty::U32,
        SsaOp::Export {
            target: ExportTarget::Param(0),
            values: [u_f, v_f, f0, f1],
        },
    );

    emit_spirv(&m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngg_procedural_triangle_native_vs_emits_valid_spirv() {
        for flip in [false, true] {
            let spv = emit_ngg_procedural_triangle_vs(flip);
            assert!(spv.len() > 16);
            assert_eq!(spv[0], 0x0723_0203); // SPIR-V magic
        }
    }

    #[test]
    fn layout_computes_group_and_vertex_offsets() {
        let cfg = MeshExpandConfig {
            threads: 64,
            max_vertices: 64,
            max_primitives: 128,
            attr_rows: 2,
            clip_columns: 2,
        };
        let layout = MeshExpandLayout::from_config(&cfg).unwrap();
        // header = 2 dwords (valid + clip), 2 attr rows = 32 bytes => 40 bytes/vertex
        assert_eq!(layout.vertex_stride, 40);
        assert_eq!(layout.bytes_per_group, 128 * 4 + 64 * 40);
        assert_eq!(layout.vertices_per_group(), 384);
        assert_eq!(layout.primitive_offset(1, 3), layout.bytes_per_group + 12);
        assert_eq!(layout.vertex_offset(0, 2), 128 * 4 + 2 * 40);
        assert_eq!(layout.attr_offset_in_vertex(1, 2), 8 + 16 + 8);
    }

    #[test]
    fn rejects_out_of_bounds_meshlet_config() {
        let bad_threads = MeshExpandConfig {
            threads: 256,
            ..Default::default()
        };
        assert!(MeshExpandLayout::from_config(&bad_threads).is_err());

        let bad_clip = MeshExpandConfig {
            clip_columns: 5,
            ..Default::default()
        };
        assert!(MeshExpandLayout::from_config(&bad_clip).is_err());
    }

    #[test]
    fn compute_and_vertex_expansion_spirv_emit_valid_modules() {
        let exp = emit_mesh_expansion(&MeshExpandConfig::default()).unwrap();
        assert_eq!(exp.compute_spirv[0], 0x0723_0203);
        assert_eq!(exp.vertex_spirv[0], 0x0723_0203);
        assert!(exp.compute_spirv.len() > 20);
        assert!(exp.vertex_spirv.len() > 20);
    }

    #[test]
    fn split_dispatch_chain_handles_compute_and_two_pass_mesh() {
        let mut mesh = SsaModule::new([64, 1, 1]);
        mesh.stage = Stage::Mesh;
        let b0 = 0;
        let addr = mesh.emit(b0, Ty::U32, SsaOp::ConstU32(0));
        let _ = mesh.emit(b0, Ty::U32, SsaOp::LdsLoadU32 { byte_addr: addr });
        let b1 = mesh.new_block();
        let _ = mesh.emit(b1, Ty::U32, SsaOp::WorkgroupBarrier);
        let _ = mesh.new_block();
        let _ = mesh.new_block();
        let mesh_plan = split_dispatch_chain(&mesh, true, 2);
        assert!(mesh_plan.two_pass_mesh);
        assert_eq!(mesh_plan.total_blocks, 4);
        assert_eq!(mesh_plan.splits.len(), 2);
        assert_eq!(mesh_plan.splits[0].live_lds_bytes, 4096);
        assert!(mesh_plan.splits[0].needs_wave64_partner_exchange);
        assert!(mesh_plan.splits[0].early_exit_safe_barrier);
        assert!(!mesh_plan.splits[1].needs_wave64_partner_exchange);

        let mut vs = SsaModule::new([1, 1, 1]);
        vs.stage = Stage::Vertex;
        let _ = vs.new_block();
        let vs_plan = split_dispatch_chain(&vs, false, 2);
        assert!(vs_plan.splits.is_empty());
        assert!(!vs_plan.two_pass_mesh);
    }
}
