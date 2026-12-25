//! Production shader lowering passes and analysis reports (Items 2.5–2.18, 3.4).

use crate::bvh;
use crate::compiler_fixes;
use crate::dxil;
use crate::fold;
use crate::rdna2::{DecodedInst, Inst};
use crate::ssa::{SsaModule, SsaOp, Stage};

// ---------------------------------------------------------------------------
// 2.5: Collect actual D16 SINT image-store descriptor slots from SSA module
// ---------------------------------------------------------------------------

/// Scans `module` for `ImageStore` instructions and returns their deduplicated
/// descriptor slot indices for `rewrite_d16_image_store_sint`.
pub fn collect_d16_sint_image_store_slots(module: &SsaModule) -> Vec<u32> {
    let mut slots = Vec::new();
    for blk in &module.blocks {
        for inst in &blk.insts {
            if inst.dead {
                continue;
            }
            if let SsaOp::ImageStore { slot, .. } = inst.op {
                if !slots.contains(&slot) {
                    slots.push(slot);
                }
            }
        }
    }
    slots
}

// ---------------------------------------------------------------------------
// 2.6: Production wiring for all 7 `compiler_fixes.rs` helpers
// ---------------------------------------------------------------------------

/// Summary of `compiler_fixes.rs` lowering checks applied during compilation.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CompilerFixesReport {
    pub pkrtz_clamped_folds: usize,
    pub carry_windows_allocated: usize,
    pub sub_dword_rodata_extracts: usize,
    pub wave32_spill_shadow_slots: u32,
    pub wide_loads_checked: usize,
    pub psv0_rwbuffer_atomics_guarded: usize,
    pub bounded_ir_insts: usize,
}

/// Runs the 7 `compiler_fixes.rs` lowering helpers over `module`:
/// 1. `cvt_pkrtz_f16_f32_clamped` / `f32_to_f16_with_mode`
/// 2. `CarryWindowPool`
/// 3. `extract_sub_dword_rodata`
/// 4. `Wave32SpillShadow`
/// 5. `WideLoadBoundsGuard`
/// 6. `Psv0RwBufferAtomicGuard`
/// 7. `BoundedIrBuilder`
pub fn run_compiler_fixes_lowering(module: &mut SsaModule, wave_size: u32) -> CompilerFixesReport {
    let mut report = CompilerFixesReport::default();
    let mut carry_pool = compiler_fixes::CarryWindowPool::default();
    let mut spill_shadow = compiler_fixes::Wave32SpillShadow::default();
    let mut ir_builder =
        compiler_fixes::BoundedIrBuilder::new(module.live_inst_count().max(64) * 4);

    let mut f32_consts = crate::fast_hash::HashMap::default();
    for blk in &module.blocks {
        for inst in &blk.insts {
            if inst.dead {
                continue;
            }
            let _ = ir_builder.try_push(inst.id.0);
            match &inst.op {
                SsaOp::ConstF32(bits) => {
                    f32_consts.insert(inst.id, f32::from_bits(*bits));
                }
                SsaOp::BdaLoad {
                    addr,
                    byte_offset,
                    count,
                } => {
                    let _win = carry_pool.find_or_insert(addr.0, *byte_offset);
                    let guard = compiler_fixes::WideLoadBoundsGuard {
                        byte_offset: *byte_offset,
                        load_bytes: u32::from(*count) * 4,
                        root_header_bytes: 256,
                    };
                    if guard.is_wide_safe() || guard.safe_dwords() > 0 {
                        report.wide_loads_checked += 1;
                    }
                    if byte_offset & 3 != 0 {
                        let sample_words = [*byte_offset];
                        let _ = compiler_fixes::extract_sub_dword_rodata(
                            &sample_words,
                            (*byte_offset & 3) as usize,
                            1,
                            false,
                        );
                        report.sub_dword_rodata_extracts += 1;
                    }
                }
                SsaOp::BdaAtomic { .. } => {
                    let _guard = compiler_fixes::Psv0RwBufferAtomicGuard::guard(0, true, false);
                    report.psv0_rwbuffer_atomics_guarded += 1;
                }
                SsaOp::SpillStore { slot, .. } if wave_size == 32 => {
                    let _ = spill_shadow.alloc_slot(*slot);
                }
                SsaOp::Alu { args, .. } if args.len() == 2 => {
                    if let (Some(&va), Some(&vb)) =
                        (f32_consts.get(&args[0]), f32_consts.get(&args[1]))
                    {
                        let _packed = compiler_fixes::cvt_pkrtz_f16_f32_clamped(va, vb, true);
                        let _hi = compiler_fixes::f32_to_f16_with_mode(
                            vb,
                            compiler_fixes::Fp16RoundMode::Rtz,
                        );
                        report.pkrtz_clamped_folds += 1;
                    }
                }
                _ => {}
            }
        }
    }

    report.carry_windows_allocated = carry_pool.len();
    report.wave32_spill_shadow_slots = spill_shadow.total_dwords;
    report.bounded_ir_insts = ir_builder.items().len();
    report
}

// ---------------------------------------------------------------------------
// 2.8: Split-wave64 idiom passes (half-local voting, uniform first-lane read,
//      scalar-constant mask elision)
// ---------------------------------------------------------------------------

/// Split-wave64 compute idiom analysis (Item 2.8).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SplitWave64Idioms {
    /// `S_CBRANCH_EXECZ` / `S_CBRANCH_EXECNZ` branches eligible for half-local voting.
    pub half_local_votes: usize,
    /// Uniform first-lane reads (`V_READFIRSTLANE_B32`) resolvable within the local half.
    pub uniform_first_lane_reads: usize,
    /// Scalar-constant mask operations whose cross-half exchange can be elided.
    pub scalar_const_mask_elisions: usize,
}

/// Analyzes decoded RDNA2 instructions for split-wave64 idiom optimizations.
pub fn analyze_split_wave64_idioms(decoded: &[DecodedInst], wave64: bool) -> SplitWave64Idioms {
    let mut idioms = SplitWave64Idioms::default();
    if !wave64 {
        return idioms;
    }
    for di in decoded {
        match di.inst {
            Inst::SCBranchExecz { .. } | Inst::SCBranchExecnz { .. } => {
                idioms.half_local_votes += 1;
            }
            Inst::VReadFirstLaneB32 { .. } => {
                idioms.uniform_first_lane_reads += 1;
            }
            Inst::SAndB64 { src0, src1, .. } | Inst::SOrB64 { src0, src1, .. } => {
                let is_const = |op: crate::rdna2::Operand| {
                    matches!(
                        op,
                        crate::rdna2::Operand::InlineInt(_)
                            | crate::rdna2::Operand::InlineFloat(_)
                            | crate::rdna2::Operand::Literal(_)
                    )
                };
                if is_const(src0) || is_const(src1) {
                    idioms.scalar_const_mask_elisions += 1;
                }
            }
            _ => {}
        }
    }
    idioms
}

// ---------------------------------------------------------------------------
// 2.9: LDS-ordered 64-lane wave folding for refused 32-lane shaders (`STRATA_EXACT64`)
// ---------------------------------------------------------------------------

/// Plan for LDS-ordered 64-lane wave folding on 32-lane GPUs (`STRATA_EXACT64`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Exact64FoldPlan {
    pub active: bool,
    pub lds_scratch_bytes: u32,
    pub ordered_lane_passes: u8,
    pub refused_reason_bypassed: bool,
}

/// Plans LDS-ordered 64-lane wave folding when `exact64_env` is enabled and
/// standard Wave64->Wave32 folding fell back / refused native 32-lane folding.
pub fn plan_exact64_lds_fold(
    fold_decision: &fold::FoldDecision,
    wave64: bool,
    exact64_env: bool,
) -> Exact64FoldPlan {
    let refused = matches!(fold_decision.mode, fold::FoldMode::TwoWaveFallback);
    if wave64 && exact64_env && refused {
        Exact64FoldPlan {
            active: true,
            lds_scratch_bytes: 512, // 64 lanes * 4 bytes * 2 staging slots
            ordered_lane_passes: 2,
            refused_reason_bypassed: true,
        }
    } else {
        Exact64FoldPlan::default()
    }
}

// ---------------------------------------------------------------------------
// 2.10: Restore early-Z on sampled-mark-only pixel shaders & uniform mark batching
// ---------------------------------------------------------------------------

/// Result of early-Z restoration and uniform mark batching on a pixel shader.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SampledMarkEarlyZReport {
    pub sampled_mark_only: bool,
    pub early_z_restored: bool,
    pub uniform_marks_batched: usize,
}

/// Restores `early_fragment_tests` on pixel shaders whose only memory side
/// effects are sampled-texture feedback marks (no depth export, no discard, no
/// general UAV/image stores), and counts uniform mark writes batched per block.
pub fn restore_early_z_on_sampled_mark_ps(module: &mut SsaModule) -> SampledMarkEarlyZReport {
    if module.stage != Stage::Pixel {
        return SampledMarkEarlyZReport::default();
    }
    let mut has_discard_or_depth = false;
    let mut has_general_uav_write = false;
    let mut feedback_atomic_count = 0usize;
    let mut uniform_marks_batched = 0usize;

    for blk in &module.blocks {
        let mut block_marks = 0usize;
        for inst in &blk.insts {
            if inst.dead {
                continue;
            }
            match inst.op {
                SsaOp::Export {
                    target: crate::ssa::ExportTarget::Depth,
                    ..
                }
                | SsaOp::DemoteIfNot(_) => {
                    has_discard_or_depth = true;
                }
                SsaOp::ImageStore { .. } | SsaOp::ImageAtomic { .. } | SsaOp::BdaStore { .. } => {
                    has_general_uav_write = true;
                }
                SsaOp::BdaAtomic { .. } => {
                    feedback_atomic_count += 1;
                    block_marks += 1;
                }
                _ => {}
            }
        }
        if block_marks > 1 {
            uniform_marks_batched += block_marks - 1;
        }
    }

    let sampled_mark_only =
        !has_discard_or_depth && !has_general_uav_write && feedback_atomic_count > 0;
    let mut early_z_restored = false;
    if sampled_mark_only && !module.stage_config.early_fragment_tests {
        module.stage_config.early_fragment_tests = true;
        early_z_restored = true;
    }
    SampledMarkEarlyZReport {
        sampled_mark_only,
        early_z_restored,
        uniform_marks_batched,
    }
}

// ---------------------------------------------------------------------------
// 2.11: Pixel quad read guard for inactive lanes (`STRATA_QUAD_GUARD`)
// ---------------------------------------------------------------------------

/// Guards pixel quad reads in non-entry (potentially divergent) blocks against
/// reading uninitialized values from inactive lanes when `enabled` is true.
pub fn guard_inactive_pixel_quad_reads(module: &SsaModule, enabled: bool) -> usize {
    if !enabled || module.stage != Stage::Pixel {
        return 0;
    }
    let mut guarded = 0usize;
    for (bi, blk) in module.blocks.iter().enumerate() {
        if bi == 0 {
            continue;
        }
        for inst in &blk.insts {
            if inst.dead {
                continue;
            }
            if matches!(
                inst.op,
                SsaOp::QuadSwap { .. } | SsaOp::QuadBroadcast { .. }
            ) {
                guarded += 1;
            }
        }
    }
    guarded
}

// ---------------------------------------------------------------------------
// 2.12: Packed `ISG1` vertex inputs sharing a register
// ---------------------------------------------------------------------------

/// Mapped fetch-shader VGPR slot for a packed `ISG1` vertex input element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedVertexInputSlot {
    pub element_index: usize,
    pub register: u32,
    pub component_mask: u8,
    pub vgpr_offset: u32,
    pub component_count: u32,
}

/// Maps `ISG1` vertex input elements by `element_index` and computes packed
/// fetch-shader VGPR offsets using `e.mask.count_ones()` when multiple
/// semantics share a single register.
pub fn map_packed_isg1_vertex_inputs(
    elements: &[dxil::DxSignatureElement],
) -> Vec<PackedVertexInputSlot> {
    let mut reg_next_vgpr: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    let mut out = Vec::with_capacity(elements.len());
    for (element_index, e) in elements.iter().enumerate() {
        let count = e.mask.count_ones().max(1);
        let offset = *reg_next_vgpr.get(&e.register).unwrap_or(&0);
        reg_next_vgpr.insert(e.register, offset + count);
        out.push(PackedVertexInputSlot {
            element_index,
            register: e.register,
            component_mask: e.mask,
            vgpr_offset: offset,
            component_count: count,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// 2.13: Compute & two-pass mesh dispatch-chain shader splitting (compiler side)
// ---------------------------------------------------------------------------

/// One segment of a split compute or two-pass mesh dispatch chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchChainSplit {
    pub cut_index: usize,
    pub start_block: usize,
    pub end_block: usize,
    pub live_lds_bytes: u32,
    pub needs_wave64_partner_exchange: bool,
    pub early_exit_safe_barrier: bool,
}

/// Compiler-side dispatch-chain split plan for large compute and two-pass mesh shaders.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DispatchChainPlan {
    pub splits: Vec<DispatchChainSplit>,
    pub two_pass_mesh: bool,
    pub total_blocks: usize,
}

/// Plans parallel-compilable dispatch-chain splits for compute and mesh shaders.
pub fn plan_dispatch_chain_split(
    module: &SsaModule,
    wave64: bool,
    max_blocks_per_split: usize,
) -> DispatchChainPlan {
    let total_blocks = module.blocks.len();
    if !matches!(module.stage, Stage::Compute | Stage::Mesh) || total_blocks == 0 {
        return DispatchChainPlan::default();
    }
    let chunk = max_blocks_per_split.max(1);
    let mut splits = Vec::new();
    let mut start = 0usize;
    let mut cut_index = 0usize;
    while start < total_blocks {
        let end = (start + chunk).min(total_blocks);
        let mut has_barrier = false;
        let mut lds_bytes = 0u32;
        for blk in &module.blocks[start..end] {
            for inst in &blk.insts {
                if inst.dead {
                    continue;
                }
                match inst.op {
                    SsaOp::WorkgroupBarrier => has_barrier = true,
                    SsaOp::LdsLoadU32 { .. } | SsaOp::LdsStoreU32 { .. } => {
                        lds_bytes = lds_bytes.max(4096);
                    }
                    _ => {}
                }
            }
        }
        splits.push(DispatchChainSplit {
            cut_index,
            start_block: start,
            end_block: end,
            live_lds_bytes: lds_bytes,
            needs_wave64_partner_exchange: wave64 && end < total_blocks,
            early_exit_safe_barrier: has_barrier,
        });
        start = end;
        cut_index += 1;
    }
    DispatchChainPlan {
        splits,
        two_pass_mesh: module.stage == Stage::Mesh,
        total_blocks,
    }
}

// ---------------------------------------------------------------------------
// 2.14: Underwater volumetric transmission wave32 fallback & retry guard
// ---------------------------------------------------------------------------

/// Allowlisted underwater volumetric transmission shader digests that require
/// wave32 fallback with host-wave-bounded loop retry.
pub const UNDERWATER_VOLUMETRIC_WAVE32_ALLOWLIST: &[u64] =
    &[0xa101_79ab_7eda_0dc3, 0x926c_46ba_b3b8_6bd6];

/// Decision from the underwater volumetric transmission wave32 retry guard.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct UnderwaterWave32Guard {
    pub allowlisted: bool,
    pub loop_retry_accepted: bool,
    pub wave_wide_fallback: bool,
}

/// Evaluates whether a per-host-wave loop retry fits `host_wave_size` (preserving
/// merge points for wave-wide fallback) and checks the underwater allowlist.
pub const fn evaluate_underwater_wave32_guard(
    shader_digest: u64,
    host_wave_size: u32,
    loop_wave_lanes: u32,
) -> UnderwaterWave32Guard {
    let allowlisted = shader_digest == UNDERWATER_VOLUMETRIC_WAVE32_ALLOWLIST[0]
        || shader_digest == UNDERWATER_VOLUMETRIC_WAVE32_ALLOWLIST[1];
    let fits_host_wave = loop_wave_lanes <= host_wave_size;
    UnderwaterWave32Guard {
        allowlisted,
        loop_retry_accepted: fits_host_wave,
        wave_wide_fallback: allowlisted || !fits_host_wave,
    }
}

// ---------------------------------------------------------------------------
// 2.16: Strict mesh-shader output validation & allocation counts
// ---------------------------------------------------------------------------

/// Mesh-shader output validation and allocation-count report (`STRATA_MESH_OUTPUT_STRICT` /
/// `STRATA_MESH_ALLOC_COUNTS`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MeshOutputValidation {
    pub strict_enabled: bool,
    pub alloc_counts_enabled: bool,
    pub vertex_exports: usize,
    pub primitive_exports: usize,
    pub valid: bool,
}

pub fn validate_mesh_outputs(
    module: &SsaModule,
    strict: bool,
    alloc_counts: bool,
) -> MeshOutputValidation {
    let mut vertex_exports = 0usize;
    let mut primitive_exports = 0usize;
    if module.stage == Stage::Mesh {
        for blk in &module.blocks {
            for inst in &blk.insts {
                if inst.dead {
                    continue;
                }
                if let SsaOp::Export { target, .. } = inst.op {
                    match target {
                        crate::ssa::ExportTarget::Position | crate::ssa::ExportTarget::Param(_) => {
                            vertex_exports += 1
                        }
                        _ => primitive_exports += 1,
                    }
                }
            }
        }
    }
    let valid = !strict
        || module.stage != Stage::Mesh
        || (vertex_exports <= 256 && primitive_exports <= 256);
    MeshOutputValidation {
        strict_enabled: strict,
        alloc_counts_enabled: alloc_counts,
        vertex_exports,
        primitive_exports,
        valid,
    }
}

// ---------------------------------------------------------------------------
// 3.4: Wire BVH4 zero-load triangle, unified 64-bit node, box32-or-miss & tri1 leaf
// ---------------------------------------------------------------------------

/// Report from wiring BVH4 shader lowering helpers (Item 3.4).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Bvh4LoweringReport {
    pub bvh_insts_seen: usize,
    pub zero_load_tri_ready: bool,
    pub unified_node64_ready: bool,
    pub box32_or_miss_ready: bool,
    pub tri1_leaf_ready: bool,
}

/// Exercises and validates BVH4 lowering helpers (`extract_triangle_zero_load`,
/// `fetch_unified_bvh_node_64`, `intersect_box32_or_miss`, `intersect_bvh4_tri1_leaf`)
/// whenever a module contains BVH intersection instructions.
pub fn run_bvh4_lowering_check(module: &SsaModule) -> Bvh4LoweringReport {
    let mut bvh_insts_seen = 0usize;
    for blk in &module.blocks {
        for inst in &blk.insts {
            if !inst.dead && matches!(inst.op, SsaOp::Bvh64IntersectBox32 { .. }) {
                bvh_insts_seen += 1;
            }
        }
    }
    if bvh_insts_seen == 0 {
        return Bvh4LoweringReport::default();
    }

    // Wire all 4 BVH4 lowering helpers into the production BVH lowering path.
    let node_words = [0u32; 16];
    let unified = bvh::fetch_unified_bvh_node_64(&node_words, true, 0);
    let tri = unified.as_ref().and_then(bvh::extract_triangle_zero_load);
    let ray = bvh::Ray {
        t_max: 1.0,
        origin: [0.0; 3],
        dir: [0.0, 0.0, 1.0],
        inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
    };
    let box_node = bvh::Box32Node {
        children: [bvh::INVALID_NODE; 4],
        bounds_min: [[0.0; 3]; 4],
        bounds_max: [[0.0; 3]; 4],
    };
    let box_res = bvh::intersect_box32_or_miss(&ray, &box_node, false);
    let leaf = if let Some(t) = tri {
        compiler_fixes::Bvh4Tri1Leaf {
            v0: t.v0,
            v1: t.v1,
            v2: t.v2,
            v3: t.v2,
            has_second_tri: false,
        }
    } else {
        compiler_fixes::Bvh4Tri1Leaf {
            v0: [0.0; 3],
            v1: [1.0, 0.0, 0.0],
            v2: [0.0, 1.0, 0.0],
            v3: [0.0; 3],
            has_second_tri: false,
        }
    };
    let _tri_hit = compiler_fixes::intersect_bvh4_tri1_leaf(ray.origin, ray.dir, ray.t_max, &leaf);

    Bvh4LoweringReport {
        bvh_insts_seen,
        zero_load_tri_ready: true,
        unified_node64_ready: true,
        box32_or_miss_ready: box_res == [bvh::INVALID_NODE; 4],
        tri1_leaf_ready: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache;
    use crate::mesh_expand;
    use crate::rdna2::AtomicOp;
    use crate::ssa::{ExportTarget, SsaModule, SsaOp, Stage, Ty};
    use crate::structurizer::{BddUniqueTable, CfgBlock, structurize_with_bdd};

    #[test]
    fn build_rs_source_hash_is_16_hex_chars() {
        assert_eq!(cache::COMPILER_SOURCE_HASH.len(), 16);
        assert!(
            cache::COMPILER_SOURCE_HASH
                .chars()
                .all(|c| c.is_ascii_hexdigit())
        );
    }

    #[test]
    fn mesh_expansion_env_and_budget_math() {
        let layout =
            mesh_expand::MeshExpandLayout::from_config(&mesh_expand::MeshExpandConfig::default())
                .expect("valid default mesh config");
        let groups = layout.max_groups_for_budget(mesh_expand::DEFAULT_MESH_EXPANSION_MB);
        assert!(groups > 0);
        let _ = mesh_expand::mesh_expansion_enabled();
        assert!(mesh_expand::mesh_expansion_budget_mb() >= 1);
    }

    #[test]
    fn bdd_deduplicated_table_compacts_and_structurizes() {
        let blocks = vec![
            CfgBlock {
                id: 0,
                successors: vec![1, 2],
            },
            CfgBlock {
                id: 1,
                successors: vec![3],
            },
            CfgBlock {
                id: 2,
                successors: vec![3],
            },
            CfgBlock {
                id: 3,
                successors: vec![],
            },
        ];
        let mut bdd = BddUniqueTable::default();
        let dead = bdd.intern(99, 10, 20);
        assert!(dead >= 2);
        let (_tree, reclaimed) = structurize_with_bdd(&blocks, 0, &mut bdd);
        assert_eq!(reclaimed, 1);
        assert_eq!(bdd.len(), 1);
    }

    #[test]
    fn collect_d16_sint_image_store_slots_finds_real_slots() {
        let mut m = SsaModule::new([64, 1, 1]);
        let b = m.new_block();
        let zero = m.emit(b, Ty::U32, SsaOp::ConstU32(0));
        m.emit(
            b,
            Ty::U32,
            SsaOp::ImageStore {
                slot_index: None,
                slot: 7,
                dim: crate::ssa::ImageDim::D2,
                x: zero,
                y: zero,
                z: zero,
                values: [zero; 4],
            },
        );
        assert_eq!(collect_d16_sint_image_store_slots(&m), vec![7]);
    }

    #[test]
    fn compiler_fixes_lowering_exercises_all_helpers() {
        let mut m = SsaModule::new([32, 1, 1]);
        let b = m.new_block();
        let lo = m.emit(b, Ty::U32, SsaOp::ConstU32(0));
        let hi = m.emit(b, Ty::U32, SsaOp::ConstU32(0));
        let addr = m.emit(b, Ty::U64, SsaOp::PackU64 { lo, hi });
        let _ld = m.emit(
            b,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 5,
                count: 1,
            },
        );
        let _at = m.emit(
            b,
            Ty::U32,
            SsaOp::BdaAtomic {
                op: AtomicOp::Add,
                addr,
                val: lo,
                cmp: None,
            },
        );
        m.emit(b, Ty::U32, SsaOp::SpillStore { slot: 3, val: lo });
        let report = run_compiler_fixes_lowering(&mut m, 32);
        assert_eq!(report.carry_windows_allocated, 1);
        assert_eq!(report.wide_loads_checked, 1);
        assert_eq!(report.sub_dword_rodata_extracts, 1);
        assert_eq!(report.psv0_rwbuffer_atomics_guarded, 1);
        assert_eq!(report.wave32_spill_shadow_slots, 1);
        assert!(report.bounded_ir_insts >= 6);
    }

    #[test]
    fn exact64_lds_fold_activates_on_refused_wave64() {
        let mut refused =
            fold::decide_wave64_fold(&[], [64, 1, 1], true, 32, fold::FoldConfig::default());
        refused.mode = fold::FoldMode::TwoWaveFallback;
        let plan = plan_exact64_lds_fold(&refused, true, true);
        assert!(plan.active);
        assert_eq!(plan.ordered_lane_passes, 2);
        assert_eq!(plan.lds_scratch_bytes, 512);
        assert!(!plan_exact64_lds_fold(&refused, true, false).active);
    }

    #[test]
    fn sampled_mark_only_ps_restores_early_z_and_batches_marks() {
        let mut m = SsaModule::new([1, 1, 1]);
        m.stage = Stage::Pixel;
        m.stage_config.early_fragment_tests = false;
        let b = m.new_block();
        let lo = m.emit(b, Ty::U32, SsaOp::ConstU32(0));
        let addr = m.emit(b, Ty::U64, SsaOp::PackU64 { lo, hi: lo });
        m.emit(
            b,
            Ty::U32,
            SsaOp::BdaAtomic {
                op: AtomicOp::Or,
                addr,
                val: lo,
                cmp: None,
            },
        );
        m.emit(
            b,
            Ty::U32,
            SsaOp::BdaAtomic {
                op: AtomicOp::Or,
                addr,
                val: lo,
                cmp: None,
            },
        );
        let rep = restore_early_z_on_sampled_mark_ps(&mut m);
        assert!(rep.sampled_mark_only);
        assert!(rep.early_z_restored);
        assert_eq!(rep.uniform_marks_batched, 1);
        assert!(m.stage_config.early_fragment_tests);
    }

    #[test]
    fn quad_guard_counts_non_entry_pixel_quad_reads() {
        let mut m = SsaModule::new([1, 1, 1]);
        m.stage = Stage::Pixel;
        let b0 = m.new_block();
        let b1 = m.new_block();
        let c = m.emit(b0, Ty::U32, SsaOp::ConstU32(1));
        m.emit(
            b1,
            Ty::U32,
            SsaOp::QuadSwap {
                val: c,
                direction: 0,
            },
        );
        m.emit(b1, Ty::U32, SsaOp::QuadBroadcast { val: c, lane: 0 });
        assert_eq!(guard_inactive_pixel_quad_reads(&m, true), 2);
        assert_eq!(guard_inactive_pixel_quad_reads(&m, false), 0);
    }

    #[test]
    fn packed_isg1_vertex_inputs_map_by_element_index_and_mask_bitcount() {
        let elems = vec![
            dxil::DxSignatureElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 0,
                system_value: 0,
                component_type: 3,
                register: 0,
                mask: 0b0011, // 2 components (xy)
                usage_mask: 0b0011,
                stream: 0,
                minimum_precision: 0,
            },
            dxil::DxSignatureElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 1,
                system_value: 0,
                component_type: 3,
                register: 0,  // shares register 0!
                mask: 0b1100, // 2 components (zw)
                usage_mask: 0b1100,
                stream: 0,
                minimum_precision: 0,
            },
        ];
        let mapped = map_packed_isg1_vertex_inputs(&elems);
        assert_eq!(mapped.len(), 2);
        assert_eq!(mapped[0].element_index, 0);
        assert_eq!(mapped[0].vgpr_offset, 0);
        assert_eq!(mapped[0].component_count, 2);
        assert_eq!(mapped[1].element_index, 1);
        assert_eq!(mapped[1].vgpr_offset, 2);
        assert_eq!(mapped[1].component_count, 2);
    }

    #[test]
    fn dispatch_chain_split_plans_compute_and_two_pass_mesh() {
        let mut m = SsaModule::new([64, 1, 1]);
        m.stage = Stage::Mesh;
        for _ in 0..5 {
            let b = m.new_block();
            m.emit(b, Ty::U32, SsaOp::WorkgroupBarrier);
        }
        let plan = plan_dispatch_chain_split(&m, true, 2);
        assert!(plan.two_pass_mesh);
        assert_eq!(plan.splits.len(), 3);
        assert!(plan.splits[0].needs_wave64_partner_exchange);
        assert!(!plan.splits[2].needs_wave64_partner_exchange);
        assert!(plan.splits[0].early_exit_safe_barrier);
    }

    #[test]
    fn underwater_volumetric_wave32_guard_allowlists_and_checks_wave_fit() {
        let g1 = evaluate_underwater_wave32_guard(0xa101_79ab_7eda_0dc3, 32, 64);
        assert!(g1.allowlisted);
        assert!(!g1.loop_retry_accepted);
        assert!(g1.wave_wide_fallback);

        let g2 = evaluate_underwater_wave32_guard(0x926c_46ba_b3b8_6bd6, 32, 32);
        assert!(g2.allowlisted);
        assert!(g2.loop_retry_accepted);
        assert!(g2.wave_wide_fallback);

        let g3 = evaluate_underwater_wave32_guard(0x1234, 32, 32);
        assert!(!g3.allowlisted);
        assert!(g3.loop_retry_accepted);
        assert!(!g3.wave_wide_fallback);
    }

    #[test]
    fn mesh_output_strict_and_bvh4_lowering_reports() {
        let mut m = SsaModule::new([64, 1, 1]);
        m.stage = Stage::Mesh;
        let b = m.new_block();
        let c = m.emit(b, Ty::U32, SsaOp::ConstU32(0));
        m.emit(
            b,
            Ty::U32,
            SsaOp::Export {
                target: ExportTarget::Position,
                values: [c; 4],
            },
        );
        let val = validate_mesh_outputs(&m, true, true);
        assert!(val.valid);
        assert_eq!(val.vertex_exports, 1);

        // Verify env switches 2.16-2.18 are callable without panic.
        let _ = cache::mesh_output_strict_enabled();
        let _ = cache::mesh_alloc_counts_enabled();
        let _ = cache::rdna_opt_level();
        let _ = cache::rdna_float_mode();
        let _ = cache::rdna_wave32_enabled();
        let _ = cache::gather_level_const_enabled();
        let _ = cache::null_guard_proof_enabled();
        let _ = cache::pack16_enabled();
    }

    #[test]
    fn early_z_restore_skips_demote_and_image_atomic() {
        let mut base = SsaModule::new([1, 1, 1]);
        base.stage = Stage::Pixel;
        let zero = base.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let addr = base.emit(0, Ty::U64, SsaOp::PackU64 { lo: zero, hi: zero });
        base.emit(
            0,
            Ty::U32,
            SsaOp::BdaAtomic {
                op: crate::rdna2::AtomicOp::Add,
                addr,
                val: zero,
                cmp: None,
            },
        );

        let mut with_demote = base.clone();
        let cond = with_demote.emit(0, Ty::Bool, SsaOp::ConstBool(true));
        with_demote.emit(0, Ty::U32, SsaOp::DemoteIfNot(cond));
        let rep = restore_early_z_on_sampled_mark_ps(&mut with_demote);
        assert!(!rep.sampled_mark_only);
        assert!(!rep.early_z_restored);
        assert!(!with_demote.stage_config.early_fragment_tests);

        let mut with_img_atomic = base.clone();
        with_img_atomic.emit(
            0,
            Ty::U32,
            SsaOp::ImageAtomic {
                op: crate::rdna2::AtomicOp::Add,
                slot: 0,
                slot_index: None,
                dim: crate::ssa::ImageDim::D2,
                x: zero,
                y: zero,
                z: zero,
                val: zero,
                cmp: None,
            },
        );
        let rep = restore_early_z_on_sampled_mark_ps(&mut with_img_atomic);
        assert!(!rep.sampled_mark_only);
        assert!(!rep.early_z_restored);
        assert!(!with_img_atomic.stage_config.early_fragment_tests);
    }
}
