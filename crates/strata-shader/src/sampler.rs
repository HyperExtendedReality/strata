//! Sampler variants (1D/2D/3D/Cube/CubeArray/2DArray, `_c`, `_d`, `_l`, `_b`,
//! `_o`, `_cl`, `_lz`, `gather4`, `get_lod`, `get_resinfo`) and GFX10 Cube-map
//! projection + Cube LOD math (`v_cubeid_f32`, `v_cubesc_f32`, `v_cubetc_f32`,
//! `v_cubema_f32`).

use crate::fast_hash::{HashMap, HashSet};

use crate::rdna2::CmpOp;
use crate::ssa::{SsaModule, SsaOp, Terminator, ValueId};

/// SPIR-V `SPV_EXT_descriptor_indexing` capability (`ShaderNonUniform`).
pub const SPV_CAP_SHADER_NON_UNIFORM: u32 = 5301;
/// SPIR-V `SPV_EXT_descriptor_indexing` decoration (`NonUniform`).
pub const SPV_DEC_NON_UNIFORM: u32 = 5300;

/// Metadata for a single `NonUniformEXT` descriptor index decoration produced
/// when collapsing a sampler waterfall loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NonUniformTag {
    /// The divergent per-lane descriptor index SSA value (formerly fed into
    /// `v_readfirstlane_b32`).
    pub index_value: ValueId,
    /// SPIR-V capability required (`SPV_CAP_SHADER_NON_UNIFORM = 5301`).
    pub capability: u32,
    /// SPIR-V decoration to apply (`SPV_DEC_NON_UNIFORM = 5300`).
    pub decoration: u32,
}

/// Summary of a single collapsed RDNA2 sampler waterfall loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollapsedWaterfall {
    pub header_block: usize,
    pub continue_block: usize,
    pub merge_block: usize,
    /// `WaveReadFirstLane` instructions eliminated in this loop.
    pub eliminated_first_lanes: Vec<ValueId>,
    /// Image/sampler operations de-scalarized inside this loop.
    pub image_ops: Vec<ValueId>,
    /// `NonUniformEXT` tags to emit for the divergent index values.
    pub non_uniform_tags: Vec<NonUniformTag>,
}

/// Result of running [`rewrite_sampler_waterfalls`] on an [`SsaModule`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct WaterfallRewriteReport {
    pub rewritten_loops: Vec<CollapsedWaterfall>,
    /// Required SPIR-V capabilities (`SPV_CAP_SHADER_NON_UNIFORM` when non-empty).
    pub required_capabilities: Vec<u32>,
    /// All `NonUniformEXT` decorations across rewritten loops.
    pub non_uniform_tags: Vec<NonUniformTag>,
}

fn is_image_or_sampler_op(op: &SsaOp) -> bool {
    matches!(
        op,
        SsaOp::ImageSample { .. }
            | SsaOp::ImageSampleDref { .. }
            | SsaOp::ImageGather { .. }
            | SsaOp::ImageFetch { .. }
            | SsaOp::ImageQuerySize { .. }
            | SsaOp::ImageQueryLod { .. }
            | SsaOp::ImageStore { .. }
            | SsaOp::ImageAtomic { .. }
    )
}

#[derive(Debug, Clone)]
struct WaterfallCandidate {
    header_block: usize,
    body_block: usize,
    continue_block: usize,
    merge_block: usize,
    loop_blocks: Vec<usize>,
    first_lanes: Vec<(ValueId, ValueId)>,
    image_ops: Vec<ValueId>,
}

/// Collects all blocks belonging to a natural structured loop starting at
/// `body_block` and bounded by `merge_block`.
pub(crate) fn collect_loop_blocks(
    module: &SsaModule,
    header_block: usize,
    body_block: usize,
    continue_block: usize,
    merge_block: usize,
) -> Vec<usize> {
    let mut visited = HashSet::default();
    let mut stack = vec![body_block];
    visited.insert(header_block);
    while let Some(b) = stack.pop() {
        if b == merge_block || b >= module.blocks.len() || !visited.insert(b) {
            continue;
        }
        for succ in module.blocks[b].term.successors() {
            if succ != merge_block && succ != header_block {
                stack.push(succ);
            }
        }
    }
    visited.insert(continue_block);
    let mut blocks: Vec<usize> = visited.into_iter().collect();
    blocks.sort_unstable();
    blocks
}

fn find_waterfall_candidates(module: &SsaModule) -> Vec<WaterfallCandidate> {
    let mut candidates = Vec::new();
    for (bi, block) in module.blocks.iter().enumerate() {
        let Terminator::Loop {
            body,
            merge,
            continue_block,
            ..
        } = block.term
        else {
            continue;
        };
        if continue_block >= module.blocks.len() || body >= module.blocks.len() {
            continue;
        }
        let Terminator::BackEdge {
            cond: Some(_),
            header,
            exit,
        } = module.blocks[continue_block].term
        else {
            continue;
        };
        if header != bi || exit != merge {
            continue;
        }

        let loop_blocks = collect_loop_blocks(module, bi, body, continue_block, merge);
        let mut first_lanes = Vec::new();
        let mut image_ops = Vec::new();
        for &lb in &loop_blocks {
            for inst in &module.blocks[lb].insts {
                if inst.dead {
                    continue;
                }
                match inst.op {
                    SsaOp::WaveReadFirstLane(src) => first_lanes.push((inst.id, src)),
                    ref op if is_image_or_sampler_op(op) => image_ops.push(inst.id),
                    _ => {}
                }
            }
        }
        if !first_lanes.is_empty() && !image_ops.is_empty() {
            candidates.push(WaterfallCandidate {
                header_block: bi,
                body_block: body,
                continue_block,
                merge_block: merge,
                loop_blocks,
                first_lanes,
                image_ops,
            });
        }
    }
    candidates
}

/// Detects RDNA2 sampler waterfall loops (`v_readfirstlane_b32` +
/// `s_and_saveexec_b64` + `s_cbranch_execnz` around `image_sample*`) that can
/// be de-scalarized using `NonUniformEXT` descriptor indexing.
///
/// Returns the number of candidate waterfall loops found in `module`.
pub fn detect_sampler_waterfalls(module: &SsaModule) -> usize {
    find_waterfall_candidates(module).len()
}

/// IR rewrite pass that collapses RDNA2 `v_readfirstlane_b32` +
/// `s_and_saveexec_b64` + `s_cbranch_execnz` descriptor waterfall loops into
/// straight-line `NonUniformEXT` (`SPV_CAP_SHADER_NON_UNIFORM = 5301`,
/// `SPV_DEC_NON_UNIFORM = 5300`) indexing.
///
/// For each detected waterfall loop:
/// 1. Replaces `WaveReadFirstLane(src)` with its divergent per-lane operand
///    `src` and marks the `WaveReadFirstLane` dead.
/// 2. Records `NonUniformTag { index_value: src, capability: 5301, decoration: 5300 }`.
/// 3. Collapses loop-carried `Phi` nodes in the header to their preheader
///    incoming value.
/// 4. Collapses tautological `Cmp(Eq, src, src)` lane-match guards (from
///    `s_and_saveexec_b64`) into `ConstBool(true)` and folds guarded
///    `BranchCond` terminators to straight-line `Branch(true_block)`.
/// 5. Rewrites `Terminator::Loop` -> `Terminator::Branch(body)` and
///    `Terminator::BackEdge` -> `Terminator::Branch(merge)` so the sampler
///    executes straight-line once.
pub fn rewrite_sampler_waterfalls(module: &mut SsaModule) -> WaterfallRewriteReport {
    let candidates = find_waterfall_candidates(module);
    if candidates.is_empty() {
        return WaterfallRewriteReport::default();
    }

    let mut report = WaterfallRewriteReport::default();
    let mut repl: HashMap<ValueId, ValueId> = HashMap::default();

    for cand in candidates {
        let mut tags = Vec::new();
        let mut eliminated = Vec::new();
        let mut tagged_vals = HashSet::default();

        // 1. De-scalarize WaveReadFirstLane(src) -> src and tag src as NonUniformEXT.
        for &(fl_id, src) in &cand.first_lanes {
            repl.insert(fl_id, src);
            eliminated.push(fl_id);
            if tagged_vals.insert(src) {
                let tag = NonUniformTag {
                    index_value: src,
                    capability: SPV_CAP_SHADER_NON_UNIFORM,
                    decoration: SPV_DEC_NON_UNIFORM,
                };
                tags.push(tag);
                report.non_uniform_tags.push(tag);
            }
        }

        // Mark WaveReadFirstLane instructions dead.
        for &lb in &cand.loop_blocks {
            for inst in &mut module.blocks[lb].insts {
                if !inst.dead && matches!(inst.op, SsaOp::WaveReadFirstLane(_)) {
                    inst.dead = true;
                }
            }
        }

        // 2. Collapse loop-carried Phis in header_block to their preheader incoming value.
        for inst in &mut module.blocks[cand.header_block].insts {
            if inst.dead {
                continue;
            }
            if let SsaOp::Phi { ref incoming } = inst.op {
                if let Some(&(_, preheader_val)) = incoming
                    .iter()
                    .find(|&&(pred, _)| pred != cand.continue_block)
                {
                    repl.insert(inst.id, preheader_val);
                    inst.dead = true;
                }
            }
        }

        // 3. Collapse loop header and back-edge terminators to straight-line branches.
        module.blocks[cand.header_block].term = Terminator::Branch(cand.body_block);
        module.blocks[cand.continue_block].term = Terminator::Branch(cand.merge_block);

        // 4. Fold tautological lane-match Cmp(Eq, x, x) and s_and_saveexec_b64 BranchCond guards.
        let mut always_true_conds: HashSet<ValueId> = HashSet::default();
        for &lb in &cand.loop_blocks {
            for inst in &mut module.blocks[lb].insts {
                if inst.dead {
                    continue;
                }
                crate::opt::rewrite_operands(&mut inst.op, &repl);
                if let SsaOp::Cmp {
                    op: CmpOp::Eq,
                    a,
                    b,
                    ..
                } = inst.op
                {
                    if a == b {
                        inst.op = SsaOp::ConstBool(true);
                        always_true_conds.insert(inst.id);
                    }
                }
            }
            if let Terminator::BranchCond {
                cond,
                true_block,
                merge_block,
                ..
            } = module.blocks[lb].term
            {
                let resolved_cond = crate::opt::resolve(&repl, cond);
                if always_true_conds.contains(&resolved_cond) {
                    module.blocks[lb].term = Terminator::Branch(true_block);
                    // Simplify Phis in the inner merge_block to take the true_block incoming value.
                    if merge_block < module.blocks.len() {
                        for inst in &mut module.blocks[merge_block].insts {
                            if inst.dead {
                                continue;
                            }
                            if let SsaOp::Phi { ref incoming } = inst.op {
                                if let Some(&(_, taken_val)) =
                                    incoming.iter().find(|&&(pred, _)| pred == true_block)
                                {
                                    repl.insert(inst.id, taken_val);
                                    inst.dead = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        report.rewritten_loops.push(CollapsedWaterfall {
            header_block: cand.header_block,
            continue_block: cand.continue_block,
            merge_block: cand.merge_block,
            eliminated_first_lanes: eliminated,
            image_ops: cand.image_ops,
            non_uniform_tags: tags,
        });
    }

    // 5. Propagate all replacements across the entire module.
    for block in &mut module.blocks {
        for inst in &mut block.insts {
            if !inst.dead {
                crate::opt::rewrite_operands(&mut inst.op, &repl);
            }
        }
        if let Some(cond) = block.term.cond_mut() {
            *cond = crate::opt::resolve(&repl, *cond);
        }
    }

    if !report.non_uniform_tags.is_empty() {
        report
            .required_capabilities
            .push(SPV_CAP_SHADER_NON_UNIFORM);
    }

    report
}

/// Full set of MIMG sampling / query variants in GFX10.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleModifiers {
    pub compare: bool,      // _c
    pub derivatives: bool,  // _d
    pub explicit_lod: bool, // _l
    pub bias: bool,         // _b
    pub offset: bool,       // _o
    pub clamp: bool,        // _cl
    pub lod_zero: bool,     // _lz
    pub gather4: bool,      // image_gather4*
    pub get_lod: bool,      // image_get_lod
    pub resinfo: bool,      // image_get_resinfo
}

impl SampleModifiers {
    /// Decode GFX10 MIMG opcode (`0x00..=0x7F`) into structured sampling modifiers.
    pub fn from_mimg_opcode(op: u8) -> Option<Self> {
        let mut m = Self {
            compare: false,
            derivatives: false,
            explicit_lod: false,
            bias: false,
            offset: false,
            clamp: false,
            lod_zero: false,
            gather4: false,
            get_lod: false,
            resinfo: false,
        };
        match op {
            0x0e => {
                m.resinfo = true;
                Some(m)
            }
            0x60 => {
                m.get_lod = true;
                Some(m)
            }
            0x20..=0x3f => {
                let sub = op - 0x20;
                m.offset = (sub & 0x10) != 0;
                m.compare = (sub & 0x08) != 0;
                match sub & 0x07 {
                    0 => {}
                    1 => m.clamp = true,
                    2 => m.derivatives = true,
                    3 => {
                        m.derivatives = true;
                        m.clamp = true;
                    }
                    4 => m.explicit_lod = true,
                    5 => m.bias = true,
                    6 => {
                        m.bias = true;
                        m.clamp = true;
                    }
                    7 => m.lod_zero = true,
                    _ => unreachable!(),
                }
                Some(m)
            }
            0x40..=0x5f => {
                m.gather4 = true;
                let sub = op - 0x40;
                m.offset = (sub & 0x10) != 0;
                m.compare = (sub & 0x08) != 0;
                match sub & 0x07 {
                    0 => {}
                    1 => m.clamp = true,
                    4 => m.explicit_lod = true,
                    5 => m.bias = true,
                    6 => {
                        m.bias = true;
                        m.clamp = true;
                    }
                    7 => m.lod_zero = true,
                    _ => {}
                }
                Some(m)
            }
            _ => None,
        }
    }
}

/// Result of GFX10 cube-map face selection (`v_cubeid`/`v_cubesc`/`v_cubetc`/`v_cubema`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubeProjection {
    pub face_id: f32,
    pub sc: f32,
    pub tc: f32,
    pub ma: f32,
    pub uv: [f32; 2],
}

/// Evaluate AMD GFX10 cube-map instructions `(v_cubeid, v_cubesc, v_cubetc, v_cubema)`
/// and compute normalized face UV coordinates.
pub fn eval_cube_projection(x: f32, y: f32, z: f32) -> CubeProjection {
    let ax = x.abs();
    let ay = y.abs();
    let az = z.abs();
    let (face_id, sc, tc, ma) = if az >= ax && az >= ay {
        if z < 0.0 {
            (5.0, -x, -y, -2.0 * z)
        } else {
            (4.0, x, -y, 2.0 * z)
        }
    } else if ay >= ax {
        if y < 0.0 {
            (3.0, x, -z, -2.0 * y)
        } else {
            (2.0, x, z, 2.0 * y)
        }
    } else if x < 0.0 {
        (1.0, z, -y, -2.0 * x)
    } else {
        (0.0, -z, -y, 2.0 * x)
    };
    let inv_ma = if ma.abs() > 1e-20 {
        1.0 / ma.abs()
    } else {
        0.0
    };
    CubeProjection {
        face_id,
        sc,
        tc,
        ma,
        uv: [sc * inv_ma + 0.5, tc * inv_ma + 0.5],
    }
}

/// Compute cube-map LOD from face-space derivatives `(ddx, ddy)` and face resolution `face_size`.
pub fn compute_cube_lod(ddx_uv: [f32; 2], ddy_uv: [f32; 2], face_size: f32) -> f32 {
    let sx = (ddx_uv[0] * face_size).hypot(ddx_uv[1] * face_size);
    let sy = (ddy_uv[0] * face_size).hypot(ddy_uv[1] * face_size);
    let rho = sx.max(sy).max(1e-8);
    rho.log2().max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_mimg_sampler_variants_and_cube_lod() {
        let m = SampleModifiers::from_mimg_opcode(0x2c).unwrap(); // image_sample_c_l
        assert!(m.compare && m.explicit_lod && !m.gather4);
        let g = SampleModifiers::from_mimg_opcode(0x47).unwrap(); // image_gather4_lz
        assert!(g.gather4 && g.lod_zero);

        let proj = eval_cube_projection(0.0, 0.0, 2.0);
        assert_eq!(proj.face_id, 4.0);
        assert!((proj.uv[0] - 0.5).abs() < 1e-6);
        assert!((proj.uv[1] - 0.5).abs() < 1e-6);

        let lod = compute_cube_lod([0.0625, 0.0], [0.0, 0.0625], 256.0);
        assert!((lod - 4.0).abs() < 1e-5); // 0.0625 * 256 = 16 -> log2(16) = 4
    }

    /// Builds an SSA module representing an RDNA2 sampler waterfall loop:
    /// entry(0) -> header(1) -> body(2) -> continue(3) -> merge(4)
    /// with `v_readfirstlane_b32`, `v_cmp_eq_u32` + `s_and_saveexec_b64` guard,
    /// `image_sample`, and `s_cbranch_execnz` back-edge.
    fn build_waterfall_module() -> (SsaModule, ValueId, ValueId) {
        use crate::rdna2::CmpType;
        use crate::ssa::{ImageDim, SampleExt, SsaBlock, Ty};

        let mut m = SsaModule::new([64, 1, 1]);
        // Block 0 (entry): divergent per-lane descriptor index & UV coords
        let idx = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
        let u = m.emit(0, Ty::F32, SsaOp::ConstF32(0.5f32.to_bits()));
        let v = m.emit(0, Ty::F32, SsaOp::ConstF32(0.5f32.to_bits()));
        let w = m.emit(0, Ty::F32, SsaOp::ConstF32(0.0f32.to_bits()));
        let base_lo = m.emit(0, Ty::U32, SsaOp::ConstU32(0x1000));
        let zero = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let addr = m.emit(
            0,
            Ty::U64,
            SsaOp::PackU64 {
                lo: base_lo,
                hi: zero,
            },
        );
        m.blocks[0].term = Terminator::Branch(1);

        // Blocks 1..=4
        for id in 1..=4 {
            m.blocks.push(SsaBlock {
                id,
                insts: Vec::new(),
                term: Terminator::Return,
            });
        }

        // Block 1 (loop header): Loop { body: 2, merge: 4, continue_block: 3 }
        let cond_init = m.emit(0, Ty::Bool, SsaOp::ConstBool(true));
        let loop_active = m.emit(
            1,
            Ty::Bool,
            SsaOp::Phi {
                incoming: vec![(0, cond_init), (3, cond_init)],
            },
        );
        m.blocks[1].term = Terminator::Loop {
            cond: Some(loop_active),
            body: 2,
            merge: 4,
            continue_block: 3,
        };

        // Block 2 (body): v_readfirstlane_b32 + v_cmp_eq_u32 + s_and_saveexec_b64 + image_sample
        let first_lane = m.emit(2, Ty::U32, SsaOp::WaveReadFirstLane(idx));
        let lane_match = m.emit(
            2,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Eq,
                ty: CmpType::U32,
                a: first_lane,
                b: idx,
            },
        );
        let texel = m.emit(
            2,
            Ty::U32x4,
            SsaOp::ImageSample {
                slot_index: None,
                slot: 0,
                dim: ImageDim::D2,
                u,
                v,
                w,
                lod: None,
                bias: None,
                implicit: false,
                ext: SampleExt::default(),
            },
        );
        let r = m.emit(2, Ty::U32, SsaOp::ExtractLane(texel, 0));
        let out_val = m.emit(2, Ty::U32, SsaOp::AddU32(r, first_lane));
        m.blocks[2].term = Terminator::BranchCond {
            cond: lane_match,
            true_block: 3,
            false_block: 3,
            merge_block: 3,
        };

        // Block 3 (continue / latch): s_cbranch_execnz -> header(1) or exit(4)
        let rem_exec = m.emit(3, Ty::Bool, SsaOp::LogicalNot(lane_match));
        m.blocks[3].term = Terminator::BackEdge {
            cond: Some(rem_exec),
            header: 1,
            exit: 4,
        };

        // Block 4 (merge): store sampled result
        m.emit(
            4,
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset: 0,
                values: vec![out_val],
            },
        );
        m.blocks[4].term = Terminator::Return;

        (m, idx, first_lane)
    }

    #[test]
    fn detects_and_rewrites_sampler_waterfall_with_non_uniform_tags() {
        let (mut m, idx, first_lane) = build_waterfall_module();
        assert_eq!(detect_sampler_waterfalls(&m), 1);

        let report = rewrite_sampler_waterfalls(&mut m);
        assert_eq!(report.rewritten_loops.len(), 1);
        assert_eq!(
            report.required_capabilities,
            vec![SPV_CAP_SHADER_NON_UNIFORM]
        );
        assert_eq!(
            report.non_uniform_tags,
            vec![NonUniformTag {
                index_value: idx,
                capability: SPV_CAP_SHADER_NON_UNIFORM,
                decoration: SPV_DEC_NON_UNIFORM,
            }]
        );
        assert_eq!(
            report.rewritten_loops[0].eliminated_first_lanes,
            vec![first_lane]
        );
        assert_eq!(report.rewritten_loops[0].image_ops.len(), 1);

        // Control flow is collapsed to straight-line branches.
        assert_eq!(m.blocks[1].term, Terminator::Branch(2));
        assert_eq!(m.blocks[2].term, Terminator::Branch(3));
        assert_eq!(m.blocks[3].term, Terminator::Branch(4));

        // WaveReadFirstLane is dead and no waterfalls remain.
        assert_eq!(detect_sampler_waterfalls(&m), 0);
        assert!(
            !m.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| !i.dead && matches!(i.op, SsaOp::WaveReadFirstLane(_)))
        );
    }

    #[test]
    fn opt_pipeline_collapses_sampler_waterfall_and_tracks_stats() {
        let (mut m, _idx, _first_lane) = build_waterfall_module();
        let stats = crate::opt::optimize(&mut m);
        assert_eq!(stats.collapsed_waterfalls, 1);
        assert!(!m.blocks.iter().any(|b| matches!(
            b.term,
            Terminator::Loop { .. } | Terminator::BackEdge { .. }
        )));
        assert!(
            !m.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| !i.dead && matches!(i.op, SsaOp::WaveReadFirstLane(_)))
        );
    }

    #[test]
    fn collapsed_waterfall_emits_shader_non_uniform_cap_and_decoration() {
        let (mut m, idx, _first_lane) = build_waterfall_module();
        let stats = crate::opt::optimize(&mut m);
        assert_eq!(stats.collapsed_waterfalls, 1);
        assert!(m.non_uniform_values.contains(&idx));
        let spv = crate::spirv::emit_spirv(&m);
        let mut has_cap = false;
        let mut has_dec = false;
        let mut i = 5usize;
        while i < spv.len() {
            let w = spv[i];
            let len = (w >> 16) as usize;
            let op = (w & 0xFFFF) as u16;
            assert!(len > 0 && i + len <= spv.len());
            if op == 17 && len == 2 && spv[i + 1] == SPV_CAP_SHADER_NON_UNIFORM {
                has_cap = true;
            }
            if op == 71 && len == 3 && spv[i + 2] == SPV_DEC_NON_UNIFORM {
                has_dec = true;
            }
            i += len;
        }
        assert!(has_cap, "expected OpCapability ShaderNonUniform (5301)");
        assert!(has_dec, "expected OpDecorate <id> NonUniform (5300)");
    }

    #[test]
    fn straight_line_readfirstlane_without_loop_is_not_a_waterfall() {
        use crate::ssa::Ty;
        let mut m = SsaModule::new([64, 1, 1]);
        let tid = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
        let _fl = m.emit(0, Ty::U32, SsaOp::WaveReadFirstLane(tid));
        assert_eq!(detect_sampler_waterfalls(&m), 0);
        let report = rewrite_sampler_waterfalls(&mut m);
        assert!(report.rewritten_loops.is_empty());
        assert!(report.required_capabilities.is_empty());
    }
}
