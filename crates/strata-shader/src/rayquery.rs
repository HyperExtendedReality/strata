//! Hardware `SPV_KHR_ray_query` loop detection & lifting descriptor for RDNA2
//! inline ray-tracing traversal loops (`image_bvh64_intersect_ray`).
//!
//! Recognises console inline `RayQuery` traversal loops in decoded RDNA2
//! instruction streams and classifies them for lifting to Vulkan
//! `VK_KHR_ray_query` (`OpRayQueryInitializeKHR` / `OpRayQueryProceedKHR`).
//! This scan screens candidates. A replacement also needs proven ray inputs,
//! memory effects, and a value for every register live past the loop.

use crate::fast_hash::{HashMap, HashSet};
use std::collections::BTreeSet;

use crate::rdna2::{DecodedInst, Inst};
use crate::ssa::{SsaModule, SsaOp, Terminator, Ty, ValueId};

/// `SPV_KHR_ray_query` SPIR-V capability and opcode constants.
pub const CAP_RAY_QUERY_KHR: u32 = 4472;
pub const EXT_RAY_QUERY_KHR: &str = "SPV_KHR_ray_query";
pub const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
pub const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
pub const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
pub const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
pub const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
pub const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;

/// Ray-query traversal template family (`image_bvh64_intersect_ray` vs
/// `image_bvh_intersect_ray`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RayQueryTemplate {
    TemplateABvh64,
    TemplateBBvh32,
}

/// `FrontBackTrack` and RDNA4 `AnyHit` `Proceed()` lifting configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontBackTrackConfig {
    /// When `false` (default), uses single-pass FrontBackTrack without a
    /// separate `t_max` pre-shrink pass. Set to `true` (or `STRATA_FBT_TWO_PASS=1`)
    /// to opt back into two-pass `t_max` pre-shrink.
    pub two_pass_tmax_preshrink: bool,
    pub mask_split: bool,
    /// Default-off on RDNA 4 to avoid closest-hit `AnyHit` `Proceed()` stalls.
    pub closest_hit_anyhit_proceed: bool,
    /// When `true` (`STRATA_RT_OMM=1` or `VK_EXT_opacity_micromap` active),
    /// resolved opaque/transparent OMM micro-triangles bypass shader `AnyHit`.
    pub opacity_micromap_bypass: bool,
}

impl Default for FrontBackTrackConfig {
    fn default() -> Self {
        Self {
            two_pass_tmax_preshrink: false,
            mask_split: true,
            closest_hit_anyhit_proceed: false,
            opacity_micromap_bypass: false,
        }
    }
}

impl FrontBackTrackConfig {
    /// Single-pass FrontBackTrack configuration (default).
    pub const fn single_pass() -> Self {
        Self {
            two_pass_tmax_preshrink: false,
            mask_split: true,
            closest_hit_anyhit_proceed: false,
            opacity_micromap_bypass: false,
        }
    }

    /// Two-pass `t_max` pre-shrink FrontBackTrack configuration.
    pub const fn two_pass() -> Self {
        Self {
            two_pass_tmax_preshrink: true,
            mask_split: true,
            closest_hit_anyhit_proceed: false,
            opacity_micromap_bypass: false,
        }
    }

    /// Reads `FrontBackTrackConfig` from environment (`STRATA_FBT_TWO_PASS=1`
    /// enables two-pass `t_max` pre-shrink; `STRATA_RT_OMM=1` enables OMM AnyHit bypass).
    pub fn from_env() -> Self {
        let two_pass =
            crate::envx::var_os("STRATA_FBT_TWO_PASS").is_some_and(|v| v != "0" && !v.is_empty());
        let omm_bypass =
            crate::envx::var_os("STRATA_RT_OMM").is_some_and(|v| v != "0" && !v.is_empty());
        Self {
            two_pass_tmax_preshrink: two_pass,
            opacity_micromap_bypass: omm_bypass,
            ..Self::default()
        }
    }

    /// Returns `true` when single-pass FrontBackTrack is active.
    #[inline]
    pub const fn is_single_pass(&self) -> bool {
        !self.two_pass_tmax_preshrink
    }
}

/// `SLOT_DXR_NORMALS` orthonormal tangent/bitangent basis synthesis from a
/// unit triangle normal (e.g. from `VK_KHR_ray_tracing_position_fetch`).
pub fn synthesize_orthonormal_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let sign = if n[2] >= 0.0 { 1.0f32 } else { -1.0f32 };
    let a = -1.0 / (sign + n[2]);
    let b = n[0] * n[1] * a;
    let t = [1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]];
    let bt = [b, sign + n[1] * n[1] * a, -n[1]];
    (t, bt)
}

/// Emits an opaque triangle closest-hit kernel for an explicitly mapped TLAS.
/// Push dwords contain the TLAS address, output address, origin xyz, t_min,
/// direction xyz, and t_max. The only result is the committed distance, or
/// t_max on miss. The caller supplies geometry and checks ray-query support.
pub fn compile_closest_hit_distance() -> Vec<u32> {
    let mut module = SsaModule::new([1, 1, 1]);
    let mut push = |slot| module.emit(0, Ty::U32, SsaOp::PushConstSgpr(slot));
    let [
        scene_lo,
        scene_hi,
        out_lo,
        out_hi,
        ox,
        oy,
        oz,
        t_min,
        dx,
        dy,
        dz,
        t_max,
    ] = std::array::from_fn(|i| push(i as u8));
    let [ox, oy, oz, t_min, dx, dy, dz, t_max] = [ox, oy, oz, t_min, dx, dy, dz, t_max]
        .map(|x| module.emit(0, Ty::F32, SsaOp::BitcastU32ToF32(x)));
    let tlas = module.emit(
        0,
        Ty::U64,
        SsaOp::PackU64 {
            lo: scene_lo,
            hi: scene_hi,
        },
    );
    let addr = module.emit(
        0,
        Ty::U64,
        SsaOp::PackU64 {
            lo: out_lo,
            hi: out_hi,
        },
    );
    let flags = module.emit(0, Ty::U32, SsaOp::ConstU32(1));
    let cull_mask = module.emit(0, Ty::U32, SsaOp::ConstU32(255));
    let t = module.emit(
        0,
        Ty::F32,
        SsaOp::RayQueryClosestHit {
            tlas,
            flags,
            cull_mask,
            ox,
            oy,
            oz,
            t_min,
            dx,
            dy,
            dz,
            t_max,
        },
    );
    let word = module.emit(0, Ty::U32, SsaOp::BitcastF32ToU32(t));
    module.emit(
        0,
        Ty::U32,
        SsaOp::BdaStore {
            addr,
            byte_offset: 0,
            values: vec![word],
        },
    );
    crate::spirv::emit_spirv(&module)
}

/// Recognized RDNA2 BVH traversal loop candidate for hardware `RayQuery` lifting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RayLoopCandidate {
    /// Dword PC of the first instruction in the traversal loop.
    pub loop_start_pc: usize,
    /// Dword PC of the back-edge branch instruction.
    pub back_edge_pc: usize,
    /// Instruction index of the `image_bvh64_intersect_ray` inside the loop.
    pub bvh_inst_index: usize,
    /// Destination VGPR base of the BVH intersection result.
    pub result_vgpr: u8,
    /// Whether the loop passed the initial store and atomic check.
    pub liftable: bool,
}

/// Scans a decoded RDNA2 program for BVH traversal loops containing
/// `image_bvh64_intersect_ray` enclosed by a backward branch.
pub fn find_ray_loops(program: &[DecodedInst]) -> Vec<RayLoopCandidate> {
    if !program
        .iter()
        .any(|di| matches!(di.inst, Inst::ImageBvh64IntersectRay { .. }))
    {
        return Vec::new();
    }
    // Precompute branch targets and side-effecting instruction positions once so
    // large BVH shaders avoid O(N^2)/O(N^3) rescans.
    let mut branches: Vec<(usize, usize)> = Vec::new();
    let mut side_effects: Vec<(usize, usize)> = Vec::new(); // (pc, idx)
    let mut pcs_monotonic = true;
    let mut prev_pc = 0usize;
    for (idx, di) in program.iter().enumerate() {
        if idx > 0 && di.pc < prev_pc {
            pcs_monotonic = false;
        }
        prev_pc = di.pc;
        match di.inst {
            Inst::SBranch { target_dw }
            | Inst::SCBranchScc { target_dw, .. }
            | Inst::SCBranchVccz { target_dw }
            | Inst::SCBranchVccnz { target_dw }
            | Inst::SCBranchExecz { target_dw }
            | Inst::SCBranchExecnz { target_dw } => {
                branches.push((idx, target_dw));
            }
            Inst::GlobalStore { .. } | Inst::GlobalAtomic { .. } | Inst::BufferAtomic { .. } => {
                side_effects.push((di.pc, idx));
            }
            _ => {}
        }
    }
    // Segment tree over `branches` storing minimum `target_dw` for O(log B)
    // "first branch after idx with target_dw <= di.pc" queries.
    let nb = branches.len();
    let seg_n = nb.next_power_of_two();
    let mut seg = vec![usize::MAX; seg_n * 2];
    for (i, &(_, target_dw)) in branches.iter().enumerate() {
        seg[seg_n + i] = target_dw;
    }
    for i in (1..seg_n).rev() {
        seg[i] = seg[i * 2].min(seg[i * 2 + 1]);
    }
    let first_back_branch = |start: usize, max_target: usize| -> Option<(usize, usize)> {
        if start >= nb {
            return None;
        }
        // Recursive-free descent via stack: visit left child before right.
        let mut stack: Vec<(usize, usize, usize)> = vec![(1, 0, seg_n)];
        while let Some((node, lo, hi)) = stack.pop() {
            if hi <= start || seg[node] > max_target {
                continue;
            }
            if hi - lo == 1 {
                return Some(branches[lo]);
            }
            let mid = (lo + hi) / 2;
            stack.push((node * 2 + 1, mid, hi));
            stack.push((node * 2, lo, mid));
        }
        None
    };

    let mut out = Vec::new();
    for (idx, di) in program.iter().enumerate() {
        let Inst::ImageBvh64IntersectRay { dst, .. } = di.inst else {
            continue;
        };
        let b_start = branches.partition_point(|&(bi, _)| bi <= idx);
        if let Some((b_idx, loop_start)) = first_back_branch(b_start, di.pc) {
            let has_side_effects = if pcs_monotonic {
                let lo = side_effects.partition_point(|&(pc, _)| pc < loop_start);
                let hi = side_effects.partition_point(|&(_, si)| si < b_idx);
                lo < hi
            } else {
                side_effects
                    .iter()
                    .any(|&(pc, si)| si < b_idx && pc >= loop_start)
            };
            out.push(RayLoopCandidate {
                loop_start_pc: loop_start,
                back_edge_pc: program[b_idx].pc,
                bvh_inst_index: idx,
                result_vgpr: dst,
                liftable: !has_side_effects,
            });
        }
    }
    out
}

/// Why a traversal loop was not lifted (or that it was).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RayLoopVerdict {
    Lifted,
    Refused(&'static str),
}

/// `STRATA_RAY_QUERY=1` turns on [`lift_ray_loops`] (off by default).
pub fn lifting_enabled() -> bool {
    crate::envx::var("STRATA_RAY_QUERY").is_ok_and(|v| v.trim() == "1")
}

/// Replaces an SSA traversal loop with [`SsaOp::RayQueryClosestHit`] only
/// when everything the replacement changes is proven:
///
/// 0. the loop has a single entry and every block can reach its merge;
/// 1. the loop holds exactly one box test (`image_bvh64_intersect_ray`);
/// 2. memory effects: nothing in it stores, does atomics, touches LDS
///    (another invocation could see it) or synchronizes;
/// 3. ray inputs: origin, `t_max` and inverse direction are loop
///    invariant, and the inverse direction is `rcp(d)` of an invariant `d`
///    (the query needs `d` itself);
/// 4. every value defined in the loop and used after it has a proven
///    value once the loop is gone.
///
/// For (4) the only value Strata can give is a loop-invariant one: the
/// hit distance a traversal computes comes from the title's own ALU leaf
/// test (Strata models box nodes only), and no such computation is
/// provably equal to a ray query's committed `T`, whose intersection
/// precision and watertightness are implementation-defined. A loop whose
/// live-outs are all invariant has no observable result to lift, and
/// removing it would only change termination. So every candidate today is
/// refused with the first obligation it fails, and the module is left
/// untouched; the verdicts say which.
pub fn lift_ray_loops(module: &SsaModule) -> Vec<(usize, RayLoopVerdict)> {
    let mut def_block: HashMap<ValueId, usize> = HashMap::default();
    let mut def_op: HashMap<ValueId, &SsaOp> = HashMap::default();
    for (bi, b) in module.blocks.iter().enumerate() {
        for i in b.insts.iter().filter(|i| !i.dead) {
            def_block.insert(i.id, bi);
            def_op.insert(i.id, &i.op);
        }
    }
    let mut out = Vec::new();
    for (header, block) in module.blocks.iter().enumerate() {
        let Terminator::Loop {
            body,
            merge,
            continue_block,
            ..
        } = block.term
        else {
            continue;
        };
        let blocks = loop_blocks(module, header, body, merge);
        let insts = || {
            blocks
                .iter()
                .flat_map(|&b| &module.blocks[b].insts)
                .filter(|i| !i.dead)
        };
        let boxes: Vec<&SsaOp> = insts()
            .map(|i| &i.op)
            .filter(|op| matches!(op, SsaOp::BvhIntersectRay { .. }))
            .collect();
        if boxes.is_empty() {
            continue; // not a traversal loop
        }
        let reason = if !has_structured_exit(module, &blocks, header, merge, continue_block) {
            "control flow is not proven (loop side entry, extra exit, or no path to the merge)"
        } else {
            prove(module, &blocks, &boxes, &def_block, &def_op)
        };
        out.push((header, RayLoopVerdict::Refused(reason)));
    }
    out
}

fn has_structured_exit(
    module: &SsaModule,
    loop_blocks: &BTreeSet<usize>,
    header: usize,
    merge: usize,
    continue_block: usize,
) -> bool {
    if !loop_blocks.contains(&continue_block)
        || !module.blocks[continue_block]
            .term
            .successors()
            .contains(&header)
    {
        return false;
    }

    let mut predecessors = HashMap::<usize, Vec<usize>>::default();
    for (index, block) in module.blocks.iter().enumerate() {
        let inside = loop_blocks.contains(&index);
        let successors = block.term.successors();
        if inside && successors.is_empty() {
            return false;
        }
        for successor in successors {
            if !inside && successor != header && loop_blocks.contains(&successor) {
                return false;
            }
            if inside {
                predecessors.entry(successor).or_default().push(index);
            }
        }
    }

    // Every loop block must have a route to the designated merge. This
    // validates the shape of the CFG, without claiming it always terminates.
    let mut reaches_merge = HashSet::default();
    let mut work = vec![merge];
    while let Some(block) = work.pop() {
        if reaches_merge.insert(block)
            && let Some(preds) = predecessors.get(&block)
        {
            work.extend(preds);
        }
    }
    loop_blocks
        .iter()
        .all(|block| reaches_merge.contains(block))
}

/// Reserved bindless slot for `VK_KHR_ray_tracing_position_fetch` synthesized normals.
pub const SLOT_DXR_NORMALS: u32 = 31;

/// Applies a 3x4 OBB inverse transform from the 64-matrix BVH4 OBB table.
pub fn bvh4_obb_inverse_transform(
    matrix_idx: u32,
    p: [f32; 3],
    inv_mats: &[[f32; 12]],
) -> [f32; 3] {
    let Some(m) = inv_mats.get((matrix_idx & 63) as usize) else {
        return p;
    };
    [
        m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
        m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
        m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
    ]
}

/// Default-off RDNA 4 `AnyHit` `Proceed()` guard (enabled only on explicit opt-in).
pub const fn should_enable_anyhit_proceed(is_rdna4: bool, explicit_opt_in: bool) -> bool {
    !is_rdna4 || explicit_opt_in
}

/// The first obligation the loop fails (see [`lift_ray_loops`]).
fn prove(
    module: &SsaModule,
    blocks: &BTreeSet<usize>,
    boxes: &[&SsaOp],
    def_block: &HashMap<ValueId, usize>,
    def_op: &HashMap<ValueId, &SsaOp>,
) -> &'static str {
    let [
        SsaOp::BvhIntersectRay {
            t_max,
            origin: [ox, oy, oz],
            inv_dir: [inv_dx, inv_dy, inv_dz],
            ..
        },
    ] = boxes
    else {
        return "several box tests in one loop";
    };
    let insts = || {
        blocks
            .iter()
            .flat_map(|&b| &module.blocks[b].insts)
            .filter(|i| !i.dead)
    };
    if insts()
        .any(|i| crate::opt::has_side_effect(&i.op) || matches!(i.op, SsaOp::LdsLoadU32 { .. }))
    {
        return "memory effects in the loop (stores, atomics, LDS or barriers)";
    }
    let invariant = |v: &ValueId| is_invariant(*v, blocks, def_block, def_op, 0);
    if ![t_max, ox, oy, oz, inv_dx, inv_dy, inv_dz]
        .into_iter()
        .all(invariant)
    {
        return "ray inputs change between iterations";
    }
    let direction =
        |v: &ValueId| match strip_bitcasts(*v, blocks, def_op).and_then(|v| def_op.get(&v)) {
            Some(SsaOp::RcpF32(d)) => invariant(d),
            _ => false,
        };
    if ![inv_dx, inv_dy, inv_dz].into_iter().all(direction) {
        return "the ray direction is not proven (inverse direction is not rcp of an invariant)";
    }
    // Values the loop defines that are used after it.
    let mut live_out = HashSet::default();
    for (bi, b) in module.blocks.iter().enumerate() {
        if blocks.contains(&bi) {
            continue;
        }
        let mut note = |v: ValueId| {
            if def_block.get(&v).is_some_and(|d| blocks.contains(d)) {
                live_out.insert(v);
            }
        };
        for i in b.insts.iter().filter(|i| !i.dead) {
            crate::opt::for_each_operand(&i.op, &mut note);
        }
        if let Some(c) = b.term.cond() {
            note(c);
        }
    }
    let proven = |v: &ValueId| match def_op.get(v) {
        // A header phi that only ever feeds itself back keeps its entry value.
        Some(SsaOp::Phi { incoming }) => incoming
            .iter()
            .all(|(pred, x)| x == v || !blocks.contains(pred)),
        _ => false,
    };
    if !live_out.iter().all(proven) {
        return "a value live past the loop has no proven equivalent (the hit distance a \
                traversal computes is not provably a ray query's committed T)";
    }
    "the loop has no observable result to replace"
}

/// Whether `v` has one value for the whole loop: defined before it, a
/// header phi that only feeds itself back, or a pure op of such values.
fn is_invariant(
    v: ValueId,
    blocks: &BTreeSet<usize>,
    def_block: &HashMap<ValueId, usize>,
    def_op: &HashMap<ValueId, &SsaOp>,
    depth: u32,
) -> bool {
    if def_block.get(&v).is_none_or(|b| !blocks.contains(b)) {
        return true;
    }
    if depth > 16 {
        return false;
    }
    match def_op.get(&v) {
        Some(SsaOp::Phi { incoming }) => incoming.iter().all(|(pred, x)| {
            if blocks.contains(pred) {
                *x == v
            } else {
                is_invariant(*x, blocks, def_block, def_op, depth + 1)
            }
        }),
        Some(op) if crate::opt::is_pure(op) => {
            let mut all = true;
            crate::opt::for_each_operand(op, |x| {
                all &= is_invariant(x, blocks, def_block, def_op, depth + 1);
            });
            all
        }
        _ => false,
    }
}

/// `v` with bitcasts removed and self-feeding loop phis replaced by the
/// value they enter with.
fn strip_bitcasts(
    mut v: ValueId,
    blocks: &BTreeSet<usize>,
    def_op: &HashMap<ValueId, &SsaOp>,
) -> Option<ValueId> {
    for _ in 0..16 {
        match def_op.get(&v)? {
            SsaOp::BitcastU32ToF32(x) | SsaOp::BitcastF32ToU32(x) => v = *x,
            SsaOp::Phi { incoming } => {
                let mut entry = incoming
                    .iter()
                    .filter(|(pred, x)| !(blocks.contains(pred) && *x == v));
                match (entry.next(), entry.next()) {
                    (Some((pred, x)), None) if !blocks.contains(pred) => v = *x,
                    _ => return Some(v),
                }
            }
            _ => return Some(v),
        }
    }
    Some(v)
}

/// Blocks of the loop at `header`: the header and everything reachable from
/// `body` without leaving through `merge` or re-entering the header.
fn loop_blocks(module: &SsaModule, header: usize, body: usize, merge: usize) -> BTreeSet<usize> {
    let mut seen = BTreeSet::from([header]);
    let mut stack = vec![body];
    while let Some(b) = stack.pop() {
        if b == merge || !seen.insert(b) {
            continue;
        }
        stack.extend(module.blocks[b].term.successors());
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_flow_check_rejects_side_entry_and_alternate_return() {
        let mut module = SsaModule::new([1, 1, 1]);
        let header = module.new_block();
        let body = module.new_block();
        let continue_block = module.new_block();
        let merge = module.new_block();
        let cond = module.emit(0, Ty::Bool, SsaOp::ConstBool(true));
        module.blocks[0].term = Terminator::Branch(header);
        module.blocks[header].term = Terminator::Loop {
            cond: Some(cond),
            body,
            merge,
            continue_block,
        };
        module.blocks[body].term = Terminator::Branch(continue_block);
        module.blocks[continue_block].term = Terminator::BackEdge {
            cond: None,
            header,
            exit: merge,
        };
        let blocks = loop_blocks(&module, header, body, merge);
        assert!(has_structured_exit(
            &module,
            &blocks,
            header,
            merge,
            continue_block
        ));

        module.blocks[0].term = Terminator::BranchCond {
            cond,
            true_block: header,
            false_block: body,
            merge_block: merge,
        };
        assert!(!has_structured_exit(
            &module,
            &blocks,
            header,
            merge,
            continue_block
        ));

        module.blocks[0].term = Terminator::Branch(header);
        let extra_exit = module.new_block();
        module.blocks[body].term = Terminator::BranchCond {
            cond,
            true_block: continue_block,
            false_block: extra_exit,
            merge_block: merge,
        };
        let blocks = loop_blocks(&module, header, body, merge);
        assert!(!has_structured_exit(
            &module,
            &blocks,
            header,
            merge,
            continue_block
        ));
    }

    #[test]
    fn detects_liftable_and_side_effecting_bvh_loops() {
        let clean = vec![
            DecodedInst {
                pc: 0,
                len_dw: 2,
                inst: Inst::ImageBvh64IntersectRay {
                    dst: 4,
                    addr_vgpr: 8,
                    rsrc_sgpr: 0,
                    wide: true,
                },
            },
            DecodedInst {
                pc: 2,
                len_dw: 1,
                inst: Inst::SCBranchExecnz { target_dw: 0 },
            },
        ];
        let loops = find_ray_loops(&clean);
        assert_eq!(loops.len(), 1);
        assert!(loops[0].liftable);
        assert_eq!(loops[0].result_vgpr, 4);

        let dirty = vec![
            clean[0].clone(),
            DecodedInst {
                pc: 2,
                len_dw: 2,
                inst: Inst::GlobalStore {
                    vaddr: 0,
                    vdata: 4,
                    count: 1,
                    saddr: None,
                    offset: 0,
                },
            },
            DecodedInst {
                pc: 4,
                len_dw: 1,
                inst: Inst::SCBranchExecnz { target_dw: 0 },
            },
        ];
        let dirty_loops = find_ray_loops(&dirty);
        assert_eq!(dirty_loops.len(), 1);
        assert!(!dirty_loops[0].liftable);
    }

    mod lifting {
        use super::super::*;
        use crate::rdna2::encode::*;

        fn v_rcp_f32(dst: u8, src: u8) -> u32 {
            (0b0111_111 << 25) | ((dst as u32) << 17) | (0x2a << 9) | (256 + src as u32)
        }

        /// A ray in v8..v19 (node, t_max, origin, dir, inv_dir), then a
        /// loop of box tests counted in s20; `inside` runs in the loop,
        /// `after` follows it.
        fn verdicts(rcp_dir: bool, inside: &[u32], after: &[u32]) -> Vec<RayLoopVerdict> {
            let mut w = vec![v_mov_b32_sgpr(8, 0), v_mov_b32_sgpr(9, 1)];
            for (r, f) in [(10, 100.0f32), (11, 0.0), (12, 0.0), (13, 0.0)] {
                w.extend(v_mov_b32_literal(r, f.to_bits()));
            }
            for (r, f) in [(14, 1.0f32), (15, 2.0), (16, 4.0)] {
                // From push constants s2..s4, so nothing folds the rcp.
                w.push(v_mov_b32_sgpr(r, r - 12));
                if rcp_dir {
                    w.push(v_rcp_f32(r + 3, r));
                } else {
                    w.extend(v_mov_b32_literal(r + 3, (1.0 / f).to_bits()));
                }
            }
            w.push(s_movk_i32(20, 0));
            let start = w.len();
            w.extend(image_bvh64_intersect_ray(4, 8, 4));
            w.extend_from_slice(inside);
            w.push(s_addk_i32(20, 1));
            w.push(s_cmp_lt_u32(20, 136)); // s20 < 8
            let rel = start as i32 - (w.len() as i32 + 1);
            w.push(s_cbranch_scc1(rel as i16));
            w.extend_from_slice(after);
            w.push(s_endpgm());
            let program = crate::rdna2::decode_program(&w).unwrap();
            let wave = crate::wave::analyze_wave_liveness(&program);
            let mut m =
                crate::ssa::build_ssa_with(&program, &wave, [64, 1, 1], &Default::default())
                    .unwrap();
            crate::opt::optimize(&mut m);
            lift_ray_loops(&m).into_iter().map(|(_, v)| v).collect()
        }

        fn store_v4() -> Vec<u32> {
            global_store_dword(2, 4, 0, 0).to_vec()
        }

        fn refused(v: &[RayLoopVerdict]) -> &'static str {
            match v {
                [RayLoopVerdict::Refused(why)] => why,
                other => panic!("expected one refusal, got {other:?}"),
            }
        }

        #[test]
        fn a_traversal_result_used_after_the_loop_is_not_lifted() {
            let v = verdicts(true, &[], &store_v4());
            assert!(
                refused(&v).starts_with("a value live past the loop"),
                "{v:?}"
            );
        }

        #[test]
        fn stores_in_the_loop_are_memory_effects() {
            let v = verdicts(true, &store_v4(), &[]);
            assert!(refused(&v).starts_with("memory effects"), "{v:?}");
        }

        #[test]
        fn a_shrinking_t_max_is_a_varying_ray_input() {
            let v = verdicts(true, &[v_add_f32(10, 10, 10)], &store_v4());
            assert!(refused(&v).starts_with("ray inputs change"), "{v:?}");
        }

        #[test]
        fn an_inverse_direction_without_rcp_is_not_a_proven_direction() {
            let v = verdicts(false, &[], &store_v4());
            assert!(
                refused(&v).starts_with("the ray direction is not proven"),
                "{v:?}"
            );
        }

        #[test]
        fn a_loop_with_no_observable_result_is_left_alone() {
            let v = verdicts(true, &[], &[]);
            // Unused box results may be dead already; if the loop survives,
            // it is refused, never lifted.
            assert!(
                v.is_empty() || refused(&v) == "the loop has no observable result to replace",
                "{v:?}"
            );
        }

        #[test]
        fn orthonormal_basis_is_unit_and_orthogonal_at_poles() {
            let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            for n in [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [
                    1.0 / 14.0f32.sqrt(),
                    2.0 / 14.0f32.sqrt(),
                    3.0 / 14.0f32.sqrt(),
                ],
            ] {
                let (t, b) = synthesize_orthonormal_basis(n);
                assert!((dot(t, t) - 1.0).abs() < 1e-4);
                assert!((dot(b, b) - 1.0).abs() < 1e-4);
                assert!(dot(t, n).abs() < 1e-4);
                assert!(dot(b, n).abs() < 1e-4);
                assert!(dot(t, b).abs() < 1e-4);
            }
            let fbt = FrontBackTrackConfig::default();
            assert!(!fbt.closest_hit_anyhit_proceed);
            assert!(!fbt.two_pass_tmax_preshrink);
            assert!(fbt.is_single_pass());
            let two_pass = FrontBackTrackConfig::two_pass();
            assert!(two_pass.two_pass_tmax_preshrink);
            assert!(!two_pass.is_single_pass());
        }
    }
}
