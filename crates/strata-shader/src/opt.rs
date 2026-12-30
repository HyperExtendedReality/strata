//! SSA optimization passes run before SPIR-V emission:
//! 1. **Bitcast cancellation** (`f32 -> u32 -> f32` and `u32 -> f32 -> u32`).
//! 2. **Local Value Numbering / CSE** (per basic block, preserving CFG dominance).
//! 3. **128-bit BDA load coalescing** (merges 4 adjacent 32-bit `BdaLoad`s from the
//!    same base pointer into a single 16-byte aligned `BdaLoad { count: 4 }`).
//! 4. **Dead Code Elimination (DCE)** across all blocks, terminators, and `Phi` nodes.

use crate::fast_hash::{HashMap, HashSet};

use crate::ssa::{SsaModule, SsaOp, Ty, ValueId};

#[derive(Debug, Default, Clone, Copy)]
pub struct OptStats {
    pub before: usize,
    pub after: usize,
    pub coalesced_loads: usize,
    pub folded_consts: usize,
    pub elided_barriers: usize,
    pub forwarded_loads: usize,
    pub gvn_reused: usize,
    pub facts_elided: usize,
    pub licm_hoisted: usize,
    pub collapsed_waterfalls: usize,
    /// Tables named by 32 bits that got their high half late.
    pub narrow_addresses: usize,
    /// Raw SRV (`BdaLoad`) instructions reused across branches (`STRATA_SHADER_OPT=191`).
    pub cross_branch_srv_reused: usize,
    /// Dominated raw SRV (`BdaLoad`) instructions reused across blocks (Item 2.1).
    pub dominated_srv_reused: usize,
    /// Same-base `global_load_*` clusters within 256 bytes identified for coalescing (Item 2.6).
    pub global_load_clusters: usize,
}

fn minmax_nonzero_enabled() -> bool {
    crate::envx::var_os("STRATA_MINMAX_NONZERO").is_none_or(|v| v != "0")
}

pub(crate) fn legacy_mul_plain_enabled() -> bool {
    crate::envx::var_os("STRATA_LEGACY_MUL_PLAIN").is_some_and(|v| v != "0")
}

pub fn optimize(module: &mut SsaModule) -> OptStats {
    optimize_impl(module, true)
}

pub(crate) fn optimize_dword_aligned(module: &mut SsaModule) -> OptStats {
    optimize_impl(module, false)
}

fn optimize_impl(module: &mut SsaModule, vector_alignment: bool) -> OptStats {
    let before = module.live_inst_count();
    let simplified = crate::simplify::simplify(module);
    let __timing = crate::envx::shader_timing_enabled();
    let __last = std::cell::Cell::new(std::time::Instant::now());
    let __phase = |name: &str| {
        if __timing {
            let now = std::time::Instant::now();
            eprintln!(
                "[shader-timing]   {name}: {:.2}s",
                (now - __last.get()).as_secs_f64()
            );
            __last.set(now);
        }
    };

    let served_once = crate::own_lanes::serve_each_lane(module);
    __phase("opt:own lanes");
    // Pass 0: Collapse RDNA2 sampler waterfall loops (`v_readfirstlane_b32` +
    // `s_and_saveexec_b64` + `s_cbranch_execnz`) into straight-line NonUniformEXT
    // indexing before constant folding, CSE, and DCE.
    let waterfall_report = crate::sampler::rewrite_sampler_waterfalls(module);
    let _fused_waterfalls = crate::waterfall::fuse_waterfalls(module);
    __phase("opt:waterfalls");
    crate::ballots::take_where_made(module);
    for tag in &waterfall_report.non_uniform_tags {
        module.non_uniform_values.insert(tag.index_value);
    }
    let collapsed_waterfalls = waterfall_report.rewritten_loops.len();
    if collapsed_waterfalls > 0 {
        // Each lane goes on with its own value where the wave read the first
        // lane's: a "scalar" address may differ between lanes now.
        module.scalar_loads.clear();
    }
    let mut simplified = simplified;
    // Equal masks under one name first: merges are told apart by theirs. One
    // merge gone can leave the next one unread.
    simplified += crate::simplify::share_equal_values(module);
    for _ in 0..3 {
        let gone = crate::lane_masks::drop_unread_merges(module);
        simplified += gone;
        if gone == 0 {
            break;
        }
        simplified += crate::simplify::simplify(module);
    }
    __phase("opt:lane_masks");

    let mut repl: HashMap<ValueId, ValueId> = HashMap::default();
    let mut folded_consts = simplified;
    let mut elided_barriers = 0usize;
    let mut forwarded_loads = 0usize;
    let mut gvn_reused = 0usize;
    let mut facts_elided = 0usize;
    let mut licm_hoisted = 0usize;
    let do_minmax_nonzero = minmax_nonzero_enabled();
    let legacy_mul_plain = legacy_mul_plain_enabled();

    // Precompute single-predecessor branch facts (FACTS) and entry-block GVN table (REUSE).
    let mut pred_count = vec![0usize; module.blocks.len()];
    let mut block_facts: HashMap<usize, (ValueId, bool)> = HashMap::default();
    for block in &module.blocks {
        match block.term {
            crate::ssa::Terminator::Branch(t) => {
                if t < pred_count.len() {
                    pred_count[t] += 1;
                }
            }
            crate::ssa::Terminator::BranchCond {
                cond,
                true_block,
                false_block,
                ..
            } => {
                if true_block < pred_count.len() {
                    pred_count[true_block] += 1;
                    block_facts.insert(true_block, (cond, true));
                }
                if false_block < pred_count.len() {
                    pred_count[false_block] += 1;
                    block_facts.insert(false_block, (cond, false));
                }
            }
            _ => {}
        }
    }
    let mut entry_gvn: HashMap<(SsaOp, bool), ValueId> = HashMap::default();

    __phase("opt:facts");
    // Pass 1: Per-block bitcast cancellation, constant folding (FOLD), trivial
    // SelectU32 fold (FACTS), adjacent barrier elimination (BARRIERS),
    // intra-block BDA store->load forwarding (LOADS), entry-dominator GVN (REUSE),
    // and local CSE.
    for (bi, block) in module.blocks.iter_mut().enumerate() {
        let mut bitcast_u2f: HashMap<ValueId, ValueId> = HashMap::default();
        let mut bitcast_f2u: HashMap<ValueId, ValueId> = HashMap::default();
        let mut const_u32: HashMap<ValueId, u32> = HashMap::default();
        let mut const_f32: HashMap<ValueId, f32> = HashMap::default();
        let mut const_bool: HashMap<ValueId, bool> = HashMap::default();
        let mut uniform_vals: HashSet<ValueId> = HashSet::default();
        if pred_count.get(bi).copied().unwrap_or(0) == 1 {
            if let Some(&(cond, known)) = block_facts.get(&bi) {
                const_bool.insert(cond, known);
            }
        }
        let mut bda_stores: HashMap<(ValueId, u32), ValueId> = HashMap::default();
        let mut last_bda_store: HashMap<(ValueId, u32), usize> = HashMap::default();
        let mut dead_stores: Vec<usize> = Vec::new();
        let mut prev_was_barrier = false;
        let mut cse: HashMap<(SsaOp, bool), ValueId> = HashMap::default();

        for (inst_idx, inst) in block.insts.iter_mut().enumerate() {
            if inst.dead {
                continue;
            }
            rewrite_operands(&mut inst.op, &repl);

            // BARRIERS: eliminate consecutive redundant WorkgroupBarrier ops.
            if matches!(inst.op, SsaOp::WorkgroupBarrier) {
                if prev_was_barrier {
                    inst.dead = true;
                    elided_barriers += 1;
                    continue;
                }
                prev_was_barrier = true;
                bda_stores.clear();
                last_bda_store.clear();
            } else {
                prev_was_barrier = false;
            }
            if has_side_effect(&inst.op) {
                if let SsaOp::BdaStore {
                    addr,
                    byte_offset,
                    ref values,
                } = inst.op
                {
                    if values.len() == 1 {
                        // DSE: if an earlier store wrote the exact same `(addr, byte_offset)`
                        // with no intervening read, barrier, or aliasing op, eliminate it.
                        if let Some(prev_idx) = last_bda_store.get(&(addr, byte_offset)).copied() {
                            dead_stores.push(prev_idx);
                        }
                        // Distinct SSA address expressions can alias at runtime.
                        // Preserve only disjoint offsets from the exact same base.
                        bda_stores.retain(|(base, offset), _| {
                            *base == addr && offset.abs_diff(byte_offset) >= 4
                        });
                        bda_stores.insert((addr, byte_offset), values[0]);
                        last_bda_store.retain(|(base, offset), _| {
                            *base == addr && offset.abs_diff(byte_offset) >= 4
                        });
                        last_bda_store.insert((addr, byte_offset), inst_idx);
                    } else {
                        bda_stores.clear();
                        last_bda_store.clear();
                    }
                } else {
                    bda_stores.clear();
                    last_bda_store.clear();
                }
            }

            // LOADS: any BDA load prevents eliminating prior stores (conservative alias safety).
            if matches!(inst.op, SsaOp::BdaLoad { .. }) {
                last_bda_store.clear();
            }
            // Intra-block store-to-load forwarding and load CSE for single-dword BDA.
            if let SsaOp::BdaLoad {
                addr,
                byte_offset,
                count: 1,
            } = inst.op
            {
                if let Some(&stored) = bda_stores.get(&(addr, byte_offset)) {
                    repl.insert(inst.id, stored);
                    inst.dead = true;
                    forwarded_loads += 1;
                    continue;
                }
                bda_stores.insert((addr, byte_offset), inst.id);
            }

            // FOLD: integer constant folding.
            let folded = match inst.op {
                SsaOp::AddU32(a, b) => const_u32
                    .get(&a)
                    .zip(const_u32.get(&b))
                    .map(|(&x, &y)| x.wrapping_add(y)),
                SsaOp::SubU32(a, b) => const_u32
                    .get(&a)
                    .zip(const_u32.get(&b))
                    .map(|(&x, &y)| x.wrapping_sub(y)),
                SsaOp::MulU32(a, b) => const_u32
                    .get(&a)
                    .zip(const_u32.get(&b))
                    .map(|(&x, &y)| x.wrapping_mul(y)),
                SsaOp::AndU32(a, b) => const_u32
                    .get(&a)
                    .zip(const_u32.get(&b))
                    .map(|(&x, &y)| x & y),
                SsaOp::OrU32(a, b) => const_u32
                    .get(&a)
                    .zip(const_u32.get(&b))
                    .map(|(&x, &y)| x | y),
                SsaOp::XorU32(a, b) => const_u32
                    .get(&a)
                    .zip(const_u32.get(&b))
                    .map(|(&x, &y)| x ^ y),
                SsaOp::ShlU32(a, b) => const_u32
                    .get(&a)
                    .zip(const_u32.get(&b))
                    .map(|(&x, &y)| x.wrapping_shl(y & 31)),
                _ => None,
            };
            if let Some(val) = folded {
                inst.op = SsaOp::ConstU32(val);
                folded_consts += 1;
            } else {
                // Integer algebraic identities (preserving exact 32-bit wrapping semantics).
                enum Alg {
                    Keep(ValueId),
                    Const(u32),
                }
                let cu = |id: ValueId| const_u32.get(&id).copied();
                let alg = match inst.op {
                    SsaOp::AddU32(a, b) if cu(b) == Some(0) => Some(Alg::Keep(a)),
                    SsaOp::AddU32(a, b) if cu(a) == Some(0) => Some(Alg::Keep(b)),
                    SsaOp::SubU32(a, b) if cu(b) == Some(0) => Some(Alg::Keep(a)),
                    SsaOp::SubU32(a, b) if a == b => Some(Alg::Const(0)),
                    SsaOp::MulU32(a, b) if cu(b) == Some(1) => Some(Alg::Keep(a)),
                    SsaOp::MulU32(a, b) if cu(a) == Some(1) => Some(Alg::Keep(b)),
                    SsaOp::MulU32(a, b) if cu(b) == Some(0) || cu(a) == Some(0) => {
                        Some(Alg::Const(0))
                    }
                    SsaOp::AndU32(a, b) if cu(b) == Some(0) || cu(a) == Some(0) => {
                        Some(Alg::Const(0))
                    }
                    SsaOp::AndU32(a, b) if cu(b) == Some(u32::MAX) => Some(Alg::Keep(a)),
                    SsaOp::AndU32(a, b) if cu(a) == Some(u32::MAX) => Some(Alg::Keep(b)),
                    SsaOp::AndU32(a, b) if a == b => Some(Alg::Keep(a)),
                    SsaOp::OrU32(a, b) if cu(b) == Some(0) => Some(Alg::Keep(a)),
                    SsaOp::OrU32(a, b) if cu(a) == Some(0) => Some(Alg::Keep(b)),
                    SsaOp::OrU32(a, b) if cu(b) == Some(u32::MAX) || cu(a) == Some(u32::MAX) => {
                        Some(Alg::Const(u32::MAX))
                    }
                    SsaOp::OrU32(a, b) if a == b => Some(Alg::Keep(a)),
                    SsaOp::XorU32(a, b) if cu(b) == Some(0) => Some(Alg::Keep(a)),
                    SsaOp::XorU32(a, b) if cu(a) == Some(0) => Some(Alg::Keep(b)),
                    SsaOp::XorU32(a, b) if a == b => Some(Alg::Const(0)),
                    SsaOp::ShlU32(a, b) | SsaOp::LshrU32(a, b) if cu(b) == Some(0) => {
                        Some(Alg::Keep(a))
                    }
                    _ => None,
                };
                match alg {
                    Some(Alg::Keep(keep)) => {
                        repl.insert(inst.id, keep);
                        inst.dead = true;
                        folded_consts += 1;
                        continue;
                    }
                    Some(Alg::Const(c)) => {
                        inst.op = SsaOp::ConstU32(c);
                        folded_consts += 1;
                    }
                    None => {}
                }
            }

            // Identity + constant folding for MinF32 / MaxF32 (`MINMAX_NONZERO`).
            match inst.op {
                SsaOp::MinF32(a, b) | SsaOp::MaxF32(a, b) if a == b => {
                    repl.insert(inst.id, a);
                    inst.dead = true;
                    folded_consts += 1;
                    continue;
                }
                SsaOp::MinF32(a, b) if do_minmax_nonzero => {
                    if let (Some(&fa), Some(&fb)) = (const_f32.get(&a), const_f32.get(&b)) {
                        let r = if fa.is_nan() {
                            fb
                        } else if fb.is_nan() {
                            fa
                        } else if fa == 0.0 && fb == 0.0 {
                            if fa.to_bits() & 0x8000_0000 != 0 {
                                fa
                            } else {
                                fb
                            }
                        } else {
                            fa.min(fb)
                        };
                        inst.op = SsaOp::ConstF32(r.to_bits());
                        folded_consts += 1;
                    }
                }
                SsaOp::MaxF32(a, b) if do_minmax_nonzero => {
                    if let (Some(&fa), Some(&fb)) = (const_f32.get(&a), const_f32.get(&b)) {
                        let r = if fa.is_nan() {
                            fb
                        } else if fb.is_nan() {
                            fa
                        } else if fa == 0.0 && fb == 0.0 {
                            if fa.to_bits() & 0x8000_0000 == 0 {
                                fa
                            } else {
                                fb
                            }
                        } else {
                            fa.max(fb)
                        };
                        inst.op = SsaOp::ConstF32(r.to_bits());
                        folded_consts += 1;
                    }
                }
                _ => {}
            }

            // LEGACY_MUL_PLAIN: when opt-in STRATA_LEGACY_MUL_PLAIN=1, fold
            // 0.0 * x -> 0.0 without NaN-preserving legacy semantics.
            if legacy_mul_plain {
                if let SsaOp::MulF32(a, b) = inst.op {
                    if const_f32.get(&a) == Some(&0.0) {
                        repl.insert(inst.id, a);
                        inst.dead = true;
                        folded_consts += 1;
                        continue;
                    }
                    if const_f32.get(&b) == Some(&0.0) {
                        repl.insert(inst.id, b);
                        inst.dead = true;
                        folded_consts += 1;
                        continue;
                    }
                }
            }

            // FIRST: WaveReadFirstLane of a known-uniform value (constant or PushConstSgpr)
            // is a no-op; replace directly with its operand.
            if let SsaOp::WaveReadFirstLane(src) = inst.op {
                if const_u32.contains_key(&src)
                    || const_f32.contains_key(&src)
                    || const_bool.contains_key(&src)
                    || uniform_vals.contains(&src)
                {
                    repl.insert(inst.id, src);
                    inst.dead = true;
                    gvn_reused += 1;
                    continue;
                }
            }

            // FACTS: trivial SelectU32 folding (including branch-condition facts).
            if let SsaOp::SelectU32 { cond, t, f } = inst.op {
                if t == f {
                    repl.insert(inst.id, t);
                    inst.dead = true;
                    folded_consts += 1;
                    continue;
                }
                if let Some(&c) = const_bool.get(&cond) {
                    repl.insert(inst.id, if c { t } else { f });
                    inst.dead = true;
                    folded_consts += 1;
                    facts_elided += 1;
                    continue;
                }
            }

            match inst.op {
                SsaOp::ConstU32(v) => {
                    const_u32.insert(inst.id, v);
                }
                SsaOp::ConstF32(bits) => {
                    const_f32.insert(inst.id, f32::from_bits(bits));
                }
                SsaOp::ConstBool(b) => {
                    const_bool.insert(inst.id, b);
                }
                SsaOp::PushConstSgpr(_) | SsaOp::DynTableWord(_) => {
                    uniform_vals.insert(inst.id);
                }
                SsaOp::BitcastU32ToF32(src) => {
                    if let Some(&orig_f) = bitcast_f2u.get(&src) {
                        repl.insert(inst.id, orig_f);
                        inst.dead = true;
                        continue;
                    }
                    bitcast_u2f.insert(inst.id, src);
                }
                SsaOp::BitcastF32ToU32(src) => {
                    if let Some(&orig_u) = bitcast_u2f.get(&src) {
                        repl.insert(inst.id, orig_u);
                        inst.dead = true;
                        continue;
                    }
                    bitcast_f2u.insert(inst.id, src);
                }
                _ => {}
            }

            if is_pure(&inst.op) {
                let is_non_uniform = module.non_uniform_values.contains(&inst.id);
                let key = (inst.op.clone(), is_non_uniform);
                if let Some(&existing) = cse.get(&key).or_else(|| entry_gvn.get(&key)) {
                    repl.insert(inst.id, existing);
                    if is_non_uniform {
                        module.non_uniform_values.insert(existing);
                    }
                    inst.dead = true;
                    gvn_reused += 1;
                    continue;
                }
                if bi == 0 {
                    entry_gvn.insert(key.clone(), inst.id);
                }
                cse.insert(key, inst.id);
            }
        }

        for idx in dead_stores {
            block.insts[idx].dead = true;
        }
        if let Some(cond) = block.term.cond_mut() {
            *cond = resolve(&repl, *cond);
        }
    }
    if let Some((_, is_back)) = &mut module.state_machine_back_edge {
        *is_back = resolve(&repl, *is_back);
    }

    // A loop header's phi reads values its body defines later; rewrite every
    // operand once more now that all replacements are known.
    for block in &mut module.blocks {
        for inst in &mut block.insts {
            if !inst.dead {
                rewrite_operands(&mut inst.op, &repl);
            }
        }
        if let Some(cond) = block.term.cond_mut() {
            *cond = resolve(&repl, *cond);
        }
    }
    if let Some((_, is_back)) = &mut module.state_machine_back_edge {
        *is_back = resolve(&repl, *is_back);
    }

    __phase("opt:pass1");
    // Pass 1b (LICM): hoist pure loop-invariant constants/push-constants out of
    // non-entry loop bodies into entry block 0 so loop bodies stay lean.
    if module.blocks.len() > 1 {
        let mut hoisted = Vec::new();
        for bi in 1..module.blocks.len() {
            if matches!(
                module.blocks[bi].term,
                crate::ssa::Terminator::BackEdge { .. }
            ) {
                for inst in &mut module.blocks[bi].insts {
                    if !inst.dead
                        && matches!(
                            inst.op,
                            SsaOp::ConstU32(_)
                                | SsaOp::ConstF32(_)
                                | SsaOp::PushConstSgpr(_)
                                | SsaOp::DynTableWord(_)
                        )
                    {
                        hoisted.push(inst.clone());
                        inst.dead = true;
                        licm_hoisted += 1;
                    }
                }
            }
        }
        if !hoisted.is_empty() {
            module.blocks[0].insts.extend(hoisted);
        }
    }

    __phase("opt:licm");
    // Pass 2: 128-bit BDA load coalescing (4 consecutive 4-byte loads -> 1x 16-byte load)
    let coalesced_loads = if vector_alignment {
        coalesce_bda_loads(module)
    } else {
        0
    };

    __phase("opt:coalesce");
    let narrow_addresses = crate::narrow_addresses::complete(module);
    // Pass 3: Dead Code Elimination across all blocks, terminators, and Phis
    let mut used: HashSet<ValueId> = HashSet::default();
    let mut worklist: Vec<ValueId> = Vec::new();
    let mut def_map: HashMap<ValueId, (usize, usize)> = HashMap::default();

    for (bi, block) in module.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            def_map.insert(inst.id, (bi, ii));
            if !inst.dead && has_side_effect(&inst.op) && used.insert(inst.id) {
                worklist.push(inst.id);
            }
        }
        if let Some(cond) = block.term.cond()
            && used.insert(cond)
        {
            worklist.push(cond);
        }
    }
    if let Some((_, is_back)) = module.state_machine_back_edge
        && used.insert(is_back)
    {
        worklist.push(is_back);
    }

    while let Some(v) = worklist.pop() {
        if let Some(&(bi, ii)) = def_map.get(&v) {
            for_each_operand(&module.blocks[bi].insts[ii].op, |op_v| {
                if used.insert(op_v) {
                    worklist.push(op_v);
                }
            });
        }
    }

    for block in &mut module.blocks {
        for inst in &mut block.insts {
            if !used.contains(&inst.id) {
                inst.dead = true;
            }
        }
    }

    __phase("opt:dce");
    let dominated_srv_reused = reuse_dominated_raw_srv_loads(module);
    let cross_branch_srv_reused = if crate::cache::cross_branch_raw_srv_reuse_enabled() {
        run_cross_branch_raw_srv_reuse(module)
    } else {
        0
    };
    __phase("opt:dominated_srv");
    let global_load_clusters = find_same_base_global_load_clusters(module).len();
    __phase("opt:load_clusters");

    let after = module.live_inst_count();
    OptStats {
        before,
        after,
        coalesced_loads,
        folded_consts,
        elided_barriers,
        forwarded_loads,
        gvn_reused,
        facts_elided,
        licm_hoisted,
        collapsed_waterfalls: collapsed_waterfalls + served_once,
        narrow_addresses,
        cross_branch_srv_reused,
        dominated_srv_reused,
        global_load_clusters,
    }
}

/// Experimental cross-branch raw SRV (`BdaLoad`) load reuse pass (`STRATA_SHADER_OPT=191`, Item 51).
///
/// When the module has no `BdaStore` or `BdaAtomic` instructions (read-only raw SRV
/// buffer accesses), any `BdaLoad` in the entry block (block 0) dominates all
/// downstream branches and can be reused across branches without re-issuing the load.
pub fn run_cross_branch_raw_srv_reuse(module: &mut SsaModule) -> usize {
    if module.blocks.len() < 2 {
        return 0;
    }
    let has_bda_write = module.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            !i.dead
                && matches!(
                    i.op,
                    SsaOp::BdaStore { .. }
                        | SsaOp::BdaAtomic { .. }
                        | SsaOp::WorkgroupBarrier
                        | SsaOp::MemoryBarrier { .. }
                )
        })
    });
    if has_bda_write {
        return 0;
    }
    let mut entry_loads: HashMap<(ValueId, u32, u8), ValueId> = HashMap::default();
    for inst in &module.blocks[0].insts {
        if inst.dead {
            continue;
        }
        if let SsaOp::BdaLoad {
            addr,
            byte_offset,
            count,
        } = inst.op
        {
            entry_loads
                .entry((addr, byte_offset, count))
                .or_insert(inst.id);
        }
    }
    if entry_loads.is_empty() {
        return 0;
    }
    let mut repl: HashMap<ValueId, ValueId> = HashMap::default();
    let mut reused = 0usize;
    for block in module.blocks.iter_mut().skip(1) {
        for inst in &mut block.insts {
            if inst.dead {
                continue;
            }
            if let SsaOp::BdaLoad {
                addr,
                byte_offset,
                count,
            } = inst.op
            {
                if let Some(&dom_id) = entry_loads.get(&(addr, byte_offset, count)) {
                    repl.insert(inst.id, dom_id);
                    inst.dead = true;
                    reused += 1;
                }
            }
        }
    }
    if reused > 0 {
        for block in &mut module.blocks {
            for inst in &mut block.insts {
                if !inst.dead {
                    rewrite_operands(&mut inst.op, &repl);
                }
            }
        }
    }
    reused
}

fn coalesce_bda_loads(module: &mut SsaModule) -> usize {
    let mut coalesced = 0usize;
    let mut repl: HashMap<ValueId, ValueId> = HashMap::default();

    for block_idx in 0..module.blocks.len() {
        let mut by_addr: HashMap<ValueId, HashMap<u32, (usize, ValueId)>> = HashMap::default();
        let mut merges: Vec<(ValueId, u32, [ValueId; 4])> = Vec::new();

        for (i, inst) in module.blocks[block_idx].insts.iter().enumerate() {
            if inst.dead {
                continue;
            }
            match &inst.op {
                op if has_side_effect(op) => by_addr.clear(),
                SsaOp::BdaLoad {
                    addr,
                    byte_offset,
                    count: 1,
                } => {
                    let entry = by_addr.entry(*addr).or_default();
                    entry.insert(*byte_offset, (i, inst.id));
                    let aligned_base = byte_offset & !15;
                    if let (Some(&(_, v0)), Some(&(_, v1)), Some(&(_, v2)), Some(&(_, v3))) = (
                        entry.get(&aligned_base),
                        entry.get(&(aligned_base + 4)),
                        entry.get(&(aligned_base + 8)),
                        entry.get(&(aligned_base + 12)),
                    ) {
                        merges.push((*addr, aligned_base, [v0, v1, v2, v3]));
                        entry.remove(&aligned_base);
                        entry.remove(&(aligned_base + 4));
                        entry.remove(&(aligned_base + 8));
                        entry.remove(&(aligned_base + 12));
                    }
                }
                _ => {}
            }
        }

        if merges.is_empty() {
            continue;
        }

        // Each group's vector load goes where its first member was; the
        // members die. One pass over the block (was: three scans and a splice
        // per group, and a rewrite of the whole module per block, quadratic
        // in the large shaders that took seconds to translate).
        let members: crate::fast_hash::HashSet<ValueId> = merges
            .iter()
            .flat_map(|(_, _, ids)| ids.iter().copied())
            .collect();
        // The earliest member of each group, by position.
        let mut group_at: HashMap<ValueId, usize> = HashMap::default();
        {
            let mut seen = vec![false; merges.len()];
            let group_of: HashMap<ValueId, usize> = merges
                .iter()
                .enumerate()
                .flat_map(|(g, (_, _, ids))| ids.iter().map(move |id| (*id, g)))
                .collect();
            for ins in &module.blocks[block_idx].insts {
                if let Some(&g) = group_of.get(&ins.id)
                    && !seen[g]
                {
                    seen[g] = true;
                    group_at.insert(ins.id, g);
                }
            }
        }
        let old = std::mem::take(&mut module.blocks[block_idx].insts);
        let mut out = Vec::with_capacity(old.len() + merges.len());
        for mut ins in old {
            if let Some(&g) = group_at.get(&ins.id) {
                let (addr, base_off, ids) = merges[g];
                let vec_id = ValueId(module.next_id);
                module.next_id += 1;
                if ids.iter().any(|id| module.scalar_loads.contains(id)) {
                    module.scalar_loads.insert(vec_id);
                }
                if ids.iter().all(|id| module.scalar.loads.contains(id)) {
                    module.scalar.loads.insert(vec_id);
                }
                out.push(crate::ssa::SsaInst {
                    id: vec_id,
                    ty: Ty::U32x4,
                    op: SsaOp::BdaLoad {
                        addr,
                        byte_offset: base_off,
                        count: 4,
                    },
                    dead: false,
                });
                for k in 0..4u8 {
                    let lid = ValueId(module.next_id);
                    module.next_id += 1;
                    repl.insert(ids[k as usize], lid);
                    out.push(crate::ssa::SsaInst {
                        id: lid,
                        ty: Ty::U32,
                        op: SsaOp::ExtractLane(vec_id, k),
                        dead: false,
                    });
                }
                coalesced += 1;
            }
            if members.contains(&ins.id) {
                ins.dead = true;
            }
            out.push(ins);
        }
        module.blocks[block_idx].insts = out;
    }

    if !repl.is_empty() {
        for blk in &mut module.blocks {
            for ins in &mut blk.insts {
                if !ins.dead {
                    rewrite_operands(&mut ins.op, &repl);
                }
            }
        }
    }

    coalesced
}

pub(crate) fn is_pure(op: &SsaOp) -> bool {
    matches!(
        op,
        SsaOp::ConstU32(_)
            | SsaOp::ConstF32(_)
            | SsaOp::ConstBool(_)
            | SsaOp::PushConstSgpr(_)
            | SsaOp::DynTableWord(_)
            | SsaOp::ThreadId(_)
            | SsaOp::GroupId(_)
            | SsaOp::LocalThreadId(_)
            | SsaOp::LocalThreadIndex
            | SsaOp::StageInput(_)
            | SsaOp::BitcastU32ToF32(_)
            | SsaOp::BitcastF32ToU32(_)
            | SsaOp::PackU64 { .. }
            | SsaOp::UnpackLoU64(_)
            | SsaOp::UnpackHiU64(_)
            | SsaOp::AddU32(_, _)
            | SsaOp::SubU32(_, _)
            | SsaOp::MulU32(_, _)
            | SsaOp::AddU64(_, _)
            | SsaOp::AndU64(_, _)
            | SsaOp::BfeI32 { .. }
            | SsaOp::HalfToF32(_)
            | SsaOp::PackHalf2x16(_, _)
            | SsaOp::RoundEvenF32(_)
            | SsaOp::AndU32(_, _)
            | SsaOp::OrU32(_, _)
            | SsaOp::XorU32(_, _)
            | SsaOp::ShlU32(_, _)
            | SsaOp::LshrU32(_, _)
            | SsaOp::AshrI32(_, _)
            | SsaOp::BfeU32 { .. }
            | SsaOp::AddF32(_, _)
            | SsaOp::SubF32(_, _)
            | SsaOp::MulF32(_, _)
            | SsaOp::MulLegacyF32(_, _)
            | SsaOp::MinF32(_, _)
            | SsaOp::MaxF32(_, _)
            | SsaOp::FmaF32(_, _, _)
            | SsaOp::Log2F32(_)
            | SsaOp::Exp2F32(_)
            | SsaOp::RcpF32(_)
            | SsaOp::RsqF32(_)
            | SsaOp::SqrtF32(_)
            | SsaOp::FloorF32(_)
            | SsaOp::FractF32(_)
            | SsaOp::CvtF32U32(_)
            | SsaOp::CvtU32F32(_)
            | SsaOp::CvtF32I32(_)
            | SsaOp::CvtI32F32(_)
            | SsaOp::Cmp { .. }
            | SsaOp::LogicalAnd(_, _)
            | SsaOp::LogicalOr(_, _)
            | SsaOp::LogicalXor(_, _)
            | SsaOp::LogicalNot(_)
            | SsaOp::SelectU32 { .. }
            | SsaOp::ExtractLane(_, _)
            | SsaOp::CodeDword { .. }
    ) || matches!(op, SsaOp::Alu { op, .. } if op.is_pure())
}

pub(crate) fn has_side_effect(op: &SsaOp) -> bool {
    matches!(
        op,
        SsaOp::BdaStore { .. }
            | SsaOp::BdaAtomic { .. }
            | SsaOp::LdsStoreU32 { .. }
            | SsaOp::LdsAtomicAddU32 { .. }
            | SsaOp::LdsAtomic { .. }
            | SsaOp::Alu {
                op: crate::alu::AluOp::Rmw { .. },
                ..
            }
            | SsaOp::SpillStore { .. }
            | SsaOp::LocalStore { .. }
            | SsaOp::ImageStore { .. }
            | SsaOp::ImageAtomic { .. }
            | SsaOp::Export { .. }
            | SsaOp::DemoteIfNot(_)
            | SsaOp::EmitVertex
            | SsaOp::EndPrimitive
            | SsaOp::SetMeshOutputs { .. }
            | SsaOp::TaskCounts { .. }
            | SsaOp::WorkgroupBarrier
            | SsaOp::MemoryBarrier { .. }
    )
}

pub(crate) fn resolve(map: &HashMap<ValueId, ValueId>, mut v: ValueId) -> ValueId {
    while let Some(&r) = map.get(&v) {
        v = r;
    }
    v
}

pub(crate) fn rewrite_operands(op: &mut SsaOp, repl: &HashMap<ValueId, ValueId>) {
    let mut f = |v: &mut ValueId| *v = resolve(repl, *v);
    if let Some(ix) = op.slot_index_mut() {
        f(ix);
    }
    match op {
        SsaOp::ConstU32(_)
        | SsaOp::ConstF32(_)
        | SsaOp::ConstBool(_)
        | SsaOp::PushConstSgpr(_)
        | SsaOp::DynTableWord(_)
        | SsaOp::ThreadId(_)
        | SsaOp::GroupId(_)
        | SsaOp::LocalThreadId(_)
        | SsaOp::LocalThreadIndex
        | SsaOp::StageInput(_)
        | SsaOp::SpillLoad { .. }
        | SsaOp::LocalLoad { .. }
        | SsaOp::WorkgroupBarrier
        | SsaOp::MemoryBarrier { .. } => {}
        SsaOp::Phi { incoming } => {
            for (_, v) in incoming {
                f(v);
            }
        }
        SsaOp::Alu { args, .. } => {
            for v in args {
                f(v);
            }
        }
        SsaOp::LdsAtomic {
            byte_addr,
            val,
            cmp,
            ..
        } => {
            f(byte_addr);
            f(val);
            if let Some(c) = cmp {
                f(c);
            }
        }
        SsaOp::BitcastU32ToF32(a)
        | SsaOp::BitcastF32ToU32(a)
        | SsaOp::UnpackLoU64(a)
        | SsaOp::UnpackHiU64(a)
        | SsaOp::Log2F32(a)
        | SsaOp::Exp2F32(a)
        | SsaOp::RcpF32(a)
        | SsaOp::RsqF32(a)
        | SsaOp::SqrtF32(a)
        | SsaOp::FloorF32(a)
        | SsaOp::FractF32(a)
        | SsaOp::CvtF32U32(a)
        | SsaOp::CvtU32F32(a)
        | SsaOp::CvtF32I32(a)
        | SsaOp::CvtI32F32(a)
        | SsaOp::LogicalNot(a)
        | SsaOp::WaveReadFirstLane(a)
        | SsaOp::WaveBallot64(a) => f(a),
        SsaOp::WaveBallot64Paired(a, b) => {
            f(a);
            f(b);
        }
        SsaOp::WaveAny(a)
        | SsaOp::QuadSwap { val: a, .. }
        | SsaOp::QuadBroadcast { val: a, .. }
        | SsaOp::LdsLoadU32 { byte_addr: a }
        | SsaOp::CodeDword { index: a, .. }
        | SsaOp::SpillStore { val: a, .. }
        | SsaOp::LocalStore { val: a, .. }
        | SsaOp::ExtractLane(a, _)
        | SsaOp::HalfToF32(a)
        | SsaOp::RoundEvenF32(a)
        | SsaOp::BdaLoad { addr: a, .. } => f(a),
        SsaOp::ImageSample {
            u,
            v,
            w,
            lod,
            bias,
            ext,
            ..
        } => {
            f(u);
            f(v);
            f(w);
            lod.iter_mut().for_each(&f);
            bias.iter_mut().for_each(&f);
            ext.values_mut().for_each(&f);
        }
        SsaOp::ImageSampleDref {
            u,
            v,
            w,
            dref,
            lod,
            ext,
            ..
        } => {
            f(u);
            f(v);
            f(w);
            f(dref);
            lod.iter_mut().for_each(&f);
            ext.values_mut().for_each(&f);
        }
        SsaOp::ImageGather {
            u, v, w, dref, ext, ..
        } => {
            f(u);
            f(v);
            f(w);
            dref.iter_mut().for_each(&f);
            ext.values_mut().for_each(&f);
        }
        SsaOp::ImageQuerySize { lod, .. } => {
            f(lod);
        }
        SsaOp::ImageQueryLod { u, v, w, .. } => {
            f(u);
            f(v);
            f(w);
        }
        SsaOp::ImageAtomic {
            x, y, z, val, cmp, ..
        } => {
            f(x);
            f(y);
            f(z);
            f(val);
            if let Some(c) = cmp {
                f(c);
            }
        }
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
            ..
        } => {
            f(tlas);
            f(flags);
            f(cull_mask);
            f(ox);
            f(oy);
            f(oz);
            f(t_min);
            f(dx);
            f(dy);
            f(dz);
            f(t_max);
        }
        SsaOp::ImageFetch { x, y, z, lod, .. } => {
            f(x);
            f(y);
            f(z);
            lod.iter_mut().for_each(&f);
        }
        SsaOp::ImageStore {
            x, y, z, values, ..
        } => {
            f(x);
            f(y);
            f(z);
            values.iter_mut().for_each(&f);
        }
        SsaOp::BdaAtomic { addr, val, cmp, .. } => {
            f(addr);
            f(val);
            cmp.iter_mut().for_each(&f);
        }
        SsaOp::WaveShuffle { val, lane } => {
            f(val);
            f(lane);
        }
        SsaOp::Export { values, .. } => values.iter_mut().for_each(&f),
        SsaOp::DemoteIfNot(cond) => f(cond),
        SsaOp::EmitVertex | SsaOp::EndPrimitive => {}
        SsaOp::SetMeshOutputs {
            vertices,
            primitives,
        } => {
            f(vertices);
            f(primitives);
        }
        SsaOp::TaskCounts { x, y, z } => {
            f(x);
            f(y);
            f(z);
        }
        SsaOp::PackU64 { lo: a, hi: b }
        | SsaOp::AddU32(a, b)
        | SsaOp::SubU32(a, b)
        | SsaOp::MulU32(a, b)
        | SsaOp::AddU64(a, b)
        | SsaOp::AndU64(a, b)
        | SsaOp::PackHalf2x16(a, b)
        | SsaOp::AndU32(a, b)
        | SsaOp::OrU32(a, b)
        | SsaOp::XorU32(a, b)
        | SsaOp::ShlU32(a, b)
        | SsaOp::LshrU32(a, b)
        | SsaOp::AshrI32(a, b)
        | SsaOp::AddF32(a, b)
        | SsaOp::SubF32(a, b)
        | SsaOp::MulF32(a, b)
        | SsaOp::MulLegacyF32(a, b)
        | SsaOp::MinF32(a, b)
        | SsaOp::MaxF32(a, b)
        | SsaOp::Cmp { a, b, .. }
        | SsaOp::LogicalAnd(a, b)
        | SsaOp::LogicalOr(a, b)
        | SsaOp::LogicalXor(a, b)
        | SsaOp::LdsStoreU32 {
            byte_addr: a,
            val: b,
        }
        | SsaOp::LdsAtomicAddU32 {
            byte_addr: a,
            val: b,
        } => {
            f(a);
            f(b);
        }
        SsaOp::FmaF32(a, b, c)
        | SsaOp::BfeU32 {
            src: a,
            offset: b,
            width: c,
        }
        | SsaOp::BfeI32 {
            src: a,
            offset: b,
            width: c,
        }
        | SsaOp::SelectU32 {
            cond: a,
            t: b,
            f: c,
        } => {
            f(a);
            f(b);
            f(c);
        }
        SsaOp::BdaStore { addr, values, .. } => {
            f(addr);
            for v in values {
                f(v);
            }
        }
        SsaOp::WavePermute { value, aux, .. } => {
            f(value);
            if let Some(a) = aux {
                f(a);
            }
        }
        SsaOp::BvhIntersectRay {
            pointer,
            desc,
            t_max,
            origin,
            dir,
            inv_dir,
        } => {
            pointer.iter_mut().for_each(&mut f);
            desc.iter_mut().for_each(&mut f);
            f(t_max);
            for v in [origin, dir, inv_dir] {
                v.iter_mut().for_each(&mut f);
            }
        }
    }
}

pub(crate) fn for_each_operand(op: &SsaOp, mut f: impl FnMut(ValueId)) {
    if let Some(ix) = op.slot_index() {
        f(ix);
    }
    match op {
        SsaOp::ConstU32(_)
        | SsaOp::ConstF32(_)
        | SsaOp::ConstBool(_)
        | SsaOp::PushConstSgpr(_)
        | SsaOp::DynTableWord(_)
        | SsaOp::ThreadId(_)
        | SsaOp::GroupId(_)
        | SsaOp::LocalThreadId(_)
        | SsaOp::LocalThreadIndex
        | SsaOp::StageInput(_)
        | SsaOp::SpillLoad { .. }
        | SsaOp::LocalLoad { .. }
        | SsaOp::WorkgroupBarrier
        | SsaOp::MemoryBarrier { .. } => {}
        SsaOp::Phi { incoming } => {
            for &(_, v) in incoming {
                f(v);
            }
        }
        SsaOp::Alu { args, .. } => {
            for &v in args {
                f(v);
            }
        }
        SsaOp::LdsAtomic {
            byte_addr,
            val,
            cmp,
            ..
        } => {
            f(*byte_addr);
            f(*val);
            if let Some(c) = cmp {
                f(*c);
            }
        }
        SsaOp::BitcastU32ToF32(a)
        | SsaOp::BitcastF32ToU32(a)
        | SsaOp::UnpackLoU64(a)
        | SsaOp::UnpackHiU64(a)
        | SsaOp::Log2F32(a)
        | SsaOp::Exp2F32(a)
        | SsaOp::RcpF32(a)
        | SsaOp::RsqF32(a)
        | SsaOp::SqrtF32(a)
        | SsaOp::FloorF32(a)
        | SsaOp::FractF32(a)
        | SsaOp::CvtF32U32(a)
        | SsaOp::CvtU32F32(a)
        | SsaOp::CvtF32I32(a)
        | SsaOp::CvtI32F32(a)
        | SsaOp::LogicalNot(a)
        | SsaOp::WaveReadFirstLane(a)
        | SsaOp::WaveBallot64(a) => f(*a),
        SsaOp::WaveBallot64Paired(a, b) => {
            f(*a);
            f(*b);
        }
        SsaOp::WaveAny(a)
        | SsaOp::QuadSwap { val: a, .. }
        | SsaOp::QuadBroadcast { val: a, .. }
        | SsaOp::LdsLoadU32 { byte_addr: a }
        | SsaOp::CodeDword { index: a, .. }
        | SsaOp::SpillStore { val: a, .. }
        | SsaOp::LocalStore { val: a, .. }
        | SsaOp::ExtractLane(a, _)
        | SsaOp::HalfToF32(a)
        | SsaOp::RoundEvenF32(a)
        | SsaOp::BdaLoad { addr: a, .. } => f(*a),
        SsaOp::ImageSample {
            u,
            v,
            w,
            lod,
            bias,
            ext,
            ..
        } => {
            f(*u);
            f(*v);
            f(*w);
            lod.iter().chain(bias.iter()).for_each(|&x| f(x));
            ext.values().for_each(&mut f);
        }
        SsaOp::ImageSampleDref {
            u,
            v,
            w,
            dref,
            lod,
            ext,
            ..
        } => {
            f(*u);
            f(*v);
            f(*w);
            f(*dref);
            lod.iter().for_each(|&x| f(x));
            ext.values().for_each(&mut f);
        }
        SsaOp::ImageGather {
            u, v, w, dref, ext, ..
        } => {
            f(*u);
            f(*v);
            f(*w);
            dref.iter().for_each(|&x| f(x));
            ext.values().for_each(&mut f);
        }
        SsaOp::ImageQuerySize { lod, .. } => {
            f(*lod);
        }
        SsaOp::ImageQueryLod { u, v, w, .. } => {
            f(*u);
            f(*v);
            f(*w);
        }
        SsaOp::ImageAtomic {
            x, y, z, val, cmp, ..
        } => {
            f(*x);
            f(*y);
            f(*z);
            f(*val);
            cmp.iter().for_each(|&c| f(c));
        }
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
            ..
        } => {
            f(*tlas);
            f(*flags);
            f(*cull_mask);
            f(*ox);
            f(*oy);
            f(*oz);
            f(*t_min);
            f(*dx);
            f(*dy);
            f(*dz);
            f(*t_max);
        }
        SsaOp::ImageFetch { x, y, z, lod, .. } => {
            f(*x);
            f(*y);
            f(*z);
            lod.iter().for_each(|&l| f(l));
        }
        SsaOp::ImageStore {
            x, y, z, values, ..
        } => {
            f(*x);
            f(*y);
            f(*z);
            values.iter().for_each(|&v| f(v));
        }
        SsaOp::BdaAtomic { addr, val, cmp, .. } => {
            f(*addr);
            f(*val);
            cmp.iter().for_each(|&c| f(c));
        }
        SsaOp::WaveShuffle { val, lane } => {
            f(*val);
            f(*lane);
        }
        SsaOp::Export { values, .. } => values.iter().for_each(|&v| f(v)),
        SsaOp::DemoteIfNot(cond) => f(*cond),
        SsaOp::EmitVertex | SsaOp::EndPrimitive => {}
        SsaOp::SetMeshOutputs {
            vertices,
            primitives,
        } => {
            f(*vertices);
            f(*primitives);
        }
        SsaOp::TaskCounts { x, y, z } => {
            f(*x);
            f(*y);
            f(*z);
        }
        SsaOp::PackU64 { lo: a, hi: b }
        | SsaOp::AddU32(a, b)
        | SsaOp::SubU32(a, b)
        | SsaOp::MulU32(a, b)
        | SsaOp::AddU64(a, b)
        | SsaOp::AndU64(a, b)
        | SsaOp::PackHalf2x16(a, b)
        | SsaOp::AndU32(a, b)
        | SsaOp::OrU32(a, b)
        | SsaOp::XorU32(a, b)
        | SsaOp::ShlU32(a, b)
        | SsaOp::LshrU32(a, b)
        | SsaOp::AshrI32(a, b)
        | SsaOp::AddF32(a, b)
        | SsaOp::SubF32(a, b)
        | SsaOp::MulF32(a, b)
        | SsaOp::MulLegacyF32(a, b)
        | SsaOp::MinF32(a, b)
        | SsaOp::MaxF32(a, b)
        | SsaOp::Cmp { a, b, .. }
        | SsaOp::LogicalAnd(a, b)
        | SsaOp::LogicalOr(a, b)
        | SsaOp::LogicalXor(a, b)
        | SsaOp::LdsStoreU32 {
            byte_addr: a,
            val: b,
        }
        | SsaOp::LdsAtomicAddU32 {
            byte_addr: a,
            val: b,
        } => {
            f(*a);
            f(*b);
        }
        SsaOp::FmaF32(a, b, c)
        | SsaOp::BfeU32 {
            src: a,
            offset: b,
            width: c,
        }
        | SsaOp::BfeI32 {
            src: a,
            offset: b,
            width: c,
        }
        | SsaOp::SelectU32 {
            cond: a,
            t: b,
            f: c,
        } => {
            f(*a);
            f(*b);
            f(*c);
        }
        SsaOp::BdaStore { addr, values, .. } => {
            f(*addr);
            for &v in values {
                f(v);
            }
        }
        SsaOp::WavePermute { value, aux, .. } => {
            f(*value);
            if let Some(a) = aux {
                f(*a);
            }
        }
        SsaOp::BvhIntersectRay {
            pointer,
            desc,
            t_max,
            origin,
            dir,
            inv_dir,
        } => {
            pointer.iter().chain(desc).for_each(|&v| f(v));
            f(*t_max);
            for v in [origin, dir, inv_dir] {
                v.iter().for_each(|&v| f(v));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2::AtomicOp;

    #[test]
    fn overlapping_address_expressions_block_store_forwarding() {
        let mut module = SsaModule::new([1, 1, 1]);
        let zero = module.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let base_lo = module.emit(0, Ty::U32, SsaOp::ConstU32(0x1000));
        let four_lo = module.emit(0, Ty::U32, SsaOp::ConstU32(4));
        let base = module.emit(
            0,
            Ty::U64,
            SsaOp::PackU64 {
                lo: base_lo,
                hi: zero,
            },
        );
        let four = module.emit(
            0,
            Ty::U64,
            SsaOp::PackU64 {
                lo: four_lo,
                hi: zero,
            },
        );
        let alias = module.emit(0, Ty::U64, SsaOp::AddU64(base, four));
        let value = module.emit(0, Ty::U32, SsaOp::ConstU32(17));
        let replacement = module.emit(0, Ty::U32, SsaOp::ConstU32(23));
        let store = |addr, byte_offset, value| SsaOp::BdaStore {
            addr,
            byte_offset,
            values: vec![value],
        };
        module.emit(0, Ty::U32, store(base, 4, value));
        module.emit(0, Ty::U32, store(alias, 0, replacement));
        let load = module.emit(
            0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr: base,
                byte_offset: 4,
                count: 1,
            },
        );
        module.emit(0, Ty::U32, store(base, 8, load));
        assert_eq!(optimize(&mut module).forwarded_loads, 0);
    }

    #[test]
    fn coalescing_does_not_move_reads_before_an_atomic_or_barrier() {
        let mut module = SsaModule::new([1, 1, 1]);
        let hi = module.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let lo = module.emit(0, Ty::U32, SsaOp::ConstU32(0x1000));
        let addr = module.emit(0, Ty::U64, SsaOp::PackU64 { lo, hi });
        let one = module.emit(0, Ty::U32, SsaOp::ConstU32(1));
        let load = |byte_offset| SsaOp::BdaLoad {
            addr,
            byte_offset,
            count: 1,
        };
        module.emit(0, Ty::U32, SsaOp::WorkgroupBarrier);
        let first = module.emit(0, Ty::U32, load(0));
        module.emit(0, Ty::U32, SsaOp::WorkgroupBarrier);
        module.emit(
            0,
            Ty::U32,
            SsaOp::BdaAtomic {
                op: AtomicOp::Add,
                addr,
                val: one,
                cmp: None,
            },
        );
        let mut values = vec![first];
        for offset in [4, 8, 12] {
            values.push(module.emit(0, Ty::U32, load(offset)));
        }
        module.emit(
            0,
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset: 16,
                values,
            },
        );
        let stats = optimize(&mut module);
        assert_eq!(stats.elided_barriers, 0);
        assert_eq!(stats.coalesced_loads, 0);
    }

    #[test]
    fn wave_read_first_lane_of_push_const_sgpr_folds() {
        let mut module = SsaModule::new([64, 1, 1]);
        let sgpr = module.emit(0, Ty::U32, SsaOp::PushConstSgpr(2));
        let first = module.emit(0, Ty::U32, SsaOp::WaveReadFirstLane(sgpr));
        let zero = module.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let addr = module.emit(0, Ty::U64, SsaOp::PackU64 { lo: sgpr, hi: zero });
        module.emit(
            0,
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset: 0,
                values: vec![first],
            },
        );
        let stats = optimize(&mut module);
        assert!(stats.gvn_reused >= 1);
    }

    #[test]
    fn opt_passes_preserve_cpu_oracle_parity() {
        let mut unopt = SsaModule::new([8, 1, 1]);
        let sgpr = unopt.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
        let first = unopt.emit(0, Ty::U32, SsaOp::WaveReadFirstLane(sgpr));
        let c5 = unopt.emit(0, Ty::U32, SsaOp::ConstU32(5));
        let c7 = unopt.emit(0, Ty::U32, SsaOp::ConstU32(7));
        let sum1 = unopt.emit(0, Ty::U32, SsaOp::AddU32(c5, c7));
        let sum2 = unopt.emit(0, Ty::U32, SsaOp::AddU32(c5, c7));
        let total = unopt.emit(0, Ty::U32, SsaOp::AddU32(sum1, sum2));
        let out = unopt.emit(0, Ty::U32, SsaOp::AddU32(total, first));
        unopt.emit(0, Ty::U32, SsaOp::WorkgroupBarrier);
        unopt.emit(0, Ty::U32, SsaOp::WorkgroupBarrier);
        let tid = unopt.emit(0, Ty::U32, SsaOp::ThreadId(0));
        let four = unopt.emit(0, Ty::U32, SsaOp::ConstU32(4));
        let off = unopt.emit(0, Ty::U32, SsaOp::MulU32(tid, four));
        unopt.emit(
            0,
            Ty::U32,
            SsaOp::LdsStoreU32 {
                byte_addr: off,
                val: out,
            },
        );

        let mut opt_mod = unopt.clone();
        let stats = optimize(&mut opt_mod);
        assert!(stats.elided_barriers >= 1);
        assert!(stats.folded_consts >= 1);

        let mut oracle_a = crate::interp::CpuShaderOracle::new();
        let mut oracle_b = crate::interp::CpuShaderOracle::new();
        let mut cfg = crate::interp::OracleConfig::default();
        cfg.user_sgprs[0] = 42;
        let _ = oracle_a.run_cfg(&unopt, &cfg, 1024);
        let _ = oracle_b.run_cfg(&opt_mod, &cfg, 1024);
        assert_eq!(oracle_a.lds, oracle_b.lds);
        assert_eq!(oracle_b.lds.get(&0).copied(), Some(66));
    }

    #[test]
    fn finds_same_base_global_load_clusters_within_256b_and_splits_on_barrier() {
        let mut m = SsaModule::new([64, 1, 1]);
        let base = m.emit(0, Ty::U64, SsaOp::ConstU32(0));
        let _l0 = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr: base,
                byte_offset: 0,
                count: 1,
            },
        );
        let _l1 = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr: base,
                byte_offset: 32,
                count: 1,
            },
        );
        let _l2 = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr: base,
                byte_offset: 60,
                count: 1,
            },
        );
        m.emit(0, Ty::U32, SsaOp::WorkgroupBarrier);
        let _l3 = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr: base,
                byte_offset: 64,
                count: 1,
            },
        );
        let clusters = find_same_base_global_load_clusters(&m);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].loads.len(), 3);
        assert_eq!(clusters[0].min_offset, 0);
        assert_eq!(clusters[0].max_end_offset, 64);
        assert_eq!(clusters[0].dwordx4_chunks, 4);
    }

    #[test]
    fn wave_uniform_smem_marks_s_load_dword_uniform() {
        use crate::rdna2::{DecodedInst, Inst};
        let prog = vec![
            DecodedInst {
                pc: 0,
                len_dw: 2,
                inst: Inst::SLoadDword {
                    dst: 4,
                    sbase: 0,
                    offset: 0,
                    count: 4,
                    soffset: None,
                },
            },
            DecodedInst {
                pc: 2,
                len_dw: 2,
                inst: Inst::SLoadDword {
                    dst: 8,
                    sbase: 4,
                    offset: 16,
                    count: 1,
                    soffset: None,
                },
            },
        ];
        let analysis = analyze_wave_uniform_smem(&prog);
        assert!(analysis.uniform_smem_pcs.contains(&0));
        assert!(analysis.uniform_smem_pcs.contains(&2));
        assert!(analysis.nonuniform_smem_pcs.is_empty());
    }
}

/// A cluster of 2+ consecutive same-base `BdaLoad`s within a 256-byte window
/// that can share 1 directory lookup, 1 fault check, and vectorized `dwordx4` loads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalLoadCluster {
    pub block_idx: usize,
    pub base_addr: ValueId,
    pub min_offset: u32,
    pub max_end_offset: u32,
    pub loads: Vec<(ValueId, u32, u8)>,
    /// Number of vectorized `dwordx4` (16B) chunks covering `[min_offset, max_end_offset)`.
    pub dwordx4_chunks: u32,
}

/// Identifies clusters of 2+ same-base `BdaLoad`s within a 256-byte span in each
/// basic block, flushing clusters across side-effecting instructions.
pub fn find_same_base_global_load_clusters(module: &SsaModule) -> Vec<GlobalLoadCluster> {
    const MAX_SPAN_BYTES: u32 = 256;
    let mut clusters = Vec::new();

    for (block_idx, block) in module.blocks.iter().enumerate() {
        let mut active: HashMap<ValueId, Vec<(ValueId, u32, u8)>> = HashMap::default();
        let flush = |active: &mut HashMap<ValueId, Vec<(ValueId, u32, u8)>>,
                     clusters: &mut Vec<GlobalLoadCluster>| {
            for (base_addr, mut items) in active.drain() {
                if items.len() < 2 {
                    continue;
                }
                items.sort_by_key(|&(_, off, _)| off);
                let mut start = 0usize;
                while start < items.len() {
                    let min_off = items[start].1;
                    let mut end = start + 1;
                    let mut max_end = min_off + u32::from(items[start].2) * 4;
                    while end < items.len() {
                        let cand_end = items[end].1 + u32::from(items[end].2) * 4;
                        if cand_end.saturating_sub(min_off) <= MAX_SPAN_BYTES {
                            max_end = max_end.max(cand_end);
                            end += 1;
                        } else {
                            break;
                        }
                    }
                    if end - start >= 2 {
                        let span_bytes = max_end - min_off;
                        let dwordx4_chunks = span_bytes.div_ceil(16);
                        clusters.push(GlobalLoadCluster {
                            block_idx,
                            base_addr,
                            min_offset: min_off,
                            max_end_offset: max_end,
                            loads: items[start..end].to_vec(),
                            dwordx4_chunks,
                        });
                    }
                    start = end;
                }
            }
        };

        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            match &inst.op {
                op if has_side_effect(op) => flush(&mut active, &mut clusters),
                SsaOp::BdaLoad {
                    addr,
                    byte_offset,
                    count,
                } => {
                    active
                        .entry(*addr)
                        .or_default()
                        .push((inst.id, *byte_offset, *count));
                }
                _ => {}
            }
        }
        flush(&mut active, &mut clusters);
    }

    clusters
}

/// Classification of SMEM `s_load_dword*` instructions whose base SGPR is
/// wave-uniform (`nonuniform = false`), avoiding non-uniform descriptor waterfalls.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SmemUniformAnalysis {
    /// PCs of `s_load_dword*` instructions proven wave-uniform (`nonuniform = false`).
    pub uniform_smem_pcs: HashSet<usize>,
    /// PCs of `s_load_dword*` instructions requiring dynamic/non-uniform handles.
    pub nonuniform_smem_pcs: HashSet<usize>,
}

/// Analyzes decoded RDNA2 instructions to identify wave-uniform `s_load_dword*`
/// operations (scalar base registers not fed by divergent per-lane operations).
///
/// `v_readfirstlane_b32` uniformity is scoped to the current straight-line
/// basic block and invalidated across branch boundaries, branch targets, or
/// `EXEC` mask changes so divergent loop/waterfall values cannot leak as
/// wave-uniform after reconvergence.
pub fn analyze_wave_uniform_smem(program: &[crate::rdna2::DecodedInst]) -> SmemUniformAnalysis {
    use crate::rdna2::{Inst, Operand};
    let mut out = SmemUniformAnalysis::default();
    let mut divergent_sgprs: HashSet<u8> = HashSet::default();
    let mut readfirstlane_only_sgprs: HashSet<u8> = HashSet::default();

    // Collect branch target PCs so we detect control-flow join/loop headers.
    let mut branch_targets: HashSet<usize> = HashSet::default();
    for di in program {
        let target = match &di.inst {
            Inst::SBranch { target_dw }
            | Inst::SCBranchScc { target_dw, .. }
            | Inst::SCBranchVccz { target_dw }
            | Inst::SCBranchVccnz { target_dw }
            | Inst::SCBranchExecz { target_dw }
            | Inst::SCBranchExecnz { target_dw } => Some(*target_dw),
            _ => None,
        };
        if let Some(target_dw) = target {
            branch_targets.insert(target_dw);
        }
    }

    let op_divergent = |s: &Operand, div: &HashSet<u8>| -> bool {
        match *s {
            Operand::Sgpr(r) => div.contains(&r),
            Operand::Vgpr(_) => true,
            _ => false,
        }
    };

    let flush_readfirstlane = |rfl: &mut HashSet<u8>, div: &mut HashSet<u8>| {
        for r in rfl.drain() {
            div.insert(r);
        }
    };

    for di in program {
        if branch_targets.contains(&di.pc) {
            flush_readfirstlane(&mut readfirstlane_only_sgprs, &mut divergent_sgprs);
        }
        match &di.inst {
            Inst::VReadFirstLaneB32 { dst, .. } => {
                divergent_sgprs.remove(dst);
                readfirstlane_only_sgprs.insert(*dst);
            }
            Inst::SMovB32 { dst, src0 } => {
                if op_divergent(src0, &divergent_sgprs) {
                    divergent_sgprs.insert(*dst);
                    readfirstlane_only_sgprs.remove(dst);
                } else {
                    divergent_sgprs.remove(dst);
                    if matches!(src0, Operand::Sgpr(s) if readfirstlane_only_sgprs.contains(s)) {
                        readfirstlane_only_sgprs.insert(*dst);
                    } else {
                        readfirstlane_only_sgprs.remove(dst);
                    }
                }
                if matches!(*dst, 126 | 127) {
                    flush_readfirstlane(&mut readfirstlane_only_sgprs, &mut divergent_sgprs);
                }
            }
            Inst::SMovkI32 { dst, .. } => {
                divergent_sgprs.remove(dst);
                readfirstlane_only_sgprs.remove(dst);
                if matches!(*dst, 126 | 127) {
                    flush_readfirstlane(&mut readfirstlane_only_sgprs, &mut divergent_sgprs);
                }
            }
            Inst::Valu {
                sdst: Some(dst), ..
            } => {
                divergent_sgprs.insert(*dst);
                readfirstlane_only_sgprs.remove(dst);
            }
            Inst::Salu {
                dst, src0, src1, ..
            } => {
                if op_divergent(src0, &divergent_sgprs) || op_divergent(src1, &divergent_sgprs) {
                    divergent_sgprs.insert(*dst);
                    readfirstlane_only_sgprs.remove(dst);
                } else {
                    divergent_sgprs.remove(dst);
                    let from_rfl = matches!(src0, Operand::Sgpr(s) if readfirstlane_only_sgprs.contains(s))
                        || matches!(src1, Operand::Sgpr(s) if readfirstlane_only_sgprs.contains(s));
                    if from_rfl {
                        readfirstlane_only_sgprs.insert(*dst);
                    } else {
                        readfirstlane_only_sgprs.remove(dst);
                    }
                }
            }
            Inst::SAndSaveExecB64 { .. }
            | Inst::SOrSaveExecB64 { .. }
            | Inst::SMovB64 { dst: 126, .. }
            | Inst::VCmpx { .. }
            | Inst::SSaveExec { .. }
            | Inst::SMask2 { .. }
            | Inst::SBranch { .. }
            | Inst::SCBranchScc { .. }
            | Inst::SCBranchVccz { .. }
            | Inst::SCBranchVccnz { .. }
            | Inst::SCBranchExecz { .. }
            | Inst::SCBranchExecnz { .. } => {
                flush_readfirstlane(&mut readfirstlane_only_sgprs, &mut divergent_sgprs);
            }
            Inst::SLoadDword { sbase, soffset, .. } => {
                let s0 = *sbase;
                let s1 = sbase.saturating_add(1);
                if divergent_sgprs.contains(&s0)
                    || divergent_sgprs.contains(&s1)
                    || soffset.is_some_and(|r| divergent_sgprs.contains(&r))
                {
                    out.nonuniform_smem_pcs.insert(di.pc);
                } else {
                    out.uniform_smem_pcs.insert(di.pc);
                }
            }
            _ => {}
        }
    }

    out
}

/// S5: Reuses dominated raw SRV `BdaLoad` instructions across basic blocks when
/// no intervening store, atomic, or barrier can invalidate the address.
///
/// Returns the number of redundant loads eliminated.
pub fn reuse_dominated_raw_srv_loads(module: &mut SsaModule) -> usize {
    let n = module.blocks.len();
    if n == 0 {
        return 0;
    }

    // A load in a dominating block is reused only when nothing in the
    // shader writes memory: a write on some path between the two (in a
    // block that dominates neither) would otherwise be missed. With writes,
    // loads are reused within a block, up to the next write.
    let writes = module
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| !i.dead && is_mem_write_or_barrier(&i.op));

    let idom = if writes {
        None
    } else {
        Some(immediate_dominators(module))
    };
    // Children in the dominator tree, walked depth first with a scoped
    // table: what a block adds is taken back when its subtree is done.
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roots = Vec::new();
    for b in 0..n {
        match idom.as_ref().and_then(|d| d[b]) {
            Some(d) => children[d].push(b),
            _ => roots.push(b),
        }
    }

    type Key = (ValueId, u32, u8);
    let mut available: HashMap<Key, ValueId> = HashMap::default();
    let mut undo: Vec<(Key, Option<ValueId>)> = Vec::new();
    let mut replacements: HashMap<ValueId, ValueId> = HashMap::default();
    let mut reused = 0usize;

    for root in roots.into_iter().rev() {
        // (block, undo mark, entered)
        let mut stack: Vec<(usize, usize, bool)> = vec![(root, 0, false)];
        while let Some((bi, mark, entered)) = stack.pop() {
            if entered {
                while undo.len() > mark {
                    let (k, prev) = undo.pop().expect("undo entry");
                    match prev {
                        Some(v) => available.insert(k, v),
                        None => available.remove(&k),
                    };
                }
                continue;
            }
            let mark = undo.len();
            stack.push((bi, mark, true));
            for inst in &mut module.blocks[bi].insts {
                if inst.dead {
                    continue;
                }
                if is_mem_write_or_barrier(&inst.op) {
                    // Only reached when `writes`: no block inherits.
                    for (k, _) in available.drain() {
                        undo.push((k, None));
                    }
                    continue;
                }
                if let SsaOp::BdaLoad {
                    addr,
                    byte_offset,
                    count,
                } = inst.op
                {
                    let key = (addr, byte_offset, count);
                    if let Some(&prev) = available.get(&key) {
                        replacements.insert(inst.id, prev);
                        inst.dead = true;
                        reused += 1;
                    } else {
                        let before = available.insert(key, inst.id);
                        undo.push((key, before));
                    }
                }
            }
            if writes {
                // Every block is its own root: start the next one empty.
                available.clear();
                undo.truncate(mark);
            }
            for &c in children[bi].iter().rev() {
                stack.push((c, 0, false));
            }
        }
        available.clear();
        undo.clear();
    }

    if !replacements.is_empty() {
        rewrite_all_uses(module, &replacements);
    }
    reused
}

/// Each block's immediate dominator, `None` for a root: the entry, and the
/// first block (in index order) of each region the entry does not reach.
/// Cooper, Harvey and Kennedy's iteration over reverse post-order, from a
/// virtual root above all of them.
pub(crate) fn immediate_dominators(module: &SsaModule) -> Vec<Option<usize>> {
    let n = module.blocks.len();
    let virt = n;
    let mut succs: Vec<Vec<usize>> = module
        .blocks
        .iter()
        .map(|b| b.term.successors().into_iter().filter(|&s| s < n).collect())
        .collect();
    succs.push(Vec::new());
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for (b, ss) in succs.iter().enumerate() {
        for &s in ss {
            preds[s].push(b);
        }
    }
    // Post-order from each root in turn (the entry first); each root hangs
    // under the virtual root.
    let mut seen = vec![false; n + 1];
    let mut post = Vec::with_capacity(n + 1);
    for r in 0..n {
        if seen[r] {
            continue;
        }
        preds[r].push(virt);
        succs[virt].push(r);
        seen[r] = true;
        let mut stack: Vec<(usize, usize)> = vec![(r, 0)];
        while let Some((b, i)) = stack.pop() {
            if let Some(&s) = succs[b].get(i) {
                stack.push((b, i + 1));
                if !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
            }
        }
    }
    post.push(virt);
    let mut order = vec![0usize; n + 1];
    for (i, &b) in post.iter().enumerate() {
        order[b] = i;
    }
    let mut idom: Vec<Option<usize>> = vec![None; n + 1];
    idom[virt] = Some(virt);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in post.iter().rev() {
            if b == virt {
                continue;
            }
            let mut new: Option<usize> = None;
            for &p in &preds[b] {
                if idom[p].is_none() {
                    continue;
                }
                new = Some(match new {
                    None => p,
                    Some(mut x) => {
                        let mut y = p;
                        while x != y {
                            while order[x] < order[y] {
                                x = idom[x].expect("processed");
                            }
                            while order[y] < order[x] {
                                y = idom[y].expect("processed");
                            }
                        }
                        x
                    }
                });
            }
            if new.is_some() && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom.truncate(n);
    idom.into_iter().map(|d| d.filter(|&d| d != virt)).collect()
}

fn is_mem_write_or_barrier(op: &SsaOp) -> bool {
    matches!(
        op,
        SsaOp::BdaStore { .. }
            | SsaOp::BdaAtomic { .. }
            | SsaOp::WorkgroupBarrier
            | SsaOp::MemoryBarrier { .. }
    )
}

fn rewrite_all_uses(module: &mut SsaModule, map: &HashMap<ValueId, ValueId>) {
    for blk in &mut module.blocks {
        for inst in &mut blk.insts {
            if inst.dead {
                continue;
            }
            rewrite_operands(&mut inst.op, map);
        }
        if let Some(cond) = blk.term.cond_mut() {
            if let Some(&r) = map.get(cond) {
                *cond = r;
            }
        }
    }
    if let Some((_, is_back)) = &mut module.state_machine_back_edge {
        if let Some(&r) = map.get(is_back) {
            *is_back = r;
        }
    }
}

/// S6: Descriptor window check reuse, shared carry window, and `rodata` probe skipping.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DescriptorWindowPlan {
    /// Number of scalar `BdaLoad` window bounds checks reused within the same 64 KiB window.
    pub reused_window_checks: usize,
    /// Number of flat loads sharing a carry-add base window.
    pub shared_carry_windows: usize,
    /// True when the shader contains no `s_getpc_b64` and can skip `rodata` probes.
    pub skip_rodata_probes: bool,
}

/// Returns `true` when the decoded RDNA2 program contains an `s_getpc_b64`
/// instruction and therefore needs `rodata` address probes (S6).
pub fn program_needs_rodata_probe(program: &[crate::rdna2::DecodedInst]) -> bool {
    use crate::rdna2::Inst;
    program
        .iter()
        .any(|di| matches!(di.inst, Inst::SGetPc { .. }))
}

/// Analyzes descriptor window bounds-check reuse and shared carry windows
/// across `BdaLoad`s in `module` (S6).
pub fn analyze_descriptor_windows(
    module: &SsaModule,
    program: &[crate::rdna2::DecodedInst],
) -> DescriptorWindowPlan {
    const WINDOW_BYTES: u32 = 64 * 1024;
    let mut plan = DescriptorWindowPlan {
        skip_rodata_probes: !program_needs_rodata_probe(program),
        ..Default::default()
    };

    for blk in &module.blocks {
        let mut seen_windows: HashSet<(ValueId, u32)> = HashSet::default();
        let mut carry_bases: HashMap<ValueId, usize> = HashMap::default();
        for inst in &blk.insts {
            if inst.dead {
                continue;
            }
            if let SsaOp::BdaLoad {
                addr, byte_offset, ..
            } = inst.op
            {
                let window_idx = byte_offset / WINDOW_BYTES;
                if !seen_windows.insert((addr, window_idx)) {
                    plan.reused_window_checks += 1;
                }
                let count = carry_bases.entry(addr).or_insert(0);
                *count += 1;
                if *count > 1 {
                    plan.shared_carry_windows += 1;
                }
            }
        }
    }

    plan
}

#[cfg(test)]
mod s5_s6_tests {
    use super::*;
    use crate::ssa::{SsaModule, SsaOp, Terminator, Ty};

    #[test]
    fn dominated_raw_srv_load_reused_across_blocks() {
        let mut m = SsaModule::new([64, 1, 1]);
        let b0 = m.new_block();
        let b1 = m.new_block();
        let addr = m.emit(b0, Ty::U64, SsaOp::ConstU32(0x1000));
        let l0 = m.emit(
            b0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 16,
                count: 1,
            },
        );
        m.blocks[b0].term = Terminator::Branch(b1);

        let l1 = m.emit(
            b1,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 16,
                count: 1,
            },
        );
        let sum = m.emit(b1, Ty::U32, SsaOp::AddU32(l0, l1));
        m.blocks[b1].term = Terminator::Return;

        let reused = reuse_dominated_raw_srv_loads(&mut m);
        assert_eq!(reused, 1);
        // Verify l1 was marked dead and sum now uses (l0, l0).
        let sum_inst = m.blocks[b1].insts.iter().find(|i| i.id == sum).unwrap();
        assert_eq!(sum_inst.op, SsaOp::AddU32(l0, l0));
    }

    /// A store on one path between two loads (in a block that dominates
    /// neither) keeps the second load: it may read what the store wrote.
    #[test]
    fn load_after_a_store_on_a_side_path_is_not_reused() {
        let mut m = SsaModule::new([64, 1, 1]);
        let side = m.new_block();
        let join = m.new_block();
        let addr = m.emit(0, Ty::U64, SsaOp::ConstU32(0x1000));
        let cond = m.emit(0, Ty::Bool, SsaOp::ConstBool(true));
        let l0 = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 16,
                count: 1,
            },
        );
        m.blocks[0].term = Terminator::BranchCond {
            cond,
            true_block: side,
            false_block: join,
            merge_block: join,
        };
        m.emit(
            side,
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset: 16,
                values: vec![l0],
            },
        );
        m.blocks[side].term = Terminator::Branch(join);
        let l1 = m.emit(
            join,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 16,
                count: 1,
            },
        );
        m.blocks[join].term = Terminator::Return;

        assert_eq!(reuse_dominated_raw_srv_loads(&mut m), 0);
        assert!(
            !m.blocks[join]
                .insts
                .iter()
                .find(|i| i.id == l1)
                .unwrap()
                .dead
        );
    }

    #[test]
    fn descriptor_window_reuse_and_skip_rodata_probe() {
        let mut m = SsaModule::new([64, 1, 1]);
        let b0 = m.new_block();
        let addr = m.emit(b0, Ty::U64, SsaOp::ConstU32(0x2000));
        let _a = m.emit(
            b0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 0,
                count: 1,
            },
        );
        let _b = m.emit(
            b0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 16,
                count: 1,
            },
        );
        let _c = m.emit(
            b0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 64,
                count: 1,
            },
        );

        let plan_no_getpc = analyze_descriptor_windows(&m, &[]);
        assert!(plan_no_getpc.skip_rodata_probes);
        assert_eq!(plan_no_getpc.reused_window_checks, 2);
        assert_eq!(plan_no_getpc.shared_carry_windows, 2);

        let prog_with_getpc = vec![crate::rdna2::DecodedInst {
            pc: 0,
            len_dw: 1,
            inst: crate::rdna2::Inst::SGetPc {
                dst: 0,
                next_byte: 4,
            },
        }];
        let plan_with_getpc = analyze_descriptor_windows(&m, &prog_with_getpc);
        assert!(!plan_with_getpc.skip_rodata_probes);
    }

    #[test]
    fn static_lds_alias_and_init_hoist_folding() {
        let mut m = SsaModule::new([64, 1, 1]);
        let b0 = m.new_block();
        let addr0 = m.emit(b0, Ty::U32, SsaOp::ConstU32(64));
        let val = m.emit(b0, Ty::U32, SsaOp::ConstU32(0x1234_5678));
        let _st = m.emit(
            b0,
            Ty::U32,
            SsaOp::LdsStoreU32 {
                byte_addr: addr0,
                val,
            },
        );
        let ld = m.emit(b0, Ty::U32, SsaOp::LdsLoadU32 { byte_addr: addr0 });
        let use_ld = m.emit(b0, Ty::U32, SsaOp::AddU32(ld, val));
        m.blocks[b0].term = Terminator::Return;

        let stats = fold_static_lds_aliases_and_hoist_inits(&mut m);
        assert_eq!(stats.folded_static_loads, 1);
        let inst = m.blocks[b0].insts.iter().find(|i| i.id == use_ld).unwrap();
        assert_eq!(inst.op, SsaOp::AddU32(val, val));
    }
}

/// Statistics from static LDS alias & init-hoist folding (S8).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct StaticLdsFoldStats {
    /// Number of static-address `LdsLoadU32`s folded directly to their dominating constant/init store.
    pub folded_static_loads: usize,
    /// Number of constant-offset LDS stores identified as hoistable init writes.
    pub hoistable_init_stores: usize,
}

/// S8: Folds static-offset `LdsLoadU32`s to their dominating `LdsStoreU32` values when
/// no barrier or aliasing dynamic LDS write intervenes, and counts hoistable
/// static LDS init stores.
pub fn fold_static_lds_aliases_and_hoist_inits(module: &mut SsaModule) -> StaticLdsFoldStats {
    let mut const_u32: HashMap<ValueId, u32> = HashMap::default();
    for blk in &module.blocks {
        for inst in &blk.insts {
            if !inst.dead {
                if let SsaOp::ConstU32(c) = inst.op {
                    const_u32.insert(inst.id, c);
                }
            }
        }
    }

    let mut stats = StaticLdsFoldStats::default();
    let mut replacements: HashMap<ValueId, ValueId> = HashMap::default();

    for blk in &mut module.blocks {
        let mut known_lds: HashMap<u32, ValueId> = HashMap::default();
        for inst in &mut blk.insts {
            if inst.dead {
                continue;
            }
            match inst.op {
                SsaOp::WorkgroupBarrier => {
                    known_lds.clear();
                }
                SsaOp::LdsStoreU32 { byte_addr, val } => {
                    if let Some(&off) = const_u32.get(&byte_addr) {
                        if const_u32.contains_key(&val) && !known_lds.contains_key(&off) {
                            stats.hoistable_init_stores += 1;
                        }
                        known_lds.insert(off, val);
                    } else {
                        // Dynamic LDS store may alias any static slot.
                        known_lds.clear();
                    }
                }
                SsaOp::LdsLoadU32 { byte_addr } => {
                    if let Some(&off) = const_u32.get(&byte_addr) {
                        if let Some(&stored) = known_lds.get(&off) {
                            replacements.insert(inst.id, stored);
                            inst.dead = true;
                            stats.folded_static_loads += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if !replacements.is_empty() {
        rewrite_all_uses(module, &replacements);
    }
    stats
}

// ---------------------------------------------------------------------------
// 2.6: Extended `bounded()` Value-Range Analysis & `fma(a, a, c)` Floor Fix
// ---------------------------------------------------------------------------

/// Strips transparent bitcast wrappers (`u32 <-> f32`) when inspecting float
/// value-range properties in `fmin`/`fmax` and `bounded()`.
fn strip_bitcast<'a>(defs: &'a HashMap<ValueId, &'a SsaOp>, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        match defs.get(&v) {
            Some(SsaOp::BitcastU32ToF32(inner)) | Some(SsaOp::BitcastF32ToU32(inner)) => {
                v = *inner;
            }
            _ => break,
        }
    }
    v
}

/// Returns `Some(f32)` if `v` is a finite `ConstF32` (unwrapping bitcasts).
fn finite_const_f32<'a>(defs: &'a HashMap<ValueId, &'a SsaOp>, v: ValueId) -> Option<f32> {
    let s = strip_bitcast(defs, v);
    if let Some(SsaOp::ConstF32(bits)) = defs.get(&s) {
        let f = f32::from_bits(*bits);
        if f.is_finite() {
            return Some(f);
        }
    }
    None
}

/// Returns `true` when `v` is provably an exact non-negative finite float
/// (`>= 0.0`, never NaN, never negative).
pub fn exact_nonneg<'a>(
    defs: &'a HashMap<ValueId, &'a SsaOp>,
    v: ValueId,
    budget: &mut usize,
    visited: &mut HashSet<ValueId>,
) -> bool {
    if *budget == 0 {
        return false;
    }
    let s = strip_bitcast(defs, v);
    if !visited.insert(s) {
        return false;
    }
    *budget -= 1;

    let res = match defs.get(&s) {
        Some(SsaOp::ConstF32(bits)) => {
            let f = f32::from_bits(*bits);
            f.is_finite() && f >= 0.0
        }
        Some(SsaOp::CvtF32U32(_)) => true,
        Some(SsaOp::MulF32(a, b)) if a == b => bounded_in(defs, *a, budget, visited),
        Some(SsaOp::FmaF32(a, b, c)) if a == b => {
            bounded_in(defs, *a, budget, visited) && exact_nonneg(defs, *c, budget, visited)
        }
        Some(SsaOp::SqrtF32(x)) => exact_nonneg(defs, *x, budget, visited),
        Some(SsaOp::Exp2F32(x)) => bounded_in(defs, *x, budget, visited),
        Some(SsaOp::AddF32(a, b)) => {
            exact_nonneg(defs, *a, budget, visited) && exact_nonneg(defs, *b, budget, visited)
        }
        Some(SsaOp::SubF32(a, b)) if finite_const_f32(defs, *b) == Some(0.0) => {
            exact_nonneg(defs, *a, budget, visited)
        }
        Some(SsaOp::MaxF32(a, b)) => {
            exact_nonneg(defs, *a, budget, visited) || exact_nonneg(defs, *b, budget, visited)
        }
        Some(SsaOp::Phi { incoming }) if !incoming.is_empty() => incoming
            .iter()
            .all(|(_, val)| exact_nonneg(defs, *val, budget, visited)),
        _ => false,
    };

    visited.remove(&s);
    res
}

/// Extended value-range `bounded()` analysis: returns `true` when `v` is
/// provably finite (never NaN/Inf), covering:
/// - finite constants & integer-to-float conversions,
/// - zero-identity `AddF32` / `SubF32` (`x + 0.0`, `x - 0.0`),
/// - budgeted acyclic `Phi` nodes,
/// - `exp2` / `sqrt` via `exact_nonneg`,
/// - float division by finite non-zero constant (`MulF32(x, RcpF32(c))`),
/// - `strip_bitcast` in `MinF32` / `MaxF32`,
/// - `FmaF32(a, a, c)` and `FloorF32` with corrected `fma(a, a, c)` floor bound.
pub fn bounded_in<'a>(
    defs: &'a HashMap<ValueId, &'a SsaOp>,
    v: ValueId,
    budget: &mut usize,
    visited: &mut HashSet<ValueId>,
) -> bool {
    if *budget == 0 {
        return false;
    }
    let s = strip_bitcast(defs, v);
    if !visited.insert(s) {
        return false;
    }
    *budget -= 1;

    let res = match defs.get(&s) {
        Some(SsaOp::ConstF32(bits)) => f32::from_bits(*bits).is_finite(),
        Some(SsaOp::CvtF32U32(_)) | Some(SsaOp::CvtF32I32(_)) => true,
        // Zero-identity Add / Sub: x + 0.0 or x - 0.0 preserves boundedness of x.
        Some(SsaOp::AddF32(a, b)) => {
            let zero_identity =
                finite_const_f32(defs, *a) == Some(0.0) || finite_const_f32(defs, *b) == Some(0.0);
            if zero_identity {
                if finite_const_f32(defs, *a) == Some(0.0) {
                    bounded_in(defs, *b, budget, visited)
                } else {
                    bounded_in(defs, *a, budget, visited)
                }
            } else {
                bounded_in(defs, *a, budget, visited) && bounded_in(defs, *b, budget, visited)
            }
        }
        Some(SsaOp::SubF32(a, b)) => {
            if finite_const_f32(defs, *b) == Some(0.0) {
                bounded_in(defs, *a, budget, visited)
            } else {
                bounded_in(defs, *a, budget, visited) && bounded_in(defs, *b, budget, visited)
            }
        }
        // Float div by finite non-zero constant (encoded as x * rcp(c) or x * (1/c)).
        Some(SsaOp::MulF32(a, b)) => {
            let b_div_const = match defs.get(&strip_bitcast(defs, *b)) {
                Some(SsaOp::RcpF32(c)) => finite_const_f32(defs, *c).is_some_and(|f| f != 0.0),
                _ => finite_const_f32(defs, *b).is_some_and(|f| f != 0.0),
            };
            if b_div_const {
                bounded_in(defs, *a, budget, visited)
            } else {
                bounded_in(defs, *a, budget, visited) && bounded_in(defs, *b, budget, visited)
            }
        }
        // `strip` in fmin/fmax: either operand finite guarantees finite result under IEEE min/max.
        Some(SsaOp::MinF32(a, b)) | Some(SsaOp::MaxF32(a, b)) => {
            let sa = strip_bitcast(defs, *a);
            let sb = strip_bitcast(defs, *b);
            bounded_in(defs, sa, budget, visited) || bounded_in(defs, sb, budget, visited)
        }
        Some(SsaOp::SqrtF32(x)) => exact_nonneg(defs, *x, budget, visited),
        Some(SsaOp::Exp2F32(x)) => bounded_in(defs, *x, budget, visited),
        Some(SsaOp::FmaF32(a, b, c)) => {
            bounded_in(defs, *a, budget, visited)
                && (a == b || bounded_in(defs, *b, budget, visited))
                && bounded_in(defs, *c, budget, visited)
        }
        Some(SsaOp::FloorF32(x)) => bounded_in(defs, *x, budget, visited),
        // Budgeted acyclic Phi: bounded if all incoming values are bounded.
        Some(SsaOp::Phi { incoming }) if !incoming.is_empty() => incoming
            .iter()
            .all(|(_, val)| bounded_in(defs, *val, budget, visited)),
        _ => false,
    };

    visited.remove(&s);
    res
}

/// Top-level entry point for extended `bounded()` analysis on an `SsaModule`.
pub fn is_value_bounded(module: &SsaModule, v: ValueId) -> bool {
    let mut defs: HashMap<ValueId, &SsaOp> = HashMap::default();
    for blk in &module.blocks {
        for inst in &blk.insts {
            if !inst.dead {
                defs.insert(inst.id, &inst.op);
            }
        }
    }
    let mut budget = 32usize;
    let mut visited = HashSet::default();
    bounded_in(&defs, v, &mut budget, &mut visited)
}

/// Computes the exact lower bound of `floor(fma(a, a, c))` when `c` is a finite
/// constant: because `a * a >= 0.0`, `fma(a, a, c) >= c`, so
/// `floor(fma(a, a, c)) >= c.floor()` (fixing the bug where negative `c` was
/// wrongly clamped to `0.0`).
#[inline]
pub fn fma_square_floor_lower_bound(c: f32) -> Option<f32> {
    c.is_finite().then(|| c.floor())
}

#[cfg(test)]
mod bounded_tests {
    use super::*;
    use crate::ssa::{SsaModule, Terminator};

    #[test]
    fn extended_bounded_covers_zero_identity_phi_sqrt_exp2_and_fma_floor() {
        let mut m = SsaModule::new([64, 1, 1]);
        let b0 = m.new_block();
        let c0 = m.emit(b0, Ty::F32, SsaOp::ConstF32(0.0f32.to_bits()));
        let c2 = m.emit(b0, Ty::F32, SsaOp::ConstF32(2.0f32.to_bits()));
        let u_in = m.emit(b0, Ty::U32, SsaOp::ConstU32(7));
        let f_in = m.emit(b0, Ty::F32, SsaOp::CvtF32U32(u_in));

        // Zero-identity Add/Sub
        let add0 = m.emit(b0, Ty::F32, SsaOp::AddF32(f_in, c0));
        let sub0 = m.emit(b0, Ty::F32, SsaOp::SubF32(add0, c0));
        // Sqrt & Exp2 via exact_nonneg
        let sq = m.emit(b0, Ty::F32, SsaOp::SqrtF32(sub0));
        let ex = m.emit(b0, Ty::F32, SsaOp::Exp2F32(sq));
        // Div by finite non-zero constant via rcp
        let rcp2 = m.emit(b0, Ty::F32, SsaOp::RcpF32(c2));
        let div2 = m.emit(b0, Ty::F32, SsaOp::MulF32(ex, rcp2));
        // Acyclic Phi
        let phi = m.emit(
            b0,
            Ty::F32,
            SsaOp::Phi {
                incoming: vec![(0, div2), (0, c2)],
            },
        );
        // fma(a, a, c) + floor
        let neg_c = m.emit(b0, Ty::F32, SsaOp::ConstF32((-1.5f32).to_bits()));
        let fma_sq = m.emit(b0, Ty::F32, SsaOp::FmaF32(phi, phi, neg_c));
        let fl = m.emit(b0, Ty::F32, SsaOp::FloorF32(fma_sq));
        m.blocks[b0].term = Terminator::Return;

        assert!(is_value_bounded(&m, add0));
        assert!(is_value_bounded(&m, sub0));
        assert!(is_value_bounded(&m, sq));
        assert!(is_value_bounded(&m, ex));
        assert!(is_value_bounded(&m, div2));
        assert!(is_value_bounded(&m, phi));
        assert!(is_value_bounded(&m, fl));

        // fma(a, a, -1.5) floor lower bound is -2.0 (not 0.0)
        assert_eq!(fma_square_floor_lower_bound(-1.5), Some(-2.0));
        assert_eq!(fma_square_floor_lower_bound(f32::NAN), None);
    }

    #[test]
    fn global_wave_uniformity_guards_select_div_and_lane_ops() {
        let mut m = SsaModule::new([64, 1, 1]);
        let b0 = m.new_block();
        let c1 = m.emit(b0, Ty::U32, SsaOp::ConstU32(1));
        let c2 = m.emit(b0, Ty::U32, SsaOp::ConstU32(2));
        let pc = m.emit(b0, Ty::U32, SsaOp::PushConstSgpr(0));
        let cond = m.emit(b0, Ty::Bool, SsaOp::ConstBool(true));
        let uniform_sel = m.emit(b0, Ty::U32, SsaOp::SelectU32 { cond, t: c1, f: c2 });
        let lane = m.emit(
            b0,
            Ty::U32,
            SsaOp::Alu {
                op: crate::alu::AluOp::SubgroupLane,
                args: vec![],
            },
        );
        let div_sel = m.emit(
            b0,
            Ty::U32,
            SsaOp::SelectU32 {
                cond,
                t: lane,
                f: c2,
            },
        );
        let fdiv = m.emit(
            b0,
            Ty::F32,
            SsaOp::Alu {
                op: crate::alu::AluOp::FDiv,
                args: vec![pc, c2],
            },
        );
        m.blocks[b0].term = Terminator::Return;

        assert!(is_globally_wave_uniform(&m, c1));
        assert!(is_globally_wave_uniform(&m, pc));
        assert!(can_hoist_descriptor_handle(&m, uniform_sel));
        assert!(!is_globally_wave_uniform(&m, lane));
        assert!(!can_hoist_descriptor_handle(&m, div_sel));
        assert!(!can_hoist_descriptor_handle(&m, fdiv));
    }
}

/// Returns `true` when `val` is provably wave-uniform across all control paths
/// and safe to hoist out of loops or divergent branches.
///
/// Division/remainder (`SDiv`/`UDiv`/`URem`/`FDiv`) and lane/quad/memory ops
/// are conservatively treated as non-uniform; `Select` requires its condition
/// and both arms to be uniform.
pub fn is_globally_wave_uniform(module: &SsaModule, val: ValueId) -> bool {
    let mut defs: HashMap<ValueId, &SsaOp> = HashMap::default();
    for block in &module.blocks {
        for inst in &block.insts {
            if !inst.dead {
                defs.insert(inst.id, &inst.op);
            }
        }
    }
    let mut visited = HashSet::default();
    is_uniform_rec(&defs, val, &mut visited)
}

/// Returns `true` when a descriptor/heap handle index is globally wave-uniform
/// and therefore safe to hoist out of loops or divergent branches.
pub fn can_hoist_descriptor_handle(module: &SsaModule, val: ValueId) -> bool {
    is_globally_wave_uniform(module, val)
}

fn is_uniform_rec(
    defs: &HashMap<ValueId, &SsaOp>,
    val: ValueId,
    visited: &mut HashSet<ValueId>,
) -> bool {
    if !visited.insert(val) {
        return false;
    }
    let Some(&op) = defs.get(&val) else {
        return false;
    };
    let ok = match op {
        SsaOp::ConstU32(_)
        | SsaOp::ConstF32(_)
        | SsaOp::ConstBool(_)
        | SsaOp::PushConstSgpr(_)
        | SsaOp::DynTableWord(_) => true,
        SsaOp::SelectU32 { cond, t, f } => {
            is_uniform_rec(defs, *cond, visited)
                && is_uniform_rec(defs, *t, visited)
                && is_uniform_rec(defs, *f, visited)
        }
        SsaOp::Phi { incoming } => {
            !incoming.is_empty()
                && incoming
                    .iter()
                    .all(|&(_, v)| is_uniform_rec(defs, v, visited))
        }
        SsaOp::AddU32(a, b)
        | SsaOp::SubU32(a, b)
        | SsaOp::MulU32(a, b)
        | SsaOp::AndU32(a, b)
        | SsaOp::OrU32(a, b)
        | SsaOp::XorU32(a, b)
        | SsaOp::ShlU32(a, b) => {
            is_uniform_rec(defs, *a, visited) && is_uniform_rec(defs, *b, visited)
        }
        SsaOp::BitcastF32ToU32(a)
        | SsaOp::BitcastU32ToF32(a)
        | SsaOp::CvtF32I32(a)
        | SsaOp::CvtF32U32(a)
        | SsaOp::CvtU32F32(a)
        | SsaOp::CvtI32F32(a) => is_uniform_rec(defs, *a, visited),
        SsaOp::Alu { op, args } => {
            use crate::alu::AluOp;
            let blocked = matches!(
                op,
                AluOp::FDiv | AluOp::SubgroupLane | AluOp::LaneId64 | AluOp::Rmw { .. }
            );
            !blocked && op.is_pure() && args.iter().all(|&a| is_uniform_rec(defs, a, visited))
        }
        _ => false,
    };
    visited.remove(&val);
    ok
}

/// Write-hazard tier of a decoded RDNA2 shader (single-pass classification).
///
/// Ordered from lowest to highest hazard so callers can take `.max(...)`:
/// - `None`: read-only shader (no UAV/buffer/raw-VA writes).
/// - `Texture`: writes/atomics to images (`MIMG`) only.
/// - `Buffer`: writes/atomics to structured/raw buffers (`MUBUF`/`MTBUF`).
/// - `RawAddress`: writes/atomics to raw 64-bit global/flat addresses (`FLAT`/`GLOBAL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ShaderWrites {
    #[default]
    None,
    Texture,
    Buffer,
    RawAddress,
}

/// Classifies the highest write-hazard tier of a decoded RDNA2 instruction stream
/// in a single linear pass.
pub fn classify_shader_writes(insts: &[crate::rdna2::DecodedInst]) -> ShaderWrites {
    use crate::rdna2::Inst;
    let mut tier = ShaderWrites::None;
    for di in insts {
        let inst_tier = match &di.inst {
            Inst::GlobalStore { .. } | Inst::GlobalStoreSub { .. } | Inst::GlobalAtomic { .. } => {
                ShaderWrites::RawAddress
            }
            Inst::BufferStore { .. } | Inst::BufferAtomic { .. } => ShaderWrites::Buffer,
            Inst::ImageStore { .. } | Inst::ImageAtomic { .. } => ShaderWrites::Texture,
            Inst::Ext(x) => match x.memory() {
                Some((crate::ext::Mem::Buffer { .. }, true)) => ShaderWrites::Buffer,
                Some((crate::ext::Mem::Global { .. }, true)) => ShaderWrites::RawAddress,
                _ => ShaderWrites::None,
            },
            _ => ShaderWrites::None,
        };
        if inst_tier > tier {
            tier = inst_tier;
            if tier == ShaderWrites::RawAddress {
                break;
            }
        }
    }
    tier
}

#[cfg(test)]
mod sibling_opt_tests {
    use super::*;
    use crate::rdna2::{AtomicOp, CmpOp, CmpType, DecodedInst, Inst, Operand};

    #[test]
    fn vcmpx_flushes_readfirstlane_uniformity() {
        let insts = vec![
            DecodedInst {
                pc: 0,
                len_dw: 1,
                inst: Inst::VReadFirstLaneB32 { dst: 4, src: 0 },
            },
            DecodedInst {
                pc: 4,
                len_dw: 1,
                inst: Inst::VCmpx {
                    op: CmpOp::Lt,
                    ty: CmpType::F32,
                    src0: Operand::Vgpr(1),
                    src1: Operand::InlineInt(0),
                },
            },
            DecodedInst {
                pc: 8,
                len_dw: 2,
                inst: Inst::SLoadDword {
                    dst: 8,
                    sbase: 4,
                    offset: 0,
                    count: 1,
                    soffset: None,
                },
            },
        ];
        let analysis = analyze_wave_uniform_smem(&insts);
        assert!(
            analysis.nonuniform_smem_pcs.contains(&8),
            "VCmpx EXEC mutation must flush readfirstlane uniformity"
        );
    }

    #[test]
    fn classify_shader_writes_orders_all_four_tiers() {
        let read_only = vec![DecodedInst {
            pc: 0,
            len_dw: 1,
            inst: Inst::VMovB32 {
                dst: 0,
                src0: Operand::InlineInt(1),
            },
        }];
        assert_eq!(classify_shader_writes(&read_only), ShaderWrites::None);

        let tex = vec![DecodedInst {
            pc: 0,
            len_dw: 2,
            inst: Inst::ImageStore {
                vdata: 0,
                addr_vgpr: 4,
                rsrc_sgpr: 8,
                dmask: 0xf,
                dim: 1,
                mip: false,
                a16: false,
                d16: false,
            },
        }];
        assert_eq!(classify_shader_writes(&tex), ShaderWrites::Texture);

        let buf = vec![DecodedInst {
            pc: 0,
            len_dw: 2,
            inst: Inst::BufferAtomic {
                op: AtomicOp::Add,
                vdata: 0,
                vaddr: 1,
                srsrc: 4,
                soffset: Operand::InlineInt(0),
                offset: 0,
                idxen: false,
                offen: false,
                dst: None,
            },
        }];
        assert_eq!(classify_shader_writes(&buf), ShaderWrites::Buffer);

        let raw = vec![DecodedInst {
            pc: 0,
            len_dw: 2,
            inst: Inst::GlobalStore {
                vaddr: 0,
                vdata: 2,
                saddr: None,
                offset: 0,
                count: 1,
            },
        }];
        assert_eq!(classify_shader_writes(&raw), ShaderWrites::RawAddress);
    }

    #[test]
    fn algebraic_identities_bda_load_cse_and_dse_respect_aliasing_and_barriers() {
        let mut m = SsaModule::new([64, 1, 1]);
        let s0 = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
        let zero = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let one = m.emit(0, Ty::U32, SsaOp::ConstU32(1));
        let add0 = m.emit(0, Ty::U32, SsaOp::AddU32(s0, zero));
        let mul1 = m.emit(0, Ty::U32, SsaOp::MulU32(add0, one));
        let xor_self = m.emit(0, Ty::U32, SsaOp::XorU32(mul1, mul1));
        let addr = m.emit(0, Ty::U64, SsaOp::PackU64 { lo: s0, hi: zero });
        // Two identical BdaLoads -> second reused via CSE.
        let l1 = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 0,
                count: 1,
            },
        );
        let l2 = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 0,
                count: 1,
            },
        );
        // Store #1 overwritten by Store #2 with no read/barrier -> Store #1 dead.
        let st1 = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset: 4,
                values: vec![l1],
            },
        );
        let st2 = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset: 4,
                values: vec![l2],
            },
        );
        // Barrier prevents eliminating Store #2 when Store #3 writes same address.
        m.emit(0, Ty::U32, SsaOp::WorkgroupBarrier);
        let st3 = m.emit(
            0,
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset: 4,
                values: vec![xor_self],
            },
        );
        let _stats = optimize(&mut m);
        let live: HashSet<ValueId> = m.blocks[0]
            .insts
            .iter()
            .filter(|i| !i.dead)
            .map(|i| i.id)
            .collect();
        assert!(!live.contains(&add0), "Add x+0 should fold");
        assert!(!live.contains(&mul1), "Mul x*1 should fold");
        assert!(!live.contains(&l2), "duplicate BdaLoad should CSE");
        assert!(
            !live.contains(&st1),
            "overwritten BdaStore before barrier should DSE"
        );
        assert!(live.contains(&st2), "BdaStore before barrier must survive");
        assert!(live.contains(&st3), "BdaStore after barrier must survive");
    }
}
