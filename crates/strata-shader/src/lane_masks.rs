//! Register merges no lane reads.
//!
//! A vector instruction writes its register only in the lanes EXEC has on, so lowering makes each
//! write `exec ? new : old`. Written again under the same mask, or read only by work under it, the
//! `old` side is never looked at: in a large program a third of all selects are such, each with the
//! values it keeps alive. A select over a select of the same mask is dropped, made general: for
//! each value, what holds in every lane that reads it.
//!
//! Walking users before what they use, a value is read where its users are:
//! in the taken arm of a select its condition holds, in a block entered by
//! one edge of a branch that edge's condition. Where a select's condition is
//! known in the lanes of one use, that use takes the arm. A lane that
//! reads a value gets the same bits as before; only lanes that do not read it
//! can see others. Memory, votes and shuffles between lanes read their
//! operands in every lane that reaches them.

use crate::fast_hash::HashMap;

use crate::opt::{for_each_operand, immediate_dominators, is_pure, rewrite_operands};
use crate::simplify::reverse_post_order;
use crate::ssa::{SsaModule, SsaOp, Terminator, ValueId};

/// Conditions and what each is, sorted by value.
type Facts = Vec<(ValueId, bool)>;

/// Facts kept for one value. Dropping one only loses a simplification.
const MAX_FACTS: usize = 24;
/// How deep a condition is taken apart.
const MAX_DEPTH: u32 = 6;

/// The masks and selects of a program, by value.
struct Conditions(Vec<Option<SsaOp>>);

impl Conditions {
    fn op(&self, v: ValueId) -> Option<&SsaOp> {
        self.0.get(v.0 as usize)?.as_ref()
    }
}

impl Conditions {
    /// Adds that `v` is `holds`, with what follows for the masks it is made of.
    fn add(&self, facts: &mut Facts, v: ValueId, holds: bool, depth: u32) {
        let Err(at) = facts.binary_search_by_key(&v, |f| f.0) else {
            return;
        };
        if facts.len() >= MAX_FACTS {
            return;
        }
        facts.insert(at, (v, holds));
        if depth == 0 {
            return;
        }
        match self.op(v) {
            Some(&SsaOp::LogicalAnd(a, b)) if holds => {
                self.add(facts, a, true, depth - 1);
                self.add(facts, b, true, depth - 1);
            }
            Some(&SsaOp::LogicalOr(a, b)) if !holds => {
                self.add(facts, a, false, depth - 1);
                self.add(facts, b, false, depth - 1);
            }
            Some(&SsaOp::LogicalNot(a)) => self.add(facts, a, !holds, depth - 1),
            _ => {}
        }
    }

    /// What `v` is where `facts` hold, if that is known.
    fn known(&self, facts: &Facts, v: ValueId, depth: u32) -> Option<bool> {
        if let Ok(at) = facts.binary_search_by_key(&v, |f| f.0) {
            return Some(facts[at].1);
        }
        let depth = depth.checked_sub(1)?;
        let of = |x| self.known(facts, x, depth);
        match self.op(v)? {
            SsaOp::ConstBool(k) => Some(*k),
            &SsaOp::LogicalNot(a) => of(a).map(|k| !k),
            &SsaOp::LogicalAnd(a, b) => match (of(a), of(b)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            &SsaOp::LogicalOr(a, b) => match (of(a), of(b)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    /// What holds in every lane that reaches each block.
    fn on_entry(&self, module: &SsaModule, order: &[usize]) -> Vec<Facts> {
        let n = module.blocks.len();
        let mut edges = vec![0usize; n];
        let mut edge = vec![None; n];
        for block in &module.blocks {
            for s in block.term.successors() {
                edges[s] += 1;
            }
            match block.term {
                Terminator::BranchCond {
                    cond,
                    true_block,
                    false_block,
                    ..
                } => {
                    edge[true_block] = Some((cond, true));
                    edge[false_block] = Some((cond, false));
                }
                Terminator::Loop {
                    cond: Some(cond),
                    body,
                    ..
                } => edge[body] = Some((cond, true)),
                _ => {}
            }
        }
        let idom = immediate_dominators(module);
        let mut facts = vec![Facts::new(); n];
        for &b in order {
            let mut f = idom[b].map_or_else(Facts::new, |d| facts[d].clone());
            if let (1, Some((cond, holds))) = (edges[b], edge[b]) {
                self.add(&mut f, cond, holds, MAX_DEPTH);
            }
            facts[b] = f;
        }
        facts
    }
}

/// Whether `op` takes values from the lanes beside it, live or not.
fn reads_the_quad(op: &SsaOp) -> bool {
    matches!(
        op,
        SsaOp::QuadSwap { .. }
            | SsaOp::QuadBroadcast { .. }
            | SsaOp::WavePermute { .. }
            | SsaOp::WaveShuffle { .. }
            | SsaOp::ImageQueryLod { .. }
            | SsaOp::ImageSample { implicit: true, .. }
            | SsaOp::ImageSampleDref { implicit: true, .. }
    )
}

/// Reads of each value: `None` until one is seen, then what holds in all.
struct Reads(Vec<Option<Facts>>);

impl Reads {
    fn add(&mut self, v: ValueId, facts: &Facts) {
        match &mut self.0[v.0 as usize] {
            Some(have) => have.retain(|f| facts.binary_search(f).is_ok()),
            unseen => *unseen = Some(facts.clone()),
        }
    }
}

impl Conditions {
    /// What a reader in lanes where `facts` hold gets for `v`: the arm a
    /// select takes there, the side of a mask test the other leaves open.
    fn seen(&self, facts: &Facts, mut v: ValueId) -> ValueId {
        let known = |x| self.known(facts, x, MAX_DEPTH);
        loop {
            v = match self.op(v) {
                Some(&SsaOp::SelectU32 { cond, t, f }) => match known(cond) {
                    Some(true) => t,
                    Some(false) => f,
                    None => return v,
                },
                Some(op @ (&SsaOp::LogicalAnd(a, b) | &SsaOp::LogicalOr(a, b))) => {
                    let idle = Some(matches!(op, SsaOp::LogicalAnd(..)));
                    if known(a) == idle {
                        b
                    } else if known(b) == idle {
                        a
                    } else {
                        return v;
                    }
                }
                _ => return v,
            };
        }
    }
}

/// Has each use of a select or mask test whose outcome is known in the lanes
/// that make the use read that outcome instead; returns how many changed.
/// What nothing reads any more goes with the dead code.
pub fn drop_unread_merges(module: &mut SsaModule) -> usize {
    if module.blocks.is_empty() {
        return 0;
    }
    let values = module.next_id as usize;
    let mut conditions = Conditions(vec![None; values]);
    for i in module.blocks.iter().flat_map(|b| &b.insts) {
        if !i.dead
            && matches!(
                i.op,
                SsaOp::ConstBool(_)
                    | SsaOp::LogicalAnd(..)
                    | SsaOp::LogicalOr(..)
                    | SsaOp::LogicalNot(_)
                    | SsaOp::SelectU32 { .. }
            )
        {
            conditions.0[i.id.0 as usize] = Some(i.op.clone());
        }
    }
    let order = reverse_post_order(module);
    let on_entry = conditions.on_entry(module, &order);
    let mut reads = Reads(vec![None; values]);
    let mut changed = 0;
    let marked = &mut module.non_uniform_values;
    let mut read = |reads: &mut Reads, v: &mut ValueId, facts: &Facts| {
        let to = conditions.seen(facts, *v);
        if to != *v {
            if marked.contains(v) {
                marked.insert(to);
            }
            *v = to;
            changed += 1;
        }
        reads.add(to, facts);
    };
    // Phis read at the end of the blocks they come from.
    for block in &mut module.blocks {
        for inst in block.insts.iter_mut().filter(|i| !i.dead) {
            if let SsaOp::Phi { incoming } = &mut inst.op {
                for (from, v) in incoming {
                    read(&mut reads, v, &on_entry[*from]);
                }
            }
        }
    }
    if let Some((_, v)) = &mut module.state_machine_back_edge {
        read(&mut reads, v, &Facts::new());
    }
    // Every user but a phi comes after what it uses.
    for &b in order.iter().rev() {
        let here = &on_entry[b];
        let block = &mut module.blocks[b];
        if let Some(cond) = block.term.cond_mut() {
            read(&mut reads, cond, here);
        }
        for inst in block.insts.iter_mut().rev().filter(|i| !i.dead) {
            let mut facts = if matches!(inst.op, SsaOp::Phi { .. }) {
                continue;
            } else if reads_the_quad(&inst.op) {
                Facts::new()
            } else if !is_pure(&inst.op) {
                here.clone()
            } else if let Some(facts) = reads.0[inst.id.0 as usize].take() {
                facts
            } else {
                // Read by nothing.
                continue;
            };
            if is_pure(&inst.op) {
                for &(v, holds) in here {
                    conditions.add(&mut facts, v, holds, 0);
                }
            }
            if let SsaOp::SelectU32 { cond, t, f } = &mut inst.op {
                let mask = *cond;
                read(&mut reads, cond, &facts);
                for (arm, holds) in [(t, true), (f, false)] {
                    let mut in_arm = facts.clone();
                    conditions.add(&mut in_arm, mask, holds, MAX_DEPTH);
                    read(&mut reads, arm, &in_arm);
                }
                continue;
            }
            let mut to = HashMap::default();
            for_each_operand(&inst.op, |v| {
                let mut new = v;
                read(&mut reads, &mut new, &facts);
                if new != v {
                    to.insert(v, new);
                }
            });
            if !to.is_empty() {
                rewrite_operands(&mut inst.op, &to);
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::{CpuShaderOracle, OracleConfig};
    use crate::rdna2::{CmpOp, CmpType};
    use crate::ssa::Ty;

    fn select(m: &mut SsaModule, b: usize, cond: ValueId, t: ValueId, f: ValueId) -> ValueId {
        m.emit(b, Ty::U32, SsaOp::SelectU32 { cond, t, f })
    }

    fn below(m: &mut SsaModule, b: usize, x: ValueId, y: ValueId) -> ValueId {
        let (op, ty) = (CmpOp::Lt, CmpType::U32);
        m.emit(b, Ty::Bool, SsaOp::Cmp { op, ty, a: x, b: y })
    }

    fn live_selects(m: &SsaModule) -> usize {
        let live = |i: &&crate::ssa::SsaInst| !i.dead && matches!(i.op, SsaOp::SelectU32 { .. });
        m.blocks.iter().flat_map(|b| &b.insts).filter(live).count()
    }

    #[test]
    fn a_register_written_again_under_the_same_mask_is_merged_once() {
        let mut m = SsaModule::new([8, 1, 1]);
        let tid = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
        let four = m.emit(0, Ty::U32, SsaOp::ConstU32(4));
        let exec = below(&mut m, 0, tid, four);
        let old = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
        let mut reg = old;
        for _ in 0..5 {
            let sum = m.emit(0, Ty::U32, SsaOp::MulU32(reg, tid));
            reg = select(&mut m, 0, exec, sum, reg);
        }
        let byte_addr = m.emit(0, Ty::U32, SsaOp::MulU32(tid, four));
        let store = |val| SsaOp::LdsStoreU32 { byte_addr, val };
        m.emit(0, Ty::U32, store(reg));
        crate::opt::optimize(&mut m);
        assert_eq!(live_selects(&m), 1);
        // The last keeps what the lanes outside the mask had at first.
        let last = m.blocks[0].insts.iter().find(|i| i.id == reg);
        assert!(matches!(last.map(|i| &i.op), Some(&SsaOp::SelectU32 { f, .. }) if f == old));
    }

    #[test]
    fn a_value_lanes_exchange_keeps_its_merge() {
        let mut m = SsaModule::new([8, 1, 1]);
        let tid = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
        let four = m.emit(0, Ty::U32, SsaOp::ConstU32(4));
        let exec = below(&mut m, 0, tid, four);
        let reg = select(&mut m, 0, exec, tid, four);
        let direction = 0;
        let near = m.emit(
            0,
            Ty::U32,
            SsaOp::QuadSwap {
                val: reg,
                direction,
            },
        );
        let out = select(&mut m, 0, exec, near, tid);
        let byte_addr = tid;
        m.emit(
            0,
            Ty::U32,
            SsaOp::LdsStoreU32 {
                byte_addr,
                val: out,
            },
        );
        assert_eq!(drop_unread_merges(&mut m), 0);
    }

    /// Programs of masked writes, ifs and loops, before and after.
    #[test]
    fn random_masked_programs_store_the_same_values() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut roll = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize % n
        };
        let (mut before, mut after) = (0, 0);
        for round in 0..400 {
            let mut m = SsaModule::new([16, 1, 1]);
            let tid = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
            let ks: Vec<_> = [0, 1, 4, 7, 11, 16]
                .map(|k| m.emit(0, Ty::U32, SsaOp::ConstU32(k)))
                .to_vec();
            let all = m.emit(0, Ty::Bool, SsaOp::ConstBool(true));
            let mut regs = vec![tid, ks[1], ks[2], ks[3], ks[4]];
            let mut masks = vec![all, below(&mut m, 0, tid, ks[3])];
            let mut b = 0;
            let mut stores = 0u32;
            let mut steps = |m: &mut SsaModule,
                             b: usize,
                             regs: &mut Vec<ValueId>,
                             masks: &mut Vec<ValueId>,
                             roll: &mut dyn FnMut(usize) -> usize| {
                for _ in 0..4 + roll(14) {
                    let (x, y) = (regs[roll(5)], regs[roll(5)]);
                    match roll(12) {
                        0 => {
                            let c = below(m, b, x, y);
                            let e = masks[masks.len() - 1];
                            masks.push(m.emit(b, Ty::Bool, SsaOp::LogicalAnd(c, e)));
                        }
                        1 if masks.len() > 2 => drop(masks.pop()),
                        2 => {
                            let (e, a) = (masks[masks.len() - 1], masks[roll(masks.len())]);
                            let n = m.emit(b, Ty::Bool, SsaOp::LogicalNot(e));
                            let op = match roll(2) {
                                0 => SsaOp::LogicalAnd(a, n),
                                _ => SsaOp::LogicalOr(e, n),
                            };
                            masks.push(m.emit(b, Ty::Bool, op));
                        }
                        3 => {
                            let at = m.emit(b, Ty::U32, SsaOp::MulU32(tid, ks[5]));
                            let k = m.emit(b, Ty::U32, SsaOp::ConstU32(4096 * stores));
                            stores += 1;
                            let byte_addr = m.emit(b, Ty::U32, SsaOp::AddU32(at, k));
                            m.emit(b, Ty::U32, SsaOp::LdsStoreU32 { byte_addr, val: x });
                        }
                        n => {
                            let op = match n % 4 {
                                0 => SsaOp::AddU32(x, y),
                                1 => SsaOp::XorU32(x, y),
                                2 => SsaOp::MulU32(x, y),
                                _ => SsaOp::SubU32(x, y),
                            };
                            let v = m.emit(b, Ty::U32, op);
                            let r = roll(5);
                            regs[r] = select(m, b, masks[masks.len() - 1], v, regs[r]);
                        }
                    }
                }
            };
            for _ in 0..3 {
                steps(&mut m, b, &mut regs, &mut masks, &mut roll);
                let cond = masks[masks.len() - 1];
                if roll(2) == 0 {
                    let (yes, merge) = (m.new_block(), m.new_block());
                    m.blocks[b].term = Terminator::BranchCond {
                        cond,
                        true_block: yes,
                        false_block: merge,
                        merge_block: merge,
                    };
                    let (mut inner, mut inner_masks) = (regs.clone(), masks.clone());
                    steps(&mut m, yes, &mut inner, &mut inner_masks, &mut roll);
                    m.blocks[yes].term = Terminator::Branch(merge);
                    for (r, v) in regs.iter_mut().zip(inner) {
                        let incoming = vec![(b, *r), (yes, v)];
                        *r = m.emit(merge, Ty::U32, SsaOp::Phi { incoming });
                    }
                    b = merge;
                } else {
                    // Three rounds, the registers carried by phis.
                    let (header, body) = (m.new_block(), m.new_block());
                    let (back, exit) = (m.new_block(), m.new_block());
                    m.blocks[b].term = Terminator::Branch(header);
                    let mut carried = regs.clone();
                    carried.push(ks[0]);
                    let phis: Vec<_> = carried
                        .iter()
                        .map(|&v| {
                            let incoming = vec![(b, v)];
                            m.emit(header, Ty::U32, SsaOp::Phi { incoming })
                        })
                        .collect();
                    let count = phis[5];
                    let more = below(&mut m, header, count, ks[2]);
                    m.blocks[header].term = Terminator::Loop {
                        cond: Some(more),
                        body,
                        merge: exit,
                        continue_block: back,
                    };
                    let mut inner = phis[..5].to_vec();
                    let mut inner_masks = masks.clone();
                    steps(&mut m, body, &mut inner, &mut inner_masks, &mut roll);
                    inner.push(m.emit(body, Ty::U32, SsaOp::AddU32(count, ks[1])));
                    m.blocks[body].term = Terminator::Branch(back);
                    m.blocks[back].term = Terminator::BackEdge {
                        cond: None,
                        header,
                        exit,
                    };
                    for i in &mut m.blocks[header].insts {
                        if let (SsaOp::Phi { incoming }, Some(at)) =
                            (&mut i.op, phis.iter().position(|&p| p == i.id))
                        {
                            incoming.push((back, inner[at]));
                        }
                    }
                    regs = phis[..5].to_vec();
                    b = exit;
                }
            }
            for (k, &val) in regs.iter().enumerate() {
                let k = m.emit(b, Ty::U32, SsaOp::ConstU32(0x10_0000 + 4096 * k as u32));
                let at = m.emit(b, Ty::U32, SsaOp::MulU32(tid, ks[5]));
                let byte_addr = m.emit(b, Ty::U32, SsaOp::AddU32(at, k));
                m.emit(b, Ty::U32, SsaOp::LdsStoreU32 { byte_addr, val });
            }
            let run = |m: &SsaModule| {
                let mut oracle = CpuShaderOracle::new();
                let lanes = 16;
                let cfg = OracleConfig {
                    lanes,
                    ..Default::default()
                };
                oracle.run_cfg(m, &cfg, 4096);
                assert!(!oracle.step_limit_hit && oracle.unsupported_ops == 0);
                oracle.lds
            };
            let want = run(&m);
            before += live_selects(&m);
            crate::opt::optimize(&mut m);
            after += live_selects(&m);
            assert_eq!(run(&m), want, "round {round}");
        }
        eprintln!("selects {before} -> {after}");
        assert!(after * 2 < before, "{before} -> {after}");
    }
}
