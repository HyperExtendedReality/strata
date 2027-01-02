//! Structured lowering of reducible control flow.
//!
//! A program with an `if`/`else` (a forward `s_branch`), a `continue` or a loop
//! left from several places keeps its own branches here: arms become nested
//! selections, natural loops become loops, and registers join in small phis where
//! paths meet. DXIL
//! only asks for a reducible graph, SPIR-V for a nested one, so an edge that
//! leaves the nesting (to a join further on, out of a loop, back to its header)
//! is carried as the *pending* block: the blocks in between are skipped by
//! testing it.
//!
//! The alternative, one loop over a switch of all blocks
//! ([`super::build_ssa_state_machine`]), keeps every register alive through
//! every block; drivers take minutes and gigabytes to allocate registers for
//! it. It stays for the few graphs refused here.
//!
//! Branches are taken as the console takes them, by the whole wave
//! (`WaveAny` of EXEC), so barriers and cross-lane reads stay in uniform
//! control flow.

use crate::fast_hash::HashMap;
use std::collections::BTreeSet;

use super::{
    BuildOptions, Builder, LoopReg, LowerError, ProgramPlans, SsaModule, SsaOp, Terminator, Ty,
    ValueId, is_branch,
};
use crate::rdna2::{CmpOp, CmpType, DecodedInst, Inst};
use crate::ssa::Stage;
use crate::wave::WaveAnalysis;

/// Rounds of finding the registers each loop carries before giving up.
const MAX_ROUNDS: usize = 16;
/// Selections nested deeper than this go to the state machine.
const MAX_DEPTH: usize = 200;

/// How a basic block ends; targets are block indices, `n` is the end.
#[derive(Clone, Copy, PartialEq)]
enum Succ {
    One(usize),
    Two { taken: usize, fall: usize },
}

impl Succ {
    fn targets(self) -> impl Iterator<Item = usize> {
        let (a, b) = match self {
            Succ::One(t) => (t, None),
            Succ::Two { taken, fall } => (taken, (fall != taken).then_some(fall)),
        };
        std::iter::once(a).chain(b)
    }
}

/// The program's reachable basic blocks in reverse post-order, which orders
/// every forward edge; an edge to the same or an earlier block is a back
/// edge. (Address order would not do: compilers put a loop's body, or a cold
/// arm, after the code it returns to.)
///
/// A cycle entered at several blocks has no header of its own. It gets one:
/// a *door*, an empty block every edge to those entries goes through, which
/// the pending block then leaves for the entry it names.
struct Graph<'a> {
    insts: Vec<Vec<&'a DecodedInst>>,
    /// Where each block branches to; a door has none of its own.
    succ: Vec<Option<Succ>>,
    /// The pending blocks that lead to each block: itself, or the entries
    /// behind a door.
    routes: Vec<BTreeSet<usize>>,
    /// Predecessors by forward edges.
    fwd_preds: Vec<Vec<usize>>,
    /// Dominator-tree interval of each block.
    enter: Vec<usize>,
    leave: Vec<usize>,
    /// The blocks of the natural loop each header opens, in order.
    loops: HashMap<usize, Vec<usize>>,
    /// The program's first block.
    start: usize,
}

/// Doors a graph may need before it goes to the state machine.
const MAX_DOORS: usize = 64;

/// The block an edge from `from` to `to` enters: the outermost door of `to`
/// that `from` is not itself.
fn through(doors: &[Option<usize>], from: usize, to: usize) -> usize {
    let mut at = to;
    while let Some(&Some(door)) = doors.get(at) {
        if door == from {
            break;
        }
        at = door;
    }
    at
}

/// The strongly connected components of the blocks in `within`, by the edges
/// that do not enter `without` (Tarjan).
fn components(
    flow: &[Vec<usize>],
    within: &BTreeSet<usize>,
    without: Option<usize>,
) -> Vec<BTreeSet<usize>> {
    let n = flow.len();
    let (mut index, mut low) = (vec![0usize; n], vec![0usize; n]);
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut clock = 0;
    let mut out = Vec::new();
    for &root in within {
        if index[root] != 0 {
            continue;
        }
        let mut work = vec![(root, 0usize)];
        while let Some((b, i)) = work.pop() {
            if i == 0 {
                clock += 1;
                (index[b], low[b]) = (clock, clock);
                stack.push(b);
                on_stack[b] = true;
            }
            if let Some(&t) = flow[b].get(i) {
                work.push((b, i + 1));
                if !within.contains(&t) || Some(t) == without {
                    continue;
                }
                if index[t] == 0 {
                    work.push((t, 0));
                } else if on_stack[t] {
                    low[b] = low[b].min(index[t]);
                }
                continue;
            }
            if let Some(&(parent, _)) = work.last() {
                low[parent] = low[parent].min(low[b]);
            }
            if low[b] == index[b] {
                let mut set = BTreeSet::new();
                while let Some(x) = stack.pop() {
                    on_stack[x] = false;
                    set.insert(x);
                    if x == b {
                        break;
                    }
                }
                if set.len() > 1 {
                    out.push(set);
                }
            }
        }
    }
    out
}

/// The entries of a cycle that has several, if any is left.
fn shared_entries(flow: &[Vec<usize>], root: usize) -> Option<BTreeSet<usize>> {
    let mut preds = vec![Vec::new(); flow.len()];
    for (s, targets) in flow.iter().enumerate() {
        for &t in targets.iter().filter(|&&t| t < flow.len()) {
            preds[t].push(s);
        }
    }
    let mut reach = BTreeSet::new();
    let mut work = vec![root];
    while let Some(b) = work.pop() {
        if b < flow.len() && reach.insert(b) {
            work.extend(&flow[b]);
        }
    }
    let mut cycles = components(flow, &reach, None);
    while let Some(set) = cycles.pop() {
        let entries: BTreeSet<usize> = set
            .iter()
            .copied()
            .filter(|&b| {
                b == root
                    || preds[b]
                        .iter()
                        .any(|p| reach.contains(p) && !set.contains(p))
            })
            .collect();
        if entries.len() > 1 {
            return Some(entries);
        }
        cycles.extend(components(flow, &set, entries.first().copied()));
    }
    None
}

impl<'a> Graph<'a> {
    /// Fails when a loop has no way out, or on more doors than [`MAX_DOORS`].
    fn new(program: &'a [DecodedInst]) -> Result<Self, &'static str> {
        let mut leaders: BTreeSet<usize> =
            BTreeSet::from([program.first().ok_or("empty program")?.pc]);
        for (i, di) in program.iter().enumerate() {
            let target = is_branch(&di.inst);
            leaders.extend(target);
            if (target.is_some() || matches!(di.inst, Inst::SEndpgm))
                && let Some(next) = program.get(i + 1)
            {
                leaders.insert(next.pc);
            }
        }
        // A target that is no instruction's address leaves the program.
        let pcs: BTreeSet<usize> = program.iter().map(|d| d.pc).collect();
        let index: HashMap<usize, usize> = leaders
            .iter()
            .filter(|pc| pcs.contains(pc))
            .enumerate()
            .map(|(i, &pc)| (pc, i))
            .collect();
        let n = index.len();
        let mut insts: Vec<Vec<&DecodedInst>> = vec![Vec::new(); n];
        let mut cur = 0;
        for di in program {
            cur = index.get(&di.pc).copied().unwrap_or(cur);
            insts[cur].push(di);
        }
        let to = |pc: &usize| index.get(pc).copied().unwrap_or(n);
        let succ: Vec<Succ> = insts
            .iter()
            .enumerate()
            .map(|(s, list)| match list.last().map(|d| &d.inst) {
                Some(Inst::SEndpgm) => Succ::One(n),
                Some(Inst::SBranch { target_dw }) => Succ::One(to(target_dw)),
                Some(other) => match is_branch(other) {
                    Some(t) => Succ::Two {
                        taken: to(&t),
                        fall: s + 1,
                    },
                    None => Succ::One(s + 1),
                },
                None => Succ::One(s + 1),
            })
            .collect();

        // Real blocks first, then the doors; the end is `usize::MAX` until
        // the blocks have their places.
        let end = |t: usize| if t < n { t } else { usize::MAX };
        let real: Vec<Succ> = succ
            .into_iter()
            .map(|s| match s {
                Succ::One(t) => Succ::One(end(t)),
                Succ::Two { taken, fall } => Succ::Two {
                    taken: end(taken),
                    fall: end(fall),
                },
            })
            .collect();
        let mut doors: Vec<Option<usize>> = vec![None; n];
        let (flow, root) = loop {
            let mut flow: Vec<Vec<usize>> = real
                .iter()
                .enumerate()
                .map(|(s, succ)| succ.targets().map(|t| through(&doors, s, t)).collect())
                .collect();
            for door in n..doors.len() {
                flow.push(
                    (0..doors.len())
                        .filter(|&e| doors[e] == Some(door))
                        .collect(),
                );
            }
            let root = through(&doors, usize::MAX, 0);
            let Some(entries) = shared_entries(&flow, root) else {
                break (flow, root);
            };
            if doors.len() - n == MAX_DOORS {
                return Err("too many cycles entered at several blocks");
            }
            let door = doors.len();
            doors.push(None);
            for e in entries {
                // A door can itself be an entry of a cycle around its own.
                doors[e] = Some(door);
            }
        };

        let total = doors.len();
        let mut seen = vec![false; total];
        let mut order = Vec::with_capacity(total);
        let mut stack = vec![(root, 0)];
        seen[root] = true;
        while let Some((b, i)) = stack.pop() {
            match flow[b].get(i) {
                Some(&t) => {
                    stack.push((b, i + 1));
                    if t < total && !std::mem::replace(&mut seen[t], true) {
                        stack.push((t, 0));
                    }
                }
                None => order.push(b),
            }
        }
        order.reverse();
        let mut place = vec![order.len(); total];
        for (i, &b) in order.iter().enumerate() {
            place[b] = i;
        }
        let n_real = n;
        let n = order.len();
        let placed = |t: usize| place.get(t).copied().unwrap_or(n);
        let insts: Vec<Vec<&DecodedInst>> = order
            .iter()
            .map(|&b| insts.get_mut(b).map(std::mem::take).unwrap_or_default())
            .collect();
        let succ: Vec<Option<Succ>> = order
            .iter()
            .map(|&b| {
                Some(match *real.get(b)? {
                    Succ::One(t) => Succ::One(placed(t)),
                    Succ::Two { taken, fall } => Succ::Two {
                        taken: placed(taken),
                        fall: placed(fall),
                    },
                })
            })
            .collect();
        let flow: Vec<Vec<usize>> = order
            .iter()
            .map(|&b| flow[b].iter().map(|&t| placed(t)).collect())
            .collect();
        let mut routes: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        for e in (0..n_real).filter(|&e| seen[e]) {
            let mut at = Some(e);
            while let Some(b) = at {
                routes[place[b]].insert(place[e]);
                at = doors[b];
            }
        }

        // Immediate dominators: in a reducible graph back edges change none,
        // so one pass over the forward edges is enough.
        let mut fwd_preds = vec![Vec::new(); n];
        let mut back = Vec::new();
        for (s, targets) in flow.iter().enumerate() {
            for &t in targets.iter().filter(|&&t| t < n) {
                if t > s {
                    fwd_preds[t].push(s);
                } else {
                    back.push((s, t));
                }
            }
        }
        let mut idom = vec![0; n];
        for b in 1..n {
            let mut preds = fwd_preds[b].iter().copied();
            let first = preds.next().ok_or("a block nothing leads to")?;
            idom[b] = preds.fold(first, |mut x, mut y| {
                while x != y {
                    if x > y {
                        x = idom[x];
                    } else {
                        y = idom[y];
                    }
                }
                x
            });
        }
        let mut children = vec![Vec::new(); n];
        for b in 1..n {
            children[idom[b]].push(b);
        }
        let (mut enter, mut leave) = (vec![1; n], vec![0; n]);
        let mut clock = 0;
        let mut stack = vec![(0, 0)];
        while let Some((b, i)) = stack.pop() {
            if i == 0 {
                clock += 1;
                enter[b] = clock;
            }
            if let Some(&c) = children[b].get(i) {
                stack.push((b, i + 1));
                stack.push((c, 0));
            } else {
                leave[b] = clock;
            }
        }
        let mut graph = Graph {
            insts,
            succ,
            routes,
            fwd_preds,
            enter,
            leave,
            loops: HashMap::default(),
            start: place[0],
        };

        let mut all_preds = graph.fwd_preds.clone();
        for &(s, t) in &back {
            all_preds[t].push(s);
        }
        let mut members: HashMap<usize, BTreeSet<usize>> = HashMap::default();
        for &(latch, header) in &back {
            if !graph.dominates(header, latch) {
                return Err("irreducible");
            }
            let set = members.entry(header).or_insert_with(|| [header].into());
            let mut work = vec![latch];
            while let Some(b) = work.pop() {
                if set.insert(b) {
                    work.extend(&all_preds[b]);
                }
            }
        }
        for set in members.values() {
            let leaves = |&b: &usize| flow[b].iter().any(|t| !set.contains(t));
            if !set.iter().any(leaves) {
                // The state machine runs the tail when its guard trips.
                return Err("a loop without a way out");
            }
        }
        graph.loops = members
            .into_iter()
            .map(|(h, set)| (h, set.into_iter().collect()))
            .collect();
        Ok(graph)
    }

    /// The first block's index: 0, or behind the door at 0.
    fn start(&self) -> usize {
        self.start
    }

    fn end(&self) -> usize {
        self.insts.len()
    }

    fn dominates(&self, a: usize, b: usize) -> bool {
        self.enter[a] <= self.enter[b] && self.leave[b] <= self.leave[a]
    }

    fn dominated(&self, by: usize, list: &[usize]) -> Vec<usize> {
        list.iter()
            .copied()
            .filter(|&b| self.dominates(by, b))
            .collect()
    }
}

/// The block control goes to next: one of `set`; `val` holds which when
/// there are several.
#[derive(Clone)]
struct Pending {
    set: BTreeSet<usize>,
    val: Option<ValueId>,
}

impl Pending {
    fn known(block: usize) -> Self {
        Self {
            set: [block].into(),
            val: None,
        }
    }

    /// The part of this in `blocks`.
    fn only(&self, blocks: &BTreeSet<usize>) -> Self {
        let set: BTreeSet<usize> = self.set.intersection(blocks).copied().collect();
        let val = self.val.filter(|_| set.len() > 1);
        Self { set, val }
    }

    fn without(mut self, blocks: &BTreeSet<usize>, end: usize) -> Self {
        self.set.retain(|b| !blocks.contains(b));
        match self.set.len() {
            0 => Self::known(end),
            1 => Self { val: None, ..self },
            _ => self,
        }
    }

    fn value(&self, b: &mut Builder, blk: usize) -> ValueId {
        self.val.unwrap_or_else(|| {
            let id = self.set.first().map_or(0, |&s| s as u32);
            b.m.emit(blk, Ty::U32, SsaOp::ConstU32(id))
        })
    }

    /// Whether the pending block is one of `blocks`.
    fn is_in(&self, b: &mut Builder, blk: usize, blocks: &BTreeSet<usize>) -> ValueId {
        let hits: Vec<usize> = self.set.intersection(blocks).copied().collect();
        if hits.is_empty() || hits.len() == self.set.len() {
            return b.m.emit(blk, Ty::Bool, SsaOp::ConstBool(!hits.is_empty()));
        }
        let val = self.value(b, blk);
        let mut any = None;
        for x in hits {
            let id = b.m.emit(blk, Ty::U32, SsaOp::ConstU32(x as u32));
            let op = SsaOp::Cmp {
                op: CmpOp::Eq,
                ty: CmpType::U32,
                a: val,
                b: id,
            };
            let this = b.m.emit(blk, Ty::Bool, op);
            any = Some(match any {
                None => this,
                Some(a) => b.m.emit(blk, Ty::Bool, SsaOp::LogicalOr(a, this)),
            });
        }
        any.expect("a block to test for")
    }
}

/// The register state at a point of the program.
#[derive(Clone)]
struct Env {
    sgpr: HashMap<u8, ValueId>,
    vgpr: HashMap<u8, ValueId>,
    masks: HashMap<u8, ValueId>,
    exec: ValueId,
    exec_all: bool,
    vcc: ValueId,
    vcc_ballot: Option<ValueId>,
    scc: ValueId,
    pc_rel: HashMap<u8, u32>,
    float_mode: u32,
}

impl Env {
    fn of(b: &Builder) -> Self {
        Self {
            sgpr: b.sgpr.clone(),
            vgpr: b.vgpr.clone(),
            masks: b.mask_lanes.clone(),
            exec: b.exec_lane,
            exec_all: b.exec_is_all_true,
            vcc: b.vcc_lane,
            vcc_ballot: b.vcc_ballot64,
            scc: b.scc,
            pc_rel: b.pc_rel.clone(),
            float_mode: b.float_mode,
        }
    }

    fn put(self, b: &mut Builder) {
        b.sgpr = self.sgpr;
        b.vgpr = self.vgpr;
        b.mask_lanes = self.masks;
        b.exec_lane = self.exec;
        b.exec_is_all_true = self.exec_all;
        b.vcc_lane = self.vcc;
        b.vcc_ballot64 = self.vcc_ballot;
        b.scc = self.scc;
        b.pc_rel = self.pc_rel;
        b.float_mode = self.float_mode;
    }

    /// Registers whose values differ between the two states.
    fn changed(&self, other: &Self) -> BTreeSet<LoopReg> {
        fn diff(
            a: &HashMap<u8, ValueId>,
            b: &HashMap<u8, ValueId>,
            reg: fn(u8) -> LoopReg,
            out: &mut BTreeSet<LoopReg>,
        ) {
            out.extend(
                a.iter()
                    .filter(|(k, v)| b.get(k) != Some(v))
                    .map(|(&k, _)| reg(k)),
            );
            out.extend(b.keys().filter(|k| !a.contains_key(k)).map(|&k| reg(k)));
        }
        let mut out = BTreeSet::new();
        diff(&self.sgpr, &other.sgpr, LoopReg::S, &mut out);
        diff(&self.vgpr, &other.vgpr, LoopReg::V, &mut out);
        diff(&self.masks, &other.masks, LoopReg::Mask, &mut out);
        for (r, x, y) in [
            (LoopReg::Exec, self.exec, other.exec),
            (LoopReg::Vcc, self.vcc, other.vcc),
            (LoopReg::Scc, self.scc, other.scc),
        ] {
            if x != y {
                out.insert(r);
            }
        }
        out
    }

    /// The value of `r` here, made in `blk` if it has to be.
    fn value(&self, b: &mut Builder, blk: usize, r: LoopReg) -> ValueId {
        match r {
            LoopReg::S(s) => match self.sgpr.get(&s) {
                Some(&v) => v,
                None => b.initial_reg(r),
            },
            LoopReg::V(v) => match self.vgpr.get(&v) {
                Some(&v) => v,
                None => b.initial_reg(r),
            },
            LoopReg::Mask(s) => match (self.masks.get(&s), self.sgpr.get(&s)) {
                (Some(&v), _) => v,
                // Here the pair holds a scalar: the lane's own bit of it.
                (None, Some(&lo)) => {
                    let hi = self.sgpr.get(&s.wrapping_add(1)).copied();
                    b.own_bit_u64(blk, lo, hi)
                }
                (None, None) => b.initial_reg(r),
            },
            LoopReg::Exec => self.exec,
            LoopReg::Vcc => self.vcc,
            LoopReg::Scc => self.scc,
        }
    }
}

impl Builder {
    /// What `r` reads before anything wrote it, one value for the program,
    /// so that two paths that never wrote it agree.
    pub(super) fn initial_reg(&mut self, r: LoopReg) -> ValueId {
        if let Some(&v) = self.initial_regs.get(&r) {
            return v;
        }
        let v = match r {
            LoopReg::S(s) if s < 32 => self.m.emit(0, Ty::U32, SsaOp::PushConstSgpr(s)),
            LoopReg::S(_) | LoopReg::V(_) => self.m.emit(0, Ty::U32, SsaOp::ConstU32(0)),
            LoopReg::Mask(_) | LoopReg::Exec => self.m.emit(0, Ty::Bool, SsaOp::ConstBool(true)),
            LoopReg::Vcc | LoopReg::Scc => self.m.emit(0, Ty::Bool, SsaOp::ConstBool(false)),
        };
        self.initial_regs.insert(r, v);
        v
    }

    /// This lane's bit of the scalar pair `lo`, `hi`.
    fn own_bit_u64(&mut self, blk: usize, lo: ValueId, hi: Option<ValueId>) -> ValueId {
        let at = std::mem::replace(&mut self.cur_block, blk);
        let bit = self.own_bit_u32(lo);
        let bit = match hi {
            Some(hi) if self.m.stage.has_workgroup() && hi != lo => {
                let high = self.own_bit_u32(hi);
                let lane = self.m.emit(blk, Ty::U32, SsaOp::LocalThreadIndex);
                let k = self.m.emit(blk, Ty::U32, SsaOp::ConstU32(32));
                let half = self.m.emit(blk, Ty::U32, SsaOp::AndU32(lane, k));
                let upper = self.m.emit(
                    blk,
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: CmpOp::Eq,
                        ty: CmpType::U32,
                        a: half,
                        b: k,
                    },
                );
                let not_upper = self.m.emit(blk, Ty::Bool, SsaOp::LogicalNot(upper));
                let x = self.m.emit(blk, Ty::Bool, SsaOp::LogicalAnd(upper, high));
                let y = self
                    .m
                    .emit(blk, Ty::Bool, SsaOp::LogicalAnd(not_upper, bit));
                self.m.emit(blk, Ty::Bool, SsaOp::LogicalOr(x, y))
            }
            _ => bit,
        };
        self.cur_block = at;
        bit
    }
}

struct Emitter<'a> {
    b: Builder,
    graph: &'a Graph<'a>,
    wave: &'a WaveAnalysis,
    opts: &'a BuildOptions,
    /// EXEC with every lane, as the program starts.
    all_lanes: ValueId,
    done: Vec<bool>,
    /// Headers of the loops being emitted, innermost last.
    open: Vec<usize>,
    /// Registers each loop header joins, from the earlier rounds.
    carried: &'a mut HashMap<usize, BTreeSet<LoopReg>>,
    grew: bool,
    too_deep: bool,
}

impl Emitter<'_> {
    /// Emits the blocks of `list` that `pending` can reach, in order.
    fn region(
        &mut self,
        list: &[usize],
        pending: Pending,
        depth: usize,
    ) -> Result<Pending, LowerError> {
        if depth > MAX_DEPTH {
            self.too_deep = true;
            return Ok(Pending::known(self.graph.end()));
        }
        let mut pending = pending;
        for &x in list {
            if self.too_deep {
                break;
            }
            let routes = &self.graph.routes[x];
            let here = pending.only(routes);
            if self.done[x] || here.set.is_empty() {
                continue;
            }
            if here.set.len() == pending.set.len() {
                pending = self.node(x, list, pending, depth)?;
                continue;
            }
            // Other paths go past `x`: run it, and what only it leads to,
            // when it is the pending block.
            let head = self.b.cur_block;
            let cond = pending.is_in(&mut self.b, head, routes);
            let body = self.b.m.new_block();
            let merge = self.b.m.new_block();
            self.b.m.blocks[head].term = Terminator::BranchCond {
                cond,
                true_block: body,
                false_block: merge,
                merge_block: merge,
            };
            let before = Env::of(&self.b);
            self.b.cur_block = body;
            let inner = self.graph.dominated(x, list);
            let after = self.region(&inner, here, depth + 1)?;
            let tail = self.b.cur_block;
            self.b.m.blocks[tail].term = Terminator::Branch(merge);
            let env = Env::of(&self.b);
            let past = pending.without(routes, self.graph.end());
            pending = self.join(merge, (tail, env, after), (head, before, past));
        }
        Ok(pending)
    }

    fn node(
        &mut self,
        x: usize,
        list: &[usize],
        pending: Pending,
        depth: usize,
    ) -> Result<Pending, LowerError> {
        if self.graph.loops.contains_key(&x) && !self.open.contains(&x) {
            return self.natural_loop(x, pending, depth);
        }
        self.done[x] = true;
        let graph = self.graph;
        let insts = &graph.insts[x];
        for di in insts {
            if is_branch(&di.inst).is_none() {
                self.b.lower_non_branch_inst(di, self.wave, self.opts)?;
                if self.b.exec_lane == self.all_lanes {
                    self.b.exec_is_all_true = true;
                }
            }
        }
        let Some(succ) = graph.succ[x] else {
            return Ok(pending); // a door: on to the entry
        };
        let (taken, fall) = match succ {
            Succ::One(t) => return Ok(Pending::known(t)),
            Succ::Two { taken, fall } if taken == fall => return Ok(Pending::known(fall)),
            Succ::Two { taken, fall } => (taken, fall),
        };
        let head = self.b.cur_block;
        let cond = match insts.last().map(|d| &d.inst) {
            // For the whole wave, as the console branches: instructions are
            // masked by EXEC, so lanes outside it change nothing.
            Some(Inst::SCBranchExecz { .. }) => {
                self.b
                    .m
                    .emit(head, Ty::Bool, SsaOp::WaveAny(self.b.exec_lane))
            }
            Some(Inst::SCBranchExecnz { .. }) => {
                let any = self
                    .b
                    .m
                    .emit(head, Ty::Bool, SsaOp::WaveAny(self.b.exec_lane));
                self.b.m.emit(head, Ty::Bool, SsaOp::LogicalNot(any))
            }
            Some(other) => match self.b.fallthrough_cond(other) {
                Some(c) => c,
                None => self.b.m.emit(head, Ty::Bool, SsaOp::ConstBool(true)),
            },
            None => self.b.m.emit(head, Ty::Bool, SsaOp::ConstBool(true)),
        };

        // A target only this block leads to is an arm of the selection.
        let arm = |e: &Self, t: usize| {
            t < graph.end()
                && t > x
                && graph.fwd_preds[t] == [x]
                && e.open
                    .last()
                    .is_none_or(|h| graph.loops[h].binary_search(&t).is_ok())
        };
        let arms = [(fall, arm(self, fall)), (taken, arm(self, taken))];
        if arms.iter().all(|a| !a.1) {
            let t = self.b.m.emit(head, Ty::U32, SsaOp::ConstU32(fall as u32));
            let f = self.b.m.emit(head, Ty::U32, SsaOp::ConstU32(taken as u32));
            let val = self
                .b
                .m
                .emit(head, Ty::U32, SsaOp::SelectU32 { cond, t, f });
            return Ok(Pending {
                set: [fall, taken].into(),
                val: Some(val),
            });
        }
        let merge = self.b.m.new_block();
        let entries = arms.map(|(_, own)| if own { self.b.m.new_block() } else { merge });
        self.b.m.blocks[head].term = Terminator::BranchCond {
            cond,
            true_block: entries[0],
            false_block: entries[1],
            merge_block: merge,
        };
        let before = Env::of(&self.b);
        let mut ends = Vec::with_capacity(2);
        for ((target, own), entry) in arms.into_iter().zip(entries) {
            if !own {
                ends.push((head, before.clone(), Pending::known(target)));
                continue;
            }
            before.clone().put(&mut self.b);
            self.b.cur_block = entry;
            let inner = graph.dominated(target, list);
            let pending = self.region(&inner, Pending::known(target), depth + 1)?;
            let tail = self.b.cur_block;
            self.b.m.blocks[tail].term = Terminator::Branch(merge);
            ends.push((tail, Env::of(&self.b), pending));
        }
        let second = ends.pop().expect("two arms");
        let first = ends.pop().expect("two arms");
        Ok(self.join(merge, first, second))
    }

    fn natural_loop(
        &mut self,
        header: usize,
        pending: Pending,
        depth: usize,
    ) -> Result<Pending, LowerError> {
        let graph = self.graph;
        let routes = &graph.routes[header];
        let before = self.b.cur_block;
        let head = self.b.m.new_block();
        let body = self.b.m.new_block();
        let latch = self.b.m.new_block();
        let merge = self.b.m.new_block();
        self.b.m.blocks[before].term = Terminator::Branch(head);
        self.b.m.blocks[head].term = Terminator::Loop {
            cond: None,
            body,
            merge,
            continue_block: latch,
        };
        let entry = Env::of(&self.b);
        let carried = self.carried.get(&header).cloned().unwrap_or_default();
        let mut phis = Vec::with_capacity(carried.len());
        for &r in &carried {
            let v = entry.value(&mut self.b, before, r);
            let phi = self.b.m.emit(
                head,
                Builder::reg_ty(r),
                SsaOp::Phi {
                    incoming: vec![(before, v), (before, v)],
                },
            );
            let ballot = self.b.vcc_ballot64;
            self.b.set_reg(r, phi);
            if r != LoopReg::Vcc {
                self.b.vcc_ballot64 = ballot;
            }
            phis.push((r, phi));
        }
        // Behind a door, which entry each round starts at.
        let first = if routes.len() == 1 {
            Pending::known(header)
        } else {
            let v = pending.value(&mut self.b, before);
            let incoming = vec![(before, v), (before, v)];
            Pending {
                set: routes.clone(),
                val: Some(self.b.m.emit(head, Ty::U32, SsaOp::Phi { incoming })),
            }
        };
        self.b.exec_is_all_true = self.b.exec_lane == self.all_lanes;
        let top = Env::of(&self.b);

        self.b.cur_block = body;
        self.open.push(header);
        let pending = self.region(&graph.loops[&header], first, depth + 1)?;
        self.open.pop();
        let tail = self.b.cur_block;
        let end = Env::of(&self.b);

        // A register the header does not join must come round unchanged.
        let changed = top.changed(&end);
        let mut new: Vec<LoopReg> = changed.difference(&carried).copied().collect();
        new.retain(|&r| end.value(&mut self.b, tail, r) != top.value(&mut self.b, tail, r));
        if !new.is_empty() {
            self.grew = true;
            self.carried.entry(header).or_default().extend(new);
        }
        for (i, &(r, phi)) in phis.iter().enumerate() {
            let v = end.value(&mut self.b, tail, r);
            let inst = &mut self.b.m.blocks[head].insts[i];
            debug_assert_eq!(inst.id, phi);
            if let SsaOp::Phi { incoming } = &mut inst.op {
                incoming[1] = (latch, v);
            }
        }

        self.b.m.blocks[tail].term = Terminator::Branch(latch);
        if routes.len() > 1 {
            let v = pending.value(&mut self.b, tail);
            if let SsaOp::Phi { incoming } = &mut self.b.m.blocks[head].insts[phis.len()].op {
                incoming[1] = (latch, v);
            }
        }
        let again = pending.is_in(&mut self.b, latch, routes);
        self.b.m.blocks[latch].term = Terminator::BackEdge {
            cond: Some(again),
            header: head,
            exit: merge,
        };
        self.b.cur_block = merge;
        Ok(pending.without(routes, graph.end()))
    }

    /// Continues in `merge`, where the two paths meet.
    fn join(
        &mut self,
        merge: usize,
        (ba, ea, pa): (usize, Env, Pending),
        (bc, ec, pc): (usize, Env, Pending),
    ) -> Pending {
        let mut out = ec.clone();
        let mut values = Vec::new();
        for r in ea.changed(&ec) {
            let x = ea.value(&mut self.b, ba, r);
            let y = ec.value(&mut self.b, bc, r);
            values.push((r, x, y));
        }
        out.vcc_ballot = ea.vcc_ballot.filter(|_| ea.vcc_ballot == ec.vcc_ballot);
        out.pc_rel.retain(|r, v| ea.pc_rel.get(r) == Some(v));
        if ea.float_mode != ec.float_mode {
            // As the last block walked leaves it.
            out.float_mode = self.b.float_mode;
        }
        for (r, x, y) in values {
            let v = if x == y {
                x
            } else {
                self.b.m.emit(
                    merge,
                    Builder::reg_ty(r),
                    SsaOp::Phi {
                        incoming: vec![(ba, x), (bc, y)],
                    },
                )
            };
            match r {
                LoopReg::S(s) => drop(out.sgpr.insert(s, v)),
                LoopReg::V(s) => drop(out.vgpr.insert(s, v)),
                LoopReg::Mask(s) => drop(out.masks.insert(s, v)),
                LoopReg::Exec => out.exec = v,
                LoopReg::Vcc => out.vcc = v,
                LoopReg::Scc => out.scc = v,
            }
        }
        out.exec_all = out.exec == self.all_lanes;
        let pending = if pa.set == pc.set && pa.set.len() == 1 {
            pa
        } else {
            let x = pa.value(&mut self.b, ba);
            let y = pc.value(&mut self.b, bc);
            let val = self.b.m.emit(
                merge,
                Ty::U32,
                SsaOp::Phi {
                    incoming: vec![(ba, x), (bc, y)],
                },
            );
            Pending {
                set: pa.set.union(&pc.set).copied().collect(),
                val: Some(val),
            }
        };
        out.put(&mut self.b);
        self.b.cur_block = merge;
        pending
    }
}

/// Lowers `program` with its own control flow; `None` when it cannot be
/// nested and has to run as a state machine.
pub(super) fn build(
    program: &[DecodedInst],
    wave: &WaveAnalysis,
    workgroup_size: [u32; 3],
    opts: &BuildOptions,
    plans: &ProgramPlans,
) -> Result<Option<SsaModule>, LowerError> {
    let timing = crate::envx::shader_timing_enabled();
    let refuse = |why: &str| {
        if timing {
            eprintln!("[shader-timing]   ssa:nested refused: {why}");
        }
        Ok(None)
    };
    let graph = match Graph::new(program) {
        Ok(graph) => graph,
        Err(why) => return refuse(why),
    };
    let blocks: Vec<usize> = (0..graph.end()).collect();
    let mut carried = HashMap::default();
    for _ in 0..MAX_ROUNDS {
        let mut b = Builder::new_for_stage(
            workgroup_size,
            opts,
            HashMap::default(),
            HashMap::default(),
            plans.image_slots.clone(),
        );
        b.seed_system_registers(opts, wave);
        b.m.require_full_quads = opts.require_full_quads && opts.stage == Stage::Pixel;
        b.const_words = plans.const_words.clone();
        b.half_attrs = super::half_attrs(program);
        b.code_table = plans.code_table.clone();
        b.mode_prefix_end = plans.mode_prefix_end;
        b.one_initial_value = true;
        let all_lanes = b.exec_lane;
        let mut e = Emitter {
            b,
            graph: &graph,
            wave,
            opts,
            all_lanes,
            done: vec![false; graph.end()],
            open: Vec::new(),
            carried: &mut carried,
            grew: false,
            too_deep: false,
        };
        e.region(&blocks, Pending::known(graph.start()), 0)?;
        if e.too_deep {
            return refuse("nested too deep");
        }
        if e.grew {
            continue;
        }
        let mut b = e.b;
        b.m.spill_dwords = b.spill_frame.total_dwords();
        b.m.spill_backing = b.spill_frame.choose_backing();
        b.m.ray_query_loops = crate::rayquery::find_ray_loops(program)
            .iter()
            .filter(|l| l.liftable)
            .count();
        return Ok(Some(b.m));
    }
    refuse("loop-carried registers did not settle")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::{CpuShaderOracle, OracleConfig};
    use crate::rdna2::Operand;

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 20) as usize) % n
        }
    }

    /// A random program of `blocks` blocks: scalar and vector arithmetic,
    /// compares, EXEC narrowed, saved and restored, stores, and branches
    /// forward and (while the fuel in `s20` lasts) backward to any block.
    fn program(seed: u64, blocks: usize, back: bool) -> Vec<DecodedInst> {
        const SIZE: usize = 16;
        let mut r = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let mut out = Vec::new();
        let s = Operand::Sgpr;
        let v = Operand::Vgpr;
        let int = Operand::InlineInt;
        for b in 0..blocks {
            let mut pc = b * SIZE;
            let mut push = |inst| {
                out.push(DecodedInst {
                    pc,
                    len_dw: 1,
                    inst,
                });
                pc += 1;
            };
            if b == 0 {
                push(Inst::SMovB32 {
                    dst: 20,
                    src0: int(12),
                });
            }
            for _ in 0..1 + r.below(4) {
                let (d, x) = (4 + r.below(4) as u8, 4 + r.below(4) as u8);
                let k = int(r.below(60) as i32 + 1);
                push(match r.below(9) {
                    0 => Inst::SAddU32 {
                        dst: d,
                        src0: s(x),
                        src1: k,
                    },
                    1 => Inst::SXorB32 {
                        dst: d,
                        src0: s(x),
                        src1: k,
                    },
                    2 => Inst::VMovB32 { dst: d, src0: s(x) },
                    3 | 4 => Inst::VAddU32 {
                        dst: d,
                        src0: k,
                        src1: v(x),
                    },
                    5 => Inst::SAndSaveExecB64 {
                        dst: 10 + 2 * r.below(2) as u8,
                        src0: Operand::VccLo,
                    },
                    6 => Inst::SMovB64 {
                        dst: 126,
                        src0: s(10 + 2 * r.below(2) as u8),
                    },
                    7 => Inst::VCmp {
                        op: CmpOp::Lt,
                        ty: CmpType::U32,
                        dst: None,
                        src0: v(x),
                        src1: v(d),
                    },
                    _ => Inst::GlobalStore {
                        vdata: d,
                        count: 1,
                        vaddr: 30,
                        saddr: Some(0),
                        offset: 4 * r.below(64) as i32,
                    },
                });
            }
            if b + 1 == blocks {
                push(Inst::SMovB64 {
                    dst: 126,
                    src0: int(-1),
                });
                for i in 0..4 {
                    push(Inst::VAddU32 {
                        dst: 4 + i,
                        src0: s(4 + i),
                        src1: v(4 + i),
                    });
                    push(Inst::GlobalStore {
                        vdata: 4 + i,
                        count: 1,
                        vaddr: 30,
                        saddr: Some(0),
                        offset: 1024 + 4 * i32::from(i),
                    });
                }
                push(Inst::SEndpgm);
                continue;
            }
            let forward = (b + 1 + r.below((blocks - b - 1).min(6))) * SIZE;
            match r.below(8) {
                0 => {}
                1 if r.below(4) == 0 => push(Inst::SEndpgm),
                1 | 2 => push(Inst::SBranch { target_dw: forward }),
                3 => push(Inst::SCBranchExecz { target_dw: forward }),
                4 if back => {
                    push(Inst::SSubU32 {
                        dst: 20,
                        src0: s(20),
                        src1: int(1),
                    });
                    push(Inst::SCmp {
                        op: CmpOp::Gt,
                        ty: CmpType::I32,
                        src0: s(20),
                        src1: int(0),
                    });
                    push(Inst::SCBranchScc {
                        on_one: true,
                        target_dw: b.saturating_sub(r.below(6)).max(1) * SIZE,
                    });
                }
                _ => {
                    push(Inst::SCmp {
                        op: CmpOp::Lt,
                        ty: CmpType::U32,
                        src0: s(4 + r.below(4) as u8),
                        src1: int(r.below(64) as i32),
                    });
                    push(Inst::SCBranchScc {
                        on_one: r.below(2) == 0,
                        target_dw: forward,
                    });
                }
            }
        }
        out
    }

    fn run(m: &SsaModule, seed: u64) -> std::collections::BTreeMap<u64, u32> {
        let mut cfg = OracleConfig {
            lanes: 1,
            ..OracleConfig::default()
        };
        cfg.user_sgprs[0] = 0x1000;
        let mut r = Rng(seed | 1);
        for s in 4..8 {
            cfg.user_sgprs[s] = r.below(64) as u32;
        }
        let mut oracle = CpuShaderOracle::new();
        oracle.run_cfg(m, &cfg, 100_000);
        assert_eq!(oracle.unsupported_ops, 0);
        assert!(!oracle.step_limit_hit, "seed {seed} did not finish");
        oracle.memory.into_iter().collect()
    }

    /// A mask made as a number (`s_cselect_b64`) in one block is the mask the
    /// next one reads, also in the big programs whose registers live in
    /// local variables: those kept the mask the pair held before.
    #[test]
    fn a_scalar_made_mask_reaches_later_blocks() {
        use crate::alu::SaluOp;
        let s = Operand::Sgpr;
        let int = Operand::InlineInt;
        for blocks in [6, 140] {
            for on in [false, true] {
                let mut out = Vec::new();
                for b in 0..blocks {
                    let mut insts = match b {
                        0 => vec![
                            Inst::SMovB64 {
                                dst: 126,
                                src0: int(-1),
                            },
                            Inst::VMovB32 {
                                dst: 4,
                                src0: int(1),
                            },
                            Inst::VCmp {
                                op: if on { CmpOp::Ne } else { CmpOp::Eq },
                                ty: CmpType::U32,
                                dst: None,
                                src0: int(1),
                                src1: Operand::Vgpr(4),
                            },
                            // s[10:11] = the opposite of what comes next.
                            Inst::SMovB64 {
                                dst: 10,
                                src0: Operand::VccLo,
                            },
                        ],
                        1 => vec![
                            Inst::SMovB32 {
                                dst: 5,
                                src0: int(1),
                            },
                            Inst::SCmp {
                                op: CmpOp::Eq,
                                ty: CmpType::U32,
                                src0: s(5),
                                src1: int(i32::from(on)),
                            },
                            Inst::Salu {
                                op: SaluOp::CselectB64,
                                dst: 10,
                                src0: Operand::ExecLo,
                                src1: int(0),
                            },
                        ],
                        _ if b + 2 == blocks => vec![
                            Inst::SMovB64 {
                                dst: 126,
                                src0: s(10),
                            },
                            Inst::VMovB32 {
                                dst: 4,
                                src0: int(2),
                            },
                            Inst::SMovB64 {
                                dst: 126,
                                src0: int(-1),
                            },
                            Inst::GlobalStore {
                                vdata: 4,
                                count: 1,
                                vaddr: 30,
                                saddr: Some(0),
                                offset: 0,
                            },
                        ],
                        _ => vec![],
                    };
                    insts.push(if b + 1 == blocks {
                        Inst::SEndpgm
                    } else {
                        Inst::SBranch {
                            target_dw: (b + 1) * 16,
                        }
                    });
                    out.extend(insts.into_iter().enumerate().map(|(i, inst)| DecodedInst {
                        pc: b * 16 + i,
                        len_dw: 1,
                        inst,
                    }));
                }
                let opts = BuildOptions::default();
                let wave = crate::wave::analyze_wave_liveness(&out);
                let plans = ProgramPlans::compute(&out, &opts);
                let sm =
                    super::super::build_ssa_state_machine(&out, &wave, [1, 1, 1], &opts, plans)
                        .unwrap();
                let got: Vec<u32> = run(&sm, 0).into_values().collect();
                assert_eq!(got, [if on { 2 } else { 1 }], "{blocks} blocks, {on}");
            }
        }
    }

    /// A branch out of a loop goes over the line behind it that only the loop's
    /// own end comes to: a search's "not found" took what the last lanes found.
    #[test]
    fn a_way_out_of_a_loop_goes_over_what_stands_behind_it() {
        let int = Operand::InlineInt;
        let s4 = Operand::Sgpr(4);
        let ask = |op, than| Inst::SCmp {
            op,
            ty: CmpType::U32,
            src0: s4,
            src1: int(than),
        };
        let go = |target_dw| Inst::SCBranchScc {
            on_one: true,
            target_dw,
        };
        let set = |to| Inst::SMovB32 {
            dst: 4,
            src0: int(to),
        };
        for (found, is) in [(3, 3), (30, 63)] {
            let program: Vec<DecodedInst> = [
                set(0),
                Inst::Salu {
                    op: crate::alu::SaluOp::AddI32,
                    dst: 4,
                    src0: s4,
                    src1: int(1),
                },
                ask(CmpOp::Eq, found),
                go(7),
                ask(CmpOp::Lt, 10),
                go(1),
                set(63),
                Inst::VMovB32 { dst: 4, src0: s4 },
                Inst::GlobalStore {
                    vdata: 4,
                    count: 1,
                    vaddr: 30,
                    saddr: Some(0),
                    offset: 0,
                },
                Inst::SEndpgm,
            ]
            .into_iter()
            .enumerate()
            .map(|(pc, inst)| DecodedInst {
                pc,
                len_dw: 1,
                inst,
            })
            .collect();
            let wave = crate::wave::analyze_wave_liveness(&program);
            let m =
                super::super::build_ssa_with(&program, &wave, [1, 1, 1], &BuildOptions::default())
                    .unwrap();
            let got: Vec<u32> = run(&m, 0).into_values().collect();
            assert_eq!(got, [is]);
        }
    }

    /// `s_endpgm` in a stretch a forward branch may skip ends the program:
    /// only one of the two tails runs.
    #[test]
    fn an_end_before_a_branch_target_ends_the_program() {
        let int = Operand::InlineInt;
        let store = |offset| Inst::GlobalStore {
            vdata: 4,
            count: 1,
            vaddr: 30,
            saddr: Some(0),
            offset,
        };
        for (taken, stored) in [(false, 0x1000), (true, 0x1004)] {
            let prog: Vec<DecodedInst> = [
                Inst::VMovB32 {
                    dst: 4,
                    src0: int(7),
                },
                Inst::SCmp {
                    op: CmpOp::Eq,
                    ty: CmpType::U32,
                    src0: int(i32::from(taken)),
                    src1: int(1),
                },
                Inst::SCBranchScc {
                    on_one: true,
                    target_dw: 5,
                },
                store(0),
                Inst::SEndpgm,
                store(4),
                Inst::SEndpgm,
            ]
            .into_iter()
            .enumerate()
            .map(|(pc, inst)| DecodedInst {
                pc,
                len_dw: 1,
                inst,
            })
            .collect();
            let wave = crate::wave::analyze_wave_liveness(&prog);
            let m = crate::ssa::build_ssa(&prog, &wave, [1, 1, 1]).unwrap();
            let got: Vec<u64> = run(&m, 0).into_keys().collect();
            assert_eq!(got, [stored], "taken {taken}");
        }
    }

    /// Nested and state-machine lowerings of the same random programs store
    /// the same values, before and after optimization.
    #[test]
    fn nested_flow_computes_what_the_state_machine_does() {
        let opts = BuildOptions::default();
        let (mut nested, mut looped, mut doors) = (0, 0, 0);
        for seed in 1..700u64 {
            let prog = program(seed, 3 + (seed % 23) as usize, seed % 3 != 0);
            let wave = crate::wave::analyze_wave_liveness(&prog);
            let plans = ProgramPlans::compute(&prog, &opts);
            let Some(mut m) = build(&prog, &wave, [1, 1, 1], &opts, &plans).unwrap() else {
                continue; // a loop without a way out
            };
            doors += usize::from(Graph::new(&prog).is_ok_and(|g| g.succ.contains(&None)));
            let sm = super::super::build_ssa_state_machine(&prog, &wave, [1, 1, 1], &opts, plans)
                .unwrap();
            nested += 1;
            let has_loop = |b: &crate::ssa::SsaBlock| matches!(b.term, Terminator::Loop { .. });
            looped += usize::from(m.blocks.iter().any(has_loop));
            for input in 0..4 {
                assert_eq!(run(&m, input), run(&sm, input), "seed {seed} input {input}");
            }
            crate::opt::optimize(&mut m);
            for input in 0..4 {
                assert_eq!(run(&m, input), run(&sm, input), "optimized, seed {seed}");
            }
            if seed % 25 == 0 {
                crate::spirv_check::validate(&crate::spirv::emit_spirv(&m))
                    .unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
            }
        }
        assert!(
            nested > 640 && looped > 230 && doors > 45,
            "{nested} nested, {looped} with loops, {doors} with doors"
        );
    }
}
