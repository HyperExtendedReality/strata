//! Loops of a pixel shader that serve one lane's value a turn.
//!
//! The title samples a texture each lane picked itself by looping: read the
//! first lane's descriptor offset, let the lanes that have the same one sample
//! and leave, go round again. On the console whole-quad mode keeps helper lanes
//! in EXEC, so the loop serves them too. The host's wave operations leave
//! helper lanes out: once only they are left none of them ever matches, they
//! run to the watchdog's limit (256 turns of a table lookup) and leave with no
//! sample for their quad's derivatives, along every triangle's edges.
//!
//! Two things are done here, : - a loop that does nothing but this runs once, each lane with its
//! own value. A lane that is off keeps the first lane's: its own may be anything, and the loads of
//! what it picks have no condition; - in any other loop a helper lane reads its own value. Which
//! lanes are helpers the wave's own ballot tells: it has no bit for them. (The RX 580's driver
//! crashes on `HelperInvocation` read `Volatile`, which a shader that discards has to do.)

use crate::alu::{AluOp, LaneMod, ValuOp, WaveReduceOp};
use crate::fast_hash::{HashMap, HashSet};
use crate::opt::{for_each_operand, has_side_effect, resolve, rewrite_operands};
use crate::rdna2::{CmpOp, CmpType, Inst, Operand};
use crate::ssa::{SsaModule, SsaOp, Stage, Terminator, Ty, ValueId};

/// Where each value something reads in the end is made: a loop carries every
/// register round, most of them for nobody.
struct Defs(Vec<Option<(usize, usize)>>);

impl Defs {
    fn new(m: &SsaModule) -> Self {
        let mut at = vec![None; m.next_id as usize];
        for (b, block) in m.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if !inst.dead {
                    at[inst.id.0 as usize] = Some((b, i));
                }
            }
        }
        let mut read = vec![false; at.len()];
        let mut todo: Vec<ValueId> = m
            .blocks
            .iter()
            .flat_map(|b| {
                let acts = b.insts.iter().filter(|i| !i.dead && has_side_effect(&i.op));
                acts.map(|i| i.id).chain(b.term.cond())
            })
            .chain(m.state_machine_back_edge.map(|b| b.1))
            .collect();
        while let Some(v) = todo.pop() {
            if !std::mem::replace(&mut read[v.0 as usize], true)
                && let Some((b, i)) = at[v.0 as usize]
            {
                for_each_operand(&m.blocks[b].insts[i].op, |o| todo.push(o));
            }
        }
        for (at, read) in at.iter_mut().zip(read) {
            *at = at.filter(|_| read);
        }
        Self(at)
    }

    fn has(&self, v: ValueId) -> bool {
        self.0[v.0 as usize].is_some()
    }

    fn block(&self, v: ValueId) -> Option<usize> {
        self.0[v.0 as usize].map(|(b, _)| b)
    }

    fn op<'m>(&self, m: &'m SsaModule, v: ValueId) -> Option<&'m SsaOp> {
        self.0[v.0 as usize].map(|(b, i)| &m.blocks[b].insts[i].op)
    }

    /// The mask whose lowest lane `lane` is, as `v_readfirstlane_b32` is
    /// built where EXEC may have lanes off.
    fn lowest_lane_of(&self, m: &SsaModule, lane: ValueId) -> Option<ValueId> {
        match self.op(m, self.ballot_of(m, lane)?)? {
            &SsaOp::WaveBallot64(exec) => Some(exec),
            _ => None,
        }
    }

    /// The ballot `lane` is the lowest lane of.
    fn ballot_of(&self, m: &SsaModule, lane: ValueId) -> Option<ValueId> {
        let &SsaOp::SelectU32 { t, .. } = self.op(m, lane)? else {
            return None;
        };
        let SsaOp::Alu {
            op: AluOp::FindLsb,
            args,
        } = self.op(m, t)?
        else {
            return None;
        };
        match self.op(m, *args.first()?)? {
            &SsaOp::UnpackLoU64(mask) => Some(mask),
            _ => None,
        }
    }

    /// The first-lane reads only lanes that are off use ([`run_once`]).
    fn reads_of_lanes_off(&self, m: &SsaModule) -> HashSet<ValueId> {
        let mut off = HashSet::default();
        let mut others = HashSet::default();
        for i in m.blocks.iter().flat_map(|b| &b.insts) {
            if !self.has(i.id) {
                continue;
            }
            if let SsaOp::SelectU32 { cond, t, f } = i.op
                && t != f
                && let Some(&SsaOp::WaveShuffle { val, lane }) = self.op(m, f)
                && val == t
                && self.lowest_lane_of(m, lane) == Some(cond)
            {
                off.insert(f);
                others.insert(t);
                continue;
            }
            for_each_operand(&i.op, |o| {
                others.insert(o);
            });
        }
        off.retain(|v| !others.contains(v));
        off
    }
}

/// One loop and its first-lane reads: `(read, value read)`.
struct Loop {
    header: usize,
    body: usize,
    latch: usize,
    merge: usize,
    blocks: Vec<usize>,
    reads: Vec<(ValueId, ValueId)>,
}

fn loops(m: &SsaModule, defs: &Defs) -> Vec<Loop> {
    let mut found = Vec::new();
    let off = defs.reads_of_lanes_off(m);
    for (header, block) in m.blocks.iter().enumerate() {
        let Terminator::Loop {
            body,
            merge,
            continue_block: latch,
            ..
        } = block.term
        else {
            continue;
        };
        if latch >= m.blocks.len() || body >= m.blocks.len() {
            continue;
        }
        let blocks = crate::sampler::collect_loop_blocks(m, header, body, latch, merge);
        let reads = blocks
            .iter()
            .flat_map(|&b| &m.blocks[b].insts)
            .filter(|i| defs.has(i.id) && !off.contains(&i.id))
            .filter_map(|i| match i.op {
                SsaOp::WaveShuffle { val, lane } => {
                    defs.lowest_lane_of(m, lane).map(|_| (i.id, val))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        if !reads.is_empty() {
            found.push(Loop {
                header,
                body,
                latch,
                merge,
                blocks,
                reads,
            });
        }
    }
    found
}

/// What a lane's masks are in one turn: `on` its EXEC at the turn's start,
/// `same` whether the first lane's values are its own.
struct Turn<'a> {
    m: &'a SsaModule,
    defs: &'a Defs,
    reads: &'a [(ValueId, ValueId)],
    exec: &'a [ValueId],
    on: bool,
    same: bool,
}

impl Turn<'_> {
    fn compares_read(&self, op: &SsaOp) -> bool {
        matches!(op, SsaOp::Cmp { op: CmpOp::Eq, ty: CmpType::U32 | CmpType::I32, a, b }
            if self.reads.iter().any(|r| *r == (*a, *b) || *r == (*b, *a)))
    }

    /// `None` when it depends on anything else.
    fn mask(&self, v: ValueId, depth: u32) -> Option<bool> {
        if self.exec.contains(&v) {
            return Some(self.on);
        }
        if depth == 0 {
            return None;
        }
        let of = |v| self.mask(v, depth - 1);
        let op = self.defs.op(self.m, v)?;
        match *op {
            SsaOp::ConstBool(b) => Some(b),
            SsaOp::LogicalNot(a) => of(a).map(|a| !a),
            SsaOp::LogicalAnd(a, b) => match (of(a), of(b)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            SsaOp::LogicalOr(a, b) => match (of(a), of(b)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
            SsaOp::LogicalXor(a, b) => Some(of(a)? != of(b)?),
            // Of this lane alone: the wave goes on while any lane does.
            SsaOp::WaveAny(a) => of(a),
            SsaOp::Cmp {
                op: cmp @ (CmpOp::Eq | CmpOp::Ne),
                ty: CmpType::U32 | CmpType::I32,
                a,
                b,
            } => {
                if self.compares_read(op) {
                    return Some(self.same);
                }
                let equal = self.number(a, depth - 1)? == self.number(b, depth - 1)?;
                Some(equal == (cmp == CmpOp::Eq))
            }
            _ => None,
        }
    }

    fn number(&self, v: ValueId, depth: u32) -> Option<u32> {
        match *self.defs.op(self.m, v)? {
            SsaOp::ConstU32(n) => Some(n),
            SsaOp::SelectU32 { cond, t, f } if depth > 0 => {
                let arm = if self.mask(cond, depth - 1)? { t } else { f };
                self.number(arm, depth - 1)
            }
            _ => None,
        }
    }
}

/// How deep a mask's making is followed.
const DEPTH: u32 = 12;

/// Whether every lane leaves `l` in the turn its own values are read, and
/// the loop only picks what each lane is served: then it may run once with
/// each lane's own values.
fn serves_each_lane_once(m: &SsaModule, defs: &Defs, l: &Loop) -> bool {
    let Terminator::Loop { cond: None, .. } = m.blocks[l.header].term else {
        return false;
    };
    let Terminator::BackEdge {
        cond: Some(again),
        header,
        exit,
    } = m.blocks[l.latch].term
    else {
        return false;
    };
    if header != l.header || exit != l.merge {
        return false;
    }
    let inside: HashSet<usize> = l.blocks.iter().copied().collect();
    let made_inside = |v: ValueId| defs.block(v).is_some_and(|b| inside.contains(&b));
    if l.reads.iter().any(|&(_, val)| made_inside(val)) {
        return false;
    }

    // The first lanes' numbers and what they are found from.
    let mut finding: HashSet<ValueId> = HashSet::default();
    let mut masks: Vec<ValueId> = Vec::new();
    for &(read, _) in &l.reads {
        let Some(&SsaOp::WaveShuffle { lane, .. }) = defs.op(m, read) else {
            return false;
        };
        let Some(exec) = defs.lowest_lane_of(m, lane) else {
            return false;
        };
        masks.push(exec);
        let mut todo = vec![lane];
        while let Some(v) = todo.pop() {
            if v == exec || !made_inside(v) || !finding.insert(v) {
                continue;
            }
            let Some(op) = defs.op(m, v) else {
                return false;
            };
            for_each_operand(op, |o| todo.push(o));
        }
    }
    let off_reads = defs.reads_of_lanes_off(m);
    for &read in &off_reads {
        let Some(&SsaOp::WaveShuffle { lane, .. }) = defs.op(m, read) else {
            continue;
        };
        let exec = defs.lowest_lane_of(m, lane);
        let mut todo = vec![lane];
        while let Some(v) = todo.pop() {
            if Some(v) == exec || !made_inside(v) || !finding.insert(v) {
                continue;
            }
            if let Some(op) = defs.op(m, v) {
                for_each_operand(op, |o| todo.push(o));
            }
        }
    }
    let is_read = |v: ValueId| off_reads.contains(&v) || l.reads.iter().any(|r| r.0 == v);
    finding.retain(|&v| {
        !matches!(
            defs.op(m, v),
            Some(SsaOp::ConstU32(_) | SsaOp::ConstBool(_) | SsaOp::ConstF32(_))
        )
    });

    // One EXEC, carried round.
    let phi = |v: ValueId| match defs.op(m, v) {
        Some(SsaOp::Phi { incoming }) if defs.block(v) == Some(l.header) => {
            let back = incoming.iter().find(|i| i.0 == l.latch)?.1;
            let mut before = incoming.iter().filter(|i| i.0 != l.latch);
            let entry = before.next()?.1;
            before.next().is_none().then_some((entry, back))
        }
        _ => None,
    };
    let Some(on_entry) = masks.first().and_then(|&e| phi(e)).map(|p| p.0) else {
        return false;
    };
    let mut exec = Vec::new();
    let mut picked = Vec::new();
    for i in m.blocks[l.header].insts.iter().filter(|i| defs.has(i.id)) {
        if !matches!(i.op, SsaOp::Phi { .. }) {
            continue;
        }
        let Some((entry, back)) = phi(i.id) else {
            return false;
        };
        if back == i.id {
            continue;
        }
        match i.ty {
            Ty::Bool if entry == on_entry => exec.push((i.id, back)),
            Ty::Bool => return false,
            _ => picked.push((i.id, back)),
        }
    }
    let execs: Vec<ValueId> = exec.iter().map(|e| e.0).collect();
    if masks.iter().any(|e| !execs.contains(e)) {
        return false;
    }
    let turn = |on, same| Turn {
        m,
        defs,
        reads: &l.reads,
        exec: &execs,
        on,
        same,
    };
    let (served, waiting, off) = (turn(true, true), turn(true, false), turn(false, true));
    let off_differs = turn(false, false);
    let leaves = |v: ValueId| {
        served.mask(v, DEPTH) == Some(false)
            && waiting.mask(v, DEPTH) == Some(true)
            && off.mask(v, DEPTH) == Some(false)
            && off_differs.mask(v, DEPTH) == Some(false)
    };
    if !leaves(again) || !exec.iter().all(|e| leaves(e.1)) {
        return false;
    }
    // What is carried changes only in a lane's own turn.
    for (id, back) in picked {
        let kept = matches!(defs.op(m, back), Some(&SsaOp::SelectU32 { cond, f, .. })
            if f == id
                && waiting.mask(cond, DEPTH) == Some(false)
                && off.mask(cond, DEPTH) == Some(false)
                && off_differs.mask(cond, DEPTH) == Some(false));
        if !kept {
            return false;
        }
    }

    for (b, block) in m.blocks.iter().enumerate() {
        for i in block.insts.iter().filter(|i| defs.has(i.id)) {
            let mut other_use = false;
            for_each_operand(&i.op, |o| {
                other_use |= finding.contains(&o) && !finding.contains(&i.id) && !is_read(i.id);
                other_use |= !inside.contains(&b) && l.reads.iter().any(|r| r.0 == o);
            });
            if other_use {
                return false;
            }
            if !inside.contains(&b) {
                continue;
            }
            let wave = match i.op {
                SsaOp::WaveShuffle { .. } => !is_read(i.id),
                SsaOp::WaveBallot64(_) => !finding.contains(&i.id),
                SsaOp::WaveReadFirstLane(_)
                | SsaOp::WaveBallot64Paired(..)
                | SsaOp::WavePermute { .. }
                | SsaOp::QuadSwap { .. }
                | SsaOp::QuadBroadcast { .. } => true,
                _ => false,
            };
            let request = m.is_request(i);
            if wave || (has_side_effect(&i.op) && !request) {
                return false;
            }
        }
        if inside.contains(&b)
            && b != l.header
            && matches!(block.term, Terminator::Loop { .. } | Terminator::Return)
        {
            return false;
        }
    }
    true
}

/// Has `l` run once, each lane with its own values.
fn run_once(m: &mut SsaModule, defs: &Defs, l: &Loop) {
    let on: HashMap<ValueId, ValueId> = l
        .reads
        .iter()
        .filter_map(|&(read, _)| match defs.op(m, read) {
            Some(&SsaOp::WaveShuffle { lane, .. }) => {
                defs.lowest_lane_of(m, lane).map(|on| (read, on))
            }
            _ => None,
        })
        .collect();
    let mut to: HashMap<ValueId, ValueId> = HashMap::default();
    for i in &mut m.blocks[l.header].insts {
        if let SsaOp::Phi { incoming } = &i.op
            && !i.dead
            && let Some(&(_, entry)) = incoming.iter().find(|p| p.0 != l.latch)
        {
            to.insert(i.id, entry);
            i.dead = true;
        }
    }
    m.blocks[l.header].term = Terminator::Branch(l.body);
    m.blocks[l.latch].term = Terminator::Branch(l.merge);
    let mut own = HashSet::default();
    for &b in &l.blocks {
        let old = std::mem::take(&mut m.blocks[b].insts);
        for i in old {
            let read = l.reads.iter().find(|r| r.0 == i.id && !i.dead).copied();
            m.blocks[b].insts.push(i);
            if let Some((f, t)) = read {
                let cond = on[&f];
                let picked = m.emit(b, Ty::U32, SsaOp::SelectU32 { cond, t, f });
                own.insert(picked);
                to.insert(f, picked);
            }
        }
    }
    for &b in &l.blocks {
        for i in &mut m.blocks[b].insts {
            if i.dead {
                continue;
            }
            if let SsaOp::Cmp {
                op: CmpOp::Eq,
                ty: CmpType::U32 | CmpType::I32,
                a,
                b,
            } = i.op
                && l.reads.iter().any(|r| *r == (a, b) || *r == (b, a))
            {
                i.op = SsaOp::ConstBool(true);
            }
            if let Some(slot) = i.op.slot_index() {
                m.non_uniform_values.insert(slot);
            }
            // The wave's one address before, each lane's own now.
            m.scalar_loads.remove(&i.id);
        }
    }
    for block in &mut m.blocks {
        for i in block.insts.iter_mut().filter(|i| !i.dead) {
            if own.contains(&i.id) {
                if let SsaOp::SelectU32 { cond, .. } = &mut i.op {
                    *cond = resolve(&to, *cond);
                }
                continue;
            }
            rewrite_operands(&mut i.op, &to);
        }
        if let Some(cond) = block.term.cond_mut() {
            *cond = resolve(&to, *cond);
        }
    }
    if let Some((_, back)) = &mut m.state_machine_back_edge {
        *back = resolve(&to, *back);
    }
}

/// Has a lane the ballot leaves out read its own value for each of `reads`.
fn serve_helpers(m: &mut SsaModule, reads: &[(ValueId, ValueId)]) {
    let reads: HashMap<ValueId, ValueId> = reads.iter().copied().collect();
    let defs = Defs::new(m);
    let mut to = HashMap::default();
    let mut made = HashSet::default();
    for b in 0..m.blocks.len() {
        if !m.blocks[b].insts.iter().any(|i| reads.contains_key(&i.id)) {
            continue;
        }
        let found: Vec<_> = m.blocks[b]
            .insts
            .iter()
            .filter(|i| !i.dead && reads.contains_key(&i.id))
            .filter_map(|i| match i.op {
                SsaOp::WaveShuffle { lane, .. } => defs
                    .ballot_of(m, lane)
                    .map(|mask| (i.id, mask, defs.lowest_lane_of(m, lane))),
                _ => None,
            })
            .collect();
        let old = std::mem::take(&mut m.blocks[b].insts);
        for i in old {
            let id = i.id;
            m.blocks[b].insts.push(i);
            let Some(&(_, mask, exec)) = found.iter().find(|f| f.0 == id) else {
                continue;
            };
            // (The ballot is the host wave's, so the lane is too: `LaneId64`
            // counts each half of a console wave32 program from 0.)
            let me = SsaOp::Alu {
                op: AluOp::SubgroupLane,
                args: Vec::new(),
            };
            let me = m.emit(b, Ty::U32, me);
            let half = m.emit(b, Ty::U32, SsaOp::ConstU32(32));
            let one = m.emit(b, Ty::U32, SsaOp::ConstU32(1));
            let zero = m.emit(b, Ty::U32, SsaOp::ConstU32(0));
            let low = m.emit(b, Ty::U32, SsaOp::UnpackLoU64(mask));
            let high = m.emit(b, Ty::U32, SsaOp::UnpackHiU64(mask));
            let cmp = |op, a, b| SsaOp::Cmp {
                op,
                ty: CmpType::U32,
                a,
                b,
            };
            let is_low = m.emit(b, Ty::Bool, cmp(CmpOp::Lt, me, half));
            let bits = m.emit(
                b,
                Ty::U32,
                SsaOp::SelectU32 {
                    cond: is_low,
                    t: low,
                    f: high,
                },
            );
            // (A shift takes its amount's low five bits.)
            let bits = m.emit(b, Ty::U32, SsaOp::LshrU32(bits, me));
            let bit = m.emit(b, Ty::U32, SsaOp::AndU32(bits, one));
            let mut left_out = m.emit(b, Ty::Bool, cmp(CmpOp::Eq, bit, zero));
            if let Some(exec) = exec {
                left_out = m.emit(b, Ty::Bool, SsaOp::LogicalAnd(left_out, exec));
            }
            let r = m.emit(
                b,
                Ty::U32,
                SsaOp::SelectU32 {
                    cond: left_out,
                    t: reads[&id],
                    f: id,
                },
            );
            to.insert(id, r);
            made.insert(r);
        }
    }
    for block in &mut m.blocks {
        for i in block.insts.iter_mut().filter(|i| !i.dead) {
            if !made.contains(&i.id) {
                rewrite_operands(&mut i.op, &to);
            }
        }
        if let Some(cond) = block.term.cond_mut() {
            *cond = resolve(&to, *cond);
        }
    }
}

/// A pixel wave's reduction in whole-wave mode, followed as it is lowered:
/// `v_cndmask` puts the identity in the lanes that were off, DPP steps and
/// `v_permlanex16` carry the value across the wave, `v_readlane` takes it.
///
/// On the console every lane of the wave then holds a number. The host has
/// lanes that run nothing (no pixel, or a helper): a lane read from one is
/// undefined, and a partial wave lost its result — the title's lighting left
/// the lower right triangle of its tiles dark, in waves whose first lane was
/// a helper. The `v_readlane` is therefore answered by the host's own
/// reduction of the first value over the lanes that run.
#[derive(Debug, Default)]
pub(crate) struct ReduceChain(Option<Chain>);

#[derive(Debug, Clone, Copy)]
struct Chain {
    block: usize,
    reg: u8,
    seed: ValueId,
    /// The inline constant of the lanes that were off.
    identity: i32,
    /// The register a `v_permlanex16` left the other half's value in.
    other: Option<u8>,
    op: Option<WaveReduceOp>,
    /// The two 16-lane halves have met.
    crossed: bool,
}

/// `inst` as `v[dst] = v[a] op v[b]`, for the ops that may be repeated.
fn combine(inst: &Inst) -> Option<(WaveReduceOp, u8, Operand, Operand)> {
    use WaveReduceOp as R;
    match *inst {
        Inst::VOrB32 { dst, src0, src1 } => Some((R::Or, dst, src0, src1)),
        Inst::VAndB32 { dst, src0, src1 } => Some((R::And, dst, src0, src1)),
        Inst::Valu { op, dst, src, .. } => match op {
            ValuOp::MinU32 => Some((R::MinU, dst, src[0], src[1])),
            ValuOp::MaxU32 => Some((R::MaxU, dst, src[0], src[1])),
            _ => None,
        },
        _ => None,
    }
}

impl ReduceChain {
    /// The reduction a `v_readlane` asks for: its op, the value each lane
    /// brought and the SGPR it goes to.
    pub(crate) fn answer(&self, inst: &Inst, block: usize) -> Option<(WaveReduceOp, ValueId, u8)> {
        let c = self.0.filter(|c| c.block == block && c.crossed)?;
        match *inst {
            Inst::Valu {
                op: ValuOp::ReadlaneB32,
                dst,
                src,
                ..
            } if src[0] == Operand::Vgpr(c.reg) => Some((c.op?, c.seed, dst)),
            _ => None,
        }
    }

    /// Follows `inst`, lowered in `block`; `vgpr` is what a register holds
    /// after it.
    pub(crate) fn follow(
        &mut self,
        inst: &Inst,
        block: usize,
        vgpr: impl Fn(u8) -> Option<ValueId>,
    ) {
        if matches!(inst, Inst::SWaitcnt { .. } | Inst::SNop { .. }) {
            return;
        }
        if let Inst::VCndMaskB32 {
            dst,
            src0: Operand::InlineInt(identity @ (0 | -1)),
            ..
        } = *inst
        {
            self.0 = vgpr(dst).map(|seed| Chain {
                block,
                reg: dst,
                seed,
                identity,
                other: None,
                op: None,
                crossed: false,
            });
            return;
        }
        let Some(mut c) = self.0.take().filter(|c| c.block == block) else {
            return;
        };
        let fits = |op: WaveReduceOp| {
            let identity = match op {
                WaveReduceOp::Or | WaveReduceOp::MaxU => 0,
                WaveReduceOp::And | WaveReduceOp::MinU => -1,
            };
            identity == c.identity && c.op.is_none_or(|o| o == op)
        };
        let reg = Operand::Vgpr(c.reg);
        match inst {
            Inst::LaneMod {
                m: LaneMod::Dpp8 { .. } | LaneMod::Dpp16 { .. },
                inner,
                ..
            } => {
                let Some((op, dst, a, b)) = combine(inner) else {
                    return;
                };
                if dst != c.reg || a != reg || b != reg || !fits(op) {
                    return;
                }
                c.op = Some(op);
            }
            Inst::VPermlane16 {
                dst,
                src0,
                swap_halves: true,
                ..
            } if *src0 == reg && *dst != c.reg => c.other = Some(*dst),
            _ => {
                let Some((op, dst, a, b)) = combine(inst) else {
                    return;
                };
                let Some(other) = c.other.map(Operand::Vgpr) else {
                    return;
                };
                let pair = (a == other && b == reg) || (a == reg && b == other);
                if dst != c.reg || !pair || !fits(op) {
                    return;
                }
                c.op = Some(op);
                c.crossed = true;
            }
        }
        self.0 = Some(c);
    }
}

/// See the module's text. Returns how many loops run once now.
pub fn serve_each_lane(m: &mut SsaModule) -> usize {
    if m.stage != Stage::Pixel {
        return 0;
    }
    let mut once = 0;
    loop {
        let defs = Defs::new(m);
        let Some(l) = loops(m, &defs)
            .into_iter()
            .find(|l| serves_each_lane_once(m, &defs, l))
        else {
            break;
        };
        run_once(m, &defs, &l);
        once += 1;
    }
    let defs = Defs::new(m);
    let mut left: Vec<_> = loops(m, &defs).into_iter().flat_map(|l| l.reads).collect();
    left.sort_unstable();
    left.dedup();
    if !left.is_empty() {
        serve_helpers(m, &left);
    }
    once
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::{BuildOptions, build_ssa_with};

    /// `v_readfirstlane_b32`, `v_cmp_eq_u32`, `s_and_saveexec_b64`,
    /// `v_mov_b32`, `s_xor_b64 exec`, `s_cbranch_execnz` over `v0`; `count`
    /// adds one to `s14` a turn.
    fn lane_loop(count: bool) -> SsaModule {
        use crate::rdna2::encode::*;
        let mut p = vec![
            v_mov_b32_sgpr(1, 128),
            s_mov_b32(14, 128),
            s_mov_b64(4, 126),
            0x7E18_0500, // loop: v_readfirstlane_b32 s12, v0
            if count {
                s_add_u32(14, 14, 129)
            } else {
                0xBF80_0000
            },
            0x7D84_000C, // v_cmp_eq_u32 vcc, s12, v0
            s_and_saveexec_b64(6, 106),
            v_mov_b32_sgpr(1, 12),
            s_xor_b64(126, 126, 6),
            s_cbranch_execnz(-7),
            s_mov_b64(126, 4),
            v_mov_b32_sgpr(2, 14),
        ];
        p.extend(exp_mrt0([1, if count { 2 } else { 1 }, 1, 1], true));
        p.push(s_endpgm());
        let decoded = crate::rdna2::decode_program(&p).expect("decodes");
        let wave = crate::wave::analyze_wave_liveness(&decoded);
        let opts = BuildOptions {
            stage: Stage::Pixel,
            ..Default::default()
        };
        build_ssa_with(&decoded, &wave, [1, 1, 1], &opts).expect("builds")
    }

    /// A loop over `v0` around one over `v1`, for the lanes a compare left
    /// on.
    fn nested_loops() -> SsaModule {
        use crate::rdna2::encode::*;
        let mut p = vec![
            v_mov_b32_sgpr(3, 128),
            0x7D88_0080, // v_cmp_gt_u32 vcc, 0, v0
            s_and_saveexec_b64(4, 106),
            0x7E18_0500, // v_readfirstlane_b32 s12, v0
            0x7D84_000C, // v_cmp_eq_u32 vcc, s12, v0
            s_and_saveexec_b64(6, 106),
            s_mov_b64(10, 126),
            0x7E1A_0501, // v_readfirstlane_b32 s13, v1
            0x7D84_020D, // v_cmp_eq_u32 vcc, s13, v1
            s_and_saveexec_b64(8, 106),
            v_mov_b32_sgpr(3, 12),
            v_mov_b32_sgpr(2, 13),
            s_xor_b64(126, 126, 8),
            s_cbranch_execnz(-7),
            s_xor_b64(126, 6, 10),
            s_cbranch_execnz(-13),
            s_mov_b64(126, 4),
        ];
        p.extend(exp_mrt0([3, 2, 3, 3], true));
        p.push(s_endpgm());
        let decoded = crate::rdna2::decode_program(&p).expect("decodes");
        let wave = crate::wave::analyze_wave_liveness(&decoded);
        let opts = BuildOptions {
            stage: Stage::Pixel,
            ..Default::default()
        };
        build_ssa_with(&decoded, &wave, [1, 1, 1], &opts).expect("builds")
    }

    /// The inner one first. A lane the compare turned off keeps the first
    /// lane's values, not its own.
    #[test]
    fn nested_loops_both_run_once() {
        let mut m = nested_loops();
        crate::simplify::simplify(&mut m);
        assert_eq!(loops_left(&m), 2);
        assert_eq!(serve_each_lane(&mut m), 2);
        assert_eq!(loops_left(&m), 0);
        let defs = Defs::new(&m);
        assert_eq!(defs.reads_of_lanes_off(&m).len(), 2);
    }

    fn live(m: &SsaModule, f: impl Fn(&SsaOp) -> bool) -> usize {
        let all = m.blocks.iter().flat_map(|b| &b.insts);
        all.filter(|i| !i.dead && f(&i.op)).count()
    }

    fn loops_left(m: &SsaModule) -> usize {
        let is_loop = |t: &Terminator| matches!(t, Terminator::Loop { .. });
        m.blocks.iter().filter(|b| is_loop(&b.term)).count()
    }

    #[test]
    fn a_loop_that_serves_each_lane_runs_once() {
        let mut m = lane_loop(false);
        crate::simplify::simplify(&mut m);
        assert_eq!(loops_left(&m), 1);
        assert_eq!(serve_each_lane(&mut m), 1);
        crate::opt::optimize(&mut m);
        assert_eq!(loops_left(&m), 0);
        assert_eq!(live(&m, |o| matches!(o, SsaOp::WaveShuffle { .. })), 0);
    }

    /// What a turn counts would come out otherwise: the loop stays, and a
    /// lane outside the ballot reads its own value.
    #[test]
    fn a_loop_that_counts_its_turns_stays_and_serves_helpers() {
        let mut m = lane_loop(true);
        crate::simplify::simplify(&mut m);
        assert_eq!(serve_each_lane(&mut m), 0);
        assert_eq!(loops_left(&m), 1);
        let asks = |o: &SsaOp| {
            matches!(
                o,
                SsaOp::Alu {
                    op: AluOp::SubgroupLane,
                    ..
                }
            )
        };
        assert_eq!(live(&m, asks), 1);
    }

    /// Requests for descriptors leave a pixel shader its early depth test, a
    /// write of the title's does not.
    #[test]
    fn requests_keep_the_early_depth_test() {
        let early = |request: bool| {
            let mut m = lane_loop(false);
            let first = m.next_id;
            let val = m.emit(0, Ty::U32, SsaOp::ConstU32(1));
            let addr = m.emit(0, Ty::U64, SsaOp::PackU64 { lo: val, hi: val });
            let write = SsaOp::BdaStore {
                addr,
                byte_offset: 0,
                values: vec![val],
            };
            m.emit(0, Ty::U32, write);
            if request {
                m.request_ops.push(first..m.next_id);
            }
            crate::spirv::only_requests_write(&m)
        };
        assert!(early(true));
        assert!(!early(false));
        assert!(!crate::spirv::only_requests_write(&lane_loop(false)));
    }

    #[test]
    fn other_stages_have_no_helper_lanes() {
        let mut m = lane_loop(false);
        m.stage = Stage::Vertex;
        let before = live(&m, |_| true);
        assert_eq!(serve_each_lane(&mut m), 0);
        assert_eq!(live(&m, |_| true), before);
    }
}
