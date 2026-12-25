//! Integer and boolean simplification over the whole program.
//!
//! The local pass in [`crate::opt`] folds within a block, where constants
//! merged into the entry block are out of its sight. Lowering leaves many:
//! an absent offset is `x + 0`, a range test of offset 0 is `0 < n`, a mask
//! known to be full is `m || true`, and joins of equal values are phis.
//! Only identities that hold bit for bit are used, none on floats.

use crate::fast_hash::HashMap;

use crate::opt::{resolve, rewrite_operands};
use crate::rdna2::{CmpOp, CmpType};
use crate::ssa::{SsaModule, SsaOp, ValueId};

/// Walks until nothing changes; a loop's phi can need another.
const MAX_WALKS: usize = 4;

#[derive(Clone, Copy, PartialEq)]
enum Const {
    U32(u32),
    Bool(bool),
}

enum Simple {
    Same(ValueId),
    Is(Const),
    Not(ValueId),
}

struct Known {
    consts: HashMap<ValueId, Const>,
    nots: HashMap<ValueId, ValueId>,
    /// What each bit cast between integer and float casts.
    casts: HashMap<ValueId, ValueId>,
}

impl Known {
    fn u(&self, v: ValueId) -> Option<u32> {
        match self.consts.get(&v) {
            Some(&Const::U32(k)) => Some(k),
            _ => None,
        }
    }

    fn b(&self, v: ValueId) -> Option<bool> {
        match self.consts.get(&v) {
            Some(&Const::Bool(k)) => Some(k),
            _ => None,
        }
    }

    fn opposite(&self, a: ValueId, b: ValueId) -> bool {
        self.nots.get(&a) == Some(&b) || self.nots.get(&b) == Some(&a)
    }

    fn compare(&self, op: CmpOp, ty: CmpType, a: ValueId, b: ValueId) -> Option<bool> {
        use CmpOp::{Eq, Ge, Gt, Le, Lt, Ne};
        if !matches!(ty, CmpType::U32 | CmpType::I32) {
            return None;
        }
        if a == b {
            return match op {
                Eq | Le | Ge => Some(true),
                Ne | Lt | Gt => Some(false),
                _ => None,
            };
        }
        let (x, y) = (self.u(a), self.u(b));
        if ty == CmpType::U32 {
            match (op, x, y) {
                (Lt, _, Some(0)) | (Gt, Some(0), _) => return Some(false),
                (Ge, _, Some(0)) | (Le, Some(0), _) => return Some(true),
                _ => {}
            }
        }
        let (x, y) = (x?, y?);
        let order = if ty == CmpType::U32 {
            x.cmp(&y)
        } else {
            (x as i32).cmp(&(y as i32))
        };
        match op {
            Eq => Some(order.is_eq()),
            Ne => Some(order.is_ne()),
            Lt => Some(order.is_lt()),
            Le => Some(order.is_le()),
            Gt => Some(order.is_gt()),
            Ge => Some(order.is_ge()),
            _ => None,
        }
    }

    fn simplify(&self, id: ValueId, op: &SsaOp) -> Option<Simple> {
        use Simple::{Is, Not, Same};
        let k = |v: u32| Some(Is(Const::U32(v)));
        let t = |v: bool| Some(Is(Const::Bool(v)));
        match *op {
            SsaOp::AddU32(a, b) => match (self.u(a), self.u(b)) {
                (Some(x), Some(y)) => k(x.wrapping_add(y)),
                (Some(0), _) => Some(Same(b)),
                (_, Some(0)) => Some(Same(a)),
                _ => None,
            },
            SsaOp::SubU32(a, b) => match (self.u(a), self.u(b)) {
                (Some(x), Some(y)) => k(x.wrapping_sub(y)),
                (_, Some(0)) => Some(Same(a)),
                _ if a == b => k(0),
                _ => None,
            },
            SsaOp::MulU32(a, b) => match (self.u(a), self.u(b)) {
                (Some(x), Some(y)) => k(x.wrapping_mul(y)),
                (Some(0), _) | (_, Some(0)) => k(0),
                (Some(1), _) => Some(Same(b)),
                (_, Some(1)) => Some(Same(a)),
                _ => None,
            },
            SsaOp::AndU32(a, b) => match (self.u(a), self.u(b)) {
                (Some(x), Some(y)) => k(x & y),
                (Some(0), _) | (_, Some(0)) => k(0),
                (Some(u32::MAX), _) => Some(Same(b)),
                (_, Some(u32::MAX)) => Some(Same(a)),
                _ if a == b => Some(Same(a)),
                _ => None,
            },
            SsaOp::OrU32(a, b) => match (self.u(a), self.u(b)) {
                (Some(x), Some(y)) => k(x | y),
                (Some(0), _) => Some(Same(b)),
                (_, Some(0)) => Some(Same(a)),
                (Some(u32::MAX), _) | (_, Some(u32::MAX)) => k(u32::MAX),
                _ if a == b => Some(Same(a)),
                _ => None,
            },
            SsaOp::XorU32(a, b) => match (self.u(a), self.u(b)) {
                (Some(x), Some(y)) => k(x ^ y),
                (Some(0), _) => Some(Same(b)),
                (_, Some(0)) => Some(Same(a)),
                _ if a == b => k(0),
                _ => None,
            },
            SsaOp::ShlU32(a, b) => match (self.u(a), self.u(b)) {
                (Some(x), Some(y)) if y < 32 => k(x << y),
                (_, Some(0)) => Some(Same(a)),
                _ => None,
            },
            SsaOp::LshrU32(a, b) => match (self.u(a), self.u(b)) {
                (Some(x), Some(y)) if y < 32 => k(x >> y),
                (_, Some(0)) => Some(Same(a)),
                _ => None,
            },
            SsaOp::SelectU32 { cond, t, f } => match self.b(cond) {
                Some(true) => Some(Same(t)),
                Some(false) => Some(Same(f)),
                None if t == f => Some(Same(t)),
                None => None,
            },
            SsaOp::LogicalAnd(a, b) => match (self.b(a), self.b(b)) {
                (Some(false), _) | (_, Some(false)) => t(false),
                (Some(true), _) => Some(Same(b)),
                (_, Some(true)) => Some(Same(a)),
                _ if a == b => Some(Same(a)),
                _ if self.opposite(a, b) => t(false),
                _ => None,
            },
            SsaOp::LogicalOr(a, b) => match (self.b(a), self.b(b)) {
                (Some(true), _) | (_, Some(true)) => t(true),
                (Some(false), _) => Some(Same(b)),
                (_, Some(false)) => Some(Same(a)),
                _ if a == b => Some(Same(a)),
                _ if self.opposite(a, b) => t(true),
                _ => None,
            },
            SsaOp::LogicalXor(a, b) => match (self.b(a), self.b(b)) {
                (Some(x), Some(y)) => t(x != y),
                (Some(false), _) => Some(Same(b)),
                (_, Some(false)) => Some(Same(a)),
                (Some(true), _) => Some(Not(b)),
                (_, Some(true)) => Some(Not(a)),
                _ if a == b => t(false),
                _ => None,
            },
            SsaOp::LogicalNot(a) => match (self.b(a), self.nots.get(&a)) {
                (Some(x), _) => t(!x),
                (None, Some(&inner)) => Some(Same(inner)),
                _ => None,
            },
            // Two casts are the value: there and back again.
            SsaOp::BitcastU32ToF32(a) | SsaOp::BitcastF32ToU32(a) => {
                self.casts.get(&a).map(|&v| Same(v))
            }
            SsaOp::Cmp { op, ty, a, b } => self.compare(op, ty, a, b).and_then(t),
            SsaOp::Phi { ref incoming } => {
                // The one value it can have, besides itself.
                let mut other = incoming.iter().map(|&(_, v)| v).filter(|&v| v != id);
                let first = other.next()?;
                if other.clone().all(|v| v == first) {
                    return Some(Same(first));
                }
                let c = *self.consts.get(&first)?;
                other
                    .all(|v| self.consts.get(&v) == Some(&c))
                    .then_some(Is(c))
            }
            _ => None,
        }
    }
}

/// Reachable blocks, each before the blocks it dominates.
pub(crate) fn reverse_post_order(module: &SsaModule) -> Vec<usize> {
    let succs: Vec<Vec<usize>> = module.blocks.iter().map(|b| b.term.successors()).collect();
    let mut seen = vec![false; succs.len()];
    let mut post = Vec::with_capacity(succs.len());
    let mut stack = vec![(0, 0)];
    seen[0] = true;
    while let Some((b, i)) = stack.pop() {
        if let Some(&next) = succs[b].get(i) {
            stack.push((b, i + 1));
            if !std::mem::replace(&mut seen[next], true) {
                stack.push((next, 0));
            }
        } else {
            post.push(b);
        }
    }
    post.reverse();
    post
}

/// One of each pure operation: a later equal one reads the first where that
/// comes before it on every way there. Returns how many went.
pub fn share_equal_values(module: &mut SsaModule) -> usize {
    let idom = crate::opt::immediate_dominators(module);
    let order = reverse_post_order(module);
    let mut first: HashMap<(crate::ssa::Ty, SsaOp), Vec<(usize, ValueId)>> = HashMap::default();
    let mut repl: HashMap<ValueId, ValueId> = HashMap::default();
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        match idom[b] {
            Some(up) => b = up,
            None => return false,
        }
    };
    for &b in &order {
        for i in module.blocks[b].insts.iter_mut().filter(|i| !i.dead) {
            rewrite_operands(&mut i.op, &repl);
            if !crate::opt::is_pure(&i.op) {
                continue;
            }
            let made = first.entry((i.ty, i.op.clone())).or_default();
            if let Some(&(_, v)) = made.iter().find(|&&(at, _)| dominates(at, b)) {
                // Marked values are read lane by lane: an equal one too.
                if module.non_uniform_values.contains(&i.id) {
                    module.non_uniform_values.insert(v);
                }
                i.dead = true;
                repl.insert(i.id, v);
            } else {
                made.push((b, i.id));
            }
        }
    }
    // Phis read values made after them, and blocks nothing reaches any.
    for block in &mut module.blocks {
        for i in block.insts.iter_mut().filter(|i| !i.dead) {
            rewrite_operands(&mut i.op, &repl);
        }
        if let Some(c) = block.term.cond_mut() {
            *c = resolve(&repl, *c);
        }
    }
    if let Some((_, v)) = &mut module.state_machine_back_edge {
        *v = resolve(&repl, *v);
    }
    repl.len()
}

/// Simplifies `module` in place; returns how many instructions went or
/// became constants.
pub fn simplify(module: &mut SsaModule) -> usize {
    if module.blocks.is_empty() {
        return 0;
    }
    let order = reverse_post_order(module);
    let mut known = Known {
        consts: HashMap::default(),
        nots: HashMap::default(),
        casts: HashMap::default(),
    };
    for i in module
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| !i.dead)
    {
        match i.op {
            SsaOp::ConstU32(v) => drop(known.consts.insert(i.id, Const::U32(v))),
            SsaOp::ConstBool(v) => drop(known.consts.insert(i.id, Const::Bool(v))),
            _ => {}
        }
    }
    let mut repl: HashMap<ValueId, ValueId> = HashMap::default();
    let mut total = 0;
    for _ in 0..MAX_WALKS {
        let mut changed = 0;
        for &bi in &order {
            for i in 0..module.blocks[bi].insts.len() {
                let inst = &mut module.blocks[bi].insts[i];
                if inst.dead {
                    continue;
                }
                rewrite_operands(&mut inst.op, &repl);
                let id = inst.id;
                match known.simplify(id, &inst.op) {
                    Some(Simple::Same(v)) => {
                        inst.dead = true;
                        repl.insert(id, v);
                        if module.non_uniform_values.contains(&id) {
                            module.non_uniform_values.insert(v);
                        }
                        changed += 1;
                    }
                    // A constant phi stays: a constant may not come before
                    // the block's other phis. What reads it folds all the same.
                    Some(Simple::Is(c)) => {
                        let new = known.consts.insert(id, c).is_none();
                        if !matches!(inst.op, SsaOp::Phi { .. }) {
                            inst.op = match c {
                                Const::U32(v) => SsaOp::ConstU32(v),
                                Const::Bool(v) => SsaOp::ConstBool(v),
                            };
                        }
                        changed += usize::from(new);
                    }
                    Some(Simple::Not(v)) => {
                        inst.op = SsaOp::LogicalNot(v);
                        known.nots.insert(id, v);
                        changed += 1;
                    }
                    None => match inst.op {
                        SsaOp::LogicalNot(v) => drop(known.nots.insert(id, v)),
                        SsaOp::BitcastU32ToF32(v) | SsaOp::BitcastF32ToU32(v) => {
                            known.casts.insert(id, v);
                        }
                        _ => {}
                    },
                }
            }
            if let Some(c) = module.blocks[bi].term.cond_mut() {
                *c = resolve(&repl, *c);
            }
        }
        if let Some((_, v)) = &mut module.state_machine_back_edge {
            *v = resolve(&repl, *v);
        }
        total += changed;
        if changed == 0 {
            break;
        }
    }
    // Phis read values made after them.
    for block in &mut module.blocks {
        for i in block.insts.iter_mut().filter(|i| !i.dead) {
            rewrite_operands(&mut i.op, &repl);
        }
        if let Some(c) = block.term.cond_mut() {
            *c = resolve(&repl, *c);
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::Ty;

    #[test]
    fn folds_across_blocks_and_keeps_what_is_not_known() {
        let mut m = SsaModule::new([1, 1, 1]);
        let zero = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let yes = m.emit(0, Ty::Bool, SsaOp::ConstBool(true));
        let x = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
        let next = m.new_block();
        m.blocks[0].term = crate::ssa::Terminator::Branch(next);
        let sum = m.emit(next, Ty::U32, SsaOp::AddU32(x, zero));
        let cmp = |op, a, b| SsaOp::Cmp {
            op,
            ty: CmpType::U32,
            a,
            b,
        };
        let below = m.emit(next, Ty::Bool, cmp(CmpOp::Lt, sum, zero));
        let any = m.emit(next, Ty::Bool, SsaOp::LogicalOr(below, yes));
        let equal = m.emit(next, Ty::Bool, cmp(CmpOp::Eq, x, zero));
        let both = m.emit(next, Ty::Bool, SsaOp::LogicalAnd(any, equal));
        let (t, f) = (sum, zero);
        let picked = m.emit(next, Ty::U32, SsaOp::SelectU32 { cond: both, t, f });
        let at = SsaOp::LdsStoreU32 {
            byte_addr: zero,
            val: picked,
        };
        m.emit(next, Ty::U32, at);
        assert_eq!(simplify(&mut m), 4);
        let select = m.blocks[next].insts.iter().find(|i| i.id == picked);
        let want = SsaOp::SelectU32 {
            cond: equal,
            t: x,
            f: zero,
        };
        assert_eq!(select.map(|i| &i.op), Some(&want));
    }
}
