//! Loops whose trip count the program fixes ([`constant_trip`]): exempt from the loop watchdog
//! (`crate::spirv`), which is there for loops whose end comes from data. The watchdog cut the
//! environment BRDF table's samples short: it kept 4 of its 1,024 samples a texel, and every
//! surface lit through that table got 1/256 of its ambient light.

use crate::fast_hash::{HashMap, HashSet};
use crate::rdna2::{CmpOp, CmpType};
use crate::ssa::{SsaModule, SsaOp, Terminator, ValueId};

/// The most iterations a loop of constant trip count runs uncapped; one
/// that runs longer keeps the watchdog.
const TRIP_CEILING: u32 = 1 << 16;

/// What each value is, and the block it is in.
type Defs<'m> = HashMap<ValueId, (usize, &'m SsaOp)>;

/// The blocks whose [`Terminator::BackEdge`] closes a loop of constant trip
/// count.
pub(crate) fn counted_back_edges(m: &SsaModule) -> HashSet<usize> {
    let mut out = HashSet::default();
    let state_machine = m.state_machine_back_edge.map(|(latch, _)| latch);
    let latches: Vec<(usize, ValueId, usize)> = m
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(b, block)| match block.term {
            Terminator::BackEdge {
                cond: Some(cond),
                header,
                ..
            } if state_machine != Some(b) => Some((b, cond, header)),
            _ => None,
        })
        .collect();
    if latches.is_empty() {
        return out;
    }
    let mut defs: Defs = HashMap::default();
    for (b, block) in m.blocks.iter().enumerate() {
        for i in &block.insts {
            defs.insert(i.id, (b, &i.op));
        }
    }
    for (latch, cond, header) in latches {
        if constant_trip(m, &defs, header, latch, cond, true).is_some() {
            out.insert(latch);
        }
    }
    out
}

/// The iterations the loop of `header` runs, per entry, where `cond` equal
/// to `stay` is needed to go round again and the program fixes how often
/// that can be: a compare of a counter with a constant, the counter a phi of
/// `header` that enters as one constant and comes back as itself plus
/// constants.
fn constant_trip(
    m: &SsaModule,
    defs: &Defs,
    header: usize,
    latch: usize,
    cond: ValueId,
    stay: bool,
) -> Option<u32> {
    let mut cond = cond;
    let mut stay = stay;
    loop {
        match defs.get(&cond)?.1 {
            SsaOp::LogicalNot(v) => {
                cond = *v;
                stay = !stay;
            }
            // Both have to hold to go round: either one's count bounds it.
            SsaOp::LogicalAnd(a, b) if stay => {
                return constant_trip(m, defs, header, latch, *a, true)
                    .or_else(|| constant_trip(m, defs, header, latch, *b, true));
            }
            SsaOp::LogicalOr(a, b) if !stay => {
                return constant_trip(m, defs, header, latch, *a, false)
                    .or_else(|| constant_trip(m, defs, header, latch, *b, false));
            }
            SsaOp::Cmp { op, ty, a, b } => {
                return counted(m, defs, header, latch, (*op, *ty, *a, *b), stay);
            }
            _ => return None,
        }
    }
}

fn counted(
    m: &SsaModule,
    defs: &Defs,
    header: usize,
    latch: usize,
    (op, ty, a, b): (CmpOp, CmpType, ValueId, ValueId),
    stay: bool,
) -> Option<u32> {
    if !matches!(ty, CmpType::U32 | CmpType::I32) {
        return None;
    }
    let constant = |v: ValueId| m.const_u32.get(&v).copied();
    let (counter, bound, counter_first) = match (constant(a), constant(b)) {
        (None, Some(k)) => (a, k, true),
        (Some(k), None) => (b, k, false),
        _ => return None,
    };
    let test = |x: u32| -> Option<bool> {
        let (l, r) = if counter_first {
            (x, bound)
        } else {
            (bound, x)
        };
        let order = if ty == CmpType::I32 {
            (l as i32).cmp(&(r as i32))
        } else {
            l.cmp(&r)
        };
        Some(match op {
            CmpOp::Eq => order.is_eq(),
            CmpOp::Ne => order.is_ne(),
            CmpOp::Lt => order.is_lt(),
            CmpOp::Le => order.is_le(),
            CmpOp::Gt => order.is_gt(),
            CmpOp::Ge => order.is_ge(),
            _ => return None,
        })
    };
    let (phi, tested) = offset(m, defs, counter)?;
    let (at, SsaOp::Phi { incoming }) = defs.get(&phi)? else {
        return None;
    };
    if *at != header {
        return None;
    }
    let (mut start, mut step) = (None, None);
    for &(from, v) in incoming {
        if from == latch {
            let (base, k) = offset(m, defs, v)?;
            if base != phi || k == 0 {
                return None;
            }
            step = Some(k);
        } else {
            let k = constant(v)?;
            if start.is_some_and(|s| s != k) {
                return None;
            }
            start = Some(k);
        }
    }
    let (mut x, step) = (start?, step?);
    for n in 1..=TRIP_CEILING {
        if test(x.wrapping_add(tested))? != stay {
            return Some(n);
        }
        x = x.wrapping_add(step);
    }
    None
}

/// `v` as a phi plus a constant, through adds and subtracts of constants.
fn offset(m: &SsaModule, defs: &Defs, v: ValueId) -> Option<(ValueId, u32)> {
    let (mut v, mut sum) = (v, 0u32);
    // (a loop's counter is stepped once a copy of an unrolled body)
    for _ in 0..256 {
        let constant = |v: ValueId| m.const_u32.get(&v).copied();
        let (from, k) = match defs.get(&v)?.1 {
            SsaOp::Phi { .. } => return Some((v, sum)),
            SsaOp::AddU32(a, b) => match (constant(*a), constant(*b)) {
                (None, Some(k)) => (*a, k),
                (Some(k), None) => (*b, k),
                _ => return None,
            },
            SsaOp::SubU32(a, b) => (*a, constant(*b)?.wrapping_neg()),
            _ => return None,
        };
        sum = sum.wrapping_add(k);
        v = from;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::{SsaBlock, Ty};

    /// `for (i = 0; ; ) { i += 1; i += 3; if (!(i == bound)) continue; break; }`
    /// with a constant bound, or one read from user data.
    fn unrolled(bound: Option<u32>) -> SsaModule {
        let mut m = SsaModule::new([1, 1, 1]);
        let block = |id, term| SsaBlock {
            id,
            insts: Vec::new(),
            term,
        };
        m.blocks = vec![
            block(0, Terminator::Branch(1)),
            block(
                1,
                Terminator::Loop {
                    cond: None,
                    body: 2,
                    merge: 3,
                    continue_block: 2,
                },
            ),
            block(2, Terminator::Return),
            block(3, Terminator::Return),
        ];
        let zero = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let one = m.emit(0, Ty::U32, SsaOp::ConstU32(1));
        let three = m.emit(0, Ty::U32, SsaOp::ConstU32(3));
        let end = match bound {
            Some(k) => m.emit(0, Ty::U32, SsaOp::ConstU32(k)),
            None => m.emit(0, Ty::U32, SsaOp::PushConstSgpr(4)),
        };
        let i = m.emit(
            1,
            Ty::U32,
            SsaOp::Phi {
                incoming: vec![(0, zero)],
            },
        );
        let a = m.emit(2, Ty::U32, SsaOp::AddU32(i, one));
        let b = m.emit(2, Ty::U32, SsaOp::AddU32(three, a));
        let done = m.emit(
            2,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Eq,
                ty: CmpType::U32,
                a: b,
                b: end,
            },
        );
        let again = m.emit(2, Ty::Bool, SsaOp::LogicalNot(done));
        if let SsaOp::Phi { incoming } = &mut m.blocks[1].insts[0].op {
            incoming.push((2, b));
        }
        m.blocks[2].term = Terminator::BackEdge {
            cond: Some(again),
            header: 1,
            exit: 3,
        };
        m
    }

    #[test]
    fn a_loop_that_counts_to_a_constant_is_exempt_from_the_watchdog() {
        assert!(counted_back_edges(&unrolled(Some(1024))).contains(&2));
        // Never hits its bound (steps over it), or takes too long to.
        assert!(counted_back_edges(&unrolled(Some(1023))).is_empty());
        assert!(counted_back_edges(&unrolled(Some(1 << 20))).is_empty());
        // The bound is data.
        assert!(counted_back_edges(&unrolled(None)).is_empty());
    }
}
