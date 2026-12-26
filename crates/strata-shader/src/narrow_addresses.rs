//! Tables the title names by 32 bits, where that shows only once merges are
//! gone.
//!
//! The title's shaders take 32-bit pointers and put a 0 above them; the high
//! half its memory really has comes in s31 ([`crate::ssa`] fills it in at each
//! `s_load`). A register read after a loop or a branch is a merge while the
//! program is built, though, so a 0 set before it is not seen there: such a
//! load read the lowest 4 GiB, where the title has nothing. (The pass that
//! works out the sun's colour read its second table that way: whatever came
//! back decided whether there was a sun, runs G318 and G319.)

use crate::fast_hash::{HashMap, HashSet};
use crate::opt::for_each_operand;
use crate::ssa::{SsaInst, SsaModule, SsaOp, Ty, ValueId};

/// Gives scalar loads from addresses with nothing above 32 bits the high half
/// in s31. Returns how many addresses changed.
pub(crate) fn complete(m: &mut SsaModule) -> usize {
    let ops: HashMap<ValueId, &SsaOp> = m
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| !i.dead)
        .map(|i| (i.id, &i.op))
        .collect();
    let zero = |v: &ValueId| matches!(ops.get(v), Some(SsaOp::ConstU32(0)));
    let mut wrong: HashSet<ValueId> = HashSet::default();
    for i in m.blocks.iter().flat_map(|b| &b.insts).filter(|i| !i.dead) {
        let SsaOp::BdaLoad { addr, .. } = i.op else {
            continue;
        };
        if !m.scalar.loads.contains(&i.id) {
            continue;
        }
        // What the address is a sum of, the base first.
        let (mut parts, mut todo) = (Vec::new(), vec![addr]);
        while let Some(v) = todo.pop() {
            match ops.get(&v) {
                Some(SsaOp::AddU64(a, b)) => todo.extend([*b, *a]),
                _ => parts.push(v),
            }
        }
        let low = |v: &ValueId| match ops.get(v) {
            Some(SsaOp::PackU64 { lo, hi }) if zero(hi) => Some(*lo),
            _ => None,
        };
        if parts.iter().any(|v| low(v).is_none()) {
            continue;
        }
        // An address in the program's own code is an offset there.
        if parts
            .iter()
            .any(|v| m.from_code.contains(v) || low(v).is_some_and(|l| m.from_code.contains(&l)))
        {
            continue;
        }
        let base = parts
            .iter()
            .find(|v| low(v).is_some_and(|l| !matches!(ops.get(&l), Some(SsaOp::ConstU32(_)))));
        wrong.extend(base);
    }
    // A number that is no address too stays as it is.
    for i in m.blocks.iter().flat_map(|b| &b.insts).filter(|i| !i.dead) {
        if !matches!(i.op, SsaOp::AddU64(..) | SsaOp::BdaLoad { .. }) {
            for_each_operand(&i.op, |v| {
                wrong.remove(&v);
            });
        }
    }
    if wrong.is_empty() {
        return 0;
    }
    let high = ValueId(m.next_id);
    m.next_id += 1;
    m.blocks[0].insts.insert(
        0,
        SsaInst {
            id: high,
            ty: Ty::U32,
            op: SsaOp::PushConstSgpr(31),
            dead: false,
        },
    );
    for i in m.blocks.iter_mut().flat_map(|b| &mut b.insts) {
        if wrong.contains(&i.id)
            && let SsaOp::PackU64 { hi, .. } = &mut i.op
        {
            *hi = high;
        }
    }
    wrong.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(m: &mut SsaModule, addr: ValueId) -> ValueId {
        let op = SsaOp::BdaLoad {
            addr,
            byte_offset: 0,
            count: 1,
        };
        let id = m.emit(0, Ty::U32, op);
        m.scalar.loads.insert(id);
        id
    }

    fn high_of(m: &SsaModule, pack: ValueId) -> &SsaOp {
        let find = |v| &m.blocks[0].insts.iter().find(|i| i.id == v).unwrap().op;
        let SsaOp::PackU64 { hi, .. } = find(pack) else {
            panic!("no address");
        };
        find(*hi)
    }

    #[test]
    fn a_table_named_by_32_bits_gets_its_high_half() {
        let mut m = SsaModule::new([1, 1, 1]);
        let lo = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(4));
        let index = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(6));
        let zero = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let given = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(5));
        let table = m.emit(0, Ty::U64, SsaOp::PackU64 { lo, hi: zero });
        let step = m.emit(
            0,
            Ty::U64,
            SsaOp::PackU64 {
                lo: index,
                hi: zero,
            },
        );
        let at = m.emit(0, Ty::U64, SsaOp::AddU64(table, step));
        load(&mut m, at);
        let whole = m.emit(0, Ty::U64, SsaOp::PackU64 { lo, hi: given });
        let at = m.emit(0, Ty::U64, SsaOp::AddU64(whole, step));
        load(&mut m, at);
        assert_eq!(complete(&mut m), 1);
        assert!(matches!(high_of(&m, table), SsaOp::PushConstSgpr(31)));
        assert!(matches!(high_of(&m, step), SsaOp::ConstU32(0)));
        assert!(matches!(high_of(&m, whole), SsaOp::PushConstSgpr(5)));
        assert_eq!(complete(&mut m), 0);
    }

    #[test]
    fn an_offset_in_the_programs_code_stays_one() {
        let mut m = SsaModule::new([1, 1, 1]);
        let lo = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(4));
        m.from_code.insert(lo);
        let zero = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let at = m.emit(0, Ty::U64, SsaOp::PackU64 { lo, hi: zero });
        load(&mut m, at);
        assert_eq!(complete(&mut m), 0);
    }
}
