//! Which numbers of a dispatch's own constants pick a V# from a table.
//!
//! The console's passes over one object keep its descriptor indices in their
//! constants and load the V#s with them:
//!
//! ```text
//! s_buffer_load_dwordx2 s[32:33], s[16:19], 64   ; the object's vertex buffer
//! s_lshl_b32            s9, s32, 5
//! s_load_dwordx4        s[12:15], s[6:7], s9
//! buffer_load_dword     v4, v3, s[12:15], 0 offen
//! ```
//!
//! [`trace_indexed`] writes the offset (`s9`) as an [`Expr`] over constant
//! buffers and user SGPRs, which the host can work out before the dispatch.
//! It is for what the GPU *reads* (`strata_gpu::card_home` moves what is read
//! most): every value a branch may leave is given, so some may not be the one
//! the shader takes. What a shader stores to is not to be told from it.

use std::sync::Arc;

use crate::alu::SaluOp;
use crate::fast_hash::HashMap;
use crate::rdna2::{DecodedInst, Inst, Operand};
use crate::resource::{DescriptorUse, Origin, ResourceKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Shl,
    Shr,
    /// `s_bfe_u32`: the second word gives the place and the width.
    Bfe,
}

/// A 32-bit number known before the dispatch.
#[derive(Debug, PartialEq, Eq)]
pub enum Expr {
    Const(u32),
    User(u8),
    /// The dword at `offset + plus` of a buffer.
    Dword {
        buffer: Buffer,
        offset: i32,
        plus: Option<Arc<Expr>>,
    },
    Op(Op, Arc<Expr>, Arc<Expr>),
}

/// A V# the host can find.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Buffer {
    At(Origin),
    Indexed(Indexed),
}

/// A V# in a table: `table + offset + index`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Indexed {
    pub table: Origin,
    pub offset: i32,
    pub index: Arc<Expr>,
}

/// More values than branches leave in a register worth following.
const MOST: usize = 4;
/// How deep an expression may get: a loop's counter would grow for ever.
const DEEPEST: u32 = 12;

impl Expr {
    fn depth(&self) -> u32 {
        1 + match self {
            Expr::Const(_) | Expr::User(_) => 0,
            Expr::Dword { buffer, plus, .. } => {
                let b = match buffer {
                    Buffer::At(_) => 0,
                    Buffer::Indexed(i) => i.index.depth(),
                };
                b.max(plus.as_ref().map_or(0, |p| p.depth()))
            }
            Expr::Op(_, a, b) => a.depth().max(b.depth()),
        }
    }

    /// Its value; `dword` reads one from a buffer at a byte offset.
    pub fn value(
        &self,
        sgprs: &[u32; 32],
        dword: &mut impl FnMut(&Buffer, u32) -> Option<u32>,
    ) -> Option<u32> {
        Some(match self {
            Expr::Const(c) => *c,
            Expr::User(n) => *sgprs.get(usize::from(*n))?,
            Expr::Dword {
                buffer,
                offset,
                plus,
            } => {
                let plus = match plus {
                    Some(p) => p.value(sgprs, dword)?,
                    None => 0,
                };
                // (The address of a scalar load is a dword's.)
                dword(buffer, plus.wrapping_add(*offset as u32) & !3)?
            }
            Expr::Op(op, a, b) => fold(*op, a.value(sgprs, dword)?, b.value(sgprs, dword)?),
        })
    }
}

fn fold(op: Op, a: u32, b: u32) -> u32 {
    match op {
        Op::Add => a.wrapping_add(b),
        Op::Sub => a.wrapping_sub(b),
        Op::Mul => a.wrapping_mul(b),
        Op::And => a & b,
        Op::Or => a | b,
        Op::Shl => a << (b & 31),
        Op::Shr => a >> (b & 31),
        Op::Bfe => {
            let width = (b >> 16) & 0x7f;
            let v = a >> (b & 31);
            if width >= 32 {
                v
            } else {
                v & ((1 << width) - 1)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Value {
    Num(Arc<Expr>),
    /// Dword `k` of what an `s_load` at an index of its own brought.
    Word {
        load: usize,
        k: u8,
        index: Arc<Expr>,
    },
}

/// The registers whose every possible value is known.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct State(HashMap<u8, Vec<Value>>);

impl State {
    fn meet(&mut self, other: &Self) -> bool {
        let mut lost = false;
        self.0.retain(|r, have| {
            let Some(o) = other.0.get(r) else {
                lost = true;
                return false;
            };
            for v in o {
                if !have.contains(v) {
                    have.push(v.clone());
                    lost = true;
                }
            }
            have.len() <= MOST
        });
        lost
    }

    fn numbers(&self, o: &Operand) -> Option<Vec<Arc<Expr>>> {
        let c = match o {
            Operand::Sgpr(r) => {
                return self
                    .0
                    .get(r)?
                    .iter()
                    .map(|v| match v {
                        Value::Num(e) => Some(e.clone()),
                        Value::Word { .. } => None,
                    })
                    .collect();
            }
            Operand::InlineInt(i) => *i as u32,
            Operand::Literal(v) | Operand::InlineFloat(v) => *v,
            _ => return None,
        };
        Some(vec![Arc::new(Expr::Const(c))])
    }

    fn set(&mut self, r: u8, values: Option<Vec<Value>>) {
        match values {
            Some(v) if !v.is_empty() && v.len() <= MOST => {
                self.0.insert(r, v);
            }
            _ => {
                self.0.remove(&r);
            }
        }
    }

    fn drop_range(&mut self, d: u8, n: u8) {
        for r in d..d.saturating_add(n) {
            self.0.remove(&r);
        }
    }

    fn op(&mut self, op: Op, dst: u8, a: &Operand, b: &Operand) {
        let v = self
            .numbers(a)
            .zip(self.numbers(b))
            .and_then(|(a, b)| combine(op, &a, &b));
        self.set(dst, v);
    }
}

fn combine(op: Op, a: &[Arc<Expr>], b: &[Arc<Expr>]) -> Option<Vec<Value>> {
    let mut out = Vec::new();
    for x in a {
        for y in b {
            let e = match (&**x, &**y) {
                (Expr::Const(x), Expr::Const(y)) => Expr::Const(fold(op, *x, *y)),
                _ => Expr::Op(op, x.clone(), y.clone()),
            };
            if e.depth() > DEEPEST {
                return None;
            }
            let v = Value::Num(Arc::new(e));
            if !out.contains(&v) {
                out.push(v);
            }
        }
    }
    Some(out)
}

/// The buffers a `V#` in `first..first + 4` may be, `u` being what the trace
/// of descriptors says of it.
fn buffers(s: &State, u: &DescriptorUse) -> Option<Vec<Buffer>> {
    if !u.contiguous {
        return None;
    }
    match &u.resource {
        Origin::User(_) | Origin::Load { .. } | Origin::LoadDyn { .. } => {
            Some(vec![Buffer::At(u.resource.clone())])
        }
        Origin::Table { base, offset } => {
            s.0.get(&u.first_sgpr)?
                .iter()
                .map(|v| match v {
                    Value::Word { k: 0, index, .. } => Some(Buffer::Indexed(Indexed {
                        table: (**base).clone(),
                        offset: *offset,
                        index: index.clone(),
                    })),
                    _ => None,
                })
                .collect()
        }
        _ => None,
    }
}

fn step(s: &mut State, at: usize, d: &DecodedInst, uses: &HashMap<usize, &DescriptorUse>) {
    match &d.inst {
        Inst::SMovB32 { dst, src0 } => {
            let v = match src0 {
                Operand::Sgpr(r) => s.0.get(r).cloned(),
                o => s
                    .numbers(o)
                    .map(|v| v.into_iter().map(Value::Num).collect()),
            };
            s.set(*dst, v);
        }
        Inst::SMovB64 {
            dst,
            src0: Operand::Sgpr(r),
        } => {
            let (lo, hi) = (s.0.get(r).cloned(), s.0.get(&(r + 1)).cloned());
            s.set(*dst, lo);
            s.set(dst + 1, hi);
        }
        Inst::SMovkI32 { dst, simm16 } => s.set(
            *dst,
            Some(vec![Value::Num(Arc::new(Expr::Const(
                i32::from(*simm16) as u32
            )))]),
        ),
        Inst::SAddkI32 { dst, simm16 } => s.op(
            Op::Add,
            *dst,
            &Operand::Sgpr(*dst),
            &Operand::Literal(i32::from(*simm16) as u32),
        ),
        Inst::SMulkI32 { dst, simm16 } => s.op(
            Op::Mul,
            *dst,
            &Operand::Sgpr(*dst),
            &Operand::Literal(i32::from(*simm16) as u32),
        ),
        Inst::SAddU32 { dst, src0, src1 }
        | Inst::Salu {
            op: SaluOp::AddI32,
            dst,
            src0,
            src1,
        } => s.op(Op::Add, *dst, src0, src1),
        Inst::SSubU32 { dst, src0, src1 }
        | Inst::Salu {
            op: SaluOp::SubI32,
            dst,
            src0,
            src1,
        } => s.op(Op::Sub, *dst, src0, src1),
        Inst::SMulI32 { dst, src0, src1 } => s.op(Op::Mul, *dst, src0, src1),
        Inst::SAndB32 { dst, src0, src1 } => s.op(Op::And, *dst, src0, src1),
        Inst::SOrB32 { dst, src0, src1 } => s.op(Op::Or, *dst, src0, src1),
        Inst::SLshlB32 { dst, src0, shift } => s.op(Op::Shl, *dst, src0, shift),
        Inst::SLshrB32 { dst, src0, shift } => s.op(Op::Shr, *dst, src0, shift),
        Inst::Salu {
            op: SaluOp::BfeU32,
            dst,
            src0,
            src1,
        } => s.op(Op::Bfe, *dst, src0, src1),
        Inst::Salu {
            op: SaluOp::LshlAddU32(n),
            dst,
            src0,
            src1,
        } => {
            let shift = [Arc::new(Expr::Const(u32::from(*n)))];
            let v = s
                .numbers(src0)
                .and_then(|a| combine(Op::Shl, &a, &shift))
                .map(|v| {
                    v.into_iter()
                        .filter_map(|v| match v {
                            Value::Num(e) => Some(e),
                            Value::Word { .. } => None,
                        })
                        .collect::<Vec<_>>()
                })
                .zip(s.numbers(src1))
                .and_then(|(a, b)| combine(Op::Add, &a, &b));
            s.set(*dst, v);
        }
        Inst::Salu {
            op: SaluOp::CselectB32,
            dst,
            src0,
            src1,
        } => {
            let v = s.numbers(src0).zip(s.numbers(src1)).map(|(mut a, b)| {
                for e in b {
                    if !a.contains(&e) {
                        a.push(e);
                    }
                }
                a.into_iter().map(Value::Num).collect()
            });
            s.set(*dst, v);
        }
        Inst::SBufferLoadDword {
            dst,
            count,
            offset,
            soffset,
            ..
        } => {
            let from = uses.get(&d.pc).and_then(|u| buffers(s, u));
            let plus = match soffset {
                None => Some(vec![None]),
                Some(r) => s
                    .numbers(&Operand::Sgpr(*r))
                    .map(|v| v.into_iter().map(Some).collect::<Vec<_>>()),
            };
            for k in 0..*count {
                let v = from.as_ref().zip(plus.as_ref()).and_then(|(from, plus)| {
                    let mut out = Vec::new();
                    for b in from {
                        for p in plus {
                            let e = Expr::Dword {
                                buffer: b.clone(),
                                offset: offset + 4 * i32::from(k),
                                plus: p.clone(),
                            };
                            if e.depth() > DEEPEST {
                                return None;
                            }
                            out.push(Value::Num(Arc::new(e)));
                        }
                    }
                    Some(out)
                });
                s.set(dst.wrapping_add(k), v);
            }
        }
        Inst::SLoadDword {
            dst,
            count,
            soffset,
            ..
        } => {
            let index = soffset.and_then(|r| s.numbers(&Operand::Sgpr(r)));
            for k in 0..*count {
                let v = index.as_ref().map(|v| {
                    v.iter()
                        .map(|e| Value::Word {
                            load: at,
                            k,
                            index: e.clone(),
                        })
                        .collect()
                });
                s.set(dst.wrapping_add(k), v);
            }
        }
        // Any other result: a register or the pair from it.
        Inst::Salu { dst, .. }
        | Inst::SXorB32 { dst, .. }
        | Inst::SMovB64 { dst, .. }
        | Inst::SAndB64 { dst, .. }
        | Inst::SOrB64 { dst, .. }
        | Inst::SXorB64 { dst, .. }
        | Inst::SAndN2B64 { dst, .. }
        | Inst::SOrN2B64 { dst, .. }
        | Inst::SNotB64 { dst, .. }
        | Inst::SMask2 { dst, .. }
        | Inst::SAndSaveExecB64 { dst, .. }
        | Inst::SOrSaveExecB64 { dst, .. }
        | Inst::SSaveExec { dst, .. }
        | Inst::SGetPc { dst, .. } => s.drop_range(*dst, width(&d.inst)),
        Inst::VReadFirstLaneB32 { dst, .. } => s.drop_range(*dst, 1),
        // (One register in wave32; the other is seldom a table index.)
        Inst::VCmp { dst, .. } => {
            if let Some(d) = dst {
                s.drop_range(*d, 2);
            }
        }
        Inst::VCmpx { .. } => {}
        Inst::Vop3Mod { inner, .. } | Inst::LaneMod { inner, .. } => {
            let inner = DecodedInst {
                pc: d.pc,
                len_dw: d.len_dw,
                inst: (**inner).clone(),
            };
            step(s, at, &inner, uses);
        }
        Inst::Valu { op, dst, sdst, .. } => {
            if let Some(d) = sdst {
                s.drop_range(*d, 2);
            }
            if op.writes_sgpr() {
                s.drop_range(*dst, 1);
            }
        }
        i if crate::record_index::vector_only(i) || crate::record_index::touches_no_register(i) => {
        }
        // Not known to write no SGPR; the vector rest of the set does not.
        i if writes_no_sgpr(i) => {}
        _ => s.0.clear(),
    }
}

fn width(inst: &Inst) -> u8 {
    match inst {
        Inst::SXorB32 { .. } => 1,
        Inst::Salu { op, .. } if !op.writes_64() => 1,
        _ => 2,
    }
}

fn writes_no_sgpr(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::Ext(_)
            | Inst::ImageStore { .. }
            | Inst::ImageAtomic { .. }
            | Inst::ImageGetLod { .. }
            | Inst::ImageGetResInfo { .. }
            | Inst::BufferAtomic { .. }
            | Inst::GlobalStore { .. }
            | Inst::GlobalStoreSub { .. }
            | Inst::GlobalAtomic { .. }
            | Inst::DsReadB32 { .. }
            | Inst::DsReadB64 { .. }
    )
}

/// The V#s of the buffer accesses `wanted` asks for, each with every index
/// its table offset may be. Those not understood are left out.
pub fn trace_indexed(
    program: &[DecodedInst],
    uses: &[DescriptorUse],
    wanted: impl Fn(&DescriptorUse) -> bool,
) -> HashMap<usize, Vec<Indexed>> {
    let mut out: HashMap<usize, Vec<Indexed>> = HashMap::default();
    let asked: HashMap<usize, &DescriptorUse> = uses
        .iter()
        .filter(|u| u.kind == ResourceKind::Buffer && u.from_table() && wanted(u))
        .map(|u| (u.pc, u))
        .collect();
    if asked.is_empty() {
        return out;
    }
    let by_pc: HashMap<usize, &DescriptorUse> = uses
        .iter()
        .filter(|u| u.kind == ResourceKind::Buffer)
        .map(|u| (u.pc, u))
        .collect();
    let index_of = |pc: usize| program.binary_search_by_key(&pc, |d| d.pc).ok();
    let mut starts: Vec<usize> = vec![0];
    for (i, d) in program.iter().enumerate() {
        if let Some(t) = crate::ssa::is_branch(&d.inst) {
            starts.extend(index_of(t));
            starts.push(i + 1);
        } else if matches!(d.inst, Inst::SEndpgm) {
            starts.push(i + 1);
        }
    }
    starts.retain(|&s| s < program.len());
    starts.sort_unstable();
    starts.dedup();
    let mut into: HashMap<usize, State> = HashMap::default();
    into.insert(
        0,
        State(
            (0..32u8)
                .map(|n| (n, vec![Value::Num(Arc::new(Expr::User(n)))]))
                .collect(),
        ),
    );
    let mut work = std::collections::BTreeSet::from([0usize]);
    let mut left = starts.len() * 64;
    while let Some(start) = work.pop_first() {
        left = match left.checked_sub(1) {
            Some(n) => n,
            None => return HashMap::default(),
        };
        let next = starts.partition_point(|&s| s <= start);
        let end = starts.get(next).copied().unwrap_or(program.len());
        let mut s = into[&start].clone();
        for (i, d) in program.iter().enumerate().take(end).skip(start) {
            if let Some(u) = asked.get(&d.pc) {
                // A block walked again knows more ways into it, never fewer.
                match buffers(&s, u) {
                    Some(b) => {
                        let list = out.entry(d.pc).or_default();
                        for b in b {
                            if let Buffer::Indexed(i) = b
                                && !list.contains(&i)
                            {
                                list.push(i);
                            }
                        }
                    }
                    None => {
                        out.remove(&d.pc);
                    }
                }
            }
            step(&mut s, i, d, &by_pc);
        }
        let last = &program[end - 1].inst;
        let falls = !matches!(
            last,
            Inst::SBranch { .. } | Inst::SEndpgm | Inst::SSetPc { .. }
        );
        let target = crate::ssa::is_branch(last).and_then(index_of);
        for to in target
            .into_iter()
            .chain((falls && end < program.len()).then_some(end))
        {
            let changed = match into.get_mut(&to) {
                Some(have) => have.meet(&s),
                None => {
                    into.insert(to, s.clone());
                    true
                }
            };
            if changed {
                work.insert(to);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::trace_descriptors;

    fn program(insts: Vec<Inst>) -> Vec<DecodedInst> {
        insts
            .into_iter()
            .enumerate()
            .map(|(pc, inst)| DecodedInst {
                pc,
                len_dw: 1,
                inst,
            })
            .collect()
    }

    fn constant(dst: u8, offset: i32) -> Inst {
        Inst::SBufferLoadDword {
            dst,
            count: 1,
            srsrc: 0,
            offset,
            soffset: None,
        }
    }

    fn shl5(dst: u8, src: u8) -> Inst {
        Inst::SLshlB32 {
            dst,
            src0: Operand::Sgpr(src),
            shift: Operand::InlineInt(5),
        }
    }

    fn pick(soffset: u8) -> [Inst; 2] {
        [
            Inst::SLoadDword {
                dst: 12,
                count: 4,
                sbase: 6,
                offset: 0,
                soffset: Some(soffset),
            },
            Inst::BufferLoad {
                dst: 1,
                count: 1,
                vaddr: 0,
                srsrc: 12,
                soffset: Operand::InlineInt(0),
                offset: 0,
                offen: true,
                idxen: false,
                typed_format: None,
            },
        ]
    }

    /// The table offsets the one vector load may take, with `constants` in
    /// the buffer.
    fn offsets(p: &[DecodedInst], constants: &[u32]) -> Option<Vec<u32>> {
        let uses = trace_descriptors(p);
        let last = p
            .iter()
            .rfind(|d| matches!(d.inst, Inst::BufferLoad { .. }))?
            .pc;
        let found = trace_indexed(p, &uses, |u| u.pc == last);
        Some(
            found
                .get(&last)?
                .iter()
                .map(|i| {
                    assert_eq!((&i.table, i.offset), (&Origin::User(6), 0));
                    i.index
                        .value(&[0; 32], &mut |b, at| {
                            assert_eq!(b, &Buffer::At(Origin::User(0)));
                            constants.get(at as usize / 4).copied()
                        })
                        .expect("a constant")
                })
                .collect(),
        )
    }

    #[test]
    fn a_number_of_the_constants_picks_the_buffer() {
        let mut p = vec![constant(9, 8), shl5(9, 9)];
        p.extend(pick(9));
        p.push(Inst::SEndpgm);
        assert_eq!(offsets(&program(p), &[7, 8, 9]), Some(vec![9 << 5]));
    }

    #[test]
    fn both_sides_of_a_branch_are_told() {
        let mut p = vec![
            constant(9, 0),
            Inst::SCBranchScc {
                on_one: true,
                target_dw: 3,
            },
            constant(9, 4),
            shl5(9, 9),
        ];
        p.extend(pick(9));
        p.push(Inst::SEndpgm);
        let mut o = offsets(&program(p), &[1, 2]).expect("both known");
        o.sort_unstable();
        assert_eq!(o, [32, 64]);
    }

    #[test]
    fn a_loops_counter_is_not_followed_for_ever() {
        let mut p = vec![constant(9, 0), shl5(10, 9)];
        p.extend(pick(10));
        p.push(Inst::SAddkI32 { dst: 9, simm16: 1 });
        p.push(Inst::SCBranchScc {
            on_one: true,
            target_dw: 1,
        });
        p.push(Inst::SEndpgm);
        assert_eq!(offsets(&program(p), &[1]), None);
    }

    #[test]
    fn a_register_written_over_is_not_the_old_number() {
        let mut p = vec![
            constant(9, 0),
            shl5(9, 9),
            Inst::VReadFirstLaneB32 { dst: 9, src: 3 },
        ];
        p.extend(pick(9));
        p.push(Inst::SEndpgm);
        assert_eq!(offsets(&program(p), &[1]), None);
    }
}
