//! Which field of which record picks a V# from a table.
//!
//! The console's bindless passes over many objects read a record per object
//! (`StructuredBuffer`), take a descriptor index from one of its fields, and
//! load the V# at that place of a table once for each value the lanes hold:
//!
//! ```text
//! buffer_load_dword v11, v23, s[16:19], 60 idxen   ; the record's field
//! v_and_b32         v8, 0xffffff, v11
//! v_lshlrev_b32     v0, 5, v8
//! v_readfirstlane_b32 s0, v0                       ; each value in turn
//! s_load_dwordx4    s[0:3], s[10:11], s0
//! buffer_store_format_xyzw v[3:6], v1, s[0:3] idxen
//! ```
//!
//! [`trace_picks`] names the records and the fields, so the host can read them
//! before a dispatch and know every V# it may go through. A value is followed
//! only while it is sure to be what every lane at the use holds: a VGPR write
//! reaches the lanes on in `EXEC` alone, so with each value goes the set of
//! mask registers known to name no lane but those. Whatever is not understood
//! ends the trace, and the descriptor stays one the host does not know.

use crate::alu::{MaskOp, SaluOp};
use crate::fast_hash::HashMap;
use crate::rdna2::{CmpOp, DecodedInst, Inst, Operand};
use crate::resource::{DescriptorUse, Origin, ResourceKind};

/// The table offset taken from a record: `((field >> shr) & mask) << shl`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Field {
    /// The V# of the records.
    pub records: Origin,
    /// Byte offset of the field in its record.
    pub at: u32,
    pub shr: u8,
    pub mask: u32,
    pub shl: u8,
}

impl Field {
    pub fn offset(&self, word: u32) -> u32 {
        ((word >> self.shr) & self.mask) << self.shl
    }
}

/// A V# picked from a table by fields of records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pick {
    /// The address of the table, and what is added to the picked offset.
    pub table: Origin,
    pub offset: i32,
    /// Every field its offset may come from.
    pub fields: Vec<Field>,
    /// The user SGPRs that hold the first record and how many there are;
    /// `None`: any of them.
    pub range: Option<(u8, u8)>,
}

const VCC: u8 = 106;
const EXEC: u8 = 126;
/// More sources than a program's branches choose from.
const MOST: usize = 4;

/// A set of wave32 mask registers.
type Masks = u128;

fn bit(r: u8) -> Masks {
    if r < 128 { 1 << r } else { 0 }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Value {
    Const(u32),
    /// A copy of an SGPR, made at that instruction.
    Scalar(usize),
    /// `((dword >> shr) & mask) << shl` of the `BufferLoad` at an instruction.
    Loaded {
        load: usize,
        dword: u8,
        shr: u8,
        mask: u32,
        shl: u8,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Held {
    values: Vec<Value>,
    /// The registers that name no lane but those holding one of `values`.
    lanes: Masks,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct State {
    vgprs: HashMap<u8, Held>,
    /// The registers that name no lane but those on in `EXEC`.
    on: Masks,
}

impl State {
    fn new() -> Self {
        Self {
            vgprs: HashMap::default(),
            on: bit(EXEC),
        }
    }

    /// What is sure on both ways into a place. Whether anything was lost.
    fn meet(&mut self, other: &Self) -> bool {
        let before = self.clone();
        self.on &= other.on;
        self.vgprs.retain(|r, held| {
            let Some(o) = other.vgprs.get(r) else {
                return false;
            };
            held.lanes &= o.lanes;
            for v in &o.values {
                if !held.values.contains(v) {
                    held.values.push(*v);
                }
            }
            held.lanes != 0 && held.values.len() <= MOST
        });
        *self != before
    }

    /// Register `d` becomes a mask that `rule` finds in a set or not.
    fn mask(&mut self, d: u8, rule: impl Fn(Masks) -> bool) {
        let set = |lanes: &mut Masks| {
            if rule(*lanes) {
                *lanes |= bit(d);
            } else {
                *lanes &= !bit(d);
            }
        };
        self.vgprs.values_mut().for_each(|h| set(&mut h.lanes));
        if d == EXEC {
            self.on = bit(EXEC);
        } else {
            set(&mut self.on);
        }
        self.vgprs.retain(|_, h| h.lanes != 0);
    }

    fn unknown_scalar(&mut self, d: u8, n: u8) {
        for r in d..d.saturating_add(n) {
            self.mask(r, |_| false);
        }
    }

    fn forget(&mut self) {
        self.vgprs.clear();
        self.on = bit(EXEC);
    }

    /// The values of a VGPR where `EXEC` is on.
    fn read(&self, r: u8) -> Option<&Vec<Value>> {
        let h = self.vgprs.get(&r)?;
        (h.lanes & bit(EXEC) != 0).then_some(&h.values)
    }

    fn write(&mut self, r: u8, values: Option<Vec<Value>>) {
        match values {
            Some(values) if !values.is_empty() && values.len() <= MOST => {
                let lanes = self.on;
                self.vgprs.insert(r, Held { values, lanes });
            }
            _ => {
                self.vgprs.remove(&r);
            }
        }
    }
}

fn mask_register(o: &Operand) -> Option<u8> {
    match o {
        Operand::Sgpr(r) => Some(*r),
        Operand::VccLo => Some(VCC),
        Operand::ExecLo => Some(EXEC),
        _ => None,
    }
}

/// Whether the mask `o` names no lane outside `lanes`.
fn within(o: &Operand, lanes: Masks) -> bool {
    match o {
        Operand::InlineInt(0) => true,
        _ => mask_register(o).is_some_and(|r| lanes & bit(r) != 0),
    }
}

fn constant(o: &Operand) -> Option<u32> {
    match o {
        Operand::InlineInt(i) => Some(*i as u32),
        Operand::Literal(v) | Operand::InlineFloat(v) => Some(*v),
        _ => None,
    }
}

fn shifted_left(v: Value, by: u32) -> Option<Value> {
    Some(match v {
        Value::Const(c) => Value::Const(c << (by & 31)),
        Value::Loaded {
            load,
            dword,
            shr,
            mask,
            shl,
        } if by < 32 && u32::from(shl) + by < 32 => Value::Loaded {
            load,
            dword,
            shr,
            mask,
            shl: shl + by as u8,
        },
        _ => return None,
    })
}

fn shifted_right(v: Value, by: u32) -> Option<Value> {
    Some(match v {
        Value::Const(c) => Value::Const(c >> (by & 31)),
        Value::Loaded {
            load,
            dword,
            shr,
            mask,
            shl: 0,
        } if by < 32 && u32::from(shr) + by < 32 => Value::Loaded {
            load,
            dword,
            shr: shr + by as u8,
            mask: mask >> by,
            shl: 0,
        },
        _ => return None,
    })
}

fn masked(v: Value, with: u32) -> Option<Value> {
    Some(match v {
        Value::Const(c) => Value::Const(c & with),
        Value::Loaded {
            load,
            dword,
            shr,
            mask,
            shl,
        } => Value::Loaded {
            load,
            dword,
            shr,
            mask: mask & (with >> shl),
            shl,
        },
        Value::Scalar(_) => return None,
    })
}

fn operand(s: &State, at: usize, o: &Operand) -> Option<Vec<Value>> {
    match o {
        Operand::Vgpr(r) => s.read(*r).cloned(),
        Operand::Sgpr(_) => Some(vec![Value::Scalar(at)]),
        _ => constant(o).map(|c| vec![Value::Const(c)]),
    }
}

fn map(values: Option<Vec<Value>>, f: impl Fn(Value) -> Option<Value>) -> Option<Vec<Value>> {
    values?.into_iter().map(f).collect()
}

/// Runs one instruction.
fn step(s: &mut State, at: usize, inst: &Inst) {
    match inst {
        // --- masks ---
        Inst::SMovB32 { dst, src0 } => {
            s.mask(*dst, |l| within(src0, l));
            // The register still names just the lanes now on.
            if *dst == EXEC
                && let Some(r) = mask_register(src0)
            {
                s.on |= bit(r);
            }
        }
        Inst::SAndB32 { dst, src0, src1 } => {
            s.mask(*dst, |l| within(src0, l) || within(src1, l));
        }
        Inst::SOrB32 { dst, src0, src1 }
        | Inst::SXorB32 { dst, src0, src1 }
        | Inst::Salu {
            op: SaluOp::CselectB32,
            dst,
            src0,
            src1,
        } => s.mask(*dst, |l| within(src0, l) && within(src1, l)),
        Inst::Salu {
            op: SaluOp::Andn2B32,
            dst,
            src0,
            ..
        } => s.mask(*dst, |l| within(src0, l)),
        // (In wave32 these are the `_b32` forms.)
        Inst::SAndSaveExecB64 { dst, src0 } if *dst < VCC => {
            let old = |l: Masks| l & bit(EXEC) != 0;
            let held: Vec<(u8, bool)> = s
                .vgprs
                .iter()
                .map(|(r, h)| (*r, within(src0, h.lanes) || old(h.lanes)))
                .collect();
            s.mask(*dst, old);
            s.mask(EXEC, old);
            for (r, inside) in held {
                if let Some(h) = s.vgprs.get_mut(&r)
                    && inside
                {
                    h.lanes |= bit(EXEC);
                }
            }
        }
        Inst::SSaveExec {
            op: MaskOp::AndN2,
            dst,
            src0,
            wrexec: true,
        } if *dst < VCC => {
            s.mask(EXEC, |l| within(src0, l));
            s.mask(*dst, |l| l & bit(EXEC) != 0);
        }
        Inst::VCmp { dst, .. } => s.mask(dst.unwrap_or(VCC), |l| l & bit(EXEC) != 0),
        // Lanes only go off: what is known of those still on stays.
        Inst::VCmpx { .. } => s.on = bit(EXEC),
        // --- other scalar results: no masks ---
        Inst::SAddU32 { dst, .. }
        | Inst::SSubU32 { dst, .. }
        | Inst::SMulI32 { dst, .. }
        | Inst::SLshlB32 { dst, .. }
        | Inst::SLshrB32 { dst, .. }
        | Inst::SMovkI32 { dst, .. }
        | Inst::SAddkI32 { dst, .. }
        | Inst::SMulkI32 { dst, .. }
        | Inst::VReadFirstLaneB32 { dst, .. } => s.unknown_scalar(*dst, 1),
        Inst::Salu { op, dst, .. } if one_dword(*op) => s.unknown_scalar(*dst, 1),
        Inst::SMovB64 { dst, .. } | Inst::SGetPc { dst, .. } => s.unknown_scalar(*dst, 2),
        Inst::SLoadDword { dst, count, .. } | Inst::SBufferLoadDword { dst, count, .. } => {
            s.unknown_scalar(*dst, *count);
        }
        // --- values ---
        Inst::VMovB32 { dst, src0 } => {
            let v = operand(s, at, src0);
            s.write(*dst, v);
        }
        Inst::VAndB32 { dst, src0, src1 } => {
            let v = match (constant(src0), constant(src1)) {
                (Some(c), _) => map(operand(s, at, src1), |v| masked(v, c)),
                (_, Some(c)) => map(operand(s, at, src0), |v| masked(v, c)),
                _ => None,
            };
            s.write(*dst, v);
        }
        Inst::VLshlRevB32 { dst, shift, src } => {
            let v = constant(shift)
                .and_then(|by| map(operand(s, at, src), |v| shifted_left(v, by & 31)));
            s.write(*dst, v);
        }
        Inst::VLshrRevB32 { dst, shift, src } => {
            let v = constant(shift)
                .and_then(|by| map(operand(s, at, src), |v| shifted_right(v, by & 31)));
            s.write(*dst, v);
        }
        Inst::VCndMaskB32 {
            dst, src0, src1, ..
        } => {
            let v = operand(s, at, src0)
                .zip(operand(s, at, src1))
                .map(|(mut a, b)| {
                    b.into_iter().for_each(|v| {
                        if !a.contains(&v) {
                            a.push(v);
                        }
                    });
                    a
                });
            s.write(*dst, v);
        }
        Inst::BufferLoad {
            dst,
            count,
            soffset: Operand::InlineInt(0),
            offen: false,
            idxen: true,
            typed_format: None,
            ..
        } => {
            for k in 0..*count {
                s.write(
                    dst.wrapping_add(k),
                    Some(vec![Value::Loaded {
                        load: at,
                        dword: k,
                        shr: 0,
                        mask: u32::MAX,
                        shl: 0,
                    }]),
                );
            }
        }
        Inst::Vop3Mod { inner, .. } | Inst::LaneMod { inner, .. } => match &**inner {
            // The modifiers change the value, not the mask's place.
            Inst::VCmp { .. } | Inst::VCmpx { .. } => step(s, at, inner),
            i if vector_only(i) => crate::resource::vgpr_writes(i, |r| s.write(r, None)),
            _ => s.forget(),
        },
        // (Decoded with the fields of its word, which name nothing.)
        Inst::Valu {
            op: crate::alu::ValuOp::Nop,
            ..
        } => {}
        Inst::Valu { sdst, .. } if vector_only(inst) || sdst.is_some() => {
            crate::resource::vgpr_writes(inst, |r| s.write(r, None));
            if let Some(d) = sdst {
                s.unknown_scalar(*d, 1);
            }
        }
        i if vector_only(i) => crate::resource::vgpr_writes(i, |r| s.write(r, None)),
        i if touches_no_register(i) => {}
        // Not known to leave the masks alone.
        _ => s.forget(),
    }
}

/// Instructions whose only results are the VGPRs `vgpr_writes` tells.
pub(crate) fn vector_only(inst: &Inst) -> bool {
    match inst {
        Inst::Valu { op, sdst, .. } => sdst.is_none() && !op.writes_sgpr() && !carries(*op),
        Inst::VLogF32 { .. }
        | Inst::VMovB32 { .. }
        | Inst::VExpF32 { .. }
        | Inst::VRcpF32 { .. }
        | Inst::VRsqF32 { .. }
        | Inst::VSqrtF32 { .. }
        | Inst::VFloorF32 { .. }
        | Inst::VFractF32 { .. }
        | Inst::VCvtF32U32 { .. }
        | Inst::VCvtU32F32 { .. }
        | Inst::VCvtF32I32 { .. }
        | Inst::VCvtI32F32 { .. }
        | Inst::VAddF32 { .. }
        | Inst::VSubF32 { .. }
        | Inst::VMulF32 { .. }
        | Inst::VMinF32 { .. }
        | Inst::VMaxF32 { .. }
        | Inst::VFmacF32 { .. }
        | Inst::VFmaF32 { .. }
        | Inst::VAddU32 { .. }
        | Inst::VSubU32 { .. }
        | Inst::VAndB32 { .. }
        | Inst::VOrB32 { .. }
        | Inst::VXorB32 { .. }
        | Inst::VLshlRevB32 { .. }
        | Inst::VLshrRevB32 { .. }
        | Inst::VAshrRevI32 { .. }
        | Inst::VLshlAddU32 { .. }
        | Inst::VBfeU32 { .. }
        | Inst::VCndMaskB32 { .. }
        | Inst::VMadI24 { .. }
        | Inst::VAddLshlU32 { .. }
        | Inst::ImageSample { .. }
        | Inst::ImageLoad { .. }
        | Inst::GlobalLoad { .. }
        | Inst::GlobalLoadSub { .. }
        | Inst::BufferLoad { .. } => true,
        Inst::Ext(x) => matches!(
            x,
            crate::ext::ExtInst::Packed { .. } | crate::ext::ExtInst::SubLoad { .. }
        ),
        _ => false,
    }
}

/// Adds and subtracts with a carry write it to VCC when no other register is
/// named.
fn carries(op: crate::alu::ValuOp) -> bool {
    use crate::alu::ValuOp::*;
    matches!(
        op,
        AddCoU32 | SubCoU32 | SubrevCoU32 | AddCoCiU32 | SubCoCiU32 | SubrevCoCiU32
    )
}

pub(crate) fn touches_no_register(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::SNop
            | Inst::SHint { .. }
            | Inst::SWaitcnt
            | Inst::SBarrier
            | Inst::SCmp { .. }
            | Inst::SBitCmp { .. }
            | Inst::SCmp64 { .. }
            | Inst::SEndpgm
            | Inst::SSetReg { .. }
            | Inst::BufferStore { .. }
            | Inst::DsWriteB32 { .. }
            | Inst::DsWriteB64 { .. }
            | Inst::ConstData { .. }
    ) || crate::ssa::is_branch(inst).is_some()
}

/// Traces the V#s of `uses` that `wanted` asks for, one answer each: `None`
/// when a pick is not made of fields of records in a way understood.
pub fn trace_picks(
    program: &[DecodedInst],
    uses: &[DescriptorUse],
    wanted: impl Fn(&DescriptorUse) -> bool,
) -> HashMap<usize, Option<Pick>> {
    let mut out: HashMap<usize, Option<Pick>> = HashMap::default();
    let asked: Vec<&DescriptorUse> = uses
        .iter()
        .filter(|u| u.kind == ResourceKind::Buffer && u.from_table() && wanted(u))
        .collect();
    if asked.is_empty() {
        return out;
    }
    // Wave64 masks are pairs, which this does not follow.
    if !(crate::resource::wave32_masks(program) || exec_is_one_dword(program)) {
        out.extend(asked.iter().map(|u| (u.pc, None)));
        return out;
    }
    let states = states_at(program, &asked);
    for u in asked {
        out.insert(u.pc, pick(program, uses, &states, u));
    }
    out
}

/// Whether the program sets `EXEC` a dword at a time and never its upper
/// half, which only a wave32 one does.
fn exec_is_one_dword(program: &[DecodedInst]) -> bool {
    let lower = program.iter().any(|d| {
        matches!(
            d.inst,
            Inst::SMovB32 {
                dst: EXEC,
                src0: Operand::Sgpr(_)
            }
        )
    });
    let wide = program.iter().any(|d| {
        matches!(
            d.inst,
            Inst::SMovB32 { dst: 127, .. }
                | Inst::SMovB32 {
                    src0: Operand::ExecHi,
                    ..
                }
                | Inst::SMovB64 { dst: EXEC, .. }
                | Inst::SMovB64 {
                    src0: Operand::ExecLo,
                    ..
                }
                | Inst::SAndB64 { dst: EXEC, .. }
                | Inst::SOrB64 { dst: EXEC, .. }
                | Inst::SXorB64 { dst: EXEC, .. }
                | Inst::SAndN2B64 { dst: EXEC, .. }
                | Inst::SOrN2B64 { dst: EXEC, .. }
                | Inst::SNotB64 { dst: EXEC, .. }
                | Inst::SMask2 { dst: EXEC, .. }
        )
    });
    lower && !wide
}

fn index_of(program: &[DecodedInst], pc: usize) -> Option<usize> {
    program.binary_search_by_key(&pc, |d| d.pc).ok()
}

/// The `v_readfirstlane_b32` and `s_load` that make the V# at `use_`, found
/// straight before it: nothing jumps in between.
fn loader(program: &[DecodedInst], use_: &DescriptorUse) -> Option<(usize, usize)> {
    let at = index_of(program, use_.pc)?;
    let mut load = None;
    let mut want = use_.first_sgpr;
    for i in (at.saturating_sub(64)..at).rev() {
        match (&program[i].inst, load) {
            (
                Inst::SLoadDword {
                    dst,
                    count,
                    soffset,
                    ..
                },
                None,
            ) if (*dst..dst.saturating_add(*count)).contains(&want) => {
                want = (*dst == want).then_some(*soffset)??;
                load = Some(i);
            }
            (Inst::VReadFirstLaneB32 { dst, .. }, Some(l)) if *dst == want => {
                let from = program[i].pc;
                let jumped = program.iter().any(|d| {
                    crate::ssa::is_branch(&d.inst).is_some_and(|t| t > from && t <= use_.pc)
                });
                return (!jumped).then_some((i, l));
            }
            (inst, _) => {
                // Anything else that may write the register ends the search.
                let scalar = match inst {
                    Inst::SMovB32 { dst, .. }
                    | Inst::SAndB32 { dst, .. }
                    | Inst::Salu { dst, .. }
                    | Inst::SSaveExec { dst, .. }
                    | Inst::SAndSaveExecB64 { dst, .. }
                    | Inst::VReadFirstLaneB32 { dst, .. } => *dst != want,
                    Inst::VCmp { dst, .. } => *dst != Some(want),
                    Inst::VCmpx { .. } => true,
                    Inst::SLoadDword { dst, count, .. }
                    | Inst::SBufferLoadDword { dst, count, .. } => {
                        !(*dst..dst.saturating_add(*count)).contains(&want)
                    }
                    i => vector_only(i) || (touches_no_register(i)),
                };
                if !scalar {
                    return None;
                }
            }
        }
    }
    None
}

/// The state before each instruction that makes one of the picks, over every
/// way through the program.
fn states_at(program: &[DecodedInst], asked: &[&DescriptorUse]) -> HashMap<usize, State> {
    let mut keep: HashMap<usize, State> = HashMap::default();
    let wanted: Vec<usize> = asked
        .iter()
        .filter_map(|u| loader(program, u).map(|(first, _)| first))
        .collect();
    let mut starts: Vec<usize> = vec![0];
    for (i, d) in program.iter().enumerate() {
        if let Some(t) = crate::ssa::is_branch(&d.inst) {
            starts.extend(index_of(program, t));
            starts.push(i + 1);
        } else if matches!(d.inst, Inst::SEndpgm) {
            starts.push(i + 1);
        }
    }
    starts.retain(|&s| s < program.len());
    starts.sort_unstable();
    starts.dedup();
    let mut into: HashMap<usize, State> = HashMap::default();
    into.insert(0, State::new());
    let mut work = std::collections::BTreeSet::from([0usize]);
    // Each pass over a block only loses knowledge, so this ends; the bound
    // is for a program that takes long to.
    let mut left = starts.len() * 64;
    while let Some(start) = work.pop_first() {
        left = match left.checked_sub(1) {
            Some(n) => n,
            None => return HashMap::default(),
        };
        let next = starts.partition_point(|&s| s <= start);
        let end = starts.get(next).copied().unwrap_or(program.len());
        let mut s = into[&start].clone();
        for i in start..end {
            if wanted.contains(&i) {
                keep.insert(i, s.clone());
            }
            step(&mut s, i, &program[i].inst);
        }
        let last = &program[end - 1].inst;
        let falls = !matches!(
            last,
            Inst::SBranch { .. } | Inst::SEndpgm | Inst::SSetPc { .. }
        );
        let target = crate::ssa::is_branch(last).and_then(|t| index_of(program, t));
        for to in target
            .into_iter()
            .chain((falls && end < program.len()).then_some(end))
        {
            let lost = match into.get_mut(&to) {
                Some(have) => have.meet(&s),
                None => {
                    into.insert(to, s.clone());
                    true
                }
            };
            if lost {
                work.insert(to);
            }
        }
    }
    keep
}

fn pick(
    program: &[DecodedInst],
    uses: &[DescriptorUse],
    states: &HashMap<usize, State>,
    u: &DescriptorUse,
) -> Option<Pick> {
    let Origin::Table { base, offset } = &u.resource else {
        return None;
    };
    let (first, _) = loader(program, u)?;
    let Inst::VReadFirstLaneB32 { src, .. } = program[first].inst else {
        return None;
    };
    let state = states.get(&first)?;
    let mut fields: Vec<Field> = Vec::new();
    let mut range: Option<Option<(u8, u8)>> = None;
    for v in state.read(src)? {
        let Value::Loaded {
            load,
            dword,
            shr,
            mask,
            shl,
        } = *v
        else {
            return None;
        };
        let d = &program[load];
        let Inst::BufferLoad { offset, vaddr, .. } = d.inst else {
            return None;
        };
        let records = uses.iter().find(|r| r.pc == d.pc)?;
        if !records.contiguous
            || !matches!(
                records.resource,
                Origin::User(_) | Origin::Load { .. } | Origin::LoadDyn { .. }
            )
        {
            return None;
        }
        let field = Field {
            records: records.resource.clone(),
            at: u32::from(offset) + 4 * u32::from(dword),
            shr,
            mask,
            shl,
        };
        if !fields.contains(&field) {
            fields.push(field);
        }
        let here = record_range(program, load, vaddr);
        range = Some(match range {
            Some(r) if r != here => None,
            _ => here,
        });
    }
    Some(Pick {
        table: (**base).clone(),
        offset: *offset,
        fields,
        range: range.flatten(),
    })
}

/// The user SGPRs `(first, count)` of the records the load at `load` indexes
/// by `vaddr`, when the program looks for its record in a loop over them:
///
/// ```text
///     s_mov_b32 c, 0
/// L:  s_add_i32 i, c, first
///     ...
///     v_mov_b32 vaddr, i
///     ...
///     s_add_i32 c, c, 1
///     s_cmp_ge_u32 c, count
///     s_cbranch_scc0 L
/// ```
///
/// `vaddr` is -1 where none is found, and the program is over for that lane.
/// `c` may have counted an earlier loop: what matters is that the loop is
/// only entered from its own `s_mov_b32`.
fn record_range(program: &[DecodedInst], load: usize, vaddr: u8) -> Option<(u8, u8)> {
    let before = &program[..load];
    let mut found = None;
    for (i, d) in before.iter().enumerate() {
        let mut writes = false;
        crate::resource::vgpr_writes(&d.inst, |r| writes |= r == vaddr);
        if !writes {
            continue;
        }
        match d.inst {
            Inst::VMovB32 {
                src0: Operand::InlineInt(-1),
                ..
            } => {}
            Inst::VMovB32 {
                src0: Operand::Sgpr(r),
                ..
            } if found.is_none() => found = Some((i, r)),
            _ => return None,
        }
    }
    let (at, index) = found?;
    let writes_of = |r: u8| -> Vec<usize> {
        before
            .iter()
            .enumerate()
            .filter(|(_, d)| scalar_write(&d.inst, r))
            .map(|(i, _)| i)
            .collect()
    };
    let &made = writes_of(index).iter().rfind(|&&i| i < at)?;
    if writes_of(index)
        .iter()
        .any(|&i| i > at && i < load && loops_to(program, i, made))
    {
        return None;
    }
    let Inst::Salu {
        op: SaluOp::AddI32,
        src0: Operand::Sgpr(a),
        src1: Operand::Sgpr(b),
        ..
    } = program[made].inst
    else {
        return None;
    };
    [(a, b), (b, a)].into_iter().find_map(|(counter, first)| {
        let w = writes_of(counter);
        let zero = *w.iter().rfind(|&&i| i < made)?;
        let more = *w.iter().find(|&&i| i > made)?;
        // No way past the `s_mov_b32` into the loop: by a jump from before
        // it, or back from after it.
        let into = program[zero].pc + 1..=program[more].pc;
        let entered = program.iter().enumerate().any(|(j, d)| {
            !(zero..=more + 2).contains(&j)
                && crate::ssa::is_branch(&d.inst).is_some_and(|t| into.contains(&t))
        });
        let starts = matches!(
            program[zero].inst,
            Inst::SMovB32 {
                src0: Operand::InlineInt(0),
                ..
            }
        ) && zero < made;
        let counts = matches!(
            program[more].inst,
            Inst::Salu { op: SaluOp::AddI32, src0: Operand::Sgpr(c), src1: Operand::InlineInt(1), .. }
                if c == counter
        ) && more > at;
        let (Inst::SCmp { op: CmpOp::Ge, src0: Operand::Sgpr(c), src1: Operand::Sgpr(count), .. }, on) =
            (&program.get(more + 1)?.inst, &program.get(more + 2)?.inst)
        else {
            return None;
        };
        let again = matches!(on, Inst::SCBranchScc { on_one: false, target_dw }
            if (program[zero].pc + 1..=program[made].pc).contains(target_dw));
        // Both still what the dispatch passed.
        let kept = |r: u8| r < 32 && !before[..=more].iter().any(|d| scalar_write(&d.inst, r));
        (starts && !entered && counts && again && *c == counter && kept(first) && kept(*count))
            .then_some((first, *count))
    })
}

/// Whether a branch after `from` goes back to `to` or before it.
fn loops_to(program: &[DecodedInst], from: usize, to: usize) -> bool {
    program[from..]
        .iter()
        .any(|d| crate::ssa::is_branch(&d.inst).is_some_and(|t| t <= program[to].pc))
}

/// The scalar operations known to write one register.
fn one_dword(op: SaluOp) -> bool {
    matches!(
        op,
        SaluOp::AddI32
            | SaluOp::SubI32
            | SaluOp::AddcU32
            | SaluOp::SubbU32
            | SaluOp::MinI32
            | SaluOp::MinU32
            | SaluOp::MaxI32
            | SaluOp::MaxU32
            | SaluOp::CselectB32
            | SaluOp::Andn2B32
            | SaluOp::BfeU32
            | SaluOp::BfeI32
            | SaluOp::BrevB32
    )
}

/// Whether `inst` may write SGPR `r`.
fn scalar_write(inst: &Inst, r: u8) -> bool {
    let has = |d: u8, n: u8| (d..d.saturating_add(n)).contains(&r);
    match inst {
        Inst::SMovB32 { dst, .. }
        | Inst::SAndB32 { dst, .. }
        | Inst::SOrB32 { dst, .. }
        | Inst::SXorB32 { dst, .. }
        | Inst::SAddU32 { dst, .. }
        | Inst::SSubU32 { dst, .. }
        | Inst::SMulI32 { dst, .. }
        | Inst::SLshlB32 { dst, .. }
        | Inst::SLshrB32 { dst, .. }
        | Inst::SMovkI32 { dst, .. }
        | Inst::SAddkI32 { dst, .. }
        | Inst::SMulkI32 { dst, .. }
        | Inst::VReadFirstLaneB32 { dst, .. } => has(*dst, 1),
        Inst::Salu { op, dst, .. } => has(*dst, if one_dword(*op) { 1 } else { 2 }),
        // (Wave32 programs alone come here: one mask register.)
        Inst::SAndSaveExecB64 { dst, .. } | Inst::SSaveExec { dst, .. } => has(*dst, 1),
        Inst::SMovB64 { dst, .. } | Inst::SGetPc { dst, .. } => has(*dst, 2),
        Inst::SLoadDword { dst, count, .. } | Inst::SBufferLoadDword { dst, count, .. } => {
            has(*dst, *count)
        }
        Inst::VCmp { dst, .. } => dst.is_some_and(|d| has(d, 1)),
        Inst::VCmpx { .. } => false,
        Inst::Valu { sdst: Some(d), .. } => has(*d, 2),
        Inst::Vop3Mod { inner, .. } | Inst::LaneMod { inner, .. } => scalar_write(inner, r),
        i => !(vector_only(i) || touches_no_register(i)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::trace_descriptors;

    /// `insts` one dword each, so a branch target is an index; an odd mask
    /// register makes it a wave32 program.
    fn program(insts: Vec<Inst>) -> Vec<DecodedInst> {
        insts
            .into_iter()
            .chain([
                Inst::SAndSaveExecB64 {
                    dst: 41,
                    src0: Operand::VccLo,
                },
                Inst::SEndpgm,
            ])
            .enumerate()
            .map(|(pc, inst)| DecodedInst {
                pc,
                len_dw: 1,
                inst,
            })
            .collect()
    }

    fn load(dst: u8, vaddr: u8, offset: u16) -> Inst {
        Inst::BufferLoad {
            dst,
            count: 1,
            vaddr,
            srsrc: 4,
            soffset: Operand::InlineInt(0),
            offset,
            offen: false,
            idxen: true,
            typed_format: None,
        }
    }

    fn times32(dst: u8, src: u8) -> Inst {
        Inst::VLshlRevB32 {
            dst,
            shift: Operand::InlineInt(5),
            src: Operand::Vgpr(src),
        }
    }

    fn mov(dst: u8, src0: Operand) -> Inst {
        Inst::SMovB32 { dst, src0 }
    }

    /// Stores through the V# at `v0` of the table `s[10:11]`.
    fn store() -> Vec<Inst> {
        vec![
            Inst::VReadFirstLaneB32 { dst: 20, src: 0 },
            Inst::SLoadDword {
                dst: 20,
                count: 4,
                sbase: 10,
                offset: 0,
                soffset: Some(20),
            },
            Inst::BufferStore {
                vdata: 3,
                count: 1,
                vaddr: 1,
                srsrc: 20,
                soffset: Operand::InlineInt(0),
                offset: 0,
                offen: false,
                idxen: true,
                typed_format: None,
            },
        ]
    }

    fn picked(insts: Vec<Inst>) -> Option<Pick> {
        let p = program(insts);
        let uses = trace_descriptors(&p);
        let at = p
            .iter()
            .find(|d| matches!(d.inst, Inst::BufferStore { .. }))
            .expect("a store")
            .pc;
        trace_picks(&p, &uses, |u| u.pc == at)
            .remove(&at)
            .expect("a V# from a table")
    }

    #[test]
    fn a_masked_field_of_a_record_is_followed() {
        let mut p = vec![
            load(8, 23, 60),
            Inst::VAndB32 {
                dst: 8,
                src0: Operand::Literal(0xff_ffff),
                src1: Operand::Vgpr(8),
            },
            times32(0, 8),
        ];
        p.extend(store());
        let pick = picked(p).expect("followed");
        assert_eq!(pick.fields.len(), 1);
        let f = &pick.fields[0];
        assert_eq!((f.records.clone(), f.at), (Origin::User(4), 60));
        assert_eq!(f.offset(0xab00_0003), 0x60);
        assert_eq!(pick.range, None);
    }

    #[test]
    fn lanes_turned_on_again_keep_what_all_of_them_wrote() {
        // Written, then some lanes off and all on again.
        let mut p = vec![
            load(8, 23, 60),
            times32(0, 8),
            mov(13, Operand::ExecLo),
            Inst::VCmpx {
                op: CmpOp::Eq,
                ty: crate::rdna2::CmpType::U32,
                src0: Operand::InlineInt(1),
                src1: Operand::Vgpr(9),
            },
            mov(126, Operand::Sgpr(13)),
        ];
        p.extend(store());
        assert!(picked(p).is_some());
    }

    #[test]
    fn a_write_under_fewer_lanes_is_not_what_the_others_hold() {
        let mut p = vec![
            load(8, 23, 60),
            times32(0, 8),
            mov(13, Operand::ExecLo),
            Inst::VCmpx {
                op: CmpOp::Eq,
                ty: crate::rdna2::CmpType::U32,
                src0: Operand::InlineInt(1),
                src1: Operand::Vgpr(9),
            },
            load(8, 23, 64),
            times32(0, 8),
            mov(126, Operand::Sgpr(13)),
        ];
        p.extend(store());
        assert_eq!(picked(p), None);
    }

    #[test]
    fn either_way_into_a_place_counts() {
        // s_cbranch_scc1 over the second write: one field or the other.
        let mut p = vec![
            load(8, 23, 60),
            times32(0, 8),
            Inst::SCBranchScc {
                on_one: true,
                target_dw: 5,
            },
            load(8, 23, 64),
            times32(0, 8),
        ];
        p.extend(store());
        let mut at: Vec<u32> = picked(p)
            .expect("followed")
            .fields
            .iter()
            .map(|f| f.at)
            .collect();
        at.sort_unstable();
        assert_eq!(at, [60, 64]);
    }

    #[test]
    fn a_computed_index_is_not_followed() {
        let mut p = vec![
            load(8, 23, 60),
            Inst::VAddU32 {
                dst: 8,
                src0: Operand::Vgpr(8),
                src1: Operand::Vgpr(9),
            },
            times32(0, 8),
        ];
        p.extend(store());
        assert_eq!(picked(p), None);
    }

    #[test]
    fn a_loop_over_the_records_gives_their_range() {
        let add = |dst, a, b| Inst::Salu {
            op: SaluOp::AddI32,
            dst,
            src0: a,
            src1: b,
        };
        let search = |count: u8| {
            let mut p = vec![
                mov(13, Operand::InlineInt(0)),
                Inst::VMovB32 {
                    dst: 23,
                    src0: Operand::InlineInt(-1),
                },
                add(12, Operand::Sgpr(13), Operand::Sgpr(6)),
                Inst::VMovB32 {
                    dst: 23,
                    src0: Operand::Sgpr(12),
                },
                add(13, Operand::Sgpr(13), Operand::InlineInt(1)),
                Inst::SCmp {
                    op: CmpOp::Ge,
                    ty: crate::rdna2::CmpType::U32,
                    src0: Operand::Sgpr(13),
                    src1: Operand::Sgpr(count),
                },
                Inst::SCBranchScc {
                    on_one: false,
                    target_dw: 2,
                },
                load(8, 23, 60),
                times32(0, 8),
            ];
            p.extend(store());
            picked(p).expect("followed").range
        };
        assert_eq!(search(7), Some((6, 7)));
        // Not what the dispatch passed: any record.
        assert_eq!(search(12), None);
    }

    /// `CSComputeSkinningPedVelocity`: a first loop over the records counts
    /// in `s13`, then the loop that finds each lane's record counts in it
    /// again. Without its range every record of the buffer was read, and the
    /// run counted as storing anywhere.
    #[test]
    fn a_counter_of_an_earlier_loop_still_gives_the_range() {
        let add = |dst, a, b| Inst::Salu {
            op: SaluOp::AddI32,
            dst,
            src0: a,
            src1: b,
        };
        let jump = |target_dw| Inst::SCBranchScc {
            on_one: false,
            target_dw,
        };
        let done = || Inst::SCmp {
            op: CmpOp::Ge,
            ty: crate::rdna2::CmpType::U32,
            src0: Operand::Sgpr(13),
            src1: Operand::Sgpr(7),
        };
        let found = |v| Inst::VMovB32 { dst: 23, src0: v };
        let search = |skip: usize| {
            let mut p = vec![
                jump(skip),
                mov(13, Operand::InlineInt(0)),
                add(14, Operand::Sgpr(13), Operand::Sgpr(6)),
                add(13, Operand::Sgpr(13), Operand::InlineInt(1)),
                done(),
                jump(2),
                mov(13, Operand::InlineInt(0)),
                found(Operand::InlineInt(-1)),
                add(12, Operand::Sgpr(13), Operand::Sgpr(6)),
                found(Operand::Sgpr(12)),
                add(13, Operand::Sgpr(13), Operand::InlineInt(1)),
                done(),
                jump(8),
                load(8, 23, 60),
                times32(0, 8),
            ];
            p.extend(store());
            picked(p).expect("followed").range
        };
        // Into the first loop's start: it goes on to the second's.
        assert_eq!(search(1), Some((6, 7)));
        // Past the second loop's start, with the first's count in `s13`.
        assert_eq!(search(7), None);
    }
}
