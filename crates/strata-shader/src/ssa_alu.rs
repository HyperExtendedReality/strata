//! Lowering of the generic RDNA2 ALU / control / memory instructions
//! (`Inst::Salu`, `Inst::Valu`, DPP / SDWA / VOP3 modifiers, sub-dword and
//! paired LDS, sub-dword global memory, `s_getpc`-relative constants, clocks
//! and hardware registers) into Strata's SSA IR.

use super::*;
#[path = "ssa_ext.rs"]
mod ext_lower;
use crate::alu::{AluOp, F16Bin, F16Un, I16Op, LaneMod, MaskOp, SaluOp, ValuOp, hwreg};

const TWO_PI: f32 = std::f32::consts::TAU;

// SPIR-V float controls apply to an entry point, not individual instructions.
// Accept writes proven to leave the current mode unchanged anywhere, and
// constant changes in the entry prefix (`mode_prefix_end`) that an
// entry-point execution mode can express; reject every other change until
// the IR can represent instruction-level mode changes and control-flow merges.
fn unchanged_mode_write(mode: u32, offset: u8, size: u8, value: Option<u32>) -> bool {
    let (offset, size) = (u32::from(offset), u32::from(size));
    if size == 0 || offset >= 32 || size > 32 - offset {
        return false;
    }
    let mask = u32::MAX.checked_shr(32 - size).unwrap_or(0) << offset;
    value.is_some_and(|v| ((v << offset) & mask) == (mode & mask))
}

/// `mode` with the constant `value` written to bits `[offset, offset+size)`,
/// or `None` for a dynamic value or an out-of-range field.
fn apply_mode_write(mode: u32, offset: u8, size: u8, value: Option<u32>) -> Option<u32> {
    let (offset, size) = (u32::from(offset), u32::from(size));
    if size == 0 || offset >= 32 || size > 32 - offset {
        return None;
    }
    let mask = u32::MAX.checked_shr(32 - size).unwrap_or(0) << offset;
    value.map(|v| (mode & !mask) | ((v << offset) & mask))
}

/// The fp16/fp64 rounding field of `MODE` (bits 2-3).
const FP16_64_ROUND: u32 = 0xc;

/// Whether a constant `MODE` write after the prologue, leaving `mode`, can be
/// taken under a shader entered in `entry`: only the fp16/fp64 rounding may
/// differ.
fn mid_shader_mode_accepted(entry: u32, mode: u32) -> bool {
    (mode & !FP16_64_ROUND) == (entry & !FP16_64_ROUND)
}

/// Whether `mode` can be expressed by SPIR-V entry-point float controls
/// (`spirv::float_control_modes`): round-to-nearest-even or toward-zero and
/// flush-all or preserve-all denormals for each width, with every bit above
/// the round/denorm fields (DX10 clamp, IEEE mode, exceptions) unchanged.
/// Round toward +/-infinity and input-only / output-only flushing have no
/// SPIR-V equivalent.
fn entry_mode_representable(mode: u32) -> bool {
    let fields_ok = [0u32, 2, 4, 6]
        .iter()
        .all(|&shift| matches!((mode >> shift) & 3, 0 | 3));
    fields_ok && (mode & !0xff) == (hwreg::MODE_DEFAULT & !0xff)
}

/// The pc of the first instruction after the entry prefix in which a constant `MODE` change applies
/// to the whole shader: the leading run of scalar instructions (no floating-point work, no
/// branches, no `exec` writes) that no branch targets, so it executes exactly once before any
/// instruction the mode affects. The prologue is the entry block "up to its first non-scalar
/// instruction"): the title's shaders load their constants (`s_load`, `s_and`) before they set the
/// mode, and a shorter prefix left 14 of their pipelines untranslated (run 219).
pub(super) fn mode_prefix_end(program: &[DecodedInst]) -> usize {
    let targets: BTreeSet<usize> = program.iter().filter_map(|d| is_branch(&d.inst)).collect();
    program
        .iter()
        .find(|d| {
            targets.contains(&d.pc)
                || !matches!(
                    d.inst,
                    Inst::SSetReg {
                        id: hwreg::MODE,
                        ..
                    } | Inst::SSetMode { .. }
                        | Inst::SNop
                        | Inst::SWaitcnt
                        | Inst::SHint { .. }
                        | Inst::SMovB32 { .. }
                        | Inst::SMovB64 { .. }
                        | Inst::SMovkI32 { .. }
                        | Inst::SAddkI32 { .. }
                        | Inst::SMulkI32 { .. }
                        | Inst::SAddU32 { .. }
                        | Inst::SSubU32 { .. }
                        | Inst::SMulI32 { .. }
                        | Inst::SAndB32 { .. }
                        | Inst::SOrB32 { .. }
                        | Inst::SXorB32 { .. }
                        | Inst::SLshlB32 { .. }
                        | Inst::SLshrB32 { .. }
                        | Inst::SCmp { .. }
                        | Inst::Salu { .. }
                        | Inst::SGetPc { .. }
                        | Inst::SGetReg { .. }
                        | Inst::SLoadDword { .. }
                        | Inst::SBufferLoadDword { .. }
                )
        })
        .map_or(usize::MAX, |d| d.pc)
}

/// Whether `inst` takes the generic path in [`Builder::lower_ext`].
pub(super) fn needs_ext(b: &Builder, inst: &Inst) -> bool {
    match inst {
        Inst::Salu { .. }
        | Inst::SSaveExec { .. }
        | Inst::SMask2 { .. }
        | Inst::SBitCmp { .. }
        | Inst::SCmp64 { .. }
        | Inst::SGetPc { .. }
        | Inst::SSetPc { .. }
        | Inst::SGetReg { .. }
        | Inst::SSetReg { .. }
        | Inst::SSetMode { .. }
        | Inst::SMemTime { .. }
        | Inst::SHint { .. }
        | Inst::Valu { .. }
        | Inst::VCmpx { .. }
        | Inst::LaneMod { .. }
        | Inst::Vop3Mod { .. }
        | Inst::DsLoad { .. }
        | Inst::DsStore { .. }
        | Inst::DsLoad2 { .. }
        | Inst::DsStore2 { .. }
        | Inst::DsAtomic { .. }
        | Inst::DsExchange2 { .. }
        | Inst::GlobalLoadSub { .. }
        | Inst::GlobalStoreSub { .. }
        | Inst::ConstData { .. }
        | Inst::Ext(_)
        | Inst::Unlowered { .. } => true,
        // 64-bit scalar logic on SGPR-pair data (pointers, bit sets), not
        // lane masks.
        Inst::SAndB64 { dst, src0, src1 }
        | Inst::SOrB64 { dst, src0, src1 }
        | Inst::SXorB64 { dst, src0, src1 }
        | Inst::SAndN2B64 { dst, src0, src1 }
        | Inst::SOrN2B64 { dst, src0, src1 } => {
            !is_mask_dst(*dst) && !b.is_mask_operand(*src0) && !b.is_mask_operand(*src1)
        }
        Inst::SMovB64 { dst, src0 } | Inst::SNotB64 { dst, src0 } => {
            !is_mask_dst(*dst) && !b.is_mask_operand(*src0)
        }
        Inst::VCmp { op, ty, .. } => !simple_cmp(*op, *ty),
        Inst::SLoadDword { sbase, count, .. } => {
            b.pc_rel.contains_key(sbase) || *count == 2 || b.may_read_code(*sbase)
        }
        // It may read the program's own table (`Builder::global_load_n`).
        Inst::GlobalLoad { .. } if b.code_table.is_some() => true,
        Inst::GlobalLoad { offset, count, .. } | Inst::GlobalStore { offset, count, .. } => {
            *offset < 0 || matches!(count, 2 | 3)
        }
        Inst::BufferLoad {
            count,
            typed_format: None,
            ..
        }
        | Inst::BufferStore {
            count,
            typed_format: None,
            ..
        } => matches!(count, 2 | 3),
        _ => false,
    }
}

fn is_mask_dst(dst: u8) -> bool {
    matches!(dst, 106 | 107 | 126 | 127)
}

/// Compares `SsaOp::Cmp` emits directly.
fn simple_cmp(op: CmpOp, ty: CmpType) -> bool {
    match ty {
        CmpType::U32 | CmpType::I32 => matches!(
            op,
            CmpOp::Eq | CmpOp::Ne | CmpOp::Lt | CmpOp::Le | CmpOp::Gt | CmpOp::Ge
        ),
        CmpType::F32 => !matches!(op, CmpOp::F | CmpOp::T | CmpOp::O | CmpOp::U | CmpOp::Class),
        _ => false,
    }
}

/// The dword words of [`Inst::ConstData`] blocks by dword index.
pub(super) fn const_words(program: &[DecodedInst]) -> HashMap<u32, u32> {
    let mut map = HashMap::default();
    for di in program {
        if let Inst::ConstData { words } = &di.inst {
            for (i, &w) in words.iter().enumerate() {
                map.insert((di.pc + i) as u32, w);
            }
        }
    }
    map
}

/// The constant data after a program that takes its own address
/// (`s_getpc_b64`), as its first dword's index and its words, without the
/// `s_code_end` padding. `None` for programs that cannot read it.
pub(super) fn code_table(program: &[DecodedInst]) -> Option<(u32, std::sync::Arc<[u32]>)> {
    const S_CODE_END: u32 = 0xBF9F_0000;
    if !program
        .iter()
        .any(|di| matches!(di.inst, Inst::SGetPc { .. }))
    {
        return None;
    }
    program.iter().find_map(|di| match &di.inst {
        Inst::ConstData { words } => {
            let len = words.iter().rposition(|&w| w != S_CODE_END)? + 1;
            Some((di.pc as u32, words[..len].into()))
        }
        _ => None,
    })
}

impl Builder {
    /// Follows `s_getpc_b64`-relative addresses through `s_add_u32` /
    /// `s_sub_u32` / `s_mov_b32` and forgets them when the SGPR is rewritten.
    pub(super) fn track_pc_rel(&mut self, inst: &Inst) {
        if self.pc_rel.is_empty() {
            return;
        }
        let konst = |o: Operand| match o {
            Operand::Literal(l) => Some(l),
            Operand::InlineInt(i) => Some(i as u32),
            _ => None,
        };
        let (dst, new) = match *inst {
            Inst::SAddU32 { dst, src0, src1 } | Inst::SSubU32 { dst, src0, src1 } => {
                let sub = matches!(inst, Inst::SSubU32 { .. });
                let base = match src0 {
                    Operand::Sgpr(s) => self.pc_rel.get(&s).copied(),
                    _ => None,
                };
                let n = match (base, konst(src1)) {
                    (Some(b), Some(c)) => Some(if sub {
                        b.wrapping_sub(c)
                    } else {
                        b.wrapping_add(c)
                    }),
                    _ => None,
                };
                (dst, n)
            }
            Inst::SMovB32 {
                dst,
                src0: Operand::Sgpr(s),
            } => (dst, self.pc_rel.get(&s).copied()),
            Inst::SMovB32 { dst, .. }
            | Inst::SMovkI32 { dst, .. }
            | Inst::SAddkI32 { dst, .. }
            | Inst::SMulkI32 { dst, .. }
            | Inst::SMulI32 { dst, .. }
            | Inst::SAndB32 { dst, .. }
            | Inst::SOrB32 { dst, .. }
            | Inst::SXorB32 { dst, .. }
            | Inst::SLshlB32 { dst, .. }
            | Inst::SLshrB32 { dst, .. }
            | Inst::SLoadDword { dst, .. }
            | Inst::SBufferLoadDword { dst, .. }
            | Inst::VReadFirstLaneB32 { dst, .. } => (dst, None),
            // s_addc_u32 on the high half keeps the pair's address.
            Inst::Salu {
                op: SaluOp::AddcU32,
                ..
            } => return,
            Inst::Salu { dst, .. } => (dst, None),
            _ => return,
        };
        match new {
            Some(v) => {
                self.pc_rel.insert(dst, v);
            }
            None => {
                self.pc_rel.remove(&dst);
            }
        }
    }

    pub(in crate::ssa) fn e(&mut self, ty: Ty, op: SsaOp) -> ValueId {
        let blk = self.cur_block;
        self.m.emit(blk, ty, op)
    }

    pub(in crate::ssa) fn alu(&mut self, ty: Ty, op: AluOp, args: &[ValueId]) -> ValueId {
        self.e(
            ty,
            SsaOp::Alu {
                op,
                args: args.to_vec(),
            },
        )
    }

    pub(in crate::ssa) fn k(&mut self, v: u32) -> ValueId {
        self.konst(v)
    }

    fn kb(&mut self, v: bool) -> ValueId {
        self.e(Ty::Bool, SsaOp::ConstBool(v))
    }

    pub(in crate::ssa) fn add(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::AddU32(a, b))
    }

    pub(in crate::ssa) fn sub(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::SubU32(a, b))
    }

    pub(in crate::ssa) fn and(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::AndU32(a, b))
    }

    pub(in crate::ssa) fn andk(&mut self, a: ValueId, m: u32) -> ValueId {
        let m = self.k(m);
        self.and(a, m)
    }

    pub(in crate::ssa) fn or(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::OrU32(a, b))
    }

    fn xor(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::XorU32(a, b))
    }

    fn not(&mut self, a: ValueId) -> ValueId {
        self.alu(Ty::U32, AluOp::Not, &[a])
    }

    pub(in crate::ssa) fn shl(&mut self, a: ValueId, s: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::ShlU32(a, s))
    }

    pub(in crate::ssa) fn shlk(&mut self, a: ValueId, s: u32) -> ValueId {
        let s = self.k(s);
        self.shl(a, s)
    }

    pub(in crate::ssa) fn shr(&mut self, a: ValueId, s: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::LshrU32(a, s))
    }

    pub(in crate::ssa) fn shrk(&mut self, a: ValueId, s: u32) -> ValueId {
        let s = self.k(s);
        self.shr(a, s)
    }

    fn sar(&mut self, a: ValueId, s: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::AshrI32(a, s))
    }

    pub(in crate::ssa) fn mul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::MulU32(a, b))
    }

    pub(in crate::ssa) fn sel(&mut self, cond: ValueId, t: ValueId, f: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::SelectU32 { cond, t, f })
    }

    pub(in crate::ssa) fn cmpu(&mut self, op: CmpOp, a: ValueId, b: ValueId) -> ValueId {
        self.e(
            Ty::Bool,
            SsaOp::Cmp {
                op,
                ty: CmpType::U32,
                a,
                b,
            },
        )
    }

    fn cmps(&mut self, op: CmpOp, a: ValueId, b: ValueId) -> ValueId {
        self.e(
            Ty::Bool,
            SsaOp::Cmp {
                op,
                ty: CmpType::I32,
                a,
                b,
            },
        )
    }

    fn cmpf(&mut self, op: CmpOp, a: ValueId, b: ValueId) -> ValueId {
        self.e(
            Ty::Bool,
            SsaOp::Cmp {
                op,
                ty: CmpType::F32,
                a,
                b,
            },
        )
    }

    pub(in crate::ssa) fn nz(&mut self, a: ValueId) -> ValueId {
        let z = self.k(0);
        self.cmpu(CmpOp::Ne, a, z)
    }

    pub(in crate::ssa) fn eqk(&mut self, a: ValueId, v: u32) -> ValueId {
        let z = self.k(v);
        self.cmpu(CmpOp::Eq, a, z)
    }

    pub(in crate::ssa) fn lnot(&mut self, a: ValueId) -> ValueId {
        self.e(Ty::Bool, SsaOp::LogicalNot(a))
    }

    pub(in crate::ssa) fn land(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::Bool, SsaOp::LogicalAnd(a, b))
    }

    pub(in crate::ssa) fn lor(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::Bool, SsaOp::LogicalOr(a, b))
    }

    fn b2u(&mut self, c: ValueId) -> ValueId {
        let one = self.k(1);
        let zero = self.k(0);
        self.sel(c, one, zero)
    }

    pub(in crate::ssa) fn bfe(&mut self, src: ValueId, offset: u32, width: u32) -> ValueId {
        let (o, w) = (self.k(offset), self.k(width));
        self.e(
            Ty::U32,
            SsaOp::BfeU32 {
                src,
                offset: o,
                width: w,
            },
        )
    }

    pub(in crate::ssa) fn sbfe(&mut self, src: ValueId, offset: u32, width: u32) -> ValueId {
        let (o, w) = (self.k(offset), self.k(width));
        self.e(
            Ty::U32,
            SsaOp::BfeI32 {
                src,
                offset: o,
                width: w,
            },
        )
    }

    fn umin(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.alu(Ty::U32, AluOp::UMin, &[a, b])
    }

    fn umax(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.alu(Ty::U32, AluOp::UMax, &[a, b])
    }

    fn smin(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.alu(Ty::U32, AluOp::SMin, &[a, b])
    }

    fn smax(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.alu(Ty::U32, AluOp::SMax, &[a, b])
    }

    fn popc(&mut self, a: ValueId) -> ValueId {
        self.alu(Ty::U32, AluOp::BitCount, &[a])
    }

    /// Bits `[0, n)` set, `n` in `0..=32`.
    fn low_mask(&mut self, n: ValueId) -> ValueId {
        let ones = self.k(u32::MAX);
        let zero = self.k(0);
        self.e(
            Ty::U32,
            SsaOp::BfeU32 {
                src: ones,
                offset: zero,
                width: n,
            },
        )
    }

    /// `x == 0 ? -1 : 31 - msb(x)`: leading zeros as `s_flbit` counts them.
    fn clz_or_neg(&mut self, x: ValueId) -> ValueId {
        let msb = self.alu(Ty::U32, AluOp::FindUMsb, &[x]);
        let k31 = self.k(31);
        let n = self.sub(k31, msb);
        let isz = self.eqk(x, 0);
        let neg = self.k(u32::MAX);
        self.sel(isz, neg, n)
    }

    pub(in crate::ssa) fn u2f(&mut self, a: ValueId) -> ValueId {
        self.e(Ty::F32, SsaOp::BitcastU32ToF32(a))
    }

    pub(in crate::ssa) fn f2u(&mut self, a: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::BitcastF32ToU32(a))
    }

    pub(in crate::ssa) fn fk(&mut self, v: f32) -> ValueId {
        self.konst_f(v)
    }

    pub(in crate::ssa) fn fadd(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::F32, SsaOp::AddF32(a, b))
    }

    pub(in crate::ssa) fn fmul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::F32, SsaOp::MulF32(a, b))
    }

    pub(in crate::ssa) fn fmin(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::F32, SsaOp::MinF32(a, b))
    }

    pub(in crate::ssa) fn fmax(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.e(Ty::F32, SsaOp::MaxF32(a, b))
    }

    fn fclamp(&mut self, x: ValueId, lo: f32, hi: f32) -> ValueId {
        // The lower bound first: a NaN gives it, as DX10_CLAMP does.
        let (l, h) = (self.fk(lo), self.fk(hi));
        let m = self.fmax(x, l);
        self.fmin(m, h)
    }

    fn fma(&mut self, a: ValueId, b: ValueId, c: ValueId) -> ValueId {
        self.e(Ty::F32, SsaOp::FmaF32(a, b, c))
    }

    /// `a * b + c` where a zero factor gives `c` (DX9 legacy multiply).
    fn fma_legacy(&mut self, a: ValueId, b: ValueId, c: ValueId) -> ValueId {
        let p = self.e(Ty::F32, SsaOp::MulLegacyF32(a, b));
        self.fadd(p, c)
    }

    fn fsel(&mut self, c: ValueId, t: ValueId, f: ValueId) -> ValueId {
        let (tu, fu) = (self.f2u(t), self.f2u(f));
        let r = self.sel(c, tu, fu);
        self.u2f(r)
    }

    /// Low (or, with `high`, upper) half as an f16, widened to f32.
    pub(in crate::ssa) fn half(&mut self, a: ValueId, high: bool) -> ValueId {
        let v = if high { self.shrk(a, 16) } else { a };
        self.e(Ty::F32, SsaOp::HalfToF32(v))
    }

    /// `f` as an f16 in the low 16 bits (upper bits zero).
    pub(in crate::ssa) fn half_bits(&mut self, f: ValueId) -> ValueId {
        let z = self.fk(0.0);
        let p = self.e(Ty::U32, SsaOp::PackHalf2x16(f, z));
        self.andk(p, 0xffff)
    }

    /// `f` as the f16 the program's rounding mode gives, still an f32. Packing
    /// alone rounds toward zero on AMD's Windows driver, which offers no
    /// control over it: that darkens what a shader keeps as halves from frame
    /// to frame.
    pub(super) fn half_rounded(&mut self, f: ValueId) -> ValueId {
        if (self.float_mode >> 2) & 3 == 3 {
            return self.toward_zero_f16(f);
        }
        let near = self.alu(Ty::F32, AluOp::QuantizeF16, &[f]);
        // That gives 0 for what is a denormal as an f16. Half a step more, and
        // packing it toward zero is to nearest (away from zero from half way).
        let bits = self.f2u(f);
        let mag = self.andk(bits, 0x7fff_ffff);
        let normal = self.k(0x3880_0000);
        let small = self.cmpu(CmpOp::Lt, mag, normal);
        let sign = self.andk(bits, 0x8000_0000);
        let half = self.k(0x3300_0000);
        let half = self.or(sign, half);
        let half = self.u2f(half);
        let up = self.fadd(f, half);
        self.fsel(small, up, near)
    }

    /// The f32 nearest `f`, toward zero, that is an f16 too.
    fn toward_zero_f16(&mut self, f: ValueId) -> ValueId {
        let bits = self.f2u(f);
        let cut = self.andk(bits, 0xffff_e000);
        let mag = self.andk(bits, 0x7fff_ffff);
        let (max, inf) = (self.k(0x477f_e000), self.k(0x7f80_0000));
        let over = self.cmpu(CmpOp::Gt, mag, max);
        let finite = self.cmpu(CmpOp::Lt, mag, inf);
        let over = self.land(over, finite);
        let sign = self.andk(bits, 0x8000_0000);
        let top = self.or(sign, max);
        let r = self.sel(over, top, cut);
        self.u2f(r)
    }

    pub(in crate::ssa) fn pack64(&mut self, lo: ValueId, hi: ValueId) -> ValueId {
        self.e(Ty::U64, SsaOp::PackU64 { lo, hi })
    }

    pub(in crate::ssa) fn lo64(&mut self, v: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::UnpackLoU64(v))
    }

    fn hi64(&mut self, v: ValueId) -> ValueId {
        self.e(Ty::U32, SsaOp::UnpackHiU64(v))
    }

    pub(in crate::ssa) fn k64(&mut self, v: u64) -> ValueId {
        let (lo, hi) = (self.k(v as u32), self.k((v >> 32) as u32));
        self.pack64(lo, hi)
    }

    fn zext64(&mut self, a: ValueId) -> ValueId {
        self.alu(Ty::U64, AluOp::UConvert64, &[a])
    }

    fn nz64(&mut self, a: ValueId) -> ValueId {
        let z = self.k64(0);
        let eq = self.alu(Ty::Bool, AluOp::Eq64, &[a, z]);
        self.lnot(eq)
    }

    fn sel64(&mut self, c: ValueId, t: ValueId, f: ValueId) -> ValueId {
        let (tl, th, fl, fh) = (self.lo64(t), self.hi64(t), self.lo64(f), self.hi64(f));
        let lo = self.sel(c, tl, fl);
        let hi = self.sel(c, th, fh);
        self.pack64(lo, hi)
    }

    fn set_scc_nz(&mut self, r: ValueId) {
        self.scc = self.nz(r);
    }

    /// Writes a 32-bit SGPR, dropping lane-mask / pc-relative views of it.
    pub(in crate::ssa) fn write_sgpr(&mut self, dst: u8, v: ValueId) {
        self.write_scalar(dst, v);
        // The upper half of a wave64 mask; a wave32 mask has none.
        if dst > 0 && self.m.stage_config.console_wave != 32 {
            self.mask_lanes.remove(&(dst - 1));
        }
        self.pc_rel.remove(&dst);
    }

    pub(super) fn is_mask_operand(&self, op: Operand) -> bool {
        match op {
            Operand::VccLo | Operand::VccHi | Operand::ExecLo | Operand::ExecHi => true,
            Operand::Sgpr(s) => self.mask_lanes.contains_key(&s),
            _ => false,
        }
    }

    /// A 64-bit scalar operand: a lane mask's bits (ballot), an SGPR pair,
    /// or a constant (inline integers sign-extend, literals zero-extend).
    fn read_u64(&mut self, op: Operand) -> ValueId {
        match op {
            Operand::VccLo | Operand::VccHi => self.ensure_vcc_ballot64(),
            Operand::ExecLo | Operand::ExecHi => {
                let e = self.exec_lane;
                self.e(Ty::U64, SsaOp::WaveBallot64(e))
            }
            Operand::Sgpr(s) if self.mask_lanes.contains_key(&s) => {
                let m = self.mask_lanes[&s];
                self.e(Ty::U64, SsaOp::WaveBallot64(m))
            }
            Operand::Sgpr(s) => {
                let lo = self.read_sgpr(s);
                let hi = self.read_sgpr(s.wrapping_add(1));
                self.pack64(lo, hi)
            }
            Operand::InlineInt(i) => self.k64(i as i64 as u64),
            Operand::Literal(l) | Operand::InlineFloat(l) => self.k64(u64::from(l)),
            Operand::Vgpr(v) => {
                let lo = self.read_vgpr(v);
                let hi = self.read_vgpr(v.wrapping_add(1));
                self.pack64(lo, hi)
            }
            Operand::Scc => {
                let s = self.scc;
                let u = self.b2u(s);
                self.zext64(u)
            }
            Operand::M0 => {
                let m0 = self.read_sgpr(124);
                self.zext64(m0)
            }
        }
    }

    /// The lane mask in a register pair last written as a number: this lane's bit
    /// of it. The console has one value per register. It read as every lane here, so `s_cselect_b64 s, exec, 0` was a full
    /// mask whatever SCC said: the light clustering dropped each light it had
    /// found.
    pub(super) fn lane_of_number(&mut self, s: u8) -> ValueId {
        let lo = self.read_sgpr(s);
        if self.m.stage_config.console_wave == 32 {
            return self.own_bit_u32(lo);
        }
        let hi = self.read_sgpr(s.wrapping_add(1));
        let bits = self.pack64(lo, hi);
        self.alu(Ty::Bool, AluOp::LaneBit, &[bits])
    }

    /// Writes a 64-bit scalar result: VCC / EXEC take it as lane bits.
    fn write_u64(&mut self, dst: u8, v: ValueId) {
        if is_mask_dst(dst) {
            let bit = self.alu(Ty::Bool, AluOp::LaneBit, &[v]);
            self.write_mask_lane(dst, bit);
            return;
        }
        let (lo, hi) = (self.lo64(v), self.hi64(v));
        self.write_sgpr(dst, lo);
        self.write_sgpr(dst.wrapping_add(1), hi);
    }

    /// A 64-bit vector operand (VGPR pair, SGPR pair or constant).
    fn read_v64(&mut self, op: Operand) -> ValueId {
        match op {
            Operand::Sgpr(s) => {
                let lo = self.read_sgpr(s);
                let hi = self.read_sgpr(s.wrapping_add(1));
                self.pack64(lo, hi)
            }
            other => self.read_u64(other),
        }
    }

    fn write_vgpr64(&mut self, dst: u8, v: ValueId) {
        let (lo, hi) = (self.lo64(v), self.hi64(v));
        self.write_vgpr(dst, lo);
        self.write_vgpr(dst.wrapping_add(1), hi);
    }

    /// Combines two lane bits with a [`MaskOp`] (`a` = source, `b` = EXEC).
    pub(super) fn mask_op(&mut self, op: MaskOp, a: ValueId, b: ValueId) -> ValueId {
        match op {
            MaskOp::And => self.land(a, b),
            MaskOp::Or => self.lor(a, b),
            MaskOp::Xor => self.e(Ty::Bool, SsaOp::LogicalXor(a, b)),
            MaskOp::AndN2 => {
                let nb = self.lnot(b);
                self.land(a, nb)
            }
            MaskOp::OrN2 => {
                let nb = self.lnot(b);
                self.lor(a, nb)
            }
            MaskOp::Nand => {
                let r = self.land(a, b);
                self.lnot(r)
            }
            MaskOp::Nor => {
                let r = self.lor(a, b);
                self.lnot(r)
            }
            MaskOp::Xnor => {
                let r = self.e(Ty::Bool, SsaOp::LogicalXor(a, b));
                self.lnot(r)
            }
            MaskOp::AndN1 => {
                let na = self.lnot(a);
                self.land(na, b)
            }
            MaskOp::OrN1 => {
                let na = self.lnot(a);
                self.lor(na, b)
            }
        }
    }

    /// The same combination on 64-bit data.
    fn mask_op64(&mut self, op: MaskOp, a: ValueId, b: ValueId) -> ValueId {
        let not = |s: &mut Self, v| s.alu(Ty::U64, AluOp::Not64, &[v]);
        match op {
            MaskOp::And => self.alu(Ty::U64, AluOp::And64, &[a, b]),
            MaskOp::Or => self.alu(Ty::U64, AluOp::Or64, &[a, b]),
            MaskOp::Xor => self.alu(Ty::U64, AluOp::Xor64, &[a, b]),
            MaskOp::AndN2 => {
                let nb = not(self, b);
                self.alu(Ty::U64, AluOp::And64, &[a, nb])
            }
            MaskOp::OrN2 => {
                let nb = not(self, b);
                self.alu(Ty::U64, AluOp::Or64, &[a, nb])
            }
            MaskOp::Nand => {
                let r = self.alu(Ty::U64, AluOp::And64, &[a, b]);
                not(self, r)
            }
            MaskOp::Nor => {
                let r = self.alu(Ty::U64, AluOp::Or64, &[a, b]);
                not(self, r)
            }
            MaskOp::Xnor => {
                let r = self.alu(Ty::U64, AluOp::Xor64, &[a, b]);
                not(self, r)
            }
            MaskOp::AndN1 => {
                let na = not(self, a);
                self.alu(Ty::U64, AluOp::And64, &[na, b])
            }
            MaskOp::OrN1 => {
                let na = not(self, a);
                self.alu(Ty::U64, AluOp::Or64, &[na, b])
            }
        }
    }

    /// `n` dwords from `addr + byte_offset`, as separate values.
    pub(super) fn bda_load_n(&mut self, addr: ValueId, byte_offset: u32, n: u8) -> Vec<ValueId> {
        if n == 4 {
            let v = self.e(
                Ty::U32x4,
                SsaOp::BdaLoad {
                    addr,
                    byte_offset,
                    count: 4,
                },
            );
            return (0..4)
                .map(|k| self.e(Ty::U32, SsaOp::ExtractLane(v, k)))
                .collect();
        }
        (0..u32::from(n))
            .map(|k| {
                self.e(
                    Ty::U32,
                    SsaOp::BdaLoad {
                        addr,
                        byte_offset: byte_offset + 4 * k,
                        count: 1,
                    },
                )
            })
            .collect()
    }

    /// As [`Builder::bda_load_n`] for the lanes EXEC has on, from the table
    /// after the program's code where the address lies in it. `s_getpc_b64`
    /// gives a byte offset in the code here, and no title memory lies below 4
    /// GiB, so such an address has a high half of 0.
    pub(super) fn global_load_n(&mut self, addr: ValueId, byte_offset: u32, n: u8) -> Vec<ValueId> {
        if self.code_table.is_none() {
            return self.load_where(None, |b| b.bda_load_n(addr, byte_offset, n));
        }
        let (inside, words) = self.code_dwords(addr, byte_offset, n);
        let outside = self.lnot(inside);
        let memory = self.load_where(Some(outside), |b| b.bda_load_n(addr, byte_offset, n));
        words
            .into_iter()
            .zip(memory)
            .map(|(word, m)| self.sel(inside, word, m))
            .collect()
    }

    /// Whether the address in the SGPR pair `sbase` may lie in the program's
    /// own table, at a place only known when it runs.
    fn may_read_code(&self, sbase: u8) -> bool {
        self.code_table.is_some()
            && match self.sgpr.get(&sbase) {
                Some(v) => self.m.from_code.contains(v),
                None => self
                    .local_slots
                    .get(&LoopReg::S(sbase))
                    .is_some_and(|slot| self.m.from_code_slots.contains(slot)),
            }
    }

    /// As [`Self::global_load_n`] for a scalar load: its result is every
    /// lane's, whatever EXEC is. (Read as title memory, the neighbour
    /// offsets of the title's cloud rebuild were all 0: each texel looked at
    /// itself 17 times and none beside a near object found the sky's.)
    fn scalar_code_load(&mut self, addr: ValueId, byte_offset: u32, n: u8) -> Vec<ValueId> {
        let (inside, words) = self.code_dwords(addr, byte_offset, n);
        let outside = self.lnot(inside);
        let all = std::mem::replace(&mut self.exec_is_all_true, true);
        let memory = self.load_where(Some(outside), |b| b.bda_load_n(addr, byte_offset, n));
        self.exec_is_all_true = all;
        words
            .into_iter()
            .zip(memory)
            .map(|(word, m)| self.sel(inside, word, m))
            .collect()
    }

    /// Whether `addr + byte_offset` lies in the table after the program's
    /// code, and the `n` dwords there (its last one past its end).
    fn code_dwords(&mut self, addr: ValueId, byte_offset: u32, n: u8) -> (ValueId, Vec<ValueId>) {
        let (first, table) = self.code_table.clone().expect("asked by the caller");
        let (lo, hi) = (self.lo64(addr), self.hi64(addr));
        let low = self.eqk(hi, 0);
        let start = self.k((first * 4).wrapping_sub(byte_offset));
        let rel = self.sub(lo, start);
        let last = self.k(table.len() as u32 - 1);
        let len = self.k(table.len() as u32);
        let two = self.k(2);
        let base = self.shr(rel, two);
        // Judged by the first dword: a load does not straddle the table's start.
        let below = self.cmpu(CmpOp::Lt, base, len);
        let inside = self.land(low, below);
        let words = (0..u32::from(n))
            .map(|k| {
                let k = self.k(k);
                let at = self.add(base, k);
                let index = self.umin(at, last);
                self.e(
                    Ty::U32,
                    SsaOp::CodeDword {
                        table: table.clone(),
                        index,
                    },
                )
            })
            .collect();
        (inside, words)
    }

    /// Stores `vals` at `addr + byte_offset`, one dword each unless four.
    pub(super) fn bda_store_n(&mut self, addr: ValueId, byte_offset: u32, vals: Vec<ValueId>) {
        if vals.len() == 4 || vals.len() == 1 {
            self.e(
                Ty::U32,
                SsaOp::BdaStore {
                    addr,
                    byte_offset,
                    values: vals,
                },
            );
            return;
        }
        for (k, v) in vals.into_iter().enumerate() {
            self.e(
                Ty::U32,
                SsaOp::BdaStore {
                    addr,
                    byte_offset: byte_offset + 4 * k as u32,
                    values: vec![v],
                },
            );
        }
    }

    /// `addr + offset` for a signed byte offset (non-negative ones stay in
    /// `BdaLoad::byte_offset`).
    fn offset_addr(&mut self, addr: ValueId, offset: i32) -> (ValueId, u32) {
        if offset >= 0 {
            return (addr, offset as u32);
        }
        let off = self.k64(offset as i64 as u64);
        (self.e(Ty::U64, SsaOp::AddU64(addr, off)), 0)
    }

    /// Runs `body` only in lanes EXEC enables and returns its value there
    /// (`0` elsewhere) through a phi.
    pub(super) fn guarded_value(&mut self, body: impl FnOnce(&mut Self) -> ValueId) -> ValueId {
        if self.exec_is_all_true {
            return body(self);
        }
        let zero = self.k(0);
        let head = self.cur_block;
        let then = self.m.new_block();
        let merge = self.m.new_block();
        self.m.blocks[head].term = Terminator::BranchCond {
            cond: self.exec_lane,
            true_block: then,
            false_block: merge,
            merge_block: merge,
        };
        self.cur_block = then;
        let v = body(self);
        let end = self.cur_block;
        self.m.blocks[end].term = Terminator::Branch(merge);
        self.cur_block = merge;
        self.e(
            Ty::U32,
            SsaOp::Phi {
                incoming: vec![(end, v), (head, zero)],
            },
        )
    }

    fn lds_addr(&mut self, addr: u8, offset: u32) -> ValueId {
        let base = self.read_vgpr(addr);
        if offset == 0 {
            base
        } else {
            let o = self.k(offset);
            self.add(base, o)
        }
    }

    /// Replaces the `bytes`-wide field at byte address `ea` of LDS (or, with
    /// `bda`, of global memory) with the low bits of `val`, atomically within
    /// its dword.
    pub(super) fn store_sub_dword(
        &mut self,
        ea: ValueId,
        val: ValueId,
        bytes: u8,
        bda: Option<ValueId>,
    ) {
        let lo_bits = if bda.is_some() { self.lo64(ea) } else { ea };
        let byte = self.andk(lo_bits, 4 - u32::from(bytes));
        let sh = self.shlk(byte, 3);
        let km = self.k(if bytes == 1 { 0xff } else { 0xffff });
        let field = self.shl(km, sh);
        let v = self.and(val, km);
        let set = self.shl(v, sh);
        let aligned = bda.unwrap_or_else(|| self.andk(ea, !3));
        self.alu(
            Ty::U32,
            AluOp::Rmw {
                lds: bda.is_none(),
                kind: crate::ext::AtomicKind::Cas(crate::ext::CasOp::MskOr),
                wide: false,
            },
            &[aligned, field, set],
        );
    }

    /// The lane bit of an IEEE class test (`v_cmp_class`): `bits` the value,
    /// `mask` the class mask, for a format with `exp_bits`/`mant_bits`.
    fn class_test(
        &mut self,
        bits: ValueId,
        mask: ValueId,
        exp_bits: u32,
        mant_bits: u32,
    ) -> ValueId {
        let exp_max = (1u32 << exp_bits) - 1;
        let exp = self.bfe(bits, mant_bits, exp_bits);
        let mant = self.bfe(bits, 0, mant_bits);
        let sign = self.bfe(bits, mant_bits + exp_bits, 1);
        let neg = self.nz(sign);
        let e_max = self.eqk(exp, exp_max);
        let e_zero = self.eqk(exp, 0);
        let m_zero = self.eqk(mant, 0);
        let m_nz = self.lnot(m_zero);
        let is_nan = self.land(e_max, m_nz);
        let is_inf = self.land(e_max, m_zero);
        let is_zero = self.land(e_zero, m_zero);
        let is_den = self.land(e_zero, m_nz);
        let quiet_bit = self.bfe(bits, mant_bits - 1, 1);
        let quiet = self.nz(quiet_bit);
        let pick = |s: &mut Self, c: ValueId, n: u32, p: u32| {
            let (kn, kp) = (s.k(n), s.k(p));
            s.sel(c, kn, kp)
        };
        let normal_idx = pick(self, neg, 3, 8);
        let den_idx = pick(self, neg, 4, 7);
        let zero_idx = pick(self, neg, 5, 6);
        let inf_idx = pick(self, neg, 2, 9);
        let nan_idx = pick(self, quiet, 1, 0);
        let mut idx = normal_idx;
        idx = self.sel(is_den, den_idx, idx);
        idx = self.sel(is_zero, zero_idx, idx);
        idx = self.sel(is_inf, inf_idx, idx);
        idx = self.sel(is_nan, nan_idx, idx);
        let s = self.shr(mask, idx);
        let bit = self.andk(s, 1);
        self.nz(bit)
    }

    /// A VOPC / VOP3 compare's lane bit.
    fn cmp_lane(&mut self, op: CmpOp, ty: CmpType, src0: Operand, src1: Operand) -> ValueId {
        if matches!(op, CmpOp::F | CmpOp::T) {
            return self.kb(op == CmpOp::T);
        }
        match ty {
            CmpType::F64 => self.cmp_f64(op, src0, src1),
            CmpType::I64 | CmpType::U64 => {
                let (a, b) = if ty == CmpType::I64 {
                    (self.read_i64(src0), self.read_i64(src1))
                } else {
                    (self.read_v64(src0), self.read_v64(src1))
                };
                let lt = if ty == CmpType::I64 {
                    AluOp::SLt64
                } else {
                    AluOp::ULt64
                };
                match op {
                    CmpOp::Lt => self.alu(Ty::Bool, lt, &[a, b]),
                    CmpOp::Gt => self.alu(Ty::Bool, lt, &[b, a]),
                    CmpOp::Le => {
                        let g = self.alu(Ty::Bool, lt, &[b, a]);
                        self.lnot(g)
                    }
                    CmpOp::Ge => {
                        let l = self.alu(Ty::Bool, lt, &[a, b]);
                        self.lnot(l)
                    }
                    CmpOp::Eq => self.alu(Ty::Bool, AluOp::Eq64, &[a, b]),
                    _ => {
                        let e = self.alu(Ty::Bool, AluOp::Eq64, &[a, b]);
                        self.lnot(e)
                    }
                }
            }
            CmpType::I16 | CmpType::U16 => {
                let a = self.read_op_u32(src0);
                let b = self.read_op_u32(src1);
                let (a, b, t) = if ty == CmpType::I16 {
                    (self.sbfe(a, 0, 16), self.sbfe(b, 0, 16), CmpType::I32)
                } else {
                    (self.andk(a, 0xffff), self.andk(b, 0xffff), CmpType::U32)
                };
                self.e(Ty::Bool, SsaOp::Cmp { op, ty: t, a, b })
            }
            CmpType::F16 if op == CmpOp::Class => {
                self.src16 = true;
                let a = self.read_op_u32(src0);
                self.src16 = false;
                let m = self.read_op_u32(src1);
                self.class_test(a, m, 5, 10)
            }
            CmpType::F32 if op == CmpOp::Class => {
                let a = self.read_op_u32(src0);
                let m = self.read_op_u32(src1);
                self.class_test(a, m, 8, 23)
            }
            CmpType::F16 | CmpType::F32 => {
                self.src16 = ty == CmpType::F16;
                let a = self.read_op_u32(src0);
                let b = self.read_op_u32(src1);
                self.src16 = false;
                let (fa, fb) = if ty == CmpType::F16 {
                    (self.half(a, false), self.half(b, false))
                } else {
                    (self.u2f(a), self.u2f(b))
                };
                match op {
                    CmpOp::O | CmpOp::U => {
                        let na = self.alu(Ty::Bool, AluOp::IsNan, &[fa]);
                        let nb = self.alu(Ty::Bool, AluOp::IsNan, &[fb]);
                        let any = self.lor(na, nb);
                        if op == CmpOp::U { any } else { self.lnot(any) }
                    }
                    _ => self.cmpf(op, fa, fb),
                }
            }
            CmpType::U32 | CmpType::I32 => {
                let a = self.read_op_u32(src0);
                let b = self.read_op_u32(src1);
                self.e(Ty::Bool, SsaOp::Cmp { op, ty, a, b })
            }
        }
    }

    /// Generic lowering of the instructions [`needs_ext`] selects.
    pub(super) fn lower_ext(
        &mut self,
        di: &DecodedInst,
        wave: &WaveAnalysis,
        opts: &BuildOptions,
    ) -> Result<(), LowerError> {
        let pc = di.pc;
        let unsupported = |desc: &'static str| Err(LowerError::Unsupported { pc, desc });
        match &di.inst {
            Inst::Unlowered { mnemonic } => return unsupported(mnemonic),
            Inst::Ext(x) => self.lower_extended(pc, x)?,
            Inst::SHint {
                name: "s_dcache_inv" | "s_gl1_inv",
            } => self.m.scalar.rereads = true,
            Inst::SHint { .. } | Inst::ConstData { .. } => {}
            Inst::SSetPc { src, link } => {
                // Read the target PC SGPR pair so live-in tracking records it.
                let _target_lo = self.read_sgpr(*src);
                let _target_hi = self.read_sgpr(src.wrapping_add(1));
                // `s_swappc_b64`: record the return address (byte offset of the
                // next instruction) in `s[dst:dst+1]` and fall through (inlined
                // fetch-shader / subroutine call boundary).
                if let Some(dst) = *link {
                    let next_byte = ((di.pc + di.len_dw) * 4) as u32;
                    let lo = self.k(next_byte);
                    let hi = self.k(0);
                    self.write_sgpr(dst, lo);
                    self.write_sgpr(dst.wrapping_add(1), hi);
                    self.pc_rel.insert(dst, next_byte);
                    if self.m.stage == Stage::Vertex && !opts.vertex_inputs.is_empty() {
                        self.emit_vertex_fetch(&opts.vertex_inputs);
                    }
                }
            }
            Inst::Salu {
                op,
                dst,
                src0,
                src1,
            } => self.lower_salu(*op, *dst, *src0, *src1),
            Inst::SSaveExec {
                op,
                dst,
                src0,
                wrexec,
            } => {
                let old = self.exec_lane;
                let s = self.read_mask_lane(*src0);
                let new = self.mask_op(*op, s, old);
                self.write_mask_lane(*dst, if *wrexec { new } else { old });
                self.exec_lane = new;
                self.exec_is_all_true = false;
                self.scc = self.e(Ty::Bool, SsaOp::WaveAny(new));
            }
            Inst::SMask2 {
                op,
                dst,
                src0,
                src1,
            } => {
                if is_mask_dst(*dst) || self.is_mask_operand(*src0) || self.is_mask_operand(*src1) {
                    let a = self.read_mask_lane(*src0);
                    let b = self.read_mask_lane(*src1);
                    let r = self.mask_op(*op, a, b);
                    self.write_mask_lane(*dst, r);
                    if *dst == 126 {
                        self.exec_is_all_true = false;
                    }
                    self.scc = self.e(Ty::Bool, SsaOp::WaveAny(r));
                } else {
                    let a = self.read_u64(*src0);
                    let b = self.read_u64(*src1);
                    let r = self.mask_op64(*op, a, b);
                    self.write_u64(*dst, r);
                    self.scc = self.nz64(r);
                }
            }
            // The 64-bit logic ops' data form (`needs_ext` checked the operands).
            Inst::SAndB64 { dst, src0, src1 }
            | Inst::SOrB64 { dst, src0, src1 }
            | Inst::SXorB64 { dst, src0, src1 }
            | Inst::SAndN2B64 { dst, src0, src1 }
            | Inst::SOrN2B64 { dst, src0, src1 } => {
                let op = match &di.inst {
                    Inst::SAndB64 { .. } => MaskOp::And,
                    Inst::SOrB64 { .. } => MaskOp::Or,
                    Inst::SXorB64 { .. } => MaskOp::Xor,
                    Inst::SAndN2B64 { .. } => MaskOp::AndN2,
                    _ => MaskOp::OrN2,
                };
                let a = self.read_u64(*src0);
                let b = self.read_u64(*src1);
                let r = self.mask_op64(op, a, b);
                self.write_u64(*dst, r);
                self.scc = self.nz64(r);
            }
            Inst::SMovB64 { dst, src0 } => {
                if let Operand::Sgpr(s) = src0
                    && let Some(&p) = self.pc_rel.get(s)
                {
                    self.pc_rel.insert(*dst, p);
                }
                let a = self.read_u64(*src0);
                let keep = self.pc_rel.get(dst).copied();
                self.write_u64(*dst, a);
                if let Some(p) = keep {
                    self.pc_rel.insert(*dst, p);
                }
            }
            Inst::SNotB64 { dst, src0 } => {
                let a = self.read_u64(*src0);
                let r = self.alu(Ty::U64, AluOp::Not64, &[a]);
                self.write_u64(*dst, r);
                self.scc = self.nz64(r);
            }
            Inst::SBitCmp {
                one,
                wide,
                src0,
                src1,
            } => {
                let idx = self.read_op_u32(*src1);
                let bit = if *wide {
                    let a = self.read_u64(*src0);
                    let i = self.andk(idx, 63);
                    let s = self.alu(Ty::U64, AluOp::Lshr64, &[a, i]);
                    let lo = self.lo64(s);
                    self.andk(lo, 1)
                } else {
                    let a = self.read_op_u32(*src0);
                    let i = self.andk(idx, 31);
                    let s = self.shr(a, i);
                    self.andk(s, 1)
                };
                self.scc = self.eqk(bit, u32::from(*one));
            }
            Inst::SCmp64 { ne, src0, src1 } => {
                let a = self.read_u64(*src0);
                let b = self.read_u64(*src1);
                let eq = self.alu(Ty::Bool, AluOp::Eq64, &[a, b]);
                self.scc = if *ne { self.lnot(eq) } else { eq };
            }
            Inst::SGetPc { dst, next_byte } => {
                let lo = self.k(*next_byte);
                let hi = self.k(0);
                self.write_sgpr(*dst, lo);
                self.m.from_code.insert(lo);
                self.write_sgpr(dst.wrapping_add(1), hi);
                self.pc_rel.insert(*dst, *next_byte);
            }
            Inst::SLoadDword {
                dst,
                count,
                sbase,
                offset,
                soffset,
            } if self.pc_rel.contains_key(sbase) && soffset.is_none() => {
                let base = self.pc_rel[sbase].wrapping_add(*offset as u32);
                for k in 0..*count {
                    let dw = base / 4 + u32::from(k);
                    let Some(&w) = self.const_words.get(&dw) else {
                        return unsupported(
                            "s_getpc-relative load outside the program's constant data",
                        );
                    };
                    let v = self.k(w);
                    self.write_sgpr(dst + k, v);
                }
            }
            Inst::SLoadDword {
                dst,
                count,
                sbase,
                offset,
                soffset,
            } => {
                let lo = self.read_sgpr(*sbase);
                let hi = self.read_sgpr(*sbase + 1);
                let mut addr = self.pack64(lo, hi);
                if let Some(reg) = *soffset {
                    let s_off = self.read_sgpr(reg);
                    let s_off64 = self.zext64(s_off);
                    addr = self.e(Ty::U64, SsaOp::AddU64(addr, s_off64));
                }
                let (addr, off) = self.offset_addr(addr, *offset);
                let from = self.m.next_id;
                let vals = if self.may_read_code(*sbase) {
                    self.scalar_code_load(addr, off, *count)
                } else {
                    self.bda_load_n(addr, off, *count)
                };
                // Every load made here (a lane extract among them is no load).
                let made = (from..self.m.next_id).map(ValueId);
                self.m.scalar_loads.extend(made.clone());
                self.m.scalar.loads.extend(made);
                for (k, v) in vals.into_iter().enumerate() {
                    self.write_sgpr(dst + k as u8, v);
                }
            }
            Inst::GlobalLoad {
                dst,
                count,
                vaddr,
                saddr,
                offset,
            } => {
                let addr = self.build_bda_addr(*vaddr, *saddr);
                let (addr, off) = self.offset_addr(addr, *offset);
                // Only lanes EXEC has on may load.
                let vals = self.global_load_n(addr, off, *count);
                for (k, v) in vals.into_iter().enumerate() {
                    self.write_vgpr(dst + k as u8, v);
                }
            }
            Inst::GlobalStore {
                vaddr,
                vdata,
                count,
                saddr,
                offset,
            } => {
                let addr = self.build_bda_addr(*vaddr, *saddr);
                let (addr, off) = self.offset_addr(addr, *offset);
                let vals: Vec<_> = (0..*count).map(|k| self.read_vgpr(vdata + k)).collect();
                self.guarded(|b| b.bda_store_n(addr, off, vals));
            }
            Inst::BufferLoad {
                dst,
                count,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                ..
            } => {
                let addr = self.build_mubuf_addr(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen);
                let inside = self.mubuf_in_range(*srsrc, *vaddr, *offset, *offen, *idxen);
                let vals = self.load_where(Some(inside), |b| b.bda_load_n(addr, 0, *count));
                for (k, v) in vals.into_iter().enumerate() {
                    self.write_vgpr(dst + k as u8, v);
                }
            }
            Inst::BufferStore {
                vdata,
                count,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                ..
            } => {
                let addr = self.build_mubuf_addr(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen);
                let vals: Vec<_> = (0..*count).map(|k| self.read_vgpr(vdata + k)).collect();
                let four = self.k(4);
                let inside = self
                    .mubuf_store_in_range(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen, four);
                self.store_where(Some(inside), |b| b.bda_store_n(addr, 0, vals));
            }
            Inst::GlobalLoadSub {
                dst,
                vaddr,
                saddr,
                offset,
                bytes,
                signed,
            } => {
                let addr = self.build_bda_addr(*vaddr, *saddr);
                let off = self.k64(*offset as i64 as u64);
                let ea = self.e(Ty::U64, SsaOp::AddU64(addr, off));
                let m = self.k64(!3);
                let aligned = self.alu(Ty::U64, AluOp::And64, &[ea, m]);
                let lo = self.lo64(ea);
                let byte = self.andk(lo, 3);
                let sh = self.shlk(byte, 3);
                let v = self.global_load_n(aligned, 0, 1)[0];
                let w = self.k(u32::from(*bytes) * 8);
                let r = if *signed {
                    self.e(
                        Ty::U32,
                        SsaOp::BfeI32 {
                            src: v,
                            offset: sh,
                            width: w,
                        },
                    )
                } else {
                    self.e(
                        Ty::U32,
                        SsaOp::BfeU32 {
                            src: v,
                            offset: sh,
                            width: w,
                        },
                    )
                };
                self.write_vgpr(*dst, r);
            }
            Inst::GlobalStoreSub {
                vaddr,
                vdata,
                saddr,
                offset,
                bytes,
            } => {
                let addr = self.build_bda_addr(*vaddr, *saddr);
                let off = self.k64(*offset as i64 as u64);
                let ea = self.e(Ty::U64, SsaOp::AddU64(addr, off));
                let m = self.k64(!3);
                let aligned = self.alu(Ty::U64, AluOp::And64, &[ea, m]);
                let val = self.read_vgpr(*vdata);
                let bytes = *bytes;
                self.guarded(|b| b.store_sub_dword(ea, val, bytes, Some(aligned)));
            }
            Inst::DsLoad {
                dst,
                addr,
                offset,
                bytes,
                signed,
            } => {
                let ea = self.lds_addr(*addr, u32::from(*offset));
                if *bytes <= 2 {
                    let aligned = self.andk(ea, !3);
                    let v = self.e(Ty::U32, SsaOp::LdsLoadU32 { byte_addr: aligned });
                    let byte = self.andk(ea, 3);
                    let sh = self.shlk(byte, 3);
                    let w = self.k(u32::from(*bytes) * 8);
                    let r = if *signed {
                        self.e(
                            Ty::U32,
                            SsaOp::BfeI32 {
                                src: v,
                                offset: sh,
                                width: w,
                            },
                        )
                    } else {
                        self.e(
                            Ty::U32,
                            SsaOp::BfeU32 {
                                src: v,
                                offset: sh,
                                width: w,
                            },
                        )
                    };
                    self.write_vgpr(*dst, r);
                } else {
                    for k in 0..(*bytes / 4) {
                        let o = self.k(u32::from(k) * 4);
                        let a = self.add(ea, o);
                        let r = self.e(Ty::U32, SsaOp::LdsLoadU32 { byte_addr: a });
                        self.write_vgpr(dst + k, r);
                    }
                }
            }
            Inst::DsStore {
                addr,
                data,
                offset,
                bytes,
            } => {
                let ea = self.lds_addr(*addr, u32::from(*offset));
                let bytes = *bytes;
                let vals: Vec<_> = (0..bytes.div_ceil(4))
                    .map(|k| self.read_vgpr(data + k))
                    .collect();
                self.guarded(|b| {
                    if bytes <= 2 {
                        b.store_sub_dword(ea, vals[0], bytes, None);
                    } else {
                        for (k, v) in vals.into_iter().enumerate() {
                            let o = b.k(k as u32 * 4);
                            let a = b.add(ea, o);
                            b.e(
                                Ty::U32,
                                SsaOp::LdsStoreU32 {
                                    byte_addr: a,
                                    val: v,
                                },
                            );
                        }
                    }
                });
            }
            Inst::DsLoad2 {
                dst,
                addr,
                offset0,
                offset1,
                dwords,
                st64,
            } => {
                let stride = u32::from(*dwords) * 4 * if *st64 { 64 } else { 1 };
                let base = self.read_vgpr(*addr);
                let mut r = *dst;
                for off in [offset0, offset1] {
                    for k in 0..u32::from(*dwords) {
                        let o = self.k(u32::from(*off) * stride + 4 * k);
                        let a = self.add(base, o);
                        let v = self.e(Ty::U32, SsaOp::LdsLoadU32 { byte_addr: a });
                        self.write_vgpr(r, v);
                        r = r.wrapping_add(1);
                    }
                }
            }
            Inst::DsStore2 {
                addr,
                data0,
                data1,
                offset0,
                offset1,
                dwords,
                st64,
            } => {
                let stride = u32::from(*dwords) * 4 * if *st64 { 64 } else { 1 };
                let base = self.read_vgpr(*addr);
                let mut stores = Vec::new();
                for (data, off) in [(data0, offset0), (data1, offset1)] {
                    for k in 0..*dwords {
                        let o = self.k(u32::from(*off) * stride + 4 * u32::from(k));
                        let a = self.add(base, o);
                        let v = self.read_vgpr(data + k);
                        stores.push((a, v));
                    }
                }
                self.guarded(|b| {
                    for (a, v) in stores {
                        b.e(
                            Ty::U32,
                            SsaOp::LdsStoreU32 {
                                byte_addr: a,
                                val: v,
                            },
                        );
                    }
                });
            }
            Inst::DsExchange2 {
                dst,
                addr,
                data,
                offsets,
                st64,
            } => {
                let stride = if *st64 { 256 } else { 4 };
                let addresses =
                    offsets.map(|offset| self.lds_addr(*addr, u32::from(offset) * stride));
                let values = data.map(|reg| self.read_vgpr(reg));
                for (lane, (byte_addr, val)) in addresses.into_iter().zip(values).enumerate() {
                    let old = self.guarded_value(|b| {
                        b.e(
                            Ty::U32,
                            SsaOp::LdsAtomic {
                                op: AtomicOp::Swap,
                                byte_addr,
                                val,
                                cmp: None,
                            },
                        )
                    });
                    self.write_vgpr(*dst + lane as u8, old);
                }
            }
            Inst::DsAtomic {
                op,
                dst,
                addr,
                data0,
                data1,
                offset,
            } => {
                let ea = self.lds_addr(*addr, u32::from(*offset));
                let (val, cmp) = if *op == AtomicOp::CmpSwap {
                    (self.read_vgpr(*data1), Some(self.read_vgpr(*data0)))
                } else {
                    (self.read_vgpr(*data0), None)
                };
                let op = *op;
                let old = self.guarded_value(|b| {
                    b.e(
                        Ty::U32,
                        SsaOp::LdsAtomic {
                            op,
                            byte_addr: ea,
                            val,
                            cmp,
                        },
                    )
                });
                if let Some(d) = dst {
                    self.write_vgpr(*d, old);
                }
            }
            Inst::SGetReg {
                dst,
                id,
                offset,
                size,
            } => {
                let raw = match *id {
                    hwreg::MODE => self.k(self.float_mode),
                    hwreg::SHADER_CYCLES => {
                        let c = self.alu(Ty::U64, AluOp::ClockSubgroup, &[]);
                        let lo = self.lo64(c);
                        self.andk(lo, 0xf_ffff)
                    }
                    hwreg::STATUS => self.k(1), // SCC-independent: wave valid
                    hwreg::POPS_PACKER => self.k(1), // Distinct from wave_id (0) for POPS collision seed
                    _ => self.k(0),
                };
                let v = self.bfe(raw, u32::from(*offset), u32::from(*size));
                self.write_sgpr(*dst, v);
            }
            Inst::SSetReg {
                id,
                offset,
                size,
                src,
            } => {
                if *id == hwreg::MODE {
                    let val = match *src {
                        Operand::Literal(l) => Some(l),
                        Operand::InlineInt(i) => Some(i as u32),
                        Operand::Sgpr(s) => self.sgpr.get(&s).and_then(|&v| self.const_of(v)),
                        _ => None,
                    };
                    if !unchanged_mode_write(self.float_mode, *offset, *size, val) {
                        self.set_entry_mode(pc, apply_mode_write(self.float_mode, *offset, *size, val))
                            .map_err(|()| LowerError::Unsupported {
                                pc,
                                desc: "dynamic, mid-shader or SPIR-V-unrepresentable MODE register write",
                            })?;
                    }
                }
            }
            Inst::SSetMode { round, denorm } => {
                let mut mode = Some(self.float_mode);
                if let Some(r) = round {
                    mode = mode.and_then(|m| apply_mode_write(m, 0, 4, Some(u32::from(*r))));
                }
                if let Some(d) = denorm {
                    mode = mode.and_then(|m| apply_mode_write(m, 4, 4, Some(u32::from(*d))));
                }
                if mode != Some(self.float_mode) {
                    self.set_entry_mode(pc, mode)
                        .map_err(|()| LowerError::Unsupported {
                            pc,
                            desc: "mid-shader or SPIR-V-unrepresentable floating-point mode change",
                        })?;
                }
            }
            Inst::SMemTime { dst, real } => {
                let op = if *real {
                    AluOp::ClockDevice
                } else {
                    AluOp::ClockSubgroup
                };
                let c = self.alu(Ty::U64, op, &[]);
                let (lo, hi) = (self.lo64(c), self.hi64(c));
                self.write_sgpr(*dst, lo);
                self.write_sgpr(dst + 1, hi);
            }
            Inst::VCmp {
                op,
                ty,
                dst,
                src0,
                src1,
            } => {
                let cmp = self.cmp_lane(*op, *ty, *src0, *src1);
                let cmp = self.active_lanes(cmp);
                let dst_reg = dst.unwrap_or(106);
                self.write_mask_lane(dst_reg, cmp);
            }
            Inst::VCmpx { op, ty, src0, src1 } => {
                let cmp = self.cmp_lane(*op, *ty, *src0, *src1);
                let ex = self.exec_lane;
                self.exec_lane = self.land(ex, cmp);
                self.exec_is_all_true = false;
            }
            Inst::Valu {
                op,
                dst,
                sdst,
                src,
                mods,
                opsel,
            } => self.lower_valu(pc, *op, *dst, *sdst, *src, *mods, *opsel)?,
            Inst::Vop3Mod { mods, inner } => {
                match (&**inner, mods.clamp) {
                    // `clamp` on the no-carry integer forms saturates.
                    (Inst::VAddU32 { dst, src0, src1 }, true) => {
                        let (x, y) = (self.read_op_u32(*src0), self.read_op_u32(*src1));
                        let r = self.add_saturate(x, y, false);
                        self.write_vgpr(*dst, r);
                    }
                    (Inst::VSubU32 { dst, src0, src1 }, true) => {
                        let (x, y) = (self.read_op_u32(*src0), self.read_op_u32(*src1));
                        let top = self.umax(x, y);
                        let r = self.sub(top, y);
                        self.write_vgpr(*dst, r);
                    }
                    _ => {
                        self.read_mods = Some((*mods, 0));
                        self.result_mods = float_result(inner).then_some(ResultMods {
                            float: Some(*mods),
                            place: None,
                        });
                        let r = self.lower_inner(di, inner, wave, opts);
                        self.read_mods = None;
                        self.result_mods = None;
                        r?;
                    }
                }
            }
            Inst::LaneMod { m, rev, inner } => {
                self.lower_lane_mod(di, *m, *rev, inner, wave, opts)?;
            }
            other => {
                // Routed here by `needs_ext` but handled above in every case.
                let _ = other;
                return unsupported("internal: instruction routed to the generic path");
            }
        }
        Ok(())
    }

    /// Applies a constant `MODE` change shader-wide when it sits in the entry
    /// prefix and entry-point float controls can express the result.
    fn set_entry_mode(&mut self, pc: usize, mode: Option<u32>) -> Result<(), ()> {
        match mode {
            Some(m) if pc < self.mode_prefix_end && entry_mode_representable(m) => {
                self.float_mode = m;
                self.m.float_mode = m;
                Ok(())
            }
            // Rounding may be written anywhere, denormals only in the prologue (later writes keep
            // them), fp32 rounding stays the host's nearest-even. A constant mid-shader write that
            // changes only the fp16/fp64 rounding (bits 2-3) of the entry mode is taken: fp16
            // results follow it (`half_rounded`), fp64 ones stay to nearest, where refusing it left
            // the pipeline out.
            Some(m) if mid_shader_mode_accepted(self.m.float_mode, m) => {
                self.float_mode = m;
                Ok(())
            }
            _ => Err(()),
        }
    }

    fn const_of(&self, v: ValueId) -> Option<u32> {
        self.m.const_u32.get(&v).copied()
    }

    fn lower_inner(
        &mut self,
        di: &DecodedInst,
        inner: &Inst,
        wave: &WaveAnalysis,
        opts: &BuildOptions,
    ) -> Result<(), LowerError> {
        let sub = DecodedInst {
            pc: di.pc,
            len_dw: di.len_dw,
            inst: inner.clone(),
        };
        self.lower_non_branch_inst(&sub, wave, opts)
    }

    /// VOP3 output modifiers: `omod` scale, then `clamp` to `[0, 1]`.
    pub(crate) fn out_mods(&mut self, f: ValueId, mods: Vop3Mods) -> ValueId {
        let f = match mods.omod {
            1 => {
                let k = self.fk(2.0);
                self.fmul(f, k)
            }
            2 => {
                let k = self.fk(4.0);
                self.fmul(f, k)
            }
            3 => {
                let k = self.fk(0.5);
                self.fmul(f, k)
            }
            _ => f,
        };
        if mods.clamp {
            self.fclamp(f, 0.0, 1.0)
        } else {
            f
        }
    }

    /// [`Self::out_mods`] of a 16-bit result: the scale is ignored while the
    /// program keeps 16-bit denormals, as the title's do.
    pub(crate) fn half_mods(&mut self, f: ValueId, mut mods: Vop3Mods) -> ValueId {
        if self.m.float_mode & 0xc0 == 0xc0 {
            mods.omod = 0;
        }
        self.out_mods(f, mods)
    }

    /// Applies VOP3 `abs` / `neg` of source `i` to f32 bits.
    pub(crate) fn in_mods(&mut self, bits: ValueId, mods: Vop3Mods, i: u8) -> ValueId {
        let mut v = bits;
        if mods.abs & (1 << i) != 0 {
            v = self.andk(v, if self.src16 { 0x7fff } else { 0x7fff_ffff });
        }
        if mods.neg & (1 << i) != 0 {
            let s = self.k(if self.src16 { 0x8000 } else { 0x8000_0000 });
            v = self.xor(v, s);
        }
        v
    }

    /// `val` as the instruction's modifiers leave it: scaled and clamped,
    /// then put in the bytes SDWA names. (Done on the merged register, after
    /// the lanes EXEC has off had taken their old value back, it clamped and
    /// scaled what those lanes held.)
    pub(super) fn modified_result(&mut self, dst: u8, val: ValueId, m: ResultMods) -> ValueId {
        let mut v = val;
        if let Some(mods) = m.float
            && (mods.clamp || mods.omod != 0)
        {
            let f = self.u2f(v);
            let f = self.out_mods(f, mods);
            v = self.f2u(f);
        }
        let Some((sel, unused)) = m.place else {
            return v;
        };
        let (off, width) = match sel {
            0..=3 => (u32::from(sel) * 8, 8),
            4 | 5 => (u32::from(sel - 4) * 16, 16),
            _ => return v,
        };
        let field = self.bfe(v, 0, width);
        let placed = self.shlk(field, off);
        match unused {
            2 => {
                let old = self.read_vgpr(dst);
                let mask = (((1u64 << width) - 1) as u32) << off;
                let keep = self.andk(old, !mask);
                self.or(keep, placed)
            }
            1 if off + width < 32 => {
                let s = self.sbfe(v, 0, width);
                self.shlk(s, off)
            }
            _ => placed,
        }
    }

    /// Whether EXEC has lane `from` on, where a cross-lane read depends on it.
    pub(super) fn source_lane_on(
        &mut self,
        from: ValueId,
        fetch_inactive: bool,
    ) -> Option<ValueId> {
        if fetch_inactive || self.exec_is_all_true {
            return None;
        }
        let on = self.exec_lane;
        let val = self.b2u(on);
        let on = self.e(Ty::U32, SsaOp::WaveShuffle { val, lane: from });
        Some(self.nz(on))
    }

    /// Zero for the lanes that the `ds_swizzle_b32` `op` makes gives the value
    /// `res` of a lane EXEC has off, `res` for the others.
    pub(super) fn zero_from_inactive(
        &mut self,
        op: impl Fn(ValueId) -> SsaOp,
        res: ValueId,
    ) -> ValueId {
        if self.exec_is_all_true {
            return res;
        }
        let on = self.exec_lane;
        let value = self.b2u(on);
        let on = self.e(Ty::U32, op(value));
        let cond = self.nz(on);
        let f = self.konst(0);
        self.e(Ty::U32, SsaOp::SelectU32 { cond, t: res, f })
    }

    /// A 64-bit source of a signed integer op, whose literal sign-extends.
    fn read_i64(&mut self, op: Operand) -> ValueId {
        match op {
            Operand::Literal(l) => self.k64(i64::from(l as i32) as u64),
            _ => self.read_v64(op),
        }
    }

    /// What the sources of `inner`, in encoding order, read instead of their
    /// registers, in the order the lowering reads them.
    fn override_sources(&mut self, inner: &Inst, rev: bool, values: Vec<(Operand, ValueId)>) {
        self.src_override = values;
        if rev {
            self.src_override.reverse();
        }
        debug_assert!(self.src_override.len() <= vop_srcs_of(inner).len());
    }

    fn lower_lane_mod(
        &mut self,
        di: &DecodedInst,
        m: LaneMod,
        rev: bool,
        inner: &Inst,
        wave: &WaveAnalysis,
        opts: &BuildOptions,
    ) -> Result<(), LowerError> {
        let mut srcs = vop_srcs_of(inner);
        srcs.truncate(2);
        if rev {
            srcs.reverse();
        }
        let saved = (self.exec_lane, self.exec_is_all_true);
        let mut values = Vec::new();
        let mut inner = inner.clone();
        match m {
            LaneMod::Dpp16 { .. } | LaneMod::Dpp8 { .. } => {
                let Some(&Operand::Vgpr(v)) = srcs.first() else {
                    return Err(LowerError::Unsupported {
                        pc: di.pc,
                        desc: "DPP on a non-VGPR source",
                    });
                };
                let lane = self.alu(Ty::U32, AluOp::SubgroupLane, &[]);
                let (src_lane, mut valid, fetch_inactive) = match m {
                    LaneMod::Dpp16 {
                        ctrl,
                        fetch_inactive,
                        ..
                    } => {
                        let c = u32::from(ctrl);
                        if matches!(c, 0x130..=0x13f | 0x142 | 0x143 | 0x100 | 0x110 | 0x120)
                            || c > 0x16f
                        {
                            return Err(LowerError::Unsupported {
                                pc: di.pc,
                                desc: "DPP control GFX10 does not define",
                            });
                        }
                        let (l, valid) = self.dpp_source(lane, c);
                        (l, valid, fetch_inactive)
                    }
                    LaneMod::Dpp8 {
                        sel,
                        fetch_inactive,
                    } => {
                        let i = self.andk(lane, 7);
                        let k3 = self.k(3);
                        let i3 = self.mul(i, k3);
                        let ks = self.k(sel);
                        let s = self.shr(ks, i3);
                        let pick = self.andk(s, 7);
                        let base = self.andk(lane, !7);
                        (self.or(base, pick), self.kb(true), fetch_inactive)
                    }
                    LaneMod::Sdwa { .. } => unreachable!("matched above"),
                };
                let val = self.read_vgpr(v);
                let shuffled = self.e(
                    Ty::U32,
                    SsaOp::WaveShuffle {
                        val,
                        lane: src_lane,
                    },
                );
                if let Some(on) = self.source_lane_on(src_lane, fetch_inactive) {
                    // A lane EXEC has off reads as an invalid one.
                    valid = self.land(valid, on);
                }
                let zero = self.k(0);
                let mut x = self.sel(valid, shuffled, zero);
                let mut write = None;
                let mut second = Vop3Mods::default();
                if let LaneMod::Dpp16 {
                    bound_ctrl,
                    row_mask,
                    bank_mask,
                    src0_neg,
                    src0_abs,
                    src1_neg,
                    src1_abs,
                    ..
                } = m
                {
                    let mods = Vop3Mods {
                        abs: u8::from(src0_abs),
                        neg: u8::from(src0_neg),
                        ..Default::default()
                    };
                    second = Vop3Mods {
                        abs: u8::from(src1_abs),
                        neg: u8::from(src1_neg),
                        ..Default::default()
                    };
                    self.src16 = f16_source(&inner, 0);
                    x = self.in_mods(x, mods, 0);
                    // Lanes a disabled row / bank, or an invalid read without
                    // `bound_ctrl`, leave their destination unchanged.
                    let mut wr = if bound_ctrl { self.kb(true) } else { valid };
                    if row_mask != 0xf || bank_mask != 0xf {
                        let l64 = self.alu(Ty::U32, AluOp::LaneId64, &[]);
                        let row = self.bfe(l64, 4, 2);
                        let bank = self.bfe(l64, 2, 2);
                        let rm = self.k(u32::from(row_mask));
                        let bm = self.k(u32::from(bank_mask));
                        let rs = self.shr(rm, row);
                        let bs = self.shr(bm, bank);
                        let rb = self.and(rs, bs);
                        let rb = self.andk(rb, 1);
                        let en = self.nz(rb);
                        wr = self.land(wr, en);
                    }
                    write = Some(wr);
                }
                values.push((Operand::Vgpr(v), x));
                if let Some(&op) = srcs.get(1) {
                    self.src16 = f16_source(&inner, 1);
                    let y = self.read_op_u32(op);
                    let y = self.in_mods(y, second, 0);
                    values.push((op, y));
                }
                self.src16 = false;
                if let Some(wr) = write {
                    self.exec_lane = self.land(saved.0, wr);
                    self.exec_is_all_true = false;
                }
            }
            LaneMod::Sdwa {
                dst_sel,
                dst_unused,
                src0_sel,
                src0_sext,
                src0_neg,
                src0_abs,
                src1_sel,
                src1_sext,
                src1_neg,
                src1_abs,
                clamp,
                omod,
            } => {
                for (i, op) in srcs.iter().enumerate() {
                    let (sel, sext, neg, abs) = if i == 0 {
                        (src0_sel, src0_sext, src0_neg, src0_abs)
                    } else {
                        (src1_sel, src1_sext, src1_neg, src1_abs)
                    };
                    self.src16 = f16_source(&inner, i);
                    let raw = self.read_op_u32(*op);
                    let x = self.sdwa_select(raw, sel, sext);
                    let mods = Vop3Mods {
                        abs: u8::from(abs),
                        neg: u8::from(neg),
                        ..Default::default()
                    };
                    let x = self.in_mods(x, mods, 0);
                    self.src16 = false;
                    values.push((*op, x));
                }
                let mut float = None;
                match &mut inner {
                    // These scale and clamp as their VOP3 form does.
                    Inst::Valu { mods, .. } => {
                        mods.clamp = clamp;
                        mods.omod = omod;
                    }
                    i if float_result(i) => {
                        float = Some(Vop3Mods {
                            clamp,
                            omod,
                            ..Default::default()
                        });
                    }
                    _ => {}
                }
                self.result_mods = Some(ResultMods {
                    float,
                    place: Some((dst_sel, dst_unused)),
                });
            }
        }
        self.override_sources(&inner, rev, values);
        let r = self.lower_inner(di, &inner, wave, opts);
        self.src_override.clear();
        self.result_mods = None;
        if matches!(m, LaneMod::Dpp16 { .. }) && !matches!(inner, Inst::VCmpx { .. }) {
            (self.exec_lane, self.exec_is_all_true) = saved;
        }
        r
    }

    /// Source lane (subgroup-relative) and whether it is in range for a
    /// DPP16 control.
    fn dpp_source(&mut self, lane: ValueId, c: u32) -> (ValueId, ValueId) {
        if c <= 0xff {
            let q = self.andk(lane, 3);
            let q2 = self.shlk(q, 1);
            let kc = self.k(c);
            let s = self.shr(kc, q2);
            let pick = self.andk(s, 3);
            let base = self.andk(lane, !3);
            let l = self.or(base, pick);
            return (l, self.kb(true));
        }
        let r = self.andk(lane, 15);
        let row = self.andk(lane, !15);
        let n = c & 15;
        let (src_r, valid) = match c & !15 {
            0x100 => {
                // row_shl: lane reads lane + n
                let kn = self.k(n);
                let s = self.add(r, kn);
                let k16 = self.k(16);
                let v = self.cmpu(CmpOp::Lt, s, k16);
                (s, v)
            }
            0x110 => {
                let kn = self.k(n);
                let v = self.cmpu(CmpOp::Ge, r, kn);
                (self.sub(r, kn), v)
            }
            0x120 => {
                let kn = self.k(16 - n);
                let s = self.add(r, kn);
                (self.andk(s, 15), self.kb(true))
            }
            0x150 => (self.k(n), self.kb(true)),
            0x160 => {
                let kn = self.k(n);
                (self.xor(r, kn), self.kb(true))
            }
            _ => {
                if c == 0x140 {
                    let k15 = self.k(15);
                    (self.sub(k15, r), self.kb(true))
                } else {
                    // 0x141 row_half_mirror
                    let hi = self.andk(r, 8);
                    let lo = self.andk(r, 7);
                    let k7 = self.k(7);
                    let m = self.sub(k7, lo);
                    (self.or(hi, m), self.kb(true))
                }
            }
        };
        let s = self.andk(src_r, 15);
        (self.or(row, s), valid)
    }

    fn sdwa_select(&mut self, x: ValueId, sel: u8, sext: bool) -> ValueId {
        let (off, width) = match sel {
            0..=3 => (u32::from(sel) * 8, 8),
            4 | 5 => (u32::from(sel - 4) * 16, 16),
            _ => return x,
        };
        if sext {
            self.sbfe(x, off, width)
        } else {
            self.bfe(x, off, width)
        }
    }

    fn lower_salu(&mut self, op: SaluOp, dst: u8, src0: Operand, src1: Operand) {
        use SaluOp as S;
        let a64 = op.src0_64();
        let b64 = op.src1_64();
        let a = if a64 {
            self.read_u64(src0)
        } else {
            self.read_op_u32(src0)
        };
        let b = if b64 {
            self.read_u64(src1)
        } else {
            self.read_op_u32(src1)
        };
        let r = match op {
            S::AddI32 => {
                let r = self.add(a, b);
                let x = self.xor(a, r);
                let y = self.xor(b, r);
                let o = self.and(x, y);
                let s = self.shrk(o, 31);
                self.scc = self.nz(s);
                r
            }
            S::SubI32 => {
                let r = self.sub(a, b);
                let x = self.xor(a, b);
                let y = self.xor(a, r);
                let o = self.and(x, y);
                let s = self.shrk(o, 31);
                self.scc = self.nz(s);
                r
            }
            S::AddcU32 | S::SubbU32 => {
                let c = self.scc;
                let cu = self.b2u(c);
                let (a6, b6, c6) = (self.zext64(a), self.zext64(b), self.zext64(cu));
                if op == S::AddcU32 {
                    let s = self.alu(Ty::U64, AluOp::Add64, &[a6, b6]);
                    let s = self.alu(Ty::U64, AluOp::Add64, &[s, c6]);
                    let hi = self.hi64(s);
                    self.scc = self.nz(hi);
                    self.lo64(s)
                } else {
                    let bc = self.alu(Ty::U64, AluOp::Add64, &[b6, c6]);
                    self.scc = self.alu(Ty::Bool, AluOp::ULt64, &[a6, bc]);
                    let r = self.sub(a, b);
                    self.sub(r, cu)
                }
            }
            S::MinI32 | S::MaxI32 | S::MinU32 | S::MaxU32 => {
                let (r, cmp) = match op {
                    S::MinI32 => (self.smin(a, b), self.cmps(CmpOp::Lt, a, b)),
                    S::MaxI32 => (self.smax(a, b), self.cmps(CmpOp::Gt, a, b)),
                    S::MinU32 => (self.umin(a, b), self.cmpu(CmpOp::Lt, a, b)),
                    _ => (self.umax(a, b), self.cmpu(CmpOp::Gt, a, b)),
                };
                self.scc = cmp;
                r
            }
            S::CselectB32 => {
                let c = self.scc;
                let r = self.sel(c, a, b);
                if self.select_logic_b32(dst, src0, src1, r) {
                    self.pc_rel.remove(&dst);
                    return;
                }
                r
            }
            S::CselectB64 => {
                let c = self.scc;
                let r = self.sel64(c, a, b);
                self.write_u64(dst, r);
                return;
            }
            S::Andn2B32 | S::Orn2B32 | S::NandB32 | S::NorB32 | S::XnorB32 => {
                let r = match op {
                    S::Andn2B32 => {
                        let nb = self.not(b);
                        self.and(a, nb)
                    }
                    S::Orn2B32 => {
                        let nb = self.not(b);
                        self.or(a, nb)
                    }
                    S::NandB32 => {
                        let x = self.and(a, b);
                        self.not(x)
                    }
                    S::NorB32 => {
                        let x = self.or(a, b);
                        self.not(x)
                    }
                    _ => {
                        let x = self.xor(a, b);
                        self.not(x)
                    }
                };
                let mop = match op {
                    S::Andn2B32 => MaskOp::AndN2,
                    S::Orn2B32 => MaskOp::OrN2,
                    S::NandB32 => MaskOp::Nand,
                    S::NorB32 => MaskOp::Nor,
                    _ => MaskOp::Xnor,
                };
                let lane = self.write_logic_b32(dst, mop, src0, Some(src1), r);
                self.pc_rel.remove(&dst);
                self.set_scc_logic(r, lane);
                return;
            }
            S::NandB64 | S::NorB64 | S::XnorB64 => {
                let mop = match op {
                    S::NandB64 => MaskOp::Nand,
                    S::NorB64 => MaskOp::Nor,
                    _ => MaskOp::Xnor,
                };
                let r = self.mask_op64(mop, a, b);
                self.scc = self.nz64(r);
                self.write_u64(dst, r);
                return;
            }
            S::LshlB64 | S::LshrB64 | S::AshrI64 => {
                let s = self.andk(b, 63);
                let aop = match op {
                    S::LshlB64 => AluOp::Shl64,
                    S::LshrB64 => AluOp::Lshr64,
                    _ => AluOp::Ashr64,
                };
                let r = self.alu(Ty::U64, aop, &[a, s]);
                self.scc = self.nz64(r);
                self.write_u64(dst, r);
                return;
            }
            S::AshrI32 => {
                let s = self.andk(b, 31);
                let r = self.sar(a, s);
                self.set_scc_nz(r);
                r
            }
            S::BfmB32 => {
                let w = self.andk(a, 31);
                let o = self.andk(b, 31);
                let m = self.low_mask(w);
                self.shl(m, o)
            }
            S::BfmB64 => {
                let w = self.andk(a, 63);
                let o = self.andk(b, 63);
                let one = self.k64(1);
                let p = self.alu(Ty::U64, AluOp::Shl64, &[one, w]);
                let m = self.alu(Ty::U64, AluOp::Sub64, &[p, one]);
                let r = self.alu(Ty::U64, AluOp::Shl64, &[m, o]);
                self.write_u64(dst, r);
                return;
            }
            S::BfeU32 | S::BfeI32 => {
                let off = self.andk(b, 31);
                let w0 = self.bfe(b, 16, 7);
                let k32 = self.k(32);
                let room = self.sub(k32, off);
                let w = self.umin(w0, room);
                let r = if op == S::BfeU32 {
                    self.e(
                        Ty::U32,
                        SsaOp::BfeU32 {
                            src: a,
                            offset: off,
                            width: w,
                        },
                    )
                } else {
                    self.e(
                        Ty::U32,
                        SsaOp::BfeI32 {
                            src: a,
                            offset: off,
                            width: w,
                        },
                    )
                };
                self.set_scc_nz(r);
                r
            }
            S::BfeU64 | S::BfeI64 => {
                let off = self.andk(b, 63);
                let w0 = self.bfe(b, 16, 7);
                let k64 = self.k(64);
                let w = self.umin(w0, k64);
                let t = self.alu(Ty::U64, AluOp::Lshr64, &[a, off]);
                // Shift the field to the top and back (`64 - w`, w = 0 gives 0).
                let up = self.sub(k64, w);
                let up = self.andk(up, 63);
                let top = self.alu(Ty::U64, AluOp::Shl64, &[t, up]);
                let back = if op == S::BfeU64 {
                    AluOp::Lshr64
                } else {
                    AluOp::Ashr64
                };
                let f = self.alu(Ty::U64, back, &[top, up]);
                let wz = self.eqk(w, 0);
                let zero = self.k64(0);
                let r = self.sel64(wz, zero, f);
                self.scc = self.nz64(r);
                self.write_u64(dst, r);
                return;
            }
            S::AbsdiffI32 => {
                let d = self.sub(a, b);
                let z = self.k(0);
                let nd = self.sub(z, d);
                let r = self.smax(d, nd);
                self.set_scc_nz(r);
                r
            }
            S::LshlAddU32(n) => {
                let a6 = self.zext64(a);
                let kn = self.k(u32::from(n));
                let sh = self.alu(Ty::U64, AluOp::Shl64, &[a6, kn]);
                let b6 = self.zext64(b);
                let s = self.alu(Ty::U64, AluOp::Add64, &[sh, b6]);
                let hi = self.hi64(s);
                self.scc = self.nz(hi);
                self.lo64(s)
            }
            S::PackLlB32B16 => {
                let lo = self.andk(a, 0xffff);
                let hi = self.shlk(b, 16);
                self.or(lo, hi)
            }
            S::PackLhB32B16 => {
                let lo = self.andk(a, 0xffff);
                let hi = self.andk(b, 0xffff_0000);
                self.or(lo, hi)
            }
            S::PackHhB32B16 => {
                let lo = self.shrk(a, 16);
                let hi = self.andk(b, 0xffff_0000);
                self.or(lo, hi)
            }
            S::MulHiU32 => self.alu(Ty::U32, AluOp::UMulHi, &[a, b]),
            S::MulHiI32 => self.alu(Ty::U32, AluOp::SMulHi, &[a, b]),
            S::CmovB32 | S::CmovkI32 => {
                let (val, old) = if op == S::CmovkI32 {
                    (b, a)
                } else {
                    (a, self.read_sgpr(dst))
                };
                let c = self.scc;
                self.sel(c, val, old)
            }
            S::CmovB64 => {
                let old = self.read_u64(Operand::Sgpr(dst));
                let c = self.scc;
                let r = self.sel64(c, a, old);
                self.write_u64(dst, r);
                return;
            }
            S::NotB32 => {
                let r = self.not(a);
                let ones = Some(Operand::InlineInt(-1));
                let lane = self.write_logic_b32(dst, MaskOp::Nand, src0, ones, r);
                self.pc_rel.remove(&dst);
                self.set_scc_logic(r, lane);
                return;
            }
            S::WqmB32 => {
                let r = self.wqm32(a);
                self.set_scc_nz(r);
                r
            }
            S::WqmB64 => {
                let (lo, hi) = (self.lo64(a), self.hi64(a));
                let (lo, hi) = (self.wqm32(lo), self.wqm32(hi));
                let r = self.pack64(lo, hi);
                self.scc = self.nz64(r);
                self.write_u64(dst, r);
                return;
            }
            S::BrevB32 => self.alu(Ty::U32, AluOp::BitReverse, &[a]),
            S::BrevB64 => {
                let (lo, hi) = (self.lo64(a), self.hi64(a));
                let nlo = self.alu(Ty::U32, AluOp::BitReverse, &[hi]);
                let nhi = self.alu(Ty::U32, AluOp::BitReverse, &[lo]);
                let r = self.pack64(nlo, nhi);
                self.write_u64(dst, r);
                return;
            }
            S::Bcnt0B32 | S::Bcnt1B32 => {
                let x = if op == S::Bcnt0B32 { self.not(a) } else { a };
                let r = self.popc(x);
                self.set_scc_nz(r);
                r
            }
            S::Bcnt0B64 | S::Bcnt1B64 => {
                let (lo, hi) = (self.lo64(a), self.hi64(a));
                let (lo, hi) = if op == S::Bcnt0B64 {
                    (self.not(lo), self.not(hi))
                } else {
                    (lo, hi)
                };
                let (pl, ph) = (self.popc(lo), self.popc(hi));
                let r = self.add(pl, ph);
                self.set_scc_nz(r);
                r
            }
            S::Ff0B32 | S::Ff1B32 => {
                let x = if op == S::Ff0B32 { self.not(a) } else { a };
                self.alu(Ty::U32, AluOp::FindLsb, &[x])
            }
            S::Ff0B64 | S::Ff1B64 => {
                let (mut lo, mut hi) = (self.lo64(a), self.hi64(a));
                if op == S::Ff0B64 {
                    lo = self.not(lo);
                    hi = self.not(hi);
                }
                let fl = self.alu(Ty::U32, AluOp::FindLsb, &[lo]);
                let fh = self.alu(Ty::U32, AluOp::FindLsb, &[hi]);
                let k32 = self.k(32);
                let fh32 = self.add(fh, k32);
                let hnz = self.nz(hi);
                let neg = self.k(u32::MAX);
                let h = self.sel(hnz, fh32, neg);
                let lnz = self.nz(lo);
                self.sel(lnz, fl, h)
            }
            S::FlbitB32 => self.clz_or_neg(a),
            S::FlbitB64 => self.clz64(a),
            S::FlbitI32 => {
                let k31 = self.k(31);
                let sign = self.sar(a, k31);
                let x = self.xor(a, sign);
                self.clz_or_neg(x)
            }
            S::FlbitI64 => {
                let hi = self.hi64(a);
                let k31 = self.k(31);
                let s = self.sar(hi, k31);
                let s64 = self.pack64(s, s);
                let x = self.alu(Ty::U64, AluOp::Xor64, &[a, s64]);
                self.clz64(x)
            }
            S::SextI8 => self.sbfe(a, 0, 8),
            S::SextI16 => self.sbfe(a, 0, 16),
            S::Bitset0B32 | S::Bitset1B32 => {
                let old = self.read_sgpr(dst);
                let i = self.andk(a, 31);
                let one = self.k(1);
                let bit = self.shl(one, i);
                if op == S::Bitset1B32 {
                    self.or(old, bit)
                } else {
                    let nb = self.not(bit);
                    self.and(old, nb)
                }
            }
            S::Bitset0B64 | S::Bitset1B64 => {
                let old = self.read_u64(Operand::Sgpr(dst));
                let i = self.andk(a, 63);
                let one = self.k64(1);
                let bit = self.alu(Ty::U64, AluOp::Shl64, &[one, i]);
                let r = if op == S::Bitset1B64 {
                    self.alu(Ty::U64, AluOp::Or64, &[old, bit])
                } else {
                    let nb = self.alu(Ty::U64, AluOp::Not64, &[bit]);
                    self.alu(Ty::U64, AluOp::And64, &[old, nb])
                };
                self.write_u64(dst, r);
                return;
            }
            S::QuadmaskB32 => {
                let r = self.quadmask(a, 8, 0);
                self.set_scc_nz(r);
                r
            }
            S::QuadmaskB64 => {
                let (lo, hi) = (self.lo64(a), self.hi64(a));
                let ql = self.quadmask(lo, 8, 0);
                let qh = self.quadmask(hi, 8, 8);
                let r = self.or(ql, qh);
                self.set_scc_nz(r);
                let z = self.k(0);
                let r64 = self.pack64(r, z);
                self.write_u64(dst, r64);
                return;
            }
            S::AbsI32 => {
                let z = self.k(0);
                let n = self.sub(z, a);
                let r = self.smax(a, n);
                self.set_scc_nz(r);
                r
            }
            S::BitreplicateB64B32 => {
                let mut x = self.zext64(a);
                for (sh, m) in [
                    (16u32, 0x0000_ffff_0000_ffffu64),
                    (8, 0x00ff_00ff_00ff_00ff),
                    (4, 0x0f0f_0f0f_0f0f_0f0f),
                    (2, 0x3333_3333_3333_3333),
                    (1, 0x5555_5555_5555_5555),
                ] {
                    let ks = self.k(sh);
                    let t = self.alu(Ty::U64, AluOp::Shl64, &[x, ks]);
                    let o = self.alu(Ty::U64, AluOp::Or64, &[x, t]);
                    let km = self.k64(m);
                    x = self.alu(Ty::U64, AluOp::And64, &[o, km]);
                }
                let one = self.k(1);
                let t = self.alu(Ty::U64, AluOp::Shl64, &[x, one]);
                let r = self.alu(Ty::U64, AluOp::Or64, &[x, t]);
                self.write_u64(dst, r);
                return;
            }
        };
        self.write_sgpr(dst, r);
    }

    fn clz64(&mut self, a: ValueId) -> ValueId {
        let (lo, hi) = (self.lo64(a), self.hi64(a));
        let ch = self.clz_or_neg(hi);
        let cl = self.clz_or_neg(lo);
        let k32 = self.k(32);
        let cl32 = self.add(cl, k32);
        let lnz = self.nz(lo);
        let neg = self.k(u32::MAX);
        let l = self.sel(lnz, cl32, neg);
        let hnz = self.nz(hi);
        self.sel(hnz, ch, l)
    }

    /// Each nibble with any bit set becomes `0xf`.
    fn wqm32(&mut self, a: ValueId) -> ValueId {
        let s1 = self.shrk(a, 1);
        let t = self.or(a, s1);
        let s2 = self.shrk(t, 2);
        let t = self.or(t, s2);
        let t = self.andk(t, 0x1111_1111);
        let k = self.k(0xf);
        self.mul(t, k)
    }

    /// Bit `i + base` set for each of `n` nibbles of `a` with any bit set.
    fn quadmask(&mut self, a: ValueId, n: u32, base: u32) -> ValueId {
        let s1 = self.shrk(a, 1);
        let t = self.or(a, s1);
        let s2 = self.shrk(t, 2);
        let t = self.or(t, s2);
        let mut r = self.k(0);
        for i in 0..n {
            let b = self.bfe(t, 4 * i, 1);
            let p = self.shlk(b, i + base);
            r = self.or(r, p);
        }
        r
    }

    fn write_half(&mut self, dst: u8, v16: ValueId, high: bool) {
        if self.result_mods.is_some_and(|m| m.place.is_some()) {
            // SDWA places the half itself.
            let v = self.andk(v16, 0xffff);
            self.write_vgpr(dst, v);
            return;
        }
        let old = self.read_vgpr(dst);
        let r = if high {
            let keep = self.andk(old, 0xffff);
            let s = self.shlk(v16, 16);
            self.or(keep, s)
        } else {
            let keep = self.andk(old, 0xffff_0000);
            let lo = self.andk(v16, 0xffff);
            self.or(keep, lo)
        };
        self.write_vgpr(dst, r);
    }

    /// Writes a carry / borrow lane bit to `sdst` (VCC when `None`).
    fn write_carry(&mut self, sdst: Option<u8>, c: ValueId) {
        let d = sdst.unwrap_or(106);
        if d == 124 || d == 125 {
            return; // null
        }
        let c = self.active_lanes(c);
        self.write_mask_lane(d, c);
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_valu(
        &mut self,
        pc: usize,
        op: ValuOp,
        dst: u8,
        sdst: Option<u8>,
        src: [Operand; 3],
        mods: Vop3Mods,
        opsel: u8,
    ) -> Result<(), LowerError> {
        use ValuOp as V;
        let unsupported = |desc: &'static str| Err(LowerError::Unsupported { pc, desc });
        match op {
            V::F64(op) => return self.lower_f64(pc, op, dst, sdst, src, mods),
            V::Movrels | V::Movreld | V::Movrelsd | V::Movrelsd2 => {
                self.lower_valu_movrel(op, dst, src[0]);
                return Ok(());
            }
            V::FmaMkF32 | V::FmaAkF32 => return unsupported("v_fmamk/fmaak outside VOP2"),
            V::Nop => return Ok(()),
            _ => {}
        }
        // Raw sources (16-bit ops read the half OP_SEL picks).
        let raw: Vec<ValueId> = (0..)
            .zip(&src)
            .map(|(i, &s)| {
                self.src16 = f16_operand(op, i);
                let v = self.read_op_u32(s);
                self.src16 = false;
                v
            })
            .collect();
        let hi = |i: u8| opsel & (1 << i) != 0;
        let h = |s: &mut Self, i: usize| {
            let v = if hi(i as u8) {
                s.shrk(raw[i], 16)
            } else {
                raw[i]
            };
            s.andk(v, 0xffff)
        };
        let f = |s: &mut Self, i: usize| {
            let m = s.in_mods(raw[i], mods, i as u8);
            s.u2f(m)
        };
        let fh = |s: &mut Self, i: usize| {
            let x = s.half(raw[i], hi(i as u8));
            let mut b = s.f2u(x);
            b = s.in_mods(b, mods, i as u8);
            s.u2f(b)
        };
        let out_f = |s: &mut Self, x: ValueId| {
            let x = s.out_mods(x, mods);
            let u = s.f2u(x);
            s.write_vgpr(dst, u);
        };
        let out_h = |s: &mut Self, x: ValueId| {
            let x = s.half_mods(x, mods);
            let x = s.half_rounded(x);
            let u = s.half_bits(x);
            s.write_half(dst, u, hi(3));
        };
        let out_u = |s: &mut Self, u: ValueId| s.write_vgpr(dst, u);
        let (a, b, c) = (raw[0], raw[1], raw[2]);

        match op {
            V::NotB32 => {
                let r = self.not(a);
                out_u(self, r)
            }
            V::BfrevB32 => {
                let r = self.alu(Ty::U32, AluOp::BitReverse, &[a]);
                out_u(self, r)
            }
            V::FfbhU32 => {
                let r = self.clz_or_neg(a);
                out_u(self, r)
            }
            V::FfblB32 => {
                let r = self.alu(Ty::U32, AluOp::FindLsb, &[a]);
                out_u(self, r)
            }
            V::FfbhI32 => {
                let k31 = self.k(31);
                let s = self.sar(a, k31);
                let x = self.xor(a, s);
                let r = self.clz_or_neg(x);
                out_u(self, r)
            }
            V::TruncF32 | V::CeilF32 | V::RndneF32 => {
                let x = f(self, 0);
                let r = match op {
                    V::TruncF32 => self.alu(Ty::F32, AluOp::Trunc, &[x]),
                    V::CeilF32 => self.alu(Ty::F32, AluOp::Ceil, &[x]),
                    _ => self.e(Ty::F32, SsaOp::RoundEvenF32(x)),
                };
                out_f(self, r)
            }
            V::SinF32 | V::CosF32 => {
                let x = f(self, 0);
                let k = self.fk(TWO_PI);
                let t = self.fmul(x, k);
                let r = self.alu(
                    Ty::F32,
                    if op == V::SinF32 {
                        AluOp::Sin
                    } else {
                        AluOp::Cos
                    },
                    &[t],
                );
                out_f(self, r)
            }
            V::FrexpExpI32F32 | V::FrexpMantF32 => {
                let bits = self.in_mods(a, mods, 0);
                let exp = self.bfe(bits, 23, 8);
                let special = {
                    let z = self.eqk(exp, 0);
                    let m = self.eqk(exp, 255);
                    self.lor(z, m)
                };
                if op == V::FrexpExpI32F32 {
                    let k = self.k(126);
                    let e = self.sub(exp, k);
                    let z = self.k(0);
                    let r = self.sel(special, z, e);
                    out_u(self, r)
                } else {
                    let m = self.andk(bits, 0x807f_ffff);
                    let k = self.k(0x3f00_0000);
                    let mant = self.or(m, k);
                    let r = self.sel(special, bits, mant);
                    out_u(self, r)
                }
            }
            V::CvtF16F32 => {
                let x = f(self, 0);
                let x = self.half_mods(x, mods);
                let x = self.half_rounded(x);
                let u = self.half_bits(x);
                self.write_half(dst, u, hi(3))
            }
            V::CvtF32F16 => {
                let x = fh(self, 0);
                out_f(self, x)
            }
            V::CvtRpiI32F32 => {
                // Avoid double-rounding `x + 0.5` (which rounds 0.49999997f32 up to 1
                // and shifts odd integers in [2^23, 2^24) by +1).
                let x = f(self, 0);
                let down = self.e(Ty::F32, SsaOp::FloorF32(x));
                let frac = self.e(Ty::F32, SsaOp::SubF32(x, down));
                let half = self.fk(0.5);
                let up = self.e(
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: CmpOp::Ge,
                        ty: CmpType::F32,
                        a: frac,
                        b: half,
                    },
                );
                let one = self.fk(1.0);
                let next = self.fadd(down, one);
                let rounded = self.fsel(up, next, down);
                let r = self.e(Ty::U32, SsaOp::CvtI32F32(rounded));
                out_u(self, r)
            }
            V::CvtFlrI32F32 => {
                let x = f(self, 0);
                let fl = self.e(Ty::F32, SsaOp::FloorF32(x));
                let r = self.e(Ty::U32, SsaOp::CvtI32F32(fl));
                out_u(self, r)
            }
            V::CvtOffF32I4 => {
                let s = self.sbfe(a, 0, 4);
                let x = self.e(Ty::F32, SsaOp::CvtF32I32(s));
                let k = self.fk(0.0625);
                let r = self.fmul(x, k);
                out_f(self, r)
            }
            V::CvtF32Ubyte(n) => {
                let byte = self.bfe(a, u32::from(n) * 8, 8);
                let r = self.e(Ty::F32, SsaOp::CvtF32U32(byte));
                out_f(self, r)
            }
            V::CvtF16U16 | V::CvtF16I16 => {
                let v = h(self, 0);
                let x = if op == V::CvtF16U16 {
                    self.e(Ty::F32, SsaOp::CvtF32U32(v))
                } else {
                    let s = self.sbfe(v, 0, 16);
                    self.e(Ty::F32, SsaOp::CvtF32I32(s))
                };
                out_h(self, x)
            }
            V::CvtU16F16 | V::CvtI16F16 => {
                let x = fh(self, 0);
                let r = if op == V::CvtU16F16 {
                    let u = self.e(Ty::U32, SsaOp::CvtU32F32(x));
                    let m = self.k(0xffff);
                    self.umin(u, m)
                } else {
                    let i = self.e(Ty::U32, SsaOp::CvtI32F32(x));
                    let lo = self.k(-32768i32 as u32);
                    let hi_k = self.k(32767);
                    let c = self.smax(i, lo);
                    self.smin(c, hi_k)
                };
                let r = self.andk(r, 0xffff);
                self.write_half(dst, r, hi(3))
            }
            V::CvtNormI16F16 | V::CvtNormU16F16 => {
                let x = fh(self, 0);
                let r = self.norm16(x, op == V::CvtNormI16F16);
                self.write_half(dst, r, hi(3))
            }
            V::SatPkU8I16 => {
                let lo = self.sbfe(a, 0, 16);
                let hi16 = self.sbfe(a, 16, 16);
                let (z, m) = (self.k(0), self.k(255));
                let lo = self.smax(lo, z);
                let lo = self.smin(lo, m);
                let hi16 = self.smax(hi16, z);
                let hi16 = self.smin(hi16, m);
                let hs = self.shlk(hi16, 8);
                let r = self.or(lo, hs);
                self.write_half(dst, r, hi(3))
            }
            V::RcpIflagF32 => {
                let x = f(self, 0);
                let r = self.e(Ty::F32, SsaOp::RcpF32(x));
                out_f(self, r)
            }
            V::SwapB32 => {
                let Operand::Vgpr(v) = src[0] else {
                    return unsupported("v_swap_b32 with a non-VGPR source");
                };
                let d = self.read_vgpr(dst);
                self.write_vgpr(dst, a);
                self.write_vgpr(v, d);
            }
            V::F16Unary(u) => {
                let x = fh(self, 0);
                let r = match u {
                    F16Un::Rcp => self.e(Ty::F32, SsaOp::RcpF32(x)),
                    F16Un::Sqrt => self.e(Ty::F32, SsaOp::SqrtF32(x)),
                    F16Un::Rsq => self.e(Ty::F32, SsaOp::RsqF32(x)),
                    F16Un::Log => self.e(Ty::F32, SsaOp::Log2F32(x)),
                    F16Un::Exp => self.e(Ty::F32, SsaOp::Exp2F32(x)),
                    F16Un::Floor => self.e(Ty::F32, SsaOp::FloorF32(x)),
                    F16Un::Ceil => self.alu(Ty::F32, AluOp::Ceil, &[x]),
                    F16Un::Trunc => self.alu(Ty::F32, AluOp::Trunc, &[x]),
                    F16Un::Rndne => self.e(Ty::F32, SsaOp::RoundEvenF32(x)),
                    F16Un::Fract => self.e(Ty::F32, SsaOp::FractF32(x)),
                    F16Un::Sin | F16Un::Cos => {
                        let k = self.fk(TWO_PI);
                        let t = self.fmul(x, k);
                        self.alu(
                            Ty::F32,
                            if u == F16Un::Sin {
                                AluOp::Sin
                            } else {
                                AluOp::Cos
                            },
                            &[t],
                        )
                    }
                    F16Un::FrexpMant | F16Un::FrexpExp => {
                        // Exact for normal f16 values, computed on the f32.
                        let bits = self.f2u(x);
                        let exp = self.bfe(bits, 23, 8);
                        let z = self.eqk(exp, 0);
                        let m = self.eqk(exp, 255);
                        let special = self.lor(z, m);
                        if u == F16Un::FrexpExp {
                            let k = self.k(126);
                            let e = self.sub(exp, k);
                            let zero = self.k(0);
                            let r = self.sel(special, zero, e);
                            let r = self.andk(r, 0xffff);
                            self.write_half(dst, r, hi(3));
                            return Ok(());
                        }
                        let mm = self.andk(bits, 0x807f_ffff);
                        let k = self.k(0x3f00_0000);
                        let mant = self.or(mm, k);
                        let r = self.sel(special, bits, mant);
                        self.u2f(r)
                    }
                };
                out_h(self, r)
            }
            V::MulI32I24 | V::MulHiI32I24 => {
                let (x, y) = (self.sbfe(a, 0, 24), self.sbfe(b, 0, 24));
                let r = if op == V::MulI32I24 {
                    self.mul(x, y)
                } else {
                    self.alu(Ty::U32, AluOp::SMulHi, &[x, y])
                };
                out_u(self, r)
            }
            V::MulU32U24 | V::MulHiU32U24 => {
                let (x, y) = (self.andk(a, 0xff_ffff), self.andk(b, 0xff_ffff));
                let r = if op == V::MulU32U24 {
                    self.mul(x, y)
                } else {
                    self.alu(Ty::U32, AluOp::UMulHi, &[x, y])
                };
                out_u(self, r)
            }
            V::MinI32 => {
                let r = self.smin(a, b);
                out_u(self, r)
            }
            V::MaxI32 => {
                let r = self.smax(a, b);
                out_u(self, r)
            }
            V::MinU32 => {
                let r = self.umin(a, b);
                out_u(self, r)
            }
            V::MaxU32 => {
                let r = self.umax(a, b);
                out_u(self, r)
            }
            V::XnorB32 => {
                let x = self.xor(a, b);
                let r = self.not(x);
                out_u(self, r)
            }
            V::AddCoCiU32 | V::SubCoCiU32 | V::SubrevCoCiU32 => {
                let cin = self.read_mask_lane(src[2]);
                let cu = self.b2u(cin);
                let (x, y) = if op == V::SubrevCoCiU32 {
                    (b, a)
                } else {
                    (a, b)
                };
                let (x6, y6, c6) = (self.zext64(x), self.zext64(y), self.zext64(cu));
                if op == V::AddCoCiU32 {
                    let s = self.alu(Ty::U64, AluOp::Add64, &[x6, y6]);
                    let s = self.alu(Ty::U64, AluOp::Add64, &[s, c6]);
                    let hi_w = self.hi64(s);
                    let carry = self.nz(hi_w);
                    let r = self.lo64(s);
                    out_u(self, r);
                    self.write_carry(sdst, carry);
                } else {
                    let yc = self.alu(Ty::U64, AluOp::Add64, &[y6, c6]);
                    let borrow = self.alu(Ty::Bool, AluOp::ULt64, &[x6, yc]);
                    let d = self.sub(x, y);
                    let r = self.sub(d, cu);
                    out_u(self, r);
                    self.write_carry(sdst, borrow);
                }
            }
            V::AddCoU32 => {
                let r = self.add(a, b);
                let carry = self.cmpu(CmpOp::Lt, r, a);
                out_u(self, r);
                self.write_carry(sdst, carry);
            }
            V::SubCoU32 | V::SubrevCoU32 => {
                let (x, y) = if op == V::SubCoU32 { (a, b) } else { (b, a) };
                let r = self.sub(x, y);
                let borrow = self.cmpu(CmpOp::Lt, x, y);
                out_u(self, r);
                self.write_carry(sdst, borrow);
            }
            V::CvtPkrtzF16F32 => {
                let (x, y) = (f(self, 0), f(self, 1));
                let (x, y) = (self.toward_zero_f16(x), self.toward_zero_f16(y));
                let r = self.e(Ty::U32, SsaOp::PackHalf2x16(x, y));
                out_u(self, r)
            }
            V::FmacLegacyF32 => {
                let (x, y) = (f(self, 0), f(self, 1));
                let d = self.read_vgpr(dst);
                let z = self.u2f(d);
                let r = self.fma_legacy(x, y, z);
                out_f(self, r)
            }
            V::FmaLegacyF32 => {
                let (x, y, z) = (f(self, 0), f(self, 1), f(self, 2));
                let r = self.fma_legacy(x, y, z);
                out_f(self, r)
            }
            V::LdexpF16 => {
                let x = fh(self, 0);
                let e = h(self, 1);
                let e = self.sbfe(e, 0, 16);
                let r = self.ldexp(x, e);
                out_h(self, r)
            }
            V::F16Binary(bop) => {
                let (x, y) = (fh(self, 0), fh(self, 1));
                let r = match bop {
                    F16Bin::Add => self.fadd(x, y),
                    F16Bin::Sub => self.e(Ty::F32, SsaOp::SubF32(x, y)),
                    F16Bin::Subrev => self.e(Ty::F32, SsaOp::SubF32(y, x)),
                    F16Bin::Mul => self.fmul(x, y),
                    F16Bin::Max => self.fmax(x, y),
                    F16Bin::Min => self.fmin(x, y),
                };
                out_h(self, r)
            }
            V::FmacF16 => {
                let (x, y) = (fh(self, 0), fh(self, 1));
                let d = self.read_vgpr(dst);
                let z = self.half(d, hi(3));
                let r = self.fma(x, y, z);
                out_h(self, r)
            }
            V::FmaF16 => {
                let (x, y, z) = (fh(self, 0), fh(self, 1), fh(self, 2));
                let r = self.fma(x, y, z);
                out_h(self, r)
            }
            V::Dot2cF32F16 => {
                let d = self.read_vgpr(dst);
                let acc = self.u2f(d);
                let (a0, a1) = (self.half(a, false), self.half(a, true));
                let (b0, b1) = (self.half(b, false), self.half(b, true));
                let t = self.fma(a0, b0, acc);
                let r = self.fma(a1, b1, t);
                out_f(self, r)
            }
            V::Dot4cI32I8 => {
                let mut acc = self.read_vgpr(dst);
                for i in 0..4 {
                    let x = self.sbfe(a, 8 * i, 8);
                    let y = self.sbfe(b, 8 * i, 8);
                    let p = self.mul(x, y);
                    acc = self.add(acc, p);
                }
                out_u(self, acc)
            }
            V::CubeIdF32 | V::CubeScF32 | V::CubeTcF32 | V::CubeMaF32 => {
                let (x, y, z) = (f(self, 0), f(self, 1), f(self, 2));
                let r = self.cube(op, x, y, z);
                out_f(self, r)
            }
            V::BfeI32 => {
                let off = self.andk(b, 31);
                let w0 = self.andk(c, 31);
                let k32 = self.k(32);
                let room = self.sub(k32, off);
                let w = self.umin(w0, room);
                let r = self.e(
                    Ty::U32,
                    SsaOp::BfeI32 {
                        src: a,
                        offset: off,
                        width: w,
                    },
                );
                out_u(self, r)
            }
            V::BfiB32 => {
                let x = self.and(a, b);
                let na = self.not(a);
                let y = self.and(na, c);
                let r = self.or(x, y);
                out_u(self, r)
            }
            V::AlignbitB32 | V::AlignbyteB32 => {
                let v = self.pack64(b, a);
                let s = if op == V::AlignbitB32 {
                    self.andk(c, 31)
                } else {
                    let s = self.andk(c, 3);
                    self.shlk(s, 3)
                };
                let t = self.alu(Ty::U64, AluOp::Lshr64, &[v, s]);
                let r = self.lo64(t);
                out_u(self, r)
            }
            V::Min3F32 | V::Max3F32 | V::Med3F32 => {
                let (x, y, z) = (f(self, 0), f(self, 1), f(self, 2));
                let r = match op {
                    V::Min3F32 => {
                        let t = self.fmin(x, y);
                        self.fmin(t, z)
                    }
                    V::Max3F32 => {
                        let t = self.fmax(x, y);
                        self.fmax(t, z)
                    }
                    _ => self.med3f(x, y, z),
                };
                out_f(self, r)
            }
            V::Min3F16 | V::Max3F16 | V::Med3F16 => {
                let (x, y, z) = (fh(self, 0), fh(self, 1), fh(self, 2));
                let r = match op {
                    V::Min3F16 => {
                        let t = self.fmin(x, y);
                        self.fmin(t, z)
                    }
                    V::Max3F16 => {
                        let t = self.fmax(x, y);
                        self.fmax(t, z)
                    }
                    _ => self.med3f(x, y, z),
                };
                out_h(self, r)
            }
            V::Min3I32 | V::Max3I32 | V::Med3I32 | V::Min3U32 | V::Max3U32 | V::Med3U32 => {
                let r = self.int3(op, a, b, c);
                out_u(self, r)
            }
            V::Min3I16 | V::Max3I16 | V::Med3I16 | V::Min3U16 | V::Max3U16 | V::Med3U16 => {
                let signed = matches!(op, V::Min3I16 | V::Max3I16 | V::Med3I16);
                let ext = |s: &mut Self, i: usize| {
                    let v = h(s, i);
                    if signed { s.sbfe(v, 0, 16) } else { v }
                };
                let (x, y, z) = (ext(self, 0), ext(self, 1), ext(self, 2));
                let as32 = match op {
                    V::Min3I16 => V::Min3I32,
                    V::Max3I16 => V::Max3I32,
                    V::Med3I16 => V::Med3I32,
                    V::Min3U16 => V::Min3U32,
                    V::Max3U16 => V::Max3U32,
                    _ => V::Med3U32,
                };
                let r = self.int3(as32, x, y, z);
                let r = self.andk(r, 0xffff);
                self.write_half(dst, r, hi(3))
            }
            V::SadU8 | V::SadHiU8 | V::MsadU8 => {
                let mut sum = self.k(0);
                for i in 0..4 {
                    let x = self.bfe(a, 8 * i, 8);
                    let y = self.bfe(b, 8 * i, 8);
                    let mx = self.umax(x, y);
                    let mn = self.umin(x, y);
                    let mut d = self.sub(mx, mn);
                    if op == V::MsadU8 {
                        let yz = self.eqk(y, 0);
                        let z = self.k(0);
                        d = self.sel(yz, z, d);
                    }
                    sum = self.add(sum, d);
                }
                if op == V::SadHiU8 {
                    sum = self.shlk(sum, 16);
                }
                let r = self.add(sum, c);
                out_u(self, r)
            }
            V::SadU16 => {
                let mut sum = c;
                for i in 0..2 {
                    let x = self.bfe(a, 16 * i, 16);
                    let y = self.bfe(b, 16 * i, 16);
                    let mx = self.umax(x, y);
                    let mn = self.umin(x, y);
                    let d = self.sub(mx, mn);
                    sum = self.add(sum, d);
                }
                out_u(self, sum)
            }
            V::SadU32 => {
                let mx = self.umax(a, b);
                let mn = self.umin(a, b);
                let d = self.sub(mx, mn);
                let r = self.add(d, c);
                out_u(self, r)
            }
            V::QsadPkU16U8 | V::MqsadPkU16U8 | V::MqsadU32U8 => {
                // src0 is 64-bit (8 bytes: lo = src[0], hi = src[0]+1).
                let a_lo = a;
                let a_hi = match src[0] {
                    Operand::Vgpr(v) => self.read_vgpr(v.wrapping_add(1)),
                    Operand::Sgpr(s) => self.read_sgpr(s.wrapping_add(1)),
                    _ => self.k(0),
                };
                let masked = op != V::QsadPkU16U8;
                let mut sums = [self.k(0); 4];
                for (k, slot) in sums.iter_mut().enumerate() {
                    let mut acc = self.k(0);
                    for j in 0..4u32 {
                        let byte_idx = k as u32 + j;
                        let x = if byte_idx < 4 {
                            self.bfe(a_lo, 8 * byte_idx, 8)
                        } else {
                            self.bfe(a_hi, 8 * (byte_idx - 4), 8)
                        };
                        let y = self.bfe(b, 8 * j, 8);
                        let mx = self.umax(x, y);
                        let mn = self.umin(x, y);
                        let mut d = self.sub(mx, mn);
                        if masked {
                            let yz = self.eqk(y, 0);
                            let z = self.k(0);
                            d = self.sel(yz, z, d);
                        }
                        acc = self.add(acc, d);
                    }
                    *slot = acc;
                }
                if op == V::MqsadU32U8 {
                    // Every accumulator before any result: `dst` may overlap.
                    let mut out = [c; 4];
                    for (k, (&s, r)) in sums.iter().zip(&mut out).enumerate() {
                        let ck = match src[2] {
                            Operand::Vgpr(v) => self.read_vgpr(v.wrapping_add(k as u8)),
                            Operand::Sgpr(sg) => self.read_sgpr(sg.wrapping_add(k as u8)),
                            _ => c,
                        };
                        *r = self.add(s, ck);
                    }
                    for (k, r) in (0u8..).zip(out) {
                        self.write_vgpr(dst.wrapping_add(k), r);
                    }
                } else {
                    let c_lo = c;
                    let c_hi = match src[2] {
                        Operand::Vgpr(v) => self.read_vgpr(v.wrapping_add(1)),
                        Operand::Sgpr(sg) => self.read_sgpr(sg.wrapping_add(1)),
                        _ => self.k(0),
                    };
                    let mut pack = |s0, s1, cword| {
                        let lo16 = self.andk(cword, 0xffff);
                        let hi16 = self.bfe(cword, 16, 16);
                        let r0 = self.add(s0, lo16);
                        let r0 = self.andk(r0, 0xffff);
                        let r1 = self.add(s1, hi16);
                        let r1 = self.shlk(r1, 16);
                        self.or(r0, r1)
                    };
                    let out0 = pack(sums[0], sums[1], c_lo);
                    let out1 = pack(sums[2], sums[3], c_hi);
                    self.write_vgpr(dst, out0);
                    self.write_vgpr(dst.wrapping_add(1), out1);
                }
            }
            V::LerpU8 => {
                let mut r = self.k(0);
                for i in 0..4 {
                    let x = self.bfe(a, 8 * i, 8);
                    let y = self.bfe(b, 8 * i, 8);
                    let z = self.bfe(c, 8 * i, 1);
                    let s = self.add(x, y);
                    let s = self.add(s, z);
                    let s = self.shrk(s, 1);
                    let s = self.andk(s, 0xff);
                    let p = self.shlk(s, 8 * i);
                    r = self.or(r, p);
                }
                out_u(self, r)
            }
            V::CvtPkU8F32 => {
                let x = f(self, 0);
                let x = self.e(Ty::F32, SsaOp::RoundEvenF32(x));
                let x = self.fclamp(x, 0.0, 255.0);
                let v = self.e(Ty::U32, SsaOp::CvtU32F32(x));
                let byte = self.andk(b, 3);
                let sh = self.shlk(byte, 3);
                let kf = self.k(0xff);
                let m = self.shl(kf, sh);
                let nm = self.not(m);
                let keep = self.and(c, nm);
                let p = self.shl(v, sh);
                let r = self.or(keep, p);
                out_u(self, r)
            }
            V::DivFixupF32 | V::DivFixupF16 => {
                // fixup(quotient, denominator, numerator) = numerator / denominator
                // with IEEE special cases, which OpFDiv already gives.
                if op == V::DivFixupF16 {
                    let (d, n) = (fh(self, 1), fh(self, 2));
                    let r = self.alu(Ty::F32, AluOp::FDiv, &[n, d]);
                    out_h(self, r)
                } else {
                    let (d, n) = (f(self, 1), f(self, 2));
                    let r = self.alu(Ty::F32, AluOp::FDiv, &[n, d]);
                    out_f(self, r)
                }
            }
            V::DivScaleF32 => {
                // No pre-scaling: the numerator / denominator pass through and
                // VCC (the `div_fmas` scale request) stays clear.
                let x = f(self, 0);
                out_f(self, x);
                let no = self.kb(false);
                self.write_carry(sdst, no);
            }
            V::DivFmasF32 => {
                let (x, y, z) = (f(self, 0), f(self, 1), f(self, 2));
                let r = self.fma(x, y, z);
                out_f(self, r)
            }
            V::MulLitF32 => {
                // The `lit` specular multiply: -MAX_FLOAT when the exponent
                // inputs cannot take a logarithm.
                let (x, y, z) = (f(self, 0), f(self, 1), f(self, 2));
                let lowest = self.fk(-f32::MAX);
                let zero = self.fk(0.0);
                let y_nan = self.alu(Ty::Bool, AluOp::IsNan, &[y]);
                let y_inf = self.alu(Ty::Bool, AluOp::IsInf, &[y]);
                let y_low = self.cmpf(CmpOp::Eq, y, lowest);
                let z_nan = self.alu(Ty::Bool, AluOp::IsNan, &[z]);
                let z_nonpos = self.cmpf(CmpOp::Le, z, zero);
                let mut bad = self.lor(y_nan, y_inf);
                for c in [y_low, z_nan, z_nonpos] {
                    bad = self.lor(bad, c);
                }
                let product = self.e(Ty::F32, SsaOp::MulLegacyF32(x, y));
                let r = self.fsel(bad, lowest, product);
                out_f(self, r)
            }
            V::MulLoU32 => {
                let r = self.mul(a, b);
                out_u(self, r)
            }
            V::MulHiU32 => {
                let r = self.alu(Ty::U32, AluOp::UMulHi, &[a, b]);
                out_u(self, r)
            }
            V::MulHiI32 => {
                let r = self.alu(Ty::U32, AluOp::SMulHi, &[a, b]);
                out_u(self, r)
            }
            V::Xor3B32 => {
                let x = self.xor(a, b);
                let r = self.xor(x, c);
                out_u(self, r)
            }
            V::LshlrevB64 | V::LshrrevB64 | V::AshrrevI64 => {
                let v = if op == V::AshrrevI64 {
                    self.read_i64(src[1])
                } else {
                    self.read_v64(src[1])
                };
                let s = self.andk(a, 63);
                let aop = match op {
                    V::LshlrevB64 => AluOp::Shl64,
                    V::LshrrevB64 => AluOp::Lshr64,
                    _ => AluOp::Ashr64,
                };
                let r = self.alu(Ty::U64, aop, &[v, s]);
                self.write_vgpr64(dst, r);
            }
            V::PermB32 => {
                if let Some(sel) = self.m.const_u32.get(&c).copied() {
                    // Fold constant-selector v_perm_b32 directly into minimal
                    // mask/shift/or/sign-extend ops instead of 60+ dynamic ops.
                    let mut const_mask = 0u32;
                    let mut acc: Option<ValueId> = None;
                    let mut combine = |this: &mut Self, term: ValueId| {
                        acc = Some(match acc {
                            Some(prev) => this.or(prev, term),
                            None => term,
                        });
                    };
                    for i in 0..4u32 {
                        let s = (sel >> (8 * i)) & 0xff;
                        match s {
                            0..=7 => {
                                let src = if s < 4 { b } else { a };
                                let src_byte = s & 3;
                                let dst_byte = i;
                                let shifted = if dst_byte == src_byte {
                                    src
                                } else if dst_byte > src_byte {
                                    self.shlk(src, (dst_byte - src_byte) * 8)
                                } else {
                                    self.shrk(src, (src_byte - dst_byte) * 8)
                                };
                                let masked = self.andk(shifted, 0xffu32 << (dst_byte * 8));
                                combine(self, masked);
                            }
                            8..=11 => {
                                let src = if s < 10 { b } else { a };
                                let sign_bit = if (s & 1) == 0 { 15u32 } else { 31u32 };
                                let shifted = self.shrk(src, sign_bit);
                                let bit01 = self.andk(shifted, 1);
                                let kff = self.k(0xffu32 << (i * 8));
                                let masked = self.mul(bit01, kff);
                                combine(self, masked);
                            }
                            12 => {}
                            _ => {
                                const_mask |= 0xffu32 << (i * 8);
                            }
                        }
                    }
                    let r = match (acc, const_mask) {
                        (None, m) => self.k(m),
                        (Some(v), 0) => v,
                        (Some(v), m) => {
                            let km = self.k(m);
                            self.or(v, km)
                        }
                    };
                    return {
                        let _: () = out_u(self, r);
                        Ok(())
                    };
                }
                let v = self.pack64(b, a);
                let mut r = self.k(0);
                for i in 0..4u32 {
                    let s = self.bfe(c, 8 * i, 8);
                    let s7 = self.andk(s, 7);
                    let sh = self.shlk(s7, 3);
                    let t = self.alu(Ty::U64, AluOp::Lshr64, &[v, sh]);
                    let lo = self.lo64(t);
                    let mut byte = self.andk(lo, 0xff);
                    // 8..11: sign of bytes 1, 3, 5, 7; 12: 0x00; 13+: 0xff.
                    for (sv, bit) in [(8u32, 15u32), (9, 31), (10, 47), (11, 63)] {
                        let is = self.eqk(s, sv);
                        let sb = self.k(bit);
                        let t = self.alu(Ty::U64, AluOp::Lshr64, &[v, sb]);
                        let l = self.lo64(t);
                        let one = self.andk(l, 1);
                        let kff = self.k(0xff);
                        let ext = self.mul(one, kff);
                        byte = self.sel(is, ext, byte);
                    }
                    let k12 = self.k(12);
                    let is12 = self.eqk(s, 12);
                    let gt12 = self.cmpu(CmpOp::Gt, s, k12);
                    let z = self.k(0);
                    let ff = self.k(0xff);
                    byte = self.sel(is12, z, byte);
                    byte = self.sel(gt12, ff, byte);
                    let p = self.shlk(byte, 8 * i);
                    r = self.or(r, p);
                }
                out_u(self, r)
            }
            V::XadU32 => {
                let x = self.xor(a, b);
                let r = self.add(x, c);
                out_u(self, r)
            }
            V::ReadlaneB32 => {
                // The named lane of this wave. Never through group-shared
                // memory: a group of 128 is two waves, which would share its 64
                // slots, and its barriers hang a group of which one wave
                // branches around the read.
                let lane = self.andk(b, 63);
                let v = self.e(Ty::U32, SsaOp::WaveShuffle { val: a, lane });
                self.write_sgpr(dst, v);
            }
            V::WritelaneB32 => {
                // Ignores EXEC: only the selected lane changes.
                let l = self.andk(b, 63);
                let me = self.alu(Ty::U32, AluOp::LaneId64, &[]);
                let is = self.cmpu(CmpOp::Eq, me, l);
                let old = self.read_vgpr(dst);
                let r = self.sel(is, a, old);
                self.vgpr.insert(dst, r);
            }
            V::LdexpF32 => {
                let x = f(self, 0);
                let r = self.ldexp(x, b);
                out_f(self, r)
            }
            V::BfmB32 => {
                let w = self.andk(a, 31);
                let o = self.andk(b, 31);
                let m = self.low_mask(w);
                let r = self.shl(m, o);
                out_u(self, r)
            }
            V::BcntU32B32 => {
                let p = self.popc(a);
                let r = self.add(p, b);
                out_u(self, r)
            }
            V::MbcntLoU32B32 | V::MbcntHiU32B32 => {
                let lane = self.alu(Ty::U32, AluOp::LaneId64, &[]);
                let k32 = self.k(32);
                let n = if op == V::MbcntLoU32B32 {
                    self.umin(lane, k32)
                } else {
                    let m = self.umax(lane, k32);
                    self.sub(m, k32)
                };
                let m = self.low_mask(n);
                let x = self.and(a, m);
                let p = self.popc(x);
                let r = self.add(p, b);
                out_u(self, r)
            }
            V::CvtPknormI16F32 | V::CvtPknormU16F32 | V::CvtPknormI16F16 | V::CvtPknormU16F16 => {
                // Vulkan's own packing is this instruction on AMD: one op.
                let packing = match op {
                    V::CvtPknormI16F32 => Some(AluOp::PackSnorm2x16),
                    V::CvtPknormU16F32 => Some(AluOp::PackUnorm2x16),
                    _ => None,
                };
                if let Some(packing) = packing {
                    let (mut x, mut y) = (f(self, 0), f(self, 1));
                    // (Signed, the RX 580's driver packs a NaN as -1.)
                    if op == V::CvtPknormI16F32 {
                        for v in [&mut x, &mut y] {
                            let nan = self.alu(Ty::Bool, AluOp::IsNan, &[*v]);
                            let (zero, bits) = (self.k(0), self.f2u(*v));
                            let bits = self.sel(nan, zero, bits);
                            *v = self.u2f(bits);
                        }
                    }
                    let r = self.alu(Ty::U32, packing, &[x, y]);
                    out_u(self, r);
                    return Ok(());
                }
                let signed = matches!(op, V::CvtPknormI16F32 | V::CvtPknormI16F16);
                let (x, y) = if matches!(op, V::CvtPknormI16F32 | V::CvtPknormU16F32) {
                    (f(self, 0), f(self, 1))
                } else {
                    (fh(self, 0), fh(self, 1))
                };
                let lo = self.norm16(x, signed);
                let hi16 = self.norm16(y, signed);
                let hs = self.shlk(hi16, 16);
                let r = self.or(lo, hs);
                out_u(self, r)
            }
            V::CvtPkU16U32 => {
                let m = self.k(0xffff);
                let lo = self.umin(a, m);
                let hi16 = self.umin(b, m);
                let hs = self.shlk(hi16, 16);
                let r = self.or(lo, hs);
                out_u(self, r)
            }
            V::CvtPkI16I32 => {
                let lo_k = self.k(-32768i32 as u32);
                let hi_k = self.k(32767);
                let x = self.smax(a, lo_k);
                let x = self.smin(x, hi_k);
                let y = self.smax(b, lo_k);
                let y = self.smin(y, hi_k);
                let lo = self.andk(x, 0xffff);
                let hs = self.shlk(y, 16);
                let r = self.or(lo, hs);
                out_u(self, r)
            }
            V::PackB32F16 => {
                // (The bits as they are, but for the signs: a NaN stays the same.)
                let [x, y] = [0, 1].map(|i| {
                    let mut v = h(self, i);
                    if mods.abs & (1 << i) != 0 {
                        v = self.andk(v, 0x7fff);
                    }
                    if mods.neg & (1 << i) != 0 {
                        let sign = self.k(0x8000);
                        v = self.xor(v, sign);
                    }
                    v
                });
                let ys = self.shlk(y, 16);
                let r = self.or(x, ys);
                out_u(self, r)
            }
            V::Add3U32 => {
                let x = self.add(a, b);
                let r = self.add(x, c);
                out_u(self, r)
            }
            V::LshlOrB32 => {
                let s = self.andk(b, 31);
                let x = self.shl(a, s);
                let r = self.or(x, c);
                out_u(self, r)
            }
            V::AndOrB32 => {
                let x = self.and(a, b);
                let r = self.or(x, c);
                out_u(self, r)
            }
            V::Or3B32 => {
                let x = self.or(a, b);
                let r = self.or(x, c);
                out_u(self, r)
            }
            V::MadU32U16 | V::MadI32I16 => {
                let (x, y) = (h(self, 0), h(self, 1));
                let (x, y) = if op == V::MadI32I16 {
                    (self.sbfe(x, 0, 16), self.sbfe(y, 0, 16))
                } else {
                    (x, y)
                };
                let p = self.mul(x, y);
                let r = self.add(p, c);
                out_u(self, r)
            }
            V::MadU16 | V::MadI16 => {
                let (x, y, z) = (h(self, 0), h(self, 1), h(self, 2));
                let p = self.mul(x, y);
                let r = self.add(p, z);
                let r = self.andk(r, 0xffff);
                self.write_half(dst, r, hi(3))
            }
            V::SubNcI32 => {
                let r = self.sub(a, b);
                out_u(self, r)
            }
            V::AddNcI32 => {
                let r = self.add(a, b);
                out_u(self, r)
            }
            V::I16(iop) => {
                let (x, y) = (h(self, 0), h(self, 1));
                let r = match iop {
                    I16Op::AddU | I16Op::AddI => self.add(x, y),
                    I16Op::SubU | I16Op::SubI => self.sub(x, y),
                    I16Op::MulLo => self.mul(x, y),
                    I16Op::Lshrrev => {
                        let s = self.andk(x, 15);
                        self.shr(y, s)
                    }
                    I16Op::Ashrrev => {
                        let s = self.andk(x, 15);
                        let ys = self.sbfe(y, 0, 16);
                        self.sar(ys, s)
                    }
                    I16Op::Lshlrev => {
                        let s = self.andk(x, 15);
                        self.shl(y, s)
                    }
                    I16Op::MaxU => self.umax(x, y),
                    I16Op::MinU => self.umin(x, y),
                    I16Op::MaxI | I16Op::MinI => {
                        let (xs, ys) = (self.sbfe(x, 0, 16), self.sbfe(y, 0, 16));
                        if iop == I16Op::MaxI {
                            self.smax(xs, ys)
                        } else {
                            self.smin(xs, ys)
                        }
                    }
                };
                let r = self.andk(r, 0xffff);
                self.write_half(dst, r, hi(3))
            }
            V::F64(_)
            | V::Movrels
            | V::Movreld
            | V::Movrelsd
            | V::Movrelsd2
            | V::FmaMkF32
            | V::FmaAkF32
            | V::Nop => unreachable!("handled above"),
        }
        Ok(())
    }

    /// `round(clamp(x) * 32767 | 65535)` as 16 bits.
    fn norm16(&mut self, x: ValueId, signed: bool) -> ValueId {
        // Held to its range as an integer: the conversion saturates and turns
        // NaN to 0, where a clamp of the float turns it to the lowest value.
        let (lo, hi) = if signed {
            (-32767i32 as u32, 32767)
        } else {
            (0, 65535)
        };
        let (kf, lo, hi) = (self.fk(hi as f32), self.k(lo), self.k(hi));
        let s = self.fmul(x, kf);
        let r = self.e(Ty::F32, SsaOp::RoundEvenF32(s));
        let i = self.e(Ty::U32, SsaOp::CvtI32F32(r));
        let i = self.smax(i, lo);
        let i = self.smin(i, hi);
        self.andk(i, 0xffff)
    }

    /// `x * 2^e`, in two steps: the host's is defined for no more than 128 at
    /// once. (No f32 gets past these ends but as 0 or infinity.)
    fn ldexp(&mut self, x: ValueId, e: ValueId) -> ValueId {
        let (lo, hi) = (self.k(-252i32 as u32), self.k(254));
        let e = self.smax(e, lo);
        let e = self.smin(e, hi);
        let one = self.k(1);
        let first = self.sar(e, one);
        let rest = self.sub(e, first);
        let x = self.alu(Ty::F32, AluOp::Ldexp, &[x, first]);
        self.alu(Ty::F32, AluOp::Ldexp, &[x, rest])
    }

    fn med3f(&mut self, x: ValueId, y: ValueId, z: ValueId) -> ValueId {
        // MED3_CLAMP: if two operands are finite normal constants (including
        // 0.0 when NVIDIA host-float `NMin`/`NMax` lowering is active),
        // lower directly to 2 ops `fmin(fmax(val, lo), hi)` instead of 4.
        let host_float = self.m.stage_config.nvidia_exact_float.is_some()
            || crate::envx::var_os("STRATA_HOST_FLOAT").is_some_and(|v| v != "0" && !v.is_empty());
        if crate::envx::var_os("STRATA_MED3_CLAMP").is_none_or(|v| v != "0") {
            let const_f = |m: &crate::ssa::SsaModule, id: ValueId| -> Option<f32> {
                let bits = *m.const_f32.get(&id)?;
                let v = f32::from_bits(bits);
                (v.is_finite() && (host_float || v != 0.0)).then_some(v)
            };
            let vals = [
                (x, const_f(&self.m, x)),
                (y, const_f(&self.m, y)),
                (z, const_f(&self.m, z)),
            ];
            let consts: Vec<(ValueId, f32)> = vals
                .iter()
                .filter_map(|&(id, c)| c.map(|v| (id, v)))
                .collect();
            if consts.len() == 2 {
                let var = vals.iter().find(|&&(_, c)| c.is_none()).unwrap().0;
                let (lo_id, hi_id) = if consts[0].1 <= consts[1].1 {
                    (consts[0].0, consts[1].0)
                } else {
                    (consts[1].0, consts[0].0)
                };
                let clamped_lo = self.fmax(var, lo_id);
                return self.fmin(clamped_lo, hi_id);
            }
        }
        // With a NaN among them the result is the least of the others (GCN:
        // `min3`). Constants are none, and two of them, the lesser first
        // after the variable, give that as they are.
        let known = |s: &Self, v: ValueId| {
            let v = f32::from_bits(*s.m.const_f32.get(&v)?);
            (!v.is_nan()).then_some(v)
        };
        let mut args = [x, y, z];
        args.sort_by(|&a, &b| {
            let key = |v| known(self, v).unwrap_or(f32::NEG_INFINITY);
            key(a).total_cmp(&key(b))
        });
        let unknown: Vec<ValueId> = args
            .into_iter()
            .filter(|&v| known(self, v).is_none())
            .collect();
        let [x, y, z] = match unknown[..] {
            // Not first where it is compared equal to a constant -inf.
            [v] => {
                let rest: Vec<ValueId> = args.into_iter().filter(|&a| a != v).collect();
                match rest[..] {
                    [lo, hi] => [v, lo, hi],
                    _ => args,
                }
            }
            _ => args,
        };
        let mn = self.fmin(x, y);
        let mx = self.fmax(x, y);
        let t = self.fmin(mx, z);
        let r = self.fmax(mn, t);
        if unknown.len() < 2 {
            return r;
        }
        let mut any = None;
        for v in unknown {
            let nan = self.alu(Ty::Bool, AluOp::IsNan, &[v]);
            any = Some(any.map_or(nan, |a| self.lor(a, nan)));
        }
        let least = self.fmin(mn, z);
        let (least, r) = (self.f2u(least), self.f2u(r));
        let r = self.sel(any.expect("two or more"), least, r);
        self.u2f(r)
    }

    fn int3(&mut self, op: ValuOp, a: ValueId, b: ValueId, c: ValueId) -> ValueId {
        use ValuOp as V;
        let signed = matches!(op, V::Min3I32 | V::Max3I32 | V::Med3I32);
        let (mn, mx): (
            fn(&mut Self, ValueId, ValueId) -> ValueId,
            fn(&mut Self, ValueId, ValueId) -> ValueId,
        ) = if signed {
            (Self::smin, Self::smax)
        } else {
            (Self::umin, Self::umax)
        };
        match op {
            V::Min3I32 | V::Min3U32 => {
                let t = mn(self, a, b);
                mn(self, t, c)
            }
            V::Max3I32 | V::Max3U32 => {
                let t = mx(self, a, b);
                mx(self, t, c)
            }
            _ => {
                let lo = mn(self, a, b);
                let hi = mx(self, a, b);
                let t = mn(self, hi, c);
                mx(self, lo, t)
            }
        }
    }

    /// `v_cube{id,sc,tc,ma}_f32`.
    fn cube(&mut self, op: ValuOp, x: ValueId, y: ValueId, z: ValueId) -> ValueId {
        let ax = self.alu(Ty::F32, AluOp::Abs, &[x]);
        let ay = self.alu(Ty::F32, AluOp::Abs, &[y]);
        let az = self.alu(Ty::F32, AluOp::Abs, &[z]);
        let z_major = {
            let a = self.cmpf(CmpOp::Ge, az, ax);
            let b = self.cmpf(CmpOp::Ge, az, ay);
            self.land(a, b)
        };
        let y_major = self.cmpf(CmpOp::Ge, ay, ax);
        let zero = self.fk(0.0);
        let xn = self.cmpf(CmpOp::Lt, x, zero);
        let yn = self.cmpf(CmpOp::Lt, y, zero);
        let zn = self.cmpf(CmpOp::Lt, z, zero);
        let nx = self.alu(Ty::F32, AluOp::Neg, &[x]);
        let ny = self.alu(Ty::F32, AluOp::Neg, &[y]);
        let nz = self.alu(Ty::F32, AluOp::Neg, &[z]);
        // (z-major, y-major, x-major) candidates.
        let (zc, yc, xc) = match op {
            ValuOp::CubeIdF32 => {
                let pick = |s: &mut Self, c: ValueId, n: f32, p: f32| {
                    let (kn, kp) = (s.fk(n), s.fk(p));
                    s.fsel(c, kn, kp)
                };
                (
                    pick(self, zn, 5.0, 4.0),
                    pick(self, yn, 3.0, 2.0),
                    pick(self, xn, 1.0, 0.0),
                )
            }
            ValuOp::CubeScF32 => (self.fsel(zn, nx, x), x, self.fsel(xn, z, nz)),
            ValuOp::CubeTcF32 => (ny, self.fsel(yn, nz, z), ny),
            _ => {
                let two = self.fk(2.0);
                (self.fmul(z, two), self.fmul(y, two), self.fmul(x, two))
            }
        };
        let r = self.fsel(y_major, yc, xc);
        self.fsel(z_major, zc, r)
    }

    /// Synthesizes RDNA2 vertex-attribute loads into `v4..` at a vertex
    /// shader's `s_swappc_b64` fetch-shader boundary using `s[28:29]` as the
    /// vertex-buffer `V#` table BDA.
    fn emit_vertex_fetch(&mut self, inputs: &[VertexInputElement]) {
        let blk = self.cur_block;
        let tbl_lo = self.read_sgpr(28);
        let tbl_hi = self.read_sgpr(29);
        let tbl_addr = self.m.emit(
            blk,
            Ty::U64,
            SsaOp::PackU64 {
                lo: tbl_lo,
                hi: tbl_hi,
            },
        );
        let zero = self.k(0);
        let one_f_bits = self.k(1.0f32.to_bits());
        let w8 = self.k(8);
        let w10 = self.k(10);
        let w2 = self.k(2);
        let w16 = self.k(16);

        for (idx, elem) in inputs.iter().enumerate() {
            if idx >= 32 {
                break;
            }
            if elem.unused {
                continue;
            }
            let dst_base = elem.vgpr.unwrap_or(4u8 + (idx as u8) * 4);
            let slot_off = elem.input_slot.saturating_mul(16);
            let w0 = self.m.emit(
                blk,
                Ty::U32,
                SsaOp::BdaLoad {
                    addr: tbl_addr,
                    byte_offset: slot_off,
                    count: 1,
                },
            );
            let w1 = self.m.emit(
                blk,
                Ty::U32,
                SsaOp::BdaLoad {
                    addr: tbl_addr,
                    byte_offset: slot_off + 4,
                    count: 1,
                },
            );
            let base_hi = self.andk(w1, 0xFFFF);
            let vb_base = self.m.emit(
                blk,
                Ty::U64,
                SsaOp::PackU64 {
                    lo: w0,
                    hi: base_hi,
                },
            );
            let w1_hi = self.shr(w1, w16);
            let stride = self.andk(w1_hi, 0x3FFF);
            let vidx = if elem.per_instance {
                let raw = self.read_vgpr(3);
                if elem.instance_step_rate == 0 {
                    zero
                } else if elem.instance_step_rate == 1 {
                    raw
                } else if elem.instance_step_rate.is_power_of_two() {
                    let s = self.k(elem.instance_step_rate.trailing_zeros());
                    self.shr(raw, s)
                } else {
                    let raw_f = self.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(raw));
                    let rate_f = self.fk(elem.instance_step_rate as f32);
                    let q_f = self.m.emit(
                        blk,
                        Ty::F32,
                        SsaOp::Alu {
                            op: AluOp::FDiv,
                            args: vec![raw_f, rate_f],
                        },
                    );
                    let q_floor = self.m.emit(blk, Ty::F32, SsaOp::FloorF32(q_f));
                    self.m.emit(blk, Ty::U32, SsaOp::CvtU32F32(q_floor))
                }
            } else {
                self.read_vgpr(0)
            };
            let stride_off = self.m.emit(blk, Ty::U32, SsaOp::MulU32(vidx, stride));
            let boff = self.k(elem.byte_offset);
            let elem_off = self.add(stride_off, boff);
            let off64 = self.m.emit(
                blk,
                Ty::U64,
                SsaOp::PackU64 {
                    lo: elem_off,
                    hi: zero,
                },
            );
            let elem_addr = self.m.emit(blk, Ty::U64, SsaOp::AddU64(vb_base, off64));
            let load_dw = |s: &mut Self, dw: u32| -> ValueId {
                s.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::BdaLoad {
                        addr: elem_addr,
                        byte_offset: dw * 4,
                        count: 1,
                    },
                )
            };
            let f_to_bits = |s: &mut Self, f: ValueId| -> ValueId {
                s.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(f))
            };
            let comps: [ValueId; 4] = match elem.dxgi_format {
                // R32G32B32A32_TYPELESS / FLOAT / UINT / SINT
                1..=4 => [
                    load_dw(self, 0),
                    load_dw(self, 1),
                    load_dw(self, 2),
                    load_dw(self, 3),
                ],
                // R32G32B32_TYPELESS / FLOAT / UINT / SINT
                5..=8 => [
                    load_dw(self, 0),
                    load_dw(self, 1),
                    load_dw(self, 2),
                    one_f_bits,
                ],
                // R32G32_TYPELESS / FLOAT / UINT / SINT
                15..=18 => [load_dw(self, 0), load_dw(self, 1), zero, one_f_bits],
                // R32_TYPELESS / FLOAT / UINT / SINT
                39..=43 => [load_dw(self, 0), zero, zero, one_f_bits],
                // R8G8B8A8_UNORM / UNORM_SRGB / B8G8R8A8_UNORM / UNORM_SRGB
                28 | 29 | 87 | 91 => {
                    let word = load_dw(self, 0);
                    let scale = self.fk(1.0 / 255.0);
                    let order = if matches!(elem.dxgi_format, 87 | 91) {
                        [2u32, 1, 0, 3]
                    } else {
                        [0u32, 1, 2, 3]
                    };
                    order.map(|c| {
                        let off = self.k(c * 8);
                        let b = self.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::BfeU32 {
                                src: word,
                                offset: off,
                                width: w8,
                            },
                        );
                        let f = self.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(b));
                        let s = self.fmul(f, scale);
                        f_to_bits(self, s)
                    })
                }
                // R8G8B8A8_UINT
                30 => {
                    let word = load_dw(self, 0);
                    [0u32, 1, 2, 3].map(|c| {
                        let off = self.k(c * 8);
                        self.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::BfeU32 {
                                src: word,
                                offset: off,
                                width: w8,
                            },
                        )
                    })
                }
                // R8G8B8A8_SNORM
                31 => {
                    let word = load_dw(self, 0);
                    let scale = self.fk(1.0 / 127.0);
                    let neg1 = self.fk(-1.0);
                    let pos1 = self.fk(1.0);
                    [0u32, 1, 2, 3].map(|c| {
                        let off = self.k(c * 8);
                        let b = self.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::BfeI32 {
                                src: word,
                                offset: off,
                                width: w8,
                            },
                        );
                        let f = self.m.emit(blk, Ty::F32, SsaOp::CvtF32I32(b));
                        let s = self.fmul(f, scale);
                        let floored = self.fmax(s, neg1);
                        let clamped = self.fmin(floored, pos1);
                        f_to_bits(self, clamped)
                    })
                }
                // R8G8B8A8_SINT
                32 => {
                    let word = load_dw(self, 0);
                    [0u32, 1, 2, 3].map(|c| {
                        let off = self.k(c * 8);
                        self.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::BfeI32 {
                                src: word,
                                offset: off,
                                width: w8,
                            },
                        )
                    })
                }
                // R16G16B16A16_FLOAT
                10 => {
                    let dw0 = load_dw(self, 0);
                    let dw1 = load_dw(self, 1);
                    let dw0_hi = self.shr(dw0, w16);
                    let dw1_hi = self.shr(dw1, w16);
                    [dw0, dw0_hi, dw1, dw1_hi].map(|h| {
                        let f = self.m.emit(blk, Ty::F32, SsaOp::HalfToF32(h));
                        f_to_bits(self, f)
                    })
                }
                // R16G16B16A16_UNORM
                11 => {
                    let dw0 = load_dw(self, 0);
                    let dw1 = load_dw(self, 1);
                    let scale = self.fk(1.0 / 65535.0);
                    let dw0_hi = self.shr(dw0, w16);
                    let dw1_hi = self.shr(dw1, w16);
                    [dw0, dw0_hi, dw1, dw1_hi].map(|raw| {
                        let u = self.andk(raw, 0xFFFF);
                        let f = self.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(u));
                        let s = self.fmul(f, scale);
                        f_to_bits(self, s)
                    })
                }
                // R16G16_FLOAT
                34 => {
                    let dw0 = load_dw(self, 0);
                    let dw0_hi = self.shr(dw0, w16);
                    let f0 = self.m.emit(blk, Ty::F32, SsaOp::HalfToF32(dw0));
                    let f1 = self.m.emit(blk, Ty::F32, SsaOp::HalfToF32(dw0_hi));
                    [f_to_bits(self, f0), f_to_bits(self, f1), zero, one_f_bits]
                }
                // R16G16_UNORM
                35 => {
                    let dw0 = load_dw(self, 0);
                    let scale = self.fk(1.0 / 65535.0);
                    let u0 = self.andk(dw0, 0xFFFF);
                    let u1 = self.shr(dw0, w16);
                    let c0 = self.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(u0));
                    let f0 = self.fmul(c0, scale);
                    let c1 = self.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(u1));
                    let f1 = self.fmul(c1, scale);
                    [f_to_bits(self, f0), f_to_bits(self, f1), zero, one_f_bits]
                }
                // R10G10B10A2_UNORM
                24 => {
                    let word = load_dw(self, 0);
                    let scale_rgb = self.fk(1.0 / 1023.0);
                    let scale_a = self.fk(1.0 / 3.0);
                    let o0 = self.k(0);
                    let o20 = self.k(20);
                    let o30 = self.k(30);
                    [
                        (o0, w10, scale_rgb),
                        (w10, w10, scale_rgb),
                        (o20, w10, scale_rgb),
                        (o30, w2, scale_a),
                    ]
                    .map(|(off, width, scale)| {
                        let u = self.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::BfeU32 {
                                src: word,
                                offset: off,
                                width,
                            },
                        );
                        let f = self.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(u));
                        let s = self.fmul(f, scale);
                        f_to_bits(self, s)
                    })
                }
                _ => [load_dw(self, 0), zero, zero, one_f_bits],
            };
            for (c, val) in comps.into_iter().enumerate() {
                self.write_vgpr(dst_base + c as u8, val);
            }
        }
    }
}

/// Whether source `i` of `op` is a half float.
fn f16_operand(op: ValuOp, i: usize) -> bool {
    use ValuOp as V;
    match op {
        V::LdexpF16 => i == 0,
        V::F16Unary(_)
        | V::F16Binary(_)
        | V::FmacF16
        | V::FmaF16
        | V::Min3F16
        | V::Max3F16
        | V::Med3F16
        | V::CvtF32F16
        | V::CvtU16F16
        | V::CvtI16F16
        | V::CvtNormI16F16
        | V::CvtNormU16F16
        | V::CvtPknormI16F16
        | V::CvtPknormU16F16
        | V::DivFixupF16
        | V::PackB32F16
        | V::Dot2cF32F16 => true,
        _ => false,
    }
}

/// As [`f16_operand`], for the instruction under an SDWA / DPP modifier.
fn f16_source(inst: &Inst, i: usize) -> bool {
    match inst {
        Inst::Valu { op, .. } => f16_operand(*op, i),
        Inst::VCmp { op, ty, .. } | Inst::VCmpx { op, ty, .. } => {
            *ty == CmpType::F16 && (*op != CmpOp::Class || i == 0)
        }
        _ => false,
    }
}

/// Whether a non-[`Inst::Valu`] instruction writes one f32, which `omod` and
/// `clamp` then change.
fn float_result(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::VAddF32 { .. }
            | Inst::VSubF32 { .. }
            | Inst::VMulF32 { .. }
            | Inst::VMinF32 { .. }
            | Inst::VMaxF32 { .. }
            | Inst::VFmacF32 { .. }
            | Inst::VCvtF32I32 { .. }
            | Inst::VCvtF32U32 { .. }
            | Inst::VFractF32 { .. }
            | Inst::VFloorF32 { .. }
            | Inst::VExpF32 { .. }
            | Inst::VLogF32 { .. }
            | Inst::VRcpF32 { .. }
            | Inst::VRsqF32 { .. }
            | Inst::VSqrtF32 { .. }
    )
}

/// The source operands of a VOP1 / VOP2 / VOPC instruction, in encoding order.
fn vop_srcs_of(inst: &Inst) -> Vec<Operand> {
    match *inst {
        Inst::VMovB32 { src0, .. }
        | Inst::VLogF32 { src0, .. }
        | Inst::VExpF32 { src0, .. }
        | Inst::VRcpF32 { src0, .. }
        | Inst::VRsqF32 { src0, .. }
        | Inst::VSqrtF32 { src0, .. }
        | Inst::VFloorF32 { src0, .. }
        | Inst::VFractF32 { src0, .. }
        | Inst::VCvtF32U32 { src0, .. }
        | Inst::VCvtU32F32 { src0, .. }
        | Inst::VCvtF32I32 { src0, .. }
        | Inst::VCvtI32F32 { src0, .. } => vec![src0],
        Inst::VReadFirstLaneB32 { src, .. } => vec![Operand::Vgpr(src)],
        Inst::VAddF32 { src0, src1, .. }
        | Inst::VMulF32 { src0, src1, .. }
        | Inst::VMinF32 { src0, src1, .. }
        | Inst::VMaxF32 { src0, src1, .. }
        | Inst::VAddU32 { src0, src1, .. }
        | Inst::VAndB32 { src0, src1, .. }
        | Inst::VOrB32 { src0, src1, .. }
        | Inst::VXorB32 { src0, src1, .. }
        | Inst::VCndMaskB32 { src0, src1, .. }
        | Inst::VCmp { src0, src1, .. }
        | Inst::VCmpx { src0, src1, .. } => vec![src0, src1],
        Inst::VFmacF32 { dst, src0, src1 } => vec![src0, src1, Operand::Vgpr(dst)],
        // `v_sub*` / `v_subrev*` keep encoding order in their fields only
        // for `v_sub`; `subrev` swaps them (see `decode_vop2`).
        Inst::VSubF32 { src0, src1, .. } | Inst::VSubU32 { src0, src1, .. } => vec![src0, src1],
        Inst::VLshlRevB32 { shift, src, .. }
        | Inst::VLshrRevB32 { shift, src, .. }
        | Inst::VAshrRevI32 { shift, src, .. } => vec![shift, src],
        Inst::Valu { src, .. } => src.to_vec(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod mode_write_tests {
    #[test]
    fn mid_shader_writes_may_change_only_the_fp16_rounding() {
        let entry = MODE_DEFAULT;
        // fp16/fp64 round toward zero: taken.
        assert!(super::mid_shader_mode_accepted(entry, entry | 0xc));
        // fp32 rounding, denormals or upper bits: refused.
        assert!(!super::mid_shader_mode_accepted(entry, entry ^ 0x3));
        assert!(!super::mid_shader_mode_accepted(entry, entry ^ 0x30));
        assert!(!super::mid_shader_mode_accepted(entry, entry ^ 0x200));
    }

    use super::{apply_mode_write, entry_mode_representable, unchanged_mode_write};
    use crate::alu::hwreg::MODE_DEFAULT;

    #[test]
    fn constant_writes_apply_to_their_field_only() {
        assert_eq!(apply_mode_write(0xab, 0, 4, Some(0x5)), Some(0xa5));
        assert_eq!(apply_mode_write(0xab, 4, 4, Some(0x1f)), Some(0xfb));
        assert_eq!(apply_mode_write(0xab, 0, 4, None), None);
        assert_eq!(apply_mode_write(0, 31, 2, Some(0)), None);
    }

    #[test]
    fn only_float_control_expressible_modes_are_representable() {
        assert!(entry_mode_representable(MODE_DEFAULT));
        assert!(entry_mode_representable(MODE_DEFAULT | 0x3)); // f32 RTZ
        assert!(entry_mode_representable(MODE_DEFAULT | 0x30)); // f32 denorm preserve
        assert!(!entry_mode_representable(MODE_DEFAULT | 0x1)); // toward +inf
        assert!(!entry_mode_representable(MODE_DEFAULT | 0x2)); // toward -inf
        assert!(!entry_mode_representable(MODE_DEFAULT | 0x10)); // flush inputs only
        assert!(!entry_mode_representable(MODE_DEFAULT & !(1 << 9))); // IEEE off
        assert!(!entry_mode_representable(MODE_DEFAULT | (1 << 12))); // exceptions
    }

    #[test]
    fn only_proven_unchanged_writes_are_accepted() {
        assert!(unchanged_mode_write(0xab, 0, 4, Some(0xb)));
        assert!(unchanged_mode_write(0xab, 4, 4, Some(0xa)));
        assert!(unchanged_mode_write(u32::MAX, 0, 32, Some(u32::MAX)));
        assert!(!unchanged_mode_write(0xab, 0, 4, Some(0xa)));
        assert!(!unchanged_mode_write(0xab, 0, 4, None));
        assert!(!unchanged_mode_write(0, 31, 2, Some(0)));
        assert!(!unchanged_mode_write(0, 32, 1, Some(0)));
        assert!(!unchanged_mode_write(0, 0, 0, Some(0)));
    }
}
