//! Instruction families decoded into [`crate::rdna2::Inst::Ext`]: packed
//! (`VOP3P`) arithmetic, sub-dword and `d16` memory, atomics the host has no
//! direct form for, `d16` typed buffers, thread-id addressed memory and
//! `M0`-relative register moves.
//!
//! Opcode numbers and operation definitions follow AMD's RDNA2 ISA
//! specification.

use crate::rdna2::{AtomicOp, Operand};

/// A memory operand, before its address is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mem {
    /// `MUBUF` / `MTBUF`: a `V#` buffer descriptor.
    Buffer {
        vaddr: u8,
        srsrc: u8,
        soffset: Operand,
        offset: u16,
        offen: bool,
        idxen: bool,
    },
    /// `FLAT` / `GLOBAL`.
    Global {
        vaddr: u8,
        saddr: Option<u8>,
        offset: i32,
    },
    /// Per-invocation scratch at a constant byte offset.
    Scratch { offset: i32 },
    /// Local data share.
    Lds { addr: u8, offset: u16 },
}

/// Packed (`VOP3P`) operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackedOp {
    MadI16,
    MadU16,
    MulLoU16,
    AddI16,
    SubI16,
    AddU16,
    SubU16,
    LshlrevB16,
    LshrrevB16,
    AshrrevI16,
    MaxI16,
    MinI16,
    MaxU16,
    MinU16,
    FmaF16,
    AddF16,
    MulF16,
    MinF16,
    MaxF16,
    /// `v_pk_fmac_f16` (VOP2): the destination is the addend.
    FmacF16,
    Dot2F32F16,
    Dot2I32I16,
    Dot2U32U16,
    Dot4I32I8,
    Dot4U32U8,
    Dot8I32I4,
    Dot8U32U4,
    /// `v_fma_mix*`: f32 result from f32 / f16 sources.
    FmaMixF32,
    FmaMixLoF16,
    FmaMixHiF16,
}

/// `VOP3P` modifier bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackedMods {
    /// Per source: the half the low result lane reads (or, for `fma_mix`,
    /// the half a 16-bit source reads).
    pub opsel: u8,
    /// Per source: the half the high result lane reads (or, for `fma_mix`,
    /// whether the source is 16-bit).
    pub opsel_hi: u8,
    /// Per source: negate the low lane.
    pub neg: u8,
    /// Per source: negate the high lane (`fma_mix`: absolute value).
    pub neg_hi: u8,
    pub clamp: bool,
}

impl Default for PackedMods {
    fn default() -> Self {
        Self {
            opsel: 0,
            opsel_hi: 7,
            neg: 0,
            neg_hi: 0,
            clamp: false,
        }
    }
}

/// A read-modify-write the host lacks, run as a compare-and-swap loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CasOp {
    /// `old >= a ? 0 : old + 1`.
    Inc,
    /// `old == 0 || old > a ? a : old - 1`.
    Dec,
    /// `a - old`.
    RSub,
    /// `a < old ? a : old` (float).
    FMin,
    /// `a > old ? a : old` (float).
    FMax,
    /// `old + a` (float).
    FAdd,
    /// `old == b ? a : old`, comparing as floats.
    FCmpSwap,
    /// `old < a ? 0 : old - a`.
    CSub,
    /// `(old & !a) | b`.
    MskOr,
    /// `old >= a ? old - a : old + b`.
    Wrap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicKind {
    Native(AtomicOp),
    Cas(CasOp),
}

impl AtomicKind {
    /// Operands beyond the address: 2 for compare / mask / wrap forms.
    pub fn operands(self) -> u8 {
        match self {
            AtomicKind::Native(AtomicOp::CmpSwap)
            | AtomicKind::Cas(CasOp::FCmpSwap | CasOp::MskOr | CasOp::Wrap) => 2,
            _ => 1,
        }
    }
}

/// `M0`-relative register move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MovRel {
    /// `v[dst] = v[src + M0]`.
    VectorSrc,
    /// `v[dst + M0] = v[src]`.
    VectorDst,
    /// `v[dst + M0] = v[src + M0]`.
    VectorBoth,
    /// `v[dst + M0[25:16]] = v[src + M0[9:0]]`.
    VectorSplit,
    /// `s[dst] = s[src + M0]`.
    ScalarSrc,
    /// `s[dst + M0] = s[src]`.
    ScalarDst,
    /// `s[dst + M0[25:16]] = s[src + M0[9:0]]`.
    ScalarBoth,
}

impl ExtInst {
    /// The memory the instruction accesses, and whether it writes it.
    pub fn memory(&self) -> Option<(Mem, bool)> {
        Some(match *self {
            ExtInst::SubLoad { mem, .. } => (mem, false),
            ExtInst::SubStore { mem, .. } | ExtInst::Atomic { mem, .. } => (mem, true),
            ExtInst::TypedD16 { mem, store, .. } => (mem, store),
            ExtInst::GlobalAddTid {
                saddr,
                offset,
                store,
                ..
            } => (
                Mem::Global {
                    vaddr: 0,
                    saddr,
                    offset,
                },
                store,
            ),
            _ => return None,
        })
    }
}

/// An instruction of the extended families.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtInst {
    Packed {
        op: PackedOp,
        dst: u8,
        src: [Operand; 3],
        mods: PackedMods,
    },
    /// A load of one or two bytes, extended to 32 bits, or into one half of
    /// the destination (`d16`: `Some(high)`).
    SubLoad {
        mem: Mem,
        dst: u8,
        bytes: u8,
        signed: bool,
        d16: Option<bool>,
    },
    SubStore {
        mem: Mem,
        vdata: u8,
        bytes: u8,
        /// `_d16_hi`: the data is the high half of `vdata`.
        high: bool,
    },
    /// Atomic whose operands sit in `a` and (two-operand forms) `b`.
    Atomic {
        mem: Mem,
        kind: AtomicKind,
        wide: bool,
        a: u8,
        b: Option<u8>,
        dst: Option<u8>,
    },
    /// `{t,}buffer_{load,store}_format_d16_*`: components as packed halves
    /// (`high`: the one component is `_d16_hi_x`'s).
    TypedD16 {
        mem: Mem,
        store: bool,
        vdata: u8,
        count: u8,
        format: u8,
        high: bool,
    },
    /// `global_{load,store}_dword_addtid`: `saddr + offset + 4 * lane`.
    GlobalAddTid {
        vreg: u8,
        saddr: Option<u8>,
        offset: i32,
        store: bool,
    },
    /// `ds_{read,write}_addtid_b32`: `M0[15:0] + offset + 4 * lane`.
    DsAddTid { vreg: u8, offset: u16, store: bool },
    MovRel {
        kind: MovRel,
        dst: u8,
        src: u8,
        /// `s_movrel*_b64`: a register pair.
        wide: bool,
    },
    /// `v_interp_p1ll_f16` / `p1lv` / `p2_f16`.
    InterpF16 {
        dst: u8,
        attr: u8,
        chan: u8,
        /// The half of the attribute dword that is interpolated.
        attr_high: bool,
        /// The `p2` half, which yields the f16 result.
        last: bool,
        high: bool,
        mods: crate::rdna2::Vop3Mods,
    },
}

/// `VOP3P` opcode → packed operation.
pub fn vop3p(op: u32) -> Option<PackedOp> {
    use PackedOp::*;
    Some(match op {
        0x00 => MadI16,
        0x01 => MulLoU16,
        0x02 => AddI16,
        0x03 => SubI16,
        0x04 => LshlrevB16,
        0x05 => LshrrevB16,
        0x06 => AshrrevI16,
        0x07 => MaxI16,
        0x08 => MinI16,
        0x09 => MadU16,
        0x0a => AddU16,
        0x0b => SubU16,
        0x0c => MaxU16,
        0x0d => MinU16,
        0x0e => FmaF16,
        0x0f => AddF16,
        0x10 => MulF16,
        0x11 => MinF16,
        0x12 => MaxF16,
        0x13 => Dot2F32F16,
        0x14 => Dot2I32I16,
        0x15 => Dot2U32U16,
        0x16 => Dot4I32I8,
        0x17 => Dot4U32U8,
        0x18 => Dot8I32I4,
        0x19 => Dot8U32U4,
        0x20 => FmaMixF32,
        0x21 => FmaMixLoF16,
        0x22 => FmaMixHiF16,
        _ => return None,
    })
}

/// `MUBUF` sub-dword and atomic opcodes. `vdata` is the data register,
/// `glc` requests the pre-op value.
pub fn mubuf(op: u32, mem: Mem, vdata: u8, glc: bool) -> Option<ExtInst> {
    let load = |bytes, signed, d16| ExtInst::SubLoad {
        mem,
        dst: vdata,
        bytes,
        signed,
        d16,
    };
    let store = |bytes, high| ExtInst::SubStore {
        mem,
        vdata,
        bytes,
        high,
    };
    Some(match op {
        0x08 => load(1, false, None),
        0x09 => load(1, true, None),
        0x0a => load(2, false, None),
        0x0b => load(2, true, None),
        0x18 => store(1, false),
        0x19 => store(1, true),
        0x1a => store(2, false),
        0x1b => store(2, true),
        0x20 => load(1, false, Some(false)),
        0x21 => load(1, false, Some(true)),
        0x22 => load(1, true, Some(false)),
        0x23 => load(1, true, Some(true)),
        0x24 => load(2, false, Some(false)),
        0x25 => load(2, false, Some(true)),
        _ => return memory_atomic(op, mem, vdata, glc),
    })
}

/// `FLAT` / `GLOBAL` opcodes `MUBUF` shares numbering with: `d16` forms and
/// atomics.
pub fn flat(op: u32, mem: Mem, vdata: u8, vdst: u8, glc: bool) -> Option<ExtInst> {
    let load = |bytes, signed, high| ExtInst::SubLoad {
        mem,
        dst: vdst,
        bytes,
        signed,
        d16: Some(high),
    };
    let store = |bytes| ExtInst::SubStore {
        mem,
        vdata,
        bytes,
        high: true,
    };
    if let Mem::Global { saddr, offset, .. } = mem
        && (op == 0x16 || op == 0x17)
    {
        return Some(ExtInst::GlobalAddTid {
            vreg: if op == 0x16 { vdst } else { vdata },
            saddr,
            offset,
            store: op == 0x17,
        });
    }
    Some(match op {
        0x19 => store(1),
        0x1b => store(2),
        0x20 => load(1, false, false),
        0x21 => load(1, false, true),
        0x22 => load(1, true, false),
        0x23 => load(1, true, true),
        0x24 => load(2, false, false),
        0x25 => load(2, false, true),
        _ => {
            let mut x = memory_atomic(op, mem, vdata, glc)?;
            if let ExtInst::Atomic { dst: Some(d), .. } = &mut x {
                *d = vdst;
            }
            x
        }
    })
}

/// Scratch sub-dword and `d16` opcodes.
pub fn scratch(op: u32, offset: i32, vdata: u8, vdst: u8) -> Option<ExtInst> {
    let mem = Mem::Scratch { offset };
    let load = |bytes, signed, d16| ExtInst::SubLoad {
        mem,
        dst: vdst,
        bytes,
        signed,
        d16,
    };
    let store = |bytes, high| ExtInst::SubStore {
        mem,
        vdata,
        bytes,
        high,
    };
    Some(match op {
        0x08 => load(1, false, None),
        0x09 => load(1, true, None),
        0x0a => load(2, false, None),
        0x0b => load(2, true, None),
        0x18 => store(1, false),
        0x19 => store(1, true),
        0x1a => store(2, false),
        0x1b => store(2, true),
        0x20 => load(1, false, Some(false)),
        0x21 => load(1, false, Some(true)),
        0x22 => load(1, true, Some(false)),
        0x23 => load(1, true, Some(true)),
        0x24 => load(2, false, Some(false)),
        0x25 => load(2, false, Some(true)),
        0x26 => load(2, false, Some(true)),
        0x27 => store(2, true),
        _ => return None,
    })
}

/// The shared `BUFFER` / `FLAT` / `GLOBAL` atomic block: 32-bit at
/// `0x30..=0x40`, 64-bit (`_x2`) at `0x50..=0x60`.
fn memory_atomic(op: u32, mem: Mem, vdata: u8, glc: bool) -> Option<ExtInst> {
    let (base, wide) = match op {
        0x30..=0x40 => (op - 0x30, false),
        0x50..=0x60 => (op - 0x50, true),
        _ => return None,
    };
    use AtomicKind::{Cas, Native};
    let kind = match base {
        0x0 => Native(AtomicOp::Swap),
        0x1 => Native(AtomicOp::CmpSwap),
        0x2 => Native(AtomicOp::Add),
        0x3 => Native(AtomicOp::Sub),
        0x4 if !wide => Cas(CasOp::CSub),
        0x5 => Native(AtomicOp::SMin),
        0x6 => Native(AtomicOp::UMin),
        0x7 => Native(AtomicOp::SMax),
        0x8 => Native(AtomicOp::UMax),
        0x9 => Native(AtomicOp::And),
        0xa => Native(AtomicOp::Or),
        0xb => Native(AtomicOp::Xor),
        0xc => Cas(CasOp::Inc),
        0xd => Cas(CasOp::Dec),
        0xe => Cas(CasOp::FCmpSwap),
        0xf => Cas(CasOp::FMin),
        0x10 => Cas(CasOp::FMax),
        _ => return None,
    };
    // `vdata` holds the source value, then (compare forms) the comparand,
    // each one dword (two for `_x2`).
    let width = if wide { 2 } else { 1 };
    Some(ExtInst::Atomic {
        mem,
        kind,
        wide,
        a: vdata,
        b: (kind.operands() == 2).then_some(vdata.wrapping_add(width)),
        dst: glc.then_some(vdata),
    })
}

/// `DS` opcodes beyond the plain 32-bit atomics.
pub fn ds(op: u32, addr: u8, data0: u8, data1: u8, vdst: u8, offset: u16) -> Option<ExtInst> {
    use AtomicKind::{Cas, Native};
    let mem = Mem::Lds { addr, offset };
    let atomic = |kind: AtomicKind, rtn: bool| {
        // `ds_cmpst*`: `data0` compares, `data1` is stored.
        let swap_order = matches!(kind, Cas(CasOp::FCmpSwap));
        let (a, b) = if swap_order {
            (data1, data0)
        } else {
            (data0, data1)
        };
        ExtInst::Atomic {
            mem,
            kind,
            wide: false,
            a,
            b: (kind.operands() == 2).then_some(b),
            dst: rtn.then_some(vdst),
        }
    };
    let load = |bytes, signed, high| ExtInst::SubLoad {
        mem,
        dst: vdst,
        bytes,
        signed,
        d16: Some(high),
    };
    let store = |bytes| ExtInst::SubStore {
        mem,
        vdata: data0,
        bytes,
        high: true,
    };
    let cas = match op & !0x20 {
        0x02 => Some(Cas(CasOp::RSub)),
        0x03 => Some(Cas(CasOp::Inc)),
        0x04 => Some(Cas(CasOp::Dec)),
        0x0c => Some(Cas(CasOp::MskOr)),
        0x11 => Some(Cas(CasOp::FCmpSwap)),
        0x12 => Some(Cas(CasOp::FMin)),
        0x13 => Some(Cas(CasOp::FMax)),
        0x15 => Some(Cas(CasOp::FAdd)),
        _ => None,
    };
    if op < 0x40
        && let Some(kind) = cas
    {
        return Some(atomic(kind, op & 0x20 != 0));
    }
    if (0x40..=0x7f).contains(&op) {
        let rtn = (op & 0x20) != 0;
        let base = op & 0x1f;
        let kind = match base {
            0x00 => Some(Native(AtomicOp::Add)),
            0x01 => Some(Native(AtomicOp::Sub)),
            0x02 => Some(Cas(CasOp::RSub)),
            0x03 => Some(Cas(CasOp::Inc)),
            0x04 => Some(Cas(CasOp::Dec)),
            0x05 => Some(Native(AtomicOp::SMin)),
            0x06 => Some(Native(AtomicOp::SMax)),
            0x07 => Some(Native(AtomicOp::UMin)),
            0x08 => Some(Native(AtomicOp::UMax)),
            0x09 => Some(Native(AtomicOp::And)),
            0x0a => Some(Native(AtomicOp::Or)),
            0x0b => Some(Native(AtomicOp::Xor)),
            0x0c => Some(Cas(CasOp::MskOr)),
            0x0d..=0x0f if rtn => Some(Native(AtomicOp::Swap)),
            0x10 => Some(Native(AtomicOp::CmpSwap)),
            0x11 => Some(Cas(CasOp::FCmpSwap)),
            0x12 => Some(Cas(CasOp::FMin)),
            0x13 => Some(Cas(CasOp::FMax)),
            0x1e if rtn => Some(Native(AtomicOp::CmpSwap)),
            _ => None,
        };
        if let Some(kind) = kind {
            // `ds_cmpst*`: `data0` compares, `data1` is stored.
            let (a, b) = if matches!(kind, Native(AtomicOp::CmpSwap) | Cas(CasOp::FCmpSwap)) {
                (data1, data0)
            } else {
                (data0, data1)
            };
            return Some(ExtInst::Atomic {
                mem,
                kind,
                wide: true,
                a,
                b: (kind.operands() == 2).then_some(b),
                dst: rtn.then_some(vdst),
            });
        }
    }
    Some(match op {
        // `ds_wrxchg_rtn_b32` exists only with a return; `ds_wrap_rtn_b32`.
        0x34 => atomic(Cas(CasOp::Wrap), true),
        0x3d => atomic(Native(AtomicOp::Sub), true),
        0x3e | 0x3f => atomic(Native(AtomicOp::Add), true),
        0x2d => atomic(Native(AtomicOp::Swap), true),
        0x55 => atomic(Cas(CasOp::FAdd), true),
        0xa0 => store(1),
        0xa1 => store(2),
        0xa2 => load(1, false, false),
        0xa3 => load(1, false, true),
        0xa4 => load(1, true, false),
        0xa5 => load(1, true, true),
        0xa6 => load(2, false, false),
        0xa7 => load(2, false, true),
        0xb0 => ExtInst::DsAddTid {
            vreg: data0,
            offset,
            store: true,
        },
        0xb1 => ExtInst::DsAddTid {
            vreg: vdst,
            offset,
            store: false,
        },
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ds_compare_stores_take_data0_as_the_comparand() {
        // ds_cmpst_{rtn_,}{b32,f32,b64,f64}: `a` is the value stored.
        for op in [0x11, 0x31, 0x50, 0x70, 0x51, 0x71] {
            let Some(ExtInst::Atomic { a, b, .. }) = ds(op, 0, 1, 2, 3, 0) else {
                panic!("{op:#x}");
            };
            assert_eq!((a, b), (2, Some(1)), "{op:#x}");
        }
    }

    #[test]
    fn narrow_and_wide_buffer_writes_are_classified_as_writes() {
        use crate::opt::{ShaderWrites, classify_shader_writes};
        // buffer_store_byte, buffer_store_format_d16_x, buffer_atomic_add_x2.
        for op in [0x18u32, 0x84, 0x52] {
            let words = [
                0xE000_2000 | (op << 18) | ((op >> 7) << 25),
                (4 << 8) | (1 << 16) | (128 << 24),
                0xbf81_0000,
            ];
            let program = crate::rdna2::decode_program(&words).expect("decode");
            assert_eq!(
                classify_shader_writes(&program),
                ShaderWrites::Buffer,
                "{op:#x}"
            );
            let uses = crate::resource::trace_descriptors(&program);
            assert_eq!(uses.len(), 1, "{op:#x}");
        }
    }
}
