//! Pre-Haswell AVX2 / FMA3 / F16C VEX instruction decoder & VEH emulator.
//!
//! Xbox Series X|S (AMD Zen 2) titles freely emit F16C, FMA3, and AVX2
//! instructions. On pre-Haswell AVX1-only Intel CPUs (Sandy/Ivy Bridge),
//! these raise `#UD` (`EXCEPTION_ILLEGAL_INSTRUCTION`). This module decodes
//! VEX-encoded F16C, FMA3, and core AVX2 instructions and emulates them on the
//! faulting thread's saved YMM/XMM registers.

use crate::sse4a::Mem;

/// Decoded VEX prefix fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vex {
    /// Leading opcode map: 1 = `0F`, 2 = `0F 38`, 3 = `0F 3A`.
    pub map: u8,
    /// Implied mandatory prefix: 0 = none, 1 = `66`, 2 = `F3`, 3 = `F2`.
    pub pp: u8,
    /// Vector length: `false` = 128-bit (XMM), `true` = 256-bit (YMM).
    pub l: bool,
    /// VEX.W bit (64-bit element/operand width).
    pub w: bool,
    /// Inverted VEX.R (extends ModRM.reg).
    pub r: bool,
    /// Inverted VEX.X (extends SIB.index).
    pub x: bool,
    /// Inverted VEX.B (extends ModRM.rm / SIB.base).
    pub b: bool,
    /// Source register specifier (`vvvv`, 0..15).
    pub vvvv: u8,
}

/// Operand source: either a vector register (0..15) or memory address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecSrc {
    Reg(u8),
    Mem(Mem),
}

/// FMA3 operation variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmaKind {
    Fmadd,
    Fmsub,
    Fnmadd,
    Fnmsub,
}

/// FMA3 operand order (`132`, `213`, `231`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmaOrder {
    O132,
    O213,
    O231,
}

/// Decoded Pre-Haswell AVX2 / FMA3 / F16C operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Avx2Op {
    /// `vcvtph2ps xmm/ymm, xmm/m64/m128`
    Vcvtph2ps { dst: u8, src: VecSrc, wide: bool },
    /// `vcvtps2ph xmm/m64/m128, xmm/ymm, imm8`
    Vcvtps2ph {
        dst: VecSrc,
        src: u8,
        imm8: u8,
        wide: bool,
    },
    /// FMA3 packed/scalar single/double multiply-add/sub.
    Fma {
        kind: FmaKind,
        order: FmaOrder,
        double: bool,
        scalar: bool,
        wide: bool,
        dst: u8,
        vsrc: u8,
        src: VecSrc,
    },
    /// `vpbroadcastb/w/d/q` or `vbroadcastss/sd` (elem_bytes: 1, 2, 4, 8).
    Broadcast {
        dst: u8,
        src: VecSrc,
        elem_bytes: u8,
        wide: bool,
    },
    /// 256-bit integer bitwise/arithmetic: `vpand`, `vpandn`, `vpor`, `vpxor`, `vpaddd`, `vpsubd`, `vpmulld`.
    Int256Bin {
        op: Int256Op,
        dst: u8,
        vsrc: u8,
        src: VecSrc,
    },
    /// `vpermd` / `vpermps` (32-bit lane permute across 256-bit register).
    Vperm32 { dst: u8, idx: u8, src: VecSrc },
    /// `vpermq` / `vpermpd` (64-bit lane permute with imm8).
    Vperm64Imm { dst: u8, src: VecSrc, imm8: u8 },
    /// `vpblendd` (32-bit lane blend with imm8).
    Vpblendd {
        dst: u8,
        vsrc: u8,
        src: VecSrc,
        imm8: u8,
        wide: bool,
    },
    /// `vpsllvd` / `vpsrlvd` / `vpsravd` (variable 32-bit shifts).
    VarShift32 {
        kind: ShiftKind,
        dst: u8,
        vsrc: u8,
        src: VecSrc,
        wide: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int256Op {
    And,
    Andn,
    Or,
    Xor,
    AddD,
    SubD,
    MulLD,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftKind {
    Sll,
    Srl,
    Sra,
}

/// Decoded instruction and total encoded byte length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Avx2Insn {
    pub op: Avx2Op,
    pub len: usize,
}

/// Parses a 2-byte (`0xC5`) or 3-byte (`0xC4`) VEX prefix.
pub fn parse_vex(b: &[u8]) -> Option<(Vex, usize)> {
    let first = *b.first()?;
    if first == 0xC5 {
        let b1 = *b.get(1)?;
        let vex = Vex {
            map: 1,
            pp: b1 & 3,
            l: (b1 & 4) != 0,
            w: false,
            r: (b1 & 0x80) == 0,
            x: false,
            b: false,
            vvvv: (!(b1 >> 3)) & 0x0F,
        };
        Some((vex, 2))
    } else if first == 0xC4 {
        let b1 = *b.get(1)?;
        let b2 = *b.get(2)?;
        let map = b1 & 0x1F;
        if !(1..=3).contains(&map) {
            return None;
        }
        let vex = Vex {
            map,
            pp: b2 & 3,
            l: (b2 & 4) != 0,
            w: (b2 & 0x80) != 0,
            r: (b1 & 0x80) == 0,
            x: (b1 & 0x40) == 0,
            b: (b1 & 0x20) == 0,
            vvvv: (!(b2 >> 3)) & 0x0F,
        };
        Some((vex, 3))
    } else {
        None
    }
}

/// Decodes ModRM + optional SIB + displacement using VEX.R/X/B extensions.
pub fn decode_vex_modrm(b: &[u8], vex: &Vex) -> Option<(u8, VecSrc, usize)> {
    let modrm = *b.first()?;
    let md = modrm >> 6;
    let reg = ((modrm >> 3) & 7) | if vex.r { 8 } else { 0 };
    let rm_low = modrm & 7;
    if md == 3 {
        let rm = rm_low | if vex.b { 8 } else { 0 };
        return Some((reg, VecSrc::Reg(rm), 1));
    }
    let rex_equiv = (u8::from(vex.r) << 2) | (u8::from(vex.x) << 1) | u8::from(vex.b);
    let (mem, used) = decode_mem_operand(&b[1..], md, rm_low, rex_equiv)?;
    Some((reg, VecSrc::Mem(mem), 1 + used))
}

/// Decodes SIB + displacement after ModRM when `md != 3`.
pub fn decode_mem_operand(b: &[u8], md: u8, rm_low: u8, rex: u8) -> Option<(Mem, usize)> {
    let mut i = 0;
    let ext_b = (rex & 1) << 3;
    let ext_x = (rex & 2) << 2;
    let (base, index, rip_relative) = if rm_low == 4 {
        let sib = *b.get(i)?;
        i += 1;
        let scale = 1u8 << (sib >> 6);
        let idx_low = (sib >> 3) & 7;
        let base_low = sib & 7;
        let idx_reg = idx_low | ext_x;
        let index = if idx_reg == 4 {
            None
        } else {
            Some((idx_reg, scale))
        };
        let base = if base_low == 5 && md == 0 {
            None
        } else {
            Some(base_low | ext_b)
        };
        (base, index, false)
    } else if rm_low == 5 && md == 0 {
        (None, None, true)
    } else {
        (Some(rm_low | ext_b), None, false)
    };

    let disp = if md == 1 {
        let d = *b.get(i)? as i8 as i64;
        i += 1;
        d
    } else if md == 2 || (md == 0 && (rm_low == 5 || (rm_low == 4 && base.is_none()))) {
        let bytes: [u8; 4] = b.get(i..i + 4)?.try_into().ok()?;
        i += 4;
        i32::from_le_bytes(bytes) as i64
    } else {
        0
    };

    Some((
        Mem {
            base,
            index,
            disp,
            rip_relative,
        },
        i,
    ))
}

/// Decodes a VEX-encoded F16C, FMA3, or AVX2 instruction at the start of `b`.
pub fn decode(b: &[u8]) -> Option<Avx2Insn> {
    let (vex, mut i) = parse_vex(b)?;
    let opc = *b.get(i)?;
    i += 1;
    let (reg, rm, modrm_len) = decode_vex_modrm(&b[i..], &vex)?;
    i += modrm_len;

    match (vex.map, vex.pp, opc) {
        // F16C: VCVTPH2PS (66 0F 38 13)
        (2, 1, 0x13) if !vex.w => Some(Avx2Insn {
            op: Avx2Op::Vcvtph2ps {
                dst: reg,
                src: rm,
                wide: vex.l,
            },
            len: i,
        }),
        // F16C: VCVTPS2PH (66 0F 3A 1D /r ib)
        (3, 1, 0x1D) if !vex.w => {
            let imm8 = *b.get(i)?;
            Some(Avx2Insn {
                op: Avx2Op::Vcvtps2ph {
                    dst: rm,
                    src: reg,
                    imm8,
                    wide: vex.l,
                },
                len: i + 1,
            })
        }
        // FMA3 (66 0F 38 98..BF)
        (2, 1, 0x98..=0xBF) => {
            let (kind, order, scalar) = decode_fma_opcode(opc)?;
            Some(Avx2Insn {
                op: Avx2Op::Fma {
                    kind,
                    order,
                    double: vex.w,
                    scalar,
                    wide: vex.l && !scalar,
                    dst: reg,
                    vsrc: vex.vvvv,
                    src: rm,
                },
                len: i,
            })
        }
        // Broadcasts (66 0F 38 18/19/58/59/78/79)
        (2, 1, 0x78) => Some(Avx2Insn {
            op: Avx2Op::Broadcast {
                dst: reg,
                src: rm,
                elem_bytes: 1,
                wide: vex.l,
            },
            len: i,
        }),
        (2, 1, 0x79) => Some(Avx2Insn {
            op: Avx2Op::Broadcast {
                dst: reg,
                src: rm,
                elem_bytes: 2,
                wide: vex.l,
            },
            len: i,
        }),
        (2, 1, 0x58 | 0x18) => Some(Avx2Insn {
            op: Avx2Op::Broadcast {
                dst: reg,
                src: rm,
                elem_bytes: 4,
                wide: vex.l,
            },
            len: i,
        }),
        (2, 1, 0x59 | 0x19) => Some(Avx2Insn {
            op: Avx2Op::Broadcast {
                dst: reg,
                src: rm,
                elem_bytes: 8,
                wide: vex.l,
            },
            len: i,
        }),
        // 256-bit AVX2 integer ops (66 0F DB/DF/EB/EF/FE/FA, 66 0F 38 40)
        (1, 1, 0xDB) if vex.l => Some(Avx2Insn {
            op: Avx2Op::Int256Bin {
                op: Int256Op::And,
                dst: reg,
                vsrc: vex.vvvv,
                src: rm,
            },
            len: i,
        }),
        (1, 1, 0xDF) if vex.l => Some(Avx2Insn {
            op: Avx2Op::Int256Bin {
                op: Int256Op::Andn,
                dst: reg,
                vsrc: vex.vvvv,
                src: rm,
            },
            len: i,
        }),
        (1, 1, 0xEB) if vex.l => Some(Avx2Insn {
            op: Avx2Op::Int256Bin {
                op: Int256Op::Or,
                dst: reg,
                vsrc: vex.vvvv,
                src: rm,
            },
            len: i,
        }),
        (1, 1, 0xEF) if vex.l => Some(Avx2Insn {
            op: Avx2Op::Int256Bin {
                op: Int256Op::Xor,
                dst: reg,
                vsrc: vex.vvvv,
                src: rm,
            },
            len: i,
        }),
        (1, 1, 0xFE) if vex.l => Some(Avx2Insn {
            op: Avx2Op::Int256Bin {
                op: Int256Op::AddD,
                dst: reg,
                vsrc: vex.vvvv,
                src: rm,
            },
            len: i,
        }),
        (1, 1, 0xFA) if vex.l => Some(Avx2Insn {
            op: Avx2Op::Int256Bin {
                op: Int256Op::SubD,
                dst: reg,
                vsrc: vex.vvvv,
                src: rm,
            },
            len: i,
        }),
        (2, 1, 0x40) if vex.l => Some(Avx2Insn {
            op: Avx2Op::Int256Bin {
                op: Int256Op::MulLD,
                dst: reg,
                vsrc: vex.vvvv,
                src: rm,
            },
            len: i,
        }),
        // VPERMD (66 0F 38 36) / VPERMPS (66 0F 38 16)
        (2, 1, 0x36 | 0x16) if vex.l && !vex.w => Some(Avx2Insn {
            op: Avx2Op::Vperm32 {
                dst: reg,
                idx: vex.vvvv,
                src: rm,
            },
            len: i,
        }),
        // VPERMQ (66 0F 3A 00) / VPERMPD (66 0F 3A 01)
        (3, 1, 0x00 | 0x01) if vex.l && vex.w => {
            let imm8 = *b.get(i)?;
            Some(Avx2Insn {
                op: Avx2Op::Vperm64Imm {
                    dst: reg,
                    src: rm,
                    imm8,
                },
                len: i + 1,
            })
        }
        // VPBLENDD (66 0F 3A 02)
        (3, 1, 0x02) if !vex.w => {
            let imm8 = *b.get(i)?;
            Some(Avx2Insn {
                op: Avx2Op::Vpblendd {
                    dst: reg,
                    vsrc: vex.vvvv,
                    src: rm,
                    imm8,
                    wide: vex.l,
                },
                len: i + 1,
            })
        }
        // VPSRLVD (45) / VPSRAVD (46) / VPSLLVD (47)
        (2, 1, 0x45..=0x47) if !vex.w => {
            let kind = match opc {
                0x45 => ShiftKind::Srl,
                0x46 => ShiftKind::Sra,
                _ => ShiftKind::Sll,
            };
            Some(Avx2Insn {
                op: Avx2Op::VarShift32 {
                    kind,
                    dst: reg,
                    vsrc: vex.vvvv,
                    src: rm,
                    wide: vex.l,
                },
                len: i,
            })
        }
        _ => None,
    }
}

fn decode_fma_opcode(opc: u8) -> Option<(FmaKind, FmaOrder, bool)> {
    let (order, base) = match opc {
        0x98..=0x9F => (FmaOrder::O132, 0x98),
        0xA8..=0xAF => (FmaOrder::O213, 0xA8),
        0xB8..=0xBF => (FmaOrder::O231, 0xB8),
        _ => return None,
    };
    let sub = opc - base;
    let scalar = (sub & 1) != 0;
    let kind = match sub >> 1 {
        0 => FmaKind::Fmadd,
        1 => FmaKind::Fmsub,
        2 => FmaKind::Fnmadd,
        3 => FmaKind::Fnmsub,
        _ => return None,
    };
    Some((kind, order, scalar))
}

/// Converts an IEEE 754 binary16 (half-precision float) to binary32 (`f32`).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half -> normalized f32
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        // Inf or NaN
        sign | (0xFF << 23) | (frac << 13) | if frac != 0 { 1 << 22 } else { 0 }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Converts an IEEE 754 binary32 (`f32`) to binary16 (`u16`) with rounding mode `imm8 & 3`.
pub fn f32_to_f16(v: f32, imm8: u8) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf / NaN
        if frac == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((frac >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // overflow -> Inf
    }
    if unbiased < -24 {
        return sign; // underflow -> 0
    }
    if unbiased < -14 {
        // Subnormal half
        let shift = (-14 - unbiased) as u32;
        let mant = (frac | 0x0080_0000) >> (shift + 13);
        return sign | (mant as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    let round_up = match imm8 & 3 {
        0 => rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0), // RNE
        1 => sign != 0 && rem != 0,                                // floor
        2 => sign == 0 && rem != 0,                                // ceil
        _ => false,                                                // trunc
    };
    let mut out = sign | h_exp | h_frac;
    if round_up {
        out = out.wrapping_add(1);
    }
    out
}

fn ymm_as_bytes(reg: &[u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, w) in reg.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn bytes_to_ymm(b: &[u8; 32]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for i in 0..4 {
        out[i] = u64::from_le_bytes(b[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    out
}

fn read_src_bytes<E, R>(
    src: VecSrc,
    len: usize,
    ymm: &[[u64; 4]; 16],
    ea: &mut E,
    read_mem: &mut R,
) -> [u8; 32]
where
    E: FnMut(Mem) -> u64,
    R: FnMut(u64, &mut [u8]),
{
    let mut buf = [0u8; 32];
    match src {
        VecSrc::Reg(r) => {
            let all = ymm_as_bytes(&ymm[r as usize]);
            buf[..len].copy_from_slice(&all[..len]);
        }
        VecSrc::Mem(m) => {
            let addr = ea(m);
            read_mem(addr, &mut buf[..len]);
        }
    }
    buf
}

/// Executes a decoded F16C / FMA3 / AVX2 instruction on `ymm[0..16]`.
pub fn execute<E, R, W>(
    insn: &Avx2Insn,
    ymm: &mut [[u64; 4]; 16],
    mut ea: E,
    mut read_mem: R,
    mut write_mem: W,
) where
    E: FnMut(Mem) -> u64,
    R: FnMut(u64, &mut [u8]),
    W: FnMut(u64, &[u8]),
{
    match insn.op {
        Avx2Op::Vcvtph2ps { dst, src, wide } => {
            let lanes = if wide { 8 } else { 4 };
            let src_b = read_src_bytes(src, lanes * 2, ymm, &mut ea, &mut read_mem);
            let mut out = [0u8; 32];
            for l in 0..lanes {
                let h = u16::from_le_bytes([src_b[l * 2], src_b[l * 2 + 1]]);
                let f = f16_to_f32(h);
                out[l * 4..(l + 1) * 4].copy_from_slice(&f.to_le_bytes());
            }
            ymm[dst as usize] = bytes_to_ymm(&out);
        }
        Avx2Op::Vcvtps2ph {
            dst,
            src,
            imm8,
            wide,
        } => {
            let lanes = if wide { 8 } else { 4 };
            let src_b = ymm_as_bytes(&ymm[src as usize]);
            let mut out = [0u8; 32];
            for l in 0..lanes {
                let f = f32::from_le_bytes(src_b[l * 4..(l + 1) * 4].try_into().unwrap());
                let h = f32_to_f16(f, imm8);
                out[l * 2..(l + 1) * 2].copy_from_slice(&h.to_le_bytes());
            }
            match dst {
                VecSrc::Reg(r) => ymm[r as usize] = bytes_to_ymm(&out),
                VecSrc::Mem(m) => {
                    let addr = ea(m);
                    write_mem(addr, &out[..lanes * 2]);
                }
            }
        }
        Avx2Op::Fma {
            kind,
            order,
            double,
            scalar,
            wide,
            dst,
            vsrc,
            src,
        } => {
            let bytes = if scalar {
                if double { 8 } else { 4 }
            } else if wide {
                32
            } else {
                16
            };
            let op1 = ymm_as_bytes(&ymm[dst as usize]);
            let op2 = ymm_as_bytes(&ymm[vsrc as usize]);
            let op3 = read_src_bytes(src, bytes, ymm, &mut ea, &mut read_mem);
            let mut out = if scalar {
                let mut o = [0u8; 32];
                o[..16].copy_from_slice(&op2[..16]);
                o
            } else {
                [0u8; 32]
            };

            if double {
                let lanes = if scalar {
                    1
                } else if wide {
                    4
                } else {
                    2
                };
                for l in 0..lanes {
                    let a = f64::from_le_bytes(op1[l * 8..(l + 1) * 8].try_into().unwrap());
                    let b = f64::from_le_bytes(op2[l * 8..(l + 1) * 8].try_into().unwrap());
                    let c = f64::from_le_bytes(op3[l * 8..(l + 1) * 8].try_into().unwrap());
                    let (m1, m2, add) = match order {
                        FmaOrder::O132 => (a, c, b),
                        FmaOrder::O213 => (b, a, c),
                        FmaOrder::O231 => (b, c, a),
                    };
                    let r = match kind {
                        FmaKind::Fmadd => m1.mul_add(m2, add),
                        FmaKind::Fmsub => m1.mul_add(m2, -add),
                        FmaKind::Fnmadd => (-m1).mul_add(m2, add),
                        FmaKind::Fnmsub => (-m1).mul_add(m2, -add),
                    };
                    out[l * 8..(l + 1) * 8].copy_from_slice(&r.to_le_bytes());
                }
            } else {
                let lanes = if scalar {
                    1
                } else if wide {
                    8
                } else {
                    4
                };
                for l in 0..lanes {
                    let a = f32::from_le_bytes(op1[l * 4..(l + 1) * 4].try_into().unwrap());
                    let b = f32::from_le_bytes(op2[l * 4..(l + 1) * 4].try_into().unwrap());
                    let c = f32::from_le_bytes(op3[l * 4..(l + 1) * 4].try_into().unwrap());
                    let (m1, m2, add) = match order {
                        FmaOrder::O132 => (a, c, b),
                        FmaOrder::O213 => (b, a, c),
                        FmaOrder::O231 => (b, c, a),
                    };
                    let r = match kind {
                        FmaKind::Fmadd => m1.mul_add(m2, add),
                        FmaKind::Fmsub => m1.mul_add(m2, -add),
                        FmaKind::Fnmadd => (-m1).mul_add(m2, add),
                        FmaKind::Fnmsub => (-m1).mul_add(m2, -add),
                    };
                    out[l * 4..(l + 1) * 4].copy_from_slice(&r.to_le_bytes());
                }
            }
            ymm[dst as usize] = bytes_to_ymm(&out);
        }
        Avx2Op::Broadcast {
            dst,
            src,
            elem_bytes,
            wide,
        } => {
            let e = elem_bytes as usize;
            let src_b = read_src_bytes(src, e, ymm, &mut ea, &mut read_mem);
            let total = if wide { 32 } else { 16 };
            let mut out = [0u8; 32];
            for off in (0..total).step_by(e) {
                out[off..off + e].copy_from_slice(&src_b[..e]);
            }
            ymm[dst as usize] = bytes_to_ymm(&out);
        }
        Avx2Op::Int256Bin { op, dst, vsrc, src } => {
            let a = ymm_as_bytes(&ymm[vsrc as usize]);
            let b = read_src_bytes(src, 32, ymm, &mut ea, &mut read_mem);
            let mut out = [0u8; 32];
            match op {
                Int256Op::And => {
                    for i in 0..32 {
                        out[i] = a[i] & b[i];
                    }
                }
                Int256Op::Andn => {
                    for i in 0..32 {
                        out[i] = (!a[i]) & b[i];
                    }
                }
                Int256Op::Or => {
                    for i in 0..32 {
                        out[i] = a[i] | b[i];
                    }
                }
                Int256Op::Xor => {
                    for i in 0..32 {
                        out[i] = a[i] ^ b[i];
                    }
                }
                Int256Op::AddD | Int256Op::SubD | Int256Op::MulLD => {
                    for l in 0..8 {
                        let x = u32::from_le_bytes(a[l * 4..(l + 1) * 4].try_into().unwrap());
                        let y = u32::from_le_bytes(b[l * 4..(l + 1) * 4].try_into().unwrap());
                        let r = match op {
                            Int256Op::AddD => x.wrapping_add(y),
                            Int256Op::SubD => x.wrapping_sub(y),
                            Int256Op::MulLD => x.wrapping_mul(y),
                            _ => unreachable!(),
                        };
                        out[l * 4..(l + 1) * 4].copy_from_slice(&r.to_le_bytes());
                    }
                }
            }
            ymm[dst as usize] = bytes_to_ymm(&out);
        }
        Avx2Op::Vperm32 { dst, idx, src } => {
            let idx_b = ymm_as_bytes(&ymm[idx as usize]);
            let src_b = read_src_bytes(src, 32, ymm, &mut ea, &mut read_mem);
            let mut out = [0u8; 32];
            for l in 0..8 {
                let sel = (u32::from_le_bytes(idx_b[l * 4..(l + 1) * 4].try_into().unwrap()) & 7)
                    as usize;
                out[l * 4..(l + 1) * 4].copy_from_slice(&src_b[sel * 4..(sel + 1) * 4]);
            }
            ymm[dst as usize] = bytes_to_ymm(&out);
        }
        Avx2Op::Vperm64Imm { dst, src, imm8 } => {
            let src_b = read_src_bytes(src, 32, ymm, &mut ea, &mut read_mem);
            let mut out = [0u8; 32];
            for l in 0..4 {
                let sel = ((imm8 >> (l * 2)) & 3) as usize;
                out[l * 8..(l + 1) * 8].copy_from_slice(&src_b[sel * 8..(sel + 1) * 8]);
            }
            ymm[dst as usize] = bytes_to_ymm(&out);
        }
        Avx2Op::Vpblendd {
            dst,
            vsrc,
            src,
            imm8,
            wide,
        } => {
            let lanes = if wide { 8 } else { 4 };
            let a = ymm_as_bytes(&ymm[vsrc as usize]);
            let b = read_src_bytes(src, lanes * 4, ymm, &mut ea, &mut read_mem);
            let mut out = [0u8; 32];
            for l in 0..lanes {
                let pick = if ((imm8 >> l) & 1) != 0 { &b } else { &a };
                out[l * 4..(l + 1) * 4].copy_from_slice(&pick[l * 4..(l + 1) * 4]);
            }
            ymm[dst as usize] = bytes_to_ymm(&out);
        }
        Avx2Op::VarShift32 {
            kind,
            dst,
            vsrc,
            src,
            wide,
        } => {
            let lanes = if wide { 8 } else { 4 };
            let a = ymm_as_bytes(&ymm[vsrc as usize]);
            let b = read_src_bytes(src, lanes * 4, ymm, &mut ea, &mut read_mem);
            let mut out = [0u8; 32];
            for l in 0..lanes {
                let val = u32::from_le_bytes(a[l * 4..(l + 1) * 4].try_into().unwrap());
                let cnt = u32::from_le_bytes(b[l * 4..(l + 1) * 4].try_into().unwrap());
                let r = match kind {
                    ShiftKind::Sll => {
                        if cnt >= 32 {
                            0
                        } else {
                            val << cnt
                        }
                    }
                    ShiftKind::Srl => {
                        if cnt >= 32 {
                            0
                        } else {
                            val >> cnt
                        }
                    }
                    ShiftKind::Sra => {
                        let s = val as i32;
                        (if cnt >= 32 { s >> 31 } else { s >> cnt }) as u32
                    }
                };
                out[l * 4..(l + 1) * 4].copy_from_slice(&r.to_le_bytes());
            }
            ymm[dst as usize] = bytes_to_ymm(&out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16c_roundtrip_and_vcvtph2ps_decode_exec() {
        // VCVTPH2PS xmm0, xmm1: C4 E2 79 13 C1
        let code = [0xC4, 0xE2, 0x79, 0x13, 0xC1];
        let insn = decode(&code).expect("decode vcvtph2ps");
        assert_eq!(insn.len, 5);
        let mut ymm = [[0u64; 4]; 16];
        // 1.0f16 = 0x3C00, -2.0f16 = 0xC000, 0.5f16 = 0x3800, 0.0f16 = 0x0000
        let h0: u64 = 0x3C00 | (0xC000u64 << 16) | (0x3800u64 << 32);
        ymm[1][0] = h0;
        execute(&insn, &mut ymm, |_| 0, |_, _| {}, |_, _| {});
        let out = ymm_as_bytes(&ymm[0]);
        let f0 = f32::from_le_bytes(out[0..4].try_into().unwrap());
        let f1 = f32::from_le_bytes(out[4..8].try_into().unwrap());
        let f2 = f32::from_le_bytes(out[8..12].try_into().unwrap());
        let f3 = f32::from_le_bytes(out[12..16].try_into().unwrap());
        assert_eq!((f0, f1, f2, f3), (1.0, -2.0, 0.5, 0.0));
        assert_eq!(f32_to_f16(1.0, 0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0, 0), 0xC000);
    }

    #[test]
    fn fma3_vfmadd213ps_executes_correctly() {
        // VFMADD213PS xmm0, xmm1, xmm2: C4 E2 71 A8 C2
        let code = [0xC4, 0xE2, 0x71, 0xA8, 0xC2];
        let insn = decode(&code).expect("decode vfmadd213ps");
        let mut ymm = [[0u64; 4]; 16];
        let mut set_f32x4 = |r: usize, vals: [f32; 4]| {
            let mut b = [0u8; 32];
            for (i, v) in vals.iter().enumerate() {
                b[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            ymm[r] = bytes_to_ymm(&b);
        };
        set_f32x4(0, [2.0, 3.0, 4.0, 5.0]);
        set_f32x4(1, [10.0, 20.0, 30.0, 40.0]);
        set_f32x4(2, [1.0, 2.0, 3.0, 4.0]);
        execute(&insn, &mut ymm, |_| 0, |_, _| {}, |_, _| {});
        let out = ymm_as_bytes(&ymm[0]);
        let r0 = f32::from_le_bytes(out[0..4].try_into().unwrap());
        let r1 = f32::from_le_bytes(out[4..8].try_into().unwrap());
        assert_eq!(r0, 21.0);
        assert_eq!(r1, 62.0);
    }

    #[test]
    fn avx2_vpaddd_256_executes_across_both_lanes() {
        // VPADDD ymm0, ymm1, ymm2: C5 F5 FE C2
        let code = [0xC5, 0xF5, 0xFE, 0xC2];
        let insn = decode(&code).expect("decode vpaddd ymm");
        let mut ymm = [[0u64; 4]; 16];
        ymm[1] = [0x0000_0001_0000_0002, 0, 0x0000_0003_0000_0004, 0];
        ymm[2] = [0x0000_000A_0000_0014, 0, 0x0000_001E_0000_0028, 0];
        execute(&insn, &mut ymm, |_| 0, |_, _| {}, |_, _| {});
        assert_eq!(ymm[0][0], 0x0000_000B_0000_0016);
        assert_eq!(ymm[0][2], 0x0000_0021_0000_002C);
    }
}
