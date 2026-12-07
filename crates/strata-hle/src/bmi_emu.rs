//! Pre-Haswell BMI1 / BMI2 / MOVBE VEH emulation + LZCNT/TZCNT binary patcher.
//!
//! On pre-Haswell CPUs (Sandy/Ivy Bridge):
//! - BMI1 (`ANDN`, `BEXTR`, `BLSI`, `BLSMSK`, `BLSR`), BMI2 (`BZHI`, `MULX`,
//!   `PDEP`, `PEXT`, `RORX`, `SARX`, `SHLX`, `SHRX`), and `MOVBE` raise `#UD`
//!   and are emulated here on the faulting thread's GPRs.
//! - `LZCNT` (`F3 0F BD`) and `TZCNT` (`F3 0F BC`) do **not** fault — they
//!   silently execute as `BSR`/`BSF` with wrong results! [`patch_lzcnt_tzcnt_in_code`]
//!   scans `.pdata` function ranges and replaces `LZCNT`/`TZCNT` sites with a
//!   `UD2` trap registered in [`LZCNT_PATCH_TABLE`] so the VEH emulates exact
//!   `LZCNT`/`TZCNT` semantics.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::avx2_emu::{VecSrc, decode_mem_operand, decode_vex_modrm, parse_vex};
use crate::sse4a::Mem;

/// GPR operand: register index (0..15) or memory address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GprSrc {
    Reg(u8),
    Mem(Mem),
}

impl From<VecSrc> for GprSrc {
    fn from(v: VecSrc) -> Self {
        match v {
            VecSrc::Reg(r) => Self::Reg(r),
            VecSrc::Mem(m) => Self::Mem(m),
        }
    }
}

/// Decoded BMI1 / BMI2 / MOVBE / LZCNT / TZCNT operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BmiOp {
    Andn {
        dst: u8,
        vsrc: u8,
        src: GprSrc,
        wide: bool,
    },
    Bextr {
        dst: u8,
        src: GprSrc,
        ctrl: u8,
        wide: bool,
    },
    Blsi {
        dst: u8,
        src: GprSrc,
        wide: bool,
    },
    Blsmsk {
        dst: u8,
        src: GprSrc,
        wide: bool,
    },
    Blsr {
        dst: u8,
        src: GprSrc,
        wide: bool,
    },
    Bzhi {
        dst: u8,
        src: GprSrc,
        idx: u8,
        wide: bool,
    },
    Mulx {
        dst_hi: u8,
        dst_lo: u8,
        src: GprSrc,
        wide: bool,
    },
    Pdep {
        dst: u8,
        vsrc: u8,
        src: GprSrc,
        wide: bool,
    },
    Pext {
        dst: u8,
        vsrc: u8,
        src: GprSrc,
        wide: bool,
    },
    Rorx {
        dst: u8,
        src: GprSrc,
        imm8: u8,
        wide: bool,
    },
    Sarx {
        dst: u8,
        src: GprSrc,
        cnt: u8,
        wide: bool,
    },
    Shlx {
        dst: u8,
        src: GprSrc,
        cnt: u8,
        wide: bool,
    },
    Shrx {
        dst: u8,
        src: GprSrc,
        cnt: u8,
        wide: bool,
    },
    MovbeLoad {
        dst: u8,
        mem: Mem,
        bytes: u8,
    },
    MovbeStore {
        mem: Mem,
        src: u8,
        bytes: u8,
    },
    Lzcnt {
        dst: u8,
        src: GprSrc,
        bytes: u8,
    },
    Tzcnt {
        dst: u8,
        src: GprSrc,
        bytes: u8,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmiInsn {
    pub op: BmiOp,
    pub len: usize,
}

/// Decodes a BMI1, BMI2, MOVBE, LZCNT, or TZCNT instruction at the start of `b`.
pub fn decode(b: &[u8]) -> Option<BmiInsn> {
    if let Some(insn) = decode_vex_bmi(b) {
        return Some(insn);
    }
    decode_legacy_movbe_or_cnt(b)
}

fn decode_vex_bmi(b: &[u8]) -> Option<BmiInsn> {
    let (vex, mut i) = parse_vex(b)?;
    if vex.l {
        return None;
    }
    let opc = *b.get(i)?;
    i += 1;
    let (reg, rm, modrm_len) = decode_vex_modrm(&b[i..], &vex)?;
    i += modrm_len;
    let src = GprSrc::from(rm);
    let wide = vex.w;

    match (vex.map, vex.pp, opc) {
        // BMI1: ANDN (0F 38 F2)
        (2, 0, 0xF2) => Some(BmiInsn {
            op: BmiOp::Andn {
                dst: reg,
                vsrc: vex.vvvv,
                src,
                wide,
            },
            len: i,
        }),
        // BMI1: BEXTR (0F 38 F7)
        (2, 0, 0xF7) => Some(BmiInsn {
            op: BmiOp::Bextr {
                dst: reg,
                src,
                ctrl: vex.vvvv,
                wide,
            },
            len: i,
        }),
        // BMI1: BLSR (/1), BLSMSK (/2), BLSI (/3) (0F 38 F3)
        (2, 0, 0xF3) => {
            let op = match reg & 7 {
                1 => BmiOp::Blsr {
                    dst: vex.vvvv,
                    src,
                    wide,
                },
                2 => BmiOp::Blsmsk {
                    dst: vex.vvvv,
                    src,
                    wide,
                },
                3 => BmiOp::Blsi {
                    dst: vex.vvvv,
                    src,
                    wide,
                },
                _ => return None,
            };
            Some(BmiInsn { op, len: i })
        }
        // BMI2: BZHI (0F 38 F5)
        (2, 0, 0xF5) => Some(BmiInsn {
            op: BmiOp::Bzhi {
                dst: reg,
                src,
                idx: vex.vvvv,
                wide,
            },
            len: i,
        }),
        // BMI2: MULX (F2 0F 38 F6)
        (2, 3, 0xF6) => Some(BmiInsn {
            op: BmiOp::Mulx {
                dst_hi: reg,
                dst_lo: vex.vvvv,
                src,
                wide,
            },
            len: i,
        }),
        // BMI2: PDEP (F2 0F 38 F5)
        (2, 3, 0xF5) => Some(BmiInsn {
            op: BmiOp::Pdep {
                dst: reg,
                vsrc: vex.vvvv,
                src,
                wide,
            },
            len: i,
        }),
        // BMI2: PEXT (F3 0F 38 F5)
        (2, 2, 0xF5) => Some(BmiInsn {
            op: BmiOp::Pext {
                dst: reg,
                vsrc: vex.vvvv,
                src,
                wide,
            },
            len: i,
        }),
        // BMI2: SHLX (66 0F 38 F7), SARX (F3 0F 38 F7), SHRX (F2 0F 38 F7)
        (2, 1, 0xF7) => Some(BmiInsn {
            op: BmiOp::Shlx {
                dst: reg,
                src,
                cnt: vex.vvvv,
                wide,
            },
            len: i,
        }),
        (2, 2, 0xF7) => Some(BmiInsn {
            op: BmiOp::Sarx {
                dst: reg,
                src,
                cnt: vex.vvvv,
                wide,
            },
            len: i,
        }),
        (2, 3, 0xF7) => Some(BmiInsn {
            op: BmiOp::Shrx {
                dst: reg,
                src,
                cnt: vex.vvvv,
                wide,
            },
            len: i,
        }),
        // BMI2: RORX (F2 0F 3A F0 /r ib)
        (3, 3, 0xF0) => {
            let imm8 = *b.get(i)?;
            Some(BmiInsn {
                op: BmiOp::Rorx {
                    dst: reg,
                    src,
                    imm8,
                    wide,
                },
                len: i + 1,
            })
        }
        _ => None,
    }
}

fn decode_legacy_movbe_or_cnt(b: &[u8]) -> Option<BmiInsn> {
    let mut i = 0;
    let mut has_66 = false;
    let mut has_f3 = false;
    while let Some(&p) = b.get(i) {
        match p {
            0x66 => {
                has_66 = true;
                i += 1;
            }
            0xF3 => {
                has_f3 = true;
                i += 1;
            }
            _ => break,
        }
    }
    let mut rex = 0u8;
    if let Some(&r) = b.get(i)
        && (r & 0xF0) == 0x40
    {
        rex = r;
        i += 1;
    }
    let bytes = if (rex & 8) != 0 {
        8
    } else if has_66 {
        2
    } else {
        4
    };
    if *b.get(i)? != 0x0F {
        return None;
    }
    i += 1;
    let opc1 = *b.get(i)?;
    i += 1;

    // LZCNT (F3 0F BD) / TZCNT (F3 0F BC)
    if has_f3 && (opc1 == 0xBC || opc1 == 0xBD) {
        let modrm = *b.get(i)?;
        i += 1;
        let md = modrm >> 6;
        let reg = ((modrm >> 3) & 7) | ((rex & 4) << 1);
        let rm_low = modrm & 7;
        let src = if md == 3 {
            GprSrc::Reg(rm_low | ((rex & 1) << 3))
        } else {
            let (mem, used) = decode_mem_operand(&b[i..], md, rm_low, rex)?;
            i += used;
            GprSrc::Mem(mem)
        };
        let op = if opc1 == 0xBD {
            BmiOp::Lzcnt {
                dst: reg,
                src,
                bytes,
            }
        } else {
            BmiOp::Tzcnt {
                dst: reg,
                src,
                bytes,
            }
        };
        return Some(BmiInsn { op, len: i });
    }

    // MOVBE: 0F 38 F0 (load) / 0F 38 F1 (store)
    // `F3 0F 38 F0/F1` is not MOVBE (and F3 is mandatory-prefix territory).
    if opc1 == 0x38 && !has_f3 {
        let opc2 = *b.get(i)?;
        if opc2 == 0xF0 || opc2 == 0xF1 {
            i += 1;
            let modrm = *b.get(i)?;
            i += 1;
            let md = modrm >> 6;
            if md == 3 {
                return None;
            }
            let reg = ((modrm >> 3) & 7) | ((rex & 4) << 1);
            let rm_low = modrm & 7;
            let (mem, used) = decode_mem_operand(&b[i..], md, rm_low, rex)?;
            i += used;
            let op = if opc2 == 0xF0 {
                BmiOp::MovbeLoad {
                    dst: reg,
                    mem,
                    bytes,
                }
            } else {
                BmiOp::MovbeStore {
                    mem,
                    src: reg,
                    bytes,
                }
            };
            return Some(BmiInsn { op, len: i });
        }
    }

    None
}

fn read_gpr_src<E, R>(src: GprSrc, bytes: u8, gpr: &[u64; 16], ea: &mut E, read_mem: &mut R) -> u64
where
    E: FnMut(Mem) -> u64,
    R: FnMut(u64, &mut [u8]),
{
    let raw = match src {
        GprSrc::Reg(r) => gpr[r as usize],
        GprSrc::Mem(m) => {
            let mut buf = [0u8; 8];
            let addr = ea(m);
            read_mem(addr, &mut buf[..bytes as usize]);
            u64::from_le_bytes(buf)
        }
    };
    match bytes {
        2 => raw & 0xFFFF,
        4 => raw & 0xFFFF_FFFF,
        _ => raw,
    }
}

fn write_gpr_sized(gpr: &mut [u64; 16], dst: u8, val: u64, bytes: u8) {
    match bytes {
        2 => gpr[dst as usize] = (gpr[dst as usize] & !0xFFFF) | (val & 0xFFFF),
        4 => gpr[dst as usize] = val & 0xFFFF_FFFF,
        _ => gpr[dst as usize] = val,
    }
}

/// Flag bits an instruction reports: CF, ZF, SF, OF.
const BMI_FLAG_MASK: u32 = 0x1 | 0x40 | 0x80 | 0x800;

/// `(mask, values)` of the flags BMI1/BZHI define from `result` of `bytes`
/// width: ZF and SF follow the result, OF is cleared, CF is `cf`. Code
/// branches on these (`blsr` / `jnz` is the idiomatic bit-iteration loop), so
/// leaving the caller's stale flags in place would change control flow.
fn bmi_flags(result: u64, bytes: u8, cf: bool) -> (u32, u32) {
    let bits = u32::from(bytes) * 8;
    let masked = if bits >= 64 {
        result
    } else {
        result & ((1u64 << bits) - 1)
    };
    let sf = (masked >> (bits - 1)) & 1 != 0;
    (
        BMI_FLAG_MASK,
        u32::from(cf) | (u32::from(masked == 0) << 6) | (u32::from(sf) << 7),
    )
}

/// Executes an instruction and returns the mask and values of updated flags:
/// CF/ZF for LZCNT/TZCNT and CF/ZF/SF/OF for ANDN, BEXTR, BLSI, BLSMSK, BLSR and
/// BZHI (the BMI instructions that define flags). Others leave flags alone.
pub fn execute<E, R, W>(
    insn: &BmiInsn,
    gpr: &mut [u64; 16],
    mut ea: E,
    mut read_mem: R,
    mut write_mem: W,
) -> (u32, u32)
where
    E: FnMut(Mem) -> u64,
    R: FnMut(u64, &mut [u8]),
    W: FnMut(u64, &[u8]),
{
    let mut flags = (0, 0);
    match insn.op {
        BmiOp::Andn {
            dst,
            vsrc,
            src,
            wide,
        } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = (!gpr[vsrc as usize]) & s;
            write_gpr_sized(gpr, dst, out, bytes);
            flags = bmi_flags(out, bytes, false);
        }
        BmiOp::Bextr {
            dst,
            src,
            ctrl,
            wide,
        } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let start = (gpr[ctrl as usize] & 0xFF) as u32;
            let len = ((gpr[ctrl as usize] >> 8) & 0xFF) as u32;
            let bits = u32::from(bytes) * 8;
            let out = if start >= bits || len == 0 {
                0
            } else {
                let shifted = s >> start;
                if len >= 64 {
                    shifted
                } else {
                    shifted & ((1u64 << len) - 1)
                }
            };
            write_gpr_sized(gpr, dst, out, bytes);
            flags = bmi_flags(out, bytes, false);
        }
        BmiOp::Blsi { dst, src, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = s & s.wrapping_neg();
            write_gpr_sized(gpr, dst, out, bytes);
            flags = bmi_flags(out, bytes, s != 0);
        }
        BmiOp::Blsmsk { dst, src, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = s ^ s.wrapping_sub(1);
            write_gpr_sized(gpr, dst, out, bytes);
            flags = bmi_flags(out, bytes, s == 0);
        }
        BmiOp::Blsr { dst, src, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = s & s.wrapping_sub(1);
            write_gpr_sized(gpr, dst, out, bytes);
            flags = bmi_flags(out, bytes, s == 0);
        }
        BmiOp::Bzhi {
            dst,
            src,
            idx,
            wide,
        } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let n = (gpr[idx as usize] & 0xFF) as u32;
            let bits = u32::from(bytes) * 8;
            let out = if n >= bits { s } else { s & ((1u64 << n) - 1) };
            write_gpr_sized(gpr, dst, out, bytes);
            flags = bmi_flags(out, bytes, n >= bits);
        }
        BmiOp::Mulx {
            dst_hi,
            dst_lo,
            src,
            wide,
        } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let rdx = gpr[2]; // RDX
            if wide {
                let prod = u128::from(rdx) * u128::from(s);
                write_gpr_sized(gpr, dst_lo, prod as u64, 8);
                write_gpr_sized(gpr, dst_hi, (prod >> 64) as u64, 8);
            } else {
                let prod = (rdx & 0xFFFF_FFFF) * (s & 0xFFFF_FFFF);
                write_gpr_sized(gpr, dst_lo, prod & 0xFFFF_FFFF, 4);
                write_gpr_sized(gpr, dst_hi, prod >> 32, 4);
            }
        }
        BmiOp::Pdep {
            dst,
            vsrc,
            src,
            wide,
        } => {
            let bytes = if wide { 8 } else { 4 };
            let mask = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let val = gpr[vsrc as usize];
            let mut out = 0u64;
            let mut k = 0u32;
            for bit in 0..(u32::from(bytes) * 8) {
                if ((mask >> bit) & 1) != 0 {
                    if ((val >> k) & 1) != 0 {
                        out |= 1u64 << bit;
                    }
                    k += 1;
                }
            }
            write_gpr_sized(gpr, dst, out, bytes);
        }
        BmiOp::Pext {
            dst,
            vsrc,
            src,
            wide,
        } => {
            let bytes = if wide { 8 } else { 4 };
            let mask = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let val = gpr[vsrc as usize];
            let mut out = 0u64;
            let mut k = 0u32;
            for bit in 0..(u32::from(bytes) * 8) {
                if ((mask >> bit) & 1) != 0 {
                    if ((val >> bit) & 1) != 0 {
                        out |= 1u64 << k;
                    }
                    k += 1;
                }
            }
            write_gpr_sized(gpr, dst, out, bytes);
        }
        BmiOp::Rorx {
            dst,
            src,
            imm8,
            wide,
        } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = if wide {
                s.rotate_right(u32::from(imm8 & 63))
            } else {
                u64::from((s as u32).rotate_right(u32::from(imm8 & 31)))
            };
            write_gpr_sized(gpr, dst, out, bytes);
        }
        BmiOp::Sarx {
            dst,
            src,
            cnt,
            wide,
        } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = if wide {
                ((s as i64) >> (gpr[cnt as usize] & 63)) as u64
            } else {
                u64::from(((s as i32) >> (gpr[cnt as usize] & 31)) as u32)
            };
            write_gpr_sized(gpr, dst, out, bytes);
        }
        BmiOp::Shlx {
            dst,
            src,
            cnt,
            wide,
        } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = if wide {
                s << (gpr[cnt as usize] & 63)
            } else {
                u64::from((s as u32) << (gpr[cnt as usize] & 31))
            };
            write_gpr_sized(gpr, dst, out, bytes);
        }
        BmiOp::Shrx {
            dst,
            src,
            cnt,
            wide,
        } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = if wide {
                s >> (gpr[cnt as usize] & 63)
            } else {
                u64::from((s as u32) >> (gpr[cnt as usize] & 31))
            };
            write_gpr_sized(gpr, dst, out, bytes);
        }
        BmiOp::MovbeLoad { dst, mem, bytes } => {
            let mut buf = [0u8; 8];
            let addr = ea(mem);
            read_mem(addr, &mut buf[..bytes as usize]);
            let val = match bytes {
                2 => u64::from(u16::from_be_bytes([buf[0], buf[1]])),
                4 => u64::from(u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]])),
                _ => u64::from_be_bytes(buf),
            };
            write_gpr_sized(gpr, dst, val, bytes);
        }
        BmiOp::MovbeStore { mem, src, bytes } => {
            let addr = ea(mem);
            let v = gpr[src as usize];
            match bytes {
                2 => write_mem(addr, &(v as u16).to_be_bytes()),
                4 => write_mem(addr, &(v as u32).to_be_bytes()),
                _ => write_mem(addr, &v.to_be_bytes()),
            }
        }
        BmiOp::Lzcnt { dst, src, bytes } => {
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = match bytes {
                2 => u64::from((s as u16).leading_zeros()),
                4 => u64::from((s as u32).leading_zeros()),
                _ => u64::from(s.leading_zeros()),
            };
            write_gpr_sized(gpr, dst, out, bytes);
            flags = (0x41, u32::from(s == 0) | (u32::from(out == 0) << 6));
        }
        BmiOp::Tzcnt { dst, src, bytes } => {
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = match bytes {
                2 => u64::from((s as u16).trailing_zeros()),
                4 => u64::from((s as u32).trailing_zeros()),
                _ => u64::from(s.trailing_zeros()),
            };
            write_gpr_sized(gpr, dst, out, bytes);
            flags = (0x41, u32::from(s == 0) | (u32::from(out == 0) << 6));
        }
    }
    flags
}

/// Summary of `LZCNT`/`TZCNT` binary patching across `.pdata` function ranges.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LzcntPatchReport {
    pub lzcnt_patched: usize,
    pub tzcnt_patched: usize,
}

fn patched_cnt_sites() -> &'static Mutex<HashMap<u64, BmiInsn>> {
    static TABLE: OnceLock<Mutex<HashMap<u64, BmiInsn>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Looks up a `UD2`-trapped `LZCNT`/`TZCNT` site registered by [`patch_lzcnt_tzcnt_in_code`].
pub fn lookup_patched_cnt(rip: u64) -> Option<BmiInsn> {
    patched_cnt_sites()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&rip)
        .copied()
}

/// As [`lookup_patched_cnt`], for the faulting bytes `code` at `rip`: a site
/// counts only while it still holds the `UD2` Strata wrote there. Stale
/// registrations (an image unloaded and its range reused, or code rewritten
/// since) must not turn some other `#UD` into a counted bit-scan.
pub fn lookup_patched_cnt_at(rip: u64, code: &[u8]) -> Option<BmiInsn> {
    if !code.starts_with(&UD2) {
        return None;
    }
    lookup_patched_cnt(rip)
}

const UD2: [u8; 2] = [0x0F, 0x0B];

/// Whether the byte before `pos` (within the scanned range) is a legacy
/// prefix that would belong to the same instruction. Writing `UD2` at `pos`
/// would then fault at the prefix's address, which no site names, and the
/// emulation would ignore the prefix (operand/address size, segment, lock).
/// Such candidates are left unpatched rather than emulated incorrectly.
fn preceded_by_legacy_prefix(code: &[u8], lo: usize, pos: usize) -> bool {
    pos > lo
        && matches!(
            code[pos - 1],
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2
        )
}

/// Scans `code` within section ranges `(raw_start, raw_end, virtual_addr)` for
/// `LZCNT` (`F3 0F BD`) and `TZCNT` (`F3 0F BC`) instructions, replaces their
/// first 2 bytes with `UD2` (`0F 0B`), and returns the `(rva, BmiInsn)` sites
/// so the caller can register them against the *actual* mapped image base once
/// the OS loader places the image (accounting for `raw_offset != virtual_addr`
/// and ASLR relocation).
pub fn patch_lzcnt_tzcnt_in_sections(
    code: &mut [u8],
    sections: &[(usize, usize, u32)],
    patch_lzcnt: bool,
    patch_tzcnt: bool,
) -> (LzcntPatchReport, Vec<(u32, BmiInsn)>) {
    patch_lzcnt_tzcnt_in_sections_filtered(code, sections, patch_lzcnt, patch_tzcnt, |_, _| true)
}

/// As [`patch_lzcnt_tzcnt_in_sections`], patching a candidate only when
/// `allow(rva, len)` accepts its `len` bytes at `rva` (e.g. not overlapping
/// a base-relocation target, which marks pointer data rather than code).
/// Rejected candidates are left untouched and not counted.
pub fn patch_lzcnt_tzcnt_in_sections_filtered(
    code: &mut [u8],
    sections: &[(usize, usize, u32)],
    patch_lzcnt: bool,
    patch_tzcnt: bool,
    mut allow: impl FnMut(u32, usize) -> bool,
) -> (LzcntPatchReport, Vec<(u32, BmiInsn)>) {
    let mut report = LzcntPatchReport::default();
    let mut sites = Vec::new();
    if !patch_lzcnt && !patch_tzcnt {
        return (report, sites);
    }
    for &(start, end, virtual_addr) in sections {
        let lo = start.min(code.len());
        let hi = end.min(code.len());
        let mut pos = lo;
        while pos + 4 <= hi {
            if code[pos] == 0xF3
                && !preceded_by_legacy_prefix(code, lo, pos)
                && let Some(insn) = decode_legacy_movbe_or_cnt(&code[pos..hi])
                && insn.len >= 2
            {
                let rva = u32::try_from(pos - lo)
                    .ok()
                    .and_then(|offset| virtual_addr.checked_add(offset))
                    .filter(|&rva| allow(rva, insn.len));
                let should_patch = rva.is_some()
                    && match insn.op {
                        BmiOp::Lzcnt { .. } if patch_lzcnt => {
                            report.lzcnt_patched += 1;
                            true
                        }
                        BmiOp::Tzcnt { .. } if patch_tzcnt => {
                            report.tzcnt_patched += 1;
                            true
                        }
                        _ => false,
                    };
                if should_patch {
                    code[pos] = 0x0F;
                    code[pos + 1] = 0x0B; // UD2 -> trapped by VEH
                    sites.push((rva.expect("validated RVA"), insn));
                    pos += insn.len;
                    continue;
                }
            }
            pos += 1;
        }
    }
    (report, sites)
}

/// Registers `(rva, BmiInsn)` sites produced by [`patch_lzcnt_tzcnt_in_sections`]
/// against the image's actual mapped `base_va`.
pub fn register_patched_cnt_sites(base_va: u64, sites: &[(u32, BmiInsn)]) {
    if sites.is_empty() {
        return;
    }
    // A poisoned lock still holds a consistent map (inserts cannot panic):
    // silently dropping the registration would leave `UD2` traps nothing emulates.
    let mut table = patched_cnt_sites()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for &(rva, insn) in sites {
        if let Some(address) = base_va.checked_add(u64::from(rva)) {
            table.insert(address, insn);
        }
    }
}

/// Removes the sites [`register_patched_cnt_sites`] registered for an image at
/// `base_va`, when that image is unmapped. Entries another registration has
/// since replaced with a different instruction are left alone.
pub fn unregister_patched_cnt_sites(base_va: u64, sites: &[(u32, BmiInsn)]) {
    if sites.is_empty() {
        return;
    }
    let mut table = patched_cnt_sites()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for &(rva, insn) in sites {
        if let Some(address) = base_va.checked_add(u64::from(rva))
            && table.get(&address) == Some(&insn)
        {
            table.remove(&address);
        }
    }
}

/// Patches `LZCNT` (`F3 0F BD`) and `TZCNT` (`F3 0F BC`) in the given function
/// ranges `(start_off, end_off)` of `code`, replacing each with `UD2` (`0F 0B`)
/// at its real instruction start and recording the decoded [`BmiInsn`] keyed by
/// `base_va + offset` so the VEH emulates exact `LZCNT`/`TZCNT` semantics on
/// pre-Haswell CPUs. See [`patch_lzcnt_tzcnt_exact`]; bytes outside the ranges
/// are never touched.
pub fn patch_lzcnt_tzcnt_in_code(
    code: &mut [u8],
    base_va: u64,
    pdata_ranges: &[(usize, usize)],
    patch_lzcnt: bool,
    patch_tzcnt: bool,
) -> LzcntPatchReport {
    if !patch_lzcnt && !patch_tzcnt {
        return LzcntPatchReport::default();
    }
    let len = code.len();
    let functions: Vec<(u32, u32)> = pdata_ranges
        .iter()
        .filter_map(|&(s, e)| Some((u32::try_from(s).ok()?, u32::try_from(e.min(len)).ok()?)))
        .collect();
    let (report, sites) = patch_lzcnt_tzcnt_exact(
        code,
        &[(0, len, 0)],
        &functions,
        patch_lzcnt,
        patch_tzcnt,
        false,
        |rva, _| base_va.checked_add(u64::from(rva)).is_some(),
    );
    register_patched_cnt_sites(base_va, &sites);
    LzcntPatchReport {
        lzcnt_patched: report.lzcnt_patched,
        tzcnt_patched: report.tzcnt_patched,
    }
}

/// Minimal x86-64 instruction-length decoder.
///
/// Neither `xcl` (`insn.rs` decodes only the console-only opcodes it
/// emulates), `Darner` nor `VIctory-xmem` has a general one to port, so this
/// is written from the Intel SDM opcode maps. It is deliberately strict:
/// anything it cannot size with certainty (undefined opcodes, truncated
/// bytes, over-long encodings) yields `None`, and callers must treat that as
/// "boundaries unknown" rather than guess.
pub mod x86len {
    /// Architectural maximum instruction length.
    pub const MAX_INSN_LEN: usize = 15;

    /// Bytes taken by a ModRM byte plus its SIB and displacement.
    fn modrm_len(b: &[u8], at: usize) -> Option<usize> {
        let m = *b.get(at)?;
        let (md, rm) = (m >> 6, m & 7);
        let mut n = 1;
        if md != 3 {
            if rm == 4 {
                let sib = *b.get(at + 1)?;
                n += 1;
                if md == 0 && sib & 7 == 5 {
                    n += 4;
                }
            } else if md == 0 && rm == 5 {
                n += 4;
            }
            n += match md {
                1 => 1,
                2 => 4,
                _ => 0,
            };
        }
        Some(n)
    }

    /// Immediate size shared by VEX/EVEX map 1 and the legacy `0F` map.
    fn map1_imm(op: u8) -> usize {
        usize::from(matches!(op, 0x70..=0x73 | 0xA4 | 0xAC | 0xBA | 0xC2 | 0xC4..=0xC6))
    }

    /// Length in bytes of the instruction at the start of `b` (64-bit mode).
    pub fn insn_len(b: &[u8]) -> Option<usize> {
        let mut i = 0;
        let (mut opsz16, mut addr32) = (false, false);
        loop {
            match *b.get(i)? {
                0x66 => opsz16 = true,
                0x67 => addr32 = true,
                0xF0 | 0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 => {}
                _ => break,
            }
            i += 1;
            if i >= MAX_INSN_LEN - 1 {
                return None;
            }
        }
        let mut rex_w = false;
        let mut op = *b.get(i)?;
        if op & 0xF0 == 0x40 {
            rex_w = op & 8 != 0;
            i += 1;
            op = *b.get(i)?;
            // A REX must be the last prefix; otherwise it is ignored and the
            // encoding is not one we vouch for.
            if matches!(
                op,
                0x40..=0x4F
                    | 0x66
                    | 0x67
                    | 0xF0
                    | 0xF2
                    | 0xF3
                    | 0x2E
                    | 0x36
                    | 0x3E
                    | 0x26
                    | 0x64
                    | 0x65
            ) {
                return None;
            }
        }
        i += 1;
        let immz = if opsz16 && !rex_w { 2 } else { 4 };
        let total = |i: usize, modrm: bool, imm: usize| -> Option<usize> {
            let m = if modrm { modrm_len(b, i)? } else { 0 };
            let len = i + m + imm;
            (len <= MAX_INSN_LEN && len <= b.len()).then_some(len)
        };

        // VEX / EVEX / XOP: vector and BMI encodings.
        match op {
            0xC4 | 0xC5 | 0x62 | 0x8F => {
                let (map, skip) = match op {
                    0xC5 => (1, 1),
                    0xC4 => (*b.get(i)? & 0x1F, 2),
                    0x62 => (*b.get(i)? & 0x07, 3),
                    _ => {
                        let m = *b.get(i)? & 0x1F;
                        if m < 8 {
                            // `8F /0` is `POP r/m`.
                            let n = modrm_len(b, i)?;
                            let len = i + n;
                            return (len <= b.len()).then_some(len);
                        }
                        (m, 2)
                    }
                };
                i += skip;
                let opc = *b.get(i)?;
                i += 1;
                let imm = if op == 0x8F {
                    match map {
                        8 => 1,
                        9 => 0,
                        0xA => 4,
                        _ => return None,
                    }
                } else {
                    match map {
                        1 | 5 | 6 => map1_imm(opc) * usize::from(map == 1),
                        2 => 0,
                        3 => 1,
                        _ => return None,
                    }
                };
                let modrm = !(op != 0x8F && map == 1 && opc == 0x77);
                return total(i, modrm, imm);
            }
            0x0F => {
                let op2 = *b.get(i)?;
                i += 1;
                return match op2 {
                    0x38 => {
                        i += 1;
                        b.get(i - 1)?;
                        total(i, true, 0)
                    }
                    0x3A => {
                        i += 1;
                        b.get(i - 1)?;
                        total(i, true, 1)
                    }
                    0x0F => total(i, true, 1), // 3DNow!: opcode suffix after ModRM
                    0x04
                    | 0x0A
                    | 0x0C
                    | 0x24..=0x27
                    | 0x36
                    | 0x39
                    | 0x3B..=0x3F
                    | 0x7A
                    | 0x7B
                    | 0xA6
                    | 0xA7 => None,
                    0x05..=0x09
                    | 0x0B
                    | 0x0E
                    | 0x30..=0x35
                    | 0x37
                    | 0x77
                    | 0xA0
                    | 0xA1
                    | 0xA2
                    | 0xA8
                    | 0xA9
                    | 0xAA
                    | 0xC8..=0xCF => total(i, false, 0),
                    0x80..=0x8F => total(i, false, 4),
                    _ => total(i, true, map1_imm(op2)),
                };
            }
            _ => {}
        }

        let (modrm, imm) = match op {
            0x00..=0x3F => match op & 7 {
                0..=3 => (true, 0),
                4 => (false, 1),
                5 => (false, immz),
                _ => return None, // invalid in 64-bit mode (06/07/0E/16/...)
            },
            0x50..=0x5F => (false, 0),
            0x63 => (true, 0),
            0x68 => (false, immz),
            0x69 => (true, immz),
            0x6A => (false, 1),
            0x6B => (true, 1),
            0x6C..=0x6F => (false, 0),
            0x70..=0x7F => (false, 1),
            0x80 | 0x83 => (true, 1),
            0x81 => (true, immz),
            0x84..=0x8F => (true, 0),
            0x90..=0x99 | 0x9B..=0x9F => (false, 0),
            0xA0..=0xA3 => (false, if addr32 { 4 } else { 8 }),
            0xA4..=0xA7 | 0xAA..=0xAF => (false, 0),
            0xA8 => (false, 1),
            0xA9 => (false, immz),
            0xB0..=0xB7 => (false, 1),
            0xB8..=0xBF => (false, if rex_w { 8 } else { immz }),
            0xC0 | 0xC1 | 0xC6 => (true, 1),
            0xC2 | 0xCA => (false, 2),
            0xC3 | 0xC9 | 0xCB | 0xCC | 0xCF => (false, 0),
            0xC7 => (true, immz),
            0xC8 => (false, 3),
            0xCD => (false, 1),
            0xD0..=0xD3 | 0xD8..=0xDF => (true, 0),
            0xD7 => (false, 0),
            0xE0..=0xE7 | 0xEB => (false, 1),
            0xE8 | 0xE9 => (false, 4),
            0xEC..=0xEF | 0xF1 | 0xF4 | 0xF5 | 0xF8..=0xFD => (false, 0),
            0xF6 | 0xF7 => {
                let reg = (*b.get(i)? >> 3) & 7;
                (
                    true,
                    if reg < 2 {
                        if op == 0xF6 { 1 } else { immz }
                    } else {
                        0
                    },
                )
            }
            0xFE | 0xFF => (true, 0),
            _ => return None,
        };
        total(i, modrm, imm)
    }
}

/// Outcome of exact (instruction-boundary) `LZCNT`/`TZCNT` patching.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ExactPatchReport {
    pub lzcnt_patched: usize,
    pub tzcnt_patched: usize,
    /// Functions walked to their end on real instruction boundaries.
    pub exact_functions: usize,
    /// Functions whose bytes could not be sized exactly (undefined opcode,
    /// jump table or data inside, walk missing the function end): patched
    /// with the bytewise heuristic instead. RVAs of the first few.
    pub uncertain_functions: usize,
    pub uncertain_rvas: Vec<u32>,
    /// Sites patched by the heuristic in bytes no `.pdata` entry covers
    /// (leaf functions need none) or in uncertain functions.
    pub heuristic_sites: usize,
    /// `LZCNT`/`TZCNT` found at an exact boundary but not patchable: rejected
    /// by the filter (relocation overlap) or in a shape the emulator cannot
    /// reproduce (segment/address-size/lock prefix). They will misexecute as
    /// `BSR`/`BSF` on a CPU without the instruction.
    pub unpatchable_sites: usize,
}

impl ExactPatchReport {
    pub fn total_patched(&self) -> usize {
        self.lzcnt_patched + self.tzcnt_patched
    }
}

const MAX_REPORTED_UNCERTAIN: usize = 32;

/// Whether the instruction at `b` is an `F3 0F BC/BD` in any prefix shape
/// (used to count sites the emulator cannot take, not to patch).
fn has_cnt_shape(b: &[u8]) -> bool {
    let mut i = 0;
    let mut f3 = false;
    while let Some(&p) = b.get(i) {
        match p {
            0xF3 => f3 = true,
            0x66 | 0x67 | 0xF0 | 0xF2 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 => {}
            _ => break,
        }
        i += 1;
    }
    if matches!(b.get(i), Some(0x40..=0x4F)) {
        i += 1;
    }
    f3 && b.get(i) == Some(&0x0F) && matches!(b.get(i + 1), Some(0xBC | 0xBD))
}

struct CntPatcher<'a> {
    patch_lzcnt: bool,
    patch_tzcnt: bool,
    allow: &'a mut dyn FnMut(u32, usize) -> bool,
    report: ExactPatchReport,
    sites: Vec<(u32, BmiInsn)>,
}

impl CntPatcher<'_> {
    /// Patches the decoded `insn` at `pos` (RVA `rva`). Returns whether it
    /// was a count instruction at all.
    fn apply(&mut self, code: &mut [u8], pos: usize, rva: u32, insn: BmiInsn, heuristic: bool) {
        let wanted = match insn.op {
            BmiOp::Lzcnt { .. } => self.patch_lzcnt,
            BmiOp::Tzcnt { .. } => self.patch_tzcnt,
            _ => false,
        };
        if !wanted {
            return;
        }
        if !(self.allow)(rva, insn.len) {
            self.report.unpatchable_sites += 1;
            return;
        }
        match insn.op {
            BmiOp::Lzcnt { .. } => self.report.lzcnt_patched += 1,
            _ => self.report.tzcnt_patched += 1,
        }
        if heuristic {
            self.report.heuristic_sites += 1;
        }
        code[pos] = 0x0F;
        code[pos + 1] = 0x0B; // UD2 -> trapped by VEH
        self.sites.push((rva, insn));
    }

    /// The bytewise scan: only a fallback for bytes without a trustworthy
    /// instruction walk.
    fn heuristic(&mut self, code: &mut [u8], lo: usize, hi: usize, rva_lo: u32) {
        let mut pos = lo;
        while pos + 4 <= hi {
            if code[pos] == 0xF3
                && !preceded_by_legacy_prefix(code, lo, pos)
                && let Some(insn) = decode_legacy_movbe_or_cnt(&code[pos..hi])
                && insn.len >= 2
            {
                let rva = u32::try_from(pos - lo)
                    .ok()
                    .and_then(|o| rva_lo.checked_add(o));
                if let Some(rva) = rva {
                    self.apply(code, pos, rva, insn, true);
                    pos += insn.len;
                    continue;
                }
            }
            pos += 1;
        }
    }

    /// Walks `[lo, hi)` instruction by instruction. `Some(sites)` only if the
    /// walk lands exactly on `hi`; nothing is modified.
    fn walk(code: &[u8], lo: usize, hi: usize) -> Option<(Vec<(usize, BmiInsn)>, usize)> {
        let mut pos = lo;
        let mut found = Vec::new();
        let mut shaped = 0;
        while pos < hi {
            let len = x86len::insn_len(&code[pos..hi])?;
            match decode_legacy_movbe_or_cnt(&code[pos..hi]) {
                Some(insn) if matches!(insn.op, BmiOp::Lzcnt { .. } | BmiOp::Tzcnt { .. }) => {
                    if insn.len != len {
                        return None; // the two decoders disagree: not exact
                    }
                    found.push((pos, insn));
                }
                _ if has_cnt_shape(&code[pos..pos + len]) => shaped += 1,
                _ => {}
            }
            pos += len;
        }
        (pos == hi).then_some((found, shaped))
    }
}

/// Patches `LZCNT`/`TZCNT` only at real instruction boundaries.
///
/// `sections` are `(raw_start, raw_end, virtual_addr)` ranges of `code`;
/// `functions` are `(begin_rva, end_rva)` pairs from the `.pdata`
/// `RUNTIME_FUNCTION` table. Each function is walked with [`x86len::insn_len`]
/// and patched only if the walk ends exactly at the function end; otherwise
/// (and for bytes no function covers, when `scan_gaps`) the bytewise
/// heuristic is used and reported in [`ExactPatchReport`]. A candidate is
/// patched only when `allow(rva, len)` accepts it. Unlike the heuristic this
/// also covers prefixed forms such as `66 F3 0F BD` (16-bit `LZCNT`).
pub fn patch_lzcnt_tzcnt_exact(
    code: &mut [u8],
    sections: &[(usize, usize, u32)],
    functions: &[(u32, u32)],
    patch_lzcnt: bool,
    patch_tzcnt: bool,
    scan_gaps: bool,
    mut allow: impl FnMut(u32, usize) -> bool,
) -> (ExactPatchReport, Vec<(u32, BmiInsn)>) {
    let mut p = CntPatcher {
        patch_lzcnt,
        patch_tzcnt,
        allow: &mut allow,
        report: ExactPatchReport::default(),
        sites: Vec::new(),
    };
    if !patch_lzcnt && !patch_tzcnt {
        return (p.report, p.sites);
    }
    let mut funcs: Vec<(u32, u32)> = functions.iter().copied().filter(|&(b, e)| b < e).collect();
    funcs.sort_unstable();
    for &(start, end, va) in sections {
        let lo = start.min(code.len());
        let hi = end.min(code.len());
        let Some(sec_end) = u32::try_from(hi - lo).ok().and_then(|n| va.checked_add(n)) else {
            continue;
        };
        let mut cursor = lo; // everything before this offset is handled
        for &(fb, fe) in &funcs {
            if fe <= va || fb >= sec_end {
                continue;
            }
            let (fb, fe) = (fb.max(va), fe.min(sec_end));
            let f_lo = lo + (fb - va) as usize;
            let f_hi = lo + (fe - va) as usize;
            let f_lo = f_lo.max(cursor); // overlapping entries: never re-walk
            if f_lo >= f_hi {
                continue;
            }
            if scan_gaps && cursor < f_lo {
                p.heuristic(code, cursor, f_lo, va + (cursor - lo) as u32);
            }
            let rva_lo = va + (f_lo - lo) as u32;
            match CntPatcher::walk(code, f_lo, f_hi) {
                Some((found, shaped)) => {
                    p.report.exact_functions += 1;
                    p.report.unpatchable_sites += shaped;
                    for (pos, insn) in found {
                        p.apply(code, pos, rva_lo + (pos - f_lo) as u32, insn, false);
                    }
                }
                None => {
                    p.report.uncertain_functions += 1;
                    if p.report.uncertain_rvas.len() < MAX_REPORTED_UNCERTAIN {
                        p.report.uncertain_rvas.push(rva_lo);
                    }
                    p.heuristic(code, f_lo, f_hi, rva_lo);
                }
            }
            cursor = f_hi;
        }
        if scan_gaps && cursor < hi {
            p.heuristic(code, cursor, hi, va + (cursor - lo) as u32);
        }
    }
    (p.report, p.sites)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_instructions_report_defined_flags() {
        for (op, input, expected) in [
            (
                BmiOp::Lzcnt {
                    dst: 0,
                    src: GprSrc::Reg(1),
                    bytes: 4,
                },
                0,
                1,
            ),
            (
                BmiOp::Lzcnt {
                    dst: 0,
                    src: GprSrc::Reg(1),
                    bytes: 4,
                },
                0x8000_0000,
                0x40,
            ),
            (
                BmiOp::Tzcnt {
                    dst: 0,
                    src: GprSrc::Reg(1),
                    bytes: 4,
                },
                0,
                1,
            ),
            (
                BmiOp::Tzcnt {
                    dst: 0,
                    src: GprSrc::Reg(1),
                    bytes: 4,
                },
                1,
                0x40,
            ),
            (
                BmiOp::Tzcnt {
                    dst: 0,
                    src: GprSrc::Reg(1),
                    bytes: 4,
                },
                2,
                0,
            ),
        ] {
            let mut regs = [0; 16];
            regs[1] = input;
            let flags = execute(
                &BmiInsn { op, len: 4 },
                &mut regs,
                |_| 0,
                |_, _| {},
                |_, _| {},
            );
            assert_eq!(flags, (0x41, expected));
        }
    }

    #[test]
    fn patchers_reject_overflowing_addresses_without_modifying_code() {
        let original = [0x90, 0xf3, 0x0f, 0xbd, 0xc0];
        let mut direct = original;
        let report = patch_lzcnt_tzcnt_in_code(&mut direct, u64::MAX, &[(0, 5)], true, true);
        assert_eq!(report, LzcntPatchReport::default());
        assert_eq!(direct, original);
        let mut sections = original;
        let (report, sites) =
            patch_lzcnt_tzcnt_in_sections(&mut sections, &[(0, 5, u32::MAX)], true, true);
        assert_eq!(report, LzcntPatchReport::default());
        assert!(sites.is_empty());
        assert_eq!(sections, original);
    }

    #[test]
    fn bmi1_andn_bextr_blsr_decode_and_execute() {
        // ANDN eax, ecx, edx: C4 E2 70 F2 C2
        let andn = decode(&[0xC4, 0xE2, 0x70, 0xF2, 0xC2]).expect("andn");
        let mut gpr = [0u64; 16];
        gpr[1] = 0x0F0F;
        gpr[2] = 0xFFFF;
        execute(&andn, &mut gpr, |_| 0, |_, _| {}, |_, _| {});
        assert_eq!(gpr[0], 0xF0F0);

        // BLSR ecx, edx: C4 E2 70 F3 CA
        let blsr = decode(&[0xC4, 0xE2, 0x70, 0xF3, 0xCA]).expect("blsr");
        gpr[2] = 0b101100;
        execute(&blsr, &mut gpr, |_| 0, |_, _| {}, |_, _| {});
        assert_eq!(gpr[1], 0b101000);
    }

    #[test]
    fn bmi2_pdep_pext_rorx_decode_and_execute() {
        // PEXT eax, ecx, edx: C4 E2 72 F5 C2
        let pext = decode(&[0xC4, 0xE2, 0x72, 0xF5, 0xC2]).expect("pext");
        let mut gpr = [0u64; 16];
        gpr[1] = 0b1101_0110;
        gpr[2] = 0b1010_0101;
        execute(&pext, &mut gpr, |_| 0, |_, _| {}, |_, _| {});
        assert_eq!(gpr[0], 0b1010);

        // RORX eax, edx, 4: C4 E3 7B F0 C2 04
        let rorx = decode(&[0xC4, 0xE3, 0x7B, 0xF0, 0xC2, 0x04]).expect("rorx");
        gpr[2] = 0x1234_5678;
        execute(&rorx, &mut gpr, |_| 0, |_, _| {}, |_, _| {});
        assert_eq!(gpr[0], 0x8123_4567);
    }

    #[test]
    fn lzcnt_tzcnt_binary_patcher_traps_and_emulates() {
        // F3 0F BD C1 = lzcnt eax, ecx; F3 0F BC D1 = tzcnt edx, ecx
        let mut code = vec![0x90, 0xF3, 0x0F, 0xBD, 0xC1, 0xF3, 0x0F, 0xBC, 0xD1, 0xC3];
        let base = 0x14000_0000u64;
        let len = code.len();
        let report = patch_lzcnt_tzcnt_in_code(&mut code, base, &[(0, len)], true, true);
        assert_eq!(report.lzcnt_patched, 1);
        assert_eq!(report.tzcnt_patched, 1);
        assert_eq!(&code[1..3], &[0x0F, 0x0B]);
        assert_eq!(&code[5..7], &[0x0F, 0x0B]);

        let lz = lookup_patched_cnt(base + 1).expect("lzcnt site");
        let tz = lookup_patched_cnt(base + 5).expect("tzcnt site");
        let mut gpr = [0u64; 16];
        gpr[1] = 0; // zero input: LZCNT/TZCNT return 32 (unlike BSR/BSF!)
        execute(&lz, &mut gpr, |_| 0, |_, _| {}, |_, _| {});
        execute(&tz, &mut gpr, |_| 0, |_, _| {}, |_, _| {});
        assert_eq!(gpr[0], 32);
        assert_eq!(gpr[2], 32);
    }

    #[test]
    fn patchers_skip_prefixed_and_filtered_candidates_and_unregister_sites() {
        // `66 F3 0F BD C1`: the operand-size prefix belongs to the LZCNT, so
        // patching from F3 would fault at the 66 and lose the 16-bit width.
        let original = [0x66, 0xF3, 0x0F, 0xBD, 0xC1, 0x90, 0x90, 0x90];
        let mut code = original;
        let (report, sites) =
            patch_lzcnt_tzcnt_in_sections(&mut code, &[(0, 8, 0x1000)], true, true);
        assert_eq!(report, LzcntPatchReport::default());
        assert!(sites.is_empty());
        assert_eq!(code, original);

        // A candidate the filter rejects (e.g. overlapping a relocation) stays.
        let original = [0x90, 0xF3, 0x0F, 0xBD, 0xC1, 0x90, 0x90, 0x90];
        let mut code = original;
        let (report, sites) = patch_lzcnt_tzcnt_in_sections_filtered(
            &mut code,
            &[(0, 8, 0x2000)],
            true,
            true,
            |rva, len| !(rva..rva + len as u32).contains(&0x2003),
        );
        assert_eq!(report, LzcntPatchReport::default());
        assert!(sites.is_empty());
        assert_eq!(code, original);

        // Registered sites answer only while the UD2 is in place, and go
        // away with their image.
        let mut code = original;
        let (_, sites) = patch_lzcnt_tzcnt_in_sections(&mut code, &[(0, 8, 0x3000)], true, true);
        assert_eq!(sites.len(), 1);
        let base = 0x7FF6_5678_0000u64;
        register_patched_cnt_sites(base, &sites);
        let rip = base + 0x3001;
        assert!(lookup_patched_cnt_at(rip, &code[1..]).is_some());
        assert!(lookup_patched_cnt_at(rip, &[0x0F, 0xBD, 0xC1]).is_none());
        unregister_patched_cnt_sites(base, &sites);
        assert!(lookup_patched_cnt(rip).is_none());
        assert!(lookup_patched_cnt_at(rip, &code[1..]).is_none());
    }

    #[test]
    fn lzcnt_tzcnt_section_patcher_maps_raw_offset_to_relocated_rva() {
        // Simulate a PE file where .text has raw_offset = 0x200 and virtual_addr = 0x1000,
        // and the image is relocated to actual_base = 0x7FF6_0000_0000.
        let mut raw_pe = vec![0x90u8; 0x300];
        // Place `lzcnt eax, ecx` (F3 0F BD C1) at raw_offset + 0x10 (= 0x210, RVA 0x1010)
        raw_pe[0x210..0x214].copy_from_slice(&[0xF3, 0x0F, 0xBD, 0xC1]);
        let (report, sites) =
            patch_lzcnt_tzcnt_in_sections(&mut raw_pe, &[(0x200, 0x300, 0x1000)], true, true);
        assert_eq!(report.lzcnt_patched, 1);
        assert_eq!(&raw_pe[0x210..0x212], &[0x0F, 0x0B]);
        assert_eq!(sites.len(), 1);
        assert_eq!(sites[0].0, 0x1010);

        let actual_base = 0x7FF6_1234_0000u64;
        register_patched_cnt_sites(actual_base, &sites);
        // Must be found at actual_base + RVA (0x1010), NOT actual_base + raw_offset (0x210).
        assert!(lookup_patched_cnt(actual_base + 0x210).is_none());
        let insn = lookup_patched_cnt(actual_base + 0x1010).expect("registered at relocated RVA");
        let mut gpr = [0u64; 16];
        gpr[1] = 0;
        execute(&insn, &mut gpr, |_| 0, |_, _| {}, |_, _| {});
        assert_eq!(gpr[0], 32);
    }

    fn run(op: BmiOp, regs: &mut [u64; 16]) -> (u32, u32) {
        execute(&BmiInsn { op, len: 5 }, regs, |_| 0, |_, _| {}, |_, _| {})
    }

    #[test]
    fn bmi1_and_bzhi_report_the_flags_code_branches_on() {
        let (cf, zf, sf) = (0x1, 0x40, 0x80);
        let mut r = [0u64; 16];
        // BLSR: clearing the last set bit of 0b100 gives 0 -> ZF; CF = src == 0.
        r[2] = 0b100;
        let (mask, f) = run(
            BmiOp::Blsr {
                dst: 1,
                src: GprSrc::Reg(2),
                wide: false,
            },
            &mut r,
        );
        assert_eq!((r[1], mask & f), (0, zf));
        assert_eq!(mask & (cf | zf | sf | 0x800), mask);
        r[2] = 0;
        let (mask, f) = run(
            BmiOp::Blsr {
                dst: 1,
                src: GprSrc::Reg(2),
                wide: false,
            },
            &mut r,
        );
        assert_eq!(mask & f, cf | zf);
        // BLSI: CF = src != 0, ZF on zero result.
        r[2] = 0x8000_0000;
        let (mask, f) = run(
            BmiOp::Blsi {
                dst: 1,
                src: GprSrc::Reg(2),
                wide: false,
            },
            &mut r,
        );
        assert_eq!((r[1], mask & f), (0x8000_0000, cf | sf));
        // BLSMSK of 0: result all ones, CF set, ZF clear.
        r[2] = 0;
        let (mask, f) = run(
            BmiOp::Blsmsk {
                dst: 1,
                src: GprSrc::Reg(2),
                wide: false,
            },
            &mut r,
        );
        assert_eq!((r[1], mask & f), (0xFFFF_FFFF, cf | sf));
        // ANDN: ZF when nothing survives, CF cleared.
        r[3] = 0xFF;
        r[2] = 0xFF;
        let (mask, f) = run(
            BmiOp::Andn {
                dst: 1,
                vsrc: 3,
                src: GprSrc::Reg(2),
                wide: true,
            },
            &mut r,
        );
        assert_eq!((r[1], mask & f), (0, zf));
        // BZHI: index past the operand width sets CF and keeps the value.
        r[2] = 0xABCD;
        r[3] = 40;
        let (mask, f) = run(
            BmiOp::Bzhi {
                dst: 1,
                src: GprSrc::Reg(2),
                idx: 3,
                wide: false,
            },
            &mut r,
        );
        assert_eq!((r[1], mask & f), (0xABCD, cf));
        r[3] = 4;
        let (mask, f) = run(
            BmiOp::Bzhi {
                dst: 1,
                src: GprSrc::Reg(2),
                idx: 3,
                wide: false,
            },
            &mut r,
        );
        assert_eq!((r[1], mask & f), (0xD, 0));
        // MULX, SHLX etc. leave the flags alone.
        assert_eq!(
            run(
                BmiOp::Shlx {
                    dst: 1,
                    src: GprSrc::Reg(2),
                    cnt: 3,
                    wide: true
                },
                &mut r
            ),
            (0, 0)
        );
    }

    #[test]
    fn f3_prefixed_0f38_f0_is_not_decoded_as_movbe() {
        // `0F 38 F0 /m` is MOVBE; with a mandatory F3 prefix it is something else.
        assert!(decode(&[0x0F, 0x38, 0xF0, 0x00]).is_some());
        assert!(decode(&[0xF3, 0x0F, 0x38, 0xF0, 0x00]).is_none());
    }

    #[test]
    fn site_scanner_never_reads_or_patches_outside_its_range() {
        // Candidate truncated by the range end: modrm byte lies outside.
        let original = [0x90, 0xF3, 0x0F, 0xBD, 0xC1, 0x90];
        let mut code = original;
        let (report, sites) =
            patch_lzcnt_tzcnt_in_sections(&mut code, &[(0, 4, 0x1000)], true, true);
        assert_eq!((report, sites.len()), (LzcntPatchReport::default(), 0));
        assert_eq!(code, original);
        // Inverted and out-of-file ranges are inert.
        let (report, sites) =
            patch_lzcnt_tzcnt_in_sections(&mut code, &[(5, 2, 0), (100, 200, 0)], true, true);
        assert_eq!((report, sites.len()), (LzcntPatchReport::default(), 0));
        // A site just before the range end that fits entirely is patched.
        let (report, _) = patch_lzcnt_tzcnt_in_sections(&mut code, &[(0, 5, 0x1000)], true, false);
        assert_eq!(report.lzcnt_patched, 1);
        assert_eq!(&code[1..3], &[0x0F, 0x0B]);
    }
}
