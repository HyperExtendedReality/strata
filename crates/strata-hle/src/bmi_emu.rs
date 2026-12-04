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
    Andn { dst: u8, vsrc: u8, src: GprSrc, wide: bool },
    Bextr { dst: u8, src: GprSrc, ctrl: u8, wide: bool },
    Blsi { dst: u8, src: GprSrc, wide: bool },
    Blsmsk { dst: u8, src: GprSrc, wide: bool },
    Blsr { dst: u8, src: GprSrc, wide: bool },
    Bzhi { dst: u8, src: GprSrc, idx: u8, wide: bool },
    Mulx { dst_hi: u8, dst_lo: u8, src: GprSrc, wide: bool },
    Pdep { dst: u8, vsrc: u8, src: GprSrc, wide: bool },
    Pext { dst: u8, vsrc: u8, src: GprSrc, wide: bool },
    Rorx { dst: u8, src: GprSrc, imm8: u8, wide: bool },
    Sarx { dst: u8, src: GprSrc, cnt: u8, wide: bool },
    Shlx { dst: u8, src: GprSrc, cnt: u8, wide: bool },
    Shrx { dst: u8, src: GprSrc, cnt: u8, wide: bool },
    MovbeLoad { dst: u8, mem: Mem, bytes: u8 },
    MovbeStore { mem: Mem, src: u8, bytes: u8 },
    Lzcnt { dst: u8, src: GprSrc, bytes: u8 },
    Tzcnt { dst: u8, src: GprSrc, bytes: u8 },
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
                1 => BmiOp::Blsr { dst: vex.vvvv, src, wide },
                2 => BmiOp::Blsmsk { dst: vex.vvvv, src, wide },
                3 => BmiOp::Blsi { dst: vex.vvvv, src, wide },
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
            op: BmiOp::Shlx { dst: reg, src, cnt: vex.vvvv, wide },
            len: i,
        }),
        (2, 2, 0xF7) => Some(BmiInsn {
            op: BmiOp::Sarx { dst: reg, src, cnt: vex.vvvv, wide },
            len: i,
        }),
        (2, 3, 0xF7) => Some(BmiInsn {
            op: BmiOp::Shrx { dst: reg, src, cnt: vex.vvvv, wide },
            len: i,
        }),
        // BMI2: RORX (F2 0F 3A F0 /r ib)
        (3, 3, 0xF0) => {
            let imm8 = *b.get(i)?;
            Some(BmiInsn {
                op: BmiOp::Rorx { dst: reg, src, imm8, wide },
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
            BmiOp::Lzcnt { dst: reg, src, bytes }
        } else {
            BmiOp::Tzcnt { dst: reg, src, bytes }
        };
        return Some(BmiInsn { op, len: i });
    }

    // MOVBE: 0F 38 F0 (load) / 0F 38 F1 (store)
    if opc1 == 0x38 {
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
                BmiOp::MovbeLoad { dst: reg, mem, bytes }
            } else {
                BmiOp::MovbeStore { mem, src: reg, bytes }
            };
            return Some(BmiInsn { op, len: i });
        }
    }

    None
}

fn read_gpr_src<E, R>(
    src: GprSrc,
    bytes: u8,
    gpr: &[u64; 16],
    ea: &mut E,
    read_mem: &mut R,
) -> u64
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

/// Executes an instruction and returns the mask and values of updated flags.
/// Currently the returned flags cover the defined CF and ZF results of LZCNT/TZCNT.
pub fn execute<E, R, W>(
    insn: &BmiInsn,
    gpr: &mut [u64; 16],
    mut ea: E,
    mut read_mem: R,
    mut write_mem: W,
) -> (u32, u32) where
    E: FnMut(Mem) -> u64,
    R: FnMut(u64, &mut [u8]),
    W: FnMut(u64, &[u8]),
{
    let mut flags = (0, 0);
    match insn.op {
        BmiOp::Andn { dst, vsrc, src, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            write_gpr_sized(gpr, dst, (!gpr[vsrc as usize]) & s, bytes);
        }
        BmiOp::Bextr { dst, src, ctrl, wide } => {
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
        }
        BmiOp::Blsi { dst, src, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            write_gpr_sized(gpr, dst, s & s.wrapping_neg(), bytes);
        }
        BmiOp::Blsmsk { dst, src, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            write_gpr_sized(gpr, dst, s ^ s.wrapping_sub(1), bytes);
        }
        BmiOp::Blsr { dst, src, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            write_gpr_sized(gpr, dst, s & s.wrapping_sub(1), bytes);
        }
        BmiOp::Bzhi { dst, src, idx, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let n = (gpr[idx as usize] & 0xFF) as u32;
            let bits = u32::from(bytes) * 8;
            let out = if n >= bits {
                s
            } else {
                s & ((1u64 << n) - 1)
            };
            write_gpr_sized(gpr, dst, out, bytes);
        }
        BmiOp::Mulx { dst_hi, dst_lo, src, wide } => {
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
        BmiOp::Pdep { dst, vsrc, src, wide } => {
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
        BmiOp::Pext { dst, vsrc, src, wide } => {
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
        BmiOp::Rorx { dst, src, imm8, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = if wide {
                s.rotate_right(u32::from(imm8 & 63))
            } else {
                u64::from((s as u32).rotate_right(u32::from(imm8 & 31)))
            };
            write_gpr_sized(gpr, dst, out, bytes);
        }
        BmiOp::Sarx { dst, src, cnt, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = if wide {
                ((s as i64) >> (gpr[cnt as usize] & 63)) as u64
            } else {
                u64::from(((s as i32) >> (gpr[cnt as usize] & 31)) as u32)
            };
            write_gpr_sized(gpr, dst, out, bytes);
        }
        BmiOp::Shlx { dst, src, cnt, wide } => {
            let bytes = if wide { 8 } else { 4 };
            let s = read_gpr_src(src, bytes, gpr, &mut ea, &mut read_mem);
            let out = if wide {
                s << (gpr[cnt as usize] & 63)
            } else {
                u64::from((s as u32) << (gpr[cnt as usize] & 31))
            };
            write_gpr_sized(gpr, dst, out, bytes);
        }
        BmiOp::Shrx { dst, src, cnt, wide } => {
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
    patched_cnt_sites().lock().ok()?.get(&rip).copied()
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
                let should_patch = rva.is_some() && match insn.op {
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
    if let Ok(mut table) = patched_cnt_sites().lock() {
        for &(rva, insn) in sites {
            if let Some(address) = base_va.checked_add(u64::from(rva)) {
                table.insert(address, insn);
            }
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
    let mut table = patched_cnt_sites().lock().unwrap_or_else(|e| e.into_inner());
    for &(rva, insn) in sites {
        if let Some(address) = base_va.checked_add(u64::from(rva))
            && table.get(&address) == Some(&insn)
        {
            table.remove(&address);
        }
    }
}

/// Scans `code` within `.pdata` `(start_off, end_off)` ranges for `LZCNT` (`F3 0F BD`)
/// and `TZCNT` (`F3 0F BC`) instructions, replaces their first 2 bytes with `UD2`
/// (`0F 0B`), and records the original decoded [`BmiInsn`] keyed by `base_va + offset`
/// so the VEH emulates exact `LZCNT`/`TZCNT` semantics on pre-Haswell CPUs.
pub fn patch_lzcnt_tzcnt_in_code(
    code: &mut [u8],
    base_va: u64,
    pdata_ranges: &[(usize, usize)],
    patch_lzcnt: bool,
    patch_tzcnt: bool,
) -> LzcntPatchReport {
    let mut report = LzcntPatchReport::default();
    if !patch_lzcnt && !patch_tzcnt {
        return report;
    }
    let mut table = patched_cnt_sites().lock().unwrap();
    for &(start, end) in pdata_ranges {
        let lo = start.min(code.len());
        let hi = end.min(code.len());
        let mut pos = lo;
        while pos + 4 <= hi {
            if code[pos] == 0xF3
                && !preceded_by_legacy_prefix(code, lo, pos)
                && let Some(insn) = decode_legacy_movbe_or_cnt(&code[pos..hi])
                && insn.len >= 2
            {
                let address = u64::try_from(pos).ok().and_then(|offset| base_va.checked_add(offset));
                let should_patch = address.is_some() && match insn.op {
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
                    table.insert(address.expect("validated address"), insn);
                    pos += insn.len;
                    continue;
                }
            }
            pos += 1;
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_instructions_report_defined_flags() {
        for (op, input, expected) in [
            (BmiOp::Lzcnt { dst: 0, src: GprSrc::Reg(1), bytes: 4 }, 0, 1),
            (BmiOp::Lzcnt { dst: 0, src: GprSrc::Reg(1), bytes: 4 }, 0x8000_0000, 0x40),
            (BmiOp::Tzcnt { dst: 0, src: GprSrc::Reg(1), bytes: 4 }, 0, 1),
            (BmiOp::Tzcnt { dst: 0, src: GprSrc::Reg(1), bytes: 4 }, 1, 0x40),
            (BmiOp::Tzcnt { dst: 0, src: GprSrc::Reg(1), bytes: 4 }, 2, 0),
        ] {
            let mut regs = [0; 16];
            regs[1] = input;
            let flags = execute(&BmiInsn { op, len: 4 }, &mut regs, |_| 0, |_, _| {}, |_, _| {});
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
        let (report, sites) = patch_lzcnt_tzcnt_in_sections(&mut sections, &[(0, 5, u32::MAX)], true, true);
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
}
