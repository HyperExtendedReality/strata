//! AMD SSE4a (`extrq`, `insertq`, `movntsd`, `movntss`) for hosts without
//! it (Intel CPUs): decoded at the illegal-instruction fault and executed
//! on the thread's saved registers (AMD64 APM vol. 4 semantics).

/// A memory operand: `base + index * scale + disp` (or RIP-relative).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mem {
    pub base: Option<u8>,
    pub index: Option<(u8, u8)>,
    pub disp: i64,
    pub rip_relative: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// `extrq xmm, len, idx` / `extrq xmm, xmm2` (fields from `xmm2`).
    Extrq { dst: u8, field: Field },
    /// `insertq xmm, xmm2, len, idx` / `insertq xmm, xmm2` (fields from `xmm2[127:64]`).
    Insertq {
        dst: u8,
        src: u8,
        field: Option<(u8, u8)>,
    },
    /// `movntsd m64, xmm` / `movntss m32, xmm`.
    Movnt { mem: Mem, src: u8, bytes: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    Imm(u8, u8),
    Reg(u8),
}

/// A decoded instruction and its length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Insn {
    pub op: Op,
    pub len: usize,
}

/// Decodes an SSE4a instruction at the start of `b`.
pub fn decode(b: &[u8]) -> Option<Insn> {
    let mut i = 0;
    let mut has_66 = false;
    let mut rep: Option<u8> = None;
    let mut rex = 0u8;
    // Consume arbitrary legacy prefixes (operand-size, repeat, addr-size,
    // segment overrides) and optional REX; per AMD64 APM, last F2/F3 overrides 66.
    while i < b.len().min(15) {
        match b[i] {
            0x66 => {
                has_66 = true;
                rex = 0;
                i += 1;
            }
            0xF2 | 0xF3 => {
                rep = Some(b[i]);
                rex = 0;
                i += 1;
            }
            0x67 | 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {
                rex = 0;
                i += 1;
            }
            r if r & 0xF0 == 0x40 => {
                rex = r;
                i += 1;
            }
            _ => break,
        }
    }
    let prefix = rep.or(has_66.then_some(0x66))?;
    if *b.get(i)? != 0x0F {
        return None;
    }
    let opc = *b.get(i + 1)?;
    i += 2;
    let modrm = *b.get(i)?;
    i += 1;
    let md = modrm >> 6;
    let reg = ((modrm >> 3) & 7) | ((rex & 4) << 1);
    let rm = (modrm & 7) | ((rex & 1) << 3);
    match (prefix, opc) {
        (0x66, 0x78) if md == 3 && (modrm >> 3) & 7 == 0 => {
            let (len, idx) = (*b.get(i)?, *b.get(i + 1)?);
            Some(Insn {
                op: Op::Extrq {
                    dst: rm,
                    field: Field::Imm(len, idx),
                },
                len: i + 2,
            })
        }
        (0x66, 0x79) if md == 3 => Some(Insn {
            op: Op::Extrq {
                dst: reg,
                field: Field::Reg(rm),
            },
            len: i,
        }),
        (0xF2, 0x78) if md == 3 => {
            let (len, idx) = (*b.get(i)?, *b.get(i + 1)?);
            Some(Insn {
                op: Op::Insertq {
                    dst: reg,
                    src: rm,
                    field: Some((len, idx)),
                },
                len: i + 2,
            })
        }
        (0xF2, 0x79) if md == 3 => Some(Insn {
            op: Op::Insertq {
                dst: reg,
                src: rm,
                field: None,
            },
            len: i,
        }),
        (0xF2 | 0xF3, 0x2B) if md != 3 => {
            let (mem, used) = decode_mem(&b[i..], md, modrm & 7, rex)?;
            Some(Insn {
                op: Op::Movnt {
                    mem,
                    src: reg,
                    bytes: if prefix == 0xF2 { 8 } else { 4 },
                },
                len: i + used,
            })
        }
        _ => None,
    }
}

/// ModRM / SIB / displacement after the ModRM byte; returns bytes used.
fn decode_mem(b: &[u8], md: u8, rm_low: u8, rex: u8) -> Option<(Mem, usize)> {
    let mut i = 0;
    let mut m = Mem {
        base: None,
        index: None,
        disp: 0,
        rip_relative: false,
    };
    if rm_low == 4 {
        let sib = *b.first()?;
        i += 1;
        let scale = 1u8 << (sib >> 6);
        let index = ((sib >> 3) & 7) | ((rex & 2) << 2);
        let base = (sib & 7) | ((rex & 1) << 3);
        if index != 4 {
            m.index = Some((index, scale));
        }
        if sib & 7 == 5 && md == 0 {
            m.disp = i64::from(i32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?));
            return Some((m, i + 4));
        }
        m.base = Some(base);
    } else if rm_low == 5 && md == 0 {
        m.rip_relative = true;
        m.disp = i64::from(i32::from_le_bytes(b.get(..4)?.try_into().ok()?));
        return Some((m, 4));
    } else {
        m.base = Some(rm_low | ((rex & 1) << 3));
    }
    match md {
        1 => {
            m.disp = i64::from(*b.get(i)? as i8);
            i += 1;
        }
        2 => {
            m.disp = i64::from(i32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?));
            i += 4;
        }
        _ => {}
    }
    Some((m, i))
}

fn mask(len: u8) -> u64 {
    let l = len & 63;
    if l == 0 { u64::MAX } else { (1u64 << l) - 1 }
}

/// `extrq`: the `len`-bit field at `idx` of the low quadword, zero-extended.
pub fn extrq(low: u64, len: u8, idx: u8) -> u64 {
    (low >> (idx & 63)) & mask(len)
}

/// `insertq`: the low `len` bits of `src` into `dst` at `idx`.
pub fn insertq(dst: u64, src: u64, len: u8, idx: u8) -> u64 {
    let m = mask(len) << (idx & 63);
    (dst & !m) | ((src << (idx & 63)) & m)
}

/// Runs `insn` on `xmm` (low/high quadwords) and memory; `addr` resolves a
/// memory operand (`next_rip` is the address after the instruction).
pub fn execute(
    insn: &Insn,
    xmm: &mut [[u64; 2]; 16],
    addr: impl Fn(&Mem) -> u64,
    store: impl Fn(u64, &[u8]),
) {
    match insn.op {
        Op::Extrq { dst, field } => {
            let (len, idx) = match field {
                Field::Imm(l, i) => (l, i),
                Field::Reg(r) => {
                    let v = xmm[r as usize][0];
                    ((v & 0x3f) as u8, ((v >> 8) & 0x3f) as u8)
                }
            };
            let d = &mut xmm[dst as usize];
            d[0] = extrq(d[0], len, idx);
            d[1] = 0;
        }
        Op::Insertq { dst, src, field } => {
            let s = xmm[src as usize];
            let (len, idx) = field.unwrap_or(((s[1] & 0x3f) as u8, ((s[1] >> 8) & 0x3f) as u8));
            let d = &mut xmm[dst as usize];
            d[0] = insertq(d[0], s[0], len, idx);
            d[1] = 0;
        }
        Op::Movnt { mem, src, bytes } => {
            let v = xmm[src as usize][0].to_le_bytes();
            store(addr(&mem), &v[..bytes as usize]);
        }
    }
}

/// Attempts to patch an SSE4a instruction at `rip` in-place so future
/// executions run natively without triggering `#UD` / VEH overhead.
///
/// - `movntsd` (`F2 0F 2B`) → `movsd` (`F2 0F 11`) and `movntss` (`F3 0F 2B`) →
///   `movss` (`F3 0F 11`) are patched in-place with a 1-byte opcode swap.
/// - `extrq`/`insertq` sites with `len >= 5` that do not cross a 16-byte
///   boundary are patched with a `jmp rel32` to a nearby executable SSE2
///   trampoline stub (on Windows x86_64).
///
/// Returns `true` if the site was patched.
pub unsafe fn try_patch_site(rip: *mut u8, insn: &Insn) -> bool {
    if rip.is_null()
        || insn.len == 0
        || crate::patch::checked_va_range(rip as usize, insn.len).is_none()
    {
        return false;
    }
    match insn.op {
        Op::Movnt { .. } => {
            let bytes = unsafe { std::slice::from_raw_parts(rip, insn.len) };
            for i in 0..bytes.len().saturating_sub(1) {
                if bytes[i] == 0x0F && bytes[i + 1] == 0x2B {
                    let target = unsafe { rip.add(i + 1) };
                    return unsafe { crate::patch::write_code(target, &[0x2B], &[0x11]) }
                        == crate::patch::PatchResult::Applied;
                }
            }
            false
        }
        Op::Extrq { dst, field } => try_patch_field_op(rip, insn.len, dst, None, Some(field)),
        Op::Insertq { dst, src, field } => {
            try_patch_field_op(rip, insn.len, dst, Some((src, field)), None)
        }
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
unsafe fn try_patch_field_op(
    _rip: *mut u8,
    _len: usize,
    _dst: u8,
    _insert: Option<(u8, Option<(u8, u8)>)>,
    _extract: Option<Field>,
) -> bool {
    false
}

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe fn try_patch_field_op(
    rip: *mut u8,
    len: usize,
    dst: u8,
    insert: Option<(u8, Option<(u8, u8)>)>,
    extract: Option<Field>,
) -> bool {
    use std::sync::Mutex;

    // Require at least 5 bytes for `jmp rel32`, guard against 64-bit VA wrap,
    // and avoid straddling a 16-byte fetch boundary so concurrent readers don't
    // observe a torn instruction.
    let addr = rip as usize;
    let Some(ret_target) = crate::patch::checked_va_range(addr, len) else {
        return false;
    };
    if len < 5 || (addr & !15) != ((ret_target - 1) & !15) {
        return false;
    }

    // Only emit stubs for immediate-field forms (`extrq xmm, imm8, imm8` and
    // `insertq xmm, xmm, imm8, imm8`) which are the overwhelmingly hot sites
    // and can be lowered to pure SSE2 + GPR shift/mask without extra xmm regs.
    let stub = match (extract, insert) {
        (Some(Field::Imm(flen, fidx)), None) => emit_extrq_imm_stub(dst, flen, fidx),
        (None, Some((src, Some((flen, fidx))))) => emit_insertq_imm_stub(dst, src, flen, fidx),
        _ => return false,
    };

    static POOL: Mutex<Vec<TrampolineSlab>> = Mutex::new(Vec::new());
    let Ok(mut pool) = POOL.lock() else {
        return false;
    };

    let stub_total = stub.len() + 5; // + `jmp rel32` back
    let stub_ptr = match alloc_nearby_trampoline(&mut pool, addr, stub_total) {
        Some(p) => p,
        None => return false,
    };

    let back_disp = (ret_target as isize) - ((stub_ptr as isize) + stub_total as isize);
    let Ok(back_rel32) = i32::try_from(back_disp) else {
        return false;
    };
    let fwd_disp = (stub_ptr as isize) - ((addr as isize) + 5);
    let Ok(fwd_rel32) = i32::try_from(fwd_disp) else {
        return false;
    };

    // Write the stub + return jump into the RWX trampoline slab and flush I-cache.
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn FlushInstructionCache(
            process: *mut core::ffi::c_void,
            base: *const core::ffi::c_void,
            size: usize,
        ) -> i32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(stub.as_ptr(), stub_ptr, stub.len());
        let jmp_back = stub_ptr.add(stub.len());
        *jmp_back = 0xE9;
        std::ptr::copy_nonoverlapping(back_rel32.to_le_bytes().as_ptr(), jmp_back.add(1), 4);
        FlushInstructionCache(GetCurrentProcess(), stub_ptr.cast(), stub_total);
    }

    let orig = unsafe { std::slice::from_raw_parts(rip, len) };
    let mut patch = vec![0x90u8; len];
    patch[0] = 0xE9;
    patch[1..5].copy_from_slice(&fwd_rel32.to_le_bytes());
    let res = unsafe { crate::patch::write_code(rip, orig, &patch) };
    res == crate::patch::PatchResult::Applied
}

#[cfg(all(windows, target_arch = "x86_64"))]
struct TrampolineSlab {
    base: usize,
    size: usize,
    used: usize,
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn alloc_nearby_trampoline(
    pool: &mut Vec<TrampolineSlab>,
    near: usize,
    need: usize,
) -> Option<*mut u8> {
    const MAX_DIST: usize = 0x7000_0000;
    const SLAB_SIZE: usize = 64 * 1024;
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;

    unsafe extern "system" {
        fn VirtualAlloc(
            addr: *mut core::ffi::c_void,
            size: usize,
            ty: u32,
            prot: u32,
        ) -> *mut core::ffi::c_void;
        fn GetLastError() -> u32;
        fn SetLastError(err: u32);
    }

    let align_need = (need + 15) & !15;
    for slab in pool.iter_mut() {
        let p = slab.base + slab.used;
        if slab.used + align_need <= slab.size && p.abs_diff(near) < MAX_DIST {
            slab.used += align_need;
            return Some(p as *mut u8);
        }
    }

    let saved_err = unsafe { GetLastError() };
    let start = near & !0xFFFF;
    let mut found = None;
    'search: for step in 1usize..512 {
        let off = step * SLAB_SIZE;
        for cand in [start.wrapping_add(off), start.wrapping_sub(off)] {
            if cand < 0x10000 || cand.abs_diff(near) >= MAX_DIST {
                continue;
            }
            let p = unsafe {
                VirtualAlloc(
                    cand as *mut core::ffi::c_void,
                    SLAB_SIZE,
                    MEM_COMMIT_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            } as *mut u8;
            if !p.is_null() && (p as usize).abs_diff(near) < MAX_DIST {
                pool.push(TrampolineSlab {
                    base: p as usize,
                    size: SLAB_SIZE,
                    used: align_need,
                });
                found = Some(p);
                break 'search;
            }
        }
    }
    unsafe { SetLastError(saved_err) };
    found
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn emit_movq_rax_from_xmm(out: &mut Vec<u8>, xmm: u8) {
    // 66 REX.W 0F 7E /r  (movq r/m64, xmm) -> r/m = rax (0), reg = xmm
    let rex = 0x48 | if xmm >= 8 { 0x04 } else { 0 };
    out.extend_from_slice(&[0x66, rex, 0x0F, 0x7E, 0xC0 | ((xmm & 7) << 3)]);
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn emit_movq_xmm_from_rax(out: &mut Vec<u8>, xmm: u8) {
    // 66 REX.W 0F 6E /r  (movq xmm, r/m64) -> zeroes upper 64 bits of xmm!
    let rex = 0x48 | if xmm >= 8 { 0x04 } else { 0 };
    out.extend_from_slice(&[0x66, rex, 0x0F, 0x6E, 0xC0 | ((xmm & 7) << 3)]);
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn emit_movq_rdx_from_xmm(out: &mut Vec<u8>, xmm: u8) {
    // 66 REX.W 0F 7E /r -> r/m = rdx (2), reg = xmm
    let rex = 0x48 | if xmm >= 8 { 0x04 } else { 0 };
    out.extend_from_slice(&[0x66, rex, 0x0F, 0x7E, 0xC2 | ((xmm & 7) << 3)]);
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn emit_extrq_imm_stub(dst: u8, len: u8, idx: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(48);
    // pushfq; push rax
    out.extend_from_slice(&[0x9C, 0x50]);
    emit_movq_rax_from_xmm(&mut out, dst);
    let shift = idx & 63;
    if shift != 0 {
        // shr rax, shift
        out.extend_from_slice(&[0x48, 0xC1, 0xE8, shift]);
    }
    let m = mask(len);
    if m != u64::MAX {
        // push rdx; movabs rdx, m; and rax, rdx; pop rdx
        out.push(0x52);
        out.extend_from_slice(&[0x48, 0xBA]);
        out.extend_from_slice(&m.to_le_bytes());
        out.extend_from_slice(&[0x48, 0x21, 0xD0]);
        out.push(0x5A);
    }
    emit_movq_xmm_from_rax(&mut out, dst);
    // pop rax; popfq
    out.extend_from_slice(&[0x58, 0x9D]);
    out
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn emit_insertq_imm_stub(dst: u8, src: u8, len: u8, idx: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    let shift = idx & 63;
    let m = mask(len).wrapping_shl(u32::from(shift));
    // pushfq; push rax; push rdx; push rcx
    out.extend_from_slice(&[0x9C, 0x50, 0x52, 0x51]);
    emit_movq_rax_from_xmm(&mut out, dst);
    emit_movq_rdx_from_xmm(&mut out, src);
    if shift != 0 {
        // shl rdx, shift
        out.extend_from_slice(&[0x48, 0xC1, 0xE2, shift]);
    }
    // movabs rcx, m; and rdx, rcx; not rcx; and rax, rcx; or rax, rdx
    out.extend_from_slice(&[0x48, 0xB9]);
    out.extend_from_slice(&m.to_le_bytes());
    out.extend_from_slice(&[0x48, 0x21, 0xCA]); // and rdx, rcx
    out.extend_from_slice(&[0x48, 0xF7, 0xD1]); // not rcx
    out.extend_from_slice(&[0x48, 0x21, 0xC8]); // and rax, rcx
    out.extend_from_slice(&[0x48, 0x09, 0xD0]); // or rax, rdx
    emit_movq_xmm_from_rax(&mut out, dst);
    // pop rcx; pop rdx; pop rax; popfq
    out.extend_from_slice(&[0x59, 0x5A, 0x58, 0x9D]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_the_four_instructions() {
        // extrq xmm1, 8, 4 : 66 0F 78 C1 08 04
        assert_eq!(
            decode(&[0x66, 0x0F, 0x78, 0xC1, 8, 4]),
            Some(Insn {
                op: Op::Extrq {
                    dst: 1,
                    field: Field::Imm(8, 4)
                },
                len: 6
            })
        );
        // insertq xmm9, xmm2 : F2 44 0F 79 CA
        assert_eq!(
            decode(&[0xF2, 0x44, 0x0F, 0x79, 0xCA]).unwrap().op,
            Op::Insertq {
                dst: 9,
                src: 2,
                field: None
            }
        );
        // movntsd [rax + rcx*8 + 0x10], xmm3 : F2 0F 2B 5C C8 10
        let i = decode(&[0xF2, 0x0F, 0x2B, 0x5C, 0xC8, 0x10]).unwrap();
        assert_eq!(i.len, 6);
        assert_eq!(
            i.op,
            Op::Movnt {
                mem: Mem {
                    base: Some(0),
                    index: Some((1, 8)),
                    disp: 0x10,
                    rip_relative: false
                },
                src: 3,
                bytes: 8
            }
        );
        // movntss [rip + 0x100], xmm0 : F3 0F 2B 05 00 01 00 00
        let i = decode(&[0xF3, 0x0F, 0x2B, 0x05, 0, 1, 0, 0]).unwrap();
        assert!(matches!(
            i.op,
            Op::Movnt {
                mem: Mem {
                    rip_relative: true,
                    disp: 0x100,
                    ..
                },
                bytes: 4,
                ..
            }
        ));
        assert_eq!(
            decode(&[0x66, 0x0F, 0x58, 0xC1]),
            None,
            "addpd is not SSE4a"
        );
    }

    #[test]
    fn field_semantics_match_the_apm() {
        assert_eq!(extrq(0xABCD_1234, 8, 4), 0x23);
        assert_eq!(extrq(0x1234, 0, 0), 0x1234, "length 0 means 64");
        assert_eq!(insertq(0xFFFF_FFFF, 0x5, 4, 8), 0xFFFF_F5FF);
        let mut xmm = [[0u64; 2]; 16];
        xmm[1] = [0xFF00, 0];
        xmm[2] = [0xA, (8 << 8) | 4]; // insert 4 bits at 8
        let i = decode(&[0xF2, 0x0F, 0x79, 0xCA]).unwrap(); // insertq xmm1, xmm2
        execute(&i, &mut xmm, |_| 0, |_, _| {});
        assert_eq!(xmm[1][0], 0xFA00);
    }

    #[test]
    fn extrq_and_insertq_zero_upper_64_bits() {
        const SENTINEL: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut xmm = [[0u64; 2]; 16];

        // extrq xmm1, 8, 4 (imm)
        xmm[1] = [0xABCD_1234, SENTINEL];
        let i = decode(&[0x66, 0x0F, 0x78, 0xC1, 8, 4]).unwrap();
        execute(&i, &mut xmm, |_| 0, |_, _| {});
        assert_eq!(xmm[1], [0x23, 0]);

        // extrq xmm1, xmm2 (reg)
        xmm[1] = [0xABCD_1234, SENTINEL];
        xmm[2] = [(4 << 8) | 8, 0];
        let i = decode(&[0x66, 0x0F, 0x79, 0xCA]).unwrap();
        execute(&i, &mut xmm, |_| 0, |_, _| {});
        assert_eq!(xmm[1], [0x23, 0]);

        // insertq xmm1, xmm2, 4, 8 (imm)
        xmm[1] = [0xFFFF_FFFF, SENTINEL];
        xmm[2] = [0x5, 0];
        let i = decode(&[0xF2, 0x0F, 0x78, 0xCA, 4, 8]).unwrap();
        execute(&i, &mut xmm, |_| 0, |_, _| {});
        assert_eq!(xmm[1], [0xFFFF_F5FF, 0]);

        // insertq xmm1, xmm2 (reg)
        xmm[1] = [0xFF00, SENTINEL];
        xmm[2] = [0xA, (8 << 8) | 4];
        let i = decode(&[0xF2, 0x0F, 0x79, 0xCA]).unwrap();
        execute(&i, &mut xmm, |_| 0, |_, _| {});
        assert_eq!(xmm[1], [0xFA00, 0]);
    }

    #[test]
    fn movnt_writes_low_bytes() {
        let mut xmm = [[0u64; 2]; 16];
        xmm[3] = [0x1122_3344_5566_7788, 0xAAAA_BBBB_CCCC_DDDD];
        let i = decode(&[0xF2, 0x0F, 0x2B, 0x5C, 0xC8, 0x10]).unwrap(); // movntsd
        let stored = std::cell::RefCell::new(Vec::new());
        execute(
            &i,
            &mut xmm,
            |_| 0x1000,
            |a, b| {
                assert_eq!(a, 0x1000);
                stored.borrow_mut().extend_from_slice(b);
            },
        );
        assert_eq!(*stored.borrow(), 0x1122_3344_5566_7788u64.to_le_bytes());
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn sse4a_imm_stubs_encode_rex_and_preserve_flags() {
        let ex = emit_extrq_imm_stub(9, 8, 4);
        assert_eq!(&ex[..2], &[0x9C, 0x50]); // pushfq; push rax
        assert_eq!(&ex[2..6], &[0x66, 0x4C, 0x0F, 0x7E]); // movq rax, xmm9
        assert_eq!(&ex[ex.len() - 2..], &[0x58, 0x9D]); // pop rax; popfq

        let ins = emit_insertq_imm_stub(9, 9, 4, 8);
        assert_eq!(&ins[..4], &[0x9C, 0x50, 0x52, 0x51]); // pushfq; push rax; push rdx; push rcx
        assert_eq!(&ins[4..8], &[0x66, 0x4C, 0x0F, 0x7E]); // movq rax, xmm9
        assert_eq!(&ins[ins.len() - 4..], &[0x59, 0x5A, 0x58, 0x9D]); // pop rcx; rdx; rax; popfq
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn hardware_oracle_sse4a() {
        if !std::arch::is_x86_feature_detected!("sse4a") {
            return;
        }
        // Verify our software extrq matches AMD hardware when SSE4a is present.
        let mut xmm = [[0u64; 2]; 16];
        xmm[0] = [0x0123_4567_89AB_CDEF, 0xFFFF_FFFF_FFFF_FFFF];
        let i = decode(&[0x66, 0x0F, 0x78, 0xC0, 12, 8]).unwrap();
        execute(&i, &mut xmm, |_| 0, |_, _| {});
        let mut hw_out = [0x0123_4567_89AB_CDEFu64, 0xFFFF_FFFF_FFFF_FFFFu64];
        unsafe {
            core::arch::asm!(
                "movdqu xmm0, [{ptr}]",
                "extrq xmm0, 12, 8",
                "movdqu [{ptr}], xmm0",
                ptr = in(reg) hw_out.as_mut_ptr(),
                out("xmm0") _,
                options(nostack),
            );
        }
        assert_eq!(xmm[0], hw_out);
        assert_eq!(xmm[0], [0xBCD, 0]);
    }
}
