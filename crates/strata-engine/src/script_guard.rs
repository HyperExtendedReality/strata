//! A script that asks a field of no object goes on.
//!
//! The title's script interpreter ([`INTERPRETER`], build 1.0.2.1) reads and writes a field at its object's address,
//! the field's offset and 8, and never asks whether there is an object. A script that has none where it counts on one
//! ends the title: a player's main script did three times out of three, at the same instruction (`0xc0000005, read
//! 0x11d`), right after a cut of the camera, with the rest of the title in order.
//!
//! Here such a read gives zero and such a write goes nowhere, and the script goes on with "no", "none" or 0. Only an
//! access that would have ended the title comes this way: with nothing wrong it costs nothing. What follows such an
//! access is not touched, so a call on no object still ends the title as before.
//!
//! Two more of the kind, known from many players' reports:
//! - The interpreter's load through an address ([`THROUGH_AT`], `read 0x2c` or `0x30`), as a mission's console game
//!   begins: a clean-up function without its data asks whether two handles are 0. Here they are, so it leaves them.
//! - The search for an entity ([`SEARCH_AT`], `read 0x8`) when the model it looks for is not there. It leaves by its
//!   own "no match". GPL-3.0-or-later.
//!
//! `STRATA_SCRIPT_GUARD=0` turns all of it off.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};

const TITLE_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
/// The interpreter, from its first instruction to behind its last.
const INTERPRETER: std::ops::Range<usize> = 0x3de2550..0x3de9bab;
/// `movzx ecx, byte [rcx+rdx+8]`, where the reports came from.
const SEEN_AT: usize = 0x3de8e27;
const SEEN_CODE: [u8; 5] = [0x0f, 0xb6, 0x4c, 0x11, 0x08];
/// `mov edx, [rdx]`, then the jump to the next instruction: the load through an address a script made.
const THROUGH_AT: usize = 0x3de5030;
const THROUGH_CODE: [u8; 3] = [0x8b, 0x12, 0xe9];
/// The entity search: `mov rcx, [r14+8]` and the call behind it, before its loop took anything.
const SEARCH_AT: usize = 0x4aad563;
const SEARCH_CODE: [u8; 9] = [0x49, 0x8b, 0x4e, 0x08, 0xe8, 0x14, 0x8d, 0x30, 0x00];
/// Its own way out with "no match": `xor ebp, ebp ; mov eax, ebp ; add rsp, 78h ; pop ... ; ret`.
const NO_MATCH_AT: usize = 0x4aad5e9;
const NO_MATCH_CODE: [u8; 21] = [
    0x31, 0xed, 0x89, 0xe8, 0x48, 0x83, 0xc4, 0x78, 0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5d,
    0x41, 0x5e, 0x41, 0x5f, 0xc3,
];
/// An object's first 8 bytes say what it is; its fields come behind them.
const FIRST_FIELD: usize = 8;
/// No memory is ever mapped below: an address there is a field of no object.
const NOTHING: usize = 0x1_0000;
/// The lines written for one run; past them only each power of two.
const LINES: u32 = 16;

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static SEEN: AtomicU32 = AtomicU32::new(0);

/// Turns the guard on for a mapped image of the build it knows. Call before the title runs.
pub fn enable_script_guard(hash: &str, base: usize) -> bool {
    let on = hash == TITLE_HASH
        && base != 0
        && base
            .checked_add(SEEN_AT)
            .and_then(crate::host::diagnostic_bytes)
            == Some(SEEN_CODE);
    TITLE_BASE.store(if on { base } else { 0 }, Relaxed);
    on
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Access {
    /// Into a general register, all of it.
    Load(usize),
    LoadXmm(usize),
    /// Written, or changed in place.
    Store,
}

/// An access to a field: `[object + offset + 8]`, the two registers in either order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Field {
    access: Access,
    registers: [usize; 2],
    len: usize,
}

/// The instruction at the beginning of `code`, if it is one of the interpreter's for a field.
fn field(code: &[u8]) -> Option<Field> {
    let at = |i: usize| code.get(i).copied();
    let mut i = 0;
    // Two-byte VEX: 128 bits, no third operand, no prefix (vmovaps).
    if at(0)? == 0xc5 {
        let (vex, opcode) = (at(1)?, at(2)?);
        let access = match (vex & 0x7f, opcode) {
            (0x78, 0x28) => Access::LoadXmm(0),
            (0x78, 0x29) => Access::Store,
            _ => return None,
        };
        let (register, registers) =
            operand(at(3)?, at(4)?, at(5)?, if vex & 0x80 == 0 { 4 } else { 0 })?;
        let access = if access == Access::Store {
            access
        } else {
            Access::LoadXmm(register)
        };
        return Some(Field {
            access,
            registers,
            len: 6,
        });
    }
    let word = at(i)? == 0x66;
    i += usize::from(word);
    let rex = if at(i)? & 0xf0 == 0x40 {
        at(i)? & 0x0f
    } else {
        0
    };
    i += usize::from(at(i)? & 0xf0 == 0x40);
    let opcode = at(i)?;
    i += 1;
    let load = match opcode {
        // Of 4 or 8 bytes: the register's upper half is cleared too.
        0x8b if !word => true,
        0x88 | 0x89 => false,
        // Of 1 or 2 bytes, with zeros or the sign above.
        0x0f if !word && matches!(at(i)?, 0xb6 | 0xb7 | 0xbe | 0xbf) => {
            i += 1;
            true
        }
        // One more or less, in place.
        0xff if !word && (at(i)? >> 3) & 7 <= 1 => false,
        _ => return None,
    };
    let (register, registers) = operand(at(i)?, at(i + 1)?, at(i + 2)?, rex)?;
    Some(Field {
        access: if load {
            Access::Load(register)
        } else {
            Access::Store
        },
        registers,
        len: i + 3,
    })
}

/// The register and the two of the address, from the operand's bytes: `[a + b + 8]` alone.
fn operand(modrm: u8, sib: u8, displacement: u8, rex: u8) -> Option<(usize, [usize; 2])> {
    if modrm & 0xc7 != 0x44 || sib >> 6 != 0 || usize::from(displacement) != FIRST_FIELD {
        return None;
    }
    let register = |low: u8, high: u8| usize::from(low & 7 | (u8::from(rex & high != 0) << 3));
    let index = register(sib >> 3, 2);
    // 4 stands for no index.
    (index != 4).then(|| (register(modrm >> 3, 4), [register(sib, 1), index]))
}

/// The general registers by their numbers.
fn register(ctx: &mut CONTEXT, number: usize) -> &mut u64 {
    match number {
        0 => &mut ctx.Rax,
        1 => &mut ctx.Rcx,
        2 => &mut ctx.Rdx,
        3 => &mut ctx.Rbx,
        4 => &mut ctx.Rsp,
        5 => &mut ctx.Rbp,
        6 => &mut ctx.Rsi,
        7 => &mut ctx.Rdi,
        8 => &mut ctx.R8,
        9 => &mut ctx.R9,
        10 => &mut ctx.R10,
        11 => &mut ctx.R11,
        12 => &mut ctx.R12,
        13 => &mut ctx.R13,
        14 => &mut ctx.R14,
        _ => &mut ctx.R15,
    }
}

pub(crate) fn recover(fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    let base = TITLE_BASE.load(Relaxed);
    if base == 0 {
        return false;
    }
    let (access, at) = if search_without_a_model(base, fault, ctx) {
        (Access::Load(1), FIRST_FIELD)
    } else {
        let Some(done) = recover_for(base, fault, ctx) else {
            return false;
        };
        done
    };
    let n = SEEN.fetch_add(1, Relaxed).saturating_add(1);
    if n <= LINES || n.is_power_of_two() {
        // The program's number, for the report.
        let program = (ctx.Rsp as usize)
            .checked_add(0x50)
            .and_then(crate::host::diagnostic_bytes)
            .map(usize::from_le_bytes)
            .and_then(|program| program.checked_add(0x10))
            .and_then(crate::host::diagnostic_bytes)
            .map_or(0, u32::from_le_bytes);
        crate::host::report_script_guard(
            access == Access::Store,
            at - FIRST_FIELD,
            program,
            ctx.Rip as usize,
            n,
        );
    }
    true
}

/// Does the access of a field of no object: what it was, and the address asked.
fn recover_for(
    base: usize,
    fault: &EXCEPTION_RECORD,
    ctx: &mut CONTEXT,
) -> Option<(Access, usize)> {
    if fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || fault.NumberParameters < 2
        || !INTERPRETER.contains(&(ctx.Rip as usize).checked_sub(base)?)
        || !(FIRST_FIELD..NOTHING).contains(&fault.ExceptionInformation[1])
    {
        return None;
    }
    let code: [u8; 8] = crate::host::diagnostic_bytes(ctx.Rip as usize)?;
    if ctx.Rip as usize == base + THROUGH_AT && code.starts_with(&THROUGH_CODE) {
        // The whole address is the field's: an object's place, 0, is in it already.
        if ctx.Rdx as usize != fault.ExceptionInformation[1] {
            return None;
        }
        ctx.Rdx = 0;
        ctx.Rip += 2;
        return Some((Access::Load(2), fault.ExceptionInformation[1]));
    }
    let Field {
        access,
        registers,
        len,
    } = field(&code)?;
    let [a, b] = registers.map(|number| *register(ctx, number));
    if a != 0 && b != 0 {
        return None;
    }
    match access {
        Access::Load(number) => *register(ctx, number) = 0,
        Access::LoadXmm(number) => {
            // SAFETY: the context's vector registers, saved with every exception; a number is below 16.
            unsafe { ctx.Anonymous.FltSave.XmmRegisters[number] = std::mem::zeroed() };
        }
        Access::Store => {}
    }
    ctx.Rip += len as u64;
    Some((access, fault.ExceptionInformation[1]))
}

/// Has an entity search that got no model leave with "no match". Its registers are those it sets before its loop, and
/// it holds nothing there.
fn search_without_a_model(base: usize, fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    let code = |at: usize| base.checked_add(at).and_then(crate::host::diagnostic_bytes);
    let there = fault.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        && fault.NumberParameters >= 2
        && fault.ExceptionInformation[..2] == [0, 8]
        && ctx.Rip as usize == base.wrapping_add(SEARCH_AT)
        && (ctx.R14, ctx.R15, ctx.Rbx, ctx.Rbp) == (0, 0x40, 0, 0)
        && code(SEARCH_AT) == Some(SEARCH_CODE)
        && base
            .checked_add(NO_MATCH_AT)
            .and_then(crate::host::diagnostic_bytes)
            == Some(NO_MATCH_CODE);
    if there {
        ctx.Rip = (base + NO_MATCH_AT) as u64;
    }
    there
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every form the interpreter has, from its code, and what each is.
    const FORMS: &[(&[u8], Access, [usize; 2])] = &[
        (&[0x0f, 0xb6, 0x4c, 0x11, 0x08], Access::Load(1), [1, 2]),
        (&[0x0f, 0xb7, 0x4c, 0x11, 0x08], Access::Load(1), [1, 2]),
        (&[0x0f, 0xbe, 0x4c, 0x11, 0x08], Access::Load(1), [1, 2]),
        (&[0x0f, 0xbf, 0x4c, 0x11, 0x08], Access::Load(1), [1, 2]),
        (&[0x8b, 0x4c, 0x11, 0x08], Access::Load(1), [1, 2]),
        (&[0x8b, 0x44, 0x10, 0x08], Access::Load(0), [0, 2]),
        (&[0x48, 0x8b, 0x54, 0x01, 0x08], Access::Load(2), [1, 0]),
        (&[0x4f, 0x8b, 0x74, 0x3c, 0x08], Access::Load(14), [12, 15]),
        (&[0x4c, 0x8b, 0x44, 0x01, 0x08], Access::Load(8), [1, 0]),
        (&[0x4b, 0x8b, 0x44, 0x3c, 0x08], Access::Load(0), [12, 15]),
        (&[0x49, 0x8b, 0x54, 0x08, 0x08], Access::Load(2), [8, 1]),
        (&[0x88, 0x4c, 0x10, 0x08], Access::Store, [0, 2]),
        (&[0x66, 0x42, 0x89, 0x4c, 0x02, 0x08], Access::Store, [2, 8]),
        (&[0x42, 0x89, 0x4c, 0x02, 0x08], Access::Store, [2, 8]),
        (&[0x4a, 0x89, 0x54, 0x01, 0x08], Access::Store, [1, 8]),
        (&[0x4d, 0x89, 0x44, 0x0f, 0x08], Access::Store, [15, 1]),
        (&[0xff, 0x4c, 0x11, 0x08], Access::Store, [1, 2]),
        (&[0xff, 0x44, 0x11, 0x08], Access::Store, [1, 2]),
        (
            &[0xc5, 0xf8, 0x28, 0x44, 0x11, 0x08],
            Access::LoadXmm(0),
            [1, 2],
        ),
        (&[0xc5, 0xf8, 0x29, 0x44, 0x08, 0x08], Access::Store, [0, 1]),
    ];

    #[test]
    fn every_form_of_a_field_is_read_right() {
        for &(code, access, registers) in FORMS {
            let mut longer = code.to_vec();
            longer.extend([0xe9, 0xf8]);
            assert_eq!(
                field(&longer),
                Some(Field {
                    access,
                    registers,
                    len: code.len()
                }),
                "{code:02x?}"
            );
        }
        for other in [
            // What an object is, not a field; a call through a table; a jump by one; no index; another distance; twice
            // the offset; a value of two bytes that leaves the rest of its register.
            &[0x49, 0x8b, 0x3f, 0x48, 0x89, 0xf9, 0xc5][..],
            &[0xff, 0x50, 0x28, 0, 0, 0],
            &[0xff, 0x64, 0x11, 0x08, 0, 0],
            &[0x48, 0x8b, 0x44, 0x24, 0x08, 0],
            &[0x0f, 0xb7, 0x44, 0x10, 0x10, 0],
            &[0x8b, 0x44, 0x50, 0x08, 0, 0],
            &[0x66, 0x8b, 0x4c, 0x11, 0x08, 0],
            &[0x0f],
        ] {
            assert_eq!(field(other), None, "{other:02x?}");
        }
    }

    /// A fault and the registers at it, all of them 0.
    fn at(address: usize) -> (EXCEPTION_RECORD, CONTEXT) {
        // SAFETY: the Windows structures contain integers, pointers and byte arrays.
        let (mut fault, ctx): (EXCEPTION_RECORD, CONTEXT) = unsafe { std::mem::zeroed() };
        fault.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        fault.NumberParameters = 2;
        fault.ExceptionInformation[1] = address;
        (fault, ctx)
    }

    #[test]
    fn a_handle_of_no_data_is_zero() {
        let mut image = vec![0x90u8; INTERPRETER.len()];
        let base = image.as_ptr() as usize - INTERPRETER.start;
        let place = THROUGH_AT - INTERPRETER.start;
        image[place..place + 8].copy_from_slice(&[0x8b, 0x12, 0xe9, 0xab, 0x2d, 0, 0, 0]);
        for handle in [0x2c, 0x30] {
            let (fault, mut ctx) = at(handle);
            ctx.Rip = (base + THROUGH_AT) as u64;
            ctx.Rdx = handle as u64;
            assert_eq!(
                recover_for(base, &fault, &mut ctx),
                Some((Access::Load(2), handle))
            );
            assert_eq!((ctx.Rdx, ctx.Rip as usize), (0, base + THROUGH_AT + 2));
            // Another register's address, or one that may be there: not this fault.
            ctx.Rip = (base + THROUGH_AT) as u64;
            assert_eq!(recover_for(base, &fault, &mut ctx), None);
            let (fault, mut ctx) = at(NOTHING);
            ctx.Rip = (base + THROUGH_AT) as u64;
            ctx.Rdx = NOTHING as u64;
            assert_eq!(recover_for(base, &fault, &mut ctx), None);
        }
    }

    #[test]
    fn a_search_without_a_model_ends_with_no_match() {
        let mut image = vec![0x90u8; NO_MATCH_AT + NO_MATCH_CODE.len() - SEARCH_AT];
        let base = image.as_ptr() as usize - SEARCH_AT;
        image[..SEARCH_CODE.len()].copy_from_slice(&SEARCH_CODE);
        image[NO_MATCH_AT - SEARCH_AT..].copy_from_slice(&NO_MATCH_CODE);
        let (fault, mut ctx) = at(8);
        ctx.Rip = (base + SEARCH_AT) as u64;
        ctx.R15 = 0x40;
        assert!(search_without_a_model(base, &fault, &mut ctx));
        assert_eq!(ctx.Rip as usize, base + NO_MATCH_AT);
        // Later in its loop, or with other code there, it is another fault.
        ctx.Rip = (base + SEARCH_AT) as u64;
        ctx.Rbx = 1;
        assert!(!search_without_a_model(base, &fault, &mut ctx));
        ctx.Rbx = 0;
        image[0] = 0x90;
        assert!(!search_without_a_model(base, &fault, &mut ctx));
        assert_eq!(ctx.Rip as usize, base + SEARCH_AT);
    }

    #[test]
    fn a_field_of_no_object_is_zero_and_any_other_fault_stays_one() {
        let at = SEEN_AT - INTERPRETER.start;
        let mut image = vec![0x90u8; INTERPRETER.len()];
        let base = image.as_ptr() as usize - INTERPRETER.start;
        // SAFETY: the Windows structures contain integers, pointers and byte arrays.
        let mut fault: EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
        fault.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        fault.NumberParameters = 2;
        fault.ExceptionInformation[1] = 0x11d;
        for &(code, access, registers) in FORMS {
            image[at..at + code.len()].copy_from_slice(code);
            for no_object in 0..2 {
                // SAFETY: as above.
                let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
                for number in 0..16 {
                    *register(&mut ctx, number) = 0x7000_0000 + number as u64;
                }
                ctx.Rip = (base + SEEN_AT) as u64;
                let before = ctx.Rip;
                // Both name something: not this fault.
                assert_eq!(recover_for(base, &fault, &mut ctx), None);
                *register(&mut ctx, registers[no_object]) = 0;
                *register(&mut ctx, registers[1 - no_object]) = 0x115;
                // Outside the interpreter, at an address that may be there, at what an object is.
                assert_eq!(
                    recover_for(base + INTERPRETER.len(), &fault, &mut ctx),
                    None
                );
                for elsewhere in [NOTHING, usize::MAX, 0, 7] {
                    fault.ExceptionInformation[1] = elsewhere;
                    assert_eq!(recover_for(base, &fault, &mut ctx), None);
                }
                fault.ExceptionInformation[1] = 0x11d;
                assert_eq!(ctx.Rip, before);
                assert_eq!(
                    recover_for(base, &fault, &mut ctx),
                    Some((access, 0x11d)),
                    "{code:02x?}"
                );
                assert_eq!(ctx.Rip, before + code.len() as u64);
                if let Access::Load(number) = access {
                    assert_eq!(*register(&mut ctx, number), 0);
                }
            }
        }
        assert!(!enable_script_guard("another title", base) && !enable_script_guard(TITLE_HASH, 0));
    }
}
