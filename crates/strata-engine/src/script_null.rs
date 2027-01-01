//! A script's method call on an object that is gone, or an entry read from a list that is not there (build 1.0.2.1),
//! answered 0 instead of ending the game. On by default, `STRATA_FIX_SCRIPT_NULL=0` leaves the crash.
//!
//! The title's script interpreter reads a called object's class at `+0x3de5cea` without looking whether there is an
//! object. Mission scripts whose object is gone by then end the game there. Where the script's next step tests the
//! call's answer, a call without an object is given the answer 0: the arguments are taken off the script's stack but
//! for the first slot, which is the missing object itself and so already 0, and the interpreter goes on as after any
//! call. The script then takes the way it has for "no". A call whose answer is not tested at once is left alone:
//! whether it has an answer at all is not known there, and a stack off by one would do harm later.
//!
//! For a number past a list's end the interpreter answers 0 (`+0x3de39f1`) and goes on, but it never looks whether
//! there is a list. A list that is not there is answered like one with nothing in it.
//!
//! What the script needs later may be missing too: whether the mission can be finished is not known.
//!
//! GPL-3.0-or-later.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, EXCEPTION_RECORD, WriteProcessMemory,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::parachute_guard::{TITLE_HASH, read, word};

/// `mov rdi, [r15] ; mov rcx, rdi ; vzeroupper`: the object's class read.
const CALL: (usize, [u8; 9]) = (
    0x3de_5cea,
    [0x49, 0x8b, 0x3f, 0x48, 0x89, 0xf9, 0xc5, 0xf8, 0x77],
);
/// Where the interpreter goes on after a call: `lea r12, [the steps' table] ; jmp`.
const AFTER_CALL: (usize, [u8; 12]) = (
    0x3de_5e47,
    [
        0x4c, 0x8d, 0x25, 0xb2, 0xda, 0x76, 0x02, 0xe9, 0xd2, 0x37, 0, 0,
    ],
);
/// `cmp edx, [rax + 8] ; jae ; imul edx, [rax + 16]`: a list's length read, for an entry of it.
const LIST: (usize, [u8; 9]) = (
    0x3de_39f1,
    [0x3b, 0x50, 0x08, 0x73, 0x11, 0x0f, 0xaf, 0x50, 0x10],
);
/// Where the interpreter goes on after an entry: `add qword ptr [r13], -8 ; jmp`.
const AFTER_LIST: (usize, [u8; 10]) = (
    0x3de_82f7,
    [0x49, 0x83, 0x45, 0, 0xf8, 0xe9, 0x24, 0x13, 0, 0],
);
/// The most arguments a call may have here (the count is a byte of the step).
const MOST_ARGS: u64 = 255;

/// The mapped image, or 0 if it is not the known one or this is off.
static BASE: AtomicUsize = AtomicUsize::new(0);

/// Arms the answers for the known image. Call before running title code, with
/// the original title hash and mapped base.
pub(crate) fn arm(hash: &str, base: usize) {
    let known = hash == TITLE_HASH;
    let on = known
        && base != 0
        && has(base, CALL)
        && has(base, AFTER_CALL)
        && has(base, LIST)
        && has(base, AFTER_LIST);
    BASE.store(if on { base } else { 0 }, Ordering::Relaxed);
    if known && !on {
        crate::log::warn!(
            "scripts: not the code expected, calls on a missing object are not answered"
        );
    }
}

/// Whether the image has these bytes at that place now.
fn has<const N: usize>(base: usize, (at, code): (usize, [u8; N])) -> bool {
    base.checked_add(at).and_then(read) == Some(code)
}

/// The number of the step whose two bytes are `b`, as the interpreter finds it (`+0x3de2671`).
fn step(b: [u8; 2]) -> u16 {
    u16::from_le_bytes(b).wrapping_mul(0x3315)
}

/// Whether the steps at `next` test the one answer of the call before them: a jump on the top of the stack (`0x9f`
/// to `0xa4`), or a small number pushed (`0x21` to `0x2b`, no operands) and a jump on the two compared (`0xa5` to
/// `0xb5`).
fn tests_the_answer(next: [u8; 4]) -> bool {
    match step([next[0], next[1]]) {
        0x9f..=0xa4 => true,
        0x21..=0x2b => (0xa5..=0xb5).contains(&step([next[2], next[3]])),
        _ => false,
    }
}

/// For the exception handler: `true` if `ctx` now goes on past the fault. `false` leaves everything as it was.
pub(crate) fn recover(fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    let base = BASE.load(Ordering::Relaxed);
    if base == 0
        || fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || fault.ExceptionFlags != 0
        || fault.NumberParameters != 2
        || fault.ExceptionAddress as usize != ctx.Rip as usize
    {
        return false;
    }
    match (ctx.Rip as usize).wrapping_sub(base) {
        rva if rva == CALL.0 => recover_call(base, fault, ctx),
        rva if rva == LIST.0 => recover_list(base, fault, ctx),
        _ => false,
    }
}

/// Answers 0 for a call on a missing object whose answer is tested next. Whether it did.
fn recover_call(base: usize, fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    if fault.ExceptionInformation[..2] != [0, 0]
        || ctx.R15 != 0
        || !(1..=MOST_ARGS).contains(&ctx.R14)
        || !has(base, CALL)
        || !has(base, AFTER_CALL)
    {
        return false;
    }
    let Some(call) = call_of(ctx) else {
        return false;
    };
    let (kind, method, at, script) = (ctx.Rbx as u32, ctx.Rbp as u32, call.at, call.script);
    if !call.tested {
        crate::log::warn!(
            "script {script:#010x}: method {method} of type {kind:#x} called at {at:#x} on an object that is gone, answer not tested: left to crash"
        );
        return false;
    }
    let top = call.args + 8;
    let mut wrote = 0;
    // SAFETY: the kernel checks the place, which was read above as the script stack's top; the new top is inside the
    // arguments it held.
    let ok = unsafe {
        WriteProcessMemory(
            GetCurrentProcess(),
            ctx.R13 as *const _,
            (&raw const top).cast(),
            8,
            &mut wrote,
        )
    };
    if ok == 0 || wrote != 8 {
        return false;
    }
    ctx.Rbp = call.vm as u64;
    ctx.Rdi = ctx.R14 * 8;
    ctx.Rip = (base + AFTER_CALL.0) as u64;
    if first_at(script, at) {
        crate::log::warn!(
            "script {script:#010x}: method {method} of type {kind:#x} called at {at:#x} on an object that is gone, answered 0. The game goes on, but this mission may not: load an earlier save if it is stuck"
        );
    }
    true
}

/// Answers 0 for an entry of a list that is not there, in the entry's place on the script's stack, as the interpreter
/// does for a number past a list's end. Whether it did.
fn recover_list(base: usize, fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    if fault.ExceptionInformation[..2] != [0, 8]
        || ctx.Rax != 0
        || !has(base, LIST)
        || !has(base, AFTER_LIST)
    {
        return false;
    }
    // The stack's top, two places above the list, which lies there as the 0 it is: the answer is already in its place.
    let place = ctx.Rcx as usize;
    if word(ctx.R13 as usize, 0) != place.checked_add(16) || word(place, 0) != Some(0) {
        return false;
    }
    let program = word(ctx.Rsp as usize, 0x50);
    let script = program
        .and_then(|p| read(p.checked_add(0x10)?))
        .map_or(0, u32::from_le_bytes);
    let at = program
        .and_then(|p| (ctx.Rsi as usize).checked_sub(word(p, 0xe8)?))
        .unwrap_or(0);
    ctx.Rip = (base + AFTER_LIST.0) as u64;
    if first_at(script, at) {
        crate::log::warn!(
            "script {script:#010x}: entry {} read at {at:#x} of a list that is not there, answered 0. The game goes on, but this mission may not: load an earlier save if it is stuck",
            ctx.Rdx as u32
        );
    }
    true
}

/// Whether this is the first answer at this place of this script: each is said once.
fn first_at(script: u32, at: usize) -> bool {
    static SEEN: Mutex<Vec<(u32, usize)>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let first = !seen.contains(&(script, at));
    if first {
        seen.push((script, at));
    }
    first
}

/// A call as the interpreter holds it: the script's state, the first argument's address, the script's number and the
/// place in it, and whether its answer is tested next.
struct Call {
    vm: usize,
    args: usize,
    script: u32,
    at: usize,
    tested: bool,
}

fn call_of(ctx: &CONTEXT) -> Option<Call> {
    let program = word(ctx.Rsp as usize, 0x50)?;
    let vm = word(ctx.Rsp as usize, 0x58)?;
    let pc = ctx.Rsi as usize;
    if vm.checked_add(0x90)? != ctx.R13 as usize || word(word(vm, 0x48)?, 0)? != pc {
        return None;
    }
    let args = word(vm, 0x90)?.checked_sub(ctx.R14 as usize * 8)?;
    if !args.is_multiple_of(8) || word(args, 0)? != 0 {
        return None;
    }
    Some(Call {
        vm,
        args,
        script: u32::from_le_bytes(read(program.checked_add(0x10)?)?),
        at: pc.checked_sub(word(program, 0xe8)?)?,
        tested: tests_the_answer(read(pc)?),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_steps_that_test_the_answer_count() {
        // Two scripts whose steps are known: a jump on the answer, and 2 pushed and compared.
        assert!(tests_the_answer([0x20, 0xa6, 0xc7, 0x7a]));
        assert!(tests_the_answer([0x57, 0x14, 0x45, 0x4c]));
        // The number pushed, then something else; and neither.
        assert!(!tests_the_answer([0x57, 0x14, 0x57, 0x14]));
        assert!(!tests_the_answer([0, 0, 0x45, 0x4c]));
        assert!(!tests_the_answer([0x45, 0x4c, 0x57, 0x14]));
        assert_eq!(
            (step([0x57, 0x14]), step([0x45, 0x4c]), step([0x20, 0xa6])),
            (0x23, 0xa9, 0xa0)
        );
    }

    #[test]
    fn a_tested_call_without_an_object_is_answered_and_others_are_left() {
        let gap = AFTER_CALL.0 - CALL.0;
        let mut image = vec![0u8; gap + AFTER_CALL.1.len()];
        image[..CALL.1.len()].copy_from_slice(&CALL.1);
        image[gap..].copy_from_slice(&AFTER_CALL.1);
        let base = image.as_ptr() as usize - CALL.0;
        let mut code = [0u8, 0, 0, 0, 0x57, 0x14, 0x45, 0x4c];
        let first = code.as_mut_ptr();
        let pc = first as usize + 4;
        // SAFETY: a byte of `code`, which outlives every call.
        let step = |b: u8| unsafe { std::ptr::write_volatile(first.add(4), b) };
        let mut program = [0usize; 30];
        program[2] = 0x1234_5678;
        program[0xe8 / 8] = first as usize;
        let frame = [pc];
        let stack = [123usize, 0, 7, 8, 9, 10];
        let full = stack.as_ptr().wrapping_add(6) as usize;
        let mut vm = [0usize; 19];
        vm[0x48 / 8] = frame.as_ptr() as usize;
        vm[0x90 / 8] = full;
        let mut rsp = [0usize; 12];
        rsp[0x50 / 8] = program.as_ptr() as usize;
        rsp[0x58 / 8] = vm.as_ptr() as usize;
        // SAFETY: plain numbers, pointers and byte arrays.
        let (mut ctx, mut fault): (CONTEXT, EXCEPTION_RECORD) =
            unsafe { (std::mem::zeroed(), std::mem::zeroed()) };
        ctx.Rip = (base + CALL.0) as u64;
        ctx.Rsp = rsp.as_ptr() as u64;
        ctx.R13 = vm.as_mut_ptr().wrapping_add(0x90 / 8) as u64;
        ctx.R14 = 5;
        ctx.Rsi = pc as u64;

        // Its answer not tested, a write, no object among the arguments, other code to go on with: left.
        step(0);
        assert!(!recover_call(base, &fault, &mut ctx));
        step(0x57);
        fault.ExceptionInformation[0] = 1;
        assert!(!recover_call(base, &fault, &mut ctx));
        fault.ExceptionInformation[0] = 0;
        ctx.R14 = 0;
        assert!(!recover_call(base, &fault, &mut ctx));
        ctx.R14 = 4;
        assert!(!recover_call(base, &fault, &mut ctx));
        ctx.R14 = 5;
        image[gap] ^= 1;
        std::hint::black_box(&mut image);
        assert!(!recover_call(base, &fault, &mut ctx));
        image[gap] ^= 1;
        std::hint::black_box(&mut image);
        // SAFETY: read as the kernel wrote it, if it did.
        let top = || unsafe { std::ptr::read_volatile(vm.as_ptr().add(0x90 / 8)) };
        assert_eq!(top(), full);

        assert!(recover_call(base, &fault, &mut ctx));
        assert_eq!(top(), full - 4 * 8);
        assert_eq!(
            (ctx.Rip as usize, ctx.Rbp as usize, ctx.Rsi as usize),
            (base + AFTER_CALL.0, vm.as_ptr() as usize, pc)
        );
        assert_eq!(ctx.Rdi, 5 * 8);
        assert_eq!(stack, [123, 0, 7, 8, 9, 10]);
    }

    #[test]
    fn an_entry_of_a_list_that_is_not_there_is_0() {
        let gap = AFTER_LIST.0 - LIST.0;
        let mut image = vec![0u8; gap + AFTER_LIST.1.len()];
        image[..LIST.1.len()].copy_from_slice(&LIST.1);
        image[gap..].copy_from_slice(&AFTER_LIST.1);
        let base = image.as_ptr() as usize - LIST.0;
        let mut stack = [7usize, 0, 3, 9];
        let top = [stack.as_ptr().wrapping_add(3) as usize];
        let mut program = [0usize; 30];
        program[2] = 0x1234_5678;
        let mut rsp = [0usize; 12];
        rsp[0x50 / 8] = program.as_ptr() as usize;
        // SAFETY: plain numbers, pointers and byte arrays.
        let (mut ctx, mut fault): (CONTEXT, EXCEPTION_RECORD) =
            unsafe { (std::mem::zeroed(), std::mem::zeroed()) };
        ctx.Rip = (base + LIST.0) as u64;
        ctx.Rsp = rsp.as_ptr() as u64;
        ctx.R13 = top.as_ptr() as u64;
        ctx.Rcx = stack.as_ptr().wrapping_add(1) as u64;
        ctx.Rdx = 3;

        // Another place than a missing list's length, a list that is there, and other code to go on with: left.
        assert!(!recover_list(base, &fault, &mut ctx));
        fault.ExceptionInformation[1] = 8;
        ctx.Rax = 8;
        assert!(!recover_list(base, &fault, &mut ctx));
        ctx.Rax = 0;
        stack[1] = 1;
        std::hint::black_box(&mut stack);
        assert!(!recover_list(base, &fault, &mut ctx));
        stack[1] = 0;
        std::hint::black_box(&mut stack);
        image[gap] ^= 1;
        std::hint::black_box(&mut image);
        assert!(!recover_list(base, &fault, &mut ctx));
        image[gap] ^= 1;
        std::hint::black_box(&mut image);
        assert_eq!(ctx.Rip as usize, base + LIST.0);

        assert!(recover_list(base, &fault, &mut ctx));
        assert_eq!(
            (ctx.Rip as usize, stack),
            (base + AFTER_LIST.0, [7, 0, 3, 9])
        );
    }

    #[test]
    fn a_fault_of_another_image_is_left_alone() {
        // SAFETY: plain numbers, pointers and byte arrays.
        let (mut ctx, mut fault): (CONTEXT, EXCEPTION_RECORD) =
            unsafe { (std::mem::zeroed(), std::mem::zeroed()) };
        fault.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        fault.NumberParameters = 2;
        for rva in [CALL.0, LIST.0] {
            ctx.Rip = rva as u64;
            fault.ExceptionAddress = rva as *mut _;
            arm("another image", 0x1_0000);
            assert!(!recover(&fault, &mut ctx), "off: the base is 0");
            arm(TITLE_HASH, 0);
            assert!(!recover(&fault, &mut ctx));
        }
    }

    #[test]
    fn a_place_of_a_script_is_said_once() {
        assert!(first_at(0xfeed_0001, 0x40));
        assert!(!first_at(0xfeed_0001, 0x40));
        assert!(first_at(0xfeed_0001, 0x44));
        assert!(first_at(0xfeed_0002, 0x40));
    }
}
