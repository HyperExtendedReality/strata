//! Constants of a script that follow the frame time.
//!
//! The interpreter has a code for each instruction and jumps through a table
//! of pointers; some codes no script uses. Three of them lead here. Two put a
//! value of [`SLOTS`] on the stack, which the title's own instruction of the
//! same length would put there as a constant. A row changes that instruction
//! and names the slot. The third reads a number of an object, as the title's
//! own does, and fits it to the frame: for constants that a script keeps in
//! an object, where no load can name them. Once a frame, before the scripts
//! run, what the scripts loaded so far read gets its value ([`super::clock`]).
//! GPL-3.0-or-later.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::clock::{Clock, Fields, PARTS, Rule};
use super::rows::Refusal;
use crate::detour::{call_site, patch_data};

/// The title's code is not the one the clock was written for.
pub(super) const BAD_BYTES: Refusal = "the code around the scripts' clock is other code";
/// A pointer of the interpreter's table is not the one we read there.
pub(super) const OTHER_CODES: Refusal = "the interpreter's table has other pointers";
const HOOK_FAILED: Refusal = "the scripts' clock could not be put in";

/// A value that follows the frame time: a row names it by its number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slot {
    pub number: u8,
    pub rule: Rule,
    /// What the script loads at 30 frames a second.
    pub constant: f32,
}

/// The value of each slot in this frame. An operand is one byte, so a read is
/// always inside.
pub(super) static SLOTS: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];
/// The slots of the scripts loaded so far.
static USED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// [`Fields`] of this frame, as the instruction below reads it: the factor of
/// a step, and factor and rest of each part.
static STEP: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
static SHARES: [[AtomicU32; 2]; PARTS] =
    [const { [AtomicU32::new(1.0f32.to_bits()), AtomicU32::new(0)] }; PARTS];
/// A script that reads them is loaded.
static FIELDS_USED: AtomicBool = AtomicBool::new(false);
/// Where the interpreter goes on.
pub(super) static NEXT_OF_3: AtomicUsize = AtomicUsize::new(0);
pub(super) static NEXT_OF_6: AtomicUsize = AtomicUsize::new(0);

/// An instruction of 3 bytes: puts slot `[rsp+30h]` on the stack as 64 bits.
/// The interpreter jumps here: `r13` leads to the stack's end, `rax`, `rcx`
/// and the flags are free, the rest is the interpreter's own.
#[unsafe(naked)]
pub(super) extern "system" fn load_of_3() {
    core::arch::naked_asm!(
        "movzx eax, byte ptr [rsp + 0x30]",
        "lea rcx, [rip + {slots}]",
        "mov eax, dword ptr [rcx + rax*4]",
        "mov rcx, qword ptr [r13]",
        "mov qword ptr [rcx], rax",
        "add qword ptr [r13], 8",
        "jmp qword ptr [rip + {next}]",
        slots = sym SLOTS,
        next = sym NEXT_OF_3,
    )
}

/// An instruction of 6 bytes: the same as 32 bits; the title's code it goes
/// on with moves the stack's end.
#[unsafe(naked)]
pub(super) extern "system" fn load_of_6() {
    core::arch::naked_asm!(
        "movzx eax, byte ptr [rsp + 0x30]",
        "lea rcx, [rip + {slots}]",
        "mov eax, dword ptr [rcx + rax*4]",
        "mov rcx, qword ptr [r13]",
        "mov dword ptr [rcx], eax",
        "jmp qword ptr [rip + {next}]",
        slots = sym SLOTS,
        next = sym NEXT_OF_6,
    )
}

/// In the operand of [`field_of_3`]: the number is a step, not a share. The
/// numbers lie at multiples of 4, so the title's operand has it clear.
#[cfg(test)]
pub(super) const IS_STEP: u8 = 1;

/// An instruction of 3 bytes: puts the `f32` at `[rsp+30h] + 8` of the object
/// on the stack in the object's place, as the title's own of this length, and
/// fits it to the frame. A share outside of 0 to 1 is none and stays as it is.
#[unsafe(naked)]
pub(super) extern "system" fn field_of_3() {
    core::arch::naked_asm!(
        "movzx edx, byte ptr [rsp + 0x30]",
        "mov rax, qword ptr [r13]",
        "and edx, 0xFC",
        "mov rcx, qword ptr [rax - 8]",
        "vmovss xmm0, dword ptr [rcx + rdx + 8]",
        "test byte ptr [rsp + 0x30], 1",
        "jnz 2f",
        "vmulss xmm1, xmm0, dword ptr [rip + {parts}]",
        "vcvttss2si ecx, xmm1",
        "cmp ecx, {count}",
        "jae 3f",
        "lea rdx, [rip + {shares}]",
        "vmulss xmm0, xmm0, dword ptr [rdx + rcx*8]",
        "vaddss xmm0, xmm0, dword ptr [rdx + rcx*8 + 4]",
        "jmp 3f",
        "2:",
        "vmulss xmm0, xmm0, dword ptr [rip + {step}]",
        "3:",
        "vmovss dword ptr [rax - 8], xmm0",
        "jmp qword ptr [rip + {next}]",
        parts = sym PARTS_F32,
        count = const PARTS,
        shares = sym SHARES,
        step = sym STEP,
        next = sym NEXT_OF_3,
    )
}

static PARTS_F32: f32 = PARTS as f32;

type Update = extern "system" fn(u64) -> u64;

struct Running {
    update: Update,
    /// Address of the game's step, seconds as `f32`.
    step: usize,
    slots: Vec<Slot>,
    clock: Mutex<Clock>,
}

static RUNNING: OnceLock<Running> = OnceLock::new();

/// In place of the title's one call that runs all scripts for a frame.
extern "system" fn update(flag: u64) -> u64 {
    let Some(running) = RUNNING.get() else {
        // The call goes here only once it is set.
        return 0;
    };
    // SAFETY: a `f32` of the loaded image, by the verified row. The title's
    // timer wrote it before it raised the frame number that starts this work.
    let step = unsafe { (running.step as *const f32).read_volatile() };
    let mut clock = running.clock.lock().unwrap_or_else(PoisonError::into_inner);
    clock.add(step);
    fill(&running.slots, &clock);
    if FIELDS_USED.load(Ordering::Relaxed) {
        fit(&Fields::of(&clock));
    }
    drop(clock);
    (running.update)(flag)
}

/// The value of every slot in use.
pub(super) fn fill(slots: &[Slot], clock: &Clock) {
    for slot in slots {
        if USED[usize::from(slot.number / 64)].load(Ordering::Relaxed) >> (slot.number % 64) & 1
            == 1
        {
            let place = &SLOTS[usize::from(slot.number)];
            place.store(
                slot.rule
                    .bits(slot.constant, place.load(Ordering::Relaxed), clock),
                Ordering::Relaxed,
            );
        }
    }
}

/// What [`field_of_3`] makes of the numbers it reads from now on.
pub(super) fn fit(fields: &Fields) {
    STEP.store(fields.step.to_bits(), Ordering::Relaxed);
    for (place, (factor, rest)) in SHARES.iter().zip(fields.shares) {
        place[0].store(factor.to_bits(), Ordering::Relaxed);
        place[1].store(rest.to_bits(), Ordering::Relaxed);
    }
}

/// A script with [`field_of_3`] is loaded. Until the next frame it reads the
/// numbers as they are.
pub(super) fn fields_used() {
    FIELDS_USED.store(true, Ordering::Relaxed);
}

/// A script that reads slot `number` is loaded. Until the next frame it reads
/// its own constant.
pub(super) fn used(number: u8) {
    USED[usize::from(number / 64)].fetch_or(1 << (number % 64), Ordering::Relaxed);
}

/// The one call that runs all scripts for a frame, and what it calls.
pub(super) const CALL: (usize, [u8; 5]) = (0x29ed097, [0xe8, 0x74, 0xf0, 0x3f, 0x01]);
pub(super) const UPDATE: usize = 0x3dec110;
/// The interpreter's table of pointers, one for each instruction code.
pub(super) const TABLE: usize = 0x6553900;
/// The game's step.
const STEP_AT: usize = 0xa943774;
/// Where the title's own instructions of 3 and of 6 bytes go on.
pub(super) const NEXT: [usize; 2] = [0x3de263c, 0x3de6fb7];
/// The codes no script uses, and where the table leads for them: for a slot in
/// 3 and in 6 bytes, and for a number of an object in 3.
pub(super) const SPARE: [(usize, usize); 3] =
    [(264, 0x3de365d), (411, 0x3de3ec1), (108, 0x3de52e2)];
/// The code all of that was read from; the table and the step are the last
/// operand of their instruction.
#[rustfmt::skip]
pub(super) const CODE: [(usize, &[u8]); 8] = [
    (0x29ed097, &[0xe8, 0x74, 0xf0, 0x3f, 0x01]), // script update
    (0x3de25d7, &[0x4c, 0x8d, 0x25, 0x22, 0x13, 0x77, 0x02]), // code table
    (0x1412f0, &[0x8b, 0x2d, 0x7e, 0x24, 0x80, 0x0a]), // frame step
    (0x3de263c, &[0xc5, 0xfb, 0x10, 0x46, 0x03, 0x49, 0x89, 0xf7]), // next of 3
    (0x3de6fb7, &[0x49, 0x83, 0x45, 0x00, 0x08, 0xe9, 0xde, 0x22, 0x00, 0x00]), // next of 6
    (0x3de365d, &[0x48, 0x8b, 0x45, 0x48, 0x49, 0x89, 0xf7]), // spare of 3
    (0x3de3ec1, &[0x0f, 0xb7, 0x44, 0x24, 0x30, 0x49, 0x8b, 0x4d, 0x00]), // spare of 6
    (0x3de52e2, &[0x49, 0x8b, 0x45, 0x00, 0x0f, 0xb7, 0x48, 0xf8]), // spare for field
];

/// A checked image, ready for the writes.
pub(super) struct Ready {
    base: usize,
}

/// Compares the image mapped at `base` with all of the above. Writes nothing.
///
/// # Safety
/// `base` is a mapped image of the build's size.
pub(super) unsafe fn check(base: usize) -> Result<Ready, Refusal> {
    for (rva, bytes) in CODE {
        // SAFETY: inside the image.
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } != bytes {
            return Err(BAD_BYTES);
        }
    }
    for (code, rva) in SPARE {
        // SAFETY: inside the table.
        if unsafe { ((base + TABLE) as *const usize).add(code).read() } != base + rva {
            return Err(OTHER_CODES);
        }
    }
    Ok(Ready { base })
}

impl Ready {
    /// Puts the clock and the three instructions in.
    pub(super) fn install(self, slots: Vec<Slot>) -> Result<(), Refusal> {
        let Ready { base } = self;
        for slot in &slots {
            SLOTS[usize::from(slot.number)]
                .store(slot.rule.plain(slot.constant), Ordering::Relaxed);
        }
        NEXT_OF_3.store(base + NEXT[0], Ordering::Release);
        NEXT_OF_6.store(base + NEXT[1], Ordering::Release);
        // SAFETY: the function the compared call names; it takes one flag.
        let title = unsafe { std::mem::transmute::<usize, Update>(base + UPDATE) };
        let running = Running {
            update: title,
            step: base + STEP_AT,
            slots,
            clock: Mutex::new(Clock::new()),
        };
        RUNNING.set(running).map_err(|_| HOOK_FAILED)?;
        let ours = [
            load_of_3 as *const () as usize,
            load_of_6 as *const () as usize,
            field_of_3 as *const () as usize,
        ];
        for ((code, rva), ours) in SPARE.into_iter().zip(ours) {
            let at = base + TABLE + code * 8;
            // SAFETY: a pointer of the table, just compared; no script runs
            // before the title starts.
            unsafe { patch_data(at, &(base + rva).to_le_bytes(), &ours.to_le_bytes()) }
                .map_err(|_| HOOK_FAILED)?;
        }
        // SAFETY: the bytes just compared, a whole call; the title has not
        // started and the hook has the signature of what it stands for.
        unsafe { call_site(base + CALL.0, &CALL.1, update as *const () as usize) }
            .map_err(|_| HOOK_FAILED)
    }
}
