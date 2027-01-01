//! Rope step: ropes move by the time that passed, not by a thirtieth of a
//! second in every frame (`STRATA_FIX_ROPE_STEP`).
//!
//! Once a frame the title hands its rope manager the frame's time. The manager
//! notes it for the wind and for the objects a rope hangs from, but the step
//! of the ropes themselves is always 1/30 s: at 60 frames a second they fall
//! and swing at twice their speed, at 120 at four times. The solver is made
//! for a step that changes: it scales a rope's speed by this step over the
//! last one, and its stiffness by the step, with 1/30 s for the most.
//!
//! The hook runs the title's function and writes the step anew. Four shares
//! of the solver are taken once a step whatever its length (the drag of the
//! air and of the water, the push of the wind, the rub at a contact), and a
//! rope's age counts frames; they are turned from a thirtieth of a second to
//! the step. From 30 frames a second down the step is the title's, and so is
//! every number here, bit for bit.
//!
//! GPL-3.0-or-later.

use std::arch::naked_asm;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use super::own;

/// The title's step in seconds, and the longest: the solver's stiffness is
/// full there and grows no more, so a longer step would only stretch the
/// rope. A frame that lasted longer moves the ropes as the title always did.
pub(super) const TITLE_STEP: f32 = 1.0 / 30.0;

/// How many times as long as the last a step may be. The solver multiplies a
/// rope's movement by that ratio and has no limit of its own. What a very
/// short step had left to correct then becomes speed: a model of the solver
/// flies apart when steps of 1 or 2 ms and of 33 ms take turns, and holds at
/// any pattern with this limit. Down to 8.3 ms, 120 frames a second, no step
/// is cut; a hitch at a higher rate leaves the ropes a few ms behind, once.
const GROWTH: f32 = 4.0;

/// The share of the rope's movement the title's water takes in a step.
const WATER: f32 = 0.2;

pub(super) static STEP: AtomicUsize = AtomicUsize::new(0);

/// The step in the manager; what follows it, the frame's time and the count
/// of the ropes given out, stays the title's.
const MANAGER_STEP: usize = 0x10;

static PACE: Mutex<Pace> = Mutex::new(Pace::new());

/// The bits of this frame's step, for the solver's workers. The title starts
/// them after the hook has run.
static NOW: AtomicU32 = AtomicU32::new(TITLE_STEP.to_bits());

/// How much older the ropes get in this frame, in thirtieths of a second.
static OLDER: AtomicU32 = AtomicU32::new(1);

/// What one frame's step leaves for the next.
pub(super) struct Pace {
    last: f32,
    part: f32,
}

impl Pace {
    pub const fn new() -> Pace {
        Pace {
            last: TITLE_STEP,
            part: 0.0,
        }
    }

    /// The step of a frame that lasted `time` seconds, and the whole
    /// thirtieths of a second that end in it, 0 or 1.
    pub fn next(&mut self, time: f32) -> (f32, u32) {
        let mut step = time.clamp(0.0, TITLE_STEP);
        // After a step of no length the solver takes the ratio 1 itself.
        if self.last > 0.0 {
            step = step.min(self.last * GROWTH);
        }
        self.last = step;
        self.part += step * 30.0;
        let older = u32::from(self.part >= 1.0);
        self.part -= older as f32;
        (step, older)
    }
}

/// In place of the title's `void(manager, float seconds)`, once a frame.
pub(super) extern "system" fn step(manager: usize, time: f32) {
    // SAFETY: the title's own function with its own arguments.
    unsafe {
        let title: extern "system" fn(usize, f32) = std::mem::transmute(own(&STEP));
        title(manager, time);
    }
    // SAFETY: the manager the title has just written the same field of.
    unsafe { renew(manager, time) };
}

/// Writes the step of a frame that lasted `time` into `manager`, and notes it.
///
/// # Safety
/// `manager` is the title's rope manager, or as much memory.
pub(super) unsafe fn renew(manager: usize, time: f32) {
    let (step, older) = PACE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .next(time);
    NOW.store(step.to_bits(), Ordering::Release);
    OLDER.store(older, Ordering::Release);
    // SAFETY: by this function's contract.
    unsafe { ((manager + MANAGER_STEP) as *mut f32).write(step) };
}

/// The share of a movement taken in `step`, where `share` of it goes in a
/// thirtieth of a second: two steps take what one of both their lengths does.
pub(super) fn over(share: f32, step: f32) -> f32 {
    let thirtieths = step * 30.0;
    // Nothing and all of it stay what they are at any step.
    if thirtieths == 1.0 || share <= 0.0 || share >= 1.0 {
        return share;
    }
    -(thirtieths * (-share).ln_1p()).exp_m1()
}

fn now() -> f32 {
    f32::from_bits(NOW.load(Ordering::Acquire))
}

extern "system" fn share_now(share: f32) -> f32 {
    over(share, now())
}

/// The solver takes half of the rope's own number for the wind.
extern "system" fn wind_now(twice: f32) -> f32 {
    2.0 * over(0.5 * twice, now())
}

extern "system" fn water_now() -> f32 {
    over(WATER, now())
}

// The four below are called in place of one instruction each, from the middle
// of the solver, whose stack is aligned there. Each leaves the instruction's
// result and keeps every register the solver still reads that a call may
// change.

/// In place of `vbroadcastss xmm7, [rsi+0xcc]`: the drag of the air.
#[unsafe(naked)]
pub(super) extern "system" fn air() {
    naked_asm!(
        "sub rsp, 0x38",
        "mov [rsp+0x20], rax",
        "vmovss xmm0, dword ptr [rsi+0xcc]",
        "call {share}",
        "vbroadcastss xmm7, xmm0",
        "mov rax, [rsp+0x20]",
        "add rsp, 0x38",
        "ret",
        share = sym share_now,
    )
}

/// In place of `vmovss xmm13, [rsi+0xc0]`: the push of the wind.
#[unsafe(naked)]
pub(super) extern "system" fn wind() {
    naked_asm!(
        "sub rsp, 0x38",
        "vmovaps [rsp+0x20], xmm0",
        "mov [rsp+0x30], r8",
        "vmovss xmm0, dword ptr [rsi+0xc0]",
        "call {share}",
        "vinsertps xmm13, xmm0, xmm0, 0x0e",
        "mov r8, [rsp+0x30]",
        "vmovaps xmm0, [rsp+0x20]",
        "add rsp, 0x38",
        "ret",
        share = sym wind_now,
    )
}

/// In place of `vbroadcastss xmm2, [0.2]`: the drag of the water.
#[unsafe(naked)]
pub(super) extern "system" fn water() {
    naked_asm!(
        "sub rsp, 0x48",
        "vmovaps [rsp+0x20], xmm1",
        "vmovaps [rsp+0x30], xmm5",
        "call {share}",
        "vbroadcastss xmm2, xmm0",
        "vmovaps xmm5, [rsp+0x30]",
        "vmovaps xmm1, [rsp+0x20]",
        "add rsp, 0x48",
        "ret",
        share = sym water_now,
    )
}

/// In place of `vbroadcastss xmm0, [r12+0xc]`: the rub at a contact.
#[unsafe(naked)]
pub(super) extern "system" fn contact() {
    naked_asm!(
        "sub rsp, 0x58",
        "vmovaps [rsp+0x20], xmm1",
        "vmovaps [rsp+0x30], xmm2",
        "vmovaps [rsp+0x40], xmm4",
        "vmovss xmm0, dword ptr [r12+0xc]",
        "call {share}",
        "vbroadcastss xmm0, xmm0",
        "vmovaps xmm4, [rsp+0x40]",
        "vmovaps xmm2, [rsp+0x30]",
        "vmovaps xmm1, [rsp+0x20]",
        "add rsp, 0x58",
        "ret",
        share = sym share_now,
    )
}

/// In place of `inc eax; mov [rsi+0xec], eax`: a rope's age, which the title
/// stops at 90, three seconds. `rcx` is free there.
#[unsafe(naked)]
pub(super) extern "system" fn age() {
    naked_asm!(
        "add eax, dword ptr [rip+{older}]",
        "mov dword ptr [rsi+0xec], eax",
        "ret",
        older = sym OLDER,
    )
}
