//! Water step: the shallow water of shores, pools and puddles moves by the
//! time that passed, not by a thirtieth of a second in every frame
//! (`STRATA_FIX_WATER_STEP`).
//!
//! Once a frame the title runs a small simulation on the card for each of its
//! two waters, always with a step of 1/30 s: at 60 frames a second waves run at
//! twice their speed, at 120 at four times. The step has two readers. The pass
//! before the simulation moves the water with its current and back to its level
//! by the step. The simulation then makes one to three passes, each of 0.8 times
//! the step or of what its waves allow, whichever is less; how many follows from
//! the step too.
//!
//! In a frame of `k` thirtieths of a second (1 at the most) the water has to
//! go `k` times as far as the title's. A shorter step alone does not do that:
//! where the waves are the limit it changes nothing, and the number of passes
//! goes in whole ones. So the constants are given twice more: to the pass
//! before with the frame's step, to the simulation with the title's step and a
//! share of the length of each pass. The passes are as few as let none be longer
//! than the title's own, which is what keeps the simulation stable. From 30
//! frames a second down nothing is touched.
//!
//! The title's first constants draw the trail of foam behind people and
//! boats. It loses `0.1 * step` in each frame in a texture of 8 bits, where
//! the loss of a frame shorter than 1/51 s rounds to none. So the trail gets
//! the title's step or none: whole steps, 30 times a second, by the clock the
//! title keeps for each water.
//!
//! GPL-3.0-or-later.

use std::sync::OnceLock;

use super::{read, stop};

/// The title's step in seconds, and the longest: a frame that lasted longer
/// moves the water as the title always did.
pub(super) const TITLE_STEP: f32 = f32::from_bits(0x3d08_8889);

/// The shortest frame the title's timer gives. A step of nothing would
/// divide by zero in the simulation.
const LEAST: f32 = 1.0 / 3000.0;

/// What a frame may be longer than whole passes before it gets one more: a
/// limited frame rate is never quite even, and half its frames would cost a
/// pass more. The water is behind by that much at the most.
const SLACK: f32 = 0.02;

/// Length of the constants the title builds for the water.
pub(super) const LEN: usize = 112;
/// f32, 0.8: the share of its limit a pass takes.
pub(super) const SHARE: usize = 0x28;
/// f32, 17.5: divides what flowing against the current costs in a frame.
pub(super) const CURRENT: usize = 0x38;
/// f32, the drag of the bed in a pass.
pub(super) const DRAG: usize = 0x40;

/// The entry of the recorder's table that takes a block of constants.
pub(super) const SET: usize = 0xB8 / 8;
/// As much of that table as [`Catch`] has.
const TABLE: usize = SET + 1;

/// The title's functions and values.
pub(super) struct At {
    /// Builds and sets the constants.
    pub constants: usize,
    /// All passes of a frame.
    pub passes: usize,
    pub before: usize,
    /// i32: the most passes in a frame.
    pub most: usize,
    /// f32: the seconds of the frame, the title's game timer.
    pub time: usize,
}

pub(super) static AT: OnceLock<At> = OnceLock::new();

/// What the title's count of passes is made from.
#[derive(Clone, Copy, Debug)]
pub(super) struct Water {
    /// A cell's smaller side in metres.
    pub cell: f32,
    /// The water's level at rest in metres.
    pub level: f32,
    /// The most passes in a frame.
    pub most: i32,
}

/// One frame of the simulation that is shorter than the title's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Plan {
    /// The frame in thirtieths of a second, below 1.
    pub thirtieths: f32,
    pub passes: i32,
    /// A pass against the title's, 1 at the most.
    pub share: f32,
}

impl Water {
    /// Passes for each second of the step, before they are made whole.
    fn rate(self) -> f32 {
        ((self.level * 9.81).sqrt() + 10.0) / (self.cell * 0.8)
    }

    /// The passes the title makes in a step of `step` seconds, in its order.
    pub fn passes(self, step: f32) -> i32 {
        let whole = (((self.level * 9.81).sqrt() + 10.0) * step / (self.cell * 0.8)).ceil();
        // The title's conversion gives the least number for what has no place in an i32.
        let whole = if whole.abs() < 2_147_483_648.0 {
            whole as i32
        } else {
            i32::MIN
        };
        whole.min(self.most).max(1)
    }

    /// The simulation's work in a frame that lasted `time` seconds; `None` is
    /// the title's own.
    pub fn plan(self, time: f32) -> Option<Plan> {
        if time.is_nan() || time >= TITLE_STEP {
            return None;
        }
        let thirtieths = time.max(LEAST) / TITLE_STEP;
        let due = thirtieths * self.passes(TITLE_STEP) as f32;
        let passes = ((due - SLACK).ceil() as i32).max(1);
        Some(Plan {
            thirtieths,
            passes,
            share: (due / passes as f32).min(1.0),
        })
    }

    /// The step from which the title counts `passes`, in the middle of those
    /// that give it.
    pub fn step_for(self, passes: i32) -> f32 {
        (passes as f32 - 0.5) / self.rate()
    }
}

/// A block of the title's constants.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct Block(pub [u8; LEN]);

impl Block {
    fn get(&self, at: usize) -> f32 {
        f32::from_le_bytes([self.0[at], self.0[at + 1], self.0[at + 2], self.0[at + 3]])
    }

    fn set(&mut self, at: usize, value: f32) {
        self.0[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
}

/// Stands in for the title's recorder while it builds the constants, and
/// keeps them: the function calls entry [`SET`] of the recorder and no other.
#[repr(C)]
struct Catch {
    table: *const [usize; TABLE],
    slot: u32,
    block: Option<Block>,
}

extern "system" fn caught(catch: *mut Catch, slot: u32, from: *const Block, len: u32) {
    if len as usize != LEN {
        stop("the water constants have another shape");
    }
    // SAFETY: the title hands back the object of `built` with a block of `len` bytes on its stack.
    unsafe { ((*catch).slot, (*catch).block) = (slot, Some(from.read_unaligned())) };
}

extern "system" fn another() {
    stop("the water constants are set another way")
}

type Constants = extern "system" fn(usize, usize, u32, f32);
type Set = extern "system" fn(usize, u32, *const Block, u32);

/// The constants the title makes of `water` for `step`, changed by `change`
/// and set in `recorder`.
///
/// # Safety
/// The arguments of the title's own call; `constants` is its function.
unsafe fn give(
    constants: usize,
    water: usize,
    recorder: usize,
    reset: u32,
    step: f32,
    change: impl FnOnce(&mut Block),
) {
    let mut table = [another as *const () as usize; TABLE];
    table[SET] = caught as *const () as usize;
    let mut catch = Catch {
        table: &raw const table,
        slot: 0,
        block: None,
    };
    // SAFETY: the title's function with its own arguments, but for the
    // recorder: it uses one slot of its table, which `catch` has.
    unsafe {
        let title: Constants = std::mem::transmute(constants);
        title(water, (&raw mut catch) as usize, reset, step);
    }
    // SAFETY: written by `caught` through the pointer above.
    let Some(mut block) = (unsafe { (&raw const catch.block).read_volatile() }) else {
        stop("the water constants have another shape")
    };
    change(&mut block);
    // SAFETY: the recorder's own function for a block of constants, called as
    // the title does; it copies the block before it returns.
    unsafe {
        let set: Set = std::mem::transmute(read::<usize>(read::<usize>(recorder) + 8 * SET));
        set(recorder, catch.slot, &raw const block, LEN as u32);
    }
}

fn at() -> &'static At {
    AT.get()
        .unwrap_or_else(|| stop("its addresses are not set"))
}

/// This frame's plan for `water`.
///
/// # Safety
/// `water` is one of the title's waters.
unsafe fn planned(at: &At, water: usize) -> Option<(Water, Plan)> {
    // SAFETY: fields the title reads for the same number, and its two globals.
    unsafe {
        let cell = read::<f32>(water + 0x8).min(read(water + 0xC));
        let shape = Water {
            cell,
            level: read(water + 0x18),
            most: read(at.most),
        };
        shape.plan(read(at.time)).map(|plan| (shape, plan))
    }
}

/// What the title's clock of a water has left over, in seconds: each frame it
/// adds its time (1/30 s at the most) and takes 1/30 s off when it is there.
const REST: usize = 0x2_D2C8;

/// Whether a step of the title's falls in a frame of `time` seconds. The clock
/// has moved in this frame already: it has less left than the frame brought
/// only if it took a step off.
pub(super) fn step_falls(time: f32, rest: f32) -> bool {
    time.is_nan() || time >= TITLE_STEP || rest < time
}

/// In place of the call that sets the title's constants for the frame: the
/// trail of foam is drawn with them.
pub(super) extern "system" fn constants(water: usize, recorder: usize, reset: u32, step: f32) {
    // SAFETY: the title's own arguments, and its function.
    unsafe { constants_in(at(), water, recorder, reset, step) }
}

/// # Safety
/// The arguments of the title's own call; `at` holds its functions.
pub(super) unsafe fn constants_in(at: &At, water: usize, recorder: usize, reset: u32, step: f32) {
    // SAFETY: by this function's contract; the rest is a field of the water.
    unsafe {
        let step = if step_falls(read(at.time), read(water + REST)) {
            step
        } else {
            0.0
        };
        std::mem::transmute::<usize, Constants>(at.constants)(water, recorder, reset, step);
    }
}

/// In place of the call that runs the passes, the one before the simulation
/// first: that one gets constants with the frame's step. The title counts the
/// passes from the step on its stack, which nothing reads afterwards.
pub(super) extern "system" fn passes(water: usize, recorder: usize, reset: u32, step: *mut f32) {
    // SAFETY: the title's own arguments, and its functions.
    unsafe { passes_in(at(), water, recorder, reset, step) }
}

/// # Safety
/// The arguments of the title's own call, `step` on its stack; `at` holds its
/// functions.
pub(super) unsafe fn passes_in(at: &At, water: usize, recorder: usize, reset: u32, step: *mut f32) {
    // SAFETY: by this function's contract.
    unsafe {
        if let Some((shape, plan)) = planned(at, water) {
            // The title passes one byte of a register here, as for the constants.
            give(
                at.constants,
                water,
                recorder,
                reset & 0xFF,
                TITLE_STEP * plan.thirtieths,
                |block| {
                    block.set(CURRENT, block.get(CURRENT) / plan.thirtieths);
                },
            );
            step.write(shape.step_for(plan.passes));
        }
        let title: extern "system" fn(usize, usize, u32, *mut f32) = std::mem::transmute(at.passes);
        title(water, recorder, reset, step);
    }
}

/// In place of the call for the last work before the first pass: behind it
/// the simulation gets constants of its own.
pub(super) extern "system" fn before(water: usize, recorder: usize) {
    // SAFETY: the title's own arguments, and its functions.
    unsafe { before_in(at(), water, recorder) }
}

/// # Safety
/// The arguments of the title's own call; `at` holds its functions.
pub(super) unsafe fn before_in(at: &At, water: usize, recorder: usize) {
    // SAFETY: by this function's contract. The reset flag is the byte the
    // title passed for the first constants; it clears it after the passes.
    unsafe {
        std::mem::transmute::<usize, extern "system" fn(usize, usize)>(at.before)(water, recorder);
        if let Some((_, plan)) = planned(at, water) {
            let reset: u8 = read(water + 0x2_D1C0);
            give(
                at.constants,
                water,
                recorder,
                reset.into(),
                TITLE_STEP,
                |block| {
                    block.set(SHARE, block.get(SHARE) * plan.share);
                    block.set(DRAG, block.get(DRAG) * plan.share);
                },
            );
        }
    }
}
