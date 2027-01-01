//! Rain fog: the height range that belongs to the rain collision depth.
//!
//! In rain the title draws a depth map from above and turns it into world
//! heights for the ground fog: `top + depth * (bottom - top)`. The phase's
//! prepare copies the view for the draws but not the range, which the height
//! build reads from the phase later, when the next tick may have written the
//! next frame's: every height is then wrong for one frame and the fog jumps.
//! The range is copied at the prepare, with its view, and the build's two
//! reads get the copy.
//!
//! GPL-3.0-or-later.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use super::own;

/// The phase's prepare, set by its detour.
pub(super) static PREPARE: AtomicUsize = AtomicUsize::new(0);
/// The phase getter both reads call.
pub(super) static GETTER: AtomicUsize = AtomicUsize::new(0);

/// Top and bottom in the phase object (two f32: the loads after the getter's
/// two calls).
const RANGE_AT: usize = 0xF50;

/// The range of the last prepare, laid out as in the phase.
static RANGE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
static PREPARED: AtomicBool = AtomicBool::new(false);

/// In place of the prepare `u64(phase)`.
pub(super) extern "system" fn prepare(phase: usize) -> u64 {
    // SAFETY: the prepare as the title wrote it, with its own argument.
    let prepare: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute::<usize, extern "system" fn(usize) -> u64>(own(&PREPARE)) };
    let result = prepare(phase);
    // SAFETY: the phase object the title just prepared.
    let range = unsafe { ((phase + RANGE_AT) as *const [u32; 2]).read_unaligned() };
    RANGE[0].store(range[0], Ordering::Relaxed);
    RANGE[1].store(range[1], Ordering::Relaxed);
    PREPARED.store(true, Ordering::Release);
    result
}

/// In place of the phase getter at the height build's two calls: the load
/// after each finds the copy. Before the first prepare, the phase itself.
pub(super) extern "system" fn range_owner() -> usize {
    if PREPARED.load(Ordering::Acquire) {
        return (RANGE.as_ptr() as usize).wrapping_sub(RANGE_AT);
    }
    // SAFETY: the title's getter: no argument, returns the phase object.
    let getter: extern "system" fn() -> usize =
        unsafe { std::mem::transmute::<usize, extern "system" fn() -> usize>(own(&GETTER)) };
    getter()
}
