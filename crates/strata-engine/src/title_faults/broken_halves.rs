//! Broken halves: a bone the broken object no longer has is answered as "no
//! bone" (`STRATA_FIX_BROKEN_HALVES`).
//!
//! When an object breaks in two, the title moves what was fixed to it to the
//! half that has the bone. It keeps that bone as a number, asks the first half
//! for the bone's name, and looks the name up in the other half. A skeleton is
//! a row of pieces with some bones each, and the half that stays can have
//! fewer of them. The question goes from piece to piece until the number is
//! used up and never looks how many pieces there are: past the last it reads
//! the next words of the skeleton as a piece.
//!
//! That one call compares the number with the bones that are there. For one
//! past them it gives a bone whose name is 0, the name the title itself takes
//! there for a thing fixed to no bone.
//!
//! GPL-3.0-or-later.

use std::sync::Once;
use std::sync::atomic::AtomicUsize;

use super::Fix;

use super::{acted, own, read};

/// The title's `bone(skeleton, i32 number, &mut u32)`.
pub(super) static BONE: AtomicUsize = AtomicUsize::new(0);

/// In a skeleton: how many pieces, and their addresses; in a piece: how many
/// bones.
pub(super) const PIECES: usize = 0x14;
pub(super) const FIRST: usize = 0x18;
pub(super) const BONES: usize = 0x6C;

/// A bone without a name (+0x1C).
static NO_BONE: [u8; 80] = [0; 80];

/// In place of the question to the first half.
pub(super) extern "system" fn bone(skeleton: usize, number: i32, whole: *mut u32) -> *const u8 {
    // SAFETY: the skeleton the title asks, on its own thread.
    if !unsafe { has(skeleton, number) } {
        static SEEN: Once = Once::new();
        acted(&SEEN, Fix::BrokenHalves);
        // SAFETY: the title's own variable, which its function clears first.
        unsafe { whole.write(0) };
        return NO_BONE.as_ptr();
    }
    // SAFETY: the title's function, with its own arguments.
    let bone: extern "system" fn(usize, i32, *mut u32) -> *const u8 =
        unsafe { std::mem::transmute(own(&BONE)) };
    bone(skeleton, number, whole)
}

/// Whether the skeleton has a bone of this number.
///
/// # Safety
/// `skeleton` is null or a skeleton whose pieces, up to its count, are there.
pub(super) unsafe fn has(skeleton: usize, number: i32) -> bool {
    let Ok(mut left) = u32::try_from(number) else {
        return false;
    };
    if skeleton == 0 {
        return false;
    }
    // SAFETY: by this function's contract.
    unsafe {
        for piece in 0..usize::try_from(read::<i32>(skeleton + PIECES)).unwrap_or(0) {
            let bones = u32::from(read::<u16>(
                read::<usize>(skeleton + FIRST + 8 * piece) + BONES,
            ));
            if left < bones {
                return true;
            }
            left -= bones;
        }
    }
    false
}
