//! Reset pass: a frame reset before a pass was set up leaves the pass alone
//! (`STRATA_FIX_RESET_PASS`).
//!
//! One of the callbacks of a frame reset makes the pipeline states of a pass
//! again, from the format of a render target and from an effect. It reads both
//! without a look. The pass's own start loads the effect and then calls the
//! same function, so a reset that comes before it finds nothing and ends the
//! title.
//!
//! With either missing the function does not run; the start makes the states
//! when it comes.
//!
//! GPL-3.0-or-later.

use std::sync::atomic::AtomicUsize;
use std::sync::{Once, OnceLock};

use super::Fix;

use super::{acted, own, read, stop};

/// The function as it was.
pub(super) static STATES: AtomicUsize = AtomicUsize::new(0);
/// The pointers to the target and to the effect.
pub(super) static AT: OnceLock<[usize; 2]> = OnceLock::new();

/// In place of `void()`.
pub(super) extern "system" fn states() {
    let Some(at) = AT.get() else {
        stop("its addresses are not set")
    };
    // SAFETY: two pointers of the verified image.
    if unsafe { !both_there(*at) } {
        static FIRST: Once = Once::new();
        return acted(&FIRST, Fix::ResetPass);
    }
    // SAFETY: the title's function, no argument.
    let states: extern "system" fn() = unsafe { std::mem::transmute(own(&STATES)) };
    states();
}

/// # Safety
/// `at` are two readable pointers.
pub(super) unsafe fn both_there(at: [usize; 2]) -> bool {
    // SAFETY: by this function's contract.
    at.iter().all(|&at| unsafe { read::<usize>(at) } != 0)
}
