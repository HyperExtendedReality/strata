//! Half placed: an entry of the pool of placed things counts as there once it
//! is made, not before (`STRATA_FIX_HALF_PLACED`).
//!
//! The pool (its address) has a word for each place: the next free place, or a
//! mark for "taken". Whoever goes through the pool goes by the marks. The
//! maker takes a free place and marks it, then makes the entry: that sets the
//! address at +0xC38 to 0 and a little later to the entry's own flag byte. The
//! step that clears the world after a jump runs beside the step that places
//! things and writes through that address without a test; in that moment it
//! writes to 0 and the game ends.
//!
//! The mark goes from its place to the maker's last step, a store of the
//! entry's number in the entry: [`ready`] does the store, then the mark. In
//! between the place is neither free nor taken, so nobody else touches it.
//!
//! GPL-3.0-or-later.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use super::stop;

/// The pool's fields: how many places, their words, the mark.
const PLACES: usize = 0x0C;
const WORDS: usize = 0x28;
const TAKEN: usize = 0x30;

/// The title's addresses the last step needs.
#[derive(Clone, Copy, Debug)]
pub(super) struct At {
    /// The pool's address is here.
    pub(super) pool: usize,
    /// The title's last step, `void(u64 *number, u64 value)`.
    pub(super) store: usize,
}

pub(super) static AT: OnceLock<At> = OnceLock::new();

/// In place of the maker's last step.
pub(super) extern "system" fn ready(number: *mut u64, place: u64) {
    let Some(at) = AT.get() else {
        stop("its addresses are not set")
    };
    // SAFETY: the title's own function with its own arguments, then the pool
    // the maker has just taken `place` from.
    if !unsafe { finish(at, number, place) } {
        crate::log::error!("title faults: {place} is no place of the pool");
    }
}

/// The last step, then the mark of `place`; false if the pool has no such place.
///
/// # Safety
/// `at` names a pool's address and a function `void(u64 *, u64)` that may run
/// with `number` and `place`; the word of `place` is the caller's alone.
pub(super) unsafe fn finish(at: &At, number: *mut u64, place: u64) -> bool {
    // SAFETY: by this function's contract.
    unsafe {
        let store: extern "system" fn(*mut u64, u64) = std::mem::transmute(at.store);
        store(number, place);
        let pool = *(at.pool as *const usize);
        if place >= u64::from(*((pool + PLACES) as *const u32)) {
            return false;
        }
        let word = *((pool + WORDS) as *const usize) + 4 * place as usize;
        // Release: whoever sees the mark sees the whole entry.
        (*(word as *const AtomicU32)).fetch_or(*((pool + TAKEN) as *const u32), Ordering::Release);
    }
    true
}
