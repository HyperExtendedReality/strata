//! Script end: the scripts' objects are collected until none is left when a
//! session ends (`STRATA_FIX_SCRIPT_END`).
//!
//! The collection of the scripts' objects says whether an object had work to
//! do at its end. Such an object, and all it names, is kept until that work is
//! done, and goes with the next collection. Where the title needs them all
//! gone it repeats the collection until none had. As a session ends it
//! collects once, then takes the store of the objects down.
//!
//! That one call repeats as the others do, [`MOST`] times at the most.
//!
//! GPL-3.0-or-later.

use std::sync::Once;
use std::sync::atomic::AtomicUsize;

use super::Fix;

use super::{acted, own};

/// The title's `u8 collect()`.
pub(super) static COLLECT: AtomicUsize = AtomicUsize::new(0);

/// Objects that make new ones at their end must not hold the end up for ever.
pub(super) const MOST: u32 = 64;

/// In place of the title's one collection; it does not look at the answer.
pub(super) extern "system" fn collect() -> u8 {
    // SAFETY: the title's function, no argument, where the title calls it.
    let once: extern "system" fn() -> u8 = unsafe { std::mem::transmute(own(&COLLECT)) };
    if until_none(|| once() != 0) > 1 {
        static FIRST: Once = Once::new();
        acted(&FIRST, Fix::ScriptEnd);
    }
    0
}

/// Runs `collect` until it had nothing to do; how many times it ran.
pub(super) fn until_none(mut collect: impl FnMut() -> bool) -> u32 {
    let mut ran = 1;
    while collect() && ran < MOST {
        ran += 1;
    }
    ran
}
