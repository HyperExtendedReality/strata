//! No model key: an object without a model is not looked up among the loaded
//! models (`STRATA_FIX_NO_MODEL_KEY`).
//!
//! An object names its model by a number of 22 bits (+0x5C), all ones for "no
//! model"; the title makes the loader's key from it, again all ones for none.
//! The loop over the visible objects that have nothing to draw yet asks the
//! loader about that key at once. The loader takes one off it and reads its
//! table there, for "none" 16 GB behind the table's start. The loop's sibling
//! and three more places ask only for an object that has a model.
//!
//! In that one call "none" is not known to the loader, and the loop goes on
//! as for every model that is not: it marks the object and takes the next.
//!
//! GPL-3.0-or-later.

use std::sync::Once;
use std::sync::atomic::AtomicUsize;

use super::Fix;

use super::{acted, own};

/// The title's `u8 known(u32 key)`.
pub(super) static KNOWN: AtomicUsize = AtomicUsize::new(0);

/// The part of a key that names the model; all ones is none.
const MODEL: u32 = 0x0FFF_FFFF;

/// In place of the title's question for that loop.
pub(super) extern "system" fn known(key: u32) -> u8 {
    if !names_a_model(key) {
        static FIRST: Once = Once::new();
        acted(&FIRST, Fix::NoModelKey);
        return 0;
    }
    // SAFETY: the title's function, with its own argument.
    let known: extern "system" fn(u32) -> u8 = unsafe { std::mem::transmute(own(&KNOWN)) };
    known(key)
}

pub(super) fn names_a_model(key: u32) -> bool {
    key & MODEL != MODEL
}
