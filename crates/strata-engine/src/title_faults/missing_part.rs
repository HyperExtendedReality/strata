//! Missing part: a deadly hit on something that is being taken away is left
//! out (`STRATA_FIX_MISSING_PART`).
//!
//! The function of a hit nobody survives needs the part of the object that
//! remembers who hit it last. It looks the part up, asks for it to be made
//! where it is missing, and uses the second answer without a look. The request
//! refuses an object that is marked to be removed, and the title then reads
//! through null. The work that deals such a hit later does the same just
//! before.
//!
//! Both now begin with the title's own lookup and request. Without the part
//! after them the function does not run: the object, on its way out, takes no
//! hit.
//!
//! GPL-3.0-or-later.

use std::sync::atomic::AtomicUsize;
use std::sync::{Once, OnceLock};

use super::Fix;

use super::{acted, own, read, stop};

/// Title addresses.
#[derive(Clone, Copy, Debug)]
pub(super) struct At {
    /// `part(u32 id)`, or null.
    pub part: usize,
    /// `void(maker, object, kind, part number, 1, 1, 1, 1, 5)`.
    pub request: usize,
    /// The pointer to the maker of parts.
    pub maker: usize,
}

pub(super) static AT: OnceLock<At> = OnceLock::new();
/// The two functions as they were.
pub(super) static HIT: AtomicUsize = AtomicUsize::new(0);
pub(super) static LATER: AtomicUsize = AtomicUsize::new(0);

/// In an object: its id and its kind (u16).
pub(super) const ID: usize = 0x9C;
pub(super) const KIND: usize = 0xC0;
/// The number of the part that remembers the last hit.
const LAST_HIT: u32 = 21;

/// In place of `void(object, u8, hit)`.
pub(super) extern "system" fn hit(object: usize, flag: u8, hit: usize) {
    if ready(object) {
        // SAFETY: the title's function, with its own arguments.
        let hit_it: extern "system" fn(usize, u8, usize) =
            unsafe { std::mem::transmute(own(&HIT)) };
        hit_it(object, flag, hit);
    }
}

/// In place of `void(kept)`: what was kept for the later hit, the object first.
pub(super) extern "system" fn later(kept: usize) {
    // SAFETY: the title reads the object at the same place first.
    if ready(unsafe { read(kept) }) {
        // SAFETY: the title's function, with its own argument.
        let later: extern "system" fn(usize) = unsafe { std::mem::transmute(own(&LATER)) };
        later(kept);
    }
}

fn ready(object: usize) -> bool {
    let Some(at) = AT.get() else {
        stop("its addresses are not set")
    };
    // SAFETY: the object the title is about to hit, on its own thread, and the
    // title's own two functions, called as it calls them there.
    let there = unsafe { has_part(at, object) };
    if !there {
        static FIRST: Once = Once::new();
        acted(&FIRST, Fix::MissingPart);
    }
    there
}

/// Whether `object` has the part, asked for once where it is missing.
///
/// # Safety
/// `at` names functions of those signatures and a readable pointer; `object`
/// is a live object of the title.
pub(super) unsafe fn has_part(at: &At, object: usize) -> bool {
    type Request = extern "system" fn(usize, usize, u32, u32, u8, u8, u8, u8, u32);
    // SAFETY: by this function's contract.
    unsafe {
        let part: extern "system" fn(u32) -> usize = std::mem::transmute(at.part);
        if part(read(object + ID)) != 0 {
            return true;
        }
        let request: Request = std::mem::transmute(at.request);
        request(
            read(at.maker),
            object,
            u32::from(read::<u16>(object + KIND)),
            LAST_HIT,
            1,
            1,
            1,
            1,
            5,
        );
        part(read(object + ID)) != 0
    }
}
