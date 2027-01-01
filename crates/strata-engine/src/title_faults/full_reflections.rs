//! Full reflections: traced at the picture's size, their last passes get the
//! tiles of that size (`STRATA_FIX_FULL_REFLECTIONS`).
//!
//! The level Ultra of indirect light traces the reflections at the picture's
//! size, the others at half of it. Each frame the title sorts the picture's
//! tiles, 16 by 16 pixels, into lists. A list for the half size has a tile once,
//! at its place in the half; one for the full size has it at its place in the
//! picture, with four groups of 8 by 8. A buffer of arguments has the groups of
//! both, two entries each. Whoever runs over a list asks one function of the
//! title which size it is and takes entries from it.
//!
//! Two places do not ask. The two filters of the main view always take the lists
//! and the entries of the half size, and the resolve on water the entry of the
//! half size, which nobody fills at the full one: it then does not run at all.
//! The programs of all three do ask, and want four groups a tile. So at Ultra
//! the filters went over a quarter of the tiles, at the wrong place.
//!
//! Now both ask as the rest does. The programs have a fault of their own at
//! that size, which the shader row `repair-full-reflections` corrects.
//!
//! GPL-3.0-or-later.

use std::sync::{Once, OnceLock};

use super::Fix;

use super::{acted, read, stop};

/// Title addresses.
#[derive(Clone, Copy, Debug)]
pub(super) struct At {
    /// `bool()`: the reflections of the thread's view are smaller than the picture.
    pub halved: usize,
    /// The pointers to the lists of the two filters for the half size.
    pub half: [usize; 2],
    /// The same for the full size.
    pub full: [usize; 2],
    /// `void(context, arguments, u32 offset)`: groups by the arguments.
    pub groups: usize,
}

pub(super) static AT: OnceLock<At> = OnceLock::new();

/// From an entry of the arguments to that of the other size: two of 32 bytes
/// each. The main view's buffer has the half size first, a view's own the full.
const OTHER_SIZE: u32 = 0x40;

fn at() -> &'static At {
    AT.get()
        .unwrap_or_else(|| stop("its addresses are not set"))
}

/// The list of tiles for the filter of `turn`, 0 or 1.
pub(super) extern "system" fn list(turn: usize) -> usize {
    // SAFETY: the verified image's own function and globals, on the thread
    // that records the filters.
    unsafe { tiles(at(), turn) }
}

/// In place of the title's call at the two places that name the half size.
pub(super) extern "system" fn groups(context: usize, arguments: usize, offset: u32) {
    // SAFETY: as in `list`; the title's own arguments, but for the entry.
    unsafe { run(at(), context, arguments, offset) }
}

/// Whether the thread's view has reflections as large as the picture.
///
/// # Safety
/// `at` names a function of that signature.
unsafe fn whole(at: &At) -> bool {
    // SAFETY: by this function's contract.
    let halved: extern "system" fn() -> bool = unsafe { std::mem::transmute(at.halved) };
    if halved() {
        return false;
    }
    static FIRST: Once = Once::new();
    acted(&FIRST, Fix::FullReflections);
    true
}

/// # Safety
/// `at` names a function of that signature and readable pointers.
pub(super) unsafe fn tiles(at: &At, turn: usize) -> usize {
    // SAFETY: by this function's contract.
    unsafe {
        let lists = if whole(at) { at.full } else { at.half };
        read(lists[turn])
    }
}

/// # Safety
/// `at` names functions of those signatures, which take the arguments.
pub(super) unsafe fn run(at: &At, context: usize, arguments: usize, offset: u32) {
    // SAFETY: by this function's contract.
    unsafe {
        let groups: extern "system" fn(usize, usize, u32) = std::mem::transmute(at.groups);
        groups(
            context,
            arguments,
            if whole(at) {
                offset ^ OTHER_SIZE
            } else {
                offset
            },
        );
    }
}

/// The stub, called in place of `mov rax, [r12+r14*8]; mov r15d, edx`: `r14`
/// the turn. It leaves what `list` gives in `rax`, and `edx` as it was. The
/// title reads no other register a call may change before it sets it.
pub(super) fn stub(list: usize) -> Vec<u8> {
    let mut code = vec![
        0x41, 0x89, 0xD7, // mov r15d, edx
        0x4C, 0x89, 0xF1, // mov rcx, r14
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 28h
        0xFF, 0x15, 8, 0, 0, 0, // call [24]
        0x48, 0x83, 0xC4, 0x28, // add rsp, 28h
        0x44, 0x89, 0xFA, // mov edx, r15d
        0xC3, // ret
    ];
    assert_eq!(code.len(), 24);
    code.extend_from_slice(&(list as u64).to_le_bytes());
    code
}
