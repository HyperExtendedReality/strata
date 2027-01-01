//! Detail points: the list of an object's extra points is cut to what its
//! reader has room for (`STRATA_FIX_DETAIL_POINTS`).
//!
//! Work that runs once a frame adds a point each time to a list of an object,
//! without a limit. Every half to whole second the update of the detail
//! distances goes through the list and empties it. For the object and for each
//! point it writes one distance for every camera, the main one and up to six
//! more, into 256 floats on its stack, and no place tests that they are
//! enough: a list grown at a high frame rate, or while the reader rests, runs
//! over the reader's own return address.
//!
//! Before the reader starts, a list longer than its room for the cameras of
//! this moment loses the oldest points. The reader looks for the nearest
//! distance; it then does so among the newest.
//!
//! GPL-3.0-or-later.

use std::sync::atomic::AtomicUsize;
use std::sync::{Once, OnceLock};

use super::Fix;

use super::{acted, own, read, stop};

/// The reader as it was, `u64(object)`.
pub(super) static READER: AtomicUsize = AtomicUsize::new(0);
/// The count of cameras beside the main one (u32).
pub(super) static CAMERAS: OnceLock<usize> = OnceLock::new();

/// The reader's room, in distances.
pub(super) const ROOM: u32 = 256;

/// In the object: how many points, and where they are.
pub(super) const COUNT: usize = 0x4CC;
pub(super) const POINTS: usize = 0x4D0;
/// A point: a position and a scale.
pub(super) const POINT: usize = 32;

/// In place of the reader.
pub(super) extern "system" fn update(object: usize) -> u64 {
    let Some(cameras) = CAMERAS.get() else {
        stop("its addresses are not set")
    };
    // SAFETY: a global of the verified image, and the object whose list the
    // title is about to read and empty, on the same thread.
    if unsafe { cut(object, most(read(*cameras))) } {
        static FIRST: Once = Once::new();
        acted(&FIRST, Fix::DetailPoints);
    }
    // SAFETY: the title's reader, with its own argument.
    let update: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(own(&READER)) };
    update(object)
}

/// The most points that fit beside the object itself. Without a further
/// camera the title can still write a second distance for each.
pub(super) fn most(cameras: u32) -> u32 {
    (ROOM / cameras.saturating_add(1).max(2)).saturating_sub(1)
}

/// Lets the oldest points past `most` go.
///
/// # Safety
/// `object` has a list of [`COUNT`] points at [`POINTS`] that nobody else uses
/// now.
pub(super) unsafe fn cut(object: usize, most: u32) -> bool {
    // SAFETY: by this function's contract; the points kept lie in the list.
    unsafe {
        let count: u32 = read(object + COUNT);
        if count <= most {
            return false;
        }
        let points: usize = read(object + POINTS);
        let gone = (count - most) as usize;
        std::ptr::copy(
            (points + gone * POINT) as *const u8,
            points as *mut u8,
            most as usize * POINT,
        );
        ((object + COUNT) as *mut u32).write(most);
    }
    true
}
