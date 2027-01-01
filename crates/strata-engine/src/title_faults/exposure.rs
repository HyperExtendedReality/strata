//! Exposure wait: the brightness histogram's three programs run one after the
//! other (`STRATA_FIX_EXPOSURE_WAIT`).
//!
//! The title measures the picture's brightness with three dispatches in one
//! list: clear two buffers, count the picture into them, work out the average
//! from them. It asks for the buffers' write state once, before the first, and
//! for nothing on them after it, so the GPU may count while it still clears
//! and average while it still counts. Its other passes of the same kind ask
//! again between two such programs, and that second request of the state a
//! buffer is already in is what the title turns into a wait for its writes.
//! The calls of the second and the third dispatch make the missing requests,
//! by the title's own function and on those two buffers only; the title hands
//! them on with the dispatch, as its own.
//!
//! GPL-3.0-or-later.

use std::sync::OnceLock;

use super::{read, stop};

/// Unordered access, on every part of the buffer: what the title asks for.
const WRITTEN: u16 = 0x105;
/// The context's mark the title sets before each request and dispatch.
const DIRTY: usize = 0x1_21a4;

/// Title addresses.
#[derive(Clone, Copy, Debug)]
pub(super) struct At {
    /// `void(context, x, y, z)`.
    pub dispatch: usize,
    /// `void(context, u8 now, resource, &range, u16 state)`.
    pub request: usize,
    /// The pointers to the views of the two histogram buffers.
    pub views: [usize; 2],
    /// The count of resources the title follows (u16).
    pub followed: usize,
}

pub(super) static AT: OnceLock<At> = OnceLock::new();

/// The part of a resource a view covers, as the title passes it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Range {
    first: u32,
    planes: u16,
}

/// In place of the title's dispatch at the two calls.
pub(super) extern "system" fn dispatch(context: usize, x: u32, y: u32, z: u32) {
    let Some(at) = AT.get() else {
        stop("its addresses are not set")
    };
    // SAFETY: the verified image's own functions and globals, called on the
    // thread that records `context`, where the title makes the same requests.
    unsafe { after_writes(at, context, x, y, z) };
}

/// Asks for the write state of both buffers again, then dispatches.
///
/// # Safety
/// `at` names functions of those signatures and readable globals; `context`
/// is the context the calling thread records.
pub(super) unsafe fn after_writes(at: &At, context: usize, x: u32, y: u32, z: u32) {
    // SAFETY: by this function's contract; the tests on a view and its
    // resource are the ones the title makes before each request.
    unsafe {
        let request: extern "system" fn(usize, u8, usize, *const Range, u16) =
            std::mem::transmute(at.request);
        for view in at.views {
            let view: usize = read(view);
            let resource: usize = read(view + 8);
            if resource == 0
                || read::<u16>(resource + 0x12).wrapping_sub(1) >= read::<u16>(at.followed)
            {
                continue;
            }
            let range = Range {
                first: std::ptr::read_unaligned((view + 0x12) as *const u32),
                planes: read(view + 0x16),
            };
            ((context + DIRTY) as *mut u8).write(1);
            request(context, 1, resource, &range, WRITTEN);
        }
        let dispatch: extern "system" fn(usize, u32, u32, u32) = std::mem::transmute(at.dispatch);
        dispatch(context, x, y, z);
    }
}
