//! Reflections reset: buffers two lists share are freed once.
//!
//! The reflections keep three tile buffers and their views in one pair of
//! arrays and three more in a second pair. Where the reflections run at the
//! screen's resolution (the Ultra level) the title's set-up puts the second
//! pair's pointers in the first as well, and its teardown, at each frame reset
//! and at the end, deletes what both hold: every object twice. The teardown
//! skips a null entry, so the first pair's copies are cleared before it runs.
//!
//! GPL-3.0-or-later.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::{own, stop};

/// Pointers in each array.
pub(super) const ENTRIES: usize = 3;
pub(super) type Pointers = [AtomicU64; ENTRIES];

/// The addresses of the arrays: `[first, second]` for buffers and for views.
#[derive(Clone, Copy, Debug)]
pub(super) struct At {
    pub buffers: [usize; 2],
    pub views: [usize; 2],
}

pub(super) static AT: OnceLock<At> = OnceLock::new();
/// The teardown's displaced entry, set by its detour.
pub(super) static DESTROY: AtomicUsize = AtomicUsize::new(0);

/// Clears every entry of `first` that `second` holds too; how many.
pub(super) fn clear_shared(first: &Pointers, second: &Pointers) -> usize {
    let mut cleared = 0;
    for (first, second) in first.iter().zip(second) {
        let pointer = first.load(Ordering::Acquire);
        if pointer != 0 && pointer == second.load(Ordering::Acquire) {
            first.store(0, Ordering::Release);
            cleared += 1;
        }
    }
    cleared
}

/// In place of the teardown `void()`.
pub(super) extern "system" fn destroy() {
    let Some(at) = AT.get() else {
        stop("its addresses are not set")
    };
    let mut cleared = 0;
    for [first, second] in [at.buffers, at.views] {
        // SAFETY: two arrays of three aligned pointers of the verified image;
        // the title is about to free and clear them on this thread.
        cleared +=
            unsafe { clear_shared(&*(first as *const Pointers), &*(second as *const Pointers)) };
    }
    if cleared != 0 {
        crate::log::info!(
            cleared,
            "title faults: shared reflection buffers are freed once"
        );
    }
    // SAFETY: the teardown as the title wrote it, no argument and no result.
    let destroy: extern "system" fn() =
        unsafe { std::mem::transmute::<usize, extern "system" fn()>(own(&DESTROY)) };
    destroy();
}
