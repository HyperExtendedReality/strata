//! Batch list (`STRATA_FIX_BATCH_LIST`): the list of the batches in which a
//! frame's visible things came stays within its room.
//!
//! Each visibility job puts what it found into the scene's queue
//! (`+0x4F2AAD0`) and writes down where it lies, in a list of 5,500 whose end
//! no line compares with. A job that comes after them looks for a free place on
//! the count itself and never finds one. (The queue has more room through
//! `STRATA_FIX_SCENE_QUEUE`; this list did not.)
//!
//! A batch that finds no place is left out: its things are not drawn in that
//! frame. GPL-3.0-or-later.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};

use super::{Change, Guard};

/// `push rsi; push rdi; push rbx; sub rsp, 20h`.
const ADD: (usize, &[u8]) = (0x4F2_AAD0, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20]);
/// The queue's next place, which a job's settings name at [`NEXT_AT`].
const NEXT: usize = 0x957_F170;
const NEXT_AT: usize = 0x2_8578;
/// The list, 16 bytes each, and how many are in it, right behind.
const LIST: usize = 0x93F_6820;
const USED: usize = 0x940_BFE0;
const MOST: usize = (USED - LIST) / 16;
const _: () = assert!(MOST == 5_500);

static BASE: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// Calls that are under way: each may take a place.
static UNDER_WAY: AtomicUsize = AtomicUsize::new(0);
static LEFT_OUT: AtomicUsize = AtomicUsize::new(0);

/// A place held for one call.
struct Place<'a>(&'a AtomicUsize);

impl<'a> Place<'a> {
    /// Held before the count is read, so that whoever reads last counts all
    /// others: those done are in the list, the rest here.
    fn take(under_way: &'a AtomicUsize, used: impl Fn() -> usize) -> Option<Self> {
        let others = under_way.fetch_add(1, SeqCst);
        let place = Place(under_way);
        (used().saturating_add(others) < MOST).then_some(place)
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

type Add = unsafe extern "system" fn(*const usize, *mut u32) -> usize;

unsafe extern "system" fn add(job: *const usize, batch: *mut u32) -> usize {
    let base = BASE.load(Relaxed);
    // SAFETY: the title's function with its own arguments; the job's first word
    // is its settings, the batch's second how many things it holds, both of
    // which the function reads itself; the count is the title's and aligned.
    unsafe {
        let own: Add = std::mem::transmute(ORIGINAL.load(SeqCst));
        let found = batch.add(1);
        let of_the_scene = *((*job + NEXT_AT) as *const usize) == base + NEXT;
        if !of_the_scene || *found == 0 {
            return own(job, batch);
        }
        let used = || AtomicU32::from_ptr((base + USED) as *mut u32).load(SeqCst) as usize;
        let place = Place::take(&UNDER_WAY, used);
        if place.is_none() {
            if LEFT_OUT.fetch_add(1, Relaxed) == 0 {
                crate::log::warn!(
                    "batch list: its {MOST} places are full; what comes after is not drawn in such a frame"
                );
            }
            // With none in it the function does nothing.
            *found = 0;
        }
        own(job, batch)
    }
}

pub(super) fn guard(base: usize) -> Guard {
    BASE.store(base, Relaxed);
    Guard {
        switch: "STRATA_FIX_BATCH_LIST",
        what: "a frame with more batches than their list has room for",
        anchors: Vec::new(),
        changes: vec![Change::detour(
            ADD.0,
            ADD.1,
            add as *const () as usize,
            &ORIGINAL,
        )],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_place_goes_to_one() {
        let under_way = AtomicUsize::new(0);
        let used = || MOST - 1;
        let first = Place::take(&under_way, used);
        assert!(first.is_some());
        assert!(Place::take(&under_way, used).is_none());
        drop(first);
        assert!(Place::take(&under_way, used).is_some());
        assert!(Place::take(&under_way, || MOST).is_none());
        assert_eq!(under_way.load(SeqCst), 0);
    }

    #[test]
    fn places_are_never_given_twice() {
        let (under_way, used) = (AtomicUsize::new(0), AtomicUsize::new(MOST - 100));
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..1000 {
                        let place = Place::take(&under_way, || used.load(SeqCst));
                        if place.is_some() {
                            used.fetch_add(1, SeqCst);
                        }
                    }
                });
            }
        });
        assert!(used.load(SeqCst) <= MOST);
    }
}
