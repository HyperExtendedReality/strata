//! Model slots (`STRATA_FIX_MODEL_SLOTS`): as the world loads, one thread at a time
//! changes a slot of a model pool.
//!
//! The title gives the slots to eight jobs, 32 at a time (`+0x2677460`), and each
//! slot's work (`+0x5247960`) changes what the slots share with no lock. Where all
//! eight really run at once, on a processor with many cores, two of them write one
//! entry and the game ends while it loads.
//!
//! The work goes through one lock. Its own calls of itself pass. The seven jobs
//! that would only wait for the lock end at once, and the thread that started
//! them, which takes slots as they do, does all. A slot with nothing to do is
//! passed over without the lock. GPL-3.0-or-later.

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use super::{Change, Guard};
use crate::detour::far_jump;

/// The work on a slot: eight pushes and `sub rsp, 48h`.
const WORK: (usize, [u8; 16]) = (
    0x524_7960,
    [
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC,
        0x48,
    ],
);
/// Its first question, whether the slot's bit is set, and its end if it is not.
const QUESTION: (usize, [u8; 40]) = (
    0x524_7970,
    [
        0x48, 0x8B, 0x05, 0x61, 0x53, 0x56, 0x02, 0x41, 0x89, 0xCC, 0x41, 0xC1, 0xEC, 0x05, 0x42,
        0x8B, 0x04, 0xA0, 0x0F, 0xA3, 0xC8, 0x72, 0x11, 0x48, 0x83, 0xC4, 0x48, 0x5B, 0x5D, 0x5F,
        0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0xC3,
    ],
);
/// Where the address of those bits is.
const BITS: usize = 0x77A_CCD8;
/// The job, whole.
const JOB: (usize, [u8; 81]) = (
    0x267_7460,
    [
        0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0x41, 0x10, 0x48, 0x89, 0xCE, 0xBF,
        0x20, 0x00, 0x00, 0x00, 0xF0, 0x0F, 0xC1, 0x38, 0x8B, 0x05, 0x57, 0xE8, 0x05, 0x05, 0x39,
        0xC7, 0x73, 0x1F, 0x8D, 0x5F, 0x20, 0x39, 0xD8, 0x0F, 0x42, 0xD8, 0x39, 0xDF, 0x73, 0x0D,
        0x89, 0xF9, 0xE8, 0xCC, 0x04, 0xBD, 0x02, 0xFF, 0xC7, 0x39, 0xFB, 0x75, 0xF3, 0x48, 0x8B,
        0x46, 0x10, 0xEB, 0xCE, 0x48, 0x8B, 0x46, 0x18, 0xF0, 0xFF, 0x00, 0xB0, 0x01, 0x48, 0x83,
        0xC4, 0x20, 0x5B, 0x5F, 0x5E, 0xC3,
    ],
);
/// In what a job is given: how many of them have ended.
const ENDED: usize = 0x18;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static SLOT_BITS: AtomicUsize = AtomicUsize::new(0);
static ONE: Mutex<()> = Mutex::new(());

thread_local! {
    /// Whether this thread is in the work already.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// Runs `work` while no other thread does; a call from inside it goes through.
fn alone(work: impl FnOnce()) {
    if INSIDE.get() {
        return work();
    }
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    INSIDE.set(true);
    work();
    INSIDE.set(false);
}

/// # Safety
/// `bits` is 0 or the address of a pointer to a bit for each slot.
unsafe fn idle(bits: usize, slot: u32) -> bool {
    if bits == 0 {
        return false;
    }
    // SAFETY: by contract; what the work itself reads first.
    let word = unsafe {
        let words = (bits as *const *const u32).read_volatile();
        words.add(slot as usize / 32).read_volatile()
    };
    word >> (slot % 32) & 1 == 0
}

unsafe extern "system" fn work(slot: u32) {
    // SAFETY: the title's bits, as `guard` set them.
    if unsafe { idle(SLOT_BITS.load(Ordering::Relaxed), slot) } {
        return;
    }
    // SAFETY: stored before the jump to here was written.
    let original: extern "system" fn(u32) =
        unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    alone(|| original(slot));
}

/// In place of the job: it has ended, and took no slot.
unsafe extern "system" fn job(given: usize) -> u8 {
    // SAFETY: what the title gives each of the jobs; it waits for the count.
    let ended = unsafe { &*((given + ENDED) as *const *const AtomicU32).read() };
    ended.fetch_add(1, Ordering::SeqCst);
    1
}

pub(super) fn guard(base: usize) -> Guard {
    SLOT_BITS.store(base + BITS, Ordering::Relaxed);
    Guard {
        switch: "STRATA_FIX_MODEL_SLOTS",
        what: "eight threads that change one pool as the world loads",
        anchors: vec![(QUESTION.0, &QUESTION.1), (JOB.0, &JOB.1)],
        changes: vec![
            Change::detour(WORK.0, &WORK.1, work as *const () as usize, &ORIGINAL),
            Change::patch(JOB.0, &JOB_START, far_jump(job as *const () as usize)),
        ],
    }
}

/// What the jump to ours goes over.
const JOB_START: [u8; 14] = {
    let mut start = [0; 14];
    let mut i = 0;
    while i < 14 {
        start[i] = JOB.1[i];
        i += 1;
    }
    start
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_at_a_time_and_a_call_from_inside_goes_through() {
        static NOW: AtomicU32 = AtomicU32::new(0);
        static RAN: AtomicU32 = AtomicU32::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..200 {
                        alone(|| {
                            assert_eq!(NOW.fetch_add(1, Ordering::SeqCst), 0);
                            alone(|| {
                                RAN.fetch_add(1, Ordering::SeqCst);
                            });
                            NOW.fetch_sub(1, Ordering::SeqCst);
                        });
                    }
                });
            }
        });
        assert_eq!(RAN.load(Ordering::SeqCst), 1600);
    }

    #[test]
    fn a_slot_whose_bit_is_clear_has_nothing_to_do() {
        let words = [0u32, 1 << 5];
        let at = words.as_ptr();
        let bits = (&raw const at) as usize;
        // SAFETY: two words, 64 slots.
        unsafe {
            assert!(idle(bits, 5) && !idle(bits, 37) && idle(bits, 38));
            assert!(!idle(0, 5));
        }
    }

    #[test]
    fn a_job_counts_itself_as_ended() {
        let ended = AtomicU32::new(6);
        let given = [0usize, 0, 0, (&raw const ended) as usize];
        // SAFETY: laid out as the title does.
        assert_eq!(unsafe { job(given.as_ptr() as usize) }, 1);
        assert_eq!(ended.load(Ordering::SeqCst), 7);
    }
}
