//! Sound output (`STRATA_FIX_SOUND_OUTPUT`): with some playback devices, as the
//! virtual ones of headset and mixer programs, Windows refuses the title's spatial
//! sound, its set-up (`+0x1E7F580`) answers 0 and the game runs without a sound.
//!
//! Then the set-up is asked once more with the title's own switch for stereo on.
//! If that fails too the switch goes back, and the title, which asks again every
//! 100 ms, is left to itself for two seconds. GPL-3.0-or-later.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::{Change, Guard};

/// Eight pushes: rbp, r15 to r12, rsi, rdi, rbx.
const SET_UP: (usize, &[u8]) = (
    0x1E7_F580,
    &[
        0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53,
    ],
);
/// The title's byte that has the set-up choose stereo.
const STEREO: usize = 0x9AE_A534;
/// In what the title sets up: how many streams and how many rings there are.
/// Its clean-up after a failure leaves both 0; with rings left another try would
/// free their memory twice.
const STREAMS: usize = 0x4FC;
const RINGS: usize = 0x52C;
const PAUSE: Duration = Duration::from_secs(2);

static BASE: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// When the last second try failed.
static FAILED: Mutex<Option<Instant>> = Mutex::new(None);

/// `(what is set up, device, headphones, device changed, settings) -> 1 or 0`;
/// the answer is the low byte.
type SetUp = unsafe extern "system" fn(usize, usize, u32, u32, usize) -> u32;

/// Asks `again` with `stereo` set, if it is not and the last failure is not
/// recent. The switch stays on only when that worked.
fn in_stereo(
    stereo: &AtomicBool,
    failed: &Mutex<Option<Instant>>,
    now: Instant,
    again: impl FnOnce() -> u32,
) -> u32 {
    // Another thread in here is at the same.
    let mut failed = match failed.try_lock() {
        Ok(failed) => failed,
        Err(std::sync::TryLockError::Poisoned(failed)) => failed.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return 0,
    };
    let recent = failed.is_some_and(|at| now.saturating_duration_since(at) < PAUSE);
    if recent || stereo.swap(true, Ordering::AcqRel) {
        return 0;
    }
    let answer = again();
    if answer & 0xFF == 0 {
        stereo.store(false, Ordering::Release);
        *failed = Some(now);
    } else {
        *failed = None;
    }
    answer
}

unsafe extern "system" fn set_up(
    what: usize,
    device: usize,
    headphones: u32,
    changed: u32,
    settings: usize,
) -> u32 {
    // SAFETY: the title's own function and arguments, its byte, which holds 0 or
    // 1, and two counts of what it sets up.
    unsafe {
        let own: SetUp = std::mem::transmute(ORIGINAL.load(Ordering::Acquire));
        let answer = own(what, device, headphones, changed, settings);
        if answer & 0xFF != 0 {
            *FAILED.lock().unwrap_or_else(PoisonError::into_inner) = None;
            return answer;
        }
        let left = |at: usize| ((what + at) as *const u32).read_unaligned();
        let byte = (BASE.load(Ordering::Relaxed) + STEREO) as *mut u8;
        if what == 0 || device == 0 || left(STREAMS) != 0 || left(RINGS) != 0 || *byte > 1 {
            return answer;
        }
        let stereo = AtomicBool::from_ptr(byte.cast());
        let second = in_stereo(stereo, &FAILED, Instant::now(), || {
            own(what, device, headphones, changed, settings)
        });
        if second & 0xFF != 0 {
            crate::log::info!("sound: Windows refused spatial sound here; it plays in stereo");
            return second;
        }
        answer
    }
}

pub(super) fn guard(base: usize) -> Guard {
    BASE.store(base, Ordering::Relaxed);
    let hook = set_up as *const () as usize;
    Guard {
        switch: "STRATA_FIX_SOUND_OUTPUT",
        what: "no sound where Windows refuses spatial sound",
        anchors: Vec::new(),
        changes: vec![Change::detour(SET_UP.0, SET_UP.1, hook, &ORIGINAL)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_stays_only_where_it_works_and_a_failure_is_not_repeated_at_once() {
        let (stereo, failed) = (AtomicBool::new(false), Mutex::new(None));
        let now = Instant::now();
        let seen = || {
            assert!(stereo.load(Ordering::Relaxed), "asked with the switch on");
            0x100
        };
        assert_eq!(in_stereo(&stereo, &failed, now, seen), 0x100);
        assert!(!stereo.load(Ordering::Relaxed));
        let soon = now + PAUSE / 2;
        assert_eq!(in_stereo(&stereo, &failed, soon, || unreachable!()), 0);
        assert_eq!(in_stereo(&stereo, &failed, now + PAUSE, || 1), 1);
        assert!(stereo.load(Ordering::Relaxed));
        assert_eq!(
            in_stereo(&stereo, &failed, now + PAUSE, || unreachable!()),
            0
        );
    }
}
