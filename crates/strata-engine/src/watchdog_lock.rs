//! A wait whose slot does not move backs off.
//! GPL-3.0-or-later.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const CALL: usize = 0xA7_C3EE;
const WAIT: usize = 0x6180;
const ORIGINAL: [u8; 5] = [0xE8, 0x8D, 0x9D, 0x58, 0xFF];
type Wait = unsafe extern "system" fn(usize, u32, *mut u64) -> u8;
static WAIT_FN: OnceLock<Wait> = OnceLock::new();

pub(super) fn install(hash: &str, base: usize) {
    if !std::env::var("STRATA_TITLE_WATCHDOG").is_ok_and(|s| s.trim() == "lock-retry") {
        return;
    }
    if !crate::RETAIL_BUILD.eq_ignore_ascii_case(hash) {
        crate::log::warn!("hook: lock retry unavailable for this build");
        return;
    }
    // SAFETY: this exact image is mapped before title execution. The
    // caller passes the semaphore, a count of one and a stack snapshot.
    let original = unsafe { std::mem::transmute::<usize, Wait>(base + WAIT) };
    if WAIT_FN.set(original).is_err() {
        return;
    }
    // SAFETY: the loader verifies the direct call and its destination.
    // No other call to the semaphore helper is redirected.
    match unsafe { crate::detour::call_site(base + CALL, &ORIGINAL, wait as *const () as usize) } {
        Ok(()) => crate::log::info!("hook: recursive lock retry backoff enabled"),
        Err(error) => crate::log::warn!(%error, "hook: lock retry not installed"),
    }
}

const LIMIT: u32 = 1024;

#[derive(Clone, Copy, Default)]
struct Retries {
    semaphore: usize,
    snapshot: u64,
    repeats: u32,
}

impl Retries {
    fn pause(&mut self, semaphore: usize, before: u64, after: u64, result: u8) -> bool {
        // The low seven bits are the slot, 127 requests a new one.
        if result != 0 || before != after || after & 127 == 127 {
            self.repeats = 0;
            return false;
        }
        if self.semaphore != semaphore || self.snapshot != after {
            *self = Self {
                semaphore,
                snapshot: after,
                repeats: 0,
            };
        }
        self.repeats += 1;
        if self.repeats < LIMIT {
            return false;
        }
        self.repeats = 0;
        true
    }
}

unsafe extern "system" fn wait(semaphore: usize, count: u32, snapshot: *mut u64) -> u8 {
    thread_local! { static RETRIES: Cell<Retries> = Cell::default(); }
    let original = WAIT_FN.get().expect("published before the call site");
    // SAFETY: the snapshot belongs to this caller's stack. Only the
    // original function reads or modifies the shared semaphore.
    let (before, result, after) = unsafe {
        let before = snapshot.read();
        let result = original(semaphore, count, snapshot);
        (before, result, snapshot.read())
    };
    let mut retries = RETRIES.get();
    let pause = retries.pause(semaphore, before, after, result);
    RETRIES.set(retries);
    if pause {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            crate::log::warn!(
                slot = after & 127,
                balance = (after as i64) >> 32,
                "watchdog: recursive lock retried {LIMIT} times with unchanged semaphore"
            );
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    result
}

#[test]
fn wrapper_forwards_the_count_result_and_changed_snapshot() {
    let rel = i32::from_le_bytes(ORIGINAL[1..].try_into().unwrap());
    assert_eq!((CALL + 5).wrapping_add_signed(rel as isize), WAIT);
    unsafe extern "system" fn mock(semaphore: usize, count: u32, word: *mut u64) -> u8 {
        // SAFETY: the test gives us a writable stack word.
        unsafe { word.write(semaphore as u64) };
        count as u8
    }
    assert!(WAIT_FN.set(mock).is_ok());
    let mut word = 7;
    // SAFETY: the mock accepts these arguments and lives through the test.
    assert_eq!(unsafe { wait(42, 1, &mut word) }, 1);
    assert_eq!(word, 42);
}

#[test]
fn retries_only_back_off_on_the_same_failed_wait_without_progress() {
    let mut retries = Retries::default();
    for _ in 1..LIMIT {
        assert!(!retries.pause(10, 3, 3, 0));
    }
    assert!(retries.pause(10, 3, 3, 0));
    for (addr, before, after, result) in [
        (20, 3, 3, 0),
        (10, 4, 4, 0),
        (10, 3, 5, 0),
        (10, 3, 3, 1),
        (10, 127, 127, 0),
    ] {
        retries = Retries::default();
        for _ in 1..LIMIT {
            assert!(!retries.pause(10, 3, 3, 0));
        }
        assert!(!retries.pause(addr, before, after, result));
        assert!(!retries.pause(10, 3, 3, 0));
    }
}
