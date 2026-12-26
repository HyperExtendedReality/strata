//! A guard for the supported build against repairs that repeat on a vehicle
//! with nothing to repair.
//!
//! The title's `SET_VEHICLE_FIXED` (`+0x4a9d780`) does not look whether the
//! vehicle is damaged: every call puts its parts and its skeleton back as new
//! and clears a state in the task of the player who sits in it. The game's
//! own scripts call it now and then. The automatic repair of a mod menu calls
//! it all the time, damaged or not; with the phone open in a car, the phone
//! and the arm that holds it then jump to another pose for one frame at every
//! call.
//!
//! From the fourth call of a row on (the same vehicle, each at most two
//! seconds after the one before) a repair is left out while the engine, the
//! body and the tank read as whole. The first three, a call for another
//! vehicle and a call for a damaged one always reach the title. One a minute
//! does as well, for damage those three do not show.
//!
//! A possible fix: players report the jump with such a menu, gone with its
//! option off and back with it on. Which step of the repair drops the pose is
//! not known.
//!
//! Off with `STRATA_VEHICLE_REPAIR_GUARD=0`. `STRATA_TEST_REPAIR_MS=500` does what
//! such a menu does, to see the jump without one ([`test_tick`]). RVAs are
//! from the preferred base `0x140000000`; the image's BLAKE3 hash is checked,
//! and the first bytes of each function before anything uses it.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// The first 16 hex digits of the supported build's BLAKE3 hash.
const KNOWN_BUILD: &str = "b99f876b74d4a77f";

/// The repair the script native calls, of a script handle.
const REPAIR: usize = 0x04a9_d780;
/// `sub rsp, 0x38` / `mov rax, [rcx]`: nothing in it branches or is
/// addressed relative to `rip`.
const REPAIR_ENTRY: [u8; 7] = [0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0x01];
/// The vehicle a script handle names, null for none.
const VEHICLE: usize = 0x00d3_5050;
const VEHICLE_ENTRY: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
/// What the natives for the engine's, the body's and the tank's health
/// answer: 1 when whole.
const HEALTH: [(usize, &[u8]); 3] = [
    (
        0x0173_3d60,
        &[
            0x48, 0x83, 0xec, 0x38, 0xc5, 0xf8, 0x10, 0x01, 0x48, 0x8d, 0x4c, 0x24, 0x20, 0xba,
            0xe0, 0xb0, 0x47, 0xc6,
        ],
    ),
    (0x01a9_c9c0, &[0x56, 0x57, 0x48, 0x81, 0xec, 0xa8, 0, 0, 0]),
    (
        0x04aa_a890,
        &[
            0x48, 0x83, 0xec, 0x38, 0xc5, 0xf8, 0x10, 0x01, 0x48, 0x8d, 0x4c, 0x24, 0x20, 0xba,
            0xcc, 0x72, 0x5b, 0x1a,
        ],
    ),
];

/// What [`REPAIR`] goes on to with the vehicle itself.
const REPAIR_VEHICLE: usize = 0x01d1_b1c0;
const REPAIR_VEHICLE_ENTRY: [u8; 14] = [
    0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0x8b, 0x89, 0x9c, 0, 0, 0,
];

/// A script handle: a pointer and what goes with it.
type Handle = [u64; 2];

/// Two calls belong to one row if at most this long apart.
const ROW_MS: u64 = 2_000;
/// So many calls of a row always reach the title.
const FREE_CALLS: u32 = 3;
/// A vehicle that reads as whole is still repaired this often.
const REFRESH_MS: u64 = 60_000;
/// Health from here on is whole.
const WHOLE: f32 = 0.999;
/// Rows said in the log, at most.
const MOST_SAID: u32 = 8;

static BASE: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static ROW: Mutex<Row> = Mutex::new(Row::new());
/// The address of [`REPAIR_VEHICLE`] and the milliseconds between two
/// repairs of [`test_tick`]; unset without `STRATA_TEST_REPAIR_MS`.
static TEST: OnceLock<(usize, u64)> = OnceLock::new();

/// The repairs of one vehicle that follow each other closely.
struct Row {
    vehicle: usize,
    calls: u32,
    last_ms: u64,
    /// When one last reached the title.
    repaired_ms: u64,
    left_out: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Answer {
    Repair,
    /// The first one left out of a row, after so many milliseconds.
    FirstLeftOut(u64),
    LeftOut,
}

impl Row {
    const fn new() -> Self {
        Self {
            vehicle: 0,
            calls: 0,
            last_ms: 0,
            repaired_ms: 0,
            left_out: false,
        }
    }

    /// What becomes of a repair of `vehicle` at `now` (ms); `whole` is only
    /// asked where it matters.
    fn answer(&mut self, vehicle: usize, now: u64, whole: impl FnOnce() -> bool) -> Answer {
        let gap = now.saturating_sub(self.last_ms);
        if self.vehicle != vehicle || self.calls == 0 || gap > ROW_MS {
            *self = Self {
                vehicle,
                calls: 0,
                last_ms: now,
                repaired_ms: now,
                left_out: false,
            };
        }
        self.last_ms = now;
        self.calls = self.calls.saturating_add(1);
        if self.calls <= FREE_CALLS
            || now.saturating_sub(self.repaired_ms) >= REFRESH_MS
            || !whole()
        {
            self.repaired_ms = now;
            return Answer::Repair;
        }
        if std::mem::replace(&mut self.left_out, true) {
            Answer::LeftOut
        } else {
            Answer::FirstLeftOut(gap)
        }
    }
}

fn guard_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| v.trim() == "0")
}

fn build_matches(blake3_hex: &str) -> bool {
    blake3_hex.to_ascii_lowercase().starts_with(KNOWN_BUILD)
}

fn whole(health: [f32; 3]) -> bool {
    // Not a number is not whole: the title repairs it.
    health.iter().all(|&h| h >= WHOLE)
}

/// `STRATA_TEST_REPAIR_MS`: 100 ms to a minute, none otherwise.
fn test_every(raw: Option<&str>) -> Option<u64> {
    raw.and_then(|v| v.trim().parse().ok())
        .filter(|ms| (100..=60_000).contains(ms))
}

/// Milliseconds since the first question.
fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    if !build_matches(blake3_hex) {
        return;
    }
    let is = |rva: usize, entry: &[u8]| {
        // SAFETY: code of the mapped image, by the caller's promise.
        let same =
            unsafe { std::slice::from_raw_parts((base + rva) as *const u8, entry.len()) } == entry;
        if !same {
            crate::log::warn!(
                "vehicle repair guard: the code at title+{rva:#x} is another; not used"
            );
        }
        same
    };
    if let Some(every) = test_every(std::env::var("STRATA_TEST_REPAIR_MS").ok().as_deref())
        && is(REPAIR_VEHICLE, &REPAIR_VEHICLE_ENTRY)
        && TEST.set((base + REPAIR_VEHICLE, every)).is_ok()
    {
        crate::log::warn!(
            "test: the vehicle the player sits in is repaired every {every} ms (STRATA_TEST_REPAIR_MS)"
        );
    }
    if !guard_enabled(std::env::var("STRATA_VEHICLE_REPAIR_GUARD").ok().as_deref()) {
        crate::log::info!("vehicle repair guard: off (STRATA_VEHICLE_REPAIR_GUARD=0)");
        return;
    }
    if !is(VEHICLE, &VEHICLE_ENTRY) || !HEALTH.iter().all(|&(rva, entry)| is(rva, entry)) {
        return;
    }
    BASE.store(base, Ordering::Release);
    // SAFETY: the function takes one pointer and answers nothing, no branch
    // aims into its first two instructions (`detour` compares them), and the
    // title has not started.
    match unsafe {
        crate::detour::detour(
            base + REPAIR,
            &REPAIR_ENTRY,
            &[],
            repair as *const () as usize,
            &ORIGINAL,
        )
    } {
        Ok(()) => crate::log::info!(
            "vehicle repair guard: repeated repairs of a whole vehicle are left out (STRATA_VEHICLE_REPAIR_GUARD=0 turns it off)"
        ),
        Err(error) => crate::log::warn!(%error, "vehicle repair guard: not installed"),
    }
}

unsafe extern "system" fn repair(handle: *const Handle) {
    // SAFETY: the title's own argument, or a mod's, as the title reads it.
    let left_out = std::panic::catch_unwind(|| unsafe { left_out(handle) }).unwrap_or(false);
    if left_out {
        return;
    }
    // SAFETY: the detour stored the function before the first call got here.
    unsafe {
        let original: unsafe extern "system" fn(*const Handle) =
            std::mem::transmute(ORIGINAL.load(Ordering::Acquire));
        original(handle);
    }
}

/// Whether the repair of `handle` is one the title need not do.
///
/// # Safety
/// `handle` is a script handle the title could be called with now, on the
/// thread that runs scripts.
unsafe fn left_out(handle: *const Handle) -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || handle.is_null() {
        return false;
    }
    // SAFETY: two words, read as the title's function reads them.
    let copy = unsafe { handle.read_unaligned() };
    if copy[0] == 0 {
        return false;
    }
    // The title's functions copy the handle or read it in place; each gets
    // one of its own.
    let vehicle = {
        let mut own = copy;
        // SAFETY: the function the repair itself asks, its entry checked.
        unsafe {
            let vehicle_of: unsafe extern "system" fn(*mut Handle) -> usize =
                std::mem::transmute(base + VEHICLE);
            vehicle_of(&raw mut own)
        }
    };
    if vehicle == 0 {
        return false;
    }
    let reads_whole = || {
        whole(HEALTH.map(|(rva, _)| {
            let mut own = copy;
            // SAFETY: what the health natives call with such a handle, on
            // the same thread, their entries checked.
            unsafe {
                let health: unsafe extern "system" fn(*mut Handle) -> f32 =
                    std::mem::transmute(base + rva);
                health(&raw mut own)
            }
        }))
    };
    needless(vehicle, reads_whole)
}

/// Whether a repair of `vehicle` now is one to leave out ([`Row::answer`]);
/// says the first of a row.
fn needless(vehicle: usize, whole: impl FnOnce() -> bool) -> bool {
    static SAID: AtomicU32 = AtomicU32::new(0);
    let answer = ROW
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .answer(vehicle, now_ms(), whole);
    if let Answer::FirstLeftOut(gap_ms) = answer
        && SAID.fetch_add(1, Ordering::Relaxed) < MOST_SAID
    {
        crate::log::warn!(
            gap_ms,
            "vehicle repair guard: something repairs a whole vehicle again and again (a mod's automatic repair?); \
             each repair makes the phone and the arm of a player in it jump for a frame, so they are left out until \
             it is damaged (STRATA_VEHICLE_REPAIR_GUARD=0 lets them through)"
        );
    }
    answer != Answer::Repair
}

/// For a test only (`STRATA_TEST_REPAIR_MS`): repairs the vehicle the player
/// sits in at that interval, as a mod menu's automatic repair does, whole or
/// not. With the guard on it goes by the guard's rule for a whole vehicle.
/// Called at each of the title's input updates, on its thread.
pub(crate) fn test_tick() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let Some(&(repair_vehicle, every)) = TEST.get() else {
        return;
    };
    let now = now_ms();
    if now.saturating_sub(LAST.load(Ordering::Relaxed)) < every {
        return;
    }
    let Some(vehicle) = crate::host::player_vehicle() else {
        return;
    };
    LAST.store(now, Ordering::Relaxed);
    if BASE.load(Ordering::Acquire) != 0 && needless(vehicle as usize, || true) {
        return;
    }
    // SAFETY: the title's function (its entry checked) and the vehicle its
    // player sits in; it notes the work for the title's own systems.
    unsafe {
        let repair: unsafe extern "system" fn(u64) = std::mem::transmute(repair_vehicle);
        repair(vehicle);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Answer, FREE_CALLS, HEALTH, REFRESH_MS, REPAIR_ENTRY, Row, build_matches, guard_enabled,
        test_every, whole,
    };

    const CAR: usize = 0x1000;

    /// The answers to repairs of one car every `gap` ms.
    fn every(row: &mut Row, from: u64, gap: u64, times: u64, whole: bool) -> Vec<Answer> {
        (0..times)
            .map(|n| row.answer(CAR, from + n * gap, || whole))
            .collect()
    }

    #[test]
    fn a_loop_on_a_whole_car_is_left_out_from_the_fourth_call() {
        let got = every(&mut Row::new(), 5_000, 500, 6, true);
        assert_eq!(&got[..3], [Answer::Repair; 3]);
        assert_eq!(got[3], Answer::FirstLeftOut(500));
        assert_eq!(&got[4..], [Answer::LeftOut; 2]);
    }

    #[test]
    fn a_damaged_car_is_repaired_at_every_call() {
        let mut row = Row::new();
        assert_eq!(every(&mut row, 0, 500, 10, false), [Answer::Repair; 10]);
        assert_eq!(row.answer(CAR, 5_000, || true), Answer::FirstLeftOut(500));
        assert_eq!(row.answer(CAR, 5_500, || false), Answer::Repair);
    }

    #[test]
    fn single_repairs_and_other_cars_start_a_new_row() {
        // One in three seconds, as a script or a menu's button.
        assert_eq!(
            every(&mut Row::new(), 0, 3_000, 10, true),
            [Answer::Repair; 10]
        );
        let mut row = Row::new();
        every(&mut row, 0, 500, 6, true);
        assert_eq!(row.answer(CAR + 0x1000, 3_000, || true), Answer::Repair);
        assert_eq!(row.answer(CAR, 3_100, || true), Answer::Repair);
    }

    #[test]
    fn a_whole_car_is_still_repaired_once_a_minute() {
        let got = every(&mut Row::new(), 0, 500, 4 * REFRESH_MS / 500, true);
        let repaired = got.iter().filter(|a| **a == Answer::Repair).count();
        assert_eq!(repaired, FREE_CALLS as usize + 3);
    }

    #[test]
    fn whole_needs_all_three_and_a_number() {
        assert!(whole([1.0; 3]));
        assert!(!whole([1.0, 0.98, 1.0]));
        assert!(!whole([1.0, 1.0, f32::NAN]));
    }

    #[test]
    fn the_guard_is_on_unless_zero_and_only_for_its_build() {
        assert!(guard_enabled(None) && guard_enabled(Some("1")));
        assert!(!guard_enabled(Some(" 0 ")));
        assert!(build_matches("B99F876B74D4A77F0123"));
        assert!(!build_matches(""));
        assert!(REPAIR_ENTRY.len() >= 5 && HEALTH.iter().all(|(_, entry)| entry.len() >= 5));
    }

    #[test]
    fn the_test_repairs_only_when_asked_for_a_sane_interval() {
        assert_eq!(test_every(Some(" 500 ")), Some(500));
        assert_eq!(
            [None, Some(""), Some("0"), Some("50"), Some("on")].map(test_every),
            [None; 5]
        );
    }
}
