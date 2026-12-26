//! What the storage workers do about late requests, and what they did, for the
//! log.
//!
//! The workers run below normal priority on a processor of eight cores or
//! fewer, so that a decode never takes the processor from the title's own
//! threads. With every core busy that also kept a mesh the camera had already
//! turned to waiting behind them. So while a request is [`LATE`] the workers
//! run at normal, and while one is [`VERY_LATE`] the [`BOOSTED`] workers with
//! the oldest requests run above it, still below the threads that record.
//!
//! A thread that gets no processor cannot raise itself, so whoever comes by
//! takes the look: the title at its Submit and its status polls, and the
//! workers that do run.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicIsize, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::cores::HelperPriority;

/// A request not done this long after its Submit is late.
const LATE: Duration = Duration::from_millis(8);
/// And very late.
const VERY_LATE: Duration = Duration::from_millis(25);
/// How long a raise lasts at least while requests go on.
const HOLD: Duration = Duration::from_millis(50);
/// Workers raised above normal at most.
const BOOSTED: usize = 2;
/// One start in this many takes the oldest request, so that no large batch
/// waits for good behind small ones.
pub(crate) const OLDEST_EVERY: u64 = 4;
/// Workers the pool may have (`pool_worker_count`).
const SLOTS: usize = 64;

/// How far the workers are raised.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Level {
    Base = 0,
    Normal = 1,
    Above = 2,
}

fn wanted(age: Option<Duration>) -> Level {
    match age {
        Some(age) if age >= VERY_LATE => Level::Above,
        Some(age) if age >= LATE => Level::Normal,
        _ => Level::Base,
    }
}

/// Whether to set the priorities for `want`: up at once; down after [`HOLD`]
/// or with nothing left; and where raised, again each [`HOLD`], as the oldest
/// requests are other workers' by then.
fn moves(now: u8, want: Level, held: Duration, age: Option<Duration>) -> bool {
    let to = want as u8;
    to > now || (to < now && age.is_none()) || (now > 0 && held >= HOLD)
}

/// The slots with the oldest requests, oldest first.
fn oldest_running(running: &[u64]) -> Vec<usize> {
    let mut busy: Vec<(u64, usize)> = running
        .iter()
        .enumerate()
        .filter(|(_, since)| **since != 0)
        .map(|(slot, since)| (*since, slot))
        .collect();
    busy.sort_unstable();
    busy.truncate(BOOSTED);
    busy.into_iter().map(|(_, slot)| slot).collect()
}

fn priority_at(level: Level, base: HelperPriority, boosted: bool) -> i32 {
    match level {
        Level::Above if boosted => 1,
        Level::Base => base.win32_value(),
        _ => 0,
    }
}

static HANDLES: [AtomicIsize; SLOTS] = [const { AtomicIsize::new(0) }; SLOTS];
/// Since when the request each worker runs was submitted ([`clock`]; 0: none).
static RUNNING: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
/// The same of the oldest waiting request.
static WAITING: AtomicU64 = AtomicU64::new(0);
static NOW: AtomicU8 = AtomicU8::new(0);
static SET_AT: AtomicU64 = AtomicU64::new(0);
static SETTING: Mutex<()> = Mutex::new(());

/// `at` in microseconds of a clock of this module's own, never 0.
fn clock(at: Instant) -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    1 + at
        .saturating_duration_since(*START.get_or_init(Instant::now))
        .as_micros() as u64
}

fn base() -> HelperPriority {
    static BASE: OnceLock<HelperPriority> = OnceLock::new();
    *BASE.get_or_init(crate::cores::helper_priority_from_env)
}

/// `STRATA_DSTORAGE_CATCH_UP=0`: the workers keep their own priority.
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_DSTORAGE_CATCH_UP").is_ok_and(|v| v.trim() == "0"))
}

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn OpenThread(rights: u32, inherit: i32, id: u32) -> isize;
    fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
}

/// The worker `slot` starts.
pub(crate) fn enter(slot: usize) {
    clock(Instant::now());
    #[cfg(windows)]
    if enabled() && slot < SLOTS {
        // THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION.
        // SAFETY: a handle of the calling thread, kept for the process's life.
        let handle = unsafe { OpenThread(0x0400 | 0x0800, 0, GetCurrentThreadId()) };
        HANDLES[slot].store(handle, Relaxed);
    }
    #[cfg(not(windows))]
    let _ = slot;
}

/// The worker `slot` took a request submitted at `submitted`, or ended it.
pub(crate) fn runs(slot: usize, submitted: Option<Instant>) {
    if let Some(running) = RUNNING.get(slot) {
        running.store(submitted.map_or(0, clock), Relaxed);
    }
}

/// The oldest waiting request's Submit, told under the scheduler's lock.
pub(crate) fn waits(oldest: Option<Instant>) {
    WAITING.store(oldest.map_or(0, clock), Relaxed);
}

/// Raises the workers where a request is late, and lets them down after.
pub(crate) fn look() {
    if !enabled() {
        return;
    }
    let snapshot = || {
        let running: [u64; SLOTS] = RUNNING.each_ref().map(|r| r.load(Relaxed));
        let oldest = running
            .iter()
            .copied()
            .chain([WAITING.load(Relaxed)])
            .filter(|&since| since != 0)
            .min();
        let now = clock(Instant::now());
        let age = oldest.map(|since| Duration::from_micros(now.saturating_sub(since)));
        let want = wanted(age);
        let held = Duration::from_micros(now.saturating_sub(SET_AT.load(Relaxed)));
        moves(NOW.load(Relaxed), want, held, age).then_some((running, now, want))
    };
    if snapshot().is_none() {
        return;
    }
    let Ok(_setting) = SETTING.try_lock() else {
        return;
    };
    // Again under the lock: another may have set them since.
    let Some((running, now, want)) = snapshot() else {
        return;
    };
    NOW.store(want as u8, Relaxed);
    SET_AT.store(now, Relaxed);
    let boosted = if want == Level::Above {
        oldest_running(&running)
    } else {
        Vec::new()
    };
    for (slot, handle) in HANDLES.iter().enumerate() {
        let handle = handle.load(Relaxed);
        if handle != 0 {
            let priority = priority_at(want, base(), boosted.contains(&slot));
            #[cfg(windows)]
            // SAFETY: a worker's handle, open for the process's life.
            unsafe {
                SetThreadPriority(handle as *mut _, priority);
            }
            #[cfg(not(windows))]
            let _ = priority;
        }
    }
}

/// Where a request's bytes came from.
#[derive(Clone, Copy)]
pub(crate) enum From {
    Memory,
    Store,
    Decoded,
}

struct Counts {
    /// Requests, bytes and microseconds of work, by [`From`].
    by: [[AtomicU64; 3]; 3],
    /// Submit to done: microseconds in all, the longest, and how many were
    /// late and very late.
    wait_us: AtomicU64,
    longest_us: AtomicU64,
    late: [AtomicU64; 2],
    said_at: AtomicU64,
}

static COUNTS: Counts = Counts {
    by: [const { [const { AtomicU64::new(0) }; 3] }; 3],
    wait_us: AtomicU64::new(0),
    longest_us: AtomicU64::new(0),
    late: [const { AtomicU64::new(0) }; 2],
    said_at: AtomicU64::new(0),
};

/// Counts a request's bytes and the work since `began`.
pub(crate) fn served(from: From, bytes: usize, began: Instant) {
    let row = &COUNTS.by[from as usize];
    row[0].fetch_add(1, Relaxed);
    row[1].fetch_add(bytes as u64, Relaxed);
    row[2].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// A request submitted at `submitted` is done; a line each 15 s of them.
pub(crate) fn done(submitted: Instant) {
    let waited = submitted.elapsed();
    let us = waited.as_micros() as u64;
    COUNTS.wait_us.fetch_add(us, Relaxed);
    COUNTS.longest_us.fetch_max(us, Relaxed);
    if waited >= LATE {
        COUNTS.late[0].fetch_add(1, Relaxed);
    }
    if waited >= VERY_LATE {
        COUNTS.late[1].fetch_add(1, Relaxed);
    }
    let now = clock(Instant::now());
    let said = COUNTS.said_at.load(Relaxed);
    if now.saturating_sub(said) < 15_000_000
        || COUNTS
            .said_at
            .compare_exchange(said, now, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let take = |c: &AtomicU64| c.swap(0, Relaxed);
    let [memory, store, decoded] = COUNTS.by.each_ref().map(|row| {
        let (n, bytes, us) = (take(&row[0]), take(&row[1]), take(&row[2]));
        (n, bytes >> 20, us / 1000)
    });
    let all = memory.0 + store.0 + decoded.0;
    crate::crash::log_line(&format!(
        "storage: {all} requests; from memory {} ({} MB, {} ms), from the store {} ({} MB, {} ms), read and decoded {} ({} MB, {} ms); Submit to done {:.1} ms on average, {:.0} ms at most, {} over 8 ms, {} over 25 ms",
        memory.0,
        memory.1,
        memory.2,
        store.0,
        store.1,
        store.2,
        decoded.0,
        decoded.1,
        decoded.2,
        take(&COUNTS.wait_us) as f64 / 1000.0 / all.max(1) as f64,
        take(&COUNTS.longest_us) as f64 / 1000.0,
        take(&COUNTS.late[0]),
        take(&COUNTS.late[1]),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: fn(u64) -> Duration = Duration::from_millis;

    #[test]
    fn workers_rise_only_while_a_request_is_late() {
        let at = |ms| wanted(Some(MS(ms)));
        assert_eq!(
            [at(0), at(7), at(8), at(24), at(25)],
            [
                Level::Base,
                Level::Base,
                Level::Normal,
                Level::Normal,
                Level::Above
            ]
        );
        assert_eq!(wanted(None), Level::Base);
        assert!(moves(0, Level::Above, MS(0), Some(MS(30))));
        assert!(!moves(2, Level::Base, MS(49), Some(MS(1))));
        assert!(moves(2, Level::Base, MS(50), Some(MS(1))));
        assert!(moves(2, Level::Base, MS(0), None));
        assert!(!moves(0, Level::Base, MS(900), Some(MS(1))));
    }

    #[test]
    fn no_worker_runs_as_high_as_the_recording_threads() {
        for base in [HelperPriority::BelowNormal, HelperPriority::Normal] {
            for level in [Level::Base, Level::Normal, Level::Above] {
                for boosted in [false, true] {
                    let p = priority_at(level, base, boosted);
                    assert!((base.win32_value()..=1).contains(&p));
                }
            }
        }
        assert_eq!(oldest_running(&[0, 50, 0, 20, 30]), [3, 4]);
        assert!(oldest_running(&[0; 4]).is_empty());
    }
}
