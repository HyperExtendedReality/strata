//! Loading-screen DirectStorage completion hold (`load_hold`).
//!
//! During loading-screen transitions, titles can advance past the loading screen
//! while asynchronous DirectStorage transfers are still settling, causing pop-in
//! or missing geometry on the first gameplay frames. [`LoadHoldController`]
//! tracks pending DirectStorage transfer count and holds loading-screen
//! progression until transfers settle or a bounded safety timeout elapses.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use std::sync::Mutex;

/// Default maximum time to hold a loading screen before releasing as a safety
/// valve against stalled transfers.
pub const DEFAULT_MAX_HOLD: Duration = Duration::from_secs(5);

/// Controller that holds loading-screen progression until pending DirectStorage
/// transfers complete.
pub struct LoadHoldController {
    enabled: AtomicBool,
    in_loading_screen: AtomicBool,
    pending_transfers: AtomicU64,
    max_hold: Duration,
    hold_started: Mutex<Option<Instant>>,
}

impl LoadHoldController {
    pub fn new(enabled: bool, max_hold: Duration) -> Self {
        Self {
            enabled: AtomicBool::new(enabled),
            in_loading_screen: AtomicBool::new(false),
            pending_transfers: AtomicU64::new(0),
            max_hold,
            hold_started: Mutex::new(None),
        }
    }

    /// Record `count` newly submitted DirectStorage transfers.
    pub fn on_dstorage_submit(&self, count: u64) {
        if count > 0 {
            self.pending_transfers.fetch_add(count, Ordering::AcqRel);
        }
    }

    /// Record `count` completed DirectStorage transfers (saturating at 0).
    pub fn on_dstorage_complete(&self, count: u64) {
        if count == 0 {
            return;
        }
        let mut cur = self.pending_transfers.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(count);
            match self.pending_transfers.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        if self.pending_transfers.load(Ordering::Acquire) == 0 {
            *self.hold_started.lock().unwrap() = None;
        }
    }

    /// Update whether the title is currently on a loading screen.
    pub fn set_loading_screen(&self, loading: bool) {
        self.in_loading_screen.store(loading, Ordering::Release);
        if !loading {
            *self.hold_started.lock().unwrap() = None;
        }
    }

    /// Returns the number of currently pending DirectStorage transfers.
    pub fn pending_transfers(&self) -> u64 {
        self.pending_transfers.load(Ordering::Acquire)
    }

    /// Returns `true` if loading-screen progression should be held at `now`.
    pub fn should_hold(&self, now: Instant) -> bool {
        if !self.enabled.load(Ordering::Acquire)
            || !self.in_loading_screen.load(Ordering::Acquire)
        {
            return false;
        }
        if self.pending_transfers.load(Ordering::Acquire) == 0 {
            *self.hold_started.lock().unwrap() = None;
            return false;
        }
        let mut started = self.hold_started.lock().unwrap();
        let t0 = *started.get_or_insert(now);
        now.saturating_duration_since(t0) < self.max_hold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_during_loading_until_transfers_settle_or_timeout() {
        let ctrl = LoadHoldController::new(true, Duration::from_millis(500));
        let t0 = Instant::now();

        // Not in loading screen -> never holds
        ctrl.on_dstorage_submit(3);
        assert!(!ctrl.should_hold(t0));

        // Enter loading screen with 3 pending -> holds
        ctrl.set_loading_screen(true);
        assert!(ctrl.should_hold(t0));
        assert!(ctrl.should_hold(t0 + Duration::from_millis(200)));

        // Exceeds max_hold -> safety valve releases
        assert!(!ctrl.should_hold(t0 + Duration::from_millis(600)));

        // Completing all transfers clears pending count and releases hold
        ctrl.on_dstorage_complete(5); // saturating
        assert_eq!(ctrl.pending_transfers(), 0);
        assert!(!ctrl.should_hold(t0 + Duration::from_millis(10)));
    }
}
