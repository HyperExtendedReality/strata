//! Commit-charge headroom valve (`STRATA_COMMIT_VALVE`).
//!
//! Monitors OS commit limit and available commit headroom (not just free RAM or
//! VRAM) so Strata throttles texture/pipeline caches before pagefile/commit OOM.

/// Snapshot of system commit-charge headroom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitChargeSnapshot {
    pub commit_limit_bytes: u64,
    pub commit_total_bytes: u64,
}

#[cfg(windows)]
#[repr(C)]
struct PerformanceInformation {
    cb: u32,
    commit_total: usize,
    commit_limit: usize,
    commit_peak: usize,
    physical_total: usize,
    physical_available: usize,
    system_cache: usize,
    kernel_total: usize,
    kernel_paged: usize,
    kernel_nonpaged: usize,
    page_size: usize,
    handle_count: u32,
    process_count: u32,
    thread_count: u32,
}

#[cfg(windows)]
unsafe extern "system" {
    fn K32GetPerformanceInfo(
        p_performance_information: *mut PerformanceInformation,
        cb: u32,
    ) -> i32;
}

impl CommitChargeSnapshot {
    pub fn headroom_bytes(&self) -> u64 {
        self.commit_limit_bytes
            .saturating_sub(self.commit_total_bytes)
    }

    /// Queries the live OS commit-charge limit and usage via Win32 `K32GetPerformanceInfo`.
    pub fn query_system() -> Option<Self> {
        #[cfg(windows)]
        {
            let mut info = std::mem::MaybeUninit::<PerformanceInformation>::zeroed();
            let cb = std::mem::size_of::<PerformanceInformation>() as u32;
            // SAFETY: `info` is a valid `PerformanceInformation` buffer of size `cb`.
            let ok = unsafe {
                let ptr = info.as_mut_ptr();
                (*ptr).cb = cb;
                K32GetPerformanceInfo(ptr, cb)
            };
            if ok != 0 {
                // SAFETY: `K32GetPerformanceInfo` succeeded and initialized `info`.
                let info = unsafe { info.assume_init() };
                let page = info.page_size as u64;
                return Some(Self {
                    commit_limit_bytes: (info.commit_limit as u64).saturating_mul(page),
                    commit_total_bytes: (info.commit_total as u64).saturating_mul(page),
                });
            }
            None
        }
        #[cfg(not(windows))]
        {
            None
        }
    }
}

/// Throttle state returned by `CommitChargeValve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitValveState {
    /// Plenty of commit headroom; full streaming/caching allowed.
    Open,
    /// Approaching reserve floor; throttle non-essential cache growth.
    Throttled,
    /// Below critical reserve; block new speculative allocations and evict.
    Closed,
}

/// Reclaim threshold below which a reclaim pass is considered futile (128 MiB).
pub const FUTILE_RECLAIM_BYTES: u64 = 128 * 1024 * 1024;
/// Absolute commit-headroom floor below which emergency pressure cannot be downgraded (1024 MiB).
pub const FLOOR_COMMIT_BYTES: u64 = 1024 * 1024 * 1024;
/// Backoff duration after a futile reclaim before re-entering emergency pressure (10 s).
pub const FUTILE_BACKOFF_MS: u64 = 10_000;

/// Commit-charge headroom valve (`STRATA_COMMIT_VALVE`) with futile-reclaim hysteresis.
#[derive(Debug, Clone, Copy)]
pub struct CommitChargeValve {
    pub enabled: bool,
    pub throttle_headroom_bytes: u64,
    pub close_headroom_bytes: u64,
    /// Timestamp (ms) until which emergency (`Closed`) pressure is downgraded to
    /// `Throttled` after a futile reclaim, provided headroom stays `>= FLOOR_COMMIT_BYTES`.
    futile_backoff_until_ms: u64,
    pub futile_reclaim_count: u64,
}

impl Default for CommitChargeValve {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_COMMIT_VALVE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self::new(enabled, 3 * 1024 * 1024 * 1024, 1536 * 1024 * 1024)
    }
}

impl CommitChargeValve {
    pub fn new(enabled: bool, throttle_headroom_bytes: u64, close_headroom_bytes: u64) -> Self {
        let close = close_headroom_bytes.min(throttle_headroom_bytes);
        Self {
            enabled,
            throttle_headroom_bytes,
            close_headroom_bytes: close,
            futile_backoff_until_ms: 0,
            futile_reclaim_count: 0,
        }
    }

    /// Record the outcome of an emergency reclaim attempt at `now_ms`.
    ///
    /// If fewer than [`FUTILE_RECLAIM_BYTES`] (128 MiB) were freed, activates a
    /// [`FUTILE_BACKOFF_MS`] (10 s) hysteresis window to prevent 8 fps thrashing
    /// on 32 GB RAM / small-pagefile systems.
    pub fn record_reclaim_result(&mut self, freed_bytes: u64, now_ms: u64) -> bool {
        if freed_bytes < FUTILE_RECLAIM_BYTES {
            self.futile_backoff_until_ms = now_ms.saturating_add(FUTILE_BACKOFF_MS);
            self.futile_reclaim_count = self.futile_reclaim_count.saturating_add(1);
            true
        } else {
            self.futile_backoff_until_ms = 0;
            false
        }
    }

    /// Returns `true` when the valve is currently inside a futile-reclaim backoff window.
    pub fn is_in_futile_backoff(&self, now_ms: u64) -> bool {
        now_ms < self.futile_backoff_until_ms
    }

    pub fn evaluate(&self, snap: CommitChargeSnapshot) -> CommitValveState {
        if !self.enabled {
            return CommitValveState::Open;
        }
        let headroom = snap.headroom_bytes();
        if headroom <= self.close_headroom_bytes {
            CommitValveState::Closed
        } else if headroom <= self.throttle_headroom_bytes {
            CommitValveState::Throttled
        } else {
            CommitValveState::Open
        }
    }

    /// Evaluates the valve state while applying futile-reclaim hysteresis (4.7).
    ///
    /// During the 10 s backoff window, `Closed` is downgraded to `Throttled` as
    /// long as commit headroom remains at or above [`FLOOR_COMMIT_BYTES`].
    pub fn evaluate_with_hysteresis(
        &self,
        snap: CommitChargeSnapshot,
        now_ms: u64,
    ) -> CommitValveState {
        let base = self.evaluate(snap);
        if base == CommitValveState::Closed
            && self.is_in_futile_backoff(now_ms)
            && snap.headroom_bytes() >= FLOOR_COMMIT_BYTES
        {
            CommitValveState::Throttled
        } else {
            base
        }
    }

    /// Returns whether a speculative allocation of `request_bytes` is permitted.
    pub fn allow_speculative_alloc(&self, snap: CommitChargeSnapshot, request_bytes: u64) -> bool {
        if !self.enabled {
            return true;
        }
        let after = snap.headroom_bytes().saturating_sub(request_bytes);
        after > self.close_headroom_bytes
    }

    /// Queries the live OS commit charge and evaluates the valve state.
    pub fn evaluate_live(&self) -> CommitValveState {
        if !self.enabled {
            return CommitValveState::Open;
        }
        match CommitChargeSnapshot::query_system() {
            Some(snap) => self.evaluate(snap),
            None => CommitValveState::Open,
        }
    }

    /// Queries the live OS commit charge and checks if a speculative allocation is allowed.
    pub fn allow_speculative_alloc_live(&self, request_bytes: u64) -> bool {
        if !self.enabled {
            return true;
        }
        match CommitChargeSnapshot::query_system() {
            Some(snap) => self.allow_speculative_alloc(snap, request_bytes),
            None => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_valve_transitions_open_throttled_closed() {
        let valve = CommitChargeValve::new(true, 4 * 1024, 1024);
        assert_eq!(
            valve.evaluate(CommitChargeSnapshot {
                commit_limit_bytes: 16 * 1024,
                commit_total_bytes: 8 * 1024,
            }),
            CommitValveState::Open
        );
        assert_eq!(
            valve.evaluate(CommitChargeSnapshot {
                commit_limit_bytes: 16 * 1024,
                commit_total_bytes: 13 * 1024,
            }),
            CommitValveState::Throttled
        );
        assert_eq!(
            valve.evaluate(CommitChargeSnapshot {
                commit_limit_bytes: 16 * 1024,
                commit_total_bytes: 15 * 1024,
            }),
            CommitValveState::Closed
        );
        assert!(!valve.allow_speculative_alloc(
            CommitChargeSnapshot {
                commit_limit_bytes: 16 * 1024,
                commit_total_bytes: 14 * 1024,
            },
            1500
        ));
    }

    #[test]
    fn futile_reclaim_hysteresis_downgrades_for_10s_above_floor() {
        let mut valve = CommitChargeValve::new(true, 3 * 1024 * 1024 * 1024, 1536 * 1024 * 1024);
        // 1200 MiB headroom: below close (1536 MiB) but above floor (1024 MiB).
        let snap_above_floor = CommitChargeSnapshot {
            commit_limit_bytes: 32 * 1024 * 1024 * 1024,
            commit_total_bytes: 32 * 1024 * 1024 * 1024 - 1200 * 1024 * 1024,
        };
        assert_eq!(
            valve.evaluate_with_hysteresis(snap_above_floor, 1000),
            CommitValveState::Closed
        );

        // Futile reclaim (< 128 MiB freed) activates 10 s backoff.
        assert!(valve.record_reclaim_result(64 * 1024 * 1024, 1000));
        assert!(valve.is_in_futile_backoff(5000));
        assert_eq!(
            valve.evaluate_with_hysteresis(snap_above_floor, 5000),
            CommitValveState::Throttled
        );

        // Below 1024 MiB floor, emergency pressure is never downgraded.
        let snap_below_floor = CommitChargeSnapshot {
            commit_limit_bytes: 32 * 1024 * 1024 * 1024,
            commit_total_bytes: 32 * 1024 * 1024 * 1024 - 512 * 1024 * 1024,
        };
        assert_eq!(
            valve.evaluate_with_hysteresis(snap_below_floor, 5000),
            CommitValveState::Closed
        );

        // After 10 s backoff expires, returns to Closed.
        assert!(!valve.is_in_futile_backoff(11_000));
        assert_eq!(
            valve.evaluate_with_hysteresis(snap_above_floor, 11_000),
            CommitValveState::Closed
        );

        // Productive reclaim (>= 128 MiB) clears backoff immediately.
        assert!(valve.record_reclaim_result(32 * 1024 * 1024, 12_000));
        assert!(!valve.record_reclaim_result(FUTILE_RECLAIM_BYTES, 12_500));
        assert!(!valve.is_in_futile_backoff(12_500));
    }
}
