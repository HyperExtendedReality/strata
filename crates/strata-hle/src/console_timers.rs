//! Millisecond timers for the whole run (victory-rx580 / vodka / MiniXS
//! `runtime.rs` `use_console_timers`).
//!
//! The title paces itself with short waits: its audio mixer waits about
//! 4 ms per 5.3 ms block, and Bink paces movie frames against the clock. Its
//! `Sleep` imports go to the host kernel32 unchanged, and a desktop process
//! waits in 15.6 ms ticks unless it asks for finer ones; Windows 11 also
//! drops that request while the window is hidden unless the process opts
//! out. Strata asked for neither, so mixer blocks and movie frames came late
//! (audio and intro movie stutter). The console cannot tune its timer and
//! has no "efficiency mode", so the process also keeps full execution speed
//! when its window is not in front (`STRATA_EFFICIENCY_MODE=1` leaves the
//! system its choice).

/// Asks for 1 ms timer resolution, kept while the window is hidden, and
/// full execution speed. Process-wide, once, for the whole run.
#[cfg(windows)]
pub fn use_console_timers() {
    use std::ffi::c_void;

    #[repr(C)]
    struct PowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;
    const PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION: u32 = 0x4;
    const PROCESS_POWER_THROTTLING: i32 = 4;

    #[link(name = "winmm")]
    unsafe extern "system" {
        fn timeBeginPeriod(period: u32) -> u32;
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn SetProcessInformation(
            process: *mut c_void,
            class: i32,
            info: *const c_void,
            size: u32,
        ) -> i32;
    }

    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let execution = if crate::envx::var("STRATA_EFFICIENCY_MODE").is_ok_and(|v| v == "1") {
            0
        } else {
            PROCESS_POWER_THROTTLING_EXECUTION_SPEED
        };
        let keep = PowerThrottlingState {
            version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            control_mask: PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION | execution,
            state_mask: 0,
        };
        // SAFETY: plain process settings; `keep` outlives the call.
        let (kept, period) = unsafe {
            let kept = SetProcessInformation(
                GetCurrentProcess(),
                PROCESS_POWER_THROTTLING,
                (&raw const keep).cast(),
                size_of::<PowerThrottlingState>() as u32,
            );
            (kept, timeBeginPeriod(1))
        };
        eprintln!(
            "[strata] console timers: 1 ms period {}, throttling opt-out {}",
            if period == 0 { "on" } else { "refused" },
            if kept != 0 { "on" } else { "refused" }
        );
    });
}

#[cfg(not(windows))]
pub fn use_console_timers() {}
