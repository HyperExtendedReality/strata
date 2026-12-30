//! Guest thread and stack management for console titles.
//!
//! Tracks guest-created threads, stack reserve/commit sizes, guard pages,
//! 8-core Zen 2 affinity masks, and thread names so the loader can cleanly
//! manage thread lifecycles and crash diagnostics.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};

pub const DEFAULT_STACK_RESERVE: usize = 2 * 1024 * 1024; // 2 MiB
pub const DEFAULT_STACK_COMMIT: usize = 64 * 1024; // 64 KiB
pub const CONSOLE_CORE_MASK: u64 = 0xFF; // 8 Zen 2 logical cores

/// Win32 thread priority constants used by [`map_title_priority`].
pub const THREAD_PRIORITY_IDLE: i32 = -15;
pub const THREAD_PRIORITY_LOWEST: i32 = -2;
pub const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
pub const THREAD_PRIORITY_NORMAL: i32 = 0;
pub const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
pub const THREAD_PRIORITY_HIGHEST: i32 = 2;
pub const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;

/// Title thread-priority remapping mode (`STRATA_TITLE_PRIORITIES` /
/// `STRATA_TITLE_PRIORITIES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitlePriorityMode {
    /// `0`: Pass guest priorities through untouched.
    Raw = 0,
    /// `1` (default): Lift `IDLE`..=`LOWEST` to `BELOW_NORMAL`.
    LiftIdle = 1,
    /// `2`: Balanced 8-core PC scheduling — lift `IDLE`..=`LOWEST` streaming
    /// pager threads to `NORMAL` (0) and cap `HIGHEST` (+2)
    /// to `ABOVE_NORMAL` (+1) while keeping `TIME_CRITICAL` (+15) intact.
    Balanced8Core = 2,
}

impl TitlePriorityMode {
    /// Parse from an environment variable value (`"0"`, `"1"`, `"2"`).
    pub fn from_env_str(val: Option<&str>) -> Self {
        match val.map(str::trim) {
            Some("0") => Self::Raw,
            Some("2") => Self::Balanced8Core,
            _ => Self::LiftIdle,
        }
    }

    /// Resolve from `STRATA_TITLE_PRIORITIES` (or legacy `STRATA_TITLE_PRIORITIES`).
    pub fn from_env() -> Self {
        let val = crate::envx::var("STRATA_TITLE_PRIORITIES").ok();
        Self::from_env_str(val.as_deref())
    }
}

/// Configures the current emulator helper thread using [`crate::cores`]:
/// pins to `STRATA_LANE_CORE` (if selected) and applies `STRATA_HELPER_PRIORITY`.
pub fn configure_helper_thread() -> (Option<u8>, bool) {
    let pinned = crate::cores::pin_current_thread_to_lane_core();
    let prio_applied = crate::cores::apply_helper_priority_for_current_thread();
    (pinned, prio_applied)
}

/// Maps a guest `SetThreadPriority` value according to `mode`.
pub fn map_title_priority(asked: i32, mode: TitlePriorityMode) -> i32 {
    match mode {
        TitlePriorityMode::Raw => asked,
        TitlePriorityMode::LiftIdle => match asked {
            THREAD_PRIORITY_IDLE..=THREAD_PRIORITY_LOWEST => THREAD_PRIORITY_BELOW_NORMAL,
            other => other,
        },
        TitlePriorityMode::Balanced8Core => match asked {
            THREAD_PRIORITY_IDLE..=THREAD_PRIORITY_LOWEST => THREAD_PRIORITY_NORMAL,
            THREAD_PRIORITY_HIGHEST => THREAD_PRIORITY_ABOVE_NORMAL,
            other => other,
        },
    }
}

/// Parses `STRATA_TITLE_PRIORITY_MAX` (`-1..=2`), clamping non-audio title
/// thread priorities while preserving `THREAD_PRIORITY_TIME_CRITICAL` (+15).
pub fn parse_title_priority_max(val: Option<&str>) -> Option<i32> {
    val.and_then(|s| s.trim().parse::<i32>().ok())
        .filter(|&v| (-1..=2).contains(&v))
}

/// `STRATA_TITLE_HIGHEST=<-2..1>`: the priority a title thread that asks for "highest" gets
/// (default -1, below normal; `2` keeps highest). There are six or seven of the title's job threads
/// ask for highest and keep polling for jobs, so the threads a frame waits for got a processor only
/// every few seconds (on an RX 580 PC, 22 frozen log lines of 32 before, 0 of about 300 at -1).
pub fn parse_title_highest(val: Option<&str>) -> i32 {
    val.and_then(|s| s.trim().parse::<i32>().ok())
        .filter(|v| (-2..=2).contains(v))
        .unwrap_or(THREAD_PRIORITY_BELOW_NORMAL)
}

/// A title thread asking for "highest" gets `most` instead.
pub fn apply_title_highest(asked: i32, most: i32) -> i32 {
    if asked == THREAD_PRIORITY_HIGHEST {
        most
    } else {
        asked
    }
}

/// Applies an optional `STRATA_TITLE_PRIORITY_MAX` ceiling to `priority`,
/// leaving `THREAD_PRIORITY_TIME_CRITICAL` (+15) untouched.
pub fn apply_title_priority_cap(priority: i32, max_cap: Option<i32>) -> i32 {
    const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;
    if priority == THREAD_PRIORITY_TIME_CRITICAL {
        return priority;
    }
    match max_cap {
        Some(cap) if (-1..=2).contains(&priority) => priority.min(cap),
        _ => priority,
    }
}

/// Parses `STRATA_PRIORITY_BOOST` (default on: block title requests to disable
/// dynamic Windows wake priority boost).
pub fn parse_block_priority_boost_disable(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        )
    })
}

/// Whether title calls to `SetProcessPriorityBoost(_, TRUE)` and
/// `SetThreadPriorityBoost(_, TRUE)` are blocked (`STRATA_PRIORITY_BOOST`).
pub fn block_priority_boost_disable_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_block_priority_boost_disable(
            crate::envx::var("STRATA_PRIORITY_BOOST").ok().as_deref(),
        )
    })
}

/// Win32 `SetProcessPriorityBoost` hook: blocks disabling dynamic wake priority
/// boost unless `STRATA_PRIORITY_BOOST=0`.
#[cfg(windows)]
pub unsafe extern "win64" fn hook_set_process_priority_boost(
    process: *mut std::ffi::c_void,
    disable_boost: i32,
) -> i32 {
    if block_priority_boost_disable_enabled() && disable_boost != 0 {
        return 1;
    }
    unsafe extern "system" {
        fn SetProcessPriorityBoost(process: *mut std::ffi::c_void, disable_boost: i32) -> i32;
    }
    unsafe { SetProcessPriorityBoost(process, disable_boost) }
}

/// Win32 `SetThreadPriorityBoost` hook: blocks disabling dynamic wake priority
/// boost unless `STRATA_PRIORITY_BOOST=0`.
#[cfg(windows)]
pub unsafe extern "win64" fn hook_set_thread_priority_boost(
    thread: *mut std::ffi::c_void,
    disable_boost: i32,
) -> i32 {
    if block_priority_boost_disable_enabled() && disable_boost != 0 {
        return 1;
    }
    unsafe extern "system" {
        fn SetThreadPriorityBoost(thread: *mut std::ffi::c_void, disable_boost: i32) -> i32;
    }
    unsafe { SetThreadPriorityBoost(thread, disable_boost) }
}

/// Raises the host process priority class to `ABOVE_NORMAL_PRIORITY_CLASS` once
/// at title launch (`STRATA_PROCESS_PRIORITY`, default on; `0` disables).
pub fn boost_process_priority_on_launch() {
    static DONE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    DONE.get_or_init(|| {
        if crate::envx::var("STRATA_PROCESS_PRIORITY").is_ok_and(|v| v.trim() == "0") {
            return;
        }
        #[cfg(windows)]
        {
            const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
            unsafe extern "system" {
                fn GetCurrentProcess() -> *mut std::ffi::c_void;
                fn SetPriorityClass(process: *mut std::ffi::c_void, priority_class: u32) -> i32;
            }
            unsafe {
                let _ = SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
            }
        }
    });
}

/// Win32 `SetThreadPriority` hook applying [`map_title_priority`] and
/// optional `STRATA_TITLE_PRIORITY_MAX` capping.
#[cfg(windows)]
pub unsafe extern "win64" fn hook_set_thread_priority(
    thread: *mut std::ffi::c_void,
    priority: i32,
) -> i32 {
    unsafe extern "system" {
        fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    }
    static MODE: std::sync::OnceLock<TitlePriorityMode> = std::sync::OnceLock::new();
    static MAX_CAP: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(TitlePriorityMode::from_env);
    let max_cap = *MAX_CAP.get_or_init(|| {
        parse_title_priority_max(
            crate::envx::var("STRATA_TITLE_PRIORITY_MAX")
                .ok()
                .as_deref(),
        )
    });
    static HIGHEST: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    let highest = *HIGHEST.get_or_init(|| {
        parse_title_highest(crate::envx::var("STRATA_TITLE_HIGHEST").ok().as_deref())
    });
    let asked = if mode == TitlePriorityMode::Raw {
        priority
    } else {
        apply_title_highest(priority, highest)
    };
    let mapped = apply_title_priority_cap(map_title_priority(asked, mode), max_cap);
    unsafe { SetThreadPriority(thread, mapped) }
}

#[derive(Debug, Clone)]
pub struct GuestThreadInfo {
    pub id: u32,
    pub os_tid: u32,
    pub name: String,
    pub stack_reserve: usize,
    pub stack_commit: usize,
    pub affinity_mask: u64,
    pub priority: i32,
    pub alive: bool,
}

#[derive(Debug)]
pub struct ThreadManager {
    next_id: AtomicU32,
    threads: HashMap<u32, GuestThreadInfo>,
    pub max_cores: u32,
}

impl Default for ThreadManager {
    fn default() -> Self {
        Self::new(8)
    }
}

impl ThreadManager {
    pub fn new(max_cores: u32) -> Self {
        Self {
            next_id: AtomicU32::new(1),
            threads: HashMap::new(),
            max_cores: max_cores.clamp(1, 64),
        }
    }

    /// Normalize a guest-requested stack size to console page-aligned bounds.
    pub fn normalize_stack_size(requested: usize) -> usize {
        if requested == 0 {
            DEFAULT_STACK_RESERVE
        } else {
            requested
                .clamp(DEFAULT_STACK_COMMIT, 16 * 1024 * 1024)
                .next_multiple_of(4096)
        }
    }

    /// Clamp a guest affinity mask to the host/console core topology.
    pub fn clamp_affinity(&self, requested: u64) -> u64 {
        let valid_mask = if self.max_cores >= 64 {
            u64::MAX
        } else {
            (1u64 << self.max_cores) - 1
        };
        let masked = requested & valid_mask;
        if masked == 0 { valid_mask } else { masked }
    }

    pub fn register_thread(
        &mut self,
        os_tid: u32,
        name: impl Into<String>,
        stack_size: usize,
    ) -> u32 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let reserve = Self::normalize_stack_size(stack_size);
        self.threads.insert(
            id,
            GuestThreadInfo {
                id,
                os_tid,
                name: name.into(),
                stack_reserve: reserve,
                stack_commit: DEFAULT_STACK_COMMIT.min(reserve),
                affinity_mask: self.clamp_affinity(CONSOLE_CORE_MASK),
                priority: 0,
                alive: true,
            },
        );
        id
    }

    pub fn set_name(&mut self, id: u32, name: impl Into<String>) {
        if let Some(t) = self.threads.get_mut(&id) {
            t.name = name.into();
        }
    }

    pub fn set_affinity(&mut self, id: u32, mask: u64) -> Option<u64> {
        let clamped = self.clamp_affinity(mask);
        let t = self.threads.get_mut(&id)?;
        let prev = t.affinity_mask;
        t.affinity_mask = clamped;
        Some(prev)
    }

    pub fn mark_exited(&mut self, id: u32) {
        if let Some(t) = self.threads.get_mut(&id) {
            t.alive = false;
        }
    }

    pub fn active_count(&self) -> usize {
        self.threads.values().filter(|t| t.alive).count()
    }

    pub fn get(&self, id: u32) -> Option<&GuestThreadInfo> {
        self.threads.get(&id)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn title_highest_threads_run_below_normal_by_default() {
        let most = super::parse_title_highest(None);
        assert_eq!(super::apply_title_highest(2, most), -1);
        assert_eq!(super::apply_title_highest(1, most), 1);
        assert_eq!(super::apply_title_highest(15, most), 15);
        assert_eq!(super::parse_title_highest(Some("2")), 2);
        assert_eq!(super::parse_title_highest(Some("9")), -1);
    }

    use super::*;

    #[test]
    fn thread_manager_normalizes_stacks_and_affinity() {
        let mut tm = ThreadManager::new(8);
        let id = tm.register_thread(1001, "RenderThread", 100_000);
        let info = tm.get(id).unwrap();
        assert_eq!(info.stack_reserve % 4096, 0);
        assert_eq!(tm.clamp_affinity(0xFFFF_FFFF), 0xFF);
        assert_eq!(tm.active_count(), 1);
        tm.mark_exited(id);
        assert_eq!(tm.active_count(), 0);
    }

    #[test]
    fn title_priority_modes_map_streaming_and_high_threads_correctly() {
        // Raw mode passes everything through untouched.
        assert_eq!(
            map_title_priority(THREAD_PRIORITY_IDLE, TitlePriorityMode::Raw),
            THREAD_PRIORITY_IDLE
        );
        assert_eq!(
            map_title_priority(THREAD_PRIORITY_HIGHEST, TitlePriorityMode::Raw),
            THREAD_PRIORITY_HIGHEST
        );

        // LiftIdle (default mode 1) lifts IDLE..=LOWEST to BELOW_NORMAL.
        assert_eq!(
            map_title_priority(THREAD_PRIORITY_IDLE, TitlePriorityMode::LiftIdle),
            THREAD_PRIORITY_BELOW_NORMAL
        );
        assert_eq!(
            map_title_priority(THREAD_PRIORITY_LOWEST, TitlePriorityMode::LiftIdle),
            THREAD_PRIORITY_BELOW_NORMAL
        );
        assert_eq!(
            map_title_priority(THREAD_PRIORITY_HIGHEST, TitlePriorityMode::LiftIdle),
            THREAD_PRIORITY_HIGHEST
        );

        // Balanced8Core (mode 2) lifts IDLE..=LOWEST to NORMAL, caps HIGHEST to ABOVE_NORMAL,
        // and preserves TIME_CRITICAL.
        assert_eq!(
            map_title_priority(THREAD_PRIORITY_IDLE, TitlePriorityMode::Balanced8Core),
            THREAD_PRIORITY_NORMAL
        );
        assert_eq!(
            map_title_priority(THREAD_PRIORITY_LOWEST, TitlePriorityMode::Balanced8Core),
            THREAD_PRIORITY_NORMAL
        );
        assert_eq!(
            map_title_priority(
                THREAD_PRIORITY_BELOW_NORMAL,
                TitlePriorityMode::Balanced8Core
            ),
            THREAD_PRIORITY_BELOW_NORMAL
        );
        assert_eq!(
            map_title_priority(THREAD_PRIORITY_HIGHEST, TitlePriorityMode::Balanced8Core),
            THREAD_PRIORITY_ABOVE_NORMAL
        );
        assert_eq!(
            map_title_priority(
                THREAD_PRIORITY_TIME_CRITICAL,
                TitlePriorityMode::Balanced8Core
            ),
            THREAD_PRIORITY_TIME_CRITICAL
        );

        assert_eq!(
            TitlePriorityMode::from_env_str(Some("0")),
            TitlePriorityMode::Raw
        );
        assert_eq!(
            TitlePriorityMode::from_env_str(Some("2")),
            TitlePriorityMode::Balanced8Core
        );
        assert_eq!(
            TitlePriorityMode::from_env_str(None),
            TitlePriorityMode::LiftIdle
        );
    }

    #[test]
    fn priority_max_zero_and_boost_disable_policy() {
        assert_eq!(parse_title_priority_max(Some("0")), Some(0));
        assert_eq!(
            apply_title_priority_cap(THREAD_PRIORITY_HIGHEST, Some(0)),
            THREAD_PRIORITY_NORMAL
        );
        assert_eq!(
            apply_title_priority_cap(THREAD_PRIORITY_TIME_CRITICAL, Some(0)),
            THREAD_PRIORITY_TIME_CRITICAL
        );
        assert!(parse_block_priority_boost_disable(None));
        assert!(parse_block_priority_boost_disable(Some("1")));
        assert!(!parse_block_priority_boost_disable(Some("0")));
        assert!(!parse_block_priority_boost_disable(Some("off")));
        assert!(!parse_block_priority_boost_disable(Some("false")));
    }
}
