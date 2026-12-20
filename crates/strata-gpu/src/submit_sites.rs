//! `STRATA_SUBMIT_SITES=1`: which call stacks submit to the GPU and wait,
//! and how long they wait. World frames made ~8000 waited submissions per
//! 15 s (run G36: replay 13.7 of 15 s); this names their callers.
//! Addresses are module offsets of `strata-cli.exe` (resolve with
//! `cdb -z strata-cli.exe -c "ln strata_cli+0x..."`).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const DEPTH: usize = 10;
type Key = [usize; DEPTH];

static SITES: Mutex<Option<HashMap<Key, (u64, u64)>>> = Mutex::new(None);

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_SUBMIT_SITES").is_ok_and(|v| v == "1"))
}

fn base() -> usize {
    static BASE: OnceLock<usize> = OnceLock::new();
    *BASE.get_or_init(|| {
        #[cfg(windows)]
        {
            // The module holding this code (the main module is the title's).
            unsafe extern "system" {
                fn GetModuleHandleExW(
                    flags: u32,
                    name: *const u16,
                    module: *mut *mut std::ffi::c_void,
                ) -> i32;
            }
            const FROM_ADDRESS_UNCHANGED_REFCOUNT: u32 = 0x4 | 0x2;
            let mut m = std::ptr::null_mut();
            let here = base as *const () as *const u16;
            unsafe { GetModuleHandleExW(FROM_ADDRESS_UNCHANGED_REFCOUNT, here, &mut m) };
            m as usize
        }
        #[cfg(not(windows))]
        {
            0
        }
    })
}

fn capture() -> Key {
    let mut frames = [std::ptr::null_mut::<std::ffi::c_void>(); DEPTH];
    #[cfg(windows)]
    unsafe {
        unsafe extern "system" {
            fn RtlCaptureStackBackTrace(
                frames_to_skip: u32,
                frames_to_capture: u32,
                back_trace: *mut *mut std::ffi::c_void,
                back_trace_hash: *mut u32,
            ) -> u16;
        }
        RtlCaptureStackBackTrace(2, DEPTH as u32, frames.as_mut_ptr(), std::ptr::null_mut());
    }
    let b = base();
    frames.map(|f| (f as usize).wrapping_sub(b))
}

/// Times `f` (a submission that waits) under its caller's stack.
pub fn timed<R>(f: impl FnOnce() -> R) -> R {
    if !enabled() {
        return f();
    }
    let key = capture();
    let t = std::time::Instant::now();
    let r = f();
    let ns = t.elapsed().as_nanos() as u64;
    let mut g = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = g
        .get_or_insert_with(HashMap::new)
        .entry(key)
        .or_insert((0, 0));
    e.0 += 1;
    e.1 += ns;
    r
}

/// The costliest stacks since the last call (then cleared), one per line.
pub fn take_report(top: usize) -> Vec<String> {
    let mut g = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = g.take() else {
        return Vec::new();
    };
    let mut v: Vec<_> = map.into_iter().collect();
    v.sort_by(|a, b| b.1.1.cmp(&a.1.1));
    v.into_iter()
        .take(top)
        .map(|(k, (n, ns))| {
            let frames: Vec<String> = k
                .iter()
                .filter(|&&a| a != 0)
                .map(|a| format!("{a:#x}"))
                .collect();
            format!("{n} waits, {} ms: {}", ns / 1_000_000, frames.join(" < "))
        })
        .collect()
}

/// This thread's call stack as `strata-cli.exe` offsets.
pub fn stack_text() -> String {
    capture()
        .iter()
        .filter(|&&a| a != 0)
        .map(|a| format!("{a:#x}"))
        .collect::<Vec<_>>()
        .join(" < ")
}
