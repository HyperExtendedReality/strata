//! The title's own worker jobs, done by native code for the PC's processor in
//! place of the title's: the same inputs, the same results, fewer instructions
//! and cache misses. Each job is placed only where the title's code is, byte for
//! byte, what the job was written for; otherwise the title keeps its own.
//! GPL-3.0-or-later.
#![cfg(all(windows, target_arch = "x86_64"))]
#![allow(dead_code, clippy::all)]

mod ahead;
mod groups;
mod host;
mod jobs;
mod log;
mod mixer;
mod patching;

pub use host::Host;

use std::sync::atomic::Ordering;

/// Places the jobs in the title's image mapped at `base`, whose file has the
/// BLAKE3 `hash`. Answers with how many parts were left to the title because the
/// code there is not what they replace, or `None` for another build or `STRATA_JOBS=0`.
///
/// # Safety
/// `base` is the mapped image, and none of its code has run.
pub unsafe fn install(hash: &str, base: usize, host: Host) -> Option<u32> {
    let _ = log::SAY.set(host.say);
    host::set(host);
    let off = |v: String| matches!(v.trim(), "0" | "off" | "false" | "no");
    if std::env::var("STRATA_JOBS").is_ok_and(off)
        || !hash.eq_ignore_ascii_case(strata_engine::RETAIL_BUILD)
    {
        return None;
    }
    let on = groups::Groups::without(&std::env::var("STRATA_JOBS_OFF").unwrap_or_default());
    // SAFETY: the caller's promise.
    unsafe {
        if let Err(error) = jobs::install(base, &on) {
            log::error!(%error, "a job of the title may be half replaced");
        }
        if on.has("mixer") {
            mixer::install(base);
        }
    }
    if on.has("ahead") {
        ahead::install(base);
    }
    Some(log::WARNED.load(Ordering::Relaxed))
}

/// Keeps what the engine changes write over and the jobs are compared with.
/// Called before those changes are placed.
///
/// # Safety
/// As [`install`].
pub unsafe fn before_engine_changes(hash: &str, base: usize) {
    if hash.eq_ignore_ascii_case(strata_engine::RETAIL_BUILD) {
        // SAFETY: the caller's promise.
        unsafe { jobs::known::remember(base) };
    }
}

/// Lets a thread go on from a load of ours that met memory the title gave back.
///
/// # Safety
/// The `EXCEPTION_RECORD` and `CONTEXT` of the exception being handled on this thread.
pub unsafe fn recover(record: *const std::ffi::c_void, context: *mut std::ffi::c_void) -> bool {
    // SAFETY: the caller's promise.
    unsafe { host::fault::recover(record, context) }
}

/// For tests: some of the title's functions and what stands in for each.
#[doc(hidden)]
pub fn side_by_side() -> Vec<(usize, usize)> {
    let mut all = jobs::alone_with_their_arguments().to_vec();
    all.extend(mixer::alone_with_their_arguments());
    all
}

/// For tests: gives back what the title's lists of a frame's records name.
///
/// # Safety
/// Those lists and the pools they name are in place, and nothing else uses them.
#[doc(hidden)]
pub unsafe fn return_records() {
    // SAFETY: the caller's promise.
    unsafe { jobs::return_records() };
}
