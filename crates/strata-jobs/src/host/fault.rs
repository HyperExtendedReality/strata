//! Loads that may meet memory the title has given back: one that faults goes on
//! behind it instead.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};

const REGIONS: usize = 256;

/// Start, end, where to go on, and the count of loads caught. The start goes in last.
static TABLE: [[AtomicUsize; 4]; REGIONS] = [const { [const { AtomicUsize::new(0) }; 4] }; REGIONS];
static REGISTERING: Mutex<()> = Mutex::new(());

/// A fault in `start..end` goes on at `exit` and is counted in `caught`.
pub fn guard_counted(
    start: usize,
    end: usize,
    exit: usize,
    caught: &'static AtomicU32,
) -> Result<(), String> {
    let _held = REGISTERING.lock().unwrap_or_else(|e| e.into_inner());
    for slot in &TABLE {
        let held = slot[0].load(Ordering::Acquire);
        if held == start {
            let same =
                slot[1].load(Ordering::Relaxed) == end && slot[2].load(Ordering::Relaxed) == exit;
            return if same {
                Ok(())
            } else {
                Err(format!("the guarded load at {start:#x} has another end"))
            };
        }
        if held == 0 {
            slot[1].store(end, Ordering::Relaxed);
            slot[2].store(exit, Ordering::Relaxed);
            slot[3].store(caught.as_ptr() as usize, Ordering::Relaxed);
            slot[0].store(start, Ordering::Release);
            return Ok(());
        }
    }
    Err(format!("more than {REGIONS} guarded loads"))
}

/// Lets a guarded load that faulted go on.
///
/// # Safety
/// The `EXCEPTION_RECORD` and `CONTEXT` of the exception being handled on this thread.
pub unsafe fn recover(record: *const std::ffi::c_void, context: *mut std::ffi::c_void) -> bool {
    // SAFETY: the caller's promise.
    let (fault, ctx) = unsafe {
        (
            &*record.cast::<EXCEPTION_RECORD>(),
            &mut *context.cast::<CONTEXT>(),
        )
    };
    // Loads only: a store there is none of ours.
    if fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || fault.NumberParameters < 1
        || fault.ExceptionInformation[0] != 0
    {
        return false;
    }
    let at = ctx.Rip as usize;
    for slot in &TABLE {
        let start = slot[0].load(Ordering::Acquire);
        if start == 0 {
            return false;
        }
        if (start..slot[1].load(Ordering::Relaxed)).contains(&at) {
            // SAFETY: the address of a static counter, from `guard_counted`.
            unsafe { AtomicU32::from_ptr(slot[3].load(Ordering::Relaxed) as *mut u32) }
                .fetch_add(1, Ordering::Relaxed);
            ctx.Rip = slot[2].load(Ordering::Relaxed) as u64;
            return true;
        }
    }
    false
}
