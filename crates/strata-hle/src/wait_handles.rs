//! Wait-handle creator/signaler stack provenance (`STRATA_TRACE_HANDLES=1`).
//!
//! Records which handle each thread is currently waiting on, who created each
//! synchronization object (event, semaphore, mutex), and who last signaled it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Whether handle wait tracing is enabled via `STRATA_TRACE_HANDLES`.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_TRACE_HANDLES")
            .or_else(|_| crate::envx::var("XCL_TRACE_HANDLES"))
            .is_ok_and(|v| v != "0")
    })
}

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Up to 3 return addresses captured above a hook.
pub type Callers = [usize; 3];

/// Capture up to 3 caller return addresses on Windows; returns zeros elsewhere.
pub fn capture_callers() -> Callers {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn RtlCaptureStackBackTrace(
                frames_to_skip: u32,
                frames_to_capture: u32,
                back_trace: *mut *mut std::ffi::c_void,
                back_trace_hash: *mut u32,
            ) -> u16;
        }
        let mut frames = [std::ptr::null_mut::<std::ffi::c_void>(); 3];
        unsafe {
            RtlCaptureStackBackTrace(2, 3, frames.as_mut_ptr(), std::ptr::null_mut());
        }
        frames.map(|f| f as usize)
    }
    #[cfg(not(windows))]
    {
        [0; 3]
    }
}

/// Metadata tracked for a synchronization object handle.
#[derive(Debug, Clone)]
pub struct HandleObject {
    pub kind: &'static str,
    pub name: String,
    pub made_by: Callers,
    pub sets: u64,
    pub last_set_by: Callers,
    pub last_set_ms: u64,
}

static OBJECTS: Mutex<Option<HashMap<usize, HandleObject>>> = Mutex::new(None);

/// Record creation of a waitable kernel object.
pub fn record_create(handle: usize, kind: &'static str, name: impl Into<String>, made_by: Callers) {
    if handle == 0 {
        return;
    }
    let obj = HandleObject {
        kind,
        name: name.into(),
        made_by,
        sets: 0,
        last_set_by: [0; 3],
        last_set_ms: 0,
    };
    if let Ok(mut guard) = OBJECTS.lock() {
        guard.get_or_insert_with(HashMap::new).insert(handle, obj);
    }
}

/// Record a signal/release on a waitable kernel object.
pub fn record_signal(handle: usize, by: Callers) {
    if handle == 0 {
        return;
    }
    if let Ok(mut guard) = OBJECTS.lock()
        && let Some(obj) = guard.as_mut().and_then(|m| m.get_mut(&handle))
    {
        obj.sets += 1;
        obj.last_set_by = by;
        obj.last_set_ms = now_ms();
    }
}

/// Remove a closed handle from the provenance table.
pub fn record_close(handle: usize) {
    if handle == 0 {
        return;
    }
    if let Ok(mut guard) = OBJECTS.lock()
        && let Some(map) = guard.as_mut()
    {
        map.remove(&handle);
    }
}

struct WaitSlot {
    tid: AtomicU32,
    handle: AtomicUsize,
    count: AtomicU32,
    since_ms: AtomicU64,
}

const WAIT_SLOTS: usize = 4096;
static WAITS: [WaitSlot; WAIT_SLOTS] = [const {
    WaitSlot {
        tid: AtomicU32::new(0),
        handle: AtomicUsize::new(0),
        count: AtomicU32::new(0),
        since_ms: AtomicU64::new(0),
    }
}; WAIT_SLOTS];

fn slot(tid: u32) -> &'static WaitSlot {
    &WAITS[(tid as usize / 4) % WAIT_SLOTS]
}

/// Record that thread `tid` has entered a wait on `handle` (first of `count`).
pub fn begin_wait(tid: u32, handle: usize, count: u32) {
    let w = slot(tid);
    w.tid.store(tid, Ordering::Relaxed);
    w.count.store(count, Ordering::Relaxed);
    w.since_ms.store(now_ms(), Ordering::Relaxed);
    w.handle.store(handle, Ordering::Release);
}

/// Record that thread `tid` has exited its wait.
pub fn end_wait(tid: u32) {
    let w = slot(tid);
    if w.tid.load(Ordering::Relaxed) == tid {
        w.handle.store(0, Ordering::Release);
    }
}

/// Describe what thread `tid` is currently waiting on, if anything.
pub fn describe_wait(tid: u32) -> Option<String> {
    let w = slot(tid);
    let h = w.handle.load(Ordering::Acquire);
    if h == 0 || w.tid.load(Ordering::Relaxed) != tid {
        return None;
    }
    let now = now_ms();
    let waited = now.saturating_sub(w.since_ms.load(Ordering::Relaxed)) as f64 / 1000.0;
    let count = w.count.load(Ordering::Relaxed);
    let of = if count > 1 {
        format!(" (first of {count})")
    } else {
        String::new()
    };
    let meta = OBJECTS
        .lock()
        .ok()
        .and_then(|g| g.as_ref().and_then(|m| m.get(&h).cloned()));
    match meta {
        Some(obj) => {
            let name_part = if obj.name.is_empty() {
                String::new()
            } else {
                format!(" '{}'", obj.name)
            };
            let set_info = if obj.sets == 0 {
                "never signaled".to_string()
            } else {
                format!(
                    "signaled {}x (last by {:#x})",
                    obj.sets, obj.last_set_by[0]
                )
            };
            Some(format!(
                "waiting {:.2}s on {} {:#x}{}{} [created by {:#x}; {}]",
                waited, obj.kind, h, name_part, of, obj.made_by[0], set_info
            ))
        }
        None => Some(format!("waiting {:.2}s on handle {:#x}{}", waited, h, of)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_handle_provenance_and_active_wait() {
        let h = 0x1234_5678usize;
        let tid = 4204u32;
        record_create(h, "Event", "render_done", [0x1400_1000, 0, 0]);
        record_signal(h, [0x1400_2000, 0, 0]);
        begin_wait(tid, h, 1);

        let desc = describe_wait(tid).expect("wait should be active");
        assert!(desc.contains("Event"));
        assert!(desc.contains("render_done"));
        assert!(desc.contains("signaled 1x"));

        end_wait(tid);
        assert!(describe_wait(tid).is_none());
        record_close(h);
    }
}
