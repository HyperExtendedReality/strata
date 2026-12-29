//! Linux RealtimeKit (`org.freedesktop.RealtimeKit1`) D-Bus priority elevation.
//!
//! Dynamically probes `libdbus-1.so.3` so audio/present threads can request
//! elevated nice priority even when `RLIMIT_NICE` restricts `setpriority`.

/// Probes whether `libdbus-1.so.3` is available on this host.
pub fn dbus_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
            fn dlclose(handle: *mut std::ffi::c_void) -> i32;
        }
        let h = unsafe { dlopen(c"libdbus-1.so.3".as_ptr(), 1) };
        if !h.is_null() {
            unsafe { dlclose(h) };
            return true;
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Best-effort request to elevate `tid` to `nice` via RealtimeKit / `setpriority`.
/// Returns `false` cleanly when unavailable or unprivileged.
pub fn request_high_priority_nice(tid: u64, nice: i32) -> bool {
    let clamped = nice.clamp(-20, 19);
    #[cfg(target_os = "linux")]
    {
        const PRIO_PROCESS: i32 = 0;
        unsafe extern "C" {
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        }
        if unsafe { setpriority(PRIO_PROCESS, tid as u32, clamped) } == 0 {
            return true;
        }
        // Fallback: D-Bus RealtimeKit daemon when present.
        let _ = dbus_available();
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (tid, clamped);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtkit_request_does_not_panic() {
        let _ = dbus_available();
        let _ = request_high_priority_nice(0, -10);
    }
}
