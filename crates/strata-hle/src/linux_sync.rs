//! Native Linux futex / `SYS_futex_waitv` (Linux 5.16+) and Win32 thread/handle primitives.

use std::sync::atomic::{AtomicU32, Ordering};

/// Linux x86-64 `SYS_futex` syscall number.
pub const SYS_FUTEX: i64 = 202;
/// Linux x86-64 `SYS_futex_waitv` syscall number (Linux 5.16+).
pub const SYS_FUTEX_WAITV: i64 = 449;

pub const FUTEX_WAIT_PRIVATE: i32 = 128;
pub const FUTEX_WAKE_PRIVATE: i32 = 129;
pub const FUTEX_WAIT_BITSET_PRIVATE: i32 = 137;
pub const FUTEX_BITSET_MATCH_ANY: u32 = 0xffff_ffff;
pub const FUTEX_32: u32 = 2;
pub const FUTEX_PRIVATE_FLAG: u32 = 128;

/// Kernel ABI struct for `SYS_futex_waitv`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FutexWaitv {
    pub val: u64,
    pub uaddr: u64,
    pub flags: u32,
    pub __reserved: u32,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn syscall(num: i64, ...) -> i64;
    fn __errno_location() -> *mut i32;
}

/// Returns whether the running Linux kernel supports `SYS_futex_waitv` (Linux 5.16+).
pub fn has_futex_waitv() -> bool {
    #[cfg(target_os = "linux")]
    {
        static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            // Calling with null waiters and nr_futexes=0 returns EINVAL on supported kernels,
            // ENOSYS (38) on older kernels.
            let rc = unsafe { syscall(SYS_FUTEX_WAITV, 0usize, 0u32, 0u32, 0usize, 0i32) };
            if rc == 0 {
                return true;
            }
            let errno = unsafe { *__errno_location() };
            errno != 38 // ENOSYS
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Waits on `atom` while `*atom == expected` (optional relative timeout in nanoseconds).
pub fn futex_wait_private(atom: &AtomicU32, expected: u32, timeout_ns: Option<u64>) -> bool {
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct Timespec {
            tv_sec: i64,
            tv_nsec: i64,
        }
        let ts = timeout_ns.map(|ns| Timespec {
            tv_sec: (ns / 1_000_000_000) as i64,
            tv_nsec: (ns % 1_000_000_000) as i64,
        });
        let ts_ptr = ts
            .as_ref()
            .map_or(std::ptr::null(), |t| t as *const Timespec);
        let rc = unsafe {
            syscall(
                SYS_FUTEX,
                atom as *const AtomicU32,
                FUTEX_WAIT_BITSET_PRIVATE,
                expected,
                ts_ptr,
                0usize,
                FUTEX_BITSET_MATCH_ANY,
            )
        };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (atom, expected, timeout_ns);
        false
    }
}

/// Wakes up to `count` waiters parked on `atom`.
pub fn futex_wake_private(atom: &AtomicU32, count: i32) -> i32 {
    #[cfg(target_os = "linux")]
    {
        let rc = unsafe {
            syscall(
                SYS_FUTEX,
                atom as *const AtomicU32,
                FUTEX_WAKE_PRIVATE,
                count,
                0usize,
                0usize,
                0u32,
            )
        };
        rc.max(0) as i32
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (atom, count);
        0
    }
}

/// Waits on multiple 32-bit futexes simultaneously via `SYS_futex_waitv`.
/// Returns the woken index on success, or `None` on timeout / unsupported kernel.
pub fn futex_waitv(waiters: &[FutexWaitv]) -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        if waiters.is_empty() || waiters.len() > 128 || !has_futex_waitv() {
            return None;
        }
        let rc = unsafe {
            syscall(
                SYS_FUTEX_WAITV,
                waiters.as_ptr(),
                waiters.len() as u32,
                0u32,
                0usize,
                1i32, // CLOCK_MONOTONIC
            )
        };
        (rc >= 0).then_some(rc as usize)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = waiters;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn futex_wait_and_wake_roundtrip() {
        #[cfg(target_os = "linux")]
        {
            let flag = Arc::new(AtomicU32::new(0));
            let f2 = Arc::clone(&flag);
            let t = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(5));
                f2.store(1, Ordering::Release);
                futex_wake_private(&f2, 1);
            });
            while flag.load(Ordering::Acquire) == 0 {
                let _ = futex_wait_private(&flag, 0, Some(50_000_000));
            }
            t.join().unwrap();
            assert_eq!(flag.load(Ordering::Acquire), 1);
            // On Linux 6.18 (WSL2), futex_waitv is supported.
            let _ = has_futex_waitv();
        }
        #[cfg(not(target_os = "linux"))]
        {
            let flag = AtomicU32::new(0);
            assert!(!has_futex_waitv());
            assert_eq!(futex_wake_private(&flag, 1), 0);
        }
    }
}
