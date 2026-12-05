//! Environment reads that leave the calling thread's Win32 last error alone.
//!
//! `std::env::var` calls `GetEnvironmentVariableW`, which sets
//! `ERROR_ENVVAR_NOT_FOUND` (203) when the variable is unset. The title shares
//! its thread's last error with the HLE code it calls into, so a first-use
//! config read inside a thunk (`VirtualAlloc`, file calls, ...) made the title
//! see 203 after a call that succeeded, and its debug assert fired.

use std::ffi::OsString;

#[cfg(windows)]
mod sys {
    unsafe extern "system" {
        pub fn GetLastError() -> u32;
        pub fn SetLastError(code: u32);
    }
}

/// Runs `f` and restores the thread's last error afterwards.
#[inline]
pub fn keep_last_error<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(windows)]
    {
        let saved = unsafe { sys::GetLastError() };
        let r = f();
        unsafe { sys::SetLastError(saved) };
        r
    }
    #[cfg(not(windows))]
    {
        f()
    }
}

/// `std::env::var` that keeps the thread's last error.
pub fn var<K: AsRef<std::ffi::OsStr>>(key: K) -> Result<String, std::env::VarError> {
    keep_last_error(|| std::env::var(key))
}

/// `std::env::var_os` that keeps the thread's last error.
pub fn var_os<K: AsRef<std::ffi::OsStr>>(key: K) -> Option<OsString> {
    keep_last_error(|| std::env::var_os(key))
}
