//! The Windows calls Strata makes itself, on a system without them.
//!
//! Titles do not run there yet (`docs/LINUX_PROTON.md`); the rest of Strata
//! does. So that all of it builds, each call is here by the same name and
//! fails as Windows says a call failed: no thread, no module, no memory. What
//! asked for it then reports that, as it would on Windows.

#![allow(non_snake_case)]

use std::cell::Cell;
use std::ffi::{OsStr, c_void};

/// `ERROR_CALL_NOT_IMPLEMENTED`.
const NOT_IMPLEMENTED: u32 = 120;

thread_local! {
    static LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

fn failed<T>(result: T) -> T {
    LAST_ERROR.set(NOT_IMPLEMENTED);
    result
}

pub(crate) unsafe fn GetLastError() -> u32 {
    LAST_ERROR.get()
}

pub(crate) unsafe fn SetLastError(code: u32) {
    LAST_ERROR.set(code);
}

pub(crate) unsafe fn IsDebuggerPresent() -> i32 {
    0
}

pub(crate) unsafe fn DebugBreak() {}

pub(crate) unsafe fn GetModuleHandleW(_name: *const u16) -> *mut c_void {
    failed(std::ptr::null_mut())
}

pub(crate) unsafe fn LoadLibraryA(_name: *const i8) -> *mut c_void {
    failed(std::ptr::null_mut())
}

pub(crate) unsafe fn LoadLibraryExW(
    _name: *const u16,
    _file: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    failed(std::ptr::null_mut())
}

pub(crate) unsafe fn GetProcAddress(_module: *mut c_void, _name: *const i8) -> *const c_void {
    failed(std::ptr::null())
}

pub(crate) unsafe fn FreeLibrary(_module: *mut c_void) -> i32 {
    failed(0)
}

pub(crate) unsafe fn VirtualProtect(
    _at: *mut c_void,
    _len: usize,
    _new: u32,
    _old: *mut u32,
) -> i32 {
    failed(0)
}

pub(crate) unsafe fn CreateThread<F>(
    _security: *mut c_void,
    _stack: usize,
    _start: F,
    _param: *mut c_void,
    _flags: u32,
    _id: *mut u32,
) -> *mut c_void {
    failed(std::ptr::null_mut())
}

pub(crate) unsafe fn ResumeThread(_thread: *mut c_void) -> u32 {
    failed(u32::MAX)
}

pub(crate) unsafe fn WaitForSingleObject(_handle: *mut c_void, _ms: u32) -> u32 {
    failed(u32::MAX)
}

pub(crate) unsafe fn GetExitCodeThread(_thread: *mut c_void, _code: *mut u32) -> i32 {
    failed(0)
}

pub(crate) unsafe fn TerminateThread(_thread: *mut c_void, _code: u32) -> i32 {
    failed(0)
}

pub(crate) unsafe fn CloseHandle(_handle: *mut c_void) -> i32 {
    failed(0)
}

/// Only a title's own thread ends this way, and there is none.
pub(crate) unsafe fn ExitThread(code: u32) -> ! {
    std::process::exit(code as i32)
}

/// A number of the thread's own, never 0.
pub(crate) unsafe fn GetCurrentThreadId() -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static NEXT: AtomicU32 = AtomicU32::new(1);
    thread_local! {
        static ID: u32 = NEXT.fetch_add(1, Relaxed);
    }
    ID.with(|id| *id)
}

/// `std::os::windows::ffi::OsStrExt`: a name as Windows calls take it.
pub(crate) trait OsStrExt {
    fn encode_wide(&self) -> std::vec::IntoIter<u16>;
}

impl OsStrExt for OsStr {
    fn encode_wide(&self) -> std::vec::IntoIter<u16> {
        let wide: Vec<u16> = self.to_string_lossy().encode_utf16().collect();
        wide.into_iter()
    }
}

// Asked for by name where they are used, so found by the linker.

/// Nothing is known of the memory at `_at`.
// SAFETY: no other `VirtualQuery` exists where this is built.
#[unsafe(no_mangle)]
unsafe extern "system" fn VirtualQuery(
    _at: *const c_void,
    _info: *mut c_void,
    _len: usize,
) -> usize {
    failed(0)
}

/// Strata only ever ends itself, and then at once: no locks, no clean-up.
// SAFETY: as above.
#[unsafe(no_mangle)]
unsafe extern "system" fn TerminateProcess(_process: isize, _code: u32) -> i32 {
    std::process::abort()
}
