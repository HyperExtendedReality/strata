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

pub(crate) unsafe fn VirtualProtect(at: *mut c_void, len: usize, new: u32, old: *mut u32) -> i32 {
    #[cfg(target_os = "linux")]
    {
        let prot = match new & 0xff {
            0x01 => 0,        // PROT_NONE
            0x02 => 1,        // PROT_READ
            0x04 | 0x08 => 3, // PROT_READ | PROT_WRITE
            0x10 => 4,        // PROT_EXEC
            0x20 => 5,        // PROT_READ | PROT_EXEC
            0x40 | 0x80 => 7, // PROT_READ | PROT_WRITE | PROT_EXEC
            _ => 3,
        };
        unsafe extern "C" {
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        }
        if !old.is_null() {
            unsafe { *old = 0x04 };
        }
        let page = 4096usize;
        let base = (at as usize) & !(page - 1);
        let end = (at as usize).saturating_add(len).next_multiple_of(page);
        if unsafe { mprotect(base as *mut c_void, end.saturating_sub(base), prot) } == 0 {
            return 1;
        }
    }
    let _ = (at, len, new, old);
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

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mbi {
    base: usize,
    alloc_base: usize,
    alloc_protect: u32,
    partition: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

#[cfg(target_os = "linux")]
const _: () = assert!(std::mem::size_of::<Mbi>() == 48);

#[cfg(target_os = "linux")]
fn parse_proc_maps_query(maps: &str, addr: usize) -> Option<Mbi> {
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_PRIVATE: u32 = 0x20000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE: u32 = 0x10;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;

    for line in maps.lines() {
        let mut fields = line.split_whitespace();
        let range = fields.next()?;
        let perms = fields.next()?;
        let (start_s, end_s) = range.split_once('-')?;
        let start = usize::from_str_radix(start_s, 16).ok()?;
        let end = usize::from_str_radix(end_s, 16).ok()?;
        if addr >= start && addr < end {
            let r = perms.contains('r');
            let w = perms.contains('w');
            let x = perms.contains('x');
            let protect = match (r, w, x) {
                (false, false, false) => PAGE_NOACCESS,
                (true, false, false) => PAGE_READONLY,
                (_, true, false) => PAGE_READWRITE,
                (false, false, true) => PAGE_EXECUTE,
                (true, false, true) => PAGE_EXECUTE_READ,
                (_, true, true) => PAGE_EXECUTE_READWRITE,
            };
            let page_base = addr & !4095;
            let region_size = end.saturating_sub(page_base);
            return Some(Mbi {
                base: page_base,
                alloc_base: start,
                alloc_protect: protect,
                partition: 0,
                region_size,
                state: MEM_COMMIT,
                protect,
                kind: MEM_PRIVATE,
            });
        }
    }
    None
}

/// Queries memory mapping information at `at` (via `/proc/self/maps` on Linux).
// SAFETY: no other `VirtualQuery` exists where this is built.
#[unsafe(no_mangle)]
unsafe extern "win64" fn VirtualQuery(at: *const c_void, info: *mut c_void, len: usize) -> usize {
    #[cfg(target_os = "linux")]
    {
        let need = std::mem::size_of::<Mbi>();
        if info.is_null() || len < need {
            return failed(0);
        }
        let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
            return failed(0);
        };
        if let Some(mbi) = parse_proc_maps_query(&maps, at as usize) {
            // SAFETY: caller provided a buffer of at least `size_of::<Mbi>()` bytes.
            unsafe { (info as *mut Mbi).write_unaligned(mbi) };
            return need;
        }
        failed(0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (at, info, len);
        failed(0)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn proc_maps_query_maps_permissions_and_bounds() {
        let sample = "\
558a53b4e000-558a53b50000 rw-p 00000000 00:00 0                          [heap]
7f0000000000-7f0000002000 r-xp 00000000 08:01 123                        /usr/lib/foo.so
7f0000002000-7f0000003000 ---p 00002000 08:01 123                        /usr/lib/foo.so
";
        let rw = parse_proc_maps_query(sample, 0x558a_53b4_e1d0).expect("rw mapping");
        assert_eq!(rw.base, 0x558a_53b4_e000);
        assert_eq!(rw.region_size, 0x2000);
        assert_eq!(rw.state, 0x1000);
        assert_eq!(rw.protect, 0x04);

        let rx = parse_proc_maps_query(sample, 0x7f00_0000_1234).expect("rx mapping");
        assert_eq!(rx.base, 0x7f00_0000_1000);
        assert_eq!(rx.region_size, 0x1000);
        assert_eq!(rx.protect, 0x20);

        let na = parse_proc_maps_query(sample, 0x7f00_0000_2000).expect("noaccess mapping");
        assert_eq!(na.protect, 0x01);

        assert!(parse_proc_maps_query(sample, 0x1000).is_none());
    }
}

/// Strata only ever ends itself, and then at once: no locks, no clean-up.
// SAFETY: as above.
#[unsafe(no_mangle)]
unsafe extern "win64" fn TerminateProcess(_process: isize, _code: u32) -> i32 {
    std::process::abort()
}
