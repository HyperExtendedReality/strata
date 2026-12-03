//! Path-taking title imports, routed through the [`crate::vfs`].
//!
//! Titles build paths on console drives (`D:\`, `T:\`, `S:\`, ...). Every
//! path-taking import of kernel32/kernelx and the C runtime that the title
//! binds is replaced by a wrapper that rewrites a path on a mounted drive to
//! the host folder behind it, then calls the host's own function. Paths on
//! other drives reach the host unchanged.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::os::windows::ffi::OsStrExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::vfs::{Intent, MergedDirEntry};

/// Materializes any lazily-committed pages overlapping `[buf_addr, buf_addr + len)`
/// before a file read/write syscall (`lazy_io.rs`).
pub fn materialize_io_buffer<F>(buf_addr: usize, len: usize, is_write: bool, materialize: F) -> usize
where
    F: FnMut(crate::lazy_io::GuardedRange),
{
    if is_write {
        crate::lazy_io::pre_write_file(buf_addr, len, materialize)
    } else {
        crate::lazy_io::pre_read_file(buf_addr, len, materialize)
    }
}

/// What `CreateFile*` does with a path, from its access and disposition.
fn create_intent(access: u32, disposition: u32) -> Intent {
    const WRITES: u32 = 0x4000_0000 | 0x1000_0000 | 0x2 | 0x4 | 0x10000; // GENERIC_WRITE/ALL, WRITE/APPEND_DATA, DELETE
    match disposition {
        1 | 2 => Intent::Create, // CREATE_NEW, CREATE_ALWAYS
        4 | 5 => Intent::Modify, // OPEN_ALWAYS, TRUNCATE_EXISTING: preserve lower existence
        _ if access & WRITES != 0 => Intent::Modify,
        _ => Intent::Read,
    }
}

/// What a C runtime open mode (`fopen`) does with its path.
fn mode_intent(mode: &str) -> Intent {
    if mode.contains('w') {
        Intent::Create
    } else if mode.contains('a') || mode.contains('+') {
        Intent::Modify
    } else {
        Intent::Read
    }
}

/// What `_open` flags do with a path.
fn oflag_intent(oflag: i32) -> Intent {
    const WRITE: i32 = 0x1 | 0x2; // _O_WRONLY | _O_RDWR
    const TRUNC: i32 = 0x200;
    if oflag & WRITE == 0 {
        Intent::Read
    } else if oflag & TRUNC != 0 {
        Intent::Create
    } else {
        Intent::Modify
    }
}

unsafe fn narrow_text(p: *const i8) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

unsafe fn wide_text(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    let len = (0..).take_while(|&i| unsafe { *p.add(i) } != 0).count();
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, len) })
}

/// # Safety
/// `p` is null or a NUL-terminated UTF-16 string.
unsafe fn wide_arg(p: *const u16, intent: Intent) -> Option<Vec<u16>> {
    if p.is_null() {
        return None;
    }
    // SAFETY: forwarded from the caller.
    let text = unsafe { wide_text(p) };
    let host = crate::vfs::global()
        .read()
        .ok()?
        .rewrite_for(&text, intent)?;
    Some(
        host.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect(),
    )
}

/// # Safety
/// `p` is null or a NUL-terminated string.
unsafe fn ansi_arg(p: *const i8, intent: Intent) -> Option<CString> {
    if p.is_null() {
        return None;
    }
    // SAFETY: forwarded from the caller.
    let text = unsafe { narrow_text(p) };
    let host = crate::vfs::global()
        .read()
        .ok()?
        .rewrite_for(&text, intent)?;
    CString::new(host.to_string_lossy().into_owned()).ok()
}

/// Wrapper whose first argument is a path (`W` = UTF-16, `A` = narrow).
macro_rules! wrap1 {
    ($name:ident, W, $intent:expr, $dll:literal, $sym:literal, ($($a:ident: $t:ty),*) -> $r:ty) => {
        #[allow(unused_variables)]
        unsafe extern "system" fn $name(path: *const u16, $($a: $t),*) -> $r {
            type F = unsafe extern "system" fn(*const u16, $($t),*) -> $r;
            // SAFETY: the host export has exactly this signature.
            let real: F = unsafe { std::mem::transmute(host_fn!($dll, $sym)) };
            let w = unsafe { wide_arg(path, $intent) };
            unsafe { real(w.as_ref().map_or(path, |v| v.as_ptr()), $($a),*) }
        }
    };
    ($name:ident, A, $intent:expr, $dll:literal, $sym:literal, ($($a:ident: $t:ty),*) -> $r:ty) => {
        #[allow(unused_variables)]
        unsafe extern "system" fn $name(path: *const i8, $($a: $t),*) -> $r {
            type F = unsafe extern "system" fn(*const i8, $($t),*) -> $r;
            // SAFETY: the host export has exactly this signature.
            let real: F = unsafe { std::mem::transmute(host_fn!($dll, $sym)) };
            let a = unsafe { ansi_arg(path, $intent) };
            unsafe { real(a.as_ref().map_or(path, |c| c.as_ptr()), $($a),*) }
        }
    };
}

/// Wrapper whose first two arguments are paths.
macro_rules! wrap2 {
    ($name:ident, W, $from:expr, $to:expr, $moves:expr, $dll:literal, $sym:literal, ($($a:ident: $t:ty),*) -> $r:ty) => {
        unsafe extern "system" fn $name(from: *const u16, to: *const u16, $($a: $t),*) -> $r {
            type F = unsafe extern "system" fn(*const u16, *const u16, $($t),*) -> $r;
            // SAFETY: the host export has exactly this signature.
            let real: F = unsafe { std::mem::transmute(host_fn!($dll, $sym)) };
            let (f, t) = unsafe { (wide_arg(from, $from), wide_arg(to, $to)) };
            let r = unsafe {
                real(f.as_ref().map_or(from, |v| v.as_ptr()), t.as_ref().map_or(to, |v| v.as_ptr()), $($a),*)
            };
            if $moves && r != 0 {
                crate::vfs::moved_away(&unsafe { wide_text(from) });
            }
            r
        }
    };
    ($name:ident, A, $from:expr, $to:expr, $moves:expr, $dll:literal, $sym:literal, ($($a:ident: $t:ty),*) -> $r:ty) => {
        unsafe extern "system" fn $name(from: *const i8, to: *const i8, $($a: $t),*) -> $r {
            type F = unsafe extern "system" fn(*const i8, *const i8, $($t),*) -> $r;
            // SAFETY: the host export has exactly this signature.
            let real: F = unsafe { std::mem::transmute(host_fn!($dll, $sym)) };
            let (f, t) = unsafe { (ansi_arg(from, $from), ansi_arg(to, $to)) };
            let r = unsafe {
                real(f.as_ref().map_or(from, |c| c.as_ptr()), t.as_ref().map_or(to, |c| c.as_ptr()), $($a),*)
            };
            if $moves && r != 0 {
                crate::vfs::moved_away(&unsafe { narrow_text(from) });
            }
            r
        }
    };
}

type Ptr = *mut c_void;

const INVALID_HANDLE_VALUE: Ptr = (-1isize) as Ptr;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_NO_MORE_FILES: u32 = 18;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;

#[repr(C)]
struct Win32FindDataW {
    file_attributes: u32,
    creation_time: [u32; 2],
    last_access_time: [u32; 2],
    last_write_time: [u32; 2],
    file_size_high: u32,
    file_size_low: u32,
    reserved0: u32,
    reserved1: u32,
    file_name: [u16; 260],
    alternate_file_name: [u16; 14],
}

#[repr(C)]
struct Win32FindDataA {
    file_attributes: u32,
    creation_time: [u32; 2],
    last_access_time: [u32; 2],
    last_write_time: [u32; 2],
    file_size_high: u32,
    file_size_low: u32,
    reserved0: u32,
    reserved1: u32,
    file_name: [u8; 260],
    alternate_file_name: [u8; 14],
}

struct MergedFindState {
    entries: Vec<MergedDirEntry>,
    next_index: usize,
}

fn merged_finds() -> &'static Mutex<HashMap<usize, MergedFindState>> {
    static MAP: OnceLock<Mutex<HashMap<usize, MergedFindState>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

static NEXT_FIND_HANDLE: AtomicUsize = AtomicUsize::new(0x7F00_0001);

unsafe fn set_last_error(code: u32) {
    type SetLastErrorFn = unsafe extern "system" fn(u32);
    let real: SetLastErrorFn = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "SetLastError")) };
    unsafe { real(code) };
}

unsafe fn write_find_data_w(out: Ptr, entry: &MergedDirEntry) {
    if out.is_null() {
        return;
    }
    let mut data: Win32FindDataW = unsafe { std::mem::zeroed() };
    data.file_attributes = if entry.is_dir {
        FILE_ATTRIBUTE_DIRECTORY
    } else {
        FILE_ATTRIBUTE_NORMAL
    };
    data.file_size_high = (entry.len >> 32) as u32;
    data.file_size_low = entry.len as u32;
    for (i, ch) in entry.name.encode_utf16().take(259).enumerate() {
        data.file_name[i] = ch;
    }
    unsafe { std::ptr::write(out as *mut Win32FindDataW, data) };
}

unsafe fn write_find_data_a(out: Ptr, entry: &MergedDirEntry) {
    if out.is_null() {
        return;
    }
    let mut data: Win32FindDataA = unsafe { std::mem::zeroed() };
    data.file_attributes = if entry.is_dir {
        FILE_ATTRIBUTE_DIRECTORY
    } else {
        FILE_ATTRIBUTE_NORMAL
    };
    data.file_size_high = (entry.len >> 32) as u32;
    data.file_size_low = entry.len as u32;
    for (i, &b) in entry.name.as_bytes().iter().take(259).enumerate() {
        data.file_name[i] = b;
    }
    unsafe { std::ptr::write(out as *mut Win32FindDataA, data) };
}

fn try_merged_find(pattern: &str) -> Option<Result<Vec<MergedDirEntry>, u32>> {
    let vfs = crate::vfs::global().read().ok()?;
    let entries = vfs.enumerate_overlay_dir(pattern)?;
    if entries.is_empty() {
        Some(Err(ERROR_FILE_NOT_FOUND))
    } else {
        Some(Ok(entries))
    }
}

unsafe extern "system" fn find_first_file_w(path: *const u16, data: Ptr) -> Ptr {
    if !path.is_null() {
        let text = unsafe { wide_text(path) };
        if let Some(res) = try_merged_find(&text) {
            return match res {
                Ok(entries) => {
                    unsafe { write_find_data_w(data, &entries[0]) };
                    let h = NEXT_FIND_HANDLE.fetch_add(2, Ordering::Relaxed);
                    merged_finds().lock().unwrap().insert(
                        h,
                        MergedFindState {
                            entries,
                            next_index: 1,
                        },
                    );
                    h as Ptr
                }
                Err(err) => {
                    unsafe { set_last_error(err) };
                    INVALID_HANDLE_VALUE
                }
            };
        }
    }
    type F = unsafe extern "system" fn(*const u16, Ptr) -> Ptr;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindFirstFileW")) };
    let w = unsafe { wide_arg(path, Intent::Read) };
    unsafe { real(w.as_ref().map_or(path, |v| v.as_ptr()), data) }
}

unsafe extern "system" fn find_first_file_a(path: *const i8, data: Ptr) -> Ptr {
    if !path.is_null() {
        let text = unsafe { narrow_text(path) };
        if let Some(res) = try_merged_find(&text) {
            return match res {
                Ok(entries) => {
                    unsafe { write_find_data_a(data, &entries[0]) };
                    let h = NEXT_FIND_HANDLE.fetch_add(2, Ordering::Relaxed);
                    merged_finds().lock().unwrap().insert(
                        h,
                        MergedFindState {
                            entries,
                            next_index: 1,
                        },
                    );
                    h as Ptr
                }
                Err(err) => {
                    unsafe { set_last_error(err) };
                    INVALID_HANDLE_VALUE
                }
            };
        }
    }
    type F = unsafe extern "system" fn(*const i8, Ptr) -> Ptr;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindFirstFileA")) };
    let a = unsafe { ansi_arg(path, Intent::Read) };
    unsafe { real(a.as_ref().map_or(path, |c| c.as_ptr()), data) }
}

unsafe extern "system" fn find_first_file_ex_w(
    path: *const u16,
    level: u32,
    data: Ptr,
    op: u32,
    filter: Ptr,
    flags: u32,
) -> Ptr {
    if !path.is_null() {
        let text = unsafe { wide_text(path) };
        if let Some(res) = try_merged_find(&text) {
            return match res {
                Ok(entries) => {
                    unsafe { write_find_data_w(data, &entries[0]) };
                    let h = NEXT_FIND_HANDLE.fetch_add(2, Ordering::Relaxed);
                    merged_finds().lock().unwrap().insert(
                        h,
                        MergedFindState {
                            entries,
                            next_index: 1,
                        },
                    );
                    h as Ptr
                }
                Err(err) => {
                    unsafe { set_last_error(err) };
                    INVALID_HANDLE_VALUE
                }
            };
        }
    }
    type F = unsafe extern "system" fn(*const u16, u32, Ptr, u32, Ptr, u32) -> Ptr;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindFirstFileExW")) };
    let w = unsafe { wide_arg(path, Intent::Read) };
    unsafe { real(w.as_ref().map_or(path, |v| v.as_ptr()), level, data, op, filter, flags) }
}

unsafe extern "system" fn find_first_file_ex_a(
    path: *const i8,
    level: u32,
    data: Ptr,
    op: u32,
    filter: Ptr,
    flags: u32,
) -> Ptr {
    if !path.is_null() {
        let text = unsafe { narrow_text(path) };
        if let Some(res) = try_merged_find(&text) {
            return match res {
                Ok(entries) => {
                    unsafe { write_find_data_a(data, &entries[0]) };
                    let h = NEXT_FIND_HANDLE.fetch_add(2, Ordering::Relaxed);
                    merged_finds().lock().unwrap().insert(
                        h,
                        MergedFindState {
                            entries,
                            next_index: 1,
                        },
                    );
                    h as Ptr
                }
                Err(err) => {
                    unsafe { set_last_error(err) };
                    INVALID_HANDLE_VALUE
                }
            };
        }
    }
    type F = unsafe extern "system" fn(*const i8, u32, Ptr, u32, Ptr, u32) -> Ptr;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindFirstFileExA")) };
    let a = unsafe { ansi_arg(path, Intent::Read) };
    unsafe { real(a.as_ref().map_or(path, |c| c.as_ptr()), level, data, op, filter, flags) }
}

unsafe extern "system" fn find_next_file_w(handle: Ptr, data: Ptr) -> i32 {
    let mut map = merged_finds().lock().unwrap();
    if let Some(state) = map.get_mut(&(handle as usize)) {
        if let Some(entry) = state.entries.get(state.next_index) {
            unsafe { write_find_data_w(data, entry) };
            state.next_index += 1;
            return 1;
        }
        drop(map);
        unsafe { set_last_error(ERROR_NO_MORE_FILES) };
        return 0;
    }
    drop(map);
    type F = unsafe extern "system" fn(Ptr, Ptr) -> i32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindNextFileW")) };
    unsafe { real(handle, data) }
}

unsafe extern "system" fn find_next_file_a(handle: Ptr, data: Ptr) -> i32 {
    let mut map = merged_finds().lock().unwrap();
    if let Some(state) = map.get_mut(&(handle as usize)) {
        if let Some(entry) = state.entries.get(state.next_index) {
            unsafe { write_find_data_a(data, entry) };
            state.next_index += 1;
            return 1;
        }
        drop(map);
        unsafe { set_last_error(ERROR_NO_MORE_FILES) };
        return 0;
    }
    drop(map);
    type F = unsafe extern "system" fn(Ptr, Ptr) -> i32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindNextFileA")) };
    unsafe { real(handle, data) }
}

unsafe extern "system" fn find_close(handle: Ptr) -> i32 {
    if merged_finds().lock().unwrap().remove(&(handle as usize)).is_some() {
        return 1;
    }
    type F = unsafe extern "system" fn(Ptr) -> i32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindClose")) };
    unsafe { real(handle) }
}

unsafe extern "system" fn delete_file_w(path: *const u16) -> i32 {
    type F = unsafe extern "system" fn(*const u16) -> i32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "DeleteFileW")) };
    let txn = if !path.is_null() {
        let text = unsafe { wide_text(path) };
        crate::vfs::global()
            .read()
            .ok()
            .and_then(|v| v.prepare_overlay_mutation(&text, Intent::Delete).ok().flatten())
    } else {
        None
    };
    let wide: Option<Vec<u16>> = txn.as_ref().map(|t| {
        t.target_path()
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    });
    let r = unsafe { real(wide.as_ref().map_or(path, |v| v.as_ptr())) };
    if r != 0
        && let Some(t) = txn
    {
        let _ = t.commit();
    }
    r
}

unsafe extern "system" fn delete_file_a(path: *const i8) -> i32 {
    type F = unsafe extern "system" fn(*const i8) -> i32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "DeleteFileA")) };
    let txn = if !path.is_null() {
        let text = unsafe { narrow_text(path) };
        crate::vfs::global()
            .read()
            .ok()
            .and_then(|v| v.prepare_overlay_mutation(&text, Intent::Delete).ok().flatten())
    } else {
        None
    };
    let ansi: Option<CString> = txn
        .as_ref()
        .and_then(|t| CString::new(t.target_path().to_string_lossy().into_owned()).ok());
    let r = unsafe { real(ansi.as_ref().map_or(path, |c| c.as_ptr())) };
    if r != 0
        && let Some(t) = txn
    {
        let _ = t.commit();
    }
    r
}

unsafe extern "system" fn remove_directory_w(path: *const u16) -> i32 {
    type F = unsafe extern "system" fn(*const u16) -> i32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "RemoveDirectoryW")) };
    let txn = if !path.is_null() {
        let text = unsafe { wide_text(path) };
        crate::vfs::global()
            .read()
            .ok()
            .and_then(|v| v.prepare_overlay_mutation(&text, Intent::RemoveDir).ok().flatten())
    } else {
        None
    };
    let wide: Option<Vec<u16>> = txn.as_ref().map(|t| {
        t.target_path()
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    });
    let r = unsafe { real(wide.as_ref().map_or(path, |v| v.as_ptr())) };
    if r != 0
        && let Some(t) = txn
    {
        let _ = t.commit();
    }
    r
}

unsafe extern "system" fn remove_directory_a(path: *const i8) -> i32 {
    type F = unsafe extern "system" fn(*const i8) -> i32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "RemoveDirectoryA")) };
    let txn = if !path.is_null() {
        let text = unsafe { narrow_text(path) };
        crate::vfs::global()
            .read()
            .ok()
            .and_then(|v| v.prepare_overlay_mutation(&text, Intent::RemoveDir).ok().flatten())
    } else {
        None
    };
    let ansi: Option<CString> = txn
        .as_ref()
        .and_then(|t| CString::new(t.target_path().to_string_lossy().into_owned()).ok());
    let r = unsafe { real(ansi.as_ref().map_or(path, |c| c.as_ptr())) };
    if r != 0
        && let Some(t) = txn
    {
        let _ = t.commit();
    }
    r
}

// CreateFile mutations must not clear a deletion marker before the host open
// succeeds. Capture the host last-error before committing, since CREATE_ALWAYS
// and OPEN_ALWAYS communicate preexistence through that value on success.
macro_rules! wrap_create {
    ($name:ident, $char:ty, $text:ident, $encode:expr, $sym:literal, $access:ident, $disp:ident, ($($a:ident: $t:ty),*)) => {
        unsafe extern "system" fn $name(path: *const $char, $($a: $t),*) -> Ptr {
            type F = unsafe extern "system" fn(*const $char, $($t),*) -> Ptr;
            let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", $sym)) };
            let intent = create_intent($access, $disp);
            if path.is_null() || intent == Intent::Read {
                let translated = if path.is_null() { None } else {
                    let text = unsafe { $text(path) };
                    crate::vfs::global().read().ok().and_then(|v| v.rewrite_for(&text, intent)).and_then($encode)
                };
                return unsafe { real(translated.as_ref().map_or(path, |p| p.as_ptr()), $($a),*) };
            }
            let text = unsafe { $text(path) };
            let prepared = match crate::vfs::global().read() {
                Ok(v) => v.prepare_overlay_mutation(&text, intent),
                Err(_) => Err(std::io::Error::other("VFS lock poisoned")),
            };
            let txn = match prepared {
                Ok(txn) => txn,
                Err(e) => { unsafe { set_last_error(e.raw_os_error().unwrap_or(5) as u32) }; return INVALID_HANDLE_VALUE; }
            };
            if $disp == 1 && txn.as_ref().is_some_and(|t| t.visible_exists()) {
                drop(txn);
                unsafe { set_last_error(80) }; // ERROR_FILE_EXISTS
                return INVALID_HANDLE_VALUE;
            }
            let existed = txn.as_ref().is_some_and(|t| t.visible_exists());
            let translated = match txn.as_ref() {
                Some(t) => match ($encode)(t.target_path().to_path_buf()) {
                    Some(p) => Some(p),
                    None => { drop(txn); unsafe { set_last_error(123) }; return INVALID_HANDLE_VALUE; }
                },
                None => None,
            };
            let handle = unsafe { real(translated.as_ref().map_or(path, |p| p.as_ptr()), $($a),*) };
            type GetError = unsafe extern "system" fn() -> u32;
            let get_error: GetError = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetLastError")) };
            let last_error = unsafe { get_error() };
            if handle != INVALID_HANDLE_VALUE {
                if let Some(t) = txn {
                    if let Err(e) = t.commit() {
                        type Close = unsafe extern "system" fn(Ptr) -> i32;
                        let close: Close = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "CloseHandle")) };
                        unsafe { close(handle); set_last_error(e.raw_os_error().unwrap_or(5) as u32); }
                        return INVALID_HANDLE_VALUE;
                    }
                }
                unsafe { set_last_error(if existed && ($disp == 2 || $disp == 4) { 183 } else { last_error }) };
            } else {
                drop(txn);
                unsafe { set_last_error(last_error) };
            }
            handle
        }
    }
}
wrap_create!(create_file_w, u16, wide_text, |p: std::path::PathBuf| Some(p.as_os_str().encode_wide().chain(std::iter::once(0)).collect::<Vec<u16>>()), "CreateFileW", access, disp, (access: u32, share: u32, sa: Ptr, disp: u32, flags: u32, template: Ptr));
wrap_create!(create_file_a, i8, narrow_text, |p: std::path::PathBuf| CString::new(p.to_string_lossy().into_owned()).ok(), "CreateFileA", access, disp, (access: u32, share: u32, sa: Ptr, disp: u32, flags: u32, template: Ptr));
wrap_create!(create_file_2, u16, wide_text, |p: std::path::PathBuf| Some(p.as_os_str().encode_wide().chain(std::iter::once(0)).collect::<Vec<u16>>()), "CreateFile2", access, disp, (access: u32, share: u32, disp: u32, params: Ptr));
wrap1!(get_file_attributes_w, W, Intent::Read, "kernel32.dll", "GetFileAttributesW", () -> u32);
wrap1!(get_file_attributes_a, A, Intent::Read, "kernel32.dll", "GetFileAttributesA", () -> u32);
wrap1!(get_file_attributes_ex_w, W, Intent::Read, "kernel32.dll", "GetFileAttributesExW", (level: u32, info: Ptr) -> i32);
wrap1!(get_file_attributes_ex_a, A, Intent::Read, "kernel32.dll", "GetFileAttributesExA", (level: u32, info: Ptr) -> i32);
wrap1!(create_directory_w, W, Intent::Create, "kernel32.dll", "CreateDirectoryW", (sa: Ptr) -> i32);
wrap1!(create_directory_a, A, Intent::Create, "kernel32.dll", "CreateDirectoryA", (sa: Ptr) -> i32);
wrap2!(move_file_ex_w, W, Intent::Modify, Intent::Create, true, "kernel32.dll", "MoveFileExW", (flags: u32) -> i32);
wrap2!(move_file_ex_a, A, Intent::Modify, Intent::Create, true, "kernel32.dll", "MoveFileExA", (flags: u32) -> i32);
wrap2!(copy_file_w, W, Intent::Read, Intent::Create, false, "kernel32.dll", "CopyFileW", (fail: i32) -> i32);
wrap2!(copy_file_a, A, Intent::Read, Intent::Create, false, "kernel32.dll", "CopyFileA", (fail: i32) -> i32);
wrap2!(move_file_w, W, Intent::Modify, Intent::Create, true, "kernel32.dll", "MoveFileW", () -> i32);
wrap2!(move_file_a, A, Intent::Modify, Intent::Create, true, "kernel32.dll", "MoveFileA", () -> i32);
wrap1!(set_file_attributes_w, W, Intent::Modify, "kernel32.dll", "SetFileAttributesW", (attrs: u32) -> i32);
wrap1!(set_file_attributes_a, A, Intent::Modify, "kernel32.dll", "SetFileAttributesA", (attrs: u32) -> i32);
wrap1!(get_full_path_name_w, W, Intent::Read, "kernel32.dll", "GetFullPathNameW", (len: u32, buf: *mut u16, file_part: *mut *mut u16) -> u32);
wrap1!(get_full_path_name_a, A, Intent::Read, "kernel32.dll", "GetFullPathNameA", (len: u32, buf: *mut i8, file_part: *mut *mut i8) -> u32);
wrap1!(get_disk_free_space_ex_w, W, Intent::Read, "kernel32.dll", "GetDiskFreeSpaceExW", (avail: *mut u64, total: *mut u64, free: *mut u64) -> i32);
wrap2!(create_directory_ex_w, W, Intent::Read, Intent::Create, false, "kernel32.dll", "CreateDirectoryExW", (sa: Ptr) -> i32);
wrap1!(crt_fopen, A, mode_intent(&narrow_text(mode)), "ucrtbase.dll", "fopen", (mode: *const i8) -> Ptr);
wrap1!(crt_wfopen, W, mode_intent(&wide_text(mode)), "ucrtbase.dll", "_wfopen", (mode: *const u16) -> Ptr);
wrap1!(crt_open, A, oflag_intent(oflag), "ucrtbase.dll", "_open", (oflag: i32, pmode: i32) -> i32);
wrap1!(crt_wopen, W, oflag_intent(oflag), "ucrtbase.dll", "_wopen", (oflag: i32, pmode: i32) -> i32);
wrap1!(crt_stat64, A, Intent::Read, "ucrtbase.dll", "_stat64", (buf: Ptr) -> i32);
wrap1!(crt_wstat64, W, Intent::Read, "ucrtbase.dll", "_wstat64", (buf: Ptr) -> i32);
wrap1!(crt_access, A, Intent::Read, "ucrtbase.dll", "_access", (mode: i32) -> i32);
wrap1!(crt_waccess, W, Intent::Read, "ucrtbase.dll", "_waccess", (mode: i32) -> i32);

unsafe extern "system" fn crt_fopen_s(out: *mut Ptr, path: *const i8, mode: *const i8) -> i32 {
    type F = unsafe extern "system" fn(*mut Ptr, *const i8, *const i8) -> i32;
    // SAFETY: the host export has exactly this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("ucrtbase.dll", "fopen_s")) };
    let a = unsafe { ansi_arg(path, mode_intent(&narrow_text(mode))) };
    unsafe { real(out, a.as_ref().map_or(path, |c| c.as_ptr()), mode) }
}

unsafe extern "system" fn crt_wfopen_s(out: *mut Ptr, path: *const u16, mode: *const u16) -> i32 {
    type F = unsafe extern "system" fn(*mut Ptr, *const u16, *const u16) -> i32;
    // SAFETY: the host export has exactly this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("ucrtbase.dll", "_wfopen_s")) };
    let w = unsafe { wide_arg(path, mode_intent(&wide_text(mode))) };
    unsafe { real(out, w.as_ref().map_or(path, |v| v.as_ptr()), mode) }
}

/// Whether `dll` is one whose path-taking exports we wrap.
fn wraps_dll(dll: &str) -> bool {
    let d = dll.to_ascii_lowercase();
    d.starts_with("kernel32")
        || d.starts_with("kernelx")
        || d.starts_with("kernelbase")
        || d.starts_with("api-ms-win-core-file-")
        || d.starts_with("api-ms-win-crt-stdio-")
        || d.starts_with("ucrtbase")
        || d.starts_with("msvcrt")
}

/// The wrapper for `dll!func`, if it is a path-taking import we route.
pub(crate) fn file_override(dll: &str, func: &str) -> Option<usize> {
    if !wraps_dll(dll) {
        return None;
    }
    let f: usize = match func {
        "CreateFileW" => create_file_w as *const () as usize,
        "CreateFileA" => create_file_a as *const () as usize,
        "CreateFile2" => create_file_2 as *const () as usize,
        "GetFileAttributesW" => get_file_attributes_w as *const () as usize,
        "GetFileAttributesA" => get_file_attributes_a as *const () as usize,
        "GetFileAttributesExW" => get_file_attributes_ex_w as *const () as usize,
        "GetFileAttributesExA" => get_file_attributes_ex_a as *const () as usize,
        "FindFirstFileW" => find_first_file_w as *const () as usize,
        "FindFirstFileA" => find_first_file_a as *const () as usize,
        "FindFirstFileExW" => find_first_file_ex_w as *const () as usize,
        "FindFirstFileExA" => find_first_file_ex_a as *const () as usize,
        "FindNextFileW" => find_next_file_w as *const () as usize,
        "FindNextFileA" => find_next_file_a as *const () as usize,
        "FindClose" => find_close as *const () as usize,
        "CreateDirectoryW" => create_directory_w as *const () as usize,
        "CreateDirectoryA" => create_directory_a as *const () as usize,
        "DeleteFileW" => delete_file_w as *const () as usize,
        "DeleteFileA" => delete_file_a as *const () as usize,
        "RemoveDirectoryW" => remove_directory_w as *const () as usize,
        "RemoveDirectoryA" => remove_directory_a as *const () as usize,
        "MoveFileExW" => move_file_ex_w as *const () as usize,
        "MoveFileExA" => move_file_ex_a as *const () as usize,
        "CopyFileW" => copy_file_w as *const () as usize,
        "CopyFileA" => copy_file_a as *const () as usize,
        "MoveFileW" => move_file_w as *const () as usize,
        "MoveFileA" => move_file_a as *const () as usize,
        "SetFileAttributesW" => set_file_attributes_w as *const () as usize,
        "SetFileAttributesA" => set_file_attributes_a as *const () as usize,
        "GetFullPathNameW" => get_full_path_name_w as *const () as usize,
        "GetFullPathNameA" => get_full_path_name_a as *const () as usize,
        "GetDiskFreeSpaceExW" => get_disk_free_space_ex_w as *const () as usize,
        "CreateDirectoryExW" => create_directory_ex_w as *const () as usize,
        "fopen" => crt_fopen as *const () as usize,
        "_wfopen" => crt_wfopen as *const () as usize,
        "fopen_s" => crt_fopen_s as *const () as usize,
        "_wfopen_s" => crt_wfopen_s as *const () as usize,
        "_open" => crt_open as *const () as usize,
        "_wopen" => crt_wopen as *const () as usize,
        "_stat64" => crt_stat64 as *const () as usize,
        "_wstat64" => crt_wstat64 as *const () as usize,
        "_access" => crt_access as *const () as usize,
        "_waccess" => crt_waccess as *const () as usize,
        _ => return None,
    };
    Some(f)
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn create_file_overlay_preserves_whiteouts_and_lower_existence() {
        let root = std::env::temp_dir().join(format!("strata-files-create-{}", std::process::id()));
        let lower = root.join("lower");
        let upper = root.join("upper");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&lower).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("existing.bin"), b"original").unwrap();
        std::fs::write(lower.join("deleted.bin"), b"hidden").unwrap();
        std::fs::write(upper.join("deleted.bin.strata-whiteout"), b"").unwrap();
        {
            let mut vfs = crate::vfs::global().write().unwrap();
            vfs.mount('N', &lower);
            vfs.overlay('N', &upper);
        }
        let null = std::ptr::null_mut();
        let create = |name: &CStr, access, disp| unsafe {
            create_file_a(name.as_ptr(), access, 7, null, disp, 0x80, null)
        };
        let hidden = c"N:\\deleted.bin";
        assert_eq!(unsafe { create_file_a(hidden.as_ptr(), 0x4000_0000, 7, null, 2, u32::MAX, null) }, INVALID_HANDLE_VALUE);
        assert!(upper.join("deleted.bin.strata-whiteout").exists());
        assert_eq!(create(c"N:\\existing.bin", 0x4000_0000, 1), INVALID_HANDLE_VALUE);
        let handle = create(hidden, 0x4000_0000, 2);
        assert_ne!(handle, INVALID_HANDLE_VALUE);
        let close: unsafe extern "system" fn(Ptr) -> i32 = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "CloseHandle")) };
        assert_ne!(unsafe { close(handle) }, 0);
        assert!(!upper.join("deleted.bin.strata-whiteout").exists());
        assert_eq!(std::fs::read(lower.join("existing.bin")).unwrap(), b"original");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn wrapped_file_calls_land_in_the_mounted_folder() {
        let root = std::env::temp_dir().join(format!("strata-files-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("hello.txt"), b"hi").unwrap();
        // Drive Q is used by this test only.
        crate::vfs::global().write().unwrap().mount('Q', &root);

        type GetAttrW = unsafe extern "system" fn(*const u16) -> u32;
        type GetAttrA = unsafe extern "system" fn(*const i8) -> u32;
        let w: GetAttrW = unsafe {
            std::mem::transmute(file_override("kernelx.dll", "GetFileAttributesW").unwrap())
        };
        let a: GetAttrA = unsafe {
            std::mem::transmute(file_override("KERNEL32.dll", "GetFileAttributesA").unwrap())
        };
        let wide: Vec<u16> = r"Q:\hello.txt".encode_utf16().chain([0]).collect();
        const INVALID: u32 = u32::MAX;
        assert_ne!(unsafe { w(wide.as_ptr()) }, INVALID);
        assert_ne!(unsafe { a(c"q:/hello.txt".as_ptr()) }, INVALID);
        assert_eq!(unsafe { a(c"q:/missing.txt".as_ptr()) }, INVALID);

        type CreateDir = unsafe extern "system" fn(*const i8, Ptr) -> i32;
        let mkdir: CreateDir = unsafe {
            std::mem::transmute(file_override("kernel32.dll", "CreateDirectoryA").unwrap())
        };
        assert_ne!(
            unsafe { mkdir(c"Q:\\made".as_ptr(), std::ptr::null_mut()) },
            0
        );
        assert!(root.join("made").is_dir());

        assert_eq!(file_override("user32.dll", "CreateFileW"), None);
        assert_eq!(file_override("kernel32.dll", "Sleep"), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn find_first_next_close_merges_overlay_and_suppresses_whiteouts() {
        let root = std::env::temp_dir().join(format!("strata-files-find-{}", std::process::id()));
        let lower = root.join("lower");
        let upper = root.join("upper");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&lower).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("one.bin"), b"1").unwrap();
        std::fs::write(lower.join("two.bin"), b"22").unwrap();
        std::fs::write(lower.join("gone.bin"), b"333").unwrap();
        std::fs::write(upper.join("two.bin"), b"2222").unwrap();
        std::fs::write(upper.join("three.bin"), b"4").unwrap();
        std::fs::write(upper.join("gone.bin.strata-whiteout"), b"").unwrap();

        {
            let mut vfs = crate::vfs::global().write().unwrap();
            vfs.mount('P', &lower);
            vfs.overlay('P', &upper);
        }

        type FindFirstA = unsafe extern "system" fn(*const i8, Ptr) -> Ptr;
        type FindNextA = unsafe extern "system" fn(Ptr, Ptr) -> i32;
        type FindCloseFn = unsafe extern "system" fn(Ptr) -> i32;
        let first: FindFirstA = unsafe {
            std::mem::transmute(file_override("kernel32.dll", "FindFirstFileA").unwrap())
        };
        let next: FindNextA = unsafe {
            std::mem::transmute(file_override("kernel32.dll", "FindNextFileA").unwrap())
        };
        let close: FindCloseFn = unsafe {
            std::mem::transmute(file_override("kernel32.dll", "FindClose").unwrap())
        };

        let mut data: Win32FindDataA = unsafe { std::mem::zeroed() };
        let h = unsafe { first(c"P:\\*.bin".as_ptr(), (&mut data as *mut Win32FindDataA).cast()) };
        assert_ne!(h, INVALID_HANDLE_VALUE);
        let mut found = Vec::new();
        loop {
            let name = unsafe { CStr::from_ptr(data.file_name.as_ptr().cast()) }
                .to_string_lossy()
                .into_owned();
            found.push((name, data.file_size_low));
            if unsafe { next(h, (&mut data as *mut Win32FindDataA).cast()) } == 0 {
                break;
            }
        }
        assert_eq!(unsafe { close(h) }, 1);
        assert_eq!(found.len(), 3);
        assert!(found.iter().any(|(n, sz)| n == "one.bin" && *sz == 1));
        assert!(found.iter().any(|(n, sz)| n == "two.bin" && *sz == 4));
        assert!(found.iter().any(|(n, sz)| n == "three.bin" && *sz == 1));
        assert!(!found.iter().any(|(n, _)| n == "gone.bin"));

        let _ = std::fs::remove_dir_all(&root);
    }
}
