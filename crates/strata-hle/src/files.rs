//! Path-taking title imports, routed through the [`crate::vfs`].
//!
//! Titles build paths on console drives (`D:\`, `T:\`, `S:\`, ...). Every
//! path-taking import of kernel32/kernelx and the C runtime that the title
//! binds is replaced by a wrapper that rewrites a path on a mounted drive to
//! the host folder behind it, then calls the host's own function. Paths on
//! other drives reach the host unchanged.

#[cfg(not(windows))]
use crate::no_windows::OsStrExt as _;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use std::path::PathBuf;

use crate::vfs::{EnumerateError, Intent, MergedDirEntry, OverlayTxn};

/// Materializes any lazily-committed pages overlapping `[buf_addr, buf_addr + len)`
/// before a file read/write syscall (`lazy_io.rs`).
pub fn materialize_io_buffer<F>(
    buf_addr: usize,
    len: usize,
    is_write: bool,
    materialize: F,
) -> usize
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

type Ptr = *mut c_void;

const INVALID_HANDLE_VALUE: Ptr = (-1isize) as Ptr;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_INVALID_NAME: u32 = 123;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
/// `CP_ACP`: narrow (`A`) file APIs use the active code page.
const CP_ACP: u32 = 0;
/// `EACCES`, returned by `fopen_s` when the path cannot be translated.
const EACCES: i32 = 13;

unsafe fn set_last_error(code: u32) {
    type SetLastErrorFn = unsafe extern "win64" fn(u32);
    let real: SetLastErrorFn =
        unsafe { std::mem::transmute(host_fn!("kernel32.dll", "SetLastError")) };
    unsafe { real(code) };
}

fn last_error() -> u32 {
    type GetError = unsafe extern "win64" fn() -> u32;
    let get_error: GetError =
        unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetLastError")) };
    unsafe { get_error() }
}

/// Active-code-page bytes to text (`MultiByteToWideChar(CP_ACP)`), as the
/// host's narrow file APIs interpret them.
fn acp_decode(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    if bytes.is_ascii() {
        return String::from_utf8_lossy(bytes).into_owned();
    }
    type F = unsafe extern "win64" fn(u32, u32, *const u8, i32, *mut u16, i32) -> i32;
    let convert: F =
        unsafe { std::mem::transmute(host_fn!("kernel32.dll", "MultiByteToWideChar")) };
    let Ok(len) = i32::try_from(bytes.len()) else {
        return String::from_utf8_lossy(bytes).into_owned();
    };
    let mut wide = vec![0u16; bytes.len()];
    // SAFETY: both buffers are sized by their passed lengths.
    let n = unsafe { convert(CP_ACP, 0, bytes.as_ptr(), len, wide.as_mut_ptr(), len) };
    if n <= 0 {
        return String::from_utf8_lossy(bytes).into_owned();
    }
    String::from_utf16_lossy(&wide[..n as usize])
}

/// Text to active-code-page bytes (`WideCharToMultiByte(CP_ACP)`); `None`
/// when a character has no representation (a lossy `?` would name another
/// file).
fn acp_encode(text: &std::ffi::OsStr) -> Option<Vec<u8>> {
    let wide: Vec<u16> = text.encode_wide().collect();
    if wide.is_empty() {
        return Some(Vec::new());
    }
    if wide.iter().all(|&c| c < 0x80) {
        return Some(wide.iter().map(|&c| c as u8).collect());
    }
    type F = unsafe extern "win64" fn(
        u32,
        u32,
        *const u16,
        i32,
        *mut u8,
        i32,
        *const u8,
        *mut i32,
    ) -> i32;
    let convert: F =
        unsafe { std::mem::transmute(host_fn!("kernel32.dll", "WideCharToMultiByte")) };
    let len = i32::try_from(wide.len()).ok()?;
    let cap = len.checked_mul(4)?;
    let mut out = vec![0u8; cap as usize];
    let mut defaulted = 0i32;
    // SAFETY: buffers sized by their passed lengths; `defaulted` is valid.
    let n = unsafe {
        convert(
            CP_ACP,
            0,
            wide.as_ptr(),
            len,
            out.as_mut_ptr(),
            cap,
            std::ptr::null(),
            &mut defaulted,
        )
    };
    if n <= 0 || defaulted != 0 {
        return None;
    }
    out.truncate(n as usize);
    Some(out)
}

unsafe fn narrow_text(p: *const i8) -> String {
    if p.is_null() {
        return String::new();
    }
    acp_decode(unsafe { CStr::from_ptr(p) }.to_bytes())
}

unsafe fn wide_text(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    let len = (0..).take_while(|&i| unsafe { *p.add(i) } != 0).count();
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, len) })
}

fn encode_w(p: PathBuf) -> Option<Vec<u16>> {
    Some(
        p.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect(),
    )
}

fn encode_a(p: PathBuf) -> Option<CString> {
    CString::new(acp_encode(p.as_os_str())?).ok()
}

/// How a guest path reaches the host call.
enum Translated<P> {
    /// Not on a mounted drive: the guest path is passed unchanged.
    Passthrough,
    /// The host path, with the overlay transaction to settle after the call.
    Host(P, Option<OverlayTxn>),
    /// A mounted path that cannot be translated: fail with this Win32 error
    /// rather than touching the host path of the same name.
    Fail(u32),
}

fn translate<P>(text: &str, intent: Intent, encode: fn(PathBuf) -> Option<P>) -> Translated<P> {
    let Ok(vfs) = crate::vfs::global().read() else {
        return Translated::Fail(ERROR_ACCESS_DENIED);
    };
    if intent == Intent::Read {
        return match vfs.rewrite_for(text, intent) {
            Some(p) => encode(p).map_or(Translated::Fail(ERROR_INVALID_NAME), |p| {
                Translated::Host(p, None)
            }),
            None if vfs.is_mounted(text) => Translated::Fail(ERROR_ACCESS_DENIED),
            None => Translated::Passthrough,
        };
    }
    match vfs.prepare_overlay_mutation(text, intent) {
        Ok(None) => Translated::Passthrough,
        Ok(Some(txn)) => match encode(txn.target_path().to_path_buf()) {
            Some(p) => Translated::Host(p, Some(txn)),
            None => Translated::Fail(ERROR_INVALID_NAME),
        },
        Err(e) => Translated::Fail(e.raw_os_error().map_or(ERROR_ACCESS_DENIED, |c| c as u32)),
    }
}

/// The title's paths on console drives that the host reported missing
/// (`ERROR_FILE_NOT_FOUND`/`ERROR_PATH_NOT_FOUND`), first seen first, and
/// the count of every miss.
static MISSING: Mutex<Missing> = Mutex::new(Missing {
    logged: Vec::new(),
    total: 0,
});
/// Distinct missing paths written to the log as they happen (and tracked
/// for de-duplication); the crash report repeats the first `MISSING_REPORT`.
const MISSING_LOG: usize = 256;
const MISSING_REPORT: usize = 64;

struct Missing {
    /// Distinct paths, in the order they were first missed.
    logged: Vec<String>,
    /// Every miss, repeats included.
    total: usize,
}

/// What `note_missing` should write for one miss.
#[derive(Debug, PartialEq, Eq)]
enum MissLog {
    Line,
    Cap,
    Quiet,
}

impl Missing {
    fn record(&mut self, text: &str) -> MissLog {
        self.total += 1;
        if self.logged.iter().any(|p| p.eq_ignore_ascii_case(text)) {
            return MissLog::Quiet;
        }
        if self.logged.len() < MISSING_LOG {
            self.logged.push(text.to_owned());
            return MissLog::Line;
        }
        if self.logged.len() == MISSING_LOG {
            // One past the cap marks that the log stopped listing misses.
            self.logged.push(String::new());
            return MissLog::Cap;
        }
        MissLog::Quiet
    }
}

/// Records a failed host call on a translated console path when it failed
/// because the file or folder does not exist. Preserves the last error.
fn note_missing(text: &str) {
    note_missing_path(text, last_error());
}

/// Records `text` as missing when `code` is `ERROR_FILE_NOT_FOUND` or
/// `ERROR_PATH_NOT_FOUND`; the thread's last error is left as `code`.
pub(crate) fn note_missing_path(text: &str, code: u32) {
    if code != 2 && code != 3 {
        return;
    }
    let log = MISSING
        .lock()
        .map_or(MissLog::Quiet, |mut m| m.record(text));
    match log {
        MissLog::Line => crate::crash::log_line(&format!("title file not found: {text}")),
        MissLog::Cap => crate::crash::log_line(
            "title file not found: further missing paths are counted, not logged",
        ),
        MissLog::Quiet => {}
    }
    unsafe { set_last_error(code) };
}

/// The first missing console paths (at most 64) and how many misses there were.
pub fn missing_title_files() -> (Vec<String>, usize) {
    MISSING.lock().map_or_else(
        |_| (Vec::new(), 0),
        |m| {
            let paths = m
                .logged
                .iter()
                .filter(|p| !p.is_empty())
                .take(MISSING_REPORT);
            (paths.cloned().collect(), m.total)
        },
    )
}

/// Settles an overlay transaction after its host call, preserving the call's
/// last-error value. A whiteout or opaque marker that cannot be updated after
/// a successful create leaves the lower entry hidden, which matches what the
/// title just created, so the call still reports success.
fn settle(txn: Option<OverlayTxn>, succeeded: bool) {
    let saved = last_error();
    if let Some(txn) = txn {
        if succeeded {
            if let Err(e) = txn.commit() {
                crate::crash::log_line(&format!("vfs: overlay commit after host call failed: {e}"));
            }
        } else {
            drop(txn);
        }
    }
    unsafe { set_last_error(saved) };
}

/// Runs a host call on a translated path: passthrough off mounted drives,
/// fail closed when translation fails, and commit or roll back the overlay
/// mutation by the call's result.
fn run_path_call<P, R>(
    text: Option<String>,
    intent: Intent,
    encode: fn(PathBuf) -> Option<P>,
    call: impl FnOnce(Option<&P>) -> R,
    failed: R,
    succeeded: impl FnOnce(&R) -> bool,
) -> R {
    let Some(text) = text else { return call(None) };
    match translate(&text, intent, encode) {
        Translated::Passthrough => call(None),
        Translated::Fail(code) => {
            unsafe { set_last_error(code) };
            failed
        }
        Translated::Host(p, txn) => {
            let r = call(Some(&p));
            let ok = succeeded(&r);
            settle(txn, ok);
            if !ok {
                note_missing(&text);
            }
            r
        }
    }
}

/// Wrapper whose first argument is a path (`W` = UTF-16, `A` = narrow).
/// `fail` is returned when a mounted path cannot be translated; `ok` tells
/// whether the host call succeeded (and the overlay mutation commits).
macro_rules! wrap1 {
    ($name:ident, W, $intent:expr, $dll:literal, $sym:literal, ($($a:ident: $t:ty),*) -> $r:ty, fail = $fail:expr, ok = $ok:expr) => {
        #[allow(unused_variables)]
        unsafe extern "win64" fn $name(path: *const u16, $($a: $t),*) -> $r {
            type F = unsafe extern "win64" fn(*const u16, $($t),*) -> $r;
            // SAFETY: the host export has exactly this signature.
            let real: F = unsafe { std::mem::transmute(host_fn!($dll, $sym)) };
            let text = (!path.is_null()).then(|| unsafe { wide_text(path) });
            run_path_call(text, $intent, encode_w,
                |p| unsafe { real(p.map_or(path, |v| v.as_ptr()), $($a),*) }, $fail, $ok)
        }
    };
    ($name:ident, A, $intent:expr, $dll:literal, $sym:literal, ($($a:ident: $t:ty),*) -> $r:ty, fail = $fail:expr, ok = $ok:expr) => {
        #[allow(unused_variables)]
        unsafe extern "win64" fn $name(path: *const i8, $($a: $t),*) -> $r {
            type F = unsafe extern "win64" fn(*const i8, $($t),*) -> $r;
            // SAFETY: the host export has exactly this signature.
            let real: F = unsafe { std::mem::transmute(host_fn!($dll, $sym)) };
            let text = (!path.is_null()).then(|| unsafe { narrow_text(path) });
            run_path_call(text, $intent, encode_a,
                |p| unsafe { real(p.map_or(path, |c| c.as_ptr()), $($a),*) }, $fail, $ok)
        }
    };
}

/// Wrapper whose first two arguments are paths (returns a Win32 `BOOL`).
/// Both sides are translated before the call and their overlay mutations are
/// committed only if the call succeeds; a move whites out its lower source.
macro_rules! wrap2 {
    ($name:ident, $char:ty, $text:ident, $encode:ident, $from:expr, $to:expr, $moves:expr, $dll:literal, $sym:literal, ($($a:ident: $t:ty),*), $no_replace:expr) => {
        unsafe extern "win64" fn $name(from: *const $char, to: *const $char, $($a: $t),*) -> i32 {
            type F = unsafe extern "win64" fn(*const $char, *const $char, $($t),*) -> i32;
            // SAFETY: the host export has exactly this signature.
            let real: F = unsafe { std::mem::transmute(host_fn!($dll, $sym)) };
            let side = |p: *const $char, intent| {
                if p.is_null() { Translated::Passthrough } else { translate(&unsafe { $text(p) }, intent, $encode) }
            };
            let (f, f_txn) = match side(from, $from) {
                Translated::Passthrough => (None, None),
                Translated::Host(p, txn) => (Some(p), txn),
                Translated::Fail(code) => { unsafe { set_last_error(code) }; return 0; }
            };
            let (t, t_txn) = match side(to, $to) {
                Translated::Passthrough => (None, None),
                Translated::Host(p, txn) => (Some(p), txn),
                Translated::Fail(code) => { drop(f_txn); unsafe { set_last_error(code) }; return 0; }
            };
            if $no_replace && t_txn.as_ref().is_some_and(|txn| txn.visible_exists()) {
                drop(t_txn);
                drop(f_txn);
                unsafe { set_last_error(80) }; // ERROR_FILE_EXISTS
                return 0;
            }
            let r = unsafe {
                real(f.as_ref().map_or(from, |v| v.as_ptr()), t.as_ref().map_or(to, |v| v.as_ptr()), $($a),*)
            };
            settle(t_txn, r != 0);
            settle(f_txn, r != 0);
            if $moves && r != 0 {
                let saved = last_error();
                crate::vfs::moved_away(&unsafe { $text(from) });
                unsafe { set_last_error(saved) };
            }
            r
        }
    };
}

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

/// Writes `entry` as `WIN32_FIND_DATAW`; `false` (nothing written) when the
/// name does not fit `MAX_PATH`.
unsafe fn write_find_data_w(out: Ptr, entry: &MergedDirEntry) -> bool {
    let name: Vec<u16> = entry.name.encode_utf16().collect();
    if name.len() >= 260 {
        return false;
    }
    if out.is_null() {
        return true;
    }
    let mut data: Win32FindDataW = unsafe { std::mem::zeroed() };
    data.file_attributes = if entry.is_dir {
        FILE_ATTRIBUTE_DIRECTORY
    } else {
        FILE_ATTRIBUTE_NORMAL
    };
    data.file_size_high = (entry.len >> 32) as u32;
    data.file_size_low = entry.len as u32;
    data.file_name[..name.len()].copy_from_slice(&name);
    unsafe { std::ptr::write(out as *mut Win32FindDataW, data) };
    true
}

/// Writes `entry` as `WIN32_FIND_DATAA` in the active code page; `false`
/// when the name cannot be represented or does not fit.
unsafe fn write_find_data_a(out: Ptr, entry: &MergedDirEntry) -> bool {
    let Some(name) = acp_encode(std::ffi::OsStr::new(&entry.name)) else {
        return false;
    };
    if name.len() >= 260 {
        return false;
    }
    if out.is_null() {
        return true;
    }
    let mut data: Win32FindDataA = unsafe { std::mem::zeroed() };
    data.file_attributes = if entry.is_dir {
        FILE_ATTRIBUTE_DIRECTORY
    } else {
        FILE_ATTRIBUTE_NORMAL
    };
    data.file_size_high = (entry.len >> 32) as u32;
    data.file_size_low = entry.len as u32;
    data.file_name[..name.len()].copy_from_slice(&name);
    unsafe { std::ptr::write(out as *mut Win32FindDataA, data) };
    true
}

type WriteFindData = unsafe fn(Ptr, &MergedDirEntry) -> bool;

/// The merged overlay listing for `pattern`, or the Win32 error that
/// `FindFirstFile` reports; `None` off overlaid drives.
fn try_merged_find(
    pattern: &str,
    write: WriteFindData,
) -> Option<Result<Vec<MergedDirEntry>, u32>> {
    let vfs = crate::vfs::global().read().ok()?;
    Some(match vfs.enumerate_overlay_dir_checked(pattern)? {
        // Names a narrow caller cannot receive are left out, as entries the
        // host would only list by a lossy name.
        Ok(entries) => {
            let entries: Vec<_> = entries
                .into_iter()
                .filter(|e| unsafe { write(std::ptr::null_mut(), e) })
                .collect();
            if entries.is_empty() {
                Err(ERROR_FILE_NOT_FOUND)
            } else {
                Ok(entries)
            }
        }
        Err(EnumerateError::PathNotFound) => Err(ERROR_PATH_NOT_FOUND),
        Err(EnumerateError::Denied) => Err(ERROR_ACCESS_DENIED),
    })
}

/// `FindFirstFile*` over a merged overlay listing; `None` off overlaid drives.
unsafe fn merged_find_first(text: &str, data: Ptr, write: WriteFindData) -> Option<Ptr> {
    Some(match try_merged_find(text, write)? {
        Ok(entries) => {
            unsafe { write(data, &entries[0]) };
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
    })
}

unsafe extern "win64" fn find_first_file_w(path: *const u16, data: Ptr) -> Ptr {
    let text = (!path.is_null()).then(|| unsafe { wide_text(path) });
    if let Some(text) = &text
        && let Some(h) = unsafe { merged_find_first(text, data, write_find_data_w) }
    {
        return h;
    }
    type F = unsafe extern "win64" fn(*const u16, Ptr) -> Ptr;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindFirstFileW")) };
    run_path_call(
        text,
        Intent::Read,
        encode_w,
        |p| unsafe { real(p.map_or(path, |v| v.as_ptr()), data) },
        INVALID_HANDLE_VALUE,
        |&h| h != INVALID_HANDLE_VALUE,
    )
}

unsafe extern "win64" fn find_first_file_a(path: *const i8, data: Ptr) -> Ptr {
    let text = (!path.is_null()).then(|| unsafe { narrow_text(path) });
    if let Some(text) = &text
        && let Some(h) = unsafe { merged_find_first(text, data, write_find_data_a) }
    {
        return h;
    }
    type F = unsafe extern "win64" fn(*const i8, Ptr) -> Ptr;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindFirstFileA")) };
    run_path_call(
        text,
        Intent::Read,
        encode_a,
        |p| unsafe { real(p.map_or(path, |c| c.as_ptr()), data) },
        INVALID_HANDLE_VALUE,
        |&h| h != INVALID_HANDLE_VALUE,
    )
}

unsafe extern "win64" fn find_first_file_ex_w(
    path: *const u16,
    level: u32,
    data: Ptr,
    op: u32,
    filter: Ptr,
    flags: u32,
) -> Ptr {
    let text = (!path.is_null()).then(|| unsafe { wide_text(path) });
    if let Some(text) = &text
        && let Some(h) = unsafe { merged_find_first(text, data, write_find_data_w) }
    {
        return h;
    }
    type F = unsafe extern "win64" fn(*const u16, u32, Ptr, u32, Ptr, u32) -> Ptr;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindFirstFileExW")) };
    run_path_call(
        text,
        Intent::Read,
        encode_w,
        |p| unsafe {
            real(
                p.map_or(path, |v| v.as_ptr()),
                level,
                data,
                op,
                filter,
                flags,
            )
        },
        INVALID_HANDLE_VALUE,
        |&h| h != INVALID_HANDLE_VALUE,
    )
}

unsafe extern "win64" fn find_first_file_ex_a(
    path: *const i8,
    level: u32,
    data: Ptr,
    op: u32,
    filter: Ptr,
    flags: u32,
) -> Ptr {
    let text = (!path.is_null()).then(|| unsafe { narrow_text(path) });
    if let Some(text) = &text
        && let Some(h) = unsafe { merged_find_first(text, data, write_find_data_a) }
    {
        return h;
    }
    type F = unsafe extern "win64" fn(*const i8, u32, Ptr, u32, Ptr, u32) -> Ptr;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindFirstFileExA")) };
    run_path_call(
        text,
        Intent::Read,
        encode_a,
        |p| unsafe {
            real(
                p.map_or(path, |c| c.as_ptr()),
                level,
                data,
                op,
                filter,
                flags,
            )
        },
        INVALID_HANDLE_VALUE,
        |&h| h != INVALID_HANDLE_VALUE,
    )
}

/// `FindNextFile*` on a merged handle; `None` for a host handle.
unsafe fn merged_find_next(handle: Ptr, data: Ptr, write: WriteFindData) -> Option<i32> {
    let mut map = merged_finds().lock().unwrap();
    let state = map.get_mut(&(handle as usize))?;
    if let Some(entry) = state.entries.get(state.next_index) {
        unsafe { write(data, entry) };
        state.next_index += 1;
        return Some(1);
    }
    drop(map);
    unsafe { set_last_error(ERROR_NO_MORE_FILES) };
    Some(0)
}

unsafe extern "win64" fn find_next_file_w(handle: Ptr, data: Ptr) -> i32 {
    if let Some(r) = unsafe { merged_find_next(handle, data, write_find_data_w) } {
        return r;
    }
    type F = unsafe extern "win64" fn(Ptr, Ptr) -> i32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindNextFileW")) };
    unsafe { real(handle, data) }
}

unsafe extern "win64" fn find_next_file_a(handle: Ptr, data: Ptr) -> i32 {
    if let Some(r) = unsafe { merged_find_next(handle, data, write_find_data_a) } {
        return r;
    }
    type F = unsafe extern "win64" fn(Ptr, Ptr) -> i32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindNextFileA")) };
    unsafe { real(handle, data) }
}

unsafe extern "win64" fn find_close(handle: Ptr) -> i32 {
    if merged_finds()
        .lock()
        .unwrap()
        .remove(&(handle as usize))
        .is_some()
    {
        return 1;
    }
    type F = unsafe extern "win64" fn(Ptr) -> i32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "FindClose")) };
    unsafe { real(handle) }
}

// Fail closed when overlay preparation or whiteout commit fails. Falling back
// to the untranslated guest path can mutate the wrong host file, and reporting
// success without the whiteout would make the lower entry visible again.
macro_rules! wrap_overlay_delete {
    ($name:ident, $char:ty, $text:ident, $encode:ident, $intent:expr, $sym:literal) => {
        unsafe extern "win64" fn $name(path: *const $char) -> i32 {
            type F = unsafe extern "win64" fn(*const $char) -> i32;
            let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", $sym)) };
            if path.is_null() {
                return unsafe { real(path) };
            }
            let (translated, txn) = match translate(&unsafe { $text(path) }, $intent, $encode) {
                Translated::Passthrough => (None, None),
                Translated::Host(p, txn) => (Some(p), txn),
                Translated::Fail(code) => {
                    unsafe { set_last_error(code) };
                    return 0;
                }
            };
            let result = unsafe { real(translated.as_ref().map_or(path, |p| p.as_ptr())) };
            let saved = last_error();
            if result != 0 {
                if let Some(t) = txn
                    && let Err(e) = t.commit()
                {
                    unsafe { set_last_error(e.raw_os_error().unwrap_or(5) as u32) };
                    return 0;
                }
            } else {
                drop(txn);
            }
            unsafe { set_last_error(saved) };
            result
        }
    };
}
wrap_overlay_delete!(
    delete_file_w,
    u16,
    wide_text,
    encode_w,
    Intent::Delete,
    "DeleteFileW"
);
wrap_overlay_delete!(
    delete_file_a,
    i8,
    narrow_text,
    encode_a,
    Intent::Delete,
    "DeleteFileA"
);
wrap_overlay_delete!(
    remove_directory_w,
    u16,
    wide_text,
    encode_w,
    Intent::RemoveDir,
    "RemoveDirectoryW"
);
wrap_overlay_delete!(
    remove_directory_a,
    i8,
    narrow_text,
    encode_a,
    Intent::RemoveDir,
    "RemoveDirectoryA"
);

const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
const OPEN_EXISTING_DISP: u32 = 3;

/// Whether read-only synchronous title opens strip `FILE_FLAG_NO_BUFFERING` and
/// `FILE_FLAG_RANDOM_ACCESS` (`STRATA_FILE_BUFFERED`, default on; `0`/`off`/`false` disables).
pub fn buffered_sync_reads_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !crate::envx::var("STRATA_FILE_BUFFERED").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false"
            )
        })
    })
}

/// Adjusts `CreateFile*` flags for read-only synchronous `OPEN_EXISTING` opens
/// when buffered reads are enabled.
pub fn adjust_create_flags(intent: Intent, disp: u32, flags: u32, buffered: bool) -> u32 {
    if buffered
        && intent == Intent::Read
        && disp == OPEN_EXISTING_DISP
        && (flags & FILE_FLAG_OVERLAPPED) == 0
    {
        flags & !(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)
    } else {
        flags
    }
}

// CreateFile mutations must not clear a deletion marker before the host open
// succeeds. Capture the host last-error before committing, since CREATE_ALWAYS
// and OPEN_ALWAYS communicate preexistence through that value on success.
macro_rules! wrap_create {
    ($name:ident, $char:ty, $text:ident, $encode:ident, $sym:literal, $access:ident, $disp:ident, $flags_adj:expr, ($($a:ident: $t:ty),*)) => {
        unsafe extern "win64" fn $name(path: *const $char, $($a: $t),*) -> Ptr {
            type F = unsafe extern "win64" fn(*const $char, $($t),*) -> Ptr;
            let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", $sym)) };
            let intent = create_intent($access, $disp);
            if path.is_null() {
                return unsafe { real(path, $($a),*) };
            }
            let text = unsafe { $text(path) };
            let (translated, txn) = match translate(&text, intent, $encode) {
                Translated::Passthrough => (None, None),
                Translated::Host(p, txn) => (Some(p), txn),
                Translated::Fail(code) => {
                    unsafe { set_last_error(code) };
                    return INVALID_HANDLE_VALUE;
                }
            };
            let existed = txn.as_ref().is_some_and(|t| t.visible_exists());
            if $disp == 1 && existed {
                drop(txn);
                unsafe { set_last_error(80) }; // ERROR_FILE_EXISTS
                return INVALID_HANDLE_VALUE;
            }
            #[allow(unused_mut)]
            let ($(mut $a),*) = ($($a),*);
            $flags_adj(intent, $disp, $(&mut $a),*);
            let handle = unsafe { real(translated.as_ref().map_or(path, |p| p.as_ptr()), $($a),*) };
            let saved = last_error();
            if handle != INVALID_HANDLE_VALUE {
                if let Some(t) = txn {
                    if let Err(e) = t.commit() {
                        type Close = unsafe extern "win64" fn(Ptr) -> i32;
                        let close: Close = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "CloseHandle")) };
                        unsafe { close(handle); set_last_error(e.raw_os_error().unwrap_or(5) as u32); }
                        return INVALID_HANDLE_VALUE;
                    }
                }
                // ERROR_ALREADY_EXISTS reflects the merged view, not just the
                // upper file the host opened.
                let code = match $disp {
                    2 | 4 if existed => 183,
                    2 | 4 if intent != Intent::Read => 0,
                    _ => saved,
                };
                unsafe { set_last_error(code) };
            } else {
                drop(txn);
                unsafe { set_last_error(saved) };
                if translated.is_some() {
                    note_missing(&text);
                }
            }
            handle
        }
    }
}
#[inline]
fn adj_cf_flags(
    intent: Intent,
    disp: u32,
    _access: &mut u32,
    _share: &mut u32,
    _sa: &mut Ptr,
    _disp_ref: &mut u32,
    flags: &mut u32,
    _template: &mut Ptr,
) {
    *flags = adjust_create_flags(intent, disp, *flags, buffered_sync_reads_enabled());
}
wrap_create!(create_file_w, u16, wide_text, encode_w, "CreateFileW", access, disp, adj_cf_flags, (access: u32, share: u32, sa: Ptr, disp: u32, flags: u32, template: Ptr));
wrap_create!(create_file_a, i8, narrow_text, encode_a, "CreateFileA", access, disp, adj_cf_flags, (access: u32, share: u32, sa: Ptr, disp: u32, flags: u32, template: Ptr));

unsafe extern "win64" fn create_file_2(
    path: *const u16,
    access: u32,
    share: u32,
    disp: u32,
    params: Ptr,
) -> Ptr {
    type F = unsafe extern "win64" fn(*const u16, u32, u32, u32, Ptr) -> Ptr;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "CreateFile2")) };
    let intent = create_intent(access, disp);
    if path.is_null() {
        return unsafe { real(path, access, share, disp, params) };
    }
    let text = unsafe { wide_text(path) };
    let (translated, txn) = match translate(&text, intent, encode_w) {
        Translated::Passthrough => (None, None),
        Translated::Host(p, txn) => (Some(p), txn),
        Translated::Fail(code) => {
            unsafe { set_last_error(code) };
            return INVALID_HANDLE_VALUE;
        }
    };
    let existed = txn.as_ref().is_some_and(|t| t.visible_exists());
    if disp == 1 && existed {
        drop(txn);
        unsafe { set_last_error(80) }; // ERROR_FILE_EXISTS
        return INVALID_HANDLE_VALUE;
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CreateFile2ExtParams {
        dw_size: u32,
        dw_file_attributes: u32,
        dw_file_flags: u32,
        dw_security_qos_flags: u32,
        lp_security_attributes: Ptr,
        h_template_file: Ptr,
    }
    let mut local_params: CreateFile2ExtParams;
    let passed_params = if !params.is_null() && buffered_sync_reads_enabled() {
        let size = unsafe { *(params as *const u32) };
        if size >= 16 {
            let mut copy = CreateFile2ExtParams {
                dw_size: 0,
                dw_file_attributes: 0,
                dw_file_flags: 0,
                dw_security_qos_flags: 0,
                lp_security_attributes: std::ptr::null_mut(),
                h_template_file: std::ptr::null_mut(),
            };
            let n = (size as usize).min(std::mem::size_of::<CreateFile2ExtParams>());
            unsafe {
                std::ptr::copy_nonoverlapping(
                    params as *const u8,
                    (&mut copy as *mut CreateFile2ExtParams).cast::<u8>(),
                    n,
                );
            }
            let adjusted = adjust_create_flags(intent, disp, copy.dw_file_flags, true);
            if adjusted != copy.dw_file_flags {
                copy.dw_file_flags = adjusted;
                local_params = copy;
                (&mut local_params as *mut CreateFile2ExtParams).cast()
            } else {
                params
            }
        } else {
            params
        }
    } else {
        params
    };
    let handle = unsafe {
        real(
            translated.as_ref().map_or(path, |p| p.as_ptr()),
            access,
            share,
            disp,
            passed_params,
        )
    };
    let saved = last_error();
    if handle != INVALID_HANDLE_VALUE {
        if let Some(t) = txn {
            if let Err(e) = t.commit() {
                type Close = unsafe extern "win64" fn(Ptr) -> i32;
                let close: Close =
                    unsafe { std::mem::transmute(host_fn!("kernel32.dll", "CloseHandle")) };
                unsafe {
                    close(handle);
                    set_last_error(e.raw_os_error().unwrap_or(5) as u32);
                }
                return INVALID_HANDLE_VALUE;
            }
        }
        let code = match disp {
            2 | 4 if existed => 183,
            2 | 4 if intent != Intent::Read => 0,
            _ => saved,
        };
        unsafe { set_last_error(code) };
    } else {
        drop(txn);
        unsafe { set_last_error(saved) };
        if translated.is_some() {
            note_missing(&text);
        }
    }
    handle
}
wrap1!(get_file_attributes_w, W, Intent::Read, "kernel32.dll", "GetFileAttributesW", () -> u32, fail = u32::MAX, ok = |r: &u32| *r != u32::MAX);
wrap1!(get_file_attributes_a, A, Intent::Read, "kernel32.dll", "GetFileAttributesA", () -> u32, fail = u32::MAX, ok = |r: &u32| *r != u32::MAX);
wrap1!(get_file_attributes_ex_w, W, Intent::Read, "kernel32.dll", "GetFileAttributesExW", (level: u32, info: Ptr) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(get_file_attributes_ex_a, A, Intent::Read, "kernel32.dll", "GetFileAttributesExA", (level: u32, info: Ptr) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(create_directory_w, W, Intent::Create, "kernel32.dll", "CreateDirectoryW", (sa: Ptr) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(create_directory_a, A, Intent::Create, "kernel32.dll", "CreateDirectoryA", (sa: Ptr) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap2!(move_file_ex_w, u16, wide_text, encode_w, Intent::Modify, Intent::Create, true, "kernel32.dll", "MoveFileExW", (flags: u32), flags & 1 == 0);
wrap2!(move_file_ex_a, i8, narrow_text, encode_a, Intent::Modify, Intent::Create, true, "kernel32.dll", "MoveFileExA", (flags: u32), flags & 1 == 0);
wrap2!(copy_file_w, u16, wide_text, encode_w, Intent::Read, Intent::Create, false, "kernel32.dll", "CopyFileW", (fail: i32), fail != 0);
wrap2!(copy_file_a, i8, narrow_text, encode_a, Intent::Read, Intent::Create, false, "kernel32.dll", "CopyFileA", (fail: i32), fail != 0);
wrap2!(
    move_file_w,
    u16,
    wide_text,
    encode_w,
    Intent::Modify,
    Intent::Create,
    true,
    "kernel32.dll",
    "MoveFileW",
    (),
    true
);
wrap2!(
    move_file_a,
    i8,
    narrow_text,
    encode_a,
    Intent::Modify,
    Intent::Create,
    true,
    "kernel32.dll",
    "MoveFileA",
    (),
    true
);
wrap1!(set_file_attributes_w, W, Intent::Modify, "kernel32.dll", "SetFileAttributesW", (attrs: u32) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(set_file_attributes_a, A, Intent::Modify, "kernel32.dll", "SetFileAttributesA", (attrs: u32) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(get_full_path_name_w, W, Intent::Read, "kernel32.dll", "GetFullPathNameW", (len: u32, buf: *mut u16, file_part: *mut *mut u16) -> u32, fail = 0, ok = |r: &u32| *r != 0);
wrap1!(get_full_path_name_a, A, Intent::Read, "kernel32.dll", "GetFullPathNameA", (len: u32, buf: *mut i8, file_part: *mut *mut i8) -> u32, fail = 0, ok = |r: &u32| *r != 0);
wrap1!(get_disk_free_space_ex_w, W, Intent::Read, "kernel32.dll", "GetDiskFreeSpaceExW", (avail: *mut u64, total: *mut u64, free: *mut u64) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(get_disk_free_space_ex_a, A, Intent::Read, "kernel32.dll", "GetDiskFreeSpaceExA", (avail: *mut u64, total: *mut u64, free: *mut u64) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(get_disk_free_space_w, W, Intent::Read, "kernel32.dll", "GetDiskFreeSpaceW", (spc: *mut u32, bps: *mut u32, free: *mut u32, total: *mut u32) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(get_disk_free_space_a, A, Intent::Read, "kernel32.dll", "GetDiskFreeSpaceA", (spc: *mut u32, bps: *mut u32, free: *mut u32, total: *mut u32) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(get_drive_type_w, W, Intent::Read, "kernel32.dll", "GetDriveTypeW", () -> u32, fail = 1, ok = |r: &u32| *r > 1);
wrap1!(get_drive_type_a, A, Intent::Read, "kernel32.dll", "GetDriveTypeA", () -> u32, fail = 1, ok = |r: &u32| *r > 1);
wrap1!(get_volume_information_w, W, Intent::Read, "kernel32.dll", "GetVolumeInformationW", (vol_name: *mut u16, vol_size: u32, serial: *mut u32, max_comp: *mut u32, flags: *mut u32, fs_name: *mut u16, fs_size: u32) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(get_volume_information_a, A, Intent::Read, "kernel32.dll", "GetVolumeInformationA", (vol_name: *mut i8, vol_size: u32, serial: *mut u32, max_comp: *mut u32, flags: *mut u32, fs_name: *mut i8, fs_size: u32) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(get_volume_path_name_w, W, Intent::Read, "kernel32.dll", "GetVolumePathNameW", (buf: *mut u16, len: u32) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(get_volume_path_name_a, A, Intent::Read, "kernel32.dll", "GetVolumePathNameA", (buf: *mut i8, len: u32) -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap2!(create_directory_ex_w, u16, wide_text, encode_w, Intent::Read, Intent::Create, false, "kernel32.dll", "CreateDirectoryExW", (sa: Ptr), true);
wrap2!(create_directory_ex_a, i8, narrow_text, encode_a, Intent::Read, Intent::Create, false, "kernel32.dll", "CreateDirectoryExA", (sa: Ptr), true);
wrap2!(copy_file_ex_w, u16, wide_text, encode_w, Intent::Read, Intent::Create, false, "kernel32.dll", "CopyFileExW", (progress: Ptr, data: Ptr, cancel: Ptr, flags: u32), flags & 1 != 0);
wrap2!(copy_file_ex_a, i8, narrow_text, encode_a, Intent::Read, Intent::Create, false, "kernel32.dll", "CopyFileExA", (progress: Ptr, data: Ptr, cancel: Ptr, flags: u32), flags & 1 != 0);
wrap2!(replace_file_w, u16, wide_text, encode_w, Intent::Modify, Intent::Read, false, "kernel32.dll", "ReplaceFileW", (backup: *const u16, flags: u32, exclude: Ptr, reserved: Ptr), false);
wrap2!(replace_file_a, i8, narrow_text, encode_a, Intent::Modify, Intent::Read, false, "kernel32.dll", "ReplaceFileA", (backup: *const i8, flags: u32, exclude: Ptr, reserved: Ptr), false);
wrap1!(set_current_directory_w, W, Intent::Read, "kernel32.dll", "SetCurrentDirectoryW", () -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(set_current_directory_a, A, Intent::Read, "kernel32.dll", "SetCurrentDirectoryA", () -> i32, fail = 0, ok = |r: &i32| *r != 0);
wrap1!(crt_fopen, A, mode_intent(&narrow_text(mode)), "ucrtbase.dll", "fopen", (mode: *const i8) -> Ptr, fail = std::ptr::null_mut(), ok = |r: &Ptr| !r.is_null());
wrap1!(crt_wfopen, W, mode_intent(&wide_text(mode)), "ucrtbase.dll", "_wfopen", (mode: *const u16) -> Ptr, fail = std::ptr::null_mut(), ok = |r: &Ptr| !r.is_null());
wrap1!(crt_wfsopen, W, mode_intent(&wide_text(mode)), "ucrtbase.dll", "_wfsopen", (mode: *const u16, shflag: i32) -> Ptr, fail = std::ptr::null_mut(), ok = |r: &Ptr| !r.is_null());
wrap1!(crt_open, A, oflag_intent(oflag), "ucrtbase.dll", "_open", (oflag: i32, pmode: i32) -> i32, fail = -1, ok = |r: &i32| *r >= 0);
wrap1!(crt_wopen, W, oflag_intent(oflag), "ucrtbase.dll", "_wopen", (oflag: i32, pmode: i32) -> i32, fail = -1, ok = |r: &i32| *r >= 0);
wrap1!(crt_stat64, A, Intent::Read, "ucrtbase.dll", "_stat64", (buf: Ptr) -> i32, fail = -1, ok = |r: &i32| *r == 0);
wrap1!(crt_wstat64, W, Intent::Read, "ucrtbase.dll", "_wstat64", (buf: Ptr) -> i32, fail = -1, ok = |r: &i32| *r == 0);
wrap1!(crt_stat64i32, A, Intent::Read, "ucrtbase.dll", "_stat64i32", (buf: Ptr) -> i32, fail = -1, ok = |r: &i32| *r == 0);
wrap1!(crt_access, A, Intent::Read, "ucrtbase.dll", "_access", (mode: i32) -> i32, fail = -1, ok = |r: &i32| *r == 0);
wrap1!(crt_waccess, W, Intent::Read, "ucrtbase.dll", "_waccess", (mode: i32) -> i32, fail = -1, ok = |r: &i32| *r == 0);
wrap1!(crt_wchmod, W, Intent::Modify, "ucrtbase.dll", "_wchmod", (pmode: i32) -> i32, fail = -1, ok = |r: &i32| *r == 0);

unsafe extern "win64" fn crt_fopen_s(out: *mut Ptr, path: *const i8, mode: *const i8) -> i32 {
    type F = unsafe extern "win64" fn(*mut Ptr, *const i8, *const i8) -> i32;
    // SAFETY: the host export has exactly this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("ucrtbase.dll", "fopen_s")) };
    let text = (!path.is_null()).then(|| unsafe { narrow_text(path) });
    run_path_call(
        text,
        mode_intent(&unsafe { narrow_text(mode) }),
        encode_a,
        |p| unsafe { real(out, p.map_or(path, |c| c.as_ptr()), mode) },
        EACCES,
        |r| *r == 0,
    )
}

unsafe extern "win64" fn crt_wfopen_s(out: *mut Ptr, path: *const u16, mode: *const u16) -> i32 {
    type F = unsafe extern "win64" fn(*mut Ptr, *const u16, *const u16) -> i32;
    // SAFETY: the host export has exactly this signature.
    let real: F = unsafe { std::mem::transmute(host_fn!("ucrtbase.dll", "_wfopen_s")) };
    let text = (!path.is_null()).then(|| unsafe { wide_text(path) });
    run_path_call(
        text,
        mode_intent(&unsafe { wide_text(mode) }),
        encode_w,
        |p| unsafe { real(out, p.map_or(path, |v| v.as_ptr()), mode) },
        EACCES,
        |r| *r == 0,
    )
}

/// Returns `Some(host_root)` when the console temp drive `T:` is mounted in the
/// VFS, ensuring the backing host directory exists so Breakpad / crash context
/// logs can be created immediately.
fn mounted_temp_root() -> Option<PathBuf> {
    let root = crate::vfs::global()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .rewrite("T:\\")?;
    let _ = std::fs::create_dir_all(&root);
    Some(root)
}

unsafe extern "win64" fn get_temp_path_w(len: u32, buf: *mut u16) -> u32 {
    if let Some(root) = mounted_temp_root() {
        let mut s = root.to_string_lossy().into_owned();
        if !s.ends_with('\\') && !s.ends_with('/') {
            s.push('\\');
        }
        let wide: Vec<u16> = s.encode_utf16().chain([0]).collect();
        if buf.is_null() || (len as usize) < wide.len() {
            return wide.len() as u32;
        }
        // SAFETY: `buf` holds at least `wide.len()` UTF-16 code units.
        unsafe { std::ptr::copy_nonoverlapping(wide.as_ptr(), buf, wide.len()) };
        return (wide.len() - 1) as u32;
    }
    type F = unsafe extern "win64" fn(u32, *mut u16) -> u32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetTempPathW")) };
    unsafe { real(len, buf) }
}

unsafe extern "win64" fn get_temp_path_a(len: u32, buf: *mut i8) -> u32 {
    if let Some(root) = mounted_temp_root() {
        let mut s = root.to_string_lossy().into_owned();
        if !s.ends_with('\\') && !s.ends_with('/') {
            s.push('\\');
        }
        if let Ok(c) = CString::new(s) {
            let bytes = c.as_bytes_with_nul();
            if buf.is_null() || (len as usize) < bytes.len() {
                return bytes.len() as u32;
            }
            // SAFETY: `buf` holds at least `bytes.len()` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<i8>(), buf, bytes.len());
            }
            return (bytes.len() - 1) as u32;
        }
    }
    type F = unsafe extern "win64" fn(u32, *mut i8) -> u32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetTempPathA")) };
    unsafe { real(len, buf) }
}

unsafe extern "win64" fn get_temp_path2_w(len: u32, buf: *mut u16) -> u32 {
    unsafe { get_temp_path_w(len, buf) }
}

unsafe extern "win64" fn get_temp_path2_a(len: u32, buf: *mut i8) -> u32 {
    unsafe { get_temp_path_a(len, buf) }
}

/// `UINT GetTempFileNameW(LPCWSTR lpPathName, LPCWSTR lpPrefixString, UINT uUnique,
/// LPWSTR lpTempFileName)`: translates VFS-mounted directories (such as `T:\`)
/// to their backing host folder, generates the temp file there, and returns the
/// real host path directly so Breakpad / Crashpad / WER can open and attach it.
unsafe extern "win64" fn get_temp_file_name_w(
    path_name: *const u16,
    prefix: *const u16,
    unique: u32,
    temp_file_name: *mut u16,
) -> u32 {
    type F = unsafe extern "win64" fn(*const u16, *const u16, u32, *mut u16) -> u32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetTempFileNameW")) };
    if path_name.is_null() || temp_file_name.is_null() {
        return unsafe { real(path_name, prefix, unique, temp_file_name) };
    }
    let mut len = 0usize;
    while len < 32_768 && unsafe { *path_name.add(len) } != 0 {
        len += 1;
    }
    let guest_dir = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(path_name, len) });
    let rewritten = crate::vfs::global()
        .read()
        .ok()
        .and_then(|vfs| vfs.rewrite(&guest_dir));
    let Some(host_dir) = rewritten else {
        return unsafe { real(path_name, prefix, unique, temp_file_name) };
    };
    let _ = std::fs::create_dir_all(&host_dir);
    let host_w: Vec<u16> = host_dir.as_os_str().encode_wide().chain([0]).collect();
    unsafe { real(host_w.as_ptr(), prefix, unique, temp_file_name) }
}

/// Narrow counterpart to [`get_temp_file_name_w`].
unsafe extern "win64" fn get_temp_file_name_a(
    path_name: *const i8,
    prefix: *const i8,
    unique: u32,
    temp_file_name: *mut i8,
) -> u32 {
    type F = unsafe extern "win64" fn(*const i8, *const i8, u32, *mut i8) -> u32;
    let real: F = unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetTempFileNameA")) };
    if path_name.is_null() || temp_file_name.is_null() {
        return unsafe { real(path_name, prefix, unique, temp_file_name) };
    }
    let guest_dir = unsafe { CStr::from_ptr(path_name) }
        .to_string_lossy()
        .into_owned();
    let rewritten = crate::vfs::global()
        .read()
        .ok()
        .and_then(|vfs| vfs.rewrite(&guest_dir));
    let Some(host_dir) = rewritten else {
        return unsafe { real(path_name, prefix, unique, temp_file_name) };
    };
    let _ = std::fs::create_dir_all(&host_dir);
    let Ok(host_c) = CString::new(host_dir.to_string_lossy().as_bytes()) else {
        unsafe { set_last_error(ERROR_INVALID_NAME) };
        return 0;
    };
    unsafe { real(host_c.as_ptr(), prefix, unique, temp_file_name) }
}

/// `HRESULT WerRegisterFile(PCWSTR pwzFile, WER_REGISTER_FILE_TYPE regFileType, DWORD dwFlags)`:
/// translates virtual console drive paths (`T:\...`) to their backing host path
/// so Windows Error Reporting / Breakpad crash context attachment succeeds.
unsafe extern "win64" fn wer_register_file(file: *const u16, file_type: u32, flags: u32) -> i32 {
    type F = unsafe extern "win64" fn(*const u16, u32, u32) -> i32;
    let real_addr = crate::loader::host_export("kernelbase.dll", "WerRegisterFile");
    let real_addr = if real_addr != 0 {
        real_addr
    } else {
        crate::loader::host_export("kernel32.dll", "WerRegisterFile")
    };
    if real_addr == 0 {
        return 0;
    }
    let real: F = unsafe { std::mem::transmute(real_addr) };
    if file.is_null() {
        return unsafe { real(file, file_type, flags) };
    }
    let mut len = 0usize;
    while len < 32_768 && unsafe { *file.add(len) } != 0 {
        len += 1;
    }
    let guest = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(file, len) });
    if let Some(host_path) = crate::vfs::global()
        .read()
        .ok()
        .and_then(|vfs| vfs.rewrite(&guest))
    {
        let host_w: Vec<u16> = host_path.as_os_str().encode_wide().chain([0]).collect();
        return unsafe { real(host_w.as_ptr(), file_type, flags) };
    }
    unsafe { real(file, file_type, flags) }
}

/// `msvcp140.dll!std::_Fiopen(const char*, int, int)` (narrow C++ fstream open):
/// translates console drive paths and forwards to the wide `_Fiopen` twin.
unsafe extern "C" fn crt_fiopen_a(path: *const i8, mode: i32, prot: i32) -> Ptr {
    type F = unsafe extern "C" fn(*const i8, i32, i32) -> Ptr;
    type FW = unsafe extern "C" fn(*const u16, i32, i32) -> Ptr;
    let real_a = crate::loader::host_export("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z");
    if !path.is_null() {
        let guest = unsafe { CStr::from_ptr(path) }.to_string_lossy();
        if let Some(host_path) = crate::vfs::global()
            .read()
            .ok()
            .and_then(|vfs| vfs.rewrite(&guest))
        {
            let real_w =
                crate::loader::host_export("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z");
            if real_w != 0 {
                let host_w: Vec<u16> = host_path.as_os_str().encode_wide().chain([0]).collect();
                let f: FW = unsafe { std::mem::transmute(real_w) };
                return unsafe { f(host_w.as_ptr(), mode, prot) };
            }
        }
    }
    if real_a == 0 {
        return std::ptr::null_mut();
    }
    let f: F = unsafe { std::mem::transmute(real_a) };
    unsafe { f(path, mode, prot) }
}

/// `msvcp140.dll!std::_Fiopen(const wchar_t*, int, int)` (wide C++ fstream open).
unsafe extern "C" fn crt_fiopen_w(path: *const u16, mode: i32, prot: i32) -> Ptr {
    type FW = unsafe extern "C" fn(*const u16, i32, i32) -> Ptr;
    let real_w =
        crate::loader::host_export("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z");
    if real_w == 0 {
        return std::ptr::null_mut();
    }
    let f: FW = unsafe { std::mem::transmute(real_w) };
    if !path.is_null() {
        let mut len = 0usize;
        while len < 32_768 && unsafe { *path.add(len) } != 0 {
            len += 1;
        }
        let guest = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(path, len) });
        if let Some(host_path) = crate::vfs::global()
            .read()
            .ok()
            .and_then(|vfs| vfs.rewrite(&guest))
        {
            let host_w: Vec<u16> = host_path.as_os_str().encode_wide().chain([0]).collect();
            return unsafe { f(host_w.as_ptr(), mode, prot) };
        }
    }
    unsafe { f(path, mode, prot) }
}

/// Whether `dll` is one whose path-taking exports we wrap. `fread`: The host CRT reads a large
/// request straight into the caller's buffer through the kernel, whose write fails on a watched
/// (read-only) block or a slot that is changing, instead of faulting where Strata's handlers could
/// open or settle it; and `fread`, unlike the title's `ReadFile` loop, has no retry, so the caller
/// gets short data. So the bytes are read beside, a chunk at a time (a caller may ask for far more
/// than the file holds), and copied in from user mode, where such a block faults into the handlers
/// like the title's own writes. Returns the items read, as the CRT does; the bytes of a partial
/// last item are copied too, as the CRT leaves them.
unsafe extern "C" fn crt_fread(buffer: *mut u8, size: usize, count: usize, stream: Ptr) -> usize {
    type F = unsafe extern "C" fn(*mut u8, usize, usize, Ptr) -> usize;
    // SAFETY: the host export has exactly this signature.
    let at = host_fn!("ucrtbase.dll", "fread");
    if at == 0 {
        return 0;
    }
    let read: F = unsafe { std::mem::transmute(at) };
    let total = size.saturating_mul(count);
    if buffer.is_null() || total == 0 {
        // The CRT's own checks and answer (EINVAL, or nothing to read).
        return unsafe { read(buffer, size, count, stream) };
    }
    const CHUNK: usize = 1 << 20;
    thread_local! {
        static BESIDE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let cap = total.min(CHUNK);
    let read_into = |beside: &mut Vec<u8>| {
        if beside.len() < cap {
            beside.resize(cap, 0);
        }
        let mut done = 0;
        while done < total {
            let want = (total - done).min(CHUNK);
            // SAFETY: `beside` holds at least `want` bytes.
            let n = unsafe { read(beside.as_mut_ptr(), 1, want, stream) };
            if n > 0 {
                crate::tex_watch::open((buffer as usize + done) as u64, n as u64, false);
                // SAFETY: the caller's buffer holds `size * count` bytes, and
                // `done + n` is at most that.
                unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), buffer.add(done), n) };
                done += n;
            }
            if n < want {
                break;
            }
        }
        if beside.capacity() > CHUNK {
            beside.clear();
            beside.shrink_to(CHUNK);
        }
        done / size
    };
    BESIDE
        .try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut beside) => read_into(&mut beside),
            Err(_) => read_into(&mut vec![0u8; cap]),
        })
        .unwrap_or_else(|_| read_into(&mut vec![0u8; cap]))
}

fn wraps_dll(dll: &str) -> bool {
    let d = dll.to_ascii_lowercase();
    d.starts_with("kernel32")
        || d.starts_with("kernelx")
        || d.starts_with("kernelbase")
        || d.starts_with("api-ms-win-core-file-")
        || d.starts_with("api-ms-win-core-processenvironment-")
        || d.starts_with("api-ms-win-core-windowserrorreporting-")
        || d.starts_with("api-ms-win-crt-stdio-")
        || d.starts_with("api-ms-win-crt-filesystem-")
        || d.starts_with("ucrtbase")
        || d.starts_with("msvcrt")
        || d.starts_with("msvcp140")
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
        "GetDiskFreeSpaceExA" => get_disk_free_space_ex_a as *const () as usize,
        "GetDiskFreeSpaceW" => get_disk_free_space_w as *const () as usize,
        "GetDiskFreeSpaceA" => get_disk_free_space_a as *const () as usize,
        "GetDriveTypeW" => get_drive_type_w as *const () as usize,
        "GetDriveTypeA" => get_drive_type_a as *const () as usize,
        "GetVolumeInformationW" => get_volume_information_w as *const () as usize,
        "GetVolumeInformationA" => get_volume_information_a as *const () as usize,
        "GetVolumePathNameW" => get_volume_path_name_w as *const () as usize,
        "GetVolumePathNameA" => get_volume_path_name_a as *const () as usize,
        "CreateDirectoryExW" => create_directory_ex_w as *const () as usize,
        "CreateDirectoryExA" => create_directory_ex_a as *const () as usize,
        "CopyFileExW" => copy_file_ex_w as *const () as usize,
        "CopyFileExA" => copy_file_ex_a as *const () as usize,
        "ReplaceFileW" => replace_file_w as *const () as usize,
        "ReplaceFileA" => replace_file_a as *const () as usize,
        "SetCurrentDirectoryW" => set_current_directory_w as *const () as usize,
        "SetCurrentDirectoryA" => set_current_directory_a as *const () as usize,
        "GetTempPathW" => get_temp_path_w as *const () as usize,
        "GetTempPathA" => get_temp_path_a as *const () as usize,
        "GetTempPath2W" => get_temp_path2_w as *const () as usize,
        "GetTempPath2A" => get_temp_path2_a as *const () as usize,
        "GetTempFileNameW" => get_temp_file_name_w as *const () as usize,
        "GetTempFileNameA" => get_temp_file_name_a as *const () as usize,
        "WerRegisterFile" => wer_register_file as *const () as usize,
        "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z" => crt_fiopen_a as *const () as usize,
        "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z" => crt_fiopen_w as *const () as usize,
        "fopen" => crt_fopen as *const () as usize,
        // UCRT's `FILE` only: an `msvcrt.dll` stream is another runtime's.
        "fread"
            if dll
                .to_ascii_lowercase()
                .starts_with("api-ms-win-crt-stdio-")
                || dll.to_ascii_lowercase().starts_with("ucrtbase") =>
        {
            crt_fread as *const () as usize
        }
        "_wfopen" => crt_wfopen as *const () as usize,
        "_wfsopen" => crt_wfsopen as *const () as usize,
        "fopen_s" => crt_fopen_s as *const () as usize,
        "_wfopen_s" => crt_wfopen_s as *const () as usize,
        "_open" => crt_open as *const () as usize,
        "_wopen" => crt_wopen as *const () as usize,
        "_stat64" => crt_stat64 as *const () as usize,
        "_wstat64" => crt_wstat64 as *const () as usize,
        "_stat64i32" => crt_stat64i32 as *const () as usize,
        "_access" => crt_access as *const () as usize,
        "_waccess" => crt_waccess as *const () as usize,
        "_wchmod" => crt_wchmod as *const () as usize,
        _ => return None,
    };
    Some(f)
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn adjust_create_flags_strips_unbuffered_only_on_sync_reads() {
        let both = FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS;
        assert_eq!(
            adjust_create_flags(Intent::Read, OPEN_EXISTING_DISP, both | 0x80, true),
            0x80
        );
        // Overlapped reads preserve caller flags.
        assert_eq!(
            adjust_create_flags(
                Intent::Read,
                OPEN_EXISTING_DISP,
                both | FILE_FLAG_OVERLAPPED,
                true
            ),
            both | FILE_FLAG_OVERLAPPED
        );
        // Non-read intents and non-OPEN_EXISTING dispositions preserve flags.
        assert_eq!(
            adjust_create_flags(Intent::Modify, OPEN_EXISTING_DISP, both, true),
            both
        );
        assert_eq!(adjust_create_flags(Intent::Read, 2, both, true), both);
        // Explicit opt-out preserves flags.
        assert_eq!(
            adjust_create_flags(Intent::Read, OPEN_EXISTING_DISP, both, false),
            both
        );
    }

    #[test]
    fn missing_paths_are_logged_once_and_capped() {
        let mut m = Missing {
            logged: Vec::new(),
            total: 0,
        };
        assert_eq!(m.record(r"G:\a.rpf"), MissLog::Line);
        assert_eq!(
            m.record(r"g:\A.RPF"),
            MissLog::Quiet,
            "case-insensitive repeat"
        );
        for i in 1..MISSING_LOG {
            assert_eq!(m.record(&format!(r"G:\f{i}")), MissLog::Line);
        }
        assert_eq!(m.record(r"G:\over"), MissLog::Cap);
        assert_eq!(m.record(r"G:\over2"), MissLog::Quiet);
        assert_eq!(m.total, MISSING_LOG + 3);
    }

    #[test]
    fn delete_reports_whiteout_commit_failure() {
        let root = std::env::temp_dir().join(format!("strata-files-delete-{}", std::process::id()));
        let lower = root.join("lower");
        let upper = root.join("upper");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&lower).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("item.bin"), b"lower").unwrap();
        std::fs::write(upper.join("item.bin"), b"upper").unwrap();
        std::fs::create_dir(lower.join("blocked")).unwrap();
        std::fs::write(lower.join("blocked").join("item.bin"), b"keep").unwrap();
        std::fs::write(upper.join("blocked"), b"not a directory").unwrap();
        // A directory at the marker path makes writing the whiteout fail.
        std::fs::create_dir(upper.join("item.bin.strata-whiteout")).unwrap();
        {
            let mut vfs = crate::vfs::global().write().unwrap();
            vfs.mount('J', &lower);
            vfs.overlay('J', &upper);
        }
        assert_eq!(unsafe { delete_file_a(c"J:\\item.bin".as_ptr()) }, 0);
        assert_eq!(std::fs::read(lower.join("item.bin")).unwrap(), b"lower");
        assert_eq!(
            unsafe { delete_file_a(c"J:\\blocked\\item.bin".as_ptr()) },
            0
        );
        type GetError = unsafe extern "win64" fn() -> u32;
        let get_error: GetError =
            unsafe { std::mem::transmute(host_fn!("kernel32.dll", "GetLastError")) };
        assert_eq!(unsafe { get_error() }, 183); // ERROR_ALREADY_EXISTS from create_dir_all
        assert_eq!(
            std::fs::read(lower.join("blocked").join("item.bin")).unwrap(),
            b"keep"
        );
        let _ = std::fs::remove_dir_all(root);
    }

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
        assert_eq!(
            unsafe { create_file_a(hidden.as_ptr(), 0x4000_0000, 7, null, 2, u32::MAX, null) },
            INVALID_HANDLE_VALUE
        );
        assert!(upper.join("deleted.bin.strata-whiteout").exists());
        assert_eq!(
            create(c"N:\\existing.bin", 0x4000_0000, 1),
            INVALID_HANDLE_VALUE
        );
        let handle = create(hidden, 0x4000_0000, 2);
        assert_ne!(handle, INVALID_HANDLE_VALUE);
        let close: unsafe extern "win64" fn(Ptr) -> i32 =
            unsafe { std::mem::transmute(host_fn!("kernel32.dll", "CloseHandle")) };
        assert_ne!(unsafe { close(handle) }, 0);
        assert!(!upper.join("deleted.bin.strata-whiteout").exists());
        assert_eq!(
            std::fs::read(lower.join("existing.bin")).unwrap(),
            b"original"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn wrapped_file_calls_land_in_the_mounted_folder() {
        let root = std::env::temp_dir().join(format!("strata-files-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("hello.txt"), b"hi").unwrap();
        // Drive Q is used by this test only.
        crate::vfs::global().write().unwrap().mount('Q', &root);

        type GetAttrW = unsafe extern "win64" fn(*const u16) -> u32;
        type GetAttrA = unsafe extern "win64" fn(*const i8) -> u32;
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

        type CreateDir = unsafe extern "win64" fn(*const i8, Ptr) -> i32;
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

        type FindFirstA = unsafe extern "win64" fn(*const i8, Ptr) -> Ptr;
        type FindNextA = unsafe extern "win64" fn(Ptr, Ptr) -> i32;
        type FindCloseFn = unsafe extern "win64" fn(Ptr) -> i32;
        let first: FindFirstA = unsafe {
            std::mem::transmute(file_override("kernel32.dll", "FindFirstFileA").unwrap())
        };
        let next: FindNextA =
            unsafe { std::mem::transmute(file_override("kernel32.dll", "FindNextFileA").unwrap()) };
        let close: FindCloseFn =
            unsafe { std::mem::transmute(file_override("kernel32.dll", "FindClose").unwrap()) };

        let mut data: Win32FindDataA = unsafe { std::mem::zeroed() };
        let h = unsafe {
            first(
                c"P:\\*.bin".as_ptr(),
                (&mut data as *mut Win32FindDataA).cast(),
            )
        };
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

    #[test]
    fn mutating_calls_fail_closed_and_keep_whiteouts_on_host_failure() {
        let root = std::env::temp_dir().join(format!("strata-files-txn-{}", std::process::id()));
        let (lower, upper) = (root.join("lower"), root.join("upper"));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(lower.join("d")).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("d/child.bin"), b"c").unwrap();
        std::fs::write(lower.join("src.bin"), b"source").unwrap();
        std::fs::write(lower.join("dst.bin"), b"dest").unwrap();
        std::fs::write(upper.join("d.strata-whiteout"), b"").unwrap();
        std::fs::write(upper.join("d"), b"a file blocks the directory").unwrap();
        {
            let mut vfs = crate::vfs::global().write().unwrap();
            vfs.mount('K', &lower);
            vfs.overlay('K', &upper);
        }
        // Host CreateDirectory fails: the whiteout of the lower dir stays.
        assert_eq!(
            unsafe { create_directory_a(c"K:\\d".as_ptr(), std::ptr::null_mut()) },
            0
        );
        assert_eq!(last_error(), 183);
        assert!(upper.join("d.strata-whiteout").is_file());

        // An untranslatable mounted path never reaches the host.
        assert!(unsafe { crt_fopen(c"K:\\NUL".as_ptr(), c"w".as_ptr()) }.is_null());
        assert_eq!(last_error(), ERROR_ACCESS_DENIED);

        // A failed move rolls back the copied-up source.
        assert_eq!(
            unsafe { move_file_a(c"K:\\src.bin".as_ptr(), c"K:\\dst.bin".as_ptr()) },
            0
        );
        assert!(!upper.join("src.bin").exists());
        assert!(!upper.join("src.bin.strata-whiteout").exists());
        // A successful move lands in the overlay and hides the lower source.
        assert_ne!(
            unsafe { move_file_a(c"K:\\src.bin".as_ptr(), c"K:\\moved.bin".as_ptr()) },
            0
        );
        assert_eq!(std::fs::read(upper.join("moved.bin")).unwrap(), b"source");
        assert!(upper.join("src.bin.strata-whiteout").is_file());
        assert_eq!(std::fs::read(lower.join("src.bin")).unwrap(), b"source");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn find_first_reports_missing_directories_and_dot_entries() {
        let root = std::env::temp_dir().join(format!("strata-files-find2-{}", std::process::id()));
        let (lower, upper) = (root.join("lower"), root.join("upper"));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(lower.join("sub")).unwrap();
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(lower.join("sub/x.bin"), b"x").unwrap();
        {
            let mut vfs = crate::vfs::global().write().unwrap();
            vfs.mount('L', &lower);
            vfs.overlay('L', &upper);
        }
        let mut data: Win32FindDataW = unsafe { std::mem::zeroed() };
        let out = (&mut data as *mut Win32FindDataW).cast();
        let missing: Vec<u16> = r"L:\nope\*".encode_utf16().chain([0]).collect();
        assert_eq!(
            unsafe { find_first_file_w(missing.as_ptr(), out) },
            INVALID_HANDLE_VALUE
        );
        assert_eq!(last_error(), ERROR_PATH_NOT_FOUND);
        let none: Vec<u16> = r"L:\sub\*.pak".encode_utf16().chain([0]).collect();
        assert_eq!(
            unsafe { find_first_file_w(none.as_ptr(), out) },
            INVALID_HANDLE_VALUE
        );
        assert_eq!(last_error(), ERROR_FILE_NOT_FOUND);

        let all: Vec<u16> = r"L:\sub\*.*".encode_utf16().chain([0]).collect();
        let h = unsafe { find_first_file_w(all.as_ptr(), out) };
        assert_ne!(h, INVALID_HANDLE_VALUE);
        let mut names = Vec::new();
        loop {
            let len = data.file_name.iter().position(|&c| c == 0).unwrap();
            names.push(String::from_utf16_lossy(&data.file_name[..len]));
            if unsafe { find_next_file_w(h, out) } == 0 {
                assert_eq!(last_error(), ERROR_NO_MORE_FILES);
                break;
            }
        }
        assert_eq!(unsafe { find_close(h) }, 1);
        assert_eq!(names, [".", "..", "x.bin"]);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn file_override_covers_drive_volume_and_crt_filesystem_apis() {
        for (dll, func) in [
            ("kernel32.dll", "GetDriveTypeW"),
            ("kernel32.dll", "GetDriveTypeA"),
            ("kernel32.dll", "GetVolumeInformationW"),
            ("kernel32.dll", "GetVolumePathNameW"),
            ("kernel32.dll", "GetDiskFreeSpaceExA"),
            ("kernel32.dll", "CopyFileExW"),
            ("kernel32.dll", "ReplaceFileW"),
            (
                "api-ms-win-core-processenvironment-l1-1-0.dll",
                "SetCurrentDirectoryW",
            ),
            ("api-ms-win-crt-filesystem-l1-1-0.dll", "_stat64i32"),
            ("api-ms-win-crt-filesystem-l1-1-0.dll", "_wchmod"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "_wfsopen"),
            ("kernel32.dll", "GetTempPathW"),
            ("kernel32.dll", "GetTempFileNameW"),
            ("kernel32.dll", "GetTempFileNameA"),
        ] {
            assert!(
                file_override(dll, func).is_some(),
                "missing VFS override for {dll}!{func}"
            );
        }
    }

    #[test]
    fn get_temp_path_and_file_name_round_trip_on_mounted_t_drive() {
        let root =
            std::env::temp_dir().join(format!("strata-temp-file-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        {
            let mut vfs = crate::vfs::global().write().unwrap();
            vfs.mount('T', &root);
        }

        let mut expected_dir = root.to_string_lossy().into_owned();
        if !expected_dir.ends_with('\\') && !expected_dir.ends_with('/') {
            expected_dir.push('\\');
        }
        let mut dir_buf = [0u16; 260];
        let n = unsafe { get_temp_path_w(dir_buf.len() as u32, dir_buf.as_mut_ptr()) };
        assert_eq!(n as usize, expected_dir.encode_utf16().count());
        let dir_str = String::from_utf16_lossy(&dir_buf[..n as usize]);
        assert_eq!(dir_str, expected_dir);

        let prefix: Vec<u16> = "brk".encode_utf16().chain([0]).collect();
        let mut out_buf = [0u16; 260];
        let u = unsafe {
            get_temp_file_name_w(dir_buf.as_ptr(), prefix.as_ptr(), 0, out_buf.as_mut_ptr())
        };
        assert_ne!(u, 0, "GetTempFileNameW on mounted T:\\ should succeed");
        let out_len = out_buf.iter().position(|&c| c == 0).unwrap();
        let guest_path = String::from_utf16_lossy(&out_buf[..out_len]);
        let created = std::path::Path::new(&guest_path);
        assert!(
            created.starts_with(&root) && created.exists(),
            "temp file should exist in host temp root, got {guest_path}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
