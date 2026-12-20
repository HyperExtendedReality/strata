//! `Bink*` dynamic loader & interposer for `Bink2Scarlett.dll` with Frame Generation
//! movie-gate detection and opt-in `STRATA_SKIP_INTRO=1` / `STRATA_SKIP_BINK=1`
//! (which jump skipped movies cleanly to `FrameNum = Frames` on a real `BinkHeader`).

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

static ACTIVE_MOVIES: AtomicUsize = AtomicUsize::new(0);
static GAMEPLAY_3D_STARTED: AtomicBool = AtomicBool::new(false);

/// Leading fields of the RAD Game Tools `BINK` struct (`bink.h`).
/// Titles dereference `Width`, `Height`, `Frames`, and `FrameNum` directly.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BinkHeader {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub frame_num: u32,
    pub last_frame_num: u32,
    pub frame_rate: u32,
    pub frame_rate_div: u32,
    pub read_error: u32,
    pub open_flags: u32,
}

/// Dynamically loaded `Bink2Scarlett.dll` (or `bink2w64.dll`) function table.
#[derive(Debug, Clone, Copy, Default)]
pub struct BinkHostFfi {
    pub bink_open: usize,
    pub bink_close: usize,
    pub bink_do_frame: usize,
    pub bink_next_frame: usize,
    pub bink_wait: usize,
    pub bink_copy_to_buffer: usize,
    pub bink_copy_to_buffer_rect: usize,
    pub bink_goto: usize,
    pub bink_should_skip: usize,
    pub bink_pause: usize,
    pub bink_set_volume: usize,
}

impl BinkHostFfi {
    /// Probes `Bink2Scarlett.dll` (falling back to `bink2w64.dll`) for host Bink exports.
    pub fn try_load() -> Option<Self> {
        for dll in ["Bink2Scarlett.dll", "bink2w64.dll"] {
            let bink_open = crate::loader::host_export(dll, "BinkOpen");
            let bink_close = crate::loader::host_export(dll, "BinkClose");
            if bink_open != 0 && bink_close != 0 {
                return Some(Self {
                    bink_open,
                    bink_close,
                    bink_do_frame: crate::loader::host_export(dll, "BinkDoFrame"),
                    bink_next_frame: crate::loader::host_export(dll, "BinkNextFrame"),
                    bink_wait: crate::loader::host_export(dll, "BinkWait"),
                    bink_copy_to_buffer: crate::loader::host_export(dll, "BinkCopyToBuffer"),
                    bink_copy_to_buffer_rect: crate::loader::host_export(
                        dll,
                        "BinkCopyToBufferRect",
                    ),
                    bink_goto: crate::loader::host_export(dll, "BinkGoto"),
                    bink_should_skip: crate::loader::host_export(dll, "BinkShouldSkip"),
                    bink_pause: crate::loader::host_export(dll, "BinkPause"),
                    bink_set_volume: crate::loader::host_export(dll, "BinkSetVolume"),
                });
            }
        }
        None
    }
}

static HOST_BINK: OnceLock<Option<BinkHostFfi>> = OnceLock::new();
static SYNTHETIC_HANDLES: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();

fn host_bink() -> Option<BinkHostFfi> {
    *HOST_BINK.get_or_init(BinkHostFfi::try_load)
}

fn synthetic_handles() -> &'static Mutex<HashSet<usize>> {
    SYNTHETIC_HANDLES.get_or_init(|| Mutex::new(HashSet::new()))
}

fn alloc_synthetic_bink(skipped: bool) -> *mut c_void {
    let header = Box::new(BinkHeader {
        width: 1920,
        height: 1080,
        frames: 1,
        frame_num: if skipped { 1 } else { 0 },
        last_frame_num: if skipped { 1 } else { 0 },
        frame_rate: 30,
        frame_rate_div: 1,
        read_error: 0,
        open_flags: 0,
    });
    let ptr = Box::into_raw(header) as *mut c_void;
    synthetic_handles()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ptr as usize);
    ptr
}

fn is_synthetic_handle(handle: *mut c_void) -> bool {
    !handle.is_null()
        && synthetic_handles()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&(handle as usize))
}

/// Jumps a Bink handle to its final frame (`FrameNum = Frames`) so titles
/// polling `BINK->FrameNum >= BINK->Frames` exit skipped cutscenes cleanly.
///
/// # Safety
/// `handle` must be a valid pointer to a `BinkHeader`-prefixed `BINK` struct.
pub unsafe fn skip_handle_to_end(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    let hdr = handle as *mut BinkHeader;
    // SAFETY: caller guarantees `handle` points to a readable/writable `BinkHeader`.
    unsafe {
        (*hdr).frame_num = (*hdr).frames;
        (*hdr).last_frame_num = (*hdr).frames;
    }
}

/// Returns `true` while any Bink video handle is open and unpaused, used by
/// the Frame Generation movie gate to suspend interpolation during cutscenes.
pub fn is_movie_active() -> bool {
    ACTIVE_MOVIES.load(Ordering::Acquire) > 0
}

/// Increments (`active == true`) or saturating-decrements (`active == false`)
/// the active Bink movie counter so unbalanced closes can never underflow.
pub fn bink_movie(active: bool) {
    if active {
        ACTIVE_MOVIES.fetch_add(1, Ordering::AcqRel);
    } else {
        let _ = ACTIVE_MOVIES.try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
            Some(n.saturating_sub(1))
        });
    }
}

/// Called when 3D gameplay rendering begins; automatically disables
/// `STRATA_SKIP_INTRO` so in-game cutscenes play normally.
pub fn notify_3d_gameplay_started() {
    GAMEPLAY_3D_STARTED.store(true, Ordering::Release);
}

/// Standard Bink `BINKLOOP` open flag indicating a looping video (e.g. menu background).
pub const BINK_FLAG_LOOP: u32 = 0x0000_0800;

/// Bink skip mode controlled by `STRATA_SKIP_BINK`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinkSkipMode {
    /// Do not skip Bink videos.
    Off,
    /// Skip once-only / non-looping videos (`STRATA_SKIP_BINK=1` or `once`),
    /// preserving looping menu background videos.
    OnceOnly,
    /// Unconditionally skip all Bink videos including looping backgrounds (`STRATA_SKIP_BINK=all`).
    All,
}

impl BinkSkipMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "once" => Self::OnceOnly,
            "all" | "2" => Self::All,
            _ => Self::Off,
        }
    }

    pub fn from_env() -> Self {
        crate::envx::var("STRATA_SKIP_BINK")
            .ok()
            .map(|v| Self::parse(&v))
            .unwrap_or(Self::Off)
    }

    /// Returns `true` if a Bink open call with `flags` should be skipped under this mode.
    #[inline]
    pub const fn should_skip(self, flags: u32) -> bool {
        match self {
            Self::Off => false,
            Self::OnceOnly => (flags & BINK_FLAG_LOOP) == 0,
            Self::All => true,
        }
    }
}

/// Returns `true` when `STRATA_SKIP_BINK` is enabled in any skip mode (`=1` or `=all`).
pub fn should_skip_bink() -> bool {
    BinkSkipMode::from_env() != BinkSkipMode::Off
}

/// Returns `true` when `STRATA_SKIP_BINK` should skip a Bink open with `flags`.
pub fn should_skip_bink_with_flags(flags: u32) -> bool {
    BinkSkipMode::from_env().should_skip(flags)
}

/// Returns `true` when `STRATA_SKIP_INTRO=1` is active and 3D gameplay has not
/// started yet.
pub fn should_skip_intro() -> bool {
    !GAMEPLAY_3D_STARTED.load(Ordering::Acquire)
        && crate::envx::var("STRATA_SKIP_INTRO").is_ok_and(|v| v == "1")
}

/// Resolves one of the `Bink*` interposer exports by name.
pub fn resolve(name: &str) -> Option<*const c_void> {
    match name {
        "BinkOpen" => Some(bink_open as *const c_void),
        "BinkClose" => Some(bink_close as *const c_void),
        "BinkDoFrame" => Some(bink_do_frame as *const c_void),
        "BinkNextFrame" => Some(bink_next_frame as *const c_void),
        "BinkWait" => Some(bink_wait as *const c_void),
        "BinkCopyToBuffer" => Some(bink_copy_to_buffer as *const c_void),
        "BinkCopyToBufferRect" => Some(bink_copy_to_buffer_rect as *const c_void),
        "BinkGoto" => Some(bink_goto as *const c_void),
        "BinkShouldSkip" => Some(bink_should_skip as *const c_void),
        "BinkPause" => Some(bink_pause as *const c_void),
        "BinkSetVolume" => Some(bink_set_volume as *const c_void),
        _ => None,
    }
}

fn deferred_skip_handles() -> &'static std::sync::Mutex<std::collections::HashSet<usize>> {
    static DEFERRED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<usize>>> =
        std::sync::OnceLock::new();
    DEFERRED.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

unsafe extern "system" fn bink_open(name: *const i8, flags: u32) -> *mut c_void {
    let skip = should_skip_bink_with_flags(flags)
        || should_skip_intro()
        || crate::title_hooks::skip_to_iis_enabled();
    if let Some(ffi) = host_bink() {
        let f: unsafe extern "system" fn(*const i8, u32) -> *mut c_void =
            unsafe { std::mem::transmute(ffi.bink_open) };
        let handle = unsafe { f(name, flags) };
        if !handle.is_null() {
            if skip {
                // Defer jumping to `frames` until the first `BinkNextFrame`/`BinkGoto`
                // so frame 1 decodes normally and titles that present once before
                // checking end-of-movie do not flash an undecoded all-zero YUV buffer.
                deferred_skip_handles()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(handle as usize);
            } else {
                ACTIVE_MOVIES.fetch_add(1, Ordering::AcqRel);
            }
        }
        return handle;
    }
    if skip {
        return alloc_synthetic_bink(true);
    }
    ACTIVE_MOVIES.fetch_add(1, Ordering::AcqRel);
    alloc_synthetic_bink(false)
}

unsafe extern "system" fn bink_close(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    deferred_skip_handles()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(handle as usize));
    let _ = ACTIVE_MOVIES.try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
        Some(n.saturating_sub(1))
    });
    if synthetic_handles()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(handle as usize))
    {
        // SAFETY: allocated by `alloc_synthetic_bink` via `Box::into_raw`.
        unsafe { drop(Box::from_raw(handle as *mut BinkHeader)) };
        return;
    }
    if let Some(ffi) = host_bink() {
        let f: unsafe extern "system" fn(*mut c_void) =
            unsafe { std::mem::transmute(ffi.bink_close) };
        unsafe { f(handle) };
    }
}

unsafe extern "system" fn bink_do_frame(handle: *mut c_void) -> i32 {
    if handle.is_null() {
        return 0;
    }
    if is_synthetic_handle(handle) {
        return 0;
    }
    if let Some(ffi) = host_bink()
        && ffi.bink_do_frame != 0
    {
        let f: unsafe extern "system" fn(*mut c_void) -> i32 =
            unsafe { std::mem::transmute(ffi.bink_do_frame) };
        return unsafe { f(handle) };
    }
    0
}

unsafe extern "system" fn bink_next_frame(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    if deferred_skip_handles()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(handle as usize))
    {
        unsafe { skip_handle_to_end(handle) };
        return;
    }
    if is_synthetic_handle(handle) {
        let hdr = handle as *mut BinkHeader;
        unsafe {
            (*hdr).frame_num = (*hdr).frame_num.saturating_add(1).min((*hdr).frames);
        }
        return;
    }
    if let Some(ffi) = host_bink()
        && ffi.bink_next_frame != 0
    {
        let f: unsafe extern "system" fn(*mut c_void) =
            unsafe { std::mem::transmute(ffi.bink_next_frame) };
        unsafe { f(handle) };
    }
}

unsafe extern "system" fn bink_wait(handle: *mut c_void) -> i32 {
    if handle.is_null() || is_synthetic_handle(handle) {
        return 0;
    }
    if let Some(ffi) = host_bink()
        && ffi.bink_wait != 0
    {
        let f: unsafe extern "system" fn(*mut c_void) -> i32 =
            unsafe { std::mem::transmute(ffi.bink_wait) };
        return unsafe { f(handle) };
    }
    0
}

unsafe extern "system" fn bink_copy_to_buffer(
    handle: *mut c_void,
    dest: *mut c_void,
    dest_pitch: i32,
    dest_height: u32,
    dest_x: u32,
    dest_y: u32,
    flags: u32,
) -> i32 {
    if handle.is_null() || is_synthetic_handle(handle) {
        return 0;
    }
    if let Some(ffi) = host_bink()
        && ffi.bink_copy_to_buffer != 0
    {
        strata_gpu::watch::note(
            "io bink",
            dest as u64,
            u64::from(dest_pitch.unsigned_abs()) * u64::from(dest_height),
        );
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, i32, u32, u32, u32, u32) -> i32 =
            unsafe { std::mem::transmute(ffi.bink_copy_to_buffer) };
        return unsafe { f(handle, dest, dest_pitch, dest_height, dest_x, dest_y, flags) };
    }
    0
}

unsafe extern "system" fn bink_copy_to_buffer_rect(
    handle: *mut c_void,
    dest: *mut c_void,
    dest_pitch: i32,
    dest_height: u32,
    dest_x: u32,
    dest_y: u32,
    src_x: u32,
    src_y: u32,
    src_w: u32,
    src_h: u32,
    flags: u32,
) -> i32 {
    if handle.is_null() || is_synthetic_handle(handle) {
        return 0;
    }
    if let Some(ffi) = host_bink()
        && ffi.bink_copy_to_buffer_rect != 0
    {
        let f: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            i32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        ) -> i32 = unsafe { std::mem::transmute(ffi.bink_copy_to_buffer_rect) };
        return unsafe {
            f(
                handle,
                dest,
                dest_pitch,
                dest_height,
                dest_x,
                dest_y,
                src_x,
                src_y,
                src_w,
                src_h,
                flags,
            )
        };
    }
    0
}

unsafe extern "system" fn bink_goto(handle: *mut c_void, frame: u32, flags: i32) {
    if handle.is_null() {
        return;
    }
    if deferred_skip_handles()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(handle as usize))
    {
        unsafe { skip_handle_to_end(handle) };
        return;
    }
    if is_synthetic_handle(handle) {
        let hdr = handle as *mut BinkHeader;
        unsafe {
            (*hdr).frame_num = frame.min((*hdr).frames);
        }
        return;
    }
    if let Some(ffi) = host_bink()
        && ffi.bink_goto != 0
    {
        let f: unsafe extern "system" fn(*mut c_void, u32, i32) =
            unsafe { std::mem::transmute(ffi.bink_goto) };
        unsafe { f(handle, frame, flags) };
    }
}

unsafe extern "system" fn bink_should_skip(handle: *mut c_void) -> i32 {
    if handle.is_null() || is_synthetic_handle(handle) {
        return 0;
    }
    if let Some(ffi) = host_bink()
        && ffi.bink_should_skip != 0
    {
        let f: unsafe extern "system" fn(*mut c_void) -> i32 =
            unsafe { std::mem::transmute(ffi.bink_should_skip) };
        return unsafe { f(handle) };
    }
    0
}

unsafe extern "system" fn bink_pause(handle: *mut c_void, pause: i32) -> i32 {
    if handle.is_null() || is_synthetic_handle(handle) {
        return pause;
    }
    if let Some(ffi) = host_bink()
        && ffi.bink_pause != 0
    {
        let f: unsafe extern "system" fn(*mut c_void, i32) -> i32 =
            unsafe { std::mem::transmute(ffi.bink_pause) };
        return unsafe { f(handle, pause) };
    }
    pause
}

unsafe extern "system" fn bink_set_volume(handle: *mut c_void, track: u32, vol: i32) {
    if handle.is_null() || is_synthetic_handle(handle) {
        return;
    }
    if let Some(ffi) = host_bink()
        && ffi.bink_set_volume != 0
    {
        let f: unsafe extern "system" fn(*mut c_void, u32, i32) =
            unsafe { std::mem::transmute(ffi.bink_set_volume) };
        unsafe { f(handle, track, vol) };
    }
}

const TRACE_NAMES: [&str; 7] = [
    "BinkOpenWithOptions",
    "BinkRegisterFrameBuffers",
    "BinkStartAsyncThread",
    "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait",
    "BinkWait",
    "BinkNextFrame",
];

type TraceExport = unsafe extern "system" fn(usize, usize, usize, usize) -> usize;

const TRACE_WRAPPERS: [TraceExport; 7] = [
    trace_open_with_options,
    trace_register_frame_buffers,
    trace_start_async_thread,
    trace_do_frame_async_multi,
    trace_do_frame_async_wait,
    trace_wait,
    trace_next_frame,
];

static TRACE_ORIG: [AtomicUsize; 7] = [const { AtomicUsize::new(0) }; 7];
static TRACE_COUNTS: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];
static REGISTERED_PLANES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Whether `STRATA_TRACE_BINK=1` traces the title's Bink calls.
pub fn trace_on() -> bool {
    trace_enabled()
}

fn trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("STRATA_TRACE_BINK").is_some_and(|v| v == "1"))
}

/// Binds a title import of a Bink DLL export: to [`title_skip`]'s wrapper
/// when that movie export is wrapped for skipping, else to the opt-in
/// tracer (`STRATA_TRACE_BINK=1`), else as it is.
pub fn wrap_title_export(dll: &str, func: &str, addr: usize) -> usize {
    let skipped = title_skip::wrap(dll, func, addr);
    if skipped != addr {
        return skipped;
    }
    if !trace_enabled() || addr == 0 {
        return addr;
    }
    let file_name = dll.rsplit(['\\', '/']).next().unwrap_or(dll);
    let is_bink = file_name
        .get(..4)
        .is_some_and(|s| s.eq_ignore_ascii_case("bink"));
    if !is_bink {
        return addr;
    }
    let Some(idx) = TRACE_NAMES.iter().position(|&n| n == func) else {
        return addr;
    };
    let prev = TRACE_ORIG[idx].compare_exchange(0, addr, Ordering::AcqRel, Ordering::Acquire);
    if prev.is_err_and(|bound| bound != addr) {
        return addr;
    }
    TRACE_WRAPPERS[idx] as usize
}

#[inline]
unsafe fn trace_forward(idx: usize, a0: usize, a1: usize, a2: usize, a3: usize) -> usize {
    let orig = TRACE_ORIG[idx].load(Ordering::Acquire);
    let f: TraceExport = unsafe { std::mem::transmute::<usize, TraceExport>(orig) };
    unsafe { f(a0, a1, a2, a3) }
}

fn trace_ptr_readable(addr: usize, len: usize) -> bool {
    #[repr(C)]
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
    unsafe extern "system" {
        fn VirtualQuery(addr: *const c_void, info: *mut Mbi, len: usize) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const READABLE: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
    const NO_ACCESS: u32 = 0x01 | 0x100;
    if addr == 0 {
        return false;
    }
    let mut info = std::mem::MaybeUninit::<Mbi>::zeroed();
    let n = unsafe {
        VirtualQuery(
            addr as *const c_void,
            info.as_mut_ptr(),
            std::mem::size_of::<Mbi>(),
        )
    };
    if n == 0 {
        return false;
    }
    let info = unsafe { info.assume_init() };
    info.state == MEM_COMMIT
        && info.protect & READABLE != 0
        && info.protect & NO_ACCESS == 0
        && addr
            .checked_add(len)
            .is_some_and(|end| end <= info.base.saturating_add(info.region_size))
}

unsafe fn read_bink_header(hbink: usize) -> Option<BinkHeader> {
    if !trace_ptr_readable(hbink, std::mem::size_of::<BinkHeader>()) {
        return None;
    }
    Some(unsafe { std::ptr::read_unaligned(hbink as *const BinkHeader) })
}

unsafe extern "system" fn trace_open_with_options(
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
) -> usize {
    let ret = unsafe { trace_forward(0, a0, a1, a2, a3) };
    if let Some(hdr) = unsafe { read_bink_header(ret) } {
        eprintln!(
            "[TRACE_BINK] BinkOpenWithOptions(a0={a0:#x}, a1={a1:#x}, flags={a2:#x}) -> hbink={ret:#x} \
             (width={}, height={}, frames={}, frame_num={}, last_frame_num={}, fps={}/{}, read_error={}, open_flags={:#x})",
            hdr.width,
            hdr.height,
            hdr.frames,
            hdr.frame_num,
            hdr.last_frame_num,
            hdr.frame_rate,
            hdr.frame_rate_div,
            hdr.read_error,
            hdr.open_flags
        );
    } else {
        eprintln!(
            "[TRACE_BINK] BinkOpenWithOptions(a0={a0:#x}, a1={a1:#x}, flags={a2:#x}) -> hbink={ret:#x}"
        );
    }
    ret
}

unsafe extern "system" fn trace_register_frame_buffers(
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
) -> usize {
    let ret = unsafe { trace_forward(1, a0, a1, a2, a3) };
    if a1 != 0 && trace_ptr_readable(a1, 40 * std::mem::size_of::<u64>()) {
        let mut words = [0u64; 40];
        for (i, w) in words.iter_mut().enumerate() {
            *w = unsafe { std::ptr::read_unaligned((a1 as *const u64).add(i)) };
        }
        let formatted: Vec<String> = words
            .iter()
            .enumerate()
            .map(|(i, w)| format!("[{i}]={w:#x}"))
            .collect();
        eprintln!(
            "[TRACE_BINK] BinkRegisterFrameBuffers(hbink={a0:#x}, set={a1:#x}) -> ret={ret} words: {}",
            formatted.join(" ")
        );
        let mut planes = REGISTERED_PLANES.lock().unwrap_or_else(|e| e.into_inner());
        for &w in &words {
            if w >= 0x1_0000_0000
                && w < 0x0001_0000_0000_0000
                && w % 64 == 0
                && planes.len() < 12
                && !planes.contains(&w)
            {
                planes.push(w);
            }
        }
    } else {
        eprintln!("[TRACE_BINK] BinkRegisterFrameBuffers(hbink={a0:#x}, set={a1:#x}) -> ret={ret}");
    }
    ret
}

unsafe extern "system" fn trace_start_async_thread(
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
) -> usize {
    let ret = unsafe { trace_forward(2, a0, a1, a2, a3) };
    if TRACE_COUNTS[2].fetch_add(1, Ordering::Relaxed) < 16 {
        eprintln!("[TRACE_BINK] BinkStartAsyncThread(thread={a0}, param={a1:#x}) -> ret={ret}");
    }
    ret
}

unsafe extern "system" fn trace_do_frame_async_multi(
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
) -> usize {
    let ret = unsafe { trace_forward(3, a0, a1, a2, a3) };
    if TRACE_COUNTS[3].fetch_add(1, Ordering::Relaxed) < 12 {
        eprintln!(
            "[TRACE_BINK] BinkDoFrameAsyncMulti(hbink={a0:#x}, threads={a1:#x}, count={a2}) -> ret={ret}"
        );
    }
    ret
}

unsafe extern "system" fn trace_do_frame_async_wait(
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
) -> usize {
    let ret = unsafe { trace_forward(4, a0, a1, a2, a3) };
    let call_n = TRACE_COUNTS[4].fetch_add(1, Ordering::Relaxed);
    let nz_call_n = if ret != 0 {
        TRACE_COUNTS[7].fetch_add(1, Ordering::Relaxed)
    } else {
        usize::MAX
    };
    if call_n < 20 || (ret != 0 && nz_call_n < 20) {
        if let Some(hdr) = unsafe { read_bink_header(a0) } {
            eprintln!(
                "[TRACE_BINK] BinkDoFrameAsyncWait(hbink={a0:#x}, us={a1}) -> ret={ret} (frame_num={}, last_frame_num={}, read_error={})",
                hdr.frame_num, hdr.last_frame_num, hdr.read_error
            );
        } else {
            eprintln!("[TRACE_BINK] BinkDoFrameAsyncWait(hbink={a0:#x}, us={a1}) -> ret={ret}");
        }
    }
    if ret != 0 && nz_call_n < 5 {
        let planes = REGISTERED_PLANES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut report = Vec::with_capacity(planes.len());
        for ptr in planes {
            let mut nz_bytes = 0usize;
            let mut readable_chunks = 0usize;
            for off in (0..1024 * 1024usize).step_by(4096) {
                let sample_addr = ptr as usize + off;
                if trace_ptr_readable(sample_addr, 64) {
                    readable_chunks += 1;
                    let slice = unsafe { std::slice::from_raw_parts(sample_addr as *const u8, 64) };
                    nz_bytes += slice.iter().filter(|&&b| b != 0).count();
                }
            }
            report.push(format!(
                "{ptr:#x}:nz={nz_bytes}/{} ({readable_chunks}chunks)",
                readable_chunks * 64
            ));
        }
        eprintln!(
            "[TRACE_BINK] plane samples after Wait!=0 (#{nz_call_n}): {}",
            report.join(", ")
        );
    }
    ret
}

unsafe extern "system" fn trace_wait(a0: usize, a1: usize, a2: usize, a3: usize) -> usize {
    let ret = unsafe { trace_forward(5, a0, a1, a2, a3) };
    if TRACE_COUNTS[5].fetch_add(1, Ordering::Relaxed) < 12 {
        eprintln!("[TRACE_BINK] BinkWait(hbink={a0:#x}) -> ret={ret}");
    }
    ret
}

unsafe extern "system" fn trace_next_frame(a0: usize, a1: usize, a2: usize, a3: usize) -> usize {
    let ret = unsafe { trace_forward(6, a0, a1, a2, a3) };
    if TRACE_COUNTS[6].fetch_add(1, Ordering::Relaxed) < 12 {
        if let Some(hdr) = unsafe { read_bink_header(a0) } {
            eprintln!(
                "[TRACE_BINK] BinkNextFrame(hbink={a0:#x}) -> frame_num={}",
                hdr.frame_num
            );
        } else {
            eprintln!("[TRACE_BINK] BinkNextFrame(hbink={a0:#x})");
        }
    }
    ret
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_all_bink_exports_and_tracks_real_header_handle() {
        for sym in [
            "BinkOpen",
            "BinkClose",
            "BinkDoFrame",
            "BinkNextFrame",
            "BinkWait",
            "BinkCopyToBuffer",
            "BinkCopyToBufferRect",
            "BinkGoto",
            "BinkShouldSkip",
            "BinkPause",
            "BinkSetVolume",
        ] {
            assert!(resolve(sym).is_some(), "missing {sym}");
        }
        let h = unsafe { bink_open(std::ptr::null(), 0) };
        assert!(!h.is_null());
        assert_ne!(h as usize, 0xB14C_0001);
        assert!(is_movie_active());
        let hdr = unsafe { &*(h as *const BinkHeader) };
        assert_eq!(hdr.frames, 1);
        assert_eq!(hdr.frame_num, 0);
        unsafe { bink_next_frame(h) };
        assert_eq!(unsafe { (*(h as *const BinkHeader)).frame_num }, 1);
        unsafe { bink_close(h) };
        assert!(!is_movie_active());
    }

    #[test]
    fn skip_handle_to_end_sets_frame_num_equal_to_frames() {
        let mut hdr = BinkHeader {
            width: 1920,
            height: 1080,
            frames: 240,
            frame_num: 12,
            ..Default::default()
        };
        unsafe { skip_handle_to_end((&mut hdr as *mut BinkHeader).cast()) };
        assert_eq!(hdr.frame_num, 240);
        assert_eq!(hdr.last_frame_num, 240);
    }

    #[test]
    fn bink_skip_mode_distinguishes_once_only_from_all_looping() {
        assert_eq!(BinkSkipMode::parse("0"), BinkSkipMode::Off);
        assert_eq!(BinkSkipMode::parse(""), BinkSkipMode::Off);
        assert_eq!(BinkSkipMode::parse("1"), BinkSkipMode::OnceOnly);
        assert_eq!(BinkSkipMode::parse("once"), BinkSkipMode::OnceOnly);
        assert_eq!(BinkSkipMode::parse("all"), BinkSkipMode::All);
        assert_eq!(BinkSkipMode::parse("ALL"), BinkSkipMode::All);

        assert!(!BinkSkipMode::Off.should_skip(0));
        assert!(!BinkSkipMode::Off.should_skip(BINK_FLAG_LOOP));

        assert!(BinkSkipMode::OnceOnly.should_skip(0));
        assert!(!BinkSkipMode::OnceOnly.should_skip(BINK_FLAG_LOOP));

        assert!(BinkSkipMode::All.should_skip(0));
        assert!(BinkSkipMode::All.should_skip(BINK_FLAG_LOOP));
    }
}

/// Skipping the title's own Bink movies (its `Bink2Scarlett.dll`), ported
/// from MiniXS (`crates/larp-hle/src/modules/bink.rs`, `LARP_SKIP_BINK` /
/// `LARP_SKIP_INTRO`). The DLL stays loaded and opens every movie, but a
/// skipped movie is put on its last frame before its first is shown and no
/// frame of it is decoded, so the title's own end-of-movie check ends it at
/// once. Only the exports a player loop calls on an open movie are wrapped
/// (all take the movie first and at most three more integer arguments).
///
/// Off by default: `STRATA_SKIP_INTRO=1` skips only the intro (3840x2160,
/// 450 frames, the first movie), straight to the menu; `STRATA_SKIP_BINK=1`
/// skips every movie that does not loop, `all` every movie (menu
/// backgrounds stay dark).
pub mod title_skip {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    pub(crate) enum Mode {
        Off,
        NotLooping,
        All,
        Intro,
    }

    const INTRO: (u32, u32, u32) = (3840, 2160, 450);
    static FIRST_SEEN: AtomicBool = AtomicBool::new(false);

    /// The start of the player's movie structure (`HBINK` points at it).
    #[repr(C)]
    #[allow(dead_code)]
    pub(crate) struct Movie {
        pub width: u32,
        pub height: u32,
        pub frames: u32,
        pub frame_num: u32,
        pub last_frame_num: u32,
        pub frame_rate: u32,
        pub frame_rate_div: u32,
        pub read_error: u32,
        pub open_flags: u32,
    }
    const _: () = assert!(std::mem::offset_of!(Movie, open_flags) == 0x20);
    const WILL_LOOP: u32 = 0x80;

    const NAMES: [&str; 9] = [
        "BinkClose",
        "BinkWait",
        "BinkShouldSkip",
        "BinkDoFrame",
        "BinkDoFrameAsync",
        "BinkDoFrameAsyncMulti",
        "BinkDoFrameAsyncWait",
        "BinkNextFrame",
        "BinkGoto",
    ];
    const CLOSE: usize = 0;
    type Export = extern "system" fn(*mut Movie, usize, usize, usize) -> usize;
    const WRAPPERS: [Export; 9] = [
        close,
        wait,
        should_skip,
        do_frame,
        do_frame_async,
        do_frame_async_multi,
        do_frame_async_wait,
        next_frame,
        goto,
    ];
    static ORIGINALS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];
    static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
    static MOVIES: Mutex<Option<HashMap<usize, bool>>> = Mutex::new(None);

    pub(crate) fn mode_from(skip_bink: Option<&str>, skip_intro: Option<&str>) -> Mode {
        match skip_bink.map(str::trim) {
            Some("1") | Some("once") => return Mode::NotLooping,
            Some(v) if v.eq_ignore_ascii_case("all") => return Mode::All,
            _ => {}
        }
        if skip_intro.is_some_and(|v| v.trim() == "1") {
            Mode::Intro
        } else {
            Mode::Off
        }
    }

    /// The address a title import of `dll!name` found at `address` is bound to.
    pub fn wrap(dll: &str, name: &str, address: usize) -> usize {
        static FROM_ENV: OnceLock<Mode> = OnceLock::new();
        let mode = *FROM_ENV.get_or_init(|| {
            let mode = mode_from(
                crate::envx::var("STRATA_SKIP_BINK").ok().as_deref(),
                crate::envx::var("STRATA_SKIP_INTRO").ok().as_deref(),
            );
            crate::crash::log_line(&format!("Bink: title movies skipped: {mode:?} (STRATA_SKIP_INTRO=1: the intro; STRATA_SKIP_BINK=1|all)"));
            mode
        });
        wrap_with(mode, dll, name, address)
    }

    fn wrap_with(mode: Mode, dll: &str, name: &str, address: usize) -> usize {
        let file = dll.rsplit(['\\', '/']).next().unwrap_or(dll);
        let is_bink = file
            .get(..4)
            .is_some_and(|s| s.eq_ignore_ascii_case("bink"));
        if mode == Mode::Off || !is_bink || address == 0 {
            return address;
        }
        let Some(i) = NAMES.iter().position(|&n| n == name) else {
            return address;
        };
        let first = ORIGINALS[i].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
        if first.is_err_and(|bound| bound != address) {
            return address;
        }
        MODE.store(mode as u8, Ordering::Relaxed);
        WRAPPERS[i] as usize
    }

    fn forward(i: usize, movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
        // SAFETY: a wrapper is bound only once its original is stored, and
        // every wrapped export has this shape.
        let original: Export =
            unsafe { std::mem::transmute::<usize, Export>(ORIGINALS[i].load(Ordering::Acquire)) };
        original(movie, a, b, c)
    }

    fn skipped(movie: *mut Movie) -> bool {
        if movie.is_null() {
            return false;
        }
        let mut movies = MOVIES.lock().unwrap_or_else(|e| e.into_inner());
        let movies = movies.get_or_insert_with(HashMap::new);
        let skip = *movies.entry(movie as usize).or_insert_with(|| {
            // SAFETY: the handle the DLL opened points at the movie structure.
            let m = unsafe { &*movie };
            let looping = m.open_flags & WILL_LOOP != 0;
            let mode = MODE.load(Ordering::Relaxed);
            let wanted = if mode == Mode::Intro as u8 {
                let first = !FIRST_SEEN.swap(true, Ordering::Relaxed);
                first && (m.width, m.height, m.frames) == INTRO
            } else {
                !looping || mode == Mode::All as u8
            };
            let skip = m.frames > 0 && wanted;
            crate::crash::log_line(&format!(
                "Bink movie {}x{}, {} frames, looping {looping}: {}",
                m.width,
                m.height,
                m.frames,
                if skip { "skipped" } else { "played" }
            ));
            skip
        });
        if skip {
            // SAFETY: as above; the DLL no longer runs for this movie.
            unsafe {
                let frames = (*movie).frames;
                (*movie).frame_num = frames;
                (*movie).last_frame_num = frames;
            }
        }
        skip
    }

    extern "system" fn close(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
        if let Some(m) = MOVIES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            m.remove(&(movie as usize));
        }
        forward(CLOSE, movie, a, b, c)
    }

    macro_rules! wrapper {
        ($name:ident, $i:literal, $skipped:expr) => {
            extern "system" fn $name(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
                if skipped(movie) {
                    return $skipped;
                }
                forward($i, movie, a, b, c)
            }
        };
    }
    // No waiting; nothing to skip; decoding done at once; no moving off the
    // last frame.
    wrapper!(wait, 1, 0);
    wrapper!(should_skip, 2, 0);
    wrapper!(do_frame, 3, 0);
    wrapper!(do_frame_async, 4, 1);
    wrapper!(do_frame_async_multi, 5, 1);
    wrapper!(do_frame_async_wait, 6, 1);
    wrapper!(next_frame, 7, 0);
    wrapper!(goto, 8, 0);

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn modes() {
            assert_eq!(mode_from(None, None), Mode::Off);
            assert_eq!(mode_from(None, Some("1")), Mode::Intro);
            assert_eq!(mode_from(Some("1"), Some("0")), Mode::NotLooping);
            assert_eq!(mode_from(Some(" ALL "), None), Mode::All);
            assert_eq!(mode_from(Some("0"), Some("1")), Mode::Intro);
        }

        #[test]
        fn only_bink_exports_are_wrapped() {
            extern "system" fn f(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
                0
            }
            let a = f as *const () as usize;
            assert_eq!(wrap_with(Mode::Intro, "kernel32.dll", "BinkWait", a), a);
            assert_eq!(
                wrap_with(Mode::Intro, "bink2scarlett.dll", "BinkOpenWithOptions", a),
                a
            );
            assert_eq!(wrap_with(Mode::Off, "bink2scarlett.dll", "BinkWait", a), a);
            assert_ne!(
                wrap_with(Mode::Intro, "C:\\x\\Bink2Scarlett.dll", "BinkWait", a),
                a
            );
        }
    }
}
