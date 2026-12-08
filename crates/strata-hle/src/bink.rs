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
