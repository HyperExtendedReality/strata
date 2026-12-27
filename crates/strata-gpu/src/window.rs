//! Pure Win32 HWND window (zero external crates) the title's frames are
//! shown in: closing it ends the title, Alt+Enter toggles borderless
//! fullscreen on its monitor, and it can be sized to the back buffer.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
}

#[cfg(windows)]
#[link(name = "gdi32")]
unsafe extern "system" {
    fn GetStockObject(i: i32) -> *mut c_void;
}

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct Point {
    x: i32,
    y: i32,
}

#[cfg(windows)]
#[link(name = "user32")]
unsafe extern "system" {
    fn DefWindowProcW(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize;
    fn RegisterClassExW(wc: *const WndClassExW) -> u16;
    fn CreateWindowExW(
        ex_style: u32,
        class_name: *const u16,
        window_name: *const u16,
        style: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        parent: *mut c_void,
        menu: *mut c_void,
        instance: *mut c_void,
        param: *mut c_void,
    ) -> *mut c_void;
    fn DestroyWindow(hwnd: *mut c_void) -> i32;
    fn ShowWindow(hwnd: *mut c_void, cmd: i32) -> i32;
    fn GetMessageW(msg: *mut Msg, hwnd: *mut c_void, min: u32, max: u32) -> i32;
    fn PostMessageW(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> i32;
    fn PostQuitMessage(exit_code: i32);
    fn TranslateMessage(msg: *const Msg) -> i32;
    fn DispatchMessageW(msg: *const Msg) -> isize;
    fn GetClientRect(hwnd: *mut c_void, rect: *mut [i32; 4]) -> i32;
    fn GetWindowRect(hwnd: *mut c_void, rect: *mut [i32; 4]) -> i32;
    fn AdjustWindowRectEx(rect: *mut [i32; 4], style: u32, menu: i32, ex_style: u32) -> i32;
    fn SetWindowPos(
        hwnd: *mut c_void,
        after: *mut c_void,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        flags: u32,
    ) -> i32;
    fn SetWindowLongPtrW(hwnd: *mut c_void, index: i32, value: isize) -> isize;
    fn MonitorFromWindow(hwnd: *mut c_void, flags: u32) -> *mut c_void;
    fn MonitorFromPoint(pt: Point, flags: u32) -> *mut c_void;
    fn GetMonitorInfoW(monitor: *mut c_void, info: *mut MonitorInfo) -> i32;
    fn GetSystemMetrics(index: i32) -> i32;
    fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    fn LoadCursorW(instance: *mut c_void, name: *const u16) -> *mut c_void;
    fn SetWindowTextW(hwnd: *mut c_void, text: *const u16) -> i32;
    fn GetGUIThreadInfo(thread_id: u32, info: *mut GuiThreadInfo) -> i32;
}

#[repr(C)]
#[derive(Default)]
struct GuiThreadInfo {
    cb_size: u32,
    flags: u32,
    hwnd_active: *mut c_void,
    hwnd_focus: *mut c_void,
    hwnd_capture: *mut c_void,
    hwnd_menu_owner: *mut c_void,
    hwnd_move_size: *mut c_void,
    hwnd_caret: *mut c_void,
    rc_caret: [i32; 4],
}

#[repr(C)]
struct WndClassExW {
    cb_size: u32,
    style: u32,
    wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
    cls_extra: i32,
    wnd_extra: i32,
    instance: *mut c_void,
    icon: *mut c_void,
    cursor: *mut c_void,
    bg_brush: *mut c_void,
    menu_name: *const u16,
    class_name: *const u16,
    icon_sm: *mut c_void,
}

#[repr(C)]
#[derive(Default)]
struct Msg {
    hwnd: *mut c_void,
    message: u32,
    wparam: usize,
    lparam: isize,
    time: u32,
    pt_x: i32,
    pt_y: i32,
}

#[repr(C)]
struct MonitorInfo {
    size: u32,
    monitor: [i32; 4],
    work: [i32; 4],
    flags: u32,
}

const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
const WS_POPUP: u32 = 0x8000_0000;
const WS_VISIBLE: u32 = 0x1000_0000;
const GWL_STYLE: i32 = -16;
const SWP_NOZORDER: u32 = 0x0004;
const SWP_FRAMECHANGED: u32 = 0x0020;
const SWP_NOMOVE: u32 = 0x0002;
const WM_APP_TOGGLE_FULLSCREEN: u32 = 0x8001;
const WM_APP_DESTROY: u32 = 0x8002;
#[cfg(windows)]
const DPI_AWARENESS_PER_MONITOR_V2: isize = -4;
#[cfg(windows)]
const BLACK_BRUSH: i32 = 4;

/// Clamps `desired_w`x`desired_h` into `max_w`x`max_h` while preserving aspect ratio.
pub fn fit_window_size(desired_w: u32, desired_h: u32, max_w: u32, max_h: u32) -> (u32, u32) {
    let (dw, dh) = (desired_w.max(1), desired_h.max(1));
    let (mw, mh) = (max_w.max(1), max_h.max(1));
    if dw <= mw && dh <= mh {
        return (dw, dh);
    }
    let scale = (mw as f64 / dw as f64).min(mh as f64 / dh as f64);
    let w = ((dw as f64 * scale).round() as u32).clamp(1, mw);
    let h = ((dh as f64 * scale).round() as u32).clamp(1, mh);
    (w, h)
}

#[cfg(windows)]
fn primary_monitor_rects() -> ([i32; 4], [i32; 4]) {
    unsafe {
        let prev_dpi = SetThreadDpiAwarenessContext(DPI_AWARENESS_PER_MONITOR_V2);
        let mon = MonitorFromPoint(Point { x: 0, y: 0 }, 1);
        let mut mi = MonitorInfo {
            size: std::mem::size_of::<MonitorInfo>() as u32,
            monitor: [0; 4],
            work: [0; 4],
            flags: 0,
        };
        let ok = !mon.is_null() && GetMonitorInfoW(mon, &mut mi) != 0;
        let sm_w = if ok { 0 } else { GetSystemMetrics(0) };
        let sm_h = if ok { 0 } else { GetSystemMetrics(1) };
        if prev_dpi != 0 {
            SetThreadDpiAwarenessContext(prev_dpi);
        }
        if ok {
            (mi.monitor, mi.work)
        } else {
            let r = [0, 0, sm_w.max(1920), sm_h.max(1080)];
            (r, r)
        }
    }
}

/// Primary monitor resolution in physical pixels (DPI-aware).
pub fn primary_monitor_size() -> (u32, u32) {
    #[cfg(windows)]
    {
        let (m, _) = primary_monitor_rects();
        ((m[2] - m[0]).max(1) as u32, (m[3] - m[1]).max(1) as u32)
    }
    #[cfg(not(windows))]
    {
        (1920, 1080)
    }
}

/// Primary monitor work area `(x, y, width, height)` in physical pixels (DPI-aware).
pub fn primary_monitor_work_area() -> (i32, i32, u32, u32) {
    #[cfg(windows)]
    {
        let (_, w) = primary_monitor_rects();
        (
            w[0],
            w[1],
            (w[2] - w[0]).max(1) as u32,
            (w[3] - w[1]).max(1) as u32,
        )
    }
    #[cfg(not(windows))]
    {
        (0, 0, 1920, 1080)
    }
}

/// The window was closed (WM_CLOSE / WM_DESTROY).
static CLOSED: AtomicBool = AtomicBool::new(false);
/// Current borderless fullscreen state tracked by the UI thread.
static UI_FULLSCREEN: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static UI_WINDOWED_RECT: std::sync::Mutex<[i32; 4]> = std::sync::Mutex::new([0; 4]);

#[cfg(windows)]
static HOTKEY_FLAGS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(windows)]
static MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Returns and clears pending HUD/menu hotkey bits (`bit 0=F1, 1=F2, 2=F3, 3=F4`).
pub fn take_hotkey_flags() -> u32 {
    #[cfg(windows)]
    {
        HOTKEY_FLAGS.swap(0, Ordering::AcqRel)
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// Returns `true` when the F1 in-game settings menu is open (suppressing title keyboard input).
pub fn is_menu_open() -> bool {
    #[cfg(windows)]
    {
        MENU_OPEN.load(Ordering::Acquire)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

static GAMEPAD_MODE: AtomicBool = AtomicBool::new(false);

/// Enables or disables gamepad-mode KBM prompt isolation.
pub fn set_gamepad_mode(active: bool) {
    GAMEPAD_MODE.store(active, Ordering::Release);
}

/// Returns `true` when gamepad mode is active and KBM messages should fall through
/// to `DefWindowProcW` without triggering KBM prompt switches.
pub fn is_gamepad_mode() -> bool {
    GAMEPAD_MODE.load(Ordering::Acquire)
}

/// Returns `true` when a Win32 menu or popup is active on the current GUI thread
/// (`GetGUIThreadInfo`), guarding click-to-capture from stealing menu clicks.
pub fn is_gui_menu_active() -> bool {
    #[cfg(windows)]
    {
        const GUI_INMENUMODE: u32 = 0x0004;
        const GUI_POPUPMENUMODE: u32 = 0x0010;
        const GUI_SYSTEMMENUMODE: u32 = 0x0008;
        let mut info = GuiThreadInfo {
            cb_size: std::mem::size_of::<GuiThreadInfo>() as u32,
            ..Default::default()
        };
        if unsafe { GetGUIThreadInfo(0, &mut info) } != 0 {
            return (info.flags & (GUI_INMENUMODE | GUI_POPUPMENUMODE | GUI_SYSTEMMENUMODE)) != 0;
        }
        false
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Updates a Win32 window title via `SetWindowTextW`.
pub fn set_window_title(hwnd: *mut c_void, title: &str) -> bool {
    #[cfg(windows)]
    {
        if hwnd.is_null() {
            return false;
        }
        let wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe { SetWindowTextW(hwnd, wide.as_ptr()) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd, title);
        false
    }
}

#[cfg(windows)]
unsafe fn apply_fullscreen_on_ui_thread(hwnd: *mut c_void, on: bool) {
    if on == UI_FULLSCREEN.load(Ordering::Acquire) {
        return;
    }
    unsafe {
        if on {
            let mut wr = [0i32; 4];
            GetWindowRect(hwnd, &mut wr);
            *UI_WINDOWED_RECT.lock().unwrap() = wr;
            let mut mi = MonitorInfo {
                size: std::mem::size_of::<MonitorInfo>() as u32,
                monitor: [0; 4],
                work: [0; 4],
                flags: 0,
            };
            GetMonitorInfoW(MonitorFromWindow(hwnd, 2), &mut mi);
            SetWindowLongPtrW(hwnd, GWL_STYLE, (WS_POPUP | WS_VISIBLE) as isize);
            let m = mi.monitor;
            SetWindowPos(
                hwnd,
                std::ptr::null_mut(),
                m[0],
                m[1],
                m[2] - m[0],
                m[3] - m[1],
                SWP_NOZORDER | SWP_FRAMECHANGED,
            );
        } else {
            SetWindowLongPtrW(hwnd, GWL_STYLE, (WS_OVERLAPPEDWINDOW | WS_VISIBLE) as isize);
            let mut r = *UI_WINDOWED_RECT.lock().unwrap();
            if r[2] <= r[0] || r[3] <= r[1] {
                let (wx, wy, ww, wh) = primary_monitor_work_area();
                let (cw, ch) = fit_window_size(ww, wh, ww, wh);
                r = [wx, wy, wx + cw as i32, wy + ch as i32];
            }
            SetWindowPos(
                hwnd,
                std::ptr::null_mut(),
                r[0],
                r[1],
                r[2] - r[0],
                r[3] - r[1],
                SWP_NOZORDER | SWP_FRAMECHANGED,
            );
        }
    }
    UI_FULLSCREEN.store(on, Ordering::Release);
}

#[cfg(windows)]
unsafe extern "system" fn wnd_proc(hwnd: *mut c_void, msg: u32, wp: usize, lp: isize) -> isize {
    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_SYSKEYDOWN: u32 = 0x0104;
    const WM_SYSCHAR: u32 = 0x0106;
    const VK_RETURN: usize = 0x0D;
    const VK_F1: usize = 0x70;
    const VK_F4: usize = 0x73;
    match msg {
        WM_CLOSE => {
            CLOSED.store(true, Ordering::Release);
            unsafe { DestroyWindow(hwnd) };
            0
        }
        WM_DESTROY => {
            CLOSED.store(true, Ordering::Release);
            unsafe { PostQuitMessage(0) };
            0
        }
        WM_APP_DESTROY => {
            unsafe { DestroyWindow(hwnd) };
            0
        }
        WM_APP_TOGGLE_FULLSCREEN => {
            let target = if lp != 0 {
                wp != 0
            } else {
                !UI_FULLSCREEN.load(Ordering::Acquire)
            };
            unsafe { apply_fullscreen_on_ui_thread(hwnd, target) };
            0
        }
        WM_KEYDOWN if (VK_F1..=VK_F4).contains(&wp) => {
            let bit = 1u32 << (wp - VK_F1);
            HOTKEY_FLAGS.fetch_or(bit, Ordering::AcqRel);
            if wp == VK_F1 {
                MENU_OPEN.fetch_xor(true, Ordering::AcqRel);
            }
            0
        }
        // Alt+Enter (bit 29: Alt held).
        WM_SYSKEYDOWN if wp == VK_RETURN && (lp >> 29) & 1 == 1 => {
            let next = !UI_FULLSCREEN.load(Ordering::Acquire);
            unsafe { apply_fullscreen_on_ui_thread(hwnd, next) };
            0
        }
        // Swallow the Alt+Enter beep.
        WM_SYSCHAR if wp == VK_RETURN => 0,
        _ => unsafe { DefWindowProcW(hwnd, msg, wp, lp) },
    }
}

pub struct Win32Window {
    pub hinstance: *mut c_void,
    pub hwnd: *mut c_void,
    pub width: u32,
    pub height: u32,
    /// Borderless fullscreen state.
    pub fullscreen: bool,
    #[cfg(windows)]
    ui_thread: Option<std::thread::JoinHandle<()>>,
    #[cfg(target_os = "linux")]
    x11_wm_delete: u64,
    #[cfg(target_os = "linux")]
    x11_closed: bool,
}

#[cfg(target_os = "linux")]
mod x11 {
    use std::ffi::{CStr, c_char, c_int, c_uint, c_ulong, c_void};
    use std::sync::OnceLock;

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub type XOpenDisplayFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    pub type XDefaultScreenFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type XRootWindowFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_ulong;
    pub type XCreateSimpleWindowFn = unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        c_int,
        c_int,
        c_uint,
        c_uint,
        c_uint,
        c_ulong,
        c_ulong,
    ) -> c_ulong;
    pub type XStoreNameFn = unsafe extern "C" fn(*mut c_void, c_ulong, *const c_char) -> c_int;
    pub type XInternAtomFn = unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_ulong;
    pub type XSetWMProtocolsFn =
        unsafe extern "C" fn(*mut c_void, c_ulong, *mut c_ulong, c_int) -> c_int;
    pub type XSelectInputFn = unsafe extern "C" fn(*mut c_void, c_ulong, isize) -> c_int;
    pub type XMapWindowFn = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
    pub type XFlushFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type XPendingFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type XNextEventFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    pub type XGetGeometryFn = unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        *mut c_ulong,
        *mut c_int,
        *mut c_int,
        *mut c_uint,
        *mut c_uint,
        *mut c_uint,
        *mut c_uint,
    ) -> c_int;
    pub type XDestroyWindowFn = unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int;
    pub type XCloseDisplayFn = unsafe extern "C" fn(*mut c_void) -> c_int;

    #[derive(Clone, Copy)]
    pub struct Api {
        pub open_display: XOpenDisplayFn,
        pub default_screen: XDefaultScreenFn,
        pub root_window: XRootWindowFn,
        pub create_simple_window: XCreateSimpleWindowFn,
        pub store_name: XStoreNameFn,
        pub intern_atom: XInternAtomFn,
        pub set_wm_protocols: XSetWMProtocolsFn,
        pub select_input: XSelectInputFn,
        pub map_window: XMapWindowFn,
        pub flush: XFlushFn,
        pub pending: XPendingFn,
        pub next_event: XNextEventFn,
        pub get_geometry: XGetGeometryFn,
        pub destroy_window: XDestroyWindowFn,
        pub close_display: XCloseDisplayFn,
    }

    // SAFETY: function pointers loaded from libX11.so.6 are immutable process-wide.
    unsafe impl Send for Api {}
    unsafe impl Sync for Api {}

    pub fn api() -> Option<&'static Api> {
        static API: OnceLock<Option<Api>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            let handle = dlopen(c"libX11.so.6".as_ptr(), RTLD_NOW);
            if handle.is_null() {
                return None;
            }
            let sym = |name: &CStr| -> Option<*mut c_void> {
                let p = dlsym(handle, name.as_ptr());
                (!p.is_null()).then_some(p)
            };
            Some(Api {
                open_display: std::mem::transmute(sym(c"XOpenDisplay")?),
                default_screen: std::mem::transmute(sym(c"XDefaultScreen")?),
                root_window: std::mem::transmute(sym(c"XRootWindow")?),
                create_simple_window: std::mem::transmute(sym(c"XCreateSimpleWindow")?),
                store_name: std::mem::transmute(sym(c"XStoreName")?),
                intern_atom: std::mem::transmute(sym(c"XInternAtom")?),
                set_wm_protocols: std::mem::transmute(sym(c"XSetWMProtocols")?),
                select_input: std::mem::transmute(sym(c"XSelectInput")?),
                map_window: std::mem::transmute(sym(c"XMapWindow")?),
                flush: std::mem::transmute(sym(c"XFlush")?),
                pending: std::mem::transmute(sym(c"XPending")?),
                next_event: std::mem::transmute(sym(c"XNextEvent")?),
                get_geometry: std::mem::transmute(sym(c"XGetGeometry")?),
                destroy_window: std::mem::transmute(sym(c"XDestroyWindow")?),
                close_display: std::mem::transmute(sym(c"XCloseDisplay")?),
            })
        })
        .as_ref()
    }
}

impl Win32Window {
    #[cfg(windows)]
    pub fn create(title: &str, width: u32, height: u32) -> Option<Self> {
        let title_owned = title.to_string();
        let borderless = std::env::var("STRATA_BORDERLESS").is_ok_and(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
        });
        let (tx, rx) =
            std::sync::mpsc::sync_channel::<Option<(usize, usize, u32, u32, [i32; 4])>>(1);
        let ui_thread = std::thread::Builder::new()
            .name("strata-window".into())
            .spawn(move || {
                let class_name: Vec<u16> = "StrataWindowClass\0".encode_utf16().collect();
                let win_title: Vec<u16> = format!("{title_owned}\0").encode_utf16().collect();
                unsafe {
                    SetThreadDpiAwarenessContext(DPI_AWARENESS_PER_MONITOR_V2);
                    let hinstance = GetModuleHandleW(std::ptr::null());
                    let wc = WndClassExW {
                        cb_size: std::mem::size_of::<WndClassExW>() as u32,
                        style: 0,
                        wnd_proc,
                        cls_extra: 0,
                        wnd_extra: 0,
                        instance: hinstance,
                        icon: std::ptr::null_mut(),
                        cursor: LoadCursorW(std::ptr::null_mut(), 32512 as *const u16),
                        bg_brush: GetStockObject(BLACK_BRUSH),
                        menu_name: std::ptr::null(),
                        class_name: class_name.as_ptr(),
                        icon_sm: std::ptr::null_mut(),
                    };
                    RegisterClassExW(&wc);

                    let (mon_rect, work_rect) = primary_monitor_rects();
                    let (hwnd, actual_w, actual_h, win_rect) = if borderless {
                        let mw = (mon_rect[2] - mon_rect[0]).max(64);
                        let mh = (mon_rect[3] - mon_rect[1]).max(64);
                        let h = CreateWindowExW(
                            0,
                            class_name.as_ptr(),
                            win_title.as_ptr(),
                            WS_POPUP | WS_VISIBLE,
                            mon_rect[0],
                            mon_rect[1],
                            mw,
                            mh,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            hinstance,
                            std::ptr::null_mut(),
                        );
                        (h, mw as u32, mh as u32, mon_rect)
                    } else {
                        let mut frame = [0i32; 4];
                        AdjustWindowRectEx(&mut frame, WS_OVERLAPPEDWINDOW, 0, 0);
                        let pad_w = (frame[2] - frame[0]).max(0) as u32;
                        let pad_h = (frame[3] - frame[1]).max(0) as u32;
                        let work_w = (work_rect[2] - work_rect[0]).max(64) as u32;
                        let work_h = (work_rect[3] - work_rect[1]).max(64) as u32;
                        let max_cw = work_w.saturating_sub(pad_w).max(64);
                        let max_ch = work_h.saturating_sub(pad_h).max(64);
                        let (cw, ch) = fit_window_size(width, height, max_cw, max_ch);
                        let outer_w = (cw + pad_w) as i32;
                        let outer_h = (ch + pad_h) as i32;
                        let wx = work_rect[0] + ((work_w as i32 - outer_w).max(0) / 2);
                        let wy = work_rect[1] + ((work_h as i32 - outer_h).max(0) / 2);
                        let h = CreateWindowExW(
                            0,
                            class_name.as_ptr(),
                            win_title.as_ptr(),
                            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                            wx,
                            wy,
                            outer_w,
                            outer_h,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            hinstance,
                            std::ptr::null_mut(),
                        );
                        let wr = [wx, wy, wx + outer_w, wy + outer_h];
                        (h, cw, ch, wr)
                    };

                    if hwnd.is_null() {
                        let _ = tx.send(None);
                        return;
                    }
                    ShowWindow(hwnd, 5); // SW_SHOW
                    CLOSED.store(false, Ordering::Release);
                    UI_FULLSCREEN.store(borderless, Ordering::Release);
                    *UI_WINDOWED_RECT.lock().unwrap() = win_rect;
                    let mut cr = [0i32; 4];
                    let (client_w, client_h) = if GetClientRect(hwnd, &mut cr) != 0 {
                        ((cr[2] - cr[0]).max(1) as u32, (cr[3] - cr[1]).max(1) as u32)
                    } else {
                        (actual_w, actual_h)
                    };
                    let _ = tx.send(Some((
                        hwnd as usize,
                        hinstance as usize,
                        client_w,
                        client_h,
                        win_rect,
                    )));

                    let mut msg = Msg::default();
                    while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                        TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                }
            })
            .ok()?;

        match rx.recv().ok().flatten() {
            Some((hwnd_addr, hinst_addr, cw, ch, _win_rect)) => Some(Self {
                hinstance: hinst_addr as *mut c_void,
                hwnd: hwnd_addr as *mut c_void,
                width: cw,
                height: ch,
                fullscreen: borderless,
                ui_thread: Some(ui_thread),
            }),
            None => {
                let _ = ui_thread.join();
                None
            }
        }
    }

    #[cfg(target_os = "linux")]
    pub fn create(title: &str, width: u32, height: u32) -> Option<Self> {
        let api = x11::api()?;
        let w = width.max(1);
        let h = height.max(1);
        unsafe {
            let dpy = (api.open_display)(std::ptr::null());
            if dpy.is_null() {
                return None;
            }
            let screen = (api.default_screen)(dpy);
            let root = (api.root_window)(dpy, screen);
            let win = (api.create_simple_window)(dpy, root, 0, 0, w, h, 0, 0, 0);
            if win == 0 {
                (api.close_display)(dpy);
                return None;
            }
            let clean_title: String = title.chars().filter(|&c| c != '\0').collect();
            if let Ok(c_title) = std::ffi::CString::new(clean_title) {
                (api.store_name)(dpy, win, c_title.as_ptr());
            }
            let mut wm_delete = (api.intern_atom)(dpy, c"WM_DELETE_WINDOW".as_ptr(), 0);
            if wm_delete != 0 {
                (api.set_wm_protocols)(dpy, win, &mut wm_delete, 1);
            }
            // StructureNotifyMask (1 << 17)
            (api.select_input)(dpy, win, 1 << 17);
            (api.map_window)(dpy, win);
            (api.flush)(dpy);
            Some(Self {
                hinstance: dpy,
                hwnd: win as usize as *mut c_void,
                width: w,
                height: h,
                fullscreen: false,
                x11_wm_delete: wm_delete as u64,
                x11_closed: false,
            })
        }
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    pub fn create(_title: &str, _width: u32, _height: u32) -> Option<Self> {
        None
    }

    /// Returns the platform Vulkan surface handle for this window.
    pub fn surface_handle(&self) -> crate::swapchain::SurfaceHandle {
        #[cfg(target_os = "linux")]
        {
            crate::swapchain::SurfaceHandle::Xlib {
                dpy: self.hinstance,
                window: self.hwnd as usize as u64,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            crate::swapchain::SurfaceHandle::Win32 {
                hinstance: self.hinstance,
                hwnd: self.hwnd,
            }
        }
    }

    /// Handles pending messages (and Alt+Enter). `false` once the window
    /// has been closed.
    pub fn pump_messages(&mut self) -> bool {
        #[cfg(windows)]
        {
            self.fullscreen = UI_FULLSCREEN.load(Ordering::Acquire);
        }
        #[cfg(target_os = "linux")]
        if !self.hinstance.is_null()
            && let Some(api) = x11::api()
        {
            const DESTROY_NOTIFY: i32 = 17;
            const CLIENT_MESSAGE: i32 = 33;
            let mut ev = [0u64; 24];
            unsafe {
                while (api.pending)(self.hinstance) > 0 {
                    (api.next_event)(self.hinstance, ev.as_mut_ptr().cast());
                    let ty = ev[0] as i32;
                    if ty == DESTROY_NOTIFY
                        || (ty == CLIENT_MESSAGE
                            && self.x11_wm_delete != 0
                            && ev[7] == self.x11_wm_delete)
                    {
                        self.x11_closed = true;
                    }
                }
            }
        }
        let (w, h) = self.client_size();
        self.width = w;
        self.height = h;
        #[cfg(target_os = "linux")]
        {
            !self.x11_closed
        }
        #[cfg(not(target_os = "linux"))]
        {
            !CLOSED.load(Ordering::Acquire)
        }
    }

    /// The client area in pixels.
    pub fn client_size(&self) -> (u32, u32) {
        #[cfg(windows)]
        unsafe {
            let prev = SetThreadDpiAwarenessContext(DPI_AWARENESS_PER_MONITOR_V2);
            let mut r = [0i32; 4];
            let ok = GetClientRect(self.hwnd, &mut r) != 0;
            if prev != 0 {
                SetThreadDpiAwarenessContext(prev);
            }
            if ok {
                return ((r[2] - r[0]).max(0) as u32, (r[3] - r[1]).max(0) as u32);
            }
        }
        #[cfg(target_os = "linux")]
        if !self.hinstance.is_null()
            && !self.hwnd.is_null()
            && let Some(api) = x11::api()
        {
            let mut root = 0;
            let (mut x, mut y) = (0, 0);
            let (mut w, mut h, mut border, mut depth) = (0, 0, 0, 0);
            let ok = unsafe {
                (api.get_geometry)(
                    self.hinstance,
                    self.hwnd as usize as std::ffi::c_ulong,
                    &mut root,
                    &mut x,
                    &mut y,
                    &mut w,
                    &mut h,
                    &mut border,
                    &mut depth,
                )
            };
            if ok != 0 && w > 0 && h > 0 {
                return (w, h);
            }
        }
        (self.width, self.height)
    }

    /// Sizes the window so its client area is `width`×`height` (windowed only).
    pub fn set_client_size(&mut self, width: u32, height: u32) {
        if self.fullscreen {
            return;
        }
        #[cfg(windows)]
        unsafe {
            let prev = SetThreadDpiAwarenessContext(DPI_AWARENESS_PER_MONITOR_V2);
            let mut r = [0, 0, width as i32, height as i32];
            AdjustWindowRectEx(&mut r, WS_OVERLAPPEDWINDOW, 0, 0);
            SetWindowPos(
                self.hwnd,
                std::ptr::null_mut(),
                0,
                0,
                r[2] - r[0],
                r[3] - r[1],
                SWP_NOZORDER | SWP_NOMOVE,
            );
            if prev != 0 {
                SetThreadDpiAwarenessContext(prev);
            }
        }
        self.width = width;
        self.height = height;
    }

    /// Borderless fullscreen over the window's monitor, or back to the
    /// windowed rect.
    pub fn set_fullscreen(&mut self, on: bool) {
        if on == self.fullscreen {
            return;
        }
        #[cfg(windows)]
        if !self.hwnd.is_null() {
            unsafe { PostMessageW(self.hwnd, WM_APP_TOGGLE_FULLSCREEN, on as usize, 1) };
        }
        self.fullscreen = on;
    }

    /// Whether the window has been closed.
    pub fn closed() -> bool {
        CLOSED.load(Ordering::Acquire)
    }
}

impl Drop for Win32Window {
    fn drop(&mut self) {
        #[cfg(windows)]
        if !self.hwnd.is_null() {
            unsafe {
                PostMessageW(self.hwnd, WM_APP_DESTROY, 0, 0);
            }
        }
        #[cfg(windows)]
        if let Some(handle) = self.ui_thread.take() {
            let _ = handle.join();
        }
        #[cfg(target_os = "linux")]
        if !self.hinstance.is_null()
            && let Some(api) = x11::api()
        {
            unsafe {
                if !self.hwnd.is_null() {
                    (api.destroy_window)(self.hinstance, self.hwnd as usize as std::ffi::c_ulong);
                }
                (api.close_display)(self.hinstance);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fit_window_size;

    #[test]
    fn fit_window_size_scales_down_4k_into_1080p_work_area() {
        let (w, h) = fit_window_size(3840, 2160, 1904, 993);
        assert!(w <= 1904 && h <= 993);
        assert_eq!((w, h), (1765, 993));
    }

    #[test]
    fn fit_window_size_keeps_smaller_dimensions() {
        assert_eq!(fit_window_size(1280, 720, 1920, 1080), (1280, 720));
        assert_eq!(fit_window_size(1920, 1080, 1920, 1080), (1920, 1080));
    }
}
