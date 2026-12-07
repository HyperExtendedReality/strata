//! The title's windows, as XSEmu (`kernel/src/windowing.rs`) and xcl
//! (`hle/user.rs`) keep them. A console title makes a window
//! (`RegisterClassExA`, `CreateWindowExA`, `ShowWindow`) and pumps its
//! messages, but on a console that window is the screen: nothing moves,
//! sizes or focuses it, and its client area is the output's 1920x1080.
//!
//! When Strata shows the title's frames in a window of its own
//! (`strata-cli run --window`), every top-level window the title makes is
//! virtualised:
//!
//! - It is a real host window, made on the title's thread so its messages
//!   pump, but never shown: no frame, off the taskbar and Alt+Tab, never
//!   activated, at the output's size, so its client area is the screen's.
//! - `ShowWindow`, `SetWindowPos` and `IsWindowVisible` keep a visibility of
//!   Strata's for it, and the title gets `WM_SHOWWINDOW` when it changes.
//!   Moving, sizing, raising and focusing it change nothing.
//!
//! Without a Strata window the title's window is the process's only one
//! (and input sampling needs it in front), so it passes to the host as it
//! is. A child or message-only window always does.

use std::sync::Mutex;

/// Default console output size; prefer [`active_output`] at runtime.
pub const OUTPUT: (i32, i32) = (1920, 1080);

/// Active virtual screen dimensions from the configured console profile
/// (honoring `output_override` when set), matching `d3d12_abi::dxgi`.
pub fn active_output() -> (i32, i32) {
    let cfg = crate::config::runtime();
    let (w, h) = cfg
        .output_override
        .unwrap_or((cfg.console.output_width, cfg.console.output_height));
    (w.max(1) as i32, h.max(1) as i32)
}

pub const WS_POPUP: u32 = 0x8000_0000;
pub const WS_CHILD: u32 = 0x4000_0000;
pub const WS_MINIMIZE: u32 = 0x2000_0000;
pub const WS_VISIBLE: u32 = 0x1000_0000;
pub const WS_MAXIMIZE: u32 = 0x0100_0000;
/// Caption, border, sizing frame, system menu and its boxes.
pub const WS_FRAME: u32 = 0x00c0_0000 | 0x0004_0000 | 0x0008_0000 | 0x0002_0000 | 0x0001_0000;
pub const WS_EX_DLGMODALFRAME: u32 = 0x0000_0001;
pub const WS_EX_TOPMOST: u32 = 0x0000_0008;
pub const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
pub const WS_EX_WINDOWEDGE: u32 = 0x0000_0100;
pub const WS_EX_CLIENTEDGE: u32 = 0x0000_0200;
pub const WS_EX_STATICEDGE: u32 = 0x0002_0000;
pub const WS_EX_APPWINDOW: u32 = 0x0004_0000;
pub const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
/// The parent that makes a message-only window.
pub const HWND_MESSAGE: isize = -3;
pub const SWP_NOSIZE: u32 = 0x0001;
pub const SWP_NOMOVE: u32 = 0x0002;
pub const SWP_NOZORDER: u32 = 0x0004;
pub const SWP_NOACTIVATE: u32 = 0x0010;
pub const SWP_SHOWWINDOW: u32 = 0x0040;
pub const SWP_HIDEWINDOW: u32 = 0x0080;
pub const SWP_NOOWNERZORDER: u32 = 0x0200;
pub const SW_HIDE: i32 = 0;

/// Whether a window made with `style` under `parent` (0 for none) is
/// top-level: not a child, not message-only. An owned window is top-level.
pub fn is_top_level(style: u32, parent: isize) -> bool {
    style & WS_CHILD == 0 && parent != HWND_MESSAGE
}

/// A virtualised window's style: no frame, never visible, minimized or maximized.
pub fn hidden_style(style: u32) -> u32 {
    (style & !(WS_FRAME | WS_VISIBLE | WS_MINIMIZE | WS_MAXIMIZE)) | WS_POPUP
}

/// A virtualised window's extended style: no edges, never topmost, on the
/// taskbar or activated.
pub fn hidden_ex_style(ex_style: u32) -> u32 {
    (ex_style
        & !(WS_EX_DLGMODALFRAME
            | WS_EX_WINDOWEDGE
            | WS_EX_CLIENTEDGE
            | WS_EX_STATICEDGE
            | WS_EX_TOPMOST
            | WS_EX_APPWINDOW))
        | WS_EX_TOOLWINDOW
        | WS_EX_NOACTIVATE
}

/// `SetWindowPos` on a virtualised window: the flags the host gets (the
/// window stays where, as big and as hidden as it is), and the visibility
/// asked for.
pub fn kept_in_place(flags: u32) -> (u32, Option<bool>) {
    let show = if flags & SWP_HIDEWINDOW != 0 {
        Some(false)
    } else if flags & SWP_SHOWWINDOW != 0 {
        Some(true)
    } else {
        None
    };
    let flags = (flags & !(SWP_SHOWWINDOW | SWP_HIDEWINDOW))
        | SWP_NOSIZE
        | SWP_NOMOVE
        | SWP_NOZORDER
        | SWP_NOACTIVATE
        | SWP_NOOWNERZORDER;
    (flags, show)
}

/// Whether `ShowWindow(command)` leaves a window visible: all but `SW_HIDE` do.
pub fn shows(command: i32) -> bool {
    command != SW_HIDE
}

/// The title's virtualised windows by handle, with the visibility kept for each.
#[derive(Debug, Default)]
pub struct Windows {
    windows: Vec<(isize, bool)>,
}

impl Windows {
    pub const fn new() -> Self {
        Self {
            windows: Vec::new(),
        }
    }

    pub fn add(&mut self, hwnd: isize) {
        self.remove(hwnd);
        self.windows.push((hwnd, false));
    }

    pub fn remove(&mut self, hwnd: isize) {
        self.windows.retain(|&(h, _)| h != hwnd);
    }

    pub fn contains(&self, hwnd: isize) -> bool {
        self.windows.iter().any(|&(h, _)| h == hwnd)
    }

    /// The visibility kept for `hwnd`; `None` for a window that isn't the title's.
    pub fn visible(&self, hwnd: isize) -> Option<bool> {
        self.windows
            .iter()
            .find(|&&(h, _)| h == hwnd)
            .map(|&(_, v)| v)
    }

    /// Sets the visibility kept for `hwnd` and returns what it was.
    pub fn set_visible(&mut self, hwnd: isize, visible: bool) -> Option<bool> {
        let entry = self.windows.iter_mut().find(|(h, _)| *h == hwnd)?;
        Some(std::mem::replace(&mut entry.1, visible))
    }
}

static WINDOWS: Mutex<Windows> = Mutex::new(Windows::new());

fn windows() -> std::sync::MutexGuard<'static, Windows> {
    WINDOWS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the title's top-level windows are virtualised: Strata shows the
/// frames in its own window.
fn virtualising() -> bool {
    crate::thunks::window_enabled()
}

/// The replacement for a user32 function the title imports (from `user32`
/// or a console `ext-ms-win-*ntuser*` API set), if there is one.
pub fn resolve(dll: &str, func: &str) -> Option<usize> {
    let dll = dll.to_ascii_lowercase();
    let family = dll == "user32.dll" || dll.starts_with("ext-ms-win-") && dll.contains("ntuser");
    if !family {
        return None;
    }
    #[cfg(windows)]
    {
        host::resolve(func)
    }
    #[cfg(not(windows))]
    {
        let _ = func;
        None
    }
}

#[cfg(windows)]
mod host {
    use std::ffi::c_void;

    use super::*;

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    const WM_SHOWWINDOW: u32 = 0x0018;
    const WM_ACTIVATEAPP: u32 = 0x001c;

    #[link(name = "user32")]
    unsafe extern "system" {
        #[link_name = "CreateWindowExA"]
        fn host_create_window_ex_a(
            ex: u32,
            class: *const u8,
            name: *const u8,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: isize,
            menu: isize,
            instance: isize,
            param: *const c_void,
        ) -> isize;
        #[link_name = "CreateWindowExW"]
        fn host_create_window_ex_w(
            ex: u32,
            class: *const u16,
            name: *const u16,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: isize,
            menu: isize,
            instance: isize,
            param: *const c_void,
        ) -> isize;
        #[link_name = "ShowWindow"]
        fn host_show_window(h: isize, command: i32) -> i32;
        #[link_name = "ShowWindowAsync"]
        fn host_show_window_async(h: isize, command: i32) -> i32;
        #[link_name = "SetWindowPos"]
        fn host_set_window_pos(
            h: isize,
            after: isize,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            flags: u32,
        ) -> i32;
        #[link_name = "MoveWindow"]
        fn host_move_window(h: isize, x: i32, y: i32, w: i32, height: i32, repaint: i32) -> i32;
        #[link_name = "IsWindowVisible"]
        fn host_is_window_visible(h: isize) -> i32;
        #[link_name = "GetClientRect"]
        fn host_get_client_rect(h: isize, rect: *mut Rect) -> i32;
        #[link_name = "DestroyWindow"]
        fn host_destroy_window(h: isize) -> i32;
        #[link_name = "SetForegroundWindow"]
        fn host_set_foreground_window(h: isize) -> i32;
        #[link_name = "BringWindowToTop"]
        fn host_bring_window_to_top(h: isize) -> i32;
        #[link_name = "IsWindow"]
        fn host_is_window(h: isize) -> i32;
        fn SendMessageW(h: isize, msg: u32, w: usize, l: isize) -> isize;
        fn SendNotifyMessageW(h: isize, msg: u32, w: usize, l: isize) -> i32;
    }

    pub(super) fn resolve(func: &str) -> Option<usize> {
        Some(match func {
            "CreateWindowExA" => create_window_ex_a as *const () as usize,
            "CreateWindowExW" => create_window_ex_w as *const () as usize,
            "ShowWindow" => show_window as *const () as usize,
            "ShowWindowAsync" => show_window_async as *const () as usize,
            "SetWindowPos" => set_window_pos as *const () as usize,
            "MoveWindow" => move_window as *const () as usize,
            "IsWindowVisible" => is_window_visible as *const () as usize,
            "GetClientRect" => get_client_rect as *const () as usize,
            "GetWindowRect" => get_window_rect as *const () as usize,
            "DestroyWindow" => destroy_window as *const () as usize,
            "SetForegroundWindow" => set_foreground_window as *const () as usize,
            "BringWindowToTop" => bring_window_to_top as *const () as usize,
            _ => return None,
        })
    }

    /// Whether `h` is one of the title's virtualised windows, still alive.
    fn known(h: isize) -> bool {
        if h == 0 || !windows().contains(h) {
            return false;
        }
        // SAFETY: a query of any window handle.
        if unsafe { host_is_window(h) } != 0 {
            return true;
        }
        windows().remove(h);
        false
    }

    /// Sets the visibility kept for the title's window; the title hears of a
    /// change as it would (`WM_SHOWWINDOW`, and `WM_ACTIVATEAPP` when shown).
    fn show(h: isize, visible: bool, wait: bool) -> Option<bool> {
        if !known(h) {
            return None;
        }
        let was = windows().set_visible(h, visible)?;
        if was != visible {
            let mut messages = vec![(WM_SHOWWINDOW, usize::from(visible))];
            if visible {
                messages.push((WM_ACTIVATEAPP, 1));
            }
            for (msg, w) in messages {
                // SAFETY: messages to the title's own window.
                unsafe {
                    if wait {
                        SendMessageW(h, msg, w, 0);
                    } else {
                        SendNotifyMessageW(h, msg, w, 0);
                    }
                }
            }
        }
        Some(was)
    }

    /// Makes the window: hidden at the output's size when it is top-level
    /// and Strata has a window of its own, else as the title asked.
    fn create(
        style: u32,
        parent: isize,
        ex_style: u32,
        place: (i32, i32, i32, i32),
        make: impl FnOnce(u32, u32, (i32, i32, i32, i32)) -> isize,
    ) -> isize {
        if !virtualising() || !is_top_level(style, parent) {
            return make(ex_style, style, place);
        }
        // Made hidden, so a show from `WM_CREATE` (before the handle is
        // known here) reaches the host and is undone by the style only
        // until the visibility below is recorded.
        let (out_w, out_h) = active_output();
        let h = make(
            hidden_ex_style(ex_style),
            hidden_style(style),
            (0, 0, out_w, out_h),
        );
        if h != 0 {
            windows().add(h);
            crate::crash::log_line(&format!(
                "title window {h:#x} is the console's screen ({out_w}x{out_h}, hidden; frames show in Strata's window)"
            ));
            if style & WS_VISIBLE != 0 {
                show(h, true, true);
            }
        }
        h
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "system" fn create_window_ex_a(
        ex_style: u32,
        class: *const u8,
        name: *const u8,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        parent: isize,
        menu: isize,
        instance: isize,
        param: *const c_void,
    ) -> isize {
        create(
            style,
            parent,
            ex_style,
            (x, y, width, height),
            |ex, st, (x, y, w, h)| {
                // SAFETY: the title's arguments, with its window's styles and place replaced.
                unsafe {
                    host_create_window_ex_a(
                        ex, class, name, st, x, y, w, h, parent, menu, instance, param,
                    )
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "system" fn create_window_ex_w(
        ex_style: u32,
        class: *const u16,
        name: *const u16,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        parent: isize,
        menu: isize,
        instance: isize,
        param: *const c_void,
    ) -> isize {
        create(
            style,
            parent,
            ex_style,
            (x, y, width, height),
            |ex, st, (x, y, w, h)| {
                // SAFETY: the title's arguments, with its window's styles and place replaced.
                unsafe {
                    host_create_window_ex_w(
                        ex, class, name, st, x, y, w, h, parent, menu, instance, param,
                    )
                }
            },
        )
    }

    /// `ShowWindow`: for the title's window, whether it was visible before.
    unsafe extern "system" fn show_window(h: isize, command: i32) -> i32 {
        match show(h, shows(command), true) {
            Some(was) => i32::from(was),
            // SAFETY: the title's arguments, for a window that isn't virtualised.
            None => unsafe { host_show_window(h, command) },
        }
    }

    unsafe extern "system" fn show_window_async(h: isize, command: i32) -> i32 {
        match show(h, shows(command), false) {
            Some(_) => 1,
            // SAFETY: as `show_window`.
            None => unsafe { host_show_window_async(h, command) },
        }
    }

    unsafe extern "system" fn set_window_pos(
        h: isize,
        after: isize,
        x: i32,
        y: i32,
        cx: i32,
        cy: i32,
        flags: u32,
    ) -> i32 {
        if !known(h) {
            // SAFETY: the title's arguments, for a window that isn't virtualised.
            return unsafe { host_set_window_pos(h, after, x, y, cx, cy, flags) };
        }
        let (kept, visible) = kept_in_place(flags);
        if let Some(v) = visible {
            show(h, v, true);
        }
        // SAFETY: the title's window, left where it is (a frame change or redraw still happens).
        unsafe { host_set_window_pos(h, 0, 0, 0, 0, 0, kept) }
    }

    unsafe extern "system" fn move_window(
        h: isize,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        repaint: i32,
    ) -> i32 {
        if known(h) {
            return 1;
        }
        // SAFETY: the title's arguments, for a window that isn't virtualised.
        unsafe { host_move_window(h, x, y, width, height, repaint) }
    }

    unsafe extern "system" fn is_window_visible(h: isize) -> i32 {
        if known(h) {
            return i32::from(windows().visible(h).unwrap_or(false));
        }
        // SAFETY: a query of any window.
        unsafe { host_is_window_visible(h) }
    }

    /// The screen's rectangle, for both the client area and the window.
    fn screen(rect: *mut Rect) -> i32 {
        if rect.is_null() {
            return 0;
        }
        let (out_w, out_h) = active_output();
        // SAFETY: the title's out pointer.
        unsafe {
            rect.write(Rect {
                left: 0,
                top: 0,
                right: out_w,
                bottom: out_h,
            })
        };
        1
    }

    unsafe extern "system" fn get_client_rect(h: isize, rect: *mut Rect) -> i32 {
        if known(h) {
            return screen(rect);
        }
        // SAFETY: the title's arguments.
        unsafe { host_get_client_rect(h, rect) }
    }

    unsafe extern "system" fn get_window_rect(h: isize, rect: *mut Rect) -> i32 {
        if known(h) {
            return screen(rect);
        }
        // (Looked up, not linked: `input.rs` declares it with its own rectangle type.)
        let real = crate::loader::host_export("user32.dll", "GetWindowRect");
        if real == 0 {
            return 0;
        }
        // SAFETY: user32's `GetWindowRect(HWND, RECT*)`, with the title's arguments.
        unsafe {
            std::mem::transmute::<usize, unsafe extern "system" fn(isize, *mut Rect) -> i32>(real)(
                h, rect,
            )
        }
    }

    unsafe extern "system" fn destroy_window(h: isize) -> i32 {
        // SAFETY: the title's argument.
        let done = unsafe { host_destroy_window(h) };
        if done != 0 {
            windows().remove(h);
        }
        done
    }

    /// Raising or focusing the title's window changes nothing, as on a console.
    unsafe extern "system" fn set_foreground_window(h: isize) -> i32 {
        if known(h) {
            return 1;
        }
        // SAFETY: the title's argument.
        unsafe { host_set_foreground_window(h) }
    }

    unsafe extern "system" fn bring_window_to_top(h: isize) -> i32 {
        if known(h) {
            return 1;
        }
        // SAFETY: the title's argument.
        unsafe { host_bring_window_to_top(h) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_titles_overlapped_window_becomes_a_hidden_frameless_popup() {
        // The title's own call: WS_OVERLAPPEDWINDOW, no extended style.
        let style = hidden_style(0x00cf_0000 | WS_VISIBLE);
        assert_eq!(style & (WS_FRAME | WS_VISIBLE), 0);
        assert_ne!(style & WS_POPUP, 0);
        let ex = hidden_ex_style(WS_EX_APPWINDOW | WS_EX_CLIENTEDGE);
        assert_eq!(ex, WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE);
        assert!(is_top_level(0x00cf_0000, 0));
        assert!(!is_top_level(WS_CHILD, 0x1234));
        assert!(!is_top_level(0, HWND_MESSAGE));
    }

    #[test]
    fn moves_keep_the_window_in_place_and_track_visibility() {
        let (flags, shown) = kept_in_place(SWP_SHOWWINDOW);
        assert_eq!(shown, Some(true));
        assert_eq!(flags & SWP_SHOWWINDOW, 0);
        assert_eq!(
            flags & (SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE),
            SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE
        );
        assert_eq!(kept_in_place(SWP_HIDEWINDOW).1, Some(false));
        assert_eq!(kept_in_place(0).1, None);
        assert!(shows(5) && !shows(SW_HIDE));

        let mut w = Windows::new();
        w.add(7);
        assert_eq!(w.visible(7), Some(false));
        assert_eq!(w.set_visible(7, true), Some(false));
        assert_eq!(w.visible(7), Some(true));
        w.remove(7);
        assert_eq!(w.visible(7), None);
    }

    #[test]
    fn only_user32_families_are_taken_over() {
        assert!(resolve("kernel32.dll", "CreateWindowExA").is_none());
        #[cfg(windows)]
        {
            assert!(
                resolve(
                    "ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll",
                    "CreateWindowExA"
                )
                .is_some()
            );
            assert!(resolve("ext-ms-win-rtcore-ntuser-window-l1-1-0.dll", "ShowWindow").is_some());
            assert!(resolve("USER32.dll", "GetClientRect").is_some());
            assert!(resolve("user32.dll", "DefWindowProcA").is_none());
        }
    }

    #[test]
    fn active_output_matches_runtime_console_profile() {
        let cfg = crate::config::runtime();
        let (exp_w, exp_h) = cfg
            .output_override
            .unwrap_or((cfg.console.output_width, cfg.console.output_height));
        assert_eq!(active_output(), (exp_w.max(1) as i32, exp_h.max(1) as i32));
    }
}
