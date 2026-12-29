//! Native Linux Wayland WSI client (`dlopen("libwayland-client.so.0")`),
//! Gamescope HDR10 auto-detection, and `STRATA_WINDOW_SYSTEM` selection.

use std::ffi::{CStr, c_char, c_void};

use ash::vk;

/// Window system preference (`STRATA_WINDOW_SYSTEM`: `auto` | `wayland` | `x11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WindowSystem {
    #[default]
    Auto,
    Wayland,
    X11,
}

impl WindowSystem {
    pub fn from_env() -> Self {
        Self::parse(crate::envx::var("STRATA_WINDOW_SYSTEM").ok().as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("wayland" | "wl") => Self::Wayland,
            Some("x11" | "xlib" | "xcb") => Self::X11,
            _ => Self::Auto,
        }
    }
}

/// Resolves the concrete Linux window system.
/// Under Gamescope (`GAMESCOPE_WAYLAND_DISPLAY`), `Auto` chooses `X11` so
/// Gamescope's WSI layer exposes HDR10 surfaces reliably.
pub fn resolve_window_system(
    policy: WindowSystem,
    wayland_display: Option<&str>,
    gamescope_display: Option<&str>,
) -> WindowSystem {
    match policy {
        WindowSystem::Wayland => WindowSystem::Wayland,
        WindowSystem::X11 => WindowSystem::X11,
        WindowSystem::Auto => {
            if gamescope_display.is_some_and(|s| !s.trim().is_empty()) {
                WindowSystem::X11
            } else if wayland_display.is_some_and(|s| !s.trim().is_empty()) {
                WindowSystem::Wayland
            } else {
                WindowSystem::X11
            }
        }
    }
}

/// ST 2086 HDR10 display luminance metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdrLuminanceInfo {
    pub hdr10_supported: bool,
    pub min_luminance_nits: f32,
    pub max_luminance_nits: f32,
    pub max_cll_nits: f32,
    pub max_fall_nits: f32,
}

impl Default for HdrLuminanceInfo {
    fn default() -> Self {
        Self {
            hdr10_supported: false,
            min_luminance_nits: 0.05,
            max_luminance_nits: 250.0,
            max_cll_nits: 250.0,
            max_fall_nits: 200.0,
        }
    }
}

/// Returns true if `formats` includes a 10-bit `HDR10_ST2084_EXT` surface format.
pub fn supports_hdr10_surface_format(formats: &[vk::SurfaceFormatKHR]) -> bool {
    formats.iter().any(|f| {
        f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
            && matches!(
                f.format,
                vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32
            )
    })
}

/// Dynamically loaded `libwayland-client.so.0` connection on an isolated event queue.
pub struct WaylandClient {
    #[cfg(target_os = "linux")]
    display: *mut c_void,
    #[cfg(target_os = "linux")]
    queue: *mut c_void,
    #[cfg(target_os = "linux")]
    dispatch_pending: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    #[cfg(target_os = "linux")]
    disconnect: unsafe extern "C" fn(*mut c_void),
}

// SAFETY: Access to the Wayland display/queue is owned by `WaylandClient`.
unsafe impl Send for WaylandClient {}

impl WaylandClient {
    /// Connects to the active Wayland compositor via `dlopen("libwayland-client.so.0")`.
    pub fn connect() -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            const RTLD_NOW: i32 = 2;
            unsafe extern "C" {
                fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
                fn dlsym(handle: *mut c_void, sym: *const c_char) -> *mut c_void;
            }
            let lib = unsafe { dlopen(c"libwayland-client.so.0".as_ptr(), RTLD_NOW) };
            if lib.is_null() {
                return None;
            }
            let load = |name: &CStr| -> Option<*mut c_void> {
                let p = unsafe { dlsym(lib, name.as_ptr()) };
                (!p.is_null()).then_some(p)
            };
            let wl_connect: unsafe extern "C" fn(*const c_char) -> *mut c_void =
                unsafe { std::mem::transmute(load(c"wl_display_connect")?) };
            let wl_create_queue: unsafe extern "C" fn(*mut c_void) -> *mut c_void =
                unsafe { std::mem::transmute(load(c"wl_display_create_queue")?) };
            let dispatch_pending: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32 =
                unsafe { std::mem::transmute(load(c"wl_display_dispatch_queue_pending")?) };
            let disconnect: unsafe extern "C" fn(*mut c_void) =
                unsafe { std::mem::transmute(load(c"wl_display_disconnect")?) };
            let display = unsafe { wl_connect(std::ptr::null()) };
            if display.is_null() {
                return None;
            }
            let queue = unsafe { wl_create_queue(display) };
            Some(Self {
                display,
                queue,
                dispatch_pending,
                disconnect,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (
                CStr::from_bytes_with_nul,
                std::ptr::null::<c_char>(),
                std::ptr::null::<c_void>(),
            );
            None
        }
    }

    /// Dispatches pending events on the isolated Wayland queue.
    pub fn dispatch_pending(&self) -> i32 {
        #[cfg(target_os = "linux")]
        {
            if self.display.is_null() || self.queue.is_null() {
                return 0;
            }
            unsafe { (self.dispatch_pending)(self.display, self.queue) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }
}

impl Drop for WaylandClient {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.display.is_null() {
            unsafe { (self.disconnect)(self.display) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_system_and_hdr10_detection() {
        assert_eq!(WindowSystem::parse(None), WindowSystem::Auto);
        assert_eq!(WindowSystem::parse(Some("wayland")), WindowSystem::Wayland);
        assert_eq!(WindowSystem::parse(Some("X11")), WindowSystem::X11);

        assert_eq!(
            resolve_window_system(WindowSystem::Auto, Some("wayland-0"), None),
            WindowSystem::Wayland
        );
        assert_eq!(
            resolve_window_system(WindowSystem::Auto, Some("wayland-0"), Some("gamescope-0")),
            WindowSystem::X11
        );
        assert_eq!(
            resolve_window_system(WindowSystem::Auto, None, None),
            WindowSystem::X11
        );

        let sdr = [vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }];
        assert!(!supports_hdr10_surface_format(&sdr));

        let hdr = [vk::SurfaceFormatKHR {
            format: vk::Format::A2B10G10R10_UNORM_PACK32,
            color_space: vk::ColorSpaceKHR::HDR10_ST2084_EXT,
        }];
        assert!(supports_hdr10_surface_format(&hdr));
    }
}
