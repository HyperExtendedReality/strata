//! Cross-platform No-API Vulkan swapchain presenter (`VK_KHR_win32_surface`,
//! `VK_KHR_xlib_surface`, `VK_KHR_xcb_surface`, `VK_KHR_wayland_surface`) +
//! `VK_KHR_swapchain` + `VK_KHR_dynamic_rendering`.
//!
//! Presents console backbuffers directly to a desktop window (Windows HWND or
//! Linux X11/Wayland surface) using Strata's Slang vertex-less
//! `present_blit.slang` shader (0 `VkRenderPass`, 0 `VkFramebuffer`, 0 vertex buffers).

use std::ffi::{CStr, c_void};

use ash::vk;

use crate::async_submit::OverlappedSubmitConfig;
use crate::context::GpuError;
use crate::present::{
    FlipModelPresentMode, FramePacingClock, IdleScreenshotCapture, PresentColorSpace,
};
use crate::streamline::{FgSnapshotRing, LowLatencyController, LowLatencyMarker};

/// Platform-native window surface handle for Vulkan WSI creation.
#[derive(Debug, Clone, Copy)]
pub enum SurfaceHandle {
    /// Windows Win32 (`VK_KHR_win32_surface`).
    Win32 {
        hinstance: *const c_void,
        hwnd: *const c_void,
    },
    /// Linux X11 Xlib (`VK_KHR_xlib_surface`).
    Xlib { dpy: *mut c_void, window: u64 },
    /// Linux X11 XCB (`VK_KHR_xcb_surface`).
    Xcb {
        connection: *mut c_void,
        window: u32,
    },
    /// Linux Wayland (`VK_KHR_wayland_surface`).
    Wayland {
        display: *mut c_void,
        surface: *mut c_void,
    },
}

impl SurfaceHandle {
    /// Instance extensions required to create a `VkSurfaceKHR` for this handle.
    pub fn required_instance_extensions(&self) -> [&'static CStr; 2] {
        let wsi = match self {
            Self::Win32 { .. } => ash::khr::win32_surface::NAME,
            Self::Xlib { .. } => ash::khr::xlib_surface::NAME,
            Self::Xcb { .. } => ash::khr::xcb_surface::NAME,
            Self::Wayland { .. } => ash::khr::wayland_surface::NAME,
        };
        [ash::khr::surface::NAME, wsi]
    }
}

/// Choose the best swapchain `(VkFormat, VkColorSpaceKHR, PresentColorSpace)`
/// supporting Flip-Model HDR10 (`A2B10G10R10_UNORM_PACK32` + `HDR10_ST2084_EXT`)
/// or scRGB (`R16G16B16A16_SFLOAT` + `EXTENDED_SRGB_LINEAR_EXT`) when requested
/// and supported by the surface, falling back to SDR `B8G8R8A8_UNORM`.
pub fn select_surface_format(
    formats: &[vk::SurfaceFormatKHR],
    want_hdr: bool,
) -> (vk::Format, vk::ColorSpaceKHR, PresentColorSpace) {
    if want_hdr {
        if let Some(f) = formats.iter().find(|f| {
            f.format == vk::Format::A2B10G10R10_UNORM_PACK32
                && f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
        }) {
            return (f.format, f.color_space, PresentColorSpace::Hdr10St2084);
        }
        if let Some(f) = formats.iter().find(|f| {
            f.format == vk::Format::R16G16B16A16_SFLOAT
                && f.color_space == vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT
        }) {
            return (f.format, f.color_space, PresentColorSpace::ScRgbLinear);
        }
    }
    if let Some(f) = formats.iter().find(|f| {
        f.format == vk::Format::B8G8R8A8_UNORM && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
    }) {
        return (f.format, f.color_space, PresentColorSpace::SdrSrgb);
    }
    (
        vk::Format::B8G8R8A8_UNORM,
        vk::ColorSpaceKHR::SRGB_NONLINEAR,
        PresentColorSpace::SdrSrgb,
    )
}

/// Negotiated swapchain creation parameters derived from `vk::SurfaceCapabilitiesKHR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NegotiatedSwapchainCaps {
    pub extent: vk::Extent2D,
    pub image_count: u32,
    pub image_usage: vk::ImageUsageFlags,
    pub composite_alpha: vk::CompositeAlphaFlagsKHR,
}

/// Negotiate swapchain extent, image count, usage flags, and composite alpha
/// against the reported Vulkan `SurfaceCapabilitiesKHR`.
///
/// - Clamps variable extents (`current_extent.width == u32::MAX`) to
///   `[min_image_extent, max_image_extent]` and rejects zero-sized extents.
/// - Requires `COLOR_ATTACHMENT` and only enables `TRANSFER_DST`/`TRANSFER_SRC`
///   when reported in `supported_usage_flags`.
/// - Selects the first supported composite alpha mode from
///   `[OPAQUE, PRE_MULTIPLIED, POST_MULTIPLIED, INHERIT]`.
pub fn negotiate_swapchain_capabilities(
    caps: &vk::SurfaceCapabilitiesKHR,
    requested_width: u32,
    requested_height: u32,
) -> Result<NegotiatedSwapchainCaps, GpuError> {
    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        let min_w = caps.min_image_extent.width;
        let max_w = caps.max_image_extent.width.max(min_w);
        let min_h = caps.min_image_extent.height;
        let max_h = caps.max_image_extent.height.max(min_h);
        vk::Extent2D {
            width: requested_width.clamp(min_w, max_w),
            height: requested_height.clamp(min_h, max_h),
        }
    };
    if extent.width == 0 || extent.height == 0 {
        return Err(GpuError::Unsupported("swapchain extent must be non-zero"));
    }

    let desired_images = caps.min_image_count.saturating_add(1);
    let image_count = if caps.max_image_count > 0 {
        desired_images.min(caps.max_image_count)
    } else {
        desired_images.max(3)
    };

    if !caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
    {
        return Err(GpuError::Unsupported(
            "surface does not support COLOR_ATTACHMENT usage",
        ));
    }
    let mut image_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    if caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST)
    {
        image_usage |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    if caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_SRC)
    {
        image_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    }

    let alpha_candidates = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ];
    let composite_alpha = alpha_candidates
        .into_iter()
        .find(|&flag| caps.supported_composite_alpha.contains(flag))
        .ok_or(GpuError::Unsupported(
            "surface reports no supported composite alpha mode",
        ))?;

    Ok(NegotiatedSwapchainCaps {
        extent,
        image_count,
        image_usage,
        composite_alpha,
    })
}

/// Choose a surface format the surface actually reports: HDR10 or scRGB when
/// requested and available, else `B8G8R8A8_UNORM`/sRGB, else the first
/// reported format in the sRGB-nonlinear color space. A single `UNDEFINED`
/// entry (legacy "any format") selects `B8G8R8A8_UNORM`. Fails when the
/// surface reports no usable SDR or HDR format instead of guessing one.
pub fn negotiate_surface_format(
    formats: &[vk::SurfaceFormatKHR],
    want_hdr: bool,
) -> Result<(vk::Format, vk::ColorSpaceKHR, PresentColorSpace), GpuError> {
    if let [only] = formats
        && only.format == vk::Format::UNDEFINED
    {
        return Ok((
            vk::Format::B8G8R8A8_UNORM,
            vk::ColorSpaceKHR::SRGB_NONLINEAR,
            PresentColorSpace::SdrSrgb,
        ));
    }
    let chosen = select_surface_format(formats, want_hdr);
    if formats
        .iter()
        .any(|f| f.format == chosen.0 && f.color_space == chosen.1)
    {
        return Ok(chosen);
    }
    formats
        .iter()
        .find(|f| {
            f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR && f.format != vk::Format::UNDEFINED
        })
        .map(|f| (f.format, f.color_space, PresentColorSpace::SdrSrgb))
        .ok_or(GpuError::Unsupported(
            "surface reports no sRGB-nonlinear or supported HDR format",
        ))
}

/// A created swapchain and the image views over its images.
struct BuiltSwapchain {
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    format: vk::Format,
    color_space: vk::ColorSpaceKHR,
    present_color_space: PresentColorSpace,
    flip_mode: FlipModelPresentMode,
    extent: vk::Extent2D,
}

/// Negotiates and creates a swapchain for `surface`, retiring `old` (which
/// the caller still destroys). Everything created here is destroyed again
/// if a later step fails. `Ok(None)` means the surface is currently
/// zero-sized (minimised) and no swapchain can exist.
unsafe fn build_swapchain(
    surface_loader: &ash::khr::surface::Instance,
    swapchain_loader: &ash::khr::swapchain::Device,
    device: &ash::Device,
    pdev: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    width: u32,
    height: u32,
    old: vk::SwapchainKHR,
) -> Result<Option<BuiltSwapchain>, GpuError> {
    let caps = unsafe { surface_loader.get_physical_device_surface_capabilities(pdev, surface)? };
    if width == 0
        || height == 0
        || caps.current_extent.width == 0
        || caps.current_extent.height == 0
    {
        return Ok(None);
    }
    let negotiated = negotiate_swapchain_capabilities(&caps, width, height)?;
    let present_modes = unsafe {
        surface_loader
            .get_physical_device_surface_present_modes(pdev, surface)
            .unwrap_or_default()
    };
    let want_vsync = crate::envx::var("STRATA_VSYNC")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let flip_mode = FlipModelPresentMode::select(&present_modes, want_vsync);
    let surface_formats =
        unsafe { surface_loader.get_physical_device_surface_formats(pdev, surface)? };
    let (format, color_space, present_color_space) = negotiate_surface_format(
        &surface_formats,
        PresentColorSpace::hdr_requested_from_env(),
    )?;
    let sc_ci = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(negotiated.image_count)
        .image_format(format)
        .image_color_space(color_space)
        .image_extent(negotiated.extent)
        .image_array_layers(1)
        .image_usage(negotiated.image_usage)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(negotiated.composite_alpha)
        .present_mode(flip_mode.to_vk())
        .clipped(true)
        .old_swapchain(old);
    let swapchain = unsafe { swapchain_loader.create_swapchain(&sc_ci, None)? };
    let mut views = Vec::new();
    let result = (|| {
        let images = unsafe { swapchain_loader.get_swapchain_images(swapchain)? };
        for &img in &images {
            let view = unsafe {
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )?
            };
            views.push(view);
        }
        Ok::<_, GpuError>(images)
    })();
    match result {
        Ok(images) => Ok(Some(BuiltSwapchain {
            swapchain,
            images,
            views,
            format,
            color_space,
            present_color_space,
            flip_mode,
            extent: negotiated.extent,
        })),
        Err(error) => {
            unsafe {
                for view in views {
                    device.destroy_image_view(view, None);
                }
                swapchain_loader.destroy_swapchain(swapchain, None);
            }
            Err(error)
        }
    }
}

pub struct SwapchainPresenter {
    surface_loader: ash::khr::surface::Instance,
    swapchain_loader: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    pdev: vk::PhysicalDevice,
    pub format: vk::Format,
    pub color_space: vk::ColorSpaceKHR,
    pub present_color_space: PresentColorSpace,
    pub flip_mode: FlipModelPresentMode,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
    pub clock: FramePacingClock,
    pub screenshot: IdleScreenshotCapture,
    pub low_latency: LowLatencyController,
    pub overlapped: OverlappedSubmitConfig,
    pub fg_snapshots: FgSnapshotRing,
}

impl SwapchainPresenter {
    /// Create a Vulkan swapchain attached to an existing Win32 `(hinstance, hwnd)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn create_win32(
        entry: &ash::Entry,
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
        device: &ash::Device,
        hinstance: *const c_void,
        hwnd: *const c_void,
        width: u32,
        height: u32,
        target_fps: u32,
    ) -> Result<Self, GpuError> {
        unsafe {
            Self::create_for_surface(
                entry,
                instance,
                pdev,
                device,
                SurfaceHandle::Win32 { hinstance, hwnd },
                width,
                height,
                target_fps,
            )
        }
    }

    /// Create a Vulkan swapchain attached to a Win32, Xlib, XCB, or Wayland surface.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn create_for_surface(
        entry: &ash::Entry,
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
        device: &ash::Device,
        handle: SurfaceHandle,
        width: u32,
        height: u32,
        target_fps: u32,
    ) -> Result<Self, GpuError> {
        let surface_loader = ash::khr::surface::Instance::new(entry, instance);
        let swapchain_loader = ash::khr::swapchain::Device::new(instance, device);

        let surface = match handle {
            SurfaceHandle::Win32 { hinstance, hwnd } => {
                let win32_surface = ash::khr::win32_surface::Instance::new(entry, instance);
                let surface_ci = vk::Win32SurfaceCreateInfoKHR::default()
                    .hinstance(hinstance as vk::HINSTANCE)
                    .hwnd(hwnd as vk::HWND);
                unsafe { win32_surface.create_win32_surface(&surface_ci, None)? }
            }
            SurfaceHandle::Xlib { dpy, window } => {
                let xlib_surface = ash::khr::xlib_surface::Instance::new(entry, instance);
                let surface_ci = vk::XlibSurfaceCreateInfoKHR::default()
                    .dpy(dpy.cast())
                    .window(window as vk::Window);
                unsafe { xlib_surface.create_xlib_surface(&surface_ci, None)? }
            }
            SurfaceHandle::Xcb { connection, window } => {
                let xcb_surface = ash::khr::xcb_surface::Instance::new(entry, instance);
                let surface_ci = vk::XcbSurfaceCreateInfoKHR::default()
                    .connection(connection)
                    .window(window);
                unsafe { xcb_surface.create_xcb_surface(&surface_ci, None)? }
            }
            SurfaceHandle::Wayland { display, surface } => {
                let wayland_surface = ash::khr::wayland_surface::Instance::new(entry, instance);
                let surface_ci = vk::WaylandSurfaceCreateInfoKHR::default()
                    .display(display)
                    .surface(surface);
                unsafe { wayland_surface.create_wayland_surface(&surface_ci, None)? }
            }
        };

        let built = unsafe {
            build_swapchain(
                &surface_loader,
                &swapchain_loader,
                device,
                pdev,
                surface,
                width,
                height,
                vk::SwapchainKHR::null(),
            )
        };
        let built = match built {
            Ok(Some(built)) => built,
            Ok(None) => {
                unsafe { surface_loader.destroy_surface(surface, None) };
                return Err(GpuError::Unsupported("swapchain extent must be non-zero"));
            }
            Err(error) => {
                unsafe { surface_loader.destroy_surface(surface, None) };
                return Err(error);
            }
        };
        let image_count = built.images.len();

        Ok(Self {
            surface_loader,
            swapchain_loader,
            surface,
            swapchain: built.swapchain,
            pdev,
            format: built.format,
            color_space: built.color_space,
            present_color_space: built.present_color_space,
            flip_mode: built.flip_mode,
            extent: built.extent,
            images: built.images,
            views: built.views,
            clock: FramePacingClock::new(target_fps),
            screenshot: IdleScreenshotCapture::new(),
            low_latency: LowLatencyController::from_env(),
            overlapped: OverlappedSubmitConfig::default(),
            fg_snapshots: FgSnapshotRing::new(image_count),
        })
    }

    /// Recreates the swapchain for a resized or out-of-date surface.
    ///
    /// `Ok(false)` leaves the current swapchain in place when the window or
    /// surface is zero-sized (minimised). On failure the current swapchain
    /// also stays valid. On success the old swapchain and views are
    /// destroyed: the caller must ensure no submitted work or pending
    /// acquire still uses them (for example by waiting for the device).
    pub unsafe fn recreate(
        &mut self,
        device: &ash::Device,
        width: u32,
        height: u32,
    ) -> Result<bool, GpuError> {
        let built = unsafe {
            build_swapchain(
                &self.surface_loader,
                &self.swapchain_loader,
                device,
                self.pdev,
                self.surface,
                width,
                height,
                self.swapchain,
            )?
        };
        let Some(built) = built else {
            return Ok(false);
        };
        unsafe {
            for view in self.views.drain(..) {
                device.destroy_image_view(view, None);
            }
            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);
        }
        let _ = self.fg_snapshots.clear_all();
        self.fg_snapshots = FgSnapshotRing::new(built.images.len());
        self.swapchain = built.swapchain;
        self.format = built.format;
        self.color_space = built.color_space;
        self.present_color_space = built.present_color_space;
        self.flip_mode = built.flip_mode;
        self.extent = built.extent;
        self.images = built.images;
        self.views = built.views;
        Ok(true)
    }

    /// Acquire the next presentable swapchain image index.
    pub unsafe fn acquire_next_image(
        &self,
        timeout_ns: u64,
        semaphore: vk::Semaphore,
        fence: vk::Fence,
    ) -> Result<(u32, bool), GpuError> {
        let res = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                timeout_ns,
                semaphore,
                fence,
            )?
        };
        Ok(res)
    }

    /// Present `image_index` on `queue`, advancing the `FramePacingClock`,
    /// emitting low-latency present markers, and servicing any armed
    /// zero-cost idle screenshot capture.
    pub unsafe fn present_image(
        &mut self,
        queue: vk::Queue,
        image_index: u32,
        wait_semaphores: &[vk::Semaphore],
    ) -> Result<bool, GpuError> {
        let frame_id = self.clock.presented_frames.wrapping_add(1);
        self.low_latency
            .emit_marker(frame_id, LowLatencyMarker::PresentStart);
        let swapchains = [self.swapchain];
        let indices = [image_index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(wait_semaphores)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let suboptimal = unsafe { self.swapchain_loader.queue_present(queue, &info)? };
        let frame = self.clock.record_present_x();
        self.low_latency
            .emit_marker(frame, LowLatencyMarker::PresentEnd);
        let _ = self
            .fg_snapshots
            .push_and_reclaim(frame, u64::from(image_index));
        if self.screenshot.is_armed() {
            let w = self.extent.width;
            let h = self.extent.height;
            let cs = self.present_color_space;
            self.screenshot.capture_if_armed(w, h, frame, cs, || {
                vec![0u8; (w as usize).saturating_mul(h as usize).saturating_mul(4)]
            });
        }
        Ok(suboptimal)
    }

    pub unsafe fn destroy(self, device: &ash::Device) {
        unsafe {
            for v in self.views {
                device.destroy_image_view(v, None);
            }
            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);
            self.surface_loader.destroy_surface(self.surface, None);
        }
    }

    /// Extract a lightweight handle so `vkQueuePresentKHR` can execute after
    /// releasing the presenter mutex.
    pub fn present_handle(&self) -> PresentHandle {
        PresentHandle {
            swapchain_loader: self.swapchain_loader.clone(),
            swapchain: self.swapchain,
        }
    }
}

/// Extracted swapchain handle used to call `vkQueuePresentKHR` without holding
/// the presenter lock.
#[derive(Clone)]
pub struct PresentHandle {
    swapchain_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
}

impl PresentHandle {
    pub unsafe fn queue_present(
        &self,
        queue: vk::Queue,
        image_index: u32,
        wait_semaphores: &[vk::Semaphore],
    ) -> Result<bool, GpuError> {
        let swapchains = [self.swapchain];
        let indices = [image_index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(wait_semaphores)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let suboptimal = unsafe { self.swapchain_loader.queue_present(queue, &info)? };
        Ok(suboptimal)
    }
}

/// Mutex-guarded presenter that releases its lock *before* blocking in
/// `vkQueuePresentKHR`, preventing submit/command threads from stalling behind
/// VSync or DWM present waits.
pub struct SharedSwapchainPresenter {
    inner: std::sync::Mutex<SwapchainPresenter>,
}

impl SharedSwapchainPresenter {
    pub fn new(presenter: SwapchainPresenter) -> Self {
        Self {
            inner: std::sync::Mutex::new(presenter),
        }
    }

    /// Releases the presenter mutex before calling `vkQueuePresentKHR`, then
    /// briefly re-acquires to advance `FramePacingClock`.
    pub unsafe fn present_unlocked(
        &self,
        queue: vk::Queue,
        image_index: u32,
        wait_semaphores: &[vk::Semaphore],
    ) -> Result<bool, GpuError> {
        let handle = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.present_handle()
        };
        let suboptimal = unsafe { handle.queue_present(queue, image_index, wait_semaphores)? };
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.clock.record_present_x();
        }
        Ok(suboptimal)
    }
}

/// Generic lock-release-before-present helper for testing and non-WSI paths.
pub fn present_with_lock_released<S, H, R>(
    state: &std::sync::Mutex<S>,
    extract: impl FnOnce(&S) -> H,
    present_fn: impl FnOnce(H) -> R,
    on_complete: impl FnOnce(&mut S),
) -> R {
    let handle = {
        let guard = state.lock().unwrap_or_else(|e| e.into_inner());
        extract(&guard)
    };
    let res = present_fn(handle);
    {
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        on_complete(&mut guard);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn releases_presenter_lock_before_swapchain_present() {
        let state = std::sync::Mutex::new(FramePacingClock::new(60));
        let lock_was_free_during_present = present_with_lock_released(
            &state,
            |clock| clock.target_fps,
            |fps| {
                assert_eq!(fps, 60);
                // If the lock were still held, `try_lock()` would fail.
                state.try_lock().is_ok()
            },
            |clock| {
                clock.record_present_x();
            },
        );
        assert!(lock_was_free_during_present);
        assert_eq!(state.lock().unwrap().presented_frames, 1);
    }

    #[test]
    fn surface_handle_selects_platform_wsi_extensions() {
        let win32 = SurfaceHandle::Win32 {
            hinstance: std::ptr::null(),
            hwnd: std::ptr::null(),
        };
        assert_eq!(
            win32.required_instance_extensions(),
            [ash::khr::surface::NAME, ash::khr::win32_surface::NAME]
        );

        let xlib = SurfaceHandle::Xlib {
            dpy: std::ptr::null_mut(),
            window: 1,
        };
        assert_eq!(
            xlib.required_instance_extensions(),
            [ash::khr::surface::NAME, ash::khr::xlib_surface::NAME]
        );

        let xcb = SurfaceHandle::Xcb {
            connection: std::ptr::null_mut(),
            window: 2,
        };
        assert_eq!(
            xcb.required_instance_extensions(),
            [ash::khr::surface::NAME, ash::khr::xcb_surface::NAME]
        );

        let wayland = SurfaceHandle::Wayland {
            display: std::ptr::null_mut(),
            surface: std::ptr::null_mut(),
        };
        assert_eq!(
            wayland.required_instance_extensions(),
            [ash::khr::surface::NAME, ash::khr::wayland_surface::NAME]
        );
    }
}

#[cfg(test)]
mod swapchain_capability_negotiation_tests {
    use super::*;

    #[test]
    fn surface_format_negotiation_uses_only_reported_formats() {
        let f = |format, color_space| vk::SurfaceFormatKHR {
            format,
            color_space,
        };
        let srgb = vk::ColorSpaceKHR::SRGB_NONLINEAR;
        assert!(negotiate_surface_format(&[], false).is_err());
        assert_eq!(
            negotiate_surface_format(&[f(vk::Format::UNDEFINED, srgb)], true)
                .unwrap()
                .0,
            vk::Format::B8G8R8A8_UNORM
        );
        // The preferred format is absent: fall back to a reported sRGB format.
        let rgba = [f(vk::Format::R8G8B8A8_SRGB, srgb)];
        assert_eq!(
            negotiate_surface_format(&rgba, false).unwrap(),
            (vk::Format::R8G8B8A8_SRGB, srgb, PresentColorSpace::SdrSrgb)
        );
        // HDR is used only when the exact pair is reported.
        let hdr = [
            f(vk::Format::B8G8R8A8_UNORM, srgb),
            f(
                vk::Format::A2B10G10R10_UNORM_PACK32,
                vk::ColorSpaceKHR::HDR10_ST2084_EXT,
            ),
        ];
        assert_eq!(
            negotiate_surface_format(&hdr, true).unwrap().2,
            PresentColorSpace::Hdr10St2084
        );
        assert_eq!(
            negotiate_surface_format(&hdr, false).unwrap().0,
            vk::Format::B8G8R8A8_UNORM
        );
        // Only an unsupported color space is reported: refuse.
        let odd = [f(
            vk::Format::B8G8R8A8_UNORM,
            vk::ColorSpaceKHR::DISPLAY_P3_NONLINEAR_EXT,
        )];
        assert!(negotiate_surface_format(&odd, false).is_err());
    }

    #[test]
    fn negotiation_rejects_zero_sized_variable_extents_and_reports_fixed_extent() {
        let caps = vk::SurfaceCapabilitiesKHR {
            min_image_count: 2,
            max_image_count: 0,
            current_extent: vk::Extent2D {
                width: 800,
                height: 600,
            },
            supported_usage_flags: vk::ImageUsageFlags::COLOR_ATTACHMENT,
            supported_composite_alpha: vk::CompositeAlphaFlagsKHR::INHERIT,
            ..Default::default()
        };
        // A fixed current extent wins over the request; unlimited count -> 3.
        let n = negotiate_swapchain_capabilities(&caps, 1, 1).unwrap();
        assert_eq!(
            n.extent,
            vk::Extent2D {
                width: 800,
                height: 600
            }
        );
        assert_eq!(n.image_count, 3);
        assert_eq!(n.image_usage, vk::ImageUsageFlags::COLOR_ATTACHMENT);
        assert_eq!(n.composite_alpha, vk::CompositeAlphaFlagsKHR::INHERIT);
        // Variable extent with a zero request clamps to a zero minimum: refused.
        let variable = vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            },
            ..caps
        };
        assert!(negotiate_swapchain_capabilities(&variable, 0, 600).is_err());
    }

    #[test]
    fn negotiates_clamped_extent_filtered_usage_and_alpha_fallback() {
        let caps = vk::SurfaceCapabilitiesKHR {
            min_image_count: 2,
            max_image_count: 3,
            current_extent: vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            },
            min_image_extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
            max_image_extent: vk::Extent2D {
                width: 1920,
                height: 1080,
            },
            supported_usage_flags: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_DST,
            supported_composite_alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            ..Default::default()
        };

        let negotiated = negotiate_swapchain_capabilities(&caps, 3840, 2160).unwrap();
        assert_eq!(
            negotiated.extent,
            vk::Extent2D {
                width: 1920,
                height: 1080
            }
        );
        assert_eq!(negotiated.image_count, 3);
        assert_eq!(
            negotiated.image_usage,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST
        );
        assert_eq!(
            negotiated.composite_alpha,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
        );

        // Reject zero extent.
        let zero_caps = vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D {
                width: 0,
                height: 0,
            },
            ..caps
        };
        assert!(negotiate_swapchain_capabilities(&zero_caps, 1280, 720).is_err());

        // Reject missing COLOR_ATTACHMENT.
        let no_color = vk::SurfaceCapabilitiesKHR {
            supported_usage_flags: vk::ImageUsageFlags::TRANSFER_DST,
            ..caps
        };
        assert!(negotiate_swapchain_capabilities(&no_color, 1280, 720).is_err());

        // Reject missing composite alpha.
        let no_alpha = vk::SurfaceCapabilitiesKHR {
            supported_composite_alpha: vk::CompositeAlphaFlagsKHR::empty(),
            ..caps
        };
        assert!(negotiate_swapchain_capabilities(&no_alpha, 1280, 720).is_err());
    }
}
