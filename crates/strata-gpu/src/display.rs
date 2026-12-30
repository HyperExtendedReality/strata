//! Showing title frames in a window: the back buffer the title presents (an
//! image the texture cache made from its T#) is blitted, scaled to the
//! window's client area, into a swapchain image and presented.
//!
//! No-API: one `vkCmdBlitImage` per frame — no render pass, framebuffer or
//! pipeline. The swapchain is recreated when the window's size changes or
//! the surface reports it out of date. Back buffers in 10-bit or FP16
//! formats get an HDR swapchain (`HDR10_ST2084` / `EXTENDED_SRGB_LINEAR`)
//! when the display offers one; otherwise SDR `B8G8R8A8`.

use ash::vk;

use crate::context::GpuError;
use crate::graphics::{DrawArgs, DrawQueryResults, GraphicsPsoState, GraphicsStages};
use crate::images::{GpuImage, ImageBindings, aspect_of, barrier_image};
use crate::runner::ComputeRunner;
use crate::swapchain::SurfaceHandle;

/// Converts a premultiplied SDR sRGB RGBA pixel (`[0.0, 1.0]`) to premultiplied
/// HDR10 ST.2084 PQ in Rec.2020 primaries at `paper_white_nits`.
pub fn sdr_to_hdr10_pq_rgba(rgba: [f32; 4], paper_white_nits: f32) -> [f32; 4] {
    let a = rgba[3].clamp(0.0, 1.0);
    if a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let srgb_to_linear = |c: f32| -> f32 {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let r = srgb_to_linear(rgba[0] / a);
    let g = srgb_to_linear(rgba[1] / a);
    let b = srgb_to_linear(rgba[2] / a);
    // ITU-R BT.709 -> BT.2020 linear matrix.
    let r2020 = 0.627404 * r + 0.329283 * g + 0.043313 * b;
    let g2020 = 0.069097 * r + 0.919540 * g + 0.011362 * b;
    let b2020 = 0.016391 * r + 0.088013 * g + 0.895595 * b;
    let scale = (paper_white_nits.max(1.0) / 10_000.0).clamp(0.0, 1.0);
    let linear_to_pq = |v: f32| -> f32 {
        const M1: f32 = 2610.0 / 16384.0;
        const M2: f32 = 2523.0 / 32.0;
        const C1: f32 = 3424.0 / 4096.0;
        const C2: f32 = 2413.0 / 128.0;
        const C3: f32 = 2392.0 / 128.0;
        let y = (v * scale).clamp(0.0, 1.0).powf(M1);
        ((C1 + C2 * y) / (1.0 + C3 * y)).powf(M2)
    };
    [
        linear_to_pq(r2020) * a,
        linear_to_pq(g2020) * a,
        linear_to_pq(b2020) * a,
        a,
    ]
}

/// Renders display planes in submission order into a distinct colour image.
/// The base is opaque and subsequent planes use premultiplied alpha.
pub fn compose_planes(
    runner: &ComputeRunner,
    planes: &[&GpuImage],
    target: &GpuImage,
) -> Result<(), GpuError> {
    compose(runner, planes, target, None)
}

#[derive(Debug, Clone, Copy)]
pub struct PlaneTiming {
    pub wall_ms: f64,
    pub gpu_ms: Option<f64>,
}

/// Aspect-ratio-preserving destination blit rectangle (black bars on ultrawide
/// 21:9 `2560x1080`/`3440x1440` and 32:9 `5120x1440` or letterboxed windows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LetterboxRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

pub fn compute_letterbox_rect(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> LetterboxRect {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return LetterboxRect {
            x: 0,
            y: 0,
            width: dst_w,
            height: dst_h,
        };
    }
    let lhs = u64::from(src_w) * u64::from(dst_h);
    let rhs = u64::from(dst_w) * u64::from(src_h);
    if lhs > rhs {
        // Source is wider than destination -> horizontal letterbox bars top/bottom.
        let h = ((u64::from(dst_w) * u64::from(src_h)) / u64::from(src_w)).max(1) as u32;
        let y = ((dst_h.saturating_sub(h)) / 2) as i32;
        LetterboxRect {
            x: 0,
            y,
            width: dst_w,
            height: h,
        }
    } else if lhs < rhs {
        // Destination is wider (e.g. 21:9 / 32:9) -> vertical pillarbox bars left/right.
        let w = ((u64::from(dst_h) * u64::from(src_w)) / u64::from(src_h)).max(1) as u32;
        let x = ((dst_w.saturating_sub(w)) / 2) as i32;
        LetterboxRect {
            x,
            y: 0,
            width: w,
            height: dst_h,
        }
    } else {
        LetterboxRect {
            x: 0,
            y: 0,
            width: dst_w,
            height: dst_h,
        }
    }
}

/// Compute the Frame Generation letterbox rectangle (`STRATA_FG_RECT`,
/// `STRATA_FG_BARS_CLEAR`) for ultrawide/letterboxed display outputs.
pub fn compute_fg_letterbox_rect(
    surface_w: u32,
    surface_h: u32,
    content_w: u32,
    content_h: u32,
    clear_bars: bool,
) -> crate::streamline::FgLetterboxRect {
    crate::streamline::FgLetterboxRect::fit_aspect(
        surface_w, surface_h, content_w, content_h, clear_bars,
    )
}

/// Negotiate the active FSR Frame Generation API (`FsrFrameGenConfig`) and
/// Streamline DLSS quality preset for the display pipeline.
pub fn negotiate_display_framegen(
    has_fsr412_pc: bool,
    has_fsr400: bool,
    has_fsr317: bool,
    has_sdk230: bool,
) -> (
    crate::framegen::FsrApiVersion,
    crate::streamline::UpscalerBackend,
) {
    let mut cfg = crate::framegen::FsrFrameGenConfig::default();
    let api = cfg.negotiate(has_fsr412_pc, has_fsr400, has_fsr317, has_sdk230);
    let backend = match api {
        crate::framegen::FsrApiVersion::Fsr412Pc | crate::framegen::FsrApiVersion::Fsr400 => {
            crate::streamline::UpscalerBackend::AmdFsr4
        }
        crate::framegen::FsrApiVersion::Fsr317Fallback
        | crate::framegen::FsrApiVersion::Fsr230SdkFallback => {
            crate::streamline::UpscalerBackend::AmdFsr31
        }
        crate::framegen::FsrApiVersion::BilinearFallback => {
            crate::streamline::UpscalerBackend::BilinearFallback
        }
    };
    (api, backend)
}

/// Evaluate `SAFE_TEXTURE_SHOW` / `PARTIAL_WRITTEN` policy before presenting a
/// host texture to the display compositor.
pub fn should_reread_host_texture(
    policy: crate::render_fixes::SafeTextureShowPolicy,
    state: &crate::render_fixes::HostTextureShowState,
    current_frame: u64,
) -> bool {
    state.should_reread_next_frame(current_frame, policy)
}

/// Active visual correctness configuration (`render_fixes::VisualCorrectnessConfig`)
/// for sample-mask LOD, reflection/ambient clamp, and motion-blur safety.
pub fn active_visual_correctness() -> crate::render_fixes::VisualCorrectnessConfig {
    crate::render_fixes::VisualCorrectnessConfig::default()
}

/// HDR10 luminance metadata (`VK_EXT_hdr_metadata`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hdr10Luminance {
    pub max_luminance_nits: f32,
    pub min_luminance_nits: f32,
    pub max_cll: f32,
    pub max_fall: f32,
}

impl Default for Hdr10Luminance {
    fn default() -> Self {
        Self {
            max_luminance_nits: 1000.0,
            min_luminance_nits: 0.001,
            max_cll: 1000.0,
            max_fall: 400.0,
        }
    }
}

impl Hdr10Luminance {
    fn metadata(self) -> vk::HdrMetadataEXT<'static> {
        let xy = |x, y| vk::XYColorEXT { x, y };
        vk::HdrMetadataEXT::default()
            .display_primary_red(xy(0.708, 0.292))
            .display_primary_green(xy(0.170, 0.797))
            .display_primary_blue(xy(0.131, 0.046))
            .white_point(xy(0.3127, 0.3290))
            .max_luminance(self.max_luminance_nits)
            .min_luminance(self.min_luminance_nits)
            .max_content_light_level(self.max_cll)
            .max_frame_average_light_level(self.max_fall)
    }
}

/// 3D-only 5-tap CAS sharpening configuration (UI plane stays at native res).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cas3dConfig {
    pub enabled: bool,
    pub sharpness: f32,
    pub ui_native_bypass: bool,
}

impl Default for Cas3dConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            sharpness: 0.3,
            ui_native_bypass: true,
        }
    }
}

/// Fixed UI render-target pool dimensions (`2560x1440`) across all output sizes
/// to prevent ultrawide over-allocation asserts.
pub const UI_POOL_FIXED_WIDTH: u32 = 2560;
pub const UI_POOL_FIXED_HEIGHT: u32 = 1440;

pub const fn ui_pool_target_extent() -> [u32; 2] {
    [UI_POOL_FIXED_WIDTH, UI_POOL_FIXED_HEIGHT]
}

impl Cas3dConfig {
    /// Tighter `< 0.28` shadow-lift clamp for 9-tap FidelityFX CAS.
    pub fn shadow_lift_clamped(&self, requested: f32) -> f32 {
        if !requested.is_finite() {
            return 0.0;
        }
        requested.clamp(0.0, 0.27)
    }
}

/// Decouples presentation refresh interval (`60`/`120` Hz) from `1.00x`
/// simulation delta timing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FramePacer {
    pub target_hz: u32,
    pub sim_delta_scale: f64,
}

impl Default for FramePacer {
    fn default() -> Self {
        Self {
            target_hz: 60,
            sim_delta_scale: 1.0,
        }
    }
}

impl FramePacer {
    pub fn target_frame_duration(&self) -> std::time::Duration {
        let hz = self.target_hz.max(1);
        std::time::Duration::from_secs_f64(1.0 / f64::from(hz))
    }

    /// Dynamic anchor wait cap for multi-frame generation (`2x`/`3x`/`4x`),
    /// preventing pacing sleeps from overshooting the next generated sub-frame slot.
    pub fn anchor_wait_cap(interval: std::time::Duration, multiplier: u32) -> std::time::Duration {
        let m = multiplier.max(1);
        if m <= 1 {
            return interval;
        }
        // Cap anchor wait to `(m - 1) / m` of the base interval so generated
        // sub-frames retain at least one sub-slot of scheduling headroom.
        interval.mul_f64(f64::from(m - 1) / f64::from(m))
    }

    /// Sleeps the remaining frame budget from `frame_start`, decoupling
    /// presentation cadence (`60`/`120` Hz) from `1.00x` simulation delta.
    pub fn pace_sleep(&self, frame_start: std::time::Instant) {
        let target = self.target_frame_duration();
        let elapsed = frame_start.elapsed();
        if let Some(rem) = target.checked_sub(elapsed) {
            if rem >= std::time::Duration::from_millis(1) {
                std::thread::sleep(rem);
            }
        }
    }
}

/// Manages an offscreen backbuffer ring when the Vulkan swapchain image count
/// differs from the guest title's requested `BufferCount` (U5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffscreenBackbufferRing {
    pub guest_buffer_count: u32,
    pub swapchain_image_count: u32,
    pub current_index: u32,
    pub present_count: u64,
}

impl OffscreenBackbufferRing {
    pub fn new(guest_buffer_count: u32, swapchain_image_count: u32) -> Self {
        Self {
            guest_buffer_count: guest_buffer_count.max(1),
            swapchain_image_count: swapchain_image_count.max(1),
            current_index: 0,
            present_count: 0,
        }
    }

    /// Returns `true` when an offscreen ring is required because the swapchain
    /// image count does not match the guest's `BufferCount`.
    pub fn needs_offscreen_ring(&self) -> bool {
        self.guest_buffer_count != self.swapchain_image_count
    }

    /// Advances to the next guest backbuffer slot and returns its index.
    pub fn advance(&mut self) -> u32 {
        let idx = self.current_index;
        self.current_index = (self.current_index + 1) % self.guest_buffer_count;
        self.present_count += 1;
        idx
    }
}

/// `VK_KHR_swapchain_maintenance1` tear-control & dynamic present-mode selector (U5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapchainMaintenance1TearControl {
    pub extension_supported: bool,
    pub allow_tearing: bool,
    pub vsync_enabled: bool,
}

impl SwapchainMaintenance1TearControl {
    pub fn select_present_mode(&self, supported: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
        if !self.vsync_enabled && self.allow_tearing {
            if supported.contains(&vk::PresentModeKHR::IMMEDIATE) {
                return vk::PresentModeKHR::IMMEDIATE;
            }
            if supported.contains(&vk::PresentModeKHR::MAILBOX) {
                return vk::PresentModeKHR::MAILBOX;
            }
        }
        if !self.vsync_enabled && supported.contains(&vk::PresentModeKHR::MAILBOX) {
            return vk::PresentModeKHR::MAILBOX;
        }
        vk::PresentModeKHR::FIFO
    }
}

/// Guest framerate unlock & custom FPS cap controller (U6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameRateUnlockController {
    /// `0` = unlocked, otherwise target FPS cap (e.g. 60, 120, 144).
    pub target_fps: u32,
    pub unlocked: bool,
    pub force_vsync_off: bool,
}

impl Default for FrameRateUnlockController {
    fn default() -> Self {
        Self {
            target_fps: 60,
            unlocked: false,
            force_vsync_off: false,
        }
    }
}

impl FrameRateUnlockController {
    /// Reads `STRATA_FPS_LIMIT` (`0` / `unlocked` unlocks framerate).
    pub fn from_env() -> Self {
        let mut ctrl = Self::default();
        if let Ok(v) = crate::envx::var("STRATA_FPS_LIMIT") {
            let trimmed = v.trim();
            if trimmed.eq_ignore_ascii_case("unlocked") || trimmed == "0" {
                ctrl.unlocked = true;
                ctrl.target_fps = 0;
                ctrl.force_vsync_off = true;
            } else if let Ok(fps) = trimmed.parse::<u32>() {
                ctrl.target_fps = fps;
                ctrl.unlocked = fps > 60;
            }
        }
        ctrl
    }

    pub fn present_interval(&self) -> u32 {
        if self.unlocked || self.force_vsync_off {
            0
        } else {
            1
        }
    }

    pub fn frame_budget(&self) -> Option<std::time::Duration> {
        if self.target_fps == 0 {
            None
        } else {
            Some(std::time::Duration::from_secs_f64(
                1.0 / f64::from(self.target_fps),
            ))
        }
    }
}

/// Tracks windowed vs. borderless fullscreen state for `F11` / `Alt+Enter` toggling (U6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BorderlessFullscreenState {
    pub is_borderless_fullscreen: bool,
    pub saved_windowed_rect: [i32; 4], // [x, y, width, height]
    pub monitor_rect: [i32; 4],        // [x, y, width, height]
}

impl BorderlessFullscreenState {
    pub fn new(windowed_rect: [i32; 4], monitor_rect: [i32; 4]) -> Self {
        Self {
            is_borderless_fullscreen: false,
            saved_windowed_rect: windowed_rect,
            monitor_rect,
        }
    }

    /// Toggles borderless fullscreen (`F11` or `Alt+Enter`) and returns the active rect.
    pub fn toggle(&mut self, current_rect: [i32; 4]) -> [i32; 4] {
        if !self.is_borderless_fullscreen {
            self.saved_windowed_rect = current_rect;
            self.is_borderless_fullscreen = true;
            self.monitor_rect
        } else {
            self.is_borderless_fullscreen = false;
            self.saved_windowed_rect
        }
    }
}

pub fn compose_planes_timed(
    runner: &ComputeRunner,
    planes: &[&GpuImage],
    target: &GpuImage,
) -> Result<Vec<PlaneTiming>, GpuError> {
    let mut timings = Vec::with_capacity(planes.len());
    compose(runner, planes, target, Some(&mut timings))?;
    Ok(timings)
}

fn compose(
    runner: &ComputeRunner,
    planes: &[&GpuImage],
    target: &GpuImage,
    mut timings: Option<&mut Vec<PlaneTiming>>,
) -> Result<(), GpuError> {
    if planes.is_empty() || planes.iter().any(|p| p.image == target.image) {
        return Err(GpuError::Vk(vk::Result::ERROR_INITIALIZATION_FAILED));
    }
    static SHADERS: std::sync::OnceLock<(Vec<u32>, Vec<u32>)> = std::sync::OnceLock::new();
    let (vs, fs) = SHADERS.get_or_init(|| {
        let words = |bytes: &[u8]| {
            bytes
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect()
        };
        (
            words(strata_runtime_shaders::COMPOSE_VS_SPV),
            words(strata_runtime_shaders::COMPOSE_FS_SPV),
        )
    });
    runner.one_shot(|dev, cmd| unsafe {
        // The opaque base plane overwrites this surface on every composition.
        barrier_image(
            dev,
            cmd,
            target,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
        );
        for plane in planes {
            barrier_image(
                dev,
                cmd,
                plane,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
            );
        }
    })?;
    for (index, plane) in planes.iter().enumerate() {
        let mut images = ImageBindings::default();
        images.set_texture(0, plane.view, None);
        let blend = vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(index > 0)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let state = GraphicsPsoState {
            blend_attachments: vec![blend],
            ..Default::default()
        };
        let mut query = DrawQueryResults {
            capture_time: timings.is_some(),
            ..Default::default()
        };
        let start = std::time::Instant::now();
        runner.draw_stages_with_state(
            GraphicsStages::Classic {
                vs,
                hs: None,
                ds: None,
                gs: None,
                ps: fs,
            },
            &[],
            Some(DrawArgs {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }),
            None,
            &[target],
            None,
            None,
            &images,
            &state,
            timings.is_some().then_some(&mut query),
        )?;
        if let Some(timings) = &mut timings {
            timings.push(PlaneTiming {
                wall_ms: start.elapsed().as_secs_f64() * 1000.0,
                gpu_ms: query.gpu_ms,
            });
        }
    }
    Ok(())
}

/// Optional compute passes applied to a frame before it is shown
/// ([`apply_post_passes`]). They write the frame in place, so callers pass
/// an image they own (a composed output), never a borrowed title surface.
#[derive(Debug, Clone, Default)]
pub struct PostPasses {
    /// Performance HUD (`overlay_hud.slang`) over 8-bit RGBA/BGRA frames.
    pub hud: Option<HudOverlay>,
    /// `ambient_clamp.slang` over RGBA32F frames.
    pub ambient: Option<AmbientClamp>,
    /// The compile screen ([`crate::banner`]) over 8-bit RGBA/BGRA frames.
    pub banner: Option<crate::banner::CompileBanner>,
}

/// What the HUD shows.
#[derive(Debug, Clone, Default)]
pub struct HudOverlay {
    /// Recent frame times, oldest first (the last 120 are drawn).
    pub frametimes_ms: Vec<f32>,
    pub vram_ratio: f32,
    pub ram_ratio: f32,
}

/// Opt-in diagnostic post pass (ambient floor / luminance clamp, NaN
/// scrubbing). It changes the picture rather than emulating the console, so
/// it never runs unless `STRATA_AMBIENT_CLAMP` is set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbientClamp {
    pub floor: f32,
    pub max_luminance: f32,
    pub scrub_nans: bool,
}

impl AmbientClamp {
    /// `STRATA_AMBIENT_CLAMP=<floor>,<max luminance>` (NaNs scrubbed).
    pub fn from_env() -> Option<Self> {
        let v = crate::envx::var("STRATA_AMBIENT_CLAMP").ok()?;
        let (floor, max) = v.split_once(',')?;
        Some(Self {
            floor: floor.trim().parse().ok()?,
            max_luminance: max.trim().parse().ok()?,
            scrub_nans: true,
        })
    }
}

impl PostPasses {
    /// Whether any pass runs on a frame of `format`.
    pub fn applies_to(&self, format: vk::Format) -> bool {
        (self.hud.is_some() && hud_format(format))
            || (self.ambient.is_some() && ambient_format(format))
            || (self.banner.is_some() && hud_format(format))
    }
}

fn hud_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
    )
}

fn ambient_format(format: vk::Format) -> bool {
    format == vk::Format::R32G32B32A32_SFLOAT
}

/// The HUD box: top-left corner, at most 360×96.
pub fn hud_rect(width: u32, height: u32) -> Option<[u32; 4]> {
    let (w, h) = (
        width.saturating_sub(32).min(360),
        height.saturating_sub(32).min(96),
    );
    (w >= 32 && h >= 24).then_some([16, 16, w, h])
}

/// Runs the enabled [`PostPasses`] on `frame` (layout `GENERAL` before and
/// after). Each pass copies only its region into a BDA buffer, runs its
/// shader there and copies it back, in one submission.
pub fn apply_post_passes(
    runner: &ComputeRunner,
    frame: &GpuImage,
    post: &PostPasses,
) -> Result<(), GpuError> {
    if let Some(a) = &post.ambient
        && ambient_format(frame.format)
    {
        let rect = [0, 0, frame.width, frame.height];
        region_pass(
            runner,
            frame,
            rect,
            16,
            strata_runtime_shaders::AMBIENT_CLAMP_SPV,
            |bda| {
                crate::passes::ambient_clamp_push(
                    bda,
                    frame.width,
                    frame.height,
                    a.floor,
                    a.max_luminance,
                    a.scrub_nans,
                )
            },
        )?;
    }
    if let Some(hud) = &post.hud
        && hud_format(frame.format)
        && let Some(rect) = hud_rect(frame.width, frame.height)
    {
        let mut samples = [0f32; 120];
        let tail = &hud.frametimes_ms[hud.frametimes_ms.len().saturating_sub(120)..];
        samples[..tail.len()].copy_from_slice(tail);
        let bytes: Vec<u8> = samples.iter().flat_map(|f| f.to_le_bytes()).collect();
        region_pass_with_host(
            runner,
            frame,
            rect,
            4,
            strata_runtime_shaders::OVERLAY_HUD_SPV,
            Some(&bytes),
            |bda, times_bda| {
                // The region buffer is the box itself: a `w`×`h` framebuffer.
                crate::passes::overlay_hud_push(
                    bda,
                    times_bda,
                    rect[2],
                    rect[3],
                    [0, 0, rect[2], rect[3]],
                    hud.vram_ratio,
                    hud.ram_ratio,
                    0.6,
                    tail.len() as u32,
                )
            },
        )?;
    }
    if let Some(b) = &post.banner
        && hud_format(frame.format)
    {
        draw_banner(runner, frame, b)?;
    }
    Ok(())
}

/// Copies the compile screen's panel ([`crate::banner::draw`]) into `frame`.
fn draw_banner(
    runner: &ComputeRunner,
    img: &GpuImage,
    b: &crate::banner::CompileBanner,
) -> Result<(), GpuError> {
    let Some(([x, y, w, h], scale)) = crate::banner::rect(img.width, img.height, b.headline.len())
    else {
        return Ok(());
    };
    let bgra = matches!(
        img.format,
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
    );
    let px = crate::banner::draw(b, w, h, scale, bgra);
    let mut buf = runner.alloc_bda_buffer(px.len() as u64)?;
    // SAFETY: the buffer holds `px.len()` bytes.
    unsafe { buf.as_mut_slice::<u8>(px.len()) }.copy_from_slice(&px);
    let region = [vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })];
    let buffer = buf.buffer;
    let result = runner.one_shot(|dev, cmd| unsafe {
        barrier_image(
            dev,
            cmd,
            img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
        );
        dev.cmd_copy_buffer_to_image(cmd, buffer, img.image, vk::ImageLayout::GENERAL, &region);
        barrier_image(
            dev,
            cmd,
            img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
        );
    });
    runner.free_bda_buffer(buf);
    result
}

/// Formats [`upscale_image`] reads and writes (packed 8-bit RGBA / BGRA:
/// the passes treat the four channels alike).
pub fn upscale_format(format: vk::Format) -> bool {
    hud_format(format)
}

fn pipeline_for_static_spv(runner: &ComputeRunner, spv: &[u8]) -> Result<vk::Pipeline, GpuError> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize), (u64, Vec<u32>)>>> = OnceLock::new();
    let key = (spv.as_ptr() as usize, spv.len());
    let (hash, words_ptr, words_len) = {
        let mut map = CACHE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(key).or_insert_with(|| {
            let w = crate::passes::spirv_words(spv);
            (crate::runner::spirv_hash(&w), w)
        });
        (entry.0, entry.1.as_ptr(), entry.1.len())
    };
    // SAFETY: entries inserted into the static `CACHE` map are never removed or mutated.
    let words = unsafe { std::slice::from_raw_parts(words_ptr, words_len) };
    runner.pipeline_for_now_hashed(hash, words)
}

/// Scales `src` onto `dst` on the GPU with Strata's edge-adaptive
/// upscaler (`upscale.slang`: `easu`, then `rcas` when `sharpness > 0`).
/// Both images are 8-bit RGBA/BGRA in layout `GENERAL`; `dst` may be any
/// size (downscaling works too, without the deringing benefit).
pub fn upscale_image(
    runner: &ComputeRunner,
    src: &GpuImage,
    dst: &GpuImage,
    sharpness: f32,
) -> Result<(), GpuError> {
    if !upscale_format(src.format) || !upscale_format(dst.format) {
        return Err(GpuError::Unsupported(
            "upscale: 8-bit RGBA / BGRA images only",
        ));
    }
    static EASU_SPV: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
    static RCAS_SPV: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
    let (ehash, ewords) =
        crate::passes::cached_spirv(&EASU_SPV, strata_runtime_shaders::UPSCALE_EASU_SPV);
    let (rhash, rwords) =
        crate::passes::cached_spirv(&RCAS_SPV, strata_runtime_shaders::UPSCALE_RCAS_SPV);
    let easu = runner.pipeline_for_now_hashed(ehash, ewords)?;
    let rcas = runner.pipeline_for_now_hashed(rhash, rwords)?;
    let (sw, sh, dw, dh) = (src.width, src.height, dst.width, dst.height);
    let need_a = u64::from(sw) * u64::from(sh) * 4;
    let need_b = u64::from(dw) * u64::from(dh) * 4;
    let need_c = (sharpness > 0.0).then_some(need_b);
    let mut slots = std::mem::take(
        &mut *runner
            .upscale_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    );
    let ensure_slot = |slot: &mut Option<crate::runner::KeptBuffer>, need: u64| {
        if slot.as_ref().is_none_or(|k| k.0.size < need) {
            if let Some(old) = slot.take() {
                runner.free_bda_buffer(old.0);
            }
            *slot = Some(crate::runner::KeptBuffer(
                runner.alloc_vram_bda_buffer(need.max(16), &[])?,
            ));
        }
        let k = slot.as_ref().unwrap();
        Ok::<_, GpuError>((k.0.bda, k.0.buffer))
    };
    let restore_slots = |slots: [Option<crate::runner::KeptBuffer>; 3]| {
        let mut pool = runner
            .upscale_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (i, item) in slots.into_iter().enumerate() {
            let Some(kept) = item else { continue };
            match pool[i].take() {
                Some(other) if other.0.size > kept.0.size => {
                    runner.free_bda_buffer(kept.0);
                    pool[i] = Some(other);
                }
                Some(other) => {
                    runner.free_bda_buffer(other.0);
                    pool[i] = Some(kept);
                }
                None => pool[i] = Some(kept),
            }
        }
    };
    let (a_bda, a_buf) = match ensure_slot(&mut slots[0], need_a) {
        Ok(pair) => pair,
        Err(e) => {
            restore_slots(slots);
            return Err(e);
        }
    };
    let (b_bda, b_buf) = match ensure_slot(&mut slots[1], need_b) {
        Ok(pair) => pair,
        Err(e) => {
            restore_slots(slots);
            return Err(e);
        }
    };
    let c_info = if let Some(need) = need_c {
        match ensure_slot(&mut slots[2], need) {
            Ok(pair) => Some(pair),
            Err(e) => {
                restore_slots(slots);
                return Err(e);
            }
        }
    } else {
        None
    };
    let pc_easu = crate::passes::upscale_push(a_bda, b_bda, [sw, sh], [dw, dh], sharpness);
    let pc_rcas = c_info
        .map(|(c_bda, _)| crate::passes::upscale_push(b_bda, c_bda, [dw, dh], [dw, dh], sharpness));
    let region = |w: u32, h: u32| {
        [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })]
    };
    let layout = runner.pipe_layout;
    let (abuf, _bbuf) = (a_buf, b_buf);
    let out_buf = c_info.map_or(b_buf, |(_, c_buf)| c_buf);
    let result = runner.one_shot(|dev, cmd| unsafe {
        let mem = |src_stage, src_access, dst_stage, dst_access| {
            [vk::MemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)]
        };
        let to_compute = mem(
            vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
        barrier_image(
            dev,
            cmd,
            src,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
        );
        dev.cmd_copy_image_to_buffer(
            cmd,
            src.image,
            vk::ImageLayout::GENERAL,
            abuf,
            &region(sw, sh),
        );
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&to_compute),
        );
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, easu);
        dev.cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, &pc_easu);
        dev.cmd_dispatch(cmd, dw.div_ceil(8), dh.div_ceil(8), 1);
        if let Some(pc) = &pc_rcas {
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&to_compute),
            );
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, rcas);
            dev.cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, pc);
            dev.cmd_dispatch(cmd, dw.div_ceil(8), dh.div_ceil(8), 1);
        }
        let to_copy = mem(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        );
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&to_copy),
        );
        barrier_image(
            dev,
            cmd,
            dst,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
        );
        dev.cmd_copy_buffer_to_image(
            cmd,
            out_buf,
            dst.image,
            vk::ImageLayout::GENERAL,
            &region(dw, dh),
        );
        barrier_image(
            dev,
            cmd,
            dst,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
        );
    });
    restore_slots(slots);
    result
}

/// Copies `rect` of `img` into a tight BDA buffer, dispatches `spv` over it
/// (8×8 groups; `push` gets the buffer address) and copies it back.
/// `STRATA_ASYNC_POST_PASSES`: submit HUD/ambient/banner post-passes
/// asynchronously on a 4-slot command+scratch ring instead of stalling on a
/// synchronous CPU fence wait (default on; `0` / `off` / `false` disables).
pub fn async_post_passes_enabled() -> bool {
    parse_async_post_passes(crate::envx::var("STRATA_ASYNC_POST_PASSES").ok().as_deref())
}

fn parse_async_post_passes(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

const POST_RING_SLOTS: usize = 4;

struct PostSlot {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    vram_buf: Option<crate::runner::BdaBuffer>,
    vram_cap: u64,
    host_buf: Option<crate::runner::BdaBuffer>,
    host_cap: u64,
}

struct PostRing {
    device_raw: u64,
    slots: Vec<PostSlot>,
    next: usize,
}

// SAFETY: Vulkan handles are only accessed while holding `POST_RING` mutex
// and submitted under `runner.queue_lock`.
unsafe impl Send for PostRing {}

static POST_RING: std::sync::Mutex<Option<PostRing>> = std::sync::Mutex::new(None);

fn region_pass_async(
    runner: &ComputeRunner,
    img: &GpuImage,
    rect: [u32; 4],
    bpp: u64,
    spv: &[u8],
    host_bytes: Option<&[u8]>,
    push: impl FnOnce(u64, u64) -> Vec<u8>,
) -> Result<(), GpuError> {
    use ash::vk::Handle as _;
    let [x, y, w, h] = rect;
    let needed = u64::from(w) * u64::from(h) * bpp;
    let pipeline = pipeline_for_static_spv(runner, spv)?;
    let layout = runner.pipe_layout;
    let dev_raw = runner.device.handle().as_raw();

    let mut guard = POST_RING.lock().unwrap_or_else(|e| e.into_inner());
    let needs_init = guard
        .as_ref()
        .is_none_or(|r| r.device_raw != dev_raw || r.slots.len() != POST_RING_SLOTS);
    if needs_init {
        let mut slots = Vec::with_capacity(POST_RING_SLOTS);
        for _ in 0..POST_RING_SLOTS {
            let pool = unsafe {
                runner.device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(runner.queue_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )?
            };
            let cmd = unsafe {
                runner.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )?[0]
            };
            let fence = unsafe {
                runner.device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )?
            };
            slots.push(PostSlot {
                pool,
                cmd,
                fence,
                vram_buf: None,
                vram_cap: 0,
                host_buf: None,
                host_cap: 0,
            });
        }
        *guard = Some(PostRing {
            device_raw: dev_raw,
            slots,
            next: 0,
        });
    }
    let ring = guard.as_mut().unwrap();
    let idx = ring.next % POST_RING_SLOTS;
    ring.next = ring.next.wrapping_add(1);
    let slot = &mut ring.slots[idx];

    // Wait only on this slot from 4 frames ago (already signaled in steady state).
    unsafe {
        runner
            .device
            .wait_for_fences(&[slot.fence], true, 5_000_000_000)?;
        runner.device.reset_fences(&[slot.fence])?;
    }
    if slot.vram_cap < needed || slot.vram_buf.is_none() {
        if let Some(old) = slot.vram_buf.take() {
            runner.free_bda_buffer(old);
        }
        let alloc_size = needed.max(4096).next_power_of_two();
        slot.vram_buf = Some(runner.alloc_vram_bda_buffer(alloc_size, &[])?);
        slot.vram_cap = alloc_size;
    }
    let host_bda = if let Some(bytes) = host_bytes {
        let h_needed = bytes.len() as u64;
        if slot.host_cap < h_needed || slot.host_buf.is_none() {
            if let Some(old) = slot.host_buf.take() {
                runner.free_bda_buffer(old);
            }
            let alloc_size = h_needed.max(512).next_power_of_two();
            slot.host_buf = Some(runner.alloc_bda_buffer(alloc_size)?);
            slot.host_cap = alloc_size;
        }
        let hbuf = slot.host_buf.as_mut().unwrap();
        // SAFETY: `hbuf` was allocated with at least `bytes.len()` bytes.
        unsafe { hbuf.as_mut_slice::<u8>(bytes.len()) }.copy_from_slice(bytes);
        hbuf.bda
    } else {
        0
    };
    let buf = slot.vram_buf.as_ref().unwrap();
    let pc = push(buf.bda, host_bda);
    let buffer = buf.buffer;
    let region = [vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })];

    let cmd = slot.cmd;
    let fence = slot.fence;
    unsafe {
        runner
            .device
            .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
        runner.device.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        let mem = |src_stage, src_access, dst_stage, dst_access| {
            [vk::MemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)]
        };
        barrier_image(
            &runner.device,
            cmd,
            img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
        );
        runner.device.cmd_copy_image_to_buffer(
            cmd,
            img.image,
            vk::ImageLayout::GENERAL,
            buffer,
            &region,
        );
        let b = mem(
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
        runner
            .device
            .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
        runner
            .device
            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        runner
            .device
            .cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, &pc);
        runner
            .device
            .cmd_dispatch(cmd, w.div_ceil(8), h.div_ceil(8), 1);
        let b = mem(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        );
        runner
            .device
            .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
        runner.device.cmd_copy_buffer_to_image(
            cmd,
            buffer,
            img.image,
            vk::ImageLayout::GENERAL,
            &region,
        );
        barrier_image(
            &runner.device,
            cmd,
            img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
        );
        runner.device.end_command_buffer(cmd)?;
        let _q = runner.lock_queue();
        let cmds = [cmd];
        let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
        runner.device.queue_submit(runner.queue, &submits, fence)?;
    }
    let _ = slot.pool;
    Ok(())
}

fn region_pass(
    runner: &ComputeRunner,
    img: &GpuImage,
    rect: [u32; 4],
    bpp: u64,
    spv: &[u8],
    push: impl FnOnce(u64) -> Vec<u8>,
) -> Result<(), GpuError> {
    region_pass_with_host(runner, img, rect, bpp, spv, None, |bda, _| push(bda))
}

fn region_pass_with_host(
    runner: &ComputeRunner,
    img: &GpuImage,
    rect: [u32; 4],
    bpp: u64,
    spv: &[u8],
    host_bytes: Option<&[u8]>,
    push: impl FnOnce(u64, u64) -> Vec<u8>,
) -> Result<(), GpuError> {
    if async_post_passes_enabled() && !cfg!(test) {
        return region_pass_async(runner, img, rect, bpp, spv, host_bytes, push);
    }
    let host_buf = if let Some(bytes) = host_bytes {
        let mut b = runner.alloc_bda_buffer(bytes.len() as u64)?;
        // SAFETY: the buffer holds `bytes.len()` bytes.
        unsafe { b.as_mut_slice::<u8>(bytes.len()) }.copy_from_slice(bytes);
        Some(b)
    } else {
        None
    };
    let host_bda = host_buf.as_ref().map_or(0, |b| b.bda);
    let [x, y, w, h] = rect;
    let pipeline = pipeline_for_static_spv(runner, spv)?;
    let buf = runner.alloc_vram_bda_buffer(u64::from(w) * u64::from(h) * bpp, &[])?;
    let pc = push(buf.bda, host_bda);
    let layout = runner.pipe_layout;
    let region = [vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })];
    let buffer = buf.buffer;
    let result = runner.one_shot(|dev, cmd| unsafe {
        let mem = |src_stage, src_access, dst_stage, dst_access| {
            [vk::MemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)]
        };
        barrier_image(
            dev,
            cmd,
            img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
        );
        dev.cmd_copy_image_to_buffer(cmd, img.image, vk::ImageLayout::GENERAL, buffer, &region);
        let b = mem(
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
        dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        dev.cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, &pc);
        dev.cmd_dispatch(cmd, w.div_ceil(8), h.div_ceil(8), 1);
        let b = mem(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        );
        dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
        dev.cmd_copy_buffer_to_image(cmd, buffer, img.image, vk::ImageLayout::GENERAL, &region);
        barrier_image(
            dev,
            cmd,
            img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
        );
    });
    runner.free_bda_buffer(buf);
    if let Some(hb) = host_buf {
        runner.free_bda_buffer(hb);
    }
    result
}

/// The colour space a frame is shown in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayMode {
    Sdr,
    /// PQ (ST 2084), BT.2020 primaries: for 10-bit back buffers.
    Hdr10,
    /// scRGB (linear BT.709 beyond 1.0): for FP16 back buffers.
    ScRgb,
}

fn pick_surface_format(
    formats: &[vk::SurfaceFormatKHR],
    mode: DisplayMode,
    hdr: bool,
) -> Option<(vk::SurfaceFormatKHR, DisplayMode)> {
    use vk::{ColorSpaceKHR as Color, Format};
    let (wanted, space): (&[Format], Color) = match mode {
        DisplayMode::Hdr10 => (
            &[
                Format::A2B10G10R10_UNORM_PACK32,
                Format::A2R10G10B10_UNORM_PACK32,
            ],
            Color::HDR10_ST2084_EXT,
        ),
        DisplayMode::ScRgb => (
            &[Format::R16G16B16A16_SFLOAT],
            Color::EXTENDED_SRGB_LINEAR_EXT,
        ),
        DisplayMode::Sdr => (&[], Color::SRGB_NONLINEAR),
    };
    let find = |preferred: &[Format], color_space| {
        preferred.iter().find_map(|&format| {
            formats
                .iter()
                .any(|s| {
                    s.color_space == color_space
                        && (s.format == format || s.format == Format::UNDEFINED)
                })
                .then_some(vk::SurfaceFormatKHR {
                    format,
                    color_space,
                })
        })
    };
    if hdr && let Some(format) = find(wanted, space) {
        return Some((format, mode));
    }
    let sdr = [
        Format::B8G8R8A8_UNORM,
        Format::R8G8B8A8_UNORM,
        Format::B8G8R8A8_SRGB,
        Format::R8G8B8A8_SRGB,
    ];
    find(&sdr, Color::SRGB_NONLINEAR).map(|format| (format, DisplayMode::Sdr))
}

/// A window's swapchain and what presenting to it needs.
pub struct Display {
    handle: SurfaceHandle,
    surface_loader: ash::khr::surface::Instance,
    swapchain_loader: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    pub format: vk::Format,
    pub color_space: vk::ColorSpaceKHR,
    pub extent: vk::Extent2D,
    pub mode: DisplayMode,
    requested: (u32, u32, DisplayMode),
    suboptimal: bool,
    /// Frame count of the last swapchain rebuild forced only by `SUBOPTIMAL`.
    last_suboptimal_rebuild: Option<u64>,
    sdr_fallback: Option<SdrFallback>,
    checked_blit_formats: Option<(vk::Format, vk::Format)>,
    /// The DXGI colour space the title presented its scene plane in
    /// ([`Self::set_source_colour_space`]); `None`: unknown.
    source_colour_space: Option<u32>,
    vsync: bool,
    slots: [PresentSlot; 2],
    next_slot: usize,
    /// Each swapchain image has its own presentation wait semaphore.
    blitted: Vec<vk::Semaphore>,
    pub frames: u64,
    /// Streamline DLSS SR/FG, low-latency, own-upscaler, and MFG unlocker state.
    pub streamline: crate::streamline::StreamlineContext,
    /// AMD FSR 4 / 3.1 / XeSS FG configuration.
    pub fsr_config: crate::framegen::FsrFrameGenConfig,
    /// Host FSR 4 substitution for the title's own upscaler (`STRATA_FSR_HOST`).
    pub fsr_host: crate::framegen::FsrHostUpscalerConfig,
    /// Bounded FG snapshot ring reclaimed on present and swapchain recreate.
    pub fg_snapshot_ring: crate::streamline::FgSnapshotRing,
    /// Present timing & display timestamp telemetry (`STRATA_PRESENT_TIMING`).
    pub present_timing: crate::framegen::PresentTimingTracker,
    /// Observed presentation & frame-generation outcomes (distinct from configured multiplier).
    pub observed_present_stats: ObservedPresentStats,
    /// Last computed FG letterbox rectangle (`STRATA_FG_RECT`).
    pub last_fg_rect: Option<crate::streamline::FgLetterboxRect>,
}

/// Observed presentation outcomes reported independently of configured frame-gen
/// multiplier settings.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ObservedPresentStats {
    pub presented_frames: u64,
    pub generated_frames: u64,
    pub dropped_frames: u64,
    pub failed_presents: u64,
    pending_generated_frames: u64,
}

impl ObservedPresentStats {
    /// Record generated frames actually observed from an active frame-gen provider
    /// prior to the next present completion.
    pub fn record_provider_generated(&mut self, count: u64) {
        self.pending_generated_frames = self.pending_generated_frames.saturating_add(count);
    }

    /// Consume pending observed generated frames upon a successful present.
    pub fn record_present_ok(&mut self) -> u64 {
        let observed_gen = std::mem::take(&mut self.pending_generated_frames);
        self.presented_frames = self.presented_frames.saturating_add(1);
        self.generated_frames = self.generated_frames.saturating_add(observed_gen);
        observed_gen
    }

    /// Record a successfully queued present of a host-generated frame: the
    /// frame itself is the observed generated frame (plus any provider
    /// frames pending). Returns the generated frames counted.
    pub fn record_generated_present_ok(&mut self) -> u64 {
        self.pending_generated_frames = self.pending_generated_frames.saturating_add(1);
        self.record_present_ok()
    }

    /// Record a skipped/dropped present (clears any unpresented pending generated frames).
    pub fn record_present_dropped(&mut self) {
        self.pending_generated_frames = 0;
        self.dropped_frames = self.dropped_frames.saturating_add(1);
    }

    /// Record a failed present (clears any unpresented pending generated frames).
    pub fn record_present_failed(&mut self) {
        self.pending_generated_frames = 0;
        self.failed_presents = self.failed_presents.saturating_add(1);
    }
}

struct SdrFallback {
    image: GpuImage,
    scratch: crate::runner::BdaBuffer,
    output_offset: u64,
}

impl SdrFallback {
    fn new(runner: &ComputeRunner, width: u32, height: u32) -> Result<Self, GpuError> {
        let pixels = u64::from(width) * u64::from(height);
        let size = pixels.checked_mul(12).ok_or(GpuError::HostMemory)?;
        let scratch = runner.alloc_vram_bda_buffer(size, &[])?;
        let image = match runner.create_image_2d(
            vk::Format::R8G8B8A8_UNORM,
            width,
            height,
            false,
            Default::default(),
        ) {
            Ok(image) => image,
            Err(error) => {
                runner.free_bda_buffer(scratch);
                return Err(error);
            }
        };
        Ok(Self {
            image,
            scratch,
            output_offset: pixels * 8,
        })
    }

    fn convert(
        &self,
        runner: &ComputeRunner,
        hdr: &GpuImage,
        encode_srgb: bool,
    ) -> Result<(), GpuError> {
        let source_format: u32 = match hdr.format {
            vk::Format::A2B10G10R10_UNORM_PACK32 => 0,
            vk::Format::A2R10G10B10_UNORM_PACK32 => 1,
            vk::Format::R16G16B16A16_SFLOAT => 2,
            _ => return Err(GpuError::Unsupported("HDR fallback source format")),
        };
        let dst_bda = self.scratch.bda + self.output_offset;
        let mut push = Vec::with_capacity(32);
        push.extend(self.scratch.bda.to_le_bytes());
        push.extend(dst_bda.to_le_bytes());
        for word in [hdr.width, hdr.height, source_format, u32::from(encode_srgb)] {
            push.extend(word.to_le_bytes());
        }
        static HDR_SPV: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
        let (hhash, hwords) =
            crate::passes::cached_spirv(&HDR_SPV, strata_runtime_shaders::HDR_TO_SDR_SPV);
        let pipeline = runner.pipeline_for_now_hashed(hhash, hwords)?;
        let src_region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: hdr.width,
                height: hdr.height,
                depth: 1,
            });
        let dst_region = src_region.buffer_offset(self.output_offset);
        runner.one_shot(|dev, cmd| unsafe {
            let barrier = |src_stage, src_access, dst_stage, dst_access| {
                let memory = [vk::MemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)];
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&memory),
                );
            };
            let general = vk::ImageLayout::GENERAL;
            barrier_image(dev, cmd, hdr, general, general);
            dev.cmd_copy_image_to_buffer(
                cmd,
                hdr.image,
                general,
                self.scratch.buffer,
                &[src_region],
            );
            barrier(
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_push_constants(
                cmd,
                runner.pipe_layout,
                crate::layout::PUSH_STAGES,
                0,
                &push,
            );
            dev.cmd_dispatch(cmd, hdr.width.div_ceil(8), hdr.height.div_ceil(8), 1);
            barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            );
            barrier_image(dev, cmd, &self.image, general, general);
            dev.cmd_copy_buffer_to_image(
                cmd,
                self.scratch.buffer,
                self.image.image,
                general,
                &[dst_region],
            );
            barrier_image(dev, cmd, &self.image, general, general);
        })
    }

    fn destroy(self, runner: &ComputeRunner) {
        runner.destroy_image(self.image);
        runner.free_bda_buffer(self.scratch);
    }
}

#[derive(Clone, Copy, Default)]
struct PresentSlot {
    acquired: vk::Semaphore,
    acquire_fence: vk::Fence,
    unsubmitted_acquire: bool,
    fence: vk::Fence,
    cmd: vk::CommandBuffer,
    pending: bool,
}

impl PresentSlot {
    unsafe fn create(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        self.acquired = runner
            .device
            .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
        self.acquire_fence = runner
            .device
            .create_fence(&vk::FenceCreateInfo::default(), None)?;
        self.fence = runner
            .device
            .create_fence(&vk::FenceCreateInfo::default(), None)?;
        let _pool = runner
            .cmd_pool_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.cmd = runner.device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(runner.cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0];
        Ok(())
    }

    fn wait(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        if self.pending {
            let _queue = runner.lock_queue();
            unsafe { runner.wait_submitted_fence(runner.queue, self.fence)? };
            unsafe { runner.wait_fence_sliced(self.acquire_fence)? };
            self.pending = false;
        }
        Ok(())
    }

    unsafe fn acquire(
        &mut self,
        runner: &ComputeRunner,
        loader: &ash::khr::swapchain::Device,
        swapchain: vk::SwapchainKHR,
    ) -> Result<Option<(u32, bool)>, GpuError> {
        runner.device.reset_fences(&[self.acquire_fence])?;
        // A temporarily occluded surface may stop returning images. Bound the
        // wait so the caller can pump window messages and try the next frame.
        let image = match loader.acquire_next_image(
            swapchain,
            250_000_000,
            self.acquired,
            self.acquire_fence,
        ) {
            Ok(image) => image,
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        self.unsubmitted_acquire = true;
        Ok(Some(image))
    }

    unsafe fn replace_abandoned_acquire(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        if self.unsubmitted_acquire {
            // The presentation engine can still be signaling the acquire
            // semaphore even though all Vulkan queue submissions are idle.
            // Bounded: an occluded or lost surface may never complete the
            // acquire, and recreation must not hang the presenting thread.
            match runner
                .device
                .wait_for_fences(&[self.acquire_fence], true, 5_000_000_000)
            {
                Ok(()) => {}
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    runner.log_device_fault();
                    return Err(vk::Result::ERROR_DEVICE_LOST.into());
                }
                Err(vk::Result::TIMEOUT) => {
                    return Err(GpuError::Unsupported(
                        "swapchain image acquire did not complete",
                    ));
                }
                Err(error) => return Err(error.into()),
            }
            let replacement = runner
                .device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
            runner.device.destroy_semaphore(self.acquired, None);
            self.acquired = replacement;
            self.unsubmitted_acquire = false;
        }
        Ok(())
    }

    unsafe fn destroy(self, runner: &ComputeRunner) {
        if self.pending || self.unsubmitted_acquire {
            loop {
                match runner
                    .device
                    .wait_for_fences(&[self.acquire_fence], true, u64::MAX)
                {
                    Ok(()) => break,
                    Err(vk::Result::ERROR_DEVICE_LOST) => {
                        runner.log_device_fault();
                        break;
                    }
                    Err(_) => std::thread::yield_now(),
                }
            }
        }
        if self.acquired != vk::Semaphore::null() {
            runner.device.destroy_semaphore(self.acquired, None);
        }
        if self.acquire_fence != vk::Fence::null() {
            runner.device.destroy_fence(self.acquire_fence, None);
        }
        if self.fence != vk::Fence::null() {
            runner.device.destroy_fence(self.fence, None);
        }
        if self.cmd != vk::CommandBuffer::null() {
            let _pool = runner
                .cmd_pool_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            runner
                .device
                .free_command_buffers(runner.cmd_pool, &[self.cmd]);
        }
    }
}

/// Minimum frames between rebuilds triggered only by `SUBOPTIMAL_KHR`, so a
/// driver that reports it permanently cannot force a rebuild every frame.
const SUBOPTIMAL_REBUILD_INTERVAL: u64 = 30;

/// Swapchain extent from the surface capabilities and the requested size.
/// A fixed `current_extent` wins; otherwise the request is clamped to the
/// supported range (tolerating a malformed min > max).
fn choose_swapchain_extent(
    caps: &vk::SurfaceCapabilitiesKHR,
    width: u32,
    height: u32,
) -> vk::Extent2D {
    if caps.current_extent.width != u32::MAX && caps.current_extent.height != u32::MAX {
        return caps.current_extent;
    }
    let clamp = |value: u32, min: u32, max: u32| value.max(min).min(max.max(min));
    vk::Extent2D {
        width: clamp(
            width,
            caps.min_image_extent.width,
            caps.max_image_extent.width,
        ),
        height: clamp(
            height,
            caps.min_image_extent.height,
            caps.max_image_extent.height,
        ),
    }
}

/// Whether the swapchain must be rebuilt before presenting.
fn needs_swapchain_rebuild(
    no_images: bool,
    request_changed: bool,
    suboptimal: bool,
    frames: u64,
    last_suboptimal_rebuild: Option<u64>,
) -> bool {
    if no_images || request_changed {
        return true;
    }
    suboptimal
        && last_suboptimal_rebuild
            .is_none_or(|last| frames.saturating_sub(last) >= SUBOPTIMAL_REBUILD_INTERVAL)
}

impl Display {
    /// A swapchain for `handle`, sized `width`×`height` (the window's client
    /// area). Fails without window-system integration.
    pub fn new(
        runner: &ComputeRunner,
        handle: SurfaceHandle,
        width: u32,
        height: u32,
    ) -> Result<Self, GpuError> {
        Self::with_vsync(runner, handle, width, height, true)
    }

    pub fn with_vsync(
        runner: &ComputeRunner,
        handle: SurfaceHandle,
        width: u32,
        height: u32,
        vsync: bool,
    ) -> Result<Self, GpuError> {
        if !runner.wsi {
            return Err(GpuError::NoDevice);
        }
        let surface_loader = ash::khr::surface::Instance::new(&runner._entry, &runner.instance);
        let swapchain_loader = ash::khr::swapchain::Device::new(&runner.instance, &runner.device);
        // SAFETY: plain object creation on our instance/device.
        unsafe {
            let surface = Self::create_checked_surface(runner, &surface_loader, handle)?;
            let mut d = Self {
                handle,
                surface_loader,
                swapchain_loader,
                surface,
                swapchain: vk::SwapchainKHR::null(),
                images: Vec::new(),
                format: vk::Format::B8G8R8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
                extent: vk::Extent2D { width, height },
                mode: DisplayMode::Sdr,
                requested: (width, height, DisplayMode::Sdr),
                suboptimal: false,
                last_suboptimal_rebuild: None,
                sdr_fallback: None,
                checked_blit_formats: None,
                source_colour_space: None,
                vsync,
                slots: [PresentSlot::default(); 2],
                next_slot: 0,
                blitted: Vec::new(),
                frames: 0,
                streamline: {
                    let mut sl = crate::streamline::StreamlineContext::default();
                    let (_api, backend) = negotiate_display_framegen(false, false, false, false);
                    sl.backend = backend;
                    sl
                },
                fsr_config: crate::framegen::FsrFrameGenConfig::default(),
                fsr_host: crate::framegen::FsrHostUpscalerConfig::default(),
                fg_snapshot_ring: crate::streamline::FgSnapshotRing::new(
                    crate::streamline::StreamlineContext::MAX_FG_SNAPSHOT_SLOTS,
                ),
                present_timing: crate::framegen::PresentTimingTracker::from_env(),
                observed_present_stats: ObservedPresentStats::default(),
                last_fg_rect: None,
            };
            for slot in &mut d.slots {
                if let Err(error) = slot.create(runner) {
                    d.destroy(runner);
                    return Err(error);
                }
            }
            if let Err(error) = d.recreate(runner, width, height, DisplayMode::Sdr) {
                d.destroy(runner);
                return Err(error);
            }
            Ok(d)
        }
    }

    /// Creates a surface for `handle` and verifies the present queue family can
    /// present to it; the surface is destroyed again when it cannot.
    unsafe fn create_checked_surface(
        runner: &ComputeRunner,
        surface_loader: &ash::khr::surface::Instance,
        handle: SurfaceHandle,
    ) -> Result<vk::SurfaceKHR, GpuError> {
        unsafe {
            let surface = match handle {
                #[cfg(windows)]
                SurfaceHandle::Win32 { hinstance, hwnd } => {
                    let w =
                        ash::khr::win32_surface::Instance::new(&runner._entry, &runner.instance);
                    w.create_win32_surface(
                        &vk::Win32SurfaceCreateInfoKHR::default()
                            .hinstance(hinstance as vk::HINSTANCE)
                            .hwnd(hwnd as vk::HWND),
                        None,
                    )?
                }
                #[allow(unreachable_patterns)]
                _ => return Err(GpuError::NoDevice),
            };
            match surface_loader.get_physical_device_surface_support(
                runner.pdev,
                runner.queue_family,
                surface,
            ) {
                Ok(true) => Ok(surface),
                other => {
                    surface_loader.destroy_surface(surface, None);
                    Err(other.err().map_or(GpuError::NoDevice, GpuError::from))
                }
            }
        }
    }

    /// Recovers from `VK_ERROR_SURFACE_LOST_KHR`: retires the swapchain and
    /// surface and creates a fresh surface for the same window. The next
    /// present recreates the swapchain.
    unsafe fn rebuild_surface(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        unsafe {
            runner.wait_idle()?;
            for slot in &mut self.slots {
                slot.replace_abandoned_acquire(runner)?;
            }
            for semaphore in self.blitted.drain(..) {
                runner.device.destroy_semaphore(semaphore, None);
            }
            self.images.clear();
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader
                    .destroy_swapchain(self.swapchain, None);
                self.swapchain = vk::SwapchainKHR::null();
            }
            self.surface_loader.destroy_surface(self.surface, None);
            self.surface = vk::SurfaceKHR::null();
            self.surface = Self::create_checked_surface(runner, &self.surface_loader, self.handle)?;
            self.suboptimal = false;
            Ok(())
        }
    }

    /// `recreate`, rebuilding the surface once when the driver reports it lost.
    fn recreate_resilient(
        &mut self,
        runner: &ComputeRunner,
        width: u32,
        height: u32,
        mode: DisplayMode,
    ) -> Result<bool, GpuError> {
        match self.recreate(runner, width, height, mode) {
            Err(GpuError::Vk(vk::Result::ERROR_SURFACE_LOST_KHR)) => {
                eprintln!("[strata-gpu] surface lost; recreating the window surface");
                unsafe { self.rebuild_surface(runner)? };
                self.recreate(runner, width, height, mode)
            }
            other => other,
        }
    }

    /// The surface format for `mode`, falling back to SDR.
    fn pick_format(
        &self,
        runner: &ComputeRunner,
        mode: DisplayMode,
    ) -> Result<(vk::SurfaceFormatKHR, DisplayMode), GpuError> {
        // SAFETY: a query on our surface.
        let formats = unsafe {
            self.surface_loader
                .get_physical_device_surface_formats(runner.pdev, self.surface)?
        };
        pick_surface_format(&formats, mode, runner.hdr_colorspaces).ok_or(GpuError::Unsupported(
            "surface has no compatible color format",
        ))
    }

    /// (Re)creates the swapchain at `width`×`height` in `mode`.
    fn recreate(
        &mut self,
        runner: &ComputeRunner,
        width: u32,
        height: u32,
        mode: DisplayMode,
    ) -> Result<bool, GpuError> {
        // SAFETY: wait for queue work before retiring the old swapchain's resources.
        unsafe {
            let caps = self
                .surface_loader
                .get_physical_device_surface_capabilities(runner.pdev, self.surface)?;
            let extent = choose_swapchain_extent(&caps, width, height);
            if extent.width == 0 || extent.height == 0 {
                // Minimised: keep the old swapchain until there is an area.
                return Ok(false);
            }
            runner.wait_idle()?;
            // Release all live FG snapshots on swapchain resize/recreate.
            let _ = self.fg_snapshot_ring.clear_all();
            self.streamline.on_host_list_reset();
            for slot in &mut self.slots {
                slot.replace_abandoned_acquire(runner)?;
            }
            let (sf, surface_mode) = self.pick_format(runner, mode)?;
            if (surface_mode != DisplayMode::Sdr || mode == DisplayMode::Sdr)
                && let Some(fallback) = self.sdr_fallback.take()
            {
                fallback.destroy(runner);
            }
            let count = if caps.max_image_count == 0 {
                caps.min_image_count.saturating_add(1)
            } else {
                caps.min_image_count
                    .saturating_add(1)
                    .min(caps.max_image_count)
            };
            let alpha = [
                vk::CompositeAlphaFlagsKHR::OPAQUE,
                vk::CompositeAlphaFlagsKHR::INHERIT,
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            ]
            .into_iter()
            .find(|alpha| caps.supported_composite_alpha.contains(*alpha))
            .ok_or(GpuError::Unsupported("surface has no composite alpha mode"))?;
            if !caps
                .supported_usage_flags
                .contains(vk::ImageUsageFlags::TRANSFER_DST)
            {
                return Err(GpuError::Unsupported(
                    "surface does not allow transfer destinations",
                ));
            }
            let old = self.swapchain;
            let present_mode = if self.vsync {
                vk::PresentModeKHR::FIFO
            } else {
                let modes = self
                    .surface_loader
                    .get_physical_device_surface_present_modes(runner.pdev, self.surface)?;
                [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX]
                    .into_iter()
                    .find(|mode| modes.contains(mode))
                    .unwrap_or(vk::PresentModeKHR::FIFO)
            };
            let ci = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(sf.format)
                .image_color_space(sf.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(present_mode)
                .clipped(true)
                .old_swapchain(old);
            let created = self.swapchain_loader.create_swapchain(&ci, None);
            self.swapchain = vk::SwapchainKHR::null();
            self.images.clear();
            for semaphore in self.blitted.drain(..) {
                runner.device.destroy_semaphore(semaphore, None);
            }
            if old != vk::SwapchainKHR::null() {
                self.swapchain_loader.destroy_swapchain(old, None);
            }
            self.swapchain = created?;
            if surface_mode == DisplayMode::Hdr10
                && let Some(hdr) = &runner.hdr_metadata
            {
                hdr.set_hdr_metadata(&[self.swapchain], &[Hdr10Luminance::default().metadata()]);
            }
            let images = self.swapchain_loader.get_swapchain_images(self.swapchain)?;
            for _ in &images {
                self.blitted.push(
                    runner
                        .device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                );
            }
            self.images = images;
            self.format = sf.format;
            self.color_space = sf.color_space;
            self.extent = extent;
            self.mode = surface_mode;
            self.requested = (width, height, mode);
            self.suboptimal = false;
        }
        Ok(true)
    }

    /// The display mode a back buffer of `format` asks for. The mode a frame of
    /// `format` presented in the DXGI colour space `space` is shown in: HDR10
    /// only for `RGB_FULL_G2084_NONE_P2020` (12), scRGB only for
    /// `RGB_FULL_G10_NONE_P709` (1), SDR for every other space whatever the
    /// format. A 10-bit SDR plane shown as PQ is far too bright.
    pub fn mode_for_space(format: vk::Format, space: Option<u32>) -> DisplayMode {
        match (space, Self::mode_for(format)) {
            (None, mode) => mode,
            (Some(12), DisplayMode::Hdr10) => DisplayMode::Hdr10,
            (Some(1), DisplayMode::ScRgb) => DisplayMode::ScRgb,
            _ => DisplayMode::Sdr,
        }
    }

    /// Sets the colour space the title presents its scene in (DXGI
    /// `DXGI_COLOR_SPACE_TYPE`), for [`Self::mode_for_space`].
    pub fn set_source_colour_space(&mut self, space: Option<u32>) {
        self.source_colour_space = space;
    }

    pub fn mode_for(format: vk::Format) -> DisplayMode {
        match format {
            vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32 => {
                DisplayMode::Hdr10
            }
            vk::Format::R16G16B16A16_SFLOAT => DisplayMode::ScRgb,
            _ => DisplayMode::Sdr,
        }
    }

    /// Shows `frame` scaled to the window's `width`×`height` client area.
    /// `Ok(false)` means no frame was queued, for example while minimized or
    /// when the surface could not provide an image before the acquire timeout.
    pub fn present(
        &mut self,
        runner: &ComputeRunner,
        frame: &GpuImage,
        width: u32,
        height: u32,
    ) -> Result<bool, GpuError> {
        self.present_frame(runner, frame, width, height, false)
    }

    /// Shows a frame produced by frame generation (for example the portable
    /// `frame_interpolate.slang` path) rather than by the title. It counts
    /// in [`ObservedPresentStats::generated_frames`] only when the present
    /// is actually queued; a dropped or failed present counts as such.
    pub fn present_generated(
        &mut self,
        runner: &ComputeRunner,
        frame: &GpuImage,
        width: u32,
        height: u32,
    ) -> Result<bool, GpuError> {
        self.present_frame(runner, frame, width, height, true)
    }

    fn present_frame(
        &mut self,
        runner: &ComputeRunner,
        frame: &GpuImage,
        width: u32,
        height: u32,
        generated: bool,
    ) -> Result<bool, GpuError> {
        if runner.is_device_lost() {
            return Err(vk::Result::ERROR_DEVICE_LOST.into());
        }
        let mode = Self::mode_for_space(frame.format, self.source_colour_space);
        if width == 0 || height == 0 {
            return Ok(false);
        }
        if aspect_of(frame.format) != vk::ImageAspectFlags::COLOR
            || matches!(frame.shape, crate::images::ImageShape::D3 { .. })
        {
            return Err(GpuError::Unsupported(
                "presentation requires a 2D color image",
            ));
        }
        let request_changed = self.requested != (width, height, mode);
        if needs_swapchain_rebuild(
            self.images.is_empty(),
            request_changed,
            self.suboptimal,
            self.frames,
            self.last_suboptimal_rebuild,
        ) {
            let suboptimal_only = !self.images.is_empty() && !request_changed;
            if !self.recreate_resilient(runner, width, height, mode)? {
                return Ok(false);
            }
            if suboptimal_only {
                self.last_suboptimal_rebuild = Some(self.frames);
            }
        }
        if self.images.is_empty() {
            return Ok(false);
        }
        for attempt in 0..2 {
            let tone_map = self.mode == DisplayMode::Sdr && mode != DisplayMode::Sdr;
            if tone_map {
                if self.sdr_fallback.as_ref().is_some_and(|fallback| {
                    fallback.image.width != frame.width || fallback.image.height != frame.height
                }) {
                    runner.wait_idle()?;
                    // Release all live FG snapshots on swapchain resize/recreate.
                    let _ = self.fg_snapshot_ring.clear_all();
                    self.streamline.on_host_list_reset();
                    if let Some(fallback) = self.sdr_fallback.take() {
                        fallback.destroy(runner);
                    }
                }
                if self.sdr_fallback.is_none() {
                    self.sdr_fallback = Some(SdrFallback::new(runner, frame.width, frame.height)?);
                }
                let encode_srgb = !matches!(
                    self.format,
                    vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
                );
                self.sdr_fallback
                    .as_ref()
                    .unwrap()
                    .convert(runner, frame, encode_srgb)?;
            }
            let blit_format = if tone_map {
                self.sdr_fallback.as_ref().unwrap().image.format
            } else {
                frame.format
            };
            self.check_blit_formats(runner, blit_format)?;
            if self.streamline.fg_rect_enabled {
                self.last_fg_rect = Some(compute_fg_letterbox_rect(
                    self.extent.width,
                    self.extent.height,
                    frame.width,
                    frame.height,
                    self.streamline.fg_bars_clear,
                ));
            }
            let frame_id = self.frames;
            self.streamline
                .low_latency
                .emit_marker(frame_id, crate::streamline::LowLatencyMarker::PresentStart);
            let present_start = std::time::Instant::now();
            match unsafe { self.present_once(runner, frame, tone_map) } {
                Ok(Some(suboptimal)) => {
                    let duration_us = present_start.elapsed().as_micros() as u64;
                    self.streamline
                        .low_latency
                        .emit_marker(frame_id, crate::streamline::LowLatencyMarker::PresentEnd);
                    let _ = self.fg_snapshot_ring.push_and_reclaim(frame_id, frame_id);
                    let gen_frames = if generated {
                        self.observed_present_stats.record_generated_present_ok()
                    } else {
                        self.observed_present_stats.record_present_ok()
                    };
                    self.present_timing
                        .record_present(duration_us, true, gen_frames, 0);
                    self.suboptimal = suboptimal;
                    self.frames += 1;
                    self.next_slot = (self.next_slot + 1) % self.slots.len();
                    return Ok(true);
                }
                Ok(None) => {
                    let duration_us = present_start.elapsed().as_micros() as u64;
                    self.observed_present_stats.record_present_dropped();
                    self.present_timing.record_present(duration_us, false, 0, 0);
                    return Ok(false);
                }
                Err(GpuError::Vk(vk::Result::ERROR_OUT_OF_DATE_KHR)) if attempt == 0 => {
                    self.suboptimal = true;
                    if !self.recreate_resilient(runner, width, height, mode)? {
                        self.observed_present_stats.record_present_dropped();
                        return Ok(false);
                    }
                }
                Err(GpuError::Vk(vk::Result::ERROR_OUT_OF_DATE_KHR)) => {
                    self.observed_present_stats.record_present_dropped();
                    self.suboptimal = true;
                    return Ok(false);
                }
                Err(GpuError::Vk(vk::Result::ERROR_SURFACE_LOST_KHR)) => {
                    self.observed_present_stats.record_present_dropped();
                    if attempt == 0 {
                        eprintln!("[strata-gpu] present: surface lost; rebuilding");
                        unsafe { self.rebuild_surface(runner)? };
                        if !self.recreate(runner, width, height, mode)? {
                            return Ok(false);
                        }
                    } else {
                        return Ok(false);
                    }
                }
                Err(e) => {
                    let duration_us = present_start.elapsed().as_micros() as u64;
                    self.observed_present_stats.record_present_failed();
                    self.present_timing.record_present(duration_us, false, 0, 0);
                    if matches!(e, GpuError::Vk(vk::Result::ERROR_DEVICE_LOST)) {
                        runner.log_device_fault();
                    }
                    self.suboptimal = true;
                    return Err(e);
                }
            }
        }
        Ok(false)
    }

    fn check_blit_formats(
        &mut self,
        runner: &ComputeRunner,
        source: vk::Format,
    ) -> Result<(), GpuError> {
        if self.checked_blit_formats == Some((source, self.format)) {
            return Ok(());
        }
        let source_features =
            vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        if !runner.format_supports(source, source_features)
            || !runner.format_supports(self.format, vk::FormatFeatureFlags::BLIT_DST)
        {
            return Err(GpuError::Unsupported(
                "swapchain format cannot be blitted with linear filtering",
            ));
        }
        self.checked_blit_formats = Some((source, self.format));
        Ok(())
    }

    unsafe fn present_once(
        &mut self,
        runner: &ComputeRunner,
        frame: &GpuImage,
        tone_map: bool,
    ) -> Result<Option<bool>, GpuError> {
        let dev = &runner.device;
        unsafe {
            let frame = if tone_map {
                &self.sdr_fallback.as_ref().unwrap().image
            } else {
                frame
            };
            let slot = &mut self.slots[self.next_slot];
            slot.wait(runner)?;
            let Some((index, acquire_suboptimal)) =
                slot.acquire(runner, &self.swapchain_loader, self.swapchain)?
            else {
                return Ok(None);
            };
            let target = self.images[index as usize];
            let _pool = runner
                .cmd_pool_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            dev.reset_command_buffer(slot.cmd, vk::CommandBufferResetFlags::empty())?;
            dev.begin_command_buffer(
                slot.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let range = |aspect| {
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .level_count(1)
                    .layer_count(1)
            };
            let to = |img, from, to, aspect, src: vk::AccessFlags2, dst: vk::AccessFlags2| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(src)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(dst)
                    .old_layout(from)
                    .new_layout(to)
                    .image(img)
                    .subresource_range(range(aspect))
            };
            let src_aspect = aspect_of(frame.format);
            let pre = [
                to(
                    target,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageAspectFlags::COLOR,
                    vk::AccessFlags2::NONE,
                    vk::AccessFlags2::TRANSFER_WRITE,
                ),
                to(
                    frame.image,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                    src_aspect,
                    vk::AccessFlags2::MEMORY_WRITE,
                    vk::AccessFlags2::TRANSFER_READ,
                ),
            ];
            dev.cmd_pipeline_barrier2(
                slot.cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&pre),
            );
            let layers = |aspect| {
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .layer_count(1)
            };
            let lb = compute_letterbox_rect(
                frame.width,
                frame.height,
                self.extent.width,
                self.extent.height,
            );
            if lb.x > 0
                || lb.y > 0
                || lb.width < self.extent.width
                || lb.height < self.extent.height
            {
                let clear = vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                };
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1);
                dev.cmd_clear_color_image(
                    slot.cmd,
                    target,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[range],
                );
                let clear_before_blit = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(target)
                    .subresource_range(range)];
                dev.cmd_pipeline_barrier2(
                    slot.cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&clear_before_blit),
                );
            }
            let blit = vk::ImageBlit::default()
                .src_subresource(layers(src_aspect))
                .src_offsets([
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: frame.width as i32,
                        y: frame.height as i32,
                        z: 1,
                    },
                ])
                .dst_subresource(layers(vk::ImageAspectFlags::COLOR))
                .dst_offsets([
                    vk::Offset3D {
                        x: lb.x,
                        y: lb.y,
                        z: 0,
                    },
                    vk::Offset3D {
                        x: lb.x + lb.width as i32,
                        y: lb.y + lb.height as i32,
                        z: 1,
                    },
                ]);
            dev.cmd_blit_image(
                slot.cmd,
                frame.image,
                vk::ImageLayout::GENERAL,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            );
            let post = [to(
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::ImageAspectFlags::COLOR,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::AccessFlags2::NONE,
            )];
            dev.cmd_pipeline_barrier2(
                slot.cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&post),
            );
            dev.end_command_buffer(slot.cmd)?;
            let waits = [slot.acquired];
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let cmds = [slot.cmd];
            let signals = [self.blitted[index as usize]];
            dev.reset_fences(&[slot.fence])?;
            {
                let _stall = crate::stall::enter_wait(
                    crate::stall::WaitKind::QueueLock,
                    (&runner.queue_lock as *const _) as u64,
                );
                let _queue = runner.lock_queue();
                dev.queue_submit(
                    runner.queue,
                    &[vk::SubmitInfo::default()
                        .wait_semaphores(&waits)
                        .wait_dst_stage_mask(&stages)
                        .command_buffers(&cmds)
                        .signal_semaphores(&signals)],
                    slot.fence,
                )?;
            }
            slot.unsubmitted_acquire = false;
            slot.pending = true;
            let swapchains = [self.swapchain];
            let indices = [index];
            let present_suboptimal = {
                let _stall = crate::stall::enter_wait(
                    crate::stall::WaitKind::PresentWait,
                    vk::Handle::as_raw(self.swapchain),
                );
                let _queue = runner.lock_queue();
                self.swapchain_loader.queue_present(
                    runner.queue,
                    &vk::PresentInfoKHR::default()
                        .wait_semaphores(&signals)
                        .swapchains(&swapchains)
                        .image_indices(&indices),
                )?
            };
            Ok(Some(acquire_suboptimal || present_suboptimal))
        }
    }

    /// Slot reused by the next submission, after its previous transfer finishes.
    pub fn acquire_source_slot(&mut self, runner: &ComputeRunner) -> Result<usize, GpuError> {
        self.wait_for_source_slot(runner, self.next_slot)?;
        Ok(self.next_slot)
    }

    pub fn wait_for_source_slot(
        &mut self,
        runner: &ComputeRunner,
        slot: usize,
    ) -> Result<(), GpuError> {
        self.slots
            .get_mut(slot)
            .ok_or(GpuError::Unsupported("invalid presentation slot"))?
            .wait(runner)
    }

    /// Waits until all submitted source images can be reused or destroyed.
    pub fn wait_for_frame(&mut self, runner: &ComputeRunner) -> Result<(), GpuError> {
        for slot in &mut self.slots {
            slot.wait(runner)?;
        }
        Ok(())
    }

    /// Releases the swapchain and surface.
    pub fn destroy(self, runner: &ComputeRunner) {
        // SAFETY: waits for the device before destroying.
        unsafe {
            let _ = runner.wait_idle();
            if let Some(fallback) = self.sdr_fallback {
                fallback.destroy(runner);
            }
            for slot in self.slots {
                slot.destroy(runner);
            }
            for semaphore in self.blitted {
                runner.device.destroy_semaphore(semaphore, None);
            }
            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);
            self.surface_loader.destroy_surface(self.surface, None);
        }
        let _ = self.handle;
    }
}

/// Natural RT-off screen-space irradiance settle state (Item 45).
///
/// Smoothly settles ambient irradiance using a time-based `settle_ms` constant
/// (`STRATA_AMBIENT_SETTLE`, default 250 ms) while snapping immediately on large
/// indoor/outdoor jumps exceeding `jump_threshold`.
#[derive(Debug, Clone, Copy)]
pub struct AmbientSettleState {
    pub current: f32,
    pub settle_ms: f32,
    pub jump_threshold: f32,
}

impl Default for AmbientSettleState {
    fn default() -> Self {
        Self {
            current: 0.0,
            settle_ms: 250.0,
            jump_threshold: 0.35,
        }
    }
}

impl AmbientSettleState {
    pub fn step(&mut self, target: f32, dt_ms: f32) -> f32 {
        let target = if target.is_finite() {
            target.max(0.0)
        } else {
            self.current
        };
        if (target - self.current).abs() >= self.jump_threshold || self.settle_ms <= 0.0 {
            self.current = target;
        } else {
            let alpha = 1.0 - (-dt_ms.max(0.0) / self.settle_ms).exp();
            self.current += (target - self.current) * alpha;
        }
        self.current
    }
}

/// Caps `CS_UpdateHistory` reflections (`REFLECT_MOST`) to prevent glowing eyes/oily floors
/// when RT is disabled (Item 45).
#[inline]
pub fn clamp_rt_off_reflection(val: f32, reflect_most: f32) -> f32 {
    if !val.is_finite() {
        0.0
    } else {
        val.clamp(0.0, reflect_most.max(0.0))
    }
}

/// Caps `CS_SpatialFilterAlpha` (`AMBIENT_ALPHA`) to eliminate glowing white indoor dust
/// when RT is disabled (Item 45).
#[inline]
pub fn clamp_rt_off_ambient_alpha(alpha: f32, ambient_alpha_cap: f32) -> f32 {
    if !alpha.is_finite() {
        0.0
    } else {
        alpha.clamp(0.0, ambient_alpha_cap.clamp(0.0, 1.0))
    }
}

/// `OMSetSampleMaskX` 2x2 quad bit discard helper to stop LOD cross-fade foliage flicker (Item 45).
#[inline]
pub fn sample_mask_quad_should_discard(sample_mask: u32, quad_x: u32, quad_y: u32) -> bool {
    let bit = ((quad_y & 1) << 1) | (quad_x & 1);
    (sample_mask & (1u32 << bit)) == 0
}

/// Zero-history bilinear debug upscaler (`ffx/simple.rs` equivalent, Item 46).
///
/// Takes RGBA32F `src` (`src_w * src_h * 4` floats) and produces `dst_w * dst_h * 4` floats
/// with NaN/Inf inputs scrubbed to `0.0`.
pub fn upscale_bilinear_zero_history(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; (dst_w as usize) * (dst_h as usize) * 4];
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return out;
    }
    let sample = |x: u32, y: u32, c: usize| -> f32 {
        let idx = ((y as usize) * (src_w as usize) + (x as usize)) * 4 + c;
        let v = src.get(idx).copied().unwrap_or(0.0);
        if v.is_finite() { v } else { 0.0 }
    };
    for dy in 0..dst_h {
        let fy = ((dy as f32 + 0.5) * (src_h as f32) / (dst_h as f32) - 0.5)
            .clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as u32;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - (y0 as f32);
        for dx in 0..dst_w {
            let fx = ((dx as f32 + 0.5) * (src_w as f32) / (dst_w as f32) - 0.5)
                .clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as u32;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - (x0 as f32);
            let dst_idx = ((dy as usize) * (dst_w as usize) + (dx as usize)) * 4;
            for c in 0..4 {
                let top = sample(x0, y0, c) * (1.0 - wx) + sample(x1, y0, c) * wx;
                let bot = sample(x0, y1, c) * (1.0 - wx) + sample(x1, y1, c) * wx;
                out[dst_idx + c] = top * (1.0 - wy) + bot * wy;
            }
        }
    }
    out
}

/// Deterministic `upscaler-check --validate` NaN-initialized synthetic probe (Item 46).
///
/// Feeds a synthetic RGBA32F input containing NaN and Inf sentinels alongside finite pixels
/// into `upscale_fn` and verifies that the output has exact dimensions and zero NaN/Inf leaks.
pub fn validate_upscaler_nan_probe<F>(mut upscale_fn: F) -> Result<(), String>
where
    F: FnMut(&[f32], u32, u32, u32, u32) -> Vec<f32>,
{
    let (src_w, src_h, dst_w, dst_h) = (4u32, 4u32, 8u32, 8u32);
    let mut src = vec![0.5f32; (src_w * src_h * 4) as usize];
    // Inject NaN and +/-Inf sentinels into the synthetic probe.
    src[0] = f32::NAN;
    src[5] = f32::INFINITY;
    src[10] = f32::NEG_INFINITY;
    let out = upscale_fn(&src, src_w, src_h, dst_w, dst_h);
    let expected = (dst_w * dst_h * 4) as usize;
    if out.len() != expected {
        return Err(format!(
            "upscaler probe output len {} != expected {}",
            out.len(),
            expected
        ));
    }
    if let Some((idx, &val)) = out.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(format!(
            "upscaler probe leaked non-finite value {val} at index {idx}"
        ));
    }
    Ok(())
}

/// Native upscaler SDK backend targeted by [`VkUpscalerDispatchDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscalerBackend {
    /// NVIDIA Streamline (DLSS / DLAA).
    Streamline,
    /// AMD FidelityFX Super Resolution (FSR 2/3).
    Fsr,
    /// Intel XeSS.
    XeSs,
}

/// Live Vulkan image interop descriptor passed to native Streamline / FSR / XeSS SDKs.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkImageInteropDesc {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub layout: vk::ImageLayout,
    pub width: u32,
    pub height: u32,
}

impl VkImageInteropDesc {
    /// Builds a live Vulkan interop descriptor from a [`GpuImage`] and its current layout.
    pub fn from_gpu_image(img: &GpuImage, layout: vk::ImageLayout) -> Self {
        Self {
            image: img.image,
            view: img.view,
            format: img.format,
            layout,
            width: img.width,
            height: img.height,
        }
    }

    /// Returns `true` when the Vulkan image handle and dimensions are valid for SDK handoff.
    pub fn is_valid(&self) -> bool {
        self.image != vk::Image::null()
            && self.view != vk::ImageView::null()
            && self.width > 0
            && self.height > 0
    }
}

/// Live Vulkan image + command-buffer interop descriptor for native Streamline/FSR/XeSS dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VkUpscalerDispatchDesc {
    pub backend: UpscalerBackend,
    pub command_buffer: vk::CommandBuffer,
    pub color: VkImageInteropDesc,
    pub depth: VkImageInteropDesc,
    pub motion_vectors: VkImageInteropDesc,
    pub output: VkImageInteropDesc,
    pub exposure: Option<VkImageInteropDesc>,
    pub reactive_mask: Option<VkImageInteropDesc>,
    pub jitter_offset: [f32; 2],
    pub motion_vector_scale: [f32; 2],
    pub sharpness: f32,
    pub reset_history: bool,
    pub frame_time_ms: f32,
}

impl VkUpscalerDispatchDesc {
    /// Validates that the command buffer, required images, and scalar parameters are well-formed
    /// before invoking a native upscaler SDK.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.command_buffer == vk::CommandBuffer::null() {
            return Err("upscaler interop: null VkCommandBuffer");
        }
        if !self.color.is_valid() {
            return Err("upscaler interop: invalid color image descriptor");
        }
        if !self.depth.is_valid() {
            return Err("upscaler interop: invalid depth image descriptor");
        }
        if !self.motion_vectors.is_valid() {
            return Err("upscaler interop: invalid motion vector image descriptor");
        }
        if !self.output.is_valid() {
            return Err("upscaler interop: invalid output image descriptor");
        }
        if !self.jitter_offset[0].is_finite() || !self.jitter_offset[1].is_finite() {
            return Err("upscaler interop: non-finite jitter offset");
        }
        if !self.sharpness.is_finite() || !(0.0..=1.0).contains(&self.sharpness) {
            return Err("upscaler interop: sharpness must be finite in [0, 1]");
        }
        if !self.frame_time_ms.is_finite() || self.frame_time_ms < 0.0 {
            return Err("upscaler interop: frame_time_ms must be finite and >= 0");
        }
        Ok(())
    }
}

#[cfg(test)]
mod post_pass_tests {
    use super::*;

    #[test]
    fn swapchain_extent_prefers_fixed_current_extent_and_clamps_otherwise() {
        let mut caps = vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D {
                width: 800,
                height: 600,
            },
            min_image_extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
            max_image_extent: vk::Extent2D {
                width: 4096,
                height: 4096,
            },
            ..Default::default()
        };
        assert_eq!(choose_swapchain_extent(&caps, 1920, 1080).width, 800);
        caps.current_extent = vk::Extent2D {
            width: u32::MAX,
            height: u32::MAX,
        };
        let e = choose_swapchain_extent(&caps, 99_999, 0);
        assert_eq!((e.width, e.height), (4096, 1));
        // Malformed min > max must not panic.
        caps.min_image_extent = vk::Extent2D {
            width: 64,
            height: 64,
        };
        caps.max_image_extent = vk::Extent2D {
            width: 32,
            height: 0,
        };
        let e = choose_swapchain_extent(&caps, 10, 10);
        assert_eq!((e.width, e.height), (64, 64));
        // Minimised (0x0 current extent) stays zero for the caller to skip.
        caps.current_extent = vk::Extent2D {
            width: 0,
            height: 0,
        };
        assert_eq!(choose_swapchain_extent(&caps, 640, 480).width, 0);
    }

    #[test]
    fn suboptimal_rebuilds_are_throttled() {
        assert!(needs_swapchain_rebuild(true, false, false, 0, None));
        assert!(needs_swapchain_rebuild(false, true, false, 5, Some(5)));
        assert!(!needs_swapchain_rebuild(false, false, false, 100, None));
        assert!(needs_swapchain_rebuild(false, false, true, 0, None));
        assert!(!needs_swapchain_rebuild(false, false, true, 10, Some(0)));
        assert!(needs_swapchain_rebuild(
            false,
            false,
            true,
            SUBOPTIMAL_REBUILD_INTERVAL,
            Some(0)
        ));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "opens a window and requires Vulkan window-system integration"]
    fn present_recovers_after_an_acquired_image_is_abandoned() {
        let runner = ComputeRunner::new().expect("Vulkan runner");
        let window =
            crate::window::Win32Window::create("Strata acquire recovery", 160, 90).expect("window");
        let handle = SurfaceHandle::Win32 {
            hinstance: window.hinstance,
            hwnd: window.hwnd,
        };
        let (width, height) = window.client_size();
        let mut display = Display::new(&runner, handle, width, height).expect("swapchain");
        let frame = runner
            .create_image_2d(
                vk::Format::R8G8B8A8_UNORM,
                width,
                height,
                false,
                Default::default(),
            )
            .expect("frame");
        runner.clear_image(&frame, [0; 4], 0.0, 0).expect("clear");
        assert!(matches!(
            display.check_blit_formats(&runner, vk::Format::R8G8B8A8_UINT),
            Err(GpuError::Unsupported(_))
        ));

        // Simulate an error after acquire but before the blit can be submitted.
        let slot = &mut display.slots[display.next_slot];
        let abandoned = slot.acquired;
        unsafe { slot.acquire(&runner, &display.swapchain_loader, display.swapchain) }
            .expect("acquire image")
            .expect("available image");
        display.suboptimal = true;
        assert!(!display.present(&runner, &frame, 0, 0).expect("minimised"));
        assert_eq!(display.frames, 0);
        assert!(
            display
                .present(&runner, &frame, width, height)
                .expect("recovery present")
        );
        assert_ne!(display.slots[0].acquired, abandoned);
        assert!(
            display
                .present(&runner, &frame, width, height)
                .expect("next slot")
        );
        assert!(
            display
                .present(&runner, &frame, width, height)
                .expect("reused slot")
        );
        let before = display.observed_present_stats;
        assert!(
            display
                .present_generated(&runner, &frame, width, height)
                .expect("generated")
        );
        assert_eq!(
            display.observed_present_stats.generated_frames,
            before.generated_frames + 1
        );
        // A generated frame that is not queued (minimised) is not counted.
        assert!(
            !display
                .present_generated(&runner, &frame, 0, 0)
                .expect("minimised")
        );
        assert_eq!(
            display.observed_present_stats.generated_frames,
            before.generated_frames + 1
        );
        display.destroy(&runner);
        runner.destroy_image(frame);
    }

    #[test]
    fn a_ten_bit_frame_in_an_sdr_colour_space_is_shown_as_sdr() {
        let ten = vk::Format::A2B10G10R10_UNORM_PACK32;
        let half = vk::Format::R16G16B16A16_SFLOAT;
        assert_eq!(Display::mode_for_space(ten, Some(0)), DisplayMode::Sdr);
        assert_eq!(Display::mode_for_space(ten, Some(12)), DisplayMode::Hdr10);
        assert_eq!(Display::mode_for_space(half, Some(1)), DisplayMode::ScRgb);
        assert_eq!(Display::mode_for_space(half, Some(0)), DisplayMode::Sdr);
        // An 8-bit frame is never HDR, whatever space it claims.
        assert_eq!(
            Display::mode_for_space(vk::Format::R8G8B8A8_UNORM, Some(12)),
            DisplayMode::Sdr
        );
        // Unknown space: the format decides, as before.
        assert_eq!(Display::mode_for_space(ten, None), DisplayMode::Hdr10);
    }

    #[test]
    fn surface_format_selection_requires_the_matching_color_space() {
        let hdr = vk::SurfaceFormatKHR {
            format: vk::Format::A2R10G10B10_UNORM_PACK32,
            color_space: vk::ColorSpaceKHR::HDR10_ST2084_EXT,
        };
        let sdr = vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let (format, mode) = pick_surface_format(&[sdr, hdr], DisplayMode::Hdr10, true).unwrap();
        assert_eq!(format.format, hdr.format);
        assert_eq!(format.color_space, hdr.color_space);
        assert_eq!(mode, DisplayMode::Hdr10);
        let (format, mode) = pick_surface_format(&[hdr, sdr], DisplayMode::ScRgb, true).unwrap();
        assert_eq!(format.format, sdr.format);
        assert_eq!(mode, DisplayMode::Sdr);
        assert!(pick_surface_format(&[hdr], DisplayMode::Hdr10, false).is_none());
    }

    #[test]
    fn hdr_fallback_preserves_color_order_and_converts_pq_and_scrgb() {
        let runner = match ComputeRunner::new() {
            Ok(runner) => runner,
            Err(error) if !crate::context::require_gpu_from_env() => {
                eprintln!("skipping HDR conversion: {error}");
                return;
            }
            Err(error) => panic!("{error}"),
        };
        let sdr = SdrFallback::new(&runner, 2, 1).unwrap();
        for (format, red_shift) in [
            (vk::Format::A2B10G10R10_UNORM_PACK32, 0),
            (vk::Format::A2R10G10B10_UNORM_PACK32, 20),
        ] {
            // Approximate 100 nits and a red swatch with the same PQ code.
            let white: u32 = 520 | (520 << 10) | (520 << 20) | (3 << 30);
            let red: u32 = (520 << red_shift) | (3 << 30);
            let texels: Vec<u8> = [white, red]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            let input = runner
                .create_image_2d(format, 2, 1, false, Default::default())
                .unwrap();
            runner.upload_image(&input, &texels).unwrap();
            sdr.convert(&runner, &input, false).unwrap();
            let result = runner.read_image(&sdr.image, 8).unwrap();
            assert!(
                result[0..3].iter().all(|&v| (123..=129).contains(&v)),
                "{result:?}"
            );
            assert!(result[4] > result[0]);
            assert_eq!(&result[5..8], &[0, 0, 255]);
            assert_eq!(runner.read_image(&input, 8).unwrap(), texels);
            runner.destroy_image(input);
        }
        let texels: Vec<u8> = [0x3c00u16; 8]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let input = runner
            .create_image_2d(
                vk::Format::R16G16B16A16_SFLOAT,
                2,
                1,
                false,
                Default::default(),
            )
            .unwrap();
        runner.upload_image(&input, &texels).unwrap();
        sdr.convert(&runner, &input, true).unwrap();
        let result = runner.read_image(&sdr.image, 8).unwrap();
        assert!(
            result[0..3].iter().all(|&v| (167..=170).contains(&v)),
            "{result:?}"
        );
        runner.destroy_image(input);
        sdr.destroy(&runner);
    }

    #[test]
    fn upscale_keeps_flat_areas_and_stays_within_edges() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let (sw, sh, dw, dh) = (8u32, 8u32, 16u32, 16u32);
        let src = runner
            .create_image_2d(
                vk::Format::R8G8B8A8_UNORM,
                sw,
                sh,
                false,
                Default::default(),
            )
            .unwrap();
        let dst = runner
            .create_image_2d(
                vk::Format::R8G8B8A8_UNORM,
                dw,
                dh,
                false,
                Default::default(),
            )
            .unwrap();
        // Left half dark, right half bright: a vertical edge.
        let mut texels = Vec::new();
        for _y in 0..sh {
            for x in 0..sw {
                let v = if x < sw / 2 { 0x20u8 } else { 0xe0 };
                texels.extend_from_slice(&[v, v, v, 0xff]);
            }
        }
        runner.upload_image(&src, &texels).unwrap();
        for sharp in [0.0f32, 0.8] {
            upscale_image(&runner, &src, &dst, sharp).unwrap();
            let out = runner.read_image(&dst, (dw * dh * 4) as usize).unwrap();
            let px = |x: u32, y: u32| out[((y * dw + x) * 4) as usize];
            assert_eq!(px(1, 5), 0x20, "flat dark area unchanged ({sharp})");
            assert_eq!(px(dw - 2, 5), 0xe0, "flat bright area unchanged ({sharp})");
            for x in 0..dw {
                let v = px(x, 8);
                assert!(
                    (0x20..=0xe0).contains(&v),
                    "no ringing past the edge: {v:#x}"
                );
            }
            assert_eq!(out[3], 0xff, "alpha kept");
        }
        runner.destroy_image(src);
        runner.destroy_image(dst);
    }

    #[test]
    fn hud_and_ambient_clamp_touch_only_their_regions() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let (w, h) = (128u32, 128u32);
        let img = runner
            .create_image_2d(vk::Format::R8G8B8A8_UNORM, w, h, false, Default::default())
            .unwrap();
        let src = vec![0x40u8; (w * h * 4) as usize];
        runner.upload_image(&img, &src).unwrap();
        let post = PostPasses {
            hud: Some(HudOverlay {
                frametimes_ms: vec![16.6; 200],
                vram_ratio: 0.5,
                ram_ratio: 0.25,
            }),
            ambient: None,
            banner: None,
        };
        apply_post_passes(&runner, &img, &post).unwrap();
        let out = runner.read_image(&img, src.len()).unwrap();
        let [bx, by, bw, bh] = hud_rect(w, h).unwrap();
        let px = |x: u32, y: u32| &out[((y * w + x) * 4) as usize..][..4];
        assert_eq!(px(w - 1, h - 1), [0x40; 4], "outside the box is untouched");
        assert_ne!(px(bx, by), [0x40; 4], "the HUD border is drawn");
        assert_ne!(px(bx + bw / 2, by + bh / 2), [0x40; 4]);
        runner.destroy_image(img);

        let img = runner
            .create_image_2d(
                vk::Format::R32G32B32A32_SFLOAT,
                8,
                8,
                false,
                Default::default(),
            )
            .unwrap();
        let mut texels = vec![[0.5f32, 0.01, 9.0, 1.0]; 64];
        texels[3] = [f32::NAN, 0.2, 0.2, f32::INFINITY];
        let bytes: Vec<u8> = texels
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        runner.upload_image(&img, &bytes).unwrap();
        let post = PostPasses {
            hud: None,
            banner: None,
            ambient: Some(AmbientClamp {
                floor: 0.05,
                max_luminance: 4.0,
                scrub_nans: true,
            }),
        };
        apply_post_passes(&runner, &img, &post).unwrap();
        let out = runner.read_image(&img, bytes.len()).unwrap();
        let f: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(&f[0..4], &[0.5, 0.05, 4.0, 1.0]);
        assert_eq!(&f[12..16], &[0.05, 0.2, 0.2, 1.0]);
        runner.destroy_image(img);
    }

    #[test]
    fn rt_off_standins_and_upscaler_nan_probe() {
        let mut ambient = AmbientSettleState::default();
        // Small delta settles gradually
        let s1 = ambient.step(0.2, 50.0);
        assert!(s1 > 0.0 && s1 < 0.2);
        // Large indoor/outdoor jump snaps immediately
        let s2 = ambient.step(0.9, 16.0);
        assert!((s2 - 0.9).abs() < 1e-6);

        assert_eq!(clamp_rt_off_reflection(2.5, 1.25), 1.25);
        assert_eq!(clamp_rt_off_reflection(f32::NAN, 1.25), 0.0);
        assert_eq!(clamp_rt_off_ambient_alpha(0.9, 0.4), 0.4);
        assert_eq!(clamp_rt_off_ambient_alpha(f32::INFINITY, 0.4), 0.0);

        // 2x2 quad mask 0b0101 keeps (0,0) and (0,1), discards (1,0) and (1,1)
        assert!(!sample_mask_quad_should_discard(0b0101, 0, 0));
        assert!(sample_mask_quad_should_discard(0b0101, 1, 0));
        assert!(!sample_mask_quad_should_discard(0b0101, 0, 1));
        assert!(sample_mask_quad_should_discard(0b0101, 1, 1));

        // Deterministic upscaler NaN probe passes on zero-history bilinear debug upscaler
        validate_upscaler_nan_probe(upscale_bilinear_zero_history).unwrap();
    }

    #[test]
    fn u5_offscreen_ring_tear_control_and_u6_framerate_borderless() {
        let mut ring = OffscreenBackbufferRing::new(3, 2);
        assert!(ring.needs_offscreen_ring());
        assert_eq!(ring.advance(), 0);
        assert_eq!(ring.advance(), 1);
        assert_eq!(ring.advance(), 2);
        assert_eq!(ring.advance(), 0);

        let tear = SwapchainMaintenance1TearControl {
            extension_supported: true,
            allow_tearing: true,
            vsync_enabled: false,
        };
        assert_eq!(
            tear.select_present_mode(&[vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE]),
            vk::PresentModeKHR::IMMEDIATE
        );

        let unlocked = FrameRateUnlockController {
            target_fps: 0,
            unlocked: true,
            force_vsync_off: true,
        };
        assert_eq!(unlocked.present_interval(), 0);
        assert!(unlocked.frame_budget().is_none());

        let mut fs = BorderlessFullscreenState::new([100, 100, 1280, 720], [0, 0, 2560, 1440]);
        assert_eq!(fs.toggle([120, 120, 1280, 720]), [0, 0, 2560, 1440]);
        assert!(fs.is_borderless_fullscreen);
        assert_eq!(fs.toggle([0, 0, 2560, 1440]), [120, 120, 1280, 720]);
        assert!(!fs.is_borderless_fullscreen);
    }
}

#[cfg(test)]
mod observed_present_stats_tests {
    use super::*;

    #[test]
    fn counts_only_observed_generated_frames_and_separates_dropped_and_failed() {
        let mut stats = ObservedPresentStats::default();

        // Regular present without provider-generated frames records 0 generated.
        assert_eq!(stats.record_present_ok(), 0);
        assert_eq!(stats.presented_frames, 1);
        assert_eq!(stats.generated_frames, 0);

        // Provider observes 2 generated frames before present succeeds.
        stats.record_provider_generated(2);
        assert_eq!(stats.record_present_ok(), 2);
        assert_eq!(stats.presented_frames, 2);
        assert_eq!(stats.generated_frames, 2);

        // Failed present discards unpresented pending generated frames and increments failed.
        stats.record_provider_generated(1);
        stats.record_present_failed();
        assert_eq!(stats.failed_presents, 1);
        assert_eq!(stats.generated_frames, 2);

        // Dropped present increments dropped_frames separately.
        stats.record_present_dropped();
        assert_eq!(stats.dropped_frames, 1);

        // A queued generated present counts itself; a dropped one does not.
        assert_eq!(stats.record_generated_present_ok(), 1);
        assert_eq!((stats.presented_frames, stats.generated_frames), (3, 3));
        stats.record_provider_generated(1);
        stats.record_present_dropped();
        assert_eq!(stats.generated_frames, 3);
        assert_eq!(stats.dropped_frames, 2);
    }
}

#[cfg(test)]
mod compose_tests {
    use super::*;

    /// A Present puts composing off with the title's work, and shows the
    /// frame without waiting for it.
    #[test]
    fn composing_put_off_gives_the_frame_composing_at_once_does() {
        // (The driver refuses a device now and then while many tests each open
        // theirs.)
        let runner = (0..20)
            .find_map(|_| {
                ComputeRunner::new()
                    .inspect_err(|_| std::thread::sleep(std::time::Duration::from_millis(500)))
                    .ok()
            })
            .expect("Vulkan runner");
        let image = || {
            runner
                .create_image_2d(vk::Format::R8G8B8A8_UNORM, 8, 8, false, Default::default())
                .unwrap()
        };
        let (scene, hud, out) = (image(), image(), image());
        let show = |shade: u8, later: bool| {
            let base: Vec<u8> = (0..64u8).flat_map(|i| [i * 3, shade, 40, 255]).collect();
            let over: Vec<u8> = (0..64u8)
                .flat_map(|i| if i % 2 == 0 { [0; 4] } else { [128, 0, 0, 128] })
                .collect();
            runner.upload_image(&scene, &base).unwrap();
            runner.upload_image(&hud, &over).unwrap();
            let compose = || compose_planes(&runner, &[&scene, &hud], &out).unwrap();
            if later {
                runner.open_persistent_batch();
                runner.deferrable(compose);
                assert!(runner.batch_pending(), "it was submitted at once");
                runner.flush_batch_async().unwrap();
            } else {
                compose();
            }
            runner.read_image(&out, 256).unwrap()
        };
        let want = [show(10, false), show(200, false)];
        assert_ne!(want[0], want[1]);
        assert_eq!([show(10, true), show(200, true)], want);
        for i in [scene, hud, out] {
            runner.destroy_image(i);
        }
    }

    #[test]
    fn upscale_image_reuses_scratch_and_matches_bounds() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let src = runner
            .create_image_2d(
                vk::Format::R8G8B8A8_UNORM,
                16,
                16,
                false,
                Default::default(),
            )
            .unwrap();
        let dst = runner
            .create_image_2d(
                vk::Format::R8G8B8A8_UNORM,
                32,
                32,
                false,
                Default::default(),
            )
            .unwrap();
        let px: Vec<u8> = (0..(16 * 16))
            .flat_map(|i| [(i & 255) as u8, ((i * 7) & 255) as u8, 96, 255])
            .collect();
        runner.upload_image(&src, &px).unwrap();
        upscale_image(&runner, &src, &dst, 0.5).unwrap();
        let first_ptrs: [vk::Buffer; 3] = {
            let s = runner.upscale_scratch.lock().unwrap();
            [
                s[0].as_ref().unwrap().0.buffer,
                s[1].as_ref().unwrap().0.buffer,
                s[2].as_ref().unwrap().0.buffer,
            ]
        };
        upscale_image(&runner, &src, &dst, 0.5).unwrap();
        let second_ptrs: [vk::Buffer; 3] = {
            let s = runner.upscale_scratch.lock().unwrap();
            [
                s[0].as_ref().unwrap().0.buffer,
                s[1].as_ref().unwrap().0.buffer,
                s[2].as_ref().unwrap().0.buffer,
            ]
        };
        assert_eq!(first_ptrs, second_ptrs);
        let out = runner.read_image(&dst, 32 * 32 * 4).unwrap();
        assert_eq!(out.len(), 32 * 32 * 4);
        assert!(out.chunks_exact(4).all(|c| c[3] == 255));
        runner.destroy_image(src);
        runner.destroy_image(dst);
    }
}
