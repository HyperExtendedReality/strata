//! `PresentX` Frame-Pacing Clock, Atomic Disk `VkPipelineCache`, & No-API
//! `VK_KHR_dynamic_rendering` Presenter.
//!
//! Ensures every console frame-event type due at a deadline fires together
//! (preventing the black-screen hang seen in XCL when only one event type
//! fired per deadline), and persists Vulkan pipeline caches via atomic
//! temp-file rename (avoiding strata-fork's mapped-file device loss).

use std::path::Path;

/// Save raw `VkPipelineCache` bytes atomically (write `.tmp` then rename) so a
/// live mapped cache file is never overwritten in place.
pub fn save_pipeline_cache_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    write_atomic(path, data)
}

pub fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let result = std::fs::write(&tmp, data).and_then(|()| std::fs::rename(&tmp, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

pub fn load_pipeline_cache(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_default()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameEventKind {
    Origin = 0,
    Present = 1,
    CustomType2 = 2,
}

#[derive(Debug, Clone, Copy)]
pub struct ScheduledFrameEvent {
    pub kind: FrameEventKind,
    pub due_tick: u64,
    pub fired: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameWaitOutcome {
    pub target_tick: u64,
    pub sleep_duration: std::time::Duration,
    pub overrun_catch_up: bool,
}

#[derive(Debug)]
pub struct FramePacingClock {
    pub current_tick: u64,
    pub target_fps: u32,
    pub presented_frames: u64,
    pub overrun_catch_ups: u64,
    events: Vec<ScheduledFrameEvent>,
}

impl FramePacingClock {
    pub fn new(target_fps: u32) -> Self {
        Self {
            current_tick: 0,
            target_fps: target_fps.max(1),
            presented_frames: 0,
            overrun_catch_ups: 0,
            events: Vec::new(),
        }
    }

    /// Duration of one pacing tick at `target_fps`.
    pub fn tick_interval(&self) -> std::time::Duration {
        let fps = u64::from(self.target_fps.max(1));
        std::time::Duration::from_nanos(1_000_000_000 / fps)
    }

    /// Computes how long a frame wait should sleep given `elapsed_since_origin`
    /// and the caller's wait `limit`.
    ///
    /// Overrun catch-up: when the previous frame overran one or more ticks past
    /// `self.current_tick` and the caller issued a blocking wait (`limit >= wait`),
    /// return immediately on the already-elapsed tick (`tick -= 1`, `wait = ZERO`)
    /// instead of sleeping a full extra ~16.7 ms interval. Short polls
    /// (`limit < wait`) remain unchanged.
    pub fn compute_frame_wait(
        &mut self,
        elapsed_since_origin: std::time::Duration,
        limit: std::time::Duration,
    ) -> FrameWaitOutcome {
        let interval_ns = self.tick_interval().as_nanos().max(1);
        let elapsed_ticks = (elapsed_since_origin.as_nanos() / interval_ns) as u64;
        let mut tick = elapsed_ticks.saturating_add(1);
        let next_deadline_ns = u128::from(tick).saturating_mul(interval_ns);
        let wait_ns = next_deadline_ns.saturating_sub(elapsed_since_origin.as_nanos());
        let mut wait = std::time::Duration::from_nanos(wait_ns.min(u128::from(u64::MAX)) as u64);

        let overran = elapsed_ticks > self.current_tick;
        if overran && limit >= wait {
            tick = tick.saturating_sub(1);
            wait = std::time::Duration::ZERO;
            self.overrun_catch_ups = self.overrun_catch_ups.saturating_add(1);
            return FrameWaitOutcome {
                target_tick: tick,
                sleep_duration: wait,
                overrun_catch_up: true,
            };
        }

        FrameWaitOutcome {
            target_tick: tick,
            sleep_duration: wait.min(limit),
            overrun_catch_up: false,
        }
    }

    pub fn schedule(&mut self, kind: FrameEventKind, due_tick: u64) {
        self.events.push(ScheduledFrameEvent {
            kind,
            due_tick,
            fired: false,
        });
    }

    /// Advance the clock to `tick` and fire **all** event kinds due at or before `tick`.
    pub fn advance_and_fire(&mut self, tick: u64) -> Vec<FrameEventKind> {
        self.current_tick = self.current_tick.max(tick);
        let mut fired = Vec::new();
        for ev in &mut self.events {
            if !ev.fired && ev.due_tick <= self.current_tick {
                ev.fired = true;
                fired.push(ev.kind);
            }
        }
        self.events.retain(|e| !e.fired);
        fired
    }

    pub fn record_present_x(&mut self) -> u64 {
        self.presented_frames += 1;
        self.presented_frames
    }
}

/// Color space negotiated for Flip-Model / HDR10 swapchain presentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentColorSpace {
    SdrSrgb,
    Hdr10St2084,
    ScRgbLinear,
}

impl PresentColorSpace {
    /// Returns true if HDR10 / scRGB presentation is requested via `STRATA_HDR=1`.
    pub fn hdr_requested_from_env() -> bool {
        matches!(
            crate::envx::var("STRATA_HDR")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "on" | "yes")
        )
    }
}

/// Native PC Flip-Model presentation mode (maps DXGI Flip-Discard/Sequential
/// semantics onto Vulkan `VkPresentModeKHR`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlipModelPresentMode {
    FlipDiscardTearing,
    FlipDiscardMailbox,
    FlipSequentialVSync,
}

impl FlipModelPresentMode {
    pub const fn allows_tearing(self) -> bool {
        matches!(self, Self::FlipDiscardTearing)
    }

    pub const fn to_vk(self) -> ash::vk::PresentModeKHR {
        match self {
            Self::FlipDiscardTearing => ash::vk::PresentModeKHR::IMMEDIATE,
            Self::FlipDiscardMailbox => ash::vk::PresentModeKHR::MAILBOX,
            Self::FlipSequentialVSync => ash::vk::PresentModeKHR::FIFO,
        }
    }

    pub fn select(supported: &[ash::vk::PresentModeKHR], vsync: bool) -> Self {
        if vsync {
            Self::FlipSequentialVSync
        } else if supported.contains(&ash::vk::PresentModeKHR::IMMEDIATE) {
            Self::FlipDiscardTearing
        } else if supported.contains(&ash::vk::PresentModeKHR::MAILBOX) {
            Self::FlipDiscardMailbox
        } else {
            Self::FlipSequentialVSync
        }
    }
}

/// Enumerated host display mode for Flip-Model / HDR10 negotiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostDisplayMode {
    pub width: u32,
    pub height: u32,
    pub refresh_hz: u32,
    pub bits_per_pixel: u32,
    pub color_space: PresentColorSpace,
}

/// Enumerate the active host display mode(s). On Windows this queries
/// `EnumDisplaySettingsW(NULL, ENUM_CURRENT_SETTINGS, ...)`; on other
/// platforms it returns a sensible desktop fallback.
pub fn enumerate_host_display_modes() -> Vec<HostDisplayMode> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct DevModeW {
            dm_device_name: [u16; 32],
            dm_spec_version: u16,
            dm_driver_version: u16,
            dm_size: u16,
            dm_driver_extra: u16,
            dm_fields: u32,
            _union: [u8; 16],
            dm_color: i16,
            dm_duplex: i16,
            dm_y_resolution: i16,
            dm_tt_option: i16,
            dm_collate: i16,
            dm_form_name: [u16; 32],
            dm_log_pixels: u16,
            dm_bits_per_pel: u32,
            dm_pels_width: u32,
            dm_pels_height: u32,
            dm_display_flags: u32,
            dm_display_frequency: u32,
            dm_icm_method: u32,
            dm_icm_intent: u32,
            dm_media_type: u32,
            dm_dither_type: u32,
            dm_reserved1: u32,
            dm_reserved2: u32,
            dm_panning_width: u32,
            dm_panning_height: u32,
        }
        const ENUM_CURRENT_SETTINGS: u32 = 0xFFFF_FFFF;
        unsafe extern "system" {
            fn EnumDisplaySettingsW(
                device_name: *const u16,
                mode_num: u32,
                dev_mode: *mut DevModeW,
            ) -> i32;
        }
        let mut dm: DevModeW = unsafe { std::mem::zeroed() };
        dm.dm_size = std::mem::size_of::<DevModeW>() as u16;
        let ok = unsafe { EnumDisplaySettingsW(std::ptr::null(), ENUM_CURRENT_SETTINGS, &mut dm) };
        if ok != 0 && dm.dm_pels_width > 0 && dm.dm_pels_height > 0 {
            let color_space = if PresentColorSpace::hdr_requested_from_env() {
                PresentColorSpace::Hdr10St2084
            } else {
                PresentColorSpace::SdrSrgb
            };
            return vec![HostDisplayMode {
                width: dm.dm_pels_width,
                height: dm.dm_pels_height,
                refresh_hz: dm.dm_display_frequency.max(60),
                bits_per_pixel: dm.dm_bits_per_pel.max(32),
                color_space,
            }];
        }
    }
    vec![HostDisplayMode {
        width: 1920,
        height: 1080,
        refresh_hz: 60,
        bits_per_pixel: 32,
        color_space: PresentColorSpace::SdrSrgb,
    }]
}

/// Captured screenshot payload produced by [`IdleScreenshotCapture`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub frame_index: u64,
    pub color_space: PresentColorSpace,
    pub rgba: Vec<u8>,
}

/// Zero-cost idle screenshot capture gate.
///
/// When idle (`armed == false`), the presenter hot path executes a single
/// `AtomicBool::load(Ordering::Relaxed)` and performs zero allocations or
/// GPU readbacks. Calling [`request_capture`] arms the gate for the next
/// presented frame.
#[derive(Debug, Default)]
pub struct IdleScreenshotCapture {
    armed: std::sync::atomic::AtomicBool,
    last_frame: std::sync::Mutex<Option<CapturedFrame>>,
}

impl IdleScreenshotCapture {
    pub fn new() -> Self {
        Self::default()
    }

    /// Arm a one-shot screenshot capture for the next present.
    pub fn request_capture(&self) {
        self.armed.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Zero-cost check on the present hot path.
    #[inline]
    pub fn is_armed(&self) -> bool {
        self.armed.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Invoked by the presenter only when [`is_armed`] is true. Atomically
    /// disarms the gate and invokes `capture_fn` to produce the frame bytes.
    pub fn capture_if_armed<F>(
        &self,
        width: u32,
        height: u32,
        frame_index: u64,
        color_space: PresentColorSpace,
        capture_fn: F,
    ) -> bool
    where
        F: FnOnce() -> Vec<u8>,
    {
        if !self.armed.swap(false, std::sync::atomic::Ordering::AcqRel) {
            return false;
        }
        let rgba = capture_fn();
        let mut guard = self.last_frame.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(CapturedFrame {
            width,
            height,
            frame_index,
            color_space,
            rgba,
        });
        true
    }

    /// Retrieve and clear the most recently captured screenshot, if any.
    pub fn take_completed(&self) -> Option<CapturedFrame> {
        let mut guard = self.last_frame.lock().unwrap_or_else(|e| e.into_inner());
        guard.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fires_all_event_types_sharing_the_same_deadline() {
        let mut clock = FramePacingClock::new(30);
        clock.schedule(FrameEventKind::Origin, 100);
        clock.schedule(FrameEventKind::CustomType2, 100);
        clock.schedule(FrameEventKind::Present, 120);

        let fired = clock.advance_and_fire(100);
        assert_eq!(
            fired,
            vec![FrameEventKind::Origin, FrameEventKind::CustomType2]
        );

        let fired2 = clock.advance_and_fire(120);
        assert_eq!(fired2, vec![FrameEventKind::Present]);
        assert_eq!(clock.record_present_x(), 1);
    }

    #[test]
    fn base_plane_fallback_drops_presenter_lock_before_recursing() {
        let presenter = BasePlaneFallbackPresenter::new(0x1000);
        // Presenting an unmapped overlay plane falls back to base plane 0x1000
        // without deadlocking on the internal Mutex.
        let presented_va = presenter.present_plane(0x2000, false);
        assert_eq!(presented_va, Some(0x1000));
        assert_eq!(presenter.fallback_count(), 1);
        assert_eq!(presenter.present_count(), 1);
    }

    #[test]
    fn frame_wait_overrun_catches_up_on_blocking_wait_but_preserves_short_poll() {
        let mut clock = FramePacingClock::new(60); // ~16.666 ms per tick
        clock.current_tick = 1;

        // No overrun: at 25 ms (elapsed_ticks = 1 == current_tick), blocking wait sleeps ~8.33 ms for tick 2.
        let on_time = clock.compute_frame_wait(
            std::time::Duration::from_millis(25),
            std::time::Duration::from_secs(1),
        );
        assert!(!on_time.overrun_catch_up);
        assert_eq!(on_time.target_tick, 2);
        assert!(on_time.sleep_duration > std::time::Duration::from_millis(7));

        // Overrun: frame took 38 ms (elapsed_ticks = 2 > current_tick = 1).
        // Short poll (limit = 1 ms < ~12 ms wait) must NOT catch up early.
        let short_poll = clock.compute_frame_wait(
            std::time::Duration::from_millis(38),
            std::time::Duration::from_millis(1),
        );
        assert!(!short_poll.overrun_catch_up);
        assert_eq!(short_poll.target_tick, 3);
        assert_eq!(
            short_poll.sleep_duration,
            std::time::Duration::from_millis(1)
        );

        // Blocking wait (limit = 1 s >= wait) returns immediately on the elapsed tick (2) with ZERO sleep.
        let catch_up = clock.compute_frame_wait(
            std::time::Duration::from_millis(38),
            std::time::Duration::from_secs(1),
        );
        assert!(catch_up.overrun_catch_up);
        assert_eq!(catch_up.target_tick, 2);
        assert_eq!(catch_up.sleep_duration, std::time::Duration::ZERO);
        assert_eq!(clock.overrun_catch_ups, 1);
    }
}

/// Presenter wrapper that explicitly drops its lock guard (never a reference)
/// before invoking recursive base-plane fallback presentation (G3).
#[derive(Debug)]
pub struct BasePlaneFallbackPresenter {
    state: std::sync::Mutex<PresenterPlaneState>,
}

#[derive(Debug)]
struct PresenterPlaneState {
    base_plane_va: u64,
    present_count: u64,
    fallback_count: u64,
}

impl BasePlaneFallbackPresenter {
    pub fn new(base_plane_va: u64) -> Self {
        Self {
            state: std::sync::Mutex::new(PresenterPlaneState {
                base_plane_va,
                present_count: 0,
                fallback_count: 0,
            }),
        }
    }

    /// Presents `plane_va`. If `plane_ready` is false and `plane_va` differs from
    /// the base plane, drops the mutex guard before recursively presenting the
    /// base plane to avoid a self-deadlock.
    pub fn present_plane(&self, plane_va: u64, plane_ready: bool) -> Option<u64> {
        let fallback_va = {
            let mut guard = self.state.lock().unwrap();
            if plane_ready {
                guard.present_count += 1;
                return Some(plane_va);
            }
            if plane_va != guard.base_plane_va {
                guard.fallback_count += 1;
                Some(guard.base_plane_va)
            } else {
                None
            }
            // `guard` is dropped here before any recursive call.
        };
        if let Some(base_va) = fallback_va {
            return self.present_plane(base_va, true);
        }
        None
    }

    pub fn present_count(&self) -> u64 {
        self.state.lock().unwrap().present_count
    }

    pub fn fallback_count(&self) -> u64 {
        self.state.lock().unwrap().fallback_count
    }
}

/// Clamps a title's swapchain dimensions to fit within the host monitor
/// `(monitor_w, monitor_h)` while preserving aspect ratio and rounding down
/// to even dimensions so `IMMEDIATE` VRR tearing stays active.
pub fn fit_swapchain_to_monitor(
    title_w: u32,
    title_h: u32,
    monitor_w: u32,
    monitor_h: u32,
) -> (u32, u32) {
    if title_w == 0 || title_h == 0 || monitor_w == 0 || monitor_h == 0 {
        return (title_w, title_h);
    }
    if title_w <= monitor_w && title_h <= monitor_h {
        return (title_w, title_h);
    }
    let scale_w = f64::from(monitor_w) / f64::from(title_w);
    let scale_h = f64::from(monitor_h) / f64::from(title_h);
    let scale = scale_w.min(scale_h);
    let fit_w = ((f64::from(title_w) * scale).floor() as u32).min(monitor_w);
    let fit_h = ((f64::from(title_h) * scale).floor() as u32).min(monitor_h);
    let even_w = (fit_w & !1).max(2.min(monitor_w));
    let even_h = (fit_h & !1).max(2.min(monitor_h));
    (even_w, even_h)
}

#[cfg(test)]
mod vrr_fit_tests {
    use super::fit_swapchain_to_monitor;

    #[test]
    fn fit_swapchain_to_monitor_preserves_aspect_and_even_dims() {
        assert_eq!(
            fit_swapchain_to_monitor(1920, 1080, 2560, 1440),
            (1920, 1080)
        );
        assert_eq!(
            fit_swapchain_to_monitor(3840, 2160, 2560, 1440),
            (2560, 1440)
        );
        assert_eq!(
            fit_swapchain_to_monitor(3840, 2160, 1920, 1080),
            (1920, 1080)
        );
        let (w, h) = fit_swapchain_to_monitor(3840, 1600, 1920, 1080);
        assert_eq!((w, h), (1920, 800));
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
    }
}
