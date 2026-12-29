//! High-precision frame pacing and low-latency frame-start control.
//!
//! Provides:
//! - [`FrameStartMode`] (`STRATA_FRAME_START`: `off` | `present_timed` | `anti_lag` | `gpu_wait`)
//! - [`MenuFrameRate`] (`STRATA_MENU_FPS`: `off` | `30` | `60`)
//! - [`FramePacer`]: hybrid OS-sleep + 150 us spin-tail deadline pacer with an
//!   8-frame sliding-window sim-to-present latency estimator.
//! - [`TitleFramePacer`]: EMA-based anti-lag control law delimited by title
//!   frames (safe with frame generation) plus an optional `VK_AMD_anti_lag`
//!   driver hook when frame generation is inactive.

use std::ffi::{CStr, c_void};
use std::time::{Duration, Instant};

use ash::vk;

/// Spin-tail window before a frame deadline for sub-50 us wakeup precision.
pub const SPIN_TAIL_NS: u64 = 150_000;
const SPIN_TAIL: Duration = Duration::from_nanos(SPIN_TAIL_NS);
const SIM_WINDOW: usize = 8;

/// Raw Vulkan extension name for `VK_AMD_anti_lag`.
pub const VK_AMD_ANTI_LAG_NAME: &CStr = c"VK_AMD_anti_lag";

/// `VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD` (Vulkan spec: 1000476001).
const STRUCTURE_TYPE_ANTI_LAG_DATA_AMD: i32 = 1_000_476_001;
/// `VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD` (Vulkan spec: 1000476002).
const STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD: i32 = 1_000_476_002;
/// `VK_ANTI_LAG_MODE_ON_AMD` = 1.
const ANTI_LAG_MODE_ON_AMD: i32 = 1;
/// `VK_ANTI_LAG_STAGE_INPUT_AMD` = 0, `VK_ANTI_LAG_STAGE_PRESENT_AMD` = 1.
const ANTI_LAG_STAGE_INPUT_AMD: i32 = 0;
const ANTI_LAG_STAGE_PRESENT_AMD: i32 = 1;

#[repr(C)]
struct VkAntiLagPresentationInfoAMD {
    s_type: i32,
    p_next: *mut c_void,
    stage: i32,
    frame_index: u64,
}

#[repr(C)]
struct VkAntiLagDataAMD {
    s_type: i32,
    p_next: *const c_void,
    mode: i32,
    max_fps: u32,
    p_presentation_info: *const VkAntiLagPresentationInfoAMD,
}

type PfnVkAntiLagUpdateAMD =
    unsafe extern "system" fn(device: vk::Device, p_data: *const VkAntiLagDataAMD);

/// What gates the beginning of each title frame (`STRATA_FRAME_START`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameStartMode {
    #[default]
    Off,
    PresentTimed,
    AntiLag,
    GpuWait,
}

impl FrameStartMode {
    pub fn from_env() -> Self {
        Self::parse(crate::envx::var("STRATA_FRAME_START").ok().as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("present_timed" | "present-timed" | "timed") => Self::PresentTimed,
            Some("anti_lag" | "anti-lag" | "antilag") => Self::AntiLag,
            Some("gpu_wait" | "gpu-wait" | "wait") => Self::GpuWait,
            _ => Self::Off,
        }
    }
}

/// Optional frame-rate ceiling while in pause/map/settings menus (`STRATA_MENU_FPS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MenuFrameRate {
    #[default]
    Off,
    Fps30,
    Fps60,
}

impl MenuFrameRate {
    pub fn from_env() -> Self {
        Self::parse(crate::envx::var("STRATA_MENU_FPS").ok().as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("30") => Self::Fps30,
            Some("60") => Self::Fps60,
            _ => Self::Off,
        }
    }

    pub fn frame_interval(self) -> Option<Duration> {
        match self {
            Self::Off => None,
            Self::Fps30 => Some(Duration::from_nanos(33_333_333)),
            Self::Fps60 => Some(Duration::from_nanos(16_666_667)),
        }
    }
}

/// Sleeps until `target - SPIN_TAIL`, then busy-spins until `target`.
pub fn sleep_until_deadline(target: Instant) {
    let now = Instant::now();
    if now >= target {
        return;
    }
    let remaining = target - now;
    if remaining > SPIN_TAIL {
        std::thread::sleep(remaining - SPIN_TAIL);
    }
    while Instant::now() < target {
        std::hint::spin_loop();
    }
}

/// Hybrid deadline pacer with an 8-frame sliding-window sim-to-present estimator.
#[derive(Debug, Clone)]
pub struct FramePacer {
    target_interval: Option<Duration>,
    next_deadline: Option<Instant>,
    sim_samples_ns: [u64; SIM_WINDOW],
    sim_count: usize,
    sim_cursor: usize,
}

impl FramePacer {
    pub fn new(target_interval: Option<Duration>) -> Self {
        Self {
            target_interval,
            next_deadline: None,
            sim_samples_ns: [0; SIM_WINDOW],
            sim_count: 0,
            sim_cursor: 0,
        }
    }

    pub fn set_target_interval(&mut self, interval: Option<Duration>) {
        self.target_interval = interval;
        if interval.is_none() {
            self.next_deadline = None;
        }
    }

    /// Records the observed simulation-to-present duration for one frame.
    pub fn record_sim_to_present(&mut self, elapsed: Duration) {
        self.sim_samples_ns[self.sim_cursor] = elapsed.as_nanos().min(u64::MAX as u128) as u64;
        self.sim_cursor = (self.sim_cursor + 1) % SIM_WINDOW;
        self.sim_count = (self.sim_count + 1).min(SIM_WINDOW);
    }

    /// Mean simulation-to-present latency over the last up to 8 frames.
    pub fn estimated_sim_to_present(&self) -> Duration {
        if self.sim_count == 0 {
            return Duration::ZERO;
        }
        let sum: u128 = self.sim_samples_ns[..self.sim_count]
            .iter()
            .map(|&v| u128::from(v))
            .sum();
        Duration::from_nanos((sum / self.sim_count as u128) as u64)
    }

    /// Computes the next frame deadline on a fixed grid without accumulating drift.
    pub fn advance_deadline(&mut self, now: Instant) -> Option<Instant> {
        let interval = self.target_interval?;
        let next = match self.next_deadline {
            Some(prev) => {
                let candidate = prev + interval;
                if candidate > now {
                    candidate
                } else {
                    now + interval
                }
            }
            None => now + interval,
        };
        self.next_deadline = Some(next);
        Some(next)
    }

    /// Computes when to begin simulation so present lands near the next grid deadline.
    pub fn pace_sim_origin(&mut self, now: Instant) -> Option<Instant> {
        let deadline = self.advance_deadline(now)?;
        let lead = self.estimated_sim_to_present();
        Some(deadline.checked_sub(lead).unwrap_or(now).max(now))
    }

    /// Waits until the paced simulation origin for the next frame.
    pub fn wait_for_next_frame(&mut self) {
        let now = Instant::now();
        if let Some(target) = self.pace_sim_origin(now) {
            sleep_until_deadline(target);
        }
    }
}

/// Optional `VK_AMD_anti_lag` driver hook.
pub struct AmdAntiLagHook {
    device: vk::Device,
    update: PfnVkAntiLagUpdateAMD,
}

// SAFETY: `vk::Device` and the resolved function pointer are thread-safe to
// invoke when synchronized by the caller.
unsafe impl Send for AmdAntiLagHook {}
unsafe impl Sync for AmdAntiLagHook {}

impl AmdAntiLagHook {
    /// Resolves `vkAntiLagUpdateAMD` if `VK_AMD_anti_lag` was enabled on `device`.
    ///
    /// # Safety
    /// `device` must be a valid Vulkan device created from `instance` with
    /// `VK_AMD_anti_lag` enabled.
    pub unsafe fn load(instance: &ash::Instance, device: vk::Device) -> Option<Self> {
        let ptr = unsafe { instance.get_device_proc_addr(device, c"vkAntiLagUpdateAMD".as_ptr()) }?;
        // SAFETY: `vkAntiLagUpdateAMD` matches `PfnVkAntiLagUpdateAMD`.
        let update: PfnVkAntiLagUpdateAMD = unsafe { std::mem::transmute(ptr) };
        Some(Self { device, update })
    }

    pub fn mark_input(&self, frame_index: u64, max_fps: u32) {
        self.mark_stage(ANTI_LAG_STAGE_INPUT_AMD, frame_index, max_fps);
    }

    pub fn mark_present(&self, frame_index: u64, max_fps: u32) {
        self.mark_stage(ANTI_LAG_STAGE_PRESENT_AMD, frame_index, max_fps);
    }

    fn mark_stage(&self, stage: i32, frame_index: u64, max_fps: u32) {
        let pres = VkAntiLagPresentationInfoAMD {
            s_type: STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD,
            p_next: std::ptr::null_mut(),
            stage,
            frame_index,
        };
        let data = VkAntiLagDataAMD {
            s_type: STRUCTURE_TYPE_ANTI_LAG_DATA_AMD,
            p_next: std::ptr::null(),
            mode: ANTI_LAG_MODE_ON_AMD,
            max_fps,
            p_presentation_info: &pres,
        };
        // SAFETY: `self.device` is live and `data`/`pres` stay valid for the call.
        unsafe { (self.update)(self.device, &data) };
    }
}

/// Title-frame EMA anti-lag pacer (bounded control law safe under frame generation).
pub struct TitleFramePacer {
    pub mode: FrameStartMode,
    pub menu_fps: MenuFrameRate,
    pub frame_pacer: FramePacer,
    amd_hook: Option<AmdAntiLagHook>,
    ema_gpu_ns: f64,
    ema_cpu_ns: f64,
    samples: u64,
    frame_index: u64,
    last_begin: Option<Instant>,
}

impl TitleFramePacer {
    pub fn from_env(amd_hook: Option<AmdAntiLagHook>) -> Self {
        let mode = FrameStartMode::from_env();
        let menu_fps = MenuFrameRate::from_env();
        Self {
            mode,
            menu_fps,
            frame_pacer: FramePacer::new(None),
            amd_hook,
            ema_gpu_ns: 0.0,
            ema_cpu_ns: 0.0,
            samples: 0,
            frame_index: 0,
            last_begin: None,
        }
    }

    /// Computes bounded anti-lag delay before starting a new frame when GPU time
    /// exceeds CPU time (keeping the CPU just ahead of the GPU without queueing).
    pub fn compute_anti_lag_wait(&self) -> Duration {
        if self.samples < 4 || self.ema_gpu_ns <= self.ema_cpu_ns {
            return Duration::ZERO;
        }
        // Leave a 0.75 ms safety margin so the GPU never starves.
        const MARGIN_NS: f64 = 750_000.0;
        const MAX_WAIT_NS: f64 = 16_000_000.0;
        let excess = (self.ema_gpu_ns - self.ema_cpu_ns - MARGIN_NS).clamp(0.0, MAX_WAIT_NS);
        Duration::from_nanos(excess as u64)
    }

    /// Called at the beginning of a title frame.
    pub fn begin_frame(&mut self, frame_gen_active: bool, max_fps: u32) {
        self.frame_index = self.frame_index.wrapping_add(1);
        match self.mode {
            FrameStartMode::Off => {}
            FrameStartMode::PresentTimed => {
                self.frame_pacer.wait_for_next_frame();
            }
            FrameStartMode::AntiLag => {
                if !frame_gen_active && let Some(ref hook) = self.amd_hook {
                    hook.mark_input(self.frame_index, max_fps);
                } else {
                    let wait = self.compute_anti_lag_wait();
                    if !wait.is_zero() {
                        sleep_until_deadline(Instant::now() + wait);
                    }
                }
            }
            FrameStartMode::GpuWait => {}
        }
        self.last_begin = Some(Instant::now());
    }

    /// Called right before `vkQueuePresentKHR` with observed CPU and GPU frame durations.
    pub fn end_frame(
        &mut self,
        cpu_duration: Duration,
        gpu_duration: Duration,
        frame_gen_active: bool,
        max_fps: u32,
    ) {
        const ALPHA: f64 = 0.125;
        let cpu_ns = cpu_duration.as_nanos() as f64;
        let gpu_ns = gpu_duration.as_nanos() as f64;
        if self.samples == 0 {
            self.ema_cpu_ns = cpu_ns;
            self.ema_gpu_ns = gpu_ns;
        } else {
            self.ema_cpu_ns = self.ema_cpu_ns * (1.0 - ALPHA) + cpu_ns * ALPHA;
            self.ema_gpu_ns = self.ema_gpu_ns * (1.0 - ALPHA) + gpu_ns * ALPHA;
        }
        self.samples += 1;
        if let Some(begin) = self.last_begin {
            self.frame_pacer.record_sim_to_present(begin.elapsed());
        }
        if self.mode == FrameStartMode::AntiLag
            && !frame_gen_active
            && let Some(ref hook) = self.amd_hook
        {
            hook.mark_present(self.frame_index, max_fps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsers_handle_defaults_and_aliases() {
        assert_eq!(FrameStartMode::parse(None), FrameStartMode::Off);
        assert_eq!(
            FrameStartMode::parse(Some("present_timed")),
            FrameStartMode::PresentTimed
        );
        assert_eq!(
            FrameStartMode::parse(Some("ANTI-LAG")),
            FrameStartMode::AntiLag
        );
        assert_eq!(
            FrameStartMode::parse(Some("gpu_wait")),
            FrameStartMode::GpuWait
        );

        assert_eq!(MenuFrameRate::parse(None), MenuFrameRate::Off);
        assert_eq!(MenuFrameRate::parse(Some("30")), MenuFrameRate::Fps30);
        assert_eq!(MenuFrameRate::parse(Some("60")), MenuFrameRate::Fps60);
        assert!(MenuFrameRate::Fps30.frame_interval().is_some());
        assert!(MenuFrameRate::Off.frame_interval().is_none());
    }

    #[test]
    fn frame_pacer_estimates_sim_latency_and_advances_grid() {
        let mut pacer = FramePacer::new(Some(Duration::from_millis(16)));
        assert_eq!(pacer.estimated_sim_to_present(), Duration::ZERO);
        for ms in [4, 6, 4, 6] {
            pacer.record_sim_to_present(Duration::from_millis(ms));
        }
        assert_eq!(pacer.estimated_sim_to_present(), Duration::from_millis(5));

        let t0 = Instant::now();
        let d1 = pacer.advance_deadline(t0).unwrap();
        let d2 = pacer.advance_deadline(t0).unwrap();
        assert_eq!(d2 - d1, Duration::from_millis(16));
    }

    #[test]
    fn title_frame_pacer_ema_clamps_wait_safely() {
        let mut pacer = TitleFramePacer::from_env(None);
        pacer.mode = FrameStartMode::AntiLag;
        assert_eq!(pacer.compute_anti_lag_wait(), Duration::ZERO);
        for _ in 0..8 {
            pacer.end_frame(Duration::from_millis(4), Duration::from_millis(12), true, 0);
        }
        let wait = pacer.compute_anti_lag_wait();
        // ~12ms - 4ms - 0.75ms margin = ~7.25ms
        assert!(wait >= Duration::from_millis(6) && wait <= Duration::from_millis(8));
    }
}
