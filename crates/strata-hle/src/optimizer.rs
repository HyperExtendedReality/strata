//! Closed-loop adaptive FPS/LOD governor (`optimizer`).
//!
//! Tracks an exponential moving average (EMA) of frame times and adjusts a
//! bounded LOD / resolution scale factor (`0.50..=1.00`) with hysteresis so
//! GPU-bound titles stay near their target FPS without oscillation.

/// Configuration for [`AdaptiveGovernor`].
#[derive(Debug, Clone, Copy)]
pub struct GovernorConfig {
    pub target_fps: f32,
    pub min_scale: f32,
    pub max_scale: f32,
    pub step_down: f32,
    pub step_up: f32,
    pub ema_alpha: f32,
    /// Deadband fraction around target frame time (e.g. `0.08` = +/- 8%).
    pub deadband: f32,
}

impl Default for GovernorConfig {
    fn default() -> Self {
        Self {
            target_fps: 60.0,
            min_scale: 0.50,
            max_scale: 1.00,
            step_down: 0.05,
            step_up: 0.02,
            ema_alpha: 0.15,
            deadband: 0.08,
        }
    }
}

/// Closed-loop adaptive FPS/LOD governor.
#[derive(Debug, Clone)]
pub struct AdaptiveGovernor {
    cfg: GovernorConfig,
    ema_ms: f32,
    scale: f32,
    samples: u64,
}

impl AdaptiveGovernor {
    pub fn new(cfg: GovernorConfig) -> Self {
        let target_ms = 1000.0 / cfg.target_fps.max(1.0);
        Self {
            cfg,
            ema_ms: target_ms,
            scale: cfg.max_scale,
            samples: 0,
        }
    }

    /// Feed a newly completed frame duration in milliseconds and return the
    /// updated LOD/resolution scale factor.
    pub fn update(&mut self, frame_ms: f32) -> f32 {
        if !frame_ms.is_finite() || frame_ms <= 0.0 {
            return self.scale;
        }
        self.samples += 1;
        if self.samples == 1 {
            self.ema_ms = frame_ms;
        } else {
            self.ema_ms = self.cfg.ema_alpha * frame_ms + (1.0 - self.cfg.ema_alpha) * self.ema_ms;
        }

        let target_ms = 1000.0 / self.cfg.target_fps.max(1.0);
        let high = target_ms * (1.0 + self.cfg.deadband);
        let low = target_ms * (1.0 - self.cfg.deadband);

        if self.ema_ms > high {
            self.scale = (self.scale - self.cfg.step_down).max(self.cfg.min_scale);
        } else if self.ema_ms < low {
            self.scale = (self.scale + self.cfg.step_up).min(self.cfg.max_scale);
        }
        self.scale
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn ema_ms(&self) -> f32 {
        self.ema_ms
    }
}

/// Runtime `--perf` optimizer profile preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerfMode {
    Balanced,
    Perf,
    UltraPerf,
}

impl PerfMode {
    /// Returns a tuned [`GovernorConfig`] for this `--perf` preset.
    pub fn governor_config(self) -> GovernorConfig {
        match self {
            Self::Balanced => GovernorConfig::default(),
            Self::Perf => GovernorConfig {
                target_fps: 60.0,
                min_scale: 0.65,
                max_scale: 1.00,
                step_down: 0.06,
                step_up: 0.02,
                ema_alpha: 0.20,
                deadband: 0.06,
            },
            Self::UltraPerf => GovernorConfig {
                target_fps: 90.0,
                min_scale: 0.50,
                max_scale: 0.90,
                step_down: 0.08,
                step_up: 0.015,
                ema_alpha: 0.25,
                deadband: 0.05,
            },
        }
    }
}

/// Lock-free write-watch / dirty-epoch tracker for zero-contention runtime
/// optimization polling.
#[derive(Debug, Default)]
pub struct AtomicWatchTracker {
    dirty_epoch: std::sync::atomic::AtomicU64,
    observed_epoch: std::sync::atomic::AtomicU64,
}

impl AtomicWatchTracker {
    pub fn mark_dirty(&self) -> u64 {
        self.dirty_epoch
            .fetch_add(1, std::sync::atomic::Ordering::Release)
            + 1
    }

    /// Returns `true` if any dirty event occurred since the last `take_dirty`.
    pub fn take_dirty(&self) -> bool {
        let cur = self.dirty_epoch.load(std::sync::atomic::Ordering::Acquire);
        let prev = self
            .observed_epoch
            .swap(cur, std::sync::atomic::Ordering::AcqRel);
        cur != prev
    }
}

// ============================================================================
// Ghidra-Reconstructed RT-Gate / LOD Runtime Patches & CLI Config Helper (#41)
// ============================================================================

/// Primary and shadow render-flag RVAs (`FUN_141ca31f0`, `FUN_14522dda0`).
pub const RENDER_FLAGS_PRIMARY_RVA: usize = 0x076b_8fe0;
pub const RENDER_FLAGS_SHADOW_RVA: usize = 0x076b_8fe4;
/// Secondary/RT command-recording gate bit (`FUN_1408dfe20`).
pub const RT_QUEUE_GATE_BIT: u32 = 0x2000;

/// Dynamic workload reduction flag RVA (`FUN_1455b2210` -> `FUN_1427c15a0`).
pub const DYNAMIC_DOWNSCALE_ACTIVE_RVA: usize = 0x078a_9ba4;
/// Series S LOD step intervals RVA (`FUN_14402a770`): 3 x `f32`.
pub const LOD_STEP_INTERVALS_RVA: usize = 0x06c6_fa48;
pub const SERIES_S_LOD_STEPS: [f32; 3] = [1.0 / 30.0, 1.0 / 15.0, 1.5];

/// Half-rate branch patch site inside `FUN_143774630` (`test al, al; jnz +0x0a` -> `jmp +0x0a`).
pub const HALF_RATE_PATCH_RVA: usize = 0x0377_4647;
pub const HALF_RATE_STOCK_BYTES: [u8; 4] = [0x84, 0xc0, 0x75, 0x0a];
pub const HALF_RATE_PATCHED_BYTES: [u8; 4] = [0x84, 0xc0, 0xeb, 0x0a];

/// Pedestrian, traffic, and parked-vehicle density multiplier RVAs.
pub const DENSITY_FLOAT_RVAS: [usize; 6] = [
    0x0a4a_7d14,
    0x0a4a_7d18,
    0x0a4a_7d1c,
    0x0a4a_7d20,
    0x0a4a_7d24,
    0x0a4a_7d28,
];

/// CLI and environment configuration for `--perf` and `--adaptive-fps <N>`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeOptimizerConfig {
    pub perf_mode: bool,
    pub rt_gate_cut: bool,
    pub code_patches: bool,
    pub target_fps: u32,
}

impl RuntimeOptimizerConfig {
    /// Builds a [`RuntimeOptimizerConfig`] from `--perf` and `--adaptive-fps <N>`
    /// CLI flags (used by `strata-cli`).
    pub fn from_cli_flags(perf: bool, adaptive_fps: Option<u32>) -> Self {
        let target_fps = adaptive_fps
            .filter(|&f| (1..=240).contains(&f))
            .unwrap_or(if perf { 45 } else { 0 });
        Self {
            perf_mode: perf,
            rt_gate_cut: perf,
            code_patches: perf,
            target_fps,
        }
    }

    /// Reads configuration from `STRATA_*` (or legacy `STRATA_*`) environment variables.
    pub fn from_env() -> Self {
        let read_bool = |primary: &str, legacy: &str| {
            crate::envx::var(primary)
                .or_else(|_| crate::envx::var(legacy))
                .ok()
                .map(|v| v.trim() == "1")
        };
        let perf_mode = read_bool("STRATA_PERF_MODE", "STRATA_PERF_MODE").unwrap_or(false);
        let rt_gate_cut = read_bool("STRATA_OPT_RT_GATE", "STRATA_OPT_RT_GATE").unwrap_or(false);
        let code_patches =
            read_bool("STRATA_OPT_PATCHES", "STRATA_OPT_PATCHES").unwrap_or(perf_mode);
        let target_fps = crate::envx::var("STRATA_ADAPTIVE_FPS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&f| (1..=240).contains(&f))
            .unwrap_or(if perf_mode { 45 } else { 0 });
        Self {
            perf_mode,
            rt_gate_cut,
            code_patches,
            target_fps,
        }
    }

    /// Returns `true` if any runtime optimizer patch or governor is active.
    pub fn is_enabled(&self) -> bool {
        self.perf_mode || self.rt_gate_cut || self.code_patches || self.target_fps > 0
    }
}

/// Clears `RT_QUEUE_GATE_BIT` (`0x2000`) from a render-flags dword, returning
/// `(updated_flags, changed)`.
pub fn clear_rt_queue_gate_bit(flags: u32) -> (u32, bool) {
    if flags & RT_QUEUE_GATE_BIT != 0 {
        (flags & !RT_QUEUE_GATE_BIT, true)
    } else {
        (flags, false)
    }
}

/// Verifies `HALF_RATE_STOCK_BYTES` at `offset` in `image` and patches
/// `jnz +0x0a` (`0x75`) to `jmp +0x0a` (`0xeb`). Returns `Ok(true)` if patched,
/// `Ok(false)` if already patched, or `Err` on bounds/signature mismatch.
pub fn apply_half_rate_code_patch(image: &mut [u8], offset: usize) -> Result<bool, &'static str> {
    let end = offset.checked_add(4).ok_or("offset overflow")?;
    let slot = image
        .get_mut(offset..end)
        .ok_or("patch site out of bounds")?;
    if slot == HALF_RATE_PATCHED_BYTES {
        return Ok(false);
    }
    if slot != HALF_RATE_STOCK_BYTES {
        return Err("unexpected stock bytes at half-rate patch site");
    }
    slot[2] = 0xeb;
    Ok(true)
}

/// Closed-loop adaptive density & LOD controller driven by `live_fps_tenths`.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveDensityController {
    pub target_fps: u32,
    pub density_milli: u32,
    pub dynamic_downscale_active: bool,
    pub series_s_lod_active: bool,
}

impl AdaptiveDensityController {
    pub fn new(target_fps: u32) -> Self {
        Self {
            target_fps,
            density_milli: 550,
            dynamic_downscale_active: false,
            series_s_lod_active: false,
        }
    }

    /// Updates density/LOD state from `live_fps_tenths` (e.g. `450` = 45.0 FPS).
    /// Returns the new density float (`0.25..=0.85`).
    pub fn step(&mut self, live_fps_tenths: u32) -> f32 {
        if self.target_fps > 0 && live_fps_tenths > 0 {
            let target_tenths = self.target_fps * 10;
            if live_fps_tenths + 20 < target_tenths {
                self.density_milli = self.density_milli.saturating_sub(75).max(250);
                self.dynamic_downscale_active = true;
                self.series_s_lod_active = true;
            } else if live_fps_tenths > target_tenths + 40 {
                self.density_milli = (self.density_milli + 50).min(850);
                if self.density_milli >= 750 {
                    self.dynamic_downscale_active = false;
                }
            }
        }
        self.density_milli as f32 / 1000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn governor_steps_down_under_load_and_recovers_with_headroom() {
        let mut gov = AdaptiveGovernor::new(GovernorConfig::default());
        assert_eq!(gov.scale(), 1.0);

        // Sustained 30 ms frames (33 FPS vs 60 FPS target) -> steps down to min_scale
        for _ in 0..30 {
            gov.update(30.0);
        }
        assert!((gov.scale() - 0.50).abs() < 1e-5);

        // Sustained 10 ms frames (100 FPS) -> smoothly recovers to max_scale
        for _ in 0..60 {
            gov.update(10.0);
        }
        assert!((gov.scale() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn perf_mode_and_lock_free_watch_tracker() {
        let cfg = PerfMode::UltraPerf.governor_config();
        assert_eq!(cfg.target_fps, 90.0);
        let watch = AtomicWatchTracker::default();
        assert!(!watch.take_dirty());
        watch.mark_dirty();
        assert!(watch.take_dirty());
        assert!(!watch.take_dirty());
    }

    #[test]
    fn ghidra_rt_gate_half_rate_patch_and_cli_config_work() {
        let cfg = RuntimeOptimizerConfig::from_cli_flags(true, None);
        assert!(cfg.is_enabled());
        assert!(cfg.perf_mode && cfg.rt_gate_cut && cfg.code_patches);
        assert_eq!(cfg.target_fps, 45);

        let cfg2 = RuntimeOptimizerConfig::from_cli_flags(false, Some(60));
        assert!(cfg2.is_enabled());
        assert!(!cfg2.perf_mode);
        assert_eq!(cfg2.target_fps, 60);

        // RT queue gate bit 0x2000 cleared from 0xfe4f -> 0xde4f.
        assert_eq!(clear_rt_queue_gate_bit(0xfe4f), (0xde4f, true));
        assert_eq!(clear_rt_queue_gate_bit(0xde4f), (0xde4f, false));

        // Half-rate code patch is verified and idempotent.
        let mut img = vec![0u8; 16];
        img[4..8].copy_from_slice(&HALF_RATE_STOCK_BYTES);
        assert_eq!(apply_half_rate_code_patch(&mut img, 4), Ok(true));
        assert_eq!(&img[4..8], &HALF_RATE_PATCHED_BYTES);
        assert_eq!(apply_half_rate_code_patch(&mut img, 4), Ok(false));

        // Closed-loop density controller drops under low FPS and recovers above target.
        let mut ctrl = AdaptiveDensityController::new(60);
        let d1 = ctrl.step(300); // 30.0 FPS < 60 FPS
        assert!(d1 < 0.55);
        assert!(ctrl.dynamic_downscale_active);
        assert!(ctrl.series_s_lod_active);
        for _ in 0..10 {
            ctrl.step(700); // 70.0 FPS > 64.0 FPS
        }
        assert!(!ctrl.dynamic_downscale_active);
        assert!((ctrl.density_milli as f32 / 1000.0 - 0.85).abs() < 1e-5);
    }
}
