//! Motion-compensated frame interpolation using the shared BDA pipeline layout.

use crate::context::GpuError;
use crate::runner::{BdaBuffer, ComputeRunner};

/// Generates one frame between two equally sized, packed RGBA8 linear-color
/// buffers. Each output pixel has one [dx, dy] motion vector in pixel units
/// directed from its previous-frame sample toward its current-frame sample.
/// An invalid (nonfinite) vector selects the nearer source frame at that pixel.
/// The caller supplies distinct output storage and synchronizes any GPU producers.
pub fn interpolate_frame(
    runner: &ComputeRunner,
    previous: &BdaBuffer,
    current: &BdaBuffer,
    motion: &BdaBuffer,
    output: &mut BdaBuffer,
    extent: [u32; 2],
    phase: f32,
) -> Result<(), GpuError> {
    let [width, height] = extent;
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0
        || pixels > u64::from(u32::MAX)
        || !(0.0..=1.0).contains(&phase)
        || previous.size < pixels * 4
        || current.size < pixels * 4
        || output.size < pixels * 4
        || motion.size < pixels * 8
        || [previous.bda, current.bda, motion.bda].contains(&output.bda)
    {
        return Err(GpuError::Unsupported(
            "invalid frame interpolation buffers, extent, or phase",
        ));
    }
    let mut push = [0u8; 44];
    for (slot, address) in
        push[..32]
            .chunks_exact_mut(8)
            .zip([previous.bda, current.bda, motion.bda, output.bda])
    {
        slot.copy_from_slice(&address.to_le_bytes());
    }
    push[32..36].copy_from_slice(&width.to_le_bytes());
    push[36..40].copy_from_slice(&height.to_le_bytes());
    push[40..44].copy_from_slice(&phase.to_le_bytes());
    static CACHED: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
    let (hash, words) =
        crate::passes::cached_spirv(&CACHED, strata_runtime_shaders::FRAME_INTERPOLATE_SPV);
    runner.dispatch_internal_spirv_hashed(
        hash,
        words,
        &push,
        [width.div_ceil(8), height.div_ceil(8), 1],
    )
}

/// Live Frame Generation controller managing HUD-less plane capture, Bink
/// movie-gate suspension, resize survival, and native vs. displayed FPS.
#[derive(Debug, Clone)]
pub struct FrameGenController {
    pub enabled: bool,
    pub multiplier: u32,
    pub hudless_captured: bool,
    pub movie_gate_suspended: bool,
    pub extent: [u32; 2],
    pub history_valid: bool,
    pub native_fps: f64,
    pub displayed_fps: f64,
    pub native_presents: u64,
    pub generated_presents: u64,
    pub dropped_presents: u64,
    pub hysteresis_suspended: bool,
    below_threshold_since_ms: Option<u64>,
    above_threshold_since_ms: Option<u64>,
}

impl Default for FrameGenController {
    fn default() -> Self {
        Self {
            enabled: false,
            multiplier: 2,
            hudless_captured: false,
            movie_gate_suspended: false,
            extent: [0, 0],
            history_valid: false,
            native_fps: 0.0,
            displayed_fps: 0.0,
            native_presents: 0,
            generated_presents: 0,
            dropped_presents: 0,
            hysteresis_suspended: false,
            below_threshold_since_ms: None,
            above_threshold_since_ms: None,
        }
    }
}

impl FrameGenController {
    /// Initializes from `STRATA_FRAME_GEN` (`1` / `2`..=`6` enables FG) and
    /// `STRATA_FRAMEGEN_FRAMES` (multi-frame-gen
    /// multiplier `1..=4`, Item 1.8).
    pub fn from_env() -> Self {
        Self::from_lookup(|k| crate::envx::var(k).ok())
    }

    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let mut ctrl = Self::default();
        if let Some(val) = get("STRATA_FRAME_GEN") {
            let trimmed = val.trim();
            if let Ok(mult) = trimmed.parse::<u32>() {
                if mult >= 1 {
                    ctrl.enabled = true;
                    ctrl.multiplier = mult.clamp(2, 6);
                }
            } else if trimmed.eq_ignore_ascii_case("on") || trimmed.eq_ignore_ascii_case("true") {
                ctrl.enabled = true;
            }
        }
        if let Some(frames) = crate::framegen::framegen_frames_override_from(&get) {
            ctrl.multiplier = frames;
            if frames >= 2 {
                ctrl.enabled = true;
            }
        }
        ctrl
    }

    pub fn set_movie_active(&mut self, active: bool) {
        if active && !self.movie_gate_suspended {
            self.movie_gate_suspended = true;
            self.history_valid = false;
        } else if !active && self.movie_gate_suspended {
            self.movie_gate_suspended = false;
            self.history_valid = false;
        }
    }

    /// Keeps FG alive across live window resizes by invalidating history for 1 frame.
    pub fn on_resize(&mut self, width: u32, height: u32) {
        if self.extent != [width, height] {
            self.extent = [width, height];
            self.history_valid = false;
        }
    }

    /// Updates the 1-second-dip / 2-second-recovery FPS hysteresis guard
    /// around [`MIN_REAL_FPS_FOR_FG`], preventing rapid FG toggle stutter.
    /// Returns `true` if frame generation is permitted by hysteresis.
    pub fn update_fps_hysteresis(&mut self, real_fps: f32, now_ms: u64) -> bool {
        const DIP_SUSPEND_MS: u64 = 1_000;
        const RECOVER_RESUME_MS: u64 = 2_000;
        if real_fps < MIN_REAL_FPS_FOR_FG {
            self.above_threshold_since_ms = None;
            let start = *self.below_threshold_since_ms.get_or_insert(now_ms);
            if now_ms.saturating_sub(start) >= DIP_SUSPEND_MS {
                self.hysteresis_suspended = true;
                self.history_valid = false;
            }
        } else {
            self.below_threshold_since_ms = None;
            if self.hysteresis_suspended {
                let start = *self.above_threshold_since_ms.get_or_insert(now_ms);
                if now_ms.saturating_sub(start) >= RECOVER_RESUME_MS {
                    self.hysteresis_suspended = false;
                    self.above_threshold_since_ms = None;
                }
            }
        }
        !self.hysteresis_suspended
    }

    pub fn can_generate_frame(&self) -> bool {
        self.enabled
            && !self.movie_gate_suspended
            && !self.hysteresis_suspended
            && self.hudless_captured
            && self.history_valid
    }

    pub fn mark_hudless_captured(&mut self, captured: bool) {
        self.hudless_captured = captured;
        if !captured {
            self.history_valid = false;
        }
    }

    pub fn native_fps(&self) -> f64 {
        self.native_fps
    }

    pub fn displayed_fps(&self) -> f64 {
        self.displayed_fps
    }

    pub fn record_present(&mut self, native_fps: f64, generated_frames: u32) {
        self.native_fps = native_fps;
        self.displayed_fps = native_fps * f64::from(1 + generated_frames);
        self.native_presents = self.native_presents.saturating_add(1);
        self.generated_presents = self
            .generated_presents
            .saturating_add(u64::from(generated_frames));
        if self.hudless_captured
            && !self.movie_gate_suspended
            && self.extent[0] > 0
            && self.extent[1] > 0
        {
            self.history_valid = true;
        }
    }

    pub fn record_dropped_present(&mut self) {
        self.dropped_presents = self.dropped_presents.saturating_add(1);
    }

    /// Gate frame generation on a detected scene cut by invalidating history for 1 frame.
    pub fn on_scene_cut(&mut self) {
        self.history_valid = false;
    }

    pub fn present_counts(&self) -> (u64, u64, u64) {
        (
            self.native_presents,
            self.generated_presents,
            self.dropped_presents,
        )
    }

    /// Coordinates the HUD-less pre-compose snapshot and returns whether
    /// `interpolate_frame()` should dispatch a generated frame this present.
    pub fn plan_present_step(&mut self, hudless_available: bool) -> bool {
        self.mark_hudless_captured(hudless_available);
        self.can_generate_frame()
    }

    /// Formats the dual native/displayed FPS readout for HUD / window title.
    pub fn format_dual_fps(&self) -> String {
        if self.enabled && !self.movie_gate_suspended {
            format!("{:.0} / {:.0} FPS", self.native_fps, self.displayed_fps)
        } else {
            format!("{:.0} FPS", self.native_fps)
        }
    }
}

/// Section 11 invariant: do NOT enable FSR3 FrameGen below ~15 real fps (Item 46).
pub const MIN_REAL_FPS_FOR_FG: f32 = 15.0;

/// Returns `true` if real FPS is high enough for smooth frame generation.
pub fn fg_real_fps_sufficient(real_fps: f32) -> bool {
    real_fps >= MIN_REAL_FPS_FOR_FG
}

/// Optional Reflex/FG FPS pacing cap (`STRATA_FG_LIMIT_FPS`, Item 46).
pub fn fg_limit_fps() -> Option<f32> {
    crate::envx::var("STRATA_FG_LIMIT_FPS")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|&f| f > 0.0)
}

/// Selects the largest G-buffer pass per frame, ignoring 960x960 probe passes (Item 46).
pub fn select_largest_gbuffer_pass(passes: &[(u32, u32)]) -> Option<usize> {
    passes
        .iter()
        .enumerate()
        .filter(|&(_, &(w, h))| !(w == 960 && h == 960))
        .max_by_key(|&(_, &(w, h))| u64::from(w) * u64::from(h))
        .map(|(idx, _)| idx)
}

/// Camera parameters extracted from the title's projection/view constant buffers
/// for FSR 3/4 Frame Generation and DLSS-G optical flow (U1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedCameraParams {
    pub near_plane: f32,
    pub far_plane: f32,
    pub vertical_fov_rad: f32,
    pub aspect_ratio: f32,
    pub jitter: [f32; 2],
    pub reversed_z: bool,
}

impl ExtractedCameraParams {
    /// Extracts near/far planes, vertical FOV, and aspect ratio from a standard
    /// column-major perspective projection matrix (`m[col][row]`).
    /// Supports both standard-Z and reversed-Z projections.
    pub fn from_projection_matrix(m: [[f32; 4]; 4], jitter: [f32; 2]) -> Option<Self> {
        let m00 = m[0][0].abs();
        let m11 = m[1][1].abs();
        if !m00.is_finite() || !m11.is_finite() || m00 < 1e-6 || m11 < 1e-6 {
            return None;
        }
        let vertical_fov_rad = 2.0 * (1.0 / m11).atan();
        let aspect_ratio = m11 / m00;
        let a = m[2][2];
        let b = m[3][2];
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        // Reversed-Z infinite far: a == 0, b == near
        let (near_plane, far_plane, reversed_z) = if a.abs() < 1e-6 && b > 0.0 {
            (b, 10_000.0, true)
        } else if (a + 1.0).abs() > 1e-6 && (a - 1.0).abs() > 1e-6 {
            let n = (b / (a - 1.0)).abs().max(1e-4);
            let f = (b / (a + 1.0)).abs().max(n + 1.0);
            let rev = a >= 0.0;
            if rev {
                (f.min(n), f.max(n), true)
            } else {
                (n, f, false)
            }
        } else {
            (0.1, 10_000.0, a >= 0.0)
        };
        Some(Self {
            near_plane,
            far_plane,
            vertical_fov_rad,
            aspect_ratio,
            jitter,
            reversed_z,
        })
    }
}

/// Live Frame-Generation hot-switch state (U1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveFrameGenSwitch {
    pub enabled: bool,
    pub multiplier: u32,
    pub frame_cap_fps: u32,
    pub generation: u64,
}

impl Default for LiveFrameGenSwitch {
    fn default() -> Self {
        Self {
            enabled: false,
            multiplier: 2,
            frame_cap_fps: 0,
            generation: 0,
        }
    }
}

impl LiveFrameGenSwitch {
    pub fn apply_to(&self, ctrl: &mut FrameGenController) {
        if ctrl.enabled != self.enabled || ctrl.multiplier != self.multiplier {
            ctrl.enabled = self.enabled;
            ctrl.multiplier = self.multiplier.clamp(2, 6);
            ctrl.history_valid = false;
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.enabled = enabled;
            self.generation = self.generation.wrapping_add(1);
        }
    }

    pub fn set_multiplier(&mut self, mult: u32) {
        let clamped = mult.clamp(2, 6);
        if self.multiplier != clamped {
            self.multiplier = clamped;
            self.generation = self.generation.wrapping_add(1);
        }
    }
}

#[cfg(test)]
mod controller_tests {
    use super::*;

    #[test]
    fn frame_gen_controller_handles_hudless_movie_gate_and_resize() {
        let mut fg = FrameGenController {
            enabled: true,
            multiplier: 2,
            ..Default::default()
        };
        fg.on_resize(1920, 1080);
        fg.mark_hudless_captured(true);
        assert!(!fg.can_generate_frame()); // history not yet valid
        fg.record_present(60.0, 0);
        assert!(fg.can_generate_frame());

        // Bink movie gate suspends FG and invalidates history
        fg.set_movie_active(true);
        assert!(!fg.can_generate_frame());
        fg.set_movie_active(false);
        fg.record_present(60.0, 1);
        assert_eq!(fg.native_fps(), 60.0);
        assert_eq!(fg.displayed_fps(), 120.0);

        fg.mark_hudless_captured(false);
        fg.record_present(60.0, 0);
        assert!(
            !fg.plan_present_step(true),
            "a missing capture breaks history"
        );
        assert_eq!(fg.displayed_fps(), 60.0);

        // Resize keeps FG enabled but invalidates 1 frame of history
        fg.on_resize(2560, 1440);
        assert!(fg.enabled);
        assert!(!fg.can_generate_frame());
    }

    #[test]
    fn u1_camera_extraction_and_live_fg_switch() {
        // Reversed-Z infinite far projection (FOV ~90 deg, 16:9, near = 0.1)
        let aspect = 16.0f32 / 9.0;
        let m = [
            [1.0 / aspect, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 0.1, 0.0],
        ];
        let cam = ExtractedCameraParams::from_projection_matrix(m, [0.25, -0.25]).unwrap();
        assert!(cam.reversed_z);
        assert!((cam.near_plane - 0.1).abs() < 1e-4);
        assert!((cam.aspect_ratio - aspect).abs() < 1e-4);
        assert!((cam.vertical_fov_rad - std::f32::consts::FRAC_PI_2).abs() < 1e-4);

        let mut sw = LiveFrameGenSwitch::default();
        sw.set_enabled(true);
        sw.set_multiplier(3);
        let mut ctrl = FrameGenController::default();
        ctrl.history_valid = true;
        sw.apply_to(&mut ctrl);
        assert!(ctrl.enabled);
        assert_eq!(ctrl.multiplier, 3);
        assert!(!ctrl.history_valid);
    }

    #[test]
    fn fg_letterbox_rect_detects_bars_and_clears_margins() {
        let cfg = FgLetterboxConfig::parse_from(|k| match k {
            "STRATA_FG_RECT" => Some("1".into()),
            "STRATA_FG_BARS_CLEAR" => Some("1".into()),
            _ => None,
        });
        assert!(cfg.rect_enabled && cfg.bars_clear);

        // 4x6 RGBA8 frame with 1 black top row and 1 black bottom row.
        let mut frame = vec![0u8; 4 * 6 * 4];
        for y in 1..5 {
            for x in 0..4 {
                let off = (y * 4 + x) * 4;
                frame[off] = 200;
                frame[off + 1] = 150;
                frame[off + 2] = 100;
                frame[off + 3] = 255;
            }
        }
        let rect = detect_letterbox_rect_rgba8(&frame, 4, 6);
        assert_eq!(
            rect,
            FgActiveRect {
                x: 0,
                y: 1,
                width: 4,
                height: 4
            }
        );

        // Dirty a pixel in the top bar, then clear bars outside `rect`.
        frame[0] = 99;
        clear_letterbox_bars_rgba8(&mut frame, 4, 6, rect);
        assert_eq!(frame[0], 0);
        assert_eq!(frame[(4) * 4], 200); // active region untouched
    }
}

/// Letterbox-aware Frame Generation rectangle configuration (#19):
/// `STRATA_FG_RECT` and `STRATA_FG_BARS_CLEAR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FgLetterboxConfig {
    pub rect_enabled: bool,
    pub bars_clear: bool,
}

impl FgLetterboxConfig {
    pub fn parse_from<F>(get: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let first = |a: &str, b: &str| get(a).or_else(|| get(b));
        Self {
            rect_enabled: first("STRATA_FG_RECT", "STRATA_FG_RECT").is_none_or(|v| v.trim() != "0"),
            bars_clear: first("STRATA_FG_BARS_CLEAR", "STRATA_FG_BARS_CLEAR")
                .is_none_or(|v| v.trim() != "0"),
        }
    }
}

/// Active non-letterboxed sub-rectangle passed to Frame Generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FgActiveRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Detects top/bottom cinematic letterbox bars in an RGBA8 frame so Frame
/// Generation only interpolates the active image region.
pub fn detect_letterbox_rect_rgba8(rgba: &[u8], width: u32, height: u32) -> FgActiveRect {
    let row_bytes = (width as usize).saturating_mul(4);
    if width == 0 || height == 0 || rgba.len() < row_bytes.saturating_mul(height as usize) {
        return FgActiveRect {
            x: 0,
            y: 0,
            width,
            height,
        };
    }
    let is_black_row = |y: u32| -> bool {
        let start = y as usize * row_bytes;
        let row = &rgba[start..start + row_bytes];
        row.chunks_exact(4)
            .all(|px| px[0] <= 4 && px[1] <= 4 && px[2] <= 4)
    };
    let mut top = 0u32;
    while top < height && is_black_row(top) {
        top += 1;
    }
    let mut bottom = height;
    while bottom > top && is_black_row(bottom - 1) {
        bottom -= 1;
    }
    if bottom <= top {
        return FgActiveRect {
            x: 0,
            y: 0,
            width,
            height,
        };
    }
    FgActiveRect {
        x: 0,
        y: top,
        width,
        height: bottom - top,
    }
}

/// Clears pixels outside `active` to pure black (`[0, 0, 0, 255]`) to prevent
/// Frame Generation artifacts bleeding into cinematic letterbox bars.
pub fn clear_letterbox_bars_rgba8(rgba: &mut [u8], width: u32, height: u32, active: FgActiveRect) {
    let row_bytes = (width as usize).saturating_mul(4);
    if width == 0 || height == 0 || rgba.len() < row_bytes.saturating_mul(height as usize) {
        return;
    }
    let active_bottom = active.y.saturating_add(active.height).min(height);
    for y in 0..height {
        if y < active.y || y >= active_bottom {
            let start = y as usize * row_bytes;
            for px in rgba[start..start + row_bytes].chunks_exact_mut(4) {
                px.copy_from_slice(&[0, 0, 0, 255]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_interpolation_moves_pixels_and_preserves_endpoints() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device");
            return;
        };
        let mut previous = runner.alloc_bda_buffer(28).unwrap();
        let mut current = runner.alloc_bda_buffer(28).unwrap();
        let mut motion = runner.alloc_bda_buffer(56).unwrap();
        let mut output = runner.alloc_bda_buffer(28).unwrap();
        let a = [
            0xff00_0000,
            0xff00_0000,
            0xff00_00ff,
            0xff00_0000,
            0xff00_0000,
            0xff00_0000,
            0xff00_0000,
        ];
        let b = [
            0xff00_0000,
            0xff00_0000,
            0xff00_0000,
            0xff00_0000,
            0xff00_00ff,
            0xff00_0000,
            0xff00_ff00,
        ];
        unsafe {
            previous.as_mut_slice(7).copy_from_slice(&a);
            current.as_mut_slice(7).copy_from_slice(&b);
            let vectors = motion.as_mut_slice::<[f32; 2]>(7);
            vectors.fill([2.0, 0.0]);
            vectors[6] = [f32::NAN, 0.0];
        }
        let mut midpoint = [0xff00_0000u32; 7];
        midpoint[3] = 0xff00_00ff;
        midpoint[5] = 0xff00_8000;
        midpoint[6] = 0xff00_ff00;
        for (phase, expected) in [(0.0, a), (0.5, midpoint), (1.0, b)] {
            interpolate_frame(
                &runner,
                &previous,
                &current,
                &motion,
                &mut output,
                [7, 1],
                phase,
            )
            .unwrap();
            assert_eq!(unsafe { output.as_slice::<u32>(7) }, &expected);
        }
        for buffer in [previous, current, motion, output] {
            runner.free_bda_buffer(buffer);
        }
    }
}
