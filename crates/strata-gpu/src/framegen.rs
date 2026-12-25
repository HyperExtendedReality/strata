//! AMD FidelityFX FSR 4 / 3.1 Frame Generation & PC FSR 4.1.2 (`STRATA_FSR_PC`).
//!
//! Supports `TRANSLATOR_VERSION = 4`, FSR SDK 2.3.0 / API 3.1.7 fallback after
//! 4.0.0, and bilinear fallback when no vendor DLL is present.

/// Translator version constant for PC FSR 4.1.2 title-size dispatch.
pub const FSR_TRANSLATOR_VERSION: u32 = 4;

/// Negotiated Frame Generation backend (`STRATA_FRAMEGEN`, `1.19`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameGenBackend {
    Off,
    Dlss,
    Fsr3,
    Fsr4,
    /// Native Intel XeSS Frame Generation x3 (`xess3` / `xess-fg3`).
    XessFgX3,
}

impl FrameGenBackend {
    /// Parses `STRATA_FRAMEGEN` (`off|dlss|fsr3|fsr4|xess3`).
    pub fn from_env() -> Self {
        let raw = crate::envx::var("STRATA_FRAMEGEN").unwrap_or_default();
        Self::parse(&raw)
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "dlss" => Self::Dlss,
            "fsr3" => Self::Fsr3,
            "fsr4" | "fsr" => Self::Fsr4,
            "xess3" | "xess-fg3" | "xess_fg_x3" | "xess" => Self::XessFgX3,
            _ => Self::Off,
        }
    }

    /// Frame multiplier for the selected backend (3x for XeSS FG x3, 2x for FSR/DLSS, 1x for Off).
    #[inline]
    pub const fn frame_multiplier(self) -> u32 {
        match self {
            Self::Off => 1,
            Self::Dlss | Self::Fsr3 | Self::Fsr4 => 2,
            Self::XessFgX3 => 3,
        }
    }
}

/// Whether the AMD FidelityFX Frame-Generation debug view overlay is enabled
/// (`STRATA_FRAMEGEN_DEBUG=1` or `STRATA_FRAMEGEN_DEBUG=1`, `7.2`).
pub fn framegen_debug_overlay_enabled() -> bool {
    crate::envx::var("STRATA_FRAMEGEN_DEBUG")
        .ok()
        .is_some_and(|v| v.trim() == "1")
}

/// Negotiated FidelityFX FSR API version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsrApiVersion {
    Fsr412Pc,
    Fsr400,
    Fsr317Fallback,
    Fsr230SdkFallback,
    BilinearFallback,
}

/// FSR 4 inference precision (`STRATA_FSR4_PRECISION`): FP8 on RDNA 4, INT8 on RDNA 2/3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fsr4Precision {
    Auto,
    Fp8,
    Int8,
}

impl Fsr4Precision {
    pub fn from_env() -> Self {
        let raw = crate::envx::var("STRATA_FSR4_PRECISION").unwrap_or_default();
        Self::parse(&raw)
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "int8" => Self::Int8,
            "fp8" => Self::Fp8,
            _ => Self::Auto,
        }
    }
}

/// Parses the multi-frame-generation multiplier (`STRATA_FRAMEGEN_FRAMES` or
/// `STRATA_FRAMEGEN_FRAMES`), clamped to `1..=4` (2x / 3x / 4x multi-frame gen).
/// Returns `None` when unset so the backend default multiplier is used.
pub fn framegen_frames_override() -> Option<u32> {
    framegen_frames_override_from(|k| crate::envx::var(k).ok())
}

pub fn framegen_frames_override_from<F: Fn(&str) -> Option<String>>(get: F) -> Option<u32> {
    get("STRATA_FRAMEGEN_FRAMES")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map(|n| n.clamp(1, 4))
}

/// AMD FSR 4 / 3.1 / XeSS FG x3 Frame Generation configuration (`STRATA_FSR_PC`, `STRATA_FRAMEGEN_VERSION`, `STRATA_FRAMEGEN_DEBUG`, `STRATA_FRAMEGEN_FRAMES`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FsrFrameGenConfig {
    pub backend: FrameGenBackend,
    pub fsr_pc_enabled: bool,
    pub requested_version: u32,
    pub translator_version: u32,
    pub allow_tearing: bool,
    pub ffx_scale: f32,
    pub debug_view_overlay: bool,
    pub active_api: FsrApiVersion,
    /// Multi-frame-generation multiplier (`1..=4`, from `STRATA_FRAMEGEN_FRAMES`).
    pub frame_multiplier: u32,
    /// FSR 4 inference precision (`STRATA_FSR4_PRECISION`: `auto|fp8|int8`).
    pub fsr4_precision: Fsr4Precision,
}

impl Default for FsrFrameGenConfig {
    fn default() -> Self {
        let backend = FrameGenBackend::from_env();
        let fsr_pc_enabled = crate::envx::var("STRATA_FSR_PC")
            .map(|v| v.trim() != "0")
            .unwrap_or(false);
        let requested_version = crate::envx::var("STRATA_FRAMEGEN_VERSION")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(4);
        let allow_tearing = crate::envx::var("STRATA_ALLOW_TEARING")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let ffx_scale = crate::envx::var("STRATA_FFX_SCALE")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.33, 1.0);
        let debug_view_overlay = framegen_debug_overlay_enabled();
        let frame_multiplier = if backend == FrameGenBackend::Off {
            1
        } else {
            framegen_frames_override().unwrap_or_else(|| backend.frame_multiplier())
        };
        Self {
            backend,
            fsr_pc_enabled,
            requested_version,
            translator_version: FSR_TRANSLATOR_VERSION,
            allow_tearing,
            ffx_scale,
            debug_view_overlay,
            active_api: FsrApiVersion::BilinearFallback,
            frame_multiplier,
            fsr4_precision: Fsr4Precision::from_env(),
        }
    }
}

impl FsrFrameGenConfig {
    /// Negotiate the best available FSR API given runtime DLL availability:
    /// PC FSR 4.1.2 -> FSR 4.0.0 -> API 3.1.7 -> SDK 2.3.0 -> Bilinear fallback.
    pub fn negotiate(
        &mut self,
        has_fsr412_pc: bool,
        has_fsr400: bool,
        has_fsr317: bool,
        has_sdk230: bool,
    ) -> FsrApiVersion {
        self.active_api = if self.fsr_pc_enabled && has_fsr412_pc {
            FsrApiVersion::Fsr412Pc
        } else if self.requested_version >= 4 && has_fsr400 {
            FsrApiVersion::Fsr400
        } else if has_fsr317 {
            FsrApiVersion::Fsr317Fallback
        } else if has_sdk230 {
            FsrApiVersion::Fsr230SdkFallback
        } else {
            FsrApiVersion::BilinearFallback
        };
        self.active_api
    }
}

/// Whether Host FSR 4 substitution for the title's own upscaler is enabled
/// (`STRATA_FSR_HOST=1` or `STRATA_FSR_HOST=1`).
pub fn fsr_host_enabled() -> bool {
    crate::envx::var("STRATA_FSR_HOST")
        .ok()
        .is_some_and(|v| v.trim() != "0" && !v.trim().is_empty())
}

/// Host FSR 4 substitution configuration for the title's own upscaler at
/// arbitrary profile sizes (e.g., Series S 720p -> 1080p).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsrHostUpscalerConfig {
    pub enabled: bool,
    pub translator_version: u32,
    pub allow_arbitrary_profile_sizes: bool,
}

impl Default for FsrHostUpscalerConfig {
    fn default() -> Self {
        Self {
            enabled: fsr_host_enabled(),
            translator_version: FSR_TRANSLATOR_VERSION,
            allow_arbitrary_profile_sizes: true,
        }
    }
}

impl FsrHostUpscalerConfig {
    /// Returns `true` when host FSR 4 should intercept and replace the title's
    /// internal upscaling pass for the given `(src_w, src_h) -> (dst_w, dst_h)`.
    pub fn should_substitute(&self, src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> bool {
        if !self.enabled || src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return false;
        }
        if !self.allow_arbitrary_profile_sizes && (src_w > dst_w || src_h > dst_h) {
            return false;
        }
        src_w != dst_w || src_h != dst_h
    }
}

/// Whether Present timing & display timestamp telemetry is enabled
/// (`STRATA_PRESENT_TIMING=1` or `STRATA_PRESENT_TIMING=1`).
pub fn present_timing_enabled() -> bool {
    crate::envx::var("STRATA_PRESENT_TIMING")
        .ok()
        .is_some_and(|v| v.trim() != "0" && !v.trim().is_empty())
}

/// Present timing & display timestamp telemetry (`STRATA_PRESENT_TIMING`).
/// Tracks Present duration, successful render presents, SDK-generated frame
/// counts, and display timestamps.
#[derive(Debug, Clone, Default)]
pub struct PresentTimingTracker {
    pub enabled: bool,
    pub total_presents: u64,
    pub successful_render_presents: u64,
    pub sdk_generated_frames: u64,
    pub last_present_duration_us: u64,
    pub max_present_duration_us: u64,
    pub total_present_duration_us: u64,
    pub last_display_timestamp_ns: u64,
}

impl PresentTimingTracker {
    pub fn from_env() -> Self {
        Self {
            enabled: present_timing_enabled(),
            ..Self::default()
        }
    }

    /// Record one completed present call.
    pub fn record_present(
        &mut self,
        duration_us: u64,
        render_succeeded: bool,
        generated_frames: u64,
        display_timestamp_ns: u64,
    ) {
        self.total_presents = self.total_presents.saturating_add(1);
        if render_succeeded {
            self.successful_render_presents = self.successful_render_presents.saturating_add(1);
        }
        self.sdk_generated_frames = self.sdk_generated_frames.saturating_add(generated_frames);
        self.last_present_duration_us = duration_us;
        self.max_present_duration_us = self.max_present_duration_us.max(duration_us);
        self.total_present_duration_us = self.total_present_duration_us.saturating_add(duration_us);
        if display_timestamp_ns != 0 {
            self.last_display_timestamp_ns = display_timestamp_ns;
        }
    }

    pub fn avg_present_duration_us(&self) -> f64 {
        if self.total_presents == 0 {
            0.0
        } else {
            self.total_present_duration_us as f64 / self.total_presents as f64
        }
    }

    pub fn summary_line(&self) -> String {
        format!(
            "present_timing: total={} render_ok={} sdk_gen={} last_us={} avg_us={:.1} max_us={} ts_ns={}",
            self.total_presents,
            self.successful_render_presents,
            self.sdk_generated_frames,
            self.last_present_duration_us,
            self.avg_present_duration_us(),
            self.max_present_duration_us,
            self.last_display_timestamp_ns,
        )
    }
}

/// Frame-generation / temporal-upscaler pause/hitch history reset and GPU stall
/// circuit breaker:
/// - Requests history reset after `> 1 s` idle gap (upscaler) or `> 100 ms` &
///   `> 3x` typical frame time (FG).
/// - Disables FG after two `>= 4 s` GPU waits inside a 60 s window.
#[derive(Debug, Default)]
pub struct FgHitchGuard {
    avg_frame_ms: f64,
    stall_times_ms: [Option<u64>; 2],
    pub fg_disabled_by_stall: bool,
}

impl FgHitchGuard {
    pub fn on_frame_gap(&mut self, gap_ms: u64) -> (bool, bool) {
        let reset_upscaler = gap_ms > 1_000;
        let reset_fg =
            gap_ms > 100 && self.avg_frame_ms > 0.0 && (gap_ms as f64) > self.avg_frame_ms * 3.0;
        if gap_ms > 0 && gap_ms <= 500 {
            let g = gap_ms as f64;
            self.avg_frame_ms = if self.avg_frame_ms == 0.0 {
                g
            } else {
                self.avg_frame_ms * 0.9 + g * 0.1
            };
        }
        (reset_upscaler, reset_fg)
    }

    pub fn record_gpu_wait(&mut self, now_ms: u64, wait_ms: u64) -> bool {
        if wait_ms < 4_000 {
            return self.fg_disabled_by_stall;
        }
        if let Some(prev) = self.stall_times_ms[0]
            && now_ms.saturating_sub(prev) <= 60_000
        {
            self.fg_disabled_by_stall = true;
            self.stall_times_ms = [Some(prev), Some(now_ms)];
        } else {
            self.stall_times_ms = [Some(now_ms), None];
        }
        self.fg_disabled_by_stall
    }
}

/// Depth/motion gating, menu/F10 pause toggle, and real-vs-generated frame
/// accounting for Frame Generation (`BuildWatch E`).
#[derive(Debug, Default)]
pub struct FgGateState {
    pub paused_by_user: bool,
    pub real_presents: u64,
    pub generated_frames: u64,
    pub gated_skips: u64,
}

impl FgGateState {
    /// Toggles user FG pause (e.g. menu open or F10 hotkey).
    pub fn set_paused(&mut self, paused: bool) {
        self.paused_by_user = paused;
    }

    /// Evaluates whether a frame may emit interpolated frames. Requires both
    /// valid depth and motion-vector inputs, no user pause, and an active
    /// hitch-guard state.
    pub fn should_generate(
        &mut self,
        has_depth: bool,
        has_motion_vectors: bool,
        disabled_by_stall: bool,
    ) -> bool {
        if self.paused_by_user || disabled_by_stall || !has_depth || !has_motion_vectors {
            self.gated_skips = self.gated_skips.saturating_add(1);
            false
        } else {
            true
        }
    }

    /// Records one real application present and any generated frames emitted for it.
    pub fn record_real_present(&mut self, emitted_generated: u64) {
        self.real_presents = self.real_presents.saturating_add(1);
        self.generated_frames = self.generated_frames.saturating_add(emitted_generated);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsr4_precision_parses_int8_fp8_and_auto() {
        assert_eq!(Fsr4Precision::parse("int8"), Fsr4Precision::Int8);
        assert_eq!(Fsr4Precision::parse("INT8"), Fsr4Precision::Int8);
        assert_eq!(Fsr4Precision::parse("fp8"), Fsr4Precision::Fp8);
        assert_eq!(Fsr4Precision::parse("FP8"), Fsr4Precision::Fp8);
        assert_eq!(Fsr4Precision::parse("auto"), Fsr4Precision::Auto);
        assert_eq!(Fsr4Precision::parse(""), Fsr4Precision::Auto);
        let cfg = FsrFrameGenConfig::default();
        assert!(matches!(
            cfg.fsr4_precision,
            Fsr4Precision::Auto | Fsr4Precision::Fp8 | Fsr4Precision::Int8
        ));
    }

    #[test]
    fn negotiates_fsr4_pc_and_fallback_chain() {
        let mut cfg = FsrFrameGenConfig {
            fsr_pc_enabled: true,
            requested_version: 4,
            ..Default::default()
        };
        assert_eq!(cfg.translator_version, 4);
        assert_eq!(
            cfg.negotiate(true, true, true, true),
            FsrApiVersion::Fsr412Pc
        );
        assert_eq!(
            cfg.negotiate(false, true, true, true),
            FsrApiVersion::Fsr400
        );
        assert_eq!(
            cfg.negotiate(false, false, true, true),
            FsrApiVersion::Fsr317Fallback
        );
        assert_eq!(
            cfg.negotiate(false, false, false, true),
            FsrApiVersion::Fsr230SdkFallback
        );
        assert_eq!(
            cfg.negotiate(false, false, false, false),
            FsrApiVersion::BilinearFallback
        );
    }

    #[test]
    fn xess_fg_x3_backend_and_debug_overlay() {
        assert_eq!(FrameGenBackend::parse("xess3"), FrameGenBackend::XessFgX3);
        assert_eq!(FrameGenBackend::XessFgX3.frame_multiplier(), 3);
        assert_eq!(FrameGenBackend::Fsr4.frame_multiplier(), 2);
        assert_eq!(FrameGenBackend::Off.frame_multiplier(), 1);
    }

    #[test]
    fn fsr_host_and_present_timing_work() {
        let host = FsrHostUpscalerConfig {
            enabled: true,
            translator_version: FSR_TRANSLATOR_VERSION,
            allow_arbitrary_profile_sizes: true,
        };
        assert!(host.should_substitute(1280, 720, 1920, 1080));
        assert!(!host.should_substitute(1920, 1080, 1920, 1080));

        let mut pt = PresentTimingTracker {
            enabled: true,
            ..Default::default()
        };
        pt.record_present(1200, true, 1, 99_000);
        pt.record_present(1800, true, 1, 115_000);
        assert_eq!(pt.total_presents, 2);
        assert_eq!(pt.successful_render_presents, 2);
        assert_eq!(pt.sdk_generated_frames, 2);
        assert_eq!(pt.max_present_duration_us, 1800);
        assert!(pt.summary_line().contains("sdk_gen=2"));
    }
}

// ============================================================================
// Item 1.3: Live Runtime Frame-Cap / FG / FSR Switching & STRATA_FRAMEGEN_VERSION
// ============================================================================

/// Live runtime-mutable state for switching frame cap, Frame Generation backend,
/// and FSR version (3.1 vs 4) in-game without restarting (Item 1.3).
#[derive(Debug)]
pub struct LiveFrameGenControls {
    frame_cap_fps: std::sync::atomic::AtomicU32,
    fg_backend: std::sync::atomic::AtomicU8,
    fsr_version: std::sync::atomic::AtomicU32,
    generation: std::sync::atomic::AtomicU64,
}

impl Default for LiveFrameGenControls {
    fn default() -> Self {
        let cfg = FsrFrameGenConfig::default();
        let cap = crate::envx::var("STRATA_FRAME_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0);
        Self::new(cap, cfg.backend, cfg.requested_version)
    }
}

impl LiveFrameGenControls {
    pub fn new(frame_cap_fps: u32, backend: FrameGenBackend, fsr_version: u32) -> Self {
        Self {
            frame_cap_fps: std::sync::atomic::AtomicU32::new(frame_cap_fps),
            fg_backend: std::sync::atomic::AtomicU8::new(Self::encode_backend(backend)),
            fsr_version: std::sync::atomic::AtomicU32::new(fsr_version),
            generation: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn encode_backend(b: FrameGenBackend) -> u8 {
        match b {
            FrameGenBackend::Off => 0,
            FrameGenBackend::Dlss => 1,
            FrameGenBackend::Fsr3 => 2,
            FrameGenBackend::Fsr4 => 3,
            FrameGenBackend::XessFgX3 => 4,
        }
    }

    fn decode_backend(v: u8) -> FrameGenBackend {
        match v {
            1 => FrameGenBackend::Dlss,
            2 => FrameGenBackend::Fsr3,
            3 => FrameGenBackend::Fsr4,
            4 => FrameGenBackend::XessFgX3,
            _ => FrameGenBackend::Off,
        }
    }

    pub fn set_frame_cap(&self, fps: u32) {
        self.frame_cap_fps
            .store(fps, std::sync::atomic::Ordering::Release);
        self.generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    pub fn frame_cap(&self) -> u32 {
        self.frame_cap_fps
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn set_backend(&self, backend: FrameGenBackend) {
        self.fg_backend.store(
            Self::encode_backend(backend),
            std::sync::atomic::Ordering::Release,
        );
        self.generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    pub fn backend(&self) -> FrameGenBackend {
        Self::decode_backend(self.fg_backend.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Switches requested FSR version at runtime (e.g. `3` for FSR 3.1, `4` for FSR 4).
    pub fn set_fsr_version(&self, version: u32) {
        let clamped = if version <= 3 { 3 } else { 4 };
        self.fsr_version
            .store(clamped, std::sync::atomic::Ordering::Release);
        self.generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    pub fn fsr_version(&self) -> u32 {
        self.fsr_version.load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(std::sync::atomic::Ordering::Acquire)
    }
}

// ============================================================================
// Item 1.7: Runtime Ultrawide Mod DLL Injection & FSR 4K Stock-Byte Preservation
// ============================================================================

/// Returns the configured ultrawide mod DLL path (`STRATA_ULTRAWIDE_DLL`).
pub fn ultrawide_dll_path_from<F: Fn(&str) -> Option<String>>(get: F) -> Option<String> {
    get("STRATA_ULTRAWIDE_DLL")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && s != "0")
}

pub fn ultrawide_dll_path() -> Option<String> {
    ultrawide_dll_path_from(|k| crate::envx::var(k).ok())
}

/// Preserves stock bytes around FSR 4K / ultrawide title patches so FSR + Frame Generation
/// continue working cleanly at ultrawide resolutions after `STRATA_ULTRAWIDE_DLL` loads (Item 1.7).
#[derive(Debug, Default, Clone)]
pub struct Fsr4kStockByteGuard {
    saved_regions: Vec<(u64, Vec<u8>)>,
    pub dll_loaded: bool,
    pub dll_path: Option<String>,
}

impl Fsr4kStockByteGuard {
    pub fn new(dll_path: Option<String>) -> Self {
        Self {
            saved_regions: Vec::new(),
            dll_loaded: false,
            dll_path,
        }
    }

    /// Saves a region's stock bytes before an ultrawide mod DLL patches title memory.
    pub fn preserve_stock_bytes(&mut self, guest_va: u64, bytes: &[u8]) {
        self.saved_regions.push((guest_va, bytes.to_vec()));
    }

    /// Marks the ultrawide mod DLL as loaded once the title is mapped.
    pub fn mark_dll_loaded(&mut self) -> bool {
        if self.dll_path.is_some() {
            self.dll_loaded = true;
            true
        } else {
            false
        }
    }

    /// Returns preserved stock bytes for a given guest VA so FSR 4K signature checks
    /// still match the stock title bytes.
    pub fn stock_bytes_for(&self, guest_va: u64) -> Option<&[u8]> {
        self.saved_regions
            .iter()
            .find(|(va, _)| *va == guest_va)
            .map(|(_, b)| b.as_slice())
    }
}

#[cfg(test)]
mod live_fg_and_ultrawide_tests {
    use super::*;

    #[test]
    fn live_runtime_framegen_controls_switch_cleanly() {
        let ctrl = LiveFrameGenControls::new(60, FrameGenBackend::Fsr4, 4);
        assert_eq!(ctrl.frame_cap(), 60);
        assert_eq!(ctrl.backend(), FrameGenBackend::Fsr4);
        assert_eq!(ctrl.fsr_version(), 4);
        assert_eq!(ctrl.generation(), 0);

        ctrl.set_frame_cap(120);
        ctrl.set_backend(FrameGenBackend::Fsr3);
        ctrl.set_fsr_version(3);
        assert_eq!(ctrl.frame_cap(), 120);
        assert_eq!(ctrl.backend(), FrameGenBackend::Fsr3);
        assert_eq!(ctrl.fsr_version(), 3);
        assert_eq!(ctrl.generation(), 3);
    }

    #[test]
    fn ultrawide_dll_and_fsr4k_stock_byte_preservation() {
        let path = ultrawide_dll_path_from(|k| match k {
            "STRATA_ULTRAWIDE_DLL" => Some("mods/ultrawide.dll".into()),
            _ => None,
        });
        assert_eq!(path.as_deref(), Some("mods/ultrawide.dll"));

        let mut guard = Fsr4kStockByteGuard::new(path);
        guard.preserve_stock_bytes(0x1400_1000, &[0x48, 0x89, 0x5C, 0x24]);
        assert!(guard.mark_dll_loaded());
        assert_eq!(
            guard.stock_bytes_for(0x1400_1000),
            Some(&[0x48, 0x89, 0x5C, 0x24][..])
        );
    }

    #[test]
    fn fg_hitch_guard_resets_and_disables_on_repeated_stalls() {
        let mut g = FgHitchGuard::default();
        assert_eq!(g.on_frame_gap(16), (false, false));
        assert_eq!(g.on_frame_gap(150), (false, true));
        assert_eq!(g.on_frame_gap(1500), (true, true));
        assert!(!g.record_gpu_wait(1_000, 4_500));
        assert!(g.record_gpu_wait(30_000, 4_500));

        let mut gate = FgGateState::default();
        assert!(gate.should_generate(true, true, false));
        assert!(!gate.should_generate(true, false, false));
        assert!(!gate.should_generate(false, true, false));
        gate.set_paused(true);
        assert!(!gate.should_generate(true, true, false));
        gate.record_real_present(1);
        assert_eq!(gate.real_presents, 1);
        assert_eq!(gate.generated_frames, 1);
        assert_eq!(gate.gated_skips, 3);
    }
}
