//! NVIDIA Streamline DLSS Super Resolution + Frame Generation integration,
//! letterbox FG rectangle (`STRATA_FG_RECT`, `STRATA_FG_BARS_CLEAR`),
//! HUD-less FG (`STRATA_FG_HUDLESS`), FG snapshot leak fix, bilinear fallback,
//! and unified low-latency hooks (Reflex / Anti-Lag 2 / XeLL).

/// Active upscaler / frame-gen backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscalerBackend {
    StreamlineDlss,
    AmdFsr4,
    AmdFsr31,
    IntelXess,
    BilinearFallback,
}

/// Unified low-latency provider (NVIDIA Reflex / AMD Anti-Lag 2 / Intel XeLL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowLatencyProvider {
    None,
    NvidiaReflex,
    AmdAntiLag2,
    IntelXeLl,
}

/// Low-latency frame marker kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowLatencyMarker {
    SimulationStart,
    SimulationEnd,
    RenderSubmitStart,
    RenderSubmitEnd,
    PresentStart,
    PresentEnd,
}

/// Default 120 FPS base-cadence pacing floor (`8_333 us`) for low-latency
/// frame pacing.
pub const MIN_BASE_FRAME_INTERVAL_US: u64 = 8_333;

/// Unified low-latency controller for Reflex, Anti-Lag 2, and XeLL.
#[derive(Debug)]
pub struct LowLatencyController {
    pub provider: Option<LowLatencyProvider>,
    pub boost_enabled: bool,
    pub markers_emitted: u64,
    pub last_frame_id: u64,
    pub min_base_interval_us: u64,
}

impl Default for LowLatencyController {
    fn default() -> Self {
        Self {
            provider: None,
            boost_enabled: false,
            markers_emitted: 0,
            last_frame_id: 0,
            min_base_interval_us: MIN_BASE_FRAME_INTERVAL_US,
        }
    }
}

impl LowLatencyController {
    pub fn new(provider: LowLatencyProvider, boost_enabled: bool) -> Self {
        Self {
            provider: Some(provider),
            boost_enabled,
            markers_emitted: 0,
            last_frame_id: 0,
            min_base_interval_us: MIN_BASE_FRAME_INTERVAL_US,
        }
    }

    /// Clamps a requested base frame interval (in microseconds) to the
    /// configured latency floor (`min_base_interval_us`, default 120 FPS).
    pub const fn clamp_base_interval_us(&self, requested_us: u64) -> u64 {
        if requested_us < self.min_base_interval_us {
            self.min_base_interval_us
        } else {
            requested_us
        }
    }

    pub fn from_env() -> Self {
        let provider = match crate::envx::var("STRATA_LOW_LATENCY")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("reflex" | "nvidia" | "1") => LowLatencyProvider::NvidiaReflex,
            Some("antilag" | "antilag2" | "amd") => LowLatencyProvider::AmdAntiLag2,
            Some("xell" | "intel") => LowLatencyProvider::IntelXeLl,
            _ => LowLatencyProvider::None,
        };
        let boost = crate::envx::var("STRATA_LOW_LATENCY_BOOST")
            .map(|v| v.trim() != "0")
            .unwrap_or(false);
        Self::new(provider, boost)
    }

    pub fn emit_marker(&mut self, frame_id: u64, _marker: LowLatencyMarker) {
        if self.provider.is_some_and(|p| p != LowLatencyProvider::None) {
            self.last_frame_id = frame_id;
            self.markers_emitted += 1;
        }
    }

    /// Returns whether the low-latency FPS cap should actively throttle base
    /// frames. Stands down while Frame Generation is active so generated frames are
    /// not double-capped.
    #[inline]
    pub const fn effective_fps_cap_active(&self, fg_active: bool) -> bool {
        !fg_active
    }
}

/// Sanitized scalar inputs for DLSS / FSR / Ray Reconstruction dispatches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UpscalerScalarInputs {
    pub jitter: [f32; 2],
    pub mv_scale: [f32; 2],
    pub frame_ms: f32,
    pub pre_exposure: f32,
}

impl UpscalerScalarInputs {
    /// Replaces non-finite or invalid scalar inputs so a single NaN/Inf/zero
    /// cannot blank or corrupt the upscaler's output image.
    pub fn sanitize(
        jitter: [f32; 2],
        mv_scale: [f32; 2],
        frame_ms: f32,
        pre_exposure: f32,
    ) -> Self {
        Self {
            jitter: jitter.map(|j| if j.is_finite() { j } else { 0.0 }),
            mv_scale: mv_scale.map(|s| if s.is_finite() && s != 0.0 { s } else { 1.0 }),
            frame_ms: if frame_ms.is_finite() && frame_ms >= 0.0 {
                frame_ms
            } else {
                16.667
            },
            pre_exposure: if pre_exposure.is_finite() && pre_exposure > 0.0 {
                pre_exposure
            } else {
                1.0
            },
        }
    }
}

/// Maximum frame age for cached Ray Reconstruction G-buffer bindings before eviction
/// against aliased title VAs.
pub const RR_FRESH_FRAMES: u64 = 8;

/// Bounded-age Ray Reconstruction G-buffer binding tracker protecting against
/// aliased title virtual addresses across frames.
#[derive(Debug, Default)]
pub struct RrGbufferCache {
    entries: Vec<(u64, u64, [u32; 2])>,
}

impl RrGbufferCache {
    /// Records `(frame, va, size)` and evicts entries older than [`RR_FRESH_FRAMES`].
    pub fn record(&mut self, frame: u64, va: u64, size: [u32; 2]) {
        self.entries
            .retain(|&(f, _, _)| frame.saturating_sub(f) <= RR_FRESH_FRAMES);
        self.entries.push((frame, va, size));
    }

    /// Returns the newest binding matching `size` within [`RR_FRESH_FRAMES`].
    pub fn latest_for(&self, frame: u64, size: [u32; 2]) -> Option<u64> {
        self.entries
            .iter()
            .rev()
            .find(|&&(f, _, s)| s == size && frame.saturating_sub(f) <= RR_FRESH_FRAMES)
            .map(|&(_, va, _)| va)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Bounded Frame Generation snapshot ring that releases prior frame snapshots
/// on every present or resize, preventing the FG snapshot leak.
#[derive(Debug, Default)]
pub struct FgSnapshotRing {
    active_snapshots: std::collections::VecDeque<(u64, u64)>,
    pub max_in_flight: usize,
    pub reclaimed_count: u64,
}

impl FgSnapshotRing {
    pub fn new(max_in_flight: usize) -> Self {
        Self {
            active_snapshots: std::collections::VecDeque::new(),
            max_in_flight: max_in_flight.max(1),
            reclaimed_count: 0,
        }
    }

    /// Record a new FG snapshot `(frame_id, handle)` and immediately reclaim
    /// any snapshots beyond `max_in_flight`.
    pub fn push_and_reclaim(&mut self, frame_id: u64, handle: u64) -> Vec<u64> {
        self.active_snapshots.push_back((frame_id, handle));
        let mut freed = Vec::new();
        while self.active_snapshots.len() > self.max_in_flight {
            if let Some((_, old_handle)) = self.active_snapshots.pop_front() {
                self.reclaimed_count += 1;
                freed.push(old_handle);
            }
        }
        freed
    }

    /// Release all live snapshots (e.g. on swapchain resize or FG disable).
    pub fn clear_all(&mut self) -> Vec<u64> {
        let mut freed = Vec::with_capacity(self.active_snapshots.len());
        while let Some((_, h)) = self.active_snapshots.pop_front() {
            self.reclaimed_count += 1;
            freed.push(h);
        }
        freed
    }

    pub fn live_count(&self) -> usize {
        self.active_snapshots.len()
    }
}

/// Letterbox generation rectangle (`STRATA_FG_RECT`, `STRATA_FG_BARS_CLEAR`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FgLetterboxRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub clear_bars: bool,
}

impl FgLetterboxRect {
    /// Compute centered 16:9 letterbox rect inside an ultrawide/tall output surface.
    pub fn fit_aspect(
        surface_w: u32,
        surface_h: u32,
        content_w: u32,
        content_h: u32,
        clear_bars: bool,
    ) -> Self {
        let w = content_w.min(surface_w);
        let h = content_h.min(surface_h);
        Self {
            x: (surface_w.saturating_sub(w)) / 2,
            y: (surface_h.saturating_sub(h)) / 2,
            width: w,
            height: h,
            clear_bars,
        }
    }
}

/// DLSS quality preset with scale-factor fallback when the Streamline plugin
/// returns no optimal render size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DlssQualityMode {
    Dlaa,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl DlssQualityMode {
    pub const fn fallback_scale_factor(self) -> f32 {
        match self {
            Self::Dlaa => 1.0,
            Self::Quality => 0.667,
            Self::Balanced => 0.58,
            Self::Performance => 0.50,
            Self::UltraPerformance => 0.333,
        }
    }

    /// Maximum render extent side (256 lighting tiles of 16 px).
    pub const MAX_TILE_SCALED_EXTENT: u32 = 4096;

    /// Compute render extent, falling back to `fallback_scale_factor` if the plugin
    /// returned `(0, 0)`. Keeps exact native dimensions (no 16-px floor shrinking
    /// 1080p to 1072p).
    pub fn resolve_render_extent(
        self,
        output_extent: [u32; 2],
        plugin_extent: Option<[u32; 2]>,
    ) -> [u32; 2] {
        if let Some([w, h]) = plugin_extent {
            if w > 0 && h > 0 {
                return [
                    w.min(Self::MAX_TILE_SCALED_EXTENT),
                    h.min(Self::MAX_TILE_SCALED_EXTENT),
                ];
            }
        }
        let s = self.fallback_scale_factor();
        let ow = output_extent[0].clamp(1, Self::MAX_TILE_SCALED_EXTENT);
        let oh = output_extent[1].clamp(1, Self::MAX_TILE_SCALED_EXTENT);
        if (s - 1.0).abs() < f32::EPSILON {
            return [ow, oh];
        }
        let rw =
            ((ow as f32 * s).round() as u32).clamp(16.min(ow), Self::MAX_TILE_SCALED_EXTENT) & !1;
        let rh =
            ((oh as f32 * s).round() as u32).clamp(16.min(oh), Self::MAX_TILE_SCALED_EXTENT) & !1;
        [rw.max(1), rh.max(1)]
    }
}

/// Whether `STRATA_OWN_UPSCALER` is enabled to force
/// the title's own upscaler at 0.5x on low-VRAM (4-6 GB) non-DLSS cards.
pub fn own_upscaler_enabled() -> bool {
    crate::envx::var("STRATA_OWN_UPSCALER")
        .ok()
        .is_some_and(|v| v.trim() != "0" && !v.trim().is_empty())
}

/// GPU-side policy for `STRATA_OWN_UPSCALER` (forces title's own upscaler at
/// 0.5x scale on 4-6 GB VRAM cards without DLSS).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OwnUpscalerPolicy {
    pub enabled: bool,
    pub forced_scale: f32,
    pub low_vram_threshold_mb: u64,
}

impl Default for OwnUpscalerPolicy {
    fn default() -> Self {
        Self {
            enabled: own_upscaler_enabled(),
            forced_scale: 0.5,
            low_vram_threshold_mb: 6 * 1024,
        }
    }
}

impl OwnUpscalerPolicy {
    /// Returns `true` when the title's own upscaler should be forced at half
    /// scale (explicitly enabled, or low-VRAM non-DLSS adapter when enabled).
    pub fn should_force_half_scale(&self, vram_mb: u64, has_dlss: bool) -> bool {
        self.enabled && !has_dlss && vram_mb <= self.low_vram_threshold_mb
    }

    pub fn resolve_render_extent(
        &self,
        output_extent: [u32; 2],
        vram_mb: u64,
        has_dlss: bool,
    ) -> [u32; 2] {
        if !self.should_force_half_scale(vram_mb, has_dlss) {
            return output_extent;
        }
        let rw = ((output_extent[0] as f32 * self.forced_scale).round() as u32).max(16) & !1;
        let rh = ((output_extent[1] as f32 * self.forced_scale).round() as u32).max(16) & !1;
        [rw, rh]
    }
}

/// Whether RTX 20/30 DLSS MFG Unlocker (`STRATA_MFG_UNLOCKER`)
/// is enabled.
pub fn mfg_unlocker_enabled() -> bool {
    crate::envx::var("STRATA_MFG_UNLOCKER")
        .ok()
        .is_some_and(|v| v.trim() != "0" && !v.trim().is_empty())
}

/// RTX 20/30 DLSS Multi-Frame Generation Unlocker (`sl.dlss_g` mod DLL state).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MfgUnlockerState {
    pub enabled: bool,
    pub mod_dll_path: Option<std::path::PathBuf>,
    pub loaded: bool,
}

impl Default for MfgUnlockerState {
    fn default() -> Self {
        Self {
            enabled: mfg_unlocker_enabled(),
            mod_dll_path: None,
            loaded: false,
        }
    }
}

impl MfgUnlockerState {
    pub const MOD_DLL_NAME: &'static str = "sl.dlss_g.dll";

    /// Probe candidate directories for the `sl.dlss_g.dll` unlocker mod DLL.
    pub fn probe_mod_dll(&mut self, search_dirs: &[&std::path::Path]) -> bool {
        if !self.enabled {
            self.mod_dll_path = None;
            self.loaded = false;
            return false;
        }
        for dir in search_dirs {
            let candidate = dir.join(Self::MOD_DLL_NAME);
            if candidate.is_file() {
                self.mod_dll_path = Some(candidate);
                self.loaded = true;
                return true;
            }
        }
        self.mod_dll_path = None;
        self.loaded = false;
        false
    }
}

/// Streamline DLSS SR + FG runtime state with bounded 8-slot FG snapshot ring
/// (fixes FG snapshot leak by clearing `fg_snapshots` on `HostList` reset).
#[derive(Debug)]
pub struct StreamlineContext {
    pub backend: UpscalerBackend,
    pub dlss_sr_enabled: bool,
    pub dlss_fg_enabled: bool,
    pub hudless_fg: bool,
    pub fg_rect_enabled: bool,
    pub fg_bars_clear: bool,
    pub quality: DlssQualityMode,
    /// Active FG snapshot IDs (max 8 slots under `ALIAS_TARGETS`).
    fg_snapshots: Vec<u64>,
    pub low_latency: LowLatencyController,
    pub own_upscaler: OwnUpscalerPolicy,
    pub mfg_unlocker: MfgUnlockerState,
}

impl Default for StreamlineContext {
    fn default() -> Self {
        let hudless_fg = crate::envx::var("STRATA_FG_HUDLESS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let fg_rect_enabled = crate::envx::var("STRATA_FG_RECT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let fg_bars_clear = crate::envx::var("STRATA_FG_BARS_CLEAR")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self {
            backend: UpscalerBackend::BilinearFallback,
            dlss_sr_enabled: false,
            dlss_fg_enabled: false,
            hudless_fg,
            fg_rect_enabled,
            fg_bars_clear,
            quality: DlssQualityMode::Quality,
            fg_snapshots: Vec::with_capacity(8),
            low_latency: LowLatencyController::from_env(),
            own_upscaler: OwnUpscalerPolicy::default(),
            mfg_unlocker: MfgUnlockerState::default(),
        }
    }
}

impl StreamlineContext {
    pub const MAX_FG_SNAPSHOT_SLOTS: usize = 8;

    /// Acquire one FG snapshot slot. Returns `false` if all 8 slots are occupied.
    pub fn push_fg_snapshot(&mut self, snapshot_id: u64) -> bool {
        if self.fg_snapshots.len() >= Self::MAX_FG_SNAPSHOT_SLOTS {
            return false;
        }
        self.fg_snapshots.push(snapshot_id);
        true
    }

    /// Clear `fg_snapshots` on `HostList` reset so DLSS-FG never exhausts the 8 slots.
    pub fn on_host_list_reset(&mut self) {
        self.fg_snapshots.clear();
    }

    pub fn active_fg_snapshots(&self) -> usize {
        self.fg_snapshots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlss_scale_fallback_letterbox_and_snapshot_reset() {
        let ext = DlssQualityMode::Quality.resolve_render_extent([3840, 2160], Some([0, 0]));
        assert_eq!(ext, [2560, 1440]);

        let rect = FgLetterboxRect::fit_aspect(3440, 1440, 2560, 1440, true);
        assert_eq!(rect.x, 440);
        assert_eq!(rect.y, 0);
        assert!(rect.clear_bars);

        let mut sl = StreamlineContext::default();
        for i in 0..8 {
            assert!(sl.push_fg_snapshot(i));
        }
        assert!(!sl.push_fg_snapshot(9));
        sl.on_host_list_reset();
        assert_eq!(sl.active_fg_snapshots(), 0);
        assert!(sl.push_fg_snapshot(10));

        sl.low_latency = LowLatencyController::new(LowLatencyProvider::NvidiaReflex, true);
        sl.low_latency
            .emit_marker(1, LowLatencyMarker::PresentStart);
        assert_eq!(sl.low_latency.markers_emitted, 1);

        let own = OwnUpscalerPolicy {
            enabled: true,
            forced_scale: 0.5,
            low_vram_threshold_mb: 6144,
        };
        assert!(own.should_force_half_scale(4096, false));
        assert!(!own.should_force_half_scale(4096, true));
        assert_eq!(
            own.resolve_render_extent([1920, 1080], 4096, false),
            [960, 540]
        );

        let mut mfg = MfgUnlockerState {
            enabled: true,
            mod_dll_path: None,
            loaded: false,
        };
        assert!(!mfg.probe_mod_dll(&[]));

        let san =
            UpscalerScalarInputs::sanitize([f32::NAN, 0.25], [0.0, f32::INFINITY], -1.0, f32::NAN);
        assert_eq!(san.jitter, [0.0, 0.25]);
        assert_eq!(san.mv_scale, [1.0, 1.0]);
        assert_eq!(san.frame_ms, 16.667);
        assert_eq!(san.pre_exposure, 1.0);
        assert!(!sl.low_latency.effective_fps_cap_active(true));
        assert!(sl.low_latency.effective_fps_cap_active(false));

        let mut rr = RrGbufferCache::default();
        rr.record(10, 0x1000, [1920, 1080]);
        assert_eq!(
            rr.latest_for(10 + RR_FRESH_FRAMES, [1920, 1080]),
            Some(0x1000)
        );
        rr.record(11 + RR_FRESH_FRAMES, 0x2000, [3840, 2160]);
        assert_eq!(rr.latest_for(11 + RR_FRESH_FRAMES, [1920, 1080]), None);
    }
}
