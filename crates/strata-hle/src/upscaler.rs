//! FidelityFX ABI rejection when no compatible provider is active.
//! The display's Slang upscaler is independent of these entry points.

use std::ffi::c_void;

const FFX_API_RETURN_NO_PROVIDER: u32 = 4;
const FFX_API_RETURN_ERROR_PARAMETER: u32 = 6;

/// FidelityFX API calls cannot be served by Streamline: no translation from
/// FFX descriptors (`ffxCreateContextDescUpscale`, `ffxDispatchDescUpscale`,
/// ...) to Streamline's tagged resources and constants exists, so a
/// Streamline-only host reports no FFX provider and the title falls back.
fn ffx_without_provider(entry: &'static str) -> u32 {
    crate::crash::log_line(entry);
    FFX_API_RETURN_NO_PROVIDER
}

/// Pre-HUD temporal upscaler provider selection (Vulkan Streamline DLSS,
/// FidelityFX FSR 4/3.1, Intel XeSS, embedded OIDN 3 temporal supersampler,
/// or Strata's built-in Slang EASU/RCAS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscalerProviderKind {
    SlangEasuRcas,
    Fsr4,
    Fsr31,
    StreamlineDlss,
    XeSS,
    OidnTemporal,
}

/// Pre-HUD temporal upscaler dispatch inputs captured at `ffxDispatch` before
/// UI composition.
#[derive(Debug, Clone, Copy)]
pub struct TemporalDispatchInputs {
    pub internal_size: [u32; 2],
    pub output_size: [u32; 2],
    pub jitter: Option<[f32; 2]>,
    pub phase_count: u32,
    pub reset: bool,
    pub exposure: f32,
    pub has_motion_vectors: bool,
    pub has_depth: bool,
}

/// Validates temporal upscaler dispatch safety rules:
/// - Refuses temporal providers without valid jitter, motion vectors, depth, and exposure.
/// - Guards `phase_count == 0` division.
/// - Caps console FFX DLL output at `1920x1080` when active (PC FidelityFX 4.1.2 supports up to 4K).
pub fn validate_temporal_dispatch(
    provider: UpscalerProviderKind,
    inputs: &TemporalDispatchInputs,
) -> Result<[u32; 2], &'static str> {
    validate_temporal_dispatch_ex(provider, inputs, false)
}

/// Extended temporal dispatch validation supporting PC FidelityFX 4.1.2 4K output
/// when `pc_host_ffx` is `true` (otherwise applies the console 1080p safety cap).
pub fn validate_temporal_dispatch_ex(
    provider: UpscalerProviderKind,
    inputs: &TemporalDispatchInputs,
    pc_host_ffx: bool,
) -> Result<[u32; 2], &'static str> {
    if inputs.internal_size[0] == 0
        || inputs.internal_size[1] == 0
        || inputs.output_size[0] == 0
        || inputs.output_size[1] == 0
    {
        return Err("zero upscaler extent");
    }
    if provider != UpscalerProviderKind::SlangEasuRcas {
        let valid_jitter = inputs
            .jitter
            .is_some_and(|j| j.into_iter().all(f32::is_finite));
        if !valid_jitter || !inputs.has_motion_vectors || !inputs.has_depth {
            return Err("temporal upscaling requires finite jitter, motion vectors and depth");
        }
        if inputs.phase_count == 0 {
            return Err("phase_count must be non-zero");
        }
        if !inputs.exposure.is_finite() || inputs.exposure <= 0.0 {
            return Err("temporal upscaling requires finite positive exposure");
        }
    }
    let out = match provider {
        UpscalerProviderKind::Fsr4 | UpscalerProviderKind::Fsr31 if !pc_host_ffx => [
            inputs.output_size[0].min(1920),
            inputs.output_size[1].min(1080),
        ],
        UpscalerProviderKind::Fsr4 | UpscalerProviderKind::Fsr31 => [
            inputs.output_size[0].min(3840),
            inputs.output_size[1].min(2160),
        ],
        UpscalerProviderKind::OidnTemporal => {
            // OIDN 3 joint temporal denoising & supersampling supports up to 3x per axis.
            let max_w = inputs.internal_size[0].saturating_mul(3);
            let max_h = inputs.internal_size[1].saturating_mul(3);
            [
                inputs.output_size[0].min(max_w),
                inputs.output_size[1].min(max_h),
            ]
        }
        _ => inputs.output_size,
    };
    Ok(out)
}

/// Live in-game upscaler & frame-cap hot-switcher (U1).
/// Tracks provider, quality preset, and frame cap with a monotonic generation
/// counter so the GPU backend recreates the upscaler context on change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveUpscalerSwitch {
    pub provider: UpscalerProviderKind,
    pub quality_index: u8, // 0=DLAA/Native, 1=Quality, 2=Balanced, 3=Performance, 4=UltraPerf
    pub frame_cap_fps: u32,
    pub generation: u64,
}

impl Default for LiveUpscalerSwitch {
    fn default() -> Self {
        Self {
            provider: UpscalerProviderKind::SlangEasuRcas,
            quality_index: 1,
            frame_cap_fps: 60,
            generation: 0,
        }
    }
}

impl LiveUpscalerSwitch {
    pub fn set_provider(&mut self, provider: UpscalerProviderKind) -> bool {
        if self.provider != provider {
            self.provider = provider;
            self.generation = self.generation.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_quality_index(&mut self, quality_index: u8) -> bool {
        let clamped = quality_index.min(4);
        if self.quality_index != clamped {
            self.quality_index = clamped;
            self.generation = self.generation.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_frame_cap(&mut self, fps: u32) -> bool {
        if self.frame_cap_fps != fps {
            self.frame_cap_fps = fps;
            self.generation = self.generation.wrapping_add(1);
            true
        } else {
            false
        }
    }
}

/// Deterministic NaN/Inf validation probe for temporal upscaler inputs (U1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UpscalerProbeReport {
    pub color_non_finite: usize,
    pub depth_non_finite: usize,
    pub motion_non_finite: usize,
    pub exposure_valid: bool,
}

impl UpscalerProbeReport {
    pub fn is_clean(&self) -> bool {
        self.color_non_finite == 0
            && self.depth_non_finite == 0
            && self.motion_non_finite == 0
            && self.exposure_valid
    }
}

/// Probes linear float color, depth, motion-vector, and exposure inputs for NaN/Inf
/// before dispatching to Streamline DLSS / FidelityFX / XeSS.
pub fn probe_upscaler_inputs(
    color_rgba32f: &[f32],
    depth_f32: &[f32],
    motion_rg32f: &[f32],
    exposure: f32,
) -> UpscalerProbeReport {
    UpscalerProbeReport {
        color_non_finite: color_rgba32f.iter().filter(|v| !v.is_finite()).count(),
        depth_non_finite: depth_f32.iter().filter(|v| !v.is_finite()).count(),
        motion_non_finite: motion_rg32f.iter().filter(|v| !v.is_finite()).count(),
        exposure_valid: exposure.is_finite() && exposure > 0.0,
    }
}

/// Clamps quality ratio to actual `output / internal` scale.
pub fn clamp_quality_ratio(internal: [u32; 2], output: [u32; 2]) -> f32 {
    if internal[0] == 0 || internal[1] == 0 {
        return 1.0;
    }
    let rx = output[0] as f32 / internal[0] as f32;
    let ry = output[1] as f32 / internal[1] as f32;
    rx.max(ry).clamp(1.0, 3.0)
}

/// Bilinear RGBA8 upscale fallback (CPU/host path used when no hardware
/// upscaler SDK DLL is installed).
pub fn upscale_bilinear_rgba8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return;
    }
    let byte_len = |width: u32, height: u32| {
        (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)
    };
    if !byte_len(src_w, src_h).is_some_and(|len| len <= src.len())
        || !byte_len(dst_w, dst_h).is_some_and(|len| len <= dst.len())
    {
        return;
    }
    let sx_scale = src_w as f32 / dst_w as f32;
    let sy_scale = src_h as f32 / dst_h as f32;
    for y in 0..dst_h {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = (fy.floor() as u32).min(src_h - 1);
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = (fx.floor() as u32).min(src_w - 1);
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;

            let sample = |px: u32, py: u32, c: usize| -> f32 {
                let idx = (py as usize * src_w as usize + px as usize) * 4 + c;
                f32::from(src[idx])
            };
            let out_idx = (y as usize * dst_w as usize + x as usize) * 4;
            for c in 0..4 {
                let top = sample(x0, y0, c) * (1.0 - wx) + sample(x1, y0, c) * wx;
                let bot = sample(x0, y1, c) * (1.0 - wx) + sample(x1, y1, c) * wx;
                dst[out_idx + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

pub unsafe extern "win64" fn ffx_create_context(
    ctx_out: *mut *mut c_void,
    desc: *const c_void,
    mem_cb: *const c_void,
) -> u32 {
    if ctx_out.is_null() {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    unsafe { ctx_out.write(std::ptr::null_mut()) };
    if desc.is_null() {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    match active_bridge() {
        Some(NativeUpscalerBridge::Ffx { ffi, .. }) => unsafe {
            ffi.create_context(ctx_out, desc, mem_cb)
        },
        Some(NativeUpscalerBridge::Streamline(_)) => ffx_without_provider(
            "ffxCreateContext: only Streamline is loaded; FFX descriptors are not translated to DLSS",
        ),
        _ => FFX_API_RETURN_NO_PROVIDER,
    }
}

pub unsafe extern "win64" fn ffx_destroy_context(
    ctx: *mut *mut c_void,
    mem_cb: *const c_void,
) -> u32 {
    if ctx.is_null() {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    match active_bridge() {
        Some(NativeUpscalerBridge::Ffx { ffi, .. }) => unsafe { ffi.destroy_context(ctx, mem_cb) },
        // No FFX context is ever created over Streamline, and destroying a
        // guest context must not shut down the host's Streamline instance.
        _ => FFX_API_RETURN_NO_PROVIDER,
    }
}

pub unsafe extern "win64" fn ffx_configure(ctx: *mut *mut c_void, desc: *const c_void) -> u32 {
    if ctx.is_null() || desc.is_null() {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    match active_bridge() {
        Some(NativeUpscalerBridge::Ffx { ffi, .. }) => unsafe { ffi.configure(ctx, desc) },
        _ => FFX_API_RETURN_NO_PROVIDER,
    }
}

pub unsafe extern "win64" fn ffx_query(ctx: *mut *mut c_void, desc: *mut c_void) -> u32 {
    // A null context is legal for context-less queries, but the descriptor is required.
    if desc.is_null() {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    match active_bridge() {
        // Over Streamline a query would "succeed" without writing its
        // outputs (render size, jitter, ...), so it fails instead.
        Some(NativeUpscalerBridge::Ffx { ffi, .. }) => unsafe { ffi.query(ctx, desc) },
        _ => FFX_API_RETURN_NO_PROVIDER,
    }
}

/// Pre-HUD temporal upscaler contract selecting between vendor Vulkan providers
/// (FSR 4/3.1, Streamline DLSS, XeSS) and Strata's built-in Slang EASU/RCAS fallback.
#[derive(Debug, Clone)]
pub struct UpscalerContract {
    pub active_provider: UpscalerProviderKind,
    pub dispatches: u64,
}

impl UpscalerContract {
    pub fn probe_default() -> Self {
        let provider = match crate::envx::var("STRATA_UPSCALER")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "fsr4" => UpscalerProviderKind::Fsr4,
            "fsr31" | "fsr3" => UpscalerProviderKind::Fsr31,
            "dlss" | "streamline" => UpscalerProviderKind::StreamlineDlss,
            "xess" => UpscalerProviderKind::XeSS,
            _ => UpscalerProviderKind::SlangEasuRcas,
        };
        Self {
            active_provider: provider,
            dispatches: 0,
        }
    }

    pub fn dispatch_temporal(
        &mut self,
        inputs: &TemporalDispatchInputs,
    ) -> Result<([u32; 2], f32), &'static str> {
        let out_extent = validate_temporal_dispatch(self.active_provider, inputs)?;
        let ratio = clamp_quality_ratio(inputs.internal_size, out_extent);
        self.dispatches += 1;
        Ok((out_extent, ratio))
    }

    /// Returns the expected dynamic Vulkan provider DLL name for `provider`.
    pub const fn provider_dll_name(provider: UpscalerProviderKind) -> Option<&'static str> {
        match provider {
            UpscalerProviderKind::StreamlineDlss => Some("sl.interposer.dll"),
            UpscalerProviderKind::Fsr4 => Some("amd_fidelityfx_vk.dll"),
            UpscalerProviderKind::Fsr31 => Some("ffx_fsr3upscaler_x64.dll"),
            UpscalerProviderKind::XeSS => Some("libxess.dll"),
            UpscalerProviderKind::SlangEasuRcas | UpscalerProviderKind::OidnTemporal => None,
        }
    }

    /// Uses the requested provider when its SDK and device support are verified.
    pub fn select_provider_with_fallback(
        requested: UpscalerProviderKind,
        provider_verified: bool,
    ) -> UpscalerProviderKind {
        Self::select_provider_with_fallback_chain(requested, provider_verified, false)
    }

    /// Uses the requested provider when verified, stepping down `Fsr4 -> Fsr31`
    /// before falling back to `SlangEasuRcas`.
    pub fn select_provider_with_fallback_chain(
        requested: UpscalerProviderKind,
        provider_verified: bool,
        fsr31_verified: bool,
    ) -> UpscalerProviderKind {
        if provider_verified {
            requested
        } else if requested == UpscalerProviderKind::Fsr4 && fsr31_verified {
            UpscalerProviderKind::Fsr31
        } else {
            UpscalerProviderKind::SlangEasuRcas
        }
    }

    /// Verifies that an upscaler/Streamline adapter LUID matches Strata's
    /// selected Vulkan `VkPhysicalDevice` LUID when both are known.
    pub fn verify_adapter_luid(
        vulkan_luid: Option<[u8; 8]>,
        upscaler_luid: Option<[u8; 8]>,
    ) -> bool {
        match (vulkan_luid, upscaler_luid) {
            (Some(vk), Some(up)) if vk != up => {
                eprintln!(
                    "strata-hle: warning: upscaler adapter LUID {:02x?} != Vulkan device LUID {:02x?}; disabling host upscaler bridge",
                    up, vk
                );
                false
            }
            _ => true,
        }
    }

    /// Probes for the requested host SDK DLL (`sl.interposer.dll`, `ffx_fsr3upscaler_x64.dll`,
    /// or `amd_fidelityfx_vk.dll`), stepping down `Fsr4 -> Fsr31 -> SlangEasuRcas`
    /// when unavailable.
    pub fn probe_with_host_bridge(
        requested: UpscalerProviderKind,
    ) -> (Self, Option<NativeUpscalerBridge>) {
        if let Some(bridge) = NativeUpscalerBridge::try_load(requested) {
            return (
                Self {
                    active_provider: requested,
                    dispatches: 0,
                },
                Some(bridge),
            );
        }
        if requested == UpscalerProviderKind::Fsr4 {
            if let Some(bridge) = NativeUpscalerBridge::try_load(UpscalerProviderKind::Fsr31) {
                return (
                    Self {
                        active_provider: UpscalerProviderKind::Fsr31,
                        dispatches: 0,
                    },
                    Some(bridge),
                );
            }
        }
        (
            Self {
                active_provider: UpscalerProviderKind::SlangEasuRcas,
                dispatches: 0,
            },
            None,
        )
    }
}

/// Low-latency pacing hook paired with the active vendor upscaler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatencyHookKind {
    None,
    Reflex,
    AntiLag2,
    XeLL,
}

/// Streamline feature identifiers (NVIDIA Streamline SDK v2.x).
pub const SL_FEATURE_DLSS: u32 = 0;
pub const SL_FEATURE_REFLEX: u32 = 3;
pub const SL_FEATURE_DLSS_G: u32 = 1000;

/// DLSS Super Resolution quality mode (`STRATA_DLSS_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamlineDlssMode {
    Dlaa,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl StreamlineDlssMode {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "dlaa" | "native" => Some(Self::Dlaa),
            "quality" => Some(Self::Quality),
            "balanced" => Some(Self::Balanced),
            "performance" => Some(Self::Performance),
            "ultraperformance" | "ultra_performance" => Some(Self::UltraPerformance),
            _ => None,
        }
    }

    pub const fn render_scale(self) -> f32 {
        match self {
            Self::Dlaa => 1.0,
            Self::Quality => 0.6667,
            Self::Balanced => 0.58,
            Self::Performance => 0.5,
            Self::UltraPerformance => 0.3333,
        }
    }

    pub const fn sl_mode_id(self) -> u32 {
        match self {
            Self::Dlaa => 6,
            Self::Quality => 2,
            Self::Balanced => 3,
            Self::Performance => 1,
            Self::UltraPerformance => 4,
        }
    }
}

/// DLSS Super Resolution model preset (`STRATA_DLSS_PRESET`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamlineDlssPreset {
    Default,
    E,
    F,
    J,
    K,
    L,
    M,
}

impl StreamlineDlssPreset {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "default" | "" => Some(Self::Default),
            "e" => Some(Self::E),
            "f" => Some(Self::F),
            "j" => Some(Self::J),
            "k" => Some(Self::K),
            "l" => Some(Self::L),
            "m" => Some(Self::M),
            _ => None,
        }
    }

    pub const fn preset_id(self) -> u32 {
        match self {
            Self::Default => 0,
            Self::E => 5,
            Self::F => 6,
            Self::J => 10,
            Self::K => 11,
            Self::L => 12,
            Self::M => 13,
        }
    }
}

/// Parsed Streamline DLSS Super Resolution & 2x Frame Generation configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamlineAsked {
    pub dlss: bool,
    pub framegen: bool,
    pub mode: StreamlineDlssMode,
    pub preset: StreamlineDlssPreset,
    pub dir: std::path::PathBuf,
    pub jitter_scale: [f32; 2],
    pub mvec_scale: [f32; 2],
    pub reactive: bool,
    pub hudless: bool,
    pub present_hook: bool,
}

impl StreamlineAsked {
    pub fn parse_from<F>(get: F) -> Result<Self, String>
    where
        F: Fn(&str) -> Option<String>,
    {
        let first = |a: &str, b: &str| get(a).or_else(|| get(b));
        let on = |a: &str, b: &str| first(a, b).is_some_and(|v| v.trim() == "1");
        let parse_pair = |raw: Option<String>| -> [f32; 2] {
            let Some(s) = raw else { return [1.0, 1.0] };
            let mut it = s.split(',').filter_map(|p| p.trim().parse::<f32>().ok());
            match (it.next(), it.next()) {
                (Some(x), Some(y)) if x.is_finite() && y.is_finite() => [x, y],
                (Some(x), None) if x.is_finite() => [x, x],
                _ => [1.0, 1.0],
            }
        };

        let dlss = on("STRATA_DLSS", "STRATA_DLSS");
        let framegen = on("STRATA_FRAMEGEN", "STRATA_FRAMEGEN");
        let mode = match first("STRATA_DLSS_MODE", "STRATA_DLSS_MODE") {
            Some(name) => StreamlineDlssMode::from_name(&name).ok_or_else(|| {
                format!("unknown DLSS mode '{name}': expected dlaa, quality, balanced, performance, ultraperformance")
            })?,
            None if framegen && !dlss => StreamlineDlssMode::Dlaa,
            None => StreamlineDlssMode::Quality,
        };
        let preset = match first("STRATA_DLSS_PRESET", "STRATA_DLSS_PRESET") {
            Some(name) => StreamlineDlssPreset::from_name(&name).ok_or_else(|| {
                format!("unknown DLSS preset '{name}': expected default, e, f, j, k, l, m")
            })?,
            None => StreamlineDlssPreset::Default,
        };
        let dir = first("STRATA_STREAMLINE_DIR", "STRATA_STREAMLINE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(r"C:\dev\sdk\streamline-sdk-v2.14.16\bin\x64")
            });

        Ok(Self {
            dlss,
            framegen,
            mode,
            preset,
            dir,
            jitter_scale: parse_pair(first("STRATA_DLSS_JITTER", "STRATA_DLSS_JITTER")),
            mvec_scale: parse_pair(first("STRATA_DLSS_MV", "STRATA_DLSS_MV")),
            reactive: first("STRATA_DLSS_REACTIVE", "STRATA_DLSS_REACTIVE")
                .is_none_or(|v| v.trim() != "0"),
            hudless: first("STRATA_FRAMEGEN_HUDLESS", "STRATA_FRAMEGEN_HUDLESS")
                .is_none_or(|v| v.trim() != "0"),
            present_hook: on("STRATA_STREAMLINE_PRESENT", "STRATA_STREAMLINE_PRESENT"),
        })
    }

    pub fn from_env() -> Result<Self, String> {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }

    pub const fn any(&self) -> bool {
        self.dlss || self.framegen
    }
}

/// Dynamically loaded Streamline (`sl.interposer.dll`) FFI entry points + Reflex & `slUpgradeInterface` hooks.
#[derive(Debug, Clone, Copy)]
pub struct StreamlineFfi {
    pub sl_init: usize,
    pub sl_shutdown: usize,
    pub sl_is_feature_supported: usize,
    pub sl_evaluate_feature: usize,
    pub sl_upgrade_interface: usize,
    pub sl_set_tag: usize,
    pub sl_set_constants: usize,
    pub sl_get_new_frame_token: usize,
    pub sl_reflex_set_options: usize,
    pub sl_reflex_sleep: usize,
    pub sl_reflex_set_marker: usize,
}

impl StreamlineFfi {
    pub fn has_reflex(&self) -> bool {
        self.sl_reflex_sleep != 0 || self.sl_reflex_set_marker != 0
    }

    pub fn has_upgrade_interface(&self) -> bool {
        self.sl_upgrade_interface != 0
    }

    /// Invokes `slUpgradeInterface(base_interface)` to obtain a Streamline proxy
    /// for a device, command queue, or swap chain.
    ///
    /// # Safety
    /// `base_interface` must point to a valid COM/Vulkan interface pointer slot.
    pub unsafe fn upgrade_interface(&self, base_interface: *mut *mut c_void) -> i32 {
        if self.sl_upgrade_interface == 0 || base_interface.is_null() {
            return -1;
        }
        let f: unsafe extern "C" fn(*mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute(self.sl_upgrade_interface) };
        unsafe { f(base_interface) }
    }

    /// Queries `slIsFeatureSupported(feature, adapter_info)`.
    ///
    /// # Safety
    /// `adapter_info` must be null or point to a valid Streamline adapter info struct.
    pub unsafe fn is_feature_supported(&self, feature: u32, adapter_info: *const c_void) -> i32 {
        if self.sl_is_feature_supported == 0 {
            return -1;
        }
        let f: unsafe extern "C" fn(u32, *const c_void) -> i32 =
            unsafe { std::mem::transmute(self.sl_is_feature_supported) };
        unsafe { f(feature, adapter_info) }
    }

    /// Invokes `slEvaluateFeature(feature, frame_token, inputs, num_inputs, cmd_buffer)`.
    ///
    /// # Safety
    /// Pointers must be valid for the Streamline ABI.
    pub unsafe fn evaluate_feature(
        &self,
        feature: u32,
        frame_token: *const c_void,
        inputs: *const *const c_void,
        num_inputs: u32,
        cmd_buffer: *mut c_void,
    ) -> i32 {
        if self.sl_evaluate_feature == 0 {
            return -1;
        }
        let f: unsafe extern "C" fn(
            u32,
            *const c_void,
            *const *const c_void,
            u32,
            *mut c_void,
        ) -> i32 = unsafe { std::mem::transmute(self.sl_evaluate_feature) };
        unsafe { f(feature, frame_token, inputs, num_inputs, cmd_buffer) }
    }

    /// Invokes `slShutdown()` if loaded.
    ///
    /// # Safety
    /// Caller must ensure Streamline was initialized on this process.
    pub unsafe fn shutdown(&self) -> i32 {
        if self.sl_shutdown == 0 {
            return -1;
        }
        let f: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(self.sl_shutdown) };
        unsafe { f() }
    }
}

/// Dynamically loaded FidelityFX (`ffx_fsr3upscaler_x64.dll` / `amd_fidelityfx_vk.dll`)
/// FFI entry points + optional AMD Anti-Lag 2 hooks.
#[derive(Debug, Clone, Copy)]
pub struct FfxHostFfi {
    pub ffx_create_context: usize,
    pub ffx_destroy_context: usize,
    pub ffx_configure: usize,
    pub ffx_query: usize,
    pub ffx_dispatch: usize,
    pub antilag2_initialize: usize,
    pub antilag2_update: usize,
}

impl FfxHostFfi {
    pub fn has_antilag2(&self) -> bool {
        self.antilag2_update != 0
    }

    pub unsafe fn create_context(
        &self,
        ctx_out: *mut *mut c_void,
        desc: *const c_void,
        mem_cb: *const c_void,
    ) -> u32 {
        if self.ffx_create_context == 0 {
            return FFX_API_RETURN_NO_PROVIDER;
        }
        let f: unsafe extern "win64" fn(*mut *mut c_void, *const c_void, *const c_void) -> u32 =
            unsafe { std::mem::transmute(self.ffx_create_context) };
        unsafe { f(ctx_out, desc, mem_cb) }
    }

    pub unsafe fn destroy_context(&self, ctx: *mut *mut c_void, mem_cb: *const c_void) -> u32 {
        if self.ffx_destroy_context == 0 {
            return FFX_API_RETURN_NO_PROVIDER;
        }
        let f: unsafe extern "win64" fn(*mut *mut c_void, *const c_void) -> u32 =
            unsafe { std::mem::transmute(self.ffx_destroy_context) };
        unsafe { f(ctx, mem_cb) }
    }

    pub unsafe fn configure(&self, ctx: *mut *mut c_void, desc: *const c_void) -> u32 {
        if self.ffx_configure == 0 {
            return FFX_API_RETURN_NO_PROVIDER;
        }
        let f: unsafe extern "win64" fn(*mut *mut c_void, *const c_void) -> u32 =
            unsafe { std::mem::transmute(self.ffx_configure) };
        unsafe { f(ctx, desc) }
    }

    pub unsafe fn query(&self, ctx: *mut *mut c_void, desc: *mut c_void) -> u32 {
        if self.ffx_query == 0 {
            return FFX_API_RETURN_NO_PROVIDER;
        }
        let f: unsafe extern "win64" fn(*mut *mut c_void, *mut c_void) -> u32 =
            unsafe { std::mem::transmute(self.ffx_query) };
        unsafe { f(ctx, desc) }
    }

    pub unsafe fn dispatch(&self, ctx: *mut *mut c_void, desc: *const c_void) -> u32 {
        if self.ffx_dispatch == 0 {
            return FFX_API_RETURN_NO_PROVIDER;
        }
        let f: unsafe extern "win64" fn(*mut *mut c_void, *const c_void) -> u32 =
            unsafe { std::mem::transmute(self.ffx_dispatch) };
        unsafe { f(ctx, desc) }
    }
}

/// Dynamically loaded Intel XeSS (`libxess.dll`) FFI entry points + optional XeLL & XeSS-FG hooks.
#[derive(Debug, Clone, Copy)]
pub struct XeSSFfi {
    pub xess_vk_create_context: usize,
    pub xess_destroy_context: usize,
    pub xess_vk_execute: usize,
    pub xess_set_jitter_scale: usize,
    pub xell_sleep: usize,
    pub xess_fg_create_context: usize,
    pub xess_fg_destroy_context: usize,
    pub xess_fg_execute: usize,
}

impl XeSSFfi {
    pub fn has_xell(&self) -> bool {
        self.xell_sleep != 0
    }

    pub fn has_framegen(&self) -> bool {
        self.xess_fg_create_context != 0
            && self.xess_fg_destroy_context != 0
            && self.xess_fg_execute != 0
    }
}

/// Active native host upscaler SDK bridge loaded dynamically at runtime.
#[derive(Debug, Clone, Copy)]
pub enum NativeUpscalerBridge {
    Streamline(StreamlineFfi),
    Ffx {
        provider: UpscalerProviderKind,
        ffi: FfxHostFfi,
    },
    XeSS(XeSSFfi),
}

static ACTIVE_BRIDGE: std::sync::OnceLock<Option<NativeUpscalerBridge>> =
    std::sync::OnceLock::new();

/// Returns the cached native upscaler bridge probed from `STRATA_UPSCALER` / host DLLs.
/// When `STRATA_UPSCALER` is unset, probes host FidelityFX (`amd_fidelityfx_loader_dx12.dll` /
/// `amd_fidelityfx_vk.dll`) and Streamline DLSS (`sl.interposer.dll`) before falling back.
pub fn active_bridge() -> Option<NativeUpscalerBridge> {
    *ACTIVE_BRIDGE.get_or_init(|| {
        let req = UpscalerContract::probe_default().active_provider;
        if req != UpscalerProviderKind::SlangEasuRcas {
            return NativeUpscalerBridge::try_load(req);
        }
        NativeUpscalerBridge::try_load(UpscalerProviderKind::Fsr4)
            .or_else(|| NativeUpscalerBridge::try_load(UpscalerProviderKind::Fsr31))
            .or_else(|| NativeUpscalerBridge::try_load(UpscalerProviderKind::StreamlineDlss))
            .or_else(|| NativeUpscalerBridge::try_load(UpscalerProviderKind::XeSS))
    })
}

/// Resolves a vendor upscaler/FG DLL name to an absolute path under explicit
/// `STRATA_*_DIR` overrides or `<STRATA_HOME|LOCALAPPDATA/Strata>/sdk/<vendor>`,
/// falling back to the bare `dll_name` (System32 search) if not found.
pub fn resolve_sdk_dll_path(provider: UpscalerProviderKind, dll_name: &str) -> String {
    let (env_key, vendor_subdir) = match provider {
        UpscalerProviderKind::Fsr4 | UpscalerProviderKind::Fsr31 => {
            ("STRATA_FIDELITYFX_DIR", "amd")
        }
        UpscalerProviderKind::StreamlineDlss => ("STRATA_STREAMLINE_DIR", "nvidia"),
        UpscalerProviderKind::XeSS => ("STRATA_XESS_DIR", "intel"),
        UpscalerProviderKind::SlangEasuRcas | UpscalerProviderKind::OidnTemporal => {
            return dll_name.to_string();
        }
    };
    if let Ok(dir) = crate::envx::var(env_key) {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            let candidate = std::path::Path::new(trimmed).join(dll_name);
            if candidate.is_file() {
                return candidate.to_string_lossy().into_owned();
            }
        }
    }
    let home_root = crate::envx::var("STRATA_HOME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .map(|base| std::path::PathBuf::from(base).join("Strata"))
        });
    if let Some(root) = home_root {
        let candidate = root.join("sdk").join(vendor_subdir).join(dll_name);
        if candidate.is_file() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    dll_name.to_string()
}

impl NativeUpscalerBridge {
    /// Attempts to dynamically load the host SDK DLL and required FFI symbols for `provider`.
    /// Returns `None` if the DLL or any required export is missing, triggering automatic
    /// fallback to built-in Slang EASU/RCAS.
    pub fn try_load(provider: UpscalerProviderKind) -> Option<Self> {
        let dll = UpscalerContract::provider_dll_name(provider)?;
        match provider {
            UpscalerProviderKind::StreamlineDlss => {
                let dll_path = resolve_sdk_dll_path(provider, dll);
                let sl_init = crate::loader::host_export(&dll_path, "slInit");
                let sl_shutdown = crate::loader::host_export(&dll_path, "slShutdown");
                let sl_is_feature_supported =
                    crate::loader::host_export(&dll_path, "slIsFeatureSupported");
                let sl_evaluate_feature =
                    crate::loader::host_export(&dll_path, "slEvaluateFeature");
                if sl_init != 0
                    && sl_shutdown != 0
                    && sl_is_feature_supported != 0
                    && sl_evaluate_feature != 0
                {
                    let sl_upgrade_interface =
                        crate::loader::host_export(&dll_path, "slUpgradeInterface");
                    let sl_set_tag = crate::loader::host_export(&dll_path, "slSetTag");
                    let sl_set_constants = crate::loader::host_export(&dll_path, "slSetConstants");
                    let sl_get_new_frame_token =
                        crate::loader::host_export(&dll_path, "slGetNewFrameToken");
                    let sl_reflex_set_options =
                        crate::loader::host_export(&dll_path, "slReflexSetOptions");
                    let sl_reflex_sleep = crate::loader::host_export(&dll_path, "slReflexSleep");
                    let sl_reflex_set_marker =
                        crate::loader::host_export(&dll_path, "slReflexSetMarker");
                    Some(Self::Streamline(StreamlineFfi {
                        sl_init,
                        sl_shutdown,
                        sl_is_feature_supported,
                        sl_evaluate_feature,
                        sl_upgrade_interface,
                        sl_set_tag,
                        sl_set_constants,
                        sl_get_new_frame_token,
                        sl_reflex_set_options,
                        sl_reflex_sleep,
                        sl_reflex_set_marker,
                    }))
                } else {
                    None
                }
            }
            UpscalerProviderKind::Fsr31 | UpscalerProviderKind::Fsr4 => {
                for candidate in ["amd_fidelityfx_loader_dx12.dll", dll] {
                    let cand_path = resolve_sdk_dll_path(provider, candidate);
                    let ffx_create_context =
                        crate::loader::host_export(&cand_path, "ffxCreateContext");
                    let ffx_destroy_context =
                        crate::loader::host_export(&cand_path, "ffxDestroyContext");
                    let ffx_configure = crate::loader::host_export(&cand_path, "ffxConfigure");
                    let ffx_query = crate::loader::host_export(&cand_path, "ffxQuery");
                    let ffx_dispatch = crate::loader::host_export(&cand_path, "ffxDispatch");
                    if ffx_create_context != 0 && ffx_destroy_context != 0 && ffx_dispatch != 0 {
                        let antilag_path = resolve_sdk_dll_path(provider, "amd_antilag2.dll");
                        let antilag2_initialize =
                            crate::loader::host_export(&antilag_path, "amdAntiLag2Initialize");
                        let antilag2_update =
                            crate::loader::host_export(&antilag_path, "amdAntiLag2Update");
                        return Some(Self::Ffx {
                            provider,
                            ffi: FfxHostFfi {
                                ffx_create_context,
                                ffx_destroy_context,
                                ffx_configure,
                                ffx_query,
                                ffx_dispatch,
                                antilag2_initialize,
                                antilag2_update,
                            },
                        });
                    }
                }
                None
            }
            UpscalerProviderKind::XeSS => {
                let dll_path = resolve_sdk_dll_path(provider, dll);
                let xess_vk_create_context =
                    crate::loader::host_export(&dll_path, "xessVKCreateContext");
                let xess_destroy_context =
                    crate::loader::host_export(&dll_path, "xessDestroyContext");
                let xess_vk_execute = crate::loader::host_export(&dll_path, "xessVKExecute");
                let xess_set_jitter_scale =
                    crate::loader::host_export(&dll_path, "xessSetJitterScale");
                if xess_vk_create_context != 0 && xess_destroy_context != 0 && xess_vk_execute != 0
                {
                    let xell_path = resolve_sdk_dll_path(provider, "libxell.dll");
                    let xell_sleep = crate::loader::host_export(&xell_path, "xellSleep");
                    let xess_fg_path = resolve_sdk_dll_path(provider, "libxess_fg.dll");
                    let xess_fg_create_context =
                        crate::loader::host_export(&xess_fg_path, "xessFGCreateContext");
                    let xess_fg_destroy_context =
                        crate::loader::host_export(&xess_fg_path, "xessFGDestroyContext");
                    let xess_fg_execute =
                        crate::loader::host_export(&xess_fg_path, "xessFGExecute");
                    Some(Self::XeSS(XeSSFfi {
                        xess_vk_create_context,
                        xess_destroy_context,
                        xess_vk_execute,
                        xess_set_jitter_scale,
                        xell_sleep,
                        xess_fg_create_context,
                        xess_fg_destroy_context,
                        xess_fg_execute,
                    }))
                } else {
                    None
                }
            }
            UpscalerProviderKind::SlangEasuRcas | UpscalerProviderKind::OidnTemporal => None,
        }
    }

    pub fn provider(&self) -> UpscalerProviderKind {
        match self {
            Self::Streamline(_) => UpscalerProviderKind::StreamlineDlss,
            Self::Ffx { provider, .. } => *provider,
            Self::XeSS(_) => UpscalerProviderKind::XeSS,
        }
    }

    /// Returns which low-latency pacing hook is active for this bridge.
    pub fn latency_hook(&self) -> LatencyHookKind {
        match self {
            Self::Streamline(sl) if sl.has_reflex() => LatencyHookKind::Reflex,
            Self::Ffx { ffi, .. } if ffi.has_antilag2() => LatencyHookKind::AntiLag2,
            Self::XeSS(x) if x.has_xell() => LatencyHookKind::XeLL,
            _ => LatencyHookKind::None,
        }
    }
}

/// Dispatches to the loaded FidelityFX provider, or returns
/// `FFX_API_RETURN_NO_PROVIDER` so the display falls back to Slang EASU+RCAS.
/// An FFX dispatch descriptor is not a Streamline input structure, so it is
/// never handed to `slEvaluateFeature`.
pub unsafe extern "win64" fn ffx_dispatch(ctx: *mut *mut c_void, desc: *const c_void) -> u32 {
    if ctx.is_null() || desc.is_null() {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    match active_bridge() {
        Some(NativeUpscalerBridge::Ffx { ffi, .. }) => unsafe { ffi.dispatch(ctx, desc) },
        Some(NativeUpscalerBridge::Streamline(_)) => ffx_without_provider(
            "ffxDispatch: only Streamline is loaded; FFX descriptors are not translated to DLSS",
        ),
        _ => FFX_API_RETURN_NO_PROVIDER,
    }
}
pub fn resolve_upscaler_hle(dll_lower: &str, func_name: &str) -> Option<usize> {
    match dll_lower {
        "amd_fidelityfx_loader_xbox.dll"
        | "amd_fidelityfx_upscaler_xbox.dll"
        | "amd_fidelityfx_loader_dx12.dll"
        | "amd_fidelityfx_upscaler_dx12.dll"
        | "amd_fidelityfx_dx12.dll"
        | "amd_fidelityfx_vk.dll" => Some(match func_name {
            "ffxCreateContext" => ffx_create_context as *const () as usize,
            "ffxDestroyContext" => ffx_destroy_context as *const () as usize,
            "ffxConfigure" => ffx_configure as *const () as usize,
            "ffxQuery" => ffx_query as *const () as usize,
            "ffxDispatch" => ffx_dispatch as *const () as usize,
            _ => return None,
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_fidelityfx_descriptors_fail() {
        let mut ctx = std::ptr::null_mut();
        let desc = [0u64; 2];
        assert_eq!(
            unsafe { ffx_create_context(&mut ctx, desc.as_ptr().cast(), std::ptr::null()) },
            FFX_API_RETURN_NO_PROVIDER
        );
        assert!(ctx.is_null());
        assert_eq!(
            unsafe { ffx_dispatch(&mut ctx, desc.as_ptr().cast()) },
            FFX_API_RETURN_NO_PROVIDER
        );
    }

    #[test]
    fn bilinear_rejects_invalid_buffer_geometry() {
        let mut dst = [17; 4];
        upscale_bilinear_rgba8(&[255; 4], 1, 1, &mut dst, u32::MAX, u32::MAX);
        upscale_bilinear_rgba8(&[255; 4], 2, 1, &mut dst, 1, 1);
        assert_eq!(dst, [17; 4]);
    }

    #[test]
    fn bilinear_upscale() {
        let src = [
            255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        let mut dst = vec![0u8; 4 * 4 * 4];
        upscale_bilinear_rgba8(&src, 2, 2, &mut dst, 4, 4);
        assert_eq!(&dst[0..4], &[255, 0, 0, 255]);
    }

    #[test]
    fn temporal_upscaler_contract_validates_and_clamps() {
        let mut contract = UpscalerContract {
            active_provider: UpscalerProviderKind::Fsr4,
            dispatches: 0,
        };
        let inputs = TemporalDispatchInputs {
            internal_size: [1280, 720],
            output_size: [3840, 2160],
            jitter: Some([0.25, -0.25]),
            phase_count: 8,
            reset: false,
            exposure: 1.0,
            has_motion_vectors: true,
            has_depth: true,
        };
        let (out, ratio) = contract.dispatch_temporal(&inputs).unwrap();
        assert_eq!(out, [1920, 1080]); // Console FFX 1080p safety cap
        assert!((ratio - 1.5).abs() < 0.01);
        assert_eq!(contract.dispatches, 1);

        let dlss_missing_jitter = TemporalDispatchInputs {
            jitter: None,
            ..inputs
        };
        assert!(
            validate_temporal_dispatch(UpscalerProviderKind::StreamlineDlss, &dlss_missing_jitter)
                .is_err()
        );
    }

    #[test]
    fn host_bridge_falls_back_to_slang_when_sdk_dll_absent() {
        for req in [
            UpscalerProviderKind::StreamlineDlss,
            UpscalerProviderKind::Fsr31,
            UpscalerProviderKind::Fsr4,
            UpscalerProviderKind::SlangEasuRcas,
        ] {
            let (contract, bridge) = UpscalerContract::probe_with_host_bridge(req);
            if bridge.is_none() {
                assert_eq!(
                    contract.active_provider,
                    UpscalerProviderKind::SlangEasuRcas
                );
            } else {
                assert_eq!(contract.active_provider, req);
            }
        }
    }

    #[test]
    fn ffx_host_ffi_dispatches_and_reports_latency_hooks() {
        unsafe extern "win64" fn mock_create(
            out: *mut *mut c_void,
            _desc: *const c_void,
            _mem: *const c_void,
        ) -> u32 {
            unsafe { *out = 0x1234 as *mut c_void };
            0
        }
        unsafe extern "win64" fn mock_dispatch(
            _ctx: *mut *mut c_void,
            _desc: *const c_void,
        ) -> u32 {
            0
        }
        let ffi = FfxHostFfi {
            ffx_create_context: mock_create as *const () as usize,
            ffx_destroy_context: 0,
            ffx_configure: 0,
            ffx_query: 0,
            ffx_dispatch: mock_dispatch as *const () as usize,
            antilag2_initialize: 0,
            antilag2_update: 0xdead_beef,
        };
        let mut ctx = std::ptr::null_mut();
        assert_eq!(
            unsafe { ffi.create_context(&mut ctx, std::ptr::null(), std::ptr::null()) },
            0
        );
        assert_eq!(ctx as usize, 0x1234);
        assert_eq!(unsafe { ffi.dispatch(&mut ctx, std::ptr::null()) }, 0);
        assert_eq!(
            NativeUpscalerBridge::Ffx {
                provider: UpscalerProviderKind::Fsr31,
                ffi,
            }
            .latency_hook(),
            LatencyHookKind::AntiLag2
        );
    }

    #[test]
    fn u1_pc_ffx_4k_live_switch_and_nan_probe() {
        let inputs = TemporalDispatchInputs {
            internal_size: [2560, 1440],
            output_size: [3840, 2160],
            jitter: Some([0.1, -0.2]),
            phase_count: 16,
            reset: false,
            exposure: 1.0,
            has_motion_vectors: true,
            has_depth: true,
        };
        // Console FFX caps to 1080p; PC FidelityFX 4.1.2 allows 4K
        assert_eq!(
            validate_temporal_dispatch_ex(UpscalerProviderKind::Fsr4, &inputs, false).unwrap(),
            [1920, 1080]
        );
        assert_eq!(
            validate_temporal_dispatch_ex(UpscalerProviderKind::Fsr4, &inputs, true).unwrap(),
            [3840, 2160]
        );

        let mut sw = LiveUpscalerSwitch::default();
        assert!(sw.set_provider(UpscalerProviderKind::Fsr4));
        assert!(!sw.set_provider(UpscalerProviderKind::Fsr4));
        assert!(sw.set_quality_index(2));
        assert!(sw.set_frame_cap(120));
        assert_eq!(sw.generation, 3);

        let clean = probe_upscaler_inputs(&[0.5, 0.5, 0.5, 1.0], &[0.9], &[0.1, -0.1], 1.0);
        assert!(clean.is_clean());
        let dirty = probe_upscaler_inputs(
            &[f32::NAN, 0.5],
            &[f32::INFINITY],
            &[0.0, f32::NEG_INFINITY],
            0.0,
        );
        assert!(!dirty.is_clean());
        assert_eq!(dirty.color_non_finite, 1);
        assert_eq!(dirty.depth_non_finite, 1);
        assert_eq!(dirty.motion_non_finite, 1);
        assert!(!dirty.exposure_valid);
    }

    #[test]
    fn streamline_asked_parses_dlss_sr_fg_modes_and_presets() {
        let asked = StreamlineAsked::parse_from(|k| match k {
            "STRATA_DLSS" => Some("1".into()),
            "STRATA_FRAMEGEN" => Some("1".into()),
            "STRATA_DLSS_MODE" => Some("balanced".into()),
            "STRATA_DLSS_PRESET" => Some("k".into()),
            "STRATA_DLSS_JITTER" => Some("-1.0,1.0".into()),
            "STRATA_DLSS_REACTIVE" => Some("0".into()),
            _ => None,
        })
        .unwrap();
        assert!(asked.dlss && asked.framegen && asked.any());
        assert_eq!(asked.mode, StreamlineDlssMode::Balanced);
        assert_eq!(asked.preset, StreamlineDlssPreset::K);
        assert_eq!(asked.jitter_scale, [-1.0, 1.0]);
        assert!(!asked.reactive);

        // FG-only defaults to DLAA native scale
        let fg_only = StreamlineAsked::parse_from(|k| match k {
            "STRATA_FRAMEGEN" => Some("1".into()),
            _ => None,
        })
        .unwrap();
        assert!(!fg_only.dlss && fg_only.framegen);
        assert_eq!(fg_only.mode, StreamlineDlssMode::Dlaa);

        // Unknown mode/preset rejected
        assert!(
            StreamlineAsked::parse_from(|k| { (k == "STRATA_DLSS_MODE").then(|| "bogus".into()) })
                .is_err()
        );
    }

    #[test]
    fn streamline_ffi_upgrade_interface_and_evaluate_feature() {
        unsafe extern "C" fn mock_upgrade(iface: *mut *mut c_void) -> i32 {
            unsafe { *iface = 0xCAFE_BABE as *mut c_void };
            0
        }
        unsafe extern "C" fn mock_supported(feature: u32, _info: *const c_void) -> i32 {
            if feature == SL_FEATURE_DLSS || feature == SL_FEATURE_DLSS_G {
                0
            } else {
                -1
            }
        }
        unsafe extern "C" fn mock_eval(
            feature: u32,
            _token: *const c_void,
            _inputs: *const *const c_void,
            num_inputs: u32,
            _cmd: *mut c_void,
        ) -> i32 {
            if feature == SL_FEATURE_DLSS && num_inputs == 1 {
                0
            } else {
                -1
            }
        }
        let sl = StreamlineFfi {
            sl_init: 1,
            sl_shutdown: 1,
            sl_is_feature_supported: mock_supported as *const () as usize,
            sl_evaluate_feature: mock_eval as *const () as usize,
            sl_upgrade_interface: mock_upgrade as *const () as usize,
            sl_set_tag: 0,
            sl_set_constants: 0,
            sl_get_new_frame_token: 0,
            sl_reflex_set_options: 0,
            sl_reflex_sleep: 1,
            sl_reflex_set_marker: 0,
        };
        assert!(sl.has_upgrade_interface());
        assert!(sl.has_reflex());
        let mut iface = 0x1111 as *mut c_void;
        assert_eq!(unsafe { sl.upgrade_interface(&mut iface) }, 0);
        assert_eq!(iface as usize, 0xCAFE_BABE);
        assert_eq!(
            unsafe { sl.is_feature_supported(SL_FEATURE_DLSS_G, std::ptr::null()) },
            0
        );
        let dummy_desc = 0u64;
        let inputs = [&dummy_desc as *const u64 as *const c_void];
        assert_eq!(
            unsafe {
                sl.evaluate_feature(
                    SL_FEATURE_DLSS,
                    std::ptr::null(),
                    inputs.as_ptr(),
                    1,
                    std::ptr::null_mut(),
                )
            },
            0
        );
    }
}

// ============================================================================
// Temporal History Reset & Portable Slang Fallback Resolution
// ============================================================================

/// Resolved upscaler dispatch plan after validating provider availability,
/// temporal inputs, and history reset conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedUpscalerDispatch {
    pub provider: UpscalerProviderKind,
    pub output_size: [u32; 2],
    pub history_reset: bool,
    pub used_spatial_fallback: bool,
}

/// Tracks temporal history validity across frames so resolution changes or
/// provider switches automatically force a history reset.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TemporalHistoryState {
    last_provider: Option<UpscalerProviderKind>,
    last_internal_size: [u32; 2],
    last_output_size: [u32; 2],
}

impl TemporalHistoryState {
    /// Validate `requested_provider` with `inputs`, falling back to portable
    /// [`UpscalerProviderKind::SlangEasuRcas`] whenever the provider is not
    /// loaded or temporal inputs are incomplete/invalid. Automatically forces
    /// `history_reset = true` on resolution or provider changes.
    pub fn resolve_or_fallback(
        &mut self,
        requested_provider: UpscalerProviderKind,
        provider_loaded: bool,
        inputs: &TemporalDispatchInputs,
        pc_host_ffx: bool,
    ) -> Result<ResolvedUpscalerDispatch, &'static str> {
        let mut provider = if provider_loaded {
            requested_provider
        } else {
            UpscalerProviderKind::SlangEasuRcas
        };
        let mut used_spatial_fallback = provider != requested_provider;

        let output_size = match validate_temporal_dispatch_ex(provider, inputs, pc_host_ffx) {
            Ok(out) => out,
            Err(_) if provider != UpscalerProviderKind::SlangEasuRcas => {
                provider = UpscalerProviderKind::SlangEasuRcas;
                used_spatial_fallback = true;
                validate_temporal_dispatch_ex(provider, inputs, pc_host_ffx)?
            }
            Err(e) => return Err(e),
        };

        let history_reset = inputs.reset
            || self.last_provider != Some(provider)
            || self.last_internal_size != inputs.internal_size
            || self.last_output_size != output_size;

        self.last_provider = Some(provider);
        self.last_internal_size = inputs.internal_size;
        self.last_output_size = output_size;

        Ok(ResolvedUpscalerDispatch {
            provider,
            output_size,
            history_reset,
            used_spatial_fallback,
        })
    }
}

#[cfg(test)]
mod temporal_history_fallback_tests {
    use super::*;

    #[test]
    fn falls_back_to_slang_when_temporal_inputs_missing_and_resets_history_on_resize() {
        let mut history = TemporalHistoryState::default();
        let bad_temporal = TemporalDispatchInputs {
            internal_size: [1280, 720],
            output_size: [1920, 1080],
            jitter: None,
            phase_count: 8,
            reset: false,
            exposure: 1.0,
            has_motion_vectors: false,
            has_depth: true,
        };
        let r0 = history
            .resolve_or_fallback(UpscalerProviderKind::Fsr4, true, &bad_temporal, true)
            .expect("spatial fallback should succeed");
        assert_eq!(r0.provider, UpscalerProviderKind::SlangEasuRcas);
        assert!(r0.used_spatial_fallback);
        assert!(r0.history_reset);

        let good_temporal = TemporalDispatchInputs {
            internal_size: [1280, 720],
            output_size: [2560, 1440],
            jitter: Some([0.25, -0.25]),
            phase_count: 8,
            reset: false,
            exposure: 1.0,
            has_motion_vectors: true,
            has_depth: true,
        };
        let r1 = history
            .resolve_or_fallback(UpscalerProviderKind::Fsr4, true, &good_temporal, true)
            .unwrap();
        assert_eq!(r1.provider, UpscalerProviderKind::Fsr4);
        assert!(!r1.used_spatial_fallback);
        assert!(r1.history_reset); // provider & output size changed

        let r2 = history
            .resolve_or_fallback(UpscalerProviderKind::Fsr4, true, &good_temporal, true)
            .unwrap();
        assert!(!r2.history_reset); // stable frame
    }
}
