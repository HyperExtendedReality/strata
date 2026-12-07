//! Measured bare-launch hardware defaults, RDNA2/RDNA3 FSR 4/3 fallback matrix,
//! Series S upscale grey-out, ultrawide Series X gating, and non-DLSS GPU fallback (Item #57).

use serde::{Deserialize, Serialize};

/// Environment variable controlling measured bare-launch defaults (`STRATA_DEFAULTS=0` disables).
pub const DEFAULTS_ENV: &str = "STRATA_DEFAULTS";

/// Detected GPU vendor family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuVendor {
    NvidiaRtx,
    NvidiaLegacy,
    AmdRdna4,
    AmdRdna2Or3,
    AmdLegacy,
    Intel,
    Unknown,
}

/// Target console profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ConsoleProfile {
    SeriesX,
    SeriesS,
}

/// Selected upscaler from hardware defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DefaultUpscaler {
    Disabled,
    Native,
    Dlss,
    Fsr4,
    Fsr3,
    Xess,
}

/// Selected frame generation mode from hardware defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DefaultFrameGen {
    Off,
    DlssFg2x,
    Fsr4Fg,
    Fsr3Fg,
    XessFg,
    MagpieXessFg,
}

/// FSR 4 inference precision selected from GPU architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Fsr4Precision {
    Fp8,
    Int8,
}

/// Low-latency pacing provider selected from GPU vendor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DefaultLowLatency {
    #[default]
    None,
    Reflex,
    AntiLag2,
    XeLL,
}

/// VRAM tier bucket used for memory and streaming presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VramTier {
    Low4Gb,
    Balanced8Gb,
    High12Gb,
    Ultra20GbPlus,
}

impl VramTier {
    pub fn from_vram_gib(vram_gib: u32) -> Self {
        if vram_gib >= 20 {
            Self::Ultra20GbPlus
        } else if vram_gib >= 12 {
            Self::High12Gb
        } else if vram_gib >= 8 {
            Self::Balanced8Gb
        } else {
            Self::Low4Gb
        }
    }
}

/// Converts reported VRAM bytes to the nearest whole GiB (minimum 1 GiB) so
/// 8 GB GPUs reporting ~7895 MiB classify as 8 GiB (`Balanced8Gb`).
pub fn vram_bytes_to_gib(bytes: u64) -> u32 {
    const HALF_GIB: u64 = 512 * 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    ((bytes.saturating_add(HALF_GIB)) / GIB).max(1) as u32
}

/// Hardware probe inputs for computing measured launch defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProbe {
    pub adapter_name: String,
    pub vendor: GpuVendor,
    pub vram_gib: u32,
    pub console: ConsoleProfile,
    pub output_width: u32,
    pub output_height: u32,
}

/// Computed launch defaults for a given hardware configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchDefaults {
    pub upscaler: DefaultUpscaler,
    pub upscaler_greyed_out: bool,
    pub frame_gen: DefaultFrameGen,
    #[serde(default)]
    pub fsr4_precision: Option<Fsr4Precision>,
    #[serde(default)]
    pub low_latency: DefaultLowLatency,
    pub vram_tier: VramTier,
    pub console: ConsoleProfile,
    pub ultrawide_gated_to_series_x: bool,
    pub reason: String,
}

/// Classify a GPU adapter name into a vendor/architecture bucket.
pub fn classify_adapter(name: &str) -> GpuVendor {
    let lower = name.to_ascii_lowercase();
    if lower.contains("nvidia") || lower.contains("geforce") || lower.contains("quadro") {
        if lower.contains("rtx") {
            GpuVendor::NvidiaRtx
        } else {
            GpuVendor::NvidiaLegacy
        }
    } else if lower.contains("amd") || lower.contains("radeon") {
        if lower.contains("9070")
            || lower.contains("9060")
            || lower.contains("9050")
            || lower.contains("rdna 4")
            || lower.contains("rdna4")
        {
            GpuVendor::AmdRdna4
        } else if lower.contains("6000")
            || lower.contains("6600")
            || lower.contains("6700")
            || lower.contains("6800")
            || lower.contains("6900")
            || lower.contains("6950")
            || lower.contains("7000")
            || lower.contains("7600")
            || lower.contains("7700")
            || lower.contains("7800")
            || lower.contains("7900")
            || lower.contains("rdna 2")
            || lower.contains("rdna 3")
        {
            GpuVendor::AmdRdna2Or3
        } else {
            GpuVendor::AmdLegacy
        }
    } else if lower.contains("intel")
        || lower.contains("arc")
        || lower.contains("b580")
        || lower.contains("b570")
        || lower.contains("a770")
        || lower.contains("a750")
        || lower.contains("a580")
        || lower.contains("a380")
    {
        GpuVendor::Intel
    } else {
        GpuVendor::Unknown
    }
}

/// Returns true unless `STRATA_DEFAULTS=0` explicitly disables measured bare-launch defaults.
pub fn defaults_enabled() -> bool {
    std::env::var(DEFAULTS_ENV)
        .map(|v| !matches!(v.trim(), "0" | "false" | "FALSE" | "off" | "OFF"))
        .unwrap_or(true)
}

/// Resolve measured hardware defaults for bare launches.
///
/// Rules:
/// - Ultrawide aspect ratios (> 16:9, e.g. 21:9 / 32:9) automatically gate to `SeriesX`
///   because Series S dynamic scaling clips ultrawide viewports.
/// - `SeriesS` greys out upscaler selection (`upscaler_greyed_out = true`, `Disabled`).
/// - RX 6000/7000 (`AmdRdna2Or3`): FSR 4 default + FSR 3 FG fallback.
/// - RX 9000 (`AmdRdna4`): FSR 4 default + Magpie XeSS FG recommendation.
/// - NVIDIA RTX (`NvidiaRtx`): DLSS default + DLSS FG 2x (on >=12 GB) or Off (on <=8 GB).
/// - Non-DLSS GPUs (`NvidiaLegacy`, `Intel`, `AmdLegacy`, `Unknown`): FSR 3 fallback (never DLSS).
pub fn resolve_defaults(probe: &HardwareProbe) -> LaunchDefaults {
    let vram_tier = VramTier::from_vram_gib(probe.vram_gib);
    let is_ultrawide = probe.output_height > 0
        && (probe.output_width as u64 * 9) > (probe.output_height as u64 * 17);

    let (effective_console, ultrawide_gated_to_series_x) =
        if is_ultrawide && probe.console == ConsoleProfile::SeriesS {
            (ConsoleProfile::SeriesX, true)
        } else {
            (probe.console, false)
        };

    if effective_console == ConsoleProfile::SeriesS {
        return LaunchDefaults {
            upscaler: DefaultUpscaler::Disabled,
            upscaler_greyed_out: true,
            frame_gen: DefaultFrameGen::Off,
            fsr4_precision: None,
            low_latency: DefaultLowLatency::None,
            vram_tier,
            console: effective_console,
            ultrawide_gated_to_series_x: false,
            reason: "Series S profile disables host upscaler (upscale control greyed out)".into(),
        };
    }

    let (upscaler, frame_gen, fsr4_precision, low_latency, reason) = match probe.vendor {
        GpuVendor::AmdRdna2Or3 => {
            let fg = if matches!(vram_tier, VramTier::Low4Gb) {
                DefaultFrameGen::Off
            } else {
                DefaultFrameGen::Fsr3Fg
            };
            (
                DefaultUpscaler::Fsr4,
                fg,
                Some(Fsr4Precision::Int8),
                DefaultLowLatency::AntiLag2,
                "RX 6000/7000 (RDNA2/RDNA3): INT8 FSR 4 default with FSR 3 FG + Anti-Lag 2",
            )
        }
        GpuVendor::AmdRdna4 => (
            DefaultUpscaler::Fsr4,
            DefaultFrameGen::Fsr4Fg,
            Some(Fsr4Precision::Fp8),
            DefaultLowLatency::AntiLag2,
            "RX 9000 (RDNA4): FP8 FSR 4.1.2 default with FSR 4 FG + Anti-Lag 2",
        ),
        GpuVendor::NvidiaRtx => {
            let fg = if matches!(vram_tier, VramTier::High12Gb | VramTier::Ultra20GbPlus) {
                DefaultFrameGen::DlssFg2x
            } else {
                DefaultFrameGen::Off
            };
            (
                DefaultUpscaler::Dlss,
                fg,
                None,
                DefaultLowLatency::Reflex,
                "NVIDIA RTX: DLSS (latest transformer preset) + Reflex (FG enabled on >=12 GB VRAM)",
            )
        }
        GpuVendor::NvidiaLegacy | GpuVendor::AmdLegacy | GpuVendor::Unknown => (
            DefaultUpscaler::Fsr3,
            DefaultFrameGen::Off,
            None,
            DefaultLowLatency::None,
            "Non-DLSS GPU fallback: FSR 3 instead of DLSS",
        ),
        GpuVendor::Intel => {
            let fg = if matches!(vram_tier, VramTier::Low4Gb) {
                DefaultFrameGen::Off
            } else {
                DefaultFrameGen::XessFg
            };
            (
                DefaultUpscaler::Xess,
                fg,
                None,
                DefaultLowLatency::XeLL,
                "Intel Arc/Xe: XeSS + XeLL default (XeSS FG enabled on >=8 GB VRAM)",
            )
        }
    };

    LaunchDefaults {
        upscaler,
        upscaler_greyed_out: false,
        frame_gen,
        fsr4_precision,
        low_latency,
        vram_tier,
        console: effective_console,
        ultrawide_gated_to_series_x,
        reason: reason.to_string(),
    }
}

/// Resolve a requested upscaler against the detected GPU vendor, falling back cleanly
/// if DLSS was requested on a non-DLSS GPU.
#[allow(dead_code)]
pub fn resolve_upscaler_with_fallback(
    requested: DefaultUpscaler,
    vendor: GpuVendor,
) -> DefaultUpscaler {
    if requested == DefaultUpscaler::Dlss && vendor != GpuVendor::NvidiaRtx {
        match vendor {
            GpuVendor::AmdRdna2Or3 | GpuVendor::AmdRdna4 => DefaultUpscaler::Fsr4,
            GpuVendor::Intel => DefaultUpscaler::Xess,
            _ => DefaultUpscaler::Fsr3,
        }
    } else {
        requested
    }
}

/// Environment variable forcing safe-start defaults (`STRATA_SAFE_START=1`, Item 7.4).
pub const SAFE_START_ENV: &str = "STRATA_SAFE_START";

/// Returns true if the user is holding `Shift` at launch or set `STRATA_SAFE_START=1` (Item 7.4).
pub fn is_shift_held_at_launch() -> bool {
    if std::env::var(SAFE_START_ENV)
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
        .unwrap_or(false)
    {
        return true;
    }
    #[cfg(windows)]
    {
        const VK_SHIFT: i32 = 0x10;
        unsafe extern "system" {
            fn GetAsyncKeyState(vkey: i32) -> i16;
        }
        // High bit set means key is currently down.
        let state = unsafe { GetAsyncKeyState(VK_SHIFT) };
        (state as u16 & 0x8000) != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Overrides computed launch defaults with safe-start values when Shift is held (Item 7.4).
pub fn apply_safe_start_defaults(defaults: &mut LaunchDefaults) {
    defaults.upscaler = DefaultUpscaler::Native;
    defaults.upscaler_greyed_out = false;
    defaults.frame_gen = DefaultFrameGen::Off;
    defaults.fsr4_precision = None;
    defaults.low_latency = DefaultLowLatency::None;
    defaults.reason = format!("safe-start (Shift held): {}", defaults.reason);
}

/// Clamps a `PRESETS` slider value strictly to `[min, max]` endpoints (Item 7.4).
#[allow(dead_code)]
pub fn clamp_preset_slider(value: i32, min: i32, max: i32) -> i32 {
    if min > max {
        return value.clamp(max, min);
    }
    value.clamp(min, max)
}

/// Standard `PRESETS` slider bounds for endpoint clamping (Item 7.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub struct PresetSliderBounds {
    pub min: i32,
    pub max: i32,
}

#[allow(dead_code)]
impl PresetSliderBounds {
    pub const RESOLUTION_SCALE_PCT: Self = Self { min: 50, max: 200 };
    pub const FRAME_CAP_FPS: Self = Self { min: 0, max: 240 };
    pub const SHARPNESS_PCT: Self = Self { min: 0, max: 100 };
    pub const VRAM_BUDGET_GIB: Self = Self { min: 4, max: 24 };

    pub fn clamp(self, value: i32) -> i32 {
        clamp_preset_slider(value, self.min, self.max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_safe_start_and_preset_endpoint_clamping_work() {
        let mut d = resolve_defaults(&HardwareProbe {
            adapter_name: "NVIDIA GeForce RTX 4090".into(),
            vendor: GpuVendor::NvidiaRtx,
            vram_gib: 24,
            console: ConsoleProfile::SeriesX,
            output_width: 3840,
            output_height: 2160,
        });
        apply_safe_start_defaults(&mut d);
        assert_eq!(d.upscaler, DefaultUpscaler::Native);
        assert_eq!(d.frame_gen, DefaultFrameGen::Off);
        assert!(d.reason.starts_with("safe-start"));

        assert_eq!(PresetSliderBounds::RESOLUTION_SCALE_PCT.clamp(10), 50);
        assert_eq!(PresetSliderBounds::RESOLUTION_SCALE_PCT.clamp(300), 200);
        assert_eq!(PresetSliderBounds::FRAME_CAP_FPS.clamp(-5), 0);
        assert_eq!(PresetSliderBounds::FRAME_CAP_FPS.clamp(500), 240);
        assert_eq!(PresetSliderBounds::SHARPNESS_PCT.clamp(75), 75);
        assert_eq!(PresetSliderBounds::VRAM_BUDGET_GIB.clamp(2), 4);
    }

    #[test]
    fn rdna2_rdna3_defaults_to_fsr4_with_fsr3_fg() {
        let vendor = classify_adapter("AMD Radeon RX 7800 XT");
        assert_eq!(vendor, GpuVendor::AmdRdna2Or3);
        let d = resolve_defaults(&HardwareProbe {
            adapter_name: "AMD Radeon RX 7800 XT".into(),
            vendor,
            vram_gib: 16,
            console: ConsoleProfile::SeriesX,
            output_width: 2560,
            output_height: 1440,
        });
        assert_eq!(d.upscaler, DefaultUpscaler::Fsr4);
        assert_eq!(d.fsr4_precision, Some(Fsr4Precision::Int8));
        assert_eq!(d.frame_gen, DefaultFrameGen::Fsr3Fg);
        assert_eq!(d.low_latency, DefaultLowLatency::AntiLag2);
        assert!(!d.upscaler_greyed_out);
    }

    #[test]
    fn rdna4_intel_and_nvidia_auto_defaults() {
        let rdna4 = resolve_defaults(&HardwareProbe {
            adapter_name: "AMD Radeon RX 9070 XT".into(),
            vendor: classify_adapter("AMD Radeon RX 9070 XT"),
            vram_gib: 16,
            console: ConsoleProfile::SeriesX,
            output_width: 3840,
            output_height: 2160,
        });
        assert_eq!(rdna4.upscaler, DefaultUpscaler::Fsr4);
        assert_eq!(rdna4.fsr4_precision, Some(Fsr4Precision::Fp8));
        assert_eq!(rdna4.frame_gen, DefaultFrameGen::Fsr4Fg);
        assert_eq!(rdna4.low_latency, DefaultLowLatency::AntiLag2);

        let intel = resolve_defaults(&HardwareProbe {
            adapter_name: "Intel(R) Arc(TM) B580 Graphics".into(),
            vendor: classify_adapter("Intel(R) Arc(TM) B580 Graphics"),
            vram_gib: 12,
            console: ConsoleProfile::SeriesX,
            output_width: 2560,
            output_height: 1440,
        });
        assert_eq!(intel.upscaler, DefaultUpscaler::Xess);
        assert_eq!(intel.fsr4_precision, None);
        assert_eq!(intel.frame_gen, DefaultFrameGen::XessFg);
        assert_eq!(intel.low_latency, DefaultLowLatency::XeLL);

        let nvidia = resolve_defaults(&HardwareProbe {
            adapter_name: "NVIDIA GeForce RTX 5080".into(),
            vendor: classify_adapter("NVIDIA GeForce RTX 5080"),
            vram_gib: 16,
            console: ConsoleProfile::SeriesX,
            output_width: 3840,
            output_height: 2160,
        });
        assert_eq!(nvidia.upscaler, DefaultUpscaler::Dlss);
        assert_eq!(nvidia.fsr4_precision, None);
        assert_eq!(nvidia.frame_gen, DefaultFrameGen::DlssFg2x);
        assert_eq!(nvidia.low_latency, DefaultLowLatency::Reflex);
    }

    #[test]
    fn series_s_greys_out_upscaler_and_ultrawide_gates_to_series_x() {
        let d_16_9 = resolve_defaults(&HardwareProbe {
            adapter_name: "NVIDIA GeForce RTX 3050".into(),
            vendor: GpuVendor::NvidiaRtx,
            vram_gib: 4,
            console: ConsoleProfile::SeriesS,
            output_width: 1920,
            output_height: 1080,
        });
        assert!(d_16_9.upscaler_greyed_out);
        assert_eq!(d_16_9.upscaler, DefaultUpscaler::Disabled);
        assert_eq!(d_16_9.vram_tier, VramTier::Low4Gb);

        let d_uw = resolve_defaults(&HardwareProbe {
            adapter_name: "NVIDIA GeForce RTX 4090".into(),
            vendor: GpuVendor::NvidiaRtx,
            vram_gib: 24,
            console: ConsoleProfile::SeriesS,
            output_width: 3440,
            output_height: 1440,
        });
        assert!(d_uw.ultrawide_gated_to_series_x);
        assert_eq!(d_uw.console, ConsoleProfile::SeriesX);
        assert_eq!(d_uw.vram_tier, VramTier::Ultra20GbPlus);
    }

    #[test]
    fn non_dlss_gpu_falls_back_from_dlss() {
        assert_eq!(
            resolve_upscaler_with_fallback(DefaultUpscaler::Dlss, GpuVendor::NvidiaLegacy),
            DefaultUpscaler::Fsr3
        );
        assert_eq!(
            resolve_upscaler_with_fallback(DefaultUpscaler::Dlss, GpuVendor::AmdRdna2Or3),
            DefaultUpscaler::Fsr4
        );
        assert_eq!(
            resolve_upscaler_with_fallback(DefaultUpscaler::Dlss, GpuVendor::Intel),
            DefaultUpscaler::Xess
        );
    }

    #[test]
    fn vram_bytes_to_gib_rounds_8gb_card_to_balanced_tier() {
        let gib = vram_bytes_to_gib(7895 * 1024 * 1024);
        assert_eq!(gib, 8);
        assert_eq!(VramTier::from_vram_gib(gib), VramTier::Balanced8Gb);
    }
}
