//! Non-RT reflection/GI stand-in passes and screen-probe ambient light bounding
//! ("day room's veil" fix).
//!
//! Combines the non-RT reflection/GI stand-in passes with the
//! screen-probe temporal-resolve and volumetric air-probe
//! bounding:
//!
//! - `STRATA_AMBIENT` (`SCARLETT_AMBIENT`): `0`/`off` (disabled), `<share>`
//!   (frame-derived screen-space radiance estimate share, e.g. `1.0`), or
//!   `constant:<level>`.
//! - `STRATA_AMBIENT_RT` (`SCARLETT_AMBIENT_RT`): `<least>,<most>` band (e.g.
//!   `0.7,1.5`) that bounds traced diffuse light when the BVH builder is active
//!   so indoor walls/ceilings do not flicker or go black.
//! - `STRATA_PROBE_NEUTRAL` (`SCARLETT_PROBE_NEUTRAL`): positive finite level
//!   (capped at `2.0`) that replaces diffuse screen-probe irradiance with
//!   neutral light on direct non-empty diffuse resolves.
//! - `STRATA_AMBIENT_AIR_PROBES` (`SCARLETT_AMBIENT_AIR_PROBES`): multiple
//!   (default `4.0`, `0` disables) bounding `CS_ShadeAlpha` volumetric air
//!   probes (32x16 `R11G11B10`) so indoor air does not inherit the sky's
//!   sunset light ("day room's veil": 6.6 vs 0.05..0.3 room walls).
//! - `STRATA_AMBIENT_FLOOR` (`SCARLETT_AMBIENT_FLOOR`): the least light
//!   around (default none).
//! - `STRATA_AMBIENT_SHADE` (`SCARLETT_AMBIENT_SHADE`): `<strength>,<radius_m>`
//!   depth-crease ambient occlusion parameters.
//! - `STRATA_AMBIENT_SPECULAR` (`SCARLETT_AMBIENT_SPECULAR`): share of the room's
//!   estimate that replaces the sky's light in reflections (`CS_RayMiss`) and
//!   fills the rough ones (default `0.6`; `0`: off).
//! - `STRATA_REFLECTION_LIMIT=0`: leaves the resolved reflections as the title
//!   has them. Otherwise, without rays, each texel is held to the light around
//!   (the sky's own light where the sky is seen).

/// Grid dimensions for screen-space radiance cell averaging (`CS_CacheScreenSpaceRadiance`).
pub const RADIANCE_CELL_W: usize = 64;
pub const RADIANCE_CELL_H: usize = 36;
const RADIANCE_CELLS: usize = RADIANCE_CELL_W * RADIANCE_CELL_H;

/// Directional first-order SH probe grid dimensions.
pub const SH_PROBE_W: usize = 160;
pub const SH_PROBE_H: usize = 90;

/// 6-coefficient SH / hemispherical-harmonic directional projection (`5ucyMBXUEK4`:
/// band 0 + band 1 + 2 zonal/diagonal band-2 terms, fitting in two packed `float3` slots).
pub fn sh6_basis(d: [f32; 3]) -> [f32; 6] {
    [
        0.282_094_8,
        0.488_602_5 * d[1],
        0.488_602_5 * d[2],
        0.488_602_5 * d[0],
        0.315_391_57 * (3.0 * d[2] * d[2] - 1.0),
        0.546_274_24 * (d[0] * d[0] - d[1] * d[1]),
    ]
}

/// Evaluates a 6-coefficient SH probe along unit direction `d`.
pub fn sh6_eval(coeffs: &[f32; 6], d: [f32; 3]) -> f32 {
    let b = sh6_basis(d);
    (0..6).map(|i| coeffs[i] * b[i]).sum::<f32>().max(0.0)
}

/// Default volumetric air-probe brightness multiple relative to room estimate.
pub const DEFAULT_AIR_PROBE_MULTIPLE: f32 = 4.0;

/// Maximum allowed neutral probe irradiance override.
pub const MAX_PROBE_NEUTRAL: f32 = 2.0;

/// Ambient stand-in operating mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AmbientMode {
    Off,
    /// Frame-derived estimate scaled by `share` (e.g. `1.0`).
    Estimate {
        share: f32,
    },
    /// Constant fallback irradiance level.
    Constant(f32),
}

/// Multiplicative `[least, most]` band applied to traced diffuse light when
/// the BVH builder is running.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtBand {
    pub least: f32,
    pub most: f32,
}

/// Depth-crease shading parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CreaseShade {
    pub strength: f32,
    pub radius_m: f32,
}

impl Default for CreaseShade {
    fn default() -> Self {
        Self {
            strength: 0.45,
            radius_m: 0.6,
        }
    }
}

/// Half-res specular reflection miss (`CS_RayMiss`) stand-in configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecularStandInConfig {
    pub enabled: bool,
    pub room_share: f32,
    /// Roughness above which sky-miss radiance is fully replaced by room estimate.
    pub roughness_clamp: f32,
}

impl Default for SpecularStandInConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            room_share: 1.0,
            roughness_clamp: 0.35,
        }
    }
}

/// How the software light looks for what lights a point (`--light`). Only
/// without ray tracing hardware: with it the title's own rays do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LightMethod {
    /// Slices through the depth around each point, what they meet kept as bits.
    VisibilityBitmask,
    /// Four cascades of rays: few directions near for many points, many far for
    /// few, each joined with the next. Nearer to the reference than the bitmask
    /// in every recorded scene, and faster (RX 580: 2.4 ms for 2.9).
    #[default]
    RadianceCascades,
    /// Bundles of eight rays tested as one and split where they meet something.
    BeamTracing,
    /// Cascades of a grid of the world for what is far, out of the picture or
    /// behind walls; the picture's for what is near.
    HolographicCascades,
    /// Cascaded spatial-hash surface cache GI (`surface_cache.slang`, Unity `m15_Quyb4hw`):
    /// solves irradiance directly on surfaces to eliminate indoor light leaking.
    SurfaceCache,
    /// No light from surface to surface: the mean light around, and how open
    /// each pixel is to it (`cortao.slang`). The cheapest.
    Standard,
    /// A thousand fine rays a point, what the others are measured by. Far too
    /// slow to play with.
    Reference,
}

impl LightMethod {
    pub const ALL: [(&'static str, Self); 7] = [
        ("visibilitybitmask", Self::VisibilityBitmask),
        ("radiancecascades", Self::RadianceCascades),
        ("beamtracing", Self::BeamTracing),
        ("holographiccascades", Self::HolographicCascades),
        ("surfacecache", Self::SurfaceCache),
        ("standard", Self::Standard),
        ("reference", Self::Reference),
    ];

    /// The one an argument of the command line asks for: `--beamtracing`.
    pub fn from_flag(arg: &str) -> Option<Self> {
        arg.strip_prefix("--").and_then(Self::from_name)
    }

    /// By name, however it is cased or its words are joined.
    pub fn from_name(name: &str) -> Option<Self> {
        let bare: String = name
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        Self::ALL.iter().find(|(n, _)| *n == bare).map(|&(_, m)| m)
    }

    pub fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, m)| *m == self)
            .map_or("", |&(n, _)| n)
    }

    /// The one `STRATA_LIGHT` names.
    fn from_env() -> Self {
        let Ok(asked) = crate::envx::var("STRATA_LIGHT") else {
            return Self::default();
        };
        Self::from_name(&asked).unwrap_or_else(|| {
            let method = Self::default();
            eprintln!(
                "[strata-gpu] light: no method `{asked}`, {} it is",
                method.name()
            );
            method
        })
    }
}

/// Software GI quality/cost preset (`STRATA_GI_PRESET`).
/// All presets run on non-RT GPUs (including Wave64 / 128 B push-constant cards).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GiQualityPreset {
    UltraLow,
    Low,
    Balanced,
    #[default]
    High,
}

impl GiQualityPreset {
    pub const fn name(self) -> &'static str {
        match self {
            Self::UltraLow => "ultra-low",
            Self::Low => "low",
            Self::Balanced => "balanced",
            Self::High => "high",
        }
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        let norm: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match norm.as_str() {
            "ultralow" | "ultra" | "min" | "0" => Some(Self::UltraLow),
            "low" | "1" => Some(Self::Low),
            "balanced" | "medium" | "med" | "2" => Some(Self::Balanced),
            "high" | "full" | "default" | "3" => Some(Self::High),
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        let Ok(raw) = crate::envx::var("STRATA_GI_PRESET") else {
            return Self::High;
        };
        Self::from_name(&raw).unwrap_or_else(|| {
            eprintln!("[strata-gpu] light: unknown STRATA_GI_PRESET `{raw}`, using high");
            Self::High
        })
    }

    pub const fn fast_steps(self) -> bool {
        matches!(self, Self::UltraLow | Self::Low | Self::Balanced)
    }

    pub const fn half_crease(self) -> bool {
        matches!(self, Self::UltraLow | Self::Low | Self::Balanced)
    }

    pub const fn use_store(self) -> bool {
        !matches!(self, Self::UltraLow)
    }

    pub const fn crease_scale(self) -> f32 {
        match self {
            Self::UltraLow => 0.5,
            Self::Low | Self::Balanced | Self::High => 1.0,
        }
    }
}

/// Parses `STRATA_GI_CADENCE` (clamped to `1..=4`, default `1`).
pub fn parse_gi_cadence(raw: Option<&str>) -> u32 {
    raw.and_then(|s| s.trim().parse::<u32>().ok())
        .map(|n| n.clamp(1, 4))
        .unwrap_or(1)
}

/// Resolves the effective [`LightMethod`] given an optional explicit
/// `STRATA_LIGHT` override and the active [`GiQualityPreset`].
pub fn resolve_light_method(
    explicit_light: Option<&str>,
    gi_preset: GiQualityPreset,
) -> LightMethod {
    if let Some(s) = explicit_light.map(str::trim).filter(|s| !s.is_empty()) {
        return LightMethod::from_name(s).unwrap_or_else(|| {
            let method = LightMethod::default();
            eprintln!(
                "[strata-gpu] light: no method `{s}`, {} it is",
                method.name()
            );
            method
        });
    }
    if matches!(gi_preset, GiQualityPreset::Low | GiQualityPreset::UltraLow) {
        LightMethod::Standard
    } else {
        LightMethod::default()
    }
}

/// Complete configuration for non-RT reflection/GI stand-in & screen-probe bounding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbientConfig {
    pub mode: AmbientMode,
    pub method: LightMethod,
    pub gi_preset: GiQualityPreset,
    pub gi_cadence: u32,
    pub rt_band: Option<RtBand>,
    pub probe_neutral: Option<f32>,
    pub air_probe_multiple: f32,
    pub crease: CreaseShade,
    pub specular: SpecularStandInConfig,
    pub once: bool,
}

impl Default for AmbientConfig {
    fn default() -> Self {
        Self {
            mode: AmbientMode::Off,
            // (The tests of the light run with each: `STRATA_LIGHT`.)
            method: if cfg!(test) {
                LightMethod::from_env()
            } else {
                LightMethod::default()
            },
            gi_preset: GiQualityPreset::High,
            gi_cadence: 1,
            rt_band: None,
            probe_neutral: None,
            air_probe_multiple: DEFAULT_AIR_PROBE_MULTIPLE,
            crease: CreaseShade::default(),
            specular: SpecularStandInConfig::default(),
            once: false,
        }
    }
}

fn env_first(primary: &str, fallback: &str) -> Option<String> {
    crate::envx::var(primary)
        .ok()
        .or_else(|| crate::envx::var(fallback).ok())
}

impl AmbientConfig {
    /// Parses `STRATA_AMBIENT*` (with `SCARLETT_AMBIENT*` / `SCARLETT_PROBE_NEUTRAL` fallbacks).
    pub fn from_env() -> Self {
        let mode = parse_ambient_mode(env_first("STRATA_AMBIENT", "SCARLETT_AMBIENT").as_deref());
        Self::from_env_with_mode(mode)
    }

    /// Parses `STRATA_AMBIENT*` while defaulting to `AmbientMode::Estimate { share: 1.0 }`
    /// on non-RT GPUs (e.g. RX 580) when neither `STRATA_AMBIENT` nor `SCARLETT_AMBIENT`
    /// is explicitly set. Explicit `STRATA_AMBIENT=0` / `off` still disables it.
    pub fn for_device(has_hw_rt: bool) -> Self {
        if has_hw_rt && let Ok(asked) = crate::envx::var("STRATA_LIGHT") {
            eprintln!(
                "[strata-gpu] light: {asked} not used, the card's ray tracing hardware does it"
            );
        }
        let raw = env_first("STRATA_AMBIENT", "SCARLETT_AMBIENT");
        let mode = match raw.as_deref() {
            Some(s) if !s.trim().is_empty() => parse_ambient_mode(Some(s)),
            _ if !has_hw_rt => AmbientMode::Estimate { share: 1.0 },
            _ => AmbientMode::Off,
        };
        Self::from_env_with_mode(mode)
    }

    fn from_env_with_mode(mode: AmbientMode) -> Self {
        let rt_band =
            parse_rt_band(env_first("STRATA_AMBIENT_RT", "SCARLETT_AMBIENT_RT").as_deref());
        let probe_neutral = parse_probe_neutral(
            env_first("STRATA_PROBE_NEUTRAL", "SCARLETT_PROBE_NEUTRAL").as_deref(),
        );
        let air_probe_multiple =
            env_first("STRATA_AMBIENT_AIR_PROBES", "SCARLETT_AMBIENT_AIR_PROBES")
                .and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(DEFAULT_AIR_PROBE_MULTIPLE);
        let crease =
            parse_crease(env_first("STRATA_AMBIENT_SHADE", "SCARLETT_AMBIENT_SHADE").as_deref())
                .unwrap_or_default();
        // On unless asked otherwise, with a share of `0.6,0.25`.
        let specular =
            match env_first("STRATA_AMBIENT_SPECULAR", "SCARLETT_AMBIENT_SPECULAR").as_deref() {
                Some(s) if !s.trim().is_empty() => parse_specular(Some(s)),
                _ => SpecularStandInConfig {
                    enabled: true,
                    room_share: 0.6,
                    ..Default::default()
                },
            };
        let once = env_first("STRATA_AMBIENT_ONCE", "SCARLETT_AMBIENT_ONCE")
            .is_some_and(|v| matches!(v.trim(), "1" | "on" | "true"));
        let gi_preset = GiQualityPreset::from_env();
        let gi_cadence = parse_gi_cadence(crate::envx::var("STRATA_GI_CADENCE").ok().as_deref());
        let explicit_light = crate::envx::var("STRATA_LIGHT").ok();
        let method = resolve_light_method(explicit_light.as_deref(), gi_preset);
        Self {
            mode,
            method,
            gi_preset,
            gi_cadence,
            rt_band,
            probe_neutral,
            air_probe_multiple,
            crease,
            specular,
            once,
        }
    }
}

pub fn parse_ambient_mode(raw: Option<&str>) -> AmbientMode {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return AmbientMode::Off;
    };
    if matches!(s, "0" | "off" | "OFF" | "false") {
        return AmbientMode::Off;
    }
    if let Some(rest) = s.strip_prefix("constant:") {
        if let Ok(v) = rest.trim().parse::<f32>() {
            if v.is_finite() && v > 0.0 {
                return AmbientMode::Constant(v);
            }
        }
        return AmbientMode::Off;
    }
    if let Ok(share) = s.parse::<f32>() {
        if share.is_finite() && share > 0.0 {
            return AmbientMode::Estimate { share };
        }
    }
    AmbientMode::Off
}

pub fn parse_rt_band(raw: Option<&str>) -> Option<RtBand> {
    let s = raw?.trim();
    let (a, b) = s.split_once(',')?;
    let least = a.trim().parse::<f32>().ok()?;
    let most = b.trim().parse::<f32>().ok()?;
    if least.is_finite() && most.is_finite() && least >= 0.0 && most >= least && most > 0.0 {
        Some(RtBand { least, most })
    } else {
        None
    }
}

pub fn parse_probe_neutral(raw: Option<&str>) -> Option<f32> {
    let v = raw?.trim().parse::<f32>().ok()?;
    if v.is_finite() && v > 0.0 {
        Some(v.min(MAX_PROBE_NEUTRAL))
    } else {
        None
    }
}

/// Bounds ambient night floor and neutral fill relative to the scene's own
/// smoothed luminance so dark scenes do not wash out white. Returns
/// `(clamped_floor, clamped_fill)`.
#[inline]
pub fn scene_relative_ambient_bound(scene_luma: f32, floor: f32, fill: f32) -> (f32, f32) {
    if !scene_luma.is_finite() || scene_luma <= 0.0 {
        return (0.0, 0.0);
    }
    let f = if floor.is_finite() && floor > 0.0 {
        floor.min(scene_luma * 2.0)
    } else {
        0.0
    };
    let n = if fill.is_finite() && fill > 0.0 {
        fill.min(scene_luma * 1.5)
    } else {
        0.0
    };
    (f, n)
}

pub fn parse_crease(raw: Option<&str>) -> Option<CreaseShade> {
    let s = raw?.trim();
    let (a, b) = s.split_once(',')?;
    let strength = a.trim().parse::<f32>().ok()?;
    let radius_m = b.trim().parse::<f32>().ok()?;
    if strength.is_finite() && radius_m.is_finite() && strength >= 0.0 && radius_m > 0.0 {
        Some(CreaseShade {
            strength: strength.min(1.0),
            radius_m,
        })
    } else {
        None
    }
}

pub fn parse_specular(raw: Option<&str>) -> SpecularStandInConfig {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return SpecularStandInConfig::default();
    };
    if matches!(s, "0" | "off" | "OFF" | "false") {
        return SpecularStandInConfig::default();
    }
    if matches!(s, "1" | "on" | "ON" | "true") {
        return SpecularStandInConfig {
            enabled: true,
            ..SpecularStandInConfig::default()
        };
    }
    if let Ok(share) = s.parse::<f32>() {
        if share.is_finite() && share > 0.0 {
            return SpecularStandInConfig {
                enabled: true,
                room_share: share,
                ..SpecularStandInConfig::default()
            };
        }
    }
    SpecularStandInConfig::default()
}

/// Recognized title compute passes that participate in the ambient/GI/reflection
/// stand-in pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmbientPassKind {
    CacheScreenSpaceRadiance,
    ScreenProbesTemporalResolve,
    ShadeAlpha,
    GatherAndShadeAlphaFallback,
    ResolveScreenSpace,
    RayMiss,
    ApplyCombinedDeferred,
    /// Resolves the traced reflections (not water's).
    ReflectionResolve,
    Other,
}

/// Classifies a title shader/pass name into an [`AmbientPassKind`].
pub fn classify_pass_name(name: &str) -> AmbientPassKind {
    if name.starts_with("CS_ScreenProbes_TemporalResolve") {
        AmbientPassKind::ScreenProbesTemporalResolve
    } else if name.starts_with("CS_CacheScreenSpaceRadiance") {
        AmbientPassKind::CacheScreenSpaceRadiance
    } else if name == "CS_ShadeAlpha" {
        AmbientPassKind::ShadeAlpha
    } else if name == "CS_GatherAndShadeAlpha_Fallback" {
        AmbientPassKind::GatherAndShadeAlphaFallback
    } else if name.starts_with("CS_ResolveScreenSpace") {
        AmbientPassKind::ResolveScreenSpace
    } else if name.starts_with("CS_TemporalResolve2_Opaque")
        || name.starts_with("CS_TemporalResolve1_Alpha")
    {
        AmbientPassKind::ReflectionResolve
    } else if name.starts_with("CS_RayMiss") {
        AmbientPassKind::RayMiss
    } else if name.starts_with("CS_ApplyCombinedDeferred") {
        AmbientPassKind::ApplyCombinedDeferred
    } else {
        AmbientPassKind::Other
    }
}

/// Temporal screen-space radiance accumulator (64x36 cell mean with slow
/// exponential moving average so turning into a dark corner does not snap black).
#[derive(Debug, Clone)]
pub struct RadianceAccumulator {
    pub temporal_mean: [f32; 3],
    pub alpha: f32,
    pub initialized: bool,
}

impl Default for RadianceAccumulator {
    fn default() -> Self {
        Self {
            temporal_mean: [0.0; 3],
            alpha: 0.05,
            initialized: false,
        }
    }
}

impl RadianceAccumulator {
    /// Updates the slow temporal mean from a slice of screen-space radiance RGB cells.
    pub fn update_from_cells(&mut self, cells: &[[f32; 3]]) -> [f32; 3] {
        if cells.is_empty() {
            return self.temporal_mean;
        }
        let mut sum = [0.0f64; 3];
        let mut count = 0usize;
        for c in cells {
            if c[0].is_finite() && c[1].is_finite() && c[2].is_finite() {
                sum[0] += f64::from(c[0].max(0.0));
                sum[1] += f64::from(c[1].max(0.0));
                sum[2] += f64::from(c[2].max(0.0));
                count += 1;
            }
        }
        if count == 0 {
            return self.temporal_mean;
        }
        let inv = 1.0 / (count as f64);
        let frame_mean = [
            (sum[0] * inv) as f32,
            (sum[1] * inv) as f32,
            (sum[2] * inv) as f32,
        ];
        if !self.initialized {
            self.temporal_mean = frame_mean;
            self.initialized = true;
        } else {
            let a = self.alpha.clamp(0.0, 1.0);
            for i in 0..3 {
                self.temporal_mean[i] = self.temporal_mean[i] * (1.0 - a) + frame_mean[i] * a;
            }
        }
        self.temporal_mean
    }
}

/// Bounds a resolved diffuse screen-probe texel (`CS_ScreenProbes_TemporalResolve_*`).
pub fn bound_diffuse_probe_rgb(
    traced: [f32; 3],
    estimate: [f32; 3],
    cfg: &AmbientConfig,
    builder_runs: bool,
) -> [f32; 3] {
    let est = match cfg.mode {
        AmbientMode::Off => return traced,
        AmbientMode::Constant(c) => [c, c, c],
        AmbientMode::Estimate { share } => [
            estimate[0].max(0.0) * share,
            estimate[1].max(0.0) * share,
            estimate[2].max(0.0) * share,
        ],
    };

    if builder_runs {
        // When RT structures are active, only apply the multiplicative RT band
        // (and only for frame-derived estimates, not constants).
        if let (AmbientMode::Estimate { .. }, Some(band)) = (cfg.mode, cfg.rt_band) {
            return [
                traced[0].clamp(est[0] * band.least, est[0] * band.most),
                traced[1].clamp(est[1] * band.least, est[1] * band.most),
                traced[2].clamp(est[2] * band.least, est[2] * band.most),
            ];
        }
        return traced;
    }

    // Non-RT path: optional neutral probe override replaces stale flashing colour.
    if let Some(neutral) = cfg.probe_neutral {
        return [neutral, neutral, neutral];
    }

    // Raise dark indoor probes to at least `est` and bound sky-leakage spikes.
    let cap_mult = cfg.rt_band.map_or(2.0, |b| b.most);
    [
        traced[0].clamp(est[0], (est[0] * cap_mult).max(est[0])),
        traced[1].clamp(est[1], (est[1] * cap_mult).max(est[1])),
        traced[2].clamp(est[2], (est[2] * cap_mult).max(est[2])),
    ]
}

/// Bounds a volumetric air-probe texel (`CS_ShadeAlpha`, 32x16 `R11G11B10`) so
/// indoor air never exceeds `multiple * room_estimate` ("day room's veil" fix).
pub fn bound_air_probe_rgb(air: [f32; 3], room_estimate: [f32; 3], multiple: f32) -> [f32; 3] {
    if !multiple.is_finite() || multiple <= 0.0 {
        return air;
    }
    let room_luma =
        (0.2126 * room_estimate[0] + 0.7152 * room_estimate[1] + 0.0722 * room_estimate[2])
            .max(1e-4);
    let max_luma = room_luma * multiple;
    let air_luma = 0.2126 * air[0] + 0.7152 * air[1] + 0.0722 * air[2];
    if air_luma <= max_luma || !air_luma.is_finite() {
        return air;
    }
    let scale = max_luma / air_luma;
    [air[0] * scale, air[1] * scale, air[2] * scale]
}

/// Replaces indoor sky-miss specular reflections (`CS_RayMiss`) with the room
/// radiance estimate when `STRATA_AMBIENT_SPECULAR` is enabled.
pub fn bound_specular_miss_rgb(
    sky_miss: [f32; 3],
    room_estimate: [f32; 3],
    roughness: f32,
    cfg: &SpecularStandInConfig,
) -> [f32; 3] {
    if !cfg.enabled {
        return sky_miss;
    }
    let r = roughness.clamp(0.0, 1.0);
    let blend = if cfg.roughness_clamp <= 0.0 {
        1.0
    } else {
        (r / cfg.roughness_clamp).clamp(0.0, 1.0)
    };
    let target = [
        room_estimate[0].max(0.0) * cfg.room_share,
        room_estimate[1].max(0.0) * cfg.room_share,
        room_estimate[2].max(0.0) * cfg.room_share,
    ];
    [
        sky_miss[0] * (1.0 - blend) + target[0] * blend,
        sky_miss[1] * (1.0 - blend) + target[1] * blend,
        sky_miss[2] * (1.0 - blend) + target[2] * blend,
    ]
}

/// Applies depth-crease ambient occlusion to a stand-in irradiance RGB sample.
pub fn apply_crease_ao(rgb: [f32; 3], depth_delta_m: f32, crease: CreaseShade) -> [f32; 3] {
    if crease.strength <= 0.0 || crease.radius_m <= 0.0 || depth_delta_m <= 0.0 {
        return rgb;
    }
    let occ = (depth_delta_m / crease.radius_m).clamp(0.0, 1.0) * crease.strength.clamp(0.0, 1.0);
    let factor = 1.0 - occ;
    [rgb[0] * factor, rgb[1] * factor, rgb[2] * factor]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_configs_and_bounds() {
        assert_eq!(parse_ambient_mode(None), AmbientMode::Off);
        assert_eq!(parse_ambient_mode(Some("0")), AmbientMode::Off);
        assert_eq!(
            parse_ambient_mode(Some("1.0")),
            AmbientMode::Estimate { share: 1.0 }
        );
        assert_eq!(
            parse_ambient_mode(Some("constant:0.25")),
            AmbientMode::Constant(0.25)
        );
        assert_eq!(
            parse_rt_band(Some("0.7,1.5")),
            Some(RtBand {
                least: 0.7,
                most: 1.5
            })
        );
        assert_eq!(parse_probe_neutral(Some("5.0")), Some(MAX_PROBE_NEUTRAL));
        assert_eq!(parse_probe_neutral(Some("0")), None);
    }

    #[test]
    fn light_methods_go_by_name() {
        use LightMethod as L;
        for (arg, method) in [
            ("--radiancecascades", Some(L::RadianceCascades)),
            ("--radiance-cascades", Some(L::RadianceCascades)),
            ("--BeamTracing", Some(L::BeamTracing)),
            ("--holographic-cascades", Some(L::HolographicCascades)),
            ("--visibility-bitmask", Some(L::VisibilityBitmask)),
            ("--perf", None),
            ("beamtracing", None),
        ] {
            assert_eq!(L::from_flag(arg), method, "{arg}");
        }
        for (name, method) in L::ALL {
            assert_eq!(method.name(), name);
            assert_eq!(L::from_name(name), Some(method));
        }
    }

    #[test]
    fn the_light_around_settles_by_the_clock() {
        // At 3 frames a second and at 30: the same after a second.
        let left = |n: i32, dt| (1.0 - follow_for(dt)).powi(n);
        assert!((left(3, 1.0 / 3.0) - left(30, 1.0 / 30.0)).abs() < 1e-4);
        assert!(left(3, 1.0 / 3.0) < 0.02);
        assert_eq!(follow_for(0.0), 0.0);
    }

    #[test]
    fn day_room_veil_air_probe_is_bounded() {
        // Prison day room: air = 6.6 (sunset sky), room walls = 0.2.
        let bounded = bound_air_probe_rgb([6.6, 4.4, 2.2], [0.2, 0.2, 0.2], 4.0);
        let luma = 0.2126 * bounded[0] + 0.7152 * bounded[1] + 0.0722 * bounded[2];
        assert!((luma - 0.8).abs() < 1e-4, "expected luma ~0.8, got {luma}");
    }

    #[test]
    fn diffuse_probe_rt_band_and_neutral_override() {
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            rt_band: Some(RtBand {
                least: 0.7,
                most: 1.5,
            }),
            probe_neutral: Some(0.5),
            ..Default::default()
        };
        // With builder_runs = true, RT band clamps [0.7, 1.5] * est and ignores probe_neutral.
        let rt = bound_diffuse_probe_rgb([0.0, 10.0, 1.0], [1.0, 1.0, 1.0], &cfg, true);
        assert_eq!(rt, [0.7, 1.5, 1.0]);
        // With builder_runs = false, probe_neutral replaces diffuse probes.
        let non_rt = bound_diffuse_probe_rgb([0.0, 10.0, 1.0], [1.0, 1.0, 1.0], &cfg, false);
        assert_eq!(non_rt, [0.5, 0.5, 0.5]);
    }

    #[test]
    fn pass_classification_matches_title_shaders() {
        assert_eq!(
            classify_pass_name("CS_ScreenProbes_TemporalResolve_Diffuse"),
            AmbientPassKind::ScreenProbesTemporalResolve
        );
        assert_eq!(
            classify_pass_name("CS_ShadeAlpha"),
            AmbientPassKind::ShadeAlpha
        );
        assert_eq!(
            classify_pass_name("CS_GatherAndShadeAlpha_Fallback"),
            AmbientPassKind::GatherAndShadeAlphaFallback
        );
        assert_eq!(
            classify_pass_name("CS_RayMiss_Specular"),
            AmbientPassKind::RayMiss
        );
    }
}

// ============================================================================
// LDS-Tiled & Fused Ambient GI / Reflection Compute Passes (Item 4)
// (`sky_share`, `tally_raw`, `bound_raymiss`, `gather_lights`)
// ============================================================================

/// The four LDS-tiled / fused ambient GI & reflection compute passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LdsAmbientPassKind {
    SkyShare,
    TallyRaw,
    BoundRaymiss,
    GatherLights,
}

/// Planned LDS-tiled dispatch for an ambient GI / reflection pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LdsAmbientDispatch {
    pub kind: LdsAmbientPassKind,
    pub groups: [u32; 3],
    pub lds_tile_bytes: u32,
}

/// Plans LDS-tiled & fused ambient GI / reflection compute passes with
/// outdoor/no-op early-outs (skips `bound_raymiss` and `gather_lights` when
/// `sky_fraction >= 0.85` outdoors or when `mode == AmbientMode::Off`).
pub fn plan_lds_ambient_passes(
    mode: AmbientMode,
    width: u32,
    height: u32,
    sky_fraction: f32,
    active_light_count: u32,
) -> Vec<LdsAmbientDispatch> {
    if matches!(mode, AmbientMode::Off) || width == 0 || height == 0 {
        return Vec::new();
    }
    let gx = width.div_ceil(16);
    let gy = height.div_ceil(16);
    let mut plan = Vec::with_capacity(4);
    plan.push(LdsAmbientDispatch {
        kind: LdsAmbientPassKind::SkyShare,
        groups: [gx, gy, 1],
        lds_tile_bytes: 16 * 16 * 8,
    });
    plan.push(LdsAmbientDispatch {
        kind: LdsAmbientPassKind::TallyRaw,
        groups: [gx, gy, 1],
        lds_tile_bytes: 16 * 16 * 16,
    });
    // Outdoor early-out: skip indoor ray-miss bounding when sky dominates.
    if sky_fraction < 0.85 {
        plan.push(LdsAmbientDispatch {
            kind: LdsAmbientPassKind::BoundRaymiss,
            groups: [gx, gy, 1],
            lds_tile_bytes: 16 * 16 * 12,
        });
    }
    // No-op early-out: skip light gathering when no local lights are active.
    if active_light_count > 0 {
        plan.push(LdsAmbientDispatch {
            kind: LdsAmbientPassKind::GatherLights,
            groups: [gx, gy, 1],
            lds_tile_bytes: 16 * 16 * 16,
        });
    }
    plan
}

#[cfg(test)]
mod lds_ambient_tests {
    use super::*;

    #[test]
    fn lds_ambient_passes_early_out_outdoors_and_when_off() {
        assert!(plan_lds_ambient_passes(AmbientMode::Off, 1920, 1080, 0.2, 16).is_empty());

        let indoor =
            plan_lds_ambient_passes(AmbientMode::Estimate { share: 1.0 }, 1920, 1080, 0.2, 12);
        assert_eq!(indoor.len(), 4);
        assert_eq!(indoor[0].kind, LdsAmbientPassKind::SkyShare);
        assert_eq!(indoor[1].kind, LdsAmbientPassKind::TallyRaw);
        assert_eq!(indoor[2].kind, LdsAmbientPassKind::BoundRaymiss);
        assert_eq!(indoor[3].kind, LdsAmbientPassKind::GatherLights);

        let outdoor_no_lights =
            plan_lds_ambient_passes(AmbientMode::Estimate { share: 1.0 }, 1920, 1080, 0.92, 0);
        assert_eq!(outdoor_no_lights.len(), 2);
    }
}

// ============================================================================
// Item 1.13: Parallel 64-Thread mean / sample_probe LDS Reduction
// ============================================================================

/// Parallel 64-thread workgroup LDS reduction for `mean` / `sample_probe` (Item 1.13).
/// Computes the finite non-negative RGB mean across 64 lanes in a tree reduction.
pub fn parallel_64_mean_rgb(lanes: &[[f32; 3]; 64]) -> [f32; 3] {
    let mut scratch = *lanes;
    for lane in &mut scratch {
        for c in lane.iter_mut() {
            if !c.is_finite() || *c < 0.0 {
                *c = 0.0;
            }
        }
    }
    let mut stride = 32usize;
    while stride > 0 {
        for i in 0..stride {
            scratch[i][0] += scratch[i + stride][0];
            scratch[i][1] += scratch[i + stride][1];
            scratch[i][2] += scratch[i + stride][2];
        }
        stride >>= 1;
    }
    [
        scratch[0][0] / 64.0,
        scratch[0][1] / 64.0,
        scratch[0][2] / 64.0,
    ]
}

#[cfg(test)]
mod parallel_64_ambient_tests {
    use super::*;

    #[test]
    fn parallel_64_mean_rgb_reduces_cleanly() {
        let mut lanes = [[0.0f32; 3]; 64];
        for (i, l) in lanes.iter_mut().enumerate() {
            let v = if i % 2 == 0 { 1.0 } else { 3.0 };
            *l = [v, v * 2.0, v * 0.5];
        }
        let mean = parallel_64_mean_rgb(&lanes);
        assert!((mean[0] - 2.0).abs() < 1e-5);
        assert!((mean[1] - 4.0).abs() < 1e-5);
        assert!((mean[2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn scene_relative_ambient_bound_clamps_to_limits() {
        assert_eq!(scene_relative_ambient_bound(0.0, 1.0, 1.0), (0.0, 0.0));
        assert_eq!(scene_relative_ambient_bound(f32::NAN, 1.0, 1.0), (0.0, 0.0));
        assert_eq!(scene_relative_ambient_bound(10.0, 50.0, 30.0), (20.0, 15.0));
        assert_eq!(scene_relative_ambient_bound(10.0, -1.0, 4.0), (0.0, 4.0));
    }
}

// ============================================================================
// Live No-API BDA + Slang Ambient GI Fallback (`ambient_fallback.slang`)
// ============================================================================

/// Cell buffer byte size: `(27 * 64 * 36 + 1) * sizeof(float4)`: the cells,
/// their mean, their places, and the light the raise left at the 25 places of
/// each that the next keep reads; what the surfaces send back, the way each
/// cell faces, how much of the picture is sky, and the mean of the room.
pub const AMBIENT_FALLBACK_CELL_BYTES: u64 =
    ((28 * RADIANCE_CELL_W * RADIANCE_CELL_H + 4) * 16) as u64;

/// Surfaces the store of lit surfaces holds, and the most of them listed for a
/// picture (`HELD`, `LISTED` of the shader).
const STORE_HELD: usize = 16384;
const STORE_LISTED: usize = 4096;
const STORE_BYTES: u64 = ((1 + 3 * STORE_HELD + 3 * STORE_LISTED) * 16) as u64;
/// Pairs of cameras in flight, one a picture.
const CAMERAS: usize = 16;

/// The camera a picture is seen with, in the world.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Its place, and the tangent of half the height it sees.
    pub at: [f32; 4],
    /// Its axes, the first with the tangent of half the width.
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub ahead: [f32; 4],
    pub near: f32,
}

/// Bytes of the title's camera record.
pub const CAMERA_RECORD: usize = 480;

impl Camera {
    /// Whether it went from `before` in `seconds` faster than a held camera
    /// sways: 0.2 m or 0.05 of a radian a second.
    fn moved_from(&self, before: &Self, seconds: f32) -> bool {
        let apart = |a: &[f32; 4], b: &[f32; 4]| {
            a[..3]
                .iter()
                .zip(&b[..3])
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt()
        };
        let turned = apart(&self.ahead, &before.ahead).max(apart(&self.up, &before.up));
        apart(&self.at, &before.at) > 0.2 * seconds || turned > 0.05 * seconds
    }

    /// Reads the title's record: the view matrix, the projection at 0x40, the
    /// view's inverse at 0x80 (its rows the axes right, up and back), the place
    /// at 0xc0. `None` unless it is one of a picture in perspective with its
    /// depth reversed.
    pub fn from_record(r: &[f32; CAMERA_RECORD / 4]) -> Option<Self> {
        let axis = |i: usize| [r[i], r[i + 1], r[i + 2]];
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (right, up, back) = (axis(32), axis(36), axis(40));
        let square = [right, up, back]
            .iter()
            .all(|&a| (dot(a, a) - 1.0).abs() < 1e-3)
            && dot(right, up).abs() < 1e-3
            && dot(right, back).abs() < 1e-3
            && dot(up, back).abs() < 1e-3;
        // The view turns the other way.
        let inverse =
            (0..3).all(|i| (0..3).all(|k| (r[4 * i + k] - r[32 + 4 * k + i]).abs() < 1e-3));
        let (wide, high, near) = (r[16], r[21], r[30]);
        let at = axis(48);
        let sound = (0.1..100.0).contains(&wide)
            && (0.1..100.0).contains(&high)
            && (1e-3..10.0).contains(&near)
            && r[27] == -1.0
            && r[31] == 0.0
            && at.iter().all(|v| v.is_finite() && v.abs() < 1e6);
        (square && inverse && sound).then(|| Self {
            at: [at[0], at[1], at[2], 1.0 / high],
            right: [right[0], right[1], right[2], 1.0 / wide],
            up: [up[0], up[1], up[2], 0.0],
            ahead: [-back[0], -back[1], -back[2], 0.0],
            near,
        })
    }
}

/// Directional first-order SH point buffer byte size: `(160 * 90 * 3) * sizeof(float4)`.
pub const AMBIENT_FALLBACK_POINT_BYTES: u64 = (2 * SH_PROBE_W * SH_PROBE_H * 3 * 16) as u64;

/// Mode selector matching `ambient_fallback.slang`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmbientFallbackMode {
    Keep = 0,
    Mean = 1,
    Place = 2,
    Gather = 3,
    Raise = 4,
    Air = 5,
    Reflect = 6,
    Learn = 7,
    Select = 8,
    Smooth = 9,
}

/// The passes of `light_trace.slang` (its LIGHT_PASS).
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TracePass {
    Far = 0,
    Finest = 1,
    Coarser = 2,
    Cascade = 3,
    Join = 4,
    Beams = 5,
    Proof = 6,
    Spread = 7,
}

/// The trace's store, laid out as in `light_trace.slang`: the light kept at
/// 320x180 places, a pyramid of them, FAR's 40x23 points, and the cascades' rays
/// at half floats.
const TRACE_W: u32 = 5 * RADIANCE_CELL_W as u32;
const TRACE_H: u32 = 5 * RADIANCE_CELL_H as u32;
const TRACE_LEVELS: u32 = 6;
const TRACE_FAR: [u32; 2] = [40, 23];
const TRACE_RAYS: [u64; CASCADES as usize + 1] = [0, 230_400, 460_800, 696_320, 942_080];
const CASCADES: u32 = 4;
const TRACE_BYTES: u64 = 16
    * ((TRACE_W * TRACE_H) as u64 + 2 * 76_820 + 3 * (TRACE_FAR[0] * TRACE_FAR[1]) as u64)
    + 8 * TRACE_RAYS[CASCADES as usize];

/// Groups for a thread a point.
const POINT_GROUPS: [u32; 3] = [
    (SH_PROBE_W as u32).div_ceil(8),
    (SH_PROBE_H as u32).div_ceil(8),
    1,
];

/// The share of the title's own sky light kept in a reflection, bounded by the
/// estimate.
const SKY_KEPT: f32 = 0.25;

/// In its place: what the image holds was found on screen and stays, but for
/// the texels that found nothing.
const HITS_KEPT: f32 = -1.0;

/// The most a resolved reflection holds, as a multiple of the light around.
/// Measured on a recorded room: 1 gave natural eyes and see-through panes and
/// changed 3% of the picture.
const REFLECTION_MOST: f32 = 1.0;

fn reflection_limit_on(set: Option<&str>) -> bool {
    !set.is_some_and(|v| matches!(v.trim(), "0" | "off"))
}

/// Bit flags matching `ambient_fallback.slang`.
pub const AMBIENT_FLAG_CONSTANT: u32 = 1;
pub const AMBIENT_FLAG_SAFE_MODE: u32 = 2;
pub const AMBIENT_FLAG_SKY_CAP: u32 = 4;
const AMBIENT_SRC_FMT_SHIFT: u32 = 3;
const AMBIENT_FLAG_NOT_NOTED: u32 = 32;
/// `Gather` and `Raise`: what each point sees is looked for in the depth.
const AMBIENT_FLAG_NEAR: u32 = 64;
/// `FLAG_GLOSSY` in the shader.
const AMBIENT_FLAG_GLOSSY: u32 = 128;
/// `FLAG_OPEN` in the shader.
const AMBIENT_FLAG_OPEN: u32 = 256;
/// `FLAG_FAST_STEPS` in the shader (4 raymarch steps per ray in `CASCADE`).
const AMBIENT_FLAG_FAST_STEPS: u32 = 512;
/// `FLAG_HALF_CREASE` in the shader (6-tap crease AO spiral in `RAISE`).
const AMBIENT_FLAG_HALF_CREASE: u32 = 1024;

/// Returns `(src_fmt_tag, bytes_per_texel)` for HDR radiance/air `GpuImage`
/// formats supported directly by `ambient_fallback.slang`.
pub fn hdr_surface_format_info(format: ash::vk::Format) -> Option<(u32, u64)> {
    match format {
        ash::vk::Format::R32G32B32A32_SFLOAT => Some((0, 16)),
        ash::vk::Format::R16G16B16A16_SFLOAT => Some((1, 8)),
        ash::vk::Format::B10G11R11_UFLOAT_PACK32 => Some((2, 4)),
        _ => None,
    }
}

/// Whether an image of GFX10 format `code` can hold packed `R9G9B9E5` texels:
/// 32_UINT, which the screen-probe resolve packs them into, or 5_9_9_9 itself.
pub fn holds_rgb9e5(code: u16) -> bool {
    matches!(code, 20 | 81)
}

/// Returns `true` if a host image of `format` holds an image [`holds_rgb9e5`]
/// names. A 32_UINT image is held as `R32_SFLOAT`
/// ([`crate::texture::texel_format`]), a 5_9_9_9 one the GPU cannot store to
/// as `R16G16B16A16_SFLOAT`.
pub fn diffuse_probe_format_supported(format: ash::vk::Format) -> bool {
    matches!(
        format,
        ash::vk::Format::R32_SFLOAT
            | ash::vk::Format::R32_UINT
            | ash::vk::Format::E5B9G9R9_UFLOAT_PACK32
            | ash::vk::Format::R16G16B16A16_SFLOAT
    )
}

/// Returns `true` if `format` exposes a 32-bit float depth plane copyable as `float*`.
pub fn depth_surface_format_supported(format: ash::vk::Format) -> bool {
    matches!(
        format,
        ash::vk::Format::R32_SFLOAT
            | ash::vk::Format::D32_SFLOAT
            | ash::vk::Format::D32_SFLOAT_S8_UINT
    )
}

/// The least light around: `STRATA_AMBIENT_FLOOR`, else none. A floor of 0.15 is daylight to a
/// night scene: in run G284 four fifths of a picture at 03:00 sat on it, at hundreds of times the
/// street lamps' light.
fn ambient_floor(asked: Option<&str>) -> f32 {
    asked
        .and_then(|t| t.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0)
}

/// Persistent GPU-resident state for the live Slang non-RT ambient GI fallback.
/// Holds the `64x36` radiance cell buffer (plus slow EMA mean at `[CELLS]`),
/// the `160x90` directional first-order SH probe buffer, and reusable GPU
/// staging buffers for zero-stall `GpuImage` round-trips.
pub struct AmbientFallbackState {
    cells: crate::runner::BdaBuffer,
    points: crate::runner::BdaBuffer,
    scratch_src: Option<crate::runner::BdaBuffer>,
    scratch_depth: Option<crate::runner::BdaBuffer>,
    scratch_albedo: Option<crate::runner::BdaBuffer>,
    scratch_marks: Option<crate::runner::BdaBuffer>,
    /// Where the stencil of the picture being made is, for the next resolve.
    marks_bda: u64,
    /// The sky's mean light, for the reflections' limit.
    sky: Option<crate::runner::BdaBuffer>,
    /// The store of lit surfaces, and the cameras its passes read, in turn.
    store: Option<crate::runner::BdaBuffer>,
    cameras: Option<crate::runner::BdaBuffer>,
    turn: usize,
    /// Where this picture's pair of cameras is; 0 if either is not known.
    pair_bda: u64,
    /// What `light_trace.slang` keeps; none with the bitmask.
    trace: Option<crate::runner::BdaBuffer>,
    /// What `cortao.slang` keeps, for a picture of that size.
    open: Option<(crate::runner::BdaBuffer, [u32; 2])>,
    /// The grid of the world, with the holographic cascades.
    field: Option<crate::light_field::LightField>,
    /// The camera of the picture being made, that of the one before, whose
    /// light the cells keep, and whether the pass to come knows its own.
    camera: Option<Camera>,
    camera_before: Option<Camera>,
    /// When the store was last looked after, and the seconds the camera moved.
    last: std::time::Instant,
    moved: f32,
    pub kept_once: bool,
    /// The points of [`AmbientFallbackMode::Gather`] have been made.
    gathered: bool,
    pub config: AmbientConfig,
    pub floor_level: f32,
    pub most_mult: f32,
    pub near_plane: f32,
    pub tan_y: f32,
    pub safe_mode: bool,
    pub sky_cap: bool,
    /// Each point looks for what it sees in the depth, so that nothing lights
    /// it through a wall and what stands near does (`STRATA_AMBIENT_NEAR=0`:
    /// off).
    pub near: bool,
    pub jump_factor: f32,
    /// The pre-exposure of the pass being recorded, and those of the passes
    /// that left the kept light: the cells and points, the mean, the places.
    pre_now: Option<f32>,
    cells_pre: Option<f32>,
    mean_pre: Option<f32>,
    added_pre: Option<f32>,
    /// Temporal cadence counter and last traced camera/pre-exposure for skip guards.
    resolve_frame: u64,
    last_trace_camera: Option<Camera>,
    last_trace_pre: Option<f32>,
}

/// What light held at pre-exposure `then` is times to be held at `now`; 1 when
/// either is unknown or the answer is no number in [1/4096, 4096].
pub fn carry_ratio(now: Option<f32>, then: Option<f32>) -> f32 {
    match (now, then) {
        (Some(now), Some(then)) => {
            let r = now / then;
            if (1.0 / 4096.0..=4096.0).contains(&r) {
                r
            } else {
                1.0
            }
        }
        _ => 1.0,
    }
}

/// How long the slow mean of the light around takes to settle, in seconds.
const SETTLE: f32 = 0.25;

/// The share of the way the slow mean goes in a frame of `dt` seconds: by the
/// clock, not by frames, which are few here.
fn follow_for(dt: f32) -> f32 {
    1.0 - (-dt.max(0.0) / SETTLE).exp()
}

/// What `LEARN` and `SELECT` read (`Cameras` of the shader).
#[repr(C)]
#[derive(Clone, Copy)]
struct Cameras {
    before: [[f32; 4]; 4],
    now: [[f32; 4]; 4],
    clock: [f32; 4],
}

impl Cameras {
    fn of(before: Camera, now: Camera, seconds: f32) -> Self {
        let rows = |c: Camera| [c.at, c.right, c.up, c.ahead];
        Self {
            before: rows(before),
            now: rows(now),
            clock: [seconds, 0.0, 0.0, 0.0],
        }
    }
}

impl AmbientFallbackState {
    /// Allocates and zeroes the persistent `cells` and `points` BDA buffers.
    pub fn new(
        runner: &crate::runner::ComputeRunner,
        config: AmbientConfig,
    ) -> Result<Self, crate::context::GpuError> {
        // On the card: every point reads all the cells, every pixel four points.
        let cells = runner.alloc_small_mapped(AMBIENT_FALLBACK_CELL_BYTES)?;
        // SAFETY: `cells` is host-visible and allocated for `AMBIENT_FALLBACK_CELL_BYTES`.
        unsafe {
            std::ptr::write_bytes(cells.ptr, 0, AMBIENT_FALLBACK_CELL_BYTES as usize);
        }
        let points = match runner.alloc_small_mapped(AMBIENT_FALLBACK_POINT_BYTES) {
            Ok(b) => b,
            Err(e) => {
                runner.free_bda_buffer(cells);
                return Err(e);
            }
        };
        // SAFETY: `points` is host-visible and allocated for `AMBIENT_FALLBACK_POINT_BYTES`.
        unsafe {
            std::ptr::write_bytes(points.ptr, 0, AMBIENT_FALLBACK_POINT_BYTES as usize);
        }
        let trace = (config.method != LightMethod::VisibilityBitmask)
            .then(|| {
                let empty = vec![0u8; TRACE_BYTES as usize];
                runner.alloc_vram_bda_buffer(TRACE_BYTES, &empty)
            })
            .and_then(|b| {
                b.inspect_err(|e| {
                    eprintln!(
                        "[strata-gpu] light: no memory for {}: {e}",
                        config.method.name()
                    )
                })
                .ok()
            });
        let field = (trace.is_some() && config.method == LightMethod::HolographicCascades)
            .then(|| crate::light_field::LightField::new(runner))
            .and_then(|f| {
                f.inspect_err(|e| eprintln!("[strata-gpu] light: no memory for the grid: {e}"))
                    .ok()
            });
        Ok(Self {
            cells,
            points,
            scratch_src: None,
            scratch_depth: None,
            scratch_albedo: None,
            scratch_marks: None,
            marks_bda: 0,
            sky: None,
            store: None,
            cameras: None,
            turn: 0,
            pair_bda: 0,
            trace,
            open: None,
            field,
            camera: None,
            camera_before: None,
            last: std::time::Instant::now(),
            moved: 1.0,
            kept_once: false,
            gathered: false,
            config,
            floor_level: ambient_floor(
                env_first("STRATA_AMBIENT_FLOOR", "SCARLETT_AMBIENT_FLOOR").as_deref(),
            ),
            most_mult: 4.0,
            near_plane: 0.1,
            tan_y: 0.45,
            safe_mode: true,
            sky_cap: true,
            near: std::env::var("STRATA_AMBIENT_NEAR").map_or(true, |v| v.trim() != "0"),
            jump_factor: 3.0,
            pre_now: None,
            cells_pre: None,
            mean_pre: None,
            added_pre: None,
            resolve_frame: 0,
            last_trace_camera: None,
            last_trace_pre: None,
        })
    }

    /// The title's pre-exposure as the pass about to be hooked reads it (the
    /// scene's values are radiance times it). Everything kept from one pass to
    /// the next is in those values. `None` keeps the last one said.
    pub fn set_pre_exposure(&mut self, factor: Option<f32>) {
        if let Some(f) = factor.filter(|f| f.is_finite() && *f > 0.0) {
            self.pre_now = Some(f);
        }
    }

    /// The camera of the picture whose resolve is about to be hooked; `None` if
    /// its record was not found, and the store of lit surfaces rests.
    pub fn set_camera(&mut self, camera: Option<Camera>) {
        self.camera = camera;
        if let Some(c) = camera {
            self.near_plane = c.near;
            self.tan_y = c.at[3];
        }
    }

    /// The buffers of the store, made when first asked for, unless
    /// `STRATA_AMBIENT_STORE=0`.
    fn store_ready(&mut self, runner: &crate::runner::ComputeRunner) -> bool {
        static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ASKED.get_or_init(|| {
            std::env::var("STRATA_AMBIENT_STORE").map_or(true, |v| v.trim() != "0")
        });
        if on && self.store.is_none() {
            let empty = vec![0u8; STORE_BYTES as usize];
            self.store = runner.alloc_vram_bda_buffer(STORE_BYTES, &empty).ok();
        }
        if on && self.cameras.is_none() {
            self.cameras = runner
                .alloc_bda_buffer((CAMERAS * size_of::<Cameras>()) as u64)
                .ok();
        }
        on && self.store.is_some() && self.cameras.is_some()
    }

    /// Notes the lit surfaces of the picture before in the store (`LEARN`,
    /// before `PLACE` puts this picture's places over its own) and lists those
    /// this one does not show (`SELECT`). Returns the store's address for
    /// `GATHER`, 0 if it rests.
    fn record_store(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        depth: u64,
        width: u32,
        height: u32,
    ) -> Result<u64, crate::context::GpuError> {
        let before = std::mem::replace(&mut self.camera_before, self.camera);
        self.pair_bda = 0;
        let Some(now) = self.camera else {
            return Ok(0);
        };
        if !self.store_ready(runner) {
            return Ok(0);
        }
        let (Some(store), Some(cameras)) = (&self.store, &self.cameras) else {
            return Ok(0);
        };
        let store = store.bda;
        self.turn = (self.turn + 1) % CAMERAS;
        let spent = self.last.elapsed().as_secs_f32().min(1.0);
        self.last = std::time::Instant::now();
        let before_or = before.unwrap_or(now);
        if now.moved_from(&before_or, spent) {
            self.moved += spent;
        }
        let pair = Cameras::of(before_or, now, self.moved);
        // SAFETY: mapped and of that many pairs; the GPU is done with the one
        // written CAMERAS pictures ago.
        unsafe {
            cameras
                .ptr
                .cast::<Cameras>()
                .add(self.turn)
                .write_unaligned(pair)
        };
        let at = cameras.bda + (self.turn * size_of::<Cameras>()) as u64;
        let params = |mode, slices| {
            let mut p = self.base_params(mode, at, depth, width, height, slices, 0.0);
            p.store_addr = store;
            p.pre = self.cells_pre.unwrap_or(1.0);
            p
        };
        if before.is_some() {
            runner.ambient_fallback_dispatch(
                params(AmbientFallbackMode::Learn, 1),
                [
                    (RADIANCE_CELL_W as u32).div_ceil(8),
                    (RADIANCE_CELL_H as u32).div_ceil(8),
                    1,
                ],
            )?;
        }
        runner.ambient_fallback_dispatch(params(AmbientFallbackMode::Select, 0), [1, 1, 1])?;
        runner.ambient_fallback_dispatch(
            params(AmbientFallbackMode::Select, 1),
            [(STORE_HELD / 64) as u32, 1, 1],
        )?;
        self.pair_bda = if before.is_some() { at } else { 0 };
        Ok(store)
    }

    fn carry(&self, what: &str, then: Option<f32>) -> f32 {
        let ratio = carry_ratio(self.pre_now, then);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if (ratio - 1.0).abs() > 1e-3
            && SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32
        {
            eprintln!("[strata-gpu] ambient fallback: {what} carried by {ratio} (pre-exposure)");
        }
        ratio
    }

    /// What the passes so far left: the room's mean light and how much of the
    /// view the kept cells and the points light.
    /// Waits for the GPU.
    pub fn measured(&self, runner: &crate::runner::ComputeRunner) -> String {
        let _ = runner.flush_batch();
        let floats = |b: &crate::runner::BdaBuffer, n: usize| -> Vec<[f32; 4]> {
            // SAFETY: the buffer is mapped and at least that long, and the
            // GPU is done with it.
            unsafe { b.as_slice::<[f32; 4]>(n) }.to_vec()
        };
        let cells = floats(&self.cells, RADIANCE_CELLS + 1);
        let points = floats(&self.points, SH_PROBE_W * SH_PROBE_H * 3);
        let share = |lit: usize, of: usize| 100 * lit / of.max(1);
        let lit = cells[..RADIANCE_CELLS]
            .iter()
            .filter(|c| c[..3].iter().any(|&v| v > 0.0))
            .count();
        let lit_points = points.iter().filter(|p| p[3] > 0.0).count();
        format!(
            "room mean {:?}, {}% of the cells and {}% of the points lit",
            cells[RADIANCE_CELLS],
            share(lit, RADIANCE_CELLS),
            share(lit_points, points.len()),
        )
    }

    /// The room's mean light as it is in memory now, without waiting: maybe
    /// a frame old.
    pub fn mean_now(&self) -> [f32; 4] {
        // SAFETY: a mapped buffer of that many cells and the mean.
        unsafe {
            self.cells
                .as_slice::<[f32; 4]>(RADIANCE_CELLS + 1)
                .as_ptr()
                .add(RADIANCE_CELLS)
                .read_volatile()
        }
    }

    /// The slow mean of what is indoors as the CPU sees it now, and its
    /// share of the picture (diagnostics).
    pub fn room_now(&self) -> [f32; 4] {
        // SAFETY: the last element of the mapped `cells`.
        unsafe {
            self.cells
                .ptr
                .add(AMBIENT_FALLBACK_CELL_BYTES as usize - 16)
                .cast::<[f32; 4]>()
                .read_volatile()
        }
    }

    /// The share of the light on them the surfaces seen send back, as it is in
    /// memory now.
    pub fn returned_now(&self) -> [f32; 4] {
        // SAFETY: a mapped buffer of `AMBIENT_FALLBACK_CELL_BYTES`.
        unsafe {
            self.cells
                .ptr
                .cast::<[f32; 4]>()
                .add(27 * RADIANCE_CELLS + 1)
                .read_volatile()
        }
    }

    pub fn cells_bda(&self) -> u64 {
        self.cells.bda
    }

    pub fn points_bda(&self) -> u64 {
        self.points.bda
    }

    fn base_params(
        &self,
        mode: AmbientFallbackMode,
        src_addr: u64,
        depth_addr: u64,
        width: u32,
        height: u32,
        depth_slices: u32,
        dt: f32,
    ) -> crate::passes::AmbientFallbackParams {
        let (level, constant_flag) = match self.config.mode {
            AmbientMode::Off => (0.0, 0),
            AmbientMode::Estimate { share } => (share, 0),
            AmbientMode::Constant(c) => (c, AMBIENT_FLAG_CONSTANT),
        };
        let flags = constant_flag
            | if self.safe_mode {
                AMBIENT_FLAG_SAFE_MODE
            } else {
                0
            }
            | if self.sky_cap {
                AMBIENT_FLAG_SKY_CAP
            } else {
                0
            }
            | if self.config.method != LightMethod::Standard && (self.near || self.trace.is_some())
            {
                AMBIENT_FLAG_NEAR
            } else {
                0
            }
            | if self.config.gi_preset.fast_steps() {
                AMBIENT_FLAG_FAST_STEPS
            } else {
                0
            }
            | if self.config.gi_preset.half_crease() {
                AMBIENT_FLAG_HALF_CREASE
            } else {
                0
            };
        let most_mult = self.config.rt_band.map_or(self.most_mult, |b| b.most);
        crate::passes::AmbientFallbackParams {
            src_addr,
            depth_addr,
            cells_addr: self.cells.bda,
            points_addr: self.points.bda,
            width,
            height,
            depth_slices,
            mode: mode as u32,
            level,
            floor_level: self.floor_level,
            most_mult,
            flags,
            follow: follow_for(dt),
            jump_factor: self.jump_factor,
            crease_strength: self.config.crease.strength * self.config.gi_preset.crease_scale(),
            crease_radius: self.config.crease.radius_m,
            near_plane: self.near_plane,
            tan_y: self.tan_y,
            air_multiple: self.config.air_probe_multiple,
            dt,
            carry: 1.0,
            pre: 1.0,
            albedo_addr: 0,
            store_addr: 0,
            marks_addr: self.marks_bda,
        }
    }

    /// Runs `KEEP` + `MEAN` over an RGBA32F screen-space radiance surface (`CS_CacheScreenSpaceRadiance`).
    pub fn record_radiance_keep(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        radiance_bda: u64,
        width: u32,
        height: u32,
        dt: f32,
    ) -> Result<(), crate::context::GpuError> {
        if matches!(self.config.mode, AmbientMode::Off) || width == 0 || height == 0 {
            return Ok(());
        }
        let mut keep = self.base_params(
            AmbientFallbackMode::Keep,
            radiance_bda,
            0,
            width,
            height,
            1,
            dt,
        );
        keep.carry = self.carry("the places lit", self.added_pre);
        keep.store_addr = self.trace_bda();
        runner
            .ambient_fallback_dispatch(keep, [RADIANCE_CELL_W as u32, RADIANCE_CELL_H as u32, 1])?;
        let mut mean = self.base_params(
            AmbientFallbackMode::Mean,
            radiance_bda,
            0,
            width,
            height,
            1,
            dt,
        );
        mean.carry = self.carry("the room's mean", self.mean_pre);
        runner.ambient_fallback_dispatch(mean, [1, 1, 1])?;
        self.cells_pre = self.pre_now;
        self.mean_pre = self.pre_now;
        self.kept_once = true;
        Ok(())
    }

    fn trace_bda(&self) -> u64 {
        self.trace.as_ref().map_or(0, |b| b.bda)
    }

    /// In place of `GATHER`: the points by the method asked for.
    fn record_trace(
        &self,
        runner: &crate::runner::ComputeRunner,
        base: crate::passes::AmbientFallbackParams,
    ) -> Result<(), crate::context::GpuError> {
        let run = |pass: TracePass, turn: u32, size: [u32; 2]| {
            let mut p = base;
            p.depth_slices = turn;
            p.albedo_addr = self.trace_bda();
            p.src_addr = self.pair_bda;
            p.marks_addr = self.field.as_ref().map_or(0, |f| f.bda());
            let groups = [size[0].div_ceil(8), size[1].div_ceil(8), 1];
            runner.light_trace_dispatch(pass as usize, p, groups)
        };
        const POINTS: [u32; 2] = [SH_PROBE_W as u32, SH_PROBE_H as u32];
        run(TracePass::Finest, 0, [TRACE_W, TRACE_H])?;
        if self.config.method == LightMethod::Standard {
            run(TracePass::Far, 0, [8 * TRACE_FAR[0] * TRACE_FAR[1], 1])?;
            return run(TracePass::Spread, 0, POINTS);
        }
        for l in 1..TRACE_LEVELS {
            run(
                TracePass::Coarser,
                l,
                [TRACE_W, TRACE_H].map(|n| n.div_ceil(1 << l)),
            )?;
        }
        // A group a point.
        run(TracePass::Far, 0, [8 * TRACE_FAR[0] * TRACE_FAR[1], 1])?;
        if let Some(field) = &self.field {
            field.record(
                runner,
                crate::light_field::Seen {
                    trace: self.trace_bda(),
                    store: base.store_addr,
                    cams: self.pair_bda,
                    cells: self.cells.bda,
                    tan: [
                        base.tan_y * base.width as f32 / base.height as f32,
                        base.tan_y,
                    ],
                },
            )?;
        }
        match self.config.method {
            LightMethod::RadianceCascades
            | LightMethod::HolographicCascades
            | LightMethod::SurfaceCache => {
                for c in (0..CASCADES).rev() {
                    let side = 4 << c;
                    run(
                        TracePass::Cascade,
                        c,
                        POINTS.map(|n| n.div_ceil(1 << c) * side),
                    )?;
                }
                run(TracePass::Join, 0, POINTS)
            }
            LightMethod::BeamTracing => run(TracePass::Beams, 0, POINTS),
            LightMethod::VisibilityBitmask | LightMethod::Standard | LightMethod::Reference => {
                for part in 0..16 {
                    run(TracePass::Proof, part, POINTS)?;
                }
                Ok(())
            }
        }
    }

    /// How open each pixel is to the light around, for `RAISE`.
    fn record_open(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        base: crate::passes::AmbientFallbackParams,
    ) -> Result<(), crate::context::GpuError> {
        use crate::cortao::{Pass, REACH, looked, store_bytes, table};
        let size = [base.width, base.height];
        if self.open.as_ref().is_none_or(|(_, s)| *s != size) {
            if let Some((old, _)) = self.open.take() {
                runner.free_bda_buffer(old);
            }
            let mut first = table();
            first.resize(store_bytes(size) as usize, 0);
            let b = runner.alloc_vram_bda_buffer(first.len() as u64, &first)?;
            self.open = Some((b, size));
        }
        let mut p = base;
        p.store_addr = self.open_bda();
        p.crease_radius = REACH;
        let [w, h] = looked(size);
        for pass in [Pass::Depths, Pass::Look, Pass::Filter] {
            runner.cortao_dispatch(pass as usize, p, [w.div_ceil(8), h.div_ceil(8), 1])?;
        }
        Ok(())
    }

    fn open_bda(&self) -> u64 {
        self.open.as_ref().map_or(0, |(b, _)| b.bda)
    }

    fn should_skip_trace(&self) -> bool {
        let cadence = self.config.gi_cadence.clamp(1, 4);
        if cadence <= 1 || !self.gathered || (self.resolve_frame % u64::from(cadence) == 0) {
            return false;
        }
        let pre_ratio = carry_ratio(self.pre_now, self.last_trace_pre);
        if !(0.8..=1.25).contains(&pre_ratio) {
            return false;
        }
        if let (Some(now), Some(then)) = (self.camera, self.last_trace_camera) {
            let dx = now.at[0] - then.at[0];
            let dy = now.at[1] - then.at[1];
            let dz = now.at[2] - then.at[2];
            if dx * dx + dy * dy + dz * dz > 0.25 {
                return false;
            }
            let dot_ahead = now.ahead[0] * then.ahead[0]
                + now.ahead[1] * then.ahead[1]
                + now.ahead[2] * then.ahead[2];
            if dot_ahead <= 0.96 {
                return false;
            }
        }
        true
    }

    /// Runs `PLACE` + `GATHER` (LDS Wave64) + `RAISE` over a packed `R9G9B9E5` (`uint32`)
    /// diffuse screen-probe UAV (`CS_ScreenProbes_TemporalResolve_*`).
    pub fn record_diffuse_resolve(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        diffuse_rgb9e5_bda: u64,
        depth_r32f_bda: u64,
        width: u32,
        height: u32,
        dt: f32,
        light_f16: bool,
        albedo_bda: u64,
    ) -> Result<(), crate::context::GpuError> {
        if matches!(self.config.mode, AmbientMode::Off) || width == 0 || height == 0 {
            return Ok(());
        }
        let is_const = matches!(self.config.mode, AmbientMode::Constant(_));
        if !is_const && !self.kept_once {
            return Ok(());
        }
        if !is_const && !self.should_skip_trace() {
            let store = if self.config.gi_preset.use_store() {
                self.record_store(runner, depth_r32f_bda, width, height)?
            } else {
                0
            };
            let place = self.base_params(
                AmbientFallbackMode::Place,
                diffuse_rgb9e5_bda,
                depth_r32f_bda,
                width,
                height,
                1,
                dt,
            );
            runner.ambient_fallback_dispatch(
                place,
                [
                    (RADIANCE_CELL_W as u32).div_ceil(8),
                    (RADIANCE_CELL_H as u32).div_ceil(8),
                    1,
                ],
            )?;
            let mut gather = self.base_params(
                AmbientFallbackMode::Gather,
                diffuse_rgb9e5_bda,
                depth_r32f_bda,
                width,
                height,
                1,
                dt,
            );
            gather.store_addr = store;
            if self.trace.is_some() {
                self.record_trace(runner, gather)?;
            } else {
                runner.ambient_fallback_dispatch(gather, POINT_GROUPS)?;
            }
            // The reference is left as it was found.
            if gather.flags & AMBIENT_FLAG_NEAR != 0 && self.config.method != LightMethod::Reference
            {
                gather.mode = AmbientFallbackMode::Smooth as u32;
                runner.ambient_fallback_dispatch(gather, POINT_GROUPS)?;
            }
            self.gathered = true;
            self.last_trace_camera = self.camera;
            self.last_trace_pre = self.pre_now;
        }
        self.resolve_frame = self.resolve_frame.wrapping_add(1);
        let mut raise = self.base_params(
            AmbientFallbackMode::Raise,
            diffuse_rgb9e5_bda,
            depth_r32f_bda,
            width,
            height,
            1,
            dt,
        );
        if light_f16 {
            raise.flags |= 1 << AMBIENT_SRC_FMT_SHIFT;
        }
        if !is_const
            && self.config.method == LightMethod::Standard
            && self.config.crease.strength > 0.0
        {
            self.record_open(runner, raise)?;
            raise.store_addr = self.open_bda();
            raise.flags |= AMBIENT_FLAG_OPEN;
        }
        raise.carry = self.carry("the room's light", self.cells_pre);
        raise.albedo_addr = albedo_bda;
        runner.ambient_fallback_dispatch(raise, [width.div_ceil(8), height.div_ceil(8), 1])?;
        // The places the next keeping of the light reads are in these values.
        self.added_pre = self.pre_now;
        Ok(())
    }

    /// Runs `AIR` to bound an RGBA32F volumetric air-probe buffer (`CS_ShadeAlpha` /
    /// `CS_AccumulateLocalLightInscatteringVolume`).
    pub fn record_air_bound(
        &self,
        runner: &crate::runner::ComputeRunner,
        air_rgba32f_bda: u64,
        width: u32,
        height: u32,
        depth_slices: u32,
    ) -> Result<(), crate::context::GpuError> {
        if matches!(self.config.mode, AmbientMode::Off)
            || !self.kept_once
            || self.config.air_probe_multiple <= 0.0
            || width == 0
            || height == 0
            || depth_slices == 0
        {
            return Ok(());
        }
        let air = self.base_params(
            AmbientFallbackMode::Air,
            air_rgba32f_bda,
            0,
            width,
            height,
            depth_slices,
            0.0,
        );
        let mut air = air;
        air.carry = self.carry("the air's bound", self.cells_pre);
        runner.ambient_fallback_dispatch(air, [width.div_ceil(8), height.div_ceil(8), depth_slices])
    }

    fn ensure_scratch(
        runner: &crate::runner::ComputeRunner,
        slot: &mut Option<crate::runner::BdaBuffer>,
        bytes: u64,
    ) -> Result<(ash::vk::Buffer, u64), crate::context::GpuError> {
        let need = bytes.max(16);
        if slot.as_ref().is_none_or(|b| b.size < need) {
            if let Some(old) = slot.take() {
                runner.free_bda_buffer(old);
            }
            *slot = Some(runner.alloc_vram_bda_buffer(need, &[])?);
        }
        let b = slot.as_ref().expect("scratch buffer allocated");
        Ok((b.buffer, b.bda))
    }

    /// Zero-stall `GpuImage` wrapper for [`Self::record_radiance_keep`]
    /// supporting `R32G32B32A32_SFLOAT`, `R16G16B16A16_SFLOAT`, and
    /// `B10G11R11_UFLOAT_PACK32`.
    pub fn record_radiance_keep_image(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        radiance: &crate::images::GpuImage,
        dt: f32,
    ) -> Result<bool, crate::context::GpuError> {
        if matches!(self.config.mode, AmbientMode::Off)
            || radiance.width == 0
            || radiance.height == 0
        {
            return Ok(false);
        }
        let Some((fmt_tag, bpe)) = hdr_surface_format_info(radiance.format) else {
            return Ok(false);
        };
        let bytes = u64::from(radiance.width) * u64::from(radiance.height) * bpe;
        let (buf, bda) = Self::ensure_scratch(runner, &mut self.scratch_src, bytes)?;
        runner.deferrable(|| runner.copy_image_to_bda_buffer(radiance, buf, 0, 0, 1))?;
        let mut keep = self.base_params(
            AmbientFallbackMode::Keep,
            bda,
            0,
            radiance.width,
            radiance.height,
            1,
            dt,
        );
        keep.flags |= fmt_tag << AMBIENT_SRC_FMT_SHIFT;
        keep.carry = self.carry("the places lit", self.added_pre);
        keep.store_addr = self.trace_bda();
        runner
            .ambient_fallback_dispatch(keep, [RADIANCE_CELL_W as u32, RADIANCE_CELL_H as u32, 1])?;
        let mut mean = self.base_params(
            AmbientFallbackMode::Mean,
            bda,
            0,
            radiance.width,
            radiance.height,
            1,
            dt,
        );
        mean.carry = self.carry("the room's mean", self.mean_pre);
        runner.ambient_fallback_dispatch(mean, [1, 1, 1])?;
        self.cells_pre = self.pre_now;
        self.mean_pre = self.pre_now;
        self.kept_once = true;
        Ok(true)
    }

    /// Zero-stall `GpuImage` wrapper for [`Self::record_diffuse_resolve`]
    /// supporting `R32_UINT` / `E5B9G9R9_UFLOAT_PACK32` diffuse UAVs and
    /// `R32_SFLOAT` / `D32_SFLOAT` / `D32_SFLOAT_S8_UINT` depth images.
    pub fn record_diffuse_resolve_images(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        diffuse: &crate::images::GpuImage,
        depth: &crate::images::GpuImage,
        albedo: Option<&crate::images::GpuImage>,
        dt: f32,
    ) -> Result<bool, crate::context::GpuError> {
        if matches!(self.config.mode, AmbientMode::Off)
            || diffuse.width == 0
            || diffuse.height == 0
            || diffuse.width != depth.width
            || diffuse.height != depth.height
        {
            return Ok(false);
        }
        if !diffuse_probe_format_supported(diffuse.format)
            || !depth_surface_format_supported(depth.format)
        {
            return Ok(false);
        }
        let is_const = matches!(self.config.mode, AmbientMode::Constant(_));
        if !is_const && !self.kept_once {
            return Ok(false);
        }
        let light_f16 = diffuse.format == ash::vk::Format::R16G16B16A16_SFLOAT;
        let bytes = u64::from(diffuse.width) * u64::from(diffuse.height) * 4;
        let light_bytes = if light_f16 { bytes * 2 } else { bytes };
        let (diff_buf, diff_bda) =
            Self::ensure_scratch(runner, &mut self.scratch_src, light_bytes)?;
        let (depth_buf, depth_bda) = Self::ensure_scratch(runner, &mut self.scratch_depth, bytes)?;
        runner.deferrable(|| runner.copy_image_to_bda_buffer(diffuse, diff_buf, 0, 0, 1))?;
        runner.deferrable(|| runner.copy_image_to_bda_buffer(depth, depth_buf, 0, 0, 1))?;
        let albedo_bda = match albedo.filter(|a| {
            a.format == ash::vk::Format::R8G8B8A8_SRGB
                && (a.width, a.height) == (diffuse.width, diffuse.height)
        }) {
            Some(a) => {
                let (buf, bda) = Self::ensure_scratch(runner, &mut self.scratch_albedo, bytes)?;
                runner.deferrable(|| runner.copy_image_to_bda_buffer(a, buf, 0, 0, 1))?;
                bda
            }
            None => 0,
        };
        self.marks_bda = 0;
        if depth.format == ash::vk::Format::D32_SFLOAT_S8_UINT {
            let (buf, bda) = Self::ensure_scratch(
                runner,
                &mut self.scratch_marks,
                (bytes / 4).next_multiple_of(4),
            )?;
            runner.deferrable(|| {
                runner.copy_plane_to_bda_buffer(
                    depth,
                    ash::vk::ImageAspectFlags::STENCIL,
                    buf,
                    0,
                    0,
                    1,
                )
            })?;
            self.marks_bda = bda;
        }
        self.record_diffuse_resolve(
            runner,
            diff_bda,
            depth_bda,
            diffuse.width,
            diffuse.height,
            dt,
            light_f16,
            albedo_bda,
        )?;
        self.gathered = !is_const;
        runner.deferrable(|| runner.copy_bda_buffer_to_image(diff_buf, 0, diffuse, 0, 1))?;
        Ok(true)
    }

    /// The same estimate for the resolve's rough reflections, which nothing
    /// fills without rays (all zero in the captures of run G293: wet and
    /// glossy surfaces reflected black). Right after
    /// [`Self::record_diffuse_resolve_images`], whose depth it reads.
    pub fn record_rough_resolve_image(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        rough: &crate::images::GpuImage,
        dt: f32,
    ) -> Result<bool, crate::context::GpuError> {
        let depth_bda = match &self.scratch_depth {
            Some(b) if b.size >= u64::from(rough.width) * u64::from(rough.height) * 4 => b.bda,
            _ => return Ok(false),
        };
        if !self.config.specular.enabled
            || !self.gathered
            || rough.width == 0
            || rough.height == 0
            || !diffuse_probe_format_supported(rough.format)
        {
            return Ok(false);
        }
        let f16 = rough.format == ash::vk::Format::R16G16B16A16_SFLOAT;
        let bytes = u64::from(rough.width) * u64::from(rough.height) * if f16 { 8 } else { 4 };
        let (buf, bda) = Self::ensure_scratch(runner, &mut self.scratch_src, bytes)?;
        runner.deferrable(|| runner.copy_image_to_bda_buffer(rough, buf, 0, 0, 1))?;
        self.record_rough(runner, bda, depth_bda, [rough.width, rough.height], f16, dt)?;
        runner.deferrable(|| runner.copy_bda_buffer_to_image(buf, 0, rough, 0, 1))?;
        Ok(true)
    }

    fn record_rough(
        &self,
        runner: &crate::runner::ComputeRunner,
        bda: u64,
        depth_bda: u64,
        [w, h]: [u32; 2],
        f16: bool,
        dt: f32,
    ) -> Result<(), crate::context::GpuError> {
        let mut raise = self.base_params(AmbientFallbackMode::Raise, bda, depth_bda, w, h, 1, dt);
        raise.level *= self.config.specular.room_share;
        raise.flags |= AMBIENT_FLAG_NOT_NOTED | AMBIENT_FLAG_GLOSSY;
        raise.carry = self.carry("rough reflections", self.cells_pre);
        if self.open.as_ref().is_some_and(|(_, s)| *s == [w, h]) {
            raise.store_addr = self.open_bda();
            raise.flags |= AMBIENT_FLAG_OPEN;
        }
        if f16 {
            raise.flags |= 1 << AMBIENT_SRC_FMT_SHIFT;
        }
        runner.ambient_fallback_dispatch(raise, [w.div_ceil(8), h.div_ceil(8), 1])
    }

    /// Right after a resolve of the traced reflections: without rays they
    /// hold the sky's light indoors too (white windscreens, panes and eyes),
    /// so each texel is held to the light around, hue kept. Needs this
    /// picture's points; `false` if it did nothing.
    pub fn record_reflection_limit(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        reflections: &crate::images::GpuImage,
    ) -> Result<bool, crate::context::GpuError> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            reflection_limit_on(std::env::var("STRATA_REFLECTION_LIMIT").ok().as_deref())
        });
        let (w, h) = (reflections.width, reflections.height);
        if !on
            || !self.gathered
            || w == 0
            || h == 0
            || !matches!(reflections.shape, crate::images::ImageShape::D2 { .. })
            || !diffuse_probe_format_supported(reflections.format)
        {
            return Ok(false);
        }
        let f16 = reflections.format == ash::vk::Format::R16G16B16A16_SFLOAT;
        let bytes = u64::from(w) * u64::from(h) * if f16 { 8 } else { 4 };
        let (buf, bda) = Self::ensure_scratch(runner, &mut self.scratch_src, bytes)?;
        let (_, sky) = Self::ensure_scratch(runner, &mut self.sky, 16)?;
        runner.deferrable(|| runner.copy_image_to_bda_buffer(reflections, buf, 0, 0, 1))?;
        self.record_limit(runner, bda, sky, [w, h], f16)?;
        runner.deferrable(|| runner.copy_bda_buffer_to_image(buf, 0, reflections, 0, 1))?;
        Ok(true)
    }

    fn record_limit(
        &self,
        runner: &crate::runner::ComputeRunner,
        src_addr: u64,
        sky_addr: u64,
        [width, height]: [u32; 2],
        rgba16f: bool,
    ) -> Result<(), crate::context::GpuError> {
        let mut p = crate::passes::ReflectionLimitParams {
            src_addr,
            cells_addr: self.cells.bda,
            points_addr: self.points.bda,
            sky_addr,
            width,
            height,
            mode: 0,
            rgba16f,
            multiple: REFLECTION_MOST,
            carry: self.carry("the reflections' limit", self.cells_pre),
        };
        runner.reflection_limit_dispatch(p, [1, 1, 1])?;
        p.mode = 1;
        runner.reflection_limit_dispatch(p, [width.div_ceil(8), height.div_ceil(8), 1])
    }

    /// Puts the light around, along the reflected direction, where the title's
    /// reflection rays (`CS_RayMiss`) took the sky's: without structures to hit
    /// nearly all of them do, and the sky's cube maps are tens of times brighter
    /// than a room or a street at night. What the title finds on screen
    /// (`CS_ResolveScreenSpace`) is written over it next, and then `hits` is
    /// set: metal reflects nothing but what is around it, so where such a ray
    /// ends on metal it brought black home and kept it black for good, in
    /// squares and specks. Only texels as good as black are changed then.
    /// `depth` is the picture's, twice the size of `reflected`.
    pub fn record_reflect_image(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        reflected: &crate::images::GpuImage,
        depth: &crate::images::GpuImage,
        hits: bool,
    ) -> Result<bool, crate::context::GpuError> {
        let Some((tag, bpe)) = hdr_surface_format_info(reflected.format) else {
            return Ok(false);
        };
        let (w, h) = (reflected.width, reflected.height);
        if !self.config.specular.enabled
            || !self.gathered
            || w == 0
            || h == 0
            || depth.width.abs_diff(w * 2) > 1
            || depth.height.abs_diff(h * 2) > 1
            || !depth_surface_format_supported(depth.format)
        {
            return Ok(false);
        }
        let bytes = u64::from(w) * u64::from(h) * bpe;
        let (buf, bda) = Self::ensure_scratch(runner, &mut self.scratch_src, bytes)?;
        let depth_bytes = u64::from(depth.width) * u64::from(depth.height) * 4;
        let (depth_buf, depth_bda) =
            Self::ensure_scratch(runner, &mut self.scratch_depth, depth_bytes)?;
        runner.deferrable(|| runner.copy_image_to_bda_buffer(reflected, buf, 0, 0, 1))?;
        runner.deferrable(|| runner.copy_image_to_bda_buffer(depth, depth_buf, 0, 0, 1))?;
        self.record_reflect(
            runner,
            bda,
            tag,
            [w, h],
            depth_bda,
            [depth.width, depth.height],
            if hits { HITS_KEPT } else { SKY_KEPT },
        )?;
        runner.deferrable(|| runner.copy_bda_buffer_to_image(buf, 0, reflected, 0, 1))?;
        Ok(true)
    }

    fn record_reflect(
        &self,
        runner: &crate::runner::ComputeRunner,
        bda: u64,
        tag: u32,
        [w, h]: [u32; 2],
        depth_bda: u64,
        [dw, dh]: [u32; 2],
        kept: f32,
    ) -> Result<(), crate::context::GpuError> {
        let mut p = self.base_params(
            AmbientFallbackMode::Reflect,
            bda,
            depth_bda,
            dw,
            dh,
            w | h << 16,
            0.0,
        );
        p.level *= self.config.specular.room_share;
        p.air_multiple = kept;
        p.carry = self.carry("reflections", self.cells_pre);
        p.flags |= tag << AMBIENT_SRC_FMT_SHIFT;
        runner.ambient_fallback_dispatch(p, [w.div_ceil(8), h.div_ceil(8), 1])
    }

    /// Zero-stall `GpuImage` wrapper for [`Self::record_air_bound`]
    /// supporting 2D or 3D `R32G32B32A32_SFLOAT`, `R16G16B16A16_SFLOAT`, and
    /// `B10G11R11_UFLOAT_PACK32` volumetric air-probe images.
    pub fn record_air_bound_image(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        air: &crate::images::GpuImage,
    ) -> Result<bool, crate::context::GpuError> {
        if matches!(self.config.mode, AmbientMode::Off)
            || !self.kept_once
            || self.config.air_probe_multiple <= 0.0
            || air.width == 0
            || air.height == 0
        {
            return Ok(false);
        }
        let Some((fmt_tag, bpe)) = hdr_surface_format_info(air.format) else {
            return Ok(false);
        };
        let depth_slices = match air.shape {
            crate::images::ImageShape::D3 { depth } => depth.max(1),
            _ => 1,
        };
        let bytes = u64::from(air.width) * u64::from(air.height) * u64::from(depth_slices) * bpe;
        let (buf, bda) = Self::ensure_scratch(runner, &mut self.scratch_src, bytes)?;
        runner.deferrable(|| runner.copy_image_to_bda_buffer(air, buf, 0, 0, 1))?;
        let mut params = self.base_params(
            AmbientFallbackMode::Air,
            bda,
            0,
            air.width,
            air.height,
            depth_slices,
            0.0,
        );
        params.flags |= fmt_tag << AMBIENT_SRC_FMT_SHIFT;
        params.carry = self.carry("the air's bound", self.cells_pre);
        runner.ambient_fallback_dispatch(
            params,
            [air.width.div_ceil(8), air.height.div_ceil(8), depth_slices],
        )?;
        runner.deferrable(|| runner.copy_bda_buffer_to_image(buf, 0, air, 0, 1))?;
        Ok(true)
    }

    /// Frees the persistent GPU BDA buffers.
    pub fn destroy(self, runner: &crate::runner::ComputeRunner) {
        if let Some(b) = self.scratch_src {
            runner.free_bda_buffer(b);
        }
        if let Some(b) = self.scratch_depth {
            runner.free_bda_buffer(b);
        }
        for b in [
            self.scratch_albedo,
            self.scratch_marks,
            self.sky,
            self.store,
            self.cameras,
            self.trace,
            self.open.map(|(b, _)| b),
        ]
        .into_iter()
        .flatten()
        {
            runner.free_bda_buffer(b);
        }
        if let Some(f) = self.field {
            f.destroy(runner);
        }
        runner.free_bda_buffer(self.cells);
        runner.free_bda_buffer(self.points);
    }
}

#[cfg(test)]
mod image_wrapper_tests {
    use super::*;
    use ash::vk;

    #[test]
    fn ambient_fallback_image_wrappers_run_on_hdr_and_r9g9b9e5_images() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            air_probe_multiple: 4.0,
            ..Default::default()
        };
        let mut state = AmbientFallbackState::new(&runner, cfg).expect("alloc ambient buffers");
        let (w, h) = (16u32, 16u32);
        let n = (w * h) as usize;

        let rad_img = runner
            .create_image_2d(
                vk::Format::B10G11R11_UFLOAT_PACK32,
                w,
                h,
                false,
                Default::default(),
            )
            .expect("rad img");
        let depth_img = runner
            // As the scene's depth is held.
            .create_image_2d(
                vk::Format::D32_SFLOAT_S8_UINT,
                w,
                h,
                false,
                Default::default(),
            )
            .expect("depth img");
        // As the texture cache holds the title's 32_UINT image (run G266).
        let (diffuse, ..) = crate::texture::texel_format(20).unwrap();
        assert!(holds_rgb9e5(20) && diffuse_probe_format_supported(diffuse));
        let diff_img = runner
            .create_image_2d(diffuse, w, h, true, Default::default())
            .expect("diff img");
        let air_img = runner
            .create_image_2d(
                vk::Format::R16G16B16A16_SFLOAT,
                w,
                h,
                true,
                Default::default(),
            )
            .expect("air img");

        // Upload modest B10G11R11 radiance (~0.25 each channel: e=13, m=0 -> 0x340).
        let mut rad_buf = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let px11: u32 = 0x340 | (0x340 << 11) | (0x1a0 << 22);
        unsafe { rad_buf.as_mut_slice::<u32>(n).fill(px11) };
        runner
            .copy_bda_buffer_to_image(rad_buf.buffer, 0, &rad_img, 0, 1)
            .unwrap();

        let mut depth_buf = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        unsafe { depth_buf.as_mut_slice::<f32>(n).fill(0.01) };
        runner
            .copy_bda_buffer_to_image(depth_buf.buffer, 0, &depth_img, 0, 1)
            .unwrap();

        let mut diff_buf = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        unsafe { diff_buf.as_mut_slice::<u32>(n).fill(0) };
        runner
            .copy_bda_buffer_to_image(diff_buf.buffer, 0, &diff_img, 0, 1)
            .unwrap();

        // Upload bright R16G16B16A16F air (8.0 = 0x4800).
        let mut air_buf = runner.alloc_bda_buffer((n * 8) as u64).unwrap();
        unsafe { air_buf.as_mut_slice::<u16>(n * 4).fill(0x4800) };
        runner
            .copy_bda_buffer_to_image(air_buf.buffer, 0, &air_img, 0, 1)
            .unwrap();

        assert!(
            state
                .record_radiance_keep_image(&runner, &rad_img, 0.033)
                .unwrap()
        );
        assert!(
            state
                .record_diffuse_resolve_images(&runner, &diff_img, &depth_img, None, 0.033)
                .unwrap()
        );
        assert!(state.record_air_bound_image(&runner, &air_img).unwrap());

        let diff_bytes = runner.read_image(&diff_img, n * 4).unwrap();
        let d0 = u32::from_le_bytes(diff_bytes[0..4].try_into().unwrap());
        assert_ne!(d0, 0, "expected diffuse probe image to be raised from 0");

        // The same light held as RGBA16F, as a 5_9_9_9 store target is.
        let half_img = runner
            .create_image_2d(
                vk::Format::R16G16B16A16_SFLOAT,
                w,
                h,
                true,
                Default::default(),
            )
            .expect("half img");
        let mut half_buf = runner.alloc_bda_buffer((n * 8) as u64).unwrap();
        unsafe { half_buf.as_mut_slice::<u16>(n * 4).fill(0) };
        runner
            .copy_bda_buffer_to_image(half_buf.buffer, 0, &half_img, 0, 1)
            .unwrap();
        assert!(
            state
                .record_diffuse_resolve_images(&runner, &half_img, &depth_img, None, 0.033)
                .unwrap()
        );
        let half = runner.read_image(&half_img, n * 8).unwrap();
        let packed = super::live_fallback_tests::unpack_rgb9e5(d0);
        for (c, want) in packed.iter().enumerate() {
            let at = u16::from_le_bytes([half[2 * c], half[2 * c + 1]]);
            // A positive normal half.
            let got = f32::from_bits((u32::from(at) << 13) + (112 << 23));
            assert!(
                (got - want).abs() <= want * 0.05,
                "channel {c}: {got} as halves, {want} packed"
            );
        }
        runner.free_bda_buffer(half_buf);
        runner.destroy_image(half_img);

        let air_bytes = runner.read_image(&air_img, n * 8).unwrap();
        let r16 = u16::from_le_bytes(air_bytes[0..2].try_into().unwrap());
        assert!(
            r16 < 0x4800,
            "expected R16F air veil to be clamped below 8.0 (0x4800), got {r16:#x}"
        );

        runner.free_bda_buffer(air_buf);
        runner.free_bda_buffer(diff_buf);
        runner.free_bda_buffer(depth_buf);
        runner.free_bda_buffer(rad_buf);
        runner.destroy_image(air_img);
        runner.destroy_image(diff_img);
        runner.destroy_image(depth_img);
        runner.destroy_image(rad_img);
        state.destroy(&runner);
    }
}

#[cfg(test)]
mod live_fallback_tests {
    use super::*;

    pub(super) fn unpack_rgb9e5(v: u32) -> [f32; 3] {
        let scale = 2.0f32.powi(((v >> 27) as i32) - 24);
        [
            ((v & 511) as f32) * scale,
            (((v >> 9) & 511) as f32) * scale,
            (((v >> 18) & 511) as f32) * scale,
        ]
    }

    fn pack_rgb9e5(c: [f32; 3]) -> u32 {
        let top = c[0].max(c[1]).max(c[2]).max(1e-9);
        let mut e = (top.log2().floor() as i32 + 16).clamp(0, 31);
        if top * 2.0f32.powi(24 - e) >= 511.5 && e < 31 {
            e += 1;
        }
        let [r, g, b] = c.map(|v| (v * 2.0f32.powi(24 - e) + 0.5).min(511.0) as u32);
        r | g << 9 | b << 18 | (e as u32) << 27
    }

    #[test]
    fn for_device_auto_enables_on_non_rt_gpu() {
        let non_rt = AmbientConfig::for_device(false);
        // Unless explicitly disabled in the environment, non-RT defaults to Estimate(1.0).
        if env_first("STRATA_AMBIENT", "SCARLETT_AMBIENT").is_none() {
            assert_eq!(non_rt.mode, AmbientMode::Estimate { share: 1.0 });
        }
        let rt = AmbientConfig::for_device(true);
        if env_first("STRATA_AMBIENT", "SCARLETT_AMBIENT").is_none() {
            assert_eq!(rt.mode, AmbientMode::Off);
        }
    }

    #[test]
    fn ambient_fallback_slang_runs_end_to_end_on_gpu() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            air_probe_multiple: 4.0,
            ..Default::default()
        };
        let mut state = AmbientFallbackState::new(&runner, cfg).expect("alloc ambient buffers");

        let (w, h) = (32u32, 18u32);
        let n = (w * h) as usize;
        // Radiance buffer filled with modest indoor light (0.25, 0.2, 0.15).
        let mut rad = runner
            .alloc_bda_buffer((n * 16) as u64)
            .expect("alloc radiance");
        unsafe {
            for px in rad.as_mut_slice::<[f32; 4]>(n) {
                *px = [0.25, 0.20, 0.15, 1.0];
            }
        }
        // Depth buffer at uniform 10m (reversed-Z: near / z = 0.1 / 10 = 0.01).
        let mut depth = runner
            .alloc_bda_buffer((n * 4) as u64)
            .expect("alloc depth");
        unsafe {
            for d in depth.as_mut_slice::<f32>(n) {
                *d = 0.01;
            }
        }
        // Diffuse probe UAV starts completely zero (black non-RT world).
        let mut diffuse = runner
            .alloc_bda_buffer((n * 4) as u64)
            .expect("alloc diffuse");
        unsafe {
            diffuse.as_mut_slice::<u32>(n).fill(0);
        }
        // Volumetric air probe starts blown out (6.6, 4.4, 2.2) — day room veil.
        let mut air = runner.alloc_bda_buffer((n * 16) as u64).expect("alloc air");
        unsafe {
            for px in air.as_mut_slice::<[f32; 4]>(n) {
                *px = [6.6, 4.4, 2.2, 1.0];
            }
        }

        state
            .record_radiance_keep(&runner, rad.bda, w, h, 0.033)
            .expect("keep+mean");
        state
            .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, w, h, 0.033, false, 0)
            .expect("place+gather+raise");
        state
            .record_air_bound(&runner, air.bda, w, h, 1)
            .expect("air bound");

        let diff_out = unsafe { diffuse.as_slice::<u32>(n) };
        let sample = unpack_rgb9e5(diff_out[0]);
        assert!(
            sample.iter().all(|v| v.is_finite()) && sample[0] > 0.05 && sample[0] < 1.0,
            "expected raised ambient irradiance in (0.05, 1.0), got {sample:?}"
        );
        let air_out = unsafe { air.as_slice::<[f32; 4]>(n) }[0];
        let air_luma = 0.2126 * air_out[0] + 0.7152 * air_out[1] + 0.0722 * air_out[2];
        assert!(
            air_luma.is_finite() && air_luma < 1.5,
            "expected air veil clamped below 1.5 luma, got {air_luma} ({air_out:?})"
        );

        runner.free_bda_buffer(air);
        runner.free_bda_buffer(diffuse);
        runner.free_bda_buffer(depth);
        runner.free_bda_buffer(rad);
        state.destroy(&runner);
    }

    /// The light passes over a captured scene (`STRATA_AMBIENT_CAPTURE`: a
    /// folder with its light, depth and colours; `STRATA_AMBIENT_OUT` receives
    /// the light as RGB32F), by each method, against the reference.
    #[test]
    fn a_captured_scene_is_lit() {
        let Ok(dir) = std::env::var("STRATA_AMBIENT_CAPTURE") else {
            return;
        };
        let file = |part: &str| {
            let path = std::fs::read_dir(&dir)
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.to_string_lossy().contains(part))
                .min()
                .unwrap_or_else(|| panic!("no {part}"));
            std::fs::read(path).unwrap()
        };
        let half = |v: u16| {
            let (e, m) = (i32::from(v >> 10 & 31), f32::from(v & 1023));
            let size = match e {
                0 => m * 2f32.powi(-24),
                31 => 0.0,
                _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
            };
            if v >> 15 != 0 { -size } else { size }
        };
        let runner = crate::runner::ComputeRunner::new().unwrap();
        let (w, h) = (1280u32, 720u32);
        let n = (w * h) as usize;
        let card = |bytes: &[u8]| {
            runner
                .alloc_vram_bda_buffer(bytes.len() as u64, bytes)
                .unwrap()
        };
        let light16 = file("R16G16B16A16_SFLOAT-1280x720");
        let mut seen = Vec::with_capacity(n * 16);
        for c in light16[..n * 8].chunks_exact(2) {
            let v = half(u16::from_le_bytes([c[0], c[1]]));
            seen.extend_from_slice(&v.to_le_bytes());
        }
        let seen = card(&seen);
        // Depth and stencil side by side, a dword each.
        let both = file("D32_SFLOAT_S8_UINT-1280x720");
        let (mut depth, mut marks) = (Vec::new(), Vec::new());
        for p in both.chunks_exact(8) {
            depth.extend_from_slice(&p[..4]);
            marks.push(p[4]);
        }
        let (depth, marks) = (card(&depth), card(&marks));
        let albedo = card(&file("R8G8B8A8_SRGB-1280x720")[..n * 4]);
        let mut truth: Vec<[f32; 3]> = Vec::new();
        // (`STRATA_AMBIENT_ONLY`: some of them, by name.)
        let only = std::env::var("STRATA_AMBIENT_ONLY").ok();
        for (name, method) in LightMethod::ALL.into_iter().rev() {
            if method != LightMethod::Reference
                && only
                    .as_ref()
                    .is_some_and(|o| !o.split(',').any(|m| m == name))
            {
                continue;
            }
            let cfg = AmbientConfig {
                mode: AmbientMode::Estimate { share: 1.0 },
                method,
                ..Default::default()
            };
            let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
            state.marks_bda = marks.bda;
            let mut light = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            let mut best = f64::MAX;
            let slow = method == LightMethod::Reference;
            // Compared after as many pictures each (what the room remembers
            // grows with them), and timed after that.
            const COMPARED: usize = 3;
            let mut lit = Vec::new();
            for turn in 0..if slow { COMPARED } else { COMPARED + 4 } {
                // SAFETY: mapped; no GPU work is left when it is written.
                unsafe { light.as_mut_slice::<u32>(n).fill(0) };
                state
                    .record_radiance_keep(&runner, seen.bda, w, h, 0.2)
                    .unwrap();
                runner.flush_batch().unwrap();
                // One batch, as the title's work is sent.
                runner.open_persistent_batch();
                let at = std::time::Instant::now();
                let times = if turn < COMPARED { 1 } else { 16 };
                for _ in 0..times {
                    state
                        .record_diffuse_resolve(
                            &runner, light.bda, depth.bda, w, h, 0.2, false, albedo.bda,
                        )
                        .unwrap();
                }
                runner.flush_batch().unwrap();
                if turn + 1 == COMPARED {
                    // SAFETY: as above.
                    lit = unsafe { light.as_slice::<u32>(n) }.to_vec();
                }
                if turn >= COMPARED || slow {
                    best = best.min(at.elapsed().as_secs_f64() * 1e3 / f64::from(times));
                }
            }
            let lit: Vec<[f32; 3]> = lit.iter().map(|&v| unpack_rgb9e5(v)).collect();
            if truth.is_empty() {
                truth.clone_from(&lit);
            }
            // Off by how much of what is right there, over the picture: the
            // mean, and what one place in twenty is off by at least; how much
            // brighter all of it is.
            let luma = |c: &[f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            let mean = truth.iter().map(luma).sum::<f32>() / n as f32;
            let mut off: Vec<f32> = lit
                .iter()
                .zip(&truth)
                .map(|(a, b)| (luma(a) - luma(b)).abs() / (luma(b) + 0.1 * mean))
                .collect();
            off.sort_unstable_by(f32::total_cmp);
            println!(
                "light {name}: {best:.2} ms, off by {:.1}% (one in twenty by {:.0}%), {:.3} as bright, {}",
                100.0 * off.iter().sum::<f32>() / n as f32,
                100.0 * off[n * 19 / 20],
                lit.iter().map(luma).sum::<f32>() / n as f32 / mean,
                state.measured(&runner)
            );
            if let Ok(to) = std::env::var("STRATA_AMBIENT_OUT") {
                let out: Vec<u8> = lit.iter().flatten().flat_map(|c| c.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&to).join(format!("{name}.bin")), out).unwrap();
            }
            runner.free_bda_buffer(light);
            state.destroy(&runner);
        }
        for b in [seen, depth, marks, albedo] {
            runner.free_bda_buffer(b);
        }
    }

    /// A dim street of pale walls whose picture holds the stand-in's own
    /// light a frame late, as the title's does: the light settles near what
    /// the lamps send out, and stays dark without them.
    #[test]
    fn the_light_around_does_not_feed_on_itself() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320u32, 180u32);
        let n = (w * h) as usize;
        const SENDS_BACK: f32 = 0.8;
        for lamps in [0.002f32, 0.0] {
            let cfg = AmbientConfig {
                mode: AmbientMode::Estimate { share: 1.0 },
                ..Default::default()
            };
            let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
            state.floor_level = ambient_floor(None);
            let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
            let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            // SAFETY: mapped buffers of these sizes; every dispatch below is
            // waited for before they are touched again.
            unsafe {
                depth.as_mut_slice::<f32>(n).fill(0.01);
                rad.as_mut_slice::<[f32; 4]>(n)
                    .fill([lamps, lamps, lamps, 1.0]);
            }
            let mut light = 0.0;
            for _ in 0..60 {
                // SAFETY: as above.
                unsafe { diffuse.as_mut_slice::<u32>(n).fill(0) };
                state
                    .record_radiance_keep(&runner, rad.bda, w, h, 0.4)
                    .unwrap();
                state
                    .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, w, h, 0.4, false, 0)
                    .unwrap();
                runner.flush_batch().unwrap();
                // SAFETY: as above.
                let around = unsafe { diffuse.as_slice::<u32>(n) };
                // SAFETY: as above.
                let seen = unsafe { rad.as_mut_slice::<[f32; 4]>(n) };
                for (px, l) in seen.iter_mut().zip(around) {
                    let l = unpack_rgb9e5(*l);
                    *px = [0, 1, 2]
                        .map(|c| lamps + SENDS_BACK * l[c])
                        .iter()
                        .copied()
                        .chain([1.0])
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap();
                }
                light = unpack_rgb9e5(around[n / 2 + w as usize / 2])[1];
            }
            assert!(
                light >= lamps * 0.8 && light <= lamps * 2.5,
                "{light} around lamps of {lamps}"
            );
            runner.free_bda_buffer(diffuse);
            runner.free_bda_buffer(depth);
            runner.free_bda_buffer(rad);
            state.destroy(&runner);
        }
    }

    /// A steady lamp-lit room whose title changes its pre-exposure fivefold and
    /// back: the light, taken back to radiance, does not move. Not said to the
    /// stand-in, it does.
    #[test]
    fn a_pre_exposure_jump_leaves_the_light_in_radiance_alone() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320u32, 180u32);
        let n = (w * h) as usize;
        const SENDS_BACK: f32 = 0.8;
        const LAMPS: f32 = 0.02;
        const UP: usize = 40;
        const DOWN: usize = 50;
        let worst = |told: bool| {
            let cfg = AmbientConfig {
                mode: AmbientMode::Estimate { share: 1.0 },
                ..Default::default()
            };
            let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
            state.floor_level = ambient_floor(None);
            let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
            let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            // SAFETY: mapped buffers of these sizes; every dispatch below is
            // waited for before they are touched again.
            unsafe {
                depth.as_mut_slice::<f32>(n).fill(0.01);
                rad.as_mut_slice::<[f32; 4]>(n)
                    .fill([LAMPS, LAMPS, LAMPS, 1.0]);
            }
            let pre = |f: usize| if (UP..DOWN).contains(&f) { 5.0f32 } else { 1.0 };
            let mid = n / 2 + w as usize / 2;
            let (mut steady, mut worst) = (0.0f32, 0.0f32);
            for f in 0..60usize {
                // SAFETY: as above.
                unsafe { diffuse.as_mut_slice::<u32>(n).fill(0) };
                // The kept radiance is the picture before, in its values.
                state.set_pre_exposure(told.then(|| pre(f.saturating_sub(1))));
                state
                    .record_radiance_keep(&runner, rad.bda, w, h, 0.4)
                    .unwrap();
                state.set_pre_exposure(told.then(|| pre(f)));
                state
                    .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, w, h, 0.4, false, 0)
                    .unwrap();
                runner.flush_batch().unwrap();
                // SAFETY: as above.
                let around = unsafe { diffuse.as_slice::<u32>(n) };
                let light = unpack_rgb9e5(around[mid])[1] / pre(f);
                if f == UP - 1 {
                    steady = light;
                } else if f >= UP {
                    worst = worst.max((light / steady - 1.0).abs());
                }
                // SAFETY: as above.
                let seen = unsafe { rad.as_mut_slice::<[f32; 4]>(n) };
                for (px, l) in seen.iter_mut().zip(around) {
                    let l = unpack_rgb9e5(*l);
                    let c = [0, 1, 2].map(|c| LAMPS * pre(f) + SENDS_BACK * l[c]);
                    *px = [c[0], c[1], c[2], 1.0];
                }
            }
            assert!(steady > 0.0, "no light");
            runner.free_bda_buffer(diffuse);
            runner.free_bda_buffer(depth);
            runner.free_bda_buffer(rad);
            state.destroy(&runner);
            worst
        };
        let (told, untold) = (worst(true), worst(false));
        assert!(told < 0.05, "moved by {told} with the pre-exposure said");
        assert!(untold > 0.5, "moved by only {untold} without it");
    }

    #[test]
    fn only_a_usable_ratio_carries_light() {
        assert_eq!(carry_ratio(Some(0.5), Some(0.1)), 5.0);
        assert_eq!(carry_ratio(None, Some(0.1)), 1.0);
        assert_eq!(carry_ratio(Some(0.5), Some(0.0)), 1.0);
        assert_eq!(carry_ratio(Some(f32::NAN), Some(0.5)), 1.0);
        assert_eq!(carry_ratio(Some(8192.0), Some(1.0)), 1.0);
    }

    /// A lamp-lit room of red walls whose resolve history hands the light
    /// back the next frame as the title's own: the light neither climbs nor
    /// keeps turning redder (run G294).
    #[test]
    fn the_light_of_a_coloured_room_holds_its_colour() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320u32, 180u32);
        let n = (w * h) as usize;
        const SENDS_BACK: [f32; 3] = [0.75, 0.3, 0.15];
        const LAMPS: f32 = 0.02;
        const HISTORY: f32 = 0.95;
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            ..Default::default()
        };
        let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
        state.floor_level = ambient_floor(None);
        let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
        let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let lit = SENDS_BACK.map(|a| a * LAMPS);
        // SAFETY: mapped buffers of these sizes; every dispatch below is
        // waited for before they are touched again.
        unsafe {
            depth.as_mut_slice::<f32>(n).fill(0.01);
            rad.as_mut_slice::<[f32; 4]>(n)
                .fill([lit[0], lit[1], lit[2], 1.0]);
            diffuse.as_mut_slice::<u32>(n).fill(0);
        }
        let mid = n / 2 + w as usize / 2;
        let mut light = [0.0f32; 3];
        let mut earlier = [0.0f32; 3];
        for round in 0..80 {
            state
                .record_radiance_keep(&runner, rad.bda, w, h, 0.4)
                .unwrap();
            state
                .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, w, h, 0.4, false, 0)
                .unwrap();
            runner.flush_batch().unwrap();
            // SAFETY: as above.
            let around = unsafe { diffuse.as_mut_slice::<u32>(n) };
            // SAFETY: as above.
            let seen = unsafe { rad.as_mut_slice::<[f32; 4]>(n) };
            for (px, l) in seen.iter_mut().zip(around.iter_mut()) {
                let v = unpack_rgb9e5(*l);
                *px = [
                    SENDS_BACK[0] * (LAMPS + v[0]),
                    SENDS_BACK[1] * (LAMPS + v[1]),
                    SENDS_BACK[2] * (LAMPS + v[2]),
                    1.0,
                ];
                // The history of the next frame.
                *l = pack_rgb9e5(v.map(|x| x * HISTORY));
            }
            light = unpack_rgb9e5(around[mid]).map(|x| x / HISTORY);
            if round == 40 {
                earlier = light;
            }
        }
        // Without the history's light taken off: red about 0.056, 16 times blue.
        assert!(light[0] > 0.01 && light[0] < 0.03, "{light:?}");
        assert!(light[2] > 0.0 && light[0] <= 4.3 * light[2], "{light:?}");
        for (now, then) in light.iter().zip(earlier) {
            assert!(
                (now - then).abs() <= 0.05 * now,
                "{light:?} after {earlier:?}"
            );
        }
        runner.free_bda_buffer(diffuse);
        runner.free_bda_buffer(depth);
        runner.free_bda_buffer(rad);
        state.destroy(&runner);
    }

    /// Walls of a known colour under one lamp: the light around settles at what
    /// every bounce adds up to, in each channel, and holds.
    #[test]
    fn known_colours_give_every_bounce_and_no_more() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320u32, 180u32);
        let n = (w * h) as usize;
        const LAMPS: f32 = 0.02;
        const TITLE_SHARE: f32 = 0.75;
        // sRGB bytes: a warm wall.
        let bytes = [190u8, 160, 130];
        let colour = bytes.map(|b| ((f32::from(b) / 255.0 + 0.055) / 1.055).powf(2.4));
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            ..Default::default()
        };
        let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
        state.floor_level = ambient_floor(None);
        let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
        let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let mut albedo = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        // SAFETY: mapped buffers of these sizes; every dispatch below is
        // waited for before they are touched again.
        unsafe {
            depth.as_mut_slice::<f32>(n).fill(0.01);
            albedo
                .as_mut_slice::<u32>(n)
                .fill(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 255]));
            rad.as_mut_slice::<[f32; 4]>(n).fill([
                colour[0] * LAMPS,
                colour[1] * LAMPS,
                colour[2] * LAMPS,
                1.0,
            ]);
        }
        let mut light = [0.0f32; 3];
        for _ in 0..40 {
            // SAFETY: as above.
            unsafe { diffuse.as_mut_slice::<u32>(n).fill(0) };
            state
                .record_radiance_keep(&runner, rad.bda, w, h, 0.4)
                .unwrap();
            state
                .record_diffuse_resolve(
                    &runner,
                    diffuse.bda,
                    depth.bda,
                    w,
                    h,
                    0.4,
                    false,
                    albedo.bda,
                )
                .unwrap();
            runner.flush_batch().unwrap();
            // SAFETY: as above.
            let around = unsafe { diffuse.as_slice::<u32>(n) };
            // SAFETY: as above.
            let seen = unsafe { rad.as_mut_slice::<[f32; 4]>(n) };
            for (px, l) in seen.iter_mut().zip(around) {
                let l = unpack_rgb9e5(*l);
                let v = [0, 1, 2].map(|c| colour[c] * (LAMPS + TITLE_SHARE * l[c]));
                *px = [v[0], v[1], v[2], 1.0];
            }
            light = unpack_rgb9e5(around[n / 2 + w as usize / 2]);
        }
        for ch in 0..3 {
            let want = colour[ch] * LAMPS / (1.0 - colour[ch]) / TITLE_SHARE;
            assert!(
                (light[ch] / want - 1.0).abs() < 0.08,
                "channel {ch}: {} for {want}",
                light[ch]
            );
        }
        for b in [albedo, diffuse, depth, rad] {
            runner.free_bda_buffer(b);
        }
        state.destroy(&runner);
    }

    /// A room beside a dark yard, one wall lit: with the title's mark the
    /// room's own mean is told apart, and the corner far from the wall gets
    /// at least half of it.
    #[test]
    fn a_marked_room_lights_its_own_corners() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320usize, 180usize);
        let n = w * h;
        let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
        let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let mut marks = runner.alloc_bda_buffer(n as u64).unwrap();
        let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        // The left half is the yard at 30 m, unlit; the right one the room at
        // 3 m, lit at its right edge.
        // SAFETY: mapped; the GPU has nothing to do with them yet.
        unsafe {
            for i in 0..n {
                let x = i % w;
                depth.as_mut_slice::<f32>(n)[i] = 0.1 / if x < w / 2 { 30.0 } else { 3.0 };
                marks.as_mut_slice::<u8>(n)[i] = if x < w / 2 { 5 } else { 8 | 1 };
                let l = if x >= w - w / 16 { 1.0 } else { 0.0 };
                rad.as_mut_slice::<[f32; 4]>(n)[i] = [l, l, l, 1.0];
            }
        }
        let mut run = |marked: bool| {
            let cfg = AmbientConfig {
                mode: AmbientMode::Estimate { share: 1.0 },
                crease: CreaseShade {
                    strength: 0.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
            state.floor_level = ambient_floor(None);
            state.marks_bda = if marked { marks.bda } else { 0 };
            for _ in 0..12 {
                // SAFETY: as above; every dispatch is waited for below.
                unsafe { diffuse.as_mut_slice::<u32>(n).fill(0) };
                state
                    .record_radiance_keep(&runner, rad.bda, w as u32, h as u32, 0.4)
                    .unwrap();
                state
                    .record_diffuse_resolve(
                        &runner,
                        diffuse.bda,
                        depth.bda,
                        w as u32,
                        h as u32,
                        0.4,
                        false,
                        0,
                    )
                    .unwrap();
                runner.flush_batch().unwrap();
            }
            // SAFETY: as above.
            let light = unsafe { diffuse.as_slice::<u32>(n) };
            let at = |x: usize| unpack_rgb9e5(light[h / 2 * w + x])[1];
            let got = (state.room_now(), at(w / 2 + 12), at(20));
            state.destroy(&runner);
            got
        };
        let (none, corner_was, yard_was) = run(false);
        let (room, corner, yard) = run(true);
        assert_eq!(none, [0.0; 4]);
        assert!((room[3] - 0.5).abs() < 0.02, "{room:?}");
        // An eighth of the room is lit.
        assert!((room[1] - 0.125).abs() < 0.02, "{room:?}");
        // (The light is stored in nine bits.)
        assert!(corner >= 0.499 * room[1], "{corner} of {room:?}");
        assert!(corner > corner_was, "{corner} after {corner_was}");
        assert!((yard / yard_was - 1.0).abs() < 0.02, "{yard}, {yard_was}");
        for b in [diffuse, marks, depth, rad] {
            runner.free_bda_buffer(b);
        }
    }

    /// Run G297: shade by day was black. Under an open sky the ground is lit by
    /// it; a patch of it in a window lights a room less than it fills.
    #[test]
    fn the_sky_lights_the_ground_outdoors_and_less_a_room_with_a_window() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320usize, 180usize);
        let n = w * h;
        // The sky fills `cols` cells of `rows` rows, in the middle of the top,
        // over a dark floor.
        let lit_by = |cols: usize, rows: usize| {
            let cfg = AmbientConfig {
                mode: AmbientMode::Estimate { share: 1.0 },
                ..Default::default()
            };
            let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
            state.floor_level = ambient_floor(None);
            let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
            let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            // SAFETY: mapped; the GPU has nothing to do with them yet.
            unsafe {
                rad.as_mut_slice::<[f32; 4]>(n).fill([0.0, 0.0, 0.0, 1.0]);
                // The floor 1.6 m under the eye, up to a wall 6 m off.
                for (i, d) in depth.as_mut_slice::<f32>(n).iter_mut().enumerate() {
                    let down = ((i / w) as f32 + 0.5) / h as f32 * 2.0 - 1.0;
                    let floor = 1.6 / (0.45 * down).max(1e-3);
                    *d = 0.1 / floor.min(6.0);
                }
                for y in 0..rows * 5 {
                    for x in (32 - cols / 2) * 5..(32 + cols / 2) * 5 {
                        depth.as_mut_slice::<f32>(n)[y * w + x] = 0.0;
                        rad.as_mut_slice::<[f32; 4]>(n)[y * w + x] = [1.0; 4];
                    }
                }
            }
            for _ in 0..12 {
                // SAFETY: as above; every dispatch is waited for below.
                unsafe { diffuse.as_mut_slice::<u32>(n).fill(0) };
                state
                    .record_radiance_keep(&runner, rad.bda, w as u32, h as u32, 0.4)
                    .unwrap();
                state
                    .record_diffuse_resolve(
                        &runner,
                        diffuse.bda,
                        depth.bda,
                        w as u32,
                        h as u32,
                        0.4,
                        false,
                        0,
                    )
                    .unwrap();
                runner.flush_batch().unwrap();
            }
            // SAFETY: as above.
            let light =
                unpack_rgb9e5(unsafe { diffuse.as_slice::<u32>(n) }[(h - 20) * w + w / 2])[1];
            for b in [diffuse, depth, rad] {
                runner.free_bda_buffer(b);
            }
            state.destroy(&runner);
            light
        };
        let outdoors = lit_by(64, 18);
        assert!((0.25..1.2).contains(&outdoors), "{outdoors} under the sky");
        // 3% of the picture.
        let share = (12 * 6) as f32 / (64 * 36) as f32;
        let room = lit_by(12, 6);
        assert!(room > 0.1 * share, "{room} from a window");
        assert!(room < share, "{room} from a window that fills {share}");
    }

    /// Run G296: a corridor under lit tubes stayed dark. A small bright lamp
    /// lights a room as a wide dim one that sends as much.
    #[test]
    fn a_small_bright_lamp_lights_as_much_as_a_wide_dim_one() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320usize, 180usize);
        let n = w * h;
        // Five by five pixels a cell; the lamp fills `pixels` of each of 40.
        let lit_by = |bright: f32, pixels: usize| {
            let cfg = AmbientConfig {
                mode: AmbientMode::Estimate { share: 1.0 },
                ..Default::default()
            };
            let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
            state.floor_level = ambient_floor(None);
            let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
            let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            // SAFETY: mapped; the GPU has nothing to do with them yet.
            unsafe {
                depth.as_mut_slice::<f32>(n).fill(0.05);
                let seen = rad.as_mut_slice::<[f32; 4]>(n);
                seen.fill([0.0, 0.0, 0.0, 1.0]);
                for cell in 0..40 {
                    for i in 0..pixels {
                        let (x, y) = (60 + cell * 5 + i % 5, 20 + i / 5);
                        seen[y * w + x] = [bright, bright, bright, 1.0];
                    }
                }
            }
            for _ in 0..3 {
                // SAFETY: as above; every dispatch is waited for below.
                unsafe { diffuse.as_mut_slice::<u32>(n).fill(0) };
                state
                    .record_radiance_keep(&runner, rad.bda, w as u32, h as u32, 0.4)
                    .unwrap();
                state
                    .record_diffuse_resolve(
                        &runner,
                        diffuse.bda,
                        depth.bda,
                        w as u32,
                        h as u32,
                        0.4,
                        false,
                        0,
                    )
                    .unwrap();
                runner.flush_batch().unwrap();
            }
            // SAFETY: as above.
            let light = unpack_rgb9e5(unsafe { diffuse.as_slice::<u32>(n) }[n / 2 + w / 2])[1];
            let lamps = state.returned_now()[3] - 1.0;
            for b in [diffuse, depth, rad] {
                runner.free_bda_buffer(b);
            }
            state.destroy(&runner);
            (light, lamps)
        };
        let (dim, none) = lit_by(10.0, 20);
        let (bright, lamps) = lit_by(200.0, 1);
        assert!(dim > 1e-3 && none.abs() < 1e-5, "{dim} {none}");
        assert!((bright / dim - 1.0).abs() < 0.03, "{bright} for {dim}");
        assert!(lamps > 0.05, "{lamps} said of the lamps");
    }

    /// A bright strip high on the back wall, and a screen before that wall. The
    /// floor at the foot of the screen does not see the strip; open floor as
    /// far from it does.
    #[test]
    fn a_screen_keeps_the_lamp_from_the_floor_before_it() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (640usize, 360usize);
        let n = w * h;
        // As `seen_point`: the picture's height spans 0.8 at a depth of one.
        let across = 0.8 / h as f32;
        let ray = |x: usize, y: usize| {
            (
                (x as f32 + 0.5 - w as f32 * 0.5) * across,
                (h as f32 * 0.5 - y as f32 - 0.5) * across,
            )
        };
        let light = |near: bool, screen: bool| {
            let mut cfg = AmbientConfig {
                mode: AmbientMode::Estimate { share: 1.0 },
                ..Default::default()
            };
            if !near {
                // The one method that can leave the look out.
                cfg.method = LightMethod::VisibilityBitmask;
            }
            let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
            state.near = near;
            state.tan_y = 0.4;
            let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
            let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            // SAFETY: mapped; the GPU has nothing to do with them yet.
            unsafe {
                let d = depth.as_mut_slice::<f32>(n);
                let seen = rad.as_mut_slice::<[f32; 4]>(n);
                for y in 0..h {
                    for x in 0..w {
                        let (_, up) = ray(x, y);
                        // Floor a metre down, wall at 6 m, screen at 4 m up to
                        // eye level.
                        let floor = if up < 0.0 { -1.0 / up } else { f32::MAX };
                        let mut z = floor.min(6.0);
                        if screen && up < 0.0 {
                            z = z.min(4.0);
                        }
                        d[y * w + x] = 0.1 / z;
                        let lamp = z == 6.0 && (1.2..1.8).contains(&(up * 6.0));
                        let v = if lamp { 20.0 } else { 0.05 };
                        seen[y * w + x] = [v, v, v, 1.0];
                    }
                }
            }
            for _ in 0..2 {
                // SAFETY: as above; every dispatch is waited for below.
                unsafe { diffuse.as_mut_slice::<u32>(n).fill(0) };
                let (w, h) = (w as u32, h as u32);
                state
                    .record_radiance_keep(&runner, rad.bda, w, h, 0.4)
                    .unwrap();
                state
                    .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, w, h, 0.2, false, 0)
                    .unwrap();
                runner.flush_batch().unwrap();
            }
            // The floor 3.8 m away.
            let y = h / 2 + (1.0 / 3.8 / across) as usize;
            // SAFETY: as above.
            let lit = unpack_rgb9e5(unsafe { diffuse.as_slice::<u32>(n) }[y * w + w / 2])[1];
            for b in [diffuse, depth, rad] {
                runner.free_bda_buffer(b);
            }
            state.destroy(&runner);
            lit
        };
        // The half that looks away from the wall is not in the picture and
        // stays lit by the estimate, so the screen cannot hide everything.
        let kept = |near| light(near, true) / light(near, false);
        let (now, before) = (kept(true), kept(false));
        assert!(
            now < 0.7 && 1.0 - now > 1.5 * (1.0 - before),
            "{now}, {before} before"
        );
    }

    /// Standard light: a floor is darker where a wall stands on it, and an open
    /// floor and the wall's middle hide nothing from themselves.
    #[test]
    fn standard_light_is_darker_in_a_corner_only() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (640usize, 360usize);
        let n = w * h;
        let across = 0.8 / h as f32;
        let up = |y: usize| (h as f32 * 0.5 - y as f32 - 0.5) * across;
        let light = |strength: f32| {
            let cfg = AmbientConfig {
                mode: AmbientMode::Estimate { share: 1.0 },
                method: LightMethod::Standard,
                crease: CreaseShade {
                    strength,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
            state.tan_y = 0.4;
            let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
            let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
            // SAFETY: mapped; the GPU has nothing to do with them yet.
            unsafe {
                rad.as_mut_slice::<[f32; 4]>(n).fill([1.0; 4]);
                diffuse.as_mut_slice::<u32>(n).fill(0);
                // A floor a metre down, a wall at 6 m.
                for (at, d) in depth.as_mut_slice::<f32>(n).iter_mut().enumerate() {
                    let up = up(at / w);
                    *d = 0.1 / if up < -1.0 / 6.0 { -1.0 / up } else { 6.0 };
                }
            }
            let (pw, ph) = (w as u32, h as u32);
            state
                .record_radiance_keep(&runner, rad.bda, pw, ph, 0.4)
                .unwrap();
            state
                .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, pw, ph, 0.2, false, 0)
                .unwrap();
            runner.flush_batch().unwrap();
            // SAFETY: as above, and all work is done.
            let lit = unsafe { diffuse.as_slice::<u32>(n) };
            let row = |down: f32| h / 2 + (down / across) as usize;
            let got = [1.0 / 5.8, 1.0 / 3.5, -0.2].map(|down| {
                let y = row(down);
                unpack_rgb9e5(lit[y * w + w / 2])[1]
            });
            for b in [diffuse, depth, rad] {
                runner.free_bda_buffer(b);
            }
            state.destroy(&runner);
            got
        };
        let (with, without) = (light(1.0), light(0.0));
        let [corner, floor, wall] = std::array::from_fn(|k| with[k] / without[k]);
        assert!(corner < 0.93, "corner {corner}");
        assert!(floor > 0.96 && wall > 0.96, "floor {floor}, wall {wall}");
    }

    fn looking(ahead: f32, x: f32) -> Camera {
        // Right-handed about z, as the title's.
        Camera {
            at: [x, 0.0, 1.0, 0.45],
            right: [0.0, -ahead, 0.0, 0.8],
            up: [0.0, 0.0, 1.0, 0.0],
            ahead: [ahead, 0.0, 0.0, 0.0],
            near: 0.15,
        }
    }

    /// The light on a wall three metres before `then` once the picture was cut
    /// from `first`, which showed a sunlit wall three metres off.
    fn light_after_a_cut(
        runner: &crate::runner::ComputeRunner,
        first: Camera,
        then: Camera,
        known: bool,
    ) -> f32 {
        let (w, h) = (320u32, 180u32);
        let n = (w * h) as usize;
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            ..Default::default()
        };
        let mut state = AmbientFallbackState::new(runner, cfg).unwrap();
        state.floor_level = ambient_floor(None);
        let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
        let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        // SAFETY: mapped; the GPU has nothing to do with it yet.
        unsafe { depth.as_mut_slice::<f32>(n).fill(0.05) };
        let mut light = 0.0;
        for frame in 0..24 {
            // The picture kept is the one before.
            let sun = if frame <= 6 { 1.0f32 } else { 0.0 };
            // SAFETY: mapped; every dispatch is waited for below.
            unsafe {
                rad.as_mut_slice::<[f32; 4]>(n).fill([sun, sun, sun, 1.0]);
                diffuse.as_mut_slice::<u32>(n).fill(0);
            }
            state
                .record_radiance_keep(runner, rad.bda, w, h, 0.4)
                .unwrap();
            let camera = if frame < 6 { first } else { then };
            state.set_camera(known.then_some(camera));
            state.near_plane = 0.15;
            state.tan_y = 0.45;
            state
                .record_diffuse_resolve(runner, diffuse.bda, depth.bda, w, h, 0.4, false, 0)
                .unwrap();
            runner.flush_batch().unwrap();
            // SAFETY: as above.
            light = unpack_rgb9e5(unsafe { diffuse.as_slice::<u32>(n) }[n / 2 + w as usize / 2])[1];
        }
        for b in [diffuse, depth, rad] {
            runner.free_bda_buffer(b);
        }
        state.destroy(runner);
        light
    }

    /// Run G295's cafe: a sunlit wall lit the room only while it was on screen.
    #[test]
    fn a_wall_goes_on_lighting_the_room_when_the_camera_turns_from_it() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (east, west) = (looking(1.0, 0.0), looking(-1.0, 0.0));
        let kept = light_after_a_cut(&runner, east, west, true);
        let lost = light_after_a_cut(&runner, east, west, false);
        assert!(lost < 1e-3, "{lost} with nothing lit in view and no store");
        assert!((0.05..1.0).contains(&kept), "{kept} from the wall behind");
        // From the other side of the lit wall, its lit face cannot be seen.
        let beyond = light_after_a_cut(&runner, east, looking(1.0, 3.5), true);
        assert!(
            beyond < 0.02 * kept,
            "{beyond} through the wall, {kept} before it"
        );
        // Back at the wall, now dark: what was held of it goes.
        let dark = light_after_a_cut(&runner, east, east, true);
        assert!(dark < 1e-3, "{dark} from a wall seen dark");
    }

    /// Run G296: a room went dark in two minutes before a camera that stood.
    #[test]
    fn time_passes_for_the_store_only_while_the_camera_moves() {
        let a = looking(1.0, 0.0);
        assert!(!a.moved_from(&a, 0.03));
        assert!(!looking(1.0, 0.002).moved_from(&a, 0.03), "it sways");
        assert!(looking(1.0, 0.05).moved_from(&a, 0.03), "it walks");
        assert!(looking(-1.0, 0.0).moved_from(&a, 0.03), "it turns");
    }

    /// The record of run G295's cafe, as captured.
    #[test]
    fn the_titles_camera_record_is_read() {
        let mut r = [0.0f32; CAMERA_RECORD / 4];
        r[..12].copy_from_slice(&[
            -0.827628, 0.061356, 0.557913, 0.0, 0.561177, 0.109193, 0.820462, 0.0, -0.0105801,
            0.992125, -0.124803, 0.0,
        ]);
        r[16] = 1.64063;
        r[21] = 2.91667;
        (r[26], r[27], r[30]) = (1.50002e-05, -1.0, 0.150002);
        r[32..44].copy_from_slice(&[
            -0.827628, 0.561177, -0.0105801, 0.0, 0.061356, 0.109193, 0.992125, 0.0, 0.557913,
            0.820462, -0.124803, 0.0,
        ]);
        r[48..52].copy_from_slice(&[1292.24, -400.583, -2.36299, 1.0]);
        let c = Camera::from_record(&r).expect("a camera");
        assert_eq!(c.at[..3], [1292.24, -400.583, -2.36299]);
        assert_eq!(c.ahead[..3], [-0.557913, -0.820462, 0.124803]);
        assert!((c.at[3] - 0.342857).abs() < 1e-4 && (c.right[3] / c.at[3] - 1.7778).abs() < 1e-3);
        r[27] = 0.0;
        assert!(Camera::from_record(&r).is_none(), "not in perspective");
        assert!(Camera::from_record(&[0.0; CAMERA_RECORD / 4]).is_none());
    }

    /// A night street whose reflection rays took a day's sky: the reflection
    /// comes down to the light around, and the sky's own texels stay.
    #[test]
    fn reflections_take_the_light_around() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320u32, 180u32);
        let n = (w * h) as usize;
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            specular: SpecularStandInConfig {
                enabled: true,
                room_share: 0.6,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
        let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
        let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let mut seen = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        // SAFETY: mapped buffers of these sizes, read after the flush.
        unsafe {
            rad.as_mut_slice::<[f32; 4]>(n)
                .fill([0.02, 0.02, 0.02, 1.0]);
            let d = depth.as_mut_slice::<f32>(n);
            d.fill(0.01);
            d[..n / 2].fill(0.0);
            seen.as_mut_slice::<[f32; 4]>(n / 4)
                .fill([10.0, 15.0, 30.0, 0.5]);
        }
        state
            .record_radiance_keep(&runner, rad.bda, w, h, 0.1)
            .unwrap();
        state
            .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, w, h, 0.1, false, 0)
            .unwrap();
        state
            .record_reflect(
                &runner,
                seen.bda,
                0,
                [w / 2, h / 2],
                depth.bda,
                [w, h],
                SKY_KEPT,
            )
            .unwrap();
        runner.flush_batch().unwrap();
        // SAFETY: as above.
        let out = unsafe { seen.as_slice::<[f32; 4]>(n / 4) };
        assert_eq!(out[0], [10.0, 15.0, 30.0, 0.5]);
        let low = out[n / 4 - (w / 4) as usize];
        assert!(low[1] > 0.004 && low[1] < 0.05, "{low:?}");
        assert_eq!(low[3], 0.5);

        // Run G308's toilet: hits on screen. One that found nothing takes the
        // light around, a dim and a bright one keep their bits.
        let row = n / 4 - (w / 2) as usize;
        let hits = [
            [0.0, 0.0, 0.0, 0.5],
            [0.1 * low[1]; 4],
            [3.0, 2.0, 1.0, 0.5],
        ];
        // SAFETY: as above; the passes before are done.
        unsafe { seen.as_mut_slice::<[f32; 4]>(n / 4)[row + 8..][..3].copy_from_slice(&hits) };
        state
            .record_reflect(
                &runner,
                seen.bda,
                0,
                [w / 2, h / 2],
                depth.bda,
                [w, h],
                HITS_KEPT,
            )
            .unwrap();
        runner.flush_batch().unwrap();
        // SAFETY: as above.
        let out = unsafe { &seen.as_slice::<[f32; 4]>(n / 4)[row + 8..][..3] };
        assert!(out[0][1] > 0.004 && out[0][1] < 0.05, "{out:?}");
        assert_eq!(out[1..], hits[1..]);
        for b in [rad, depth, diffuse, seen] {
            runner.free_bda_buffer(b);
        }
        state.destroy(&runner);
    }

    /// A dark floor before a wall that glows low down: what a rough floor
    /// reflects comes from there, so it is brighter than what falls on it from all
    /// around.
    #[test]
    fn a_rough_floor_reflects_the_wall_it_faces_the_eye_with() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320u32, 180u32);
        let n = (w * h) as usize;
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            specular: SpecularStandInConfig {
                enabled: true,
                room_share: 1.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
        let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
        let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let [mut diffuse, mut rough] =
            [0; 2].map(|_| runner.alloc_bda_buffer((n * 4) as u64).unwrap());
        // SAFETY: mapped buffers of these sizes, read after the flush.
        unsafe {
            diffuse.as_mut_slice::<u32>(n).fill(0);
            rough.as_mut_slice::<u32>(n).fill(0);
            let d = depth.as_mut_slice::<f32>(n);
            let r = rad.as_mut_slice::<[f32; 4]>(n);
            for y in 0..h as usize {
                // The floor nears by one over the rows below the horizon.
                let floor = 0.01 * (y as f32 - 89.5) / 20.0;
                let glows = floor < 0.01 && y > 60;
                for x in 0..w as usize {
                    d[y * w as usize + x] = floor.max(0.01);
                    r[y * w as usize + x] = [if glows { 1.0 } else { 0.02 }, 0.5, 0.5, 1.0];
                }
            }
        }
        state
            .record_radiance_keep(&runner, rad.bda, w, h, 0.1)
            .unwrap();
        state
            .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, w, h, 0.1, false, 0)
            .unwrap();
        state
            .record_rough(&runner, rough.bda, depth.bda, [w, h], false, 0.1)
            .unwrap();
        runner.flush_batch().unwrap();
        let at = 170 * w as usize + 160;
        // SAFETY: as above.
        let [falls, reflected] =
            [&diffuse, &rough].map(|b| unpack_rgb9e5(unsafe { b.as_slice::<u32>(n) }[at]));
        eprintln!("falls on it {falls:?}, reflected {reflected:?}");
        // No more than this: the points hold a mean and one direction.
        assert!(falls[0] > 0.0 && reflected[0] > 1.05 * falls[0]);
        // Green is even all around: a lobe's shape changes nothing.
        assert!((reflected[1] / falls[1] - 1.0).abs() < 0.12);
        for b in [rad, depth, diffuse, rough] {
            runner.free_bda_buffer(b);
        }
        state.destroy(&runner);
    }

    /// A dark room with a white windscreen: the texel comes down to the light
    /// around with its hue, one under the limit keeps its bits, and a NaN goes.
    #[test]
    fn resolved_reflections_are_held_to_the_light_around() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320u32, 180u32);
        let n = (w * h) as usize;
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            ..Default::default()
        };
        let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
        let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
        let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let mut packed = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let mut halves = runner.alloc_bda_buffer((n * 8) as u64).unwrap();
        let sky = runner.alloc_bda_buffer(16).unwrap();
        let (white, dim) = (pack_rgb9e5([8.0, 6.0, 4.0]), pack_rgb9e5([0.01; 3]));
        // Halves: (NaN, 1, 1, 0.5) and (8, 8, 8, 0.5).
        let (nan, bright) = ([0x3c00_7e00u32, 0x3800_3c00], [0x4800_4800u32, 0x3800_4800]);
        // SAFETY: mapped buffers of these sizes, read after the flush.
        unsafe {
            rad.as_mut_slice::<[f32; 4]>(n)
                .fill([0.02, 0.02, 0.02, 1.0]);
            depth.as_mut_slice::<f32>(n).fill(0.01);
            let p = packed.as_mut_slice::<u32>(n);
            p.fill(white);
            p[1] = dim;
            let f = halves.as_mut_slice::<[u32; 2]>(n);
            f.fill(bright);
            f[0] = nan;
        }
        state
            .record_radiance_keep(&runner, rad.bda, w, h, 0.1)
            .unwrap();
        state
            .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, w, h, 0.1, false, 0)
            .unwrap();
        for (buf, f16) in [(&packed, false), (&halves, true)] {
            state
                .record_limit(&runner, buf.bda, sky.bda, [w, h], f16)
                .unwrap();
        }
        runner.flush_batch().unwrap();
        // SAFETY: as above.
        let out = unsafe { packed.as_slice::<u32>(n) };
        let held = unpack_rgb9e5(out[0]);
        assert!(held[0] > 0.005 && held[0] < 0.1, "{held:?}");
        assert!((held[1] / held[0] - 0.75).abs() < 0.02, "{held:?}");
        assert!((held[2] / held[0] - 0.5).abs() < 0.02, "{held:?}");
        assert_eq!(out[1], dim);
        // SAFETY: as above.
        let out = unsafe { halves.as_slice::<[u32; 2]>(n) };
        assert_eq!(out[0], [0, 0x3800_0000]);
        assert!(out[1][0] & 0xffff < 0x3000, "{:x?}", out[1]);
        assert_eq!(out[1][1] >> 16, 0x3800);

        // Under an open sky the reflection keeps the sky's own light.
        // SAFETY: as above.
        unsafe {
            let d = depth.as_mut_slice::<f32>(n);
            d[..n / 2].fill(0.0);
            rad.as_mut_slice::<[f32; 4]>(n)[..n / 2].fill([2.0, 3.0, 5.0, 1.0]);
            packed
                .as_mut_slice::<u32>(n)
                .fill(pack_rgb9e5([2.0, 3.0, 5.0]));
        }
        // Twice: the first PLACE is what tells MEAN where the sky is.
        for _ in 0..2 {
            state
                .record_radiance_keep(&runner, rad.bda, w, h, 1.0)
                .unwrap();
            state
                .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, w, h, 1.0, false, 0)
                .unwrap();
        }
        state
            .record_limit(&runner, packed.bda, sky.bda, [w, h], false)
            .unwrap();
        runner.flush_batch().unwrap();
        // SAFETY: as above.
        let seen = unpack_rgb9e5(unsafe { packed.as_slice::<u32>(n) }[n - 1]);
        assert!(seen[2] > 4.9, "{seen:?}");

        for b in [rad, depth, diffuse, packed, halves, sky] {
            runner.free_bda_buffer(b);
        }
        state.destroy(&runner);
    }

    #[test]
    fn reflection_resolves_are_known_and_the_switch_turns_it_off() {
        for name in [
            "CS_TemporalResolve2_Opaque_FrameStatistics",
            "CS_TemporalResolve1_Alpha",
        ] {
            assert_eq!(classify_pass_name(name), AmbientPassKind::ReflectionResolve);
        }
        assert_eq!(
            classify_pass_name("CS_TemporalResolve2_Water"),
            AmbientPassKind::Other
        );
        assert!(reflection_limit_on(None) && reflection_limit_on(Some("1")));
        assert!(!reflection_limit_on(Some(" 0 ")) && !reflection_limit_on(Some("off")));
    }

    #[test]
    fn there_is_no_least_light_until_it_is_asked_for() {
        assert_eq!(ambient_floor(None), 0.0);
        assert_eq!(ambient_floor(Some(" 0.3 ")), 0.3);
        assert_eq!(ambient_floor(Some("-1")), 0.0);
    }

    #[test]
    fn gi_preset_and_cadence_parsing_and_skip_policy() {
        assert_eq!(
            GiQualityPreset::from_name("ultra-low"),
            Some(GiQualityPreset::UltraLow)
        );
        assert_eq!(
            GiQualityPreset::from_name("low"),
            Some(GiQualityPreset::Low)
        );
        assert_eq!(
            GiQualityPreset::from_name("balanced"),
            Some(GiQualityPreset::Balanced)
        );
        assert_eq!(
            GiQualityPreset::from_name("high"),
            Some(GiQualityPreset::High)
        );
        assert_eq!(GiQualityPreset::from_name("unknown"), None);

        assert_eq!(parse_gi_cadence(None), 1);
        assert_eq!(parse_gi_cadence(Some("0")), 1);
        assert_eq!(parse_gi_cadence(Some("2")), 2);
        assert_eq!(parse_gi_cadence(Some("99")), 4);

        assert_eq!(
            resolve_light_method(None, GiQualityPreset::High),
            LightMethod::RadianceCascades
        );
        assert_eq!(
            resolve_light_method(None, GiQualityPreset::Balanced),
            LightMethod::RadianceCascades
        );
        assert_eq!(
            resolve_light_method(None, GiQualityPreset::Low),
            LightMethod::Standard
        );
        assert_eq!(
            resolve_light_method(None, GiQualityPreset::UltraLow),
            LightMethod::Standard
        );
        assert_eq!(
            resolve_light_method(Some("beamtracing"), GiQualityPreset::Low),
            LightMethod::BeamTracing
        );

        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            gi_preset: GiQualityPreset::Balanced,
            gi_cadence: 2,
            ..Default::default()
        };
        let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
        // Before first gather: must never skip.
        assert!(!state.should_skip_trace());
        let cam_a = Camera {
            at: [0.0, 0.0, 0.0, 0.45],
            right: [1.0, 0.0, 0.0, 0.8],
            up: [0.0, 1.0, 0.0, 0.0],
            ahead: [0.0, 0.0, 1.0, 0.0],
            near: 0.1,
        };
        state.gathered = true;
        state.resolve_frame = 1;
        state.camera = Some(cam_a);
        state.last_trace_camera = Some(cam_a);
        state.pre_now = Some(1.0);
        state.last_trace_pre = Some(1.0);
        assert!(state.should_skip_trace());

        // Even frame triggers trace.
        state.resolve_frame = 2;
        assert!(!state.should_skip_trace());
        state.resolve_frame = 1;

        // Pre-exposure jump forces fresh trace.
        state.pre_now = Some(2.0);
        assert!(!state.should_skip_trace());
        state.pre_now = Some(1.0);

        // Camera jump (> 0.5 m) forces fresh trace.
        let mut cam_far = cam_a;
        cam_far.at[0] = 1.0;
        state.camera = Some(cam_far);
        assert!(!state.should_skip_trace());

        // Camera turn (dot <= 0.96) forces fresh trace.
        let mut cam_turn = cam_a;
        cam_turn.ahead = [0.5, 0.0, 0.866, 0.0];
        state.camera = Some(cam_turn);
        assert!(!state.should_skip_trace());

        state.destroy(&runner);
    }

    #[test]
    fn gi_balanced_and_half_rate_cadence_produce_finite_lit_output() {
        let Ok(runner) = crate::runner::ComputeRunner::new() else {
            return;
        };
        let (w, h) = (320u32, 180u32);
        let n = (w * h) as usize;
        let cfg = AmbientConfig {
            mode: AmbientMode::Estimate { share: 1.0 },
            gi_preset: GiQualityPreset::Balanced,
            gi_cadence: 2,
            ..Default::default()
        };
        let mut state = AmbientFallbackState::new(&runner, cfg).unwrap();
        let mut rad = runner.alloc_bda_buffer((n * 16) as u64).unwrap();
        let mut depth = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        let mut diffuse = runner.alloc_bda_buffer((n * 4) as u64).unwrap();
        unsafe {
            rad.as_mut_slice::<[f32; 4]>(n).fill([0.3, 0.3, 0.3, 1.0]);
            depth.as_mut_slice::<f32>(n).fill(0.02);
        }
        for _ in 0..3 {
            unsafe { diffuse.as_mut_slice::<u32>(n).fill(0) };
            state
                .record_radiance_keep(&runner, rad.bda, w, h, 0.033)
                .unwrap();
            state
                .record_diffuse_resolve(&runner, diffuse.bda, depth.bda, w, h, 0.033, false, 0)
                .unwrap();
            runner.flush_batch().unwrap();
            let sample = unpack_rgb9e5(unsafe { diffuse.as_slice::<u32>(n) }[n / 2]);
            assert!(
                sample.iter().all(|v| v.is_finite()) && sample[0] > 0.05 && sample[0] < 1.5,
                "unexpected balanced cadence GI sample: {sample:?}"
            );
        }
        for b in [diffuse, depth, rad] {
            runner.free_bda_buffer(b);
        }
        state.destroy(&runner);
    }
}
