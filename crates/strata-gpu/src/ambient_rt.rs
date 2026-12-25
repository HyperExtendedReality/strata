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

/// Grid dimensions for screen-space radiance cell averaging (`CS_CacheScreenSpaceRadiance`).
pub const RADIANCE_CELL_W: usize = 64;
pub const RADIANCE_CELL_H: usize = 36;
const RADIANCE_CELLS: usize = RADIANCE_CELL_W * RADIANCE_CELL_H;

/// Directional first-order SH probe grid dimensions.
pub const SH_PROBE_W: usize = 160;
pub const SH_PROBE_H: usize = 90;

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

/// Complete configuration for non-RT reflection/GI stand-in & screen-probe bounding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbientConfig {
    pub mode: AmbientMode,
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
        Self {
            mode,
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
/// each that the next keep reads.
pub const AMBIENT_FALLBACK_CELL_BYTES: u64 =
    ((28 * RADIANCE_CELL_W * RADIANCE_CELL_H + 2) * 16) as u64;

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
pub const AMBIENT_FALLBACK_POINT_BYTES: u64 = (SH_PROBE_W * SH_PROBE_H * 3 * 16) as u64;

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
}

/// The share of the title's own sky light kept in a reflection, bounded by the
/// estimate.
const SKY_KEPT: f32 = 0.25;

/// Bit flags matching `ambient_fallback.slang`.
pub const AMBIENT_FLAG_CONSTANT: u32 = 1;
pub const AMBIENT_FLAG_SAFE_MODE: u32 = 2;
pub const AMBIENT_FLAG_LARPFALL_SKY_CAP: u32 = 4;
const AMBIENT_SRC_FMT_SHIFT: u32 = 3;
const AMBIENT_FLAG_NOT_NOTED: u32 = 32;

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
    /// The store of lit surfaces, and the cameras its passes read, in turn.
    store: Option<crate::runner::BdaBuffer>,
    cameras: Option<crate::runner::BdaBuffer>,
    turn: usize,
    /// The camera of the picture being made, that of the one before, whose
    /// light the cells keep, and whether the pass to come knows its own.
    camera: Option<Camera>,
    camera_before: Option<Camera>,
    began: std::time::Instant,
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
    pub jump_factor: f32,
    /// The pre-exposure of the pass being recorded, and those of the passes
    /// that left the kept light: the cells and points, the mean, the places.
    pre_now: Option<f32>,
    cells_pre: Option<f32>,
    mean_pre: Option<f32>,
    added_pre: Option<f32>,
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
        let cells = runner.alloc_bda_buffer(AMBIENT_FALLBACK_CELL_BYTES)?;
        // SAFETY: `cells` is host-visible and allocated for `AMBIENT_FALLBACK_CELL_BYTES`.
        unsafe {
            std::ptr::write_bytes(cells.ptr, 0, AMBIENT_FALLBACK_CELL_BYTES as usize);
        }
        let points = match runner.alloc_bda_buffer(AMBIENT_FALLBACK_POINT_BYTES) {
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
        Ok(Self {
            cells,
            points,
            scratch_src: None,
            scratch_depth: None,
            scratch_albedo: None,
            store: None,
            cameras: None,
            turn: 0,
            camera: None,
            camera_before: None,
            began: std::time::Instant::now(),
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
            jump_factor: 3.0,
            pre_now: None,
            cells_pre: None,
            mean_pre: None,
            added_pre: None,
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
        let pair = Cameras::of(
            before.unwrap_or(now),
            now,
            self.began.elapsed().as_secs_f32() + 1.0,
        );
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
                AMBIENT_FLAG_LARPFALL_SKY_CAP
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
            crease_strength: self.config.crease.strength,
            crease_radius: self.config.crease.radius_m,
            near_plane: self.near_plane,
            tan_y: self.tan_y,
            air_multiple: self.config.air_probe_multiple,
            dt,
            carry: 1.0,
            pre: 1.0,
            albedo_addr: 0,
            store_addr: 0,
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
        runner.ambient_fallback_dispatch(
            keep,
            [
                (RADIANCE_CELL_W as u32).div_ceil(8),
                (RADIANCE_CELL_H as u32).div_ceil(8),
                1,
            ],
        )?;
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
        if !is_const {
            let store = self.record_store(runner, depth_r32f_bda, width, height)?;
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
            runner.ambient_fallback_dispatch(
                gather,
                [
                    (SH_PROBE_W as u32).div_ceil(8),
                    (SH_PROBE_H as u32).div_ceil(8),
                    1,
                ],
            )?;
        }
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
        runner.ambient_fallback_dispatch(
            keep,
            [
                (RADIANCE_CELL_W as u32).div_ceil(8),
                (RADIANCE_CELL_H as u32).div_ceil(8),
                1,
            ],
        )?;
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
        let mut raise = self.base_params(
            AmbientFallbackMode::Raise,
            bda,
            depth_bda,
            rough.width,
            rough.height,
            1,
            dt,
        );
        raise.level *= self.config.specular.room_share;
        raise.flags |= AMBIENT_FLAG_NOT_NOTED;
        raise.carry = self.carry("rough reflections", self.cells_pre);
        if f16 {
            raise.flags |= 1 << AMBIENT_SRC_FMT_SHIFT;
        }
        runner.ambient_fallback_dispatch(
            raise,
            [rough.width.div_ceil(8), rough.height.div_ceil(8), 1],
        )?;
        runner.deferrable(|| runner.copy_bda_buffer_to_image(buf, 0, rough, 0, 1))?;
        Ok(true)
    }

    /// Puts the light around, along the reflected direction, where the title's
    /// reflection rays (`CS_RayMiss`) took the sky's: without structures to hit
    /// nearly all of them do, and the sky's cube maps are tens of times brighter
    /// than a room or a street at night. What the title finds on screen
    /// (`CS_ResolveScreenSpace`) is written over it next. `depth` is the
    /// picture's, twice the size of `reflected`.
    pub fn record_reflect_image(
        &mut self,
        runner: &crate::runner::ComputeRunner,
        reflected: &crate::images::GpuImage,
        depth: &crate::images::GpuImage,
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
        p.air_multiple = SKY_KEPT;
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
        for b in [self.scratch_albedo, self.store, self.cameras]
            .into_iter()
            .flatten()
        {
            runner.free_bda_buffer(b);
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
        let sends = bytes.map(|b| TITLE_SHARE * ((f32::from(b) / 255.0 + 0.055) / 1.055).powf(2.4));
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
                sends[0] * LAMPS,
                sends[1] * LAMPS,
                sends[2] * LAMPS,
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
                let v = [0, 1, 2].map(|c| sends[c] * (LAMPS + l[c]));
                *px = [v[0], v[1], v[2], 1.0];
            }
            light = unpack_rgb9e5(around[n / 2 + w as usize / 2]);
        }
        for ch in 0..3 {
            let want = sends[ch] * LAMPS / (1.0 - sends[ch]);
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
            .record_reflect(&runner, seen.bda, 0, [w / 2, h / 2], depth.bda, [w, h])
            .unwrap();
        runner.flush_batch().unwrap();
        // SAFETY: as above.
        let out = unsafe { seen.as_slice::<[f32; 4]>(n / 4) };
        assert_eq!(out[0], [10.0, 15.0, 30.0, 0.5]);
        let low = out[n / 4 - (w / 4) as usize];
        assert!(low[1] > 0.004 && low[1] < 0.05, "{low:?}");
        assert_eq!(low[3], 0.5);
        for b in [rad, depth, diffuse, seen] {
            runner.free_bda_buffer(b);
        }
        state.destroy(&runner);
    }

    #[test]
    fn there_is_no_least_light_until_it_is_asked_for() {
        assert_eq!(ambient_floor(None), 0.0);
        assert_eq!(ambient_floor(Some(" 0.3 ")), 0.3);
        assert_eq!(ambient_floor(Some("-1")), 0.0);
    }
}
