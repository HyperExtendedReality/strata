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
//! - `STRATA_AMBIENT_SHADE` (`SCARLETT_AMBIENT_SHADE`): `<strength>,<radius_m>`
//!   depth-crease ambient occlusion parameters.
//! - `STRATA_AMBIENT_SPECULAR` (`SCARLETT_AMBIENT_SPECULAR`): share of room
//!   estimate used to replace sky-miss reflections (`CS_RayMiss`) indoors.

/// Grid dimensions for screen-space radiance cell averaging (`CS_CacheScreenSpaceRadiance`).
pub const RADIANCE_CELL_W: usize = 64;
pub const RADIANCE_CELL_H: usize = 36;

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
        let specular = parse_specular(
            env_first("STRATA_AMBIENT_SPECULAR", "SCARLETT_AMBIENT_SPECULAR").as_deref(),
        );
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
}
