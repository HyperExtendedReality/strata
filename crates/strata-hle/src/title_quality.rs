//! The title's quality settings, cut to what a card like the RX 580 can draw.
//!
//! Places in the title that read a quality level from its settings read a lower one
//! (GPL-3.0-or-later). A place is changed only where it holds the known build's bytes, in memory;
//! the file is never touched.
//!
//! `STRATA_LOD_SCALE`: the detail of models with distance, 0.1 to 1.
//!
//! `STRATA_QUALITY`: `full` leaves the title's settings, `performance` (the
//! default) cuts detail, `low` cuts the sun's shadows too.

/// Offset in the image, the bytes there, the bytes put there.
type Site = (usize, &'static [u8], &'static [u8]);

/// Object detail: how far things are drawn, and how finely.
#[rustfmt::skip]
const DETAIL: &[Site] = &[
    // volumetric and reflection map size 128
    (0x01c9bea0, &[0x31, 0xc0, 0x85, 0xc9, 0xb9, 0x80, 0x00, 0x00, 0x00, 0xc6, 0x05, 0xc4, 0x8b, 0x8b, 0x06, 0x01, 0x0f, 0x9f, 0xc0, 0xc4, 0xe2, 0x79, 0xf7, 0xc9, 0x89, 0x05, 0x82, 0x57, 0x8b, 0x06, 0x83, 0xc0, 0x07, 0x89, 0x0d, 0x61, 0x57, 0x8b, 0x06, 0x89, 0x05, 0x5f, 0x57, 0x8b, 0x06, 0xc3], &[0x31, 0xc0, 0x85, 0xc9, 0xb9, 0x80, 0x00, 0x00, 0x00, 0xc6, 0x05, 0xc4, 0x8b, 0x8b, 0x06, 0x01, 0x90, 0x90, 0x90, 0xc4, 0xe2, 0x79, 0xf7, 0xc9, 0x89, 0x05, 0x82, 0x57, 0x8b, 0x06, 0x83, 0xc0, 0x07, 0x89, 0x0d, 0x61, 0x57, 0x8b, 0x06, 0x89, 0x05, 0x5f, 0x57, 0x8b, 0x06, 0xc3]),
    // lodScale (see `LOD_SCALE`)
    (0x0224360a, &[0xc5, 0xfa, 0x10, 0x86, 0xd4, 0x00, 0x00, 0x00, 0xc5, 0xfa, 0x11, 0x05, 0xe6, 0xab, 0xf1, 0x07], &[0xb8, 0x00, 0x00, 0x00, 0x3f, 0x89, 0x05, 0xeb, 0xab, 0xf1, 0x07, 0xc5, 0xf9, 0x6e, 0xc0, 0x90]),
    // smallCullThreshold 3.5
    (0x02243651, &[0xc5, 0xfa, 0x10, 0x86, 0x0c, 0x01, 0x00, 0x00, 0xc5, 0xfa, 0x11, 0x05, 0xeb, 0x61, 0x60, 0x04], &[0xc7, 0x05, 0xf1, 0x61, 0x60, 0x04, 0x00, 0x00, 0x60, 0x40, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]),
    // vehicleLodBias 0.5
    (0x02243720, &[0xc5, 0xfa, 0x10, 0x86, 0x84, 0x01, 0x00, 0x00, 0xe8, 0x13, 0xbc, 0xca, 0x03], &[0xc7, 0x05, 0x26, 0xd1, 0xd9, 0x06, 0x00, 0x00, 0x00, 0x3f, 0x90, 0x90, 0x90]),
    // a quality level of the same settings
    (0x01df504d, &[0xc5, 0xf8, 0x11, 0x05, 0xab, 0x91, 0x36, 0x08], &[0xc5, 0xf8, 0x11, 0x05, 0xaf, 0x91, 0x36, 0x08]),
];

/// What the title takes in per frame. Its numbers are made for 30 to 60 frames
/// a second; at a tenth of that, textures sharpened a tenth as fast.
#[rustfmt::skip]
const STREAMING: &[Site] = &[
    // maxTexUpgradesPerFrame 32 (the title's own: 5)
    (0x02243645, &[0x8b, 0x86, 0x10, 0x01, 0x00, 0x00], &[0xb8, 0x20, 0x00, 0x00, 0x00, 0x90]),
];

/// Where the scale of the distances models change detail at is read. The
/// title's own is 1. At 0.1, as it was here before, people and cars were
/// their coarsest models until almost touched (run G303); 0.5 is the default.
const LOD_SCALE: usize = 0x0224360a;

/// The code that puts `scale` there: `mov eax, scale` in place of the load.
fn lod_code(scale: f32) -> [u8; 16] {
    let site = DETAIL.iter().find(|s| s.0 == LOD_SCALE).expect("in DETAIL");
    let mut code: [u8; 16] = site.2.try_into().expect("16 bytes");
    code[1..5].copy_from_slice(&scale.to_le_bytes());
    code
}

/// `STRATA_LOD_SCALE`, held to what the title can take.
fn lod_scale(asked: Option<&str>) -> f32 {
    asked
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map_or(0.5, |v| v.clamp(0.1, 1.0))
}

/// Trees, water, reflections, volumetrics and tessellation.
#[rustfmt::skip]
const SCENERY: &[Site] = &[
    // treeQuality
    (0x022436ff, &[0x8b, 0x8e, 0x78, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // treeQuality, second use
    (0x02243715, &[0x8b, 0x8e, 0x78, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // treeTessellationEnabled
    (0x022436e9, &[0x8a, 0x8e, 0x7c, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // foliage distance
    (0x0224370a, &[0x8b, 0x8e, 0x80, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // tessellation, deepsurfaceQuality
    (0x02243738, &[0x8b, 0x8e, 0x80, 0x00, 0x00, 0x00, 0x8b, 0x96, 0xb8, 0x00, 0x00, 0x00], &[0x31, 0xc9, 0x31, 0xd2, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]),
    // a quality level of the same settings
    (0x0224375c, &[0x8b, 0x8e, 0x6c, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // a quality level of the same settings
    (0x02243751, &[0x8b, 0x8e, 0xa8, 0x00, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // volumetricsRaymarchQuality
    (0x022436c7, &[0x8b, 0x8e, 0x94, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // volumetricsLightingQuality
    (0x022436d5, &[0x8b, 0x8e, 0x90, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // a quality level of the same settings
    (0x02243602, &[0x8b, 0x4e, 0x74], &[0x31, 0xc9, 0x90]),
    // a quality level of the same settings
    (0x05702764, &[0x83, 0x79, 0x74, 0x00], &[0x39, 0xc0, 0x90, 0x90]),
    // a quality level of the same settings
    (0x05b830cf, &[0x8b, 0x87, 0xa0, 0x01, 0x00, 0x00, 0x89, 0x46, 0x04, 0x8b, 0x87, 0xa4, 0x01, 0x00, 0x00, 0x89, 0x46, 0x08], &[0xb8, 0x00, 0x01, 0x00, 0x00, 0x90, 0x89, 0x46, 0x04, 0xb8, 0x90, 0x00, 0x00, 0x00, 0x90, 0x89, 0x46, 0x08]),
    // a quality level of the same settings
    (0x05b83101, &[0x8b, 0x8f, 0xbc, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // a pass count by quality
    (0x02243767, &[0x8b, 0x4e, 0x60, 0x8b, 0x96, 0xd0, 0x00, 0x00, 0x00], &[0x31, 0xc9, 0x31, 0xd2, 0x90, 0x90, 0x90, 0x90, 0x90]),
    // a quality level of the same settings
    (0x0224361f, &[0x8b, 0x4e, 0x70, 0x8b, 0x96, 0x28, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x31, 0xd2, 0x90, 0x90, 0x90, 0x90, 0x90]),
    // a quality level of the same settings
    (0x02243639, &[0x8b, 0x86, 0xb0, 0x00, 0x00, 0x00], &[0x31, 0xc0, 0x90, 0x90, 0x90, 0x90]),
    // a quality level of the same settings
    (0x01a66060, &[0x44, 0x8b, 0x8f, 0x8c, 0x01, 0x00, 0x00], &[0x41, 0xb9, 0x01, 0x00, 0x00, 0x00, 0x90]),
    // a quality level of the same settings
    (0x0045f48b, &[0xc5, 0xfa, 0x5f, 0x05, 0x45, 0x7a, 0xb6, 0x05], &[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]),
];

/// The sun's shadows.
#[rustfmt::skip]
const SUN_SHADOWS: &[Site] = &[
    // shadow cascades
    (0x05705b63, &[0xc7, 0x05, 0xcb, 0x72, 0xdd, 0x02, 0x04, 0x00, 0x00, 0x00], &[0xc7, 0x05, 0xcb, 0x72, 0xdd, 0x02, 0x00, 0x00, 0x00, 0x00]),
    // a quality level of the same settings
    (0x0097dc50, &[0xb9, 0x04, 0x00, 0x00, 0x00, 0x83, 0xf8, 0x04], &[0xb9, 0x00, 0x00, 0x00, 0x00, 0x83, 0xf8, 0x00]),
    // a quality level of the same settings
    (0x00cc146b, &[0xc7, 0x00, 0x3d, 0x8d, 0x30, 0x43], &[0xc7, 0x00, 0x00, 0x00, 0x48, 0x42]),
    // a quality level of the same settings
    (0x01ce8bb7, &[0xbe, 0x00, 0x04, 0x00, 0x00, 0x83, 0xfa, 0x03, 0x77, 0x0d], &[0xbe, 0x00, 0x02, 0x00, 0x00, 0x83, 0xfa, 0x03, 0xeb, 0x0d]),
    // a quality level of the same settings
    (0x05ad0b19, &[0x8b, 0x80, 0x5c, 0x01, 0x00, 0x00], &[0x31, 0xc0, 0x90, 0x90, 0x90, 0x90]),
    // shadowGrassShadows
    (0x022436f4, &[0x8b, 0x8e, 0x54, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // shadowAlphaTintedShadows, shadowParticleShadows
    (0x05ad0a73, &[0x8a, 0x8e, 0x50, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90]),
    // a quality level of the same settings
    (0x05ad0a87, &[0x8a, 0x86, 0x59, 0x01, 0x00, 0x00], &[0x31, 0xc0, 0x90, 0x90, 0x90, 0x90]),
    // cascade shadow distance
    (0x05ad0a66, &[0xc5, 0xfa, 0x10, 0x86, 0xbc, 0x00, 0x00, 0x00], &[0xc5, 0xf8, 0x57, 0xc0, 0x90, 0x90, 0x90, 0x90]),
    // extended shadow distance
    (0x05ad09fd, &[0xc5, 0xfa, 0x10, 0x86, 0xc4, 0x01, 0x00, 0x00], &[0xc5, 0xf8, 0x57, 0xc0, 0x90, 0x90, 0x90, 0x90]),
    // a quality level of the same settings
    (0x00cc1a8c, &[0x8b, 0x48, 0x68], &[0x31, 0xc9, 0x90]),
    // a quality level of the same settings
    (0x02243775, &[0x83, 0x7e, 0x68, 0x03, 0x0f, 0x9d, 0xc1], &[0x31, 0xc9, 0x90, 0x90, 0x90, 0x90, 0x90]),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Quality {
    Full,
    Performance,
    Low,
}

fn parse(asked: Option<&str>) -> Quality {
    match asked.map(str::trim) {
        Some("full" | "title" | "0") => Quality::Full,
        Some("low") => Quality::Low,
        _ => Quality::Performance,
    }
}

/// Granular visual/performance effect toggles (`STRATA_VIGNETTE`,
/// `STRATA_HEAT_HAZE`, `STRATA_DEPTH_OF_FIELD`, `STRATA_FOG_SMOOTHING`,
/// `STRATA_WATER_FILTER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FogSmoothing {
    Off,
    Filter,
    Full,
}

impl FogSmoothing {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("off" | "0" | "false") => Self::Off,
            Some("full" | "2") => Self::Full,
            _ => Self::Filter,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectToggles {
    pub vignette: bool,
    pub heat_haze: bool,
    pub depth_of_field: bool,
    pub fog_smoothing: FogSmoothing,
    pub water_filter: bool,
}

impl Default for EffectToggles {
    fn default() -> Self {
        Self {
            vignette: true,
            heat_haze: true,
            depth_of_field: true,
            fog_smoothing: FogSmoothing::Filter,
            water_filter: true,
        }
    }
}

impl EffectToggles {
    fn parse_bool(raw: Option<&str>, default: bool) -> bool {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "false" | "off" | "no") => false,
            Some("1" | "true" | "on" | "yes") => true,
            _ => default,
        }
    }

    pub fn from_env() -> Self {
        Self {
            vignette: Self::parse_bool(crate::envx::var("STRATA_VIGNETTE").ok().as_deref(), true),
            heat_haze: Self::parse_bool(crate::envx::var("STRATA_HEAT_HAZE").ok().as_deref(), true),
            depth_of_field: Self::parse_bool(
                crate::envx::var("STRATA_DEPTH_OF_FIELD").ok().as_deref(),
                true,
            ),
            fog_smoothing: FogSmoothing::parse(
                crate::envx::var("STRATA_FOG_SMOOTHING").ok().as_deref(),
            ),
            water_filter: Self::parse_bool(
                crate::envx::var("STRATA_WATER_FILTER").ok().as_deref(),
                true,
            ),
        }
    }

    pub fn cached() -> Self {
        static TOGGLES: std::sync::OnceLock<EffectToggles> = std::sync::OnceLock::new();
        *TOGGLES.get_or_init(Self::from_env)
    }

    pub fn has_overrides(&self) -> bool {
        *self != Self::default()
    }
}

/// Applies the asked quality to the title image mapped at `base`.
pub fn apply(base: usize, size: usize) {
    let quality = parse(crate::envx::var("STRATA_QUALITY").ok().as_deref());
    let effects = EffectToggles::cached();
    if effects.has_overrides() {
        super::title_fixes::say(&format!(
            "effects: vignette={} heat_haze={} dof={} fog={:?} water_filter={}",
            effects.vignette,
            effects.heat_haze,
            effects.depth_of_field,
            effects.fog_smoothing,
            effects.water_filter
        ));
    }
    let groups: &[&[Site]] = match quality {
        Quality::Full => &[],
        Quality::Performance => &[DETAIL, SCENERY, STREAMING],
        Quality::Low => &[DETAIL, SCENERY, STREAMING, SUN_SHADOWS],
    };
    let scale = lod_scale(crate::envx::var("STRATA_LOD_SCALE").ok().as_deref());
    let lod = lod_code(scale);
    let (mut done, mut skipped) = (0, 0);
    for &(at, old, new) in groups.iter().copied().flatten() {
        if at + old.len() > size {
            skipped += 1;
            continue;
        }
        let new = if at == LOD_SCALE { &lod[..] } else { new };
        // SAFETY: inside the mapped image, whose code has not run yet, and
        // the bytes are compared first.
        let result = unsafe { crate::patch::write_code((base + at) as *mut u8, old, new) };
        if result == crate::patch::PatchResult::Applied {
            done += 1;
        } else {
            skipped += 1;
        }
    }
    super::title_fixes::say(&format!(
        "quality {quality:?}: {done} settings changed (model detail {scale}), {skipped} left (not the known build's bytes); STRATA_QUALITY=full|performance|low, STRATA_LOD_SCALE=0.1 to 1"
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sites_keep_their_length_and_do_not_overlap() {
        let mut sites: Vec<_> = [DETAIL, SCENERY, STREAMING, SUN_SHADOWS]
            .into_iter()
            .flatten()
            .collect();
        sites.sort_by_key(|s| s.0);
        assert_eq!(sites.len(), 36);
        for s in &sites {
            assert_eq!(s.1.len(), s.2.len(), "{:#x}", s.0);
            assert_ne!(s.1, s.2, "{:#x}", s.0);
        }
        for w in sites.windows(2) {
            assert!(w[0].0 + w[0].1.len() <= w[1].0, "{:#x}", w[1].0);
        }
    }

    #[test]
    fn the_model_detail_is_held_to_what_the_title_takes() {
        assert_eq!(lod_scale(None), 0.5);
        assert_eq!(lod_scale(Some(" 0.25 ")), 0.25);
        assert_eq!(lod_scale(Some("9")), 1.0);
        assert_eq!(lod_scale(Some("NaN")), 0.5);
        assert_eq!(lod_scale(Some("x")), 0.5);
        let site = DETAIL.iter().find(|s| s.0 == LOD_SCALE).unwrap();
        assert_eq!(lod_code(0.5), site.2);
        assert_eq!(lod_code(0.25)[1..5], [0, 0, 0x80, 0x3e]);
    }

    #[test]
    fn an_unknown_level_is_the_default() {
        assert_eq!(parse(None), Quality::Performance);
        assert_eq!(parse(Some("full")), Quality::Full);
        assert_eq!(parse(Some("low")), Quality::Low);
        assert_eq!(parse(Some("?")), Quality::Performance);
    }

    #[test]
    fn effect_toggles_defaults_and_parsing() {
        let def = EffectToggles::default();
        assert!(def.vignette);
        assert!(def.heat_haze);
        assert!(def.depth_of_field);
        assert_eq!(def.fog_smoothing, FogSmoothing::Filter);
        assert!(def.water_filter);
        assert!(!def.has_overrides());

        assert_eq!(FogSmoothing::parse(Some("off")), FogSmoothing::Off);
        assert_eq!(FogSmoothing::parse(Some("FULL")), FogSmoothing::Full);
        assert_eq!(FogSmoothing::parse(None), FogSmoothing::Filter);
        assert!(!EffectToggles::parse_bool(Some("0"), true));
        assert!(!EffectToggles::parse_bool(Some("off"), true));
        assert!(EffectToggles::parse_bool(Some("1"), false));
    }
}
