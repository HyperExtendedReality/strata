//! Hardware-targeted A/B Missions and "Fix shaders" cache reset (Item #61).

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// A hardware-targeted automated A/B benchmark mission.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct MissionSpec {
    pub id: String,
    pub title: String,
    pub description: String,
    pub target_vram_min_gib: u32,
    #[serde(default)]
    pub gpu_families: Vec<String>,
    pub variant_a_env: Vec<(String, String)>,
    pub variant_b_env: Vec<(String, String)>,
}

/// Built-in hardware-targeted A/B missions for the launcher (Item 7.7).
pub fn builtin_missions(vram_gib: u32) -> Vec<MissionSpec> {
    let mut list = vec![
        MissionSpec {
            id: "ab-fsr-vs-native".into(),
            title: "Native vs Upscaler (FSR/DLSS)".into(),
            description: "Compare frame pacing between native rendering and hardware upscaling."
                .into(),
            target_vram_min_gib: 4,
            gpu_families: vec![
                "RX 6000".into(),
                "RX 7000".into(),
                "RX 9000".into(),
                "RTX 20".into(),
                "RTX 30".into(),
                "RTX 40".into(),
                "RTX 50".into(),
                "Arc A".into(),
                "Arc B".into(),
                "Handheld".into(),
            ],
            variant_a_env: vec![("STRATA_UPSCALER".into(), "native".into())],
            variant_b_env: vec![("STRATA_UPSCALER".into(), "auto".into())],
        },
        MissionSpec {
            id: "ab-rebar-wc".into(),
            title: "ReBAR Direct vs Standard Upload".into(),
            description: "Measure CPU/GPU upload savings on >=16 GiB ReBAR GPUs.".into(),
            target_vram_min_gib: 16,
            gpu_families: vec![
                "RX 6000".into(),
                "RX 7000".into(),
                "RX 9000".into(),
                "RTX 40".into(),
                "RTX 50".into(),
            ],
            variant_a_env: vec![("STRATA_WC_BAR".into(), "0".into())],
            variant_b_env: vec![("STRATA_WC_BAR".into(), "1".into())],
        },
        MissionSpec {
            id: "ab-async-compute".into(),
            title: "Async Compute A/B (RX/RTX/Arc)".into(),
            description: "Compare single-queue vs async compute queue scheduling.".into(),
            target_vram_min_gib: 8,
            gpu_families: vec![
                "RX 6000".into(),
                "RX 7000".into(),
                "RX 9000".into(),
                "RTX 30".into(),
                "RTX 40".into(),
                "RTX 50".into(),
                "Arc A".into(),
                "Arc B".into(),
            ],
            variant_a_env: vec![("STRATA_ASYNC_COMPUTE".into(), "0".into())],
            variant_b_env: vec![("STRATA_ASYNC_COMPUTE".into(), "1".into())],
        },
        MissionSpec {
            id: "ab-handheld-budget".into(),
            title: "Handheld 4 GiB Streaming Tier".into(),
            description: "Compare Series S low-VRAM streaming preset on handheld APUs.".into(),
            target_vram_min_gib: 4,
            gpu_families: vec!["Handheld".into()],
            variant_a_env: vec![("STRATA_CONSOLE".into(), "series-x".into())],
            variant_b_env: vec![("STRATA_CONSOLE".into(), "series-s".into())],
        },
    ];
    list.retain(|m| vram_gib >= m.target_vram_min_gib);
    list
}

/// Filters built-in missions by detected GPU family label and VRAM tier (Item 7.7).
pub fn missions_for_gpu_family(gpu_family: &str, vram_gib: u32) -> Vec<MissionSpec> {
    let needle = gpu_family.trim().to_ascii_lowercase();
    builtin_missions(vram_gib)
        .into_iter()
        .filter(|m| {
            m.gpu_families.is_empty()
                || m.gpu_families
                    .iter()
                    .any(|f| f.to_ascii_lowercase() == needle)
        })
        .collect()
}

/// "Fix shaders" one-click cache reset: removes compiled pipeline and SPIR-V cache files
/// under `cache_dir` without touching saves or user settings.
pub fn fix_shaders_reset_cache(cache_dir: &Path) -> Result<usize, String> {
    if !cache_dir.exists() {
        return Ok(0);
    }
    let mut removed = 0usize;
    let entries = fs::read_dir(cache_dir)
        .map_err(|e| format!("Failed to inspect {}: {e}", cache_dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            fs::remove_dir_all(&path)
                .map_err(|e| format!("Failed to remove {}: {e}", path.display()))?;
            removed += 1;
        } else if path.is_file() {
            fs::remove_file(&path)
                .map_err(|e| format!("Failed to remove {}: {e}", path.display()))?;
            removed += 1;
        }
    }
    Ok(removed)
}
