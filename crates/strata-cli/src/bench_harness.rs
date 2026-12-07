//! Deterministic 7-scene benchmark harness (`STRATA_BENCH_SCRIPT`),
//! gameplay-anchored input recording/playback (`STRATA_INPUT_RECORD` / `STRATA_INPUT_PLAY`),
//! and per-scene Avg/p50/p99/1% Low scorecard reporting.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;

/// Environment variable pointing to a benchmark circuit script JSON file.
pub const BENCH_SCRIPT_ENV: &str = "STRATA_BENCH_SCRIPT";
/// Environment variable for gameplay-anchored input recording output path.
#[allow(dead_code)]
pub const INPUT_RECORD_ENV: &str = "STRATA_INPUT_RECORD";
/// Environment variable for gameplay-anchored input playback file path.
#[allow(dead_code)]
pub const INPUT_PLAY_ENV: &str = "STRATA_INPUT_PLAY";

/// A single scene in the deterministic 7-scene open-world benchmark circuit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchSceneSpec {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub duration_frames: u32,
    pub warmup_frames: u32,
    pub anchor_tag: String,
}

/// Complete benchmark circuit definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchScript {
    pub schema_version: u32,
    pub title: String,
    pub scenes: Vec<BenchSceneSpec>,
}

impl BenchScript {
    /// Returns the canonical 7-scene open-world benchmark circuit.
    pub fn default_seven_scene_circuit() -> Self {
        Self {
            schema_version: 1,
            title: "Strata 7-Scene Open-World Circuit".to_string(),
            scenes: vec![
                BenchSceneSpec {
                    index: 0,
                    id: "scene_01_beach_sunrise".to_string(),
                    name: "Ocean Beach Sunrise (Water & Volumetric Sky)".to_string(),
                    duration_frames: 600,
                    warmup_frames: 60,
                    anchor_tag: "beach_sunrise".to_string(),
                },
                BenchSceneSpec {
                    index: 1,
                    id: "scene_02_downtown_cruise".to_string(),
                    name: "Downtown High-Speed Cruise (Streaming & Traffic)".to_string(),
                    duration_frames: 900,
                    warmup_frames: 60,
                    anchor_tag: "downtown_cruise".to_string(),
                },
                BenchSceneSpec {
                    index: 2,
                    id: "scene_03_neon_strip_night".to_string(),
                    name: "Neon Strip Night (RT Reflections & Point Lights)".to_string(),
                    duration_frames: 750,
                    warmup_frames: 60,
                    anchor_tag: "neon_strip_night".to_string(),
                },
                BenchSceneSpec {
                    index: 3,
                    id: "scene_04_interior_club".to_string(),
                    name: "Interior Club (GI Bounces & Crowd Skinning)".to_string(),
                    duration_frames: 600,
                    warmup_frames: 60,
                    anchor_tag: "interior_club".to_string(),
                },
                BenchSceneSpec {
                    index: 4,
                    id: "scene_05_wetlands_foliage".to_string(),
                    name: "Wetlands Foliage (Alpha-Test & Shadow Cascades)".to_string(),
                    duration_frames: 600,
                    warmup_frames: 60,
                    anchor_tag: "wetlands_foliage".to_string(),
                },
                BenchSceneSpec {
                    index: 5,
                    id: "scene_06_rain_storm_highway".to_string(),
                    name: "Rain Storm Highway (Particles, Puddles & SSR)".to_string(),
                    duration_frames: 750,
                    warmup_frames: 60,
                    anchor_tag: "rain_storm_highway".to_string(),
                },
                BenchSceneSpec {
                    index: 6,
                    id: "scene_07_aerial_pan".to_string(),
                    name: "Aerial City Pan (Draw-Call & LOD Ceiling)".to_string(),
                    duration_frames: 600,
                    warmup_frames: 60,
                    anchor_tag: "aerial_pan".to_string(),
                },
            ],
        }
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read bench script {}: {e}", path.display()))?;
        let script: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse bench script {}: {e}", path.display()))?;
        if script.scenes.is_empty() {
            return Err("benchmark script must contain at least one scene".to_string());
        }
        Ok(script)
    }

    /// Loads from `STRATA_BENCH_SCRIPT` if set, otherwise returns the default 7-scene circuit.
    pub fn load_from_env_or_default() -> Result<Self, String> {
        match std::env::var(BENCH_SCRIPT_ENV) {
            Ok(path) if !path.trim().is_empty() => Self::load_from_file(Path::new(path.trim())),
            _ => Ok(Self::default_seven_scene_circuit()),
        }
    }
}

/// Per-scene frame-time scorecard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneScorecard {
    pub scene_id: String,
    pub scene_name: String,
    pub frame_count: usize,
    pub avg_ms: f64,
    pub avg_fps: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub one_percent_low_fps: f64,
}

/// Full circuit scorecard aggregating all scenes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchCircuitReport {
    pub title: String,
    pub scenes: Vec<SceneScorecard>,
    pub overall_avg_fps: f64,
    pub overall_one_percent_low_fps: f64,
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((pct / 100.0) * (sorted.len().saturating_sub(1) as f64)).ceil() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Computes a deterministic scorecard from raw frame times in milliseconds.
pub fn compute_scene_scorecard(
    scene_id: &str,
    scene_name: &str,
    frame_times_ms: &[f64],
) -> SceneScorecard {
    let mut valid: Vec<f64> = frame_times_ms
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if valid.is_empty() {
        return SceneScorecard {
            scene_id: scene_id.to_string(),
            scene_name: scene_name.to_string(),
            frame_count: 0,
            avg_ms: 0.0,
            avg_fps: 0.0,
            p50_ms: 0.0,
            p99_ms: 0.0,
            one_percent_low_fps: 0.0,
        };
    }
    valid.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = valid.iter().sum();
    let avg_ms = sum / (valid.len() as f64);
    let p50_ms = percentile_sorted(&valid, 50.0);
    let p99_ms = percentile_sorted(&valid, 99.0);

    // 1% low FPS = average of the slowest 1% frames (at least 1 frame).
    let tail_count = (valid.len() / 100).max(1);
    let tail_sum: f64 = valid[valid.len() - tail_count..].iter().sum();
    let tail_avg_ms = tail_sum / (tail_count as f64);

    SceneScorecard {
        scene_id: scene_id.to_string(),
        scene_name: scene_name.to_string(),
        frame_count: valid.len(),
        avg_ms,
        avg_fps: 1000.0 / avg_ms,
        p50_ms,
        p99_ms,
        one_percent_low_fps: 1000.0 / tail_avg_ms,
    }
}

/// Aggregates per-scene scorecards into an overall circuit report.
pub fn build_circuit_report(title: &str, scenes: Vec<SceneScorecard>) -> BenchCircuitReport {
    let total_frames: usize = scenes.iter().map(|s| s.frame_count).sum();
    if total_frames == 0 {
        return BenchCircuitReport {
            title: title.to_string(),
            scenes,
            overall_avg_fps: 0.0,
            overall_one_percent_low_fps: 0.0,
        };
    }
    let weighted_ms: f64 = scenes
        .iter()
        .map(|s| s.avg_ms * (s.frame_count as f64))
        .sum::<f64>()
        / (total_frames as f64);
    let min_one_pct = scenes
        .iter()
        .filter(|s| s.frame_count > 0)
        .map(|s| s.one_percent_low_fps)
        .fold(f64::INFINITY, f64::min);

    BenchCircuitReport {
        title: title.to_string(),
        scenes,
        overall_avg_fps: if weighted_ms > 0.0 {
            1000.0 / weighted_ms
        } else {
            0.0
        },
        overall_one_percent_low_fps: if min_one_pct.is_finite() {
            min_one_pct
        } else {
            0.0
        },
    }
}

/// Renders a concise ASCII scorecard table for terminal output.
pub fn format_scorecard_table(report: &BenchCircuitReport) -> String {
    let mut out = format!("=== {} ===\n", report.title);
    out.push_str(&format!(
        "{:<28} {:>7} {:>8} {:>8} {:>8} {:>9}\n",
        "Scene", "Frames", "Avg FPS", "p50 ms", "p99 ms", "1% Low"
    ));
    for s in &report.scenes {
        out.push_str(&format!(
            "{:<28} {:>7} {:>8.1} {:>8.2} {:>8.2} {:>9.1}\n",
            s.scene_id, s.frame_count, s.avg_fps, s.p50_ms, s.p99_ms, s.one_percent_low_fps
        ));
    }
    out.push_str(&format!(
        "OVERALL: Avg {:.1} FPS | Worst-Scene 1% Low {:.1} FPS\n",
        report.overall_avg_fps, report.overall_one_percent_low_fps
    ));
    out
}

/// Executes all scenes in `script` using `step_frame(scene, frame_index)` and collects live frame times.
pub fn execute_circuit<F>(
    script: &BenchScript,
    max_frames_per_scene: Option<u32>,
    mut step_frame: F,
) -> BenchCircuitReport
where
    F: FnMut(&BenchSceneSpec, u32),
{
    let mut scorecards = Vec::with_capacity(script.scenes.len());
    for scene in &script.scenes {
        let warmup = max_frames_per_scene
            .map(|cap| scene.warmup_frames.min(cap / 4))
            .unwrap_or(scene.warmup_frames);
        let measured = max_frames_per_scene
            .map(|cap| scene.duration_frames.min(cap))
            .unwrap_or(scene.duration_frames)
            .max(1);
        for f in 0..warmup {
            step_frame(scene, f);
        }
        let mut frame_times_ms = Vec::with_capacity(measured as usize);
        for f in 0..measured {
            let t0 = Instant::now();
            step_frame(scene, warmup + f);
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            frame_times_ms.push(dt_ms.max(0.001));
        }
        scorecards.push(compute_scene_scorecard(
            &scene.id,
            &scene.name,
            &frame_times_ms,
        ));
    }
    build_circuit_report(&script.title, scorecards)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_circuit_has_seven_unique_scenes() {
        let script = BenchScript::default_seven_scene_circuit();
        assert_eq!(script.scenes.len(), 7);
        let ids: std::collections::HashSet<&str> =
            script.scenes.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids.len(), 7);
    }

    #[test]
    fn scorecard_computes_avg_p50_p99_and_one_percent_low() {
        let mut frames = vec![16.6667_f64; 99];
        frames.push(50.0); // 1% slowest frame -> 20 FPS
        let sc = compute_scene_scorecard("scene_01", "Beach", &frames);
        assert_eq!(sc.frame_count, 100);
        assert!((sc.p50_ms - 16.6667).abs() < 0.01);
        assert!((sc.p99_ms - 50.0).abs() < 0.01);
        assert!((sc.one_percent_low_fps - 20.0).abs() < 0.1);
        assert!(sc.avg_fps > 58.0 && sc.avg_fps < 60.0);
    }

    #[test]
    fn circuit_report_formats_table() {
        let s1 = compute_scene_scorecard("s1", "One", &[16.0, 16.0, 20.0]);
        let s2 = compute_scene_scorecard("s2", "Two", &[10.0, 10.0, 25.0]);
        let report = build_circuit_report("Test Circuit", vec![s1, s2]);
        let table = format_scorecard_table(&report);
        assert!(table.contains("Test Circuit"));
        assert!(table.contains("s1"));
        assert!(table.contains("s2"));
        assert!(table.contains("OVERALL:"));
    }
}
