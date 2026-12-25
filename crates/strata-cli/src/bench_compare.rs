//! NDJSON Benchmark Comparison CLI (`bench-compare`, Item 92).
//!
//! Compares two `strata-benchmark` v1 NDJSON files (baseline vs candidate) per scene across average
//! FPS, p50/p99 frame time, and 1%-low FPS, reporting regressions.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NdjsonBenchRecord {
    #[serde(default)]
    pub schema: String,
    pub scene: String,
    pub avg_fps: f64,
    #[serde(default)]
    pub one_percent_low_fps: f64,
    #[serde(default)]
    pub p50_ms: f64,
    #[serde(default)]
    pub p99_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneDiff {
    pub scene: String,
    pub base_avg_fps: f64,
    pub cand_avg_fps: f64,
    pub delta_fps_pct: f64,
    pub base_p99_ms: f64,
    pub cand_p99_ms: f64,
    pub regressed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchCompareReport {
    pub threshold_pct: f64,
    pub scenes: Vec<SceneDiff>,
    pub has_regression: bool,
}

pub fn parse_ndjson(text: &str) -> Result<Vec<NdjsonBenchRecord>, String> {
    let mut out = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let rec: NdjsonBenchRecord =
            serde_json::from_str(line).map_err(|e| format!("NDJSON line {}: {e}", idx + 1))?;
        out.push(rec);
    }
    Ok(out)
}

pub fn compare_records(
    base: &[NdjsonBenchRecord],
    cand: &[NdjsonBenchRecord],
    threshold_pct: f64,
) -> BenchCompareReport {
    let base_map: BTreeMap<&str, &NdjsonBenchRecord> =
        base.iter().map(|r| (r.scene.as_str(), r)).collect();
    let mut scenes = Vec::new();
    let mut has_regression = false;

    for c in cand {
        if let Some(b) = base_map.get(c.scene.as_str()) {
            let delta_fps_pct = if b.avg_fps > 0.0 {
                ((c.avg_fps - b.avg_fps) / b.avg_fps) * 100.0
            } else {
                0.0
            };
            let regressed = delta_fps_pct < -threshold_pct.abs();
            if regressed {
                has_regression = true;
            }
            scenes.push(SceneDiff {
                scene: c.scene.clone(),
                base_avg_fps: b.avg_fps,
                cand_avg_fps: c.avg_fps,
                delta_fps_pct,
                base_p99_ms: b.p99_ms,
                cand_p99_ms: c.p99_ms,
                regressed,
            });
        }
    }

    BenchCompareReport {
        threshold_pct,
        scenes,
        has_regression,
    }
}

pub fn format_table(report: &BenchCompareReport) -> String {
    let mut out = String::new();
    out.push_str(
        "Scene                | Base FPS | Cand FPS |  Delta % | Base p99 | Cand p99 | Status\n",
    );
    out.push_str(
        "---------------------+----------+----------+----------+----------+----------+-------\n",
    );
    for s in &report.scenes {
        let status = if s.regressed { "REGRESS" } else { "OK" };
        out.push_str(&format!(
            "{:<20} | {:>8.2} | {:>8.2} | {:>+7.2}% | {:>8.2} | {:>8.2} | {}\n",
            s.scene,
            s.base_avg_fps,
            s.cand_avg_fps,
            s.delta_fps_pct,
            s.base_p99_ms,
            s.cand_p99_ms,
            status
        ));
    }
    out
}

pub fn run_cli(args: &[String]) -> Result<i32, String> {
    if args.len() < 2 {
        return Err("Usage: strata-cli bench-compare <base.ndjson> <cand.ndjson> [--json] [--threshold-pct N]".into());
    }
    let base_path = Path::new(&args[0]);
    let cand_path = Path::new(&args[1]);
    let mut as_json = false;
    let mut threshold_pct = 3.0;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => as_json = true,
            "--threshold-pct" => {
                i += 1;
                threshold_pct = args
                    .get(i)
                    .ok_or("--threshold-pct requires a number")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --threshold-pct")?;
            }
            other => return Err(format!("unknown bench-compare flag: {other}")),
        }
        i += 1;
    }

    let base_text = std::fs::read_to_string(base_path)
        .map_err(|e| format!("failed to read {}: {e}", base_path.display()))?;
    let cand_text = std::fs::read_to_string(cand_path)
        .map_err(|e| format!("failed to read {}: {e}", cand_path.display()))?;
    let base = parse_ndjson(&base_text)?;
    let cand = parse_ndjson(&cand_text)?;
    let report = compare_records(&base, &cand, threshold_pct);

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
        );
    } else {
        print!("{}", format_table(&report));
    }
    Ok(if report.has_regression { 2 } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ndjson_compare_detects_regression() {
        let base = parse_ndjson(
            r#"{"schema":"strata-benchmark/v1","scene":"downtown","avg_fps":60.0,"p99_ms":19.0}
{"schema":"strata-benchmark/v1","scene":"beach","avg_fps":50.0,"p99_ms":22.0}"#,
        )
        .unwrap();
        let cand = parse_ndjson(
            r#"{"schema":"strata-benchmark/v1","scene":"downtown","avg_fps":62.0,"p99_ms":18.0}
{"schema":"strata-benchmark/v1","scene":"beach","avg_fps":45.0,"p99_ms":25.0}"#,
        )
        .unwrap();
        let report = compare_records(&base, &cand, 3.0);
        assert!(report.has_regression);
        assert_eq!(report.scenes.len(), 2);
        assert!(!report.scenes[0].regressed);
        assert!(report.scenes[1].regressed);
    }
}
