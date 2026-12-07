//! Live-parity frame replay, `SetPredication` caller attribution,
//! referenced-memory capture trimming, dropped-pipeline / lost-bake logs,
//! texture slot comparison, and visual pixel-diff replay against Xbox references.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A single `SetPredication` call recorded with caller attribution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredicationAttribution {
    pub draw_index: u32,
    pub caller_rip: u64,
    pub caller_symbol: String,
    pub buffer_va: u64,
    pub aligned_offset: u64,
    pub op_equal_zero: bool,
}

/// Record of a dropped pipeline or lost decoration bake during replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayDiagnosticEvent {
    pub frame_index: u64,
    pub kind: String, // "dropped_pipeline" | "lost_bake" | "retranslated_shader"
    pub name: String,
    pub detail: String,
}

/// Memory range captured in a frame recording.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedMemoryRange {
    pub guest_va: u64,
    pub size_bytes: u64,
    pub referenced: bool,
}

/// Texture descriptor slot snapshot for live-vs-replay comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureSlotSnapshot {
    pub slot: u32,
    pub guest_va: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u16,
}

/// Difference between two texture slot snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureSlotDiff {
    pub slot: u32,
    pub expected: Option<TextureSlotSnapshot>,
    pub actual: Option<TextureSlotSnapshot>,
}

/// Summary of visual pixel-diff against an Xbox reference RGBA8 frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisualDiffReport {
    pub width: u32,
    pub height: u32,
    pub total_pixels: usize,
    pub mismatched_pixels: usize,
    pub mismatch_ratio: f64,
    pub max_channel_delta: u8,
    pub psnr_db: f64,
    pub passed: bool,
}

/// Serializable live-parity replay capture bundle.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameReplayCapture {
    pub frame_index: u64,
    pub live_parity_retranslate: bool,
    pub predications: Vec<PredicationAttribution>,
    pub memory_ranges: Vec<CapturedMemoryRange>,
    pub diagnostics: Vec<ReplayDiagnosticEvent>,
    pub texture_slots: Vec<TextureSlotSnapshot>,
}

impl FrameReplayCapture {
    /// Trims unreferenced memory ranges from the capture, returning bytes saved.
    pub fn trim_unreferenced_memory(&mut self) -> u64 {
        let mut saved = 0u64;
        self.memory_ranges.retain(|r| {
            if r.referenced {
                true
            } else {
                saved = saved.saturating_add(r.size_bytes);
                false
            }
        });
        saved
    }

    /// Returns unique `SetPredication` callers sorted by caller RIP.
    pub fn unique_predication_callers(&self) -> Vec<(u64, String, usize)> {
        let mut counts: BTreeMap<u64, (String, usize)> = BTreeMap::new();
        for p in &self.predications {
            let entry = counts
                .entry(p.caller_rip)
                .or_insert_with(|| (p.caller_symbol.clone(), 0));
            entry.1 += 1;
        }
        counts
            .into_iter()
            .map(|(rip, (sym, count))| (rip, sym, count))
            .collect()
    }
}

/// Compares expected (live) vs actual (replayed) texture slots.
pub fn diff_texture_slots(
    expected: &[TextureSlotSnapshot],
    actual: &[TextureSlotSnapshot],
) -> Vec<TextureSlotDiff> {
    let exp_map: BTreeMap<u32, &TextureSlotSnapshot> =
        expected.iter().map(|s| (s.slot, s)).collect();
    let act_map: BTreeMap<u32, &TextureSlotSnapshot> = actual.iter().map(|s| (s.slot, s)).collect();
    let all_slots: BTreeSet<u32> = exp_map.keys().chain(act_map.keys()).copied().collect();

    let mut diffs = Vec::new();
    for slot in all_slots {
        let e = exp_map.get(&slot).copied();
        let a = act_map.get(&slot).copied();
        if e != a {
            diffs.push(TextureSlotDiff {
                slot,
                expected: e.cloned(),
                actual: a.cloned(),
            });
        }
    }
    diffs
}

/// Computes a pixel-by-pixel visual diff between two RGBA8 buffers.
///
/// `channel_tolerance` is the maximum per-channel absolute difference ignored as rounding noise.
/// `max_mismatch_ratio` is the maximum fraction of mismatched pixels allowed for `passed == true`.
pub fn compare_rgba8_frames(
    width: u32,
    height: u32,
    reference_rgba: &[u8],
    actual_rgba: &[u8],
    channel_tolerance: u8,
    max_mismatch_ratio: f64,
) -> Result<VisualDiffReport, String> {
    let total_pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "image dimensions overflow".to_string())?;
    let expected_bytes = total_pixels
        .checked_mul(4)
        .ok_or_else(|| "image byte size overflow".to_string())?;
    if reference_rgba.len() != expected_bytes || actual_rgba.len() != expected_bytes {
        return Err(format!(
            "RGBA8 buffer size mismatch: expected {expected_bytes} bytes, got ref={} actual={}",
            reference_rgba.len(),
            actual_rgba.len()
        ));
    }

    let mut mismatched_pixels = 0usize;
    let mut max_channel_delta = 0u8;
    let mut mse_sum = 0.0_f64;

    for i in 0..total_pixels {
        let base = i * 4;
        let mut px_diff = 0u8;
        for c in 0..4 {
            let d = reference_rgba[base + c].abs_diff(actual_rgba[base + c]);
            px_diff = px_diff.max(d);
            let df = d as f64;
            mse_sum += df * df;
        }
        max_channel_delta = max_channel_delta.max(px_diff);
        if px_diff > channel_tolerance {
            mismatched_pixels += 1;
        }
    }

    let mismatch_ratio = if total_pixels > 0 {
        (mismatched_pixels as f64) / (total_pixels as f64)
    } else {
        0.0
    };
    let mse = if expected_bytes > 0 {
        mse_sum / (expected_bytes as f64)
    } else {
        0.0
    };
    let psnr_db = if mse <= 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
    };

    Ok(VisualDiffReport {
        width,
        height,
        total_pixels,
        mismatched_pixels,
        mismatch_ratio,
        max_channel_delta,
        psnr_db,
        passed: mismatch_ratio <= max_mismatch_ratio,
    })
}

/// Regional peak-diff probe entry for `replay compare-xbox`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionalPeakDiff {
    pub tile_x: u32,
    pub tile_y: u32,
    pub max_delta: u8,
    pub mean_delta: f64,
    pub matching_commands: Vec<String>,
}

/// Summary of `replay compare-xbox` HTML diff + regional peak-diff probe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XboxCompareReport {
    pub width: u32,
    pub height: u32,
    pub psnr_db: f64,
    pub mismatched_pixels: u64,
    pub max_channel_delta: u8,
    pub peak_regions: Vec<RegionalPeakDiff>,
    pub html_report: String,
}

/// Computes an HTML side-by-side diff and regional peak-diff command-log probe between
/// an Xbox reference RGBA8 frame and a Strata RGBA8 frame.
pub fn compare_xbox_frames(
    width: u32,
    height: u32,
    xbox_rgba: &[u8],
    strata_rgba: &[u8],
    cmd_log_lines: &[String],
    xbox_label: &str,
    strata_label: &str,
) -> Result<XboxCompareReport, String> {
    let base = compare_rgba8_frames(width, height, xbox_rgba, strata_rgba, 2, 0.01)?;
    let tile_size = 64u32;
    let tiles_x = width.div_ceil(tile_size).max(1);
    let tiles_y = height.div_ceil(tile_size).max(1);
    let mut regions = Vec::new();

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let x0 = tx * tile_size;
            let y0 = ty * tile_size;
            let x1 = (x0 + tile_size).min(width);
            let y1 = (y0 + tile_size).min(height);
            let mut max_d = 0u8;
            let mut sum_d = 0u64;
            let mut count = 0u64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let idx = ((y * width + x) * 4) as usize;
                    let dr = xbox_rgba[idx].abs_diff(strata_rgba[idx]);
                    let dg = xbox_rgba[idx + 1].abs_diff(strata_rgba[idx + 1]);
                    let db = xbox_rgba[idx + 2].abs_diff(strata_rgba[idx + 2]);
                    let d = dr.max(dg).max(db);
                    max_d = max_d.max(d);
                    sum_d += d as u64;
                    count += 1;
                }
            }
            if max_d > 0 {
                let needle = format!("({x0},{y0})");
                let matching_commands: Vec<String> = cmd_log_lines
                    .iter()
                    .filter(|l| l.contains(&needle) || l.contains("Draw") || l.contains("Dispatch"))
                    .take(5)
                    .cloned()
                    .collect();
                regions.push(RegionalPeakDiff {
                    tile_x: tx,
                    tile_y: ty,
                    max_delta: max_d,
                    mean_delta: if count > 0 {
                        sum_d as f64 / count as f64
                    } else {
                        0.0
                    },
                    matching_commands,
                });
            }
        }
    }
    regions.sort_by(|a, b| b.max_delta.cmp(&a.max_delta));
    regions.truncate(8);

    let mut rows_html = String::new();
    for r in &regions {
        rows_html.push_str(&format!(
            "<tr><td>({}, {})</td><td>{}</td><td>{:.2}</td><td>{}</td></tr>\n",
            r.tile_x,
            r.tile_y,
            r.max_delta,
            r.mean_delta,
            r.matching_commands.join("<br/>")
        ));
    }
    let html_report = format!(
        "<!doctype html><html><head><meta charset='utf-8'><title>Strata vs Xbox Diff</title>\
<style>body{{font-family:sans-serif;background:#111;color:#eee;padding:16px}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #444;padding:6px;text-align:left}}</style></head>\
<body><h1>Strata vs Xbox Reference Diff</h1>\
<p>Xbox: <code>{xbox_label}</code> | Strata: <code>{strata_label}</code> | {width}x{height} | PSNR: {:.2} dB | Mismatched: {} | Max delta: {}</p>\
<h2>Regional Peak-Diff Command Probe</h2>\
<table><thead><tr><th>Tile</th><th>Max Delta</th><th>Mean Delta</th><th>Candidate Commands</th></tr></thead><tbody>{rows_html}</tbody></table>\
</body></html>",
        base.psnr_db, base.mismatched_pixels, base.max_channel_delta
    );

    Ok(XboxCompareReport {
        width,
        height,
        psnr_db: base.psnr_db,
        mismatched_pixels: base.mismatched_pixels as u64,
        max_channel_delta: base.max_channel_delta,
        peak_regions: regions,
        html_report,
    })
}

/// Parses a binary P6 PPM image into `(width, height, rgba8)` for `replay compare-xbox`.
pub fn parse_ppm_p6(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut pos = 0usize;
    let next_token = |pos: &mut usize| -> Result<String, String> {
        while *pos < bytes.len() {
            if bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
            } else if bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            } else {
                break;
            }
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if start == *pos {
            return Err("unexpected EOF in PPM header".into());
        }
        String::from_utf8(bytes[start..*pos].to_vec()).map_err(|e| e.to_string())
    };
    let magic = next_token(&mut pos)?;
    if magic != "P6" {
        return Err(format!("expected P6 PPM, got {magic}"));
    }
    let width: u32 = next_token(&mut pos)?
        .parse()
        .map_err(|_| "invalid PPM width")?;
    let height: u32 = next_token(&mut pos)?
        .parse()
        .map_err(|_| "invalid PPM height")?;
    let maxval: u32 = next_token(&mut pos)?
        .parse()
        .map_err(|_| "invalid PPM maxval")?;
    if maxval != 255 {
        return Err(format!("unsupported PPM maxval {maxval}"));
    }
    if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let rgb_len = (width as usize) * (height as usize) * 3;
    if bytes.len() < pos + rgb_len {
        return Err("truncated PPM pixel payload".into());
    }
    let mut rgba = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for chunk in bytes[pos..pos + rgb_len].chunks_exact(3) {
        rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
    }
    Ok((width, height, rgba))
}

/// Environment variable enabling stepwise replay failure diagnostics (`STRATA_REPLAY_STEPWISE=<n>`, Item 7.5).
pub const REPLAY_STEPWISE_ENV: &str = "STRATA_REPLAY_STEPWISE";

/// Parses `STRATA_REPLAY_STEPWISE` into a positive step size (`>= 1`) if enabled (Item 7.5).
#[allow(dead_code)]
pub fn parse_replay_stepwise_env() -> Option<usize> {
    let raw = std::env::var(REPLAY_STEPWISE_ENV).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
        return None;
    }
    trimmed.parse::<usize>().ok().filter(|&n| n >= 1)
}

/// Outcome of a stepwise replay submission run (Item 7.5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepwiseReplayResult {
    pub total_parts: usize,
    pub step_size: usize,
    pub batches_succeeded: usize,
    /// `[start, end)` range of the failing batch if a GPU hang/fault occurred.
    pub failing_range: Option<(usize, usize)>,
    pub error: Option<String>,
}

/// Submits replay contents `step_size` parts at a time to pinpoint the exact failing command group (Item 7.5).
#[allow(dead_code)]
pub fn run_stepwise_replay<F>(
    total_parts: usize,
    step_size: usize,
    mut submit_batch: F,
) -> StepwiseReplayResult
where
    F: FnMut(usize, usize) -> Result<(), String>,
{
    let step = step_size.max(1);
    let mut batches_succeeded = 0usize;
    let mut start = 0usize;
    while start < total_parts {
        let end = (start + step).min(total_parts);
        if let Err(err) = submit_batch(start, end) {
            return StepwiseReplayResult {
                total_parts,
                step_size: step,
                batches_succeeded,
                failing_range: Some((start, end)),
                error: Some(err),
            };
        }
        batches_succeeded += 1;
        start = end;
    }
    StepwiseReplayResult {
        total_parts,
        step_size: step,
        batches_succeeded,
        failing_range: None,
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stepwise_replay_pinpoints_failing_command_group() {
        let ok = run_stepwise_replay(10, 4, |_s, _e| Ok(()));
        assert!(ok.failing_range.is_none());
        assert_eq!(ok.batches_succeeded, 3);

        let fail = run_stepwise_replay(10, 3, |s, e| {
            if s <= 6 && 6 < e {
                Err("VK_ERROR_DEVICE_LOST at part 6".into())
            } else {
                Ok(())
            }
        });
        assert_eq!(fail.batches_succeeded, 2);
        assert_eq!(fail.failing_range, Some((6, 9)));
        assert!(fail.error.unwrap().contains("part 6"));
    }

    #[test]
    fn capture_trims_unreferenced_memory_and_attributes_predication() {
        let mut cap = FrameReplayCapture {
            frame_index: 42,
            live_parity_retranslate: true,
            predications: vec![
                PredicationAttribution {
                    draw_index: 10,
                    caller_rip: 0x1400_1000,
                    caller_symbol: "RenderOpaque".to_string(),
                    buffer_va: 0x2000_0000,
                    aligned_offset: 0,
                    op_equal_zero: true,
                },
                PredicationAttribution {
                    draw_index: 11,
                    caller_rip: 0x1400_1000,
                    caller_symbol: "RenderOpaque".to_string(),
                    buffer_va: 0x2000_0000,
                    aligned_offset: 8,
                    op_equal_zero: true,
                },
            ],
            memory_ranges: vec![
                CapturedMemoryRange {
                    guest_va: 0x1000,
                    size_bytes: 4096,
                    referenced: true,
                },
                CapturedMemoryRange {
                    guest_va: 0x2000,
                    size_bytes: 65536,
                    referenced: false,
                },
            ],
            diagnostics: vec![],
            texture_slots: vec![],
        };

        let saved = cap.trim_unreferenced_memory();
        assert_eq!(saved, 65536);
        assert_eq!(cap.memory_ranges.len(), 1);

        let callers = cap.unique_predication_callers();
        assert_eq!(callers, vec![(0x1400_1000, "RenderOpaque".to_string(), 2)]);
    }

    #[test]
    fn texture_slot_diff_detects_missing_and_changed_slots() {
        let exp = vec![
            TextureSlotSnapshot {
                slot: 0,
                guest_va: 0x1000,
                format: 28,
                width: 1024,
                height: 1024,
                mip_levels: 10,
            },
            TextureSlotSnapshot {
                slot: 1,
                guest_va: 0x2000,
                format: 71,
                width: 512,
                height: 512,
                mip_levels: 9,
            },
        ];
        let act = vec![TextureSlotSnapshot {
            slot: 0,
            guest_va: 0x1000,
            format: 28,
            width: 1024,
            height: 1024,
            mip_levels: 10,
        }];
        let diffs = diff_texture_slots(&exp, &act);
        assert_eq!(diffs.len(), 1);
        assert_eq!(diffs[0].slot, 1);
        assert!(diffs[0].actual.is_none());
    }

    #[test]
    fn visual_diff_reports_exact_match_and_mismatch() {
        let ref_buf = vec![100u8, 150, 200, 255, 10, 20, 30, 255];
        let mut act_buf = ref_buf.clone();
        let exact = compare_rgba8_frames(2, 1, &ref_buf, &act_buf, 1, 0.01).unwrap();
        assert!(exact.passed);
        assert_eq!(exact.mismatched_pixels, 0);
        assert!(exact.psnr_db.is_infinite());

        act_buf[0] = 200; // delta 100 on pixel 0
        let diff = compare_rgba8_frames(2, 1, &ref_buf, &act_buf, 2, 0.1).unwrap();
        assert!(!diff.passed);
        assert_eq!(diff.mismatched_pixels, 1);
        assert_eq!(diff.max_channel_delta, 100);
        assert!(diff.psnr_db < 30.0);
    }
}
