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

/// Fixed binary contract magic for Strata single-pass offline Vulkan+Slang compute replay
/// (analogous to `VKRCAS01`, using SPIR-V instead of DX12 root signature + DXBC).
pub const SINGLE_PASS_REPLAY_MAGIC: &[u8; 8] = b"STRC01\0\0";
pub const SINGLE_PASS_REPLAY_VERSION: u32 = 1;
pub const SINGLE_PASS_MIN_DIM: u32 = 8;
pub const SINGLE_PASS_MAX_DIM: u32 = 4096;
pub const SINGLE_PASS_MAX_PIXELS: usize = 4096 * 2160;
const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Deterministic 128-bit digest (two independent FNV-1a lanes) for replay payload integrity.
fn replay_digest_128(bytes: &[u8]) -> [u8; 16] {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x8422_2325_cbf2_9ce4u64;
    for (i, &b) in bytes.iter().enumerate() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= u64::from(b).wrapping_add((i as u64) & 0xff);
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3).rotate_left(7);
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&h1.to_le_bytes());
    out[8..].copy_from_slice(&h2.to_le_bytes());
    out
}

fn validate_rgba16f_dims(width: u32, height: u32) -> Result<usize, String> {
    if !(SINGLE_PASS_MIN_DIM..=SINGLE_PASS_MAX_DIM).contains(&width)
        || !(SINGLE_PASS_MIN_DIM..=SINGLE_PASS_MAX_DIM).contains(&height)
    {
        return Err(format!(
            "dimensions {width}x{height} outside {SINGLE_PASS_MIN_DIM}..={SINGLE_PASS_MAX_DIM}"
        ));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "dimension product overflow".to_string())?;
    if pixels > SINGLE_PASS_MAX_PIXELS {
        return Err(format!(
            "pixel count {pixels} exceeds max {SINGLE_PASS_MAX_PIXELS}"
        ));
    }
    pixels
        .checked_mul(8)
        .ok_or_else(|| "RGBA16F byte size overflow".to_string())
}

fn is_uniform_rgba16f(bytes: &[u8]) -> bool {
    let Some(first) = bytes.get(..8) else {
        return true;
    };
    bytes.chunks_exact(8).all(|px| px == first)
}

/// Offline single-pass Vulkan+Slang compute replay contract (`STRC01`).
///
/// Captures four push/uniform constants, dispatch dimensions, SPIR-V bytecode,
/// complete single-sample single-mip 2D RGBA16F input, and non-uniform expected
/// RGBA16F output, protected by a 128-bit integrity digest.
#[derive(Debug, Clone, PartialEq)]
pub struct SinglePassReplayContract {
    pub width: u32,
    pub height: u32,
    pub dispatch_groups: [u32; 3],
    pub constants: [f32; 4],
    pub shader_spirv: Vec<u32>,
    pub input_rgba16f: Vec<u8>,
    pub expected_output_rgba16f: Vec<u8>,
}

impl SinglePassReplayContract {
    /// Validates every contract invariant before encoding or execution.
    pub fn validate(&self) -> Result<(), String> {
        let expected_bytes = validate_rgba16f_dims(self.width, self.height)?;
        if self.dispatch_groups.contains(&0) {
            return Err("dispatch_groups must be non-zero in all axes".into());
        }
        if self.constants.iter().any(|c| !c.is_finite()) {
            return Err("replay constants must all be finite".into());
        }
        if self.shader_spirv.len() < 5 || self.shader_spirv[0] != SPIRV_MAGIC {
            return Err("shader_spirv must start with valid SPIR-V magic".into());
        }
        if self.input_rgba16f.len() != expected_bytes {
            return Err(format!(
                "input RGBA16F size mismatch: expected {expected_bytes}, got {}",
                self.input_rgba16f.len()
            ));
        }
        if self.expected_output_rgba16f.len() != expected_bytes {
            return Err(format!(
                "expected output RGBA16F size mismatch: expected {expected_bytes}, got {}",
                self.expected_output_rgba16f.len()
            ));
        }
        if is_uniform_rgba16f(&self.expected_output_rgba16f) {
            return Err("uniform expected output reference is rejected".into());
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let header_and_body = 8
            + 4
            + 8
            + 12
            + 16
            + 4
            + self.shader_spirv.len() * 4
            + self.input_rgba16f.len()
            + self.expected_output_rgba16f.len();
        let mut out = Vec::with_capacity(header_and_body + 16);
        out.extend_from_slice(SINGLE_PASS_REPLAY_MAGIC);
        out.extend_from_slice(&SINGLE_PASS_REPLAY_VERSION.to_le_bytes());
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        for g in self.dispatch_groups {
            out.extend_from_slice(&g.to_le_bytes());
        }
        for c in self.constants {
            out.extend_from_slice(&c.to_bits().to_le_bytes());
        }
        out.extend_from_slice(&(self.shader_spirv.len() as u32).to_le_bytes());
        for &w in &self.shader_spirv {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&self.input_rgba16f);
        out.extend_from_slice(&self.expected_output_rgba16f);
        let digest = replay_digest_128(&out);
        out.extend_from_slice(&digest);
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        const MIN_LEN: usize = 8 + 4 + 8 + 12 + 16 + 4 + 16;
        if bytes.len() < MIN_LEN {
            return Err("truncated STRC01 replay contract".into());
        }
        let body_len = bytes.len() - 16;
        let expected_digest = replay_digest_128(&bytes[..body_len]);
        if bytes[body_len..] != expected_digest {
            return Err("STRC01 checksum mismatch".into());
        }
        if &bytes[..8] != SINGLE_PASS_REPLAY_MAGIC {
            return Err("invalid STRC01 magic".into());
        }
        let mut cur = 8usize;
        let read_u32 = |c: &mut usize| -> Result<u32, String> {
            let slice = bytes
                .get(*c..*c + 4)
                .ok_or_else(|| "truncated STRC01 header".to_string())?;
            *c += 4;
            Ok(u32::from_le_bytes(slice.try_into().unwrap()))
        };
        let version = read_u32(&mut cur)?;
        if version != SINGLE_PASS_REPLAY_VERSION {
            return Err(format!("unsupported STRC01 version {version}"));
        }
        let width = read_u32(&mut cur)?;
        let height = read_u32(&mut cur)?;
        let img_bytes = validate_rgba16f_dims(width, height)?;
        let dispatch_groups = [
            read_u32(&mut cur)?,
            read_u32(&mut cur)?,
            read_u32(&mut cur)?,
        ];
        let constants = [
            f32::from_bits(read_u32(&mut cur)?),
            f32::from_bits(read_u32(&mut cur)?),
            f32::from_bits(read_u32(&mut cur)?),
            f32::from_bits(read_u32(&mut cur)?),
        ];
        let spv_words = read_u32(&mut cur)? as usize;
        let spv_bytes = spv_words
            .checked_mul(4)
            .ok_or_else(|| "SPIR-V length overflow".to_string())?;
        let end_spv = cur
            .checked_add(spv_bytes)
            .ok_or_else(|| "SPIR-V offset overflow".to_string())?;
        let spv_raw = bytes
            .get(cur..end_spv)
            .ok_or_else(|| "truncated SPIR-V payload".to_string())?;
        cur = end_spv;
        let shader_spirv: Vec<u32> = spv_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let end_in = cur
            .checked_add(img_bytes)
            .ok_or_else(|| "input image offset overflow".to_string())?;
        let input_rgba16f = bytes
            .get(cur..end_in)
            .ok_or_else(|| "truncated input RGBA16F payload".to_string())?
            .to_vec();
        cur = end_in;
        let end_out = cur
            .checked_add(img_bytes)
            .ok_or_else(|| "output image offset overflow".to_string())?;
        let expected_output_rgba16f = bytes
            .get(cur..end_out)
            .ok_or_else(|| "truncated expected output RGBA16F payload".to_string())?
            .to_vec();
        cur = end_out;
        if cur != body_len {
            return Err("unexpected trailing bytes in STRC01 replay contract".into());
        }
        let contract = Self {
            width,
            height,
            dispatch_groups,
            constants,
            shader_spirv,
            input_rgba16f,
            expected_output_rgba16f,
        };
        contract.validate()?;
        Ok(contract)
    }
}

/// Dispatch order for a single counterbalanced block (`ABBA` or `BAAB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReplayOrder {
    Abba,
    Baab,
}

/// Generates an even sequence of alternating `ABBA` / `BAAB` replay blocks.
pub fn generate_abba_baab_blocks(num_blocks: usize) -> Result<Vec<(usize, ReplayOrder)>, String> {
    if num_blocks < 2 || !num_blocks.is_multiple_of(2) {
        return Err(format!(
            "block count must be even and >= 2, got {num_blocks}"
        ));
    }
    Ok((0..num_blocks)
        .map(|i| {
            let order = if i % 2 == 0 {
                ReplayOrder::Abba
            } else {
                ReplayOrder::Baab
            };
            (i, order)
        })
        .collect())
}

/// One paired GPU timing sample comparing baseline `A` against candidate `B`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedReplaySample {
    pub block: usize,
    pub order: ReplayOrder,
    pub a_ns: u64,
    pub b_ns: u64,
    pub output_exact: bool,
}

/// Vendor-agnostic GPU clock and VRAM screening telemetry (no CUDA/NVML requirement).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplayTelemetry {
    pub clock_imbalance_p95_pct: Option<f64>,
    pub clock_range_pct: Option<f64>,
    pub vram_usage_ratio: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReplayVerdict {
    PassFaster,
    PassSlower,
    Noise,
    Inconclusive(String),
    RejectedOutputMismatch,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayControlReport {
    pub blocks: usize,
    pub aa_p95_abs_delta_ns: f64,
    pub median_paired_delta_ns: f64,
    pub abba_median_delta_ns: f64,
    pub baab_median_delta_ns: f64,
    pub all_outputs_exact: bool,
    pub verdict: ReplayVerdict,
}

fn median_sorted(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

fn p95_abs(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    for v in values.iter_mut() {
        *v = v.abs();
    }
    values.sort_by(f64::total_cmp);
    let idx = ((values.len() - 1) as f64 * 0.95).ceil() as usize;
    values[idx.min(values.len() - 1)]
}

/// Evaluates an identical-code A/A control phase and a counterbalanced ABBA/BAAB
/// A/B phase using the screening rules from `gpu-replay.md`:
/// - Any output mismatch immediately invalidates timing.
/// - Fewer than 8 blocks, odd block count, missing telemetry, clock imbalance >= 2%
///   at p95, clock range >= 10%, or VRAM usage >= 90% yield `Inconclusive`.
/// - Both order medians must clear the A/A p95 absolute noise floor in the same direction.
pub fn evaluate_replay_control(
    aa_samples: &[PairedReplaySample],
    ab_samples: &[PairedReplaySample],
    telemetry: ReplayTelemetry,
) -> ReplayControlReport {
    let all_outputs_exact = aa_samples
        .iter()
        .chain(ab_samples.iter())
        .all(|s| s.output_exact);
    let mut aa_abs: Vec<f64> = aa_samples
        .iter()
        .map(|s| s.b_ns as f64 - s.a_ns as f64)
        .collect();
    let aa_p95_abs_delta_ns = p95_abs(&mut aa_abs);

    let mut all_deltas: Vec<f64> = ab_samples
        .iter()
        .map(|s| s.b_ns as f64 - s.a_ns as f64)
        .collect();
    let mut abba_deltas: Vec<f64> = ab_samples
        .iter()
        .filter(|s| s.order == ReplayOrder::Abba)
        .map(|s| s.b_ns as f64 - s.a_ns as f64)
        .collect();
    let mut baab_deltas: Vec<f64> = ab_samples
        .iter()
        .filter(|s| s.order == ReplayOrder::Baab)
        .map(|s| s.b_ns as f64 - s.a_ns as f64)
        .collect();

    let median_paired_delta_ns = median_sorted(&mut all_deltas);
    let abba_median_delta_ns = median_sorted(&mut abba_deltas);
    let baab_median_delta_ns = median_sorted(&mut baab_deltas);

    let verdict = if !all_outputs_exact {
        ReplayVerdict::RejectedOutputMismatch
    } else if ab_samples.len() < 8 || !ab_samples.len().is_multiple_of(2) || aa_samples.len() < 2 {
        ReplayVerdict::Inconclusive("need even >= 8 A/B blocks and >= 2 A/A blocks".into())
    } else if abba_deltas.is_empty() || baab_deltas.is_empty() {
        ReplayVerdict::Inconclusive("both ABBA and BAAB order blocks are required".into())
    } else if let Some(reason) = match (
        telemetry.clock_imbalance_p95_pct,
        telemetry.clock_range_pct,
        telemetry.vram_usage_ratio,
    ) {
        (None, _, _) | (_, None, _) | (_, _, None) => {
            Some("missing GPU clock or VRAM telemetry".to_string())
        }
        (Some(imbal), _, _) if !imbal.is_finite() || imbal >= 2.0 => {
            Some(format!("clock imbalance p95 {imbal:.2}% >= 2.00%"))
        }
        (_, Some(range), _) if !range.is_finite() || range >= 10.0 => {
            Some(format!("clock range {range:.2}% >= 10.00%"))
        }
        (_, _, Some(vram)) if !vram.is_finite() || vram >= 0.90 => {
            Some(format!("VRAM usage {:.1}% >= 90.0%", vram * 100.0))
        }
        _ => None,
    } {
        ReplayVerdict::Inconclusive(reason)
    } else if abba_median_delta_ns < -aa_p95_abs_delta_ns
        && baab_median_delta_ns < -aa_p95_abs_delta_ns
    {
        ReplayVerdict::PassFaster
    } else if abba_median_delta_ns > aa_p95_abs_delta_ns
        && baab_median_delta_ns > aa_p95_abs_delta_ns
    {
        ReplayVerdict::PassSlower
    } else {
        ReplayVerdict::Noise
    };

    ReplayControlReport {
        blocks: ab_samples.len(),
        aa_p95_abs_delta_ns,
        median_paired_delta_ns,
        abba_median_delta_ns,
        baab_median_delta_ns,
        all_outputs_exact,
        verdict,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_contract() -> SinglePassReplayContract {
        let len = 8 * 8 * 8;
        let input_rgba16f: Vec<u8> = (0..len).map(|i| (i * 13) as u8).collect();
        let mut expected_output_rgba16f: Vec<u8> = (0..len).map(|i| (i * 17 + 1) as u8).collect();
        expected_output_rgba16f[0] ^= 0xFF;
        SinglePassReplayContract {
            width: 8,
            height: 8,
            dispatch_groups: [1, 1, 1],
            constants: [0.5, 0.25, 0.0, 1.0],
            shader_spirv: vec![SPIRV_MAGIC, 0x0001_0000, 0, 1, 0],
            input_rgba16f,
            expected_output_rgba16f,
        }
    }

    #[test]
    fn single_pass_contract_roundtrips_and_rejects_invalid_payloads() {
        let c = sample_contract();
        let bytes = c.encode().unwrap();
        assert_eq!(SinglePassReplayContract::decode(&bytes).unwrap(), c);

        // Bit flip caught by checksum.
        let mut corrupt = bytes.clone();
        corrupt[30] ^= 1;
        assert!(SinglePassReplayContract::decode(&corrupt).is_err());

        // Trailing extra byte rejected.
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(SinglePassReplayContract::decode(&extra).is_err());

        // Uniform output rejected.
        let mut uniform = c.clone();
        uniform.expected_output_rgba16f.fill(0);
        assert!(uniform.validate().is_err());

        // Non-finite constant rejected.
        let mut nan_c = c.clone();
        nan_c.constants[0] = f32::NAN;
        assert!(nan_c.validate().is_err());

        // Bad SPIR-V magic rejected.
        let mut bad_spv = c;
        bad_spv.shader_spirv[0] = 0;
        assert!(bad_spv.validate().is_err());
    }

    #[test]
    fn replay_control_screens_noise_mismatches_and_telemetry() {
        assert!(generate_abba_baab_blocks(3).is_err());
        let schedule = generate_abba_baab_blocks(8).unwrap();
        let aa: Vec<_> = schedule
            .iter()
            .map(|&(block, order)| PairedReplaySample {
                block,
                order,
                a_ns: 10_000,
                b_ns: 10_010,
                output_exact: true,
            })
            .collect();
        let ab_fast: Vec<_> = schedule
            .iter()
            .map(|&(block, order)| PairedReplaySample {
                block,
                order,
                a_ns: 10_000,
                b_ns: 9_900,
                output_exact: true,
            })
            .collect();
        let good_tel = ReplayTelemetry {
            clock_imbalance_p95_pct: Some(0.5),
            clock_range_pct: Some(2.0),
            vram_usage_ratio: Some(0.45),
        };
        assert_eq!(
            evaluate_replay_control(&aa, &ab_fast, good_tel).verdict,
            ReplayVerdict::PassFaster
        );

        let mut mismatch = ab_fast.clone();
        mismatch[0].output_exact = false;
        assert_eq!(
            evaluate_replay_control(&aa, &mismatch, good_tel).verdict,
            ReplayVerdict::RejectedOutputMismatch
        );

        let bad_clock = ReplayTelemetry {
            clock_imbalance_p95_pct: Some(2.1),
            ..good_tel
        };
        assert!(matches!(
            evaluate_replay_control(&aa, &ab_fast, bad_clock).verdict,
            ReplayVerdict::Inconclusive(_)
        ));
        let high_vram = ReplayTelemetry {
            vram_usage_ratio: Some(0.92),
            ..good_tel
        };
        assert!(matches!(
            evaluate_replay_control(&aa, &ab_fast, high_vram).verdict,
            ReplayVerdict::Inconclusive(_)
        ));
        assert!(matches!(
            evaluate_replay_control(&aa, &ab_fast, ReplayTelemetry::default()).verdict,
            ReplayVerdict::Inconclusive(_)
        ));
        assert!(matches!(
            evaluate_replay_control(&aa, &ab_fast[..6], good_tel).verdict,
            ReplayVerdict::Inconclusive(_)
        ));
    }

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
