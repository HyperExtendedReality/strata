//! Deterministic GPU frame Capture & Replay with binary wire serialization
//! and pixel-level divergence diffing.

use crate::thin_list::{ThinCommand, ThinCommandList};

const CAPTURE_MAGIC: &[u8; 4] = b"SCAP";
const HISTORY_MAGIC: &[u8; 4] = b"SCA2";
const EXECUTABLE_LEGACY_MAGIC: &[u8; 4] = b"SCR2";
const EXECUTABLE_MAGIC: &[u8; 4] = b"SCR3";
const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;
const MAX_PROVENANCE_BYTES: usize = 4096;
pub const MAX_HISTORY_EVENTS: usize = 1_000_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CapturedOp {
    BindPipeline {
        hash: u64,
    },
    SetRootConstants {
        offset: u32,
        values: Vec<u32>,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
    },
    Present {
        frame_index: u64,
    },
    BeginList {
        indirect_clamps: Vec<(u64, u32, u32)>,
    },
    Command(Box<ThinCommand>),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrameCapture {
    pub frame_index: u64,
    pub ops: Vec<CapturedOp>,
}

fn texture_copy_contains(
    surface: crate::thin_list::Surface,
    origin: [u32; 3],
    extent: [u32; 3],
    va: u64,
) -> bool {
    if let Some(tiling) = surface.tiling {
        // Some of the texture: which bytes is not worked out here.
        let size = tiling.layout(surface.bpe).map_or(0, |l| l.total_size);
        return (surface.va..surface.va.saturating_add(size)).contains(&va);
    }
    let [width, height, depth] = extent.map(u64::from);
    let [x, y, z] = origin.map(u64::from);
    let bpe = u64::from(surface.bpe);
    let Some((row_bytes, start)) = (|| {
        let row_bytes = width.checked_mul(bpe)?;
        let start = surface
            .va
            .checked_add(z.checked_mul(surface.slice_pitch)?)?
            .checked_add(y.checked_mul(surface.row_pitch)?)?
            .checked_add(x.checked_mul(bpe)?)?;
        Some((row_bytes, start))
    })() else {
        return false;
    };
    let Some(delta) = va.checked_sub(start) else {
        return false;
    };
    if row_bytes == 0
        || height == 0
        || depth == 0
        || (height > 1 && surface.row_pitch < row_bytes)
        || (depth > 1
            && (height - 1)
                .saturating_mul(surface.row_pitch)
                .saturating_add(row_bytes)
                > surface.slice_pitch)
    {
        return false;
    }
    let within_slice = if depth == 1 {
        delta
    } else {
        if delta / surface.slice_pitch >= depth {
            return false;
        }
        delta % surface.slice_pitch
    };
    if height == 1 {
        within_slice < row_bytes
    } else {
        within_slice / surface.row_pitch < height && within_slice % surface.row_pitch < row_bytes
    }
}

impl FrameCapture {
    pub fn record(&mut self, op: CapturedOp) {
        self.ops.push(op);
    }

    pub fn record_list(&mut self, list: &ThinCommandList) {
        self.record(CapturedOp::BeginList {
            indirect_clamps: list.hoisted_clamps.clone(),
        });
        self.ops.extend(
            list.commands()
                .iter()
                .map(|op| CapturedOp::Command(Box::new(op.clone()))),
        );
    }

    /// Trace explicit transfer and query accesses for one guest byte address.
    /// Shader accesses are opaque in the capture and are excluded.
    pub fn explicit_accesses(&self, va: u64) -> (Option<usize>, Option<usize>) {
        let mut last_write = None;
        let mut first_read = None;
        let contains = |base: u64, offset: u64, len: u64| {
            base.checked_add(offset)
                .and_then(|start| va.checked_sub(start))
                .is_some_and(|delta| delta < len)
        };
        for (index, op) in self.ops.iter().enumerate() {
            let CapturedOp::Command(command) = op else {
                continue;
            };
            let (read, write) = match **command {
                ThinCommand::CopyBufferRegion {
                    dst_va,
                    dst_offset,
                    src_va,
                    src_offset,
                    num_bytes,
                } => (
                    contains(src_va, src_offset, num_bytes),
                    contains(dst_va, dst_offset, num_bytes),
                ),
                ThinCommand::CopyMemory { dst, src, len } => {
                    (contains(src, 0, len), contains(dst, 0, len))
                }
                ThinCommand::CopyTexture(ref copy) => (
                    texture_copy_contains(copy.src, copy.src_origin, copy.extent, va),
                    texture_copy_contains(copy.dst, copy.dst_origin, copy.extent, va),
                ),

                ThinCommand::WriteTimestamp { va: dst } | ThinCommand::WriteU64 { va: dst, .. } => {
                    (false, contains(dst, 0, 8))
                }
                ThinCommand::SetPredication { va: src, .. } => {
                    (src != 0 && contains(src, 0, 8), false)
                }
                _ => (false, false),
            };
            if read && first_read.is_none() {
                first_read = Some(index);
            }
            if write {
                last_write = Some(index);
            }
        }
        (last_write, first_read)
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let has_history = self
            .ops
            .iter()
            .any(|op| matches!(op, CapturedOp::BeginList { .. } | CapturedOp::Command(_)));
        out.extend_from_slice(if has_history {
            HISTORY_MAGIC
        } else {
            CAPTURE_MAGIC
        });
        out.extend_from_slice(&self.frame_index.to_le_bytes());
        out.extend_from_slice(&(self.ops.len() as u32).to_le_bytes());
        for op in &self.ops {
            match op {
                CapturedOp::BindPipeline { hash } => {
                    out.push(1);
                    out.extend_from_slice(&hash.to_le_bytes());
                }
                CapturedOp::SetRootConstants { offset, values } => {
                    out.push(2);
                    out.extend_from_slice(&offset.to_le_bytes());
                    out.extend_from_slice(&(values.len() as u32).to_le_bytes());
                    for v in values {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                CapturedOp::Dispatch { x, y, z } => {
                    out.push(3);
                    out.extend_from_slice(&x.to_le_bytes());
                    out.extend_from_slice(&y.to_le_bytes());
                    out.extend_from_slice(&z.to_le_bytes());
                }
                CapturedOp::Draw {
                    vertex_count,
                    instance_count,
                } => {
                    out.push(4);
                    out.extend_from_slice(&vertex_count.to_le_bytes());
                    out.extend_from_slice(&instance_count.to_le_bytes());
                }
                CapturedOp::Present { frame_index } => {
                    out.push(5);
                    out.extend_from_slice(&frame_index.to_le_bytes());
                }
                CapturedOp::BeginList { indirect_clamps } => {
                    out.push(6);
                    out.extend_from_slice(&(indirect_clamps.len() as u32).to_le_bytes());
                    for (address, vertices, instances) in indirect_clamps {
                        out.extend_from_slice(&address.to_le_bytes());
                        out.extend_from_slice(&vertices.to_le_bytes());
                        out.extend_from_slice(&instances.to_le_bytes());
                    }
                }
                CapturedOp::Command(command) => {
                    out.push(7);
                    let data = serde_json::to_vec(command).expect("integer command data");
                    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
                    out.extend_from_slice(&data);
                }
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 16 || bytes.len() > MAX_FRAME_BYTES {
            return None;
        }
        let has_history = &bytes[..4] == HISTORY_MAGIC;
        if !has_history && &bytes[..4] != CAPTURE_MAGIC {
            return None;
        }
        let frame_index = u64::from_le_bytes(bytes[4..12].try_into().ok()?);
        let count = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let min_op_bytes = if has_history { 5 } else { 9 };
        if count > MAX_HISTORY_EVENTS || count > (bytes.len() - 16) / min_op_bytes {
            return None;
        }
        let mut cur = 16usize;
        let mut ops = Vec::with_capacity(count);
        let read_u32 = |c: &mut usize| -> Option<u32> {
            let v = u32::from_le_bytes(bytes.get(*c..*c + 4)?.try_into().ok()?);
            *c += 4;
            Some(v)
        };
        let read_u64 = |c: &mut usize| -> Option<u64> {
            let v = u64::from_le_bytes(bytes.get(*c..*c + 8)?.try_into().ok()?);
            *c += 8;
            Some(v)
        };
        for _ in 0..count {
            let tag = *bytes.get(cur)?;
            cur += 1;
            let op = match tag {
                1 => CapturedOp::BindPipeline {
                    hash: read_u64(&mut cur)?,
                },
                2 => {
                    let offset = read_u32(&mut cur)?;
                    let n = read_u32(&mut cur)? as usize;
                    if n > (bytes.len() - cur) / 4 {
                        return None;
                    }
                    let mut values = Vec::with_capacity(n);
                    for _ in 0..n {
                        values.push(read_u32(&mut cur)?);
                    }
                    CapturedOp::SetRootConstants { offset, values }
                }
                3 => CapturedOp::Dispatch {
                    x: read_u32(&mut cur)?,
                    y: read_u32(&mut cur)?,
                    z: read_u32(&mut cur)?,
                },
                4 => CapturedOp::Draw {
                    vertex_count: read_u32(&mut cur)?,
                    instance_count: read_u32(&mut cur)?,
                },
                5 => CapturedOp::Present {
                    frame_index: read_u64(&mut cur)?,
                },
                6 if has_history => {
                    let count = read_u32(&mut cur)? as usize;
                    if count > (bytes.len() - cur) / 16 {
                        return None;
                    }
                    let mut indirect_clamps = Vec::with_capacity(count);
                    for _ in 0..count {
                        indirect_clamps.push((
                            read_u64(&mut cur)?,
                            read_u32(&mut cur)?,
                            read_u32(&mut cur)?,
                        ));
                    }
                    CapturedOp::BeginList { indirect_clamps }
                }
                7 if has_history => {
                    let len = read_u32(&mut cur)? as usize;
                    let end = cur.checked_add(len)?;
                    let command = serde_json::from_slice(bytes.get(cur..end)?).ok()?;
                    cur = end;
                    CapturedOp::Command(command)
                }
                _ => return None,
            };
            ops.push(op);
        }
        (cur == bytes.len()).then_some(Self { frame_index, ops })
    }
}

use ash::vk;

use crate::context::GpuError;
use crate::display::{PlaneTiming, compose_planes_timed};
use crate::images::GpuImage;
use crate::runner::ComputeRunner;

/// A presentation surface in its original byte order. Replay uses the
/// recorded format and reconstructs bindings from the ordered plane list.
#[derive(Debug, PartialEq, Eq)]
pub struct SurfaceSnapshot {
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub pixels: Vec<u8>,
}

impl SurfaceSnapshot {
    fn byte_len(width: u32, height: u32, format: vk::Format) -> Option<usize> {
        if width == 0
            || height == 0
            || !matches!(
                format,
                vk::Format::R8G8B8A8_UNORM
                    | vk::Format::B8G8R8A8_UNORM
                    | vk::Format::R8G8B8A8_SRGB
                    | vk::Format::B8G8R8A8_SRGB
            )
        {
            return None;
        }
        (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)
            .filter(|&bytes| bytes <= MAX_FRAME_BYTES)
    }

    pub fn capture(runner: &ComputeRunner, image: &GpuImage) -> Result<Self, GpuError> {
        let len = Self::byte_len(image.width, image.height, image.format).ok_or_else(|| {
            GpuError::Io("capture supports 8-bit RGBA/BGRA presentation images".into())
        })?;
        Ok(Self {
            width: image.width,
            height: image.height,
            format: image.format,
            pixels: runner.read_image(image, len)?,
        })
    }

    fn allocate(&self, runner: &ComputeRunner) -> Result<GpuImage, GpuError> {
        runner.create_image_2d(
            self.format,
            self.width,
            self.height,
            false,
            Default::default(),
        )
    }
}

/// The command trace plus everything needed to re-execute its final composition.
#[derive(Debug, PartialEq, Eq)]
pub struct ExecutableFrame {
    pub provenance: Option<CaptureProvenance>,
    pub trace: FrameCapture,
    pub planes: Vec<SurfaceSnapshot>,
    pub output: SurfaceSnapshot,
}

#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CaptureProvenance {
    pub producer: CaptureProducer,
    pub strata_version: String,
    pub adapter: String,
    pub driver_version_raw: u32,
    pub composition_shader_digest: [String; 2],
}

#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureProducer {
    GuestPresent,
    SyntheticSmoke,
}

impl CaptureProvenance {
    pub fn new(runner: &ComputeRunner, producer: CaptureProducer) -> Self {
        Self {
            producer,
            strata_version: env!("CARGO_PKG_VERSION").into(),
            adapter: runner.device_name.clone(),
            driver_version_raw: runner.driver_version,
            composition_shader_digest: Self::composition_digest(),
        }
    }

    fn composition_digest() -> [String; 2] {
        [
            strata_runtime_shaders::COMPOSE_VS_SPV,
            strata_runtime_shaders::COMPOSE_FS_SPV,
        ]
        .map(|bytes| format!("{:032x}", crate::dirty_log::texture_digest_128(bytes)))
    }

    pub fn composition_shaders_match(&self) -> bool {
        self.composition_shader_digest == Self::composition_digest()
    }
}

impl ExecutableFrame {
    pub fn encode(&self) -> Result<Vec<u8>, GpuError> {
        if self.trace.ops.len() > MAX_HISTORY_EVENTS {
            return Err(GpuError::Io("too many frame history events".into()));
        }
        let provenance = self
            .provenance
            .as_ref()
            .map(serde_json::to_vec)
            .transpose()
            .map_err(|error| GpuError::Io(error.to_string()))?
            .unwrap_or_default();
        if provenance.len() > MAX_PROVENANCE_BYTES {
            return Err(GpuError::Io("oversized capture provenance".into()));
        }
        let trace = self.trace.encode();
        let bytes = self.planes.iter().chain([&self.output]).try_fold(
            trace.len() + 16 + provenance.len(),
            |n, s| {
                if SurfaceSnapshot::byte_len(s.width, s.height, s.format) != Some(s.pixels.len()) {
                    return None;
                }
                n.checked_add(12)?.checked_add(s.pixels.len())
            },
        );
        let max = bytes
            .filter(|&n| n <= MAX_FRAME_BYTES && (1..=16).contains(&self.planes.len()))
            .ok_or_else(|| GpuError::Io("invalid or oversized frame capture".into()))?;
        let mut out = Vec::with_capacity(max);
        out.extend_from_slice(EXECUTABLE_MAGIC);
        out.extend_from_slice(&(trace.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.planes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(provenance.len() as u32).to_le_bytes());
        out.extend_from_slice(&provenance);
        out.extend_from_slice(&trace);
        for s in self.planes.iter().chain([&self.output]) {
            out.extend_from_slice(&s.width.to_le_bytes());
            out.extend_from_slice(&s.height.to_le_bytes());
            out.extend_from_slice(&s.format.as_raw().to_le_bytes());
            out.extend_from_slice(&s.pixels);
        }
        Ok(out)
    }

    pub fn decode(mut bytes: &[u8]) -> Option<Self> {
        fn word(bytes: &mut &[u8]) -> Option<u32> {
            let (value, rest) = bytes.split_at_checked(4)?;
            *bytes = rest;
            Some(u32::from_le_bytes(value.try_into().ok()?))
        }
        if bytes.len() > MAX_FRAME_BYTES {
            return None;
        }
        let legacy = bytes.starts_with(EXECUTABLE_LEGACY_MAGIC);
        bytes = if legacy {
            bytes.strip_prefix(EXECUTABLE_LEGACY_MAGIC)?
        } else {
            bytes.strip_prefix(EXECUTABLE_MAGIC)?
        };
        let trace_len = word(&mut bytes)? as usize;
        let plane_count = word(&mut bytes)?;
        if !(1..=16).contains(&plane_count) {
            return None;
        }
        let provenance = if legacy {
            None
        } else {
            let length = word(&mut bytes)? as usize;
            if length > MAX_PROVENANCE_BYTES {
                return None;
            }
            let (data, rest) = bytes.split_at_checked(length)?;
            bytes = rest;
            if data.is_empty() {
                None
            } else {
                Some(serde_json::from_slice(data).ok()?)
            }
        };
        let (trace, remainder) = bytes.split_at_checked(trace_len)?;
        let trace = FrameCapture::decode(trace)?;
        bytes = remainder;
        let mut surface = || {
            let width = word(&mut bytes)?;
            let height = word(&mut bytes)?;
            let format = vk::Format::from_raw(word(&mut bytes)? as i32);
            let len = SurfaceSnapshot::byte_len(width, height, format)?;
            let (pixels, rest) = bytes.split_at_checked(len)?;
            bytes = rest;
            Some(SurfaceSnapshot {
                width,
                height,
                format,
                pixels: pixels.to_vec(),
            })
        };
        let planes = (0..plane_count)
            .map(|_| surface())
            .collect::<Option<Vec<_>>>()?;
        let output = surface()?;
        bytes.is_empty().then_some(Self {
            provenance,
            trace,
            planes,
            output,
        })
    }

    /// Re-execute the composition pass and compare it with the reference image.
    pub fn replay(&self, runner: &ComputeRunner) -> Result<ReplayResult, GpuError> {
        self.replay_with_trace(runner, |_| {})
    }

    /// Visit recorded commands in order, then replay the composition pass.
    pub fn replay_with_trace(
        &self,
        runner: &ComputeRunner,
        mut on_cmd: impl FnMut(&ThinCommand),
    ) -> Result<ReplayResult, GpuError> {
        if !(1..=16).contains(&self.planes.len())
            || self.planes.iter().chain([&self.output]).any(|surface| {
                SurfaceSnapshot::byte_len(surface.width, surface.height, surface.format)
                    != Some(surface.pixels.len())
            })
        {
            return Err(GpuError::Io("invalid frame surfaces".into()));
        }
        let mut trace_commands_visited = 0usize;
        for op in &self.trace.ops {
            let CapturedOp::Command(cmd) = op else {
                continue;
            };
            on_cmd(cmd);
            trace_commands_visited += 1;
        }
        let mut images = Vec::with_capacity(self.planes.len());
        let result = (|| {
            for plane in &self.planes {
                images.push(plane.allocate(runner)?);
            }
            runner.upload_replay_planes(&images, &self.planes)?;
            let start = std::time::Instant::now();
            let mut plane_timings = Vec::new();
            let pixels = if let [image] = images.as_slice()
                && (image.width, image.height, image.format)
                    == (self.output.width, self.output.height, self.output.format)
            {
                runner.read_image(image, self.output.pixels.len())?
            } else {
                let target = self.output.allocate(runner)?;
                let refs: Vec<_> = images.iter().collect();
                let pixels = compose_planes_timed(runner, &refs, &target).and_then(|timings| {
                    plane_timings = timings;
                    runner.read_image(&target, self.output.pixels.len())
                });
                runner.destroy_image(target);
                pixels?
            };
            Ok(ReplayResult {
                compose_and_readback_ms: start.elapsed().as_secs_f64() * 1000.0,
                plane_timings,
                first_divergent_pixel: self
                    .output
                    .pixels
                    .chunks_exact(4)
                    .zip(pixels.chunks_exact(4))
                    .position(|(a, b)| a != b)
                    .map(|p| (p as u32 % self.output.width, p as u32 / self.output.width)),
                diff: diff_rgba8(&self.output.pixels, &pixels),
                pixels,
                trace_commands_visited,
            })
        })();
        for image in images {
            runner.destroy_image(image);
        }
        result
    }
}

pub struct ReplayResult {
    pub compose_and_readback_ms: f64,
    pub plane_timings: Vec<PlaneTiming>,
    pub first_divergent_pixel: Option<(u32, u32)>,
    pub diff: PixelDiffReport,
    pub pixels: Vec<u8>,
    pub trace_commands_visited: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelDiffReport {
    pub total_pixels: usize,
    pub differing_pixels: usize,
    pub max_channel_delta: u8,
}

/// Compare two RGBA8 framebuffer snapshots pixel-by-pixel for replay regression testing.
pub fn diff_rgba8(reference: &[u8], actual: &[u8]) -> PixelDiffReport {
    let pixels = reference.len().min(actual.len()) / 4;
    let mut differing = 0usize;
    let mut max_delta = 0u8;
    for i in 0..pixels {
        let r = &reference[i * 4..i * 4 + 4];
        let a = &actual[i * 4..i * 4 + 4];
        let mut d_px = 0u8;
        for c in 0..4 {
            d_px = d_px.max(r[c].abs_diff(a[c]));
        }
        if d_px > 0 {
            differing += 1;
            max_delta = max_delta.max(d_px);
        }
    }
    PixelDiffReport {
        total_pixels: pixels,
        differing_pixels: differing,
        max_channel_delta: max_delta,
    }
}

/// Structural diff between two recorded [`FrameCapture`] streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureDiff {
    pub ops_a: usize,
    pub ops_b: usize,
    pub first_divergence: Option<usize>,
    pub differing_ops: usize,
}

/// Compare two captures command-by-command to pinpoint divergence.
pub fn diff_captures(a: &FrameCapture, b: &FrameCapture) -> CaptureDiff {
    let common = a.ops.len().min(b.ops.len());
    let mut first_divergence = None;
    let mut differing_ops = 0usize;
    for i in 0..common {
        if a.ops[i] != b.ops[i] {
            if first_divergence.is_none() {
                first_divergence = Some(i);
            }
            differing_ops += 1;
        }
    }
    let tail = a.ops.len().abs_diff(b.ops.len());
    if tail > 0 && first_divergence.is_none() {
        first_divergence = Some(common);
    }
    CaptureDiff {
        ops_a: a.ops.len(),
        ops_b: b.ops.len(),
        first_divergence,
        differing_ops: differing_ops + tail,
    }
}

/// Per-pass timing record for shader A/B comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct PassTiming {
    pub pass_index: usize,
    pub shader_hash: u64,
    pub gpu_us: f64,
}

/// Aggregated A/B timing comparison across passes.
#[derive(Debug, Clone, PartialEq)]
pub struct AbReport {
    pub passes_compared: usize,
    pub baseline_total_us: f64,
    pub variant_total_us: f64,
    pub delta_us: f64,
    pub fastest_win_pass: Option<(usize, f64)>,
}

impl AbReport {
    pub fn compare(baseline: &[PassTiming], variant: &[PassTiming]) -> Self {
        let n = baseline.len().min(variant.len());
        let mut base_sum = 0.0;
        let mut var_sum = 0.0;
        let mut best: Option<(usize, f64)> = None;
        for i in 0..n {
            base_sum += baseline[i].gpu_us;
            var_sum += variant[i].gpu_us;
            let gain = baseline[i].gpu_us - variant[i].gpu_us;
            if best.is_none_or(|(_, g)| gain > g) {
                best = Some((baseline[i].pass_index, gain));
            }
        }
        Self {
            passes_compared: n,
            baseline_total_us: base_sum,
            variant_total_us: var_sum,
            delta_us: var_sum - base_sum,
            fastest_win_pass: best,
        }
    }
}

/// Result of draw/op-by-op bisection between two [`FrameCapture`] streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BisectReport {
    pub ops_compared: usize,
    pub first_divergence_index: Option<usize>,
    pub left_op: Option<CapturedOp>,
    pub right_op: Option<CapturedOp>,
}

/// Pinpoints the exact first diverging operation between two frame captures.
pub fn bisect_captures(a: &FrameCapture, b: &FrameCapture) -> BisectReport {
    let common = a.ops.len().min(b.ops.len());
    for i in 0..common {
        if a.ops[i] != b.ops[i] {
            return BisectReport {
                ops_compared: i + 1,
                first_divergence_index: Some(i),
                left_op: Some(a.ops[i].clone()),
                right_op: Some(b.ops[i].clone()),
            };
        }
    }
    if a.ops.len() != b.ops.len() {
        return BisectReport {
            ops_compared: common,
            first_divergence_index: Some(common),
            left_op: a.ops.get(common).cloned(),
            right_op: b.ops.get(common).cloned(),
        };
    }
    BisectReport {
        ops_compared: common,
        first_divergence_index: None,
        left_op: None,
        right_op: None,
    }
}

/// Exports a [`FrameCapture`]'s draws and dispatches as Chrome Trace Event JSON
/// using [`crate::timeline::TimelineProfiler`].
pub fn export_chrome_trace(cap: &FrameCapture) -> String {
    use crate::timeline::SpanTrack;

    let mut prof = crate::timeline::TimelineProfiler::new();
    let mut ts = 0u64;
    for (i, op) in cap.ops.iter().enumerate() {
        let (label, track) = match op {
            CapturedOp::Draw {
                vertex_count,
                instance_count,
            } => (
                format!("Draw#{i} ({vertex_count}v x {instance_count})"),
                SpanTrack::GpuGraphics,
            ),
            CapturedOp::Dispatch { x, y, z } => {
                (format!("Dispatch#{i} ({x}x{y}x{z})"), SpanTrack::GpuCompute)
            }
            CapturedOp::BeginList { .. } => (format!("CommandList#{i}"), SpanTrack::Cpu),
            CapturedOp::Present { frame_index } => {
                (format!("Present {frame_index}"), SpanTrack::Cpu)
            }
            CapturedOp::Command(command) => {
                let (name, track) = match command.as_ref() {
                    ThinCommand::DrawInstanced { .. } => ("Draw", SpanTrack::GpuGraphics),
                    ThinCommand::DrawIndexedInstanced { .. } => {
                        ("DrawIndexed", SpanTrack::GpuGraphics)
                    }
                    ThinCommand::DrawIndirect { .. } => ("DrawIndirect", SpanTrack::GpuGraphics),
                    ThinCommand::DispatchMesh { .. } => ("DispatchMesh", SpanTrack::GpuGraphics),
                    ThinCommand::Dispatch { .. } => ("Dispatch", SpanTrack::GpuCompute),
                    ThinCommand::DispatchIndirect { .. } => {
                        ("DispatchIndirect", SpanTrack::GpuCompute)
                    }
                    ThinCommand::DispatchRays { .. } => ("DispatchRays", SpanTrack::GpuCompute),
                    ThinCommand::ExecuteIndirect { .. } => ("ExecuteIndirect", SpanTrack::Cpu),
                    _ => continue,
                };
                (format!("{name}#{i}"), track)
            }
            _ => continue,
        };
        prof.record_span(label, track, ts, 10);
        ts += 10;
    }
    prof.to_chrome_trace_json()
}

// ============================================================================
// D2: Demand-Paged 1 MiB Replay Snapshots, 600-Present Predication Reporter,
//     Byte-Exact Retranslate Twin Check & Per-Pixel Draw Tracer
// ============================================================================

/// 1 MiB page size for demand-paged replay snapshots (D2).
pub const REPLAY_PAGE_BYTES: usize = 1024 * 1024;
/// Default 256 MiB rolling readback budget (D2).
pub const REPLAY_ROLLING_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Demand-paged 1 MiB snapshot store with a bounded rolling readback budget (D2).
#[derive(Debug, Clone)]
pub struct DemandPagedSnapshot {
    page_bytes: usize,
    budget_bytes: usize,
    pages: std::collections::HashMap<u64, Vec<u8>>,
    lru_order: std::collections::VecDeque<u64>,
    used_bytes: usize,
    pub evictions: u64,
}

impl Default for DemandPagedSnapshot {
    fn default() -> Self {
        Self::new(REPLAY_PAGE_BYTES, REPLAY_ROLLING_BUDGET_BYTES)
    }
}

impl DemandPagedSnapshot {
    pub fn new(page_bytes: usize, budget_bytes: usize) -> Self {
        Self {
            page_bytes: page_bytes.max(4096),
            budget_bytes: budget_bytes.max(page_bytes.max(4096)),
            pages: std::collections::HashMap::new(),
            lru_order: std::collections::VecDeque::new(),
            used_bytes: 0,
            evictions: 0,
        }
    }

    pub fn page_key(&self, va: u64) -> u64 {
        va / self.page_bytes as u64
    }

    pub fn insert_page(&mut self, page_key: u64, data: Vec<u8>) {
        if let Some(old) = self.pages.remove(&page_key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.len());
            self.lru_order.retain(|&k| k != page_key);
        }
        let len = data.len();
        while self.used_bytes.saturating_add(len) > self.budget_bytes {
            let Some(oldest) = self.lru_order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.pages.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(evicted.len());
                self.evictions += 1;
            }
        }
        self.used_bytes = self.used_bytes.saturating_add(len);
        self.pages.insert(page_key, data);
        self.lru_order.push_back(page_key);
    }

    pub fn get_page(&self, page_key: u64) -> Option<&[u8]> {
        self.pages.get(&page_key).map(Vec::as_slice)
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }
}

/// Emits a `SetPredication` caller-attribution report every 600 presents (D2).
#[derive(Debug, Clone)]
pub struct PredicationPeriodicReporter {
    pub interval_presents: u64,
    presents: u64,
    pub reports_emitted: u64,
}

impl Default for PredicationPeriodicReporter {
    fn default() -> Self {
        Self {
            interval_presents: 600,
            presents: 0,
            reports_emitted: 0,
        }
    }
}

impl PredicationPeriodicReporter {
    pub fn on_present(&mut self) -> bool {
        self.presents += 1;
        let interval = self.interval_presents.max(1);
        if self.presents % interval == 0 {
            self.reports_emitted += 1;
            true
        } else {
            false
        }
    }
}

/// Byte-exact `--retranslate` twin-shader SPIR-V verifier (D2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetranslateTwinCheck {
    pub shader_hash: u64,
    pub original_len: usize,
    pub retranslated_len: usize,
    pub byte_exact: bool,
    pub first_diff_byte: Option<usize>,
}

impl RetranslateTwinCheck {
    pub fn compare(shader_hash: u64, original_spv: &[u8], retranslated_spv: &[u8]) -> Self {
        let first_diff_byte = original_spv
            .iter()
            .zip(retranslated_spv.iter())
            .position(|(a, b)| a != b)
            .or_else(|| {
                (original_spv.len() != retranslated_spv.len())
                    .then(|| original_spv.len().min(retranslated_spv.len()))
            });
        Self {
            shader_hash,
            original_len: original_spv.len(),
            retranslated_len: retranslated_spv.len(),
            byte_exact: first_diff_byte.is_none(),
            first_diff_byte,
        }
    }
}

/// Per-pixel draw tracer recording which draws modified target pixel `(x, y)` (D2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PixelDrawEvent {
    pub draw_index: usize,
    pub shader_hash: u64,
    pub rgba_after: [u8; 4],
}

#[derive(Debug, Clone)]
pub struct PixelDrawTracer {
    pub target_pixel: (u32, u32),
    pub events: Vec<PixelDrawEvent>,
}

impl PixelDrawTracer {
    pub fn new(x: u32, y: u32) -> Self {
        Self {
            target_pixel: (x, y),
            events: Vec::new(),
        }
    }

    pub fn record_if_changed(&mut self, draw_index: usize, shader_hash: u64, rgba_after: [u8; 4]) {
        if self
            .events
            .last()
            .is_none_or(|e| e.rgba_after != rgba_after)
        {
            self.events.push(PixelDrawEvent {
                draw_index,
                shader_hash,
                rgba_after,
            });
        }
    }
}

// ============================================================================
// D4: Gameplay-Anchored Input Record/Replay, 4 ms RIP Sampler & Scene A/B Runner
// ============================================================================

/// A single gameplay-anchored input event for reproducible benchmark replay (D4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputEventRecord {
    pub frame_index: u64,
    pub tick_us: u64,
    pub buttons_mask: u32,
    pub lx: i16,
    pub ly: i16,
    pub rx: i16,
    pub ry: i16,
}

/// Deterministic gameplay-anchored input recorder/replayer (D4).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct InputReplayLog {
    pub events: Vec<InputEventRecord>,
}

impl InputReplayLog {
    pub fn record(&mut self, ev: InputEventRecord) {
        self.events.push(ev);
    }

    pub fn events_for_frame(&self, frame_index: u64) -> impl Iterator<Item = &InputEventRecord> {
        self.events
            .iter()
            .filter(move |e| e.frame_index == frame_index)
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.events.len() * 28);
        out.extend_from_slice(b"SINP");
        out.extend_from_slice(&(self.events.len() as u32).to_le_bytes());
        for e in &self.events {
            out.extend_from_slice(&e.frame_index.to_le_bytes());
            out.extend_from_slice(&e.tick_us.to_le_bytes());
            out.extend_from_slice(&e.buttons_mask.to_le_bytes());
            out.extend_from_slice(&e.lx.to_le_bytes());
            out.extend_from_slice(&e.ly.to_le_bytes());
            out.extend_from_slice(&e.rx.to_le_bytes());
            out.extend_from_slice(&e.ry.to_le_bytes());
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 8 || &bytes[..4] != b"SINP" {
            return None;
        }
        let count = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
        if bytes.len() != 8 + count * 28 {
            return None;
        }
        let mut events = Vec::with_capacity(count);
        for chunk in bytes[8..].chunks_exact(28) {
            events.push(InputEventRecord {
                frame_index: u64::from_le_bytes(chunk[0..8].try_into().ok()?),
                tick_us: u64::from_le_bytes(chunk[8..16].try_into().ok()?),
                buttons_mask: u32::from_le_bytes(chunk[16..20].try_into().ok()?),
                lx: i16::from_le_bytes(chunk[20..22].try_into().ok()?),
                ly: i16::from_le_bytes(chunk[22..24].try_into().ok()?),
                rx: i16::from_le_bytes(chunk[24..26].try_into().ok()?),
                ry: i16::from_le_bytes(chunk[26..28].try_into().ok()?),
            });
        }
        Some(Self { events })
    }
}

/// 4 ms zero-alloc fixed-ring RIP/PC sampler for CPU hotspot profiling (D4).
#[derive(Debug, Clone)]
pub struct RipSampler {
    samples: [u64; 1024],
    cursor: usize,
    total_samples: u64,
    pub interval_ms: u32,
}

impl Default for RipSampler {
    fn default() -> Self {
        Self {
            samples: [0; 1024],
            cursor: 0,
            total_samples: 0,
            interval_ms: 4,
        }
    }
}

impl RipSampler {
    pub fn record_rip(&mut self, rip: u64) {
        self.samples[self.cursor] = rip;
        self.cursor = (self.cursor + 1) % self.samples.len();
        self.total_samples += 1;
    }

    pub fn total_samples(&self) -> u64 {
        self.total_samples
    }

    pub fn top_hotspot(&self) -> Option<(u64, usize)> {
        let n = (self.total_samples as usize).min(self.samples.len());
        if n == 0 {
            return None;
        }
        let mut counts = std::collections::HashMap::<u64, usize>::new();
        for &rip in &self.samples[..n] {
            *counts.entry(rip).or_default() += 1;
        }
        counts.into_iter().max_by_key(|&(_, c)| c)
    }
}

/// Scene-aligned A/B workload comparison runner (D4).
#[derive(Debug, Clone, PartialEq)]
pub struct SceneAbDelta {
    pub scene_id: u64,
    pub baseline_ms: f64,
    pub variant_ms: f64,
    pub delta_ms: f64,
}

pub fn compare_scene_aligned_ab(
    baseline: &[(u64, f64)],
    variant: &[(u64, f64)],
) -> Vec<SceneAbDelta> {
    let var_map: std::collections::HashMap<u64, f64> = variant.iter().copied().collect();
    baseline
        .iter()
        .filter_map(|&(scene_id, b_ms)| {
            let v_ms = *var_map.get(&scene_id)?;
            Some(SceneAbDelta {
                scene_id,
                baseline_ms: b_ms,
                variant_ms: v_ms,
                delta_ms: v_ms - b_ms,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitched_texture_copy_accesses_exclude_row_and_slice_padding() {
        use crate::thin_list::{Surface, TextureCopy};
        let src = Surface {
            va: 0x1000,
            row_pitch: 16,
            slice_pitch: 64,
            bpe: 4,
            tiling: None,
        };
        let dst = Surface { va: 0x2000, ..src };
        let mut capture = FrameCapture::default();
        capture.record(CapturedOp::Command(Box::new(ThinCommand::CopyTexture(
            Box::new(TextureCopy {
                src,
                dst,
                src_origin: [1, 1, 0],
                dst_origin: [0; 3],
                extent: [2, 2, 2],
            }),
        ))));
        assert_eq!(capture.explicit_accesses(0x1054), (None, Some(0)));
        assert_eq!(capture.explicit_accesses(0x105c), (None, None));
        assert_eq!(capture.explicit_accesses(0x2057), (Some(0), None));
        assert_eq!(capture.explicit_accesses(0x2058), (None, None));
    }

    #[test]
    fn capture_access_inspection_survives_roundtrip_and_checks_copy_offsets() {
        let mut list = ThinCommandList::new();
        list.push(ThinCommand::CopyBufferRegion {
            dst_va: 0x1000,
            dst_offset: 8,
            src_va: 0x2000,
            src_offset: 16,
            num_bytes: 32,
        });
        list.push(ThinCommand::CopyMemory {
            dst: 0x3000,
            src: 0x1008,
            len: 4,
        });
        list.push(ThinCommand::WriteU64 {
            va: 0x1008,
            value: 7,
        });
        let mut capture = FrameCapture::default();
        capture.record_list(&list);
        let capture = FrameCapture::decode(&capture.encode()).unwrap();
        assert_eq!(capture.explicit_accesses(0x1008), (Some(3), Some(2)));
        assert_eq!(capture.explicit_accesses(0x1010), (Some(1), None));
        assert_eq!(capture.explicit_accesses(0x2010), (None, Some(1)));
        assert_eq!(capture.explicit_accesses(0x1007), (None, None));
        assert_eq!(capture.explicit_accesses(0x1028), (None, None));
    }

    #[test]
    fn preserves_command_list_boundaries_and_indirect_state() {
        use crate::thin_list::{IndirectArg, IndirectLayout};

        let mut list = ThinCommandList::new();
        list.draw_indirect(4096, 300, 1);
        list.push(ThinCommand::ExecuteIndirect {
            layout: std::sync::Arc::new(IndirectLayout {
                stride: 12,
                args: vec![IndirectArg::Dispatch],
            }),
            max_count: 3,
            args_va: 8192,
            count_va: 12288,
        });
        let mut capture = FrameCapture::default();
        capture.record_list(&list);
        capture.record(CapturedOp::Present { frame_index: 0 });
        capture.record_list(&ThinCommandList::new());
        let encoded = capture.encode();
        assert!(encoded.starts_with(HISTORY_MAGIC));
        assert_eq!(FrameCapture::decode(&encoded), Some(capture));
        assert!(FrameCapture::decode(&encoded[..encoded.len() - 1]).is_none());
    }

    #[test]
    fn frame_capture_encodes_diffs_bisects_and_exports_trace() {
        let mut cap = FrameCapture {
            frame_index: 7,
            ops: Vec::new(),
        };
        cap.record(CapturedOp::BindPipeline { hash: 0xABCD });
        cap.record(CapturedOp::SetRootConstants {
            offset: 0,
            values: vec![10, 20],
        });
        cap.record(CapturedOp::Dispatch { x: 4, y: 2, z: 1 });
        cap.record(CapturedOp::Present { frame_index: 7 });

        let wire = cap.encode();
        assert_eq!(FrameCapture::decode(&wire), Some(cap.clone()));

        let mut cap2 = cap.clone();
        cap2.ops[2] = CapturedOp::Dispatch { x: 8, y: 2, z: 1 };
        let rep = bisect_captures(&cap, &cap2);
        assert_eq!(rep.first_divergence_index, Some(2));
        assert!(export_chrome_trace(&cap).contains("Dispatch#2"));

        let diff = diff_rgba8(
            &[10, 20, 30, 255, 0, 0, 0, 255],
            &[10, 25, 30, 255, 0, 0, 0, 255],
        );
        assert_eq!(diff.differing_pixels, 1);
        assert_eq!(diff.max_channel_delta, 5);
    }
}

/// Call-site attribution for a `SetPredication` command recorded during capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredicationSite {
    pub op_index: usize,
    pub buffer_va: u64,
    pub offset: u64,
    pub inverted: bool,
    pub call_site_pc: u64,
    pub call_site_label: String,
}

/// Stores `SetPredication` call-site attributions for a captured frame.
#[derive(Debug, Default, Clone)]
pub struct PredicationAttributionTable {
    sites: Vec<PredicationSite>,
}

impl PredicationAttributionTable {
    pub fn record_site(&mut self, site: PredicationSite) {
        self.sites.push(site);
    }

    pub fn lookup_op(&self, op_index: usize) -> Option<&PredicationSite> {
        self.sites.iter().find(|s| s.op_index == op_index)
    }

    pub fn sites_for_buffer(&self, buffer_va: u64) -> Vec<&PredicationSite> {
        self.sites
            .iter()
            .filter(|s| s.buffer_va == buffer_va)
            .collect()
    }

    pub fn sites(&self) -> &[PredicationSite] {
        &self.sites
    }
}

/// CPU-bottleneck profiling toggle (`STRATA_SKIP_DRAWS=1`): elides draw and
/// dispatch ops while preserving state binds, barriers, and presents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkipDrawsConfig {
    pub skip_draws: bool,
}

impl SkipDrawsConfig {
    pub fn from_env() -> Self {
        Self {
            skip_draws: skip_draws_enabled(),
        }
    }
}

/// Returns `true` when `STRATA_SKIP_DRAWS=1` (or `true`) is set in the environment.
pub fn skip_draws_enabled() -> bool {
    crate::envx::var("STRATA_SKIP_DRAWS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Summary of a replay pass with shader retranslation and optional draw skipping.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ShaderRetranslationReport {
    pub shaders_retranslated: usize,
    pub shaders_unchanged: usize,
    pub draws_skipped: usize,
}

/// Replays `capture` into a transformed `FrameCapture`, invoking `retranslate`
/// on every `CapturedOp::BindPipeline { hash }` (replacing the hash when
/// `Some(new_hash)` is returned) and eliding `Draw`/`Dispatch` ops when
/// `skip_cfg.skip_draws` is enabled.
pub fn replay_with_retranslation(
    capture: &FrameCapture,
    skip_cfg: SkipDrawsConfig,
    mut retranslate: impl FnMut(u64) -> Option<u64>,
) -> (FrameCapture, ShaderRetranslationReport) {
    let mut out = FrameCapture {
        frame_index: capture.frame_index,
        ops: Vec::with_capacity(capture.ops.len()),
    };
    let mut report = ShaderRetranslationReport::default();
    for op in &capture.ops {
        match op {
            CapturedOp::BindPipeline { hash } => {
                if let Some(new_hash) = retranslate(*hash) {
                    report.shaders_retranslated += 1;
                    out.ops.push(CapturedOp::BindPipeline { hash: new_hash });
                } else {
                    report.shaders_unchanged += 1;
                    out.ops.push(op.clone());
                }
            }
            CapturedOp::Draw { .. } | CapturedOp::Dispatch { .. } if skip_cfg.skip_draws => {
                report.draws_skipped += 1;
            }
            _ => out.ops.push(op.clone()),
        }
    }
    (out, report)
}

#[cfg(test)]
mod replay_ext_tests {
    use super::*;

    #[test]
    fn predication_attribution_retranslation_and_skip_draws() {
        let mut cap = FrameCapture {
            frame_index: 3,
            ops: Vec::new(),
        };
        cap.record(CapturedOp::BindPipeline { hash: 0x1111 });
        cap.record(CapturedOp::Draw {
            vertex_count: 3,
            instance_count: 1,
        });
        cap.record(CapturedOp::BindPipeline { hash: 0x2222 });
        cap.record(CapturedOp::Dispatch { x: 1, y: 1, z: 1 });
        cap.record(CapturedOp::Present { frame_index: 3 });

        let mut pred = PredicationAttributionTable::default();
        pred.record_site(PredicationSite {
            op_index: 1,
            buffer_va: 0xDEAD_0000,
            offset: 64,
            inverted: false,
            call_site_pc: 0x1400_5500,
            call_site_label: "occlusion_cull_pass".to_string(),
        });
        assert_eq!(pred.lookup_op(1).unwrap().call_site_pc, 0x1400_5500);
        assert_eq!(pred.sites_for_buffer(0xDEAD_0000).len(), 1);

        let (replayed, report) =
            replay_with_retranslation(&cap, SkipDrawsConfig { skip_draws: true }, |hash| {
                (hash == 0x1111).then_some(0x9999)
            });
        assert_eq!(report.shaders_retranslated, 1);
        assert_eq!(report.shaders_unchanged, 1);
        assert_eq!(report.draws_skipped, 2);
        assert!(matches!(
            replayed.ops[0],
            CapturedOp::BindPipeline { hash: 0x9999 }
        ));
        assert_eq!(replayed.ops.len(), 3);
    }

    #[test]
    fn d2_demand_paged_snapshot_retranslate_and_pixel_tracer() {
        let mut snap = DemandPagedSnapshot::new(4096, 8192);
        snap.insert_page(0, vec![1u8; 4096]);
        snap.insert_page(1, vec![2u8; 4096]);
        snap.insert_page(2, vec![3u8; 4096]); // evicts page 0
        assert_eq!(snap.evictions, 1);
        assert!(snap.get_page(0).is_none());
        assert_eq!(snap.get_page(2).unwrap()[0], 3);

        let mut reporter = PredicationPeriodicReporter::default();
        for i in 1..600 {
            assert!(!reporter.on_present(), "unexpected report at {i}");
        }
        assert!(reporter.on_present());
        assert_eq!(reporter.reports_emitted, 1);

        let exact = RetranslateTwinCheck::compare(0x1234, &[1, 2, 3, 4], &[1, 2, 3, 4]);
        assert!(exact.byte_exact);
        let diff = RetranslateTwinCheck::compare(0x1234, &[1, 2, 3, 4], &[1, 2, 9, 4]);
        assert!(!diff.byte_exact);
        assert_eq!(diff.first_diff_byte, Some(2));

        let mut tracer = PixelDrawTracer::new(100, 200);
        tracer.record_if_changed(0, 0xAA, [10, 20, 30, 255]);
        tracer.record_if_changed(1, 0xBB, [10, 20, 30, 255]); // unchanged
        tracer.record_if_changed(2, 0xCC, [255, 0, 0, 255]);
        assert_eq!(tracer.events.len(), 2);
        assert_eq!(tracer.events[1].draw_index, 2);
    }

    #[test]
    fn d4_input_replay_rip_sampler_and_scene_ab() {
        let mut log = InputReplayLog::default();
        log.record(InputEventRecord {
            frame_index: 10,
            tick_us: 166_666,
            buttons_mask: 0x1001,
            lx: 1200,
            ly: -400,
            rx: 0,
            ry: 0,
        });
        let encoded = log.encode();
        let decoded = InputReplayLog::decode(&encoded).unwrap();
        assert_eq!(decoded, log);
        assert_eq!(decoded.events_for_frame(10).count(), 1);

        let mut sampler = RipSampler::default();
        sampler.record_rip(0x1400_1000);
        sampler.record_rip(0x1400_2000);
        sampler.record_rip(0x1400_1000);
        assert_eq!(sampler.top_hotspot(), Some((0x1400_1000, 2)));

        let deltas = compare_scene_aligned_ab(&[(1, 16.0), (2, 20.0)], &[(1, 14.0), (2, 21.0)]);
        assert_eq!(deltas.len(), 2);
        assert!((deltas[0].delta_ms - (-2.0)).abs() < 1e-6);
        assert!((deltas[1].delta_ms - 1.0).abs() < 1e-6);
    }

    #[test]
    fn predication_logger_sparse_snap_and_retranslate_parity() {
        // #49 SetPredication callsite logger
        let mut pred_log = PredicationCallsiteLogger::default();
        pred_log.record(PredicationCallsite {
            op_index: 12,
            buffer_va: 0x2000_0000,
            offset: 64,
            operation: 1,
            caller_rip: 0x1400_5500,
        });
        assert_eq!(pred_log.calls().len(), 1);
        assert!(pred_log.format_summary().contains("predication_calls=1"));

        // #50 Sparse 1 MiB block-allocated snapshot + 256 MiB chunked readback + 1 GiB commit check
        let mut sparse = SparseSnapshot::new();
        sparse.write_range(SPARSE_BLOCK_BYTES + 16, &[0xAA, 0xBB, 0xCC]);
        assert_eq!(sparse.allocated_blocks(), 1);
        assert_eq!(sparse.read_byte(0), 0);
        assert_eq!(sparse.read_byte(SPARSE_BLOCK_BYTES + 17), 0xBB);

        let chunks = plan_chunked_readback(600 * 1024 * 1024);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], (0, READBACK_CHUNK_BYTES));
        assert_eq!(chunks[2].1, 88 * 1024 * 1024);

        assert!(check_capture_commit_headroom(2 * 1024 * 1024 * 1024).is_ok());
        assert!(check_capture_commit_headroom(512 * 1024 * 1024).is_err());

        // #51 Replay --retranslate parity & CREATE_NOT_RESIDENT stripping
        assert_eq!(mask_twin_key(0xDEAD_BEEF), "00000000deadbeef-mask");
        assert!(needs_face_lds_bounds("cs_face_blend_lds"));
        assert!(!needs_face_lds_bounds("ps_sky_default"));
        assert_eq!(strip_create_not_resident(0x0803), 0x0003);
    }
}

/// Recorded `SetPredication` callsite in a frame capture (#49).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PredicationCallsite {
    pub op_index: usize,
    pub buffer_va: u64,
    pub offset: u64,
    pub operation: u32,
    pub caller_rip: u64,
}

/// Collects `SetPredication` callsites during frame recording (#49).
#[derive(Debug, Default, Clone)]
pub struct PredicationCallsiteLogger {
    calls: Vec<PredicationCallsite>,
}

impl PredicationCallsiteLogger {
    pub fn record(&mut self, site: PredicationCallsite) {
        self.calls.push(site);
    }

    pub fn calls(&self) -> &[PredicationCallsite] {
        &self.calls
    }

    pub fn format_summary(&self) -> String {
        format!("predication_calls={}", self.calls.len())
    }
}

/// Sparse snapshot block size (1 MiB) (#50).
pub const SPARSE_BLOCK_BYTES: usize = 1024 * 1024;
/// Chunked readback window size (256 MiB) (#50).
pub const READBACK_CHUNK_BYTES: u64 = 256 * 1024 * 1024;
/// Minimum available commit headroom required before starting a capture (1 GiB) (#50).
pub const MIN_CAPTURE_COMMIT_BYTES: u64 = 1024 * 1024 * 1024;

/// Sparse 1 MiB block-allocated replay memory snapshot (#50).
#[derive(Debug, Default, Clone)]
pub struct SparseSnapshot {
    blocks: std::collections::BTreeMap<usize, Vec<u8>>,
}

impl SparseSnapshot {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn write_range(&mut self, offset: usize, data: &[u8]) {
        let mut cursor = offset;
        let mut remaining = data;
        while !remaining.is_empty() {
            let block_idx = cursor / SPARSE_BLOCK_BYTES;
            let in_block = cursor % SPARSE_BLOCK_BYTES;
            let take = remaining.len().min(SPARSE_BLOCK_BYTES - in_block);
            let block = self
                .blocks
                .entry(block_idx)
                .or_insert_with(|| vec![0u8; SPARSE_BLOCK_BYTES]);
            block[in_block..in_block + take].copy_from_slice(&remaining[..take]);
            cursor += take;
            remaining = &remaining[take..];
        }
    }

    pub fn read_byte(&self, offset: usize) -> u8 {
        let block_idx = offset / SPARSE_BLOCK_BYTES;
        let in_block = offset % SPARSE_BLOCK_BYTES;
        self.blocks.get(&block_idx).map_or(0, |b| b[in_block])
    }

    pub fn allocated_blocks(&self) -> usize {
        self.blocks.len()
    }
}

/// Splits a large GPU readback into `<= 256 MiB` `(offset, len)` chunks (#50).
pub fn plan_chunked_readback(total_bytes: u64) -> Vec<(u64, u64)> {
    let mut chunks = Vec::new();
    let mut offset = 0u64;
    while offset < total_bytes {
        let len = (total_bytes - offset).min(READBACK_CHUNK_BYTES);
        chunks.push((offset, len));
        offset += len;
    }
    chunks
}

/// Pre-capture 1 GiB commit headroom check (#50).
pub fn check_capture_commit_headroom(available_commit_bytes: u64) -> Result<(), String> {
    if available_commit_bytes < MIN_CAPTURE_COMMIT_BYTES {
        Err(format!(
            "insufficient commit headroom for capture: {} MiB < 1024 MiB",
            available_commit_bytes / (1024 * 1024)
        ))
    } else {
        Ok(())
    }
}

/// `D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT` bit stripped during replay (#51).
pub const D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT: u32 = 0x800;

/// Strips `CREATE_NOT_RESIDENT` from recorded heap flags for replay stability (#51).
pub const fn strip_create_not_resident(heap_flags: u32) -> u32 {
    heap_flags & !D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT
}

/// Returns the `<hash>-mask` twin cache key used during `--retranslate` (#51).
pub fn mask_twin_key(shader_hash: u64) -> String {
    format!("{shader_hash:016x}-mask")
}

/// Identifies face-program shaders that require LDS-bounds preservation during `--retranslate` (#51).
pub fn needs_face_lds_bounds(shader_name: &str) -> bool {
    let lower = shader_name.to_ascii_lowercase();
    lower.contains("face") && lower.contains("lds")
}

/// Program identity passed during offline `--retranslate` so face shaders match
/// live-play shared-memory bounds behavior and `<hash>-mask` pixel shaders are
/// kept separate from plain shaders (`7.4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetranslateProgramIdentity {
    pub program_name: String,
    pub shader_hash: u64,
    pub is_sample_mask_twin: bool,
}

impl RetranslateProgramIdentity {
    pub fn new(
        program_name: impl Into<String>,
        shader_hash: u64,
        is_sample_mask_twin: bool,
    ) -> Self {
        Self {
            program_name: program_name.into(),
            shader_hash,
            is_sample_mask_twin,
        }
    }

    /// Returns `true` when this face program omits shared-memory bounds checks
    /// during `--retranslate`, matching live play (`7.4`).
    pub fn omit_shared_memory_bounds(&self) -> bool {
        let lower = self.program_name.to_ascii_lowercase();
        lower.contains("face") && !needs_face_lds_bounds(&self.program_name)
    }

    /// Returns `<hash>-mask` for sample-mask twin pixel shaders and `<hash>` for plain shaders (`7.4`).
    pub fn cache_file_stem(&self) -> String {
        if self.is_sample_mask_twin {
            mask_twin_key(self.shader_hash)
        } else {
            format!("{:016x}", self.shader_hash)
        }
    }
}

#[cfg(test)]
mod retranslate_parity_tests {
    use super::*;

    #[test]
    fn retranslate_separates_mask_twins_and_preserves_face_program_identity() {
        let plain = RetranslateProgramIdentity::new("face_skin_ps", 0xABCD, false);
        let masked = RetranslateProgramIdentity::new("face_skin_ps", 0xABCD, true);
        assert_eq!(plain.cache_file_stem(), "000000000000abcd");
        assert_eq!(masked.cache_file_stem(), "000000000000abcd-mask");
        assert!(plain.omit_shared_memory_bounds());

        let lds_face = RetranslateProgramIdentity::new("face_lds_cs", 0x1234, false);
        assert!(!lds_face.omit_shared_memory_bounds());
    }
}
