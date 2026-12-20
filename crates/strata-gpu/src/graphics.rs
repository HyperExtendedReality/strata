//! Draws with translated vertex and pixel shaders: dynamic rendering into
//! colour images, no vertex buffers (vertex shaders fetch their own data
//! through BDA / typed buffers), the global set 0 and push constants.
//!
//! The viewport is flipped (negative height) so clip space follows the
//! console's D3D convention, +y up.

use ash::vk;

use crate::context::GpuError;
use crate::images::{GpuImage, ImageBindings, barrier_image};
use crate::runner::{ComputeRunner, PUSH_STAGES, spirv_hash};

/// `vkCmdDraw` / `vkCmdDrawIndexed` arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrawArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

/// GPU-indirect draw parameters (`vkCmdDrawIndirect` / `vkCmdDrawIndexedIndirect`
/// and their Vulkan 1.2 `*Count` variants).
#[derive(Debug, Clone, Copy)]
pub struct IndirectDrawArgs {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
    pub count_buffer: Option<(vk::Buffer, u64)>,
    /// When `true`, dispatch via `vkCmdDrawMeshTasksIndirect[Count]EXT` instead
    /// of vertex `vkCmdDraw[Indexed]Indirect[Count]`.
    pub mesh_tasks: bool,
}

/// Optional index buffer binding for indexed draws (`vkCmdBindIndexBuffer` + `vkCmdDrawIndexed`).
#[derive(Debug, Clone, Copy)]
pub struct IndexBufferBinding {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub index_type: vk::IndexType,
    pub vertex_offset: i32,
}

/// Full graphics pipeline state (rasterizer, depth/stencil, per-MRT blend, scissor).
#[derive(Debug, Clone)]
pub struct GraphicsPsoState {
    pub topology: vk::PrimitiveTopology,
    pub is_rectlist: bool,
    pub polygon_mode: vk::PolygonMode,
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_slope: f32,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: vk::CompareOp,
    pub stencil_test_enable: bool,
    pub stencil_front: vk::StencilOpState,
    pub stencil_back: vk::StencilOpState,
    /// `DepthClipEnable` off: depth is clamped instead of clipped.
    pub depth_clamp: bool,
    pub alpha_to_coverage: bool,
    pub depth_format: Option<vk::Format>,
    pub blend_attachments: Vec<vk::PipelineColorBlendAttachmentState>,
    /// Dynamic state (not part of the pipeline): the title's scissor.
    pub scissor: Option<vk::Rect2D>,
    /// Additional scissors (indices 1..16) for multi-viewport rendering.
    pub extra_scissors: Vec<vk::Rect2D>,
    /// Dynamic: the title's D3D viewport `[x, y, width, height, min_z,
    /// max_z]` (`None`: the whole target). Flipped to Vulkan's convention
    /// when recorded (D3D's +y is up in clip space).
    pub viewport: Option<[f32; 6]>,
    /// Additional D3D viewports (indices 1..16) for multi-viewport rendering.
    pub extra_viewports: Vec<[f32; 6]>,
    /// Dynamic: `OMSetStencilRef` (both faces, or the front one).
    pub stencil_reference: u32,
    /// Dynamic: `OMSetFrontAndBackStencilRef`'s back reference (`None`:
    /// the back face takes [`Self::stencil_reference`]).
    pub stencil_reference_back: Option<u32>,
    /// Dynamic: `OMSetBlendFactor`.
    pub blend_constants: [f32; 4],
    /// `OMSetDepthBounds`: enable depth bounds test when supported by hardware.
    pub depth_bounds_test_enable: bool,
    /// Dynamic: `OMSetDepthBounds` min/max.
    pub min_depth_bounds: f32,
    pub max_depth_bounds: f32,
    /// Tessellation patch control points (0 = no tessellation stage).
    pub patch_control_points: u32,
    /// Dynamic: `RSSetShadingRate` fragment size (`[1, 1]`, `[2, 2]`, etc.).
    pub shading_rate: [u32; 2],
    /// Dynamic: `RSSetShadingRate` combiner ops (`D3D12_SHADING_RATE_COMBINER`).
    pub shading_rate_combiners: [u32; 2],
    /// The pipeline's own `DepthBoundsTestEnable` (`None`: not known, the
    /// list's `OMSetDepthBounds` alone decides). D3D12 tests depth bounds
    /// only for a pipeline that enables it.
    pub pso_depth_bounds: Option<bool>,
    /// The console depth-stencil options' stencil reference bytes (test
    /// and operation, front and back) when any is non-zero; applied only
    /// under `STRATA_PSO_STENCIL_REF=1` until their meaning is confirmed.
    pub pso_stencil_refs: Option<[u8; 4]>,
}

/// Records the stencil references of `state`: one for both faces, or the
/// front and back ones of `OMSetFrontAndBackStencilRef`.
fn set_stencil_references(dev: &ash::Device, cmd: vk::CommandBuffer, state: &GraphicsPsoState) {
    // SAFETY: `cmd` is recording, with a pipeline whose stencil reference is dynamic.
    unsafe {
        match state.stencil_reference_back {
            Some(back) if back != state.stencil_reference => {
                dev.cmd_set_stencil_reference(
                    cmd,
                    vk::StencilFaceFlags::FRONT,
                    state.stencil_reference,
                );
                dev.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::BACK, back);
            }
            _ => dev.cmd_set_stencil_reference(
                cmd,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                state.stencil_reference,
            ),
        }
    }
}

/// Rewrites PSO blend factors when `B8G8R8X8` is backed by `B8G8R8A8` (Item 6).
pub const fn rewrite_blend_for_bgrx(factor: vk::BlendFactor) -> vk::BlendFactor {
    match factor {
        vk::BlendFactor::DST_ALPHA => vk::BlendFactor::ONE,
        vk::BlendFactor::ONE_MINUS_DST_ALPHA => vk::BlendFactor::ZERO,
        vk::BlendFactor::SRC_ALPHA_SATURATE => vk::BlendFactor::ZERO,
        other => other,
    }
}

/// `STRATA_NO_DRAWS=1` CPU ceiling profiler toggle (Item 61).
pub fn no_draws_enabled() -> bool {
    crate::envx::var("STRATA_NO_DRAWS").is_ok_and(|v| v == "1")
}

/// Driver shader-compile commit guard (default 4 GiB commit floor, Item 29).
#[derive(Debug, Clone)]
pub struct CompileMemGuard {
    pub commit_floor_bytes: u64,
    pub learned_compile_bytes: u64,
}

impl Default for CompileMemGuard {
    fn default() -> Self {
        let floor_mib = crate::envx::var("STRATA_COMPILE_COMMIT_FLOOR_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(4096);
        Self {
            commit_floor_bytes: floor_mib * 1024 * 1024,
            learned_compile_bytes: 96 * 1024 * 1024,
        }
    }
}

impl CompileMemGuard {
    pub fn max_concurrent_compiles(
        &self,
        available_commit_bytes: u64,
        physical_cores: usize,
    ) -> usize {
        if available_commit_bytes <= self.commit_floor_bytes {
            return 1;
        }
        let headroom = available_commit_bytes - self.commit_floor_bytes;
        let by_mem = (headroom / self.learned_compile_bytes.max(1)) as usize;
        // Section 11 invariant: never over-subscribe shader workers beyond physical cores.
        by_mem.clamp(1, physical_cores.max(1))
    }
}

/// Optional hardware query capture around a draw call (`VkQueryPool`).
#[derive(Debug, Default, Clone)]
pub struct DrawQueryResults {
    /// Set `true` to capture `VK_QUERY_TYPE_OCCLUSION` samples passed.
    pub capture_occlusion: bool,
    /// Set `true` to capture `VK_QUERY_TYPE_PIPELINE_STATISTICS`.
    pub capture_pipeline_stats: bool,
    /// Measure the submitted draw with Vulkan timestamps when available.
    pub capture_time: bool,
    pub gpu_ms: Option<f64>,
    /// Samples passing depth/stencil tests (populated after draw).
    pub samples_passed: u64,
    /// `D3D12_QUERY_DATA_PIPELINE_STATISTICS` (11 u64 counters in D3D12 order).
    pub pipeline_stats: [u64; 11],
    /// The draw was left out because its pipeline was still being built in
    /// the background: no query ran, so the counters above say nothing.
    pub left_out: bool,
}

/// Graphics draws left out because their pipeline was still being built.
static DRAWS_LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Graphics draws recorded with a built pipeline.
static DRAWS_RECORDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    static PREHASHED_STAGES: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// Shader stages for a No-API graphics draw (classic vertex or mesh pipeline).
#[derive(Debug, Clone, Copy)]
pub enum GraphicsStages<'a> {
    Classic {
        vs: &'a [u32],
        hs: Option<&'a [u32]>,
        ds: Option<&'a [u32]>,
        gs: Option<&'a [u32]>,
        ps: &'a [u32],
    },
    Mesh {
        task: Option<&'a [u32]>,
        mesh: &'a [u32],
        ps: &'a [u32],
    },
}

impl Default for GraphicsPsoState {
    fn default() -> Self {
        Self {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            is_rectlist: false,
            polygon_mode: vk::PolygonMode::FILL,
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::CLOCKWISE,
            depth_bias_enable: false,
            depth_bias_constant: 0.0,
            depth_bias_slope: 0.0,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: vk::CompareOp::LESS_OR_EQUAL,
            stencil_test_enable: false,
            stencil_front: vk::StencilOpState::default()
                .compare_op(vk::CompareOp::ALWAYS)
                .compare_mask(0xff)
                .write_mask(0xff),
            stencil_back: vk::StencilOpState::default()
                .compare_op(vk::CompareOp::ALWAYS)
                .compare_mask(0xff)
                .write_mask(0xff),
            depth_clamp: false,
            alpha_to_coverage: false,
            depth_format: None,
            blend_attachments: Vec::new(),
            scissor: None,
            extra_scissors: Vec::new(),
            viewport: None,
            extra_viewports: Vec::new(),
            stencil_reference: 0,
            stencil_reference_back: None,
            blend_constants: [0.0; 4],
            depth_bounds_test_enable: false,
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
            patch_control_points: 0,
            shading_rate: [1, 1],
            shading_rate_combiners: [0, 0],
            pso_depth_bounds: None,
            pso_stencil_refs: None,
        }
    }
}

impl GraphicsPsoState {
    // A pass with no attachments can still write storage buffers and images.
    // Use the union of the active viewports for its dynamic rendering area.
    fn viewport_area(&self, limits: [u32; 2]) -> Option<(u32, u32)> {
        let mut area = (0, 0);
        for &[x, y, w, h, _, _] in
            std::iter::once(self.viewport.as_ref()?).chain(self.extra_viewports.iter().take(15))
        {
            if ![x, y, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
                return None;
            }
            area.0 = area.0.max(((x + w).ceil() as u32).min(limits[0]));
            area.1 = area.1.max(((y + h).ceil() as u32).min(limits[1]));
        }
        (area.0 > 0 && area.1 > 0).then_some(area)
    }

    fn state_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x100_0000_01b3);
        };
        mix(&mut h, self.topology.as_raw() as u64);
        mix(&mut h, self.polygon_mode.as_raw() as u64);
        mix(&mut h, self.cull_mode.as_raw() as u64);
        mix(&mut h, self.front_face.as_raw() as u64);
        mix(&mut h, u64::from(self.depth_bias_enable));
        if self.depth_bias_enable {
            mix(&mut h, u64::from(self.depth_bias_constant.to_bits()));
            mix(&mut h, u64::from(self.depth_bias_slope.to_bits()));
        }
        mix(&mut h, u64::from(self.depth_test_enable));
        if self.depth_test_enable {
            mix(&mut h, u64::from(self.depth_write_enable));
            mix(&mut h, self.depth_compare_op.as_raw() as u64);
        }
        mix(&mut h, u64::from(self.stencil_test_enable));
        if self.stencil_test_enable {
            for st in [&self.stencil_front, &self.stencil_back] {
                mix(&mut h, st.fail_op.as_raw() as u64);
                mix(&mut h, st.pass_op.as_raw() as u64);
                mix(&mut h, st.depth_fail_op.as_raw() as u64);
                mix(&mut h, st.compare_op.as_raw() as u64);
                mix(&mut h, u64::from(st.compare_mask));
                mix(&mut h, u64::from(st.write_mask));
            }
        }
        mix(&mut h, u64::from(self.depth_clamp));
        mix(&mut h, u64::from(self.alpha_to_coverage));
        mix(&mut h, u64::from(self.depth_bounds_test_enable));
        mix(&mut h, u64::from(self.patch_control_points));
        mix(
            &mut h,
            self.depth_format.map_or(0, |f| f.as_raw() as u64 + 1),
        );
        // Collapse identical blend_attachments so redundant independent_blend
        // descriptors canonicalize to the same PSO hash.
        let all_identical = self.blend_attachments.len() > 1
            && self.blend_attachments.windows(2).all(|w| {
                w[0].blend_enable == w[1].blend_enable
                    && w[0].color_write_mask == w[1].color_write_mask
                    && (w[0].blend_enable == 0
                        || (w[0].src_color_blend_factor == w[1].src_color_blend_factor
                            && w[0].dst_color_blend_factor == w[1].dst_color_blend_factor
                            && w[0].color_blend_op == w[1].color_blend_op
                            && w[0].src_alpha_blend_factor == w[1].src_alpha_blend_factor
                            && w[0].dst_alpha_blend_factor == w[1].dst_alpha_blend_factor
                            && w[0].alpha_blend_op == w[1].alpha_blend_op))
            });
        mix(&mut h, self.blend_attachments.len() as u64);
        mix(&mut h, u64::from(all_identical));
        let slice = if all_identical {
            &self.blend_attachments[..1]
        } else {
            &self.blend_attachments[..]
        };
        for b in slice {
            mix(&mut h, u64::from(b.blend_enable));
            if b.blend_enable != 0 {
                mix(&mut h, b.src_color_blend_factor.as_raw() as u64);
                mix(&mut h, b.dst_color_blend_factor.as_raw() as u64);
                mix(&mut h, b.color_blend_op.as_raw() as u64);
                mix(&mut h, b.src_alpha_blend_factor.as_raw() as u64);
                mix(&mut h, b.dst_alpha_blend_factor.as_raw() as u64);
                mix(&mut h, b.alpha_blend_op.as_raw() as u64);
            }
            mix(&mut h, b.color_write_mask.as_raw() as u64);
        }
        h
    }
}

/// Per-key singleflight deduplicator so concurrent compiles of the same
/// pipeline key wait on the in-flight builder without serializing unrelated keys.
pub struct PipelineSingleflight<K: Eq + std::hash::Hash + Clone> {
    inflight: std::sync::Mutex<
        std::collections::HashMap<K, std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>>,
    >,
}

impl<K: Eq + std::hash::Hash + Clone> Default for PipelineSingleflight<K> {
    fn default() -> Self {
        Self {
            inflight: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }
}

impl<K: Eq + std::hash::Hash + Clone> PipelineSingleflight<K> {
    /// Returns `true` if this caller is the leader and must compile `key`, or
    /// waits until the leader finishes and returns `false`.
    pub fn acquire_or_wait(&self, key: &K) -> bool {
        let waiter = {
            let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pair) = map.get(key) {
                Some(std::sync::Arc::clone(pair))
            } else {
                map.insert(
                    key.clone(),
                    std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new())),
                );
                None
            }
        };
        if let Some(pair) = waiter {
            let (lock, cvar) = &*pair;
            let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*done {
                done = cvar.wait(done).unwrap_or_else(|e| e.into_inner());
            }
            false
        } else {
            true
        }
    }

    pub fn release(&self, key: &K) {
        let pair = {
            let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            map.remove(key)
        };
        if let Some(pair) = pair {
            let (lock, cvar) = &*pair;
            let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
            cvar.notify_all();
        }
    }
}

/// Non-blocking missing-pipeline frame wait cap: 80 ms during warmup (`< 60`
/// frames), 8 ms after frame 60 so gameplay never stalls on shader compilation.
#[derive(Debug, Clone, Copy)]
pub struct PipelineWaitBudget {
    pub warmup_frames: u64,
    pub warmup_cap: std::time::Duration,
    pub steady_cap: std::time::Duration,
}

impl Default for PipelineWaitBudget {
    fn default() -> Self {
        Self {
            warmup_frames: 60,
            warmup_cap: std::time::Duration::from_millis(80),
            steady_cap: std::time::Duration::from_millis(8),
        }
    }
}

impl PipelineWaitBudget {
    pub fn cap_for_frame(&self, frame: u64) -> std::time::Duration {
        if frame < self.warmup_frames {
            self.warmup_cap
        } else {
            self.steady_cap
        }
    }

    /// Creates a cross-thread [`crate::pso_async::SharedPipelineWaitBudget`] seeded
    /// with this budget's cap for `frame` and a guaranteed per-thread minimum floor
    /// (Item 1.11).
    pub fn into_shared_for_frame(
        &self,
        frame: u64,
        thread_floor: std::time::Duration,
    ) -> crate::pso_async::SharedPipelineWaitBudget {
        let shared = crate::pso_async::SharedPipelineWaitBudget::new(
            self.cap_for_frame(frame),
            thread_floor,
        );
        shared.reset_frame_monotonic(frame);
        shared
    }
}

/// Spawns a shader/pipeline compiler thread with a 64 MiB stack (required for
/// deep NVIDIA/AMD driver shader compiler recursion).
pub fn spawn_compiler_thread<F, R>(f: F) -> std::io::Result<std::thread::JoinHandle<R>>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    std::thread::Builder::new()
        .name("strata-pso-compile".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            crate::async_submit::apply_primary_ccd_affinity();
            f()
        })
}

/// Graphics pipelines by (primary stage hash, fragment hash, colour formats + extra stage & state hash).
pub(crate) type GfxKey = (u64, u64, Vec<i32>);

fn vrs_combiner(op: u32) -> vk::FragmentShadingRateCombinerOpKHR {
    match op {
        1 => vk::FragmentShadingRateCombinerOpKHR::REPLACE,
        2 => vk::FragmentShadingRateCombinerOpKHR::MIN,
        3 => vk::FragmentShadingRateCombinerOpKHR::MAX,
        4 => vk::FragmentShadingRateCombinerOpKHR::MUL,
        _ => vk::FragmentShadingRateCombinerOpKHR::KEEP,
    }
}

impl ComputeRunner {
    pub fn precompile_graphics(
        &self,
        stages: GraphicsStages<'_>,
        formats: &[vk::Format],
        state: &GraphicsPsoState,
    ) -> Result<(), GpuError> {
        self.gfx_pipeline_for_stages(stages, formats, state)
            .map(|_| ())
    }

    /// Runs `f` with precomputed `(vs_or_mesh_hash, ps_hash)` so [`Self::gfx_key`]
    /// avoids re-hashing immutable SPIR-V slices on every draw call.
    pub fn with_stage_hashes<R>(&self, h0: u64, h1: u64, f: impl FnOnce() -> R) -> R {
        struct Guard((u64, u64));
        impl Drop for Guard {
            fn drop(&mut self) {
                PREHASHED_STAGES.with(|c| c.set(self.0));
            }
        }
        let prev = PREHASHED_STAGES.with(|c| c.replace((h0, h1)));
        let _guard = Guard(prev);
        f()
    }

    /// The key [`Self::gfx_pipeline_for_stages`] keeps a pipeline under.
    pub(crate) fn gfx_key(
        stages_in: GraphicsStages<'_>,
        formats: &[vk::Format],
        state: &GraphicsPsoState,
    ) -> GfxKey {
        let (ph0, ph1) = PREHASHED_STAGES.with(std::cell::Cell::get);
        let mut fmt_key = vec![formats.len() as i32];
        fmt_key.extend(formats.iter().map(|format| format.as_raw()));
        let sh = state.state_hash();
        fmt_key.push(sh as i32);
        fmt_key.push((sh >> 32) as i32);
        let (h0, h1, is_mesh, has_tess) = match stages_in {
            GraphicsStages::Classic { vs, hs, ds, gs, ps } => {
                fmt_key.push(0); // classic stage layout
                for stage in [hs, ds, gs] {
                    fmt_key.push(i32::from(stage.is_some()));
                    let hash = stage.map_or(0, spirv_hash);
                    fmt_key.extend([hash as i32, (hash >> 32) as i32]);
                }
                (
                    if ph0 != 0 { ph0 } else { spirv_hash(vs) },
                    if ph1 != 0 { ph1 } else { spirv_hash(ps) },
                    false,
                    hs.is_some() && ds.is_some(),
                )
            }
            GraphicsStages::Mesh { task, mesh, ps } => {
                let th = task.map_or(0u64, spirv_hash);
                fmt_key.push(1); // mesh stage layout
                fmt_key.push(i32::from(task.is_some()));
                fmt_key.push(th as i32);
                fmt_key.push((th >> 32) as i32);
                (
                    if ph0 != 0 { ph0 } else { spirv_hash(mesh) },
                    if ph1 != 0 { ph1 } else { spirv_hash(ps) },
                    true,
                    false,
                )
            }
        };
        let _ = (is_mesh, has_tess);
        (h0, h1, fmt_key)
    }

    pub(crate) fn gfx_pipeline_for_stages(
        &self,
        stages_in: GraphicsStages<'_>,
        formats: &[vk::Format],
        state: &GraphicsPsoState,
    ) -> Result<vk::Pipeline, GpuError> {
        let entered = std::time::Instant::now();
        let key: GfxKey = Self::gfx_key(stages_in, formats, state);
        let (h0, h1) = (key.0, key.1);
        let (is_mesh, has_tess) = match stages_in {
            GraphicsStages::Classic { hs, ds, .. } => (false, hs.is_some() && ds.is_some()),
            GraphicsStages::Mesh { .. } => (true, false),
        };
        if let Some(&(_, p)) = self
            .gfx_pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(p);
        }
        if crate::pipeline_refused::driver_crash::crashed_before(
            crate::pipeline_refused::driver_crash::graphics_id(h0, h1),
        ) {
            return Err(GpuError::Unsupported(
                "pipeline crashed the driver or lost the device in an earlier run",
            ));
        }
        struct SingleflightGuard<'a> {
            sf: &'a PipelineSingleflight<GfxKey>,
            key: GfxKey,
            active: bool,
        }
        impl Drop for SingleflightGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    self.sf.release(&self.key);
                }
            }
        }
        let _wait_cap = self.pipeline_wait_cap(0);
        let is_leader = self.gfx_singleflight.acquire_or_wait(&key);
        let same_key_done = std::time::Instant::now();
        let _sf_guard = SingleflightGuard {
            sf: &self.gfx_singleflight,
            key: key.clone(),
            active: is_leader,
        };
        if !is_leader
            && let Some(&(_, p)) = self
                .gfx_pipelines
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
        {
            return Ok(p);
        }
        let _cache = self
            .pipeline_cache_lock
            .read()
            .unwrap_or_else(|e| e.into_inner());
        LAST_BUILD.with(|b| {
            b.set([
                same_key_done.duration_since(entered).as_millis() as u32,
                same_key_done.elapsed().as_millis() as u32,
                0,
            ])
        });
        if let Some(&(_, p)) = self
            .gfx_pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(p);
        }
        match stages_in {
            GraphicsStages::Classic { vs, hs, ds, gs, ps } => {
                for words in [Some(vs), hs, ds, gs, Some(ps)].into_iter().flatten() {
                    self.check_shader_requirements(words)?;
                }
            }
            GraphicsStages::Mesh { task, mesh, ps } => {
                let limits = self
                    .mesh_output_limits
                    .ok_or(GpuError::Unsupported("adapter has no mesh shader support"))?;
                if task.is_some() && !self.task_shader {
                    return Err(GpuError::Unsupported("adapter has no task shader support"));
                }
                check_mesh_outputs(mesh, limits)?;
                for words in [task, Some(mesh), Some(ps)].into_iter().flatten() {
                    self.check_shader_requirements(words)?;
                }
            }
        }
        let _start = std::time::Instant::now();
        // SAFETY: plain object creation; modules are kept with the pipeline.
        unsafe {
            let mut modules: Vec<vk::ShaderModule> = Vec::new();
            let mut stage_infos: Vec<vk::PipelineShaderStageCreateInfo> = Vec::new();
            let name = c"main";
            let add_stage = |flag: vk::ShaderStageFlags,
                             code: &[u32],
                             modules: &mut Vec<vk::ShaderModule>,
                             stage_infos: &mut Vec<vk::PipelineShaderStageCreateInfo>|
             -> Result<(), GpuError> {
                let m = self.device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(code),
                    None,
                )?;
                modules.push(m);
                stage_infos.push(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(flag)
                        .module(m)
                        .name(name),
                );
                Ok(())
            };
            let init_res: Result<(), GpuError> = match stages_in {
                GraphicsStages::Classic { vs, hs, ds, gs, ps } => add_stage(
                    vk::ShaderStageFlags::VERTEX,
                    vs,
                    &mut modules,
                    &mut stage_infos,
                )
                .and_then(|_| {
                    if let (Some(h), Some(d)) = (hs, ds) {
                        add_stage(
                            vk::ShaderStageFlags::TESSELLATION_CONTROL,
                            h,
                            &mut modules,
                            &mut stage_infos,
                        )?;
                        add_stage(
                            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
                            d,
                            &mut modules,
                            &mut stage_infos,
                        )?;
                    }
                    if let Some(g) = gs {
                        add_stage(
                            vk::ShaderStageFlags::GEOMETRY,
                            g,
                            &mut modules,
                            &mut stage_infos,
                        )?;
                    }
                    add_stage(
                        vk::ShaderStageFlags::FRAGMENT,
                        ps,
                        &mut modules,
                        &mut stage_infos,
                    )
                }),
                GraphicsStages::Mesh { task, mesh, ps } => {
                    let r = if let Some(t) = task {
                        add_stage(
                            vk::ShaderStageFlags::TASK_EXT,
                            t,
                            &mut modules,
                            &mut stage_infos,
                        )
                    } else {
                        Ok(())
                    };
                    r.and_then(|_| {
                        add_stage(
                            vk::ShaderStageFlags::MESH_EXT,
                            mesh,
                            &mut modules,
                            &mut stage_infos,
                        )
                    })
                    .and_then(|_| {
                        add_stage(
                            vk::ShaderStageFlags::FRAGMENT,
                            ps,
                            &mut modules,
                            &mut stage_infos,
                        )
                    })
                }
            };
            if let Err(e) = init_res {
                for m in modules {
                    self.device.destroy_shader_module(m, None);
                }
                return Err(e);
            }
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let topo = if has_tess {
                vk::PrimitiveTopology::PATCH_LIST
            } else {
                state.topology
            };
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topo);
            let tess_state = vk::PipelineTessellationStateCreateInfo::default()
                .patch_control_points(state.patch_control_points.max(1));
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .depth_clamp_enable(state.depth_clamp && self.depth_clamp)
                .polygon_mode(state.polygon_mode)
                .cull_mode(state.cull_mode)
                .front_face(state.front_face)
                .depth_bias_enable(state.depth_bias_enable)
                .depth_bias_constant_factor(state.depth_bias_constant)
                .depth_bias_slope_factor(state.depth_bias_slope)
                .line_width(1.0);
            let use_depth_bounds = state.depth_bounds_test_enable && self.depth_bounds;
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(state.depth_test_enable)
                .depth_write_enable(state.depth_write_enable)
                .depth_compare_op(state.depth_compare_op)
                .depth_bounds_test_enable(use_depth_bounds)
                .stencil_test_enable(state.stencil_test_enable)
                .front(state.stencil_front)
                .back(state.stencil_back);
            let ms = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1)
                .alpha_to_coverage_enable(state.alpha_to_coverage);
            let mut blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> =
                if state.blend_attachments.len() == formats.len() {
                    state.blend_attachments.clone()
                } else {
                    formats
                        .iter()
                        .map(|_| {
                            vk::PipelineColorBlendAttachmentState::default()
                                .color_write_mask(vk::ColorComponentFlags::RGBA)
                        })
                        .collect()
                };
            // Blending on integer render targets is invalid in Vulkan (matches vodka-rdna).
            for (att, &fmt) in blend_attachments.iter_mut().zip(formats.iter()) {
                if matches!(
                    fmt,
                    vk::Format::R8_UINT
                        | vk::Format::R8_SINT
                        | vk::Format::R8G8_UINT
                        | vk::Format::R8G8_SINT
                        | vk::Format::R8G8B8A8_UINT
                        | vk::Format::R8G8B8A8_SINT
                        | vk::Format::R16_UINT
                        | vk::Format::R16_SINT
                        | vk::Format::R16G16_UINT
                        | vk::Format::R16G16_SINT
                        | vk::Format::R16G16B16A16_UINT
                        | vk::Format::R16G16B16A16_SINT
                        | vk::Format::R32_UINT
                        | vk::Format::R32_SINT
                        | vk::Format::R32G32_UINT
                        | vk::Format::R32G32_SINT
                        | vk::Format::R32G32B32A32_UINT
                        | vk::Format::R32G32B32A32_SINT
                        | vk::Format::A2B10G10R10_UINT_PACK32
                        | vk::Format::A2B10G10R10_SINT_PACK32
                        | vk::Format::A2R10G10B10_UINT_PACK32
                        | vk::Format::A2R10G10B10_SINT_PACK32
                ) {
                    att.blend_enable = vk::FALSE;
                }
            }
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let mut dynamic_states = vec![
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::STENCIL_REFERENCE,
                vk::DynamicState::BLEND_CONSTANTS,
            ];
            if use_depth_bounds {
                dynamic_states.push(vk::DynamicState::DEPTH_BOUNDS);
            }
            if self.fragment_shading_rate {
                dynamic_states.push(vk::DynamicState::FRAGMENT_SHADING_RATE_KHR);
            }
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let mut rendering =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(formats);
            if let Some(dfmt) = state.depth_format {
                rendering = rendering.depth_attachment_format(dfmt);
                if crate::images::aspect_of(dfmt).contains(vk::ImageAspectFlags::STENCIL) {
                    rendering = rendering.stencil_attachment_format(dfmt);
                }
            }
            let mut gpci = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stage_infos)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .depth_stencil_state(&depth_stencil)
                .multisample_state(&ms)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(self.pipe_layout)
                .push_next(&mut rendering);
            if !is_mesh {
                gpci = gpci
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&assembly);
                if has_tess {
                    gpci = gpci.tessellation_state(&tess_state);
                }
            }
            let ci = [gpci];
            let _compile_token =
                crate::compilemem::CompileMemoryGuard::global().try_begin_graphics(true, false);
            let _in_flight = crate::pipeline_in_flight::PipelineInFlightGuard::enter(
                if is_mesh {
                    crate::pipeline_in_flight::PipelineKind::Mesh
                } else {
                    crate::pipeline_in_flight::PipelineKind::Graphics
                },
                modules.len() as u32,
                key.0,
                key.1,
            );
            let compile_start = std::time::Instant::now();
            let at_once = compile_stats::begin();
            crate::pipeline_usage::note_compiled();
            // Vodka `pipeline/blobs.rs`: this pipeline's own cache on disk.
            let blob = crate::pipeline_blobs::open(
                &self.device,
                crate::pipeline_blobs::key_of(
                    [1, key.0, key.1]
                        .into_iter()
                        .chain(key.2.iter().map(|&w| u64::from(w as u32))),
                ),
            );
            let created = self.device.create_graphics_pipelines(
                blob.as_ref().map_or_else(|| self.pipeline_cache(), |b| b.cache),
                &ci,
                None,
            );
            if let Some(b) = blob {
                b.finish(&self.device, created.is_ok());
            }
            let elapsed = compile_start.elapsed();
            compile_stats::end(elapsed, at_once);
            let pipeline = match created {
                Ok(p) => p[0],
                Err((_, e)) => {
                    crate::perf::pipeline_errors(1);
                    for m in modules {
                        self.device.destroy_shader_module(m, None);
                    }
                    return Err(e.into());
                }
            };
            let key_words: Vec<_> = key.2.iter().map(|&word| word as u32).collect();
            LAST_BUILD.with(|b| {
                let mut v = b.get();
                v[2] = elapsed.as_millis() as u32;
                b.set(v);
            });
            crate::perf::pipeline_creation_ns(elapsed.as_nanos() as u64);
            if elapsed >= std::time::Duration::from_millis(50)
                || crate::envx::var("STRATA_PERSIST_ALL_PSOS").is_ok_and(|v| v == "1")
            {
                self.record_pipeline(
                    format!(
                        "gs-{:016x}-{:016x}-{:016x}",
                        key.0,
                        key.1,
                        spirv_hash(&key_words)
                    ),
                    true,
                    elapsed,
                    || crate::pipeline_usage::Recipe::graphics(stages_in, formats, state),
                );
            }
            crate::pipeline_refused::work::name(
                vk::Handle::as_raw(pipeline),
                crate::pipeline_refused::driver_crash::graphics_id(key.0, key.1),
            );
            self.gfx_pipelines
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, (modules, pipeline));
            Ok(pipeline)
        }
    }

    /// Draws `args` with `vs`/`ps` into `targets` using default PSO state.
    pub fn draw_spirv(
        &self,
        vs: &[u32],
        ps: &[u32],
        push: &[u8],
        args: DrawArgs,
        targets: &[&GpuImage],
        images: &ImageBindings,
    ) -> Result<(), GpuError> {
        self.draw_spirv_with_state(
            vs,
            ps,
            push,
            args,
            targets,
            None,
            None,
            images,
            &GraphicsPsoState::default(),
        )
    }

    /// Draws `args` with full [`GraphicsPsoState`], optional depth attachment, and
    /// optional index buffer binding.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_spirv_with_state(
        &self,
        vs: &[u32],
        ps: &[u32],
        push: &[u8],
        args: DrawArgs,
        targets: &[&GpuImage],
        depth_target: Option<&GpuImage>,
        index_buffer: Option<IndexBufferBinding>,
        images: &ImageBindings,
        state: &GraphicsPsoState,
    ) -> Result<(), GpuError> {
        self.draw_stages_with_state(
            GraphicsStages::Classic {
                vs,
                hs: None,
                ds: None,
                gs: None,
                ps,
            },
            push,
            Some(args),
            None,
            targets,
            depth_target,
            index_buffer,
            images,
            state,
            None,
        )
    }

    /// Draws a mesh/amplification pipeline (`VK_EXT_mesh_shader`) with No-API dynamic rendering.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_mesh_with_state(
        &self,
        task: Option<&[u32]>,
        mesh: &[u32],
        ps: &[u32],
        push: &[u8],
        groups: [u32; 3],
        targets: &[&GpuImage],
        depth_target: Option<&GpuImage>,
        images: &ImageBindings,
        state: &GraphicsPsoState,
        query: Option<&mut DrawQueryResults>,
    ) -> Result<(), GpuError> {
        if !self.mesh_shader || self.ext_mesh_shader.is_none() {
            return Err(GpuError::Vk(vk::Result::ERROR_EXTENSION_NOT_PRESENT));
        }
        self.draw_stages_with_state(
            GraphicsStages::Mesh { task, mesh, ps },
            push,
            None,
            Some(groups),
            targets,
            depth_target,
            None,
            images,
            state,
            query,
        )
    }

    /// Unified No-API graphics draw supporting classic (VS + optional HS/DS/GS + PS)
    /// and mesh (optional AS/Task + MS + PS) pipelines, dynamic depth bounds, VRS,
    /// and hardware `VkQueryPool` occlusion + pipeline-statistics capture.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_stages_with_state(
        &self,
        stages: GraphicsStages<'_>,
        push: &[u8],
        args: Option<DrawArgs>,
        mesh_groups: Option<[u32; 3]>,
        targets: &[&GpuImage],
        depth_target: Option<&GpuImage>,
        index_buffer: Option<IndexBufferBinding>,
        images: &ImageBindings,
        state: &GraphicsPsoState,
        query: Option<&mut DrawQueryResults>,
    ) -> Result<(), GpuError> {
        let targets: Vec<_> = targets.iter().copied().map(Some).collect();
        self.draw_attachment_slots(
            stages,
            push,
            args,
            mesh_groups,
            &targets,
            depth_target,
            index_buffer,
            images,
            state,
            query,
        )
    }

    /// Draws with explicit color attachment locations, including unbound slots.
    pub fn draw_attachment_slots(
        &self,
        stages: GraphicsStages<'_>,
        push: &[u8],
        args: Option<DrawArgs>,
        mesh_groups: Option<[u32; 3]>,
        targets: &[Option<&GpuImage>],
        depth_target: Option<&GpuImage>,
        index_buffer: Option<IndexBufferBinding>,
        images: &ImageBindings,
        state: &GraphicsPsoState,
        query: Option<&mut DrawQueryResults>,
    ) -> Result<(), GpuError> {
        self.draw_attachment_slots_inner(
            stages,
            push,
            args,
            None,
            mesh_groups,
            targets,
            depth_target,
            index_buffer,
            images,
            state,
            query,
        )
    }

    /// Draws GPU-indirectly (`vkCmdDrawIndirect` / `vkCmdDrawIndexedIndirect`
    /// or their `*Count` variants) with explicit color attachment slots.
    pub fn draw_attachment_slots_indirect(
        &self,
        stages: GraphicsStages<'_>,
        push: &[u8],
        indirect: IndirectDrawArgs,
        targets: &[Option<&GpuImage>],
        depth_target: Option<&GpuImage>,
        index_buffer: Option<IndexBufferBinding>,
        images: &ImageBindings,
        state: &GraphicsPsoState,
        query: Option<&mut DrawQueryResults>,
    ) -> Result<(), GpuError> {
        self.draw_attachment_slots_inner(
            stages,
            push,
            None,
            Some(indirect),
            None,
            targets,
            depth_target,
            index_buffer,
            images,
            state,
            query,
        )
    }

    fn draw_attachment_slots_inner(
        &self,
        stages: GraphicsStages<'_>,
        push: &[u8],
        args: Option<DrawArgs>,
        indirect: Option<IndirectDrawArgs>,
        mesh_groups: Option<[u32; 3]>,
        targets: &[Option<&GpuImage>],
        depth_target: Option<&GpuImage>,
        index_buffer: Option<IndexBufferBinding>,
        images: &ImageBindings,
        state: &GraphicsPsoState,
        query: Option<&mut DrawQueryResults>,
    ) -> Result<(), GpuError> {
        let (w, h) = match targets.iter().copied().flatten().next().or(depth_target) {
            Some(first) => (first.width, first.height),
            None if targets.is_empty() => {
                let Some(area) = state.viewport_area(self.framebuffer_limits) else {
                    return Ok(());
                };
                area
            }
            None => return Ok(()),
        };
        let mut formats_stack = [vk::Format::UNDEFINED; 8];
        let formats_heap;
        let formats: &[vk::Format] = if targets.len() <= 8 {
            for (slot, dst) in targets.iter().zip(formats_stack.iter_mut()) {
                *dst = slot.map_or(vk::Format::UNDEFINED, |image| image.format);
            }
            &formats_stack[..targets.len()]
        } else {
            formats_heap = targets
                .iter()
                .map(|slot| slot.map_or(vk::Format::UNDEFINED, |image| image.format))
                .collect::<Vec<_>>();
            &formats_heap
        };
        let mut state_with_depth;
        let state = match depth_target {
            Some(d) if state.depth_format != Some(d.format) => {
                state_with_depth = state.clone();
                state_with_depth.depth_format = Some(d.format);
                &state_with_depth
            }
            None if state.depth_format.is_some() => {
                state_with_depth = state.clone();
                state_with_depth.depth_format = None;
                state_with_depth.depth_test_enable = false;
                state_with_depth.depth_write_enable = false;
                state_with_depth.stencil_test_enable = false;
                &state_with_depth
            }
            _ => state,
        };
        let Some(pipeline) = self.gfx_pipeline_or_build(stages, formats, state)? else {
            // Still being built: this draw is left out (as DXVK's async
            // pipelines do) rather than holding the title's frame.
            if let Some(q) = query {
                q.left_out = true;
            }
            let n = DRAWS_LEFT_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                eprintln!(
                    "[strata-gpu] draws left out while their pipeline is built: {n} (drawn meanwhile: {})",
                    DRAWS_RECORDED.load(std::sync::atomic::Ordering::Relaxed)
                );
            }
            return Ok(());
        };
        let n = DRAWS_RECORDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() && n >= 1024 {
            eprintln!(
                "[strata-gpu] draws recorded: {n} (left out while their pipeline was built: {})",
                DRAWS_LEFT_OUT.load(std::sync::atomic::Ordering::Relaxed)
            );
        }
        // SAFETY: freed after the submission is waited on.
        let set = unsafe { self.image_set(images)? };
        let mut query = query;
        if let Some(q) = query.as_deref_mut() {
            q.left_out = false;
        }

        let want_occ = query.as_ref().is_some_and(|q| q.capture_occlusion);
        let want_stats = query
            .as_ref()
            .is_some_and(|q| q.capture_pipeline_stats && self.pipeline_statistics_query);
        let occ_pool = if want_occ {
            Some(unsafe {
                self.device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::OCCLUSION)
                        .query_count(1),
                    None,
                )?
            })
        } else {
            None
        };
        let stats_flags = vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_VERTICES
            | vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_PRIMITIVES
            | vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS
            | vk::QueryPipelineStatisticFlags::GEOMETRY_SHADER_INVOCATIONS
            | vk::QueryPipelineStatisticFlags::GEOMETRY_SHADER_PRIMITIVES
            | vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS
            | vk::QueryPipelineStatisticFlags::CLIPPING_PRIMITIVES
            | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS
            | vk::QueryPipelineStatisticFlags::TESSELLATION_CONTROL_SHADER_PATCHES
            | vk::QueryPipelineStatisticFlags::TESSELLATION_EVALUATION_SHADER_INVOCATIONS
            | vk::QueryPipelineStatisticFlags::COMPUTE_SHADER_INVOCATIONS;
        let stats_pool = if want_stats {
            Some(unsafe {
                self.device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::PIPELINE_STATISTICS)
                        .pipeline_statistics(stats_flags)
                        .query_count(1),
                    None,
                )?
            })
        } else {
            None
        };
        let time_pool =
            if self.timestamp_bits != 0 && query.as_ref().is_some_and(|q| q.capture_time) {
                unsafe {
                    self.device.create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(vk::QueryType::TIMESTAMP)
                            .query_count(2),
                        None,
                    )
                }
                .ok()
            } else {
                None
            };

        // Query results are read right after: this submission waits.
        let _no_defer = (time_pool.is_some() || occ_pool.is_some() || stats_pool.is_some())
            .then(|| self.hold_off_deferral());

        let has_stencil = depth_target.is_some_and(|d| {
            crate::images::aspect_of(d.format).contains(vk::ImageAspectFlags::STENCIL)
        });
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: w,
                height: h,
            },
        };
        let to_vk_vp = |[vx, vy, vw, vh, zmin, zmax]: [f32; 6]| vk::Viewport {
            x: vx,
            y: vy + vh,
            width: vw,
            height: -vh,
            min_depth: zmin,
            max_depth: zmax,
        };
        let first_vp = state
            .viewport
            .unwrap_or([0.0, 0.0, w as f32, h as f32, 0.0, 1.0]);
        let mut vps_arr = [vk::Viewport::default(); 16];
        vps_arr[0] = to_vk_vp(first_vp);
        let mut vps_len = 1usize;
        for &extra in &state.extra_viewports {
            if vps_len >= 16 {
                break;
            }
            vps_arr[vps_len] = to_vk_vp(extra);
            vps_len += 1;
        }
        let mut scissors_arr = [vk::Rect2D::default(); 16];
        scissors_arr[0] = state.scissor.unwrap_or(area);
        let mut scissors_len = 1usize;
        for &extra in &state.extra_scissors {
            if scissors_len >= 16 {
                break;
            }
            scissors_arr[scissors_len] = extra;
            scissors_len += 1;
        }

        // Fast path: merge consecutive draws targeting the same color/depth
        // attachments into one open dynamic render pass inside the batch.
        let mut merged_result: Option<Result<(), GpuError>> = None;
        if time_pool.is_none()
            && occ_pool.is_none()
            && stats_pool.is_none()
            && targets.len() <= 8
            && crate::batch::in_title_work()
        {
            let mut color_views = [vk::ImageView::null(); 8];
            let mut rp_attachments = [(vk::Image::null(), vk::ImageAspectFlags::empty()); 9];
            let mut att_count = 0usize;
            for (i, slot) in targets.iter().enumerate() {
                if let Some(t) = slot {
                    color_views[i] = t.view;
                    rp_attachments[att_count] = (t.image, crate::images::aspect_of(t.format));
                    att_count += 1;
                }
            }
            let depth_view = depth_target
                .map(|d| d.depth_stencil_attachment_view.unwrap_or(d.view))
                .unwrap_or(vk::ImageView::null());
            if let Some(d) = depth_target {
                rp_attachments[att_count] = (d.image, crate::images::aspect_of(d.format));
                att_count += 1;
            }
            let rp_key = crate::batch::ActiveRenderPass {
                color_views,
                color_count: targets.len() as u8,
                depth_view,
                width: w,
                height: h,
                attachments: rp_attachments,
                attachment_count: att_count as u8,
            };
            let self_sample = images.textures.iter().flatten().any(|(v, _, _)| {
                (*v != vk::ImageView::null())
                    && (color_views[..targets.len()].contains(v)
                        || (depth_view != vk::ImageView::null() && *v == depth_view))
            }) || images.storage.iter().flatten().any(|(v, _)| {
                (*v != vk::ImageView::null())
                    && (color_views[..targets.len()].contains(v)
                        || (depth_view != vk::ImageView::null() && *v == depth_view))
            });
            let force_new_pass = self_sample;
            let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            let rec = unsafe {
                self.record_draw_in_batch(
                    &rp_key,
                    pipeline,
                    set,
                    force_new_pass,
                    |dev, cmd| {
                        for t in targets.iter().copied().flatten().chain(depth_target) {
                            crate::images::barrier_image_for_attachment(dev, cmd, t);
                        }
                        let gfx_barrier = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                            .dst_stage_mask(
                                vk::PipelineStageFlags2::DRAW_INDIRECT
                                    | vk::PipelineStageFlags2::INDEX_INPUT
                                    | vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT
                                    | vk::PipelineStageFlags2::ALL_GRAPHICS,
                            )
                            .dst_access_mask(
                                vk::AccessFlags2::INDIRECT_COMMAND_READ
                                    | vk::AccessFlags2::INDEX_READ
                                    | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
                                    | vk::AccessFlags2::SHADER_READ
                                    | vk::AccessFlags2::SHADER_WRITE,
                            )];
                        dev.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().memory_barriers(&gfx_barrier),
                        );
                        let mut att_arr = [vk::RenderingAttachmentInfo::default(); 8];
                        for (i, slot) in targets.iter().enumerate() {
                            if let Some(t) = slot {
                                att_arr[i] = vk::RenderingAttachmentInfo::default()
                                    .image_view(t.view)
                                    .image_layout(vk::ImageLayout::GENERAL)
                                    .load_op(vk::AttachmentLoadOp::LOAD)
                                    .store_op(vk::AttachmentStoreOp::STORE);
                            }
                        }
                        let depth_att = depth_target.map(|d| {
                            vk::RenderingAttachmentInfo::default()
                                .image_view(d.depth_stencil_attachment_view.unwrap_or(d.view))
                                .image_layout(vk::ImageLayout::GENERAL)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::STORE)
                        });
                        let mut render_info = vk::RenderingInfo::default()
                            .render_area(area)
                            .layer_count(1)
                            .color_attachments(&att_arr[..targets.len()]);
                        if let Some(ref da) = depth_att {
                            render_info = render_info.depth_attachment(da);
                            if has_stencil {
                                render_info = render_info.stencil_attachment(da);
                            }
                        }
                        dev.cmd_begin_rendering(cmd, &render_info);
                    },
                    |dev, cmd, already_bound| {
                        if !already_bound {
                            self.last_bound_pipeline.store(
                                vk::Handle::as_raw(pipeline),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                            dev.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                self.pipe_layout,
                                0,
                                &[set],
                                &[],
                            );
                        }
                        if !push.is_empty() {
                            dev.cmd_push_constants(cmd, self.pipe_layout, PUSH_STAGES, 0, push);
                        }
                        let gfx_state = crate::batch::LastGfxState {
                            viewport0: first_vp.map(f32::to_bits),
                            extra_vp_count: (vps_len - 1) as u8,
                            scissor0: [
                                scissors_arr[0].offset.x,
                                scissors_arr[0].offset.y,
                                scissors_arr[0].extent.width as i32,
                                scissors_arr[0].extent.height as i32,
                            ],
                            extra_sc_count: (scissors_len - 1) as u8,
                            stencil_ref: state.stencil_reference,
                            stencil_ref_back: state
                                .stencil_reference_back
                                .unwrap_or(state.stencil_reference),
                            blend_constants: state.blend_constants.map(f32::to_bits),
                        };
                        if !self.check_and_update_gfx_state(gfx_state) {
                            dev.cmd_set_viewport(cmd, 0, &vps_arr[..vps_len]);
                            dev.cmd_set_scissor(cmd, 0, &scissors_arr[..scissors_len]);
                            set_stencil_references(dev, cmd, &state);
                            dev.cmd_set_blend_constants(cmd, &state.blend_constants);
                        }
                        if state.depth_bounds_test_enable
                            && self.depth_bounds
                            && !self.check_and_update_depth_bounds([
                                state.min_depth_bounds.to_bits(),
                                state.max_depth_bounds.to_bits(),
                            ])
                        {
                            dev.cmd_set_depth_bounds(
                                cmd,
                                state.min_depth_bounds,
                                state.max_depth_bounds,
                            );
                        }
                        if let Some(vrs) = &self.khr_fragment_shading_rate {
                            let effective_rate =
                                if targets.iter().all(|t| t.is_none()) || depth_target.is_none() {
                                    [1, 1]
                                } else {
                                    state.shading_rate
                                };
                            if !self.check_and_update_shading_rate((
                                effective_rate,
                                state.shading_rate_combiners,
                            )) {
                                let frag_size = vk::Extent2D {
                                    width: effective_rate[0].max(1),
                                    height: effective_rate[1].max(1),
                                };
                                let combiners = [
                                    vrs_combiner(state.shading_rate_combiners[0]),
                                    vrs_combiner(state.shading_rate_combiners[1]),
                                ];
                                (vrs.fp().cmd_set_fragment_shading_rate_khr)(
                                    cmd, &frag_size, &combiners,
                                );
                            }
                        }
                        if let (Some(groups), Some(mesh_ext)) = (mesh_groups, &self.ext_mesh_shader)
                        {
                            mesh_ext.cmd_draw_mesh_tasks(cmd, groups[0], groups[1], groups[2]);
                            if self.quirks.intel_arc_mesh_rest {
                                if let Ok(rest_pipe) = self.get_or_create_mesh_rest_pipeline() {
                                    dev.cmd_bind_pipeline(
                                        cmd,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        rest_pipe,
                                    );
                                }
                            }
                        } else if let (Some(ind), Some(mesh_ext)) =
                            (indirect.filter(|ind| ind.mesh_tasks), &self.ext_mesh_shader)
                        {
                            let seq = self.begin_work(cmd, pipeline, "draw_mesh_tasks_indirect");
                            if let Some((cbuf, coff)) = ind.count_buffer
                                && self.draw_indirect_count
                            {
                                mesh_ext.cmd_draw_mesh_tasks_indirect_count(
                                    cmd,
                                    ind.buffer,
                                    ind.offset,
                                    cbuf,
                                    coff,
                                    ind.draw_count,
                                    ind.stride,
                                );
                            } else {
                                mesh_ext.cmd_draw_mesh_tasks_indirect(
                                    cmd,
                                    ind.buffer,
                                    ind.offset,
                                    ind.draw_count,
                                    ind.stride,
                                );
                            }
                            self.end_work(cmd, seq);
                        } else if let Some(ind) = indirect {
                            let seq = self.begin_work(cmd, pipeline, "draw_indirect");
                            if let Some(ib) = index_buffer {
                                if !self.check_and_update_index_buffer((
                                    ib.buffer,
                                    ib.offset,
                                    ib.index_type,
                                )) {
                                    dev.cmd_bind_index_buffer(
                                        cmd,
                                        ib.buffer,
                                        ib.offset,
                                        ib.index_type,
                                    );
                                }
                                if let Some((cbuf, coff)) = ind.count_buffer
                                    && self.draw_indirect_count
                                {
                                    dev.cmd_draw_indexed_indirect_count(
                                        cmd,
                                        ind.buffer,
                                        ind.offset,
                                        cbuf,
                                        coff,
                                        ind.draw_count,
                                        ind.stride,
                                    );
                                } else {
                                    dev.cmd_draw_indexed_indirect(
                                        cmd,
                                        ind.buffer,
                                        ind.offset,
                                        ind.draw_count,
                                        ind.stride,
                                    );
                                }
                            } else if let Some((cbuf, coff)) = ind.count_buffer
                                && self.draw_indirect_count
                            {
                                dev.cmd_draw_indirect_count(
                                    cmd,
                                    ind.buffer,
                                    ind.offset,
                                    cbuf,
                                    coff,
                                    ind.draw_count,
                                    ind.stride,
                                );
                            } else {
                                dev.cmd_draw_indirect(
                                    cmd,
                                    ind.buffer,
                                    ind.offset,
                                    ind.draw_count,
                                    ind.stride,
                                );
                            }
                            self.end_work(cmd, seq);
                        } else if let Some(args) = args {
                            let seq = self.begin_work(cmd, pipeline, "draw");
                            if let Some(ib) = index_buffer {
                                if !self.check_and_update_index_buffer((
                                    ib.buffer,
                                    ib.offset,
                                    ib.index_type,
                                )) {
                                    dev.cmd_bind_index_buffer(
                                        cmd,
                                        ib.buffer,
                                        ib.offset,
                                        ib.index_type,
                                    );
                                }
                                dev.cmd_draw_indexed(
                                    cmd,
                                    args.vertex_count,
                                    args.instance_count,
                                    args.first_vertex,
                                    ib.vertex_offset,
                                    args.first_instance,
                                );
                            } else {
                                dev.cmd_draw(
                                    cmd,
                                    args.vertex_count,
                                    args.instance_count,
                                    args.first_vertex,
                                    args.first_instance,
                                );
                            }
                            self.end_work(cmd, seq);
                        }
                    },
                )
            };
            match rec {
                Ok(true) => merged_result = Some(Ok(())),
                Ok(false) => {}
                Err(e) => merged_result = Some(Err(e)),
            }
        }
        let result = if let Some(res) = merged_result {
            res
        } else {
            self.one_shot(|dev, cmd| unsafe {
                if let Some(p) = time_pool {
                    dev.cmd_reset_query_pool(cmd, p, 0, 2);
                    dev.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, p, 0);
                }
                if let Some(p) = occ_pool {
                    dev.cmd_reset_query_pool(cmd, p, 0, 1);
                }
                if let Some(p) = stats_pool {
                    dev.cmd_reset_query_pool(cmd, p, 0, 1);
                }
                let batched = crate::batch::in_title_work();
                for t in targets.iter().copied().flatten().chain(depth_target) {
                    if batched {
                        crate::images::barrier_image_for_attachment(dev, cmd, t);
                    } else {
                        barrier_image(
                            dev,
                            cmd,
                            t,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::GENERAL,
                        );
                    }
                }
                {
                    let (src_stage, src_access) = if batched {
                        (
                            vk::PipelineStageFlags2::ALL_COMMANDS,
                            vk::AccessFlags2::MEMORY_WRITE,
                        )
                    } else {
                        (
                            vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                            vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE,
                        )
                    };
                    let gfx_barrier = [vk::MemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(src_access)
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::DRAW_INDIRECT
                                | vk::PipelineStageFlags2::INDEX_INPUT
                                | vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT
                                | vk::PipelineStageFlags2::ALL_GRAPHICS,
                        )
                        .dst_access_mask(
                            vk::AccessFlags2::INDIRECT_COMMAND_READ
                                | vk::AccessFlags2::INDEX_READ
                                | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
                                | vk::AccessFlags2::SHADER_READ
                                | vk::AccessFlags2::SHADER_WRITE,
                        )];
                    dev.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&gfx_barrier),
                    );
                }
                let attachments: Vec<vk::RenderingAttachmentInfo> = targets
                    .iter()
                    .map(|slot| {
                        slot.map_or_else(vk::RenderingAttachmentInfo::default, |t| {
                            vk::RenderingAttachmentInfo::default()
                                .image_view(t.view)
                                .image_layout(vk::ImageLayout::GENERAL)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::STORE)
                        })
                    })
                    .collect();
                let depth_att = depth_target.map(|d| {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(d.depth_stencil_attachment_view.unwrap_or(d.view))
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::LOAD)
                        .store_op(vk::AttachmentStoreOp::STORE)
                });
                let has_stencil = depth_target.is_some_and(|d| {
                    crate::images::aspect_of(d.format).contains(vk::ImageAspectFlags::STENCIL)
                });
                let area = vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: w,
                        height: h,
                    },
                };
                let mut render_info = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&attachments);
                if let Some(ref da) = depth_att {
                    render_info = render_info.depth_attachment(da);
                    if has_stencil {
                        render_info = render_info.stencil_attachment(da);
                    }
                }
                dev.cmd_begin_rendering(cmd, &render_info);
                self.last_bound_pipeline.store(
                    vk::Handle::as_raw(pipeline),
                    std::sync::atomic::Ordering::Relaxed,
                );
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipe_layout,
                    0,
                    &[set],
                    &[],
                );
                if !push.is_empty() {
                    dev.cmd_push_constants(cmd, self.pipe_layout, PUSH_STAGES, 0, push);
                }
                let to_vk_vp = |[vx, vy, vw, vh, zmin, zmax]: [f32; 6]| vk::Viewport {
                    x: vx,
                    y: vy + vh,
                    width: vw,
                    height: -vh,
                    min_depth: zmin,
                    max_depth: zmax,
                };
                let first_vp = state
                    .viewport
                    .unwrap_or([0.0, 0.0, w as f32, h as f32, 0.0, 1.0]);
                let mut vps = Vec::with_capacity(1 + state.extra_viewports.len());
                vps.push(to_vk_vp(first_vp));
                for &extra in &state.extra_viewports {
                    if vps.len() >= 16 {
                        break;
                    }
                    vps.push(to_vk_vp(extra));
                }
                let mut scissors = Vec::with_capacity(1 + state.extra_scissors.len());
                scissors.push(state.scissor.unwrap_or(area));
                for &extra in &state.extra_scissors {
                    if scissors.len() >= 16 {
                        break;
                    }
                    scissors.push(extra);
                }
                dev.cmd_set_viewport(cmd, 0, &vps);
                dev.cmd_set_scissor(cmd, 0, &scissors);
                set_stencil_references(dev, cmd, &state);
                dev.cmd_set_blend_constants(cmd, &state.blend_constants);
                if state.depth_bounds_test_enable && self.depth_bounds {
                    dev.cmd_set_depth_bounds(cmd, state.min_depth_bounds, state.max_depth_bounds);
                }
                if let Some(ref vrs) = self.khr_fragment_shading_rate {
                    let effective_rate =
                        if targets.iter().all(|t| t.is_none()) || depth_target.is_none() {
                            [1, 1]
                        } else {
                            state.shading_rate
                        };
                    let frag_size = vk::Extent2D {
                        width: effective_rate[0].max(1),
                        height: effective_rate[1].max(1),
                    };
                    let combiners = [
                        vrs_combiner(state.shading_rate_combiners[0]),
                        vrs_combiner(state.shading_rate_combiners[1]),
                    ];
                    (vrs.fp().cmd_set_fragment_shading_rate_khr)(cmd, &frag_size, &combiners);
                }
                if let Some(p) = occ_pool {
                    dev.cmd_begin_query(cmd, p, 0, vk::QueryControlFlags::PRECISE);
                }
                if let Some(p) = stats_pool {
                    dev.cmd_begin_query(cmd, p, 0, vk::QueryControlFlags::empty());
                }
                if let (Some(groups), Some(mesh_ext)) = (mesh_groups, &self.ext_mesh_shader) {
                    mesh_ext.cmd_draw_mesh_tasks(cmd, groups[0], groups[1], groups[2]);
                    if self.quirks.intel_arc_mesh_rest {
                        if let Ok(rest_pipe) = self.get_or_create_mesh_rest_pipeline() {
                            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, rest_pipe);
                        }
                    }
                } else if let Some(ind) = indirect {
                    let seq = self.begin_work(cmd, pipeline, "draw_indirect");
                    if let Some(ib) = index_buffer {
                        dev.cmd_bind_index_buffer(cmd, ib.buffer, ib.offset, ib.index_type);
                        if let Some((cbuf, coff)) = ind.count_buffer
                            && self.draw_indirect_count
                        {
                            dev.cmd_draw_indexed_indirect_count(
                                cmd,
                                ind.buffer,
                                ind.offset,
                                cbuf,
                                coff,
                                ind.draw_count,
                                ind.stride,
                            );
                        } else {
                            dev.cmd_draw_indexed_indirect(
                                cmd,
                                ind.buffer,
                                ind.offset,
                                ind.draw_count,
                                ind.stride,
                            );
                        }
                    } else if let Some((cbuf, coff)) = ind.count_buffer
                        && self.draw_indirect_count
                    {
                        dev.cmd_draw_indirect_count(
                            cmd,
                            ind.buffer,
                            ind.offset,
                            cbuf,
                            coff,
                            ind.draw_count,
                            ind.stride,
                        );
                    } else {
                        dev.cmd_draw_indirect(
                            cmd,
                            ind.buffer,
                            ind.offset,
                            ind.draw_count,
                            ind.stride,
                        );
                    }
                    self.end_work(cmd, seq);
                } else if let Some(args) = args {
                    let seq = self.begin_work(cmd, pipeline, "draw");
                    if let Some(ib) = index_buffer {
                        dev.cmd_bind_index_buffer(cmd, ib.buffer, ib.offset, ib.index_type);
                        dev.cmd_draw_indexed(
                            cmd,
                            args.vertex_count,
                            args.instance_count,
                            args.first_vertex,
                            ib.vertex_offset,
                            args.first_instance,
                        );
                    } else {
                        dev.cmd_draw(
                            cmd,
                            args.vertex_count,
                            args.instance_count,
                            args.first_vertex,
                            args.first_instance,
                        );
                    }
                    self.end_work(cmd, seq);
                }
                if let Some(p) = stats_pool {
                    dev.cmd_end_query(cmd, p, 0);
                }
                if let Some(p) = occ_pool {
                    dev.cmd_end_query(cmd, p, 0);
                }
                dev.cmd_end_rendering(cmd);
                if let Some(p) = time_pool {
                    dev.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, p, 1);
                }
                for t in targets.iter().copied().flatten().chain(depth_target) {
                    if batched {
                        crate::images::barrier_image_after_attachment(dev, cmd, t);
                    } else {
                        barrier_image(
                            dev,
                            cmd,
                            t,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::GENERAL,
                        );
                    }
                }
            })
        };
        if result.is_ok()
            && let Some(q) = query
        {
            if let Some(p) = time_pool {
                let mut ticks = [0u64; 2];
                if unsafe {
                    self.device.get_query_pool_results(
                        p,
                        0,
                        &mut ticks,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                }
                .is_ok()
                {
                    let mask = 1u64
                        .checked_shl(self.timestamp_bits)
                        .map_or(u64::MAX, |n| n - 1);
                    q.gpu_ms = Some(
                        (ticks[1].wrapping_sub(ticks[0]) & mask) as f64
                            * f64::from(self.timestamp_period)
                            / 1_000_000.0,
                    );
                }
            }
            if let Some(p) = occ_pool {
                let mut samples = [0u64; 1];
                let _ = unsafe {
                    self.device.get_query_pool_results(
                        p,
                        0,
                        &mut samples,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                };
                q.samples_passed = q.samples_passed.saturating_add(samples[0]);
            }
            if let Some(p) = stats_pool {
                let mut stats = [0u64; 11];
                let _ = unsafe {
                    self.device.get_query_pool_results(
                        p,
                        0,
                        &mut stats,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                };
                for (dst, src) in q.pipeline_stats.iter_mut().zip(stats.iter()) {
                    *dst = dst.saturating_add(*src);
                }
            }
        }
        unsafe {
            if let Some(p) = time_pool {
                self.device.destroy_query_pool(p, None);
            }
            if let Some(p) = occ_pool {
                self.device.destroy_query_pool(p, None);
            }
            if let Some(p) = stats_pool {
                self.device.destroy_query_pool(p, None);
            }
            self.free_image_set(set);
        }
        result
    }

    /// Lazily builds and caches a minimal dummy vertex ("rest") pipeline bound
    /// after mesh draws on Intel Arc (`0x8086`) to avoid driver state hangs.
    pub(crate) fn get_or_create_mesh_rest_pipeline(&self) -> Result<vk::Pipeline, GpuError> {
        let mut slot = self
            .mesh_rest_pipeline
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((_, pipe)) = *slot {
            return Ok(pipe);
        }
        // Minimal valid SPIR-V 1.0 vertex shader: `void main() {}`
        let vert_spv: [u32; 28] = [
            0x0723_0203,
            0x0001_0000,
            0,
            5,
            0,
            (2 << 16) | 17,
            1, // OpCapability Shader
            (3 << 16) | 14,
            0,
            1, // OpMemoryModel Logical GLSL450
            (5 << 16) | 15,
            0,
            1,
            u32::from_le_bytes(*b"main"),
            0, // OpEntryPoint Vertex %1 "main"
            (2 << 16) | 19,
            2, // OpTypeVoid %2
            (3 << 16) | 33,
            3,
            2, // OpTypeFunction %3 %2
            (5 << 16) | 54,
            2,
            1,
            0,
            3, // OpFunction %2 %1 None %3
            (2 << 16) | 248,
            4, // OpLabel %4
            (1 << 16) | 253, // OpReturn
               // OpFunctionEnd appended below via slice? Wait: 28 words exact -> include OpFunctionEnd!
        ];
        let mut words = vert_spv.to_vec();
        words.push((1 << 16) | 56); // OpFunctionEnd
        let module = unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?
        };
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(module)
            .name(c"main");
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let cb = vk::PipelineColorBlendStateCreateInfo::default();
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(std::slice::from_ref(&stage))
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(self.pipe_layout)
            .push_next(&mut rendering);
        let pipe = unsafe {
            let _compile_token =
                crate::compilemem::CompileMemoryGuard::global().try_begin_graphics(false, false);
            let _in_flight = crate::pipeline_in_flight::PipelineInFlightGuard::enter(
                crate::pipeline_in_flight::PipelineKind::Graphics,
                0,
                0,
                0,
            );
            let _lock = self
                .pipeline_cache_lock
                .read()
                .unwrap_or_else(|e| e.into_inner());
            crate::pipeline_usage::note_compiled();
            self.device
                .create_graphics_pipelines(self.pipeline_cache(), &[ci], None)
                .map_err(|(_, e)| GpuError::from(e))?[0]
        };
        *slot = Some((module, pipe));
        Ok(pipe)
    }
}

fn check_mesh_outputs(words: &[u32], [vertices, primitives]: [u32; 2]) -> Result<(), GpuError> {
    let mut instructions = words
        .get(5..)
        .ok_or(GpuError::Unsupported("invalid mesh shader header"))?;
    while let Some(&header) = instructions.first() {
        let count = (header >> 16) as usize;
        if count == 0 || count > instructions.len() {
            return Err(GpuError::Unsupported(
                "invalid mesh shader instruction size",
            ));
        }
        match (header & 0xffff, &instructions[1..count]) {
            (16, [_, 26, count]) if *count > vertices => {
                return Err(GpuError::Unsupported(
                    "mesh shader exceeds the adapter's output vertex limit",
                ));
            }
            (16, [_, 5270, count]) if *count > primitives => {
                return Err(GpuError::Unsupported(
                    "mesh shader exceeds the adapter's output primitive limit",
                ));
            }
            (54, _) => break,
            _ => {}
        }
        instructions = &instructions[count..];
    }
    Ok(())
}

/// AMD Windows dynamic-rendering fallback for single-layer depth attachments at `base_array_layer > 0` (Item 5).
///
/// On affected AMD Windows drivers, `vkCmdBeginRendering` with a single-layer depth attachment
/// targeting array layer > 0 can mis-resolve the depth plane. This helper wraps a compatible
/// `VkRenderPass`, `VkFramebuffer`, and single-layer `VkImageView` targeting `base_array_layer`.
pub struct DepthLayerRenderPassFallback {
    pub render_pass: vk::RenderPass,
    pub framebuffer: vk::Framebuffer,
    pub depth_layer_view: vk::ImageView,
    pub extent: vk::Extent2D,
    pub base_array_layer: u32,
}

impl DepthLayerRenderPassFallback {
    /// Returns `true` when this fallback should be used instead of `vkCmdBeginRendering`.
    #[inline]
    pub fn should_use(is_amd_windows: bool, base_array_layer: u32, layer_count: u32) -> bool {
        crate::images::needs_depth_array_render_pass_fallback(
            is_amd_windows,
            base_array_layer,
            layer_count,
        )
    }

    /// Creates a `VkRenderPass` + `VkFramebuffer` + single-layer depth `VkImageView` for
    /// `base_array_layer` of `depth_image`.
    ///
    /// # Safety
    /// All Vulkan handles (`color_views`, `depth_image`) must be valid on `device` and outlive
    /// this fallback until [`Self::destroy`] is called.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn create(
        device: &ash::Device,
        color_formats: &[vk::Format],
        color_views: &[vk::ImageView],
        depth_image: vk::Image,
        depth_format: vk::Format,
        base_array_layer: u32,
        width: u32,
        height: u32,
    ) -> Result<Self, GpuError> {
        let aspect = crate::images::aspect_of(depth_format);
        let view_ci = vk::ImageViewCreateInfo::default()
            .image(depth_image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(depth_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer,
                layer_count: 1,
            });
        let depth_layer_view = device.create_image_view(&view_ci, None)?;

        let mut descriptions = Vec::with_capacity(color_formats.len() + 1);
        let mut color_refs = Vec::with_capacity(color_formats.len());
        for (idx, &fmt) in color_formats.iter().enumerate() {
            descriptions.push(
                vk::AttachmentDescription::default()
                    .format(fmt)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::GENERAL)
                    .final_layout(vk::ImageLayout::GENERAL),
            );
            color_refs.push(vk::AttachmentReference {
                attachment: idx as u32,
                layout: vk::ImageLayout::GENERAL,
            });
        }
        let depth_idx = descriptions.len() as u32;
        descriptions.push(
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::LOAD)
                .stencil_store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::GENERAL)
                .final_layout(vk::ImageLayout::GENERAL),
        );
        let depth_ref = vk::AttachmentReference {
            attachment: depth_idx,
            layout: vk::ImageLayout::GENERAL,
        };
        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs)
            .depth_stencil_attachment(&depth_ref);
        let rp_ci = vk::RenderPassCreateInfo::default()
            .attachments(&descriptions)
            .subpasses(std::slice::from_ref(&subpass));
        let render_pass = match device.create_render_pass(&rp_ci, None) {
            Ok(rp) => rp,
            Err(e) => {
                device.destroy_image_view(depth_layer_view, None);
                return Err(e.into());
            }
        };

        let mut fb_views = Vec::with_capacity(color_views.len() + 1);
        fb_views.extend_from_slice(color_views);
        fb_views.push(depth_layer_view);
        let fb_ci = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&fb_views)
            .width(width)
            .height(height)
            .layers(1);
        let framebuffer = match device.create_framebuffer(&fb_ci, None) {
            Ok(fb) => fb,
            Err(e) => {
                device.destroy_render_pass(render_pass, None);
                device.destroy_image_view(depth_layer_view, None);
                return Err(e.into());
            }
        };

        Ok(Self {
            render_pass,
            framebuffer,
            depth_layer_view,
            extent: vk::Extent2D { width, height },
            base_array_layer,
        })
    }

    /// Begins the fallback `VkRenderPass` on `cmd`.
    ///
    /// # Safety
    /// `cmd` must be in the recording state on `device`.
    pub unsafe fn begin(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(self.framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: self.extent,
            });
        device.cmd_begin_render_pass(cmd, &info, vk::SubpassContents::INLINE);
    }

    /// Ends the fallback `VkRenderPass` on `cmd`.
    ///
    /// # Safety
    /// `cmd` must currently be inside [`Self::begin`].
    pub unsafe fn end(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        device.cmd_end_render_pass(cmd);
    }

    /// Destroys the framebuffer, render pass, and single-layer depth view.
    ///
    /// # Safety
    /// No in-flight GPU work may reference these handles.
    pub unsafe fn destroy(self, device: &ash::Device) {
        device.destroy_framebuffer(self.framebuffer, None);
        device.destroy_render_pass(self.render_pass, None);
        device.destroy_image_view(self.depth_layer_view, None);
    }
}

/// Per-command-buffer dynamic fixed-function state cache to deduplicate
/// redundant Vulkan `cmd_set_*` FFI calls across consecutive draws.
#[derive(Debug, Default, Clone)]
pub struct DynamicStateCache {
    last_viewports: Option<Vec<[u32; 6]>>,
    last_scissors: Option<Vec<[i32; 4]>>,
    last_stencil_ref: Option<u32>,
    last_blend_constants: Option<[u32; 4]>,
    last_depth_bounds: Option<[u32; 2]>,
    last_shading_rate: Option<([u32; 2], [u32; 2])>,
}

impl DynamicStateCache {
    pub fn reset(&mut self) {
        self.last_viewports = None;
        self.last_scissors = None;
        self.last_stencil_ref = None;
        self.last_blend_constants = None;
        self.last_depth_bounds = None;
        self.last_shading_rate = None;
    }

    pub fn should_set_viewports(&mut self, vps: &[vk::Viewport]) -> bool {
        let key: Vec<[u32; 6]> = vps
            .iter()
            .map(|v| {
                [
                    v.x.to_bits(),
                    v.y.to_bits(),
                    v.width.to_bits(),
                    v.height.to_bits(),
                    v.min_depth.to_bits(),
                    v.max_depth.to_bits(),
                ]
            })
            .collect();
        if self.last_viewports.as_deref() == Some(key.as_slice()) {
            return false;
        }
        self.last_viewports = Some(key);
        true
    }

    pub fn should_set_scissors(&mut self, rects: &[vk::Rect2D]) -> bool {
        let key: Vec<[i32; 4]> = rects
            .iter()
            .map(|r| {
                [
                    r.offset.x,
                    r.offset.y,
                    r.extent.width as i32,
                    r.extent.height as i32,
                ]
            })
            .collect();
        if self.last_scissors.as_deref() == Some(key.as_slice()) {
            return false;
        }
        self.last_scissors = Some(key);
        true
    }

    pub fn should_set_stencil_ref(&mut self, r: u32) -> bool {
        if self.last_stencil_ref == Some(r) {
            return false;
        }
        self.last_stencil_ref = Some(r);
        true
    }

    pub fn should_set_blend_constants(&mut self, c: [f32; 4]) -> bool {
        let key = c.map(f32::to_bits);
        if self.last_blend_constants == Some(key) {
            return false;
        }
        self.last_blend_constants = Some(key);
        true
    }

    pub fn should_set_depth_bounds(&mut self, min_d: f32, max_d: f32) -> bool {
        let key = [min_d.to_bits(), max_d.to_bits()];
        if self.last_depth_bounds == Some(key) {
            return false;
        }
        self.last_depth_bounds = Some(key);
        true
    }

    pub fn should_set_shading_rate(&mut self, rate: [u32; 2], combiners: [u32; 2]) -> bool {
        let key = (rate, combiners);
        if self.last_shading_rate == Some(key) {
            return false;
        }
        self.last_shading_rate = Some(key);
        true
    }
}

#[cfg(test)]
mod state_identity_tests {
    use super::*;

    #[test]
    fn attachmentless_draw_uses_the_viewports_within_device_limits() {
        let mut state = GraphicsPsoState::default();
        assert_eq!(state.viewport_area([2048, 2048]), None);
        state.viewport = Some([4.5, -1.0, 1280.0, 720.0, 0.0, 1.0]);
        assert_eq!(state.viewport_area([2048, 2048]), Some((1285, 719)));
        state
            .extra_viewports
            .push([1280.0, 0.0, 1280.0, 720.0, 0.0, 1.0]);
        assert_eq!(state.viewport_area([2048, 2048]), Some((2048, 720)));
        state.viewport = Some([f32::NAN; 6]);
        assert_eq!(state.viewport_area([2048, 2048]), None);
    }

    #[test]
    fn dynamic_state_cache_deduplicates_and_resets() {
        let mut cache = DynamicStateCache::default();
        let vp = vk::Viewport {
            x: 0.0,
            y: 720.0,
            width: 1280.0,
            height: -720.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        assert!(cache.should_set_viewports(&[vp]));
        assert!(!cache.should_set_viewports(&[vp]));
        assert!(cache.should_set_blend_constants([0.0, 0.0, 0.0, 1.0]));
        assert!(!cache.should_set_blend_constants([0.0, 0.0, 0.0, 1.0]));
        // Bitwise equality distinguishes -0.0 from +0.0.
        assert!(cache.should_set_blend_constants([-0.0, 0.0, 0.0, 1.0]));
        assert!(cache.should_set_stencil_ref(0xFF));
        assert!(!cache.should_set_stencil_ref(0xFF));
        cache.reset();
        assert!(cache.should_set_viewports(&[vp]));
        assert!(cache.should_set_stencil_ref(0xFF));
    }

    #[test]
    fn inactive_depth_stencil_and_bias_do_not_split_pipeline_identity() {
        let baseline = GraphicsPsoState::default();
        let mut state = baseline.clone();
        state.depth_bias_constant = f32::NAN;
        state.depth_bias_slope = 3.0;
        state.depth_write_enable = true;
        state.depth_compare_op = vk::CompareOp::GREATER;
        state.stencil_front.compare_mask = 0xff;
        assert_eq!(state.state_hash(), baseline.state_hash());
        state.depth_test_enable = true;
        let active = state.state_hash();
        state.depth_compare_op = vk::CompareOp::LESS;
        assert_ne!(active, state.state_hash());
    }

    #[test]
    fn depth_layer_render_pass_fallback_triggers_only_on_amd_layer_gt_zero() {
        assert!(DepthLayerRenderPassFallback::should_use(true, 1, 1));
        assert!(DepthLayerRenderPassFallback::should_use(true, 5, 1));
        assert!(!DepthLayerRenderPassFallback::should_use(true, 0, 1));
        assert!(!DepthLayerRenderPassFallback::should_use(true, 1, 2));
        assert!(!DepthLayerRenderPassFallback::should_use(false, 1, 1));
    }
}

/// Stage code owned by a background pipeline build.
enum OwnedStages {
    Classic {
        vs: Vec<u32>,
        hs: Option<Vec<u32>>,
        ds: Option<Vec<u32>>,
        gs: Option<Vec<u32>>,
        ps: Vec<u32>,
    },
    Mesh {
        task: Option<Vec<u32>>,
        mesh: Vec<u32>,
        ps: Vec<u32>,
    },
}

impl OwnedStages {
    fn of(s: GraphicsStages<'_>) -> Self {
        let own = |w: Option<&[u32]>| w.map(<[u32]>::to_vec);
        match s {
            GraphicsStages::Classic { vs, hs, ds, gs, ps } => Self::Classic {
                vs: vs.to_vec(),
                hs: own(hs),
                ds: own(ds),
                gs: own(gs),
                ps: ps.to_vec(),
            },
            GraphicsStages::Mesh { task, mesh, ps } => Self::Mesh {
                task: own(task),
                mesh: mesh.to_vec(),
                ps: ps.to_vec(),
            },
        }
    }

    fn stages(&self) -> GraphicsStages<'_> {
        match self {
            Self::Classic { vs, hs, ds, gs, ps } => GraphicsStages::Classic {
                vs,
                hs: hs.as_deref(),
                ds: ds.as_deref(),
                gs: gs.as_deref(),
                ps,
            },
            Self::Mesh { task, mesh, ps } => GraphicsStages::Mesh {
                task: task.as_deref(),
                mesh,
                ps,
            },
        }
    }
}

/// Pipelines being built in the background, by key.
pub(crate) struct AsyncBuilds<K> {
    pub(crate) pending: std::sync::Mutex<std::collections::HashSet<K>>,
    pub(crate) idle: std::sync::Condvar,
    /// When a pending build was first waited for: the wait is spent once
    /// per pipeline, not once per use ([`Self::wait_for`]).
    first_wait: std::sync::Mutex<std::collections::HashMap<K, std::time::Instant>>,
}

impl<K> Default for AsyncBuilds<K> {
    fn default() -> Self {
        Self {
            pending: std::sync::Mutex::new(std::collections::HashSet::new()),
            idle: std::sync::Condvar::new(),
            first_wait: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }
}

impl<K: std::hash::Hash + Eq + Clone> AsyncBuilds<K> {
    /// Waits while `key` is being built, up to `limit` counted from the
    /// first wait for it; whether it ended. A pipeline still building after
    /// that is skipped at once by every later draw or dispatch that uses it:
    /// waiting `limit` at each use made a frame with dozens of them take
    /// seconds while the title loaded (run 104: most of the queue thread's
    /// time was here, and the title's hang watchdog fired).
    pub(crate) fn wait_for(&self, key: &K, limit: std::time::Duration) -> bool {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if !pending.contains(key) {
            return true;
        }
        let deadline = {
            let mut first = self.first_wait.lock().unwrap_or_else(|e| e.into_inner());
            *first
                .entry(key.clone())
                .or_insert_with(std::time::Instant::now)
                + limit
        };
        while pending.contains(key) {
            let now = std::time::Instant::now();
            if now >= deadline {
                return false;
            }
            pending = self
                .idle
                .wait_timeout(pending, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }

    pub(crate) fn finish(&self, key: &K) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
        self.first_wait
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
        self.idle.notify_all();
    }

    /// Waits (up to `limit`) for every background build to end: they use
    /// the runner, which is about to go.
    pub(crate) fn drain(&self, limit: std::time::Duration) {
        let deadline = std::time::Instant::now() + limit;
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        while !p.is_empty() {
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            p = self
                .idle
                .wait_timeout(p, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

/// `STRATA_ASYNC_PIPELINES=0` builds every graphics pipeline on the
/// drawing thread, as before.
pub(crate) fn async_pipelines() -> bool {
    // Unit tests check what their draws and dispatches produce: built in line.
    if cfg!(test) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_ASYNC_PIPELINES").is_ok_and(|v| v.trim() == "0"))
}

/// Whether compute may spend the remaining frame budget on its first use.
/// `STRATA_COMPUTE_SKIP=1` applies the shorter graphics limit as well.
pub fn compute_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_COMPUTE_SKIP").is_ok_and(|v| v.trim() == "1"))
}

/// Longest a compute dispatch waits for its pipeline
/// (`STRATA_COMPUTE_WAIT_S`, default 120 s, 1..=600).
pub fn compute_wait_cap() -> std::time::Duration {
    static CAP: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let s = crate::envx::var("STRATA_COMPUTE_WAIT_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(120, |v| v.clamp(1, 600));
        std::time::Duration::from_secs(s)
    })
}

/// Graphics compiles by time, logged every 10 s.
mod compile_stats {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static NOW: AtomicU64 = AtomicU64::new(0);
    static MOST: AtomicU64 = AtomicU64::new(0);
    static BUCKETS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);

    pub(super) fn begin() -> u64 {
        let n = NOW.fetch_add(1, Relaxed) + 1;
        MOST.fetch_max(n, Relaxed);
        n
    }

    pub(super) fn end(took: std::time::Duration, _at_once: u64) {
        NOW.fetch_sub(1, Relaxed);
        let ms = took.as_millis();
        let i = match ms {
            0..10 => 0,
            10..50 => 1,
            50..200 => 2,
            200..900 => 3,
            900..1100 => 4,
            _ => 5,
        };
        BUCKETS[i].fetch_add(1, Relaxed);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        if last.is_none_or(|t| now.duration_since(t).as_secs() >= 10) {
            *last = Some(now);
            let b: Vec<u64> = BUCKETS.iter().map(|b| b.swap(0, Relaxed)).collect();
            let commit = crate::compilemem::system_memory_figures()
                .map_or(-1, |f| (f.free_commit >> 20) as i64);
            eprintln!(
                "[strata-gpu] graphics compiles, last 10 s: <10 ms {}, <50 {}, <200 {}, <900 {}, ~1 s {}, longer {}; at most {} at once; free commit {} MiB, this process {} MiB{}",
                b[0],
                b[1],
                b[2],
                b[3],
                b[4],
                b[5],
                MOST.swap(0, Relaxed),
                commit,
                crate::compilemem::process_private_bytes().map_or(0, |b| b >> 20),
                crate::compilemem::MEMORY_NOTE
                    .get()
                    .map(|f| f())
                    .unwrap_or_default()
                    + &crate::compilemem::heap_budget_note()
            );
        }
    }
}

thread_local! {
    /// The last graphics build on this thread: ms waiting for the same
    /// key's build, for the driver cache's lock, and compiling.
    static LAST_BUILD: std::cell::Cell<[u32; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// How long a draw waits for its pipeline before it is left out.
pub(crate) const ASYNC_PIPELINE_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

impl ComputeRunner {
    /// The pipeline for a draw, or `None` while it is still being built.
    /// A missing pipeline is built on its own thread; the draw waits a
    /// little for it (most build in milliseconds) and is otherwise left
    /// out, so one that takes seconds (a title's largest shaders, on a
    /// driver without pipeline libraries) does not stop the frame.
    fn gfx_pipeline_or_build(
        &self,
        stages: GraphicsStages<'_>,
        formats: &[vk::Format],
        state: &GraphicsPsoState,
    ) -> Result<Option<vk::Pipeline>, GpuError> {
        if !async_pipelines() || !crate::batch::in_title_work() {
            return self
                .gfx_pipeline_for_stages(stages, formats, state)
                .map(Some);
        }
        let key = Self::gfx_key(stages, formats, state);
        let ready = |r: &Self| {
            r.gfx_pipelines
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
                .map(|&(_, p)| p)
        };
        if let Some(p) = ready(self) {
            return Ok(Some(p));
        }
        // A culling-chain pixel program (the depth pyramid's downsample) is
        // built here, however long it takes (`crate::cull_first`).
        let ps = match stages {
            GraphicsStages::Classic { ps, .. } | GraphicsStages::Mesh { ps, .. } => ps,
        };
        if crate::cull_first::on() && crate::cull_first::waits(crate::runner::spirv_hash(ps)) {
            return self
                .gfx_pipeline_for_stages(stages, formats, state)
                .map(Some);
        }
        let started = {
            let mut pending = self
                .gfx_async
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            pending.insert(key.clone())
        };
        if started {
            let owned = OwnedStages::of(stages);
            let formats_owned = formats.to_vec();
            let state_owned = state.clone();
            let me = self as *const Self as usize;
            let key2 = key.clone();
            let spawned = gfx_pso_pool_send(Box::new(move || {
                // SAFETY: the runner waits for `pending` to empty
                // before it is dropped (`GfxAsync::drain`).
                let runner = unsafe { &*(me as *const Self) };
                let started = std::time::Instant::now();
                LAST_BUILD.with(|b| b.set([0; 3]));
                if let Err(e) =
                    runner.gfx_pipeline_for_stages(owned.stages(), &formats_owned, &state_owned)
                {
                    eprintln!("[strata-gpu] background graphics pipeline failed: {e}");
                } else if started.elapsed() > std::time::Duration::from_secs(1) {
                    let [same, cache, compile] = LAST_BUILD.with(std::cell::Cell::get);
                    eprintln!(
                        "[strata-gpu] background graphics pipeline built in {:.1}s (draws left out meanwhile): waited {same} ms for the same build, {cache} ms for the driver cache, compiled in {compile} ms",
                        started.elapsed().as_secs_f64()
                    );
                }
                runner.gfx_async.finish(&key2);
            }));
            if !spawned {
                self.gfx_async
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&key);
                return self
                    .gfx_pipeline_for_stages(stages, formats, state)
                    .map(Some);
            }
        }
        // Wait a little: most pipelines are ready by then.
        let (limit, began) = self.title_build_wait.begin_wait(ASYNC_PIPELINE_WAIT);
        let complete = self.gfx_async.wait_for(&key, limit);
        self.title_build_wait.end_wait(began);
        if !complete {
            return Ok(None);
        }
        // Built (or failed: then build here, which reports the error).
        match ready(self) {
            Some(p) => Ok(Some(p)),
            None => self
                .gfx_pipeline_for_stages(stages, formats, state)
                .map(Some),
        }
    }
}

type PsoJob = Box<dyn FnOnce() + Send + 'static>;

fn gfx_pso_pool_send(job: PsoJob) -> bool {
    static POOL: std::sync::OnceLock<std::sync::mpsc::Sender<PsoJob>> = std::sync::OnceLock::new();
    let tx = POOL.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<PsoJob>();
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let workers = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 4))
            .unwrap_or(2);
        for i in 0..workers {
            let rx = std::sync::Arc::clone(&rx);
            let _ = std::thread::Builder::new()
                .name(format!("strata-gfx-pso-{i}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                            guard.recv()
                        };
                        match job {
                            Ok(f) => f(),
                            Err(_) => break,
                        }
                    }
                });
        }
        tx
    });
    tx.send(job).is_ok()
}

#[cfg(test)]
mod async_build_wait_tests {
    use super::AsyncBuilds;
    use std::time::{Duration, Instant};

    #[test]
    fn a_pending_build_is_waited_for_once() {
        let builds = AsyncBuilds::<u32>::default();
        builds.pending.lock().unwrap().insert(7);
        let t = Instant::now();
        assert!(!builds.wait_for(&7, Duration::from_millis(40)));
        assert!(t.elapsed() >= Duration::from_millis(35));
        // Every later use goes on at once.
        let t = Instant::now();
        for _ in 0..20 {
            assert!(!builds.wait_for(&7, Duration::from_millis(40)));
        }
        assert!(t.elapsed() < Duration::from_millis(30));
        builds.finish(&7);
        assert!(builds.wait_for(&7, Duration::from_millis(40)));
    }
}
