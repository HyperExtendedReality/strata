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
    /// Dynamic: `OMSetStencilRef`.
    pub stencil_reference: u32,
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
            blend_constants: [0.0; 4],
            depth_bounds_test_enable: false,
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
            patch_control_points: 0,
            shading_rate: [1, 1],
            shading_rate_combiners: [0, 0],
        }
    }
}

impl GraphicsPsoState {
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

    pub(crate) fn gfx_pipeline_for_stages(
        &self,
        stages_in: GraphicsStages<'_>,
        formats: &[vk::Format],
        state: &GraphicsPsoState,
    ) -> Result<vk::Pipeline, GpuError> {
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
                    spirv_hash(vs),
                    spirv_hash(ps),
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
                (spirv_hash(mesh), spirv_hash(ps), true, false)
            }
        };
        let key: GfxKey = (h0, h1, fmt_key);
        if let Some(&(_, p)) = self
            .gfx_pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(p);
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
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
        let start = std::time::Instant::now();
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
            let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> =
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
                crate::compilemem::CompileMemoryGuard::global().try_begin(false, false);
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
            let pipeline =
                match self
                    .device
                    .create_graphics_pipelines(self.pipeline_cache(), &ci, None)
                {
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
            let elapsed = start.elapsed();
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
        let Some(first) = targets.iter().copied().flatten().next().or(depth_target) else {
            return Ok(());
        };
        let formats: Vec<_> = targets
            .iter()
            .map(|slot| slot.map_or(vk::Format::UNDEFINED, |image| image.format))
            .collect();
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
        let pipeline = self.gfx_pipeline_for_stages(stages, &formats, state)?;
        // SAFETY: freed after the submission is waited on.
        let set = unsafe { self.image_set(images)? };
        let (w, h) = (first.width, first.height);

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
        let result = self.one_shot(|dev, cmd| unsafe {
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
            for t in targets.iter().copied().flatten().chain(depth_target) {
                barrier_image(
                    dev,
                    cmd,
                    t,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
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
            dev.cmd_set_stencil_reference(
                cmd,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                state.stencil_reference,
            );
            dev.cmd_set_blend_constants(cmd, &state.blend_constants);
            if state.depth_bounds_test_enable && self.depth_bounds {
                dev.cmd_set_depth_bounds(cmd, state.min_depth_bounds, state.max_depth_bounds);
            }
            if let Some(ref vrs) = self.khr_fragment_shading_rate {
                let frag_size = vk::Extent2D {
                    width: state.shading_rate[0].max(1),
                    height: state.shading_rate[1].max(1),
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
            } else if let Some(args) = args {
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
                barrier_image(
                    dev,
                    cmd,
                    t,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                );
            }
        });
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
                crate::compilemem::CompileMemoryGuard::global().try_begin(false, false);
            let _in_flight = crate::pipeline_in_flight::PipelineInFlightGuard::enter(
                crate::pipeline_in_flight::PipelineKind::Graphics,
                0,
                0,
                0,
            );
            let _lock = self
                .pipeline_cache_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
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
