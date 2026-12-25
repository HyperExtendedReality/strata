//! Persist the pipeline descriptions a title actually used, alongside the driver cache.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ash::vk;
use serde::{Deserialize, Serialize};

use crate::graphics::{GraphicsPsoState, GraphicsStages};
use crate::runner::ComputeRunner;

const VERSION: &str = "usage-v1";
/// Recipes kept for the next start's warm-up. At 256 the world's ~1,500
/// pipelines were mostly left to be built in the frame again at every boot.
const MAX_RECIPES: usize = 8192;
const MAX_RECIPE_BYTES: u64 = 4 * 1024 * 1024;
pub const WARM_ORDER_FILE: &str = "warm-order.json";
const WARM_ORDER_MAX_BYTES: u64 = 4 << 20;
pub const PRECOMPILED_STAMP_FILE: &str = "precompiled.txt";
/// New pipelines between driver-cache checkpoints. At 16, G140's ~5 pipelines a second rewrote the
/// whole cache (125 MB, serialized by the driver while it compiled) every ~3 s; a blob per pipeline
/// avoids that.
pub const DEFAULT_CHECKPOINT_MIN_PSOS: u32 = 256;
pub const DEFAULT_CHECKPOINT_INTERVAL_SECS: u64 = 60;

#[derive(Debug, Default, Clone, Copy)]
pub struct PipelineStats {
    pub driver_cache_loaded: bool,
    pub prewarmed: u32,
    pub warmup_ms: f64,
    pub created_compute: u32,
    pub created_graphics: u32,
    pub creation_ms: f64,
}

#[derive(Serialize, Deserialize)]
pub(crate) enum Recipe {
    Compute {
        code: Vec<u32>,
        subgroup: Option<u32>,
    },
    Graphics {
        stages: Stages,
        formats: Vec<i32>,
        state: Box<FixedState>,
    },
}

#[derive(Serialize, Deserialize)]
pub(crate) enum Stages {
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

#[derive(Serialize, Deserialize)]
pub(crate) struct FixedState {
    topology: i32,
    polygon: i32,
    cull: u32,
    front_face: i32,
    depth_bias_enable: bool,
    depth_bias: [f32; 2],
    depth_test: bool,
    depth_write: bool,
    depth_compare: i32,
    stencil_test: bool,
    stencil_faces: [[u32; 6]; 2],
    depth_clamp: bool,
    alpha_to_coverage: bool,
    depth_format: Option<i32>,
    blends: Vec<[u32; 8]>,
    depth_bounds: bool,
    patch_points: u32,
    #[serde(default)]
    no_requests: bool,
}

impl From<&GraphicsPsoState> for FixedState {
    fn from(s: &GraphicsPsoState) -> Self {
        let face = |s: vk::StencilOpState| {
            [
                s.fail_op.as_raw() as u32,
                s.pass_op.as_raw() as u32,
                s.depth_fail_op.as_raw() as u32,
                s.compare_op.as_raw() as u32,
                s.compare_mask,
                s.write_mask,
            ]
        };
        Self {
            topology: s.topology.as_raw(),
            polygon: s.polygon_mode.as_raw(),
            cull: s.cull_mode.as_raw(),
            front_face: s.front_face.as_raw(),
            depth_bias_enable: s.depth_bias_enable,
            depth_bias: [s.depth_bias_constant, s.depth_bias_slope],
            depth_test: s.depth_test_enable,
            depth_write: s.depth_write_enable,
            depth_compare: s.depth_compare_op.as_raw(),
            stencil_test: s.stencil_test_enable,
            stencil_faces: [face(s.stencil_front), face(s.stencil_back)],
            depth_clamp: s.depth_clamp,
            alpha_to_coverage: s.alpha_to_coverage,
            depth_format: s.depth_format.map(vk::Format::as_raw),
            blends: s
                .blend_attachments
                .iter()
                .map(|b| {
                    [
                        b.blend_enable,
                        b.src_color_blend_factor.as_raw() as u32,
                        b.dst_color_blend_factor.as_raw() as u32,
                        b.color_blend_op.as_raw() as u32,
                        b.src_alpha_blend_factor.as_raw() as u32,
                        b.dst_alpha_blend_factor.as_raw() as u32,
                        b.alpha_blend_op.as_raw() as u32,
                        b.color_write_mask.as_raw(),
                    ]
                })
                .collect(),
            depth_bounds: s.depth_bounds_test_enable,
            patch_points: s.patch_control_points,
            no_requests: s.no_requests,
        }
    }
}

impl FixedState {
    fn for_pipeline(&self) -> GraphicsPsoState {
        let face = |[fail, pass, depth_fail, compare, compare_mask, write_mask]: [u32; 6]| {
            vk::StencilOpState::default()
                .fail_op(vk::StencilOp::from_raw(fail as i32))
                .pass_op(vk::StencilOp::from_raw(pass as i32))
                .depth_fail_op(vk::StencilOp::from_raw(depth_fail as i32))
                .compare_op(vk::CompareOp::from_raw(compare as i32))
                .compare_mask(compare_mask)
                .write_mask(write_mask)
        };
        let [depth_bias_constant, depth_bias_slope] = self.depth_bias;
        GraphicsPsoState {
            topology: vk::PrimitiveTopology::from_raw(self.topology),
            polygon_mode: vk::PolygonMode::from_raw(self.polygon),
            cull_mode: vk::CullModeFlags::from_raw(self.cull),
            front_face: vk::FrontFace::from_raw(self.front_face),
            depth_bias_enable: self.depth_bias_enable,
            depth_bias_constant,
            depth_bias_slope,
            depth_test_enable: self.depth_test,
            depth_write_enable: self.depth_write,
            depth_compare_op: vk::CompareOp::from_raw(self.depth_compare),
            stencil_test_enable: self.stencil_test,
            stencil_front: face(self.stencil_faces[0]),
            stencil_back: face(self.stencil_faces[1]),
            depth_clamp: self.depth_clamp,
            alpha_to_coverage: self.alpha_to_coverage,
            depth_format: self.depth_format.map(vk::Format::from_raw),
            blend_attachments: self
                .blends
                .iter()
                .map(|&[enable, sc, dc, op, sa, da, aop, mask]| {
                    vk::PipelineColorBlendAttachmentState::default()
                        .blend_enable(enable != 0)
                        .src_color_blend_factor(vk::BlendFactor::from_raw(sc as i32))
                        .dst_color_blend_factor(vk::BlendFactor::from_raw(dc as i32))
                        .color_blend_op(vk::BlendOp::from_raw(op as i32))
                        .src_alpha_blend_factor(vk::BlendFactor::from_raw(sa as i32))
                        .dst_alpha_blend_factor(vk::BlendFactor::from_raw(da as i32))
                        .alpha_blend_op(vk::BlendOp::from_raw(aop as i32))
                        .color_write_mask(vk::ColorComponentFlags::from_raw(mask))
                })
                .collect(),
            depth_bounds_test_enable: self.depth_bounds,
            patch_control_points: self.patch_points,
            no_requests: self.no_requests,
            ..Default::default()
        }
    }
}

impl Recipe {
    pub(crate) fn graphics(
        stages: GraphicsStages<'_>,
        formats: &[vk::Format],
        state: &GraphicsPsoState,
    ) -> Self {
        let words = |s: &[u32]| s.to_vec();
        let stages = match stages {
            GraphicsStages::Classic { vs, hs, ds, gs, ps } => Stages::Classic {
                vs: words(vs),
                hs: hs.map(words),
                ds: ds.map(words),
                gs: gs.map(words),
                ps: words(ps),
            },
            GraphicsStages::Mesh { task, mesh, ps } => Stages::Mesh {
                task: task.map(words),
                mesh: words(mesh),
                ps: words(ps),
            },
        };
        Self::Graphics {
            stages,
            formats: formats.iter().map(|f| f.as_raw()).collect(),
            state: Box::new(state.into()),
        }
    }

    fn warm(&self, runner: &ComputeRunner) -> bool {
        match self {
            Self::Compute { code, subgroup } => runner.pipeline_for(code, *subgroup).is_ok(),
            Self::Graphics {
                stages,
                formats,
                state,
            } => {
                let stages = match stages {
                    Stages::Classic { vs, hs, ds, gs, ps } => GraphicsStages::Classic {
                        vs,
                        hs: hs.as_deref(),
                        ds: ds.as_deref(),
                        gs: gs.as_deref(),
                        ps,
                    },
                    Stages::Mesh { task, mesh, ps } => GraphicsStages::Mesh {
                        task: task.as_deref(),
                        mesh,
                        ps,
                    },
                };
                let formats: Vec<_> = formats.iter().copied().map(vk::Format::from_raw).collect();
                runner
                    .gfx_pipeline_for_stages(stages, &formats, &state.for_pipeline())
                    .is_ok()
            }
        }
    }
}

/// Async warm-order handoff produced during device creation without running
/// synchronous 250 ms serial shader compiles on the critical path.
#[derive(Debug, Default, Clone)]
pub struct AsyncWarmHandoff {
    pub directory: PathBuf,
    /// Ordered recipe paths (used-first, excluding `warm-order.json` and refused entries).
    pub recipes: Vec<PathBuf>,
}

/// Incremental `VkPipelineCache` checkpoint policy so newly compiled PSOs are
/// persisted periodically instead of only on clean exit.
#[derive(Debug, Clone)]
pub struct PipelineCacheCheckpointPolicy {
    min_new_psos: u32,
    min_interval: Duration,
    psos_since_checkpoint: u32,
    last_checkpoint: Option<Instant>,
}

impl Default for PipelineCacheCheckpointPolicy {
    fn default() -> Self {
        Self::new(
            DEFAULT_CHECKPOINT_MIN_PSOS,
            Duration::from_secs(DEFAULT_CHECKPOINT_INTERVAL_SECS),
        )
    }
}

impl PipelineCacheCheckpointPolicy {
    pub fn new(min_new_psos: u32, min_interval: Duration) -> Self {
        Self {
            min_new_psos: min_new_psos.max(1),
            min_interval,
            psos_since_checkpoint: 0,
            last_checkpoint: None,
        }
    }

    pub fn record_compiled(&mut self) {
        self.psos_since_checkpoint = self.psos_since_checkpoint.saturating_add(1);
    }

    pub fn should_checkpoint(&self, now: Instant) -> bool {
        if self.psos_since_checkpoint >= self.min_new_psos {
            return true;
        }
        self.psos_since_checkpoint > 0
            && self
                .last_checkpoint
                .is_some_and(|t| now.saturating_duration_since(t) >= self.min_interval)
    }

    pub fn mark_checkpointed(&mut self, now: Instant) {
        self.psos_since_checkpoint = 0;
        self.last_checkpoint = Some(now);
    }

    pub fn psos_since_checkpoint(&self) -> u32 {
        self.psos_since_checkpoint
    }
}

/// Recipe entry for used-first precompile ordering:
/// `used compute` -> `used graphics` -> `other compute` -> `other graphics`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarmRecipeCandidate {
    pub name: String,
    pub is_compute: bool,
    pub first_used_interval: Option<u64>,
}

/// Returns `true` if a recipe filename denotes a compute pipeline (`cs-...` or `cs_...`).
pub fn is_compute_recipe_name(name: &str) -> bool {
    name.starts_with("cs-")
        || name.starts_with("cs_")
        || name.contains("-cs-")
        || name.contains("_cs_")
}

/// Builds a used-first [`AsyncWarmHandoff`] from `warm-order.json` entries,
/// excluding any recipes recorded in `warm-refused.txt` for the active
/// `(adapter_key, translator_version)` fingerprint.
pub fn build_async_warm_handoff(
    directory: &Path,
    ordered: &[(String, u64)],
    adapter_key: &str,
    translator_version: &str,
) -> AsyncWarmHandoff {
    let refused = RefusedPipelineLog::load(directory, adapter_key, translator_version);
    let mut candidates: Vec<WarmRecipeCandidate> = ordered
        .iter()
        .filter(|(name, _)| {
            let stem = name.strip_suffix(".json").unwrap_or(name);
            !refused.is_refused(name) && !refused.is_refused(stem)
        })
        .map(|(name, interval)| WarmRecipeCandidate {
            name: name.clone(),
            is_compute: is_compute_recipe_name(name),
            first_used_interval: Some(*interval),
        })
        .collect();
    sort_recipes_used_first(&mut candidates);
    let recipes = candidates
        .into_iter()
        .map(|c| directory.join(c.name))
        .collect();
    AsyncWarmHandoff {
        directory: directory.to_path_buf(),
        recipes,
    }
}

/// Sorts precompile candidates in strict used-first order:
/// 1. Previously used compute PSOs (earliest `first_used_interval` first)
/// 2. Previously used graphics PSOs (earliest `first_used_interval` first)
/// 3. Remaining compute PSOs
/// 4. Remaining graphics PSOs
pub fn sort_recipes_used_first(candidates: &mut [WarmRecipeCandidate]) {
    candidates.sort_by(|a, b| {
        let bucket = |c: &WarmRecipeCandidate| match (c.first_used_interval.is_some(), c.is_compute)
        {
            (true, true) => 0u8,
            (true, false) => 1u8,
            (false, true) => 2u8,
            (false, false) => 3u8,
        };
        bucket(a)
            .cmp(&bucket(b))
            .then_with(|| {
                a.first_used_interval
                    .unwrap_or(u64::MAX)
                    .cmp(&b.first_used_interval.unwrap_or(u64::MAX))
            })
            .then_with(|| a.name.cmp(&b.name))
    });
}

/// Stamp persisted to `precompiled.txt` keying translator flags, cache folder tag,
/// and pipeline counts so `--if-needed` skips return in <5 ms when up to date.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecompiledStamp {
    pub translator_flags: String,
    pub cache_dir_tag: String,
    pub compute_count: usize,
    pub graphics_count: usize,
}

impl PrecompiledStamp {
    pub fn encode(&self) -> String {
        format!(
            "translator_flags={}\ncache_dir_tag={}\ncompute_count={}\ngraphics_count={}\n",
            self.translator_flags, self.cache_dir_tag, self.compute_count, self.graphics_count
        )
    }

    pub fn decode(text: &str) -> Option<Self> {
        let mut translator_flags = None;
        let mut cache_dir_tag = None;
        let mut compute_count = None;
        let mut graphics_count = None;
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                match k.trim() {
                    "translator_flags" => translator_flags = Some(v.trim().to_string()),
                    "cache_dir_tag" => cache_dir_tag = Some(v.trim().to_string()),
                    "compute_count" => compute_count = v.trim().parse::<usize>().ok(),
                    "graphics_count" => graphics_count = v.trim().parse::<usize>().ok(),
                    _ => {}
                }
            }
        }
        Some(Self {
            translator_flags: translator_flags?,
            cache_dir_tag: cache_dir_tag?,
            compute_count: compute_count?,
            graphics_count: graphics_count?,
        })
    }

    pub fn load(dir: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(dir.join(PRECOMPILED_STAMP_FILE)).ok()?;
        Self::decode(&text)
    }

    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        crate::present::write_atomic(&dir.join(PRECOMPILED_STAMP_FILE), self.encode().as_bytes())
    }

    /// Returns `true` iff `precompiled.txt` in `dir` matches `expected` identically.
    pub fn is_up_to_date(dir: &Path, expected: &Self) -> bool {
        Self::load(dir).is_some_and(|stored| stored == *expected)
    }
}

#[derive(Default)]
pub(crate) struct Usage {
    directory: Option<PathBuf>,
    pending: BTreeMap<String, (u64, Recipe)>,
    first_created_before_present: BTreeMap<String, u64>,
    present_interval: u64,
    stats: PipelineStats,
    async_warm_handoff: Option<AsyncWarmHandoff>,
    checkpoint: PipelineCacheCheckpointPolicy,
}

#[derive(Default, Serialize, Deserialize)]
struct WarmOrder {
    schema_version: u32,
    recipes: Vec<(String, u64)>,
}

/// Read startup-priority PSO recipe filenames from a runtime cache directory.
pub fn warm_order(directory: &Path) -> Vec<(String, u64)> {
    let path = directory.join(WARM_ORDER_FILE);
    // At 64 KiB (some 1,400 recipes) a grown order was dropped whole: G140
    // left 3,678 recipes in a 167 KB order and G141 queued none of them.
    // `MAX_RECIPES` names take ~45 bytes each.
    if !path
        .metadata()
        .is_ok_and(|meta| meta.len() <= WARM_ORDER_MAX_BYTES)
    {
        return Vec::new();
    }
    let Some(order) = std::fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<WarmOrder>(&bytes).ok())
    else {
        return Vec::new();
    };
    if order.schema_version != 1 {
        return Vec::new();
    }
    order
        .recipes
        .into_iter()
        .filter(|(name, _)| {
            let path = Path::new(name);
            path.file_name() == Some(path.as_os_str())
                && path.extension().is_some_and(|ext| ext == "json")
                && name != WARM_ORDER_FILE
        })
        .collect()
}

impl ComputeRunner {
    /// Warm one captured PSO with its original stages, formats and fixed state.
    pub fn warm_recipe(&self, bytes: &[u8]) -> Result<bool, serde_json::Error> {
        Ok(serde_json::from_slice::<Recipe>(bytes)?.warm(self))
    }

    /// Load the device-specific driver cache (`driver.bin` + optional `seed`) on the
    /// critical path and prepare an async warm-order handoff (no 250 ms serial compile
    /// on the device-creation thread). Call [`Self::take_async_warm_handoff`] from a
    /// background worker pool to warm queued recipes asynchronously.
    pub fn enable_pipeline_cache(&self, root: &Path, prewarm: bool) -> PipelineStats {
        self.enable_pipeline_cache_with_seed(root, prewarm, None)
    }

    pub fn enable_pipeline_cache_with_seed(
        &self,
        root: &Path,
        prewarm: bool,
        seed: Option<&Path>,
    ) -> PipelineStats {
        let start = Instant::now();
        let adapter_key = self.adapter_cache_key();
        let directory = root.join(VERSION).join(&adapter_key);
        if let Ok(purged) =
            purge_incompatible_shader_cache(&directory, strata_shader::cache::COMPILER_SOURCE_HASH)
            && purged > 0
        {
            eprintln!(
                "[strata-gpu] pipeline cache: purged {purged} stale entries for translator hash {}",
                strata_shader::cache::COMPILER_SOURCE_HASH
            );
        }
        let mut driver_cache_loaded = self
            .load_pipeline_cache(&directory.join("driver.bin"))
            .unwrap_or(false);
        if let Some(seed) = seed {
            driver_cache_loaded |= self.load_pipeline_cache(seed).unwrap_or(false);
        }
        let blobs = crate::pipeline_blobs::enable(&directory, driver_cache_loaded);
        eprintln!(
            "[strata-gpu] pipeline blobs (one cached driver blob per pipeline): {}",
            if blobs { "on" } else { "off (warm driver.bin)" }
        );
        let ordered = warm_order(&directory);
        let priorities: BTreeMap<_, _> = ordered.iter().cloned().collect();
        let handoff = if prewarm {
            // Fast metadata-free handoff: use `warm-order.json` directly (filtered by
            // `warm-refused.txt`) so the device-creation critical path never runs
            // `read_dir` + `metadata()` or blocks for 250 ms compiling PSOs serially.
            Some(build_async_warm_handoff(
                &directory,
                &ordered,
                &adapter_key,
                strata_shader::cache::COMPILER_SOURCE_HASH,
            ))
        } else {
            None
        };
        let mut usage = self
            .pipeline_usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        usage.directory = Some(directory);
        usage.first_created_before_present = priorities;
        usage.async_warm_handoff = handoff;
        usage.stats = PipelineStats {
            driver_cache_loaded,
            prewarmed: 0,
            warmup_ms: start.elapsed().as_secs_f64() * 1000.0,
            ..PipelineStats::default()
        };
        usage.stats
    }

    /// Takes the pending [`AsyncWarmHandoff`] prepared by [`Self::enable_pipeline_cache_with_seed`]
    /// so background worker threads can compile recipes off the device-creation critical path.
    pub fn take_async_warm_handoff(&self) -> Option<AsyncWarmHandoff> {
        self.pipeline_usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .async_warm_handoff
            .take()
    }

    /// Warms a single recipe `.json` file from an [`AsyncWarmHandoff`] on a background
    /// thread and updates `PipelineStats::prewarmed`.
    pub fn warm_recipe_file(&self, path: &Path) -> bool {
        let Ok(meta) = path.metadata() else {
            return false;
        };
        if meta.len() > MAX_RECIPE_BYTES {
            return false;
        }
        let Ok(file) = std::fs::File::open(path) else {
            return false;
        };
        let Ok(recipe) = serde_json::from_reader::<_, Recipe>(std::io::BufReader::new(file)) else {
            return false;
        };
        let warmed = recipe.warm(self);
        if warmed {
            let mut usage = self
                .pipeline_usage
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            usage.stats.prewarmed = usage.stats.prewarmed.saturating_add(1);
            usage.checkpoint.record_compiled();
        }
        warmed
    }

    /// Incrementally checkpoints `driver.bin` when enough new pipelines have been
    /// compiled or the checkpoint interval has elapsed, preventing loss of compiled
    /// PSOs on crash. Returns `Ok(true)` if a checkpoint was written.
    pub fn maybe_checkpoint_pipeline_cache(&self) -> Result<bool, crate::context::GpuError> {
        let now = Instant::now();
        // Claimed under the lock: eight workers finishing together each
        // serialized and wrote the whole driver cache (125 MB) before.
        let directory = {
            let mut usage = self
                .pipeline_usage
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !usage.checkpoint.should_checkpoint(now) {
                return Ok(false);
            }
            let Some(dir) = usage.directory.clone() else {
                return Ok(false);
            };
            usage.checkpoint.mark_checkpointed(now);
            dir
        };
        let io = |e: std::io::Error| crate::context::GpuError::Io(e.to_string());
        std::fs::create_dir_all(&directory).map_err(io)?;
        self.save_pipeline_cache(&directory.join("driver.bin"))?;
        Ok(true)
    }

    pub fn pipeline_stats(&self) -> PipelineStats {
        self.pipeline_usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats
    }

    pub fn pipeline_end_present_interval(&self) {
        {
            let mut usage = self
                .pipeline_usage
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            usage.present_interval = usage.present_interval.saturating_add(1);
        }
        self.on_frame_boundary();
    }

    pub(crate) fn record_pipeline(
        &self,
        key: String,
        graphics: bool,
        elapsed: Duration,
        recipe: impl FnOnce() -> Recipe,
    ) {
        let mut usage = self
            .pipeline_usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let stats = &mut usage.stats;
        if graphics {
            stats.created_graphics += 1;
        } else {
            stats.created_compute += 1;
        }
        stats.creation_ms += elapsed.as_secs_f64() * 1000.0;
        usage.checkpoint.record_compiled();
        COMPILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if usage.directory.is_some() && usage.pending.len() < MAX_RECIPES {
            let interval = usage.present_interval;
            usage
                .pending
                .entry(key)
                .or_insert_with(|| (interval, recipe()));
        }
    }

    /// Asks for `driver.bin` to be written soon, whatever the checkpoint policy
    /// says: after a build that took seconds, which a stalled frame loop would
    /// not save before the run ends (runs 213/214 built the same 20 s compute
    /// pipelines at every boot). The cache's writer thread
    /// (`strata_hle::pipeline_cache`) writes it, not the caller: writing the
    /// whole cache (72 MB by run 233) here held the dispatch waiting for this
    /// build.
    pub fn save_driver_cache_now(&self) -> Result<bool, crate::context::GpuError> {
        COMPILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        SAVE_NOW.store(true, std::sync::atomic::Ordering::Release);
        Ok(true)
    }

    /// Writes `driver.bin` at once (the writer thread, and the run's end).
    pub fn write_driver_cache(&self) -> Result<bool, crate::context::GpuError> {
        let directory = {
            let usage = self
                .pipeline_usage
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match usage.directory.clone() {
                Some(d) => d,
                None => return Ok(false),
            }
        };
        let io = |e: std::io::Error| crate::context::GpuError::Io(e.to_string());
        std::fs::create_dir_all(&directory).map_err(io)?;
        self.save_pipeline_cache(&directory.join("driver.bin"))?;
        Ok(true)
    }

    pub fn flush_pipeline_cache(&self) -> Result<(), crate::context::GpuError> {
        let compiled = COMPILED.load(std::sync::atomic::Ordering::Relaxed);
        let (directory, pending, mut priorities) = {
            let mut usage = self
                .pipeline_usage
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(directory) = usage.directory.clone() else {
                return Ok(());
            };
            // Nothing compiled since the last save and no recipe waiting: the
            // cache on disk is the one in memory.
            if usage.pending.is_empty()
                && compiled == SAVED.load(std::sync::atomic::Ordering::Relaxed)
            {
                return Ok(());
            }
            (
                directory,
                std::mem::take(&mut usage.pending),
                usage.first_created_before_present.clone(),
            )
        };
        let io = |e: std::io::Error| crate::context::GpuError::Io(e.to_string());
        let result = (|| {
            std::fs::create_dir_all(&directory).map_err(io)?;
            let lock = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(directory.join("usage.lock"))
                .map_err(io)?;
            lock.try_lock().map_err(|error| io(error.into()))?;
            for (name, interval) in warm_order(&directory) {
                priorities
                    .entry(name)
                    .and_modify(|old| *old = (*old).min(interval))
                    .or_insert(interval);
            }
            self.save_pipeline_cache(&directory.join("driver.bin"))?;
            for (key, (interval, recipe)) in &pending {
                let Ok(bytes) = serde_json::to_vec(recipe) else {
                    continue;
                };
                if bytes.len() as u64 <= MAX_RECIPE_BYTES {
                    let name = format!("{key}.json");
                    crate::present::write_atomic(&directory.join(&name), &bytes).map_err(io)?;
                    priorities
                        .entry(name)
                        .and_modify(|old| *old = (*old).min(*interval))
                        .or_insert(*interval);
                }
            }
            let mut old: Vec<_> = std::fs::read_dir(&directory)
                .map_err(io)?
                .flatten()
                .filter(|e| {
                    e.file_name() != WARM_ORDER_FILE
                        && e.path().extension().is_some_and(|s| s == "json")
                })
                .collect();
            old.sort_by_cached_key(|e| {
                (
                    priorities
                        .get(e.file_name().to_string_lossy().as_ref())
                        .copied()
                        .unwrap_or(u64::MAX),
                    std::cmp::Reverse(e.metadata().and_then(|m| m.modified()).ok()),
                    e.file_name(),
                )
            });
            for e in old.iter().skip(MAX_RECIPES) {
                let _ = std::fs::remove_file(e.path());
            }
            priorities.retain(|name, _| directory.join(name).is_file());
            if !priorities.is_empty() {
                let mut recipes: Vec<_> = priorities
                    .iter()
                    .map(|(name, &rank)| (name.clone(), rank))
                    .collect();
                recipes.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                let order = WarmOrder {
                    schema_version: 1,
                    recipes,
                };
                let bytes = serde_json::to_vec(&order)
                    .map_err(std::io::Error::other)
                    .map_err(io)?;
                crate::present::write_atomic(&directory.join(WARM_ORDER_FILE), &bytes)
                    .map_err(io)?;
            }
            Ok(())
        })();
        let mut usage = self
            .pipeline_usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if result.is_err() {
            for (key, recipe) in pending {
                usage.pending.entry(key).or_insert(recipe);
            }
        } else {
            usage.first_created_before_present = priorities;
            SAVED.fetch_max(compiled, std::sync::atomic::Ordering::Relaxed);
        }
        result
    }
}

/// Pipelines compiled in this process, and how many of them the last save
/// of the cache held.
static COMPILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SAVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// A save was asked for at once ([`ComputeRunner::save_driver_cache_now`]).
static SAVE_NOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A pipeline was created through the driver's cache.
pub(crate) fn note_compiled() {
    COMPILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the cache in memory holds pipelines its last save did not.
pub fn cache_changed() -> bool {
    COMPILED.load(std::sync::atomic::Ordering::Relaxed)
        != SAVED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Takes a request for a save at once.
pub fn take_save_now() -> bool {
    SAVE_NOW.swap(false, std::sync::atomic::Ordering::AcqRel)
}

/// Identify a captured mesh PSO without creating a Vulkan device.
pub fn recipe_is_mesh(bytes: &[u8]) -> Result<bool, serde_json::Error> {
    Ok(matches!(
        serde_json::from_slice::<Recipe>(bytes)?,
        Recipe::Graphics {
            stages: Stages::Mesh { .. },
            ..
        }
    ))
}

// ============================================================================
// Refused-Pipeline Tracking, Cache Auto-Purge & Bounded Eager Compilation
// ============================================================================

/// Filename storing pipeline keys refused by the driver, keyed by fingerprint.
pub const WARM_REFUSED_FILE: &str = "warm-refused.txt";
/// Filename storing the shader translator version that produced a cache directory.
pub const TRANSLATOR_VERSION_FILE: &str = "translator-version.txt";
/// Default cap on eager pipeline compilations during startup (`STRATA_PIPELINE_EAGER`).
pub const DEFAULT_PIPELINE_EAGER: usize = 256;

/// Returns the configured eager pipeline compilation cap (`STRATA_PIPELINE_EAGER`, default 256).
pub fn pipeline_eager_limit() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        crate::envx::var("STRATA_PIPELINE_EAGER")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_PIPELINE_EAGER)
    })
}

/// Bounds the number of eager pipeline compilations to `limit`.
pub const fn bounded_eager_count(available: usize, limit: usize) -> usize {
    if available < limit { available } else { limit }
}

/// Tracks pipelines refused by the driver in `warm-refused.txt`, invalidated
/// automatically whenever the `driver + translator` fingerprint changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefusedPipelineLog {
    fingerprint: String,
    refused: std::collections::BTreeSet<String>,
}

impl RefusedPipelineLog {
    pub fn new(driver_fingerprint: &str, translator_version: &str) -> Self {
        Self {
            fingerprint: format!("{driver_fingerprint}|{translator_version}"),
            refused: std::collections::BTreeSet::new(),
        }
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Loads `warm-refused.txt` from `dir`. If the stored fingerprint does not
    /// match `driver_fingerprint|translator_version`, returns an empty log so
    /// previously refused pipelines are retried on the new driver/translator.
    pub fn load(dir: &Path, driver_fingerprint: &str, translator_version: &str) -> Self {
        let mut log = Self::new(driver_fingerprint, translator_version);
        let Ok(text) = std::fs::read_to_string(dir.join(WARM_REFUSED_FILE)) else {
            return log;
        };
        let mut lines = text.lines();
        let Some(header) = lines.next() else {
            return log;
        };
        let Some(stored_fp) = header.strip_prefix("# fingerprint=") else {
            return log;
        };
        if stored_fp.trim() != log.fingerprint {
            return log;
        }
        for line in lines {
            let key = line.trim();
            if !key.is_empty() && !key.starts_with('#') {
                log.refused.insert(key.to_string());
            }
        }
        log
    }

    pub fn record(&mut self, pipeline_key: impl Into<String>) -> bool {
        self.refused.insert(pipeline_key.into())
    }

    pub fn is_refused(&self, pipeline_key: &str) -> bool {
        self.refused.contains(pipeline_key)
    }

    pub fn len(&self) -> usize {
        self.refused.len()
    }

    pub fn is_empty(&self) -> bool {
        self.refused.is_empty()
    }

    /// Persists `warm-refused.txt` atomically into `dir`.
    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let mut out = format!("# fingerprint={}\n", self.fingerprint);
        for key in &self.refused {
            out.push_str(key);
            out.push('\n');
        }
        crate::present::write_atomic(&dir.join(WARM_REFUSED_FILE), out.as_bytes())
    }
}

/// Auto-purges incompatible shader/pipeline cache files on startup whenever
/// `translator-version.txt` in `cache_dir` does not match `current_translator_version`.
/// Returns the number of purged files.
pub fn purge_incompatible_shader_cache(
    cache_dir: &Path,
    current_translator_version: &str,
) -> std::io::Result<usize> {
    std::fs::create_dir_all(cache_dir)?;
    let version_path = cache_dir.join(TRANSLATOR_VERSION_FILE);
    if let Ok(existing) = std::fs::read_to_string(&version_path)
        && existing.trim() == current_translator_version
    {
        return Ok(0);
    }
    let mut purged = 0usize;
    for entry in std::fs::read_dir(cache_dir)?.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name();
        if name == TRANSLATOR_VERSION_FILE {
            continue;
        }
        let is_cache_file = name == WARM_REFUSED_FILE
            || name == PRECOMPILED_STAMP_FILE
            || path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| matches!(ext, "spv" | "bin" | "json" | "pso"));
        if is_cache_file && std::fs::remove_file(&path).is_ok() {
            purged += 1;
        }
    }
    crate::present::write_atomic(&version_path, current_translator_version.as_bytes())?;
    Ok(purged)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_warm_order_is_read_whole() {
        let dir = std::env::temp_dir().join(format!("strata-warm-order-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let recipes: Vec<(String, u64)> = (0..4000)
            .map(|i| (format!("cs-{i:016x}-0.json"), 0))
            .collect();
        let json = serde_json::json!({"schema_version": 1, "recipes": recipes});
        let bytes = serde_json::to_vec(&json).unwrap();
        assert!(bytes.len() > 64 * 1024);
        std::fs::write(dir.join(WARM_ORDER_FILE), bytes).unwrap();
        assert_eq!(warm_order(&dir).len(), 4000);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refused_pipeline_log_persists_and_invalidates_on_fingerprint_change() {
        let dir = std::env::temp_dir().join(format!("strata-refused-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut log = RefusedPipelineLog::new("amd-24.10", "translator-v1");
        assert!(log.record("pso_deadbeef"));
        assert!(log.record("pso_cafebabe"));
        log.save(&dir).unwrap();

        let reloaded = RefusedPipelineLog::load(&dir, "amd-24.10", "translator-v1");
        assert_eq!(reloaded.len(), 2);
        assert!(reloaded.is_refused("pso_deadbeef"));

        let upgraded = RefusedPipelineLog::load(&dir, "amd-24.10", "translator-v2");
        assert!(upgraded.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn purge_incompatible_shader_cache_clears_old_translator_files() {
        let dir = std::env::temp_dir().join(format!("strata-purge-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(TRANSLATOR_VERSION_FILE), "translator-v1").unwrap();
        std::fs::write(dir.join("shader1.spv"), b"old").unwrap();
        std::fs::write(dir.join("warm-order.json"), b"{}").unwrap();
        std::fs::write(dir.join(WARM_REFUSED_FILE), b"# fingerprint=x\n").unwrap();

        // Same version -> no purge
        assert_eq!(
            purge_incompatible_shader_cache(&dir, "translator-v1").unwrap(),
            0
        );
        // Newer version -> purges all 3 cache files
        assert_eq!(
            purge_incompatible_shader_cache(&dir, "translator-v2").unwrap(),
            3
        );
        // Second call with v2 -> 0 purged
        assert_eq!(
            purge_incompatible_shader_cache(&dir, "translator-v2").unwrap(),
            0
        );
        assert_eq!(bounded_eager_count(1000, DEFAULT_PIPELINE_EAGER), 256);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn used_first_ordering_prioritizes_used_compute_then_used_graphics() {
        let mut list = vec![
            WarmRecipeCandidate {
                name: "gfx_unused.json".into(),
                is_compute: false,
                first_used_interval: None,
            },
            WarmRecipeCandidate {
                name: "cs_unused.json".into(),
                is_compute: true,
                first_used_interval: None,
            },
            WarmRecipeCandidate {
                name: "gfx_used_late.json".into(),
                is_compute: false,
                first_used_interval: Some(5),
            },
            WarmRecipeCandidate {
                name: "cs_used_late.json".into(),
                is_compute: true,
                first_used_interval: Some(3),
            },
            WarmRecipeCandidate {
                name: "cs_used_early.json".into(),
                is_compute: true,
                first_used_interval: Some(1),
            },
        ];
        sort_recipes_used_first(&mut list);
        let names: Vec<&str> = list.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "cs_used_early.json",
                "cs_used_late.json",
                "gfx_used_late.json",
                "cs_unused.json",
                "gfx_unused.json",
            ]
        );
    }

    #[test]
    fn incremental_checkpoint_policy_triggers_on_count_or_interval() {
        let t0 = Instant::now();
        let mut policy = PipelineCacheCheckpointPolicy::new(4, Duration::from_secs(30));
        assert!(!policy.should_checkpoint(t0));
        policy.mark_checkpointed(t0);

        for _ in 0..3 {
            policy.record_compiled();
        }
        assert!(!policy.should_checkpoint(t0 + Duration::from_secs(10)));
        assert!(policy.should_checkpoint(t0 + Duration::from_secs(30)));

        policy.record_compiled();
        assert!(policy.should_checkpoint(t0 + Duration::from_secs(1)));
        policy.mark_checkpointed(t0 + Duration::from_secs(1));
        assert_eq!(policy.psos_since_checkpoint(), 0);
    }

    #[test]
    fn precompiled_stamp_roundtrips_for_if_needed_skip() {
        let dir = std::env::temp_dir().join(format!("strata-precompiled-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let stamp = PrecompiledStamp {
            translator_flags: "rdna2-v3+bda".into(),
            cache_dir_tag: "usage-v1/amd-rdna3".into(),
            compute_count: 142,
            graphics_count: 890,
        };
        assert!(!PrecompiledStamp::is_up_to_date(&dir, &stamp));
        stamp.save(&dir).unwrap();
        assert!(PrecompiledStamp::is_up_to_date(&dir, &stamp));

        let changed = PrecompiledStamp {
            graphics_count: 891,
            ..stamp
        };
        assert!(!PrecompiledStamp::is_up_to_date(&dir, &changed));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_warm_handoff_classifies_hyphen_and_underscore_compute_and_filters_refused() {
        let dir = std::env::temp_dir().join(format!("strata-handoff-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut refused = RefusedPipelineLog::new("amd-24.10", "hash-v1");
        refused.record("cs-deadbeef-0.json");
        refused.record("gfx-bad");
        refused.save(&dir).unwrap();

        let ordered = vec![
            ("gfx-0001.json".to_string(), 1),
            ("cs-0002-0.json".to_string(), 4),
            ("cs_legacy_3.json".to_string(), 2),
            ("cs-deadbeef-0.json".to_string(), 0),
            ("gfx-bad.json".to_string(), 0),
        ];

        assert!(is_compute_recipe_name("cs-0002-0.json"));
        assert!(is_compute_recipe_name("cs_legacy_3.json"));
        assert!(is_compute_recipe_name("pre-cs-0002.json"));
        assert!(!is_compute_recipe_name("gfx-0001.json"));

        let handoff = build_async_warm_handoff(&dir, &ordered, "amd-24.10", "hash-v1");
        let names: Vec<String> = handoff
            .recipes
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        // Used compute first (interval 2 then 4), then used graphics (interval 1);
        // refused entries (`cs-deadbeef-0.json` and `gfx-bad.json`) are excluded.
        assert_eq!(
            names,
            vec!["cs_legacy_3.json", "cs-0002-0.json", "gfx-0001.json"]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
