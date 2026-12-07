//! Persist the pipeline descriptions a title actually used, alongside the driver cache.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ash::vk;
use serde::{Deserialize, Serialize};

use crate::graphics::{GraphicsPsoState, GraphicsStages};
use crate::runner::ComputeRunner;

const VERSION: &str = "usage-v1";
const MAX_RECIPES: usize = 256;
const MAX_RECIPE_BYTES: u64 = 4 * 1024 * 1024;
pub const WARM_ORDER_FILE: &str = "warm-order.json";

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

#[derive(Default)]
pub(crate) struct Usage {
    directory: Option<PathBuf>,
    pending: BTreeMap<String, (u64, Recipe)>,
    first_created_before_present: BTreeMap<String, u64>,
    present_interval: u64,
    stats: PipelineStats,
}

#[derive(Default, Serialize, Deserialize)]
struct WarmOrder {
    schema_version: u32,
    recipes: Vec<(String, u64)>,
}

/// Read startup-priority PSO recipe filenames from a runtime cache directory.
pub fn warm_order(directory: &Path) -> Vec<(String, u64)> {
    let path = directory.join(WARM_ORDER_FILE);
    if !path.metadata().is_ok_and(|meta| meta.len() <= 64 * 1024) {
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

    /// Load the device-specific driver cache and a bounded set of earlier PSOs.
    pub fn enable_pipeline_cache(&self, root: &Path, prewarm: bool) -> PipelineStats {
        self.enable_pipeline_cache_with_seed(root, prewarm, None)
    }

    pub fn enable_pipeline_cache_with_seed(
        &self,
        root: &Path,
        prewarm: bool,
        seed: Option<&Path>,
    ) -> PipelineStats {
        let directory = root.join(VERSION).join(self.adapter_cache_key());
        let mut driver_cache_loaded = self
            .load_pipeline_cache(&directory.join("driver.bin"))
            .unwrap_or(false);
        if let Some(seed) = seed {
            driver_cache_loaded |= self.load_pipeline_cache(seed).unwrap_or(false);
        }
        let start = Instant::now();
        let mut prewarmed = 0;
        let priorities: BTreeMap<_, _> = warm_order(&directory).into_iter().collect();
        if prewarm && let Ok(entries) = std::fs::read_dir(&directory) {
            let mut entries: Vec<_> = entries
                .flatten()
                .filter(|e| {
                    e.file_name() != WARM_ORDER_FILE
                        && e.path().extension().is_some_and(|ext| ext == "json")
                })
                .collect();
            entries.sort_by_cached_key(|e| {
                (
                    priorities
                        .get(e.file_name().to_string_lossy().as_ref())
                        .copied()
                        .unwrap_or(u64::MAX),
                    std::cmp::Reverse(e.metadata().and_then(|m| m.modified()).ok()),
                    e.file_name(),
                )
            });
            for entry in entries.into_iter().take(32) {
                if start.elapsed() > Duration::from_millis(250) {
                    break;
                }
                if entry.metadata().is_ok_and(|m| m.len() <= MAX_RECIPE_BYTES)
                    && let Ok(file) = std::fs::File::open(entry.path())
                    && let Ok(recipe) =
                        serde_json::from_reader::<_, Recipe>(std::io::BufReader::new(file))
                    && recipe.warm(self)
                {
                    prewarmed += 1;
                }
            }
        }
        let mut usage = self
            .pipeline_usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        usage.directory = Some(directory);
        usage.first_created_before_present = priorities;
        usage.stats = PipelineStats {
            driver_cache_loaded,
            prewarmed,
            warmup_ms: start.elapsed().as_secs_f64() * 1000.0,
            ..PipelineStats::default()
        };
        usage.stats
    }

    pub fn pipeline_stats(&self) -> PipelineStats {
        self.pipeline_usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats
    }

    pub fn pipeline_end_present_interval(&self) {
        let mut usage = self
            .pipeline_usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        usage.present_interval = usage.present_interval.saturating_add(1);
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
        if usage.directory.is_some() && usage.pending.len() < MAX_RECIPES {
            let interval = usage.present_interval;
            usage
                .pending
                .entry(key)
                .or_insert_with(|| (interval, recipe()));
        }
    }

    pub fn flush_pipeline_cache(&self) -> Result<(), crate::context::GpuError> {
        let (directory, pending, mut priorities) = {
            let mut usage = self
                .pipeline_usage
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(directory) = usage.directory.clone() else {
                return Ok(());
            };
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
        }
        result
    }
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
}
