//! Bounded background compilation of registered host pipelines with:
//! - 120 s stuck-pipeline warm-up deadline
//! - Isolated single-pipeline retry before blacklisting
//! - RDNA2 serialized mesh PSO builds
//! - Known-bad AMD compiler-hang shader skip list (`39f0e9aeb156a61c`)

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;
use strata_gpu::graphics::GraphicsStages;
use strata_gpu::runner::{ComputeRunner, spirv_hash};

use crate::d3d12x::PipelineEntry;

/// Maximum time a single pipeline warm-up compile may take before being flagged stuck.
pub const STUCK_PIPELINE_DEADLINE: Duration = Duration::from_secs(120);

/// Known-bad AMD driver compiler-hang shader hashes skipped during warm-up.
pub const KNOWN_BAD_AMD_HANG_SHADERS: &[u64] = &[0x39f0_e9ae_b156_a61c];

/// Returns `true` if `hash` is on the known-bad AMD compiler-hang skip list.
pub fn is_known_bad_hang_shader(hash: u64) -> bool {
    KNOWN_BAD_AMD_HANG_SHADERS.contains(&hash)
}

/// Tracks stuck-pipeline deadlines, isolated single-pipeline retries before
/// blacklisting, and RDNA2 serialized mesh PSO builds.
#[derive(Debug)]
pub struct WarmupPolicy {
    pub deadline: Duration,
    pub serialize_rdna2_mesh_pso: bool,
    retried: HashSet<u64>,
    blacklisted: HashSet<u64>,
}

impl Default for WarmupPolicy {
    fn default() -> Self {
        Self {
            deadline: STUCK_PIPELINE_DEADLINE,
            serialize_rdna2_mesh_pso: true,
            retried: HashSet::new(),
            blacklisted: HashSet::new(),
        }
    }
}

impl WarmupPolicy {
    /// Returns `true` when `hash` must be skipped (known-bad AMD hang or blacklisted).
    pub fn should_skip(&self, hash: u64) -> bool {
        is_known_bad_hang_shader(hash) || self.blacklisted.contains(&hash)
    }

    /// Returns `true` if a compile has exceeded the 120 s stuck-pipeline deadline.
    pub fn is_stuck(&self, elapsed: Duration) -> bool {
        elapsed >= self.deadline
    }

    /// Records a warm-up failure for `hash`. Returns `true` on the first failure
    /// so the caller performs an isolated single-pipeline retry; returns `false`
    /// on the second failure and permanently blacklists `hash`.
    pub fn record_failure_should_retry(&mut self, hash: u64) -> bool {
        if self.retried.insert(hash) {
            true
        } else {
            self.blacklisted.insert(hash);
            false
        }
    }

    #[cfg(test)]
    pub fn is_blacklisted(&self, hash: u64) -> bool {
        self.blacklisted.contains(&hash)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    Compute(u64),
    Graphics(u64),
}

impl Key {
    fn hash_value(self) -> u64 {
        match self {
            Self::Compute(h) | Self::Graphics(h) => h,
        }
    }
}

struct Job {
    key: Key,
    pipeline: PipelineEntry,
    formats: Vec<vk::Format>,
}

enum WorkItem {
    Pipeline(Box<Job>, bool),
    Recipe(PathBuf),
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    recipes: VecDeque<PathBuf>,
    pending: HashSet<Key>,
    policy: WarmupPolicy,
    stop: bool,
}

static RDNA2_MESH_PSO_LOCK: Mutex<()> = Mutex::new(());

/// Jobs and recipes ever queued (for the compile screen's "made / of").
static ENQUEUED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The live precompiler's queue, for [`status`].
static LIVE: Mutex<Option<std::sync::Weak<(Mutex<Queue>, Condvar)>>> = Mutex::new(None);

/// `(queued ever, still to make)`: jobs queued or being made plus recipes
/// not yet taken. `(0, 0)` without a precompiler.
pub(crate) fn status() -> (u64, u64) {
    let Some(queue) = LIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(std::sync::Weak::upgrade)
    else {
        return (0, 0);
    };
    let q = queue.0.lock().unwrap_or_else(|e| e.into_inner());
    (
        ENQUEUED.load(std::sync::atomic::Ordering::Relaxed),
        (q.pending.len() + q.recipes.len()) as u64,
    )
}

/// Whether workers pause while the title's own thread builds a compute
/// pipeline (`STRATA_PSO_YIELD=1`; off by default). Pausing left the whole
/// pool idle through each 20-40 s compile a dispatch waited for (run G42:
/// eight in a row); vodka's pool keeps building.
fn yield_to_live_compiles() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_PSO_YIELD").is_ok_and(|v| v.trim() == "1"))
}

/// Precompile workers that keep taking jobs once the world runs
/// (`STRATA_IN_WORLD_PSO_WORKERS`; unset: all of them). Vodka defaults to
/// `(logical / 6).clamp(1, 3)` so the title's threads keep their cores;
/// here that would slow the compiles the world still waits for.
fn in_world_cap() -> Option<usize> {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let raw = crate::envx::var("STRATA_IN_WORLD_PSO_WORKERS").ok()?;
        let raw = raw.trim();
        if raw.eq_ignore_ascii_case("vodka") {
            let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
            return Some((logical / 6).clamp(1, 3));
        }
        raw.parse::<usize>().ok().map(|n| n.max(1))
    })
}

/// Maximum number of queued background PSO warm-up jobs. Every compute
/// pipeline the title creates is made here before its first dispatch
/// (MiniXS `pipeline/make.rs` queues them all): at 256 the rest were
/// dropped, and with translations read from disk at creation nearly all of
/// the world's ~1,500 overflowed, so each was built at its first dispatch
/// while the frame waited (runs 213/214, 20 s apiece).
const MAX_PENDING_JOBS: usize = 4096;

fn pso_worker_count(is_amd_windows: bool) -> usize {
    if let Ok(raw) = crate::envx::var("STRATA_PSO_WORKERS")
        && let Ok(n) = raw.trim().parse::<usize>()
    {
        return strata_gpu::pso_async::effective_pipeline_compiler_workers(
            n.clamp(1, 32),
            true,
            is_amd_windows,
        );
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    strata_gpu::pso_async::effective_pipeline_compiler_workers(
        (cpus / 2).clamp(2, 16),
        false,
        is_amd_windows,
    )
}

/// Moves the calling worker between normal and helper priority.
fn set_boosted(boosted: &mut bool, want: bool) {
    if *boosted == want {
        return;
    }
    *boosted = want;
    if want {
        #[cfg(windows)]
        {
            use std::ffi::c_void;
            unsafe extern "system" {
                fn GetCurrentThread() -> *mut c_void;
                fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
            }
            // SAFETY: the calling thread's pseudo-handle; 0 is NORMAL.
            unsafe { SetThreadPriority(GetCurrentThread(), 0) };
        }
    } else {
        crate::cores::apply_helper_priority_for_current_thread();
    }
}

pub(crate) struct Precompiler {
    queue: Arc<(Mutex<Queue>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl Precompiler {
    pub(crate) fn spawn(runner: &Arc<ComputeRunner>) -> Option<Self> {
        let queue = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let is_amd_windows = cfg!(windows) && runner.vendor_id == 0x1002;
        let count = pso_worker_count(is_amd_windows);
        let mut workers = Vec::with_capacity(count);
        for idx in 0..count {
            let runner = Arc::downgrade(runner);
            let worker_queue = Arc::clone(&queue);
            let handle = std::thread::Builder::new()
                .name(format!("strata-pso-{idx}"))
                .spawn(move || {
                    // Leave PSO compile threads unbound from the primary CCD at
                    // below-normal priority so they never starve title threads.
                    crate::cores::apply_helper_priority_for_current_thread();
                    let mut boosted = false;
                    let (lock, ready) = &*worker_queue;
                    loop {
                        // Vodka `in_world_worker_cap` (opt-in here): past the
                        // cap, a worker takes nothing once the world runs,
                        // unless a dispatch waits on a compile.
                        if in_world_cap().is_some_and(|cap| idx >= cap)
                            && crate::phase_hold::in_world()
                            && !runner.upgrade().is_some_and(|r| r.has_live_compiles())
                        {
                            std::thread::sleep(std::time::Duration::from_millis(100));
                            continue;
                        }
                        if yield_to_live_compiles()
                            && let Some(live_runner) = runner.upgrade()
                            && live_runner.has_live_compiles()
                        {
                            std::thread::sleep(std::time::Duration::from_millis(25));
                            continue;
                        }
                        let work = {
                            let mut queue = ready
                                .wait_while(
                                    lock.lock().unwrap_or_else(|e| e.into_inner()),
                                    |queue| {
                                        !queue.stop
                                            && queue.jobs.is_empty()
                                            && queue.recipes.is_empty()
                                    },
                                )
                                .unwrap_or_else(|e| e.into_inner());
                            if queue.stop {
                                return;
                            }
                            if !queue.jobs.is_empty() {
                                let next = queue
                                    .jobs
                                    .iter()
                                    // Compute first: a dispatch whose pipeline is
                                    // not made holds the frame for it, as an
                                    // emulated mesh PSO's expansion pass does.
                                    .position(|job| {
                                        matches!(job.key, Key::Compute(_))
                                            || job.pipeline.mesh_emu.is_some()
                                    })
                                    .unwrap_or(0);
                                let job = queue.jobs.remove(next).unwrap();
                                WorkItem::Pipeline(
                                    Box::new(job),
                                    queue.policy.serialize_rdna2_mesh_pso,
                                )
                            } else {
                                WorkItem::Recipe(queue.recipes.pop_front().unwrap())
                            }
                        };
                        let Some(runner) = runner.upgrade() else {
                            return;
                        };
                        // Vodka `boost_pipeline_owner`: at normal priority while
                        // the title waits for the queue (the render-phase hold)
                        // or a dispatch waits on a compile, else below normal.
                        set_boosted(
                            &mut boosted,
                            crate::phase_hold::holding() || runner.has_live_compiles(),
                        );
                        let (job, serialize_mesh) = match work {
                            WorkItem::Recipe(path) => {
                                if runner.warm_recipe_file(&path)
                                    && let Err(error) = runner.maybe_checkpoint_pipeline_cache()
                                {
                                    crate::crash::log_line(&format!(
                                        "pipeline cache checkpoint: {error}"
                                    ));
                                }
                                continue;
                            }
                            WorkItem::Pipeline(job, serialize_mesh) => (job, serialize_mesh),
                        };
                        let hash = job.key.hash_value();
                        if lock
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .policy
                            .should_skip(hash)
                        {
                            lock.lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .pending
                                .remove(&job.key);
                            continue;
                        }
                        let compile_once = || -> Result<(), String> {
                            let pipeline = &job.pipeline;
                            if matches!(job.key, Key::Compute(_)) {
                                runner
                                    .pipeline_for(&pipeline.spirv, None)
                                    .map(|_| ())
                                    .map_err(|e| e.to_string())
                            } else if let Some(emu) = &pipeline.mesh_emu {
                                // An emulated mesh PSO (no VK_EXT_mesh_shader):
                                // its compute expansion and the VS + PS pipeline
                                // the draw uses. Before G141 neither was made
                                // here (`mesh` and `vertex` are None), so each
                                // compute pass held the frame at its first
                                // dispatch (G140: 10-40 s apiece) and each
                                // draw was left out until its pipeline was
                                // built (vodka `pipeline/make.rs` queues every
                                // pipeline the title creates).
                                runner
                                    .pipeline_for(&emu.compute, None)
                                    .map_err(|e| e.to_string())?;
                                let mut state = pipeline.gfx.clone().unwrap_or_default();
                                state.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
                                runner.with_stage_hashes(emu.vertex_hash, pipeline.spirv_hash, || {
                                    runner.precompile_graphics(
                                        GraphicsStages::Classic {
                                            vs: &emu.vertex,
                                            hs: None,
                                            ds: None,
                                            gs: None,
                                            ps: &pipeline.spirv,
                                        },
                                        &job.formats,
                                        &state,
                                    )
                                })
                                .map_err(|e| e.to_string())
                            } else if let Some(mesh) = &pipeline.mesh {
                                let _mesh_guard = serialize_mesh.then(|| {
                                    RDNA2_MESH_PSO_LOCK
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                });
                                let stages = GraphicsStages::Mesh {
                                    task: pipeline.task.as_deref(),
                                    mesh,
                                    ps: &pipeline.spirv,
                                };
                                runner
                                    .precompile_graphics(
                                        stages,
                                        &job.formats,
                                        &pipeline.gfx.clone().unwrap_or_default(),
                                    )
                                    .map_err(|e| e.to_string())
                            } else if let Some(vs) = &pipeline.vertex {
                                let stages = GraphicsStages::Classic {
                                    vs,
                                    hs: pipeline.hull.as_deref(),
                                    ds: pipeline.domain.as_deref(),
                                    gs: pipeline.geometry.as_deref(),
                                    ps: &pipeline.spirv,
                                };
                                runner
                                    .precompile_graphics(
                                        stages,
                                        &job.formats,
                                        &pipeline.gfx.clone().unwrap_or_default(),
                                    )
                                    .map_err(|e| e.to_string())
                            } else {
                                Ok(())
                            }
                        };

                        let started = Instant::now();
                        // Another thread building the same compute pipeline
                        // (`ComputeRunner::pipeline_for_now`'s single flight)
                        // finishes it: nothing failed here.
                        let building = |e: &String| e.contains("still being built");
                        let result = match compile_once() {
                            Err(e) if building(&e) => Ok(()),
                            r => r,
                        };
                        let elapsed = started.elapsed();
                        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if q.policy.is_stuck(elapsed) {
                            crate::crash::log_line(&format!(
                                "pipeline warm-up exceeded {}s deadline for {hash:#018x}",
                                q.policy.deadline.as_secs()
                            ));
                        }
                        if let Err(error) = result {
                            if q.policy.record_failure_should_retry(hash) {
                                drop(q);
                                // Isolated single-pipeline retry before blacklisting.
                                if let Err(retry_err) = compile_once().or_else(|e| {
                                    if building(&e) { Ok(()) } else { Err(e) }
                                }) {
                                    let mut q2 = lock.lock().unwrap_or_else(|e| e.into_inner());
                                    q2.policy.record_failure_should_retry(hash);
                                    crate::crash::log_line(&format!(
                                        "background pipeline retry failed (blacklisted {hash:#018x}): {retry_err}"
                                    ));
                                    q2.pending.remove(&job.key);
                                    continue;
                                }
                                lock.lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .pending
                                    .remove(&job.key);
                                if let Err(error) = runner.maybe_checkpoint_pipeline_cache() {
                                    crate::crash::log_line(&format!(
                                        "pipeline cache checkpoint: {error}"
                                    ));
                                }
                                continue;
                            }
                            crate::crash::log_line(&format!(
                                "background pipeline compilation: {error}"
                            ));
                            q.pending.remove(&job.key);
                        } else {
                            q.pending.remove(&job.key);
                            drop(q);
                            if let Err(error) = runner.maybe_checkpoint_pipeline_cache() {
                                crate::crash::log_line(&format!(
                                    "pipeline cache checkpoint: {error}"
                                ));
                            }
                        }
                    }
                });
            if let Ok(h) = handle {
                workers.push(h);
            }
        }
        if workers.is_empty() {
            return None;
        }
        *LIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(&queue));
        Some(Self { queue, workers })
    }

    pub(crate) fn enqueue_recipes(&self, recipes: Vec<PathBuf>) {
        if recipes.is_empty() {
            return;
        }
        let (lock, ready) = &*self.queue;
        let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
        ENQUEUED.fetch_add(recipes.len() as u64, std::sync::atomic::Ordering::Relaxed);
        queue.recipes.extend(recipes);
        ready.notify_all();
    }

    pub(crate) fn enqueue(
        &self,
        graphics_key: Option<u64>,
        pipeline: &PipelineEntry,
        formats: Vec<vk::Format>,
    ) {
        let words = [
            Some(pipeline.spirv.as_slice()),
            pipeline.vertex.as_deref(),
            pipeline.hull.as_deref(),
            pipeline.domain.as_deref(),
            pipeline.geometry.as_deref(),
            pipeline.task.as_deref(),
            pipeline.mesh.as_deref(),
            pipeline.mesh_emu.as_ref().map(|e| e.compute.as_slice()),
            pipeline.mesh_emu.as_ref().map(|e| e.vertex.as_slice()),
        ]
        .into_iter()
        .flatten()
        .map(<[u32]>::len)
        .sum::<usize>();
        if words > 256 * 1024 || pipeline.spirv.is_empty() {
            return;
        }
        let (lock, ready) = &*self.queue;
        let key =
            graphics_key.map_or_else(|| Key::Compute(spirv_hash(&pipeline.spirv)), Key::Graphics);
        let mut queue = lock.lock().unwrap();
        if queue.policy.should_skip(key.hash_value()) {
            return;
        }
        if queue.pending.len() < MAX_PENDING_JOBS && queue.pending.insert(key) {
            ENQUEUED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            queue.jobs.push_back(Job {
                key,
                pipeline: pipeline.clone(),
                formats,
            });
            ready.notify_one();
        }
    }
}

impl Drop for Precompiler {
    fn drop(&mut self) {
        let (lock, ready) = &*self.queue;
        lock.lock().unwrap_or_else(|e| e.into_inner()).stop = true;
        ready.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_known_bad_amd_hang_shader_and_retries_once_before_blacklist() {
        let mut policy = WarmupPolicy::default();
        assert!(policy.should_skip(0x39f0_e9ae_b156_a61c));
        assert!(!policy.should_skip(0x1234_5678));

        // First failure triggers isolated single-pipeline retry, not immediate blacklist.
        assert!(policy.record_failure_should_retry(0x1234_5678));
        assert!(!policy.is_blacklisted(0x1234_5678));

        // Second failure blacklists the pipeline.
        assert!(!policy.record_failure_should_retry(0x1234_5678));
        assert!(policy.is_blacklisted(0x1234_5678));
        assert!(policy.should_skip(0x1234_5678));
    }

    #[test]
    fn enforces_120s_stuck_pipeline_deadline() {
        let policy = WarmupPolicy::default();
        assert!(!policy.is_stuck(Duration::from_secs(119)));
        assert!(policy.is_stuck(Duration::from_secs(120)));
    }
}
