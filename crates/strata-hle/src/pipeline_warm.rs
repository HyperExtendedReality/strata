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
    /// SPIR-V words of its largest driver compile ([`compile_words`]).
    words: usize,
    key: Key,
    pipeline: PipelineEntry,
    formats: Vec<vk::Format>,
    /// A huge compute pipeline an earlier run bound.
    used_huge: bool,
}

enum WorkItem {
    Pipeline(Box<Job>, bool),
    Recipe(PathBuf),
}

#[derive(Default)]
struct Queue {
    /// Words of the huge jobs being made ([`HUGE_JOB_WORDS`]).
    huge_running: usize,
    jobs: VecDeque<Job>,
    recipes: VecDeque<PathBuf>,
    pending: HashSet<Key>,
    /// The huge compute pipelines an earlier run bound ([`Job::used_huge`]).
    used_huge: HashSet<Key>,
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

/// Queued jobs the render phases are held for: compute pipelines a dispatch
/// would wait for, and recipes, whose kind is not known yet. Draws are left
/// out until their pipeline is made. The huge compute ones are hundreds of
/// permutations of a few passes, hours together, and a frame runs few of
/// them: only those an earlier run bound are held for, until they are made.
/// (Run G318: seven of them, skinning among them, each made at its first
/// dispatch, stopped the intro for 143 s.)
pub(crate) fn waited_for() -> u64 {
    let queue = LIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(std::sync::Weak::upgrade);
    queue.map_or(0, |queue| {
        let q = queue.0.lock().unwrap_or_else(|e| e.into_inner());
        let held_for = |j: &&Job| matches!(j.key, Key::Compute(_)) && j.words <= HUGE_JOB_WORDS;
        let used_huge = q.used_huge.intersection(&q.pending).count();
        (q.jobs.iter().filter(held_for).count() + used_huge + q.recipes.len()) as u64
    })
}

/// Whether workers pause while the title's own thread builds a compute pipeline
/// (`STRATA_PSO_YIELD=1`; off by default). Pausing left the whole pool idle through each 20-40 s
/// compile a dispatch waited for (run G42: eight in a row); the pool keeps building.
fn yield_to_live_compiles() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_PSO_YIELD").is_ok_and(|v| v.trim() == "1"))
}

/// Precompile workers that keep taking jobs once the world runs (`STRATA_IN_WORLD_PSO_WORKERS`;
/// unset: all of them). A small cap such as `(logical / 6).clamp(1, 3)` would leave the title's
/// threads their cores; here it would slow the compiles the world still waits for.
fn in_world_cap() -> Option<usize> {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let raw = crate::envx::var("STRATA_IN_WORLD_PSO_WORKERS").ok()?;
        let raw = raw.trim();
        if raw.eq_ignore_ascii_case("capped") {
            let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
            return Some((logical / 6).clamp(1, 3));
        }
        raw.parse::<usize>().ok().map(|n| n.max(1))
    })
}

/// Maximum number of queued background PSO warm-up jobs. Every compute
/// pipeline the title creates is made here before its first dispatch: at 256
/// the rest were dropped, and with translations read from disk at creation
/// nearly all of the world's ~1,500 overflowed, so each was built at its first
/// dispatch while the frame waited (runs 213/214, 20 s apiece).
const MAX_PENDING_JOBS: usize = 4096;

/// Longest pipeline ([`compile_words`]) made ahead of its
/// first use: 16 MiB, only to refuse nonsense. At 256 Ki words this left out
/// the title's largest compute shaders, the slowest to compile, without a
/// word in the log, so the frame waited 8-120 s at the first dispatch of
/// each (runs G235 and G236).
const MAX_JOB_WORDS: usize = 4 << 20;

/// A pipeline this long takes the driver minutes and gigabytes: with several
/// under way run G236's commit rose to 41 GB before the driver crashed.
const HUGE_JOB_WORDS: usize = 256 * 1024;

/// Memory the driver takes per word of a huge program (RX 580, measured
/// alone: 877k words 2.9 GB, 569k words 1.9 GB).
const HUGE_BYTES_PER_WORD: u64 = 3400;

/// Commit huge pipelines leave free: `compilemem`'s floor and 2 GB more.
const HUGE_LEAVES_FREE: u64 = 6 << 30;

/// Physical memory they leave free: promised memory is no measure of it. With
/// 21 GB of it left four of 4 GB each started in the last 8 GB of the PC's
/// (run G351, ended at 59 s).
const HUGE_LEAVES_PHYSICAL: u64 = 3 << 30;

/// Words of huge pipelines that may start beside the `running` ones, by the
/// scarcer of promised and physical memory.
fn room_for_huge(free: Option<(u64, u64)>, running: usize) -> usize {
    let (commit, physical) = free.unzip();
    // The same reckoning, from what physical memory may still give.
    let physical = physical.map(|p| (p + HUGE_LEAVES_FREE).saturating_sub(HUGE_LEAVES_PHYSICAL));
    huge_room(commit.min(physical), running)
}

/// Words of huge pipelines that may start beside the `running` ones. As much
/// as memory has room for: a fixed budget of four left half the workers idle
/// for 20 minutes with 19 GB free (run G239, 900 of them queued). Those
/// running have taken about half of what they will.
fn huge_room(free_commit: Option<u64>, running: usize) -> usize {
    let Some(free) = free_commit else {
        return (3 * 512 * 1024usize).saturating_sub(running);
    };
    let still_to_take = running as u64 * HUGE_BYTES_PER_WORD / 2;
    (free.saturating_sub(HUGE_LEAVES_FREE + still_to_take) / HUGE_BYTES_PER_WORD) as usize
}

/// Physical memory a huge pipeline nobody waits for leaves free once the world runs: the
/// title's streaming budget shrinks below it, and meshes and textures are
/// thrown out and read again (run G318: 3.9 GB down to 2.4 GB).
const WORLD_LEAVES_FREE: u64 = 8 << 30;

/// [`huge_room`] once the world runs.
fn world_room(free_physical: Option<u64>, running: usize) -> usize {
    let still_to_take = running as u64 * HUGE_BYTES_PER_WORD / 2;
    free_physical.map_or(0, |free| {
        (free.saturating_sub(WORLD_LEAVES_FREE + still_to_take) / HUGE_BYTES_PER_WORD) as usize
    })
}

/// SPIR-V words of the largest compile `pipeline` hands the driver: its
/// stages are one, an emulated mesh PSO's expansion pass another before it.
/// (Their sum took some 1,100 ordinary mesh PSOs for huge, run G237.)
fn compile_words(pipeline: &PipelineEntry) -> usize {
    let len = |p: &Option<Vec<u32>>| p.as_ref().map_or(0, Vec::len);
    let stages = pipeline.spirv.len()
        + len(&pipeline.vertex)
        + len(&pipeline.hull)
        + len(&pipeline.domain)
        + len(&pipeline.geometry)
        + len(&pipeline.task)
        + len(&pipeline.mesh);
    pipeline.mesh_emu.as_ref().map_or(stages, |emu| {
        emu.compute
            .len()
            .max(emu.vertex.len() + pipeline.spirv.len())
    })
}

/// Which of `jobs` (`(words, a dispatch waits for it)`) a free worker takes: a
/// huge one an earlier run bound (`used_huge`, by place) first, being the longest to make,
/// then one a dispatch needs, any other next, any other huge one last. A
/// huge one only within `room` words ([`huge_room`]), or alone; in the world
/// (`spare`: [`world_room`]) one no earlier run bound only within that.
fn next_job(
    jobs: impl Iterator<Item = (usize, bool)> + Clone,
    used_huge: impl Fn(usize) -> bool,
    huge_running: usize,
    room: impl Fn() -> usize,
    spare: impl Fn() -> Option<usize>,
) -> Option<usize> {
    let small = |&(words, _): &(usize, bool)| words <= HUGE_JOB_WORDS;
    let huge = |used: bool| {
        let mut asked = jobs
            .clone()
            .enumerate()
            .filter(|(i, j)| !small(j) && used_huge(*i) == used)
            .peekable();
        asked.peek()?;
        let (room, alone) = match spare().filter(|_| !used) {
            Some(spare) => (spare.min(room()), false),
            None => (room(), huge_running == 0),
        };
        asked.find(|(_, j)| alone || j.0 <= room).map(|(i, _)| i)
    };
    huge(true)
        .or_else(|| jobs.clone().position(|j| small(&j) && j.1))
        .or_else(|| jobs.clone().position(|j| small(&j)))
        .or_else(|| huge(false))
}

/// `(huge jobs queued, all jobs queued)`, for the hold's log line.
pub(crate) fn huge_queued() -> (usize, usize) {
    let queue = LIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(std::sync::Weak::upgrade);
    queue.map_or((0, 0), |queue| {
        let q = queue.0.lock().unwrap_or_else(|e| e.into_inner());
        let huge = q.jobs.iter().filter(|j| j.words > HUGE_JOB_WORDS).count();
        (huge, q.jobs.len())
    })
}

impl Queue {
    fn next(&self) -> Option<usize> {
        next_job(
            self.jobs.iter().map(|job| {
                // Compute first: a dispatch whose pipeline is not made holds
                // the frame for it, as an emulated mesh PSO's expansion pass
                // does.
                let waited_for =
                    matches!(job.key, Key::Compute(_)) || job.pipeline.mesh_emu.is_some();
                (job.words, waited_for)
            }),
            |i| self.jobs[i].used_huge,
            self.huge_running,
            || {
                let free = strata_gpu::compilemem::system_memory_figures()
                    .map(|m| (m.free_commit, m.free_physical));
                room_for_huge(free, self.huge_running)
            },
            || {
                crate::phase_hold::in_world().then(|| {
                    let free =
                        strata_gpu::compilemem::system_memory_figures().map(|m| m.free_physical);
                    world_room(free, self.huge_running)
                })
            },
        )
    }
}

/// A huge job's words in `huge_running`, given back when dropped.
struct HugeSlot<'a>(&'a (Mutex<Queue>, Condvar), usize);

impl Drop for HugeSlot<'_> {
    fn drop(&mut self) {
        self.0
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .huge_running -= self.1;
        self.0.1.notify_all();
    }
}

/// Whether a pipeline of `words` SPIR-V words is worth making ahead.
fn worth_making_ahead(words: usize) -> bool {
    (1..=MAX_JOB_WORDS).contains(&words)
}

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
        let is_amd_windows = strata_gpu::pso_async::cap_windows_pipeline_workers(runner.vendor_id);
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
                    strata_gpu::pipeline_in_flight::builds_are(
                        strata_gpu::pipeline_in_flight::Waited::Ahead,
                    );
                    let mut boosted = false;
                    let (lock, ready) = &*worker_queue;
                    loop {
                        // Opt-in cap: past the cap, a worker takes nothing once the world runs,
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
                                            && queue.next().is_none()
                                            && queue.recipes.is_empty()
                                    },
                                )
                                .unwrap_or_else(|e| e.into_inner());
                            if queue.stop {
                                return;
                            }
                            // A recipe is a pipeline used before, mostly read
                            // back from disk: ahead of the huge ones, which
                            // kept 1,700 of them (and the title) waiting in
                            // run G240.
                            let next = queue.next().filter(|&next| {
                                let job = &queue.jobs[next];
                                job.words <= HUGE_JOB_WORDS
                                    || job.used_huge
                                    || queue.recipes.is_empty()
                            });
                            if let Some(next) = next {
                                let job = queue.jobs.remove(next).unwrap();
                                if job.words > HUGE_JOB_WORDS {
                                    queue.huge_running += job.words;
                                }
                                WorkItem::Pipeline(
                                    Box::new(job),
                                    queue.policy.serialize_rdna2_mesh_pso,
                                )
                            } else {
                                WorkItem::Recipe(queue.recipes.pop_front().unwrap())
                            }
                        };
                        // Dropped after the queue's lock below: declared first.
                        let _huge = match &work {
                            WorkItem::Pipeline(job, _) if job.words > HUGE_JOB_WORDS => {
                                Some(HugeSlot(&worker_queue, job.words))
                            }
                            _ => None,
                        };
                        let Some(runner) = runner.upgrade() else {
                            return;
                        };
                        // At normal priority while the title waits for the queue
                        // (the render-phase hold) or a dispatch waits on a compile,
                        // else below normal.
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
                        let skip = {
                            let q = lock.lock().unwrap_or_else(|e| e.into_inner());
                            q.policy.should_skip(hash)
                                || q.policy.should_skip(job.pipeline.spirv_hash)
                                || (job.pipeline.vertex_hash != 0
                                    && q.policy.should_skip(job.pipeline.vertex_hash))
                        };
                        if runner.is_device_lost() || skip {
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
                                // An emulated mesh PSO (no VK_EXT_mesh_shader): its
                                // compute expansion and the VS + PS pipeline the
                                // draw uses. Before G141 neither was made here
                                // (`mesh` and `vertex` are None), so each compute
                                // pass held the frame at its first dispatch (G140:
                                // 10-40 s apiece) and each draw was left out until
                                // its pipeline was built.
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
                                let mut state = pipeline.gfx.clone().unwrap_or_default();
                                let rect_gs = if state.is_rectlist {
                                    crate::d3d12x::rect_list_draw(
                                        &runner,
                                        &mut state,
                                        vs,
                                        pipeline.geometry.is_some(),
                                    )
                                } else {
                                    None
                                };
                                let stages = GraphicsStages::Classic {
                                    vs,
                                    hs: pipeline.hull.as_deref(),
                                    ds: pipeline.domain.as_deref(),
                                    gs: pipeline
                                        .geometry
                                        .as_deref()
                                        .or(rect_gs.as_deref().map(Vec::as_slice)),
                                    ps: &pipeline.spirv,
                                };
                                runner
                                    .precompile_graphics(stages, &job.formats, &state)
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
                            if runner.is_device_lost() {
                                q.pending.remove(&job.key);
                                continue;
                            }
                            if q.policy.record_failure_should_retry(hash) {
                                drop(q);
                                // Isolated single-pipeline retry before blacklisting.
                                if let Err(retry_err) = compile_once().or_else(|e| {
                                    if building(&e) { Ok(()) } else { Err(e) }
                                }) {
                                    let mut q2 = lock.lock().unwrap_or_else(|e| e.into_inner());
                                    if !runner.is_device_lost() {
                                        q2.policy.record_failure_should_retry(hash);
                                        crate::crash::log_line(&format!(
                                            "background pipeline retry failed (blacklisted {hash:#018x}): {retry_err}"
                                        ));
                                    }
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
        used: bool,
    ) {
        let words = compile_words(pipeline);
        if !worth_making_ahead(words) || pipeline.spirv.is_empty() {
            return;
        }
        let (lock, ready) = &*self.queue;
        let key =
            graphics_key.map_or_else(|| Key::Compute(spirv_hash(&pipeline.spirv)), Key::Graphics);
        let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
        if queue.policy.should_skip(key.hash_value())
            || queue.policy.should_skip(pipeline.spirv_hash)
            || (pipeline.vertex_hash != 0 && queue.policy.should_skip(pipeline.vertex_hash))
        {
            return;
        }
        if queue.pending.len() < MAX_PENDING_JOBS && queue.pending.insert(key) {
            ENQUEUED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let used_huge = used && words > HUGE_JOB_WORDS;
            if used_huge {
                queue.used_huge.insert(key);
            }
            queue.jobs.push_back(Job {
                words,
                key,
                pipeline: pipeline.clone(),
                formats,
                used_huge,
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
    fn huge_jobs_go_last_within_their_budget() {
        let (big, bigger) = (HUGE_JOB_WORDS + 1, 523_000);
        const GB: u64 = 1 << 30;
        let next = |jobs: &[(usize, bool)], running| {
            next_job(
                jobs.iter().copied(),
                |_| false,
                running,
                || huge_room(None, running),
                || None,
            )
        };
        let jobs = [(big, true), (10, false), (10, true)];
        assert_eq!(next(&jobs, 0), Some(2));
        assert_eq!(next(&jobs[..2], 0), Some(1));
        assert_eq!(next(&jobs[..1], 0), Some(0));
        // Three of G236's largest together, not a fourth; a smaller one that
        // still fits goes before one that does not.
        assert_eq!(next(&[(big, true)], big), Some(0));
        assert_eq!(next(&[(bigger, true)], 2 * bigger), Some(0));
        assert_eq!(next(&[(bigger, true)], 3 * bigger), None);
        assert_eq!(next(&[(bigger, true), (big, true)], 1_100_000), Some(1));
        // One past the budget still runs, alone.
        assert_eq!(next(&[(MAX_JOB_WORDS, true)], 0), Some(0));
        assert_eq!(next(&[], 0), None);
        // Run G239: four of 877k words under way and 19 GB free is room for
        // another; with 8 GB free it is not.
        let words = 877_000;
        assert!(huge_room(Some(19 * GB), 4 * words) >= words);
        assert!(huge_room(Some(8 * GB), 4 * words) < words);
        // Eight started at once from 27 GB free still leave 4 GB.
        let mut running = 0;
        while running < 8 * words && huge_room(Some(27 * GB), running) >= words {
            running += words;
        }
        assert!(27 * GB - running as u64 * HUGE_BYTES_PER_WORD >= 4 * GB);
    }

    #[test]
    fn huge_jobs_need_physical_memory_as_well() {
        const GB: u64 = 1 << 30;
        let words = 1_230_000; // 4 GB in the driver
        // Run G351: 21 GB promised, 8 GB there. One fits, a second does not.
        assert!(room_for_huge(Some((21 * GB, 8 * GB)), 0) >= words);
        assert!(room_for_huge(Some((21 * GB, 8 * GB)), words) < words);
        // Plenty of it leaves promised memory as the limit, as before.
        for commit in [8, 19, 27] {
            let free = Some((commit * GB, 30 * GB));
            assert_eq!(
                room_for_huge(free, words),
                huge_room(Some(commit * GB), words)
            );
        }
        assert_eq!(room_for_huge(Some((21 * GB, 2 * GB)), 0), 0);
        assert_eq!(room_for_huge(None, 0), huge_room(None, 0));
    }

    #[test]
    fn huge_jobs_an_earlier_run_bound_go_first() {
        let big = HUGE_JOB_WORDS + 1;
        let jobs = [(10, true), (big, true), (big, true)];
        let next = |used: usize, running, spare: Option<usize>| {
            next_job(
                jobs.iter().copied(),
                |i| i == used,
                running,
                || huge_room(None, running),
                || spare,
            )
        };
        assert_eq!(next(2, 0, None), Some(2));
        // Without room for it the others go on.
        assert_eq!(next(2, 1 << 21, None), Some(0));
        // In the world one nobody asked for needs spare memory even alone;
        // one an earlier run bound does not.
        let huge_only = |used: usize, spare| {
            next_job(
                jobs[1..].iter().copied(),
                |i| i == used,
                0,
                || huge_room(None, 0),
                || Some(spare),
            )
        };
        assert_eq!(huge_only(9, 0), None);
        assert_eq!(huge_only(9, big), Some(0));
        assert_eq!(huge_only(1, 0), Some(1));
        const GB: u64 = 1 << 30;
        assert_eq!(world_room(Some(3 * GB), 0), 0);
        assert!(world_room(Some(12 * GB), 0) > 877_000);
        assert_eq!(world_room(None, 0), 0);
    }

    #[test]
    fn the_largest_title_shaders_are_made_ahead() {
        // `e1a0ab483087b6dd`, a 41 s compile the frame waited for (G236).
        assert!(worth_making_ahead(700_000));
        assert!(!worth_making_ahead(0));
        assert!(!worth_making_ahead(MAX_JOB_WORDS + 1));
    }

    #[test]
    fn enforces_120s_stuck_pipeline_deadline() {
        let policy = WarmupPolicy::default();
        assert!(!policy.is_stuck(Duration::from_secs(119)));
        assert!(policy.is_stuck(Duration::from_secs(120)));
    }
}
