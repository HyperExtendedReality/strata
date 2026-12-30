//! Async PSO bind stall budgets, refcounted worker priority inheritance,
//! and `<= 8 KiB` fast-first SJF scheduling with async rectlist GS sibling compilation.
//!
//! Covers:
//! - 1.1 Per-frame PSO bind stall budget & backstop (`STRATA_BIND_BACKSTOP_MS`, `STRATA_FRAME_STALL_BUDGET_MS`)
//! - 1.2 Refcounted priority inheritance (`BoostToken` / `BoostGuard`) for background PSO workers
//! - 1.3 `<= 8 KiB` fast-first SJF PSO scheduling & async rectlist GS sibling compilation

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering as AtomicOrdering};
use std::time::{Duration, Instant};

/// Default per-bind backstop timeout in milliseconds (3000 ms).
pub const DEFAULT_BIND_BACKSTOP_MS: u64 = 3000;

/// Dedicated worker slots reserved for [`CompileLane::Urgent`] and
/// [`CompileLane::Ahead`] so background shader scans never stall active draws.
pub const URGENT_WORKERS: usize = 2;
/// Byte threshold above which a shader compile acquires [`HeavyCompileGate`].
pub const HEAVY_SHADER_BYTES: usize = 256 * 1024;

/// 9-lane priority scheduling for async shader/pipeline compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum CompileLane {
    Urgent = 0,
    Ahead = 1,
    Reach = 2,
    First = 3,
    Soon = 4,
    Follow = 5,
    Later = 6,
    Scan = 7,
    Specialize = 8,
}

impl CompileLane {
    pub const fn is_urgent(self) -> bool {
        matches!(self, Self::Urgent | Self::Ahead)
    }
}

/// Multi-lane priority queue with urgent-worker slot reservation.
#[derive(Debug)]
pub struct PriorityCompileQueue<T> {
    lanes: [std::collections::VecDeque<T>; 9],
    total_workers: usize,
    active_workers: usize,
}

impl<T> PriorityCompileQueue<T> {
    pub fn new(total_workers: usize) -> Self {
        Self {
            lanes: std::array::from_fn(|_| std::collections::VecDeque::new()),
            total_workers: total_workers.max(1),
            active_workers: 0,
        }
    }

    pub fn push(&mut self, lane: CompileLane, item: T) {
        self.lanes[lane as usize].push_back(item);
    }

    /// Pops the highest-priority eligible job, reserving [`URGENT_WORKERS`] slots
    /// exclusively for urgent/ahead lanes when `total_workers > URGENT_WORKERS`.
    pub fn pop_next(&mut self) -> Option<(CompileLane, T)> {
        if self.active_workers >= self.total_workers {
            return None;
        }
        let bg_cap = self.total_workers.saturating_sub(URGENT_WORKERS).max(1);
        let allow_bg = self.active_workers < bg_cap;
        let all = [
            CompileLane::Urgent,
            CompileLane::Ahead,
            CompileLane::Reach,
            CompileLane::First,
            CompileLane::Soon,
            CompileLane::Follow,
            CompileLane::Later,
            CompileLane::Scan,
            CompileLane::Specialize,
        ];
        for lane in all {
            if !lane.is_urgent() && !allow_bg {
                continue;
            }
            if let Some(item) = self.lanes[lane as usize].pop_front() {
                self.active_workers += 1;
                return Some((lane, item));
            }
        }
        None
    }

    pub fn finish_one(&mut self) {
        self.active_workers = self.active_workers.saturating_sub(1);
    }

    pub fn len(&self) -> usize {
        self.lanes.iter().map(|q| q.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Bounds concurrent heavy (>256 KiB) shader compiles to cap peak driver RAM.
#[derive(Debug)]
pub struct HeavyCompileGate {
    max_concurrent: usize,
    in_flight: AtomicUsize,
}

impl HeavyCompileGate {
    pub const fn new(max_concurrent: usize) -> Self {
        Self {
            max_concurrent: if max_concurrent == 0 {
                1
            } else {
                max_concurrent
            },
            in_flight: AtomicUsize::new(0),
        }
    }

    pub fn try_acquire(&self) -> bool {
        let mut cur = self.in_flight.load(AtomicOrdering::Acquire);
        loop {
            if cur >= self.max_concurrent {
                return false;
            }
            match self.in_flight.compare_exchange_weak(
                cur,
                cur + 1,
                AtomicOrdering::AcqRel,
                AtomicOrdering::Acquire,
            ) {
                Ok(_) => return true,
                Err(next) => cur = next,
            }
        }
    }

    pub fn release(&self) {
        self.in_flight.fetch_sub(1, AtomicOrdering::Release);
    }
}
/// Default cumulative per-frame graphics bind stall budget in milliseconds (1000 ms).
pub const DEFAULT_FRAME_STALL_BUDGET_MS: u64 = 1000;
/// Default non-screen pass PSO wait budget (`STRATA_PIPELINE_WAIT_MS`, 40 ms).
pub const DEFAULT_PIPELINE_WAIT_MS: u64 = 40;
/// Maximum parallel pipeline compiler workers on AMD Windows unless overridden.
pub const AMD_WINDOWS_MAX_PIPELINE_WORKERS: usize = 8;

/// Returns whether default pipeline-compiler worker caps apply on Windows for
/// `vendor_id` (AMD `0x1002` and NVIDIA `0x10de`).
pub fn cap_windows_pipeline_workers(vendor_id: u32) -> bool {
    cfg!(windows) && matches!(vendor_id, 0x1002 | 0x10de)
}

/// Returns the effective pipeline compiler worker count, capping AMD Windows at
/// [`AMD_WINDOWS_MAX_PIPELINE_WORKERS`] (8) unless explicitly overridden.
pub fn effective_pipeline_compiler_workers(
    requested: usize,
    explicit_override: bool,
    is_amd_windows: bool,
) -> usize {
    let base = requested.max(1);
    if is_amd_windows && !explicit_override {
        base.min(AMD_WINDOWS_MAX_PIPELINE_WORKERS)
    } else {
        base
    }
}

/// Scales warm-startup pipeline workers to logical CPUs (capped at 24) bounded by
/// available memory (`1.5 GiB` per worker + `3 GiB` headroom) and AMD Windows cap.
pub fn warm_startup_pipeline_workers(
    logical_cpus: usize,
    free_ram_bytes: u64,
    is_amd_windows: bool,
) -> usize {
    const HEADROOM: u64 = 3 * 1024 * 1024 * 1024;
    const PER_WORKER: u64 = 3 * 512 * 1024 * 1024;
    let by_ram = free_ram_bytes
        .saturating_sub(HEADROOM)
        .checked_div(PER_WORKER)
        .unwrap_or(0)
        .max(1) as usize;
    let capped = logical_cpus.clamp(1, 24).min(by_ram);
    effective_pipeline_compiler_workers(capped, false, is_amd_windows)
}

/// Returns whether a drawn PSO should remain resident under current free RAM.
#[inline]
pub const fn should_retain_drawn_pso(was_drawn: bool, free_ram_mb: u64, min_free_mb: u64) -> bool {
    was_drawn && free_ram_mb >= min_free_mb
}

/// Single-shot driver cache trim hysteresis per RAM-pressure transition:
/// fires once when `free_ram_mb` drops below `low_mb`, and will not fire again
/// until free RAM recovers above `high_mb` (avoids periodic 30 s trims).
#[derive(Debug, Clone, Copy)]
pub struct CacheTrimHysteresis {
    low_mb: u64,
    high_mb: u64,
    armed: bool,
    pub trims_triggered: u64,
}

impl CacheTrimHysteresis {
    pub const fn new(low_mb: u64, high_mb: u64) -> Self {
        let high = if high_mb > low_mb { high_mb } else { low_mb };
        Self {
            low_mb,
            high_mb: high,
            armed: true,
            trims_triggered: 0,
        }
    }

    /// Evaluates current `free_ram_mb`, returning `true` at most once per
    /// low-memory pressure episode.
    pub fn observe(&mut self, free_ram_mb: u64) -> bool {
        if self.armed && free_ram_mb < self.low_mb {
            self.armed = false;
            self.trims_triggered = self.trims_triggered.saturating_add(1);
            true
        } else {
            if !self.armed && free_ram_mb >= self.high_mb {
                self.armed = true;
            }
            false
        }
    }
}
/// Default screen-pass PSO wait budget (`STRATA_SCREEN_WAIT_MS`, 10,000 ms).
pub const DEFAULT_SCREEN_WAIT_MS: u64 = 10_000;
/// Default mesh-shader PSO bind wait budget.
pub const DEFAULT_PIPELINE_MESH_WAIT_MS: u64 = 16;
/// Default global pipeline gate upper bound in seconds (`STRATA_PIPELINE_GATE_S`, 120 s, Item 1.5).
pub const DEFAULT_PIPELINE_GATE_S: u64 = 120;
/// Default startup presentation hold timeout (`STRATA_FIRST_HOLD`, 120 s / 2 min).
pub const DEFAULT_FIRST_HOLD_SECS: u64 = 120;
/// Fast-first SJF shader byte threshold (`<= 8 KiB`).
pub const FAST_SHADER_THRESHOLD_BYTES: usize = 8 * 1024;

/// Returns the dedicated mesh-shader PSO bind wait budget.
pub fn pipeline_mesh_wait_budget() -> Duration {
    pipeline_mesh_wait_budget_from(|k| crate::envx::var(k).ok())
}

pub fn pipeline_mesh_wait_budget_from<F: Fn(&str) -> Option<String>>(get: F) -> Duration {
    let ms = get("STRATA_PIPELINE_MESH_WAIT_MS")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_PIPELINE_MESH_WAIT_MS);
    Duration::from_millis(ms)
}

/// Returns the global pipeline gate upper bound across all pipeline gates
/// (`STRATA_PIPELINE_GATE_S`, default 120 s, Item 1.5).
pub fn global_pipeline_gate_budget() -> Duration {
    global_pipeline_gate_budget_from(|k| crate::envx::var(k).ok())
}

pub fn global_pipeline_gate_budget_from<F: Fn(&str) -> Option<String>>(get: F) -> Duration {
    let secs = get("STRATA_PIPELINE_GATE_S")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_PIPELINE_GATE_S);
    Duration::from_secs(secs)
}

/// Global pipeline gate tracking cumulative wait time across normal, mesh, and screen
/// pipeline gates so no single session exceeds `STRATA_PIPELINE_GATE_S` (Item 1.5).
#[derive(Debug, Clone)]
pub struct GlobalPipelineGate {
    global_budget: Duration,
    mesh_budget: Duration,
    spent: Duration,
}

impl Default for GlobalPipelineGate {
    fn default() -> Self {
        Self::new(global_pipeline_gate_budget(), pipeline_mesh_wait_budget())
    }
}

impl GlobalPipelineGate {
    pub fn new(global_budget: Duration, mesh_budget: Duration) -> Self {
        Self {
            global_budget,
            mesh_budget,
            spent: Duration::ZERO,
        }
    }

    pub fn remaining(&self) -> Duration {
        self.global_budget.saturating_sub(self.spent)
    }

    /// Returns the effective wait budget for a mesh-shader PSO bind, clamped by the
    /// remaining global pipeline gate budget.
    pub fn effective_mesh_wait(&self) -> Duration {
        self.mesh_budget.min(self.remaining())
    }

    /// Clamps any requested gate duration (`pipeline_wait_budget`, `screen_wait_budget`, etc.)
    /// against the remaining global pipeline gate budget.
    pub fn clamp_wait(&self, requested: Duration) -> Duration {
        requested.min(self.remaining())
    }

    /// Records `elapsed` time spent waiting on a pipeline gate.
    pub fn record_wait(&mut self, elapsed: Duration) {
        self.spent = self.spent.saturating_add(elapsed);
    }

    pub fn is_exhausted(&self) -> bool {
        self.spent >= self.global_budget
    }
}

/// Returns the non-screen pass PSO wait budget (`STRATA_PIPELINE_WAIT_MS`, default 80 ms).
pub fn pipeline_wait_budget() -> Duration {
    let ms = crate::envx::var("STRATA_PIPELINE_WAIT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_PIPELINE_WAIT_MS);
    Duration::from_millis(ms)
}

/// Returns the screen-pass PSO wait budget (`STRATA_SCREEN_WAIT_MS`, default 10,000 ms).
pub fn screen_wait_budget() -> Duration {
    let ms = crate::envx::var("STRATA_SCREEN_WAIT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_SCREEN_WAIT_MS);
    Duration::from_millis(ms)
}

/// Returns the maximum duration for holding the last complete presented frame
/// while startup pipelines compile (`STRATA_FIRST_HOLD`, default 120 s; `0`,
/// `false` or `off` disables the hold).
pub fn first_hold_duration_from<F>(get: F) -> Option<Duration>
where
    F: Fn(&str) -> Option<String>,
{
    match get("STRATA_FIRST_HOLD") {
        None => Some(Duration::from_secs(DEFAULT_FIRST_HOLD_SECS)),
        Some(v) => {
            let trimmed = v.trim();
            if trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
            {
                None
            } else if let Ok(secs) = trimmed.parse::<u64>() {
                Some(Duration::from_secs(secs.min(DEFAULT_FIRST_HOLD_SECS)))
            } else {
                Some(Duration::from_secs(DEFAULT_FIRST_HOLD_SECS))
            }
        }
    }
}

/// Shape of the swapchain an image would be presented to. A held image is
/// only re-presentable to a swapchain with the same shape and generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresentTargetShape {
    pub width: u32,
    pub height: u32,
    /// Raw `VkFormat` of the swapchain images.
    pub format: i32,
    /// Incremented by the presenter on every swapchain (re)creation.
    pub generation: u64,
}

/// A fully rendered frame retained for re-presentation. The presenter owns
/// the image and must keep it alive, and synchronized for presentation,
/// while it is recorded here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeldPresentFrame {
    pub frame_id: u64,
    pub shape: PresentTargetShape,
}

/// Pipeline-compilation state the guest's current frame depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupCompileState {
    /// Every pipeline the frame needs is ready.
    Ready,
    /// At least one required pipeline is still compiling.
    Pending,
    /// A required pipeline failed to compile.
    Failed,
}

/// Decision for one presentation while startup pipelines may be compiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupPresentDecision {
    /// Present the newly rendered frame.
    PresentNew,
    /// Re-present the held frame `frame_id`; it matches the current swapchain.
    HoldPrevious(u64),
    /// Compilation is pending but no valid held frame exists (none recorded,
    /// disabled, or invalidated by a resize/recreation); present the new frame.
    NoValidHeldFrame,
    /// The bounded hold expired while compilation is still pending.
    HoldTimedOut,
    /// A required pipeline failed; the caller must report the failure rather
    /// than hide it behind an old frame.
    CompileFailed,
}

/// Generic startup presentation hold: while pipelines the current frame needs
/// are still compiling, re-present the last complete frame for a bounded time
/// instead of an incomplete one. No content or title detection is involved;
/// the caller reports only compile state and swapchain shape.
///
/// This is a policy helper, not a presenter. It does not defer guest work;
/// correct deferral of dependent work (see `lost::DeferredPersistentWorkQueue`)
/// is still required, and the hold must never be used to hide dropped draws.
/// Live-path status: no presenter calls it yet.
#[derive(Debug, Clone)]
pub struct StartupPresentHold {
    max_hold: Option<Duration>,
    hold_started: Option<Instant>,
    held: Option<HeldPresentFrame>,
    pub held_frames: u64,
    pub timeouts: u64,
}

impl Default for StartupPresentHold {
    fn default() -> Self {
        Self::new(first_hold_duration_from(|k| crate::envx::var(k).ok()))
    }
}

impl StartupPresentHold {
    pub fn new(max_hold: Option<Duration>) -> Self {
        Self {
            max_hold,
            hold_started: None,
            held: None,
            held_frames: 0,
            timeouts: 0,
        }
    }

    /// Records a frame rendered with every required pipeline, which may be
    /// re-presented later. Ends any active hold.
    pub fn record_complete_frame(&mut self, frame: HeldPresentFrame) {
        self.held = Some(frame);
        self.hold_started = None;
    }

    /// Drops the held frame, e.g. when the presenter destroys its image.
    pub fn invalidate(&mut self) {
        self.held = None;
        self.hold_started = None;
    }

    pub fn held_frame(&self) -> Option<HeldPresentFrame> {
        self.held
    }

    /// Decides what to present at `now` for a frame targeting `target`.
    pub fn decide(
        &mut self,
        compile: StartupCompileState,
        target: PresentTargetShape,
        now: Instant,
    ) -> StartupPresentDecision {
        match compile {
            StartupCompileState::Ready => {
                self.hold_started = None;
                return StartupPresentDecision::PresentNew;
            }
            StartupCompileState::Failed => {
                self.hold_started = None;
                return StartupPresentDecision::CompileFailed;
            }
            StartupCompileState::Pending => {}
        }
        let Some(limit) = self.max_hold else {
            return StartupPresentDecision::NoValidHeldFrame;
        };
        let Some(held) = self.held.filter(|held| held.shape == target) else {
            // A resized or recreated swapchain cannot present the old image.
            self.held = None;
            self.hold_started = None;
            return StartupPresentDecision::NoValidHeldFrame;
        };
        let started = *self.hold_started.get_or_insert(now);
        if now.saturating_duration_since(started) < limit {
            self.held_frames += 1;
            StartupPresentDecision::HoldPrevious(held.frame_id)
        } else {
            self.timeouts += 1;
            StartupPresentDecision::HoldTimedOut
        }
    }
}

#[cfg(test)]
mod startup_present_hold_tests {
    use super::*;

    const SHAPE: PresentTargetShape = PresentTargetShape {
        width: 1920,
        height: 1080,
        format: 44,
        generation: 1,
    };

    #[test]
    fn holds_only_a_matching_frame_for_a_bounded_time() {
        let mut hold = StartupPresentHold::new(Some(Duration::from_secs(2)));
        let t0 = Instant::now();
        assert_eq!(
            hold.decide(StartupCompileState::Pending, SHAPE, t0),
            StartupPresentDecision::NoValidHeldFrame
        );
        hold.record_complete_frame(HeldPresentFrame {
            frame_id: 7,
            shape: SHAPE,
        });
        assert_eq!(
            hold.decide(StartupCompileState::Pending, SHAPE, t0),
            StartupPresentDecision::HoldPrevious(7)
        );
        assert_eq!(
            hold.decide(
                StartupCompileState::Pending,
                SHAPE,
                t0 + Duration::from_secs(1)
            ),
            StartupPresentDecision::HoldPrevious(7)
        );
        assert_eq!(
            hold.decide(
                StartupCompileState::Pending,
                SHAPE,
                t0 + Duration::from_secs(2)
            ),
            StartupPresentDecision::HoldTimedOut
        );
        assert_eq!(hold.timeouts, 1);
        assert_eq!(
            hold.decide(
                StartupCompileState::Ready,
                SHAPE,
                t0 + Duration::from_secs(3)
            ),
            StartupPresentDecision::PresentNew
        );
    }

    #[test]
    fn resize_failure_and_disable_do_not_present_stale_frames() {
        let mut hold = StartupPresentHold::new(Some(Duration::from_secs(10)));
        let t0 = Instant::now();
        hold.record_complete_frame(HeldPresentFrame {
            frame_id: 3,
            shape: SHAPE,
        });
        let resized = PresentTargetShape {
            width: 1280,
            height: 720,
            generation: 2,
            ..SHAPE
        };
        assert_eq!(
            hold.decide(StartupCompileState::Pending, resized, t0),
            StartupPresentDecision::NoValidHeldFrame
        );
        assert_eq!(hold.held_frame(), None);
        // Recreation with an identical extent is still a different swapchain.
        hold.record_complete_frame(HeldPresentFrame {
            frame_id: 4,
            shape: SHAPE,
        });
        let recreated = PresentTargetShape {
            generation: 9,
            ..SHAPE
        };
        assert_eq!(
            hold.decide(StartupCompileState::Pending, recreated, t0),
            StartupPresentDecision::NoValidHeldFrame
        );
        hold.record_complete_frame(HeldPresentFrame {
            frame_id: 5,
            shape: SHAPE,
        });
        assert_eq!(
            hold.decide(StartupCompileState::Failed, SHAPE, t0),
            StartupPresentDecision::CompileFailed
        );
        let mut disabled =
            StartupPresentHold::new(first_hold_duration_from(|_| Some("off".into())));
        disabled.record_complete_frame(HeldPresentFrame {
            frame_id: 1,
            shape: SHAPE,
        });
        assert_eq!(
            disabled.decide(StartupCompileState::Pending, SHAPE, t0),
            StartupPresentDecision::NoValidHeldFrame
        );
    }
}

/// Returns the configured PSO bind backstop timeout (`STRATA_BIND_BACKSTOP_MS`, default 3000 ms).
pub fn bind_backstop() -> Duration {
    let ms = crate::envx::var("STRATA_BIND_BACKSTOP_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_BIND_BACKSTOP_MS);
    Duration::from_millis(ms)
}

/// Returns the configured cumulative per-frame stall budget (`STRATA_FRAME_STALL_BUDGET_MS`, default 1000 ms).
pub fn frame_stall_budget() -> Duration {
    let ms = crate::envx::var("STRATA_FRAME_STALL_BUDGET_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_FRAME_STALL_BUDGET_MS);
    Duration::from_millis(ms)
}

/// Outcome of waiting for an in-flight async PSO build at bind time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindWaitOutcome {
    /// PSO became ready within the allowed budget.
    Ready,
    /// Graphics draw was skipped because either the backstop or per-frame stall budget expired.
    SkippedGraphicsDraw,
    /// Compute dispatch waited up to the backstop (never skipped early by the graphics frame budget).
    ComputeBackstopExpired,
}

/// Returns `true` if `name_or_role` identifies a culling-chain PSO (HiZ,
/// depth-pyramid, batch-cull, occlusion/frustum/indirect cull) that MUST be
/// exempt from skip-on-miss so indirect draw counts never read stale frames
/// and flicker.
pub fn is_culling_chain_pso(name_or_role: &str) -> bool {
    let lower = name_or_role.to_ascii_lowercase();
    lower.contains("hiz")
        || lower.contains("hi_z")
        || lower.contains("hi-z")
        || lower.contains("depth_pyramid")
        || lower.contains("depthpyramid")
        || lower.contains("depth-pyramid")
        || lower.contains("batch_cull")
        || lower.contains("batchcull")
        || lower.contains("batch-cull")
        || lower.contains("cull_batch")
        || lower.contains("occlusion_cull")
        || lower.contains("frustum_cull")
        || lower.contains("indirect_cull")
}

/// Tracks cumulative per-frame graphics PSO bind wait time since the last present.
#[derive(Debug, Clone)]
pub struct BindStallBudget {
    backstop: Duration,
    frame_budget: Duration,
    non_screen_budget: Duration,
    screen_pass_budget: Duration,
    frame_stalled: Duration,
    last_frame_num: u64,
    stale_frame_resets_ignored: u64,
    graphics_skips: u64,
    compute_waits: u64,
    culling_waits: u64,
    pub startup_hold: StartupPresentHold,
}

impl Default for BindStallBudget {
    fn default() -> Self {
        Self::new(bind_backstop(), frame_stall_budget())
    }
}

impl BindStallBudget {
    pub fn new(backstop: Duration, frame_budget: Duration) -> Self {
        Self {
            backstop,
            frame_budget,
            non_screen_budget: pipeline_wait_budget(),
            screen_pass_budget: screen_wait_budget(),
            frame_stalled: Duration::ZERO,
            last_frame_num: 0,
            stale_frame_resets_ignored: 0,
            graphics_skips: 0,
            compute_waits: 0,
            culling_waits: 0,
            startup_hold: StartupPresentHold::default(),
        }
    }

    pub fn with_pass_budgets(
        backstop: Duration,
        frame_budget: Duration,
        non_screen_budget: Duration,
        screen_pass_budget: Duration,
    ) -> Self {
        Self {
            backstop,
            frame_budget,
            non_screen_budget,
            screen_pass_budget,
            frame_stalled: Duration::ZERO,
            last_frame_num: 0,
            stale_frame_resets_ignored: 0,
            graphics_skips: 0,
            compute_waits: 0,
            culling_waits: 0,
            startup_hold: StartupPresentHold::default(),
        }
    }

    /// Resets the cumulative per-frame stall budget at present boundaries.
    pub fn reset_frame(&mut self) {
        self.frame_stalled = Duration::ZERO;
    }

    /// Stale-frame-number guard: only resets the per-frame wait budget when
    /// `frame_num` strictly advances past `last_frame_num`. A stale or repeated
    /// frame number does NOT reset the wait budget.
    pub fn reset_frame_checked(&mut self, frame_num: u64) -> bool {
        if frame_num <= self.last_frame_num {
            self.stale_frame_resets_ignored += 1;
            return false;
        }
        self.last_frame_num = frame_num;
        self.frame_stalled = Duration::ZERO;
        true
    }

    pub fn stale_frame_resets_ignored(&self) -> u64 {
        self.stale_frame_resets_ignored
    }
}

// ============================================================================
// Item 1.11: Cross-Thread Shared Per-Frame Pipeline Wait Budget & Monotonic Frame Guard
// ============================================================================

/// Cross-thread shared per-frame pipeline wait budget with a guaranteed per-thread
/// minimum floor, lock-guarded begin/end timing, and monotonic frame-number guard.
#[derive(Debug)]
pub struct SharedPipelineWaitBudget {
    inner: std::sync::Mutex<SharedWaitState>,
}

#[derive(Debug)]
struct SharedWaitState {
    frame_budget: Duration,
    per_thread_floor: Duration,
    shared_spent: Duration,
    last_frame_num: u64,
    stale_resets_ignored: u64,
}

impl SharedPipelineWaitBudget {
    pub fn new(frame_budget: Duration, per_thread_floor: Duration) -> Self {
        Self {
            inner: std::sync::Mutex::new(SharedWaitState {
                frame_budget,
                per_thread_floor,
                shared_spent: Duration::ZERO,
                last_frame_num: 0,
                stale_resets_ignored: 0,
            }),
        }
    }

    /// Monotonic frame-number guard: resets the shared budget only when `frame_num`
    /// strictly advances past `last_frame_num`.
    pub fn reset_frame_monotonic(&self, frame_num: u64) -> bool {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if frame_num <= st.last_frame_num {
            st.stale_resets_ignored += 1;
            return false;
        }
        st.last_frame_num = frame_num;
        st.shared_spent = Duration::ZERO;
        true
    }

    /// Lock-guarded begin of a pipeline wait on the calling thread.
    /// Returns the allowed wait duration (at least `per_thread_floor` even when
    /// the shared frame budget is exhausted) and a start timestamp.
    pub fn begin_wait(&self, requested: Duration) -> (Duration, Instant) {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let remaining = st.frame_budget.saturating_sub(st.shared_spent);
        let allowed = requested.min(remaining.max(st.per_thread_floor));
        (allowed, Instant::now())
    }

    /// Lock-guarded end of a pipeline wait; charges `elapsed` to the shared frame budget.
    pub fn end_wait(&self, started: Instant) -> Duration {
        let elapsed = started.elapsed();
        self.charge_elapsed(elapsed);
        elapsed
    }

    /// Charges an explicit elapsed duration (useful for deterministic tests).
    pub fn charge_elapsed(&self, elapsed: Duration) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.shared_spent = st.shared_spent.saturating_add(elapsed);
    }

    pub fn stale_resets_ignored(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stale_resets_ignored
    }
}

impl BindStallBudget {
    /// Legacy accessor kept for callers on `BindStallBudget`.
    pub fn _monotonic_guard_note(&self) -> u64 {
        self.last_frame_num
    }

    /// Remaining graphics stall budget for the current frame.
    pub fn remaining_frame_budget(&self) -> Duration {
        self.frame_budget.saturating_sub(self.frame_stalled)
    }

    /// Effective wait budget for a graphics pass: 80 ms default for non-screen
    /// passes vs 10,000 ms default for screen passes.
    pub fn pass_wait_budget(&self, is_screen_pass: bool) -> Duration {
        if is_screen_pass {
            self.screen_pass_budget
        } else {
            self.non_screen_budget
        }
    }

    pub fn graphics_skips(&self) -> u64 {
        self.graphics_skips
    }

    pub fn compute_waits(&self) -> u64 {
        self.compute_waits
    }

    pub fn culling_waits(&self) -> u64 {
        self.culling_waits
    }

    /// Waits for an in-flight PSO build, exempting culling-chain PSOs
    /// (HiZ / depth-pyramid / batch-cull) from skip-on-miss and per-frame wait
    /// caps so indirect draw counts never read stale frames and flicker.
    pub fn wait_for_bind_with_role<F: FnMut() -> bool>(
        &mut self,
        is_compute: bool,
        is_screen_pass: bool,
        is_culling_chain: bool,
        mut is_ready: F,
    ) -> BindWaitOutcome {
        if !is_culling_chain {
            return self.wait_for_bind_pass(is_compute, is_screen_pass, is_ready);
        }
        if is_ready() {
            return BindWaitOutcome::Ready;
        }
        self.culling_waits += 1;
        let start = Instant::now();
        let deadline = start + self.backstop;
        while Instant::now() < deadline {
            if is_ready() {
                return BindWaitOutcome::Ready;
            }
            std::thread::yield_now();
        }
        if is_ready() {
            BindWaitOutcome::Ready
        } else {
            BindWaitOutcome::ComputeBackstopExpired
        }
    }

    /// Convenience wrapper that classifies `name_or_role` via
    /// [`is_culling_chain_pso`] before waiting.
    pub fn wait_for_bind_named<F: FnMut() -> bool>(
        &mut self,
        name_or_role: &str,
        is_compute: bool,
        is_screen_pass: bool,
        is_ready: F,
    ) -> BindWaitOutcome {
        self.wait_for_bind_with_role(
            is_compute,
            is_screen_pass,
            is_culling_chain_pso(name_or_role),
            is_ready,
        )
    }

    /// Waits for an in-flight PSO build with separate non-screen (80 ms) vs
    /// screen-pass (10,000 ms) wait budgets.
    pub fn wait_for_bind_pass<F: FnMut() -> bool>(
        &mut self,
        is_compute: bool,
        is_screen_pass: bool,
        mut is_ready: F,
    ) -> BindWaitOutcome {
        if is_ready() {
            return BindWaitOutcome::Ready;
        }
        let allowed = if is_compute {
            self.compute_waits += 1;
            self.backstop
        } else {
            let pass_cap = self.pass_wait_budget(is_screen_pass);
            let rem = if is_screen_pass {
                pass_cap
            } else {
                self.remaining_frame_budget().min(pass_cap)
            };
            if rem.is_zero() {
                self.graphics_skips += 1;
                return BindWaitOutcome::SkippedGraphicsDraw;
            }
            if is_screen_pass {
                rem
            } else {
                self.backstop.min(rem)
            }
        };
        let start = Instant::now();
        let deadline = start + allowed;
        while Instant::now() < deadline {
            if is_ready() {
                if !is_compute && !is_screen_pass {
                    self.frame_stalled = self.frame_stalled.saturating_add(start.elapsed());
                }
                return BindWaitOutcome::Ready;
            }
            std::thread::yield_now();
        }
        let elapsed = start.elapsed();
        if !is_compute && !is_screen_pass {
            self.frame_stalled = self.frame_stalled.saturating_add(elapsed);
        }
        if is_ready() {
            BindWaitOutcome::Ready
        } else if is_compute {
            BindWaitOutcome::ComputeBackstopExpired
        } else {
            self.graphics_skips += 1;
            BindWaitOutcome::SkippedGraphicsDraw
        }
    }

    /// Waits for an in-flight PSO build.
    ///
    /// - For graphics binds (`is_compute == false`), the wait is capped by
    ///   `min(backstop, remaining_frame_budget)`. If the PSO is still not ready,
    ///   returns [`BindWaitOutcome::SkippedGraphicsDraw`] so the draw can be skipped cleanly.
    /// - For compute dispatches (`is_compute == true`), the graphics frame budget is
    ///   bypassed so compute state is never corrupted; it waits up to `backstop`.
    pub fn wait_for_bind<F: FnMut() -> bool>(
        &mut self,
        is_compute: bool,
        mut is_ready: F,
    ) -> BindWaitOutcome {
        if is_ready() {
            return BindWaitOutcome::Ready;
        }
        let allowed = if is_compute {
            self.compute_waits += 1;
            self.backstop
        } else {
            let rem = self.remaining_frame_budget();
            if rem.is_zero() {
                self.graphics_skips += 1;
                return BindWaitOutcome::SkippedGraphicsDraw;
            }
            self.backstop.min(rem)
        };

        let start = Instant::now();
        let deadline = start + allowed;
        while Instant::now() < deadline {
            if is_ready() {
                if !is_compute {
                    self.frame_stalled = self.frame_stalled.saturating_add(start.elapsed());
                }
                return BindWaitOutcome::Ready;
            }
            std::thread::yield_now();
        }

        let elapsed = start.elapsed();
        if !is_compute {
            self.frame_stalled = self.frame_stalled.saturating_add(elapsed);
        }
        if is_ready() {
            BindWaitOutcome::Ready
        } else if is_compute {
            BindWaitOutcome::ComputeBackstopExpired
        } else {
            self.graphics_skips += 1;
            BindWaitOutcome::SkippedGraphicsDraw
        }
    }
}

/// Thread priority level for background PSO preload workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WorkerPriority {
    Normal = 0,
    BelowNormal = 1,
    Lowest = 2,
    Idle = 3,
}

impl WorkerPriority {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Normal,
            1 => Self::BelowNormal,
            2 => Self::Lowest,
            _ => Self::Idle,
        }
    }
}

/// Returns `true` when running under Wine/Proton where `RLIMIT_NICE` prevents re-raising priority.
pub fn is_running_under_wine() -> bool {
    static UNDER_WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *UNDER_WINE.get_or_init(|| {
        crate::envx::var_os("WINEPREFIX").is_some()
            || crate::envx::var_os("WINELOADER").is_some()
            || crate::envx::var_os("WINEFSYNC").is_some()
    })
}

/// Refcounted priority-inheritance token for a background PSO worker thread.
///
/// While one or more draw/dispatch binds hold a [`BoostGuard`], the worker is
/// boosted from its background priority (`BelowNormal`/`Lowest`/`Idle`) to `Normal`.
/// Automatically skipped under Wine.
#[derive(Debug)]
pub struct BoostToken {
    base_priority: AtomicU8,
    current_priority: AtomicU8,
    boost_count: AtomicUsize,
    skip_os_boost: bool,
}

impl BoostToken {
    pub fn new(base_priority: WorkerPriority) -> Arc<Self> {
        Self::with_wine_override(base_priority, is_running_under_wine())
    }

    pub fn with_wine_override(base_priority: WorkerPriority, under_wine: bool) -> Arc<Self> {
        Arc::new(Self {
            base_priority: AtomicU8::new(base_priority as u8),
            current_priority: AtomicU8::new(base_priority as u8),
            boost_count: AtomicUsize::new(0),
            skip_os_boost: under_wine,
        })
    }

    /// Updates the worker's unboosted base priority (e.g. `Lowest` during loading,
    /// `Idle` during live drawing).
    pub fn set_base_priority(&self, priority: WorkerPriority) {
        self.base_priority
            .store(priority as u8, AtomicOrdering::Release);
        if self.boost_count.load(AtomicOrdering::Acquire) == 0 {
            self.current_priority
                .store(priority as u8, AtomicOrdering::Release);
        }
    }

    pub fn current_priority(&self) -> WorkerPriority {
        WorkerPriority::from_u8(self.current_priority.load(AtomicOrdering::Acquire))
    }

    pub fn active_boosts(&self) -> usize {
        self.boost_count.load(AtomicOrdering::Acquire)
    }

    /// Acquires a refcounted priority boost to `Normal` for the lifetime of the returned guard.
    pub fn boost(self: &Arc<Self>) -> BoostGuard {
        let prev = self.boost_count.fetch_add(1, AtomicOrdering::AcqRel);
        if prev == 0 && !self.skip_os_boost {
            self.current_priority
                .store(WorkerPriority::Normal as u8, AtomicOrdering::Release);
        }
        BoostGuard {
            token: Arc::clone(self),
        }
    }
}

/// RAII guard that releases a refcounted priority boost on drop.
#[derive(Debug)]
pub struct BoostGuard {
    token: Arc<BoostToken>,
}

impl Drop for BoostGuard {
    fn drop(&mut self) {
        let prev = self.token.boost_count.fetch_sub(1, AtomicOrdering::AcqRel);
        if prev == 1 && !self.token.skip_os_boost {
            let base = self.token.base_priority.load(AtomicOrdering::Acquire);
            self.token
                .current_priority
                .store(base, AtomicOrdering::Release);
        }
    }
}

/// Queue tier for PSO compilation jobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsoJobTier {
    /// Actively demanded by a draw/dispatch or rectlist GS sibling.
    Demand,
    /// Speculative background preload.
    Preload,
}

/// Kind of PSO compilation job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsoJobKind {
    Base,
    Rectlist,
    RectlistGsSibling,
    Compute,
}

/// A scheduled PSO compilation job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PsoCompileJob {
    pub pso_hash: u64,
    pub shader_bytes: usize,
    pub tier: PsoJobTier,
    pub kind: PsoJobKind,
    pub sequence: u64,
}

impl PsoCompileJob {
    /// Returns `true` if this job qualifies for the `<= 8 KiB` fast-first SJF lane.
    #[inline]
    pub const fn is_fast_job(&self) -> bool {
        self.shader_bytes <= FAST_SHADER_THRESHOLD_BYTES
    }
}

impl Ord for PsoCompileJob {
    fn cmp(&self, other: &Self) -> Ordering {
        // Higher priority pops first from BinaryHeap:
        // 1. Demand before Preload
        // 2. Fast jobs (<= 8 KiB) before larger jobs
        // 3. Shortest job first (smaller shader_bytes)
        // 4. FIFO by sequence number
        let tier_rank = |t: PsoJobTier| match t {
            PsoJobTier::Demand => 1u8,
            PsoJobTier::Preload => 0u8,
        };
        tier_rank(self.tier)
            .cmp(&tier_rank(other.tier))
            .then_with(|| self.is_fast_job().cmp(&other.is_fast_job()))
            .then_with(|| other.shader_bytes.cmp(&self.shader_bytes))
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

impl PartialOrd for PsoCompileJob {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Strict demand-first, `<= 8 KiB` fast-first SJF PSO scheduler with async rectlist
/// GS sibling compilation on the Demand worker pool.
#[derive(Debug, Default)]
pub struct PsoCompileScheduler {
    queue: BinaryHeap<PsoCompileJob>,
    next_seq: u64,
}

impl PsoCompileScheduler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn enqueue(
        &mut self,
        pso_hash: u64,
        shader_bytes: usize,
        tier: PsoJobTier,
        kind: PsoJobKind,
    ) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.queue.push(PsoCompileJob {
            pso_hash,
            shader_bytes,
            tier,
            kind,
            sequence: seq,
        });
    }

    /// Schedules a rectlist PSO and automatically enqueues its rectlist GS sibling
    /// asynchronously on the `Demand` pool so first-frame draws do not stall on GS compile.
    pub fn enqueue_rectlist_with_gs_sibling(
        &mut self,
        base_pso_hash: u64,
        gs_sibling_hash: u64,
        base_shader_bytes: usize,
        gs_sibling_bytes: usize,
        base_tier: PsoJobTier,
    ) {
        self.enqueue(
            base_pso_hash,
            base_shader_bytes,
            base_tier,
            PsoJobKind::Rectlist,
        );
        self.enqueue(
            gs_sibling_hash,
            gs_sibling_bytes,
            PsoJobTier::Demand,
            PsoJobKind::RectlistGsSibling,
        );
    }

    pub fn pop_next(&mut self) -> Option<PsoCompileJob> {
        self.queue.pop()
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_stall_budget_skips_graphics_but_waits_for_compute() {
        let mut budget = BindStallBudget::new(Duration::from_millis(5), Duration::from_millis(2));
        assert_eq!(
            budget.wait_for_bind(false, || false),
            BindWaitOutcome::SkippedGraphicsDraw
        );
        assert_eq!(budget.graphics_skips(), 1);
        // Frame budget is now exhausted; immediate skip on next graphics bind.
        assert_eq!(
            budget.wait_for_bind(false, || false),
            BindWaitOutcome::SkippedGraphicsDraw
        );
        assert_eq!(budget.graphics_skips(), 2);

        // Compute dispatch bypasses the exhausted graphics frame budget and succeeds when ready.
        let mut polls = 0u32;
        let outcome = budget.wait_for_bind(true, || {
            polls += 1;
            polls >= 2
        });
        assert_eq!(outcome, BindWaitOutcome::Ready);
        assert_eq!(budget.compute_waits(), 1);

        budget.reset_frame();
        assert_eq!(budget.remaining_frame_budget(), Duration::from_millis(2));
    }

    #[test]
    fn boost_token_refcounts_priority_and_skips_under_wine() {
        let tok = BoostToken::with_wine_override(WorkerPriority::Idle, false);
        assert_eq!(tok.current_priority(), WorkerPriority::Idle);
        {
            let _g1 = tok.boost();
            assert_eq!(tok.current_priority(), WorkerPriority::Normal);
            assert_eq!(tok.active_boosts(), 1);
            {
                let _g2 = tok.boost();
                assert_eq!(tok.active_boosts(), 2);
                assert_eq!(tok.current_priority(), WorkerPriority::Normal);
            }
            assert_eq!(tok.active_boosts(), 1);
            assert_eq!(tok.current_priority(), WorkerPriority::Normal);
        }
        assert_eq!(tok.active_boosts(), 0);
        assert_eq!(tok.current_priority(), WorkerPriority::Idle);

        // Under Wine, priority is never raised.
        let wine_tok = BoostToken::with_wine_override(WorkerPriority::Lowest, true);
        let _wg = wine_tok.boost();
        assert_eq!(wine_tok.current_priority(), WorkerPriority::Lowest);
    }

    #[test]
    fn sjf_scheduler_prioritizes_demand_fast_jobs_and_rectlist_gs_siblings() {
        let mut sched = PsoCompileScheduler::new();
        sched.enqueue(0x1, 32 * 1024, PsoJobTier::Preload, PsoJobKind::Base);
        sched.enqueue(0x2, 4 * 1024, PsoJobTier::Preload, PsoJobKind::Base);
        sched.enqueue(0x3, 24 * 1024, PsoJobTier::Demand, PsoJobKind::Base);
        sched.enqueue_rectlist_with_gs_sibling(0x4, 0x5, 6 * 1024, 2 * 1024, PsoJobTier::Demand);

        // Demand fast jobs first (2 KiB GS sibling, then 6 KiB rectlist), then Demand 24 KiB,
        // then Preload 4 KiB, then Preload 32 KiB.
        let order: Vec<u64> = std::iter::from_fn(|| sched.pop_next().map(|j| j.pso_hash)).collect();
        assert_eq!(order, vec![0x5, 0x4, 0x3, 0x2, 0x1]);
    }

    #[test]
    fn culling_chain_psos_are_exempt_from_skip_on_miss() {
        assert!(is_culling_chain_pso("HiZ_BuildMip"));
        assert!(is_culling_chain_pso("depth_pyramid_downsample"));
        assert!(is_culling_chain_pso("batch_cull_indirect"));
        assert!(!is_culling_chain_pso("gbuffer_foliage_ps"));

        let mut budget = BindStallBudget::new(Duration::from_millis(10), Duration::from_millis(1));
        // Exhaust the graphics frame budget first.
        assert_eq!(
            budget.wait_for_bind(false, || false),
            BindWaitOutcome::SkippedGraphicsDraw
        );
        assert!(budget.remaining_frame_budget().is_zero());

        // Culling-chain PSO (even if marked non-compute) is NOT skipped; it waits until ready.
        let mut polls = 0u32;
        let outcome = budget.wait_for_bind_named("HiZ_DepthPyramid", false, false, || {
            polls += 1;
            polls >= 3
        });
        assert_eq!(outcome, BindWaitOutcome::Ready);
        assert_eq!(budget.culling_waits(), 1);
        assert_eq!(budget.graphics_skips(), 1);
    }

    #[test]
    fn warm_startup_pipeline_workers_respects_ram_and_amd_cap() {
        assert_eq!(
            warm_startup_pipeline_workers(16, 32 * 1024 * 1024 * 1024, true),
            AMD_WINDOWS_MAX_PIPELINE_WORKERS
        );
        assert_eq!(
            warm_startup_pipeline_workers(16, 3 * 1024 * 1024 * 1024, false),
            1
        );
        assert_eq!(
            warm_startup_pipeline_workers(64, 128 * 1024 * 1024 * 1024, false),
            24
        );
    }

    #[test]
    fn cap_windows_pipeline_workers_matches_amd_and_nvidia_only() {
        assert_eq!(cap_windows_pipeline_workers(0x1002), cfg!(windows));
        assert_eq!(cap_windows_pipeline_workers(0x10de), cfg!(windows));
        assert!(!cap_windows_pipeline_workers(0x8086));
    }

    #[test]
    fn cache_trim_hysteresis_fires_once_per_pressure_episode() {
        let mut h = CacheTrimHysteresis::new(2048, 3072);
        assert!(!h.observe(4096));
        assert!(h.observe(1800));
        assert!(!h.observe(1500));
        assert!(!h.observe(2500));
        assert!(!h.observe(3200));
        assert!(h.observe(1900));
        assert_eq!(h.trims_triggered, 2);
        assert!(should_retain_drawn_pso(true, 4096, 2048));
        assert!(!should_retain_drawn_pso(false, 4096, 2048));
        assert!(!should_retain_drawn_pso(true, 1024, 2048));
    }

    #[test]
    fn priority_compile_queue_reserves_urgent_slots_and_heavy_gate_caps() {
        let mut q = PriorityCompileQueue::new(4);
        q.push(CompileLane::Scan, "scan1");
        q.push(CompileLane::Scan, "scan2");
        q.push(CompileLane::Scan, "scan3");
        // With 4 total workers and URGENT_WORKERS=2, bg cap is 2.
        assert_eq!(q.pop_next(), Some((CompileLane::Scan, "scan1")));
        assert_eq!(q.pop_next(), Some((CompileLane::Scan, "scan2")));
        assert_eq!(q.pop_next(), None);

        // Urgent work still runs in the reserved slots.
        q.push(CompileLane::Urgent, "urgent1");
        assert_eq!(q.pop_next(), Some((CompileLane::Urgent, "urgent1")));
        q.finish_one();
        q.finish_one();
        assert_eq!(q.pop_next(), Some((CompileLane::Scan, "scan3")));

        let gate = HeavyCompileGate::new(2);
        assert!(gate.try_acquire());
        assert!(gate.try_acquire());
        assert!(!gate.try_acquire());
        gate.release();
        assert!(gate.try_acquire());
    }
}
