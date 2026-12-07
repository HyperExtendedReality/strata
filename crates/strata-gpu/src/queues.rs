//! Multi-queue `VK_KHR_timeline_semaphore` scheduler across Graphics,
//! Async Compute, and dedicated Transfer/Copy queues.
//!
//! Enables overlapping PCIe buffer/texture uploads on a Transfer queue with
//! Graphics and Async Compute execution without CPU stalls.

use ash::vk;

/// Logical hardware queue role in Strata's multi-queue engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueueKind {
    Graphics = 0,
    AsyncCompute = 1,
    TransferCopy = 2,
}

impl QueueKind {
    pub const COUNT: usize = 3;

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }
}

/// Monotonic timeline point on a specific hardware queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TimelinePoint {
    pub queue: QueueKind,
    pub value: u64,
    pub stage_mask: vk::PipelineStageFlags2,
}

/// Planned queue submission with explicit timeline semaphore waits and signal.
#[derive(Debug, Clone)]
pub struct QueueSubmitPlan {
    pub queue: QueueKind,
    pub waits: Vec<TimelinePoint>,
    pub signal: TimelinePoint,
}

/// Completion of individually fenced uploads can be observed out of order,
/// including uploads performed on different Vulkan queue families.
#[derive(Debug, Default)]
pub(crate) struct UploadRetirement {
    submitted: u64,
    retired: u64,
    finished: std::collections::BTreeSet<u64>,
}

impl UploadRetirement {
    pub fn submitted(&mut self) -> u64 {
        self.submitted += 1;
        self.submitted
    }

    pub fn finish(&mut self, ticket: u64) {
        if ticket <= self.retired {
            return;
        }
        self.finished.insert(ticket);
        while self.finished.remove(&(self.retired + 1)) {
            self.retired += 1;
        }
    }

    pub fn retired(&self) -> u64 {
        self.retired
    }
}

/// Cross-queue wait reason indices for telemetry and ordering diagnostics.
pub const WHY_TITLE: usize = 0;
pub const WHY_SHARED: usize = 1;
pub const WHY_SEND: usize = 2;
pub const WHY_UNTOLD: usize = 3;
pub const WHY_SETUP: usize = 4;
pub const WHY_FETCH: usize = 5;
pub const WHY_COUNT: usize = 6;

/// Explicit reason why a submission inserted a cross-queue timeline semaphore wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum WaitReason {
    /// Guest/title explicit dependency (e.g. graphics-dependent compute list).
    Title = WHY_TITLE,
    /// Shared resource RAW / WAR / WAW hazard across queues.
    Shared = WHY_SHARED,
    /// Transfer/upload queue completion before consumer reads uploaded data.
    Send = WHY_SEND,
    /// Ordering guard against async compute shaders dynamically indexing bindless
    /// descriptors before graphics/copy layout transitions or destructive writes.
    Untold = WHY_UNTOLD,
    /// Resource setup / sparse-bind / initial transition prerequisite.
    Setup = WHY_SETUP,
    /// Readback / fetch synchronization before host or copy reads GPU output.
    Fetch = WHY_FETCH,
}

impl WaitReason {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Title => "title",
            Self::Shared => "shared",
            Self::Send => "send",
            Self::Untold => "untold",
            Self::Setup => "setup",
            Self::Fetch => "fetch",
        }
    }
}

/// Per-reason counter table for cross-queue waits.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WaitReasonCounts {
    counts: [u64; WHY_COUNT],
}

impl WaitReasonCounts {
    #[inline]
    pub fn record(&mut self, reason: WaitReason) {
        let idx = reason.index();
        self.counts[idx] = self.counts[idx].saturating_add(1);
    }

    #[inline]
    pub fn get(&self, reason: WaitReason) -> u64 {
        self.counts[reason.index()]
    }

    pub fn total(&self) -> u64 {
        self.counts.iter().copied().fold(0u64, u64::saturating_add)
    }

    pub fn format_summary(&self) -> String {
        format!(
            "waits[title={} shared={} send={} untold={} setup={} fetch={}]",
            self.counts[WHY_TITLE],
            self.counts[WHY_SHARED],
            self.counts[WHY_SEND],
            self.counts[WHY_UNTOLD],
            self.counts[WHY_SETUP],
            self.counts[WHY_FETCH],
        )
    }
}

/// Returns `true` when `STRATA_ONE_QUEUE=1` is set to bisect multi-queue bugs
/// by routing all work onto the single Graphics queue.
pub fn one_queue_mode_from_env() -> bool {
    one_queue_mode_from(|k| crate::envx::var(k).ok())
}

pub fn one_queue_mode_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    matches!(
        get("STRATA_ONE_QUEUE")
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

/// Tracks per-queue `VK_KHR_timeline_semaphore` counters and cross-queue edges.
#[derive(Debug)]
pub struct TimelineScheduler {
    next_value: [u64; QueueKind::COUNT],
    completed_value: [u64; QueueKind::COUNT],
    pending_waits: [Vec<TimelinePoint>; QueueKind::COUNT],
    wait_reasons: WaitReasonCounts,
    /// When `true` (`STRATA_ONE_QUEUE=1`), collapses all submissions onto `Graphics`.
    pub one_queue_mode: bool,
    /// Two-queue async compute planner & engine split (`two_queues`).
    pub two_queue_planner: crate::two_queues::TwoQueuePlanner,
}

impl Default for TimelineScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl TimelineScheduler {
    pub fn new() -> Self {
        Self {
            next_value: [0; QueueKind::COUNT],
            completed_value: [0; QueueKind::COUNT],
            pending_waits: std::array::from_fn(|_| Vec::new()),
            wait_reasons: WaitReasonCounts::default(),
            one_queue_mode: one_queue_mode_from_env(),
            two_queue_planner: crate::two_queues::TwoQueuePlanner::default(),
        }
    }

    /// Enables or disables single-queue bisection mode explicitly (for tests or runtime).
    pub fn set_one_queue_mode(&mut self, enabled: bool) {
        self.one_queue_mode = enabled;
        if enabled {
            self.two_queue_planner.mode = crate::two_queues::AsyncQueueMode::Disabled;
        }
    }

    /// Resolves the actual hardware queue for `requested`, collapsing onto
    /// `QueueKind::Graphics` when `one_queue_mode` (`STRATA_ONE_QUEUE=1`) is active.
    #[inline]
    pub fn effective_queue(&self, requested: QueueKind) -> QueueKind {
        if self.one_queue_mode {
            QueueKind::Graphics
        } else {
            requested
        }
    }

    /// Snapshot of cross-queue wait counts grouped by [`WaitReason`].
    pub fn wait_reason_counts(&self) -> WaitReasonCounts {
        self.wait_reasons
    }

    /// Plan a batch of passes across Graphics + Async Compute queues using
    /// `TwoQueuePlanner`.
    pub fn plan_two_queues(
        &mut self,
        passes: &[crate::two_queues::PlannedPass],
    ) -> crate::two_queues::TwoQueuePlan {
        self.two_queue_planner.plan(passes)
    }

    /// Last submitted timeline value on `queue`.
    pub fn submitted(&self, queue: QueueKind) -> u64 {
        self.next_value[queue.index()]
    }

    /// Last known GPU-completed timeline value on `queue`.
    pub fn completed(&self, queue: QueueKind) -> u64 {
        self.completed_value[queue.index()]
    }

    /// Update observed GPU completion for `queue` (e.g. from `vkGetSemaphoreCounterValue`).
    pub fn observe_completed(&mut self, queue: QueueKind, value: u64) {
        let slot = &mut self.completed_value[queue.index()];
        if value > *slot {
            *slot = value;
        }
    }

    /// Record that the next submission on `consumer` must wait for `producer_point`.
    /// Merge waits on the same producer. A completed signal still needs a
    /// semaphore wait to make its writes visible to the consumer.
    pub fn add_wait(&mut self, consumer: QueueKind, point: TimelinePoint) {
        if point.value == 0 {
            return;
        }
        let consumer = self.effective_queue(consumer);
        let producer = self.effective_queue(point.queue);
        if consumer == producer && self.one_queue_mode {
            return;
        }
        let waits = &mut self.pending_waits[consumer.index()];
        if let Some(existing) = waits.iter_mut().find(|w| w.queue == point.queue) {
            if point.value > existing.value {
                existing.value = point.value;
            }
            existing.stage_mask |= point.stage_mask;
        } else {
            waits.push(point);
        }
    }

    /// Record a cross-queue wait attributed to an explicit [`WaitReason`].
    pub fn add_wait_with_reason(
        &mut self,
        consumer: QueueKind,
        point: TimelinePoint,
        reason: WaitReason,
    ) {
        if point.value == 0 {
            return;
        }
        let consumer_eff = self.effective_queue(consumer);
        let producer_eff = self.effective_queue(point.queue);
        if consumer_eff == producer_eff && self.one_queue_mode {
            return;
        }
        self.wait_reasons.record(reason);
        self.add_wait(consumer, point);
    }

    /// `WHY_UNTOLD` ordering guard: before `consumer` (`Graphics` or `TransferCopy`)
    /// performs a layout transition, destructive write, or readback on a resource
    /// that async compute shaders may dynamically index via bindless descriptors,
    /// wait for all currently in-flight `AsyncCompute` work to land.
    pub fn guard_untold_read(
        &mut self,
        consumer: QueueKind,
        stage_mask: vk::PipelineStageFlags2,
        reason: WaitReason,
    ) -> Option<TimelinePoint> {
        if self.one_queue_mode || consumer == QueueKind::AsyncCompute {
            return None;
        }
        if self.is_queue_empty(QueueKind::AsyncCompute) {
            return None;
        }
        let ac_val = self.submitted(QueueKind::AsyncCompute);
        if ac_val == 0 {
            return None;
        }
        let point = TimelinePoint {
            queue: QueueKind::AsyncCompute,
            value: ac_val,
            stage_mask,
        };
        self.add_wait_with_reason(consumer, point, reason);
        Some(point)
    }

    /// Plan a submission on `queue`, advancing its timeline counter and draining pending waits.
    pub fn plan_submit(
        &mut self,
        queue: QueueKind,
        signal_stage: vk::PipelineStageFlags2,
    ) -> QueueSubmitPlan {
        let queue = self.effective_queue(queue);
        let idx = queue.index();
        self.next_value[idx] += 1;
        let signal = TimelinePoint {
            queue,
            value: self.next_value[idx],
            stage_mask: signal_stage,
        };
        let waits = std::mem::take(&mut self.pending_waits[idx]);
        QueueSubmitPlan {
            queue,
            waits,
            signal,
        }
    }

    /// Empty-queue landing guard: returns `true` if `queue` has no in-flight
    /// work so relay landing waits can return immediately without blocking.
    pub fn is_queue_empty(&self, queue: QueueKind) -> bool {
        let idx = queue.index();
        self.next_value[idx] <= self.completed_value[idx]
    }
}

/// Per-resource cross-queue last-access state for RAW / WAR / WAW hazard tracking.
#[derive(Debug, Default, Clone)]
pub struct ResourceQueueState {
    pub last_write: Option<TimelinePoint>,
    pub last_reads: [Option<TimelinePoint>; QueueKind::COUNT],
}

/// True async compute queue scheduler (`VK_QUEUE_COMPUTE_BIT` alongside
/// graphics) enforcing upload ordering, `ASYNC_READS_AS_IS` shared-read layout
/// preservation, deduplicated cross-queue waits, per-resource RAW/WAR/WAW
/// hazard tracking, retirement, and known-TDR override warnings.
#[derive(Debug, Default)]
pub struct AsyncComputeScheduler {
    pub scheduler: TimelineScheduler,
    pub async_reads_as_is: bool,
    pub shared_submission_counter: u64,
    resource_hazards: std::collections::HashMap<u64, ResourceQueueState>,
    in_flight_retirements: std::collections::VecDeque<(u64, Vec<u64>)>,
}

impl AsyncComputeScheduler {
    pub fn new() -> Self {
        let async_reads_as_is =
            crate::envx::var_os("STRATA_ASYNC_READS_AS_IS").is_none_or(|v| v != "0");
        Self {
            scheduler: TimelineScheduler::new(),
            async_reads_as_is,
            shared_submission_counter: 0,
            resource_hazards: std::collections::HashMap::new(),
            in_flight_retirements: std::collections::VecDeque::new(),
        }
    }

    /// Record a resource access on `queue` (`is_write == true` for write, `false` for read)
    /// and enqueue any required cross-queue timeline waits (RAW, WAR, WAW) on `queue`.
    pub fn track_resource_hazard(
        &mut self,
        resource_va: u64,
        queue: QueueKind,
        is_write: bool,
        stage_mask: vk::PipelineStageFlags2,
    ) {
        let state = self.resource_hazards.entry(resource_va).or_default();
        if let Some(writer) = state.last_write {
            if writer.queue != queue {
                // RAW (if read) or WAW (if write) across queues.
                self.scheduler.add_wait_with_reason(
                    queue,
                    TimelinePoint {
                        queue: writer.queue,
                        value: writer.value,
                        stage_mask,
                    },
                    WaitReason::Shared,
                );
            }
        }
        if is_write {
            // WAR across any other queue that read this resource.
            for reader in state.last_reads.iter().flatten() {
                if reader.queue != queue {
                    self.scheduler.add_wait_with_reason(
                        queue,
                        TimelinePoint {
                            queue: reader.queue,
                            value: reader.value,
                            stage_mask,
                        },
                        WaitReason::Shared,
                    );
                }
            }
        }
    }

    /// Commit resource access ownership at `point` after planning a submission.
    pub fn commit_resource_access(
        &mut self,
        resource_va: u64,
        is_write: bool,
        point: TimelinePoint,
    ) {
        let state = self.resource_hazards.entry(resource_va).or_default();
        if is_write {
            state.last_write = Some(point);
            state.last_reads = [None; QueueKind::COUNT];
        } else {
            state.last_reads[point.queue.index()] = Some(point);
        }
    }

    /// Plans a compute submission with explicit `(resource_va, is_write)` hazard tracking
    /// and registers the resources for retirement when the async compute timeline completes.
    pub fn submit_compute_with_hazards(
        &mut self,
        accesses: &[(u64, bool)],
        wait_upload: bool,
    ) -> QueueSubmitPlan {
        for &(va, is_write) in accesses {
            self.track_resource_hazard(
                va,
                QueueKind::AsyncCompute,
                is_write,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
            );
        }
        let plan = self.submit_compute(wait_upload);
        let mut touched = Vec::with_capacity(accesses.len());
        for &(va, is_write) in accesses {
            self.commit_resource_access(va, is_write, plan.signal);
            touched.push(va);
        }
        self.in_flight_retirements
            .push_back((plan.signal.value, touched));
        plan
    }

    /// Plans a Graphics submission with symmetric per-resource RAW/WAR/WAW hazard
    /// tracking against AsyncCompute and TransferCopy queues.
    pub fn submit_graphics_with_hazards(&mut self, accesses: &[(u64, bool)]) -> QueueSubmitPlan {
        for &(va, is_write) in accesses {
            self.track_resource_hazard(
                va,
                QueueKind::Graphics,
                is_write,
                vk::PipelineStageFlags2::ALL_GRAPHICS,
            );
        }
        let plan = self
            .scheduler
            .plan_submit(QueueKind::Graphics, vk::PipelineStageFlags2::ALL_GRAPHICS);
        for &(va, is_write) in accesses {
            self.commit_resource_access(va, is_write, plan.signal);
        }
        plan
    }

    /// Observe GPU completion on `queue` and retire completed async compute submissions
    /// and stale hazard entries. Returns the number of retired submissions.
    pub fn retire_completed(&mut self, queue: QueueKind, completed_value: u64) -> usize {
        self.scheduler.observe_completed(queue, completed_value);
        let mut retired = 0usize;
        if queue == QueueKind::AsyncCompute {
            while let Some((val, _)) = self.in_flight_retirements.front() {
                if *val <= completed_value {
                    self.in_flight_retirements.pop_front();
                    retired += 1;
                } else {
                    break;
                }
            }
        }
        let completed = [
            self.scheduler.completed(QueueKind::Graphics),
            self.scheduler.completed(QueueKind::AsyncCompute),
            self.scheduler.completed(QueueKind::TransferCopy),
        ];
        self.resource_hazards.retain(|_, state| {
            if let Some(w) = state.last_write {
                if w.value <= completed[w.queue.index()] {
                    state.last_write = None;
                }
            }
            for slot in &mut state.last_reads {
                if let Some(r) = *slot {
                    if r.value <= completed[r.queue.index()] {
                        *slot = None;
                    }
                }
            }
            state.last_write.is_some() || state.last_reads.iter().any(Option::is_some)
        });
        retired
    }

    /// Number of in-flight async compute submissions awaiting GPU retirement.
    pub fn pending_retirements(&self) -> usize {
        self.in_flight_retirements.len()
    }

    /// Plans a compute submission, ensuring card buffer uploads on `TransferCopy`
    /// complete first and deduplicating cross-queue waits.
    pub fn submit_compute(&mut self, wait_upload: bool) -> QueueSubmitPlan {
        self.shared_submission_counter += 1;
        if wait_upload {
            let v = self.scheduler.submitted(QueueKind::TransferCopy);
            if v > 0 {
                self.scheduler.add_wait_with_reason(
                    QueueKind::AsyncCompute,
                    TimelinePoint {
                        queue: QueueKind::TransferCopy,
                        value: v,
                        stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    },
                    WaitReason::Send,
                );
            }
        }
        self.scheduler.plan_submit(
            QueueKind::AsyncCompute,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
        )
    }

    /// Submits a console compute list with split direct/compute prelude handoffs
    /// and per-resource dependency tracking.
    pub fn submit_console_compute_list(
        &mut self,
        graphics_dependent: bool,
        wait_upload: bool,
    ) -> QueueSubmitPlan {
        if graphics_dependent {
            let g = self.scheduler.submitted(QueueKind::Graphics);
            if g > 0 {
                self.scheduler.add_wait_with_reason(
                    QueueKind::AsyncCompute,
                    TimelinePoint {
                        queue: QueueKind::Graphics,
                        value: g,
                        stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    },
                    WaitReason::Title,
                );
            }
        }
        self.submit_compute(wait_upload)
    }

    /// Guards a Graphics or TransferCopy layout transition or readback against
    /// in-flight async compute shaders that may dynamically index bindless descriptors
    /// (`WHY_UNTOLD` for transitions, `WHY_FETCH` for readbacks).
    pub fn guard_graphics_or_copy_against_async_compute(
        &mut self,
        consumer: QueueKind,
        is_readback: bool,
    ) -> Option<TimelinePoint> {
        let (stage, reason) = if is_readback {
            (vk::PipelineStageFlags2::ALL_TRANSFER, WaitReason::Fetch)
        } else {
            (vk::PipelineStageFlags2::ALL_COMMANDS, WaitReason::Untold)
        };
        self.scheduler.guard_untold_read(consumer, stage, reason)
    }

    /// Logs a warning when an override re-enables a known-TDR compute shader.
    pub fn warn_if_known_tdr_override(shader_hash: u64, known_tdr_hashes: &[u64]) -> bool {
        if known_tdr_hashes.contains(&shader_hash) {
            eprintln!(
                "[strata-gpu] WARNING: override re-enabled known-TDR compute shader 0x{shader_hash:016x}"
            );
            return true;
        }
        false
    }
}

impl TimelineScheduler {
    /// Convert a [`QueueSubmitPlan`] into Vulkan `SemaphoreSubmitInfo` wait/signal descriptors.
    pub fn build_semaphore_infos(
        plan: &QueueSubmitPlan,
        semaphores: &[vk::Semaphore; QueueKind::COUNT],
    ) -> (
        Vec<vk::SemaphoreSubmitInfo<'static>>,
        vk::SemaphoreSubmitInfo<'static>,
    ) {
        let waits = plan
            .waits
            .iter()
            .map(|w| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(semaphores[w.queue.index()])
                    .value(w.value)
                    .stage_mask(w.stage_mask)
            })
            .collect();
        let signal = vk::SemaphoreSubmitInfo::default()
            .semaphore(semaphores[plan.signal.queue.index()])
            .value(plan.signal.value)
            .stage_mask(plan.signal.stage_mask);
        (waits, signal)
    }

    /// Enforces cross-queue drawing-state and depth-twin handoff rules by
    /// inserting a timeline wait on `consumer` for `producer`'s `signal_value`.
    pub fn record_handoff(&mut self, handoff: CrossQueueHandoff) {
        if handoff.producer == handoff.consumer || handoff.signal_value == 0 {
            return;
        }
        let stage_mask = if handoff.is_depth_twin {
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::COMPUTE_SHADER
        } else {
            vk::PipelineStageFlags2::ALL_COMMANDS
        };
        self.add_wait(
            handoff.consumer,
            TimelinePoint {
                queue: handoff.producer,
                value: handoff.signal_value,
                stage_mask,
            },
        );
    }
}

/// Cross-queue resource handoff descriptor (graphics ↔ async-compute / copy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrossQueueHandoff {
    pub resource_va: u64,
    pub producer: QueueKind,
    pub consumer: QueueKind,
    pub is_depth_twin: bool,
    pub signal_value: u64,
}

/// Action emitted by [`DepthStencilShadowSync`] when a depth/stencil resource
/// is aliased as a compute/graphics UAV shadow texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowSyncAction {
    /// No copy needed; shadow texture is already up to date.
    UpToDate,
    /// Copy depth/stencil attachment into its shadow texture before UAV access,
    /// accompanied by a cross-queue depth-twin handoff.
    CopyDepthToShadow {
        depth_va: u64,
        shadow_va: u64,
        handoff: CrossQueueHandoff,
    },
    /// Write back or invalidate the depth/stencil attachment after a UAV write
    /// to the shadow texture.
    WritebackShadowToDepth {
        shadow_va: u64,
        depth_va: u64,
        handoff: CrossQueueHandoff,
    },
}

#[derive(Debug, Clone, Copy)]
struct DepthShadowEntry {
    shadow_va: u64,
    depth_dirty: bool,
    shadow_dirty: bool,
    last_depth_signal: u64,
    last_uav_signal: u64,
    uav_queue: QueueKind,
}

/// Tracks depth/stencil attachments aliased as UAV shadow textures and plans
/// exact copy/writeback + `CrossQueueHandoff { is_depth_twin: true }` syncs.
#[derive(Debug, Default)]
pub struct DepthStencilShadowSync {
    entries: std::collections::HashMap<u64, DepthShadowEntry>,
}

impl DepthStencilShadowSync {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a depth/stencil VA and its shadow-texture UAV VA.
    pub fn register(&mut self, depth_va: u64, shadow_va: u64) {
        self.entries.insert(
            depth_va,
            DepthShadowEntry {
                shadow_va,
                depth_dirty: false,
                shadow_dirty: false,
                last_depth_signal: 0,
                last_uav_signal: 0,
                uav_queue: QueueKind::AsyncCompute,
            },
        );
    }

    /// Record a graphics depth/stencil write at `graphics_signal`.
    pub fn mark_depth_written(&mut self, depth_va: u64, graphics_signal: u64) {
        if let Some(e) = self.entries.get_mut(&depth_va) {
            e.depth_dirty = true;
            e.last_depth_signal = graphics_signal;
        }
    }

    /// Prepare for a UAV read/write on `consumer_queue` against the shadow texture.
    pub fn sync_before_uav(
        &mut self,
        depth_va: u64,
        consumer_queue: QueueKind,
        uav_is_write: bool,
        uav_signal: u64,
    ) -> ShadowSyncAction {
        let Some(e) = self.entries.get_mut(&depth_va) else {
            return ShadowSyncAction::UpToDate;
        };
        let action = if e.depth_dirty {
            e.depth_dirty = false;
            ShadowSyncAction::CopyDepthToShadow {
                depth_va,
                shadow_va: e.shadow_va,
                handoff: CrossQueueHandoff {
                    resource_va: depth_va,
                    producer: QueueKind::Graphics,
                    consumer: consumer_queue,
                    signal_value: e.last_depth_signal,
                    is_depth_twin: true,
                },
            }
        } else {
            ShadowSyncAction::UpToDate
        };
        if uav_is_write {
            e.shadow_dirty = true;
            e.last_uav_signal = uav_signal;
            e.uav_queue = consumer_queue;
        }
        action
    }

    /// Prepare for subsequent graphics depth/stencil use after a UAV shadow write.
    pub fn sync_before_depth(&mut self, depth_va: u64) -> ShadowSyncAction {
        let Some(e) = self.entries.get_mut(&depth_va) else {
            return ShadowSyncAction::UpToDate;
        };
        if e.shadow_dirty {
            e.shadow_dirty = false;
            ShadowSyncAction::WritebackShadowToDepth {
                shadow_va: e.shadow_va,
                depth_va,
                handoff: CrossQueueHandoff {
                    resource_va: depth_va,
                    producer: e.uav_queue,
                    consumer: QueueKind::Graphics,
                    signal_value: e.last_uav_signal,
                    is_depth_twin: true,
                },
            }
        } else {
            ShadowSyncAction::UpToDate
        }
    }

    pub fn unregister(&mut self, depth_va: u64) -> bool {
        self.entries.remove(&depth_va).is_some()
    }
}

/// Dedicated background retire thread (`bury`) that offloads retired GPU
/// object/heap drops from the submission thread.
pub struct RetireQueue {
    tx: Option<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send>>>,
    retired: std::sync::Arc<std::sync::atomic::AtomicU64>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Default for RetireQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl RetireQueue {
    pub fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send>>();
        let retired = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let retired_bg = std::sync::Arc::clone(&retired);
        let worker = std::thread::Builder::new()
            .name("strata-bury".into())
            .spawn(move || {
                crate::async_submit::apply_primary_ccd_affinity();
                while let Ok(job) = rx.recv() {
                    job();
                    retired_bg.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            })
            .ok();
        Self {
            tx: Some(tx),
            retired,
            worker,
        }
    }

    /// Enqueues a GPU object drop/cleanup job onto the background retire thread.
    pub fn retire(&self, job: impl FnOnce() + Send + 'static) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Box::new(job));
        } else {
            job();
            self.retired
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    pub fn retired_count(&self) -> u64 {
        self.retired.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for RetireQueue {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Configurable CPU-ahead-of-GPU frame pacer (`STRATA_FRAMES_AHEAD`, default 2,
/// clamped `1..=4`) plus empty-queue landing guard counter.
#[derive(Debug)]
pub struct FramesAheadPacer {
    max_frames_ahead: u64,
    submitted_frame: u64,
    completed_frame: u64,
    empty_landing_misses: u64,
}

impl Default for FramesAheadPacer {
    fn default() -> Self {
        Self::from_env()
    }
}

impl FramesAheadPacer {
    pub fn new(max_frames_ahead: u64) -> Self {
        Self {
            max_frames_ahead: max_frames_ahead.clamp(1, 4),
            submitted_frame: 0,
            completed_frame: 0,
            empty_landing_misses: 0,
        }
    }

    pub fn from_env() -> Self {
        let n = crate::envx::var("STRATA_FRAMES_AHEAD")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(2);
        Self::new(n)
    }

    pub fn max_frames_ahead(&self) -> u64 {
        self.max_frames_ahead
    }

    pub fn on_submit(&mut self) -> u64 {
        self.submitted_frame += 1;
        self.submitted_frame
    }

    pub fn on_complete(&mut self, frame: u64) {
        self.completed_frame = self.completed_frame.max(frame);
    }

    pub fn can_submit_without_wait(&self) -> bool {
        self.submitted_frame.saturating_sub(self.completed_frame) < self.max_frames_ahead
    }

    /// Empty-queue landing guard: counts when the in-flight queue is empty
    /// while a waited fence is unmet, preventing indefinite relay hangs.
    pub fn record_empty_landing_miss(&mut self) {
        self.empty_landing_misses += 1;
    }

    pub fn empty_landing_misses(&self) -> u64 {
        self.empty_landing_misses
    }
}

/// Queue lease pool (up to 16 queues/family, sharing least-loaded queues instead of failing OOM, Item 15).
#[derive(Debug, Default)]
pub struct QueueLeasePool {
    loads: Vec<u32>,
}

impl QueueLeasePool {
    pub fn new(queue_count: usize) -> Self {
        Self {
            loads: vec![0; queue_count.clamp(1, 16)],
        }
    }

    pub fn lease_least_loaded(&mut self) -> usize {
        let (idx, _) = self
            .loads
            .iter()
            .enumerate()
            .min_by_key(|&(_, &load)| load)
            .unwrap();
        self.loads[idx] += 1;
        idx
    }

    pub fn release(&mut self, idx: usize) {
        if let Some(load) = self.loads.get_mut(idx) {
            *load = load.saturating_sub(1);
        }
    }
}

/// CPU-side `Wait`-before-`Signal` batch ordering queue (Item 15).
#[derive(Debug, Default)]
pub struct WaitBeforeSignalQueue {
    pending_waits: Vec<(u64, u64)>,
    pending_signals: Vec<(u64, u64)>,
}

impl WaitBeforeSignalQueue {
    pub fn push_wait(&mut self, fence_id: u64, value: u64) {
        self.pending_waits.push((fence_id, value));
    }

    pub fn push_signal(&mut self, fence_id: u64, value: u64) {
        self.pending_signals.push((fence_id, value));
    }

    /// Drains waits strictly before signals so layout tracking stays ordered.
    pub fn drain_ordered(&mut self) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
        (
            std::mem::take(&mut self.pending_waits),
            std::mem::take(&mut self.pending_signals),
        )
    }
}

/// Cross-queue upload fetch hazard guard + RDNA 1 SDMA fallback toggle (Item 26).
#[derive(Debug, Default)]
pub struct FetchGuard {
    in_flight_ranges: Vec<(u64, u64, u64)>, // (start, end, fence)
    pub rdna1_sdma_fallback_to_compute: bool,
}

impl FetchGuard {
    pub fn record_upload(&mut self, start: u64, len: u64, fence: u64) {
        self.in_flight_ranges
            .push((start, start.saturating_add(len), fence));
    }

    pub fn required_fence_for_read(&self, start: u64, len: u64) -> Option<u64> {
        let end = start.saturating_add(len);
        self.in_flight_ranges
            .iter()
            .filter(|&&(s, e, _)| s < end && start < e)
            .map(|&(_, _, f)| f)
            .max()
    }

    pub fn retire(&mut self, completed_fence: u64) {
        self.in_flight_ranges
            .retain(|&(_, _, f)| f > completed_fence);
    }
}

/// Live A/B toggle for Async Compute queue (`STRATA_ASYNC_COMPUTE`, Item 26).
pub fn async_compute_enabled() -> bool {
    !crate::envx::var("STRATA_ASYNC_COMPUTE").is_ok_and(|v| v == "0")
}

/// Submission join cap (`STRATA_JOIN_CAP`, default 4 so fences aren't delayed, Item 27).
pub fn submission_join_cap() -> usize {
    crate::envx::var("STRATA_JOIN_CAP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(4)
}

/// Early guest-fence relay signaling (`STRATA_RELAY_EACH`, Item 27).
pub fn relay_each_enabled() -> bool {
    !crate::envx::var("STRATA_RELAY_EACH").is_ok_and(|v| v == "0")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn semaphore_handoffs_preserve_raw_war_and_waw_byte_results() {
        use crate::{runner::ComputeRunner, uma::UmaManager};

        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("Vulkan unavailable: skipped");
            return;
        };
        let mut uma = UmaManager::new();
        let Ok(allocation) = uma.xmem_alloc_identity(&runner, 0, 4096) else {
            eprintln!("Coherent host import unavailable: skipped");
            return;
        };
        let (va, host) = (allocation.console_va, allocation.cpu_ptr().unwrap());
        let (buffer, _, _) = uma.buffer_at(va).unwrap();
        let expected = [0xa5a5_a5a5u32, 0x1234_5678, 0xa5a5_a5a5];

        let run = |(family, other_queue): (u32, vk::Queue)| unsafe {
            let dev = &runner.device;
            let families = [runner.queue_family, family, runner.queue_family];
            let queues = [runner.queue, other_queue, runner.queue];
            let pools = families.map(|family| {
                dev.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                    None,
                )
                .unwrap()
            });
            let cmds = pools.map(|pool| {
                let cmd = dev
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )
                    .unwrap()[0];
                dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                    .unwrap();
                cmd
            });
            dev.cmd_fill_buffer(cmds[0], buffer, 0, 4, 0x1234_5678);
            dev.cmd_copy_buffer(
                cmds[1],
                buffer,
                buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 4,
                    size: 4,
                }],
            );
            dev.cmd_fill_buffer(cmds[1], buffer, 8, 4, 0x8765_4321);
            dev.cmd_fill_buffer(cmds[2], buffer, 0, 4, expected[0]);
            dev.cmd_fill_buffer(cmds[2], buffer, 8, 4, expected[2]);
            let host_read = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            dev.cmd_pipeline_barrier2(
                cmds[2],
                &vk::DependencyInfo::default().memory_barriers(&host_read),
            );
            for cmd in cmds {
                dev.end_command_buffer(cmd).unwrap();
            }
            let semaphores = [(); 2].map(|()| {
                dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                    .unwrap()
            });
            let fence = dev
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            {
                let _guard = runner.queue_lock.lock().unwrap();
                for (i, queue) in queues.into_iter().enumerate() {
                    let waits = if i == 0 {
                        &[][..]
                    } else {
                        &semaphores[i - 1..i]
                    };
                    let signals = if i == 2 {
                        &[][..]
                    } else {
                        &semaphores[i..i + 1]
                    };
                    let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
                    let submit = [vk::SubmitInfo::default()
                        .wait_semaphores(waits)
                        .wait_dst_stage_mask(&stages[..waits.len()])
                        .command_buffers(&cmds[i..i + 1])
                        .signal_semaphores(signals)];
                    dev.queue_submit(
                        queue,
                        &submit,
                        if i == 2 { fence } else { vk::Fence::null() },
                    )
                    .unwrap();
                }
                runner.wait_submitted_fence(runner.queue, fence).unwrap();
            }
            let result = host.cast::<[u32; 3]>().read();
            dev.destroy_fence(fence, None);
            for semaphore in semaphores {
                dev.destroy_semaphore(semaphore, None);
            }
            for pool in pools {
                dev.destroy_command_pool(pool, None);
            }
            result
        };
        let reference = run((runner.queue_family, runner.queue));
        assert_eq!(reference, expected);
        if let Some(dedicated) = runner.async_compute_queue {
            assert_eq!(run(dedicated), reference);
        } else {
            eprintln!("Dedicated compute family unavailable: shared-queue result verified");
        }
        uma.destroy_all(&runner);
    }

    #[test]
    fn retire_queue_runs_off_thread_and_frames_ahead_pacer_gates() {
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let q = RetireQueue::new();
            let f = std::sync::Arc::clone(&flag);
            q.retire(move || f.store(true, std::sync::atomic::Ordering::Release));
        }
        assert!(flag.load(std::sync::atomic::Ordering::Acquire));

        let mut pacer = FramesAheadPacer::new(2);
        assert!(pacer.can_submit_without_wait());
        pacer.on_submit();
        assert!(pacer.can_submit_without_wait());
        pacer.on_submit();
        assert!(!pacer.can_submit_without_wait());
        pacer.on_complete(1);
        assert!(pacer.can_submit_without_wait());
        pacer.record_empty_landing_miss();
        assert_eq!(pacer.empty_landing_misses(), 1);
    }

    #[test]
    fn schedules_cross_queue_transfer_and_preserves_completed_memory_dependency() {
        let mut sched = TimelineScheduler::new();
        let upload1 = sched.plan_submit(QueueKind::TransferCopy, vk::PipelineStageFlags2::COPY);
        let upload2 = sched.plan_submit(QueueKind::TransferCopy, vk::PipelineStageFlags2::COPY);
        // Queue both waits on Graphics; scheduler should keep only the dominating value (2)
        sched.add_wait(QueueKind::Graphics, upload1.signal);
        sched.add_wait(QueueKind::Graphics, upload2.signal);
        let gfx = sched.plan_submit(QueueKind::Graphics, vk::PipelineStageFlags2::ALL_GRAPHICS);
        assert_eq!(gfx.waits.len(), 1);
        assert_eq!(gfx.waits[0].queue, QueueKind::TransferCopy);
        assert_eq!(gfx.waits[0].value, 2);
        assert_eq!(gfx.signal.value, 1);

        // A completed producer still needs a device-side memory dependency.
        sched.observe_completed(QueueKind::TransferCopy, 2);
        sched.add_wait(QueueKind::AsyncCompute, upload2.signal);
        let cmp = sched.plan_submit(
            QueueKind::AsyncCompute,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
        );
        assert_eq!(cmp.waits, vec![upload2.signal]);
    }

    #[test]
    fn async_compute_cross_queue_hazards_and_retirement() {
        let mut ac = AsyncComputeScheduler::new();
        let gfx = ac
            .scheduler
            .plan_submit(QueueKind::Graphics, vk::PipelineStageFlags2::ALL_GRAPHICS);
        ac.commit_resource_access(0x4000, true, gfx.signal);

        // Async compute reading 0x4000 must wait on Graphics write (RAW).
        let c1 = ac.submit_compute_with_hazards(&[(0x4000, false)], false);
        assert_eq!(c1.waits.len(), 1);
        assert_eq!(c1.waits[0].queue, QueueKind::Graphics);
        assert_eq!(c1.waits[0].value, gfx.signal.value);
        assert_eq!(ac.pending_retirements(), 1);

        // Graphics writing 0x4000 must wait on AsyncCompute read (WAR).
        ac.track_resource_hazard(
            0x4000,
            QueueKind::Graphics,
            true,
            vk::PipelineStageFlags2::ALL_GRAPHICS,
        );
        let gfx2 = ac
            .scheduler
            .plan_submit(QueueKind::Graphics, vk::PipelineStageFlags2::ALL_GRAPHICS);
        assert_eq!(gfx2.waits.len(), 1);
        assert_eq!(gfx2.waits[0].queue, QueueKind::AsyncCompute);
        assert_eq!(gfx2.waits[0].value, c1.signal.value);

        // Retire async compute submission once GPU completes it.
        assert_eq!(
            ac.retire_completed(QueueKind::AsyncCompute, c1.signal.value),
            1
        );
        assert_eq!(ac.pending_retirements(), 0);
    }

    #[test]
    fn depth_stencil_uav_shadow_sync_and_symmetric_graphics_hazards() {
        let mut ac = AsyncComputeScheduler::new();
        let mut shadow = DepthStencilShadowSync::new();
        let depth_va = 0xD000_0000;
        let shadow_va = 0xD100_0000;
        shadow.register(depth_va, shadow_va);

        // Graphics writes depth buffer.
        let g1 = ac.submit_graphics_with_hazards(&[(depth_va, true)]);
        shadow.mark_depth_written(depth_va, g1.signal.value);

        // Async compute wants to write to depth UAV shadow texture.
        let c1 = ac.submit_compute_with_hazards(&[(depth_va, true)], false);
        assert_eq!(c1.waits.len(), 1);
        assert_eq!(c1.waits[0].queue, QueueKind::Graphics);
        let action =
            shadow.sync_before_uav(depth_va, QueueKind::AsyncCompute, true, c1.signal.value);
        match action {
            ShadowSyncAction::CopyDepthToShadow { handoff, .. } => {
                assert!(handoff.is_depth_twin);
                assert_eq!(handoff.producer, QueueKind::Graphics);
                assert_eq!(handoff.consumer, QueueKind::AsyncCompute);
                assert_eq!(handoff.signal_value, g1.signal.value);
            }
            other => panic!("expected CopyDepthToShadow, got {other:?}"),
        }

        // Subsequent graphics depth use requires writeback from shadow texture.
        let back = shadow.sync_before_depth(depth_va);
        match back {
            ShadowSyncAction::WritebackShadowToDepth { handoff, .. } => {
                assert!(handoff.is_depth_twin);
                assert_eq!(handoff.producer, QueueKind::AsyncCompute);
                assert_eq!(handoff.consumer, QueueKind::Graphics);
                assert_eq!(handoff.signal_value, c1.signal.value);
            }
            other => panic!("expected WritebackShadowToDepth, got {other:?}"),
        }
        assert_eq!(
            shadow.sync_before_depth(depth_va),
            ShadowSyncAction::UpToDate
        );
    }

    #[test]
    fn fetch_guard_prevents_overlapping_copy_readback_and_gfx_uav_write() {
        let mut fg = CrossQueueFetchGuard::new();
        let buf_va = 0x8000_0000;

        // Graphics writes buffer at timeline 5.
        let w1 = fg.begin_write(buf_va, 4096, QueueKind::Graphics, 5);
        assert!(w1.is_empty());

        // Copy queue wants to fetch/readback overlapping range -> must wait for Graphics@5.
        let r1 = fg.begin_fetch(buf_va + 1024, 1024, QueueKind::TransferCopy, 1);
        assert_eq!(r1.len(), 1);
        assert_eq!(r1[0].queue, QueueKind::Graphics);
        assert_eq!(r1[0].value, 5);

        // Graphics now wants to UAV-write again -> must wait for TransferCopy@1 (WAR).
        let w2 = fg.begin_write(buf_va, 4096, QueueKind::Graphics, 6);
        assert_eq!(w2.len(), 1);
        assert_eq!(w2[0].queue, QueueKind::TransferCopy);
        assert_eq!(w2[0].value, 1);

        // Once TransferCopy completes 1 and Graphics completes 6, retiring clears old entries.
        fg.retire(QueueKind::TransferCopy, 1);
        fg.retire(QueueKind::Graphics, 6);
        assert_eq!(fg.active_ranges(), 0);
    }
}

// ============================================================================
// G1: Cross-Queue Fetch/Write Hazard Guard (`fetchguard`)
// ============================================================================

/// Active per-range cross-queue access entry tracked by [`CrossQueueFetchGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchGuardEntry {
    pub start_va: u64,
    pub end_va: u64,
    pub queue: QueueKind,
    pub timeline_value: u64,
    pub is_write: bool,
}

impl FetchGuardEntry {
    #[inline]
    fn overlaps(&self, start: u64, end: u64) -> bool {
        self.start_va < end && start < self.end_va
    }
}

/// Per-buffer cross-queue writer/fetcher hazard guard (`fetchguard`).
///
/// Tracks active GPU UAV/buffer writes on graphics/compute queues and copy-queue
/// readbacks/fetches so overlapping cross-queue accesses emit explicit timeline
/// waits, preventing RDNA2 TDR/device-resets.
#[derive(Debug, Default)]
pub struct CrossQueueFetchGuard {
    entries: Vec<FetchGuardEntry>,
}

impl CrossQueueFetchGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a write on `queue` at `timeline_value` for `[va, va + len)`.
    /// Returns deduplicated cross-queue [`TimelinePoint`] waits required before
    /// this write may execute (WAW against other writers, WAR against other fetchers).
    pub fn begin_write(
        &mut self,
        va: u64,
        len: u64,
        queue: QueueKind,
        timeline_value: u64,
    ) -> Vec<TimelinePoint> {
        if len == 0 {
            return Vec::new();
        }
        let end = va.saturating_add(len);
        let waits = self.collect_cross_queue_waits(va, end, queue, true);
        self.entries.push(FetchGuardEntry {
            start_va: va,
            end_va: end,
            queue,
            timeline_value,
            is_write: true,
        });
        waits
    }

    /// Record a readback/fetch on `queue` at `timeline_value` for `[va, va + len)`.
    /// Returns deduplicated cross-queue [`TimelinePoint`] waits required before
    /// this fetch may execute (RAW against writers on other queues).
    pub fn begin_fetch(
        &mut self,
        va: u64,
        len: u64,
        queue: QueueKind,
        timeline_value: u64,
    ) -> Vec<TimelinePoint> {
        if len == 0 {
            return Vec::new();
        }
        let end = va.saturating_add(len);
        let waits = self.collect_cross_queue_waits(va, end, queue, false);
        self.entries.push(FetchGuardEntry {
            start_va: va,
            end_va: end,
            queue,
            timeline_value,
            is_write: false,
        });
        waits
    }

    /// Retire all tracked entries on `queue` whose timeline value `<= completed_value`.
    pub fn retire(&mut self, queue: QueueKind, completed_value: u64) {
        self.entries
            .retain(|e| !(e.queue == queue && e.timeline_value <= completed_value));
    }

    pub fn active_ranges(&self) -> usize {
        self.entries.len()
    }

    fn collect_cross_queue_waits(
        &self,
        start: u64,
        end: u64,
        consumer: QueueKind,
        consumer_is_write: bool,
    ) -> Vec<TimelinePoint> {
        let mut max_per_queue: [u64; QueueKind::COUNT] = [0; QueueKind::COUNT];
        for e in &self.entries {
            if e.queue == consumer || !e.overlaps(start, end) {
                continue;
            }
            // Write conflicts with both writes (WAW) and fetches (WAR);
            // Fetch conflicts only with writes (RAW).
            if consumer_is_write || e.is_write {
                let slot = &mut max_per_queue[e.queue.index()];
                if e.timeline_value > *slot {
                    *slot = e.timeline_value;
                }
            }
        }
        let stage = if consumer == QueueKind::TransferCopy {
            vk::PipelineStageFlags2::ALL_TRANSFER
        } else {
            vk::PipelineStageFlags2::ALL_COMMANDS
        };
        let mut waits = Vec::new();
        for (idx, &val) in max_per_queue.iter().enumerate() {
            if val > 0 {
                let queue = match idx {
                    0 => QueueKind::Graphics,
                    1 => QueueKind::AsyncCompute,
                    _ => QueueKind::TransferCopy,
                };
                waits.push(TimelinePoint {
                    queue,
                    value: val,
                    stage_mask: stage,
                });
            }
        }
        waits
    }
}

#[cfg(test)]
mod wait_reason_and_ordering_tests {
    use super::*;

    #[test]
    fn wait_reason_accounting_and_untold_read_ordering_guard() {
        let mut ac = AsyncComputeScheduler::new();
        ac.scheduler.set_one_queue_mode(false);

        // 1. Transfer upload -> AsyncCompute wait_upload records WHY_SEND.
        let _up = ac.scheduler.plan_submit(
            QueueKind::TransferCopy,
            vk::PipelineStageFlags2::ALL_TRANSFER,
        );
        let ac_plan1 = ac.submit_compute(true);
        assert_eq!(ac_plan1.queue, QueueKind::AsyncCompute);
        assert_eq!(ac_plan1.waits.len(), 1);
        assert_eq!(ac_plan1.waits[0].queue, QueueKind::TransferCopy);
        assert_eq!(ac.scheduler.wait_reason_counts().get(WaitReason::Send), 1);

        // 2. Graphics layout transition while AsyncCompute is still in-flight triggers WHY_UNTOLD.
        let untold = ac.guard_graphics_or_copy_against_async_compute(QueueKind::Graphics, false);
        assert!(untold.is_some());
        assert_eq!(untold.unwrap().queue, QueueKind::AsyncCompute);
        assert_eq!(untold.unwrap().value, ac_plan1.signal.value);
        assert_eq!(ac.scheduler.wait_reason_counts().get(WaitReason::Untold), 1);

        // Graphics submission drains the WHY_UNTOLD wait so it cannot race with async compute.
        let gfx_plan = ac
            .scheduler
            .plan_submit(QueueKind::Graphics, vk::PipelineStageFlags2::ALL_GRAPHICS);
        assert_eq!(gfx_plan.waits.len(), 1);
        assert_eq!(gfx_plan.waits[0].queue, QueueKind::AsyncCompute);
        assert_eq!(gfx_plan.waits[0].value, ac_plan1.signal.value);

        // 3. Graphics-dependent compute list records WHY_TITLE.
        let ac_plan2 = ac.submit_console_compute_list(true, false);
        assert_eq!(ac.scheduler.wait_reason_counts().get(WaitReason::Title), 1);
        assert_eq!(ac_plan2.waits.len(), 1);
        assert_eq!(ac_plan2.waits[0].queue, QueueKind::Graphics);

        // 4. Readback while AsyncCompute is in-flight records WHY_FETCH.
        let fetch = ac.guard_graphics_or_copy_against_async_compute(QueueKind::TransferCopy, true);
        assert!(fetch.is_some());
        assert_eq!(ac.scheduler.wait_reason_counts().get(WaitReason::Fetch), 1);

        // 5. Once AsyncCompute completes, WHY_UNTOLD guard is a no-op.
        ac.retire_completed(QueueKind::AsyncCompute, ac_plan2.signal.value);
        assert!(
            ac.guard_graphics_or_copy_against_async_compute(QueueKind::Graphics, false)
                .is_none()
        );

        let summary = ac.scheduler.wait_reason_counts().format_summary();
        assert!(summary.contains("title=1"));
        assert!(summary.contains("send=1"));
        assert!(summary.contains("untold=1"));
        assert!(summary.contains("fetch=1"));
    }

    #[test]
    fn one_queue_bisection_routes_all_work_to_graphics_without_cross_queue_waits() {
        assert!(one_queue_mode_from(|k| {
            (k == "STRATA_ONE_QUEUE").then(|| "1".into())
        }));
        assert!(!one_queue_mode_from(|_| None));

        let mut sched = TimelineScheduler::new();
        sched.set_one_queue_mode(true);
        let p1 = sched.plan_submit(
            QueueKind::AsyncCompute,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
        );
        assert_eq!(p1.queue, QueueKind::Graphics);
        let p2 = sched.plan_submit(
            QueueKind::TransferCopy,
            vk::PipelineStageFlags2::ALL_TRANSFER,
        );
        assert_eq!(p2.queue, QueueKind::Graphics);
        assert!(
            sched
                .guard_untold_read(
                    QueueKind::Graphics,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    WaitReason::Untold,
                )
                .is_none()
        );
        assert_eq!(sched.wait_reason_counts().total(), 0);
    }
}
