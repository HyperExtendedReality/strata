//! Lost-work pipeline-miss tracker (`STRATA_LOST_WORK=1`).
//!
//! Tracks per-pipeline/target/viewport draws and dispatches that were dropped
//! because their host pipeline was not yet compiled, separates character-bake
//! passes from general compute dispatches, and reports pipelines that fail to
//! recover within a configurable timeout (default 10 s).

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Default non-recovery alert threshold (10 seconds).
pub const DEFAULT_NON_RECOVERY_SECS: u64 = 10;

/// Upper bound on distinct miss sites tracked at once.
pub const MAX_TRACKED_SITES: usize = 4096;

/// High-level classification of dropped GPU work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkKind {
    /// Graphics draw call (has render-target and viewport context).
    Draw,
    /// Character-bake compute or geometry pass (e.g. skinning / face / cloth bake).
    CharacterBake,
    /// General compute dispatch.
    Dispatch,
}

/// Identifying key for a missed pipeline site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LostWorkKey {
    pub pipeline_hash: u64,
    pub target_va: u64,
    pub viewport_w: u16,
    pub viewport_h: u16,
    pub kind: WorkKind,
}

/// Per-site miss and recovery accounting.
#[derive(Debug, Clone)]
pub struct LostWorkEntry {
    pub key: LostWorkKey,
    pub miss_count: u64,
    pub first_miss: Instant,
    pub last_miss: Instant,
    pub recovered_at: Option<Instant>,
    pub non_recovery_logged: bool,
}

/// Summary report emitted for non-recovering or high-impact missed pipelines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LostWorkReport {
    pub key: LostWorkKey,
    pub miss_count: u64,
    pub elapsed_ms: u64,
    pub recovered: bool,
}

/// Tracks missed pipelines and detects non-recovery after `non_recovery_threshold`.
#[derive(Debug)]
pub struct LostWorkTracker {
    enabled: bool,
    non_recovery_threshold: Duration,
    entries: HashMap<LostWorkKey, LostWorkEntry>,
    total_draw_misses: u64,
    total_bake_misses: u64,
    total_dispatch_misses: u64,
}

impl Default for LostWorkTracker {
    fn default() -> Self {
        Self::new(
            Self::env_enabled(),
            Duration::from_secs(DEFAULT_NON_RECOVERY_SECS),
        )
    }
}

impl LostWorkTracker {
    pub fn env_enabled() -> bool {
        crate::envx::var("STRATA_LOST_WORK")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    }

    pub fn new(enabled: bool, non_recovery_threshold: Duration) -> Self {
        Self {
            enabled,
            non_recovery_threshold,
            entries: HashMap::new(),
            total_draw_misses: 0,
            total_bake_misses: 0,
            total_dispatch_misses: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Record a dropped draw/bake/dispatch at `now`.
    pub fn record_miss(&mut self, key: LostWorkKey, now: Instant) {
        if !self.enabled {
            return;
        }
        match key.kind {
            WorkKind::Draw => self.total_draw_misses = self.total_draw_misses.saturating_add(1),
            WorkKind::CharacterBake => {
                self.total_bake_misses = self.total_bake_misses.saturating_add(1)
            }
            WorkKind::Dispatch => {
                self.total_dispatch_misses = self.total_dispatch_misses.saturating_add(1)
            }
        }
        if !self.entries.contains_key(&key) && self.entries.len() >= MAX_TRACKED_SITES {
            // Bounded: evict the least-recently-missed recovered site, else the
            // least-recently-missed overall, so churn never grows memory.
            let victim = self
                .entries
                .values()
                .min_by_key(|e| (e.recovered_at.is_none(), e.last_miss))
                .map(|e| e.key);
            if let Some(v) = victim {
                self.entries.remove(&v);
            }
        }
        self.entries
            .entry(key)
            .and_modify(|e| {
                e.miss_count = e.miss_count.saturating_add(1);
                e.last_miss = now.max(e.last_miss);
                if e.recovered_at.take().is_some() {
                    // Missing again after recovery is a regression: re-arm the
                    // non-recovery clock instead of staying silently "recovered".
                    e.first_miss = now;
                    e.non_recovery_logged = false;
                }
            })
            .or_insert_with(|| LostWorkEntry {
                key,
                miss_count: 1,
                first_miss: now,
                last_miss: now,
                recovered_at: None,
                non_recovery_logged: false,
            });
    }

    /// Mark all sites referencing `pipeline_hash` as recovered at `now`.
    pub fn record_recovery(&mut self, pipeline_hash: u64, now: Instant) -> usize {
        if !self.enabled {
            return 0;
        }
        let mut count = 0usize;
        for entry in self.entries.values_mut() {
            if entry.key.pipeline_hash == pipeline_hash && entry.recovered_at.is_none() {
                entry.recovered_at = Some(now);
                count += 1;
            }
        }
        count
    }

    /// Poll for pipelines that have remained unrecovered for at least
    /// `non_recovery_threshold` and have not yet been reported.
    pub fn poll_non_recoveries(&mut self, now: Instant) -> Vec<LostWorkReport> {
        if !self.enabled {
            return Vec::new();
        }
        let mut alerts = Vec::new();
        for entry in self.entries.values_mut() {
            if entry.recovered_at.is_none() && !entry.non_recovery_logged {
                let elapsed = now.saturating_duration_since(entry.first_miss);
                if elapsed >= self.non_recovery_threshold {
                    entry.non_recovery_logged = true;
                    alerts.push(LostWorkReport {
                        key: entry.key,
                        miss_count: entry.miss_count,
                        elapsed_ms: elapsed.as_millis() as u64,
                        recovered: false,
                    });
                }
            }
        }
        alerts.sort_by(|a, b| b.miss_count.cmp(&a.miss_count));
        alerts
    }

    /// Format a single-line summary of totals separated by work kind.
    pub fn format_summary(&self) -> String {
        format!(
            "lost-work: draws={} char_bakes={} dispatches={} sites={}",
            self.total_draw_misses,
            self.total_bake_misses,
            self.total_dispatch_misses,
            self.entries.len()
        )
    }

    pub fn totals(&self) -> (u64, u64, u64) {
        (
            self.total_draw_misses,
            self.total_bake_misses,
            self.total_dispatch_misses,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_character_bake_from_dispatch_and_alerts_after_10s() {
        let mut tracker = LostWorkTracker::new(true, Duration::from_secs(10));
        let t0 = Instant::now();
        let bake_key = LostWorkKey {
            pipeline_hash: 0xABCD,
            target_va: 0x1000_0000,
            viewport_w: 1024,
            viewport_h: 1024,
            kind: WorkKind::CharacterBake,
        };
        let disp_key = LostWorkKey {
            pipeline_hash: 0x1234,
            target_va: 0,
            viewport_w: 0,
            viewport_h: 0,
            kind: WorkKind::Dispatch,
        };

        tracker.record_miss(bake_key, t0);
        tracker.record_miss(bake_key, t0 + Duration::from_secs(1));
        tracker.record_miss(disp_key, t0);

        assert_eq!(tracker.totals(), (0, 2, 1));
        assert!(
            tracker
                .poll_non_recoveries(t0 + Duration::from_secs(5))
                .is_empty()
        );

        // Recover dispatch before 10s; bake stays unrecovered.
        assert_eq!(
            tracker.record_recovery(0x1234, t0 + Duration::from_secs(6)),
            1
        );

        let alerts = tracker.poll_non_recoveries(t0 + Duration::from_secs(11));
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].key, bake_key);
        assert_eq!(alerts[0].miss_count, 2);
        assert!(!alerts[0].recovered);

        // Subsequent poll does not duplicate already-logged non-recovery.
        assert!(
            tracker
                .poll_non_recoveries(t0 + Duration::from_secs(20))
                .is_empty()
        );
        assert!(tracker.format_summary().contains("char_bakes=2"));
    }
}

/// DRED device-removal context logged on every build (`log_removal_context`),
/// including page-fault VA, breadcrumb ring tail, COM list identity, and
/// up to 2000 ms async log-queue flush budget before termination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DredRemovalContext {
    pub removed_reason_code: i32,
    pub page_fault_va: u64,
    pub com_list_identity: u64,
    pub breadcrumb_tail: Vec<String>,
    pub log_flush_budget_ms: u32,
}

impl DredRemovalContext {
    pub const DEFAULT_LOG_FLUSH_BUDGET_MS: u32 = 2000;

    pub fn format_removal_context(&self) -> String {
        let mut out = format!(
            "DRED device_removed reason=0x{:08x} page_fault_va=0x{:016x} com_list=0x{:016x} flush_budget={}ms",
            self.removed_reason_code as u32,
            self.page_fault_va,
            self.com_list_identity,
            self.log_flush_budget_ms,
        );
        if !self.breadcrumb_tail.is_empty() {
            out.push_str(" breadcrumbs=[");
            out.push_str(&self.breadcrumb_tail.join(" -> "));
            out.push(']');
        }
        out
    }
}

/// Logs `DredRemovalContext` and invokes `flush_fn` with the configured flush budget.
pub fn log_removal_context<F: FnOnce(u32)>(ctx: &DredRemovalContext, flush_fn: F) -> String {
    let summary = ctx.format_removal_context();
    flush_fn(ctx.log_flush_budget_ms);
    summary
}

#[cfg(test)]
mod dred_removal_tests {
    use super::*;

    #[test]
    fn formats_dred_removal_context_and_invokes_flush() {
        let ctx = DredRemovalContext {
            removed_reason_code: -2005270523, // DXGI_ERROR_DEVICE_HUNG
            page_fault_va: 0x0000_1234_5678_0000,
            com_list_identity: 0xABCD_EF01,
            breadcrumb_tail: vec!["DrawIndexed(42)".into(), "Dispatch(8,8,1)".into()],
            log_flush_budget_ms: DredRemovalContext::DEFAULT_LOG_FLUSH_BUDGET_MS,
        };
        let mut flushed_ms = 0;
        let text = log_removal_context(&ctx, |ms| flushed_ms = ms);
        assert_eq!(flushed_ms, 2000);
        assert!(text.contains("page_fault_va=0x0000123456780000"));
        assert!(text.contains("DrawIndexed(42) -> Dispatch(8,8,1)"));
    }
}

// ============================================================================
// Persistent-Side-Effect Deferral & Replay Guard
// ============================================================================

/// Action to take when a pipeline is not yet compiled at record/submit time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineMissAction {
    /// Transient visual draw that may be dropped while logging a miss.
    DropAndTrack,
    /// Work with persistent side effects (UAV writes, character bake, state update)
    /// that must be deferred for ordered replay or explicitly failed on compile error.
    DeferForReplay,
}

/// Returns the safe miss policy for `kind` and whether the work has persistent
/// guest-visible side effects.
pub fn classify_pipeline_miss(
    kind: WorkKind,
    has_persistent_side_effects: bool,
) -> PipelineMissAction {
    if has_persistent_side_effects || matches!(kind, WorkKind::CharacterBake) {
        PipelineMissAction::DeferForReplay
    } else {
        PipelineMissAction::DropAndTrack
    }
}

/// Deferred work item queued while its pipeline compiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeferredWorkItem {
    pub pipeline_hash: u64,
    pub submit_order: u64,
    pub kind: WorkKind,
    pub resource_ids: Vec<u64>,
}

/// Ordered queue of persistent-side-effect dispatches/bakes deferred while
/// their pipelines compile, preserving submission order and reporting explicit
/// failures if compilation fails instead of silently dropping work.
///
/// Contract: `resource_ids` must name every resource an item reads or writes.
/// Items replay strictly in `submit_order`; an item never overtakes an earlier
/// one, even when its own pipeline is ready. When a pipeline fails, its items
/// and every later item sharing a resource with failed work are reported as
/// failed, because replaying them would observe state the failed work never
/// produced.
///
/// Live-path status: no production caller defers work through this queue yet
/// (verified: nothing outside this file references `lost`).
/// Why [`DeferredPersistentWorkQueue::enqueue`] refused an item. The item is
/// handed back so the caller can surface an explicit error for it.
#[derive(Debug, PartialEq, Eq)]
pub enum EnqueueError {
    /// The item's pipeline already failed to compile.
    PipelineFailed(DeferredWorkItem),
    /// The item touches a resource whose producer previously failed.
    ResourcePoisoned(DeferredWorkItem),
    /// The queue is at capacity; dropping silently is not allowed.
    QueueFull(DeferredWorkItem),
}

impl EnqueueError {
    pub fn into_item(self) -> DeferredWorkItem {
        match self {
            Self::PipelineFailed(i) | Self::ResourcePoisoned(i) | Self::QueueFull(i) => i,
        }
    }
}

/// Default bound on deferred items.
pub const DEFAULT_DEFERRED_CAPACITY: usize = 1 << 16;

#[derive(Debug)]
pub struct DeferredPersistentWorkQueue {
    items: Vec<DeferredWorkItem>,
    ready_pipelines: std::collections::HashSet<u64>,
    failed_pipelines: std::collections::HashSet<u64>,
    poisoned_resources: std::collections::HashSet<u64>,
    capacity: usize,
}

impl Default for DeferredPersistentWorkQueue {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_DEFERRED_CAPACITY)
    }
}

impl DeferredPersistentWorkQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            items: Vec::new(),
            ready_pipelines: Default::default(),
            failed_pipelines: Default::default(),
            poisoned_resources: Default::default(),
            capacity,
        }
    }

    /// Queue `item` behind earlier deferred work. Work for a failed pipeline,
    /// work reading/writing a resource a failed item was producing, and work
    /// beyond capacity is handed back so the caller reports it explicitly.
    pub fn enqueue(&mut self, item: DeferredWorkItem) -> Result<(), EnqueueError> {
        if self.failed_pipelines.contains(&item.pipeline_hash) {
            return Err(EnqueueError::PipelineFailed(item));
        }
        if item
            .resource_ids
            .iter()
            .any(|id| self.poisoned_resources.contains(id))
        {
            return Err(EnqueueError::ResourcePoisoned(item));
        }
        if self.items.len() >= self.capacity {
            return Err(EnqueueError::QueueFull(item));
        }
        self.items.push(item);
        Ok(())
    }

    /// Declare that `resource_id` was fully rewritten by healthy work, so
    /// later items may use it again.
    pub fn clear_poisoned_resource(&mut self, resource_id: u64) -> bool {
        self.poisoned_resources.remove(&resource_id)
    }

    /// Drain the longest prefix (in submit order) whose pipelines are all
    /// ready. Call after `enqueue` when the pipeline may already be ready:
    /// otherwise such an item would wait for an unrelated `drain_ready`.
    pub fn drain_runnable(&mut self) -> Vec<DeferredWorkItem> {
        self.items.sort_by_key(|item| item.submit_order);
        let count = self
            .items
            .iter()
            .take_while(|item| self.ready_pipelines.contains(&item.pipeline_hash))
            .count();
        self.items.drain(..count).collect()
    }

    /// Record that `pipeline_hash` finished compiling and drain the longest
    /// prefix (in submit order) whose pipelines are all ready.
    pub fn drain_ready(&mut self, pipeline_hash: u64) -> Vec<DeferredWorkItem> {
        if !self.failed_pipelines.contains(&pipeline_hash) {
            self.ready_pipelines.insert(pipeline_hash);
        }
        self.drain_runnable()
    }

    /// Mark `pipeline_hash` as failed to compile and return, in submit order,
    /// its deferred items plus later items that depend on them through shared
    /// resources, so the caller can surface an explicit error instead of
    /// silent loss or out-of-order replay. Their resources stay poisoned for
    /// later `enqueue` calls until `clear_poisoned_resource`.
    pub fn fail_pipeline(&mut self, pipeline_hash: u64) -> Vec<DeferredWorkItem> {
        self.failed_pipelines.insert(pipeline_hash);
        self.ready_pipelines.remove(&pipeline_hash);
        self.items.sort_by_key(|item| item.submit_order);
        let mut failed = Vec::new();
        let mut kept = Vec::with_capacity(self.items.len());
        for item in self.items.drain(..) {
            let depends_on_failure = item.pipeline_hash == pipeline_hash
                || item
                    .resource_ids
                    .iter()
                    .any(|id| self.poisoned_resources.contains(id));
            if depends_on_failure {
                self.poisoned_resources
                    .extend(item.resource_ids.iter().copied());
                failed.push(item);
            } else {
                kept.push(item);
            }
        }
        self.items = kept;
        failed
    }

    pub fn pending_len(&self) -> usize {
        self.items.len()
    }
}

#[cfg(test)]
mod persistent_work_tests {
    use super::*;

    #[test]
    fn ready_pipeline_cannot_overtake_earlier_work() {
        let mut q = DeferredPersistentWorkQueue::new();
        for (pipeline_hash, submit_order) in [(2, 2), (1, 1), (2, 3), (3, 4), (2, 5)] {
            q.enqueue(DeferredWorkItem {
                pipeline_hash,
                submit_order,
                kind: WorkKind::Dispatch,
                resource_ids: vec![],
            })
            .unwrap();
        }
        assert!(q.drain_ready(2).is_empty());
        // Pipeline 2 is already ready, so its work behind 1 replays too, but
        // nothing passes the item still waiting for pipeline 3.
        let orders: Vec<u64> = q.drain_ready(1).iter().map(|i| i.submit_order).collect();
        assert_eq!(orders, [1, 2, 3]);
        let orders: Vec<u64> = q.drain_ready(3).iter().map(|i| i.submit_order).collect();
        assert_eq!(orders, [4, 5]);
        assert_eq!(q.pending_len(), 0);
    }

    #[test]
    fn failed_compilation_fails_dependents_and_rejects_new_work() {
        let item = |pipeline_hash, submit_order, resource_ids: &[u64]| DeferredWorkItem {
            pipeline_hash,
            submit_order,
            kind: WorkKind::Dispatch,
            resource_ids: resource_ids.to_vec(),
        };
        let mut q = DeferredPersistentWorkQueue::new();
        q.enqueue(item(0xA, 1, &[1])).unwrap();
        q.enqueue(item(0xB, 2, &[1, 2])).unwrap(); // reads what 0xA writes
        q.enqueue(item(0xC, 3, &[2])).unwrap(); // transitively dependent
        q.enqueue(item(0xC, 4, &[9])).unwrap(); // independent
        let failed: Vec<u64> = q
            .fail_pipeline(0xA)
            .iter()
            .map(|i| i.submit_order)
            .collect();
        assert_eq!(failed, [1, 2, 3]);
        assert_eq!(q.pending_len(), 1);
        assert_eq!(
            q.enqueue(item(0xA, 5, &[]))
                .unwrap_err()
                .into_item()
                .submit_order,
            5
        );
        let ready: Vec<u64> = q.drain_ready(0xC).iter().map(|i| i.submit_order).collect();
        assert_eq!(ready, [4]);
    }

    #[test]
    fn persistent_side_effect_work_defers_and_replays_in_order() {
        assert_eq!(
            classify_pipeline_miss(WorkKind::Draw, false),
            PipelineMissAction::DropAndTrack
        );
        assert_eq!(
            classify_pipeline_miss(WorkKind::CharacterBake, false),
            PipelineMissAction::DeferForReplay
        );
        assert_eq!(
            classify_pipeline_miss(WorkKind::Dispatch, true),
            PipelineMissAction::DeferForReplay
        );

        let mut q = DeferredPersistentWorkQueue::new();
        q.enqueue(DeferredWorkItem {
            pipeline_hash: 0xAA,
            submit_order: 2,
            kind: WorkKind::Dispatch,
            resource_ids: vec![1, 2],
        })
        .unwrap();
        q.enqueue(DeferredWorkItem {
            pipeline_hash: 0xAA,
            submit_order: 1,
            kind: WorkKind::CharacterBake,
            resource_ids: vec![3],
        })
        .unwrap();
        q.enqueue(DeferredWorkItem {
            pipeline_hash: 0xBB,
            submit_order: 3,
            kind: WorkKind::Dispatch,
            resource_ids: vec![4],
        })
        .unwrap();

        let ready = q.drain_ready(0xAA);
        assert_eq!(ready.len(), 2);
        assert_eq!(ready[0].submit_order, 1);
        assert_eq!(ready[1].submit_order, 2);
        assert_eq!(q.pending_len(), 1);

        let failed = q.fail_pipeline(0xBB);
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].resource_ids, vec![4]);
        assert_eq!(q.pending_len(), 0);
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    fn item(p: u64, o: u64, r: &[u64]) -> DeferredWorkItem {
        DeferredWorkItem {
            pipeline_hash: p,
            submit_order: o,
            kind: WorkKind::Dispatch,
            resource_ids: r.to_vec(),
        }
    }

    #[test]
    fn capacity_overflow_is_explicit_not_silent() {
        let mut q = DeferredPersistentWorkQueue::with_capacity(2);
        q.enqueue(item(1, 1, &[])).unwrap();
        q.enqueue(item(1, 2, &[])).unwrap();
        assert!(
            matches!(q.enqueue(item(1, 3, &[])), Err(EnqueueError::QueueFull(i)) if i.submit_order == 3)
        );
        assert_eq!(q.pending_len(), 2);
    }

    #[test]
    fn poisoned_resource_rejects_later_work_until_cleared() {
        let mut q = DeferredPersistentWorkQueue::new();
        q.enqueue(item(0xA, 1, &[7])).unwrap();
        assert_eq!(q.fail_pipeline(0xA).len(), 1);
        assert!(matches!(
            q.enqueue(item(0xB, 2, &[7, 8])),
            Err(EnqueueError::ResourcePoisoned(_))
        ));
        assert!(q.clear_poisoned_resource(7));
        q.enqueue(item(0xB, 3, &[7])).unwrap();
    }

    #[test]
    fn work_for_already_ready_pipeline_is_drained_by_drain_runnable() {
        let mut q = DeferredPersistentWorkQueue::new();
        assert!(q.drain_ready(5).is_empty());
        q.enqueue(item(5, 1, &[])).unwrap();
        assert_eq!(q.drain_runnable().len(), 1);
        // A failed pipeline can never be marked ready afterwards.
        q.fail_pipeline(6);
        q.enqueue(item(7, 2, &[])).unwrap();
        assert!(q.drain_ready(6).is_empty());
        assert_eq!(q.pending_len(), 1);
    }

    #[test]
    fn re_miss_after_recovery_rearms_alert_and_sites_are_bounded() {
        let mut t = LostWorkTracker::new(true, Duration::from_secs(10));
        let t0 = Instant::now();
        let key = LostWorkKey {
            pipeline_hash: 1,
            target_va: 0,
            viewport_w: 1,
            viewport_h: 1,
            kind: WorkKind::Draw,
        };
        t.record_miss(key, t0);
        t.record_recovery(1, t0 + Duration::from_secs(1));
        t.record_miss(key, t0 + Duration::from_secs(2));
        assert_eq!(t.poll_non_recoveries(t0 + Duration::from_secs(13)).len(), 1);

        for i in 0..(MAX_TRACKED_SITES as u64 + 100) {
            t.record_miss(
                LostWorkKey {
                    pipeline_hash: 100 + i,
                    ..key
                },
                t0,
            );
        }
        assert!(t.entries.len() <= MAX_TRACKED_SITES);
        assert_eq!(t.totals().0, MAX_TRACKED_SITES as u64 + 102);
    }

    #[test]
    fn disabled_tracker_records_nothing() {
        let mut t = LostWorkTracker::new(false, Duration::from_secs(1));
        let key = LostWorkKey {
            pipeline_hash: 1,
            target_va: 0,
            viewport_w: 0,
            viewport_h: 0,
            kind: WorkKind::Dispatch,
        };
        t.record_miss(key, Instant::now());
        assert_eq!(t.totals(), (0, 0, 0));
        assert!(
            t.poll_non_recoveries(Instant::now() + Duration::from_secs(5))
                .is_empty()
        );
    }
}
