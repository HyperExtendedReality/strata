//! Sparse tile mapping, GPU memory residency management, and hardware query
//! heaps (occlusion, binary occlusion, timestamp, pipeline statistics).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

// Reservation IDs are process-wide, so a token cannot release a hold made by
// another manager. Exhaustion fails closed rather than reusing an active ID.
static NEXT_RESERVATION_ID: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Sparse Tile Mapping (`UpdateTileMappings` / `CopyTiles`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileCoord {
    pub resource_id: u64,
    pub subresource: u32,
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileBinding {
    pub heap_id: u64,
    pub heap_tile_offset: u32,
}

#[derive(Debug, Default)]
pub struct SparseTileTable {
    pub bindings: HashMap<TileCoord, TileBinding>,
    pub update_count: u64,
}

impl SparseTileTable {
    pub fn update_tile(&mut self, coord: TileCoord, binding: Option<TileBinding>) {
        match binding {
            Some(b) => {
                self.bindings.insert(coord, b);
            }
            None => {
                self.bindings.remove(&coord);
            }
        }
        self.update_count += 1;
    }

    pub fn lookup(&self, coord: TileCoord) -> Option<TileBinding> {
        self.bindings.get(&coord).copied()
    }
}

// ============================================================================
// Residency Manager (`MakeResident` / `Evict` / Budget)
// ============================================================================

/// Commit-starved hot-page yielding policy.
///
/// When streamed textures are starved on both VRAM and host-RAM commit, yields
/// 1 hot-page heap per sweep so textures can become resident. Once headroom
/// returns, recovers 1/4 heap per sweep (1 heap every 4 sweeps) up to `max_heaps`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotPageYieldPolicy {
    pub held_heaps: usize,
    pub max_heaps: usize,
    recovery_quarter_steps: u8,
}

impl HotPageYieldPolicy {
    pub const fn new(max_heaps: usize) -> Self {
        Self {
            held_heaps: max_heaps,
            max_heaps,
            recovery_quarter_steps: 0,
        }
    }

    /// Updates `held_heaps` after one residency sweep.
    /// Returns `-1` when a heap was yielded, `+1` when a heap was recovered, or `0`.
    pub fn yield_after(&mut self, textures_starved: bool, host_commit_headroom_ok: bool) -> isize {
        if textures_starved && !host_commit_headroom_ok {
            self.recovery_quarter_steps = 0;
            if self.held_heaps > 0 {
                self.held_heaps -= 1;
                return -1;
            }
            return 0;
        }
        if !textures_starved && host_commit_headroom_ok && self.held_heaps < self.max_heaps {
            self.recovery_quarter_steps = self.recovery_quarter_steps.saturating_add(1);
            if self.recovery_quarter_steps >= 4 {
                self.recovery_quarter_steps = 0;
                self.held_heaps += 1;
                return 1;
            }
        } else {
            self.recovery_quarter_steps = 0;
        }
        0
    }
}

/// Strict 4-class eviction order for VRAM pressure management:
/// `Cache` -> `Placeable` (demotes Tier 2 VRAM mirror -> Tier 1 zero-copy host)
/// -> `TitleDemand` -> `Required` (pinned / never auto-evicted).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum EvictionClass {
    /// Ephemeral caches / scratch copies — evicted first.
    Cache = 0,
    /// Placeable Tier 2 VRAM mirrors — demoted to Tier 1 zero-copy host before evicting title demand.
    Placeable = 1,
    /// Title-demanded resident resources.
    #[default]
    TitleDemand = 2,
    /// Required frame-critical resources — spared from automatic eviction.
    Required = 3,
}

/// One eviction/demotion step emitted by [`ResidencyManager::evict_by_4class`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictionPlanEntry {
    pub id: u64,
    pub class: EvictionClass,
    pub size_bytes: u64,
    /// True for `EvictionClass::Placeable`: caller should demote Tier 2 -> Tier 1
    /// instead of discarding backing data.
    pub demote_tier2_to_tier1: bool,
}

/// Refresh interval (50 ms) for `VK_EXT_memory_budget` queries during loading screens
/// when frame numbers do not advance rapidly.
pub const CARD_BUDGET_LOAD_REFRESH_MS: u64 = 50;

/// Minimum safety margin (256 MiB) reserved below the effective card budget.
pub const CARD_BUDGET_MIN_MARGIN_BYTES: u64 = 256 * 1024 * 1024;

/// Computes the safety margin `max(budget / 16, 256 MiB)` clamped to `budget`.
#[inline]
pub const fn card_budget_safety_margin(budget_bytes: u64) -> u64 {
    let sixteenth = budget_bytes / 16;
    let margin = if sixteenth > CARD_BUDGET_MIN_MARGIN_BYTES {
        sixteenth
    } else {
        CARD_BUDGET_MIN_MARGIN_BYTES
    };
    if margin > budget_bytes {
        budget_bytes
    } else {
        margin
    }
}

/// Parses `STRATA_CARD_BUDGET` simulation override (supports plain MiB integer,
/// or suffixed `G`/`GiB`/`M`/`MiB`/`B`).
pub fn card_budget_override_from<F: Fn(&str) -> Option<String>>(get: F) -> Option<u64> {
    let raw = get("STRATA_CARD_BUDGET")?;
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let upper = s.to_ascii_uppercase();
    let (num_str, mult) = if let Some(n) = upper.strip_suffix("GIB") {
        (n, 1024 * 1024 * 1024u64)
    } else if let Some(n) = upper.strip_suffix('G') {
        (n, 1024 * 1024 * 1024u64)
    } else if let Some(n) = upper.strip_suffix("MIB") {
        (n, 1024 * 1024u64)
    } else if let Some(n) = upper.strip_suffix('M') {
        (n, 1024 * 1024u64)
    } else if let Some(n) = upper.strip_suffix('B') {
        (n, 1u64)
    } else {
        (upper.as_str(), 1024 * 1024u64)
    };
    let val = num_str.trim().parse::<u64>().ok()?;
    (val > 0).then(|| val.saturating_mul(mult))
}

/// Reads `STRATA_CARD_BUDGET` from the process environment.
pub fn card_budget_override_bytes() -> Option<u64> {
    card_budget_override_from(|k| crate::envx::var(k).ok())
}

/// Per-frame cached `VK_EXT_memory_budget` snapshot (or 50 ms cadence during loads),
/// with optional `STRATA_CARD_BUDGET` simulation override and safety margin.
#[derive(Debug, Clone)]
pub struct CachedBudgetSnapshot {
    snapshot: HeapBudgetSnapshot,
    last_frame: Option<u64>,
    last_refresh: Option<std::time::Instant>,
    load_refresh_interval: std::time::Duration,
    override_budget_bytes: Option<u64>,
}

impl Default for CachedBudgetSnapshot {
    fn default() -> Self {
        Self::new(card_budget_override_bytes())
    }
}

impl CachedBudgetSnapshot {
    pub fn new(override_budget_bytes: Option<u64>) -> Self {
        Self {
            snapshot: HeapBudgetSnapshot::default(),
            last_frame: None,
            last_refresh: None,
            load_refresh_interval: std::time::Duration::from_millis(CARD_BUDGET_LOAD_REFRESH_MS),
            override_budget_bytes,
        }
    }

    /// Returns the cached `HeapBudgetSnapshot` if fresh for `frame` (or within
    /// 50 ms during loading); otherwise invokes `query` once and caches the result.
    pub fn get_or_refresh<F>(
        &mut self,
        frame: u64,
        is_loading: bool,
        now: std::time::Instant,
        query: F,
    ) -> HeapBudgetSnapshot
    where
        F: FnOnce() -> HeapBudgetSnapshot,
    {
        let cache_hit = if is_loading {
            self.last_refresh
                .is_some_and(|t| now.saturating_duration_since(t) < self.load_refresh_interval)
        } else {
            self.last_frame == Some(frame)
        };
        if cache_hit {
            return self.snapshot;
        }
        let mut snap = query();
        if let Some(cap) = self.override_budget_bytes {
            snap.device_local_budget = if snap.device_local_budget == 0 {
                cap
            } else {
                snap.device_local_budget.min(cap)
            };
        }
        self.snapshot = snap;
        self.last_frame = Some(frame);
        self.last_refresh = Some(now);
        snap
    }

    pub fn last_snapshot(&self) -> HeapBudgetSnapshot {
        self.snapshot
    }

    /// Effective device-local budget after `STRATA_CARD_BUDGET` override (if any).
    pub fn effective_budget_bytes(&self) -> u64 {
        self.snapshot.device_local_budget
    }

    /// Target usage ceiling after subtracting the `max(budget/16, 256 MiB)` safety margin.
    pub fn target_bytes_with_margin(&self) -> u64 {
        let budget = self.effective_budget_bytes();
        budget.saturating_sub(card_budget_safety_margin(budget))
    }
}

#[derive(Debug, Clone)]
pub struct ResidentObject {
    pub id: u64,
    pub size_bytes: u64,
    pub residency_count: u32,
    pub last_used_frame: u64,
    /// Per-heap-class residency priority (`0..=255`, higher = evict later, M5).
    pub priority: u8,
    /// 4-class eviction tier (`Cache` -> `Placeable` -> `TitleDemand` -> `Required`).
    pub eviction_class: EvictionClass,
    /// Whether the GPU has written authoritative state to this resident object
    /// without a CPU readback; mapped GPU-written objects are spared from idle eviction.
    pub gpu_written: bool,
    /// Whether the guest VA backing this object has been unmapped.
    pub unmapped: bool,
    owner: Option<crate::vram_ledger::VramOwner>,
}

/// Adaptive discretionary page migration budget (`STRATA_PAGE_ADAPTIVE` /
/// `STRATA_PAGE_ADAPTIVE`): adjusts per-frame page migration budget from
/// migration time and render-thread present intervals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptivePageMigrationBudget {
    pub enabled: bool,
    pub min_budget_bytes: u64,
    pub max_budget_bytes: u64,
    pub current_budget_bytes: u64,
    pub target_present_us: u64,
}

impl Default for AdaptivePageMigrationBudget {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_PAGE_ADAPTIVE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self {
            enabled,
            min_budget_bytes: 2 * 1024 * 1024,
            max_budget_bytes: 64 * 1024 * 1024,
            current_budget_bytes: 16 * 1024 * 1024,
            target_present_us: 16_667,
        }
    }
}

impl AdaptivePageMigrationBudget {
    /// Update the discretionary migration budget using the latest migration
    /// duration and render-thread present interval (both in microseconds).
    pub fn update(&mut self, migration_us: u64, present_interval_us: u64) -> u64 {
        if !self.enabled {
            return self.current_budget_bytes;
        }
        if present_interval_us > self.target_present_us
            || migration_us > (self.target_present_us / 4)
        {
            // Under frame-time pressure: halve budget down to min_budget_bytes.
            self.current_budget_bytes = (self.current_budget_bytes / 2).max(self.min_budget_bytes);
        } else if migration_us < (self.target_present_us / 8) {
            // Headroom available: ramp budget up by 25% up to max_budget_bytes.
            self.current_budget_bytes =
                (self.current_budget_bytes.saturating_mul(5) / 4).min(self.max_budget_bytes);
        }
        self.current_budget_bytes
    }
}

/// WDDM Shared GPU Memory Pressure tier (4.5: 80% Pressured / 88% Critical).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedMemoryPressure {
    Normal,
    Pressured,
    Critical,
}

/// Action recommended by [`SharedMemoryGuard`] for a given shared-memory pressure level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedMemoryAction {
    pub pressure: SharedMemoryPressure,
    /// Frame lag before retired buffers are buried/freed (`0` when Pressured or Critical).
    pub bury_lag: u32,
    pub flush_retired_buffers: bool,
    pub trim_scratch_pools: bool,
}

/// WDDM Shared GPU Memory Pressure Guard (4.5).
///
/// Flushes retired buffers (`bury_lag = 0`) and trims scratch/staging pools at
/// 80% (`Pressured`) and 88% (`Critical`) shared-memory usage to prevent
/// 16 GB RAM post-scene OOM crashes.
#[derive(Debug, Clone, Copy)]
pub struct SharedMemoryGuard {
    pub pressured_pct: u64,
    pub critical_pct: u64,
    pub normal_bury_lag: u32,
}

impl Default for SharedMemoryGuard {
    fn default() -> Self {
        Self {
            pressured_pct: 80,
            critical_pct: 88,
            normal_bury_lag: 3,
        }
    }
}

impl SharedMemoryGuard {
    pub fn evaluate(&self, used_bytes: u64, budget_bytes: u64) -> SharedMemoryPressure {
        if budget_bytes == 0 {
            return SharedMemoryPressure::Normal;
        }
        let lhs = u128::from(used_bytes) * 100;
        let budget = u128::from(budget_bytes);
        if lhs >= budget * u128::from(self.critical_pct) {
            SharedMemoryPressure::Critical
        } else if lhs >= budget * u128::from(self.pressured_pct) {
            SharedMemoryPressure::Pressured
        } else {
            SharedMemoryPressure::Normal
        }
    }

    pub fn action(&self, used_bytes: u64, budget_bytes: u64) -> SharedMemoryAction {
        let pressure = self.evaluate(used_bytes, budget_bytes);
        match pressure {
            SharedMemoryPressure::Normal => SharedMemoryAction {
                pressure,
                bury_lag: self.normal_bury_lag,
                flush_retired_buffers: false,
                trim_scratch_pools: false,
            },
            SharedMemoryPressure::Pressured | SharedMemoryPressure::Critical => {
                SharedMemoryAction {
                    pressure,
                    bury_lag: 0,
                    flush_retired_buffers: true,
                    trim_scratch_pools: true,
                }
            }
        }
    }
}

/// Grace window before evicting placed textures whose backing title memory was freed (4.8).
pub const ORPHAN_PLACED_TEXTURE_EVICT_SECS: u64 = 5;

/// Tracks placed textures whose backing title memory has been freed and evicts
/// them after [`ORPHAN_PLACED_TEXTURE_EVICT_SECS`] (5 s), saving ~600-700 MiB VRAM (4.8).
#[derive(Debug, Default)]
pub struct OrphanedPlacedTextureTracker {
    orphans: HashMap<u64, (u64, u64)>, // id -> (orphaned_at_sec, bytes)
    pub evicted_count: u64,
    pub evicted_bytes: u64,
}

impl OrphanedPlacedTextureTracker {
    pub fn mark_orphaned(&mut self, id: u64, bytes: u64, now_sec: u64) {
        self.orphans.entry(id).or_insert((now_sec, bytes));
    }

    pub fn rebind_backing(&mut self, id: u64) -> bool {
        self.orphans.remove(&id).is_some()
    }

    pub fn pending_count(&self) -> usize {
        self.orphans.len()
    }

    /// Returns `(id, bytes)` for all orphaned placed textures whose 5 s grace
    /// window has elapsed as of `now_sec`.
    pub fn drain_due(&mut self, now_sec: u64) -> Vec<(u64, u64)> {
        self.drain_due_with_grace(now_sec, ORPHAN_PLACED_TEXTURE_EVICT_SECS)
    }

    /// Returns `(id, bytes)` for all orphaned placed textures whose `grace_secs`
    /// window has elapsed as of `now_sec`. Pass `grace_secs = 0` under VRAM
    /// pressure to reclaim orphaned placed textures immediately.
    pub fn drain_due_with_grace(&mut self, now_sec: u64, grace_secs: u64) -> Vec<(u64, u64)> {
        let due: Vec<(u64, u64)> = self
            .orphans
            .iter()
            .filter(|&(_, &(since, _))| now_sec.saturating_sub(since) >= grace_secs)
            .map(|(&id, &(_, bytes))| (id, bytes))
            .collect();
        for &(id, bytes) in &due {
            self.orphans.remove(&id);
            self.evicted_count = self.evicted_count.saturating_add(1);
            self.evicted_bytes = self.evicted_bytes.saturating_add(bytes);
        }
        due
    }
}

#[derive(Debug)]
pub struct ResidencyManager {
    pub budget_bytes: u64,
    pub resident_bytes: u64,
    pub ledger: crate::vram_ledger::VramLedger,
    pub commit_valve: crate::commit_valve::CommitChargeValve,
    pub soft_pages: crate::soft_pages::SoftPageTable,
    pub trim_config: crate::trim_policy::GranularTrimConfig,
    pub snapshot_pool: crate::trim_policy::SnapshotReturnPool,
    pub cached_budget: CachedBudgetSnapshot,
    pub procmem: crate::procmem::ProcMemCensus,
    pub os_reservation: crate::vram::OsVramReservation,
    pub page_adaptive: AdaptivePageMigrationBudget,
    pub shared_mem_guard: SharedMemoryGuard,
    pub orphan_tracker: OrphanedPlacedTextureTracker,
    objects: HashMap<u64, ResidentObject>,
    /// Outstanding [`ResidencyReservation`]s by id, counted against the budget.
    reservations: HashMap<u64, u64>,
    reserved_bytes: u64,
    /// Persistent scan cursor for time-capped eviction sweeps so tail entries are never starved.
    evict_cursor: usize,
}

/// Budget held for an allocation that has not been registered yet.
///
/// Concurrency contract: the manager is shared behind a lock (for example
/// `Arc<Mutex<ResidencyManager>>`). Take the lock, [`ResidencyManager::reserve`],
/// release the lock while allocating, then take it again and either
/// [`ResidencyManager::commit_reservation`] (success) or
/// [`ResidencyManager::release_reservation`] (failure, rollback). Concurrent
/// reservers cannot jointly exceed the budget because reserved bytes count
/// as used until committed or released. A reservation is not released on
/// drop; [`ResidencyManager::reserved_bytes`] exposes leaks.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "a reservation holds budget until committed or released"]
pub struct ResidencyReservation {
    id: u64,
    bytes: u64,
}

impl ResidencyReservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl ResidencyManager {
    pub fn new(budget_bytes: u64) -> Self {
        let trim_config = crate::trim_policy::GranularTrimConfig::from_env();
        let snapshot_pool =
            crate::trim_policy::SnapshotReturnPool::new(trim_config.snapshot_pool_mb);
        Self {
            budget_bytes,
            resident_bytes: 0,
            ledger: crate::vram_ledger::VramLedger::new(true, budget_bytes),
            commit_valve: crate::commit_valve::CommitChargeValve::default(),
            soft_pages: crate::soft_pages::SoftPageTable::default(),
            trim_config,
            snapshot_pool,
            cached_budget: CachedBudgetSnapshot::default(),
            procmem: crate::procmem::ProcMemCensus::default(),
            os_reservation: crate::vram::OsVramReservation::request(budget_bytes, budget_bytes / 2),
            page_adaptive: AdaptivePageMigrationBudget::default(),
            shared_mem_guard: SharedMemoryGuard::default(),
            orphan_tracker: OrphanedPlacedTextureTracker::default(),
            objects: HashMap::new(),
            reservations: HashMap::new(),
            reserved_bytes: 0,
            evict_cursor: 0,
        }
    }

    /// Registers or replaces an owned resident object. Accounting follows the
    /// resident lifetime and transfers to the new owner on re-registration.
    pub fn register_owned(
        &mut self,
        id: u64,
        owner: crate::vram_ledger::VramOwner,
        size_bytes: u64,
        frame: u64,
    ) {
        let prio = self.ledger.priority_of(owner);
        self.register_with_priority(id, size_bytes, frame, prio.as_u8_priority());
        let old = self.accounting_snapshot(id);
        self.objects.get_mut(&id).unwrap().owner = Some(owner);
        self.reconcile_accounting(old, self.accounting_snapshot(id));
    }

    fn accounting_snapshot(&self, id: u64) -> Option<(crate::vram_ledger::VramOwner, u64)> {
        self.objects
            .get(&id)
            .filter(|o| o.residency_count > 0)
            .and_then(|o| o.owner.map(|owner| (owner, o.size_bytes)))
    }

    fn reconcile_accounting(
        &mut self,
        old: Option<(crate::vram_ledger::VramOwner, u64)>,
        new: Option<(crate::vram_ledger::VramOwner, u64)>,
    ) {
        if old == new {
            return;
        }
        if let Some((owner, size)) = old {
            self.ledger.record_free(owner, size, 0);
            self.procmem
                .record_free(crate::procmem::MemBucket::UploadHeap, size);
        }
        if let Some((owner, size)) = new {
            self.ledger.record_alloc(owner, size, 0);
            self.procmem
                .record_alloc(crate::procmem::MemBucket::UploadHeap, size);
        }
    }

    /// Map a guest virtual range into the live `SoftPageTable` if commit headroom allows.
    pub fn map_soft_range(&mut self, va: u64, phys_addr: u64, size: u64, frame: u64) -> usize {
        if !self.commit_valve.allow_speculative_alloc_live(size) {
            return 0;
        }
        self.soft_pages.map_range(va, size, 0, phys_addr, frame)
    }

    /// Drain dirty runs from `SoftPageTable` for GPU upload.
    pub fn drain_dirty_soft_runs(&mut self) -> Vec<crate::soft_pages::SoftPageRun> {
        self.soft_pages.drain_dirty_runs()
    }

    /// Select idle snapshots to return using `trim_policy::select_snapshots_to_return`.
    pub fn select_idle_snapshots_to_trim(
        &self,
        entries: &[crate::trim_policy::IdleSnapshotEntry],
        avail_ram_mb: u64,
        normal_idle_ms: u64,
    ) -> Vec<u64> {
        crate::trim_policy::select_snapshots_to_return(
            entries,
            avail_ram_mb,
            self.trim_config.snapshot_pool_mb,
            normal_idle_ms,
        )
    }

    /// Returns a completed submission's CPU snapshot buffer to `snapshot_pool`
    /// via `trim_policy::SnapshotReturnPool::give_back`. Under budget or commit
    /// pressure, returns `false` so the caller releases it directly to the OS.
    pub fn give_back_snapshot(&mut self, snapshot_id: u64, bytes: u64) -> bool {
        let under_pressure =
            self.over_budget() || !self.commit_valve.allow_speculative_alloc_live(bytes);
        let kept = self
            .snapshot_pool
            .give_back(snapshot_id, bytes, under_pressure);
        if kept {
            self.procmem
                .record_alloc(crate::procmem::MemBucket::StagingRing, bytes);
        }
        kept
    }

    /// Drains excess idle CPU snapshots from `snapshot_pool` (dropping the cap to 0
    /// when over budget) and returns their IDs for immediate OS release.
    pub fn drain_excess_snapshots(&mut self) -> Vec<u64> {
        self.snapshot_pool.excess_snapshots(self.over_budget())
    }

    /// Registers a resident object with an explicit 4-class eviction tier.
    pub fn register_classified(
        &mut self,
        id: u64,
        class: EvictionClass,
        size_bytes: u64,
        frame: u64,
    ) {
        let prio = match class {
            EvictionClass::Cache => 16,
            EvictionClass::Placeable => 64,
            EvictionClass::TitleDemand => 128,
            EvictionClass::Required => 255,
        };
        self.register_with_priority(id, size_bytes, frame, prio);
        if let Some(obj) = self.objects.get_mut(&id) {
            obj.eviction_class = class;
        }
    }

    /// Enforces strict 4-class eviction order (`Cache` -> `Placeable` [demote Tier 2 -> Tier 1]
    /// -> `TitleDemand`; `Required` is spared) down to `budget_bytes - max(budget/16, 256 MiB)`.
    pub fn evict_by_4class(
        &mut self,
        budget_bytes: u64,
        current_frame: u64,
        min_idle_frames: u64,
    ) -> Vec<EvictionPlanEntry> {
        let target = budget_bytes.saturating_sub(card_budget_safety_margin(budget_bytes));
        if self.resident_bytes.saturating_add(self.reserved_bytes) <= target {
            return Vec::new();
        }
        // Drain pooled snapshots first before touching GPU-resident objects.
        let _ = self.snapshot_pool.excess_snapshots(true);

        let mut candidates: Vec<(EvictionClass, u64, u64, u64)> = self
            .objects
            .values()
            .filter(|o| {
                o.residency_count > 0
                    && o.eviction_class != EvictionClass::Required
                    && !(o.gpu_written && !o.unmapped)
                    && current_frame.saturating_sub(o.last_used_frame) >= min_idle_frames
            })
            .map(|o| (o.eviction_class, o.last_used_frame, o.id, o.size_bytes))
            .collect();
        candidates.sort_by_key(|&(class, frame, id, _)| (class, frame, id));

        let mut plan = Vec::new();
        for (class, _, id, size_bytes) in candidates {
            if self.resident_bytes.saturating_add(self.reserved_bytes) <= target {
                break;
            }
            let old = self.accounting_snapshot(id);
            let Some(obj) = self.objects.get_mut(&id) else {
                continue;
            };
            obj.residency_count = 0;
            self.resident_bytes = self.resident_bytes.saturating_sub(obj.size_bytes);
            self.reconcile_accounting(old, None);
            plan.push(EvictionPlanEntry {
                id,
                class,
                size_bytes,
                demote_tier2_to_tier1: class == EvictionClass::Placeable,
            });
        }
        plan
    }

    /// Time- and count-capped 4-class eviction sweep with a persistent resume cursor.
    /// Bounds submit-thread latency under VRAM pressure while preventing starvation of
    /// entries at the tail of the map across consecutive ticks.
    pub fn evict_by_4class_capped(
        &mut self,
        budget_bytes: u64,
        current_frame: u64,
        min_idle_frames: u64,
        max_duration: std::time::Duration,
        max_evictions: usize,
    ) -> Vec<EvictionPlanEntry> {
        let target = budget_bytes.saturating_sub(card_budget_safety_margin(budget_bytes));
        if self.resident_bytes.saturating_add(self.reserved_bytes) <= target || max_evictions == 0 {
            return Vec::new();
        }
        let _ = self.snapshot_pool.excess_snapshots(true);

        let mut candidates: Vec<(EvictionClass, u64, u64, u64)> = self
            .objects
            .values()
            .filter(|o| {
                o.residency_count > 0
                    && o.eviction_class != EvictionClass::Required
                    && !(o.gpu_written && !o.unmapped)
                    && current_frame.saturating_sub(o.last_used_frame) >= min_idle_frames
            })
            .map(|o| (o.eviction_class, o.last_used_frame, o.id, o.size_bytes))
            .collect();
        if candidates.is_empty() {
            self.evict_cursor = 0;
            return Vec::new();
        }
        candidates.sort_by_key(|&(class, frame, id, _)| (class, frame, id));

        let len = candidates.len();
        let start_idx = self.evict_cursor % len;
        let start_time = std::time::Instant::now();
        let mut plan = Vec::new();
        let mut visited = 0usize;

        while visited < len {
            if self.resident_bytes.saturating_add(self.reserved_bytes) <= target
                || plan.len() >= max_evictions
                || (!plan.is_empty() && start_time.elapsed() >= max_duration)
            {
                break;
            }
            let idx = (start_idx + visited) % len;
            visited += 1;
            let (class, _, id, size_bytes) = candidates[idx];
            let old = self.accounting_snapshot(id);
            let Some(obj) = self.objects.get_mut(&id) else {
                continue;
            };
            obj.residency_count = 0;
            self.resident_bytes = self.resident_bytes.saturating_sub(obj.size_bytes);
            self.reconcile_accounting(old, None);
            plan.push(EvictionPlanEntry {
                id,
                class,
                size_bytes,
                demote_tier2_to_tier1: class == EvictionClass::Placeable,
            });
        }
        self.evict_cursor = (start_idx + visited) % len;
        plan
    }

    pub fn evict_cursor(&self) -> usize {
        self.evict_cursor
    }

    /// Returns whether a speculative allocation of `request_bytes` is allowed by
    /// both the local VRAM budget (prospectively including `request_bytes` and
    /// outstanding reservations) and
    /// the OS commit-charge headroom valve.
    pub fn can_speculative_allocate(&self, request_bytes: u64) -> bool {
        let within_vram_budget = self
            .resident_bytes
            .checked_add(self.reserved_bytes)
            .and_then(|used| used.checked_add(request_bytes))
            .is_some_and(|projected| projected <= self.budget_bytes);
        within_vram_budget
            && self
                .commit_valve
                .allow_speculative_alloc_live(request_bytes)
    }

    /// Bytes held by outstanding reservations.
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Holds `bytes` of budget for an allocation about to be made, if the
    /// budget (including resident bytes and other reservations) allows it.
    /// See [`ResidencyReservation`] for the locking and rollback contract.
    pub fn reserve(&mut self, bytes: u64) -> Option<ResidencyReservation> {
        let projected = self
            .resident_bytes
            .checked_add(self.reserved_bytes)?
            .checked_add(bytes)?;
        if projected > self.budget_bytes {
            return None;
        }
        let id = NEXT_RESERVATION_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .ok()?;
        self.reservations.insert(id, bytes);
        self.reserved_bytes = self.reserved_bytes.checked_add(bytes)?;
        Some(ResidencyReservation { id, bytes })
    }

    /// Rolls back a reservation whose allocation failed or was abandoned.
    /// Returns `false` for a reservation this manager does not hold.
    pub fn release_reservation(&mut self, reservation: ResidencyReservation) -> bool {
        match self.reservations.remove(&reservation.id) {
            Some(bytes) => {
                self.reserved_bytes -= bytes;
                true
            }
            None => false,
        }
    }

    /// Converts a reservation into an owned resident registration of
    /// `size_bytes` (which may differ from the reserved amount, e.g. after
    /// driver alignment). Returns `false`, registering nothing, for a
    /// reservation this manager does not hold or if the actual size exceeds
    /// the available budget. A valid reservation is released on either outcome.
    pub fn commit_reservation(
        &mut self,
        reservation: ResidencyReservation,
        id: u64,
        owner: crate::vram_ledger::VramOwner,
        size_bytes: u64,
        frame: u64,
    ) -> bool {
        let Some(&held) = self.reservations.get(&reservation.id) else {
            return false;
        };
        let replaced = self
            .objects
            .get(&id)
            .filter(|o| o.residency_count > 0)
            .map_or(0, |o| o.size_bytes);
        let fits = self
            .resident_bytes
            .checked_sub(replaced)
            .and_then(|used| used.checked_add(self.reserved_bytes - held))
            .and_then(|used| used.checked_add(size_bytes))
            .is_some_and(|used| used <= self.budget_bytes);
        self.release_reservation(reservation);
        if !fits {
            return false;
        }
        self.register_owned(id, owner, size_bytes, frame);
        true
    }

    /// Forgets `id` entirely, releasing its resident and ledger accounting.
    pub fn unregister(&mut self, id: u64) -> bool {
        let old = self.accounting_snapshot(id);
        let Some(obj) = self.objects.remove(&id) else {
            return false;
        };
        if obj.residency_count > 0 {
            self.resident_bytes = self.resident_bytes.saturating_sub(obj.size_bytes);
        }
        self.reconcile_accounting(old, None);
        true
    }

    /// Fully evicts idle objects (lowest priority, then oldest first) until
    /// resident plus reserved bytes fit the budget. Returns the evicted ids;
    /// it may stop over budget when nothing else is idle long enough.
    pub fn evict_to_budget(&mut self, min_idle_frames: u64, current_frame: u64) -> Vec<u64> {
        let mut evicted = Vec::new();
        for id in self.eviction_candidates(min_idle_frames, current_frame) {
            if self.resident_bytes.saturating_add(self.reserved_bytes) <= self.budget_bytes {
                break;
            }
            let old = self.accounting_snapshot(id);
            let Some(obj) = self.objects.get_mut(&id) else {
                continue;
            };
            obj.residency_count = 0;
            self.resident_bytes = self.resident_bytes.saturating_sub(obj.size_bytes);
            self.reconcile_accounting(old, None);
            evicted.push(id);
        }
        evicted
    }

    /// Applies a new (e.g. `VK_EXT_memory_budget`-derived) budget. Shrinking
    /// never drops reservations or resident objects by itself; follow with
    /// [`Self::evict_under_pressure`] to demote. A zero budget is ignored so a
    /// driver that reports nothing cannot evict everything.
    pub fn set_budget(&mut self, new_budget: u64) -> bool {
        if new_budget == 0 {
            return false;
        }
        self.budget_bytes = new_budget;
        true
    }

    /// Pressure-driven demotion with correct ordering: lowest priority first,
    /// then least recently used. Mild pressure evicts only objects idle for
    /// `min_idle_frames` down to 90% of budget; Critical evicts any idle object
    /// (even used this frame is spared) down to 80%, so the next allocation does
    /// not immediately re-trigger eviction. Normal pressure evicts only if over
    /// budget. Returns the evicted ids in eviction order.
    pub fn evict_under_pressure(
        &mut self,
        tier: PressureTier,
        min_idle_frames: u64,
        current_frame: u64,
    ) -> Vec<u64> {
        let (idle, target_pct) = match tier {
            PressureTier::Normal => (min_idle_frames, 100u128),
            PressureTier::Mild => (min_idle_frames, 90),
            PressureTier::Critical => (1, 80),
        };
        let target = (self.budget_bytes as u128 * target_pct / 100) as u64;
        if tier == PressureTier::Normal
            && self.resident_bytes.saturating_add(self.reserved_bytes) <= self.budget_bytes
        {
            return Vec::new();
        }
        if tier != PressureTier::Normal {
            let _ = self.snapshot_pool.excess_snapshots(true);
        }
        let mut evicted = Vec::new();
        for id in self.eviction_candidates(idle, current_frame) {
            if self.resident_bytes.saturating_add(self.reserved_bytes) <= target {
                break;
            }
            let old = self.accounting_snapshot(id);
            let Some(obj) = self.objects.get_mut(&id) else {
                continue;
            };
            obj.residency_count = 0;
            self.resident_bytes = self.resident_bytes.saturating_sub(obj.size_bytes);
            self.reconcile_accounting(old, None);
            evicted.push(id);
        }
        evicted
    }

    /// Checks that `resident_bytes` equals the resident objects' sizes and
    /// that the ledger holds exactly the owned resident bytes. Intended for
    /// tests and diagnostics; the ledger may also carry other allocations,
    /// so only an excess of owned bytes over the ledger is reported there.
    pub fn accounting_consistent(&self) -> bool {
        let resident: u64 = self
            .objects
            .values()
            .filter(|o| o.residency_count > 0)
            .map(|o| o.size_bytes)
            .sum();
        let owned: u64 = self
            .objects
            .values()
            .filter(|o| o.residency_count > 0 && o.owner.is_some())
            .map(|o| o.size_bytes)
            .sum();
        let reserved: u64 = self.reservations.values().sum();
        resident == self.resident_bytes
            && reserved == self.reserved_bytes
            && owned <= self.ledger.total_dedicated_bytes()
    }

    pub fn register(&mut self, id: u64, size_bytes: u64, frame: u64) {
        self.register_with_priority(id, size_bytes, frame, 100);
    }

    /// Registers a resident object with an explicit heap-class residency priority (M5).
    ///
    /// Re-registering an already-resident `id` updates its priority, frame, and size
    /// delta without double-counting `resident_bytes`. Re-registering an evicted `id`
    /// restores its residency count to 1 and adds `size_bytes`.
    /// Marks whether `id` holds authoritative GPU-written state without a CPU readback.
    pub fn mark_gpu_written(&mut self, id: u64, gpu_written: bool) {
        if let Some(obj) = self.objects.get_mut(&id) {
            obj.gpu_written = gpu_written;
        }
    }

    /// Marks whether the guest VA backing `id` has been unmapped.
    pub fn mark_unmapped(&mut self, id: u64, unmapped: bool) {
        if let Some(obj) = self.objects.get_mut(&id) {
            obj.unmapped = unmapped;
        }
    }

    pub fn register_with_priority(&mut self, id: u64, size_bytes: u64, frame: u64, priority: u8) {
        let old = self.accounting_snapshot(id);
        use std::collections::hash_map::Entry;
        match self.objects.entry(id) {
            Entry::Vacant(slot) => {
                slot.insert(ResidentObject {
                    id,
                    size_bytes,
                    residency_count: 1,
                    last_used_frame: frame,
                    priority,
                    eviction_class: EvictionClass::TitleDemand,
                    gpu_written: false,
                    unmapped: false,
                    owner: None,
                });
                self.resident_bytes = self.resident_bytes.saturating_add(size_bytes);
            }
            Entry::Occupied(mut slot) => {
                let entry = slot.get_mut();
                entry.priority = priority;
                entry.last_used_frame = entry.last_used_frame.max(frame);
                if entry.residency_count > 0 {
                    self.resident_bytes = self
                        .resident_bytes
                        .saturating_sub(entry.size_bytes)
                        .saturating_add(size_bytes);
                } else {
                    entry.residency_count = 1;
                    self.resident_bytes = self.resident_bytes.saturating_add(size_bytes);
                }
                entry.size_bytes = size_bytes;
            }
        }
        self.reconcile_accounting(old, self.accounting_snapshot(id));
    }

    /// Returns resident object IDs eligible for eviction (`idle >= min_idle_frames`),
    /// ordered by lowest priority first, then oldest `last_used_frame` (M5).
    pub fn eviction_candidates(&self, min_idle_frames: u64, current_frame: u64) -> Vec<u64> {
        let mut cands: Vec<(u8, u64, u64)> = self
            .objects
            .values()
            .filter(|o| {
                o.residency_count > 0
                    && current_frame.saturating_sub(o.last_used_frame) >= min_idle_frames
            })
            .map(|o| (o.priority, o.last_used_frame, o.id))
            .collect();
        cands.sort_unstable();
        cands.into_iter().map(|(_, _, id)| id).collect()
    }

    pub fn make_resident(&mut self, id: u64, frame: u64) -> bool {
        let old = self.accounting_snapshot(id);
        let Some(obj) = self.objects.get_mut(&id) else {
            return false;
        };
        if obj.residency_count == 0 {
            self.resident_bytes = self.resident_bytes.saturating_add(obj.size_bytes);
        }
        let Some(count) = obj.residency_count.checked_add(1) else {
            return false;
        };
        obj.residency_count = count;
        obj.last_used_frame = frame;
        self.reconcile_accounting(old, self.accounting_snapshot(id));
        true
    }

    pub fn evict(&mut self, id: u64) -> bool {
        let old = self.accounting_snapshot(id);
        let Some(obj) = self.objects.get_mut(&id) else {
            return false;
        };
        if obj.residency_count > 0 {
            obj.residency_count -= 1;
            if obj.residency_count == 0 {
                self.resident_bytes = self.resident_bytes.saturating_sub(obj.size_bytes);
            }
            self.reconcile_accounting(old, self.accounting_snapshot(id));
            true
        } else {
            false
        }
    }

    /// Whether `id` was ever registered.
    pub fn is_known(&self, id: u64) -> bool {
        self.objects.contains_key(&id)
    }

    pub fn is_resident(&self, id: u64) -> bool {
        self.objects.get(&id).is_some_and(|o| o.residency_count > 0)
    }

    pub fn over_budget(&self) -> bool {
        self.resident_bytes > self.budget_bytes
    }

    /// Returns whether the CPU should wait on residency for a resource, honoring
    /// `STRATA_WAIT_RESIDENT=textures` (1.17: skip buffer waits, keep texture waits).
    pub fn should_wait_for_residency(&self, is_texture: bool) -> bool {
        crate::dirty_log::wait_resident_policy().should_wait(is_texture)
    }

    /// Registers a levels-on-demand sparse texture charging only its actual
    /// `mapped_tile_bytes` (4.11) rather than its full logical size.
    pub fn register_sparse_mapped(&mut self, id: u64, mapped_tile_bytes: u64, frame: u64) {
        self.register_with_priority(id, mapped_tile_bytes, frame, 100);
    }

    /// Updates the actual mapped sparse tile bytes for a levels-on-demand
    /// resource, adjusting `resident_bytes` and eviction triggers accurately (4.9).
    pub fn update_mapped_tile_bytes(&mut self, id: u64, new_mapped_tile_bytes: u64) -> bool {
        let old = self.accounting_snapshot(id);
        let Some(obj) = self.objects.get_mut(&id) else {
            return false;
        };
        if obj.residency_count > 0 {
            self.resident_bytes = self
                .resident_bytes
                .saturating_sub(obj.size_bytes)
                .saturating_add(new_mapped_tile_bytes);
        }
        obj.size_bytes = new_mapped_tile_bytes;
        self.reconcile_accounting(old, self.accounting_snapshot(id));
        true
    }

    /// Reports actual mapped tile / card bytes for `id` (4.9: levels-on-demand
    /// reserved/tiled textures report their mapped tile bytes instead of `0`).
    pub fn card_bytes(&self, id: u64) -> u64 {
        self.objects
            .get(&id)
            .filter(|o| o.residency_count > 0)
            .map_or(0, |o| o.size_bytes)
    }

    /// Reports total bytes currently given to `id` (resident or tracked) for
    /// VRAM accounting and eviction decisions (4.9).
    pub fn given_bytes(&self, id: u64) -> u64 {
        self.objects.get(&id).map_or(0, |o| o.size_bytes)
    }

    /// Total mapped card bytes across all currently resident objects (4.9).
    pub fn total_card_bytes(&self) -> u64 {
        self.objects
            .values()
            .filter(|o| o.residency_count > 0)
            .map(|o| o.size_bytes)
            .sum()
    }

    /// Evicts any placed textures whose backing title memory was freed at least
    /// [`ORPHAN_PLACED_TEXTURE_EVICT_SECS`] (5 s) ago (4.8).
    pub fn evict_orphaned_placed_textures(&mut self, now_sec: u64) -> Vec<u64> {
        let due = self.orphan_tracker.drain_due(now_sec);
        let mut evicted = Vec::with_capacity(due.len());
        for (id, _) in due {
            if self.evict(id) {
                evicted.push(id);
            }
        }
        evicted
    }
}

// ============================================================================
// Wave-Tick `SEEN` Residency Bitset
// ============================================================================

/// Number of residency ticks per wave before resetting the `SEEN` bitset.
pub const RESIDENCY_WAVE_TICKS: u64 = 5;
/// Number of 64-bit words in the default `SEEN` bitset (`8192 * 64 = 524,288` pages).
pub const SEEN_BITSET_WORDS: usize = 1 << 13;

/// Lock-free atomic wave-tick `SEEN` bitset tracking which 64 KiB pages were
/// touched during the current residency wave.
pub struct WaveResidencyBitset {
    words: Box<[std::sync::atomic::AtomicU64]>,
    tick: std::sync::atomic::AtomicU64,
    wave_ticks: u64,
}

impl Default for WaveResidencyBitset {
    fn default() -> Self {
        Self::new(SEEN_BITSET_WORDS, RESIDENCY_WAVE_TICKS)
    }
}

impl WaveResidencyBitset {
    pub fn new(word_count: usize, wave_ticks: u64) -> Self {
        let words = (0..word_count.max(1))
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            words,
            tick: std::sync::atomic::AtomicU64::new(0),
            wave_ticks: wave_ticks.max(1),
        }
    }

    /// Marks `page_index` as seen in the current wave.
    pub fn mark_seen(&self, page_index: usize) -> bool {
        let word = page_index / 64;
        if word >= self.words.len() {
            return false;
        }
        let bit = 1u64 << (page_index & 63);
        let prev = self.words[word].fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
        (prev & bit) == 0
    }

    /// Returns whether `page_index` has been marked seen in the current wave.
    pub fn is_seen(&self, page_index: usize) -> bool {
        let word = page_index / 64;
        if word >= self.words.len() {
            return false;
        }
        let bit = 1u64 << (page_index & 63);
        (self.words[word].load(std::sync::atomic::Ordering::Relaxed) & bit) != 0
    }

    /// Advances the tick counter. On every `wave_ticks`-th tick, drains and
    /// returns all page indices seen during the completed wave.
    pub fn advance_tick(&self) -> Option<Vec<usize>> {
        let t = self.tick.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if t % self.wave_ticks != 0 {
            return None;
        }
        let mut seen = Vec::new();
        for (wi, atom) in self.words.iter().enumerate() {
            let mut bits = atom.swap(0, std::sync::atomic::Ordering::AcqRel);
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                seen.push(wi * 64 + tz);
                bits &= bits - 1;
            }
        }
        Some(seen)
    }
}

/// Host memory pressure tier modeled on `Strata-Fast`'s commit-headroom rules:
/// distinguishes mild pressure (keep prefetch + 1 spare block alive) from
/// critical commit starvation (`< 1536 MiB` free commit or upload refusal).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureTier {
    Normal,
    Mild,
    Critical,
}

/// Current Windows system commit headroom, in bytes.
pub fn available_commit_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct PerformanceInformation {
            size: u32,
            commit_total: usize,
            commit_limit: usize,
            commit_peak: usize,
            physical_total: usize,
            physical_available: usize,
            system_cache: usize,
            kernel_total: usize,
            kernel_paged: usize,
            kernel_nonpaged: usize,
            page_size: usize,
            handle_count: u32,
            process_count: u32,
            thread_count: u32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32GetPerformanceInfo(info: *mut PerformanceInformation, size: u32) -> i32;
        }
        let mut info = std::mem::MaybeUninit::<PerformanceInformation>::zeroed();
        let size = std::mem::size_of::<PerformanceInformation>() as u32;
        if unsafe { K32GetPerformanceInfo(info.as_mut_ptr(), size) } != 0 {
            let info = unsafe { info.assume_init() };
            return Some(
                (info.commit_limit.saturating_sub(info.commit_total) as u64)
                    .saturating_mul(info.page_size as u64),
            );
        }
    }
    None
}

impl PressureTier {
    pub const CRITICAL_COMMIT_BYTES: u64 = 1536 * 1024 * 1024;
    pub const MILD_COMMIT_BYTES: u64 = 4096 * 1024 * 1024;

    pub fn from_available_commit(avail_commit_bytes: u64, upload_refused: bool) -> Self {
        if upload_refused || avail_commit_bytes < Self::CRITICAL_COMMIT_BYTES {
            Self::Critical
        } else if avail_commit_bytes < Self::MILD_COMMIT_BYTES {
            Self::Mild
        } else {
            Self::Normal
        }
    }

    /// Per-frame speculative staging admission cap (bytes). Required bake
    /// uploads bypass this cap (`None` = unlimited).
    pub fn speculative_staging_budget_bytes(self, is_required_bake: bool) -> Option<u64> {
        if is_required_bake {
            return None;
        }
        match self {
            Self::Normal => Some(64 * 1024 * 1024),
            Self::Mild => Some(32 * 1024 * 1024),
            Self::Critical => Some(16 * 1024 * 1024),
        }
    }

    /// Returns `true` when system commit headroom is in critical starvation
    /// (`< 1536 MiB` free commit or upload refusal).
    pub const fn critical_commit(avail_commit_bytes: u64, upload_refused: bool) -> bool {
        upload_refused || avail_commit_bytes < Self::CRITICAL_COMMIT_BYTES
    }

    /// Returns the active prefetch limit in bytes, keeping the `critical_commit()`
    /// throttle (`16 MiB`) active even when an explicit texture stage MB override
    /// is configured (4.10).
    pub fn prefetch_limit_bytes(self, explicit_stage_mb: Option<u64>) -> u64 {
        let base = match self {
            Self::Normal => 64 * 1024 * 1024,
            Self::Mild => 32 * 1024 * 1024,
            Self::Critical => 16 * 1024 * 1024,
        };
        match explicit_stage_mb {
            Some(mb) => {
                let requested = mb.saturating_mul(1024 * 1024);
                if matches!(self, Self::Critical) {
                    requested.min(base)
                } else {
                    requested
                }
            }
            None => base,
        }
    }
}

/// Default deferred resource-free delay in frames.
pub fn defer_free_frames_from_env() -> u64 {
    crate::envx::var("STRATA_DEFER_FREE_FRAMES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(2)
}

/// Defers freeing retired GPU resources by a configurable frame count (default `2`)
/// so recorded-but-unsubmitted command lists never reference freed descriptors/buffers (4.6).
#[derive(Debug)]
pub struct DeferredResourceFreeQueue<T> {
    defer_frames: u64,
    pending: Vec<(u64, T)>,
}

impl<T> Default for DeferredResourceFreeQueue<T> {
    fn default() -> Self {
        Self::new(defer_free_frames_from_env())
    }
}

impl<T> DeferredResourceFreeQueue<T> {
    pub fn new(defer_frames: u64) -> Self {
        Self {
            defer_frames,
            pending: Vec::new(),
        }
    }

    pub fn defer_frames(&self) -> u64 {
        self.defer_frames
    }

    pub fn enqueue(&mut self, retired_at_frame: u64, resource: T) {
        self.pending.push((retired_at_frame, resource));
    }

    /// Drains all resources whose retirement age has reached `defer_frames`.
    pub fn drain_ready(&mut self, current_frame: u64) -> Vec<T> {
        let mut ready = Vec::new();
        let mut keep = Vec::new();
        for (frame, res) in self.pending.drain(..) {
            if current_frame.saturating_sub(frame) >= self.defer_frames {
                ready.push(res);
            } else {
                keep.push((frame, res));
            }
        }
        self.pending = keep;
        ready
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

/// 500 ms pool-growth backoff after an allocation failure (`E_OUTOFMEMORY`),
/// preventing bursts of failing 64 MiB pool allocations while still allowing
/// reuse of already-allocated pool space.
#[derive(Debug)]
pub struct OomBackoff {
    cooldown: std::time::Duration,
    last_failure: Option<std::time::Instant>,
}

impl Default for OomBackoff {
    fn default() -> Self {
        Self::new(std::time::Duration::from_millis(500))
    }
}

impl OomBackoff {
    pub fn new(cooldown: std::time::Duration) -> Self {
        Self {
            cooldown,
            last_failure: None,
        }
    }

    pub fn record_failure(&mut self) {
        self.last_failure = Some(std::time::Instant::now());
    }

    pub fn can_grow(&self) -> bool {
        self.last_failure
            .is_none_or(|t| t.elapsed() >= self.cooldown)
    }
}

/// Snapshot of both `DEVICE_LOCAL` and shared/host-visible Vulkan heap budgets
/// plus OS physical/commit headroom.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeapBudgetSnapshot {
    pub device_local_used: u64,
    pub device_local_budget: u64,
    pub shared_used: u64,
    pub shared_budget: u64,
    pub os_commit_avail: Option<u64>,
    pub os_phys_avail: Option<u64>,
}

/// Share of a heap's size treated as the budget when `VK_EXT_memory_budget` is
/// missing or reports `0` for it (leaves room for the compositor/driver).
pub const UNREPORTED_BUDGET_PERCENT: u64 = 90;

/// Largest legacy BAR window (bytes) that is treated as an alias of VRAM, not extra memory.
const BAR_WINDOW_MAX_BYTES: u64 = 512 * 1024 * 1024;

/// A small `DEVICE_LOCAL` heap holding only host-visible types next to a much
/// larger device-local heap is the PCIe BAR window onto the same VRAM (NVIDIA /
/// AMD without ReBAR). Summing it would double count that memory.
fn is_bar_window_heap(mp: &ash::vk::PhysicalDeviceMemoryProperties, heap: usize) -> bool {
    use ash::vk;
    let n = (mp.memory_heap_count as usize).min(16);
    let h = mp.memory_heaps[heap];
    if heap >= n
        || !h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        || h.size > BAR_WINDOW_MAX_BYTES
    {
        return false;
    }
    let larger_local = (0..n).any(|o| {
        o != heap
            && mp.memory_heaps[o]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            && mp.memory_heaps[o].size / 4 > h.size
    });
    let mut types = 0;
    let all_host_visible = (0..(mp.memory_type_count as usize).min(32))
        .filter(|&t| mp.memory_types[t].heap_index as usize == heap)
        .all(|t| {
            types += 1;
            mp.memory_types[t]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        });
    larger_local && types > 0 && all_host_visible
}

impl HeapBudgetSnapshot {
    /// Builds a snapshot from a (possibly synthetic) heap table.
    ///
    /// `budget` is `(heap_budget, heap_usage)` from `VK_EXT_memory_budget`, or
    /// `None` when the extension is unavailable. Safe fallbacks: a heap without a
    /// reported budget gets [`UNREPORTED_BUDGET_PERCENT`] of its size, and usage
    /// falls back to the caller's own tracked bytes. Budgets are clamped to the
    /// heap size, BAR-window heaps are not double counted, and the Linux desktop
    /// headroom is applied exactly once here. OS headroom fields are left `None`.
    pub fn from_vk(
        mp: &ash::vk::PhysicalDeviceMemoryProperties,
        budget: Option<(&[u64; 16], &[u64; 16])>,
        own_device_local_used: u64,
        own_shared_used: u64,
    ) -> Self {
        use ash::vk;
        let mut snap = Self::default();
        let (mut dl_reported, mut sh_reported) = (false, false);
        for i in 0..(mp.memory_heap_count as usize).min(16) {
            let heap = mp.memory_heaps[i];
            let local = heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            if local && is_bar_window_heap(mp, i) {
                continue;
            }
            let reported = budget.filter(|(b, _)| b[i] != 0);
            let hb = reported.map_or(
                heap.size - heap.size / 100 * (100 - UNREPORTED_BUDGET_PERCENT),
                |(b, _)| b[i].min(heap.size),
            );
            let hu = budget.map_or(0, |(_, u)| u[i]);
            let (used, bud, rep) = if local {
                (
                    &mut snap.device_local_used,
                    &mut snap.device_local_budget,
                    &mut dl_reported,
                )
            } else {
                (
                    &mut snap.shared_used,
                    &mut snap.shared_budget,
                    &mut sh_reported,
                )
            };
            *used = used.saturating_add(hu);
            *bud = bud.saturating_add(hb);
            *rep |= reported.is_some() || hu != 0;
        }
        if !dl_reported {
            snap.device_local_used = snap.device_local_used.max(own_device_local_used);
        }
        if !sh_reported {
            snap.shared_used = snap.shared_used.max(own_shared_used);
        }
        snap.device_local_budget = apply_linux_vram_headroom(snap.device_local_budget);
        snap
    }

    /// Bytes this process may still place in device-local memory.
    pub fn device_local_headroom(&self) -> u64 {
        self.device_local_budget
            .saturating_sub(self.device_local_used)
    }
}

/// Reserves 1 GiB of desktop VRAM headroom on Linux so compositor/desktop
/// allocations are not starved.
pub fn apply_linux_vram_headroom(budget_bytes: u64) -> u64 {
    #[cfg(target_os = "linux")]
    {
        budget_bytes.saturating_sub(1 << 30)
    }
    #[cfg(not(target_os = "linux"))]
    {
        budget_bytes
    }
}

/// Queries OS `(available_physical_bytes, available_commit_bytes)` using
/// `GlobalMemoryStatusEx` on Windows.
pub fn os_memory_status() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 {
            return Some((st.ull_avail_phys, st.ull_avail_page_file));
        }
    }
    None
}

/// Hysteresis-based VRAM + shared-heap + OS-commit pressure guard:
/// enters `Mild` at 72% heap usage, releases back to `Normal` at 65%, and
/// enters `Critical` at 82% heap usage or `< 2.5 GiB` free OS commit.
#[derive(Debug, Clone, Copy)]
pub struct PressureGuard {
    tier: PressureTier,
}

impl Default for PressureGuard {
    fn default() -> Self {
        Self {
            tier: PressureTier::Normal,
        }
    }
}

impl PressureGuard {
    pub const EMERGENCY_COMMIT_BYTES: u64 = 2560 * 1024 * 1024; // 2.5 GiB

    pub fn tier(&self) -> PressureTier {
        self.tier
    }

    pub fn update(&mut self, snap: &HeapBudgetSnapshot) -> PressureTier {
        let ratio = |used: u64, budget: u64| -> f64 {
            if budget == 0 {
                0.0
            } else {
                used as f64 / budget as f64
            }
        };
        // `device_local_budget` already has the Linux headroom applied by whoever
        // built the snapshot ([`HeapBudgetSnapshot::from_vk`]); applying it here as
        // well would subtract it twice.
        let peak_ratio = ratio(snap.device_local_used, snap.device_local_budget)
            .max(ratio(snap.shared_used, snap.shared_budget));
        let commit_critical = snap
            .os_commit_avail
            .is_some_and(|c| c < Self::EMERGENCY_COMMIT_BYTES);

        self.tier = if commit_critical || peak_ratio >= 0.82 {
            PressureTier::Critical
        } else if peak_ratio >= 0.72 || (self.tier != PressureTier::Normal && peak_ratio >= 0.65) {
            PressureTier::Mild
        } else {
            PressureTier::Normal
        };
        self.tier
    }
}

/// Circuit breaker for repeated `vkAllocateMemory` OOM failures: retries with
/// 25 ms backoff up to 4 s, and trips after 32 consecutive OOMs instead of
/// deadlocking DWM.
#[derive(Debug, Clone)]
pub struct OomCircuitBreaker {
    consecutive_ooms: u32,
    /// When it last tripped: a tripped breaker lets one allocation through
    /// to the driver every [`Self::PROBE_EVERY`], so memory freed since
    /// (or a failure that was a passing one) ends it. Without the probe it
    /// never reset: no allocation was tried, so none could succeed.
    tripped_at: Option<std::time::Instant>,
    pub max_consecutive: u32,
    pub retry_step: std::time::Duration,
    pub max_retry_total: std::time::Duration,
}

impl Default for OomCircuitBreaker {
    fn default() -> Self {
        Self {
            consecutive_ooms: 0,
            tripped_at: None,
            max_consecutive: 32,
            retry_step: std::time::Duration::from_millis(25),
            max_retry_total: std::time::Duration::from_secs(4),
        }
    }
}

impl OomCircuitBreaker {
    pub const PROBE_EVERY: std::time::Duration = std::time::Duration::from_secs(2);

    pub fn record_success(&mut self) {
        self.consecutive_ooms = 0;
        self.tripped_at = None;
    }

    /// Records an OOM failure and returns `true` if the circuit breaker tripped.
    pub fn record_oom(&mut self) -> bool {
        self.consecutive_ooms = self.consecutive_ooms.saturating_add(1);
        let tripped = self.consecutive_ooms >= self.max_consecutive;
        if tripped {
            self.tripped_at = Some(std::time::Instant::now());
        }
        tripped
    }

    /// Whether allocations fail without asking the driver: tripped and no
    /// probe due ([`Self::PROBE_EVERY`] since it last tripped or probed).
    pub fn is_tripped(&mut self) -> bool {
        if self.consecutive_ooms < self.max_consecutive {
            return false;
        }
        match self.tripped_at {
            Some(at) if at.elapsed() < Self::PROBE_EVERY => true,
            _ => {
                // The probe: this one allocation goes to the driver.
                self.tripped_at = Some(std::time::Instant::now());
                false
            }
        }
    }

    pub fn consecutive_ooms(&self) -> u32 {
        self.consecutive_ooms
    }
}

/// Whether on-demand mip residency (`STRATA_LEVELS_ON_DEMAND=1`) is enabled.
pub fn levels_on_demand_enabled() -> bool {
    crate::envx::var("STRATA_LEVELS_ON_DEMAND").is_ok_and(|v| v == "1")
}

/// Dynamic render-target VRAM reserve: after 300 warmup frames, reserves
/// `max(observed_peak * 1.25, 384 MiB)` instead of a static 3 GiB reserve,
/// plus a world-texture working-set floor for 8 GB GPUs.
#[derive(Debug, Clone)]
pub struct DynamicRtReserve {
    pub warmup_frames: u64,
    pub min_reserve_bytes: u64,
    pub static_warmup_bytes: u64,
    frames: u64,
    peak_rt_bytes: u64,
}

impl Default for DynamicRtReserve {
    fn default() -> Self {
        Self {
            warmup_frames: 300,
            min_reserve_bytes: 384 * 1024 * 1024,
            static_warmup_bytes: 1024 * 1024 * 1024,
            frames: 0,
            peak_rt_bytes: 0,
        }
    }
}

impl DynamicRtReserve {
    pub fn observe_frame(&mut self, current_rt_bytes: u64) {
        self.frames += 1;
        if current_rt_bytes > self.peak_rt_bytes {
            self.peak_rt_bytes = current_rt_bytes;
        }
    }

    pub fn reserve_bytes(&self) -> u64 {
        if self.frames < self.warmup_frames {
            self.static_warmup_bytes
        } else {
            let scaled = self.peak_rt_bytes.saturating_mul(5) / 4;
            scaled.max(self.min_reserve_bytes)
        }
    }

    /// Protects a world-texture working-set floor on 8 GB GPUs.
    pub fn world_texture_floor(vram_bytes: u64) -> u64 {
        if vram_bytes <= 8u64 << 30 {
            (vram_bytes / 4).min(1536 * 1024 * 1024)
        } else {
            2048 * 1024 * 1024
        }
    }

    /// Transient RT lazy sparse chunk size (16 MiB) and overflow chunk size (4 MiB).
    pub const TRANSIENT_RT_SPARSE_CHUNK: u64 = 16 * 1024 * 1024;
    pub const TRANSIENT_RT_OVERFLOW_CHUNK: u64 = 4 * 1024 * 1024;
}

/// Low-memory profile policy (`Standard` / `Light` / `VeryLight`) for 4 GB VRAM / 16 GB RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryProfilePolicy {
    pub bc_mip_cap_px: u32,
    pub pool_block_bytes: u64,
    pub idle_trim_secs: u64,
    pub vram_stepdown_pct: u8,
    pub skip_ui_stepdown: bool,
}

impl MemoryProfilePolicy {
    pub const fn for_profile(profile_level: u8) -> Self {
        match profile_level {
            1 => Self {
                bc_mip_cap_px: 512,
                pool_block_bytes: 4 * 1024 * 1024,
                idle_trim_secs: 15,
                vram_stepdown_pct: 90,
                skip_ui_stepdown: true,
            },
            2 => Self {
                bc_mip_cap_px: 256,
                pool_block_bytes: 4 * 1024 * 1024,
                idle_trim_secs: 8,
                vram_stepdown_pct: 85,
                skip_ui_stepdown: true,
            },
            _ => Self {
                bc_mip_cap_px: 0,
                pool_block_bytes: 16 * 1024 * 1024,
                idle_trim_secs: 30,
                vram_stepdown_pct: 95,
                skip_ui_stepdown: true,
            },
        }
    }

    /// Auto-select a memory profile from usable VRAM in GiB (4 / 8 / 16+ GB tiers).
    pub const fn for_vram_gib(vram_gib: u32) -> Self {
        if vram_gib <= 4 {
            Self::for_profile(2)
        } else if vram_gib <= 8 {
            Self::for_profile(1)
        } else {
            Self::for_profile(0)
        }
    }
}

/// Physical RAM age ladder (Item 32): scales idle cache retention dynamically
/// by free physical RAM (`>=12 GiB -> 300s`, `4-12 GiB -> 10s`, `2-4 GiB -> 5s`, `<2 GiB -> 2s`).
pub const fn physical_ram_idle_retention_secs(free_ram_gib: u64) -> u64 {
    if free_ram_gib >= 12 {
        300
    } else if free_ram_gib >= 4 {
        10
    } else if free_ram_gib >= 2 {
        5
    } else {
        2
    }
}

/// Active VRAM eviction policy (Item 32): evicts coldest plain textures
/// (`>= 3` frames and `>= 1 s` idle, RTs/depth/UAVs last) down to 80-85% budget,
/// backing off for 15 s if `>= 20%` of evicted textures fault back in.
#[derive(Debug, Clone, Copy)]
pub struct VramEvictionPolicy {
    pub min_idle_frames: u64,
    pub min_idle_secs: u64,
    pub target_budget_pct: u32,
    pub thrash_refault_pct: u32,
    pub thrash_backoff_secs: u64,
}

impl Default for VramEvictionPolicy {
    fn default() -> Self {
        Self {
            min_idle_frames: 3,
            min_idle_secs: 1,
            target_budget_pct: 82,
            thrash_refault_pct: 20,
            thrash_backoff_secs: 15,
        }
    }
}

impl VramEvictionPolicy {
    pub const fn should_backoff(&self, evicted: u64, refaulted: u64) -> bool {
        evicted > 0
            && refaulted.saturating_mul(100)
                >= evicted.saturating_mul(self.thrash_refault_pct as u64)
    }
}

/// Pre-reserved non-allocating OOM crash buffer (`LastWords`, Item 40).
pub struct LastWords {
    buf: [u8; 512],
    len: usize,
}

impl Default for LastWords {
    fn default() -> Self {
        Self {
            buf: [0u8; 512],
            len: 0,
        }
    }
}

impl LastWords {
    pub fn record_no_alloc(&mut self, msg: &str) {
        let bytes = msg.as_bytes();
        let n = bytes.len().min(self.buf.len());
        self.buf[..n].copy_from_slice(&bytes[..n]);
        self.len = n;
    }

    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

// ============================================================================
// Query Heaps (Occlusion, Timestamp, Pipeline Statistics)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryHeapKind {
    Occlusion,
    BinaryOcclusion,
    Timestamp,
    PipelineStatistics,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineStats {
    pub ia_vertices: u64,
    pub ia_primitives: u64,
    pub vs_invocations: u64,
    pub gs_invocations: u64,
    pub gs_primitives: u64,
    pub ps_invocations: u64,
    pub cs_invocations: u64,
}

#[derive(Debug, Clone)]
pub struct QueryHeap {
    pub id: u64,
    pub kind: QueryHeapKind,
    pub values: Vec<u64>,
    pub stats: Vec<PipelineStats>,
    pub active: Vec<bool>,
}

impl QueryHeap {
    pub fn new(id: u64, kind: QueryHeapKind, count: usize) -> Self {
        Self {
            id,
            kind,
            values: vec![0; count],
            stats: if kind == QueryHeapKind::PipelineStatistics {
                vec![PipelineStats::default(); count]
            } else {
                Vec::new()
            },
            active: vec![false; count],
        }
    }

    pub fn begin(&mut self, index: usize) {
        if let Some(a) = self.active.get_mut(index) {
            *a = true;
        }
    }

    pub fn end(&mut self, index: usize, value: u64) {
        if let Some(a) = self.active.get_mut(index) {
            *a = false;
        }
        if let Some(v) = self.values.get_mut(index) {
            *v = match self.kind {
                QueryHeapKind::BinaryOcclusion => u64::from(value > 0),
                _ => value,
            };
        }
    }

    /// Resolve `[start..start+count]` query results into little-endian bytes for title readback.
    pub fn resolve_bytes(&self, start: usize, count: usize) -> Vec<u8> {
        let end = (start + count).min(self.values.len());
        let mut out = Vec::with_capacity((end.saturating_sub(start)) * 8);
        for &v in &self.values[start..end] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_refuses_overflowing_and_over_budget_requests_without_panicking() {
        let mut mgr = ResidencyManager::new(1000);
        assert!(mgr.reserve(u64::MAX).is_none());
        assert!(mgr.reserve(1001).is_none());
        let r = mgr.reserve(600).expect("fits");
        assert!(mgr.reserve(500).is_none());
        assert!(mgr.release_reservation(r));
        assert!(mgr.reserve(1000).is_some());
    }

    #[test]
    fn sparse_tiles_residency_and_queries_work() {
        let mut tiles = SparseTileTable::default();
        let coord = TileCoord {
            resource_id: 1,
            subresource: 0,
            x: 2,
            y: 3,
            z: 0,
        };
        tiles.update_tile(
            coord,
            Some(TileBinding {
                heap_id: 9,
                heap_tile_offset: 12,
            }),
        );
        assert_eq!(tiles.lookup(coord).unwrap().heap_tile_offset, 12);

        let mut res = ResidencyManager::new(1024);
        res.register(1, 512, 1);
        assert!(res.is_resident(1));
        assert!(!res.over_budget());
        res.evict(1);
        assert!(!res.is_resident(1));

        let mut qh = QueryHeap::new(1, QueryHeapKind::Timestamp, 8);
        qh.end(2, 123_456);
        let resolved = qh.resolve_bytes(2, 1);
        assert_eq!(u64::from_le_bytes(resolved.try_into().unwrap()), 123_456);
    }

    #[test]
    fn pressure_guard_hysteresis_and_oom_circuit_breaker() {
        let mut guard = PressureGuard::default();
        assert_eq!(guard.tier(), PressureTier::Normal);

        // 72% enters Mild.
        let mild = HeapBudgetSnapshot {
            device_local_used: 720,
            device_local_budget: 1000,
            ..Default::default()
        };
        assert_eq!(guard.update(&mild), PressureTier::Mild);

        // 68% stays Mild (hysteresis releases only below 65%).
        let still_mild = HeapBudgetSnapshot {
            device_local_used: 680,
            device_local_budget: 1000,
            ..Default::default()
        };
        assert_eq!(guard.update(&still_mild), PressureTier::Mild);

        // 64% returns to Normal.
        let normal = HeapBudgetSnapshot {
            device_local_used: 640,
            device_local_budget: 1000,
            ..Default::default()
        };
        assert_eq!(guard.update(&normal), PressureTier::Normal);

        // 82% or < 2.5 GiB commit enters Critical.
        let crit = HeapBudgetSnapshot {
            device_local_used: 820,
            device_local_budget: 1000,
            ..Default::default()
        };
        assert_eq!(guard.update(&crit), PressureTier::Critical);

        let low_commit = HeapBudgetSnapshot {
            device_local_used: 100,
            device_local_budget: 1000,
            os_commit_avail: Some(PressureGuard::EMERGENCY_COMMIT_BYTES - 1),
            ..Default::default()
        };
        assert_eq!(guard.update(&low_commit), PressureTier::Critical);

        // Circuit breaker trips at 32 consecutive OOMs and resets on success.
        let mut breaker = OomCircuitBreaker::default();
        for _ in 0..31 {
            assert!(!breaker.record_oom());
        }
        assert!(breaker.record_oom());
        assert!(breaker.is_tripped());
        breaker.record_success();
        assert!(!breaker.is_tripped());

        // Tripped, it lets one allocation through once a probe is due.
        for _ in 0..32 {
            breaker.record_oom();
        }
        assert!(breaker.is_tripped());
        breaker.tripped_at = Some(std::time::Instant::now() - OomCircuitBreaker::PROBE_EVERY);
        assert!(!breaker.is_tripped(), "the probe goes to the driver");
        assert!(breaker.is_tripped(), "then it waits again");
    }

    #[test]
    fn dynamic_rt_reserve_and_world_texture_floor() {
        let mut rt = DynamicRtReserve::default();
        // Before 300 frames, reserve stays at default floor.
        for _ in 0..300 {
            rt.observe_frame(512 * 1024 * 1024);
        }
        // After 300 frames: peak (512 MiB) + 25% = 640 MiB (>= 384 MiB floor).
        assert_eq!(rt.reserve_bytes(), 640 * 1024 * 1024);

        assert!(DynamicRtReserve::world_texture_floor(8u64 << 30) <= 1536 * 1024 * 1024);
        assert_eq!(
            DynamicRtReserve::world_texture_floor(16u64 << 30),
            2048 * 1024 * 1024
        );
    }

    #[test]
    fn wave_residency_bitset_tracks_and_drains_on_wave_boundary() {
        let bits = WaveResidencyBitset::new(4, RESIDENCY_WAVE_TICKS);
        assert!(bits.mark_seen(5));
        assert!(!bits.mark_seen(5));
        assert!(bits.mark_seen(130));
        assert!(bits.is_seen(5));
        assert!(bits.is_seen(130));
        assert!(!bits.is_seen(6));

        for _ in 0..(RESIDENCY_WAVE_TICKS - 1) {
            assert!(bits.advance_tick().is_none());
        }
        let drained = bits
            .advance_tick()
            .expect("wave boundary drains seen pages");
        assert_eq!(drained, vec![5, 130]);
        assert!(!bits.is_seen(5));
        assert!(!bits.is_seen(130));
    }

    #[test]
    fn deferred_free_critical_prefetch_and_mapped_tile_accounting() {
        let mut defer_q = DeferredResourceFreeQueue::new(2);
        defer_q.enqueue(10, "buf_a");
        assert!(defer_q.drain_ready(11).is_empty());
        assert_eq!(defer_q.drain_ready(12), vec!["buf_a"]);

        // 4.10: critical_commit keeps prefetch_limit active even with explicit stage MB.
        assert_eq!(
            PressureTier::Critical.prefetch_limit_bytes(Some(128)),
            16 * 1024 * 1024
        );
        assert_eq!(
            PressureTier::Normal.prefetch_limit_bytes(Some(128)),
            128 * 1024 * 1024
        );

        // 4.9: mapped tile byte accounting for levels-on-demand.
        let mut rm = ResidencyManager::new(16 * 1024 * 1024);
        rm.register_sparse_mapped(1, 2 * 1024 * 1024, 1);
        assert_eq!(rm.resident_bytes, 2 * 1024 * 1024);
        assert_eq!(rm.card_bytes(1), 2 * 1024 * 1024);
        assert_eq!(rm.given_bytes(1), 2 * 1024 * 1024);
        assert!(rm.update_mapped_tile_bytes(1, 5 * 1024 * 1024));
        assert_eq!(rm.resident_bytes, 5 * 1024 * 1024);
        assert_eq!(rm.card_bytes(1), 5 * 1024 * 1024);
        assert_eq!(rm.total_card_bytes(), 5 * 1024 * 1024);
    }

    #[test]
    fn shared_memory_guard_and_orphaned_placed_texture_eviction() {
        let guard = SharedMemoryGuard::default();
        let budget = 100 * 1024 * 1024 * 1024u64; // divisible by 100
        let normal = guard.action(budget * 70 / 100, budget);
        assert_eq!(normal.pressure, SharedMemoryPressure::Normal);
        assert_eq!(normal.bury_lag, 3);
        assert!(!normal.flush_retired_buffers);

        let pressured = guard.action(budget * 80 / 100, budget);
        assert_eq!(pressured.pressure, SharedMemoryPressure::Pressured);
        assert_eq!(pressured.bury_lag, 0);
        assert!(pressured.flush_retired_buffers);
        assert!(pressured.trim_scratch_pools);

        let critical = guard.action(budget * 88 / 100, budget);
        assert_eq!(critical.pressure, SharedMemoryPressure::Critical);
        assert_eq!(critical.bury_lag, 0);

        let mut rm = ResidencyManager::new(64 * 1024 * 1024);
        rm.register(10, 8 * 1024 * 1024, 1);
        rm.register(11, 4 * 1024 * 1024, 1);
        rm.orphan_tracker.mark_orphaned(10, 8 * 1024 * 1024, 100);
        rm.orphan_tracker.mark_orphaned(11, 4 * 1024 * 1024, 100);
        assert!(rm.orphan_tracker.rebind_backing(11));

        assert!(rm.evict_orphaned_placed_textures(104).is_empty());
        let evicted = rm.evict_orphaned_placed_textures(105);
        assert_eq!(evicted, vec![10]);
        assert!(!rm.is_resident(10));
        assert!(rm.is_resident(11));
        assert_eq!(rm.card_bytes(10), 0);
        assert_eq!(rm.card_bytes(11), 4 * 1024 * 1024);
    }
}

// ============================================================================
// 4.12 Target VRAM Room Reservation & Settle Timer
// (`STRATA_CARD_ROOM_FOR_TARGETS_MB`, `STRATA_CARD_ROOM_FOR_TARGETS_SETTLE_MS`)
// ============================================================================

/// Reserves VRAM headroom for render targets and delays release via a settle timer (`4.12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetVramRoomReservation {
    pub reserve_bytes: u64,
    pub settle_ms: u64,
    last_target_alloc_ms: Option<u64>,
}

impl Default for TargetVramRoomReservation {
    fn default() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }
}

impl TargetVramRoomReservation {
    pub fn parse_from<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let mb = get("STRATA_CARD_ROOM_FOR_TARGETS_MB")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256);
        let settle_ms = get("STRATA_CARD_ROOM_FOR_TARGETS_SETTLE_MS")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(5_000);
        Self {
            reserve_bytes: mb.saturating_mul(1024 * 1024),
            settle_ms,
            last_target_alloc_ms: None,
        }
    }

    /// Notes a render-target allocation at timestamp `now_ms`.
    pub fn note_target_activity(&mut self, now_ms: u64) {
        self.last_target_alloc_ms = Some(now_ms);
    }

    /// Returns the currently active reserved bytes for render targets at `now_ms`.
    /// Once `settle_ms` have elapsed with no new target allocations, reservation settles to 0.
    pub fn active_reserved_bytes(&self, now_ms: u64) -> u64 {
        if self.reserve_bytes == 0 {
            return 0;
        }
        match self.last_target_alloc_ms {
            None => self.reserve_bytes,
            Some(last) => {
                if now_ms.saturating_sub(last) >= self.settle_ms {
                    0
                } else {
                    self.reserve_bytes
                }
            }
        }
    }

    /// Effective non-target VRAM budget after subtracting active target reservation.
    pub fn effective_non_target_budget(&self, total_vram_budget: u64, now_ms: u64) -> u64 {
        total_vram_budget.saturating_sub(self.active_reserved_bytes(now_ms))
    }
}

// ============================================================================
// 4.13 Physical RAM Pressure-Based Residency
// (`STRATA_PRESSURE_FREE_MB`, `STRATA_PRESSURE_PHYSICAL`)
// ============================================================================

/// Physical RAM pressure-based residency controller (`4.13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalRamPressurePolicy {
    pub use_physical: bool,
    pub target_free_bytes: u64,
}

impl Default for PhysicalRamPressurePolicy {
    fn default() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }
}

impl PhysicalRamPressurePolicy {
    pub fn parse_from<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let use_physical = get("STRATA_PRESSURE_PHYSICAL")
            .is_none_or(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"));
        let free_mb = get("STRATA_PRESSURE_FREE_MB")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024);
        Self {
            use_physical,
            target_free_bytes: free_mb.saturating_mul(1024 * 1024),
        }
    }

    /// Computes how many bytes should be trimmed given current free physical RAM
    /// (when `use_physical`) or commit headroom (`avail_commit_bytes`).
    pub fn trim_deficit_bytes(&self, avail_phys_bytes: u64, avail_commit_bytes: u64) -> u64 {
        let avail = if self.use_physical {
            avail_phys_bytes
        } else {
            avail_commit_bytes
        };
        self.target_free_bytes.saturating_sub(avail)
    }

    pub fn is_under_pressure(&self, avail_phys_bytes: u64, avail_commit_bytes: u64) -> bool {
        self.trim_deficit_bytes(avail_phys_bytes, avail_commit_bytes) > 0
    }
}

#[cfg(test)]
mod target_room_and_pressure_tests {
    use super::*;

    #[test]
    fn target_vram_room_reservation_and_settle_timer() {
        let mut res = TargetVramRoomReservation::parse_from(|k| match k {
            "STRATA_CARD_ROOM_FOR_TARGETS_MB" => Some("512".into()),
            "STRATA_CARD_ROOM_FOR_TARGETS_SETTLE_MS" => Some("2000".into()),
            _ => None,
        });
        let total = 8 * 1024 * 1024 * 1024u64;
        res.note_target_activity(1000);
        assert_eq!(res.active_reserved_bytes(2500), 512 * 1024 * 1024);
        assert_eq!(
            res.effective_non_target_budget(total, 2500),
            total - 512 * 1024 * 1024
        );
        // After settle timer expires (1000 + 2000 = 3000)
        assert_eq!(res.active_reserved_bytes(3000), 0);
        assert_eq!(res.effective_non_target_budget(total, 3000), total);
    }

    #[test]
    fn physical_ram_pressure_policy_computes_deficit() {
        let pol = PhysicalRamPressurePolicy::parse_from(|k| match k {
            "STRATA_PRESSURE_FREE_MB" => Some("2048".into()),
            "STRATA_PRESSURE_PHYSICAL" => Some("1".into()),
            _ => None,
        });
        assert!(pol.use_physical);
        assert_eq!(
            pol.trim_deficit_bytes(1536 * 1024 * 1024, 8192 * 1024 * 1024),
            512 * 1024 * 1024
        );
        assert!(!pol.is_under_pressure(3072 * 1024 * 1024, 512 * 1024 * 1024));
    }
}

#[cfg(test)]
mod duplicate_residency_and_prospective_budget_tests {
    use super::*;

    #[test]
    fn owned_accounting_follows_resize_owner_and_residency_transitions() {
        use crate::procmem::MemBucket;
        use crate::vram_ledger::VramOwner::{TextureStream, WindowPool};
        let mut mgr = ResidencyManager::new(1024);
        mgr.register_owned(1, TextureStream, 500, 1);
        mgr.register_owned(1, TextureStream, 200, 2);
        assert_eq!(
            mgr.ledger.owner_stats(TextureStream).dedicated_vram_bytes,
            200
        );
        assert_eq!(mgr.ledger.owner_stats(TextureStream).allocation_count, 1);
        assert_eq!(mgr.procmem.usage(MemBucket::UploadHeap).live_bytes, 200);
        mgr.register_owned(1, WindowPool, 300, 3);
        assert_eq!(
            mgr.ledger.owner_stats(TextureStream).dedicated_vram_bytes,
            0
        );
        assert_eq!(mgr.ledger.owner_stats(WindowPool).dedicated_vram_bytes, 300);
        assert!(mgr.update_mapped_tile_bytes(1, 100));
        assert_eq!(mgr.procmem.usage(MemBucket::UploadHeap).live_bytes, 100);
        assert!(mgr.make_resident(1, 4));
        assert!(mgr.evict(1));
        assert_eq!(mgr.ledger.total_dedicated_bytes(), 100);
        assert!(mgr.evict(1));
        assert_eq!(mgr.ledger.total_dedicated_bytes(), 0);
        assert_eq!(mgr.procmem.usage(MemBucket::UploadHeap).live_bytes, 0);
        assert!(mgr.make_resident(1, 5));
        assert_eq!(mgr.ledger.owner_stats(WindowPool).dedicated_vram_bytes, 100);
        assert_eq!(mgr.resident_bytes, mgr.ledger.total_dedicated_bytes());
    }

    #[test]
    fn reservations_count_against_budget_and_roll_back() {
        use crate::vram_ledger::VramOwner::TextureStream;
        let mut mgr = ResidencyManager::new(1000);
        mgr.register_owned(1, TextureStream, 400, 1);
        let a = mgr.reserve(300).expect("fits");
        // A concurrent reserver sees the first reservation.
        assert!(mgr.reserve(301).is_none());
        assert!(!mgr.can_speculative_allocate(301));
        let b = mgr.reserve(300).expect("exactly fits");
        assert_eq!(mgr.reserved_bytes(), 600);
        assert!(mgr.reserve(u64::MAX).is_none());
        // Failed allocation rolls back; the budget is available again.
        assert!(mgr.release_reservation(b));
        assert_eq!(mgr.reserved_bytes(), 300);
        // Commit registers the actual (aligned) size and frees the hold.
        assert!(mgr.commit_reservation(a, 2, TextureStream, 320, 2));
        assert_eq!(mgr.reserved_bytes(), 0);
        assert_eq!(mgr.resident_bytes, 720);
        assert_eq!(mgr.ledger.total_dedicated_bytes(), 720);
        // Stale or foreign reservations are refused and register nothing.
        let forged = ResidencyReservation {
            id: u64::MAX,
            bytes: 10,
        };
        assert!(!mgr.commit_reservation(forged, 3, TextureStream, 10, 3));
        assert!(!mgr.is_known(3));
        assert!(mgr.accounting_consistent());
    }

    #[test]
    fn reservation_commit_enforces_actual_size_and_manager_ownership() {
        use crate::vram_ledger::VramOwner::TextureStream;
        let mut a = ResidencyManager::new(100);
        let mut b = ResidencyManager::new(100);
        a.register_owned(1, TextureStream, 60, 0);
        let foreign = a.reserve(20).unwrap();
        let local = b.reserve(20).unwrap();
        assert!(!b.release_reservation(foreign));
        assert_eq!(b.reserved_bytes(), 20);
        assert!(b.release_reservation(local));
        let r = a.reserve(20).unwrap();
        assert!(!a.commit_reservation(r, 2, TextureStream, 21, 1));
        assert_eq!(a.resident_bytes, 60);
        assert_eq!(a.reserved_bytes(), 20);
        // Replacing an existing object counts only the new size.
        let r = a.reserve(20).unwrap();
        assert!(a.commit_reservation(r, 1, TextureStream, 80, 2));
        assert_eq!(a.resident_bytes, 80);
        assert!(a.accounting_consistent());
    }

    #[test]
    fn eviction_to_budget_and_unregister_keep_ledgers_in_step() {
        use crate::vram_ledger::VramOwner::{TextureStream, WindowPool};
        let mut mgr = ResidencyManager::new(1000);
        mgr.register_owned(1, TextureStream, 400, 1);
        mgr.register_owned(2, WindowPool, 400, 5);
        mgr.register_owned(3, TextureStream, 400, 9);
        assert!(mgr.over_budget());
        // Nothing idle long enough: stays over budget, evicts nothing.
        assert!(mgr.evict_to_budget(100, 10).is_empty());
        let evicted = mgr.evict_to_budget(1, 10);
        assert_eq!(evicted.len(), 1);
        assert!(!mgr.over_budget());
        assert!(mgr.accounting_consistent());
        assert_eq!(mgr.ledger.total_dedicated_bytes(), 800);
        // A held reservation pushes further eviction.
        let r = mgr.reserve(0).unwrap();
        assert!(mgr.release_reservation(r));
        // Shrinking a resident object reconciles every total.
        mgr.register_owned(3, TextureStream, 100, 11);
        assert_eq!(mgr.resident_bytes, 500);
        assert_eq!(mgr.ledger.total_dedicated_bytes(), 500);
        for id in [1, 2, 3] {
            mgr.unregister(id);
        }
        assert!(!mgr.unregister(3));
        assert_eq!(mgr.resident_bytes, 0);
        assert_eq!(mgr.ledger.total_dedicated_bytes(), 0);
        assert_eq!(
            mgr.procmem
                .usage(crate::procmem::MemBucket::UploadHeap)
                .live_bytes,
            0
        );
        assert!(mgr.accounting_consistent());
    }

    #[test]
    fn duplicate_registration_does_not_double_count_and_prospective_budget_checks_request() {
        let mut mgr = ResidencyManager::new(1024);
        mgr.register(1, 512, 1);
        assert_eq!(mgr.resident_bytes, 512);

        // Duplicate registration of same id & size must not add 512 again.
        mgr.register(1, 512, 2);
        assert_eq!(mgr.resident_bytes, 512);

        // Re-registration with larger size adjusts by delta only.
        mgr.register(1, 768, 3);
        assert_eq!(mgr.resident_bytes, 768);

        // Prospective budget check must include requested bytes.
        assert!(mgr.can_speculative_allocate(256));
        assert!(!mgr.can_speculative_allocate(257));
        assert!(!mgr.can_speculative_allocate(u64::MAX));

        // Eviction returns resident_bytes to 0.
        assert!(mgr.evict(1));
        assert_eq!(mgr.resident_bytes, 0);
    }

    fn budget_arrays(entries: &[(usize, u64, u64)]) -> ([u64; 16], [u64; 16]) {
        let (mut b, mut u) = ([0u64; 16], [0u64; 16]);
        for &(i, bud, used) in entries {
            b[i] = bud;
            u[i] = used;
        }
        (b, u)
    }

    #[test]
    fn heap_snapshot_dedups_bar_window_and_clamps_budget() {
        use crate::memory::fake_heaps::*;
        let mp = nvidia_no_rebar();
        // Heap 2 is the 246 MiB BAR window onto VRAM and must not be summed.
        let (b, u) = budget_arrays(&[
            (0, 20 * GIB, 3 * GIB),
            (1, 12 * GIB, GIB),
            (2, 200 * MIB, 0),
        ]);
        let snap = HeapBudgetSnapshot::from_vk(&mp, Some((&b, &u)), 0, 0);
        assert_eq!(
            snap.device_local_budget,
            apply_linux_vram_headroom(8 * GIB),
            "clamped to heap size"
        );
        assert_eq!(snap.device_local_used, 3 * GIB);
        assert_eq!(snap.shared_budget, 12 * GIB);
        assert_eq!(snap.shared_used, GIB);
        assert_eq!(
            snap.device_local_headroom(),
            snap.device_local_budget - 3 * GIB
        );
    }

    #[test]
    fn heap_snapshot_falls_back_without_budget_extension_or_zero_budget() {
        use crate::memory::fake_heaps::*;
        let mp = arc_rebar();
        let snap = HeapBudgetSnapshot::from_vk(&mp, None, 5 * GIB, 7 * GIB);
        assert_eq!(
            snap.device_local_budget,
            apply_linux_vram_headroom(
                16 * GIB - 16 * GIB / 100 * (100 - UNREPORTED_BUDGET_PERCENT)
            )
        );
        assert_eq!(
            snap.device_local_used,
            5 * GIB,
            "own tracking stands in for usage"
        );
        assert_eq!(snap.shared_used, 7 * GIB);
        // Zero budget for the device-local heap only: that heap falls back, shared is honored.
        let (b, u) = budget_arrays(&[(1, 10 * GIB, 0)]);
        let snap = HeapBudgetSnapshot::from_vk(&mp, Some((&b, &u)), GIB, 0);
        assert!(snap.device_local_budget > 0);
        assert_eq!(snap.device_local_used, GIB);
        assert_eq!(snap.shared_budget, 10 * GIB);
        // Fallback budgets keep PressureGuard live (no divide-by-zero "never pressured").
        let mut guard = PressureGuard::default();
        let busy = HeapBudgetSnapshot::from_vk(&mp, None, 15 * GIB, 0);
        assert_eq!(guard.update(&busy), PressureTier::Critical);
    }

    #[test]
    fn unified_memory_snapshot_has_no_shared_pool() {
        use crate::memory::fake_heaps::*;
        let snap = HeapBudgetSnapshot::from_vk(&igpu(), None, GIB, 0);
        assert_eq!(snap.shared_budget, 0);
        assert!(snap.device_local_budget > 0);
        assert_eq!(snap.device_local_used, GIB);
        // Corrupt heap counts cannot index out of range.
        let mut mp = igpu();
        mp.memory_heap_count = 99;
        let _ = HeapBudgetSnapshot::from_vk(&mp, None, 0, 0);
    }

    #[test]
    fn pressure_eviction_orders_by_priority_then_lru_and_stops_at_target() {
        let mut mgr = ResidencyManager::new(1000);
        mgr.register_with_priority(1, 300, 10, 200); // high priority, old
        mgr.register_with_priority(2, 300, 50, 64); // low priority, newer
        mgr.register_with_priority(3, 300, 20, 64); // low priority, older
        mgr.register_with_priority(4, 100, 99, 64); // used this frame
        assert_eq!(mgr.resident_bytes, 1000);
        // Normal pressure at exactly budget: nothing to do.
        assert!(
            mgr.evict_under_pressure(PressureTier::Normal, 5, 100)
                .is_empty()
        );
        // Mild: target 900 -> evict one object; low priority + oldest (3) first.
        assert_eq!(
            mgr.evict_under_pressure(PressureTier::Mild, 5, 100),
            vec![3]
        );
        assert_eq!(mgr.resident_bytes, 700);
        // Critical: target 800 already met -> nothing evicted.
        assert!(
            mgr.evict_under_pressure(PressureTier::Critical, 5, 100)
                .is_empty()
        );
        // Shrink budget; critical evicts further, sparing the object used this frame.
        assert!(mgr.set_budget(300));
        let ev = mgr.evict_under_pressure(PressureTier::Critical, 5, 99);
        assert_eq!(ev, vec![2, 1]);
        assert!(mgr.is_resident(4) && mgr.accounting_consistent());
        assert!(!mgr.set_budget(0), "zero budget is rejected");
        assert_eq!(mgr.budget_bytes, 300);
    }

    #[test]
    fn pressure_eviction_respects_reservations_and_huge_budgets() {
        let mut mgr = ResidencyManager::new(u64::MAX);
        mgr.register(1, 10, 0);
        assert!(
            mgr.evict_under_pressure(PressureTier::Critical, 0, 5)
                .is_empty()
        );
        let mut mgr = ResidencyManager::new(100);
        mgr.register(1, 60, 0);
        let r = mgr.reserve(40).unwrap();
        // 60 resident + 40 reserved = 100; Mild target 90 requires evicting 1.
        assert_eq!(mgr.evict_under_pressure(PressureTier::Mild, 0, 10), vec![1]);
        assert!(mgr.release_reservation(r));
        assert!(mgr.accounting_consistent());
    }

    #[test]
    fn cached_budget_snapshot_and_4class_eviction_order() {
        assert_eq!(
            card_budget_override_from(|k| (k == "STRATA_CARD_BUDGET").then(|| "8G".into())),
            Some(8 * 1024 * 1024 * 1024)
        );
        assert_eq!(
            card_budget_override_from(|k| (k == "STRATA_CARD_BUDGET").then(|| "4096".into())),
            Some(4096 * 1024 * 1024)
        );
        // Margin is max(budget/16, 256 MiB).
        assert_eq!(
            card_budget_safety_margin(2 * 1024 * 1024 * 1024),
            256 * 1024 * 1024
        );
        assert_eq!(
            card_budget_safety_margin(16 * 1024 * 1024 * 1024),
            1024 * 1024 * 1024
        );

        let mut cache = CachedBudgetSnapshot::new(Some(6 * 1024 * 1024 * 1024));
        let mut calls = 0u32;
        let t0 = std::time::Instant::now();
        let make_snap = |c: &mut u32| {
            *c += 1;
            HeapBudgetSnapshot {
                device_local_budget: 12 * 1024 * 1024 * 1024,
                device_local_used: 2 * 1024 * 1024 * 1024,
                ..Default::default()
            }
        };
        let s1 = cache.get_or_refresh(10, false, t0, || make_snap(&mut calls));
        assert_eq!(s1.device_local_budget, 6 * 1024 * 1024 * 1024);
        assert_eq!(calls, 1);
        // Same frame hits cache.
        let _ = cache.get_or_refresh(10, false, t0, || make_snap(&mut calls));
        assert_eq!(calls, 1);
        // During loading, within 50ms hits cache; after 50ms refreshes.
        let _ = cache.get_or_refresh(10, true, t0 + std::time::Duration::from_millis(20), || {
            make_snap(&mut calls)
        });
        assert_eq!(calls, 1);
        let _ = cache.get_or_refresh(10, true, t0 + std::time::Duration::from_millis(60), || {
            make_snap(&mut calls)
        });
        assert_eq!(calls, 2);

        // 4-class eviction order: Cache -> Placeable (demote Tier 2 -> Tier 1) -> TitleDemand, sparing Required.
        let gib = 1024 * 1024 * 1024;
        let mut mgr = ResidencyManager::new(gib);
        mgr.register_classified(1, EvictionClass::Required, 300 << 20, 0);
        mgr.register_classified(2, EvictionClass::TitleDemand, 300 << 20, 0);
        mgr.register_classified(3, EvictionClass::Placeable, 300 << 20, 0);
        mgr.register_classified(4, EvictionClass::Cache, 300 << 20, 0);
        // Budget = 1 GiB -> margin = 256 MiB -> target = 768 MiB. Resident = 1200 MiB.
        // Evicting 4 (Cache, 300M) -> 900M, then 3 (Placeable, 300M) -> 600M <= 768M.
        let plan = mgr.evict_by_4class(gib, 10, 1);
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].id, 4);
        assert_eq!(plan[0].class, EvictionClass::Cache);
        assert!(!plan[0].demote_tier2_to_tier1);
        assert_eq!(plan[1].id, 3);
        assert_eq!(plan[1].class, EvictionClass::Placeable);
        assert!(plan[1].demote_tier2_to_tier1);
        assert!(mgr.is_resident(1));
        assert!(mgr.is_resident(2));

        // Verify live `give_back_snapshot` drops when over budget.
        assert!(mgr.give_back_snapshot(99, 1024));
        mgr.register_classified(5, EvictionClass::TitleDemand, 800 << 20, 10);
        assert!(mgr.over_budget());
        assert!(!mgr.give_back_snapshot(100, 1024));
    }

    #[test]
    fn capped_eviction_sweep_respects_max_evictions_and_advances_cursor() {
        let gib = 1024 * 1024 * 1024;
        let mut mgr = ResidencyManager::new(gib);
        for id in 1..=6u64 {
            mgr.register_classified(id, EvictionClass::Cache, 256 << 20, 0);
        }
        // Budget = 1 GiB, margin = 256 MiB -> target = 768 MiB. Resident = 1536 MiB.
        // Cap to 2 evictions per tick.
        let p1 = mgr.evict_by_4class_capped(gib, 10, 1, std::time::Duration::from_millis(50), 2);
        assert_eq!(p1.len(), 2);
        assert!(mgr.evict_cursor() > 0);
        // Second tick continues and reaches target (1536 - 512 - 256 = 768 MiB).
        let p2 = mgr.evict_by_4class_capped(gib, 10, 1, std::time::Duration::from_millis(50), 2);
        assert_eq!(p2.len(), 1);
        assert!(mgr.resident_bytes <= gib - card_budget_safety_margin(gib));
    }

    #[test]
    fn reverse_rebar_controller_hysteresis_and_env() {
        let gib = 1024 * 1024 * 1024;
        assert!(reverse_rebar_enabled_from(true, 8 * gib, |_| None));
        assert!(!reverse_rebar_enabled_from(false, 8 * gib, |_| None));
        assert!(!reverse_rebar_enabled_from(true, 16 * gib, |_| None));
        assert!(reverse_rebar_enabled_from(true, 16 * gib, |_| {
            Some("1".into())
        }));
        assert!(!reverse_rebar_enabled_from(true, 8 * gib, |_| {
            Some("0".into())
        }));

        let mut ctl = ReverseRebarSpillController::new(true);
        // 85% -> below 88% trigger: Hold.
        assert_eq!(ctl.evaluate(850, 1000), ReverseRebarAction::Hold);
        // 90% -> triggers spill down to 80% target (100 units).
        assert_eq!(ctl.evaluate(900, 1000), ReverseRebarAction::Spill(100));
        // 78% -> in deadband [75%, 88%): Hold while spilling.
        assert_eq!(ctl.evaluate(780, 1000), ReverseRebarAction::Hold);
        // 70% -> below 75% restore threshold: Restore up to 75% (50 units).
        assert_eq!(ctl.evaluate(700, 1000), ReverseRebarAction::Restore(50));
        // Disabled controller always holds.
        let mut off = ReverseRebarSpillController::new(false);
        assert_eq!(off.evaluate(990, 1000), ReverseRebarAction::Hold);
    }
}

/// Auto-enables Reverse ReBAR spill control on discrete GPUs with `<= 8 GiB` VRAM,
/// unless overridden by `STRATA_REVERSE_REBAR`.
pub fn reverse_rebar_enabled(is_discrete: bool, vram_bytes: u64) -> bool {
    reverse_rebar_enabled_from(is_discrete, vram_bytes, |k| crate::envx::var(k).ok())
}

pub fn reverse_rebar_enabled_from<F: Fn(&str) -> Option<String>>(
    is_discrete: bool,
    vram_bytes: u64,
    get: F,
) -> bool {
    const EIGHT_GIB: u64 = 8 * 1024 * 1024 * 1024;
    match get("STRATA_REVERSE_REBAR") {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => is_discrete && vram_bytes <= EIGHT_GIB,
    }
}

/// Action recommended by [`ReverseRebarSpillController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReverseRebarAction {
    Hold,
    /// Spill at least this many bytes from VRAM to host memory.
    Spill(u64),
    /// Restore up to this many bytes from host memory back into VRAM.
    Restore(u64),
}

/// Hysteresis controller that spills cold allocations out of small discrete
/// VRAM (`>= 88%` -> `80%`) and restores them once pressure clears (`< 75%`).
#[derive(Debug, Clone, Copy)]
pub struct ReverseRebarSpillController {
    pub enabled: bool,
    pub spill_trigger_pct: u64,
    pub spill_target_pct: u64,
    pub restore_below_pct: u64,
    spilling: bool,
}

impl ReverseRebarSpillController {
    pub const fn new(enabled: bool) -> Self {
        Self {
            enabled,
            spill_trigger_pct: 88,
            spill_target_pct: 80,
            restore_below_pct: 75,
            spilling: false,
        }
    }

    pub fn is_spilling(&self) -> bool {
        self.spilling
    }

    pub fn evaluate(&mut self, used_bytes: u64, budget_bytes: u64) -> ReverseRebarAction {
        if !self.enabled || budget_bytes == 0 {
            self.spilling = false;
            return ReverseRebarAction::Hold;
        }
        let trigger = budget_bytes.saturating_mul(self.spill_trigger_pct) / 100;
        let target = budget_bytes.saturating_mul(self.spill_target_pct) / 100;
        let restore = budget_bytes.saturating_mul(self.restore_below_pct) / 100;
        if used_bytes >= trigger {
            self.spilling = true;
            return ReverseRebarAction::Spill(used_bytes.saturating_sub(target));
        }
        if used_bytes < restore {
            self.spilling = false;
            return ReverseRebarAction::Restore(restore.saturating_sub(used_bytes));
        }
        ReverseRebarAction::Hold
    }
}
