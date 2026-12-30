//! GPU Memory, Residency & OOM Defense (`docs/MISSING_IMPROVEMENTS.md` Section 2).
//!
//! Pure-logic, deterministic memory-defense primitives for `strata-gpu`:
//! 1. WDDM `SHARED` GPU memory pressure guard, OOM prelude retry, and 32-burst circuit breaker.
//! 2. Submission-aware VRAM eviction (never evicts in-flight or `Arc`-pinned host copies).
//! 3. Wave-tick (`WAVE=5`) residency promotion for GPU-seen, CPU-untouched pages (`>=64 MiB`).
//! 4. Cold static arena `GetWriteWatch` skip.
//! 5. ReBAR / WC-BAR direct GPU copy routing & writer.
//! 6. Staging pool cap under host RAM pressure (`<=32 GiB` -> 2 blocks) + scratch-buffer ladder churn fix.
//! 7. Low-RAM (`<24 GiB`) 256 KiB window granularity, range-scoped write invalidation, and configurable BAR budget (50–97%, default 80%).
//! 8. Placed descriptor ABI-padding & inactive union tail-word normalization.
//! 9. Generational slot eviction race & panic hardening + 512 MiB texture budget headroom.
//! 10. Bindless relaxed-format-cast target mirroring & VRAM-full pool hole reuse.

use std::collections::{BTreeMap, HashMap, HashSet};

pub const KIB: u64 = 1024;
pub const MIB: u64 = 1024 * KIB;
pub const GIB: u64 = 1024 * MIB;

// ============================================================================
// 1. WDDM SHARED GPU Memory Pressure Guard + OOM Prelude Retry + Circuit Breaker
// ============================================================================

/// Default WDDM `SHARED` memory elevated pressure threshold (80%).
pub const SHARED_ELEVATED_PCT: u64 = 80;
/// Default WDDM `SHARED` memory critical pressure threshold (88%).
pub const SHARED_CRITICAL_PCT: u64 = 88;
/// Hard ceiling for WDDM `SHARED` memory that always overrides futile-reclaim backoff (95%).
pub const SHARED_HARD_CEILING_PCT: u64 = 95;
/// Minimum shared bytes a reclaim must free to avoid entering futile-reclaim backoff (16 MiB).
pub const SHARED_FUTILE_RECLAIM_MIN_BYTES: u64 = 16 * MIB;
/// Duration (seconds) to soften shared `Critical` -> `Elevated` after a futile reclaim.
pub const SHARED_BACKOFF_SECS: u64 = 10;
/// Default local VRAM elevated pressure threshold (85%).
pub const LOCAL_ELEVATED_PCT: u64 = 85;
/// Default local VRAM critical pressure threshold (92%).
pub const LOCAL_CRITICAL_PCT: u64 = 92;
/// Consecutive OOM bursts before tripping a clean exit to prevent infinite freezes.
pub const MAX_CONSECUTIVE_OOM_BURSTS: u32 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WddmMemorySnapshot {
    pub local_usage_bytes: u64,
    pub local_budget_bytes: u64,
    pub shared_usage_bytes: u64,
    pub shared_budget_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemoryPressureLevel {
    Normal,
    Elevated,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WddmPressureGuard {
    pub shared_elevated_pct: u64,
    pub shared_critical_pct: u64,
    pub local_elevated_pct: u64,
    pub local_critical_pct: u64,
}

impl Default for WddmPressureGuard {
    fn default() -> Self {
        Self {
            shared_elevated_pct: SHARED_ELEVATED_PCT,
            shared_critical_pct: SHARED_CRITICAL_PCT,
            local_elevated_pct: LOCAL_ELEVATED_PCT,
            local_critical_pct: LOCAL_CRITICAL_PCT,
        }
    }
}

impl WddmPressureGuard {
    pub fn evaluate(&self, snap: WddmMemorySnapshot) -> MemoryPressureLevel {
        let local_lvl = Self::level_for(
            snap.local_usage_bytes,
            snap.local_budget_bytes,
            self.local_elevated_pct,
            self.local_critical_pct,
        );
        let shared_lvl = Self::level_for(
            snap.shared_usage_bytes,
            snap.shared_budget_bytes,
            self.shared_elevated_pct,
            self.shared_critical_pct,
        );
        local_lvl.max(shared_lvl)
    }

    /// Under elevated or critical pressure, drop `bury_lag` to `0` so retired
    /// buffers are flushed immediately instead of lingering for several frames.
    pub fn effective_bury_lag(&self, level: MemoryPressureLevel, default_lag: u64) -> u64 {
        match level {
            MemoryPressureLevel::Normal => default_lag,
            MemoryPressureLevel::Elevated | MemoryPressureLevel::Critical => 0,
        }
    }

    fn level_for(
        usage: u64,
        budget: u64,
        elevated_pct: u64,
        critical_pct: u64,
    ) -> MemoryPressureLevel {
        if budget == 0 {
            return MemoryPressureLevel::Normal;
        }
        let pct = usage.saturating_mul(100) / budget;
        if pct >= critical_pct {
            MemoryPressureLevel::Critical
        } else if pct >= elevated_pct {
            MemoryPressureLevel::Elevated
        } else {
            MemoryPressureLevel::Normal
        }
    }
}

/// Stateful WDDM pressure tracker that softens futile shared-memory `Critical`
/// trim storms into `Elevated` for [`SHARED_BACKOFF_SECS`] while preserving
/// the 95% hard ceiling and local-VRAM critical urgency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WddmPressureTracker {
    pub guard: WddmPressureGuard,
    pub hard_ceiling_pct: u64,
    pub futile_reclaim_min_bytes: u64,
    pub backoff_ms: u64,
    backoff_until_ms: u64,
}

impl Default for WddmPressureTracker {
    fn default() -> Self {
        Self {
            guard: WddmPressureGuard::default(),
            hard_ceiling_pct: SHARED_HARD_CEILING_PCT,
            futile_reclaim_min_bytes: SHARED_FUTILE_RECLAIM_MIN_BYTES,
            backoff_ms: SHARED_BACKOFF_SECS * 1000,
            backoff_until_ms: 0,
        }
    }
}

impl WddmPressureTracker {
    pub fn evaluate_at(&mut self, snap: WddmMemorySnapshot, now_ms: u64) -> MemoryPressureLevel {
        let local_lvl = WddmPressureGuard::level_for(
            snap.local_usage_bytes,
            snap.local_budget_bytes,
            self.guard.local_elevated_pct,
            self.guard.local_critical_pct,
        );
        let shared_lvl = WddmPressureGuard::level_for(
            snap.shared_usage_bytes,
            snap.shared_budget_bytes,
            self.guard.shared_elevated_pct,
            self.guard.shared_critical_pct,
        );
        let shared_pct = if snap.shared_budget_bytes == 0 {
            0
        } else {
            snap.shared_usage_bytes.saturating_mul(100) / snap.shared_budget_bytes
        };
        if shared_pct >= self.hard_ceiling_pct || local_lvl == MemoryPressureLevel::Critical {
            return MemoryPressureLevel::Critical;
        }
        if shared_lvl == MemoryPressureLevel::Critical && now_ms < self.backoff_until_ms {
            return local_lvl.max(MemoryPressureLevel::Elevated);
        }
        local_lvl.max(shared_lvl)
    }

    pub fn record_reclaim_outcome(&mut self, freed_shared_bytes: u64, now_ms: u64) {
        if freed_shared_bytes < self.futile_reclaim_min_bytes {
            self.backoff_until_ms = now_ms.saturating_add(self.backoff_ms);
        } else {
            self.backoff_until_ms = 0;
        }
    }

    /// Records a reclaim pass outcome along with the post-reclaim shared memory
    /// reading: only enters futile-reclaim backoff when `< futile_reclaim_min_bytes`
    /// were freed *and* shared usage remains at or above `shared_critical_pct`.
    pub fn record_reclaim_outcome_with_usage(
        &mut self,
        freed_shared_bytes: u64,
        post_shared_usage_bytes: u64,
        shared_budget_bytes: u64,
        now_ms: u64,
    ) {
        let post_pct = if shared_budget_bytes == 0 {
            0
        } else {
            post_shared_usage_bytes.saturating_mul(100) / shared_budget_bytes
        };
        if freed_shared_bytes < self.futile_reclaim_min_bytes
            && post_pct >= self.guard.shared_critical_pct
        {
            self.backoff_until_ms = now_ms.saturating_add(self.backoff_ms);
        } else {
            self.backoff_until_ms = 0;
        }
    }

    pub fn in_backoff(&self, now_ms: u64) -> bool {
        now_ms < self.backoff_until_ms
    }
}

/// Re-export the canonical OOM circuit breaker from [`crate::residency`].
pub use crate::residency::OomCircuitBreaker;

#[derive(Debug, PartialEq, Eq)]
pub enum OomRetryError<E> {
    Failed(E),
    CircuitTripped { bursts: u32, last_error: E },
}

/// Executes `op`; on `E_OUTOFMEMORY` (as classified by `is_oom`), runs `prelude`
/// (e.g. flushing retired buffers with `bury_lag=0` and evicting cold VRAM) and
/// retries up to `max_retries` times, feeding the `OomCircuitBreaker`.
pub fn retry_with_oom_prelude<T, E, F, I, P>(
    breaker: &mut OomCircuitBreaker,
    max_retries: u32,
    is_oom: I,
    mut prelude: P,
    mut op: F,
) -> Result<T, OomRetryError<E>>
where
    F: FnMut() -> Result<T, E>,
    I: Fn(&E) -> bool,
    P: FnMut(),
{
    let mut attempt = 0u32;
    loop {
        match op() {
            Ok(val) => {
                breaker.record_success();
                return Ok(val);
            }
            Err(err) => {
                if !is_oom(&err) {
                    return Err(OomRetryError::Failed(err));
                }
                if breaker.record_oom() {
                    return Err(OomRetryError::CircuitTripped {
                        bursts: breaker.consecutive_ooms(),
                        last_error: err,
                    });
                }
                if attempt >= max_retries {
                    return Err(OomRetryError::Failed(err));
                }
                attempt += 1;
                prelude();
            }
        }
    }
}

// ============================================================================
// 2. Submission-Aware VRAM Eviction
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictionPolicy {
    pub min_idle_ms: u64,
    pub min_idle_frames: u64,
}

impl EvictionPolicy {
    pub const PRESSURE: Self = Self {
        min_idle_ms: 1_000,
        min_idle_frames: 3,
    };

    pub const BACKGROUND_PASS: Self = Self {
        min_idle_ms: 1_500,
        min_idle_frames: 4,
    };
}

#[derive(Debug, Clone)]
pub struct TrackedHostCopy {
    pub id: u64,
    pub size_bytes: u64,
    pub last_used_ms: u64,
    pub last_used_frame: u64,
    /// Last GPU submission that referenced this copy (`0` = none).
    pub last_submission: u64,
    /// Render targets, depth buffers, and UAVs are evicted after plain textures.
    pub is_render_target_or_uav: bool,
    /// Mirrors `Arc::strong_count`: copies with `ref_count > 1` are in-flight/pinned.
    pub ref_count: usize,
    pub resident: bool,
}

#[derive(Debug, Default)]
pub struct SubmissionAwareVramEvictor {
    entries: HashMap<u64, TrackedHostCopy>,
    consecutive_undone_passes: u32,
}

impl SubmissionAwareVramEvictor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, entry: TrackedHostCopy) {
        self.entries.insert(entry.id, entry);
    }

    pub fn mark_used(&mut self, id: u64, submission: u64, frame: u64, now_ms: u64) {
        if let Some(e) = self.entries.get_mut(&id) {
            e.last_submission = e.last_submission.max(submission);
            e.last_used_frame = frame;
            e.last_used_ms = now_ms;
            e.resident = true;
        }
    }

    pub fn set_ref_count(&mut self, id: u64, ref_count: usize) {
        if let Some(e) = self.entries.get_mut(&id) {
            e.ref_count = ref_count;
        }
    }

    /// Selects and marks cold, completed, unpinned host copies as evicted until
    /// `target_bytes` have been reclaimed. Never evicts copies whose
    /// `last_submission > completed_submission` or whose `ref_count > 1`.
    pub fn evict_candidates(
        &mut self,
        completed_submission: u64,
        current_frame: u64,
        now_ms: u64,
        target_bytes: u64,
        policy: EvictionPolicy,
    ) -> Vec<u64> {
        let mut eligible: Vec<(bool, u64, u64, u64, u64)> = self
            .entries
            .values()
            .filter(|e| {
                e.resident
                    && e.ref_count <= 1
                    && e.last_submission <= completed_submission
                    && current_frame.saturating_sub(e.last_used_frame) >= policy.min_idle_frames
                    && now_ms.saturating_sub(e.last_used_ms) >= policy.min_idle_ms
            })
            .map(|e| {
                (
                    e.is_render_target_or_uav,
                    e.last_used_frame,
                    e.last_used_ms,
                    e.id,
                    e.size_bytes,
                )
            })
            .collect();

        // Plain textures first, then oldest frame/timestamp first.
        eligible.sort_by_key(|&(high, frame, ms, id, _)| (high, frame, ms, id));

        let mut evicted = Vec::new();
        let mut freed = 0u64;
        for (_, _, _, id, size) in eligible {
            if freed >= target_bytes {
                break;
            }
            if let Some(e) = self.entries.get_mut(&id) {
                e.resident = false;
                freed = freed.saturating_add(size);
                evicted.push(id);
            }
        }
        evicted
    }

    /// Records whether a background eviction pass was undone (<80% of moved bytes
    /// remained evicted). Returns `true` when 3 consecutive undone passes trigger backoff.
    pub fn record_pass_outcome(&mut self, kept_evicted_bytes: u64, moved_bytes: u64) -> bool {
        let undone = moved_bytes != 0
            && kept_evicted_bytes.saturating_mul(5) < moved_bytes.saturating_mul(4);
        if undone {
            self.consecutive_undone_passes = self.consecutive_undone_passes.saturating_add(1);
        } else {
            self.consecutive_undone_passes = 0;
        }
        self.consecutive_undone_passes >= 3
    }

    pub fn is_resident(&self, id: u64) -> Option<bool> {
        self.entries.get(&id).map(|e| e.resident)
    }
}

// ============================================================================
// 3. Wave-Tick Residency Promotion for GPU-Seen, CPU-Untouched Pages
// ============================================================================

pub const WAVE_TICK_INTERVAL: u64 = 5;
pub const GPU_SEEN_PROMOTE_THRESHOLD_BYTES: u64 = 64 * MIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuPageSource {
    Descriptor,
    Record,
    Mirror,
}

#[derive(Debug, Clone, Copy)]
struct GpuSeenPage {
    bytes: u64,
    #[allow(dead_code)]
    source: GpuPageSource,
    promoted: bool,
}

/// Promotes pages reached by the GPU via descriptors/records/mirrors (`>=64 MiB`)
/// that CPU heat tracking misses, evaluated on wave ticks (`tick % 5 == 0`).
#[derive(Debug, Default)]
pub struct WaveResidencyPromoter {
    gpu_seen: HashMap<u64, GpuSeenPage>,
    cpu_touched: HashSet<u64>,
    unpromoted_bytes: u64,
}

impl WaveResidencyPromoter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_cpu_touch(&mut self, page_idx: u64) {
        if self.cpu_touched.insert(page_idx) {
            if let Some(entry) = self.gpu_seen.get(&page_idx) {
                if !entry.promoted {
                    self.unpromoted_bytes = self.unpromoted_bytes.saturating_sub(entry.bytes);
                }
            }
        }
    }

    pub fn record_gpu_seen(&mut self, page_idx: u64, page_bytes: u64, source: GpuPageSource) {
        if self.gpu_seen.contains_key(&page_idx) {
            return;
        }
        let cpu_known = self.cpu_touched.contains(&page_idx);
        self.gpu_seen.insert(
            page_idx,
            GpuSeenPage {
                bytes: page_bytes,
                source,
                promoted: false,
            },
        );
        if !cpu_known {
            self.unpromoted_bytes = self.unpromoted_bytes.saturating_add(page_bytes);
        }
    }

    /// Runs on every tick; only promotes on wave ticks (`WAVE=5`) when
    /// GPU-seen, CPU-untouched bytes reach `>=64 MiB`.
    pub fn on_tick(&mut self, tick: u64) -> Vec<u64> {
        if tick == 0 || tick % WAVE_TICK_INTERVAL != 0 {
            return Vec::new();
        }
        if self.unpromoted_bytes < GPU_SEEN_PROMOTE_THRESHOLD_BYTES {
            return Vec::new();
        }
        let mut promoted = Vec::new();
        for (&page_idx, entry) in &mut self.gpu_seen {
            if !entry.promoted && !self.cpu_touched.contains(&page_idx) {
                entry.promoted = true;
                promoted.push(page_idx);
            }
        }
        promoted.sort_unstable();
        self.unpromoted_bytes = 0;
        promoted
    }
}

// ============================================================================
// 4. Cold Static Arena `GetWriteWatch` Skip
// ============================================================================

#[derive(Debug, Clone)]
pub struct ArenaWatchState {
    pub arena_id: u32,
    pub size_bytes: u64,
    pub dirty_frame: u64,
    pub is_static: bool,
}

#[derive(Debug, Default)]
pub struct ArenaWatchTracker {
    arenas: HashMap<u32, ArenaWatchState>,
    pub skipped_scans: u64,
    pub skipped_bytes: u64,
}

impl ArenaWatchTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_arena(&mut self, arena_id: u32, size_bytes: u64, is_static: bool, frame: u64) {
        self.arenas.insert(
            arena_id,
            ArenaWatchState {
                arena_id,
                size_bytes,
                dirty_frame: frame,
                is_static,
            },
        );
    }

    pub fn mark_dirty(&mut self, arena_id: u32, frame: u64) {
        if let Some(a) = self.arenas.get_mut(&arena_id) {
            a.dirty_frame = a.dirty_frame.max(frame);
        }
    }

    /// Returns `false` (skipping `GetWriteWatch`) for untouched static arenas
    /// whose `dirty_frame <= last_scan_frame`.
    pub fn should_scan_write_watch(&mut self, arena_id: u32, last_scan_frame: u64) -> bool {
        let Some(arena) = self.arenas.get(&arena_id) else {
            return true;
        };
        if arena.is_static && arena.dirty_frame <= last_scan_frame {
            self.skipped_scans = self.skipped_scans.saturating_add(1);
            self.skipped_bytes = self.skipped_bytes.saturating_add(arena.size_bytes);
            false
        } else {
            true
        }
    }
}

// ============================================================================
// 5. ReBAR / WC-BAR Direct GPU Copies
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RebarCapabilities {
    pub rebar_enabled: bool,
    pub wc_bar_mapped: bool,
    pub bar_budget_bytes: u64,
    pub bar_used_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyRoute {
    DirectBarWrite { len: u64 },
    StagingBounce { len: u64 },
}

#[derive(Debug, Default)]
pub struct DirectBarCopyPlanner {
    pub direct_bytes: u64,
    pub staging_bytes: u64,
}

impl DirectBarCopyPlanner {
    pub fn new() -> Self {
        Self::default()
    }

    /// Routes sequential writes directly to mapped WC-BAR memory when ReBAR is
    /// available and within budget, avoiding staging bounces.
    pub fn plan_copy(
        &mut self,
        caps: RebarCapabilities,
        len: u64,
        is_sequential_write: bool,
    ) -> CopyRoute {
        let remaining = caps.bar_budget_bytes.saturating_sub(caps.bar_used_bytes);
        if caps.rebar_enabled
            && caps.wc_bar_mapped
            && is_sequential_write
            && len > 0
            && len <= remaining
        {
            self.direct_bytes = self.direct_bytes.saturating_add(len);
            CopyRoute::DirectBarWrite { len }
        } else {
            self.staging_bytes = self.staging_bytes.saturating_add(len);
            CopyRoute::StagingBounce { len }
        }
    }

    /// Copies `src` directly into a mapped BAR destination slice at `dst_offset`.
    pub fn write_direct_bar(dst_bar: &mut [u8], dst_offset: usize, src: &[u8]) -> bool {
        let Some(end) = dst_offset.checked_add(src.len()) else {
            return false;
        };
        if end > dst_bar.len() {
            return false;
        }
        dst_bar[dst_offset..end].copy_from_slice(src);
        true
    }
}

// ============================================================================
// 6. Staging Pool Cap Under Host RAM Pressure + Scratch-Buffer Ladder Churn Fix
// ============================================================================

pub const LOW_RAM_STAGING_HOST_THRESHOLD: u64 = 32 * GIB;
pub const LOW_RAM_MAX_STAGING_BLOCKS: usize = 2;
pub const DEFAULT_MAX_STAGING_BLOCKS: usize = 8;

pub const SCRATCH_LADDER_KEPT_MS: u64 = 300_000;
pub const SCRATCH_LADDER_NORMAL_MS: u64 = 10_000;
pub const SCRATCH_LADDER_MODERATE_MS: u64 = 5_000;
pub const SCRATCH_LADDER_HIGH_MS: u64 = 2_000;
pub const SCRATCH_FREE_RAM_GATE_BYTES: u64 = 4 * GIB;

/// Caps staging pool to 2 blocks on hosts with `<= 32 GiB` physical RAM.
pub fn max_staging_blocks_for_host_ram(total_host_ram_bytes: u64) -> usize {
    if total_host_ram_bytes <= LOW_RAM_STAGING_HOST_THRESHOLD {
        LOW_RAM_MAX_STAGING_BLOCKS
    } else {
        DEFAULT_MAX_STAGING_BLOCKS
    }
}

/// Returns the idle-age rung (ms) for a given amount of free physical RAM.
pub fn ram_ladder_rung_ms(free_ram_bytes: u64) -> u64 {
    if free_ram_bytes >= 12 * GIB {
        SCRATCH_LADDER_KEPT_MS
    } else if free_ram_bytes >= 4 * GIB {
        SCRATCH_LADDER_NORMAL_MS
    } else if free_ram_bytes >= 2 * GIB {
        SCRATCH_LADDER_MODERATE_MS
    } else {
        SCRATCH_LADDER_HIGH_MS
    }
}

/// Prevents freeing/remaking scratch upload buffers every second unless
/// `< 4 GiB` of physical RAM is free (and the buffer has been idle past its rung).
pub fn should_free_scratch_buffer(free_ram_bytes: u64, idle_ms: u64) -> bool {
    if free_ram_bytes >= SCRATCH_FREE_RAM_GATE_BYTES {
        return false;
    }
    idle_ms >= ram_ladder_rung_ms(free_ram_bytes)
}

// ============================================================================
// 7. Low-RAM (<24 GiB) 256 KiB Window Granularity + Range-Scoped Invalidation
//    + Configurable BAR Budget Line (50–97%, default 80%)
// ============================================================================

pub const LOW_RAM_WINDOW_THRESHOLD: u64 = 24 * GIB;
pub const LOW_RAM_WINDOW_GRANULARITY: u64 = 256 * KIB;
pub const DEFAULT_WINDOW_GRANULARITY: u64 = 2 * MIB;

pub const BAR_BUDGET_MIN_PCT: u8 = 50;
pub const BAR_BUDGET_MAX_PCT: u8 = 97;
pub const BAR_BUDGET_DEFAULT_PCT: u8 = 80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowWindowConfig {
    pub window_granularity_bytes: u64,
    pub bar_budget_pct: u8,
}

impl ShadowWindowConfig {
    pub fn from_system(total_ram_bytes: u64, requested_bar_budget_pct: Option<u8>) -> Self {
        let window_granularity_bytes = if total_ram_bytes < LOW_RAM_WINDOW_THRESHOLD {
            LOW_RAM_WINDOW_GRANULARITY
        } else {
            DEFAULT_WINDOW_GRANULARITY
        };
        let bar_budget_pct = requested_bar_budget_pct
            .unwrap_or(BAR_BUDGET_DEFAULT_PCT)
            .clamp(BAR_BUDGET_MIN_PCT, BAR_BUDGET_MAX_PCT);
        Self {
            window_granularity_bytes,
            bar_budget_pct,
        }
    }

    pub fn bar_budget_bytes(&self, total_bar_bytes: u64) -> u64 {
        total_bar_bytes / 100 * u64::from(self.bar_budget_pct)
            + (total_bar_bytes % 100) * u64::from(self.bar_budget_pct) / 100
    }
}

#[derive(Debug, Clone)]
pub struct ShadowWindow {
    pub id: u64,
    pub base: u64,
    pub len: u64,
    pub dirty: bool,
}

#[derive(Debug, Default)]
pub struct RangeInvalidationTracker {
    windows: Vec<ShadowWindow>,
}

impl RangeInvalidationTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_window(&mut self, id: u64, base: u64, len: u64) {
        self.windows.push(ShadowWindow {
            id,
            base,
            len,
            dirty: false,
        });
    }

    /// Marks only windows overlapping `[addr, addr + len)` as dirty.
    pub fn invalidate_range(&mut self, addr: u64, len: u64) -> usize {
        if len == 0 {
            return 0;
        }
        let end = addr.saturating_add(len);
        let mut count = 0;
        for w in &mut self.windows {
            let w_end = w.base.saturating_add(w.len);
            if w.base < end && w_end > addr {
                w.dirty = true;
                count += 1;
            }
        }
        count
    }

    pub fn is_dirty(&self, id: u64) -> Option<bool> {
        self.windows.iter().find(|w| w.id == id).map(|w| w.dirty)
    }
}

// ============================================================================
// 8. Placed Descriptor ABI-Padding Normalization
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewDimension {
    Buffer,
    Texture1D,
    Texture2D,
    Texture2DArray,
    Texture3D,
    TextureCube,
    TextureCubeArray,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlacedViewShape {
    pub format: u32,
    pub dimension: ViewDimension,
    /// ABI union payload words (some trailing words are inactive depending on `dimension`).
    pub union_words: [u32; 6],
    /// Trailing ABI padding bytes that may contain uninitialized stack garbage.
    pub abi_padding: [u8; 4],
}

impl PlacedViewShape {
    /// Zeroes ABI padding bytes and inactive union tail words so identical
    /// placed view shapes deduplicate deterministically.
    pub fn normalized(mut self) -> Self {
        self.abi_padding = [0; 4];
        let active_words = match self.dimension {
            ViewDimension::Buffer => 3,
            ViewDimension::Texture1D => 3,
            ViewDimension::Texture2D => 4,
            ViewDimension::Texture2DArray => 5,
            ViewDimension::Texture3D => 4,
            ViewDimension::TextureCube => 4,
            ViewDimension::TextureCubeArray => 5,
        };
        for w in &mut self.union_words[active_words..] {
            *w = 0;
        }
        self
    }
}

#[derive(Debug, Default)]
pub struct PlacedDescriptorDeduplicator {
    table: HashMap<PlacedViewShape, u32>,
    next_id: u32,
}

impl PlacedDescriptorDeduplicator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, shape: PlacedViewShape) -> u32 {
        let key = shape.normalized();
        if let Some(&id) = self.table.get(&key) {
            return id;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.table.insert(key, id);
        id
    }

    pub fn len(&self) -> usize {
        self.table.len()
    }

    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }
}

// ============================================================================
// 9. Slot Eviction Race & Panic Hardening + 512 MB Texture Budget Headroom
// ============================================================================

/// Reserve 512 MiB of VRAM headroom so texture allocations don't push the driver into OOM.
pub const TEXTURE_BUDGET_HEADROOM_BYTES: u64 = 512 * MIB;

pub fn effective_texture_budget(raw_vram_budget_bytes: u64) -> u64 {
    raw_vram_budget_bytes.saturating_sub(TEXTURE_BUDGET_HEADROOM_BYTES)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotHandle {
    pub index: u32,
    pub generation: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotEvictOutcome {
    Evicted,
    StaleGeneration,
    PinnedInUse,
    OutOfBounds,
}

#[derive(Debug, Clone)]
struct SlotRecord {
    generation: u32,
    occupied: bool,
    pin_count: u32,
    resource_id: u64,
}

/// Generational descriptor/resource slot table that never panics on out-of-bounds
/// or racing eviction against a reused or pinned slot.
#[derive(Debug)]
pub struct HardenedSlotTable {
    slots: Vec<SlotRecord>,
    free: Vec<u32>,
}

impl HardenedSlotTable {
    pub fn new(capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        let mut free = Vec::with_capacity(capacity);
        for i in 0..capacity {
            slots.push(SlotRecord {
                generation: 1,
                occupied: false,
                pin_count: 0,
                resource_id: 0,
            });
            free.push((capacity - 1 - i) as u32);
        }
        Self { slots, free }
    }

    pub fn allocate(&mut self, resource_id: u64) -> Option<SlotHandle> {
        let idx = self.free.pop()?;
        let slot = &mut self.slots[idx as usize];
        slot.occupied = true;
        slot.pin_count = 0;
        slot.resource_id = resource_id;
        Some(SlotHandle {
            index: idx,
            generation: slot.generation,
        })
    }

    pub fn pin(&mut self, handle: SlotHandle) -> bool {
        let Some(slot) = self.slots.get_mut(handle.index as usize) else {
            return false;
        };
        if !slot.occupied || slot.generation != handle.generation {
            return false;
        }
        slot.pin_count = slot.pin_count.saturating_add(1);
        true
    }

    pub fn unpin(&mut self, handle: SlotHandle) -> bool {
        let Some(slot) = self.slots.get_mut(handle.index as usize) else {
            return false;
        };
        if !slot.occupied || slot.generation != handle.generation || slot.pin_count == 0 {
            return false;
        }
        slot.pin_count -= 1;
        true
    }

    pub fn try_evict(&mut self, handle: SlotHandle) -> SlotEvictOutcome {
        let Some(slot) = self.slots.get_mut(handle.index as usize) else {
            return SlotEvictOutcome::OutOfBounds;
        };
        if !slot.occupied || slot.generation != handle.generation {
            return SlotEvictOutcome::StaleGeneration;
        }
        if slot.pin_count > 0 {
            return SlotEvictOutcome::PinnedInUse;
        }
        slot.occupied = false;
        slot.resource_id = 0;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free.push(handle.index);
        SlotEvictOutcome::Evicted
    }
}

// ============================================================================
// 10. Bindless Relaxed-Format-Cast Target Mirroring & VRAM-Full Pool Hole Reuse
// ============================================================================

/// Format family for relaxed-format-cast compatibility checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormatFamily {
    R8G8B8A8,
    B8G8R8A8,
    R16G16B16A16,
    R32,
    Bc1,
    Bc7,
    Other(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FormatView {
    pub view_id: u64,
    pub console_va: u64,
    pub family: FormatFamily,
    pub format_code: u32,
}

/// Mirrors render-target updates across bindless views sharing the same console VA
/// and a relaxed-cast-compatible format family.
#[derive(Debug, Default)]
pub struct BindlessFormatMirror {
    views_by_va: HashMap<u64, Vec<FormatView>>,
}

impl BindlessFormatMirror {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_view(&mut self, view: FormatView) {
        self.views_by_va
            .entry(view.console_va)
            .or_default()
            .push(view);
    }

    /// Returns all bindless view IDs at `console_va` whose format family is
    /// cast-compatible with `target_family` (excluding `source_view_id` if desired).
    pub fn mirror_targets(&self, console_va: u64, target_family: FormatFamily) -> Vec<u64> {
        let Some(views) = self.views_by_va.get(&console_va) else {
            return Vec::new();
        };
        views
            .iter()
            .filter(|v| v.family == target_family)
            .map(|v| v.view_id)
            .collect()
    }
}

/// Coalescing free-range tracker for a single pool block, supporting VRAM-full hole reuse.
#[derive(Debug, Clone)]
pub struct PoolBlockHoles {
    pub block_id: usize,
    pub block_size: u64,
    /// `start -> len` of free holes.
    holes: BTreeMap<u64, u64>,
}

impl PoolBlockHoles {
    pub fn new(block_id: usize, block_size: u64) -> Self {
        let mut holes = BTreeMap::new();
        if block_size > 0 {
            holes.insert(0, block_size);
        }
        Self {
            block_id,
            block_size,
            holes,
        }
    }

    /// Allocates an aligned range from the smallest fitting hole (best-fit).
    pub fn allocate(&mut self, size: u64, align: u64) -> Option<u64> {
        if size == 0 {
            return Some(0);
        }
        let align = align.max(1);
        let mut best: Option<(u64, u64, u64)> = None; // (hole_start, hole_len, aligned_start)

        for (&start, &len) in &self.holes {
            let rem = start % align;
            let pad = if rem == 0 { 0 } else { align - rem };
            let aligned = start.checked_add(pad)?;
            let end = aligned.checked_add(size)?;
            if end <= start.saturating_add(len) {
                if best.is_none_or(|(_, best_len, _)| len < best_len) {
                    best = Some((start, len, aligned));
                }
            }
        }

        let (hole_start, hole_len, aligned_start) = best?;
        self.holes.remove(&hole_start);
        let prefix = aligned_start - hole_start;
        if prefix > 0 {
            self.holes.insert(hole_start, prefix);
        }
        let alloc_end = aligned_start + size;
        let hole_end = hole_start + hole_len;
        if hole_end > alloc_end {
            self.holes.insert(alloc_end, hole_end - alloc_end);
        }
        Some(aligned_start)
    }

    /// Frees `[start, start + len)` and coalesces with adjacent holes.
    pub fn free(&mut self, mut start: u64, mut len: u64) {
        if len == 0 {
            return;
        }
        if let Some((&prev_start, &prev_len)) = self.holes.range(..start).next_back() {
            if prev_start.saturating_add(prev_len) == start {
                self.holes.remove(&prev_start);
                start = prev_start;
                len = len.saturating_add(prev_len);
            }
        }
        let end = start.saturating_add(len);
        if let Some(next_len) = self.holes.remove(&end) {
            len = len.saturating_add(next_len);
        }
        self.holes.insert(start, len);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolAllocation {
    pub block_id: usize,
    pub offset: u64,
    pub size: u64,
    pub reused_hole: bool,
}

/// Multi-block pool that reuses existing holes when VRAM is full instead of failing.
#[derive(Debug)]
pub struct VramHoleReusePool {
    block_size: u64,
    blocks: Vec<PoolBlockHoles>,
}

impl VramHoleReusePool {
    pub fn new(block_size: u64) -> Self {
        Self {
            block_size,
            blocks: Vec::new(),
        }
    }

    pub fn allocate(&mut self, size: u64, align: u64, vram_full: bool) -> Option<PoolAllocation> {
        for block in &mut self.blocks {
            if let Some(offset) = block.allocate(size, align) {
                return Some(PoolAllocation {
                    block_id: block.block_id,
                    offset,
                    size,
                    reused_hole: true,
                });
            }
        }
        if vram_full || size > self.block_size {
            return None;
        }
        let block_id = self.blocks.len();
        let mut block = PoolBlockHoles::new(block_id, self.block_size);
        let offset = block.allocate(size, align)?;
        self.blocks.push(block);
        Some(PoolAllocation {
            block_id,
            offset,
            size,
            reused_hole: false,
        })
    }

    pub fn free(&mut self, alloc: PoolAllocation) {
        if let Some(block) = self.blocks.get_mut(alloc.block_id) {
            block.free(alloc.offset, alloc.size);
        }
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wddm_shared_pressure_and_bury_lag() {
        let guard = WddmPressureGuard::default();
        let normal = WddmMemorySnapshot {
            local_usage_bytes: 4 * GIB,
            local_budget_bytes: 8 * GIB,
            shared_usage_bytes: 7 * GIB,
            shared_budget_bytes: 10 * GIB,
        };
        assert_eq!(guard.evaluate(normal), MemoryPressureLevel::Normal);
        assert_eq!(guard.effective_bury_lag(MemoryPressureLevel::Normal, 3), 3);

        let elevated_shared = WddmMemorySnapshot {
            shared_usage_bytes: 8 * GIB, // 80%
            ..normal
        };
        assert_eq!(
            guard.evaluate(elevated_shared),
            MemoryPressureLevel::Elevated
        );
        assert_eq!(
            guard.effective_bury_lag(MemoryPressureLevel::Elevated, 3),
            0
        );

        let critical_shared = WddmMemorySnapshot {
            shared_usage_bytes: 9 * GIB, // 90% >= 88%
            ..normal
        };
        assert_eq!(
            guard.evaluate(critical_shared),
            MemoryPressureLevel::Critical
        );
        assert_eq!(
            guard.effective_bury_lag(MemoryPressureLevel::Critical, 3),
            0
        );
    }

    #[test]
    fn oom_prelude_retry_and_32_burst_circuit_breaker() {
        let mut breaker = OomCircuitBreaker::default();
        let mut prelude_runs = 0u32;
        let mut calls = 0u32;

        // Succeeds on retry after prelude
        let res: Result<u32, _> = retry_with_oom_prelude(
            &mut breaker,
            2,
            |e: &&str| *e == "E_OUTOFMEMORY",
            || prelude_runs += 1,
            || {
                calls += 1;
                if calls == 1 {
                    Err("E_OUTOFMEMORY")
                } else {
                    Ok(42)
                }
            },
        );
        assert_eq!(res, Ok(42));
        assert_eq!(prelude_runs, 1);
        assert_eq!(breaker.consecutive_ooms(), 0);

        // Trips after 32 consecutive OOM bursts
        let mut tripped = false;
        for _ in 0..40 {
            let r: Result<(), _> = retry_with_oom_prelude(
                &mut breaker,
                0,
                |e: &&str| *e == "E_OUTOFMEMORY",
                || {},
                || Err("E_OUTOFMEMORY"),
            );
            if let Err(OomRetryError::CircuitTripped { bursts, .. }) = r {
                assert_eq!(bursts, MAX_CONSECUTIVE_OOM_BURSTS);
                tripped = true;
                break;
            }
        }
        assert!(tripped);
    }

    #[test]
    fn submission_aware_vram_eviction_skips_inflight_and_pinned() {
        let mut evictor = SubmissionAwareVramEvictor::new();
        // 1: cold, completed, unpinned plain texture -> evictable
        evictor.register(TrackedHostCopy {
            id: 1,
            size_bytes: 16 * MIB,
            last_used_ms: 100,
            last_used_frame: 1,
            last_submission: 5,
            is_render_target_or_uav: false,
            ref_count: 1,
            resident: true,
        });
        // 2: in-flight submission (sub 12 > completed 10) -> MUST NOT evict
        evictor.register(TrackedHostCopy {
            id: 2,
            size_bytes: 16 * MIB,
            last_used_ms: 100,
            last_used_frame: 1,
            last_submission: 12,
            is_render_target_or_uav: false,
            ref_count: 1,
            resident: true,
        });
        // 3: Arc-pinned (ref_count == 2) -> MUST NOT evict
        evictor.register(TrackedHostCopy {
            id: 3,
            size_bytes: 16 * MIB,
            last_used_ms: 100,
            last_used_frame: 1,
            last_submission: 4,
            is_render_target_or_uav: false,
            ref_count: 2,
            resident: true,
        });
        // 4: cold, completed RT -> evicted after plain texture 1
        evictor.register(TrackedHostCopy {
            id: 4,
            size_bytes: 16 * MIB,
            last_used_ms: 50,
            last_used_frame: 1,
            last_submission: 3,
            is_render_target_or_uav: true,
            ref_count: 1,
            resident: true,
        });

        let evicted = evictor.evict_candidates(10, 10, 5_000, 32 * MIB, EvictionPolicy::PRESSURE);
        assert_eq!(evicted, vec![1, 4]);
        assert_eq!(evictor.is_resident(1), Some(false));
        assert_eq!(evictor.is_resident(2), Some(true));
        assert_eq!(evictor.is_resident(3), Some(true));
        assert_eq!(evictor.is_resident(4), Some(false));

        // 3 undone passes trigger backoff
        assert!(!evictor.record_pass_outcome(10, 100));
        assert!(!evictor.record_pass_outcome(10, 100));
        assert!(evictor.record_pass_outcome(10, 100));
    }

    #[test]
    fn wave_tick_residency_promotion() {
        let mut promoter = WaveResidencyPromoter::new();
        promoter.record_cpu_touch(1);
        promoter.record_gpu_seen(1, 32 * MIB, GpuPageSource::Descriptor);
        promoter.record_gpu_seen(2, 32 * MIB, GpuPageSource::Record);
        promoter.record_gpu_seen(3, 32 * MIB, GpuPageSource::Mirror);

        // Non-wave tick -> no promotion
        assert!(promoter.on_tick(4).is_empty());
        // Wave tick (5) with 64 MiB GPU-seen CPU-untouched -> promotes pages 2 and 3, not 1
        assert_eq!(promoter.on_tick(5), vec![2, 3]);
        // Already promoted -> empty on next wave tick
        assert!(promoter.on_tick(10).is_empty());
    }

    #[test]
    fn cold_static_arena_write_watch_skip() {
        let mut tracker = ArenaWatchTracker::new();
        tracker.register_arena(1, 64 * MIB, true, 10);
        tracker.register_arena(2, 64 * MIB, false, 10);

        // Static arena untouched since frame 10 -> skipped at scan frame 10
        assert!(!tracker.should_scan_write_watch(1, 10));
        assert_eq!(tracker.skipped_scans, 1);
        assert_eq!(tracker.skipped_bytes, 64 * MIB);

        // Dynamic arena is always scanned
        assert!(tracker.should_scan_write_watch(2, 10));

        // Marking static arena dirty at frame 12 forces scan at last_scan_frame 10
        tracker.mark_dirty(1, 12);
        assert!(tracker.should_scan_write_watch(1, 10));
    }

    #[test]
    fn rebar_direct_gpu_copy_routing_and_write() {
        let mut planner = DirectBarCopyPlanner::new();
        let caps = RebarCapabilities {
            rebar_enabled: true,
            wc_bar_mapped: true,
            bar_budget_bytes: 256 * MIB,
            bar_used_bytes: 200 * MIB,
        };
        assert_eq!(
            planner.plan_copy(caps, 16 * MIB, true),
            CopyRoute::DirectBarWrite { len: 16 * MIB }
        );
        // Exceeds remaining BAR budget -> staging bounce
        assert_eq!(
            planner.plan_copy(caps, 64 * MIB, true),
            CopyRoute::StagingBounce { len: 64 * MIB }
        );

        let mut bar = vec![0u8; 64];
        assert!(DirectBarCopyPlanner::write_direct_bar(
            &mut bar,
            16,
            &[1, 2, 3, 4]
        ));
        assert_eq!(&bar[16..20], &[1, 2, 3, 4]);
    }

    #[test]
    fn staging_pool_cap_and_scratch_ladder_churn_fix() {
        assert_eq!(max_staging_blocks_for_host_ram(16 * GIB), 2);
        assert_eq!(max_staging_blocks_for_host_ram(32 * GIB), 2);
        assert_eq!(max_staging_blocks_for_host_ram(64 * GIB), 8);

        assert_eq!(ram_ladder_rung_ms(16 * GIB), 300_000);
        assert_eq!(ram_ladder_rung_ms(8 * GIB), 10_000);
        assert_eq!(ram_ladder_rung_ms(3 * GIB), 5_000);
        assert_eq!(ram_ladder_rung_ms(1 * GIB), 2_000);

        // Never churns scratch buffers when >= 4 GiB RAM free
        assert!(!should_free_scratch_buffer(5 * GIB, 60_000));
        // Under 4 GiB free, respects rung_ms
        assert!(!should_free_scratch_buffer(3 * GIB, 4_000));
        assert!(should_free_scratch_buffer(3 * GIB, 5_000));
    }

    #[test]
    fn low_ram_window_granularity_range_invalidation_and_bar_budget() {
        let low = ShadowWindowConfig::from_system(16 * GIB, None);
        assert_eq!(low.window_granularity_bytes, 256 * KIB);
        assert_eq!(low.bar_budget_pct, 80);

        let high = ShadowWindowConfig::from_system(32 * GIB, Some(99));
        assert_eq!(high.window_granularity_bytes, 2 * MIB);
        assert_eq!(high.bar_budget_pct, 97); // clamped to 50..=97

        let clamped_low = ShadowWindowConfig::from_system(32 * GIB, Some(10));
        assert_eq!(clamped_low.bar_budget_pct, 50);

        let mut tracker = RangeInvalidationTracker::new();
        tracker.add_window(1, 0x1000, 0x1000);
        tracker.add_window(2, 0x2000, 0x1000);
        tracker.add_window(3, 0x5000, 0x1000);

        assert_eq!(tracker.invalidate_range(0x1800, 0x1000), 2);
        assert_eq!(tracker.is_dirty(1), Some(true));
        assert_eq!(tracker.is_dirty(2), Some(true));
        assert_eq!(tracker.is_dirty(3), Some(false));
    }

    #[test]
    fn placed_descriptor_abi_padding_normalization() {
        let mut dedup = PlacedDescriptorDeduplicator::new();
        let a = PlacedViewShape {
            format: 28,
            dimension: ViewDimension::Texture2D,
            union_words: [10, 20, 30, 40, 0xDEAD_BEEF, 0xCAFE_BABE],
            abi_padding: [0x11, 0x22, 0x33, 0x44],
        };
        let b = PlacedViewShape {
            format: 28,
            dimension: ViewDimension::Texture2D,
            union_words: [10, 20, 30, 40, 0x0000_0000, 0x1234_5678],
            abi_padding: [0x99, 0x88, 0x77, 0x66],
        };
        assert_eq!(dedup.intern(a), dedup.intern(b));
        assert_eq!(dedup.len(), 1);
    }

    #[test]
    fn hardened_slot_eviction_and_512mb_headroom() {
        assert_eq!(effective_texture_budget(4 * GIB), 4 * GIB - 512 * MIB);
        assert_eq!(effective_texture_budget(256 * MIB), 0);

        let mut table = HardenedSlotTable::new(2);
        let h1 = table.allocate(100).unwrap();
        assert!(table.pin(h1));
        assert_eq!(table.try_evict(h1), SlotEvictOutcome::PinnedInUse);
        assert!(table.unpin(h1));
        assert_eq!(table.try_evict(h1), SlotEvictOutcome::Evicted);
        // Stale eviction does not panic or evict a newly allocated slot
        let h2 = table.allocate(200).unwrap();
        assert_eq!(h2.index, h1.index);
        assert_ne!(h2.generation, h1.generation);
        assert_eq!(table.try_evict(h1), SlotEvictOutcome::StaleGeneration);
        assert_eq!(
            table.try_evict(SlotHandle {
                index: 99,
                generation: 1
            }),
            SlotEvictOutcome::OutOfBounds
        );
    }

    #[test]
    fn bindless_relaxed_format_mirror_and_vram_full_hole_reuse() {
        let mut mirror = BindlessFormatMirror::new();
        mirror.register_view(FormatView {
            view_id: 10,
            console_va: 0x8000_0000,
            family: FormatFamily::R8G8B8A8,
            format_code: 28,
        });
        mirror.register_view(FormatView {
            view_id: 11,
            console_va: 0x8000_0000,
            family: FormatFamily::R8G8B8A8,
            format_code: 29, // SRGB relaxed cast
        });
        mirror.register_view(FormatView {
            view_id: 12,
            console_va: 0x8000_0000,
            family: FormatFamily::R32,
            format_code: 41,
        });
        assert_eq!(
            mirror.mirror_targets(0x8000_0000, FormatFamily::R8G8B8A8),
            vec![10, 11]
        );

        let mut pool = VramHoleReusePool::new(1024);
        let a = pool.allocate(256, 64, false).unwrap();
        let b = pool.allocate(256, 64, false).unwrap();
        let _c = pool.allocate(512, 64, false).unwrap();
        assert_eq!(pool.block_count(), 1);
        // VRAM is now full; freeing `b` creates a 256B hole that must be reused
        pool.free(b);
        let d = pool.allocate(256, 64, true).unwrap();
        assert!(d.reused_hole);
        assert_eq!(d.block_id, a.block_id);
        assert_eq!(d.offset, b.offset);
    }
}

// ============================================================================
// 11. Pressure-Aware Driver Shader-Cache Working-Set Trimmer
// ============================================================================

/// Chunk size (64 MiB) used when trimming mapped Vulkan driver shader caches.
pub const DRIVER_CACHE_CHUNK_BYTES: usize = 64 * 1024 * 1024;

/// Pause between 64 MiB trim chunks so background trimming never stalls frame pacing.
pub const DRIVER_CACHE_CHUNK_PAUSE_MS: u64 = 2;

/// Default available-RAM threshold (3072 MiB) below which driver caches are re-trimmed.
pub const DEFAULT_DRIVER_CACHE_PRESSURE_MB: u64 = 3072;

/// Returns `true` if `path` matches a known Vulkan/GPU driver on-disk shader-cache
/// directory whose read-only file mapping can safely be trimmed from working set.
pub fn is_driver_shader_cache_path(path: &str) -> bool {
    let normalized = path.replace('/', "\\").to_ascii_lowercase();
    normalized.contains("\\nvidia\\glcache\\")
        || normalized.contains("\\nvidia\\perfdiskcache\\")
        || normalized.contains("\\nvidia\\dxcache\\")
        || normalized.contains("\\amd\\vkcache\\")
        || normalized.contains("\\amd\\dxcache\\")
        || normalized.contains("\\mesa\\")
        || normalized.contains("mesa_shader_cache")
}

/// Parses `STRATA_DRIVER_CACHE_PRESSURE_MB` (default `3072` MiB; `0` disables).
pub fn driver_cache_pressure_threshold_from<F: Fn(&str) -> Option<String>>(get: F) -> u64 {
    match get("STRATA_DRIVER_CACHE_PRESSURE_MB") {
        Some(raw) => match raw.trim().parse::<u64>() {
            Ok(mb) => mb.saturating_mul(MIB),
            Err(_) => DEFAULT_DRIVER_CACHE_PRESSURE_MB * MIB,
        },
        None => DEFAULT_DRIVER_CACHE_PRESSURE_MB * MIB,
    }
}

/// Reads `STRATA_DRIVER_CACHE_PRESSURE_MB` from the process environment.
pub fn driver_cache_pressure_threshold_bytes() -> u64 {
    driver_cache_pressure_threshold_from(|k| crate::envx::var(k).ok())
}

/// Summary of one driver shader-cache trim pass.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DriverCacheTrimReport {
    pub regions_found: usize,
    pub chunks_trimmed: usize,
    pub bytes_trimmed: u64,
    pub pressure_triggered: bool,
}

/// Session-long working-set trimmer for read-only mapped Vulkan driver shader-cache
/// files. Trims in 64 MiB chunks with 2 ms pauses (Windows `VirtualUnlock`, Linux
/// `madvise(MADV_DONTNEED)`) so driver caches do not force Tier 1 host memory to page.
#[derive(Debug)]
pub struct DriverCacheTrimmer {
    pub pressure_threshold_bytes: u64,
    pub chunk_bytes: usize,
    pub chunk_pause: std::time::Duration,
    trimmed_regions: HashSet<(usize, usize)>,
}

impl Default for DriverCacheTrimmer {
    fn default() -> Self {
        Self::new(driver_cache_pressure_threshold_bytes())
    }
}

impl DriverCacheTrimmer {
    pub fn new(pressure_threshold_bytes: u64) -> Self {
        Self {
            pressure_threshold_bytes,
            chunk_bytes: DRIVER_CACHE_CHUNK_BYTES,
            chunk_pause: std::time::Duration::from_millis(DRIVER_CACHE_CHUNK_PAUSE_MS),
            trimmed_regions: HashSet::new(),
        }
    }

    /// Returns `true` when available RAM is below the configured pressure threshold.
    pub fn is_under_pressure(&self, avail_ram_bytes: Option<u64>) -> bool {
        self.pressure_threshold_bytes > 0
            && avail_ram_bytes.is_some_and(|avail| avail < self.pressure_threshold_bytes)
    }

    /// Splits a `[base, base + len)` region into `chunk_bytes` slices for incremental trim.
    pub fn plan_chunks(&self, base: usize, len: usize) -> Vec<(usize, usize)> {
        let step = self.chunk_bytes.max(4096);
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < len {
            let chunk = (len - off).min(step);
            out.push((base.saturating_add(off), chunk));
            off = off.saturating_add(chunk);
        }
        out
    }

    /// Scans mapped driver shader-cache regions and trims new regions (or all regions
    /// when under RAM pressure). Safe to call periodically from a watchdog thread.
    pub fn trim_if_needed(
        &mut self,
        avail_ram_bytes: Option<u64>,
        scan_new_mappings: bool,
    ) -> DriverCacheTrimReport {
        if self.pressure_threshold_bytes == 0 && !scan_new_mappings {
            return DriverCacheTrimReport::default();
        }
        let pressure = self.is_under_pressure(avail_ram_bytes);
        if !pressure && !scan_new_mappings {
            return DriverCacheTrimReport::default();
        }
        let regions = discover_driver_cache_mappings();
        let mut report = DriverCacheTrimReport {
            regions_found: regions.len(),
            pressure_triggered: pressure,
            ..Default::default()
        };
        for (base, len) in regions {
            if !pressure && self.trimmed_regions.contains(&(base, len)) {
                continue;
            }
            let chunks = self.plan_chunks(base, len);
            for (i, (addr, chunk_len)) in chunks.iter().copied().enumerate() {
                trim_mapped_chunk(addr, chunk_len);
                report.chunks_trimmed += 1;
                report.bytes_trimmed = report.bytes_trimmed.saturating_add(chunk_len as u64);
                if i + 1 < chunks.len() && !self.chunk_pause.is_zero() {
                    std::thread::sleep(self.chunk_pause);
                }
            }
            self.trimmed_regions.insert((base, len));
        }
        report
    }
}

/// Queries current available physical RAM in bytes (best-effort, cross-platform).
pub fn query_available_ram_bytes() -> Option<u64> {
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
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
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
        // SAFETY: `status` is properly initialized with `dw_length = size_of::<MemoryStatusEx>()`.
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
            Some(status.ull_avail_phys)
        } else {
            None
        }
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Extracts the pathname field from a Linux `/proc/self/maps` line (everything
/// after the 5th whitespace-separated column), preserving spaces in filenames.
fn extract_linux_maps_pathname(line: &str) -> &str {
    let mut rest = line.trim_start();
    for _ in 0..5 {
        let Some(ws) = rest.find(char::is_whitespace) else {
            return "";
        };
        rest = rest[ws..].trim_start();
    }
    rest.trim_end()
}

/// Returns `true` iff a Windows `MEMORY_BASIC_INFORMATION` entry is a committed,
/// file-mapped, read-only region without `PAGE_GUARD`.
pub(crate) const fn is_readonly_unprotected_mapping(state: u32, type_: u32, protect: u32) -> bool {
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_MAPPED: u32 = 0x40000;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_GUARD: u32 = 0x100;
    state == MEM_COMMIT
        && type_ == MEM_MAPPED
        && (protect & PAGE_GUARD) == 0
        && (protect & 0xFF) == PAGE_READONLY
}

/// Parses a Linux `/proc/self/maps` text block and returns `(base, len)` for
/// read-only mapped driver shader-cache files.
pub fn parse_linux_driver_cache_maps(maps_text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for line in maps_text.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else {
            continue;
        };
        let Some(perms) = parts.next() else {
            continue;
        };
        if !perms.starts_with("r--") {
            continue;
        }
        let path = extract_linux_maps_pathname(line);
        if !is_driver_shader_cache_path(path) {
            continue;
        }
        let Some((start_hex, end_hex)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (
            usize::from_str_radix(start_hex, 16),
            usize::from_str_radix(end_hex, 16),
        ) else {
            continue;
        };
        if end > start {
            out.push((start, end - start));
        }
    }
    out
}

fn discover_driver_cache_mappings() -> Vec<(usize, usize)> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryBasicInformation {
            base_address: *mut core::ffi::c_void,
            allocation_base: *mut core::ffi::c_void,
            allocation_protect: u32,
            #[cfg(target_pointer_width = "64")]
            partition_id: u16,
            region_size: usize,
            state: u32,
            protect: u32,
            type_: u32,
        }
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn VirtualQuery(
                lp_address: *const core::ffi::c_void,
                lp_buffer: *mut MemoryBasicInformation,
                dw_length: usize,
            ) -> usize;
            fn K32GetMappedFileNameW(
                h_process: *mut core::ffi::c_void,
                lpv: *mut core::ffi::c_void,
                lp_filename: *mut u16,
                n_size: u32,
            ) -> u32;
        }
        let mut out = Vec::new();
        let mut cursor: usize = 0;
        let mut name_buf = [0u16; 512];
        // SAFETY: Read-only inspection of the current process's own virtual memory table.
        let proc = unsafe { GetCurrentProcess() };
        loop {
            let mut mbi = std::mem::MaybeUninit::<MemoryBasicInformation>::zeroed();
            let ret = unsafe {
                VirtualQuery(
                    cursor as *const core::ffi::c_void,
                    mbi.as_mut_ptr(),
                    std::mem::size_of::<MemoryBasicInformation>(),
                )
            };
            if ret == 0 {
                break;
            }
            let mbi = unsafe { mbi.assume_init() };
            let region_size = mbi.region_size;
            if region_size == 0 {
                break;
            }
            if is_readonly_unprotected_mapping(mbi.state, mbi.type_, mbi.protect) {
                let len = unsafe {
                    K32GetMappedFileNameW(
                        proc,
                        mbi.base_address,
                        name_buf.as_mut_ptr(),
                        name_buf.len() as u32,
                    )
                } as usize;
                if len > 0 && len <= name_buf.len() {
                    let path = String::from_utf16_lossy(&name_buf[..len]);
                    if is_driver_shader_cache_path(&path) {
                        out.push((mbi.base_address as usize, region_size));
                    }
                }
            }
            let Some(next) = (mbi.base_address as usize).checked_add(region_size) else {
                break;
            };
            if next <= cursor {
                break;
            }
            cursor = next;
        }
        out
    }
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/maps")
            .map(|text| parse_linux_driver_cache_maps(&text))
            .unwrap_or_default()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

fn trim_mapped_chunk(addr: usize, len: usize) {
    if addr == 0 || len == 0 {
        return;
    }
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn VirtualUnlock(lp_address: *const core::ffi::c_void, dw_size: usize) -> i32;
        }
        // SAFETY: `VirtualUnlock` on a read-only mapped file is a safe advisory hint
        // to remove resident pages from the process working set without unmapping them.
        let _ = unsafe { VirtualUnlock(addr as *const core::ffi::c_void, len) };
    }
    #[cfg(target_os = "linux")]
    {
        const MADV_DONTNEED: i32 = 4;
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
        }
        // SAFETY: `MADV_DONTNEED` on a read-only file-backed mapping safely drops
        // clean page-cache references from the process RSS; future reads reload from disk.
        let _ = unsafe { madvise(addr as *mut core::ffi::c_void, len, MADV_DONTNEED) };
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (addr, len);
    }
}

#[cfg(test)]
mod driver_cache_trimmer_tests {
    use super::*;

    #[test]
    fn matches_vulkan_driver_shader_cache_paths() {
        assert!(is_driver_shader_cache_path(
            r"\Device\HarddiskVolume3\Users\u\AppData\Local\NVIDIA\GLCache\abc.bin"
        ));
        assert!(is_driver_shader_cache_path(
            r"C:\Users\u\AppData\LocalLow\NVIDIA\PerfdiskCache\cache.toc"
        ));
        assert!(is_driver_shader_cache_path(
            r"C:\Users\u\AppData\Local\AMD\VkCache\shader.bin"
        ));
        assert!(is_driver_shader_cache_path(
            "/home/user/.cache/mesa/shader_db/01.bin"
        ));
        assert!(is_driver_shader_cache_path(
            "/home/user/.cache/mesa_shader_cache/index"
        ));
        assert!(!is_driver_shader_cache_path(
            r"C:\Games\Title\assets\textures.pak"
        ));
    }

    #[test]
    fn chunks_large_cache_regions_into_64_mib_slices_and_checks_pressure() {
        let trimmer = DriverCacheTrimmer::new(3072 * MIB);
        assert!(trimmer.is_under_pressure(Some(2048 * MIB)));
        assert!(!trimmer.is_under_pressure(Some(4096 * MIB)));
        assert!(!trimmer.is_under_pressure(None));

        let chunks = trimmer.plan_chunks(0x1000_0000, 150 * 1024 * 1024);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], (0x1000_0000, 64 * 1024 * 1024));
        assert_eq!(chunks[1], (0x1400_0000, 64 * 1024 * 1024));
        assert_eq!(chunks[2], (0x1800_0000, 22 * 1024 * 1024));
    }

    #[test]
    fn parses_linux_proc_maps_for_driver_caches() {
        let sample = "\
7f0000000000-7f0004000000 r--s 00000000 08:01 1234 /home/u/.cache/mesa/vk_cache.bin
7f0004000000-7f0005000000 rw-p 00000000 08:01 1235 /home/u/.cache/mesa/writable.bin
7f0005000000-7f0006000000 r--p 00000000 08:01 1236 /usr/lib/libvulkan.so.1
";
        let regions = parse_linux_driver_cache_maps(sample);
        assert_eq!(regions, vec![(0x7f00_0000_0000, 0x0400_0000)]);
    }

    #[test]
    fn parses_linux_proc_maps_paths_containing_spaces() {
        let sample = "\
7f1000000000-7f1002000000 r--s 00000000 08:01 5678   /home/user/My Games/mesa_shader_cache/my cache.bin
7f1002000000-7f1003000000 r--p 00000000 08:01 5679   /home/user/My Games/normal file.bin
7f1003000000-7f1004000000 r--p 00000000 00:00 0
";
        let regions = parse_linux_driver_cache_maps(sample);
        assert_eq!(regions, vec![(0x7f10_0000_0000, 0x0200_0000)]);
    }

    #[test]
    fn windows_mapping_filter_excludes_page_guard() {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_MAPPED: u32 = 0x40000;
        const PAGE_READONLY: u32 = 0x02;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_GUARD: u32 = 0x100;

        assert!(is_readonly_unprotected_mapping(
            MEM_COMMIT,
            MEM_MAPPED,
            PAGE_READONLY
        ));
        assert!(!is_readonly_unprotected_mapping(
            MEM_COMMIT,
            MEM_MAPPED,
            PAGE_READONLY | PAGE_GUARD
        ));
        assert!(!is_readonly_unprotected_mapping(
            MEM_COMMIT,
            MEM_MAPPED,
            PAGE_READWRITE
        ));
    }

    #[test]
    fn wddm_futile_reclaim_backoff_softens_plateau_but_respects_hard_ceiling_and_local() {
        let mut tracker = WddmPressureTracker::default();
        let plateau = WddmMemorySnapshot {
            local_usage_bytes: 4 * GIB,
            local_budget_bytes: 8 * GIB,
            shared_usage_bytes: 90 * MIB,
            shared_budget_bytes: 100 * MIB,
        };
        // Initially 90% shared is Critical.
        assert_eq!(
            tracker.evaluate_at(plateau, 1_000),
            MemoryPressureLevel::Critical
        );
        // Futile reclaim (<16 MiB freed) enters 10s backoff -> softens to Elevated.
        tracker.record_reclaim_outcome(2 * MIB, 1_000);
        assert!(tracker.in_backoff(5_000));
        assert_eq!(
            tracker.evaluate_at(plateau, 5_000),
            MemoryPressureLevel::Elevated
        );
        // Hard ceiling (>=95% shared) bypasses backoff.
        let hard = WddmMemorySnapshot {
            shared_usage_bytes: 95 * MIB,
            ..plateau
        };
        assert_eq!(
            tracker.evaluate_at(hard, 5_000),
            MemoryPressureLevel::Critical
        );
        // Local VRAM critical (>=92%) bypasses shared backoff.
        let local_crit = WddmMemorySnapshot {
            local_usage_bytes: 93 * MIB,
            local_budget_bytes: 100 * MIB,
            ..plateau
        };
        assert_eq!(
            tracker.evaluate_at(local_crit, 5_000),
            MemoryPressureLevel::Critical
        );
        // After 10s backoff expires, plateau is Critical again.
        assert!(!tracker.in_backoff(11_000));
        assert_eq!(
            tracker.evaluate_at(plateau, 11_000),
            MemoryPressureLevel::Critical
        );
    }

    #[test]
    fn zero_page_heap_trimmer_filters_non_zero_rebound_and_caps_pass() {
        let gib = 1024 * 1024 * 1024;
        assert!(zero_page_trim_enabled_from(Some(4 * gib), |_| None));
        assert!(!zero_page_trim_enabled_from(Some(8 * gib), |_| None));
        assert!(zero_page_trim_enabled_from(Some(16 * gib), |_| {
            Some("1".into())
        }));
        assert!(!zero_page_trim_enabled_from(Some(4 * gib), |_| {
            Some("0".into())
        }));

        assert!(is_all_zero_block(&[0u8; 64]));
        let mut nonzero = [0u8; 64];
        nonzero[63] = 1;
        assert!(!is_all_zero_block(&nonzero));

        let mut trimmer = ZeroPageHeapTrimmer::new(true);
        // 3 rebounds pin the block permanently against further trimming.
        trimmer.note_rebound(0x1000);
        trimmer.note_rebound(0x1000);
        assert!(trimmer.can_trim_block(0x1000));
        trimmer.note_rebound(0x1000);
        assert!(!trimmer.can_trim_block(0x1000));

        let zero_block = vec![0u8; 64 * 1024];
        let mut dirty_block = vec![0u8; 64 * 1024];
        dirty_block[1024] = 0xAA;
        let blocks = [
            (0x1000u64, zero_block.as_slice()),  // skipped (rebound >= 3)
            (0x2000u64, dirty_block.as_slice()), // skipped (non-zero)
            (0x3000u64, zero_block.as_slice()),  // trimmed
        ];
        let chosen = trimmer.select_trimmable(&blocks);
        assert_eq!(chosen, vec![(0x3000u64, 64 * 1024)]);
    }

    #[test]
    fn zero_page_heap_trimmer_caps_single_pass_at_64_mib() {
        let trimmer = ZeroPageHeapTrimmer::new(true);
        let zero = vec![0u8; 64 * 1024];
        let many: Vec<(u64, &[u8])> = (0..1200u64)
            .map(|i| (i * 65_536, zero.as_slice()))
            .collect();
        let chosen = trimmer.select_trimmable(&many);
        let total: usize = chosen.iter().map(|&(_, len)| len).sum();
        assert_eq!(total, ZERO_PAGE_MAX_BYTES_PER_PASS);
    }
}

/// Maximum bytes trimmed per pass by [`ZeroPageHeapTrimmer`] (64 MiB).
pub const ZERO_PAGE_MAX_BYTES_PER_PASS: usize = 64 * 1024 * 1024;
/// Blocks rebound at least this many times are pinned against future trimming.
pub const ZERO_PAGE_MAX_REBOUNDS: u32 = 3;

/// Auto-enables zero-page heap trimming when available RAM is below `6 GiB`,
/// unless overridden by `STRATA_ZERO_PAGE_TRIM`.
pub fn zero_page_trim_enabled(available_ram_bytes: Option<u64>) -> bool {
    zero_page_trim_enabled_from(available_ram_bytes, |k| crate::envx::var(k).ok())
}

pub fn zero_page_trim_enabled_from<F: Fn(&str) -> Option<String>>(
    available_ram_bytes: Option<u64>,
    get: F,
) -> bool {
    const SIX_GIB: u64 = 6 * 1024 * 1024 * 1024;
    match get("STRATA_ZERO_PAGE_TRIM") {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => available_ram_bytes.is_some_and(|avail| avail < SIX_GIB),
    }
}

/// Fast word-aligned check for whether a slice contains only zero bytes.
#[inline]
pub fn is_all_zero_block(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    if !chunks.all(|c| {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(c);
        u64::from_ne_bytes(buf) == 0
    }) {
        return false;
    }
    chunks.remainder().iter().all(|&b| b == 0)
}

/// Identifies all-zero 64 KiB heap blocks eligible for advisory trimming under
/// low RAM pressure, skipping blocks that repeatedly rebound (`>= 3` faults).
#[derive(Debug, Default)]
pub struct ZeroPageHeapTrimmer {
    pub enabled: bool,
    rebounds: std::collections::HashMap<u64, u32>,
}

impl ZeroPageHeapTrimmer {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            rebounds: std::collections::HashMap::new(),
        }
    }

    pub fn note_rebound(&mut self, block_addr: u64) {
        let count = self.rebounds.entry(block_addr).or_insert(0);
        *count = count.saturating_add(1);
    }

    #[inline]
    pub fn can_trim_block(&self, block_addr: u64) -> bool {
        self.rebounds.get(&block_addr).copied().unwrap_or(0) < ZERO_PAGE_MAX_REBOUNDS
    }

    /// Selects up to [`ZERO_PAGE_MAX_BYTES_PER_PASS`] bytes of all-zero blocks
    /// that have not exceeded [`ZERO_PAGE_MAX_REBOUNDS`].
    pub fn select_trimmable(&self, blocks: &[(u64, &[u8])]) -> Vec<(u64, usize)> {
        if !self.enabled {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut budgeted = 0usize;
        for &(addr, bytes) in blocks {
            if bytes.is_empty() || !self.can_trim_block(addr) {
                continue;
            }
            if budgeted.saturating_add(bytes.len()) > ZERO_PAGE_MAX_BYTES_PER_PASS {
                break;
            }
            if is_all_zero_block(bytes) {
                out.push((addr, bytes.len()));
                budgeted += bytes.len();
            }
        }
        out
    }
}
