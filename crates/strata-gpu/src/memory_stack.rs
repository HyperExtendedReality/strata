//! Vendor-agnostic Vulkan 1.3+ Memory Stack:
//! - Bindless feedback eviction & slot parking (evict idle textures unread for `idle_window_s`)
//! - Transient ring trimming (shrink post-burst detile/staging rings back to baseline)
//! - 64 KiB slab packing for 256-byte indirect budgets & command preludes
//! - 1 MiB chunked / 64-byte cache-line dirty comparison for UMA coherence
//! - Per-category VRAM/RAM telemetry (`ramline`) & 14-bucket texture streaming latency (`texlate`)

use std::collections::HashMap;

/// Size of a packed slab for 256-byte indirect budgets / command preludes (64 KiB).
pub const PACKED_SLAB_BYTES: u64 = 64 * 1024;
/// Slot stride inside a packed budget slab (256 bytes).
pub const BUDGET_SLOT_BYTES: u64 = 256;
/// Chunk size for piecewise shadow-buffer diffing (1 MiB).
pub const COMPARE_PIECE_BYTES: usize = 1024 * 1024;
/// Cache-line granularity for CPU-vs-GPU dirty chunk detection (64 bytes).
pub const DIRTY_CHUNK_BYTES: usize = 64;

/// State of a bindless texture slot tracked by [`BindlessFeedbackEvictor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Resident,
    Parked,
    Evicted,
}

#[derive(Debug, Clone, Copy)]
struct TrackedSlot {
    created_sec: u64,
    last_read_sec: u64,
    bytes: u64,
    view_hash: u64,
    state: SlotState,
}

/// Bindless texture feedback evictor with slot parking.
///
/// Shaders instrumented with `STRATA_BINDLESS_FEEDBACK=1` set a read bit per
/// sampled slot. Slots that lived the full `idle_window_s` without being read
/// are evicted when VRAM usage exceeds `high_water_pct`, down to `low_water_pct`.
/// Re-writing the same view hash to an evicted slot parks it without re-allocating
/// until the GPU actually reads it.
#[derive(Debug)]
pub struct BindlessFeedbackEvictor {
    slots: HashMap<u32, TrackedSlot>,
    idle_window_s: u64,
    high_water_bytes: u64,
    low_water_bytes: u64,
    resident_bytes: u64,
    pub evictions: u64,
    pub parked_hits: u64,
}

impl BindlessFeedbackEvictor {
    pub fn new(idle_window_s: u64, high_water_bytes: u64, low_water_bytes: u64) -> Self {
        Self {
            slots: HashMap::new(),
            idle_window_s,
            high_water_bytes,
            low_water_bytes: low_water_bytes.min(high_water_bytes),
            resident_bytes: 0,
            evictions: 0,
            parked_hits: 0,
        }
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub fn high_water_bytes(&self) -> u64 {
        self.high_water_bytes
    }

    pub fn set_watermarks(&mut self, high: u64, low: u64) {
        self.high_water_bytes = high;
        self.low_water_bytes = low.min(high);
    }

    /// Stops tracking `slot` (its resource was destroyed).
    pub fn forget(&mut self, slot: u32) {
        if let Some(e) = self.slots.remove(&slot)
            && e.state == SlotState::Resident
        {
            self.resident_bytes = self.resident_bytes.saturating_sub(e.bytes);
        }
    }

    /// Record a descriptor write to `slot`. If the slot was evicted and the title
    /// writes the exact same `view_hash`, park it instead of re-allocating VRAM.
    pub fn on_write(&mut self, slot: u32, view_hash: u64, bytes: u64, now_sec: u64) -> SlotState {
        if let Some(existing) = self.slots.get_mut(&slot) {
            if existing.state == SlotState::Evicted && existing.view_hash == view_hash {
                existing.state = SlotState::Parked;
                self.parked_hits = self.parked_hits.saturating_add(1);
                return SlotState::Parked;
            }
            if existing.state == SlotState::Resident {
                self.resident_bytes = self.resident_bytes.saturating_sub(existing.bytes);
            }
        }
        self.slots.insert(
            slot,
            TrackedSlot {
                created_sec: now_sec,
                last_read_sec: now_sec,
                bytes,
                view_hash,
                state: SlotState::Resident,
            },
        );
        self.resident_bytes = self.resident_bytes.saturating_add(bytes);
        SlotState::Resident
    }

    /// Record GPU shader feedback indicating `slot` was sampled at `now_sec`.
    pub fn on_gpu_read(&mut self, slot: u32, now_sec: u64) {
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.last_read_sec = now_sec;
            if entry.state != SlotState::Resident {
                entry.state = SlotState::Resident;
                self.resident_bytes = self.resident_bytes.saturating_add(entry.bytes);
            }
        }
    }

    /// Evict oldest eligible slots (those that lived the full `idle_window_s` unread)
    /// while `resident_bytes > high_water_bytes`, stopping once `<= low_water_bytes`.
    pub fn sweep(&mut self, now_sec: u64) -> Vec<u32> {
        self.sweep_at_most(now_sec, usize::MAX, |_| true)
    }

    /// How long an image goes unread before it may be let go.
    pub(crate) fn set_idle_window(&mut self, seconds: u64) {
        self.idle_window_s = seconds;
    }

    pub(crate) fn sweep_at_most(
        &mut self,
        now_sec: u64,
        limit: usize,
        eligible: impl Fn(u32) -> bool,
    ) -> Vec<u32> {
        if self.resident_bytes <= self.high_water_bytes {
            return Vec::new();
        }
        let mut candidates: Vec<(u64, u32)> = self
            .slots
            .iter()
            .filter(|&(&slot, e)| {
                e.state == SlotState::Resident
                    && now_sec.saturating_sub(e.created_sec) >= self.idle_window_s
                    && now_sec.saturating_sub(e.last_read_sec) >= self.idle_window_s
                    && eligible(slot)
            })
            .map(|(&slot, e)| (e.last_read_sec, slot))
            .collect();
        candidates.sort_unstable();

        let mut evicted = Vec::new();
        for (_, slot) in candidates.into_iter().take(limit) {
            if self.resident_bytes <= self.low_water_bytes {
                break;
            }
            if let Some(entry) = self.slots.get_mut(&slot) {
                entry.state = SlotState::Evicted;
                self.resident_bytes = self.resident_bytes.saturating_sub(entry.bytes);
                self.evictions = self.evictions.saturating_add(1);
                evicted.push(slot);
            }
        }
        evicted
    }

    /// Default 1-minute table-read grace window (`STRATA_SLOT_EVICT=1`, M4).
    pub const DEFAULT_SLOT_EVICT_GRACE_SECS: u64 = 60;

    /// Evicts idle table-backed textures under VRAM pressure enforcing at least
    /// `grace_secs` (default 60 s) since last table read and creation (M4).
    pub fn sweep_with_grace(&mut self, now_sec: u64, grace_secs: u64) -> Vec<u32> {
        let prev = self.idle_window_s;
        self.idle_window_s = grace_secs;
        let evicted = self.sweep(now_sec);
        self.idle_window_s = prev;
        evicted
    }

    /// Panic-safe slot eviction (M4): invokes `on_evict(slot)` inside
    /// `catch_unwind` and only transitions the slot to `SlotState::Evicted` if
    /// the callback succeeds, preventing `resident_bytes` corruption on panic.
    pub fn evict_slot_panic_safe(
        &mut self,
        slot: u32,
        on_evict: impl FnOnce(u32) + std::panic::UnwindSafe,
    ) -> Result<bool, ()> {
        let is_resident = self
            .slots
            .get(&slot)
            .is_some_and(|e| e.state == SlotState::Resident);
        if !is_resident {
            return Ok(false);
        }
        if std::panic::catch_unwind(move || on_evict(slot)).is_err() {
            return Err(());
        }
        if let Some(entry) = self.slots.get_mut(&slot) {
            entry.state = SlotState::Evicted;
            self.resident_bytes = self.resident_bytes.saturating_sub(entry.bytes);
            self.evictions = self.evictions.saturating_add(1);
            return Ok(true);
        }
        Ok(false)
    }
}

/// Manages shrinking transient GPU rings (e.g. detile/staging buffers) back to
/// a steady-state baseline after loading bursts finish.
#[derive(Debug, Clone)]
pub struct TransientRingTrimmer {
    pub baseline_bytes: u64,
    pub current_bytes: u64,
    pub peak_recent_bytes: u64,
    idle_windows: u32,
    shrink_after_windows: u32,
}

impl TransientRingTrimmer {
    pub fn new(baseline_bytes: u64, shrink_after_windows: u32) -> Self {
        Self {
            baseline_bytes,
            current_bytes: baseline_bytes,
            peak_recent_bytes: 0,
            idle_windows: 0,
            shrink_after_windows: shrink_after_windows.max(1),
        }
    }

    /// Record bytes required during a frame; grows `current_bytes` if needed.
    pub fn record_usage(&mut self, used_bytes: u64) {
        if used_bytes > self.peak_recent_bytes {
            self.peak_recent_bytes = used_bytes;
        }
        if used_bytes > self.current_bytes {
            // `next_power_of_two` overflows (panic/0) above 2^63: keep the exact size.
            self.current_bytes = used_bytes.checked_next_power_of_two().unwrap_or(used_bytes);
            self.idle_windows = 0;
        }
    }

    /// Periodic tick (e.g. every 30s). Returns `Some(new_bytes)` when the ring should shrink.
    pub fn tick_trim(&mut self) -> Option<u64> {
        let peak = std::mem::take(&mut self.peak_recent_bytes);
        if self.current_bytes > self.baseline_bytes && peak <= self.baseline_bytes {
            self.idle_windows = self.idle_windows.saturating_add(1);
            if self.idle_windows >= self.shrink_after_windows {
                self.current_bytes = self.baseline_bytes;
                self.idle_windows = 0;
                return Some(self.baseline_bytes);
            }
        } else {
            self.idle_windows = 0;
        }
        None
    }
}

/// Packs 256-byte indirect-work budgets / preludes into shared 64 KiB BDA slabs,
/// recycling slabs by GPU completion epoch and shrinking idle high-water slabs.
#[derive(Debug, Default)]
pub struct BudgetSlabPacker {
    slabs: Vec<(u64, u32, u64)>, // (base_bda, used_slots, last_epoch)
}

impl BudgetSlabPacker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_slab(&mut self, base_bda: u64) {
        self.slabs.push((base_bda, 0, 0));
    }

    /// Allocate one 256-byte slot inside an existing 64 KiB slab.
    pub fn alloc_slot(&mut self) -> Option<u64> {
        self.alloc_slot_for_epoch(0)
    }

    /// Allocate one 256-byte slot tagged with the submitting GPU epoch.
    pub fn alloc_slot_for_epoch(&mut self, epoch: u64) -> Option<u64> {
        let max_slots = (PACKED_SLAB_BYTES / BUDGET_SLOT_BYTES) as u32;
        for (base, used, last_epoch) in &mut self.slabs {
            if *used < max_slots {
                // A slab whose span would wrap the address space is unusable.
                let Some(addr) = base.checked_add(u64::from(*used) * BUDGET_SLOT_BYTES) else {
                    continue;
                };
                *used += 1;
                *last_epoch = (*last_epoch).max(epoch);
                return Some(addr);
            }
        }
        None
    }

    /// Reclaim all slabs whose last submitting epoch has completed on the GPU.
    pub fn reclaim_completed(&mut self, completed_epoch: u64) -> usize {
        let mut reclaimed = 0;
        for (_, used, last_epoch) in &mut self.slabs {
            if *used > 0 && *last_epoch <= completed_epoch {
                *used = 0;
                reclaimed += 1;
            }
        }
        reclaimed
    }

    /// Drop idle slabs above `keep_min_slabs` and return their base BDAs for freeing.
    pub fn shrink_idle(&mut self, keep_min_slabs: usize) -> Vec<u64> {
        let mut freed = Vec::new();
        let mut i = self.slabs.len();
        while i > 0 && self.slabs.len() > keep_min_slabs {
            i -= 1;
            if self.slabs[i].1 == 0 {
                freed.push(self.slabs.remove(i).0);
            }
        }
        freed
    }

    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }
}

/// Compare two shadow buffers in bounded 1 MiB pieces and return changed 64-byte
/// cache-line chunk indices so CPU uploads never clobber adjacent GPU writes.
pub fn diff_dirty_64b_chunks(current: &[u8], last_synced: &[u8]) -> Vec<usize> {
    let len = current.len().min(last_synced.len());
    let mut dirty = Vec::new();
    let mut piece_off = 0usize;
    while piece_off < len {
        let piece_end = (piece_off + COMPARE_PIECE_BYTES).min(len);
        let cur_piece = &current[piece_off..piece_end];
        let old_piece = &last_synced[piece_off..piece_end];
        let mut local = 0usize;
        while local < cur_piece.len() {
            let end = (local + DIRTY_CHUNK_BYTES).min(cur_piece.len());
            if cur_piece[local..end] != old_piece[local..end] {
                dirty.push((piece_off + local) / DIRTY_CHUNK_BYTES);
            }
            local += DIRTY_CHUNK_BYTES;
        }
        piece_off = piece_end;
    }
    dirty
}

/// 14-bucket logarithmic latency histogram (in microseconds) for texture streaming stages.
#[derive(Debug, Default, Clone)]
pub struct LatencyHistogram {
    pub buckets: [u64; 14],
    pub total_samples: u64,
    pub max_us: u64,
}

impl LatencyHistogram {
    /// Record a sample in microseconds (`<100us`, `<200us`, ..., `>=819.2ms`).
    pub fn record_us(&mut self, us: u64) {
        self.total_samples = self.total_samples.saturating_add(1);
        if us > self.max_us {
            self.max_us = us;
        }
        let mut idx = 0usize;
        let mut threshold = 100u64;
        while idx < 13 && us >= threshold {
            threshold *= 2;
            idx += 1;
        }
        self.buckets[idx] = self.buckets[idx].saturating_add(1);
    }
}

/// Per-category VRAM/RAM memory telemetry (`ramline` equivalent).
#[derive(Debug, Default, Clone)]
pub struct MemoryTelemetry {
    pub vram_textures_bytes: u64,
    pub vram_buffers_bytes: u64,
    pub vram_rt_as_bytes: u64,
    pub vram_staging_bytes: u64,
    pub host_commit_bytes: u64,
    pub detile_latency: LatencyHistogram,
    pub upload_latency: LatencyHistogram,
}

impl MemoryTelemetry {
    pub fn total_vram_bytes(&self) -> u64 {
        self.vram_textures_bytes
            .saturating_add(self.vram_buffers_bytes)
            .saturating_add(self.vram_rt_as_bytes)
            .saturating_add(self.vram_staging_bytes)
    }

    pub fn to_csv_line(&self, elapsed_s: u64) -> String {
        format!(
            "{},{},{},{},{},{},{}",
            elapsed_s,
            self.total_vram_bytes() / (1024 * 1024),
            self.vram_textures_bytes / (1024 * 1024),
            self.vram_buffers_bytes / (1024 * 1024),
            self.vram_rt_as_bytes / (1024 * 1024),
            self.vram_staging_bytes / (1024 * 1024),
            self.host_commit_bytes / (1024 * 1024),
        )
    }
}

/// Generation counter for Tier-1 host/section external-memory mappings.
pub static MAPPING_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub fn mapping_gen() -> u64 {
    MAPPING_GEN.load(std::sync::atomic::Ordering::Acquire)
}

pub fn bump_mapping_gen() -> u64 {
    MAPPING_GEN
        .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
        .wrapping_add(1)
}

/// Upper bound on distinct hot cards (64 KiB each, 64 GiB of address space) before
/// the tracker degrades to treating every card as hot.
pub const MAX_HOT_CARDS: usize = 1 << 20;
/// Upper bound on queued touched spans.
pub const MAX_TOUCHED_SPANS: usize = 1 << 16;

#[derive(Debug, Clone)]
/// Hot/lean GPU memory compare tracker (`CARD_COMPARE_EVERY = 30`): sweeps all
/// GPU-writable ranges every `N` submissions and only hot 64 KiB cards in
/// between, with overlapping-span coalescing and dirty-only `CARD_TOUCHED`.
pub struct CardHeatTracker {
    pub compare_every: u64,
    submission: u64,
    hot_cards: std::collections::BTreeSet<u64>,
    all_hot: bool,
    touched: Vec<(u64, u64)>,
}

impl Default for CardHeatTracker {
    fn default() -> Self {
        Self::new(30)
    }
}

impl CardHeatTracker {
    pub const CARD_BYTES: u64 = 64 * 1024;

    pub fn new(compare_every: u64) -> Self {
        Self {
            compare_every: compare_every.max(1),
            submission: 0,
            hot_cards: std::collections::BTreeSet::new(),
            all_hot: false,
            touched: Vec::new(),
        }
    }

    pub fn mark_touched(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        if self.touched.len() >= MAX_TOUCHED_SPANS {
            crate::dirty_log::compact_ranges(&mut self.touched);
            if self.touched.len() >= MAX_TOUCHED_SPANS {
                // Fragmented writes still need to stay bounded. Keep a
                // conservative span covering every queued touch.
                let first = self.touched[0].0;
                let (last, len) = self.touched[self.touched.len() - 1];
                self.touched[0] = (first, last.saturating_add(len) - first);
                self.touched.truncate(1);
            }
        }
        self.touched.push((addr, len));
        if self.all_hot {
            return;
        }
        let first = addr / Self::CARD_BYTES;
        let last = addr.saturating_add(len - 1) / Self::CARD_BYTES;
        // Bounded: a huge span (or too many distinct cards) degrades to
        // "everything hot" (more compares, never a missed one) instead of
        // looping ~2^48 times or growing without limit.
        if last - first >= MAX_HOT_CARDS as u64 {
            self.all_hot = true;
            self.hot_cards.clear();
            return;
        }
        for c in first..=last {
            self.hot_cards.insert(c);
        }
        if self.hot_cards.len() > MAX_HOT_CARDS {
            self.all_hot = true;
            self.hot_cards.clear();
        }
    }

    /// Advances submission counter and returns `true` if this submission should
    /// run a full sweep across all GPU-writable ranges.
    pub fn next_submission_is_full_sweep(&mut self) -> bool {
        self.submission = self.submission.wrapping_add(1);
        self.submission % self.compare_every == 0
    }

    pub fn is_card_hot(&self, addr: u64) -> bool {
        self.all_hot || self.hot_cards.contains(&(addr / Self::CARD_BYTES))
    }

    /// Filters GPU-mirror compares by `is_card_hot` between `N`-submission full sweeps.
    pub fn should_compare_range(&self, addr: u64, full_sweep: bool) -> bool {
        full_sweep || self.is_card_hot(addr)
    }

    /// Coalesces overlapping or adjacent `[addr, len)` spans in-place.
    pub fn coalesce_overlapping_spans(spans: &mut Vec<(u64, u64)>) {
        crate::dirty_log::compact_ranges(spans);
    }

    /// 64-byte chunked diff for 1 MiB regions (`diff_dirty_64b_chunks`), returning
    /// coalesced `[addr, len)` dirty ranges without allocating per-byte bitmaps.
    pub fn diff_dirty_64b_chunks(old: &[u8], new: &[u8], base_addr: u64) -> Vec<(u64, u64)> {
        let len = old.len().min(new.len());
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < len {
            let end = (off + 64).min(len);
            if old[off..end] != new[off..end] {
                out.push((base_addr.saturating_add(off as u64), (end - off) as u64));
            }
            off = end;
        }
        crate::dirty_log::compact_ranges(&mut out);
        out
    }

    /// Drains and coalesces `CARD_TOUCHED` spans.
    pub fn take_touched_spans(&mut self) -> Vec<(u64, u64)> {
        let mut out = std::mem::take(&mut self.touched);
        crate::dirty_log::compact_ranges(&mut out);
        out
    }
}

/// Tracks 30-second periodic `VkCommandPool` destroy/recreate intervals and
/// shared prelude pool idle cap (64).
#[derive(Debug, Clone)]
pub struct CommandPoolTrimTracker {
    pub trim_interval: std::time::Duration,
    pub max_idle_prelude_pools: usize,
    last_trim: std::time::Instant,
}

impl Default for CommandPoolTrimTracker {
    fn default() -> Self {
        Self {
            trim_interval: std::time::Duration::from_secs(30),
            max_idle_prelude_pools: 64,
            last_trim: std::time::Instant::now(),
        }
    }
}

impl CommandPoolTrimTracker {
    pub fn should_recreate_pool(&mut self) -> bool {
        if self.last_trim.elapsed() >= self.trim_interval {
            self.last_trim = std::time::Instant::now();
            true
        } else {
            false
        }
    }
}

/// Shared prelude command-allocator pool with 30-second periodic trim (M7).
///
/// Reuses idle prelude command pools up to `max_idle_prelude_pools` (64) and
/// periodically flags allocators whose peak recording high-water mark exceeds
/// `high_water_trim_bytes` for destroy/recreate so command memory does not
/// stay pinned at loading-burst peaks.
#[derive(Debug)]
pub struct SharedPreludePool {
    next_id: u64,
    idle: Vec<(u64, u64)>, // (pool_id, peak_recorded_bytes)
    pub max_idle_pools: usize,
    pub high_water_trim_bytes: u64,
    pub trim_interval_secs: u64,
    last_trim_sec: u64,
}

impl Default for SharedPreludePool {
    fn default() -> Self {
        Self {
            next_id: 1,
            idle: Vec::new(),
            max_idle_pools: 64,
            high_water_trim_bytes: 4 * 1024 * 1024,
            trim_interval_secs: 30,
            last_trim_sec: 0,
        }
    }
}

impl SharedPreludePool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Acquires a reusable prelude pool ID, or allocates a new one if none are idle.
    pub fn acquire(&mut self) -> u64 {
        if let Some((id, _)) = self.idle.pop() {
            id
        } else {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1).max(1);
            id
        }
    }

    /// Returns a prelude pool ID to the shared idle list. Returns `Some(id)` if
    /// the idle list is full and the caller should destroy this pool immediately.
    pub fn release(&mut self, id: u64, peak_recorded_bytes: u64) -> Option<u64> {
        if self.idle.len() >= self.max_idle_pools {
            return Some(id);
        }
        self.idle.push((id, peak_recorded_bytes));
        None
    }

    /// Periodic 30-second trim tick: returns pool IDs whose peak recording
    /// high-water mark exceeds `high_water_trim_bytes` so the caller can
    /// destroy and recreate them.
    pub fn tick_trim_at(&mut self, now_sec: u64) -> Vec<u64> {
        if now_sec.saturating_sub(self.last_trim_sec) < self.trim_interval_secs {
            return Vec::new();
        }
        self.last_trim_sec = now_sec;
        let mut to_destroy = Vec::new();
        let threshold = self.high_water_trim_bytes;
        self.idle.retain(|&(id, peak)| {
            if peak > threshold {
                to_destroy.push(id);
                false
            } else {
                true
            }
        });
        to_destroy
    }

    pub fn idle_count(&self) -> usize {
        self.idle.len()
    }
}

/// Quarter-octave staging pool size class (64 KiB floor, <= 25% waste, Item 34).
pub fn quarter_octave_class(size: u64) -> u64 {
    let clamped = size.max(64 * 1024);
    let log2 = 63 - clamped.leading_zeros();
    let base = 1u64 << log2;
    let step = (base >> 2).max(16 * 1024);
    let rem = clamped.saturating_sub(base);
    // Saturate instead of overflowing for sizes near 2^64.
    base.saturating_add(rem.div_ceil(step).saturating_mul(step))
}

/// 8-byte XOR `first_difference` / `last_difference` byte-range diffing (Item 36).
pub fn xor_diff_range(a: &[u8], b: &[u8]) -> Option<(usize, usize)> {
    let len = a.len().min(b.len());
    let mut first: Option<usize> = None;
    let mut last: usize = 0;
    let mut i = 0usize;
    while i + 8 <= len {
        let wa = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
        let wb = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if (wa ^ wb) != 0 {
            if first.is_none() {
                first = Some(i);
            }
            last = i + 8;
        }
        i += 8;
    }
    while i < len {
        if a[i] != b[i] {
            if first.is_none() {
                first = Some(i);
            }
            last = i + 1;
        }
        i += 1;
    }
    first.map(|f| (f, last))
}

/// Section 11 invariant: GPU shader-feedback bitmasks (`sampled`) MUST be in
/// `DEVICE_LOCAL` / ReBAR VRAM, never system RAM (avoids 3 ms -> 200 ms PCIe stall, Item 37).
pub const fn sampled_feedback_memory_valid(is_device_local: bool) -> bool {
    is_device_local
}

// ============================================================================
// 4.2 Placed Descriptor Normalization (`STRATA_PLACED_NORMAL`)
// ============================================================================

/// Returns whether placed descriptor normalization is enabled (`STRATA_PLACED_NORMAL`, default on).
pub fn placed_normal_enabled() -> bool {
    crate::envx::var("STRATA_PLACED_NORMAL")
        .map(|v| v.trim() != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Normalizes placed SRV/UAV descriptor words by zeroing ABI padding and inactive
/// union tail words before shape deduplication (prevents ~3.3 GB RAM leak, 4.2).
#[derive(Debug, Clone, Copy)]
pub struct PlacedDescriptorNormalizer {
    pub enabled: bool,
}

impl Default for PlacedDescriptorNormalizer {
    fn default() -> Self {
        Self::from_env()
    }
}

impl PlacedDescriptorNormalizer {
    pub fn from_env() -> Self {
        Self {
            enabled: placed_normal_enabled(),
        }
    }

    pub fn normalize_words(&self, words: &mut [u32; 8], active_word_mask: u8) {
        if !self.enabled {
            return;
        }
        for (idx, word) in words.iter_mut().enumerate() {
            if (active_word_mask & (1u8 << idx)) == 0 {
                *word = 0;
            }
        }
    }

    /// Zeroes inactive union tail words and ABI padding for a placed SRV/UAV descriptor.
    pub fn normalize_srv_uav(&self, words: &mut [u32; 8], is_buffer: bool, is_uav: bool) {
        let mask: u8 = if is_buffer {
            // Buffer descriptors use words 0..4; words 4..8 are inactive union tail/padding.
            0b0000_1111
        } else if is_uav {
            // Texture UAV descriptors use words 0..6; words 6..8 are ABI padding.
            0b0011_1111
        } else {
            // Texture SRV descriptors use words 0..7; word 7 is ABI padding.
            0b0111_1111
        };
        self.normalize_words(words, mask);
    }
}

// ============================================================================
// 4.3 Pool Tightest, Arena Mirror Cap & Window Tail Tuning Switches
// ============================================================================

/// Memory pool, arena mirror, and shadow-window tail tuning configuration (4.3).
///
/// Reads `STRATA_POOL_TIGHTEST`, `STRATA_ARENA_MIRROR_MAX_MB`, `STRATA_WINDOW_TAILS`,
/// `STRATA_WINDOW_KB` / `WINDOW_KB`, `STRATA_WINDOW_IDLE_MS` / `WINDOW_IDLE_MS`,
/// and `STRATA_LIBRARY_IDLE_MS` / `LIBRARY_IDLE_MS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPoolTuningConfig {
    pub pool_tightest: bool,
    pub arena_mirror_max_mb: u64,
    pub window_tails: bool,
    pub window_kb: u64,
    pub window_idle_ms: u64,
    pub library_idle_ms: u64,
}

impl Default for MemoryPoolTuningConfig {
    fn default() -> Self {
        Self {
            pool_tightest: true,
            arena_mirror_max_mb: 512,
            window_tails: true,
            window_kb: 256,
            window_idle_ms: 10_000,
            library_idle_ms: 30_000,
        }
    }
}

impl MemoryPoolTuningConfig {
    pub fn from_env() -> Self {
        let def = Self::default();
        let read_bool = |key: &str, default: bool| -> bool {
            crate::envx::var(key)
                .ok()
                .map(|v| v.trim() != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(default)
        };
        let read_u64 = |primary: &str, fallback: Option<&str>, default: u64| -> u64 {
            crate::envx::var(primary)
                .ok()
                .or_else(|| fallback.and_then(|k| crate::envx::var(k).ok()))
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        Self {
            pool_tightest: read_bool("STRATA_POOL_TIGHTEST", def.pool_tightest),
            arena_mirror_max_mb: read_u64(
                "STRATA_ARENA_MIRROR_MAX_MB",
                None,
                def.arena_mirror_max_mb,
            ),
            window_tails: read_bool("STRATA_WINDOW_TAILS", def.window_tails),
            window_kb: read_u64("STRATA_WINDOW_KB", Some("WINDOW_KB"), def.window_kb).max(4),
            window_idle_ms: read_u64(
                "STRATA_WINDOW_IDLE_MS",
                Some("WINDOW_IDLE_MS"),
                def.window_idle_ms,
            ),
            library_idle_ms: read_u64(
                "STRATA_LIBRARY_IDLE_MS",
                Some("LIBRARY_IDLE_MS"),
                def.library_idle_ms,
            ),
        }
    }

    pub fn arena_mirror_max_bytes(&self) -> u64 {
        self.arena_mirror_max_mb.saturating_mul(1024 * 1024)
    }

    pub fn window_bytes(&self) -> u64 {
        self.window_kb.saturating_mul(1024)
    }

    /// Selects a free pool slot from `(slot_id, slot_bytes)` candidates.
    /// When `pool_tightest` is enabled, picks the smallest slot `>= needed_bytes` (best-fit).
    pub fn select_pool_slot(&self, free_slots: &[(u32, u64)], needed_bytes: u64) -> Option<u32> {
        if self.pool_tightest {
            free_slots
                .iter()
                .filter(|&&(_, size)| size >= needed_bytes)
                .min_by_key(|&&(_, size)| size)
                .map(|&(id, _)| id)
        } else {
            free_slots
                .iter()
                .find(|&&(_, size)| size >= needed_bytes)
                .map(|&(id, _)| id)
        }
    }
}

// ============================================================================
// 4.6 Lock-Free Shadow/Landing Work Stealing, MirrorCache & Batched Soft-Page Copy
// ============================================================================

/// Lock-free atomic work-stealing batch dispatcher for `shadow::Workers` and `land::Pool` (4.6).
///
/// Workers claim work items via a single `fetch_add(1, AcqRel)` on `next_index`
/// and signal completion via `completed.fetch_add(1, Release)` with zero mutex contention.
#[derive(Debug)]
pub struct LockFreeWorkStealingPool<T> {
    items: Vec<T>,
    next_index: std::sync::atomic::AtomicUsize,
    completed: std::sync::atomic::AtomicUsize,
}

impl<T> LockFreeWorkStealingPool<T> {
    pub fn new(items: Vec<T>) -> Self {
        Self {
            items,
            next_index: std::sync::atomic::AtomicUsize::new(0),
            completed: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Atomically steals the next available item index and reference.
    pub fn steal(&self) -> Option<(usize, &T)> {
        let idx = self
            .next_index
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.items.get(idx).map(|item| (idx, item))
    }

    /// Marks one stolen work item as completed.
    pub fn mark_done(&self) -> usize {
        self.completed
            .fetch_add(1, std::sync::atomic::Ordering::Release)
            + 1
    }

    pub fn is_complete(&self) -> bool {
        self.completed.load(std::sync::atomic::Ordering::Acquire) >= self.items.len()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Cached placed-buffer mirror entry (4.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirrorCacheEntry {
    pub console_va: u64,
    pub size: u64,
    pub host_bda: u64,
    pub generation: u64,
}

/// Lock-light placed-buffer mirror cache keyed by `(console_va, size)` (4.6).
#[derive(Debug, Default)]
pub struct MirrorCache {
    entries: HashMap<(u64, u64), MirrorCacheEntry>,
    pub hits: u64,
    pub misses: u64,
}

impl MirrorCache {
    pub fn insert(&mut self, entry: MirrorCacheEntry) {
        self.entries.insert((entry.console_va, entry.size), entry);
    }

    pub fn lookup(
        &mut self,
        console_va: u64,
        size: u64,
        min_generation: u64,
    ) -> Option<MirrorCacheEntry> {
        if let Some(&entry) = self.entries.get(&(console_va, size))
            && entry.generation >= min_generation
        {
            self.hits = self.hits.saturating_add(1);
            return Some(entry);
        }
        self.misses = self.misses.saturating_add(1);
        None
    }

    pub fn invalidate_range(&mut self, start_va: u64, len: u64) -> usize {
        let end_va = start_va.saturating_add(len);
        let before = self.entries.len();
        self.entries.retain(|&(va, sz), _| {
            let entry_end = va.saturating_add(sz);
            entry_end <= start_va || va >= end_va
        });
        before - self.entries.len()
    }
}

/// Single-pass batched soft-page streaming copy (`read_write_run`, 4.6).
///
/// Copies a batch of `(page_va, src_slice)` runs into `dst` relative to `base_va`,
/// returning total bytes copied.
pub fn read_write_run(runs: &[(u64, &[u8])], dst: &mut [u8], base_va: u64) -> usize {
    let mut copied = 0usize;
    for &(va, src) in runs {
        let Some(rel) = va.checked_sub(base_va) else {
            continue;
        };
        let offset = rel as usize;
        if offset >= dst.len() {
            continue;
        }
        let n = src.len().min(dst.len() - offset);
        dst[offset..offset + n].copy_from_slice(&src[..n]);
        copied += n;
    }
    copied
}

// ============================================================================
// 4.12 Zero-Allocation Static Texture Layout Patterns
// ============================================================================

/// Zero-allocation static micro-tile texture layout pattern (`Cow<'static, [Vec<u32>; 3]>`, 4.12).
///
/// Avoids heap-allocating `[Vec<u32>; 3]` per `Layout` for standard power-of-two
/// bytes-per-pixel formats by borrowing from `OnceLock`-initialized static tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticTextureLayoutPattern {
    pub bpp_log2: u8,
    pub axes: std::borrow::Cow<'static, [Vec<u32>; 3]>,
}

fn build_microtile_axes(bpp_log2: u8) -> [Vec<u32>; 3] {
    let shift = u32::from(bpp_log2.min(4));
    let x = (0..8u32)
        .map(|i| (i & 1) | ((i & 6) << 1) | (shift << 8))
        .collect();
    let y = (0..8u32).map(|i| ((i & 1) << 1) | ((i & 6) << 2)).collect();
    let z = (0..4u32).map(|i| i << 6).collect();
    [x, y, z]
}

impl StaticTextureLayoutPattern {
    /// Returns a borrowed static pattern for standard `bpp_log2` (`0..=4`: 1..=16 BPP)
    /// with zero per-call heap allocation, falling back to `Cow::Owned` for custom formats.
    pub fn for_bpp_log2(bpp_log2: u8) -> Self {
        static CACHE_0: std::sync::OnceLock<[Vec<u32>; 3]> = std::sync::OnceLock::new();
        static CACHE_1: std::sync::OnceLock<[Vec<u32>; 3]> = std::sync::OnceLock::new();
        static CACHE_2: std::sync::OnceLock<[Vec<u32>; 3]> = std::sync::OnceLock::new();
        static CACHE_3: std::sync::OnceLock<[Vec<u32>; 3]> = std::sync::OnceLock::new();
        static CACHE_4: std::sync::OnceLock<[Vec<u32>; 3]> = std::sync::OnceLock::new();

        let axes = match bpp_log2 {
            0 => std::borrow::Cow::Borrowed(CACHE_0.get_or_init(|| build_microtile_axes(0))),
            1 => std::borrow::Cow::Borrowed(CACHE_1.get_or_init(|| build_microtile_axes(1))),
            2 => std::borrow::Cow::Borrowed(CACHE_2.get_or_init(|| build_microtile_axes(2))),
            3 => std::borrow::Cow::Borrowed(CACHE_3.get_or_init(|| build_microtile_axes(3))),
            4 => std::borrow::Cow::Borrowed(CACHE_4.get_or_init(|| build_microtile_axes(4))),
            other => std::borrow::Cow::Owned(build_microtile_axes(other)),
        };
        Self { bpp_log2, axes }
    }

    pub fn is_borrowed(&self) -> bool {
        matches!(self.axes, std::borrow::Cow::Borrowed(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bindless_evictor_evicts_idle_and_parks_rewrites() {
        let mut ev = BindlessFeedbackEvictor::new(60, 1000, 500);
        assert_eq!(ev.on_write(1, 0xAAAA, 600, 0), SlotState::Resident);
        assert_eq!(ev.on_write(2, 0xBBBB, 600, 10), SlotState::Resident);
        ev.on_gpu_read(2, 55); // slot 2 recently read

        // At t=65, slot 1 is unread for 65s (>= 60s), slot 2 is unread for 10s
        let evicted = ev.sweep(65);
        assert_eq!(evicted, vec![1]);
        assert_eq!(ev.resident_bytes(), 600);

        // Re-writing same hash to evicted slot 1 parks it without consuming VRAM
        assert_eq!(ev.on_write(1, 0xAAAA, 600, 66), SlotState::Parked);
        assert_eq!(ev.parked_hits, 1);
        assert_eq!(ev.resident_bytes(), 600);
    }

    #[test]
    fn ring_trimmer_shrinks_after_burst() {
        let mut t = TransientRingTrimmer::new(64 * 1024 * 1024, 2);
        t.record_usage(200 * 1024 * 1024);
        assert_eq!(t.current_bytes, 256 * 1024 * 1024);
        assert_eq!(t.tick_trim(), None); // burst window
        t.record_usage(16 * 1024 * 1024);
        assert_eq!(t.tick_trim(), None); // idle window 1
        t.record_usage(16 * 1024 * 1024);
        assert_eq!(t.tick_trim(), Some(64 * 1024 * 1024)); // idle window 2 -> shrink
    }

    #[test]
    fn diff_dirty_64b_chunks_detects_exact_cache_lines() {
        let a = vec![0u8; 4096];
        let mut b = a.clone();
        b[130] = 0xFF; // chunk 2
        b[4095] = 0x01; // chunk 63
        assert_eq!(diff_dirty_64b_chunks(&b, &a), vec![2, 63]);
    }

    #[test]
    fn budget_slab_packer_packs_256_slots_per_64k_slab() {
        let mut p = BudgetSlabPacker::new();
        p.add_slab(0x5000_0000);
        for i in 0..256u64 {
            assert_eq!(p.alloc_slot(), Some(0x5000_0000 + i * 256));
        }
        assert_eq!(p.alloc_slot(), None);
    }

    #[test]
    fn slot_eviction_respects_grace_window_and_is_panic_safe() {
        let mut ev = BindlessFeedbackEvictor::new(10, 500, 200);
        ev.on_write(1, 0x1111, 600, 0);
        // Within 60s grace window -> must not evict.
        assert!(
            ev.sweep_with_grace(45, BindlessFeedbackEvictor::DEFAULT_SLOT_EVICT_GRACE_SECS)
                .is_empty()
        );
        // Panic during eviction callback must not corrupt resident_bytes.
        let res = ev.evict_slot_panic_safe(1, |_| panic!("simulated driver fault"));
        assert!(res.is_err());
        assert_eq!(ev.resident_bytes(), 600);
        // After 60s grace window -> evicts cleanly.
        assert_eq!(
            ev.sweep_with_grace(60, BindlessFeedbackEvictor::DEFAULT_SLOT_EVICT_GRACE_SECS),
            vec![1]
        );
        assert_eq!(ev.resident_bytes(), 0);
    }

    #[test]
    fn shared_prelude_pool_reuses_and_trims_high_water_after_30s() {
        let mut pool = SharedPreludePool::new();
        let a = pool.acquire();
        let b = pool.acquire();
        assert_eq!(pool.release(a, 1024 * 1024), None); // below 4 MiB threshold
        assert_eq!(pool.release(b, 16 * 1024 * 1024), None); // above 4 MiB threshold
        assert_eq!(pool.idle_count(), 2);

        // Before 30s -> no trim.
        assert!(pool.tick_trim_at(20).is_empty());
        // At 30s -> trims `b`, keeps `a`.
        assert_eq!(pool.tick_trim_at(30), vec![b]);
        assert_eq!(pool.idle_count(), 1);
        assert_eq!(pool.acquire(), a);
    }

    #[test]
    fn placed_descriptor_normalizer_zeroes_padding_and_inactive_tail() {
        let norm = PlacedDescriptorNormalizer { enabled: true };
        let mut buf_words = [1, 2, 3, 4, 0xDEAD, 0xBEEF, 0xCAFE, 0xBABE];
        norm.normalize_srv_uav(&mut buf_words, true, false);
        assert_eq!(buf_words, [1, 2, 3, 4, 0, 0, 0, 0]);

        let mut uav_words = [1, 2, 3, 4, 5, 6, 0xDEAD, 0xBEEF];
        norm.normalize_srv_uav(&mut uav_words, false, true);
        assert_eq!(uav_words, [1, 2, 3, 4, 5, 6, 0, 0]);
    }

    #[test]
    fn memory_pool_tuning_selects_tightest_slot() {
        let cfg = MemoryPoolTuningConfig::default();
        let slots = [(1, 1024), (2, 256), (3, 512)];
        assert_eq!(cfg.select_pool_slot(&slots, 300), Some(3));

        let mut first_fit = cfg;
        first_fit.pool_tightest = false;
        assert_eq!(first_fit.select_pool_slot(&slots, 300), Some(1));
    }

    #[test]
    fn lock_free_work_stealing_mirror_cache_and_read_write_run() {
        let pool = LockFreeWorkStealingPool::new(vec![10u32, 20, 30]);
        let mut sum = 0;
        while let Some((_, &v)) = pool.steal() {
            sum += v;
            pool.mark_done();
        }
        assert_eq!(sum, 60);
        assert!(pool.is_complete());

        let mut cache = MirrorCache::default();
        cache.insert(MirrorCacheEntry {
            console_va: 0x1000,
            size: 4096,
            host_bda: 0x9000,
            generation: 5,
        });
        assert_eq!(cache.lookup(0x1000, 4096, 5).unwrap().host_bda, 0x9000);
        assert!(cache.lookup(0x1000, 4096, 6).is_none());
        assert_eq!(cache.invalidate_range(0x1800, 16), 1);

        let mut dst = vec![0u8; 16];
        let copied = read_write_run(
            &[(0x1000, &[1, 2, 3, 4]), (0x1008, &[9, 8])],
            &mut dst,
            0x1000,
        );
        assert_eq!(copied, 6);
        assert_eq!(&dst[0..4], &[1, 2, 3, 4]);
        assert_eq!(&dst[8..10], &[9, 8]);
    }

    #[test]
    fn static_texture_layout_pattern_borrows_without_allocating() {
        let p = StaticTextureLayoutPattern::for_bpp_log2(2);
        assert!(p.is_borrowed());
        assert_eq!(p.axes[0].len(), 8);
        assert_eq!(p.axes[1].len(), 8);
        assert_eq!(p.axes[2].len(), 4);

        let custom = StaticTextureLayoutPattern::for_bpp_log2(7);
        assert!(!custom.is_borrowed());
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    #[test]
    fn huge_touch_span_degrades_to_all_hot_without_looping() {
        let mut t = CardHeatTracker::new(30);
        t.mark_touched(0, u64::MAX);
        assert!(t.is_card_hot(0xDEAD_0000_0000));
        t.mark_touched(u64::MAX - 10, 100); // saturating end
        assert_eq!(t.take_touched_spans().len(), 1);
    }

    #[test]
    fn hot_card_set_is_bounded() {
        let mut t = CardHeatTracker::new(1);
        for i in 0..(MAX_HOT_CARDS as u64 + 8) {
            t.mark_touched(i * CardHeatTracker::CARD_BYTES * 2, 1);
        }
        assert!(t.hot_cards.len() <= MAX_HOT_CARDS);
        assert!(t.touched.len() <= MAX_TOUCHED_SPANS);
        assert!(t.is_card_hot(0x7777_0000_0000));
        let spans = t.take_touched_spans();
        for i in [0, MAX_TOUCHED_SPANS as u64 - 1, MAX_HOT_CARDS as u64 + 7] {
            let addr = i * CardHeatTracker::CARD_BYTES * 2;
            assert!(crate::dirty_log::run_index_overlaps_sorted(&spans, addr, 1));
        }
    }

    #[test]
    fn quarter_octave_class_never_overflows() {
        for size in [0, 1, 65_536, 65_537, 1 << 40, (1 << 63) + 1, u64::MAX] {
            let c = quarter_octave_class(size);
            assert!(c >= size.min(c) && c >= 64 * 1024);
        }
        assert_eq!(quarter_octave_class(100_000), 114_688);
    }

    #[test]
    fn trimmer_survives_absurd_usage() {
        let mut t = TransientRingTrimmer::new(1 << 20, 2);
        t.record_usage(u64::MAX);
        assert_eq!(t.current_bytes, u64::MAX);
    }

    #[test]
    fn evictor_accounting_saturates_and_survives_panicking_callback() {
        let mut e = BindlessFeedbackEvictor::new(0, 10, 0);
        e.on_write(1, 1, u64::MAX, 0);
        e.on_write(2, 2, u64::MAX, 0);
        assert_eq!(e.resident_bytes(), u64::MAX);
        let r = e.evict_slot_panic_safe(1, |_| panic!("boom"));
        assert!(r.is_err());
        assert_eq!(
            e.resident_bytes(),
            u64::MAX,
            "panic must not corrupt accounting"
        );
        assert_eq!(e.evict_slot_panic_safe(1, |_| {}), Ok(true));
        assert_eq!(e.evict_slot_panic_safe(1, |_| {}), Ok(false));
    }

    #[test]
    fn slab_with_wrapping_base_is_skipped() {
        let mut p = BudgetSlabPacker::new();
        p.add_slab(u64::MAX - 100);
        p.add_slab(0x1000);
        for _ in 0..300 {
            let a = p.alloc_slot();
            assert!(a.is_none_or(|a| a >= 0x1000 || a > u64::MAX - 100));
        }
    }

    #[test]
    fn telemetry_total_saturates() {
        let t = MemoryTelemetry {
            vram_textures_bytes: u64::MAX,
            vram_buffers_bytes: 5,
            ..Default::default()
        };
        assert_eq!(t.total_vram_bytes(), u64::MAX);
    }
}
