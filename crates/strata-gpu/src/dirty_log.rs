//! Process-wide log of title-memory writes, for caches that keep GPU copies
//! of title memory (textures) and want to skip re-reading clean data.
//!
//! Writers report every path that changes title memory behind a cache's
//! back: the write-watch page scan of shadowed mirrors (CPU writes by the
//! title), host writes the runtime makes (copies, acceleration structure
//! builds, image write-backs) and mirror readbacks (GPU writes landing in
//! host memory). Only ranges inside a *watched* region — memory whose CPU
//! writes the write-watch scan actually sees — can be trusted to be clean
//! when nothing was logged; everything else must still be verified.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// GPU work that may have stored to title memory through raw pointers, which
/// no page protection or write watch sees: counted, so a cache that found
/// memory clean knows whether the GPU may have written it since.
static GPU_RAW_STORES: AtomicU64 = AtomicU64::new(0);

/// A draw or dispatch that may store through raw pointers is run.
pub fn gpu_raw_store() {
    GPU_RAW_STORES.fetch_add(1, Ordering::AcqRel);
}

/// How many [`gpu_raw_store`] runs there have been.
pub fn gpu_raw_stores() -> u64 {
    GPU_RAW_STORES.load(Ordering::Acquire)
}

/// Pending ranges before a subscriber collapses to "everything dirty".
const MAX_PENDING: usize = 1 << 16;

/// One subscriber's pending ranges.
#[derive(Debug, Default)]
pub struct DirtyQueue {
    non_empty: std::sync::atomic::AtomicBool,
    pending: Mutex<Pending>,
}

#[derive(Debug, Default)]
struct Pending {
    ranges: Vec<(u64, u64)>,
    overflow: bool,
}

/// What a subscriber drained.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Drained {
    pub ranges: Vec<(u64, u64)>,
    /// Too many writes were logged: treat everything as dirty.
    pub everything: bool,
}

impl DirtyQueue {
    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.non_empty.load(Ordering::Acquire)
    }

    pub fn drain(&self) -> Drained {
        if !self.non_empty.swap(false, Ordering::AcqRel) {
            return Drained::default();
        }
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges = std::mem::take(&mut p.ranges);
        if ranges.len() > 1 {
            compact_ranges(&mut ranges);
        }
        Drained {
            ranges,
            everything: std::mem::take(&mut p.overflow),
        }
    }
}

static SHARDED: std::sync::LazyLock<ShardedDirtyJournal> =
    std::sync::LazyLock::new(ShardedDirtyJournal::new);

/// Monotonic generation bumped on every [`note`] into `SHARDED`, letting
/// callers skip draining all 64 shards when no writes have been logged.
static SHARDED_GEN: AtomicU64 = AtomicU64::new(0);

/// Current generation of the sharded dirty journal.
pub fn sharded_generation() -> u64 {
    SHARDED_GEN.load(Ordering::Acquire)
}

/// Drains all ranges recorded into the 64-way sharded dirty journal, sorted and coalesced.
pub fn drain_sharded() -> Vec<(u64, u64)> {
    SHARDED.drain_all()
}

/// Zero-allocation O(log N) run-index overlap test against a sorted, coalesced
/// list of dirty `(start, len)` spans, safely handling zero-length and unaligned spans.
pub fn run_index_overlaps_sorted(dirty_runs: &[(u64, u64)], addr: u64, len: u64) -> bool {
    if len == 0 || dirty_runs.is_empty() {
        return false;
    }
    let end = addr.saturating_add(len);
    let idx = dirty_runs.partition_point(|&(s, _)| s < end);
    if idx == 0 {
        return false;
    }
    let (s, l) = dirty_runs[idx - 1];
    s.saturating_add(l) > addr
}

/// Fast 128-bit texture digest using hardware AES-NI (`_mm_aesenc_si128`) on
/// `x86_64` when available, with a deterministic portable fallback.
pub fn texture_digest_128(data: &[u8]) -> u128 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("aes") {
            // SAFETY: AES-NI feature checked above.
            return unsafe { aes_ni_digest_128(data) };
        }
    }
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h1: u64 = 0x9e37_79b9_7f4a_7c15;
    for chunk in data.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let w = u64::from_le_bytes(buf);
        h0 = (h0 ^ w).wrapping_mul(0x0000_0100_0000_01b3);
        h1 = (h1 ^ w.rotate_left(17)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    (u128::from(h1) << 64) | u128::from(h0)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "aes")]
unsafe fn aes_ni_digest_128(data: &[u8]) -> u128 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let key = _mm_set_epi64x(
        0x9e37_79b9_7f4a_7c15u64 as i64,
        0xcbf2_9ce4_8422_2325u64 as i64,
    );
    let mut state = _mm_set_epi64x(data.len() as i64, 0x517c_c1b7_2722_0a95u64 as i64);
    for chunk in data.chunks(16) {
        let mut block = [0u8; 16];
        block[..chunk.len()].copy_from_slice(chunk);
        let v = _mm_loadu_si128(block.as_ptr() as *const __m128i);
        state = _mm_aesenc_si128(state, _mm_xor_si128(v, key));
    }
    state = _mm_aesenc_si128(state, key);
    let mut out = [0u8; 16];
    _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, state);
    u128::from_le_bytes(out)
}

struct Log {
    subscribers: Vec<Weak<DirtyQueue>>,
    /// `(start, end)` of watched memory, sorted by start.
    watched: Vec<(u64, u64)>,
}

static LOG: Mutex<Log> = Mutex::new(Log {
    subscribers: Vec::new(),
    watched: Vec::new(),
});

fn log() -> std::sync::MutexGuard<'static, Log> {
    LOG.lock().unwrap_or_else(|e| e.into_inner())
}

static HAS_SUBSCRIBERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A new subscriber; it sees every range noted from now on.
pub fn subscribe() -> Arc<DirtyQueue> {
    let q = Arc::new(DirtyQueue::default());
    let mut l = log();
    l.subscribers.retain(|w| w.strong_count() > 0);
    l.subscribers.push(Arc::downgrade(&q));
    HAS_SUBSCRIBERS.store(true, std::sync::atomic::Ordering::Release);
    q
}

/// Reports that `[addr, addr + len)` of title memory changed.
pub fn note(addr: u64, len: u64) {
    if len == 0 {
        return;
    }
    SHARDED.note(addr, len);
    SHARDED_GEN.fetch_add(1, Ordering::Release);
    if !HAS_SUBSCRIBERS.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let l = log();
    let mut live = 0usize;
    for s in l.subscribers.iter().filter_map(Weak::upgrade) {
        live += 1;
        let mut p = s.pending.lock().unwrap_or_else(|e| e.into_inner());
        if p.overflow {
            continue;
        }
        if p.ranges.len() >= MAX_PENDING {
            p.ranges.clear();
            p.overflow = true;
        } else {
            p.ranges.push((addr, len));
        }
        s.non_empty.store(true, Ordering::Release);
    }
    if live == 0 {
        HAS_SUBSCRIBERS.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Marks `[addr, addr + len)` as write-watched (its CPU writes are noted).
/// The region's contents are new, so it is noted dirty too.
pub fn watch(addr: u64, len: u64) {
    {
        let mut l = log();
        let end = addr.saturating_add(len);
        let at = l.watched.partition_point(|r| r.0 < addr);
        l.watched.insert(at, (addr, end));
    }
    note(addr, len);
}

/// Stops trusting the watched region starting at `addr` (freed memory);
/// it is noted dirty, as whatever reuses the addresses holds other data.
pub fn unwatch(addr: u64) {
    let gone: Vec<(u64, u64)> = {
        let mut l = log();
        let (gone, keep) = l.watched.iter().partition(|r| r.0 == addr);
        l.watched = keep;
        gone
    };
    for (a, end) in gone {
        note(a, end - a);
    }
}

/// Whether `[addr, addr + len)` lies inside one watched region.
pub fn is_watched(addr: u64, len: u64) -> bool {
    let end = addr.saturating_add(len);
    let l = log();
    let at = l.watched.partition_point(|r| r.0 <= addr);
    at > 0 && l.watched[at - 1].1 >= end
}

/// Coalesces overlapping and adjacent `(addr, len)` dirty ranges in-place.
pub fn compact_ranges(ranges: &mut Vec<(u64, u64)>) {
    if ranges.len() < 2 {
        return;
    }
    ranges.sort_unstable_by_key(|&(a, _)| a);
    let mut write = 0usize;
    for read in 1..ranges.len() {
        let (cur_a, cur_l) = ranges[write];
        let (next_a, next_l) = ranges[read];
        let cur_end = cur_a.saturating_add(cur_l);
        if next_a <= cur_end {
            let new_end = cur_end.max(next_a.saturating_add(next_l));
            ranges[write] = (cur_a, new_end.saturating_sub(cur_a));
        } else {
            write += 1;
            ranges[write] = (next_a, next_l);
        }
    }
    ranges.truncate(write + 1);
}

/// 64-way sharded dirty journal for concurrent write-watch and upload threads.
/// Under fragmentation, collapse a full shard to a conservative dirty span.
pub struct ShardedDirtyJournal {
    shards: [Mutex<Vec<(u64, u64)>>; 64],
    any_protected: std::sync::atomic::AtomicBool,
    has_entries: std::sync::atomic::AtomicBool,
}

impl Default for ShardedDirtyJournal {
    fn default() -> Self {
        Self::new()
    }
}

impl ShardedDirtyJournal {
    const MAX_SHARD_RANGES: usize = 4096;

    pub fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::new(Vec::new())),
            any_protected: std::sync::atomic::AtomicBool::new(false),
            has_entries: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn set_any_protected(&self, protected: bool) {
        self.any_protected
            .store(protected, std::sync::atomic::Ordering::Release);
    }

    pub fn any_protected(&self) -> bool {
        self.any_protected
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Drains all 64 shards directly into `out` without acquiring any global mutex.
    pub fn drain_all_sharded(&self, out: &mut Vec<(u64, u64)>) {
        for shard in &self.shards {
            let mut g = shard.lock().unwrap_or_else(|e| e.into_inner());
            if !g.is_empty() {
                out.append(&mut *g);
            }
        }
        compact_ranges(out);
    }

    /// Returns `true` when `STRATA_WAIT_RESIDENT=textures` (or legacy `WAIT_RESIDENT=textures`) is requested.
    pub fn wait_resident_textures_only() -> bool {
        WaitResidentPolicy::from_env().is_textures_only()
    }

    pub fn note(&self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        let idx = ((addr >> 16) as usize) & 63;
        let mut shard = self.shards[idx].lock().unwrap_or_else(|e| e.into_inner());
        if shard.len() >= Self::MAX_SHARD_RANGES {
            compact_ranges(&mut shard);
            if shard.len() >= Self::MAX_SHARD_RANGES {
                let start = shard[0].0;
                let (last, bytes) = shard[shard.len() - 1];
                shard[0] = (start, last.saturating_add(bytes) - start);
                shard.truncate(1);
            }
        }
        shard.push((addr, len));
        self.has_entries
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub fn drain_all(&self) -> Vec<(u64, u64)> {
        if !self
            .has_entries
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            return Vec::new();
        }
        let mut out = Vec::new();
        for s in &self.shards {
            let mut shard = s.lock().unwrap_or_else(|e| e.into_inner());
            out.append(&mut shard);
        }
        compact_ranges(&mut out);
        out
    }
}

/// O(1) epoch-based clean-cache copy skip (`CleanCache`).
///
/// Each cached resource records the global dirty epoch at which it was last
/// synchronized. Checking whether a resource is still clean is a single atomic
/// epoch comparison (`entry_epoch == current_epoch`); only when the epoch has
/// advanced does the caller fall back to range-overlap inspection.
#[derive(Debug)]
pub struct CleanCache {
    epoch: std::sync::atomic::AtomicU64,
    entries: std::sync::Mutex<std::collections::HashMap<(u64, u64), u64>>,
}

impl Default for CleanCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CleanCache {
    pub fn new() -> Self {
        Self {
            epoch: std::sync::atomic::AtomicU64::new(1),
            entries: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Advance the global dirty epoch (called when any host/GPU write is noted).
    pub fn bump_epoch(&self) -> u64 {
        self.epoch
            .fetch_add(1, std::sync::atomic::Ordering::Release)
            + 1
    }

    pub fn current_epoch(&self) -> u64 {
        self.epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Mark `(va, len)` as synchronized at the current epoch.
    pub fn mark_clean(&self, va: u64, len: u64) {
        let ep = self.current_epoch();
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((va, len), ep);
    }

    /// O(1) fast-path check: returns `true` if `(va, len)` was marked clean at
    /// the current epoch (meaning zero writes occurred anywhere since).
    pub fn is_clean_fast(&self, va: u64, len: u64) -> bool {
        let ep = self.current_epoch();
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(va, len))
            .is_some_and(|&recorded| recorded == ep)
    }

    /// Verify against a sorted list of dirty runs when the epoch has advanced;
    /// if no dirty run overlaps `(va, len)`, refreshes its epoch to O(1) again.
    pub fn check_or_refresh(&self, va: u64, len: u64, dirty_runs: &[(u64, u64)]) -> bool {
        if self.is_clean_fast(va, len) {
            return true;
        }
        if !run_index_overlaps_sorted(dirty_runs, va, len) {
            self.mark_clean(va, len);
            return true;
        }
        false
    }
}

/// Batched card compare/rehash dispatcher.
///
/// Divides a buffer into fixed-size cards (default 4 KiB), computes 128-bit
/// digests (`texture_digest_128`) in a single batch pass, and returns coalesced
/// dirty byte ranges whose digest changed since the previous pass.
#[derive(Debug, Clone)]
pub struct CardCompareBatch {
    card_size: usize,
    digests: Vec<u128>,
}

impl CardCompareBatch {
    pub fn new(total_bytes: usize, card_size: usize) -> Self {
        let card_size = card_size.max(64);
        let cards = total_bytes.div_ceil(card_size);
        Self {
            card_size,
            digests: vec![0u128; cards],
        }
    }

    /// Compare and rehash all cards in `data`, updating stored digests and
    /// returning coalesced `(offset, len)` ranges for cards that changed.
    pub fn compare_and_rehash(&mut self, data: &[u8]) -> Vec<(usize, usize)> {
        let cards = data.len().div_ceil(self.card_size);
        if self.digests.len() != cards {
            self.digests.resize(cards, 0);
        }
        let mut dirty: Vec<(usize, usize)> = Vec::new();
        for (idx, chunk) in data.chunks(self.card_size).enumerate() {
            let digest = texture_digest_128(chunk);
            if self.digests[idx] != digest {
                self.digests[idx] = digest;
                let off = idx * self.card_size;
                let len = chunk.len();
                if let Some(last) = dirty.last_mut()
                    && last.0 + last.1 == off
                {
                    last.1 += len;
                } else {
                    dirty.push((off, len));
                }
            }
        }
        dirty
    }
}

/// Residency wait policy controlled by `STRATA_WAIT_RESIDENT` (with fallback to `WAIT_RESIDENT`).
///
/// - `all` (default): wait for both buffer and texture residency.
/// - `textures`: skip CPU waits on buffer residency while keeping texture residency waits.
/// - `none` / `off`: skip all residency waits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WaitResidentPolicy {
    #[default]
    All,
    TexturesOnly,
    None,
}

impl WaitResidentPolicy {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "textures" | "texture" => Self::TexturesOnly,
            "none" | "off" | "0" => Self::None,
            _ => Self::All,
        }
    }

    pub fn from_env() -> Self {
        crate::envx::var("STRATA_WAIT_RESIDENT")
            .or_else(|_| crate::envx::var("WAIT_RESIDENT"))
            .ok()
            .map(|v| Self::parse(&v))
            .unwrap_or_default()
    }

    pub const fn is_textures_only(self) -> bool {
        matches!(self, Self::TexturesOnly)
    }

    pub const fn should_wait_for_texture(self) -> bool {
        matches!(self, Self::All | Self::TexturesOnly)
    }

    pub const fn should_wait_for_buffer(self) -> bool {
        matches!(self, Self::All)
    }

    pub const fn should_wait(self, is_texture: bool) -> bool {
        if is_texture {
            self.should_wait_for_texture()
        } else {
            self.should_wait_for_buffer()
        }
    }
}

/// Returns the active [`WaitResidentPolicy`] from environment.
pub fn wait_resident_policy() -> WaitResidentPolicy {
    WaitResidentPolicy::from_env()
}

/// Marks a batch of `(addr, len)` view-memory ranges as write-watched in a
/// single lock acquisition, returning the number of non-empty ranges registered.
pub fn watch_batch(ranges: &[(u64, u64)]) -> usize {
    let mut non_empty: Vec<(u64, u64)> =
        ranges.iter().copied().filter(|&(_, len)| len > 0).collect();
    if non_empty.is_empty() {
        return 0;
    }
    compact_ranges(&mut non_empty);
    {
        let mut l = log();
        for &(addr, len) in &non_empty {
            let end = addr.saturating_add(len);
            let at = l.watched.partition_point(|r| r.0 < addr);
            l.watched.insert(at, (addr, end));
        }
    }
    for &(addr, len) in &non_empty {
        note(addr, len);
    }
    non_empty.len()
}

/// Unwatches a batch of starting addresses in a single lock acquisition.
pub fn unwatch_batch(addrs: &[u64]) -> usize {
    if addrs.is_empty() {
        return 0;
    }
    let addr_set: std::collections::HashSet<u64> = addrs.iter().copied().collect();
    let gone: Vec<(u64, u64)> = {
        let mut l = log();
        let (gone, keep) = l.watched.iter().partition(|r| addr_set.contains(&r.0));
        l.watched = keep;
        gone
    };
    let count = gone.len();
    for (a, end) in gone {
        note(a, end.saturating_sub(a));
    }
    count
}

/// Compact entry in [`GpuOnlyWatchedList`] — plain value types with zero
/// `Weak::upgrade` atomic refcount traffic on the hot `note_cpu_read` path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuOnlyWatchedEntry {
    pub id: u64,
    pub start: u64,
    pub end: u64,
}

/// Compact flat list of GPU-only watched allocations for lock-free / zero-upgrade
/// overlap scanning in `note_cpu_read`.
#[derive(Debug, Default)]
pub struct GpuOnlyWatchedList {
    entries: std::sync::RwLock<Vec<GpuOnlyWatchedEntry>>,
}

impl GpuOnlyWatchedList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&self, id: u64, va: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = va.saturating_add(len);
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.iter_mut().find(|e| e.id == id) {
            existing.start = va;
            existing.end = end;
        } else {
            guard.push(GpuOnlyWatchedEntry { id, start: va, end });
        }
    }

    pub fn unregister(&self, id: u64) -> bool {
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|e| e.id == id) {
            guard.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Scans the compact flat list for any GPU-only watched allocations
    /// overlapping `[va, va + len)` without performing any `Weak::upgrade`.
    pub fn note_cpu_read(&self, va: u64, len: u64) -> Vec<u64> {
        if len == 0 {
            return Vec::new();
        }
        let end = va.saturating_add(len);
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        let mut hits = Vec::new();
        for entry in guard.iter() {
            if entry.start < end && entry.end > va {
                hits.push(entry.id);
            }
        }
        hits
    }

    pub fn len(&self) -> usize {
        self.entries.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_cache_o1_epoch_skip_and_refresh() {
        let cache = CleanCache::new();
        cache.mark_clean(0x1000, 0x1000);
        assert!(cache.is_clean_fast(0x1000, 0x1000));

        cache.bump_epoch();
        assert!(!cache.is_clean_fast(0x1000, 0x1000));
        // Disjoint dirty run refreshes the entry back to O(1) clean.
        assert!(cache.check_or_refresh(0x1000, 0x1000, &[(0x4000, 0x1000)]));
        assert!(cache.is_clean_fast(0x1000, 0x1000));

        cache.bump_epoch();
        // Overlapping dirty run reports dirty.
        assert!(!cache.check_or_refresh(0x1000, 0x1000, &[(0x1800, 0x200)]));
    }

    #[test]
    fn batched_card_compare_rehash_coalesces_dirty_cards() {
        let mut batch = CardCompareBatch::new(4 * 4096, 4096);
        let mut buf = vec![0u8; 4 * 4096];
        // First pass: all cards differ from initial zero digest.
        let first = batch.compare_and_rehash(&buf);
        assert_eq!(first, vec![(0, 4 * 4096)]);
        // Second pass with no changes: zero dirty ranges.
        assert!(batch.compare_and_rehash(&buf).is_empty());

        // Mutate cards 1 and 2 -> coalesced into one 8 KiB range.
        buf[4096] = 0xAA;
        buf[2 * 4096 + 17] = 0xBB;
        assert_eq!(batch.compare_and_rehash(&buf), vec![(4096, 8192)]);
    }

    #[test]
    fn subscribers_see_notes_and_watch_ranges_answer() {
        let a = subscribe();
        let b = subscribe();
        note(0x5000_0000, 16);
        // (Other tests note ranges concurrently: look for ours.)
        assert!(a.drain().ranges.contains(&(0x5000_0000, 16)));
        assert!(b.drain().ranges.contains(&(0x5000_0000, 16)));
        assert!(!a.drain().ranges.contains(&(0x5000_0000, 16)));

        watch(0x7000_0000, 0x1000);
        assert!(is_watched(0x7000_0100, 0x100));
        assert!(!is_watched(0x7000_0f00, 0x200));
        assert!(!is_watched(0x6fff_ff00, 0x10));
        unwatch(0x7000_0000);
        assert!(!is_watched(0x7000_0100, 0x100));
    }

    #[test]
    fn overflow_collapses_to_everything() {
        let a = subscribe();
        for i in 0..=MAX_PENDING as u64 {
            note(0x9000_0000 + i * 4, 4);
        }
        let d = a.drain();
        assert!(d.everything);
        assert!(d.ranges.is_empty());
    }

    #[test]
    fn fragmented_concurrent_writes_stay_bounded_and_dirty() {
        let journal = ShardedDirtyJournal::new();
        let stride = 64 * 65536;
        std::thread::scope(|scope| {
            for worker in 0..4 {
                let journal = &journal;
                scope.spawn(move || {
                    for i in 0..1200 {
                        journal.note((i * 4 + worker) * stride, 4);
                    }
                });
            }
        });
        let writes = journal.drain_all();
        assert!(writes.len() <= ShardedDirtyJournal::MAX_SHARD_RANGES);
        for i in 0..4800 {
            assert!(run_index_overlaps_sorted(&writes, i * stride, 4));
        }
        assert!(journal.drain_all().is_empty());
    }

    #[test]
    fn wait_resident_policy_and_gpu_only_watched_scan() {
        assert!(WaitResidentPolicy::parse("textures").should_wait_for_texture());
        assert!(!WaitResidentPolicy::parse("textures").should_wait_for_buffer());
        assert!(WaitResidentPolicy::parse("all").should_wait_for_buffer());
        assert!(!WaitResidentPolicy::parse("none").should_wait_for_texture());

        let count = watch_batch(&[(0x8100_0000, 0x1000), (0x8100_1000, 0x1000)]);
        assert_eq!(count, 1); // coalesced
        assert!(is_watched(0x8100_0000, 0x2000));
        assert_eq!(unwatch_batch(&[0x8100_0000]), 1);
        assert!(!is_watched(0x8100_0000, 0x1000));

        let watched = GpuOnlyWatchedList::new();
        watched.register(10, 0x1000, 0x2000);
        watched.register(20, 0x5000, 0x1000);
        assert_eq!(watched.note_cpu_read(0x1800, 0x100), vec![10]);
        assert!(watched.note_cpu_read(0x3000, 0x1000).is_empty());
        assert!(watched.unregister(10));
        assert!(watched.note_cpu_read(0x1800, 0x100).is_empty());
    }

    #[test]
    fn sharded_generation_advances_on_note() {
        let before = sharded_generation();
        note(0x9000_0000, 0x1000);
        let after = sharded_generation();
        assert!(after > before);
        let _ = drain_sharded();
    }
}

/// Title memory freed since the texture caches last looked (`VirtualFree`,
/// `XMemVirtualFree`): write-backs owed to images there are dropped, as on
/// the console nothing writes to memory once its resource is gone. Landing
/// one later put a stale render target over the title's new objects there
/// (crashes on zeroed vtables in title heaps: runs G84, G86, G95).
static FREED: std::sync::Mutex<std::collections::VecDeque<(u64, u64, u64)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
static FREED_GEN: AtomicU64 = AtomicU64::new(0);

/// Notes `[addr, addr + len)` as freed by the title (the newest 8192
/// ranges are kept for caches that have not looked yet).
pub fn note_freed(addr: u64, len: u64) {
    if len == 0 {
        return;
    }
    let mut f = FREED.lock().unwrap_or_else(|e| e.into_inner());
    let seq = FREED_GEN.fetch_add(1, Ordering::AcqRel) + 1;
    if f.len() >= 8192 {
        f.pop_front();
    }
    f.push_back((seq, addr, len));
}

/// The freed-range generation (changes with every [`note_freed`]).
pub fn freed_generation() -> u64 {
    FREED_GEN.load(Ordering::Acquire)
}

/// Freed ranges noted after generation `*seen`; moves `*seen` on.
pub fn freed_since(seen: &mut u64) -> Vec<(u64, u64)> {
    let f = FREED.lock().unwrap_or_else(|e| e.into_inner());
    let out = f
        .iter()
        .filter(|r| r.0 > *seen)
        .map(|r| (r.1, r.2))
        .collect();
    *seen = f.back().map_or(*seen, |r| r.0.max(*seen));
    out
}
