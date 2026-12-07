//! GPU submission, synchronization, pipeline, and ray-tracing execution optimizations.
//!
//! Implements Section 3 of `docs/MISSING_IMPROVEMENTS.md`:
//! 1. Draw-order pipeline forecasting (`draw-order.txt`)
//! 2. Non-RT GPU pass skip list checked before pipeline build
//! 3. Bounded 80 ms missing-PSO wait cap
//! 4. Async reaper thread (`STRATA_BURY_ASYNC`) & async landed-list recycling (`STRATA_ASYNC_LAND`)
//! 5. Batched card compare/rehash spans (`STRATA_CARD_BATCH`) & shared GPU compare across overlapping pieces
//! 6. Batched indirect clamp + adjacent `ExecuteIndirect` merging + X-only mesh indirect `(X,0,0)->(X,1,1)`
//! 7. GPU-side fill/copy execution (`card_steps`) + coalesced copy-back landing/view-memory guards + lock-free `AtomicU64` watch tracking
//! 8. 2–3 frames-ahead async present / submit window & join cap of 4
//! 9. Disable UNIFIED copy-back under hardware RT (DXR flicker fix)
//! 10. Vulkan GPU crash diagnostics (`VK_EXT_device_fault` + NV checkpoints / AMD buffer markers / Aftermath)
//! 11. Host scheduling & presenter deadlock fix (keep list/submit off title cores, unlock before base-plane present, queue signal wait-vs-landing profiler)

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ============================================================================
// 1. Draw-Order Pipeline Forecasting (`draw-order.txt`)
// ============================================================================

/// Default filename for the draw-order pipeline forecast record.
pub const DRAW_ORDER_RECORD_FILE: &str = "draw-order.txt";
/// Maximum lines retained in `draw-order.txt` across runs.
pub const MAX_DRAW_ORDER_LINES: usize = 16_384;
/// Default lookahead window size in pipeline keys.
pub const DEFAULT_FORECAST_WINDOW: usize = 64;
/// Present gap threshold that marks a loading-screen segment boundary.
pub const SEGMENT_GAP_THRESHOLD: Duration = Duration::from_secs(1);

const DRAW_ORDER_HEADER: &str =
    "# strata draw order: pipelines first drawn per loading-screen segment\n";

/// Configuration for draw-order recording and speculative pre-warming.
#[derive(Debug, Clone, Copy)]
pub struct ForecastConfig {
    pub record_enabled: bool,
    pub forecast_enabled: bool,
    pub window_size: usize,
    pub max_siblings: usize,
    pub max_segment_prewarm: usize,
}

impl Default for ForecastConfig {
    fn default() -> Self {
        Self {
            record_enabled: true,
            forecast_enabled: true,
            window_size: DEFAULT_FORECAST_WINDOW,
            max_siblings: 16,
            max_segment_prewarm: 256,
        }
    }
}

impl ForecastConfig {
    /// Reads configuration from `STRATA_*` environment variables with defaults.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = crate::envx::var("STRATA_DRAW_RECORD") {
            cfg.record_enabled = v.trim() != "0";
        }
        if let Ok(v) = crate::envx::var("STRATA_PIPELINE_FORECAST") {
            cfg.forecast_enabled = v.trim() != "0";
        }
        if let Some(n) = crate::envx::var("STRATA_FORECAST_WINDOW")
            .ok()
            .and_then(|v| v.trim().parse().ok())
        {
            cfg.window_size = n;
        }
        if let Some(n) = crate::envx::var("STRATA_FORECAST_SIBLINGS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
        {
            cfg.max_siblings = n;
        }
        if let Some(n) = crate::envx::var("STRATA_FORECAST_SEGMENT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
        {
            cfg.max_segment_prewarm = n;
        }
        cfg
    }
}

/// Per-segment and whole-run forecast hit/miss statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ForecastStats {
    pub drew: u64,
    pub made: u64,
    pub missed: u64,
    pub nothing_started: u64,
    pub forecast_hits: u64,
}

impl ForecastStats {
    pub fn add(&mut self, other: Self) {
        self.drew += other.drew;
        self.made += other.made;
        self.missed += other.missed;
        self.nothing_started += other.nothing_started;
        self.forecast_hits += other.forecast_hits;
    }
}

/// Dedicated low-priority speculative pipeline pre-warm queue.
#[derive(Debug, Default)]
pub struct ForecastQueue {
    queue: VecDeque<String>,
    enqueued: HashSet<String>,
}

impl ForecastQueue {
    pub fn push(&mut self, key: String) -> bool {
        if self.enqueued.insert(key.clone()) {
            self.queue.push_back(key);
            true
        } else {
            false
        }
    }

    pub fn pop(&mut self) -> Option<String> {
        self.queue.pop_front()
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn contains(&self, key: &str) -> bool {
        self.enqueued.contains(key)
    }
}

/// Records first-draw pipeline order per loading-screen segment and speculatively
/// queues upcoming pipelines in a dedicated low-priority queue.
#[derive(Debug)]
pub struct DrawOrderForecaster {
    config: ForecastConfig,
    segment: u32,
    segment_stats: ForecastStats,
    run_stats: ForecastStats,
    seen_this_run: HashSet<String>,
    by_segment: HashMap<u32, Vec<String>>,
    place: HashMap<String, (u32, usize)>,
    recorded_lines: Vec<(u32, String)>,
    pub queue: ForecastQueue,
}

impl DrawOrderForecaster {
    pub fn new(config: ForecastConfig) -> Self {
        Self {
            config,
            segment: 1,
            segment_stats: ForecastStats::default(),
            run_stats: ForecastStats::default(),
            seen_this_run: HashSet::new(),
            by_segment: HashMap::new(),
            place: HashMap::new(),
            recorded_lines: Vec::new(),
            queue: ForecastQueue::default(),
        }
    }

    /// Loads a previously recorded `draw-order.txt` from a reader.
    pub fn load_from_reader<R: BufRead>(&mut self, reader: R) -> io::Result<usize> {
        let mut count = 0usize;
        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some((seg_str, key)) = trimmed.split_once('\t') {
                if let Ok(seg) = seg_str.trim().parse::<u32>() {
                    let key = key.trim().to_string();
                    if !key.is_empty() {
                        let list = self.by_segment.entry(seg).or_default();
                        let idx = list.len();
                        list.push(key.clone());
                        self.place.insert(key, (seg, idx));
                        count += 1;
                    }
                }
            }
        }
        Ok(count)
    }

    /// Saves the recorded draw order to a writer, capped at `MAX_DRAW_ORDER_LINES`.
    pub fn save_to_writer<W: Write>(&self, mut writer: W) -> io::Result<()> {
        writer.write_all(DRAW_ORDER_HEADER.as_bytes())?;
        let start = self
            .recorded_lines
            .len()
            .saturating_sub(MAX_DRAW_ORDER_LINES);
        for (seg, key) in &self.recorded_lines[start..] {
            writeln!(writer, "{seg}\t{key}")?;
        }
        Ok(())
    }

    /// Loads from a file path if it exists.
    pub fn load_file(&mut self, path: &Path) -> io::Result<usize> {
        let file = std::fs::File::open(path)?;
        self.load_from_reader(io::BufReader::new(file))
    }

    /// Saves to a file path atomically-friendly.
    pub fn save_file(&self, path: &Path) -> io::Result<()> {
        let file = std::fs::File::create(path)?;
        self.save_to_writer(io::BufWriter::new(file))
    }

    /// Advances to the next loading-screen segment (e.g., when present gap > 1s)
    /// and speculatively queues the next segment's recorded pipelines.
    pub fn on_loading_screen(&mut self) -> usize {
        self.run_stats.add(self.segment_stats);
        self.segment_stats = ForecastStats::default();
        self.segment += 1;
        if !self.config.forecast_enabled {
            return 0;
        }
        let mut queued = 0usize;
        if let Some(keys) = self.by_segment.get(&self.segment) {
            for key in keys.iter().take(self.config.max_segment_prewarm) {
                if !self.seen_this_run.contains(key) && self.queue.push(key.clone()) {
                    queued += 1;
                }
            }
        }
        queued
    }

    /// Records a draw using `key`, updates hit/miss stats, and enqueues the
    /// lookahead window + optional permutation family siblings.
    pub fn on_draw(
        &mut self,
        key: &str,
        pipeline_ready: bool,
        anything_started: bool,
        family_siblings: &[String],
    ) -> usize {
        if !self.seen_this_run.insert(key.to_string()) {
            return 0;
        }

        self.segment_stats.drew += 1;
        if pipeline_ready {
            self.segment_stats.made += 1;
        } else {
            self.segment_stats.missed += 1;
            if !anything_started {
                self.segment_stats.nothing_started += 1;
            }
        }
        if self.queue.contains(key) {
            self.segment_stats.forecast_hits += 1;
        }

        if self.config.record_enabled {
            self.recorded_lines.push((self.segment, key.to_string()));
        }

        if !self.config.forecast_enabled {
            return 0;
        }

        let mut queued = 0usize;
        if let Some(&(seg, idx)) = self.place.get(key) {
            if let Some(list) = self.by_segment.get(&seg) {
                let end = (idx + 1 + self.config.window_size).min(list.len());
                for next_key in &list[idx + 1..end] {
                    if !self.seen_this_run.contains(next_key) && self.queue.push(next_key.clone()) {
                        queued += 1;
                    }
                }
            }
        }

        for sibling in family_siblings.iter().take(self.config.max_siblings) {
            if !self.seen_this_run.contains(sibling) && self.queue.push(sibling.clone()) {
                queued += 1;
            }
        }
        queued
    }

    pub fn current_segment(&self) -> u32 {
        self.segment
    }

    pub fn segment_stats(&self) -> ForecastStats {
        self.segment_stats
    }

    pub fn total_stats(&self) -> ForecastStats {
        let mut total = self.run_stats;
        total.add(self.segment_stats);
        total
    }
}

// ============================================================================
// 2. Non-RT GPU Pass Skip List Checked Before Pipeline Build
// ============================================================================

/// Reason a GPU pass was skipped prior to pipeline compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassSkipReason {
    BvhSkinning,
    RtLightProbe,
    DecalDefrag,
    HeatHaze,
    CustomHash,
}

/// Checks whether a pass should be skipped *before* compiling its pipeline when
/// hardware ray tracing is disabled.
///
/// Covers the 41 `bvh_skinning` passes, 4 RT-only light-probe passes, decal
/// defrag, and heat-haze passes.
#[derive(Debug)]
pub struct NonRtPassSkipList {
    bvh_skinning_passes: HashSet<String>,
    rt_light_probe_passes: HashSet<String>,
    custom_hashes: HashSet<u64>,
    skip_decal_defrag: bool,
    skip_heat_haze: bool,
    skipped_count: AtomicU64,
}

impl Default for NonRtPassSkipList {
    fn default() -> Self {
        let mut bvh_skinning_passes = HashSet::with_capacity(41);
        for i in 0..41 {
            bvh_skinning_passes.insert(format!("bvh_skinning_{i:02}"));
        }
        let mut rt_light_probe_passes = HashSet::with_capacity(4);
        for name in [
            "rt_light_probe_trace",
            "rt_light_probe_update",
            "rt_light_probe_blend",
            "rt_light_probe_irradiance",
        ] {
            rt_light_probe_passes.insert(name.to_string());
        }
        Self {
            bvh_skinning_passes,
            rt_light_probe_passes,
            custom_hashes: HashSet::new(),
            skip_decal_defrag: false,
            skip_heat_haze: false,
            skipped_count: AtomicU64::new(0),
        }
    }
}

impl NonRtPassSkipList {
    /// Ultra-performance preset: keeps decal defragmentation enabled but skips heat haze.
    pub fn ultra_performance() -> Self {
        let mut list = Self::default();
        list.skip_heat_haze = true;
        list
    }

    pub fn skip_decal_defrag(&self) -> bool {
        self.skip_decal_defrag
    }

    pub fn skip_heat_haze(&self) -> bool {
        self.skip_heat_haze
    }
    pub fn add_custom_hash(&mut self, shader_hash: u64) {
        self.custom_hashes.insert(shader_hash);
    }

    pub fn bvh_skinning_count(&self) -> usize {
        self.bvh_skinning_passes.len()
    }

    pub fn rt_light_probe_count(&self) -> usize {
        self.rt_light_probe_passes.len()
    }
}

/// Face-mesh relocation preset (`STRATA_FACES_FIX`, Item 1.9).
/// Relocates animated face-mesh vertex buffers to avoid stale/corrupted facial geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaceMeshRelocationConfig {
    pub enabled: bool,
    pub preserve_decal_defrag: bool,
    pub preserve_heat_haze: bool,
}

impl Default for FaceMeshRelocationConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl FaceMeshRelocationConfig {
    pub fn from_env() -> Self {
        Self::from_lookup(|k| crate::envx::var(k).ok())
    }

    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let enabled = get("STRATA_FACES_FIX").is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        });
        Self {
            enabled,
            preserve_decal_defrag: true,
            preserve_heat_haze: true,
        }
    }
}

impl NonRtPassSkipList {
    /// Evaluates whether a pass should be skipped before pipeline compilation.
    /// Always returns `None` when `rt_enabled` is `true` (except explicit non-RT
    /// custom overrides if desired — here RT-enabled runs all RT passes).
    pub fn should_skip(
        &self,
        pass_name: &str,
        shader_hash: u64,
        rt_enabled: bool,
    ) -> Option<PassSkipReason> {
        if rt_enabled {
            return None;
        }
        let lower = pass_name.to_ascii_lowercase();
        let reason = if self.bvh_skinning_passes.contains(&lower) || lower.contains("bvh_skinning")
        {
            Some(PassSkipReason::BvhSkinning)
        } else if self.rt_light_probe_passes.contains(&lower) || lower.contains("rt_light_probe") {
            Some(PassSkipReason::RtLightProbe)
        } else if self.skip_decal_defrag && lower.contains("decal_defrag") {
            Some(PassSkipReason::DecalDefrag)
        } else if self.skip_heat_haze && lower.contains("heat_haze") {
            Some(PassSkipReason::HeatHaze)
        } else if self.custom_hashes.contains(&shader_hash) {
            Some(PassSkipReason::CustomHash)
        } else {
            None
        };

        if reason.is_some() {
            self.skipped_count.fetch_add(1, Ordering::Relaxed);
        }
        reason
    }

    pub fn skipped_total(&self) -> u64 {
        self.skipped_count.load(Ordering::Relaxed)
    }
}

// ============================================================================
// 3. Bounded 80 ms Missing-PSO Wait Cap
// ============================================================================

/// Default per-missing-PSO wait cap (80 ms) to prevent multi-second frame hitches.
pub const DEFAULT_MISSING_PSO_WAIT_CAP: Duration = Duration::from_millis(80);

/// Outcome of waiting for a missing PSO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsoWaitOutcome {
    Ready { waited: Duration },
    TimedOut { waited: Duration },
}

/// Enforces a bounded wait cap when a draw encounters a missing PSO.
#[derive(Debug)]
pub struct MissingPsoWaiter {
    cap: Duration,
    timeouts: AtomicU64,
    ready_hits: AtomicU64,
}

impl Default for MissingPsoWaiter {
    fn default() -> Self {
        Self::new(DEFAULT_MISSING_PSO_WAIT_CAP)
    }
}

impl MissingPsoWaiter {
    pub fn new(cap: Duration) -> Self {
        Self {
            cap,
            timeouts: AtomicU64::new(0),
            ready_hits: AtomicU64::new(0),
        }
    }

    pub fn cap(&self) -> Duration {
        self.cap
    }

    /// Polls `is_ready` until it returns `true` or `self.cap` elapses.
    pub fn wait_until_ready<F>(&self, mut is_ready: F) -> PsoWaitOutcome
    where
        F: FnMut() -> bool,
    {
        let start = Instant::now();
        loop {
            if is_ready() {
                self.ready_hits.fetch_add(1, Ordering::Relaxed);
                return PsoWaitOutcome::Ready {
                    waited: start.elapsed(),
                };
            }
            let elapsed = start.elapsed();
            if elapsed >= self.cap {
                self.timeouts.fetch_add(1, Ordering::Relaxed);
                return PsoWaitOutcome::TimedOut { waited: elapsed };
            }
            let remaining = self.cap - elapsed;
            thread::sleep(remaining.min(Duration::from_millis(1)));
        }
    }

    pub fn timeouts(&self) -> u64 {
        self.timeouts.load(Ordering::Relaxed)
    }

    pub fn ready_hits(&self) -> u64 {
        self.ready_hits.load(Ordering::Relaxed)
    }
}

// ============================================================================
// 4. Async Reaper Thread (`STRATA_BURY_ASYNC`) & Async Landed-List Recycling (`STRATA_ASYNC_LAND`)
// ============================================================================

/// Returns whether `STRATA_BURY_ASYNC` is enabled (default: `true`).
pub fn bury_async_enabled() -> bool {
    crate::envx::var("STRATA_BURY_ASYNC")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

/// Returns whether `STRATA_ASYNC_LAND` is enabled (default: `true`).
pub fn async_land_enabled() -> bool {
    crate::envx::var("STRATA_ASYNC_LAND")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

/// Background reaper thread that drops completed GPU resources off the critical
/// submit thread (`STRATA_BURY_ASYNC`).
pub struct AsyncReaper<T: Send + 'static> {
    tx: Option<mpsc::Sender<T>>,
    handle: Option<JoinHandle<()>>,
    reaped: Arc<AtomicU64>,
    async_mode: bool,
}

impl<T: Send + 'static> AsyncReaper<T> {
    pub fn new(async_mode: bool) -> Self {
        let reaped = Arc::new(AtomicU64::new(0));
        if !async_mode {
            return Self {
                tx: None,
                handle: None,
                reaped,
                async_mode: false,
            };
        }
        let (tx, rx) = mpsc::channel::<T>();
        let reaped_bg = Arc::clone(&reaped);
        let handle = thread::Builder::new()
            .name("strata-gpu-reaper".to_string())
            .spawn(move || {
                while let Ok(item) = rx.recv() {
                    drop(item);
                    reaped_bg.fetch_add(1, Ordering::Relaxed);
                }
            })
            .expect("failed to spawn strata-gpu-reaper thread");
        Self {
            tx: Some(tx),
            handle: Some(handle),
            reaped,
            async_mode: true,
        }
    }

    /// Sends a completed resource to be dropped off-thread (or drops inline if sync).
    pub fn bury(&self, item: T) {
        if self.async_mode {
            if let Some(tx) = &self.tx {
                match tx.send(item) {
                    Ok(()) => return,
                    Err(err) => {
                        drop(err.0);
                        self.reaped.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                }
            }
        }
        drop(item);
        self.reaped.fetch_add(1, Ordering::Relaxed);
    }

    pub fn reaped_count(&self) -> u64 {
        self.reaped.load(Ordering::Relaxed)
    }

    /// Drains all queued items and joins the reaper thread.
    pub fn shutdown(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl<T: Send + 'static> Drop for AsyncReaper<T> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Background recycler that resets landed command lists off the critical submit
/// thread and returns them to a ready pool (`STRATA_ASYNC_LAND`).
pub struct AsyncLandedListRecycler<L: Send + 'static> {
    tx: Option<mpsc::Sender<L>>,
    ready_rx: mpsc::Receiver<L>,
    ready_tx_sync: Option<mpsc::Sender<L>>,
    handle: Option<JoinHandle<()>>,
    recycled: Arc<AtomicU64>,
    async_mode: bool,
}

impl<L: Send + 'static> AsyncLandedListRecycler<L> {
    pub fn new<F>(async_mode: bool, mut reset_fn: F) -> Self
    where
        F: FnMut(&mut L) + Send + 'static,
    {
        let recycled = Arc::new(AtomicU64::new(0));
        let (ready_tx, ready_rx) = mpsc::channel::<L>();
        if !async_mode {
            return Self {
                tx: None,
                ready_rx,
                ready_tx_sync: Some(ready_tx),
                handle: None,
                recycled,
                async_mode: false,
            };
        }
        let (tx, rx) = mpsc::channel::<L>();
        let recycled_bg = Arc::clone(&recycled);
        let handle = thread::Builder::new()
            .name("strata-gpu-land-recycler".to_string())
            .spawn(move || {
                while let Ok(mut list) = rx.recv() {
                    reset_fn(&mut list);
                    recycled_bg.fetch_add(1, Ordering::Relaxed);
                    let _ = ready_tx.send(list);
                }
            })
            .expect("failed to spawn strata-gpu-land-recycler thread");
        Self {
            tx: Some(tx),
            ready_rx,
            ready_tx_sync: None,
            handle: Some(handle),
            recycled,
            async_mode: true,
        }
    }

    /// Submits a landed command list for asynchronous reset.
    pub fn recycle(&self, mut list: L, sync_reset: impl FnOnce(&mut L)) {
        if self.async_mode {
            if let Some(tx) = &self.tx {
                if tx.send(list).is_ok() {
                    return;
                }
            }
            return;
        }
        sync_reset(&mut list);
        self.recycled.fetch_add(1, Ordering::Relaxed);
        if let Some(ready_tx) = &self.ready_tx_sync {
            let _ = ready_tx.send(list);
        }
    }

    /// Non-blocking pop of a reset, ready-to-record command list.
    pub fn try_acquire(&self) -> Option<L> {
        self.ready_rx.try_recv().ok()
    }

    pub fn recycled_count(&self) -> u64 {
        self.recycled.load(Ordering::Relaxed)
    }

    pub fn shutdown(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl<L: Send + 'static> Drop for AsyncLandedListRecycler<L> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// 5. Batched Card Compare/Rehash Spans (`STRATA_CARD_BATCH`) & Shared GPU Compare
// ============================================================================

/// Returns whether `STRATA_CARD_BATCH` is enabled (default: `true`).
pub fn card_batch_enabled() -> bool {
    crate::envx::var("STRATA_CARD_BATCH")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

/// A contiguous GPU virtual-address span `[start, start + len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CardSpan {
    pub start: u64,
    pub len: u64,
}

impl CardSpan {
    pub const fn end(&self) -> u64 {
        self.start.saturating_add(self.len)
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Coalesces adjacent or near-adjacent card compare/rehash spans into minimal
/// batched GPU compare/rehash dispatches.
#[derive(Debug, Clone)]
pub struct CardCompareBatcher {
    pub max_gap_bytes: u64,
    pub max_span_bytes: u64,
}

impl Default for CardCompareBatcher {
    fn default() -> Self {
        Self {
            max_gap_bytes: 4096,
            max_span_bytes: 4 << 20,
        }
    }
}

impl CardCompareBatcher {
    pub fn batch(&self, spans: &[CardSpan]) -> Vec<CardSpan> {
        let mut sorted: Vec<CardSpan> = spans.iter().copied().filter(|s| !s.is_empty()).collect();
        if sorted.is_empty() {
            return Vec::new();
        }
        sorted.sort_unstable_by_key(|s| (s.start, s.len));

        let mut merged = Vec::with_capacity(sorted.len());
        let mut cur = sorted[0];
        for next in sorted.into_iter().skip(1) {
            let gap = next.start.saturating_sub(cur.end());
            let candidate_end = cur.end().max(next.end());
            let candidate_len = candidate_end.saturating_sub(cur.start);
            if gap <= self.max_gap_bytes && candidate_len <= self.max_span_bytes {
                cur.len = candidate_len;
            } else {
                merged.push(cur);
                cur = next;
            }
        }
        merged.push(cur);
        merged
    }
}

/// Deduplicates overlapping GPU compare requests across multiple pieces in the
/// same submission so each overlapping region is compared once on the GPU.
#[derive(Debug, Default)]
pub struct SharedCompareDeduplicator {
    merged: Vec<CardSpan>,
    /// Maps each piece's index to the index of the merged compare span covering it.
    piece_to_merged: Vec<usize>,
}

impl SharedCompareDeduplicator {
    pub fn build(piece_spans: &[CardSpan]) -> Self {
        if piece_spans.is_empty() {
            return Self::default();
        }
        let mut indexed: Vec<(usize, CardSpan)> = piece_spans
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, s)| !s.is_empty())
            .collect();
        indexed.sort_unstable_by_key(|(_, s)| (s.start, s.len));

        let mut merged: Vec<CardSpan> = Vec::new();
        let mut piece_to_merged = vec![usize::MAX; piece_spans.len()];

        for (piece_idx, span) in indexed {
            if let Some(last) = merged.last_mut() {
                if span.start <= last.end() {
                    let new_end = last.end().max(span.end());
                    last.len = new_end - last.start;
                    piece_to_merged[piece_idx] = merged.len() - 1;
                    continue;
                }
            }
            merged.push(span);
            piece_to_merged[piece_idx] = merged.len() - 1;
        }

        Self {
            merged,
            piece_to_merged,
        }
    }

    pub fn merged_spans(&self) -> &[CardSpan] {
        &self.merged
    }

    pub fn merged_index_for_piece(&self, piece_idx: usize) -> Option<usize> {
        self.piece_to_merged
            .get(piece_idx)
            .copied()
            .filter(|&idx| idx != usize::MAX)
    }
}

// ============================================================================
// 6. Batched Indirect Clamp + Adjacent ExecuteIndirect Merging + Mesh (X,0,0)->(X,1,1)
// ============================================================================

/// Kind of indirect execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndirectKind {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
}

/// Normalizes X-only mesh shader indirect dispatch dimensions `(X, 0, 0) -> (X, 1, 1)`
/// so Vulkan/D3D12 mesh dispatches with `x > 0, y == 0, z == 0` are not dropped.
pub const fn normalize_mesh_indirect_dims(x: u32, y: u32, z: u32) -> (u32, u32, u32) {
    if x > 0 && y == 0 && z == 0 {
        (x, 1, 1)
    } else {
        (x, y, z)
    }
}

/// A single indirect argument clamp request queued into an `IndirectBatcher`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectClampEntry {
    pub buffer_id: u64,
    pub src_offset: u64,
    pub scratch_offset: u64,
    pub kind: IndirectKind,
    pub stride: u32,
}

/// Batches single-record indirect argument clamps into one scratch pass.
#[derive(Debug, Default)]
pub struct IndirectBatcher {
    entries: Vec<IndirectClampEntry>,
    scratch_cursor: u64,
}

impl IndirectBatcher {
    /// Queues a single-record clamp if eligible (`max_count == 1`, no count buffer, non-mesh).
    /// Returns the assigned scratch offset if batched, or `None` if it must be clamped individually.
    pub fn try_batch(
        &mut self,
        buffer_id: u64,
        src_offset: u64,
        kind: IndirectKind,
        stride: u32,
        max_count: u32,
        has_count_buffer: bool,
    ) -> Option<u64> {
        if max_count != 1 || has_count_buffer || kind == IndirectKind::DispatchMesh || stride == 0 {
            return None;
        }
        let scratch_offset = self.scratch_cursor;
        self.scratch_cursor += u64::from(stride);
        self.entries.push(IndirectClampEntry {
            buffer_id,
            src_offset,
            scratch_offset,
            kind,
            stride,
        });
        Some(scratch_offset)
    }

    /// Flushes the current batch (e.g., on list close, `defer_copy`, `defer_write`, or mesh indirect).
    pub fn end_batch(&mut self) -> Vec<IndirectClampEntry> {
        self.scratch_cursor = 0;
        std::mem::take(&mut self.entries)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// An `ExecuteIndirect` command candidate for adjacent merging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecuteIndirectCmd {
    pub pipeline_id: u64,
    pub signature_id: u64,
    pub buffer_id: u64,
    pub arg_offset: u64,
    pub stride: u32,
    pub max_count: u32,
    pub has_count_buffer: bool,
    pub kind: IndirectKind,
}

/// Merges adjacent compatible `ExecuteIndirect` commands into multi-draw calls.
pub fn merge_adjacent_indirect_execs(cmds: &[ExecuteIndirectCmd]) -> Vec<ExecuteIndirectCmd> {
    let mut out: Vec<ExecuteIndirectCmd> = Vec::with_capacity(cmds.len());
    for &cmd in cmds {
        if let Some(prev) = out.last_mut() {
            let prev_end = prev
                .arg_offset
                .saturating_add(u64::from(prev.stride) * u64::from(prev.max_count));
            let compatible = !prev.has_count_buffer
                && !cmd.has_count_buffer
                && prev.pipeline_id == cmd.pipeline_id
                && prev.signature_id == cmd.signature_id
                && prev.buffer_id == cmd.buffer_id
                && prev.stride == cmd.stride
                && prev.kind == cmd.kind
                && prev.stride > 0
                && cmd.arg_offset == prev_end;
            if compatible {
                prev.max_count = prev.max_count.saturating_add(cmd.max_count);
                continue;
            }
        }
        out.push(cmd);
    }
    out
}

// ============================================================================
// 7. GPU-Side Fill/Copy (`card_steps`) + Coalesced Landing Guards + Lock-Free AtomicU64 Watch
// ============================================================================

/// Maximum intermediate buffer bytes per submission for GPU-side `card_steps`.
pub const CARD_STEPS_BETWEEN_BYTES: u64 = 4 << 20;
/// Maximum number of `card_steps` per submission.
pub const CARD_STEPS_MAX_COUNT: usize = 12_288;

/// Stage of GPU-side fill/copy execution (`STRATA_CARD_STEPS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardStepsStage {
    Off = 0,
    ConstantBufferFills = 1,
    FillsAndCopies = 2,
}

impl CardStepsStage {
    pub fn from_env() -> Self {
        match crate::envx::var("STRATA_CARD_STEPS").ok().as_deref() {
            Some("1") => Self::ConstantBufferFills,
            Some("2") => Self::FillsAndCopies,
            _ => Self::Off,
        }
    }
}

/// A candidate step for GPU-side execution ahead of a submission's lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardStep {
    Fill {
        src_va: u64,
        len: u64,
        descriptor_slot: u32,
    },
    Copy {
        src_va: u64,
        dst_va: u64,
        len: u64,
    },
}

/// Plans which fill/copy steps can be executed on the GPU ahead of a submission's
/// command lists without stalling the CPU submit thread.
#[derive(Debug)]
pub struct CardStepsPlanner {
    stage: CardStepsStage,
}

impl CardStepsPlanner {
    pub const fn new(stage: CardStepsStage) -> Self {
        Self { stage }
    }

    /// Selects eligible steps within the `CARD_STEPS_BETWEEN_BYTES` and
    /// `CARD_STEPS_MAX_COUNT` budgets. Returns `None` if refused (e.g., stage off
    /// or budget exceeded).
    pub fn plan(&self, steps: &[CardStep]) -> Option<Vec<CardStep>> {
        if self.stage == CardStepsStage::Off || steps.is_empty() {
            return None;
        }
        let mut accepted = Vec::new();
        let mut total_bytes = 0u64;
        for &step in steps {
            let len = match step {
                CardStep::Fill { len, .. } => len,
                CardStep::Copy { len, .. } => {
                    if self.stage != CardStepsStage::FillsAndCopies {
                        continue;
                    }
                    len
                }
            };
            if accepted.len() >= CARD_STEPS_MAX_COUNT
                || total_bytes.saturating_add(len) > CARD_STEPS_BETWEEN_BYTES
            {
                return None;
            }
            total_bytes += len;
            accepted.push(step);
        }
        if accepted.is_empty() {
            None
        } else {
            Some(accepted)
        }
    }
}

/// Coalesces copy-back landing ranges and notifies view-memory guards.
#[derive(Debug, Default)]
pub struct CoalescedLandingGuards {
    pending: Vec<CardSpan>,
    notified_generations: u64,
}

impl CoalescedLandingGuards {
    pub fn record_landing(&mut self, span: CardSpan) {
        if !span.is_empty() {
            self.pending.push(span);
        }
    }

    /// Coalesces all pending landing spans and invokes `on_guard_hit` for each
    /// coalesced range.
    pub fn flush(&mut self, mut on_guard_hit: impl FnMut(CardSpan)) -> usize {
        let batcher = CardCompareBatcher {
            max_gap_bytes: 0,
            max_span_bytes: u64::MAX,
        };
        let coalesced = batcher.batch(&self.pending);
        self.pending.clear();
        for &span in &coalesced {
            on_guard_hit(span);
        }
        self.notified_generations += 1;
        coalesced.len()
    }

    pub fn generation(&self) -> u64 {
        self.notified_generations
    }
}

/// Lock-free `AtomicU64` watch tracker for hot-path page/view dirty tracking.
#[derive(Debug)]
pub struct LockFreeWatchTracker {
    words: Vec<AtomicU64>,
    generation: AtomicU64,
}

impl LockFreeWatchTracker {
    pub fn new(slot_count: usize) -> Self {
        let word_count = slot_count.div_ceil(64).max(1);
        let words = (0..word_count).map(|_| AtomicU64::new(0)).collect();
        Self {
            words,
            generation: AtomicU64::new(1),
        }
    }

    pub fn mark_dirty(&self, slot: usize) {
        let word_idx = slot / 64;
        let bit = 1u64 << (slot % 64);
        if let Some(word) = self.words.get(word_idx) {
            word.fetch_or(bit, Ordering::Release);
            self.generation.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn is_dirty(&self, slot: usize) -> bool {
        let word_idx = slot / 64;
        let bit = 1u64 << (slot % 64);
        self.words
            .get(word_idx)
            .map(|w| (w.load(Ordering::Acquire) & bit) != 0)
            .unwrap_or(false)
    }

    /// Atomically takes and clears all dirty slot indices.
    pub fn drain_dirty(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for (word_idx, word) in self.words.iter().enumerate() {
            let mut bits = word.swap(0, Ordering::AcqRel);
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                out.push(word_idx * 64 + tz);
                bits &= bits - 1;
            }
        }
        out
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

// ============================================================================
// 8. 2–3 Frames-Ahead Async Present / Submit Window & Join Cap of 4
// ============================================================================

/// Minimum frames-ahead depth for async present.
pub const MIN_ASYNC_FRAMES_AHEAD: u32 = 2;
/// Maximum frames-ahead depth for async present.
pub const MAX_ASYNC_FRAMES_AHEAD: u32 = 3;
/// Maximum number of command lists joined into a single submission.
pub const MAX_SUBMIT_JOIN_CAP: usize = 4;

/// Tracks a 2–3 frames-ahead async present/submit window and enforces the
/// submission join cap of 4.
#[derive(Debug)]
pub struct AsyncPresentWindow {
    max_frames_ahead: u32,
    submitted_frame: AtomicU64,
    landed_frame: AtomicU64,
}

impl AsyncPresentWindow {
    pub fn new(frames_ahead: u32) -> Self {
        let clamped = frames_ahead.clamp(MIN_ASYNC_FRAMES_AHEAD, MAX_ASYNC_FRAMES_AHEAD);
        Self {
            max_frames_ahead: clamped,
            submitted_frame: AtomicU64::new(0),
            landed_frame: AtomicU64::new(0),
        }
    }

    pub fn max_frames_ahead(&self) -> u32 {
        self.max_frames_ahead
    }

    pub fn in_flight(&self) -> u64 {
        let sub = self.submitted_frame.load(Ordering::Acquire);
        let land = self.landed_frame.load(Ordering::Acquire);
        sub.saturating_sub(land)
    }

    pub fn can_submit(&self) -> bool {
        self.in_flight() < u64::from(self.max_frames_ahead)
    }

    pub fn record_submit(&self) -> u64 {
        self.submitted_frame.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn record_landed(&self, frame_id: u64) {
        self.landed_frame.fetch_max(frame_id, Ordering::Release);
    }

    /// Clamps a batch of command lists to the join cap (`MAX_SUBMIT_JOIN_CAP = 4`).
    pub fn clamp_join_count(requested: usize) -> usize {
        requested.min(MAX_SUBMIT_JOIN_CAP)
    }
}

// ============================================================================
// 9. Disable UNIFIED Copy-Back Under Hardware RT (DXR Flicker Fix)
// ============================================================================

/// Copy-back synchronization mode for shadow/host-copy memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyBackMode {
    Unified,
    Separate,
}

/// Resolves the copy-back mode, disabling UNIFIED copy-back whenever hardware
/// ray tracing is enabled to avoid DXR flicker.
pub const fn resolve_copy_back_mode(hw_rt_enabled: bool, requested_unified: bool) -> CopyBackMode {
    if hw_rt_enabled || !requested_unified {
        CopyBackMode::Separate
    } else {
        CopyBackMode::Unified
    }
}

// ============================================================================
// 10. Vulkan GPU Crash Diagnostics (`VK_EXT_device_fault` + NV/AMD/Aftermath)
// ============================================================================

pub const VK_EXT_DEVICE_FAULT_NAME: &str = "VK_EXT_device_fault";
pub const VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME: &str = "VK_NV_device_diagnostic_checkpoints";
pub const VK_NV_DEVICE_DIAGNOSTICS_CONFIG_NAME: &str = "VK_NV_device_diagnostics_config";
pub const VK_AMD_BUFFER_MARKER_NAME: &str = "VK_AMD_buffer_marker";

/// Requested Vulkan GPU crash diagnostic extensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceFaultRequest {
    pub fault: bool,
    pub diagnostics_config: bool,
    pub markers: bool,
    pub aftermath: bool,
}

impl Default for DeviceFaultRequest {
    fn default() -> Self {
        Self {
            fault: true,
            diagnostics_config: true,
            markers: true,
            aftermath: false,
        }
    }
}

/// Negotiated Vulkan GPU crash diagnostic extensions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceFaultExtensions {
    pub fault: bool,
    pub checkpoints: bool,
    pub diagnostics_config: bool,
    pub markers: bool,
}

/// Negotiates supported crash-diagnostic Vulkan device extensions.
pub fn select_fault_extensions(
    advertised: &[&str],
    request: DeviceFaultRequest,
) -> (DeviceFaultExtensions, Vec<&'static str>) {
    let has = |name: &str| advertised.contains(&name);
    let enabled = DeviceFaultExtensions {
        fault: request.fault && has(VK_EXT_DEVICE_FAULT_NAME),
        checkpoints: request.fault && has(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME),
        diagnostics_config: (request.diagnostics_config || request.aftermath)
            && has(VK_NV_DEVICE_DIAGNOSTICS_CONFIG_NAME),
        markers: request.markers && has(VK_AMD_BUFFER_MARKER_NAME),
    };
    let mut names = Vec::new();
    if enabled.fault {
        names.push(VK_EXT_DEVICE_FAULT_NAME);
    }
    if enabled.checkpoints {
        names.push(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME);
    }
    if enabled.diagnostics_config {
        names.push(VK_NV_DEVICE_DIAGNOSTICS_CONFIG_NAME);
    }
    if enabled.markers {
        names.push(VK_AMD_BUFFER_MARKER_NAME);
    }
    (enabled, names)
}

/// Command kind encoded into an NV diagnostic checkpoint / AMD buffer marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CheckpointKind {
    Draw = 1,
    Dispatch = 2,
    Copy = 3,
    Resolve = 4,
    Clear = 5,
}

impl CheckpointKind {
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            1 => Some(Self::Draw),
            2 => Some(Self::Dispatch),
            3 => Some(Self::Copy),
            4 => Some(Self::Resolve),
            5 => Some(Self::Clear),
            _ => None,
        }
    }
}

/// Opaque 64-bit checkpoint marker encoding `(submission, list, command, kind)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointMarker {
    pub submission: u32,
    pub list: u32,
    pub command: u32,
    pub kind: CheckpointKind,
}

impl CheckpointMarker {
    pub const TAG: u64 = 0xa;
    pub const MAX_LIST: u32 = 0xff;
    pub const MAX_COMMAND: u32 = 0x1_ffff;

    pub const fn encode(self) -> Option<u64> {
        if self.submission == 0 || self.list > Self::MAX_LIST || self.command > Self::MAX_COMMAND {
            return None;
        }
        let encoded = (Self::TAG << 60)
            | ((self.submission as u64) << 28)
            | ((self.list as u64) << 20)
            | ((self.command as u64) << 3)
            | (self.kind as u64);
        Some(encoded)
    }

    pub const fn decode(raw: u64) -> Option<Self> {
        if (raw >> 60) != Self::TAG {
            return None;
        }
        let submission = ((raw >> 28) & 0xffff_ffff) as u32;
        let list = ((raw >> 20) & 0xff) as u32;
        let command = ((raw >> 3) & 0x1_ffff) as u32;
        let Some(kind) = CheckpointKind::from_bits((raw & 0x7) as u8) else {
            return None;
        };
        if submission == 0 {
            return None;
        }
        Some(Self {
            submission,
            list,
            command,
            kind,
        })
    }
}

/// Structured GPU crash diagnostic report combining `VK_EXT_device_fault`,
/// NV checkpoints, AMD buffer markers, and Aftermath state.
#[derive(Debug, Clone, Default)]
pub struct CrashDiagnosticsReport {
    pub description: String,
    pub fault_addresses: Vec<u64>,
    pub checkpoints: Vec<CheckpointMarker>,
    pub amd_marker_value: Option<u32>,
    pub aftermath_dump_path: Option<String>,
}

// ============================================================================
// 11. Host Scheduling & Presenter Deadlock Fix
// ============================================================================

/// Computes a CPU affinity mask that keeps GPU list/submit threads off title cores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostThreadAffinityPlan {
    pub title_mask: u64,
    pub host_mask: u64,
}

impl HostThreadAffinityPlan {
    /// Given `total_cores` (1..=64) and `title_mask`, assigns host list/submit
    /// threads to the complementary cores. Falls back to all cores if the title
    /// already claims every core.
    pub fn compute(total_cores: u32, title_mask: u64) -> Self {
        let clamped_cores = total_cores.clamp(1, 64);
        let all_mask = if clamped_cores == 64 {
            u64::MAX
        } else {
            (1u64 << clamped_cores) - 1
        };
        let masked_title = title_mask & all_mask;
        let complement = all_mask & !masked_title;
        let host_mask = if complement != 0 {
            complement
        } else {
            all_mask
        };
        Self {
            title_mask: masked_title,
            host_mask,
        }
    }
}

/// Presenter wrapper that guarantees the internal presenter lock is released
/// *before* invoking the base-plane present call, preventing deadlock when the
/// present callback re-enters or waits on another thread holding presenter state.
pub struct DeadlockSafePresenter<S> {
    state: Mutex<S>,
    in_base_present: AtomicBool,
}

impl<S> DeadlockSafePresenter<S> {
    pub fn new(state: S) -> Self {
        Self {
            state: Mutex::new(state),
            in_base_present: AtomicBool::new(false),
        }
    }

    /// Prepares presentation under the lock, drops the lock, and then executes
    /// `base_plane_present` without holding the presenter mutex.
    pub fn present<T, R>(
        &self,
        prepare: impl FnOnce(&mut S) -> T,
        base_plane_present: impl FnOnce(T) -> R,
    ) -> R {
        let token = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            prepare(&mut guard)
        };
        // Presenter lock is guaranteed released before base-plane present runs.
        self.in_base_present.store(true, Ordering::Release);
        let result = base_plane_present(token);
        self.in_base_present.store(false, Ordering::Release);
        result
    }

    pub fn try_lock_state(&self) -> bool {
        self.state.try_lock().is_ok()
    }
}

/// Snapshot of queue signal wait vs. landing durations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueueSignalProfileSnapshot {
    pub samples: u64,
    pub total_signal_wait_ns: u64,
    pub total_landing_ns: u64,
}

/// Profiles queue signal wait time versus landing time.
#[derive(Debug, Default)]
pub struct QueueSignalProfiler {
    samples: AtomicU64,
    total_signal_wait_ns: AtomicU64,
    total_landing_ns: AtomicU64,
}

impl QueueSignalProfiler {
    pub fn record(&self, signal_wait: Duration, landing: Duration) {
        self.samples.fetch_add(1, Ordering::Relaxed);
        self.total_signal_wait_ns
            .fetch_add(signal_wait.as_nanos() as u64, Ordering::Relaxed);
        self.total_landing_ns
            .fetch_add(landing.as_nanos() as u64, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> QueueSignalProfileSnapshot {
        QueueSignalProfileSnapshot {
            samples: self.samples.load(Ordering::Relaxed),
            total_signal_wait_ns: self.total_signal_wait_ns.load(Ordering::Relaxed),
            total_landing_ns: self.total_landing_ns.load(Ordering::Relaxed),
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_draw_order_forecaster_window_siblings_and_segments() {
        let mut fc = DrawOrderForecaster::new(ForecastConfig {
            window_size: 2,
            max_siblings: 2,
            max_segment_prewarm: 4,
            ..ForecastConfig::default()
        });
        let seed = "# header\n1\tpso_a\n1\tpso_b\n1\tpso_c\n1\tpso_d\n2\tpso_e\n2\tpso_f\n";
        let loaded = fc.load_from_reader(Cursor::new(seed)).unwrap();
        assert_eq!(loaded, 6);

        let queued = fc.on_draw(
            "pso_a",
            false,
            false,
            &["pso_a_sib1".to_string(), "pso_a_sib2".to_string()],
        );
        // Window queues pso_b, pso_c + 2 siblings = 4
        assert_eq!(queued, 4);
        assert_eq!(fc.queue.len(), 4);

        // Next draw hits forecast
        let _ = fc.on_draw("pso_b", true, true, &[]);
        assert_eq!(fc.segment_stats().forecast_hits, 1);
        assert_eq!(fc.segment_stats().made, 1);
        assert_eq!(fc.segment_stats().missed, 1);
        assert_eq!(fc.segment_stats().nothing_started, 1);

        // Loading screen advances to segment 2 and pre-warms pso_e, pso_f
        let seg_queued = fc.on_loading_screen();
        assert_eq!(fc.current_segment(), 2);
        assert_eq!(seg_queued, 2);

        // Round-trip save
        let mut buf = Vec::new();
        fc.save_to_writer(&mut buf).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("1\tpso_a\n"));
        assert!(text.contains("1\tpso_b\n"));
    }

    #[test]
    fn test_non_rt_pass_skip_list() {
        let mut skip = NonRtPassSkipList::default();
        assert_eq!(skip.bvh_skinning_count(), 41);
        assert_eq!(skip.rt_light_probe_count(), 4);
        skip.add_custom_hash(0xDEAD_BEEF);

        assert_eq!(
            skip.should_skip("bvh_skinning_00", 0, false),
            Some(PassSkipReason::BvhSkinning)
        );
        assert_eq!(
            skip.should_skip("rt_light_probe_trace", 0, false),
            Some(PassSkipReason::RtLightProbe)
        );
        // Item 1.9: decal defrag and heat haze are enabled by default; heat haze is
        // skipped only in ultra-performance preset.
        assert_eq!(skip.should_skip("world_decal_defrag", 0, false), None);
        assert_eq!(skip.should_skip("post_heat_haze", 0, false), None);
        let ultra = NonRtPassSkipList::ultra_performance();
        assert_eq!(ultra.should_skip("world_decal_defrag", 0, false), None);
        assert_eq!(
            ultra.should_skip("post_heat_haze", 0, false),
            Some(PassSkipReason::HeatHaze)
        );
        assert_eq!(
            skip.should_skip("unknown_pass", 0xDEAD_BEEF, false),
            Some(PassSkipReason::CustomHash)
        );
        assert_eq!(skip.should_skip("gbuffer_opaque", 123, false), None);
        // When RT is enabled, none of the RT passes are skipped
        assert_eq!(skip.should_skip("bvh_skinning_00", 0, true), None);
        assert_eq!(skip.skipped_total(), 3);
    }

    #[test]
    fn test_missing_pso_wait_cap() {
        let waiter = MissingPsoWaiter::new(Duration::from_millis(15));
        let ready = waiter.wait_until_ready(|| true);
        assert!(matches!(ready, PsoWaitOutcome::Ready { .. }));

        let timed_out = waiter.wait_until_ready(|| false);
        match timed_out {
            PsoWaitOutcome::TimedOut { waited } => assert!(waited >= Duration::from_millis(15)),
            other => panic!("expected timeout, got {other:?}"),
        }
        assert_eq!(waiter.ready_hits(), 1);
        assert_eq!(waiter.timeouts(), 1);
    }

    #[test]
    fn test_async_reaper_and_landed_list_recycler() {
        let mut reaper = AsyncReaper::new(true);
        reaper.bury(vec![1u8; 64]);
        reaper.bury(vec![2u8; 64]);
        reaper.shutdown();
        assert_eq!(reaper.reaped_count(), 2);

        let mut recycler = AsyncLandedListRecycler::new(true, |v: &mut Vec<u32>| v.clear());
        recycler.recycle(vec![1, 2, 3], |v| v.clear());
        recycler.shutdown();
        let recycled = recycler.try_acquire().expect("expected recycled list");
        assert!(recycled.is_empty());
        assert_eq!(recycler.recycled_count(), 1);
    }

    #[test]
    fn test_card_compare_batcher_and_shared_dedup() {
        let batcher = CardCompareBatcher {
            max_gap_bytes: 256,
            max_span_bytes: 4096,
        };
        let spans = [
            CardSpan {
                start: 1000,
                len: 100,
            },
            CardSpan {
                start: 1200,
                len: 100,
            }, // gap 100 <= 256 -> merge
            CardSpan {
                start: 5000,
                len: 64,
            }, // far -> separate
        ];
        let merged = batcher.batch(&spans);
        assert_eq!(
            merged,
            vec![
                CardSpan {
                    start: 1000,
                    len: 300
                },
                CardSpan {
                    start: 5000,
                    len: 64
                },
            ]
        );

        let pieces = [
            CardSpan {
                start: 100,
                len: 50,
            },
            CardSpan {
                start: 120,
                len: 80,
            },
            CardSpan {
                start: 500,
                len: 20,
            },
        ];
        let dedup = SharedCompareDeduplicator::build(&pieces);
        assert_eq!(dedup.merged_spans().len(), 2);
        assert_eq!(dedup.merged_index_for_piece(0), Some(0));
        assert_eq!(dedup.merged_index_for_piece(1), Some(0));
        assert_eq!(dedup.merged_index_for_piece(2), Some(1));
    }

    #[test]
    fn test_indirect_batching_merging_and_mesh_dims() {
        assert_eq!(normalize_mesh_indirect_dims(16, 0, 0), (16, 1, 1));
        assert_eq!(normalize_mesh_indirect_dims(0, 0, 0), (0, 0, 0));
        assert_eq!(normalize_mesh_indirect_dims(16, 2, 1), (16, 2, 1));

        let mut batcher = IndirectBatcher::default();
        assert_eq!(
            batcher.try_batch(1, 0, IndirectKind::Draw, 16, 1, false),
            Some(0)
        );
        assert_eq!(
            batcher.try_batch(1, 16, IndirectKind::Draw, 16, 1, false),
            Some(16)
        );
        // Mesh indirect is not batched
        assert_eq!(
            batcher.try_batch(1, 32, IndirectKind::DispatchMesh, 12, 1, false),
            None
        );
        assert_eq!(batcher.end_batch().len(), 2);

        let cmds = [
            ExecuteIndirectCmd {
                pipeline_id: 7,
                signature_id: 3,
                buffer_id: 9,
                arg_offset: 0,
                stride: 20,
                max_count: 1,
                has_count_buffer: false,
                kind: IndirectKind::DrawIndexed,
            },
            ExecuteIndirectCmd {
                pipeline_id: 7,
                signature_id: 3,
                buffer_id: 9,
                arg_offset: 20,
                stride: 20,
                max_count: 2,
                has_count_buffer: false,
                kind: IndirectKind::DrawIndexed,
            },
        ];
        let merged = merge_adjacent_indirect_execs(&cmds);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].max_count, 3);
    }

    #[test]
    fn test_card_steps_landing_guards_and_lock_free_watch() {
        let planner = CardStepsPlanner::new(CardStepsStage::FillsAndCopies);
        let plan = planner
            .plan(&[
                CardStep::Fill {
                    src_va: 0x1000,
                    len: 480,
                    descriptor_slot: 5,
                },
                CardStep::Copy {
                    src_va: 0x2000,
                    dst_va: 0x3000,
                    len: 2048,
                },
            ])
            .expect("should accept");
        assert_eq!(plan.len(), 2);

        let mut guards = CoalescedLandingGuards::default();
        guards.record_landing(CardSpan {
            start: 0x100,
            len: 0x100,
        });
        guards.record_landing(CardSpan {
            start: 0x200,
            len: 0x100,
        });
        let mut seen = Vec::new();
        let count = guards.flush(|s| seen.push(s));
        assert_eq!(count, 1);
        assert_eq!(
            seen[0],
            CardSpan {
                start: 0x100,
                len: 0x200
            }
        );

        let watch = LockFreeWatchTracker::new(130);
        watch.mark_dirty(3);
        watch.mark_dirty(129);
        assert!(watch.is_dirty(3));
        assert!(watch.is_dirty(129));
        assert_eq!(watch.drain_dirty(), vec![3, 129]);
        assert!(!watch.is_dirty(3));
    }

    #[test]
    fn test_async_present_window_and_copy_back_policy() {
        let win = AsyncPresentWindow::new(3);
        assert_eq!(win.max_frames_ahead(), 3);
        assert!(win.can_submit());
        let f1 = win.record_submit();
        let _f2 = win.record_submit();
        let _f3 = win.record_submit();
        assert!(!win.can_submit());
        win.record_landed(f1);
        assert!(win.can_submit());
        assert_eq!(
            AsyncPresentWindow::clamp_join_count(10),
            MAX_SUBMIT_JOIN_CAP
        );

        assert_eq!(resolve_copy_back_mode(true, true), CopyBackMode::Separate);
        assert_eq!(resolve_copy_back_mode(false, true), CopyBackMode::Unified);
    }

    #[test]
    fn test_vulkan_fault_extensions_and_checkpoint_encoding() {
        let advertised = [
            VK_EXT_DEVICE_FAULT_NAME,
            VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME,
            VK_AMD_BUFFER_MARKER_NAME,
        ];
        let (ext, names) = select_fault_extensions(&advertised, DeviceFaultRequest::default());
        assert!(ext.fault);
        assert!(ext.checkpoints);
        assert!(!ext.diagnostics_config);
        assert!(ext.markers);
        assert_eq!(names.len(), 3);

        let marker = CheckpointMarker {
            submission: 42,
            list: 7,
            command: 1234,
            kind: CheckpointKind::Dispatch,
        };
        let encoded = marker.encode().expect("valid marker");
        assert_eq!(CheckpointMarker::decode(encoded), Some(marker));
    }

    #[test]
    fn test_host_affinity_presenter_deadlock_fix_and_profiler() {
        let plan = HostThreadAffinityPlan::compute(8, 0b0000_1111);
        assert_eq!(plan.title_mask, 0b0000_1111);
        assert_eq!(plan.host_mask, 0b1111_0000);

        let presenter = DeadlockSafePresenter::new(0u64);
        let lock_was_free = presenter.present(
            |frame| {
                *frame += 1;
                *frame
            },
            |_frame| presenter.try_lock_state(),
        );
        assert!(
            lock_was_free,
            "presenter lock must be released before base-plane present"
        );

        let profiler = QueueSignalProfiler::default();
        profiler.record(Duration::from_micros(500), Duration::from_micros(200));
        let snap = profiler.snapshot();
        assert_eq!(snap.samples, 1);
        assert_eq!(snap.total_signal_wait_ns, 500_000);
        assert_eq!(snap.total_landing_ns, 200_000);
    }
}

// ============================================================================
// #16: Indirect Batching Across Heap-Reading Shaders & Inline CBV Slot 0 Reuse
// #17: ASK_FIRST, OFF_LINE, Open Host-List Reset Detection & Signal Scheduling
// ============================================================================

/// Controls indirect batching across heap-reading shaders (`STRATA_BATCH_HEAP_READS`)
/// and inline CBV slot 0 fill reuse (#16).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectBatchHeapConfig {
    pub batch_heap_reads: bool,
    pub inline_cbv0_reuse: bool,
}

impl IndirectBatchHeapConfig {
    pub fn parse_from<F>(get: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        Self {
            batch_heap_reads: get("STRATA_BATCH_HEAP_READS").is_none_or(|v| v.trim() != "0"),
            inline_cbv0_reuse: get("STRATA_INLINE_CBV0").is_none_or(|v| v.trim() != "0"),
        }
    }

    /// Returns `true` if an indirect batch can stay open across a shader that
    /// reads from the descriptor heap (only flushes on UAV/heap writes).
    pub const fn can_keep_batch_open(
        &self,
        shader_reads_heap: bool,
        shader_writes_heap: bool,
    ) -> bool {
        if shader_writes_heap {
            return false;
        }
        !shader_reads_heap || self.batch_heap_reads
    }
}

/// Caches the last inline CBV slot 0 payload hash/VA to reuse fills across draws (#16).
#[derive(Debug, Default, Clone, Copy)]
pub struct InlineCbv0ReuseCache {
    last_va: Option<u64>,
    last_hash: u64,
    pub hits: u64,
    pub misses: u64,
}

impl InlineCbv0ReuseCache {
    /// Returns `true` if the inline CBV0 fill can be reused without re-uploading.
    pub fn check_or_update(&mut self, va: u64, content_hash: u64) -> bool {
        if self.last_va == Some(va) && self.last_hash == content_hash {
            self.hits += 1;
            true
        } else {
            self.last_va = Some(va);
            self.last_hash = content_hash;
            self.misses += 1;
            false
        }
    }

    pub fn invalidate(&mut self) {
        self.last_va = None;
        self.last_hash = 0;
    }
}

/// Experimental submission & write-watch scheduling switches (#17):
/// `ASK_FIRST=1`, `OFF_LINE=1`, `TELL_FIRST=1`, `SIGNAL_EARLY=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmissionSchedulingSwitches {
    /// Query write-watch early before command-list translation (`ASK_FIRST`).
    pub ask_first: bool,
    /// Defer card-step slot building to an off-line worker thread (`OFF_LINE`).
    pub off_line: bool,
    /// Signal completion fence before host post-submit bookkeeping (`TELL_FIRST`).
    pub tell_first: bool,
    /// Signal queue fence early ahead of trailing readback/teardown (`SIGNAL_EARLY`).
    pub signal_early: bool,
}

impl SubmissionSchedulingSwitches {
    pub fn parse_from<F>(get: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let on = |a: &str, b: &str| get(a).or_else(|| get(b)).is_some_and(|v| v.trim() == "1");
        Self {
            ask_first: on("STRATA_ASK_FIRST", "ASK_FIRST"),
            off_line: on("STRATA_OFF_LINE", "OFF_LINE"),
            tell_first: on("STRATA_TELL_FIRST", "TELL_FIRST"),
            signal_early: on("STRATA_SIGNAL_EARLY", "SIGNAL_EARLY"),
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }
}

/// Detects an open host command list when the title calls `Reset()` without a
/// prior `Close()` (#17), closing/discarding it cleanly before reuse.
#[derive(Debug, Default)]
pub struct HostListResetGuard {
    open_lists: HashMap<u64, bool>,
    pub forced_closes: u64,
}

impl HostListResetGuard {
    pub fn mark_open(&mut self, list_id: u64) {
        self.open_lists.insert(list_id, true);
    }

    pub fn mark_closed(&mut self, list_id: u64) {
        self.open_lists.insert(list_id, false);
    }

    /// Called on title `Reset(list_id)`. Returns `true` if the host list was
    /// still open and had to be force-closed before resetting.
    pub fn on_title_reset(&mut self, list_id: u64) -> bool {
        let was_open = self.open_lists.get(&list_id).copied().unwrap_or(false);
        if was_open {
            self.forced_closes += 1;
        }
        self.open_lists.insert(list_id, true);
        was_open
    }
}

#[cfg(test)]
mod batch_and_sched_tests {
    use super::*;

    #[test]
    fn indirect_batch_stays_open_across_heap_reads_and_reuses_cbv0() {
        let cfg = IndirectBatchHeapConfig::parse_from(|_| None);
        assert!(cfg.can_keep_batch_open(true, false));
        assert!(!cfg.can_keep_batch_open(true, true));

        let mut cbv0 = InlineCbv0ReuseCache::default();
        assert!(!cbv0.check_or_update(0x1000, 0xABCD));
        assert!(cbv0.check_or_update(0x1000, 0xABCD));
        assert!(!cbv0.check_or_update(0x1000, 0x1234));
        assert_eq!(cbv0.hits, 1);
        assert_eq!(cbv0.misses, 2);
    }

    #[test]
    fn scheduling_switches_and_open_host_list_reset_guard() {
        let sw = SubmissionSchedulingSwitches::parse_from(|k| match k {
            "ASK_FIRST" | "OFF_LINE" | "TELL_FIRST" | "SIGNAL_EARLY" => Some("1".into()),
            _ => None,
        });
        assert!(sw.ask_first && sw.off_line && sw.tell_first && sw.signal_early);

        let mut guard = HostListResetGuard::default();
        guard.mark_open(7);
        assert!(guard.on_title_reset(7)); // was still open -> forced close
        guard.mark_closed(7);
        assert!(!guard.on_title_reset(7)); // cleanly closed
        assert_eq!(guard.forced_closes, 1);
    }
}

/// Adjacent `ExecuteIndirect` record eligible for merging (`STRATA_INDIRECT_MERGE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectCallRecord {
    pub signature_id: u64,
    pub arg_buffer_va: u64,
    pub arg_offset: u64,
    pub arg_stride: u32,
    pub max_command_count: u32,
    pub has_count_buffer: bool,
}

/// Merge consecutive `ExecuteIndirect` records on the same command list when
/// they share signature, argument buffer, stride, and contiguous offsets.
pub fn merge_adjacent_indirects(records: &[IndirectCallRecord]) -> Vec<IndirectCallRecord> {
    let mut merged: Vec<IndirectCallRecord> = Vec::with_capacity(records.len());
    for &rec in records {
        if let Some(last) = merged.last_mut() {
            let expected_offset = last
                .arg_offset
                .saturating_add(u64::from(last.max_command_count) * u64::from(last.arg_stride));
            if !last.has_count_buffer
                && !rec.has_count_buffer
                && last.signature_id == rec.signature_id
                && last.arg_buffer_va == rec.arg_buffer_va
                && last.arg_stride == rec.arg_stride
                && rec.arg_offset == expected_offset
            {
                last.max_command_count =
                    last.max_command_count.saturating_add(rec.max_command_count);
                continue;
            }
        }
        merged.push(rec);
    }
    merged
}

/// Barrier joining & committed-texture aliasing-barrier skip (`STRATA_JOIN_BARRIERS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransitionRecord {
    pub resource_id: u64,
    pub before_state: u32,
    pub after_state: u32,
    pub is_aliasing: bool,
    pub is_committed_texture: bool,
}

/// Coalesces adjacent state transitions on the same resource and skips redundant
/// aliasing barriers on committed (non-placed) textures.
pub fn join_and_filter_barriers(records: &[TransitionRecord]) -> Vec<TransitionRecord> {
    let mut out: Vec<TransitionRecord> = Vec::with_capacity(records.len());
    for &rec in records {
        if rec.is_aliasing && rec.is_committed_texture {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if last.resource_id == rec.resource_id
                && !last.is_aliasing
                && !rec.is_aliasing
                && last.after_state == rec.before_state
            {
                last.after_state = rec.after_state;
                continue;
            }
        }
        out.push(rec);
    }
    out
}

/// Batched dirty-page card compare/rehash span (`STRATA_CARD_BATCH`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardCompareSpan {
    pub base_va: u64,
    pub byte_len: u64,
}

/// Coalesces adjacent or overlapping dirty-page spans into minimal batched dispatches.
pub fn batch_card_compare_spans(mut spans: Vec<CardCompareSpan>) -> Vec<CardCompareSpan> {
    if spans.is_empty() {
        return spans;
    }
    spans.sort_unstable_by_key(|s| s.base_va);
    let mut out: Vec<CardCompareSpan> = Vec::with_capacity(spans.len());
    for span in spans {
        if span.byte_len == 0 {
            continue;
        }
        if let Some(last) = out.last_mut() {
            let last_end = last.base_va.saturating_add(last.byte_len);
            let span_end = span.base_va.saturating_add(span.byte_len);
            if span.base_va <= last_end {
                last.byte_len = last_end.max(span_end).saturating_sub(last.base_va);
                continue;
            }
        }
        out.push(span);
    }
    out
}

/// GPU-driven mesh draw amplification planner (packs instanced meshlet draws
/// into indirect amplification dispatches).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshAmplificationPlan {
    pub meshlet_count: u32,
    pub instance_count: u32,
    pub amplification_groups: u32,
}

impl MeshAmplificationPlan {
    pub fn plan(meshlet_count: u32, instance_count: u32, meshlets_per_group: u32) -> Self {
        let total = meshlet_count.saturating_mul(instance_count.max(1));
        let mpg = meshlets_per_group.max(1);
        Self {
            meshlet_count,
            instance_count: instance_count.max(1),
            amplification_groups: total.div_ceil(mpg),
        }
    }
}

#[cfg(test)]
mod exec_opt_extra_tests {
    use super::*;

    #[test]
    fn merges_adjacent_indirects_and_joins_barriers() {
        let merged = merge_adjacent_indirects(&[
            IndirectCallRecord {
                signature_id: 1,
                arg_buffer_va: 0x1000,
                arg_offset: 0,
                arg_stride: 16,
                max_command_count: 2,
                has_count_buffer: false,
            },
            IndirectCallRecord {
                signature_id: 1,
                arg_buffer_va: 0x1000,
                arg_offset: 32,
                arg_stride: 16,
                max_command_count: 3,
                has_count_buffer: false,
            },
        ]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].max_command_count, 5);

        let barriers = join_and_filter_barriers(&[
            TransitionRecord {
                resource_id: 7,
                before_state: 0,
                after_state: 0,
                is_aliasing: true,
                is_committed_texture: true,
            },
            TransitionRecord {
                resource_id: 7,
                before_state: 1,
                after_state: 2,
                is_aliasing: false,
                is_committed_texture: true,
            },
            TransitionRecord {
                resource_id: 7,
                before_state: 2,
                after_state: 4,
                is_aliasing: false,
                is_committed_texture: true,
            },
        ]);
        assert_eq!(barriers.len(), 1);
        assert_eq!(barriers[0].before_state, 1);
        assert_eq!(barriers[0].after_state, 4);
    }

    #[test]
    fn batches_card_spans_and_plans_mesh_amplification() {
        let batched = batch_card_compare_spans(vec![
            CardCompareSpan {
                base_va: 0x2000,
                byte_len: 4096,
            },
            CardCompareSpan {
                base_va: 0x1000,
                byte_len: 4096,
            },
            CardCompareSpan {
                base_va: 0x5000,
                byte_len: 4096,
            },
        ]);
        assert_eq!(batched.len(), 2);
        assert_eq!(
            batched[0],
            CardCompareSpan {
                base_va: 0x1000,
                byte_len: 8192
            }
        );

        let amp = MeshAmplificationPlan::plan(100, 4, 32);
        assert_eq!(amp.amplification_groups, 13);
    }
}
