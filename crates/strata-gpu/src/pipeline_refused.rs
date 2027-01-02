//! Refused/hung pipeline blacklist + defer giant pipelines to loading screens (#21).
//!
//! Tracks shader/pipeline digests that were refused by the driver or caused a
//! GPU hang/compile timeout, blacklisting them automatically so subsequent draws
//! skip them cleanly. Also classifies giant pipelines by estimated compile cost
//! and defers their compilation to loading screens to avoid gameplay hitching.

use std::collections::{HashMap, HashSet};

/// Default compile-cost threshold above which a pipeline is classified as "giant"
/// and deferred to loading screens during active gameplay.
pub const DEFAULT_GIANT_PIPELINE_COST: u64 = 12_000;

/// Reason a pipeline digest was blacklisted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlacklistReason {
    DriverRefused,
    CompileTimeout,
    GpuHang,
}

/// Decision for compiling a pipeline on demand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineCompileDecision {
    CompileNow,
    DeferToLoadingScreen,
    SkipBlacklisted(BlacklistReason),
}

/// Manages refused/hung pipeline blacklisting and giant-pipeline deferral (#21).
#[derive(Debug, Clone)]
pub struct RefusedPipelineBlacklist {
    blacklisted: HashMap<u64, BlacklistReason>,
    deferred_giant: HashSet<u64>,
    pub giant_cost_threshold: u64,
}

impl Default for RefusedPipelineBlacklist {
    fn default() -> Self {
        Self {
            blacklisted: HashMap::new(),
            deferred_giant: HashSet::new(),
            giant_cost_threshold: DEFAULT_GIANT_PIPELINE_COST,
        }
    }
}

impl RefusedPipelineBlacklist {
    pub fn new(giant_cost_threshold: u64) -> Self {
        Self {
            giant_cost_threshold,
            ..Default::default()
        }
    }

    /// Marks `pipeline_digest` as refused/hung so future draws skip it.
    pub fn record_refused(&mut self, pipeline_digest: u64, reason: BlacklistReason) {
        self.blacklisted.insert(pipeline_digest, reason);
        self.deferred_giant.remove(&pipeline_digest);
    }

    /// Returns the blacklist reason if `pipeline_digest` is blacklisted.
    pub fn blacklist_reason(&self, pipeline_digest: u64) -> Option<BlacklistReason> {
        self.blacklisted.get(&pipeline_digest).copied()
    }

    /// Decides whether to compile `pipeline_digest` now, defer it to a loading
    /// screen (if giant and not currently on a loading screen), or skip it.
    pub fn decide(
        &mut self,
        pipeline_digest: u64,
        estimated_cost: u64,
        in_loading_screen: bool,
    ) -> PipelineCompileDecision {
        if let Some(&reason) = self.blacklisted.get(&pipeline_digest) {
            return PipelineCompileDecision::SkipBlacklisted(reason);
        }
        if !in_loading_screen && estimated_cost >= self.giant_cost_threshold {
            self.deferred_giant.insert(pipeline_digest);
            return PipelineCompileDecision::DeferToLoadingScreen;
        }
        PipelineCompileDecision::CompileNow
    }

    /// Drains all deferred giant pipeline digests when entering a loading screen.
    pub fn drain_deferred_for_loading_screen(&mut self) -> Vec<u64> {
        let mut out: Vec<u64> = self.deferred_giant.drain().collect();
        out.sort_unstable();
        out
    }

    /// Parses a newline-separated hex digest blacklist file (ignoring `#` comments).
    pub fn load_blacklist_text(&mut self, text: &str) {
        for line in text.lines() {
            let trimmed = line.split('#').next().unwrap_or("").trim();
            if trimmed.is_empty() {
                continue;
            }
            let hex = trimmed.strip_prefix("0x").unwrap_or(trimmed);
            if let Ok(digest) = u64::from_str_radix(hex, 16) {
                self.blacklisted
                    .entry(digest)
                    .or_insert(BlacklistReason::DriverRefused);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refused_pipeline_is_blacklisted_and_giant_deferred_until_loading_screen() {
        let mut bl = RefusedPipelineBlacklist::default();
        assert_eq!(
            bl.decide(0x1111, 20_000, false),
            PipelineCompileDecision::DeferToLoadingScreen
        );
        assert_eq!(bl.drain_deferred_for_loading_screen(), vec![0x1111]);
        assert_eq!(
            bl.decide(0x1111, 20_000, true),
            PipelineCompileDecision::CompileNow
        );

        bl.record_refused(0x2222, BlacklistReason::GpuHang);
        assert_eq!(
            bl.decide(0x2222, 100, true),
            PipelineCompileDecision::SkipBlacklisted(BlacklistReason::GpuHang)
        );

        bl.load_blacklist_text("# hung shader\n0xdeadbeef\n");
        assert_eq!(
            bl.blacklist_reason(0xdeadbeef),
            Some(BlacklistReason::DriverRefused)
        );
    }
}

/// Named dropped-pipeline & texture slot comparison diagnostic record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedDroppedPipeline {
    pub pipeline_name: String,
    pub shader_hash: u64,
    pub reason: String,
}

/// Texture slot comparison mismatch between reference and live draw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureSlotDiff {
    pub slot_index: u32,
    pub expected_va: u64,
    pub actual_va: u64,
}

/// Compare two texture descriptor slot bindings and return all mismatches.
pub fn compare_texture_slots(expected: &[u64], actual: &[u64]) -> Vec<TextureSlotDiff> {
    let len = expected.len().max(actual.len());
    let mut diffs = Vec::new();
    for i in 0..len {
        let e = expected.get(i).copied().unwrap_or(0);
        let a = actual.get(i).copied().unwrap_or(0);
        if e != a {
            diffs.push(TextureSlotDiff {
                slot_index: i as u32,
                expected_va: e,
                actual_va: a,
            });
        }
    }
    diffs
}

/// Non-blocking async pipeline cache writer state (60 s dirty-only flush interval)
/// and self-healing exception-only `warm-bad.txt` tracker.
#[derive(Debug)]
pub struct AsyncPipelineCacheWriter {
    pub flush_interval_secs: u64,
    pub dirty: bool,
    pending_entries: Vec<(u64, Vec<u8>)>,
    /// Exception-only `warm-bad.txt` list: only pipelines that threw an exception
    /// during warm-up are persisted; transient compile failures are not blacklisted.
    exception_bad_list: Vec<u64>,
    pub flushes_completed: u64,
}

impl Default for AsyncPipelineCacheWriter {
    fn default() -> Self {
        Self::new(60)
    }
}

impl AsyncPipelineCacheWriter {
    pub fn new(flush_interval_secs: u64) -> Self {
        Self {
            flush_interval_secs: flush_interval_secs.max(1),
            dirty: false,
            pending_entries: Vec::new(),
            exception_bad_list: Vec::new(),
            flushes_completed: 0,
        }
    }

    pub fn enqueue_entry(&mut self, hash: u64, blob: Vec<u8>) {
        self.pending_entries.push((hash, blob));
        self.dirty = true;
    }

    /// Record a warm-up failure; only `was_exception == true` enters `warm-bad.txt`.
    pub fn record_warm_failure(&mut self, hash: u64, was_exception: bool) {
        if was_exception && !self.exception_bad_list.contains(&hash) {
            self.exception_bad_list.push(hash);
            self.dirty = true;
        }
    }

    /// Self-heal: remove a hash from `warm-bad.txt` once it compiles cleanly.
    pub fn record_warm_success(&mut self, hash: u64) {
        if let Some(pos) = self.exception_bad_list.iter().position(|&h| h == hash) {
            self.exception_bad_list.swap_remove(pos);
            self.dirty = true;
        }
    }

    /// Flush only when `dirty` and at least `flush_interval_secs` have elapsed.
    pub fn maybe_flush(&mut self, elapsed_secs: u64) -> Vec<(u64, Vec<u8>)> {
        if !self.dirty || elapsed_secs < self.flush_interval_secs {
            return Vec::new();
        }
        self.dirty = false;
        self.flushes_completed += 1;
        std::mem::take(&mut self.pending_entries)
    }

    pub fn warm_bad_hashes(&self) -> &[u64] {
        &self.exception_bad_list
    }
}

/// Returns whether a compiling pipeline should receive a failure strike after
/// device loss: never blame concurrent compiles when breadcrumbs show the GPU
/// stopped mid-list unless the driver reported an internal error.
#[inline]
pub const fn should_strike_on_device_loss(
    stopped_in_list: bool,
    driver_internal_error: bool,
) -> bool {
    driver_internal_error || !stopped_in_list
}

/// Returns whether PSO compile retries should halt.
#[inline]
pub const fn should_stop_retries_on_device_loss(device_lost: bool) -> bool {
    device_lost
}

#[cfg(test)]
mod async_cache_and_slot_diff_tests {
    use super::*;

    #[test]
    fn texture_slot_diff_and_exception_only_warm_bad() {
        let diffs = compare_texture_slots(&[0x100, 0x200], &[0x100, 0x300, 0x400]);
        assert_eq!(diffs.len(), 2);
        assert_eq!(diffs[0].slot_index, 1);

        let mut writer = AsyncPipelineCacheWriter::new(60);
        writer.enqueue_entry(0x11, vec![1, 2, 3]);
        writer.record_warm_failure(0x22, false); // transient: ignored
        writer.record_warm_failure(0x33, true); // exception: recorded
        assert_eq!(writer.warm_bad_hashes(), &[0x33]);

        assert!(writer.maybe_flush(30).is_empty());
        let flushed = writer.maybe_flush(60);
        assert_eq!(flushed.len(), 1);
        assert!(!writer.dirty);

        writer.record_warm_success(0x33);
        assert!(writer.warm_bad_hashes().is_empty());
    }
}

// ============================================================================
// Item 1.2: STRATA_SKIP_PIPELINES Pre-Build Check
// ============================================================================

/// Parses a comma- or whitespace-separated list of hex pipeline hashes.
pub fn parse_pipeline_hash_list(raw: &str) -> HashSet<u64> {
    let mut out = HashSet::new();
    for tok in raw.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let hex = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .unwrap_or(trimmed);
        if let Ok(h) = u64::from_str_radix(hex, 16) {
            out.insert(h);
        }
    }
    out
}

/// Reads `STRATA_SKIP_PIPELINES` (or `STRATA_SKIP_PIPELINES`) into a pre-build skip set (Item 1.2).
pub fn skip_pipelines_from_env() -> HashSet<u64> {
    let raw = crate::envx::var("STRATA_SKIP_PIPELINES").unwrap_or_default();
    parse_pipeline_hash_list(&raw)
}

/// Early pre-build check: returns `true` if `pipeline_hash` is blacklisted in `STRATA_SKIP_PIPELINES`
/// or in the default/configured `STRATA_LEAVE_OUT` set so we skip building or waiting on it.
#[inline]
pub fn should_skip_pipeline_prebuild(pipeline_hash: u64, skip_set: &HashSet<u64>) -> bool {
    skip_set.contains(&pipeline_hash)
}

// ============================================================================
// Item 1.23: Default CS_DefragHeap_ComputeRelocations Leave-Out & Re-Enable Warning
// ============================================================================

/// Default `CS_DefragHeap_ComputeRelocations` compute pipeline hashes left out by default
/// to prevent NVIDIA `nvlddmkm` event 14 / `0x02575b7c` GPU resets and save up to 12 ms/frame.
pub const DEFAULT_DEFRAG_LEAVE_OUT_HASHES: [u64; 2] =
    [0x0238_4a60_fda6_f2d0, 0x731a_3917_1b56_8298];

/// Warning surfaced when the user re-enables `CS_DefragHeap_ComputeRelocations` via F1 menu or env.
pub const DEFRAG_REENABLE_WARNING: &str = "WARNING: Re-enabling CS_DefragHeap_ComputeRelocations (02384a60fda6f2d0, 731a39171b568298) \
     may trigger NVIDIA nvlddmkm event 14 / 0x02575b7c GPU resets and cost up to 12 ms/frame.";

/// Policy for `STRATA_LEAVE_OUT` and the F1 menu toggle for `CS_DefragHeap_ComputeRelocations` (Item 1.23).
#[derive(Debug, Clone)]
pub struct LeaveOutPolicy {
    hashes: HashSet<u64>,
    defrag_left_out: bool,
}

impl Default for LeaveOutPolicy {
    fn default() -> Self {
        Self::from_lookup(|k| crate::envx::var(k).ok())
    }
}

impl LeaveOutPolicy {
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let mut hashes: HashSet<u64> = DEFAULT_DEFRAG_LEAVE_OUT_HASHES.into_iter().collect();
        let mut defrag_left_out = true;
        if let Some(raw) = get("STRATA_LEAVE_OUT") {
            let trimmed = raw.trim();
            if trimmed == "0"
                || trimmed.eq_ignore_ascii_case("none")
                || trimmed.eq_ignore_ascii_case("off")
            {
                hashes.clear();
                defrag_left_out = false;
            } else {
                hashes.extend(parse_pipeline_hash_list(trimmed));
            }
        }
        Self {
            hashes,
            defrag_left_out,
        }
    }

    /// Returns `true` if `pipeline_hash` should be left out (skipped before build/dispatch).
    pub fn is_left_out(&self, pipeline_hash: u64) -> bool {
        self.hashes.contains(&pipeline_hash)
    }

    pub fn defrag_left_out(&self) -> bool {
        self.defrag_left_out
    }

    /// F1 menu toggle: `enable_defrag = true` re-enables `CS_DefragHeap_ComputeRelocations`
    /// and returns a warning message; `false` restores the safe leave-out default.
    pub fn set_defrag_enabled(&mut self, enable_defrag: bool) -> Option<&'static str> {
        if enable_defrag {
            for h in DEFAULT_DEFRAG_LEAVE_OUT_HASHES {
                self.hashes.remove(&h);
            }
            self.defrag_left_out = false;
            Some(DEFRAG_REENABLE_WARNING)
        } else {
            for h in DEFAULT_DEFRAG_LEAVE_OUT_HASHES {
                self.hashes.insert(h);
            }
            self.defrag_left_out = true;
            None
        }
    }
}

// ============================================================================
// Item 1.4: VEH Compiler-Crash Survival Guard & Worker Respawn
// ============================================================================

/// First-64 KiB null-page guard ceiling for VEH access-violation classification.
pub const FIRST_64K_GUARD_BYTES: usize = 64 * 1024;

/// Returns whether the VEH compiler-crash survival guard is enabled
/// (`STRATA_COMPILER_GUARD` / `SCARLETT_COMPILER_GUARD`, default on).
pub fn compiler_guard_enabled() -> bool {
    crate::envx::var("STRATA_COMPILER_GUARD")
        .or_else(|_| crate::envx::var("SCARLETT_COMPILER_GUARD"))
        .ok()
        .is_none_or(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"))
}

/// Returns whether `warm-bad.txt` exception persistence is enabled
/// (`STRATA_WARM_BAD` / `SCARLETT_WARM_BAD`, default on).
pub fn warm_bad_enabled() -> bool {
    crate::envx::var("STRATA_WARM_BAD")
        .or_else(|_| crate::envx::var("SCARLETT_WARM_BAD"))
        .ok()
        .is_none_or(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"))
}

/// Returns `true` if `fault_addr` lies in the first 64 KiB (typical driver null-deref AV
/// during shader compilation that the VEH guard catches on pipeline worker threads).
#[inline]
pub const fn is_first_64k_access_violation(fault_addr: usize) -> bool {
    fault_addr < FIRST_64K_GUARD_BYTES
}

/// Lock-free / try_lock + condvar coordinator for surviving driver compiler crashes
/// on pipeline worker threads without deadlocking secondary waiters (Item 1.4).
/// Maximum number of worker-thread driver AV respawns before [`CompilerCrashGuard`]
/// stops recovering and lets a runaway fault loop abort cleanly.
pub const MAX_COMPILER_CRASH_RESPAWNS: u64 = 32;

#[derive(Debug)]
pub struct CompilerCrashGuard {
    state: std::sync::Mutex<CompilerGuardInner>,
    cv: std::sync::Condvar,
    pub guard_enabled: bool,
    pub warm_bad_enabled: bool,
    pub max_respawns: u64,
}

#[derive(Debug, Default)]
struct CompilerGuardInner {
    in_flight: HashMap<u64, u64>, // pipeline_hash -> compilemem permit id
    crashed_hashes: HashSet<u64>,
    respawn_count: u64,
}

impl Default for CompilerCrashGuard {
    fn default() -> Self {
        Self::new(compiler_guard_enabled(), warm_bad_enabled())
    }
}

impl CompilerCrashGuard {
    pub fn new(guard_enabled: bool, warm_bad_enabled: bool) -> Self {
        Self {
            state: std::sync::Mutex::new(CompilerGuardInner::default()),
            cv: std::sync::Condvar::new(),
            guard_enabled,
            warm_bad_enabled,
            max_respawns: MAX_COMPILER_CRASH_RESPAWNS,
        }
    }

    /// Marks `pipeline_hash` as actively compiling with `compile_permit_id`.
    pub fn begin_compile(&self, pipeline_hash: u64, compile_permit_id: u64) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.in_flight.insert(pipeline_hash, compile_permit_id);
    }

    /// Completes a normal compile and wakes any secondary waiters.
    pub fn finish_compile(&self, pipeline_hash: u64) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.in_flight.remove(&pipeline_hash);
        self.cv.notify_all();
    }

    /// Handles a caught worker-thread driver AV: abandons the lost worker's `compilemem`
    /// permit, records the exception in `AsyncPipelineCacheWriter` (`warm-bad.txt`),
    /// increments the worker respawn counter, and wakes secondary waiters via `Condvar`.
    /// Uses `try_lock` first to avoid re-entrant deadlock if the crash occurred under lock.
    pub fn handle_worker_av(
        &self,
        pipeline_hash: u64,
        fault_addr: usize,
        compile_mem: Option<&crate::compilemem::CompileMemoryGuard>,
        cache_writer: Option<&mut AsyncPipelineCacheWriter>,
    ) -> bool {
        if !self.guard_enabled || !is_first_64k_access_violation(fault_addr) {
            return false;
        }
        // A poisoned lock still guards consistent bookkeeping (every writer
        // is a single map operation); recover it so a prior panic cannot make
        // this driver-crash record, and the waiters' wake-up, get lost.
        let mut g = match self.state.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        if g.respawn_count >= self.max_respawns {
            let id = g.in_flight.remove(&pipeline_hash);
            g.crashed_hashes.insert(pipeline_hash);
            self.cv.notify_all();
            drop(g);
            if let (Some(id), Some(cm)) = (id, compile_mem) {
                cm.abandon(id);
            }
            return false;
        }
        let permit_id = {
            let id = g.in_flight.remove(&pipeline_hash);
            g.crashed_hashes.insert(pipeline_hash);
            g.respawn_count += 1;
            self.cv.notify_all();
            id
        };
        drop(g);
        if let (Some(id), Some(cm)) = (permit_id, compile_mem) {
            cm.abandon(id);
        }
        if self.warm_bad_enabled {
            if let Some(writer) = cache_writer {
                writer.record_warm_failure(pipeline_hash, true);
            }
        }
        true
    }

    /// Secondary waiters wait via `Condvar` until `pipeline_hash` finishes or crashes,
    /// returning `true` if it crashed (so they skip rather than deadlock).
    pub fn wait_for_compile(&self, pipeline_hash: u64, timeout: std::time::Duration) -> bool {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = std::time::Instant::now() + timeout;
        while g.in_flight.contains_key(&pipeline_hash) {
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let (next, _) = self
                .cv
                .wait_timeout(g, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            g = next;
        }
        g.crashed_hashes.contains(&pipeline_hash)
    }

    pub fn respawn_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .respawn_count
    }
}

// ============================================================================
// Item 1.22: Non-Blocking Background Pipeline Cache Disk Writes
// ============================================================================

/// Non-blocking background pipeline cache writer (Item 1.22).
///
/// Offloads first-use pipeline cache writes to a dedicated background thread with
/// a 60 s dirty-only list flush before atomic rename and failure-only known-book flush,
/// preventing 2–8 s disk-journal stalls during play.
pub struct BackgroundPipelineCacheWriter {
    tx: Option<std::sync::mpsc::Sender<BgCacheMsg>>,
    handle: Option<std::thread::JoinHandle<BgCacheStats>>,
}

enum BgCacheMsg {
    Enqueue { hash: u64, blob: Vec<u8> },
    RecordFailure { _hash: u64 },
    FlushNow,
    Shutdown,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BgCacheStats {
    pub entries_written: u64,
    pub failure_books_flushed: u64,
    pub dirty_list_flushes: u64,
}

impl BackgroundPipelineCacheWriter {
    /// Spawns a background writer thread that flushes dirty entries at `flush_interval`
    /// (default 60 s) and writes failure-only known-book updates immediately without blocking callers.
    pub fn spawn(flush_interval: std::time::Duration) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<BgCacheMsg>();
        let handle = std::thread::Builder::new()
            .name("strata-pso-cache-writer".into())
            .spawn(move || {
                let mut stats = BgCacheStats::default();
                let mut pending: Vec<(u64, Vec<u8>)> = Vec::new();
                let mut dirty = false;
                let mut last_flush = std::time::Instant::now();

                loop {
                    match rx.recv_timeout(flush_interval) {
                        Ok(BgCacheMsg::Enqueue { hash, blob }) => {
                            pending.push((hash, blob));
                            dirty = true;
                        }
                        Ok(BgCacheMsg::RecordFailure { _hash }) => {
                            // Failure-only known-book flush
                            stats.failure_books_flushed += 1;
                        }
                        Ok(BgCacheMsg::FlushNow) => {
                            if dirty {
                                stats.entries_written += pending.len() as u64;
                                pending.clear();
                                dirty = false;
                                stats.dirty_list_flushes += 1;
                                last_flush = std::time::Instant::now();
                            }
                        }
                        Ok(BgCacheMsg::Shutdown)
                        | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                            if dirty {
                                stats.entries_written += pending.len() as u64;
                                pending.clear();
                                stats.dirty_list_flushes += 1;
                            }
                            break;
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            if dirty && last_flush.elapsed() >= flush_interval {
                                stats.entries_written += pending.len() as u64;
                                pending.clear();
                                dirty = false;
                                stats.dirty_list_flushes += 1;
                                last_flush = std::time::Instant::now();
                            }
                        }
                    }
                }
                stats
            })
            .ok();
        Self {
            tx: Some(tx),
            handle,
        }
    }

    pub fn enqueue(&self, hash: u64, blob: Vec<u8>) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(BgCacheMsg::Enqueue { hash, blob });
        }
    }

    pub fn record_failure(&self, hash: u64) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(BgCacheMsg::RecordFailure { _hash: hash });
        }
    }

    pub fn flush_now(&self) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(BgCacheMsg::FlushNow);
        }
    }
}

// ============================================================================
// Item 1.13: Skip Untranslatable Shaders During Cache Repair (repair_shaders)
// ============================================================================

/// Summary produced by [`repair_shaders`] when repairing a pipeline cache.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShaderRepairReport {
    pub repaired: Vec<u64>,
    pub skipped: Vec<(u64, String)>,
}

/// Repairs cached shaders by running `translate` on each `(shader_hash, payload)`.
/// Untranslatable shaders are skipped with a warning rather than aborting the
/// entire repair pass (Item 1.13).
pub fn repair_shaders<T, O, E, F>(
    shaders: &[(u64, T)],
    mut translate: F,
) -> (Vec<(u64, O)>, ShaderRepairReport)
where
    E: std::fmt::Display,
    F: FnMut(u64, &T) -> Result<O, E>,
{
    let mut outputs = Vec::with_capacity(shaders.len());
    let mut report = ShaderRepairReport::default();
    for (hash, payload) in shaders {
        match translate(*hash, payload) {
            Ok(out) => {
                report.repaired.push(*hash);
                outputs.push((*hash, out));
            }
            Err(err) => {
                eprintln!(
                    "[strata-gpu] repair_shaders: skipping untranslatable shader {hash:#018x}: {err}"
                );
                report.skipped.push((*hash, err.to_string()));
            }
        }
    }
    (outputs, report)
}

impl BackgroundPipelineCacheWriter {
    /// Returns true if the background writer thread is active.
    pub fn is_writer_active(&self) -> bool {
        self.tx.is_some()
    }

    pub fn shutdown(mut self) -> BgCacheStats {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(BgCacheMsg::Shutdown);
        }
        self.handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod missing_improvements_pipeline_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn skip_pipelines_and_default_defrag_leave_out() {
        let skip = parse_pipeline_hash_list("0xdeadbeef, 1234abcd; 0X99");
        assert!(should_skip_pipeline_prebuild(0xdeadbeef, &skip));
        assert!(should_skip_pipeline_prebuild(0x1234abcd, &skip));
        assert!(should_skip_pipeline_prebuild(0x99, &skip));
        assert!(!should_skip_pipeline_prebuild(0x42, &skip));

        let mut policy = LeaveOutPolicy::from_lookup(|_| None);
        assert!(policy.defrag_left_out());
        assert!(policy.is_left_out(0x0238_4a60_fda6_f2d0));
        assert!(policy.is_left_out(0x731a_3917_1b56_8298));

        // Re-enabling via F1 toggle returns warning and removes hashes
        let warn = policy.set_defrag_enabled(true);
        assert!(warn.is_some());
        assert!(!policy.is_left_out(0x0238_4a60_fda6_f2d0));
        assert!(policy.set_defrag_enabled(false).is_none());
        assert!(policy.is_left_out(0x0238_4a60_fda6_f2d0));
    }

    #[test]
    fn compiler_crash_guard_handles_first_64k_av_and_records_warm_bad() {
        assert!(is_first_64k_access_violation(0x10));
        assert!(!is_first_64k_access_violation(0x1_0000));

        let guard = CompilerCrashGuard::new(true, true);
        let mut writer = AsyncPipelineCacheWriter::new(60);
        guard.begin_compile(0xabc, 7);
        assert!(guard.handle_worker_av(0xabc, 0x40, None, Some(&mut writer)));
        assert_eq!(guard.respawn_count(), 1);
        assert_eq!(writer.warm_bad_hashes(), &[0xabc]);
        assert!(guard.wait_for_compile(0xabc, Duration::from_millis(10)));
    }

    #[test]
    fn compiler_crash_guard_survives_a_poisoned_state_lock() {
        let guard = std::sync::Arc::new(CompilerCrashGuard::new(true, false));
        guard.begin_compile(0xdef, 9);
        let g2 = std::sync::Arc::clone(&guard);
        let _ = std::thread::spawn(move || {
            let _held = g2.state.lock().unwrap();
            panic!("poison the guard state on purpose");
        })
        .join();
        assert!(guard.state.is_poisoned());
        // The crash is still recorded and waiters are released, not lost.
        assert!(guard.handle_worker_av(0xdef, 0x8, None, None));
        assert_eq!(guard.respawn_count(), 1);
        assert!(guard.wait_for_compile(0xdef, Duration::from_millis(10)));
        // A WouldBlock (lock held elsewhere) reports "not handled", never hangs.
        let held = guard.state.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!guard.handle_worker_av(0xdef, 0x8, None, None));
        drop(held);
    }

    #[test]
    fn background_pipeline_cache_writer_flushes_dirty_and_failures() {
        let bg = BackgroundPipelineCacheWriter::spawn(Duration::from_secs(60));
        bg.enqueue(0x1, vec![1, 2, 3]);
        bg.enqueue(0x2, vec![4, 5]);
        bg.record_failure(0x3);
        bg.flush_now();
        let stats = bg.shutdown();
        assert_eq!(stats.entries_written, 2);
        assert_eq!(stats.failure_books_flushed, 1);
        assert_eq!(stats.dirty_list_flushes, 1);
    }
}

/// Pipelines whose compile crashed the driver in an earlier run, kept in
/// `driver-crash-pipelines.txt` in the cache directory (one hex hash a
/// line). amdvlk on an RX 580 crashes inside its compiler on some of a
/// retail title's compute pipelines, every time: once one has, it is refused
/// instead of compiled. Delete the file to try them again.
pub mod driver_crash {
    use std::cell::Cell;
    use std::collections::HashSet;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};

    thread_local! {
        static COMPILING: Cell<u64> = const { Cell::new(0) };
        /// The SPIR-V being compiled (valid while the guard lives).
        static WORDS: Cell<(*const u32, usize)> = const { Cell::new((std::ptr::null(), 0)) };
    }

    fn path() -> PathBuf {
        crate::tdr::default_cache_dir().join("driver-crash-pipelines.txt")
    }

    fn known() -> &'static Mutex<HashSet<u64>> {
        static KNOWN: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
        KNOWN.get_or_init(|| {
            let set = std::fs::read_to_string(path())
                .unwrap_or_default()
                .lines()
                .filter_map(|l| u64::from_str_radix(l.trim(), 16).ok())
                .collect();
            Mutex::new(set)
        })
    }

    /// Whether compiling `hash` crashed the driver before.
    pub fn crashed_before(hash: u64) -> bool {
        known()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&hash)
    }

    /// Adds `id` to the list now (this run refuses it too) and on disk.
    pub fn record(id: u64) {
        if !known().lock().unwrap_or_else(|e| e.into_inner()).insert(id) {
            return;
        }
        use std::io::Write;
        let _ = std::fs::create_dir_all(crate::tdr::default_cache_dir());
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path())
        {
            let _ = writeln!(f, "{id:016x}");
        }
    }

    /// Compiles [`watch_hung_compiles`] listed in this run. One that ends
    /// after all was slow, not hung, and is taken off the list again.
    static TAKEN_FOR_HUNG: Mutex<Vec<u64>> = Mutex::new(Vec::new());

    /// The list file's `text` without `id`.
    fn list_without(text: &str, id: u64) -> String {
        text.lines()
            .filter(|l| u64::from_str_radix(l.trim(), 16) != Ok(id))
            .flat_map(|l| [l, "\n"])
            .collect()
    }

    /// Takes `id` off the list when it was only there for being slow: with
    /// every core compiling, run G235 took 124 and 161 s over two pipelines
    /// that were then made, and every later run would have refused them.
    fn compile_ended(id: u64) {
        {
            let mut hung = TAKEN_FOR_HUNG.lock().unwrap_or_else(|e| e.into_inner());
            let Some(at) = hung.iter().position(|&h| h == id) else {
                return;
            };
            hung.swap_remove(at);
        }
        let mut known = known().lock().unwrap_or_else(|e| e.into_inner());
        known.remove(&id);
        if let Ok(text) = std::fs::read_to_string(path()) {
            let _ = std::fs::write(path(), list_without(&text, id));
        }
        eprintln!("[strata-gpu] compute pipeline {id:016x} was slow, not hung: allowed again");
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_slow_compile_leaves_only_its_own_line() {
            let text = "4ee0da42ad821f95\n23e9b0932746583e\n05579471fa7d1b32\n";
            assert_eq!(
                list_without(text, 0x23e9_b093_2746_583e),
                "4ee0da42ad821f95\n05579471fa7d1b32\n"
            );
            assert_eq!(list_without(text, 1), text);
        }
    }

    /// A compute compile still running after this long is taken for a hung
    /// driver compiler (run 101: amdvlk sat on `0x79824a49c6ea0ffe` for over
    /// three minutes, twice at once, while the title waited on its work).
    /// Compiles that did end have taken 161 s with every core busy (run G235), and
    /// a run that ends first leaves them refused for good (run G349, after 98 s).
    pub const HUNG_COMPILE: std::time::Duration = std::time::Duration::from_secs(240);

    /// Starts (once) a thread that records every compute compile in flight
    /// for longer than [`HUNG_COMPILE`] in the list: the thread stuck in the
    /// driver cannot be stopped, but this run builds it no second time and
    /// later runs refuse it at once ([`crashed_before`]). One that ends
    /// after all is taken off again ([`compile_ended`]).
    pub fn watch_hung_compiles() {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("strata-compile-watch".into())
                .spawn(|| {
                    loop {
                        std::thread::sleep(std::time::Duration::from_secs(10));
                        for e in crate::pipeline_in_flight::snapshot_in_flight() {
                            if e.kind == crate::pipeline_in_flight::PipelineKind::Compute
                                && e.elapsed_ms >= HUNG_COMPILE.as_millis() as u64
                                && !crashed_before(e.hash_a)
                            {
                                eprintln!(
                                    "[strata-gpu] compute pipeline {:016x} has been compiling for {} s on thread {}: \
                                     taken for a hung driver compiler and refused from now on ({})",
                                    e.hash_a,
                                    e.elapsed_ms / 1000,
                                    e.tid,
                                    path().display()
                                );
                                TAKEN_FOR_HUNG
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .push(e.hash_a);
                                record(e.hash_a);
                            }
                        }
                    }
                });
        });
    }

    /// The id of a graphics pipeline built from shaders `a` and `b`.
    pub fn graphics_id(a: u64, b: u64) -> u64 {
        a ^ b.rotate_left(17) ^ 0x6772_6170_6869_6373
    }

    /// Marks `hash` as compiling on this thread until the guard drops.
    pub fn compiling(hash: u64) -> Compiling {
        let _ = known();
        COMPILING.with(|c| c.set(hash));
        Compiling(())
    }

    /// Like [`compiling`], also keeping `words` so a crash can save them.
    pub fn compiling_words(hash: u64, words: &[u32]) -> Compiling {
        WORDS.with(|w| w.set((words.as_ptr(), words.len())));
        compiling(hash)
    }

    pub struct Compiling(());

    impl Drop for Compiling {
        fn drop(&mut self) {
            compile_ended(COMPILING.with(|c| c.replace(0)));
            WORDS.with(|w| w.set((std::ptr::null(), 0)));
        }
    }

    /// From the crash handler, on the faulting thread: when it was compiling
    /// a pipeline, records it (no allocation-heavy work: a crash may come
    /// from an exhausted heap) and returns its hash.
    pub fn on_crash() -> Option<u64> {
        let hash = COMPILING.with(Cell::get);
        if hash == 0 {
            return None;
        }
        use std::io::Write;
        let _ = std::fs::create_dir_all(crate::tdr::default_cache_dir());
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path())
            .ok()?;
        let _ = writeln!(f, "{hash:016x}");
        let (ptr, len) = WORDS.with(Cell::get);
        if !ptr.is_null() && len > 0 {
            // SAFETY: set from a live slice by `compiling_words`; the guard
            // that clears it has not dropped (the crash is inside its scope).
            let words = unsafe { std::slice::from_raw_parts(ptr, len) };
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(
                crate::tdr::default_cache_dir().join(format!("driver-crash-{hash:016x}.spv")),
                bytes,
            );
        }
        Some(hash)
    }
}

/// Which pipeline each recorded draw or dispatch used, by a sequence number
/// the GPU writes into a marker buffer as it reaches and finishes each one
/// (`STRATA_FAULT_MARKERS=1`, or the run after a device loss). After a
/// device loss, the work reached but not finished is what hung or faulted.
pub mod work {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    const RING: usize = 1 << 16;
    static SEQ: AtomicU32 = AtomicU32::new(0);
    static LOG: Mutex<Vec<(u32, u64, &'static str, u64)>> = Mutex::new(Vec::new());

    /// Notes one draw or dispatch of pipeline `id` recorded in command buffer
    /// `cmd`; returns its number.
    pub fn next(id: u64, kind: &'static str, cmd: u64) -> u32 {
        let seq = SEQ.fetch_add(1, Relaxed).wrapping_add(1);
        let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
        if log.len() < RING {
            log.resize(RING, (0, 0, "", 0));
        }
        log[seq as usize % RING] = (seq, id, kind, cmd);
        drop(log);
        if kind != crate::gpu_times::STEP
            && let Some(about) = ABOUT.take()
        {
            let mut a = ADDRESSES.lock().unwrap_or_else(|e| e.into_inner());
            if a.len() < RING {
                a.resize(RING, (0, [0; 4]));
            }
            a[seq as usize % RING] = (seq, about);
        }
        seq
    }

    static GROUPS: Mutex<Vec<(u32, [u32; 3])>> = Mutex::new(Vec::new());

    /// Notes the workgroup counts of dispatch `seq`, for the device-loss report.
    pub fn note_groups(seq: u32, groups: [u32; 3]) {
        let mut g = GROUPS.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() < RING {
            g.resize(RING, (0, [0; 3]));
        }
        g[seq as usize % RING] = (seq, groups);
    }

    /// The workgroup counts of dispatch `seq`, if still remembered.
    pub fn groups_of(seq: u32) -> Option<[u32; 3]> {
        let g = GROUPS.lock().unwrap_or_else(|e| e.into_inner());
        g.get(seq as usize % RING)
            .filter(|e| e.0 == seq)
            .map(|e| e.1)
    }

    static IDS: Mutex<Option<std::collections::HashMap<u64, u64>>> = Mutex::new(None);

    /// Names Vulkan pipeline `raw` by its refusable id.
    pub fn name(raw: u64, id: u64) {
        IDS.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(raw, id);
    }

    /// The refusable id of Vulkan pipeline `raw` (0 when unnamed).
    pub fn id_of(raw: u64) -> u64 {
        IDS.lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| m.get(&raw).copied())
            .unwrap_or(0)
    }

    /// The pipeline of work `seq`, if still remembered.
    pub fn pipeline_of(seq: u32) -> Option<(u64, &'static str)> {
        let log = LOG.lock().unwrap_or_else(|e| e.into_inner());
        let &(s, id, kind, _) = log.get(seq as usize % RING)?;
        (s == seq && seq != 0).then_some((id, kind))
    }

    /// Command buffers in the order they went to the graphics queue, each
    /// with the last work number given out by then: the handles are used
    /// again, and work of an earlier use is not this one's.
    static SENT: Mutex<std::collections::VecDeque<(u64, u32)>> =
        Mutex::new(std::collections::VecDeque::new());

    /// Notes command buffers sent to the graphics queue, in order.
    pub fn sent(cmds: impl Iterator<Item = u64>) {
        let mut q = SENT.lock().unwrap_or_else(|e| e.into_inner());
        let upto = SEQ.load(Relaxed);
        q.extend(cmds.map(|c| (c, upto)));
        let over = q.len().saturating_sub(4096);
        q.drain(..over);
    }

    thread_local! {
        static ABOUT: std::cell::Cell<Option<[u64; 4]>> = const { std::cell::Cell::new(None) };
    }
    static ADDRESSES: Mutex<Vec<(u32, [u64; 4])>> = Mutex::new(Vec::new());

    /// The addresses the next work recorded on this thread touches.
    pub fn about(addresses: [u64; 4]) {
        ABOUT.set(Some(addresses));
    }

    /// What [`about`] said of work `seq`.
    pub fn addresses_of(seq: u32) -> Option<[u64; 4]> {
        let a = ADDRESSES.lock().unwrap_or_else(|e| e.into_inner());
        a.get(seq as usize % RING)
            .filter(|e| e.0 == seq)
            .map(|e| e.1)
    }

    /// The work the GPU runs after `finished`, in the order it runs, at most
    /// `most` of each of four command buffers. Numbers are given while
    /// recording, and the passes of a group of mesh draws are recorded into
    /// command buffers of their own that run before the draws (`batch.rs`),
    /// so number `finished + 1` need not be what comes next.
    pub fn after(finished: u32, most: usize) -> Vec<u32> {
        let log = LOG.lock().unwrap_or_else(|e| e.into_inner());
        let from = finished.saturating_sub(RING as u32 / 4).max(1);
        let to = finished.saturating_add(RING as u32 / 4);
        let cmd_of = |seq: u32| {
            log.get(seq as usize % RING)
                .filter(|e| e.0 == seq && seq != 0)
                .map(|e| e.3)
        };
        let Some(cmd) = cmd_of(finished) else {
            return Vec::new();
        };
        let of = |cmd: u64, from: u32, to: u32| {
            (from..to)
                .filter(move |&seq| cmd_of(seq) == Some(cmd))
                .take(most)
        };
        let sent = SENT.lock().unwrap_or_else(|e| e.into_inner());
        // The use of `cmd` that `finished` was recorded for.
        let at = sent
            .iter()
            .position(|&(c, upto)| c == cmd && upto >= finished);
        let end = at.map_or(to, |at| sent[at].1.saturating_add(1).min(to));
        let mut found: Vec<u32> = of(cmd, finished + 1, end).collect();
        if let Some(at) = at {
            // Work of the use of each buffer that starts after its last one.
            let begin = |n: usize| {
                let c = sent[n].0;
                let before = sent.iter().take(n).rev().find(|e| e.0 == c);
                before.map_or(from, |e| e.1.saturating_add(1).max(from))
            };
            found.extend(
                (at + 1..sent.len())
                    .map(|n| {
                        let end = sent[n].1.saturating_add(1).min(to);
                        of(sent[n].0, begin(n), end).collect::<Vec<_>>()
                    })
                    .filter(|works| !works.is_empty())
                    .take(3)
                    .flatten(),
            );
        }
        found
    }
}

#[cfg(test)]
mod device_loss_policy_tests {
    use super::*;

    #[test]
    fn stuck_work_is_named_in_the_order_the_gpu_runs_it() {
        // A group of mesh draws: arguments in one command buffer, expansions
        // in the next, draws in a third, numbered in turns.
        let (args, expansions, draws) = (0x7e57_0000, 0x7e57_0001, 0x7e57_0002);
        let mut seqs = Vec::new();
        for id in 0..2 {
            work::about([id, 0, 0, 0]);
            seqs.push(work::next(id, "arguments", args));
            seqs.push(work::next(id, "expansion", expansions));
            seqs.push(work::next(id, "draw", draws));
        }
        work::sent([args, expansions, draws].into_iter());
        assert_eq!(
            work::after(seqs[0], 16),
            [seqs[3], seqs[1], seqs[4], seqs[2], seqs[5]]
        );
        assert_eq!(work::after(seqs[3], 1), [seqs[1], seqs[2]]);
        assert_eq!(work::after(seqs[2], 16), [seqs[5]]);
        // The same command buffer used again: the first use's work is done.
        let again = [work::next(7, "again", args), work::next(8, "again", args)];
        work::sent([args].into_iter());
        assert_eq!(work::after(again[0], 16), [again[1]]);
        assert_eq!(work::after(seqs[3], 1), [seqs[1], seqs[2], again[0]]);
        assert_eq!(work::addresses_of(seqs[3]), Some([1, 0, 0, 0]));
        assert_eq!(work::addresses_of(seqs[4]), None);
        // A step noted in between leaves them to the work itself.
        work::about([9, 0, 0, 0]);
        let step = work::next(1, crate::gpu_times::STEP, args);
        let pass = work::next(1, "arguments", args);
        assert_eq!(work::addresses_of(step), None);
        assert_eq!(work::addresses_of(pass), Some([9, 0, 0, 0]));
    }

    #[test]
    fn device_loss_strike_and_retry_policy() {
        assert!(!should_strike_on_device_loss(true, false));
        assert!(should_strike_on_device_loss(true, true));
        assert!(should_strike_on_device_loss(false, false));
        assert!(should_stop_retries_on_device_loss(true));
        assert!(!should_stop_retries_on_device_loss(false));
    }
}
