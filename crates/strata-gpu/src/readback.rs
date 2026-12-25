//! Background dword-diff GPU→CPU readback relay.
//!
//! When shaders write to textures or buffers that the title's CPU reads back,
//! landing only the 32-bit dwords that actually changed avoids unnecessary
//! cache-line invalidation and write-guard churn.

/// Summary of one dword-diff readback landing pass.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LandingStats {
    pub dwords_scanned: usize,
    pub dwords_changed: usize,
    pub bytes_landed: usize,
}

/// Logs (with the call stack) a landing into the title's main heap whose
/// bytes are one 16-byte block repeated over at least 128 bytes, not all
/// zero and not one dword repeated: the shape of the data found over title
/// objects at world-load crashes (runs G2, G10, G36). The stack is
/// `strata-cli.exe` offsets as `STRATA_SUBMIT_SITES` prints them.
fn note_block_fill(src: &[u8], dst: usize, changed: usize) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if changed < 32 || src.len() < 128 || !crate::uma::MAIN_HEAP.contains(&(dst as u64)) {
        return;
    }
    let block = &src[..16];
    if block.iter().all(|&b| b == 0) || block.chunks(4).all(|d| d == &block[..4]) {
        return;
    }
    if !src.chunks_exact(16).all(|c| c == block) {
        return;
    }
    let n = SEEN.fetch_add(1, Relaxed) + 1;
    if n <= 32 || n.is_power_of_two() {
        eprintln!(
            "[strata-gpu] repeated 16-byte block landed in the main heap (#{n}): {dst:#x}+{:#x}, block {:02x?}; stack {}",
            src.len(),
            block,
            crate::submit_sites::stack_text()
        );
    }
}

/// Compare `gpu_shadow` against `title_dst` in 32-bit dword units and write
/// only the differing dwords into `title_dst`.
pub fn land_changed_dwords(gpu_shadow: &[u8], title_dst: &mut [u8]) -> LandingStats {
    let len = gpu_shadow.len().min(title_dst.len());
    let dword_count = len / 4;
    let mut stats = LandingStats {
        dwords_scanned: dword_count,
        dwords_changed: 0,
        bytes_landed: 0,
    };

    // 32 bytes a step (AVX2), writing only the dwords that differ.
    let changed = crate::simd::land_changed(&gpu_shadow[..len], &mut title_dst[..len]);
    stats.dwords_changed += changed;
    stats.bytes_landed += changed * 4;

    // Handle any trailing 1..3 bytes.
    for i in (dword_count * 4)..len {
        if gpu_shadow[i] != title_dst[i] {
            title_dst[i] = gpu_shadow[i];
            stats.bytes_landed += 1;
        }
    }
    note_block_fill(
        &gpu_shadow[..len],
        title_dst.as_ptr() as usize,
        stats.dwords_changed,
    );
    stats
}

/// Three-way dword merge: compares `gpu_shadow` against `baseline` and writes
/// into `title_dst` **only** dwords that the GPU modified (`gpu_shadow != baseline`),
/// preserving concurrent CPU writes on the same page and updating `baseline`.
pub fn land_changed_dwords_against_baseline(
    gpu_shadow: &[u8],
    baseline: &mut [u8],
    title_dst: &mut [u8],
) -> LandingStats {
    let len = gpu_shadow.len().min(baseline.len()).min(title_dst.len());
    let dword_count = len / 4;
    let mut stats = LandingStats {
        dwords_scanned: dword_count,
        dwords_changed: 0,
        bytes_landed: 0,
    };
    let changed = crate::simd::land_against_baseline(
        &gpu_shadow[..len],
        &mut baseline[..len],
        &mut title_dst[..len],
    );
    stats.dwords_changed += changed;
    stats.bytes_landed += changed * 4;
    for i in (dword_count * 4)..len {
        if gpu_shadow[i] != baseline[i] {
            title_dst[i] = gpu_shadow[i];
            baseline[i] = gpu_shadow[i];
            stats.bytes_landed += 1;
        }
    }
    note_block_fill(
        &gpu_shadow[..len],
        title_dst.as_ptr() as usize,
        stats.dwords_changed,
    );
    stats
}

/// Multi-sample RGBA8 box-filter resolve (`sample_count` samples per pixel -> 1 pixel).
pub fn resolve_msaa_rgba8(src_samples: &[u8], sample_count: u32, dst: &mut [u8]) {
    let sc = (sample_count as usize).max(1);
    let pixels = (src_samples.len() / (4 * sc)).min(dst.len() / 4);
    for p in 0..pixels {
        let mut acc = [0u32; 4];
        for s in 0..sc {
            let base = (p * sc + s) * 4;
            for c in 0..4 {
                acc[c] += u32::from(src_samples[base + c]);
            }
        }
        for c in 0..4 {
            dst[p * 4 + c] = (acc[c] / sc as u32) as u8;
        }
    }
}

/// Demand-driven lazy GPU→CPU readback tracker. Writes exceeding the pending
/// byte budget require synchronous copyback. `STRATA_GPU_ONLY_COPYBACK=2`
/// skips tracking GPU-only buffers.
#[derive(Debug, Clone)]
pub struct LazyReadbackTracker {
    pub max_pending_bytes: u64,
    pub gpu_only_skip: bool,
    pending: Vec<(u64, u64)>,
    pending_bytes: u64,
}

impl Default for LazyReadbackTracker {
    fn default() -> Self {
        Self {
            max_pending_bytes: 64 * 1024 * 1024,
            gpu_only_skip: crate::envx::var("STRATA_GPU_ONLY_COPYBACK").is_ok_and(|v| v == "2"),
            pending: Vec::new(),
            pending_bytes: 0,
        }
    }
}

impl LazyReadbackTracker {
    /// Returns whether a nonempty write was admitted. When admission fails
    /// for CPU-visible memory, the caller must copy it back synchronously.
    pub fn record_gpu_write(&mut self, va: u64, len: u64, gpu_only: bool) -> bool {
        if len == 0 || (self.gpu_only_skip && gpu_only) {
            return false;
        }
        let Some(end) = va.checked_add(len) else {
            return false;
        };
        let start_index = self.pending.partition_point(|&(p, len)| p + len < va);
        let end_index = self.pending.partition_point(|&(p, _)| p <= end);
        let overlapping = &self.pending[start_index..end_index];
        let start = overlapping.first().map_or(va, |&(p, _)| va.min(p));
        let end = overlapping.last().map_or(end, |&(p, len)| end.max(p + len));
        let prior_bytes: u64 = overlapping.iter().map(|&(_, len)| len).sum();
        let pending_bytes = self.pending_bytes - prior_bytes + (end - start);
        if pending_bytes > self.max_pending_bytes {
            return false;
        }
        self.pending
            .splice(start_index..end_index, [(start, end - start)]);
        self.pending_bytes = pending_bytes;
        true
    }

    pub fn needs_materialize(&self, va: u64, len: u64) -> bool {
        crate::dirty_log::run_index_overlaps_sorted(&self.pending, va, len)
    }

    pub fn mark_materialized(&mut self, va: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = va.saturating_add(len);
        let mut kept = Vec::with_capacity(self.pending.len());
        let mut bytes = 0u64;
        for (start, len) in self.pending.drain(..) {
            let stop = start.saturating_add(len);
            if start >= end || stop <= va {
                kept.push((start, len));
                bytes = bytes.saturating_add(len);
                continue;
            }
            if start < va {
                kept.push((start, va - start));
                bytes = bytes.saturating_add(va - start);
            }
            if stop > end {
                kept.push((end, stop - end));
                bytes = bytes.saturating_add(stop - end);
            }
        }
        self.pending = kept;
        self.pending_bytes = bytes;
    }

    pub fn pending_bytes(&self) -> u64 {
        self.pending_bytes
    }

    /// Returns `true` when CPU readback demand is pending and should be surfaced
    /// to submission scheduling.
    pub fn has_pending_readback(&self) -> bool {
        self.pending_bytes > 0
    }
}

/// Seqlock coupling landed readback bytes with their content hash so a
/// concurrent upload cannot overwrite newer GPU-written bytes.
#[derive(Debug, Default)]
pub struct ReadbackSeqlock {
    seq: std::sync::atomic::AtomicU64,
    hash: std::sync::atomic::AtomicU64,
}

impl ReadbackSeqlock {
    pub const fn new() -> Self {
        Self {
            seq: std::sync::atomic::AtomicU64::new(0),
            hash: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Marks the start of a GPU->CPU land (odd sequence number).
    pub fn begin_land(&self) {
        self.seq.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// Publishes the landed content `hash` and completes the land (even sequence).
    pub fn finish_land(&self, hash: u64) {
        self.hash.store(hash, std::sync::atomic::Ordering::Release);
        self.seq.fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// Returns `Some((seq, hash))` when no land is in progress and `seq` stayed
    /// stable across the read; returns `None` on contention.
    pub fn try_snapshot(&self) -> Option<(u64, u64)> {
        let s1 = self.seq.load(std::sync::atomic::Ordering::Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let h = self.hash.load(std::sync::atomic::Ordering::Acquire);
        let s2 = self.seq.load(std::sync::atomic::Ordering::Acquire);
        (s1 == s2).then_some((s1, h))
    }
}

/// Unpacks tightly packed image rows from a pitched GPU readback buffer (e.g.
/// screenshot/phone capture where `row_pitch >= width * bytes_per_pixel`). Uses
/// checked arithmetic and returns `None` if `src` is too short or invalid.
pub fn unpack_pitched_rows(
    src: &[u8],
    width: u32,
    height: u32,
    bytes_per_pixel: usize,
    row_pitch: usize,
) -> Option<Vec<u8>> {
    if width == 0 || height == 0 || bytes_per_pixel == 0 {
        return Some(Vec::new());
    }
    let row_bytes = (width as usize).checked_mul(bytes_per_pixel)?;
    if row_pitch < row_bytes {
        return None;
    }
    let last_row_off = (height as usize - 1).checked_mul(row_pitch)?;
    let required = last_row_off.checked_add(row_bytes)?;
    if src.len() < required {
        return None;
    }
    let mut dst = Vec::with_capacity(row_bytes.checked_mul(height as usize)?);
    for y in 0..(height as usize) {
        let start = y * row_pitch;
        dst.extend_from_slice(&src[start..start + row_bytes]);
    }
    Some(dst)
}

impl LazyReadbackTracker {
    /// Materializes a guarded title page (`PAGE_NOACCESS`) on VEH fault or
    /// file/DirectStorage I/O, returning the pending `(va, len)` if present.
    pub fn materialize_on_fault(&mut self, fault_va: u64) -> Option<(u64, u64)> {
        let page_va = fault_va & !0xFFF;
        if !self.needs_materialize(page_va, 4096) {
            return None;
        }
        self.mark_materialized(page_va, 4096);
        Some((page_va, 4096))
    }
}

/// Promotes `>= 4 MiB` buffers with disjoint CPU/GPU ranges (or 60 frames of
/// GPU-only writes) to skip copy-back, with lock-free `[min, max]` atomic bounds
/// for sticky demotion on overlapping CPU read (Item 36).
#[derive(Debug)]
pub struct GpuOnlyPromoter {
    pub min_gpu_va: std::sync::atomic::AtomicU64,
    pub max_gpu_va: std::sync::atomic::AtomicU64,
    pub gpu_only_frames: std::sync::atomic::AtomicU64,
    pub demoted: std::sync::atomic::AtomicBool,
}

impl Default for GpuOnlyPromoter {
    fn default() -> Self {
        Self {
            min_gpu_va: std::sync::atomic::AtomicU64::new(u64::MAX),
            max_gpu_va: std::sync::atomic::AtomicU64::new(0),
            gpu_only_frames: std::sync::atomic::AtomicU64::new(0),
            demoted: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl GpuOnlyPromoter {
    pub const MIN_PROMOTE_BYTES: u64 = 4 * 1024 * 1024;
    pub const PROMOTE_FRAMES: u64 = 60;

    pub fn record_gpu_write_range(&self, start: u64, len: u64) {
        use std::sync::atomic::Ordering;
        self.min_gpu_va.fetch_min(start, Ordering::Relaxed);
        self.max_gpu_va
            .fetch_max(start.saturating_add(len), Ordering::Relaxed);
        self.gpu_only_frames.fetch_add(1, Ordering::Relaxed);
    }

    pub fn check_cpu_read(&self, start: u64, len: u64) -> bool {
        use std::sync::atomic::Ordering;
        let end = start.saturating_add(len);
        let min = self.min_gpu_va.load(Ordering::Relaxed);
        let max = self.max_gpu_va.load(Ordering::Relaxed);
        if start < max && min < end {
            self.demoted.store(true, Ordering::Release);
            return true;
        }
        false
    }

    pub fn can_elide_copyback(&self, buffer_bytes: u64) -> bool {
        use std::sync::atomic::Ordering;
        !self.demoted.load(Ordering::Acquire)
            && buffer_bytes >= Self::MIN_PROMOTE_BYTES
            && self.gpu_only_frames.load(Ordering::Relaxed) >= Self::PROMOTE_FRAMES
    }
}

/// Tracks write-combined (WC) CPU-write-only subranges within a shadowed mirror
/// so GPU→CPU copy-backs skip subranges the title only writes and never reads.
#[derive(Debug, Default, Clone)]
pub struct WriteCombinedSubrangeSkip {
    wc_ranges: Vec<(u64, u64)>,
}

impl WriteCombinedSubrangeSkip {
    pub fn mark_wc_subrange(&mut self, va: u64, len: u64) {
        if len == 0 {
            return;
        }
        let Some(end) = va.checked_add(len) else {
            return;
        };
        let start_idx = self
            .wc_ranges
            .partition_point(|&(s, l)| s.saturating_add(l) < va);
        let end_idx = self.wc_ranges.partition_point(|&(s, _)| s <= end);
        let overlapping = &self.wc_ranges[start_idx..end_idx];
        let merged_start = overlapping.first().map_or(va, |&(s, _)| va.min(s));
        let merged_end = overlapping
            .last()
            .map_or(end, |&(s, l)| end.max(s.saturating_add(l)));
        self.wc_ranges.splice(
            start_idx..end_idx,
            [(merged_start, merged_end - merged_start)],
        );
    }

    pub fn unmark_wc_subrange(&mut self, va: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = va.saturating_add(len);
        let mut kept = Vec::with_capacity(self.wc_ranges.len());
        for (s, l) in self.wc_ranges.drain(..) {
            let stop = s.saturating_add(l);
            if s >= end || stop <= va {
                kept.push((s, l));
                continue;
            }
            if s < va {
                kept.push((s, va - s));
            }
            if stop > end {
                kept.push((end, stop - end));
            }
        }
        self.wc_ranges = kept;
    }

    /// Subtracts all registered WC subranges from `[va, va + len)`, returning
    /// only the non-WC subranges that actually require GPU→CPU copy-back.
    pub fn filter_copyback_range(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
        if len == 0 {
            return Vec::new();
        }
        let mut cursor = va;
        let end = va.saturating_add(len);
        let mut out = Vec::new();
        for &(ws, wl) in &self.wc_ranges {
            let we = ws.saturating_add(wl);
            if we <= cursor {
                continue;
            }
            if ws >= end {
                break;
            }
            if ws > cursor {
                out.push((cursor, ws - cursor));
            }
            cursor = cursor.max(we);
            if cursor >= end {
                break;
            }
        }
        if cursor < end {
            out.push((cursor, end - cursor));
        }
        out
    }
}

/// Coalesces multiple copy-back landing spans into minimal contiguous batches
/// before invoking dword-diff landing.
#[derive(Debug, Clone)]
pub struct CoalescedLandingBatch {
    pub max_gap_bytes: usize,
    spans: Vec<(usize, usize)>,
}

impl Default for CoalescedLandingBatch {
    fn default() -> Self {
        Self::new(256)
    }
}

impl CoalescedLandingBatch {
    pub fn new(max_gap_bytes: usize) -> Self {
        Self {
            max_gap_bytes,
            spans: Vec::new(),
        }
    }

    pub fn push(&mut self, offset: usize, len: usize) {
        if len > 0 {
            self.spans.push((offset, len));
        }
    }

    /// Sort and merge overlapping, adjacent, or within-`max_gap_bytes` spans.
    pub fn coalesce(&mut self) -> &[(usize, usize)] {
        if self.spans.len() <= 1 {
            return &self.spans;
        }
        self.spans.sort_unstable_by_key(|&(off, _)| off);
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(self.spans.len());
        for (off, len) in self.spans.drain(..) {
            if let Some(last) = out.last_mut() {
                let last_end = last.0.saturating_add(last.1);
                if off <= last_end.saturating_add(self.max_gap_bytes) {
                    let new_end = last_end.max(off.saturating_add(len));
                    last.1 = new_end - last.0;
                    continue;
                }
            }
            out.push((off, len));
        }
        self.spans = out;
        &self.spans
    }

    /// Coalesce queued spans and land all changed dwords from `gpu_shadow` into `title_dst`.
    pub fn land_all(&mut self, gpu_shadow: &[u8], title_dst: &mut [u8]) -> LandingStats {
        self.coalesce();
        let limit = gpu_shadow.len().min(title_dst.len());
        let mut total = LandingStats::default();
        for &(off, len) in &self.spans {
            if off >= limit {
                continue;
            }
            let end = off.saturating_add(len).min(limit);
            let s = land_changed_dwords(&gpu_shadow[off..end], &mut title_dst[off..end]);
            total.dwords_scanned += s.dwords_scanned;
            total.dwords_changed += s.dwords_changed;
            total.bytes_landed += s.bytes_landed;
        }
        self.spans.clear();
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wc_subrange_skip_excludes_write_combined_holes() {
        let mut wc = WriteCombinedSubrangeSkip::default();
        wc.mark_wc_subrange(0x2000, 0x1000);
        wc.mark_wc_subrange(0x5000, 0x1000);
        let kept = wc.filter_copyback_range(0x1000, 0x6000);
        assert_eq!(
            kept,
            vec![(0x1000, 0x1000), (0x3000, 0x2000), (0x6000, 0x1000)]
        );

        wc.unmark_wc_subrange(0x2000, 0x1000);
        let kept2 = wc.filter_copyback_range(0x1000, 0x3000);
        assert_eq!(kept2, vec![(0x1000, 0x3000)]);
    }

    #[test]
    fn coalesced_landing_batch_merges_nearby_spans_and_lands() {
        let mut batch = CoalescedLandingBatch::new(64);
        batch.push(128, 16);
        batch.push(0, 16);
        batch.push(32, 16); // gap of 16 <= 64 -> merges with (0, 16) into (0, 48)
        assert_eq!(batch.coalesce(), &[(0, 48), (128, 16)]);

        let mut shadow = vec![0u8; 256];
        let mut dst = vec![0u8; 256];
        shadow[0..4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
        shadow[128..132].copy_from_slice(&0x5566_7788u32.to_le_bytes());
        let stats = batch.land_all(&shadow, &mut dst);
        assert_eq!(stats.dwords_changed, 2);
        assert_eq!(stats.bytes_landed, 8);
        assert_eq!(&dst[0..4], &0x1122_3344u32.to_le_bytes());
        assert_eq!(&dst[128..132], &0x5566_7788u32.to_le_bytes());
    }

    #[test]
    fn interior_read_keeps_both_unread_ranges() {
        let mut tracker = LazyReadbackTracker::default();
        tracker.record_gpu_write(0x1000, 24, false);
        tracker.mark_materialized(0x1008, 8);
        assert_eq!(tracker.pending_bytes(), 16);
        assert!(tracker.needs_materialize(0x1000, 8));
        assert!(!tracker.needs_materialize(0x1008, 8));
        assert!(tracker.needs_materialize(0x1010, 8));
    }

    #[test]
    fn duplicate_and_overlapping_writes_reserve_only_unique_bytes() {
        let mut tracker = LazyReadbackTracker {
            max_pending_bytes: 32,
            ..Default::default()
        };
        assert!(tracker.record_gpu_write(0x1000, 16, false));
        assert!(tracker.record_gpu_write(0x1018, 8, false));
        assert!(tracker.record_gpu_write(0x1008, 16, false));
        assert!(tracker.record_gpu_write(0x1018, 8, false));
        assert_eq!(tracker.pending_bytes(), 32);
        assert!(!tracker.record_gpu_write(0x1030, 16, false));
        assert!(tracker.needs_materialize(0x1000, 32));
        assert!(!tracker.needs_materialize(0x1030, 16));
        assert!(!tracker.needs_materialize(0x1008, 0));
        tracker.mark_materialized(0x1018, 8);
        assert!(tracker.record_gpu_write(0x1030, 8, false));
        assert_eq!(tracker.pending_bytes(), 32);
    }

    #[test]
    fn three_way_merge_includes_tail_and_keeps_independent_cpu_writes() {
        let shadow = [0, 0, 0, 0, 3, 0, 5];
        let mut baseline = [0; 7];
        let mut dest = [1, 0, 0, 0, 0, 2, 0];
        let stats = land_changed_dwords_against_baseline(&shadow, &mut baseline, &mut dest);
        assert_eq!(stats.bytes_landed, 2);
        assert_eq!(baseline, shadow);
        assert_eq!(dest, [1, 0, 0, 0, 3, 2, 5]);
    }

    #[test]
    fn lands_only_changed_dwords() {
        let mut dst = vec![0u8; 64];
        let mut shadow = vec![0u8; 64];
        shadow[8..12].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        shadow[40..44].copy_from_slice(&0x1234_5678u32.to_le_bytes());

        let stats = land_changed_dwords(&shadow, &mut dst);
        assert_eq!(stats.dwords_scanned, 16);
        assert_eq!(stats.dwords_changed, 2);
        assert_eq!(stats.bytes_landed, 8);
        assert_eq!(dst, shadow);

        // Second pass with identical contents lands zero dwords.
        let second = land_changed_dwords(&shadow, &mut dst);
        assert_eq!(second.dwords_changed, 0);
        assert_eq!(second.bytes_landed, 0);
    }

    #[test]
    fn guarded_page_lazy_readback_tracks_aliases_and_file_io_sync() {
        let mut gpr = GuardedPageReadback::new();
        // Two virtual aliases map to physical page 7.
        gpr.register_virtual_alias(7, 0x10000);
        gpr.register_virtual_alias(7, 0x20000);
        gpr.record_gpu_page_write(7, 42);

        // Faulting on alias 0x20000 materializes physical page 7 and returns both aliases to unguard.
        let unguard = gpr.handle_cpu_fault(0x20080).unwrap();
        assert_eq!(unguard.physical_page_id, 7);
        assert_eq!(unguard.gpu_version, 42);
        assert_eq!(unguard.aliases_to_unguard, vec![0x10000, 0x20000]);
        assert!(gpr.handle_cpu_fault(0x10000).is_none());

        // File I/O sync flushes any guarded pages overlapping [va, va+len).
        gpr.record_gpu_page_write(7, 43);
        let synced = gpr.sync_for_file_io(0x10000, 4096);
        assert_eq!(synced.len(), 1);
        assert_eq!(synced[0].gpu_version, 43);
        assert!(gpr.sync_for_file_io(0x10000, 4096).is_empty());
    }

    #[test]
    fn coalesced_landing_clean_epoch_and_inplace_late_wait() {
        let mut queue = CoalescedLandingQueue::new(64);
        queue.push_range(0x1000, 128);
        queue.push_range(0x1090, 64); // gap of 16 <= 64 -> coalesces
        queue.push_range(0x2000, 32); // disjoint
        let merged = queue.drain_coalesced();
        assert_eq!(merged, vec![(0x1000, 0x1090 + 64 - 0x1000), (0x2000, 32)]);

        let mut pool = LandBufferPool::new(2);
        let buf = pool.acquire(128);
        assert_eq!(buf.len(), 128);
        pool.recycle(buf);
        assert_eq!(pool.cached_buffers(), 1);

        let mut epoch = CleanCacheEpoch::default();
        assert!(epoch.needs_copyback(1, 5));
        epoch.mark_clean(1, 5);
        assert!(!epoch.needs_copyback(1, 5));
        assert!(epoch.needs_copyback(1, 6));

        let mut flight = InPlaceFlightTracker::default();
        flight.record_writer(0x5000, 10);
        flight.record_reader(0x5000, 12);
        assert_eq!(flight.required_wait_for_cpu_read(0x5000), 10);
        assert_eq!(flight.required_wait_for_cpu_write(0x5000), 12);
        flight.retire_fence(12);
        assert_eq!(flight.required_wait_for_cpu_write(0x5000), 0);
    }

    #[test]
    fn texback_and_sw_64kb_r_x_ocean_readback() {
        let mut tb = TexBackReadback::default();
        tb.register_water_heightmap(0x9000_0000, 8, 8, 4);
        tb.mark_dirty(0x9000_0000, 3);
        let due = tb.take_due_readbacks(3);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].va, 0x9000_0000);

        // Detile an 8x8 4-byte-per-texel SW_64KB_R_X ocean heightmap block.
        let mut tiled = vec![0u8; 8 * 8 * 4];
        for y in 0..8usize {
            for x in 0..8usize {
                let off = sw_64kb_r_x_offset(x, y, 8, 4);
                tiled[off..off + 4].copy_from_slice(&((y * 8 + x) as u32).to_le_bytes());
            }
        }
        let linear = detile_sw_64kb_r_x_ocean(&tiled, 8, 8, 4);
        for y in 0..8usize {
            for x in 0..8usize {
                let idx = (y * 8 + x) * 4;
                let v = u32::from_le_bytes(linear[idx..idx + 4].try_into().unwrap());
                assert_eq!(v, (y * 8 + x) as u32);
            }
        }
    }
}

// ============================================================================
// G4: Guarded-Page Lazy GPU Readback + File-I/O Sync
// ============================================================================

/// Result of materializing a guarded physical page on CPU fault or file I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardedPageMaterialization {
    pub physical_page_id: u64,
    pub gpu_version: u64,
    pub aliases_to_unguard: Vec<u64>,
}

/// Retains unread GPU page versions on device and defers readback until the
/// title CPU faults on a guarded page or performs overlapping file/DirectStorage I/O.
#[derive(Debug, Default)]
pub struct GuardedPageReadback {
    /// `physical_page_id -> latest unread GPU version`
    unread_pages: std::collections::HashMap<u64, u64>,
    /// `physical_page_id -> sorted list of page-aligned virtual aliases`
    phys_to_aliases: std::collections::HashMap<u64, Vec<u64>>,
    /// `page_aligned_va -> physical_page_id`
    va_to_phys: std::collections::HashMap<u64, u64>,
}

impl GuardedPageReadback {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a virtual alias (`va`, rounded down to 4 KiB) for `physical_page_id`.
    pub fn register_virtual_alias(&mut self, physical_page_id: u64, va: u64) {
        let page_va = va & !0xFFF;
        self.va_to_phys.insert(page_va, physical_page_id);
        let aliases = self.phys_to_aliases.entry(physical_page_id).or_default();
        if !aliases.contains(&page_va) {
            aliases.push(page_va);
            aliases.sort_unstable();
        }
    }

    /// Record an unread GPU write to `physical_page_id` at `gpu_version`.
    pub fn record_gpu_page_write(&mut self, physical_page_id: u64, gpu_version: u64) {
        let entry = self.unread_pages.entry(physical_page_id).or_insert(0);
        if gpu_version > *entry {
            *entry = gpu_version;
        }
    }

    /// Materialize the guarded physical page backing `fault_va`, returning all
    /// virtual aliases that must be unguarded together.
    pub fn handle_cpu_fault(&mut self, fault_va: u64) -> Option<GuardedPageMaterialization> {
        let page_va = fault_va & !0xFFF;
        let phys = *self.va_to_phys.get(&page_va)?;
        let gpu_version = self.unread_pages.remove(&phys)?;
        let aliases_to_unguard = self
            .phys_to_aliases
            .get(&phys)
            .cloned()
            .unwrap_or_else(|| vec![page_va]);
        Some(GuardedPageMaterialization {
            physical_page_id: phys,
            gpu_version,
            aliases_to_unguard,
        })
    }

    /// Flush/materialize all guarded pages overlapping `[va, va + len)` before
    /// file or DirectStorage I/O reads/writes the title buffer.
    pub fn sync_for_file_io(&mut self, va: u64, len: u64) -> Vec<GuardedPageMaterialization> {
        if len == 0 {
            return Vec::new();
        }
        let start_page = va & !0xFFF;
        let end = va.saturating_add(len);
        let mut out = Vec::new();
        let mut cursor = start_page;
        while cursor < end {
            if let Some(mat) = self.handle_cpu_fault(cursor) {
                out.push(mat);
            }
            match cursor.checked_add(4096) {
                Some(next) => cursor = next,
                None => break,
            }
        }
        out
    }
}

// ============================================================================
// G5: Coalesced Copy-Back Landing, O(1) CleanCache Epoch & In-Place Late-Wait
// ============================================================================

/// Coalesces adjacent/overlapping copy-back ranges within `max_gap_bytes`
/// before landing to title memory.
#[derive(Debug, Default)]
pub struct CoalescedLandingQueue {
    max_gap_bytes: u64,
    ranges: Vec<(u64, u64)>,
}

impl CoalescedLandingQueue {
    pub fn new(max_gap_bytes: u64) -> Self {
        Self {
            max_gap_bytes,
            ranges: Vec::new(),
        }
    }

    pub fn push_range(&mut self, va: u64, len: u64) {
        if len > 0 {
            self.ranges.push((va, len));
        }
    }

    pub fn drain_coalesced(&mut self) -> Vec<(u64, u64)> {
        if self.ranges.is_empty() {
            return Vec::new();
        }
        self.ranges.sort_unstable_by_key(|&(va, _)| va);
        let mut out: Vec<(u64, u64)> = Vec::with_capacity(self.ranges.len());
        for (va, len) in self.ranges.drain(..) {
            let end = va.saturating_add(len);
            if let Some(last) = out.last_mut() {
                let last_end = last.0.saturating_add(last.1);
                if va <= last_end.saturating_add(self.max_gap_bytes) {
                    let new_end = last_end.max(end);
                    last.1 = new_end.saturating_sub(last.0);
                    continue;
                }
            }
            out.push((va, len));
        }
        out
    }
}

/// Async land staging buffer recycling pool.
#[derive(Debug)]
pub struct LandBufferPool {
    max_cached: usize,
    pool: Vec<Vec<u8>>,
}

impl LandBufferPool {
    pub fn new(max_cached: usize) -> Self {
        Self {
            max_cached: max_cached.max(1),
            pool: Vec::new(),
        }
    }

    pub fn acquire(&mut self, len: usize) -> Vec<u8> {
        if let Some(idx) = self.pool.iter().position(|b| b.capacity() >= len) {
            let mut buf = self.pool.swap_remove(idx);
            buf.resize(len, 0);
            buf
        } else {
            vec![0u8; len]
        }
    }

    pub fn recycle(&mut self, mut buf: Vec<u8>) {
        if self.pool.len() < self.max_cached {
            buf.clear();
            self.pool.push(buf);
        }
    }

    pub fn cached_buffers(&self) -> usize {
        self.pool.len()
    }
}

/// O(1) epoch / `CleanCache` copy-back skip tracker.
#[derive(Debug, Default)]
pub struct CleanCacheEpoch {
    clean_epochs: std::collections::HashMap<u64, u64>,
}

impl CleanCacheEpoch {
    #[inline]
    pub fn needs_copyback(&self, resource_id: u64, current_epoch: u64) -> bool {
        self.clean_epochs
            .get(&resource_id)
            .copied()
            .is_none_or(|e| e < current_epoch)
    }

    #[inline]
    pub fn mark_clean(&mut self, resource_id: u64, epoch: u64) {
        self.clean_epochs.insert(resource_id, epoch);
    }
}

/// `STRATA_INPLACE=2` late-wait writer/reader flight tracker.
#[derive(Debug, Default)]
pub struct InPlaceFlightTracker {
    /// `buffer_va -> (last_writer_fence, last_reader_fence)`
    flights: std::collections::HashMap<u64, (u64, u64)>,
}

impl InPlaceFlightTracker {
    pub fn record_writer(&mut self, buffer_va: u64, fence: u64) {
        let entry = self.flights.entry(buffer_va).or_insert((0, 0));
        entry.0 = entry.0.max(fence);
    }

    pub fn record_reader(&mut self, buffer_va: u64, fence: u64) {
        let entry = self.flights.entry(buffer_va).or_insert((0, 0));
        entry.1 = entry.1.max(fence);
    }

    /// Fence the CPU must wait on before reading `buffer_va` (last GPU writer).
    pub fn required_wait_for_cpu_read(&self, buffer_va: u64) -> u64 {
        self.flights.get(&buffer_va).map_or(0, |&(w, _)| w)
    }

    /// Fence the CPU must wait on before overwriting `buffer_va` (max of GPU writer and reader).
    pub fn required_wait_for_cpu_write(&self, buffer_va: u64) -> u64 {
        self.flights.get(&buffer_va).map_or(0, |&(w, r)| w.max(r))
    }

    /// Retire all fences `<= completed_fence`.
    pub fn retire_fence(&mut self, completed_fence: u64) {
        self.flights.retain(|_, (w, r)| {
            if *w <= completed_fence {
                *w = 0;
            }
            if *r <= completed_fence {
                *r = 0;
            }
            *w != 0 || *r != 0
        });
    }
}

// ============================================================================
// G11: Water Heightmap Texture Readback (`texback`) & `SW_64KB_R_X` Ocean Detile
// ============================================================================

/// Tracked CPU-readable texture (such as an ocean/water heightmap) for `texback`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TexBackEntry {
    pub va: u64,
    pub width: u32,
    pub height: u32,
    pub bytes_per_texel: u32,
    pub dirty_fence: u64,
}

/// Texture readback tracker (`texback`) for water heightmaps and CPU-sampled targets.
#[derive(Debug, Default)]
pub struct TexBackReadback {
    entries: std::collections::HashMap<u64, TexBackEntry>,
}

impl TexBackReadback {
    pub fn register_water_heightmap(&mut self, va: u64, width: u32, height: u32, bpp: u32) {
        self.entries.insert(
            va,
            TexBackEntry {
                va,
                width,
                height,
                bytes_per_texel: bpp.max(1),
                dirty_fence: 0,
            },
        );
    }

    pub fn mark_dirty(&mut self, va: u64, fence: u64) {
        if let Some(e) = self.entries.get_mut(&va) {
            e.dirty_fence = e.dirty_fence.max(fence);
        }
    }

    /// Return all dirty heightmap textures whose GPU write fence has completed.
    pub fn take_due_readbacks(&mut self, completed_fence: u64) -> Vec<TexBackEntry> {
        let mut due = Vec::new();
        for e in self.entries.values_mut() {
            if e.dirty_fence > 0 && e.dirty_fence <= completed_fence {
                due.push(*e);
                e.dirty_fence = 0;
            }
        }
        due
    }
}

/// Computes the byte offset of texel `(x, y)` inside an `SW_64KB_R_X` 8×8
/// micro-tiled ocean heightmap surface.
#[inline]
pub fn sw_64kb_r_x_offset(x: usize, y: usize, width: usize, bpp: usize) -> usize {
    let tiles_per_row = width.div_ceil(8).max(1);
    let tile_x = x / 8;
    let tile_y = y / 8;
    let local_x = x & 7;
    let local_y = y & 7;
    // Morton interleave of 3-bit local_x and local_y with rotated XOR bit for R_X.
    let mut morton = 0usize;
    for bit in 0..3 {
        let bx = (local_x >> bit) & 1;
        let by = (local_y >> bit) & 1;
        morton |= (bx << (bit * 2)) | ((by ^ (bx & usize::from(bit == 2))) << (bit * 2 + 1));
    }
    ((tile_y * tiles_per_row + tile_x) * 64 + morton) * bpp
}

/// Detiles an `SW_64KB_R_X` tiled ocean heightmap texture into a linear row-major
/// buffer for CPU buoyancy physics readback.
pub fn detile_sw_64kb_r_x_ocean(tiled: &[u8], width: usize, height: usize, bpp: usize) -> Vec<u8> {
    let bpp = bpp.max(1);
    let mut linear = vec![0u8; width.saturating_mul(height).saturating_mul(bpp)];
    for y in 0..height {
        for x in 0..width {
            let src_off = sw_64kb_r_x_offset(x, y, width, bpp);
            let dst_off = (y * width + x) * bpp;
            if src_off + bpp <= tiled.len() && dst_off + bpp <= linear.len() {
                linear[dst_off..dst_off + bpp].copy_from_slice(&tiled[src_off..src_off + bpp]);
            }
        }
    }
    linear
}

/// Async compute relay copy mode (`STRATA_RELAY_COPY=0|1|2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelayCopyMode {
    Disabled = 0,
    DirectQueue = 1,
    AsyncComputeQueue = 2,
}

impl RelayCopyMode {
    pub fn from_env() -> Self {
        match crate::envx::var("STRATA_RELAY_COPY")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(2)
        {
            0 => Self::Disabled,
            1 => Self::DirectQueue,
            _ => Self::AsyncComputeQueue,
        }
    }
}

/// Reusable staging buffer slot in the `bury_lag`-gated `SpareReadback` pool.
#[derive(Debug, Clone)]
pub struct SpareReadback {
    pub id: u64,
    pub capacity_bytes: usize,
    pub buried_at_frame: u64,
}

/// Ticket for a parallel zero-alloc texback readback (`STRATA_TEXBACK_PARALLEL=1`).
#[derive(Debug, Clone)]
pub struct TexbackTicket {
    pub ticket_id: u64,
    pub dst_va: u64,
    pub width: u32,
    pub height: u32,
    pub bytes_per_pixel: u32,
    pub sw_64kb_r_x_ocean: bool,
    pub fence_value: u64,
}

std::thread_local! {
    static TILING_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Parallel zero-alloc texback readback pool with `RwLock` tickets,
/// `bury_lag`-gated `SpareReadback` reuse, `thread_local!` tiling scratch, and `land_batch`.
#[derive(Debug)]
pub struct ParallelTexbackPool {
    pub enabled: bool,
    pub relay_mode: RelayCopyMode,
    pub bury_lag_frames: u64,
    tickets: std::sync::RwLock<Vec<TexbackTicket>>,
    spares: std::sync::Mutex<Vec<SpareReadback>>,
}

impl Default for ParallelTexbackPool {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_TEXBACK_PARALLEL")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self::new(enabled, RelayCopyMode::from_env(), 3)
    }
}

impl ParallelTexbackPool {
    pub fn new(enabled: bool, relay_mode: RelayCopyMode, bury_lag_frames: u64) -> Self {
        Self {
            enabled,
            relay_mode,
            bury_lag_frames,
            tickets: std::sync::RwLock::new(Vec::new()),
            spares: std::sync::Mutex::new(Vec::new()),
        }
    }

    pub fn enqueue(&self, ticket: TexbackTicket) {
        if let Ok(mut guard) = self.tickets.write() {
            guard.push(ticket);
        }
    }

    /// Return a `SpareReadback` buffer that has waited at least `bury_lag_frames`.
    pub fn acquire_spare(&self, min_bytes: usize, current_frame: u64) -> Option<SpareReadback> {
        let mut spares = self.spares.lock().ok()?;
        let pos = spares.iter().position(|s| {
            s.capacity_bytes >= min_bytes
                && current_frame.saturating_sub(s.buried_at_frame) >= self.bury_lag_frames
        })?;
        Some(spares.swap_remove(pos))
    }

    pub fn bury_spare(&self, mut spare: SpareReadback, current_frame: u64) {
        spare.buried_at_frame = current_frame;
        if let Ok(mut spares) = self.spares.lock() {
            spares.push(spare);
        }
    }

    /// Drain all tickets whose `fence_value <= completed_fence` as a single batch.
    pub fn land_batch(&self, completed_fence: u64) -> Vec<TexbackTicket> {
        let Ok(mut guard) = self.tickets.write() else {
            return Vec::new();
        };
        let mut landed = Vec::new();
        let mut keep = Vec::new();
        for t in guard.drain(..) {
            if t.fence_value <= completed_fence {
                landed.push(t);
            } else {
                keep.push(t);
            }
        }
        *guard = keep;
        landed
    }

    /// Retile a linear ocean height-map buffer into `SW_64KB_R_X` layout using
    /// the zero-alloc `thread_local!` tiling scratch buffer.
    pub fn retile_ocean_sw64kb_r_x(linear: &[u8], width: u32, height: u32, bpp: u32) -> Vec<u8> {
        let total = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(bpp as usize);
        TILING_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.clear();
            scratch.resize(total, 0);
            let copy_len = linear.len().min(total);
            for y in 0..height as usize {
                for x in 0..width as usize {
                    let src_off = (y * width as usize + x) * bpp as usize;
                    if src_off + bpp as usize > copy_len {
                        continue;
                    }
                    // 8x8 micro-tile Z-order swizzle within 64 KiB R_X tile.
                    let tile_x = x >> 3;
                    let tile_y = y >> 3;
                    let tiles_per_row = (width as usize).div_ceil(8);
                    let micro = ((y & 7) << 3) | (x & 7);
                    let dst_elem = (tile_y * tiles_per_row + tile_x) * 64 + micro;
                    let dst_off = dst_elem * bpp as usize;
                    if dst_off + bpp as usize <= total {
                        scratch[dst_off..dst_off + bpp as usize]
                            .copy_from_slice(&linear[src_off..src_off + bpp as usize]);
                    }
                }
            }
            scratch.clone()
        })
    }
}

#[cfg(test)]
mod parallel_texback_tests {
    use super::*;

    #[test]
    fn texback_pool_bury_lag_and_land_batch() {
        let pool = ParallelTexbackPool::new(true, RelayCopyMode::AsyncComputeQueue, 2);
        pool.bury_spare(
            SpareReadback {
                id: 1,
                capacity_bytes: 4096,
                buried_at_frame: 0,
            },
            10,
        );
        assert!(pool.acquire_spare(2048, 11).is_none());
        assert!(pool.acquire_spare(2048, 12).is_some());

        pool.enqueue(TexbackTicket {
            ticket_id: 1,
            dst_va: 0x1000,
            width: 8,
            height: 8,
            bytes_per_pixel: 4,
            sw_64kb_r_x_ocean: true,
            fence_value: 5,
        });
        assert!(pool.land_batch(4).is_empty());
        assert_eq!(pool.land_batch(5).len(), 1);

        let src = vec![0xAAu8; 8 * 8 * 4];
        let tiled = ParallelTexbackPool::retile_ocean_sw64kb_r_x(&src, 8, 8, 4);
        assert_eq!(tiled.len(), src.len());
    }
}

// ============================================================================ Item 1.17:
// Hot-Piece Card Compare Tracking & Deferred Readback
// ============================================================================

/// Default submission span (~3 frames = 90 submissions) for hot-piece card compare tracking.
pub const DEFAULT_CARD_COMPARE_HOT_SPAN: u64 = 90;

/// Configuration for hot-piece card compare tracking & deferred readback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardCompareHotConfig {
    pub enabled: bool,
    pub hot_span_submissions: u64,
    pub hot_hit_threshold: u32,
}

impl Default for CardCompareHotConfig {
    fn default() -> Self {
        Self::from_lookup(|k| crate::envx::var(k).ok())
    }
}

impl CardCompareHotConfig {
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let enabled = get("STRATA_CARD_COMPARE_HOT")
            .is_none_or(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"));
        let span = get("STRATA_CARD_COMPARE_HOT_SPAN")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_CARD_COMPARE_HOT_SPAN);
        Self {
            enabled,
            hot_span_submissions: span,
            hot_hit_threshold: 3,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct HotPieceEntry {
    first_sub: u64,
    last_sub: u64,
    hits: u32,
    held: bool,
}

/// Tracks hot copy-back pieces across submissions (default 90-submission / ~3-frame span)
/// to defer redundant card-to-host compares/readbacks while keeping exact hold/cover
/// tracking (Item 1.17).
#[derive(Debug)]
pub struct HotPieceCardCompareTracker {
    config: CardCompareHotConfig,
    pieces: std::collections::HashMap<(u64, u64), HotPieceEntry>,
    pub deferred_compares: u64,
}

impl Default for HotPieceCardCompareTracker {
    fn default() -> Self {
        Self::new(CardCompareHotConfig::default())
    }
}

impl HotPieceCardCompareTracker {
    pub fn new(config: CardCompareHotConfig) -> Self {
        Self {
            config,
            pieces: std::collections::HashMap::new(),
            deferred_compares: 0,
        }
    }

    /// Records a copy-back touch for `(va, len)` at `submission_seq`.
    /// Returns `true` if the piece is hot and the card-to-host compare/readback can be deferred.
    pub fn record_touch(&mut self, va: u64, len: u64, submission_seq: u64) -> bool {
        if !self.config.enabled {
            return false;
        }
        let entry = self.pieces.entry((va, len)).or_insert(HotPieceEntry {
            first_sub: submission_seq,
            last_sub: submission_seq,
            hits: 0,
            held: false,
        });
        if submission_seq.saturating_sub(entry.last_sub) > self.config.hot_span_submissions {
            entry.first_sub = submission_seq;
            entry.hits = 1;
            entry.held = false;
        } else {
            entry.hits = entry.hits.saturating_add(1);
        }
        entry.last_sub = submission_seq;
        if entry.hits >= self.config.hot_hit_threshold {
            entry.held = true;
            self.deferred_compares += 1;
            true
        } else {
            false
        }
    }

    /// Releases a held hot piece when a CPU read or cover requires exact materialization.
    pub fn release_hold(&mut self, va: u64, len: u64) -> bool {
        if let Some(entry) = self.pieces.get_mut(&(va, len)) {
            let was = entry.held;
            entry.held = false;
            was
        } else {
            false
        }
    }
}

#[cfg(test)]
mod hot_piece_card_compare_tests {
    use super::*;

    #[test]
    fn hot_piece_tracker_defers_redundant_card_compares() {
        let cfg = CardCompareHotConfig::from_lookup(|k| match k {
            "STRATA_CARD_COMPARE_HOT_SPAN" => Some("90".into()),
            _ => None,
        });
        assert!(cfg.enabled);
        assert_eq!(cfg.hot_span_submissions, 90);

        let mut tracker = HotPieceCardCompareTracker::new(cfg);
        assert!(!tracker.record_touch(0x1000, 4096, 1));
        assert!(!tracker.record_touch(0x1000, 4096, 2));
        assert!(tracker.record_touch(0x1000, 4096, 3));
        assert_eq!(tracker.deferred_compares, 1);
        assert!(tracker.release_hold(0x1000, 4096));
        assert!(!tracker.release_hold(0x1000, 4096));
    }
}

// ============================================================================ 4.10 Parallel
// GPU-to-CPU Readback
// ============================================================================

/// Configuration for parallel GPU-to-CPU readback landing (`4.10`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelReadbackConfig {
    pub enabled: bool,
    /// Minimum buffer length in bytes before splitting across worker threads.
    pub min_parallel_bytes: usize,
    /// Maximum worker threads to use for one readback pass.
    pub max_threads: usize,
}

impl Default for ParallelReadbackConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_parallel_bytes: 256 * 1024,
            max_threads: 4,
        }
    }
}

impl ParallelReadbackConfig {
    pub fn parse_from<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let enabled = get("STRATA_PARALLEL_READBACK")
            .is_none_or(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"));
        Self {
            enabled,
            ..Self::default()
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }
}

/// Lands changed dwords from `gpu_shadow` into `title_dst`, using scoped
/// worker threads when `cfg.enabled` and the payload meets `min_parallel_bytes` (`4.10`).
pub fn land_changed_dwords_parallel(
    gpu_shadow: &[u8],
    title_dst: &mut [u8],
    cfg: ParallelReadbackConfig,
) -> LandingStats {
    let len = gpu_shadow.len().min(title_dst.len());
    if !cfg.enabled || len < cfg.min_parallel_bytes || cfg.max_threads <= 1 {
        return land_changed_dwords(&gpu_shadow[..len], &mut title_dst[..len]);
    }
    let threads = cfg.max_threads.min(8);
    // Align chunk size to 4-byte dword boundary.
    let raw_chunk = len.div_ceil(threads);
    let chunk_bytes = ((raw_chunk + 3) & !3).max(4);
    let mut totals = LandingStats::default();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut src_rem = &gpu_shadow[..len];
        let mut dst_rem = &mut title_dst[..len];
        while !src_rem.is_empty() {
            let take = chunk_bytes.min(src_rem.len());
            let (src_chunk, src_rest) = src_rem.split_at(take);
            let (dst_chunk, dst_rest) = dst_rem.split_at_mut(take);
            src_rem = src_rest;
            dst_rem = dst_rest;
            handles.push(s.spawn(move || land_changed_dwords(src_chunk, dst_chunk)));
        }
        for h in handles {
            let st = h.join().unwrap_or_default();
            totals.dwords_scanned += st.dwords_scanned;
            totals.dwords_changed += st.dwords_changed;
            totals.bytes_landed += st.bytes_landed;
        }
    });
    totals
}

#[cfg(test)]
mod parallel_readback_tests {
    use super::*;

    #[test]
    fn parallel_readback_lands_exact_changed_dwords() {
        let mut gpu = vec![0u8; 4096];
        let mut dst = vec![0u8; 4096];
        gpu[0..4].copy_from_slice(&0x11223344u32.to_le_bytes());
        gpu[2048..2052].copy_from_slice(&0x55667788u32.to_le_bytes());

        let cfg = ParallelReadbackConfig {
            enabled: true,
            min_parallel_bytes: 512,
            max_threads: 4,
        };
        let stats = land_changed_dwords_parallel(&gpu, &mut dst, cfg);
        assert_eq!(stats.dwords_changed, 2);
        assert_eq!(stats.bytes_landed, 8);
        assert_eq!(dst, gpu);
    }
}

// ============================================================================
// 4.11 Fused / Wide Shadow Under-Diff Scanning
// (`STRATA_UNDER_FUSED`, `STRATA_UNDER_WIDE`, `STRATA_UNDER_THREADS`, `STRATA_UNDER_WORDS`)
// ============================================================================

/// Configuration for fused / wide shadow under-diff scanning (`4.11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowUnderDiffConfig {
    /// Fuse compare, title-RAM landing, and prior-shadow update into one pass (`STRATA_UNDER_FUSED`).
    pub fused: bool,
    /// Scan 64-bit (`u64`) wide words to skip unchanged pairs quickly (`STRATA_UNDER_WIDE`).
    pub wide: bool,
    /// Worker thread count for large buffers (`STRATA_UNDER_THREADS`, default 4).
    pub threads: usize,
    /// Minimum 32-bit word count before splitting across threads (`STRATA_UNDER_WORDS`, default 65536).
    pub min_words: usize,
}

impl Default for ShadowUnderDiffConfig {
    fn default() -> Self {
        Self {
            fused: true,
            wide: true,
            threads: 4,
            min_words: 65_536,
        }
    }
}

impl ShadowUnderDiffConfig {
    pub fn parse_from<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let flag = |key: &str, default: bool| -> bool {
            match get(key) {
                None => default,
                Some(v) => {
                    let t = v.trim();
                    t != "0" && !t.eq_ignore_ascii_case("false") && !t.eq_ignore_ascii_case("off")
                }
            }
        };
        let threads = get("STRATA_UNDER_THREADS")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 8))
            .unwrap_or(4);
        let min_words = get("STRATA_UNDER_WORDS")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(65_536);
        Self {
            fused: flag("STRATA_UNDER_FUSED", true),
            wide: flag("STRATA_UNDER_WIDE", true),
            threads,
            min_words,
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }
}

/// Telemetry from a shadow under-diff scan (`4.11`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ShadowUnderDiffStats {
    pub words_scanned: usize,
    pub dwords_changed: usize,
    pub bytes_landed: usize,
    pub used_wide: bool,
    pub used_fused: bool,
}

fn scan_under_diff_chunk(
    gpu_shadow: &[u8],
    prior_shadow: &mut [u8],
    title_dst: &mut [u8],
    wide: bool,
    fused: bool,
) -> ShadowUnderDiffStats {
    let len = gpu_shadow
        .len()
        .min(prior_shadow.len())
        .min(title_dst.len());
    let mut stats = ShadowUnderDiffStats {
        used_wide: wide,
        used_fused: fused,
        ..Default::default()
    };
    let mut off = 0usize;
    if wide {
        while off + 8 <= len {
            stats.words_scanned += 2;
            if gpu_shadow[off..off + 8] != prior_shadow[off..off + 8] {
                for sub in [off, off + 4] {
                    if gpu_shadow[sub..sub + 4] != prior_shadow[sub..sub + 4] {
                        title_dst[sub..sub + 4].copy_from_slice(&gpu_shadow[sub..sub + 4]);
                        if fused {
                            prior_shadow[sub..sub + 4].copy_from_slice(&gpu_shadow[sub..sub + 4]);
                        }
                        stats.dwords_changed += 1;
                        stats.bytes_landed += 4;
                    }
                }
            }
            off += 8;
        }
    }
    while off + 4 <= len {
        stats.words_scanned += 1;
        if gpu_shadow[off..off + 4] != prior_shadow[off..off + 4] {
            title_dst[off..off + 4].copy_from_slice(&gpu_shadow[off..off + 4]);
            if fused {
                prior_shadow[off..off + 4].copy_from_slice(&gpu_shadow[off..off + 4]);
            }
            stats.dwords_changed += 1;
            stats.bytes_landed += 4;
        }
        off += 4;
    }
    if !fused && stats.dwords_changed > 0 {
        prior_shadow[..len].copy_from_slice(&gpu_shadow[..len]);
    }
    stats
}

/// Scans `gpu_shadow` against `prior_shadow`, landing changed dwords into `title_dst`
/// and updating `prior_shadow` using wide 64-bit fast-skipping and optional multi-threading (`4.11`).
pub fn scan_shadow_under_diff(
    gpu_shadow: &[u8],
    prior_shadow: &mut [u8],
    title_dst: &mut [u8],
    cfg: ShadowUnderDiffConfig,
) -> ShadowUnderDiffStats {
    let len = gpu_shadow
        .len()
        .min(prior_shadow.len())
        .min(title_dst.len());
    let total_words = len / 4;
    if cfg.threads <= 1 || total_words < cfg.min_words {
        return scan_under_diff_chunk(
            &gpu_shadow[..len],
            &mut prior_shadow[..len],
            &mut title_dst[..len],
            cfg.wide,
            cfg.fused,
        );
    }
    let threads = cfg.threads.min(8);
    let raw_chunk = len.div_ceil(threads);
    // Align chunk size to 8 bytes so wide scanning stays aligned across chunks.
    let chunk_bytes = ((raw_chunk + 7) & !7).max(8);
    let mut totals = ShadowUnderDiffStats {
        used_wide: cfg.wide,
        used_fused: cfg.fused,
        ..Default::default()
    };
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut gpu_rem = &gpu_shadow[..len];
        let mut prior_rem = &mut prior_shadow[..len];
        let mut dst_rem = &mut title_dst[..len];
        while !gpu_rem.is_empty() {
            let take = chunk_bytes.min(gpu_rem.len());
            let (g_chunk, g_rest) = gpu_rem.split_at(take);
            let (p_chunk, p_rest) = prior_rem.split_at_mut(take);
            let (d_chunk, d_rest) = dst_rem.split_at_mut(take);
            gpu_rem = g_rest;
            prior_rem = p_rest;
            dst_rem = d_rest;
            handles.push(s.spawn(move || {
                scan_under_diff_chunk(g_chunk, p_chunk, d_chunk, cfg.wide, cfg.fused)
            }));
        }
        for h in handles {
            let st = h.join().unwrap_or_default();
            totals.words_scanned += st.words_scanned;
            totals.dwords_changed += st.dwords_changed;
            totals.bytes_landed += st.bytes_landed;
        }
    });
    totals
}

#[cfg(test)]
mod shadow_under_diff_tests {
    use super::*;

    #[test]
    fn fused_wide_under_diff_lands_only_changed_dwords_and_updates_prior() {
        let cfg = ShadowUnderDiffConfig::parse_from(|k| match k {
            "STRATA_UNDER_FUSED" => Some("1".into()),
            "STRATA_UNDER_WIDE" => Some("1".into()),
            "STRATA_UNDER_THREADS" => Some("2".into()),
            "STRATA_UNDER_WORDS" => Some("64".into()),
            _ => None,
        });
        let mut gpu = vec![0u8; 1024];
        let mut prior = vec![0u8; 1024];
        let mut dst = vec![0xAAu8; 1024];

        gpu[12..16].copy_from_slice(&0x12345678u32.to_le_bytes());
        gpu[768..772].copy_from_slice(&0x9ABCDEF0u32.to_le_bytes());

        let stats = scan_shadow_under_diff(&gpu, &mut prior, &mut dst, cfg);
        assert!(stats.used_wide && stats.used_fused);
        assert_eq!(stats.dwords_changed, 2);
        assert_eq!(stats.bytes_landed, 8);
        assert_eq!(&dst[12..16], &0x12345678u32.to_le_bytes());
        assert_eq!(&dst[768..772], &0x9ABCDEF0u32.to_le_bytes());
        // Unchanged title_dst bytes were not clobbered.
        assert_eq!(dst[0], 0xAA);
        // Prior shadow was updated in-place.
        assert_eq!(prior, gpu);
    }

    #[test]
    fn readback_seqlock_blocks_snapshots_mid_land() {
        let lock = ReadbackSeqlock::new();
        assert_eq!(lock.try_snapshot(), Some((0, 0)));
        lock.begin_land();
        assert_eq!(lock.try_snapshot(), None);
        lock.finish_land(0xdead_beef);
        assert_eq!(lock.try_snapshot(), Some((2, 0xdead_beef)));
    }

    #[test]
    fn unpack_pitched_rows_strips_padding_and_checks_bounds() {
        // 2x2 RGBA8 (row_bytes=8) packed with row_pitch=12.
        let src = [
            1, 2, 3, 4, 5, 6, 7, 8, 0xFF, 0xFF, 0xFF, 0xFF, // row 0 + pad
            9, 10, 11, 12, 13, 14, 15, 16, // row 1 (no trailing pad required)
        ];
        assert_eq!(
            unpack_pitched_rows(&src, 2, 2, 4, 12),
            Some(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
        );
        assert_eq!(unpack_pitched_rows(&src, 2, 2, 4, 4), None);
        assert_eq!(unpack_pitched_rows(&src[..10], 2, 2, 4, 12), None);
    }
}
