//! 3-Tier Hybrid Unified Memory Manager (Console `XMem*` -> No-API Vulkan).
//!
//! Bridges Xbox Series X|S memory allocations onto discrete PC GPUs cleanly:
//! - Tier 1 (`ZeroCopyHost`): `VirtualAlloc` imported directly via
//!   `VK_EXT_external_memory_host` -> 64-bit BDA pointer (zero `memcpy` for
//!   CPU-written dynamic buffers, constants, and streaming data).
//! - Tier 2 (`VramMirror`): `DEVICE_LOCAL` GDDR6 BDA buffer uploaded once via
//!   copy submission (full GPU bandwidth for static meshes, BVHs, textures).
//! - Tier 3 (`SparseTarget`): 64 KiB tiled `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT`
//!   aliasing via `SparseTilePool` + `vkQueueBindSparse` for RTs/Depth/UAVs.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use crate::context::GpuError;
use crate::memory::{AddressSpace, BackingKind, MemoryRegion};
use crate::runner::{BdaBuffer, ComputeRunner};
use crate::vram::{SparseTilePool, TileId};
use crate::write_watch::WatchedPages;

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(
        addr: *mut core::ffi::c_void,
        size: usize,
        alloc_type: u32,
        protect: u32,
    ) -> *mut core::ffi::c_void;
    fn VirtualFree(addr: *mut core::ffi::c_void, size: usize, free_type: u32) -> i32;
}

const MEM_COMMIT_RESERVE: u32 = 0x3000;
const PAGE_READWRITE: u32 = 0x04;
const MEM_RELEASE: u32 = 0x8000;

/// Console-side `XMemVirtualAlloc` allocation tracked by Strata.
pub struct UmaAllocation {
    pub console_va: u64,
    pub size: u64,
    pub host_bda: u64,
    pub kind: BackingKind,
    raw_host_ptr: Option<*mut u8>,
    /// Whether freeing this allocation releases `raw_host_ptr`'s pages. False
    /// for Tier 1 chunks of a VA reservation, whose owner releases them.
    owns_host_pages: bool,
    buffer: BdaBuffer,
    /// Tier 2 with a title-visible copy: the host pages the title writes and
    /// reads, imported as a transfer buffer.
    shadow: Option<Shadow>,
}

/// Where a mirror's host copy is and how the title's writes to it are found.
enum HostPages {
    /// Pages of Strata's own, reserved with `MEM_WRITE_WATCH`.
    Watched(WatchedPages),
    /// Title memory at a fixed address (an XMem reservation's chunk), found
    /// by 64 KiB blocks left read-only (`guard_blocks`). Its owner releases it.
    Guarded(std::sync::Arc<crate::guard_blocks::GuardedRange>),
}

impl HostPages {
    fn as_ptr(&self) -> *mut u8 {
        match self {
            Self::Watched(p) => p.as_ptr(),
            Self::Guarded(r) => r.base() as *mut u8,
        }
    }

    /// The byte ranges the title wrote since the last pass; `reset` starts
    /// the next record (a guarded range always does: reading re-arms it).
    fn dirty_ranges(&self, reset: bool) -> Vec<(usize, usize)> {
        match self {
            Self::Watched(p) => p.dirty_ranges(reset),
            Self::Guarded(r) => r.take_written(),
        }
    }

    /// Forgets writes Strata itself made (bytes brought back from VRAM).
    fn reset_range(&self, offset: usize, len: usize) {
        match self {
            Self::Watched(p) => p.reset_range(offset, len),
            Self::Guarded(r) => r.forget(offset, len),
        }
    }
}

impl Drop for HostPages {
    fn drop(&mut self) {
        if let Self::Guarded(r) = self {
            crate::guard_blocks::untrack(r);
        }
    }
}

/// Ownership classification for a Tier-2 VRAM mirror on discrete (non-UMA) PCs.
///
/// Mirrors the zero-watch fast paths proven in discrete-GPU compatibility layers:
/// - [`Self::Shadowed`]: Full CPU↔GPU coherence via write-watch/VEH + 3-way baseline diff.
/// - [`Self::Final`]: Immutable/streamed chunk; uploaded once per `generation` and skipped
///   by `sync_mirrors` on subsequent submissions (zero `GetWriteWatch` syscalls).
/// - [`Self::GpuOwned`]: GPU-written UAV/copy-dest buffer living in VRAM; skipped by both
///   `sync_mirrors` and `readback` (zero watch, diff, or copy-back overhead).
/// - [`Self::UploadOnly`]: CPU-write / GPU-read buffer; uploads dirty ranges directly to
///   VRAM without baseline diffing and skips readback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BufferOwnership {
    #[default]
    Shadowed,
    Final {
        generation: u64,
    },
    GpuOwned,
    UploadOnly,
}

struct Shadow {
    pages: HostPages,
    host: BdaBuffer,
    baseline: Option<BdaBuffer>,
    retry_upload: AtomicBool,
    admission: Option<(u64, u64)>,
    ownership: BufferOwnership,
    synced_generation: AtomicU64,
}

impl UmaAllocation {
    /// The CPU's view: Tier 1 memory itself, or a Tier 2 mirror's host copy.
    pub fn cpu_ptr(&self) -> Option<*mut u8> {
        self.raw_host_ptr
            .or_else(|| self.shadow.as_ref().map(|s| s.pages.as_ptr()))
    }

    fn free(self, runner: &ComputeRunner) {
        runner.free_bda_buffer(self.buffer);
        if self.owns_host_pages
            && let Some(raw) = self.raw_host_ptr
        {
            os_free_host_pages(raw, self.size as usize);
        }
        if let Some(shadow) = self.shadow {
            runner.free_bda_buffer(shadow.host);
            if let Some(baseline) = shadow.baseline {
                runner.free_bda_buffer(baseline);
            }
            drop(shadow.pages);
        }
    }
}

/// What a [`UmaManager::sync_mirrors`] pass moved.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SyncStats {
    pub ranges: usize,
    pub bytes: u64,
}

/// Tier-2 VRAM mirror admission policy: tests *logical* guest size against
/// `min_logical_bytes` (64 KiB) while charging padded size to quota, and
/// reserves `min(quota / 8, 64 MiB)` exclusively for `>= 16 MiB` buffers so
/// small buffers cannot evict hot upscaler/compute scratch buffers into sysmem.
#[derive(Debug, Clone)]
pub struct MirrorAdmissionPolicy {
    pub min_logical_bytes: u64,
    pub quota_bytes: u64,
    pub large_threshold: u64,
    pub large_reserve_cap: u64,
    used_bytes: u64,
    large_used_bytes: u64,
}

impl Default for MirrorAdmissionPolicy {
    fn default() -> Self {
        Self::new(512 * 1024 * 1024)
    }
}

impl MirrorAdmissionPolicy {
    pub fn new(quota_bytes: u64) -> Self {
        Self {
            min_logical_bytes: 64 * 1024,
            quota_bytes,
            large_threshold: 16 * 1024 * 1024,
            large_reserve_cap: 64 * 1024 * 1024,
            used_bytes: 0,
            large_used_bytes: 0,
        }
    }

    pub fn large_reserve(&self) -> u64 {
        (self.quota_bytes / 8).min(self.large_reserve_cap)
    }

    pub fn try_admit(&mut self, logical_size: u64, padded_size: u64) -> bool {
        if logical_size < self.min_logical_bytes {
            return false;
        }
        let is_large = logical_size >= self.large_threshold;
        let next_total = self.used_bytes.saturating_add(padded_size);
        if next_total > self.quota_bytes {
            return false;
        }
        if !is_large {
            let small_used = self.used_bytes.saturating_sub(self.large_used_bytes);
            let small_limit = self.quota_bytes.saturating_sub(self.large_reserve());
            if small_used.saturating_add(padded_size) > small_limit {
                return false;
            }
        }
        self.used_bytes = next_total;
        if is_large {
            self.large_used_bytes = self.large_used_bytes.saturating_add(padded_size);
        }
        true
    }

    pub fn release(&mut self, logical_size: u64, padded_size: u64) {
        // Sub-floor allocations were never admitted, so they were never charged.
        if logical_size < self.min_logical_bytes {
            return;
        }
        self.used_bytes = self.used_bytes.saturating_sub(padded_size);
        if logical_size >= self.large_threshold {
            self.large_used_bytes = self.large_used_bytes.saturating_sub(padded_size);
        }
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }
}

/// Minimum allocation size (4 KiB) for direct-mapped ReBAR WC buffers without
/// a separate host-RAM shadow backing (`WC_NO_BACK_MIN_KB=4`).
pub const WC_NO_BACK_MIN_KB: u64 = 4;
pub const WC_NO_BACK_MIN_BYTES: u64 = WC_NO_BACK_MIN_KB * 1024;

/// Minimum age in frames before an unpinned ReBAR WC mapping may be evicted
/// as cold to make room for new hot direct-mapped buffers.
pub const COLD_FAULT_AGE_FRAMES: u64 = 32;

/// Direct-mapped ReBAR / `GPU_UPLOAD` WC buffer entry (M6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RebarDirectMapping {
    pub console_va: u64,
    pub size: u64,
    pub bar_offset: u64,
    pub wc_mapped: bool,
    pub last_touch_frame: u64,
    pub pinned: bool,
    pub gpu_written: bool,
}

/// ReBAR direct-mapped `DEVICE_LOCAL | HOST_VISIBLE` write-combined (WC) buffer
/// tier policy. Eligible write-only/streaming buffers `>= WC_NO_BACK_MIN_BYTES` map
/// straight into BAR VRAM without a host-RAM shadow copy.
#[derive(Debug, Clone)]
pub struct RebarWcTier {
    pub rebar_available: bool,
    pub budget_bytes: u64,
    used_bytes: u64,
    /// High-water mark of the BAR offset space (4 KiB aligned).
    next_bar_offset: u64,
    /// Freed, coalesced `start -> len` BAR ranges below the high-water mark.
    free_ranges: std::collections::BTreeMap<u64, u64>,
    pub direct_allocs: u64,
    pub cold_evictions: u64,
    current_frame: u64,
    direct_mappings: HashMap<u64, RebarDirectMapping>,
}

impl RebarWcTier {
    pub fn new(rebar_available: bool, budget_bytes: u64) -> Self {
        Self {
            rebar_available,
            budget_bytes,
            used_bytes: 0,
            next_bar_offset: 0,
            free_ranges: std::collections::BTreeMap::new(),
            direct_allocs: 0,
            cold_evictions: 0,
            current_frame: 0,
            direct_mappings: HashMap::new(),
        }
    }

    pub fn advance_frame(&mut self, frame: u64) {
        self.current_frame = frame;
    }

    pub fn touch_direct_buffer(&mut self, console_va: u64) {
        if let Some(m) = self.direct_mappings.get_mut(&console_va) {
            m.last_touch_frame = self.current_frame;
        }
    }

    pub fn set_direct_buffer_pinned(&mut self, console_va: u64, pinned: bool) {
        if let Some(m) = self.direct_mappings.get_mut(&console_va) {
            m.pinned = pinned;
        }
    }

    /// Marks whether the direct BAR mapping at `console_va` holds authoritative
    /// GPU-written state that must not be cold-evicted while mapped.
    pub fn mark_direct_gpu_written(&mut self, console_va: u64, gpu_written: bool) {
        if let Some(m) = self.direct_mappings.get_mut(&console_va) {
            m.gpu_written = gpu_written;
        }
    }

    /// Evicts oldest unpinned direct mappings whose age is at least
    /// [`COLD_FAULT_AGE_FRAMES`] until at least `needed_bytes` have been freed.
    pub fn evict_cold_direct_buffers(&mut self, needed_bytes: u64) -> u64 {
        if needed_bytes == 0 {
            return 0;
        }
        let mut candidates: Vec<(u64, u64)> = self
            .direct_mappings
            .values()
            .filter(|m| {
                !m.pinned
                    && !m.gpu_written
                    && self.current_frame.saturating_sub(m.last_touch_frame)
                        >= COLD_FAULT_AGE_FRAMES
            })
            .map(|m| (m.last_touch_frame, m.console_va))
            .collect();
        candidates.sort_unstable_by_key(|&(frame, va)| (frame, va));
        let mut freed = 0u64;
        for (_, va) in candidates {
            if freed >= needed_bytes {
                break;
            }
            let size = self.direct_mappings.get(&va).map_or(0, |m| m.size);
            if self.unmap_direct_buffer(va) {
                freed = freed.saturating_add(size);
                self.cold_evictions = self.cold_evictions.saturating_add(1);
            }
        }
        freed
    }

    /// Constructs a `RebarWcTier` honoring `STRATA_WC_BAR` environment opt-in/out flags (M6).
    pub fn from_env(rebar_available: bool, budget_bytes: u64) -> Self {
        let env_enabled = crate::envx::var("STRATA_WC_BAR")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
        let active = match env_enabled {
            Some(flag) => rebar_available && flag,
            None => rebar_available,
        };
        Self::new(active, budget_bytes)
    }

    /// Returns `true` when an allocation should use the direct-mapped ReBAR WC
    /// tier without a host shadow backing.
    pub fn eligible(&self, logical_bytes: u64, cpu_reads_expected: bool) -> bool {
        self.rebar_available
            && !cpu_reads_expected
            && logical_bytes >= WC_NO_BACK_MIN_BYTES
            && self.used_bytes.saturating_add(logical_bytes) <= self.budget_bytes
    }

    pub fn try_admit(&mut self, logical_bytes: u64, cpu_reads_expected: bool) -> bool {
        if !self.eligible(logical_bytes, cpu_reads_expected) {
            return false;
        }
        self.used_bytes = self.used_bytes.saturating_add(logical_bytes);
        self.direct_allocs += 1;
        true
    }

    /// Maps a write-combined title buffer directly into ReBAR `DEVICE_LOCAL | HOST_VISIBLE`
    /// memory, eliminating dual-sided copies (M6). BAR offsets are recycled on
    /// unmap and never exceed `budget_bytes`; re-mapping a live `console_va`
    /// replaces (and releases) its previous mapping.
    pub fn map_direct_buffer(
        &mut self,
        console_va: u64,
        logical_bytes: u64,
        cpu_reads_expected: bool,
    ) -> Option<RebarDirectMapping> {
        if !self.rebar_available || cpu_reads_expected || logical_bytes < WC_NO_BACK_MIN_BYTES {
            return None;
        }
        let aligned = logical_bytes.checked_add(4095)? & !4095;
        // A replaced mapping's budget and offsets are free to reuse for this one.
        let replaced = self.direct_mappings.get(&console_va).copied();
        let used_after = self
            .used_bytes
            .saturating_sub(replaced.map_or(0, |m| m.size))
            .checked_add(logical_bytes)?;
        if used_after > self.budget_bytes {
            let deficit = used_after - self.budget_bytes;
            let freed = self.evict_cold_direct_buffers(deficit);
            if used_after.saturating_sub(freed) > self.budget_bytes {
                return None;
            }
        }
        if let Some(old) = replaced {
            self.unmap_direct_buffer(old.console_va);
        }
        let Some(bar_offset) = self.alloc_bar_range(aligned) else {
            return None;
        };
        self.used_bytes = self.used_bytes.saturating_add(logical_bytes);
        self.direct_allocs += 1;
        let mapping = RebarDirectMapping {
            console_va,
            size: logical_bytes,
            bar_offset,
            wc_mapped: true,
            last_touch_frame: self.current_frame,
            pinned: false,
            gpu_written: false,
        };
        self.direct_mappings.insert(console_va, mapping);
        Some(mapping)
    }

    /// First-fit allocation from freed ranges, else bump within `budget_bytes`.
    fn alloc_bar_range(&mut self, aligned: u64) -> Option<u64> {
        if let Some((&start, &len)) = self.free_ranges.iter().find(|&(_, &l)| l >= aligned) {
            self.free_ranges.remove(&start);
            if len > aligned {
                self.free_ranges.insert(start + aligned, len - aligned);
            }
            return Some(start);
        }
        let end = self.next_bar_offset.checked_add(aligned)?;
        if end > self.budget_bytes.saturating_add(4095) & !4095 {
            return None;
        }
        let start = self.next_bar_offset;
        self.next_bar_offset = end;
        Some(start)
    }

    fn free_bar_range(&mut self, start: u64, aligned: u64) {
        let mut start = start;
        let mut len = aligned;
        if let Some((&ps, &pl)) = self.free_ranges.range(..start).next_back()
            && ps + pl == start
        {
            self.free_ranges.remove(&ps);
            start = ps;
            len += pl;
        }
        if let Some(&nl) = self.free_ranges.get(&(start + len)) {
            self.free_ranges.remove(&(start + len));
            len += nl;
        }
        if start + len == self.next_bar_offset {
            self.next_bar_offset = start; // retract the high-water mark
        } else {
            self.free_ranges.insert(start, len);
        }
    }

    /// Unmaps a direct-mapped ReBAR buffer and releases its budget and BAR range.
    pub fn unmap_direct_buffer(&mut self, console_va: u64) -> bool {
        if let Some(m) = self.direct_mappings.remove(&console_va) {
            self.release(m.size);
            self.free_bar_range(m.bar_offset, (m.size + 4095) & !4095);
            true
        } else {
            false
        }
    }

    pub fn get_direct_mapping(&self, console_va: u64) -> Option<RebarDirectMapping> {
        self.direct_mappings.get(&console_va).copied()
    }

    pub fn release(&mut self, logical_bytes: u64) {
        self.used_bytes = self.used_bytes.saturating_sub(logical_bytes);
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Direct-copies `src` into a ReBAR write-combined BAR slice for `console_va` (4.1).
    pub fn direct_copy_into_bar(
        &self,
        console_va: u64,
        src: &[u8],
        bar_dst: &mut [u8],
    ) -> Option<usize> {
        let mapping = self.direct_mappings.get(&console_va)?;
        if !mapping.wc_mapped {
            return None;
        }
        let start = usize::try_from(mapping.bar_offset).ok()?;
        let len = src.len().min(usize::try_from(mapping.size).ok()?);
        if start.checked_add(len)? > bar_dst.len() {
            return None;
        }
        bar_dst[start..start + len].copy_from_slice(&src[..len]);
        Some(len)
    }
}

/// Returns whether `STRATA_WC_BAR` ReBAR write-combined direct copy is enabled (4.1).
pub fn wc_bar_enabled(rebar_available: bool) -> bool {
    RebarWcTier::from_env(rebar_available, 0).rebar_available
}

/// Plans coalesced `(offset, len)` dirty upload ranges using bounded 1 MiB
/// piecewise 64-byte cache-line diffing ([`crate::memory_stack::COMPARE_PIECE_BYTES`]).
pub fn plan_piecewise_dirty_uploads(current: &[u8], last_synced: &[u8]) -> Vec<(usize, usize)> {
    let chunks = crate::memory_stack::diff_dirty_64b_chunks(current, last_synced);
    let stride = crate::memory_stack::DIRTY_CHUNK_BYTES;
    let limit = current.len().min(last_synced.len());
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for chunk_idx in chunks {
        let start = chunk_idx * stride;
        let len = stride.min(limit.saturating_sub(start));
        if len == 0 {
            continue;
        }
        match ranges.last_mut() {
            Some((r_start, r_len)) if *r_start + *r_len == start => *r_len += len,
            _ => ranges.push((start, len)),
        }
    }
    ranges
}

#[cfg(test)]
mod rebar_and_piecewise_tests {
    use super::*;

    #[test]
    fn rebar_wc_tier_enforces_4kib_floor_and_cpu_read_exclusion() {
        let mut tier = RebarWcTier::new(true, 16 * 1024);
        assert_eq!(WC_NO_BACK_MIN_KB, 4);
        assert!(!tier.try_admit(2048, false)); // < 4 KiB
        assert!(!tier.try_admit(8192, true)); // CPU reads expected
        assert!(tier.try_admit(8192, false));
        assert_eq!(tier.used_bytes(), 8192);
        assert_eq!(tier.direct_allocs, 1);
        tier.release(8192);
        assert_eq!(tier.used_bytes(), 0);

        let mapped = tier
            .map_direct_buffer(0x5000_0000, 8192, false)
            .expect("direct rebar map");
        assert!(mapped.wc_mapped);
        assert_eq!(mapped.bar_offset, 0);
        assert_eq!(tier.get_direct_mapping(0x5000_0000), Some(mapped));
        assert!(tier.unmap_direct_buffer(0x5000_0000));
        assert_eq!(tier.used_bytes(), 0);
    }

    #[test]
    fn rebar_bar_offsets_are_recycled_and_bounded() {
        let mut tier = RebarWcTier::new(true, 16 * 1024);
        let a = tier.map_direct_buffer(0x1000, 8192, false).unwrap();
        let b = tier.map_direct_buffer(0x2000, 8192, false).unwrap();
        assert_eq!((a.bar_offset, b.bar_offset), (0, 8192));
        // Budget exhausted.
        assert!(tier.map_direct_buffer(0x3000, 4096, false).is_none());
        // Freeing the first range lets a same-size mapping reuse offset 0
        // instead of marching past the BAR size (old bump-only behavior).
        assert!(tier.unmap_direct_buffer(0x1000));
        let c = tier.map_direct_buffer(0x3000, 4096, false).unwrap();
        assert_eq!(c.bar_offset, 0);
        let d = tier.map_direct_buffer(0x4000, 4096, false).unwrap();
        assert_eq!(d.bar_offset, 4096);
        // Churn never leaks budget or offsets.
        for _ in 0..1000 {
            assert!(tier.unmap_direct_buffer(0x4000));
            assert_eq!(
                tier.map_direct_buffer(0x4000, 4096, false)
                    .unwrap()
                    .bar_offset,
                4096
            );
        }
        assert_eq!(tier.used_bytes(), 16 * 1024);
        // Everything freed returns to an empty tier.
        for va in [0x2000, 0x3000, 0x4000] {
            assert!(tier.unmap_direct_buffer(va));
        }
        assert_eq!(tier.used_bytes(), 0);
        assert_eq!(
            tier.map_direct_buffer(0x5000, 16 * 1024, false)
                .unwrap()
                .bar_offset,
            0
        );
    }

    #[test]
    fn rebar_remap_replaces_and_huge_sizes_do_not_overflow() {
        let mut tier = RebarWcTier::new(true, u64::MAX);
        tier.map_direct_buffer(0x1000, 8192, false).unwrap();
        // Re-mapping the same VA must not leak the first charge.
        tier.map_direct_buffer(0x1000, 4096, false).unwrap();
        assert_eq!(tier.used_bytes(), 4096);
        assert!(tier.map_direct_buffer(0x9000, u64::MAX, false).is_none());
        assert!(
            tier.map_direct_buffer(0x9000, u64::MAX - 4094, false)
                .is_none()
        );
        assert_eq!(tier.used_bytes(), 4096);
        let mut off = RebarWcTier::new(false, 1 << 20);
        assert!(off.map_direct_buffer(0x1000, 8192, false).is_none());
        assert_eq!(off.direct_allocs, 0);
    }

    #[test]
    fn mirror_admission_ignores_release_of_unadmitted_small_buffers() {
        let mut p = MirrorAdmissionPolicy::new(1 << 30);
        assert!(p.try_admit(1 << 20, 1 << 20));
        assert!(!p.try_admit(4096, 4096));
        p.release(4096, 4096);
        assert_eq!(p.used_bytes(), 1 << 20);
        p.release(1 << 20, 1 << 20);
        assert_eq!(p.used_bytes(), 0);
    }

    #[test]
    fn piecewise_dirty_uploads_coalesce_adjacent_64b_chunks() {
        let last = vec![0u8; 4096];
        let mut cur = last.clone();
        cur[128] = 1;
        cur[192] = 2; // adjacent 64-byte chunk
        cur[2048] = 3; // separate chunk
        let ranges = plan_piecewise_dirty_uploads(&cur, &last);
        assert_eq!(ranges, vec![(128, 128), (2048, 64)]);
    }
}

/// Write-fault handler fast-path opening bit & unlocked fault handling
/// (`STRATA_FAULT_ASK`, `STRATA_FAULT_UNLOCKED`).
/// Avoids `VirtualQuery` syscalls on hot write-fault pages using an atomic opening-bit bitmap.
#[derive(Debug)]
pub struct WriteFaultFastPath {
    pub fault_ask_enabled: bool,
    pub fault_unlocked_enabled: bool,
    /// 64-slot atomic opening-bit fast-path cache (page_index & 63).
    open_bits: AtomicU64,
    pub fast_path_hits: AtomicU64,
    pub slow_path_queries: AtomicU64,
}

impl Default for WriteFaultFastPath {
    fn default() -> Self {
        let fault_ask_enabled = crate::envx::var("STRATA_FAULT_ASK")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let fault_unlocked_enabled = crate::envx::var("STRATA_FAULT_UNLOCKED")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self {
            fault_ask_enabled,
            fault_unlocked_enabled,
            open_bits: AtomicU64::new(0),
            fast_path_hits: AtomicU64::new(0),
            slow_path_queries: AtomicU64::new(0),
        }
    }
}

impl WriteFaultFastPath {
    /// Mark a page slot as open for lock-free write-fault handling.
    pub fn mark_page_open(&self, page_index: u64) {
        let mask = 1u64 << (page_index & 63);
        self.open_bits.fetch_or(mask, Ordering::Release);
    }

    /// Attempt to resolve a write fault on `page_index` without `VirtualQuery`
    /// or taking the global address-space lock. Returns `true` on fast-path hit.
    pub fn try_handle_fast(&self, page_index: u64) -> bool {
        if !self.fault_ask_enabled {
            self.slow_path_queries.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mask = 1u64 << (page_index & 63);
        if (self.open_bits.load(Ordering::Acquire) & mask) != 0 {
            self.fast_path_hits.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            self.slow_path_queries.fetch_add(1, Ordering::Relaxed);
            false
        }
    }
}

/// Guarded memory store fast-path & hot-guard threshold
/// (`STRATA_STORE_BESIDE`, `STRATA_GUARD_HOT`).
#[derive(Debug, Default)]
pub struct GuardedStoreTracker {
    pub store_beside_enabled: bool,
    pub guard_hot_threshold: u32,
    page_hits: HashMap<u64, u32>,
    pub bypassed_guards: u64,
}

impl GuardedStoreTracker {
    pub fn from_env() -> Self {
        let store_beside_enabled = crate::envx::var("STRATA_STORE_BESIDE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let guard_hot_threshold = crate::envx::var("STRATA_GUARD_HOT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(8)
            .max(1);
        Self {
            store_beside_enabled,
            guard_hot_threshold,
            page_hits: HashMap::new(),
            bypassed_guards: 0,
        }
    }

    /// Record a guarded store to `page_index`. Returns `true` if the page has
    /// reached `guard_hot_threshold` and should use the `STORE_BESIDE` fast-path
    /// to avoid guard waits and page-protection churn.
    pub fn record_store(&mut self, page_index: u64) -> bool {
        let count = self.page_hits.entry(page_index).or_insert(0);
        *count = count.saturating_add(1);
        if self.store_beside_enabled && *count >= self.guard_hot_threshold {
            self.bypassed_guards = self.bypassed_guards.saturating_add(1);
            true
        } else {
            false
        }
    }
}

/// File-backed physical memory safe mode (`STRATA_FILE_PHYSICAL=1` / `FILE_PHYSICAL=1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilePhysicalSafeMode {
    pub enabled: bool,
    pub backing_dir: std::path::PathBuf,
}

impl Default for FilePhysicalSafeMode {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_FILE_PHYSICAL")
            .or_else(|_| crate::envx::var("FILE_PHYSICAL"))
            .ok()
            .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"));
        let backing_dir = std::env::temp_dir().join("strata_file_physical");
        Self {
            enabled,
            backing_dir,
        }
    }
}

pub struct UmaManager {
    pub address_space: AddressSpace,
    pub sparse_pool: SparseTilePool,
    pub mirror_policy: MirrorAdmissionPolicy,
    pub rebar_wc: RebarWcTier,
    pub bar_config: BarWindowConfig,
    pub inplace_heap: std::sync::Mutex<PartialCommitInPlaceHeap>,
    pub card_pull: CardPullPlanner,
    pub big_alloc: crate::bigalloc::BigDirectAllocator,
    pub range_locks: crate::rangelock::RangeLockTable,
    pub soft_pages: std::sync::Mutex<crate::soft_pages::SoftPageTable>,
    pub commit_valve: crate::commit_valve::CommitChargeValve,
    pub vram_ledger: std::sync::Mutex<crate::vram_ledger::VramLedger>,
    pub heat_tracker: std::sync::Mutex<crate::memory_stack::CardHeatTracker>,
    pub lazy_readback: std::sync::Mutex<crate::readback::LazyReadbackTracker>,
    pub placed_copies: std::sync::Mutex<crate::port_rt::PlacedCopyForwarder>,
    pub fault_fast_path: WriteFaultFastPath,
    pub guarded_store: std::sync::Mutex<GuardedStoreTracker>,
    pub file_physical: FilePhysicalSafeMode,
    pub procmem: std::sync::Mutex<crate::procmem::ProcMemCensus>,
    /// Live allocations by console VA (ordered: [`Self::locate`] finds the
    /// one holding an address by range, not by a scan).
    allocations: std::collections::BTreeMap<u64, UmaAllocation>,
    /// Console VA of each allocation by its BDA, for addresses already
    /// translated.
    by_bda: std::collections::BTreeMap<u64, u64>,
    /// Conservative `[min, max)` bounds for `allocations` and `by_bda` so
    /// `locate` skips a BTreeMap walk when an address is outside the range.
    va_min: u64,
    va_max: u64,
    bda_min: u64,
    bda_max: u64,
    /// Unbroken device ranges of title reservations, by console base.
    spans: std::collections::BTreeMap<u64, crate::span::Span>,
    /// Blocks of title memory living in the card's.
    card: std::sync::Mutex<crate::card_home::CardHome>,
    shadow_count: usize,
    mirror_diff: bool,
    verify_mirror_diff: bool,
    mirror_unmodified_bytes: AtomicU64,
    mirror_missed_bytes: AtomicU64,
    upload_bytes: AtomicU64,
    readback_requested_bytes: AtomicU64,
    readback_bytes: AtomicU64,
    sync_wait_ns: AtomicU64,
}

#[derive(Debug, Clone, Copy)]
pub struct TransferStats {
    pub upload_bytes: u64,
    pub readback_requested_bytes: u64,
    pub readback_bytes: u64,
    pub sync_wait_ns: u64,
    pub mirror_unmodified_bytes: u64,
    pub mirror_missed_bytes: u64,
}

fn checked_host_allocation_size(size: u64, alignment: u64) -> Result<u64, GpuError> {
    let size = size
        .max(4096)
        .checked_next_multiple_of(alignment.max(4096))
        .ok_or(GpuError::HostMemory)?;
    usize::try_from(size).map_err(|_| GpuError::HostMemory)?;
    Ok(size)
}

impl UmaManager {
    pub fn new() -> Self {
        let bar_config = BarWindowConfig::default();
        let bar_budget_bytes = bar_config.windows_bar_mb.saturating_mul(1024 * 1024);
        Self {
            address_space: AddressSpace::new(),
            sparse_pool: SparseTilePool::new(),
            mirror_policy: MirrorAdmissionPolicy::default(),
            rebar_wc: RebarWcTier::new(
                bar_config.rebar_direct,
                bar_budget_bytes.max(256 * 1024 * 1024),
            ),
            bar_config,
            inplace_heap: std::sync::Mutex::new(PartialCommitInPlaceHeap::new(256 * 1024 * 1024)),
            card_pull: CardPullPlanner::default(),
            big_alloc: crate::bigalloc::BigDirectAllocator::default(),
            range_locks: crate::rangelock::RangeLockTable::default(),
            soft_pages: std::sync::Mutex::new(crate::soft_pages::SoftPageTable::default()),
            commit_valve: crate::commit_valve::CommitChargeValve::default(),
            vram_ledger: std::sync::Mutex::new(crate::vram_ledger::VramLedger::default()),
            heat_tracker: std::sync::Mutex::new(crate::memory_stack::CardHeatTracker::default()),
            lazy_readback: std::sync::Mutex::new(crate::readback::LazyReadbackTracker::default()),
            placed_copies: std::sync::Mutex::new(crate::port_rt::PlacedCopyForwarder::new()),
            fault_fast_path: WriteFaultFastPath::default(),
            guarded_store: std::sync::Mutex::new(GuardedStoreTracker::from_env()),
            file_physical: FilePhysicalSafeMode::default(),
            procmem: std::sync::Mutex::new(crate::procmem::ProcMemCensus::default()),
            allocations: std::collections::BTreeMap::new(),
            by_bda: std::collections::BTreeMap::new(),
            va_min: u64::MAX,
            va_max: 0,
            bda_min: u64::MAX,
            bda_max: 0,
            spans: Default::default(),
            card: Default::default(),
            shadow_count: 0,
            mirror_diff: crate::envx::var("STRATA_GPU_MIRROR_DIFF").is_ok_and(|v| v == "1")
                || crate::envx::var("STRATA_VERIFY_MIRROR_DIFF").is_ok_and(|v| v == "1"),
            verify_mirror_diff: crate::envx::var("STRATA_VERIFY_MIRROR_DIFF")
                .is_ok_and(|v| v == "1"),
            mirror_unmodified_bytes: AtomicU64::new(0),
            mirror_missed_bytes: AtomicU64::new(0),
            upload_bytes: AtomicU64::new(0),
            readback_requested_bytes: AtomicU64::new(0),
            readback_bytes: AtomicU64::new(0),
            sync_wait_ns: AtomicU64::new(0),
        }
    }

    /// Allocates a fetch/staging buffer with graceful halving fallback on low-RAM PCs.
    pub fn alloc_fetch_staging(
        &self,
        requested_bytes: usize,
        min_chunk_bytes: usize,
    ) -> crate::fetchmem::FetchAllocOutcome {
        crate::fetchmem::alloc_fetch_buffer_graceful(requested_bytes, min_chunk_bytes)
    }

    /// Plans a direct write-combined BAR copy (`DirectBarCopyPlanner` / `STRATA_WC_BAR`)
    /// using the active ReBAR capabilities.
    pub fn plan_wc_bar_copy(
        &self,
        planner: &mut crate::mem_defense::DirectBarCopyPlanner,
        rebar: crate::mem_defense::RebarCapabilities,
        bytes: u64,
        is_sequential_write: bool,
    ) -> crate::mem_defense::CopyRoute {
        planner.plan_copy(rebar, bytes, is_sequential_write)
    }

    /// Maps a guest virtual range into `soft_pages` when `commit_valve` permits.
    pub fn map_soft_pages_if_allowed(
        &self,
        va: u64,
        phys_addr: u64,
        size: u64,
        frame: u64,
    ) -> usize {
        if !self.commit_valve.allow_speculative_alloc_live(size) {
            return 0;
        }
        if let Ok(mut sp) = self.soft_pages.lock() {
            let mapped = sp.map_range(va, size, 0, phys_addr, frame);
            if mapped > 0 {
                if let Ok(mut pm) = self.procmem.lock() {
                    pm.record_alloc(crate::procmem::MemBucket::UploadHeap, size);
                }
            }
            mapped
        } else {
            0
        }
    }

    /// Allocates a large host block via `STRATA_BIG_DIRECT` (`VirtualAlloc` above threshold).
    pub fn alloc_big_block(&self, len: usize) -> Option<crate::bigalloc::BigDirectBlock> {
        self.big_alloc.alloc(len)
    }

    /// Plans copy-queue pull chunks for `byte_len` (0 = use direct BAR read).
    pub fn plan_card_pull_chunks(&self, byte_len: u64) -> u64 {
        self.card_pull.copy_queue_chunks(byte_len)
    }

    /// Promotes a late-bound CBV into the section-backed partial-commit in-place heap.
    pub fn promote_late_cbv(&self, bytes: u64) -> bool {
        self.inplace_heap
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .promote_late_cbv(bytes)
    }

    pub fn transfer_stats(&self) -> TransferStats {
        TransferStats {
            upload_bytes: self.upload_bytes.load(Ordering::Relaxed),
            readback_requested_bytes: self.readback_requested_bytes.load(Ordering::Relaxed),
            readback_bytes: self.readback_bytes.load(Ordering::Relaxed),
            sync_wait_ns: self.sync_wait_ns.load(Ordering::Relaxed),
            mirror_unmodified_bytes: self.mirror_unmodified_bytes.load(Ordering::Relaxed),
            mirror_missed_bytes: self.mirror_missed_bytes.load(Ordering::Relaxed),
        }
    }

    /// Builds a Mesa/RADV `VkMemoryAliasInfoRADV` pNext struct for zero-copy
    /// CPU-GPU VA aliasing of `console_va` when running on patched RADV.
    pub fn radv_alias_info(
        &self,
        console_va: u64,
    ) -> Option<crate::radv_alias::VkMemoryAliasInfoRADV> {
        let alloc = self.allocations.get(&console_va)?;
        let ptr = alloc.raw_host_ptr?;
        if ptr.is_null() {
            return None;
        }
        Some(crate::radv_alias::VkMemoryAliasInfoRADV::new(ptr.cast()))
    }

    /// Builds a chained `vkMapMemory2KHR` / `vkUnmapMemory2KHR` request carrying
    /// `VkMemoryAliasInfoRADV` for `console_va` (M2).
    pub fn radv_map_alias_request(
        &self,
        console_va: u64,
        offset: u64,
        size: u64,
    ) -> Option<crate::radv_alias::RadvAliasMapRequest> {
        let alloc = self.allocations.get(&console_va)?;
        let ptr = alloc.raw_host_ptr?;
        if ptr.is_null() {
            return None;
        }
        Some(crate::radv_alias::RadvAliasMapRequest::new(
            console_va,
            offset,
            size,
            ptr.cast(),
        ))
    }

    /// Adaptive `safecopy` wrapper for UMA transfers (M2).
    pub fn adaptive_safecopy(
        dst: &mut [u8],
        src: &[u8],
        src_is_wc: bool,
    ) -> crate::radv_alias::SafeCopyStats {
        crate::radv_alias::adaptive_safecopy(dst, src, src_is_wc)
    }

    /// Attempts to map a write-combined title buffer directly into ReBAR
    /// `DEVICE_LOCAL | HOST_VISIBLE` memory (M6).
    pub fn try_map_rebar_direct(
        &mut self,
        console_va: u64,
        size: u64,
        cpu_reads_expected: bool,
    ) -> Option<RebarDirectMapping> {
        self.rebar_wc
            .map_direct_buffer(console_va, size, cpu_reads_expected)
    }

    /// Record a GPU-to-GPU placed copy (`src_va -> dst_va`) for zero-copy RT/buffer forwarding.
    pub fn record_placed_copy(&self, dst_va: u64, src_va: u64, size: u64) {
        self.placed_copies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_copy(dst_va, src_va, size);
    }

    /// Resolve a GPU read of `va..va+size` through any active placed-copy forwarding chain.
    pub fn resolve_placed_copy(&self, va: u64, size: u64) -> (u64, usize) {
        self.placed_copies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resolve_read(va, size)
    }

    /// Invalidate placed-copy forwarding entries overlapping `[va, va + size)`.
    pub fn invalidate_placed_copies(&self, va: u64, size: u64) -> usize {
        self.placed_copies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_range(va, size)
    }

    /// Tier 0 (`RebarDirect`): Allocate a persistently mapped `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`
    /// BDA buffer in resizable BAR VRAM. Provides zero-copy CPU writes at native GDDR6 GPU read
    /// speed with zero `GetWriteWatch`, `sync_mirrors`, or 2x VRAM baseline overhead.
    pub fn alloc_rebar_direct(
        &mut self,
        runner: &ComputeRunner,
        console_va: u64,
        size: u64,
    ) -> Result<&UmaAllocation, GpuError> {
        let aligned_size = checked_host_allocation_size(size, 4096)?;
        let buf = runner.alloc_rebar_bda_buffer(aligned_size)?;
        let raw_ptr = buf.ptr;
        let console_va = if console_va == 0 {
            raw_ptr as u64
        } else {
            console_va
        };
        let host_bda = buf.bda;

        self.address_space.register(MemoryRegion {
            console_base: console_va,
            size: aligned_size,
            host_bda,
            kind: BackingKind::RebarDirect,
            last_gpu_write_epoch: 0,
        });

        self.allocations.insert(
            console_va,
            UmaAllocation {
                console_va,
                size: aligned_size,
                host_bda,
                kind: BackingKind::RebarDirect,
                raw_host_ptr: Some(raw_ptr),
                owns_host_pages: false,
                buffer: buf,
                shadow: None,
            },
        );
        self.index_bda(console_va);
        Ok(&self.allocations[&console_va])
    }

    /// Prefer Tier 0 direct ReBAR (`DEVICE_LOCAL | HOST_VISIBLE`) on `>= 16 GiB` ReBAR GPUs,
    /// then an opt-in Tier 2 VRAM mirror gated by [`MirrorAdmissionPolicy`] (64 KiB logical-size
    /// floor + 1/8th large-buffer reserve), falling back to Tier 1 zero-copy host BDA.
    pub fn allocate_resource(
        &mut self,
        runner: &ComputeRunner,
        size: u64,
    ) -> Result<&UmaAllocation, GpuError> {
        let padded =
            checked_host_allocation_size(size, runner.min_host_pointer_alignment.max(4096))?;
        if runner.supports_direct_rebar() && self.rebar_wc.try_admit(size, false) {
            let rebar = self
                .alloc_rebar_direct(runner, 0, size)
                .map(|a| a.console_va);
            if let Ok(address) = rebar {
                return Ok(&self.allocations[&address]);
            }
            self.rebar_wc.release(size);
        }
        let charge = padded.saturating_mul(2);
        if self.mirror_diff && self.mirror_policy.try_admit(size, charge) {
            let mirrored = self
                .alloc_shadowed_mirror(runner, 0, size)
                .map(|a| a.console_va);
            if let Ok(address) = mirrored {
                self.allocations
                    .get_mut(&address)
                    .unwrap()
                    .shadow
                    .as_mut()
                    .unwrap()
                    .admission = Some((size, charge));
                return Ok(&self.allocations[&address]);
            }
            self.mirror_policy.release(size, charge);
        }
        self.xmem_alloc_identity(runner, 0, size)
    }

    /// Tier 1 (`XMemVirtualAlloc` -> Zero-Copy Host BDA):
    /// Allocates Windows `VirtualAlloc` RAM, imports it directly into Vulkan via
    /// `VK_EXT_external_memory_host`, and registers the console VA -> host BDA mapping.
    pub fn xmem_virtual_alloc_zero_copy(
        &mut self,
        runner: &ComputeRunner,
        console_va: u64,
        size: u64,
    ) -> Result<&UmaAllocation, GpuError> {
        let aligned_size = checked_host_allocation_size(size, runner.min_host_pointer_alignment)?;
        unsafe {
            let raw = os_alloc_host_pages(aligned_size as usize);
            if raw.is_null() {
                return Err(GpuError::NoDevice);
            }
            let buf = match runner.import_host_bda_buffer(raw, aligned_size) {
                Ok(buf) => buf,
                Err(e) => {
                    os_free_host_pages(raw, aligned_size as usize);
                    return Err(e);
                }
            };
            let host_bda = buf.bda;

            self.address_space.register(MemoryRegion {
                console_base: console_va,
                size: aligned_size,
                host_bda,
                kind: BackingKind::ZeroCopyHost,
                last_gpu_write_epoch: 0,
            });

            self.allocations.insert(
                console_va,
                UmaAllocation {
                    console_va,
                    size: aligned_size,
                    host_bda,
                    kind: BackingKind::ZeroCopyHost,
                    raw_host_ptr: Some(raw),
                    owns_host_pages: true,
                    buffer: buf,
                    shadow: None,
                },
            );
            self.index_bda(console_va);
        }
        Ok(&self.allocations[&console_va])
    }

    /// Tier 2 (Static / Read-Heavy Data -> `DEVICE_LOCAL` VRAM BDA Mirror):
    /// Allocates fast GDDR6 VRAM and uploads `initial_bytes` via GPU transfer so
    /// shaders read at full VRAM bandwidth instead of over PCIe.
    pub fn alloc_vram_mirror(
        &mut self,
        runner: &ComputeRunner,
        console_va: u64,
        initial_bytes: &[u8],
    ) -> Result<&UmaAllocation, GpuError> {
        let size = (initial_bytes.len() as u64).max(256).next_multiple_of(256);
        let buf = runner.alloc_vram_bda_buffer(size, initial_bytes)?;
        let host_bda = buf.bda;

        self.address_space.register(MemoryRegion {
            console_base: console_va,
            size,
            host_bda,
            kind: BackingKind::VramMirror,
            last_gpu_write_epoch: 0,
        });

        self.allocations.insert(
            console_va,
            UmaAllocation {
                console_va,
                size,
                host_bda,
                kind: BackingKind::VramMirror,
                raw_host_ptr: None,
                owns_host_pages: false,
                buffer: buf,
                shadow: None,
            },
        );
        self.index_bda(console_va);
        Ok(&self.allocations[&console_va])
    }

    /// Tier 2 with a title-visible host copy: the title reads and writes
    /// host pages (`cpu_ptr`), shaders read and write VRAM. Windows records
    /// the title's writes (`MEM_WRITE_WATCH`); [`Self::sync_mirrors`] uploads
    /// just those pages and [`Self::readback`] brings shader writes back.
    pub fn alloc_shadowed_mirror(
        &mut self,
        runner: &ComputeRunner,
        console_va: u64,
        size: u64,
    ) -> Result<&UmaAllocation, GpuError> {
        let align = runner.min_host_pointer_alignment.max(4096);
        let size = checked_host_allocation_size(size, align)?;
        let pages = WatchedPages::new(size as usize).ok_or(GpuError::HostMemory)?;
        let console_va = if console_va == 0 {
            pages.as_ptr() as u64
        } else {
            console_va
        };
        // SAFETY: the pages stay allocated as long as the import (both freed together).
        let host = unsafe { runner.import_host_bda_buffer(pages.as_ptr(), size)? };
        let vram = match runner.alloc_vram_bda_buffer(size, &[]) {
            Ok(v) => v,
            Err(e) => {
                runner.free_bda_buffer(host);
                return Err(e);
            }
        };
        // VRAM starts undefined; give it the (zeroed) host copy once.
        if let Err(e) = runner.copy_buffer_regions(host.buffer, vram.buffer, &[(0, 0, size)]) {
            runner.free_bda_buffer(host);
            runner.free_bda_buffer(vram);
            return Err(e);
        }
        pages.dirty_ranges(true);
        // A baseline is required for byte-granular merging of CPU and GPU writes.
        let baseline = match runner.alloc_vram_bda_buffer(size, &[]) {
            Ok(b) => b,
            Err(e) => {
                runner.free_bda_buffer(host);
                runner.free_bda_buffer(vram);
                return Err(e);
            }
        };
        if let Err(e) = runner.copy_buffer_regions(host.buffer, baseline.buffer, &[(0, 0, size)]) {
            runner.free_bda_buffer(baseline);
            runner.free_bda_buffer(host);
            runner.free_bda_buffer(vram);
            return Err(e);
        }
        crate::dirty_log::watch(console_va, size);
        self.address_space.register(MemoryRegion {
            console_base: console_va,
            size,
            host_bda: vram.bda,
            kind: BackingKind::VramMirror,
            last_gpu_write_epoch: 0,
        });
        self.allocations.insert(
            console_va,
            UmaAllocation {
                console_va,
                size,
                host_bda: vram.bda,
                kind: BackingKind::VramMirror,
                raw_host_ptr: None,
                owns_host_pages: false,
                buffer: vram,
                shadow: Some(Shadow {
                    pages: HostPages::Watched(pages),
                    host,
                    baseline: Some(baseline),
                    retry_upload: AtomicBool::new(false),
                    admission: None,
                    ownership: BufferOwnership::Shadowed,
                    synced_generation: AtomicU64::new(0),
                }),
            },
        );
        self.shadow_count += 1;
        self.index_bda(console_va);
        Ok(&self.allocations[&console_va])
    }

    /// Classifies a Tier-2 mirrored allocation's ownership to enable zero-watch
    /// or zero-readback fast paths on discrete PC GPUs. Returns `false` if no
    /// shadowed allocation exists at `console_va`.
    pub fn classify_allocation(&mut self, console_va: u64, ownership: BufferOwnership) -> bool {
        let Some(alloc) = self.allocations.get_mut(&console_va) else {
            return false;
        };
        let Some(shadow) = alloc.shadow.as_mut() else {
            return false;
        };
        shadow.ownership = ownership;
        if let BufferOwnership::Final { generation } = ownership {
            // Force a fresh upload if generation advanced.
            if shadow.synced_generation.load(Ordering::Relaxed) != generation {
                shadow.retry_upload.store(true, Ordering::Relaxed);
            }
        }
        true
    }

    /// Marks an allocation as immutable (`BufferOwnership::Final`) for `generation`.
    pub fn mark_final_generation(&mut self, console_va: u64, generation: u64) -> bool {
        self.classify_allocation(console_va, BufferOwnership::Final { generation })
    }

    /// Returns the current [`BufferOwnership`] for a shadowed allocation, if any.
    pub fn allocation_ownership(&self, console_va: u64) -> Option<BufferOwnership> {
        self.allocations
            .get(&console_va)
            .and_then(|a| a.shadow.as_ref())
            .map(|s| s.ownership)
    }

    /// Uploads every page the title wrote since the last pass into its
    /// mirror's VRAM copy. Run before GPU work that reads mirrors.
    pub fn sync_mirrors(&self, runner: &ComputeRunner) -> Result<SyncStats, GpuError> {
        let mut stats = SyncStats::default();
        let _gen = crate::memory_stack::mapping_gen();
        let full_sweep = self
            .heat_tracker
            .lock()
            .map(|mut h| {
                let full = h.next_submission_is_full_sweep();
                if full {
                    let _ = h.take_touched_spans();
                }
                full
            })
            .unwrap_or(true);
        // No mirrors, nothing below to copy (the walk was over every
        // allocation).
        if self.shadow_count == 0 {
            return Ok(stats);
        }
        for alloc in self.allocations.values() {
            let Some(shadow) = &alloc.shadow else {
                continue;
            };
            match shadow.ownership {
                BufferOwnership::GpuOwned => continue,
                BufferOwnership::Final { generation } => {
                    if shadow.synced_generation.load(Ordering::Relaxed) == generation
                        && !shadow.retry_upload.load(Ordering::Relaxed)
                    {
                        continue;
                    }
                }
                BufferOwnership::Shadowed | BufferOwnership::UploadOnly => {}
            }
            // Reset as we read: writes during the copy count for the next pass.
            let mut ranges = match shadow.ownership {
                BufferOwnership::Final { .. } => {
                    shadow.retry_upload.store(false, Ordering::Relaxed);
                    vec![(0, alloc.size as usize)]
                }
                _ => {
                    let mut r = shadow.pages.dirty_ranges(true);
                    if shadow.retry_upload.swap(false, Ordering::Relaxed) {
                        r = vec![(0, alloc.size as usize)];
                    }
                    r
                }
            };
            let use_baseline = shadow.ownership == BufferOwnership::Shadowed;
            let verify = self.verify_mirror_diff && use_baseline && shadow.baseline.is_some();
            if ranges.is_empty() && !verify {
                continue;
            }
            if !full_sweep {
                // Non-full sweep: all write-watched dirty pages are uploaded and
                // promoted to hot cards for subsequent mirror-compare passes.
            }
            for &(off, len) in &ranges {
                let va = alloc.console_va + off as u64;
                self.note_dirty_with_aliases(va, len as u64);
                if let Ok(mut heat) = self.heat_tracker.lock() {
                    heat.mark_touched(va, len as u64);
                }
            }
            let start = Instant::now();
            let moved = if use_baseline && let Some(baseline) = &shadow.baseline {
                diff_mirror(
                    runner,
                    alloc,
                    shadow,
                    baseline,
                    ranges.iter().map(|&(off, len)| (off as u64, len as u64)),
                    true,
                )
            } else {
                let regions: Vec<_> = ranges
                    .iter()
                    .map(|&(o, n)| (o as u64, o as u64, n as u64))
                    .collect();
                runner
                    .copy_buffer_regions(shadow.host.buffer, alloc.buffer.buffer, &regions)
                    .map(|()| regions.iter().map(|r| r.2).sum::<u64>())
            };
            self.sync_wait_ns
                .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if moved.is_err() {
                shadow.retry_upload.store(true, Ordering::Relaxed);
            }
            let mut moved = moved?;
            if let BufferOwnership::Final { generation } = shadow.ownership {
                shadow
                    .synced_generation
                    .store(generation, Ordering::Relaxed);
            }
            if use_baseline
                && let Some(baseline) = &shadow.baseline
                && verify
            {
                let scanned: u64 = ranges.iter().map(|&(_, len)| len as u64).sum();
                self.mirror_unmodified_bytes
                    .fetch_add(scanned.saturating_sub(moved), Ordering::Relaxed);
                // The baseline excludes GPU-only writes to live VRAM.
                ranges.sort_unstable();
                let mut end = 0;
                let complement = ranges
                    .iter()
                    .map(|&(off, len)| (off as u64, len as u64))
                    .chain([(alloc.size, 0)])
                    .filter_map(|(start, len)| {
                        let gap = (start > end).then(|| (end, start - end));
                        end = end.max(start + len);
                        gap
                    });
                let missed = diff_mirror(runner, alloc, shadow, baseline, complement, true)
                    .inspect_err(|_| shadow.retry_upload.store(true, Ordering::Relaxed))?;
                self.mirror_missed_bytes
                    .fetch_add(missed, Ordering::Relaxed);
                moved += missed;
            }
            self.upload_bytes.fetch_add(moved, Ordering::Relaxed);
            crate::perf::upload_bytes(moved);
            stats.ranges += ranges.len();
            stats.bytes += moved;
        }
        Ok(stats)
    }

    /// Immediately publishes host bytes to every overlapping mirrored allocation.
    /// Dirty tracking remains armed so other writes in the same page are merged later.
    pub fn publish_host_range(
        &self,
        runner: &ComputeRunner,
        console_va: u64,
        len: u64,
    ) -> Result<u64, GpuError> {
        let end = console_va.saturating_add(len);
        let mut moved = 0;
        if self.shadow_count == 0 {
            return Ok(moved);
        }
        for alloc in self.allocations.values() {
            let Some(shadow) = &alloc.shadow else {
                continue;
            };
            let start = console_va.max(alloc.console_va);
            let stop = end.min(alloc.console_va.saturating_add(alloc.size));
            if start >= stop {
                continue;
            }
            let offset = start - alloc.console_va;
            let bytes = stop - start;
            let region = [(offset, offset, bytes)];
            runner.deferrable(|| {
                runner.copy_buffer_regions(shadow.host.buffer, alloc.buffer.buffer, &region)
            })?;
            if let Some(baseline) = &shadow.baseline {
                if let Err(e) = runner.deferrable(|| {
                    runner.copy_buffer_regions(shadow.host.buffer, baseline.buffer, &region)
                }) {
                    shadow.retry_upload.store(true, Ordering::Relaxed);
                    return Err(e);
                }
            }
            self.note_dirty_with_aliases(start, bytes);
            self.lazy_readback
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .mark_materialized(start, bytes);
            moved += bytes;
        }
        Ok(moved)
    }

    /// Records a GPU-side write for demand-driven lazy readback tracking.
    pub fn record_gpu_write(&self, console_va: u64, len: u64, gpu_only: bool) -> bool {
        self.lazy_readback
            .lock()
            .map(|mut lr| lr.record_gpu_write(console_va, len, gpu_only))
            .unwrap_or(false)
    }

    /// Returns whether `[console_va, console_va + len)` has an unmaterialized GPU write.
    pub fn needs_lazy_materialize(&self, console_va: u64, len: u64) -> bool {
        self.lazy_readback
            .lock()
            .map(|lr| lr.needs_materialize(console_va, len))
            .unwrap_or(false)
    }

    /// Whether any live allocation has a Tier-2 VRAM shadow mirror.
    pub fn has_shadows(&self) -> bool {
        self.shadow_count > 0
    }

    /// Brings `len` bytes at `console_va`, written by shaders, back to the
    /// memory the title reads. Tier 1 needs nothing (it is the same memory);
    /// a shadowed mirror copies VRAM into its host pages. Returns bytes copied.
    pub fn readback(
        &self,
        runner: &ComputeRunner,
        console_va: u64,
        len: u64,
    ) -> Result<u64, GpuError> {
        if self.shadow_count == 0 {
            return Ok(0);
        }
        let Some((alloc, off)) = self.locate(console_va) else {
            return Ok(0);
        };
        let len = len.min(alloc.size - off);
        let Some(shadow) = &alloc.shadow else {
            if let Ok(mut pending) = self.lazy_readback.lock() {
                pending.mark_materialized(console_va, len);
            }
            return Ok(0);
        };
        let mut pending = self.lazy_readback.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(
            shadow.ownership,
            BufferOwnership::GpuOwned | BufferOwnership::UploadOnly
        ) {
            pending.mark_materialized(console_va, len);
            return Ok(0);
        }
        if len == 0 {
            return Ok(0);
        }
        let start = Instant::now();
        let moved = if let Some(baseline) = &shadow.baseline {
            diff_mirror(runner, alloc, shadow, baseline, [(off, len)], false)?
        } else {
            crate::watch::note("readback copy", console_va, len);
            runner.copy_buffer_regions(
                alloc.buffer.buffer,
                shadow.host.buffer,
                &[(off, off, len)],
            )?;
            shadow.pages.reset_range(off as usize, len as usize);
            len
        };
        pending.mark_materialized(console_va, len);
        drop(pending);

        self.sync_wait_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if moved > 0 {
            self.note_dirty_with_aliases(console_va, len);
        }
        self.readback_requested_bytes
            .fetch_add(len, Ordering::Relaxed);
        self.readback_bytes.fetch_add(moved, Ordering::Relaxed);
        crate::perf::readback_bytes(moved);
        Ok(moved)
    }

    /// Notify `dirty_log` for `[va, va + len)` and exact intra-page subranges
    /// of any other virtual views aliasing the same physical page(s), so placed
    /// textures cached under an aliased VA are invalidated.
    pub fn note_dirty_with_aliases(&self, va: u64, len: u64) {
        for (range_va, range_len) in self.address_space.aliased_subranges(va, len) {
            crate::dirty_log::note(range_va, range_len);
        }
    }

    /// Tier 3 (Aliased Render Target / UAV -> 64 KiB Sparse Tiles):
    /// Acquires pooled 64 KiB tile IDs for a console target address range.
    pub fn acquire_sparse_target_tiles(
        &mut self,
        console_va: u64,
        size_bytes: u64,
    ) -> Vec<(u64, TileId)> {
        self.sparse_pool.acquire_range(console_va, size_bytes)
    }

    /// Updates 64 KiB sparse tile mappings for a reserved resource range.
    /// When `unbind` is true, releases the mapped range back to the pool;
    /// otherwise acquires/aliases physical tiles in `SparseTilePool`.
    pub fn update_tile_mappings(
        &mut self,
        resource_va: u64,
        start_tile: u32,
        tile_count: u32,
        unbind: bool,
    ) -> usize {
        let Some(base) = resource_va.checked_add(u64::from(start_tile) * 65_536) else {
            return 0;
        };
        let bytes = u64::from(tile_count) * 65_536;
        if unbind {
            self.sparse_pool.release_range(base, bytes);
            0
        } else {
            self.sparse_pool.map_range(base, tile_count)
        }
    }

    pub fn update_heap_tile_mappings(
        &mut self,
        resource_va: u64,
        start_tile: u32,
        tile_count: u32,
        heap_va: u64,
        heap_start: u32,
        unbind: bool,
    ) -> usize {
        if unbind || heap_va == 0 {
            return self.update_tile_mappings(resource_va, start_tile, tile_count, unbind);
        }
        let Some(base) = resource_va.checked_add(u64::from(start_tile) * 65_536) else {
            return 0;
        };
        self.sparse_pool
            .map_heap_range(base, tile_count, heap_va, heap_start)
    }

    /// Copies sparse tile bindings from `src_va` to `dst_va` for `tile_count` 64 KiB tiles.
    pub fn copy_tile_mappings(&mut self, dst_va: u64, src_va: u64, tile_count: u32) -> usize {
        self.sparse_pool.copy_range(dst_va, src_va, tile_count)
    }

    /// Performs a GPU-side `vkCmdCopyBuffer` when both `src_va` and `dst_va`
    /// fall inside live UMA allocations. Returns `Ok(true)` if executed on the
    /// GPU, or `Ok(false)` if either address is not UMA-backed (caller falls
    /// back to host memory copy).
    pub fn gpu_copy_buffer(
        &self,
        runner: &ComputeRunner,
        dst_va: u64,
        src_va: u64,
        len: u64,
    ) -> Result<bool, GpuError> {
        if len == 0 || dst_va == src_va {
            return Ok(true);
        }
        // `vkCmdCopyBuffer` leaves a copy between overlapping ranges of one
        // memory undefined; done front to back in chunks it repeats the
        // source's start over the destination (title objects found filled
        // with one repeated 16-byte block in runs G2, G10 and G20). The
        // caller's CPU path reads the whole source before writing it.
        if dst_va < src_va.saturating_add(len) && src_va < dst_va.saturating_add(len) {
            static OVERLAPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OVERLAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                eprintln!(
                    "[strata-gpu] overlapping memory copy #{n}: {src_va:#x} -> {dst_va:#x}, {len:#x} bytes (copied on the CPU)"
                );
            }
            return Ok(false);
        }
        self.card_writes(runner, dst_va, len);
        self.copy_runs(runner, [(dst_va, src_va, len)])
    }

    /// Copies the rows of an image kept in memory on the GPU: `size` bytes
    /// at each `(destination, source)`. As [`Self::gpu_copy_buffer`], all or
    /// none: `Ok(false)` where a byte is not UMA-backed or `spans` (all the
    /// destinations, all the sources: start and end) overlap.
    pub fn gpu_copy_rows(
        &self,
        runner: &ComputeRunner,
        rows: impl IntoIterator<Item = (u64, u64)>,
        size: u64,
        [dst, src]: [(u64, u64); 2],
    ) -> Result<bool, GpuError> {
        if dst.0 < src.1 && src.0 < dst.1 {
            return Ok(false);
        }
        self.gpu_copy_runs(
            runner,
            rows.into_iter().map(|(d, s)| (d, s, size)),
            [dst, src],
        )
    }

    /// [`Self::gpu_copy_rows`] of pieces of any length: destination, source,
    /// bytes.
    pub fn gpu_copy_runs(
        &self,
        runner: &ComputeRunner,
        runs: impl IntoIterator<Item = (u64, u64, u64)>,
        [dst, src]: [(u64, u64); 2],
    ) -> Result<bool, GpuError> {
        if dst.0 < src.1 && src.0 < dst.1 {
            return Ok(false);
        }
        self.card_writes(runner, dst.0, dst.1 - dst.0);
        self.copy_runs(runner, runs)
    }

    /// A texture copy with a tiled side by one dispatch
    /// ([`crate::copy_tables`]): what it wrote, or `None` where it cannot be
    /// done so (nothing is done then).
    pub fn gpu_copy_tiled(
        &self,
        runner: &ComputeRunner,
        c: &crate::thin_list::TextureCopy,
        one: &crate::copy_tables::TiledCopy,
    ) -> Option<Result<(), GpuError>> {
        let [dst, src] = one.spans();
        // Each side in one piece at the card's addresses.
        let whole = |va: u64, (from, to): (u64, u64)| {
            let (start, len) = (va.checked_add(from)?, to - from);
            let (_, _, left) = self.buffer_for(start, len)?;
            (left >= len)
                .then(|| self.bda_of(start))
                .flatten()?
                .checked_sub(from)
        };
        let (d, s) = (whole(c.dst.va, dst)?, whole(c.src.va, src)?);
        let (at, len) = (c.dst.va + dst.0, dst.1 - dst.0);
        if at < c.src.va + src.1 && c.src.va + src.0 < at + len {
            return None;
        }
        self.card_writes(runner, at, len);
        Some(runner.copy_elements(d, s, one))
    }

    fn copy_runs(
        &self,
        runner: &ComputeRunner,
        runs: impl IntoIterator<Item = (u64, u64, u64)>,
    ) -> Result<bool, GpuError> {
        type Copies = (ash::vk::Buffer, ash::vk::Buffer, Vec<(u64, u64, u64)>);
        // Either range may run on from one imported buffer into the next. All
        // of it is found before any is recorded: the caller's CPU path, which
        // waits for the GPU, takes the whole copy or none.
        let mut parts: Vec<Copies> = Vec::with_capacity(2);
        for (dst_va, src_va, size) in runs {
            let mut done = 0;
            while done < size {
                let (Some((src, src_off, src_left)), Some((dst, dst_off, dst_left))) = (
                    self.buffer_for(src_va.saturating_add(done), size - done),
                    self.buffer_for(dst_va.saturating_add(done), size - done),
                ) else {
                    return Ok(false);
                };
                let n = (size - done).min(src_left).min(dst_left);
                if n == 0 {
                    return Ok(false);
                }
                done += n;
                match parts.last_mut() {
                    Some((s, d, regions)) if (*s, *d) == (src, dst) => match regions.last_mut() {
                        // Rows without a gap between them are one.
                        Some(r) if (r.0 + r.2, r.1 + r.2) == (src_off, dst_off) => r.2 += n,
                        _ => regions.push((src_off, dst_off, n)),
                    },
                    _ => parts.push((src, dst, vec![(src_off, dst_off, n)])),
                }
            }
        }
        let _as = crate::gpu_times::transfers_as("title copies");
        for (src, dst, regions) in &parts {
            runner.deferrable(|| runner.copy_buffer_regions(*src, *dst, regions))?;
        }
        Ok(true)
    }

    /// Performs a GPU-side `vkCmdFillBuffer` when `dst_va..dst_va+len` falls
    /// inside a live UMA allocation and is 4-byte aligned.
    pub fn gpu_fill_buffer(
        &self,
        runner: &ComputeRunner,
        dst_va: u64,
        len: u64,
        value: u32,
    ) -> Result<bool, GpuError> {
        if len == 0 {
            return Ok(true);
        }
        if dst_va % 4 != 0 || len % 4 != 0 {
            return Ok(false);
        }
        let Some((dst, dst_off)) = self.locate(dst_va) else {
            return Ok(false);
        };
        if dst_off.saturating_add(len) > dst.size {
            return Ok(false);
        }
        self.card_writes(runner, dst_va, len);
        // Where the GPU reads it: part of it may live on the card. The pieces
        // are of one range, so one wait does for all.
        let _as = crate::gpu_times::transfers_as("title fills");
        runner.copies_together(|| {
            let mut done = 0;
            while done < len {
                let Some((buffer, at, left)) = self.buffer_for(dst_va + done, len - done) else {
                    return Ok(false);
                };
                let n = left.min(len - done) & !3;
                if n == 0 {
                    return Ok(false);
                }
                runner.deferrable(|| runner.fill_buffer(buffer, at, n, value))?;
                done += n;
            }
            Ok(true)
        })
    }

    /// Performs a GPU-side 8-byte `vkCmdUpdateBuffer` when `dst_va..dst_va+8`
    /// falls inside a live UMA allocation and is 4-byte aligned.
    pub fn gpu_write_u64(
        &self,
        runner: &ComputeRunner,
        dst_va: u64,
        value: u64,
    ) -> Result<bool, GpuError> {
        if dst_va % 4 != 0 {
            return Ok(false);
        }
        let Some((dst, dst_off)) = self.locate(dst_va) else {
            return Ok(false);
        };
        if dst_off.saturating_add(8) > dst.size {
            return Ok(false);
        }
        self.card_writes(runner, dst_va, 8);
        // The title may wait for this value and read what was written before:
        // that goes to title memory first, and so does the value itself.
        runner.card_back_now()?;
        let Some((buffer, at, _)) = self.buffer_for(dst_va, 8).filter(|b| b.2 >= 8) else {
            return Ok(false);
        };
        // The title may take the value and put another there: it must not
        // count as something still to send back.
        let va = dst.console_va + dst_off;
        let reference = self.card().reference(va);
        // One wait for this label's writes: the reference is memory of its own,
        // and where the two others are the same memory they write one value.
        // The next label waits again, so labels land in the order written.
        let _as = crate::gpu_times::transfers_as("label writes");
        runner.copies_together(|| {
            runner.deferrable(|| runner.update_buffer_u64(buffer, at, value))?;
            if let Some((reference, at)) = reference {
                runner.deferrable(|| runner.update_buffer_u64(reference, at, value))?;
            }
            if buffer != dst.buffer.buffer {
                runner
                    .deferrable(|| runner.update_buffer_u64(dst.buffer.buffer, dst_off, value))?;
            }
            Ok(true)
        })
    }

    /// Tier 1 for `XMemVirtualAlloc`: the title runs natively and dereferences
    /// what it gets, so the console address *is* the host pointer (at
    /// `requested_va` when one is asked for and free; `None` if it is taken).
    pub fn xmem_alloc_identity(
        &mut self,
        runner: &ComputeRunner,
        requested_va: u64,
        size: u64,
    ) -> Result<&UmaAllocation, GpuError> {
        let aligned_size = checked_host_allocation_size(size, runner.min_host_pointer_alignment)?;
        let raw = if requested_va == 0 {
            os_alloc_clear_of_device(aligned_size as usize)
        } else {
            os_alloc_host_pages_at(requested_va, aligned_size as usize)
        };
        self.adopt_fresh_pages(runner, raw, aligned_size)
    }

    /// As [`Self::xmem_alloc_identity`] at an address the host picks, but one
    /// whose whole range lies at or below `highest` (`XMemVirtualAlloc`'s
    /// 32-bit memory: below 4 GiB). `Err` when no such range is free.
    pub fn xmem_alloc_identity_below(
        &mut self,
        runner: &ComputeRunner,
        highest: u64,
        size: u64,
    ) -> Result<&UmaAllocation, GpuError> {
        self.xmem_alloc_identity_in_range(runner, 0, highest, size, 0)
    }

    /// As [`Self::xmem_alloc_identity`] at an address the host picks within
    /// `[lowest, highest]` with optional power-of-two base `alignment`.
    pub fn xmem_alloc_identity_in_range(
        &mut self,
        runner: &ComputeRunner,
        lowest: u64,
        highest: u64,
        size: u64,
        alignment: usize,
    ) -> Result<&UmaAllocation, GpuError> {
        let aligned_size = checked_host_allocation_size(size, runner.min_host_pointer_alignment)?;
        let raw =
            os_alloc_host_pages_in_range(lowest, highest, aligned_size as usize, alignment, true);
        self.adopt_fresh_pages(runner, raw, aligned_size)
    }

    /// Imports and registers `raw` (committed here, `aligned_size` bytes, null
    /// when the host refused) as a Tier 1 allocation that owns its pages.
    fn adopt_fresh_pages(
        &mut self,
        runner: &ComputeRunner,
        raw: *mut u8,
        aligned_size: u64,
    ) -> Result<&UmaAllocation, GpuError> {
        if raw.is_null() {
            return Err(GpuError::HostMemory);
        }
        // SAFETY: freshly allocated, page aligned, freed with the allocation.
        let buf = match unsafe { runner.import_host_bda_buffer(raw, aligned_size) } {
            Ok(b) => b,
            Err(e) => {
                os_free_host_pages(raw, aligned_size as usize);
                return Err(e);
            }
        };
        let console_va = raw as u64;
        // A device range of its own, so that what shaders read of it can live
        // on the card as reservations' memory does ([`crate::card_home`]).
        // Without one the title's tables of its deformation networks (24 MiB,
        // read hundreds of times a frame) stayed in title memory (run G284).
        const WORTH: u64 = 1 << 20;
        let host_bda = if aligned_size >= WORTH
            && (console_va | aligned_size) % crate::card_home::BLOCK == 0
        {
            self.open_span(runner, console_va, aligned_size);
            self.show_in_span(runner, console_va, &buf)
        } else {
            buf.bda
        };
        self.address_space.register(MemoryRegion {
            console_base: console_va,
            size: aligned_size,
            host_bda,
            kind: BackingKind::ZeroCopyHost,
            last_gpu_write_epoch: 0,
        });
        self.allocations.insert(
            console_va,
            UmaAllocation {
                console_va,
                size: aligned_size,
                host_bda,
                kind: BackingKind::ZeroCopyHost,
                raw_host_ptr: Some(raw),
                owns_host_pages: true,
                buffer: buf,
                shadow: None,
            },
        );
        self.index_bda(console_va);
        Ok(&self.allocations[&console_va])
    }

    /// Tier 1 for one chunk of an `XMemVirtualAlloc` VA-only reservation: the
    /// caller has already committed `[host_ptr, host_ptr + size)` in place, so
    /// the console address stays the host pointer and is imported zero-copy.
    /// The reservation keeps owning the pages; freeing this releases only the
    /// Vulkan buffer.
    ///
    /// # Safety
    /// The range must be committed, readable and writable, and stay committed
    /// until this allocation is freed.
    pub unsafe fn xmem_import_committed_identity(
        &mut self,
        runner: &ComputeRunner,
        host_ptr: *mut u8,
        size: u64,
    ) -> Result<&UmaAllocation, GpuError> {
        let align = runner.min_host_pointer_alignment.max(4096);
        if host_ptr.is_null() || (host_ptr as u64) % align != 0 || size == 0 || size % align != 0 {
            return Err(GpuError::HostMemory);
        }
        // SAFETY: committed and aligned per the caller's contract.
        let buf = unsafe { runner.import_host_bda_buffer(host_ptr, size)? };
        let console_va = host_ptr as u64;
        let host_bda = self.show_in_span(runner, console_va, &buf);
        self.address_space.register(MemoryRegion {
            console_base: console_va,
            size,
            host_bda,
            kind: BackingKind::ZeroCopyHost,
            last_gpu_write_epoch: 0,
        });
        self.allocations.insert(
            console_va,
            UmaAllocation {
                console_va,
                size,
                host_bda,
                kind: BackingKind::ZeroCopyHost,
                raw_host_ptr: Some(host_ptr),
                owns_host_pages: false,
                buffer: buf,
                shadow: None,
            },
        );
        self.index_bda(console_va);
        crate::memory_stack::bump_mapping_gen();
        Ok(&self.allocations[&console_va])
    }

    /// Gives the reservation `[base, base + len)` one unbroken device range:
    /// chunks of it imported from now on are placed in that
    /// ([`crate::span`]). No effect when it has one, or on a device without.
    pub fn open_span(&mut self, runner: &ComputeRunner, base: u64, len: u64) {
        if runner.spans() {
            self.spans
                .entry(base)
                .or_insert_with(|| crate::span::Span::new(len));
        }
    }

    /// Ends the device range of the reservation at `base`, whose imports are
    /// all freed.
    pub fn close_span(&mut self, runner: &ComputeRunner, base: u64) {
        if let Some(span) = self.spans.remove(&base) {
            span.free(runner);
        }
    }

    /// Where the 64 KiB block at `va` is imported and shown, if it is title
    /// memory shown in a span.
    fn card_place(&self, va: u64) -> Option<crate::card_home::Place> {
        let (&start, a) = self.allocations.range(..=va).next_back()?;
        let offset = va - start;
        if a.host_bda == a.buffer.bda
            || a.kind != BackingKind::ZeroCopyHost
            || offset + crate::card_home::BLOCK > a.size
        {
            return None;
        }
        let (&base, span) = self.spans.range(..=va).next_back()?;
        let (buffer, span_offset, _) = span.buffer_at(va - base)?;
        Some(crate::card_home::Place {
            import: a.buffer.buffer,
            import_bda: a.buffer.bda + offset,
            memory: a.buffer.memory,
            offset,
            span: buffer,
            span_offset,
        })
    }

    fn card(&self) -> std::sync::MutexGuard<'_, crate::card_home::CardHome> {
        self.card.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A shader reads `[addr, addr + len)` (console or device address).
    pub fn card_reads(&self, addr: u64, len: u64) -> crate::card_home::Seen {
        match self.console_va_of(addr) {
            Some(va) => self.card().reads(va, len),
            None => Default::default(),
        }
    }

    /// The GPU is about to write there: into title memory, whatever of it
    /// lives on the card ([`crate::card_home`]).
    pub fn card_writes(&self, runner: &ComputeRunner, addr: u64, len: u64) {
        if let Some(va) = self.console_va_of(addr) {
            // Every write of the card passes here. (A larger one is a view of
            // a shader's, noted by its name.) The copies of texture rows were
            // not in the crash reports of runs G290 and G292.
            if len <= 1 << 20 {
                crate::watch::note("write on the card", va, len);
            }
            // Marks are kept by the address stored to: another one for the
            // same memory finds none.
            let marked = crate::card_back::names_marked();
            crate::card_back::naming_marked(marked && va == addr);
            self.card()
                .gpu_writes(runner, va, len, &|b| self.card_place(b));
            crate::card_back::naming_marked(marked);
        }
    }

    /// Between two command lists: the blocks to watch, if any. The caller
    /// watches them without this lock, then calls [`Self::card_apply`].
    pub fn card_plan(&self, runner: &ComputeRunner) -> Option<Vec<crate::card_home::Watch>> {
        self.card().plan(runner, &|b| self.card_place(b))
    }

    pub fn card_apply(
        &self,
        runner: &ComputeRunner,
        watched: Vec<(crate::card_home::Watch, crate::card_home::Watched)>,
    ) {
        self.card().apply(runner, watched, &|b| self.card_place(b));
    }

    /// The span holding `[va, va + size)` and the offset into it.
    fn span_at(&mut self, va: u64, size: u64) -> Option<(&mut crate::span::Span, u64)> {
        let (&base, span) = self.spans.range_mut(..=va).next_back()?;
        let off = va - base;
        (off.checked_add(size)? <= span.len).then_some((span, off))
    }

    /// The console VA a device address inside a span stands for, imported
    /// there or not.
    fn span_va(&self, addr: u64) -> Option<u64> {
        self.spans
            .iter()
            .find_map(|(base, s)| s.offset_of(addr).map(|off| base + off))
    }

    /// Shows `buf`, the import of `[va, va + size)`, in its reservation's span
    /// and returns the device address the title's memory has: its own when
    /// there is no span or the driver refuses.
    fn show_in_span(&mut self, runner: &ComputeRunner, va: u64, buf: &BdaBuffer) -> u64 {
        let mut title = Vec::new();
        match self.span_at(va, buf.size) {
            None => return buf.bda,
            Some((span, off)) if span.needs_part(off) => {
                title.extend(self.spans.iter().map(|(&b, s)| (b, s.len)));
                title.extend(self.allocations.values().map(|a| (a.console_va, a.size)));
                title.extend(crate::span::reserved());
            }
            Some(_) => {}
        }
        self.card()
            .forget(runner, va, buf.size, &|b| self.card_place(b));
        let Some((span, off)) = self.span_at(va, buf.size) else {
            return buf.bda;
        };
        match span.bind(runner, off, buf.size, Some(buf), &title) {
            Ok(bda) => bda,
            Err(e) => {
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    eprintln!(
                        "[strata-gpu] span: {va:#x}+{:#x} not bound ({e:?}): GPU buffers crossing out of it are broken",
                        buf.size
                    );
                }
                buf.bda
            }
        }
    }

    /// The Tier 1 import (title memory imported in place) covering `va`:
    /// its base and size.
    pub fn identity_import_at(&self, va: u64) -> Option<(u64, u64)> {
        let (&base, a) = self.allocations.range(..=va).next_back()?;
        (va < base + a.size
            && a.kind == BackingKind::ZeroCopyHost
            && !a.owns_host_pages
            && a.shadow.is_none()
            && a.raw_host_ptr == Some(base as *mut u8))
        .then_some((base, a.size))
    }

    /// Imports the Tier 1 range at `base` again: a page of it now shows other
    /// memory (a section view replaced what was there), and an import pins
    /// the memory it found. The old import is freed once GPU work using it
    /// is done.
    ///
    /// The new one must have the old one's device address: V#s, root
    /// arguments and pointers the title already holds were made from it. A
    /// driver gives it back once the old import is gone, but not while GPU
    /// work keeps that alive or after another allocation took it (RX 580:
    /// every import renewed with work pending moved, and nothing says so:
    /// shaders read freed memory). So it is asked for until it comes back.
    ///
    /// # Safety
    /// `base..base + size` is committed read/write memory that stays
    /// committed until this allocation is freed.
    pub unsafe fn reimport_identity(&mut self, runner: &ComputeRunner, base: u64) -> bool {
        if runner.is_device_lost() {
            return false;
        }
        let Some((base, size)) = self.identity_import_at(base) else {
            return false;
        };
        let was = self.bda_of(base);
        let _ = runner.wait_in_flight();
        // In a span the new import takes the old one's place at once.
        if self.span_at(base, size).is_some()
            && self.allocations[&base].host_bda != self.allocations[&base].buffer.bda
        {
            // SAFETY: the caller's contract.
            if let Ok(new) = unsafe { runner.import_host_bda_buffer(base as *mut u8, size) } {
                if Some(self.show_in_span(runner, base, &new)) == was
                    && let Some(a) = self.allocations.get_mut(&base)
                {
                    let old = std::mem::replace(&mut a.buffer, new);
                    runner.free_bda_buffer(old);
                    crate::memory_stack::bump_mapping_gen();
                    return true;
                }
                runner.free_bda_buffer(new);
            }
        }
        self.free_allocation(runner, base);
        // SAFETY: the caller's contract.
        match unsafe { self.xmem_import_committed_identity(runner, base as *mut u8, size) } {
            Ok(_) => {
                if self.bda_of(base) != was {
                    // SAFETY: the caller's contract.
                    unsafe { self.restore_address(runner, base, size, was) };
                }
                true
            }
            Err(e) => {
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    let lost = runner.is_device_lost();
                    eprintln!(
                        "[strata-gpu] reimport_identity({base:#x}, {size:#x}) failed (device_lost={lost}): {e:?}"
                    );
                }
                false
            }
        }
    }

    /// Imports `base` again until it has the device address `was`, keeping
    /// each miss until then so the driver offers another.
    ///
    /// # Safety
    /// As [`Self::reimport_identity`].
    unsafe fn restore_address(
        &mut self,
        runner: &ComputeRunner,
        base: u64,
        size: u64,
        was: Option<u64>,
    ) {
        const TRIES: usize = 8;
        let mut misses = Vec::new();
        for _ in 0..TRIES {
            if let Some(a) = self.allocations.remove(&base) {
                self.by_bda.remove(&a.host_bda);
                self.address_space.remove_region(base);
                misses.push(a);
            }
            // SAFETY: the caller's contract.
            let made =
                unsafe { self.xmem_import_committed_identity(runner, base as *mut u8, size) };
            if made.is_err() || self.bda_of(base) == was {
                break;
            }
        }
        // Refused (host memory to pin ran out): the last one made serves.
        if !self.allocations.contains_key(&base)
            && let Some(a) = misses.pop()
        {
            self.address_space.register(MemoryRegion {
                console_base: base,
                size,
                host_bda: a.host_bda,
                kind: BackingKind::ZeroCopyHost,
                last_gpu_write_epoch: 0,
            });
            self.allocations.insert(base, a);
            self.index_bda(base);
        }
        for a in misses {
            a.free(runner);
        }
        crate::memory_stack::bump_mapping_gen();
        let now = self.bda_of(base);
        if now != was {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                eprintln!(
                    "[strata-gpu] import at {base:#x} moved from {was:x?} to {now:x?}: views made before it are stale"
                );
            }
        }
    }

    /// Tier 2 for committed title memory at a fixed address (a chunk of an
    /// XMem reservation), which cannot be write-watched: shaders use a VRAM
    /// copy, and the title's writes are found by 64 KiB blocks left
    /// read-only (`guard_blocks`) and uploaded before GPU work. The title
    /// keeps its own pages (`cpu_ptr` is `host_ptr`); its owner releases them.
    /// Fails, leaving nothing behind, when no fault handler is installed,
    /// the mirror quota is spent or VRAM is short: use Tier 1 then.
    ///
    /// # Safety
    /// `host_ptr..+size` is committed read/write memory, aligned to 64 KiB
    /// and the host-import alignment, that stays committed until this
    /// allocation is freed.
    pub unsafe fn xmem_import_committed_guarded(
        &mut self,
        runner: &ComputeRunner,
        host_ptr: *mut u8,
        size: u64,
    ) -> Result<&UmaAllocation, GpuError> {
        let align = runner
            .min_host_pointer_alignment
            .max(crate::guard_blocks::BLOCK as u64);
        if host_ptr.is_null() || (host_ptr as u64) % align != 0 || size == 0 || size % 4096 != 0 {
            return Err(GpuError::HostMemory);
        }
        if !crate::guard_blocks::handler_ready()
            || !self.mirror_policy.try_admit(size, size.saturating_mul(2))
        {
            return Err(GpuError::HostMemory);
        }
        let release = |uma: &mut Self| uma.mirror_policy.release(size, size.saturating_mul(2));
        // SAFETY: committed and aligned per the caller's contract.
        let host = match unsafe { runner.import_host_bda_buffer(host_ptr, size) } {
            Ok(h) => h,
            Err(e) => {
                release(self);
                return Err(e);
            }
        };
        let vram = match runner.alloc_vram_bda_buffer(size, &[]) {
            Ok(v) => v,
            Err(e) => {
                runner.free_bda_buffer(host);
                release(self);
                return Err(e);
            }
        };
        let Some(range) = crate::guard_blocks::track(host_ptr as usize, size as usize) else {
            runner.free_bda_buffer(host);
            runner.free_bda_buffer(vram);
            release(self);
            return Err(GpuError::HostMemory);
        };
        let pages = HostPages::Guarded(range);
        // Arm every block before the first copy: a write during it counts.
        pages.dirty_ranges(true);
        if let Err(e) = runner.copy_buffer_regions(host.buffer, vram.buffer, &[(0, 0, size)]) {
            drop(pages);
            runner.free_bda_buffer(host);
            runner.free_bda_buffer(vram);
            release(self);
            return Err(e);
        }
        let baseline = match runner.alloc_vram_bda_buffer(size, &[]) {
            Ok(b) => b,
            Err(e) => {
                drop(pages);
                runner.free_bda_buffer(host);
                runner.free_bda_buffer(vram);
                release(self);
                return Err(e);
            }
        };
        if let Err(e) = runner.copy_buffer_regions(host.buffer, baseline.buffer, &[(0, 0, size)]) {
            runner.free_bda_buffer(baseline);
            drop(pages);
            runner.free_bda_buffer(host);
            runner.free_bda_buffer(vram);
            release(self);
            return Err(e);
        }
        let console_va = host_ptr as u64;
        crate::dirty_log::watch(console_va, size);
        self.address_space.register(MemoryRegion {
            console_base: console_va,
            size,
            host_bda: vram.bda,
            kind: BackingKind::VramMirror,
            last_gpu_write_epoch: 0,
        });
        self.allocations.insert(
            console_va,
            UmaAllocation {
                console_va,
                size,
                host_bda: vram.bda,
                kind: BackingKind::VramMirror,
                raw_host_ptr: Some(host_ptr),
                owns_host_pages: false,
                buffer: vram,
                shadow: Some(Shadow {
                    pages,
                    host,
                    baseline: Some(baseline),
                    retry_upload: AtomicBool::new(false),
                    admission: Some((size, size.saturating_mul(2))),
                    ownership: BufferOwnership::Shadowed,
                    synced_generation: AtomicU64::new(0),
                }),
            },
        );
        self.shadow_count += 1;
        self.index_bda(console_va);
        crate::memory_stack::bump_mapping_gen();
        Ok(&self.allocations[&console_va])
    }

    /// The CPU address of `console_va` (Tier 1 memory or a mirror's host copy).
    pub fn host_ptr(&self, console_va: u64) -> Option<*mut u8> {
        let a = self
            .allocations
            .values()
            .find(|a| console_va >= a.console_va && console_va < a.console_va + a.size)?;
        // SAFETY: the offset is inside the allocation.
        a.cpu_ptr()
            .map(|p| unsafe { p.add((console_va - a.console_va) as usize) })
    }

    /// The allocation an address falls in, whether it is a console VA (what
    /// the title's CPU code uses) or the 64-bit BDA the GPU sees (what
    /// `GetGPUVirtualAddress` hands out, and so what descriptors hold);
    /// with the address's offset into it.
    fn locate(&self, addr: u64) -> Option<(&UmaAllocation, u64)> {
        // A few below, not one: an allocation may sit inside a larger one.
        const NEAR: usize = 8;
        if addr >= self.va_min && addr < self.va_max {
            let hit = self
                .allocations
                .range(..=addr)
                .rev()
                .take(NEAR)
                .find(|(_, a)| addr < a.console_va + a.size)
                .map(|(_, a)| (a, addr - a.console_va));
            if hit.is_some() {
                return hit;
            }
        }
        let hit = if addr >= self.bda_min && addr < self.bda_max {
            self.by_bda
                .range(..=addr)
                .rev()
                .take(NEAR)
                .filter_map(|(_, va)| self.allocations.get(va))
                .find(|a| addr >= a.host_bda && addr < a.host_bda + a.size)
                .map(|a| (a, addr - a.host_bda))
        } else {
            None
        };
        if hit.is_none() {
            crate::pin_demand::missed(self.span_va(addr).unwrap_or(addr));
        }
        hit
    }

    /// Whether `addr` is a device address of a live allocation, and not a
    /// console VA. The two share one number space: the title reserves
    /// addresses above 4 GiB for itself and the driver places its buffers
    /// there too ([`TITLE_FROM`] keeps them apart), so code that takes `addr`
    /// for title memory has to ask first.
    pub fn is_device_address(&self, addr: u64) -> bool {
        self.locate(addr)
            .is_some_and(|(a, off)| a.console_va + off != addr)
    }

    /// An allocation whose console range shares numbers with the device range
    /// of another one: [`Self::locate`] then finds the wrong one for a device
    /// address, and a store through it lands in unrelated title memory.
    fn ambiguous_with(&self, a: &UmaAllocation) -> Option<(u64, u64)> {
        let meet = |a: u64, a_len: u64, b: u64, b_len: u64| {
            a < b.saturating_add(b_len) && b < a.saturating_add(a_len)
        };
        self.allocations
            .values()
            .find(|b| {
                b.console_va != a.console_va
                    && (meet(a.host_bda, a.size, b.console_va, b.size)
                        || meet(b.host_bda, b.size, a.console_va, a.size))
            })
            .map(|b| (b.console_va, b.host_bda))
    }

    /// Indexes the allocation at `console_va` by its BDA.
    fn index_bda(&mut self, console_va: u64) {
        if let Some(a) = self.allocations.get(&console_va) {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.load(std::sync::atomic::Ordering::Relaxed) < 16
                && let Some((va, bda)) = self.ambiguous_with(a)
            {
                SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                eprintln!(
                    "[strata-gpu] address clash: title {console_va:#x} (device {:#x})+{:#x} and title {va:#x} (device {bda:#x}) share numbers; device addresses there resolve to the wrong memory",
                    a.host_bda, a.size
                );
            }
            let (va_end, bda_end) = (
                console_va.saturating_add(a.size),
                a.host_bda.saturating_add(a.size),
            );
            let host_bda = a.host_bda;
            self.by_bda.insert(host_bda, console_va);
            self.va_min = self.va_min.min(console_va);
            self.va_max = self.va_max.max(va_end);
            self.bda_min = self.bda_min.min(host_bda);
            self.bda_max = self.bda_max.max(bda_end);
        }
    }

    /// The CPU address of the 64 KiB at `page` (a console VA or a GPU BDA), if
    /// every address there is found in one allocation without another view.
    pub fn plain_window(&self, page: u64) -> Option<u64> {
        const SIZE: u64 = 64 << 10;
        let (a, off) = self.locate(page)?;
        let (start, end) = (page - off, page.checked_add(SIZE)?);
        if off + SIZE > a.size {
            return None;
        }
        // Another one would be found first for part of it.
        let inner = if start == a.console_va {
            self.allocations.range(page + 1..end).next().is_some()
        } else {
            self.by_bda.range(page + 1..end).next().is_some()
                || self
                    .allocations
                    .range(..end)
                    .rev()
                    .take(8)
                    .any(|(_, x)| x.console_va + x.size > page)
        };
        if inner
            || self
                .address_space
                .has_secondary_view(a.console_va + off, SIZE)
        {
            return None;
        }
        Some(a.cpu_ptr()? as u64 + off)
    }

    /// The CPU address of `addr`, a console VA or a GPU BDA.
    pub fn host_ptr_any(&self, addr: u64) -> Option<*mut u8> {
        let (a, off) = self.locate(addr)?;
        // SAFETY: the offset is inside the allocation.
        a.cpu_ptr().map(|p| unsafe { p.add(off as usize) })
    }

    /// Resolves both the host CPU pointer and console VA of `addr` in a single
    /// O(log N) lookup.
    pub fn locate_host_and_cva(&self, addr: u64) -> Option<(Option<*mut u8>, u64)> {
        let (a, off) = self.locate(addr)?;
        // SAFETY: the offset is inside the allocation.
        let host = a.cpu_ptr().map(|p| unsafe { p.add(off as usize) });
        Some((host, a.console_va + off))
    }

    /// The GPU BDA of `addr`, a console VA or already a BDA.
    pub fn bda_of(&self, addr: u64) -> Option<u64> {
        let (a, off) = self.locate(addr)?;
        Some(a.host_bda + off)
    }

    /// The Vulkan buffer holding `addr` (console VA or BDA) and the offset
    /// into it: what fixed-function reads (index buffers, indirect
    /// arguments) bind directly, without a copy.
    pub fn buffer_at(&self, addr: u64) -> Option<(ash::vk::Buffer, u64, u64)> {
        self.buffer_for(addr, u64::MAX)
    }

    /// [`Self::buffer_at`] for a caller that uses no more than `want` bytes:
    /// the bytes left may be given short of the truth once they cover that.
    /// (Streamed memory is thousands of small allocations side by side. To
    /// walk them all for each piece of a copy was 16 % of the replay thread
    /// in run G320.)
    pub fn buffer_for(&self, addr: u64, want: u64) -> Option<(ash::vk::Buffer, u64, u64)> {
        let (a, off) = self.locate(addr)?;
        self.span_buffer(a, off, want)
            .or(Some((a.buffer.buffer, off, a.size - off)))
    }

    /// The span's buffer at `off` into `a`, when `a` is shown in one, with
    /// the bytes left before the first chunk not imported.
    fn span_buffer(
        &self,
        a: &UmaAllocation,
        off: u64,
        want: u64,
    ) -> Option<(ash::vk::Buffer, u64, u64)> {
        if a.host_bda == a.buffer.bda {
            return None;
        }
        let at = a.console_va + off;
        let (&base, span) = self.spans.range(..=at).next_back()?;
        let (buffer, offset, left) = span.buffer_at(at - base)?;
        let limit = at.saturating_add(left);
        let enough = limit.min(at.saturating_add(want));
        let mut end = a.console_va + a.size;
        for next in self.allocations.range(end..).map(|(_, n)| n) {
            if end >= enough
                || next.console_va != end
                || next.host_bda != a.host_bda + (end - a.console_va)
            {
                break;
            }
            end += next.size;
        }
        Some((buffer, offset, end.min(limit) - at))
    }

    /// The console VA of `addr` (a console VA or a GPU BDA).
    pub fn console_va_of(&self, addr: u64) -> Option<u64> {
        let (a, off) = self.locate(addr)?;
        Some(a.console_va + off)
    }

    /// Translate any console virtual address into its live 64-bit Vulkan BDA pointer.
    pub fn translate_va(&self, console_va: u64) -> Option<u64> {
        self.address_space.translate(console_va)
    }

    /// Free a single tracked allocation by console VA or host CPU pointer (`XMemFree`).
    pub fn free_allocation(&mut self, runner: &ComputeRunner, addr: u64) -> bool {
        let key = if self.allocations.contains_key(&addr) {
            Some(addr)
        } else {
            self.allocations
                .iter()
                .find(|(_, a)| a.cpu_ptr().map(|p| p as u64) == Some(addr))
                .map(|(&k, _)| k)
        };
        if let Some(k) = key
            && let Some(alloc) = self.allocations.remove(&k)
        {
            self.by_bda.remove(&alloc.host_bda);
            if let Some((logical, charge)) = alloc.shadow.as_ref().and_then(|s| s.admission) {
                self.mirror_policy.release(logical, charge);
            }
            if alloc.shadow.is_some() {
                self.shadow_count = self.shadow_count.saturating_sub(1);
                crate::dirty_log::unwatch(alloc.console_va);
            }
            self.address_space.remove_region(alloc.console_va);
            self.card()
                .forget(runner, alloc.console_va, alloc.size, &|b| {
                    self.card_place(b)
                });
            // Out of the span before its memory goes.
            if alloc.host_bda != alloc.buffer.bda
                && let Some((span, off)) = self.span_at(alloc.console_va, alloc.size)
            {
                let _ = runner.wait_in_flight();
                let _ = span.bind(runner, off, alloc.size, None, &[]);
            }
            if alloc.owns_host_pages {
                self.close_span(runner, alloc.console_va);
            }
            self.lazy_readback
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .mark_materialized(alloc.console_va, alloc.size);
            alloc.free(runner);
            crate::memory_stack::bump_mapping_gen();
            return true;
        }
        false
    }

    /// Free all tracked Vulkan buffers and host virtual memory blocks cleanly.
    pub fn destroy_all(&mut self, runner: &ComputeRunner) {
        self.card().destroy(runner);
        self.by_bda.clear();
        self.va_min = u64::MAX;
        self.va_max = 0;
        self.bda_min = u64::MAX;
        self.bda_max = 0;
        for (_, alloc) in std::mem::take(&mut self.allocations) {
            if let Some((logical, charge)) = alloc.shadow.as_ref().and_then(|s| s.admission) {
                self.mirror_policy.release(logical, charge);
            }
            if alloc.shadow.is_some() {
                self.shadow_count = self.shadow_count.saturating_sub(1);
                crate::dirty_log::unwatch(alloc.console_va);
            }
            alloc.free(runner);
        }
        for span in std::mem::take(&mut self.spans).into_values() {
            span.free(runner);
        }
        self.address_space = AddressSpace::new();
        *self
            .lazy_readback
            .get_mut()
            .unwrap_or_else(|e| e.into_inner()) = Default::default();
        crate::memory_stack::bump_mapping_gen();
    }
}

fn diff_mirror(
    runner: &ComputeRunner,
    allocation: &UmaAllocation,
    shadow: &Shadow,
    baseline: &BdaBuffer,
    ranges: impl IntoIterator<Item = (u64, u64)>,
    upload: bool,
) -> Result<u64, GpuError> {
    static SHADER: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    let shader = SHADER.get_or_init(|| {
        strata_runtime_shaders::MIRROR_DIFF_SPV
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    });
    const MAX_DISPATCHES: usize = 64;
    const MAX_BYTES: u64 = 64 << 20;
    let mut counter = runner.alloc_bda_buffer((MAX_DISPATCHES * 4) as u64)?;
    let counter_address = counter.bda;
    let result = (|| {
        let mut changed = 0;
        let mut batch = Vec::<([u8; 48], u32)>::with_capacity(MAX_DISPATCHES);
        let mut run = |batch: &mut Vec<([u8; 48], u32)>| -> Result<(), GpuError> {
            if batch.is_empty() {
                return Ok(());
            }
            unsafe {
                counter.as_mut_slice::<u32>(batch.len()).fill(0);
            }
            runner.dispatch_mirror_diff_batch(
                shader,
                batch
                    .iter()
                    .map(|(push, words)| (push.as_slice(), [words.div_ceil(64), 1, 1])),
            )?;
            changed += unsafe { counter.as_slice::<u32>(batch.len()) }
                .iter()
                .map(|&n| u64::from(n))
                .sum::<u64>();
            batch.clear();
            Ok(())
        };
        for (offset, len) in ranges {
            if !upload {
                crate::watch::note("mirror download", allocation.console_va + offset, len);
            }
            let mut done = 0;
            while done < len {
                let start = offset + done;
                let begin = start & !3;
                let first = (start - begin) as u32;
                let count = (len - done).min(MAX_BYTES - u64::from(first)) as u32;
                let words = (count + first).div_ceil(4);
                let mut push = [0u8; 48];
                for (dst, value) in push[..32].chunks_exact_mut(8).zip([
                    allocation.buffer.bda + begin,
                    shadow.host.bda + begin,
                    baseline.bda + begin,
                    counter_address + (batch.len() * 4) as u64,
                ]) {
                    dst.copy_from_slice(&value.to_le_bytes());
                }
                for (dst, value) in
                    push[32..]
                        .chunks_exact_mut(4)
                        .zip([words, first, count, u32::from(upload)])
                {
                    dst.copy_from_slice(&value.to_le_bytes());
                }
                batch.push((push, words));
                if batch.len() == MAX_DISPATCHES {
                    run(&mut batch)?;
                }
                done += u64::from(count);
            }
        }
        run(&mut batch)?;
        Ok(changed)
    })();
    runner.free_bda_buffer(counter);
    result
}

fn os_alloc_host_pages(size: usize) -> *mut u8 {
    #[cfg(windows)]
    unsafe {
        VirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_COMMIT_RESERVE,
            PAGE_READWRITE,
        ) as *mut u8
    }
    #[cfg(unix)]
    unsafe {
        unsafe extern "C" {
            fn mmap(
                addr: *mut core::ffi::c_void,
                length: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: isize,
            ) -> *mut core::ffi::c_void;
        }
        const PROT_READ_WRITE: i32 = 0x1 | 0x2;
        #[cfg(target_os = "linux")]
        const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
        #[cfg(not(target_os = "linux"))]
        const MAP_PRIVATE_ANON: i32 = 0x02 | 0x1000;
        let p = mmap(
            std::ptr::null_mut(),
            size,
            PROT_READ_WRITE,
            MAP_PRIVATE_ANON,
            -1,
            0,
        );
        if p as isize == -1 {
            std::ptr::null_mut()
        } else {
            p as *mut u8
        }
    }
}

/// Host pages (`MEM_COMMIT` when `commit`, else reserve-only `PAGE_NOACCESS`)
/// whose whole range ends at or below `highest`: `XMemVirtualAlloc`'s
/// 32-bit memory. Null when none is free (or off Windows). Reference: the
/// Reserves a contiguous spare region below 4 GiB (`STRATA_LOW_SPARE_MB`,
/// default 512 MiB, 0 disables) before GPU/driver initialization can fragment
/// the 32-bit address space. Released on demand when a below-4-GiB allocation
/// fails so the title's 32-bit graphics heap reservations succeed.
pub fn reserve_low_va_spare() {
    #[cfg(windows)]
    low_va::reserve_spare();
}

/// Releases any reserved below-4-GiB spare region, returning `true` if one was
/// held and freed.
pub fn release_low_va_spare() -> bool {
    #[cfg(windows)]
    {
        low_va::release_spare()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// console's 32-bit graphics memory is placed with `VirtualAlloc2` address
/// requirements.
pub fn os_alloc_host_pages_below(highest: u64, size: usize, commit: bool) -> *mut u8 {
    os_alloc_host_pages_below_aligned(highest, size, 0, commit)
}

/// Like [`os_alloc_host_pages_below`], with an optional power-of-two base `alignment`.
pub fn os_alloc_host_pages_below_aligned(
    highest: u64,
    size: usize,
    alignment: usize,
    commit: bool,
) -> *mut u8 {
    os_alloc_host_pages_in_range(0, highest, size, alignment, commit)
}

/// Like [`os_alloc_host_pages_below_aligned`], with an explicit `lowest` VA
/// bound (e.g. `1 << 32` to keep 64-bit pools out of the low 4 GiB).
pub fn os_alloc_host_pages_in_range(
    lowest: u64,
    highest: u64,
    size: usize,
    alignment: usize,
    commit: bool,
) -> *mut u8 {
    #[cfg(windows)]
    {
        low_va::alloc(lowest, highest, size, alignment, commit, false)
    }
    #[cfg(not(windows))]
    {
        let _ = (lowest, highest, size, alignment, commit);
        std::ptr::null_mut()
    }
}

/// As [`os_alloc_host_pages_in_range`], reserving one placeholder
/// (`MEM_RESERVE_PLACEHOLDER`) that views can replace piece by piece.
/// Committed allocations of [`os_alloc_host_pages_in_range`] record the
/// title's writes (`MEM_WRITE_WATCH`), for the runtime's texture watch.
pub static WRITE_WATCH_COMMITTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub fn os_reserve_placeholder_in_range(
    lowest: u64,
    highest: u64,
    size: usize,
    alignment: usize,
) -> *mut u8 {
    #[cfg(windows)]
    {
        low_va::alloc(lowest, highest, size, alignment, false, true)
    }
    #[cfg(not(windows))]
    {
        let _ = (lowest, highest, size, alignment);
        std::ptr::null_mut()
    }
}

#[cfg(windows)]
mod low_va {
    use std::ffi::c_void;
    use std::sync::Mutex;

    static LOW_SPARE: Mutex<usize> = Mutex::new(0);

    #[repr(C)]
    struct Requirements {
        lowest: *mut c_void,
        highest: *mut c_void,
        alignment: usize,
    }

    #[repr(C)]
    struct ExtendedParameter {
        type_and_reserved: u64,
        pointer: *mut c_void,
    }

    type VirtualAlloc2Fn = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        usize,
        u32,
        u32,
        *mut ExtendedParameter,
        u32,
    ) -> *mut c_void;

    unsafe extern "system" {
        fn GetModuleHandleA(name: *const i8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
        fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
    }

    fn resolve_va2() -> Option<VirtualAlloc2Fn> {
        // SAFETY: plain lookups of a documented export; the transmute matches
        // its documented signature.
        unsafe {
            let kb = GetModuleHandleA(c"kernelbase.dll".as_ptr());
            if kb.is_null() {
                return None;
            }
            let sym = GetProcAddress(kb, c"VirtualAlloc2".as_ptr());
            if sym.is_null() {
                return None;
            }
            Some(std::mem::transmute(sym))
        }
    }

    pub fn reserve_spare() {
        const MEM_RESERVE: u32 = 0x2000;
        const MEM_TOP_DOWN: u32 = 0x10_0000;
        const PAGE_NOACCESS: u32 = 0x01;
        const ADDRESS_REQUIREMENTS: u64 = 1;
        let mb = crate::envx::var("STRATA_LOW_SPARE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(512);
        if mb == 0 {
            return;
        }
        let mut slot = LOW_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if *slot != 0 {
            return;
        }
        let Some(va2) = resolve_va2() else {
            return;
        };
        let mut req = Requirements {
            lowest: 0x1_0000 as *mut c_void,
            highest: u32::MAX as usize as *mut c_void,
            alignment: 0,
        };
        let mut param = ExtendedParameter {
            type_and_reserved: ADDRESS_REQUIREMENTS,
            pointer: (&raw mut req).cast(),
        };
        // SAFETY: `param` points at `req`, both alive for the call; -1 is the
        // current-process pseudo handle.
        let at = unsafe {
            va2(
                -1isize as *mut c_void,
                std::ptr::null_mut(),
                mb << 20,
                MEM_RESERVE | MEM_TOP_DOWN,
                PAGE_NOACCESS,
                &mut param,
                1,
            )
        };
        if !at.is_null() {
            *slot = at as usize;
        }
    }

    pub fn release_spare() -> bool {
        const MEM_RELEASE: u32 = 0x8000;
        let mut slot = LOW_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if *slot == 0 {
            return false;
        }
        let base = *slot as *mut c_void;
        *slot = 0;
        // SAFETY: our own reservation from `reserve_spare`, nothing in it.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) != 0 }
    }

    pub fn alloc(
        lowest: u64,
        highest: u64,
        size: usize,
        alignment: usize,
        commit: bool,
        placeholder: bool,
    ) -> *mut u8 {
        const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const PAGE_NOACCESS: u32 = 0x01;
        const PAGE_READWRITE: u32 = 0x04;
        const ADDRESS_REQUIREMENTS: u64 = 1;
        if size == 0 || highest == 0 {
            return std::ptr::null_mut();
        }
        let Some(va2) = resolve_va2() else {
            return std::ptr::null_mut();
        };
        let mut req = Requirements {
            lowest: lowest as *mut c_void,
            highest: highest as *mut c_void,
            alignment,
        };
        let mut param = ExtendedParameter {
            type_and_reserved: ADDRESS_REQUIREMENTS,
            pointer: (&raw mut req).cast(),
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let (kind, protect) = if placeholder {
            (MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS)
        } else if commit {
            let watch = if super::WRITE_WATCH_COMMITTED.load(std::sync::atomic::Ordering::Relaxed) {
                MEM_WRITE_WATCH
            } else {
                0
            };
            (MEM_RESERVE | MEM_COMMIT | watch, PAGE_READWRITE)
        } else {
            (MEM_RESERVE, PAGE_NOACCESS)
        };
        // SAFETY: `param` points at `req`, both alive for the call; the
        // current-process pseudo handle is -1.
        let p = unsafe {
            va2(
                -1isize as *mut c_void,
                std::ptr::null_mut(),
                size,
                kind,
                protect,
                &mut param,
                1,
            )
        };
        if !p.is_null() {
            return p.cast();
        }
        if lowest < (1u64 << 32) && release_spare() {
            // SAFETY: retry once after releasing the below-4-GiB spare.
            return unsafe {
                va2(
                    -1isize as *mut c_void,
                    std::ptr::null_mut(),
                    size,
                    kind,
                    protect,
                    &mut param,
                    1,
                )
                .cast()
            };
        }
        std::ptr::null_mut()
    }
}

/// Where the title's 64-bit memory begins: above the numbers the driver gives
/// its device addresses. An RX 580 gave 0x3_0000_0000 to 0x9_e3a0_0000 so far;
/// with the main heap at 0x9_0000_0000, Strata's scratch arenas got device
/// addresses inside it, and lookups of those found the heap (run G256).
pub const TITLE_FROM: u64 = 0x10_0000_0000;
/// The title's main heap: its first 64-bit claim (runs G28-G39).
pub const MAIN_HEAP: std::ops::Range<u64> = TITLE_FROM..TITLE_FROM + 0x48a0_0000;

/// Host pages at an address of Strata's choice, for memory title and device
/// addresses are looked up beside: above the numbers the driver gives its
/// device addresses (0x3_0000_0000 to 0xf_ffff_ffff seen on an RX 580) and the
/// title's own windows (from 0x40_0000_0000). Placed by Windows, the scratch
/// arenas landed on the numbers of the title's descriptor heap: every
/// descriptor table then read as zeros, and no light pass ran (run G254).
fn os_alloc_clear_of_device(size: usize) -> *mut u8 {
    const FROM: u64 = 0x80_0000_0000;
    const TO: u64 = (1 << 40) - 1;
    let p = os_alloc_host_pages_in_range(FROM, TO, size, 0, true);
    if p.is_null() {
        os_alloc_host_pages(size)
    } else {
        p
    }
}

/// Host pages at `addr` (any address when 0).
fn os_alloc_host_pages_at(addr: u64, size: usize) -> *mut u8 {
    if addr == 0 {
        return os_alloc_host_pages(size);
    }
    #[cfg(windows)]
    // SAFETY: asks for a specific range; null if it is taken.
    unsafe {
        VirtualAlloc(
            addr as *mut core::ffi::c_void,
            size,
            MEM_COMMIT_RESERVE,
            PAGE_READWRITE,
        ) as *mut u8
    }
    #[cfg(not(windows))]
    {
        let _ = size;
        std::ptr::null_mut()
    }
}

fn os_free_host_pages(ptr: *mut u8, _size: usize) {
    #[cfg(windows)]
    unsafe {
        VirtualFree(ptr as *mut core::ffi::c_void, 0, MEM_RELEASE);
    }
    #[cfg(unix)]
    unsafe {
        unsafe extern "C" {
            fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
        }
        munmap(ptr as *mut core::ffi::c_void, _size);
    }
}

#[cfg(test)]
mod allocation_size_tests {
    use super::checked_host_allocation_size;

    #[test]
    fn host_allocation_sizes_are_checked_before_rounding() {
        assert_eq!(checked_host_allocation_size(0, 0).unwrap(), 4096);
        assert_eq!(checked_host_allocation_size(4097, 65536).unwrap(), 65536);
        assert!(checked_host_allocation_size(u64::MAX, 4096).is_err());
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn low_host_pages_lie_below_the_requested_ceiling() {
        let p = os_alloc_host_pages_below(u32::MAX as u64, 1 << 20, true);
        if p.is_null() {
            eprintln!("SKIPPED: no low address range free in this process");
            return;
        }
        assert!((p as u64) + (1 << 20) - 1 <= u32::MAX as u64, "{p:p}");
        // SAFETY: committed read/write just above.
        unsafe {
            p.write(0xAB);
            p.add((1 << 20) - 1).write(0xCD);
            assert_eq!(p.read(), 0xAB);
        }
        os_free_host_pages(p, 1 << 20);
        assert!(os_alloc_host_pages_below(0, 4096, true).is_null());
        assert!(os_alloc_host_pages_below(u32::MAX as u64, 0, true).is_null());
    }

    #[test]
    fn freeing_a_mirror_clears_translation_and_pending_readbacks_before_va_reuse() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut uma = UmaManager::new();
        let va = 0x9000_0000;
        let Ok(first) = uma.alloc_shadowed_mirror(&runner, va, 4096) else {
            return;
        };
        let bda = first.host_bda;
        assert_eq!(uma.translate_va(va + 8), Some(bda + 8));
        uma.record_gpu_write(va, 64, false);
        assert!(uma.needs_lazy_materialize(va, 64));
        assert!(uma.free_allocation(&runner, va));
        assert_eq!(uma.translate_va(va), None);
        assert!(!uma.needs_lazy_materialize(va, 64));
        let second = uma
            .alloc_shadowed_mirror(&runner, va, 4096)
            .unwrap()
            .host_bda;
        assert_eq!(uma.translate_va(va), Some(second));
        uma.destroy_all(&runner);
        assert_eq!(uma.translate_va(va), None);
    }

    #[test]
    fn mirror_oracle_recovers_bytes_missing_from_write_watch() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("SKIPPED mirror oracle: no Vulkan device");
            return;
        };
        if runner.min_host_pointer_alignment == 0 {
            eprintln!("SKIPPED mirror oracle: no VK_EXT_external_memory_host");
            return;
        }
        let mut uma = UmaManager::new();
        uma.mirror_diff = true;
        uma.verify_mirror_diff = true;
        let allocation = uma
            .alloc_shadowed_mirror(&runner, 0x9000_0000, 1 << 20)
            .unwrap();
        let shadow = allocation.shadow.as_ref().unwrap();
        assert!(shadow.baseline.is_some());
        unsafe { *shadow.pages.as_ptr().add(4097) = 0xa5 };
        // Model a missed journal entry while keeping the actual CPU bytes.
        assert!(!shadow.pages.dirty_ranges(true).is_empty());
        let buffer = allocation.buffer.buffer;
        assert_eq!(uma.sync_mirrors(&runner).unwrap().bytes, 1);
        assert_eq!(uma.transfer_stats().mirror_missed_bytes, 1);
        let staging = runner.alloc_bda_buffer(4).unwrap();
        runner
            .copy_buffer_regions(buffer, staging.buffer, &[(4096, 0, 4)])
            .unwrap();
        assert_eq!(unsafe { staging.as_slice::<u8>(4) }, [0, 0xa5, 0, 0]);
        assert_eq!(uma.sync_mirrors(&runner).unwrap().bytes, 0);
        runner.free_bda_buffer(staging);
        uma.destroy_all(&runner);
    }

    #[test]
    fn a_device_address_is_told_from_title_memory() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("SKIPPED device address: no Vulkan device");
            return;
        };
        if runner.min_host_pointer_alignment == 0 {
            eprintln!("SKIPPED device address: no VK_EXT_external_memory_host");
            return;
        }
        let mut uma = UmaManager::new();
        let va = 0x9000_0000;
        let bda = uma
            .alloc_shadowed_mirror(&runner, va, 1 << 20)
            .unwrap()
            .host_bda;
        assert!(uma.is_device_address(bda + 0x100));
        assert!(!uma.is_device_address(va + 0x100));
        assert!(!uma.is_device_address(0x7_0000_1234_0000));
        assert!(uma.ambiguous_with(&uma.allocations[&va]).is_none());
        // Title memory at the very numbers of that buffer's device address.
        uma.alloc_shadowed_mirror(&runner, bda, 1 << 20).unwrap();
        assert_eq!(
            uma.ambiguous_with(&uma.allocations[&va]).map(|c| c.0),
            Some(bda)
        );
        uma.destroy_all(&runner);
    }

    #[test]
    fn sparse_gpu_readback_preserves_pending_cpu_bytes_in_the_same_word() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("SKIPPED mirror_diff: no Vulkan device");
            return;
        };
        if runner.min_host_pointer_alignment == 0 {
            eprintln!("SKIPPED mirror_diff: no VK_EXT_external_memory_host");
            return;
        }
        let mut uma = UmaManager::new();
        uma.mirror_diff = true;
        let addr = 0x9000_0000;
        let allocation = uma
            .alloc_shadowed_mirror(&runner, addr, 1024 * 1024)
            .unwrap();
        assert!(allocation.shadow.as_ref().unwrap().baseline.is_some());
        let cpu = allocation.cpu_ptr().unwrap();
        let vram = allocation.buffer.buffer;
        let mut upload = runner.alloc_bda_buffer(4).unwrap();
        unsafe {
            *cpu = 99;
            *cpu.add(3) = 88;
            upload
                .as_mut_slice::<u8>(4)
                .copy_from_slice(&[11, 22, 33, 44]);
        }
        runner
            .copy_buffer_regions(upload.buffer, vram, &[(0, 0, 4)])
            .unwrap();
        assert_eq!(uma.readback(&runner, addr + 1, 2).unwrap(), 2);
        assert_eq!(uma.readback(&runner, addr, 1024 * 1024).unwrap(), 0);
        assert_eq!(
            unsafe { std::slice::from_raw_parts(cpu, 4) },
            [99, 22, 33, 88]
        );
        assert_eq!(uma.sync_mirrors(&runner).unwrap().bytes, 2);
        runner
            .copy_buffer_regions(vram, upload.buffer, &[(0, 0, 4)])
            .unwrap();
        assert_eq!(unsafe { upload.as_slice::<u8>(4) }, [99, 22, 33, 88]);
        assert_eq!(uma.transfer_stats().readback_bytes, 2);
        runner.free_bda_buffer(upload);
        uma.destroy_all(&runner);
    }

    /// Runs the indirect clamp over one draw at the device address `cmd`:
    /// the shader reads and writes its first two dwords.
    fn clamp_at(runner: &ComputeRunner, cmd: u64) {
        let mut entry = runner.alloc_bda_buffer(16).unwrap();
        // SAFETY: 16 host-visible bytes, no GPU work pending on them.
        unsafe {
            entry.as_mut_slice::<u64>(2)[0] = cmd;
            entry.as_mut_slice::<u32>(4)[2..4].copy_from_slice(&[64, 2]);
        }
        let mut push = [0u8; 16];
        push[..8].copy_from_slice(&entry.bda.to_le_bytes());
        push[8..12].copy_from_slice(&1u32.to_le_bytes());
        let spv: Vec<u32> = strata_runtime_shaders::CLAMP_INDIRECT_SPV
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        runner.dispatch_spirv(&spv, &push, [1, 1, 1]).unwrap();
        runner.free_bda_buffer(entry);
    }

    #[test]
    fn a_gpu_store_crosses_from_one_chunk_into_the_next() {
        const CHUNK: u64 = 2 << 20;
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if runner.min_host_pointer_alignment == 0 || !runner.spans() {
            eprintln!("skipped: no sparse buffers or host imports");
            return;
        }
        let host = os_alloc_host_pages(3 * CHUNK as usize);
        assert!(!host.is_null());
        let base = host as u64;
        let mut uma = UmaManager::new();
        uma.open_span(&runner, base, 3 * CHUNK);
        // Imported out of order, as a title touches its memory.
        for i in [2, 0, 1] {
            // SAFETY: committed above, freed after `destroy_all`.
            unsafe {
                uma.xmem_import_committed_identity(&runner, (base + i * CHUNK) as *mut u8, CHUNK)
            }
            .unwrap();
        }
        let gpu = uma.bda_of(base).unwrap();
        for i in 1..3 {
            assert_eq!(uma.bda_of(base + i * CHUNK), Some(gpu + i * CHUNK));
        }
        assert_eq!(uma.console_va_of(gpu + CHUNK + 8), Some(base + CHUNK + 8));

        // The draw's first dword ends chunk 0 and its second starts chunk 1.
        let cross = |va: u64| (va - 4) as *mut [u32; 4];
        let check = |uma: &UmaManager, va: u64| {
            // SAFETY: inside the three chunks; the dispatch has finished.
            unsafe { cross(va).write_volatile([91, 8, 7, 11]) };
            clamp_at(&runner, uma.bda_of(va - 4).unwrap());
            assert_eq!(unsafe { cross(va).read_volatile() }, [64, 2, 7, 11]);
        };
        check(&uma, base + CHUNK);
        check(&uma, base + 2 * CHUNK);

        // Fixed-function reads and copies see it unbroken too.
        assert_eq!(uma.buffer_at(base + 8).unwrap().2, 3 * CHUNK - 8);
        // SAFETY: inside the three chunks.
        unsafe { cross(base + CHUNK).write_volatile([1, 2, 3, 4]) };
        assert!(
            uma.gpu_copy_buffer(&runner, base + 2 * CHUNK - 4, base + CHUNK - 4, 16)
                .unwrap()
        );
        runner.wait_in_flight().unwrap();
        assert_eq!(
            unsafe { cross(base + 2 * CHUNK).read_volatile() },
            [1, 2, 3, 4]
        );

        // A renewed import keeps its address and still joins its neighbours.
        // SAFETY: the range stays committed.
        assert!(unsafe { uma.reimport_identity(&runner, base + CHUNK) });
        assert_eq!(uma.bda_of(base + CHUNK), Some(gpu + CHUNK));
        check(&uma, base + CHUNK);
        check(&uma, base + 2 * CHUNK);

        // With the next chunk gone, the store past the end goes nowhere.
        assert!(uma.free_allocation(&runner, base + CHUNK));
        // SAFETY: as above.
        unsafe { cross(base + CHUNK).write_volatile([91, 8, 7, 11]) };
        clamp_at(&runner, gpu + CHUNK - 4);
        assert_eq!(
            unsafe { cross(base + CHUNK).read_volatile() },
            [0, 8, 7, 11],
            "the instance count reads 0, and the shader zeroes such a draw"
        );
        assert!(!runner.is_device_lost());

        assert!(uma.free_allocation(&runner, base));
        assert!(uma.free_allocation(&runner, base + 2 * CHUNK));
        uma.close_span(&runner, base);
        uma.destroy_all(&runner);
        os_free_host_pages(host, 3 * CHUNK as usize);
    }

    /// The changes told are the process's: tests of them take turns.
    fn one_card_home() -> std::sync::MutexGuard<'static, ()> {
        static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Title memory shaders read moves to the card, and what the title or the
    /// GPU writes is still seen by both.
    #[test]
    fn blocks_live_on_the_card_and_see_every_write() {
        let _turn = one_card_home();
        use crate::card_home::{BLOCK, changed};
        const LEN: u64 = 2 << 20;
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if runner.min_host_pointer_alignment == 0 || !runner.spans() {
            eprintln!("skipped: no sparse buffers or host imports");
            return;
        }
        let host = os_alloc_host_pages(LEN as usize);
        assert!(!host.is_null());
        let base = host as u64;
        let mut uma = UmaManager::new();
        uma.open_span(&runner, base, LEN);
        // SAFETY: committed above, freed after `destroy_all`.
        unsafe { uma.xmem_import_committed_identity(&runner, host, LEN) }.unwrap();
        let block = base + 3 * BLOCK;
        // SAFETY: inside the import; no work of the test runs meanwhile.
        let put = |at: u64, v: u32| unsafe { (at as *mut u32).write_volatile(v) };
        let get = |at: u64| unsafe { (at as *const u32).read_volatile() };
        for i in 0..LEN / 4 {
            put(base + 4 * i, i as u32);
        }
        let mut out = runner.alloc_bda_buffer(16).unwrap();
        // What the GPU reads at a title address.
        let mut seen = |uma: &UmaManager, va: u64| {
            let (buffer, at, _) = uma.buffer_at(va).unwrap();
            runner
                .copy_buffer_regions(buffer, out.buffer, &[(at, 0, 4)])
                .unwrap();
            runner.flush_batch().unwrap();
            runner.wait_in_flight().unwrap();
            // SAFETY: the copy has finished.
            let read = unsafe { out.as_mut_slice::<u32>(1) };
            read[0]
        };
        let tick = |uma: &UmaManager| {
            if let Some(w) = uma.card_plan(&runner) {
                uma.card_apply(
                    &runner,
                    w.into_iter().map(|w| (w, Some(Vec::new()))).collect(),
                );
            }
            runner.flush_batch().unwrap();
        };
        // Read for a while: moved. A write nobody tells of is not seen then,
        // which says where the GPU reads.
        let address = uma.bda_of(block);
        let settle = |uma: &UmaManager| {
            for _ in 0..80 {
                uma.card_reads(block + 100, 64);
                tick(uma);
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        };
        settle(&uma);
        put(block, 7);
        assert_eq!(seen(&uma, block), (3 * BLOCK / 4) as u32, "not on the card");
        assert_eq!(uma.bda_of(block), address);
        assert_eq!(seen(&uma, block - 4), (3 * BLOCK / 4) as u32 - 1);
        assert_eq!(seen(&uma, block + BLOCK), (4 * BLOCK / 4) as u32);

        // Told of, it is there before the next work.
        changed(block + 8);
        tick(&uma);
        assert_eq!(seen(&uma, block), 7);
        put(block, 8);
        assert_eq!(seen(&uma, block), 7, "still on the card");

        // A write of the GPU stays on the card and goes to title memory too,
        // without what the CPU wrote there meanwhile.
        assert!(uma.gpu_fill_buffer(&runner, block + 4, 4, 99).unwrap());
        runner.flush_batch().unwrap();
        assert_eq!((get(block), get(block + 4)), (8, 99));
        assert_eq!((seen(&uma, block), seen(&uma, block + 4)), (7, 99));
        changed(block);
        tick(&uma);
        assert_eq!((seen(&uma, block), seen(&uma, block + 4)), (8, 99));
        assert_eq!((get(block), get(block + 4)), (8, 99));

        // The import goes while a block of it is on the card.
        let other = base + 10 * BLOCK;
        for _ in 0..80 {
            uma.card_reads(other, 4);
            tick(&uma);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        put(other, 1);
        assert_ne!(seen(&uma, other), 1, "not on the card");
        // SAFETY: the range stays committed.
        assert!(unsafe { uma.reimport_identity(&runner, base) });
        assert_eq!(uma.bda_of(block), address);
        assert_eq!(seen(&uma, other), 1);

        assert!(!runner.is_device_lost());
        runner.free_bda_buffer(out);
        uma.destroy_all(&runner);
        os_free_host_pages(host, LEN as usize);
    }

    /// Blocks the CPU and the GPU both write all the time, to words beside
    /// each other, come to live on the card; neither side ever misses or
    /// undoes a write of the other, wherever a block is.
    #[test]
    fn blocks_shaders_write_live_on_the_card() {
        blocks_written_by_both(false);
    }

    /// The same where the first half is memory only the card uses: what it
    /// wrote there is in title memory once somebody asks or the block leaves.
    #[test]
    fn what_only_the_card_uses_stays_there_until_asked_for() {
        blocks_written_by_both(true);
    }

    fn blocks_written_by_both(quiet: bool) {
        let _turn = one_card_home();
        let _ranges = crate::card_only::ONE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        use crate::card_home::{BLOCK, changed};
        const LEN: u64 = 2 << 20;
        const BLOCKS: u64 = LEN / BLOCK;
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if runner.min_host_pointer_alignment == 0 || !runner.spans() {
            eprintln!("skipped: no sparse buffers or host imports");
            return;
        }
        let host = os_alloc_host_pages(LEN as usize);
        assert!(!host.is_null());
        let base = host as u64;
        let mut uma = UmaManager::new();
        uma.open_span(&runner, base, LEN);
        // SAFETY: committed above, freed after `destroy_all`.
        unsafe { uma.xmem_import_committed_identity(&runner, host, LEN) }.unwrap();
        let words = (LEN / 4) as usize;
        if quiet {
            crate::card_only::take(base, LEN / 2);
        }
        let (mut behind, mut most_owed) = (0u32, 0);
        let mut model = vec![0u32; words];
        let mut out = runner.alloc_bda_buffer(LEN).unwrap();
        let mut seed = 0x9e37_79b9u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            u64::from(seed)
        };
        let begun = std::time::Instant::now();
        let (mut rounds, mut on_card) = (0u32, 0);
        while begun.elapsed() < std::time::Duration::from_secs(9) {
            rounds += 1;
            let batch = runner.open_batch_always();
            for _ in 0..1 + next() % 3 {
                for block in 0..BLOCKS {
                    uma.card_reads(base + block * BLOCK, BLOCK);
                }
                if let Some(w) = uma.card_plan(&runner) {
                    uma.card_apply(
                        &runner,
                        w.into_iter().map(|w| (w, Some(Vec::new()))).collect(),
                    );
                }
                for _ in 0..next() % 12 {
                    let (word, v) = ((next() % (words as u64)) as usize, next() as u32);
                    let at = base + word as u64 * 4;
                    match next() % 8 {
                        // The title: even words. Told before it is made, as a
                        // page fault does.
                        0..=2 => {
                            let at = at & !7;
                            changed(at);
                            // SAFETY: inside the import; the GPU writes odd
                            // words only.
                            unsafe { (at as *mut u32).write_volatile(v) };
                            model[word & !1] = v;
                        }
                        // The GPU: odd ones, a view of all of it named as
                        // the title's shaders have.
                        3..=5 => {
                            uma.card_writes(&runner, base, LEN);
                            assert!(uma.gpu_fill_buffer(&runner, at | 4, 4, v).unwrap());
                            model[word | 1] = v;
                        }
                        // From one place to another.
                        6 => {
                            let to = (next() % (words as u64)) as usize | 1;
                            let from = word | 1;
                            let [d, s] = [to, from].map(|w| base + w as u64 * 4);
                            if to != from {
                                assert!(uma.gpu_copy_buffer(&runner, d, s, 4).unwrap());
                                model[to] = model[from];
                            }
                        }
                        // Sent in between.
                        _ => runner.flush_batch_async().unwrap(),
                    }
                }
            }
            drop(batch);
            runner.flush_batch().unwrap();
            // SAFETY: nothing runs.
            let title = unsafe { std::slice::from_raw_parts(host.cast::<u32>(), words) };
            most_owed = most_owed.max(runner.owing_counts().1);
            // Now and then somebody reads a block of the card's own.
            let asked = (next() % 97) as usize;
            if quiet && (asked as u64) < BLOCKS / 4 {
                let at = base + asked as u64 * BLOCK;
                runner.bring_back(at, BLOCK).unwrap();
                let first = asked * (BLOCK / 4) as usize;
                let block = first..first + (BLOCK / 4) as usize;
                assert_eq!(title[block.clone()], model[block], "asked for {asked}");
            }
            // What the CPU wrote is there always; what the card did, but where
            // it is owed.
            let owed = |i: usize| quiet && i < words / 2 && i % 2 == 1;
            behind += u32::from((0..words).any(|i| owed(i) && title[i] != model[i]));
            let wrong = (0..words).find(|&i| !owed(i) && title[i] != model[i]);
            assert_eq!(wrong, None, "title memory, round {rounds}");
            // Every write told of is on the card with the next look.
            if let Some(w) = uma.card_plan(&runner) {
                uma.card_apply(
                    &runner,
                    w.into_iter().map(|w| (w, Some(Vec::new()))).collect(),
                );
            }
            let (buffer, at, left) = uma.buffer_at(base).unwrap();
            assert!(left >= LEN);
            runner
                .copy_buffer_regions(buffer, out.buffer, &[(at, 0, LEN)])
                .unwrap();
            runner.flush_batch().unwrap();
            // SAFETY: the copy is done.
            let card = unsafe { out.as_mut_slice::<u32>(words) };
            let wrong = (0..words).find(|&i| card[i] != model[i]);
            assert_eq!(wrong, None, "what the GPU reads, round {rounds}");
            on_card = on_card.max(runner.blocks_owned());
        }
        assert_eq!(on_card as u64, BLOCKS, "not on the card in {rounds} rounds");
        eprintln!("{rounds} rounds, in {behind} of them title memory was behind");
        assert_eq!(quiet, behind != 0);
        assert_eq!(quiet, most_owed != 0);
        // Its import may go at any time, and leaves title memory whole.
        assert!(uma.gpu_fill_buffer(&runner, base + 4, 4, 1234).unwrap());
        // SAFETY: the range stays committed.
        assert!(unsafe { uma.reimport_identity(&runner, base) });
        // SAFETY: nothing runs.
        assert_eq!(unsafe { ((base + 4) as *const u32).read_volatile() }, 1234);
        model[1] = 1234;
        // SAFETY: as above.
        let title = unsafe { std::slice::from_raw_parts(host.cast::<u32>(), words) };
        assert_eq!((0..words).find(|&i| title[i] != model[i]), None, "left");
        crate::card_only::give_back(base);
        assert_eq!(runner.owing_counts().1, 0);
        assert_eq!(runner.blocks_owned(), 0);
        assert!(!runner.is_device_lost());
        runner.free_bda_buffer(out);
        uma.destroy_all(&runner);
        os_free_host_pages(host, LEN as usize);
    }

    /// The title may read what the GPU wrote as soon as a label written after
    /// it is there, though the batch still runs.
    #[test]
    fn a_label_comes_after_what_was_written_before_it() {
        let _turn = one_card_home();
        use crate::card_home::BLOCK;
        const LEN: u64 = 2 << 20;
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if runner.min_host_pointer_alignment == 0 || !runner.spans() {
            eprintln!("skipped: no sparse buffers or host imports");
            return;
        }
        let host = os_alloc_host_pages(LEN as usize);
        assert!(!host.is_null());
        let base = host as u64;
        let mut uma = UmaManager::new();
        uma.open_span(&runner, base, LEN);
        // SAFETY: committed above, freed after `destroy_all`.
        unsafe { uma.xmem_import_committed_identity(&runner, host, LEN) }.unwrap();
        let (data, label) = (base, base + 4 * BLOCK);
        // SAFETY: inside the import.
        let get = |at: u64| unsafe { (at as *const u32).read_volatile() };
        for i in 0..80u32 {
            uma.card_reads(data, BLOCK);
            uma.card_reads(label, 8);
            if let Some(w) = uma.card_plan(&runner) {
                uma.card_apply(
                    &runner,
                    w.into_iter().map(|w| (w, Some(Vec::new()))).collect(),
                );
            }
            assert!(uma.gpu_fill_buffer(&runner, data, BLOCK, i).unwrap());
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert_ne!(runner.blocks_owned(), 0, "not on the card");
        let batch = runner.open_batch_always();
        for v in 100..140u32 {
            assert!(uma.gpu_fill_buffer(&runner, data, BLOCK, v).unwrap());
            assert!(uma.gpu_write_u64(&runner, label, u64::from(v)).unwrap());
            // More work behind it, all in one batch.
            for _ in 0..20 {
                assert!(
                    uma.gpu_fill_buffer(&runner, base + 8 * BLOCK, 8 * BLOCK, v)
                        .unwrap()
                );
            }
            runner.flush_batch_async().unwrap();
            let begun = std::time::Instant::now();
            while get(label) != v {
                assert!(
                    begun.elapsed() < std::time::Duration::from_secs(5),
                    "no label"
                );
                std::hint::spin_loop();
            }
            assert_eq!((get(data), get(data + BLOCK - 4)), (v, v));
        }
        drop(batch);
        runner.flush_batch().unwrap();
        assert!(!runner.is_device_lost());
        uma.destroy_all(&runner);
        os_free_host_pages(host, LEN as usize);
    }

    #[test]
    fn a_gpu_copy_runs_on_into_the_next_buffer() {
        const CHUNK: u64 = 2 << 20;
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if runner.min_host_pointer_alignment == 0 {
            eprintln!("skipped: no host imports");
            return;
        }
        let host = os_alloc_host_pages(5 * CHUNK as usize);
        assert!(!host.is_null());
        let base = host as u64;
        let mut uma = UmaManager::new();
        // Each its own buffer: no span over them. The fifth stays out.
        for i in 0..4 {
            // SAFETY: committed above, freed after `destroy_all`.
            unsafe {
                uma.xmem_import_committed_identity(&runner, (base + i * CHUNK) as *mut u8, CHUNK)
            }
            .unwrap();
        }
        let words = (CHUNK / 4) as usize;
        // SAFETY: the committed range, no GPU work on it yet.
        let mem = unsafe { std::slice::from_raw_parts_mut(host.cast::<u32>(), 5 * words) };
        for (i, w) in mem.iter_mut().enumerate() {
            *w = i as u32;
        }
        // The source crosses at one place, the destination at another.
        let (src, dst) = (CHUNK / 2, 2 * CHUNK + CHUNK / 4);
        assert!(
            uma.gpu_copy_buffer(&runner, base + dst, base + src, CHUNK)
                .unwrap()
        );
        runner.flush_batch().unwrap();
        runner.wait_in_flight().unwrap();
        let (s, d) = ((src / 4) as usize, (dst / 4) as usize);
        assert!((0..words).all(|i| mem[d + i] == (s + i) as u32));
        assert_eq!(
            (mem[d - 1], mem[d + words]),
            ((d - 1) as u32, (d + words) as u32)
        );
        // Part of it out of the GPU's reach: none is copied.
        assert!(
            !uma.gpu_copy_buffer(&runner, base + 4 * CHUNK - 64, base, 128)
                .unwrap()
        );
        assert_eq!(mem[4 * words - 16], (4 * words - 16) as u32);
        uma.destroy_all(&runner);
        os_free_host_pages(host, 5 * CHUNK as usize);
    }

    /// A linear block into a tiled texture, in a span of many allocations side
    /// by side as streamed memory is: one dispatch writes what the copy's
    /// pieces do. Says how long both take (`--nocapture`).
    #[test]
    fn a_tiled_copy_within_a_span_writes_what_its_pieces_do() {
        use crate::thin_list::{Surface, TextureCopy, Tiling};
        const CHUNK: u64 = 256 << 10;
        const N: u64 = 128;
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if runner.min_host_pointer_alignment == 0 {
            eprintln!("skipped: no host imports");
            return;
        }
        let host = os_alloc_host_pages((N * CHUNK) as usize);
        assert!(!host.is_null());
        let base = host as u64;
        let mut uma = UmaManager::new();
        uma.open_span(&runner, base, N * CHUNK);
        for i in 0..N {
            // SAFETY: committed above, freed after `destroy_all`.
            unsafe {
                uma.xmem_import_committed_identity(&runner, (base + i * CHUNK) as *mut u8, CHUNK)
            }
            .unwrap();
        }
        let words = (N * CHUNK / 4) as usize;
        let at = |va: u64, tiling: Option<Tiling>| Surface {
            va,
            row_pitch: 4096,
            slice_pitch: 1 << 20,
            bpe: 16,
            tiling,
        };
        let c = TextureCopy {
            dst: at(
                base + (8 << 20),
                Some(Tiling {
                    mode: 5,
                    three_d: false,
                    width: 1024,
                    height: 1024,
                    depth: 1,
                    mips: 11,
                    block: 4,
                    level: 0,
                    slice: 0,
                }),
            ),
            dst_origin: [0; 3],
            src: at(base + (1 << 20), None),
            src_origin: [0; 3],
            extent: [256, 256, 1],
        };
        let fill = || {
            // SAFETY: the committed range, no GPU work on it at the time.
            let mem = unsafe { std::slice::from_raw_parts_mut(host.cast::<u32>(), words) };
            for (i, w) in mem.iter_mut().enumerate() {
                *w = i as u32 ^ 0x5a00_0000;
            }
        };
        let mut results = Vec::new();
        for by_pieces in [true, false, false] {
            fill();
            let start = std::time::Instant::now();
            let batch = runner.open_batch_always();
            if by_pieces {
                let runs = c.runs().unwrap();
                let span = |f: fn(&(u64, u64, u64)) -> u64| {
                    let from = runs.iter().map(f).min().unwrap();
                    (from, runs.iter().map(|r| f(r) + r.2).max().unwrap())
                };
                let spans = [span(|r| r.0), span(|r| r.1)];
                assert!(
                    uma.gpu_copy_runs(&runner, runs.iter().copied(), spans)
                        .unwrap()
                );
            } else {
                uma.gpu_copy_tiled(&runner, &c, &runner.tiled_copy(&c).unwrap())
                    .expect("one dispatch")
                    .unwrap();
            }
            let recorded = start.elapsed();
            drop(batch);
            runner.flush_batch().unwrap();
            runner.wait_in_flight().unwrap();
            eprintln!(
                "{}: recorded in {recorded:?}, done after {:?}",
                if by_pieces { "pieces" } else { "one dispatch" },
                start.elapsed()
            );
            // SAFETY: the work is done.
            results.push(unsafe { std::slice::from_raw_parts(host.cast::<u32>(), words) }.to_vec());
        }
        assert!(results[0] == results[1] && results[0] == results[2]);
        let moved = (0..words)
            .filter(|&i| results[1][i] != i as u32 ^ 0x5a00_0000)
            .count();
        assert_eq!(moved, 256 * 256 * 4);
        uma.destroy_all(&runner);
        os_free_host_pages(host, (N * CHUNK) as usize);
    }

    /// The size and chunking of a title's main heap, imported while the GPU
    /// is busy: `cargo test -p strata-gpu --lib span_of_a_main_heap -- --ignored --nocapture`.
    #[test]
    #[ignore = "pins 1 GiB; a measurement"]
    fn span_of_a_main_heap() {
        const CHUNK: u64 = 16 << 20;
        const N: u64 = 64;
        let runner = ComputeRunner::new().unwrap();
        let host = os_alloc_host_pages((N * CHUNK) as usize);
        assert!(!host.is_null());
        let base = host as u64;
        let mut uma = UmaManager::new();
        uma.open_span(&runner, base, N * CHUNK);
        let t = std::time::Instant::now();
        let mut worst = std::time::Duration::ZERO;
        for i in 0..N {
            let one = std::time::Instant::now();
            // SAFETY: committed above, freed after `destroy_all`.
            unsafe {
                uma.xmem_import_committed_identity(&runner, (base + i * CHUNK) as *mut u8, CHUNK)
            }
            .unwrap();
            worst = worst.max(one.elapsed());
            if i == N / 2 {
                eprintln!("{} imports in {:?}, worst {worst:?}", i + 1, t.elapsed());
            }
        }
        eprintln!("{N} imports in {:?}, worst {worst:?}", t.elapsed());
        let (_, _, left) = uma.buffer_at(base).unwrap();
        assert_eq!(left, N * CHUNK);
        let t = std::time::Instant::now();
        uma.destroy_all(&runner);
        eprintln!("freed in {:?}", t.elapsed());
        os_free_host_pages(host, (N * CHUNK) as usize);
    }

    #[test]
    fn direct_mirror_free_does_not_release_another_mirrors_quota() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        if runner.min_host_pointer_alignment == 0 {
            return;
        }
        let mut uma = UmaManager::new();
        uma.mirror_diff = true;
        let logical = 64 * 1024 + 1;
        let expected =
            checked_host_allocation_size(logical, runner.min_host_pointer_alignment.max(4096))
                .unwrap()
                * 2;
        let booked = uma.allocate_resource(&runner, logical).unwrap().console_va;
        assert_eq!(uma.mirror_policy.used_bytes(), expected);
        let direct = uma
            .alloc_shadowed_mirror(&runner, 0x9000_0000, 64 * 1024)
            .unwrap()
            .console_va;
        assert!(uma.free_allocation(&runner, direct));
        assert_eq!(uma.mirror_policy.used_bytes(), expected);
        assert!(uma.free_allocation(&runner, booked));
        assert_eq!(uma.mirror_policy.used_bytes(), 0);
        uma.destroy_all(&runner);
    }

    #[test]
    fn explicit_host_publish_preserves_adjacent_gpu_bytes_on_dirty_resync() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let mut uma = UmaManager::new();
        let addr = 0x9000_0000;
        let Ok(allocation) = uma.alloc_shadowed_mirror(&runner, addr, 4096) else {
            return;
        };
        let cpu = allocation.cpu_ptr().unwrap();
        let vram = allocation.buffer.buffer;
        let mut staging = runner.alloc_bda_buffer(4).unwrap();
        unsafe {
            staging
                .as_mut_slice::<u8>(4)
                .copy_from_slice(&[10, 20, 30, 40]);
        }
        runner
            .copy_buffer_regions(staging.buffer, vram, &[(0, 0, 4)])
            .unwrap();
        unsafe {
            *cpu.add(1) = 77;
        }
        assert_eq!(uma.publish_host_range(&runner, addr + 1, 1).unwrap(), 1);
        uma.sync_mirrors(&runner).unwrap();
        runner
            .copy_buffer_regions(vram, staging.buffer, &[(0, 0, 4)])
            .unwrap();
        assert_eq!(unsafe { staging.as_slice::<u8>(4) }, [10, 77, 30, 40]);
        runner.free_bda_buffer(staging);
        uma.destroy_all(&runner);
    }

    #[cfg(windows)]
    #[test]
    fn guarded_mirror_uploads_written_blocks_and_forgets_its_readback() {
        use crate::guard_blocks::BLOCK;
        unsafe extern "system" {
            fn VirtualAlloc(
                addr: *mut std::ffi::c_void,
                size: usize,
                kind: u32,
                prot: u32,
            ) -> *mut std::ffi::c_void;
            fn VirtualFree(addr: *mut std::ffi::c_void, size: usize, kind: u32) -> i32;
        }
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        if runner.min_host_pointer_alignment == 0 {
            eprintln!("no VK_EXT_external_memory_host: skipped");
            return;
        }
        let _handler = crate::guard_blocks::test_support::install();
        let size = 4 * BLOCK;
        let cpu = unsafe { VirtualAlloc(std::ptr::null_mut(), size, 0x3000, 0x04) } as *mut u8;
        assert!(!cpu.is_null());
        let mut uma = UmaManager::new();
        let alloc =
            unsafe { uma.xmem_import_committed_guarded(&runner, cpu, size as u64) }.unwrap();
        assert_eq!(alloc.kind, BackingKind::VramMirror);
        assert_eq!(alloc.cpu_ptr(), Some(cpu));
        let vram = alloc.buffer.buffer;
        assert_eq!(
            uma.sync_mirrors(&runner).unwrap().bytes,
            0,
            "armed at import"
        );

        unsafe { cpu.add(BLOCK + 5).write_volatile(0x5a) };
        assert_eq!(uma.sync_mirrors(&runner).unwrap().bytes, 1);
        let mut staging = runner.alloc_bda_buffer(8).unwrap();
        runner
            .copy_buffer_regions(vram, staging.buffer, &[(BLOCK as u64, 0, 8)])
            .unwrap();
        assert_eq!(unsafe { staging.as_slice::<u8>(8) }[5], 0x5a);
        assert_eq!(uma.sync_mirrors(&runner).unwrap().bytes, 0);

        // A shader's write comes back and is not taken for the title's.
        unsafe { staging.as_mut_slice::<u8>(8).fill(0x77) };
        runner
            .copy_buffer_regions(staging.buffer, vram, &[(0, 2 * BLOCK as u64, 8)])
            .unwrap();
        uma.readback(&runner, cpu as u64, size as u64).unwrap();
        assert_eq!(unsafe { cpu.add(2 * BLOCK).read_volatile() }, 0x77);
        assert_eq!(uma.sync_mirrors(&runner).unwrap().bytes, 0);

        runner.free_bda_buffer(staging);
        uma.destroy_all(&runner);
        unsafe { VirtualFree(cpu.cast(), 0, 0x8000) };
    }

    #[test]
    fn shadowed_mirror_uploads_dirty_pages_and_reads_back() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        let mut uma = UmaManager::new();
        let Ok(alloc) = uma.alloc_shadowed_mirror(&runner, 0x9000_0000, 4 * 4096) else {
            eprintln!("no VK_EXT_external_memory_host: skipped");
            return;
        };
        let cpu = alloc.cpu_ptr().unwrap();
        assert_eq!(
            uma.sync_mirrors(&runner).unwrap(),
            SyncStats::default(),
            "nothing written yet"
        );

        unsafe {
            *cpu = 0xAB;
            *cpu.add(2 * 4096 + 7) = 0xCD;
        }
        let stats = uma.sync_mirrors(&runner).unwrap();
        assert_eq!(
            stats,
            SyncStats {
                ranges: 2,
                bytes: 2
            }
        );

        // Pending CPU writes survive readback and are uploaded on the next pass.
        unsafe {
            *cpu = 0x11;
            *cpu.add(2 * 4096 + 7) = 0x22;
        }
        assert_eq!(uma.readback(&runner, 0x9000_0000, 4 * 4096).unwrap(), 0);
        assert_eq!(unsafe { (*cpu, *cpu.add(2 * 4096 + 7)) }, (0x11, 0x22));
        assert_eq!(uma.sync_mirrors(&runner).unwrap().bytes, 2);
        assert_eq!(
            uma.readback(&runner, 0x1234, 16).unwrap(),
            0,
            "unknown address"
        );
        assert_eq!(
            uma.host_ptr(0x9000_0000 + 4096),
            Some(unsafe { cpu.add(4096) })
        );

        let ident = uma.xmem_alloc_identity(&runner, 0, 8192).unwrap();
        // Not on numbers the driver gives device addresses.
        assert!(
            ident.console_va >= 0x80_0000_0000,
            "{:#x}",
            ident.console_va
        );
        let (va, ptr) = (ident.console_va, ident.cpu_ptr().unwrap());
        assert_eq!(va, ptr as u64, "the title's pointer is the host pointer");
        assert_eq!(uma.host_ptr(va + 8), Some(unsafe { ptr.add(8) }));
        uma.destroy_all(&runner);
    }
}

impl Default for UmaManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Top-down 8 GiB spare VA window reserved in `[4 GiB, 2^37)` at startup so
/// large title heap reservations can release it and retry if host VA becomes
/// fragmented.
#[derive(Debug)]
pub struct SpareVaWindow {
    ptr: *mut u8,
    size: usize,
}

unsafe impl Send for SpareVaWindow {}
unsafe impl Sync for SpareVaWindow {}

impl SpareVaWindow {
    pub const DEFAULT_BYTES: usize = 8 * 1024 * 1024 * 1024;

    /// Attempts to reserve up to `bytes` of VA space top-down in `[4 GiB, 128 GiB)`
    /// via `VirtualAlloc2` on Windows, falling back to `VirtualAlloc(MEM_TOP_DOWN)`.
    pub fn reserve(bytes: usize) -> Self {
        #[cfg(windows)]
        {
            if let Some((ptr, size)) =
                reserve_va_range_win(bytes, 4u64 * 1024 * 1024 * 1024, (1u64 << 37) - 1, true)
            {
                return Self { ptr, size };
            }
            const MEM_RESERVE: u32 = 0x0000_2000;
            const MEM_TOP_DOWN: u32 = 0x0010_0000;
            const PAGE_NOACCESS: u32 = 0x01;
            unsafe extern "system" {
                fn VirtualAlloc(
                    lp_address: *mut std::ffi::c_void,
                    dw_size: usize,
                    fl_allocation_type: u32,
                    fl_protect: u32,
                ) -> *mut std::ffi::c_void;
            }
            let mut try_size = bytes;
            while try_size >= 64 * 1024 * 1024 {
                let p = unsafe {
                    VirtualAlloc(
                        std::ptr::null_mut(),
                        try_size,
                        MEM_RESERVE | MEM_TOP_DOWN,
                        PAGE_NOACCESS,
                    )
                };
                if !p.is_null() {
                    return Self {
                        ptr: p as *mut u8,
                        size: try_size,
                    };
                }
                try_size /= 2;
            }
        }
        let _ = bytes;
        Self {
            ptr: std::ptr::null_mut(),
            size: 0,
        }
    }

    pub fn reserved_bytes(&self) -> usize {
        self.size
    }

    /// Releases the reserved VA window so a failing large title heap reservation can retry.
    pub fn release(&mut self) -> bool {
        if self.ptr.is_null() || self.size == 0 {
            return false;
        }
        #[cfg(windows)]
        {
            const MEM_RELEASE: u32 = 0x0000_8000;
            unsafe extern "system" {
                fn VirtualFree(
                    lp_address: *mut std::ffi::c_void,
                    dw_size: usize,
                    dw_free_type: u32,
                ) -> i32;
            }
            unsafe {
                VirtualFree(self.ptr as *mut std::ffi::c_void, 0, MEM_RELEASE);
            }
        }
        self.ptr = std::ptr::null_mut();
        self.size = 0;
        true
    }
}

impl Drop for SpareVaWindow {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(windows)]
fn reserve_va_range_win(
    bytes: usize,
    lowest: u64,
    highest: u64,
    top_down: bool,
) -> Option<(*mut u8, usize)> {
    const MEM_RESERVE: u32 = 0x0000_2000;
    const MEM_TOP_DOWN: u32 = 0x0010_0000;
    const PAGE_NOACCESS: u32 = 0x01;
    const MEM_EXTENDED_PARAMETER_ADDRESS_REQUIREMENTS: u64 = 1;

    #[repr(C)]
    struct MemAddressRequirements {
        lowest_starting_address: *mut std::ffi::c_void,
        highest_ending_address: *mut std::ffi::c_void,
        alignment: usize,
    }

    #[repr(C)]
    struct MemExtendedParameter {
        type_and_reserved: u64,
        pointer: *mut std::ffi::c_void,
    }

    type VirtualAlloc2Fn = unsafe extern "system" fn(
        process: *mut std::ffi::c_void,
        base_address: *mut std::ffi::c_void,
        size: usize,
        allocation_type: u32,
        page_protection: u32,
        extended_parameters: *mut MemExtendedParameter,
        parameter_count: u32,
    ) -> *mut std::ffi::c_void;

    unsafe extern "system" {
        fn GetModuleHandleA(lp_module_name: *const i8) -> *mut std::ffi::c_void;
        fn GetProcAddress(
            h_module: *mut std::ffi::c_void,
            lp_proc_name: *const i8,
        ) -> *mut std::ffi::c_void;
    }

    let kb = unsafe { GetModuleHandleA(c"kernelbase.dll".as_ptr()) };
    if kb.is_null() {
        return None;
    }
    let sym = unsafe { GetProcAddress(kb, c"VirtualAlloc2".as_ptr()) };
    if sym.is_null() {
        return None;
    }
    let va2: VirtualAlloc2Fn = unsafe { std::mem::transmute(sym) };
    let mut req = MemAddressRequirements {
        lowest_starting_address: lowest as *mut std::ffi::c_void,
        highest_ending_address: highest as *mut std::ffi::c_void,
        alignment: 0,
    };
    let mut param = MemExtendedParameter {
        type_and_reserved: MEM_EXTENDED_PARAMETER_ADDRESS_REQUIREMENTS,
        pointer: (&mut req as *mut MemAddressRequirements).cast(),
    };
    let flags = MEM_RESERVE | if top_down { MEM_TOP_DOWN } else { 0 };
    let min_size = bytes.min(64 * 1024 * 1024).max(64 * 1024);
    let mut try_size = bytes;
    while try_size >= min_size {
        let p = unsafe {
            va2(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                try_size,
                flags,
                PAGE_NOACCESS,
                &mut param,
                1,
            )
        };
        if !p.is_null() {
            return Some((p as *mut u8, try_size));
        }
        try_size /= 2;
    }
    None
}

/// Reserves an isolated host arena above the 40-bit console VA ceiling
/// (`[1 << 40, 1 << 47)`) via `VirtualAlloc2` (falling back to `[1 << 37, 1 << 40)`
/// on systems with restricted user-mode VA) so host allocations never fragment
/// title VA space.
pub fn reserve_above_40bit_host_arena(bytes: usize) -> Option<*mut u8> {
    #[cfg(windows)]
    {
        // Passing 0 for `highest` tells VirtualAlloc2 to allow any address up to
        // `lpMaximumApplicationAddress` (~0x7FFFFFFEFFFF on x64 Windows).
        reserve_va_range_win(bytes, 1u64 << 40, 0, false)
            .or_else(|| reserve_va_range_win(bytes, 1u64 << 37, (1u64 << 40) - 1, false))
            .map(|(p, _)| p)
    }
    #[cfg(not(windows))]
    {
        let _ = bytes;
        None
    }
}

/// RAII bump allocator backed by an isolated above-40-bit host virtual arena.
pub struct Above40BitHostArena {
    base: *mut u8,
    capacity: usize,
    offset: std::sync::atomic::AtomicUsize,
}

unsafe impl Send for Above40BitHostArena {}
unsafe impl Sync for Above40BitHostArena {}

impl Above40BitHostArena {
    /// Reserve an isolated host arena of `bytes` above the 40-bit VA boundary.
    pub fn reserve(bytes: usize) -> Option<Self> {
        if bytes == 0 {
            return None;
        }
        let base = reserve_above_40bit_host_arena(bytes)?;
        Some(Self {
            base,
            capacity: bytes,
            offset: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    pub fn base(&self) -> *mut u8 {
        self.base
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn used(&self) -> usize {
        self.offset.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Returns `true` if the reserved base address lies at or above `1 << 40` (1 TiB).
    pub fn is_above_40bit(&self) -> bool {
        (self.base as usize as u64) >= (1u64 << 40)
    }

    /// Bump-allocate `size` bytes aligned to `align` (power of two) within the reserved arena.
    pub fn alloc_aligned(&self, size: usize, align: usize) -> Option<*mut u8> {
        let align = align.max(1).next_power_of_two();
        let mut cur = self.offset.load(std::sync::atomic::Ordering::Relaxed);
        loop {
            let aligned = (cur.checked_add(align - 1)?) & !(align - 1);
            let next = aligned.checked_add(size)?;
            if next > self.capacity {
                return None;
            }
            match self.offset.compare_exchange_weak(
                cur,
                next,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => return Some(unsafe { self.base.add(aligned) }),
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn reset(&self) {
        self.offset.store(0, std::sync::atomic::Ordering::Release);
    }
}

impl Drop for Above40BitHostArena {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            const MEM_RELEASE: u32 = 0x8000;
            unsafe extern "system" {
                fn VirtualFree(
                    lp_address: *mut core::ffi::c_void,
                    dw_size: usize,
                    dw_free_type: u32,
                ) -> i32;
            }
            VirtualFree(self.base.cast(), 0, MEM_RELEASE);
        }
    }
}

impl UmaManager {
    /// Record a GPU write into the demand-driven lazy readback tracker.
    /// Returns `false` if the pending byte budget was exceeded and synchronous
    /// copyback is required.
    pub fn record_lazy_gpu_write(&self, va: u64, len: u64, gpu_only: bool) -> bool {
        self.lazy_readback
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_gpu_write(va, len, gpu_only)
    }

    /// Materialize a pending lazy GPU→CPU readback range using 3-way dword diffing
    /// against `baseline`, returning `Some(LandingStats)` if the range was pending.
    pub fn materialize_lazy_readback_if_needed(
        &self,
        va: u64,
        gpu_shadow: &[u8],
        baseline: &mut [u8],
        title_dst: &mut [u8],
    ) -> Option<crate::readback::LandingStats> {
        let len = gpu_shadow.len().min(baseline.len()).min(title_dst.len()) as u64;
        let mut tracker = self.lazy_readback.lock().unwrap_or_else(|e| e.into_inner());
        if !tracker.needs_materialize(va, len) {
            return None;
        }
        crate::watch::note("lazy readback", va, len);
        let stats =
            crate::readback::land_changed_dwords_against_baseline(gpu_shadow, baseline, title_dst);
        tracker.mark_materialized(va, len);
        Some(stats)
    }
}

/// Tracks private CPU constant-buffer 64 KiB pages written after submission and
/// promotes them on demand to host-mapped unified memory, capped at 64 pages (4 MiB).
#[derive(Debug, Default)]
pub struct LateCbvPromoter {
    promoted_pages: std::collections::BTreeSet<u64>,
}

impl LateCbvPromoter {
    pub const PAGE_BYTES: u64 = 64 * 1024;
    pub const MAX_PAGES: usize = 64; // 4 MiB cap

    /// Records a post-submission CPU write to `va`. Returns `true` if the 64 KiB
    /// page is newly or already promoted within the 64-page (4 MiB) cap.
    pub fn record_late_write(&mut self, va: u64) -> bool {
        let page = va & !(Self::PAGE_BYTES - 1);
        if self.promoted_pages.contains(&page) {
            return true;
        }
        if self.promoted_pages.len() >= Self::MAX_PAGES {
            return false;
        }
        self.promoted_pages.insert(page);
        true
    }

    pub fn promoted_count(&self) -> usize {
        self.promoted_pages.len()
    }
}

#[cfg(test)]
mod xmem_window_tests {
    use super::*;

    #[test]
    fn late_cbv_promoter_enforces_64_page_cap() {
        let mut promoter = LateCbvPromoter::default();
        for i in 0..LateCbvPromoter::MAX_PAGES as u64 {
            assert!(promoter.record_late_write(i * LateCbvPromoter::PAGE_BYTES + 128));
        }
        // Re-writing an already promoted page succeeds.
        assert!(promoter.record_late_write(0));
        // A 65th distinct 64 KiB page is rejected.
        assert!(
            !promoter.record_late_write(
                (LateCbvPromoter::MAX_PAGES as u64) * LateCbvPromoter::PAGE_BYTES
            )
        );
        assert_eq!(promoter.promoted_count(), LateCbvPromoter::MAX_PAGES);
    }

    #[test]
    fn spare_va_window_reserves_and_releases() {
        let mut win = SpareVaWindow::reserve(64 * 1024 * 1024);
        #[cfg(windows)]
        {
            assert!(win.reserved_bytes() >= 64 * 1024 * 1024);
            assert!(win.release());
            assert_eq!(win.reserved_bytes(), 0);
            assert!(!win.release());
        }
    }

    #[test]
    fn mirror_admission_enforces_logical_floor_and_large_reserve() {
        const MIB: u64 = 1024 * 1024;
        // 128 MiB quota -> 1/8th reserve = 16 MiB exclusively for >= 16 MiB buffers.
        let mut policy = MirrorAdmissionPolicy::new(128 * MIB);
        assert_eq!(policy.large_reserve(), 16 * MIB);

        // Logical size < 64 KiB is rejected even when padded >= 64 KiB.
        assert!(!policy.try_admit(32 * 1024, 64 * 1024));
        assert_eq!(policy.used_bytes(), 0);

        // Fill small budget (112 MiB) with 14 * 8 MiB buffers.
        for _ in 0..14 {
            assert!(policy.try_admit(8 * MIB, 8 * MIB));
        }
        assert_eq!(policy.used_bytes(), 112 * MIB);
        // Another small buffer must not encroach on the 16 MiB large-buffer reserve.
        assert!(!policy.try_admit(1 * MIB, 1 * MIB));
        // A >= 16 MiB buffer IS admitted into the reserved 16 MiB.
        assert!(policy.try_admit(16 * MIB, 16 * MIB));
        assert_eq!(policy.used_bytes(), 128 * MIB);

        // Releasing restores capacity.
        policy.release(16 * MIB, 16 * MIB);
        assert_eq!(policy.used_bytes(), 112 * MIB);
        assert!(policy.try_admit(16 * MIB, 16 * MIB));
    }

    #[test]
    fn prelude_texture_queue_dedups_and_enforces_frame_budget() {
        let mut q = PreludeTextureQueue::new(16 * 1024);
        assert!(q.enqueue(PreludeTextureUpload {
            console_va: 0x1000_0000,
            width: 64,
            height: 64,
            byte_len: 8 * 1024,
        }));
        // Duplicate VA + size is deduplicated without consuming budget.
        assert!(q.enqueue(PreludeTextureUpload {
            console_va: 0x1000_0000,
            width: 64,
            height: 64,
            byte_len: 8 * 1024,
        }));
        assert_eq!(q.queued_bytes(), 8 * 1024);
        // Exceeding budget is rejected.
        assert!(!q.enqueue(PreludeTextureUpload {
            console_va: 0x2000_0000,
            width: 128,
            height: 64,
            byte_len: 12 * 1024,
        }));
        let batch = q.drain_prelude_batch();
        assert_eq!(batch.len(), 1);
        assert_eq!(q.queued_bytes(), 0);
    }
}

/// Descriptor for a texture upload scheduled at frame prelude (before main draw
/// command lists execute) so uploads are batched into a single transfer pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PreludeTextureUpload {
    pub console_va: u64,
    pub width: u32,
    pub height: u32,
    pub byte_len: u64,
}

/// Bounded per-frame queue of prelude texture uploads with deduplication.
#[derive(Debug)]
pub struct PreludeTextureQueue {
    budget_bytes: u64,
    queued_bytes: u64,
    seen: std::collections::HashSet<(u64, u64)>,
    pending: Vec<PreludeTextureUpload>,
}

impl Default for PreludeTextureQueue {
    fn default() -> Self {
        Self::new(64 * 1024 * 1024)
    }
}

impl PreludeTextureQueue {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            queued_bytes: 0,
            seen: std::collections::HashSet::new(),
            pending: Vec::new(),
        }
    }

    /// Queue a texture upload for the next frame prelude. Returns `true` if
    /// admitted or already queued; `false` if it exceeds the frame budget.
    pub fn enqueue(&mut self, upload: PreludeTextureUpload) -> bool {
        if upload.byte_len == 0 {
            return true;
        }
        let key = (upload.console_va, upload.byte_len);
        if self.seen.contains(&key) {
            return true;
        }
        if self.queued_bytes.saturating_add(upload.byte_len) > self.budget_bytes {
            return false;
        }
        self.seen.insert(key);
        self.queued_bytes += upload.byte_len;
        self.pending.push(upload);
        true
    }

    pub fn queued_bytes(&self) -> u64 {
        self.queued_bytes
    }

    /// Drain all queued prelude uploads, sorted by `console_va` for locality.
    pub fn drain_prelude_batch(&mut self) -> Vec<PreludeTextureUpload> {
        self.seen.clear();
        self.queued_bytes = 0;
        let mut out = std::mem::take(&mut self.pending);
        out.sort_unstable_by_key(|u| u.console_va);
        out
    }
}

#[cfg(test)]
mod above_40bit_and_lazy_readback_tests {
    use super::*;

    #[test]
    fn above_40bit_host_arena_reserves_and_bumps() {
        #[cfg(windows)]
        {
            let arena = Above40BitHostArena::reserve(4 * 1024 * 1024)
                .expect("Windows should reserve 4 MiB host arena");
            assert!(arena.is_above_40bit(), "arena base should be >= 1 << 40");
            let p1 = arena.alloc_aligned(128, 64).unwrap();
            let p2 = arena.alloc_aligned(256, 4096).unwrap();
            assert_eq!((p1 as usize) % 64, 0);
            assert_eq!((p2 as usize) % 4096, 0);
            assert!(arena.used() >= 4096 + 256);
            arena.reset();
            assert_eq!(arena.used(), 0);
        }
    }

    #[test]
    fn uma_lazy_readback_materializes_changed_dwords_once() {
        let uma = UmaManager::new();
        assert!(uma.record_lazy_gpu_write(0x8000, 16, false));
        let gpu_shadow = [
            1, 0, 0, 0, // changed
            0, 0, 0, 0, // unchanged
            2, 0, 0, 0, // changed
            0, 0, 0, 0, // unchanged
        ];
        let mut baseline = [0u8; 16];
        let mut title_dst = [0u8; 16];
        let stats = uma
            .materialize_lazy_readback_if_needed(0x8000, &gpu_shadow, &mut baseline, &mut title_dst)
            .expect("pending range should materialize");
        assert_eq!(stats.dwords_changed, 2);
        assert_eq!(&title_dst[0..4], &[1, 0, 0, 0]);
        assert_eq!(&title_dst[8..12], &[2, 0, 0, 0]);
        // Second call is a no-op since the range was marked materialized.
        assert!(
            uma.materialize_lazy_readback_if_needed(
                0x8000,
                &gpu_shadow,
                &mut baseline,
                &mut title_dst
            )
            .is_none()
        );
    }
}

/// Single-copy BAR memory window & ReBAR / Memory Light configuration
/// (`STRATA_WINDOWS_BAR_MB`, `STRATA_REBAR_DIRECT`, `STRATA_UPLOAD_RESIDENT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarWindowConfig {
    /// Single-copy GPU BAR window budget in MiB (e.g. 12288 MiB).
    pub windows_bar_mb: u64,
    /// Direct ReBAR path bypassing staging copies (`STRATA_REBAR_DIRECT`).
    pub rebar_direct: bool,
    /// Memory Light mode for 16 GB RAM / 4-8 GB VRAM systems.
    pub memory_light_mode: bool,
    /// Direct resident upload staging buffers (`STRATA_UPLOAD_RESIDENT`).
    pub upload_resident: bool,
}

impl Default for BarWindowConfig {
    fn default() -> Self {
        let windows_bar_mb = crate::envx::var("STRATA_WINDOWS_BAR_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(12_288);
        let rebar_direct = crate::envx::var("STRATA_REBAR_DIRECT")
            .map(|v| v.trim() != "0")
            .unwrap_or(false);
        let upload_resident = crate::envx::var("STRATA_UPLOAD_RESIDENT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self {
            windows_bar_mb,
            rebar_direct,
            memory_light_mode: false,
            upload_resident,
        }
    }
}

/// Section-backed partial-commit in-place heap & late-CBV promotion tracker.
#[derive(Debug, Default)]
pub struct PartialCommitInPlaceHeap {
    pub reserved_bytes: u64,
    pub committed_bytes: u64,
    pub late_cbv_promotions: u64,
}

impl PartialCommitInPlaceHeap {
    pub fn new(reserved_bytes: u64) -> Self {
        Self {
            reserved_bytes,
            committed_bytes: 0,
            late_cbv_promotions: 0,
        }
    }

    /// Commit an additional slice on demand up to `reserved_bytes`.
    pub fn commit_slice(&mut self, bytes: u64) -> bool {
        let next = self.committed_bytes.saturating_add(bytes);
        if next > self.reserved_bytes {
            return false;
        }
        self.committed_bytes = next;
        true
    }

    /// Promote a late-bound CBV into the in-place heap without stalling.
    pub fn promote_late_cbv(&mut self, bytes: u64) -> bool {
        if self.commit_slice((bytes + 255) & !255) {
            self.late_cbv_promotions += 1;
            true
        } else {
            false
        }
    }
}

/// Dedicated copy-queue card pull (`STRATA_CARD_PULL`) & residency demotion
/// (`STRATA_PAGES_SEEN`, up to 512 pages/wave).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardPullPlanner {
    pub card_pull_enabled: bool,
    pub pages_seen_enabled: bool,
    /// Minimum transfer size routed to copy queue (32 KiB).
    pub min_copy_queue_bytes: u64,
    /// Chunk size per copy-queue pull (4 MiB).
    pub chunk_bytes: u64,
    /// Timeout fallback to BAR read in milliseconds (2000 ms).
    pub timeout_ms: u32,
    /// Maximum pages demoted per residency wave (512).
    pub max_demote_pages_per_wave: usize,
}

impl Default for CardPullPlanner {
    fn default() -> Self {
        let card_pull = crate::envx::var("STRATA_CARD_PULL")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let pages_seen = crate::envx::var("STRATA_PAGES_SEEN")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self {
            card_pull_enabled: card_pull,
            pages_seen_enabled: pages_seen,
            min_copy_queue_bytes: 32 * 1024,
            chunk_bytes: 4 * 1024 * 1024,
            timeout_ms: 2000,
            max_demote_pages_per_wave: 512,
        }
    }
}

impl CardPullPlanner {
    /// Returns the number of 4 MiB copy-queue chunks to pull, or `0` if BAR read should be used.
    pub fn copy_queue_chunks(&self, byte_len: u64) -> u64 {
        if !self.card_pull_enabled || byte_len < self.min_copy_queue_bytes {
            return 0;
        }
        byte_len.div_ceil(self.chunk_bytes.max(1))
    }

    /// Cap residency demotion wave to `max_demote_pages_per_wave` (512).
    pub fn clamp_demotion_wave(&self, candidate_pages: usize) -> usize {
        if !self.pages_seen_enabled {
            return 0;
        }
        candidate_pages.min(self.max_demote_pages_per_wave)
    }
}

#[cfg(test)]
mod uma_extra_tests {
    use super::*;

    #[test]
    fn bar_config_partial_commit_and_card_pull() {
        let cfg = BarWindowConfig::default();
        assert_eq!(cfg.windows_bar_mb, 12_288);
        assert!(cfg.upload_resident);

        let mut heap = PartialCommitInPlaceHeap::new(1024);
        assert!(heap.promote_late_cbv(300));
        assert_eq!(heap.committed_bytes, 512);
        assert_eq!(heap.late_cbv_promotions, 1);

        let pull = CardPullPlanner::default();
        assert_eq!(pull.copy_queue_chunks(16 * 1024), 0);
        assert_eq!(pull.copy_queue_chunks(9 * 1024 * 1024), 3);
        assert_eq!(pull.clamp_demotion_wave(2000), 512);
    }

    #[test]
    fn hot_inplace_above_4gib_and_class_a_staged_arena() {
        let mut hot = HotInPlacePool::new(HotInPlacePoolConfig {
            enabled: true,
            budget_bytes: 384 << 20,
            max_section_bytes: 64 << 20,
        });
        // Below 4 GiB is not handled by the above-4 GiB hot extension.
        assert!(hot.try_map_hot_section(0x8000_0000, 16 << 20).is_none());
        // Above 4 GiB splits into <= 64 MiB sections up to budget.
        let sections = hot.try_map_hot_section(0x1_0000_0000, 100 << 20).unwrap();
        assert_eq!(sections.len(), 2);
        assert_eq!(sections[0].size_bytes, 64 << 20);
        assert_eq!(sections[1].size_bytes, 36 << 20);
        assert_eq!(hot.used_bytes(), 100 << 20);
        assert_eq!(hot.release_range(0x1_0000_0000, 100 << 20), 2);
        assert_eq!(hot.used_bytes(), 0);

        // 4.14: Class-A lazy remap + in-process plain copy + staged VRAM arena.
        let mut class_a = ClassAUmaFastPath::new(true);
        class_a.register_shared_range(0x2_0000_0000, 0x10000);
        assert!(class_a.request_lazy_remap(0x2_0000_0000, 0x2_1000_0000, 0x10000));
        assert_eq!(class_a.materialize_pending_remaps(), 1);
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut dst = [0u8; 8];
        assert_eq!(class_a.plain_copy_in_process(&src, &mut dst), 8);
        assert_eq!(dst, src);

        let mut arena = StagedDeviceLocalArena::new(64 << 20);
        let off = arena.alloc_device_local(4096, 256).unwrap();
        assert_eq!(off, 0);
        arena.enqueue_dma_upload(off, 4096);
        arena.enqueue_dma_readback(off, 4096);
        assert_eq!(arena.flush_dma_uploads().len(), 1);
        assert_eq!(arena.flush_dma_readbacks().len(), 1);
    }
}

// ============================================================================
// 4.13 Hot In-Place Pool Extension Above 4 GiB (`STRATA_INPLACE_HOT[_MB]`)
// ============================================================================

/// Configuration for the hot in-place zero-copy pool extension above 4 GiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotInPlacePoolConfig {
    pub enabled: bool,
    pub budget_bytes: u64,
    pub max_section_bytes: u64,
}

impl Default for HotInPlacePoolConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            budget_bytes: 384 << 20,
            max_section_bytes: 64 << 20,
        }
    }
}

impl HotInPlacePoolConfig {
    pub fn from_env() -> Self {
        let def = Self::default();
        let enabled = crate::envx::var("STRATA_INPLACE_HOT")
            .ok()
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off"
                )
            })
            .unwrap_or(def.enabled);
        let budget_mb = crate::envx::var("STRATA_INPLACE_HOT_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(def.budget_bytes >> 20);
        Self {
            enabled,
            budget_bytes: budget_mb.saturating_mul(1 << 20),
            max_section_bytes: def.max_section_bytes,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotInPlaceSection {
    pub console_va: u64,
    pub size_bytes: u64,
}

/// Extends in-place zero-copy mapping to hot CPU<->GPU sections above 4 GiB
/// (`>= 0x1_0000_0000`) by splitting large ranges into bounded sections (4.13).
#[derive(Debug, Default)]
pub struct HotInPlacePool {
    pub config: HotInPlacePoolConfig,
    sections: Vec<HotInPlaceSection>,
    used_bytes: u64,
}

impl HotInPlacePool {
    pub const ABOVE_4GIB_FLOOR: u64 = 1u64 << 32;

    pub fn new(config: HotInPlacePoolConfig) -> Self {
        Self {
            config,
            sections: Vec::new(),
            used_bytes: 0,
        }
    }

    pub fn from_env() -> Self {
        Self::new(HotInPlacePoolConfig::from_env())
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Admits and splits a hot range above 4 GiB into sections of at most
    /// `config.max_section_bytes`, respecting `config.budget_bytes`.
    pub fn try_map_hot_section(
        &mut self,
        console_va: u64,
        size_bytes: u64,
    ) -> Option<Vec<HotInPlaceSection>> {
        if !self.config.enabled
            || size_bytes == 0
            || console_va < Self::ABOVE_4GIB_FLOOR
            || self.used_bytes.saturating_add(size_bytes) > self.config.budget_bytes
        {
            return None;
        }
        let chunk = self.config.max_section_bytes.max(64 * 1024);
        let mut created = Vec::new();
        let mut off = 0u64;
        while off < size_bytes {
            let len = (size_bytes - off).min(chunk);
            let sec = HotInPlaceSection {
                console_va: console_va.saturating_add(off),
                size_bytes: len,
            };
            self.sections.push(sec);
            created.push(sec);
            off += len;
        }
        self.used_bytes = self.used_bytes.saturating_add(size_bytes);
        Some(created)
    }

    pub fn release_range(&mut self, console_va: u64, size_bytes: u64) -> usize {
        let end = console_va.saturating_add(size_bytes);
        let mut removed = 0usize;
        let mut freed = 0u64;
        self.sections.retain(|s| {
            let s_end = s.console_va.saturating_add(s.size_bytes);
            if s.console_va >= console_va && s_end <= end {
                removed += 1;
                freed = freed.saturating_add(s.size_bytes);
                false
            } else {
                true
            }
        });
        self.used_bytes = self.used_bytes.saturating_sub(freed);
        removed
    }
}

// ============================================================================
// 4.14 Class-A Unified Memory, Lazy Remap, Plain-Copy & Staged Device-Local Arena
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingLazyRemap {
    pub old_va: u64,
    pub new_va: u64,
    pub size_bytes: u64,
}

/// Class-A unified memory fast path: direct GPU reads from shared memory with
/// lazy remap deferrals and in-process plain memory copies (4.14).
#[derive(Debug, Default)]
pub struct ClassAUmaFastPath {
    pub enabled: bool,
    shared_ranges: Vec<(u64, u64)>,
    pending_remaps: Vec<PendingLazyRemap>,
    pub plain_copy_bytes: u64,
}

impl ClassAUmaFastPath {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            shared_ranges: Vec::new(),
            pending_remaps: Vec::new(),
            plain_copy_bytes: 0,
        }
    }

    pub fn register_shared_range(&mut self, va: u64, size_bytes: u64) {
        if size_bytes > 0 {
            self.shared_ranges.push((va, size_bytes));
        }
    }

    pub fn request_lazy_remap(&mut self, old_va: u64, new_va: u64, size_bytes: u64) -> bool {
        if !self.enabled || size_bytes == 0 {
            return false;
        }
        self.pending_remaps.push(PendingLazyRemap {
            old_va,
            new_va,
            size_bytes,
        });
        true
    }

    pub fn materialize_pending_remaps(&mut self) -> usize {
        let count = self.pending_remaps.len();
        for remap in self.pending_remaps.drain(..) {
            for (va, len) in &mut self.shared_ranges {
                if *va == remap.old_va && *len == remap.size_bytes {
                    *va = remap.new_va;
                }
            }
        }
        count
    }

    /// In-process plain memory copy avoiding multi-second GPU staging round-trips.
    pub fn plain_copy_in_process(&mut self, src: &[u8], dst: &mut [u8]) -> usize {
        let n = src.len().min(dst.len());
        dst[..n].copy_from_slice(&src[..n]);
        self.plain_copy_bytes = self.plain_copy_bytes.saturating_add(n as u64);
        n
    }
}

/// Vulkan-native staged `DEVICE_LOCAL` VRAM arena with batched DMA upload and
/// batched DMA readback queues (4.14).
#[derive(Debug, Default)]
pub struct StagedDeviceLocalArena {
    capacity_bytes: u64,
    cursor: u64,
    pending_uploads: Vec<(u64, u64)>,
    pending_readbacks: Vec<(u64, u64)>,
}

impl StagedDeviceLocalArena {
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            cursor: 0,
            pending_uploads: Vec::new(),
            pending_readbacks: Vec::new(),
        }
    }

    pub fn alloc_device_local(&mut self, size_bytes: u64, align: u64) -> Option<u64> {
        let align = align.max(1);
        let aligned = self.cursor.checked_next_multiple_of(align)?;
        let end = aligned.checked_add(size_bytes)?;
        if end > self.capacity_bytes {
            return None;
        }
        self.cursor = end;
        Some(aligned)
    }

    pub fn enqueue_dma_upload(&mut self, arena_offset: u64, len: u64) {
        if len > 0 {
            self.pending_uploads.push((arena_offset, len));
        }
    }

    pub fn enqueue_dma_readback(&mut self, arena_offset: u64, len: u64) {
        if len > 0 {
            self.pending_readbacks.push((arena_offset, len));
        }
    }

    pub fn flush_dma_uploads(&mut self) -> Vec<(u64, u64)> {
        let mut out = std::mem::take(&mut self.pending_uploads);
        crate::dirty_log::compact_ranges(&mut out);
        out
    }

    pub fn flush_dma_readbacks(&mut self) -> Vec<(u64, u64)> {
        let mut out = std::mem::take(&mut self.pending_readbacks);
        crate::dirty_log::compact_ranges(&mut out);
        out
    }
}

// ============================================================================
// 4.10 256 KiB Shadow Window Granularity on `< 24 GiB` RAM Hosts
// ============================================================================

/// Host RAM threshold below which shadow windows are sliced at 256 KiB granularity (24 GiB).
pub const LOW_RAM_HOST_THRESHOLD_BYTES: u64 = 24 * 1024 * 1024 * 1024;
/// Shadow window granularity on `< 24 GiB` RAM hosts (256 KiB).
pub const SHADOW_WINDOW_GRANULARITY_LOW_RAM: u64 = 256 * 1024;
/// Default shadow window granularity on `>= 24 GiB` RAM hosts (2 MiB).
pub const SHADOW_WINDOW_GRANULARITY_DEFAULT: u64 = 2 * 1024 * 1024;

/// Returns the shadow-window slice granularity for a host with `host_ram_bytes` of RAM (4.10).
pub const fn shadow_window_granularity(host_ram_bytes: u64) -> u64 {
    if host_ram_bytes < LOW_RAM_HOST_THRESHOLD_BYTES {
        SHADOW_WINDOW_GRANULARITY_LOW_RAM
    } else {
        SHADOW_WINDOW_GRANULARITY_DEFAULT
    }
}

/// Slices `[base_va, base_va + size)` into shadow windows sized by
/// [`shadow_window_granularity`] (256 KiB on `< 24 GiB` hosts, 4.10).
pub fn slice_shadow_windows(base_va: u64, size: u64, host_ram_bytes: u64) -> Vec<(u64, u64)> {
    let gran = shadow_window_granularity(host_ram_bytes);
    let mut out = Vec::new();
    let mut offset = 0u64;
    while offset < size {
        let len = (size - offset).min(gran);
        out.push((base_va.saturating_add(offset), len));
        offset = offset.saturating_add(len);
    }
    out
}

// ============================================================================
// 4.11 Direct GPU-Resident UMA Memory Directory & Fast Remap
// ============================================================================

/// Step emitted by [`GpuUmaDirectory`] for direct GPU-resident pool reads (4.11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UmaDirectoryStep {
    PoolRead { pool_id: u32, offset: u64, len: u64 },
}

/// Push/root constants bound to shaders referencing the GPU-resident UMA directory (4.11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UmaDirectoryConstants {
    pub directory_bda: u64,
    pub page_shift: u32,
    pub entry_count: u32,
}

/// Direct GPU-resident UMA page-table directory and fast remap (`copy_mapped`, 4.11).
///
/// Places guest GPU memory directly in VRAM behind GPU page tables so remaps
/// update page-table entries in O(pages) instead of copying backing bytes.
#[derive(Debug, Clone)]
pub struct GpuUmaDirectory {
    pub page_shift: u32,
    /// Maps guest page index -> `(pool_id, vram_bda)`.
    page_table: HashMap<u64, (u32, u64)>,
    /// Linearized raw GPU directory buffer prepared by [`Self::prepare_directory`].
    raw_directory: Vec<u64>,
}

impl Default for GpuUmaDirectory {
    fn default() -> Self {
        Self::new(16) // 64 KiB pages
    }
}

impl GpuUmaDirectory {
    pub fn new(page_shift: u32) -> Self {
        Self {
            page_shift: page_shift.clamp(12, 21),
            page_table: HashMap::new(),
            raw_directory: Vec::new(),
        }
    }

    pub fn page_size(&self) -> u64 {
        1u64 << self.page_shift
    }

    pub fn map_page(&mut self, guest_va: u64, pool_id: u32, vram_bda: u64) {
        let page_idx = guest_va >> self.page_shift;
        self.page_table.insert(page_idx, (pool_id, vram_bda));
    }

    /// Builds the shared raw GPU directory (`uma::prepare_directory`) from current
    /// page mappings, returning the packed BDA table slice.
    pub fn prepare_directory(&mut self, max_pages: usize) -> &[u64] {
        self.raw_directory.clear();
        self.raw_directory.resize(max_pages, 0);
        for (&page_idx, &(_, bda)) in &self.page_table {
            if let Some(slot) = self.raw_directory.get_mut(page_idx as usize) {
                *slot = bda;
            }
        }
        &self.raw_directory
    }

    /// Produces the shader constant payload (`uma::bind_constants`) for the prepared directory.
    pub fn bind_constants(&self, directory_bda: u64) -> UmaDirectoryConstants {
        UmaDirectoryConstants {
            directory_bda,
            page_shift: self.page_shift,
            entry_count: self.raw_directory.len() as u32,
        }
    }

    /// Fast page-table remap (`copy_mapped`): aliases `[dst_va, dst_va + size)` to
    /// the existing VRAM pages backing `[src_va, src_va + size)` without copying bytes.
    pub fn copy_mapped(&mut self, src_va: u64, dst_va: u64, size: u64) -> usize {
        let page_size = self.page_size();
        let pages = size.div_ceil(page_size);
        let src_base = src_va >> self.page_shift;
        let dst_base = dst_va >> self.page_shift;
        let mut remapped = 0usize;
        for i in 0..pages {
            if let Some(&mapping) = self.page_table.get(&(src_base + i)) {
                self.page_table.insert(dst_base + i, mapping);
                remapped += 1;
            }
        }
        remapped
    }

    /// Plans `UmaDirectoryStep::PoolRead` steps covering `[console_va, console_va + len)`.
    pub fn plan_pool_reads(&self, console_va: u64, len: u64) -> Vec<UmaDirectoryStep> {
        let page_size = self.page_size();
        let mut steps = Vec::new();
        let mut rem = len;
        let mut va = console_va;
        while rem > 0 {
            let page_idx = va >> self.page_shift;
            let page_off = va & (page_size - 1);
            let chunk = rem.min(page_size - page_off);
            if let Some(&(pool_id, bda)) = self.page_table.get(&page_idx) {
                steps.push(UmaDirectoryStep::PoolRead {
                    pool_id,
                    offset: bda.saturating_add(page_off),
                    len: chunk,
                });
            }
            va = va.saturating_add(chunk);
            rem -= chunk;
        }
        steps
    }
}

#[cfg(test)]
mod uma_cat4_tests {
    use super::*;

    #[test]
    fn wc_bar_direct_copy_writes_at_mapped_bar_offset() {
        let mut tier = RebarWcTier::new(true, 1024 * 1024);
        let mapping = tier
            .map_direct_buffer(0x2000_0000, 4096, false)
            .expect("eligible");
        assert_eq!(mapping.bar_offset, 0);
        let mut bar = vec![0u8; 8192];
        let payload = [0xABu8; 64];
        assert_eq!(
            tier.direct_copy_into_bar(0x2000_0000, &payload, &mut bar),
            Some(64)
        );
        assert_eq!(&bar[0..64], &payload);
    }

    #[test]
    fn shadow_window_granularity_uses_256kib_on_sub_24gib_hosts() {
        let ram_16g = 16u64 * 1024 * 1024 * 1024;
        let ram_32g = 32u64 * 1024 * 1024 * 1024;
        assert_eq!(shadow_window_granularity(ram_16g), 256 * 1024);
        assert_eq!(shadow_window_granularity(ram_32g), 2 * 1024 * 1024);

        let slices = slice_shadow_windows(0x1000_0000, 600 * 1024, ram_16g);
        assert_eq!(
            slices,
            vec![
                (0x1000_0000, 256 * 1024),
                (0x1004_0000, 256 * 1024),
                (0x1008_0000, 88 * 1024),
            ]
        );
    }

    #[test]
    fn gpu_uma_directory_prepares_binds_remaps_and_plans_pool_reads() {
        let mut dir = GpuUmaDirectory::new(16); // 64 KiB pages
        dir.map_page(0x1_0000, 1, 0xA000_0000);
        dir.map_page(0x2_0000, 1, 0xA001_0000);

        let remapped = dir.copy_mapped(0x1_0000, 0x4_0000, 128 * 1024);
        assert_eq!(remapped, 2);

        let raw = dir.prepare_directory(8);
        assert_eq!(raw[1], 0xA000_0000);
        assert_eq!(raw[4], 0xA000_0000);
        assert_eq!(raw[5], 0xA001_0000);

        let constants = dir.bind_constants(0xDEAD_0000);
        assert_eq!(constants.directory_bda, 0xDEAD_0000);
        assert_eq!(constants.page_shift, 16);
        assert_eq!(constants.entry_count, 8);

        let steps = dir.plan_pool_reads(0x4_0100, 1024);
        assert_eq!(
            steps,
            vec![UmaDirectoryStep::PoolRead {
                pool_id: 1,
                offset: 0xA000_0100,
                len: 1024,
            }]
        );
    }
}
