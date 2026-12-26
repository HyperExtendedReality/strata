//! Clean-room high-throughput submission & memory-stack optimizations ported
//! for the submit path:
//! 1. [`MappedRangeCache`]: Cross-submission range-granular VA validity cache
//!    eliminating repeated per-submit OS `VirtualQuery` syscalls.
//! 2. [`DescriptorDirtyBitmap`]: 128-slot chunked dirty bitmap eliminating
//!    full-heap descriptor scans on submit.
//! 3. [`BindlessSlotParker`]: GPU-feedback-driven slot parking so evicted
//!    bindless slots are not re-uploaded until a shader actually reads them again.

use std::collections::{BTreeMap, HashMap};

/// Cached virtual-memory validity span (`[base, base + len)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedRange {
    pub base: u64,
    pub len: u64,
    pub readable: bool,
    pub writable: bool,
    pub generation: u64,
}

/// Cross-submission range-granular VA mapping cache (`MappedCache`).
#[derive(Debug, Default)]
pub struct MappedRangeCache {
    ranges: BTreeMap<u64, MappedRange>,
    generation: u64,
    pub hits: u64,
    pub misses: u64,
}

impl MappedRangeCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Increment generation on `VirtualFree`/`UnmapViewOfFile` invalidation.
    pub fn bump_generation(&mut self) -> u64 {
        self.generation += 1;
        self.ranges.clear();
        self.generation
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Forgets what is known of `[base, base + len)` only: what lies on either
    /// side of it still holds.
    pub fn forget(&mut self, base: u64, len: u64) {
        let end = base.saturating_add(len);
        let hit: Vec<MappedRange> = self
            .ranges
            .range(..end)
            .map(|(_, r)| *r)
            .filter(|r| r.base.saturating_add(r.len) > base)
            .collect();
        for r in hit {
            self.ranges.remove(&r.base);
            let r_end = r.base.saturating_add(r.len);
            if r.base < base {
                let len = base - r.base;
                self.ranges.insert(r.base, MappedRange { len, ..r });
            }
            // (One that begins there already is as true.)
            if r_end > end {
                self.ranges.entry(end).or_insert(MappedRange {
                    base: end,
                    len: r_end - end,
                    ..r
                });
            }
        }
    }

    /// Record a verified readable/writable VA span.
    pub fn insert(&mut self, base: u64, len: u64, writable: bool) {
        if len == 0 {
            return;
        }
        self.ranges.insert(
            base,
            MappedRange {
                base,
                len,
                readable: true,
                writable,
                generation: self.generation,
            },
        );
    }

    /// Record a verified unmapped / unreadable VA span so repeated probes do not
    /// re-invoke `VirtualQuery`.
    pub fn insert_unmapped(&mut self, base: u64, len: u64) {
        if len == 0 {
            return;
        }
        self.ranges.insert(
            base,
            MappedRange {
                base,
                len,
                readable: false,
                writable: false,
                generation: self.generation,
            },
        );
    }

    /// Query whether `[addr, addr + size)` is cached as readable (`Some(true)`),
    /// cached as unmapped/unreadable (`Some(false)`), or a cache miss (`None`).
    pub fn query(&mut self, addr: u64, size: u64, need_write: bool) -> Option<bool> {
        let Some(end) = addr.checked_add(size) else {
            self.misses += 1;
            return None;
        };
        let mut cur = addr;
        loop {
            let Some((_, r)) = self.ranges.range(..=cur).next_back() else {
                break;
            };
            let r_end = r.base.saturating_add(r.len);
            if r.generation != self.generation || r_end <= cur {
                break;
            }
            if !r.readable {
                self.hits += 1;
                return Some(false);
            }
            if need_write && !r.writable {
                break;
            }
            if r_end >= end {
                self.hits += 1;
                return Some(true);
            }
            cur = r_end;
        }
        self.misses += 1;
        None
    }

    /// The whole of the readable region `[addr, addr + size)` lies in, as
    /// `(start, end)`, where one region known covers it.
    pub fn region_of(&self, addr: u64, size: u64) -> Option<(u64, u64)> {
        let end = addr.checked_add(size)?;
        let (_, r) = self.ranges.range(..=addr).next_back()?;
        let r_end = r.base.saturating_add(r.len);
        (r.generation == self.generation && r.readable && end <= r_end).then_some((r.base, r_end))
    }

    /// Check whether `[addr, addr + size)` is covered by a cached live range.
    pub fn contains(&mut self, addr: u64, size: u64, need_write: bool) -> bool {
        self.query(addr, size, need_write) == Some(true)
    }
}

/// Two-level dirty bitmap over descriptor slots (128 slots per chunk), allowing
/// O(dirty_chunks) descriptor heap sync instead of O(total_slots) page scans.
#[derive(Debug)]
pub struct DescriptorDirtyBitmap {
    slot_count: usize,
    /// Per-chunk (128 slots) dirty flag.
    chunk_dirty: Vec<bool>,
    /// Per-slot dirty bit packed into `u64` words (2 words per 128-slot chunk).
    slot_bits: Vec<u64>,
}

impl DescriptorDirtyBitmap {
    pub const CHUNK_SLOTS: usize = 128;

    pub fn new(slot_count: usize) -> Self {
        let chunks = slot_count.div_ceil(Self::CHUNK_SLOTS);
        Self {
            slot_count,
            chunk_dirty: vec![false; chunks],
            slot_bits: vec![0; chunks * 2],
        }
    }

    #[inline]
    pub fn mark_dirty(&mut self, slot: usize) {
        if slot >= self.slot_count {
            return;
        }
        self.chunk_dirty[slot / Self::CHUNK_SLOTS] = true;
        self.slot_bits[slot / 64] |= 1u64 << (slot % 64);
    }

    /// Drain all dirty slot indices in ascending order and clear their bits.
    pub fn drain_dirty(&mut self) -> Vec<usize> {
        let mut out = Vec::new();
        for (ci, dirty) in self.chunk_dirty.iter_mut().enumerate() {
            if !*dirty {
                continue;
            }
            *dirty = false;
            for half in 0..2 {
                let word_idx = ci * 2 + half;
                let mut bits = self.slot_bits[word_idx];
                self.slot_bits[word_idx] = 0;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let slot = word_idx * 64 + tz;
                    if slot < self.slot_count {
                        out.push(slot);
                    }
                    bits &= bits - 1;
                }
            }
        }
        out
    }
}

/// Tracks evicted bindless slots that are *parked* with their last descriptor
/// hash so redundant re-writes of an unread descriptor don't trigger VRAM
/// re-uploads until GPU usage feedback reports the slot was actually sampled.
#[derive(Debug, Default)]
pub struct BindlessSlotParker {
    /// `slot -> parked_descriptor_hash`
    parked: HashMap<u32, u64>,
    pub skipped_reuploads: u64,
    pub woken_slots: u64,
}

impl BindlessSlotParker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Park an evicted slot under its descriptor hash.
    pub fn park(&mut self, slot: u32, desc_hash: u64) {
        self.parked.insert(slot, desc_hash);
    }

    /// Returns `true` if a descriptor write to `slot` with `desc_hash` should be
    /// skipped because the slot is parked and the descriptor hasn't changed.
    pub fn should_skip_upload(&mut self, slot: u32, desc_hash: u64) -> bool {
        if self.parked.get(&slot).copied() == Some(desc_hash) {
            self.skipped_reuploads += 1;
            true
        } else {
            self.parked.remove(&slot);
            false
        }
    }

    /// Wake parked slots observed as read in the GPU feedback buffer.
    pub fn apply_gpu_feedback(&mut self, sampled_slots: &[u32]) -> Vec<u32> {
        let mut woken = Vec::new();
        for &slot in sampled_slots {
            if self.parked.remove(&slot).is_some() {
                self.woken_slots += 1;
                woken.push(slot);
            }
        }
        woken
    }

    pub fn parked_count(&self) -> usize {
        self.parked.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_range_cache_tracks_hits_misses_and_generations() {
        let mut c = MappedRangeCache::new();
        c.insert(0x1000_0000, 0x4000, true);
        assert!(c.contains(0x1000_1000, 0x1000, true));
        assert!(!c.contains(0x1000_3000, 0x2000, false));
        assert_eq!(c.hits, 1);
        assert_eq!(c.misses, 1);
        c.bump_generation();
        assert!(!c.contains(0x1000_1000, 0x1000, false));
    }

    #[test]
    fn a_change_forgets_its_own_range_only() {
        let mut c = MappedRangeCache::new();
        c.insert(0x10_0000, 0x10_0000, true);
        // One inside it (asked for while the region was smaller).
        c.insert(0x14_0000, 0x4_0000, true);
        c.insert(0x30_0000, 0x1000, false);
        c.forget(0x15_0000, 0x1_0000);
        assert_eq!(c.query(0x10_0000, 0x4_0000, true), Some(true));
        assert_eq!(c.query(0x14_f000, 0x1000, false), Some(true));
        assert_eq!(c.query(0x15_0000, 0x10, false), None);
        assert_eq!(c.query(0x15_ffff, 0x1, false), None);
        assert_eq!(c.query(0x14_ffff, 0x2, false), None);
        assert_eq!(c.query(0x16_0000, 0x1000, true), Some(true));
        assert_eq!(c.query(0x30_0000, 0x1000, false), Some(true));
        // What is there now is asked for again and kept.
        c.insert_unmapped(0x15_0000, 0x1_0000);
        assert_eq!(c.query(0x15_8000, 0x10, false), Some(false));
        c.forget(0, u64::MAX);
        assert_eq!(c.query(0x16_0000, 0x1000, true), None);
    }

    #[test]
    fn mapped_range_cache_caches_unmapped_ranges_until_generation_bump() {
        let mut c = MappedRangeCache::new();
        c.insert_unmapped(0x2000_0000, 0x1_0000);
        assert_eq!(c.query(0x2000_1000, 0x100, false), Some(false));
        assert_eq!(c.hits, 1);
        assert_eq!(c.query(0x3000_0000, 0x100, false), None);
        assert_eq!(c.misses, 1);
        c.bump_generation();
        assert_eq!(c.query(0x2000_1000, 0x100, false), None);
    }

    #[test]
    fn descriptor_dirty_bitmap_drains_exact_slots() {
        let mut bm = DescriptorDirtyBitmap::new(512);
        bm.mark_dirty(3);
        bm.mark_dirty(129);
        bm.mark_dirty(511);
        assert_eq!(bm.drain_dirty(), vec![3, 129, 511]);
        assert!(bm.drain_dirty().is_empty());
    }

    #[test]
    fn bindless_slot_parker_suppresses_reupload_until_gpu_reads_slot() {
        let mut parker = BindlessSlotParker::new();
        parker.park(42, 0xABCD);
        assert!(parker.should_skip_upload(42, 0xABCD));
        assert_eq!(parker.skipped_reuploads, 1);
        assert_eq!(parker.apply_gpu_feedback(&[10, 42, 99]), vec![42]);
        assert!(!parker.should_skip_upload(42, 0xABCD));
        assert_eq!(parker.woken_slots, 1);
    }
}
