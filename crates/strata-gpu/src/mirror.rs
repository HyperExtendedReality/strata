//! Mirror mask & sky keyed by title frame (not translation frame) (#20).
//!
//! Ensures mirror reflection masks and sky passes stay synchronized with the
//! title's logical frame index even when command-list translation runs ahead or
//! splits across multiple host submissions.

use std::collections::HashMap;

/// Mirror mask & sky state associated with a single logical title frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TitleFrameMirrorState {
    pub title_frame: u64,
    pub mirror_mask_resource: Option<u64>,
    pub sky_resource: Option<u64>,
    pub mirror_draw_count: u32,
}

/// Registry keying mirror masks and sky resources by logical `title_frame`
/// rather than host translation frame index.
#[derive(Debug, Default)]
pub struct TitleFrameMirrorRegistry {
    by_title_frame: HashMap<u64, TitleFrameMirrorState>,
    max_retained_frames: usize,
}

impl TitleFrameMirrorRegistry {
    pub fn new(max_retained_frames: usize) -> Self {
        Self {
            by_title_frame: HashMap::new(),
            max_retained_frames: max_retained_frames.max(2),
        }
    }

    /// Records the mirror mask resource for `title_frame`.
    pub fn record_mirror_mask(&mut self, title_frame: u64, resource_id: u64) {
        let entry = self
            .by_title_frame
            .entry(title_frame)
            .or_insert(TitleFrameMirrorState {
                title_frame,
                mirror_mask_resource: None,
                sky_resource: None,
                mirror_draw_count: 0,
            });
        entry.mirror_mask_resource = Some(resource_id);
        entry.mirror_draw_count = entry.mirror_draw_count.saturating_add(1);
        self.prune_old(title_frame);
    }

    /// Records the sky pass resource for `title_frame`.
    pub fn record_sky(&mut self, title_frame: u64, resource_id: u64) {
        let entry = self
            .by_title_frame
            .entry(title_frame)
            .or_insert(TitleFrameMirrorState {
                title_frame,
                mirror_mask_resource: None,
                sky_resource: None,
                mirror_draw_count: 0,
            });
        entry.sky_resource = Some(resource_id);
        self.prune_old(title_frame);
    }

    /// Looks up mirror mask & sky state for `title_frame`.
    pub fn get(&self, title_frame: u64) -> Option<TitleFrameMirrorState> {
        self.by_title_frame.get(&title_frame).copied()
    }

    fn prune_old(&mut self, latest_title_frame: u64) {
        let cutoff = latest_title_frame.saturating_sub(self.max_retained_frames as u64);
        self.by_title_frame.retain(|&tf, _| tf >= cutoff);
    }
}

// ============================================================================
// 4.1 Coherent Set with Diff-Only & Narrow Block Tracking
// (`STRATA_POOL_COHERENT`, `STRATA_POOL_COHERENT_DIFF`, `STRATA_POOL_COHERENT_NARROW`)
// ============================================================================

/// Default block granularity for narrow coherent-set tracking (64 KiB).
pub const COHERENT_BLOCK_BYTES: u64 = 64 * 1024;

/// Configuration for coherent-set CPU-to-mirror synchronization (`4.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoherentPoolConfig {
    /// Master toggle (`STRATA_POOL_COHERENT`).
    pub enabled: bool,
    /// Push only changed dwords rather than full blocks (`STRATA_POOL_COHERENT_DIFF`).
    pub diff_only: bool,
    /// Scan only the narrow set of blocks where CPU writes were observed (`STRATA_POOL_COHERENT_NARROW`).
    pub narrow_blocks: bool,
    /// Block size in bytes for narrow tracking.
    pub block_bytes: u64,
}

impl Default for CoherentPoolConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            diff_only: true,
            narrow_blocks: true,
            block_bytes: COHERENT_BLOCK_BYTES,
        }
    }
}

impl CoherentPoolConfig {
    pub fn parse_from<F>(get: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let bool_or =
            |a: &str, b: &str, def: bool| match get(a).or_else(|| get(b)).as_deref().map(str::trim)
            {
                Some("1") | Some("true") => true,
                Some("0") | Some("false") => false,
                _ => def,
            };
        let def = Self::default();
        Self {
            enabled: bool_or("STRATA_POOL_COHERENT", "STRATA_POOL_COHERENT", def.enabled),
            diff_only: bool_or(
                "STRATA_POOL_COHERENT_DIFF",
                "STRATA_POOL_COHERENT_DIFF",
                def.diff_only,
            ),
            narrow_blocks: bool_or(
                "STRATA_POOL_COHERENT_NARROW",
                "STRATA_POOL_COHERENT_NARROW",
                def.narrow_blocks,
            ),
            block_bytes: def.block_bytes,
        }
    }

    pub fn from_env() -> Self {
        Self::parse_from(|k| crate::envx::var(k).ok())
    }
}

/// A coalesced changed-dword run within a coherent block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoherentDiffRun {
    pub byte_offset: usize,
    pub byte_len: usize,
}

/// Telemetry from one coherent-set diff/sync pass.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CoherentSyncStats {
    pub blocks_scanned: usize,
    pub bytes_compared: u64,
    pub dwords_changed: u64,
    pub bytes_pushed: u64,
}

/// Tracks title CPU writes over ranges declared as shader-writable and pushes
/// only changed dwords over the narrow set of blocks where CPU writes were
/// observed, without GPU copy-back (`4.1`).
#[derive(Debug, Default)]
pub struct CoherentSetTracker {
    pub config: CoherentPoolConfig,
    /// Shader-writable ranges `(base_va, end_va)`.
    shader_writable_ranges: Vec<(u64, u64)>,
    /// Narrow set of block-aligned VAs where CPU writes were observed.
    observed_blocks: std::collections::BTreeSet<u64>,
}

impl CoherentSetTracker {
    pub fn new(config: CoherentPoolConfig) -> Self {
        Self {
            config,
            shader_writable_ranges: Vec::new(),
            observed_blocks: std::collections::BTreeSet::new(),
        }
    }

    pub fn declare_shader_writable(&mut self, base_va: u64, byte_len: u64) {
        if byte_len == 0 {
            return;
        }
        let end_va = base_va.saturating_add(byte_len);
        self.shader_writable_ranges.push((base_va, end_va));
    }

    pub fn is_shader_writable(&self, va: u64) -> bool {
        self.shader_writable_ranges
            .iter()
            .any(|&(s, e)| va >= s && va < e)
    }

    /// Records a CPU write to `[va, va + len)` and adds any overlapping
    /// shader-writable blocks to the narrow coherent set.
    pub fn observe_cpu_write(&mut self, va: u64, len: u64) -> usize {
        if !self.config.enabled || len == 0 {
            return 0;
        }
        let block = self.config.block_bytes.max(4096);
        let write_end = va.saturating_add(len);
        let mut added = 0usize;
        for &(rs, re) in &self.shader_writable_ranges {
            let ov_start = va.max(rs);
            let ov_end = write_end.min(re);
            if ov_end <= ov_start {
                continue;
            }
            let first_blk = (ov_start / block) * block;
            let last_blk = ((ov_end - 1) / block) * block;
            let mut cur = first_blk;
            while cur <= last_blk {
                if self.observed_blocks.insert(cur) {
                    added += 1;
                }
                match cur.checked_add(block) {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        }
        added
    }

    /// Returns the narrow set of block-aligned VAs that need CPU-to-mirror diffing.
    pub fn narrow_blocks(&self) -> Vec<u64> {
        self.observed_blocks.iter().copied().collect()
    }

    /// Diffs `guest_cpu` against `mirror_shadow` for one block, updates `mirror_shadow`
    /// in-place, and returns the coalesced byte runs to push to the GPU mirror.
    pub fn diff_and_sync_block(
        &self,
        block_va: u64,
        guest_cpu: &[u8],
        mirror_shadow: &mut [u8],
        stats: &mut CoherentSyncStats,
    ) -> Vec<CoherentDiffRun> {
        if !self.config.enabled {
            return Vec::new();
        }
        if self.config.narrow_blocks && !self.observed_blocks.contains(&block_va) {
            return Vec::new();
        }
        let len = guest_cpu.len().min(mirror_shadow.len());
        if len == 0 {
            return Vec::new();
        }
        stats.blocks_scanned += 1;
        stats.bytes_compared += len as u64;

        if !self.config.diff_only {
            mirror_shadow[..len].copy_from_slice(&guest_cpu[..len]);
            stats.dwords_changed += (len / 4) as u64;
            stats.bytes_pushed += len as u64;
            return vec![CoherentDiffRun {
                byte_offset: 0,
                byte_len: len,
            }];
        }

        let mut runs: Vec<CoherentDiffRun> = Vec::new();
        let dwords = len / 4;
        for i in 0..dwords {
            let off = i * 4;
            if guest_cpu[off..off + 4] != mirror_shadow[off..off + 4] {
                mirror_shadow[off..off + 4].copy_from_slice(&guest_cpu[off..off + 4]);
                stats.dwords_changed += 1;
                stats.bytes_pushed += 4;
                if let Some(last) = runs.last_mut()
                    && last.byte_offset + last.byte_len == off
                {
                    last.byte_len += 4;
                } else {
                    runs.push(CoherentDiffRun {
                        byte_offset: off,
                        byte_len: 4,
                    });
                }
            }
        }
        runs
    }

    /// Streams changed `(dword_offset, value)` pairs directly into `out` for
    /// `scatter_upload.slang`, updating `mirror_shadow` in place without
    /// intermediate run/map allocations. Returns the number of entries pushed.
    pub fn diff_to_scatter_entries(
        &self,
        block_va: u64,
        base_dword_offset: u32,
        guest_cpu: &[u8],
        mirror_shadow: &mut [u8],
        out: &mut Vec<(u32, u32)>,
        stats: &mut CoherentSyncStats,
    ) -> usize {
        if !self.config.enabled {
            return 0;
        }
        if self.config.narrow_blocks && !self.observed_blocks.contains(&block_va) {
            return 0;
        }
        let len = guest_cpu.len().min(mirror_shadow.len());
        let dwords = len / 4;
        if dwords == 0 {
            return 0;
        }
        stats.blocks_scanned += 1;
        stats.bytes_compared += (dwords * 4) as u64;

        let before = out.len();
        if !self.config.diff_only {
            mirror_shadow[..dwords * 4].copy_from_slice(&guest_cpu[..dwords * 4]);
            out.reserve(dwords);
            for i in 0..dwords {
                let off = i * 4;
                let val = u32::from_le_bytes(guest_cpu[off..off + 4].try_into().unwrap());
                out.push((base_dword_offset.wrapping_add(i as u32), val));
            }
            stats.dwords_changed += dwords as u64;
            stats.bytes_pushed += (dwords * 4) as u64;
            return out.len() - before;
        }

        for i in 0..dwords {
            let off = i * 4;
            if guest_cpu[off..off + 4] != mirror_shadow[off..off + 4] {
                mirror_shadow[off..off + 4].copy_from_slice(&guest_cpu[off..off + 4]);
                let val = u32::from_le_bytes(guest_cpu[off..off + 4].try_into().unwrap());
                out.push((base_dword_offset.wrapping_add(i as u32), val));
                stats.dwords_changed += 1;
                stats.bytes_pushed += 4;
            }
        }
        out.len() - before
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_mask_and_sky_keyed_by_title_frame() {
        let mut reg = TitleFrameMirrorRegistry::new(4);
        reg.record_mirror_mask(100, 0xA001);
        reg.record_sky(100, 0xB001);
        // Even if translation frame advances to 105, title frame 100 resolves cleanly.
        let s = reg.get(100).unwrap();
        assert_eq!(s.mirror_mask_resource, Some(0xA001));
        assert_eq!(s.sky_resource, Some(0xB001));
        assert_eq!(s.mirror_draw_count, 1);

        // Pruning removes frames older than max_retained_frames
        reg.record_sky(110, 0xB010);
        assert!(reg.get(100).is_none());
        assert_eq!(reg.get(110).unwrap().sky_resource, Some(0xB010));
    }

    #[test]
    fn out_of_order_concurrent_translation_preserves_title_frame_mirror_and_sky() {
        let mut reg = TitleFrameMirrorRegistry::new(8);
        // Worker B finishes title frame 201 before Worker A finishes title frame 200.
        reg.record_mirror_mask(201, 0xA201);
        reg.record_sky(201, 0xB201);
        reg.record_mirror_mask(200, 0xA200);
        reg.record_sky(200, 0xB200);
        assert_eq!(reg.get(200).unwrap().mirror_mask_resource, Some(0xA200));
        assert_eq!(reg.get(200).unwrap().sky_resource, Some(0xB200));
        assert_eq!(reg.get(201).unwrap().mirror_mask_resource, Some(0xA201));
        assert_eq!(reg.get(201).unwrap().sky_resource, Some(0xB201));
    }

    #[test]
    fn coherent_set_diff_only_and_narrow_block_tracking() {
        let cfg = CoherentPoolConfig::parse_from(|k| match k {
            "STRATA_POOL_COHERENT" => Some("1".into()),
            "STRATA_POOL_COHERENT_DIFF" => Some("1".into()),
            "STRATA_POOL_COHERENT_NARROW" => Some("1".into()),
            _ => None,
        });
        assert!(cfg.enabled && cfg.diff_only && cfg.narrow_blocks);

        let mut tracker = CoherentSetTracker::new(cfg);
        tracker.declare_shader_writable(0x1000_0000, 256 * 1024);
        assert_eq!(tracker.observe_cpu_write(0x1001_0010, 8), 1);
        assert_eq!(tracker.narrow_blocks(), vec![0x1001_0000]);

        let mut stats = CoherentSyncStats::default();
        let guest = vec![0u8; 64];
        let mut shadow = vec![0u8; 64];
        // Unobserved block skipped in narrow mode
        assert!(
            tracker
                .diff_and_sync_block(0x1000_0000, &guest, &mut shadow, &mut stats)
                .is_empty()
        );
        assert_eq!(stats.blocks_scanned, 0);

        // Observed block pushes only changed dwords
        let mut guest2 = vec![0u8; 64];
        guest2[16..24].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let runs = tracker.diff_and_sync_block(0x1001_0000, &guest2, &mut shadow, &mut stats);
        assert_eq!(
            runs,
            vec![CoherentDiffRun {
                byte_offset: 16,
                byte_len: 8
            }]
        );
        assert_eq!(stats.dwords_changed, 2);
        assert_eq!(stats.bytes_pushed, 8);
        assert_eq!(shadow, guest2);
    }

    #[test]
    fn coherent_set_streams_directly_to_scatter_entries() {
        let mut tracker = CoherentSetTracker::new(CoherentPoolConfig::default());
        tracker.declare_shader_writable(0x2000_0000, 128 * 1024);
        assert_eq!(tracker.observe_cpu_write(0x2001_0008, 12), 1);

        let mut guest = vec![0u8; 32];
        guest[8..12].copy_from_slice(&0x1122_3344u32.to_le_bytes());
        guest[24..28].copy_from_slice(&0x5566_7788u32.to_le_bytes());
        let mut shadow = vec![0u8; 32];
        let mut out = Vec::new();
        let mut stats = CoherentSyncStats::default();

        // Unobserved block emits nothing.
        assert_eq!(
            tracker.diff_to_scatter_entries(
                0x2000_0000,
                100,
                &guest,
                &mut shadow,
                &mut out,
                &mut stats
            ),
            0
        );
        assert!(out.is_empty());

        // Observed block streams only changed `(dword_offset, value)` pairs.
        assert_eq!(
            tracker.diff_to_scatter_entries(
                0x2001_0000,
                100,
                &guest,
                &mut shadow,
                &mut out,
                &mut stats
            ),
            2
        );
        assert_eq!(out, vec![(102, 0x1122_3344), (106, 0x5566_7788)]);
        assert_eq!(stats.blocks_scanned, 1);
        assert_eq!(stats.dwords_changed, 2);
        assert_eq!(stats.bytes_pushed, 8);
        assert_eq!(shadow, guest);

        // Second pass with no new CPU writes emits 0 entries.
        out.clear();
        assert_eq!(
            tracker.diff_to_scatter_entries(
                0x2001_0000,
                100,
                &guest,
                &mut shadow,
                &mut out,
                &mut stats
            ),
            0
        );
        assert!(out.is_empty());
    }
}
