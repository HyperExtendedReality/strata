//! Placed-copy render-target and buffer forwarding table (`port_rt`).
//!
//! When the title copies a placed render target or buffer from `src_va` to
//! `dst_va` on the GPU, subsequent GPU readers of `dst_va` can forward directly
//! to the live `src_va` backing without triggering a redundant GPU→CPU
//! copy-back and CPU→GPU re-upload. Any write or invalidation overlapping
//! either `src_va` or `dst_va` retires the affected forwarding entries.

use std::collections::HashMap;

/// A single placed-copy forwarding record (`dst_va -> src_va`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlacedCopyEntry {
    pub dst_va: u64,
    pub src_va: u64,
    pub size: u64,
    pub epoch: u64,
}

/// Statistics for placed-copy forwarding lookups and invalidations.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PortRtStats {
    pub forwards_recorded: u64,
    pub forwards_hit: u64,
    pub invalidations: u64,
}

/// Tracks active GPU-to-GPU placed copies so reads of `dst_va` resolve to the
/// live `src_va` backing in O(1) per hop (with cycle protection).
#[derive(Debug, Default)]
pub struct PlacedCopyForwarder {
    entries: HashMap<u64, PlacedCopyEntry>,
    epoch: u64,
    stats: PortRtStats,
}

impl PlacedCopyForwarder {
    /// Maximum transitive forwarding hops before bailing out on a cycle.
    pub const MAX_HOPS: usize = 8;

    pub fn new() -> Self {
        Self::default()
    }

    /// Record a placed copy from `src_va..src_va+size` to `dst_va..dst_va+size`.
    /// Self-copies and zero-length copies are ignored.
    pub fn record_copy(&mut self, dst_va: u64, src_va: u64, size: u64) {
        if size == 0 || dst_va == src_va {
            return;
        }
        // Any existing forward whose destination overlaps the new destination is stale.
        self.invalidate_range(dst_va, size);
        self.epoch = self.epoch.wrapping_add(1);
        self.entries.insert(
            dst_va,
            PlacedCopyEntry {
                dst_va,
                src_va,
                size,
                epoch: self.epoch,
            },
        );
        self.stats.forwards_recorded += 1;
    }

    /// Resolve `va` (for a read of `size` bytes) through any active placed-copy
    /// forwarding chain. Returns `(resolved_va, hops)` where `hops == 0` means
    /// no forwarding applied.
    pub fn resolve_read(&mut self, va: u64, size: u64) -> (u64, usize) {
        if size == 0 || self.entries.is_empty() {
            return (va, 0);
        }
        let mut current = va;
        let mut hops = 0;
        while hops < Self::MAX_HOPS {
            let Some(entry) = self.entries.get(&current) else {
                break;
            };
            if size > entry.size {
                break;
            }
            if entry.src_va == va {
                // Cycle back to origin; stop forwarding.
                return (va, 0);
            }
            current = entry.src_va;
            hops += 1;
        }
        if hops > 0 {
            self.stats.forwards_hit += 1;
        }
        (current, hops)
    }

    /// Invalidate all forwarding entries whose `dst` or `src` overlaps
    /// `[va, va + size)`.
    pub fn invalidate_range(&mut self, va: u64, size: u64) -> usize {
        if size == 0 || self.entries.is_empty() {
            return 0;
        }
        let end = va.saturating_add(size);
        let before = self.entries.len();
        self.entries.retain(|_, e| {
            let dst_end = e.dst_va.saturating_add(e.size);
            let src_end = e.src_va.saturating_add(e.size);
            let overlaps_dst = e.dst_va < end && va < dst_end;
            let overlaps_src = e.src_va < end && va < src_end;
            !(overlaps_dst || overlaps_src)
        });
        let removed = before - self.entries.len();
        self.stats.invalidations += removed as u64;
        removed
    }

    pub fn clear(&mut self) {
        self.stats.invalidations += self.entries.len() as u64;
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn stats(&self) -> PortRtStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forwards_transitive_placed_copies_and_invalidates_on_write() {
        let mut fwd = PlacedCopyForwarder::new();
        fwd.record_copy(0x2000, 0x1000, 4096);
        fwd.record_copy(0x3000, 0x2000, 4096);

        assert_eq!(fwd.resolve_read(0x3000, 4096), (0x1000, 2));
        assert_eq!(fwd.resolve_read(0x2000, 2048), (0x1000, 1));
        // Read larger than copied size does not forward.
        assert_eq!(fwd.resolve_read(0x2000, 8192), (0x2000, 0));

        // Writing to the original source invalidates entries referencing it.
        assert_eq!(fwd.invalidate_range(0x1000, 64), 1);
        assert_eq!(fwd.resolve_read(0x2000, 4096), (0x2000, 0));
        assert_eq!(fwd.stats().forwards_hit, 2);
    }

    #[test]
    fn guards_against_forwarding_cycles() {
        let mut fwd = PlacedCopyForwarder::new();
        fwd.record_copy(0x2000, 0x1000, 4096);
        // Directly insert a cyclic back-edge to verify cycle protection.
        fwd.entries.insert(
            0x1000,
            PlacedCopyEntry {
                dst_va: 0x1000,
                src_va: 0x2000,
                size: 4096,
                epoch: 99,
            },
        );
        assert_eq!(fwd.resolve_read(0x2000, 4096), (0x2000, 0));
    }
}
