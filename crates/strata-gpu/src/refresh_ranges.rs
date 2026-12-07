//! Sparse shadow refresh range separation (`RefreshRanges`), written-range
//! selective refresh invalidation (`STRATA_WRITTEN_RANGE` / `SCARLETT_WRITTEN_RANGE`) (#11),
//! and trusted dirty-mip span clamping (#12).

/// Half-open byte range `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64,
}

impl ByteRange {
    pub const fn new(start: u64, end: u64) -> Self {
        Self { start, end }
    }

    pub const fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    pub const fn overlaps(&self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Separate sparse shadow refresh ranges across submission planning (`RefreshRanges`).
/// Maintains sorted, coalesced ranges that need GPU shadow refresh, and supports
/// selective invalidation of only overlapping refreshed copies on title writes.
#[derive(Debug, Default, Clone)]
pub struct RefreshRanges {
    ranges: Vec<ByteRange>,
    /// Refreshed copy records `(copy_id, range)` for selective invalidation.
    refreshed_copies: Vec<(u64, ByteRange)>,
}

impl RefreshRanges {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a dirty shadow range and coalesces overlapping/adjacent intervals.
    pub fn insert(&mut self, start: u64, end: u64) {
        if end <= start {
            return;
        }
        self.ranges.push(ByteRange::new(start, end));
        self.ranges.sort_unstable();
        let mut merged: Vec<ByteRange> = Vec::with_capacity(self.ranges.len());
        for r in self.ranges.drain(..) {
            if let Some(last) = merged.last_mut()
                && r.start <= last.end
            {
                last.end = last.end.max(r.end);
            } else {
                merged.push(r);
            }
        }
        self.ranges = merged;
    }

    /// Returns the coalesced sparse refresh ranges for submission planning.
    pub fn ranges(&self) -> &[ByteRange] {
        &self.ranges
    }

    /// Drains all planned refresh ranges after submission.
    pub fn drain(&mut self) -> Vec<ByteRange> {
        std::mem::take(&mut self.ranges)
    }

    /// Records a refreshed shadow copy covering `[start, end)`.
    pub fn record_refreshed_copy(&mut self, copy_id: u64, start: u64, end: u64) {
        if end > start {
            self.refreshed_copies
                .push((copy_id, ByteRange::new(start, end)));
        }
    }

    /// Written-range selective invalidation (`STRATA_WRITTEN_RANGE=1` / `SCARLETT_WRITTEN_RANGE=1`):
    /// invalidates and returns ONLY the `copy_id`s whose range overlaps `[write_start, write_end)`.
    pub fn invalidate_written_range(&mut self, write_start: u64, write_end: u64) -> Vec<u64> {
        if write_end <= write_start {
            return Vec::new();
        }
        let written = ByteRange::new(write_start, write_end);
        let mut invalidated = Vec::new();
        self.refreshed_copies.retain(|&(id, range)| {
            if range.overlaps(written) {
                invalidated.push(id);
                false
            } else {
                true
            }
        });
        invalidated
    }
}

/// Whether written-range selective invalidation is enabled.
pub fn written_range_enabled_from<F>(get: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    get("STRATA_WRITTEN_RANGE")
        .or_else(|| get("SCARLETT_WRITTEN_RANGE"))
        .is_none_or(|v| v.trim() != "0")
}

/// Clamps a trusted dirty-mip read range `[dirty_start, dirty_end)` to the
/// selected texture span `[tex_start, tex_end)` (#12).
/// Returns `None` if there is no overlap.
pub fn clamp_trusted_dirty_mip_span(
    dirty_start: u64,
    dirty_end: u64,
    tex_start: u64,
    tex_end: u64,
) -> Option<ByteRange> {
    let clamped_start = dirty_start.max(tex_start);
    let clamped_end = dirty_end.min(tex_end);
    if clamped_end > clamped_start {
        Some(ByteRange::new(clamped_start, clamped_end))
    } else {
        None
    }
}

/// Default cap on retained physical-page write ranges for one-shot decoration/ped bakes (`4.5`).
pub const ONE_SHOT_BAKE_RANGE_CAP: usize = 16_384;

/// Retains physical-page write ranges for one-shot decoration/ped bakes and
/// compacts/coalesces adjacent ranges when the cap (16,384) is reached instead
/// of dropping writes (`4.5`).
#[derive(Debug, Clone)]
pub struct OneShotBakeWriteRanges {
    ranges: Vec<ByteRange>,
    cap: usize,
    pub compactions: u64,
}

impl Default for OneShotBakeWriteRanges {
    fn default() -> Self {
        Self::with_cap(ONE_SHOT_BAKE_RANGE_CAP)
    }
}

impl OneShotBakeWriteRanges {
    pub fn with_cap(cap: usize) -> Self {
        Self {
            ranges: Vec::new(),
            cap: cap.max(1),
            compactions: 0,
        }
    }

    pub fn push(&mut self, start: u64, end: u64) {
        if end <= start {
            return;
        }
        self.ranges.push(ByteRange::new(start, end));
        if self.ranges.len() > self.cap {
            self.compact();
        }
    }

    /// Coalesces overlapping and adjacent ranges; if still above `cap`, widens
    /// the merge gap by powers of two (starting at 4 KiB) until `len <= cap`
    /// so no written pages are dropped.
    pub fn compact(&mut self) {
        if self.ranges.len() <= 1 {
            return;
        }
        self.compactions += 1;
        self.ranges.sort_unstable();
        let mut gap = 0u64;
        loop {
            let mut merged: Vec<ByteRange> = Vec::with_capacity(self.ranges.len());
            for r in self.ranges.drain(..) {
                if let Some(last) = merged.last_mut()
                    && r.start <= last.end.saturating_add(gap)
                {
                    last.end = last.end.max(r.end);
                } else {
                    merged.push(r);
                }
            }
            self.ranges = merged;
            if self.ranges.len() <= self.cap || self.ranges.len() <= 1 {
                break;
            }
            gap = if gap == 0 {
                4096
            } else {
                gap.saturating_mul(2)
            };
        }
    }

    pub fn ranges(&self) -> &[ByteRange] {
        &self.ranges
    }

    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refresh_ranges_coalesces_and_selectively_invalidates_written_copies() {
        let mut rr = RefreshRanges::new();
        rr.insert(0x1000, 0x2000);
        rr.insert(0x2000, 0x3000);
        rr.insert(0x5000, 0x6000);
        assert_eq!(
            rr.ranges(),
            &[
                ByteRange::new(0x1000, 0x3000),
                ByteRange::new(0x5000, 0x6000)
            ]
        );

        rr.record_refreshed_copy(1, 0x1000, 0x2000);
        rr.record_refreshed_copy(2, 0x4000, 0x5000);
        rr.record_refreshed_copy(3, 0x8000, 0x9000);

        let inv = rr.invalidate_written_range(0x1800, 0x4200);
        assert_eq!(inv, vec![1, 2]);
        // Copy 3 was untouched
        assert_eq!(rr.invalidate_written_range(0x8500, 0x8600), vec![3]);
    }

    #[test]
    fn trusted_dirty_mip_span_clamps_to_selected_texture() {
        assert_eq!(
            clamp_trusted_dirty_mip_span(0x0800, 0x3000, 0x1000, 0x2000),
            Some(ByteRange::new(0x1000, 0x2000))
        );
        assert_eq!(
            clamp_trusted_dirty_mip_span(0x0000, 0x0800, 0x1000, 0x2000),
            None
        );
    }

    #[test]
    fn one_shot_bake_write_ranges_compacts_past_cap_without_dropping() {
        let mut bake = OneShotBakeWriteRanges::with_cap(4);
        for i in 0..10u64 {
            bake.push(i * 4096, (i + 1) * 4096);
        }
        assert!(bake.len() <= 4);
        assert!(bake.compactions >= 1);
        bake.compact();
        assert_eq!(bake.ranges(), &[ByteRange::new(0, 10 * 4096)]);
    }
}
