//! Per-address-range RwLock (`STRATA_RANGE_LOCK`).
//!
//! Replaces coarse global memory locks with striped address-range `RwLock`s so
//! disjoint guest VA ranges can be read/copied in parallel without stalling.

use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Number of address-range lock stripes (power of two).
pub const RANGE_LOCK_STRIPES: usize = 64;
/// Default granule per stripe (2 MiB).
pub const RANGE_LOCK_GRANULE_SHIFT: u32 = 21;

/// Striped per-address-range `RwLock` table (`STRATA_RANGE_LOCK`).
pub struct RangeLockTable {
    pub enabled: bool,
    stripes: Vec<RwLock<()>>,
}

impl Default for RangeLockTable {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_RANGE_LOCK")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self::new(enabled)
    }
}

impl RangeLockTable {
    pub fn new(enabled: bool) -> Self {
        let mut stripes = Vec::with_capacity(RANGE_LOCK_STRIPES);
        for _ in 0..RANGE_LOCK_STRIPES {
            stripes.push(RwLock::new(()));
        }
        Self { enabled, stripes }
    }

    #[inline]
    pub fn stripe_for(&self, va: u64) -> usize {
        if !self.enabled {
            return 0;
        }
        ((va >> RANGE_LOCK_GRANULE_SHIFT) as usize) & (RANGE_LOCK_STRIPES - 1)
    }

    pub fn read_va(&self, va: u64) -> RwLockReadGuard<'_, ()> {
        let idx = self.stripe_for(va);
        self.stripes[idx].read().unwrap_or_else(|e| e.into_inner())
    }

    pub fn write_va(&self, va: u64) -> RwLockWriteGuard<'_, ()> {
        let idx = self.stripe_for(va);
        self.stripes[idx].write().unwrap_or_else(|e| e.into_inner())
    }

    /// Distinct stripe indices covering `[va, va + len)` in ascending order
    /// (the lock order, so overlapping range locks cannot deadlock). Ranges
    /// that wrap the address space are clamped to `u64::MAX`; a range spanning
    /// every stripe returns all of them.
    pub fn stripes_for_range(&self, va: u64, len: u64) -> Vec<usize> {
        if !self.enabled {
            return vec![0];
        }
        let last = va.saturating_add(len.max(1) - 1);
        let (first_g, last_g) = (
            va >> RANGE_LOCK_GRANULE_SHIFT,
            last >> RANGE_LOCK_GRANULE_SHIFT,
        );
        let mut v: Vec<usize> = if last_g - first_g >= RANGE_LOCK_STRIPES as u64 {
            (0..RANGE_LOCK_STRIPES).collect()
        } else {
            (first_g..=last_g)
                .map(|g| (g as usize) & (RANGE_LOCK_STRIPES - 1))
                .collect()
        };
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Exclusive guards over every stripe a range touches (a copy that straddles
    /// a 2 MiB granule must not race a writer in the next one).
    pub fn write_range(&self, va: u64, len: u64) -> Vec<RwLockWriteGuard<'_, ()>> {
        self.stripes_for_range(va, len)
            .into_iter()
            .map(|i| self.stripes[i].write().unwrap_or_else(|e| e.into_inner()))
            .collect()
    }

    /// Shared guards over every stripe a range touches.
    pub fn read_range(&self, va: u64, len: u64) -> Vec<RwLockReadGuard<'_, ()>> {
        self.stripes_for_range(va, len)
            .into_iter()
            .map(|i| self.stripes[i].read().unwrap_or_else(|e| e.into_inner()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_disjoint_ranges_to_distinct_stripes() {
        let tbl = RangeLockTable::new(true);
        let s0 = tbl.stripe_for(0x0000_0000);
        let s1 = tbl.stripe_for(0x0020_0000);
        assert_ne!(s0, s1);

        let _r0 = tbl.read_va(0x0000_0000);
        let _w1 = tbl.write_va(0x0020_0000);
    }

    #[test]
    fn range_locks_cover_straddling_and_wrapping_ranges() {
        let tbl = RangeLockTable::new(true);
        let g = 1u64 << RANGE_LOCK_GRANULE_SHIFT;
        assert_eq!(tbl.stripes_for_range(g - 1, 2), vec![0, 1]);
        assert_eq!(tbl.stripes_for_range(0, 0), vec![0]);
        assert_eq!(tbl.stripes_for_range(0, u64::MAX).len(), RANGE_LOCK_STRIPES);
        assert!(tbl.stripes_for_range(u64::MAX - 1, 100).len() <= 2);
        // Stripe wraparound stays sorted and unique.
        let s = tbl.stripes_for_range(63 * g + g - 1, 2);
        assert_eq!(s, vec![0, 63]);
        let _a = tbl.write_range(g - 1, 2);
        let _b = tbl.read_range(5 * g, 10);
        assert_eq!(
            RangeLockTable::new(false).stripes_for_range(g, g * 9),
            vec![0]
        );
    }
}
