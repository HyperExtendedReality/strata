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
        let enabled = std::env::var("STRATA_RANGE_LOCK")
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
}
