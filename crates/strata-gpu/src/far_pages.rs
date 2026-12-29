//! Linux 2 MiB transparent huge-page promotion (`MADV_HUGEPAGE` / `MADV_COLLAPSE`)
//! and far-page read-through RAM cache for write-combined VRAM (`STRATA_FAR_PAGES`).

use std::collections::HashMap;

/// 64 KiB granularity for far-page VRAM/RAM unit caching.
pub const FAR_UNIT_BYTES: usize = 64 * 1024;
/// 2 MiB huge-page size on x86-64.
pub const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

/// Policy for `STRATA_FAR_PAGES` (`auto` | `1` | `0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FarPagesPolicy {
    #[default]
    Auto,
    ForceOn,
    Off,
}

impl FarPagesPolicy {
    pub fn from_env() -> Self {
        Self::parse(crate::envx::var("STRATA_FAR_PAGES").ok().as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "false" | "off" | "no") => Self::Off,
            Some("1" | "true" | "on" | "yes") => Self::ForceOn,
            _ => Self::Auto,
        }
    }

    pub fn enabled(self) -> bool {
        match self {
            Self::Off => false,
            Self::ForceOn => true,
            Self::Auto => cfg!(target_os = "linux"),
        }
    }
}

/// Advises the OS to back `[ptr, ptr + len)` with 2 MiB transparent huge pages
/// (`MADV_HUGEPAGE` + optional `MADV_COLLAPSE`) on Linux. No-op on other OSes.
///
/// # Safety
/// `ptr` must be a valid mapping for `len` bytes.
pub unsafe fn promote_hugepages(ptr: *mut u8, len: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        if ptr.is_null() || len < HUGE_PAGE_BYTES {
            return false;
        }
        const MADV_HUGEPAGE: i32 = 14;
        const MADV_COLLAPSE: i32 = 25;
        unsafe extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
        }
        let ok = unsafe { madvise(ptr.cast(), len, MADV_HUGEPAGE) == 0 };
        if ok {
            // Best-effort eager collapse on Linux >= 6.1 (ignore EINVAL/EAGAIN).
            let _ = unsafe { madvise(ptr.cast(), len, MADV_COLLAPSE) };
        }
        ok
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, len);
        false
    }
}

/// Residency state of a 64 KiB far-page unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FarUnitState {
    VramDirect,
    RamCached { last_access_tick: u64 },
}

/// Tracks 64 KiB read-through RAM cache units for write-combined VRAM and ages
/// idle units back to VRAM so CPU reads avoid uncached PCIe stalls.
#[derive(Debug, Default)]
pub struct FarPageCache {
    units: HashMap<u64, FarUnitState>,
    pub read_promotions: u64,
    pub write_demotions: u64,
    pub aged_demotions: u64,
}

impl FarPageCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn unit_base(va: u64) -> u64 {
        va & !(FAR_UNIT_BYTES as u64 - 1)
    }

    /// Promotes a 64 KiB unit to read-only RAM cache on a CPU read fault.
    pub fn on_read_fault(&mut self, va: u64, tick: u64) -> bool {
        let base = Self::unit_base(va);
        let prev = self.units.insert(
            base,
            FarUnitState::RamCached {
                last_access_tick: tick,
            },
        );
        if !matches!(prev, Some(FarUnitState::RamCached { .. })) {
            self.read_promotions += 1;
            true
        } else {
            false
        }
    }

    /// Demotes a 64 KiB unit back to direct WC VRAM on a CPU write fault.
    pub fn on_write_fault(&mut self, va: u64) -> bool {
        let base = Self::unit_base(va);
        if matches!(self.units.get(&base), Some(FarUnitState::RamCached { .. })) {
            self.units.insert(base, FarUnitState::VramDirect);
            self.write_demotions += 1;
            true
        } else {
            false
        }
    }

    /// Ages out RAM-cached units untouched for more than `max_idle_ticks`.
    /// Returns the unit base addresses demoted back to VRAM.
    pub fn age_idle_units(&mut self, now_tick: u64, max_idle_ticks: u64) -> Vec<u64> {
        let mut demoted = Vec::new();
        for (&base, state) in &mut self.units {
            if let FarUnitState::RamCached { last_access_tick } = *state
                && now_tick.saturating_sub(last_access_tick) >= max_idle_ticks
            {
                *state = FarUnitState::VramDirect;
                demoted.push(base);
            }
        }
        self.aged_demotions += demoted.len() as u64;
        demoted
    }

    pub fn state(&self, va: u64) -> FarUnitState {
        self.units
            .get(&Self::unit_base(va))
            .copied()
            .unwrap_or(FarUnitState::VramDirect)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_and_cache_transitions_work() {
        assert_eq!(FarPagesPolicy::parse(None), FarPagesPolicy::Auto);
        assert!(!FarPagesPolicy::parse(Some("off")).enabled());
        assert!(FarPagesPolicy::parse(Some("1")).enabled());

        let mut cache = FarPageCache::new();
        assert_eq!(cache.state(0x10_0123), FarUnitState::VramDirect);
        assert!(cache.on_read_fault(0x10_0123, 10));
        assert_eq!(
            cache.state(0x10_0000),
            FarUnitState::RamCached {
                last_access_tick: 10
            }
        );
        assert!(cache.on_write_fault(0x10_0456));
        assert_eq!(cache.state(0x10_0000), FarUnitState::VramDirect);

        cache.on_read_fault(0x20_0000, 10);
        let aged = cache.age_idle_units(25, 10);
        assert_eq!(aged, vec![0x20_0000]);
        assert_eq!(cache.aged_demotions, 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn promote_hugepages_accepts_2mib_mmap() {
        unsafe extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: isize,
            ) -> *mut std::ffi::c_void;
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        let p = unsafe { mmap(std::ptr::null_mut(), HUGE_PAGE_BYTES, 3, 0x22, -1, 0) };
        assert_ne!(p as isize, -1);
        let _ = unsafe { promote_hugepages(p.cast(), HUGE_PAGE_BYTES) };
        unsafe { munmap(p, HUGE_PAGE_BYTES) };
    }
}
