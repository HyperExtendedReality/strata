//! Working-set & Rust/host heap memory attribution (`STRATA_MEMDIAG`).
//!
//! Provides a lock-free `CountingAllocator` (`GlobalAlloc` wrapper) that tracks
//! live bytes across 5 size classes, 64 KiB+ peak bytes, and 64 MiB+ large
//! allocations, plus Windows process working-set/commit sampling.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

const BIG_THRESHOLD: usize = 64 << 20;
const PEAK_THRESHOLD: usize = 64 << 10;

pub const SIZE_CLASSES: [&str; 5] = [
    "under 1 KiB",
    "1-64 KiB",
    "64 KiB-1 MiB",
    "1-64 MiB",
    "64 MiB+",
];

#[repr(C, align(64))]
struct LiveCounters {
    all: AtomicI64,
    sized: [AtomicI64; 5],
}

static LIVE: LiveCounters = LiveCounters {
    all: AtomicI64::new(0),
    sized: [const { AtomicI64::new(0) }; 5],
};
static PEAK: AtomicI64 = AtomicI64::new(0);
static BIG_LIVE: AtomicI64 = AtomicI64::new(0);
static BIG_COUNT: AtomicI64 = AtomicI64::new(0);

#[inline]
pub fn size_class_index(n: usize) -> usize {
    match n {
        0..=0x3ff => 0,
        0x400..=0xffff => 1,
        0x1_0000..=0xf_ffff => 2,
        0x10_0000..=0x3ff_ffff => 3,
        _ => 4,
    }
}

#[inline]
pub fn record_alloc(n: usize) {
    let now = LIVE.all.fetch_add(n as i64, Relaxed) + n as i64;
    LIVE.sized[size_class_index(n)].fetch_add(n as i64, Relaxed);
    if n >= PEAK_THRESHOLD {
        PEAK.fetch_max(now, Relaxed);
    }
    if n >= BIG_THRESHOLD {
        BIG_LIVE.fetch_add(n as i64, Relaxed);
        BIG_COUNT.fetch_add(1, Relaxed);
    }
}

#[inline]
pub fn record_dealloc(n: usize) {
    LIVE.all.fetch_sub(n as i64, Relaxed);
    LIVE.sized[size_class_index(n)].fetch_sub(n as i64, Relaxed);
    if n >= BIG_THRESHOLD {
        BIG_LIVE.fetch_sub(n as i64, Relaxed);
        BIG_COUNT.fetch_sub(1, Relaxed);
    }
}

/// Global allocator wrapper around `System` that attributes Rust heap usage.
pub struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            record_alloc(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_dealloc(layout.size());
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            record_alloc(layout.size());
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            record_dealloc(layout.size());
            record_alloc(new_size);
        }
        p
    }
}

/// Point-in-time snapshot of Rust heap & OS working-set counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemDiagSnapshot {
    pub rust_live_bytes: i64,
    pub rust_peak_bytes: i64,
    pub rust_sized_bytes: [i64; 5],
    pub big_live_bytes: i64,
    pub big_count: i64,
    pub working_set_bytes: u64,
    pub private_commit_bytes: u64,
}

impl MemDiagSnapshot {
    /// Format a concise `memdiag:` summary line.
    pub fn format_line(&self) -> String {
        let mb = |b: i64| b as f64 / (1024.0 * 1024.0);
        format!(
            "memdiag: ws={:.1} MiB commit={:.1} MiB rust={:.1} MiB (peak={:.1} MiB, big={} / {:.1} MiB)",
            self.working_set_bytes as f64 / (1024.0 * 1024.0),
            self.private_commit_bytes as f64 / (1024.0 * 1024.0),
            mb(self.rust_live_bytes),
            mb(self.rust_peak_bytes),
            self.big_count,
            mb(self.big_live_bytes),
        )
    }
}

/// Capture the current `MemDiagSnapshot` (including OS working set on Windows).
pub fn snapshot() -> MemDiagSnapshot {
    let (ws, commit) = query_process_memory();
    MemDiagSnapshot {
        rust_live_bytes: LIVE.all.load(Relaxed),
        rust_peak_bytes: PEAK.load(Relaxed),
        rust_sized_bytes: [
            LIVE.sized[0].load(Relaxed),
            LIVE.sized[1].load(Relaxed),
            LIVE.sized[2].load(Relaxed),
            LIVE.sized[3].load(Relaxed),
            LIVE.sized[4].load(Relaxed),
        ],
        big_live_bytes: BIG_LIVE.load(Relaxed),
        big_count: BIG_COUNT.load(Relaxed),
        working_set_bytes: ws,
        private_commit_bytes: commit,
    }
}

#[cfg(windows)]
fn query_process_memory() -> (u64, u64) {
    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
    }
    let mut counters = ProcessMemoryCountersEx {
        cb: std::mem::size_of::<ProcessMemoryCountersEx>() as u32,
        ..Default::default()
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    if ok != 0 {
        (
            counters.working_set_size as u64,
            counters.private_usage as u64,
        )
    } else {
        (0, 0)
    }
}

#[cfg(not(windows))]
fn query_process_memory() -> (u64, u64) {
    (0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_size_classes_and_formats_snapshot() {
        let before = snapshot();
        record_alloc(128 * 1024);
        let mid = snapshot();
        assert_eq!(mid.rust_live_bytes - before.rust_live_bytes, 128 * 1024);
        assert_eq!(
            mid.rust_sized_bytes[2] - before.rust_sized_bytes[2],
            128 * 1024
        );
        assert!(mid.format_line().starts_with("memdiag:"));
        record_dealloc(128 * 1024);
    }
}
