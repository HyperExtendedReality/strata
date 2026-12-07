//! Direct `VirtualAlloc` big-block allocator (`STRATA_BIG_DIRECT`).
//!
//! Routes large allocations (>= threshold, default 4 MiB) straight to OS virtual
//! memory, bypassing the process heap lock and returning pages immediately on free.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Default threshold above which allocations bypass the process heap (4 MiB).
pub const DEFAULT_BIG_DIRECT_THRESHOLD: usize = 4 * 1024 * 1024;

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(
        lp_address: *mut core::ffi::c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut core::ffi::c_void;
    fn VirtualFree(lp_address: *mut core::ffi::c_void, dw_size: usize, dw_free_type: u32) -> i32;
}

#[cfg(windows)]
const MEM_COMMIT_RESERVE: u32 = 0x0000_1000 | 0x0000_2000;
#[cfg(windows)]
const MEM_RELEASE: u32 = 0x0000_8000;
#[cfg(windows)]
const PAGE_READWRITE: u32 = 0x04;

/// A big block backed either by direct OS `VirtualAlloc` or standard `Vec<u8>`.
pub struct BigDirectBlock {
    ptr: *mut u8,
    len: usize,
    direct_os: bool,
    /// Live-bytes counter of the allocator that charged this block (decremented on drop).
    live: Option<Arc<AtomicU64>>,
}

// SAFETY: `BigDirectBlock` owns its exclusive memory region.
unsafe impl Send for BigDirectBlock {}
unsafe impl Sync for BigDirectBlock {}

impl BigDirectBlock {
    /// Allocate a zero-initialized block of `len` bytes.
    pub fn alloc(len: usize, use_direct: bool) -> Option<Self> {
        if len == 0 {
            return None;
        }
        #[cfg(windows)]
        if use_direct {
            // SAFETY: OS VirtualAlloc returns page-aligned zeroed RW memory or null.
            let raw = unsafe {
                VirtualAlloc(
                    core::ptr::null_mut(),
                    len,
                    MEM_COMMIT_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !raw.is_null() {
                return Some(Self {
                    ptr: raw.cast::<u8>(),
                    len,
                    direct_os: true,
                    live: None,
                });
            }
        }
        let _ = use_direct;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).ok()?;
        buf.resize(len, 0);
        // `into_boxed_slice` guarantees capacity == len, which `Drop` relies on.
        let ptr = Box::into_raw(buf.into_boxed_slice()).cast::<u8>();
        Some(Self {
            ptr,
            len,
            direct_os: false,
            live: None,
        })
    }

    pub fn is_direct_os(&self) -> bool {
        self.direct_os
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` initialized bytes for the lifetime of `self`.
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is exclusively owned and valid for `len` bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for BigDirectBlock {
    fn drop(&mut self) {
        if let Some(live) = self.live.take() {
            live.fetch_sub(self.len as u64, Ordering::Relaxed);
        }
        if self.ptr.is_null() || self.len == 0 {
            return;
        }
        #[cfg(windows)]
        if self.direct_os {
            // SAFETY: `ptr` was allocated by `VirtualAlloc` with `MEM_RESERVE`.
            unsafe {
                let _ = VirtualFree(self.ptr.cast::<core::ffi::c_void>(), 0, MEM_RELEASE);
            }
            return;
        }
        // SAFETY: `ptr` came from `Box<[u8]>::into_raw` of exactly `len` bytes.
        unsafe {
            drop(Box::from_raw(core::ptr::slice_from_raw_parts_mut(
                self.ptr, self.len,
            )));
        }
    }
}

/// Big-block allocator controller (`STRATA_BIG_DIRECT`).
#[derive(Debug)]
pub struct BigDirectAllocator {
    pub enabled: bool,
    pub threshold_bytes: usize,
    /// Bytes currently held by live direct-OS blocks (decremented when a block drops).
    pub live_direct_bytes: Arc<AtomicU64>,
    pub direct_alloc_count: AtomicU64,
}

impl Default for BigDirectAllocator {
    fn default() -> Self {
        let enabled = crate::envx::var("STRATA_BIG_DIRECT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self::new(enabled, DEFAULT_BIG_DIRECT_THRESHOLD)
    }
}

impl BigDirectAllocator {
    pub fn new(enabled: bool, threshold_bytes: usize) -> Self {
        Self {
            enabled,
            threshold_bytes: threshold_bytes.max(65_536),
            live_direct_bytes: Arc::new(AtomicU64::new(0)),
            direct_alloc_count: AtomicU64::new(0),
        }
    }

    pub fn alloc(&self, len: usize) -> Option<BigDirectBlock> {
        let use_direct = self.enabled && len >= self.threshold_bytes;
        let mut block = BigDirectBlock::alloc(len, use_direct)?;
        if block.is_direct_os() {
            block.live = Some(Arc::clone(&self.live_direct_bytes));
            self.live_direct_bytes
                .fetch_add(len as u64, Ordering::Relaxed);
            self.direct_alloc_count.fetch_add(1, Ordering::Relaxed);
        }
        Some(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_and_writes_big_direct_block() {
        let alloc = BigDirectAllocator::new(true, 65_536);
        let mut blk = alloc.alloc(131_072).expect("big block allocated");
        assert_eq!(blk.len(), 131_072);
        blk.as_mut_slice()[0] = 0x5A;
        blk.as_mut_slice()[131_071] = 0xA5;
        assert_eq!(blk.as_slice()[0], 0x5A);
        assert_eq!(blk.as_slice()[131_071], 0xA5);
        #[cfg(windows)]
        assert!(blk.is_direct_os());
    }

    #[test]
    fn live_bytes_return_to_zero_when_blocks_drop() {
        let alloc = BigDirectAllocator::new(true, 65_536);
        let a = alloc.alloc(131_072).unwrap();
        let b = alloc.alloc(65_536).unwrap();
        #[cfg(windows)]
        {
            assert_eq!(alloc.live_direct_bytes.load(Ordering::Relaxed), 196_608);
            drop(a);
            assert_eq!(alloc.live_direct_bytes.load(Ordering::Relaxed), 65_536);
        }
        drop(b);
        #[cfg(not(windows))]
        drop(a);
        assert_eq!(alloc.live_direct_bytes.load(Ordering::Relaxed), 0);
        // Below threshold, zero length and absurd sizes fail without panicking.
        assert!(alloc.alloc(0).is_none());
        assert!(alloc.alloc(usize::MAX / 2).is_none());
        let small = alloc.alloc(1024).unwrap();
        assert!(!small.is_direct_os());
    }
}
