//! Deferred GPU readback materialization on OS file I/O (`lazy_io`).
//!
//! When GPU readback buffers are backed by `PAGE_GUARD` / `PAGE_NOACCESS` title
//! memory until CPU access, passing those pointers directly to kernel `ReadFile`
//! or `WriteFile` can fail with `ERROR_NOACCESS` (998) because kernel-mode I/O
//! does not always invoke the user-mode VEH handler cleanly.
//!
//! This module tracks guarded title ranges and exposes [`pre_read_file`] and
//! [`pre_write_file`] hooks that materialize any overlapping deferred GPU
//! readbacks before the OS file I/O syscall executes.

use std::sync::{Mutex, OnceLock};

/// A guarded title memory range backed by a deferred GPU readback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuardedRange {
    pub base: usize,
    pub len: usize,
    pub tag: u64,
    pub materialized: bool,
}

impl GuardedRange {
    #[inline]
    pub fn end(&self) -> usize {
        self.base.saturating_add(self.len)
    }

    #[inline]
    pub fn overlaps(&self, addr: usize, len: usize) -> bool {
        if self.len == 0 || len == 0 {
            return false;
        }
        let other_end = addr.saturating_add(len);
        self.base < other_end && addr < self.end()
    }
}

/// Direction of the pending OS file I/O operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoDirection {
    /// `ReadFile` writing into title memory (requires writeable backing).
    ReadIntoTitle,
    /// `WriteFile` reading from title memory (requires latest GPU readback data).
    WriteFromTitle,
}

/// Registry of deferred GPU readback ranges that must be materialized before
/// OS file I/O touches them.
#[derive(Default)]
pub struct LazyIoRegistry {
    ranges: Mutex<Vec<GuardedRange>>,
}

impl LazyIoRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a guarded title range. Zero-length ranges are ignored.
    pub fn register(&self, base: usize, len: usize, tag: u64) {
        if len == 0 {
            return;
        }
        let mut guard = self.ranges.lock().unwrap();
        if let Some(existing) = guard
            .iter_mut()
            .find(|r| r.base == base && r.len == len && r.tag == tag)
        {
            existing.materialized = false;
            return;
        }
        guard.push(GuardedRange {
            base,
            len,
            tag,
            materialized: false,
        });
    }

    /// Unregister a previously registered range (e.g., on resource free).
    pub fn unregister(&self, base: usize, tag: u64) {
        let mut guard = self.ranges.lock().unwrap();
        guard.retain(|r| !(r.base == base && r.tag == tag));
    }

    /// Materialize all unmaterialized guarded ranges overlapping `[addr, addr + len)`.
    ///
    /// Returns the number of ranges materialized. Zero-length buffers return `0`
    /// immediately without locking.
    pub fn materialize_overlapping<F>(
        &self,
        addr: usize,
        len: usize,
        _dir: IoDirection,
        mut materialize: F,
    ) -> usize
    where
        F: FnMut(GuardedRange),
    {
        if len == 0 || addr == 0 {
            return 0;
        }
        let mut to_materialize = Vec::new();
        {
            let mut guard = self.ranges.lock().unwrap();
            for r in guard.iter_mut() {
                if !r.materialized && r.overlaps(addr, len) {
                    r.materialized = true;
                    to_materialize.push(*r);
                }
            }
        }
        let count = to_materialize.len();
        for r in to_materialize {
            materialize(r);
        }
        count
    }

    /// Returns the number of currently tracked guarded ranges.
    pub fn len(&self) -> usize {
        self.ranges.lock().unwrap().len()
    }

    /// Returns `true` if no guarded ranges are registered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Global lazy-I/O registry shared between `files.rs` and GPU readback hooks.
pub fn global_registry() -> &'static LazyIoRegistry {
    static REG: OnceLock<LazyIoRegistry> = OnceLock::new();
    REG.get_or_init(LazyIoRegistry::new)
}

/// Hook called before OS `ReadFile` writes into `[buf_addr, buf_addr + len)`.
pub fn pre_read_file<F>(buf_addr: usize, len: usize, materialize: F) -> usize
where
    F: FnMut(GuardedRange),
{
    global_registry().materialize_overlapping(buf_addr, len, IoDirection::ReadIntoTitle, materialize)
}

/// Hook called before OS `WriteFile` reads from `[buf_addr, buf_addr + len)`.
pub fn pre_write_file<F>(buf_addr: usize, len: usize, materialize: F) -> usize
where
    F: FnMut(GuardedRange),
{
    global_registry().materialize_overlapping(buf_addr, len, IoDirection::WriteFromTitle, materialize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn materializes_overlapping_ranges_once_and_ignores_zero_len() {
        let reg = LazyIoRegistry::new();
        reg.register(0x1000, 0x2000, 1);
        reg.register(0x5000, 0x1000, 2);
        reg.register(0x9000, 0, 3); // zero-length ignored
        assert_eq!(reg.len(), 2);

        // Zero-length I/O is a no-op
        let mut seen = Vec::new();
        assert_eq!(
            reg.materialize_overlapping(0x1000, 0, IoDirection::WriteFromTitle, |r| seen.push(r.tag)),
            0
        );
        assert!(seen.is_empty());

        // Non-overlapping I/O is a no-op
        assert_eq!(
            reg.materialize_overlapping(0x3000, 0x1000, IoDirection::ReadIntoTitle, |r| seen.push(r.tag)),
            0
        );

        // Overlapping I/O materializes tag 1
        assert_eq!(
            reg.materialize_overlapping(0x2800, 0x1000, IoDirection::WriteFromTitle, |r| seen.push(r.tag)),
            1
        );
        assert_eq!(seen, vec![1]);

        // Second overlapping I/O on already-materialized range is a fast-path no-op
        assert_eq!(
            reg.materialize_overlapping(0x1000, 0x500, IoDirection::WriteFromTitle, |r| seen.push(r.tag)),
            0
        );

        reg.unregister(0x1000, 1);
        assert_eq!(reg.len(), 1);
    }
}
