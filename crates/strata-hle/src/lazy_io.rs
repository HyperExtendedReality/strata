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
//!
//! Integration status: no production path installs guarded ranges today.
//! Strata's GPU readback (`strata_gpu::uma::UmaManager::readback` and its
//! lazy-readback tracker) copies into title memory on demand without arming
//! `PAGE_GUARD` / `PAGE_NOACCESS` on those pages, so file I/O cannot fault on
//! them and `files.rs` deliberately does not call these hooks from its
//! `ReadFile` / `WriteFile` paths. The registry is kept as a tested contract for
//! when readback starts guarding pages: callers must then register a range
//! before protecting it, call [`LazyIoRegistry::try_materialize_overlapping`]
//! before every synchronous and overlapped transfer, and unregister only after
//! the last I/O that may touch the range has completed.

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
    ranges: Mutex<Vec<(u64, GuardedRange)>>,
    next_generation: std::sync::atomic::AtomicU64,
    materialization: Mutex<()>,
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
        let generation = self
            .next_generation
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(existing) = guard
            .iter_mut()
            .find(|(_, r)| r.base == base && r.len == len && r.tag == tag)
        {
            *existing = (
                generation,
                GuardedRange {
                    base,
                    len,
                    tag,
                    materialized: false,
                },
            );
            return;
        }
        guard.push((
            generation,
            GuardedRange {
                base,
                len,
                tag,
                materialized: false,
            },
        ));
    }

    /// Unregister a previously registered range (e.g., on resource free).
    pub fn unregister(&self, base: usize, tag: u64) {
        let mut guard = self.ranges.lock().unwrap();
        guard.retain(|(_, r)| !(r.base == base && r.tag == tag));
    }

    /// Materialize all unmaterialized guarded ranges overlapping `[addr, addr + len)`.
    ///
    /// Infallible convenience wrapper over [`Self::try_materialize_overlapping`]
    /// for callbacks that cannot fail.
    pub fn materialize_overlapping<F>(
        &self,
        addr: usize,
        len: usize,
        dir: IoDirection,
        mut materialize: F,
    ) -> usize
    where
        F: FnMut(GuardedRange),
    {
        match self.try_materialize_overlapping::<_, std::convert::Infallible>(addr, len, dir, |r| {
            materialize(r);
            Ok(())
        }) {
            Ok(count) => count,
            Err((_, never)) => match never {},
        }
    }

    /// Materialize all unmaterialized guarded ranges overlapping `[addr, addr + len)`,
    /// propagating the first callback failure.
    ///
    /// Returns the number of ranges materialized. Zero-length buffers and null
    /// addresses return `Ok(0)` immediately. A range is marked complete only
    /// after its callback returns `Ok`; on the first `Err`, materialization
    /// stops, the failed range (and any not yet visited) stays pending for a
    /// later retry, and `Err((completed, error))` is returned so the caller can
    /// fail the I/O instead of letting the kernel touch unmaterialized memory.
    ///
    /// Consumers are serialized until callbacks finish; callbacks must not
    /// recursively invoke this registry and must return only once the readback
    /// has landed (asynchronous completion is not supported). A registration
    /// that replaces a range while its callback runs gets a new generation and
    /// stays pending.
    pub fn try_materialize_overlapping<F, E>(
        &self,
        addr: usize,
        len: usize,
        _dir: IoDirection,
        mut materialize: F,
    ) -> Result<usize, (usize, E)>
    where
        F: FnMut(GuardedRange) -> Result<(), E>,
    {
        if len == 0 || addr == 0 {
            return Ok(0);
        }
        // Serialize consumers until callbacks finish: a second I/O must not
        // observe a range as ready while its first readback is still running.
        // A poisoned lock is safe to recover because a panicking callback is
        // never marked complete and can be retried by the next consumer.
        let _serial = self
            .materialization
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let to_materialize: Vec<_> = self
            .ranges
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(_, r)| !r.materialized && r.overlaps(addr, len))
            .copied()
            .collect();
        let mut completed = 0;
        for (generation, r) in to_materialize {
            if let Err(error) = materialize(r) {
                return Err((completed, error));
            }
            // Registration may have changed while the callback was running.
            // Never mark a newer registration (or replacement) as complete.
            if let Some((_, current)) = self
                .ranges
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter_mut()
                .find(|(id, _)| *id == generation)
            {
                current.materialized = true;
            }
            completed += 1;
        }
        Ok(completed)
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
    global_registry().materialize_overlapping(
        buf_addr,
        len,
        IoDirection::ReadIntoTitle,
        materialize,
    )
}

/// Hook called before OS `WriteFile` reads from `[buf_addr, buf_addr + len)`.
pub fn pre_write_file<F>(buf_addr: usize, len: usize, materialize: F) -> usize
where
    F: FnMut(GuardedRange),
{
    global_registry().materialize_overlapping(
        buf_addr,
        len,
        IoDirection::WriteFromTitle,
        materialize,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_consumer_waits_for_materialization() {
        use std::sync::{Arc, mpsc};
        use std::time::Duration;
        let reg = Arc::new(LazyIoRegistry::new());
        reg.register(0x1000, 0x100, 1);
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let first = Arc::clone(&reg);
        let t1 = std::thread::spawn(move || {
            first.materialize_overlapping(0x1000, 1, IoDirection::WriteFromTitle, |_| {
                started_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            })
        });
        started_rx.recv().unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        let second = Arc::clone(&reg);
        let t2 = std::thread::spawn(move || {
            let count =
                second.materialize_overlapping(0x1000, 1, IoDirection::WriteFromTitle, |_| {
                    panic!("duplicate callback")
                });
            done_tx.send(count).unwrap();
        });
        assert!(done_rx.recv_timeout(Duration::from_millis(50)).is_err());
        release_tx.send(()).unwrap();
        assert_eq!(t1.join().unwrap(), 1);
        assert_eq!(done_rx.recv_timeout(Duration::from_secs(2)).unwrap(), 0);
        t2.join().unwrap();
    }

    #[test]
    fn panic_or_reregistration_does_not_complete_new_work() {
        let reg = LazyIoRegistry::new();
        reg.register(0x1000, 0x100, 1);
        let result = std::panic::catch_unwind(|| {
            reg.materialize_overlapping(0x1000, 1, IoDirection::ReadIntoTitle, |_| {
                panic!("failed readback")
            })
        });
        assert!(result.is_err());
        assert_eq!(
            reg.materialize_overlapping(0x1000, 1, IoDirection::ReadIntoTitle, |_| {
                reg.register(0x1000, 0x100, 1);
            }),
            1
        );
        assert_eq!(
            reg.materialize_overlapping(0x1000, 1, IoDirection::ReadIntoTitle, |_| {}),
            1
        );
    }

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
            reg.materialize_overlapping(0x1000, 0, IoDirection::WriteFromTitle, |r| seen
                .push(r.tag)),
            0
        );
        assert!(seen.is_empty());

        // Non-overlapping I/O is a no-op
        assert_eq!(
            reg.materialize_overlapping(0x3000, 0x1000, IoDirection::ReadIntoTitle, |r| seen
                .push(r.tag)),
            0
        );

        // Overlapping I/O materializes tag 1
        assert_eq!(
            reg.materialize_overlapping(0x2800, 0x1000, IoDirection::WriteFromTitle, |r| seen
                .push(r.tag)),
            1
        );
        assert_eq!(seen, vec![1]);

        // Second overlapping I/O on already-materialized range is a fast-path no-op
        assert_eq!(
            reg.materialize_overlapping(0x1000, 0x500, IoDirection::WriteFromTitle, |r| seen
                .push(r.tag)),
            0
        );

        reg.unregister(0x1000, 1);
        assert_eq!(reg.len(), 1);
    }

    #[test]
    fn failed_materialization_is_reported_and_stays_pending() {
        let reg = LazyIoRegistry::new();
        reg.register(0x1000, 0x100, 1);
        reg.register(0x1100, 0x100, 2);
        let mut calls = Vec::new();
        let result =
            reg.try_materialize_overlapping(0x1000, 0x200, IoDirection::ReadIntoTitle, |r| {
                calls.push(r.tag);
                if r.tag == 2 {
                    Err("device lost")
                } else {
                    Ok(())
                }
            });
        assert_eq!(result, Err((1, "device lost")));
        assert_eq!(calls, vec![1, 2]);
        // Only the failed range is retried; the completed one is not repeated.
        let mut retried = Vec::new();
        assert_eq!(
            reg.try_materialize_overlapping::<_, ()>(
                0x1000,
                0x200,
                IoDirection::ReadIntoTitle,
                |r| {
                    retried.push(r.tag);
                    Ok(())
                }
            ),
            Ok(1)
        );
        assert_eq!(retried, vec![2]);
        assert_eq!(
            reg.try_materialize_overlapping::<_, ()>(0, 8, IoDirection::WriteFromTitle, |_| Ok(())),
            Ok(0)
        );
    }
}
