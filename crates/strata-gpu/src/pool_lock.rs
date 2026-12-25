//! The lock of the runner's command pool, which its holder may take again.
//!
//! Vulkan wants a command pool used by one thread at a time, and recording
//! into any of its buffers is a use. A batch is recorded under the lock, but
//! was ended and submitted without it, from places that may hold it already,
//! while the display thread recorded its own buffer from the same pool.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LockResult, Mutex, MutexGuard};

#[derive(Default)]
pub(crate) struct PoolLock {
    lock: Mutex<()>,
    /// The holding thread's number, 0 for none.
    owner: AtomicU64,
}

pub(crate) struct PoolGuard<'a> {
    of: &'a PoolLock,
    /// `None`: the thread held it already.
    held: Option<MutexGuard<'a, ()>>,
}

fn me() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    thread_local!(static ME: u64 = NEXT.fetch_add(1, Ordering::Relaxed));
    ME.with(|m| *m)
}

impl PoolLock {
    /// Never `Err`: the lock guards no data a panic could leave half done.
    pub(crate) fn lock(&self) -> LockResult<PoolGuard<'_>> {
        // Only this thread writes its own number here.
        if self.owner.load(Ordering::Acquire) == me() {
            return Ok(PoolGuard {
                of: self,
                held: None,
            });
        }
        let held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.owner.store(me(), Ordering::Release);
        Ok(PoolGuard {
            of: self,
            held: Some(held),
        })
    }
}

impl Drop for PoolGuard<'_> {
    fn drop(&mut self) {
        if self.held.is_some() {
            self.of.owner.store(0, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn its_holder_takes_it_again_and_others_wait() {
        let l = PoolLock::default();
        let a = l.lock().unwrap();
        drop(l.lock().unwrap());
        assert!(l.lock.try_lock().is_err(), "the inner one let nothing go");
        std::thread::scope(|s| {
            let t = s.spawn(|| drop(l.lock().unwrap()));
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!t.is_finished());
            drop(a);
        });
        assert!(l.lock.try_lock().is_ok());
    }
}
