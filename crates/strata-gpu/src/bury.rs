//! Freed GPU objects wait here until no work can use them.
//!
//! An object used to go with the newest submission still running, found by a
//! count that went down before that submission was waited for and that left out
//! the ones waited for at once. An object another thread freed in such a window
//! was destroyed, or handed out again, under the work using it. The numbers of
//! the submissions running say it exactly. Memory the title and the card share,
//! and buffers of their own memory, wait [`lag`] submissions more: shaders reach
//! them by address, and nothing names the last use.

use crate::images::GpuImage;
use crate::runner::{BdaBuffer, ComputeRunner};
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

/// Submissions that must follow before an object goes, at least: the number
/// of a submission is taken shortly before it is entered as running.
const LEAST: u64 = 2;

pub(crate) enum Grave {
    Buffer(BdaBuffer),
    Image(Box<GpuImage>),
    Sampler(ash::vk::Sampler),
}

// SAFETY: owned by the yard alone, never read by the CPU; passed only to the
// calls that destroy it or hand it out again.
unsafe impl Send for Grave {}

/// How many submissions later than it could an unpooled buffer is let go
/// (`STRATA_BURY_LAG`).
fn lag() -> u64 {
    static LAG: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LAG.get_or_init(|| {
        crate::envx::var("STRATA_BURY_LAG")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(16)
    })
}

/// By the submission number from which on an object may go.
#[derive(Default)]
pub(crate) struct Yard(BTreeMap<u64, Vec<Grave>>);

impl Yard {
    fn put(&mut self, at: u64, g: Grave) {
        self.0.entry(at).or_default().push(g);
    }

    /// What may go once every submission below `done` has finished.
    fn take(&mut self, done: u64) -> Vec<Grave> {
        let keep = self.0.split_off(&done.saturating_add(1));
        std::mem::replace(&mut self.0, keep)
            .into_values()
            .flatten()
            .collect()
    }
}

/// While it lives, a batch has left its thread and is not running yet.
pub(crate) struct Sending<'a>(&'a ComputeRunner);

impl Drop for Sending<'_> {
    fn drop(&mut self) {
        self.0.sending.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ComputeRunner {
    pub(crate) fn sending(&self) -> Sending<'_> {
        self.sending.fetch_add(1, Ordering::AcqRel);
        Sending(self)
    }

    /// Every submission with a lower number has finished.
    pub(crate) fn finished_below(&self) -> u64 {
        // The next number first: one taken after it is no older.
        let next = self.next_submission_id.load(Ordering::Acquire);
        self.in_flight_submissions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|f| f.submission_id)
            .min()
            .map_or(next, |id| id.min(next))
    }

    /// Nothing runs, is recorded, or is on its way to the card.
    fn all_finished(&self) -> bool {
        self.open_batches.load(Ordering::Acquire) == 0
            && self.sending.load(Ordering::Acquire) == 0
            && self
                .in_flight_submissions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }

    /// No thread has work recorded and not handed to the card yet.
    pub(crate) fn nothing_recorded(&self) -> bool {
        self.open_batches.load(Ordering::Acquire) == 0 && self.sending.load(Ordering::Acquire) == 0
    }

    /// Lets `g` go once nothing can use it: at once when nothing runs.
    pub(crate) fn bury(&self, g: Grave) {
        if self.all_finished() {
            self.let_go(g);
            return;
        }
        let wait = match &g {
            Grave::Buffer(b) if b.imported_host || !self.poolable(b) => LEAST.max(lag()),
            _ => LEAST,
        };
        let at = self.next_submission_id.load(Ordering::Acquire) + wait;
        self.yard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(at, g);
    }

    /// Whether non-pooled Vulkan destruction in [`ComputeRunner::unbury`] is
    /// offloaded to [`ComputeRunner::retire_queue`] (`STRATA_ASYNC_REAPER`, default on).
    fn async_reaper_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| !crate::envx::var("STRATA_ASYNC_REAPER").is_ok_and(|v| v.trim() == "0"))
    }

    /// Lets go what may go now. `short` of memory, without [`lag`].
    pub(crate) fn unbury(&self, short: bool) {
        let done = if self.all_finished() {
            u64::MAX
        } else {
            let n = self.finished_below();
            if short {
                n + lag().saturating_sub(LEAST)
            } else {
                n
            }
        };
        // Destroyed outside the lock.
        let out = self
            .yard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(done);
        for g in out {
            self.let_go(g);
        }
    }

    /// Everything, for a device that is idle or lost.
    pub(crate) fn unbury_all(&self) {
        let out = self
            .yard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(u64::MAX);
        for g in out {
            match g {
                Grave::Buffer(b) => self.destroy_bda_buffer_now(b),
                other => self.let_go(other),
            }
        }
    }

    fn poolable(&self, b: &BdaBuffer) -> bool {
        !b.imported_host && !b.ptr.is_null() && b.size <= Self::MAX_POOLED_SIZE
    }

    fn let_go(&self, g: Grave) {
        match g {
            Grave::Buffer(b) if self.poolable(&b) => self.pool_idle_buffer(b),
            Grave::Buffer(b) if !b.imported_host && Self::async_reaper_enabled() => {
                let (buffer, memory, should_unmap) = (b.buffer, b.memory, !b.ptr.is_null());
                let dev = self.device.clone();
                self.retire_queue.retire(move || {
                    use crate::memcount::Counted as _;
                    // SAFETY: buried until all referencing submissions finished;
                    // `ComputeRunner::drop` drains `retire_queue` before `destroy_device`.
                    unsafe {
                        if should_unmap {
                            dev.unmap_memory(memory);
                        }
                        dev.destroy_buffer(buffer, None);
                        dev.free_memory_counted(memory, None);
                    }
                });
            }
            Grave::Buffer(b) => self.destroy_bda_buffer_now(b),
            Grave::Image(i) => self.destroy_image_now(*i),
            Grave::Sampler(s) if Self::async_reaper_enabled() => {
                self.forget_descriptors(&[ash::vk::Handle::as_raw(s)]);
                let dev = self.device.clone();
                self.retire_queue.retire(move || {
                    // SAFETY: buried until all referencing submissions finished;
                    // `ComputeRunner::drop` drains `retire_queue` before `destroy_device`.
                    unsafe { dev.destroy_sampler(s, None) };
                });
            }
            Grave::Sampler(s) => self.destroy_sampler_now(s),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{Handle, Sampler};

    #[test]
    fn only_what_has_waited_long_enough_goes() {
        let grave = |n| Grave::Sampler(Sampler::from_raw(n));
        let mut y = Yard::default();
        for (at, n) in [(7, 1), (5, 2), (7, 3), (9, 4)] {
            y.put(at, grave(n));
        }
        let ids = |v: Vec<Grave>| -> Vec<u64> {
            v.into_iter()
                .map(|g| match g {
                    Grave::Sampler(s) => s.as_raw(),
                    _ => 0,
                })
                .collect()
        };
        assert_eq!(ids(y.take(4)), [0u64; 0]);
        assert_eq!(ids(y.take(7)), [2, 1, 3]);
        assert_eq!(ids(y.take(8)), [0u64; 0]);
        assert_eq!(ids(y.take(u64::MAX)), [4]);
    }

    /// A buffer another thread frees while the card works stays, also when
    /// that work was submitted to be waited for at once (which no count of
    /// asynchronous batches shows).
    #[test]
    fn a_buffer_freed_under_running_work_stays() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let waiting = |r: &ComputeRunner| r.yard.lock().unwrap().0.values().flatten().count();
        let buf = runner.alloc_bda_buffer(4096).unwrap();
        let id = runner.begin_submission(1);
        assert!(!runner.submissions_done_before(id + 1));
        runner.free_bda_buffer(buf);
        runner.unbury(false);
        assert_eq!(waiting(&runner), 1);
        runner.finish_in_flight_submission(id);
        runner.unbury(false);
        assert_eq!(waiting(&runner), 0);
    }

    #[test]
    fn async_reaper_destroys_non_pooled_buffer_cleanly_on_drop() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let big = runner.alloc_bda_buffer(16 << 20).unwrap();
        let id = runner.begin_submission(1);
        runner.free_bda_buffer(big);
        runner.finish_in_flight_submission(id);
        runner.unbury(false);
        // `runner` drops here and drains `retire_queue` before `destroy_device`.
        drop(runner);
    }
}
