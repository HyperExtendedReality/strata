//! When title memory given back now can be handed out again: once the GPU has
//! finished what was recorded before.
//!
//! A returned chunk is reused only once the queue submissions active then have finished. Here the
//! giver is a title thread and the work is recorded on a replay thread, so each fence is a turn:
//! the replay thread begins one, and it is over when everything that thread had recorded by then is
//! done. Memory given back during a turn waits for the next to be over.
//!
//! Without it a block of a texture's smallest level (16 bytes of BC3) landed
//! on the first bytes of an object loaded into the texture's page (runs G278,
//! G279 and G285: a vtable of 0x1a1a, 0x1c1c, 0x3434).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::card_home::Mark;
use crate::runner::ComputeRunner;

static BEGUN: AtomicU64 = AtomicU64::new(0);
static OVER: AtomicU64 = AtomicU64::new(0);
static TURN: Mutex<Option<(u64, Mark, Instant)>> = Mutex::new(None);

/// No turn is waited for longer with nothing being replayed: nothing is
/// submitted while the title loads without drawing, or once a device is gone.
const LONGEST: Duration = Duration::from_secs(5);
/// Nor longer than this at all.
const EVER: Duration = Duration::from_secs(60);

/// Lists being replayed, and when the last one was done with.
static WORKING: AtomicU32 = AtomicU32::new(0);
static RESTED: Mutex<Option<Instant>> = Mutex::new(None);

/// A list of the title's is replayed while this lives. One that takes longer
/// than [`LONGEST`] (first uses of shaders, pictures of a draw saved) has work
/// recorded that has not even been sent; the fences of memory given back
/// before it opened all the same.
pub fn working() -> Working {
    WORKING.fetch_add(1, Ordering::SeqCst);
    Working
}

pub struct Working;

impl Drop for Working {
    fn drop(&mut self) {
        *RESTED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        WORKING.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Nothing has been replayed for [`LONGEST`].
fn idle() -> bool {
    WORKING.load(Ordering::SeqCst) == 0
        && RESTED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none_or(|t| t.elapsed() >= LONGEST)
}

/// Memory given back at a time, until the GPU cannot write it any more.
#[derive(Clone, Copy, Debug)]
pub struct Fence {
    turn: u64,
    since: Instant,
}

impl Fence {
    pub fn now() -> Self {
        Self {
            turn: BEGUN.load(Ordering::SeqCst) + 1,
            since: Instant::now(),
        }
    }

    pub fn passed(&self) -> bool {
        if OVER.load(Ordering::SeqCst) >= self.turn {
            return true;
        }
        let waited = self.since.elapsed();
        waited >= EVER || waited >= LONGEST && idle()
    }
}

/// Looks whether the turn is over, and begins the next: by the thread that
/// records the title's work, at each submission of the title.
pub fn tick(runner: &ComputeRunner) {
    let mut turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((n, mark, since)) = turn.as_mut() {
        // (Only its own thread can tell; one that is gone never does.)
        if mark.done(runner) {
            OVER.fetch_max(*n, Ordering::SeqCst);
        } else if since.elapsed() < LONGEST {
            return;
        }
    }
    let n = BEGUN.fetch_add(1, Ordering::SeqCst) + 1;
    *turn = Some((n, Mark::now(), Instant::now()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_list_keeps_the_fence_shut() {
        let old = |s| Fence {
            turn: u64::MAX,
            since: Instant::now() - Duration::from_secs(s),
        };
        let list = working();
        assert!(!old(6).passed());
        assert!(old(61).passed());
        drop(list);
        // Its work may still run.
        assert!(!old(6).passed());
    }

    #[test]
    fn memory_waits_for_the_work_recorded_before_it_was_given_back() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        tick(&runner);
        let given = Fence::now();
        assert!(!given.passed());
        let mut from = runner.alloc_bda_buffer(64).unwrap();
        let mut to = runner.alloc_bda_buffer(64).unwrap();
        // SAFETY: fresh host-visible buffers, not in use yet.
        unsafe {
            from.as_mut_slice::<u32>(16).fill(7);
            to.as_mut_slice::<u32>(16).fill(0);
        }
        runner
            .copy_buffer_regions(from.buffer, to.buffer, &[(0, 0, 64)])
            .unwrap();
        // The turn under way began before: its end says nothing.
        let begun = Instant::now();
        let mut turns = 0;
        while !given.passed() {
            assert!(begun.elapsed() < Duration::from_secs(4), "never over");
            let was = BEGUN.load(Ordering::SeqCst);
            tick(&runner);
            turns += BEGUN.load(Ordering::SeqCst) - was;
            runner.flush_batch().unwrap();
        }
        assert!(turns >= 2, "{turns}");
        // SAFETY: the work is done, as the fence says.
        assert_eq!(unsafe { to.as_mut_slice::<u32>(1) }[0], 7);
        runner.wait_in_flight().unwrap();
        runner.free_bda_buffer(from);
        runner.free_bda_buffer(to);
    }
}
