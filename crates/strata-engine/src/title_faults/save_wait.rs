//! Save wait: a request for memory to save with waits a time, not a number of
//! frames (`STRATA_FIX_SAVE_WAIT`).
//!
//! A save, a photo and a screen capture ask the title's store of large blocks
//! for memory and go on when it is there. The four that ask give it 100
//! frames: the request notes the frame counter plus 100, and once the counter
//! has passed that it is given up; a save then ends as failed. The memory
//! comes from work that takes time, not frames. At 30 frames a second, which
//! the title was made for, 100 frames are 3.3 seconds; at 120 they are 0.8.
//!
//! The two reads of the counter get a clock of ours that counts the title's
//! frames, but no faster than [`RATE`]. It never runs ahead of the counter,
//! so a request never waits for less than before, and it stands still with
//! the counter while the title is paused.
//!
//! GPL-3.0-or-later.

use std::sync::atomic::AtomicUsize;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use super::{own, read};

/// The frames a second the title's limits in frames were made for.
pub(super) const RATE: f64 = 30.0;

/// The title's frame counter, u32.
pub(super) static COUNTER: AtomicUsize = AtomicUsize::new(0);

static CLOCK: Mutex<Clock> = Mutex::new(Clock::new());

/// The title's frames, counted no faster than [`RATE`].
pub(super) struct Clock {
    last: Option<(u32, Instant)>,
    ticks: f64,
}

impl Clock {
    pub const fn new() -> Clock {
        Clock {
            last: None,
            ticks: 0.0,
        }
    }

    /// The clock when the title's counter is at `frame`. It is asked only
    /// while a request waits: what passed since the last time counts as the
    /// frames of it or its time at [`RATE`], whichever is less.
    pub fn at(&mut self, frame: u32, now: Instant) -> u32 {
        if let Some((frame_before, before)) = self.last {
            let frames = f64::from(frame.wrapping_sub(frame_before));
            self.ticks += frames.min(now.saturating_duration_since(before).as_secs_f64() * RATE);
        }
        self.last = Some((frame, now));
        self.ticks as u32
    }
}

/// In place of the title's two reads of its frame counter for such a request.
pub(super) extern "system" fn ticks() -> u32 {
    let mut clock = CLOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: the counter of the verified image, resolved from the rows.
    let frame: u32 = unsafe { read(own(&COUNTER)) };
    clock.at(frame, Instant::now())
}
