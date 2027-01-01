//! Drop fade: the drops of the rain on what is wet fade by the time that
//! passed, not by a share in every frame (`STRATA_FIX_DROP_FADE`).
//!
//! The title keeps the drops in four small textures of 8 bits, which one
//! program of the card goes over in each frame (`weathering:CS_Accumulate`).
//! New drops come by the time of the game; old ones lose a fifth, in two of
//! the textures 3 %, in every frame. So at 60 frames a second a drop is there
//! for half its time, at 120 for a quarter.
//!
//! A smaller share for a shorter frame is lost in 8 bits, where a value goes
//! down by whole steps of 1/255. So the drops get the title's share or none:
//! whole ones, 30 times a second. A constant of 1 stands for none, which the
//! program understands by its correction `repair-drop-fade`. Drops come and
//! water runs down in every frame as before. From 30 frames a second down
//! each frame has the title's constants.
//!
//! GPL-3.0-or-later.

use std::sync::{Mutex, OnceLock, PoisonError};

use super::{read, stop};

/// Length of the constants the title builds once a frame.
pub(super) const LEN: usize = 0xB0;
/// f32, 0.97: what a drop keeps in a frame, in two of the textures.
pub(super) const SLOW: usize = 0x30;
/// f32, 0.8: the same in the two others.
pub(super) const FAST: usize = 0x98;

pub(super) struct At {
    /// Copies constants to a buffer.
    pub copy: usize,
    /// f32: the seconds of the frame, the title's game timer.
    pub time: usize,
}

pub(super) static AT: OnceLock<At> = OnceLock::new();

/// Thirtieths of a second as they end.
#[derive(Debug)]
pub(super) struct Clock {
    /// The thirtieths that passed and were not taken, less than half a one
    /// either way.
    owed: f32,
}

static CLOCK: Mutex<Clock> = Mutex::new(Clock::new());

impl Clock {
    pub const fn new() -> Clock {
        Clock { owed: 0.0 }
    }

    /// Whether a thirtieth of a second ends in a frame of `time` seconds. One
    /// is taken from its middle on, so that frames of 1/30 s that are not quite
    /// even have one each.
    pub fn ends(&mut self, time: f32) -> bool {
        self.owed += time.max(0.0) * 30.0;
        let ends = self.owed >= 0.5;
        if ends {
            // A frame that lasted longer has one too, as the title's, and
            // leaves less than one for those behind it.
            self.owed = (self.owed - 1.0).min(0.49);
        }
        ends
    }
}

/// What the title hands to its copy as the source.
#[repr(C)]
pub(super) struct From {
    kind: u32,
    data: *mut u8,
    len: usize,
}

type Copy = extern "system" fn(usize, usize, *const From);

/// In place of the call that copies the frame's constants to their buffer.
pub(super) extern "system" fn copy(context: usize, to: usize, from: *const From) {
    let at = AT
        .get()
        .unwrap_or_else(|| stop("its addresses are not set"));
    // SAFETY: the title's own arguments, its function and its timer.
    unsafe { copy_in(at, &CLOCK, context, to, from) }
}

/// # Safety
/// The arguments of the title's own call; `at` holds its function and timer.
pub(super) unsafe fn copy_in(
    at: &At,
    clock: &Mutex<Clock>,
    context: usize,
    to: usize,
    from: *const From,
) {
    // SAFETY: by this function's contract. The constants are on the stack of
    // the title's function, which does not look at them again.
    unsafe {
        let &From { data, len, .. } = &*from;
        let known = len == LEN && !data.is_null();
        if known
            && !clock
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .ends(read(at.time))
        {
            for field in [SLOW, FAST] {
                data.add(field).cast::<f32>().write_unaligned(1.0);
            }
        }
        std::mem::transmute::<usize, Copy>(at.copy)(context, to, from);
    }
}
