//! Photo flash: a photo of the phone is taken once its flash has faded
//! (`STRATA_FIX_PHOTO_FLASH`).
//!
//! The phone's camera starts its white flash and asks for the photo in the
//! same update. The request then goes one step further in each frame: memory,
//! sizes, a second buffer, the order to copy, the copy, some eight frames in
//! all. The copy is of the picture with the flash laid over it. At 30 frames a
//! second that is 270 ms and the flash is over; at 120 it is 70 ms and the
//! photo keeps a white veil.
//!
//! While white is still laid over the picture the copy is told, the title's
//! own way, that it has nothing to copy. The order stands and the next frame
//! asks again. After [`MOST`] it copies all the same, as without the fix.
//!
//! GPL-3.0-or-later.

use std::sync::atomic::AtomicUsize;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::own;

/// The title's `u64 copy(picture)`: the photo, if one was ordered.
pub(super) static COPY: AtomicUsize = AtomicUsize::new(0);
/// What that function goes on to: `u64 step(picture or none)`.
pub(super) static STEP: AtomicUsize = AtomicUsize::new(0);

/// How much of the flash the pass lays over the picture, in its state (`rdi`).
pub(super) const ALPHA: u32 = 0x1_0FF0;
/// Less than one step of 255 cannot be seen.
const FADED: f32 = 1.0 / 255.0;
/// Another white picture may stay: no photo waits longer.
pub(super) const MOST: Duration = Duration::from_secs(1);

static WAIT: Mutex<Wait> = Mutex::new(Wait(None));

/// Since when white lies over the picture.
pub(super) struct Wait(pub Option<Instant>);

impl Wait {
    /// Whether a photo of a picture under so much white has to wait.
    pub fn waits(&mut self, alpha: f32, now: Instant) -> bool {
        if alpha > FADED {
            now.saturating_duration_since(*self.0.get_or_insert(now)) < MOST
        } else {
            self.0 = None;
            false
        }
    }
}

/// In place of the title's call of the copy: hands on the white of this frame.
#[unsafe(naked)]
pub(super) extern "system" fn copy() {
    core::arch::naked_asm!("vmovss xmm1, dword ptr [rdi + {alpha}]", "jmp {ours}", alpha = const ALPHA, ours = sym faded)
}

pub(super) extern "system" fn faded(picture: usize, alpha: f32) -> u64 {
    let waits = WAIT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .waits(alpha, Instant::now());
    let (next, picture) = if waits { (&STEP, 0) } else { (&COPY, picture) };
    // SAFETY: the title's functions, each with one argument; 0 is what the
    // first gives the second when there is nothing to copy.
    let next: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(own(next)) };
    next(picture)
}
