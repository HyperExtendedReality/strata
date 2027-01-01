//! Early start: an allocation of the title's frame pools waits for the
//! pools' set-up.
//!
//! Each of the six pools is one word: a low mark in the low half, a high mark
//! in the high half. The arena layout writes the words first, each frame's
//! start writes them again. An allocation reads its word once; with no room
//! it breaks and then compares the same two numbers for ever. At the start a
//! thread can allocate before the layout on another thread has written the
//! words: it reads 0, a pool with no memory, and the game ends there
//! (about one start in 22). The title's no-room branch calls [`word`] in
//! place of its lock and starts over with the answer, so an allocation that
//! finds room does nothing more than before.
//!
//! GPL-3.0-or-later.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::stop;

/// The pools the layout writes.
pub(super) const POOLS: usize = 6;
/// The layout runs once, in the first seconds of the start.
const SET_UP_WAIT: Duration = Duration::from_secs(30);

/// The address of the six words.
pub(super) static WORDS: OnceLock<usize> = OnceLock::new();

thread_local! {
    /// The pool and word this thread was last sent back with, having found
    /// the pool set up.
    static SENT_BACK: Cell<Option<(usize, u64)>> = const { Cell::new(None) };
}

/// What the no-room branch goes on with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Next {
    /// The pool's word as it is now.
    Retry(u64),
    /// The pool is set up and the same word had no room a moment ago.
    Full(u64),
    NeverSetUp,
}

/// Decides for `pool`, whose word is `words[pool]`; waits at most `most` for
/// a word that is still 0.
pub(super) fn next(words: &[AtomicU64; POOLS], pool: usize, most: Duration) -> Next {
    let now = words[pool].load(Ordering::Acquire);
    if now != 0 {
        let sent = Some((pool, now));
        return if SENT_BACK.replace(sent) == sent {
            Next::Full(now)
        } else {
            Next::Retry(now)
        };
    }
    SENT_BACK.set(None);
    let started = Instant::now();
    while started.elapsed() < most {
        std::thread::sleep(Duration::from_millis(1));
        let now = words[pool].load(Ordering::Acquire);
        if now != 0 {
            crate::log::info!(
                pool,
                waited_ms = started.elapsed().as_millis() as u64,
                "title faults: an allocation waited for its frame pool's set-up"
            );
            return Next::Retry(now);
        }
    }
    Next::NeverSetUp
}

/// In place of the lock the title takes before its break: `u64(pool)`.
pub(super) extern "system" fn word(pool: usize) -> u64 {
    let Some(&at) = WORDS.get() else {
        stop("its addresses are not set")
    };
    // SAFETY: the six aligned words of the verified image, which the title
    // itself reads and writes with atomic instructions.
    let words = unsafe { &*(at as *const [AtomicU64; POOLS]) };
    if pool >= POOLS {
        stop(&format!("there is no frame pool {pool}"));
    }
    match next(words, pool, SET_UP_WAIT) {
        Next::Retry(word) => word,
        Next::Full(word) => stop(&format!("frame pool {pool} is full: {word:#x}")),
        Next::NeverSetUp => stop(&format!("frame pool {pool} was never set up")),
    }
}
