//! Light cache: its memory has as many levels as the setting asks for
//! (`STRATA_FIX_LIGHT_CACHE`).
//!
//! The indirect light keeps its rays' light in a cache of levels around the
//! camera, three at the Low setting and five above. The title makes the cache's
//! buffers and textures again at each frame reset, but takes the number of
//! levels from two globals that it sets to the new number only when all is
//! made. After a change from Low the cache has room for three and the frames
//! use five: what the two far levels write goes nowhere and they read nothing,
//! until another reset or a restart.
//!
//! Now the two globals have the new number before the first allocation, from
//! the same row of the title's table.
//!
//! The row `light_cache_asked` belongs to the same fix: the title then asks for
//! the new cache to be emptied, in a byte that its frame writes again without a
//! look at it. The byte behind that one, whether a loading picture stood in the
//! frame before, is what empties the cache, so the request goes there.
//!
//! GPL-3.0-or-later.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use super::Fix;

use super::{read, stop};

/// In a level's row of the title's table: the levels of the cache (u32).
pub(super) const LEVELS: usize = 0xF8;

#[derive(Clone, Copy, Debug)]
pub(super) struct At {
    /// The title's allocation, `u64(level of the setting)`.
    pub make: usize,
    /// Its getter of a setting's row, `row*(level of the setting)`.
    pub row: usize,
    /// The number of levels of the cache's two parts.
    pub counts: [usize; 2],
}

pub(super) static AT: OnceLock<At> = OnceLock::new();

/// In place of the title's one call of the allocation.
pub(super) extern "system" fn make(level: u32) -> u64 {
    let Some(at) = AT.get() else {
        stop("its addresses are not set")
    };
    // SAFETY: two functions and two aligned globals of the verified image, on
    // the thread that is about to make the cache and to write the globals.
    unsafe { make_at(at, level) }
}

/// # Safety
/// The addresses of `at` are what [`At`] says, and nobody else writes the
/// counts now.
pub(super) unsafe fn make_at(at: &At, level: u32) -> u64 {
    // SAFETY: by this function's contract; a row has the number at `LEVELS`.
    unsafe {
        let row: extern "system" fn(u32) -> usize = std::mem::transmute(at.row);
        let levels: u32 = read(row(level) + LEVELS);
        let mut before = levels;
        for count in at.counts {
            before = (*(count as *const AtomicU32)).swap(levels, Ordering::AcqRel);
        }
        if before != levels {
            crate::log::info!(
                fix = % Fix::LightCache.switch(),
                before,
                levels,
                "title faults: the light cache is made with its new levels"
            );
        }
        let make: extern "system" fn(u32) -> u64 = std::mem::transmute(at.make);
        make(level)
    }
}
