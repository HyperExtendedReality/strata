//! Lamp maps: no two lamps of a frame draw their shadows into the same map
//! (`STRATA_FIX_SHARED_LAMP_MAPS`).
//!
//! A frame has 20 shadow maps for lamps: 2 large ones, 10 middle ones and 8
//! small ones, in this order. The title counts the lamps of each tier and gives
//! each the place `end of its tier - its number`. The large and the middle tier
//! refuse a lamp too many. The small one takes any: the ninth small lamp gets
//! place 11, which is a middle map, and the first middle lamp has that place
//! already. The tenth meets the second, and so on. Both draw into the map and
//! both read it, so the last one drawn is right and the other lamp has a
//! stranger's shadows.
//!
//! Now a small lamp past the eighth takes the middle maps from their far end:
//! 2, 3 and on. A frame has 17 lamps at most, and a small and a middle lamp
//! would need 19 to meet. Every other lamp keeps its place.
//!
//! The two places in the title that work it out call one function for the number
//! of a lamp in its tier and take what it gives from the tier's end. Our calls
//! answer there with the number that leads to the place.
//!
//! GPL-3.0-or-later.

use std::sync::{Once, OnceLock};

use super::Fix;

use super::{acted, read, stop};

/// Title addresses.
#[derive(Clone, Copy, Debug)]
pub(super) struct At {
    /// `u32(u8 tier)`: the lamps of the tier so far, the asking one included.
    pub count: usize,
    /// `[u16; 4]`: the maps of each tier. 1: small, 2: middle, 3: large.
    pub maps: usize,
}

pub(super) static AT: OnceLock<At> = OnceLock::new();

const SMALL: u8 = 1;

/// The number to take from the end of the lamp's tier, for lamp `n` of `tier`;
/// `None`: more small lamps than there are maps.
pub(super) fn number(tier: u8, n: u32, maps: [u16; 4]) -> Option<u32> {
    let [_, small, middle, _] = maps.map(u32::from);
    if tier != SMALL || n <= small {
        return Some(n);
    }
    // The end of the small tier is `large + middle + small`, the place wanted
    // `large + (n - small - 1)`.
    (n <= small + middle).then(|| 2 * small + middle + 1 - n)
}

/// In place of the title's call at the two places.
pub(super) extern "system" fn count(tier: u8) -> u32 {
    let at = AT
        .get()
        .unwrap_or_else(|| stop("its addresses are not set"));
    // SAFETY: the verified image's own function and table, on the thread that
    // gives the lamps their maps.
    unsafe { ask(at, tier) }
}

/// # Safety
/// `at` names a function of that signature and a readable table.
pub(super) unsafe fn ask(at: &At, tier: u8) -> u32 {
    // SAFETY: by this function's contract.
    let (n, maps) = unsafe {
        let count: extern "system" fn(u8) -> u32 = std::mem::transmute(at.count);
        (count(tier), read::<[u16; 4]>(at.maps))
    };
    // More lamps than maps: the title's own answer.
    let ours = number(tier, n, maps).unwrap_or(n);
    if ours != n {
        static FIRST: Once = Once::new();
        acted(&FIRST, Fix::SharedLampMaps);
    }
    ours
}
