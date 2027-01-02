//! Places where a change of the runtime's stands in code a job is compared
//! with, and leaves what that code does as it was: a hint to the cache, a bit
//! read before it is set, the lock with a wait of its own, how fast a thing
//! fades in. The jobs go on calling that code, so the change stays at work.

use std::sync::OnceLock;

const KNOWN: [(usize, usize); 9] = [
    // The lock's entry.
    (0x4b40, 0x4b4c),
    // The list of things to fade, and the step of a fade.
    (0x262_812c, 0x262_81b0),
    (0x262_865b, 0x262_865e),
    // The two calls that draw what hides other things: see `visible`.
    (0x483_46e3, 0x483_46e8),
    (0x483_478d, 0x483_4792),
    // The bits that say a texture is needed.
    (0x4d9_edf0, 0x4d9_ee50),
    // The records of the pass before drawing.
    (0x4ee_aa03, 0x4ee_aa6d),
    // The marks of what a view saw.
    (0x4f2_acc3, 0x4f2_ad37),
    // The box around a list of boxes.
    (0x538_344a, 0x538_3597),
];

static SHIPPED: OnceLock<Vec<Vec<u8>>> = OnceLock::new();

/// Keeps those places as they are now.
///
/// # Safety
/// `base` is the mapped image of the build the addresses are for.
pub(crate) unsafe fn remember(base: usize) {
    SHIPPED.get_or_init(|| {
        KNOWN
            .iter()
            // SAFETY: inside the image's code.
            .map(|&(start, end)| unsafe {
                std::slice::from_raw_parts((base + start) as *const u8, end - start).to_vec()
            })
            .collect()
    });
}

/// Puts them back in `code`, a copy of the image from `start`.
pub(super) fn as_shipped(start: usize, code: &mut [u8]) {
    for (&(first, last), bytes) in KNOWN.iter().zip(SHIPPED.get().into_iter().flatten()) {
        let (from, to) = (first.max(start), last.min(start + code.len()));
        if from < to {
            code[from - start..to - start].copy_from_slice(&bytes[from - first..to - first]);
        }
    }
}
