//! The title's scene queue at `+0x940bff0`: 0x20-byte entries appended by `+0x25e6310`
//! (`lock xadd $0x20` on the cursor at `+0x957f170`). The cursor lives immediately after the
//! queue's last entry: 47,500 entries end exactly at `+0x957f170`, so entry 47,501 writes an
//! object pointer over the cursor itself. The periodic compactor at `+0xd31110` then treats that
//! pointer as the queue's end and rewrites 0x20-byte entries from the base, smearing `.data`
//! until it faults in `.pdata`.
//!
//! The queue has no bound check: the only thing keeping it inside its storage is where it lives.
//! Here it is moved to a buffer of [`ENTRIES`] entries reserved near the image, and every
//! reference to its base is retargeted. The cursor's own address is left where it is, so the
//! append and the compactor agree on the new base without any extra indirection.
//!
//! The title also derives the base arithmetically from the 88 KiB pool just before it
//! (`+0x93f6820`): `lea +0x157d0(...)`, `add $-0x157d0`. Those offsets are rewritten too, keeping
//! the arithmetic in terms of the same before-pool. Two readers address an entry's `+0x18`
//! instead (`lea +0x157e8(...)`) and walk backwards from it, so those displacements move by the
//! same amount plus `0x18`.

use super::{Change, Guard};
use std::sync::atomic::{AtomicUsize, Ordering};

/// An instruction that holds the queue's place.
struct Site {
    at: usize,
    what: &'static str,
    bytes: &'static [u8],
}

/// The queue base in the image (`+0x940bff0`, preferred image base `0x140000000`).
const QUEUE: usize = 0x0940_bff0;
/// The 88 KiB pool before the queue; the title adds `0x157d0` to its base to reach the queue.
const BEFORE: usize = 0x093f_6820;
/// The distance from the before-pool to the queue, as the title encodes it.
const GAP: usize = 0x1_57d0;
/// The queue entry size.
const ENTRY: usize = 0x20;
const MIB: usize = 1 << 20;

const _: () = assert!(QUEUE - BEFORE == GAP);
/// The title's own capacity, 47,500 entries: entry 47,501 lands on the cursor at `+0x957f170`.
const _: () = assert!(0x957_f170 - QUEUE == 47_500 * ENTRY);

/// A million entries: 22 times what the title has room for. Only the pages it
/// reaches take memory.
const ENTRIES: usize = 1 << 20;
const BYTES: usize = ENTRIES * ENTRY;
const _: () = assert!(BYTES == 32 * MIB);

/// The entry field read at `+0xc` (the first bucket's value); the title reads entry 0's field as
/// the global `+0x940bffc`.
const FIELD: usize = 0xc;

static BASE: [Site; 29] = [
    Site {
        at: 0x80d5d1,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x0d, 0x18, 0xea, 0xbf, 0x08],
    },
    Site {
        at: 0xd31124,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x0d, 0xc5, 0xae, 0x6d, 0x08],
    },
    Site {
        at: 0xd311bf,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x15, 0x2a, 0xae, 0x6d, 0x08],
    },
    Site {
        at: 0xd311ce,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x0d, 0x1b, 0xae, 0x6d, 0x08],
    },
    Site {
        at: 0xd31220,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x05, 0xc9, 0xad, 0x6d, 0x08],
    },
    Site {
        at: 0xe49d18,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x05, 0xd1, 0x22, 0x5c, 0x08],
    },
    Site {
        at: 0x25f54ca,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x15, 0x1f, 0x6b, 0xe1, 0x06],
    },
    Site {
        at: 0x25f79e3,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x3d, 0x06, 0x46, 0xe1, 0x06],
    },
    Site {
        at: 0x25fae6f,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x35, 0x7a, 0x11, 0xe1, 0x06],
    },
    Site {
        at: 0x25fc412,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x3d, 0xd7, 0xfb, 0xe0, 0x06],
    },
    Site {
        at: 0x25fd432,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x1d, 0xb7, 0xeb, 0xe0, 0x06],
    },
    Site {
        at: 0x25fdc55,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x2d, 0x94, 0xe3, 0xe0, 0x06],
    },
    Site {
        at: 0x25fea4c,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x2d, 0x9d, 0xd5, 0xe0, 0x06],
    },
    Site {
        at: 0x2600186,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x35, 0x63, 0xbe, 0xe0, 0x06],
    },
    Site {
        at: 0x260098f,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x2d, 0x5a, 0xb6, 0xe0, 0x06],
    },
    Site {
        at: 0x26015f3,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x2d, 0xf6, 0xa9, 0xe0, 0x06],
    },
    Site {
        at: 0x2601863,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x2d, 0x86, 0xa7, 0xe0, 0x06],
    },
    Site {
        at: 0x2601b7e,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x2d, 0x6b, 0xa4, 0xe0, 0x06],
    },
    Site {
        at: 0x260263c,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x1d, 0xad, 0x99, 0xe0, 0x06],
    },
    Site {
        at: 0x2602b1d,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x35, 0xcc, 0x94, 0xe0, 0x06],
    },
    Site {
        at: 0x26786e7,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x05, 0x02, 0x39, 0xd9, 0x06],
    },
    Site {
        at: 0x32aee16,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x25, 0xd3, 0xd1, 0x15, 0x06],
    },
    Site {
        at: 0x32aee47,
        what: "the queue base",
        bytes: &[0x4c, 0x8d, 0x25, 0xa2, 0xd1, 0x15, 0x06],
    },
    Site {
        at: 0x3d75839,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x0d, 0xb0, 0x67, 0x69, 0x05],
    },
    Site {
        at: 0x3d77249,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x0d, 0xa0, 0x4d, 0x69, 0x05],
    },
    Site {
        at: 0x544cb67,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x0d, 0x82, 0xf4, 0xfb, 0x03],
    },
    Site {
        at: 0x546c69d,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x0d, 0x4c, 0xf9, 0xf9, 0x03],
    },
    Site {
        at: 0x547bea4,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x35, 0x45, 0x01, 0xf9, 0x03],
    },
    Site {
        at: 0x547beb7,
        what: "the queue base",
        bytes: &[0x48, 0x8d, 0x15, 0x32, 0x01, 0xf9, 0x03],
    },
];

/// `lea 0x157e8(reg, before)` sites: they compute `&queue[index] + 0x18` from the before-pool.
/// The callers then read the entry backwards (`-0x18`, `-0xc`, ...), so the whole pointer has to
/// move with the queue.
static PLUS_FIELD: [Site; 2] = [
    Site {
        at: 0x220117a,
        what: "an entry's address",
        bytes: &[0x48, 0x8d, 0xbc, 0x11, 0xe8, 0x57, 0x01, 0x00],
    },
    Site {
        at: 0x266b925,
        what: "an entry's address",
        bytes: &[0x4f, 0x8d, 0xac, 0x02, 0xe8, 0x57, 0x01, 0x00],
    },
];

/// `lea 0x157d0(reg, before)` sites: they compute `queue + index*stride` from the before-pool.
static PLUS: [Site; 7] = [
    Site {
        at: 0x10e0d32,
        what: "an entry's address",
        bytes: &[0x4c, 0x8d, 0xac, 0x11, 0xd0, 0x57, 0x01, 0x00],
    },
    Site {
        at: 0x10e0d3a,
        what: "an entry's address",
        bytes: &[0x48, 0x8d, 0xac, 0x10, 0xd0, 0x57, 0x01, 0x00],
    },
    Site {
        at: 0x25f550e,
        what: "an entry's address",
        bytes: &[0x48, 0x8d, 0x94, 0x08, 0xd0, 0x57, 0x01, 0x00],
    },
    Site {
        at: 0x25f5516,
        what: "an entry's address",
        bytes: &[0x49, 0x8d, 0x8c, 0x08, 0xd0, 0x57, 0x01, 0x00],
    },
    Site {
        at: 0x3d758fd,
        what: "an entry's address",
        bytes: &[0x48, 0x8d, 0x84, 0x08, 0xd0, 0x57, 0x01, 0x00],
    },
    Site {
        at: 0x3d77272,
        what: "an entry's address",
        bytes: &[0x4c, 0x8d, 0x8c, 0x0a, 0xd0, 0x57, 0x01, 0x00],
    },
    Site {
        at: 0x547c0bb,
        what: "an entry's address",
        bytes: &[0x48, 0x8d, 0x84, 0x01, 0xd0, 0x57, 0x01, 0x00],
    },
];

/// `lea -0x157d0(entry, -before)` sites: they turn a queue pointer back into an index.
static MINUS: [Site; 2] = [
    Site {
        at: 0x266b8b0,
        what: "an entry's index",
        bytes: &[0x48, 0x8d, 0x84, 0x08, 0x30, 0xa8, 0xfe, 0xff],
    },
    Site {
        at: 0x3d771d7,
        what: "an entry's index",
        bytes: &[0x48, 0x8d, 0x84, 0x08, 0x30, 0xa8, 0xfe, 0xff],
    },
];

/// `mov 0x157dc(entry, before),reg`: reads the first bucket's `+0xc` field from the before-pool.
static FIELD_READ: Site = Site {
    at: 0x547bff3,
    what: "the first bucket's field",
    bytes: &[0x45, 0x8b, 0x94, 0x02, 0xdc, 0x57, 0x01, 0x00],
};

/// `mov 0x940bffc(%rip),reg`: the same field read as a global (entry 0's `+0xc`).
static ENTRY0: Site = Site {
    at: 0x547bf6c,
    what: "the first entry's field",
    bytes: &[0x44, 0x8b, 0x1d, 0x89, 0x00, 0xf9, 0x03],
};

/// `add $-0x157d0` sites: they turn `queue_ptr - before` into an index or a byte count.
static ADD: [Site; 5] = [
    Site {
        at: 0x2200f2f,
        what: "an entry's index",
        bytes: &[0x48, 0x81, 0xc7, 0x30, 0xa8, 0xfe, 0xff],
    },
    Site {
        at: 0x3d758bd,
        what: "an entry's index",
        bytes: &[0x49, 0x81, 0xc0, 0x30, 0xa8, 0xfe, 0xff],
    },
    Site {
        at: 0x3d758ea,
        what: "an entry's page count",
        bytes: &[0x41, 0x81, 0xc0, 0x30, 0xa8, 0xfe, 0xff],
    },
    Site {
        at: 0x546c604,
        what: "the queue's used pages",
        bytes: &[0x48, 0x81, 0xc1, 0x30, 0xa8, 0xfe, 0xff],
    },
    Site {
        at: 0x547bf84,
        what: "the queue's length",
        bytes: &[0x48, 0x81, 0xc1, 0x30, 0xa8, 0xfe, 0xff],
    },
];

/// The end of the instruction that holds the displacement: every patched instruction carries its
/// four-byte field last.
fn rip(base: usize, site: &Site) -> i64 {
    (base + site.at + site.bytes.len()) as i64
}

fn rewritten(site: &Site, field: usize, value: i64) -> Option<Vec<u8>> {
    let value = i32::try_from(value).ok()?;
    let mut code = site.bytes.to_vec();
    code[field..field + 4].copy_from_slice(&value.to_le_bytes());
    Some(code)
}

/// The patches for a queue at `new_base`, in terms of the mapped image at `base`.
fn patches(base: usize, new_base: usize) -> Option<Vec<(&'static Site, Vec<u8>)>> {
    let before = (base + BEFORE) as i64;
    let new_base = new_base as i64;
    let mut out = Vec::with_capacity(47);
    for site in &BASE {
        out.push((site, rewritten(site, 3, new_base - rip(base, site))?));
    }
    for site in &PLUS {
        out.push((site, rewritten(site, 4, new_base - before)?));
    }
    for site in &PLUS_FIELD {
        // `+0x18` past the entry the surrounding code is pointing into.
        out.push((site, rewritten(site, 4, new_base + 0x18 - before)?));
    }
    for site in &MINUS {
        out.push((site, rewritten(site, 4, before - new_base)?));
    }
    out.push((
        &FIELD_READ,
        rewritten(&FIELD_READ, 4, new_base + FIELD as i64 - before)?,
    ));
    out.push((
        &ENTRY0,
        rewritten(&ENTRY0, 3, new_base + FIELD as i64 - rip(base, &ENTRY0))?,
    ));
    for site in &ADD {
        out.push((site, rewritten(site, 3, before - new_base)?));
    }
    Some(out)
}

/// The places and what goes there, or none when no memory near the image is
/// free for the queue.
pub(super) fn guard(base: usize, size: usize) -> Option<Guard> {
    let there = crate::near::near_block(base, size, BYTES).ok()? as usize;
    let changes = patches(base, there)?;
    MOVED.store(there, Ordering::Relaxed);
    let changes = changes
        .into_iter()
        .map(|(site, code)| Change::patch(site.at, site.bytes, code))
        .collect();
    Some(Guard {
        switch: "STRATA_FIX_SCENE_QUEUE",
        what: "more places for the things of a scene",
        anchors: Vec::new(),
        changes,
    })
}

/// Where [`guard`] moves the queue; 0 until then.
static MOVED: AtomicUsize = AtomicUsize::new(0);

/// The queue's first entry, in the image at `base` or where it is now: the
/// place the title's own code names.
pub fn queue(base: usize) -> usize {
    let there = MOVED.load(Ordering::Relaxed);
    let site = &BASE[0];
    // SAFETY: the mapped image; the site's instruction holds its displacement last.
    let named = unsafe {
        let at = base + site.at;
        let field = (at + site.bytes.len() - 4) as *const i32;
        (at + site.bytes.len()).wrapping_add_signed(field.read_unaligned() as isize)
    };
    if there != 0 && named == there {
        there
    } else {
        base + QUEUE
    }
}

/// Puts the title's own bytes into `code`, a copy of the image from `start`,
/// wherever the move changed them.
pub fn as_shipped(start: usize, code: &mut [u8]) {
    if MOVED.load(Ordering::Relaxed) == 0 {
        return;
    }
    let sites = BASE
        .iter()
        .chain(&PLUS)
        .chain(&PLUS_FIELD)
        .chain(&MINUS)
        .chain([&FIELD_READ, &ENTRY0])
        .chain(&ADD);
    for site in sites {
        let held = site
            .at
            .checked_sub(start)
            .and_then(|at| code.get_mut(at..at + site.bytes.len()));
        if let Some(held) = held {
            held.copy_from_slice(site.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disp32(code: &[u8], field: usize) -> i64 {
        i64::from(i32::from_le_bytes(
            code[field..field + 4].try_into().unwrap(),
        ))
    }

    #[test]
    fn patches_retarget_every_site_and_preserve_identity() {
        let base = 0x1_4000_0000usize;
        let expected_count =
            BASE.len() + PLUS.len() + PLUS_FIELD.len() + MINUS.len() + 2 + ADD.len();

        // Retargeting to the stock address must reproduce every original instruction byte-for-byte.
        let identity = patches(base, base + QUEUE).expect("stock queue is in reach");
        assert_eq!(identity.len(), expected_count);
        for (site, code) in identity {
            assert_eq!(code, site.bytes, "identity mismatch at {:#x}", site.at);
        }

        // Retargeting above the image must update every displacement/immediate accurately.
        let new_base = base + 0x1000_0000;
        let moved = patches(base, new_base).expect("relocated queue is in reach");
        assert_eq!(moved.len(), expected_count);

        let before = (base + BEFORE) as i64;
        let target = new_base as i64;
        for (site, code) in moved {
            assert_eq!(code.len(), site.bytes.len());
            assert_ne!(code, site.bytes, "nothing changed at {:#x}", site.at);
            let field = code.len() - 4;
            assert_eq!(
                &code[..field],
                &site.bytes[..field],
                "opcode altered at {:#x}",
                site.at
            );
            let d = disp32(&code, field);
            if BASE.iter().any(|s| s.at == site.at) {
                assert_eq!(rip(base, site) + d, target, "BASE at {:#x}", site.at);
            } else if site.at == ENTRY0.at {
                assert_eq!(rip(base, site) + d, target + FIELD as i64, "ENTRY0");
            } else if PLUS.iter().any(|s| s.at == site.at) {
                assert_eq!(before + d, target, "PLUS at {:#x}", site.at);
            } else if PLUS_FIELD.iter().any(|s| s.at == site.at) {
                assert_eq!(before + d, target + 0x18, "PLUS_FIELD at {:#x}", site.at);
            } else if site.at == FIELD_READ.at {
                assert_eq!(before + d, target + FIELD as i64, "FIELD_READ");
            } else if MINUS.iter().any(|s| s.at == site.at) || ADD.iter().any(|s| s.at == site.at) {
                assert_eq!((target - before) + d, 0, "MINUS/ADD at {:#x}", site.at);
                // Site 0x3d758ea is 32-bit `add r8d, imm32`; verify mod-2^32 cancellation.
                if site.at == 0x3d758ea {
                    let cursor = (new_base + 123_456 * ENTRY) as u32;
                    let diff = cursor
                        .wrapping_sub((base + BEFORE) as u32)
                        .wrapping_add(d as i32 as u32);
                    assert_eq!(diff, (123_456 * ENTRY) as u32);
                }
            } else {
                panic!("unclassified site {:#x}", site.at);
            }
        }
    }
}
