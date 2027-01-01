//! Pools and lists of the title that end it when they are full. GPL-3.0-or-later.
//!
//! - jobs (`STRATA_FIX_JOB_ROOM`): 448 places for jobs written down, and as many
//!   as its list of pools says for those somebody waits for, which stop the title
//!   at once when none is free (`+0x54D4E`); both get four times as many. A queue
//!   holds 2,048 jobs, so there are never more than 2,000 places;
//! - objects (`STRATA_FIX_OBJECT_ROOM`): 1,500 things of the world that are there
//!   in full (`+0x515566B`), now 3,000, and 40,000 things known by name
//!   (`+0x3E425DA`), now 60,000;
//! - given back (`STRATA_FIX_RELEASE_LISTS`): the two lists of the records a frame
//!   gives back hold 40,000 each, and nobody looks whether one is full: they move
//!   to memory of ours with 262,144 each.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Change, Guard};
use crate::detour::far_jump;

/// Where the title asks its list of pools, by name, how many places one has:
/// `u32(list, length, name, places if it is not there)`.
const LIST: usize = 0x50C_EF40;
static ASK: AtomicUsize = AtomicUsize::new(0);

/// # Safety
/// The title's own arguments, once `ASK` is set.
unsafe fn ask(list: usize, length: u32, name: u32, without: u32) -> u32 {
    // SAFETY: by this function's contract.
    unsafe {
        let ask: unsafe extern "system" fn(usize, u32, u32, u32) -> u32 =
            std::mem::transmute(ASK.load(Ordering::Acquire));
        ask(list, length, name, without)
    }
}

/// Four times `own`, at most `most` and never fewer than `own`.
fn room(own: u32, most: u32) -> u32 {
    own.saturating_mul(4).min(most).max(own)
}

unsafe extern "system" fn jobs(list: usize, length: u32, name: u32, without: u32) -> u32 {
    // SAFETY: the title's own call.
    room(unsafe { ask(list, length, name, without) }, 2000)
}
unsafe extern "system" fn waited(list: usize, length: u32, name: u32, without: u32) -> u32 {
    // A handle has 17 bits for the place; the last two mean something else.
    // SAFETY: as above.
    room(unsafe { ask(list, length, name, without) }, 0x1_FFFD)
}
unsafe extern "system" fn objects(list: usize, length: u32, name: u32, without: u32) -> u32 {
    // SAFETY: as above.
    unsafe { ask(list, length, name, without) }.max(3000)
}
unsafe extern "system" fn named(list: usize, length: u32, name: u32, without: u32) -> u32 {
    // SAFETY: as above.
    unsafe { ask(list, length, name, without) }.max(60_000)
}

pub(super) fn job_room(base: usize) -> Guard {
    ASK.store(base + LIST, Ordering::Release);
    Guard {
        switch: "STRATA_FIX_JOB_ROOM",
        what: "more places for jobs",
        anchors: Vec::new(),
        changes: vec![
            Change::call(
                0x5B7_B080,
                &[0xE8, 0xBB, 0x3E, 0x55, 0xFF],
                far_jump(waited as *const () as usize),
            ),
            Change::call(
                0x5B7_B100,
                &[0xE8, 0x3B, 0x3E, 0x55, 0xFF],
                far_jump(jobs as *const () as usize),
            ),
        ],
    }
}

pub(super) fn object_room(base: usize) -> Guard {
    ASK.store(base + LIST, Ordering::Release);
    Guard {
        switch: "STRATA_FIX_OBJECT_ROOM",
        what: "more places for the world's objects",
        anchors: Vec::new(),
        changes: vec![
            Change::call(
                0x5BB_10E0,
                &[0xE8, 0x5B, 0xDE, 0x51, 0xFF],
                far_jump(objects as *const () as usize),
            ),
            Change::call(
                0x5DC_1020,
                &[0xE8, 0x1B, 0xDF, 0x30, 0xFF],
                far_jump(named as *const () as usize),
            ),
        ],
    }
}

const BUILT: usize = 40_000;
const ROOM: usize = 1 << 18;

/// A list has two frames: a head of 8 bytes and the entries, 4 bytes each.
const fn frame(entries: usize) -> usize {
    8 + 4 * entries
}

/// One of the two lists: where it is, its two `lea`s and its two `imul`s by a
/// frame's bytes, each seven bytes with the value last.
struct List {
    first: usize,
    leas: [(usize, &'static [u8; 7]); 2],
    frames: [(usize, &'static [u8; 7]); 2],
}

const LISTS: [List; 2] = [
    List {
        first: 0x8F2_3D30,
        leas: [
            (0xB_44B5, &[0x4C, 0x8D, 0x0D, 0x74, 0xF8, 0xE6, 0x08]),
            (0x524_4DC6, &[0x48, 0x8D, 0x3D, 0x63, 0xEF, 0xCD, 0x03]),
        ],
        frames: [
            (0xB_44D3, &[0x4D, 0x69, 0xC0, 0x08, 0x71, 0x02, 0]),
            (0x524_4DE6, &[0x48, 0x69, 0xC0, 0x08, 0x71, 0x02, 0]),
        ],
    },
    List {
        first: 0x8F7_1F50,
        leas: [
            (0xB_4485, &[0x4C, 0x8D, 0x05, 0xC4, 0xDA, 0xEB, 0x08]),
            (0x524_4EA3, &[0x48, 0x8D, 0x35, 0xA6, 0xD0, 0xD2, 0x03]),
        ],
        frames: [
            (0xB_449A, &[0x48, 0x69, 0xD2, 0x08, 0x71, 0x02, 0]),
            (0x524_4EBD, &[0x48, 0x69, 0xC0, 0x08, 0x71, 0x02, 0]),
        ],
    },
];

fn with(code: &[u8; 7], value: i64) -> Option<Vec<u8>> {
    let mut code = code.to_vec();
    code[3..].copy_from_slice(&i32::try_from(value).ok()?.to_le_bytes());
    Some(code)
}

/// The changes for lists that lie from `block` on.
fn moved(base: usize, block: usize) -> Option<Vec<Change>> {
    let mut changes = Vec::new();
    for (k, list) in LISTS.iter().enumerate() {
        let home = block + k * 2 * frame(ROOM);
        for (at, old) in list.leas {
            let new = with(old, home as i64 - (base + at + 7) as i64)?;
            changes.push(Change::patch(at, old, new));
        }
        for (at, old) in list.frames {
            changes.push(Change::patch(at, old, with(old, frame(ROOM) as i64)?));
        }
    }
    Some(changes)
}

pub(super) fn release_lists(base: usize, size: usize) -> Option<Guard> {
    let block = crate::near::near_block(base, size, 4 * frame(ROOM)).ok()? as usize;
    Some(Guard {
        switch: "STRATA_FIX_RELEASE_LISTS",
        what: "more room for what a frame gives back",
        anchors: Vec::new(),
        changes: moved(base, block)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pool_gets_more_places_and_never_fewer() {
        assert_eq!(
            (room(448, 2000), room(900, 2000), room(3000, 2000)),
            (1792, 2000, 3000)
        );
        assert_eq!(room(u32::MAX, 0x1_FFFD), u32::MAX);
    }

    #[test]
    fn the_bytes_named_are_those_of_the_lists() {
        for list in LISTS {
            for (at, old) in list.leas {
                let by = i32::from_le_bytes(old[3..].try_into().unwrap());
                assert_eq!((at + 7).wrapping_add_signed(by as isize), list.first);
            }
            for (_, old) in list.frames {
                let bytes = i32::from_le_bytes(old[3..].try_into().unwrap());
                assert_eq!(bytes as usize, frame(BUILT));
            }
        }
        let base = 0x1_4000_0000;
        let block = base + 0xA00_0000;
        for (k, list) in moved(base, block).unwrap().chunks(4).enumerate() {
            for change in &list[..2] {
                let super::super::Code::Patch(new) = &change.code else {
                    panic!()
                };
                let by = i32::from_le_bytes(new[3..].try_into().unwrap());
                let goes = (base + change.at + 7).wrapping_add_signed(by as isize);
                assert_eq!(goes, block + k * 2 * frame(ROOM));
            }
        }
    }
}
