//! File streams (`STRATA_FIX_FILE_STREAMS`): the title keeps 16 buffered file
//! streams of 64 KiB, and one thread more that opens a file finds the list empty:
//! the open stops at a breakpoint (`+0x15DBF69`) and answers that there is no such
//! file. On a PC more of its loading jobs run at once than on the console (runs
//! G349 and G350: nine opens lost in the first seconds).
//!
//! Each stream gets memory of its own instead, made as it opens and freed as it
//! closes. The title's list is never taken from any more, so its question whether
//! a place is free (`+0x15DBEB9`) is always answered yes. GPL-3.0-or-later.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::{Change, Guard};
use crate::detour::far_jump;

/// A stream: its buffer and then its fields.
const STREAM: Layout = match Layout::from_size_align(0x1_0030, 16) {
    Ok(layout) => layout,
    Err(_) => panic!("a valid layout"),
};
/// The title's own 16 streams (an offset in the image).
const OWN: std::ops::Range<usize> = 0x78F_6A50..0x78F_6A50 + 16 * 0x1_0030;

static BASE: AtomicUsize = AtomicUsize::new(0);

/// In place of taking a stream from the list. As there, nothing in it is set.
extern "system" fn take(_list: usize, _bytes: u32) -> *mut u8 {
    // SAFETY: the size is not zero.
    let stream = unsafe { alloc(STREAM) };
    if stream.is_null() {
        handle_alloc_error(STREAM);
    }
    stream
}

/// In place of giving a stream back.
unsafe extern "system" fn give(_list: usize, stream: *mut u8) {
    let own = OWN.contains(&(stream as usize).wrapping_sub(BASE.load(Relaxed)));
    if !stream.is_null() && !own {
        // SAFETY: from `take`, and the title closes a stream once.
        unsafe { dealloc(stream, STREAM) };
    }
}

pub(super) fn guard(base: usize) -> Guard {
    BASE.store(base, Relaxed);
    Guard {
        switch: "STRATA_FIX_FILE_STREAMS",
        what: "more than 16 files open at once",
        anchors: vec![
            // cmp qword [free streams], 0; je to the breakpoint; lea rcx, [list]; mov edx, 10030h
            (
                0x15D_BEB9,
                &[
                    0x48, 0x83, 0x3D, 0x6F, 0xAB, 0x31, 0x06, 0x00, 0x0F, 0x84, 0xA3, 0x00, 0x00,
                    0x00, 0x48, 0x8D, 0x0D, 0x42, 0xAB, 0x31, 0x06, 0xBA, 0x30, 0x00, 0x01, 0x00,
                ],
            ),
            // lea rcx, [list]; mov rdx, rsi
            (
                0x9D_F7B9,
                &[0x48, 0x8D, 0x0D, 0x50, 0x72, 0xF1, 0x06, 0x48, 0x89, 0xF2],
            ),
        ],
        changes: vec![
            Change::call(
                0x15D_BED3,
                &[0xE8, 0x08, 0xB9, 0xB5, 0xFE],
                far_jump(take as *const () as usize),
            ),
            Change::call(
                0x9D_F7C3,
                &[0xE8, 0xB8, 0x63, 0x4C, 0x04],
                far_jump(give as *const () as usize),
            ),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_streams_are_open_at_once_and_each_is_whole() {
        let bytes = STREAM.size();
        let open: Vec<*mut u8> = (0..100).map(|_| take(0, bytes as u32)).collect();
        for (i, &stream) in open.iter().enumerate() {
            assert_eq!(stream as usize % 16, 0);
            // SAFETY: a whole stream of our own.
            unsafe { stream.write_bytes(i as u8, bytes) };
        }
        for (i, &stream) in open.iter().enumerate() {
            // SAFETY: as above, and given back once.
            unsafe {
                let held = std::slice::from_raw_parts(stream, bytes);
                assert!(held.iter().all(|&b| b == i as u8));
                give(0, stream);
            }
        }
    }

    #[test]
    fn the_titles_own_streams_are_left_alone() {
        // SAFETY: neither is freed.
        unsafe {
            give(0, std::ptr::null_mut());
            give(0, (BASE.load(Relaxed) + OWN.start) as *mut u8);
        }
    }
}
