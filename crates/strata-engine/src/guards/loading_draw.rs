//! Loading draw (`STRATA_FIX_LOADING_DRAW`): the loading screen is first drawn when
//! the title has made the pools a draw takes its records from.
//!
//! The loading screen's thread can be faster than the one that makes them
//! (`+0xCC1385`). Its draw then takes a record from a pool that is not there. The
//! title says when they are (a byte, set at `+0xCC138C`); until then the draw is
//! left out. GPL-3.0-or-later.

use super::{Change, Guard};
use crate::detour::far_jump;

/// The thread's call of its draw, and the draw.
const CALL: (usize, [u8; 5]) = (0x4FD_1C39, [0xE8, 0x52, 0x05, 0x15, 0xFB]);
const DRAW: usize = 0x12_2190;
/// 1 when the pools are there.
const MADE: usize = 0x8FC_017C;

/// On to `draw` once the byte at `made` is 1. `rax` is nobody's at a call.
fn when_made(made: usize, draw: usize) -> Vec<u8> {
    let mut code = vec![0x48, 0xB8]; // mov rax, made
    code.extend(made.to_le_bytes());
    code.extend([0x80, 0x38, 0x01, 0x74, 0x01, 0xC3]); // cmp byte [rax], 1; je +1; ret
    code.extend(far_jump(draw));
    code
}

pub(super) fn guard(base: usize) -> Guard {
    Guard {
        switch: "STRATA_FIX_LOADING_DRAW",
        what: "the loading screen is drawn before there is anything to draw with",
        anchors: vec![(0xCC_138C, &[0xC6, 0x05, 0xE9, 0xED, 0x2F, 0x08, 0x01])],
        changes: vec![Change::call(
            CALL.0,
            &CALL.1,
            when_made(base + MADE, base + DRAW),
        )],
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::code;
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    #[test]
    fn nothing_is_drawn_before_the_pools_are_made() {
        static DRAWN: AtomicU32 = AtomicU32::new(0);
        extern "system" fn draw(what: u32) {
            DRAWN.fetch_add(what, Relaxed);
        }
        assert_eq!(
            (CALL.0 + 5).wrapping_add_signed(0xFB15_0552u32 as i32 as isize),
            DRAW
        );
        let mut made = Box::new(0u8);
        let at = &raw mut *made;
        let map = code(&when_made(at as usize, draw as *const () as usize)).unwrap();
        // SAFETY: the code above; the byte is ours.
        unsafe {
            let run: extern "system" fn(u32) = std::mem::transmute(map.as_ptr());
            run(3);
            assert_eq!(DRAWN.load(Relaxed), 0);
            at.write_volatile(1);
            run(3);
        }
        assert_eq!(DRAWN.load(Relaxed), 3);
    }
}
