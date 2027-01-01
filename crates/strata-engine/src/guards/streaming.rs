//! What comes into the picture, and how. GPL-3.0-or-later.
//!
//! - fade in (`STRATA_FIX_FADE_IN`): what is loaded in front of the camera can
//!   start transparent and come in over some frames (`+0x2628250`), for the levels
//!   of detail a mask names, which the title clears in every frame, so everything
//!   popped in. The mask now names the finest level and small things; the levels
//!   between stay out, or coarse roads and walls could remain over what replaces
//!   them. The steps are a third of the title's, so it takes 15 frames;
//! - aim range (`STRATA_FIX_AIM_RANGE`): while the player aims, the title looks
//!   for things to draw as far as the narrower view would let it see, and adds a
//!   margin: many more things for a moment, each time the player aims. The range
//!   stays that of the ordinary view while aiming and 0.4 s after it;
//! - ray steps (`STRATA_FIX_RAY_STEPS`): a thing of the ray-traced scene says how
//!   far it went since the last frame, and light that rays gathered near a moving
//!   one is forgotten. One kind has a place of its own beside its entity's (caps
//!   and bags on a shop's shelves); for it the title took the entity's place now
//!   less the thing's own before, up to a metre in every frame without anything
//!   moving. Now both are the thing's own.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use super::{Change, Guard};
use crate::detour::far_jump;

pub(super) fn fade_in() -> Guard {
    Guard {
        switch: "STRATA_FIX_FADE_IN",
        what: "what is loaded pops in",
        anchors: Vec::new(),
        changes: vec![
            // add ecx, 51 -> add ecx, 17
            Change::patch(0x262_865B, &[0x83, 0xC1, 0x33], [0x83, 0xC1, 0x11]),
            // mov dword [the mask], 0 -> levels 0 and 5
            Change::patch(
                0x3E5_7175,
                &[0xC7, 0x05, 0xB1, 0x01, 0xFA, 0x05, 0, 0, 0, 0],
                [0xC7, 0x05, 0xB1, 0x01, 0xFA, 0x05, 0x21, 0, 0, 0],
            ),
        ],
    }
}

const IDLE: u64 = 0;
const AIMING: u64 = u64::MAX;
const AFTER_US: u64 = 400_000;
/// `f32(f32 angle)`: how much farther things are looked for at that angle.
const RANGE_OF: usize = 0x329_8360;
/// 1 while the player aims.
const AIM: usize = 0x98D_7819;

static BASE: AtomicUsize = AtomicUsize::new(0);

/// [`AIMING`], or until when the hold lasts, or [`IDLE`].
struct Hold(AtomicU64);

impl Hold {
    fn range(&self, aim: u8, angle: f32, own: f32, now: u64) -> f32 {
        let mut old = self.0.load(Relaxed);
        loop {
            let next = if aim == 1 {
                AIMING
            } else if aim != 0 || !angle.is_finite() || !own.is_finite() || own <= 1.0 {
                IDLE
            } else if old == AIMING {
                now + AFTER_US
            } else if now < old {
                old
            } else {
                IDLE
            };
            match self.0.compare_exchange_weak(old, next, Relaxed, Relaxed) {
                Ok(_) => return if next != IDLE && own > 1.0 { 1.0 } else { own },
                Err(now) => old = now,
            }
        }
    }
}

extern "system" fn range(angle: f32) -> f32 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    static HOLD: Hold = Hold(AtomicU64::new(IDLE));
    let base = BASE.load(Relaxed);
    // SAFETY: the title's own function and a byte of its data.
    let (own, aim) = unsafe {
        let own: extern "system" fn(f32) -> f32 = std::mem::transmute(base + RANGE_OF);
        (own(angle), ((base + AIM) as *const u8).read_volatile())
    };
    HOLD.range(aim, angle, own, START.elapsed().as_micros() as u64)
}

pub(super) fn aim_range(base: usize) -> Guard {
    BASE.store(base, Relaxed);
    Guard {
        switch: "STRATA_FIX_AIM_RANGE",
        what: "many more things drawn while the player aims",
        anchors: Vec::new(),
        changes: vec![
            // vmovss [the margin], xmm0
            Change::patch(
                0x3E5_7433,
                &[0xC5, 0xFA, 0x11, 0x05, 0xCD, 0x23, 0xE1, 0x02],
                [0x90; 8],
            ),
            Change::call(
                0x3E5_7405,
                &[0xE8, 0x56, 0x0F, 0x44, 0xFF],
                far_jump(range as *const () as usize),
            ),
        ],
    }
}

/// `vmovdqa xmm0, [rbx+70h]`: the entity's place; `rdi` is the thing.
const PLACE: (usize, [u8; 5]) = (0x8_FAA3, [0xC5, 0xF9, 0x6F, 0x43, 0x70]);
/// What a thing with a matrix of its own answers for the last frame's.
const OWN_LAST: usize = 0x55B_F750;

/// Takes the thing's own place for those that answer with `own_last`. `rax`,
/// `rcx` and the flags are written behind it before they are read.
fn own_place(own_last: usize) -> Vec<u8> {
    let mut code = PLACE.1.to_vec();
    code.extend([0x48, 0x8B, 0x07, 0x48, 0xB9]); // mov rax, [rdi]; mov rcx, own_last
    code.extend(own_last.to_le_bytes());
    code.extend([0x48, 0x39, 0x88, 0xB8, 0, 0, 0, 0x75, 0x08]); // cmp [rax+0B8h], rcx; jne +8
    code.extend([0xC5, 0xF9, 0x6F, 0x87, 0x90, 0x01, 0, 0, 0xC3]); // vmovdqa xmm0, [rdi+190h]; ret
    code
}

pub(super) fn ray_steps(base: usize) -> Guard {
    Guard {
        switch: "STRATA_FIX_RAY_STEPS",
        what: "things on a shelf that count as moving",
        anchors: vec![
            (
                0x8_FAA8,
                &[
                    0xC5, 0xFB, 0x10, 0x3D, 0xE0, 0xA1, 0x0C, 0x06, 0x48, 0x8B, 0x07, 0x48, 0x8D,
                    0x74, 0x24, 0x50, 0x48, 0x89, 0xF9,
                ],
            ),
            (0x8_FAD5, &[0xFF, 0x90, 0xB8, 0, 0, 0]),
            (
                OWN_LAST,
                &[
                    0xC5, 0xF8, 0x28, 0x81, 0xF0, 0x01, 0, 0, 0xC5, 0xF8, 0x28, 0x89, 0, 0x02, 0, 0,
                ],
            ),
        ],
        changes: vec![Change::call(PLACE.0, &PLACE.1, own_place(base + OWN_LAST))],
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::code;
    use super::*;

    #[test]
    fn the_range_stays_while_aiming_and_a_moment_after() {
        let hold = Hold(AtomicU64::new(IDLE));
        assert_eq!(hold.range(0, 50.0, 1.5, 10), 1.5, "not aiming: the title's");
        assert_eq!(hold.range(1, 20.0, 3.0, 20), 1.0);
        assert_eq!(hold.range(0, 30.0, 2.0, 30), 1.0, "just let go");
        assert_eq!(hold.range(0, 30.0, 2.0, 30 + AFTER_US - 1), 1.0);
        assert_eq!(hold.range(0, 30.0, 2.0, 30 + AFTER_US), 2.0);
        assert_eq!(hold.range(1, 20.0, 3.0, AFTER_US * 2), 1.0);
        assert_eq!(hold.range(0, 50.0, 1.0, AFTER_US * 2 + 1), 1.0);
        assert_eq!(
            hold.range(0, 30.0, 2.0, AFTER_US * 2 + 2),
            2.0,
            "the view is ordinary again"
        );
    }

    #[repr(C, align(16))]
    struct Bytes([u8; 0x200]);

    #[test]
    fn a_thing_with_its_own_place_answers_it() {
        // push rdi; push rbx; mov rdi, rcx; mov rbx, rdx; call the stub;
        // movd eax, xmm0; pop rbx; pop rdi; ret
        let mut page = vec![
            0x57, 0x53, 0x48, 0x89, 0xCF, 0x48, 0x89, 0xD3, 0xE8, 7, 0, 0, 0,
        ];
        page.extend([0x66, 0x0F, 0x7E, 0xC0, 0x5B, 0x5F, 0xC3]);
        page.extend(own_place(0x1234_5678));
        let page = code(&page).unwrap();
        // SAFETY: the code just written, for this signature.
        let run: extern "system" fn(*const u8, *const u8) -> u32 =
            unsafe { std::mem::transmute(page.as_ptr()) };
        let taken = |answers: usize| {
            let mut table = [0usize; 0x20];
            table[0xB8 / 8] = answers;
            let (mut thing, mut entity) = (Bytes([0; 0x200]), Bytes([0; 0x200]));
            thing.0[..8].copy_from_slice(&(table.as_ptr() as usize).to_le_bytes());
            thing.0[0x190] = 1;
            entity.0[0x70] = 2;
            run(thing.0.as_ptr(), entity.0.as_ptr())
        };
        assert_eq!((taken(0x1234_5678), taken(0x5555)), (1, 2));
    }
}
