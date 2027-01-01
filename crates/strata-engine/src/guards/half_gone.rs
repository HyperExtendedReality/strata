//! Half gone (`STRATA_FIX_HALF_GONE`): things fixed to an object that broke in two
//! stay where they are when one of the halves, or the skeleton of the second, is
//! not there any more.
//!
//! The job that moves them (`+0x131A310`) looks both halves up again, and asks the
//! second for its skeleton, and uses what it gets without a look. Any of the three
//! can be gone by then. Each place tests first and goes on with the next thing
//! that is fixed to the object, as the title does for one it does not move. (A bone
//! the first half no longer has: `STRATA_FIX_BROKEN_HALVES`.) GPL-3.0-or-later.

use super::{Change, Guard};
use crate::detour::far_jump;

/// `mov rax, [rsp+68h]; mov [rsp+78h], rcx`: `rcx` is the first half, the second
/// is at `[rsp+80h]`.
const HALVES: (usize, [u8; 10]) = (
    0x131_A8B8,
    [0x48, 0x8B, 0x44, 0x24, 0x68, 0x48, 0x89, 0x4C, 0x24, 0x78],
);
/// `mov r8d, [rsp+78h]; mov rcx, rax`: `rax` is the second half's skeleton.
const SKELETON: (usize, [u8; 8]) = (0x131_A930, [0x44, 0x8B, 0x44, 0x24, 0x78, 0x48, 0x89, 0xC1]);
/// On with the next thing: `mov rbp, [rsp+88h]; inc edi; jmp` to the loop's head.
const NEXT: usize = 0x131_AB2A;

/// The title's instructions behind `tests`, and then on behind them; each test
/// ends in a `je` over the next `to` bytes, which are set here.
fn stub(base: usize, place: (usize, &[u8]), tests: &[&[u8]]) -> Vec<u8> {
    let goes_on = far_jump(base + place.0 + place.1.len());
    let mut code = Vec::new();
    let mut left: usize = tests.iter().map(|t| t.len() + 2).sum();
    for test in tests {
        code.extend(*test);
        left -= test.len() + 2;
        code.extend([0x74, (left + place.1.len() + goes_on.len()) as u8]);
    }
    code.extend(place.1);
    code.extend(goes_on);
    code.extend(far_jump(base + NEXT));
    code
}

fn halves(base: usize) -> Vec<u8> {
    let tests: [&[u8]; 2] = [
        &[0x48, 0x85, 0xC9],                         // test rcx, rcx
        &[0x48, 0x83, 0xBC, 0x24, 0x80, 0, 0, 0, 0], // cmp qword [rsp+80h], 0
    ];
    stub(base, (HALVES.0, &HALVES.1), &tests)
}

fn skeleton(base: usize) -> Vec<u8> {
    let test: [&[u8]; 1] = [&[0x48, 0x85, 0xC0]]; // test rax, rax
    stub(base, (SKELETON.0, &SKELETON.1), &test)
}

pub(super) fn guard(base: usize) -> Guard {
    Guard {
        switch: "STRATA_FIX_HALF_GONE",
        what: "half of a broken object is gone",
        anchors: vec![
            (
                0x131_A8C2,
                &[
                    0x8B, 0x68, 0x10, 0x48, 0x8B, 0x01, 0xFF, 0x90, 0x88, 0x02, 0, 0,
                ],
            ),
            (0x131_A927, &[0x48, 0x8B, 0x01, 0xFF, 0x90, 0xA8, 0, 0, 0]),
            (
                0x131_A938,
                &[
                    0x48, 0x8D, 0x94, 0x24, 0xA0, 0, 0, 0, 0xE8, 0xFB, 0x3E, 0xD5, 0xFE,
                ],
            ),
            (
                NEXT,
                &[
                    0x48, 0x8B, 0xAC, 0x24, 0x88, 0, 0, 0, 0xFF, 0xC7, 0xE9, 0x30, 0xFC, 0xFF, 0xFF,
                ],
            ),
        ],
        changes: vec![
            Change::jump(HALVES.0, &HALVES.1, halves(base)),
            Change::jump(SKELETON.0, &SKELETON.1, skeleton(base)),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::code;
    use super::*;

    /// Puts returns where the stub would go on in the title: 1 behind the
    /// instructions, 0 at the next thing.
    fn with_returns(mut stub: Vec<u8>) -> Vec<u8> {
        let (on, next) = (stub.len() - 28, stub.len() - 14);
        stub[on..on + 6].copy_from_slice(&[0xB8, 1, 0, 0, 0, 0xC3]);
        stub[next..next + 3].copy_from_slice(&[0x31, 0xC0, 0xC3]);
        stub
    }

    #[test]
    fn a_half_that_is_gone_is_passed_over() {
        // sub rsp, 98h; mov [rsp+80h], rdx; call +9; add rsp, 98h; ret; then the
        // stub, whose stack is 8 lower for the call.
        let mut all = vec![0x48, 0x81, 0xEC, 0x98, 0, 0, 0];
        all.extend([0x48, 0x89, 0x54, 0x24, 0x78]);
        all.extend([0xE8, 8, 0, 0, 0, 0x48, 0x81, 0xC4, 0x98, 0, 0, 0, 0xC3]);
        all.extend(with_returns(halves(0)));
        let map = code(&all).unwrap();
        // SAFETY: the code above; it writes its own stack alone.
        let run: extern "system" fn(usize, usize) -> u32 =
            unsafe { std::mem::transmute(map.as_ptr()) };
        assert_eq!([run(1, 1), run(0, 1), run(1, 0), run(0, 0)], [1, 0, 0, 0]);
    }

    #[test]
    fn no_skeleton_is_passed_over() {
        let mut all = vec![0x48, 0x89, 0xC8]; // mov rax, rcx
        all.extend(with_returns(skeleton(0)));
        let map = code(&all).unwrap();
        // SAFETY: as above; `[rsp+78h]` is the caller's stack, only read.
        let run: extern "system" fn(usize) -> u32 = unsafe { std::mem::transmute(map.as_ptr()) };
        assert_eq!([run(5), run(0)], [1, 0]);
    }
}
