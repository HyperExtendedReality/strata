//! Places where the title uses what a lookup gave without a look at whether it
//! gave anything. Each is a stub of a few instructions that tests first and, with
//! nothing there, goes on where the title goes on for a thing that has none.
//! GPL-3.0-or-later.
//!
//! - wheels (`+0x2C7B38`): what a wheel stands on was let go by another thread
//!   since the last look; it then stands on still ground;
//! - junctions (`+0x4F4A2F0`): the road junction a vehicle drives towards is not
//!   loaded any more, as just after the player is put somewhere else; the vehicle
//!   has none then;
//! - vehicle search (`+0x4BEBA70`): a vehicle whose model information is gone is
//!   passed over, as one the search does not want;
//! - entity parts: a part that is not there is inactive, and a person without it
//!   does not writhe on the ground (`+0x69AF23`, `+0x44F41A4`); the field at
//!   `+0x2B8` of no entity is 0 (`+0x20F36D9`).

use super::{Change, Guard};

/// `test rax, rax` and a jump over the next `over` bytes when it is 0.
fn unless_null(over: usize) -> Vec<u8> {
    vec![0x48, 0x85, 0xC0, 0x74, over as u8]
}

/// Ends a called stub so that the title goes on at `to` and not behind the
/// call at `from`: `add qword [rsp], to - (from + 5); ret`.
fn leave_for(from: usize, to: usize) -> Vec<u8> {
    let mut code = vec![0x48, 0x81, 0x04, 0x24];
    code.extend((to as i32 - (from as i32 + 5)).to_le_bytes());
    code.push(0xC3);
    code
}

/// `mov rdx, [rax+rcx]; mov ecx, [rsp+30h]`: what the wheel stands on, and an
/// argument of the call that follows.
const WHEEL: (usize, [u8; 8]) = (0x2C_7B38, [0x48, 0x8B, 0x14, 0x08, 0x8B, 0x4C, 0x24, 0x30]);
/// The title's next step for a wheel whose ground does not move. It uses
/// neither the flags nor a register set since its own jump there.
const STILL: usize = 0x2C_7812;

fn wheel() -> Vec<u8> {
    let mut code = WHEEL.1.to_vec();
    code[7] += 8; // the stack is 8 lower in the stub
    code.extend([0x48, 0x85, 0xD2, 0x74, 0x01, 0xC3]); // test rdx, rdx; jz +1; ret
    code.extend(leave_for(WHEEL.0, STILL));
    code
}

pub(super) fn wheels() -> Guard {
    Guard {
        switch: "STRATA_FIX_WHEEL_GROUND",
        what: "what a wheel stands on is gone",
        anchors: Vec::new(),
        changes: vec![Change::call(WHEEL.0, &WHEEL.1, wheel())],
    }
}

/// The four reads of `[rax+8Ch]`, `rax` the entrance just looked up, and
/// where the function goes on without one. No way on uses the flags or `rax`.
const ENTRANCES: [(usize, [u8; 8], usize); 4] = [
    // The time to a junction whose distance is known: as the caller set it.
    (
        0x4F4_A401,
        [0xC5, 0xFA, 0x5E, 0x80, 0x8C, 0, 0, 0],
        0x4F4_A419,
    ),
    // The distance of a vehicle not yet on its way in: not known.
    (
        0x4F4_A598,
        [0xC5, 0xCA, 0x5C, 0xB0, 0x8C, 0, 0, 0],
        0x4F4_A4A3,
    ),
    // The time to it, looked up anew: not known.
    (
        0x4F4_A5BB,
        [0xC5, 0xFA, 0x5E, 0x80, 0x8C, 0, 0, 0],
        0x4F4_A4A3,
    ),
    // A vehicle at the first node of its way: as one without an entrance.
    (
        0x4F4_A603,
        [0xC5, 0xFA, 0x10, 0x80, 0x8C, 0, 0, 0],
        0x4F4_A742,
    ),
];

fn entrance(at: usize, read: &[u8], without: usize) -> Vec<u8> {
    let mut code = unless_null(read.len() + 1);
    code.extend(read);
    code.push(0xC3);
    code.extend(leave_for(at, without));
    code
}

pub(super) fn junctions() -> Guard {
    Guard {
        switch: "STRATA_FIX_JUNCTION",
        what: "the junction a vehicle drives towards is gone",
        anchors: Vec::new(),
        changes: ENTRANCES
            .iter()
            .map(|(at, read, without)| Change::call(*at, read, entrance(*at, read, *without)))
            .collect(),
    }
}

/// `mov rax, [rax+650h]` of the model information just looked up. What it gives
/// is read from next, also without a test.
const MODEL: (usize, [u8; 7]) = (0x4BE_BB60, [0x48, 0x8B, 0x80, 0x50, 0x06, 0, 0]);
/// The search's "not this one".
const NOT_THIS: usize = 0x4BE_BBB1;

fn model() -> Vec<u8> {
    let mut code = unless_null(MODEL.1.len() + 6);
    code.extend(MODEL.1);
    code.extend(unless_null(1));
    code.push(0xC3);
    code.extend(leave_for(MODEL.0, NOT_THIS));
    code
}

pub(super) fn vehicle_search() -> Guard {
    Guard {
        switch: "STRATA_FIX_VEHICLE_SEARCH",
        what: "a vehicle whose model information is gone",
        anchors: Vec::new(),
        changes: vec![Change::call(MODEL.0, &MODEL.1, model())],
    }
}

/// `test byte [rax+20h], 1; sete al`: whether a part is inactive.
const INACTIVE: (usize, [u8; 7]) = (0x69_AF23, [0xF6, 0x40, 0x20, 0x01, 0x0F, 0x94, 0xC0]);
/// `mov al, [rax+0E5Dh]; and al, 40h; shr al, 6`: whether a person writhes.
const WRITHES: (usize, [u8; 11]) = (
    0x44F_41A4,
    [0x8A, 0x80, 0x5D, 0x0E, 0, 0, 0x24, 0x40, 0xC0, 0xE8, 0x06],
);

/// The title's instructions, without the first (the read, `read` bytes long)
/// when there is no part: then `rax` is 0 and the zero flag set, so `sete`
/// makes it 1 and the `and` and `shr` leave it 0.
fn part(code: &[u8], read: usize) -> Vec<u8> {
    let mut stub = unless_null(read);
    stub.extend(code);
    stub.push(0xC3);
    stub
}

/// `mov eax, [rax+2B8h]; add rsp, 30h; pop rsi; ret`, and padding.
const FIELD: (usize, [u8; 23]) = (
    0x20F_36D9,
    [
        0x8B, 0x80, 0xB8, 0x02, 0, 0, 0x48, 0x83, 0xC4, 0x30, 0x5E, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC,
        0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    ],
);

/// The same behind a test, in the room the padding leaves.
fn field() -> Vec<u8> {
    let mut code = unless_null(6);
    code.extend(&FIELD.1[..12]);
    code.resize(FIELD.1.len(), 0xCC);
    code
}

pub(super) fn parts() -> Guard {
    Guard {
        switch: "STRATA_FIX_ENTITY_PARTS",
        what: "a part an entity does not have",
        anchors: Vec::new(),
        changes: vec![
            Change::call(INACTIVE.0, &INACTIVE.1, part(&INACTIVE.1, 4)),
            Change::call(WRITHES.0, &WRITHES.1, part(&WRITHES.1, 6)),
            Change::patch(FIELD.0, &FIELD.1, field()),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::code;
    use super::*;

    /// Runs `stub` the way the title would: called with `rax` set from a place
    /// whose next byte is the ordinary way on (answers `ah` = 1), with 2 on the
    /// other way, 0x40 bytes further. The stub's way out is set to that.
    fn went(stub: &[u8], way_out: usize, rax: usize) -> u8 {
        // push rbx; sub rsp, 20h; mov rax, rcx; call stub; mov eax, 1; jmp end
        let mut page = vec![0xCCu8; 0x200];
        page[..8].copy_from_slice(&[0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xC8]);
        page[8] = 0xE8;
        page[9..13].copy_from_slice(&(0x100i32 - 13).to_le_bytes());
        let end = |way: u8| [0xB8, way, 0, 0, 0, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3];
        page[13..24].copy_from_slice(&end(1));
        page[13 + 0x40..24 + 0x40].copy_from_slice(&end(2));
        page[0x100..0x100 + stub.len()].copy_from_slice(stub);
        page[0x100 + way_out..0x104 + way_out].copy_from_slice(&0x40i32.to_le_bytes());
        let page = code(&page).unwrap();
        // SAFETY: the code just written, which keeps the calling convention.
        let run: extern "system" fn(usize) -> u32 = unsafe { std::mem::transmute(page.as_ptr()) };
        run(rax) as u8
    }

    #[test]
    fn a_thing_that_is_there_is_read_and_none_leaves() {
        let mut there = vec![0usize; 0x700 / 8];
        let at = there.as_ptr() as usize;
        for (site, read, without) in ENTRANCES {
            let stub = entrance(site, &read, without);
            assert_eq!((went(&stub, 18, at), went(&stub, 18, 0)), (1, 2));
        }
        let stub = model();
        let out = stub.len() - 5;
        assert_eq!((went(&stub, out, at), went(&stub, out, 0)), (2, 2));
        there[0x650 / 8] = 5;
        assert_eq!(went(&stub, out, at), 1);
    }

    #[test]
    fn a_part_answers_as_before_and_none_does_not_fault() {
        let mut part_of = vec![0u8; 0x1000];
        let at = part_of.as_mut_ptr() as usize;
        let ask = |stub: &[u8], rax: usize| {
            let mut whole = vec![0x48, 0x89, 0xC8]; // mov rax, rcx
            whole.extend(stub);
            let page = code(&whole).unwrap();
            // SAFETY: as in `went`.
            let run: extern "system" fn(usize) -> u8 =
                unsafe { std::mem::transmute(page.as_ptr()) };
            run(rax)
        };
        let (inactive, writhes) = (part(&INACTIVE.1, 4), part(&WRITHES.1, 6));
        assert_eq!((ask(&inactive, at), ask(&writhes, at)), (1, 0));
        // SAFETY: the test's own bytes.
        unsafe {
            (at as *mut u8).add(0x20).write(1);
            (at as *mut u8).add(0xE5D).write(0x40);
        }
        assert_eq!((ask(&inactive, at), ask(&writhes, at)), (0, 1));
        assert_eq!((ask(&inactive, 0), ask(&writhes, 0)), (1, 0));
        drop(part_of);
    }

    #[test]
    fn the_wheel_keeps_its_argument_and_leaves_without_ground() {
        let code = wheel();
        assert_eq!(code[..8], [0x48, 0x8B, 0x14, 0x08, 0x8B, 0x4C, 0x24, 0x38]);
        let by = i32::from_le_bytes(code[18..22].try_into().unwrap());
        assert_eq!((WHEEL.0 + 5).wrapping_add_signed(by as isize), STILL);
        assert_eq!(field().len(), FIELD.1.len());
        assert_eq!(field()[5..17], FIELD.1[..12]);
    }
}
