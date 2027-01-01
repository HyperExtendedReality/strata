//! The step of the ropes: its length, what is turned to it, and the pieces of
//! code that stand in for the solver's instructions.

use std::arch::asm;

use super::super::rope_step::{Pace, TITLE_STEP, age, air, contact, over, renew, water, wind};
use super::*;

const TITLE_BITS: u32 = 0x3d08_8889;

/// The steps of frames of these lengths, and how much older a rope got.
fn paced(times: impl IntoIterator<Item = f32>) -> (Vec<f32>, u32) {
    let mut pace = Pace::new();
    let mut age = 0;
    let steps = times.into_iter().map(|time| {
        let (step, older) = pace.next(time);
        assert!(older <= 1);
        age += older;
        step
    });
    (steps.collect(), age)
}

#[test]
fn a_rope_moves_and_ages_by_the_time_that_passed() {
    for per_second in [30u16, 60, 120, 240, 1000] {
        let time = 1.0 / f32::from(per_second);
        let (steps, age) = paced((0..per_second * 3).map(|_| time));
        assert!(steps.iter().all(|step| *step == time), "{per_second}");
        assert!(
            (89..=90).contains(&age),
            "{per_second}: three seconds are 90 of the title's frames, not {age}"
        );
    }
    // Uneven frames, none four times as long as the one before.
    let uneven = [0.007, 0.011, 0.0085, 0.02, 0.0069, 0.016, 0.0083];
    let (steps, _) = paced(uneven);
    assert_eq!(steps, uneven);
}

#[test]
fn from_thirty_frames_down_the_step_is_the_title_s() {
    assert_eq!(TITLE_STEP.to_bits(), TITLE_BITS);
    for time in [TITLE_STEP, 0.05, 1.0 / 15.0, 0.3, f32::INFINITY] {
        let (steps, age) = paced([time; 90]);
        assert!(
            steps.iter().all(|step| step.to_bits() == TITLE_BITS),
            "{time}"
        );
        assert_eq!(age, 90, "{time}: one a frame");
    }
    for share in [0.0, 0.001, 0.05, 0.2, 0.7, 1.0, 1.5, -0.1] {
        assert_eq!(over(share, TITLE_STEP).to_bits(), f32::to_bits(share));
    }
}

#[test]
fn a_long_frame_among_short_ones_is_taken_in_turns() {
    let (steps, _) = paced([0.002, 0.002, 0.3, 0.3, 0.3, 0.002]);
    assert_eq!(steps[1..], [0.002, 0.008, 0.032, TITLE_STEP, 0.002]);
    // At 120 frames a second a hitch is not cut.
    let (steps, _) = paced([1.0 / 120.0, 1.0 / 120.0, 0.0333]);
    assert_eq!(steps[2], 0.0333);
}

#[test]
fn no_time_is_no_step_and_the_next_one_is_whole() {
    let (steps, age) = paced([0.0, 0.0, 0.016, -1.0, 0.016]);
    assert_eq!((steps, age), (vec![0.0, 0.0, 0.016, 0.0, 0.016], 0));
}

#[test]
fn two_short_steps_take_what_a_long_one_does() {
    for share in [0.001f32, 0.03, 0.2, 0.5, 0.95] {
        for parts in [2u8, 4, 8, 33] {
            let left = 1.0 - over(share, TITLE_STEP / f32::from(parts));
            let taken = 1.0 - left.powi(i32::from(parts));
            assert!((taken - share).abs() < 1e-5, "{share} in {parts}: {taken}");
        }
    }
    assert_eq!(
        (over(0.0, 0.01), over(1.0, 0.01), over(0.2, 0.0)),
        (0.0, 1.0, 0.0)
    );
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Four([f32; 4]);

/// The only test that uses the step all the workers see.
#[test]
fn the_solver_gets_its_shares_for_the_step_and_keeps_its_registers() {
    const ONE: Four = Four([1.0, 2.0, 3.0, 4.0]);
    const TWO: Four = Four([5.0, 6.0, 7.0, 8.0]);
    const FOUR: Four = Four([9.0, 10.0, 11.0, 12.0]);
    let mut manager = [7.0f32; 8];
    let mut rope = [0.0f32; 0x40];
    (rope[0xcc / 4], rope[0xc0 / 4]) = (0.05, 0.3);
    let touch = [0.0f32, 0.0, 0.0, 0.7];
    for time in [TITLE_STEP, 1.0 / 60.0, 1.0 / 120.0] {
        // SAFETY: as much memory as the manager's fields.
        unsafe { renew(manager.as_mut_ptr() as usize, time) };
        assert_eq!(
            manager,
            [7.0, 7.0, 7.0, 7.0, time, 7.0, 7.0, 7.0],
            "the step only"
        );

        let mut out = [Four([0.0; 4]); 4];
        let mut kept = [ONE, TWO, FOUR];
        let (rax, r8): (u64, u64);
        // SAFETY: each piece reads the rope or the contact it is given and
        // changes registers a call may, but for `xmm7` and `xmm13`, named here.
        unsafe {
            asm!("call {f}", "vmovaps [rdi], xmm7", f = in(reg) air as *const () as usize, in("rdi") &raw mut out[0],
                in("rsi") rope.as_ptr(), inout("rax") 0x1234_5678_9abc_u64 => rax, out("xmm7") _, clobber_abi("system"));
            asm!("vmovaps xmm0, [r13]", "call {f}", "vmovaps [rdi], xmm13", "vmovaps [r13], xmm0",
                f = in(reg) wind as *const () as usize, in("rdi") &raw mut out[1], in("r13") &raw mut kept[0],
                in("rsi") rope.as_ptr(), inout("r8") 0x8765_4321_u64 => r8, out("xmm13") _, clobber_abi("system"));
        }
        assert_eq!((rax, r8), (0x1234_5678_9abc, 0x8765_4321));
        assert_eq!(kept, [ONE, TWO, FOUR]);
        // SAFETY: as above.
        unsafe {
            asm!("vmovaps xmm1, [r13]", "vmovaps xmm5, [r13+16]", "call {f}", "vmovaps [rdi], xmm2",
                "vmovaps [r13], xmm1", "vmovaps [r13+16], xmm5",
                f = in(reg) water as *const () as usize, in("rdi") &raw mut out[2], in("r13") kept.as_mut_ptr(),
                clobber_abi("system"));
            asm!("vmovaps xmm1, [r13]", "vmovaps xmm2, [r13+16]", "vmovaps xmm4, [r13+32]", "call {f}",
                "vmovaps [rdi], xmm0", "vmovaps [r13], xmm1", "vmovaps [r13+16], xmm2", "vmovaps [r13+32], xmm4",
                f = in(reg) contact as *const () as usize, in("rdi") &raw mut out[3], in("r13") kept.as_mut_ptr(),
                in("r12") touch.as_ptr(), clobber_abi("system"));
        }
        assert_eq!(kept, [ONE, TWO, FOUR]);
        let push = 2.0 * over(0.15, time);
        assert_eq!(
            out,
            [
                Four([over(0.05, time); 4]),
                Four([push, 0.0, 0.0, 0.0]),
                Four([over(0.2, time); 4]),
                Four([over(0.7, time); 4])
            ]
        );
        if time == TITLE_STEP {
            assert_eq!(
                (out[0].0[0], push, out[2].0[0], out[3].0[0]),
                (0.05, 0.3, 0.2, 0.7),
                "the title's own numbers"
            );
        }
    }
    // Eight frames of a 120th are two of a thirtieth.
    let mut ages = vec![];
    for _ in 0..8 {
        // SAFETY: as above.
        let age: u32 = unsafe {
            renew(manager.as_mut_ptr() as usize, 1.0 / 120.0);
            let age: u32;
            asm!("call {f}", f = in(reg) age_at(), in("rsi") rope.as_mut_ptr(), inout("eax") 5 => age, clobber_abi("system"));
            age
        };
        assert_eq!(rope[0xec / 4].to_bits(), age, "kept in the rope");
        ages.push(age - 5);
    }
    assert_eq!(ages.iter().sum::<u32>(), 2, "{ages:?}");
}

fn age_at() -> usize {
    age as *const () as usize
}

#[test]
fn the_rope_step_writes_its_six_rows_or_none() {
    let names = [
        "rope_step",
        "rope_air_drag",
        "rope_wind_push",
        "rope_water_drag",
        "rope_contact_rub",
        "rope_age",
    ];
    let image = FakeImage::new();
    assert_eq!(image.install(&[Fix::RopeStep]), [Fix::RopeStep]);
    assert_eq!(image.changed(), names);
    only_whole(Fix::RopeStep, &names);
}
