//! The drops of rain on what is wet: how long one is there at any frame rate,
//! and what the title's constants become.

use std::sync::Mutex;

use super::super::drop_fade::{At, Clock, FAST, From, LEN, SLOW, copy_in};
use super::*;

/// The seconds until a full drop of the texture is gone, where it keeps `share`
/// of itself in a frame of the title's and frames last `times`, in turns.
fn lasts(share: f32, times: &[f32]) -> f32 {
    let mut clock = Clock::new();
    let (mut there, mut passed) = (255.0f32, 0.0);
    for time in times.iter().cycle() {
        passed += time;
        if clock.ends(*time) {
            // The program's fade, rounded to the texture's steps.
            there = (there * share).min(there - 1.0).round().max(0.0);
        }
        if there == 0.0 {
            break;
        }
    }
    passed
}

#[test]
fn a_drop_is_there_as_long_at_any_frame_rate() {
    for share in [0.8f32, 0.97] {
        let title = lasts(share, &[1.0 / 30.0]);
        for rate in [
            31.0f32, 40.0, 45.0, 60.0, 61.0, 90.0, 120.0, 144.0, 240.0, 1000.0,
        ] {
            let ours = lasts(share, &[1.0 / rate]);
            assert!(
                (ours - title).abs() < 0.035,
                "{share} at {rate}: {ours} s for {title}"
            );
        }
        let uneven = lasts(share, &[0.007, 0.021, 0.0166, 0.004, 0.03]);
        assert!(
            (uneven - title).abs() < 0.05,
            "{share}: {uneven} s for {title}"
        );
    }
}

#[test]
fn from_30_frames_a_second_down_each_frame_has_the_title_s_fade() {
    // Limited to 30, no two frames are quite as long.
    for times in [
        &[1.0 / 30.0][..],
        &[0.0325, 0.0342],
        &[0.0333, 0.0333, 0.0334],
        &[0.05],
        &[0.5, 0.034, 0.0333],
    ] {
        let mut clock = Clock::new();
        assert!(
            times
                .iter()
                .cycle()
                .take(3000)
                .all(|&time| clock.ends(time)),
            "{times:?}"
        );
    }
    // A long one leaves less than one to those behind it; paused, nothing fades.
    let mut clock = Clock::new();
    let ended =
        [2.0, 0.0, 0.0, 1.0 / 120.0, 1.0 / 120.0, 1.0 / 120.0, 0.0].map(|time| clock.ends(time));
    assert_eq!(ended, [true, false, false, true, false, false, false]);
}

#[repr(C)]
struct Given {
    kind: u32,
    data: *mut u8,
    len: usize,
}

/// Stands in for the title's copy: the constants to where `to` says.
extern "system" fn title_copy(context: usize, to: usize, from: *const Given) {
    assert_eq!(context, 0x1234);
    // SAFETY: both are the test's.
    unsafe { std::ptr::copy_nonoverlapping((*from).data, to as *mut u8, (*from).len) };
}

#[test]
fn between_two_thirtieths_the_two_shares_are_one_and_nothing_else_changes() {
    let time = 1.0f32 / 120.0;
    let at = At {
        copy: title_copy as *const () as usize,
        time: &raw const time as usize,
    };
    let clock = Mutex::new(Clock::new());
    let title: Vec<u8> = (0..LEN).map(|n| n as u8).collect();
    let mut held = title.clone();
    for field in [SLOW, FAST] {
        held[field..field + 4].copy_from_slice(&1.0f32.to_le_bytes());
    }
    for frame in 0..12 {
        let (mut block, mut to) = (title.clone(), vec![0u8; LEN]);
        let from = Given {
            kind: 1,
            data: block.as_mut_ptr(),
            len: LEN,
        };
        // SAFETY: the test's own block, function and timer.
        unsafe {
            copy_in(
                &at,
                &clock,
                0x1234,
                to.as_mut_ptr() as usize,
                (&raw const from).cast::<From>(),
            )
        };
        assert_eq!(
            to,
            if frame % 4 == 1 {
                &title[..]
            } else {
                &held[..]
            },
            "frame {frame}"
        );
    }
}

#[test]
fn the_drop_fade_writes_its_row_or_nothing() {
    only_whole(Fix::DropFade, &["drop_constants", "frame_seconds"]);
}
