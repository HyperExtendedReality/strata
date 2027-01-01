//! The step of the shallow water: how many passes and how long, and the
//! constants each reader of the step gets.

use std::cell::{Cell, RefCell};

use super::super::water_step::{
    At, Block, CURRENT, DRAG, LEN, Plan, SET, SHARE, TITLE_STEP, Water, before_in, constants_in,
    passes_in, step_falls,
};
use super::*;

const STEP: usize = 0x20;

fn waters() -> impl Iterator<Item = Water> {
    let cells = [0.1f32, 0.25, 0.5, 1.0, 2.0];
    let levels = [0.5f32, 2.0, 17.5, 60.0];
    cells.into_iter().flat_map(move |cell| {
        levels
            .into_iter()
            .flat_map(move |level| (1..=3).map(move |most| Water { cell, level, most }))
    })
}

/// How far the simulation goes in a frame whose waves allow `limit` seconds.
fn gone(water: Water, time: f32, limit: f32) -> f32 {
    let (passes, share) = match water.plan(time) {
        None => (water.passes(TITLE_STEP), 1.0),
        Some(plan) => (plan.passes, plan.share),
    };
    passes as f32 * share * 0.8 * TITLE_STEP.min(limit)
}

#[test]
fn the_water_goes_as_far_in_a_second_at_any_frame_rate() {
    for water in waters() {
        for limit in [0.002f32, 0.012, 0.02, 0.05] {
            let title = gone(water, TITLE_STEP, limit) * 30.0;
            for per_second in [31u16, 40, 45, 60, 61, 90, 120, 144, 240, 1000] {
                let rate = f32::from(per_second);
                let ours = gone(water, 1.0 / rate, limit) * rate;
                assert!(
                    (ours / title - 1.0).abs() < 0.021,
                    "{water:?} at {per_second}, limit {limit}: {ours} for {title}"
                );
            }
        }
    }
}

#[test]
fn no_pass_is_longer_than_the_title_s_and_there_are_no_more_of_them() {
    for water in waters() {
        let title = water.passes(TITLE_STEP);
        for part in 1..200u16 {
            let time = TITLE_STEP * f32::from(part) / 200.0;
            let plan = water.plan(time).expect("a short frame");
            assert!(
                plan.share > 0.0 && plan.share <= 1.0 && plan.thirtieths < 1.0,
                "{plan:?}"
            );
            assert!((1..=title).contains(&plan.passes), "{plan:?}");
            // The title counts what the plan asks for.
            assert_eq!(
                water.passes(water.step_for(plan.passes)),
                plan.passes,
                "{water:?}"
            );
        }
    }
    // A limited rate that is not quite even costs no pass more.
    let water = Water {
        cell: 0.5,
        level: 17.5,
        most: 3,
    };
    assert_eq!(water.passes(TITLE_STEP), 2);
    for time in [0.0166, 1.0 / 60.0, 0.0168] {
        assert_eq!(water.plan(time).unwrap().passes, 1, "{time}");
    }
}

#[test]
fn from_thirty_frames_down_the_work_is_the_title_s() {
    let water = Water {
        cell: 0.5,
        level: 17.5,
        most: 3,
    };
    for time in [
        TITLE_STEP,
        1.0 / 29.0,
        1.0 / 15.0,
        3.0,
        f32::INFINITY,
        f32::NAN,
    ] {
        assert_eq!(water.plan(time), None, "{time}");
    }
}

#[test]
fn a_frame_without_time_is_the_shortest_there_is() {
    let water = Water {
        cell: 0.5,
        level: 17.5,
        most: 3,
    };
    let least = water.plan(1.0 / 3000.0);
    assert!(least.unwrap().share > 0.0);
    assert_eq!(water.plan(0.0), least);
    assert_eq!(water.plan(-1.0), least);
    // As the title counts with numbers that have no place, or no limit yet.
    assert_eq!(Water { cell: 0.0, ..water }.passes(TITLE_STEP), 1);
    assert_eq!(Water { most: -1, ..water }.passes(TITLE_STEP), 1);
}

thread_local! {
    /// What the recorder below got: the slot and the block.
    static SETS: RefCell<Vec<(u32, Block)>> = const { RefCell::new(Vec::new()) };
    /// The passes the title counted.
    static COUNTED: Cell<i32> = const { Cell::new(0) };
}

#[repr(C)]
struct Recorder {
    table: *const [usize; SET + 1],
}

extern "system" fn recorded(_: usize, slot: u32, block: *const Block, len: u32) {
    assert_eq!(len as usize, LEN);
    // SAFETY: a block of that length.
    SETS.with_borrow_mut(|sets| sets.push((slot, unsafe { block.read_unaligned() })));
}

/// Builds a block as the title does: the numbers the fix looks at, the reset
/// flag, and a count in every other byte.
extern "system" fn build(water: usize, recorder: usize, reset: u32, step: f32) {
    assert_ne!(water, 0);
    let mut block = [0u8; LEN];
    for (value, byte) in (0..).zip(&mut block) {
        *byte = value;
    }
    for (at, value) in [(STEP, step), (SHARE, 0.8), (CURRENT, 17.5), (DRAG, 0.004)] {
        block[at..at + 4].copy_from_slice(&f32::to_le_bytes(value));
    }
    block[0x5C] = reset as u8;
    // SAFETY: the recorder of the caller, by its own table.
    unsafe {
        let table = (*(recorder as *const Recorder)).table;
        let set: extern "system" fn(usize, u32, *const u8, u32) =
            std::mem::transmute((*table)[SET]);
        set(recorder, 9, block.as_ptr(), LEN as u32);
    }
}

extern "system" fn nothing(_: usize, _: usize) {}

/// The title's passes, as far as they matter here: the last work before the
/// first of them is a call of its own, and the step stays as it was given.
extern "system" fn run(water: usize, _: usize, _: u32, step: *const f32) {
    // SAFETY: the memory and the step of `blocks`.
    let (water, step) = unsafe {
        (
            std::slice::from_raw_parts(water as *const f32, 7),
            step.read(),
        )
    };
    let water = Water {
        cell: water[2].min(water[3]),
        level: water[6],
        most: 3,
    };
    COUNTED.set(water.passes(step));
}

fn number(block: &Block, at: usize) -> f32 {
    f32::from_le_bytes(block.0[at..at + 4].try_into().unwrap())
}

/// The blocks a frame of `time` seconds sets, the title's own first.
fn blocks(time: f32) -> Vec<(u32, Block)> {
    let mut water = vec![0u32; 0x2_D2CC / 4];
    // As the title's clock is after a frame that brought no step.
    water[0x2_D2C8 / 4] = (time + 0.001).to_bits();
    (water[2], water[3], water[6]) = (0.5f32.to_bits(), 0.75f32.to_bits(), 17.5f32.to_bits());
    water[0x2_D1C0 / 4] = 1;
    let most = 3i32;
    let table = {
        let mut table = [0usize; SET + 1];
        table[SET] = recorded as *const () as usize;
        table
    };
    let recorder = Recorder {
        table: &raw const table,
    };
    let at = At {
        constants: build as *const () as usize,
        passes: run as *const () as usize,
        before: nothing as *const () as usize,
        most: &raw const most as usize,
        time: &raw const time as usize,
    };
    SETS.with_borrow_mut(Vec::clear);
    let (water, recorder) = (water.as_ptr() as usize, &raw const recorder as usize);
    let mut step = TITLE_STEP;
    // SAFETY: as much memory as the title's water, and the functions above.
    unsafe {
        constants_in(&at, water, recorder, 1, step);
        passes_in(&at, water, recorder, 1, &raw mut step);
        before_in(&at, water, recorder);
    }
    SETS.with_borrow(Clone::clone)
}

#[test]
fn each_reader_of_the_step_gets_its_own_constants() {
    let [(_, title)] = blocks(TITLE_STEP)[..] else {
        panic!("at 30 the title's one block")
    };
    assert_eq!(
        (number(&title, STEP).to_bits(), COUNTED.get()),
        (TITLE_STEP.to_bits(), 2)
    );

    let time = 1.0 / 120.0;
    let Plan {
        thirtieths,
        passes,
        share,
    } = Water {
        cell: 0.5,
        level: 17.5,
        most: 3,
    }
    .plan(time)
    .unwrap();
    assert_eq!(
        (passes, thirtieths, share),
        (1, 0.25, 0.5),
        "a quarter of two passes"
    );
    let [(_, trail), (first_slot, first), (second_slot, second)] = blocks(time)[..] else {
        panic!("the title's and two")
    };
    assert_eq!((first_slot, second_slot, COUNTED.get()), (9, 9, passes));
    let four = |block: &Block| [STEP, SHARE, CURRENT, DRAG].map(|at| number(block, at));
    assert_eq!(four(&first), [time, 0.8, 70.0, 0.004]);
    assert_eq!(four(&second), [TITLE_STEP, 0.4, 17.5, 0.002]);
    assert_eq!(
        four(&trail),
        [0.0, 0.8, 17.5, 0.004],
        "no step of the trail in this frame"
    );
    for block in [&trail, &first, &second] {
        for (at, byte) in title.0.iter().enumerate() {
            let ours = [STEP, SHARE, CURRENT, DRAG]
                .iter()
                .any(|start| (*start..start + 4).contains(&at));
            assert!(ours || block.0[at] == *byte, "byte {at:#x} is the title's");
        }
    }
}

/// Seconds until a trail at its full strength is gone, in frames as long as
/// `frames` gives, one after the other.
fn trail_lasts(frames: &[f32]) -> f32 {
    let (mut left, mut clock, mut passed) = (255i32, 0.01f32, 0.0);
    for time in frames.iter().cycle() {
        // The title's clock of a water.
        clock += time.min(TITLE_STEP);
        while clock >= TITLE_STEP {
            clock -= TITLE_STEP;
        }
        let step = if step_falls(*time, clock) {
            TITLE_STEP
        } else {
            0.0
        };
        // What the program writes, rounded to 8 bits.
        let stored = ((left as f32 / 255.0 - 0.1 * step).max(0.0) * 255.0 + 0.5) as i32;
        assert_eq!(left - stored, i32::from(step > 0.0), "a whole step or none");
        left = stored;
        passed += time;
        if left == 0 {
            break;
        }
    }
    passed
}

#[test]
fn the_trail_of_foam_lasts_as_long_at_any_frame_rate() {
    for rate in [
        30.0f32, 31.0, 45.0, 60.0, 61.0, 90.0, 120.0, 144.0, 240.0, 1000.0,
    ] {
        let lasts = trail_lasts(&[1.0 / rate]);
        assert!((lasts - 8.5).abs() < 0.05, "{lasts} s at {rate}");
    }
    let lasts = trail_lasts(&[0.007, 0.021, 0.0166, 0.004, 0.03]);
    assert!((lasts - 8.5).abs() < 0.05, "{lasts} s in uneven frames");
    // Longer frames, and a time that is none: one step in each, as the title.
    assert!((trail_lasts(&[0.05]) - 0.05 * 255.0).abs() < 0.05);
    assert!(step_falls(f32::NAN, 0.02) && step_falls(TITLE_STEP, 0.0333));
}

#[test]
fn the_water_step_writes_its_three_rows_or_none() {
    only_whole(
        Fix::WaterStep,
        &[
            "water_constants",
            "water_passes",
            "water_before",
            "water_most_passes",
            "frame_seconds",
        ],
    );
}
