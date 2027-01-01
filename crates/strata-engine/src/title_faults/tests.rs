use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

use super::install::{Form, install_these, site};
use super::rain::{Blend, State, Types, wet_base};
use super::sites::SITES;
use super::weather::{Clock, Decision, Look, Pin, Session};
use super::weather_tables::{SEASON_HASHES, STORY, Seasons, scheduled};
use super::*;

mod drops;
mod guards;
mod part_list;
mod patched;
mod ropes;
mod view_edges;
mod water;

struct FakeImage {
    base: usize,
}

impl FakeImage {
    const LEN: usize = 0x0580_0000;

    fn new() -> FakeImage {
        // SAFETY: a fresh read-write allocation.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                Self::LEN,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0);
        for row in SITES {
            let at = base + row.rva;
            // SAFETY: inside the allocation.
            unsafe {
                std::ptr::copy_nonoverlapping(row.bytes.as_ptr(), at as *mut u8, row.bytes.len())
            };
        }
        FakeImage { base }
    }

    fn at(&self, rva: usize, len: usize) -> &[u8] {
        // SAFETY: the committed allocation.
        unsafe { std::slice::from_raw_parts((self.base + rva) as *const u8, len) }
    }

    /// The names of the rows whose bytes are no longer the table's.
    fn changed(&self) -> Vec<&'static str> {
        let rows = SITES.iter();
        rows.filter(|r| self.at(r.rva, r.bytes.len()) != r.bytes)
            .map(|r| r.name)
            .collect()
    }

    /// Other code at the row `name`.
    fn spoil(&self, name: &str) {
        let at = self.base + site(name).unwrap().rva + 1;
        // SAFETY: inside the allocation.
        unsafe { (at as *mut u8).write(0x77) };
    }

    fn install(&self, fixes: &[Fix]) -> Vec<Fix> {
        // SAFETY: a copy of the rows' bytes, which nothing runs.
        unsafe { install_these(self.base, fixes) }
    }
}

impl Drop for FakeImage {
    fn drop(&mut self) {
        // SAFETY: the allocation made in `new`.
        unsafe { VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE) };
    }
}

#[test]
fn every_row_names_what_it_reaches() {
    for site in SITES {
        assert!(!site.fixes.is_empty() && !site.bytes.is_empty());
        if let Form::Patch { to } = site.form {
            assert!(
                to.len() == site.bytes.len() && to != site.bytes,
                "{}",
                site.name
            );
        }
        let (Form::Call { target } | Form::Reaches { target }) = site.form else {
            continue;
        };
        // One of the operand's possible places names the target.
        let named = (1..=site.bytes.len() - 4).any(|at| {
            let operand = i32::from_le_bytes(site.bytes[at..at + 4].try_into().unwrap());
            (site.rva + site.bytes.len()).checked_add_signed(operand as isize) == Some(target)
        });
        assert!(named, "{}", site.name);
    }
}

/// A fix with one row that holds other code writes nothing at all.
fn only_whole(fix: Fix, rows: &[&'static str]) {
    for name in rows {
        let image = FakeImage::new();
        image.spoil(name);
        assert!(image.install(&[fix]).is_empty(), "{name}");
        assert_eq!(image.changed(), [*name], "nothing written");
    }
}

#[test]
fn a_fix_that_does_not_fit_leaves_the_others_alone() {
    let image = FakeImage::new();
    image.spoil("slow_frame_break");
    assert_eq!(
        image.install(&[Fix::SlowFrames, Fix::ProbeGrid, Fix::ScriptTime]),
        [Fix::ProbeGrid]
    );
    assert_eq!(image.changed(), ["slow_frame_break", "probe_grid_limit"]);
}

/// The one test that installs the hooks with resolved addresses (they are set
/// once a process).
#[test]
fn every_fix_on_writes_every_writing_row_and_no_other() {
    let image = FakeImage::new();
    let placed = image.install(&Fix::ALL);
    for fix in Fix::ALL {
        let has_rows = SITES.iter().any(|site| site.fixes.contains(&fix));
        assert_eq!(placed.contains(&fix), has_rows, "{fix:?}");
    }
    let writing: Vec<&str> = SITES
        .iter()
        .filter(|site| site.form.writes())
        .map(|site| site.name)
        .collect();
    assert_eq!(image.changed(), writing);
    let weather = weather::AT.get().unwrap();
    assert_eq!(weather.forced_type - image.base, 0xab4_61cc);
    assert_eq!(weather.lock.take - image.base, 0x4b40);
    let placed = half_placed::AT.get().unwrap();
    assert_eq!(
        (placed.pool - image.base, placed.store - image.base),
        (0xa04_ec10, 0x4ea_3f00)
    );
    assert_eq!(rain::AT.get().unwrap().rain_level - image.base, 0x9e6_ffd0);
}

#[test]
fn a_title_lock_is_held_around_the_whole_call() {
    static DEPTH: AtomicU32 = AtomicU32::new(0);
    extern "system" fn take(_: usize) {
        DEPTH.fetch_add(1, Ordering::Relaxed);
    }
    extern "system" fn give(_: usize) {
        DEPTH.fetch_sub(1, Ordering::Relaxed);
    }
    let lock = title_lock::TitleLock {
        object: 1,
        take: take as *const () as usize,
        give: give as *const () as usize,
    };
    // SAFETY: the two functions above.
    let inside = unsafe { lock.hold(|| DEPTH.load(Ordering::Relaxed)) };
    assert_eq!((inside, DEPTH.load(Ordering::Relaxed)), (1, 0));
}

#[test]
fn the_fog_reads_the_range_of_the_last_prepare() {
    static OBJECT: [AtomicU32; 0x3D6] = [const { AtomicU32::new(0) }; 0x3D6];
    extern "system" fn title_prepare(phase: usize) -> u64 {
        phase as u64 + 1
    }
    let phase = OBJECT.as_ptr() as usize;
    let (top, bottom) = (&OBJECT[0xF50 / 4], &OBJECT[0xF54 / 4]);
    top.store(7, Ordering::Relaxed);
    bottom.store(8, Ordering::Relaxed);
    fog::PREPARE.store(title_prepare as *const () as usize, Ordering::Release);
    assert_eq!(
        fog::prepare(phase),
        phase as u64 + 1,
        "the title's own result"
    );
    // The next tick moves the phase on; the build still reads the copy.
    top.store(70, Ordering::Relaxed);
    bottom.store(80, Ordering::Relaxed);
    let owner = fog::range_owner();
    // SAFETY: the two loads the title makes.
    let read = |at: usize| unsafe { (owner.wrapping_add(at) as *const u32).read() };
    assert_eq!((read(0xF50), read(0xF54)), (7, 8));
}

/// The address a short jump at `at` of `code` (which lies at `rva`) goes to.
fn short_jump(rva: usize, code: &[u8], at: usize) -> usize {
    assert_eq!(code[at], 0xeb);
    (rva + at + 2)
        .checked_add_signed(code[at + 1] as i8 as isize)
        .unwrap()
}

#[test]
fn each_side_of_a_frame_pool_starts_over_with_the_answer() {
    let row = |name: &str| site(name).unwrap();
    let to = |name: &str| match &row(name).form {
        Form::Patch { to } => to.to_vec(),
        _ => panic!("{name} is a patch"),
    };
    for (side, starts_over) in [("top", 0x3_1f02), ("bottom", 0x3_1fd5)] {
        let [index, wait, again] =
            ["index", "wait", "again"].map(|part| format!("{side}_pool_{part}"));
        // The three windows are one run of code.
        assert_eq!(row(&index).rva + row(&index).bytes.len(), row(&wait).rva);
        assert_eq!(row(&wait).rva + row(&wait).bytes.len(), row(&again).rva);
        let kept = to(&index)
            .iter()
            .zip(row(&index).bytes)
            .take_while(|(new, old)| new == old)
            .count();
        assert_eq!(
            kept,
            if side == "top" { 2 } else { 0 },
            "the branch before the top side's stays"
        );
        assert_eq!(
            to(&index)[kept..kept + 3],
            [0x4c, 0x89, 0xe1],
            "mov rcx, r12"
        );
        let code = to(&again);
        assert_eq!(code[..3], [0x49, 0x89, 0xc6], "mov r14, rax");
        assert_eq!(short_jump(row(&again).rva, &code, 3), starts_over);
        assert!(
            code[5..].iter().all(|byte| *byte == 0xcc),
            "nothing runs after the jump"
        );
    }
    // `int3; jmp` of the slow-frame check: the jump stays.
    let code = to("slow_frame_break");
    assert_eq!(
        (code[5], short_jump(row("slow_frame_break").rva, &code, 6)),
        (0x90, 0x227_9d41)
    );
}

/// What the title's functions below were called with, in order.
static CALLS: std::sync::Mutex<Vec<(&str, [usize; 5])>> = std::sync::Mutex::new(Vec::new());

#[test]
fn the_histogram_buffers_are_asked_for_again_before_the_dispatch() {
    use super::exposure::{At, after_writes};
    extern "system" fn dispatch(context: usize, x: u32, y: u32, z: u32) {
        CALLS
            .lock()
            .unwrap()
            .push(("dispatch", [context, x as usize, y as usize, z as usize, 0]));
    }
    extern "system" fn request(
        context: usize,
        now: u8,
        resource: usize,
        range: *const u8,
        state: u16,
    ) {
        // SAFETY: the six bytes the title's function reads.
        let range = unsafe { std::slice::from_raw_parts(range, 6) };
        let range = usize::from_le_bytes([
            range[0], range[1], range[2], range[3], range[4], range[5], 0, 0,
        ]);
        CALLS.lock().unwrap().push((
            "request",
            [context, now as usize, resource, range, state as usize],
        ));
    }
    // A resource with its index at +0x12; a view with its resource at +8 and
    // its range at +0x12.
    let resource = |index: u16| {
        let mut words = [0u16; 16];
        words[0x12 / 2] = index;
        Box::leak(Box::new([words])).as_ptr() as usize
    };
    let view = |resource: usize| {
        let mut words = [0u64; 3];
        words[1] = resource as u64;
        words[2] = 0x0605_0403_0201_0000;
        let view = Box::leak(Box::new(words)).as_ptr() as usize;
        Box::leak(Box::new(view)) as *const usize as usize
    };
    let context = Box::leak(vec![0u8; 0x1_2200].into_boxed_slice()).as_ptr() as usize;
    let followed: &'static u16 = Box::leak(Box::new(9));
    let at = |first: usize, second: usize| At {
        dispatch: dispatch as *const () as usize,
        request: request as *const () as usize,
        views: [view(first), view(second)],
        followed: followed as *const u16 as usize,
    };
    let (one, last) = (resource(1), resource(9));
    // SAFETY: functions of those signatures, memory of our own.
    unsafe { after_writes(&at(one, last), context, 120, 1, 1) };
    let asked = |resource| ("request", [context, 1, resource, 0x0605_0403_0201, 0x105]);
    assert_eq!(
        std::mem::take(&mut *CALLS.lock().unwrap()),
        [
            asked(one),
            asked(last),
            ("dispatch", [context, 120, 1, 1, 0])
        ]
    );
    // SAFETY: inside the context's bytes.
    assert_eq!(unsafe { ((context + 0x1_21a4) as *const u8).read() }, 1);
    // The title asks nothing for a view without a resource, or for one it does not follow.
    for (first, second) in [(0, resource(0)), (resource(10), 0)] {
        // SAFETY: as above.
        unsafe { after_writes(&at(first, second), context, 1, 1, 1) };
        assert_eq!(
            std::mem::take(&mut *CALLS.lock().unwrap()),
            [("dispatch", [context, 1, 1, 1, 0])]
        );
    }
}

#[test]
fn an_allocation_waits_for_its_pool_and_a_full_one_is_named() {
    use super::frame_pool::{Next, POOLS, next};
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;
    let words: [AtomicU64; POOLS] = [const { AtomicU64::new(0) }; POOLS];
    assert_eq!(next(&words, 3, Duration::from_millis(3)), Next::NeverSetUp);
    let set_up = 0x40_0000_u64 << 32;
    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            words[3].store(set_up, Ordering::Release);
        });
        assert_eq!(
            next(&words, 3, Duration::from_secs(20)),
            Next::Retry(set_up)
        );
    });
    // Set up between the title's read and ours: once more, then it is full.
    assert_eq!(next(&words, 3, Duration::ZERO), Next::Retry(set_up));
    words[3].store(set_up | 0x100, Ordering::Release);
    assert_eq!(
        next(&words, 3, Duration::ZERO),
        Next::Retry(set_up | 0x100),
        "the word moved"
    );
    assert_eq!(next(&words, 3, Duration::ZERO), Next::Full(set_up | 0x100));
}

#[test]
fn a_file_in_no_table_has_no_type_and_a_present_one_its_own() {
    let present = [7u8; 16];
    assert_eq!(file_type::or_no_type(present.as_ptr()), present.as_ptr());
    // SAFETY: the byte the title reads of the answer.
    assert_eq!(
        unsafe { file_type::or_no_type(std::ptr::null()).add(0xE).read() },
        0xFF
    );
}

#[test]
fn a_reflection_buffer_two_lists_share_is_freed_once() {
    use super::reflections::clear_shared;
    use std::sync::atomic::AtomicU64;
    let list = |pointers: [u64; 3]| pointers.map(AtomicU64::new);
    let held = |list: &[AtomicU64; 3]| list.each_ref().map(|p| p.load(Ordering::Relaxed));
    // The screen's resolution: all shared.
    let (first, second) = (list([8, 16, 24]), list([8, 16, 24]));
    assert_eq!(clear_shared(&first, &second), 3);
    assert_eq!((held(&first), held(&second)), ([0; 3], [8, 16, 24]));
    // Half of it: buffers of its own stay; an entry never made is nothing.
    let (first, second) = (list([8, 16, 0]), list([32, 40, 0]));
    assert_eq!(clear_shared(&first, &second), 0);
    assert_eq!(held(&first), [8, 16, 0]);
}

// Weather.

const FREE: Look = Look {
    minutes: 100_000,
    active: [0, 1],
    want: None,
    step: 5,
    pin: None,
    scripted: false,
    moving: false,
    overridden: false,
};
const RAIN: Option<Pin> = Some(Pin {
    weather: 20,
    frozen: false,
});

/// Looks every five in-game minutes from `from` until one decides something,
/// for at most `minutes`.
fn wait(
    session: &mut Session,
    look: Look,
    minutes: i64,
    scheduled: bool,
) -> Option<(i64, Decision)> {
    (0..=minutes / 5).map(|n| n * 5).find_map(|after| {
        let decision = session.decide(
            &Look {
                minutes: look.minutes + after,
                ..look
            },
            |_| scheduled,
        );
        (decision != Decision::default()).then_some((after, decision))
    })
}

#[test]
fn a_weather_is_never_let_go_in_a_mission_or_a_transition() {
    for look in [
        Look {
            pin: RAIN,
            scripted: true,
            ..FREE
        },
        Look {
            pin: RAIN,
            moving: true,
            ..FREE
        },
        Look {
            pin: RAIN,
            active: [4, 0],
            ..FREE
        },
    ] {
        assert_eq!(
            wait(&mut Session::new(), look, 3 * 1440, true),
            None,
            "{look:?}"
        );
    }
}

#[test]
fn a_mission_weather_goes_ten_minutes_after_the_mission() {
    // Also a hurricane, which no schedule holds.
    for scheduled in [true, false] {
        let mut session = Session::new();
        assert_eq!(
            wait(
                &mut session,
                Look {
                    pin: RAIN,
                    scripted: true,
                    ..FREE
                },
                60,
                scheduled
            ),
            None
        );
        let after = Look {
            pin: RAIN,
            minutes: FREE.minutes + 65,
            ..FREE
        };
        let (minutes, decision) = wait(&mut session, after, 1440, scheduled).expect("let go");
        assert_eq!(
            (minutes, decision.release),
            (10, Some("its mission is over"))
        );
    }
}

#[test]
fn a_weather_set_after_the_mission_is_not_the_missions() {
    let mut session = Session::new();
    session.decide(
        &Look {
            scripted: true,
            ..FREE
        },
        |_| true,
    );
    session.decide(
        &Look {
            minutes: FREE.minutes + 5,
            ..FREE
        },
        |_| true,
    );
    let later = Look {
        pin: RAIN,
        minutes: FREE.minutes + 10,
        ..FREE
    };
    assert_eq!(wait(&mut session, later, 1435, true), None);
}

#[test]
fn in_free_roam_a_scheduled_weather_goes_after_a_day_and_a_hurricane_stays() {
    let look = Look { pin: RAIN, ..FREE };
    let (minutes, decision) = wait(&mut Session::new(), look, 2000, true).expect("let go");
    assert_eq!(
        (minutes, decision.release),
        (1440, Some("held for a whole in-game day"))
    );
    assert_eq!(wait(&mut Session::new(), look, 5000, false), None);
    let frozen = Look {
        pin: Some(Pin {
            weather: -1,
            frozen: true,
        }),
        ..FREE
    };
    assert_eq!(
        wait(&mut Session::new(), frozen, 2000, false).map(|(minutes, _)| minutes),
        Some(1440)
    );
}

#[test]
fn a_season_is_asked_once_and_waits_for_the_weather_to_be_free() {
    let spring = Look {
        want: Some([1, 0]),
        step: 3,
        ..FREE
    };
    for busy in [
        Look {
            scripted: true,
            ..spring
        },
        Look {
            moving: true,
            ..spring
        },
        Look {
            pin: RAIN,
            ..spring
        },
        Look {
            overridden: true,
            ..spring
        },
    ] {
        let mut session = Session::new();
        assert_eq!(session.decide(&busy, |_| true).season, None, "{busy:?}");
        assert_eq!(
            session
                .decide(
                    &Look {
                        minutes: busy.minutes + 1,
                        ..spring
                    },
                    |_| true
                )
                .season,
            Some([1, 0])
        );
    }
    let mut session = Session::new();
    assert_eq!(session.decide(&spring, |_| true).season, Some([1, 0]));
    session.settled(Some([1, 0]));
    let there = Look {
        active: [1, 0],
        want: None,
        minutes: spring.minutes + 1,
        ..spring
    };
    assert_eq!(session.decide(&there, |_| true).season, None);
}

#[test]
fn a_season_a_script_picks_is_left_until_a_load_or_a_chapter() {
    let mut session = Session::new();
    let look = Look {
        active: [1, 0],
        step: 3,
        ..FREE
    };
    session.decide(&look, |_| true);
    // The script takes it back to winter; the story's is ahead again.
    let picked = Look {
        active: [0, 0],
        want: Some([1, 0]),
        minutes: look.minutes + 1,
        ..look
    };
    assert_eq!(session.decide(&picked, |_| true).season, None);
    assert_eq!(
        session
            .decide(
                &Look {
                    minutes: picked.minutes + 10,
                    ..picked
                },
                |_| true
            )
            .season,
        None
    );
    let loaded = Look {
        minutes: picked.minutes - 500,
        ..picked
    };
    assert_eq!(session.decide(&loaded, |_| true).season, Some([1, 0]));
    session.settled(None);
    let chapter = Look {
        minutes: loaded.minutes + 1,
        step: 2,
        want: Some([1, 1]),
        ..loaded
    };
    assert_eq!(session.decide(&chapter, |_| true).season, Some([1, 1]));
}

#[test]
fn a_clock_that_is_not_set_has_no_minutes() {
    assert_eq!(Clock([0; 8]).minutes(), None);
    let at = |day, month, hour| {
        Clock([0, day, month, 2026, hour, 0, 0, 0])
            .minutes()
            .unwrap()
    };
    assert_eq!(at(2, 0, 1) - at(1, 0, 23), 120);
    assert!(at(1, 1, 0) > at(31, 0, 23));
    assert_eq!(Clock([0, 1, 12, 2026, 0, 0, 0, 0]).minutes(), None);
}

/// Four seasons of two cycles; only winter's first cycle has a day, whose
/// pattern lists types 3 and 21.
struct Sets {
    sets: Vec<u64>,
    patterns: Vec<u64>,
    _cycles: Vec<Vec<u64>>,
    _lists: Vec<Vec<u32>>,
}

fn sets() -> Sets {
    let lists = vec![vec![1u32], vec![3u32], vec![21u32]];
    let mut patterns = vec![0u64; 20];
    for (at, list) in [(12, 1), (14, 2)] {
        patterns[at] = lists[list].as_ptr() as u64;
        patterns[at + 1] = 1;
    }
    let known = [
        [0x1111, STORY[4].cycle],
        [STORY[3].cycle, STORY[2].cycle],
        [STORY[1].cycle, 0x2222],
        [STORY[0].cycle, 0x3333],
    ];
    let mut cycles = Vec::new();
    let mut sets = Vec::new();
    for (season, hashes) in known.iter().enumerate() {
        let mut block = vec![0u64; 10];
        block[0] = u64::from(hashes[0]);
        block[5] = u64::from(hashes[1]);
        if season == 0 {
            block[1] = lists[0].as_ptr() as u64;
            block[2] = 1;
        }
        sets.extend([u64::from(SEASON_HASHES[season]), block.as_ptr() as u64, 2]);
        cycles.push(block);
    }
    Sets {
        sets,
        patterns,
        _cycles: cycles,
        _lists: lists,
    }
}

#[test]
fn the_storys_season_is_found_and_only_ever_forward() {
    let sets = sets();
    // SAFETY: the tables above.
    let seasons = unsafe { Seasons::read(sets.sets.as_ptr() as usize, 4) }
        .unwrap()
        .expect("loaded");
    assert_eq!(seasons.ahead(0, [0, 0]), Ok(Some([3, 0])));
    assert_eq!(seasons.ahead(2, [1, 0]), Ok(Some([1, 1])));
    assert_eq!(seasons.ahead(2, [1, 1]), Ok(None), "there already");
    assert_eq!(seasons.ahead(4, [2, 0]), Ok(None), "never back");
    assert_eq!(seasons.ahead(5, [0, 0]), Ok(None), "no chapter yet");
    assert_eq!(seasons.ahead(0, [4, 0]), Ok(None), "the story's own set");
    // SAFETY: refused before the table is read, or read as it is.
    unsafe {
        assert_eq!(Seasons::read(0, 0), Ok(None));
        assert!(Seasons::read(sets.sets.as_ptr() as usize, 5).is_err());
    }
    let mut other = self::sets();
    other.sets[0] = 0x1234;
    // SAFETY: the tables above.
    assert!(unsafe { Seasons::read(other.sets.as_ptr() as usize, 4) }.is_err());
}

#[test]
fn a_weather_no_pattern_lists_is_not_scheduled() {
    let sets = sets();
    let (at, patterns) = (sets.sets.as_ptr() as usize, sets.patterns.as_ptr() as usize);
    // SAFETY: the tables above; the pattern named is the second of two.
    unsafe {
        assert!(scheduled(3, at, patterns, 2) && scheduled(21, at, patterns, 2));
        assert!(!scheduled(11, at, patterns, 2));
        assert!(
            !scheduled(3, at, patterns, 1),
            "a pattern past the table is not read"
        );
        assert!(!scheduled(3, at, 0, 2));
    }
}

// Rain.

/// Twenty types: the base ones wet where the title's are, 17 a dry "rain", 18
/// a wet one, 19 clear.
struct Sky {
    types: Vec<u64>,
    presets: Vec<[f32; 8]>,
    _kinds: Vec<u32>,
    level: u32,
    state: State,
}

const DRY_RAIN: usize = 17;
const WET: usize = 18;
const CLEAR: usize = 19;

impl Sky {
    fn new() -> Sky {
        let mut presets = vec![[0.0f32; 8]; 20];
        for (index, rain) in [
            (7, 0.2),
            (8, 0.5),
            (10, 1.0),
            (11, 1.0),
            (12, 0.4),
            (WET, 0.8),
        ] {
            presets[index][6] = rain;
        }
        let kinds = vec![0x54A6_9840, 0x54A6_9840, 0x614A_1F91];
        let mut types = vec![0u64; 20 * 7];
        for index in 0..20 {
            types[index * 7 + 5] = presets[index].as_ptr() as u64;
            if index >= DRY_RAIN {
                types[index * 7 + 6] = &raw const kinds[index - DRY_RAIN] as u64;
            }
        }
        Sky {
            types,
            presets,
            _kinds: kinds,
            level: (-1.0f32).to_bits(),
            state: State::new(),
        }
    }

    fn update(&mut self, blend: Option<(usize, i32, f32)>) -> bool {
        let types = Types::new(self.types.as_ptr() as usize, 20);
        let blend = blend.map(|(prev, next, interp)| Blend {
            prev: prev as i32,
            next,
            interp,
        });
        // SAFETY: the tables above.
        unsafe { self.state.update(types, blend, &raw mut self.level) }
    }

    /// Which type's preset a record holds.
    fn preset(&self, index: usize) -> usize {
        let held = self.types[index * 7 + 5];
        self.presets
            .iter()
            .position(|preset| preset.as_ptr() as u64 == held)
            .unwrap()
    }

    fn level(&self) -> f32 {
        f32::from_bits(self.level)
    }
}

#[test]
fn a_dry_rain_borrows_the_wet_preset_and_gives_it_back() {
    let mut sky = Sky::new();
    for _ in 0..3 {
        assert!(sky.update(Some((DRY_RAIN, -1, 0.0))));
        assert_eq!((sky.preset(DRY_RAIN), sky.level()), (8, 0.5));
    }
    // A mission starts.
    assert!(!sky.update(None));
    assert_eq!((sky.preset(DRY_RAIN), sky.level()), (DRY_RAIN, -1.0));
}

#[test]
fn the_rain_follows_the_blend_and_a_clear_sky_stays_dry() {
    let mut sky = Sky::new();
    assert!(sky.update(Some((CLEAR, DRY_RAIN as i32, 0.5))));
    assert_eq!(
        (sky.preset(DRY_RAIN), sky.preset(CLEAR), sky.level()),
        (8, CLEAR, 0.25)
    );
    assert!(!sky.update(Some((CLEAR, -1, 0.0))));
    assert_eq!((sky.preset(DRY_RAIN), sky.level()), (DRY_RAIN, -1.0));
    // One that rains by itself keeps its own preset.
    assert!(sky.update(Some((WET, -1, f32::NAN))));
    assert_eq!((sky.preset(WET), sky.level()), (WET, 0.8));
}

#[test]
fn a_rain_level_a_script_set_is_left_alone() {
    let mut sky = Sky::new();
    sky.level = 0.1f32.to_bits();
    assert!(!sky.update(Some((DRY_RAIN, -1, 0.0))));
    assert_eq!(sky.level(), 0.1);
    let mut sky = Sky::new();
    assert!(sky.update(Some((DRY_RAIN, -1, 0.0))));
    sky.level = 0.9f32.to_bits();
    sky.update(None);
    assert_eq!(sky.level(), 0.9, "taken over by the title: not put back");
}

#[test]
fn a_record_the_title_replaced_is_not_given_the_old_preset() {
    let mut sky = Sky::new();
    sky.update(Some((DRY_RAIN, -1, 0.0)));
    sky.types[DRY_RAIN * 7 + 5] = sky.presets[CLEAR].as_ptr() as u64;
    sky.update(None);
    assert_eq!(sky.preset(DRY_RAIN), CLEAR);
}

#[test]
fn a_table_being_built_is_not_touched_and_every_wet_kind_has_a_base() {
    assert!(
        Types::new(0, 20).is_none()
            && Types::new(0x1000, 17).is_none()
            && Types::new(0x1001, 20).is_none()
    );
    let mut sky = Sky::new();
    sky.update(Some((DRY_RAIN, -1, 0.0)));
    // SAFETY: no table is given.
    let driven = unsafe { sky.state.update(None, None, &raw mut sky.level) };
    assert_eq!(
        (driven, sky.preset(DRY_RAIN), sky.level()),
        (false, 8, -1.0)
    );
    sky.update(None);
    assert_eq!(
        sky.preset(DRY_RAIN),
        DRY_RAIN,
        "given back once the table is there"
    );
    assert_eq!(wet_base(0x320D_0951), Some(11));
    assert_eq!(wet_base(0x614A_1F91), None);
}
