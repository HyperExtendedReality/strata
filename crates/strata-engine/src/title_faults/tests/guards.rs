//! The fixes that keep the title inside its own arrays and pointers.

use super::super::*;
use std::sync::atomic::AtomicU32;

#[test]
fn a_list_of_detail_points_fits_its_reader() {
    use super::super::detail::{COUNT, POINT, POINTS, ROOM, cut, most};
    // The object and every point, a distance for each camera: at least two.
    for cameras in 0..=6 {
        let each = (cameras + 1).max(2);
        assert!(
            (most(cameras) + 1) * each <= ROOM && (most(cameras) + 2) * each > ROOM,
            "{cameras}"
        );
    }
    assert_eq!((most(0), most(6), most(u32::MAX)), (127, 35, 0));
    for count in [0, 1, 34, 35, 36, 300] {
        let mut points: Vec<[u32; POINT / 4]> = (0..count).map(|n| [n; POINT / 4]).collect();
        let mut object = [0u64; (POINTS + 8) / 8];
        let at = object.as_mut_ptr() as usize;
        // SAFETY: an object and a list of our own.
        let left = unsafe {
            ((at + COUNT) as *mut u32).write(count);
            ((at + POINTS) as *mut usize).write(points.as_mut_ptr() as usize);
            assert_eq!(cut(at, 35), count > 35, "{count}");
            read::<u32>(at + COUNT)
        };
        assert_eq!(left, count.min(35));
        // The newest stay, in their order.
        let kept: Vec<u32> = points[..left as usize]
            .iter()
            .map(|point| point[7])
            .collect();
        assert_eq!(kept, (count - left..count).collect::<Vec<_>>());
    }
}

static CLOSED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[test]
fn only_a_bone_that_is_there_is_asked_for() {
    use super::super::broken_halves::*;
    let piece = |bones: u16| {
        let mut words = [0u16; BONES / 2 + 1];
        words[BONES / 2] = bones;
        words
    };
    let (first, second) = (piece(3), piece(2));
    let mut words = [0usize; 6];
    let skeleton = words.as_mut_ptr() as usize;
    // SAFETY: a skeleton of our own: two pieces, and an address left behind
    // them that leads nowhere.
    let has = |number: i32| unsafe { has(skeleton, number) };
    // SAFETY: as above.
    unsafe {
        ((skeleton + PIECES) as *mut i32).write(2);
        for (n, piece) in [first.as_ptr() as usize, second.as_ptr() as usize, 8]
            .into_iter()
            .enumerate()
        {
            ((skeleton + FIRST + 8 * n) as *mut usize).write(piece);
        }
    }
    assert!((0..5).all(has));
    assert!(![5, 6, i32::MAX, -1].into_iter().any(has));
    // SAFETY: as above, now without a piece.
    unsafe { ((skeleton + PIECES) as *mut i32).write(0) };
    assert!(!has(0));
    // SAFETY: null is answered without a look.
    assert!(!unsafe { super::super::broken_halves::has(0, 0) });
}

#[test]
fn a_part_is_asked_for_once_and_none_leaves_the_hit_out() {
    use super::super::missing_part::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    static ASKED: AtomicU32 = AtomicU32::new(0);
    const THERE: u32 = 1;
    const MADE: u32 = 2;
    const REFUSED: u32 = 3;
    extern "system" fn part(id: u32) -> usize {
        usize::from(id == THERE || (id == MADE && ASKED.load(Ordering::Relaxed) != 0))
    }
    #[allow(clippy::too_many_arguments)]
    extern "system" fn request(
        maker: usize,
        _: usize,
        kind: u32,
        part: u32,
        a: u8,
        b: u8,
        c: u8,
        d: u8,
        e: u32,
    ) {
        assert_eq!(
            (maker, kind, part, [a, b, c, d], e),
            (0x77, 0xFFFE, 21, [1; 4], 5)
        );
        ASKED.fetch_add(1, Ordering::Relaxed);
    }
    let maker = 0x77usize;
    let at = At {
        part: part as *const () as usize,
        request: request as *const () as usize,
        maker: &raw const maker as usize,
    };
    for (id, there, asked) in [(THERE, true, 0), (MADE, true, 1), (REFUSED, false, 1)] {
        ASKED.store(0, Ordering::Relaxed);
        let mut object = [0u32; KIND / 4 + 1];
        object[ID / 4] = id;
        object[KIND / 4] = 0xFFFE;
        // SAFETY: an object of our own, functions of those signatures.
        assert_eq!(unsafe { has_part(&at, object.as_ptr() as usize) }, there);
        assert_eq!(ASKED.load(Ordering::Relaxed), asked);
    }
}

#[test]
fn a_pass_is_made_again_only_from_what_is_there() {
    let (none, some) = (0usize, 0x10usize);
    let at = |pointer: &usize| pointer as *const usize as usize;
    for (target, effect, both) in [
        (&none, &none, false),
        (&some, &none, false),
        (&none, &some, false),
        (&some, &some, true),
    ] {
        // SAFETY: two pointers of our own.
        assert_eq!(
            unsafe { reset_pass::both_there([at(target), at(effect)]) },
            both
        );
    }
}

#[test]
fn the_last_collection_repeats_until_none_is_left() {
    use super::super::script_end::{MOST, until_none};
    for left in [0, 1, 5] {
        let mut objects = left;
        let ran = until_none(|| {
            let any = objects != 0;
            objects -= u32::from(any);
            any
        });
        assert_eq!((ran, objects), (left + 1, 0));
    }
    let mut ran = 0;
    let told = until_none(|| {
        ran += 1;
        true
    });
    assert_eq!((told, ran), (MOST, MOST), "objects that never end");
}

#[test]
fn an_entry_already_taken_out_walks_nothing() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    };
    // SAFETY: a page of our own, given back below.
    let page = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            0x1000,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_EXECUTE_READWRITE,
        )
    } as usize;
    assert_ne!(page, 0);
    // As the title goes on: `je` past the walk, which answers the count here.
    let walk = [0x74, 0x04, 0x44, 0x89, 0xC0, 0xC3, 0xB8, 0, 1, 0, 0, 0xC3];
    let leave = [0xB8, 0, 2, 0, 0, 0xC3];
    for count_at in [0x24u8, 0x54] {
        let stub = unsubscribe::stub(count_at, page + 0x100, page + 0x200);
        let run = |entry_names: usize, count: u32| {
            let mut registry = [0u32; 0x20];
            registry[usize::from(count_at) / 4] = count;
            let entry = [
                0,
                if entry_names == 1 {
                    registry.as_ptr() as usize
                } else {
                    entry_names
                },
            ];
            // SAFETY: the three pieces fit the page; the code reads the two
            // arguments and changes registers a function may.
            unsafe {
                for (at, code) in [(0, &stub[..]), (0x100, &walk), (0x200, &leave)] {
                    std::ptr::copy_nonoverlapping(
                        code.as_ptr(),
                        (page + at) as *mut u8,
                        code.len(),
                    );
                }
                let run: extern "system" fn(*const u32, *const usize) -> u32 =
                    std::mem::transmute(page);
                run(registry.as_ptr(), entry.as_ptr())
            }
        };
        assert_eq!(run(1, 3), 3, "still in the registry: the title's walk");
        assert_eq!(run(1, 0), 0x100, "its flags are the title's");
        assert_eq!(run(0, 3), 0x200, "the registry has let it go");
        assert_eq!(run(0x1000, 3), 0x200, "it names another");
    }
    // SAFETY: the page made above.
    unsafe { VirtualFree(page as *mut std::ffi::c_void, 0, MEM_RELEASE) };
}

#[test]
fn a_request_whose_event_has_gone_is_looked_at_again() {
    use super::patched::Page;
    // `(request)` in `rdi`, `r12` kept: on, `rax` and `r12` as the title goes
    // on with them, here one number; again, 7.
    let enter = [0x57, 0x41, 0x54, 0x48, 0x89, 0xCF, 0xE9, 0xF5, 0, 0, 0]; // push rdi, r12; mov rdi, rcx; jmp 100h
    let on = [0x4C, 0x01, 0xE0, 0x41, 0x5C, 0x5F, 0xC3]; // add rax, r12; pop r12, rdi; ret
    let again = [0xB8, 7, 0, 0, 0, 0x41, 0x5C, 0x5F, 0xC3]; // mov eax, 7; pop r12, rdi; ret
    let page = Page::new(&[(0, &enter), (0x200, &on), (0x300, &again)]);
    let stub = empty_request::stub(page.0 + 0x200, page.0 + 0x300);
    assert_eq!(stub.len(), 48);
    let run = |event: u64| {
        let request = [0, 0, event];
        // SAFETY: the page's own code, which reads the request's event only.
        unsafe {
            std::ptr::copy_nonoverlapping(stub.as_ptr(), (page.0 + 0x100) as *mut u8, stub.len());
            std::mem::transmute::<usize, extern "system" fn(*const u64) -> u64>(page.0)(
                request.as_ptr(),
            )
        }
    };
    assert_eq!(run(0x1234), 0xFFFF_FFFF_0000_1234);
    assert_eq!(run(0), 7);
}

#[test]
fn an_object_without_a_model_is_not_known_to_the_loader() {
    use super::super::model_key::{known, names_a_model};
    // The upper four bits are not the model's.
    assert!(!names_a_model(0x0FFF_FFFF) && !names_a_model(u32::MAX) && !names_a_model(0x4FFF_FFFF));
    assert!(
        names_a_model(0)
            && names_a_model(1)
            && names_a_model(0xFFFF_FFFE)
            && names_a_model(0x3F_FFFF)
    );
    // The title's function, not set here, is not asked.
    assert_eq!(known(u32::MAX), 0);
}

#[test]
fn a_photo_is_taken_once_its_flash_has_faded() {
    use super::super::photo_flash::{MOST, Wait};
    use std::time::{Duration, Instant};
    // The title's own frame of the copy, eight after the press, and the first without the flash of 200 ms.
    let taken = |fps: u32| {
        let (mut wait, start) = (Wait(None), Instant::now());
        let frame = |n: u32| {
            let at = Duration::from_secs(1) * n / fps;
            (0.5 * (1.0 - at.as_secs_f32() / 0.2).max(0.0), start + at)
        };
        (0..)
            .find(|&n| {
                let (alpha, now) = frame(n);
                !wait.waits(alpha, now) && n >= 8
            })
            .unwrap()
    };
    assert_eq!(
        [30, 40, 60, 120, 240, 1000].map(taken),
        [8, 8, 12, 24, 48, 199]
    );
    let (mut wait, start) = (Wait(None), Instant::now());
    assert!(wait.waits(1.0, start) && wait.waits(1.0, start + MOST - Duration::from_millis(1)));
    assert!(
        !wait.waits(1.0, start + MOST) && !wait.waits(1.0, start + MOST * 2),
        "white that stays holds no photo"
    );
    assert!(
        !wait.waits(0.0, start) && wait.waits(0.5, start + MOST * 3),
        "and each flash counts anew"
    );
}

#[test]
fn a_photo_that_waits_has_nothing_to_copy() {
    use super::super::photo_flash::{ALPHA, COPY, STEP, copy};
    use super::patched::Page;
    use std::sync::atomic::Ordering;
    extern "system" fn whole(picture: usize) -> u64 {
        picture as u64
    }
    extern "system" fn step(picture: usize) -> u64 {
        picture as u64 + 7
    }
    COPY.store(whole as *const () as usize, Ordering::Release);
    STEP.store(step as *const () as usize, Ordering::Release);
    // `(picture, state)`, with the state in `rdi` as in the title's pass.
    let mut code = vec![0x57, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xD7, 0x48, 0xB8]; // push rdi; sub rsp, 20h; mov rdi, rdx; mov rax, ..
    code.extend((copy as *const () as usize).to_le_bytes());
    code.extend([0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x20, 0x5F, 0xC3]); // call rax; add rsp, 20h; pop rdi; ret
    let page = Page::new(&[(0, &code)]);
    let mut state = vec![0f32; ALPHA as usize / 4 + 1];
    let mut run = |alpha: f32| {
        state[ALPHA as usize / 4] = alpha;
        // SAFETY: the page's own code; it keeps the registers a function must.
        unsafe {
            std::mem::transmute::<usize, extern "system" fn(usize, *const f32) -> u64>(page.0)(
                0x1234,
                state.as_ptr(),
            )
        }
    };
    assert_eq!(
        [0.0, 0.5, 0.01, 0.003, 0.0].map(&mut run),
        [0x1234, 7, 7, 0x1234, 0x1234]
    );
}

#[test]
fn reflections_as_large_as_the_picture_get_its_tiles_and_groups() {
    use super::super::full_reflections::{At, run, stub, tiles};
    use super::patched::Page;
    use std::cell::Cell;
    thread_local! {
        static HALVED: Cell<bool> = const { Cell::new(true) };
        static RUN: Cell<(usize, usize, u32)> = const { Cell::new((0, 0, 0)) };
    }
    extern "system" fn halved() -> bool {
        HALVED.get()
    }
    extern "system" fn groups(context: usize, arguments: usize, offset: u32) {
        RUN.set((context, arguments, offset));
    }
    static LISTS: [usize; 4] = [11, 12, 21, 22];
    fn place() -> At {
        let list = |n: usize| &raw const LISTS[n] as usize;
        At {
            halved: halved as *const () as usize,
            half: [list(0), list(1)],
            full: [list(2), list(3)],
            groups: groups as *const () as usize,
        }
    }
    let entry = |offset: u32| {
        // SAFETY: functions of our own.
        unsafe { run(&place(), 5, 6, offset) };
        let (context, arguments, offset) = RUN.get();
        assert_eq!((context, arguments), (5, 6));
        offset
    };
    // SAFETY: lists of our own.
    let lists = || [0, 1].map(|turn| unsafe { tiles(&place(), turn) });
    // The filters name 0 and 32, the resolve on water 64.
    assert_eq!((lists(), [0, 32, 64].map(entry)), ([11, 12], [0, 32, 64]));
    HALVED.set(false);
    assert_eq!((lists(), [0, 32, 64].map(entry)), ([21, 22], [64, 96, 0]));

    /// Changes what a call may change, and answers by the turn.
    extern "system" fn list(turn: usize) -> usize {
        // SAFETY: registers a call may change.
        unsafe {
            std::arch::asm!("xor edx, edx", "xor r8d, r8d", out("rdx") _, out("r8") _, out("r9") _, out("r10") _, out("r11") _)
        };
        0x1_0000_0000 + turn
    }
    // push r14; push r15; sub rsp, 28h; mov r14, rcx; call the stub;
    // add rax, rdx; add rax, r15; add rsp, 28h; pop r15; pop r14; ret
    let mut code = vec![
        0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x49, 0x89, 0xCE, 0xE8,
    ];
    code.extend_from_slice(&(0x100i32 - 16).to_le_bytes());
    code.extend_from_slice(&[
        0x48, 0x01, 0xD0, 0x4C, 0x01, 0xF8, 0x48, 0x83, 0xC4, 0x28, 0x41, 0x5F, 0x41, 0x5E, 0xC3,
    ]);
    let page = Page::new(&[(0, &code), (0x100, &stub(list as *const () as usize))]);
    // SAFETY: the page's own code, which keeps what a function keeps.
    let filter =
        unsafe { std::mem::transmute::<usize, extern "system" fn(usize, usize) -> usize>(page.0) };
    // The slot (`edx`) is there after it, in `r15` too.
    assert_eq!(
        [filter(0, 0x200), filter(1, 0x200)],
        [0x1_0000_0400, 0x1_0000_0401]
    );
}

/// The maps of the tiers, and the end of each in the row of all.
const MAPS: [u16; 4] = [0, 8, 10, 2];
const ENDS: [u32; 4] = [0, 20, 12, 2];

/// The places of `lamps` of each tier: the tier's end less what `number` gives.
fn places(lamps: [u32; 4], number: impl Fn(u8, u32) -> u32) -> Vec<u32> {
    let of = |tier: usize| (1..=lamps[tier]).map(move |n| (tier, n));
    [3, 2, 1]
        .into_iter()
        .flat_map(of)
        .map(|(tier, n)| ENDS[tier] - number(tier as u8, n))
        .collect()
}

fn all_differ(mut places: Vec<u32>) -> bool {
    places.sort_unstable();
    places.windows(2).all(|two| two[0] != two[1])
}

#[test]
fn each_lamp_of_a_frame_has_a_shadow_map_of_its_own() {
    use super::super::lamp_maps::number;
    let ours = |tier: u8, n: u32| number(tier, n, MAPS).unwrap();
    let title = |_: u8, n: u32| n;
    // The title gives the ninth small lamp the map of the first middle one.
    assert!(!all_differ(places([0, 9, 1, 0], title)));
    assert!(all_differ(places([0, 8, 10, 2], title)));
    // 17 lamps at most, and the two larger tiers never have more than maps.
    for large in 0..=2 {
        for middle in 0..=10 {
            for small in 0..=17 - large - middle {
                let places = places([0, small, middle, large], ours);
                assert!(
                    places.iter().all(|&place| place < 20) && all_differ(places),
                    "{large} {middle} {small}"
                );
            }
        }
    }
    // A lamp the title has a map for keeps its place.
    for tier in 0..4u8 {
        for n in 1..=17 {
            let same = tier != 1 || n <= 8;
            assert_eq!(ours(tier, n) == n, same, "{tier} {n}");
        }
    }
    assert_eq!([9, 10, 18].map(|n| 20 - ours(1, n)), [2, 3, 11]);
    assert_eq!(
        number(1, 19, MAPS),
        None,
        "more than there are maps: a named stop"
    );
}

#[test]
fn the_number_of_a_lamp_comes_from_the_titles_count_and_table() {
    use super::super::lamp_maps::{At, ask};
    extern "system" fn count(tier: u8) -> u32 {
        [0, 9, 4, 1][usize::from(tier)]
    }
    static TABLE: [u16; 4] = MAPS;
    let at = At {
        count: count as *const () as usize,
        maps: &raw const TABLE as usize,
    };
    // SAFETY: a function and a table of our own.
    let asked = [0, 1, 2, 3].map(|tier| unsafe { ask(&at, tier) });
    assert_eq!(asked, [0, 18, 4, 1]);
}

static MADE: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];

#[test]
fn the_light_cache_is_made_with_the_levels_of_its_own_setting() {
    use super::super::light_cache::{At, LEVELS, make_at};
    static ROWS: [[u32; 64]; 4] = {
        let mut rows = [[0; 64]; 4];
        let mut n = 0;
        while n < 4 {
            rows[n][LEVELS / 4] = [3, 5, 5, 5][n];
            n += 1;
        }
        rows
    };
    static COUNTS: [AtomicU32; 2] = [const { AtomicU32::new(5) }; 2];
    extern "system" fn row(level: u32) -> usize {
        &raw const ROWS[level.min(3) as usize] as usize
    }
    // What the title's allocation finds in the two globals.
    extern "system" fn make(level: u32) -> u64 {
        for (made, now) in MADE.iter().zip([&COUNTS[0], &COUNTS[1]]) {
            made.store(now.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        MADE[2].store(level, Ordering::Relaxed);
        77
    }
    let at = At {
        make: make as *const () as usize,
        row: row as *const () as usize,
        counts: [&raw const COUNTS[0] as usize, &raw const COUNTS[1] as usize],
    };
    for (level, levels) in [(0, 3), (2, 5), (3, 5), (0, 3), (1, 5)] {
        // SAFETY: two functions and two numbers of the test's own.
        assert_eq!(unsafe { make_at(&at, level) }, 77);
        assert_eq!(
            MADE.each_ref().map(|n| n.load(Ordering::Relaxed)),
            [levels, levels, level]
        );
    }
}
