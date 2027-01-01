//! The fixes of one place in the title's code, run as code, and the clock of
//! the save wait.

use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE;

use super::super::save_wait::Clock;
use super::*;

/// Code in a page of its own, with room for data behind it.
pub(super) struct Page(pub(super) usize);

impl Page {
    /// Where a test may keep data.
    const DATA: usize = 0x800;

    pub(super) fn new(pieces: &[(usize, &[u8])]) -> Page {
        // SAFETY: a page of our own, given back by `drop`.
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);
        for (at, code) in pieces {
            assert!(at + code.len() <= 0x1000);
            // SAFETY: inside the page.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), (page + at) as *mut u8, code.len())
            };
        }
        Page(page)
    }

    fn data(&self) -> *mut u64 {
        (self.0 + Page::DATA) as *mut u64
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        // SAFETY: the page made in `new`.
        unsafe { VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE) };
    }
}

/// The address, the title's bytes and ours of a patch row.
pub(super) fn patched(name: &str) -> (usize, Vec<u8>, Vec<u8>) {
    let row = *site(name).unwrap();
    let Form::Patch { to } = row.form else {
        panic!("{name} is a patch")
    };
    (row.rva, row.bytes.to_vec(), to.to_vec())
}

/// An operand relative to the next instruction, for code moved into a page:
/// where its four bytes are, where that instruction starts, what it names in
/// the title, and what it is to name in the page.
type Operand = (usize, usize, usize, usize);

/// `code` of the title at `rva`, to run at `at` of a page.
fn moved(code: &[u8], rva: usize, at: usize, operands: &[Operand]) -> Vec<u8> {
    let mut code = code.to_vec();
    for &(operand, next, named, here) in operands {
        let bytes = &mut code[operand..operand + 4];
        let displacement = i32::from_le_bytes((&*bytes).try_into().unwrap());
        assert_eq!(
            (rva + next).checked_add_signed(displacement as isize),
            Some(named),
            "operand at {operand}"
        );
        bytes.copy_from_slice(&(here as i32 - (at + next) as i32).to_le_bytes());
    }
    code
}

/// How many frames and seconds pass until a request that may take 100 frames
/// is given up, looked at once a frame of `per_second`.
fn given_up(per_second: f64) -> (u32, f64) {
    let start = Instant::now();
    let mut clock = Clock::new();
    let limit = clock.at(7, start) + 100;
    let passed = |frames: u32| f64::from(frames) / per_second;
    let frames = (1..)
        .find(|n| clock.at(7 + n, start + Duration::from_secs_f64(passed(*n))) > limit)
        .unwrap();
    (frames, passed(frames))
}

#[test]
fn a_save_waits_its_time_at_any_frame_rate() {
    // As the title made for 30 frames a second, or slower: 101 frames.
    assert!((101..=102).contains(&given_up(30.0).0));
    assert_eq!(given_up(12.0).0, 101);
    for per_second in [45.0, 60.0, 120.0, 400.0] {
        let (frames, seconds) = given_up(per_second);
        assert!(
            frames > 101 && (3.33..3.45).contains(&seconds),
            "{per_second}: {frames} frames, {seconds} s"
        );
    }
}

#[test]
fn the_save_clock_stands_still_with_the_title_and_never_runs_ahead() {
    let start = Instant::now();
    let after = |seconds: u64| start + Duration::from_secs(seconds);
    let mut clock = Clock::new();
    assert_eq!(clock.at(u32::MAX, start), 0);
    // Paused for a minute.
    assert_eq!(clock.at(u32::MAX, after(60)), 0);
    // Three long frames, one of them past the counter's end.
    assert_eq!(clock.at(2, after(90)), 3);
}

#[test]
fn the_probe_grid_keeps_the_limit_it_starts_with() {
    let (rva, title, ours) = patched("probe_grid_limit");
    const HEAD: [u8; 2] = [0x41, 0x57]; // push r15
    const TAIL: [u8; 6] = [0x44, 0x89, 0xF8, 0x41, 0x5F, 0xC3]; // mov eax, r15d; pop r15; ret
    let limit = |code: &[u8], held: u64| {
        let page = Page::new(&[(0, &[&HEAD[..], code, &TAIL].concat())]);
        // SAFETY: the page's own code and data; it keeps `r15`.
        unsafe {
            page.data().write(held);
            std::mem::transmute::<usize, extern "system" fn() -> u32>(page.0)()
        }
    };
    let title = moved(&title, rva, HEAD.len(), &[(3, 7, 0x6b4_dc88, Page::DATA)]);
    assert_eq!(
        (limit(&title, 32), limit(&title, 8)),
        (32, 8),
        "the title's holds what Ultra left"
    );
    assert_eq!((limit(&ours, 32), limit(&ours, 8)), (32, 32));
}

#[test]
fn a_queue_of_tests_ends_when_it_is_empty_itself() {
    let (rva, title, ours) = patched("probe_queue_next");
    // `(list, element, test)`: `rsi` the list, its elements from +8 in `r15`,
    // `rbx` the finished one, `r12` its test.
    const ENTER: [u8; 26] = [
        0x53, 0x56, 0x41, 0x54, 0x41, 0x57, // push rbx, rsi, r12, r15
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 28h
        0x48, 0x89, 0xCE, // mov rsi, rcx
        0x4C, 0x8D, 0x79, 0x08, // lea r15, [rcx+8]
        0x48, 0x89, 0xD3, // mov rbx, rdx
        0x4D, 0x89, 0xC4, // mov r12, r8
        0x90, 0x90, 0xE9, // jmp to the step
    ];
    // Behind the step, where the title's function ends.
    const LEAVE: [u8; 13] = [
        0x31, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0x41, 0x5F, 0x41, 0x5C, 0x5E, 0x5B, 0xC3,
    ];
    // memmove down: `rdi` and `rsi` kept around `rep movsb`.
    const MOVE: [u8; 16] = [
        0x57, 0x56, 0x48, 0x89, 0xCF, 0x48, 0x89, 0xD6, 0x4C, 0x89, 0xC1, 0xF3, 0xA4, 0x5E, 0x5F,
        0xC3,
    ];
    // The head of the title's loop, 22h bytes before the step: here it answers 1.
    const AT: usize = 0x100;
    const HEAD: [u8; 7] = [0xB8, 1, 0, 0, 0, 0xEB, 0x22 - 7 + 47 + 2];
    const SHARED: usize = 0x763_a938;
    const MEMMOVE: usize = 0x5f4_0570;
    let count = Page::DATA + 0x100;
    let run = |code: &[u8], held: &[u64], finished: usize| {
        assert_eq!(code.len(), 47);
        let jump = (AT as i32 - (ENTER.len() as i32 + 4)).to_le_bytes();
        let page = Page::new(&[
            (0, &[&ENTER[..], &jump].concat()),
            (AT - 0x22, &HEAD),
            (AT, code),
            (AT + 47, &LEAVE),
            (0x200, &MOVE),
        ]);
        let list = page.data();
        // SAFETY: the page's own code and data; it keeps the registers a
        // function must. The test's flag is at +20h of it.
        unsafe {
            (list as *mut u32).add(1).write(held.len() as u32);
            list.add(1)
                .copy_from_nonoverlapping(held.as_ptr(), held.len());
            let shared = (page.0 + count) as *mut u8;
            shared.write(9);
            let test = list.add(0x40);
            test.add(4).write(u64::MAX);
            let step: extern "system" fn(*mut u64, *mut u64, *mut u64) -> u32 =
                std::mem::transmute(page.0);
            let again = step(list, list.add(1 + finished), test);
            assert_eq!(
                (shared.read(), test.add(4).read()),
                (8, u64::from(u32::MAX) << 32)
            );
            let left = (list as *const u32).add(1).read() as usize;
            (
                again,
                std::slice::from_raw_parts(list.add(1), left).to_vec(),
            )
        }
    };
    let title = moved(
        &title,
        rva,
        AT,
        &[(18, 22, SHARED, count), (33, 37, MEMMOVE, 0x200)],
    );
    let ours = moved(
        &ours,
        rva,
        AT,
        &[(16, 20, SHARED, count), (34, 38, MEMMOVE, 0x200)],
    );
    for code in [&title, &ours] {
        assert_eq!(run(code, &[1, 2, 3], 0), (1, vec![2, 3]));
        assert_eq!(run(code, &[1, 2, 3], 2), (1, vec![1, 2]));
    }
    assert_eq!(
        run(&title, &[1], 0),
        (1, vec![]),
        "the title goes on with an empty queue"
    );
    assert_eq!(run(&ours, &[1], 0), (0, vec![]));
}

#[test]
fn glass_after_the_water_gets_the_scene_behind_it() {
    let (_, title, ours) = patched("glass_without_scene");
    // `(list, after water)` in `esi` and `edi`; answers the title's `je`.
    const HEAD: [u8; 6] = [0x56, 0x57, 0x89, 0xCE, 0x89, 0xD7]; // push rsi, rdi; mov esi, ecx; mov edi, edx
    const TAIL: [u8; 9] = [0x0F, 0x94, 0xC0, 0x0F, 0xB6, 0xC0, 0x5F, 0x5E, 0xC3]; // sete al; movzx eax, al; pop; ret
    let black = |code: &[u8], list: u32, after_water: u32| {
        let page = Page::new(&[(0, &[&HEAD[..], code, &TAIL].concat())]);
        // SAFETY: the page's own code; it keeps the registers a function must.
        unsafe {
            std::mem::transmute::<usize, extern "system" fn(u32, u32) -> u32>(page.0)(
                list,
                after_water,
            ) != 0
        }
    };
    for list in 0..0x40 {
        let glass = list == 0xB || list == 0x2B;
        for after_water in [0, 1] {
            assert_eq!(black(&title, list, after_water), glass);
            assert_eq!(
                black(&ours, list, after_water),
                glass && after_water == 0,
                "{list:#x} {after_water}"
            );
        }
    }
}

#[test]
fn a_hair_box_is_queued_when_the_sun_is_traced() {
    let (rva, title, ours) = patched("hair_box_flag");
    // `(flags + 10h)` as `rbp`; behind the window the title's other way in
    // (`mov eax, [rbp-10h]; xor ecx, ecx`), then our end.
    const HEAD: [u8; 4] = [0x55, 0x48, 0x89, 0xCD]; // push rbp; mov rbp, rcx
    const TAIL: [u8; 14] = [
        0x8B, 0x45, 0xF0, 0x31, 0xC9, 0x25, 0xFF, 0xFF, 0xFF, 0xEF, 0x09, 0xC8, 0x5D, 0xC3,
    ];
    const BYTES: usize = Page::DATA + 0x10;
    let flags = |code: &[u8], lamps: [u8; 3], sun: &[u64]| {
        let page = Page::new(&[(0, &[&HEAD[..], code, &TAIL].concat()), (BYTES, &lamps)]);
        // SAFETY: the page's own code and data; it keeps `rbp`.
        unsafe {
            page.data().write(sun.as_ptr() as u64);
            page.data().add(1).write(0xFEED_BEEF);
            std::mem::transmute::<usize, extern "system" fn(usize) -> u32>(page.0)(
                page.0 + Page::DATA + 0x18,
            )
        }
    };
    let lamps = [
        (2, 7, 0x8d7_aae0, BYTES),
        (11, 15, 0x8d5_9c29, BYTES + 1),
        (17, 21, 0x8d5_9c28, BYTES + 2),
    ];
    let title = moved(&title, rva, HEAD.len(), &lamps);
    let ours = moved(&ours, rva, HEAD.len(), &[(3, 7, 0x8fd_c570, Page::DATA)]);
    const WITH: u32 = 0xFEED_BEEF;
    const WITHOUT: u32 = WITH & !(1 << 28);
    let mut sun = vec![0u64; 0x250 / 8];
    for (level, made) in [(4, 0), (4, 1 << 40), (5, 0), (5, 1 << 40), (6, 1)] {
        (sun[1], sun[0x248 / 8]) = (level, made);
        let expected = if level >= 5 && made != 0 {
            WITH
        } else {
            WITHOUT
        };
        for bytes in [[0, 0, 0], [1, 1, 0], [1, 0, 1]] {
            assert_eq!(
                flags(&ours, bytes, &sun),
                expected,
                "{level} {made:#x} {bytes:?}"
            );
            // The title's own follows the lamps, whatever the sun does.
            assert_eq!(
                flags(&title, bytes, &sun),
                if bytes[0] != 0 { WITH } else { WITHOUT }
            );
        }
    }
}

#[test]
fn the_shadows_take_the_effect_there_is() {
    let (rva, title, ours) = patched("shadow_effect");
    // `(phase)` in `rsi`: `rcx` as the title's next call gets it.
    const HEAD: [u8; 4] = [0x56, 0x48, 0x89, 0xCE]; // push rsi; mov rsi, rcx
    const TAIL: [u8; 5] = [0x48, 0x89, 0xC8, 0x5E, 0xC3]; // mov rax, rcx; pop rsi; ret
    let mut phase = vec![0u64; 0x49e8 / 8];
    phase[0x49e0 / 8] = 0xF4EED;
    let effect = |code: &[u8]| {
        let page = Page::new(&[(0, &[&HEAD[..], code, &TAIL].concat())]);
        // SAFETY: the page's own code and data; it keeps `rsi`.
        unsafe {
            page.data().write(0x4EA1);
            std::mem::transmute::<usize, extern "system" fn(*const u64) -> u64>(page.0)(
                phase.as_ptr(),
            )
        }
    };
    assert_eq!(effect(&title), 0xF4EED);
    assert_eq!(
        effect(&moved(
            &ours,
            rva,
            HEAD.len(),
            &[(3, 7, 0x84d_ca20, Page::DATA)]
        )),
        0x4EA1
    );
}

#[test]
fn the_tree_stand_ins_start_without_the_levels_factor() {
    let (rva, title, ours) = patched("tree_stand_in_factor");
    let start = |code: &[u8], factor: f32| {
        let page = Page::new(&[(0, &[code, &[0xC3]].concat())]);
        // SAFETY: the page's own code and data.
        unsafe {
            page.data().cast::<f32>().write(factor);
            std::mem::transmute::<usize, extern "system" fn(f32) -> f32>(page.0)(1.25)
        }
    };
    let title = moved(&title, rva, 0, &[(4, 8, 0x68b_d138, Page::DATA)]);
    for factor in [1.0, 1.5, 2.0] {
        assert_eq!(start(&title, factor), 1.25 * factor);
        assert_eq!(start(&ours, factor), 1.25);
    }
}

#[test]
fn a_reset_asked_after_the_first_test_waits_for_the_next_frame() {
    let (rva, title, ours) = patched("reset_second_test");
    // The end of the title's frame: `rbx` the first answer; `eax` says whether
    // the reset runs. Behind the window the title's `test al, al; jz`, and at
    // the title's distance the way out without a reset.
    const HEAD: [u8; 5] = [0x53, 0x89, 0xCB, 0x90, 0x90]; // push rbx; mov ebx, ecx; nop; nop
    const RUNS: [u8; 11] = [0x84, 0xC0, 0x74, 0x07, 0xB8, 1, 0, 0, 0, 0x5B, 0xC3];
    const NOT: [u8; 4] = [0x31, 0xC0, 0x5B, 0xC3]; // xor eax, eax; pop rbx; ret
    let runs = |code: &[u8], held: bool, asked: bool| {
        let mut page = [&HEAD[..], code, &RUNS, &NOT].concat();
        page.resize(HEAD.len() + 0x23cf593 - rva, 0xCC);
        page.extend(NOT);
        let page = Page::new(&[(0, &page)]);
        // SAFETY: the page's own code and data; it keeps `rbx`.
        unsafe {
            page.data().write(u64::from(asked));
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(page.0)(u32::from(held))
                == 1
        }
    };
    let ours = moved(&ours, rva, HEAD.len(), &[(6, 10, 0x75d_e420, Page::DATA)]);
    assert_eq!(ours.len(), title.len());
    assert!(
        runs(&ours, true, true),
        "seen by the first test, or a loading picture begins"
    );
    assert!(!runs(&ours, true, false), "nothing asked");
    assert!(
        !runs(&ours, false, true),
        "asked since the first test: the update thread was let go"
    );
    assert!(!runs(&ours, false, false));
}

/// A pool of placed things of our own: its fields, the words of its places.
struct Placed {
    fields: [u64; 7],
    words: [u32; 4],
}

impl Placed {
    const TAKEN: u32 = 0x1_FFFF;

    fn new(places: u64) -> Box<Placed> {
        let mut pool = Box::new(Placed {
            fields: [0; 7],
            words: [0x2_0001, 0x4_0002, 0x6_0003, 0x8_0004],
        });
        pool.fields[1] = places << 32;
        pool.fields[5] = pool.words.as_ptr() as u64;
        pool.fields[6] = u64::from(Self::TAKEN);
        pool
    }
}

#[test]
fn a_place_is_marked_with_the_last_step_not_with_the_first() {
    use super::super::half_placed::{At, finish};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static WORD: AtomicUsize = AtomicUsize::new(0);
    static SEEN: AtomicU32 = AtomicU32::new(0);
    /// The title's last step, which also keeps what the place's word is then.
    extern "system" fn store(number: *mut u64, place: u64) {
        // SAFETY: the test's own number and pool.
        unsafe {
            *number = place;
            SEEN.store(
                *(WORD.load(Ordering::Relaxed) as *const u32),
                Ordering::Relaxed,
            );
        }
    }
    // Where the title marks the place, run as code: `rcx` the pool, `r9` the place.
    let (_, title, ours) = patched("half_placed_mark");
    assert_eq!(title.len(), ours.len());
    let first = |code: &[u8]| {
        let pool = Placed::new(4);
        let page = Page::new(&[(0, &[&[0x49, 0x89, 0xD1][..], code, &[0xC3]].concat())]); // mov r9, rdx
        // SAFETY: the page's own code over a pool of our own.
        unsafe {
            std::mem::transmute::<usize, extern "system" fn(*const u64, u64)>(page.0)(
                pool.fields.as_ptr(),
                2,
            )
        };
        // SAFETY: the pool's words, which the code may have written.
        unsafe { (&raw const pool.words).read_volatile() }
    };
    assert_eq!(first(&title), [0x2_0001, 0x4_0002, 0x7_FFFF, 0x8_0004]);
    assert_eq!(first(&ours), [0x2_0001, 0x4_0002, 0x6_0003, 0x8_0004]);

    let pool = Placed::new(4);
    let address = pool.fields.as_ptr() as usize;
    let at = At {
        pool: &raw const address as usize,
        store: store as *const () as usize,
    };
    WORD.store(pool.words.as_ptr() as usize + 8, Ordering::Relaxed);
    let mut number = 9;
    // SAFETY: a pool and a function of our own.
    assert!(unsafe { finish(&at, &mut number, 2) });
    // SAFETY: the pool's words, written just now.
    let words = unsafe { (&raw const pool.words).read_volatile() };
    assert_eq!(
        (number, SEEN.load(Ordering::Relaxed)),
        (2, 0x6_0003),
        "the entry is whole before the mark"
    );
    assert_eq!(words, [0x2_0001, 0x4_0002, 0x7_FFFF, 0x8_0004]);
    // A place the pool does not have is not marked: `ready` stops by name.
    let small = Placed::new(2);
    let address = small.fields.as_ptr() as usize;
    let at = At {
        pool: &raw const address as usize,
        ..at
    };
    // SAFETY: as above.
    assert!(!unsafe { finish(&at, &mut number, 2) });
    // SAFETY: as above.
    assert_eq!(
        unsafe { (&raw const small.words).read_volatile() },
        [0x2_0001, 0x4_0002, 0x6_0003, 0x8_0004]
    );
}

#[test]
fn the_milliseconds_of_the_frames_add_up_to_the_time_that_passed() {
    // `rcx` the timer, `edx` the frame's milliseconds alone, `eax` those with the rest of the frames before.
    let (_, title, ours) = patched("frame_milliseconds");
    assert_eq!(title.len(), ours.len());
    // A minute at a steady rate: what the timer's time gains, and what its frames say, by the title's own sums.
    let minute = |code: &[u8], rate: u32| {
        let page = Page::new(&[(0, &[&[0x44, 0x89, 0xC0][..], code, &[0xC3]].concat())]); // mov eax, r8d
        // SAFETY: the page's own code over a timer of our own.
        let store =
            unsafe { std::mem::transmute::<usize, extern "system" fn(*mut u32, u32, u32)>(page.0) };
        let (seconds, mut rest, mut timer) = (1.0 / rate as f32, 0f32, [0u32; 8]);
        let (mut total, mut frames) = (0, 0);
        for _ in 0..60 * rate {
            let with_rest = rest.mul_add(0.001, seconds) * 1000.0;
            rest = with_rest - with_rest.trunc();
            total += with_rest as u32;
            store(
                timer.as_mut_ptr(),
                (seconds * 1000.0) as u32,
                with_rest as u32,
            );
            frames += timer[4];
        }
        assert_eq!(timer[..4], [0; 4]);
        assert_eq!(timer[5..], [0; 3]);
        (total, frames)
    };
    for (rate, title_says) in [
        (30, 59_400),
        (60, 57_600),
        (120, 57_600),
        (144, 51_840),
        (240, 57_600),
    ] {
        let (total, frames) = minute(&title, rate);
        assert!((59_990..=60_001).contains(&total), "{rate}: {total}");
        assert_eq!(frames, title_says, "{rate}");
        assert_eq!(minute(&ours, rate), (total, total), "{rate}");
    }
}

#[test]
fn every_door_of_a_full_list_is_looked_at_once() {
    let (_, title_entry, our_entry) = patched("many_doors_entry");
    let (_, title_next, our_next) = patched("many_doors_next");
    assert_eq!(
        (title_entry.len(), title_next.len()),
        (our_entry.len(), our_next.len())
    );
    // The entry's number alone: the address after it is the title's.
    let run = |code: &[u8], door: u32| {
        // push r14; mov r14d, ecx; ..; pop r14; ret. The compare after the row reads eax.
        let page = Page::new(&[(
            0,
            &[
                &[0x41, 0x56, 0x41, 0x89, 0xCE][..],
                code,
                &[0x41, 0x5E, 0xC3],
            ]
            .concat(),
        )]);
        // SAFETY: the page's own code, which gives r14 back.
        unsafe { std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(page.0)(door) }
    };
    for door in [0, 1, 254, 255, 256, 349] {
        assert_eq!(run(&title_entry, door), door & 0xFF);
        assert_eq!(run(&our_entry, door), door);
        assert_eq!(run(&title_next, door), (door + 1) & 0xFF);
        assert_eq!(run(&our_next, door), door + 1);
    }
}

#[test]
fn a_new_light_cache_is_emptied_in_one_frame() {
    // The frame's look at the byte behind a request: `bl` is 1 while a loading
    // picture stands. In front `push rbx; mov ebx, ecx`, behind the title's own
    // lines: `mov edi, ebx; setnz al; xor dil, 1; and dil, al`, and the byte
    // for the next frame, `mov [asked + 1], bl`.
    const HEAD: [u8; 4] = [0x53, 0x57, 0x89, 0xCB]; // push rbx, rdi; mov ebx, ecx
    const REST: [u8; 12] = [
        0x89, 0xDF, 0x0F, 0x95, 0xC0, 0x40, 0x80, 0xF7, 0x01, 0x40, 0x20, 0xC7,
    ];
    const TAIL: [u8; 6] = [0x40, 0x0F, 0xB6, 0xC7, 0x5F, 0x5B]; // movzx eax, dil; pop rdi, rbx
    let look = *site("light_cache_loading").unwrap();
    let look = moved(
        look.bytes,
        look.rva,
        HEAD.len(),
        &[(2, 6, 0x6b4_ded9, Page::DATA + 1)],
    );
    let keep = HEAD.len() + look.len() + REST.len();
    let next = (Page::DATA as i32 + 1 - (keep as i32 + 6)).to_le_bytes();
    let frame = [
        &HEAD[..],
        &look,
        &REST,
        &[0x88, 0x1D],
        &next,
        &TAIL,
        &[0xC3],
    ]
    .concat();
    let (rva, title, ours) = patched("light_cache_asked");
    // How many of the next five frames empty the cache, a loading picture in
    // the first `loading` of them.
    let emptied = |ask: &[u8], byte: usize, loading: u32| {
        let ask = moved(
            ask,
            rva,
            0x400,
            &[(2, 7, byte, Page::DATA + byte - 0x6b4_ded8)],
        );
        let page = Page::new(&[(0, &frame), (0x400, &[&ask[..], &[0xC3]].concat())]);
        // SAFETY: the page's own code and data; it keeps `rbx` and `rdi`.
        unsafe {
            let frame: extern "system" fn(u32) -> u32 = std::mem::transmute(page.0);
            let ask: extern "system" fn() = std::mem::transmute(page.0 + 0x400);
            assert_eq!(frame(0), 0);
            ask();
            (0..5)
                .map(|n| frame(u32::from(n < loading)))
                .collect::<Vec<_>>()
        }
    };
    assert_eq!(
        emptied(&title, 0x6b4_ded8, 0),
        [0; 5],
        "the title's request is lost"
    );
    assert_eq!(emptied(&ours, 0x6b4_ded9, 0), [1, 0, 0, 0, 0]);
    // Behind a loading picture both wait for its end.
    assert_eq!(emptied(&ours, 0x6b4_ded9, 2), [0, 0, 1, 0, 0]);
    assert_eq!(emptied(&title, 0x6b4_ded8, 2), [0, 0, 1, 0, 0]);
}

#[test]
fn a_thing_without_a_place_before_has_no_step() {
    use super::super::first_move::STUB;
    let row = *site("first_move").unwrap();
    // push rsi, rdi; mov rsi, rcx; mov rdi, rdx; mov eax, r8d; the title's store
    // or a call of the stub; pop rdi, rsi; ret
    const HEAD: [u8; 11] = [
        0x56, 0x57, 0x48, 0x89, 0xCE, 0x48, 0x89, 0xD7, 0x44, 0x89, 0xC0,
    ];
    let to = (0x100 - (HEAD.len() as i32 + 5)).to_le_bytes();
    let call = [&[0xE8][..], &to].concat();
    let stored = |store: &[u8], place: [f32; 4]| {
        let code = [&HEAD[..], store, &[0x5F, 0x5E, 0xC3]].concat();
        let page = Page::new(&[(0, &code), (0x100, &STUB)]);
        let (mut matrix, mut thing) = ([[7f32; 4]; 4], [5u32; 0x40]);
        matrix[3] = place;
        // SAFETY: the page's own code on memory of this test; it keeps `rsi` and `rdi`.
        unsafe {
            let run: extern "system" fn(*const [f32; 4], *mut u32, u32) =
                std::mem::transmute(page.0);
            run(matrix.as_ptr(), thing.as_mut_ptr(), 0x1234_5678);
        }
        let step = std::mem::replace(&mut thing[0xF4 / 4], 5);
        assert_eq!(thing, [5; 0x40]);
        step
    };
    assert_eq!(stored(row.bytes, [0.0; 4]), 0x1234_5678, "the title's");
    assert_eq!(stored(&call, [0.0; 4]), 0);
    for axis in 0..3 {
        let mut place = [0.0; 4];
        place[axis] = -0.25;
        assert_eq!(stored(&call, place), 0x1234_5678, "axis {axis}");
    }
}
