use super::super::fan::{hands, offer};
use super::calls;
use crate::jobs::image::{Code, base, place, read, same, title, write};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

const COUNT: usize = 0x8;
const SHOWN: usize = 0x50;
const SHOWN_COUNT: usize = 0x58;
const SHOWN_ROOM: usize = 0x5a;
const HIDDEN: usize = 0x751;
const DRAWN: usize = 0x753;
const RECORDED: usize = 0x761;
const RECORDER: usize = 0x770;
const IS_ACTIVE: usize = 0x60;
const SET_UP: usize = 0x88;
const NEAR_LIGHTS: usize = 0xf_7d90;
const SCOUTS: u32 = 3;
const LINE: usize = 64;

const REACH: [(usize, &[(usize, usize)]); 9] = [
    (0x32a_e7e0, &[(0, 0x7c0), (0xdc0, 0x1680)]),
    (0x65_44d0, &[(0, 0x73c0)]),
    (0x557_7410, &[(0, 0x2c00)]),
    (0xcd_fdd0, &[(0, 0x2bc0)]),
    (0x200_ebb0, &[(0, 0x2bc0)]),
    (0x7b_4fc0, &[(0, 0x2cc0)]),
    (0xa2_d3a0, &[(0, 0x1640)]),
    (0x3d_2380, &[(0, 0x1600)]),
    (0x4380, &[(0x740, 0x780)]),
];
const USUAL_REACH: &[(usize, usize)] = &[(0, 0xf40)];

type Call = unsafe extern "win64" fn();
type One = unsafe extern "win64" fn(usize);
type Asks = unsafe extern "win64" fn(usize) -> u8;
type Grow = unsafe extern "win64" fn(usize, u32, u32);
type Launch = unsafe extern "win64" fn(*const usize, u32);
type Boxes = unsafe extern "win64" fn(*const [u8; 0x40], usize, *const [u8; 0x10]);

fn fetch(at: usize) {
    unsafe { _mm_prefetch::<_MM_HINT_T0>(at as *const i8) }
}

unsafe fn method<T: Copy>(object: usize, slot: usize) -> T {
    const { assert!(size_of::<T>() == size_of::<usize>()) };
    unsafe { read(read::<usize>(object) + slot) }
}

unsafe fn view(views: usize, i: usize) -> usize {
    unsafe { read(read::<usize>(views) + 8 * i) }
}

unsafe fn set_up(views: usize, count: usize, apart: usize) {
    unsafe {
        for i in 0..count {
            let view = view(views, i);
            let drawn = read::<u8>(view + DRAWN) == 1;
            title::<One>(0x4f1_3a20)(read(view + RECORDER));
            if i != apart {
                method::<One>(view, SET_UP)(view);
            }
            let mut recorded = 0;
            if drawn && read::<u8>(view + HIDDEN) == 0 && method::<Asks>(view, IS_ACTIVE)(view) != 0
            {
                recorded = title::<Asks>(0x55b_c840)(read(view + RECORDER));
            }
            write(view + RECORDED, recorded);
            if recorded == 0 {
                continue;
            }
            title::<One>(0x328_ee70)(view);
            let mut at = read::<u16>(views + SHOWN_COUNT);
            if at == read::<u16>(views + SHOWN_ROOM) {
                let at_least = u32::from(at) + 0x10;
                title::<Grow>(0x56c_f170)(views + SHOWN, at_least, u32::from(at));
                at = read(views + SHOWN_COUNT);
            }
            let list = read::<usize>(views + SHOWN);
            write(views + SHOWN_COUNT, at.wrapping_add(1));
            write(list + 8 * usize::from(at), view);
        }
    }
}

unsafe fn launch(views: usize) {
    unsafe {
        let count = read::<u16>(views + SHOWN_COUNT) as usize;
        if count == 0 {
            return;
        }
        let list = read::<usize>(views + SHOWN);
        let jobs: Vec<usize> = (0..count)
            .map(|i| read::<usize>(read::<usize>(list + 8 * i) + RECORDER) + 0x38)
            .collect();
        for counter in [0x8d7_a9b0, 0x93f_3650] {
            std::arch::asm!(
                "lock add dword ptr [{}], {:e}",
                in(reg) base() + counter,
                in(reg) count,
                options(nostack)
            );
        }
        title::<Launch>(0x4da_40e0)(jobs.as_ptr(), count as u32);
    }
}

unsafe fn scout(views: usize, count: usize, first: usize, done: &AtomicBool) {
    for i in (first..count).step_by(SCOUTS as usize) {
        if done.load(Ordering::Relaxed) {
            return;
        }
        let view = unsafe { view(views, i) };
        let method = unsafe { read::<usize>(read::<usize>(view) + SET_UP) } - base();
        let reach = REACH.iter().find(|known| known.0 == method);
        for &(from, to) in reach.map_or(USUAL_REACH, |known| known.1) {
            (view + from..view + to).step_by(LINE).for_each(fetch);
        }
        let recorder = unsafe { read::<usize>(view + RECORDER) };
        if recorder != 0 {
            for at in [0x38, 0x140, 0x180] {
                fetch(recorder + at);
            }
        }
    }
}

unsafe extern "win64" fn prepare(views: usize) {
    unsafe {
        let count = read::<u16>(views + COUNT) as usize;
        let apart = (hands() > 1)
            .then(|| {
                (0..count)
                    .find(|&i| method::<usize>(view(views, i), SET_UP) == base() + NEAR_LIGHTS)
            })
            .flatten();
        let Some(apart) = apart else {
            return title::<One>(0xc6_30b0)(views);
        };
        write(views + SHOWN_COUNT, 0u16);
        title::<Call>(0x1f8_eba0)();
        let done = AtomicBool::new(false);
        offer(2 + SCOUTS, &|piece| match piece {
            0 => {
                set_up(views, count, apart);
                done.store(true, Ordering::Relaxed);
            }
            1 => title::<One>(NEAR_LIGHTS)(view(views, apart)),
            _ => scout(views, count, piece as usize - 1, &done),
        });
        launch(views);
    }
}

#[repr(C, align(32))]
struct Held {
    camera: [u8; 0x40],
    eye: [u8; 0x10],
    list: usize,
}

struct Later {
    waiting: AtomicBool,
    held: UnsafeCell<Held>,
}

unsafe impl Sync for Later {}

static LATER: Later = Later {
    waiting: AtomicBool::new(false),
    held: UnsafeCell::new(Held {
        camera: [0; 0x40],
        eye: [0; 0x10],
        list: 0,
    }),
};

unsafe extern "win64" fn boxes(camera: *const [u8; 0x40], list: usize, eye: *const [u8; 0x10]) {
    unsafe {
        if hands() < 2 {
            return title::<Boxes>(0x7e_d240)(camera, list, eye);
        }
        LATER.held.get().write(Held {
            camera: camera.read(),
            eye: eye.read(),
            list,
        });
        LATER.waiting.store(true, Ordering::Relaxed);
    }
}

unsafe fn scout_actors(done: &AtomicBool) {
    const AHEAD: usize = 24;
    unsafe {
        let pool = read::<usize>(base() + 0xabb_e8c8);
        let (rows, stride, count) = (
            read::<usize>(pool),
            read::<u32>(pool + 0x8) as usize,
            read::<u32>(pool + 0xc) as usize,
        );
        let (states, live) = (read::<usize>(pool + 0x28), read::<u32>(pool + 0x30));
        if rows == 0 {
            return;
        }
        let taken = |i: usize| i < count && read::<u32>(states + 4 * i) & live == live;
        for i in 0..count + AHEAD {
            if i % 32 == 0 && done.load(Ordering::Relaxed) {
                return;
            }
            if taken(i) {
                let row = rows + i * stride;
                for at in [0, 0x80, 0xc0] {
                    fetch(row + at);
                }
            }
            if i >= AHEAD && taken(i - AHEAD) {
                let actor = read::<usize>(rows + (i - AHEAD) * stride + 0x28);
                fetch(actor);
            }
        }
    }
}

unsafe extern "win64" fn casters() {
    unsafe {
        let own = title::<Call>(0x292_66f0);
        if !LATER.waiting.swap(false, Ordering::Relaxed) {
            return own();
        }
        let held = &*LATER.held.get();
        let done = AtomicBool::new(false);
        let (camera, list, eye) = (&raw const held.camera, held.list, &raw const held.eye);
        let (camera, eye) = (camera as usize, eye as usize);
        offer(3, &|piece| match piece {
            0 => {
                title::<Boxes>(0x7e_d240)(camera as *const _, list, eye as *const _);
                done.store(true, Ordering::Relaxed);
            }
            1 => own(),
            _ => scout_actors(&done),
        });
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let views = [
        Code(
            0xc6_30b0,
            0xc6_322b,
            "854d1957f33b0ad9a6edcd4c383d24ddf14904b0beab37c308cec4eb5f98be45",
        ),
        Code(
            NEAR_LIGHTS,
            0xf_7ebb,
            "af8333ed097a98a95a0b345c4cac66a9c1f925b35f765868c8d9b4fdf651c71c",
        ),
    ];
    if same("frame tail views", &views) {
        place(
            "frame_tail_views",
            &[],
            &calls(
                "frame_tail_views",
                &[(0xc6_309b, 0xc6_30b0, prepare as *const () as usize)],
            ),
        )?;
    }
    let settings = [
        Code(
            0xf6_afe0,
            0xf6_b31e,
            "3522369c570199588cf4197a9fcbbb25862b056d73b6346200989f5969b32504",
        ),
        Code(
            0x7e_d240,
            0x7e_d276,
            "a19d2c26f987fd3bbb8fd38159055369e5aad4d66164fe8e04d300e399a3eee8",
        ),
    ];
    if same("frame tail settings", &settings) {
        place(
            "frame_tail_settings",
            &[],
            &calls(
                "frame_tail_settings",
                &[
                    (0xf6_b031, 0x7e_d240, boxes as *const () as usize),
                    (0xf6_b076, 0x292_66f0, casters as *const () as usize),
                ],
            ),
        )?;
    }
    Ok(())
}
