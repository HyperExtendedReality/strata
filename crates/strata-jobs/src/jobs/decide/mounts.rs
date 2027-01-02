use crate::jobs::image::{base, over, unchanged};
use std::arch::x86_64::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

type Mounts = unsafe extern "win64" fn(u32);
type Find = unsafe extern "win64" fn(u32) -> *const Held;
type Move = unsafe extern "win64" fn(*const u8);

const STILL: u8 = 0x80;
const AHEAD: usize = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct List {
    _capacity: u32,
    count: u32,
    items: *const *const u8,
}

#[repr(C)]
struct Held {
    _0: [u8; 0x28],
    lights: List,
    marks: List,
}

const _: () = {
    assert!(std::mem::offset_of!(Held, lights) == 0x28);
    assert!(std::mem::offset_of!(Held, marks) == 0x38);
};

struct Calls {
    find: Find,
    light: Move,
    mark: Move,
}

static CALLS: OnceLock<Calls> = OnceLock::new();
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
unsafe fn ask(from: *const u8, lines: impl IntoIterator<Item = usize>) {
    for line in lines {
        unsafe { _mm_prefetch::<_MM_HINT_T0>(from.wrapping_add(line).cast()) };
    }
}

unsafe fn walk(calls: &Calls, entity: u32) {
    unsafe {
        let held = (calls.find)(entity);
        if held.is_null() {
            return;
        }
        let List { count, items, .. } = (*held).lights;
        let count = count as usize;
        let item = |at: usize| items.add(at).read();
        for at in 0..count.min(AHEAD) {
            ask(item(at), [0x40, 0xc0, 0x100]);
        }
        for at in 0..count {
            if at + AHEAD < count {
                ask(item(at + AHEAD), [0x40, 0xc0, 0x100]);
            }
            if at + 1 < count {
                let shape = item(at + 1).add(0xe0).cast::<*const u8>().read();
                ask(shape, [0, 0x100]);
            }
            let light = item(at);
            if light.add(0xf9).read() & STILL == 0 {
                (calls.light)(light);
            }
        }
        let List { count, items, .. } = (*held).marks;
        for at in 0..count as usize {
            (calls.mark)(items.add(at).read());
        }
    }
}

unsafe extern "win64" fn hook(entity: u32) {
    unsafe {
        if let Some(calls) = CALLS.get() {
            return walk(calls, entity);
        }
        std::mem::transmute::<usize, Mounts>(ORIGINAL.load(Ordering::Relaxed))(entity);
    }
}

pub(super) fn install() {
    if !unchanged(
        0x4eb_75a0,
        0x4eb_7614,
        "cd0791825ad214610ac24f5014916e8ab57c7374389480484ae046ed2af6ce68",
    ) {
        crate::log::warn!("mounted lights: keeping the title's own");
        return;
    }
    let calls = unsafe {
        Calls {
            find: std::mem::transmute::<usize, Find>(base() + 0x516_2130),
            light: std::mem::transmute::<usize, Move>(base() + 0x6_aa70),
            mark: std::mem::transmute::<usize, Move>(base() + 0x6_abe0),
        }
    };
    if CALLS.set(calls).is_err() {
        return;
    }
    over(
        "mounted_lights",
        0x4eb_75a0,
        &[0x41, 0x56, 0x56, 0x57, 0x53],
        &[],
        hook as *const () as usize,
        &ORIGINAL,
    );
}
