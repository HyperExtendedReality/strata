use crate::jobs::fan::fan;
use crate::jobs::image::{base, call, fetch, over, place, read, unchanged};
use crate::patching::replace::ReplaceError;
use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU16, AtomicUsize, Ordering};

const WORLD: usize = 0xabb_f348;
const FEW: usize = 96;
const PIECE: usize = 64;
const BODY: usize = 14;
const TREE: usize = 10;
const JOINT: usize = 7;
const ABOVE: usize = 4;
const NONE: u64 = u64::MAX;

const HELD: usize = 0x12e8;
const LISTED: usize = 0x12ea;
const SHARED: usize = 0x1370;

const POOL: usize = 0x1_4188;
const ROOM: usize = 0x1_4190;
const FIRST: usize = 0x1_4198;
const PAIR: usize = 0x90;
const NEXT: usize = 0x4e;
const PAIRS_FAR: usize = 40;
const PAIRS_NEAR: usize = 16;

#[repr(C)]
struct Set {
    ids: u32,
    ready: u32,
    places: *mut u16,
    room: u32,
    count: u32,
    held: *mut u32,
    _rest: [u8; 0x20],
}

const _: () = {
    assert!(std::mem::offset_of!(Set, places) == 8);
    assert!(std::mem::offset_of!(Set, room) == 0x10);
    assert!(std::mem::offset_of!(Set, count) == 0x14);
    assert!(std::mem::offset_of!(Set, held) == 0x18);
};

type Open = unsafe extern "win64" fn(*mut Set, *mut u16, u16, *mut u32, u16) -> *mut Set;
type Visit = unsafe extern "win64" fn(*const *mut Set, *mut u8);
type Lock = unsafe extern "win64" fn(*mut u8);
type Collect = unsafe extern "win64" fn(*mut u8, u8);

struct Functions {
    open: Open,
    visit: Visit,
    lock: Lock,
    unlock: Lock,
    collect: Collect,
}

static TITLE: OnceLock<Functions> = OnceLock::new();

struct Entries(RefCell<Vec<(usize, u64)>>);

thread_local! {
    static ENTRIES: Entries = const { Entries(RefCell::new(Vec::new())) };
    static AT: Cell<usize> = const { Cell::new(0) };
    static PLACES: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy)]
struct Rows(*mut (usize, u64));

unsafe impl Sync for Rows {}

impl Rows {
    #[inline(always)]
    fn at(&self, i: usize) -> *mut (usize, u64) {
        self.0.wrapping_add(i)
    }
}

fn block() -> *mut u8 {
    crate::host::title_block()
}

#[inline(always)]
unsafe fn held(at: usize) -> *mut u16 {
    block().wrapping_add(at).cast()
}

enum Above {
    Whole(usize),
    Joint(usize),
}

#[inline(always)]
unsafe fn above(body: usize) -> Option<Above> {
    unsafe {
        if read::<u8>(body + 0x156) == 1 {
            return None;
        }
        let tree: usize = read(body + 0x38);
        if read::<u8>(body + 0x1c) & 8 != 0 {
            return Some(Above::Whole(read(tree + 0xa8)));
        }
        if tree == 0 || read::<usize>(body + 0x28) != 0 {
            return None;
        }
        let joint: usize = read(tree + 0xa0);
        (joint != 0).then_some(Above::Joint(joint))
    }
}

#[inline(always)]
unsafe fn ahead(rows: &Rows, i: usize, end: usize) {
    let body = |far: usize| (i + far < end).then(|| unsafe { (*rows.at(i + far)).0 });
    unsafe {
        if let Some(body) = body(BODY) {
            for field in [0x1c, 0x38, 0xd0, 0x132, 0x156] {
                fetch(body + field);
            }
        }
        if let Some(body) = body(TREE) {
            let tree: usize = read(body + 0x38);
            fetch(tree.wrapping_add(0xa0));
            fetch(tree.wrapping_add(0xa8));
        }
        match body(JOINT).and_then(|body| above(body)) {
            Some(Above::Whole(root)) => fetch(root),
            Some(Above::Joint(joint)) => fetch(joint + 0x80),
            None => {}
        }
        match body(ABOVE).and_then(|body| above(body)) {
            Some(Above::Whole(root)) => fetch(read::<usize>(root).wrapping_add(0x80)),
            Some(Above::Joint(joint)) => {
                let above: usize = read(joint + 0x80);
                for field in [0x38, 0xd0, 0x132] {
                    fetch(above.wrapping_add(field));
                }
            }
            None => {}
        }
    }
}

unsafe fn sort(rows: Rows, range: std::ops::Range<usize>, inside: bool) {
    let title = TITLE.get().unwrap();
    PLACES.with_borrow_mut(|places| unsafe {
        places.resize(1 << 16, 0);
        let mut found = 0u32;
        let mut set = Set {
            ids: 1 << 16,
            ready: 1 << 16,
            places: places.as_mut_ptr(),
            room: 1,
            count: 0,
            held: &raw mut found,
            _rest: [0; 0x20],
        };
        let set = &raw mut set;
        let held = held(HELD);
        if inside {
            held.write(held.read().wrapping_add(1));
        }
        for i in range.clone() {
            ahead(&rows, i, range.end);
            let row = rows.at(i);
            (*set).count = 0;
            (title.visit)(&set, (*row).0 as *mut u8);
            (*row).1 = if (&raw const (*set).count).read_volatile() == 0 {
                NONE
            } else {
                u64::from((&raw const found).read_volatile())
            };
        }
        if inside {
            held.write(held.read().wrapping_sub(1));
        }
    });
}

unsafe fn gather(base: usize, entries: &mut Vec<(usize, u64)>) {
    let title = TITLE.get().unwrap();
    unsafe {
        let world: usize = read(base + WORLD);
        let lock = (world + 0xe8) as *mut u8;
        (title.lock)(lock);
        let table: usize = read(world + 0x28);
        let moved: usize = read(world + 0x138);
        let handles: usize = read(moved + 0x18);
        for i in 0..read::<u32>(moved + 0x14) as usize {
            let handle: u32 = read(handles + i * 4);
            let slot = table + (handle as usize & 0xffff) * 16;
            if read::<u16>(slot + 8) == (handle >> 16) as u16 {
                let body: usize = read(slot);
                if body != 0 {
                    entries.push((body, NONE));
                }
            }
        }
        let bodies: usize = read(world + 0xd8);
        for i in 0..usize::from(read::<u16>(world + 0xe0)) {
            entries.push((read(bodies + i * 8), NONE));
        }
        let count = entries.len();
        if count < FEW {
            entries.clear();
        } else {
            let rows = Rows(entries.as_mut_ptr());
            let inside = held(HELD).read() != 0;
            fan(count.div_ceil(PIECE) as u32, &|piece| {
                let start = piece as usize * PIECE;
                sort(rows, start..(start + PIECE).min(count), inside);
            });
        }
        (title.unlock)(lock);
    }
}

unsafe extern "win64" fn open(
    set: *mut Set,
    places: *mut u16,
    ids: u16,
    list: *mut u32,
    room: u16,
) -> *mut Set {
    let title = TITLE.get().unwrap();
    unsafe {
        let opened = (title.open)(set, places, ids, list, room);
        ENTRIES.with(|entries| {
            let mut entries = entries.0.borrow_mut();
            entries.clear();
            AT.set(0);
            let free =
                held(HELD).read() != 0 || (held(LISTED).read() == 0 && held(SHARED).read() == 0);
            if free {
                gather(base(), &mut entries);
            }
        });
        opened
    }
}

unsafe fn keep(set: *mut Set, id: u32) {
    unsafe {
        let set = &mut *set;
        let place = set.places.add(id as usize & 0xffff);
        let known = u32::from(place.read());
        if known < set.count && set.held.add(known as usize).read() == id {
            return;
        }
        if set.count < set.room {
            place.write(set.count as u16);
            set.held.add(set.count as usize).write(id);
            set.count += 1;
        }
    }
}

unsafe extern "win64" fn visit(set: *const *mut Set, body: *mut u8) {
    let at = AT.get();
    let known = ENTRIES.with(|entries| entries.0.borrow().get(at).copied());
    unsafe {
        match known {
            Some((other, id)) if other == body.addr() => {
                AT.set(at + 1);
                if id != NONE {
                    keep(set.read(), id as u32);
                }
            }
            _ => (TITLE.get().unwrap().visit)(set, body),
        }
    }
}

static LAST: [AtomicU16; 1 << 16] = [const { AtomicU16::new(0) }; 1 << 16];
static LAST_POOL: AtomicUsize = AtomicUsize::new(0);

unsafe fn walk<const WHOLE: bool>(base: usize) {
    unsafe {
        let world: usize = read(base + WORLD);
        let pool: usize = read(world + POOL);
        let table: usize = read(world + 0x28);
        let known = LAST_POOL.swap(pool, Ordering::Relaxed) == pool;
        let guess = |i: usize| match LAST[i & 0xffff].load(Ordering::Relaxed) {
            0 => None,
            pair if known => Some(pool + usize::from(pair) * PAIR),
            _ => None,
        };
        for i in 0..PAIRS_FAR {
            if let Some(pair) = guess(i) {
                fetch(pair + NEXT);
                if WHOLE {
                    fetch(pair);
                }
            }
        }
        let room: u32 = read(world + ROOM);
        let mut pair: u16 = read(world + FIRST);
        let mut i = 0;
        while pair != 0 && u32::from(pair) < room && i < LAST.len() - 1 {
            if let Some(far) = guess(i + PAIRS_FAR) {
                fetch(far + NEXT);
                if WHOLE {
                    fetch(far);
                }
            }
            if WHOLE && let Some(near) = guess(i + PAIRS_NEAR) {
                let contacts: usize = read(near + 8);
                if contacts != 0 {
                    fetch(contacts);
                    fetch(contacts.wrapping_add(0x80));
                    for side in [0, 4] {
                        let handle: u16 = read(near + side);
                        fetch(table + usize::from(handle) * 16);
                    }
                }
            }
            if LAST[i].load(Ordering::Relaxed) != pair {
                LAST[i].store(pair, Ordering::Relaxed);
            }
            pair = read(pool + usize::from(pair) * PAIR + NEXT);
            i += 1;
        }
        LAST[i].store(0, Ordering::Relaxed);
    }
}

unsafe extern "win64" fn collect(islands: *mut u8, all: u8) {
    let title = TITLE.get().unwrap();
    unsafe {
        walk::<true>(base());
        (title.collect)(islands, all);
    }
}

static LISTED_PAIRS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn list(world: *mut u8) {
    unsafe {
        walk::<false>(base());
        std::mem::transmute::<usize, Lock>(LISTED_PAIRS.load(Ordering::Acquire))(world);
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let same = unchanged(
        0x1198cd0,
        0x1199382,
        "5f7d503550705a1ac35bb8ba5b5593b7fbb871340cea7690e7d91811a3ec778a",
    ) && unchanged(
        0x4453190,
        0x4453506,
        "6d1109ac60521ad269a2e723c3935e7bc9183b35b90f8d957fa6f6a249d651c3",
    ) && unchanged(
        0x527dee0,
        0x527df3f,
        "4de5059bff33f9ac3adf7a5e42a9af944108eb4fff121cbdb510ac42075ee7f1",
    ) && unchanged(
        0x958260,
        0x9582ef,
        "2a923c58d17517194912fa3a772a5e0f764a9a47e63752307a57cc7bf33a0efd",
    ) && unchanged(
        0x4bada60,
        0x4bae034,
        "065bf1e4ccd5aebb072fe2a19293f5cfb677203410d30998c77c9a3af1c8cd3b",
    ) && unchanged(
        0x5188740,
        0x5188845,
        "bd6cf59444037005fe7aa706e35cbe071e5bacf56b359d2845e164eac73e1a2c",
    );
    if !same {
        crate::log::warn!("body: keeping the title's awake bodies, instructions differ");
        return Ok(());
    }
    let base = base();
    let functions = unsafe {
        Functions {
            open: std::mem::transmute::<usize, Open>(base + 0x527_dee0),
            visit: std::mem::transmute::<usize, Visit>(base + 0x445_3190),
            lock: std::mem::transmute::<usize, Lock>(base + 0x4b40),
            unlock: std::mem::transmute::<usize, Lock>(base + 0x4d9_dab0),
            collect: std::mem::transmute::<usize, Collect>(base + 0x4ba_da60),
        }
    };
    if TITLE.set(functions).is_err() {
        return Ok(());
    }
    let visit = visit as *const () as usize;
    if place(
        "awake bodies",
        &[],
        &[
            call(
                "awake_set",
                0x1198d66,
                0x527dee0,
                open as *const () as usize,
            ),
            call("awake_moved", 0x1198dc9, 0x4453190, visit),
            call("awake_body", 0x1198e28, 0x4453190, visit),
            call(
                "contacts",
                0x9582c4,
                0x4bada60,
                collect as *const () as usize,
            ),
        ],
    )? {
        over(
            "pair list",
            0x518_8740,
            &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
            &[],
            list as *const () as usize,
            &LISTED_PAIRS,
        );
    }
    Ok(())
}
