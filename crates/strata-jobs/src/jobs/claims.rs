use super::image::unchanged;
use crate::patching::replace::{Call, ReplaceError, replace_all};
use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const CELL: usize = 0x70;
const LIST: usize = 0x918_7c80;
const ROOM: usize = 64;
const SHOWN: usize = 2048;
const SIGHTS: usize = 256;
const FOREIGN: u32 = u32::MAX;

type Whole = unsafe extern "win64" fn();
type View = unsafe extern "win64" fn() -> usize;
type Refresh = unsafe extern "win64" fn(usize);
type Seen = unsafe extern "win64" fn(*const Sphere, usize) -> bool;
type Lock = unsafe extern "win64" fn(usize);

#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Sphere([f32; 4]);

struct State {
    moved: u32,
    cells: [u32; ROOM],
    list: usize,
    used: [u32; 2],
    keys: [u32; SHOWN],
    merged: [(u32, u16); SHOWN],
    seen: [u64; 1024],
}

struct Locked(UnsafeCell<State>);

unsafe impl Sync for Locked {}

struct Title {
    base: usize,
    whole: Whole,
    view: View,
    refresh: Refresh,
    seen: Seen,
    shown: View,
    lock: Lock,
    unlock: Lock,
}

static TITLE: OnceLock<Title> = OnceLock::new();
static STATE: Locked = Locked(UnsafeCell::new(State {
    moved: 0,
    cells: [0; ROOM],
    list: 0,
    used: [0; 2],
    keys: [0; SHOWN],
    merged: [(0, 0); SHOWN],
    seen: [0; 1024],
}));

const CODE: [(usize, usize, &str); 10] = [
    (
        0x26_bb10,
        0x26_bb97,
        "8dac660b56a0018e1782da8938807d96c273f36b89d2c4b270035b1cc85f152c",
    ),
    (
        0x512_f1d0,
        0x512_f273,
        "6810564a4b767d7f2eaf2dfbd8b2eb9cee9fd203f7e746011548337b0cf85baa",
    ),
    (
        0x512_eb10,
        0x512_ed95,
        "c72cfb2bce5f397da6129ed53304e7866a236804eb8f6c032845db19a6a63eaf",
    ),
    (
        0x512_eda0,
        0x512_edd6,
        "73e3813f06dbf7753cc568cb5f75fe24f7821f4d2fa842f40b3b9bfbc7951f75",
    ),
    (
        0x512_ede0,
        0x512_ee61,
        "d26e68806ec1ff6adcb59ef65637885fa2e1082e365574c60870eb35a4dce0f7",
    ),
    (
        0x512_eff0,
        0x512_f12d,
        "3351fae80590e6af9bb14e8ff93070c30c1160b17ed8d4dbbf8c6a383a82c91d",
    ),
    (
        0x512_f130,
        0x512_f1cf,
        "69f48ae09813ae1f82f4f7e2a0a4f1872be3e2a0e1af5801a48c0b0543ff189e",
    ),
    (
        0x4b40,
        0x4c06,
        "ceef70172855630f3ee6c02f66107cb288a747ebaab4b0c8967c7ebfa0090408",
    ),
    (
        0x4d9_dab0,
        0x4d9_dae3,
        "c9108c79d650a1d29d1b276c1ed578e7cc001c7144ad1943c2dff66cbfe3f74e",
    ),
    (
        0x3a0_eb30,
        0x3a0_eb35,
        "45f861b822eecc9ad8ce42d98c33107176b72a2f49dda12f26eb5cffdc3ff680",
    ),
];

#[inline(always)]
unsafe fn read<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_volatile() }
}

#[inline(always)]
unsafe fn bits<'a>(at: usize) -> &'a AtomicU32 {
    unsafe { &*(at as *const AtomicU32) }
}

#[derive(Clone, Copy)]
struct Sight {
    cell: u32,
    object: u16,
    side: u8,
    fresh: bool,
}

struct Found {
    moved: [(u32, Sphere); ROOM],
    moves: usize,
    sights: [Sight; SIGHTS],
    seen: usize,
}

impl Found {
    fn new() -> Self {
        let none = Sight {
            cell: 0,
            object: 0,
            side: 0,
            fresh: false,
        };
        Self {
            moved: [(0, Sphere([0.0; 4])); ROOM],
            moves: 0,
            sights: [none; SIGHTS],
            seen: 0,
        }
    }

    #[inline(always)]
    fn moved(&mut self, cell: u32, sphere: Sphere) {
        if self.moves < ROOM {
            self.moved[self.moves] = (cell, sphere);
            self.moves += 1;
        }
    }

    unsafe fn look(&mut self, title: &Title, index: u32, cell: usize, view: usize, shown: usize) {
        unsafe {
            let base = title.base;
            let mut node = read::<usize>(cell + 0x50);
            while node != 0 {
                let object = read::<usize>(node);
                node = read(node + 8);
                let first = read::<usize>(base + 0xab4_e8a0);
                let slot = ((object.wrapping_sub(first) >> 5) as u32).wrapping_mul(0x38e3_8e39);
                let limit = read::<u32>(base + 0xab4_e8c0);
                let slot = if limit <= slot { 0xffff } else { slot as u16 };
                let marks = read::<usize>(base + 0xab5_0a10);
                let bit = 1u32 << (slot & 31);
                let mark = bits(marks + usize::from(slot >> 5) * 4);
                let fresh = mark.load(Ordering::Relaxed) & bit == 0
                    && mark.fetch_or(bit, Ordering::SeqCst) & bit == 0;
                let solid = read::<f32>(object + 0xdc) > 0.0;
                if !solid || !(title.seen)((object + 0xd0) as *const Sphere, view) {
                    continue;
                }
                let (over, under) = (read::<f32>(object + 0xac), read::<f32>(object + 0xb0));
                let ahead = under != 0.0 && over / under > 0.0;
                if self.seen == SIGHTS {
                    self.join(title, shown);
                }
                self.sights[self.seen] = Sight {
                    cell: index,
                    object: slot,
                    side: u8::from(!ahead),
                    fresh,
                };
                self.seen += 1;
            }
        }
    }

    unsafe fn join(&mut self, title: &Title, shown: usize) {
        if self.moves == 0 && self.seen == 0 {
            return;
        }
        let list = title.base + LIST;
        unsafe {
            (title.lock)(list);
            let state = &mut *STATE.0.get();
            state.moved(list, &self.moved[..self.moves]);
            if state.list != shown {
                state.list = shown;
                state.used = [FOREIGN; 2];
            }
            for side in 0..2 {
                state.shown(side, &self.sights[..self.seen]);
            }
            (title.unlock)(list);
        }
        self.moves = 0;
        self.seen = 0;
    }
}

impl State {
    unsafe fn moved(&mut self, list: usize, held: &[(u32, Sphere)]) {
        if held.is_empty() {
            return;
        }
        unsafe {
            let used = (list + 0x24) as *mut u32;
            let row = |at: usize| (list + 0x30 + at * 32) as *mut Sphere;
            let write = |at: usize, sphere: Sphere| {
                row(at).write(sphere);
                row(at)
                    .add(1)
                    .cast::<f32>()
                    .write(sphere.0[3] * sphere.0[3]);
                row(at).add(1).cast::<u32>().add(1).write(u32::MAX);
            };
            let before = used.read() as usize;
            if before == 0 {
                self.moved = 0;
            }
            if self.moved as usize != before {
                let free = ROOM.saturating_sub(before).min(held.len());
                for (at, &(_, sphere)) in held[..free].iter().enumerate() {
                    write(before + at, sphere);
                }
                used.write((before + free) as u32);
                self.moved = FOREIGN;
                return;
            }
            let (mut old, mut new) = (before, held.len());
            let whole = old + new;
            for at in (0..whole).rev() {
                let keep = new == 0 || old > 0 && self.cells[old - 1] > held[new - 1].0;
                let (cell, sphere) = if keep {
                    old -= 1;
                    (self.cells[old], row(old).read())
                } else {
                    new -= 1;
                    held[new]
                };
                if at < ROOM {
                    self.cells[at] = cell;
                    write(at, sphere);
                }
            }
            self.moved = whole.min(ROOM) as u32;
            used.write(self.moved);
        }
    }

    unsafe fn shown(&mut self, side: usize, sights: &[Sight]) {
        let mine = || {
            sights
                .iter()
                .filter(|sight| usize::from(sight.side) == side)
        };
        let more = mine().count();
        if more == 0 {
            return;
        }
        let slot = |at: usize| {
            if side == 0 {
                at
            } else {
                (SHOWN - 1).wrapping_sub(at)
            }
        };
        unsafe {
            let count = bits(self.list + side * 4);
            let row = |at: usize| ((self.list + 8) as *mut u16).wrapping_add(slot(at));
            let before = count.load(Ordering::SeqCst) as usize;
            if before == 0 {
                self.used[side] = 0;
            }
            let other = bits(self.list + (side ^ 1) * 4).load(Ordering::SeqCst) as usize;
            if self.used[side] as usize != before || before + other + more > SHOWN {
                for sight in mine().filter(|sight| sight.fresh) {
                    row(count.fetch_add(1, Ordering::SeqCst) as usize).write(sight.object);
                }
                self.used[side] = FOREIGN;
                return;
            }
            let mut new = mine().peekable();
            let (mut old, mut out) = (0, 0);
            loop {
                let held = (old < before).then(|| self.keys[slot(old)]);
                let next = match (held, new.peek()) {
                    (None, None) => break,
                    (Some(cell), sight) if sight.is_none_or(|sight| cell <= sight.cell) => {
                        old += 1;
                        (cell, row(old - 1).read())
                    }
                    _ => {
                        let sight = new.next().unwrap();
                        (sight.cell, sight.object)
                    }
                };
                let (word, bit) = (usize::from(next.1 >> 6), 1u64 << (next.1 & 63));
                if self.seen[word] & bit == 0 {
                    self.seen[word] |= bit;
                    self.merged[out] = next;
                    out += 1;
                }
            }
            let start = count.fetch_add((out - before) as u32, Ordering::SeqCst) as usize;
            for (at, &(cell, object)) in self.merged[..out].iter().enumerate() {
                self.seen[usize::from(object >> 6)] = 0;
                let at = if at < before { at } else { start + at - before };
                row(at).write(object);
                self.keys[slot(at) & (SHOWN - 1)] = cell;
            }
            self.used[side] = if start == before { out as u32 } else { FOREIGN };
        }
    }
}

unsafe fn walk(title: &Title) {
    unsafe {
        let base = title.base;
        let view = (title.view)();
        let shown = (title.shown)();
        let capacity = read::<u32>(base + 0xab4_e880) as usize;
        let words = capacity.div_ceil(32);
        let claimed = read::<usize>(base + 0xab5_51a0);
        let mut found = Found::new();
        for word in 0..words {
            let taken = bits(claimed + word * 4);
            loop {
                let live = read::<u32>(read::<usize>(base + 0xab4_e868) + word * 4);
                let open = live & !taken.load(Ordering::Relaxed);
                if open == 0 {
                    break;
                }
                let mut mine = open & !taken.fetch_or(open, Ordering::AcqRel);
                while mine != 0 {
                    let bit = mine.trailing_zeros();
                    mine &= mine - 1;
                    let index = word * 32 + bit as usize;
                    let cell = read::<usize>(base + 0xab4_e860) + index * CELL;
                    if read::<u32>(cell + 0x60) == 0 {
                        if index < capacity {
                            let at = word * 4;
                            bits(read::<usize>(base + 0xab4_e868) + at)
                                .fetch_and(!(1 << bit), Ordering::SeqCst);
                            bits(read::<usize>(base + 0xab4_e870) + at)
                                .fetch_or(1 << bit, Ordering::SeqCst);
                        }
                        continue;
                    }
                    if read::<u8>(cell + 0x68) & 1 != 0 {
                        (title.refresh)(cell);
                        found.moved(index as u32, read(cell + 0x20));
                    }
                    let sphere = read::<Sphere>(cell + 0x20);
                    if (title.seen)(&sphere, view) {
                        found.look(title, index as u32, cell, view, shown);
                    }
                }
            }
        }
        found.join(title, shown);
    }
}

unsafe extern "win64" fn claim() {
    let title = TITLE.get().unwrap();
    unsafe {
        let special = [0xabb_e2e0, 0x744_6278, 0xabb_e2e1];
        let room = read::<u32>(title.base + LIST + 0x20) as usize;
        if room != ROOM || special.iter().any(|at| read::<u8>(title.base + at) != 0) {
            (title.whole)();
        } else {
            walk(title);
        }
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let same = |&(start, end, expected): &(usize, usize, &str)| unchanged(start, end, expected);
    if !CODE.iter().all(same) {
        crate::log::warn!("cell claims: keeping the title's own");
        return Ok(());
    }
    let title = unsafe {
        Title {
            base,
            whole: std::mem::transmute::<usize, Whole>(base + 0x512_eb10),
            view: std::mem::transmute::<usize, View>(base + 0x512_f130),
            refresh: std::mem::transmute::<usize, Refresh>(base + 0x512_eda0),
            seen: std::mem::transmute::<usize, Seen>(base + 0x512_ede0),
            shown: std::mem::transmute::<usize, View>(base + 0x512_f1d0),
            lock: std::mem::transmute::<usize, Lock>(base + 0x4b40),
            unlock: std::mem::transmute::<usize, Lock>(base + 0x4d9_dab0),
        }
    };
    if TITLE.set(title).is_err() {
        return Ok(());
    }
    let [a, b, c, d] = (0x3a0_eb30i32 - 0x3a0_e779 - 5).to_le_bytes();
    let call = Call {
        name: "cell_claims",
        at: base + 0x3a0_e779,
        expected: [0xe8, a, b, c, d],
        with: claim as *const () as usize,
    };
    match unsafe { replace_all(&[], &[call]) } {
        Ok(_) => Ok(()),
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            crate::log::warn!(%error, "cell claims: keeping the title's own");
            Ok(())
        }
    }
}
