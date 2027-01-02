use super::skim::Lens;
use super::{List, NOBODY, Pool, Shares, fan, part};
use crate::jobs::image::{Code, base, call, fetch, global, place, read, same, title, write};
use crate::patching::replace::ReplaceError;
use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicU32, Ordering};

static CROWD: AtomicU32 = AtomicU32::new(4096);

const JOB: usize = 0x3e5_8780;
const PIECE: u32 = 640;
const PIECES: u32 = 8;
const SKIMMED: u32 = 2560;
const AHEAD: u32 = 12;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Spot([f32; 4]);

type Sweep = unsafe extern "win64" fn();
type Place = unsafe extern "win64" fn(*mut u64, usize, *const Spot) -> *mut u64;
type Range = unsafe extern "win64" fn(usize, *mut f32, *mut f32);
type Covered = unsafe extern "win64" fn(*const Spot) -> u8;
type Paused = unsafe extern "win64" fn() -> u8;
type Order = unsafe extern "win64" fn(usize, usize, usize);
type Moment = unsafe extern "win64" fn(*mut [usize; 4]) -> usize;
type Past = unsafe extern "win64" fn(usize) -> u8;

const LOST: usize = 0;
pub(super) const NEARER: usize = 1;
pub(super) const FARTHER: usize = 2;
const HIDDEN: usize = 0;
const WAITING: usize = 1;
const LIT: usize = 2;

const HANDLES: [(usize, u32); 3] = [
    (0x98d_fa58, 0x100),
    (0x98d_da38, 0x400),
    (0x98d_ea48, 0x400),
];
const PLACED: [(usize, u32); 3] = [
    (0x98d_ba28, 0x400),
    (0x98d_7a08, 0x400),
    (0x98d_9a18, 0x400),
];

#[derive(Default)]
pub(super) struct Found {
    handles: [Vec<u32>; 3],
    placed: [Vec<u64>; 3],
    late: Vec<Late>,
    pub(super) live: u32,
}

struct Late {
    slot: u32,
    handles: [u32; 3],
    placed: [u32; 3],
}

impl Found {
    fn clear(&mut self) {
        self.handles.iter_mut().for_each(Vec::clear);
        self.placed.iter_mut().for_each(Vec::clear);
        self.late.clear();
        self.live = 0;
    }

    #[inline(always)]
    pub(super) fn handle(&mut self, list: usize, handle: u32) {
        self.handles[list].push(handle);
    }

    pub(super) fn postpone(&mut self, slot: u32) {
        self.late.push(Late {
            slot,
            handles: self.handles.each_ref().map(|list| list.len() as u32),
            placed: self.placed.each_ref().map(|list| list.len() as u32),
        });
    }

    unsafe fn publish(&self, from: &mut ([u32; 3], [u32; 3]), to: ([u32; 3], [u32; 3])) {
        for (i, &(at, room)) in HANDLES.iter().enumerate() {
            let items = &self.handles[i][from.0[i] as usize..to.0[i] as usize];
            unsafe { list(at, room).append(items) };
        }
        for (i, &(at, room)) in PLACED.iter().enumerate() {
            let items = &self.placed[i][from.1[i] as usize..to.1[i] as usize];
            unsafe { list(at, room).append(items) };
        }
        *from = to;
    }

    fn lengths(&self) -> ([u32; 3], [u32; 3]) {
        (
            self.handles.each_ref().map(|list| list.len() as u32),
            self.placed.each_ref().map(|list| list.len() as u32),
        )
    }
}

fn list(at: usize, room: u32) -> List {
    let at = base() + at;
    List {
        at,
        own: at + 0x10,
        room,
    }
}

pub(super) struct Scene {
    pub(super) pool: Pool,
    links: usize,
    groups: usize,
    eye: Spot,
    pub(super) margin: f32,
    near: f32,
    pub(super) clears: bool,
    pub(super) hides: bool,
    pub(super) waits: bool,
}

impl Scene {
    unsafe fn now() -> Self {
        unsafe {
            Self {
                pool: Pool::at(global(0x98d_79a8)),
                links: global(0x98f_1478),
                groups: read(global::<usize>(0xab5_d000) + 0x2938),
                eye: global(0x98d_79d0),
                margin: global(0x615_a7f8),
                near: global(0x615_a2d0),
                clears: global::<u8>(0x98d_79ba) == 1,
                hides: global::<u8>(0x98d_79bb) == 1,
                waits: global::<u8>(0x6c5_b04e) == 1,
            }
        }
    }

    #[inline(always)]
    unsafe fn shown(&self, item: usize) -> bool {
        unsafe {
            let group = read::<u16>(item + 2);
            group == u16::MAX || read::<u32>(self.groups + usize::from(group) * 4) & 1 != 0
        }
    }

    #[inline(always)]
    unsafe fn carried(&self, owner: u32) -> bool {
        unsafe {
            let slot = owner & NOBODY;
            if slot == NOBODY {
                return false;
            }
            let pool = global::<usize>(0xabb_e7c0 + (owner >> 17 & 31) as usize * 8);
            if pool == 0 {
                return false;
            }
            let pool = Pool::at(pool);
            pool.mark(slot) >> 17 & 0x3ff == owner >> 22 && pool.holds(slot) && pool.items != 0
        }
    }

    #[inline(always)]
    pub(super) unsafe fn linked(&self, item: usize) -> bool {
        unsafe {
            let link = read::<u32>(item + 8);
            if link == NOBODY {
                return false;
            }
            let pool = Pool::at(self.links);
            link ^ pool.mark(link) <= NOBODY && pool.holds(link) && pool.items != 0
        }
    }

    #[inline(always)]
    pub(super) unsafe fn unbound(item: usize) -> bool {
        unsafe { read::<u16>(item + 0x1c) == u16::MAX || read::<u16>(item + 0x1e) == u16::MAX }
    }

    #[inline(always)]
    unsafe fn place(&self, item: usize) -> u64 {
        let mut placed = 0;
        unsafe { title::<Place>(0x4e3_bcb0)(&mut placed, item, &self.eye) };
        placed
    }

    #[inline(always)]
    pub(super) unsafe fn range(item: usize) -> (f32, f32) {
        let (mut distance, mut reach) = (0.0, 0.0);
        unsafe { title::<Range>(0x4dd_2150)(item, &mut distance, &mut reach) };
        (distance, reach)
    }

    unsafe fn dropped(&self, item: usize, distance: f32, paused: &OnceCell<bool>) -> bool {
        unsafe {
            if self.linked(item) {
                if read::<u32>(item + 0x14) != 0 {
                    return true;
                }
            } else if Self::unbound(item) || self.near > distance {
                return true;
            }
            let paused = *paused.get_or_init(|| title::<Paused>(0x4f8_62f0)() != 0);
            if paused {
                return true;
            }
            if !(self.near > distance) || self.shown(item) {
                return false;
            }
            title::<Covered>(0x3e5_8650)(&read::<Spot>(item + 0x20)) != 0
        }
    }

    pub(super) unsafe fn judge(
        &self,
        slot: u32,
        found: &mut Found,
        paused: &OnceCell<bool>,
        alone: bool,
    ) -> bool {
        unsafe {
            let item = self.pool.item(slot);
            let handle = || self.pool.mark(slot) & !NOBODY | slot & NOBODY;
            let owner = read::<u32>(item + 0xc);
            if owner != NOBODY && !self.carried(owner) {
                found.handles[LOST].push(handle());
                return true;
            }
            if self.clears && read::<i8>(item + 0x14) < 0 && self.shown(item) {
                write(item + 0x14, 0u32);
            }
            if self.hides && read::<i8>(item + 0x14) >= 0 && !self.shown(item) {
                write(item, read::<u8>(item) | 0x20);
            }
            let state = read::<u8>(item);
            let lit = state & 2 == 0 && (state & 0x10 != 0 || read::<u32>(item + 0x18) != 0);
            if !alone && state & 0x40 != 0 {
                let waiting = || {
                    self.waits
                        && read::<u32>(item + 0x14) == 0
                        && Self::unbound(item)
                        && !self.linked(item)
                };
                let placed = state & 0x20 != 0 || lit || waiting();
                if placed && read::<u8>(read::<usize>(item + 0x40) + 0x13) & 1 != 0 {
                    return false;
                }
            }
            if state & 0x20 != 0 {
                let placed = self.place(item);
                if self.dropped(item, f32::from_bits((placed >> 32) as u32), paused) {
                    found.placed[HIDDEN].push(placed);
                    return true;
                }
            }
            if self.linked(item) {
                let (distance, reach) = Self::range(item);
                if distance > self.margin + reach {
                    found.handles[FARTHER].push(handle());
                }
            } else if Self::unbound(item) {
                if read::<u32>(item + 0x14) == 0 && self.waits {
                    found.placed[WAITING].push(self.place(item));
                }
            } else {
                let (distance, reach) = Self::range(item);
                if reach >= distance {
                    found.handles[NEARER].push(handle());
                }
            }
            if lit {
                found.placed[LIT].push(self.place(item));
            }
            true
        }
    }

    unsafe fn walk(&self, first: u32, end: u32, found: &mut Found) {
        let paused = OnceCell::new();
        let limit = self.pool.size;
        unsafe {
            for slot in first..end {
                let ahead = slot + AHEAD;
                if ahead < limit && self.pool.holds(ahead) {
                    let item = self.pool.item(ahead);
                    fetch(item);
                    fetch(item + 0x2c);
                }
                if !self.pool.holds(slot) {
                    continue;
                }
                found.live += 1;
                if !self.judge(slot, found, &paused, false) {
                    found.postpone(slot);
                }
            }
        }
    }

    unsafe fn order(count: usize, list: usize, order: usize) {
        unsafe {
            let limit = global::<u32>(0x98d_79c0);
            if global::<u32>(count) <= limit {
                let mut moment = [0usize; 4];
                title::<Moment>(0x4da_3570)(&mut moment);
                if title::<Past>(0x4da_3550)(moment[1]) == 0 {
                    return;
                }
            }
            let count = global::<u32>(count) as usize;
            let items = global::<usize>(list);
            title::<Order>(order)(items, items + count * 8, count);
        }
    }
}

thread_local! {
    static SPACE: RefCell<Shares<Found>> = RefCell::default();
}

unsafe fn split() -> (u32, u32) {
    unsafe {
        let scene = Scene::now();
        let size = scene.pool.size;
        let lens = if skims() && size <= NOBODY {
            Lens::now()
        } else {
            None
        };
        let piece = if lens.is_some() { SKIMMED } else { PIECE };
        let pieces = (CROWD.load(Ordering::Relaxed) / piece).clamp(1, PIECES);
        SPACE.with_borrow_mut(|shares| {
            shares.fit(pieces + 1);
            let shares = &*shares;
            fan(pieces, &|piece| {
                let found = shares.own(piece);
                found.clear();
                let (first, end) = part(size, piece, pieces);
                match &lens {
                    Some(lens) => scene.skim(first, end, found, lens),
                    None => scene.walk(first, end, found),
                }
            });
            let alone = shares.own(pieces);
            let paused = OnceCell::new();
            let (mut live, mut late) = (0, 0);
            for piece in 0..pieces {
                let found = shares.own(piece);
                let mut done = Default::default();
                for stop in &found.late {
                    found.publish(&mut done, (stop.handles, stop.placed));
                    alone.clear();
                    scene.judge(stop.slot, alone, &paused, true);
                    alone.publish(&mut Default::default(), alone.lengths());
                }
                found.publish(&mut done, found.lengths());
                live += found.live;
                late += found.late.len() as u32;
            }
            CROWD.store(live, Ordering::Relaxed);
            Scene::order(0x98d_7a0c, 0x98d_7a10, 0x17f_ed20);
            Scene::order(0x98d_9a1c, 0x98d_9a20, 0x3e5_8f90);
            (live, late)
        })
    }
}

fn skims() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

unsafe extern "win64" fn sweep() {
    unsafe {
        if global::<u32>(0xab5_6fa4) == 0 {
            split();
        } else {
            title::<Sweep>(JOB)();
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let known = [
        Code(
            0x3e58780,
            0x3e588ba,
            "13c95d27403b10f2a39a841521a10546d8d13f757366ed83c2cbbc8b0128a9c4",
        ),
        Code(
            0x3e588c2,
            0x3e58f90,
            "296624b6593206ca2811447d47520638e40d0ce203959ae0f2de9ff5ce879e49",
        ),
        Code(
            0x4dd2150,
            0x4dd2289,
            "bce5aa85c6f0a64df1da1652c7b51ca54947594bafec469145939b4aeeb61595",
        ),
        Code(
            0x4e3bcb0,
            0x4e3be30,
            "32a35b72c3bcb15373530979b79c6c45f5b8b22425b39d8818b1264b600ec50f",
        ),
    ];
    let with = sweep as *const () as usize;
    if same("decal sweep", &known) {
        place(
            "sweeps_decals",
            &[],
            &[call("sweeps_decals", 0x22a_2c84, JOB, with)],
        )?;
    }
    Ok(())
}
