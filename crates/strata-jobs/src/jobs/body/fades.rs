use super::view::Seen;
use crate::jobs::herds::{self, Column, follow, peek};
use crate::jobs::image::{base, call, fetch, fetch_owned, place, read, unchanged};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::*;
use std::hint::select_unpredictable;
use std::mem::MaybeUninit;
use std::sync::OnceLock;

const PIECE: u32 = 256;
const FAR: usize = 14;
const NEAR: usize = 6;

const LINKS: usize = 0x60;
const SCRIPTS: usize = 0x78;
const SPACES: usize = 0x44;
const LISTED: usize = 4;

const KINDS: usize = 16;
const IDLE: usize = 0x140 / 8;

const MASKED: usize = 0x999_e580;
const DRAWN: usize = 0xa9e_c948;
const GROUP: usize = 0x110;

type Fade = unsafe extern "win64" fn(*mut u8, *mut u64, u64, u64, u8, u8, u8);
type Lock = unsafe extern "win64" fn();
type Mark = unsafe extern "win64" fn(*mut u8, *mut u64, u64, u32, u8);

struct Functions {
    fade: Fade,
    lock: Lock,
    unlock: Lock,
}

static TITLE: OnceLock<Functions> = OnceLock::new();

impl Functions {
    #[inline(always)]
    unsafe fn global<T: Copy>(&self, at: usize) -> T {
        unsafe { ((base() + at) as *const T).read_volatile() }
    }
}

struct Masks {
    items: usize,
    stride: usize,
    marks: usize,
    last: u32,
    groups: usize,
}

impl Masks {
    unsafe fn now(title: &Functions) -> Self {
        unsafe {
            let pool: usize = title.global(DRAWN);
            Self {
                items: read(pool),
                stride: read::<u32>(pool + 8).max(1) as usize,
                marks: read(pool + 0x28),
                last: title.global::<u32>(MASKED).wrapping_sub(1),
                groups: title.global(MASKED + 8),
            }
        }
    }

    #[inline(always)]
    unsafe fn mark(&self, own: usize) -> Option<usize> {
        if unsafe { read::<u8>(own + 0xb4) } & 0x3e != 8 || self.last == u32::MAX {
            return None;
        }
        let index = own.wrapping_sub(self.items) / self.stride & 0x1_ffff;
        Some(self.marks + index * 4)
    }

    #[inline(always)]
    unsafe fn group(&self, mark: usize) -> Group {
        let index = (mark - self.marks) as u32 / 4;
        let key = unsafe { read::<u32>(mark) } & 0xfffe_0000 | index;
        let hash = (key ^ key >> 16).wrapping_mul(0x85eb_ca6b);
        let hash = (hash ^ hash >> 13).wrapping_mul(0xc2b2_ae35);
        let hash = hash ^ hash >> 16;
        Group {
            at: self.groups + (hash >> 7 & self.last) as usize * GROUP,
            key,
            tag: hash as u8 & 0x7f,
            same: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Group {
    at: usize,
    key: u32,
    tag: u8,
    same: u16,
}

impl Group {
    #[inline(always)]
    unsafe fn search(&mut self) {
        self.same = unsafe {
            let tags = _mm_loadu_si128(self.at as *const __m128i);
            _mm_movemask_epi8(_mm_cmpeq_epi8(tags, _mm_set1_epi8(self.tag as i8))) as u16
        };
    }

    #[inline(always)]
    fn each(&self, visit: impl Fn(usize)) {
        let mut same = self.same;
        while same != 0 {
            visit(self.at + 0x10 + same.trailing_zeros() as usize * 16);
            same &= same - 1;
        }
    }
}

#[repr(C, align(64))]
struct Idle([usize; IDLE]);

const BLOCK: usize = 16;
const BLOCKS: usize = 4;

struct Kept<T>([MaybeUninit<T>; BLOCK], usize);

impl<T: Copy> Kept<T> {
    const NONE: Self = Self([const { MaybeUninit::uninit() }; BLOCK], 0);

    #[inline(always)]
    fn push(&mut self, item: T, keep: bool) {
        self.0[self.1 % BLOCK].write(item);
        self.1 += usize::from(keep);
    }

    #[inline(always)]
    fn list(&self) -> &[T] {
        unsafe { self.0[..self.1].assume_init_ref() }
    }

    #[inline(always)]
    fn list_mut(&mut self) -> &mut [T] {
        unsafe { self.0[..self.1].assume_init_mut() }
    }
}

#[derive(Clone, Copy)]
struct Pair {
    first: usize,
    second: usize,
}

struct Follows {
    clears: Kept<usize>,
    scripted: Kept<Pair>,
    linked: Kept<Pair>,
    masked: Kept<Group>,
}

struct Ahead {
    list: *const Seen,
    count: usize,
    masks: Masks,
    columns: [[Column; 2]; KINDS],
    idle: Idle,
    blocks: [Follows; BLOCKS],
}

impl Ahead {
    unsafe fn new(title: &Functions, list: *const Seen, count: usize) -> Self {
        unsafe {
            Self {
                list,
                count,
                masks: Masks::now(title),
                columns: [[Column::default(); 2]; KINDS],
                idle: Idle([0; IDLE]),
                blocks: [const {
                    Follows {
                        clears: Kept::NONE,
                        scripted: Kept::NONE,
                        linked: Kept::NONE,
                        masked: Kept::NONE,
                    }
                }; BLOCKS],
            }
        }
    }

    unsafe fn fill(&mut self) {
        let idle = self.idle.0.as_ptr().addr();
        for field in [0x20, 0x28, 0x80] {
            self.idle.0[field / 8] = idle;
        }
        self.columns = [[Column::only(idle); 2]; KINDS];
        unsafe {
            self.columns[2] = [Column::of(2, SCRIPTS), Column::of(2, SPACES)];
            self.columns[4][0] = Column::of(4, LINKS);
            self.first(0);
            self.first(1);
            self.reach(0);
            self.reach(1);
            self.open(0);
            self.search(0);
        }
    }

    #[inline(always)]
    unsafe fn step(&mut self, at: usize) {
        if at.is_multiple_of(BLOCK / 2) {
            unsafe { self.turn(at / BLOCK, at.is_multiple_of(BLOCK)) };
        }
    }

    unsafe fn turn(&mut self, block: usize, whole: bool) {
        unsafe {
            if whole {
                self.first(block + 2);
                self.open(block + 1);
                self.finish(block);
            } else {
                self.reach(block + 2);
                self.search(block + 1);
            }
        }
    }

    #[inline(always)]
    fn owns(&self, block: usize) -> impl Iterator<Item = usize> + use<> {
        let from = (block * BLOCK).min(self.count);
        let to = (from + BLOCK).min(self.count);
        let seen = unsafe { std::slice::from_raw_parts(self.list.add(from), to - from) };
        let idle = self.idle.0.as_ptr().addr();
        seen.iter().map(move |seen| {
            let own = select_unpredictable(seen.flags & 1 == 0, 0, seen.entity.addr());
            select_unpredictable(own == 0, idle, own)
        })
    }

    unsafe fn first(&self, block: usize) {
        for own in self.owns(block) {
            fetch(own + 0x20);
            fetch(own + 0x30);
            fetch_owned(own + 0x80);
            fetch_owned(own + 0xb4);
        }
    }

    unsafe fn reach(&mut self, block: usize) {
        let idle = self.idle.0.as_ptr().addr();
        let owns = self.owns(block);
        let Follows {
            clears,
            scripted,
            linked,
            masked,
        } = &mut self.blocks[block % BLOCKS];
        (clears.1, scripted.1, linked.1, masked.1) = (0, 0, 0, 0);
        for own in owns {
            unsafe {
                let parent = read::<usize>(own + 0x80);
                fetch(read::<usize>(own + 0x20).wrapping_add(0x84));
                fetch(read::<usize>(own + 0x28).wrapping_add(0x138));
                fetch_owned(parent.wrapping_add(0x91));
                let state = read::<u32>(own + 0x94);
                let kind = usize::from(read::<u8>(own + 0x30)) % KINDS;
                let handle = read::<u32>(own + 0x9c);
                let clear = state & 0x0200_0003 != 0;
                fetch(own + select_unpredictable(clear, 0x130, 0x80));
                clears.push(own, clear);
                let [first, second] = &self.columns[kind];
                let pair = Pair {
                    first: first.index(handle),
                    second: second.index(handle),
                };
                let scripts = kind == 2;
                let links = (kind == 4) & (parent != 0) & (!read::<u32>(own + 0xa4) & 0x7ffe != 0);
                fetch(select_unpredictable(scripts | links, pair.first, idle));
                fetch(select_unpredictable(scripts, pair.second, idle));
                scripted.push(pair, scripts);
                linked.push(pair, links);
                if state & 3 != 0
                    && let Some(mark) = self.masks.mark(own)
                {
                    fetch(mark);
                    masked.push(
                        Group {
                            at: mark,
                            ..Group::default()
                        },
                        true,
                    );
                }
            }
        }
    }

    unsafe fn open(&mut self, block: usize) {
        let idle = self.idle.0.as_ptr().addr();
        let Follows {
            clears,
            scripted,
            linked,
            masked,
        } = &mut self.blocks[block % BLOCKS];
        unsafe {
            for &own in clears.list() {
                let marks = read::<usize>(own + 0x130);
                let some = read::<u32>(own + 0x13c) != 0;
                fetch_owned(select_unpredictable(some, marks, idle));
            }
            let [scripts, spaces] = &self.columns[2];
            for pair in scripted.list_mut() {
                pair.first = scripts.item(pair.first);
                pair.second = spaces.item(pair.second);
                fetch(pair.first + 0x169);
                fetch(pair.first + 0x304);
                fetch(pair.second + 0x10);
            }
            for pair in linked.list_mut() {
                pair.first = self.columns[4][0].item(pair.first);
                fetch(pair.first + 0x10);
                fetch(pair.first + 0x58);
            }
            for group in masked.list_mut() {
                *group = self.masks.group(group.at);
                fetch(group.at);
            }
        }
    }

    unsafe fn search(&mut self, block: usize) {
        let Follows {
            scripted,
            linked,
            masked,
            ..
        } = &mut self.blocks[block % BLOCKS];
        for pair in scripted.list() {
            let space = follow(pair.second, 0x10);
            fetch(space + 0xc);
            fetch_owned(space + 0x98);
            fetch(space + 0xd9);
        }
        for pair in linked.list_mut() {
            pair.second = follow(pair.first, 0x40);
            fetch(pair.second);
        }
        for group in masked.list_mut() {
            unsafe { group.search() };
            group.each(fetch);
        }
    }

    unsafe fn finish(&self, block: usize) {
        let Follows { linked, masked, .. } = &self.blocks[block % BLOCKS];
        for pair in linked.list() {
            if pair.second != 0 {
                let count = follow(pair.first, 0x3c) as u32 as usize;
                for at in 0..count.min(LISTED) {
                    fetch(peek(pair.second + at * 8).wrapping_add(0x28));
                }
            }
        }
        for group in masked.list() {
            group.each(|entry| unsafe {
                if read::<u32>(entry) == group.key {
                    fetch(read::<usize>(entry + 8).wrapping_add(4));
                }
            });
        }
    }
}

unsafe extern "win64" fn pieces(count: u32, most: u32, each: u32) -> u32 {
    let each = each.min(PIECE);
    count.div_ceil(each).min(most)
}

#[inline(always)]
unsafe fn ahead(seen: *const Seen) {
    unsafe {
        let entity = (*seen).entity.cast_const();
        _mm_prefetch::<_MM_HINT_T0>(entity.wrapping_add(0x20).cast());
        _mm_prefetch::<_MM_HINT_ET0>(entity.wrapping_add(0x80).cast());
        _mm_prefetch::<_MM_HINT_T0>(entity.wrapping_add(0x130).cast());
    }
}

unsafe extern "win64" fn fades(list: *const [*mut Seen; 2], pieces: i32, index: i32) {
    let title = TITLE.get().unwrap();
    unsafe {
        let views: u64 = title.global(0x98e_6410);
        let shadows: u64 = title.global(0x8fd_c4e0);
        let mode: u32 = title.global(0xab4_4324);
        let blend: u8 = title.global(0x9df_7334);
        let instant: u8 = title.global(0x9df_735c);
        let [first, end] = list.read();
        let count = (end.offset_from(first)) as i32;
        let (each, left) = (count / pieces, count % pieces);
        let start = each * index + left.min(index);
        let own = each + i32::from(left > index);
        (title.lock)();
        if own > 0 {
            let first = first.offset(start as isize);
            let own = own as usize;
            let mut chain = herds::ahead().then(|| Ahead::new(title, first, own));
            if let Some(chain) = &mut chain {
                chain.fill();
            } else {
                for i in 0..own.min(FAR) {
                    ahead(first.add(i));
                }
            }
            for i in 0..own {
                if let Some(chain) = &mut chain {
                    chain.step(i);
                } else if i + FAR < own {
                    ahead(first.add(i + FAR));
                }
                if chain.is_none() && i + NEAR < own {
                    let near = &*first.add(i + NEAR);
                    if near.flags & 1 != 0 && !near.entity.is_null() {
                        let model = near.entity.add(0x28).cast::<*const u8>().read_volatile();
                        let parent = near.entity.add(0x80).cast::<*const u8>().read_volatile();
                        _mm_prefetch::<_MM_HINT_T0>(model.wrapping_add(0x138).cast());
                        _mm_prefetch::<_MM_HINT_ET0>(parent.wrapping_add(0x91).cast());
                    }
                }
                let seen = first.add(i);
                let before = (*seen).flags;
                (*seen).flags = before & 0xfc03_ffff | 0x70_0000;
                let entity = (*seen).entity;
                if entity.is_null() || before & 1 == 0 {
                    continue;
                }
                (title.fade)(
                    entity,
                    &raw mut (*seen).fade,
                    views,
                    shadows,
                    instant,
                    blend,
                    mode as u8 >> 7,
                );
                let model = entity.add(0x28).cast::<*const u8>().read_volatile();
                (*seen).flags = if model.is_null() {
                    (*seen).flags & !1
                } else {
                    (*seen).flags & 0xfc03_ffff | u32::from(model.add(0x138).read()) << 18
                };
            }
        }
        (title.unlock)();
    }
}

unsafe fn mark(base: usize) -> Mark {
    let site = base + 0x4e6_9e11;
    unsafe {
        std::mem::transmute::<usize, Mark>(
            (site + 5).wrapping_add_signed(read::<i32>(site + 1) as isize),
        )
    }
}

unsafe extern "win64" fn settles(first: *mut Seen, end: *mut Seen) {
    let title = TITLE.get().unwrap();
    unsafe {
        if title.global::<u8>(0x9df_735c) != 0 {
            return;
        }
        let settle = mark(base());
        let views: u64 = title.global(0x98e_6420);
        let still: u8 = title.global(0x98d_7814);
        let mode: u32 = title.global(0xab4_4324);
        let count = end.offset_from(first) as usize;
        let own = |seen: *const Seen| {
            let entity = (*seen).entity.cast_const();
            _mm_prefetch::<_MM_HINT_ET0>(entity.wrapping_add(0x80).cast());
        };
        for i in 0..count.min(FAR) {
            own(first.add(i));
        }
        for i in 0..count {
            if i + FAR < count {
                own(first.add(i + FAR));
            }
            if i + NEAR < count {
                let near = (*first.add(i + NEAR)).entity;
                if !near.is_null() {
                    let parent = near.add(0x80).cast::<*const u8>().read_volatile();
                    _mm_prefetch::<_MM_HINT_ET0>(parent.wrapping_add(0x80).cast());
                    _mm_prefetch::<_MM_HINT_T0>(parent.wrapping_add(0x130).cast());
                    _mm_prefetch::<_MM_HINT_T0>(parent.wrapping_add(0x30).cast());
                }
            }
            let seen = first.add(i);
            let entity = (*seen).entity;
            if !entity.is_null() {
                settle(
                    entity,
                    &raw mut (*seen).fade,
                    views,
                    u32::from(still),
                    mode as u8 >> 7,
                );
            }
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let same = unchanged(
        0x2628060,
        0x262824a,
        "9016952a93654c590e6a9474ce692416b79f8e4c04cddb7b5f6b4d59b7400d90",
    ) && unchanged(
        0x2628250,
        0x2628666,
        "232480e296221b739719326872793b3a733d2c53e2fcbb1e772f4a319de826fc",
    ) && unchanged(
        0x4e69da0,
        0x4e69e6c,
        "18de5c7e8d17385c360f07fef4e509158ebb12be4a61607a6262e53511bd87ad",
    ) && unchanged(
        0x4e69e70,
        0x4e6a398,
        "8f03d98272cf6f8c00178fc30e05b83074727775c98144f34bca786ae975e99b",
    ) && unchanged(
        0x3d74d40,
        0x3d74dad,
        "b8b45eadb3bcb87f933be286f7134a43a8e18d6c79ced4087d514042163023c9",
    ) && unchanged(
        0x3d74bf0,
        0x3d74c08,
        "dfae6ee4058303329fa607d65484e239452baa3692b330d2e2c51bee934b20e3",
    );
    if !same {
        crate::log::warn!("body: keeping the title's fades, instructions differ");
        return Ok(());
    }
    let base = base();
    let functions = unsafe {
        Functions {
            fade: std::mem::transmute::<usize, Fade>(base + 0x262_8250),
            lock: std::mem::transmute::<usize, Lock>(base + 0x404_d030),
            unlock: std::mem::transmute::<usize, Lock>(base + 0x404_d140),
        }
    };
    if TITLE.set(functions).is_err() {
        return Ok(());
    }
    place(
        "fades",
        &[],
        &[
            call(
                "fade_pieces",
                0x3d74d6c,
                0x3d74bf0,
                pieces as *const () as usize,
            ),
            call("fades", 0x3d74e09, 0x2628060, fades as *const () as usize),
            call(
                "fade_settle",
                0x3d75229,
                0x4e69da0,
                settles as *const () as usize,
            ),
        ],
    )?;
    Ok(())
}
