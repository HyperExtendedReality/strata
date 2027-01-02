use super::exact;
use crate::jobs::image::{Code, base, call, place, read, same};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use std::cell::RefCell;

const INDEX: u32 = 21;
const DIGIT: u32 = 11;
const DIGITS: usize = 4;
const SPREAD: usize = 1 << DIGIT;
const FEW: usize = 24;
const AHEAD: usize = 12;

const NEAR: u64 = 0xf8_7fff_ffff;
const FAR: u64 = 0xf9_7fff_ffff;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct Draw {
    pub(super) entity: usize,
    pub(super) handler: usize,
    pub(super) part: u16,
    pub(super) flags: u16,
    pub(super) state: u32,
    pub(super) distance: u32,
    pub(super) level: u16,
    pub(super) views: u16,
}

#[repr(C)]
pub(super) struct List {
    _head: u32,
    kind: u32,
    _state: [u8; 0x18],
    pub(super) room: u32,
    pub(super) count: u32,
    pub(super) draws: *mut Draw,
}

const _: () = {
    assert!(size_of::<Draw>() == 0x20);
    assert!(size_of::<List>() == 0x30);
    assert!(std::mem::offset_of!(List, room) == 0x20);
};

type Rule = unsafe extern "win64" fn(*mut List);

impl Draw {
    #[inline(always)]
    fn rank(&self, mask: u64) -> u64 {
        let group = 3 * u64::from(self.level & 4 == 0)
            + match self.state >> 24 & 12 {
                8 | 12 => 0,
                0 => 1,
                _ => 2,
            };
        let key = u64::from(self.distance) | u64::from(self.level) << 32;
        group << 40 | key & mask
    }
}

#[inline(always)]
fn index(key: u64) -> usize {
    key as usize & ((1 << INDEX) - 1)
}

pub(super) fn descending(list: &mut [u32], score: impl Fn(u32) -> f32) {
    SCRATCH.with_borrow_mut(|scratch| {
        let mut ordered = true;
        scratch.rank(list.iter().map(|&item| {
            let score = score(item);
            ordered &= !score.is_nan();
            let bits = (score + 0.).to_bits();
            let rising = if bits >> 31 == 0 {
                bits | 1 << 31
            } else {
                !bits
            };
            u64::from(!rising)
        }));
        let Scratch { keys, other, .. } = scratch;
        if !ordered
            || keys
                .windows(2)
                .any(|pair| pair[0] >> INDEX == pair[1] >> INDEX)
        {
            return exact::sort(list, &|&a, &b| score(a) > score(b));
        }
        other.clear();
        other.extend(list.iter().map(|&item| u64::from(item)));
        for (item, &key) in list.iter_mut().zip(keys.iter()) {
            *item = other[index(key)] as u32;
        }
    });
}

#[derive(Default)]
struct Scratch {
    keys: Vec<u64>,
    other: Vec<u64>,
    draws: Vec<Draw>,
    seen: Vec<u32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

impl Scratch {
    fn digits(&mut self) {
        let count = self.keys.len();
        let mut tallies = [[0u32; SPREAD]; DIGITS];
        for &key in &self.keys {
            for (digit, tally) in tallies.iter_mut().enumerate() {
                tally[(key >> (INDEX + digit as u32 * DIGIT)) as usize % SPREAD] += 1;
            }
        }
        self.other.clear();
        self.other.resize(count, 0);
        for (digit, tally) in tallies.iter_mut().enumerate() {
            let shift = INDEX + digit as u32 * DIGIT;
            if tally[(self.keys[0] >> shift) as usize % SPREAD] as usize == count {
                continue;
            }
            let mut sum = 0;
            for slot in tally.iter_mut() {
                sum += std::mem::replace(slot, sum);
            }
            for &key in &self.keys {
                let slot = &mut tally[(key >> shift) as usize % SPREAD];
                self.other[*slot as usize] = key;
                *slot += 1;
            }
            std::mem::swap(&mut self.keys, &mut self.other);
        }
    }

    fn rank(&mut self, ranks: impl Iterator<Item = u64>) {
        self.keys.clear();
        let mut last = 0;
        let mut sorted = true;
        self.keys.extend(ranks.enumerate().map(|(index, rank)| {
            let key = rank << INDEX | index as u64;
            sorted &= key >= last;
            last = key;
            key
        }));
        if sorted {
            return;
        }
        if self.keys.len() < 256 {
            self.keys.sort_unstable();
        } else {
            self.digits();
        }
    }

    fn repeat(&mut self, draws: &[Draw]) {
        let Self { keys, other, .. } = self;
        other.clear();
        other.resize(keys.len(), 0);
        let mut class = 0;
        let mut last = None;
        for &key in keys.iter() {
            let at = index(key);
            let own = Some((key >> INDEX, draws[at].entity));
            class += u64::from(own != last);
            last = own;
            let group = key >> (INDEX + 40);
            other[at] = class << 32 | group << INDEX | at as u64;
        }
        let group = |item: &u64| (item >> INDEX) as u32 % 8;
        let own = |item: &u64| group(item) % 3 == 0;
        let near = |item: &u64| group(item) % 3 != 2;
        let whole = exact::partition(other, |item| group(item) < 3);
        let (first, rest) = other.split_at_mut(whole);
        for half in [first, rest] {
            let start = exact::partition(half, own);
            let (start, half) = half.split_at_mut(start);
            let middle = exact::partition(half, near);
            let (middle, end) = half.split_at_mut(middle);
            for part in [start, middle, end] {
                exact::sort(part, &|a, b| a >> 32 < b >> 32);
            }
        }
        std::mem::swap(keys, other);
    }

    fn arrange(&mut self, draws: &mut [Draw], mask: u64) {
        self.rank(draws.iter().map(|draw| draw.rank(mask)));
        let mut tied = false;
        let mut start = 0;
        while start + 1 < self.keys.len() {
            let rank = self.keys[start] >> INDEX;
            let mut end = start + 1;
            while end < self.keys.len() && self.keys[end] >> INDEX == rank {
                end += 1;
            }
            if end - start > 1 {
                let entity = |&key: &u64| draws[index(key)].entity;
                let same = &mut self.keys[start..end];
                same.sort_by_key(entity);
                tied |= same
                    .windows(2)
                    .any(|pair| entity(&pair[0]) == entity(&pair[1]));
            }
            start = end;
        }
        if tied {
            self.repeat(draws);
        }
        if self
            .keys
            .iter()
            .enumerate()
            .all(|(at, &key)| index(key) == at)
        {
            return;
        }
        self.draws.clear();
        self.draws.extend_from_slice(draws);
        for (draw, &key) in draws.iter_mut().zip(&self.keys) {
            *draw = self.draws[index(key)];
        }
    }

    unsafe fn join(&mut self, draws: &mut [Draw]) {
        let size = (draws.len() * 2).next_power_of_two();
        let turn = 64 - size.trailing_zeros();
        let mut fresh = false;
        for at in 0..draws.len() {
            if let Some(next) = draws.get(at + AHEAD) {
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(next.handler.wrapping_add(0x14) as *const i8)
                };
            }
            let handler = draws[at].handler;
            if handler == 0 || unsafe { read::<i16>(handler + 0x14) } >= 0 {
                continue;
            }
            if !std::mem::replace(&mut fresh, true) {
                self.seen.clear();
                self.seen.resize(size, 0);
            }
            let mut slot =
                (handler as u64 >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize >> turn;
            while let Some(first) = self.seen[slot].checked_sub(1)
                && draws[first as usize].handler != handler
            {
                slot = (slot + 1) % size;
            }
            let Some(first) = self.seen[slot].checked_sub(1) else {
                self.seen[slot] = at as u32 + 1;
                continue;
            };
            let extra = draws[at];
            let first = &mut draws[first as usize];
            first.flags |= extra.flags;
            first.state |= extra.state;
            first.level |= extra.level;
            first.views |= extra.views & 0x1f;
            draws[at].handler = 0;
        }
    }
}

unsafe fn title(at: usize, list: *mut List) {
    unsafe { std::mem::transmute::<usize, Rule>(base() + at)(list) }
}

unsafe extern "win64" fn arrange(list: *mut List) {
    unsafe {
        let count = (*list).count as usize;
        let mask = match (*list).kind {
            2 => NEAR,
            4 => FAR,
            _ => return title(0x50a_1150, list),
        };
        if !(FEW..1 << INDEX).contains(&count) {
            return title(0x50a_1150, list);
        }
        let draws = std::slice::from_raw_parts_mut((*list).draws, count);
        SCRATCH.with_borrow_mut(|scratch| scratch.arrange(draws, mask));
    }
}

unsafe extern "win64" fn join(list: *mut List) {
    unsafe {
        let count = (*list).count as usize;
        if count < FEW {
            return title(0x50a_1190, list);
        }
        let draws = std::slice::from_raw_parts_mut((*list).draws, count);
        SCRATCH.with_borrow_mut(|scratch| scratch.join(draws));
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let known = same(
        "draw order",
        &[
            Code(
                0x50a_10d0,
                0x50a_125f,
                "4a2cb25f2dff07ec74a958aeb7d58e13baf996931850f34eee80352992c65e51",
            ),
            Code(
                0x1e_78f0,
                0x1e_7b77,
                "f3830d27da52bab86f447f64cadcacef2ce64320b6c05f333055acb78e31d546",
            ),
            Code(
                0x1e_7b80,
                0x1e_7e07,
                "c6b5c9bff45dc5b1035b948d070b5571b7330362479e14ca435833e6a23b8b4b",
            ),
            Code(
                0x5eb_7290,
                0x5eb_72ec,
                "bb23e249a3b7d5a9c1ca5922503d340ff2af31ff13f586d8ebad0b09ffbecc4d",
            ),
        ],
    );
    let sort = arrange as *const () as usize;
    if known {
        place(
            "draw order",
            &[],
            &[
                call("sort draws", 0x50a_1113, 0x50a_1150, sort),
                call(
                    "join draws",
                    0x50a_111b,
                    0x50a_1190,
                    join as *const () as usize,
                ),
                call("sort draws", 0x50a_113f, 0x50a_1150, sort),
            ],
        )?;
    }
    Ok(())
}
