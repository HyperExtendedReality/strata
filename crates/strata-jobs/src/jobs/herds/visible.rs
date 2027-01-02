use super::hook::{Point, Regs, place};
use super::{Column, Part, follow, peek};
use crate::jobs::image::{base, fetch, fetch_owned, global, read, unchanged};
use crate::patching::replace::ReplaceError;
use std::cell::UnsafeCell;
use std::ops::Range;

const SEEN: usize = 32;
const STEP: usize = 8;

const KINDS: usize = 16;
const BONED: usize = 0xc;

unsafe extern "win64" fn seen(regs: &mut Regs) {
    let mut pools = [(0, 0, 0.0); KINDS];
    let mut boned = [0; STEP];
    let mut used = 0;
    unsafe {
        for at in STEP..3 * STEP {
            let later = at >= 2 * STEP;
            let at = regs.rdi + at * SEEN;
            if at >= regs.rsi {
                break;
            }
            let entity = read::<usize>(at);
            if entity == 0 || read::<u32>(at + 0xc) & 1 == 0 {
                continue;
            }
            if later {
                fetch(entity + 0x28);
                continue;
            }
            let model = read::<usize>(entity + 0x28);
            fetch_owned(model.wrapping_add(0x340));
            fetch_owned(model.wrapping_add(0x364));
            let kind = (read::<u64>(at + 0x18) >> 33) as usize % KINDS;
            if kind == BONED {
                fetch(entity + 0x110);
                boned[used] = entity;
                used += 1;
            }
            let (items, marks, each) = &mut pools[kind];
            if *marks == 0 {
                let pool = global::<usize>(0xabb_e7c0 + kind * 8);
                *items = read::<usize>(pool);
                *marks = read::<usize>(pool + 0x28);
                *each = 1.0 / f64::from(read::<u32>(pool + 8));
            }
            let index = (entity.wrapping_sub(*items) as i64 as f64 * *each) as u32;
            fetch(*marks + index as usize * 4);
        }
        for &entity in &boned[..used] {
            let bones = peek(entity + 0x110);
            if bones != 0 {
                fetch(bones + 0x98);
            }
        }
    }
}

const STAGES: usize = 5;
const STRIDE: usize = 4;

fn windows<const N: usize>(begin: Option<usize>, next: usize, count: usize) -> [Range<usize>; N] {
    std::array::from_fn(|stage| {
        let to = next + STRIDE * (N - stage);
        let from = begin.unwrap_or(to - STRIDE);
        from.min(count)..to.min(count)
    })
}

const LISTED: usize = 0x3e22;
const PAIRS: usize = 0xabb_dfd0;
const LONE: usize = 0xabb_eeb8;
const JOINTS: usize = 0x32;
const FLAGS: usize = 0x7b;
const PARTS: u32 = 8;

const RING: usize = 32;

#[derive(Clone, Copy, Default)]
struct Track {
    own: usize,
    first: Part,
    second: Part,
}

type Ring = [Track; RING];

const EMPTY: Ring = [const {
    Track {
        own: 0,
        first: Part::NONE,
        second: Part::NONE,
    }
}; RING];

struct Chain {
    list: usize,
    count: usize,
    next: usize,
    ring: Ring,
}

impl Chain {
    const NONE: Self = Self {
        list: 0,
        count: 0,
        next: 0,
        ring: EMPTY,
    };

    fn begin(
        &mut self,
        list: usize,
        begin: Option<usize>,
        next: usize,
        count: usize,
    ) -> Option<usize> {
        let goes_on = (self.list, self.count, self.next + STRIDE) == (list, count, next);
        (self.list, self.count, self.next) = (list, count, next);
        begin.or_else(|| (!goes_on).then(|| next - STRIDE))
    }
}

thread_local! {
    static LISTING: UnsafeCell<Chain> = const { UnsafeCell::new(Chain::NONE) };
    static MOVING: UnsafeCell<Chain> = const { UnsafeCell::new(Chain::NONE) };
}

unsafe fn each(ring: *mut Ring, own: Range<usize>, visit: impl Fn(&mut Track)) {
    for at in own {
        let track = unsafe { &mut (*ring)[at % RING] };
        if track.own != 0 {
            visit(track);
        }
    }
}

unsafe fn listed_ahead(list: usize, begin: Option<usize>, next: usize, count: usize) {
    LISTING.with(|chain| unsafe {
        let chain = &mut *chain.get();
        let begin = chain.begin(list, begin, next, count);
        let [own, parts, items, lists, last] = windows::<STAGES>(begin, next, count);
        let ring = &raw mut chain.ring;
        for at in own {
            let own = read::<usize>(list + at * 8);
            (*ring)[at % RING].own = own;
            if own != 0 {
                fetch(own + 0x30);
                fetch(own + 0x9c);
                fetch(own + 0xa4);
            }
        }
        each(ring, parts, |track| {
            let (table, flags) = match peek(track.own + 0x30) as u8 {
                2 => (PAIRS, 0x94),
                3 => (LONE, 0x234),
                _ => return track.own = 0,
            };
            let handle = peek(track.own + 0x9c) as u32;
            track.own = flags;
            track.first = Column::within(base() + table, JOINTS).part(handle);
            track.second = Part::of(handle, FLAGS);
            fetch(track.first.index);
            fetch(track.second.index);
        });
        each(ring, items, |track| {
            fetch(track.second.item() + 0x10);
            let item = track.first.item();
            track.first = Part::at(item);
            if item == 0 {
                return track.own = 0;
            }
            fetch(item + track.own);
            if track.own != 0x94 {
                fetch(item + 0x648);
                fetch(item + 0x928);
            }
        });
        each(ring, lists, |track| {
            let item = track.first.index;
            if track.own == 0x94 {
                track.second = Part::at(peek(item + 0x98));
                fetch(track.second.index);
            } else {
                fetch(peek(item + 0x928).wrapping_add(0xc));
                if peek(item + 0x234) & 0x20 != 0 {
                    fetch(item + 0x680);
                }
            }
        });
        each(ring, last, |track| {
            if track.own == 0x94 && track.second.index != 0 {
                let count = peek(track.first.index + 0x94) as u32;
                for at in 0..count.min(PARTS) as usize {
                    fetch(peek(track.second.index + at * 8).wrapping_add(0x128));
                }
            }
        });
    });
}

unsafe extern "win64" fn listing(regs: &mut Regs) {
    let (begin, count) = (regs.r15, regs.r12);
    let next = (begin + LISTED).next_multiple_of(STRIDE) - LISTED;
    unsafe { listed_ahead(regs.rsi + LISTED * 8, Some(begin), next, count) };
}

unsafe extern "win64" fn listed(regs: &mut Regs) {
    let at = regs.r15 - LISTED;
    unsafe { listed_ahead(regs.rsi + LISTED * 8, None, at + STRIDE, regs.r12) };
}

const MOVES: usize = 0x99a_b2f0;
const LANE: usize = 0xabb_e8d0;
const PATHS: usize = 0x38;
const SPACES: usize = 0x44;
const NOWHERE: usize = 0x1e;
const LINKS: usize = 7;

unsafe fn moved_ahead(indices: usize, begin: Option<usize>, next: usize, count: usize) {
    MOVING.with(|chain| unsafe {
        let chain = &mut *chain.get();
        let begin = chain.begin(indices, begin, next, count);
        let [moves, owns, turns, parts, items, paths, ends] = windows::<LINKS>(begin, next, count);
        let ring = &raw mut chain.ring;
        let pool = global::<usize>(MOVES);
        let (all, stride) = (read::<usize>(pool), read::<u32>(pool + 8) as usize);
        let marks = read::<usize>(pool + 0x28);
        let lane = 0x18 + usize::from(global::<u8>(LANE)) * 6;
        for at in moves {
            let index = usize::from(read::<u16>(indices + at * 2));
            let item = all + index * stride;
            (*ring)[at % RING].own = item;
            fetch(marks + index * 4);
            fetch(item + 8);
        }
        each(ring, owns, |track| {
            track.first = Part::at(track.own);
            track.own = peek(track.own + 8) & !15;
            fetch(track.own + 0x9c);
        });
        each(ring, turns, |track| {
            for line in [0x298, 0x4a8, 0x4e8, 0x528] {
                fetch(track.first.index + line);
            }
            for line in [0x20, 0x30, 0x70, 0xa4, 0xfa] {
                fetch(track.own + line);
            }
        });
        each(ring, parts, |track| {
            let handle = peek(track.own + 0x9c) as u32;
            fetch(peek(track.own + 0x20).wrapping_add(0x84));
            fetch_owned(peek(track.own + 0x28).wrapping_add(0x810));
            track.first = Part::of(handle, PATHS);
            track.second = Part::of(handle, SPACES);
            fetch(track.first.index);
            fetch(track.second.index);
        });
        each(ring, items, |track| {
            let (path, space) = (track.first.item(), track.second.item());
            fetch(path + 0x30);
            fetch(space + 0x10);
            (track.first, track.second) = (Part::at(path), Part::at(space));
        });
        each(ring, paths, |track| {
            let path = follow(track.first.index, 0x30);
            track.first = Part::at(path);
            fetch(path + lane);
            fetch(path + 0xa0);
            let space = follow(track.second.index, 0x10);
            fetch(space + 0xc);
            fetch_owned(space + 0x98);
            fetch(space + 0xc4);
        });
        each(ring, ends, |track| {
            let path = track.first.index;
            if path != 0 {
                let link = peek(path + lane) & 0xff;
                if link != NOWHERE {
                    fetch(peek(path + 0xa0 + link * 8).wrapping_add(0x80));
                }
            }
        });
    });
}

unsafe extern "win64" fn moving(regs: &mut Regs) {
    unsafe { moved_ahead(read(regs.r15 + regs.rax), Some(0), 0, regs.rbx) };
}

unsafe extern "win64" fn moved(regs: &mut Regs) {
    unsafe { moved_ahead(read(regs.r15), None, regs.r12 + STRIDE, regs.r13) };
}

const POINTS: [Point; 5] = [
    Point {
        at: 0x35b_728f,
        bytes: &[0x45, 0x31, 0xed, 0xf6, 0x47, 0x0c, 0x01],
        kept: &[0x45, 0x31, 0xed, 0xf6, 0x47, 0x0c, 0x01],
        unless: &[0xf7, 0xc7, 0xe0, 0, 0, 0],
        quick: None,
        visit: seen,
    },
    Point {
        at: 0x278_87ea,
        bytes: &[0x4e, 0x8b, 0x34, 0xfe, 0x48, 0x89, 0xf1],
        kept: &[0x4e, 0x8b, 0x34, 0xfe, 0x48, 0x89, 0xf1],
        unless: &[0x41, 0xf7, 0xc7, 0x03, 0, 0, 0],
        quick: None,
        visit: listed,
    },
    Point {
        at: 0x278_87d4,
        bytes: &[0x45, 0x31, 0xed, 0x48, 0x8d, 0x7c, 0x24, 0x2f],
        kept: &[0x45, 0x31, 0xed, 0x48, 0x8d, 0x7c, 0x24, 0x2f],
        unless: &[],
        quick: None,
        visit: listing,
    },
    Point {
        at: 0x3d8_031b,
        bytes: &[0x49, 0x01, 0xc7, 0x41, 0x89, 0xdd],
        kept: &[0x49, 0x01, 0xc7, 0x41, 0x89, 0xdd],
        unless: &[],
        quick: None,
        visit: moving,
    },
    Point {
        at: 0x3d8_03fd,
        bytes: &[0x48, 0x8b, 0x8f, 0x50, 0x01, 0, 0],
        kept: &[0x48, 0x8b, 0x8f, 0x50, 0x01, 0, 0],
        unless: &[0x41, 0xf7, 0xc4, 0x03, 0, 0, 0],
        quick: None,
        visit: moved,
    },
];

pub(super) fn install() -> Result<(), ReplaceError> {
    let known = [
        (
            0x35b_7200,
            0x35b_7226,
            "49154cbf759970e9cd0cd42c7711fdfe90fb0a8f4d7be8bf82a81d61c4ecfe40",
        ),
        (
            0x35b_7274,
            0x35b_73bc,
            "8096227287c27bc024c37343ec5de8eb03bb9a4b784ce17e224eed23619d31a5",
        ),
        (
            0x278_8770,
            0x278_8913,
            "f938dcf6e374ceda827a22278e8a1f973c58ed7b611aa2f7d20fd9f920b6ce89",
        ),
        (
            0x3d8_02dc,
            0x3d8_03c6,
            "ba7489d6954e3700b495f06602ba127ddb54f29b600f08b4b0c18ead3c787be0",
        ),
        (
            0x3d8_03fd,
            0x3d8_0428,
            "2a82af1bf54d9d8081defb58602455131c1ac155672f08c1894b267fda79b534",
        ),
    ]
    .iter()
    .all(|&(start, end, expected)| unchanged(start, end, expected));
    if known {
        place("herds ahead", &POINTS)?;
    }
    Ok(())
}
