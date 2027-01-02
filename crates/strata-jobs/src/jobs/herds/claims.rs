use super::hook::{Point, Quick, Regs, place};
use super::{fetch_far, follow, peek, peek_wide};
use crate::host::slots::{here, take};
use crate::jobs::image::{fetch, global, read, unchanged};
use crate::patching::replace::ReplaceError;
use std::cell::Cell;
use std::hint::select_unpredictable;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const SHARE: u32 = 32;
const LIGHT: u32 = 8;
const INSTANCES: u32 = 32;
const EFFECTS: u32 = 8;
const EMITTERS: u32 = 6;
const NOBODY: Range<u32> = 0..0;

#[derive(Clone, Copy)]
enum Loop {
    Effects,
    Update,
    Finish,
    Step,
}

const LOOPS: usize = 4;

#[derive(Clone, Copy)]
#[repr(C)]
struct Own {
    counter: usize,
    next: u32,
    end: u32,
}

thread_local! {
    static OWN: [Cell<Own>; LOOPS] = const {
        [const { Cell::new(Own { counter: 0, next: 0, end: 0 }) }; LOOPS]
    };
}

/// Every thread's loops in slots of its own block, where the patched code finds them.
fn slots() -> Option<i32> {
    static SLOTS: OnceLock<Option<i32>> = OnceLock::new();
    *SLOTS.get_or_init(|| take((LOOPS * size_of::<Own>() / 8) as u32))
}

fn slot(kind: Loop) -> Option<i32> {
    Some(slots()? + (kind as usize * size_of::<Own>()) as i32)
}

#[inline(always)]
fn with_own<R>(f: impl FnOnce(&[Cell<Own>; LOOPS]) -> R) -> R {
    match slots() {
        // SAFETY: this thread's slots, taken for these loops alone; they start as zero.
        Some(at) => f(unsafe { &*(here(at) as *const [Cell<Own>; LOOPS]) }),
        None => OWN.with(f),
    }
}

unsafe fn claim(kind: Loop, counter: usize, count: u32, most: u32) -> (u32, Range<u32>) {
    let cell = unsafe { &*(counter as *const AtomicU32) };
    with_own(|own| {
        let own = &own[kind as usize];
        let Own {
            counter: from,
            next,
            end,
        } = own.get();
        let waiting = next < end;
        if waiting && from == counter && end <= count {
            own.set(Own {
                counter,
                next: next + 1,
                end,
            });
            return (next, NOBODY);
        }
        if waiting && from != counter {
            return (cell.fetch_add(1, Ordering::AcqRel), NOBODY);
        }
        let share = match kind {
            Loop::Effects => LIGHT,
            _ => SHARE,
        };
        let mut first = cell.load(Ordering::Relaxed);
        let end = loop {
            if first >= count {
                return (cell.fetch_add(1, Ordering::AcqRel), NOBODY);
            }
            let end = first + ((count - first) / share).clamp(1, most);
            match cell.compare_exchange_weak(first, end, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => break end,
                Err(now) => first = now,
            }
        };
        own.set(Own {
            counter,
            next: first + 1,
            end,
        });
        (first, first..end)
    })
}

#[derive(Clone, Copy, Default)]
struct Instance {
    place: usize,
    part: usize,
    model: usize,
    look: usize,
    seen: usize,
    group: usize,
    first: usize,
    from: usize,
    count: usize,
    kept: u64,
}

const EACH: usize = 48;
const STYLES: usize = 512;
const LANES: u64 = 0x0001_0001_0001_0001;
const COUNTED: usize = 0x752_89ac;
const WEIGHTS: usize = 0x752_89b0;
const ROWS: usize = 0x752_89a0;
const WEIGHT: usize = 24;
const HELD: usize = 0x14;

static STEADY: [f32; 2] = [0.0, 1.0];

#[inline(always)]
fn fetch_ends(start: usize, end: usize) {
    fetch_far(start);
    fetch_far(end - 1);
}

#[inline(always)]
fn drawn(marks: usize, kept: u64) -> u64 {
    let last = (63 - kept.leading_zeros() as usize) & !3;
    let mut drawn = 0;
    let mut four = |at: usize| {
        let word = peek(marks + at * 2) as u64;
        let kind = ((word >> 8) & (7 * LANES)) ^ (6 * LANES);
        let size = word & (0xff * LANES);
        let full = 0x7fff * LANES;
        let passes = (size + full) & !(kind + full) & (0x8000 * LANES);
        drawn |= ((passes >> 15).wrapping_mul(0x0001_0002_0004_0008) >> 48 & 0xf) << at;
    };
    for at in 0..4 {
        four((at * 4).min(last));
    }
    for at in (16..=last).step_by(4) {
        four(at);
    }
    drawn & kept
}

#[inline(always)]
unsafe fn weighed(weights: usize, rows: usize, counted: usize, style: usize) -> usize {
    let steady = STEADY.as_ptr().addr();
    if style >= counted {
        return steady;
    }
    unsafe {
        let weight = weights + style * WEIGHT;
        let held = read::<u8>(weight + HELD);
        if held & 0xf != 1 {
            return steady - usize::from(held & 1 == 0) * 4;
        }
        let row = read::<usize>(rows + read::<u32>(weight) as usize * 32 + 8);
        let row = read::<usize>(row + read::<u32>(weight + 4) as usize * 64 + 0x18);
        row + read::<u32>(weight + 12) as usize * 32
    }
}

unsafe fn instances_ahead(list: usize, taken: Range<u32>) {
    let mut own = [const { MaybeUninit::<Instance>::uninit() }; INSTANCES as usize];
    let own = &mut own[..taken.len()];
    unsafe {
        let all = global::<usize>(0x898_2228);
        for (own, at) in own.iter_mut().zip(taken) {
            let packed = read::<u32>(list + at as usize * 4) as usize;
            let own = own.write(Instance {
                place: all + (packed & 0xffff) * 80,
                part: packed >> 16,
                ..Default::default()
            });
            fetch(own.place);
            fetch(own.place + 0x40);
        }
        let own = own.assume_init_mut();
        for own in own.iter_mut() {
            own.look = peek(own.place + 0x20);
            own.model = peek(own.place + 0x28);
            own.seen = peek(own.place + 0x38);
            fetch(own.model);
            fetch(own.model + 0x30);
            fetch(own.model + 0x90);
            fetch(own.model + 0xd0);
            fetch(own.model + 0x130);
            fetch(own.look + 0x10);
            fetch(own.look + 0x30);
            fetch(own.seen + 8);
        }
        for own in own.iter_mut() {
            own.group = match follow(own.model, 0xd0) {
                0 => 0,
                groups => groups + own.part * 16,
            };
            fetch(own.group);
        }
        for own in own.iter() {
            fetch(follow(own.group, 0));
        }
        let mut total = 0;
        for own in own.iter_mut() {
            let count = follow(own.group, 8) & 0xffff;
            let items = follow(own.group, 0);
            if count == 0 || items == 0 || total + EACH > STYLES {
                continue;
            }
            let first = peek(items) & 0xffff;
            let last = peek(items + count * 2 - 8) >> 48;
            if last.wrapping_sub(first) != count - 1 {
                continue;
            }
            own.first = first;
            own.from = total;
            own.count = count.min(EACH);
            own.group = follow(own.model, 0x30) + first * 4;
            own.seen = follow(own.seen, 8) + first * 2;
            total += own.count;
            fetch_ends(own.group, own.group + own.count * 4);
        }
        let mut styles = [const { MaybeUninit::<u32>::uninit() }; STYLES + 4];
        let ids = styles.as_mut_ptr().cast::<u32>();
        for own in own.iter().filter(|own| own.count != 0) {
            let last = (own.count - 1) & !3;
            let four = |at: usize| {
                let four = peek_wide(own.group + at * 4);
                ids.add(own.from + at)
                    .cast::<[u32; 4]>()
                    .write_unaligned(four);
            };
            four(last);
            for at in 0..4 {
                four((at * 4).min(last));
            }
            for at in (16..last).step_by(4) {
                four(at);
            }
        }
        let ids = std::slice::from_raw_parts(ids, total);
        let weights = global::<usize>(WEIGHTS);
        let counted = global::<u32>(COUNTED) as usize;
        for &style in ids {
            let style = style as usize;
            let within = select_unpredictable(style < counted, style, 0);
            fetch_far(weights + within * WEIGHT + HELD);
        }
        let rows = global::<usize>(ROWS);
        let mut rowed = [const { MaybeUninit::<usize>::uninit() }; STYLES];
        for (row, &style) in rowed.iter_mut().zip(ids) {
            let row = row.write(weighed(weights, rows, counted, style as usize));
            fetch_far(*row + 4);
        }
        let mut kept = [0u64; STYLES / 64 + 1];
        for (at, row) in rowed[..total].assume_init_ref().iter().enumerate() {
            kept[at / 64] |= u64::from(read::<f32>(row + 4) != 0.0) << (at % 64);
        }
        let mut alive = [const { MaybeUninit::<u8>::uninit() }; INSTANCES as usize];
        let mut left = 0;
        for (at, own) in own.iter_mut().enumerate() {
            let (word, bit) = (own.from / 64, own.from % 64);
            let both = u128::from(kept[word]) | u128::from(kept[word + 1]) << 64;
            own.kept = (both >> bit) as u64 & ((1 << own.count) - 1);
            let seen = own.kept != 0;
            let marks = select_unpredictable(seen, own.seen, STEADY.as_ptr().addr());
            let kept = select_unpredictable(seen, own.kept, 1);
            fetch_ends(
                marks + kept.trailing_zeros() as usize * 2,
                marks + (64 - kept.leading_zeros() as usize) * 2,
            );
            alive[left].write(at as u8);
            left += usize::from(seen);
        }
        for &at in alive[..left].assume_init_ref() {
            let own = &own[usize::from(at)];
            let drawn = drawn(own.seen, own.kept);
            if drawn == 0 {
                continue;
            }
            let first = own.first + drawn.trailing_zeros() as usize;
            let end = own.first + 64 - drawn.leading_zeros() as usize;
            let boxes = follow(own.model, 0);
            let (start, last) = (boxes + first * 12, boxes + end * 12 - 1);
            fetch_far(start);
            fetch_far((start + 64).min(last));
            fetch_far(last);
            for line in (start + 128..last).step_by(64) {
                fetch_far(line);
            }
            let looks = follow(own.look, 0x10);
            fetch_ends(looks + first * 4, looks + end * 4);
            for table in [
                follow(own.model, 0xa0),
                follow(own.look, 0x30),
                follow(own.model, 0x90),
            ] {
                fetch_ends(table + first, table + end);
            }
        }
    }
}

unsafe extern "win64" fn instances(regs: &mut Regs) {
    let (first, end, count) = (regs.r9 as u32, regs.rax as u32, regs.rdi as u32);
    let next = (count.saturating_sub(end) / SHARE).clamp(1, INSTANCES);
    unsafe {
        ((regs.rsp() + 0xd0) as *mut u64).write_unaligned(u64::from(next));
        instances_ahead(regs.rsi, first..end.min(first + INSTANCES));
    }
}

unsafe fn effects_ahead(list: usize, taken: Range<u32>) {
    let mut own = [0; EFFECTS as usize];
    let own = &mut own[..taken.len()];
    unsafe {
        for (own, at) in own.iter_mut().zip(taken) {
            *own = read(list + at as usize * 8);
            fetch(*own);
            fetch(*own + 0x20);
        }
        for own in own.iter() {
            fetch(follow(*own, 0x20) + 0x84);
        }
    }
}

unsafe fn effects(regs: &mut Regs, list: usize) {
    unsafe {
        let counter = regs.rbp + regs.r12 * 4;
        let (at, taken) = claim(Loop::Effects, counter, regs.rsi as u32, EFFECTS);
        regs.rax = at as usize;
        effects_ahead(list, taken);
    }
}

unsafe extern "win64" fn effects_first(regs: &mut Regs) {
    unsafe {
        let list = regs.r13 + regs.rcx * 8;
        regs.rsi = read::<u32>(list + 4) as usize;
        effects(regs, read(list + 8));
    }
}

unsafe extern "win64" fn effects_next(regs: &mut Regs) {
    unsafe { effects(regs, read(regs.rdi + 8)) };
}

#[derive(Clone, Copy, Default)]
struct Emitter {
    source: usize,
    which: usize,
    state: usize,
    rule: usize,
    shapes: [usize; 3],
}

unsafe fn emitters_ahead(kind: Loop, list: usize, taken: impl ExactSizeIterator<Item = u32>) {
    let mut own = [Emitter::default(); EMITTERS as usize];
    let own = &mut own[..taken.len()];
    let state: &[usize] = match kind {
        Loop::Finish => &[0x80, 0x380],
        Loop::Step => &[0x80, 0x200, 0x240, 0x380],
        _ => &[0, 0x40, 0x80, 0x200, 0x240, 0x380],
    };
    let updates = matches!(kind, Loop::Update);
    unsafe {
        let sources = global::<usize>(0xa92_ea38);
        for (own, at) in own.iter_mut().zip(taken) {
            let entry = read::<u64>(list + at as usize * 16);
            own.which = (entry >> 32) as u32 as usize;
            own.source = sources + (entry as usize & 0xffff) * 0x10a0;
            fetch(own.source);
            fetch(own.source + 8 + own.which * 12);
        }
        for own in own.iter_mut() {
            let handle = peek(own.source + 8 + own.which * 12) as u32 as usize;
            let index = handle & 0x7fff;
            own.state = match handle >> 15 & 1 {
                0 => global::<usize>(0xa92_ea40) + index * 0x590,
                _ => global::<usize>(0xa92_ea48) + index * 0x6100,
            };
            own.source = peek(own.source);
            fetch(own.source + 0x38);
            for line in state {
                fetch(own.state + line);
            }
        }
        for own in own.iter_mut() {
            own.source = follow(own.source, 0x38) + own.which * 8;
            fetch(own.source);
            if updates {
                own.rule = peek(own.state + 0x88);
                fetch(own.rule + 0x30);
                fetch(own.rule + 0x2f0);
            }
        }
        for own in own.iter_mut() {
            fetch(peek(own.source));
        }
        if !updates {
            return;
        }
        for own in own.iter_mut() {
            for (shape, at) in own.shapes.iter_mut().zip([0x30, 0x38, 0x40]) {
                *shape = follow(own.rule, at);
                fetch(*shape + 0x198);
            }
        }
        for own in own.iter_mut() {
            for shape in &mut own.shapes {
                *shape = follow(*shape, 0x198);
                fetch(*shape);
                fetch(*shape + 0x28);
            }
        }
        for own in own.iter() {
            for curves in &own.shapes[..2] {
                for curve in 0..6 {
                    fetch(follow(*curves, curve * 8) + 8);
                }
            }
        }
    }
}

unsafe fn emitter(kind: Loop, manager: usize, counter: usize) -> usize {
    unsafe {
        let count = read::<u32>(manager + 0x2_9744);
        let (at, taken) = claim(kind, manager + counter, count, EMITTERS);
        if !taken.is_empty() {
            let list = read(manager + 0x2_9748);
            match kind {
                Loop::Finish => emitters_ahead(kind, list, taken.map(|at| count - 1 - at)),
                _ => emitters_ahead(kind, list, taken),
            }
        }
        at as usize
    }
}

unsafe extern "win64" fn update_first(regs: &mut Regs) {
    regs.rsi = regs.rcx;
    regs.rax = unsafe { emitter(Loop::Update, regs.rcx, 0x2_9774) };
}

unsafe extern "win64" fn update_next(regs: &mut Regs) {
    regs.rax = unsafe { emitter(Loop::Update, regs.rsi, 0x2_9774) };
}

unsafe extern "win64" fn finish_first(regs: &mut Regs) {
    regs.rbx = unsafe { emitter(Loop::Finish, regs.rcx, 0x2_9778) };
}

unsafe extern "win64" fn finish_next(regs: &mut Regs) {
    regs.rbx = unsafe { emitter(Loop::Finish, regs.rsi, 0x2_9778) };
}

unsafe extern "win64" fn step(regs: &mut Regs) {
    regs.rax = unsafe { emitter(Loop::Step, regs.rsi, 0x2_977c) };
}

const POINTS: [Point; 9] = [
    Point {
        at: 0x1cd_7e0b,
        bytes: &[0x45, 0x89, 0xca, 0x89, 0xc0],
        kept: &[0x45, 0x89, 0xca, 0x89, 0xc0],
        unless: &[],
        quick: None,
        visit: instances,
    },
    Point {
        at: 0x4ed_ad1f,
        bytes: &[
            0xb8, 1, 0, 0, 0, 0x41, 0x8b, 0x74, 0xcd, 0x04, 0xf0, 0x42, 0x0f, 0xc1, 0x44, 0xa5, 0,
        ],
        kept: &[],
        unless: &[],
        quick: None,
        visit: effects_first,
    },
    Point {
        at: 0x4ed_ad63,
        bytes: &[0xb8, 1, 0, 0, 0, 0xf0, 0x42, 0x0f, 0xc1, 0x44, 0xa5, 0],
        kept: &[],
        unless: &[],
        quick: Some(Quick {
            counter: &[0x4a, 0x8d, 0x44, 0xa5, 0],
            result: 0,
            spare: 1,
            own: || slot(Loop::Effects),
        }),
        visit: effects_next,
    },
    Point {
        at: 0x4ec_b119,
        bytes: &[
            0xb8, 1, 0, 0, 0, 0x48, 0x89, 0xce, 0xf0, 0x0f, 0xc1, 0x81, 0x74, 0x97, 0x02, 0,
        ],
        kept: &[],
        unless: &[],
        quick: None,
        visit: update_first,
    },
    Point {
        at: 0x4ec_b1a3,
        bytes: &[
            0xb8, 1, 0, 0, 0, 0xf0, 0x0f, 0xc1, 0x86, 0x74, 0x97, 0x02, 0,
        ],
        kept: &[],
        unless: &[],
        quick: Some(Quick {
            counter: &[0x48, 0x8d, 0x86, 0x74, 0x97, 0x02, 0],
            result: 0,
            spare: 1,
            own: || slot(Loop::Update),
        }),
        visit: update_next,
    },
    Point {
        at: 0x4ea_b709,
        bytes: &[
            0xbb, 1, 0, 0, 0, 0xf0, 0x0f, 0xc1, 0x99, 0x78, 0x97, 0x02, 0,
        ],
        kept: &[],
        unless: &[],
        quick: None,
        visit: finish_first,
    },
    Point {
        at: 0x4ea_b782,
        bytes: &[
            0xbb, 1, 0, 0, 0, 0xf0, 0x0f, 0xc1, 0x9e, 0x78, 0x97, 0x02, 0,
        ],
        kept: &[],
        unless: &[],
        quick: Some(Quick {
            counter: &[0x48, 0x8d, 0x9e, 0x78, 0x97, 0x02, 0],
            result: 3,
            spare: 0,
            own: || slot(Loop::Finish),
        }),
        visit: finish_next,
    },
    Point {
        at: 0x4f6_0337,
        bytes: &[
            0xb8, 1, 0, 0, 0, 0xf0, 0x0f, 0xc1, 0x86, 0x7c, 0x97, 0x02, 0,
        ],
        kept: &[],
        unless: &[],
        quick: None,
        visit: step,
    },
    Point {
        at: 0x4f6_03cc,
        bytes: &[
            0xb8, 1, 0, 0, 0, 0xf0, 0x0f, 0xc1, 0x86, 0x7c, 0x97, 0x02, 0,
        ],
        kept: &[],
        unless: &[],
        quick: Some(Quick {
            counter: &[0x48, 0x8d, 0x86, 0x7c, 0x97, 0x02, 0],
            result: 0,
            spare: 1,
            own: || slot(Loop::Step),
        }),
        visit: step,
    },
];

pub(super) fn install() -> Result<(), ReplaceError> {
    let known = [
        (
            0x1cd_7bf0,
            0x1cd_8b1b,
            "0e90345275f4ef251f954baf6e9f820bf37cd8f01672cba7c23cc79004fc0f0a",
        ),
        (
            0x4ed_acc0,
            0x4ed_ae72,
            "0e457b1fc51c96b7c076c79b5fd0ee5c7fa15315b24b29dec20a713192aa10d2",
        ),
        (
            0x4ec_b110,
            0x4ec_b1d2,
            "ec986493badc9fa17ee2fd7078b5e784f20b1fec5848962d40915cc9f555723c",
        ),
        (
            0x4ea_b700,
            0x4ea_b7ab,
            "1846aa162335b359d0002e86b78b32641ce7ac3eed29dcbae3272d510a003144",
        ),
        (
            0x4f6_01f0,
            0x4f6_0410,
            "943ed816a20a2d9eba277f46c21064a8fe4843fc75407b92b4277da6ac60fb56",
        ),
    ]
    .iter()
    .all(|&(start, end, expected)| unchanged(start, end, expected));
    if known {
        place("herd claims", &POINTS)?;
    }
    Ok(())
}
