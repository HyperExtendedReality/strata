mod table;

use super::view::Part;
use crate::jobs::image::{base, fetch, over, read};
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use table::{HEADS, LOTS};

static BASE: OnceLock<usize> = OnceLock::new();
static ORIGINALS: [AtomicUsize; LOTS.len()] = [const { AtomicUsize::new(0) }; LOTS.len()];

const ENTRY: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const WINDOW: usize = 96;
const OWNER: usize = 8;
const QUADS: usize = 6;
const ALONE: u16 = u16::MAX;

#[derive(Clone, Copy)]
#[repr(u8)]
enum Form {
    Owner,
    Job,
    Visitor,
}

type Quad = [u16; 4];
type Lines = &'static [u16];
type Chains = &'static [(u16, Lines)];

#[repr(align(64))]
struct Lot {
    quads: [Quad; QUADS],
    at: u32,
    pool: u32,
    head: u8,
    form: Form,
    own: u8,
    entity: u8,
    fields: u8,
    parts: u8,
}

const _: () = assert!(size_of::<Lot>() == 64);

const fn quad(lines: Lines, from: usize, empty: u16) -> Quad {
    let mut quad = [empty; 4];
    let mut i = 0;
    while i < 4 && !lines.is_empty() {
        let at = from + i;
        quad[i] = lines[if at < lines.len() {
            at
        } else {
            lines.len() - 1
        }];
        i += 1;
    }
    quad
}

const fn chain((from, lines): (u16, Lines)) -> Quad {
    assert!(lines.len() < 4);
    let [first, second, third, _] = quad(lines, 0, ALONE);
    [from, first, second, third]
}

impl Lot {
    #[allow(clippy::too_many_arguments)]
    const fn new(
        at: u32,
        head: u8,
        form: Form,
        pool: u32,
        own: Lines,
        entity: Lines,
        fields: Chains,
        parts: Chains,
    ) -> Self {
        assert!(!own.is_empty() && entity.len() <= 4);
        let mut quads = [[0; 4]; QUADS];
        let mut used = 0;
        while used * 4 < own.len() {
            quads[used] = quad(own, used * 4, 0);
            used += 1;
        }
        let wide = used;
        let mut i = 0;
        while i < fields.len() {
            quads[used + i] = chain(fields[i]);
            i += 1;
        }
        used += i;
        if !entity.is_empty() {
            quads[used] = quad(entity, 0, 0);
            used += 1;
        }
        i = 0;
        while i < parts.len() {
            quads[used + i] = chain(parts[i]);
            i += 1;
        }
        Self {
            quads,
            at,
            pool,
            head,
            form,
            own: wide as u8,
            entity: !entity.is_empty() as u8,
            fields: fields.len() as u8,
            parts: parts.len() as u8,
        }
    }

    unsafe fn prepare(&self, base: usize, set: usize, piece: u32) {
        unsafe {
            let whole = u32::from(read::<u16>(set + 0x20));
            let (list, start) = if whole > piece {
                (read::<usize>(set + 0x18), 0)
            } else {
                (read::<usize>(set + 0x30), whole)
            };
            let piece = list + (piece - start) as usize * 32;
            let count = usize::from(read::<u16>(piece + 8)).min(WINDOW);
            let pool = read::<usize>(base + self.pool as usize);
            if count < 2 || pool == 0 {
                return;
            }
            let items = read::<usize>(pool);
            if items == 0 {
                return;
            }
            let stride = read::<u32>(pool + 8) as usize;
            let live = read::<usize>(pool + 0x28);
            let alive = read::<u32>(pool + 0x30);
            let ids = std::slice::from_raw_parts(read::<*const u16>(piece), count);
            let (first, quads) = self.quads.split_first().unwrap();
            let mut held = [const { MaybeUninit::uninit() }; WINDOW];
            let mut left = 0;
            for &id in ids {
                let id = usize::from(id);
                if !read::<u32>(live + id * 4) & alive == 0 {
                    let item = items + id * stride;
                    fetch_quad(item, first);
                    held[left].write(item);
                    left += 1;
                }
            }
            let held = std::slice::from_raw_parts_mut(held.as_mut_ptr().cast::<usize>(), left);
            let (own, quads) = quads.split_at(usize::from(self.own) - 1);
            for lines in own {
                held.iter().for_each(|&item| fetch_quad(item, lines));
            }
            let (fields, quads) = quads.split_at(usize::from(self.fields));
            for &[field, first, second, third] in fields {
                let field = usize::from(field);
                if field + 8 > stride {
                    continue;
                }
                for &item in held.iter() {
                    let to = read::<usize>(item + field) & !0xf;
                    fetch(to + usize::from(first));
                    fetch(to + usize::from(second));
                    fetch(to + usize::from(third));
                }
            }
            if self.entity == 0 {
                return;
            }
            let (lines, parts) = quads.split_first().unwrap();
            for item in held.iter_mut() {
                *item = read::<usize>(*item + OWNER) & !0xf;
                fetch_quad(*item, lines);
            }
            let parts = &parts[..usize::from(self.parts)];
            let part = |entity: usize, slot: u16| {
                if entity == 0 {
                    return None;
                }
                let handle = read::<u32>(entity + 0x9c);
                Part::of(base, handle, read(entity + 0x30), usize::from(slot))
            };
            for &[slot, ..] in parts {
                for &entity in held.iter() {
                    if let Some(part) = part(entity, slot) {
                        fetch(part.index);
                    }
                }
            }
            for &[slot, first, second, third] in parts {
                if first == ALONE {
                    continue;
                }
                for &entity in held.iter() {
                    if let Some(at) = part(entity, slot).and_then(|part| part.at()) {
                        fetch(at + usize::from(first));
                        fetch(at + usize::from(second));
                        fetch(at + usize::from(third));
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn fetch_quad(at: usize, lines: &Quad) {
    for line in lines {
        fetch(at + usize::from(*line));
    }
}

pub(in crate::jobs) fn displaced(at: usize) -> Option<&'static [u8]> {
    let lot = LOTS.iter().position(|lot| lot.at as usize == at)?;
    (ORIGINALS[lot].load(Ordering::Acquire) != 0).then_some(&ENTRY)
}

pub(in crate::jobs) const fn lot(at: u32) -> usize {
    let mut i = 0;
    while LOTS[i].at != at {
        i += 1;
    }
    i
}

pub(in crate::jobs) unsafe fn ahead(lot: usize, set: usize, piece: u32) {
    if let Some(&base) = BASE.get() {
        unsafe { LOTS[lot].prepare(base, set, piece) };
    }
}

unsafe extern "win64" fn prepare<const N: usize>(first: usize, second: usize, third: u32) {
    let lot = &LOTS[N];
    unsafe {
        let (set, piece) = match lot.form {
            Form::Owner => (first, second as u32),
            Form::Job => (read(first + 8), read(second + 0x20)),
            Form::Visitor => (first, third),
        };
        lot.prepare(*BASE.get().unwrap(), set, piece);
    }
}

#[unsafe(naked)]
unsafe extern "win64" fn piece<const N: usize>() {
    core::arch::naked_asm!(
        "push rcx",
        "push rdx",
        "push r8",
        "push r9",
        "sub rsp, 0x68",
        "vmovups [rsp + 0x20], xmm0",
        "vmovups [rsp + 0x30], xmm1",
        "vmovups [rsp + 0x40], xmm2",
        "vmovups [rsp + 0x50], xmm3",
        "call {prepare}",
        "vmovups xmm0, [rsp + 0x20]",
        "vmovups xmm1, [rsp + 0x30]",
        "vmovups xmm2, [rsp + 0x40]",
        "vmovups xmm3, [rsp + 0x50]",
        "add rsp, 0x68",
        "pop r9",
        "pop r8",
        "pop rdx",
        "pop rcx",
        "jmp qword ptr [rip + {originals} + {at}]",
        prepare = sym prepare::<N>,
        originals = sym ORIGINALS,
        at = const N * 8,
    )
}

macro_rules! pieces {
    ($($n:literal)*) => {
        [$(piece::<$n> as unsafe extern "win64" fn()),*]
    };
}

static PIECES: [unsafe extern "win64" fn(); LOTS.len()] = pieces!(
    0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19
    20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39
    40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59
    60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79
    80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99
    100
);

pub(super) fn install() {
    let mut heads = blake3::Hasher::new();
    for lot in &LOTS {
        let head = (base() + lot.at as usize) as *const u8;
        heads.update(unsafe { std::slice::from_raw_parts(head, usize::from(lot.head)) });
    }
    if heads.finalize().to_hex().as_str() != HEADS {
        crate::log::warn!("body: keeping the title's lots, instructions differ");
        return;
    }
    if BASE.set(base()).is_err() {
        return;
    }
    for ((lot, piece), original) in LOTS.iter().zip(PIECES).zip(&ORIGINALS) {
        over(
            "lot",
            lot.at as usize,
            &ENTRY,
            &[],
            piece as usize,
            original,
        );
    }
}
