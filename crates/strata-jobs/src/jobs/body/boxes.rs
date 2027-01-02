use super::super::alone::masks;
use super::view::Part;
use crate::jobs::image::{base, call, fetch, fetch_owned, place, read, unchanged};
use crate::patching::replace::ReplaceError;
use std::mem::MaybeUninit;
use std::sync::OnceLock;

type Fit = unsafe extern "win64" fn(usize, u32);
type Rebuild = unsafe extern "win64" fn(usize);

struct Functions {
    fit: Fit,
    rebuild: Rebuild,
}

static TITLE: OnceLock<Functions> = OnceLock::new();

const RAGDOLL: usize = 0x61;
const SHAPED: [usize; 2] = [0x45, 0x44];

struct Pool(usize);

impl Pool {
    #[inline(always)]
    unsafe fn at(&self, index: usize) -> usize {
        unsafe {
            let items = read::<usize>(self.0);
            let live = read::<u32>(read::<usize>(self.0 + 0x28) + index * 4);
            if items == 0 || !live & read::<u32>(self.0 + 0x30) != 0 {
                return 0;
            }
            items + index * read::<u32>(self.0 + 8) as usize
        }
    }
}

unsafe fn body(base: usize, fit: usize) -> usize {
    unsafe {
        let entity = read::<usize>(fit + 8) & !0xf;
        if entity == 0 {
            return 0;
        }
        let class = read::<u8>(entity + 0x30);
        let own = if class & 0xfe == 2 {
            match Part::of(base, read(entity + 0x9c), class, RAGDOLL).and_then(|part| part.at()) {
                Some(at) => read::<usize>(at + 0x18),
                None => 0,
            }
        } else {
            0
        };
        if own != 0 && read::<usize>(own + 0x170) != 0 {
            own
        } else {
            read(entity + 0x38)
        }
    }
}

unsafe fn kind(body: usize) -> usize {
    unsafe {
        if read::<u32>(body + 0x10) == 0 {
            return 0;
        }
        read(body + 8)
    }
}

unsafe fn bound(body: usize) -> usize {
    unsafe {
        match kind(body) {
            0 => 0,
            kind => read(kind + 0x20),
        }
    }
}

const WINDOW: usize = 32;
const PARTS: usize = 12;

unsafe fn walks(base: usize, entity: usize) -> bool {
    unsafe {
        let handle = read::<u32>(entity + 0x9c);
        let class = read::<u8>(entity + 0x30);
        SHAPED.iter().all(|&slot| {
            Part::of(base, handle, class, slot)
                .is_some_and(|part| part.items != 0 && part.at().is_some())
        })
    }
}

#[derive(Clone, Copy)]
struct Fitted {
    at: usize,
    walks: bool,
}

unsafe fn prepare(base: usize, owner: usize, index: u32) {
    unsafe {
        let whole = u32::from(read::<u16>(owner + 0x20));
        let (list, start) = if whole > index {
            (read::<usize>(owner + 0x18), 0)
        } else {
            (read::<usize>(owner + 0x30), whole)
        };
        let piece = list + (index - start) as usize * 32;
        let count = usize::from(read::<u16>(piece + 8)).min(WINDOW);
        let ids = read::<usize>(piece);
        let pool = Pool(read(base + 0x99a_ae78));
        let mut held = [const { MaybeUninit::uninit() }; WINDOW];
        let mut left = 0;
        for i in 0..count {
            let at = pool.at(usize::from(read::<u16>(ids + i * 2)));
            if at != 0 {
                fetch_owned(at + 8);
                fetch_owned(at + 0x30);
                held[left].write(Fitted { at, walks: false });
                left += 1;
            }
        }
        let held = std::slice::from_raw_parts_mut(held.as_mut_ptr().cast::<Fitted>(), left);
        for fitted in held.iter() {
            let entity = read::<usize>(fitted.at + 8) & !0xf;
            fetch(entity + 0x30);
            fetch(entity + 0x9c);
        }
        for fitted in held.iter() {
            let entity = read::<usize>(fitted.at + 8) & !0xf;
            if entity != 0
                && let Some(part) =
                    Part::of(base, read(entity + 0x9c), read(entity + 0x30), RAGDOLL)
            {
                fetch(part.index);
            }
        }
        for fitted in held.iter_mut() {
            let entity = read::<usize>(fitted.at + 8) & !0xf;
            fitted.at = body(base, fitted.at);
            if fitted.at != 0 {
                fitted.walks = walks(base, entity);
                fetch(fitted.at + 8);
                if fitted.walks {
                    fetch(fitted.at + 0x50);
                    fetch(fitted.at + 0x80);
                } else {
                    fetch(fitted.at + 0x156);
                }
            }
        }
        for fitted in held.iter().filter(|fitted| fitted.at != 0) {
            fetch(kind(fitted.at) + 0x20);
        }
        for fitted in held.iter_mut().filter(|fitted| fitted.at != 0) {
            let at = bound(fitted.at);
            fitted.at = if fitted.walks { at } else { 0 };
            if at != 0 {
                fetch(at + 0x10);
                fetch(at + if fitted.walks { 0x70 } else { 0x4c });
                if fitted.walks {
                    fetch(at + 0x9a);
                }
            }
        }
        for fitted in held.iter_mut().filter(|fitted| fitted.at != 0) {
            if read::<u8>(fitted.at + 0x10) != 6 {
                fitted.at = 0;
                continue;
            }
            fetch(read(fitted.at + 0x70));
        }
        for fitted in held.iter().filter(|fitted| fitted.at != 0) {
            let parts = read::<usize>(fitted.at + 0x70);
            let poses = read::<usize>(fitted.at + 0x78);
            let count = usize::from(read::<u16>(fitted.at + 0x9a));
            for i in (count.saturating_sub(PARTS)..count).rev() {
                fetch(read::<usize>(parts + i * 8) + 0x20);
                fetch(poses + i * 64);
            }
        }
    }
}

unsafe extern "win64" fn fit(owner: usize, index: u32) {
    let title = TITLE.get().unwrap();
    unsafe {
        prepare(base(), owner, index);
        (title.fit)(owner, index);
    }
}

struct Marked {
    words: usize,
    count: usize,
    word: usize,
    bits: u32,
}

impl Marked {
    unsafe fn next(&mut self) -> Option<usize> {
        while self.bits == 0 {
            self.word = self.word.wrapping_add(1);
            if self.word >= self.count {
                self.word = self.count;
                return None;
            }
            self.bits = unsafe { read(self.words + self.word * 4) };
        }
        let bit = self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        Some((self.word & 0xfff) * 32 + bit)
    }
}

const RING: usize = 16;

struct Ahead {
    marked: Marked,
    ring: [usize; RING],
    turn: usize,
}

impl Ahead {
    unsafe fn step(&mut self, pool: &Pool) {
        unsafe {
            let turn = self.turn;
            self.turn += 1;
            let entity = match self.marked.next() {
                Some(index) => pool.at(index),
                None => 0,
            };
            self.ring[turn % RING] = entity;
            if entity != 0 {
                fetch(entity);
                fetch(entity + 0x110);
                fetch_owned(entity + 0xe0);
            }
            let entity = self.ring[turn.wrapping_sub(4) % RING];
            if entity != 0 {
                fetch(read::<usize>(entity + 0x110) + 0x90);
                fetch_owned(read::<usize>(entity + 0x20) + 0x30);
                fetch(read(entity + 0x10));
            }
            let entity = self.ring[turn.wrapping_sub(8) % RING];
            if entity != 0 {
                let model = read::<usize>(entity + 0x110);
                let boxes = read::<usize>(model + 0x90);
                for i in 0..usize::from(read::<u16>(model + 0x98)).min(4) {
                    fetch(boxes + i * 64);
                }
                match read::<usize>(entity + 0x10) {
                    0 => {}
                    first => fetch(read(first)),
                }
            }
        }
    }
}

unsafe extern "win64" fn scenes() {
    let title = TITLE.get().unwrap();
    unsafe {
        let base = base();
        let swift = masks::on();
        let count = read::<u32>(base + 0x77b_e8e0) as usize;
        let words = read::<usize>(base + 0x77b_e8d8);
        if count != 0 {
            let pool = Pool(read(base + 0xa9e_c948));
            let mut ahead = Ahead {
                marked: Marked {
                    words,
                    count,
                    word: usize::MAX,
                    bits: 0,
                },
                ring: [0; RING],
                turn: 0,
            };
            for _ in 0..12 {
                ahead.step(&pool);
            }
            for word in 0..count {
                let at = (words + word * 4) as *const u32;
                if at.read_volatile() == 0 {
                    continue;
                }
                for bit in 0..32 {
                    if at.read_volatile() >> bit & 1 == 0 {
                        continue;
                    }
                    ahead.step(&pool);
                    let entity = pool.at((word & 0xfff) * 32 + bit);
                    match entity {
                        0 => {}
                        _ if swift => masks::rebuild(entity, true),
                        _ => (title.rebuild)(entity),
                    }
                }
            }
        }
        if read::<u32>(base + 0x77b_e8e4) != 0 {
            let count = read::<u32>(base + 0x77b_e8e0) as usize;
            if count != 0 {
                std::ptr::write_bytes(read::<*mut u32>(base + 0x77b_e8d8), 0, count);
            }
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let base = base();
    let functions = unsafe {
        Functions {
            fit: std::mem::transmute::<usize, Fit>(base + 0x3e6_c380),
            rebuild: std::mem::transmute::<usize, Rebuild>(base + 0x4ea_f350),
        }
    };
    if TITLE.set(functions).is_err() {
        return Ok(());
    }
    if unchanged(
        0x3e6c380,
        0x3e6c5c3,
        "6c5d9f78beaadf082a1b31e78530fb0df5751eaf1b1585afb2a07e7fa474f0aa",
    ) && unchanged(
        0x37ec120,
        0x37ec413,
        "d1fbdabb387fc31817481b9f11fe6d47dde9edad4444de3761dce8be4e44721d",
    ) && unchanged(
        0x4e258f0,
        0x4e25935,
        "600a322f0ba3853325b375087dabcc080cea814368953233d1a6b24c1f991fe4",
    ) && unchanged(
        0x5383431,
        0x538359a,
        "b038d8b19ab4ac74faedea4b4290a459c15a7198e8d23b77b800f617ea5b7f7f",
    ) {
        place(
            "boxes",
            &[],
            &[
                call("fit", 0x3e6c050, 0x3e6c380, fit as *const () as usize),
                call("fit_next", 0x3e6c0f1, 0x3e6c380, fit as *const () as usize),
            ],
        )?;
    }
    if unchanged(
        0x4eaf250,
        0x4eaf350,
        "4106546658b2f52170c3e836c35890f0825f7dea6fd774bace4fb22a379908b1",
    ) && unchanged(
        0x4eaf350,
        0x4eaf4fa,
        "d866a5b3a955b64cfe53b85e1d97a088f9b94f4572915881cb0278e9a842d42e",
    ) {
        place(
            "scenes",
            &[],
            &[call(
                "scenes",
                0x3d83314,
                0x4eaf250,
                scenes as *const () as usize,
            )],
        )?;
    }
    Ok(())
}
