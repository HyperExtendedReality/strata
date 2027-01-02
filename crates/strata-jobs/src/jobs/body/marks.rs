use super::view::{Part, Seen};
use crate::jobs::image::{Code, base, call, fetch, fetch_owned, place, read, same, title};
use crate::patching::replace::ReplaceError;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

type Lods = unsafe extern "win64" fn(*const Span);

#[repr(C)]
pub(in crate::jobs) struct Span {
    first: *const Seen,
    count: u32,
}

static TITLE: OnceLock<Lods> = OnceLock::new();
static LISTED: AtomicBool = AtomicBool::new(false);

const MATERIALS: usize = 0x4e6_6d30;
const MOST: usize = 320;
const SEEN: usize = 64;
const STATES: usize = 128;
const LIT: usize = 0x650_0c90;
const PLACED: usize = 0x4a;

unsafe fn entity(entity: usize) {
    fetch(entity);
    fetch(entity + 0x40);
    fetch_owned(entity + 0x90);
    fetch_owned(entity + 0xc8);
}

unsafe fn owner(base: usize, entity: usize) {
    unsafe {
        let shape = read::<usize>(entity + 0x20);
        fetch(shape + 0x30);
        fetch(shape + 0x84);
        let handle = read::<u32>(entity + 0x9c);
        let class = read::<u8>(entity + 0x30);
        let index = handle as usize & 0x1_ffff;
        fetch_owned(read::<usize>(base + 0xab7_5fb0 + usize::from(class) * 16) + (index >> 3) * 4);
        if class & 0xfe == 0xc {
            fetch(entity + 0x100);
        }
        if let Some(part) = Part::of(base, handle, class, PLACED) {
            fetch(part.index);
        }
    }
}

unsafe fn placed(base: usize, entity: usize) {
    unsafe {
        let (handle, class) = (read(entity + 0x9c), read(entity + 0x30));
        if let Some(at) = Part::of(base, handle, class, PLACED).and_then(|part| part.at()) {
            fetch(at + 0x20);
            fetch(at + 0x40);
        }
    }
}

pub(in crate::jobs) unsafe fn listed(list: *const u8) {
    if !LISTED.load(Ordering::Relaxed) {
        return;
    }
    unsafe {
        let base = base();
        let count = (list.add(4).cast::<u32>().read() as usize).min(MOST);
        let seen = std::slice::from_raw_parts(list.add(0x10).cast::<Seen>(), count);
        let held = |i: usize| seen.get(i).map_or(0, Seen::held);
        for i in 0..count + 24 {
            match held(i) {
                0 => {}
                at => entity(at),
            }
            match i.checked_sub(12).map_or(0, held) {
                0 => {}
                at => owner(base, at),
            }
            match i.checked_sub(24).map_or(0, held) {
                0 => {}
                at => placed(base, at),
            }
        }
    }
}

unsafe fn lod(entity: usize) -> usize {
    unsafe {
        match read::<usize>(entity + 0x28) {
            0 => 0,
            model => model + 0x18,
        }
    }
}

impl Span {
    pub(in crate::jobs) fn entities(&self) -> (*const u8, u32) {
        (self.first.cast(), self.count)
    }
}

unsafe fn views(base: usize) -> u64 {
    [
        0x8fd_c4e0, 0x8fd_c4e8, 0x98e_6410, 0x98e_6418, 0x98e_6420, 0x98e_6428,
    ]
    .iter()
    .fold(0, |mask, at| mask | unsafe { read::<u64>(base + at) })
}

unsafe fn used(model: usize) -> u32 {
    unsafe { read::<u32>(model + 0x10) >> 22 & ((1 << read::<u32>(model + 4).min(9)) - 1) }
}

unsafe fn warm(base: usize, entities: &[usize]) {
    let mut models = [const { MaybeUninit::<(usize, usize)>::uninit() }; SEEN];
    let mut states = [const { MaybeUninit::<(usize, usize)>::uninit() }; STATES];
    unsafe {
        let mut left = 0;
        for &entity in entities {
            let (entity, asked) = (entity & !1, entity & 1 != 0);
            if asked || read::<u8>(entity + 0x33) & 1 != 0 {
                let model = lod(entity);
                if model != 0 {
                    fetch(model);
                    models[left].write((entity, model));
                    left += 1;
                }
            }
        }
        let models = models[..left].assume_init_ref();
        for &(_, model) in models {
            if used(model) != 0 {
                fetch(read(model + 8));
            }
        }
        left = 0;
        for &(entity, model) in models {
            let mut used = used(model);
            while used != 0 && left < STATES {
                let list = read::<usize>(model + 8);
                let state = read::<usize>(list + used.trailing_zeros() as usize * 8);
                used &= used - 1;
                if state != 0 {
                    fetch(state);
                    states[left].write((entity, state));
                    left += 1;
                }
            }
        }
        for &(entity, state) in states[..left].assume_init_ref() {
            if read::<usize>(state) == base + LIT {
                fetch(state + 0x54);
                fetch(state + 0x70);
                fetch(read::<usize>(entity + 0x20) + 0x5c);
            }
        }
    }
}

pub(in crate::jobs) unsafe fn materials_ahead(models: &[usize]) {
    if TITLE.get().is_some() {
        unsafe { warm(base(), models) };
    }
}

unsafe extern "win64" fn lods(span: *const Span) {
    let title = TITLE.get().unwrap();
    unsafe {
        let Span { first, count } = span.read();
        if count != 0 {
            let mask = views(base());
            let mut models = [0usize; 64];
            let mut left = 0;
            for seen in std::slice::from_raw_parts(first, (count as usize).min(64)) {
                let entity = seen.held();
                if seen.fade >> 8 & mask != 0 && entity != 0 {
                    fetch(entity + 0x20);
                    fetch(entity + 0x80);
                    models[left] = entity | usize::from(seen.views >> 48 & 1 != 0);
                    left += 1;
                }
            }
            warm(base(), &models[..left]);
        }
        title(span);
    }
}

pub(in crate::jobs) fn materials() -> Option<Lods> {
    TITLE.get().map(|_| lods as Lods)
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let listed = [
        Code(
            0x4f2_ab60,
            0x4f2_b0dd,
            "1c8efab038238696bac3b8525871f59d5c5780744475a0fba84b63ef3d532040",
        ),
        Code(
            0x9_67e0,
            0x9_6e5d,
            "0d48643d9c923f40f1dcd8f6ec0d061240b2cc2d7a90255942821031fcc662bc",
        ),
    ];
    LISTED.store(same("listed entities", &listed), Ordering::Relaxed);
    let materials = [
        Code(
            MATERIALS,
            0x4e6_6e10,
            "d10333e755f7481f3fc1099619024450273d06be67031e595871ba72de2f087c",
        ),
        Code(
            0x4e6_6e10,
            0x4e6_6e8e,
            "04b6e59982e9ad2bf81bff494524717cfb14987a8b0683d98e60065c21bf68df",
        ),
    ];
    if !same("materials", &materials) || TITLE.set(unsafe { title(MATERIALS) }).is_err() {
        return Ok(());
    }
    let with = lods as *const () as usize;
    place(
        "materials",
        &[],
        &[call("materials", 0x3d7_7295, MATERIALS, with)],
    )?;
    Ok(())
}
