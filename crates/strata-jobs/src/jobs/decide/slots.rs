use crate::jobs::image::{base, over, unchanged};
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;

type Rebuild = unsafe extern "win64" fn(*mut u8);
type Layer = unsafe extern "win64" fn(*mut u8, *mut Chosen);
type Add = unsafe extern "win64" fn(*mut Values, u32, *mut u8);

const UPDATE: u8 = 8;
const SLOTS: usize = 21;
const NONE: u8 = 0x1e;
const KIND: u8 = 0x23;
const SIZE: usize = size_of::<Value>();

struct Functions {
    rebuild: Rebuild,
    layer: Layer,
    add: Add,
    keys: *const u32,
    part: *const u8,
}

unsafe impl Send for Functions {}
unsafe impl Sync for Functions {}

static TITLE: OnceLock<Functions> = OnceLock::new();
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
#[repr(C)]
struct Chosen {
    layer: u32,
    changed: u8,
}

#[repr(C)]
struct Values {
    lookup: usize,
    memory: *mut u8,
    digest: u64,
    kinds: u64,
    keys: u32,
    count: u16,
    used: u16,
    room: u16,
    serial: u16,
}

#[repr(C)]
struct Value {
    owner: u64,
    key: u32,
    serial: u16,
    size: u8,
    kind: u8,
    pointer: *mut u8,
}

const _: () = assert!(size_of::<Values>() == 0x30 && SIZE == 0x18);

unsafe fn read<T: Copy>(at: *const u8, offset: usize) -> T {
    unsafe { at.add(offset).cast::<T>().read_unaligned() }
}

unsafe fn values(title: &Functions, object: *mut u8, layer: u8) -> Option<*mut u8> {
    unsafe {
        let entity: *const u8 = read(object, 8);
        let row = usize::from(title.part.read()) * 6;
        let slot: u8 = read(
            entity
                .wrapping_add(row)
                .wrapping_offset(isize::from(layer as i8)),
            0x19,
        );
        if slot == NONE {
            return None;
        }
        let part: *const u8 = read(entity, 0xa0 + usize::from(slot) * 8);
        if part.is_null() {
            return None;
        }
        let holder: *mut u8 = read(part, 0x18);
        (!holder.is_null()).then_some(holder)
    }
}

unsafe fn fill(title: &Functions, object: *mut u8, layer: u8) {
    unsafe {
        if read::<u8>(object, 0x104) == 1 {
            (title.rebuild)(object);
        }
        let Some(holder) = values(title, object, layer) else {
            return;
        };
        let mut chosen = Chosen::default();
        (title.layer)(object, &mut chosen);
        let stride = chosen.layer as usize * 0x48;
        let slots = object.add(0x18).cast::<*mut u8>();
        let list = holder
            .add(0x18 + read::<u32>(holder, 0x10) as usize * 0x30)
            .cast::<Values>();
        let used = (*list).used;
        let room = (*list).room;
        if usize::from(used) + SLOTS * SIZE > usize::from(room) {
            for index in 0..SLOTS {
                let mut pointer = slots.add(index).read();
                if !pointer.is_null() {
                    pointer = pointer.add(stride);
                    pointer.add(0x44).write(chosen.changed);
                }
                let list = holder
                    .add(0x18 + read::<u32>(holder, 0x10) as usize * 0x30)
                    .cast::<Values>();
                (title.add)(list, title.keys.add(index).read(), pointer);
            }
            return;
        }
        let serial = (*list).serial;
        let mut at = (*list)
            .memory
            .add(usize::from(room) - usize::from(used))
            .cast::<Value>();
        let mut keys = (*list).keys;
        for index in 0..SLOTS {
            let mut pointer = slots.add(index).read();
            if !pointer.is_null() {
                pointer = pointer.add(stride);
                pointer.add(0x44).write(chosen.changed);
            }
            let key = title.keys.add(index).read();
            keys |= 1 << (key & 31);
            at = at.sub(1);
            let kept = (&raw const (*at).serial).read_unaligned() & 0xe000;
            ptr::write_unaligned(
                at,
                Value {
                    owner: 0,
                    key,
                    serial: kept | serial.wrapping_add(index as u16 + 1) & 0xfff,
                    size: SIZE as u8,
                    kind: KIND,
                    pointer,
                },
            );
        }
        (*list).kinds |= 1 << KIND;
        (*list).keys = keys;
        (*list).count = (*list).count.wrapping_add(SLOTS as u16);
        (*list).used = used + (SLOTS * SIZE) as u16;
        (*list).serial = serial & 0xf000 | serial.wrapping_add(SLOTS as u16) & 0xfff;
    }
}

unsafe extern "win64" fn told(object: *mut u8, message: u8, layer: u8, _: *const u8) {
    unsafe {
        if message != UPDATE {
            return;
        }
        fill(TITLE.get().unwrap_unchecked(), object, layer)
    }
}

pub(super) fn install() {
    if !unchanged(
        0x2ba_9ca0,
        0x2ba_9d9b,
        "661a9e8ce80d89b74c6d6a975269819ac58a01cc509e6d49228454fa4d51b332",
    ) || !unchanged(
        0x483_8b30,
        0x483_8b41,
        "b5cc726310b9032496d93e2097285eff3b2c6f5a504de0769a007789b7718c89",
    ) || !unchanged(
        0x4da_2cd0,
        0x4da_2ed5,
        "74a9fd3c80f13d6a576fe7a9a6c4d1a3fb5e9f3c4f0ae00214ce506953422960",
    ) || !unchanged(
        0x4da_2ee0,
        0x4da_2f96,
        "00ed4d800ab0655dd09b37557f7e5de2f6632c1f28a7b97f6650a862be58b2f9",
    ) || !unchanged(
        0x676_c8cc,
        0x676_c8fc,
        "3dc92a1c9e2eb968786769ff9f63824e027388d40ac9c191a010177da7b0bf3c",
    ) || !unchanged(
        0x668_13d0,
        0x668_1424,
        "732a4c854010c0f29179ea98286b4e8afb4c0cf859cb628bce250b43a64f6bb0",
    ) {
        crate::log::warn!("animation slots: keeping the title's own");
        return;
    }
    let base = base();
    let functions = unsafe {
        Functions {
            rebuild: std::mem::transmute::<usize, Rebuild>(base + 0x2ba_9da0),
            layer: std::mem::transmute::<usize, Layer>(base + 0x55b_51a0),
            add: std::mem::transmute::<usize, Add>(base + 0x4da_2cd0),
            keys: (base + 0x668_13d0) as *const u32,
            part: (base + 0xabb_e908) as *const u8,
        }
    };
    if TITLE.set(functions).is_err() {
        return;
    }
    over(
        "animation_slots",
        0x2ba_9ca0,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        &[],
        told as *const () as usize,
        &ORIGINAL,
    );
}
