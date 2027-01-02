//! The frame's slot of an object in its parent's matrices, when the title's own look-up fails.
//! Every frame one job fills a table (object key to slot) and later jobs look each object up. The title
//! goes on without a check when an object is not in it and reads through a null pointer (+0x4f14120).
//! An object's key holds the generation of its place in the pool, so a key made before and one made after
//! the object was replaced differ. The answer here says which of the causes it was, and lets the frame go on.

use crate::jobs::image::unchanged;
use crate::patching::detour::jump_stub;
use crate::patching::near::absolute_jump;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// The look-up with what its answer is used for, and the end of a failed one. The part between is not
/// needed here, and other hooks may change it.
const CODE: [(usize, usize, &str); 2] = [
    (
        0x4f1_3a50,
        0x4f1_4158,
        "54bcbda52f7c4c77fc149b052530ca029e82d2777a44173e6ed247867b82c813",
    ),
    (
        0x4f1_46b2,
        0x4f1_46d7,
        "722d589206a6922e76c29a8eab2a4f23a1b5473246ec32c0c971c6b120434b6e",
    ),
];
/// `xor r12d, r12d` and the jump to [`FOUND`], where every failed look-up ends.
const MISSING: usize = 0x4f1_46cf;
const MISSING_CODE: [u8; 8] = [0x45, 0x31, 0xe4, 0xe9, 0xba, 0xf4, 0xff, 0xff];
const FOUND: usize = 0x4f1_3b91;

const POOLS: usize = 0xabb_e7c0;
const TABLE_GROUPS: usize = 0x876_fc48;
const TABLE: usize = 0x876_fc50;

/// Pool place and kind; the rest of a key is the generation.
const PLACE: u32 = 0x003f_ffff;
const MODELS: u8 = 0xc;
const MATRIX_KIND_COUNT: usize = 0x98;

#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    key: u32,
    slot: u16,
    first_matrix: u16,
}

#[repr(C, align(16))]
struct Group {
    /// The top bit is set in an unused place.
    tags: [u8; 16],
    entries: [Entry; 16],
}

const _: () = assert!(size_of::<Group>() == 0x90);

struct Spare(UnsafeCell<Entry>);
// The title only reads an entry a look-up gives it, and this one is never written.
unsafe impl Sync for Spare {}
static SPARE: Spare = Spare(UnsafeCell::new(Entry {
    key: 0,
    slot: 0,
    first_matrix: 0,
}));

static BASE: AtomicUsize = AtomicUsize::new(0);
static MISSED: AtomicU32 = AtomicU32::new(0);

#[derive(Debug, PartialEq, Eq)]
enum Why {
    /// The key is in the table by now: it was looked up before the table was filled.
    Early,
    /// The object's place is in the table with another generation: it was replaced in between.
    Replaced,
    Absent,
}

fn search(table: &[Group], key: u32) -> (Why, Option<&Entry>) {
    let entries = || {
        table.iter().flat_map(|group| {
            group
                .tags
                .iter()
                .zip(&group.entries)
                .filter(|(tag, _)| **tag & 0x80 == 0)
                .map(|(_, entry)| entry)
        })
    };
    if let Some(entry) = entries().find(|entry| entry.key == key) {
        return (Why::Early, Some(entry));
    }
    match entries().find(|entry| entry.key & PLACE == key & PLACE) {
        Some(entry) => (Why::Replaced, Some(entry)),
        None => (Why::Absent, None),
    }
}

/// The key as the title makes it (+0x4f13aa4).
unsafe fn key_of(object: *const u8, base: usize) -> u32 {
    unsafe {
        let kind = object.add(0x30).read();
        let pool = ((base + POOLS) as *const *const u8)
            .add(kind as usize)
            .read();
        let start = pool.cast::<usize>().read();
        let stride = pool.add(8).cast::<u32>().read() as usize;
        let generations = pool.add(0x28).cast::<*const u32>().read();
        let index = (object.addr().wrapping_sub(start) / stride) as u32 & 0x1_ffff;
        let generation = generations.add(index as usize).read();
        (u32::from(kind & 0x1f) << 17) | index | ((generation << 5) & 0xffc0_0000)
    }
}

/// Whether the parent has room for the object at its first slot: for a frame its parts then stand in a
/// neighbour's place, which is better than a crash.
unsafe fn fits(object: *const u8, parent: *const u8) -> bool {
    unsafe {
        if object.add(0x30).read() != MODELS {
            return parent.add(0x358).cast::<u32>().read() != 0;
        }
        let parts = object.add(0x110).cast::<*const u8>().read();
        !parts.is_null()
            && u32::from(parts.add(MATRIX_KIND_COUNT).cast::<u16>().read())
                <= parent.add(0x364).cast::<u32>().read()
    }
}

unsafe extern "win64" fn missing(object: *const u8, parent: *const u8) -> *const Entry {
    let base = BASE.load(Ordering::Relaxed);
    unsafe {
        let key = key_of(object, base);
        let groups = ((base + TABLE_GROUPS) as *const u32).read_volatile();
        let table = ((base + TABLE) as *const *const Group).read_volatile();
        let table = if table.is_null() {
            &[]
        } else {
            std::slice::from_raw_parts(table, groups as usize)
        };
        let (why, entry) = search(table, key);
        let times = MISSED.fetch_add(1, Ordering::Relaxed) + 1;
        let given = match entry {
            Some(entry) => std::ptr::from_ref(entry),
            None if fits(object, parent) => SPARE.0.get().cast_const(),
            None => std::ptr::null(),
        };
        if times <= 8 || times.is_power_of_two() {
            crate::log::warn!(
                times,
                ?why,
                object = format_args!("{object:p}"),
                key = format_args!("{key:#x}"),
                key_in_table = format_args!("{:#x}", entry.map_or(0, |entry| entry.key)),
                parent = format_args!("{parent:p}"),
                given = !given.is_null(),
                "simulation: an object has no slot in its parent this frame"
            );
        }
        given
    }
}

/// At [`MISSING`] only `rbx`, `rsi`, `rdi`, `r14` and the stack are still needed, and the stack is as for
/// one of the function's own calls.
fn stub(hook: usize, found: usize) -> Vec<u8> {
    let mut code = vec![0x48, 0x89, 0xf9, 0x48, 0x89, 0xf2, 0x48, 0xb8]; // mov rcx, rdi; mov rdx, rsi; mov rax, hook
    code.extend(hook.to_le_bytes());
    code.extend([0xc5, 0xf8, 0x77, 0xff, 0xd0, 0x49, 0x89, 0xc4]); // vzeroupper; call rax; mov r12, rax
    code.extend(absolute_jump(found));
    code
}

pub(super) unsafe fn install(base: usize) {
    let same = CODE
        .iter()
        .all(|&(start, end, expected)| unchanged(start, end, expected));
    if !same {
        crate::log::warn!(
            "simulation: a failed look-up of an object's slot is not caught, instructions differ"
        );
        return;
    }
    BASE.store(base, Ordering::Relaxed);
    let stub = stub(missing as *const () as usize, base + FOUND);
    match unsafe { jump_stub(base + MISSING, &MISSING_CODE, &stub) } {
        Ok(()) => crate::log::info!("simulation: a failed look-up of an object's slot is caught"),
        Err(error) => {
            crate::log::warn!(%error, "simulation: a failed look-up of an object's slot is not caught")
        }
    }
}
