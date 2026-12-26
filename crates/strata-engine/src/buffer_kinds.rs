//! Which of the title's buffers only the card uses, told as it creates and
//! releases them. GPL-3.0-or-later.
//!
//! The title says so itself: a buffer object holds how shaders bind it and, in
//! two bits, whether its CPU reads what the card writes. Nothing of the title
//! is changed: its functions run as they are, and the runtime is told.
//!
//! `STRATA_BUFFER_KINDS=0` leaves them alone.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::sites::Function;

/// `create_buffer(buffer, initial) -> bool`.
const CREATE: Function = Function {
    rva: 0x006_DC20,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x56],
    rip_relative: &[],
};
/// Fills a ring with buffers the CPU writes in turn: they are created inside.
const RING_FILL: Function = Function {
    rva: 0x249_59D0,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
    rip_relative: &[],
};
/// Gives back the memory a buffer owns.
const RELEASE: Function = Function {
    rva: 0x4FA_FE10,
    entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
    rip_relative: &[],
};

static CREATE_WAS: AtomicUsize = AtomicUsize::new(0);
static RING_FILL_WAS: AtomicUsize = AtomicUsize::new(0);
static RELEASE_WAS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static RINGS: Cell<u32> = const { Cell::new(0) };
}

/// How a buffer is bound: by shaders that write it, as the target of copies,
/// as the arguments of indirect work.
const WRITTEN: u16 = 0x80;
const COPIED_TO: [u16; 2] = [0x104, 0x108];
const ARGUMENTS: u16 = 0x10;

/// Whether the card writes such a buffer and no CPU reads or writes it but
/// through a lock. (Arguments of indirect work are left out: the runtime reads
/// them to leave out work that is none.)
fn only_the_cards(bind: u16, flags: u16) -> bool {
    let cpu = flags & 3;
    let cpu_reads = (flags >> 3) & 2 != 0;
    let texture = flags & 0x1F80 == 0x980;
    (bind & WRITTEN != 0 || COPIED_TO.contains(&bind))
        && bind & ARGUMENTS == 0
        && cpu <= 1
        && !cpu_reads
        && !texture
}

/// # Safety
/// `at` is readable for `T`.
unsafe fn get<T: Copy>(at: usize) -> T {
    // SAFETY: the caller's promise.
    unsafe { (at as *const T).read_unaligned() }
}

extern "system" fn created(buffer: usize, initial: usize) -> u64 {
    // SAFETY: the title's function as it was, two arguments.
    let was: extern "system" fn(usize, usize) -> u64 =
        unsafe { std::mem::transmute(CREATE_WAS.load(Ordering::Acquire)) };
    // SAFETY: what the caller passed, alive for this call. With an address in
    // it the buffer lies in memory somebody else owns.
    let own = initial == 0 || unsafe { get::<u64>(initial + 0x10) } == 0;
    let made = was(buffer, initial);
    if made as u8 != 0 && own && RINGS.get() == 0 {
        // SAFETY: the buffer, as the title made it.
        let (count, stride, bind, flags, memory) = unsafe {
            (
                get::<u32>(buffer + 8),
                get::<u16>(buffer + 0xC) & 0xFFF,
                get::<u16>(buffer + 0xE),
                get::<u16>(buffer + 0x10),
                get::<u64>(buffer + 0x18),
            )
        };
        if only_the_cards(bind, flags) {
            crate::host::card_buffer(memory, u64::from(count) * u64::from(stride));
        }
    }
    made
}

extern "system" fn ring_filled(ring: usize, flags: u32, factory: usize) -> u64 {
    // SAFETY: the title's function as it was, three arguments.
    let was: extern "system" fn(usize, u32, usize) -> u64 =
        unsafe { std::mem::transmute(RING_FILL_WAS.load(Ordering::Acquire)) };
    RINGS.set(RINGS.get() + 1);
    let filled = was(ring, flags, factory);
    RINGS.set(RINGS.get() - 1);
    filled
}

extern "system" fn released(parts: usize) -> u64 {
    // SAFETY: the title's function as it was, one argument.
    let was: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(RELEASE_WAS.load(Ordering::Acquire)) };
    // SAFETY: what the caller passed, alive for this call.
    crate::host::buffer_gone(unsafe { get::<u64>(parts + 0x18) });
    was(parts)
}

/// # Safety
/// `base` is the mapped image of the build, and none of its code has run.
pub(crate) unsafe fn install(hash: &str, base: usize) {
    if hash != crate::RETAIL_BUILD || crate::off("STRATA_BUFFER_KINDS") {
        return;
    }
    // The release first: a buffer told of and never given back would be taken
    // for the card's once others use its memory.
    for (name, f, hook, was) in [
        (
            "release",
            RELEASE,
            released as *const () as usize,
            &RELEASE_WAS,
        ),
        (
            "ring fill",
            RING_FILL,
            ring_filled as *const () as usize,
            &RING_FILL_WAS,
        ),
        (
            "creation",
            CREATE,
            created as *const () as usize,
            &CREATE_WAS,
        ),
    ] {
        // SAFETY: the caller's image; the entry is compared by the call; the
        // hook has the function's signature.
        if let Err(e) =
            unsafe { crate::detour::detour(base + f.rva, f.entry, f.rip_relative, hook, was) }
        {
            crate::log::warn!("buffer kinds: {name} at title+{:#x} not placed: {e}", f.rva);
            return;
        }
    }
    crate::log::info!("buffer kinds: buffers only the card uses are told (STRATA_BUFFER_KINDS)");
}

#[cfg(test)]
mod tests {
    use super::only_the_cards;

    #[test]
    fn the_titles_own_words_decide() {
        assert!(only_the_cards(0x88, 4) && only_the_cards(0x108, 0));
        assert!(!only_the_cards(0x8, 4), "shaders only read it");
        assert!(!only_the_cards(0x88, 0x14), "the CPU reads it");
        assert!(!only_the_cards(0x98, 4), "arguments");
        assert!(!only_the_cards(0x88, 6), "of the CPU's kind");
    }
}
