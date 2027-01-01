//! Constant heap (`STRATA_FIX_CONSTANT_HEAP`): things that come in while the
//! heap for their shader constants is full get room of their own.
//!
//! Every drawable takes its constants from 18 MiB of 16-byte units
//! (`+0xF9F00`). With no run of free units left the title marks all of the
//! heap used, with one locked write a unit, and answers the 16 bytes before it.
//! No caller looks: they write over what lies there, and from then on nothing
//! finds room. A far camera with a narrow view gets there.
//!
//! The two places that find no room now take a block from an overflow, and the
//! free, which checks nothing either, gives it back there. Where the overflow
//! lies is not free: the card is given a block as an offset into one buffer over
//! the title's graphics regions (`+0x1E86440`), and reads zeros past its end. So
//! the one reservation for those regions is made [`TAIL`] longer, which the buffer
//! follows, and the tail is filled [`CHUNK`] by chunk as it is needed. Until
//! then it is address space only. Where the longer reservation is refused the
//! title's own is made, and a full heap then only answers as before, without
//! being marked used. GPL-3.0-or-later.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};

use super::{Change, Guard};
use crate::detour::far_jump;

/// The reservation of all regions: `call XMemVirtualAlloc`, its size in rsi too.
const RESERVE: (usize, &[u8]) = (0x1E8_649A, &[0xE8, 0x21, 0x98, 0x0B, 0x04]);
/// The last region takes what the four splits before it left.
const LAST_REGION: (usize, &[u8]) = (0x1E8_666C, &[0xE8, 0x4F, 0x96, 0x0B, 0x04]);
/// `call [VirtualFree]`, as the title splits.
const SPLIT: (usize, &[u8]) = (0x1E8_64CD, &[0xFF, 0x15, 0x9D, 0xD5, 0x90, 0x04]);
const VIRTUAL_FREE: usize = 0x679_3A70;
/// No run: `mov r8d, -1; mov r14d, r15d`. rcx: where the block goes, rdx: units.
const NO_RUN: (usize, &[u8]) = (
    0xF_A018,
    &[0x41, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0x45, 0x89, 0xFE],
);
/// Not one free unit: `mov r14d, -1; jmp`; now `jmp NO_RUN`.
const ALL_USED: (usize, &[u8]) = (0xF_9FE9, &[0x41, 0xBE, 0xFF, 0xFF, 0xFF, 0xFF, 0xEB, 0x14]);
const TO_NO_RUN: [u8; 8] = [0xEB, 0x2D, 0xFF, 0xFF, 0xFF, 0xFF, 0xEB, 0x14];
/// `mov [rcx], rax; mov qword [rcx+8], 0`, then the pops.
const GIVEN: (usize, &[u8]) = (
    0xF_A09A,
    &[0x48, 0x89, 0x01, 0x48, 0xC7, 0x41, 0x08, 0, 0, 0, 0],
);
/// The free: `lea rax, [rdx+r8-1]`. rcx: the block, rdx: its bytes.
const FREE: (usize, &[u8]) = (0x4FB_0330, &[0x4A, 0x8D, 0x44, 0x02, 0xFF]);
/// `jmp [import]` of `XMemVirtualAlloc`, `XMemAllocatePhysicalPages` and
/// `XMemMapPhysicalPages`.
const VIRTUAL_ALLOC: (usize, &[u8]) = (0x5F3_FCC0, &[0xFF, 0x25, 0x92, 0x3D, 0x85, 0]);
const ALLOCATE_PAGES: (usize, &[u8]) = (0x5F3_FCD0, &[0xFF, 0x25, 0x3A, 0x3D, 0x85, 0]);
const MAP_PAGES: (usize, &[u8]) = (0x5F3_FCE0, &[0xFF, 0x25, 0x5A, 0x3D, 0x85, 0]);

/// The heap's first byte, then its size.
const HEAP: usize = 0x760_E158;
/// Where the card's buffer starts: blocks are 32-bit offsets from it.
const CARD_BASE: usize = 0x75D_F140;

const TAIL: usize = 256 << 20;
const CHUNK: usize = 4 << 20;
const PAGE: usize = 64 << 10;
const UNIT: usize = 16;
/// `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`.
const SPLIT_OFF: u32 = 0x8002;
/// What the title asks for the region its heap lies in, and for its pages.
const REGION: (u32, u64, u32) = (0x2040_6000, 0x27, 0x2404);
const PAGE_FLAGS: u64 = 0x280;

type Alloc = unsafe extern "system" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void;
type Free = unsafe extern "system" fn(*mut c_void, usize, u32) -> i32;
type Pages = unsafe extern "system" fn(u64, *mut usize, *mut usize) -> i32;
type Map = unsafe extern "system" fn(*mut c_void, usize, *const usize) -> *mut c_void;

static BASE: AtomicUsize = AtomicUsize::new(0);
/// The bytes the reservation is longer by: [`TAIL`] or 0.
static LONGER: AtomicUsize = AtomicUsize::new(0);
/// Where the tail starts, once it is a piece of its own; 0: there is none.
static TAIL_AT: AtomicUsize = AtomicUsize::new(0);
static STRANGERS: AtomicUsize = AtomicUsize::new(0);
static OVERFLOW: Mutex<Overflow> = Mutex::new(Overflow::new());

/// A piece of the overflow: a bit for each unit, set while it is free, as in the
/// title's own, which frees parts of blocks and several as one.
struct Chunk {
    at: usize,
    free: Vec<u64>,
    /// Where the last search ended.
    next: usize,
}

impl Chunk {
    const UNITS: usize = CHUNK / UNIT;

    fn new(at: usize) -> Self {
        let free = vec![u64::MAX; Self::UNITS / 64];
        Self { at, free, next: 0 }
    }

    fn run(&self, need: usize, from: usize, to: usize) -> Option<usize> {
        let (mut start, mut unit) = (from, from);
        while unit < to {
            let word = self.free[unit / 64];
            if word == 0 {
                unit = (unit / 64 + 1) * 64;
                start = unit;
                continue;
            }
            let is_free = word >> (unit % 64) & 1 != 0;
            unit += 1;
            if !is_free {
                start = unit;
            } else if unit - start == need {
                return Some(start);
            }
        }
        None
    }

    fn give(&mut self, need: usize) -> Option<usize> {
        let again = (self.next + need).min(Self::UNITS);
        let first = self
            .run(need, self.next, Self::UNITS)
            .or_else(|| self.run(need, 0, again))?;
        for unit in first..first + need {
            self.free[unit / 64] &= !(1 << (unit % 64));
        }
        self.next = first + need;
        Some(self.at + first * UNIT)
    }

    fn take_back(&mut self, at: usize, units: usize) {
        let first = (at - self.at) / UNIT;
        for unit in first..first.saturating_add(units).min(Self::UNITS) {
            self.free[unit / 64] |= 1 << (unit % 64);
        }
    }
}

struct Overflow {
    chunks: Vec<Chunk>,
    refused: bool,
}

impl Overflow {
    const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            refused: false,
        }
    }

    /// `more(n)` fills the tail's `n`th chunk and answers where it is.
    fn give(&mut self, units: usize, more: impl FnOnce(usize) -> Option<usize>) -> Option<usize> {
        if !(1..=Chunk::UNITS).contains(&units) {
            return None;
        }
        if let Some(at) = self.chunks.iter_mut().rev().find_map(|c| c.give(units)) {
            return Some(at);
        }
        if self.refused {
            return None;
        }
        let Some(at) = more(self.chunks.len()) else {
            self.refused = true;
            return None;
        };
        let mut chunk = Chunk::new(at);
        let block = chunk.give(units);
        self.chunks.push(chunk);
        block
    }

    fn take_back(&mut self, at: usize, units: usize) -> bool {
        let holds = |c: &&mut Chunk| (c.at..c.at + CHUNK).contains(&at);
        let chunk = self.chunks.iter_mut().find(holds);
        chunk.map(|c| c.take_back(at, units)).is_some()
    }
}

fn overflow() -> std::sync::MutexGuard<'static, Overflow> {
    OVERFLOW.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's functions at `base`.
///
/// # Safety
/// `base` is the title's image with its imports resolved.
unsafe fn calls(base: usize) -> (Alloc, Free, Pages, Map) {
    // SAFETY: import thunks with these signatures, compared when the guard went
    // in, and the cell the title calls `VirtualFree` through.
    unsafe {
        (
            std::mem::transmute::<usize, Alloc>(base + VIRTUAL_ALLOC.0),
            std::mem::transmute::<usize, Free>(*((base + VIRTUAL_FREE) as *const usize)),
            std::mem::transmute::<usize, Pages>(base + ALLOCATE_PAGES.0),
            std::mem::transmute::<usize, Map>(base + MAP_PAGES.0),
        )
    }
}

/// The title's reservation of `size` bytes, longer by the tail if that can be.
unsafe extern "system" fn reserve(size: usize) -> *mut c_void {
    // SAFETY: called in the title's place.
    let (alloc, ..) = unsafe { calls(BASE.load(Relaxed)) };
    // SAFETY: the title's own call, its size aside.
    let ask = |size| unsafe { alloc(std::ptr::null_mut(), size, 0x4_2000, 7, 1) };
    // The card's buffer counts its bytes in 32 bits.
    let longer = size.checked_add(TAIL).filter(|&s| s < 1 << 32);
    if let Some(longer) = longer {
        let at = ask(longer);
        if !at.is_null() {
            LONGER.store(TAIL, SeqCst);
            return at;
        }
    }
    LONGER.store(0, SeqCst);
    crate::log::warn!("constant heap: no address space for an overflow of it");
    ask(size)
}

/// The last region's own call. It takes the whole rest, so the tail is split off.
unsafe extern "system" fn last_region(
    at: *mut c_void,
    size: usize,
    kind: u32,
    heap: u64,
    protect: u32,
) -> *mut c_void {
    // SAFETY: called in the title's place.
    let (alloc, free, ..) = unsafe { calls(BASE.load(Relaxed)) };
    if LONGER.load(SeqCst) != 0 {
        let tail = at as usize + size;
        // SAFETY: the end of the reservation made in `reserve`.
        if unsafe { free(tail as *mut c_void, TAIL, SPLIT_OFF) } != 0 {
            TAIL_AT.store(tail, SeqCst);
        } else {
            crate::log::warn!("constant heap: its overflow could not be split off");
        }
    }
    // SAFETY: the title's own call.
    unsafe { alloc(at, size, kind, heap, protect) }
}

/// Fills the tail's `n`th chunk, as the title does its regions.
fn chunk(n: usize) -> Option<usize> {
    let (base, tail) = (BASE.load(Relaxed), TAIL_AT.load(SeqCst));
    if tail == 0 || (n + 1) * CHUNK > TAIL {
        return None;
    }
    let at = tail + n * CHUNK;
    // SAFETY: a global of the title's, written before the heap is made.
    let card = unsafe { *((base + CARD_BASE) as *const usize) };
    if card == 0 || at < card || at + CHUNK - card > 1 << 32 {
        return None;
    }
    let (kind, heap, protect) = REGION;
    let mut pages = [0usize; CHUNK / PAGE];
    let mut got = pages.len();
    // SAFETY: the tail is ours alone, and a chunk of it is taken once.
    unsafe {
        let (alloc, free, allocate, map) = calls(base);
        let last = (n + 1) * CHUNK == TAIL;
        let there = at as *mut c_void;
        let filled = (last || free(there, CHUNK, SPLIT_OFF) != 0)
            && alloc(there, CHUNK, kind, heap, protect) == there
            && allocate(PAGE_FLAGS, &mut got, pages.as_mut_ptr()) != 0
            && got == pages.len()
            && !map(there, pages.len(), pages.as_ptr()).is_null();
        filled.then_some(at)
    }
}

/// A block of `units` for the allocator that found no room.
unsafe extern "system" fn give(units: u32) -> usize {
    let mut overflow = overflow();
    let (had, refused) = (overflow.chunks.len(), overflow.refused);
    let block = overflow.give(units as usize, chunk);
    let now = overflow.chunks.len();
    if now != had {
        crate::log::info!(
            "constant heap: full, its overflow holds {} MiB",
            (now * CHUNK) >> 20
        );
    }
    if overflow.refused && !refused {
        crate::log::warn!("constant heap: full, and no memory for more of an overflow");
    }
    drop(overflow);
    block.unwrap_or_else(|| {
        // The title's own answer.
        // SAFETY: a global of the title's; its allocator runs, so it is written.
        unsafe { *((BASE.load(Relaxed) + HEAP) as *const usize) }.wrapping_sub(UNIT)
    })
}

/// The title frees a block that is not in its heap.
unsafe extern "system" fn take_back(at: usize, bytes: usize) {
    if !overflow().take_back(at, bytes.div_ceil(UNIT)) && STRANGERS.fetch_add(1, Relaxed) == 0 {
        crate::log::warn!("constant heap: a block that is nobody's ({at:#x}) was freed");
    }
}

/// `rax = hook(rdx); rsi += [longer]`.
fn reserve_stub(hook: usize, longer: usize) -> Vec<u8> {
    let mut code = vec![0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xD1, 0x48, 0xB8];
    code.extend(hook.to_le_bytes());
    code.extend([0xFF, 0xD0, 0x48, 0xB9]);
    code.extend(longer.to_le_bytes());
    code.extend([0x48, 0x03, 0x31, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    code
}

/// `rax = hook(rdx)`, rcx kept, and on at `given`. The allocator's seven pushes
/// leave the stack aligned.
fn give_stub(hook: usize, given: usize) -> Vec<u8> {
    let mut code = vec![0x51, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xD1, 0x48, 0xB8];
    code.extend(hook.to_le_bytes());
    code.extend([0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0x59]);
    code.extend(far_jump(given));
    code
}

/// A block in the heap goes on in the title's free, any other to `hook`.
fn free_stub(heap: usize, hook: usize, on: usize) -> Vec<u8> {
    let inside = [FREE.1, &far_jump(on)].concat();
    let mut code = vec![0x49, 0xBA];
    code.extend(heap.to_le_bytes());
    // mov rax, rcx; sub rax, [r10]; cmp rax, [r10+8]; jae past `inside`
    code.extend([0x48, 0x89, 0xC8, 0x49, 0x2B, 0x02, 0x49, 0x3B, 0x42, 0x08]);
    code.extend([0x73, inside.len() as u8]);
    code.extend(inside);
    code.extend([0x48, 0x83, 0xEC, 0x28, 0x48, 0xB8]);
    code.extend(hook.to_le_bytes());
    code.extend([0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    code
}

pub(super) fn guard(base: usize) -> Guard {
    BASE.store(base, Relaxed);
    let longer = (&raw const LONGER) as usize;
    let on = base + FREE.0 + FREE.1.len();
    Guard {
        switch: "STRATA_FIX_CONSTANT_HEAP",
        what: "a full heap for shader constants",
        anchors: vec![SPLIT, GIVEN, VIRTUAL_ALLOC, ALLOCATE_PAGES, MAP_PAGES],
        // The free before the allocator: no block of ours exists until then.
        changes: vec![
            Change::call(
                RESERVE.0,
                RESERVE.1,
                reserve_stub(reserve as *const () as usize, longer),
            ),
            Change::call(
                LAST_REGION.0,
                LAST_REGION.1,
                far_jump(last_region as *const () as usize),
            ),
            Change::jump(
                FREE.0,
                FREE.1,
                free_stub(base + HEAP, take_back as *const () as usize, on),
            ),
            Change::jump(
                NO_RUN.0,
                NO_RUN.1,
                give_stub(give as *const () as usize, base + GIVEN.0),
            ),
            Change::patch(ALL_USED.0, ALL_USED.1, TO_NO_RUN),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::code;
    use super::*;

    const AT: usize = 0x1000_0000;

    #[test]
    fn blocks_lie_apart_and_come_back_unit_by_unit() {
        let mut o = Overflow::new();
        let more = |n| (n < 2).then_some(AT + n * 2 * CHUNK);
        let a = o.give(2, more).unwrap();
        let b = o.give(Chunk::UNITS - 2, more).unwrap();
        assert_eq!((a, b), (AT, AT + 2 * UNIT));
        // Full: the next comes from a second chunk.
        assert_eq!(o.give(3, more), Some(AT + 2 * CHUNK));
        assert!(o.take_back(a + UNIT, 1));
        assert_eq!(
            o.give(Chunk::UNITS - 3, more),
            Some(AT + 2 * CHUNK + 3 * UNIT)
        );
        assert_eq!(o.give(1, more), Some(a + UNIT));
        // Parts of two blocks, freed as one, are one run.
        assert!(o.take_back(a, 70));
        assert_eq!(o.give(70, more), Some(a));
        assert!(!o.take_back(AT - UNIT, 1));
        // None left and none to be had; asked once only.
        assert_eq!(o.give(1, more), None);
        assert_eq!(o.give(1, |_| unreachable!()), None);
        assert!(o.take_back(a, 1));
        assert_eq!(o.give(1, |_| unreachable!()), Some(a));
        assert_eq!(o.give(0, more), None);
        assert_eq!(o.give(Chunk::UNITS + 1, more), None);
    }

    #[test]
    fn a_run_is_found_behind_used_words() {
        let mut c = Chunk::new(AT);
        assert_eq!(c.give(130), Some(AT));
        c.next = 0;
        assert_eq!(c.give(5), Some(AT + 130 * UNIT));
        c.take_back(AT + 60 * UNIT, 10);
        c.next = 0;
        assert_eq!(c.give(10), Some(AT + 60 * UNIT));
    }

    #[test]
    fn the_longer_size_reaches_the_title() {
        unsafe extern "system" fn hook(size: usize) -> usize {
            size * 2
        }
        static MORE: AtomicUsize = AtomicUsize::new(0x100);
        let stub = reserve_stub(hook as *const () as usize, (&raw const MORE) as usize);
        let stub = code(&stub).unwrap();
        let (got, size): (usize, usize);
        // SAFETY: the stub is called as the title calls it, rsi and rdx the size.
        unsafe {
            std::arch::asm!(
                "push rsi", "mov rsi, rdx", "push rbp", "mov rbp, rsp", "and rsp, -16",
                "sub rsp, 32", "call {f}", "mov rsp, rbp", "pop rbp", "mov rdx, rsi", "pop rsi",
                f = in(reg) stub.addr(), inout("rdx") 0x40usize => size, out("rax") got,
                clobber_abi("system"),
            );
        }
        assert_eq!((got, size), (0x80, 0x140));
    }

    #[test]
    fn only_blocks_outside_the_heap_are_ours() {
        static SEEN: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "system" fn hook(at: usize, bytes: usize) {
            SEEN.store(at + bytes, SeqCst);
        }
        let heap = [0x1000usize, 0x200];
        // What the free goes on with: here `ret`, so it answers its first line.
        let on = code(&[0xC3]).unwrap();
        let stub = free_stub(
            heap.as_ptr() as usize,
            hook as *const () as usize,
            on.addr(),
        );
        let stub = code(&stub).unwrap();
        // SAFETY: the stub has the free's arguments.
        let free: unsafe extern "system" fn(usize, usize, usize) -> usize =
            unsafe { std::mem::transmute(stub.as_ptr()) };
        for at in [0x1000, 0x11F0] {
            assert_eq!(unsafe { free(at, 0x20, 16) }, 0x2F);
            assert_eq!(SEEN.load(SeqCst), 0);
        }
        for at in [0xFF0, 0x1200] {
            unsafe { free(at, 0x20, 16) };
            assert_eq!(SEEN.swap(0, SeqCst), at + 0x20);
        }
    }

    #[test]
    fn a_block_goes_where_the_allocator_was_asked_to_put_it() {
        unsafe extern "system" fn hook(units: u32) -> usize {
            units as usize * 16
        }
        // The allocator's stack is aligned where it comes from: 8 bytes here, for
        // its seven pushes.
        let given = [GIVEN.1, &[0x48, 0x83, 0xC4, 0x08, 0xC3]].concat();
        let given = code(&given).unwrap();
        let mut stub = vec![0x48, 0x83, 0xEC, 0x08];
        stub.extend(give_stub(hook as *const () as usize, given.addr()));
        let stub = code(&stub).unwrap();
        // SAFETY: rcx and rdx as in the allocator.
        let take: unsafe extern "system" fn(*mut [usize; 2], usize) =
            unsafe { std::mem::transmute(stub.as_ptr()) };
        let mut block = [1, 1];
        unsafe { take(&mut block, 7) };
        assert_eq!(block, [112, 0]);
    }
}
