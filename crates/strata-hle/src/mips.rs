//! Mip streaming's functions that name memory, replaced whole, so that the
//! layer's arena (`crate::pager`) can stand in for the title's pager.
//!
//! Ported, which transcribed each function branch for branch from the title's
//! disassembly (labels below are its addresses), its slot, entry and texture
//! writes and its calls as the title's, changing only the lines that named
//! memory.
//!
//! **Why.** With the arena in place the title's `xmem_pager_init` never runs, so its pool's page
//! table (its pointer at title+0x71bfb08) stays null; the title's mip streaming takes its ranges
//! from that pool (`tex_mip_alloc` +0x43c4830 → `xmem_pool_reserve_q` +0x221b9e0 → the pool's buddy
//! allocator), and read the null table (run 237: read of 0x0 at +0x523885b under the residency
//! update). These six functions are every way into that pool the mip code has (callers of
//! +0x43c4830, +0x221c130 and the pool's page release checked in the image).
//!
//! **What differs.** Strata's card reads title memory itself, so here a range is title memory from
//! the arena (`pager::mip_range`), placed where the title placed it (an in-place texture at its
//! range plus the class's base, +48): the title's own view writers, readers and texture functions
//! see addresses as before, and are not replaced. A read goes to the range's address; a range is given back to the arena, where it
//! rests while a storage read still writes it; "reads pending" is the storage queue's own index
//! (`dstorage::destination_in_flight`), the title's question of whether the pages were I/O-pinned.
//!
//! **In place, to size.** The title maps an in-place texture's pages level by level and gives its
//! range the full layout. Here a range is real memory in whole import chunks, so the levels not
//! there cost as much as those that are: in run G323 some 900 textures with only their coarsest 64
//! KiB held 2.2 GB, the streaming budget was cut for it, and the run ended with the PC's memory
//! full. The levels lie coarsest first, so a range holds the levels wanted and no more
//! ([`bytes_for`]). One that grows past its range moves ([`grown`]): every level is read into a new
//! range, which the texture takes at the swap-in, as the title does from a whole set to an in-place
//! one; the old range goes through the title's releasing list ([`leaving`]). One that drops levels
//! gives the end of its range back. Only single-slice textures: the others' levels lie per slice.
//!
//! Notation: `cur` the levels an entry holds now (qword 0 bits 0-2), `w` the
//! levels it wants (bits 61-63), `n` the class's count of levels that
//! reload whole (class dword +4 bits 24-26), `E` the class's level entries.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

// --- This build's table ---

/// A replaced function: its offset and first bytes, compared first.
pub(crate) struct Replaced {
    pub name: &'static str,
    pub rva: usize,
    pub entry: &'static [u8],
    pub with: usize,
}

const RESIDENCY_UPDATE: usize = 0x0012_2CE0;
const RELEASE_LEVELS: usize = 0x0012_1C70;
const RELEASE_READY: usize = 0x04FD_2620;
const DROP_READY: usize = 0x04FD_26E0;
const SWAP_IN: usize = 0x043C_4BF0;
const SLOT_FREE_MEMORY: usize = 0x0516_B5D0;

// Title functions the replacements call.
const POOL_RELEASE: usize = 0x0221_C130;
const ROUND_SIZE: usize = 0x04FD_2840;
const FILE_OFFSET: usize = 0x04ED_31E0;
const FILE_OBJECT: usize = 0x055C_4FE0;
const READ: usize = 0x0019_41B0;
const ISSUED_SEQ: usize = 0x0019_40C0;
const CREATE_TEXTURE: usize = 0x0520_4E60;
const NAME_HASH: usize = 0x050E_2130;
const TAKE_STORAGE: usize = 0x0545_4CA0;
const RELEASE_REF: usize = 0x04FB_0380;
const SET_MIN_MIP: usize = 0x0555_EB70;
const SLOT_SET_MIN_MIP: usize = 0x04EC_C4F0;
const LEVEL_BYTES: usize = 0x03BD_D2C0;
const REQUESTED_BYTES: usize = 0x043C_5080;
const PUSH_FREE: usize = 0x0516_B6B0;

// Title globals.
const CLASSES: usize = 0x09C3_E1D0;
const SLOTS: usize = 0x09C3_E108;
const JOBS_PENDING: usize = 0x09C3_D808;
const JOBS_READING: usize = 0x09C3_D818;
const JOBS_READING_TAIL: usize = 0x09C3_D820;

/// The job entry's texinfo bits.
const TEXINFO: u64 = 0x1FFF_FFFF_FFFF_FFF8;

/// The replacements, for `crate::pager::hook` to place with its own.
pub(crate) fn replacements() -> [Replaced; 6] {
    [
        Replaced {
            name: "tex_mip_residency_update_q",
            rva: RESIDENCY_UPDATE,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
            with: residency_update as *const () as usize,
        },
        Replaced {
            name: "tex_mip_release_levels_q",
            rva: RELEASE_LEVELS,
            entry: &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
            with: release_levels as *const () as usize,
        },
        Replaced {
            name: "tex_mip_release_ready_q",
            rva: RELEASE_READY,
            entry: &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x4C, 0x89, 0xC6],
            with: release_ready as *const () as usize,
        },
        Replaced {
            name: "tex_mip_drop_ready_q",
            rva: DROP_READY,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
            with: drop_ready as *const () as usize,
        },
        Replaced {
            name: "tex_mip_swap_in_levels",
            rva: SWAP_IN,
            entry: &[0x56, 0x57, 0x55, 0x53, 0x0F, 0xB7, 0x41, 0x06],
            with: swap_in as *const () as usize,
        },
        Replaced {
            name: "tex_mip_slot_free_memory_q",
            rva: SLOT_FREE_MEMORY,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53],
            with: slot_free_memory as *const () as usize,
        },
    ]
}

static BASE: AtomicUsize = AtomicUsize::new(0);

/// The title image's base; called before the replacements are placed.
pub(crate) fn set_base(base: usize) {
    BASE.store(base, Ordering::Relaxed);
}

fn g(rva: usize) -> usize {
    BASE.load(Ordering::Relaxed) + rva
}

/// # Safety
/// `at` is readable for `T`.
unsafe fn get<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

/// # Safety
/// `at` is writable for `T`.
unsafe fn put<T>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) }
}

/// # Safety
/// `rva` is a title function of no argument.
unsafe fn call0(rva: usize) -> u64 {
    let f: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(g(rva)) };
    f()
}
/// # Safety
/// `rva` is a title function of these arguments.
unsafe fn call1(rva: usize, a: u64) -> u64 {
    let f: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(g(rva)) };
    f(a)
}
/// # Safety
/// As [`call1`].
unsafe fn call2(rva: usize, a: u64, b: u64) -> u64 {
    let f: extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(g(rva)) };
    f(a, b)
}
/// # Safety
/// As [`call1`].
unsafe fn call3(rva: usize, a: u64, b: u64, c: u64) -> u64 {
    let f: extern "win64" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(g(rva)) };
    f(a, b, c)
}

fn pool_release(bytes: u64) {
    // SAFETY: `xmem_stream_pool_release(bytes)`.
    unsafe { call1(POOL_RELEASE, bytes) };
}
fn round_size(bytes: u32) -> u32 {
    // SAFETY: `xmem_mip_round_alloc_size(bytes) -> bytes`.
    unsafe { call1(ROUND_SIZE, u64::from(bytes)) as u32 }
}
fn name_hash(texinfo: usize) -> u64 {
    // SAFETY: `tex_mip_texinfo_name_hash(texinfo)`.
    unsafe { call1(NAME_HASH, texinfo as u64) }
}
/// `xmem_stream_read_to_address_q` of level entry `entry` (from `extra`
/// bytes into it) of the texinfo's file into `destination`, `size` bytes.
fn read(texinfo: usize, entry: u32, extra: u32, destination: u64, size: u32) {
    // SAFETY: the title's texinfo; `tex_mip_file_offset_q(texinfo, entry)`,
    // `tex_mip_file_object_q(file index)` (byte +4), then the read of
    // (file, offset, destination, destination offset, size).
    unsafe {
        let offset =
            call2(FILE_OFFSET, texinfo as u64, u64::from(entry)).wrapping_add(u64::from(extra));
        let file = call1(FILE_OBJECT, u64::from(get::<u8>(texinfo + 4)));
        let f: extern "win64" fn(u64, u64, u64, u64, u64) -> u64 = std::mem::transmute(g(READ));
        f(file, offset, destination, 0, u64::from(size));
    }
}
fn take_storage(texture: u64, from: u64) {
    // SAFETY: `tex_take_storage_or_release_deferred_q(texture, from)`.
    unsafe { call2(TAKE_STORAGE, texture, from) };
}
fn release_ref(texture: u64) {
    // SAFETY: `tex_release_ref(texture)`.
    unsafe { call1(RELEASE_REF, texture) };
}
/// The T# in the view of `texture`, which the title keeps in its descriptor
/// heap (the texture's view at +0x28, its descriptor's address at +0x18 there).
fn view_words(texture: u64) -> Option<[u32; 8]> {
    if texture == 0 {
        return None;
    }
    // SAFETY: the title's texture, view and descriptor, which its functions
    // that write the view follow the same way without a check.
    unsafe {
        let view = get::<usize>(texture as usize + 0x28);
        if view == 0 {
            return None;
        }
        let at = get::<usize>(view + 0x18);
        (at != 0).then(|| get::<[u32; 8]>(at))
    }
}

/// Runs `write`, which has the title write the view of `texture`, and says
/// what became of its T#: the texture's image stands in until its own is made
/// (`strata_gpu::texture::note_same`).
fn view_written(texture: u64, write: impl FnOnce()) {
    let was = view_words(texture);
    write();
    if let (Some(was), Some(is)) = (was, view_words(texture)) {
        strata_gpu::texture::note_same(was, is);
    }
}

fn set_min_mip(texture: u64, first: u32) {
    view_written(texture, || {
        // SAFETY: `desc_texture_srv_set_min_mip(texture, 2, first)`.
        unsafe { call3(SET_MIN_MIP, texture, 2, u64::from(first)) };
    });
}
fn slot_set_min_mip(texinfo: usize, first: u32) {
    view_written(slot_of(texinfo).texture(), || {
        // SAFETY: `tex_mip_slot_srv_set_min_mip(slot index, first)`.
        unsafe {
            call2(
                SLOT_SET_MIN_MIP,
                u64::from(get::<u16>(texinfo + 6)),
                u64::from(first),
            )
        };
    });
}

/// A 16-byte aligned, zeroed block handed to title code by address.
#[repr(C, align(16))]
struct Block<const N: usize>([u8; N]);

impl<const N: usize> Block<N> {
    fn new() -> Self {
        Self([0; N])
    }
    fn at(&self) -> usize {
        self.0.as_ptr() as usize
    }
    fn u64(&mut self, offset: usize, value: u64) {
        self.0[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
}

/// `tex_create_thunk(owner, desc, cpu 1, mapping 2, placement, bind 8, gpu
/// 0, clear, packed 0, existing 0)`, placed at `address` with a view of
/// `view_size` bytes, as both mip sites build it.
fn create_texture(owner: u64, class: Class, address: u64, view_size: u64) -> u64 {
    let mut placement = Block::<48>::new();
    placement.u64(0x10, address);
    placement.u64(0x18, view_size);
    let clear = Block::<16>::new();
    // SAFETY: the title's function of ten arguments; the blocks live
    // through the call.
    unsafe {
        let f: extern "win64" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64 =
            std::mem::transmute(g(CREATE_TEXTURE));
        f(
            owner,
            class.desc() as u64,
            1,
            2,
            placement.at() as u64,
            8,
            0,
            clear.at() as u64,
            0,
            0,
        )
    }
}

fn class_of(texinfo: usize) -> Class {
    // SAFETY: the title's texinfo.
    let key = unsafe { get::<u32>(texinfo) };
    Class(g(CLASSES) + 56 * (key as usize & 0xFFF))
}

fn slot_of(texinfo: usize) -> Slot {
    // SAFETY: the title's slot array (a pointer to it) and texinfo.
    unsafe { Slot(get::<usize>(g(SLOTS)) + 16 * usize::from(get::<u16>(texinfo + 6))) }
}

/// A class table entry (56 bytes).
#[derive(Clone, Copy)]
struct Class(usize);

impl Class {
    fn word(self, offset: usize) -> u16 {
        // SAFETY: inside the title's class entry.
        unsafe { get(self.0 + offset) }
    }
    fn key(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0) }
    }
    fn d1(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 4) }
    }
    fn n(self) -> u32 {
        (self.d1() >> 24) & 7
    }
    /// Description flag 0x8000000: the view of a whole swap moves at the
    /// release, not at the swap-in.
    fn late_view(self) -> bool {
        self.d1() & 0x800_0000 != 0
    }
    /// `E`: the class's level entries.
    fn entries(self) -> u32 {
        (self.d1() & 7) + u32::from(self.key() >= 0x1000_0000)
    }
    /// The entry where a count of `k` levels starts.
    fn first(self, k: u32) -> u32 {
        self.entries().wrapping_sub(k)
    }
    /// The level entry's offset and pages in the full layout (4 KiB units).
    fn offset(self, entry: u32) -> u16 {
        self.word(24 + 2 * entry as usize)
    }
    fn pages(self, entry: u32) -> u16 {
        self.word(32 + 2 * entry as usize)
    }
    fn slices(self) -> u16 {
        self.word(40)
    }
    fn stride(self) -> u16 {
        self.word(42)
    }
    /// The full texture's bytes (+44) and the in-place base (+48).
    fn size(self) -> u32 {
        // SAFETY: inside the class entry.
        unsafe { get(self.0 + 44) }
    }
    fn base(self) -> u16 {
        self.word(48)
    }
    fn desc(self) -> usize {
        self.0 + 8
    }
}

/// A mip slot (16 bytes): +0 the texture, +8 a dword, +11 the loads
/// pending, +12 the levels requested, +14 the levels resident.
#[derive(Clone, Copy)]
struct Slot(usize);

impl Slot {
    fn texture(self) -> u64 {
        // SAFETY: the title's slot.
        unsafe { get(self.0) }
    }
    fn set_texture(self, texture: u64) {
        // SAFETY: as above.
        unsafe { put(self.0, texture) }
    }
    fn dword8(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 8) }
    }
    fn pending(self) -> &'static AtomicU8 {
        // SAFETY: the title's byte, which it changes with locked instructions.
        unsafe { &*((self.0 + 11) as *const AtomicU8) }
    }
    fn requested(self) -> u8 {
        // SAFETY: as above.
        unsafe { get(self.0 + 12) }
    }
    fn set_requested(self, levels: u32) {
        // SAFETY: as above.
        unsafe { put(self.0 + 12, levels as u8) }
    }
    fn resident(self) -> u8 {
        // SAFETY: as above.
        unsafe { get(self.0 + 14) }
    }
    fn set_resident(self, levels: u32) {
        // SAFETY: as above.
        unsafe { put(self.0 + 14, levels as u8) }
    }
    /// The first level the view shows: of min(requested, resident) levels,
    /// 15 (the coarsest only) for none.
    fn shown(self, class: Class) -> u32 {
        let levels = self.requested().min(self.resident());
        if levels != 0 {
            class.first(u32::from(levels))
        } else {
            15
        }
    }
}

/// A job entry (16 bytes): the levels and the texinfo, then the memory.
#[derive(Clone, Copy)]
struct Entry(usize);

impl Entry {
    fn levels(self) -> u64 {
        // SAFETY: the title's job entry.
        unsafe { get(self.0) }
    }
    fn texinfo(self) -> usize {
        (self.levels() & TEXINFO) as usize
    }
    fn cur(self) -> u32 {
        (self.levels() & 7) as u32
    }
    fn wanted(self) -> u32 {
        (self.levels() >> 61) as u32
    }
    fn memory(self) -> u64 {
        // SAFETY: as above.
        unsafe { get(self.0 + 8) }
    }
    fn set_memory(self, memory: u64) {
        // SAFETY: as above.
        unsafe { put(self.0 + 8, memory) }
    }
}

/// A texture's memory field.
fn memory(texture: u64) -> u64 {
    // SAFETY: the title's texture.
    unsafe { get(texture as usize + 0x18) }
}

fn set_memory(texture: u64, value: u64) {
    // SAFETY: the title's texture.
    unsafe { put(texture as usize + 0x18, value) }
}

fn say(line: &str) {
    crate::crash::log_line(&format!("mips: {line}"));
}

/// A premise that turned out wrong: said once per kind.
fn warn(kind: usize, what: impl FnOnce() -> String) {
    static WARNED: [std::sync::atomic::AtomicBool; 4] =
        [const { std::sync::atomic::AtomicBool::new(false) }; 4];
    if !WARNED[kind].swap(true, Ordering::Relaxed) {
        say(&what());
    }
}
const NOT_HANDLE: usize = 0;
const SMALL_COUNT: usize = 1;
const COMMIT: usize = 2;
const LEFT: usize = 3;

/// A branch of the title's function that is not transcribed: said, then the
/// process stops.
fn unreached(address: u64, what: &str) -> ! {
    say(&format!(
        "the title's branch at {address:#x} was reached ({what}), which is not transcribed; stopping"
    ));
    crate::crash::flush_log(std::time::Duration::from_secs(3));
    std::thread::sleep(std::time::Duration::from_secs(2));
    std::process::abort()
}

/// What a handle (the address the title holds: a whole range's start, or
/// an in-place texture's, its range plus the class's base) was handed out
/// as: its range in the arena and the bytes asked for.
#[derive(Clone, Copy)]
struct Held {
    range: usize,
    bytes: u64,
    /// The size a small whole handle was counted at.
    counted: Option<u32>,
}

/// Ranges handed out and given back, and their bytes.
static FLOW: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

/// A change of a texture's levels within this long of the opposite one is
/// counted as churn.
const AGAIN: Duration = Duration::from_secs(10);

/// What the title asked of each texture last, to tell a scene's loads from
/// levels dropped and loaded again (and back).
#[derive(Default)]
struct Churn {
    /// By name hash: whether the last change added levels, and when.
    last: HashMap<u64, (bool, Instant)>,
    /// Changes that added levels, and that took them.
    changes: [usize; 2],
    /// Of those, the ones within [`AGAIN`] of the opposite change.
    again: [usize; 2],
}

impl Churn {
    fn note(&mut self, texture: u64, cur: u32, wanted: u32, now: Instant) {
        if cur == wanted {
            return;
        }
        let up = wanted > cur;
        let side = usize::from(!up);
        self.changes[side] += 1;
        if let Some((was_up, at)) = self.last.insert(texture, (up, now))
            && was_up != up
            && now.duration_since(at) < AGAIN
        {
            self.again[side] += 1;
        }
    }

    fn line(&self) -> String {
        format!(
            "levels added {} times ({} within 10 s of a drop), dropped {} times ({} within 10 s of an add)",
            self.changes[0], self.again[0], self.changes[1], self.again[1]
        )
    }
}

static CHURN: LazyLock<Mutex<Churn>> = LazyLock::new(Mutex::default);

fn churn() -> std::sync::MutexGuard<'static, Churn> {
    CHURN.lock().unwrap_or_else(|e| e.into_inner())
}

static HELD: LazyLock<Mutex<HashMap<u64, Held>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn held() -> std::sync::MutexGuard<'static, HashMap<u64, Held>> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

fn is_handle(handle: u64) -> bool {
    held().contains_key(&handle)
}

/// The title's test at a release: a rounded size that is not a multiple of
/// 64 KiB is a small range.
fn small(size: u32) -> bool {
    size as u16 != 0
}

/// A range of `bytes` from the arena, its address plus `base` the handle.
fn hand_out(bytes: u64, base: u64, counted: Option<u32>, in_place: bool) -> u64 {
    // An in-place texture's pages are committed level by level as reads
    // write them (`read_for`), as the title maps and counts only those.
    let range = if in_place {
        crate::pager::mip_range_in_place(bytes.max(1))
    } else {
        crate::pager::mip_range(bytes.max(1))
    };
    let Some(range) = range else {
        unreached(0x1_4221_B9E0, "the arena has no room for a mip range");
    };
    let handle = range as u64 + base;
    held().insert(
        handle,
        Held {
            range,
            bytes: bytes.max(1),
            counted,
        },
    );
    FLOW[0].fetch_add(1, Ordering::Relaxed);
    FLOW[1].fetch_add(bytes.max(1) as usize, Ordering::Relaxed);
    handle
}

/// A whole handle of `size` (rounded) bytes, counted: a small one at its
/// size into `counter`.
fn hand_out_whole(size: u32, counter: &mut i32) -> u64 {
    let counted = small(size).then_some(size);
    if counted.is_some() {
        *counter = counter.wrapping_add(size as i32);
    }
    hand_out(u64::from(size), 0, counted, false)
}

/// An in-place handle for the class with `levels` levels: reserves the full
/// layout's VA (uncommitted, so no two textures ever overlap in VA) while
/// physical pages are committed only for loaded levels (`mip_commit`) and
/// decommitted when levels drop (`shrink`).
fn hand_out_in_place(class: Class, _levels: u32) -> u64 {
    hand_out(u64::from(class.size()), u64::from(class.base()), None, true)
}

/// The bytes of an in-place range with `levels` levels.
fn in_place_bytes(class: Class, levels: u32) -> u64 {
    // `STRATA_MIP_FIT=0`: always the full layout, as the title's own ranges.
    static FIT: LazyLock<bool> =
        LazyLock::new(|| !crate::envx::var("STRATA_MIP_FIT").is_ok_and(|v| v.trim() == "0"));
    if !*FIT {
        return u64::from(class.size());
    }
    let last = class.first(levels);
    bytes_for(
        class.size(),
        class.base(),
        class.slices(),
        class.offset(last),
        class.pages(last),
    )
}

/// The bytes an in-place range needs up to the end of its finest level, at
/// `offset` for `pages` (4 KiB units) past the class's `base`: the whole
/// layout, `size`, where the levels lie per slice.
fn bytes_for(size: u32, base: u16, slices: u16, offset: u16, pages: u16) -> u64 {
    if slices != 1 {
        return u64::from(size);
    }
    let end = u64::from(base) + ((u64::from(offset) + u64::from(pages)) << 12);
    end.next_multiple_of(crate::pager::PAGE as u64)
        .min(u64::from(size))
}

/// In-place textures whose levels are being read into a new range.
#[derive(Default)]
struct Moves {
    /// By texture: the handle its last growth reads into, until the swap-in.
    to: HashMap<u64, u64>,
    /// By token (what the title's releasing job holds): the handle left.
    leaving: HashMap<u64, u64>,
    tokens: u64,
}

/// No address of the title's has it: marks a [`Moves::leaving`] token.
const TOKEN: u64 = 1 << 63;

impl Moves {
    /// Where the texture with its memory at `now` has its next level read.
    fn target(&self, texture: u64, now: u64) -> u64 {
        self.to.get(&texture).copied().unwrap_or(now)
    }

    /// The move to `handle` is over (a later one of its texture may run). By
    /// the handle: the slot may have another texture by now, and one never
    /// taken out would hold up the title's streaming for good ([`drop_ready`]).
    fn over(&mut self, handle: u64) {
        self.to.retain(|_, h| *h != handle);
    }

    /// The token under which `handle` waits for the title's release. Never the
    /// address: the title asks about a job again after its first entries were
    /// given back, and the address may have a new owner by then.
    fn leave(&mut self, handle: u64) -> u64 {
        self.tokens += 1;
        let token = TOKEN | self.tokens;
        self.leaving.insert(token, handle);
        token
    }
}

static MOVES: LazyLock<Mutex<Moves>> = LazyLock::new(Mutex::default);

fn moves() -> std::sync::MutexGuard<'static, Moves> {
    MOVES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a growth of `texture` is still being read into a new range.
fn moving(texture: u64) -> bool {
    moves().to.contains_key(&texture)
}

/// In place -> in place: the new range the levels up to `w` are read into, or
/// 0 where the one it has (or is moving to) holds them.
fn grown(texture: u64, class: Class, w: u32) -> u64 {
    let now = moves().target(texture, memory(texture));
    let need = in_place_bytes(class, w);
    if held().get(&now).is_none_or(|h| h.bytes >= need) {
        return 0;
    }
    let handle = hand_out_in_place(class, w);
    moves().to.insert(texture, handle);
    handle
}

/// Whether a job's memory is a [`Moves::leaving`] token.
fn leaving(memory: u64) -> bool {
    memory & TOKEN != 0
}

/// Gives back the range under `token`, unless reads into it are still to
/// land: false then.
fn left(token: u64) -> bool {
    let Some(handle) = moves().leaving.get(&token).copied() else {
        return true;
    };
    if reads_pending(handle) {
        return false;
    }
    moves().leaving.remove(&token);
    release_in_place(handle);
    true
}

/// An in-place texture dropped to `w` levels: decommit the physical pages past
/// them while keeping the full VA range exclusive so neighboring textures
/// never overlap this texture's T# footprint.
fn shrink(texture: u64, class: Class, w: u32) {
    let handle = memory(texture);
    let need = in_place_bytes(class, w);
    let held = held();
    let Some(h) = held.get(&handle) else {
        return;
    };
    if need < h.bytes {
        let _ = crate::pager::mip_decommit_tail(h.range, h.bytes, need);
    }
}

fn give_back(handle: u64) -> Option<Held> {
    let h = held().remove(&handle)?;
    crate::pager::mip_range_back(h.range, h.bytes);
    FLOW[2].fetch_add(1, Ordering::Relaxed);
    FLOW[3].fetch_add(h.bytes as usize, Ordering::Relaxed);
    Some(h)
}

/// Releases `handle`, a whole range the title gives back at `size`
/// (rounded) bytes: the bytes it was counted at if it is small.
fn release_whole(handle: u64, size: u32) -> Option<u32> {
    let Some(h) = give_back(handle) else {
        warn(NOT_HANDLE, || {
            format!("a whole range given back is no handle ({handle:#x})")
        });
        return None;
    };
    match h.counted {
        Some(bytes) if bytes != size => {
            warn(SMALL_COUNT, || {
                format!("a small handle given back at {size:#x} bytes was counted at {bytes:#x}")
            });
            Some(bytes)
        }
        Some(bytes) => Some(bytes),
        None if small(size) => {
            warn(SMALL_COUNT, || {
                format!("a small handle given back at {size:#x} bytes was not counted")
            });
            Some(size)
        }
        None => None,
    }
}

fn release_in_place(handle: u64) {
    if give_back(handle).is_none() {
        warn(NOT_HANDLE, || {
            format!("an in-place range given back is no handle ({handle:#x})")
        });
    }
}

/// Whether a storage read still writes the handle's range.
fn reads_pending(handle: u64) -> bool {
    let Some(h) = held().get(&handle).copied() else {
        return false;
    };
    crate::dstorage::destination_in_flight(h.range, h.bytes as usize)
}

/// A read of level entry `entry` into `handle` at `offset`.
fn read_for(handle: u64, texinfo: usize, entry: u32, extra: u32, offset: u32, size: u32) {
    let at = handle.wrapping_add(u64::from(offset)) as usize;
    if size != 0 && !crate::pager::mip_commit(at, size as usize) {
        warn(COMMIT, || {
            format!("the pages of a level read at {at:#x}+{size:#x} could not be committed")
        });
    }
    read(
        texinfo,
        entry,
        extra,
        handle.wrapping_add(u64::from(offset)),
        size,
    );
}

/// In place of `tex_mip_residency_update_q(job) -> issued seq` 0x140122CE0,
/// with `tex_mip_drop_levels_q`, `tex_mip_commit_levels_q` and
/// `tex_mip_create_texture_fresh_range_q`, which only it calls.
extern "win64" fn residency_update(job: u64) -> u64 {
    let job = job as usize;
    let mut counter: i32 = 0;
    // SAFETY: the title's job, its ring and entries, its lists; under the
    // title's lock.
    unsafe {
        let (read_at, write_at) = (get::<u32>(job + 0x68), get::<u32>(job + 0x6C));
        if write_at != read_at {
            let ring = get::<usize>(job + 0x60);
            let (capacity, entries) = (get::<u32>(ring + 0x10), get::<usize>(ring));
            let mut i = read_at;
            loop {
                let entry = Entry(entries + 16 * i as usize);
                let levels = entry.levels();
                // 0x140122D5C: drops (cur > w) to none, or of an in-place set.
                if (levels & 7) as u8 > (levels >> 61) as u8 {
                    let texinfo = entry.texinfo();
                    if levels < 1 << 61 || u64::from(class_of(texinfo).n()) < levels >> 61 {
                        drop_levels(texinfo, entry, &mut counter);
                    }
                }
                i += 1;
                if i == capacity {
                    i = 0;
                }
                if write_at == i {
                    break;
                }
            }
        }
        let out = get::<i32>(job + 0x7C);
        if out < 0 {
            // 0x140122DBB
            pool_release(out.wrapping_mul(-65536) as i64 as u64);
        }
        let mut i = get::<u32>(job + 0x68);
        let write_at = get::<u32>(job + 0x6C);
        if write_at != i {
            let ring = get::<usize>(job + 0x60);
            let (capacity, entries) = (get::<u32>(ring + 0x10), get::<usize>(ring));
            loop {
                let entry = Entry(entries + 16 * i as usize);
                let texinfo = entry.texinfo();
                let class = class_of(texinfo);
                let (cur, w, n) = (entry.cur(), entry.wanted(), class.n());
                if cur != w {
                    churn().note(name_hash(texinfo), cur, w, Instant::now());
                }
                if cur >= w {
                    // 0x140122E98: a drop to a coarser whole set (or the
                    // same): one read of the set into a new whole range.
                    if w >= 1 && n >= w {
                        let first = class.first(w);
                        let bytes = u32::from(class.pages(first)) << 12;
                        let size = round_size(bytes);
                        let handle = hand_out_whole(size, &mut counter);
                        entry.set_memory(handle);
                        // 0x140122F1B
                        read_for(handle, texinfo, first, 0, 0, bytes);
                        slot_of(texinfo).set_requested(entry.wanted());
                    }
                } else {
                    if cur == 0 {
                        let texture = if n >= w {
                            // 0x140123043: the first residency, whole.
                            let size = round_size(u32::from(class.pages(class.first(w))) << 12);
                            fresh_range(texinfo, size, class.size(), &mut counter)
                        } else {
                            // 0x140122F52: the first residency, in place: the
                            // texture at its range plus class+48.
                            let handle = hand_out_in_place(class, w);
                            let view =
                                u64::from(class.size().wrapping_sub(u32::from(class.base())));
                            // 0x140122FF3
                            create_texture(name_hash(texinfo), class, handle, view)
                        };
                        if texture == 0 {
                            unreached(0x1_4012_3060, "tex_create gave no texture for a mip slot");
                        }
                        entry.set_memory(texture);
                    } else if n >= w {
                        // 0x140123015: whole -> whole.
                        let size = round_size(u32::from(class.pages(class.first(w))) << 12);
                        let handle = hand_out_whole(size, &mut counter);
                        entry.set_memory(handle);
                    } else if n >= cur {
                        // 0x140122E62: whole -> in place.
                        let handle = hand_out_in_place(class, w);
                        entry.set_memory(handle);
                    } else {
                        // In place -> in place: the title leaves the memory as
                        // it is, for the range had room for every level.
                        entry.set_memory(grown(slot_of(texinfo).texture(), class, w));
                    }
                    // 0x14012306D
                    commit_levels(entry.texinfo(), entry);
                }
                i += 1;
                if i == capacity {
                    i = 0;
                }
                if write_at == i {
                    break;
                }
            }
        }
        // 0x14012308B
        let pages_in = get::<i32>(job + 0x78);
        pool_release(
            (i64::from(pages_in.wrapping_shl(16))).wrapping_sub(i64::from(counter)) as u64,
        );
        put::<u64>(job + 0x58, u64::MAX);
        let pending = g(JOBS_PENDING);
        put::<usize>(pending, get::<usize>(get::<usize>(pending)));
        put::<usize>(job, 0);
        let reading = g(JOBS_READING);
        let tail = g(JOBS_READING_TAIL);
        let last = if get::<usize>(reading) != 0 {
            get::<usize>(tail)
        } else {
            reading
        };
        put::<usize>(last, job);
        put::<usize>(tail, job);
        let seq = call0(ISSUED_SEQ);
        put::<u64>(job + 0x58, seq);
        seq
    }
}

/// `tex_mip_create_texture_fresh_range_q(texinfo, size, view size,
/// &counter)` 0x145204D60: a whole range of `size` bytes and the texture
/// placed at it with a view of `view` bytes (`size` when 0).
fn fresh_range(texinfo: usize, size: u32, view: u32, counter: &mut i32) -> u64 {
    let class = class_of(texinfo);
    let hash = name_hash(texinfo);
    let handle = hand_out_whole(size, counter);
    let view = if view != 0 { view } else { size };
    // 0x145204E12
    create_texture(hash, class, handle, u64::from(view))
}

/// The slot takes the job's new texture: its storage moves into the slot's
/// texture if it has one, else it becomes the slot's texture.
fn slot_takes(slot: Slot, memory: u64) {
    if slot.texture() != 0 {
        take_storage(slot.texture(), memory);
    } else {
        slot.set_texture(memory);
        slot.set_resident(0);
    }
}

/// `tex_mip_commit_levels_q(texinfo, entry)` 0x1443C4850: the reads of the
/// job's new levels. A whole set: one read into the whole range. In place:
/// per new level entry (one read of them all for a single slice), at the
/// texture's memory plus the level's offset. The title's mapping of the new
/// levels' pages (pager op 2, per slice) maps nothing here.
fn commit_levels(texinfo: usize, entry: Entry) {
    let slot = slot_of(texinfo);
    let (cur, w) = (entry.cur(), entry.wanted());
    if cur == 0 && w == 0 {
        // 0x1443C48CF
        slot.set_texture(entry.memory());
        slot.set_resident(0);
        return;
    }
    let class = class_of(texinfo);
    let n = class.n();
    if n >= w {
        // 0x1443C48DF: the whole set into the whole range.
        let memory = entry.memory();
        let handle = if memory == 0 {
            // 0x1443C490B
            self::memory(slot.texture())
        } else if cur != 0 {
            memory
        } else {
            // The first residency: the range is the new texture's memory.
            let handle = self::memory(memory);
            slot_takes(slot, memory);
            handle
        };
        let first = class.first(entry.wanted());
        let bytes = u32::from(class.pages(first)) << 12;
        // 0x1443C4BD8
        read_for(handle, texinfo, first, 0, 0, bytes);
        return;
    }
    let (handle, held) = if cur == 0 {
        // 0x1443C48F5: the first residency, in place.
        slot_takes(slot, entry.memory());
        (self::memory(slot.texture()), 0)
    } else if n < cur {
        // 0x1443C4945: in place -> in place, the slot texture's levels grow,
        // or all of them are read into the range it moves to.
        match entry.memory() {
            0 => {
                let texture = slot.texture();
                (moves().target(texture, self::memory(texture)), cur)
            }
            to => (to, 0),
        }
    } else {
        // 0x1443C48C1: whole -> in place, every level into the new range.
        (entry.memory(), 0)
    };
    // 0x1443C4962
    let next = class.first(held + 1);
    let start = if held == 0 { 0 } else { class.offset(next) };
    let slices = class.slices();
    if slices != 0 {
        let to = u32::from(class.offset(next)) << 12;
        let last = class.first(w);
        let bytes = u32::from(
            class
                .pages(last)
                .wrapping_add(class.offset(last))
                .wrapping_sub(start),
        ) << 12;
        if slices == 1 {
            // 0x1443C4A7F: the new levels in one read.
            read_for(handle, texinfo, next, 0, to, bytes);
            return;
        }
    }
    if (held as u8) < (w as u8) {
        let mut k = held;
        loop {
            k += 1;
            let at = class.first(k);
            // SAFETY: the title's texinfo; `tex_mip_class_level_bytes(its
            // first dword, level entry)`.
            let level =
                unsafe { call2(LEVEL_BYTES, u64::from(get::<u32>(texinfo)), u64::from(at)) } as u32;
            if slices != 0 {
                let part = level & 0xFFF_0000;
                let mut from = 0u32;
                for slice in 0..u32::from(slices) {
                    let to = u32::from(class.offset(at))
                        .wrapping_add(slice.wrapping_mul(u32::from(class.stride())))
                        << 12;
                    // 0x1443C4B41
                    read_for(handle, texinfo, at, from, to, part);
                    from = from.wrapping_add(part);
                }
            }
            if k == w {
                break;
            }
        }
    }
}

/// `tex_mip_drop_levels_q(texinfo, entry, &counter)` 0x1443C4D90: a drop
/// to no level gives the slot texture's range back and releases or empties
/// the texture; a drop in place keeps the range (the title unmapped the
/// dropped levels' pages, pager op 5 per slice).
fn drop_levels(texinfo: usize, entry: Entry, counter: &mut i32) {
    let slot = slot_of(texinfo);
    let (cur, w) = (entry.cur(), entry.wanted());
    if cur == 0 && w == 0 {
        // 0x1443C4F03
        if slot.dword8() == 0 && slot.texture() != 0 {
            release_ref(slot.texture());
            slot.set_texture(0);
            slot.set_resident(0);
        }
        return;
    }
    let class = class_of(texinfo);
    let n = class.n();
    let keep = if n >= cur {
        // 0x1443C4F1E: a whole set dropped (w is 0 here).
        if w != 0 {
            unreached(0x1_443C_4F4E, "a whole set dropped to some levels");
        }
        let size = round_size(u32::from(class.pages(class.first(cur))) << 12);
        // 0x1443C4F49: `tex_mip_free_fresh_range_q`.
        let texture = slot.texture();
        if let Some(bytes) = release_whole(self::memory(texture), size) {
            *counter = counter.wrapping_sub(bytes as i32);
        }
        set_memory(texture, 0);
        entry.memory() != 0 || slot.dword8() != 0
    } else if w == 0 {
        // 0x1443C4EC9: in place, to none.
        let (dword8, memory) = (slot.dword8(), entry.memory());
        free_texture_va(slot.texture());
        memory != 0 || dword8 != 0
    } else {
        // 0x1443C4F6D: in place, to fewer.
        if u32::from(slot.resident()) > w {
            slot.set_resident(w);
        }
        shrink(slot.texture(), class, w);
        return;
    };
    if keep {
        // 0x1443C4F88
        take_storage(slot.texture(), 0);
        set_min_mip(slot.texture(), 0);
    } else {
        // 0x1443C4F5F
        release_ref(slot.texture());
        slot.set_texture(0);
    }
    slot.set_resident(0);
}

/// `tex_mip_free_texture_va_q(texture)` 0x14041DB90: an in-place texture's
/// range given back and its memory field cleared, with no count.
fn free_texture_va(texture: u64) {
    let handle = memory(texture);
    if handle != 0 {
        release_in_place(handle);
        set_memory(texture, 0);
    }
}

/// In place of `tex_mip_release_levels_q(texinfo, entry)` 0x140121C70: a
/// job whose memory changed gives the old memory back (entry +8) after its
/// swap-in; the slot's counters and view as the title's.
extern "win64" fn release_levels(texinfo: u64, entry: u64) -> u64 {
    let (texinfo, entry) = (texinfo as usize, Entry(entry as usize));
    let cur = entry.cur();
    if cur == 0 {
        return 0;
    }
    let w = entry.wanted();
    let slot = slot_of(texinfo);
    let class = class_of(texinfo);
    let n = class.n();
    if leaving(entry.memory()) {
        // The range an in-place texture moved from (not in the title, whose
        // in-place textures never move). Kept if a read still lands in it.
        if !left(entry.memory()) {
            warn(LEFT, || {
                "a range a texture moved from was still read into at its release".into()
            });
        }
        return 0;
    }
    if n >= cur {
        // 0x140121D40: the old whole range.
        slot.set_requested(w);
        slot.pending().fetch_sub(1, Ordering::SeqCst);
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
            let first = slot.shown(class);
            if class.late_view() {
                // 0x140121E9A
                set_min_mip(slot.texture(), first);
            } else {
                // 0x140121E82
                slot_set_min_mip(texinfo, first);
            }
        }
        let size = round_size(u32::from(class.pages(class.first(entry.cur()))) << 12);
        // 0x140121EE7: `xmem_mip_free_gpu_only`; 0x140121F02 the count.
        if let Some(bytes) = release_whole(entry.memory(), size).or((!small(size)).then_some(size))
            && bytes != 0
        {
            pool_release(u64::from(bytes));
        }
    } else if n >= w {
        // 0x140121CD4: the old in-place memory (in place -> whole).
        slot.set_requested(w);
        slot.pending().fetch_sub(1, Ordering::SeqCst);
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
            // 0x140121DF5
            slot_set_min_mip(texinfo, slot.shown(class));
        }
        let at = class.first(entry.cur());
        let bytes = ((u32::from(class.offset(at)) + u32::from(class.pages(at))) << 12)
            .wrapping_add(0xFFFF)
            & 0x3FFF_0000;
        // 0x140121E56, 0x140121E62: the unmap and the address space's free.
        release_in_place(entry.memory());
        // 0x140121E73
        pool_release(u64::from(bytes));
    }
    0
}

/// In place of `tex_mip_release_ready_q(class key, levels, old memory)`
/// 0x144FD2620: whether the old memory of a releasing job has no read
/// still to land.
extern "win64" fn release_ready(key: u64, levels: u64, old: u64) -> u64 {
    let cur = (levels & 7) as u32;
    if leaving(old) {
        // Given back here: the title calls its release only for jobs with a
        // whole set in them.
        return u64::from(left(old));
    }
    if cur == 0 {
        return 1;
    }
    let class = Class(g(CLASSES) + 56 * (key as usize & 0xFFF));
    let n = class.n();
    if n < cur && u64::from(n) < levels >> 61 {
        return 1;
    }
    // 0x144FD2697
    if !is_handle(old) {
        warn(NOT_HANDLE, || {
            format!("a releasing job's old memory is no handle ({old:#x})")
        });
        return 1;
    }
    u64::from(!reads_pending(old))
}

/// In place of `tex_mip_drop_ready_q(texinfo, levels)` 0x144FD26E0:
/// whether the slot texture's range has no read still to land.
extern "win64" fn drop_ready(texinfo: u64, levels: u64) -> u64 {
    let texinfo = texinfo as usize;
    let (cur, w) = ((levels & 7) as u32, (levels >> 61) as u32);
    if cur == 0 && w == 0 {
        return 1;
    }
    // Its levels are still being read into another range.
    if moving(slot_of(texinfo).texture()) {
        return 0;
    }
    let class = class_of(texinfo);
    if class.n() < cur {
        // 0x144FD2783
        if class.slices() == 0 {
            return 1;
        }
    } else if w != 0 {
        // 0x144FD272C
        return 1;
    }
    // 0x144FD2818, 0x144FD2762
    let handle = memory(slot_of(texinfo).texture());
    if !is_handle(handle) {
        warn(NOT_HANDLE, || {
            format!("a dropping texture's memory is no handle ({handle:#x})")
        });
        return 1;
    }
    u64::from(!reads_pending(handle))
}

/// In place of `tex_mip_swap_in_levels(texinfo, entry)` 0x1443C4BF0: the
/// slot texture takes the job's levels. A whole set or a switch to a whole
/// set: the texture's memory becomes the job's range and the job keeps the
/// old one for its release (the title rounded an old in-place address down
/// to 64 KiB; the handle is kept as it is, for its release here).
extern "win64" fn swap_in(texinfo: u64, entry: u64) -> u64 {
    let (texinfo, entry) = (texinfo as usize, Entry(entry as usize));
    let slot = slot_of(texinfo);
    let texture = slot.texture();
    let (cur, w) = (entry.cur(), entry.wanted());
    let class = class_of(texinfo);
    let n = class.n();
    if cur > n && w > cur && entry.memory() != 0 {
        // In place -> in place in a new range: the texture takes it, with
        // every level the view shows in both, and the job keeps the old one
        // for the title's releasing list.
        let to = entry.memory();
        let old = if texture != 0 { memory(texture) } else { 0 };
        moves().over(to);
        if old == 0 {
            // The texture went meanwhile: nothing takes the new range.
            entry.set_memory(moves().leave(to));
            return 0;
        }
        set_memory(texture, to);
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(w);
        }
        slot.set_requested(w);
        set_min_mip(texture, slot.shown(class));
        entry.set_memory(moves().leave(old));
        return 0;
    }
    if texture == 0 {
        return 0;
    }
    if cur != 0 && (n >= cur || n >= w) {
        let old = memory(texture);
        let pitch = if n >= cur {
            // 0x1443C4C78
            let bytes = if n >= w {
                u32::from(class.pages(class.first(w))) << 12
            } else {
                class.size().wrapping_sub(u32::from(class.base()))
            };
            bytes >> 10
        } else {
            // 0x1443C4C9C
            4 * u32::from(class.pages(class.first(w)))
        };
        set_memory(texture, entry.memory());
        // SAFETY: the title's texture: the word +0xC and the dword +8.
        unsafe {
            let at = texture as usize;
            put::<u16>(at + 0xC, get::<u16>(at + 0xC) & 0xF000 | 0x400);
            put::<u32>(at + 8, pitch);
        }
        entry.set_memory(old);
        slot.pending().fetch_add(1, Ordering::SeqCst);
    } else {
        // 0x1443C4C52: the first residency, or in place -> in place.
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
        }
        entry.set_memory(0);
        slot.set_requested(entry.wanted());
    }
    // 0x1443C4D1E
    if !class.late_view() || entry.memory() == 0 {
        // 0x1443C4D8B
        set_min_mip(slot.texture(), slot.shown(class));
    }
    0
}

/// In place of `tex_mip_slot_free_memory_q(texinfo, &slot.texture) ->
/// texture` 0x14516B5D0, with `tex_mip_free_fresh_range_q`: the slot
/// texture's range given back and the count with it, the slot returned to
/// the free list.
extern "win64" fn slot_free_memory(texinfo: u64, at_texture: u64) -> u64 {
    let texinfo = texinfo as usize;
    // SAFETY: the title's slot field.
    let texture = unsafe { get::<u64>(at_texture as usize) };
    moves().to.remove(&texture);
    if memory(texture) != 0 {
        let class = class_of(texinfo);
        // SAFETY: the title's texinfo.
        let index = unsafe { get::<u16>(texinfo + 6) };
        let slot = slot_of(texinfo);
        let requested = u32::from(slot.requested());
        churn().note(name_hash(texinfo), requested, 0, Instant::now());
        let in_place = if requested != 0 {
            class.n() < requested
        } else {
            class.n() == 0
        };
        if in_place {
            // 0x14516B649
            free_texture_va(texture);
        } else {
            // SAFETY: `tex_mip_slot_requested_bytes_q(class key, slot index)`.
            let bytes = unsafe {
                call2(
                    REQUESTED_BYTES,
                    u64::from(get::<u32>(texinfo)),
                    u64::from(index),
                )
            } as u32;
            let size = round_size(bytes);
            // 0x14516B682: `tex_mip_free_fresh_range_q`, of the slot's texture.
            let owner = slot.texture();
            let given = release_whole(memory(owner), size).or((!small(size)).then_some(size));
            set_memory(owner, 0);
            if let Some(bytes) = given
                && bytes != 0
            {
                // 0x14516B69D
                pool_release(u64::from(bytes));
            }
        }
    }
    // SAFETY: as above; `tex_mip_slot_push_free_q(texinfo)`.
    unsafe {
        put::<u64>(at_texture as usize, 0);
        call1(PUSH_FREE, texinfo as u64);
    }
    texture
}

/// Ranges held now and their bytes, for the run's log.
pub fn report() -> String {
    let h = held();
    let bytes: u64 = h.values().map(|v| v.bytes).sum();
    let f: [usize; 4] = std::array::from_fn(|i| FLOW[i].load(Ordering::Relaxed));
    format!(
        "mips: {} ranges held in the arena, {} MB (handed out {} / {} MB, given back {} / {} MB; {} small counted); {}",
        h.len(),
        bytes >> 20,
        f[0],
        f[1] >> 20,
        f[2],
        f[3] >> 20,
        h.values().filter(|v| v.counted.is_some()).count(),
        churn().line()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_is_the_titles_test() {
        assert!(small(0x1000));
        assert!(small(0x1_8000));
        assert!(!small(0x1_0000));
        assert!(!small(0x20_0000));
    }

    #[test]
    fn an_in_place_range_holds_its_levels_and_no_more() {
        // 1024x1024 BC7: levels of 16, 16, 64 and 256 pages, coarsest first.
        let size = 1408 << 10;
        assert_eq!(bytes_for(size, 0, 1, 0, 16), 64 << 10);
        assert_eq!(bytes_for(size, 0, 1, 16, 16), 128 << 10);
        assert_eq!(bytes_for(size, 0, 1, 32, 64), 384 << 10);
        assert_eq!(bytes_for(size, 0, 1, 96, 256), u64::from(size));
        // The class's base comes first.
        assert_eq!(bytes_for(704 << 10, 32768, 1, 8, 32), 192 << 10);
        assert_eq!(bytes_for(704 << 10, 32768, 1, 40, 128), 704 << 10);
        // Levels per slice: the whole layout.
        assert_eq!(bytes_for(4 << 20, 0, 32, 0, 16), 4 << 20);
        assert_eq!(bytes_for(4 << 20, 0, 0, 0, 16), 4 << 20);
    }

    #[test]
    fn a_later_growth_goes_on_from_the_range_the_first_moves_to() {
        let mut m = Moves::default();
        assert_eq!(m.target(1, 0x1000), 0x1000);
        m.to.insert(1, 0x2000);
        assert_eq!(m.target(1, 0x1000), 0x2000);
        m.to.insert(1, 0x3000); // grows again before the first swap-in
        m.over(0x2000);
        assert_eq!(m.target(1, 0x2000), 0x3000);
        m.over(0x3000);
        assert!(m.to.is_empty());
    }

    #[test]
    fn a_range_left_is_known_by_its_own_token() {
        let mut m = Moves::default();
        let (a, b) = (m.leave(0x48_0000_0000), m.leave(0x48_0000_0000));
        assert_ne!(a, b);
        assert!(leaving(a) && leaving(b) && !leaving(0x48_0000_0000));
        assert_eq!(m.leaving.remove(&a), Some(0x48_0000_0000));
        assert!(m.leaving.contains_key(&b));
    }

    #[test]
    fn churn_counts_only_a_quick_change_back() {
        let t = Instant::now();
        let at = |s| t + Duration::from_secs(s);
        let mut c = Churn::default();
        c.note(1, 0, 3, at(0));
        c.note(1, 3, 1, at(2)); // back within 10 s
        c.note(1, 1, 1, at(3)); // no change
        c.note(1, 1, 3, at(20)); // long after
        c.note(2, 0, 2, at(21));
        c.note(2, 2, 3, at(22)); // same way again
        assert_eq!(c.changes, [4, 1]);
        assert_eq!(c.again, [0, 1]);
    }

    #[test]
    fn the_replacements_are_six_distinct_entries() {
        let r = replacements();
        let mut rvas: Vec<usize> = r.iter().map(|x| x.rva).collect();
        rvas.sort_unstable();
        rvas.dedup();
        assert_eq!(rvas.len(), 6);
        assert!(r.iter().all(|x| x.entry.len() >= 5 && x.with != 0));
    }
}
