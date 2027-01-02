//! Fixes for one known build of a title, applied to its mapped
//! image before any of its code runs. Each one compares the stock bytes it
//! replaces first and is left out, with a line saying so, when they differ
//! (another build): nothing is written blind.
//!
//! Fixed here:
//!
//! 1. The render-target heap (`STRATA_RT_HEAP_MB`, off by default, below 4096). The title
//!    makes nine heaps at start from a table of sizes in its read-only data
//!    (Series X's at `+0x61862a0`: a total, then nine sizes; 13,312 MB in
//!    all). Heap 2 (2,199 MB) holds the scene's render targets. When it has
//!    no room, the title's allocator (`+0x4fac3c0`) waits for room that never
//!    comes: the frames stop after the legal screen while the world loads,
//!    and the title's own watchdog fires 30 s later. Heap 2 is made the size
//!    asked and the total raised by as much. `STRATA_RT_HEAP_MB=0` leaves it.
//! 2. The streaming (tile) heap (`STRATA_TILE_HEAP_MB`, default 3977, the
//!    Series S size). On Series X the title asks for a 6,236 MiB streaming
//!    heap at start (`movabs r11, imm64` at `+0x24796bc`) and fills it as a
//!    cache; here all title memory is host RAM, so the larger render-target
//!    heap is paid for from it. Below 1,024 MiB the title stops in its init.
//!    `STRATA_TILE_HEAP_MB=0` leaves it.

/// Title memory added by the fixes (the render-target heap's growth): the
/// title commits its heaps at start and stops at its out-of-memory break
/// (`+0x2219650`) when their total is over the memory it is given.
static EXTRA_TITLE_MEMORY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The title memory budget: the console profile's, plus what the fixes added.
pub fn title_memory_bytes() -> u64 {
    crate::config::runtime()
        .console
        .title_memory_bytes
        .saturating_add(EXTRA_TITLE_MEMORY.load(std::sync::atomic::Ordering::Acquire))
}

/// Series X's heap table: a total, then nine heap sizes (8 bytes each).
const SERIES_X_HEAP_TABLE: usize = 0x0618_6250 + 0x50;
const STOCK_TOTAL: u64 = 13_312 << 20;
const STOCK_RT_HEAP: u64 = 2_199 << 20;
/// Off by default (0): this build's stock 2,199 MB heap runs at a 1440p output, and the larger heap
/// only took 1.8 GB more of the PC's RAM, which the title's start already nearly fills (28.5 GB
/// private in run 101). The wait it was made for (`+0x4fac3d7`) was an ordinary allocation's
/// return, not the out-of-memory path. `STRATA_RT_HEAP_MB=<MB>` still grows it, as for a 4K scene.
const DEFAULT_RT_HEAP_MB: u64 = 0;
/// The title's own render-target allocator (`+0x71c2808`) takes no heap of 4
/// GiB or more: at 4,400 MB it found no room for its first target and stopped
/// at `+0x2219650`.
const MOST_RT_HEAP_MB: u64 = 4_095;

/// `movabs r11, 0x185c00000` (6,236 MiB): the streaming heap's size load.
const TILE_HEAP_SITE: usize = 0x0247_96bc;
const STOCK_TILE_HEAP_CODE: [u8; 10] = [0x49, 0xbb, 0x00, 0x00, 0xc0, 0x85, 0x01, 0x00, 0x00, 0x00];
const STOCK_TILE_HEAP_MB: u64 = 6_236;
const MIN_TILE_HEAP_MB: u64 = 1_024;
const DEFAULT_TILE_HEAP_MB: u64 = 3_977;

/// `MB` from `var`, `default` when unset; `None` for `0` (leave the title's).
fn asked_mb(var: &str, default: u64) -> Option<u64> {
    match crate::envx::var(var)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        Some(0) => None,
        Some(mb) => Some(mb),
        None => (default != 0).then_some(default),
    }
}

pub(crate) fn say(line: &str) {
    println!("[INFO] title fix: {line}");
    crate::crash::log_line(&format!("title fix: {line}"));
}

/// Applies the fixes to the title image mapped at `base` (`size` bytes).
pub fn apply(base: usize, size: usize) {
    if base == 0 {
        return;
    }
    rt_heap(base, size);
    tile_heap(base, size);
    output_size(base, size);
    range_allocator(base, size);
    own_upscaler(base, size);
    speed_textures(base, size);
    crate::put_turn::hook(base, size);
    crate::title_quality::apply(base, size);
    crate::bink_planes::hook(base, size);
    crate::tex_locks::hook(base, size);
    crate::dead_objects::install(base, size);
    crate::null_tables::install(base, size);
    crate::pager::hook(base, size);
    crate::map_release::hook(base, size);
    crate::object_delete::hook(base, size);
    crate::phase_hold::hook(base, size);
    engine(base, size);
}

/// The executable's BLAKE3, hex, as it was read from disk.
static IMAGE_HASH: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Told of every image loaded; keeps the hash of the first executable.
pub(crate) fn note_image(pe: &crate::pe::Pe64Info, hash: &blake3::Hash) {
    if !pe.is_dll {
        let _ = IMAGE_HASH.set(hash.to_hex().to_string());
    }
}

/// How many of the engine changes were left out; `u32::MAX`: all.
pub static ENGINE_LEFT_OUT: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

/// How many parts of the native jobs were left to the title; `u32::MAX`: all.
pub static JOBS_LEFT_OUT: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

/// The changes to the title's job system, locks and pools
/// (`strata-engine`), last: some replace code the fixes before compare.
#[cfg(all(windows, target_arch = "x86_64"))]
fn engine(base: usize, size: usize) {
    let Some(hash) = IMAGE_HASH.get() else {
        return;
    };
    strata_engine::set_host(strata_engine::Host {
        log: crate::crash::log_line,
        frame: || crate::thunks::frame_counts().0,
        tls_index: crate::tls::title_index(),
        card_buffer: strata_gpu::card_only::take,
        buffer_gone: strata_gpu::card_only::give_back,
    });
    // SAFETY: the title's mapped image; none of its code has run.
    unsafe { strata_jobs::before_engine_changes(hash, base) };
    // SAFETY: as above.
    let placed = unsafe { strata_engine::install(hash, base, size) };
    ENGINE_LEFT_OUT.store(
        placed.unwrap_or(u32::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
    say(&match placed {
        Some(0) => "engine changes placed (STRATA_ENGINE=0 leaves them out)".to_owned(),
        Some(n) => format!("engine changes placed but for {n}, named above"),
        None => "engine changes left out: another build, or STRATA_ENGINE=0".to_owned(),
    });
    // After the engine changes: a job whose title code one of them changed is left out.
    // SAFETY: as above.
    let jobs = crate::tls::title_index().and_then(|tls_index| unsafe {
        let host = strata_jobs::Host {
            say: crate::crash::log_line,
            tls_index,
            tls_loads: crate::tls::redirected_loads(),
        };
        strata_jobs::install(hash, base, host)
    });
    JOBS_LEFT_OUT.store(
        jobs.unwrap_or(u32::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
    say(&match jobs {
        Some(0) => "native jobs placed (STRATA_JOBS=0 leaves them out)".to_owned(),
        Some(n) => format!("native jobs placed but for {n}, named above"),
        None => "native jobs left out: another build, or STRATA_JOBS=0".to_owned(),
    });
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn engine(_: usize, _: usize) {
    let _ = IMAGE_HASH.get();
}

// --- The title's own upscaler on Series S ---
//
// `frame_upscaler_pick_mode` returns 7 (AMD FidelityFX, through
// `amd_fidelityfx_loader_xbox.dll`) on a Series S whose caps have 0x40, and 6
// (the title's own temporal upscaler) otherwise. Strata has no answer for the
// console's FidelityFX calls, so on Series S the world is drawn into a path
// that never reaches the screen. The pick's last `cmovne eax, ecx` (taking 7)
// becomes a 3-byte `nop`: the title always takes its own upscaler, as on Series
// X. `STRATA_TITLE_FFX=1` leaves the pick.

const UPSCALER_PICK_CMOV: usize = 0x007e_9426;
/// `mov eax, 6; cmovne eax, ecx; add rsp, 28h`.
const UPSCALER_PICK_OLD: [u8; 12] = [
    0xb8, 0x06, 0, 0, 0, 0x0f, 0x45, 0xc1, 0x48, 0x83, 0xc4, 0x28,
];
const UPSCALER_PICK_NEW: [u8; 12] = [
    0xb8, 0x06, 0, 0, 0, 0x0f, 0x1f, 0x00, 0x48, 0x83, 0xc4, 0x28,
];

fn own_upscaler(base: usize, size: usize) {
    if crate::envx::var("STRATA_TITLE_FFX").is_ok_and(|v| v == "1") {
        say("upscaler pick left as the title has it (STRATA_TITLE_FFX=1)");
        return;
    }
    let at = UPSCALER_PICK_CMOV - 5;
    if at + UPSCALER_PICK_OLD.len() > size {
        return;
    }
    // SAFETY: the bytes compared first, in the mapped image; no title code
    // has run yet.
    let done = unsafe {
        crate::patch::write_code(
            (base + at) as *mut u8,
            &UPSCALER_PICK_OLD,
            &UPSCALER_PICK_NEW,
        )
    } == crate::patch::PatchResult::Applied;
    say(if done {
        "upscaler: the title takes its own temporal upscaler, not the console's FidelityFX (STRATA_TITLE_FFX=1 to keep it)"
    } else {
        "upscaler pick not changed: not the known build's bytes"
    });
}

// --- Textures at speed ---
//
// GPL-3.0-or-later. `tex_stream_band_motion_demote_q(new, old, entity)` answers with the
// detail a streamed texture is asked for. From 28 m/s in a road vehicle it lets nothing
// become finer than the coarsest where the thing is small or the ground's, so what comes
// into view stays blurred until the player slows down. Its last lines hold everything else
// to the level under the finest, a quarter of its bytes: at speed all goes there now.
// `STRATA_SPEED_TEXTURES=0` leaves the title's rule.

const SPEED_BAND: usize = 0x04fc_ab50;
/// The function up to `cmovb eax, edx; ret`.
const SPEED_BAND_CODE: [u8; 87] = [
    0x38, 0xd1, 0x77, 0x03, 0x89, 0xc8, 0xc3, 0x80, 0x3d, 0xbf, 0xcc, 0x90, 0x04, 0x01, 0x75, 0xf4,
    0xc5, 0xfa, 0x10, 0x05, 0xa8, 0xcc, 0x90, 0x04, 0xc5, 0xf8, 0x2e, 0x05, 0xc0, 0xcc, 0x90, 0x04,
    0x72, 0xe2, 0x4d, 0x85, 0xc0, 0x74, 0x13, 0xc5, 0xfa, 0x10, 0x05, 0x21, 0xf1, 0x18, 0x01, 0xc4,
    0xc1, 0x78, 0x2e, 0x80, 0xc8, 0x00, 0x00, 0x00, 0x76, 0x05, 0x31, 0xc9, 0x89, 0xc8, 0xc3, 0x80,
    0x3d, 0x8a, 0xcc, 0x90, 0x04, 0x00, 0x75, 0x0f, 0x0f, 0xb6, 0xd1, 0x80, 0xf9, 0x02, 0xb8, 0x02,
    0x00, 0x00, 0x00, 0x0f, 0x42, 0xc2, 0xc3,
];
/// `test r8, r8` (the entity) and the `movzx edx, cl` the last lines begin with.
const SPEED_BAND_ENTITY: usize = 34;
const SPEED_BAND_LAST: usize = 72;

/// The function with its look at the entity jumped over.
fn speed_band_code() -> [u8; 87] {
    let mut code = SPEED_BAND_CODE;
    let over = (SPEED_BAND_LAST - (SPEED_BAND_ENTITY + 2)) as u8;
    code[SPEED_BAND_ENTITY..SPEED_BAND_ENTITY + 3].copy_from_slice(&[0xeb, over, 0x90]);
    code
}

fn speed_textures(base: usize, size: usize) {
    if crate::envx::var("STRATA_SPEED_TEXTURES").is_ok_and(|v| v.trim() == "0") {
        say("textures at speed left as the title has them (STRATA_SPEED_TEXTURES=0)");
        return;
    }
    if SPEED_BAND + SPEED_BAND_CODE.len() > size {
        return;
    }
    // SAFETY: the bytes compared first, in the mapped image; no title code
    // has run yet.
    let done = unsafe {
        crate::patch::write_code(
            (base + SPEED_BAND) as *mut u8,
            &SPEED_BAND_CODE,
            &speed_band_code(),
        )
    } == crate::patch::PatchResult::Applied;
    say(if done {
        "textures keep their detail while the player drives fast"
    } else {
        "textures at speed not changed: not the known build's bytes"
    });
}

// --- The 16-bit range allocator ---
//
// GPL-3.0-or-later. The title's slot ensure (`+0xbc0380`) reads a slot's two sizes outside the
// allocator's lock, then calls helpers that lock around themselves, so two workers can both pass
// the size test and overwrite a live node: the free lists take a cycle (a walker spins) or a link
// becomes -1. And `is_free_node` accepts -1, which the merge scales by the node's 20 bytes into a
// write far outside the array. Strata's crashes reading -1 (`+0x4e9d275`, `+0x52ed0a7`) are this
// family. Fixed: the slot ensure runs whole under the allocator's own recursive lock, and the
// free-node head check's `je` becomes `jbe`. `STRATA_RANGE_ALLOCATOR_FIX=0` leaves both.

/// `slot_ensure(this, size, slot)`: its first 15 bytes (push rsi, rdi,
/// rbp, rbx; sub rsp, 28h; mov ebp, [r8+4]; mov rdi, r8), whole
/// instructions with no RIP-relative operand.
const SLOT_ENSURE: usize = 0x00bc_0380;
const SLOT_ENSURE_ENTRY: [u8; 15] = [
    0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x41, 0x8b, 0x68, 0x04, 0x4c, 0x89, 0xc7,
];
/// The allocator's recursive critical section: its object, lock and unlock.
const ALLOCATOR_LOCK_OBJECT: usize = 0x076b_8e70;
const ALLOCATOR_LOCK: usize = 0x0000_4b40;
const ALLOCATOR_UNLOCK: usize = 0x04d9_dab0;
/// `cmp word [rip+..], cx; je short`: `je` (0x74) to `jbe` (0x76).
const FREE_NODE_HEAD: usize = 0x00ad_52db;
const FREE_NODE_HEAD_OLD: [u8; 9] = [0x66, 0x39, 0x0d, 0x4e, 0x9d, 0x5b, 0x08, 0x74, 0x0a];
const FREE_NODE_HEAD_NEW: [u8; 9] = [0x66, 0x39, 0x0d, 0x4e, 0x9d, 0x5b, 0x08, 0x76, 0x0a];

static SLOT_ENSURE_ORIGINAL: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static LOCK_OBJECT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LOCK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static UNLOCK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

type SlotEnsureFn = unsafe extern "win64" fn(usize, u32, usize) -> usize;
type LockFn = unsafe extern "win64" fn(usize);

/// The slot ensure as it was, under the allocator's lock (recursive: the
/// helpers' own lock and unlock nest inside).
unsafe extern "win64" fn slot_ensure_locked(this: usize, size: u32, slot: usize) -> usize {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    // SAFETY: stored before the jump to here was written; never changed.
    unsafe {
        let lock = std::mem::transmute::<usize, LockFn>(LOCK.load(Relaxed));
        let unlock = std::mem::transmute::<usize, LockFn>(UNLOCK.load(Relaxed));
        let original =
            std::mem::transmute::<usize, SlotEnsureFn>(SLOT_ENSURE_ORIGINAL.load(Acquire));
        let object = LOCK_OBJECT.load(Relaxed);
        lock(object);
        let out = original(this, size, slot);
        unlock(object);
        out
    }
}

/// `jmp qword [rip+0]` and its 8-byte target: 14 bytes, reaches anywhere.
pub(crate) fn far_jump(to: usize) -> [u8; 14] {
    let mut code = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    code[6..].copy_from_slice(&(to as u64).to_le_bytes());
    code
}

/// The relay to the slot ensure as it was: its first 15 bytes, then a jump
/// to the rest. In executable memory of its own.
fn relay(base: usize) -> Option<usize> {
    relay_of(base + SLOT_ENSURE, &SLOT_ENSURE_ENTRY)
}

/// The relay to the function at `at` as it was: its first instructions
/// (`entry`, no RIP-relative ones), then a jump to the rest.
/// Copies `code` into fresh executable memory of ours; its address.
pub(crate) fn place_code(code: &[u8]) -> Option<usize> {
    let at = os::executable(code.len())?;
    // SAFETY: fresh memory of ours, as long as the code.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
    Some(at)
}

pub(crate) fn relay_of(at: usize, entry: &[u8]) -> Option<usize> {
    let mut code = entry.to_vec();
    code.extend_from_slice(&far_jump(at + entry.len()));
    let at = os::executable(code.len())?;
    // SAFETY: fresh memory of ours, as long as the code.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
    Some(at)
}

fn range_allocator(base: usize, size: usize) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    const WITHOUT: &str = "the title's range-allocator race (-1 links) is not fixed";
    if crate::envx::var("STRATA_RANGE_ALLOCATOR_FIX").is_ok_and(|v| v == "0") {
        say(&format!(
            "range allocator left as the title has it (STRATA_RANGE_ALLOCATOR_FIX=0): {WITHOUT}"
        ));
        return;
    }
    if [
        SLOT_ENSURE + 15,
        FREE_NODE_HEAD + 9,
        ALLOCATOR_LOCK_OBJECT,
        ALLOCATOR_UNLOCK,
    ]
    .iter()
    .any(|&end| end > size)
    {
        return;
    }
    // SAFETY: inside the mapped image (checked above).
    let entry = unsafe { std::slice::from_raw_parts((base + SLOT_ENSURE) as *const u8, 15) };
    if entry != SLOT_ENSURE_ENTRY {
        say(&format!(
            "range allocator: the slot ensure is not the known build's: {WITHOUT}"
        ));
        return;
    }
    LOCK_OBJECT.store(base + ALLOCATOR_LOCK_OBJECT, Relaxed);
    LOCK.store(base + ALLOCATOR_LOCK, Relaxed);
    UNLOCK.store(base + ALLOCATOR_UNLOCK, Relaxed);
    let Some(original) = relay(base) else {
        say(&format!(
            "range allocator: no memory for the relay: {WITHOUT}"
        ));
        return;
    };
    SLOT_ENSURE_ORIGINAL.store(original, Release);
    let mut jump = far_jump(slot_ensure_locked as *const () as usize).to_vec();
    jump.push(0xcc); // the 15th byte: no branch lands inside the prologue
    // SAFETY: the bytes compared above, in the mapped image; no title code
    // has run yet. `write_code` compares again and restores the protection.
    let hooked = unsafe {
        crate::patch::write_code((base + SLOT_ENSURE) as *mut u8, &SLOT_ENSURE_ENTRY, &jump)
    } == crate::patch::PatchResult::Applied;
    // SAFETY: as above.
    let checked = unsafe {
        crate::patch::write_code(
            (base + FREE_NODE_HEAD) as *mut u8,
            &FREE_NODE_HEAD_OLD,
            &FREE_NODE_HEAD_NEW,
        )
    } == crate::patch::PatchResult::Applied;
    say(&format!(
        "range allocator (16-bit): slot ensure under the allocator's lock: {}; free-node check rejects -1: {}",
        if hooked { "yes" } else { "NO" },
        if checked { "yes" } else { "NO" },
    ));
}

#[cfg(windows)]
mod os {
    unsafe extern "system" {
        fn VirtualAlloc(
            a: *mut std::ffi::c_void,
            n: usize,
            t: u32,
            p: u32,
        ) -> *mut std::ffi::c_void;
    }
    /// `len` bytes of fresh read/write/execute memory.
    pub fn executable(len: usize) -> Option<usize> {
        // SAFETY: a fresh allocation; MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE.
        let at = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 0x40) };
        (!at.is_null()).then_some(at as usize)
    }
}

// --- The output size ---
//
// On Series X the title presents at 3840x2160, its scene drawn at 2560x1440
// (two thirds) and scaled up by its own temporal pass. On a smaller desktop
// that is drawing pixels no one sees: the title is made to output 2560x1440
// instead, the way Series S's preset sets its output (legacy UI flag 1 and
// legacy UI size 3840x2160, so the menus and HUD are laid out on the 4K stage
// they are authored for), with its UI pool sized for 1440p targets. The title
// does not start with fewer than 1440 lines on Series X (its UI pool asserts,
// `int3` at `+0x247af2d`), so a 1080p desktop gets a 2560x1440 output with
// the scene drawn at 1920x1080 (scale 3/4), shown scaled to the screen by
// Strata's window. A desktop of 2160 lines or more keeps the stock output.
// `STRATA_TITLE_OUTPUT`: `auto` (default), `stock`, `1440p` (scene 1440p) or
// `1080p` (scene 1080p, output 1440p).

/// The UI setup's pool size: `mov ecx, 0x4000000` (Series X).
const UI_POOL: usize = 0x0247_ad4a;
const STOCK_UI_POOL: [u8; 5] = [0xb9, 0, 0, 0, 4];
/// The Series S UI setup's pool size: `mov eax, 0x5200000` (82 MiB).
const UI_POOL_S: usize = 0x0247_ad45;
const STOCK_UI_POOL_S: [u8; 5] = [0xb8, 0, 0, 0x20, 5];

fn series_s() -> bool {
    crate::config::runtime().console.model == crate::profile::ConsoleModel::SeriesS
}
/// Two 3840x2160 legacy UI surfaces and two 2560x1440 UI targets (64 KiB
/// tiled), rounded to 2 MiB: 94 MiB.
const UI_POOL_1440P: u32 = 0x05e0_0000;
/// The settings collection copy's last store of the video block and the
/// `vzeroupper` after it: `vmovups [rsi+0x638], ymm0; vzeroupper`.
const SETTINGS_COPY: usize = 0x01d7_0b98;
const STOCK_SETTINGS_COPY: [u8; 11] = [0xc5, 0xfc, 0x11, 0x86, 0x38, 0x06, 0, 0, 0xc5, 0xf8, 0x77];
/// `int3` padding between two functions, 59 bytes, for our code.
const SETTINGS_CAVE: usize = 0x055f_f285;
const SETTINGS_CAVE_LEN: usize = 59;
/// The title's temporal pass's scene scale (2/3 on Series X).
const TEMPORAL_SCALE: usize = 0x028f_1e7e;

/// The output and scene heights asked for, `None` for the stock output.
fn output_asked() -> Option<(u32, u32)> {
    let asked = crate::envx::var("STRATA_TITLE_OUTPUT")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    match asked.as_str() {
        "stock" | "4k" | "0" => None,
        "1440p" => Some((1440, 1440)),
        "1080p" => Some((1440, 1080)),
        // A Series S outputs 1920x1080 with its interface on a 3840x2160 plane of its own, but the
        // title takes its output from its saved settings, which a Series X start wrote as 3840x2160
        // with no interface plane: it then drew a Series X frame on a Series S and showed black
        // (runs 217-219, `settings.xml` `resolutionFullscreen` 3840x2160, `uiOverlay` false). The
        // settings are set to the Series S ones at every start, through the Resolution option
        // (`video.resolutionFullscreen`, block +0x654).
        _ if series_s() => Some((1080, 1080)),
        _ => {
            let (_, h) = strata_gpu::window::primary_monitor_size();
            if h == 0 || h >= 2160 {
                None
            } else if h <= 1080 {
                Some((1440, 1080))
            } else {
                Some((1440, 1440))
            }
        }
    }
}

/// The output size the title was patched to make (width << 32 | height), 0
/// for the stock one.
static PATCHED_OUTPUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The output size the title makes: the patched one, else the console's.
pub fn title_output() -> (u32, u32) {
    let v = PATCHED_OUTPUT.load(std::sync::atomic::Ordering::Acquire);
    if v != 0 {
        return ((v >> 32) as u32, v as u32);
    }
    let c = &crate::config::runtime().console;
    (c.output_width, c.output_height)
}

fn settings_cave(output: (u32, u32)) -> Vec<u8> {
    let pair = |w: u32, h: u32| (u64::from(h) << 32 | u64::from(w)).to_le_bytes();
    let mut cave = Vec::with_capacity(SETTINGS_CAVE_LEN);
    cave.extend_from_slice(&STOCK_SETTINGS_COPY[..8]); // the store, as the title has it
    cave.extend_from_slice(&[0xc6, 0x86, 0x38, 0x06, 0, 0, 0x01]); // mov byte [rsi+0x638], 1
    cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, legacy UI size
    cave.extend_from_slice(&pair(3840, 2160));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x3c, 0x06, 0, 0]); // mov [rsi+0x63c], rax
    cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, output size
    cave.extend_from_slice(&pair(output.0, output.1));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x54, 0x06, 0, 0]); // mov [rsi+0x654], rax
    cave.extend_from_slice(&[0xc5, 0xf8, 0x77]); // vzeroupper
    let back = (SETTINGS_COPY + STOCK_SETTINGS_COPY.len()) as i64
        - (SETTINGS_CAVE + cave.len() + 5) as i64;
    cave.push(0xe9); // jmp back
    cave.extend_from_slice(&(back as i32).to_le_bytes());
    debug_assert!(cave.len() <= SETTINGS_CAVE_LEN);
    cave
}

fn output_size(base: usize, size: usize) {
    let s = series_s();
    let Some((lines, scene_lines)) = output_asked() else {
        say(if s {
            "output size left as the title has it (1920x1080 on a Series S; STRATA_TITLE_OUTPUT)"
        } else {
            "output size left as the title has it (3840x2160; STRATA_TITLE_OUTPUT)"
        });
        return;
    };
    let (pool_at, stock_pool) = if s {
        (UI_POOL_S, STOCK_UI_POOL_S)
    } else {
        (UI_POOL, STOCK_UI_POOL)
    };
    let output = (lines * 16 / 9, lines);
    if SETTINGS_CAVE + SETTINGS_CAVE_LEN > size {
        return;
    }
    let read = |at: usize, len: usize| -> &[u8] {
        // SAFETY: inside the mapped image (checked above); readable.
        unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) }
    };
    if read(pool_at, 5) != stock_pool
        || read(SETTINGS_COPY, 11) != STOCK_SETTINGS_COPY
        || read(SETTINGS_CAVE, SETTINGS_CAVE_LEN)
            .iter()
            .any(|&b| b != 0xcc)
        || read(TEMPORAL_SCALE, 4) != (2.0f32 / 3.0).to_le_bytes()
    {
        say("output size not changed: the title's code is not the known build's");
        return;
    }
    // Series S at its own 1080p keeps its pool and its temporal scale.
    let stock_s = s && output == (1920, 1080);
    let mut pool = stock_pool;
    if !stock_s {
        pool[1..].copy_from_slice(&UI_POOL_1440P.to_le_bytes());
    }
    let cave = settings_cave(output);
    let mut site = [0x90u8; 11];
    site[0] = 0xe9;
    site[1..5].copy_from_slice(
        &((SETTINGS_CAVE as i64 - (SETTINGS_COPY + 5) as i64) as i32).to_le_bytes(),
    );
    let scale = if stock_s {
        (2.0f32 / 3.0).to_le_bytes()
    } else {
        (scene_lines as f32 / lines as f32).to_le_bytes()
    };
    let w = |at: usize, old: &[u8], new: &[u8]| {
        // SAFETY: inside the mapped image, checked above; no title code runs.
        unsafe {
            crate::patch::write_code((base + at) as *mut u8, old, new)
                == crate::patch::PatchResult::Applied
        }
    };
    // The cave first, then the jump to it.
    let ok = w(pool_at, &stock_pool, &pool)
        && w(
            SETTINGS_CAVE,
            &[0xcc; SETTINGS_CAVE_LEN][..cave.len()],
            &cave,
        )
        && w(SETTINGS_COPY, &STOCK_SETTINGS_COPY, &site)
        && w(TEMPORAL_SCALE, &(2.0f32 / 3.0).to_le_bytes(), &scale);
    let (mw, mh) = strata_gpu::window::primary_monitor_size();
    // Series S at its own 1080p draws the scene at the stock 2/3 (1280x720).
    let shown_scene = if stock_s { lines * 2 / 3 } else { scene_lines };
    if ok {
        PATCHED_OUTPUT.store(
            u64::from(output.0) << 32 | u64::from(output.1),
            std::sync::atomic::Ordering::Release,
        );
        say(&format!(
            "output {}x{} with the scene at {}x{} for a {mw}x{mh} desktop (stock 3840x2160 from 2560x1440; STRATA_TITLE_OUTPUT=stock keeps it)",
            output.0,
            output.1,
            shown_scene * 16 / 9,
            shown_scene
        ));
    } else {
        say("output size: a write failed; the title may be half patched");
    }
}

fn rt_heap(base: usize, size: usize) {
    let Some(mb) = asked_mb("STRATA_RT_HEAP_MB", DEFAULT_RT_HEAP_MB) else {
        say("render-target heap left as the title has it (STRATA_RT_HEAP_MB=0)");
        return;
    };
    let total_at = SERIES_X_HEAP_TABLE;
    let heap_at = SERIES_X_HEAP_TABLE + 8 + 2 * 8;
    if heap_at + 8 > size {
        return;
    }
    // SAFETY: inside the mapped image (checked above); readable data.
    let (total, heap) = unsafe {
        (
            ((base + total_at) as *const u64).read_unaligned(),
            ((base + heap_at) as *const u64).read_unaligned(),
        )
    };
    if total != STOCK_TOTAL || heap != STOCK_RT_HEAP {
        say(&format!(
            "render-target heap not changed: the heap table is not the known build's (total {total:#x}, heap 2 {heap:#x})"
        ));
        return;
    }
    let bytes = mb << 20;
    if bytes <= heap || mb > MOST_RT_HEAP_MB {
        say(&format!(
            "render-target heap not changed: STRATA_RT_HEAP_MB={mb} is not above the stock 2199 MB and below {} MB (the title's allocator's limit)",
            MOST_RT_HEAP_MB + 1
        ));
        return;
    }
    let new_total = total + (bytes - heap);
    // SAFETY: the two fields read above, in the mapped image; no title code
    // has run yet. `write_code` checks the bytes again and restores the
    // page's protection.
    let ok = unsafe {
        crate::patch::write_code(
            (base + heap_at) as *mut u8,
            &heap.to_le_bytes(),
            &bytes.to_le_bytes(),
        ) == crate::patch::PatchResult::Applied
            && crate::patch::write_code(
                (base + total_at) as *mut u8,
                &total.to_le_bytes(),
                &new_total.to_le_bytes(),
            ) == crate::patch::PatchResult::Applied
    };
    if ok {
        EXTRA_TITLE_MEMORY.fetch_add(bytes - heap, std::sync::atomic::Ordering::AcqRel);
        say(&format!(
            "render-target heap {mb} MB (stock 2199 MB; STRATA_RT_HEAP_MB)"
        ));
    } else {
        say("render-target heap not changed: the table could not be written");
    }
}

fn tile_heap(base: usize, size: usize) {
    let Some(mb) = asked_mb("STRATA_TILE_HEAP_MB", DEFAULT_TILE_HEAP_MB) else {
        say("streaming heap left as the title has it (STRATA_TILE_HEAP_MB=0)");
        return;
    };
    if !(MIN_TILE_HEAP_MB..=STOCK_TILE_HEAP_MB).contains(&mb) {
        say(&format!(
            "streaming heap not changed: STRATA_TILE_HEAP_MB={mb} is outside {MIN_TILE_HEAP_MB}..={STOCK_TILE_HEAP_MB}"
        ));
        return;
    }
    if TILE_HEAP_SITE + STOCK_TILE_HEAP_CODE.len() > size {
        return;
    }
    let mut code = STOCK_TILE_HEAP_CODE;
    code[2..].copy_from_slice(&(mb << 20).to_le_bytes());
    // SAFETY: inside the mapped image (checked above); no title code has run.
    let r = unsafe {
        crate::patch::write_code(
            (base + TILE_HEAP_SITE) as *mut u8,
            &STOCK_TILE_HEAP_CODE,
            &code,
        )
    };
    if r == crate::patch::PatchResult::Applied {
        say(&format!(
            "streaming heap {mb} MiB (stock 6236 MiB; STRATA_TILE_HEAP_MB)"
        ));
    } else {
        say("streaming heap not changed: its size load is not the known build's");
    }
}

#[cfg(not(windows))]
mod os {
    pub fn executable(_len: usize) -> Option<usize> {
        None
    }
}

#[cfg(test)]
mod range_allocator_tests {
    use super::*;

    #[test]
    fn free_node_patch_changes_only_je_to_jbe() {
        assert_eq!(FREE_NODE_HEAD_OLD[7], 0x74);
        assert_eq!(FREE_NODE_HEAD_NEW[7], 0x76);
        let differ = FREE_NODE_HEAD_OLD
            .iter()
            .zip(FREE_NODE_HEAD_NEW)
            .filter(|(a, b)| **a != *b)
            .count();
        assert_eq!(differ, 1);
    }

    #[test]
    fn textures_at_speed_go_to_the_rules_last_lines() {
        let code = speed_band_code();
        let at = SPEED_BAND_ENTITY;
        assert_eq!(SPEED_BAND_CODE[at..at + 3], [0x4d, 0x85, 0xc0]);
        assert_eq!(code[at], 0xeb);
        let to = at + 2 + usize::from(code[at + 1]);
        // movzx edx, cl; cmp cl, 2
        assert_eq!(code[to..to + 6], [0x0f, 0xb6, 0xd1, 0x80, 0xf9, 0x02]);
        let changed = (0..87).filter(|&i| code[i] != SPEED_BAND_CODE[i]);
        assert!(changed.into_iter().all(|i| (at..at + 3).contains(&i)));
    }

    #[test]
    fn upscaler_patch_only_drops_the_cmov() {
        let differ: Vec<usize> = (0..12)
            .filter(|&i| UPSCALER_PICK_OLD[i] != UPSCALER_PICK_NEW[i])
            .collect();
        assert_eq!(differ, vec![6, 7]);
        assert_eq!(&UPSCALER_PICK_NEW[5..8], &[0x0f, 0x1f, 0x00]);
    }

    #[test]
    fn hook_fits_the_prologue() {
        assert_eq!(
            far_jump(0x1234_5678_9abc).len() + 1,
            SLOT_ENSURE_ENTRY.len()
        );
        assert_eq!(
            &far_jump(0x1122_3344_5566_7788)[6..],
            &0x1122_3344_5566_7788u64.to_le_bytes()
        );
    }
}
