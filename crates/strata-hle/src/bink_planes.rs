//! The title's video player's write-back of a decoded Bink frame
//! (`tex_bink_writeback_frame_planes`, MiniXS/vodka `VideoPlanes`): called
//! at the end of `tex_bink_decode_frame` once the decode was waited for,
//! with the player in rcx. The planes of the set just decoded are written
//! through window-A pointers; the textures the GPU samples are at the same
//! offset in window B (the pager's windows, title globals).
//!
//! Detoured here to tell the texture watch each frame's planes changed
//! (`tex_watch::video_written`: fed at the event, never page-protected, as
//! MiniXS/vodka feed them); `STRATA_TRACE_BINK=1` logs them.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// `push rsi; push rdi; push rbx; sub rsp, 20h; cmp byte [rcx+198h], 0`.
const WRITEBACK: usize = 0x0532_f140;
const ENTRY: [u8; 14] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x80, 0xb9, 0x98, 0x01, 0x00, 0x00, 0x00,
];
/// The pager's windows: window A, its size, window B (title globals).
const WINDOW_A: usize = 0x09e1_dac0;
const WINDOW_SIZE: usize = 0x09e1_dac8;
const WINDOW_B: usize = 0x09e1_dad0;
// The player's fields (MiniXS `crates/larp-game/src/hooks.rs`).
const NO_TEXTURES_AT: usize = 408;
const STATE_AT: usize = 452;
const PLAYING: u8 = 9;
const SET_AT: usize = 108;
const SETS_AT: usize = 112;
const SET_STRIDE: usize = 80;
const PLANE_STRIDE: usize = 16;
const SETS: u32 = 3;
const PLANES: usize = 5;
const INFO_AT: usize = 0x160;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);

/// The windows now: (A, size, B).
fn windows() -> (usize, usize, usize) {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: title globals, eight bytes each, in the mapped image.
    let read = |rva: usize| unsafe { ((base + rva) as *const usize).read_volatile() };
    (read(WINDOW_A), read(WINDOW_SIZE), read(WINDOW_B))
}

/// Window-B address of window-A `at` (itself when outside window A).
pub fn bound(at: usize) -> usize {
    let (a, size, b) = windows();
    if size != 0 && at >= a && at - a < size {
        at - a + b
    } else {
        at
    }
}

/// Plane `plane` of set `set`'s bytes: its texture info (the player's
/// table at +0x160, five entries a set) gives width at +0x38 and height at
/// +0x3a; the title's size is the width rounded up to 256 times the height
/// (`0x1405ec160`, as the write-back itself computes it).
///
/// # Safety
/// As [`planes`].
unsafe fn plane_bytes(p: *const u8, set: u32, plane: usize) -> usize {
    // SAFETY: the caller's player; the build's offsets.
    unsafe {
        let table = p.add(INFO_AT).cast::<*const u8>().read_unaligned();
        if table.is_null() {
            return 0;
        }
        let info = table
            .add((set as usize * PLANES + plane) * 8)
            .cast::<*const u8>()
            .read_unaligned();
        if info.is_null() {
            return 0;
        }
        let (w, h) = (
            info.add(0x38).cast::<u16>().read_unaligned(),
            info.add(0x3a).cast::<u16>().read_unaligned(),
        );
        (usize::from(w).next_multiple_of(256)) * usize::from(h)
    }
}

/// The present planes of the set just decoded: (plane, window-A pointer, bytes).
///
/// # Safety
/// `player` is the player the title passed, alive for its call.
unsafe fn planes(player: usize) -> Option<(u32, Vec<(u32, usize, usize)>)> {
    let p = player as *const u8;
    // SAFETY: the caller's player; the build's offsets.
    unsafe {
        if p.add(NO_TEXTURES_AT).read() != 0 || p.add(STATE_AT).read() != PLAYING {
            return None;
        }
        let set = p.add(SET_AT).cast::<u32>().read_unaligned();
        if set >= SETS {
            return None;
        }
        let mut out = Vec::with_capacity(PLANES);
        for plane in 0..PLANES {
            let at = p.add(SETS_AT + SET_STRIDE * set as usize + PLANE_STRIDE * plane);
            let (buffer, allocate) = (
                at.cast::<u64>().read_unaligned(),
                at.add(8).cast::<u32>().read_unaligned(),
            );
            if allocate != 0 && buffer != 0 {
                out.push((plane as u32, buffer as usize, plane_bytes(p, set, plane)));
            }
        }
        Some((set, out))
    }
}

type Writeback = unsafe extern "system" fn(usize, usize, usize, usize) -> usize;

unsafe extern "system" fn written_back(player: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: the function as it was (stored before the jump was written).
    let original =
        unsafe { std::mem::transmute::<usize, Writeback>(ORIGINAL.load(Ordering::Acquire)) };
    let result = unsafe { original(player, b, c, d) };
    if player == 0 {
        return result;
    }
    let n = CALLS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: the title's player, alive through this call.
    let Some((set, planes)) = (unsafe { planes(player) }) else {
        return result;
    };
    if crate::bink::trace_on() && (n < 4 || n.is_multiple_of(15)) {
        let (wa, ws, wb) = windows();
        let mut line = format!(
            "[TRACE_BINK] writeback #{n} player {player:#x} set {set}; windows A {wa:#x} size {ws:#x} B {wb:#x}:"
        );
        for &(plane, at, bytes) in &planes {
            let to = bound(at);
            let (same, nz) = compare(at, to, 4096);
            let mean = mean_of(at, bytes);
            line += &format!(
                " p{plane} A {at:#x} -> B {to:#x} ({bytes:#x} bytes): same {same}/4096 nonzero-A {nz} mean {mean:.1}"
            );
        }
        crate::crash::log_line(&line);
    }
    dump(n, &planes);
    for &(_, at, bytes) in &planes {
        let to = bound(at);
        crate::tex_watch::video_written(to as u64, bytes as u64);
        if to != at {
            crate::tex_watch::video_written(at as u64, bytes as u64);
        }
    }
    result
}

/// The mean of 4096 bytes sampled evenly over `[at, at + len)`.
fn mean_of(at: usize, len: usize) -> f64 {
    if len < 4096 {
        return -1.0;
    }
    let step = len / 4096;
    let (mut sum, mut n, mut block, mut ok) = (0u64, 0u64, usize::MAX, false);
    for i in 0..4096 {
        let a = at + i * step;
        if a >> 16 != block {
            block = a >> 16;
            ok = crate::tex_watch::os::readable(a as u64, 1);
        }
        if ok {
            // SAFETY: the byte's page is committed and readable (checked above).
            sum += u64::from(unsafe { (a as *const u8).read_volatile() });
            n += 1;
        }
    }
    if n == 0 { -1.0 } else { sum as f64 / n as f64 }
}

/// Bytes equal at `a` and `b` and nonzero at `a`, of the first `len` (only
/// where both are readable).
fn compare(a: usize, b: usize, len: usize) -> (usize, usize) {
    if !crate::tex_watch::os::readable(a as u64, len as u64)
        || !crate::tex_watch::os::readable(b as u64, len as u64)
    {
        return (0, 0);
    }
    // SAFETY: both ranges are committed and readable (checked above).
    let (x, y) = unsafe {
        (
            std::slice::from_raw_parts(a as *const u8, len),
            std::slice::from_raw_parts(b as *const u8, len),
        )
    };
    (
        x.iter().zip(y).filter(|(p, q)| p == q).count(),
        x.iter().filter(|&&v| v != 0).count(),
    )
}

/// Places the detour in the image at `base` (`size` bytes) if it is the
/// known build's.
pub fn hook(base: usize, size: usize) {
    if WRITEBACK + ENTRY.len() > size || WINDOW_B + 8 > size {
        return;
    }
    // SAFETY: inside the mapped image (checked above).
    let entry = unsafe { std::slice::from_raw_parts((base + WRITEBACK) as *const u8, ENTRY.len()) };
    if entry != ENTRY {
        return;
    }
    BASE.store(base, Ordering::Relaxed);
    let Some(original) = crate::title_fixes::relay_of(base + WRITEBACK, &ENTRY) else {
        return;
    };
    ORIGINAL.store(original, Ordering::Release);
    let jump = crate::title_fixes::far_jump(written_back as *const () as usize);
    // SAFETY: the bytes compared above, in the mapped image; no title code
    // has run yet.
    let placed = unsafe { crate::patch::write_code((base + WRITEBACK) as *mut u8, &ENTRY, &jump) }
        == crate::patch::PatchResult::Applied;
    crate::crash::log_line(&format!(
        "title fix: Bink frame write-back hooked (video planes reach their textures): {}",
        if placed { "yes" } else { "NO" }
    ));
}

/// `STRATA_BINK_DUMP=<n>`: write-back `n`'s planes go to
/// `bink-<n>-p<plane>.raw` in the working folder (diagnostics).
fn dump(n: u64, planes: &[(u32, usize, usize)]) {
    static WANTED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let Some(want) = *WANTED.get_or_init(|| {
        crate::envx::var("STRATA_BINK_DUMP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    }) else {
        return;
    };
    if n != want {
        return;
    }
    for &(plane, at, bytes) in planes {
        let mut out = vec![0u8; bytes];
        for (i, chunk) in out.chunks_mut(4096).enumerate() {
            let a = at + i * 4096;
            if crate::tex_watch::os::readable(a as u64, chunk.len() as u64) {
                // SAFETY: committed and readable (checked above).
                unsafe {
                    std::ptr::copy_nonoverlapping(a as *const u8, chunk.as_mut_ptr(), chunk.len())
                };
            }
        }
        let _ = std::fs::write(format!("bink-{n}-p{plane}.raw"), &out);
    }
    crate::crash::log_line(&format!(
        "[TRACE_BINK] write-back {n} dumped ({} planes)",
        planes.len()
    ));
}
