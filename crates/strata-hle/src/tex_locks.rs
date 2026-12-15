//! The title's texture/buffer lock close (`tex_unlock(lock)`, MiniXS
//! `WcHeapWrites::unlock` and texture events `lock_written`): the end of
//! every CPU write window on a texture's or a buffer's memory. MiniXS takes
//! a lock that may write as the event that the memory holds the resource's
//! contents now, and uploads it whole; it does not rely on watching pages.
//!
//! Detoured here to tell the texture watch the locked range changed
//! (`tex_watch::lock_written`): every texture there is read again at its
//! next use, whether or not a page fault or write watch saw the writes.
//!
//! The lock (`rage_tex_lock`, 64 bytes): +0 the pointer, +0x18 the size
//! (four bytes), +0x3C the mode (a byte: 1 read, 2 write, 3 read-write,
//! 4 discard, 5 no-overwrite).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// `tex_unlock` in the retail build (MiniXS `RETAIL_BUILD`).
const UNLOCK: usize = 0x04e8_abe0;
/// `mov r8, rcx; mov rcx, [rcx+10h]; test rcx, rcx; jne +1; ret`: moved to
/// the relay whole. Its `jne` skips the `ret` onto the relay's jump back to
/// +13, as it skipped it onto the instruction there.
const ENTRY: [u8; 13] = [
    0x49, 0x89, 0xc8, 0x48, 0x8b, 0x49, 0x10, 0x48, 0x85, 0xc9, 0x75, 0x01, 0xc3,
];
const POINTER_AT: usize = 0;
const SIZE_AT: usize = 0x18;
const MODE_AT: usize = 0x3c;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);

type Unlock = unsafe extern "system" fn(usize, usize, usize, usize) -> usize;

/// Whether a lock of `mode` may have written.
fn writes(mode: u8) -> bool {
    matches!(mode, 2..=5)
}

unsafe extern "system" fn unlocked(lock: usize, b: usize, c: usize, d: usize) -> usize {
    // Read before the close, which may clear the lock.
    // SAFETY: the title's lock object, valid for the call when non-null.
    let written = (lock != 0)
        .then(|| unsafe {
            let at = ((lock + POINTER_AT) as *const u64).read_unaligned();
            let len = ((lock + SIZE_AT) as *const u32).read_unaligned();
            let mode = ((lock + MODE_AT) as *const u8).read_unaligned();
            (writes(mode) && at != 0 && len != 0).then_some((at, u64::from(len)))
        })
        .flatten();
    // SAFETY: the function as it was (stored before the jump was written).
    let original =
        unsafe { std::mem::transmute::<usize, Unlock>(ORIGINAL.load(Ordering::Acquire)) };
    let result = unsafe { original(lock, b, c, d) };
    if let Some((at, len)) = written {
        WRITES.fetch_add(1, Ordering::Relaxed);
        crate::tex_watch::lock_written(at, len);
    }
    result
}

/// How many write locks were closed so far.
pub fn writes_seen() -> u64 {
    WRITES.load(Ordering::Relaxed)
}

/// `mov rax, to; jmp rax; nop`: rax is free at a function's entry.
fn entry_jump(to: usize) -> [u8; 13] {
    let mut code = [0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0, 0x90];
    code[2..10].copy_from_slice(&(to as u64).to_le_bytes());
    code
}

pub fn hook(base: usize, size: usize) {
    if crate::envx::var("STRATA_LOCK_EVENTS").is_ok_and(|v| v == "0") || UNLOCK + ENTRY.len() > size
    {
        return;
    }
    // SAFETY: inside the mapped image (checked above).
    let entry = unsafe { std::slice::from_raw_parts((base + UNLOCK) as *const u8, ENTRY.len()) };
    if entry != ENTRY {
        return;
    }
    let Some(original) = crate::title_fixes::relay_of(base + UNLOCK, &ENTRY) else {
        return;
    };
    ORIGINAL.store(original, Ordering::Release);
    // SAFETY: the bytes compared above, in the mapped image; no title code
    // has run yet.
    let placed = unsafe {
        crate::patch::write_code(
            (base + UNLOCK) as *mut u8,
            &ENTRY,
            &entry_jump(unlocked as *const () as usize),
        )
    } == crate::patch::PatchResult::Applied;
    crate::crash::log_line(&format!(
        "title fix: texture lock close hooked (written locks refresh their textures, MiniXS lock events): {}",
        if placed { "yes" } else { "NO" }
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_modes() {
        assert!(!writes(0));
        assert!(!writes(1));
        assert!((2..=5).all(writes));
        assert!(!writes(6));
    }

    #[test]
    fn entry_jump_is_mov_rax_jmp_rax() {
        let j = entry_jump(0x1122_3344_5566_7788);
        assert_eq!(j.len(), ENTRY.len());
        assert_eq!(&j[..2], &[0x48, 0xb8]);
        assert_eq!(
            u64::from_le_bytes(j[2..10].try_into().unwrap()),
            0x1122_3344_5566_7788
        );
        assert_eq!(&j[10..], &[0xff, 0xe0, 0x90]);
    }
}
