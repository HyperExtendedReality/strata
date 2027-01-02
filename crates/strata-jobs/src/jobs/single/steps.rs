use super::{base, entry, fetch_owned, place, read};
use crate::patching::detour::{self, DetourError};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const AHEAD: usize = 0x200;

#[target_feature(enable = "avx2")]
unsafe fn table(at: usize, count: usize) {
    unsafe {
        let ids = at + 8;
        let slots = ids + count * 4;
        let end = slots + count * 8;
        (at as *mut u64).write_unaligned(0);
        let mut next = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let step = _mm256_set1_epi32(8);
        let mut to = ids;
        while to < slots {
            fetch_owned(to + AHEAD);
            _mm256_storeu_si256(to as *mut __m256i, next);
            next = _mm256_add_epi32(next, step);
            _mm256_storeu_si256((to + 32) as *mut __m256i, next);
            next = _mm256_add_epi32(next, step);
            to += 64;
        }
        let zero = _mm256_setzero_si256();
        while to < end {
            fetch_owned(to + AHEAD);
            _mm256_storeu_si256(to as *mut __m256i, zero);
            _mm256_storeu_si256((to + 32) as *mut __m256i, zero);
            to += 64;
        }
    }
}

unsafe extern "win64" fn filled<const COUNT: usize>(at: usize) -> usize {
    unsafe { table(at, COUNT) };
    at
}

static CLEAN: AtomicUsize = AtomicUsize::new(0);
static ROOM: AtomicU32 = AtomicU32::new(0);

unsafe extern "win64" fn used(count: u32, world: usize) -> u32 {
    let room = unsafe { read::<u32>(world + 0x2_0e08) };
    let list = unsafe { read::<usize>(world + 0x2_0e10) };
    let same =
        CLEAN.swap(list, Ordering::Relaxed) == list && ROOM.swap(room, Ordering::Relaxed) == room;
    if same { count.min(room) } else { room }
}

fn stub() -> [u8; 26] {
    let mut code = [0; 26];
    code[..11].copy_from_slice(&[
        0x89, 0xc1, 0x48, 0x89, 0xf2, 0x48, 0x83, 0xec, 0x28, 0x48, 0xb8,
    ]);
    code[11..19].copy_from_slice(&(used as *const () as usize).to_le_bytes());
    code[19..].copy_from_slice(&[0xff, 0xd0, 0x48, 0x83, 0xc4, 0x28, 0xc3]);
    code
}

pub(super) fn install() -> Result<(), ReplaceError> {
    if !is_x86_feature_detected!("avx2") {
        return Ok(());
    }
    let table = |name, at, with| entry(name, at, &[0x48, 0x89, 0xc8, 0x31, 0xc9, 0x89, 0x08], with);
    let tables = [
        table("steps_128", 0x55d_9b80, filled::<128> as *const () as usize),
        table("steps_512", 0x55d_9bb0, filled::<512> as *const () as usize),
        table(
            "steps_4096",
            0x55d_9bf0,
            filled::<4096> as *const () as usize,
        ),
    ];
    place("steps", &tables, &[])?;
    let room = [0x8b, 0x86, 0x08, 0x0e, 0x02, 0x00];
    match unsafe { detour::call_stub(base() + 0x444_fdf1, &room, &stub()) } {
        Ok(()) => {}
        Err(error @ DetourError::Write(..)) => {
            crate::log::error!(%error, "steps: the clear may be half replaced");
        }
        Err(error) => crate::log::warn!(%error, "steps: keeping the title's own clear"),
    }
    Ok(())
}
