//! Thread slots that patched code reaches with one `gs:` operand: the first 64
//! TLS slots lie in the thread's own block, and start as zero on every thread.

use windows_sys::Win32::System::Threading::{TLS_OUT_OF_INDEXES, TlsAlloc, TlsFree};

const IN_BLOCK: u32 = 64;
const FIRST: usize = 0x1480;

/// `count` slots side by side, for the process: the first one's offset from `gs`.
pub fn take(count: u32) -> Option<i32> {
    let mut held: Vec<u32> = Vec::new();
    let mut found = None;
    while found.is_none() {
        // SAFETY: a plain call.
        let slot = unsafe { TlsAlloc() };
        if slot == TLS_OUT_OF_INDEXES {
            break;
        }
        held.push(slot);
        if slot >= IN_BLOCK {
            break;
        }
        found = (0..=slot)
            .rev()
            .take_while(|at| held.contains(at))
            .nth(count as usize - 1);
    }
    let kept = found.map_or(0..0, |first| first..first + count);
    for slot in held.into_iter().filter(|slot| !kept.contains(slot)) {
        // SAFETY: taken above, and given to nobody.
        unsafe { TlsFree(slot) };
    }
    found.and_then(|first| i32::try_from(FIRST + first as usize * 8).ok())
}

/// Where the calling thread has the slot at `offset`.
#[inline(always)]
pub fn here(offset: i32) -> usize {
    let block: usize;
    // SAFETY: the thread block's own address, a plain load.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x30]", out(reg) block, options(nostack, readonly, preserves_flags));
    }
    block + offset as usize
}

#[cfg(test)]
mod tests {
    #[test]
    fn slots_lie_side_by_side_and_start_empty() {
        let at = super::take(8).expect("slots");
        let own = super::here(at) as *mut u64;
        // SAFETY: eight slots of this thread's.
        unsafe {
            for i in 0..8 {
                assert_eq!(own.add(i).read(), 0);
                own.add(i).write(i as u64 + 1);
            }
            let seen: u64;
            std::arch::asm!("mov {}, gs:[{}]", out(reg) seen, in(reg) at as i64 + 56);
            assert_eq!(seen, 8);
        }
        let other = std::thread::spawn(move || unsafe { (super::here(at) as *const u64).read() });
        assert_eq!(other.join().unwrap(), 0);
    }
}
