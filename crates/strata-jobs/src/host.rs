//! What the jobs ask of the process they run in.

pub mod fault;
pub mod mem;
pub mod scheduler;
pub mod slots;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

/// What the runtime the jobs are part of tells them.
#[derive(Clone, Copy)]
pub struct Host {
    /// A line for the log.
    pub say: fn(&str),
    /// The slot of a thread's TLS array that holds the title's block.
    pub tls_index: u32,
    /// Where the runtime redirected a load of that array (nine bytes, from the
    /// image's start) and the register it is for.
    pub tls_loads: &'static [(u32, u8)],
}

static HOST: OnceLock<Host> = OnceLock::new();
static TLS_INDEX: AtomicU32 = AtomicU32::new(0);

pub fn set(host: Host) {
    TLS_INDEX.store(host.tls_index, Ordering::Relaxed);
    let _ = HOST.set(host);
}

/// The calling thread's block of the title's static TLS. The title, compiled as
/// a program of its own, takes the array's first slot for it; here that is ours.
#[inline(always)]
pub fn title_block() -> *mut u8 {
    let blocks: *const *mut u8;
    // SAFETY: the thread's TLS array, which has a slot for every index given out.
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) blocks,
            options(nostack, readonly, preserves_flags)
        );
        blocks
            .add(TLS_INDEX.load(Ordering::Relaxed) as usize)
            .read()
    }
}

const TLS_LOAD: usize = 9;

/// The redirected loads inside `start..end`: how far in, and the register.
pub fn tls_loads(start: usize, end: usize) -> impl Iterator<Item = (usize, u8)> {
    let loads = HOST.get().map_or(&[][..], |host| host.tls_loads);
    let first = loads.partition_point(|&(at, _)| (at as usize) < start);
    loads[first..]
        .iter()
        .map(|&(at, register)| (at as usize, register))
        .take_while(move |&(at, _)| at + TLS_LOAD <= end)
        .map(move |(at, register)| (at - start, register))
}

/// Puts the loads the runtime redirected back into `code`, a copy of the image from `start`.
pub fn tls_as_shipped(start: usize, code: &mut [u8]) {
    for (at, register) in tls_loads(start, start + code.len()) {
        let load = [
            0x65,
            0x48 | (register >> 3) << 2,
            0x8b,
            0x04 | (register & 7) << 3,
            0x25,
            0x58,
            0,
            0,
            0,
        ];
        code[at..at + TLS_LOAD].copy_from_slice(&load);
    }
}

/// The queue of a scene's things, which the engine changes move.
pub mod scene_pool {
    /// Its first entry, in the image at `base` or where it was moved.
    pub fn queue(base: usize) -> usize {
        strata_engine::scene_queue(base)
    }

    /// Puts the title's own bytes into `code`, a copy of the image from `start`,
    /// wherever the move changed them.
    pub fn as_shipped(start: usize, code: &mut [u8]) {
        strata_engine::scene_queue_as_shipped(start, code);
    }
}

/// Mirrors drawn as a second view: not by this runtime.
pub mod planar_mirror {
    pub fn is_active() -> bool {
        false
    }
}

/// Totals kept for a profiler: named and not counted.
macro_rules! total {
    ($name:expr, $value:expr) => {
        if false {
            let _ = &$value;
        }
    };
}
pub(crate) use total;
