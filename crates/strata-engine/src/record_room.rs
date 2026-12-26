//! Draw-record pool exhaustion TLS scratch fallback for Series 1.0.2.1. GPL-3.0-or-later.
//!
//! The title keeps a 48-byte record for each set of resources a draw names (`gpupool_record48_rebuild_q`), in a
//! pool expanded to 40,000 records by `poolfix.rs`. When even all 40,000 records are in use, the allocator
//! (`title+0x4f3fad0`) looks once more under a lock, returns null, and writes the 48-byte record there: an access
//! violation writing `+0x10` at `title+0x4f3fc13` on every thread that asks for a record at that moment.
//!
//! This module provides the thread-local 64-byte-aligned scratch fallback stub (`taken_stub`) that redirects a
//! null record returned past the lock into per-thread scratch memory and writes the index of the title's sentinel
//! "record for none" (created once at boot and never freed). Each worker thread writes into its own cache-line
//! scratch cell until the 48-byte write finishes; no scratch pointer ever enters the pool. The affected draw may
//! temporarily lack textures until the title rebuilds its record, instead of crashing the process.
//!
//! Pool resizing itself stays in `poolfix.rs`; this module only supplies the overflow fallback guard and helpers.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Retail 1.0.2.1 Scarlett title BLAKE3 digest.
pub const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Size of one draw-resource record in bytes.
pub const RECORD_BYTES: usize = 48;

/// Maximum record count safe with the title's 40,000-slot deferred-free ring.
pub const MAX_RECORDS: usize = 40_000;

/// RVA inside `gpupool_record48_rebuild_q` (`title+0x4f3fad0`) right after releasing the lock:
/// `mov [rsi], eax; mov rax, rdi`.
pub const TAKEN_RVA: usize = 0x4F3_FC06;

/// Expected bytes at [`TAKEN_RVA`]: `mov [rsi], eax; mov rax, rdi`.
pub const TAKEN_ENTRY: &[u8] = &[0x89, 0x06, 0x48, 0x89, 0xF8];

/// RVA of the `u32` index of the title's sentinel record for "none".
pub const NONE_RVA: usize = 0x6BA_7C30;

// The allocator releases its lock before the 48-byte write. Each worker needs its
// own destination until that write finishes. No scratch pointer enters the pool.
#[repr(align(64))]
struct Scratch {
    cell: UnsafeCell<[u8; 64]>,
}

thread_local! {
    static SCRATCH: Scratch = const { Scratch { cell: UnsafeCell::new([0; 64]) } };
}

/// Records asked for with none left in the pool.
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// Prevents installing the fallback stub more than once in the same process.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Number of times the draw-record pool allocator fell back to TLS scratch.
pub fn refused_count() -> u64 {
    REFUSED.load(Ordering::Relaxed)
}

/// Pointer to the calling thread's 64-byte-aligned fallback scratch record.
pub fn fallback_scratch_ptr() -> *mut u8 {
    SCRATCH.with(|scratch| scratch.cell.get().cast())
}

/// The pool is full: where to write the 48-byte record instead.
pub extern "system" fn full() -> *mut u8 {
    let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::log::warn!(
            count = n,
            "record pool: full; using TLS scratch (affected draws may temporarily lack textures)"
        );
    }
    fallback_scratch_ptr()
}

/// Replacement stub for [`TAKEN_RVA`]: keeps `rdi` and `eax` untouched when non-null; when `rdi` is null,
/// calls `full` to obtain the calling thread's scratch cell and loads the sentinel index from `*none`.
pub fn taken_stub(full: usize, none: usize) -> Vec<u8> {
    let mut stub = vec![0x48, 0x85, 0xFF, 0x75, 0]; // test rdi,rdi; jnz behind
    stub.extend([0x48, 0x83, 0xEC, 0x28, 0x48, 0xB8]); // sub rsp,28h; mov rax, full
    stub.extend((full as u64).to_le_bytes());
    stub.extend([
        0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0x48, 0x89, 0xC7, 0x48, 0xB9,
    ]); // call rax; add rsp,28h; mov rdi,rax; mov rcx, none
    stub.extend((none as u64).to_le_bytes());
    stub.extend([0x8B, 0x01]); // mov eax,[rcx]
    stub[4] = (stub.len() - 5) as u8;
    stub.extend([0x89, 0x06, 0x48, 0x89, 0xF8, 0xC3]); // mov [rsi],eax; mov rax,rdi; ret
    stub
}

/// Whether `STRATA_RECORD_POOL` keeps the draw-record pool guard enabled.
///
/// Mirrors `poolfix.rs`: `0` (or `off`/`false`/`no`) disables; unset or any other value enables.
pub fn fallback_enabled(value: Option<&str>) -> bool {
    let Some(text) = value.map(str::trim).filter(|text| !text.is_empty()) else {
        return true;
    };
    !matches!(
        text.to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "no"
    )
}

/// Installs the TLS scratch fallback stub at `base + TAKEN_RVA` for the verified retail 1.0.2.1 build.
///
/// Leaves pool resizing untouched (handled by `poolfix.rs`). Safe to call before title code runs; returns
/// `true` if the stub was installed, `false` if skipped (wrong build, disabled via `STRATA_RECORD_POOL=0`,
/// already installed, or byte check mismatch).
pub fn install_fallback(hash: &str, base: usize) -> bool {
    if !fallback_enabled(std::env::var("STRATA_RECORD_POOL").ok().as_deref()) {
        return false;
    }
    if hash != BUILD || base == 0 {
        return false;
    }
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return false;
    }
    let stub = taken_stub(full as *const () as usize, base + NONE_RVA);
    // SAFETY: two whole instructions of the exact retail 1.0.2.1 image, whose bytes are verified by
    // `crate::detour::call_stub`, entered by no branch except at the first; the stub preserves the live
    // contract (`rsi` index output, `rdi` / `rax` record pointer, 16-byte stack alignment), and no title
    // code runs yet.
    match unsafe { crate::detour::call_stub(base + TAKEN_RVA, TAKEN_ENTRY, &stub) } {
        Ok(()) => {
            crate::log::info!(
                "record pool: TLS scratch overflow fallback active at +{TAKEN_RVA:#x}"
            );
            true
        }
        Err(e) => {
            INSTALLED.store(false, Ordering::Release);
            crate::log::warn!("record pool: overflow fallback not installed ({e})");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static NONE: u32 = 77;
    type Allocator = extern "system" fn(&mut u32, *mut u8, u32) -> *mut u8;

    /// Run the stub as the title does: `rsi` points at the caller's index, `rdi` is the record or null,
    /// `eax` its index.
    fn with_stub(test: impl FnOnce(Allocator)) {
        use std::ffi::c_void;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(
                address: *const c_void,
                size: usize,
                kind: u32,
                protect: u32,
            ) -> *mut c_void;
            fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
        }
        let stub = taken_stub(full as *const () as usize, &raw const NONE as usize);
        assert_eq!(TAKEN_ENTRY, &stub[stub.len() - 6..stub.len() - 1]);
        // push rsi; push rdi; sub rsp,28h; mov rsi,rcx; mov rdi,rdx; mov eax,r8d; call behind; add rsp,28h;
        // pop rdi; pop rsi; ret. The call leaves the stack aligned as the title's own call does.
        let mut code = vec![
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0x48, 0x89, 0xD7, 0x44, 0x89,
            0xC0,
        ];
        code.extend([0xE8, 7, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3]);
        code.extend(&stub);
        // SAFETY: code of ours in a private RWX page, called with the signature it is written for.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, 0x3000, 0x40);
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len());
            test(std::mem::transmute::<*mut c_void, Allocator>(page));
            assert_ne!(VirtualFree(page, 0, 0x8000), 0); // MEM_RELEASE after all workers join
        }
    }

    #[test]
    fn a_full_pool_gives_the_record_for_none_and_memory_of_ours() {
        let before = refused_count();
        with_stub(|run| {
            let mut index = 0;
            let mut record = [0u8; RECORD_BYTES];
            assert_eq!(run(&mut index, record.as_mut_ptr(), 5), record.as_mut_ptr());
            assert_eq!(index, 5);
            assert_eq!(refused_count(), before);

            let fallback = run(&mut index, std::ptr::null_mut(), 0xDEAD);
            assert_eq!(fallback, fallback_scratch_ptr());
            assert_eq!(index, NONE);
            assert!(refused_count() > before);
        });
    }

    #[test]
    fn concurrent_full_pool_writes_have_distinct_scratch_records() {
        const WORKERS: usize = 8;
        assert_eq!(RECORD_BYTES, 48);
        assert_eq!(MAX_RECORDS, 40_000);
        assert_eq!(size_of::<Scratch>(), 64);
        let ready = std::sync::Barrier::new(WORKERS);
        with_stub(|run| {
            std::thread::scope(|scope| {
                let mut workers = Vec::new();
                for pattern in 1..=WORKERS as u8 {
                    let ready = &ready;
                    workers.push(scope.spawn(move || {
                        let mut index = 0;
                        let ptr = run(&mut index, std::ptr::null_mut(), 0xDEAD);
                        ready.wait(); // Keep every TLS allocation live before comparing addresses.
                        assert_eq!(index, NONE);
                        assert_eq!(ptr, fallback_scratch_ptr());
                        assert_eq!(ptr.addr() % 64, 0);
                        // SAFETY: checked against this worker's own 64-byte cell above.
                        unsafe {
                            ptr.write_bytes(pattern, RECORD_BYTES);
                            assert_eq!(
                                ptr.cast::<[u8; RECORD_BYTES]>().read(),
                                [pattern; RECORD_BYTES]
                            );
                        }
                        ptr.addr()
                    }));
                }
                let addresses: std::collections::HashSet<_> =
                    workers.into_iter().map(|w| w.join().unwrap()).collect();
                assert_eq!(addresses.len(), WORKERS);
            });
        });
    }

    #[test]
    fn fallback_switch_respects_zero_and_defaults_on() {
        assert!(fallback_enabled(None));
        assert!(fallback_enabled(Some(" ")));
        assert!(fallback_enabled(Some("40000")));
        assert!(fallback_enabled(Some("1")));
        assert!(fallback_enabled(Some("auto")));
        assert!(!fallback_enabled(Some("0")));
        assert!(!fallback_enabled(Some(" off ")));
        assert!(!fallback_enabled(Some("false")));
        assert!(!fallback_enabled(Some("NO")));
    }

    #[test]
    fn unknown_build_or_null_base_never_installs() {
        assert!(!install_fallback("0000", 0x1000));
        assert!(!install_fallback(BUILD, 0));
    }
}
