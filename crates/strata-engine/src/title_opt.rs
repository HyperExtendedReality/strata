//! Direct guest engine CPU micro-architectural optimizations.
//!
//! GPL-3.0-or-later.
//!
//! Every lever here patches the retail Scarlett title image (`TITLE_IMAGE_BLAKE3`)
//! and does nothing on any other build. Each one compares the exact bytes it
//! replaces (prologues, whole instruction spans, full function bodies) before
//! writing a single byte, and leaves the code as it was on any mismatch.
//!
//! The **four proven bit-exact levers default ON** (`1`, each with
//! an independent `=0` opt-out); the remaining levers stay **default OFF** (`0`),
//! including **`STRATA_FAST_TANF`** (not bit-exact):
//!
//! - `STRATA_PSO_CACHE=0|1` (default `1`): per-thread 2-way 128-set (256-entry) L1
//!   cache over `0xb5a5d0` (`gfxPsoCache::Lookup`) paired with teardown generation
//!   tracking on `0x2482c70`, keyed on the exact 64-bit content hashes with
//!   proven Scarlett state-table slot bounds (`blend < 512`, `ds < 270`,
//!   `rs < 78`). `STRATA_PSO_CACHE_VERIFY=1` (default `0`) additionally calls the
//!   original on every hit and counts/logs parity mismatches (diagnostic; slower).
//! - `STRATA_CAS_TO_LOCK_ADD=0|1` (default `1`, alias `STRATA_RAGE_REFCOUNT_PATCH`):
//!   exact byte-verified 44-site `[gfxContext + 0x12198]` CAS-loop replacement (`12`
//!   direct `LOCK ADD` on locally dead-output RVAs + `31` result-and-flag-
//!   preserving `LOCK XADD` sequences + `1` `LOCK XADD` without trailing `cmp`
//!   at `0x325b229`, where `0x325b257` overwrites flags before any use).
//!   All-or-nothing: an interior-branch/unwind proof over the whole image and a
//!   byte check of all 44 spans run before the first write.
//! - `STRATA_FAST_SCAN_4DA9EC0=0|1` (default `1`): AVX2 128-byte `vptest` sparse
//!   scan replacing `0x4da9ec0`'s two qword loops (same callback order, same zeroing).
//! - `STRATA_DIV4_PATCH=0|1` (default `1`): `0x4d9f2f8` `div rcx` (constant divisor
//!   4, proven from the helper and table) -> `shr eax, 2`.
//! - `STRATA_RT_COLLECTOR_PREFETCH=1` (default `0`): four-record lookahead prefetch
//!   in the RT scene collector's current 24-byte record segment (`rt_collector.rs`).
//! - `STRATA_FAST_SCAN_4D9D9F0=1` (default `0`): native priority-ordered queue scan
//!   for the scheduler at `0x4d9d9f0` (`priority_scan.rs`).
//! - `STRATA_FAST_TANF=1` (default `0`, **keep off**): IAT redirect of `tanf` to a
//!   Padé [7/6] rational (<= 1 ULP vs. the CRT in tests). Not bit-exact.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

mod priority_scan {
    //! Native priority scan for the retail scheduler at `0x4d9d9f0`
    //! (`STRATA_FAST_SCAN_4D9D9F0=1`, default off).
    //!
    //! In-order scan;
    //! GPL-3.0-or-later.

    use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering};

    pub(super) const SCAN_RVA: usize = 0x04d9_d9f0;
    pub(super) const CODE_LEN: usize = 0xb1;
    const CODE_HASH: &str = "5fd5946abf7dbcfac8fa8852f32a30c7d95d1f8e935c24c7063a1118203da160";
    const ENTRY_LEN: usize = 16;
    const RING_SIZE: usize = 2048;
    const QUEUE_SIZE: usize = 8 + RING_SIZE * (size_of::<u32>() + size_of::<u64>());
    const VALUE_OFFSET: usize = 8 + RING_SIZE * size_of::<u32>();

    /// The signed top priority and the queue array come from the verified guest
    /// scheduler. Each queue owns two cursors, one sequence and one value per
    /// slot. The producer publishes the value before the sequence; the winner
    /// of the read-cursor CAS returns the value before releasing the slot.
    unsafe extern "win64" fn scan(scheduler: *mut u8) -> u64 {
        // SAFETY: the guest passes an aligned scheduler with queues through top.
        // The array stays live for the duration of the call. All concurrently
        // accessed queue words are naturally aligned and use matching x64 widths.
        unsafe {
            let top = AtomicI32::from_ptr(scheduler.add(0x18).cast()).load(Ordering::Relaxed);
            if top < 0 {
                return 0;
            }
            let queues = AtomicPtr::<u8>::from_ptr(scheduler.add(8).cast());
            for priority in (0..=top as usize).rev() {
                let offset = priority * QUEUE_SIZE;
                let queue = queues.load(Ordering::Relaxed).add(offset);
                let write = AtomicU32::from_ptr(queue.cast());
                let read = AtomicU32::from_ptr(queue.add(4).cast());
                if write.load(Ordering::Acquire) == read.load(Ordering::Relaxed) {
                    continue;
                }

                // The retail entry reloads the array pointer before dequeueing.
                let queue = queues.load(Ordering::Relaxed).add(offset);
                let read = AtomicU32::from_ptr(queue.add(4).cast());
                let mut cursor = read.load(Ordering::Relaxed);
                loop {
                    let index = cursor as usize & (RING_SIZE - 1);
                    let slot = AtomicU32::from_ptr(queue.add(8 + index * size_of::<u32>()).cast());
                    let sequence = slot.load(Ordering::Acquire);
                    let next = cursor.wrapping_add(1);
                    if sequence == next {
                        match read.compare_exchange(
                            cursor,
                            next,
                            Ordering::SeqCst,
                            Ordering::Relaxed,
                        ) {
                            Ok(_) => {
                                let value = AtomicU64::from_ptr(
                                    queue.add(VALUE_OFFSET + index * size_of::<u64>()).cast(),
                                )
                                .load(Ordering::Relaxed);
                                slot.store(
                                    cursor.wrapping_add(RING_SIZE as u32),
                                    Ordering::Release,
                                );
                                if value != 0 {
                                    return value;
                                }
                                break;
                            }
                            Err(_) => {
                                #[cfg(test)]
                                CAS_RETRIES.fetch_add(1, Ordering::Relaxed);
                                // Other consumers can advance again during PAUSE.
                                // Refresh before touching another slot or retrying CAS.
                                std::hint::spin_loop();
                                cursor = read.load(Ordering::Relaxed);
                            }
                        }
                    } else if (sequence.wrapping_sub(next) as i32) < 0 {
                        break;
                    } else {
                        #[cfg(test)]
                        AHEAD_RETRIES.fetch_add(1, Ordering::Relaxed);
                        std::hint::spin_loop();
                        cursor = read.load(Ordering::Relaxed);
                    }
                }
            }
        }
        0
    }

    #[cfg(test)]
    static CAS_RETRIES: AtomicU64 = AtomicU64::new(0);
    #[cfg(test)]
    static AHEAD_RETRIES: AtomicU64 = AtomicU64::new(0);

    pub(super) fn code_matches(code: &[u8]) -> bool {
        code.len() == CODE_LEN && blake3::hash(code).to_hex().as_str() == CODE_HASH
    }

    pub(super) fn install(base: usize, info: &crate::image::ImageInfo) {
        let end = SCAN_RVA + CODE_LEN;
        let mapped_code = end <= info.size_of_image as usize
            && info.sections.iter().any(|s| {
                let start = s.rva as usize;
                s.characteristics & 0x2000_0000 != 0
                    && start <= SCAN_RVA
                    && end - start <= (s.virtual_size.min(s.file_size) as usize)
            });
        if !mapped_code {
            crate::log::warn!("priority scan skipped: missing executable image range");
            return;
        }
        // SAFETY: the caller verified the retail file hash and owns the mapped
        // image before any title threads start. The range is in executable code.
        let target = base + SCAN_RVA;
        // The whole 0xb1-byte scan and its helpers are compared by hash before
        // the 16-byte entry is replaced.
        let code = unsafe { std::slice::from_raw_parts(target as *const u8, CODE_LEN) };
        if !code_matches(code) {
            crate::log::warn!("priority scan skipped: scan or helper bytes differ");
            return;
        }
        let original: [u8; ENTRY_LEN] = code[..ENTRY_LEN].try_into().unwrap();
        // SAFETY: the verified image is not running yet.
        match unsafe { replace(target, &original) } {
            Ok(()) => {
                crate::log::info!("native priority scan installed (STRATA_FAST_SCAN_4D9D9F0=1)")
            }
            Err(err) => crate::log::warn!("priority scan skipped: {err}"),
        }
    }

    /// Redirects a verified retail entry before it starts executing.
    unsafe fn replace(
        target: usize,
        original: &[u8; ENTRY_LEN],
    ) -> Result<(), crate::detour::DetourError> {
        // jmp [rip+0], the native Win64 entry address, and two padding bytes.
        // The displaced range consists of complete instructions and is never run.
        let mut jump = [0x90; ENTRY_LEN];
        jump[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
        jump[6..14].copy_from_slice(&(scan as *const () as u64).to_le_bytes());
        unsafe { crate::detour::patch(target, original, &jump) }
    }

    #[cfg(test)]
    mod tests {
        use super::super::win32::{
            FlushInstructionCache, GetCurrentProcess, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
        };
        use super::*;
        use std::{ffi::c_void, ptr::null};

        type Scan = unsafe extern "win64" fn(*mut u8) -> u64;

        struct RetailCode(*mut c_void);

        impl RetailCode {
            fn new(code: &[u8]) -> Self {
                // SAFETY: private page; the scan and both of its relative call
                // targets are copied together and I-cache is synced before use.
                unsafe {
                    let page =
                        VirtualAlloc(null(), code.len(), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                    assert!(!page.is_null());
                    let page = Self(page);
                    std::ptr::copy_nonoverlapping(code.as_ptr(), page.0.cast(), code.len());
                    let mut old = 0;
                    assert_ne!(
                        VirtualProtect(page.0, code.len(), PAGE_EXECUTE_READ, &mut old),
                        0
                    );
                    assert_ne!(
                        FlushInstructionCache(GetCurrentProcess(), page.0, code.len()),
                        0
                    );
                    page
                }
            }

            fn scan(&self) -> Scan {
                // SAFETY: this page starts with verified Win64 code for this ABI.
                unsafe { std::mem::transmute(self.0) }
            }
        }

        impl Drop for RetailCode {
            fn drop(&mut self) {
                // SAFETY: the private allocation has no outstanding callers.
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
            }
        }

        #[repr(C)]
        struct Scheduler {
            unused: u64,
            queues: *mut u64,
            unused2: u64,
            top: i32,
        }

        #[test]
        #[ignore = "requires STRATA_PRIORITY_SCAN_TEST_IMAGE pointing at the retail image"]
        fn priority_scan_matches_retail() {
            let path =
                std::env::var_os("STRATA_PRIORITY_SCAN_TEST_IMAGE").expect("retail image path");
            let image = std::fs::read(path).expect("read retail image");
            assert_eq!(
                blake3::hash(&image).to_hex().as_str(),
                super::super::TITLE_IMAGE_BLAKE3
            );
            let info = crate::image::ImageInfo::parse(&image).unwrap();
            let section = info
                .sections
                .iter()
                .find(|s| {
                    s.rva as usize <= SCAN_RVA
                        && SCAN_RVA + CODE_LEN <= (s.rva + s.file_size) as usize
                })
                .unwrap();
            let at = section.file_offset as usize + SCAN_RVA - section.rva as usize;
            let code = &image[at..at + CODE_LEN];
            assert!(code_matches(code));
            let mut bad = code.to_vec();
            bad[0x60] ^= 1;
            assert!(!code_matches(&bad));
            let retail = RetailCode::new(code);
            let patched = RetailCode::new(code);
            // SAFETY: the copied entry has been verified and is not executing.
            unsafe { replace(patched.0 as usize, code[..ENTRY_LEN].try_into().unwrap()).unwrap() };

            const QUEUES: usize = 16;
            let mut want = vec![0u64; QUEUES * QUEUE_SIZE / 8];
            let mut got = want.clone();
            let mut seed = 0x4d9d_9f00_3261_fd0u64;
            let mut random = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            const CASES: usize = 12_000;
            let mut consumed = 0;
            let mut empty = 0;
            for case in 0..CASES {
                want.fill(0);
                let top = (random() % (QUEUES as u64 + 4)) as i32 - 4;
                for (priority, queue) in want.chunks_exact_mut(QUEUE_SIZE / 8).enumerate() {
                    let cursor = match (case + priority) % 7 {
                        0 => u32::MAX,
                        1 => i32::MAX as u32,
                        2 => i32::MIN as u32,
                        3 => RING_SIZE as u32 - 1,
                        _ => random() as u32,
                    };
                    let mode = random() % 5;
                    let written = cursor.wrapping_add(match mode {
                        0 => 0,
                        2 => 2,
                        _ => 1,
                    });
                    queue[0] = u64::from(written) | (u64::from(cursor) << 32);
                    let sequence = if mode == 1 {
                        cursor.wrapping_sub(11)
                    } else {
                        cursor.wrapping_add(1)
                    };
                    publish_fixture(
                        queue,
                        cursor,
                        sequence,
                        if mode == 2 { 0 } else { random() },
                    );
                    if mode == 2 {
                        // A second ready entry must stay queued when the first
                        // is zero and the scan descends to the lower priority.
                        publish_fixture(queue, cursor.wrapping_add(1), written, random() | 1);
                    }
                }
                got.copy_from_slice(&want);
                let mut want_arg = Scheduler {
                    unused: 0,
                    queues: want.as_mut_ptr(),
                    unused2: 0,
                    top,
                };
                let mut got_arg = Scheduler {
                    queues: got.as_mut_ptr(),
                    ..want_arg
                };
                // SAFETY: both arguments point to independent, aligned scheduler
                // fixtures with valid cursor and slot storage at every priority.
                let (expected, actual) = unsafe {
                    (
                        retail.scan()((&raw mut want_arg).cast()),
                        patched.scan()((&raw mut got_arg).cast()),
                    )
                };
                assert_eq!(actual, expected, "return value at case {case}");
                assert!(want == got, "queue mutation at case {case}");
                consumed += usize::from(actual != 0);
                empty += usize::from(actual == 0);
            }
            assert!(consumed > 1000 && empty > 1000);
            let retail_state = concurrent_ring(retail.scan());
            let native_state = concurrent_ring(patched.scan());
            assert!(
                retail_state == native_state,
                "final ring state differs under contention"
            );
            let cas_retries = CAS_RETRIES.load(Ordering::Relaxed);
            let ahead_retries = AHEAD_RETRIES.load(Ordering::Relaxed);
            assert!(
                cas_retries > 0 && ahead_retries > 0,
                "queue retry paths were not exercised"
            );
            println!(
                "concurrent retail/native cases: 65536 queue entries per arm, CAS retries={cas_retries}, ahead retries={ahead_retries}, mismatches=0"
            );
            println!(
                "priority_scan retail parity cases={CASES} consumed={consumed} empty={empty} mismatches=0"
            );
        }

        fn publish_fixture(queue: &mut [u64], cursor: u32, sequence: u32, value: u64) {
            let i = cursor as usize & (RING_SIZE - 1);
            queue[1 + i / 2] |= u64::from(sequence) << ((i % 2) * 32);
            queue[VALUE_OFFSET / 8 + i] = value;
        }

        #[test]
        fn native_scan_drains_wrapped_ring_once_per_item() {
            let ring = concurrent_ring(scan);
            let end = (u32::MAX - 617).wrapping_add(65_536);
            assert_eq!(ring[0], u64::from(end) | (u64::from(end) << 32));
        }

        fn concurrent_ring(scan: Scan) -> Vec<u64> {
            use std::sync::Barrier;
            use std::time::{Duration, Instant};

            const ITEMS: u64 = 65_536;
            const FIRST: u32 = u32::MAX - 617;
            let mut buffer = vec![0u64; QUEUE_SIZE / 8];
            buffer[0] = u64::from(FIRST) | (u64::from(FIRST) << 32);
            for n in 0..RING_SIZE {
                let cursor = FIRST.wrapping_add(n as u32);
                publish_fixture(&mut buffer, cursor, cursor, 0);
            }
            let base = buffer.as_mut_ptr() as usize;
            let left = AtomicU64::new(ITEMS);
            let consumed = (0..ITEMS).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
            let deadline = Instant::now() + Duration::from_secs(20);
            let start = Barrier::new(5);
            std::thread::scope(|scope| {
                for _ in 0..4 {
                    let (start, consumed, left) = (&start, &consumed, &left);
                    scope.spawn(move || {
                        let mut scheduler = Scheduler {
                            unused: 0,
                            queues: base as *mut u64,
                            unused2: 0,
                            top: 0,
                        };
                        start.wait();
                        while left.load(Ordering::Acquire) > 0 {
                            assert!(Instant::now() < deadline, "ring did not drain");
                            // SAFETY: the producer and consumers use the guest's
                            // atomic slot protocol and the allocation stays live.
                            let value = unsafe { scan((&raw mut scheduler).cast()) };
                            if value != 0 {
                                consumed[(value - 1) as usize].fetch_add(1, Ordering::Relaxed);
                                left.fetch_sub(1, Ordering::Release);
                            }
                        }
                    });
                }
                start.wait();
                let queue = base as *mut u8;
                // SAFETY: the producer owns the write counter and each slot's
                // value until it publishes the sequence. Consumers release the
                // slot before the producer uses it again.
                unsafe {
                    let write = AtomicU32::from_ptr(queue.cast());
                    for n in 0..ITEMS {
                        let cursor = FIRST.wrapping_add(n as u32);
                        let index = cursor as usize & (RING_SIZE - 1);
                        let seq =
                            AtomicU32::from_ptr(queue.add(8 + index * size_of::<u32>()).cast());
                        while seq.load(Ordering::Acquire) != cursor {
                            assert!(Instant::now() < deadline, "ring did not free a slot");
                            std::hint::spin_loop();
                        }
                        write.store(cursor.wrapping_add(1), Ordering::Relaxed);
                        if n % 32 == 0 {
                            std::thread::yield_now();
                        }
                        AtomicU64::from_ptr(
                            queue.add(VALUE_OFFSET + index * size_of::<u64>()).cast(),
                        )
                        .store(n + 1, Ordering::Relaxed);
                        seq.store(cursor.wrapping_add(1), Ordering::Release);
                    }
                }
            });
            assert!(consumed.iter().all(|n| n.load(Ordering::Relaxed) == 1));
            buffer
        }
    }
}

mod rt_collector {
    //! Bounded cache-line lookahead for Scarlett's serial RT scene collector
    //! (`STRATA_RT_COLLECTOR_PREFETCH=1`, default off).
    //!
    //! Lookahead;
    //! GPL-3.0-or-later.

    use super::verify_image_spans;

    const SELECT_RVA: usize = 0x0326_26dd;
    const INDEX_RVA: usize = 0x0326_26fb;
    const SITE: usize = 0x0326_2703;
    const INDEX_LOAD: [u8; 8] = [
        0x4c, 0x8d, 0x34, 0x52, // lea r14, [rdx + rdx*2]
        0x4a, 0x8b, 0x0c, 0xf7, // mov rcx, [rdi + r14*8]
    ];
    const LOOKAHEAD: usize = 4;
    const RECORD_BYTES: usize = 24;

    // Fingerprint the count initialization, segment selection and loop back edge.
    // These are also protected by the retail title hash at install.
    const COUNTS: [u8; 16] = [
        0x8b, 0xae, 0xac, 0, 0, 0, // mov ebp, [rsi + 0xac]
        0x44, 0x8b, 0xbe, 0x9c, 0, 0, 0, // mov r15d, [rsi + 0x9c]
        0x41, 0x01, 0xef, // add r15d, ebp
    ];
    const SELECT: [u8; 30] = [
        0x31, 0xc0, 0x41, 0x39, 0xed, 0x89, 0xe9, 0x44, 0x89, 0xea, 0x0f, 0x92, 0xc0, 0x41, 0x0f,
        0x42, 0xca, 0xc1, 0xe0, 0x04, 0x29, 0xca, 0x48, 0x8b, 0xbc, 0x06, 0xa0, 0, 0, 0,
    ];
    const ADVANCE: [u8; 12] = [
        0x41, 0xff, 0xc5, // inc r13d
        0x45, 0x39, 0xfd, // cmp r13d, r15d
        0x0f, 0x85, 0xd6, 0xfd, 0xff, 0xff, // jne 0x32626dd
    ];
    const ORIGINAL: [u8; 11] = [
        0x48, 0x89, 0x8c, 0x24, 0xa0, 0, 0, 0, // mov [rsp + 0xa0], rcx
        0x48, 0x85, 0xc9, // test rcx, rcx
    ];

    // At SITE, RDI is the current segment's array, EDX its local index,
    // EBP the first segment's count and R15D the combined count. EAX is 0
    // for segment two or 16 for segment one.
    //
    // Keep the original record lookup at INDEX_RVA, including its fault site.
    // Replay the stack store first. CALL reserves eight bytes for its return,
    // so the original [RSP + 0xa0] destination is [RSP + 0xa8] in this stub.
    // Use the actual local index EDX for the bounds check. RCX is restored
    // from the just-written stack slot before the original TEST. The hint
    // dereferences no record or entity pointer.
    //
    // The copied stub has only internal, relative branches.
    core::arch::global_asm!(
        r"
    .text
    .globl strata_rt_collector_prefetch_begin
    .globl strata_rt_collector_prefetch_end
strata_rt_collector_prefetch_begin:
    mov [rsp + 0xa8], rcx
    mov ecx, r15d
    sub ecx, ebp
    test eax, eax
    cmovne ecx, ebp
    sub ecx, edx
    jbe 2f
    cmp ecx, {lookahead}
    jbe 2f
    prefetcht0 [rdi + r14*8 + {lookahead_bytes}]
2:
    mov rcx, [rsp + 0xa8]
    test rcx, rcx
    ret
strata_rt_collector_prefetch_end:
    ",
        lookahead = const LOOKAHEAD,
        lookahead_bytes = const LOOKAHEAD * RECORD_BYTES,
    );

    unsafe extern "C" {
        static strata_rt_collector_prefetch_begin: u8;
        static strata_rt_collector_prefetch_end: u8;
    }

    fn stub() -> &'static [u8] {
        let begin = &raw const strata_rt_collector_prefetch_begin;
        let end = &raw const strata_rt_collector_prefetch_end;
        // SAFETY: both symbols delimit the single immutable assembly routine above.
        unsafe { std::slice::from_raw_parts(begin, end.addr() - begin.addr()) }
    }

    pub(super) fn verify_loop(base: usize, info: &crate::image::ImageInfo) -> Result<(), String> {
        let guards: [(usize, &[u8]); 5] = [
            (0x0326_25eb, &COUNTS),
            (SELECT_RVA, &SELECT),
            (INDEX_RVA, &INDEX_LOAD),
            (SITE, &ORIGINAL),
            (0x0326_28fb, &ADVANCE),
        ];
        for (rva, expected) in guards {
            if !info.sections.iter().any(|section| {
                section.characteristics & 0x2000_0000 != 0
                    && rva >= section.rva as usize
                    && rva + expected.len() <= section.rva as usize + section.virtual_size as usize
            }) {
                return Err(format!("guard at {rva:#x} outside executable image"));
            }
            // SAFETY: checked executable section of the matching mapped image.
            let actual =
                unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
            if actual != expected {
                return Err(format!("loop bytes changed at {rva:#x}"));
            }
        }

        let mut spans = [(SELECT_RVA as u64, (SITE + ORIGINAL.len()) as u64, None)];
        verify_image_spans(base, info, &mut spans)
    }

    pub(super) fn install(base: usize, info: &crate::image::ImageInfo) {
        if let Err(e) = verify_loop(base, info) {
            crate::log::warn!("RT collector prefetch skipped: {e}");
            return;
        }
        // SAFETY: the caller verified the retail title hash, and the displaced
        // instructions are checked again by call_stub before the title runs.
        match unsafe { crate::detour::call_stub(base + SITE, &ORIGINAL, stub()) } {
            Ok(()) => crate::log::info!(
                lookahead = LOOKAHEAD,
                "RT collector prefetch installed (STRATA_RT_COLLECTOR_PREFETCH=1)"
            ),
            Err(e) => crate::log::warn!("RT collector prefetch skipped: {e}"),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::super::win32::{
            FlushInstructionCache, GetCurrentProcess, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
        };
        use super::super::x86;
        use super::*;
        use std::ffi::c_void;

        /// `(offset, instruction)` of every instruction of `code`.
        fn decode_all(code: &[u8]) -> Vec<(usize, x86::Insn)> {
            let mut out = Vec::new();
            let mut pos = 0;
            while pos < code.len() {
                let ins = x86::decode(&code[pos..], pos as u64).expect("valid instruction");
                out.push((pos, ins));
                pos += ins.len;
            }
            out
        }

        /// `prefetcht0 m8` (`0F 18 /1`).
        fn is_prefetcht0(code: &[u8], (at, ins): &(usize, x86::Insn)) -> bool {
            ins.map == 1 && ins.opcode == 0x18 && (ins.modrm(&code[*at..]).unwrap() >> 3) & 7 == 1
        }

        #[repr(C)]
        struct Inputs {
            records: *const [u64; 3],
            index: u32,
            global: u32,
            first: u32,
            total: u32,
            selector: u32,
            vector: [u8; 32],
            poison: u64,
        }

        #[derive(Default, Debug, PartialEq, Eq)]
        #[repr(C)]
        struct Outputs {
            entity: u64,
            scaled_index: u64,
            stored: u64,
            left: u64,
            right: u64,
            flags: u64,
            selector: u32,
            local_index: u32,
            hint: usize,
            vector0: [u8; 32],
            vector6: [u8; 32],
        }

        core::arch::global_asm!(
            r"
        .text
        .globl strata_rt_collector_run_excerpt
        .seh_proc strata_rt_collector_run_excerpt
strata_rt_collector_run_excerpt:
        push rbp
        .seh_pushreg rbp
        push rdi
        .seh_pushreg rdi
        push r13
        .seh_pushreg r13
        push r14
        .seh_pushreg r14
        push r15
        .seh_pushreg r15
        sub rsp, 0xc0
        .seh_stackalloc 0xc0
        vmovaps [rsp + 0xb0], xmm6
        .seh_savexmm xmm6, 0xb0
        .seh_endprologue
        mov r10, rcx
        mov r11, r8
        mov rdi, [rdx + {records}]
        mov r13d, [rdx + {global}]
        mov ebp, [rdx + {first}]
        mov r15d, [rdx + {total}]
        mov eax, [rdx + {selector}]
        vmovups ymm0, [rdx + {vector}]
        vpxor ymm6, ymm0, ymm0
        vpcmpeqd ymm6, ymm6, ymm6
        vpxor ymm6, ymm6, ymm0
        mov r8, [rdx + {poison}]
        mov [rsp + 0x90], r8
        mov [rsp + 0x98], r8
        mov [rsp + 0xa0], r8
        mov edx, [rdx + {index}]
        mov r8d, 0
        call r10
        pushfq
        pop r10
        mov [r11 + {entity}], rcx
        mov [r11 + {scaled}], r14
        mov rcx, [rsp + 0x98]
        mov [r11 + {stored}], rcx
        mov rcx, [rsp + 0x90]
        mov [r11 + {left}], rcx
        mov rcx, [rsp + 0xa0]
        mov [r11 + {right}], rcx
        mov [r11 + {flags}], r10
        mov [r11 + {selector_out}], eax
        mov [r11 + {index_out}], edx
        mov [r11 + {hint}], r8
        vmovups [r11 + {vector0}], ymm0
        vmovups [r11 + {vector6}], ymm6
        vmovaps xmm6, [rsp + 0xb0]
        vzeroupper
        add rsp, 0xc0
        pop r15
        pop r14
        pop r13
        pop rdi
        pop rbp
        ret
        .seh_endproc
        ",
            records = const std::mem::offset_of!(Inputs, records),
            index = const std::mem::offset_of!(Inputs, index),
            global = const std::mem::offset_of!(Inputs, global),
            first = const std::mem::offset_of!(Inputs, first),
            total = const std::mem::offset_of!(Inputs, total),
            selector = const std::mem::offset_of!(Inputs, selector),
            vector = const std::mem::offset_of!(Inputs, vector),
            poison = const std::mem::offset_of!(Inputs, poison),
            entity = const std::mem::offset_of!(Outputs, entity),
            scaled = const std::mem::offset_of!(Outputs, scaled_index),
            stored = const std::mem::offset_of!(Outputs, stored),
            left = const std::mem::offset_of!(Outputs, left),
            right = const std::mem::offset_of!(Outputs, right),
            flags = const std::mem::offset_of!(Outputs, flags),
            selector_out = const std::mem::offset_of!(Outputs, selector),
            index_out = const std::mem::offset_of!(Outputs, local_index),
            hint = const std::mem::offset_of!(Outputs, hint),
            vector0 = const std::mem::offset_of!(Outputs, vector0),
            vector6 = const std::mem::offset_of!(Outputs, vector6),
        );

        unsafe extern "system" {
            fn strata_rt_collector_run_excerpt(
                entry: *const c_void,
                input: &Inputs,
                output: &mut Outputs,
            );
        }

        struct Excerpt(*mut c_void);

        impl Excerpt {
            fn new(replacement: Option<&[u8]>) -> Self {
                let code: Vec<u8> = INDEX_LOAD
                    .into_iter()
                    .chain(ORIGINAL)
                    .chain([0xc3])
                    .collect();
                // SAFETY: private allocation for the short, complete excerpt.
                unsafe {
                    let page = VirtualAlloc(
                        std::ptr::null(),
                        4096,
                        MEM_COMMIT | MEM_RESERVE,
                        PAGE_READWRITE,
                    );
                    assert!(!page.is_null());
                    let excerpt = Self(page);
                    std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len());
                    let mut previous = 0;
                    assert_ne!(
                        VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &mut previous),
                        0
                    );
                    assert_ne!(
                        FlushInstructionCache(GetCurrentProcess(), page, code.len()),
                        0
                    );
                    if let Some(replacement) = replacement {
                        crate::detour::call_stub(
                            page as usize + INDEX_LOAD.len(),
                            &ORIGINAL,
                            replacement,
                        )
                        .unwrap();
                    }
                    excerpt
                }
            }

            fn run(&self, input: &Inputs) -> Outputs {
                let mut output = Outputs::default();
                // SAFETY: running the copied excerpt on the AVX2-capable test
                // thread with valid records and a Win64 scratch frame.
                unsafe { strata_rt_collector_run_excerpt(self.0, input, &mut output) };
                output.flags &= 0x8c5; // defined TEST flags: OF, SF, ZF, PF, CF
                output
            }
        }

        impl Drop for Excerpt {
            fn drop(&mut self) {
                // SAFETY: this allocation is exclusive and no call is in flight.
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
            }
        }

        #[test]
        fn rt_collector_prefetch_preserves_win64_record_walk() {
            if !std::is_x86_feature_detected!("avx2") {
                return;
            }
            let originals = Excerpt::new(None);
            let candidate = Excerpt::new(Some(stub()));
            let mut rng = 0x4c41_5250_5343_454eu64;
            for first in 0..=24 {
                for second in 0..=24 {
                    let total = first + second;
                    let records: Vec<[u64; 3]> = (0..total)
                        .map(|i| {
                            rng = rng.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                            let entity = if rng & 15 == 0 { 0 } else { rng };
                            [entity, rng.rotate_left(17), u64::from(i)]
                        })
                        .collect();
                    let mut old_order = Vec::new();
                    let mut new_order = Vec::new();
                    for i in 0..total {
                        let in_first = i < first;
                        let (records_ptr, index) = if in_first {
                            (records.as_ptr(), i)
                        } else {
                            (records[first as usize..].as_ptr(), i - first)
                        };
                        let input = Inputs {
                            records: records_ptr,
                            index,
                            global: i,
                            first,
                            total,
                            selector: u32::from(in_first) << 4,
                            vector: std::array::from_fn(|lane| {
                                (rng.rotate_left(lane as u32) >> 56) as u8
                            }),
                            poison: !records[i as usize][0],
                        };
                        let old = originals.run(&input);
                        let new = candidate.run(&input);
                        assert_eq!(old, new, "first={first}, second={second}, index={i}");
                        assert_eq!(new.entity, records[i as usize][0]);
                        assert_eq!(new.stored, new.entity);
                        assert_eq!((new.left, new.right), (input.poison, input.poison));
                        assert_eq!(new.scaled_index, 3 * u64::from(index));
                        assert_eq!(new.vector0, input.vector);
                        assert_eq!(new.vector6, input.vector.map(|value| !value));
                        assert_eq!(new.flags & 0x40 != 0, new.entity == 0);
                        // The real collector exits on a null record. Keep that
                        // sentinel and order when recording the differential trace.
                        old_order.push((i, old.stored));
                        new_order.push((i, new.stored));
                        if old.entity == 0 {
                            break;
                        }
                    }
                    assert_eq!(old_order, new_order);
                }
            }
        }

        #[test]
        fn rt_collector_prefetch_executes_only_an_in_bounds_hint() {
            if !std::is_x86_feature_detected!("avx2") {
                return;
            }

            // Make the cache hint observable in a test copy of the assembled
            // stub. LEA uses the same effective address, with a trailing NOP
            // to leave both branch displacements exactly as assembled.
            let mut instrumented = stub().to_vec();
            let (at, hint) = decode_all(&instrumented)
                .into_iter()
                .find(|i| is_prefetcht0(&instrumented, i))
                .unwrap();
            assert_eq!(hint.len, 6, "REX + prefetcht0 [rdi + r14*8 + disp8]");
            instrumented[at..at + 6].copy_from_slice(&[
                0x4e,
                0x8d,
                0x44,
                0xf7,
                (LOOKAHEAD * RECORD_BYTES) as u8,
                0x90,
            ]);
            let observe = Excerpt::new(Some(&instrumented));
            let records = [[1u64, 2, 3]; 24];
            for first_count in 0..=24 {
                for second_count in 0..=24 {
                    for first_segment in [false, true] {
                        let len = if first_segment {
                            first_count
                        } else {
                            second_count
                        };
                        for index in 0..24 {
                            let result = observe.run(&Inputs {
                                records: records.as_ptr(),
                                index,
                                global: if first_segment {
                                    index
                                } else {
                                    first_count + index
                                },
                                first: first_count,
                                total: first_count + second_count,
                                selector: u32::from(first_segment) << 4,
                                vector: [0; 32],
                                poison: !1u64,
                            });
                            let ahead = index as usize + LOOKAHEAD;
                            let expected = records
                                .get(ahead)
                                .filter(|_| ahead < len as usize)
                                .map_or(0, |record| std::ptr::from_ref(record).addr());
                            assert_eq!(
                                result.hint, expected,
                                "first={first_segment}, len={len}, index={index}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        #[ignore = "requires the original image via STRATA_RT_COLLECTOR_TEST_IMAGE"]
        fn rt_collector_prefetch_checks_the_original_image() {
            let path =
                std::env::var_os("STRATA_RT_COLLECTOR_TEST_IMAGE").expect("original image path");
            let raw = std::fs::read(path).expect("read original image");
            assert_eq!(
                blake3::hash(&raw).to_hex().as_str(),
                super::super::TITLE_IMAGE_BLAKE3
            );
            let info = crate::image::ImageInfo::parse(&raw).expect("parse original image");
            let mut mapped = vec![0; info.size_of_image as usize];
            for section in &info.sections {
                let start = section.rva as usize;
                let from = section.file_offset as usize;
                let len = (section.file_size as usize).min(section.virtual_size as usize);
                mapped[start..start + len].copy_from_slice(&raw[from..from + len]);
            }
            verify_loop(mapped.as_ptr() as usize, &info).expect("original loop proof");

            // A mismatched site, even with the original section layout, must refuse.
            mapped[SELECT_RVA] ^= 0xff;
            assert!(verify_loop(mapped.as_ptr() as usize, &info).is_err());
        }

        #[test]
        fn rt_collector_prefetch_hint_stays_in_the_selected_segment() {
            const RSP: u8 = 4;
            const RCX: u8 = 1;
            const RDI: u8 = 7;
            const R14: u8 = 14;
            let code = stub();
            let instructions = decode_all(code);
            let reg = |(at, ins): &(usize, x86::Insn)| {
                ((ins.modrm(&code[*at..]).unwrap() >> 3) & 7) | ((ins.rex & 4) << 1)
            };
            let mem = |(at, ins): &(usize, x86::Insn)| ins.memory(&code[*at..]);

            // `mov [rsp + 0xa8], rcx`
            let store = instructions.first().unwrap();
            assert_eq!((store.1.map, store.1.opcode, store.1.rex & 8), (0, 0x89, 8));
            assert_eq!(mem(store), Some((Some(RSP), None, 1, 0xa8)));
            assert_eq!(reg(store), RCX);
            let (last_at, last) = instructions.last().unwrap();
            assert_eq!((last.map, last.opcode), (0, 0xc3), "ret");
            assert_eq!(last_at + last.len, code.len());

            let hint = instructions
                .iter()
                .find(|i| is_prefetcht0(code, i))
                .unwrap();
            assert_eq!(
                mem(hint),
                Some((Some(RDI), Some(R14), 8, (LOOKAHEAD * RECORD_BYTES) as i64))
            );
            // `mov rcx, [rsp + 0xa8]` right after the hint.
            let restore_at = hint.0 + hint.1.len;
            let restore = instructions.iter().find(|i| i.0 == restore_at).unwrap();
            assert_eq!(
                (restore.1.map, restore.1.opcode, restore.1.rex & 8),
                (0, 0x8b, 8)
            );
            assert_eq!(mem(restore), Some((Some(RSP), None, 1, 0xa8)));
            assert_eq!(reg(restore), RCX);
            // Both bounds checks (`jbe`) skip exactly the hint.
            let guards: Vec<_> = instructions
                .iter()
                .filter(|(_, i)| {
                    (i.map == 0 && i.opcode == 0x76) || (i.map == 1 && i.opcode == 0x86)
                })
                .collect();
            assert_eq!(guards.len(), 2);
            assert!(
                guards
                    .iter()
                    .all(|(_, i)| i.target == Some(restore_at as u64))
            );
            // No other branch in the copied stub.
            assert_eq!(
                instructions
                    .iter()
                    .filter(|(_, i)| i.target.is_some())
                    .count(),
                2
            );
        }
    }
}

const TITLE_IMAGE_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const PSO_LOOKUP_RVA: usize = 0x00b5_a5d0;
/// `push r15; push r14; push r13` (6 bytes, 0 RIP-relative operands).
const PSO_LOOKUP_PROLOGUE: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55];

const PSO_TEARDOWN_RVA: usize = 0x0248_2c70;
/// `push r14; push rsi; push rdi; push rbp; push rbx` (6 bytes, 0 RIP-relative operands).
const PSO_TEARDOWN_PROLOGUE: [u8; 6] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

/// Global PSO hash table capacity (`u32`) and entries pointer (`usize`).
const PSO_TABLE_CAP_RVA: usize = 0x075d_5ad8;
const PSO_TABLE_PTR_RVA: usize = 0x075d_5ae0;
/// Inline pointer arrays for Blend (`u16`), Depth-Stencil (`u16`), and Rasterizer (`u8`) states.
const BLEND_TBL_RVA: usize = 0x075a_7ee0;
const DS_TBL_RVA: usize = 0x075a_58d0;
const RS_TBL_RVA: usize = 0x075a_5080;
/// Global fallback Depth-Stencil `u16` slot read when `desc[0x1f] == 0`.
const DS_FALLBACK_RVA: usize = 0x09dd_6f40;

/// Exact Scarlett state-table slot capacities proven from disposal loops
/// `0x2475ac0` (`-0x400 / 2`), `0x2475b00` (`-0x21c / 2`), `0x2475b40` (`-0x9c / 2`).
const BLEND_TBL_CAP: usize = 512;
const DS_TBL_CAP: usize = 270;
const RS_TBL_CAP: usize = 78;

const PSO_SETS: usize = 128;
const PSO_GEN_MASK: u64 = (1u64 << 40) - 1;

/// IAT slot for `api-ms-win-crt-math-l1-1-0.dll!tanf` (called 4-5x per call in `#2 self 0x3261fd0`).
const TANF_IAT_RVA: usize = 0x0679_4710;

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static ORIG_PSO_LOOKUP: AtomicUsize = AtomicUsize::new(0);
static ORIG_PSO_TEARDOWN: AtomicUsize = AtomicUsize::new(0);
static ORIG_TANF: AtomicUsize = AtomicUsize::new(0);

/// Monotonic generation bumped on `0x2482c70` entry/exit (and non-empty -> empty transitions).
/// Always mapped to a non-zero 40-bit tag in `PsoEntry::tail_lo_gen`. PSO L1 cache
/// invalidation is driven by `hook_pso_teardown` whenever the global PSO table
/// resets, so steady-state frames keep warm L1 entries.
static PSO_GEN: AtomicU64 = AtomicU64::new(1);
static TABLE_WAS_NONEMPTY: AtomicBool = AtomicBool::new(false);
static PSO_CACHE_VERIFY: AtomicBool = AtomicBool::new(false);
static PSO_PARITY_OK: AtomicU64 = AtomicU64::new(0);
static PSO_PARITY_MISMATCH: AtomicU64 = AtomicU64::new(0);

fn parse_bool_str(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => Some(false),
        "1" | "true" | "on" | "yes" => Some(true),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LeverConfig {
    pso_on: bool,
    pso_verify: bool,
    cas_on: bool,
    div4_on: bool,
    tanf_on: bool,
    scan_on: bool,
    rt_prefetch_on: bool,
    priority_scan_on: bool,
}

impl LeverConfig {
    fn from_lookup(mut get: impl FnMut(&str) -> Option<String>) -> Self {
        let mut flag = |name: &str| get(name).as_deref().and_then(parse_bool_str);
        Self {
            pso_on: flag("STRATA_PSO_CACHE").unwrap_or(true),
            pso_verify: flag("STRATA_PSO_CACHE_VERIFY").unwrap_or(false),
            cas_on: flag("STRATA_CAS_TO_LOCK_ADD")
                .or_else(|| flag("STRATA_RAGE_REFCOUNT_PATCH"))
                .unwrap_or(true),
            div4_on: flag("STRATA_DIV4_PATCH").unwrap_or(true),
            // Not bit-exact: keep strictly default OFF.
            tanf_on: flag("STRATA_FAST_TANF").unwrap_or(false),
            scan_on: flag("STRATA_FAST_SCAN_4DA9EC0").unwrap_or(true),
            rt_prefetch_on: flag("STRATA_RT_COLLECTOR_PREFETCH").unwrap_or(false),
            priority_scan_on: flag("STRATA_FAST_SCAN_4D9D9F0").unwrap_or(false),
        }
    }

    fn any_enabled(self) -> bool {
        self.pso_on
            || self.cas_on
            || self.div4_on
            || self.tanf_on
            || self.scan_on
            || self.rt_prefetch_on
            || self.priority_scan_on
    }
}

#[inline(always)]
fn bump_pso_gen(counter: &AtomicU64) -> u64 {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        let mut next = (cur.wrapping_add(1)) & PSO_GEN_MASK;
        if next == 0 {
            next = 1;
        }
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

#[inline(always)]
fn load_pso_gen(counter: &AtomicU64) -> u64 {
    let g = counter.load(Ordering::Acquire) & PSO_GEN_MASK;
    if g == 0 { 1 } else { g }
}

/// 64-byte cache-line-aligned content-keyed PSO cache entry.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct PsoEntry {
    prog_hash: u64,   // *(u64*)(prog + 0x68)
    blend_hash: u64,  // *(u64*)(BLEND_TBL[u16@(desc+0x10)] + 8)
    ds_hash: u64,     // *(u64*)(DS_TBL[eff_ds_u16] + 8)
    rs_hash: u64,     // *(u64*)(RS_TBL[u8@(desc+0x14)] + 8)
    tail_hi: u64,     // *(u64*)(desc + 0x18) [bytes 0x18..0x20, incl. 0x1f DSVFormat]
    tail_lo_gen: u64, // low 24b = (desc[0x15]&0x7f) | (desc[0x16]<<8) | (desc[0x17]<<16); high 40b = pso_gen (nonzero)
    pso: usize,
    _pad: usize,
}

const _: () = {
    assert!(std::mem::size_of::<PsoEntry>() == 64);
    assert!(std::mem::align_of::<PsoEntry>() == 64);
};

#[derive(Clone, Copy, PartialEq, Eq)]
struct PsoKey {
    prog_hash: u64,
    blend_hash: u64,
    ds_hash: u64,
    rs_hash: u64,
    tail_hi: u64,
    tail_lo_gen: u64,
}

impl PsoKey {
    #[inline(always)]
    fn set_index(&self) -> usize {
        let mut h = self.prog_hash
            ^ self.blend_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ self.ds_hash.wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ self.rs_hash.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ self.tail_hi.wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ (self.tail_lo_gen & 0x00FF_FFFF).wrapping_mul(0x2545_f491_4f6c_dd1d);
        h ^= h >> 32;
        h ^= h >> 16;
        (h as usize) & (PSO_SETS - 1)
    }

    #[inline(always)]
    fn matches(&self, e: &PsoEntry) -> bool {
        e.tail_lo_gen == self.tail_lo_gen
            && e.prog_hash == self.prog_hash
            && e.blend_hash == self.blend_hash
            && e.ds_hash == self.ds_hash
            && e.rs_hash == self.rs_hash
            && e.tail_hi == self.tail_hi
    }
}

struct PsoCache {
    sets: [[PsoEntry; 2]; PSO_SETS],
    lru: [u8; PSO_SETS],
}

impl PsoCache {
    fn new() -> Self {
        Self {
            sets: [[PsoEntry::default(); 2]; PSO_SETS],
            lru: [0; PSO_SETS],
        }
    }

    #[inline(always)]
    fn lookup(&mut self, set_idx: usize, key: &PsoKey) -> usize {
        let set = &self.sets[set_idx];
        // Repeated draws tend to reuse the most recent way. A hit there
        // needs neither the other cache line nor an LRU write.
        let lru = self.lru[set_idx] as usize;
        let recent = &set[lru ^ 1];
        if key.matches(recent) {
            return recent.pso;
        }
        if key.matches(&set[lru]) {
            self.lru[set_idx] ^= 1;
            return set[lru].pso;
        }
        0
    }

    #[inline(always)]
    fn insert(&mut self, set_idx: usize, key: &PsoKey, pso: usize) {
        let way = if key.matches(&self.sets[set_idx][0]) {
            0
        } else if key.matches(&self.sets[set_idx][1]) {
            1
        } else {
            (self.lru[set_idx] & 1) as usize
        };
        self.sets[set_idx][way] = PsoEntry {
            prog_hash: key.prog_hash,
            blend_hash: key.blend_hash,
            ds_hash: key.ds_hash,
            rs_hash: key.rs_hash,
            tail_hi: key.tail_hi,
            tail_lo_gen: key.tail_lo_gen,
            pso,
            _pad: 0,
        };
        self.lru[set_idx] = (way ^ 1) as u8;
    }
}

thread_local! {
    /// Heap-allocated per-thread PSO L1 cache (`Box` keeps the 16 KiB array off the
    /// guest thread's stack, and `RefCell::try_borrow_mut` makes nested/re-entrant
    /// lookups cleanly bypass the cache instead of panicking or aliasing).
    static TL_PSO_CACHE: RefCell<Option<Box<PsoCache>>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy)]
struct GuestPsoTables {
    table_cap: *const u32,
    table_ptr: *const usize,
    blend_tbl: *const *const u8,
    ds_tbl: *const *const u8,
    rs_tbl: *const *const u8,
    ds_fallback: *const u16,
}

impl GuestPsoTables {
    #[inline(always)]
    fn from_base(base: usize) -> Self {
        Self {
            table_cap: (base + PSO_TABLE_CAP_RVA) as *const u32,
            table_ptr: (base + PSO_TABLE_PTR_RVA) as *const usize,
            blend_tbl: (base + BLEND_TBL_RVA) as *const *const u8,
            ds_tbl: (base + DS_TBL_RVA) as *const *const u8,
            rs_tbl: (base + RS_TBL_RVA) as *const *const u8,
            ds_fallback: (base + DS_FALLBACK_RVA) as *const u16,
        }
    }

    #[inline(always)]
    unsafe fn table_live(&self) -> bool {
        // SAFETY: caller guarantees mapped title globals for the live process.
        let cap = unsafe { self.table_cap.read_volatile() };
        let ptr = unsafe { self.table_ptr.read_volatile() };
        cap != 0 && ptr != 0
    }

    /// Computes the content-hash `PsoKey` matching `0xb5a5d0` (`0xb5a5e0..0xb5a694`),
    /// enforcing exact Scarlett state-table slot bounds (`blend < 512`, `ds < 270`,
    /// `rs < 78`, including the effective DS fallback slot) before any table read.
    /// Returns `None` on out-of-bounds slots, null pointers, or custom `VtxDecl`.
    #[inline(always)]
    unsafe fn extract_key(&self, desc: *const u8, pso_gen: u64) -> Option<PsoKey> {
        if desc.is_null() {
            return None;
        }
        // SAFETY: valid 32-byte guest PSO descriptor from `0xb5a5d0` caller.
        let prog = unsafe { (desc as *const *const u8).read() };
        if prog.is_null() {
            return None;
        }
        // Match `0xb5a5fc..0xb5ad06`: fast path iff `desc[+8] == null` OR
        // `prog[+8] == null` OR `(prog[+8][+0x56] & 0x10) != 0`.
        let extra = unsafe { (desc.add(8) as *const *const u8).read() };
        if !extra.is_null() {
            let prog8 = unsafe { (prog.add(8) as *const *const u8).read() };
            if !prog8.is_null() && unsafe { (*prog8.add(0x56) & 0x10) == 0 } {
                return None;
            }
        }

        let blend_slot = usize::from(unsafe { (desc.add(0x10) as *const u16).read_unaligned() });
        if blend_slot >= BLEND_TBL_CAP {
            return None;
        }
        let tail_hi = unsafe { (desc.add(0x18) as *const u64).read_unaligned() };
        let dsv_format = (tail_hi >> 56) as u8;
        let ds_slot = if dsv_format == 0 {
            usize::from(unsafe { self.ds_fallback.read_volatile() })
        } else {
            usize::from(unsafe { (desc.add(0x12) as *const u16).read_unaligned() })
        };
        if ds_slot >= DS_TBL_CAP {
            return None;
        }
        let rs_slot = usize::from(unsafe { *desc.add(0x14) });
        if rs_slot >= RS_TBL_CAP {
            return None;
        }

        let blend_ptr = unsafe { self.blend_tbl.add(blend_slot).read_volatile() };
        if blend_ptr.is_null() {
            return None;
        }
        let ds_ptr = unsafe { self.ds_tbl.add(ds_slot).read_volatile() };
        if ds_ptr.is_null() {
            return None;
        }
        let rs_ptr = unsafe { self.rs_tbl.add(rs_slot).read_volatile() };
        if rs_ptr.is_null() {
            return None;
        }

        let prog_hash = unsafe { (prog.add(0x68) as *const u64).read() };
        let blend_hash = unsafe { (blend_ptr.add(8) as *const u64).read() };
        let ds_hash = unsafe { (ds_ptr.add(8) as *const u64).read() };
        let rs_hash = unsafe { (rs_ptr.add(8) as *const u64).read() };

        let b15 = u64::from(unsafe { *desc.add(0x15) & 0x7f });
        let b16 = u64::from(unsafe { *desc.add(0x16) });
        let b17 = u64::from(unsafe { *desc.add(0x17) });
        let tail_lo_gen = b15 | (b16 << 8) | (b17 << 16) | (pso_gen << 24);

        Some(PsoKey {
            prog_hash,
            blend_hash,
            ds_hash,
            rs_hash,
            tail_hi,
            tail_lo_gen,
        })
    }
}

trait PsoCacheAccess {
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R>;
}

struct TlsPsoCache;

impl PsoCacheAccess for TlsPsoCache {
    #[inline(always)]
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R> {
        TL_PSO_CACHE
            .try_with(|cell| {
                let mut guard = cell.try_borrow_mut().ok()?;
                let cache = guard.get_or_insert_with(|| Box::new(PsoCache::new()));
                Some(f(cache))
            })
            .ok()
            .flatten()
    }
}

#[cfg(test)]
impl PsoCacheAccess for &mut PsoCache {
    #[inline(always)]
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R> {
        Some(f(self))
    }
}

/// Single production PSO lookup decision function shared by `hook_pso_lookup`
/// and unit tests (keeps the cache borrow strictly outside `orig`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pso_lookup_with<C, FO>(
    tables: &GuestPsoTables,
    pso_gen: &AtomicU64,
    was_nonempty: &AtomicBool,
    verify_parity: bool,
    cache: &mut C,
    desc: *const u8,
    sync_compile: u8,
    orig: FO,
) -> usize
where
    C: PsoCacheAccess,
    FO: FnOnce(*const u8, u8) -> usize,
{
    if !unsafe { tables.table_live() } {
        if was_nonempty.swap(false, Ordering::AcqRel) {
            bump_pso_gen(pso_gen);
        }
        return orig(desc, sync_compile);
    }
    // Synchronous compilation callers must NEVER receive an async-cached PSO
    // or insert into the async L1 cache â€” always delegate directly to `orig`. Checked
    // AFTER `!table_live()` so a non-empty -> empty transition still bumps `pso_gen`.
    if sync_compile != 0 {
        return orig(desc, sync_compile);
    }
    // Avoid an unconditional shared cache-line write on every draw across 8 workers.
    if !was_nonempty.load(Ordering::Relaxed) {
        was_nonempty.store(true, Ordering::Relaxed);
    }

    let gen_before = load_pso_gen(pso_gen);
    let Some(key) = (unsafe { tables.extract_key(desc, gen_before) }) else {
        return orig(desc, sync_compile);
    };

    // The validated key fixes the set even if orig re-enters the hook.
    // Choose the replacement way only on return, after revalidation.
    let set = key.set_index();
    let hit = cache.try_with_cache(|c| c.lookup(set, &key)).unwrap_or(0);
    if hit != 0 {
        // Recheck generation after hit so a concurrent teardown entry invalidates before return.
        if load_pso_gen(pso_gen) == gen_before {
            if !verify_parity {
                return hit;
            }
            let actual = orig(desc, sync_compile);
            if actual == hit {
                PSO_PARITY_OK.fetch_add(1, Ordering::Relaxed);
            } else {
                let n = PSO_PARITY_MISMATCH.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 16 {
                    crate::log::warn!(
                        cached = format_args!("{hit:#x}"),
                        actual = format_args!("{actual:#x}"),
                        mismatches = n,
                        "title code: STRATA_PSO_CACHE_VERIFY mismatch!"
                    );
                }
            }
            return actual;
        }
    }

    let pso = orig(desc, sync_compile);
    if pso != 0 && unsafe { tables.table_live() } {
        let gen_after = load_pso_gen(pso_gen);
        if gen_after == gen_before
            && let Some(key_after) = (unsafe { tables.extract_key(desc, gen_after) })
            && key_after == key
        {
            let _ = cache.try_with_cache(|c| c.insert(set, &key, pso));
        }
    }
    pso
}

unsafe extern "C" fn hook_pso_lookup(desc: *const u8, sync_compile: u8) -> usize {
    // SAFETY: detour trampoline for `0xb5a5d0`.
    let orig: unsafe extern "C" fn(*const u8, u8) -> usize =
        unsafe { std::mem::transmute(ORIG_PSO_LOOKUP.load(Ordering::Acquire)) };
    let base = TITLE_BASE.load(Ordering::Relaxed);
    let tables = GuestPsoTables::from_base(base);

    unsafe {
        pso_lookup_with(
            &tables,
            &PSO_GEN,
            &TABLE_WAS_NONEMPTY,
            PSO_CACHE_VERIFY.load(Ordering::Relaxed),
            &mut TlsPsoCache,
            desc,
            sync_compile,
            |d, sc| orig(d, sc),
        )
    }
}

unsafe extern "C" fn hook_pso_teardown() {
    bump_pso_gen(&PSO_GEN);
    TABLE_WAS_NONEMPTY.store(false, Ordering::Release);
    // SAFETY: detour trampoline for `0x2482c70` (`FUN_000142482c70`), a
    // `void FUN_142482c70(void)` (0 args, void return; sole caller `0x248b570`
    // at call site `0x248b697`).
    let orig: unsafe extern "C" fn() =
        unsafe { std::mem::transmute(ORIG_PSO_TEARDOWN.load(Ordering::Acquire)) };
    unsafe { orig() };
    bump_pso_gen(&PSO_GEN);
}

fn install_pso_cache(base: usize) {
    let lookup_target = base + PSO_LOOKUP_RVA;
    let teardown_target = base + PSO_TEARDOWN_RVA;
    // SAFETY: mapped title code in the loaded image before title threads start.
    let lookup_ok = unsafe {
        std::slice::from_raw_parts(lookup_target as *const u8, PSO_LOOKUP_PROLOGUE.len())
    } == PSO_LOOKUP_PROLOGUE;
    let teardown_ok = unsafe {
        std::slice::from_raw_parts(teardown_target as *const u8, PSO_TEARDOWN_PROLOGUE.len())
    } == PSO_TEARDOWN_PROLOGUE;
    if !lookup_ok || !teardown_ok {
        crate::log::warn!(
            lookup_ok,
            teardown_ok,
            "title code: prologue mismatch; leaving STRATA_PSO_CACHE off"
        );
        return;
    }
    // SAFETY: verified prologue of whole instructions with no RIP-relative
    // operand or branch; the title has not started.
    if let Err(e) = unsafe {
        crate::detour::detour(
            teardown_target,
            &PSO_TEARDOWN_PROLOGUE,
            &[],
            hook_pso_teardown as *const () as usize,
            &ORIG_PSO_TEARDOWN,
        )
    } {
        crate::log::warn!("title code: teardown hook skipped: {e}; leaving STRATA_PSO_CACHE off");
        return;
    }
    // SAFETY: as above, for the lookup entry.
    match unsafe {
        crate::detour::detour(
            lookup_target,
            &PSO_LOOKUP_PROLOGUE,
            &[],
            hook_pso_lookup as *const () as usize,
            &ORIG_PSO_LOOKUP,
        )
    } {
        Ok(()) => crate::log::info!(
            lookup = format_args!("{PSO_LOOKUP_RVA:#x}"),
            teardown = format_args!("{PSO_TEARDOWN_RVA:#x}"),
            sets = PSO_SETS,
            ways = 2,
            entry_bytes = std::mem::size_of::<PsoEntry>(),
            blend_cap = BLEND_TBL_CAP,
            ds_cap = DS_TBL_CAP,
            rs_cap = RS_TBL_CAP,
            "title code: content-keyed lock-free PSO L1 cache active (STRATA_PSO_CACHE=1)"
        ),
        // The teardown hook alone only bumps the generation: harmless.
        Err(e) => crate::log::warn!("title code: PSO lookup hook skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 44-site verified `[gfxContext + 0x12198]` CAS -> LOCK ADD / LOCK XADD
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CasPatchKind {
    /// All four outputs (`eax`, `ecx`, `rN32`, `EFLAGS`) proven locally dead -> `lock add dword ptr [base], delta`.
    DirectAdd,
    /// Full observable-result & flags preservation:
    /// `mov eax, delta; lock xadd dword ptr [base], eax; mov ecx, eax; lea rN32, [rcx + delta]; cmp ecx, eax`.
    XaddFull,
    /// Site `0x325b229` only: leaves intervening `lea rdi, [rbx + 0x12a8]` untouched and omits
    /// trailing `cmp ecx, eax` (1 byte over span; `0x325b257` overwrites flags before any use).
    XaddNoCmp,
}

struct CasSite {
    lea_rva: usize,
    span_rva: usize,
    kind: CasPatchKind,
    #[cfg_attr(not(test), allow(dead_code))]
    delta: i32,
    expected: &'static [u8],
    patch: &'static [u8],
}

static CAS_SITES: [CasSite; 44] = [
    CasSite {
        lea_rva: 0x0056ABA,
        span_rva: 0x0056AB7,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1,
            0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x0056AE0,
        span_rva: 0x0056ADD,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[
            0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1,
            0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x66, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x0093323,
        span_rva: 0x0093321,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0x04, 0x39, 0xC1, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x00943C7,
        span_rva: 0x00943C4,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x41, 0x8B, 0x0F, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x45,
            0x0F, 0xB1, 0x07, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x44, 0x8D,
            0x81, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x00943EB,
        span_rva: 0x00943E8,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x0F, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F,
            0xB1, 0x17, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x66, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x00BFB42,
        span_rva: 0x00BFB40,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x03, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0x04, 0x39, 0xC1, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x00BFB66,
        span_rva: 0x00BFB64,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xF0, 0x81, 0x03, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x00BFC3F,
        span_rva: 0x00BFC3D,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x03, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0x04, 0x39, 0xC1, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x00BFC63,
        span_rva: 0x00BFC61,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xF0, 0x81, 0x03, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x00BFD16,
        span_rva: 0x00BFD14,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x03, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0x04, 0x39, 0xC1, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x00BFD3A,
        span_rva: 0x00BFD38,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xF0, 0x81, 0x03, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x0139B5B,
        span_rva: 0x0139B59,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[
            0x8B, 0x0F, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x17,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x013E3A1,
        span_rva: 0x013E39D,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x41, 0x8B, 0x0C, 0x24, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0,
            0x45, 0x0F, 0xB1, 0x04, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEB,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x44,
            0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x013E3C7,
        span_rva: 0x013E3C3,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x0F, 0x1F, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x01406B0,
        span_rva: 0x01406AE,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[
            0x8B, 0x0F, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x17,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x02747E5,
        span_rva: 0x02747E2,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1,
            0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x027480B,
        span_rva: 0x0274808,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1,
            0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED,
        ],
        patch: &[
            0xF0, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248CB28,
        span_rva: 0x248CB24,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248CB50,
        span_rva: 0x248CB4C,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x0F, 0x1F, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248CC78,
        span_rva: 0x248CC74,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248CCA0,
        span_rva: 0x248CC9C,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x0F, 0x1F, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248CD77,
        span_rva: 0x248CD74,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x41, 0x8B, 0x0E, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x45,
            0x0F, 0xB1, 0x06, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x44, 0x8D,
            0x81, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x248CD9B,
        span_rva: 0x248CD98,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F,
            0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x66, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x248CE95,
        span_rva: 0x248CE92,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1,
            0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x248CEBB,
        span_rva: 0x248CEB8,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1,
            0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED,
        ],
        patch: &[
            0xF0, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248D093,
        span_rva: 0x248D08F,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248D0BB,
        span_rva: 0x248D0B7,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xF0, 0x41, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248D23C,
        span_rva: 0x248D238,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248D264,
        span_rva: 0x248D260,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xF0, 0x41, 0x81, 0x04, 0x24, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248D3E3,
        span_rva: 0x248D3DF,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248D40B,
        span_rva: 0x248D407,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xF0, 0x41, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248D58C,
        span_rva: 0x248D588,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x248D5B4,
        span_rva: 0x248D5B0,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41,
            0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xF0, 0x41, 0x81, 0x04, 0x24, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x2490E46,
        span_rva: 0x2490E44,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[
            0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x2490E9F,
        span_rva: 0x2490E9D,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0x04, 0x39, 0xC1, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x24921C9,
        span_rva: 0x24921C7,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0x04, 0x39, 0xC1, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x24921DF,
        span_rva: 0x24921DD,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[
            0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16,
            0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x325B229,
        span_rva: 0x325B229,
        kind: CasPatchKind::XaddNoCmp,
        delta: 67108864,
        expected: &[
            0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1,
            0x89, 0xC1, 0x75, 0xEE,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00,
            0x00, 0x00, 0x04, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x4E33EA0,
        span_rva: 0x4E33E94,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x41, 0x8B, 0x4D, 0x00, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1,
            0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x66, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x4E33ED0,
        span_rva: 0x4E33EC4,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x4D, 0x00, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1,
            0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xF0, 0x41, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F,
            0x1F, 0x44, 0x00, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x555E6B0,
        span_rva: 0x555E6A4,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89,
            0xC1, 0x75, 0xED,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x66, 0x90,
        ],
    },
    CasSite {
        lea_rva: 0x555E6E0,
        span_rva: 0x555E6D3,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x0E, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x16, 0x39, 0xC1,
            0x89, 0xC1, 0x75, 0xED,
        ],
        patch: &[
            0xF0, 0x41, 0x81, 0x06, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F,
            0x1F, 0x44, 0x00, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x555E890,
        span_rva: 0x555E881,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14,
            0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D,
            0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00,
        ],
    },
    CasSite {
        lea_rva: 0x555E8C0,
        span_rva: 0x555E8B4,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[
            0x41, 0x8B, 0x0C, 0x24, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91,
            0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1,
            0x89, 0xC1, 0x75, 0xEC,
        ],
        patch: &[
            0xF0, 0x41, 0x81, 0x04, 0x24, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F,
            0x1F, 0x44, 0x00, 0x00,
        ],
    },
];

/// Checks whether any `.pdata` function boundary, chained unwind entry, or direct
/// branch/call target across `code_sections` lands strictly inside `(span_start, span_end)`
/// for any of the 44 CAS sites (excluding each site's own trailing `jne -> lea_rva` edge).
fn verify_cas_spans_no_interior_targets(
    code_sections: &[(u32, &[u8])],
    pdata_entries: &[(u32, u32, u32)],
    chained_entries: &[(u32, u32)],
    sites: &[CasSite],
) -> Result<(), String> {
    let mut spans: Vec<PatchSpan> = sites
        .iter()
        .map(|s| {
            let start = s.span_rva as u64;
            let end = (s.span_rva + s.expected.len()) as u64;
            let own_jne_ip = end.saturating_sub(2);
            (start, end, Some((own_jne_ip, s.lea_rva as u64)))
        })
        .collect();
    verify_spans_no_interior_targets(code_sections, pdata_entries, chained_entries, &mut spans)
}

/// `[start, end)` of a patched span, and the one `(branch ip, target)` edge
/// of its own allowed to land inside it.
type PatchSpan = (u64, u64, Option<(u64, u64)>);

fn verify_spans_no_interior_targets(
    code_sections: &[(u32, &[u8])],
    pdata_entries: &[(u32, u32, u32)],
    chained_entries: &[(u32, u32)],
    spans: &mut [PatchSpan],
) -> Result<(), String> {
    spans.sort_unstable_by_key(|s| s.0);

    let hits_interior = |target: u64, src_ip: Option<u64>| -> Option<(u64, u64)> {
        let idx = spans.partition_point(|s| s.1 <= target);
        if idx < spans.len() {
            let (s0, s1, own_edge) = spans[idx];
            if target > s0 && target < s1 {
                if src_ip.is_some_and(|source| own_edge == Some((source, target))) {
                    return None;
                }
                return Some((s0, s1));
            }
        }
        None
    };

    for &(b, e, _) in pdata_entries {
        if let Some((s0, s1)) = hits_interior(b as u64, None) {
            return Err(format!(
                ".pdata begin {b:#x} lands inside patch span [{s0:#x}, {s1:#x})"
            ));
        }
        if let Some((s0, s1)) = hits_interior(e as u64, None) {
            return Err(format!(
                ".pdata end {e:#x} splits patch span [{s0:#x}, {s1:#x})"
            ));
        }
    }
    for &(cb, ce) in chained_entries {
        if let Some((s0, s1)) = hits_interior(cb as u64, None) {
            return Err(format!(
                "chained unwind begin {cb:#x} lands inside patch span [{s0:#x}, {s1:#x})"
            ));
        }
        if let Some((s0, s1)) = hits_interior(ce as u64, None) {
            return Err(format!(
                "chained unwind end {ce:#x} splits patch span [{s0:#x}, {s1:#x})"
            ));
        }
    }

    for &(sec_rva, bytes) in code_sections {
        let sec_start = sec_rva as usize;
        let sec_end = sec_start + bytes.len();
        check_in_parts(pdata_entries, |functions| {
            for &(fb, fe, _) in functions {
                let fb_u = fb as usize;
                let fe_u = fe as usize;
                if fb_u < sec_start || fe_u > sec_end || fe_u <= fb_u {
                    continue;
                }
                // Linear sweep of the function, as `iced-x86` would: stop at the
                // first invalid or truncated instruction.
                let slice = &bytes[(fb_u - sec_start)..(fe_u - sec_start)];
                let mut pos = 0usize;
                while pos < slice.len() {
                    let ip = (fb_u + pos) as u64;
                    let Some(ins) = x86::decode(&slice[pos..], ip) else {
                        break;
                    };
                    if let Some(tgt) = ins.target
                        && let Some((s0, s1)) = hits_interior(tgt, Some(ip))
                    {
                        return Err(format!(
                            "branch at {ip:#x} targets {tgt:#x} inside patch span [{s0:#x}, {s1:#x})"
                        ));
                    }
                    pos += ins.len;
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Fewer entries than this for each thread are not worth starting one.
const CHECK_PART: usize = 8192;

/// `check` over all `entries`, on up to eight threads with a run of them
/// each: the sweep decodes all of the title's code (about 0.3 s on one
/// thread) and the title's start stands behind it. Every entry is checked,
/// and of several findings the one of the first run is returned, which is
/// the one a single pass over the entries would have met first.
fn check_in_parts<T: Sync>(
    entries: &[T],
    check: impl Fn(&[T]) -> Result<(), String> + Sync,
) -> Result<(), String> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8)
        .min(entries.len() / CHECK_PART);
    if threads < 2 {
        return check(entries);
    }
    let check = &check;
    std::thread::scope(|scope| {
        let runs: Vec<_> = entries
            .chunks(entries.len().div_ceil(threads))
            .map(|run| {
                let thread = std::thread::Builder::new().name("strata-patch-check".into());
                thread
                    .spawn_scoped(scope, move || check(run))
                    .map_err(|_| run)
            })
            .collect();
        runs.into_iter()
            .map(|run| match run {
                Ok(thread) => thread
                    .join()
                    .unwrap_or_else(|_| Err("the check stopped with a panic".into())),
                // No thread for it: checked here.
                Err(run) => check(run),
            })
            .collect()
    })
}

fn verify_image_cas_targets(base: usize, info: &crate::image::ImageInfo) -> Result<(), String> {
    verify_image_patch_targets(base, info, |code, pdata, chained| {
        verify_cas_spans_no_interior_targets(code, pdata, chained, &CAS_SITES)
    })
}

fn verify_image_spans(
    base: usize,
    info: &crate::image::ImageInfo,
    spans: &mut [PatchSpan],
) -> Result<(), String> {
    verify_image_patch_targets(base, info, |code, pdata, chained| {
        verify_spans_no_interior_targets(code, pdata, chained, spans)
    })
}

fn verify_image_patch_targets(
    base: usize,
    info: &crate::image::ImageInfo,
    verify: impl FnOnce(&[(u32, &[u8])], &[(u32, u32, u32)], &[(u32, u32)]) -> Result<(), String>,
) -> Result<(), String> {
    const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    const UNW_FLAG_CHAININFO: u8 = 0x04;

    let mapped_end = info
        .sections
        .iter()
        .map(|s| s.rva as usize + s.virtual_size as usize)
        .max()
        .unwrap_or(0);
    let mut pdata_entries: Vec<(u32, u32, u32)> = Vec::new();
    let mut chained_entries: Vec<(u32, u32)> = Vec::new();
    if let Some(psec) = info.sections.iter().find(|s| s.name == ".pdata") {
        let len = psec.virtual_size as usize;
        // SAFETY: `.pdata` is part of the mapped image before title threads start.
        let bytes =
            unsafe { std::slice::from_raw_parts((base + psec.rva as usize) as *const u8, len) };
        for chunk in bytes.chunks_exact(12) {
            let b = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let e = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let u = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
            if b == 0 && e == 0 {
                break;
            }
            if e > b {
                pdata_entries.push((b, e, u));
                // Follow UNW_FLAG_CHAININFO if unwind info lies within the mapped image.
                if u != 0 && (u as usize) + 16 <= mapped_end {
                    // SAFETY: `u` lies inside mapped image bounds.
                    let hdr =
                        unsafe { std::slice::from_raw_parts((base + u as usize) as *const u8, 4) };
                    let flags = hdr[0] >> 3;
                    if flags & UNW_FLAG_CHAININFO != 0 {
                        let code_count = hdr[2] as usize;
                        let aligned_codes = (code_count + 1) & !1;
                        let chain_off = (u as usize) + 4 + aligned_codes * 2;
                        if chain_off + 12 <= mapped_end {
                            // SAFETY: inside mapped image bounds, checked above.
                            let cbytes = unsafe {
                                std::slice::from_raw_parts((base + chain_off) as *const u8, 12)
                            };
                            let cb = u32::from_le_bytes(cbytes[0..4].try_into().unwrap());
                            let ce = u32::from_le_bytes(cbytes[4..8].try_into().unwrap());
                            if ce > cb {
                                chained_entries.push((cb, ce));
                            }
                        }
                    }
                }
            }
        }
    }

    let code_sections: Vec<(u32, &[u8])> = info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
        .map(|s| {
            // SAFETY: executable section mapped in the loaded title image before title threads start.
            let slice = unsafe {
                std::slice::from_raw_parts(
                    (base + s.rva as usize) as *const u8,
                    s.virtual_size as usize,
                )
            };
            (s.rva, slice)
        })
        .collect();

    verify(&code_sections, &pdata_entries, &chained_entries)
}

/// Phase 1 of the CAS patch: every span holds the exact retail bytes.
fn cas_sites_match(base: usize) -> Result<(), usize> {
    for site in &CAS_SITES {
        if site.expected.len() != site.patch.len() {
            return Err(site.lea_rva);
        }
        // SAFETY: mapped title code in the byte-verified Scarlett image before title threads start.
        let current = unsafe {
            std::slice::from_raw_parts((base + site.span_rva) as *const u8, site.expected.len())
        };
        if current != site.expected {
            return Err(site.lea_rva);
        }
    }
    Ok(())
}

fn install_cas_to_lock_add(base: usize, info: &crate::image::ImageInfo) {
    // Phase 0: Verify across the entire image's `.pdata` + unwind chains + executable sections
    // that zero direct branches or unwind entries land inside any of the 44 patched spans.
    if let Err(reason) = verify_image_cas_targets(base, info) {
        crate::log::warn!(
            reason = %reason,
            "title code: CAS interior-branch/unwind check failed; aborting all 44 patches"
        );
        return;
    }

    // Phase 1: Transactionally verify EVERY SINGLE ONE of the 44 spans matches
    // exact Scarlett bytes before mutating a single byte of title code.
    if let Err(lea_rva) = cas_sites_match(base) {
        crate::log::warn!(
            lea_rva = format_args!("{lea_rva:#x}"),
            "title code: CAS site byte mismatch; aborting all 44 patches transactionally"
        );
        return;
    }

    // Phase 2: Commit all 44 patches (rolling back on any VirtualProtect error).
    let mut applied: Vec<&CasSite> = Vec::with_capacity(CAS_SITES.len());
    let mut direct_add = 0usize;
    let mut xadd_full = 0usize;
    let mut xadd_nocmp = 0usize;
    for site in &CAS_SITES {
        // SAFETY: verified span bytes (whole instructions no branch enters)
        // inside `.text` before title threads run.
        match unsafe { crate::detour::patch(base + site.span_rva, site.expected, site.patch) } {
            Ok(()) => {
                applied.push(site);
                match site.kind {
                    CasPatchKind::DirectAdd => direct_add += 1,
                    CasPatchKind::XaddFull => xadd_full += 1,
                    CasPatchKind::XaddNoCmp => xadd_nocmp += 1,
                }
            }
            Err(e) => {
                crate::log::warn!(
                    lea_rva = format_args!("{:#x}", site.lea_rva),
                    "title code: CAS patch failed ({e}); rolling back {} sites",
                    applied.len()
                );
                for prev in applied.into_iter().rev() {
                    // SAFETY: restoring verified bytes just written above.
                    let _ = unsafe {
                        crate::detour::patch(base + prev.span_rva, prev.patch, prev.expected)
                    };
                }
                return;
            }
        }
    }

    crate::log::info!(
        total = applied.len(),
        direct_add,
        xadd_full,
        xadd_nocmp,
        "title code: 44-site [gfxContext+0x12198] CAS -> LOCK ADD/XADD active (STRATA_CAS_TO_LOCK_ADD=1)"
    );
}

// ---------------------------------------------------------------------------
// 0x4da9ec0 AVX2 sparse scan, 0x4d9f2f8 div-by-4, fast tanf
// ---------------------------------------------------------------------------

const SCAN_4DA9EC0_RVA: usize = 0x04da_9ec0;
const SCAN_4DA9EC0_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x28];
/// Exact full 129-byte body of retail `0x4da9ec0..0x4da9f41`: proves setup call (`0x4e8aa10`),
/// exact `[0xdb40..0xe800)` + `[0xe800..0x12180)` loops calling `0x4da9f50(gctx, val)` BEFORE
/// zeroing each slot, void return, and no trailing work.
const SCAN_4DA9EC0_FULL_BODY: [u8; 129] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0xE8, 0x42, 0x0B, 0x0E, 0x00, 0xBF, 0x40,
    0xDB, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x48, 0x8B, 0x14, 0x3E, 0x48, 0x85, 0xD2, 0x75, 0x0F, 0x48, 0x83, 0xC7, 0x08, 0x48, 0x81, 0xFF,
    0x00, 0xE8, 0x00, 0x00, 0x75, 0xEA, 0xEB, 0x12, 0x48, 0x89, 0xF1, 0xE8, 0x50, 0x00, 0x00, 0x00,
    0x48, 0xC7, 0x04, 0x3E, 0x00, 0x00, 0x00, 0x00, 0xEB, 0xDF, 0xBF, 0x00, 0xE8, 0x00, 0x00, 0x90,
    0x48, 0x8B, 0x14, 0x3E, 0x48, 0x85, 0xD2, 0x75, 0x0F, 0x48, 0x83, 0xC7, 0x08, 0x48, 0x81, 0xFF,
    0x80, 0x21, 0x01, 0x00, 0x75, 0xEA, 0xEB, 0x12, 0x48, 0x89, 0xF1, 0xE8, 0x20, 0x00, 0x00, 0x00,
    0x48, 0xC7, 0x04, 0x3E, 0x00, 0x00, 0x00, 0x00, 0xEB, 0xDF, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E,
    0xC3,
];
const SCAN_4DA9EC0_SETUP_RVA: usize = 0x04e8_aa10;
const SCAN_4DA9EC0_CB_RVA: usize = 0x04da_9f50;
static ORIG_SCAN_4DA9EC0: AtomicUsize = AtomicUsize::new(0);

/// `0x4d9f3c0`: the pure divisor-table helper.
const DIV4_HELPER_4D9F3C0: [u8; 23] = [
    0x84, 0xC9, 0x7E, 0x10, 0xFE, 0xC9, 0x48, 0x8D, 0x15, 0xEB, 0xE1, 0x44, 0x01, 0x0F, 0xB6, 0xC1,
    0x8B, 0x04, 0x82, 0xC3, 0x31, 0xC0, 0xC3,
];
/// Exact contiguous window `[0x4d9f2da..0x4d9f2f8)` (30 bytes): `mov rax, r14; xor edx, edx;
/// shr ecx, 3; mov [rsp+0x20], r8; mov dword ptr [rsp+0x28], 0x1688; mov qword ptr [rsp+0x30], 0`.
const DIV4_PRE_DIV_WINDOW: [u8; 30] = [
    0x4C, 0x89, 0xF0, 0x31, 0xD2, 0xC1, 0xE9, 0x03, 0x4C, 0x89, 0x44, 0x24, 0x20, 0xC7, 0x44, 0x24,
    0x28, 0x88, 0x16, 0x00, 0x00, 0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00,
];
/// Exact post-div window `[0x4d9f2fb..0x4d9f315)` (26 bytes): `movabs rcx, 0x100000000;
/// mov dword ptr [rsp+0x38], eax; mov rax, [rip+0x507e7b0]; mov [rsp+0x3c], rcx` â€” proves
/// upper 32 bits of `rax` and `rcx` are dead immediately after `div rcx`.
const DIV4_POST_DIV_WINDOW: [u8; 26] = [
    0x48, 0xB9, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x89, 0x44, 0x24, 0x38, 0x48, 0x8B,
    0x05, 0xB0, 0xE7, 0x07, 0x05, 0x48, 0x89, 0x4C, 0x24, 0x3C,
];
/// `(rva, retail bytes, replacement)` of the four div-by-4 edits.
const DIV4_SITES: [(usize, &[u8], &[u8]); 4] = [
    (
        0x04d9_f2c9,
        &[0xE8, 0xF2, 0x00, 0x00, 0x00],
        &[0x0F, 0x1F, 0x44, 0x00, 0x00],
    ), // call 0x4d9f3c0 -> nop5
    (0x04d9_f2ce, &[0x89, 0xC1], &[0x66, 0x90]), // mov ecx, eax -> nop2
    (0x04d9_f2df, &[0xC1, 0xE9, 0x03], &[0x0F, 0x1F, 0x00]), // shr ecx, 3 -> nop3
    (0x04d9_f2f8, &[0x48, 0xF7, 0xF1], &[0xC1, 0xE8, 0x02]), // div rcx -> shr eax, 2
];

/// Verifies `0x4d9f28e: mov cl, 0x27`, the surrounding `mov rax, r14; xor edx, edx` + post-div
/// `movabs rcx, 0x100000000; mov [rsp+0x38], eax` (proving `rdx=0`, `ecx` dead, `eax`-only
/// consumer), the pure helper `0x4d9f3c0`, `table[0x26] == 32` (`32 >> 3 == 4`), and the
/// retail bytes of every edit.
fn div4_verified(base: usize) -> bool {
    // SAFETY: mapped retail title image before any title thread runs.
    unsafe {
        std::slice::from_raw_parts((base + 0x04d9_f28e) as *const u8, 2) == [0xB1, 0x27]
            && std::slice::from_raw_parts(
                (base + 0x04d9_f2da) as *const u8,
                DIV4_PRE_DIV_WINDOW.len(),
            ) == DIV4_PRE_DIV_WINDOW
            && std::slice::from_raw_parts(
                (base + 0x04d9_f2fb) as *const u8,
                DIV4_POST_DIV_WINDOW.len(),
            ) == DIV4_POST_DIV_WINDOW
            && std::slice::from_raw_parts(
                (base + 0x04d9_f3c0) as *const u8,
                DIV4_HELPER_4D9F3C0.len(),
            ) == DIV4_HELPER_4D9F3C0
            && ((base + 0x061e_d5b8 + 0x26 * 4) as *const u32).read_unaligned() == 32
            && DIV4_SITES.iter().all(|&(rva, old, _)| {
                std::slice::from_raw_parts((base + rva) as *const u8, old.len()) == old
            })
    }
}

fn install_div4_patch(base: usize) {
    if !div4_verified(base) {
        crate::log::warn!(
            "title code: div4 patch skipped (context/helper/table/byte verification mismatch)"
        );
        return;
    }
    let mut applied = 0usize;
    for &(rva, old, new) in &DIV4_SITES {
        // SAFETY: verified whole instructions of the retail image; the title has not started.
        if let Err(e) = unsafe { crate::detour::patch(base + rva, old, new) } {
            crate::log::warn!(
                rva = format_args!("{rva:#x}"),
                "title code: div4 patch failed: {e}; rolling back"
            );
            for &(rva, old, new) in DIV4_SITES[..applied].iter().rev() {
                // SAFETY: restoring the verified bytes written above.
                let _ = unsafe { crate::detour::patch(base + rva, new, old) };
            }
            return;
        }
        applied += 1;
    }
    crate::log::info!(
        "title code: 0x4d9f200 div-by-4 patched to 1-cycle shr eax, 2 (STRATA_DIV4_PATCH=1)"
    );
}

#[target_feature(enable = "avx2")]
unsafe fn scan_sparse_qwords_avx2(gctx: *mut u8, cb: unsafe extern "system" fn(*mut u8, usize)) {
    use std::arch::x86_64::*;
    // Exact byte range `[0xdb40 .. 0x12180)` = 17,984 bytes = 2,248 qwords.
    // 17,984 = 140 * 128 + 64 (140 full 128B chunks + 2 final 32B chunks).
    let mut ptr = unsafe { gctx.add(0xdb40) as *mut usize };
    let end128 = unsafe { gctx.add(0xdb40 + 140 * 128) as *mut usize };
    while ptr < end128 {
        let v0 = unsafe { _mm256_loadu_si256(ptr as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(4) as *const __m256i) };
        let v2 = unsafe { _mm256_loadu_si256(ptr.add(8) as *const __m256i) };
        let v3 = unsafe { _mm256_loadu_si256(ptr.add(12) as *const __m256i) };
        let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if _mm256_testz_si256(any, any) == 0 {
            for k in 0..16usize {
                let slot = unsafe { ptr.add(k) };
                let val = unsafe { slot.read_unaligned() };
                if val != 0 {
                    unsafe {
                        cb(gctx, val);
                        slot.write_unaligned(0);
                    }
                }
            }
        }
        ptr = unsafe { ptr.add(16) };
    }
    let v0 = unsafe { _mm256_loadu_si256(ptr as *const __m256i) };
    let v1 = unsafe { _mm256_loadu_si256(ptr.add(4) as *const __m256i) };
    let any = _mm256_or_si256(v0, v1);
    if _mm256_testz_si256(any, any) == 0 {
        for k in 0..8usize {
            let slot = unsafe { ptr.add(k) };
            let val = unsafe { slot.read_unaligned() };
            if val != 0 {
                unsafe {
                    cb(gctx, val);
                    slot.write_unaligned(0);
                }
            }
        }
    }
}

unsafe extern "system" fn hook_scan_4da9ec0(gctx: *mut u8) {
    let base = TITLE_BASE.load(Ordering::Acquire);
    // SAFETY: verified retail function addresses with these signatures.
    let setup: unsafe extern "system" fn(*mut u8) =
        unsafe { std::mem::transmute(base + SCAN_4DA9EC0_SETUP_RVA) };
    let cb: unsafe extern "system" fn(*mut u8, usize) =
        unsafe { std::mem::transmute(base + SCAN_4DA9EC0_CB_RVA) };
    // SAFETY: the guest's context; AVX2 was checked at install.
    unsafe {
        setup(gctx);
        scan_sparse_qwords_avx2(gctx, cb);
    }
}

fn install_fast_scan_4da9ec0(base: usize) {
    if !std::arch::is_x86_feature_detected!("avx2") {
        crate::log::warn!("title code: 0x4da9ec0 AVX2 scan skipped (no AVX2)");
        return;
    }
    let target = base + SCAN_4DA9EC0_RVA;
    // SAFETY: mapped retail title image before any title thread runs.
    let body =
        unsafe { std::slice::from_raw_parts(target as *const u8, SCAN_4DA9EC0_FULL_BODY.len()) };
    if body != SCAN_4DA9EC0_FULL_BODY {
        crate::log::warn!("title code: 0x4da9ec0 AVX2 scan skipped (full 129-byte body mismatch)");
        return;
    }
    // SAFETY: verified prologue of whole instructions with no RIP-relative
    // operand or branch; the title has not started.
    match unsafe {
        crate::detour::detour(
            target,
            &SCAN_4DA9EC0_PROLOGUE,
            &[],
            hook_scan_4da9ec0 as *const () as usize,
            &ORIG_SCAN_4DA9EC0,
        )
    } {
        Ok(()) => crate::log::info!(
            target = format_args!("{SCAN_4DA9EC0_RVA:#x}"),
            "title code: AVX2 128B vptest sparse scan installed (STRATA_FAST_SCAN_4DA9EC0=1)"
        ),
        Err(e) => crate::log::warn!("title code: 0x4da9ec0 AVX2 scan skipped: {e}"),
    }
}

#[inline(always)]
fn fast_tanf_core(x: f32) -> f32 {
    const INV_HALF_PI: f64 = 0.636_619_772_367_581_4;
    const HALF_PI_HI: f64 = 1.570_796_326_734_125_6;
    const HALF_PI_LO: f64 = 6.077_100_506_506_192e-11;

    let xd = x as f64;
    let kf = (xd * INV_HALF_PI).round();
    let k = kf as i64;
    let r = (xd - kf * HALF_PI_HI) - kf * HALF_PI_LO;
    let r2 = r * r;
    // PadÃ© [7/6] rational for tan(r) on [-pi/4, pi/4]: max rel error < 2e-12 (< 0.5 ULP f32).
    let num = r * (135_135.0 + r2 * (-17_325.0 + r2 * (378.0 - r2)));
    let den = 135_135.0 + r2 * (-62_370.0 + r2 * (3_150.0 - 28.0 * r2));
    if (k & 1) == 0 {
        (num / den) as f32
    } else {
        (-den / num) as f32
    }
}

extern "C" fn hook_fast_tanf(x: f32) -> f32 {
    if x.is_finite() && x.abs() <= 1.0e5 {
        fast_tanf_core(x)
    } else {
        // SAFETY: the CRT `tanf` read from the IAT at install.
        let orig: extern "C" fn(f32) -> f32 =
            unsafe { std::mem::transmute(ORIG_TANF.load(Ordering::Acquire)) };
        orig(x)
    }
}

/// `0x5f40840`: `jmp qword ptr [rip + 0x853eca]`, the `tanf` thunk through `TANF_IAT_RVA`.
const TANF_THUNK_RVA: usize = 0x05f4_0840;
const TANF_THUNK: [u8; 6] = [0xFF, 0x25, 0xCA, 0x3E, 0x85, 0x00];

fn install_fast_tanf(base: usize) {
    // SAFETY: mapped retail title image before any title thread runs.
    let jmp_check = unsafe {
        std::slice::from_raw_parts((base + TANF_THUNK_RVA) as *const u8, TANF_THUNK.len())
    };
    if jmp_check != TANF_THUNK {
        crate::log::warn!("title code: fast tanf skipped (0x5f40840 thunk mismatch)");
        return;
    }
    let iat_addr = base + TANF_IAT_RVA;
    // SAFETY: the bound IAT slot of the verified image.
    let old_ptr = unsafe { (iat_addr as *const usize).read_unaligned() };
    if old_ptr == 0 {
        crate::log::warn!("title code: fast tanf skipped (null IAT slot)");
        return;
    }
    ORIG_TANF.store(old_ptr, Ordering::Release);
    let old_bytes = old_ptr.to_le_bytes();
    let new_bytes = (hook_fast_tanf as *const () as usize).to_le_bytes();
    // SAFETY: an 8-byte pointer slot compared before the write; no title thread runs yet.
    match unsafe { crate::detour::patch(iat_addr, &old_bytes, &new_bytes) } {
        Ok(()) => crate::log::info!(
            iat = format_args!("{TANF_IAT_RVA:#x}"),
            "title code: PadÃ© [7/6] fast tanf installed (STRATA_FAST_TANF=1)"
        ),
        Err(e) => crate::log::warn!("title code: fast tanf IAT patch failed: {e}"),
    }
}

/// Installs the guest engine micro-architectural optimizations on the
/// byte-verified retail Scarlett build. The four proven bit-exact levers
/// (`STRATA_PSO_CACHE`, `STRATA_CAS_TO_LOCK_ADD`, `STRATA_DIV4_PATCH`,
/// `STRATA_FAST_SCAN_4DA9EC0`) default ON with `=0` opt-out; `STRATA_FAST_TANF`
/// and the other unpromoted levers stay default OFF. Call after every other
/// hook is placed and before any title thread runs.
pub fn install(blake3_hex: &str, base: usize, info: &crate::image::ImageInfo) {
    let cfg = LeverConfig::from_lookup(|name| std::env::var(name).ok());
    PSO_CACHE_VERIFY.store(cfg.pso_verify, Ordering::Release);
    crate::log::info!(
        "title code: STRATA_PSO_CACHE={} STRATA_PSO_CACHE_VERIFY={} STRATA_CAS_TO_LOCK_ADD={} \
         STRATA_RT_COLLECTOR_PREFETCH={} STRATA_FAST_SCAN_4D9D9F0={} STRATA_FAST_SCAN_4DA9EC0={} \
         STRATA_DIV4_PATCH={} STRATA_FAST_TANF={}",
        u8::from(cfg.pso_on),
        u8::from(cfg.pso_verify),
        u8::from(cfg.cas_on),
        u8::from(cfg.rt_prefetch_on),
        u8::from(cfg.priority_scan_on),
        u8::from(cfg.scan_on),
        u8::from(cfg.div4_on),
        u8::from(cfg.tanf_on),
    );
    if !cfg.any_enabled() {
        return;
    }
    if blake3_hex != TITLE_IMAGE_BLAKE3 {
        crate::log::warn!("title code: unknown title hash; skipping guest engine optimizations");
        return;
    }

    TITLE_BASE.store(base, Ordering::Release);

    if cfg.pso_on {
        install_pso_cache(base);
    }
    if cfg.cas_on {
        install_cas_to_lock_add(base, info);
    }
    if cfg.div4_on {
        install_div4_patch(base);
    }
    if cfg.tanf_on {
        install_fast_tanf(base);
    }
    if cfg.scan_on {
        install_fast_scan_4da9ec0(base);
    }
    if cfg.rt_prefetch_on {
        rt_collector::install(base, info);
    }
    if cfg.priority_scan_on {
        priority_scan::install(base, info);
    }
}

// x86-decoder-begin
/// Minimal x86-64 (64-bit mode) instruction length decoder.
///
/// This crate has no `iced-x86`, so the interior-branch proof the
/// patches above rely on decodes with this instead: lengths, the lock and
/// REX prefixes, the opcode map and byte, where the ModRM byte and the
/// immediate lie, and the target of a direct near branch or call
/// (`jcc`/`jmp`/`call` rel8/rel32, `loop*`/`jrcxz`). Byte-for-byte parity
/// with `iced-x86` 1.22 on every `.pdata` function of the retail image was
/// checked offline (Wave 9I). `None` is an invalid or truncated instruction.
#[cfg_attr(not(test), allow(dead_code))]
mod x86 {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Insn {
        pub len: usize,
        pub lock: bool,
        /// The REX byte in effect (0 without one).
        pub rex: u8,
        /// 0: one-byte map, 1: `0F`, 2: `0F 38`, 3: `0F 3A` (also the VEX/EVEX map).
        pub map: u8,
        pub vex: bool,
        pub opcode: u8,
        /// Offset of the ModRM byte, if the instruction has one.
        pub modrm_at: Option<usize>,
        /// Offset and size of the immediate (or relative displacement).
        pub imm_at: usize,
        pub imm_len: usize,
        /// Target of a direct near branch or call.
        pub target: Option<u64>,
    }

    impl Insn {
        pub fn modrm(&self, code: &[u8]) -> Option<u8> {
            self.modrm_at.map(|at| code[at])
        }

        /// The memory operand as `(base, index, scale, disp)` register
        /// numbers (`0..16`, `None` for none; base 16 means RIP).
        pub fn memory(&self, code: &[u8]) -> Option<(Option<u8>, Option<u8>, u8, i64)> {
            let at = self.modrm_at?;
            let modrm = code[at];
            let (md, rm) = (modrm >> 6, modrm & 7);
            if md == 3 {
                return None;
            }
            let rex_b = (self.rex & 1) << 3;
            let rex_x = (self.rex & 2) << 2;
            let mut p = at + 1;
            let (mut base, mut index, mut scale) = (Some(rm | rex_b), None, 1u8);
            if rm == 4 {
                let sib = code[p];
                p += 1;
                scale = 1 << (sib >> 6);
                let idx = ((sib >> 3) & 7) | rex_x;
                index = (idx != 4).then_some(idx);
                base = if sib & 7 == 5 && md == 0 {
                    None
                } else {
                    Some((sib & 7) | rex_b)
                };
            } else if rm == 5 && md == 0 {
                base = Some(16);
            }
            let disp = match md {
                1 => i64::from(code[p] as i8),
                2 => i64::from(i32::from_le_bytes(code[p..p + 4].try_into().ok()?)),
                _ if base.is_none() || base == Some(16) => {
                    i64::from(i32::from_le_bytes(code[p..p + 4].try_into().ok()?))
                }
                _ => 0,
            };
            Some((base, index, scale, disp))
        }

        /// The immediate, sign-extended.
        pub fn imm(&self, code: &[u8]) -> i64 {
            let b = &code[self.imm_at..self.imm_at + self.imm_len];
            match self.imm_len {
                1 => i64::from(b[0] as i8),
                2 => i64::from(i16::from_le_bytes([b[0], b[1]])),
                4 => i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                8 => i64::from_le_bytes(b.try_into().unwrap_or([0; 8])),
                _ => 0,
            }
        }
    }

    /// Size of the ModRM operand bytes (ModRM, SIB, displacement) at `at`.
    fn modrm_len(code: &[u8], at: usize) -> Option<usize> {
        let modrm = *code.get(at)?;
        let (md, rm) = (modrm >> 6, modrm & 7);
        if md == 3 {
            return Some(1);
        }
        let mut n = 1;
        if rm == 4 {
            let sib = *code.get(at + 1)?;
            n += 1;
            if md == 0 && sib & 7 == 5 {
                n += 4;
            }
        } else if md == 0 && rm == 5 {
            n += 4;
        }
        n += match md {
            1 => 1,
            2 => 4,
            _ => 0,
        };
        Some(n)
    }

    /// One-byte map: (has ModRM, immediate kind). Immediate kinds:
    /// 0 none, 1 imm8, 2 imm16/32 (by operand size), 3 imm16, 4 rel8,
    /// 5 rel32, 6 moffs, 7 imm16+imm8, 8 imm16/32/64 (`mov r, imm`),
    /// 9 group-dependent (F6/F7: imm only for /0 and /1), 255 invalid.
    fn one_byte(op: u8) -> (bool, u8) {
        match op {
            0x00..=0x3f => match op & 7 {
                0..=3 => (true, 0),
                4 => (false, 1),
                5 => (false, 2),
                // 06/07/0E/16/17/1E/1F/27/2F/37/3F: invalid in 64-bit mode
                // (the prefixes and 0F never get here).
                _ => (false, 255),
            },
            0x50..=0x5f => (false, 0),
            0x60..=0x62 => (false, 255),
            0x63 => (true, 0),
            0x68 => (false, 2),
            0x69 => (true, 2),
            0x6a => (false, 1),
            0x6b => (true, 1),
            0x6c..=0x6f => (false, 0),
            0x70..=0x7f => (false, 4),
            0x80 | 0x83 => (true, 1),
            0x81 => (true, 2),
            0x82 => (false, 255),
            0x84..=0x8f => (true, 0),
            0x90..=0x99 | 0x9b..=0x9f => (false, 0),
            0x9a => (false, 255),
            0xa0..=0xa3 => (false, 6),
            0xa4..=0xa7 | 0xaa..=0xaf => (false, 0),
            0xa8 => (false, 1),
            0xa9 => (false, 2),
            0xb0..=0xb7 => (false, 1),
            0xb8..=0xbf => (false, 8),
            0xc0 | 0xc1 => (true, 1),
            0xc2 => (false, 3),
            0xc3 => (false, 0),
            0xc6 => (true, 1),
            0xc7 => (true, 2),
            0xc8 => (false, 7),
            0xc9 | 0xcb | 0xcc | 0xcf => (false, 0),
            0xca => (false, 3),
            0xcd => (false, 1),
            0xd0..=0xd3 => (true, 0),
            0xd7 => (false, 0),
            0xd8..=0xdf => (true, 0),
            0xe0..=0xe3 => (false, 4),
            0xe4..=0xe7 => (false, 1),
            0xe8 | 0xe9 => (false, 5),
            0xeb => (false, 4),
            0xec..=0xef => (false, 0),
            0xf1 | 0xf4 | 0xf5 | 0xf8..=0xfd => (false, 0),
            0xf6 | 0xf7 => (true, 9),
            0xfe | 0xff => (true, 0),
            _ => (false, 255),
        }
    }

    /// `0F` map: (has ModRM, immediate kind) as [`one_byte`].
    fn two_byte(op: u8) -> (bool, u8) {
        match op {
            0x00..=0x03 | 0x0d | 0x10..=0x1f | 0x20..=0x23 | 0x28..=0x2f => (true, 0),
            0x05..=0x09 | 0x0b | 0x0e | 0x30..=0x35 | 0x37 | 0x77 => (false, 0),
            0x0f => (true, 1),
            0x40..=0x6f | 0x74..=0x76 | 0x78..=0x79 | 0x7c..=0x7f => (true, 0),
            0x70..=0x73 => (true, 1),
            0x80..=0x8f => (false, 5),
            0x90..=0x9f => (true, 0),
            0xa0..=0xa2 | 0xa8..=0xaa => (false, 0),
            0xa3 | 0xa5 | 0xab | 0xad..=0xaf => (true, 0),
            0xa4 | 0xac | 0xba => (true, 1),
            0xb0..=0xb9 | 0xbb..=0xbf => (true, 0),
            0xc0 | 0xc1 | 0xc3 | 0xc7 => (true, 0),
            0xc2 | 0xc4..=0xc6 => (true, 1),
            0xc8..=0xcf => (false, 0),
            0xd0..=0xff => (true, 0),
            _ => (false, 255),
        }
    }

    fn is_legacy_prefix(b: u8) -> bool {
        matches!(
            b,
            0xf0 | 0xf2 | 0xf3 | 0x2e | 0x36 | 0x3e | 0x26 | 0x64 | 0x65 | 0x66 | 0x67
        )
    }

    /// Decodes the instruction at the start of `code`, which lies at `ip`.
    pub fn decode(code: &[u8], ip: u64) -> Option<Insn> {
        let code = &code[..code.len().min(15)];
        let mut p = 0usize;
        let (mut lock, mut opsize, mut addr32, mut rep) = (false, false, false, 0u8);
        let mut rex = 0u8;
        loop {
            let b = *code.get(p)?;
            if is_legacy_prefix(b) {
                match b {
                    0xf0 => lock = true,
                    0x66 => opsize = true,
                    0x67 => addr32 = true,
                    0xf2 | 0xf3 => rep = b,
                    _ => {}
                }
                // A REX before a legacy prefix is ignored.
                rex = 0;
                p += 1;
            } else if b & 0xf0 == 0x40 {
                rex = b;
                p += 1;
            } else {
                break;
            }
        }
        let rex_w = rex & 8 != 0;
        let op0 = *code.get(p)?;
        p += 1;
        let mut insn = Insn {
            len: 0,
            lock,
            rex,
            map: 0,
            vex: false,
            opcode: op0,
            modrm_at: None,
            imm_at: 0,
            imm_len: 0,
            target: None,
        };

        // VEX (C4/C5), EVEX (62) and XOP (8F with map >= 8).
        let xop = op0 == 0x8f && code.get(p).is_some_and(|&b| b & 0x1f >= 8);
        if matches!(op0, 0xc4 | 0xc5 | 0x62) || xop {
            if lock || opsize || rep != 0 || rex != 0 {
                return None;
            }
            let map = match op0 {
                0xc5 => {
                    p += 1;
                    1u8
                }
                0x62 => {
                    let p0 = *code.get(p)?;
                    let p1 = *code.get(p + 1)?;
                    if p1 & 4 == 0 {
                        return None;
                    }
                    p += 3;
                    let map = p0 & 7;
                    // Maps 5/6 (AVX512-FP16) are not decoded: no console CPU has them.
                    if !matches!(map, 1..=3) || p0 & 8 != 0 {
                        return None;
                    }
                    map
                }
                0xc4 => {
                    let map = *code.get(p)? & 0x1f;
                    if !(1..=3).contains(&map) {
                        return None;
                    }
                    p += 2;
                    map
                }
                _ => {
                    let map = *code.get(p)? & 0x1f;
                    if !(8..=10).contains(&map) {
                        return None;
                    }
                    p += 2;
                    map
                }
            };
            let op = *code.get(p)?;
            p += 1;
            insn.vex = true;
            insn.map = map;
            insn.opcode = op;
            let has_modrm = !(map == 1 && op == 0x77);
            if has_modrm {
                insn.modrm_at = Some(p);
                p += modrm_len(code, p)?;
            }
            let imm = match map {
                1 if matches!(op, 0x70..=0x73 | 0xc2 | 0xc4..=0xc6) => 1,
                3 | 8 => 1,
                10 => 4,
                _ => 0,
            };
            insn.imm_at = p;
            insn.imm_len = imm;
            p += imm;
            if p > code.len() {
                return None;
            }
            insn.len = p;
            return Some(insn);
        }

        let (has_modrm, kind) = if op0 == 0x0f {
            let op1 = *code.get(p)?;
            p += 1;
            match op1 {
                0x38 => {
                    insn.map = 2;
                    insn.opcode = *code.get(p)?;
                    p += 1;
                    (true, 0)
                }
                0x3a => {
                    insn.map = 3;
                    insn.opcode = *code.get(p)?;
                    p += 1;
                    (true, 1)
                }
                _ => {
                    insn.map = 1;
                    insn.opcode = op1;
                    let (m, mut k) = two_byte(op1);
                    // SSE4a `extrq`/`insertq` with immediates.
                    if op1 == 0x78 && (opsize || rep == 0xf2) {
                        k = 10;
                    }
                    (m, k)
                }
            }
        } else {
            one_byte(op0)
        };
        if kind == 255 {
            return None;
        }
        if has_modrm {
            insn.modrm_at = Some(p);
            // `mov Sreg` names only six segment registers.
            if insn.map == 0 && matches!(op0, 0x8c | 0x8e) && (*code.get(p)? >> 3) & 7 > 5 {
                return None;
            }
            p += modrm_len(code, p)?;
        }
        let imm = match kind {
            0 => 0,
            1 | 4 => 1,
            2 => {
                if opsize && !rex_w {
                    2
                } else {
                    4
                }
            }
            3 => 2,
            5 => 4,
            6 => {
                if addr32 {
                    4
                } else {
                    8
                }
            }
            7 => 3,
            8 => {
                if rex_w {
                    8
                } else if opsize {
                    2
                } else {
                    4
                }
            }
            9 => {
                let reg = (code.get(insn.modrm_at?)? >> 3) & 7;
                match (reg, op0) {
                    (0 | 1, 0xf6) => 1,
                    (0 | 1, _) => {
                        if opsize && !rex_w {
                            2
                        } else {
                            4
                        }
                    }
                    _ => 0,
                }
            }
            10 => 2,
            _ => return None,
        };
        insn.imm_at = p;
        insn.imm_len = imm;
        p += imm;
        if p > code.len() {
            return None;
        }
        insn.len = p;
        if kind == 4 || kind == 5 {
            insn.target = Some(
                ip.wrapping_add(p as u64)
                    .wrapping_add(insn.imm(code) as u64),
            );
        }
        Some(insn)
    }
}
// x86-decoder-end

/// The few kernel32 calls the tests need itself.
#[cfg(test)]
#[allow(non_snake_case, clippy::upper_case_acronyms)]
mod win32 {
    use std::ffi::c_void;

    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_EXECUTE_READ: u32 = 0x20;
    pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn VirtualAlloc(
            address: *const c_void,
            size: usize,
            kind: u32,
            protect: u32,
        ) -> *mut c_void;
        pub fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
        pub fn VirtualProtect(
            address: *const c_void,
            size: usize,
            protect: u32,
            old: *mut u32,
        ) -> i32;
        pub fn FlushInstructionCache(
            process: *mut c_void,
            address: *const c_void,
            size: usize,
        ) -> i32;
        pub fn GetCurrentProcess() -> *mut c_void;
    }
}

/// Maps a retail image file the way the loader lays it out (tests only).
#[cfg(test)]
fn map_image_for_test(raw: &[u8]) -> (crate::image::ImageInfo, Vec<u8>) {
    let info = crate::image::ImageInfo::parse(raw).expect("parse original image");
    let mut mapped = vec![0; info.size_of_image as usize];
    for section in &info.sections {
        let start = section.rva as usize;
        let from = section.file_offset as usize;
        let len = (section.file_size as usize).min(section.virtual_size as usize);
        mapped[start..start + len].copy_from_slice(&raw[from..from + len]);
    }
    (info, mapped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicPtr, AtomicU16, AtomicU32};

    #[test]
    fn repeated_pso_hits_protect_the_recent_way_and_check_generation() {
        let mut cache = PsoCache::new();
        let key = PsoKey {
            prog_hash: 1,
            blend_hash: 2,
            ds_hash: 3,
            rs_hash: 4,
            tail_hi: 5,
            tail_lo_gen: 1 << 24,
        };
        // Generation bits do not participate in set selection.
        let newer = PsoKey {
            tail_lo_gen: 2 << 24,
            ..key
        };
        let newest = PsoKey {
            tail_lo_gen: 3 << 24,
            ..key
        };
        let set = key.set_index();
        assert_eq!(set, newer.set_index());
        cache.insert(set, &key, 11);
        cache.insert(set, &newer, 22);
        assert_eq!(cache.lookup(set, &newer), 22);
        assert_eq!(cache.lookup(set, &key), 11);
        assert_eq!(cache.lookup(set, &key), 11);
        cache.insert(set, &newest, 33);
        assert_eq!(cache.lookup(set, &newer), 0);
        assert_eq!(cache.lookup(set, &newest), 33);
        assert_eq!(cache.lookup(set, &key), 11);
    }

    #[repr(C)]
    struct MockProg {
        _pad0: u64,
        prog8: *const u8,
        _pad1: [u8; 0x58],
        hash: u64,
    }

    #[repr(C)]
    struct MockState {
        _hdr: u64,
        content_hash: u64,
    }

    #[repr(C)]
    struct MockDesc {
        prog: *const u8,
        extra: *const u8,
        blend_slot: u16,
        ds_slot: u16,
        rs_slot: u8,
        b15: u8,
        b16: u8,
        b17: u8,
        rtv_and_dsv: [u8; 8],
    }

    const _: () = {
        assert!(std::mem::offset_of!(MockProg, prog8) == 0x08);
        assert!(std::mem::offset_of!(MockProg, hash) == 0x68);
        assert!(std::mem::offset_of!(MockState, content_hash) == 0x08);
        assert!(std::mem::offset_of!(MockDesc, blend_slot) == 0x10);
        assert!(std::mem::offset_of!(MockDesc, ds_slot) == 0x12);
        assert!(std::mem::offset_of!(MockDesc, rs_slot) == 0x14);
        assert!(std::mem::offset_of!(MockDesc, rtv_and_dsv) == 0x18);
        assert!(std::mem::size_of::<MockDesc>() == 0x20);
    };

    fn run_prod_lookup(
        tables: &GuestPsoTables,
        pso_gen: &AtomicU64,
        was_nonempty: &AtomicBool,
        cache: &mut PsoCache,
        desc: &MockDesc,
        orig: impl FnOnce(*const u8, u8) -> usize,
    ) -> usize {
        run_prod_lookup_opts(tables, pso_gen, was_nonempty, false, cache, desc, 0, orig)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prod_lookup_opts(
        tables: &GuestPsoTables,
        pso_gen: &AtomicU64,
        was_nonempty: &AtomicBool,
        verify_parity: bool,
        cache: &mut PsoCache,
        desc: &MockDesc,
        sync_compile: u8,
        orig: impl FnOnce(*const u8, u8) -> usize,
    ) -> usize {
        let desc_ptr = (desc as *const MockDesc).cast::<u8>();
        let mut access = cache;
        unsafe {
            pso_lookup_with(
                tables,
                pso_gen,
                was_nonempty,
                verify_parity,
                &mut access,
                desc_ptr,
                sync_compile,
                orig,
            )
        }
    }

    #[test]
    fn bit_exact_levers_default_on_and_fast_tanf_stays_off() {
        let from = |vars: &[(&str, &str)]| {
            LeverConfig::from_lookup(|name| {
                vars.iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| (*v).to_owned())
            })
        };

        let defaults = from(&[]);
        assert_eq!(
            defaults,
            LeverConfig {
                pso_on: true,
                pso_verify: false,
                cas_on: true,
                div4_on: true,
                tanf_on: false,
                scan_on: true,
                rt_prefetch_on: false,
                priority_scan_on: false,
            }
        );
        assert!(defaults.any_enabled());

        // Independent `=0` (and false/off/no) opt-outs disable each default-ON lever.
        let all_off = from(&[
            ("STRATA_PSO_CACHE", "0"),
            ("STRATA_CAS_TO_LOCK_ADD", "off"),
            ("STRATA_DIV4_PATCH", "false"),
            ("STRATA_FAST_SCAN_4DA9EC0", " no "),
        ]);
        assert!(!all_off.pso_on);
        assert!(!all_off.cas_on);
        assert!(!all_off.div4_on);
        assert!(!all_off.scan_on);
        assert!(!all_off.tanf_on);
        assert!(!all_off.any_enabled());

        // Primary CAS var wins over alias; alias still disables when primary is unset.
        assert!(
            !from(&[
                ("STRATA_CAS_TO_LOCK_ADD", "0"),
                ("STRATA_RAGE_REFCOUNT_PATCH", "1")
            ])
            .cas_on
        );
        assert!(
            from(&[
                ("STRATA_CAS_TO_LOCK_ADD", "1"),
                ("STRATA_RAGE_REFCOUNT_PATCH", "0")
            ])
            .cas_on
        );
        assert!(!from(&[("STRATA_RAGE_REFCOUNT_PATCH", "0")]).cas_on);

        // STRATA_FAST_TANF ignores unparseable values and turns on only when explicitly opted in.
        assert!(!from(&[("STRATA_FAST_TANF", "auto")]).tanf_on);
        assert!(!from(&[("STRATA_FAST_TANF", "0")]).tanf_on);
        assert!(from(&[("STRATA_FAST_TANF", "1")]).tanf_on);
        assert!(from(&[("STRATA_FAST_TANF", " YES ")]).tanf_on);

        // Unparseable values on default-ON levers keep them ON; opt-in levers stay OFF.
        let unparseable = from(&[
            ("STRATA_PSO_CACHE", "auto"),
            ("STRATA_DIV4_PATCH", ""),
            ("STRATA_FAST_SCAN_4DA9EC0", "maybe"),
            ("STRATA_PSO_CACHE_VERIFY", "auto"),
            ("STRATA_RT_COLLECTOR_PREFETCH", "auto"),
            ("STRATA_FAST_SCAN_4D9D9F0", "auto"),
        ]);
        assert_eq!(unparseable, defaults);
    }

    #[test]
    fn unknown_hash_and_all_off_never_touch_the_image() {
        // A base of 1 would fault on any read: neither path may read it.
        let info = crate::image::ImageInfo {
            size_of_image: 0,
            sections: Vec::new(),
        };
        install("0000", 1, &info);
        assert_eq!(TITLE_BASE.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn lifo_state_slot_recycle_misses_and_returns_new_pso() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0xDEAD_BEE0);
        let ds_fallback = AtomicU16::new(0);

        let blend_a = MockState {
            _hdr: 0,
            content_hash: 0x1111_2222_3333_4444,
        };
        let blend_b = MockState {
            _hdr: 0,
            content_hash: 0xAAAA_BBBB_CCCC_DDDD,
        };
        let ds_a = MockState {
            _hdr: 0,
            content_hash: 0x5555_6666_7777_8888,
        };
        let rs_a = MockState {
            _hdr: 0,
            content_hash: 0x9999_0000_1111_2222,
        };
        let rs_b = MockState {
            _hdr: 0,
            content_hash: 0xCAFE_BABE_DEAD_F00D,
        };

        let blend_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
        let ds_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
        let rs_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
        blend_tbl[1].store(
            (&blend_a as *const MockState).cast::<u8>().cast_mut(),
            Ordering::Relaxed,
        );
        ds_tbl[2].store(
            (&ds_a as *const MockState).cast::<u8>().cast_mut(),
            Ordering::Relaxed,
        );
        rs_tbl[3].store(
            (&rs_a as *const MockState).cast::<u8>().cast_mut(),
            Ordering::Relaxed,
        );

        let prog = MockProg {
            _pad0: 0,
            prog8: std::ptr::null(),
            _pad1: [0; 0x58],
            hash: 0x7777_8888_9999_AAAA,
        };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: 1,
            ds_slot: 2,
            rs_slot: 3,
            b15: 0x12,
            b16: 0x34,
            b17: 0x56,
            rtv_and_dsv: [1, 2, 3, 4, 5, 6, 7, 1],
        };

        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr().cast(),
            ds_tbl: ds_tbl.as_ptr().cast(),
            rs_tbl: rs_tbl.as_ptr().cast(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();
        let calls = Cell::new(0usize);

        let p1 = run_prod_lookup(
            &tables,
            &pso_gen,
            &was_nonempty,
            &mut cache,
            &desc,
            |_, _| {
                calls.set(calls.get() + 1);
                0x1000
            },
        );
        assert_eq!(p1, 0x1000);
        assert_eq!(calls.get(), 1);

        let p2 = run_prod_lookup(
            &tables,
            &pso_gen,
            &was_nonempty,
            &mut cache,
            &desc,
            |_, _| {
                calls.set(calls.get() + 1);
                0x9999
            },
        );
        assert_eq!(p2, 0x1000);
        assert_eq!(calls.get(), 1);

        blend_tbl[1].store(
            (&blend_b as *const MockState).cast::<u8>().cast_mut(),
            Ordering::Relaxed,
        );
        let p3 = run_prod_lookup(
            &tables,
            &pso_gen,
            &was_nonempty,
            &mut cache,
            &desc,
            |_, _| {
                calls.set(calls.get() + 1);
                0x2000
            },
        );
        assert_eq!(
            p3, 0x2000,
            "LIFO blend slot reuse must NOT return stale PSO_A"
        );
        assert_eq!(calls.get(), 2);

        rs_tbl[3].store(
            (&rs_b as *const MockState).cast::<u8>().cast_mut(),
            Ordering::Relaxed,
        );
        let p4 = run_prod_lookup(
            &tables,
            &pso_gen,
            &was_nonempty,
            &mut cache,
            &desc,
            |_, _| {
                calls.set(calls.get() + 1);
                0x3000
            },
        );
        assert_eq!(
            p4, 0x3000,
            "LIFO rasterizer slot reuse must NOT return stale PSO"
        );
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn exact_scarlett_state_slot_bounds_delegate_without_oob_read() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0x1111_0000);
        let ds_fallback = AtomicU16::new((DS_TBL_CAP - 1) as u16);

        let blend = MockState {
            _hdr: 0,
            content_hash: 0x10,
        };
        let ds = MockState {
            _hdr: 0,
            content_hash: 0x20,
        };
        let rs = MockState {
            _hdr: 0,
            content_hash: 0x30,
        };
        let mut blend_tbl = vec![std::ptr::null::<u8>(); BLEND_TBL_CAP];
        let mut ds_tbl = vec![std::ptr::null::<u8>(); DS_TBL_CAP];
        let mut rs_tbl = vec![std::ptr::null::<u8>(); RS_TBL_CAP];
        blend_tbl[BLEND_TBL_CAP - 1] = (&blend as *const MockState).cast();
        ds_tbl[DS_TBL_CAP - 1] = (&ds as *const MockState).cast();
        rs_tbl[RS_TBL_CAP - 1] = (&rs as *const MockState).cast();

        let prog = MockProg {
            _pad0: 0,
            prog8: std::ptr::null(),
            _pad1: [0; 0x58],
            hash: 0x40,
        };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();

        // Exact max valid indices (511, 269, 77) cache cleanly.
        let max_valid = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: (BLEND_TBL_CAP - 1) as u16,
            ds_slot: (DS_TBL_CAP - 1) as u16,
            rs_slot: (RS_TBL_CAP - 1) as u8,
            b15: 0,
            b16: 0,
            b17: 0,
            rtv_and_dsv: [0, 0, 0, 0, 0, 0, 0, 1],
        };
        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &max_valid,
                |_, _| 0x4200
            ),
            0x4200
        );
        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &max_valid,
                |_, _| 0x9999
            ),
            0x4200
        );

        // Out-of-bounds indices (512, 270, 78, and fallback == 270) MUST return None from extract_key
        // and delegate directly to orig without touching OOB memory.
        let oob_blend = MockDesc {
            blend_slot: BLEND_TBL_CAP as u16,
            ..max_valid
        };
        let oob_ds = MockDesc {
            ds_slot: DS_TBL_CAP as u16,
            ..max_valid
        };
        let oob_rs = MockDesc {
            rs_slot: RS_TBL_CAP as u8,
            ..max_valid
        };
        for (i, d) in [&oob_blend, &oob_ds, &oob_rs].into_iter().enumerate() {
            assert!(
                unsafe { tables.extract_key((d as *const MockDesc).cast(), 1) }.is_none(),
                "case {i}"
            );
            assert_eq!(
                run_prod_lookup(
                    &tables,
                    &pso_gen,
                    &was_nonempty,
                    &mut cache,
                    d,
                    |_, _| 0x5000 + i
                ),
                0x5000 + i
            );
        }
        // Effective DS fallback slot == 270 (when desc[0x1f] == 0) must also be rejected before read!
        ds_fallback.store(DS_TBL_CAP as u16, Ordering::Relaxed);
        let oob_fb = MockDesc {
            rtv_and_dsv: [0; 8],
            ..max_valid
        };
        assert!(unsafe { tables.extract_key((&oob_fb as *const MockDesc).cast(), 1) }.is_none());
        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &oob_fb,
                |_, _| 0x6000
            ),
            0x6000
        );
    }

    #[test]
    fn teardown_generation_invalidates_even_under_table_address_aba_and_concurrent_miss() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0xABCD_0000);
        let ds_fallback = AtomicU16::new(0);

        let blend = MockState {
            _hdr: 0,
            content_hash: 0x101,
        };
        let ds = MockState {
            _hdr: 0,
            content_hash: 0x202,
        };
        let rs = MockState {
            _hdr: 0,
            content_hash: 0x303,
        };
        let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
        let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
        let rs_tbl = [(&rs as *const MockState).cast::<u8>()];

        let prog = MockProg {
            _pad0: 0,
            prog8: std::ptr::null(),
            _pad1: [0; 0x58],
            hash: 0x404,
        };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: 0,
            ds_slot: 0,
            rs_slot: 0,
            b15: 0x05,
            b16: 0x06,
            b17: 0x07,
            rtv_and_dsv: [0; 8],
        };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();

        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &desc,
                |_, _| 0xA001
            ),
            0xA001
        );

        bump_pso_gen(&pso_gen);
        bump_pso_gen(&pso_gen);
        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &desc,
                |_, _| 0xB002
            ),
            0xB002
        );

        bump_pso_gen(&pso_gen);
        let p3 = run_prod_lookup(
            &tables,
            &pso_gen,
            &was_nonempty,
            &mut cache,
            &desc,
            |_, _| {
                bump_pso_gen(&pso_gen);
                0xDEAD_F001
            },
        );
        assert_eq!(p3, 0xDEAD_F001);
        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &desc,
                |_, _| 0xC003
            ),
            0xC003
        );

        table_cap.store(0, Ordering::Relaxed);
        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &desc,
                |_, _| 0
            ),
            0
        );
        table_cap.store(1024, Ordering::Relaxed);
        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &desc,
                |_, _| 0xD004
            ),
            0xD004
        );
    }

    #[test]
    fn custom_vtx_decl_and_null_state_entries_delegate_without_caching() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0x1234_0000);
        let ds_fallback = AtomicU16::new(0);

        let blend = MockState {
            _hdr: 0,
            content_hash: 0x11,
        };
        let ds = MockState {
            _hdr: 0,
            content_hash: 0x22,
        };
        let rs = MockState {
            _hdr: 0,
            content_hash: 0x33,
        };
        let blend_tbl = [AtomicPtr::new(
            (&blend as *const MockState).cast::<u8>().cast_mut(),
        )];
        let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
        let rs_tbl = [(&rs as *const MockState).cast::<u8>()];

        let mut prog8_buf = [0u8; 0x60];
        prog8_buf[0x56] = 0x00;
        let prog = MockProg {
            _pad0: 0,
            prog8: prog8_buf.as_ptr(),
            _pad1: [0; 0x58],
            hash: 0x44,
        };
        let extra_dummy: u64 = 1;
        let mut desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: (&extra_dummy as *const u64).cast(),
            blend_slot: 0,
            ds_slot: 0,
            rs_slot: 0,
            b15: 0x81,
            b16: 0x02,
            b17: 0x03,
            rtv_and_dsv: [0, 0, 0, 0, 0, 0, 0, 1],
        };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr().cast(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();
        let calls = Cell::new(0usize);

        for expected in [0x5001, 0x5002] {
            let p = run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &desc,
                |_, _| {
                    calls.set(calls.get() + 1);
                    expected
                },
            );
            assert_eq!(p, expected);
        }
        assert_eq!(calls.get(), 2);

        desc.extra = std::ptr::null();
        blend_tbl[0].store(std::ptr::null_mut(), Ordering::Relaxed);
        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &desc,
                |_, _| {
                    calls.set(calls.get() + 1);
                    0x6001
                }
            ),
            0x6001
        );
        assert_eq!(calls.get(), 3);

        blend_tbl[0].store(
            (&blend as *const MockState).cast::<u8>().cast_mut(),
            Ordering::Relaxed,
        );
        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &desc,
                |_, _| {
                    calls.set(calls.get() + 1);
                    0x7001
                }
            ),
            0x7001
        );
        assert_eq!(calls.get(), 4);
        desc.b15 = 0x01;
        assert_eq!(
            run_prod_lookup(
                &tables,
                &pso_gen,
                &was_nonempty,
                &mut cache,
                &desc,
                |_, _| {
                    calls.set(calls.get() + 1);
                    0x9999
                }
            ),
            0x7001
        );
        assert_eq!(calls.get(), 4);
    }

    fn decode_all(code: &[u8], ip: u64) -> Vec<(u64, x86::Insn)> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < code.len() {
            let ins = x86::decode(&code[pos..], ip + pos as u64).unwrap_or_else(|| {
                panic!(
                    "invalid instruction at {:#x}: {:02x?}",
                    ip + pos as u64,
                    &code[pos..]
                )
            });
            out.push((ip + pos as u64, ins));
            pos += ins.len;
        }
        out
    }

    /// `nop`, `xchg ax, ax` (`66 90`) or `nop r/m` (`0F 1F /0`).
    fn is_nop(ins: &x86::Insn) -> bool {
        (ins.map == 0 && ins.opcode == 0x90 && ins.rex & 1 == 0)
            || (ins.map == 1 && ins.opcode == 0x1f)
    }

    #[test]
    fn decoder_reads_the_templates_it_guards() {
        // `lock cmpxchg [r13+0x00], edx` with a REX.B prefix.
        let c = x86::decode(&[0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00], 0).unwrap();
        assert_eq!((c.len, c.lock, c.map, c.opcode), (6, true, 1, 0xB1));
        assert_eq!(
            c.memory(&[0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00]),
            Some((Some(13), None, 1, 0))
        );
        // `jne -0x13`, `call rel32`, `jbe rel32`, `jmp rel8`, `loop`.
        assert_eq!(
            x86::decode(&[0x75, 0xED], 0x100).unwrap().target,
            Some(0x100 + 2 - 0x13)
        );
        assert_eq!(
            x86::decode(&[0xE8, 0x10, 0, 0, 0], 0x100).unwrap().target,
            Some(0x115)
        );
        assert_eq!(
            x86::decode(&[0x0F, 0x86, 0xF0, 0xFF, 0xFF, 0xFF], 0x100)
                .unwrap()
                .target,
            Some(0xF6)
        );
        assert_eq!(x86::decode(&[0xEB, 0x00], 0x10).unwrap().target, Some(0x12));
        assert_eq!(x86::decode(&[0xE2, 0xFE], 0x10).unwrap().target, Some(0x10));
        // Not branches: `jmp [rip+0]`, `ret`, `mov rax, imm64`.
        assert_eq!(
            x86::decode(&[0xFF, 0x25, 0, 0, 0, 0], 0).unwrap().target,
            None
        );
        assert_eq!(x86::decode(&[0xFF, 0x25, 0, 0, 0, 0], 0).unwrap().len, 6);
        assert_eq!(
            x86::decode(&[0x48, 0xB8, 1, 2, 3, 4, 5, 6, 7, 8], 0)
                .unwrap()
                .len,
            10
        );
        // Lengths: SIB+disp8, rip-rel, 66-prefixed imm16, F6 /0 vs /2, VEX/EVEX.
        assert_eq!(
            x86::decode(&[0x48, 0x8B, 0x44, 0x24, 0x20], 0).unwrap().len,
            5
        );
        assert_eq!(
            x86::decode(&[0x48, 0x8B, 0x05, 0, 0, 0, 0], 0).unwrap().len,
            7
        );
        assert_eq!(
            x86::decode(&[0x66, 0x81, 0xC1, 0x34, 0x12], 0).unwrap().len,
            5
        );
        assert_eq!(x86::decode(&[0xF6, 0xC1, 0x01], 0).unwrap().len, 3);
        assert_eq!(x86::decode(&[0xF6, 0xD1], 0).unwrap().len, 2);
        assert_eq!(x86::decode(&[0xC5, 0xF8, 0x77], 0).unwrap().len, 3);
        assert_eq!(
            x86::decode(&[0xC4, 0xE3, 0x7D, 0x18, 0xC1, 0x01], 0)
                .unwrap()
                .len,
            6
        );
        assert_eq!(
            x86::decode(&[0x62, 0xF1, 0x7C, 0x48, 0x10, 0x44, 0x24, 0x01], 0)
                .unwrap()
                .len,
            8
        );
        assert_eq!(
            x86::decode(&[0x0F, 0x18, 0x4C, 0xF7, 0x60], 0).unwrap().len,
            5
        );
        // Invalid in 64-bit mode, `mov Sreg` past gs, and truncation.
        assert_eq!(x86::decode(&[0x06], 0), None);
        assert_eq!(x86::decode(&[0x8E, 0xB2], 0), None);
        assert_eq!(x86::decode(&[0xE8, 0x10, 0], 0), None);
        assert_eq!(x86::decode(&[0x66; 15], 0), None);
    }

    #[test]
    fn all_44_cas_sites_decode_cleanly_and_match_verified_templates() {
        assert_eq!(CAS_SITES.len(), 44);
        let (mut add_n, mut xadd_n, mut nocmp_n) = (0usize, 0usize, 0usize);
        for site in &CAS_SITES {
            let at = site.lea_rva;
            assert_eq!(
                site.expected.len(),
                site.patch.len(),
                "len mismatch at {at:#x}"
            );
            assert!(site.delta == 0x0400_0000 || site.delta == -0x0400_0000);
            let span = site.span_rva as u64;
            // Decode expected span and verify it contains lock cmpxchg + jne.
            let exp = decode_all(site.expected, span);
            let exp_bytes = |ip: u64| &site.expected[(ip - span) as usize..];
            let &(cmpxchg_ip, cmpxchg) = exp
                .iter()
                .find(|(_, i)| i.map == 1 && i.opcode == 0xB1 && i.lock)
                .expect("expected lock cmpxchg");
            let &(lea_ip, lea) = exp
                .iter()
                .find(|(ip, i)| i.map == 0 && i.opcode == 0x8D && *ip == site.lea_rva as u64)
                .expect("expected lea at lea_rva");
            let &(_, jne) = exp.last().unwrap();
            assert_eq!((jne.map, jne.opcode), (0, 0x75), "jne at {at:#x}");
            assert_eq!(
                jne.target,
                Some(site.lea_rva as u64),
                "jne must jump back to lea_rva at {at:#x}"
            );
            let cmpxchg_mem = cmpxchg.memory(exp_bytes(cmpxchg_ip)).unwrap();
            let lea_mem = lea.memory(exp_bytes(lea_ip)).unwrap();
            let lea_dst = ((lea.modrm(exp_bytes(lea_ip)).unwrap() >> 3) & 7) | ((lea.rex & 4) << 1);

            // Decode synthesized patch and verify exact template + trailing NOPs only!
            let pat = decode_all(site.patch, span);
            let pat_bytes = |ip: u64| &site.patch[(ip - span) as usize..];
            let reg = |(ip, i): (u64, x86::Insn)| {
                ((i.modrm(pat_bytes(ip)).unwrap() >> 3) & 7) | ((i.rex & 4) << 1)
            };
            let atomic = match site.kind {
                CasPatchKind::DirectAdd => {
                    add_n += 1;
                    let (ip, add) = pat[0];
                    assert_eq!(
                        (add.map, add.opcode, add.lock),
                        (0, 0x81, true),
                        "lock add at {at:#x}"
                    );
                    assert_eq!(reg(pat[0]), 0, "/0 = add at {at:#x}");
                    assert_eq!(add.imm_len, 4);
                    assert_eq!(add.imm(pat_bytes(ip)) as i32, site.delta);
                    assert!(
                        pat[1..].iter().all(|(_, i)| is_nop(i)),
                        "trailing nops at {at:#x}"
                    );
                    pat[0]
                }
                CasPatchKind::XaddFull | CasPatchKind::XaddNoCmp => {
                    let (ip0, mov) = pat[0];
                    assert_eq!(
                        (mov.map, mov.opcode, mov.rex),
                        (0, 0xB8, 0),
                        "mov eax, imm32 at {at:#x}"
                    );
                    assert_eq!(mov.imm(pat_bytes(ip0)) as i32, site.delta);
                    let (_, xadd) = pat[1];
                    assert_eq!(
                        (xadd.map, xadd.opcode, xadd.lock),
                        (1, 0xC1, true),
                        "lock xadd at {at:#x}"
                    );
                    assert_eq!(reg(pat[1]), 0, "xadd source eax at {at:#x}");
                    let (ip2, mov_ecx) = pat[2];
                    assert_eq!((mov_ecx.map, mov_ecx.opcode, mov_ecx.rex), (0, 0x89, 0));
                    assert_eq!(
                        mov_ecx.modrm(pat_bytes(ip2)),
                        Some(0xC1),
                        "mov ecx, eax at {at:#x}"
                    );
                    let (ip3, pat_lea) = pat[3];
                    assert_eq!((pat_lea.map, pat_lea.opcode), (0, 0x8D));
                    assert_eq!(reg(pat[3]), lea_dst, "lea dst reg mismatch at {at:#x}");
                    assert_eq!(
                        pat_lea.memory(pat_bytes(ip3)),
                        Some(lea_mem),
                        "lea operand mismatch at {at:#x}"
                    );
                    let nops_from = if site.kind == CasPatchKind::XaddFull {
                        xadd_n += 1;
                        let (ip4, cmp) = pat[4];
                        assert_eq!((cmp.map, cmp.opcode, cmp.rex), (0, 0x39, 0));
                        assert_eq!(
                            cmp.modrm(pat_bytes(ip4)),
                            Some(0xC1),
                            "cmp ecx, eax at {at:#x}"
                        );
                        5
                    } else {
                        nocmp_n += 1;
                        assert_eq!(site.lea_rva, 0x0325_B229);
                        4
                    };
                    assert!(
                        pat[nops_from..].iter().all(|(_, i)| is_nop(i)),
                        "trailing nops at {at:#x}"
                    );
                    pat[1]
                }
            };
            // The patched atomic addresses exactly the cmpxchg's memory operand.
            let (ip, ins) = atomic;
            assert_eq!(
                ins.memory(pat_bytes(ip)),
                Some(cmpxchg_mem),
                "mem operand mismatch at {at:#x}"
            );
        }
        assert_eq!((add_n, xadd_n, nocmp_n), (12, 31, 1));
    }

    #[test]
    fn sync_compile_bypasses_pso_cache_and_verify_mode_detects_parity() {
        let table_cap = AtomicU32::new(64);
        let table_ptr = AtomicUsize::new(0x1000_0000);
        let ds_fallback = AtomicU16::new(0);
        let blend = MockState {
            _hdr: 0,
            content_hash: 0xAA,
        };
        let ds = MockState {
            _hdr: 0,
            content_hash: 0xBB,
        };
        let rs = MockState {
            _hdr: 0,
            content_hash: 0xCC,
        };
        let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
        let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
        let rs_tbl = [(&rs as *const MockState).cast::<u8>()];
        let prog = MockProg {
            _pad0: 0,
            prog8: std::ptr::null(),
            _pad1: [0; 0x58],
            hash: 0xDD,
        };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: 0,
            ds_slot: 0,
            rs_slot: 0,
            b15: 0,
            b16: 0,
            b17: 0,
            rtv_and_dsv: [0; 8],
        };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();
        let calls = Cell::new(0usize);

        // sync_compile == 1 must NEVER insert into cache.
        let s1 = run_prod_lookup_opts(
            &tables,
            &pso_gen,
            &was_nonempty,
            false,
            &mut cache,
            &desc,
            1,
            |_, sc| {
                assert_eq!(sc, 1);
                calls.set(calls.get() + 1);
                0x5501
            },
        );
        assert_eq!(s1, 0x5501);
        assert_eq!(calls.get(), 1);

        // Async miss caches 0x4401.
        let a1 = run_prod_lookup_opts(
            &tables,
            &pso_gen,
            &was_nonempty,
            false,
            &mut cache,
            &desc,
            0,
            |_, sc| {
                assert_eq!(sc, 0);
                calls.set(calls.get() + 1);
                0x4401
            },
        );
        assert_eq!(a1, 0x4401);
        assert_eq!(calls.get(), 2);

        // sync_compile == 1 must NEVER hit the cached async entry 0x4401.
        let s2 = run_prod_lookup_opts(
            &tables,
            &pso_gen,
            &was_nonempty,
            false,
            &mut cache,
            &desc,
            1,
            |_, sc| {
                assert_eq!(sc, 1);
                calls.set(calls.get() + 1);
                0x5502
            },
        );
        assert_eq!(s2, 0x5502);
        assert_eq!(calls.get(), 3);

        // verify_parity=true calls orig on hit and tracks matches & mismatches.
        let ok_before = PSO_PARITY_OK.load(Ordering::Relaxed);
        let mis_before = PSO_PARITY_MISMATCH.load(Ordering::Relaxed);
        let v_ok = run_prod_lookup_opts(
            &tables,
            &pso_gen,
            &was_nonempty,
            true,
            &mut cache,
            &desc,
            0,
            |_, _| 0x4401,
        );
        assert_eq!(v_ok, 0x4401);
        assert_eq!(PSO_PARITY_OK.load(Ordering::Relaxed), ok_before + 1);

        let v_mis = run_prod_lookup_opts(
            &tables,
            &pso_gen,
            &was_nonempty,
            true,
            &mut cache,
            &desc,
            0,
            |_, _| 0x9999,
        );
        assert_eq!(v_mis, 0x9999);
        assert_eq!(PSO_PARITY_MISMATCH.load(Ordering::Relaxed), mis_before + 1);

        // If the table becomes empty and the first lookup is sync_compile == 1,
        // `pso_gen` must still bump and clear `was_nonempty`, invalidating the prior
        // cached entry (`0x4401`) when the table is later recreated.
        let gen_before_empty = load_pso_gen(&pso_gen);
        table_cap.store(0, Ordering::Release);
        let s_empty = run_prod_lookup_opts(
            &tables,
            &pso_gen,
            &was_nonempty,
            false,
            &mut cache,
            &desc,
            1,
            |_, sc| {
                assert_eq!(sc, 1);
                0x5503
            },
        );
        assert_eq!(s_empty, 0x5503);
        assert!(!was_nonempty.load(Ordering::Acquire));
        assert!(load_pso_gen(&pso_gen) > gen_before_empty);

        // Recreate table at the same address: async lookup must MISS stale `0x4401`.
        table_cap.store(64, Ordering::Release);
        let a_after = run_prod_lookup_opts(
            &tables,
            &pso_gen,
            &was_nonempty,
            false,
            &mut cache,
            &desc,
            0,
            |_, sc| {
                assert_eq!(sc, 0);
                0x6601
            },
        );
        assert_eq!(a_after, 0x6601);
    }

    #[test]
    fn nested_lookup_and_concurrent_teardown_never_panic_or_return_stale() {
        let table_cap = AtomicU32::new(128);
        let table_ptr = AtomicUsize::new(0x2000_0000);
        let ds_fallback = AtomicU16::new(0);
        let blend = MockState {
            _hdr: 0,
            content_hash: 0x101,
        };
        let ds = MockState {
            _hdr: 0,
            content_hash: 0x202,
        };
        let rs = MockState {
            _hdr: 0,
            content_hash: 0x303,
        };
        let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
        let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
        let rs_tbl = [(&rs as *const MockState).cast::<u8>()];
        let prog = MockProg {
            _pad0: 0,
            prog8: std::ptr::null(),
            _pad1: [0; 0x58],
            hash: 0x404,
        };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: 0,
            ds_slot: 0,
            rs_slot: 0,
            b15: 0,
            b16: 0,
            b17: 0,
            rtv_and_dsv: [0; 8],
        };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let desc_ptr = (&desc as *const MockDesc).cast::<u8>();

        // 1. Nested/re-entrant lookup via TlsPsoCache inside `orig` must never panic.
        let outer = unsafe {
            pso_lookup_with(
                &tables,
                &pso_gen,
                &was_nonempty,
                false,
                &mut TlsPsoCache,
                desc_ptr,
                0,
                |d, sc| {
                    let inner = pso_lookup_with(
                        &tables,
                        &pso_gen,
                        &was_nonempty,
                        false,
                        &mut TlsPsoCache,
                        d,
                        sc,
                        |_, _| 0x7777,
                    );
                    assert_eq!(inner, 0x7777);
                    0x8888
                },
            )
        };
        assert_eq!(outer, 0x8888);

        // 2. Concurrent teardown bumping PSO_GEN while workers hammer pso_lookup_with.
        struct SyncPtr<T>(*const T);
        unsafe impl<T> Send for SyncPtr<T> {}
        unsafe impl<T> Sync for SyncPtr<T> {}
        let t_ptr = SyncPtr(&tables);
        let d_ptr = SyncPtr(desc_ptr);
        let g_ptr = SyncPtr(&pso_gen);
        let w_ptr = SyncPtr(&was_nonempty);
        let stop = AtomicBool::new(false);
        let s_ptr = SyncPtr(&stop);

        let start_barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                let (t_ref, d_ref, g_ref, w_ref, s_ref, bar) =
                    (&t_ptr, &d_ptr, &g_ptr, &w_ptr, &s_ptr, &start_barrier);
                scope.spawn(move || {
                    let tables = unsafe { &*t_ref.0 };
                    let pso_gen = unsafe { &*g_ref.0 };
                    let was_nonempty = unsafe { &*w_ref.0 };
                    let stop = unsafe { &*s_ref.0 };
                    bar.wait();
                    let mut iters = 0usize;
                    while iters == 0 || !stop.load(Ordering::Acquire) {
                        let gen_before = load_pso_gen(pso_gen);
                        let got = unsafe {
                            pso_lookup_with(tables, pso_gen, was_nonempty, false, &mut TlsPsoCache, d_ref.0, 0, |_, _| {
                                (load_pso_gen(pso_gen) as usize) | 0x1_0000
                            })
                        };
                        let returned_gen = (got & !0x1_0000) as u64;
                        assert!(
                            returned_gen >= gen_before,
                            "stale cached generation returned under concurrent teardown: returned={returned_gen} < before={gen_before}"
                        );
                        iters += 1;
                    }
                    assert!(iters > 0);
                });
            }
            start_barrier.wait();
            for _ in 0..500 {
                bump_pso_gen(&pso_gen);
                std::thread::yield_now();
            }
            stop.store(true, Ordering::Release);
        });
        // After teardown quiesces, a lookup must observe the final generation (never a stale entry).
        let final_gen = load_pso_gen(&pso_gen);
        let post = unsafe {
            pso_lookup_with(
                &tables,
                &pso_gen,
                &was_nonempty,
                false,
                &mut TlsPsoCache,
                desc_ptr,
                0,
                |_, _| (load_pso_gen(&pso_gen) as usize) | 0x1_0000,
            )
        };
        assert_eq!((post & !0x1_0000) as u64, final_gen);
    }

    #[test]
    fn a_check_in_parts_covers_every_entry_and_returns_the_first_finding() {
        let entries: Vec<usize> = (0..CHECK_PART * 5 + 3).collect();
        let last = entries.len() - 1;
        let finds = |bad: &[usize]| {
            let seen = std::sync::atomic::AtomicUsize::new(0);
            let result = check_in_parts(&entries, |run| {
                for entry in run {
                    seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if bad.contains(entry) {
                        return Err(format!("{entry}"));
                    }
                }
                Ok(())
            });
            (result, seen.into_inner())
        };
        assert_eq!(finds(&[]), (Ok(()), entries.len()));
        assert_eq!(finds(&[last]).0, Err(format!("{last}")));
        assert_eq!(finds(&[last, CHECK_PART * 2, 7]).0, Err("7".into()));
        assert_eq!(
            finds(&[last, CHECK_PART * 2]).0,
            Err(format!("{}", CHECK_PART * 2))
        );
        assert_eq!(check_in_parts(&[] as &[usize], |_| Ok(())), Ok(()));
    }

    #[test]
    fn cas_interior_branch_checker_rejects_external_jump_into_span() {
        let site = &CAS_SITES[0];
        let sec_rva = site.span_rva as u32;
        // Build a tiny synthetic section: [site.expected] followed by [jmp -> site.span_rva + 3]
        let mut sec = site.expected.to_vec();
        let jmp_ip = site.span_rva + sec.len();
        let target = site.span_rva + 3; // interior byte!
        let rel32 = (target as isize - (jmp_ip as isize + 5)) as i32;
        sec.push(0xE9);
        sec.extend_from_slice(&rel32.to_le_bytes());

        // Without the second function, only the site's own `jne -> lea_rva` targets inside -> OK!
        let clean_end = sec_rva + site.expected.len() as u32;
        assert!(
            verify_cas_spans_no_interior_targets(
                &[(sec_rva, &sec)],
                &[(sec_rva, clean_end, 0)],
                &[],
                std::slice::from_ref(site),
            )
            .is_ok()
        );

        // Including the external jump into span_rva + 3 -> MUST REJECT!
        let full_end = sec_rva + sec.len() as u32;
        assert!(
            verify_cas_spans_no_interior_targets(
                &[(sec_rva, &sec)],
                &[(sec_rva, clean_end, 0), (clean_end, full_end, 0)],
                &[],
                std::slice::from_ref(site),
            )
            .is_err()
        );

        // A function boundary or chained unwind entry inside the span -> MUST REJECT.
        let inside = sec_rva + 4;
        assert!(
            verify_cas_spans_no_interior_targets(
                &[(sec_rva, &sec)],
                &[(inside, clean_end, 0)],
                &[],
                std::slice::from_ref(site)
            )
            .is_err()
        );
        assert!(
            verify_cas_spans_no_interior_targets(
                &[(sec_rva, &sec)],
                &[(sec_rva, clean_end, 0)],
                &[(inside, clean_end)],
                std::slice::from_ref(site)
            )
            .is_err()
        );
    }

    #[test]
    fn all_44_cas_sites_execute_with_identical_memory_registers_and_flags() {
        use win32::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        #[repr(C)]
        #[derive(Default, Debug, PartialEq, Eq)]
        struct ExecOut {
            eax: u32,
            ecx: u32,
            edx: u32,
            r8d: u32,
            eflags: u64,
        }

        // Emits `mov r64, imm64`
        fn emit_mov_r64_imm64(buf: &mut Vec<u8>, code: u8, val: u64) {
            buf.push(0x48 | ((code >> 3) & 1));
            buf.push(0xB8 + (code & 7));
            buf.extend_from_slice(&val.to_le_bytes());
        }

        // Executes `snippet` with `base_reg = base_val`, `ecx = init_ecx`, returning ExecOut.
        fn run_snippet(
            rwx: *mut u8,
            snippet: &[u8],
            base_reg: u8,
            base_val: u64,
            init_ecx: u32,
        ) -> ExecOut {
            let mut code = Vec::with_capacity(128 + snippet.len());
            // Win64 ABI: RCX = out: *mut ExecOut
            // Save callee-saved regs (8 pushes) + push rcx (out ptr) => 9 pushes (stack 16B aligned).
            code.extend_from_slice(&[
                0x53, 0x55, 0x56, 0x57, // push rbx, rbp, rsi, rdi
                0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, // push r12..r15
                0x51, // push rcx (out)
            ]);
            // Seed sentinel values in eax, ecx, edx, r8d before setting base_reg
            emit_mov_r64_imm64(&mut code, 0, 0xDEAD_BEEF);
            emit_mov_r64_imm64(&mut code, 1, u64::from(init_ecx));
            emit_mov_r64_imm64(&mut code, 2, 0x3333_4444);
            emit_mov_r64_imm64(&mut code, 8, 0x5555_6666);
            // Set base_reg (never RAX/RCX/RDX/R8 for [gfxContext+0x12198] sites, nor RSP/RIP)
            assert!(
                !matches!(base_reg, 0 | 1 | 2 | 4 | 8 | 16),
                "base_reg {base_reg} collided with CAS scratch reg"
            );
            emit_mov_r64_imm64(&mut code, base_reg, base_val);

            // Inline the exact machine code bytes under test!
            code.extend_from_slice(snippet);

            // Capture EFLAGS immediately before any flag-modifying op, then store outputs.
            code.extend_from_slice(&[
                0x9C, // pushfq
                0x41, 0x5B, // pop r11 (eflags)
                0x41, 0x5A, // pop r10 (out)
                0x41, 0x89, 0x02, // mov [r10 + 0], eax
                0x41, 0x89, 0x4A, 0x04, // mov [r10 + 4], ecx
                0x41, 0x89, 0x52, 0x08, // mov [r10 + 8], edx
                0x45, 0x89, 0x42, 0x0C, // mov [r10 + 12], r8d
                0x4D, 0x89, 0x5A, 0x10, // mov [r10 + 16], r11
                0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, // pop r15..r12
                0x5F, 0x5E, 0x5D, 0x5B, // pop rdi, rsi, rbp, rbx
                0xC3, // ret
            ]);
            assert!(code.len() <= 4096);
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), rwx, code.len());
                let func: extern "C" fn(*mut ExecOut) = std::mem::transmute(rwx);
                let mut out = ExecOut::default();
                func(&mut out);
                out
            }
        }

        let rwx = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as *mut u8;
        assert!(!rwx.is_null(), "VirtualAlloc RWX failed");

        // Backing buffer covering disp 0..0x20000 safely
        let mut backing = vec![0u8; 0x20000];
        const ARITH_FLAGS_MASK: u64 = 0x08D5; // CF(0) | PF(2) | AF(4) | ZF(6) | SF(7) | OF(11)
        let test_vals: [u32; 5] = [
            0x0000_0000,
            0x1234_5678,
            0xFC00_0000,
            0x7FFF_FFFF,
            0xFFFF_FFFF,
        ];

        for site in &CAS_SITES {
            let span = site.span_rva as u64;
            let insns = decode_all(site.expected, span);
            let bytes = |ip: u64| &site.expected[(ip - span) as usize..];
            let &(cmpxchg_ip, cmpxchg) = insns
                .iter()
                .find(|(_, i)| i.map == 1 && i.opcode == 0xB1 && i.lock)
                .unwrap();
            let &(lea_ip, lea) = insns
                .iter()
                .find(|(ip, i)| i.map == 0 && i.opcode == 0x8D && *ip == site.lea_rva as u64)
                .unwrap();
            let (base, index, _, disp) = cmpxchg.memory(bytes(cmpxchg_ip)).unwrap();
            assert_eq!(index, None);
            let base_reg = base.unwrap();
            let disp = disp as usize;
            assert!(
                disp + 4 <= backing.len(),
                "disp {disp:#x} too large for test buffer"
            );
            let base_val = backing.as_ptr() as u64;
            let lea_dst = ((lea.modrm(bytes(lea_ip)).unwrap() >> 3) & 7) | ((lea.rex & 4) << 1);

            for &init in &test_vals {
                // Run expected
                backing[disp..disp + 4].copy_from_slice(&init.to_le_bytes());
                let out_exp = run_snippet(rwx, site.expected, base_reg, base_val, init);
                let mem_exp = u32::from_le_bytes(backing[disp..disp + 4].try_into().unwrap());

                // Run patch
                backing[disp..disp + 4].copy_from_slice(&init.to_le_bytes());
                let out_pat = run_snippet(rwx, site.patch, base_reg, base_val, init);
                let mem_pat = u32::from_le_bytes(backing[disp..disp + 4].try_into().unwrap());

                let expected_mem = init.wrapping_add(site.delta as u32);
                assert_eq!(
                    mem_exp, expected_mem,
                    "exp mem wrong at {:#x} init={init:#x}",
                    site.lea_rva
                );
                assert_eq!(
                    mem_pat, expected_mem,
                    "pat mem mismatch at {:#x} init={init:#x}",
                    site.lea_rva
                );

                if matches!(site.kind, CasPatchKind::XaddFull | CasPatchKind::XaddNoCmp) {
                    assert_eq!(
                        out_pat.eax, out_exp.eax,
                        "EAX mismatch at {:#x} init={init:#x}",
                        site.lea_rva
                    );
                    assert_eq!(
                        out_pat.ecx, out_exp.ecx,
                        "ECX mismatch at {:#x} init={init:#x}",
                        site.lea_rva
                    );
                    match lea_dst {
                        2 => assert_eq!(
                            out_pat.edx, out_exp.edx,
                            "EDX mismatch at {:#x}",
                            site.lea_rva
                        ),
                        8 => assert_eq!(
                            out_pat.r8d, out_exp.r8d,
                            "R8D mismatch at {:#x}",
                            site.lea_rva
                        ),
                        other => panic!("unexpected lea dst {other} at {:#x}", site.lea_rva),
                    }
                }
                if site.kind == CasPatchKind::XaddFull {
                    assert_eq!(
                        out_pat.eflags & ARITH_FLAGS_MASK,
                        out_exp.eflags & ARITH_FLAGS_MASK,
                        "EFLAGS mismatch at {:#x} init={init:#x}",
                        site.lea_rva
                    );
                }
            }
        }

        unsafe { VirtualFree(rwx.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn scan_4da9ec0_body_decodes_to_the_proven_loops() {
        let insns = decode_all(&SCAN_4DA9EC0_FULL_BODY, SCAN_4DA9EC0_RVA as u64);
        // The detour displaces exactly the first three instructions (push, push, sub).
        let mut displaced = 0;
        for (_, i) in insns.iter().take(3) {
            displaced += i.len;
            assert_eq!(i.target, None);
        }
        assert_eq!(displaced, SCAN_4DA9EC0_PROLOGUE.len());
        let calls: Vec<u64> = insns
            .iter()
            .filter(|(_, i)| i.map == 0 && i.opcode == 0xE8)
            .map(|(_, i)| i.target.unwrap())
            .collect();
        assert_eq!(
            calls,
            [
                SCAN_4DA9EC0_SETUP_RVA as u64,
                SCAN_4DA9EC0_CB_RVA as u64,
                SCAN_4DA9EC0_CB_RVA as u64
            ]
        );
        // No branch leaves the body or enters the displaced prologue.
        let end = (SCAN_4DA9EC0_RVA + SCAN_4DA9EC0_FULL_BODY.len()) as u64;
        for (_, i) in &insns {
            if let Some(t) = i.target
                && i.opcode != 0xE8
            {
                assert!(t >= (SCAN_4DA9EC0_RVA + SCAN_4DA9EC0_PROLOGUE.len()) as u64 && t < end);
            }
        }
        assert_eq!(insns.last().unwrap().1.opcode, 0xC3);
    }

    #[test]
    fn sparse_scan_matches_the_retail_loops() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        thread_local! {
            static SEEN: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
        }
        unsafe extern "system" fn record(gctx: *mut u8, val: usize) {
            SEEN.with(|s| s.borrow_mut().push((gctx as usize, val)));
        }
        let mut rng = 0x4da9_ec00_dead_beefu64;
        for density in [0u64, 1, 3, 17, 255] {
            let mut ctx = vec![0usize; 0x12200 / 8];
            let mut want = Vec::new();
            for slot in (0xdb40 / 8)..(0x12180 / 8) {
                rng = rng.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                if density != 0 && (rng >> 56) < density {
                    ctx[slot] = (rng | 1) as usize;
                    want.push(ctx[slot]);
                }
            }
            // Sentinels just outside the scanned range stay untouched.
            ctx[0xdb40 / 8 - 1] = 0x1111;
            ctx[0x12180 / 8] = 0x2222;
            let gctx = ctx.as_mut_ptr().cast::<u8>();
            SEEN.with(|s| s.borrow_mut().clear());
            unsafe { scan_sparse_qwords_avx2(gctx, record) };
            let seen: Vec<usize> = SEEN.with(|s| {
                s.borrow()
                    .iter()
                    .map(|&(g, v)| {
                        assert_eq!(g, gctx as usize);
                        v
                    })
                    .collect()
            });
            assert_eq!(seen, want, "density {density}");
            assert!(ctx[(0xdb40 / 8)..(0x12180 / 8)].iter().all(|&v| v == 0));
            assert_eq!((ctx[0xdb40 / 8 - 1], ctx[0x12180 / 8]), (0x1111, 0x2222));
        }
    }

    #[test]
    fn fast_tanf_matches_f32_tan_within_1_ulp() {
        let mut max_ulp: u32 = 0;
        let mut samples: Vec<f32> = Vec::with_capacity(200_000);
        for i in -100_000i32..=100_000 {
            samples.push((i as f32) * 0.000_137);
        }
        for k in [-3i32, -1, 1, 3, 101, 50_001] {
            let pole = (k as f64 * std::f64::consts::FRAC_PI_2) as f32;
            let base_bits = pole.to_bits();
            for d in -20i32..=20 {
                samples.push(f32::from_bits(base_bits.wrapping_add(d as u32)));
            }
        }
        samples.extend([
            0.0f32,
            -0.0,
            1e-30,
            -1e-30,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            99_999.5,
            -99_999.5,
        ]);
        for x in samples {
            let got = fast_tanf_core(x);
            let want = x.tan();
            if want == 0.0 && got == 0.0 {
                continue;
            }
            assert_eq!(
                got.is_sign_negative(),
                want.is_sign_negative(),
                "sign mismatch at x={x}"
            );
            let ulp = got.to_bits().abs_diff(want.to_bits());
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            assert!(
                ulp <= 1,
                "x={x}: got={got} ({:#x}) want={want} ({:#x}) ulp={ulp}",
                got.to_bits(),
                want.to_bits()
            );
        }
        assert!(max_ulp <= 1);
    }

    /// Every lever's guard against the real retail image: run with
    /// `STRATA_TITLE_OPT_TEST_IMAGE=<game_scarlett_master.exe> cargo test -p strata-engine -- --ignored title_opt`.
    #[test]
    #[ignore = "requires STRATA_TITLE_OPT_TEST_IMAGE pointing at the retail image"]
    fn every_guard_matches_the_retail_image() {
        let path = std::env::var_os("STRATA_TITLE_OPT_TEST_IMAGE").expect("retail image path");
        let raw = std::fs::read(path).expect("read retail image");
        assert_eq!(blake3::hash(&raw).to_hex().as_str(), TITLE_IMAGE_BLAKE3);
        let (info, mapped) = map_image_for_test(&raw);
        let base = mapped.as_ptr() as usize;
        let at = |rva: usize, len: usize| &mapped[rva..rva + len];

        assert_eq!(at(PSO_LOOKUP_RVA, 6), PSO_LOOKUP_PROLOGUE);
        assert_eq!(at(PSO_TEARDOWN_RVA, 6), PSO_TEARDOWN_PROLOGUE);
        assert_eq!(cas_sites_match(base), Ok(()));
        verify_image_cas_targets(base, &info).expect("CAS interior-branch/unwind proof");
        assert_eq!(
            at(SCAN_4DA9EC0_RVA, SCAN_4DA9EC0_FULL_BODY.len()),
            SCAN_4DA9EC0_FULL_BODY
        );
        assert!(div4_verified(base));
        assert_eq!(at(TANF_THUNK_RVA, TANF_THUNK.len()), TANF_THUNK);
        // The thunk's `jmp [rip+disp]` reads the tanf IAT slot.
        let disp = i32::from_le_bytes(TANF_THUNK[2..6].try_into().unwrap());
        assert_eq!(
            (TANF_THUNK_RVA as i64 + 6 + i64::from(disp)) as usize,
            TANF_IAT_RVA
        );
        rt_collector::verify_loop(base, &info).expect("RT collector loop proof");
        assert!(priority_scan::code_matches(at(
            priority_scan::SCAN_RVA,
            priority_scan::CODE_LEN
        )));

        // One flipped byte of any CAS span refuses the whole patch.
        let mut bad = mapped.clone();
        bad[CAS_SITES[17].span_rva + 1] ^= 0xff;
        assert_eq!(
            cas_sites_match(bad.as_ptr() as usize),
            Err(CAS_SITES[17].lea_rva)
        );
    }
}
