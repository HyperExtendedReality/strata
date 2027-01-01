//! Two in-place changes in the update jobs. Neither changes a function's frame.
use super::{image, patch_pair};

const SWITCH: &str = "STRATA_FAST_OBJECT_STREAMING";
const VISIBLE: usize = 0x262_812C;
const STREAM: usize = 0x258_B21B;

const fn padded<const N: usize>(code: &[u8]) -> [u8; N] {
    let mut bytes = [0x90; N];
    let mut i = 0;
    while i < code.len() {
        bytes[i] = code[i];
        i += 1;
    }
    bytes
}

// +2628060 walks 32-byte records in groups of at most 128. R12 counts bytes
// including this record, R13 points to the next one. Replace bursts of four
// hints with one per iteration. Only the current active object is dereferenced.
// +2628250 still reads the fields itself and the caller still reloads +28
// after it returns. The early copies only feed non-faulting cache hints.
#[rustfmt::skip]
const PREFETCH: [u8; 0x262_81B0 - VISIBLE] = padded(&[
    0x8B, 0x46, 0x0C,                   // mov eax, [rsi+0xc]
    0x25, 0xFF, 0xFF, 0x03, 0xFC,       // and eax, 0xfc03ffff
    0x0D, 0, 0, 0x70, 0,                // or eax, 0x700000 (leaves bit 0 intact)
    0x89, 0x46, 0x0C,                   // mov [rsi+0xc], eax
    0x41, 0x81, 0xFC, 0x80, 0, 0, 0,    // cmp r12d, 4*32
    0x76, 0x1B,                         // jbe current
    0x41, 0xF6, 0x45, 0x6C, 1,          // test byte [r13+3*32+0xc], 1
    0x74, 0x14,                         // jz current
    0x49, 0x8B, 0x4D, 0x60,             // mov rcx, [r13+3*32]
    0x48, 0x85, 0xC9,                   // test rcx, rcx
    0x74, 0x0B,                         // jz current
    0x0F, 0x18, 0x49, 0x28,             // prefetcht0 [rcx+0x28]
    0x0F, 0x0D, 0x89, 0x94, 0, 0, 0,    // prefetchw [rcx+0x94]
    0x4C, 0x8B, 0x36,                   // current: mov r14, [rsi]
    0xA8, 1,                            // test al, 1
    0x0F, 0x84, 0x9F, 0, 0, 0,          // jz +262820a (advance)
    0x4D, 0x85, 0xF6,                   // test r14, r14
    0x0F, 0x84, 0x96, 0, 0, 0,          // jz +262820a
    0x49, 0x8B, 0x56, 0x28,             // mov rdx, [r14+0x28]
    0x0F, 0x18, 0x8A, 0x38, 1, 0, 0,    // prefetcht0 [rdx+0x138] (+26281e9)
    0xF6, 0x46, 0x18, 4,                // test byte [rsi+0x18], 4
    0x75, 0x2B,                         // jnz +26281b0 (prepare original call)
    0x49, 0x8B, 0x4E, 0x20,             // mov rcx, [r14+0x20]
    0x0F, 0x18, 0x89, 0x84, 0, 0, 0,    // prefetcht0 [rcx+0x84] (+26282e7)
    0xEB, 0x1E,                         // jmp +26281b0
]);

// RSI already points at the stack copy (rsp+50h). Keep both overlapping
// stores in order. For state 5, +258be00 goes to +258bed9.
// A matching category returns true immediately. Otherwise +4db64d0 returns
// true when either 16-bit count is nonzero. Neither path writes the record.
// State 4 and the default (>5) jump straight to the true return at +258c8cd.
// +4f82ed0 returns true on (state_word & 0x180) != 0, i.e. states 4..15.
// Thus R14B = !true = 0 and control rejoins at +258b2af, before the module
// lookup, callback and bucket bit test. If the first call is needed, recheck
// the state in the stack copy afterwards, as the callee can change it.
// Below state 4, a nonzero reference count takes +4f82ef3 to +4f82f94:
// set bit 2 of byte 24 and return true. Leave all other cases to the helper.
//
// Room comes from the fallback's comparison. For two 28-bit IDs the original
// accepts either two sentinels or two equal non-sentinels, exactly masked XOR
// equal to zero. The top nibbles are tags even for the sentinel.
#[rustfmt::skip]
const LOADED: [u8; 0x258_B28F - STREAM] = [
    0xC5, 0xF8, 0x11, 0x4E, 0x0C,       // vmovups [rsi+0xc], xmm1
    0xC5, 0xF8, 0x29, 6,                // vmovaps [rsi], xmm0
    0x8B, 0x46, 0x18,                   // mov eax, [rsi+0x18]
    0xC1, 0xE8, 21,                     // shr eax, 21
    0x24, 0x0F,                         // and al, 15
    0x3C, 4,                            // cmp al, 4
    0x72, 0x13,                         // jb fallback
    0x3C, 5,                            // cmp al, 5
    0x75, 0x0A,                         // jne ready
    0x66, 0x8B, 0x46, 0x0C,             // mov ax, [rsi+0xc]
    0x66, 0x0B, 0x46, 0x14,             // or ax, [rsi+0x14]
    0x74, 5,                            // jz fallback
    0x45, 0x31, 0xF6,                   // ready: xor r14d, r14d
    0xEB, 0x6C,                         // jmp +258b2af
    0xE8, 0xB8, 0x0B, 0, 0,             // fallback: call +258be00
    0x34, 1,                            // xor al, 1
    0x41, 0x89, 0xC6,                   // mov r14d, eax
    0x66, 0xF7, 0x46, 0x1A, 0x80, 1,    // test word [rsi+0x1a], 0x180
    0x75, 0x5A,                         // jnz +258b2af
    0x66, 0x83, 0x7E, 0x0C, 0,          // cmp word [rsi+0xc], 0
    0x74, 6,                            // je check
    0x80, 0x4E, 0x18, 4,                // or byte [rsi+0x18], 4
    0xEB, 0x4D,                         // jmp +258b2af
    0x48, 0x89, 0xF1,                   // check: mov rcx, rsi
    0xE8, 0x66, 0x7C, 0x9F, 2,          // call +4f82ed0
    0x84, 0xC0,                         // test al, al
    0x75, 0x41,                         // jnz +258b2af
    0x41, 0x8B, 0x47, 0x14,             // mov eax, [r15+0x14]
    0x83, 0xE8, 1,                      // sub eax, 1
    0x72, 0x18,                         // jb +258b28f
    0x49, 0x8B, 0x4F, 0x18,             // mov rcx, [r15+0x18]
    0x48, 0x8D, 0x14, 0x40,             // lea rdx, [rax+rax*2]
    0x8B, 0x0C, 0x91,                   // mov ecx, [rcx+rdx*4]
    0x33, 0x4C, 0x24, 0x28,             // xor ecx, [rsp+0x28]
    0xC1, 0xE1, 4,                      // shl ecx, 4 (discard tags)
    0x75, 4,                            // jnz +258b28f
    0x41, 0x89, 0x47, 0x14,             // mov [r15+0x14], eax
];

// Check both callers, the visibility helper up to its second call (well
// before the fade step), and every instruction and jump-table entry the
// streaming shortcut relies on. Keep the checked bytes for the transaction.
const HASH: &str = "3d327ec6eae96c99ebadfeb667309b37bbb41960e82c24946c4d64f0583fdd54";

fn originals(base: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut hash = blake3::Hasher::new();
    let mut read = |start, end: usize| {
        let mut bytes = vec![0; end - start];
        image::read(base.checked_add(start)?, &mut bytes).then_some(())?;
        hash.update(&bytes);
        Some(bytes)
    };
    let visible = read(0x262_8060, 0x262_82F3)?;
    let stream = read(0x258_B150, 0x258_BDF9)?;
    read(0x258_BE00, 0x258_BEFB)?;
    read(0x258_C8CD, 0x258_C8EC)?;
    read(0x4DB_64D0, 0x4DB_64E9)?;
    read(0x4F8_2ED0, 0x4F8_2FA6)?;
    read(0x674_F1E4, 0x674_F1EC)?;
    if hash.finalize().to_hex().as_str() != HASH {
        return None;
    }
    Some((
        visible
            .get(VISIBLE - 0x262_8060..0x262_81B0 - 0x262_8060)?
            .to_vec(),
        stream
            .get(STREAM - 0x258_B150..0x258_B28F - 0x258_B150)?
            .to_vec(),
    ))
}

/// # Safety
/// The verified title is mapped at base and has not started.
pub(super) unsafe fn install(build: &str, base: usize) -> Result<(), String> {
    if build != image::BUILD || !super::enabled(SWITCH) {
        return Ok(());
    }
    let Some((visible, stream)) = originals(base) else {
        crate::log::warn!("{SWITCH}: visibility or streaming code changed, keeping both loops");
        return Ok(());
    };
    let new = [PREFETCH.as_slice(), LOADED.as_slice()];
    // SAFETY: the image is idle. Both spans end on instruction boundaries,
    // have no external branches into their interiors and keep their frames.
    unsafe {
        patch_pair::apply(
            base,
            SWITCH,
            [(VISIBLE, &visible), (STREAM, &stream)],
            |i, at, old| crate::detour::patch(at, old, new[i]).map_err(|e| e.to_string()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::{program_tests, title_code::image::Image};
    use super::*;
    use std::time::Instant;

    #[test]
    fn streaming_gate_and_fallback_compare_all_28_bits() {
        // Run the replacement in a private image. Give it a stack record,
        // first ID and a one-entry list. The two callees count invocations
        // and return the booleans in bytes 1 and 2 of the test context.
        let image = Image::new(&[]);
        let entry = [
            0x56, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xec,
            0x70, // save rsi, r14, r15 and reserve stack
            0x49, 0x89, 0xcf, 0x48, 0x8d, 0x74, 0x24, 0x50, // r15 = rcx, rsi = rsp+50h
            0x48, 0x89, 0x54, 0x24, 0x28, 0x44, 0x89, 0x44, 0x24, 0x68, // ID and state
            0x66, 0x44, 0x89, 0x4c, 0x24, 0x5c, 0x41, 0xc1, 0xe9, 16, 0x66, 0x44, 0x89, 0x4c, 0x24,
            0x64, // both 16-bit counts
            0xc5, 0xf8, 0x10, 0x4e, 0x0c, 0xc5, 0xf8, 0x28, 6, // xmm1, xmm0 from record
        ];
        let leave = [
            0x41, 0x0f, 0xb6, 0xc6, 0x8a, 0x66, 0x18, // return r14b and the flag byte
            0x48, 0x83, 0xc4, 0x70, 0x41, 0x5f, 0x41, 0x5e, 0x5e, 0xc3,
        ];
        let start = STREAM - entry.len();
        image.write(start, &entry);
        image.write(STREAM, &LOADED);
        // The first callee can also change the record's state (the return
        // address is on the stack, so +0x6a is now +0x72).
        image.write(
            0x258_BE00,
            &[
                0x41, 0xfe, 7, 0x41, 0x8a, 0x47, 3, 0x30, 0x44, 0x24, 0x72, 0x41, 0x8a, 0x47, 1,
                0xc3,
            ],
        );
        image.write(0x4F8_2ED0, &[0x41, 0xfe, 7, 0x41, 0x8a, 0x47, 2, 0xc3]);
        image.write(0x258_B28F, &leave);
        image.write(0x258_B2AF, &leave);
        // SAFETY: the wrapper above follows Win64 and owns all branch targets.
        let call: extern "system" fn(*mut u64, u32, u32, u32) -> u32 =
            unsafe { std::mem::transmute(image.base + start) };
        let ids = [0, 1, 0x0800_0000, 0x0fff_ffff, 0xafff_ffff, 0xf000_0001];
        for id in ids {
            for last in ids {
                for state in 0..16 {
                    for counts in [0, 1, 0x8000, 1 << 16, 0x8000_0000, u32::MAX] {
                        let skip_first = state >= 4 && (state != 5 || counts != 0);
                        for replies in [0, 0x100, 0x10000, 0x10100, 0x8000_0000] {
                            let next_state = if !skip_first && replies >> 24 != 0 {
                                state ^ 4
                            } else {
                                state
                            };
                            let set = next_state < 4 && counts & 0xffff != 0;
                            let skip_second = next_state >= 4 || set;
                            let mut ctx = [replies, 0, 1 << 32, &last as *const u32 as u64];
                            let got =
                                call(ctx.as_mut_ptr(), id, (state << 21) | 0xfe1f_ff00, counts);
                            let pop =
                                !skip_second && replies & 0x10000 == 0 && id << 4 == last << 4;
                            assert_eq!(
                                ctx[0] & 255,
                                u64::from(!skip_first) + u64::from(!skip_second)
                            );
                            assert_eq!(ctx[2] >> 32, u64::from(!pop));
                            assert_eq!(got >> 8, if set { 4 } else { 0 });
                            assert_eq!(got & 255, u32::from(!skip_first && replies & 0x100 == 0));
                        }
                    }
                }
            }
        }
    }

    // Keep the test independent of any running title. The lock and the
    // optional per-object tail call are off. Module zero has no methods on
    // these paths, but the lookup still reads its slot.
    fn title() -> usize {
        let base = program_tests::lay_out().base;
        // SAFETY: globals in the private verified mapping.
        unsafe {
            ((base + 0x6C7_2CD8) as *mut u8).write(0);
            ((base + 0xAB4_4324) as *mut u32).write(0);
            ((base + 0xABC_D210) as *mut usize).write(base + 0xABC_D218);
            ((base + 0x98E_6410) as *mut u64).write(1);
            ((base + 0x9DF_7334) as *mut u8).write(1);
            ((base + 0x9DF_735C) as *mut u8).write(0);
        }
        base
    }

    fn order(n: usize, mut seed: u32) -> Vec<usize> {
        let mut v: Vec<_> = (0..n).collect();
        for i in (1..n).rev() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            v.swap(i, seed as usize % (i + 1));
        }
        v
    }

    type Record = [u64; 4];

    struct Scene {
        records: Vec<Record>,
        objects: Vec<[u64; 48]>,
        drawings: Vec<[u64; 44]>,
        models: Vec<[u64; 20]>,
    }

    impl Scene {
        fn new(n: usize) -> Self {
            let mut scene = Self {
                records: vec![[0; 4]; n],
                objects: vec![[0; 48]; n],
                drawings: vec![[0; 44]; n],
                models: vec![[0; 20]; n],
            };
            for (i, j) in order(n, 47).into_iter().enumerate() {
                scene.models[j][0x80 / 8] = 4 << 32;
                scene.drawings[j][0x138 / 8] = (i & 255) as u64;
                let obj = &mut scene.objects[i];
                obj[4] = scene.models[j].as_ptr() as u64;
                obj[5] = scene.drawings[j].as_ptr() as u64;
                obj[6] = 1;
                obj[18] = 0x40 << 32;
            }
            for (i, j) in order(n, 83).into_iter().enumerate() {
                scene.records[i] = [
                    scene.objects[j].as_mut_ptr() as u64,
                    0xa5a5_0001_1234_5678,
                    511,
                    1 << 33,
                ];
            }
            scene
        }

        fn visit(&mut self, base: usize, n: usize, jobs: i32, index: i32) {
            let p = self.records.as_mut_ptr();
            let range = [p, p.wrapping_add(n)];
            // SAFETY: a vector of 32-byte records and their backing objects,
            // all live for the duration of this synchronous partition.
            let visit: extern "system" fn(*const *mut Record, i32, i32) =
                unsafe { std::mem::transmute(base + 0x262_8060) };
            visit(range.as_ptr(), jobs, index);
        }
    }

    const BUCKETS: usize = 503;
    type Request = [u32; 7];

    struct Table {
        manager: Vec<u64>,
        context: Vec<u64>,
        input: Vec<Request>,
        output: Vec<Request>,
        bits: Vec<u32>,
        pending: Vec<u32>,
    }

    impl Table {
        fn new(per: usize, words: usize) -> Self {
            let n = per * BUCKETS;
            let mut table = Self {
                manager: vec![0; 0x17000 / 8],
                context: vec![0; 0x5000 / 8],
                input: vec![[0; 7]; n],
                output: vec![[0; 7]; n],
                bits: vec![0; words * BUCKETS],
                pending: vec![u32::MAX; words * BUCKETS],
            };
            // State 3 returns through the pending bit, without an I/O request.
            table.manager[0x16850 / 8] = table.pending.as_ptr() as u64;
            for (i, j) in order(n, 41).into_iter().enumerate() {
                let id = (j % (32 * words)) * BUCKETS + i / per;
                table.input[i] = [id as u32, 0, 0, 1, 0, 1 << 24, 5 << 21];
            }
            for b in 0..BUCKETS {
                let bucket = &mut table.manager[4 + b * 20..];
                bucket[0] = (per as u64) * 0x1_0000_0001;
                bucket[1] = table.input[b * per..].as_ptr() as u64;
                bucket[2] = per as u64;
                bucket[3] = table.output[b * per..].as_mut_ptr() as u64;
                bucket[7] = table.bits[b * words..].as_ptr() as u64;
                bucket[8] = words as u64;
            }
            table
        }

        fn sweep(&mut self, base: usize) {
            // SAFETY: the two 28-byte arrays and bitset for each bucket are
            // sized for its inputs. There are no allocations or pending jobs.
            let walk: extern "system" fn(*mut u64, *mut u64, u32) =
                unsafe { std::mem::transmute(base + 0x258_B150) };
            for b in 0..BUCKETS {
                walk(
                    self.manager.as_mut_ptr(),
                    self.context.as_mut_ptr(),
                    b as u32,
                );
            }
        }
    }

    #[test]
    #[ignore = "requires STRATA_TITLE_OPT_TEST_IMAGE"]
    fn retail_results_and_installation() {
        let (before, after) = (title(), title());
        let (v, s) = originals(after).unwrap();
        // SAFETY: only this test has the two idle mappings.
        unsafe {
            install("unknown", after).unwrap();
            assert!(originals(after).is_some());
            for at in [
                VISIBLE, STREAM, 0x674_F1E4, 0x674_F1E8, 0x4DB_64D0, 0x4F8_2ED0,
            ] {
                let p = (after + at) as *mut u8;
                *p ^= 1;
                install(image::BUILD, after).unwrap();
                *p ^= 1;
                assert!(originals(after).is_some());
            }
            install(image::BUILD, after).unwrap();
        }
        if !super::super::enabled(SWITCH) {
            assert!(image::matches(after, VISIBLE, &v) && image::matches(after, STREAM, &s));
            return;
        }
        assert!(
            image::matches(after, VISIBLE, &PREFETCH) && image::matches(after, STREAM, &LOADED)
        );

        let mut scene = Scene::new(517);
        for (i, r) in scene.records.iter_mut().enumerate() {
            r[1] ^= (i as u64) << 49;
            r[3] = ((i as u64 % 16) << 33) | (i as u64 & 4);
            match i % 7 {
                0 => r[0] = 0,
                1 => {
                    r[0] = 1; // inaccessible, but inactive
                    r[1] &= !(1 << 32);
                }
                _ => {}
            }
        }
        for model in &mut scene.models {
            model[0x80 / 8] = 1 << 32;
        }
        for i in (0..517).step_by(13) {
            scene.objects[i][5] = 0;
        }
        let initial = (scene.records.clone(), scene.objects.clone());
        for n in [0, 1, 3, 4, 5, 127, 128, 129, 255, 256, 257, 517] {
            for jobs in [1, 3, 8] {
                let mut visit = |base| {
                    scene.records.copy_from_slice(&initial.0);
                    scene.objects.copy_from_slice(&initial.1);
                    let mask = (base + 0x8D7_AA70) as *mut u64;
                    // SAFETY: private title's visibility mask.
                    unsafe { mask.write(u64::MAX) };
                    for i in 0..jobs {
                        scene.visit(base, n, jobs, i);
                    }
                    // SAFETY: all partitions returned.
                    (scene.records.clone(), scene.objects.clone(), unsafe {
                        mask.read()
                    })
                };
                assert_eq!(visit(before), visit(after), "{n} records in {jobs} jobs");
            }
        }

        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn callback(id: u32) -> u8 {
            CALLS.fetch_add(1, Relaxed);
            (id & 1) as u8
        }
        let mut table = Table::new(96, 64);
        table.manager[0x168e0 / 8] = callback as *const () as u64;
        for (i, r) in table.input.iter_mut().enumerate() {
            r[0] |= (i as u32) << 28;
            r[6] |= (i as u32 & 31) << 16;
            match i % 4 {
                0 => (r[3], r[5]) = (0, 0x0100_8000), // dependent only
                1 => (r[3], r[5]) = (0, 0),           // category matches, both counts zero
                2 => r[6] = [3, 4, 6][i / 4 % 3] << 21,
                _ => {}
            }
        }
        table.bits.fill(0x5555_5555);
        let manager = table.manager.clone();
        let mut sweep = |base| {
            table.manager.copy_from_slice(&manager);
            table.context.fill(0);
            table.output.fill([0; 7]);
            CALLS.store(0, Relaxed);
            table.sweep(base);
            assert_eq!(CALLS.load(Relaxed), BUCKETS * 72);
            for b in 0..BUCKETS {
                assert_eq!(table.manager[4 + 20 * b + 2] >> 32, 96);
            }
            (
                table.manager.clone(),
                table.context.clone(),
                table.output.clone(),
            )
        };
        assert_eq!(sweep(before), sweep(after));
    }

    // Time the original machine code and the installed bytes, including
    // callees. Alternate the order on the same fixture, outside setup time.
    fn measure(label: &str, bases: [usize; 2], n: usize, mut run: impl FnMut(usize)) {
        let repeats = (65536 / n).max(1);
        let mut samples = [[0u128; 21]; 2];
        for round in 0..21 {
            for k in [round % 2, 1 - round % 2] {
                run(bases[k]);
                let start = Instant::now();
                for _ in 0..repeats {
                    run(bases[k]);
                }
                samples[k][round] = start.elapsed().as_nanos();
            }
        }
        let wins = (0..21).filter(|&i| samples[1][i] < samples[0][i]).count();
        let [old, new] = samples.map(|mut times| {
            times.sort_unstable();
            times[10] as f64 / (repeats * n) as f64
        });
        println!("{label}, {n} records, median {old:.2} -> {new:.2} ns/record, {wins}/21 faster");
    }

    #[test]
    #[ignore = "microbenchmark requires STRATA_TITLE_OPT_TEST_IMAGE and default switches"]
    fn retail_microbenchmark() {
        let bases = [title(), title()];
        // SAFETY: private copy, all code still idle.
        unsafe { install(image::BUILD, bases[1]) }.unwrap();
        assert!(image::matches(bases[1], VISIBLE, &PREFETCH));
        assert!(image::matches(bases[1], STREAM, &LOADED));
        for n in [128, 4096, 32768, 131072] {
            let mut scene = Scene::new(n);
            measure("visibility", bases, n, |base| scene.visit(base, n, 1, 0));
            for r in scene.records.iter_mut().step_by(3) {
                r[1] &= !(1 << 32);
            }
            measure("2/3 active", bases, n, |base| scene.visit(base, n, 1, 0));
        }
        for per in [20, 60, 96] {
            let mut table = Table::new(per, 256);
            measure("loaded", bases, per * BUCKETS, |base| table.sweep(base));
            assert_eq!(table.input, table.output);
            for r in &mut table.input {
                r[6] = 4 << 21;
            }
            measure("state 4", bases, per * BUCKETS, |base| table.sweep(base));
            assert_eq!(table.input, table.output);
            for r in &mut table.input {
                r[3] = 0;
                r[5] = 0;
                r[6] = 5 << 21;
            }
            measure("zero counts", bases, per * BUCKETS, |base| {
                table.sweep(base)
            });
            assert_eq!(table.input, table.output);
            for r in &mut table.input {
                r[3] = 1;
                r[6] = (3 << 21) | 4;
            }
            measure("pending", bases, per * BUCKETS, |base| table.sweep(base));
            assert_eq!(table.input, table.output);
            for (i, r) in table.input.iter_mut().enumerate() {
                if i % 8 != 0 {
                    r[6] = 5 << 21;
                } else {
                    r[3] = 0;
                    r[5] = 1; // dependent only, both helpers run
                }
            }
            measure("mixed", bases, per * BUCKETS, |base| table.sweep(base));
            assert_eq!(table.input, table.output);
        }
    }
}
