//! The update thread joins at +0x7b5a90 while the workers run visibility jobs.
//! The visibility job (+0x23e00f0) builds a stack batch in +0x4f2aa50. After
//! +0x4f2b980 has run the phase scans (+0x96f50), +0x4f2aaa0 dispatches the
//! resulting 32-byte records to +0x4f2ab60. The box projection at +0x4e94350
//! is earlier, inside the scan via +0x4835f10 or +0x4836120 and +0x4834f00.
//! The sample at +0x4f2acfb is the reload immediately after a read-modify-write
//! on a scattered object.
//!
//! When updating an object, prefetch the flags three records ahead.
//! Stay within the batch and only take an object address from a record
//! marked as having one. PREFETCHT0 is a non-faulting hint, including
//! for a null object. The actual reads, writes and locked ORs stay in order.
//! No call, stack change, or additional ISA requirement.
use super::image;

const SWITCH: &str = "STRATA_FAST_VISIBLE_RECORDS";
const PUBLISH: usize = 0x4F2_AB60;
const LENGTH: usize = 0x580;
const HASH: &str = "935e87b164d31fa67b1ec00c98ffaf5eec7f2b9ff86df002bc7d723006cf5e31";
const AT: usize = 0x4F2_ACC3;
const START: usize = AT - PUBLISH;

// The whole function is checked, including the incoming branches at +0x4f2aee6,
// +0x4f2afee and +0x4f2affa. All enter at AT. The old side path to set r9b
// (+0x4f2b093, returning to +0x4f2acd3) loses its only caller here.
//
// Make room by testing the union of the two masks, branching directly on
// the write conditions, and extracting bits 33..36 with a shift and mask.
// Only r9b is live (zero extended at +0x4f2ae00). The pool address is still
// +0xabbe7c0. At +0x4f2ad37 the original code overwrites rax with r12.
#[rustfmt::skip]
const CODE: &[u8; 0x4F2_AD37 - AT] = &[
    0x49, 0x89, 0xf9,                         // mov r9,rdi
    0x49, 0x09, 0xf1,                         // or r9,rsi
    0x4d, 0x85, 0xc8,                         // test r8,r9
    0x41, 0x0f, 0x95, 0xc1,                   // setne r9b
    0x4a, 0x8b, 0x4c, 0x35, 0x18,             // mov rcx,[rbp+r14+18h]
    0xf6, 0xc1, 0x04, 0x74, 0x36,             // test cl,4 / jz flags
    0x4d, 0x85, 0xe4, 0x74, 0x31,             // test r12,r12 / jz flags
    0x49, 0x8d, 0x56, 0x60,                   // lea rdx,[r14+3*32]
    0x4c, 0x39, 0xea, 0x73, 0x12,             // cmp rdx,r13 / jae write
    0xf6, 0x44, 0x2a, 0x0c, 1, 0x74, 0x0b,    // test byte [rdx+rbp+0ch],1 / jz write
    0x48, 0x8b, 0x14, 0x2a,                   // mov rdx,[rdx+rbp]
    0x0f, 0x18, 0x8a, 0x94, 0, 0, 0,          // prefetcht0 [rdx+94h]
    0x41, 0x88, 0x84, 0x24, 0x90, 0, 0, 0,    // write: mov [r12+90h],al
    0x41, 0x80, 0xa4, 0x24, 0x94, 0, 0, 0, 0xbf, // and byte [r12+94h],0bfh
    0x4a, 0x8b, 0x4c, 0x35, 0x18,             // mov rcx,[rbp+r14+18h]
    0x4d, 0x85, 0xf8, 0x74, 0x0b,             // flags: test r8,r15 / jz pool
    0x48, 0x0f, 0xba, 0xe1, 0x2e,             // bt rcx,46
    0x0f, 0x82, 0x7b, 3, 0, 0,                // jc +4f2b09b
    0x4d, 0x85, 0xe4, 0x74, 0x59,             // pool: test r12,r12 / jz +4f2ad7e
    0x48, 0xc1, 0xe9, 0x21,                   // shr rcx,33
    0x83, 0xe1, 0x0f,                         // and ecx,15
    0x48, 0x8d, 0x15, 0x8d, 0x3a, 0xc9, 5,    // lea rdx,[rip+5c93a8dh]
    0x48, 0x8b, 0x14, 0xca,                   // mov rdx,[rdx+rcx*8]
];

/// # Safety
/// The verified program is mapped at base and no thread runs it yet.
pub(super) unsafe fn install(build: &str, base: usize) {
    if build != image::BUILD || !super::enabled(SWITCH) {
        return;
    }
    // SAFETY: this build contains the entire function, still idle.
    if let Err(why) = unsafe { place(base) } {
        crate::log::warn!("the engine: visibility prefetch left out: {why}");
    }
}

unsafe fn place(base: usize) -> Result<(), String> {
    let mut original = [0; LENGTH];
    if !image::read(base + PUBLISH, &mut original)
        || blake3::hash(&original).to_hex().as_str() != HASH
    {
        return Err("unexpected code at +0x4f2ab60".into());
    }
    // SAFETY: the complete routine matches, and change compares the span again before writing.
    unsafe {
        super::change(
            base,
            AT,
            &original[START..START + CODE.len()],
            CODE,
            "visibility prefetch",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::update_speed::{program_tests, title_code::image::Image};
    use std::time::Instant;

    #[test]
    fn other_code_is_left_alone() {
        let image = Image::new(&[]);
        image.write(PUBLISH, &[0xcc; LENGTH]);
        // SAFETY: an idle, readable page of the test's own.
        assert!(unsafe { place(image.base) }.is_err());
        assert_eq!(image.read(PUBLISH, LENGTH), [0xcc; LENGTH]);
    }

    #[test]
    #[ignore = "needs STRATA_TITLE_OPT_TEST_IMAGE (also run with STRATA_FAST_VISIBLE_RECORDS=0)"]
    fn switch_and_surrounding_code() {
        let base = program_tests::lay_out().base;
        let read = || {
            let mut bytes = [0; LENGTH];
            assert!(image::read(base + PUBLISH, &mut bytes));
            bytes
        };
        let mut expected = read();
        // SAFETY: the test never executes this copy. Spoil the branch back
        // from the old side path, outside the replaced span.
        unsafe {
            install("unknown", base);
            assert_eq!(read(), expected);
            let branch = (base + 0x4F2_B096) as *mut u8;
            *branch ^= 1;
            assert!(place(base).is_err());
            *branch ^= 1;
            assert_eq!(read(), expected);
            install(image::BUILD, base);
        }
        if crate::update_speed::enabled(SWITCH) {
            expected[START..START + CODE.len()].copy_from_slice(CODE);
        }
        assert_eq!(read(), expected);
    }

    type Record = [u64; 4];
    type Object = [u8; 512];
    type Publish = unsafe extern "system" fn(*mut Record, u32);

    // The function takes a batch, an object pool per kind and one nibble
    // per object per kind. The objects have no attachments (+20h/+28h),
    // so the following pass at +967e0 needs no other game state.
    struct Batch {
        objects: Vec<Object>,
        bits: Vec<u32>,
        records: Vec<Record>,
    }

    impl Batch {
        fn new(count: usize) -> Self {
            let mut objects = vec![[0; 512]; count];
            let mut seed = 0x1275_3891u32;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as usize
            };
            let mut records = Vec::with_capacity(count);
            for (i, object) in objects.iter_mut().enumerate() {
                object[0x90] = 0xcc;
                object[0x94] = 0xff;
                records.push([
                    object.as_mut_ptr() as u64,
                    1 << 32,
                    (next() & 0x7ff) as u64,
                    4,
                ]);
                records.swap(i, next() % (i + 1));
            }
            Self {
                objects,
                bits: vec![0; 16 * count.div_ceil(8)],
                records,
            }
        }

        // Both versions use exactly the same addresses. Keep the descriptor,
        // objects and bit arrays alive and stationary across all calls.
        fn with_publishers(
            &mut self,
            bases: [usize; 2],
            run: impl FnOnce([Publish; 2], &mut [Record]),
        ) {
            let pool = [self.objects.as_mut_ptr() as usize, size_of::<Object>()];
            let words = self.bits.len() / 16;
            let functions = bases.map(|base| {
                // SAFETY: private, hash-checked test images. Install distinct
                // phase masks for r15, [rsp+58h], rsi and rdi respectively.
                unsafe {
                    for (rva, mask) in [
                        (0x8FD_C4E0, 1u64),
                        (0x98E_6420, 2),
                        (0x8FD_C4E8, 4),
                        (0x98E_6428, 8),
                    ] {
                        // Also exercise the high end of the 56 phase bits.
                        ((base + rva) as *mut u64).write(mask | (mask << 52));
                    }
                    for kind in 0..16 {
                        ((base + 0xABB_E7C0 + 8 * kind) as *mut usize)
                            .write(pool.as_ptr() as usize);
                        ((base + 0xAB7_5FB0 + 16 * kind) as *mut usize)
                            .write(self.bits.as_mut_ptr().add(words * kind) as usize);
                    }
                    std::mem::transmute::<usize, Publish>(base + PUBLISH)
                }
            });
            run(functions, &mut self.records);
        }
    }

    fn images() -> [usize; 2] {
        let bases = [(); 2].map(|_| program_tests::lay_out().base);
        // SAFETY: private second copy before its first call.
        unsafe { place(bases[1]) }.unwrap();
        bases
    }

    #[test]
    #[ignore = "compares the two routines in STRATA_TITLE_OPT_TEST_IMAGE"]
    fn same_objects_records_and_pool_bits() {
        let bases = images();
        let guarded = Image::new(&[]);
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 31, 127, 128, 129, 319, 320] {
            let mut batch = Batch::new(n);
            let clean = batch.objects.clone();
            for round in 0..32 {
                let mut input = batch.records.clone();
                for (i, r) in input.iter_mut().enumerate() {
                    let kind = (i + round) % 16;
                    // Exercise either mask, their union, the bit-46 exit and
                    // all pool kinds. Avoid kind 3's unrelated external callback.
                    let phases = (i / 16 + round) % if kind == 3 { 8 } else { 16 };
                    let shift = if round < 16 { 8 } else { 60 };
                    r[2] = (phases as u64) << shift | (r[2] & 255);
                    r[3] = (kind as u64) << 33 | if (i / 8 + round) % 2 == 0 { 4 } else { 0 };
                    if (i + round * 3) % 7 == 0 {
                        r[3] |= 1 << 46;
                    }
                    match (i / 3 + round) % 11 {
                        0 => {
                            r[1] = 0;
                            r[0] = 1;
                        }
                        1 => r[0] = 0,
                        _ => {}
                    }
                }
                let mut execute = |which: usize| {
                    batch.objects.copy_from_slice(&clean);
                    batch.bits.fill(0x4210_8421);
                    let bytes = n * size_of::<Record>();
                    let at = 0x4000 - bytes;
                    let mut output = input.clone();
                    batch.with_publishers(bases, |functions, _| {
                        // SAFETY: a full batch ending at a no-access page.
                        // For zero records even the first address is inaccessible.
                        unsafe {
                            if bytes != 0 {
                                guarded.write(
                                    at,
                                    std::slice::from_raw_parts(input.as_ptr().cast(), bytes),
                                );
                            }
                            let start = (guarded.base + at) as *mut Record;
                            functions[which](start, n as u32);
                            if bytes != 0 {
                                std::ptr::copy_nonoverlapping(start, output.as_mut_ptr(), n);
                            }
                        }
                    });
                    (output, batch.objects.clone(), batch.bits.clone())
                };
                let (records, objects, bits) = execute(0);
                let (after, changed, flags) = execute(1);
                assert_eq!(records, after, "records n={n}, round={round}");
                assert!(objects == changed, "objects n={n}, round={round}");
                assert_eq!(bits, flags, "bits n={n}, round={round}");
            }
        }
    }

    fn median(mut samples: Vec<f64>) -> f64 {
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    }

    // Both versions run the whole routine including the follow-up pass.
    // Results are idempotent. Use the same data for A and B, warm both,
    // then report paired ABBA ratios to limit drift on a busy machine.
    fn measure([old, new]: [Publish; 2], records: &mut [Record], size: usize, case: &str) {
        const TOTAL: usize = 131_072;
        let n = records.len();
        let mut time = |f: Publish, repeat: usize| {
            let start = Instant::now();
            for _ in 0..repeat * (TOTAL / n) {
                for batch in records.chunks_exact_mut(size) {
                    // SAFETY: complete batches and live pools from with_publishers.
                    unsafe { f(batch.as_mut_ptr(), size as u32) };
                }
            }
            start.elapsed().as_secs_f64() * 1e9 / TOTAL as f64
        };
        time(old, 1);
        time(new, 1);
        for (label, other, repeats, rounds) in [
            ("same", old, 1, 7),
            ("twice", old, 2, 7),
            ("change", new, 1, 15),
        ] {
            let mut pairs = Vec::new();
            for _ in 0..rounds {
                let a1 = time(old, 1);
                let b1 = time(other, repeats);
                let b2 = time(other, repeats);
                let a2 = time(old, 1);
                pairs.push(((a1 + a2) * 0.5, (b1 + b2) * 0.5));
            }
            let a = median(pairs.iter().map(|p| p.0).collect());
            let b = median(pairs.iter().map(|p| p.1).collect());
            let ratio = median(pairs.iter().map(|p| p.1 / p.0).collect());
            println!(
                "{case}, count={n}, batch={size}, {label}  {a:.2} vs {b:.2} ns/record, median B/A {ratio:.3}"
            );
        }
    }

    #[test]
    #[ignore = "time both routines with STRATA_TITLE_OPT_TEST_IMAGE and --nocapture"]
    fn publication_cost() {
        let bases = images();
        for (n, size) in [(1, 1), (128, 128), (8192, 128), (32768, 32), (131072, 128)] {
            let mut batch = Batch::new(n);
            batch.with_publishers(bases, |functions, records| {
                measure(functions, records, size, "shuffled");
                if n == 32768 {
                    for r in records.iter_mut() {
                        r[2] &= 255;
                    }
                    measure(functions, records, size, "single locked OR");
                    for r in records.iter_mut() {
                        r[3] = 0;
                    }
                    measure(functions, records, size, "no object writes");
                }
            });
        }
    }
}
