//! +67b730 calls +67b770 to join a graph and, conditionally, a second. The +48b4670 worker
//! dispatches callbacks and publishes continuations. Leave the waits, timers
//! and atomics alone. These two independent changes target sampled self time.
//!
//! At +50387a0 the engine partitions a list of 32-byte records, then finishes each
//! run of 2..=32 by insertion. Keep the partitioning and its exact order of ties.
//! The prologue, epilogue and unwind range stay intact. The only branches in
//! from outside the replaced instructions enter at +503ab58. The bounds patch
//! below has no external branch into its interior.

const SWITCH: &str = "STRATA_FAST_WORLD_RECORDS";
const SORT: usize = 0x0503_87A0;
const SORT_END: usize = 0x0503_AE7F;
const SORT_HASH: &str = "fb39d9a6722448585b99568530246a325dcb7691a334bc828c77297d20454d73";
const INSERT: usize = 0x0503_AB58;
const CALLBACK: usize = 0x0503_AE25;
const LEN: usize = CALLBACK - INSERT;

const MASK_A: usize = 0x05EB_7290;
const MASK_B: usize = 0x05EB_72C0;
const DESCENDING: usize = 0x056A_A2E0;
const FIRST_WORD: usize = 0x0260_3480;
// Unlike the other three this comparator is a real call in the original loop.
const LESS: &[u8] = &[0x48, 0x8b, 0x01, 0x48, 0x3b, 0x02, 0x0f, 0x92, 0xc0, 0xc3];

/// # Safety
/// The verified title is mapped at `base` and no thread has entered it yet.
pub(super) unsafe fn install(base: usize) {
    super::title_code::guard(
        SWITCH,
        "short runs of world records",
        "the original sort stays in place",
        || {
            // SAFETY: as for install.
            unsafe { place_sort(base) }
        },
    );
    super::title_code::guard(
        SWITCH,
        "world child bounds",
        "the original bounds loop stays in place",
        || {
            // SAFETY: as for install.
            unsafe { place_bounds(base) }
        },
    );
}

unsafe fn place_sort(base: usize) -> Result<(), String> {
    let mut old = vec![0; SORT_END - SORT];
    if !super::image::read(base + SORT, &mut old)
        || blake3::hash(&old).to_hex().as_str() != SORT_HASH
        || !super::image::matches(base, FIRST_WORD, LESS)
    {
        return Err("unrecognized world sort or comparator".into());
    }
    // SAFETY: the assembler emits exactly LEN bytes. The checked function
    // supplies the registers, branch destinations and AVX support used here.
    unsafe {
        super::change(
            base,
            INSERT,
            &old[INSERT - SORT..CALLBACK - SORT],
            &STRATA_WORLD_INSERT,
            "world insertion sort",
        )
    }
}

unsafe extern "C" {
    static STRATA_WORLD_INSERT: [u8; LEN];
}

// Position independent, copied once at startup. Local jumps only. The nine
// preceding bytes are the original cmp rax,rbp / je epilogue at +503ab4f.
// RDI = first, RAX = next, RBP = end. The prologue has already loaded the
// masks in RBX and R15, comparator A in R12 and the comparator in [rsp+32].
// Each specialized loop runs through the end, testing the comparator once.
core::arch::global_asm!(
    r#"
    .section .rdata,"dr"
    .p2align 5
.Lworld_done:
    .space 9
    .globl STRATA_WORLD_INSERT
STRATA_WORLD_INSERT:
    mov rcx, [rsp + 32]
    sub rcx, r12
    je .Lascending
    cmp rcx, {mask_b}
    je .Lmask_b
    cmp rcx, {descending}
    je .Ldescending
    cmp rcx, {first_word}
    jne .Lcallback
    xor ebx, ebx
    jmp .Lascending
.Lmask_b:
    mov rbx, r15

    // Unsigned (row[3] & mask, row[0]). CMP supplies the borrow from
    // the low word to SBB. Equal keys never move past one another.
.Lascending:
    mov rdx, [rax]
    mov r8, [rax + 24]
    mov rcx, rax
    and r8, rbx
    vmovups ymm0, [rax]
.Lbefore:
    mov r9, [rcx - 8]
    mov r10, r8
    and r9, rbx
    cmp rdx, [rcx - 32]
    sbb r10, r9
    jae .Lput
    vmovups ymm1, [rcx - 32]
    vmovups [rcx], ymm1
    sub rcx, 32
    cmp rcx, rdi
    jne .Lbefore
.Lput:
    vmovups [rcx], ymm0
    add rax, 32
    cmp rax, rbp
    jne .Lascending
    jmp .Lworld_done

    // +56aa2e0 chooses the transformation of BOTH keys from bit 39
    // of the incoming record. Hoist its two masks and its own key.
    // Keep the first-element test: if true the title moves the entire
    // prefix even if the transform changes the order within that prefix.
.Ldescending:
    mov r11, 0x7000000000
    mov rsi, 0x5000000000
.Lnext_desc:
    mov rdx, [rax]
    mov r8, [rax + 24]
    mov rcx, rdi
    vmovups ymm0, [rax]
    bt r8, 39
    sbb r9, r9
    and r9, r11
    mov r10, r9
    and r10, rsi
    mov r12, r9
    xor r12, r15

    mov r13, r8
    and r13, r9
    mov r14, r10
    sub r14, r13
    and r8, r12
    or r8, r14
.Lcompare_desc:
    mov r13, [rcx + 24]
    mov r14, r13
    and r14, r9
    mov rbx, r10
    sub rbx, r14
    and r13, r12
    or r13, rbx
    cmp [rcx], rdx
    sbb r13, r8
    jb .Lshift_desc
    cmp rcx, rdi
    jne .Lstore_desc
    lea rcx, [rax - 32]
    cmp rcx, rdi
    jne .Lcompare_desc
    jmp .Ladvance_desc
.Lshift_desc:
    cmp rcx, rdi
    je .Lprefix
    vmovups ymm1, [rcx]
    vmovups [rcx + 32], ymm1
    sub rcx, 32
    cmp rcx, rdi
    jne .Lcompare_desc
.Lstore_desc:
    vmovups [rcx + 32], ymm0
.Ladvance_desc:
    add rax, 32
    cmp rax, rbp
    jne .Lnext_desc
    jmp .Lworld_done
.Lprefix:
    mov rcx, rax
.Lcopy:
    vmovups ymm1, [rcx - 32]
    vmovups [rcx], ymm1
    sub rcx, 32
    cmp rcx, rdi
    jne .Lcopy
    vmovups [rdi], ymm0
    jmp .Ladvance_desc

    // Restore exactly the inputs of the generic comparator path.
.Lcallback:
    vmovups ymm0, [rax]
    mov r8, r13
    mov r13, rax
    vmovups [rsp + 48], ymm0
    jmp .Loriginal_callback
    .org STRATA_WORLD_INSERT + {len}, 0xcc
.Loriginal_callback:
    .text
    "#,
    mask_b = const MASK_B - MASK_A,
    descending = const DESCENDING as isize - MASK_A as isize,
    first_word = const FIRST_WORD as isize - MASK_A as isize,
    len = const LEN,
);

// In the type-6, non-virtual path, +53834ec reads the second half of a
// child's box. Start the two dependent owner loads while the matrix is
// being calculated, then hint at the box four children ahead. There is
// no new call or jump out of the function and no change in summation order.
const BOUNDS: usize = 0x0538_3290;
const BOUNDS_END: usize = 0x0538_3BA0;
const BOUNDS_HASH: &str = "d3fe80866de21d019c4f9b56e08ebaacd3606ef7aa65dc7eba5a9787b3d83db2";
const MATRIX: usize = 0x0538_3362;
const OWNER: usize = 0x0538_341F;
const SETUP: usize = 0x0538_344A;
const BODY: usize = 0x0538_348D;
const ADVANCE: usize = 0x0538_358C;
const EXIT: usize = 0x0538_359A;
const MATH: usize = ADVANCE - BODY;

unsafe fn place_bounds(base: usize) -> Result<(), String> {
    let mut old = [0; BOUNDS_END - BOUNDS];
    if !super::image::read(base + BOUNDS, &mut old)
        || blake3::hash(&old).to_hex().as_str() != BOUNDS_HASH
    {
        return Err("unrecognized bounds calculation".into());
    }
    // The eight bytes at OWNER load rcx = [rcx+8], rsi = [rcx+32].
    // From MATRIX to OWNER there are only register operations, reads
    // through RDX and stores to the private stack. No RIP operands.
    let old = &old[MATRIX - BOUNDS..EXIT - BOUNDS];
    let mut new = old.to_vec();
    new[..OWNER + 8 - MATRIX].rotate_right(8);
    let start = (&raw const STRATA_WORLD_BOUNDS).addr();
    let math = (&raw const STRATA_WORLD_MATH).addr().wrapping_sub(start);
    if (&raw const STRATA_WORLD_END).addr().wrapping_sub(start) != EXIT - SETUP
        || math != EXIT - SETUP - MATH - 9
    {
        return Err("bounds loop does not fit".into());
    }
    // SAFETY: fixed-size template below, with a gap for the original
    // position-independent loads, multiply-adds and min/max operations.
    let mut body = unsafe { STRATA_WORLD_BOUNDS };
    body[math..math + MATH].copy_from_slice(&old[BODY - MATRIX..ADVANCE - MATRIX]);
    new[SETUP - MATRIX..].copy_from_slice(&body);
    // SAFETY: the complete original function matched and nothing is running.
    unsafe { super::change(base, MATRIX, old, &new, "world bounds") }
}

unsafe extern "C" {
    static STRATA_WORLD_BOUNDS: [u8; EXIT - SETUP];
    static STRATA_WORLD_MATH: u8;
    static STRATA_WORLD_END: u8;
}

// Load the adjacent mask, +FLT_MAX and -FLT_MAX together. The addresses
// are relative to the ends of the loads in the *destination* image.
// MOVZX at +5383431 already cleared the high bits of ECX. The count
// minus one fits in 16 bits. A borrow ends the descending loop.
//
// DL records whether a child was found. On a hit the original body
// overwrites RDX with the transform table and ends with DL=1, so RDX
// is scratch only after the null test. Testing EDX skips nulls and,
// harmlessly, the hint for a pointer with a zero low word.
core::arch::global_asm!(
    r#"
    .section .rdata,"dr"
    .globl STRATA_WORLD_BOUNDS, STRATA_WORLD_MATH, STRATA_WORLD_END
STRATA_WORLD_BOUNDS:
    vmovups xmm1, [rip + {constants}]
    vshufps xmm6, xmm1, xmm1, 0xaa
    vshufps xmm11, xmm1, xmm1, 0x55
    vshufps xmm1, xmm1, xmm1, 0
    vbroadcastss xmm0, dword ptr [rip + {half}]
    mov rax, [rsi + 0x70]
    xor edx, edx
    shl ecx, 3
.Lworld_child:
    mov r10, [rax + rcx]
    test r10, r10
    je .Lworld_advance
    cmp ecx, 32
    jb .Lworld_math
    mov rdx, [rax + rcx - 32]
    test edx, edx
    je .Lworld_math
    prefetcht0 [rdx + 0x30]
.Lworld_math:
STRATA_WORLD_MATH:
    .space {math}
.Lworld_advance:
    sub ecx, 8
    jae .Lworld_child
STRATA_WORLD_END:
    .text
    "#,
    constants = const 0x05FC_6F4C - (SETUP + 8),
    half = const 0x05FC_6EDC - (SETUP + 32),
    math = const MATH,
);

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    type Row = [u64; 4];
    type Sort = unsafe extern "win64" fn(*mut Row, *mut Row, usize, usize);
    const ORDERS: [usize; 4] = [MASK_A, MASK_B, DESCENDING, FIRST_WORD];

    // The only import reached by these isolated sorts, via +503ae80.
    unsafe extern "C" {
        fn memmove(
            dst: *mut std::ffi::c_void,
            src: *const std::ffi::c_void,
            n: usize,
        ) -> *mut std::ffi::c_void;
    }

    struct Image(usize);

    impl Drop for Image {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: the test owns this entire allocation and has finished all calls.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }

    fn image() -> Image {
        let base = crate::update_speed::program_tests::lay_out().base;
        // SAFETY: this private image is writable. Wire just the verified
        // memmove import, without initializing or starting the game.
        unsafe { ((base + 0x0679_4360) as *mut usize).write(memmove as *const () as usize) };
        Image(base)
    }

    #[test]
    fn unfamiliar_code_is_untouched() {
        let copy = crate::update_speed::title_code::image::Image::new(&[]);
        for (start, end) in [(SORT, SORT_END), (BOUNDS, BOUNDS_END)] {
            copy.write(start, &vec![0x90; end - start]);
        }
        // SAFETY: both ranges are mapped and private to this test.
        unsafe {
            assert!(place_sort(copy.base).is_err());
            assert!(place_bounds(copy.base).is_err());
        }
        assert_eq!(copy.read(INSERT, LEN), vec![0x90; LEN]);
        assert_eq!(copy.read(MATRIX, EXIT - MATRIX), vec![0x90; EXIT - MATRIX]);
    }

    #[test]
    #[ignore = "STRATA_TITLE_OPT_TEST_IMAGE, run with the default and STRATA_FAST_WORLD_RECORDS=0"]
    fn install_respects_switch() {
        let copy = image();
        // SAFETY: this private image is mapped and idle.
        unsafe { install(copy.0) };
        let off = matches!(
            std::env::var(SWITCH)
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "off" | "false" | "no"
        );
        for (start, end, hash) in [
            (SORT, SORT_END, SORT_HASH),
            (BOUNDS, BOUNDS_END, BOUNDS_HASH),
        ] {
            let mut bytes = vec![0; end - start];
            assert!(super::super::image::read(copy.0 + start, &mut bytes));
            assert_eq!(blake3::hash(&bytes).to_hex().as_str() == hash, off);
        }
    }

    fn next(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn fill(rows: &mut [Row], seed: &mut u64, pattern: usize) {
        let large = rows.len() > 32;
        for (i, row) in rows.iter_mut().enumerate() {
            let (a, b) = (next(seed), next(seed));
            let (low, high) = match pattern {
                0 => (i as u64, 0),
                1 => (!(i as u64), 0),
                2 => (a & 3, b & 0x0001_0000_0003),
                3 => (0, b & !0x00f9_7fff_ffff),
                4 => (a, b & 0x0080_0000_0000),
                _ if large => (a, b & !0x0080_0000_0000),
                _ => (a, b),
            };
            *row = [low, i as u64, !b, high];
        }
    }

    unsafe extern "win64" fn other(a: *const Row, b: *const Row) -> bool {
        // SAFETY: the caller compares two complete records.
        unsafe { (*a)[2] < (*b)[2] }
    }

    fn run(base: usize, order: usize, rows: &mut [Row]) {
        // SAFETY: +50387a0 in the hash-checked image takes a half-open
        // range, initial partition budget and a comparator address.
        unsafe {
            let sort: Sort = std::mem::transmute(base + SORT);
            let cmp = if order == 0 {
                other as *const () as usize
            } else {
                base + order
            };
            let first = rows.as_mut_ptr();
            sort(first, first.add(rows.len()), rows.len(), cmp);
        }
    }

    #[test]
    #[ignore = "STRATA_TITLE_OPT_TEST_IMAGE, AVX2"]
    fn sort_agrees_with_retail() {
        let copy = image();
        let base = copy.0;
        let mut cases = Vec::new();
        let mut seed = 0x6885_e6a7_1f73_3b51;
        for order in ORDERS.into_iter().chain([0]) {
            for n in (0..=43).chain([63, 64, 65, 127, 257, 1024]) {
                for pattern in 0..40 {
                    let mut input = vec![[u64::MAX; 4]; n + 2];
                    fill(&mut input[1..=n], &mut seed, pattern);
                    let mut expected = input.clone();
                    run(base, order, &mut expected[1..=n]);
                    cases.push((order, input, expected));
                }
            }
        }

        // SAFETY: private copy, no other users. A mismatched comparator
        // must leave the whole loop unchanged.
        unsafe {
            let byte = (base + FIRST_WORD) as *mut u8;
            *byte ^= 1;
            assert!(place_sort(base).is_err());
            *byte ^= 1;
            place_sort(base).unwrap();
            assert!(place_sort(base).is_err());
        }
        for (order, mut records, expected) in cases {
            let n = records.len() - 2;
            run(base, order, &mut records[1..=n]);
            assert_eq!(
                records, expected,
                "order +{order:x}, {n} records including ties, payload and canaries"
            );
        }
    }

    #[test]
    #[ignore = "microbenchmark: STRATA_TITLE_OPT_TEST_IMAGE, AVX2, --nocapture"]
    fn bench_sort() {
        let (a, b) = (image(), image());
        let (before, after) = (a.0, b.0);
        // SAFETY: only the second, private image is changed.
        unsafe { place_sort(after).unwrap() };
        let mut seed = 0xd1c8_085c_7c1a_31e3;
        for order in ORDERS {
            for n in [2, 8, 24, 32, 128] {
                let count = 65536 / n;
                let mut source = vec![[0; 4]; n * count];
                for (i, rows) in source.chunks_exact_mut(n).enumerate() {
                    fill(rows, &mut seed, i % 10);
                }
                let mut batch = source.clone();
                measure(&format!("+{order:x} {n} records"), before, after, |base| {
                    batch.copy_from_slice(&source);
                    let t = Instant::now();
                    for rows in batch.chunks_exact_mut(n) {
                        run(base, order, rows);
                    }
                    let elapsed = t.elapsed().as_secs_f64() * 1e9 / count as f64;
                    std::hint::black_box(&batch);
                    elapsed
                });
            }
        }
    }

    // Same records, independently mapped functions. Interleave both orders
    // and report the median time per call, excluding preparation and copies.
    fn measure(label: &str, before: usize, after: usize, mut run: impl FnMut(usize) -> f64) {
        run(before);
        run(after);
        let mut a = Vec::new();
        let mut b = Vec::new();
        for _ in 0..13 {
            a.push(run(before));
            b.push(run(after));
            b.push(run(after));
            a.push(run(before));
        }
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        eprintln!(
            "{label}: {:.1} -> {:.1} ns/call ({:.1}%)",
            a[13],
            b[13],
            100.0 * b[13] / a[13]
        );
    }

    #[repr(C, align(64))]
    #[derive(Clone, Copy, Default)]
    struct Block([u32; 16]);

    type Bounds = unsafe extern "win64" fn(*const Block, *const Block, *mut u32, *mut u32, u8);

    // All pointers are to buffers in the fixture. Only type 6 with the
    // fifth argument clear has no virtual calls.
    struct Compound {
        root: [Block; 3],
        handle: [usize; 5],
        shape: [usize; 20],
    }

    impl Compound {
        fn new() -> Self {
            Self {
                root: [Block::default(); 3],
                handle: [0; 5],
                shape: [0; 20],
            }
        }

        fn wire(&mut self, children: &[usize], matrices: &[Block]) {
            assert_eq!(children.len(), matrices.len());
            assert!(children.len() <= u16::MAX as usize);
            self.shape[2] = 6;
            self.shape[14] = children.as_ptr() as usize;
            self.shape[15] = matrices.as_ptr() as usize;
            self.shape[19] = children.len() << 16;
            self.handle[4] = self.shape.as_ptr() as usize;
            // SAFETY: the first block is 64-byte aligned and owns this word.
            unsafe {
                self.root
                    .as_mut_ptr()
                    .cast::<usize>()
                    .add(1)
                    .write(self.handle.as_ptr() as usize)
            };
        }
    }

    #[test]
    #[ignore = "STRATA_TITLE_OPT_TEST_IMAGE, AVX2 and FMA"]
    fn bounds_agree_with_retail() {
        let (a, b) = (image(), image());
        let (before, after) = (a.0, b.0);
        // SAFETY: the two private functions have the same Win64 ABI.
        let (original, patched): (Bounds, Bounds) = unsafe {
            place_bounds(after).unwrap();
            assert!(place_bounds(after).is_err());
            (
                std::mem::transmute(before + BOUNDS),
                std::mem::transmute(after + BOUNDS),
            )
        };
        let mut seed = 0x9a30_5519_1639_5bd2;
        let mut model = Compound::new();
        let mut matrix = Block::default();
        for k in 0..=1024 {
            let n = if k == 1024 { 65535 } else { k % 97 };
            let mut boxes = vec![Block::default(); n];
            let mut matrices = boxes.clone();
            for b in model
                .root
                .iter_mut()
                .chain([&mut matrix])
                .chain(&mut boxes)
                .chain(&mut matrices)
            {
                b.0.fill_with(|| {
                    let v = next(&mut seed) as u32;
                    match k % 3 {
                        0 => ((v as i32) as f32 * 1e-8).to_bits(),
                        1 => v,
                        _ => [
                            0, 0x80000000, 1, 0x80000001, 0x7fc00123, 0x7f800000, 0xff800123,
                            0x7f7fffff,
                        ][v as usize % 8],
                    }
                });
            }
            let pointers: Vec<_> = boxes
                .iter()
                .map(|b| {
                    if k % 11 == 0 || next(&mut seed) & 7 == 0 {
                        0
                    } else {
                        b as *const Block as usize
                    }
                })
                .collect();
            model.wire(&pointers, &matrices);
            let call = |f: Bounds| {
                let mut out = Block([0x55555555; 16]);
                // SAFETY: the fixture is stationary, the non-null boxes and
                // every 64-byte transform live through both calls.
                unsafe {
                    f(
                        model.root.as_ptr(),
                        &matrix,
                        out.0.as_mut_ptr(),
                        out.0.as_mut_ptr().add(4),
                        0,
                    )
                };
                out.0
            };
            assert_eq!(call(original), call(patched), "case {k}, {n} children");
        }
    }

    #[test]
    #[ignore = "microbenchmark: STRATA_TITLE_OPT_TEST_IMAGE, AVX2 and FMA, --nocapture"]
    fn bench_bounds() {
        let (a, b) = (image(), image());
        let (before, after) = (a.0, b.0);
        // SAFETY: patch only our second copy.
        unsafe { place_bounds(after).unwrap() };
        let matrix = Block([1.0f32.to_bits(); 16]);
        let boxes = vec![matrix; 65536];
        let matrices = boxes.clone();
        let mut seed = 0x4ef0_3baa_44b7_a858;
        let mut pointers: Vec<_> = boxes.iter().map(|b| b as *const Block as usize).collect();
        for i in (1..pointers.len()).rev() {
            pointers.swap(i, next(&mut seed) as usize % (i + 1));
        }
        for n in [1, 4, 8, 16, 32, 64, 256] {
            let count = boxes.len() / n;
            let mut models: Vec<_> = (0..count).map(|_| Compound::new()).collect();
            for (i, m) in models.iter_mut().enumerate() {
                let start = i * n;
                m.wire(&pointers[start..start + n], &matrices[start..start + n]);
            }
            let mut out = Block::default();
            for scattered in [false, true] {
                let label = if scattered { "scattered" } else { "reused" };
                measure(&format!("{label} {n} children"), before, after, |base| {
                    // SAFETY: same fixed, non-virtual fixtures as in the differential test.
                    let f: Bounds = unsafe { std::mem::transmute(base + BOUNDS) };
                    let start = Instant::now();
                    for m in &models {
                        let root = if scattered { m } else { &models[0] };
                        unsafe {
                            f(
                                root.root.as_ptr(),
                                &matrix,
                                out.0.as_mut_ptr(),
                                out.0.as_mut_ptr().add(4),
                                0,
                            )
                        };
                    }
                    start.elapsed().as_secs_f64() * 1e9 / count as f64
                });
            }
        }
    }
}
