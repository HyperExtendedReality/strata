//! Two inner operations of the scene workers. The joins at +a612a0 and +8c4e70,
//! the dependency counters and the virtual dispatchers are left alone.

const SWITCH: &str = "STRATA_FAST_SCENE_WORKERS";
const TASK: usize = 0x0044_be70;
const CLEAR: usize = 0x0044_c091;
const UPDATE: usize = 0x0275_04f0;
const XY: usize = 0x0275_0620;
const UNPACK: usize = 0x04dc_3790;

// +5281e20 -> +44bd70 -> slot 0x48 -> +5281fa0 -> slot 0x50 -> +44be70.
// Bit 18 selects the first slot from +68, otherwise start at zero. Clear that
// flag and bit 0 as before. For starts 0..4 retail touches both words
// at +ca. Clear bits 3*i+1, first <= i < 9, with one mask on the same
// dword that the task masks at +44c393. Shifting out the prefix and back
// leaves earlier slots alone. Starts 5..8 still touch only the high word.
// Keep the signed upper bound and the word loop for negative starts too.
// Its 16-bit rotate takes the low four index bits. Stepping by three
// reaches 28 exactly when the old counter reaches zero, even on wrap.
// At +44c0e5 flags and eax/edx/r8d are dead, and mov cl,1 completes ecx.
#[rustfmt::skip]
const CLEAR_SLOTS: [u8; 84] = [
    0x31, 0xc9,                                  // xor ecx,ecx
    0x0f, 0xba, 0xf0, 0x12,                      // btr eax,18
    0x73, 0x03,                                  // jnc +44c09c
    0x8b, 0x4e, 0x68,                            // mov ecx,[rsi+68h]
    0x24, 0xfe,                                  // and al,feh
    0x89, 0x86, 0xc4, 0, 0, 0,                   // mov [rsi+c4h],eax
    0x83, 0xf9, 8, 0x7f, 0x3c,                   // cmp ecx,8 / jg +44c0e5
    0x83, 0xf9, 4, 0x77, 0x16,                   // cmp ecx,4 / ja +44c0c4
    0x8d, 0x0c, 0x49,                            // lea ecx,[rcx+rcx*2]
    0xb8, 0x92, 0x24, 0x49, 0x02,                // mov eax,02492492h
    0xd3, 0xe8, 0xd3, 0xe0, 0xf7, 0xd0,          // shr eax,cl / shl eax,cl / not eax
    0x21, 0x86, 0xca, 0, 0, 0,                   // and [rsi+cah],eax
    0xeb, 0x21,                                  // jmp +44c0e5
    0x8d, 0x54, 0x49, 1,                         // lea edx,[rcx+rcx*2+1]
    0x89, 0xd1,                                  // mov ecx,edx
    0xb8, 0xfe, 0xff, 0xff, 0xff,                // mov eax,-2
    0x66, 0xd3, 0xc0,                            // rol ax,cl
    0xc1, 0xe9, 4,                               // shr ecx,4
    0x66, 0x21, 0x84, 0x4e, 0xca, 0, 0, 0,       // and [rsi+rcx*2+cah],ax
    0x83, 0xc2, 3,                               // add edx,3
    0x83, 0xfa, 28, 0x75, 0xe3,                  // cmp edx,28 / jne +44c0c8
];

// +395d660 -> +3be2840 -> +27504f0. Both calls to +4dc3790 receive
// identical copies of xmm8. Its unpack, signed shift, conversion and
// shufpd 3 produce words [6,7,6,7] as floats. Select those words first.
// Keep all four FMA lanes, operand order, scale address and the zero upper
// lanes of the two scalar loads. The later Z decode can see a new position.
#[rustfmt::skip]
const DECODE_ONCE: [u8; 39] = [
    0xc4, 0xc1, 0x79, 0x70, 0xc8, 0xff,           // vpshufd xmm1,xmm8,ffh
    0xc4, 0xe2, 0x79, 0x23, 0xc9,                 // vpmovsxwd xmm1,xmm1
    0xc5, 0xf8, 0x5b, 0xc9,                       // vcvtdq2ps xmm1,xmm1
    0xc4, 0xe2, 0x39, 0x98, 0x0d, 0x58, 0x96, 0xa0, 0x03, // vfmadd132ps xmm1,xmm8,[+6159c90]
    0xc4, 0xe3, 0x71, 0x21, 0xf1, 0x0e,           // vinsertps xmm6,xmm1,xmm1,0eh
    0xc4, 0xe3, 0x71, 0x21, 0xf9, 0x4e,           // vinsertps xmm7,xmm1,xmm1,4eh
    0xeb, 0x0f, 0x90,                             // jmp +2750655 / nop
];

/// # Safety
/// The verified retail image at `base` is idle until installation finishes.
pub(super) unsafe fn install(base: usize) -> Result<(), String> {
    if !super::enabled(SWITCH)
        || false
        || !is_x86_feature_detected!("avx2")
        || !is_x86_feature_detected!("fma")
    {
        return Ok(());
    }
    // Check both entire callers (including the branches and continuations)
    // and the helper. Use only the verified bytes as the patch expectations.
    let check = |at, bytes: &mut [u8], hash: &str| {
        super::image::read(base + at, bytes) && blake3::hash(bytes).to_hex().as_str() == hash
    };
    let mut task = [0; 0xcfc];
    let mut update = [0; 0x25d];
    if !check(
        TASK,
        &mut task,
        "473ed0eb9618699d0f359a8ba76231639b0c6a60610eee9271c942610b0dcb49",
    ) || !check(
        UPDATE,
        &mut update,
        "b2287ec69e731328e5c1ce387689cea5ae5d3ba463662e8a1950565a6b2f6e28",
    ) || !check(
        UNPACK,
        &mut [0; 0x24],
        "abf2cbad830a07a0ae83b0d52bd7317ef1d6fe763e4c6996cebd5a2d711581ab",
    ) {
        crate::log::warn!("{SWITCH}: scene worker code differs, keeping retail");
        return Ok(());
    }
    let sites = [
        (CLEAR, &task[CLEAR - TASK..][..CLEAR_SLOTS.len()]),
        (XY, &update[XY - UPDATE..][..DECODE_ONCE.len()]),
    ];
    // SAFETY: both changes fit the verified instructions in the idle image.
    unsafe {
        super::patch_pair::apply(base, SWITCH, sites, |i, at, old| {
            let new: &[u8] = if i == 0 { &CLEAR_SLOTS } else { &DECODE_ONCE };
            crate::detour::patch(at, old, new).map_err(|e| e.to_string())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::update_speed::program_tests::lay_out;
    use std::time::Instant;

    #[derive(Clone, Debug, PartialEq, Eq)]
    #[repr(C, align(16))]
    struct Record([u32; 64]);

    type Task = unsafe extern "win64" fn(*mut Record, *mut Record, f32) -> u32;
    type Decode = unsafe extern "win64" fn(*mut Record);

    // Capture the slot bits when the task first sees them, before the later
    // unconditional masks could hide a difference.
    unsafe extern "win64" fn visit(node: *mut Record, _: i32, _: u32) -> u32 {
        // SAFETY: this is our sole callback on the synthetic node below.
        unsafe {
            (*node).0[60] = (*node).0[0xc8 / 4];
            (*node).0[61] = (*node).0[0xcc / 4];
            (*node).0[62] = (*node).0[0xc4 / 4];
            (*node).0[63] = 1;
        }
        0
    }

    fn pair(capture_status: bool) -> [(Task, Decode); 2] {
        assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
        let retail = lay_out().base;
        let patched = lay_out().base;
        // SAFETY: both private test mappings have the complete verified image.
        unsafe {
            let original = |at, len| std::slice::from_raw_parts((retail + at) as *const u8, len);
            let unchanged = || {
                for (at, len) in [(TASK, 0xcfc), (UPDATE, 0x25d)] {
                    assert!(super::super::image::matches(patched, at, original(at, len)));
                }
            };
            let byte = (patched + UNPACK) as *mut u8;
            *byte ^= 1;
            install(patched).unwrap();
            unchanged();
            *byte ^= 1;
            install(patched).unwrap();
            if !super::super::enabled(SWITCH) {
                unchanged();
            } else {
                assert!(super::super::image::matches(patched, CLEAR, &CLEAR_SLOTS));
                assert!(super::super::image::matches(patched, XY, &DECODE_ONCE));
            }
        }
        [retail, patched].map(|base| {
            // Keep the retail stack frame, nonvolatile saves, input load and
            // calls. Bypass unrelated entity state and return through its
            // epilogue. Record the three live vectors and MXCSR on exit.
            // SAFETY: only this test executes the two private images.
            unsafe {
                let put = |at: usize, code: &[u8]| {
                    let addr = base + at;
                    let old = std::slice::from_raw_parts(addr as *const u8, code.len()).to_vec();
                    crate::detour::patch(addr, &old, code).unwrap();
                };
                // rsi = rcx, save/load MXCSR at +30/+34, jump to +275061b.
                put(
                    0x275051d,
                    &[
                        0x48, 0x89, 0xce, 0x0f, 0xae, 0x5e, 0x30, 0x0f, 0xae, 0x56, 0x34, 0xe9,
                        0xee, 0, 0, 0,
                    ],
                );
                // Store xmm6/7/8, save/restore MXCSR, jump to +27505c6.
                put(
                    0x2750655,
                    &[
                        0xc5, 0xf8, 0x29, 0x36, 0xc5, 0xf8, 0x29, 0x7e, 0x10, 0xc5, 0x78, 0x29,
                        0x46, 0x20, 0x0f, 0xae, 0x5e, 0x38, 0x0f, 0xae, 0x56, 0x30, 0xe9, 0x56,
                        0xff, 0xff, 0xff,
                    ],
                );
                if !capture_status {
                    // Leave the vector stores in the benchmark. Serializing
                    // the FP environment on every call would dwarf the decode.
                    const NOP8: &[u8] = &[0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0];
                    put(0x2750520, NOP8);
                    put(0x2750663, NOP8);
                }
                (
                    std::mem::transmute::<usize, Task>(base + TASK),
                    std::mem::transmute::<usize, Decode>(base + UPDATE),
                )
            }
        })
    }

    fn node(table: &[usize; 27], count: u32, flags: u32, bits: u32) -> Record {
        let mut n = Record([0; 64]);
        let ptr = table.as_ptr() as usize;
        n.0[0] = ptr as u32;
        n.0[1] = (ptr >> 32) as u32;
        n.0[0x68 / 4] = count;
        n.0[0xc0 / 4] = 0xc0;
        n.0[0xc4 / 4] = flags;
        n.0[0xc8 / 4] = bits << 16 | 0x5aa5;
        n.0[0xcc / 4] = bits >> 16 | 0xdead_0000;
        n
    }

    #[test]
    #[ignore = "requires STRATA_TITLE_OPT_TEST_IMAGE (retail 1.0.2.1)"]
    fn workers_match_retail() {
        let workers = pair(true);
        let table = [visit as *const () as usize; 27];
        let mut seed = 0x1ad8_a619u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for i in 0..65536u32 {
            let count = (i >> 1) % 10;
            let flags = (i & 1) << 18 | (i >> 5 & 1);
            let bits = match i / 20 {
                0 => 0,
                1 => !0,
                2..=33 => 1 << (i / 20 - 2),
                _ => random(),
            };
            let [a, b] = workers.map(|(task, _)| {
                let mut n = node(&table, count, flags, bits);
                let mut ctx = Record([0; 64]);
                ctx.0[6] = 1000;
                // SAFETY: 0..=9 null child slots, no queued work and one local virtual method.
                let result = unsafe { task(&mut ctx, &mut n, 1.0 / 60.0) };
                assert_eq!(n.0[63], 1);
                (result, ctx, n)
            });
            assert_eq!(a, b, "count={count} flags={flags:x} bits={bits:x}");

            let mut input = Record([0; 64]);
            // All rounding modes, both FTZ and DAZ settings. Include signed
            // zero, subnormals, infinities, signalling and quiet NaNs.
            input.0[13] = 0x1f80 | ((i & 7) << 13) | ((i & 8) << 3);
            let edge = [
                0, 0x80000000, 1, 0x807fffff, 0x7f800000, 0xff800000, 0x7f800001, 0xffc12345,
            ];
            for x in &mut input.0[28..31] {
                *x = if i < 128 {
                    edge[(i >> 4) as usize]
                } else {
                    random()
                };
            }
            input.0[31] = i | (i.reverse_bits() & 0xffff0000);
            let [a, b] = workers.map(|(_, decode)| {
                let mut value = input.clone();
                // SAFETY: aligned input and output slots, all FP exceptions masked.
                unsafe { decode(&mut value) };
                value
            });
            assert_eq!(a, b, "packed input {:x?}", &input.0[28..32]);
        }
    }

    #[test]
    #[ignore = "microbenchmark with STRATA_TITLE_OPT_TEST_IMAGE, run in release mode"]
    fn benchmark_workers() {
        let workers = pair(false);
        let table = [visit as *const () as usize; 27];
        // Short ABBA blocks keep scheduler interruptions out of most pairs.
        const N: u32 = 1024;
        const PAIRS: usize = 501;
        for (label, count, flags) in [
            ("reset", 0, 0),
            ("reset with four slots", 4, 0),
            ("zero start", 0, 1 << 18),
            ("partial", 3, 1 << 18),
            ("upper word", 5, 1 << 18),
            ("last slot", 8, 1 << 18),
            ("skip", 9, 1 << 18),
            ("mixed", 0, 0),
            ("decode", 0, 0),
        ] {
            let mut ctx = Record([0; 64]);
            let mut n = node(&table, count, flags, !0);
            let mut value = Record([0; 64]);
            value.0[13] = 0x1f80;
            value.0[28..32].copy_from_slice(&[0x40000000, 0x41600000, 0x3f800000, 0xfffe0021]);
            let mixed = label == "mixed";
            let mut time = |index: usize| {
                let (task, decode) = workers[index];
                let start = Instant::now();
                if label == "decode" {
                    for _ in 0..N {
                        // SAFETY: same controlled inputs as the differential test.
                        unsafe { decode(&mut value) };
                    }
                } else {
                    ctx.0[6] = N + 1;
                    for i in 0..N {
                        if mixed {
                            let selector = i.wrapping_mul(0x9e3779b9);
                            n.0[0x68 / 4] = (selector >> 25) % 10;
                            n.0[0xc4 / 4] = selector & (1 << 18);
                        } else {
                            n.0[0xc4 / 4] = flags;
                        }
                        n.0[0xc8 / 4] = !0;
                        n.0[0xcc / 4] = !0;
                        // SAFETY: same single-method, null-child fixture as above.
                        unsafe { task(&mut ctx, &mut n, 1.0 / 60.0) };
                    }
                }
                start.elapsed().as_secs_f64() * 1e9 / N as f64
            };
            time(0);
            time(1);
            let mut samples = [Vec::new(), Vec::new(), Vec::new()];
            for _ in 0..PAIRS {
                let (a, b, c, d) = (time(0), time(1), time(1), time(0));
                samples[0].push((a + d) * 0.5);
                samples[1].push((b + c) * 0.5);
                samples[2].push((a + d - b - c) * 0.5);
            }
            let [before, after, saved] = samples.map(|mut values| {
                values.sort_by(f64::total_cmp);
                values[PAIRS / 2]
            });
            eprintln!("{label}: {before:.2} -> {after:.2} ns, paired median saved {saved:.2} ns");
        }
    }
}
