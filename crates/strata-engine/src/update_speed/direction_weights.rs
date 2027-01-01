//! Select a triple of direction weights at +0x4da09d0. Modes 0 and 2 walk
//! triples of aligned rows. A candidate must strictly improve the minimum
//! of XYZ without increasing the number of negative weights. Ties keep the
//! earlier triple. Replace only this loop, leaving the other modes, frame,
//! and unwind information in the title.
use super::{image, title_code};

const SWITCH: &str = "STRATA_FAST_DIRECTION_WEIGHTS";
const FUNCTION: usize = 0x04da_09d0;
const LENGTH: usize = 0x2cb;
const HASH: &str = "be60a2f151d0cfd3bbdac8f66a45df083689424829eeea72804f88672ad4e90b";
const START: usize = 0x04da_0a29;
const END: usize = 0x04da_0b32;
const RETURN: usize = 0x04da_0b37;
const ONE: usize = 0x05fc_6ed8;
const THREE: usize = 0x0614_f808;

// At START: EAX = -1, ECX = positive count, XMM0 = direction, XMM3 = -FLT_MAX.
// RDX = direction, R8 = table header, R9 = result. RSI, RDI and XMM6..11
// are saved by the title. Keep the row pointer load and the reloads after a
// winning store, even when the output aliases an input.
//
// The fourth lane of each transposed row is +0. Keep that lane,
// operand order (including NaN payloads), both FMAs and the ordered MINs.
// Only the low lane of the minimum is needed for the strict comparison.
// The old blend and two horizontal adds count sign bits of nonzero lanes:
// CMPNEQ is true for NaNs, false for both zeros. OR with 1.0 never changes
// a sign bit. A sign mask and POPCNT give the same integer from 0 to 4.
core::arch::global_asm!(
    r"
    .text
    .globl strata_weights_begin
    .globl strata_weights_end
strata_weights_begin:
    xor esi, esi
    xor r11d, r11d
    mov edi, 3
    vxorps xmm1, xmm1, xmm1
2:
    vbroadcastss xmm8, xmm0
    vshufps xmm9, xmm0, xmm0, 0x55
    vshufps xmm10, xmm0, xmm0, 0xaa
3:
    mov r10, [r8 + 8]
    vmovaps xmm2, [r10 + r11]
    vmovaps xmm4, [r10 + r11 + 16]
    vmovaps xmm5, [r10 + r11 + 32]
    vunpcklps xmm6, xmm2, xmm5
    vunpcklps xmm7, xmm4, xmm1
    vunpckhps xmm2, xmm2, xmm5
    vunpckhps xmm4, xmm4, xmm1
    vunpcklps xmm5, xmm6, xmm7
    vunpckhps xmm6, xmm6, xmm7
    vunpcklps xmm4, xmm2, xmm4
    vmulps xmm5, xmm8, xmm5
    vmovaps xmm7, xmm9
    vfmadd213ps xmm7, xmm6, xmm5
    vmovaps xmm5, xmm10
    vfmadd213ps xmm5, xmm4, xmm7
    vshufps xmm6, xmm5, xmm5, 0x55
    vshufps xmm7, xmm5, xmm5, 0xaa
    vminss xmm6, xmm5, xmm6
    vminss xmm6, xmm6, xmm7
    vcomiss xmm6, xmm3
    jbe 4f
    vcmpneqps xmm7, xmm5, xmm1
    vandps xmm7, xmm7, xmm5
    vmovmskps r10d, xmm7
    popcnt r10d, r10d
    cmp r10d, edi
    ja 4f
    vmovaps [r9], xmm5
    lea eax, [rsi + rsi*2]
    vmovaps xmm3, xmm6
    mov edi, r10d
    vmovaps xmm0, [rdx]
    mov ecx, [r8 + 4]
    inc esi
    add r11, 48
    cmp esi, ecx
    jl 2b
    jmp 5f
4:
    inc esi
    add r11, 48
    cmp esi, ecx
    jl 3b
5:
strata_weights_end:
    "
);

unsafe extern "C" {
    static strata_weights_begin: u8;
    static strata_weights_end: u8;
}

fn replacement() -> Result<[u8; END - START], String> {
    let begin = &raw const strata_weights_begin;
    let end = &raw const strata_weights_end;
    let len = (end as usize).wrapping_sub(begin as usize);
    let mut bytes = [0xcc; END - START];
    if len == 0 || len > bytes.len() - 5 {
        return Err("weight loop does not fit".into());
    }
    // SAFETY: the two labels enclose one immutable block with only local branches.
    bytes[..len].copy_from_slice(unsafe { std::slice::from_raw_parts(begin, len) });
    // Skip the five-byte dispatch for the other modes and rejoin the epilogue.
    bytes[len] = 0xe9;
    bytes[len + 1..len + 5].copy_from_slice(&((RETURN - START - len - 5) as i32).to_le_bytes());
    Ok(bytes)
}

fn place(base: usize) -> Result<(), String> {
    let mut code = [0; LENGTH];
    if false
        || !image::read(base.saturating_add(FUNCTION), &mut code)
        || blake3::hash(&code).to_hex().as_str() != HASH
    {
        return Err(format!("unexpected code at +{FUNCTION:#x}"));
    }
    // The loop no longer reads these two RIP-relative constants.
    if !image::matches(base, ONE, &1.0f32.to_le_bytes())
        || !image::matches(base, THREE, &3.0f32.to_le_bytes())
    {
        return Err("unexpected weight constants".into());
    }
    let old = &code[START - FUNCTION..END - FUNCTION];
    // SAFETY: the entire function matched before startup. change rechecks
    // the displaced bytes. No other path enters the interior of this loop.
    unsafe { super::change(base, START, old, &replacement()?, "weight selector") }
}

fn supported() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("popcnt")
}

pub(super) fn install(base: usize) {
    if supported() {
        title_code::guard(
            SWITCH,
            "direction weights",
            "using the original scan",
            || place(base),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use title_code::image::Image;

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Row([f32; 4]);

    #[repr(C)]
    struct Table {
        unused: u32,
        count: i32,
        rows: *const Row,
    }

    type Select = unsafe extern "win64" fn(u32, *const Row, *const Table, *mut Row) -> u32;

    #[test]
    fn fits_and_rejects_unrecognized_code() {
        let patch = replacement().unwrap();
        let after = patch.iter().rposition(|&b| b != 0xcc).unwrap() + 1;
        assert_eq!(patch[after - 5], 0xe9);
        let jump = i32::from_le_bytes(patch[after - 4..after].try_into().unwrap());
        assert_eq!((START + after).wrapping_add_signed(jump as isize), RETURN);
        let image = Image::new(&[]);
        image.write(FUNCTION, &[0x90; LENGTH]);
        assert!(place(image.base).is_err());
        assert_eq!(image.read(FUNCTION, LENGTH), [0x90; LENGTH]);
    }

    fn retail() -> usize {
        static BASE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *BASE.get_or_init(|| crate::update_speed::program_tests::lay_out().base)
    }

    fn test_image() -> Image {
        let copy = Image::new(&[]);
        for (at, size) in [(FUNCTION, LENGTH), (ONE, 128), (THREE, 4), (0x0615_9bfc, 4)] {
            let mut bytes = vec![0; size];
            assert!(image::read(retail() + at, &mut bytes));
            copy.write(at, &bytes);
        }
        copy
    }

    #[test]
    #[ignore = "STRATA_TITLE_OPT_TEST_IMAGE, run again with STRATA_FAST_DIRECTION_WEIGHTS=0"]
    fn switch_controls_installation() {
        let copy = test_image();
        let off = std::env::var(SWITCH).is_ok_and(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "no" | "false"
            )
        });
        let mut weights = copy.read(FUNCTION, LENGTH);
        if !off && supported() {
            weights[START - FUNCTION..END - FUNCTION].copy_from_slice(&replacement().unwrap());
        }
        install(copy.base);
        assert_eq!(copy.read(FUNCTION, LENGTH), weights);
    }

    #[test]
    #[ignore = "STRATA_TITLE_OPT_TEST_IMAGE must point to retail 1.0.2.1"]
    fn rejects_changes_inside_and_outside_the_loop() {
        let copy = test_image();
        for at in [FUNCTION, START, END - 1, FUNCTION + LENGTH - 1, ONE, THREE] {
            let byte = copy.read(at, 1)[0];
            copy.write(at, &[byte ^ 1]);
            let before = copy.read(FUNCTION, LENGTH);
            assert!(place(copy.base).is_err(), "accepted change at +{at:#x}");
            assert_eq!(copy.read(FUNCTION, LENGTH), before);
            copy.write(at, &[byte]);
        }
    }

    // The selector is a leaf. Give its copy exactly the same RIP-relative
    // constants and keep the unmodified image as the independent reference.
    fn selectors() -> (Image, Select, Select) {
        assert!(supported());
        let copy = test_image();
        place(copy.base).unwrap();
        // SAFETY: lay_out checks the file hash. The functions share the
        // Win64 ABI and the copy is kept alive until the last call.
        unsafe {
            let before = std::mem::transmute::<usize, Select>(retail() + FUNCTION);
            let after = std::mem::transmute::<usize, Select>(copy.base + FUNCTION);
            (copy, before, after)
        }
    }

    fn next(seed: &mut u32) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed
    }

    fn finite(seed: &mut u32) -> Row {
        Row(std::array::from_fn(|_| {
            next(seed) as i32 as f32 / 2147483648.0
        }))
    }

    #[test]
    #[ignore = "STRATA_TITLE_OPT_TEST_IMAGE must point to retail 1.0.2.1"]
    fn matches_retail() {
        let (_copy, before, after) = selectors();
        let check = |mode, direction: Row, rows: &[Row], count, alias| {
            let table = Table {
                unused: 0,
                count,
                rows: rows.as_ptr(),
            };
            let run = |select: Select| {
                let mut output = Row([f32::NAN; 4]);
                let input = if alias { &raw const output } else { &direction };
                // SAFETY: all vectors are 16-byte aligned with three rows per
                // candidate. A nonpositive count never touches the rows.
                let index = unsafe { select(mode, input, &table, &raw mut output) };
                (index, output.0.map(f32::to_bits))
            };
            assert_eq!(
                run(before),
                run(after),
                "mode={mode} count={count} alias={alias}"
            );
        };
        let x = Row([1.0, 0.0, 0.0, 0.0]);
        for mode in [0, 1, 2, 3, 4, u32::MAX] {
            for count in [i32::MIN, -1, 0] {
                check(mode, x, &[], count, false);
            }
            // Ties and improving minima with a worse sign count.
            let rows = [-4., 0., 1., -4., 1., 1., -3., -2., 1., -2., -0., 2.]
                .map(|v| Row([v, 0., 0., 0.]));
            for count in 1..=4 {
                check(mode, x, &rows, count, false);
                check(mode, x, &rows, count, true);
            }
        }
        let mut seed = 0x04da_09d0;
        let mut rows = [x; 3 * 65];
        for n in 0..8192 {
            let count = 1 + next(&mut seed) as usize % 65;
            let mut row = || match n % 3 {
                0 => finite(&mut seed),
                1 => Row(std::array::from_fn(|_| f32::from_bits(next(&mut seed)))),
                _ => Row(std::array::from_fn(|_| {
                    let bits = [
                        0, 0x80000000, 1, 0x80000001, 0x3f800000, 0xbf800000, 0x7f800000,
                        0xff800000, 0x7fc01234, 0xff801234,
                    ];
                    f32::from_bits(bits[next(&mut seed) as usize % bits.len()])
                })),
            };
            for r in &mut rows[..3 * count] {
                *r = row();
            }
            check(n & 2, row(), &rows, count as i32, false);
        }
    }

    fn compare(label: &str, work: usize, mut batch: impl FnMut(usize)) {
        use std::time::Instant;
        let mut samples = [[0.; 15]; 2];
        for i in 0..=15 {
            for side in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                batch(side);
                if i > 0 {
                    samples[side][i - 1] = start.elapsed().as_nanos() as f64 / work as f64;
                }
            }
        }
        let [old, new] = samples.map(|mut s| {
            s.sort_by(f64::total_cmp);
            s[7]
        });
        println!("{label}: {old:.3} -> {new:.3} ns ({:.2}x)", old / new);
    }

    #[test]
    #[ignore = "STRATA_TITLE_OPT_TEST_IMAGE, --ignored --nocapture --test-threads=1"]
    fn bench_retail() {
        let (_copy, before, after) = selectors();
        let mut seed = 137;
        let directions: [Row; 256] = std::array::from_fn(|_| finite(&mut seed));
        let x = [Row([1., 0., 0., 0.]); 256];
        for (count, shape) in [
            (1, "random"),
            (4, "random"),
            (16, "random"),
            (64, "random"),
            (256, "random"),
            (64, "ties"),
            (64, "increasing"),
        ] {
            let inputs = if shape == "random" { &directions } else { &x };
            let rows: Vec<_> = (0..3 * count)
                .map(|i| match shape {
                    "ties" => x[0],
                    "increasing" => Row([(i / 3 + 1) as f32, 0., 0., 0.]),
                    _ => finite(&mut seed),
                })
                .collect();
            let table = Table {
                unused: 0,
                count,
                rows: rows.as_ptr(),
            };
            let rounds = 2048 / count;
            compare(
                &format!("call, {count} triples ({shape})"),
                rounds as usize * inputs.len(),
                |side| {
                    let select = [before, after][side];
                    let mut out = inputs[0];
                    for _ in 0..rounds {
                        for input in inputs {
                            // SAFETY: valid independent aligned buffers as above.
                            unsafe { select(2, input, &table, &mut out) };
                        }
                    }
                },
            );
        }
    }
}
