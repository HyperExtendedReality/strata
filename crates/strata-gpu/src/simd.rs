//! AVX2 loops for the replay's byte work (build target x86-64-v3, as vodka's
//! releases; `.cargo/config.toml`). Each has a scalar twin with the same
//! result, used without AVX2 and checked against it in tests.

/// Copies the dwords of `src` that differ from `dst` into `dst`, writing no
/// other dword (a CPU write to a neighbour survives). Returns the number
/// changed. Lengths: the shorter of the two, whole dwords only.
pub fn land_changed(src: &[u8], dst: &mut [u8]) -> usize {
    let len = src.len().min(dst.len()) & !3;
    #[cfg(target_arch = "x86_64")]
    if len >= 32 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked; both slices hold `len` bytes.
        return unsafe { land_changed_avx2(src.as_ptr(), dst.as_mut_ptr(), len) };
    }
    land_changed_scalar(&src[..len], &mut dst[..len], 0)
}

fn land_changed_scalar(src: &[u8], dst: &mut [u8], from: usize) -> usize {
    let mut changed = 0;
    let mut off = from;
    while off + 4 <= src.len().min(dst.len()) {
        if src[off..off + 4] != dst[off..off + 4] {
            dst[off..off + 4].copy_from_slice(&src[off..off + 4]);
            changed += 1;
        }
        off += 4;
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn land_changed_avx2(src: *const u8, dst: *mut u8, len: usize) -> usize {
    use std::arch::x86_64::*;
    let mut changed = 0usize;
    let mut off = 0;
    unsafe {
        while off + 32 <= len {
            let s = _mm256_loadu_si256(src.add(off).cast());
            let d = _mm256_loadu_si256(dst.add(off).cast());
            let eq = _mm256_cmpeq_epi32(s, d);
            let same = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32;
            if same != 0xff {
                // Lanes that differ: all-ones in `ne`; only they are stored.
                let ne = _mm256_xor_si256(eq, _mm256_set1_epi32(-1));
                _mm256_maskstore_epi32(dst.add(off).cast(), ne, s);
                changed += (8 - same.count_ones()) as usize;
            }
            off += 32;
        }
        let rest_src = std::slice::from_raw_parts(src, len);
        let rest_dst = std::slice::from_raw_parts_mut(dst, len);
        changed + land_changed_scalar(rest_src, rest_dst, off)
    }
}

/// Three-way landing: dwords where `gpu` differs from `baseline` go to
/// both `dst` and `baseline`; nothing else is written. Returns the number.
pub fn land_against_baseline(gpu: &[u8], baseline: &mut [u8], dst: &mut [u8]) -> usize {
    let len = gpu.len().min(baseline.len()).min(dst.len()) & !3;
    #[cfg(target_arch = "x86_64")]
    if len >= 32 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked; all three hold `len` bytes.
        return unsafe {
            land_baseline_avx2(gpu.as_ptr(), baseline.as_mut_ptr(), dst.as_mut_ptr(), len)
        };
    }
    land_baseline_scalar(&gpu[..len], &mut baseline[..len], &mut dst[..len], 0)
}

fn land_baseline_scalar(gpu: &[u8], baseline: &mut [u8], dst: &mut [u8], from: usize) -> usize {
    let mut changed = 0;
    let mut off = from;
    while off + 4 <= gpu.len() {
        if gpu[off..off + 4] != baseline[off..off + 4] {
            dst[off..off + 4].copy_from_slice(&gpu[off..off + 4]);
            baseline[off..off + 4].copy_from_slice(&gpu[off..off + 4]);
            changed += 1;
        }
        off += 4;
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn land_baseline_avx2(gpu: *const u8, base: *mut u8, dst: *mut u8, len: usize) -> usize {
    use std::arch::x86_64::*;
    let mut changed = 0usize;
    let mut off = 0;
    unsafe {
        while off + 32 <= len {
            let g = _mm256_loadu_si256(gpu.add(off).cast());
            let b = _mm256_loadu_si256(base.add(off).cast());
            let eq = _mm256_cmpeq_epi32(g, b);
            let same = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32;
            if same != 0xff {
                let ne = _mm256_xor_si256(eq, _mm256_set1_epi32(-1));
                _mm256_maskstore_epi32(dst.add(off).cast(), ne, g);
                _mm256_maskstore_epi32(base.add(off).cast(), ne, g);
                changed += (8 - same.count_ones()) as usize;
            }
            off += 32;
        }
        changed
            + land_baseline_scalar(
                std::slice::from_raw_parts(gpu, len),
                std::slice::from_raw_parts_mut(base, len),
                std::slice::from_raw_parts_mut(dst, len),
                off,
            )
    }
}

/// Whether `bytes` are all zero (32 bytes a step with AVX2).
pub fn all_zero(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked; reads stay inside `bytes`.
        return unsafe { all_zero_avx2(bytes) };
    }
    bytes.iter().all(|&b| b == 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn all_zero_avx2(bytes: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let p = bytes.as_ptr();
    let n = bytes.len() & !127;
    let mut off = 0;
    unsafe {
        while off < n {
            let a = _mm256_or_si256(
                _mm256_loadu_si256(p.add(off).cast()),
                _mm256_loadu_si256(p.add(off + 32).cast()),
            );
            let b = _mm256_or_si256(
                _mm256_loadu_si256(p.add(off + 64).cast()),
                _mm256_loadu_si256(p.add(off + 96).cast()),
            );
            let v = _mm256_or_si256(a, b);
            if _mm256_testz_si256(v, v) == 0 {
                return false;
            }
            off += 128;
        }
    }
    bytes[n..].iter().all(|&b| b == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(n: usize, seed: u32) -> Vec<u8> {
        let mut x = seed.wrapping_mul(2_654_435_761).max(1);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect()
    }

    #[test]
    fn avx2_landing_matches_the_scalar_loop() {
        for n in [0, 4, 28, 32, 36, 100, 1024, 4099] {
            let src = bytes(n, 1);
            let mut dst = src.clone();
            // Change about a third of the dwords.
            for (i, b) in dst.iter_mut().enumerate() {
                if (i / 4) % 3 == 0 {
                    *b = b.wrapping_add(1);
                }
            }
            let mut want = dst.clone();
            let want_n = land_changed_scalar(&src[..n & !3], &mut want[..n & !3], 0);
            let got_n = land_changed(&src, &mut dst);
            assert_eq!((got_n, &dst), (want_n, &want), "n={n}");
        }
    }

    #[test]
    fn avx2_baseline_landing_matches_the_scalar_loop() {
        for n in [0, 32, 40, 1000, 4096] {
            let gpu = bytes(n, 2);
            let mut base = gpu.clone();
            for (i, b) in base.iter_mut().enumerate() {
                if (i / 4) % 5 == 1 {
                    *b ^= 0x40;
                }
            }
            let mut dst = bytes(n, 3);
            let (mut wb, mut wd) = (base.clone(), dst.clone());
            let want =
                land_baseline_scalar(&gpu[..n & !3], &mut wb[..n & !3], &mut wd[..n & !3], 0);
            let got = land_against_baseline(&gpu, &mut base, &mut dst);
            assert_eq!((got, &base, &dst), (want, &wb, &wd), "n={n}");
        }
    }

    #[test]
    fn all_zero_finds_one_set_byte_anywhere() {
        for n in [0, 63, 64, 128, 300, 4096] {
            let mut v = vec![0u8; n];
            assert!(all_zero(&v));
            for at in [0, n / 2, n.saturating_sub(1)] {
                if n > 0 {
                    v[at] = 1;
                    assert!(!all_zero(&v), "n={n} at={at}");
                    v[at] = 0;
                }
            }
        }
    }
}
