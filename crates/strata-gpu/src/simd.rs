//! AVX2 loops for the replay's byte work (`.cargo/config.toml`). Each has a
//! scalar twin with the same result, used without AVX2 and checked against it in
//! tests.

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

/// Address ranges, kept as two flat arrays so that a search over them compares
/// sixteen at a time.
#[derive(Default, Clone, Debug)]
pub struct Spans {
    starts: Vec<u64>,
    ends: Vec<u64>,
    /// Around all of them: most searches end here.
    low: u64,
    high: u64,
    /// A bit for each 64 KiB page a range covers, by a hash of its number: a
    /// short search whose pages have none set finds nothing. The ranges of
    /// a batch's stores lie all over title memory, so `low` and `high` turn
    /// few searches away.
    pages: PageBits,
}

const PAGE_SHIFT: u32 = 16;
const PAGE_BITS: usize = 1 << 12;
/// Searches longer than this many pages go through the ranges.
const PAGES_ASKED: u64 = 4;

#[derive(Clone, Debug)]
pub struct PageBits([u64; PAGE_BITS / 64]);

impl Default for PageBits {
    fn default() -> Self {
        Self([0; PAGE_BITS / 64])
    }
}

/// The first and last page of `start..end`; of an empty range, `start`'s.
fn pages_of(start: u64, end: u64) -> (u64, u64) {
    let first = start >> PAGE_SHIFT;
    (first, (end.max(start + 1) - 1) >> PAGE_SHIFT)
}

impl PageBits {
    fn bit(page: u64) -> (usize, u64) {
        let h = (page ^ page >> 12) as usize % PAGE_BITS;
        (h / 64, 1 << (h % 64))
    }

    pub fn clear(&mut self) {
        self.0 = [0; PAGE_BITS / 64];
    }

    pub fn union_with(&mut self, other: &Self) {
        for (a, &b) in self.0.iter_mut().zip(&other.0) {
            *a |= b;
        }
    }

    pub fn add(&mut self, start: u64, end: u64) {
        let (first, last) = pages_of(start.min(u64::MAX - 1), end);
        if last - first >= PAGE_BITS as u64 {
            self.0 = [!0; PAGE_BITS / 64];
            return;
        }
        for page in first..=last {
            let (word, bit) = Self::bit(page);
            self.0[word] |= bit;
        }
    }

    pub fn may_hold(&self, start: u64, end: u64) -> bool {
        let (first, last) = pages_of(start.min(u64::MAX - 1), end);
        last - first >= PAGES_ASKED
            || (first..=last).any(|page| {
                let (word, bit) = Self::bit(page);
                self.0[word] & bit != 0
            })
    }
}

impl Spans {
    pub fn len(&self) -> usize {
        self.starts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    pub fn clear(&mut self) {
        if !self.starts.is_empty() {
            self.pages = PageBits::default();
        }
        self.starts.clear();
        self.ends.clear();
    }

    pub fn get(&self, i: usize) -> (u64, u64) {
        (self.starts[i], self.ends[i])
    }

    pub fn bounds(&self) -> Option<(u64, u64)> {
        (!self.starts.is_empty()).then_some((self.low, self.high))
    }

    pub fn page_bits(&self) -> &PageBits {
        &self.pages
    }

    fn widen(&mut self, start: u64, end: u64) {
        if self.starts.is_empty() {
            (self.low, self.high) = (start, end);
        } else {
            (self.low, self.high) = (self.low.min(start), self.high.max(end));
        }
    }

    pub fn push(&mut self, start: u64, end: u64) {
        self.widen(start, end);
        self.pages.add(start, end);
        self.starts.push(start);
        self.ends.push(end);
    }

    /// Makes range `i` reach over `start..end` too.
    pub fn grow(&mut self, i: usize, start: u64, end: u64) {
        self.widen(start, end);
        self.starts[i] = self.starts[i].min(start);
        self.ends[i] = self.ends[i].max(end);
        self.pages.add(self.starts[i], self.ends[i]);
    }

    /// The first range from number `from` on that overlaps `start..end`.
    pub fn overlap(&self, from: usize, start: u64, end: u64) -> Option<usize> {
        if self.starts.is_empty()
            || self.low >= end
            || start >= self.high
            || !self.pages.may_hold(start, end)
        {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        if self.starts.len() >= from + 16 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked; the two arrays are of one length.
            return unsafe { overlap_avx2(&self.starts, &self.ends, from, start, end) };
        }
        overlap_scalar(&self.starts, &self.ends, from, start, end)
    }
}

fn overlap_scalar(
    starts: &[u64],
    ends: &[u64],
    from: usize,
    start: u64,
    end: u64,
) -> Option<usize> {
    (from..starts.len()).find(|&i| starts[i] < end && start < ends[i])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn overlap_avx2(
    starts: &[u64],
    ends: &[u64],
    from: usize,
    start: u64,
    end: u64,
) -> Option<usize> {
    use std::arch::x86_64::*;
    // There is no unsigned comparison: both sides moved by half the range.
    let half = _mm256_set1_epi64x(i64::MIN);
    let (first, last) = (
        _mm256_xor_si256(_mm256_set1_epi64x(start as i64), half),
        _mm256_xor_si256(_mm256_set1_epi64x(end as i64), half),
    );
    let mut i = from;
    while i + 16 <= starts.len() {
        // SAFETY: sixteen of each from `i` on.
        let four = |k: usize| unsafe {
            let s = _mm256_loadu_si256(starts.as_ptr().add(i + k).cast());
            let e = _mm256_loadu_si256(ends.as_ptr().add(i + k).cast());
            _mm256_and_si256(
                _mm256_cmpgt_epi64(last, _mm256_xor_si256(s, half)),
                _mm256_cmpgt_epi64(_mm256_xor_si256(e, half), first),
            )
        };
        let (a, b, c, d) = (four(0), four(4), four(8), four(12));
        let any = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
        if _mm256_testz_si256(any, any) == 0 {
            let bits = |m| _mm256_movemask_pd(_mm256_castsi256_pd(m)) as u32;
            let hits = bits(a) | bits(b) << 4 | bits(c) << 8 | bits(d) << 12;
            return Some(i + hits.trailing_zeros() as usize);
        }
        i += 16;
    }
    overlap_scalar(starts, ends, i, start, end)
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
    /// The page bits turn a search away only where the ranges would.
    #[test]
    fn page_bits_hide_no_range() {
        let mut x = 3u64;
        let mut next = move |m: u64| {
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d).rotate_left(17) ^ 0x9e37;
            x % m
        };
        for _ in 0..300 {
            let mut spans = super::Spans::default();
            let mut plain: Vec<(u64, u64)> = Vec::new();
            for _ in 0..1 + next(40) {
                let s = next(1 << 30);
                let len = match next(8) {
                    0 => 0,
                    1 => next(1 << 29),
                    _ => next(1 << 17),
                };
                if !plain.is_empty() && next(4) == 0 {
                    let i = next(plain.len() as u64) as usize;
                    spans.grow(i, s, s + len);
                    plain[i] = (plain[i].0.min(s), plain[i].1.max(s + len));
                } else {
                    spans.push(s, s + len);
                    plain.push((s, s + len));
                }
            }
            for _ in 0..200 {
                let at = next(plain.len() as u64) as usize;
                let near = plain[at];
                let s = match next(3) {
                    0 => next(1 << 30),
                    1 => near.0.saturating_sub(next(64)),
                    _ => near.1.saturating_sub(next(64)),
                };
                let bits = 1 + next(20);
                let e = s + next(1 << bits);
                let want = plain.iter().position(|&(a, b)| a < e && s < b);
                assert_eq!(spans.overlap(0, s, e), want, "{s:#x}..{e:#x}");
            }
            spans.clear();
            assert_eq!(spans.overlap(0, 0, u64::MAX), None);
        }
    }

    /// `cargo test --release -p strata-gpu spans_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn spans_cost() {
        for n in [16u64, 128, 1024] {
            let mut spans = super::Spans::default();
            // Ranges a page long, 1 MiB apart; searches of 1 KiB between.
            for i in 0..n {
                spans.push(i << 20, (i << 20) + 0x1_0000);
            }
            let asked: Vec<u64> = (0..1000).map(|i| ((i * 37 % n) << 20) + 0x8_0000).collect();
            let time = |f: &dyn Fn(u64) -> Option<usize>| {
                let t = std::time::Instant::now();
                for _ in 0..200 {
                    for &a in &asked {
                        std::hint::black_box(f(std::hint::black_box(a)));
                    }
                }
                t.elapsed().as_nanos() / 200_000
            };
            // What `overlap` did after its look at `low` and `high`.
            let old = time(&|a| {
                let (s, e) = (a, a + 1024);
                #[cfg(target_arch = "x86_64")]
                if spans.starts.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked; the two arrays are of one length.
                    return unsafe { super::overlap_avx2(&spans.starts, &spans.ends, 0, s, e) };
                }
                super::overlap_scalar(&spans.starts, &spans.ends, 0, s, e)
            });
            let new = time(&|a| spans.overlap(0, a, a + 1024));
            println!("{n} ranges, none overlaps: the walk {old} ns, with page bits {new} ns");
        }
    }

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

#[cfg(test)]
mod span_tests {
    use super::*;

    #[test]
    fn searches_find_what_one_by_one_finds() {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            seed >> 20
        };
        for n in [0usize, 1, 15, 16, 17, 33, 200] {
            let mut spans = Spans::default();
            for i in 0..n {
                // Some past half the address space, as unsigned.
                let top = if i % 5 == 0 { 1u64 << 63 } else { 0 };
                let start = top + next() % 4096;
                spans.push(start, start + next() % 64);
            }
            if n > 3 {
                spans.grow(2, 100, 140);
            }
            for _ in 0..2000 {
                let top = if next() % 5 == 0 { 1u64 << 63 } else { 0 };
                let start = top + next() % 4200;
                let end = start + 1 + next() % 32;
                let from = next() as usize % (n + 1);
                assert_eq!(
                    spans.overlap(from, start, end),
                    overlap_scalar(&spans.starts, &spans.ends, from, start, end),
                );
            }
            spans.clear();
            assert_eq!(spans.overlap(0, 0, u64::MAX), None);
        }
    }
}

/// [`crate::texture::chunk_hash`] of every whole 64-byte chunk of `src`, the
/// first of them number 0.
pub fn chunk_hashes(src: &[u8]) -> Vec<u32> {
    use crate::texture::{CHUNK_BYTES, chunk_hash};
    let chunks = src.len() / CHUNK_BYTES;
    let mut out = vec![0u32; chunks];
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is there.
        done = unsafe { chunk_hashes_avx2(src, &mut out) };
    }
    for (i, h) in out.iter_mut().enumerate().skip(done) {
        *h = chunk_hash(i as u32, &src[i * CHUNK_BYTES..(i + 1) * CHUNK_BYTES]);
    }
    out
}

/// Eight chunks at a time; the chunks done.
///
/// # Safety
/// The processor has AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn chunk_hashes_avx2(src: &[u8], out: &mut [u32]) -> usize {
    use std::arch::x86_64::*;
    let (times, five, plus) = (
        _mm256_set1_epi32(0x85EB_CA6Bu32 as i32),
        _mm256_set1_epi32(5),
        _mm256_set1_epi32(0xE654_6B64u32 as i32),
    );
    let mut index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let eights = out.len().min(src.len() / 64) / 8;
    for (group, out) in src
        .chunks_exact(512)
        .zip(out.chunks_exact_mut(8))
        .take(eights)
    {
        let mut h = _mm256_xor_si256(index, _mm256_set1_epi32(0x811C_9DC5u32 as i32));
        index = _mm256_add_epi32(index, _mm256_set1_epi32(8));
        for half in 0..2 {
            // Word k of each of the eight chunks into one register.
            let r: [__m256i; 8] = std::array::from_fn(|c| {
                // SAFETY: within the 512 bytes of `group`.
                unsafe { _mm256_loadu_si256(group.as_ptr().add(c * 64 + half * 32).cast()) }
            });
            let mut q = [_mm256_setzero_si256(); 8];
            for p in 0..4 {
                let (a, b) = (r[p * 2], r[p * 2 + 1]);
                q[p * 2] = _mm256_unpacklo_epi32(a, b);
                q[p * 2 + 1] = _mm256_unpackhi_epi32(a, b);
            }
            let mut w = [_mm256_setzero_si256(); 8];
            for p in 0..2 {
                let q = &q[p * 4..p * 4 + 4];
                w[p * 4] = _mm256_unpacklo_epi64(q[0], q[2]);
                w[p * 4 + 1] = _mm256_unpackhi_epi64(q[0], q[2]);
                w[p * 4 + 2] = _mm256_unpacklo_epi64(q[1], q[3]);
                w[p * 4 + 3] = _mm256_unpackhi_epi64(q[1], q[3]);
            }
            for k in 0..8 {
                let v = if k < 4 {
                    _mm256_permute2x128_si256::<0x20>(w[k], w[k + 4])
                } else {
                    _mm256_permute2x128_si256::<0x31>(w[k - 4], w[k])
                };
                h = _mm256_xor_si256(h, _mm256_mullo_epi32(v, times));
                h = _mm256_or_si256(_mm256_slli_epi32::<13>(h), _mm256_srli_epi32::<19>(h));
                h = _mm256_add_epi32(_mm256_mullo_epi32(h, five), plus);
            }
        }
        // SAFETY: eight words.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), h) };
    }
    eights * 8
}

#[cfg(test)]
mod chunk_tests {
    #[test]
    fn eight_chunks_at_a_time_hash_as_one_by_one() {
        use crate::texture::{CHUNK_BYTES, chunk_hash};
        let mut x = 0x1234_5678u32;
        let src: Vec<u8> = (0..CHUNK_BYTES * 131 + 9)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as u8
            })
            .collect();
        let one: Vec<u32> = src
            .chunks_exact(CHUNK_BYTES)
            .enumerate()
            .map(|(i, c)| chunk_hash(i as u32, c))
            .collect();
        assert_eq!(super::chunk_hashes(&src), one);
        assert!(super::chunk_hashes(&src[..63]).is_empty());
        let big = vec![3u8; 16 << 20];
        let start = std::time::Instant::now();
        std::hint::black_box(super::chunk_hashes(&big));
        eprintln!("16 MiB hashed in {:?}", start.elapsed());
    }
}
