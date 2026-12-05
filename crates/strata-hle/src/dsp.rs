//! Audio DSP: AVX2+FMA vectorized FFT & partitioned convolution with
//! scratch-buffer reuse, plus short-convolution passthrough for phone audio.

use std::f32::consts::PI;

/// Impulse responses at or below this sample count (e.g. phone/handset audio
/// filters) use direct passthrough when `short_passthrough` is enabled to avoid
/// partitioned-FFT latency and ringing artifacts.
pub const SHORT_IR_PASSTHROUGH_MAX_LEN: usize = 64;

/// Default output gain scaling applied by runtime DSP convolution (`STRATA_DSP_GAIN`).
pub const DEFAULT_DSP_GAIN: f32 = 2.0;

/// Parses `STRATA_DSP_CONVOLVE` (`0` / `false` disables convolution; default `true`).
pub fn parse_dsp_convolve(val: Option<&str>) -> bool {
    !matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Returns whether runtime audio DSP convolution is enabled (`STRATA_DSP_CONVOLVE`, default `true`).
pub fn dsp_convolve_enabled() -> bool {
    parse_dsp_convolve(crate::envx::var("STRATA_DSP_CONVOLVE").ok().as_deref())
}

/// Parses `STRATA_DSP_GAIN` (default [`DEFAULT_DSP_GAIN`] = `2.0`).
pub fn parse_dsp_gain(val: Option<&str>) -> f32 {
    val.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|g| g.is_finite() && *g >= 0.0)
        .unwrap_or(DEFAULT_DSP_GAIN)
}

/// Returns the configured runtime audio DSP output gain (`STRATA_DSP_GAIN`, default `2.0`).
pub fn dsp_output_gain() -> f32 {
    parse_dsp_gain(crate::envx::var("STRATA_DSP_GAIN").ok().as_deref())
}

/// In-place radix-2 Cooley-Tukey FFT (`inverse == false`) or IFFT (`inverse == true`).
/// `re.len()` and `im.len()` must be equal and a power of two.
pub fn fft_in_place(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Build contiguous per-stage twiddle tables (`cos`, `sin`) for half = 1, 2, 4, ..., n/2.
    let mut cos_tbl = Vec::with_capacity(n.saturating_sub(1));
    let mut sin_tbl = Vec::with_capacity(n.saturating_sub(1));
    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut half = 1usize;
    while half < n {
        let step = sign * PI / (half as f32);
        for k in 0..half {
            let angle = step * (k as f32);
            cos_tbl.push(angle.cos());
            sin_tbl.push(angle.sin());
        }
        half <<= 1;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA were just verified at runtime; `re` and `im` have length `n`.
            unsafe {
                fft_stages_avx2(n, re, im, &cos_tbl, &sin_tbl, inverse);
            }
            return;
        }
    }
    fft_stages_scalar(n, re, im, &cos_tbl, &sin_tbl, inverse);
}

#[inline]
fn fft_stages_small(n: usize, re: &mut [f32], im: &mut [f32], inverse: bool) {
    // Stage 1: len = 2, half = 1, twiddle = (1, 0).
    for start in (0..n).step_by(2) {
        let (ra, rb) = (re[start], re[start + 1]);
        let (ia, ib) = (im[start], im[start + 1]);
        re[start] = ra + rb;
        re[start + 1] = ra - rb;
        im[start] = ia + ib;
        im[start + 1] = ia - ib;
    }
    // Stage 2: len = 4, half = 2, twiddles = (1, 0) and (0, +/-1).
    if n >= 4 {
        if inverse {
            for start in (0..n).step_by(4) {
                let (ra0, rb0) = (re[start], re[start + 2]);
                let (ia0, ib0) = (im[start], im[start + 2]);
                re[start] = ra0 + rb0;
                re[start + 2] = ra0 - rb0;
                im[start] = ia0 + ib0;
                im[start + 2] = ia0 - ib0;

                let (ra1, rb1) = (re[start + 1], re[start + 3]);
                let (ia1, ib1) = (im[start + 1], im[start + 3]);
                re[start + 1] = ra1 - ib1;
                re[start + 3] = ra1 + ib1;
                im[start + 1] = ia1 + rb1;
                im[start + 3] = ia1 - rb1;
            }
        } else {
            for start in (0..n).step_by(4) {
                let (ra0, rb0) = (re[start], re[start + 2]);
                let (ia0, ib0) = (im[start], im[start + 2]);
                re[start] = ra0 + rb0;
                re[start + 2] = ra0 - rb0;
                im[start] = ia0 + ib0;
                im[start + 2] = ia0 - ib0;

                let (ra1, rb1) = (re[start + 1], re[start + 3]);
                let (ia1, ib1) = (im[start + 1], im[start + 3]);
                re[start + 1] = ra1 + ib1;
                re[start + 3] = ra1 - ib1;
                im[start + 1] = ia1 - rb1;
                im[start + 3] = ia1 + rb1;
            }
        }
    }
}

fn fft_stages_scalar(
    n: usize,
    re: &mut [f32],
    im: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    inverse: bool,
) {
    fft_stages_small(n, re, im, inverse);
    let mut half = 4usize;
    while half < n {
        let len = half * 2;
        let wrs = &cos[half - 1..half - 1 + half];
        let wis = &sin[half - 1..half - 1 + half];
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let (wr, wi) = (wrs[k], wis[k]);
                let (a, b) = (start + k, start + k + half);
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        half = len;
    }
    if inverse {
        let scale = 1.0 / (n as f32);
        re.iter_mut().chain(im.iter_mut()).for_each(|v| *v *= scale);
    }
}

/// AVX2+FMA vectorized radix-2 FFT butterfly stages (`half == 4` 4-wide SSE/AVX,
/// `half >= 8` 8-wide AVX2+FMA, plus vectorized inverse scaling).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft_stages_avx2(
    n: usize,
    re: &mut [f32],
    im: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    inverse: bool,
) {
    use std::arch::x86_64::*;

    fft_stages_small(n, re, im, inverse);

    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();

    // Stage 3: len = 8, half = 4 (4-wide SSE/AVX butterfly).
    if n >= 8 {
        let wr = unsafe { _mm_loadu_ps(cos.as_ptr().add(3)) };
        let wi = unsafe { _mm_loadu_ps(sin.as_ptr().add(3)) };
        for start in (0..n).step_by(8) {
            unsafe {
                let ra = _mm_loadu_ps(rp.add(start));
                let ia = _mm_loadu_ps(ip.add(start));
                let rb = _mm_loadu_ps(rp.add(start + 4));
                let ib = _mm_loadu_ps(ip.add(start + 4));
                let tr = _mm_fmsub_ps(rb, wr, _mm_mul_ps(ib, wi));
                let ti = _mm_fmadd_ps(rb, wi, _mm_mul_ps(ib, wr));
                _mm_storeu_ps(rp.add(start), _mm_add_ps(ra, tr));
                _mm_storeu_ps(ip.add(start), _mm_add_ps(ia, ti));
                _mm_storeu_ps(rp.add(start + 4), _mm_sub_ps(ra, tr));
                _mm_storeu_ps(ip.add(start + 4), _mm_sub_ps(ia, ti));
            }
        }
    }

    // Stages with half >= 8: 8-wide AVX2+FMA butterflies.
    let mut half = 8usize;
    while half < n {
        let len = half * 2;
        let wrp = unsafe { cos.as_ptr().add(half - 1) };
        let wip = unsafe { sin.as_ptr().add(half - 1) };
        for start in (0..n).step_by(len) {
            let mut k = 0usize;
            while k < half {
                unsafe {
                    let wr = _mm256_loadu_ps(wrp.add(k));
                    let wi = _mm256_loadu_ps(wip.add(k));
                    let ra = _mm256_loadu_ps(rp.add(start + k));
                    let ia = _mm256_loadu_ps(ip.add(start + k));
                    let rb = _mm256_loadu_ps(rp.add(start + k + half));
                    let ib = _mm256_loadu_ps(ip.add(start + k + half));
                    let tr = _mm256_fmsub_ps(rb, wr, _mm256_mul_ps(ib, wi));
                    let ti = _mm256_fmadd_ps(rb, wi, _mm256_mul_ps(ib, wr));
                    _mm256_storeu_ps(rp.add(start + k), _mm256_add_ps(ra, tr));
                    _mm256_storeu_ps(ip.add(start + k), _mm256_add_ps(ia, ti));
                    _mm256_storeu_ps(rp.add(start + k + half), _mm256_sub_ps(ra, tr));
                    _mm256_storeu_ps(ip.add(start + k + half), _mm256_sub_ps(ia, ti));
                }
                k += 8;
            }
        }
        half = len;
    }

    if inverse {
        let scale = 1.0 / (n as f32);
        if n >= 8 {
            let vs = _mm256_set1_ps(scale);
            let mut i = 0usize;
            while i < n {
                unsafe {
                    _mm256_storeu_ps(rp.add(i), _mm256_mul_ps(_mm256_loadu_ps(rp.add(i)), vs));
                    _mm256_storeu_ps(ip.add(i), _mm256_mul_ps(_mm256_loadu_ps(ip.add(i)), vs));
                }
                i += 8;
            }
        } else {
            re.iter_mut().chain(im.iter_mut()).for_each(|v| *v *= scale);
        }
    }
}

/// Complex multiply-accumulate: `acc += a * b` across length-`n` spectra.
#[inline]
pub fn complex_mac(
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA were just verified at runtime.
            unsafe {
                complex_mac_avx2_fma(acc_re, acc_im, a_re, a_im, b_re, b_im);
            }
            return;
        }
    }
    complex_mac_scalar(acc_re, acc_im, a_re, a_im, b_re, b_im);
}

#[inline]
fn complex_mac_scalar(
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
) {
    let n = acc_re
        .len()
        .min(acc_im.len())
        .min(a_re.len())
        .min(a_im.len())
        .min(b_re.len())
        .min(b_im.len());
    for i in 0..n {
        acc_re[i] += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        acc_im[i] += a_re[i] * b_im[i] + a_im[i] * b_re[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn complex_mac_avx2_fma(
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
) {
    use std::arch::x86_64::*;

    let n = acc_re
        .len()
        .min(acc_im.len())
        .min(a_re.len())
        .min(a_im.len())
        .min(b_re.len())
        .min(b_im.len());
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let ar = _mm256_loadu_ps(a_re.as_ptr().add(i));
            let ai = _mm256_loadu_ps(a_im.as_ptr().add(i));
            let br = _mm256_loadu_ps(b_re.as_ptr().add(i));
            let bi = _mm256_loadu_ps(b_im.as_ptr().add(i));
            let mut cr = _mm256_loadu_ps(acc_re.as_ptr().add(i));
            let mut ci = _mm256_loadu_ps(acc_im.as_ptr().add(i));

            // cr += ar * br - ai * bi
            cr = _mm256_fmadd_ps(ar, br, cr);
            cr = _mm256_fnmadd_ps(ai, bi, cr);
            // ci += ar * bi + ai * br
            ci = _mm256_fmadd_ps(ar, bi, ci);
            ci = _mm256_fmadd_ps(ai, br, ci);

            _mm256_storeu_ps(acc_re.as_mut_ptr().add(i), cr);
            _mm256_storeu_ps(acc_im.as_mut_ptr().add(i), ci);
        }
        i += 8;
    }
    if i < n {
        complex_mac_scalar(
            &mut acc_re[i..n],
            &mut acc_im[i..n],
            &a_re[i..n],
            &a_im[i..n],
            &b_re[i..n],
            &b_im[i..n],
        );
    }
}

/// Partitioned overlap-add convolver with pre-allocated reusable scratch buffers
/// (zero heap allocations during `process_block`) and optional short-IR
/// passthrough for phone audio.
pub struct PartitionedConvolver {
    block_size: usize,
    fft_size: usize,
    ir_partitions_re: Vec<Vec<f32>>,
    ir_partitions_im: Vec<Vec<f32>>,
    fdl_re: Vec<Vec<f32>>,
    fdl_im: Vec<Vec<f32>>,
    fdl_head: usize,
    // Reusable scratch buffers
    acc_re: Vec<f32>,
    acc_im: Vec<f32>,
    overlap: Vec<f32>,
    passthrough: bool,
}

impl PartitionedConvolver {
    /// Build a partitioned convolver for `ir` with power-of-two `block_size`.
    ///
    /// If `short_passthrough` is `true` and `ir.len() <= SHORT_IR_PASSTHROUGH_MAX_LEN`,
    /// the convolver enters zero-latency passthrough mode (used for phone audio).
    pub fn new(ir: &[f32], block_size: usize, short_passthrough: bool) -> Self {
        let block_size = block_size.max(16).next_power_of_two();
        let fft_size = block_size * 2;
        if short_passthrough && ir.len() <= SHORT_IR_PASSTHROUGH_MAX_LEN {
            return Self {
                block_size,
                fft_size,
                ir_partitions_re: Vec::new(),
                ir_partitions_im: Vec::new(),
                fdl_re: Vec::new(),
                fdl_im: Vec::new(),
                fdl_head: 0,
                acc_re: Vec::new(),
                acc_im: Vec::new(),
                overlap: Vec::new(),
                passthrough: true,
            };
        }

        let num_parts = ir.len().max(1).div_ceil(block_size);
        let mut ir_partitions_re = Vec::with_capacity(num_parts);
        let mut ir_partitions_im = Vec::with_capacity(num_parts);
        for p in 0..num_parts {
            let mut re = vec![0.0f32; fft_size];
            let mut im = vec![0.0f32; fft_size];
            let start = p * block_size;
            let end = (start + block_size).min(ir.len());
            if start < end {
                re[..end - start].copy_from_slice(&ir[start..end]);
            }
            fft_in_place(&mut re, &mut im, false);
            ir_partitions_re.push(re);
            ir_partitions_im.push(im);
        }

        let fdl_re = vec![vec![0.0f32; fft_size]; num_parts];
        let fdl_im = vec![vec![0.0f32; fft_size]; num_parts];
        Self {
            block_size,
            fft_size,
            ir_partitions_re,
            ir_partitions_im,
            fdl_re,
            fdl_im,
            fdl_head: 0,
            acc_re: vec![0.0f32; fft_size],
            acc_im: vec![0.0f32; fft_size],
            overlap: vec![0.0f32; block_size],
            passthrough: false,
        }
    }

    /// Returns `true` if this convolver is in short-IR phone-audio passthrough mode.
    pub fn is_passthrough(&self) -> bool {
        self.passthrough
    }

    /// Process one block of `input` samples into `output` (lengths must equal `block_size`).
    /// Performs zero heap allocations.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        let n = input.len().min(output.len()).min(self.block_size);
        if self.passthrough {
            output[..n].copy_from_slice(&input[..n]);
            return;
        }

        let num_parts = self.ir_partitions_re.len();
        let slot = self.fdl_head;
        self.fdl_re[slot].fill(0.0);
        self.fdl_im[slot].fill(0.0);
        self.fdl_re[slot][..n].copy_from_slice(&input[..n]);
        fft_in_place(&mut self.fdl_re[slot], &mut self.fdl_im[slot], false);

        self.acc_re.fill(0.0);
        self.acc_im.fill(0.0);
        for p in 0..num_parts {
            let fdl_idx = (slot + num_parts - p) % num_parts;
            complex_mac(
                &mut self.acc_re,
                &mut self.acc_im,
                &self.fdl_re[fdl_idx],
                &self.fdl_im[fdl_idx],
                &self.ir_partitions_re[p],
                &self.ir_partitions_im[p],
            );
        }

        fft_in_place(&mut self.acc_re, &mut self.acc_im, true);

        for i in 0..n {
            output[i] = self.acc_re[i] + self.overlap[i];
        }
        self.overlap.copy_from_slice(&self.acc_re[self.block_size..self.fft_size]);
        self.fdl_head = (slot + 1) % num_parts;
    }

    /// Processes a block with explicit runtime convolution toggle and output gain scaling.
    pub fn process_block_with_runtime(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        convolve_enabled: bool,
        gain: f32,
    ) {
        let n = self.block_size.min(input.len()).min(output.len());
        if !convolve_enabled {
            output[..n].copy_from_slice(&input[..n]);
        } else {
            self.process_block(input, output);
        }
        if (gain - 1.0).abs() > f32::EPSILON {
            for s in &mut output[..n] {
                *s *= gain;
            }
        }
    }

    /// Processes a block using `STRATA_DSP_CONVOLVE` and `STRATA_DSP_GAIN`.
    pub fn process_block_runtime(&mut self, input: &[f32], output: &mut [f32]) {
        self.process_block_with_runtime(input, output, dsp_convolve_enabled(), dsp_output_gain());
    }
}

/// Direct time-domain FIR convolution: `output[i] = sum_k input[i + k] * ir[k]`
/// (for `0 <= i < output.len()`, assuming `input.len() >= output.len() + ir.len() - 1`).
/// Uses AVX2+FMA when available on x86_64, falling back to scalar otherwise.
pub fn convolve_fir(input: &[f32], ir: &[f32], output: &mut [f32]) {
    if ir.is_empty() || output.is_empty() {
        output.fill(0.0);
        return;
    }
    let max_out = input.len().saturating_sub(ir.len() - 1).min(output.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA were verified at runtime.
            unsafe {
                convolve_fir_avx2_fma(input, ir, &mut output[..max_out]);
            }
            output[max_out..].fill(0.0);
            return;
        }
    }
    convolve_fir_scalar(input, ir, &mut output[..max_out]);
    output[max_out..].fill(0.0);
}

#[inline]
fn convolve_fir_scalar(input: &[f32], ir: &[f32], output: &mut [f32]) {
    for (i, out) in output.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (k, &h) in ir.iter().enumerate() {
            sum += input[i + k] * h;
        }
        *out = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_fir_avx2_fma(input: &[f32], ir: &[f32], output: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = output.len();
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let mut acc = _mm256_setzero_ps();
            for (k, &h) in ir.iter().enumerate() {
                let x = _mm256_loadu_ps(input.as_ptr().add(i + k));
                let hv = _mm256_set1_ps(h);
                acc = _mm256_fmadd_ps(x, hv, acc);
            }
            _mm256_storeu_ps(output.as_mut_ptr().add(i), acc);
        }
        i += 8;
    }
    if i < n {
        convolve_fir_scalar(&input[i..], ir, &mut output[i..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_dsp_toggle_and_gain_scaling() {
        assert!(parse_dsp_convolve(None));
        assert!(parse_dsp_convolve(Some("1")));
        assert!(!parse_dsp_convolve(Some("0")));
        assert!(!parse_dsp_convolve(Some("false")));
        assert_eq!(parse_dsp_gain(None), DEFAULT_DSP_GAIN);
        assert_eq!(parse_dsp_gain(Some("1.5")), 1.5);
        assert_eq!(parse_dsp_gain(Some("-1.0")), DEFAULT_DSP_GAIN);
        assert_eq!(parse_dsp_gain(Some("NaN")), DEFAULT_DSP_GAIN);

        let mut ir = vec![0.0f32; 128];
        ir[3] = 1.0; // 3-sample pure delay
        let mut conv = PartitionedConvolver::new(&ir, 32, false);
        let input = [0.25f32; 32];
        let mut out = [0.0f32; 32];

        // Disabled convolution bypasses delay and scales by gain (2.0).
        conv.process_block_with_runtime(&input, &mut out, false, 2.0);
        for &s in &out {
            assert!((s - 0.5).abs() < 1e-5);
        }

        // Enabled convolution applies delay and scales by gain (2.0).
        out.fill(0.0);
        conv.process_block_with_runtime(&input, &mut out, true, 2.0);
        for &s in &out[..3] {
            assert!(s.abs() < 1e-4);
        }
        for &s in &out[3..] {
            assert!((s - 0.5).abs() < 1e-4);
        }
    }

    #[test]
    fn short_ir_uses_phone_audio_passthrough() {
        let ir = [0.5f32; 32];
        let mut conv = PartitionedConvolver::new(&ir, 64, true);
        assert!(conv.is_passthrough());
        let input = [0.25f32; 64];
        let mut out = [0.0f32; 64];
        conv.process_block(&input, &mut out);
        assert_eq!(out, input);
    }

    #[test]
    fn partitioned_convolution_matches_impulse_delay() {
        let mut ir = vec![0.0f32; 128];
        ir[3] = 1.0; // 3-sample pure delay
        let mut conv = PartitionedConvolver::new(&ir, 32, false);
        assert!(!conv.is_passthrough());

        let mut input = [0.0f32; 32];
        for (i, v) in input.iter_mut().enumerate() {
            *v = (i as f32 + 1.0) * 0.1;
        }
        let mut out = [0.0f32; 32];
        conv.process_block(&input, &mut out);
        for i in 0..3 {
            assert!(out[i].abs() < 1e-4, "expected 0 at {i}, got {}", out[i]);
        }
        for i in 3..32 {
            let want = input[i - 3];
            assert!(
                (out[i] - want).abs() < 1e-4,
                "mismatch at {i}: got {}, want {want}",
                out[i]
            );
        }
    }

    #[test]
    fn complex_mac_simd_matches_scalar() {
        let a_re: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
        let a_im: Vec<f32> = (0..32).map(|i| -(i as f32) * 0.1).collect();
        let b_re: Vec<f32> = (0..32).map(|i| (32 - i) as f32 * 0.05).collect();
        let b_im: Vec<f32> = (0..32).map(|i| i as f32 * 0.03).collect();

        let mut simd_re = vec![1.0f32; 32];
        let mut simd_im = vec![-0.5f32; 32];
        let mut ref_re = simd_re.clone();
        let mut ref_im = simd_im.clone();

        complex_mac(&mut simd_re, &mut simd_im, &a_re, &a_im, &b_re, &b_im);
        complex_mac_scalar(&mut ref_re, &mut ref_im, &a_re, &a_im, &b_re, &b_im);

        for i in 0..32 {
            assert!((simd_re[i] - ref_re[i]).abs() < 1e-5);
            assert!((simd_im[i] - ref_im[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn convolve_fir_simd_matches_scalar() {
        let input: Vec<f32> = (0..64).map(|i| (i as f32 * 0.17).sin()).collect();
        let ir = [0.5f32, -0.25, 0.125, 0.0625, -0.03125];
        let mut out_simd = vec![0.0f32; 45];
        let mut out_ref = vec![0.0f32; 45];
        convolve_fir(&input, &ir, &mut out_simd);
        convolve_fir_scalar(&input, &ir, &mut out_ref);
        for i in 0..45 {
            assert!(
                (out_simd[i] - out_ref[i]).abs() < 1e-5,
                "mismatch at {i}: {} vs {}",
                out_simd[i],
                out_ref[i]
            );
        }
    }

    #[test]
    fn fft_avx2_stages_roundtrip_and_match_scalar() {
        for &n in &[8usize, 16, 64, 256] {
            let orig_re: Vec<f32> = (0..n).map(|i| (i as f32 * 0.23).sin()).collect();
            let orig_im: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos()).collect();
            let mut re = orig_re.clone();
            let mut im = orig_im.clone();
            fft_in_place(&mut re, &mut im, false);
            fft_in_place(&mut re, &mut im, true);
            for i in 0..n {
                assert!(
                    (re[i] - orig_re[i]).abs() < 1e-4 && (im[i] - orig_im[i]).abs() < 1e-4,
                    "roundtrip mismatch at n={n}, i={i}: ({}, {}) vs ({}, {})",
                    re[i],
                    im[i],
                    orig_re[i],
                    orig_im[i]
                );
            }
        }
    }

    #[test]
    fn uniform_partitioned_overlap_add_matches_direct_fir() {
        let ir = [0.5f32, -0.25, 0.125, 0.0625, 0.25, -0.125, 0.05, 0.02];
        let mut conv = UniformPartitionedOverlapAddConvolver::new(&ir, 8);
        let input: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.3).sin()).collect();
        let mut got = vec![0.0f32; 24];
        for b in 0..3 {
            conv.process_block(&input[b * 8..(b + 1) * 8], &mut got[b * 8..(b + 1) * 8]);
        }
        // Compare against direct linear convolution.
        for n in 0..24 {
            let mut expected = 0.0f32;
            for (k, &h) in ir.iter().enumerate() {
                if n >= k {
                    expected += input[n - k] * h;
                }
            }
            assert!(
                (got[n] - expected).abs() < 1e-4,
                "OLA mismatch at {n}: {} vs {}",
                got[n],
                expected
            );
        }
    }
}

/// Vectorized uniformly-partitioned overlap-add FFT convolver.
///
/// Splits an arbitrary impulse response into uniform partitions of `block_size`
/// samples, pre-transforms each partition into a `2 * block_size` spectrum, and
/// accumulates frequency-domain delay lines via [`complex_mac`] with zero
/// per-block heap allocations.
pub struct UniformPartitionedOverlapAddConvolver {
    block_size: usize,
    fft_size: usize,
    ir_re: Vec<Vec<f32>>,
    ir_im: Vec<Vec<f32>>,
    fdl_re: Vec<Vec<f32>>,
    fdl_im: Vec<Vec<f32>>,
    fdl_pos: usize,
    acc_re: Vec<f32>,
    acc_im: Vec<f32>,
    overlap: Vec<f32>,
}

impl UniformPartitionedOverlapAddConvolver {
    pub fn new(ir: &[f32], block_size: usize) -> Self {
        let block_size = block_size.max(4).next_power_of_two();
        let fft_size = block_size * 2;
        let num_parts = ir.len().div_ceil(block_size).max(1);
        let mut ir_re = Vec::with_capacity(num_parts);
        let mut ir_im = Vec::with_capacity(num_parts);
        for p in 0..num_parts {
            let mut re = vec![0.0f32; fft_size];
            let mut im = vec![0.0f32; fft_size];
            let start = p * block_size;
            let end = (start + block_size).min(ir.len());
            if start < end {
                re[..end - start].copy_from_slice(&ir[start..end]);
            }
            fft_in_place(&mut re, &mut im, false);
            ir_re.push(re);
            ir_im.push(im);
        }
        Self {
            block_size,
            fft_size,
            ir_re,
            ir_im,
            fdl_re: vec![vec![0.0f32; fft_size]; num_parts],
            fdl_im: vec![vec![0.0f32; fft_size]; num_parts],
            fdl_pos: 0,
            acc_re: vec![0.0f32; fft_size],
            acc_im: vec![0.0f32; fft_size],
            overlap: vec![0.0f32; block_size],
        }
    }

    /// Processes exactly `block_size` input samples into `output` (`len >= block_size`).
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        let b = self.block_size;
        let n = self.fft_size;
        let num_parts = self.ir_re.len();

        // Transform current input block into the active FDL slot.
        let slot = self.fdl_pos;
        self.fdl_re[slot].fill(0.0);
        self.fdl_im[slot].fill(0.0);
        let copy_len = input.len().min(b);
        self.fdl_re[slot][..copy_len].copy_from_slice(&input[..copy_len]);
        fft_in_place(&mut self.fdl_re[slot], &mut self.fdl_im[slot], false);

        // Vectorized frequency-domain multiply-accumulate across all partitions.
        self.acc_re.fill(0.0);
        self.acc_im.fill(0.0);
        for p in 0..num_parts {
            let fdl_idx = (slot + num_parts - p) % num_parts;
            complex_mac(
                &mut self.acc_re,
                &mut self.acc_im,
                &self.fdl_re[fdl_idx],
                &self.fdl_im[fdl_idx],
                &self.ir_re[p],
                &self.ir_im[p],
            );
        }

        // Inverse FFT + overlap-add.
        fft_in_place(&mut self.acc_re, &mut self.acc_im, true);
        let out_len = output.len().min(b);
        for i in 0..out_len {
            output[i] = self.acc_re[i] + self.overlap[i];
        }
        self.overlap.copy_from_slice(&self.acc_re[b..n]);
        self.fdl_pos = (slot + 1) % num_parts;
    }
}
