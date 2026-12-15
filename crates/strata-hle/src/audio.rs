//! Console Audio HLE: the XAudio2 voice graph and mixer, XAPU/AcpHal
//! hardware XMA2 contexts (backed by `strata_formats::xma`), DSP chain, and
//! host output (WASAPI shared mode, `waveOut` as a fallback).
//!
//! Source buffers are decoded when submitted (PCM16, float, XMA2), played
//! through their play/loop ranges at the source rate times the frequency
//! ratio, resampled to the device rate, and reported back as the voice
//! callback events (`OnBufferStart` / `OnBufferEnd` / `OnLoopEnd` /
//! `OnStreamEnd` / pass start and end) XAudio2 titles stream with.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering};

use strata_formats::opus::OpusDecoder;
#[cfg(test)]
use strata_formats::xma::FRAME_SAMPLES;
use strata_formats::xma::XmaDecoder;

/// Audio sample format submitted to a source voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveFormat {
    Pcm16 {
        channels: u16,
        sample_rate: u32,
    },
    PcmF32 {
        channels: u16,
        sample_rate: u32,
    },
    Xma2 {
        channels: u16,
        sample_rate: u32,
    },
    /// XMA1: `streams` interleaved streams (at most 8); bit `i` of
    /// `stereo_mask` marks stream `i` stereo, otherwise mono.
    Xma1 {
        channels: u16,
        sample_rate: u32,
        streams: u8,
        stereo_mask: u8,
    },
    Opus {
        channels: u16,
        sample_rate: u32,
    },
}

impl WaveFormat {
    pub fn channels(self) -> usize {
        match self {
            Self::Pcm16 { channels, .. }
            | Self::PcmF32 { channels, .. }
            | Self::Xma2 { channels, .. }
            | Self::Xma1 { channels, .. }
            | Self::Opus { channels, .. } => (channels as usize).clamp(1, 8),
        }
    }

    pub fn sample_rate(self) -> u32 {
        match self {
            Self::Pcm16 { sample_rate, .. }
            | Self::PcmF32 { sample_rate, .. }
            | Self::Xma2 { sample_rate, .. }
            | Self::Xma1 { sample_rate, .. }
            | Self::Opus { sample_rate, .. } => sample_rate.max(1000),
        }
    }

    /// The format of a `WAVEFORMATEX` (PCM, IEEE float, `WAVE_FORMAT_EXTENSIBLE`
    /// of either, or XMA2), if Strata plays it.
    pub fn from_waveformatex(b: &[u8]) -> Option<Self> {
        let u16_at = |o: usize| b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]]));
        let u32_at = |o: usize| {
            b.get(o..o + 4)
                .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        };
        let tag = u16_at(0)?;
        if tag == strata_formats::xma::WAVE_FORMAT_XMA1 {
            // `XMAWAVEFORMAT` is not a WAVEFORMATEX: parse its own layout.
            let f = strata_formats::xma::parse_xma1_waveformat(b).ok()?;
            // The voice mixer is 8 channels wide.
            if f.streams.len() > 8 || f.total_channels() > 8 {
                return None;
            }
            let stereo_mask = f
                .streams
                .iter()
                .enumerate()
                .fold(0u8, |m, (i, s)| m | (u8::from(s.channels == 2) << i));
            return Some(Self::Xma1 {
                channels: f.total_channels() as u16,
                sample_rate: f.sample_rate(),
                streams: f.streams.len() as u8,
                stereo_mask,
            });
        }
        let channels = u16_at(2)?.clamp(1, 8);
        let sample_rate = u32_at(4)?;
        let bits = u16_at(14)?;
        let tag = if tag == 0xFFFE {
            // EXTENSIBLE: the sub-format GUID's first dword is the real tag.
            u32_at(24)? as u16
        } else {
            tag
        };
        Some(match (tag, bits) {
            (1, 16) => Self::Pcm16 {
                channels,
                sample_rate,
            },
            (3, 32) => Self::PcmF32 {
                channels,
                sample_rate,
            },
            (0x166, _) => Self::Xma2 {
                channels,
                sample_rate,
            },
            (0x704F, _) => Self::Opus {
                channels,
                sample_rate,
            },
            _ => return None,
        })
    }
}

/// Why [`WaveFormat::from_waveformatex`] rejected `b`, for diagnostics.
pub fn unsupported_format_reason(b: &[u8]) -> String {
    let u16_at = |o: usize| b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]]));
    match (u16_at(0), u16_at(14)) {
        (None, _) | (_, None) => "truncated WAVEFORMATEX".into(),
        (Some(0x165), _) => match strata_formats::xma::parse_xma1_waveformat(b) {
            Err(e) => format!("invalid XMA1 header: {e}"),
            Ok(_) => "XMA1 header has more than 8 streams or channels".into(),
        },
        (Some(tag), Some(bits)) => format!(
            "unsupported WAVEFORMATEX tag {tag:#06x} with {bits} bits per sample \
             (supported: PCM16, float32, XMA1, XMA2, Opus)"
        ),
    }
}

/// Pure-Rust `XDsp` partitioned 2048-point radix-2 FFT overlap-save
/// In-place radix-2 Cooley-Tukey FFT/IFFT over complex `(re, im)` pairs.
/// `buf.len()` must be a power of two.
fn fft_radix2(buf: &mut [(f32, f32)], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * std::f32::consts::TAU / (len as f32);
        let (w_sin, w_cos) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let (mut ur, mut ui) = (1.0f32, 0.0f32);
            for k in 0..half {
                let (vr, vi) = buf[start + k + half];
                let tr = ur * vr - ui * vi;
                let ti = ur * vi + ui * vr;
                let (ar, ai) = buf[start + k];
                buf[start + k] = (ar + tr, ai + ti);
                buf[start + k + half] = (ar - tr, ai - ti);
                let next_ur = ur * w_cos - ui * w_sin;
                ui = ur * w_sin + ui * w_cos;
                ur = next_ur;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f32);
        for s in buf.iter_mut() {
            s.0 *= inv_n;
            s.1 *= inv_n;
        }
    }
}

fn partition_ir_spectra(ir: &[f32], block_size: usize, fft_size: usize) -> Vec<Vec<(f32, f32)>> {
    let num_parts = ir.len().div_ceil(block_size).max(1);
    let mut parts = Vec::with_capacity(num_parts);
    for p in 0..num_parts {
        let mut spec = vec![(0.0f32, 0.0f32); fft_size];
        let start = p * block_size;
        let end = (start + block_size).min(ir.len());
        for (i, &sample) in ir[start..end].iter().enumerate() {
            spec[i].0 = sample;
        }
        fft_radix2(&mut spec, false);
        parts.push(spec);
    }
    parts
}

/// How an impulse response is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvolutionLayout {
    /// Time-domain samples; with two channels, `planar` is one channel after the other.
    Samples { planar: bool },
    /// Console frequency-domain blocks (`P` complex bins per block, Nyquist omitted,
    /// optional trailing `0xFFFFACE1` reduction table).
    Blocks,
}

/// First word of a console DSP reduction table block.
pub const REDUCTION_SIGNATURE: u32 = 0xFFFF_ACE1;

const BLOCKS_MISMATCH_LIMIT: f32 = 0.02;

/// Impulse response layout analysis result.
#[derive(Debug, Clone, Copy)]
pub struct ConvolutionAnalysis {
    pub finite: bool,
    pub peak: f32,
    pub layout: Option<ConvolutionLayout>,
    pub blocks: Option<(usize, bool, f32)>,
}

/// Time-domain taps recovered from console `Layout::Blocks`.
#[derive(Debug, Clone)]
pub struct RecoveredTaps {
    /// Per-channel planar taps (all channels have equal length).
    pub samples: Vec<f32>,
    /// Blocks per channel (including any reduction table block).
    pub blocks: usize,
    /// Whether a `0xFFFFACE1` reduction table was stripped.
    pub reduction: bool,
    /// Relative RMS mismatch between each block's first half and the previous partition.
    pub mismatch: f32,
}

/// Recover time-domain taps from console `Layout::Blocks` (`channels` planar channels
/// of `2*p`-float frequency-domain blocks, stripping trailing `0xFFFFACE1` reduction
/// tables and recovering the omitted Nyquist bin from the overlapping first half).
pub fn blocks_to_samples(ir: &[f32], channels: usize, p: usize) -> Option<RecoveredTaps> {
    let channels = channels.clamp(1, 2);
    let block = 2 * p;
    let n = 2 * p;
    let per = ir.len() / channels;
    if p < 2 || !p.is_power_of_two() || per < block || !per.is_multiple_of(block) {
        return None;
    }
    let mut buf = vec![(0.0f32, 0.0f32); n];
    let sign = |j: usize| if j.is_multiple_of(2) { 1.0f32 } else { -1.0 };
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let (mut residue, mut energy) = (0.0f64, 0.0f64);
    let mut reduction = false;
    let mut chans: Vec<Vec<f32>> = Vec::with_capacity(channels);

    for c in 0..channels {
        let chan = &ir[c * per..][..per];
        let mut count = per / block;
        if chan[(count - 1) * block].to_bits() == REDUCTION_SIGNATURE {
            reduction = true;
            count -= 1;
        }
        let mut prev = vec![0.0f32; p];
        let mut taps = Vec::with_capacity(count * p);
        for k in 0..count {
            let b = &chan[k * block..][..block];
            for j in 0..p {
                buf[j] = (finite(b[2 * j]), finite(b[2 * j + 1]));
            }
            // Real signal: DC imaginary = 0, Nyquist bin omitted (set to 0 before IFFT).
            buf[0].1 = 0.0;
            buf[p] = (0.0, 0.0);
            for j in 1..p {
                buf[n - j] = (buf[j].0, -buf[j].1);
            }
            fft_radix2(&mut buf, true);
            // Recover the omitted Nyquist bin from the alternating-sign difference in the first half.
            let alt = (0..p).map(|j| (buf[j].0 - prev[j]) * sign(j)).sum::<f32>() / p as f32;
            for j in 0..p {
                let d = buf[j].0 - prev[j] - alt * sign(j);
                residue += (d * d) as f64;
            }
            for j in 0..p {
                prev[j] = buf[p + j].0 - alt * sign(p + j);
                energy += (prev[j] * prev[j]) as f64;
            }
            taps.extend_from_slice(&prev);
        }
        chans.push(taps);
    }

    let peak = chans.iter().flatten().fold(0.0f32, |m, v| m.max(v.abs()));
    let len = chans
        .iter()
        .map(|t| {
            t.iter()
                .rposition(|v| v.abs() > peak * 1e-6)
                .map_or(0, |i| i + 1)
        })
        .max()
        .unwrap_or(0)
        .div_ceil(p)
        .max(1)
        * p;
    let mut samples = Vec::with_capacity(len * channels);
    for t in &chans {
        samples.extend_from_slice(&t[..len.min(t.len())]);
        samples.resize(samples.len() + len.saturating_sub(t.len()), 0.0);
    }
    let mismatch = if energy > 0.0 {
        (residue / energy).sqrt() as f32
    } else if residue > 0.0 {
        f32::INFINITY
    } else {
        0.0
    };
    Some(RecoveredTaps {
        samples,
        blocks: per / block,
        reduction,
        mismatch,
    })
}

/// Analyse an impulse response to determine whether it is console `Layout::Blocks`
/// or plain time-domain `Layout::Samples`.
pub fn analyse_ir(ir: &[f32], channels: usize, p: usize) -> ConvolutionAnalysis {
    let blocks = blocks_to_samples(ir, channels, p);
    let block = 2 * p;
    let per = ir.len() / channels.max(1);
    let is_table = |i: usize| {
        blocks.as_ref().is_some_and(|b| b.reduction) && per >= block && i % per >= per - block
    };
    let finite = ir
        .iter()
        .enumerate()
        .all(|(i, v)| v.is_finite() || is_table(i));
    let peak = ir
        .iter()
        .map(|v| if v.is_finite() { v.abs() } else { 0.0 })
        .fold(0.0f32, f32::max);
    let layout = if ir.is_empty() {
        None
    } else if blocks
        .as_ref()
        .is_some_and(|b| b.mismatch <= BLOCKS_MISMATCH_LIMIT)
    {
        Some(ConvolutionLayout::Blocks)
    } else if finite && peak <= 4.0 {
        Some(ConvolutionLayout::Samples { planar: false })
    } else {
        None
    };
    ConvolutionAnalysis {
        finite,
        peak,
        layout,
        blocks: blocks.map(|b| (b.blocks, b.reduction, b.mismatch)),
    }
}

/// Pure-Rust partitioned 2048-point radix-2 FFT overlap-save convolution reverb
/// (`XDspActivate`): supports console `Layout::Blocks` (`0xFFFF_ACE1` reduction
/// table + Nyquist recovery) as well as plain sample IRs, smooth gain ramp,
/// NaN/output clamping, and silence bypass.
#[derive(Debug, Clone)]
pub struct XdspConvolutionReverb {
    pub fft_size: usize,
    pub block_size: usize,
    ir_len: usize,
    ir_parts_l: Vec<Vec<(f32, f32)>>,
    ir_parts_r: Vec<Vec<(f32, f32)>>,
    in_buf_l: Vec<f32>,
    in_buf_r: Vec<f32>,
    out_buf_l: Vec<f32>,
    out_buf_r: Vec<f32>,
    fdl_l: Vec<Vec<(f32, f32)>>,
    fdl_r: Vec<Vec<(f32, f32)>>,
    fdl_pos: usize,
    block_pos: usize,
    silent_blocks: usize,
    gain: f32,
    target_gain: f32,
}

impl XdspConvolutionReverb {
    pub const FFT_SIZE: usize = 2048;
    pub const BLOCK_SIZE: usize = 1024;
    pub const TRAILER_SENTINEL: u32 = 0xFFFF_ACE1;

    pub fn from_ir_bytes(raw_ir: &[u8], stereo: bool) -> Self {
        let raw_f32: Vec<f32> = raw_ir
            .chunks_exact(4)
            .map(|c| f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())))
            .collect();
        let channels = if stereo { 2 } else { 1 };
        let (ir_l, ir_r) = if matches!(
            analyse_ir(&raw_f32, channels, Self::BLOCK_SIZE).layout,
            Some(ConvolutionLayout::Blocks)
        ) {
            let taps = blocks_to_samples(&raw_f32, channels, Self::BLOCK_SIZE)
                .expect("blocks_to_samples matched in analyse_ir");
            if stereo && taps.samples.len() >= 2 {
                let half = taps.samples.len() / 2;
                (taps.samples[..half].to_vec(), taps.samples[half..].to_vec())
            } else {
                (taps.samples.clone(), taps.samples)
            }
        } else {
            let mut samples: Vec<f32> = raw_ir
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .take_while(|&w| w != Self::TRAILER_SENTINEL)
                .map(f32::from_bits)
                .map(|x| {
                    if x.is_finite() {
                        x.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            if samples.is_empty() {
                samples.push(1.0);
            }
            if stereo && samples.len() >= 2 {
                let mut l = Vec::with_capacity(samples.len() / 2);
                let mut r = Vec::with_capacity(samples.len() / 2);
                for pair in samples.chunks_exact(2) {
                    l.push(pair[0]);
                    r.push(pair[1]);
                }
                (l, r)
            } else {
                (samples.clone(), samples)
            }
        };
        let ir_len = ir_l.len().max(ir_r.len());
        let ir_parts_l = partition_ir_spectra(&ir_l, Self::BLOCK_SIZE, Self::FFT_SIZE);
        let ir_parts_r = partition_ir_spectra(&ir_r, Self::BLOCK_SIZE, Self::FFT_SIZE);
        let num_parts = ir_parts_l.len().max(ir_parts_r.len());
        Self {
            fft_size: Self::FFT_SIZE,
            block_size: Self::BLOCK_SIZE,
            ir_len,
            ir_parts_l,
            ir_parts_r,
            in_buf_l: vec![0.0; Self::FFT_SIZE],
            in_buf_r: vec![0.0; Self::FFT_SIZE],
            out_buf_l: vec![0.0; Self::BLOCK_SIZE],
            out_buf_r: vec![0.0; Self::BLOCK_SIZE],
            fdl_l: vec![vec![(0.0, 0.0); Self::FFT_SIZE]; num_parts],
            fdl_r: vec![vec![(0.0, 0.0); Self::FFT_SIZE]; num_parts],
            fdl_pos: 0,
            block_pos: 0,
            silent_blocks: num_parts + 1,
            gain: 1.0,
            target_gain: 1.0,
        }
    }

    pub fn set_target_gain(&mut self, gain: f32) {
        self.target_gain = if gain.is_finite() {
            gain.clamp(0.0, 4.0)
        } else {
            0.0
        };
    }

    pub fn ir_len(&self) -> usize {
        self.ir_len
    }

    /// Convolves a mono input buffer with `ir` using Strata's vectorized
    /// uniformly-partitioned overlap-add FFT convolver (`dsp::UniformPartitionedOverlapAddConvolver`).
    pub fn convolve_overlap_add(input: &[f32], ir: &[f32], block_size: usize) -> Vec<f32> {
        let mut conv = crate::dsp::UniformPartitionedOverlapAddConvolver::new(ir, block_size);
        let mut out = vec![0.0f32; input.len()];
        let bs = block_size.max(1);
        for (in_chunk, out_chunk) in input.chunks(bs).zip(out.chunks_mut(bs)) {
            conv.process_block(in_chunk, out_chunk);
        }
        out
    }

    fn convolve_block(&mut self) {
        let bs = self.block_size;
        let fs = self.fft_size;
        let num_parts = self.fdl_l.len();
        let block_silent = self.in_buf_l[bs..fs].iter().all(|&s| s == 0.0)
            && self.in_buf_r[bs..fs].iter().all(|&s| s == 0.0);
        if block_silent {
            self.silent_blocks = self.silent_blocks.saturating_add(1);
            if self.silent_blocks > num_parts {
                self.out_buf_l.fill(0.0);
                self.out_buf_r.fill(0.0);
                self.in_buf_l.copy_within(bs..fs, 0);
                self.in_buf_r.copy_within(bs..fs, 0);
                return;
            }
        } else {
            self.silent_blocks = 0;
        }

        // Forward FFT of the 2048-sample overlap-save window for L and R.
        let mut xl: Vec<(f32, f32)> = self.in_buf_l.iter().map(|&s| (s, 0.0)).collect();
        let mut xr: Vec<(f32, f32)> = self.in_buf_r.iter().map(|&s| (s, 0.0)).collect();
        fft_radix2(&mut xl, false);
        fft_radix2(&mut xr, false);
        self.fdl_l[self.fdl_pos] = xl;
        self.fdl_r[self.fdl_pos] = xr;

        let mut acc_l = vec![(0.0f32, 0.0f32); fs];
        let mut acc_r = vec![(0.0f32, 0.0f32); fs];
        for p in 0..num_parts {
            let idx = (self.fdl_pos + num_parts - p) % num_parts;
            let fl = &self.fdl_l[idx];
            let fr = &self.fdl_r[idx];
            let hl = &self.ir_parts_l[p.min(self.ir_parts_l.len() - 1)];
            let hr = &self.ir_parts_r[p.min(self.ir_parts_r.len() - 1)];
            for k in 0..fs {
                acc_l[k].0 += fl[k].0 * hl[k].0 - fl[k].1 * hl[k].1;
                acc_l[k].1 += fl[k].0 * hl[k].1 + fl[k].1 * hl[k].0;
                acc_r[k].0 += fr[k].0 * hr[k].0 - fr[k].1 * hr[k].1;
                acc_r[k].1 += fr[k].0 * hr[k].1 + fr[k].1 * hr[k].0;
            }
        }
        fft_radix2(&mut acc_l, true);
        fft_radix2(&mut acc_r, true);

        for i in 0..bs {
            self.out_buf_l[i] = acc_l[bs + i].0;
            self.out_buf_r[i] = acc_r[bs + i].0;
        }
        self.in_buf_l.copy_within(bs..fs, 0);
        self.in_buf_r.copy_within(bs..fs, 0);
        self.fdl_pos = (self.fdl_pos + 1) % num_parts;
    }

    /// Processes stereo interleaved samples through the 2048-point partitioned
    /// FFT overlap-save convolver with silence bypass, smooth gain ramp, and
    /// NaN/output clamping (`[-4.0, 4.0]`).
    pub fn process_stereo_interleaved(&mut self, io: &mut [f32]) {
        let frames = io.len() / 2;
        if frames == 0 {
            return;
        }
        let step = (self.target_gain - self.gain) / (frames as f32);
        for frame in io.chunks_exact_mut(2) {
            self.gain += step;
            let in_l = if frame[0].is_finite() { frame[0] } else { 0.0 };
            let in_r = if frame[1].is_finite() { frame[1] } else { 0.0 };
            self.in_buf_l[self.block_size + self.block_pos] = in_l;
            self.in_buf_r[self.block_size + self.block_pos] = in_r;
            let y_l = self.out_buf_l[self.block_pos] * self.gain;
            let y_r = self.out_buf_r[self.block_pos] * self.gain;
            frame[0] = if y_l.is_finite() {
                y_l.clamp(-4.0, 4.0)
            } else {
                0.0
            };
            frame[1] = if y_r.is_finite() {
                y_r.clamp(-4.0, 4.0)
            } else {
                0.0
            };
            self.block_pos += 1;
            if self.block_pos == self.block_size {
                self.convolve_block();
                self.block_pos = 0;
            }
        }
    }
}

/// Parses `STRATA_XMA_REFILL` (`0` / `false` disables whole-block refill; default `true`).
pub fn parse_xma_refill(val: Option<&str>) -> bool {
    !matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Returns whether XMA ring-buffer whole-block refill is enabled (`STRATA_XMA_REFILL`, default `true`).
pub fn xma_whole_block_refill_enabled() -> bool {
    parse_xma_refill(crate::envx::var("STRATA_XMA_REFILL").ok().as_deref())
}

/// XMA ring-buffer whole-block refill controller (`STRATA_XMA_REFILL`).
///
/// Publishes only complete decoded blocks (multiples of `block_samples`) into
/// the output ring buffer and tracks dual input buffer slots (`0` and `1`) so
/// the title can refill either idle input buffer while decoding continues,
/// preventing audio crackle and underruns.
#[derive(Debug, Clone)]
pub struct XmaRingRefill {
    block_samples: usize,
    whole_block_only: bool,
    input_valid: [bool; 2],
    active_input: usize,
    staging: Vec<f32>,
    published: VecDeque<f32>,
}

impl XmaRingRefill {
    pub fn new(block_samples: usize, whole_block_only: bool) -> Self {
        Self {
            block_samples: block_samples.max(1),
            whole_block_only,
            input_valid: [false; 2],
            active_input: 0,
            staging: Vec::new(),
            published: VecDeque::new(),
        }
    }

    /// Marks input buffer `slot` (0 or 1) as refilled and ready for decoding.
    pub fn mark_input_valid(&mut self, slot: usize) {
        if slot < 2 {
            self.input_valid[slot] = true;
        }
    }

    /// Returns `true` if the title may refill input buffer `slot` (0 or 1)
    /// without clobbering an unread buffer.
    pub fn can_refill_slot(&self, slot: usize) -> bool {
        slot < 2 && !self.input_valid[slot]
    }

    /// Marks input buffer `slot` as consumed by the decoder and advances the
    /// active slot to the other buffer so the title can refill `slot` immediately.
    pub fn consume_input(&mut self, slot: usize) {
        if slot < 2 {
            self.input_valid[slot] = false;
            self.active_input = 1 - slot;
        }
    }

    pub fn active_input(&self) -> usize {
        self.active_input
    }

    /// Pushes newly decoded XMA PCM samples. When `whole_block_only` is true,
    /// only complete `block_samples`-sized chunks are published to the output ring;
    /// any trailing partial block stays in `staging` until completed.
    /// Returns the number of samples published in this call.
    pub fn push_decoded(&mut self, samples: &[f32]) -> usize {
        if !self.whole_block_only {
            self.published.extend(samples.iter().copied());
            return samples.len();
        }
        self.staging.extend_from_slice(samples);
        let full_blocks = self.staging.len() / self.block_samples;
        let publish_len = full_blocks * self.block_samples;
        if publish_len > 0 {
            self.published.extend(self.staging.drain(..publish_len));
        }
        publish_len
    }

    /// Flushes any remaining partial block (e.g. at end-of-stream).
    pub fn flush_partial(&mut self) -> usize {
        let n = self.staging.len();
        if n > 0 {
            self.published.extend(self.staging.drain(..));
        }
        n
    }

    /// Drains up to `out.len()` published samples into `out`, returning the count drained.
    pub fn drain_published(&mut self, out: &mut [f32]) -> usize {
        let n = out.len().min(self.published.len());
        for dst in out.iter_mut().take(n) {
            *dst = self.published.pop_front().unwrap_or(0.0);
        }
        n
    }

    pub fn published_len(&self) -> usize {
        self.published.len()
    }

    pub fn pending_len(&self) -> usize {
        self.staging.len()
    }
}

/// Elevates the current audio/XMA thread via Windows MMCSS `"Pro Audio"`
/// (`avrt.dll!AvSetMmThreadCharacteristicsA`). Safe no-op on non-Windows.
pub fn set_pro_audio_thread_priority() -> bool {
    #[cfg(windows)]
    {
        type AvSetFn = unsafe extern "system" fn(*const i8, *mut u32) -> *mut core::ffi::c_void;
        let ptr = crate::loader::host_export("avrt.dll", "AvSetMmThreadCharacteristicsA");
        if ptr != 0 {
            let f: AvSetFn = unsafe { std::mem::transmute(ptr) };
            let mut task_idx = 0u32;
            let handle = unsafe { f(c"Pro Audio".as_ptr(), &mut task_idx) };
            return !handle.is_null();
        }
    }
    false
}

/// Queued audio buffer for an XAudio2 source voice (`XAUDIO2_BUFFER`).
#[derive(Debug, Clone, Default)]
pub struct AudioBuffer {
    pub data: Vec<u8>,
    pub loop_count: u32,
    pub end_of_stream: bool,
    /// `PlayBegin` / `PlayLength` (0: to the end), in frames.
    pub play_begin: u32,
    pub play_length: u32,
    /// `LoopBegin` / `LoopLength` (0: to the end of the play range), in frames.
    pub loop_begin: u32,
    pub loop_length: u32,
    /// `pContext`, handed back in the buffer callbacks.
    pub context: u64,
}

/// A buffer decoded to interleaved float frames, with its play position.
#[derive(Debug, Clone)]
struct Playing {
    pcm: Vec<f32>,
    pos: usize,
    end: usize,
    loop_start: usize,
    loop_end: usize,
    loops_left: u32,
    started: bool,
    end_of_stream: bool,
    context: u64,
}

/// What a render pass reports to a voice's `IXAudio2VoiceCallback`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceEvent {
    PassStart { bytes_required: u32 },
    PassEnd,
    BufferStart(u64),
    BufferEnd(u64),
    LoopEnd(u64),
    StreamEnd,
}

/// An event for the callback registered with a voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallbackEvent {
    pub callback: usize,
    pub event: VoiceEvent,
}

/// `XAUDIO2_FILTER_PARAMETERS`: a Chamberlin state-variable filter
/// (`Type` 0 to 3) or a one-pole filter (4, 5), as documented for XAudio2.
/// `frequency` is `2 * sin(pi * cutoff / sample_rate)` in `0.0..=1.0`;
/// `one_over_q` is `0.0..=1.5` and has no effect on the one-pole types.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceFilter {
    pub kind: u32,
    pub frequency: f32,
    pub one_over_q: f32,
}

impl VoiceFilter {
    /// The default every voice starts with: low pass at 1.0, treated as
    /// pass-through.
    pub const DEFAULT: Self = Self {
        kind: 0,
        frequency: 1.0,
        one_over_q: 1.0,
    };

    /// Validates raw `XAUDIO2_FILTER_PARAMETERS` fields.
    pub fn new(kind: u32, frequency: f32, one_over_q: f32) -> Option<Self> {
        let ok = kind <= 5
            && frequency.is_finite()
            && (0.0..=1.0).contains(&frequency)
            && one_over_q.is_finite()
            && (0.0..=1.5).contains(&one_over_q);
        ok.then_some(Self {
            kind,
            frequency,
            one_over_q,
        })
    }

    /// A low pass at the maximum frequency is the documented "no filtering".
    pub fn is_pass_through(&self) -> bool {
        self.kind == 0 && self.frequency >= 1.0
    }
}

/// Per-channel filter memory: low and band (state-variable), or low (one-pole).
#[derive(Debug, Clone, Copy, Default)]
struct FilterState {
    low: f32,
    band: f32,
}

impl FilterState {
    fn step(&mut self, f: &VoiceFilter, x: f32) -> f32 {
        let fr = f.frequency;
        match f.kind {
            0..=3 => {
                self.low += fr * self.band;
                let high = x - self.low - f.one_over_q * self.band;
                self.band += fr * high;
                match f.kind {
                    0 => self.low,
                    1 => self.band,
                    2 => high,
                    _ => self.low + high,
                }
            }
            _ => {
                self.low = (1.0 - fr) * self.low + fr * x;
                if f.kind == 4 { self.low } else { x - self.low }
            }
        }
    }
}

/// A filter with memory for the two lanes of a stereo bus.
#[derive(Debug, Clone, Copy)]
pub struct BusFilter {
    pub params: VoiceFilter,
    state: [FilterState; 2],
}

impl BusFilter {
    pub fn new(params: VoiceFilter) -> Self {
        Self {
            params,
            state: [FilterState::default(); 2],
        }
    }

    pub fn set(&mut self, params: VoiceFilter) {
        self.params = params;
    }

    /// Filters interleaved stereo in place (no-op for the pass-through setting).
    pub fn process(&mut self, buf: &mut [f32]) {
        if self.params.is_pass_through() {
            return;
        }
        let f = self.params;
        for frame in buf.chunks_exact_mut(2) {
            frame[0] = self.state[0].step(&f, frame[0]);
            frame[1] = self.state[1].step(&f, frame[1]);
        }
    }
}

#[derive(Debug)]
pub struct SourceVoice {
    /// Title XAPO effects, run on blocks of source frames.
    pub fx: crate::xapo::XapoChain,
    fx_out: VecDeque<[f32; 8]>,
    /// `SetOutputFilterParameters`: one filter per destination voice id.
    pub send_filters: HashMap<u32, BusFilter>,
    pub filter: VoiceFilter,
    filter_state: [FilterState; 8],
    pub id: u32,
    pub format: WaveFormat,
    pub volume: f32,
    /// Per-channel volume gains (`IXAudio2Voice::SetChannelVolumes`).
    pub channel_volumes: [f32; 8],
    /// Optional row-major output matrix (`2 x src_channels`, `IXAudio2Voice::SetOutputMatrix`).
    pub output_matrix: Option<Vec<f32>>,
    pub pitch_ratio: f32,
    pub playing: bool,
    pub submix_target: Option<u32>,
    /// Multi-send routing list (`IXAudio2Voice::SetOutputVoices`). When non-empty,
    /// overrides `submix_target` and fans out to every listed destination voice.
    pub send_targets: Vec<u32>,
    /// `SetOutputVoices` with zero sends: the voice plays but is not heard.
    pub output_disabled: bool,
    /// `IXAudio2VoiceCallback*` (0: none).
    pub callback: usize,
    queue: VecDeque<Playing>,
    pub samples_played: u64,
    /// Fractional source position for resampling, and the last frame.
    phase: f64,
    a: [f32; 8],
    b: [f32; 8],
    a_valid: bool,
    b_valid: bool,
    primed: bool,
    xma: Option<XmaDecoder>,
    /// Opus is stateful across packets: one decoder per voice.
    opus: Option<OpusDecoder>,
}

impl SourceVoice {
    pub fn new(id: u32, format: WaveFormat) -> Self {
        let xma = match format {
            WaveFormat::Xma2 {
                channels,
                sample_rate,
                // Up to 8 channels (the voice mixer's frame width); more than 2 are
                // interleaved XMA streams.
            } => XmaDecoder::new((channels as u8).clamp(1, 8), sample_rate).ok(),
            WaveFormat::Xma1 {
                sample_rate,
                streams,
                stereo_mask,
                ..
            } => {
                let layout: Vec<usize> = (0..streams.min(8))
                    .map(|i| if stereo_mask >> i & 1 == 1 { 2 } else { 1 })
                    .collect();
                XmaDecoder::with_streams(
                    &layout,
                    sample_rate,
                    strata_formats::xma::XmaDiagConfig::from_env(),
                )
                .ok()
            }
            _ => None,
        };
        let opus = match format {
            WaveFormat::Opus {
                channels,
                sample_rate,
            } => {
                #[cfg(windows)]
                let decoder = {
                    static OPUS_REG: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                    OPUS_REG.get_or_init(crate::opus_host::register);
                    crate::opus_host::decoder(channels, sample_rate)
                };
                #[cfg(not(windows))]
                let decoder = OpusDecoder::new(channels, sample_rate);
                Some(decoder)
            }
            _ => None,
        };
        Self {
            fx: crate::xapo::XapoChain::default(),
            fx_out: VecDeque::new(),
            send_filters: HashMap::new(),
            filter: VoiceFilter::DEFAULT,
            filter_state: [FilterState::default(); 8],
            id,
            format,
            volume: 1.0,
            channel_volumes: [1.0; 8],
            output_matrix: None,
            pitch_ratio: 1.0,
            playing: false,
            submix_target: None,
            send_targets: Vec::new(),
            output_disabled: false,
            callback: 0,
            queue: VecDeque::new(),
            samples_played: 0,
            phase: 0.0,
            a: [0.0; 8],
            b: [0.0; 8],
            a_valid: false,
            b_valid: false,
            primed: false,
            xma,
            opus,
        }
    }

    /// Decodes and queues a buffer.
    pub fn submit_buffer(&mut self, buf: AudioBuffer) {
        let ch = self.format.channels();
        let pcm: Vec<f32> = match self.format {
            WaveFormat::Pcm16 { .. } => buf
                .data
                .chunks_exact(2)
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect(),
            WaveFormat::PcmF32 { .. } => buf
                .data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(-1.0, 1.0))
                .collect(),
            WaveFormat::Xma2 { .. } | WaveFormat::Xma1 { .. } => match &mut self.xma {
                Some(dec) => dec.decode_packets(&buf.data).unwrap_or_default(),
                None => Vec::new(),
            },
            WaveFormat::Opus { .. } => {
                if buf.data.is_empty() {
                    Vec::new()
                } else {
                    match &mut self.opus {
                        Some(dec) => dec.decode_stream(&buf.data),
                        None => Vec::new(),
                    }
                }
            }
        };
        let frames = pcm.len() / ch;
        let begin = (buf.play_begin as usize).min(frames);
        let end = if buf.play_length == 0 {
            frames
        } else {
            (begin + buf.play_length as usize).min(frames)
        };
        let loop_start = (buf.loop_begin as usize).clamp(begin, end);
        let loop_end = if buf.loop_length == 0 {
            end
        } else {
            (loop_start + buf.loop_length as usize).min(end)
        };
        self.queue.push_back(Playing {
            pcm,
            pos: begin,
            end,
            loop_start,
            loop_end,
            loops_left: buf.loop_count,
            started: false,
            end_of_stream: buf.end_of_stream,
            context: buf.context,
        });
    }

    /// Drops every queued buffer, reporting each as ended.
    pub fn flush(&mut self, events: &mut Vec<CallbackEvent>) {
        for b in self.queue.drain(..) {
            if self.callback != 0 {
                events.push(CallbackEvent {
                    callback: self.callback,
                    event: VoiceEvent::BufferEnd(b.context),
                });
            }
        }
        if let Some(dec) = &mut self.xma {
            dec.reset();
        }
        self.primed = false;
    }

    /// `ExitLoop`: the current buffer stops looping after this pass.
    pub fn exit_loop(&mut self) {
        if let Some(b) = self.queue.front_mut() {
            b.loops_left = 0;
        }
    }

    /// `Discontinuity`: the last queued buffer ends the stream.
    pub fn discontinuity(&mut self) {
        if let Some(b) = self.queue.back_mut() {
            b.end_of_stream = true;
        }
    }

    pub fn buffers_queued(&self) -> u32 {
        self.queue.len() as u32
    }

    /// The context of the buffer being played (0: none).
    pub fn current_context(&self) -> u64 {
        self.queue.front().map_or(0, |b| b.context)
    }

    /// The next source frame with the voice filter applied at the source
    /// rate, as XAudio2 filters before resampling.
    fn next_frame(&mut self, events: &mut Vec<CallbackEvent>) -> Option<[f32; 8]> {
        let mut frame = if self.fx.is_empty() {
            self.next_raw_frame(events)?
        } else {
            self.next_effect_frame(events)?
        };
        if !self.filter.is_pass_through() {
            let filter = self.filter;
            let och = self.out_channels();
            for (x, st) in frame.iter_mut().zip(&mut self.filter_state).take(och) {
                *x = st.step(&filter, *x);
            }
        }
        Some(frame)
    }

    /// Channels leaving the effect chain (the voice's own when it has none).
    pub fn out_channels(&self) -> usize {
        self.fx.out_channels(self.format.channels())
    }

    /// Installs a built effect chain (`SetEffectChain`); the previous chain is
    /// unlocked and released, and queued processed frames are dropped.
    pub fn set_effects(&mut self, chain: crate::xapo::XapoChain) {
        self.fx = chain;
        self.fx_out.clear();
    }

    /// One frame through the effect chain: source frames are pulled a block at
    /// a time, processed, and served from `fx_out`.
    fn next_effect_frame(&mut self, events: &mut Vec<CallbackEvent>) -> Option<[f32; 8]> {
        const BLOCK: usize = 480;
        if self.fx_out.is_empty() {
            let ch = self.format.channels();
            let mut input = Vec::with_capacity(BLOCK * ch);
            let mut n = 0;
            while n < BLOCK {
                let Some(f) = self.next_raw_frame(events) else {
                    break;
                };
                input.extend_from_slice(&f[..ch]);
                n += 1;
            }
            if n == 0 {
                return None;
            }
            let och = self.fx.out_channels(ch);
            let processed = self.fx.process(&input, ch, n);
            for f in processed.chunks_exact(och) {
                let mut frame = [0.0f32; 8];
                frame[..och].copy_from_slice(f);
                self.fx_out.push_back(frame);
            }
        }
        self.fx_out.pop_front()
    }

    /// Sets the voice filter, keeping filter memory so changes do not click.
    pub fn set_filter(&mut self, filter: VoiceFilter) {
        self.filter = filter;
    }

    /// The next source frame, advancing through buffers, loops and their
    /// callbacks; `None` once the queue runs dry.
    fn next_raw_frame(&mut self, events: &mut Vec<CallbackEvent>) -> Option<[f32; 8]> {
        let ch = self.format.channels();
        let cb = self.callback;
        let mut push = |e: VoiceEvent| {
            if cb != 0 {
                events.push(CallbackEvent {
                    callback: cb,
                    event: e,
                });
            }
        };
        loop {
            let b = self.queue.front_mut()?;
            if !b.started {
                b.started = true;
                push(VoiceEvent::BufferStart(b.context));
            }
            let limit = if b.loops_left > 0 { b.loop_end } else { b.end };
            if b.pos < limit {
                let mut f = [0.0f32; 8];
                f[..ch].copy_from_slice(&b.pcm[b.pos * ch..b.pos * ch + ch]);
                b.pos += 1;
                return Some(f);
            }
            if b.loops_left > 0 && b.loop_end > b.loop_start {
                if b.loops_left != 255 {
                    b.loops_left -= 1;
                }
                b.pos = b.loop_start;
                push(VoiceEvent::LoopEnd(b.context));
                continue;
            }
            let done = self.queue.pop_front().expect("front");
            push(VoiceEvent::BufferEnd(done.context));
            if done.end_of_stream {
                push(VoiceEvent::StreamEnd);
            }
        }
    }

    /// Mix `frames` stereo frames at `out_rate` into `out` (`frames * 2`
    /// samples), resampling linearly from the source rate times the
    /// frequency ratio.
    pub fn mix_into(
        &mut self,
        out: &mut [f32],
        frames: usize,
        out_rate: u32,
        events: &mut Vec<CallbackEvent>,
    ) {
        if !self.playing {
            return;
        }
        let ch = self.format.channels();
        if self.callback != 0 {
            let step = f64::from(self.format.sample_rate()) * f64::from(self.pitch_ratio)
                / f64::from(out_rate.max(1));
            let bytes = match self.format {
                WaveFormat::Pcm16 { .. } => 2,
                _ => 4,
            };
            let needed = (frames as f64 * step).ceil() as usize * ch * bytes;
            let queued: usize = self
                .queue
                .iter()
                .map(|b| (b.end.saturating_sub(b.pos)) * ch * bytes)
                .sum();
            events.push(CallbackEvent {
                callback: self.callback,
                event: VoiceEvent::PassStart {
                    bytes_required: needed.saturating_sub(queued) as u32,
                },
            });
        }
        let och = self.out_channels();
        let step = f64::from(self.format.sample_rate()) * f64::from(self.pitch_ratio.max(0.0005))
            / f64::from(out_rate.max(1));
        // Source position = a frame index plus `phase`; output is the
        // linear blend of the frames on either side (`a`, `b`).
        if !self.primed || !self.a_valid {
            match self.next_frame(events) {
                Some(f) => {
                    self.a = f;
                    self.samples_played += 1;
                    self.b = match self.next_frame(events) {
                        Some(f) => {
                            self.samples_played += 1;
                            self.b_valid = true;
                            f
                        }
                        None => {
                            self.b_valid = false;
                            [0.0; 8]
                        }
                    };
                    self.a_valid = true;
                    self.phase = 0.0;
                    self.primed = true;
                }
                None => self.a_valid = false,
            }
        } else if !self.b_valid {
            // A buffer can arrive between render calls while the final old
            // frame still occupies the first interpolation sample.
            if let Some(frame) = self.next_frame(events) {
                self.b = frame;
                self.b_valid = true;
                self.samples_played += 1;
            }
        }
        for f in 0..frames {
            if !self.a_valid {
                // Starved: silence until more buffers arrive (then re-prime).
                self.primed = false;
                break;
            }
            let t = self.phase as f32;
            let at = |k: usize| (self.a[k] + (self.b[k] - self.a[k]) * t) * self.channel_volumes[k];
            let (l, r) = if let Some(mat) = &self.output_matrix {
                if mat.len() >= och * 2 {
                    let mut left = 0.0f32;
                    let mut right = 0.0f32;
                    for c in 0..och {
                        let s = at(c);
                        left += s * mat[c];
                        right += s * mat[och + c];
                    }
                    (left, right)
                } else if och >= 2 {
                    (at(0), at(1))
                } else {
                    (at(0), at(0))
                }
            } else if och >= 2 {
                (at(0), at(1))
            } else {
                (at(0), at(0))
            };
            out[f * 2] += l * self.volume;
            out[f * 2 + 1] += r * self.volume;
            self.phase += step;
            while self.phase >= 1.0 {
                self.phase -= 1.0;
                self.a = self.b;
                self.a_valid = self.b_valid;
                match self.next_frame(events) {
                    Some(fr) => {
                        self.b = fr;
                        self.b_valid = true;
                        self.samples_played += 1;
                    }
                    None => {
                        self.b = [0.0; 8];
                        self.b_valid = false;
                    }
                }
            }
        }
        if self.callback != 0 {
            events.push(CallbackEvent {
                callback: self.callback,
                event: VoiceEvent::PassEnd,
            });
        }
    }
}

/// Optional DSP effect stage applied to a submix or mastering voice.
#[derive(Debug, Clone, PartialEq)]
pub enum DspEffect {
    Gain(f32),
    SoftLimiter {
        threshold: f32,
    },
    LowPass {
        alpha: f32,
        prev_l: f32,
        prev_r: f32,
    },
    /// Partitioned overlap-add convolution reverb wired into live DSP processing.
    ConvolutionReverb {
        ir: Vec<f32>,
        block_size: usize,
        wet: f32,
    },
}

impl DspEffect {
    pub fn process_stereo(&mut self, buf: &mut [f32]) {
        match self {
            Self::Gain(g) => {
                for s in buf.iter_mut() {
                    *s *= *g;
                }
            }
            Self::SoftLimiter { threshold } => {
                let t = threshold.max(0.1);
                for s in buf.iter_mut() {
                    if s.abs() > t {
                        *s = s.signum()
                            * (t + (1.0 - t) * ((s.abs() - t) / (1.0 - t + 1e-4)).tanh());
                    }
                }
            }
            Self::LowPass {
                alpha,
                prev_l,
                prev_r,
            } => {
                let a = alpha.clamp(0.0, 1.0);
                for frame in buf.chunks_exact_mut(2) {
                    *prev_l = *prev_l + a * (frame[0] - *prev_l);
                    *prev_r = *prev_r + a * (frame[1] - *prev_r);
                    frame[0] = *prev_l;
                    frame[1] = *prev_r;
                }
            }
            Self::ConvolutionReverb {
                ir,
                block_size,
                wet,
            } => {
                let frames = buf.len() / 2;
                if frames == 0 || ir.is_empty() {
                    return;
                }
                let mut left = Vec::with_capacity(frames);
                let mut right = Vec::with_capacity(frames);
                for frame in buf.chunks_exact(2) {
                    left.push(frame[0]);
                    right.push(frame[1]);
                }
                let conv_l = XdspConvolutionReverb::convolve_overlap_add(&left, ir, *block_size);
                let conv_r = XdspConvolutionReverb::convolve_overlap_add(&right, ir, *block_size);
                let w = wet.clamp(0.0, 1.0);
                let dry = 1.0 - w;
                for (i, frame) in buf.chunks_exact_mut(2).enumerate() {
                    let yl = dry * frame[0] + w * conv_l[i];
                    let yr = dry * frame[1] + w * conv_r[i];
                    frame[0] = if yl.is_finite() {
                        yl.clamp(-4.0, 4.0)
                    } else {
                        0.0
                    };
                    frame[1] = if yr.is_finite() {
                        yr.clamp(-4.0, 4.0)
                    } else {
                        0.0
                    };
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct SubmixVoice {
    pub id: u32,
    /// Title XAPO effects on the (stereo) bus.
    pub fx: crate::xapo::XapoChain,
    /// `SetFilterParameters` on the submix bus.
    pub filter: BusFilter,
    /// `SetOutputFilterParameters`: one filter per destination voice id.
    pub send_filters: HashMap<u32, BusFilter>,
    pub volume: f32,
    pub effects: Vec<DspEffect>,
    /// Per-channel gains. The mixer is stereo, so channels 0 and 1 scale the
    /// left and right buses.
    pub channel_volumes: [f32; 8],
    /// Stereo output matrix `[L->L, R->L, L->R, R->R]` (destination-major,
    /// as XAudio2 lays out level matrices).
    pub output_matrix: Option<[f32; 4]>,
    /// Destination voices (`SetOutputVoices`); empty sends to the mastering voice.
    pub send_targets: Vec<u32>,
    /// `SetOutputVoices` with zero sends: processed but not heard.
    pub output_disabled: bool,
}

impl SubmixVoice {
    pub fn new(id: u32) -> Self {
        Self {
            id,
            fx: crate::xapo::XapoChain::default(),
            filter: BusFilter::new(VoiceFilter::DEFAULT),
            send_filters: HashMap::new(),
            volume: 1.0,
            effects: Vec::new(),
            channel_volumes: [1.0; 8],
            output_matrix: None,
            send_targets: Vec::new(),
            output_disabled: false,
        }
    }

    /// Runs the title's XAPO effects over a stereo bus in `MAX_FRAMES` blocks.
    fn process_xapos(&mut self, buf: &mut [f32]) {
        if self.fx.is_empty() {
            return;
        }
        for block in buf.chunks_mut(crate::xapo::MAX_FRAMES * 2) {
            let frames = block.len() / 2;
            let out = self.fx.process(block, 2, frames);
            // Chains on a bus are validated to end in stereo.
            block[..frames * 2].copy_from_slice(&out[..frames * 2]);
        }
    }

    /// Applies volume, channel volumes and the output matrix to a stereo bus.
    fn apply_output_gains(&self, buf: &mut [f32]) {
        let (gl, gr) = (self.channel_volumes[0], self.channel_volumes[1]);
        for frame in buf.chunks_exact_mut(2) {
            let l = frame[0] * self.volume * gl;
            let r = frame[1] * self.volume * gr;
            let (l, r) = match self.output_matrix {
                Some([ll, rl, lr, rr]) => (l * ll + r * rl, l * lr + r * rr),
                None => (l, r),
            };
            frame[0] = l;
            frame[1] = r;
        }
    }
}

/// Converts an XAudio2 level matrix (`dst_channels` rows of `src_channels`
/// gains, element `[d * src + s]`) to the mixer's stereo form: rows for the
/// left and right buses. A mono destination feeds both buses; destination
/// channels past the first two have no bus in the stereo mixer and are
/// dropped. Returns `None` for a malformed matrix.
pub fn stereo_rows_from_level_matrix(
    matrix: &[f32],
    src_channels: usize,
    dst_channels: usize,
) -> Option<Vec<f32>> {
    if src_channels == 0
        || dst_channels == 0
        || matrix.len() != src_channels.checked_mul(dst_channels)?
        || matrix.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let left = &matrix[..src_channels];
    let right = if dst_channels >= 2 {
        &matrix[src_channels..2 * src_channels]
    } else {
        left
    };
    Some(left.iter().chain(right).copied().collect())
}

/// A deferred XAudio2 voice parameter change queued under a non-zero `OperationSet`.
#[derive(Debug, Clone)]
pub enum PendingVoiceOp {
    SetVolume {
        voice_id: u32,
        volume: f32,
    },
    SetChannelVolumes {
        voice_id: u32,
        volumes: Vec<f32>,
    },
    SetOutputMatrix {
        voice_id: u32,
        matrix: Vec<f32>,
    },
    SetSendTargets {
        voice_id: u32,
        targets: Vec<u32>,
    },
    SetFilter {
        voice_id: u32,
        filter: VoiceFilter,
    },
    SetOutputFilter {
        voice_id: u32,
        destination: u32,
        filter: VoiceFilter,
    },
    SetEffectEnabled {
        voice_id: u32,
        index: usize,
        enabled: bool,
    },
    SetEffectParameters {
        voice_id: u32,
        index: usize,
        data: Vec<u8>,
    },
    Start {
        voice_id: u32,
    },
    Stop {
        voice_id: u32,
    },
    ExitLoop {
        voice_id: u32,
    },
    SetFrequencyRatio {
        voice_id: u32,
        ratio: f32,
    },
}

/// XAudio2 engine state managing mastering, submix, and source voices.
#[derive(Debug)]
pub struct XAudio2Engine {
    next_id: AtomicU32,
    pub master_volume: f32,
    pub master_sample_rate: u32,
    pub master_effects: Vec<DspEffect>,
    pub submixes: HashMap<u32, SubmixVoice>,
    pub sources: HashMap<u32, SourceVoice>,
    pub frames_mixed: u64,
    /// The mastering voice's id (0: none yet).
    pub mastering: u32,
    /// `StartEngine` / `StopEngine`.
    pub running: bool,
    pending_ops: Vec<(u32, PendingVoiceOp)>,
}

impl Default for XAudio2Engine {
    fn default() -> Self {
        Self::new(48_000)
    }
}

impl XAudio2Engine {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            next_id: AtomicU32::new(1),
            master_volume: 1.0,
            master_sample_rate: sample_rate,
            master_effects: vec![DspEffect::SoftLimiter { threshold: 0.95 }],
            submixes: HashMap::new(),
            sources: HashMap::new(),
            frames_mixed: 0,
            mastering: 0,
            running: true,
            pending_ops: Vec::new(),
        }
    }

    /// The title effect `index` on a source or submix/mastering voice.
    pub fn effect_mut(&mut self, voice_id: u32, index: usize) -> Option<&mut crate::xapo::Xapo> {
        let chain = if let Some(v) = self.sources.get_mut(&voice_id) {
            &mut v.fx
        } else {
            &mut self.submixes.get_mut(&voice_id)?.fx
        };
        chain.effects.get_mut(index)
    }

    /// Replaces a voice's effect chain (the old one is unlocked and released).
    /// `false` if the voice does not exist.
    pub fn set_effects(&mut self, voice_id: u32, chain: crate::xapo::XapoChain) -> bool {
        if let Some(v) = self.sources.get_mut(&voice_id) {
            v.set_effects(chain);
            true
        } else if let Some(s) = self.submixes.get_mut(&voice_id) {
            s.fx = chain;
            true
        } else {
            false
        }
    }

    /// Queues a voice operation under `op_set` (`0` applies immediately).
    pub fn apply_or_queue_op(&mut self, op_set: u32, op: PendingVoiceOp) {
        if op_set == 0 {
            self.apply_voice_op(op);
        } else {
            self.pending_ops.push((op_set, op));
        }
    }

    /// Commits all deferred operations matching `op_set` (`0` = `XAUDIO2_COMMIT_ALL`).
    pub fn commit_changes(&mut self, op_set: u32) {
        let mut remaining = Vec::new();
        let mut to_apply = Vec::new();
        for (set_id, op) in self.pending_ops.drain(..) {
            if op_set == 0 || set_id == op_set {
                to_apply.push(op);
            } else {
                remaining.push((set_id, op));
            }
        }
        self.pending_ops = remaining;
        for op in to_apply {
            self.apply_voice_op(op);
        }
    }

    fn apply_voice_op(&mut self, op: PendingVoiceOp) {
        match op {
            PendingVoiceOp::SetVolume { voice_id, volume } => {
                if let Some(v) = self.sources.get_mut(&voice_id) {
                    v.volume = volume;
                } else if let Some(s) = self.submixes.get_mut(&voice_id) {
                    s.volume = volume;
                }
            }
            PendingVoiceOp::SetChannelVolumes { voice_id, volumes } => {
                let target = if let Some(v) = self.sources.get_mut(&voice_id) {
                    Some(&mut v.channel_volumes)
                } else {
                    self.submixes
                        .get_mut(&voice_id)
                        .map(|s| &mut s.channel_volumes)
                };
                if let Some(channel_volumes) = target {
                    for (dst, &src) in channel_volumes.iter_mut().zip(volumes.iter()) {
                        *dst = src;
                    }
                }
            }
            PendingVoiceOp::SetOutputMatrix { voice_id, matrix } => {
                if let Some(v) = self.sources.get_mut(&voice_id) {
                    v.output_matrix = Some(matrix);
                } else if let Some(s) = self.submixes.get_mut(&voice_id) {
                    // `matrix` is in stereo-row form: [L row; R row].
                    let half = matrix.len() / 2;
                    let at = |row: usize, col: usize| {
                        if col < half {
                            matrix[row * half + col]
                        } else {
                            0.0
                        }
                    };
                    s.output_matrix = Some(if half == 1 {
                        // Mono submix: its one bus (both stereo lanes carry it).
                        [at(0, 0), 0.0, at(1, 0), 0.0]
                    } else {
                        [at(0, 0), at(0, 1), at(1, 0), at(1, 1)]
                    });
                }
            }
            PendingVoiceOp::SetFilter { voice_id, filter } => {
                if let Some(v) = self.sources.get_mut(&voice_id) {
                    v.set_filter(filter);
                } else if let Some(s) = self.submixes.get_mut(&voice_id) {
                    s.filter.set(filter);
                }
            }
            PendingVoiceOp::SetEffectEnabled {
                voice_id,
                index,
                enabled,
            } => {
                if let Some(fx) = self.effect_mut(voice_id, index) {
                    fx.enabled = enabled;
                }
            }
            PendingVoiceOp::SetEffectParameters {
                voice_id,
                index,
                data,
            } => {
                if let Some(fx) = self.effect_mut(voice_id, index) {
                    fx.set_parameters(&data);
                }
            }
            PendingVoiceOp::Start { voice_id } => {
                if let Some(v) = self.sources.get_mut(&voice_id) {
                    v.playing = true;
                }
            }
            PendingVoiceOp::Stop { voice_id } => {
                if let Some(v) = self.sources.get_mut(&voice_id) {
                    v.playing = false;
                }
            }
            PendingVoiceOp::ExitLoop { voice_id } => {
                if let Some(v) = self.sources.get_mut(&voice_id) {
                    v.exit_loop();
                }
            }
            PendingVoiceOp::SetFrequencyRatio { voice_id, ratio } => {
                if let Some(v) = self.sources.get_mut(&voice_id) {
                    v.pitch_ratio = ratio.clamp(1.0 / 1024.0, 1024.0);
                }
            }
            PendingVoiceOp::SetOutputFilter {
                voice_id,
                destination,
                filter,
            } => {
                let map = if let Some(v) = self.sources.get_mut(&voice_id) {
                    Some(&mut v.send_filters)
                } else {
                    self.submixes
                        .get_mut(&voice_id)
                        .map(|s| &mut s.send_filters)
                };
                if let Some(map) = map {
                    map.entry(destination)
                        .and_modify(|f| f.set(filter))
                        .or_insert_with(|| BusFilter::new(filter));
                }
            }
            PendingVoiceOp::SetSendTargets { voice_id, targets } => {
                if let Some(v) = self.sources.get_mut(&voice_id) {
                    v.submix_target = targets.first().copied();
                    v.send_targets = targets;
                } else if let Some(s) = self.submixes.get_mut(&voice_id) {
                    s.send_targets = targets;
                }
            }
        }
    }

    /// `IXAudio2Voice::SetOutputVoices`: `None` restores the default (the
    /// mastering voice), `Some(empty)` silences the voice's output, and a
    /// list routes it to each destination.
    pub fn set_output_voices(&mut self, voice_id: u32, targets: Option<Vec<u32>>) {
        let disabled = targets.as_ref().is_some_and(Vec::is_empty);
        let targets = targets.unwrap_or_default();
        if let Some(v) = self.sources.get_mut(&voice_id) {
            v.output_disabled = disabled;
            v.submix_target = targets.first().copied();
            v.send_targets = targets;
        } else if let Some(s) = self.submixes.get_mut(&voice_id) {
            s.output_disabled = disabled;
            s.send_targets = targets;
        }
    }

    pub fn create_submix_voice(&mut self) -> u32 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.submixes.insert(id, SubmixVoice::new(id));
        id
    }

    /// Submix ids ordered so every submix is mixed before the submixes it
    /// sends to (deepest first). Chains longer than 16 or cycles are cut:
    /// their remaining output goes to the master bus.
    fn submix_order(&self) -> Vec<u32> {
        fn depth(eng: &XAudio2Engine, id: u32, memo: &mut HashMap<u32, u32>, guard: u32) -> u32 {
            if let Some(&d) = memo.get(&id) {
                return d;
            }
            let d = if guard >= 16 {
                0
            } else {
                eng.submixes.get(&id).map_or(0, |s| {
                    s.send_targets
                        .iter()
                        .filter(|&&t| {
                            t != id && t != eng.mastering && eng.submixes.contains_key(&t)
                        })
                        .map(|&t| 1 + depth(eng, t, memo, guard + 1))
                        .max()
                        .unwrap_or(0)
                })
            };
            memo.insert(id, d);
            d
        }
        let mut memo = HashMap::new();
        let mut ids: Vec<(u32, u32)> = self
            .submixes
            .keys()
            .map(|&id| (depth(self, id, &mut memo, 0), id))
            .collect();
        ids.sort_unstable_by(|a, b| b.cmp(a));
        ids.into_iter().map(|(_, id)| id).collect()
    }

    pub fn create_source_voice(&mut self, format: WaveFormat) -> u32 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.sources.insert(id, SourceVoice::new(id, format));
        id
    }

    pub fn destroy_voice(&mut self, id: u32) {
        self.sources.remove(&id);
        self.submixes.remove(&id);
        for v in self.sources.values_mut() {
            if v.submix_target == Some(id) {
                v.submix_target = None;
            }
            v.send_targets.retain(|&t| t != id);
        }
        for s in self.submixes.values_mut() {
            s.send_targets.retain(|&t| t != id);
        }
    }

    /// Render `frames` interleaved stereo `f32` samples across the full voice graph.
    pub fn render_stereo(&mut self, frames: usize) -> Vec<f32> {
        self.render(frames).0
    }

    /// As [`Self::render_stereo`], with the callback events the pass raised
    /// (to be delivered without the engine locked: callbacks submit buffers).
    pub fn render(&mut self, frames: usize) -> (Vec<f32>, Vec<CallbackEvent>) {
        let mut master = vec![0.0f32; frames * 2];
        let mut events = Vec::new();
        if !self.running {
            return (master, events);
        }
        let mut submix_bufs: HashMap<u32, Vec<f32>> = self
            .submixes
            .keys()
            .map(|&id| (id, vec![0.0f32; frames * 2]))
            .collect();
        let rate = self.master_sample_rate;
        let mut ids: Vec<u32> = self.sources.keys().copied().collect();
        ids.sort_unstable();
        let mastering = self.mastering;
        // Adds `src` to `target`'s bus, or the master bus when `target` is
        // the mastering voice or not a pending submix.
        let route =
            |bufs: &mut HashMap<u32, Vec<f32>>, master: &mut [f32], target: u32, src: &[f32]| {
                let dst = match bufs.get_mut(&target) {
                    Some(buf) if target != mastering => buf.as_mut_slice(),
                    _ => master,
                };
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += s;
                }
            };
        for id in ids {
            let voice = self.sources.get_mut(&id).expect("listed");
            if voice.output_disabled {
                // Plays (callbacks, positions) but feeds no destination.
                let mut scratch = vec![0.0f32; frames * 2];
                voice.mix_into(&mut scratch, frames, rate, &mut events);
            } else if !voice.send_targets.is_empty() || !voice.send_filters.is_empty() {
                let mut scratch = vec![0.0f32; frames * 2];
                voice.mix_into(&mut scratch, frames, rate, &mut events);
                let targets = if voice.send_targets.is_empty() {
                    vec![voice.submix_target.unwrap_or(mastering)]
                } else {
                    voice.send_targets.clone()
                };
                for target in targets {
                    match voice.send_filters.get_mut(&target) {
                        Some(f) if !f.params.is_pass_through() => {
                            let mut filtered = scratch.clone();
                            f.process(&mut filtered);
                            route(&mut submix_bufs, &mut master, target, &filtered);
                        }
                        _ => route(&mut submix_bufs, &mut master, target, &scratch),
                    }
                }
            } else {
                match voice
                    .submix_target
                    .filter(|t| *t != mastering)
                    .and_then(|t| submix_bufs.get_mut(&t))
                {
                    Some(buf) => voice.mix_into(buf, frames, rate, &mut events),
                    None => voice.mix_into(&mut master, frames, rate, &mut events),
                }
            }
        }

        // Deepest submixes first, so each bus is complete before it is sent on.
        for id in self.submix_order() {
            if id == mastering {
                continue;
            }
            let Some(mut buf) = submix_bufs.remove(&id) else {
                continue;
            };
            let sub = self.submixes.get_mut(&id).expect("listed");
            for fx in &mut sub.effects {
                fx.process_stereo(&mut buf);
            }
            sub.process_xapos(&mut buf);
            sub.filter.process(&mut buf);
            sub.apply_output_gains(&mut buf);
            if sub.output_disabled {
                continue;
            }
            let targets = if sub.send_targets.is_empty() {
                vec![mastering]
            } else {
                sub.send_targets.clone()
            };
            for target in targets {
                match sub.send_filters.get_mut(&target) {
                    Some(f) if !f.params.is_pass_through() => {
                        let mut filtered = buf.clone();
                        f.process(&mut filtered);
                        route(&mut submix_bufs, &mut master, target, &filtered);
                    }
                    _ => route(&mut submix_bufs, &mut master, target, &buf),
                }
            }
        }

        let mv = self.master_volume;
        if let Some(m) = self.submixes.get(&mastering) {
            // The mastering voice's own volume and per-channel gains.
            let (gl, gr) = (
                m.volume * m.channel_volumes[0],
                m.volume * m.channel_volumes[1],
            );
            for frame in master.chunks_exact_mut(2) {
                frame[0] *= gl;
                frame[1] *= gr;
            }
        }
        for s in &mut master {
            *s *= mv;
        }
        for fx in &mut self.master_effects {
            fx.process_stereo(&mut master);
        }
        for s in &mut master {
            *s = s.clamp(-1.0, 1.0);
        }
        self.frames_mixed += frames as u64;
        (master, events)
    }
}

/// Hardware XAPU / AcpHal XMA2 context slot.
#[derive(Debug)]
pub struct XmaHardwareContext {
    pub id: u32,
    pub enabled: bool,
    pub channels: u8,
    pub sample_rate: u32,
    pub loop_count: u8,
    pub decoder: XmaDecoder,
    pub output_ring: VecDeque<f32>,
}

/// Maximum cumulative bytes pinned in the process working set by
/// `STRATA_AUDIO_LOCK=1` (1 GiB cap).
pub const MAX_AUDIO_LOCK_BYTES: usize = 1024 * 1024 * 1024;

static AUDIO_LOCKED_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Returns `true` when opt-in audio heap working-set pinning (`STRATA_AUDIO_LOCK=1`)
/// is enabled.
pub fn audio_lock_enabled() -> bool {
    crate::envx::var("STRATA_AUDIO_LOCK").ok().is_some_and(|v| {
        let t = v.trim();
        t == "1" || t.eq_ignore_ascii_case("true")
    })
}

#[cfg(windows)]
fn try_virtual_lock_audio(ptr: *const u8, len: usize) -> bool {
    use std::sync::atomic::Ordering;
    if !audio_lock_enabled() || len == 0 {
        return false;
    }
    let prev = AUDIO_LOCKED_BYTES.fetch_add(len, Ordering::AcqRel);
    if prev.saturating_add(len) > MAX_AUDIO_LOCK_BYTES {
        AUDIO_LOCKED_BYTES.fetch_sub(len, Ordering::AcqRel);
        return false;
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessWorkingSetSize(
            process: *mut std::ffi::c_void,
            min_size: *mut usize,
            max_size: *mut usize,
        ) -> i32;
        fn SetProcessWorkingSetSize(
            process: *mut std::ffi::c_void,
            min_size: usize,
            max_size: usize,
        ) -> i32;
        fn VirtualLock(addr: *const std::ffi::c_void, size: usize) -> i32;
    }
    // SAFETY: `ptr` points to `len` valid committed bytes owned by `Vec<u8>`.
    unsafe {
        if VirtualLock(ptr.cast(), len) != 0 {
            return true;
        }
        let proc = GetCurrentProcess();
        let (mut min_ws, mut max_ws) = (0usize, 0usize);
        if GetProcessWorkingSetSize(proc, &mut min_ws, &mut max_ws) != 0 {
            let grow = len.saturating_add(4 * 1024 * 1024);
            let _ = SetProcessWorkingSetSize(
                proc,
                min_ws.saturating_add(grow),
                max_ws.saturating_add(grow),
            );
            if VirtualLock(ptr.cast(), len) != 0 {
                return true;
            }
        }
    }
    AUDIO_LOCKED_BYTES.fetch_sub(len, Ordering::AcqRel);
    false
}

#[cfg(windows)]
fn virtual_unlock_audio(ptr: *const u8, len: usize) {
    use std::sync::atomic::Ordering;
    unsafe extern "system" {
        fn VirtualUnlock(addr: *const std::ffi::c_void, size: usize) -> i32;
    }
    // SAFETY: `ptr`/`len` was previously locked by `try_virtual_lock_audio`.
    unsafe {
        let _ = VirtualUnlock(ptr.cast(), len);
    }
    AUDIO_LOCKED_BYTES.fetch_sub(len, Ordering::AcqRel);
}

/// XAPU / AcpHal hardware audio processor manager.
#[derive(Debug, Default)]
pub struct XapuHal {
    next_ctx: u32,
    pub contexts: HashMap<u32, XmaHardwareContext>,
    pub apu_allocations: HashMap<usize, Vec<u8>>,
    locked_ptrs: std::collections::HashSet<usize>,
}

impl XapuHal {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn apu_alloc(&mut self, size: usize) -> usize {
        let mut buf = vec![0u8; size.max(64)];
        let ptr = buf.as_mut_ptr() as usize;
        #[cfg(windows)]
        if try_virtual_lock_audio(buf.as_ptr(), buf.len()) {
            self.locked_ptrs.insert(ptr);
        }
        self.apu_allocations.insert(ptr, buf);
        ptr
    }

    pub fn apu_free(&mut self, ptr: usize) -> bool {
        if let Some(buf) = self.apu_allocations.remove(&ptr) {
            #[cfg(windows)]
            if self.locked_ptrs.remove(&ptr) {
                virtual_unlock_audio(buf.as_ptr(), buf.len());
            }
            let _ = buf;
            true
        } else {
            false
        }
    }
}

impl Drop for XapuHal {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            let locked: Vec<usize> = self.locked_ptrs.drain().collect();
            for ptr in locked {
                if let Some(buf) = self.apu_allocations.get(&ptr) {
                    virtual_unlock_audio(buf.as_ptr(), buf.len());
                }
            }
        }
    }
}

impl XapuHal {
    /// Hardware XMA decoder contexts a title may hold at once.
    pub const MAX_XMA_CONTEXTS: usize = 512;

    /// Creates `count` contexts all-or-nothing: on any failure the contexts
    /// already created by this call are released and `None` is returned.
    pub fn allocate_xma_contexts(
        &mut self,
        count: usize,
        channels: u8,
        sample_rate: u32,
    ) -> Option<Vec<u32>> {
        if count > Self::MAX_XMA_CONTEXTS.saturating_sub(self.contexts.len()) {
            return None;
        }
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            match self.create_xma_context(channels, sample_rate) {
                Some(id) => ids.push(id),
                None => {
                    for id in ids {
                        self.contexts.remove(&id);
                    }
                    return None;
                }
            }
        }
        Some(ids)
    }

    pub fn create_xma_context(&mut self, channels: u8, sample_rate: u32) -> Option<u32> {
        if self.contexts.len() >= Self::MAX_XMA_CONTEXTS {
            return None;
        }
        let dec = XmaDecoder::new(channels, sample_rate).ok()?;
        let id = self.next_ctx;
        self.next_ctx = self.next_ctx.checked_add(1)?;
        self.contexts.insert(
            id,
            XmaHardwareContext {
                id,
                enabled: false,
                channels,
                sample_rate,
                loop_count: 0,
                decoder: dec,
                output_ring: VecDeque::new(),
            },
        );
        Some(id)
    }

    pub fn submit_xma_packets(
        &mut self,
        ctx_id: u32,
        packets: &[u8],
    ) -> Result<usize, strata_formats::xma::XmaError> {
        let ctx = self
            .contexts
            .get_mut(&ctx_id)
            .ok_or(strata_formats::xma::XmaError::InvalidPacket)?;
        let pcm = ctx.decoder.decode_packets(packets)?;
        let count = pcm.len();
        ctx.output_ring.extend(pcm);
        Ok(count)
    }
}

/// Live Windows `winmm.dll` (`waveOut`) PCM audio output sink that converts
/// mixed stereo `f32` frames from [`XAudio2Engine`] into 16-bit PCM and
/// plays them on the host's default audio device (zero external crates).
pub struct WinmmAudioSink {
    hwo: isize,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames_written: u64,
}

#[repr(C)]
struct WaveFormatEx {
    w_format_tag: u16,
    n_channels: u16,
    n_samples_per_sec: u32,
    n_avg_bytes_per_sec: u32,
    n_block_align: u16,
    w_bits_per_sample: u16,
    cb_size: u16,
}

#[repr(C)]
struct WaveHdr {
    lp_data: *mut u8,
    dw_buffer_length: u32,
    dw_bytes_recorded: u32,
    dw_user: usize,
    dw_flags: u32,
    dw_loops: u32,
    lp_next: *mut WaveHdr,
    reserved: usize,
}

#[cfg(windows)]
#[link(name = "winmm")]
unsafe extern "system" {
    fn waveOutOpen(
        phwo: *mut isize,
        u_device_id: u32,
        pwfx: *const WaveFormatEx,
        dw_callback: usize,
        dw_instance: usize,
        fdw_open: u32,
    ) -> u32;
    fn waveOutPrepareHeader(hwo: isize, pwh: *mut WaveHdr, cbwh: u32) -> u32;
    fn waveOutWrite(hwo: isize, pwh: *mut WaveHdr, cbwh: u32) -> u32;
    fn waveOutUnprepareHeader(hwo: isize, pwh: *mut WaveHdr, cbwh: u32) -> u32;
    fn waveOutReset(hwo: isize) -> u32;
    fn waveOutClose(hwo: isize) -> u32;
}

impl WinmmAudioSink {
    /// Open the default Windows waveOut stereo 16-bit PCM device.
    #[cfg(windows)]
    pub fn open(sample_rate: u32) -> Result<Self, u32> {
        let channels = 2u16;
        let bits = 16u16;
        let block_align = channels * (bits / 8);
        let fmt = WaveFormatEx {
            w_format_tag: 1, // WAVE_FORMAT_PCM
            n_channels: channels,
            n_samples_per_sec: sample_rate,
            n_avg_bytes_per_sec: sample_rate * u32::from(block_align),
            n_block_align: block_align,
            w_bits_per_sample: bits,
            cb_size: 0,
        };
        let mut hwo: isize = 0;
        let rc = unsafe {
            waveOutOpen(&mut hwo, u32::MAX /* WAVE_MAPPER */, &fmt, 0, 0, 0)
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(Self {
            hwo,
            sample_rate,
            channels,
            frames_written: 0,
        })
    }

    /// Convert interleaved stereo `f32` samples `[-1.0, 1.0]` to i16 LE bytes.
    pub fn f32_to_pcm16_bytes(samples: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Submit one mixed stereo `f32` buffer to the host waveOut device.
    #[cfg(windows)]
    pub fn write_f32(&mut self, stereo_samples: &[f32]) -> Result<(), u32> {
        if stereo_samples.is_empty() {
            return Ok(());
        }
        let mut pcm = Self::f32_to_pcm16_bytes(stereo_samples);
        let mut hdr = WaveHdr {
            lp_data: pcm.as_mut_ptr(),
            dw_buffer_length: pcm.len() as u32,
            dw_bytes_recorded: 0,
            dw_user: 0,
            dw_flags: 0,
            dw_loops: 0,
            lp_next: std::ptr::null_mut(),
            reserved: 0,
        };
        let sz = std::mem::size_of::<WaveHdr>() as u32;
        let rc = unsafe { waveOutPrepareHeader(self.hwo, &mut hdr, sz) };
        if rc != 0 {
            return Err(rc);
        }
        let rc = unsafe { waveOutWrite(self.hwo, &mut hdr, sz) };
        if rc == 0 {
            // Wait briefly for the buffer to finish before unpreparing stack memory.
            while (unsafe { std::ptr::read_volatile(&hdr.dw_flags) } & 1/* WHDR_DONE */) == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            self.frames_written += (stereo_samples.len() / self.channels as usize) as u64;
        }
        unsafe {
            let _ = waveOutUnprepareHeader(self.hwo, &mut hdr, sz);
        }
        if rc != 0 { Err(rc) } else { Ok(()) }
    }
}

#[cfg(windows)]
impl Drop for WinmmAudioSink {
    fn drop(&mut self) {
        if self.hwo != 0 {
            unsafe {
                let _ = waveOutReset(self.hwo);
                let _ = waveOutClose(self.hwo);
            }
        }
    }
}

/// Live WASAPI shared-mode output on the default render endpoint: 32-bit
/// float stereo at the engine rate (Windows converts to the device mix
/// format: `AUTOCONVERTPCM | SRC_DEFAULT_QUALITY`), written as space frees
/// in a 100 ms buffer.
pub struct WasapiSink {
    client: *mut std::ffi::c_void,
    render: *mut std::ffi::c_void,
    pub buffer_frames: u32,
    pub sample_rate: u32,
    pub frames_written: u64,
    /// Unix hosts play through ALSA; the WASAPI pointers stay null there.
    #[cfg(not(windows))]
    alsa: Option<crate::alsa_sink::AlsaSink>,
}

// SAFETY: used only by the audio thread that made it.
unsafe impl Send for WasapiSink {}

#[cfg(windows)]
mod wasapi_ffi {
    use std::ffi::c_void;

    #[repr(C)]
    pub struct Guid(pub u32, pub u16, pub u16, pub [u8; 8]);

    pub const CLSID_MM_DEVICE_ENUMERATOR: Guid = Guid(
        0xBCDE_0395,
        0xE52F,
        0x467C,
        [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
    );
    pub const IID_IMM_DEVICE_ENUMERATOR: Guid = Guid(
        0xA956_64D2,
        0x9614,
        0x4F35,
        [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
    );
    pub const IID_IAUDIO_CLIENT: Guid = Guid(
        0x1CB9_AD4C,
        0xDBFA,
        0x4C32,
        [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
    );
    pub const IID_IAUDIO_RENDER_CLIENT: Guid = Guid(
        0xF294_ACFC,
        0x3146,
        0x4483,
        [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
    );
    pub const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid(
        0x0000_0003,
        0x0000,
        0x0010,
        [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
    );

    #[repr(C, packed(2))]
    pub struct WaveFormatExtensible {
        pub tag: u16,
        pub channels: u16,
        pub rate: u32,
        pub avg_bytes: u32,
        pub block_align: u16,
        pub bits: u16,
        pub cb_size: u16,
        pub valid_bits: u16,
        pub channel_mask: u32,
        pub sub_format: Guid,
    }

    #[link(name = "ole32")]
    unsafe extern "system" {
        pub fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
        pub fn CoCreateInstance(
            clsid: *const Guid,
            outer: *mut c_void,
            ctx: u32,
            iid: *const Guid,
            out: *mut *mut c_void,
        ) -> i32;
    }

    /// Slot `n` of a COM object's vtable.
    pub unsafe fn slot<T: Copy>(obj: *mut c_void, n: usize) -> T {
        unsafe {
            let vt = *(obj as *const *const *const ());
            std::mem::transmute_copy(&*vt.add(n))
        }
    }

    pub unsafe fn release(obj: *mut c_void) {
        if !obj.is_null() {
            unsafe {
                let f: unsafe extern "system" fn(*mut c_void) -> u32 = slot(obj, 2);
                f(obj);
            }
        }
    }
}

impl WasapiSink {
    /// Ranks Windows `EndpointFormFactor` values so physical headphones/headsets
    /// and speakers are preferred over line/digital or unknown/virtual endpoints.
    pub const fn endpoint_form_factor_rank(form_factor: u32) -> u8 {
        match form_factor {
            3 | 5 => 0,         // Headphones, Headset
            1 => 1,             // Speakers
            2 | 6 | 7 | 8 => 2, // LineLevel, HDMI/DigitalAudioDisplayDevice, SPDIF, Digital
            _ => 3,             // Unknown / virtual router
        }
    }

    #[cfg(windows)]
    unsafe fn try_open_device(
        device: *mut std::ffi::c_void,
        sample_rate: u32,
    ) -> Result<Self, (&'static str, i32)> {
        use std::ffi::c_void;
        use wasapi_ffi::*;
        let activate: unsafe extern "system" fn(
            *mut c_void,
            *const Guid,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> i32 = slot(device, 3);
        let mut client = std::ptr::null_mut();
        let hr = activate(
            device,
            &IID_IAUDIO_CLIENT,
            0x17,
            std::ptr::null_mut(),
            &mut client,
        );
        if hr < 0 {
            return Err(("IMMDevice::Activate(IAudioClient)", hr));
        }
        let fmt = WaveFormatExtensible {
            tag: 0xFFFE,
            channels: 2,
            rate: sample_rate,
            avg_bytes: sample_rate * 8,
            block_align: 8,
            bits: 32,
            cb_size: 22,
            valid_bits: 32,
            channel_mask: 3, // front left | front right
            sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
        };
        let initialize: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const WaveFormatExtensible,
            *const Guid,
        ) -> i32 = slot(client, 3);
        const AUTOCONVERTPCM: u32 = 0x8000_0000;
        const SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
        let hr = initialize(
            client,
            0, // AUDCLNT_SHAREMODE_SHARED
            AUTOCONVERTPCM | SRC_DEFAULT_QUALITY,
            1_000_000, // 100 ms, in 100 ns units
            0,
            &fmt,
            std::ptr::null(),
        );
        if hr < 0 {
            release(client);
            return Err(("IAudioClient::Initialize", hr));
        }
        let get_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 = slot(client, 4);
        let mut buffer_frames = 0u32;
        let hr = get_size(client, &mut buffer_frames);
        if hr < 0 || buffer_frames == 0 {
            release(client);
            return Err((
                "IAudioClient::GetBufferSize",
                if hr < 0 { hr } else { 0x8000_4005u32 as i32 },
            ));
        }
        let get_service: unsafe extern "system" fn(
            *mut c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> i32 = slot(client, 14);
        let mut render = std::ptr::null_mut();
        let hr = get_service(client, &IID_IAUDIO_RENDER_CLIENT, &mut render);
        if hr < 0 {
            release(client);
            return Err(("IAudioClient::GetService(IAudioRenderClient)", hr));
        }
        let start: unsafe extern "system" fn(*mut c_void) -> i32 = slot(client, 10);
        let hr = start(client);
        if hr < 0 {
            release(render);
            release(client);
            return Err(("IAudioClient::Start", hr));
        }
        Ok(Self {
            client,
            render,
            buffer_frames,
            sample_rate,
            frames_written: 0,
            #[cfg(not(windows))]
            alsa: None,
        })
    }

    /// Opens the default render endpoint for float stereo at `sample_rate`,
    /// falling back across active render endpoints if the default endpoint fails.
    #[cfg(windows)]
    pub fn open(sample_rate: u32) -> Result<Self, i32> {
        use std::ffi::c_void;
        use wasapi_ffi::*;
        unsafe {
            // Initialize once per audio thread, including across device reopen attempts.
            thread_local! {
                static COM_INITIALIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            }
            let hr = COM_INITIALIZED.with(|initialized| {
                if initialized.get() {
                    return 0;
                }
                let hr = CoInitializeEx(std::ptr::null_mut(), 0);
                // RPC_E_CHANGED_MODE means the thread already has an apartment.
                if hr >= 0 || hr == 0x8001_0106u32 as i32 {
                    initialized.set(true);
                    0
                } else {
                    hr
                }
            });
            if hr < 0 {
                eprintln!(
                    "[strata-audio] WASAPI CoInitializeEx failed: 0x{:08X}",
                    hr as u32
                );
                return Err(hr);
            }
            let mut enumerator = std::ptr::null_mut();
            let hr = CoCreateInstance(
                &CLSID_MM_DEVICE_ENUMERATOR,
                std::ptr::null_mut(),
                0x17, // CLSCTX_ALL
                &IID_IMM_DEVICE_ENUMERATOR,
                &mut enumerator,
            );
            if hr < 0 {
                eprintln!(
                    "[strata-audio] WASAPI CoCreateInstance(MMDeviceEnumerator) failed: 0x{:08X}",
                    hr as u32
                );
                return Err(hr);
            }
            let get_default: unsafe extern "system" fn(
                *mut c_void,
                u32,
                u32,
                *mut *mut c_void,
            ) -> i32 = slot(enumerator, 4);
            let mut device = std::ptr::null_mut();
            let mut last_hr = get_default(
                enumerator,
                0, /* eRender */
                0, /* eConsole */
                &mut device,
            );
            if last_hr >= 0 && !device.is_null() {
                let res = Self::try_open_device(device, sample_rate);
                release(device);
                match res {
                    Ok(sink) => {
                        release(enumerator);
                        return Ok(sink);
                    }
                    Err((step, hr)) => {
                        eprintln!(
                            "[strata-audio] WASAPI default endpoint failed at {step}: 0x{:08X}; trying active render endpoints",
                            hr as u32
                        );
                        last_hr = hr;
                    }
                }
            } else {
                eprintln!(
                    "[strata-audio] WASAPI GetDefaultAudioEndpoint failed: 0x{:08X}; trying active render endpoints",
                    last_hr as u32
                );
            }

            // Fallback: enumerate all active render endpoints (eRender = 0, DEVICE_STATE_ACTIVE = 1).
            let enum_endpoints: unsafe extern "system" fn(
                *mut c_void,
                u32,
                u32,
                *mut *mut c_void,
            ) -> i32 = slot(enumerator, 3);
            let mut collection = std::ptr::null_mut();
            let hr = enum_endpoints(enumerator, 0, 1, &mut collection);
            if hr >= 0 && !collection.is_null() {
                let get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                    slot(collection, 3);
                let item: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                    slot(collection, 4);
                let mut count = 0u32;
                if get_count(collection, &mut count) >= 0 {
                    for idx in 0..count {
                        let mut alt = std::ptr::null_mut();
                        if item(collection, idx, &mut alt) >= 0 && !alt.is_null() {
                            let res = Self::try_open_device(alt, sample_rate);
                            release(alt);
                            match res {
                                Ok(sink) => {
                                    release(collection);
                                    release(enumerator);
                                    return Ok(sink);
                                }
                                Err((step, hr)) => {
                                    eprintln!(
                                        "[strata-audio] WASAPI fallback endpoint #{idx} failed at {step}: 0x{:08X}",
                                        hr as u32
                                    );
                                    last_hr = hr;
                                }
                            }
                        }
                    }
                }
                release(collection);
            }
            release(enumerator);
            Err(last_hr)
        }
    }

    #[cfg(not(windows))]
    pub fn open(sample_rate: u32) -> Result<Self, i32> {
        let alsa = crate::alsa_sink::AlsaSink::open_default(sample_rate)
            .map_err(|_| 0x8000_4001u32 as i32)?;
        Ok(Self {
            client: std::ptr::null_mut(),
            render: std::ptr::null_mut(),
            buffer_frames: alsa.buffer_frames,
            sample_rate,
            frames_written: 0,
            alsa: Some(alsa),
        })
    }

    /// Frames the device buffer can take now.
    #[cfg(windows)]
    pub fn writable_frames(&self) -> Result<u32, i32> {
        unsafe {
            let padding: unsafe extern "system" fn(*mut std::ffi::c_void, *mut u32) -> i32 =
                wasapi_ffi::slot(self.client, 6);
            let mut p = 0u32;
            let hr = padding(self.client, &mut p);
            if hr < 0 {
                return Err(hr);
            }
            Ok(self.buffer_frames.saturating_sub(p))
        }
    }

    #[cfg(not(windows))]
    pub fn writable_frames(&self) -> Result<u32, i32> {
        self.alsa
            .as_ref()
            .ok_or(0x8000_4001u32 as i32)?
            .writable_frames()
    }

    /// Writes interleaved stereo frames (at most [`Self::writable_frames`]).
    #[cfg(windows)]
    pub fn write_f32(&mut self, stereo: &[f32]) -> Result<(), i32> {
        if stereo.len() % 2 != 0 || stereo.len() / 2 > u32::MAX as usize {
            return Err(0x8007_0057u32 as i32);
        }
        let frames = (stereo.len() / 2) as u32;
        if frames == 0 {
            return Ok(());
        }
        unsafe {
            let get: unsafe extern "system" fn(*mut std::ffi::c_void, u32, *mut *mut f32) -> i32 =
                wasapi_ffi::slot(self.render, 3);
            let rel: unsafe extern "system" fn(*mut std::ffi::c_void, u32, u32) -> i32 =
                wasapi_ffi::slot(self.render, 4);
            let mut data = std::ptr::null_mut();
            let hr = get(self.render, frames, &mut data);
            if hr < 0 {
                return Err(hr);
            }
            std::ptr::copy_nonoverlapping(stereo.as_ptr(), data, frames as usize * 2);
            let hr = rel(self.render, frames, 0);
            if hr < 0 {
                return Err(hr);
            }
        }
        self.frames_written += u64::from(frames);
        Ok(())
    }

    #[cfg(not(windows))]
    pub fn write_f32(&mut self, stereo: &[f32]) -> Result<(), i32> {
        self.alsa
            .as_mut()
            .ok_or(0x8000_4001u32 as i32)?
            .write_f32(stereo)?;
        self.frames_written += (stereo.len() / 2) as u64;
        Ok(())
    }
}

#[cfg(windows)]
impl Drop for WasapiSink {
    fn drop(&mut self) {
        unsafe {
            let stop: unsafe extern "system" fn(*mut std::ffi::c_void) -> i32 =
                wasapi_ffi::slot(self.client, 11);
            stop(self.client);
            wasapi_ffi::release(self.render);
            wasapi_ffi::release(self.client);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn xma_context_allocation_is_all_or_nothing_and_bounded() {
        let mut hal = XapuHal::new();
        let first = hal
            .allocate_xma_contexts(2, 2, 48_000)
            .expect("two contexts");
        assert_eq!(first.len(), 2);
        assert_ne!(first[0], first[1]);
        assert_eq!(hal.contexts.len(), 2);
        // A request past the remaining capacity grants nothing at all.
        let room = XapuHal::MAX_XMA_CONTEXTS - hal.contexts.len();
        assert!(hal.allocate_xma_contexts(room + 1, 2, 48_000).is_none());
        assert!(hal.allocate_xma_contexts(usize::MAX, 2, 48_000).is_none());
        assert_eq!(hal.contexts.len(), 2, "failed request rolled back");
        // A decoder the layer cannot build fails mid-way and rolls back.
        assert!(hal.allocate_xma_contexts(3, 0, 0).is_none());
        assert_eq!(hal.contexts.len(), 2);
        // Filling to capacity succeeds, then single creation is refused.
        assert!(hal.allocate_xma_contexts(room, 2, 48_000).is_some());
        assert!(hal.create_xma_context(2, 48_000).is_none());
        // Released contexts free capacity again.
        hal.contexts.remove(&first[0]);
        assert!(hal.create_xma_context(2, 48_000).is_some());
    }

    use super::*;

    #[test]
    fn xaudio2_mixes_pcm_voice_through_submix_and_dsp() {
        let mut eng = XAudio2Engine::new(48_000);
        let sub = eng.create_submix_voice();
        eng.submixes
            .get_mut(&sub)
            .unwrap()
            .effects
            .push(DspEffect::Gain(0.5));
        let v = eng.create_source_voice(WaveFormat::PcmF32 {
            channels: 1,
            sample_rate: 48_000,
        });
        {
            let voice = eng.sources.get_mut(&v).unwrap();
            voice.submix_target = Some(sub);
            voice.playing = true;
            let samples: Vec<u8> = [0.5f32; 16].iter().flat_map(|f| f.to_le_bytes()).collect();
            voice.submit_buffer(AudioBuffer {
                data: samples,
                end_of_stream: true,
                ..Default::default()
            });
        }
        let out = eng.render_stereo(16);
        assert_eq!(out.len(), 32);
        assert!((out[0] - 0.25).abs() < 1e-3);
        assert_eq!(eng.sources[&v].samples_played, 16);
    }

    #[test]
    fn buffers_raise_callbacks_and_resample_to_the_device_rate() {
        let mut eng = XAudio2Engine::new(48_000);
        // 24 kHz mono source: every source frame lasts two device frames.
        let v = eng.create_source_voice(WaveFormat::Pcm16 {
            channels: 1,
            sample_rate: 24_000,
        });
        let voice = eng.sources.get_mut(&v).unwrap();
        voice.callback = 0x1000;
        voice.playing = true;
        let data: Vec<u8> = (0..8i16).flat_map(|s| (s * 1000).to_le_bytes()).collect();
        voice.submit_buffer(AudioBuffer {
            data: data.clone(),
            context: 7,
            ..Default::default()
        });
        voice.submit_buffer(AudioBuffer {
            data,
            context: 8,
            end_of_stream: true,
            loop_count: 1,
            ..Default::default()
        });
        let (out, events) = eng.render(64);
        // 8 + 8 x 2 (one loop) = 24 source frames -> 48 device frames.
        assert_eq!(eng.sources[&v].samples_played, 24);
        assert!(out[2 * 47].abs() > 0.0 && out[2 * 50] == 0.0);
        let kinds: Vec<VoiceEvent> = events
            .iter()
            .map(|e| e.event)
            .filter(|e| !matches!(e, VoiceEvent::PassStart { .. } | VoiceEvent::PassEnd))
            .collect();
        assert_eq!(
            kinds,
            [
                VoiceEvent::BufferStart(7),
                VoiceEvent::BufferEnd(7),
                VoiceEvent::BufferStart(8),
                VoiceEvent::LoopEnd(8),
                VoiceEvent::BufferEnd(8),
                VoiceEvent::StreamEnd,
            ]
        );
        assert_eq!(eng.sources[&v].buffers_queued(), 0);
    }

    #[test]
    fn audio_resumes_immediately_after_exact_quantum_underrun() {
        let mut engine = XAudio2Engine::new(48_000);
        let id = engine.create_source_voice(WaveFormat::PcmF32 {
            channels: 2,
            sample_rate: 48_000,
        });
        let buffer = |samples: [f32; 2]| AudioBuffer {
            data: samples.into_iter().flat_map(f32::to_le_bytes).collect(),
            ..Default::default()
        };
        let voice = engine.sources.get_mut(&id).unwrap();
        voice.playing = true;
        voice.submit_buffer(buffer([0.25, -0.5]));
        assert_eq!(engine.render_stereo(1), [0.25, -0.5]);
        engine
            .sources
            .get_mut(&id)
            .unwrap()
            .submit_buffer(buffer([-0.75, 0.125]));
        assert_eq!(engine.render_stereo(1), [-0.75, 0.125]);
        assert_eq!(engine.render_stereo(1), [0.0, 0.0]);
        assert_eq!(engine.sources[&id].samples_played, 2);
    }

    #[test]
    fn voice_filters_follow_the_documented_state_variable_and_one_pole_forms() {
        assert!(VoiceFilter::new(0, 1.0, 1.0).unwrap().is_pass_through());
        assert!(VoiceFilter::new(6, 0.5, 1.0).is_none());
        assert!(VoiceFilter::new(0, 1.5, 1.0).is_none());
        assert!(VoiceFilter::new(0, 0.5, 2.0).is_none());
        assert!(VoiceFilter::new(0, f32::NAN, 1.0).is_none());

        // Settled response to a DC step: low pass passes it, high pass and
        // band pass remove it.
        let settle = |kind: u32| {
            let f = VoiceFilter::new(kind, 0.2, 1.0).unwrap();
            let mut st = FilterState::default();
            (0..2000).map(|_| st.step(&f, 1.0)).last().unwrap()
        };
        assert!((settle(0) - 1.0).abs() < 1e-3);
        assert!(settle(1).abs() < 1e-3);
        assert!(settle(2).abs() < 1e-3);
        assert!((settle(3) - 1.0).abs() < 1e-3);
        assert!((settle(4) - 1.0).abs() < 1e-3);
        assert!(settle(5).abs() < 1e-3);
        // A low pass at a low cutoff smooths an impulse instead of passing it.
        let f = VoiceFilter::new(0, 0.05, 1.0).unwrap();
        let mut st = FilterState::default();
        assert!(st.step(&f, 1.0) < 0.1);
    }

    #[test]
    fn source_voice_applies_its_filter_to_source_frames() {
        let mut eng = XAudio2Engine::new(48_000);
        let id = eng.create_source_voice(WaveFormat::PcmF32 {
            channels: 1,
            sample_rate: 48_000,
        });
        let samples: Vec<u8> = (0..64).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        let play = |eng: &mut XAudio2Engine, filtered: bool| {
            let v = eng.sources.get_mut(&id).unwrap();
            v.set_filter(if filtered {
                VoiceFilter::new(2, 0.2, 1.0).unwrap() // high pass removes DC
            } else {
                VoiceFilter::DEFAULT
            });
            v.playing = true;
            v.submit_buffer(AudioBuffer {
                data: samples.clone(),
                ..Default::default()
            });
            eng.render_stereo(32).iter().map(|x| x.abs()).sum::<f32>()
        };
        let dry = play(&mut eng, false);
        let wet = play(&mut eng, true);
        assert!(dry > 20.0, "dry {dry}");
        assert!(
            wet < dry * 0.6,
            "high pass should drain DC: wet {wet} dry {dry}"
        );
    }

    #[test]
    fn submix_and_send_filters_shape_the_routed_signal() {
        let dc = |eng: &mut XAudio2Engine, id: u32| {
            let samples: Vec<u8> = (0..256).flat_map(|_| 1.0f32.to_le_bytes()).collect();
            let v = eng.sources.get_mut(&id).unwrap();
            v.playing = true;
            v.submit_buffer(AudioBuffer {
                data: samples,
                ..Default::default()
            });
            eng.render_stereo(128).iter().map(|x| x.abs()).sum::<f32>()
        };
        let fmt = WaveFormat::PcmF32 {
            channels: 1,
            sample_rate: 48_000,
        };
        let hp = VoiceFilter::new(2, 0.2, 1.0).unwrap();

        // Baseline: source straight to the mastering bus.
        let mut eng = XAudio2Engine::new(48_000);
        let src = eng.create_source_voice(fmt);
        let dry = dc(&mut eng, src);

        // A high pass on the submix bus drains the DC the source sends it.
        let mut eng = XAudio2Engine::new(48_000);
        let sub = eng.create_submix_voice();
        let src = eng.create_source_voice(fmt);
        eng.sources.get_mut(&src).unwrap().submix_target = Some(sub);
        eng.apply_or_queue_op(
            0,
            PendingVoiceOp::SetFilter {
                voice_id: sub,
                filter: hp,
            },
        );
        let via_submix = dc(&mut eng, src);
        assert!(
            via_submix < dry * 0.6,
            "submix filter: {via_submix} vs {dry}"
        );

        // A high pass on the send to the mastering voice does the same.
        let mut eng = XAudio2Engine::new(48_000);
        let src = eng.create_source_voice(fmt);
        let mastering = eng.create_submix_voice();
        eng.mastering = mastering;
        eng.apply_or_queue_op(
            0,
            PendingVoiceOp::SetOutputFilter {
                voice_id: src,
                destination: mastering,
                filter: hp,
            },
        );
        let via_send = dc(&mut eng, src);
        assert!(via_send < dry * 0.6, "send filter: {via_send} vs {dry}");
        // A send filter for another destination leaves this route alone.
        let mut eng = XAudio2Engine::new(48_000);
        let src = eng.create_source_voice(fmt);
        eng.apply_or_queue_op(
            0,
            PendingVoiceOp::SetOutputFilter {
                voice_id: src,
                destination: 99,
                filter: hp,
            },
        );
        assert!((dc(&mut eng, src) - dry).abs() < 1e-3);
    }

    #[test]
    fn xma1_waveformat_maps_to_stream_layout_and_voice_decoder() {
        use strata_formats::xma::{WAVE_FORMAT_XMA1, XMA1_HEADER_BYTES, XMA1_STREAM_BYTES};
        let mut h = vec![0u8; XMA1_HEADER_BYTES + 2 * XMA1_STREAM_BYTES];
        h[0..2].copy_from_slice(&WAVE_FORMAT_XMA1.to_le_bytes());
        h[8..10].copy_from_slice(&2u16.to_le_bytes());
        for (i, ch) in [2u8, 1].into_iter().enumerate() {
            let o = XMA1_HEADER_BYTES + i * XMA1_STREAM_BYTES;
            h[o + 4..o + 8].copy_from_slice(&48_000u32.to_le_bytes());
            h[o + 17] = ch;
        }
        let f = WaveFormat::from_waveformatex(&h).expect("XMA1 plays");
        assert_eq!(
            f,
            WaveFormat::Xma1 {
                channels: 3,
                sample_rate: 48_000,
                streams: 2,
                stereo_mask: 0b01
            }
        );
        assert_eq!((f.channels(), f.sample_rate()), (3, 48_000));
        assert!(SourceVoice::new(1, f).xma.is_some());
        // A truncated header is rejected with its own reason, not "unsupported".
        assert!(WaveFormat::from_waveformatex(&h[..20]).is_none());
        assert!(unsupported_format_reason(&h[..20]).contains("XMA1"));
    }

    #[test]
    fn waveformatex_tags_map_to_formats() {
        let mut w = [0u8; 40];
        w[0..2].copy_from_slice(&0xFFFEu16.to_le_bytes());
        w[2..4].copy_from_slice(&2u16.to_le_bytes());
        w[4..8].copy_from_slice(&44_100u32.to_le_bytes());
        w[14..16].copy_from_slice(&32u16.to_le_bytes());
        w[24..28].copy_from_slice(&3u32.to_le_bytes()); // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        assert_eq!(
            WaveFormat::from_waveformatex(&w),
            Some(WaveFormat::PcmF32 {
                channels: 2,
                sample_rate: 44_100
            })
        );
        w[0..2].copy_from_slice(&0x166u16.to_le_bytes());
        assert!(matches!(
            WaveFormat::from_waveformatex(&w),
            Some(WaveFormat::Xma2 { .. })
        ));
    }

    #[test]
    fn xapu_decodes_xma2_into_context_ring() {
        let mut xapu = XapuHal::new();
        let ctx = xapu.create_xma_context(2, 48_000).unwrap();
        let mut pkt = vec![0u8; strata_formats::xma::PACKET_BYTES];
        pkt[0..4].copy_from_slice(&(1u32 << 26).to_be_bytes());
        pkt[4..6].copy_from_slice(&(256u16 << 1).to_be_bytes());
        let samples = xapu.submit_xma_packets(ctx, &pkt).unwrap();
        assert_eq!(samples, FRAME_SAMPLES * 2);
        assert_eq!(xapu.contexts[&ctx].output_ring.len(), FRAME_SAMPLES * 2);
    }

    #[test]
    fn xdsp_fft_convolution_reverb_impulse_and_trailer_strip() {
        // Unit impulse IR with 0xFFFF_ACE1 trailer sentinel appended.
        let mut ir_bytes = Vec::new();
        for &v in &[1.0f32, 0.0, 0.0, 0.0] {
            ir_bytes.extend_from_slice(&v.to_le_bytes());
        }
        ir_bytes.extend_from_slice(&0xFFFF_ACE1u32.to_le_bytes());
        let mut reverb = XdspConvolutionReverb::from_ir_bytes(&ir_bytes, false);
        let mut io = vec![0.0f32; 4096];
        io[0] = 0.5;
        io[1] = -0.5;
        reverb.process_stereo_interleaved(&mut io);
        assert!(io.iter().all(|v| v.is_finite() && (-4.0..=4.0).contains(v)));
        assert!(io.iter().any(|v| v.abs() > 1e-4));

        // Silence bypass stays zero.
        let mut silence = vec![0.0f32; 128];
        reverb.process_stereo_interleaved(&mut silence);
        assert!(silence.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn layout_blocks_recovers_nyquist_and_strips_reduction_table() {
        let p = 8usize;
        let n = 2 * p;
        // Original taps with alternating Nyquist energy.
        let orig: Vec<f32> = (0..p)
            .map(|i| if i % 2 == 0 { 0.75 } else { -0.25 })
            .collect();
        // Encode two blocks: block 0 = [zeros, orig], block 1 = [orig, zeros], plus a reduction table block.
        let mut ir_blocks = Vec::new();
        for k in 0..2 {
            let mut spec = vec![(0.0f32, 0.0f32); n];
            if k == 0 {
                for j in 0..p {
                    spec[p + j].0 = orig[j];
                }
            } else {
                for j in 0..p {
                    spec[j].0 = orig[j];
                }
            }
            fft_radix2(&mut spec, false);
            for j in 0..p {
                ir_blocks.push(spec[j].0);
                ir_blocks.push(spec[j].1);
            }
        }
        // Append 0xFFFFACE1 reduction table block.
        let mut table = vec![0.0f32; 2 * p];
        table[0] = f32::from_bits(REDUCTION_SIGNATURE);
        ir_blocks.extend_from_slice(&table);

        let analysis = analyse_ir(&ir_blocks, 1, p);
        assert_eq!(analysis.layout, Some(ConvolutionLayout::Blocks));

        let taps = blocks_to_samples(&ir_blocks, 1, p).expect("valid blocks");
        assert!(taps.reduction);
        assert!(taps.mismatch < 1e-4, "mismatch={}", taps.mismatch);
        for (a, b) in taps.samples.iter().take(p).zip(orig.iter()) {
            assert!((a - b).abs() < 1e-4, "got {a}, expected {b}");
        }
    }

    #[test]
    fn dsp_effect_convolution_reverb_wires_convolve_overlap_add_into_render() {
        let mut engine = XAudio2Engine::new(48_000);
        let src = engine.create_source_voice(WaveFormat::PcmF32 {
            channels: 2,
            sample_rate: 48_000,
        });
        let mut impulse = vec![0.0f32; 64 * 2];
        impulse[0] = 0.5;
        impulse[1] = 0.5;
        let bytes: Vec<u8> = impulse.iter().flat_map(|s| s.to_le_bytes()).collect();
        {
            let voice = engine.sources.get_mut(&src).unwrap();
            voice.playing = true;
            voice.submit_buffer(AudioBuffer {
                data: bytes,
                end_of_stream: true,
                ..Default::default()
            });
        }

        // Attach ConvolutionReverb with a 2-sample delay impulse response.
        engine.master_effects = vec![DspEffect::ConvolutionReverb {
            ir: vec![0.0, 0.0, 1.0],
            block_size: 32,
            wet: 1.0,
        }];
        let out = engine.render_stereo(64);
        assert!(out[0].abs() < 1e-4 && out[1].abs() < 1e-4);
        assert!((out[4] - 0.5).abs() < 1e-3, "delayed L={}", out[4]);
        assert!((out[5] - 0.5).abs() < 1e-3, "delayed R={}", out[5]);
    }

    #[test]
    fn xma_ring_refill_publishes_whole_blocks_and_allows_dual_slot_refill() {
        assert!(parse_xma_refill(None));
        assert!(parse_xma_refill(Some("1")));
        assert!(!parse_xma_refill(Some("0")));

        let mut ring = XmaRingRefill::new(4, true);
        assert!(ring.can_refill_slot(0));
        assert!(ring.can_refill_slot(1));

        ring.mark_input_valid(0);
        ring.mark_input_valid(1);
        assert!(!ring.can_refill_slot(0));
        assert!(!ring.can_refill_slot(1));

        // Consuming slot 0 frees it for refill while slot 1 remains valid.
        ring.consume_input(0);
        assert!(ring.can_refill_slot(0));
        assert!(!ring.can_refill_slot(1));
        assert_eq!(ring.active_input(), 1);

        // Push 3 samples (< block size 4): nothing published yet.
        assert_eq!(ring.push_decoded(&[1.0, 2.0, 3.0]), 0);
        assert_eq!(ring.published_len(), 0);
        assert_eq!(ring.pending_len(), 3);

        // Push 3 more samples (total 6): 1 whole block (4) published, 2 remain staged.
        assert_eq!(ring.push_decoded(&[4.0, 5.0, 6.0]), 4);
        assert_eq!(ring.published_len(), 4);
        assert_eq!(ring.pending_len(), 2);

        let mut out = [0.0f32; 4];
        assert_eq!(ring.drain_published(&mut out), 4);
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0]);

        // End-of-stream flushes remaining 2 samples.
        assert_eq!(ring.flush_partial(), 2);
        let mut tail = [0.0f32; 2];
        assert_eq!(ring.drain_published(&mut tail), 2);
        assert_eq!(tail, [5.0, 6.0]);
    }

    #[test]
    fn xaudio2_channel_volumes_multi_send_and_operation_sets() {
        let mut eng = XAudio2Engine::new(48_000);
        eng.master_effects.clear();
        let sub_a = eng.create_submix_voice();
        let sub_b = eng.create_submix_voice();
        eng.submixes.get_mut(&sub_a).unwrap().volume = 0.5;
        eng.submixes.get_mut(&sub_b).unwrap().volume = 0.25;

        let src = eng.create_source_voice(WaveFormat::PcmF32 {
            channels: 2,
            sample_rate: 48_000,
        });
        let samples = [0.8f32, 0.4f32, 0.8f32, 0.4f32];
        let bytes: Vec<u8> = samples.iter().flat_map(|f| f.to_le_bytes()).collect();
        {
            let v = eng.sources.get_mut(&src).unwrap();
            v.playing = true;
            v.submit_buffer(AudioBuffer {
                data: bytes,
                ..Default::default()
            });
        }

        // Queue stereo channel separation (left=1.0, right=0.0) and multi-send under op_set 7.
        eng.apply_or_queue_op(
            7,
            PendingVoiceOp::SetChannelVolumes {
                voice_id: src,
                volumes: vec![1.0, 0.0],
            },
        );
        eng.apply_or_queue_op(
            7,
            PendingVoiceOp::SetSendTargets {
                voice_id: src,
                targets: vec![sub_a, sub_b],
            },
        );
        // Before commit, channel_volumes are still [1.0, 1.0] and send_targets is empty.
        assert_eq!(eng.sources[&src].channel_volumes[1], 1.0);
        assert!(eng.sources[&src].send_targets.is_empty());

        eng.commit_changes(7);
        assert_eq!(eng.sources[&src].channel_volumes[1], 0.0);
        assert_eq!(eng.sources[&src].send_targets, vec![sub_a, sub_b]);

        let out = eng.render_stereo(2);
        // Left channel: 0.8 * (0.5 + 0.25) = 0.6; Right channel muted to 0.0.
        assert!((out[0] - 0.6).abs() < 1e-4, "left={}", out[0]);
        assert!(out[1].abs() < 1e-4, "right={}", out[1]);
    }
}
