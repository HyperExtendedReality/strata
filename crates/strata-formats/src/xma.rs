//! Clean-room XMA2 packet and frame parser.
//!
//! XMA2 packs variable-length compressed audio frames (512 samples per
//! channel) into fixed 2048-byte packets with 32-bit big-endian headers
//! (frame count, first-frame bit offset, metadata, skip count). This module
//! walks packets and extracts frames exactly; the audio inside a frame is
//! produced by an [`XmaFrameDecoder`] (by default [`WmaProFrames`], which uses
//! the `wmaprodec.c`-derived decoder with 9-bit VLC LUT speedup).

use thiserror::Error;

pub const PACKET_BYTES: usize = 2048;
const PACKET_BITS: usize = PACKET_BYTES * 8;
const HEADER_BITS: usize = 32;
pub const FRAME_SAMPLES: usize = 512;
pub const SUBFRAME_SAMPLES: usize = 128;
const LENGTH_BITS: u32 = 15;

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum XmaError {
    #[error("XMA: unsupported channel count {0} (must be 1 to 16)")]
    UnsupportedChannels(u8),
    #[error("XMA: invalid or truncated packet data")]
    InvalidPacket,
    #[error("XMA: invalid frame header")]
    InvalidFrame,
}

/// Decoded 32-bit big-endian XMA2 packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketHeader {
    pub frame_count: u32,
    pub first_frame_bit_offset: u32,
    pub metadata: u32,
    pub skip_packets: u32,
}

/// Parse the header of packet `index` in `data`.
pub fn parse_packet_header(data: &[u8], index: usize) -> Option<PacketHeader> {
    let start = index.checked_mul(PACKET_BYTES)?;
    let hdr = data.get(start..start + 4)?;
    let word = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    Some(PacketHeader {
        frame_count: (word >> 26) & 0x3F,
        first_frame_bit_offset: (word >> 11) & 0x7FFF,
        metadata: (word >> 8) & 0x7,
        skip_packets: word & 0xFF,
    })
}

/// One extracted XMA2 frame's bitstream.
#[derive(Debug, Clone)]
pub struct XmaFrame {
    pub data: Vec<u8>,
    pub bit_len: usize,
    pub start_bit: usize,
    pub next_bit: Option<usize>,
}

struct PacketBitCursor<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl PacketBitCursor<'_> {
    fn next_bit(&mut self) -> Option<u32> {
        if self.bit_pos.is_multiple_of(PACKET_BITS) {
            let prev = self.bit_pos / PACKET_BITS;
            if prev > 0 {
                let skip = parse_packet_header(self.data, prev - 1)?.skip_packets as usize;
                self.bit_pos = (prev + skip) * PACKET_BITS;
            }
            self.bit_pos += HEADER_BITS;
        }
        let byte = *self.data.get(self.bit_pos / 8)?;
        let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
        self.bit_pos += 1;
        Some(u32::from(bit))
    }

    fn read_bits(&mut self, n: u32) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.next_bit()?;
        }
        Some(v)
    }
}

/// Extract the XMA2 frame starting at `start_bit` into a caller-supplied
/// reusable buffer `out`, returning `(bit_len, next_bit)`.
pub fn read_frame_into(
    data: &[u8],
    start_bit: usize,
    out: &mut Vec<u8>,
) -> Option<(usize, Option<usize>)> {
    let mut peek = PacketBitCursor {
        data,
        bit_pos: start_bit,
    };
    let bit_len = peek.read_bits(LENGTH_BITS)? as usize;
    if bit_len <= LENGTH_BITS as usize || bit_len == 0x7FFF {
        return None;
    }
    let mut cursor = PacketBitCursor {
        data,
        bit_pos: start_bit,
    };
    out.clear();
    out.reserve(bit_len.div_ceil(8));
    for _ in 0..(bit_len / 8) {
        out.push(cursor.read_bits(8)? as u8);
    }
    let rem = (bit_len % 8) as u32;
    if rem > 0 {
        out.push((cursor.read_bits(rem)? << (8 - rem)) as u8);
    }
    let end_bit = cursor.bit_pos;
    let next_bit = compute_next_frame_bit(data, start_bit, end_bit);
    Some((bit_len, next_bit))
}

/// Extract the XMA2 frame starting at `start_bit` across one or more packets.
pub fn read_frame(data: &[u8], start_bit: usize) -> Option<XmaFrame> {
    let mut out = Vec::new();
    let (bit_len, next_bit) = read_frame_into(data, start_bit, &mut out)?;
    Some(XmaFrame {
        data: out,
        bit_len,
        start_bit,
        next_bit,
    })
}

fn compute_next_frame_bit(data: &[u8], start_bit: usize, end_bit: usize) -> Option<usize> {
    let pkt_idx = start_bit / PACKET_BITS;
    let hdr = parse_packet_header(data, pkt_idx)?;
    let mut pos = pkt_idx * PACKET_BITS + HEADER_BITS + hdr.first_frame_bit_offset as usize;
    let mut frame_num = 0u32;
    while pos < start_bit {
        let mut c = PacketBitCursor { data, bit_pos: pos };
        let len = c.read_bits(LENGTH_BITS)? as usize;
        if len <= LENGTH_BITS as usize || len == 0x7FFF {
            return None;
        }
        pos += len;
        frame_num += 1;
    }
    let is_last_in_pkt = frame_num + 1 >= hdr.frame_count;
    let mut next = end_bit;
    let ends_in_empty_pkt = end_bit / PACKET_BITS != pkt_idx
        && !end_bit.is_multiple_of(PACKET_BITS)
        && parse_packet_header(data, end_bit / PACKET_BITS)?.frame_count == 0;
    if end_bit.is_multiple_of(PACKET_BITS)
        || (is_last_in_pkt && end_bit / PACKET_BITS == pkt_idx)
        || ends_in_empty_pkt
    {
        let last_pkt = (end_bit - 1) / PACKET_BITS;
        let mut next_pkt =
            last_pkt + 1 + parse_packet_header(data, last_pkt)?.skip_packets as usize;
        let mut next_hdr = parse_packet_header(data, next_pkt)?;
        while next_hdr.frame_count == 0 {
            next_pkt += 1 + next_hdr.skip_packets as usize;
            next_hdr = parse_packet_header(data, next_pkt)?;
        }
        next = next_pkt * PACKET_BITS + HEADER_BITS + next_hdr.first_frame_bit_offset as usize;
    }
    (next / 8 < data.len()).then_some(next)
}

/// Decodes the coded audio of one XMA2 frame (the WMA Pro–family bitstream
/// after its 15-bit length) into `FRAME_SAMPLES * channels` interleaved
/// samples. Implementations hold their own state across frames (overlap,
/// stream parameters).
pub trait XmaFrameDecoder: std::fmt::Debug + Send {
    fn decode(
        &mut self,
        frame: &XmaFrame,
        channels: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), XmaError>;
    fn reset(&mut self);
}

/// Clean-room XMA2 (WMA Pro–family) frame decoder with subframe partitioning,
/// Golomb-Rice / run-level spectral decoding, mid-side stereo reconstruction,
/// inverse MDCT, and sine-window overlap-add.
#[derive(Debug)]
pub struct Xma2FrameDecoder {
    overlap: [[f32; FRAME_SAMPLES]; 2],
    pub frames_decoded: u64,
}

impl Default for Xma2FrameDecoder {
    fn default() -> Self {
        Self {
            overlap: [[0.0; FRAME_SAMPLES]; 2],
            frames_decoded: 0,
        }
    }
}

struct FrameBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    bit_len: usize,
}

impl<'a> FrameBitReader<'a> {
    fn new(data: &'a [u8], start_bit: usize, bit_len: usize) -> Self {
        Self {
            data,
            bit_pos: start_bit,
            bit_len: bit_len.min(data.len() * 8),
        }
    }

    fn remaining(&self) -> usize {
        self.bit_len.saturating_sub(self.bit_pos)
    }

    fn read_bits(&mut self, n: usize) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if n > 32 || self.remaining() < n {
            return None;
        }
        let byte_idx = self.bit_pos / 8;
        let bit_off = self.bit_pos % 8;
        // Fast path: 1..=24 bits within a 4-byte BE window.
        if n <= 24 && byte_idx + 4 <= self.data.len() {
            let word = u32::from_be_bytes([
                self.data[byte_idx],
                self.data[byte_idx + 1],
                self.data[byte_idx + 2],
                self.data[byte_idx + 3],
            ]);
            self.bit_pos += n;
            return Some((word << bit_off) >> (32 - n));
        }
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.data[self.bit_pos / 8];
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            v = (v << 1) | u32::from(bit);
            self.bit_pos += 1;
        }
        Some(v)
    }

    fn read_unary(&mut self, max_ones: usize) -> usize {
        let mut count = 0;
        while count < max_ones && self.remaining() > 0 {
            if self.read_bits(1) == Some(1) {
                count += 1;
            } else {
                break;
            }
        }
        count
    }
}

/// Sine analysis/synthesis window for MDCT/IMDCT of half-length `n`.
fn sine_window(i: usize, n: usize) -> f32 {
    let denom = (2 * n) as f32;
    ((std::f32::consts::PI * (i as f32 + 0.5)) / denom).sin()
}

/// Direct O(N^2) inverse MDCT reference (used as fallback for non-power-of-two
/// sizes and for differential verification of the O(N log N) FFT IMDCT).
fn imdct_windowed_naive(spec: &[f32], out: &mut [f32]) {
    let n = spec.len();
    let two_n = 2 * n;
    let n_half = n as f32 * 0.5;
    let scale = 2.0 / (n as f32);
    let pi_over_n = std::f32::consts::PI / (n as f32);

    if spec.iter().all(|&x| x == 0.0) {
        out[..two_n].fill(0.0);
        return;
    }

    for i in 0..two_n {
        let mut sum = 0.0f32;
        let phase_base = pi_over_n * (i as f32 + 0.5 + n_half);
        for (k, &c) in spec.iter().enumerate() {
            if c != 0.0 {
                sum += c * (phase_base * (k as f32 + 0.5)).cos();
            }
        }
        out[i] = sum * scale * sine_window(i, n);
    }
}

/// In-place iterative radix-2 Cooley-Tukey complex FFT (forward: exp(-2*pi*i*k*m/M)).
fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let m = re.len();
    debug_assert!(m.is_power_of_two() && im.len() == m);
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..m {
        let mut bit = m >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= m {
        let half = len >> 1;
        let angle = -2.0 * std::f64::consts::PI / (len as f64);
        let (w_sin, w_cos) = angle.sin_cos();
        for start in (0..m).step_by(len) {
            let mut wr = 1.0f64;
            let mut wi = 0.0f64;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * wr - im[start + k + half] * wi;
                let v_im = re[start + k + half] * wi + im[start + k + half] * wr;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
        }
        len <<= 1;
    }
}

/// Inverse MDCT from `n` spectral coefficients into `2 * n` windowed time samples.
/// Uses an O(N log N) `N/2`-point complex FFT for power-of-two `n >= 4`, falling
/// back to `imdct_windowed_naive` for any non-power-of-two size.
fn imdct_windowed(spec: &[f32], out: &mut [f32]) {
    let n = spec.len();
    let two_n = 2 * n;

    // Fast-path for silent subframes.
    if spec.iter().all(|&x| x == 0.0) {
        out[..two_n].fill(0.0);
        return;
    }

    if n < 4 || !n.is_power_of_two() {
        imdct_windowed_naive(spec, out);
        return;
    }

    // Standard N/2-point FFT-based IMDCT:
    // Pre-rotate pairs (X[2k], X[N-1-2k]) by exp(-i * 2*pi*(k + 1/8)/N),
    // run M = N/2 complex FFT, post-rotate by exp(-i * 2*pi*(m + 1/8)/N),
    // and unpack with odd/even symmetry + sine window.
    let m = n / 2;
    let n_f = n as f64;
    let mut re = vec![0.0f64; m];
    let mut im = vec![0.0f64; m];
    for k in 0..m {
        let xr = f64::from(spec[2 * k]);
        let xi = f64::from(spec[n - 1 - 2 * k]);
        let ang = -std::f64::consts::PI * (k as f64 + 0.125) / n_f;
        let (s, c) = ang.sin_cos();
        re[k] = xr * c - xi * s;
        im[k] = xr * s + xi * c;
    }
    fft_radix2(&mut re, &mut im);

    let scale = 2.0 / n_f;
    let mut z_re = vec![0.0f64; m];
    let mut z_im = vec![0.0f64; m];
    for k in 0..m {
        let ang = -std::f64::consts::PI * (k as f64 + 0.125) / n_f;
        let (s, c) = ang.sin_cos();
        z_re[k] = (re[k] * c - im[k] * s) * scale;
        z_im[k] = (re[k] * s + im[k] * c) * scale;
    }

    // Recover DCT-IV u[0..N] from z[0..N/2]:
    //   u[2m] = z_re[m],  u[N - 1 - 2m] = -z_im[m].
    // Then y[i] = u[i + N/2] with u[N + j] = -u[N - 1 - j] and u[2N + j] = -u[j].
    let mut u = vec![0.0f64; n];
    for k in 0..m {
        u[2 * k] = z_re[k];
        u[n - 1 - 2 * k] = -z_im[k];
    }
    for i in 0..m {
        out[i] = u[i + m] as f32 * sine_window(i, n);
    }
    for i in 0..n {
        let idx = m + i;
        out[idx] = (-u[n - 1 - i]) as f32 * sine_window(idx, n);
    }
    for i in 0..m {
        let idx = m + n + i;
        out[idx] = (-u[i]) as f32 * sine_window(idx, n);
    }
}

impl XmaFrameDecoder for Xma2FrameDecoder {
    fn decode(
        &mut self,
        frame: &XmaFrame,
        channels: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), XmaError> {
        let ch_count = channels.clamp(1, 2);
        let mut br = FrameBitReader::new(&frame.data, LENGTH_BITS as usize, frame.bit_len);

        // If payload after the 15-bit length header is all zeros, flush overlap into silence.
        let payload_zero = frame
            .data
            .get(2..)
            .is_none_or(|p| p.iter().all(|&b| b == 0));
        if payload_zero || br.remaining() < 8 {
            let start = out.len();
            out.resize(start + FRAME_SAMPLES * ch_count, 0.0);
            for i in 0..FRAME_SAMPLES {
                for ch in 0..ch_count {
                    out[start + i * ch_count + ch] = self.overlap[ch][i];
                    self.overlap[ch][i] = 0.0;
                }
            }
            self.frames_decoded += 1;
            return Ok(());
        }

        // Parse XMA2 / WMA Pro–family frame control bits.
        let _frame_flags = br.read_bits(4).unwrap_or(0);
        let num_subframes_log2 = (br.read_bits(2).unwrap_or(0) as usize).min(2);
        let num_subframes = 1usize << num_subframes_log2; // 1, 2, or 4 subframes
        let sub_len = FRAME_SAMPLES / num_subframes; // 512, 256, or 128 samples

        let mut ch_pcm = [[0.0f32; FRAME_SAMPLES]; 2];
        let mut imdct_buf = [0.0f32; FRAME_SAMPLES * 2];

        for sf in 0..num_subframes {
            let ms_stereo = ch_count == 2 && br.read_bits(1).unwrap_or(0) != 0;
            let quant_raw = br.read_bits(7).unwrap_or(0) as i32;
            let quant_scale = 10.0f32
                .powf((quant_raw - 90) as f32 * 0.05)
                .clamp(1e-5, 4.0);

            let mut spec = [[0.0f32; FRAME_SAMPLES]; 2];
            for ch in 0..ch_count {
                let active = br.read_bits(1).unwrap_or(1) != 0;
                if !active {
                    continue;
                }
                // Decode sparse run-level spectral coefficients for this subframe.
                let mut bin = 0usize;
                while bin < sub_len && br.remaining() >= 4 {
                    let run = br.read_unary(16);
                    bin += run;
                    if bin >= sub_len || br.remaining() < 3 {
                        break;
                    }
                    let sign = if br.read_bits(1).unwrap_or(0) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    let mag_prefix = br.read_unary(8) as u32;
                    let mag_rem = br.read_bits(2).unwrap_or(0);
                    let level = (mag_prefix << 2) | mag_rem;
                    if level > 0 {
                        let deq = sign * (level as f32).powf(4.0 / 3.0) * quant_scale;
                        spec[ch][bin] = deq.clamp(-2.0, 2.0);
                    }
                    bin += 1;
                }
            }

            if ms_stereo {
                for k in 0..sub_len {
                    let m = spec[0][k];
                    let s = spec[1][k];
                    spec[0][k] = (m + s) * 0.707_106_77;
                    spec[1][k] = (m - s) * 0.707_106_77;
                }
            }

            let base = sf * sub_len;
            for ch in 0..ch_count {
                imdct_windowed(&spec[ch][..sub_len], &mut imdct_buf[..sub_len * 2]);
                for i in 0..sub_len {
                    let s = (imdct_buf[i] + self.overlap[ch][i]).clamp(-1.0, 1.0);
                    ch_pcm[ch][base + i] = s;
                    self.overlap[ch][i] = imdct_buf[sub_len + i];
                }
            }
        }

        let start = out.len();
        out.resize(start + FRAME_SAMPLES * ch_count, 0.0);
        for i in 0..FRAME_SAMPLES {
            for ch in 0..ch_count {
                out[start + i * ch_count + ch] = ch_pcm[ch][i];
            }
        }
        self.frames_decoded += 1;
        Ok(())
    }

    fn reset(&mut self) {
        self.overlap = [[0.0; FRAME_SAMPLES]; 2];
    }
}

/// The WMA Pro frame decoder ([`crate::wmapro`], ported from FFmpeg's XMA
/// decoder): the default for [`XmaDecoder::new`].
#[derive(Debug)]
pub struct WmaProFrames {
    dec: Option<crate::wmapro::WmaProDecoder>,
    sample_rate: u32,
    pub frames_failed: u64,
}

impl WmaProFrames {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            dec: None,
            sample_rate,
            frames_failed: 0,
        }
    }
}

impl XmaFrameDecoder for WmaProFrames {
    fn decode(
        &mut self,
        frame: &XmaFrame,
        channels: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), XmaError> {
        if self.dec.as_ref().is_none_or(|d| d.channels() != channels) {
            self.dec = crate::wmapro::WmaProDecoder::new(channels, self.sample_rate);
        }
        let Some(d) = self.dec.as_mut() else {
            return Err(XmaError::UnsupportedChannels(channels as u8));
        };
        // A frame that fails to decode plays as silence (and resets the
        // overlap), like FFmpeg's packet-loss handling.
        if d.decode_frame(&frame.data, frame.bit_len, out).is_err() {
            self.frames_failed += 1;
        }
        Ok(())
    }

    fn reset(&mut self) {
        if let Some(d) = self.dec.as_mut() {
            d.reset();
        }
    }
}

/// Optional silent frame decoder (useful for deterministic timing tests).
#[derive(Debug, Default)]
pub struct SilentFrames {
    pub frames_silenced: u64,
}

impl XmaFrameDecoder for SilentFrames {
    fn decode(
        &mut self,
        _frame: &XmaFrame,
        channels: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), XmaError> {
        self.frames_silenced += 1;
        out.resize(out.len() + FRAME_SAMPLES * channels, 0.0);
        Ok(())
    }

    fn reset(&mut self) {}
}

/// XMA2 diagnostic and stream controls parsed from `STRATA_XMA_DUMP`,
/// `STRATA_XMA_REFERENCE`, and `STRATA_XMA_STREAMS`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct XmaDiagConfig {
    /// Optional directory to dump raw XMA2 packets (`STRATA_XMA_DUMP`).
    pub dump_dir: Option<std::path::PathBuf>,
    /// Use the reference [`Xma2FrameDecoder`] instead of [`WmaProFrames`] (`STRATA_XMA_REFERENCE`).
    pub use_reference_decoder: bool,
    /// Optional allowed stream indices for multi-stream XMA2 (`STRATA_XMA_STREAMS`).
    pub allowed_streams: Option<Vec<usize>>,
}

impl XmaDiagConfig {
    pub fn parse(dump: Option<&str>, reference: Option<&str>, streams: Option<&str>) -> Self {
        let dump_dir = dump.and_then(|raw| {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || matches!(
                    trimmed.to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no"
                )
            {
                None
            } else if trimmed == "1" {
                Some(std::path::PathBuf::from("xma_dump"))
            } else {
                Some(std::path::PathBuf::from(trimmed))
            }
        });
        let use_reference_decoder = matches!(
            reference.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("1" | "true" | "on" | "yes")
        );
        let allowed_streams = streams.and_then(|raw| {
            let parsed: Vec<usize> = raw
                .split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .collect();
            (!parsed.is_empty()).then_some(parsed)
        });
        Self {
            dump_dir,
            use_reference_decoder,
            allowed_streams,
        }
    }

    pub fn from_env() -> Self {
        Self::parse(
            crate::envx::var("STRATA_XMA_DUMP").ok().as_deref(),
            crate::envx::var("STRATA_XMA_REFERENCE").ok().as_deref(),
            crate::envx::var("STRATA_XMA_STREAMS").ok().as_deref(),
        )
    }

    pub fn is_stream_enabled(&self, stream_idx: usize) -> bool {
        self.allowed_streams
            .as_ref()
            .is_none_or(|allowed| allowed.contains(&stream_idx))
    }
}

/// XMA2 stream decoder: packet and frame parsing, with the audio of each
/// frame produced by an [`XmaFrameDecoder`].
#[derive(Debug)]
pub struct XmaDecoder {
    channels: usize,
    sample_rate: u32,
    frames: Box<dyn XmaFrameDecoder>,
    /// More than 2 channels: one 1/2-channel decoder per interleaved stream.
    multi: Option<MultiStream>,
    /// Channels per stream of a multi-stream source (empty otherwise), kept so
    /// a clone rebuilds the same layout (XMA1 layouts are arbitrary).
    layout: Vec<usize>,
    diag: XmaDiagConfig,
}

/// Most channels an XMA source carries (8 streams of 2).
pub const MAX_CHANNELS: usize = 16;

/// Channels per XMA stream for `channels` in total: 2 + 2 + ... + (1 or 2),
/// the layout XMA2WAVEFORMATEX sources use.
pub fn stream_layout(channels: usize) -> Vec<usize> {
    let mut v = vec![2; channels / 2];
    if channels % 2 == 1 {
        v.push(1);
    }
    v
}

/// Which stream owns each packet, from the packets' skip counts (FFmpeg's
/// `xma_decode_packet` rule): a stream keeps the next packet while its last
/// packet's skip count is 0; otherwise the stream with the smallest pending
/// skip takes it, and every stream's pending skip drops by one per packet.
#[derive(Debug, Clone)]
pub struct PacketScheduler {
    skip: Vec<u32>,
    current: usize,
}

impl PacketScheduler {
    pub fn new(streams: usize) -> Self {
        Self {
            skip: vec![0; streams.max(1)],
            current: 0,
        }
    }

    /// The owner of the next packet, given that packet's header.
    pub fn assign(&mut self, header: &PacketHeader) -> usize {
        let owner = self.current;
        self.skip[owner] = header.skip_packets;
        if self.skip[owner] != 0 {
            let mut best = 0;
            for (i, &k) in self.skip.iter().enumerate() {
                if k < self.skip[best] {
                    best = i;
                }
            }
            self.current = best;
        }
        for k in &mut self.skip {
            *k = k.saturating_sub(1);
        }
        owner
    }
}

#[derive(Debug)]
struct MultiStream {
    streams: Vec<XmaDecoder>,
    scheduler: PacketScheduler,
    /// Decoded samples not yet interleaved, per stream.
    pending: Vec<std::collections::VecDeque<f32>>,
}

impl Clone for XmaDecoder {
    fn clone(&self) -> Self {
        // A fresh decoder state of the same configuration.
        if self.layout.is_empty() {
            Self::new_with_diag(self.channels as u8, self.sample_rate, self.diag.clone())
        } else {
            Self::with_streams(&self.layout, self.sample_rate, self.diag.clone())
        }
        .expect("valid configuration")
    }
}

impl XmaDecoder {
    /// A decoder for `channels` (1 to 16; more than 2 are interleaved
    /// streams laid out by [`stream_layout`]).
    pub fn new(channels: u8, sample_rate: u32) -> Result<Self, XmaError> {
        Self::new_with_diag(channels, sample_rate, XmaDiagConfig::from_env())
    }

    /// A decoder configured with explicit [`XmaDiagConfig`] diagnostics/stream controls.
    pub fn new_with_diag(
        channels: u8,
        sample_rate: u32,
        diag: XmaDiagConfig,
    ) -> Result<Self, XmaError> {
        if (3..=MAX_CHANNELS as u8).contains(&channels) {
            return Self::with_streams(&stream_layout(channels as usize), sample_rate, diag);
        }
        let frame_decoder: Box<dyn XmaFrameDecoder> = if diag.use_reference_decoder {
            Box::new(Xma2FrameDecoder::default())
        } else {
            Box::new(WmaProFrames::new(sample_rate))
        };
        let mut dec = Self::with_frame_decoder(channels, sample_rate, frame_decoder)?;
        dec.diag = diag;
        Ok(dec)
    }

    /// A decoder for an explicit stream layout: one entry per stream, each 1 or
    /// 2 channels, interleaved in stream order. XMA2 sources use
    /// [`stream_layout`]; XMA1 headers list their streams, so any mix of mono
    /// and stereo streams is valid.
    pub fn with_streams(
        layout: &[usize],
        sample_rate: u32,
        diag: XmaDiagConfig,
    ) -> Result<Self, XmaError> {
        let total: usize = layout.iter().sum();
        if layout.is_empty() || total > MAX_CHANNELS {
            return Err(XmaError::UnsupportedChannels(total.min(255) as u8));
        }
        if let [only] = layout {
            return Self::new_with_diag(*only as u8, sample_rate, diag);
        }
        let mut child_diag = diag.clone();
        child_diag.dump_dir = None;
        let streams = layout
            .iter()
            .map(|&c| {
                if !(1..=2).contains(&c) {
                    return Err(XmaError::UnsupportedChannels(c.min(255) as u8));
                }
                Self::new_with_diag(c as u8, sample_rate, child_diag.clone())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let n = streams.len();
        Ok(Self {
            channels: total,
            sample_rate,
            frames: Box::<SilentFrames>::default(),
            multi: Some(MultiStream {
                streams,
                scheduler: PacketScheduler::new(n),
                pending: vec![std::collections::VecDeque::new(); n],
            }),
            layout: layout.to_vec(),
            diag,
        })
    }

    /// A decoder whose frames `frames` decodes.
    pub fn with_frame_decoder(
        channels: u8,
        sample_rate: u32,
        frames: Box<dyn XmaFrameDecoder>,
    ) -> Result<Self, XmaError> {
        if !matches!(channels, 1 | 2) {
            return Err(XmaError::UnsupportedChannels(channels));
        }
        Ok(Self {
            channels: channels as usize,
            sample_rate,
            frames,
            multi: None,
            layout: Vec::new(),
            diag: XmaDiagConfig::default(),
        })
    }

    pub fn diag_config(&self) -> &XmaDiagConfig {
        &self.diag
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn reset(&mut self) {
        if let Some(m) = &mut self.multi {
            for s in &mut m.streams {
                s.reset();
            }
            m.scheduler = PacketScheduler::new(m.streams.len());
            m.pending.iter_mut().for_each(|p| p.clear());
        }
        self.frames.reset();
    }

    /// Multi-stream sources: packets go to their owning stream, each stream
    /// decodes its own packet sequence, and the channels are interleaved in
    /// stream order (stream 0's channels first).
    fn decode_multi(&mut self, data: &[u8]) -> Result<Vec<f32>, XmaError> {
        let total = self.channels;
        let m = self.multi.as_mut().expect("multi-stream");
        let mut per_stream: Vec<Vec<u8>> = vec![Vec::new(); m.streams.len()];
        for pkt in 0..data.len() / PACKET_BYTES {
            let hdr = parse_packet_header(data, pkt).ok_or(XmaError::InvalidPacket)?;
            let owner = m.scheduler.assign(&hdr);
            per_stream[owner]
                .extend_from_slice(&data[pkt * PACKET_BYTES..(pkt + 1) * PACKET_BYTES]);
        }
        for (i, packets) in per_stream.iter().enumerate() {
            if packets.len() >= PACKET_BYTES {
                let pcm = m.streams[i].decode_packets(packets)?;
                if self.diag.is_stream_enabled(i) {
                    m.pending[i].extend(pcm);
                } else {
                    m.pending[i].extend(std::iter::repeat_n(0.0f32, pcm.len()));
                }
            }
        }
        // Interleave the whole sample frames every stream has.
        let frames = m
            .streams
            .iter()
            .zip(&m.pending)
            .map(|(s, p)| p.len() / s.channels())
            .min()
            .unwrap_or(0);
        let mut out = Vec::with_capacity(frames * total);
        for _ in 0..frames {
            for (s, p) in m.streams.iter().zip(&mut m.pending) {
                for _ in 0..s.channels() {
                    out.push(p.pop_front().unwrap_or(0.0));
                }
            }
        }
        Ok(out)
    }

    /// Decode one extracted [`XmaFrame`] into `FRAME_SAMPLES * channels` interleaved `f32` samples.
    pub fn decode_frame(
        &mut self,
        frame: &XmaFrame,
        out_pcm: &mut Vec<f32>,
    ) -> Result<(), XmaError> {
        if frame.bit_len <= LENGTH_BITS as usize || frame.data.len() < 2 {
            return Err(XmaError::InvalidFrame);
        }
        self.frames.decode(frame, self.channels, out_pcm)
    }

    /// Decode all frames in a buffer of whole 2048-byte XMA2 packets.
    pub fn decode_packets(&mut self, data: &[u8]) -> Result<Vec<f32>, XmaError> {
        if data.len() < PACKET_BYTES {
            return Err(XmaError::InvalidPacket);
        }
        if let Some(dir) = &self.diag.dump_dir {
            let _ = std::fs::create_dir_all(dir);
            let path = dir.join(format!(
                "xma_{}ch_{}hz.bin",
                self.channels, self.sample_rate
            ));
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = std::io::Write::write_all(&mut file, data);
            }
        }
        if self.multi.is_some() {
            return self.decode_multi(data);
        }
        let mut pkt = 0usize;
        let mut start_bit = None;
        while let Some(hdr) = parse_packet_header(data, pkt) {
            if hdr.frame_count > 0 {
                start_bit =
                    Some(pkt * PACKET_BITS + HEADER_BITS + hdr.first_frame_bit_offset as usize);
                break;
            }
            pkt += 1 + hdr.skip_packets as usize;
        }
        let mut pcm = Vec::new();
        let mut cur = start_bit;
        while let Some(bit) = cur {
            let Some(frame) = read_frame(data, bit) else {
                break;
            };
            self.decode_frame(&frame, &mut pcm)?;
            cur = frame.next_bit;
        }
        Ok(pcm)
    }
}

/// `WAVE_FORMAT_XMA` (XMA1 `XMAWAVEFORMAT`).
pub const WAVE_FORMAT_XMA1: u16 = 0x0165;
/// `WAVE_FORMAT_XMA2`.
pub const WAVE_FORMAT_XMA2: u16 = 0x0166;
/// Size of the fixed `XMAWAVEFORMAT` prefix before its stream array.
pub const XMA1_HEADER_BYTES: usize = 12;
/// Size of one `XMASTREAMFORMAT` entry.
pub const XMA1_STREAM_BYTES: usize = 20;

/// Errors from container-level XMA format parsing.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum XmaFormatError {
    #[error("XMA format: {0} bytes is too short")]
    Truncated(usize),
    #[error("XMA format: tag {0:#06x} is not XMA1 (0x0165)")]
    WrongTag(u16),
    #[error("XMA format: stream count {0} is out of range")]
    StreamCount(u16),
    #[error(
        "XMA format: stream {stream} has {channels} channels (XMA1 streams are mono or stereo)"
    )]
    StreamChannels { stream: usize, channels: u8 },
    #[error("XMA format: stream {0} has a zero sample rate")]
    SampleRate(usize),
    #[error("XMA format: streams with different sample rates are not supported")]
    MixedSampleRates,
    #[error("XMA format: {0} total channels exceed the decoder limit")]
    TotalChannels(usize),
}

/// One `XMASTREAMFORMAT` entry of an XMA1 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xma1Stream {
    pub pseudo_bytes_per_sec: u32,
    pub sample_rate: u32,
    pub loop_start: u32,
    pub loop_end: u32,
    pub subframe_data: u8,
    pub channels: u8,
    pub channel_mask: u16,
}

/// A parsed XMA1 `XMAWAVEFORMAT`.
///
/// Field layout (all little-endian): `FormatTag`, `BitsPerSample`,
/// `EncodeOptions`, `LargestSkip`, `NumStreams` (u16 each), `LoopCount`,
/// `Version` (u8 each), then `NumStreams` 20-byte stream entries. This matches
/// the public `xma2defs.h` declaration and FFmpeg's independent RIFF reader
/// (stream sample rate at entry offset 4, channels at 17). Unlike XMA2, there
/// is no total channel count: it is the sum over streams.
///
/// XMA1 and XMA2 packets share one packet and frame layout (FFmpeg decodes
/// both with the same code), so [`Self::decoder`] reuses the XMA2 frame
/// decoder with the header's stream layout. Strata has no independently
/// validated XMA1 sample corpus: tests cover layout, packet ownership and
/// decoder plumbing, not bit-exact output against console hardware.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Xma1Format {
    pub bits_per_sample: u16,
    pub encode_options: u16,
    pub largest_skip: u16,
    pub loop_count: u8,
    pub version: u8,
    pub streams: Vec<Xma1Stream>,
}

impl Xma1Format {
    /// Sum of channels over all streams.
    pub fn total_channels(&self) -> usize {
        self.streams.iter().map(|s| usize::from(s.channels)).sum()
    }

    /// The common sample rate (validated to be equal across streams).
    pub fn sample_rate(&self) -> u32 {
        self.streams[0].sample_rate
    }

    /// A decoder for this header's stream layout.
    pub fn decoder(&self) -> Result<XmaDecoder, XmaError> {
        XmaDecoder::with_streams(
            &self.stream_channels(),
            self.sample_rate(),
            XmaDiagConfig::from_env(),
        )
    }

    /// Channel count of each stream, in stream order, for multi-stream decoding.
    pub fn stream_channels(&self) -> Vec<usize> {
        self.streams
            .iter()
            .map(|s| usize::from(s.channels))
            .collect()
    }
}

/// Parses an XMA1 `XMAWAVEFORMAT`. Never reads past `bytes`, rejects
/// impossible stream counts before allocating, and requires every stream to be
/// mono or stereo with one shared non-zero sample rate (the multi-stream
/// decoder interleaves streams frame by frame, so differing rates cannot be
/// mixed). Trailing bytes after the declared streams are ignored, as RIFF
/// `fmt ` chunks may be padded.
pub fn parse_xma1_waveformat(bytes: &[u8]) -> Result<Xma1Format, XmaFormatError> {
    let u16_at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]);
    let u32_at =
        |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    if bytes.len() < XMA1_HEADER_BYTES {
        return Err(XmaFormatError::Truncated(bytes.len()));
    }
    let tag = u16_at(0);
    if tag != WAVE_FORMAT_XMA1 {
        return Err(XmaFormatError::WrongTag(tag));
    }
    let num_streams = u16_at(8);
    // Each stream carries at least one channel.
    if num_streams == 0 || usize::from(num_streams) > MAX_CHANNELS {
        return Err(XmaFormatError::StreamCount(num_streams));
    }
    let needed = XMA1_HEADER_BYTES + usize::from(num_streams) * XMA1_STREAM_BYTES;
    if bytes.len() < needed {
        return Err(XmaFormatError::Truncated(bytes.len()));
    }
    let mut streams = Vec::with_capacity(usize::from(num_streams));
    for i in 0..usize::from(num_streams) {
        let o = XMA1_HEADER_BYTES + i * XMA1_STREAM_BYTES;
        let stream = Xma1Stream {
            pseudo_bytes_per_sec: u32_at(o),
            sample_rate: u32_at(o + 4),
            loop_start: u32_at(o + 8),
            loop_end: u32_at(o + 12),
            subframe_data: bytes[o + 16],
            channels: bytes[o + 17],
            channel_mask: u16_at(o + 18),
        };
        if !(1..=2).contains(&stream.channels) {
            return Err(XmaFormatError::StreamChannels {
                stream: i,
                channels: stream.channels,
            });
        }
        if stream.sample_rate == 0 {
            return Err(XmaFormatError::SampleRate(i));
        }
        if streams
            .first()
            .is_some_and(|first: &Xma1Stream| first.sample_rate != stream.sample_rate)
        {
            return Err(XmaFormatError::MixedSampleRates);
        }
        streams.push(stream);
    }
    let format = Xma1Format {
        bits_per_sample: u16_at(2),
        encode_options: u16_at(4),
        largest_skip: u16_at(6),
        loop_count: bytes[10],
        version: bytes[11],
        streams,
    };
    if format.total_channels() > MAX_CHANNELS {
        return Err(XmaFormatError::TotalChannels(format.total_channels()));
    }
    Ok(format)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xma1_header_builds_a_decoder_with_its_own_stream_layout() {
        let mut h = vec![0u8; XMA1_HEADER_BYTES + 2 * XMA1_STREAM_BYTES];
        h[0..2].copy_from_slice(&WAVE_FORMAT_XMA1.to_le_bytes());
        h[8..10].copy_from_slice(&2u16.to_le_bytes());
        // Stereo then mono: not a layout `stream_layout(3)` would produce.
        for (i, ch) in [2u8, 1].into_iter().enumerate() {
            let o = XMA1_HEADER_BYTES + i * XMA1_STREAM_BYTES;
            h[o + 4..o + 8].copy_from_slice(&32_000u32.to_le_bytes());
            h[o + 17] = ch;
        }
        let fmt = parse_xma1_waveformat(&h).unwrap();
        let mut d = fmt.decoder().unwrap();
        assert_eq!((d.channels(), d.sample_rate()), (3, 32_000));
        assert_eq!(d.clone().channels(), 3);
        // Two single-frame packets, each skipping the other: one per stream.
        let mut data = vec![0u8; 2 * PACKET_BYTES];
        for p in 0..2 {
            let hdr: u32 = (1 << 26) | 1;
            data[p * PACKET_BYTES..p * PACKET_BYTES + 4].copy_from_slice(&hdr.to_be_bytes());
            data[p * PACKET_BYTES + 4..p * PACKET_BYTES + 6]
                .copy_from_slice(&(256u16 << 1).to_be_bytes());
        }
        let pcm = d.decode_packets(&data).unwrap();
        assert_eq!(pcm.len(), FRAME_SAMPLES * 3);
        assert!(XmaDecoder::with_streams(&[2, 3], 48_000, XmaDiagConfig::default()).is_err());
        assert!(XmaDecoder::with_streams(&[], 48_000, XmaDiagConfig::default()).is_err());
    }

    #[test]
    fn multi_stream_layout_and_packet_ownership() {
        assert_eq!(stream_layout(6), [2, 2, 2]);
        assert_eq!(stream_layout(5), [2, 2, 1]);
        let h = |skip| PacketHeader {
            frame_count: 1,
            first_frame_bit_offset: 0,
            metadata: 0,
            skip_packets: skip,
        };
        // Three streams that each skip the other two's packets: round robin.
        let mut s = PacketScheduler::new(3);
        let owners: Vec<usize> = (0..6).map(|_| s.assign(&h(2))).collect();
        assert_eq!(owners, [0, 1, 2, 0, 1, 2]);
        // A stream with skip 0 keeps consecutive packets.
        let mut s = PacketScheduler::new(2);
        assert_eq!(
            [s.assign(&h(0)), s.assign(&h(1)), s.assign(&h(1))],
            [0, 0, 1]
        );

        // A 6-channel decoder interleaves three 2-channel streams.
        let mut d = XmaDecoder::new(6, 48_000).unwrap();
        assert_eq!(d.channels(), 6);
        let mut data = vec![0u8; 3 * PACKET_BYTES];
        for p in 0..3 {
            let hdr: u32 = (1 << 26) | 2; // one frame, skip 2 packets
            data[p * PACKET_BYTES..p * PACKET_BYTES + 4].copy_from_slice(&hdr.to_be_bytes());
            let len_bits: u16 = 256 << 1;
            data[p * PACKET_BYTES + 4..p * PACKET_BYTES + 6]
                .copy_from_slice(&len_bits.to_be_bytes());
        }
        let pcm = d.decode_packets(&data).unwrap();
        assert_eq!(pcm.len(), FRAME_SAMPLES * 6);
    }

    #[test]
    fn parses_packet_header_and_decodes_synthetic_frame() {
        let mut pkt = vec![0u8; PACKET_BYTES];
        // 1 frame, first_frame_bit_offset = 0, metadata = 0, skip = 0
        let hdr: u32 = 1 << 26;
        pkt[0..4].copy_from_slice(&hdr.to_be_bytes());
        // Write a 256-bit frame length (0x0100) into the top 15 bits of payload (pkt[4..6]).
        let len_bits: u16 = 256 << 1;
        pkt[4..6].copy_from_slice(&len_bits.to_be_bytes());

        let parsed = parse_packet_header(&pkt, 0).unwrap();
        assert_eq!(parsed.frame_count, 1);
        assert_eq!(parsed.first_frame_bit_offset, 0);

        let mut dec = XmaDecoder::new(2, 48_000).unwrap();
        let pcm = dec.decode_packets(&pkt).unwrap();
        // Zero payload decodes cleanly to one frame of silence.
        assert_eq!(pcm.len(), FRAME_SAMPLES * 2);
        assert!(pcm.iter().all(|s| *s == 0.0));

        // An arbitrary payload is not a valid WMA Pro frame: the decoder
        // keeps the timing (one frame of samples) and plays silence.
        let mut coded = vec![0u8; PACKET_BYTES];
        coded[0..4].copy_from_slice(&hdr.to_be_bytes());
        coded[4..6].copy_from_slice(&len_bits.to_be_bytes());
        for b in &mut coded[6..36] {
            *b = 0b1011_0101;
        }
        let pcm_coded = dec.decode_packets(&coded).unwrap();
        assert_eq!(pcm_coded.len(), FRAME_SAMPLES * 2);
        assert!(pcm_coded.iter().all(|&s| s.is_finite() && s.abs() <= 1.0));
    }

    #[test]
    fn xma_diag_config_parses_dump_reference_and_streams() {
        let default_cfg = XmaDiagConfig::parse(None, None, None);
        assert_eq!(default_cfg.dump_dir, None);
        assert!(!default_cfg.use_reference_decoder);
        assert_eq!(default_cfg.allowed_streams, None);
        assert!(default_cfg.is_stream_enabled(0));
        assert!(default_cfg.is_stream_enabled(2));

        let custom = XmaDiagConfig::parse(Some("1"), Some("true"), Some("0,2"));
        assert_eq!(custom.dump_dir, Some(std::path::PathBuf::from("xma_dump")));
        assert!(custom.use_reference_decoder);
        assert_eq!(custom.allowed_streams, Some(vec![0, 2]));
        assert!(custom.is_stream_enabled(0));
        assert!(!custom.is_stream_enabled(1));
        assert!(custom.is_stream_enabled(2));

        let dump_dir = std::env::temp_dir().join("strata_xma_diag_test");
        let _ = std::fs::remove_dir_all(&dump_dir);
        let diag = XmaDiagConfig {
            dump_dir: Some(dump_dir.clone()),
            use_reference_decoder: true,
            allowed_streams: Some(vec![0]),
        };
        let mut dec = XmaDecoder::new_with_diag(2, 48_000, diag).unwrap();
        let mut pkt = vec![0u8; PACKET_BYTES];
        let hdr: u32 = 1 << 26;
        pkt[0..4].copy_from_slice(&hdr.to_be_bytes());
        let len_bits: u16 = 256 << 1;
        pkt[4..6].copy_from_slice(&len_bits.to_be_bytes());
        let pcm = dec.decode_packets(&pkt).unwrap();
        assert_eq!(pcm.len(), FRAME_SAMPLES * 2);
        let dumped = dump_dir.join("xma_2ch_48000hz.bin");
        assert!(dumped.exists());
        assert_eq!(
            std::fs::metadata(&dumped).unwrap().len() as usize,
            PACKET_BYTES
        );
        let _ = std::fs::remove_dir_all(&dump_dir);
    }
    fn xma1_header(streams: &[(u32, u8)]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&WAVE_FORMAT_XMA1.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes()); // BitsPerSample
        b.extend_from_slice(&0u16.to_le_bytes()); // EncodeOptions
        b.extend_from_slice(&7u16.to_le_bytes()); // LargestSkip
        b.extend_from_slice(&(streams.len() as u16).to_le_bytes());
        b.push(255); // LoopCount
        b.push(3); // Version
        for &(rate, channels) in streams {
            b.extend_from_slice(&1000u32.to_le_bytes());
            b.extend_from_slice(&rate.to_le_bytes());
            b.extend_from_slice(&10u32.to_le_bytes());
            b.extend_from_slice(&20u32.to_le_bytes());
            b.push(0x12);
            b.push(channels);
            b.extend_from_slice(&0x0003u16.to_le_bytes());
        }
        b
    }

    #[test]
    fn xma1_waveformat_parses_multi_stream_layout() {
        let bytes = xma1_header(&[(48_000, 2), (48_000, 1), (48_000, 2)]);
        let f = parse_xma1_waveformat(&bytes).unwrap();
        assert_eq!(f.bits_per_sample, 16);
        assert_eq!(f.largest_skip, 7);
        assert_eq!((f.loop_count, f.version), (255, 3));
        assert_eq!(f.total_channels(), 5);
        assert_eq!(f.stream_channels(), vec![2, 1, 2]);
        assert_eq!(f.sample_rate(), 48_000);
        assert_eq!(f.streams[1].loop_start, 10);
        assert_eq!(f.streams[1].loop_end, 20);
        assert_eq!(f.streams[1].subframe_data, 0x12);
        assert_eq!(f.streams[1].channel_mask, 3);
        // RIFF padding after the declared streams is ignored.
        let mut padded = bytes.clone();
        padded.extend_from_slice(&[0; 3]);
        assert_eq!(parse_xma1_waveformat(&padded).unwrap(), f);
    }

    #[test]
    fn xma1_waveformat_rejects_malformed_headers() {
        let good = xma1_header(&[(44_100, 2)]);
        for len in 0..good.len() {
            assert!(
                matches!(
                    parse_xma1_waveformat(&good[..len]),
                    Err(XmaFormatError::Truncated(_))
                ),
                "len {len}"
            );
        }
        let mut xma2 = good.clone();
        xma2[..2].copy_from_slice(&WAVE_FORMAT_XMA2.to_le_bytes());
        assert_eq!(
            parse_xma1_waveformat(&xma2),
            Err(XmaFormatError::WrongTag(0x166))
        );
        assert_eq!(
            parse_xma1_waveformat(&xma1_header(&[])),
            Err(XmaFormatError::StreamCount(0))
        );
        // A huge stream count is rejected before any allocation or read.
        let mut huge = good.clone();
        huge[8..10].copy_from_slice(&u16::MAX.to_le_bytes());
        assert_eq!(
            parse_xma1_waveformat(&huge),
            Err(XmaFormatError::StreamCount(u16::MAX))
        );
        assert_eq!(
            parse_xma1_waveformat(&xma1_header(&[(44_100, 0)])),
            Err(XmaFormatError::StreamChannels {
                stream: 0,
                channels: 0
            })
        );
        assert_eq!(
            parse_xma1_waveformat(&xma1_header(&[(44_100, 2), (44_100, 6)])),
            Err(XmaFormatError::StreamChannels {
                stream: 1,
                channels: 6
            })
        );
        assert_eq!(
            parse_xma1_waveformat(&xma1_header(&[(0, 1)])),
            Err(XmaFormatError::SampleRate(0))
        );
        assert_eq!(
            parse_xma1_waveformat(&xma1_header(&[(44_100, 1), (48_000, 1)])),
            Err(XmaFormatError::MixedSampleRates)
        );
        assert_eq!(
            parse_xma1_waveformat(&xma1_header(&[(48_000, 2); 9])),
            Err(XmaFormatError::TotalChannels(18))
        );
    }

    #[test]
    fn compute_next_frame_bit_stops_on_0x7fff_end_of_packet_sentinel() {
        let mut pkt = vec![0u8; PACKET_BYTES];
        // Valid packet header: frame_count = 2, first_frame_bit_offset = 0.
        pkt[0] = 2 << 2;
        // Write 15-bit 0x7FFF end-of-packet sentinel right after the 32-bit header.
        pkt[4] = 0xFF;
        pkt[5] = 0xFE;
        let start_bit = HEADER_BITS + 64;
        assert_eq!(
            compute_next_frame_bit(&pkt, start_bit, start_bit + 32),
            None
        );
    }

    #[test]
    fn fft_imdct_matches_naive_reference() {
        for &n in &[64usize, 128, 256, 512] {
            let spec: Vec<f32> = (0..n)
                .map(|k| ((k as f32 * 0.37).sin() * 2.5) + ((k as f32 * 0.13).cos() * 0.75))
                .collect();
            let mut fast = vec![0.0f32; 2 * n];
            let mut naive = vec![0.0f32; 2 * n];
            imdct_windowed(&spec, &mut fast);
            imdct_windowed_naive(&spec, &mut naive);
            let max_err = fast
                .iter()
                .zip(naive.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "FFT IMDCT mismatch for n={n}: max_err={max_err}"
            );
        }
    }

    #[test]
    fn frame_bit_reader_fast_path_matches_bit_stream() {
        let data = [0xA5u8, 0x3C, 0xF0, 0x99, 0x12, 0x34, 0x56, 0x78];
        let mut br = FrameBitReader::new(&data, 0, data.len() * 8);
        assert_eq!(br.read_bits(4), Some(0xA));
        assert_eq!(br.read_bits(8), Some(0x53));
        assert_eq!(br.read_bits(12), Some(0xCF0));
        assert_eq!(br.read_bits(24), Some(0x991234));
        assert_eq!(br.read_bits(16), Some(0x5678));
        assert_eq!(br.read_bits(1), None);
    }
}
