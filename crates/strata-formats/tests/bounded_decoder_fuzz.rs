//! Seeded, resource-bounded malformed-input fuzzing for decoders that
//! `malformed_input_fuzz.rs` does not reach: XMA1 container headers, full XMA
//! packet decoding, the WMA Pro frame decoder, BCPack tables, precompiled
//! shader index heads and texture layout/detiling (scalar against the
//! coalesced "SIMD" path).
//!
//! Every section runs under an explicit wall-clock budget and a peak-heap
//! budget measured by a counting global allocator, so a decoder that starts
//! allocating from guest-declared sizes or looping fails here instead of in a
//! title. All sections run sequentially in one test so the allocation counter
//! is not shared with concurrent tests. Seeds are printed on failure; a
//! failing case is reproduced by rerunning with the same seed.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use strata_formats::texture::{Dimension, SurfaceDesc, SurfaceLayout, Swizzle};
use strata_formats::{bcpack, precompiled_index, wmapro, xma};

struct CountingAlloc;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwards the caller's layout unchanged to the system allocator.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was returned by `alloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Debug builds are slow; the budgets catch runaway work, not micro-regressions.
const TIME_BUDGET: Duration = Duration::from_secs(60);
const HEAP_BUDGET: usize = 64 * 1024 * 1024;

fn bounded(name: &str, seed: u64, body: impl FnOnce(&mut XorShift64)) {
    let base = CURRENT.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let start = Instant::now();
    let mut rng = XorShift64::new(seed);
    body(&mut rng);
    let elapsed = start.elapsed();
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(base);
    assert!(
        elapsed <= TIME_BUDGET,
        "{name} (seed {seed:#x}) took {elapsed:?}, budget {TIME_BUDGET:?}"
    );
    assert!(
        peak <= HEAP_BUDGET,
        "{name} (seed {seed:#x}) peaked at {peak} heap bytes, budget {HEAP_BUDGET}"
    );
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for b in buf {
            *b = (self.next_u64() >> 24) as u8;
        }
    }
    /// Flips, overwrites or truncates bytes of a valid seed input.
    fn mutate(&mut self, seed: &[u8]) -> Vec<u8> {
        let mut out = seed.to_vec();
        for _ in 0..1 + self.below(4) {
            if out.is_empty() {
                break;
            }
            let i = self.below(out.len());
            match self.below(4) {
                0 => out[i] ^= 1 << self.below(8),
                1 => out[i] = (self.next_u64() >> 32) as u8,
                2 => out[i] = [0, 1, 0x7f, 0x80, 0xff][self.below(5)],
                _ => out.truncate(i),
            }
        }
        out
    }
}

fn xma1_seed_header() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&xma::WAVE_FORMAT_XMA1.to_le_bytes());
    b.extend_from_slice(&[16, 0, 0, 0, 0, 0, 2, 0, 0, 3]);
    for channels in [2u8, 1] {
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&48_000u32.to_le_bytes());
        b.extend_from_slice(&[0; 8]);
        b.extend_from_slice(&[0, channels, 3, 0]);
    }
    b
}

fn fuzz_xma1_waveformat(rng: &mut XorShift64) {
    let seed = xma1_seed_header();
    assert_eq!(
        xma::parse_xma1_waveformat(&seed).unwrap().total_channels(),
        3
    );
    for _ in 0..4096 {
        let input = rng.mutate(&seed);
        if let Ok(format) = xma::parse_xma1_waveformat(&input) {
            let n = format.streams.len();
            assert!((1..=xma::MAX_CHANNELS).contains(&n));
            assert!(xma::XMA1_HEADER_BYTES + n * xma::XMA1_STREAM_BYTES <= input.len());
            assert!(format.total_channels() <= xma::MAX_CHANNELS);
            assert!(
                format
                    .streams
                    .iter()
                    .all(|s| s.sample_rate == format.sample_rate())
            );
        }
    }
}

fn fuzz_xma_packets(rng: &mut XorShift64) {
    for channels in [1u8, 2, 6] {
        let mut decoder = xma::XmaDecoder::new(channels, 48_000).unwrap();
        for _ in 0..24 {
            let packets = 1 + rng.below(3);
            let mut data = vec![0u8; packets * xma::PACKET_BYTES + rng.below(64)];
            rng.fill(&mut data);
            for p in 0..packets {
                if rng.below(2) == 0 {
                    // Plausible header: few frames, small offset, no skip.
                    let word: u32 = (1 + rng.below(4) as u32) << 26 | (rng.below(64) as u32) << 11;
                    data[p * xma::PACKET_BYTES..][..4].copy_from_slice(&word.to_be_bytes());
                }
            }
            if let Ok(pcm) = decoder.decode_packets(&data) {
                // A packet cannot yield more than 63 frames per channel.
                let max = packets * 63 * xma::FRAME_SAMPLES * usize::from(channels);
                assert!(
                    pcm.len() <= max,
                    "{} samples from {packets} packets",
                    pcm.len()
                );
                assert!(pcm.iter().all(|s| s.is_finite()), "non-finite PCM");
            }
            if rng.below(8) == 0 {
                decoder.reset();
            }
        }
    }
}

fn fuzz_wmapro_frames(rng: &mut XorShift64) {
    for channels in [1usize, 2] {
        let mut decoder = wmapro::WmaProDecoder::new(channels, 44_100).unwrap();
        let mut data = vec![0u8; 1024];
        let mut out = Vec::new();
        for _ in 0..256 {
            let len = rng.below(data.len() + 1);
            rng.fill(&mut data[..len]);
            // Declared bit lengths beyond the buffer must not be trusted.
            let bit_len = match rng.below(3) {
                0 => len * 8,
                1 => rng.below(len * 8 + 1),
                _ => len * 8 + rng.below(1 << 16),
            };
            out.clear();
            let _ = decoder.decode_frame(&data[..len], bit_len, &mut out);
            assert!(out.len() <= wmapro::SAMPLES_PER_FRAME * channels);
            if rng.below(16) == 0 {
                decoder.reset();
            }
        }
    }
}

fn fuzz_bcpack_tables_and_index(rng: &mut XorShift64) {
    let mut buf = vec![0u8; bcpack::TABLES_SIZE + 64];
    for _ in 0..64 {
        let len = match rng.below(3) {
            0 => bcpack::TABLES_SIZE,
            1 => rng.below(bcpack::TABLES_SIZE),
            _ => rng.below(buf.len() + 1),
        };
        rng.fill(&mut buf[..len]);
        let _ = bcpack::BcPackTables::parse(&buf[..len]);
    }
    let mut container = vec![0u8; 4096];
    for _ in 0..256 {
        let len = rng.below(container.len() + 1);
        rng.fill(&mut container[..len]);
        let heads = precompiled_index::extract_program_heads(&container[..len]);
        assert!(heads.len() <= len / precompiled_index::HEAD_LEN + 1);
    }
}

fn fuzz_texture_layouts(rng: &mut XorShift64) {
    const SWIZZLES: [Swizzle; 9] = [
        Swizzle::LINEAR,
        Swizzle::SW_256B_S,
        Swizzle::SW_4KB_S,
        Swizzle::SW_64KB_S,
        Swizzle::SW_64KB_D,
        Swizzle::SW_4KB_S_X,
        Swizzle::SW_64KB_S_X,
        Swizzle::SW_64KB_R_X,
        Swizzle(3), // invalid mode
    ];
    let mut compared = 0usize;
    for _ in 0..384 {
        let dimension = [Dimension::Tex1d, Dimension::Tex2d, Dimension::Tex3d][rng.below(3)];
        let desc = SurfaceDesc {
            dimension,
            // Include zero and out-of-range extents.
            width: [0, 1 + rng.below(96) as u32, 20_000][usize::from(rng.below(16) != 0)],
            height: 1 + rng.below(64) as u32,
            depth: if dimension == Dimension::Tex3d {
                1 + rng.below(4) as u32
            } else {
                1
            },
            mips: rng.below(6) as u32,
            element_bytes: [1, 2, 4, 8, 16, 3][rng.below(6)],
            block_dim: [1, 4, 2][rng.below(3)],
            samples: [1, 1, 2, 3][rng.below(4)],
            swizzle: SWIZZLES[rng.below(SWIZZLES.len())],
        };
        let Ok(layout) = SurfaceLayout::compute(&desc) else {
            continue;
        };
        // Small descriptions must produce small surfaces.
        assert!(
            layout.total_size <= 64 << 20,
            "{desc:?} -> {}",
            layout.total_size
        );
        let mut tiled = vec![0u8; layout.total_size as usize];
        rng.fill(&mut tiled);
        let mip = rng.below(layout.mips.len() + 1) as u32; // includes one past the end
        let Some(m) = layout.mips.get(mip as usize).copied() else {
            let mut linear = vec![0u8; 16];
            assert!(layout.detile_mip(mip, 0, &tiled, &mut linear).is_err());
            assert!(layout.detile_mip_simd(mip, 0, &tiled, &mut linear).is_err());
            continue;
        };
        let need = (m.width * m.height * m.depth * desc.element_bytes) as usize;
        let mut scalar = vec![0u8; need];
        let mut simd = vec![0u8; need];
        let a = layout.detile_mip(mip, 0, &tiled, &mut scalar);
        let b = layout.detile_mip_simd(mip, 0, &tiled, &mut simd);
        if let (Ok(()), Ok(copied)) = (a, b) {
            assert_eq!(copied, need, "{desc:?} mip {mip}");
            assert_eq!(
                scalar, simd,
                "scalar and SIMD detile differ for {desc:?} mip {mip}"
            );
            compared += 1;
        }
        // Truncated tiled input and short output must fail, never panic.
        let cut = rng.below(tiled.len().max(1));
        let _ = layout.detile_mip(mip, 0, &tiled[..cut], &mut scalar);
        let _ = layout.detile_mip_simd(mip, 0, &tiled[..cut], &mut simd);
        if need > 0 {
            assert!(
                layout
                    .detile_mip(mip, 0, &tiled, &mut scalar[..need - 1])
                    .is_err()
            );
        }
    }
    assert!(
        compared > 0,
        "no texture case reached the scalar/SIMD comparison"
    );
}

#[test]
fn bounded_decoder_fuzz_suite() {
    bounded("xma1_waveformat", 0x0165_0001, fuzz_xma1_waveformat);
    bounded("xma_packets", 0x0166_0002, fuzz_xma_packets);
    bounded("wmapro_frames", 0x3a3a_0003, fuzz_wmapro_frames);
    bounded(
        "bcpack_tables_and_index",
        0xbc7a_0004,
        fuzz_bcpack_tables_and_index,
    );
    bounded("texture_layouts", 0x7e57_0005, fuzz_texture_layouts);
}
