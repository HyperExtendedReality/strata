//! Bounded malformed-input fuzzing and property tests for guest-controlled
//! format decoders (`bcpack`, `gfx`, `opus`, `xma`, and feature-gated `sgd5`).
//!
//! Uses a deterministic xorshift64 PRNG with explicit seeds and strict input/
//! output bounds to ensure no panics, integer overflows, or unbounded
//! allocations on truncated, oversized, or mutated streams.

use strata_formats::{bcpack, gfx, opus, xma};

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
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 24) as u8
    }
    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = self.next_u8();
        }
    }
}

#[test]
fn fuzz_bcpack_malformed_and_truncated_streams() {
    let mut rng = XorShift64::new(0xbc01_0001);
    let mut src = vec![0u8; 512];
    let mut dst = vec![0u8; 256];

    // All format codes (valid 1,3,4,5,6,7 and invalid 0,2,8,255).
    let formats = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 255];

    for iter in 0..256u32 {
        let len = (rng.next_u64() as usize) % (src.len() + 1);
        let dst_len = (rng.next_u64() as usize) % (dst.len() + 1);
        rng.fill_bytes(&mut src[..len]);
        let bc = formats[(iter as usize) % formats.len()];

        let _ = bcpack::decode_mdu(bc, &src[..len], &mut dst[..dst_len]);
    }

    // BC6H block unpack fuzz across 256 random 16-byte blocks.
    let mut blk = [0u8; 16];
    for _ in 0..256 {
        rng.fill_bytes(&mut blk);
        if let Some(unpacked) = bcpack::unpack_bc6h_block(&blk) {
            let repacked = bcpack::pack_bc6h_block(&unpacked);
            assert_eq!(repacked.len(), 16);
        }
    }
}

#[test]
fn fuzz_gfx_malformed_and_truncated_streams() {
    let mut rng = XorShift64::new(0x6f78_0002);
    let mut buf = vec![0u8; 512];

    for iter in 0..256u32 {
        let len = (rng.next_u64() as usize) % (buf.len() + 1);
        rng.fill_bytes(&mut buf[..len]);
        // Periodically inject valid GFx / SWF magic prefixes to reach deeper parser paths.
        if len >= 4 && iter % 2 == 0 {
            let magic = match iter % 6 {
                0 => b"GFX",
                2 => b"CFX",
                _ => b"FWS",
            };
            buf[0..3].copy_from_slice(magic);
            buf[3] = 9;
        }
        let _ = gfx::parse_header(&buf[..len]);
        let _ = gfx::tag_stream_offset(&buf[..len]);
        let empty_map = std::collections::HashMap::new();
        let _ = gfx::rewrite_keycap_tags(&buf[..len], &empty_map);
    }
}

#[test]
fn fuzz_opus_malformed_and_truncated_packets() {
    let mut rng = XorShift64::new(0x0905_0003);
    let mut pkt = vec![0u8; 256];
    let mut dec = opus::OpusDecoder::new(48_000, 2);

    for _ in 0..256 {
        let len = (rng.next_u64() as usize) % (pkt.len() + 1);
        rng.fill_bytes(&mut pkt[..len]);
        let _ = opus::OpusToc::parse(&pkt[..len]);
        let _ = dec.decode_packet(&pkt[..len]);
    }
}

#[test]
fn fuzz_xma_malformed_and_truncated_packets() {
    let mut rng = XorShift64::new(0x88aa_0004);
    let mut buf = vec![0u8; 2048];

    for _ in 0..256 {
        let len = (rng.next_u64() as usize) % (buf.len() + 1);
        rng.fill_bytes(&mut buf[..len]);
        let _ = xma::parse_packet_header(&buf[..len], 0);
        let _ = xma::parse_packet_header(&buf[..len], 1);
        let start_bit = (rng.next_u64() as usize) % 4096;
        let _ = xma::read_frame(&buf[..len], start_bit);
    }
}

#[cfg(feature = "sgd5")]
#[test]
fn fuzz_sgd5_malformed_and_truncated_archives() {
    use strata_formats::sgd5;

    let mut rng = XorShift64::new(0x59d5_0005);
    let mut buf = vec![0u8; 1024];

    for iter in 0..256u32 {
        let len = (rng.next_u64() as usize) % (buf.len() + 1);
        rng.fill_bytes(&mut buf[..len]);
        if len >= 4 && iter % 2 == 0 {
            buf[0..4].copy_from_slice(b"SGD5");
        }
        let _ = sgd5::is_sgd5(&buf[..len]);
        let _ = sgd5::parse_sgd5(&buf[..len]);
    }
}
