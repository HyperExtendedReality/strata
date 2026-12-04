//! Deterministic, bounded malformed-input smoke coverage for public parsers.
use strata_formats::{gfx, opus::OpusToc, xma};

#[test]
fn seeded_truncation_and_header_mutation_smoke() {
    const SEED: u64 = 0xd3a4_5e71_9090_1234;
    let mut state = SEED;
    for case in 0..1024usize {
        let len = case % 129;
        let mut bytes = vec![0u8; len];
        for byte in &mut bytes {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
        // Exercise recognized headers as well as random input.
        if len >= 8 && case % 2 == 0 {
            bytes[..3].copy_from_slice(b"GFX");
            let declared = match case % 4 {
                0 => len as u32,
                _ => u32::MAX,
            };
            bytes[4..8].copy_from_slice(&declared.to_le_bytes());
        }
        if let Some(movie) = gfx::Movie::parse(&bytes) {
            assert!(
                movie.header.file_length as usize <= bytes.len(),
                "seed {SEED:x}, case {case}"
            );
            assert!(movie.tag_offset <= movie.header.file_length as usize);
        }
        if let Some(toc) = OpusToc::parse(&bytes) {
            assert!(toc.frame_count > 0 && toc.frame_count <= 48);
            assert!(toc.total_samples_48k() <= 5760);
        }
        let _ = xma::parse_packet_header(&bytes, usize::MAX);
        let _ = xma::parse_packet_header(&bytes, 0);
        let _ = xma::read_frame(&bytes, 32);
        #[cfg(feature = "sgd5")]
        {
            if len >= 8 {
                bytes[..4].copy_from_slice(b"SGD5");
                if let Some(archive) = strata_formats::sgd5::parse_sgd5(&bytes) {
                    for entry in archive.entries {
                        assert!(
                            entry
                                .offset
                                .checked_add(entry.payload.len())
                                .is_some_and(|end| end <= bytes.len())
                        );
                    }
                }
            }
        }
    }
}
