//! Fixes for single programs of the title, by their code: stretches of RDNA2
//! code swapped for other RDNA2 code before anything else reads it.
//!
//! , which says of each word what it replaces and why that holds; the title's
//! programs are the same bytes here. Taken are those that hold on any host and
//! cure something seen on the screen:
//!
//! - the fog's tile classifier lists tiles past the edge of the picture where
//!   the last group reaches over it; each takes the slot of a real one, whose
//!   sky then keeps what an earlier frame left;
//! - the four classifiers of tiled cascade shadows clear and sum a group's
//!   counts only when its first tile lies in the picture: where the grid is
//!   padded others lost or doubled their shadows in 16 x 16 blocks
//! ;
//! - the water's transmission passes start a tile's shared words from its
//!   first pixel, which may be dry: the others then read what was there before;
//! - the record of tessellated meshlets holds (x, 0, 0) groups where the
//!   console reads x alone: a dispatch here has all three.

use std::borrow::Cow;

struct Fix {
    len: usize,
    fnv1a: u64,
    /// `(from, to, words)`: bytes replaced, by `words` and then `s_nop`.
    at: &'static [(usize, usize, &'static [u32])],
}

const S_NOP: u32 = 0xbf80_0000;

#[rustfmt::skip]
const FIXES: [Fix; 10] = [
    // meshlet_tessellation CS_CalcChunkOffsets
    Fix { len: 768, fnv1a: 0x89a2_528d_b866_59d0, at: &[
        (0x1c4, 0x1cc, &[0x7e0a_0281, 0x7e0c_0281]),
    ] },
    // CS_TransmissionVolumetrics_Tiled
    Fix { len: 14528, fnv1a: 0xdd96_a4a9_16a1_62b7, at: &[
        (0x224, 0x228, &[0xbf80_0000]),
    ] },
    // CS_TransmissionVolumetrics_Tiled_LocalLights
    Fix { len: 22592, fnv1a: 0x8ea4_3934_218a_8a8f, at: &[
        (0x238, 0x23c, &[0xbf80_0000]),
    ] },
    // CS_TransmissionVolumetrics
    Fix { len: 44800, fnv1a: 0x19f9_5310_bb6c_3a94, at: &[
        (0x1c0, 0x1c4, &[0xbf80_0000]),
        (0x58b8, 0x58bc, &[0xbf80_0000]),
    ] },
    // CS_TransmissionVolumetrics_VolumePortalsOnly
    Fix { len: 44032, fnv1a: 0x3167_8bb5_96b1_579e, at: &[
        (0x1c0, 0x1c4, &[0xbf80_0000]),
        (0x5728, 0x572c, &[0xbf80_0000]),
    ] },
    // CS_GenerateRayCoords (fog tiles)
    Fix { len: 2240, fnv1a: 0x344d_95a2_00f6_26b7, at: &[
        (0x708, 0x718, &[0xbf88_002a, 0xf424_0318, 0xfa00_0b90, 0xbf8c_c07f]),
        (0x750, 0x75c, &[0x7da8_000c, 0x7da8_0a0d, 0xbf88_0016]),
        (0x76c, 0x780, &[0xd501_0002, 0x0011_0081, 0xd76f_0000, 0x0415_2100, 0x7e02_0280]),
        (0x798, 0x79c, &[0x9304_0d0c]),
    ] },
    // CS_CalcRasterClassificationListCounts
    Fix { len: 4864, fnv1a: 0x42c4_d6d2_d42c_eca5, at: &[
        (0x138, 0x13c, &[0xbf80_0000]),
        (0x278, 0x2b0, &[0xd76f_0002, 0x0406_0681, 0xd501_0001, 0x0002_0501, 0xbe80_25c1, 0x7d84_0080, 0xbefe_046a, 0xbf88_0326, 0x7e04_02ff, 0x0000_0400, 0x4a06_0502, 0x4a08_0702, 0x7e0a_0280]),
        (0xf44, 0xf48, &[0x7e08_02c0]),
        (0xf74, 0xf98, &[0x8f04_8505, 0xbe80_1000, 0xd747_0002, 0x0208_0900, 0x7e06_0200, 0xd834_0000, 0x0000_0302, 0xd834_0c00, 0x0000_0404]),
        (0xfb0, 0xfbc, &[0xbe80_047e, 0xbefe_046a, 0xbf88_00a1]),
        (0x102c, 0x1044, &[0xd8d8_0be0, 0x0000_0001, 0xbf8c_c07f, 0x7daa_0080, 0xbf88_0080, 0xb004_0c80]),
    ] },
    // CS_CalcRTClassificationListCounts
    Fix { len: 4800, fnv1a: 0xf674_d57a_15df_1e2c, at: &[
        (0x138, 0x13c, &[0xbf80_0000]),
        (0x268, 0x2a0, &[0xd76f_0002, 0x0406_0681, 0xd501_0001, 0x0002_0501, 0xbe80_25c1, 0x7d84_0080, 0xbefe_046a, 0xbf88_0326, 0x7e04_02ff, 0x0000_0400, 0x4a06_0502, 0x4a08_0702, 0x7e0a_0280]),
        (0xf34, 0xf38, &[0x7e08_02c0]),
        (0xf64, 0xf88, &[0x8f04_8505, 0xbe80_1000, 0xd747_0002, 0x0208_0900, 0x7e06_0200, 0xd834_0000, 0x0000_0302, 0xd834_0c00, 0x0000_0404]),
        (0xfa0, 0xfac, &[0xbe80_047e, 0xbefe_046a, 0xbf88_00a1]),
        (0x101c, 0x1034, &[0xd8d8_0be0, 0x0000_0001, 0xbf8c_c07f, 0x7daa_0080, 0xbf88_0080, 0xb004_0c80]),
    ] },
    // CS_WriteRasterClassificationResults
    Fix { len: 4544, fnv1a: 0xd906_e19b_df67_973c, at: &[
        (0x134, 0x138, &[0xbf80_0000]),
        (0x274, 0x2ac, &[0xd76f_0006, 0x0412_0a81, 0xd501_0004, 0x0002_0d04, 0xbe80_25c1, 0x7d84_0080, 0xbefe_046a, 0xbf88_0326, 0x7e0a_02ff, 0x0000_0400, 0x4a0c_0b05, 0x4a0e_0d05, 0x7e10_0280]),
        (0xfc0, 0xfd8, &[0xbe84_047e, 0xbefe_046a, 0xbf88_0022, 0xf408_0008, 0xfa00_0040, 0xbe89_0380]),
    ] },
    // CS_WriteRTClassificationResults
    Fix { len: 4544, fnv1a: 0x4fdb_e2f0_c8d3_ea21, at: &[
        (0x134, 0x138, &[0xbf80_0000]),
        (0x264, 0x29c, &[0xd76f_0006, 0x0412_0a81, 0xd501_0004, 0x0002_0d04, 0xbe80_25c1, 0x7d84_0080, 0xbefe_046a, 0xbf88_0326, 0x7e0a_02ff, 0x0000_0400, 0x4a0c_0b05, 0x4a0e_0d05, 0x7e10_0280]),
        (0xfb0, 0xfc8, &[0xbe84_047e, 0xbefe_046a, 0xbf88_0022, 0xf408_0008, 0xfa00_0040, 0xbe8d_0380]),
    ] },
];

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_TITLE_FIXES").is_ok_and(|v| v.trim() == "0"))
}

fn fix_of(words: &[u32]) -> Option<&'static Fix> {
    let mut of_length = FIXES.iter().filter(|f| f.len == words.len() * 4).peekable();
    of_length.peek()?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let key = crate::water_tile::fnv1a_64(&bytes);
    of_length.find(|f| f.fnv1a == key)
}

/// The program as it is to be read: `words`, or its fixed form.
pub fn fixed(words: &[u32]) -> Cow<'_, [u32]> {
    let Some(fix) = fix_of(words).filter(|_| enabled()) else {
        return Cow::Borrowed(words);
    };
    let mut out = words.to_vec();
    for &(from, to, new) in fix.at {
        let place = &mut out[from / 4..to / 4];
        place.fill(S_NOP);
        place[..new.len()].copy_from_slice(new);
    }
    Cow::Owned(out)
}

/// Lamp programs whose sample of the 2D array dimension reads a cube array of
/// far profiles, its third address `face + 8 * profile`; a 2D array holds six
/// layers a profile. By the first 8 bytes of the container's BLAKE3 (big
/// endian), with the sample's byte offset.
const CUBE_ARRAY_SAMPLES: [(u64, usize); 6] = [
    // point and capsule lights: on surfaces
    (0x55e5_2a40_b5d7_9b20, 0x1600),
    (0xa885_ba5d_98ce_46bf, 0x1720),
    // in mist
    (0x5d43_8990_2b7a_1230, 0x1844),
    (0x84d6_9062_8d0f_4d29, 0x195c),
    // under water
    (0x3418_d12b_aef0_2f3c, 0x08cc),
    (0x9ef4_880c_6edb_2123, 0x0adc),
];

/// The listed programs seen so far, by their code: the translator has no
/// container.
static CUBE_ARRAY_CODE: std::sync::RwLock<Vec<(u64, usize)>> = std::sync::RwLock::new(Vec::new());

fn code_key(words: &[u32]) -> u64 {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    crate::water_tile::fnv1a_64(&bytes)
}

/// Says which container a program came from, before it is translated.
pub fn note_container(container: u64, words: &[u32]) {
    let Some(&(_, at)) = CUBE_ARRAY_SAMPLES.iter().find(|e| e.0 == container) else {
        return;
    };
    let key = code_key(words);
    let mut seen = CUBE_ARRAY_CODE.write().unwrap_or_else(|e| e.into_inner());
    if !seen.iter().any(|e| e.0 == key) {
        seen.push((key, at));
    }
}

/// The byte offset of the program's sample that reads a cube array, if it has one.
pub fn cube_array_sample(words: &[u32]) -> Option<usize> {
    let seen = CUBE_ARRAY_CODE.read().unwrap_or_else(|e| e.into_inner());
    if seen.is_empty() || !enabled() {
        return None;
    }
    let key = code_key(words);
    seen.iter().find(|e| e.0 == key).map(|e| e.1)
}

/// `CS_MinMaxGenerateMipMaps`, by its length and code: the coarse levels of the
/// sun shadow's pyramid.
const ROUNDED_POINTS: (usize, u64) = (1408, 0xce21_19d5_12f8_9d48);

/// Whether the program samples points at the very corners between texels, `n / w`
/// for texel `n`. The console's sampler rounds there; this card's cuts off, and
/// where `n / w * w` falls just short it read texel `n - 1`: whole tiles of lit
/// ground then counted as in shadow.
pub fn rounds_points(words: &[u32]) -> bool {
    words.len() * 4 == ROUNDED_POINTS.0 && enabled() && code_key(words) == ROUNDED_POINTS.1
}

/// Goes into the key of what is kept of a program's translation: 0 for those
/// without a fix, whose kept ones stay good.
pub fn cache_salt(words: &[u32]) -> u64 {
    let words_fix = match fix_of(words) {
        Some(_) if enabled() => 0x7f1e_f1c5_0000_0001,
        _ => 0,
    };
    match cube_array_sample(words) {
        Some(at) => words_fix ^ (0x7f1e_f1c5_0000_0100 + at as u64),
        None => words_fix,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stretches_lie_in_their_programs_apart_and_in_order() {
        for f in &FIXES {
            let mut end = 0;
            for &(from, to, words) in f.at {
                assert!(from >= end && to <= f.len && from % 4 == 0 && to % 4 == 0);
                assert!(!words.is_empty() && words.len() * 4 <= to - from);
                end = to;
            }
        }
    }

    #[test]
    fn other_programs_stay_as_they_are() {
        for f in &FIXES {
            let words = vec![S_NOP; f.len / 4];
            assert!(matches!(fixed(&words), Cow::Borrowed(_)));
            assert_eq!(cache_salt(&words), 0);
        }
    }

    #[test]
    fn only_a_listed_container_marks_its_code() {
        let words = [S_NOP, 0x1234_5678];
        note_container(1, &words);
        assert_eq!(cube_array_sample(&words), None);
        note_container(CUBE_ARRAY_SAMPLES[0].0, &words);
        assert_eq!(cube_array_sample(&words), Some(CUBE_ARRAY_SAMPLES[0].1));
        assert_ne!(cache_salt(&words), 0);
    }

    /// The guard, on the decoded words: a lane goes on only with its tile inside the grid, and with
    /// none left the wave ends before it takes a slot.
    #[test]
    fn the_fog_guard_keeps_tiles_in_the_grid() {
        use crate::rdna2::{Inst, decode_program};
        let fog = FIXES.iter().find(|f| f.len == 2240).unwrap();
        let mut words = vec![S_NOP; fog.len / 4];
        for &(from, _, new) in fog.at {
            words[from / 4..from / 4 + new.len()].copy_from_slice(new);
        }
        words[0x7b4 / 4] = 0xbf81_0000;
        let decoded = decode_program(&words).unwrap();
        let at = |byte: usize| &decoded.iter().find(|d| d.pc == byte / 4).unwrap().inst;
        for byte in [0x708, 0x758] {
            let Inst::SCBranchExecz { target_dw } = at(byte) else {
                panic!("no exit at {byte:#x}: {:?}", at(byte));
            };
            assert_eq!(*target_dw as usize, 0x7b4 / 4);
        }
        for (byte, size, coordinate) in [(0x750, 12, 0), (0x754, 13, 5)] {
            let said = format!("{:?}", at(byte));
            assert!(
                said.contains("VCmpx")
                    && said.contains("Gt")
                    && said.contains(&format!("Sgpr({size})"))
                    && said.contains(&format!("Vgpr({coordinate})")),
                "{said}"
            );
        }
    }
}
