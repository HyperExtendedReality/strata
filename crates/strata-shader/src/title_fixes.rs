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
//!   console reads x alone: a dispatch here has all three;
//! - the clean-up of the visibility heap goes as many rounds as its number of
//!   lists has bits, and with no list at all four billion: the card is lost. Its
//!   test for none takes that in now;
//! - the light probes' rays ask whether one of eight cells is free, written out
//!   for every way they can lie, 320 KiB of code twice over. The driver runs out of
//!   registers on it. It is a loop over the eight now;
//! - traced lamp shadows left out the lamps past a tile's sixteenth, and the
//!   lighting took those for dark: they get a ray in eight pixels, as dim ones do;
//! - the interface's alpha is not changed for the way the console's display lays
//!   one picture over another: here it is laid over by one minus that alpha;
//! - the ped's cut-out tint waits for earlier waves over the same pixels by a
//!   number no host has: nothing to wait for;
//! - reflections at the picture's size ([`FULL_REFLECTIONS`]);
//! - programs that need more room than they have (`title_inserts`).

use std::borrow::Cow;

struct Fix {
    len: usize,
    fnv1a: u64,
    /// `(from, to, words)`: bytes replaced, by `words` and then `s_nop`.
    at: &'static [(usize, usize, &'static [u32])],
}

const S_NOP: u32 = 0xbf80_0000;

#[rustfmt::skip]
const FIXES: [Fix; 15] = [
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
    // CS_DefragHeap_ProcessFreeRequests, its two builds: s_cmp_le_i32 s17, 0
    Fix { len: 1856, fnv1a: 0x3b56_8927_6bf5_5094, at: &[(0x388, 0x38c, &[0xbf05_8011])] },
    Fix { len: 1856, fnv1a: 0x2c8c_56cc_bb22_6d55, at: &[(0x388, 0x38c, &[0xbf05_8011])] },
    // CS_ScreenProbes_ActivateRays
    Fix { len: 333760, fnv1a: 0x8631_d364_a1b0_2e46, at: &[
        (0x23c8, 0x24fc, &[0xf408_0302, 0xfa00_0380, 0xd54b_001b, 0x03c1_e10e, 0xd54b_0015, 0x03c1_e117, 0xd54b_0014, 0x03c1_e118, 0x7e1a_0d0d, 0x7e1a_0f0d, 0x7e96_050d, 0xbf8c_c07f, 0xf424_1706, 0xfa00_0408, 0xbf8c_c07f, 0x7e2c_0c5c, 0x7e2e_0c5d, 0xd54b_000e, 0x03c6_3716, 0xd54b_0015, 0x03c6_2b16, 0xd54b_0014, 0x03c6_2917, 0x7e1c_110e, 0x7ea0_050e, 0x7e1c_1115, 0x7eb4_050e, 0x7e1c_1114, 0x7e24_050e, 0xf408_0302, 0xfa00_0640, 0x934b_5c4b, 0xbe88_0b84, 0xbe93_0380, 0x874c_8113, 0x814c_4c50, 0xbf0b_4c5c, 0xbf85_001b, 0x904d_8113, 0x874d_814d, 0x814d_4d5a, 0xbf0b_4d5c, 0xbf85_0016, 0x904e_8213, 0x814e_4e12, 0xbf0b_4e5d, 0xbf85_0012, 0x8807_4d4c, 0x8807_4e07, 0xbf04_8007, 0xbf85_000e, 0x8107_4c4b, 0x9307_5c07, 0x8107_4d07, 0x9307_5d07, 0x8107_4e07, 0x7e1a_0207, 0xbf8c_c07f, 0xe000_2000, 0x8003_0d0d, 0xbf8c_3f70, 0x7e0e_050d, 0x8707_0807, 0xbf06_8007, 0xbf85_0005, 0x8113_8113, 0xbf0a_8813, 0xbf85_ffde, 0xbe87_031b, 0xbf82_0001, 0x8807_881b, 0x7e28_0207, 0xbe8c_1f00, 0x800c_ff0c, 0x0002_7b7c, 0x820d_800d, 0xbe80_200c]),
        (0x2b358, 0x2b48c, &[0xf408_0302, 0xfa00_0380, 0xd54b_0011, 0x03c1_e115, 0xd54b_0013, 0x03c1_e113, 0xd54b_0014, 0x03c1_e114, 0x7e24_0d12, 0xbf8c_c07f, 0xf424_1506, 0xfa00_0408, 0xbf8c_c07f, 0x7e2a_0c54, 0x7e2c_0c55, 0xd54b_0013, 0x03c6_2715, 0xd54b_0014, 0x03c6_2915, 0xd54b_0011, 0x03c6_2316, 0x7e26_1113, 0x7e22_1111, 0x7e96_0513, 0x7e26_1114, 0x7e24_0511, 0x7e22_0f12, 0x7e34_0513, 0x7e36_0511, 0xf408_0302, 0xfa00_0640, 0x931b_541b, 0xbe88_0b84, 0xbe93_0380, 0x874c_8113, 0x814c_4c4b, 0xbf0b_4c54, 0xbf85_001b, 0x904d_8113, 0x874d_814d, 0x814d_4d1a, 0xbf0b_4d54, 0xbf85_0016, 0x904e_8213, 0x814e_4e12, 0xbf0b_4e55, 0xbf85_0012, 0x8807_4d4c, 0x8807_4e07, 0xbf04_8007, 0xbf85_000e, 0x8107_4c1b, 0x9307_5407, 0x8107_4d07, 0x9307_5507, 0x8107_4e07, 0x7e22_0207, 0xbf8c_c07f, 0xe000_2000, 0x8003_1111, 0xbf8c_3f70, 0x7e0e_0511, 0x8707_0807, 0xbf06_8007, 0xbf85_0005, 0x8113_8113, 0xbf0a_8813, 0xbf85_ffde, 0xbe87_0318, 0xbf82_0001, 0x8807_8818, 0x7e22_0207, 0xbe8c_1f00, 0x800c_ff0c, 0x0002_528c, 0x820d_800d, 0xbe80_200c]),
    ] },
    // CS_RTConstantCostShadowsTileClassificationNormalCones
    Fix { len: 12544, fnv1a: 0xb65c_23c4_01d0_60aa, at: &[
        (0x255c, 0x2564, &[0xbe82_04c1]),
        (0x25cc, 0x26d8, &[0x2c54_4c81, 0x3456_4c84, 0x7e5a_0317, 0xd4c2_0000, 0x0002_5481, 0xd501_002d, 0x0002_312d, 0xd4c2_0000, 0x0002_5482, 0xd501_002d, 0x0002_332d, 0xd4c2_0000, 0x0002_5483, 0xd501_002d, 0x0002_352d, 0xd4c2_0000, 0x0002_5484, 0xd501_002d, 0x0002_372d, 0xd4c2_0000, 0x0002_5485, 0xd501_002d, 0x0002_392d, 0xd4c2_0000, 0x0002_5486, 0xd501_002d, 0x0002_3b2d, 0xd4c2_0000, 0x0002_5487, 0xd501_002d, 0x0002_3d2d, 0x2c54_5b2b, 0xd483_0008, 0x0002_4c90, 0x4a4c_4c81, 0xd501_002a, 0x0021_ff2a, 0x0000_7bff, 0xd501_002c, 0x0021_ff2c, 0x34d6_bf95]),
        (0x271c, 0x275c, &[0xd404_0002, 0x0002_58ff, 0x3e80_0d1b, 0xd501_0029, 0x0009_1084, 0xd404_0002, 0x0002_58ff, 0x3f00_068e, 0xd501_002e, 0x000a_5282, 0xbefe_0404, 0x4a50_0728, 0x4a52_5502, 0xd406_0002, 0x0002_584e, 0x8a82_0802]),
    ] },
    // CS_UIOverlayAlphaCompensation
    Fix { len: 256, fnv1a: 0xfd98_614a_5020_d51d, at: &[
        (0x4c, 0x58, &[0xbf80_0000]),
    ] },
];

/// Reflections traced at the picture's size, the level Ultra of indirect light:
/// the programs that clean them up count with half of it in places. The temporal
/// resolves keep a cache of reflection texels for a group, 8 entries a row, which
/// reaches over a whole group of a picture twice as fine: it gets 16. The water's
/// last pass and the filters place a group's pixels for either size. At half size
/// they give what they did, but the caches take three times the group memory, so
/// they are for cards that trace rays ([`GROUP_BYTES`]).
#[rustfmt::skip]
const FULL_REFLECTIONS: [Fix; 8] = [
    // CS_TemporalResolve2_Water
    Fix { len: 78528, fnv1a: 0x50dd_1599_dd20_8467, at: &[
        (0x88, 0xe0, &[0x9007_814b, 0x8f08_8107, 0x9006_080a, 0x8111_c110, 0x8711_110a, 0x81e0_0781]),
        (0x1d0, 0x1d8, &[0x3402_1660, 0x3400_1460]),
        (0x11e8c, 0x11ea8, &[0x87ea_067e, 0x7e1c_0f0e, 0x7e1e_0f0f, 0xbf87_002b, 0x2c1c_1c81, 0x2c1e_1e81]),
        (0x12f7c, 0x12f80, &[0xbf82_0003]),
        (0x12f8c, 0x12fa4, &[0x4a0c_0081, 0x87ea_087e, 0xbf06_8060, 0xf020_1f08, 0x0000_0d00, 0xbf85_008c]),
    ] },
    // CS_SpatialFilter_Std
    Fix { len: 5504, fnv1a: 0x5760_82ff_a6c8_171c, at: &[
        (0x0, 0x28, &[0xbec0_0305, 0xbe85_0380, 0xbec1_0380, 0xbee0_0304, 0xbede_047e, 0xbedc_030a, 0xbedb_0380]),
        (0x64, 0x98, &[0x935d_0606, 0xbe89_035c, 0xbf82_000a, 0x815b_815b, 0xbf0a_5d5b, 0xbf84_0006, 0xbefe_045e, 0x3600_0087, 0x3602_0287, 0xbe84_0360, 0xbe85_0380, 0xbf82_ffe5, 0xbf81_0000]),
        (0x98, 0xc0, &[0x81e1_ff3a, 0x0080_0000, 0x81e2_ff3b, 0x0080_0000, 0xbf06_8206, 0x8561_8061, 0x8562_8062]),
        (0xcc, 0xd0, &[0x81da_0682]),
        (0xf0, 0x100, &[0xbe80_035b, 0x8106_c106, 0x8f03_0603, 0x8f02_0602]),
        (0x254, 0x270, &[0xd54b_0002, 0x0186_0e3a, 0xd54b_0003, 0x018a_103b, 0xbe83_0380, 0xf11c_0208, 0x0002_0202]),
        (0x29c, 0x2a0, &[0xbf82_ff74]),
        (0x13ac, 0x13bc, &[0x7d8a_0e80, 0xd501_000a, 0x01a9_e6f2, 0x0e1e_1517]),
        (0x13bc, 0x13d4, &[0xbf06_805a, 0xbf85_0031, 0x3610_0484, 0xbe80_047e, 0x7daa_0480, 0x7da4_1080]),
        (0x14a4, 0x14ac, &[0x3406_025a, 0x3404_005a]),
        (0x14dc, 0x14e0, &[0xbf82_fae4]),
    ] },
    // CS_SpatialFilter
    Fix { len: 14336, fnv1a: 0x0af3_8db4_05c5_9ec3, at: &[
        (0x0, 0x28, &[0xbecc_0305, 0xbe85_0380, 0xbecd_0380, 0xbee0_0304, 0xbede_047e, 0xbedc_030a, 0xbedb_0380]),
        (0x64, 0x98, &[0x935d_0606, 0xbe89_035c, 0xbf82_000a, 0x815b_815b, 0xbf0a_5d5b, 0xbf84_0006, 0xbefe_045e, 0x3600_0087, 0x3602_0287, 0xbe84_0360, 0xbe85_0380, 0xbf82_ffe5, 0xbf81_0000]),
        (0x98, 0xc0, &[0x81e1_ff46, 0x0080_0000, 0x81e2_ff47, 0x0080_0000, 0xbf06_8206, 0x8561_8061, 0x8562_8062]),
        (0xcc, 0xd0, &[0x81da_0682]),
        (0xf0, 0x100, &[0xbe80_035b, 0x8106_c106, 0x8f03_0603, 0x8f02_0602]),
        (0x260, 0x27c, &[0xd54b_0002, 0x0186_0e46, 0xd54b_0003, 0x018a_1047, 0xbe83_0380, 0xf11c_0208, 0x0002_0202]),
        (0x2a8, 0x2ac, &[0xbf82_ff71]),
        (0x363c, 0x364c, &[0x7d8a_1480, 0xd501_000a, 0x01a9_e6f2, 0x0e1e_1513]),
        (0x364c, 0x3664, &[0xbf06_805a, 0xbf85_0031, 0x3616_0484, 0xbe80_047e, 0x7daa_0480, 0x7da4_1680]),
        (0x3734, 0x373c, &[0x3406_025a, 0x3404_005a]),
        (0x376c, 0x3770, &[0xbf82_f240]),
    ] },
    // CS_TemporalResolve1_Alpha
    Fix { len: 9728, fnv1a: 0x4a91_3b36_d8c4_f41d, at: &[
        (0x2d0, 0x2d8, &[0x361c_0c8f, 0x2c1e_0c84]),
        (0x39c, 0x3a4, &[0xd746_000e, 0x043d_090e]),
        (0x470, 0x480, &[0xd834_0d04, 0x0000_0f15, 0x7da6_0cff, 0x0000_0080]),
        (0x8c8, 0x8d0, &[0xd746_0009, 0x0421_0907]),
        (0xa48, 0xa50, &[0xd747_001b, 0x0212_0f1b]),
        (0xab0, 0xab8, &[0xd8d8_0d04, 0x1e00_001e]),
        (0xb6c, 0xb74, &[0xd746_001e, 0x0421_091b]),
        (0xbd0, 0xbd8, &[0xd8d8_0d04, 0x1e00_001e]),
        (0xc98, 0xca0, &[0xd747_001c, 0x0212_0f1c]),
        (0xd00, 0xd08, &[0xd8d8_0d04, 0x1e00_001e]),
        (0xdd8, 0xde0, &[0x3434_2e84, 0x3432_3084]),
        (0x1008, 0x100c, &[0x343e_3e84]),
        (0x1020, 0x1028, &[0xd8d8_0d04, 0x1b00_001b]),
        (0x12b8, 0x12bc, &[0x343e_3e84]),
        (0x12d0, 0x12d8, &[0xd8d8_0d04, 0x1b00_001b]),
    ] },
    // CS_TemporalResolve1_Opaque_FrameStatistics
    Fix { len: 8512, fnv1a: 0x7e3c_ed6b_269c_dc97, at: &[
        (0x230, 0x238, &[0x3616_028f, 0x2c18_0284]),
        (0x330, 0x338, &[0xd746_000b, 0x0431_090b]),
        (0x400, 0x410, &[0xd834_0d04, 0x0000_0c13, 0x7da6_02ff, 0x0000_0080]),
        (0x5a0, 0x5a8, &[0xd746_0001, 0x0435_090c]),
        (0x710, 0x718, &[0xd747_0019, 0x0212_1807]),
        (0x770, 0x778, &[0xd8d8_0d04, 0x1e00_001e]),
        (0x840, 0x848, &[0xd8d8_0d04, 0x1e00_001e]),
        (0x910, 0x918, &[0xd8d8_0d04, 0x1e00_001e]),
        (0x9e0, 0x9e8, &[0xd8d8_0d04, 0x1e00_001e]),
        (0xab0, 0xab8, &[0xd8d8_0d04, 0x2000_0020]),
    ] },
    // CS_TemporalResolve1_Opaque
    Fix { len: 7168, fnv1a: 0x1b47_fc62_14f0_1eab, at: &[
        (0x220, 0x228, &[0x3616_108f, 0x2c18_1084]),
        (0x320, 0x328, &[0xd746_000b, 0x0431_090b]),
        (0x3f0, 0x400, &[0xd834_0d04, 0x0000_0c13, 0x7da6_10ff, 0x0000_0080]),
        (0x594, 0x59c, &[0xd746_0008, 0x041d_0906]),
        (0x700, 0x708, &[0xd747_001d, 0x0212_0c07]),
        (0x760, 0x768, &[0xd8d8_0d04, 0x2100_0021]),
        (0x830, 0x838, &[0xd8d8_0d04, 0x2100_0021]),
        (0x900, 0x908, &[0xd8d8_0d04, 0x2100_0021]),
        (0x9d0, 0x9d8, &[0xd8d8_0d04, 0x2100_0021]),
        (0xaa0, 0xaa8, &[0xd8d8_0d04, 0x2000_0020]),
    ] },
    // CS_TemporalResolve1_Water
    Fix { len: 6272, fnv1a: 0x9182_a516_b505_e2ab, at: &[
        (0x210, 0x218, &[0x3618_128f, 0x2c1a_1284]),
        (0x2b4, 0x2bc, &[0xd746_000c, 0x0435_090c]),
        (0x388, 0x398, &[0xd834_0d04, 0x0000_0d13, 0x7da6_12ff, 0x0000_0080]),
        (0x688, 0x690, &[0xd746_0006, 0x0425_0908]),
        (0x838, 0x840, &[0xd747_001d, 0x0212_1007]),
        (0x8a0, 0x8a8, &[0xd8d8_0d04, 0x2100_0021]),
        (0x978, 0x980, &[0xd8d8_0d04, 0x2100_0021]),
        (0xa50, 0xa58, &[0xd8d8_0d04, 0x2000_0020]),
        (0xad0, 0xad8, &[0xd747_001d, 0x0212_1007]),
        (0xb38, 0xb40, &[0xd8d8_0d04, 0x2100_0021]),
        (0xc10, 0xc18, &[0xd8d8_0d04, 0x2100_0021]),
        (0xce8, 0xcf0, &[0xd8d8_0d04, 0x2000_0020]),
    ] },
    // CS_TemporalResolve2_Opaque_FrameStatistics
    Fix { len: 8512, fnv1a: 0x425f_4f8e_ab8c_7578, at: &[
        (0x2a8, 0x2b0, &[0x3616_0e8f, 0x2c18_0e84]),
        (0x3a8, 0x3b0, &[0xd746_000b, 0x0431_090b]),
        (0x478, 0x488, &[0xd834_0d04, 0x0000_0c13, 0x7da6_0eff, 0x0000_0080]),
        (0x668, 0x670, &[0xd746_0006, 0x042d_090c]),
        (0x7e8, 0x7f0, &[0xd747_0027, 0x0212_180c]),
        (0x868, 0x870, &[0xd8d8_0d04, 0x2b00_002b]),
        (0x938, 0x940, &[0xd8d8_0d04, 0x2b00_002b]),
        (0xa08, 0xa10, &[0xd8d8_0d04, 0x2b00_002b]),
        (0xad8, 0xae0, &[0xd8d8_0d04, 0x2b00_002b]),
        (0xba4, 0xbac, &[0xd8d8_0d04, 0x2a00_002a]),
    ] },
];

/// Group memory of the wider caches, by the code's FNV-1a; the headers say 1,536.
const GROUP_BYTES: [(u64, u32); 5] = [
    (0x425f_4f8e_ab8c_7578, 4608),
    (0x4a91_3b36_d8c4_f41d, 4608),
    (0x7e3c_ed6b_269c_dc97, 4608),
    (0x1b47_fc62_14f0_1eab, 4608),
    (0x9182_a516_b505_e2ab, 4608),
];

/// Where the ten builds of the ped's cut-out tint start waiting for the earlier
/// waves over the same pixels, by their length.
const ORDERED_WAITS: [(usize, usize); 2] = [(12544, 0x2d3c), (13120, 0x2f94)];

/// The wave's place in the order, which the console puts into s18 and no host
/// has: wave 1 with none before it. Each `(offset, was, is)` from the start; the
/// second words are the literals of the first. With the exiting wave 1 the wait
/// would end after a round, were it ever entered.
const NOTHING_TO_WAIT_FOR: [(usize, u32, u32); 9] = [
    (0x00, 0x9381_ff12, 0xbe81_0380), // s1 = 0, the packer
    (0x04, 0x0002_001c, S_NOP),
    (0x10, 0x9382_ff12, 0xbe82_0381), // s2 = 1, its own number
    (0x14, 0x000a_0000, S_NOP),
    (0x28, 0x9385_ff12, 0xbe85_0380), // s5 = 0, the newest before it
    (0x2c, 0x000a_0010, S_NOP),
    (0x34, 0x9000_9f12, 0xbe80_0380), // s0 = 0, whether there is one
    (0x58, 0x8102_04ef, 0x8102_0481), // the exiting wave, 1
    (0x88, 0x8100_04ef, 0x8100_0481),
];

/// Where `words` waits in the order of the pixels' waves, in dwords.
fn ordered_wait(words: &[u32]) -> Option<usize> {
    let &(_, at) = ORDERED_WAITS.iter().find(|w| w.0 == words.len() * 4)?;
    NOTHING_TO_WAIT_FOR
        .iter()
        .all(|&(o, was, _)| words[(at + o) / 4] == was)
        .then_some(at / 4)
}

/// Group memory `words` needs in place of what its header says.
pub fn group_bytes(words: &[u32]) -> Option<u32> {
    let fix = fix_of(words).filter(|_| enabled())?;
    GROUP_BYTES.iter().find(|g| g.0 == fix.fnv1a).map(|g| g.1)
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_TITLE_FIXES").is_ok_and(|v| v.trim() == "0"))
}

fn fix_of(words: &[u32]) -> Option<&'static Fix> {
    let full = if crate::cache::traces_rays() {
        &FULL_REFLECTIONS[..]
    } else {
        &[]
    };
    let mut of_length = FIXES
        .iter()
        .chain(full)
        .filter(|f| f.len == words.len() * 4)
        .peekable();
    of_length.peek()?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let key = crate::water_tile::fnv1a_64(&bytes);
    of_length.find(|f| f.fnv1a == key)
}

/// The program as it is to be read: `words`, or its fixed form.
pub fn fixed(words: &[u32]) -> Cow<'_, [u32]> {
    if let Some(at) = ordered_wait(words).filter(|_| enabled()) {
        let mut out = words.to_vec();
        for (o, _, is) in NOTHING_TO_WAIT_FOR {
            out[at + o / 4] = is;
        }
        return Cow::Owned(out);
    }
    let Some(fix) = fix_of(words).filter(|_| enabled()) else {
        if enabled()
            && let Some(longer) = crate::title_inserts::fixed(words)
        {
            return Cow::Owned(longer);
        }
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
        None if enabled() && ordered_wait(words).is_some() => 0x7f1e_f1c5_0000_0002,
        None if enabled() && crate::title_inserts::listed(words) => 0x7f1e_f1c5_0000_0003,
        _ => 0,
    };
    let words_fix = match crate::early_reads::piece_of(words) {
        Some(_) => words_fix ^ 0x7f1e_f1c5_0000_0004,
        None => words_fix,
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
        for f in FIXES.iter().chain(&FULL_REFLECTIONS) {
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
        for f in FIXES.iter().chain(&FULL_REFLECTIONS) {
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

    #[test]
    fn the_cut_out_tint_waits_for_nothing() {
        for (len, at) in ORDERED_WAITS {
            let mut words = vec![S_NOP; len / 4];
            assert!(ordered_wait(&words).is_none());
            for (o, was, _) in NOTHING_TO_WAIT_FOR {
                words[(at + o) / 4] = was;
            }
            assert_eq!(ordered_wait(&words), Some(at / 4));
            assert_ne!(cache_salt(&words), 0);
            let out = fixed(&words);
            for (o, _, is) in NOTHING_TO_WAIT_FOR {
                assert_eq!(out[(at + o) / 4], is);
            }
            assert!(ordered_wait(&out).is_none());
        }
    }

    #[test]
    fn wider_caches_have_their_rows() {
        for (key, bytes) in GROUP_BYTES {
            assert!(FULL_REFLECTIONS.iter().any(|f| f.fnv1a == key));
            // the allocation's steps
            assert_eq!(bytes % 512, 0);
        }
    }
}
