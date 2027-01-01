//! Fixes for single programs of the title that need more room than what they
//! replace: instructions are put between its own, and every branch and every
//! address of a table behind the code is set again.
//!
//! - Lamp tiles. The picture is cut into tiles of 32 by 32 pixels, each with a
//!   list of its lamps. The program that makes the lists took a tile's edges as
//!   shares of the whole number of tiles, and the fog that reads them finds its
//!   tile the same way. 720 lines are 22.5 tiles and the title makes 23, so the
//!   edges lay up to 16 lines above the tile's own: small and far lamps were
//!   left out of tiles that they light, towards the bottom of the picture. All
//!   other readers find their tile by the pixel over 32. Both take the picture's
//!   size over the tile's side now, the same number to the bit where it divides.
//! - Drop fade. The drops on what is wet fade by a factor or by one step of 8
//!   bits, whichever takes more, so at a factor of 1, which says that nothing
//!   is to fade in this frame, a step went all the same.
//!
//! GPL-3.0-or-later.

use crate::rdna2::{self, DecodedInst, Inst, Operand};

/// One step of 8 bits less.
const STEP: u32 = 0xbb80_8081;

/// `(length, FNV-1a)` of the code. `CS_Accumulate` of the wet surfaces.
const DROP_FADE: (usize, u64) = (2560, 0x6829_b0b0_98e5_beb6);
/// `ps_light_proxy_conservative`, which makes the lists, then
/// `CS_ClassifyRayTiles` and the 33 `CS_GatherRaymarchedLocalLights` by length.
#[rustfmt::skip]
const LAMP_TILES: [(usize, u64); 35] = [
    (47232, 0xe7e7_54db_dba2_9163),
    (2240, 0x6247_0b1a_1608_c3b9),
    (34368, 0x8a92_c624_cfb7_2a54),
    (34368, 0xa3cd_b3b5_bf67_a8a4),
    (34752, 0x84a7_7a56_fc0e_716a),
    (34752, 0x885b_9421_555d_80b8),
    (35008, 0x6dac_e0ff_32c4_a44d),
    (35008, 0xf2e9_1d9e_817b_9d68),
    (35264, 0xbbf9_afdd_e819_1c88),
    (35264, 0xc2af_c5a4_c1d3_bdd4),
    (36096, 0x02cd_bb58_47dc_36a1),
    (36096, 0xbdc1_9055_5856_c1e7),
    (36352, 0x0211_9602_143c_1382),
    (36352, 0x95e7_27c3_90bb_d195),
    (36608, 0xa76c_586b_15bc_44b1),
    (36608, 0xbebd_5d32_9b4b_0ecd),
    (36864, 0x8ae4_c673_fdca_7cd5),
    (36864, 0xc68a_8900_be2c_d7fc),
    (38080, 0x2437_0ff7_6d98_9896),
    (38080, 0x9b44_23fd_76cb_224f),
    (38336, 0x6243_fdb4_aa53_a26c),
    (38336, 0xfc7e_9704_0eb9_2da7),
    (38592, 0x0dbc_d6b7_33c7_0816),
    (38592, 0x35a5_bc46_060c_73df),
    (38912, 0x00b8_1f7e_b513_ed75),
    (38912, 0x8ae2_5e32_90bd_b9c0),
    (39616, 0xc94b_780c_a7b9_3209),
    (39616, 0xd8f0_2dec_dea8_cef3),
    (39936, 0x0ab1_c8a6_be30_86fc),
    (39936, 0xf7a4_5fb3_bb0f_2be8),
    (40256, 0x171e_0d2f_810e_6c7e),
    (40256, 0xc2ab_990e_11e4_74bd),
    (40448, 0xc518_c4ea_6754_063d),
    (40512, 0x7e38_249b_5c30_404a),
    (40512, 0xd8c5_4a75_7681_df8a),
];

/// Scalar registers that none of these programs names: a pair, and one.
const FREE: [u32; 2] = [100, 102];

/// What goes in front of the instruction at `.0`; the last says whether that one goes.
type Insert = (usize, Vec<u32>, bool);

fn buffer_load(two: bool, to: u32, from: u8, byte: u32) -> [u32; 2] {
    let op = if two { 0xf424_0000 } else { 0xf420_0000 };
    [op | to << 6 | u32::from(from) / 2, 0xfa00_0000 | byte]
}

fn vop1(op: u32, to: u8, from: u32) -> u32 {
    0x7e00_0000 | u32::from(to) << 17 | op << 9 | from
}

/// The tiles as a number with its fraction: the size over the side.
fn lamp_tiles(p: &[DecodedInst]) -> Option<Vec<Insert>> {
    let load = |i: &DecodedInst, byte: u32| match i.inst {
        Inst::SBufferLoadDword {
            dst,
            srsrc,
            offset,
            soffset: None,
            ..
        } if offset as u32 == byte => Some((dst, srsrc)),
        _ => None,
    };
    // The view's record gives the rays: three rows from byte 16, 28 and 40.
    let (view_at, view) = p.iter().find_map(|i| {
        let (_, from) = load(i, 28)?;
        let rows = [16, 40].map(|b| p.iter().any(|i| load(i, b).is_some_and(|l| l.1 == from)));
        (rows == [true; 2]).then_some((i.pc, from))
    })?;
    let at = p.iter().position(|i| load(i, 1292).is_some())?;
    let (tiles, picture) = load(&p[at], 1292)?;
    let mut out = vec![
        (
            view_at,
            buffer_load(true, FREE[0], view, 68).to_vec(),
            false,
        ),
        (
            p[at].pc,
            buffer_load(false, FREE[1], picture, 1304).to_vec(),
            false,
        ),
    ];
    for n in 0..2 {
        let (pc, to) = p[at..].iter().take(60).find_map(|i| match i.inst {
            Inst::VCvtF32U32 {
                dst,
                src0: Operand::Sgpr(s),
            } if s == tiles + n => Some((i.pc, dst)),
            _ => None,
        })?;
        out.push((
            pc,
            vec![
                // v_cvt_f32_u32, v_rcp_f32, v_mul_f32
                vop1(6, to, FREE[1]),
                vop1(0x2a, to, 256 + u32::from(to)),
                0x1000_0000 | u32::from(to) << 17 | u32::from(to) << 9 | (FREE[0] + u32::from(n)),
            ],
            true,
        ));
    }
    Some(out)
}

/// A factor of 1 takes no step.
fn drop_fade(p: &[DecodedInst]) -> Option<Vec<Insert>> {
    let mut out = Vec::new();
    for (n, i) in p.iter().enumerate() {
        let Inst::VAddF32 {
            dst,
            src0: Operand::Literal(STEP),
            src1: Operand::Vgpr(there),
        } = i.inst
        else {
            continue;
        };
        // The factor: the scalar that the same value is multiplied with next.
        let by = p[n + 1..].iter().take(4).find_map(|i| match i.inst {
            Inst::VMulF32 {
                src0: Operand::Sgpr(s),
                src1: Operand::Vgpr(v),
                ..
            } if v == there => Some(u32::from(s)),
            _ => None,
        })?;
        out.push((
            i.pc,
            vec![
                // s_cmp_ge_i32 by, 1.0: no factor is below 0
                0xbf03_0000 | 0xf2 << 8 | by,
                // s_cselect_b32 step, 0, -1/255
                0x8500_0000 | FREE[1] << 16 | 0xff << 8 | 0x80,
                STEP,
                0x0600_0000 | u32::from(dst) << 17 | u32::from(there) << 9 | FREE[1],
            ],
            true,
        ));
    }
    (out.len() == 4).then_some(out)
}

/// `words` with `inserts`, or `None` where a branch or an address cannot follow.
fn insert(words: &[u32], p: &[DecodedInst], mut inserts: Vec<Insert>) -> Option<Vec<u32>> {
    inserts.sort_by_key(|i| i.0);
    let mut out = Vec::with_capacity(words.len() + 32);
    // Where a branch to each old dword goes, which is in front of what was put there.
    let mut moved = vec![usize::MAX; words.len() + 1];
    let (mut own, mut left) = (Vec::with_capacity(p.len()), inserts.iter().peekable());
    for i in p {
        moved[i.pc] = out.len();
        let mut stays = true;
        while let Some((_, new, instead)) = left.next_if(|n| n.0 == i.pc) {
            out.extend(new);
            stays &= !instead;
        }
        own.push(out.len());
        if stays {
            out.extend(&words[i.pc..i.pc + i.len_dw]);
        }
    }
    if left.peek().is_some() {
        return None;
    }
    let end = p.last()?;
    let data = matches!(end.inst, Inst::ConstData { .. }).then_some((end.pc, moved[end.pc]))?;
    for (n, i) in p.iter().enumerate() {
        if let Some(to) = rdna2::branch_target(&i.inst) {
            let to = *moved.get(to).filter(|&&t| t != usize::MAX)?;
            let by = i16::try_from(to as isize - own[n] as isize - 1).ok()?;
            out[own[n]] = out[own[n]] & 0xffff_0000 | u32::from(by as u16);
        }
        if let Inst::SGetPc { dst, .. } = i.inst {
            // Its low half plus the way to a table behind the code.
            let (k, add) = p[n + 1..].iter().enumerate().take(4).find(|(_, i)| {
                matches!(i.inst, Inst::SAddU32 { src0: Operand::Sgpr(s), src1: Operand::Literal(_), .. } if s == dst)
            })?;
            let Inst::SAddU32 {
                src1: Operand::Literal(way),
                ..
            } = add.inst
            else {
                return None;
            };
            let to = (i.pc + 1) * 4 + way as usize;
            let behind = to.checked_sub(data.0 * 4)?;
            out[own[n + 1 + k] + 1] = (data.1 * 4 + behind - (own[n] + 1) * 4) as u32;
        }
    }
    Some(out)
}

fn which(words: &[u32]) -> Option<(usize, u64)> {
    let len = words.len() * 4;
    let listed = || LAMP_TILES.iter().chain([&DROP_FADE]);
    if !listed().any(|k| k.0 == len) {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let key = (len, crate::water_tile::fnv1a_64(&bytes));
    listed().find(|k| **k == key).copied()
}

/// Whether the program is one of these.
pub(crate) fn listed(words: &[u32]) -> bool {
    which(words).is_some()
}

/// The fixed program, if `words` is one of these.
pub(crate) fn fixed(words: &[u32]) -> Option<Vec<u32>> {
    let key = which(words)?;
    let p = rdna2::decode_program(words).ok()?;
    let inserts = if key == DROP_FADE {
        drop_fade(&p)
    } else {
        lamp_tiles(&p)
    }?;
    insert(words, &p, inserts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branches_and_tables_follow_what_is_put_in() {
        let words = [
            0xbe80_1f00, // s_getpc_b64 s[0:1]
            0x8000_ff00, // s_add_u32 s0, s0, literal
            24,
            0xbf84_0001, // s_cbranch_scc0 +1
            0x7e00_0280, // v_mov_b32 v0, 0
            0x7e02_0280, // v_mov_b32 v1, 0
            0xbf81_0000, // s_endpgm
            7,
        ];
        let p = rdna2::decode_program(&words).unwrap();
        let out = insert(
            &words,
            &p,
            vec![
                (4, vec![0xbf80_0000; 2], false),
                (5, vec![0xbf80_0000; 3], true),
            ],
        )
        .unwrap();
        let q = rdna2::decode_program(&out).unwrap();
        let target = q.iter().find_map(|i| rdna2::branch_target(&i.inst));
        // To the front of what stands for the old target.
        assert_eq!(target, Some(7));
        assert_eq!(out.len(), words.len() + 4);
        assert_eq!((out[2] as usize + 4) / 4, out.len() - 1);
        assert_eq!(out.last(), Some(&7));
    }

    #[test]
    fn other_programs_of_the_same_length_stay() {
        for (len, _) in LAMP_TILES.into_iter().chain([DROP_FADE]) {
            assert!(fixed(&vec![0xbf80_0000; len / 4]).is_none());
        }
    }
}
