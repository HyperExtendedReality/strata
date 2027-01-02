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
//! - Ray jobs. Traced lights and reflections sort the rays of each large tile into
//!   eight bins and hand them on as jobs of up to 32 rays. Each lane took a tile
//!   and wrote its jobs one by one, up to thousands, while the lanes without a
//!   tile waited. Now the wave takes the tiles one behind the other and writes 64
//!   jobs at once: the same words at the same places.
//! - The hair's search and shapes, and one fill: `title_hair`.
//!
//! GPL-3.0-or-later.

use crate::alu::ValuOp;
use crate::rdna2::{self, DecodedInst, Inst, Operand};
use crate::title_hair::{self, Link, ONE_FILL, SEARCH, SOLVES};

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

/// `CS_GenerateRayBinOffsets`, of the lights and of the reflections.
const RAY_JOBS: [(usize, u64); 2] = [(2304, 0x7f00_466b_bd98_d31e), (2240, 0xedbd_42bf_79d8_3ce8)];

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

/// Each place where a bin's jobs are written: a loop in which a lane goes through
/// its own. `v6` are its jobs, `v7` is the place of its first.
fn ray_jobs(words: &[u32], p: &[DecodedInst]) -> Option<Vec<Insert>> {
    const EXEC: u8 = 126;
    const ALL: u32 = 0xc1;
    /// Not named by the two programs.
    const LANE: u32 = 28;
    const LAST: u32 = 29;
    let sop1 = |op: u32, to: u32, from: u32| 0xbe80_0000 | to << 16 | op << 8 | from;
    let add_scalar = |to: u32, a: u32, b: u32| 0x8100_0000 | to << 16 | b << 8 | a;
    let add = |to: u32, a: u32, v: u32| 0x4a00_0000 | to << 17 | v << 9 | a;
    let mut out = Vec::new();
    for (n, i) in p.iter().enumerate() {
        // s_mov_b64 s[20:21], exec, and the same into s[22:23]
        if words[i.pc] != sop1(4, 20, 126) || words.get(i.pc + 1) != Some(&sop1(4, 22, 126)) {
            continue;
        }
        let end = p[n..].iter().take(24).position(|i| {
            matches!(i.inst, Inst::SCBranchScc { on_one: true, target_dw } if target_dw > p[n].pc && target_dw < i.pc)
        })? + n;
        let of = |at: usize| &words[p[at].pc..p[at].pc + p[at].len_dw];
        let (mut ray, mut word, mut store) = (None, None, None);
        for at in n..end {
            match p[at].inst {
                // The first ray: of the job in the bin, of the bin, of the tile.
                Inst::Valu {
                    op: ValuOp::Add3U32,
                    dst: 11,
                    src: [Operand::Sgpr(24), Operand::Vgpr(19), Operand::Vgpr(v)],
                    ..
                } => ray = Some(u32::from(v)),
                Inst::Valu {
                    op: ValuOp::AndOrB32,
                    dst: 11,
                    src:
                        [
                            Operand::Vgpr(11),
                            Operand::Literal(0x7ff_ffff),
                            Operand::Vgpr(12),
                        ],
                    ..
                } => word = Some(of(at)),
                Inst::BufferStore {
                    vdata: 11,
                    vaddr: 15,
                    ..
                } => store = Some(of(at)),
                _ => {}
            }
        }
        let (ray, word, store) = (ray?, word?, store?);
        let lane_of = |to: u32, v: u32| [0xd760_0000 | to, (256 + v) | LANE << 9];
        let mut new = vec![
            sop1(4, 20, EXEC.into()),
            sop1(4, EXEC.into(), ALL),
            // v1: the lane's number
            0xd765_0001,
            ALL | 0x80 << 9,
            0xd766_0001,
            ALL | (256 + 1) << 9,
        ];
        // The next tile: its jobs, the place of the first, its first ray, the last word.
        let tile = new.len();
        new.push(sop1(0x14, LANE, 20));
        new.extend(
            [(22, 6), (23, 7), (24, 19), (LAST, ray), (25, 10)]
                .into_iter()
                .flat_map(|(to, v)| lane_of(to, v)),
        );
        new.extend([
            add_scalar(24, 24, LAST),
            sop1(0x1c, 20, LANE),
            add_scalar(LAST, 22, ALL),
            sop1(3, 27, 0x80),
        ]);
        // 64 jobs.
        let jobs = new.len();
        new.extend([
            add(15, 27, 1),
            0x7da8_0000 | 15 << 9 | 22,       // v_cmpx_gt_u32 s22, v15
            0x3400_0085 | 11 << 17 | 15 << 9, // v_lshlrev_b32 v11, 5, v15
            add(11, 24, 11),
            0x7d84_0000 | 15 << 9 | LAST, // v_cmp_eq_u32 vcc, last, v15
            vop1(1, 14, 25),
            0x0200_0080 | 12 << 17 | 14 << 9, // v_cndmask_b32 v12, 0, v14
        ]);
        new.extend(word);
        new.extend([12, 13, 14].map(|v| vop1(1, v, 256 + 11)));
        new.push(add(15, 23, 15));
        new.extend(store);
        new.extend([
            sop1(4, EXEC.into(), ALL),
            add_scalar(27, 27, 0xc0),
            0xbf0a_0000 | 22 << 8 | 27, // s_cmp_lt_u32
        ]);
        let back =
            |from: usize, to: usize| 0xbf85_0000 | u32::from((to as i16 - from as i16 - 1) as u16);
        new.push(back(new.len(), jobs));
        new.push(0xbf13_8014); // s_cmp_lg_u64 s[20:21], 0
        new.push(back(new.len(), tile));
        out.push((i.pc, new, true));
        out.extend(p[n + 1..=end].iter().map(|i| (i.pc, vec![], true)));
    }
    (!out.is_empty()).then_some(out)
}

/// `words` with `inserts`, or `None` where a branch or an address cannot follow.
/// `links` are the branches of what is put in to instructions of the title's.
fn insert(
    words: &[u32],
    p: &[DecodedInst],
    mut inserts: Vec<Insert>,
    links: &[Link],
) -> Option<Vec<u32>> {
    inserts.sort_by_key(|i| i.0);
    let mut out = Vec::with_capacity(words.len() + 32);
    // Where a branch to each old dword goes, which is in front of what was put there.
    let mut moved = vec![usize::MAX; words.len() + 1];
    let mut gone = vec![false; p.len()];
    let mut far = Vec::with_capacity(links.len());
    let (mut own, mut left) = (Vec::with_capacity(p.len()), inserts.iter().peekable());
    for (n, i) in p.iter().enumerate() {
        moved[i.pc] = out.len();
        let mut stays = true;
        while let Some((_, new, instead)) = left.next_if(|n| n.0 == i.pc) {
            let here = links.iter().filter(|l| l.0 == i.pc);
            far.extend(here.map(|l| (out.len() + l.1, l.2)));
            out.extend(new);
            stays &= !instead;
        }
        gone[n] = !stays;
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
    for (n, i) in p.iter().enumerate().filter(|(n, _)| !gone[*n]) {
        if let Some(to) = rdna2::branch_target(&i.inst) {
            far.push((own[n], to));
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
    for (at, to) in far {
        let to = *moved.get(to).filter(|&&t| t != usize::MAX)?;
        let by = i16::try_from(to as isize - at as isize - 1).ok()?;
        out[at] = out[at] & 0xffff_0000 | u32::from(by as u16);
    }
    Some(out)
}

fn which(words: &[u32]) -> Option<(usize, u64)> {
    let len = words.len() * 4;
    let listed = || {
        let hair = SOLVES.iter().map(|s| &s.key).chain([&SEARCH, &ONE_FILL]);
        LAMP_TILES
            .iter()
            .chain([&DROP_FADE])
            .chain(&RAY_JOBS)
            .chain(hair)
    };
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
    let pieces = if key == SEARCH {
        Some(title_hair::search())
    } else if key == ONE_FILL {
        Some(title_hair::one_fill(words))
    } else {
        SOLVES.iter().find(|s| s.key == key).map(title_hair::shapes)
    };
    if let Some((pieces, links)) = pieces {
        let mut inserts = Vec::new();
        for (at, new, gone) in pieces {
            inserts.push((at, new, false));
            let gone = p.iter().filter(|i| gone.contains(&i.pc));
            inserts.extend(gone.map(|i| (i.pc, vec![], true)));
        }
        return insert(words, &p, inserts, &links);
    }
    let inserts = if key == DROP_FADE {
        drop_fade(&p)
    } else if RAY_JOBS.contains(&key) {
        ray_jobs(words, &p)
    } else {
        lamp_tiles(&p)
    }?;
    insert(words, &p, inserts, &[])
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
            &[],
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

    /// A loop like the one in the title's programs: a lane writes its own jobs.
    #[test]
    fn the_wave_writes_the_jobs_of_a_lane() {
        let words = [
            0xbe94_047e, // s_mov_b64 s[20:21], exec
            0xbe96_047e, // s_mov_b64 s[22:23], exec
            0x8f18_851b, // s_lshl_b32 s24, s27, 5
            0xd76d_000b, // v_add3_u32 v11, s24, v19, v4
            0x0412_2618,
            0x811b_811b, // s_add_i32 s27, s27, 1
            0xd771_000b, // v_and_or_b32 v11, v11, 0x7ffffff, v12
            0x0431_fe0b + 0x100,
            0x07ff_ffff,
            0xe01c_2000, // buffer_store_format_xyzw v[11:14], v15, s[4:7]
            0x8001_0b0f,
            0xbf85_fff6, // s_cbranch_scc1, back to the shift
            0xbe92_047e, // s_mov_b64 s[18:19], exec
            0xbf81_0000, // s_endpgm
        ];
        let p = rdna2::decode_program(&words).unwrap();
        let made = ray_jobs(&words, &p).expect("the loop");
        let gone: Vec<usize> = made.iter().filter(|i| i.2).map(|i| i.0).collect();
        assert_eq!((gone.first(), gone.last()), (Some(&0), Some(&11)));
        let new = rdna2::decode_program(&made[0].1).unwrap();
        // Both loops go back to an instruction of the piece: 64 jobs, a tile.
        let back: Vec<usize> = new
            .iter()
            .filter_map(|i| rdna2::branch_target(&i.inst))
            .collect();
        assert_eq!(back.len(), 2);
        assert!(back[1] < back[0] && back.iter().all(|t| new.iter().any(|i| i.pc == *t)));
        assert!(
            new.iter()
                .any(|i| matches!(i.inst, Inst::BufferStore { srsrc: 4, .. }))
        );
        assert!(
            ray_jobs(
                &[0xbf81_0000],
                &rdna2::decode_program(&[0xbf81_0000]).unwrap()
            )
            .is_none()
        );
    }

    #[test]
    fn other_programs_of_the_same_length_stay() {
        for (len, _) in LAMP_TILES.into_iter().chain([DROP_FADE]).chain(RAY_JOBS) {
            assert!(fixed(&vec![0xbf80_0000; len / 4]).is_none());
        }
    }
}
