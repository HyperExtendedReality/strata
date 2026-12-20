//! Strata's tiled addressing against TuxBox's `runtime/xg-layout` equations
//! (Apache-2.0; carried by the XSEmu sibling as `formats/xg_layout`) and the
//! element offsets the console's own XG library reported there.

use std::collections::HashSet;
use strata_formats::texture::*;

fn layout(sw: u32, eb: u32, w: u32, h: u32, slices: u32, mips: u32) -> SurfaceLayout {
    SurfaceLayout::compute(&SurfaceDesc {
        dimension: Dimension::Tex2d,
        width: w,
        height: h,
        depth: slices,
        mips,
        element_bytes: eb,
        block_dim: 1,
        samples: 1,
        swizzle: Swizzle(sw),
    })
    .unwrap()
}

fn scatter(v: u32, pos: &[u8]) -> u32 {
    pos.iter()
        .enumerate()
        .map(|(i, &p)| ((v >> i) & 1) << p)
        .sum()
}

/// TuxBox `element_offset_for_hardware`, 64 KiB S/D/S_T/D_T body levels.
fn reference_64k(sw: u32, eb: u32, pitch: u32, x: u32, y: u32) -> u64 {
    let table = if sw == 9 { 17 } else { sw };
    let (xb, yb): (&[u8], &[u8]) = match (eb, table) {
        (1, 17) => (&[0, 1, 2, 3, 9, 11, 13, 15], &[4, 5, 6, 7, 8, 10, 12, 14]),
        (1, _) => (&[0, 1, 2, 6, 9, 11, 13, 15], &[4, 3, 5, 7, 8, 10, 12, 14]),
        (2, _) => (&[1, 2, 3, 7, 9, 11, 13, 15], &[4, 5, 6, 8, 10, 12, 14]),
        (4, 17) => (&[2, 3, 7, 9, 11, 13, 15], &[4, 5, 6, 8, 10, 12, 14]),
        (4, _) => (&[2, 3, 6, 9, 11, 13, 15], &[4, 5, 7, 8, 10, 12, 14]),
        (8, 17) => (&[3, 6, 7, 9, 11, 13, 15], &[4, 5, 8, 10, 12, 14]),
        (8, _) => (&[3, 5, 6, 9, 11, 13, 15], &[4, 7, 8, 10, 12, 14]),
        (16, 17) => (&[6, 7, 9, 11, 13, 15], &[4, 5, 8, 10, 12, 14]),
        (16, _) => (&[4, 6, 9, 11, 13, 15], &[5, 7, 8, 10, 12, 14]),
        _ => unreachable!(),
    };
    let tile = (y >> yb.len()) * (pitch >> xb.len()) + (x >> xb.len());
    let mut inner = scatter(x, xb) | scatter(y, yb);
    if matches!(sw, 17 | 18) {
        inner ^= ((inner & 0x2000) >> 1) | ((inner & 0x4000) >> 3) | ((inner & 0x8000) >> 5);
    }
    u64::from(tile) * 65536 + u64::from(inner)
}

#[test]
fn standard_display_and_t_64k_levels_match_the_reference() {
    for sw in [9u32, 10, 17, 18] {
        for eb in [1u32, 2, 4, 8, 16] {
            let l = layout(sw, eb, 512, 512, 1, 1);
            assert!(l.addressable(), "sw {sw} eb {eb}");
            let m = &l.mips[0];
            for y in 0..m.height {
                for x in 0..m.width {
                    let at = l.element_offset(0, 0, x, y, 0).unwrap() - m.offset;
                    assert_eq!(
                        at,
                        reference_64k(sw, eb, m.pitch, x, y),
                        "sw {sw} eb {eb} ({x},{y})"
                    );
                }
            }
        }
    }
}

#[test]
fn r_x_matches_the_series_x_render_pipe_equation() {
    let l = layout(27, 4, 256, 256, 1, 1);
    for y in 0..256 {
        for x in 0..256 {
            assert_eq!(
                l.element_offset(0, 0, x, y, 0),
                Some(RenderPipeConfig::Pipes32Packers8.offset(x as usize, y as usize) as u64),
                "({x},{y})"
            );
        }
    }
}

#[test]
fn r_x_packed_tail_matches_the_consoles_offsets() {
    // A 128x64 R8 chain of three levels packs every level into the tail;
    // (level, x, y, offset) as the console's XG answered (version 3).
    let l = layout(27, 1, 128, 64, 1, 3);
    assert!(l.addressable());
    assert_eq!(l.first_tail_mip, 0);
    let cases: [(u32, u32, u32, u64); 15] = [
        (0, 0, 0, 16640),
        (0, 1, 0, 16641),
        (0, 0, 1, 16656),
        (0, 16, 0, 17152),
        (0, 0, 16, 16896),
        (0, 64, 32, 20736),
        (0, 127, 63, 22783),
        (1, 0, 0, 33024),
        (1, 16, 0, 33536),
        (1, 0, 16, 33280),
        (1, 63, 31, 35071),
        (2, 0, 0, 5120),
        (2, 16, 0, 5632),
        (2, 16, 8, 5760),
        (2, 31, 15, 5887),
    ];
    for (mip, x, y, offset) in cases {
        assert_eq!(
            l.element_offset(mip, 0, x, y, 0),
            Some(offset),
            "level {mip} ({x},{y})"
        );
    }
}

#[test]
fn x_mode_offsets_are_distinct_and_inside_the_surface() {
    for sw in [17u32, 18, 27] {
        for eb in [1u32, 2, 4, 8, 16] {
            let l = layout(sw, eb, 300, 200, 3, 9);
            let mut seen = HashSet::new();
            for slice in 0..3 {
                for (mip, m) in l.mips.iter().enumerate() {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let at = l.element_offset(mip as u32, slice, x, y, 0).unwrap();
                            assert!(at % u64::from(eb) == 0, "sw {sw} eb {eb}");
                            assert!(at + u64::from(eb) <= l.total_size, "sw {sw} eb {eb}");
                            assert!(
                                seen.insert(at),
                                "sw {sw} eb {eb} mip {mip} ({x},{y}) {slice}"
                            );
                        }
                    }
                }
            }
        }
    }
}
