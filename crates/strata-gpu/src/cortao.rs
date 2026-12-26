//! What `cortao.slang` reads and keeps: how open each pixel is to the light
//! around it, by circles that stop rays kept as bits.
//!
//! After CORTAO, Copyright (c) 2026 Daniel Isheden, MIT
//! (`THIRD_PARTY_NOTICES.md`).

const RAYS: usize = 16;
/// Ways to a side of the flat sphere, and sizes of a circle.
const WAYS: usize = 24;
const SIZES: usize = 16;
const TABLE_WORDS: u64 = (WAYS * WAYS * SIZES / 2) as u64;
/// How far off something still hides light, in metres.
pub(crate) const REACH: f32 = 1.5;

/// The passes of `cortao.slang` (its CORTAO_PASS).
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass {
    Depths = 0,
    Look = 1,
    Filter = 2,
}

/// How many it looks from of a `w` x `h` picture: every other pixel each way.
pub(crate) fn looked([w, h]: [u32; 2]) -> [u32; 2] {
    [w, h].map(|n| n.div_ceil(2))
}

/// Bytes of the store for a `w` x `h` picture: the table, the open share of
/// each looked from (filtered, then as found), and the packed depth.
pub(crate) fn store_bytes(size: [u32; 2]) -> u64 {
    let [w, h] = looked(size).map(u64::from);
    4 * (TABLE_WORDS + 3 * w * h)
}

/// The way of ray `i`: as many each way as a matte surface sees by it.
fn ray(i: usize) -> [f32; 3] {
    let turn = i as f32 * std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let r = ((i as f32 + 0.5) / RAYS as f32).sqrt();
    [turn.cos() * r, turn.sin() * r, (1.0 - r * r).sqrt()]
}

/// Which rays a circle stops, a bit each, for its way and size.
pub(crate) fn table() -> Vec<u8> {
    let mut out = vec![0u16; WAYS * WAYS * SIZES];
    let flat = |v: usize| (v as f32 + 0.5) / WAYS as f32 * 2.0 - 1.0;
    for (size, layer) in out.chunks_exact_mut(WAYS * WAYS).enumerate() {
        let radius = std::f32::consts::SQRT_2 * (size as f32 + 0.5) / SIZES as f32;
        let edge = 1.0 - 0.5 * radius * radius;
        let mut nearest = [(0usize, -1f32); RAYS];
        for (at, bits) in layer.iter_mut().enumerate() {
            let e = [flat(at % WAYS), flat(at / WAYS)];
            let z = (1.0 - e[0] * e[0] - e[1] * e[1]).max(0.0);
            let way = [e[0] * 2.0 * z.sqrt(), e[1] * 2.0 * z.sqrt(), 2.0 * z - 1.0];
            if z == 0.0 {
                continue;
            }
            for (i, near) in nearest.iter_mut().enumerate() {
                let r = ray(i);
                let cos = way[0] * r[0] + way[1] * r[1] + way[2] * r[2];
                if cos > near.1 {
                    *near = (at, cos);
                }
                *bits |= u16::from(cos > edge) << i;
            }
        }
        // A circle too small to reach the middle of a cell still stops the ray
        // it is on.
        for (i, (at, _)) in nearest.into_iter().enumerate() {
            layer[at] |= 1 << i;
        }
    }
    out.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn larger_circles_stop_more_rays_and_the_largest_half_of_them() {
        let t: Vec<u16> = table()
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(t.len() as u64, 2 * TABLE_WORDS);
        let middle = WAYS / 2 * WAYS + WAYS / 2;
        let bits = |size: usize| t[size * WAYS * WAYS + middle];
        for s in 1..SIZES {
            assert_eq!(bits(s) & bits(s - 1), bits(s - 1), "size {s}");
        }
        // Straight ahead and a quarter turn wide: all but the flattest.
        assert!(bits(SIZES - 1).count_ones() >= 14);
        for layer in t.chunks_exact(WAYS * WAYS) {
            assert_eq!(layer.iter().fold(0, |a, b| a | b), u16::MAX);
        }
    }

    #[test]
    fn the_rays_are_spread_as_a_matte_surface_sees() {
        // The mean height of a cosine's rays is two thirds.
        let mean = (0..RAYS).map(|i| ray(i)[2]).sum::<f32>() / RAYS as f32;
        assert!((mean - 2.0 / 3.0).abs() < 0.01, "{mean}");
    }

    #[test]
    fn the_store_holds_an_odd_picture() {
        assert_eq!(looked([1281, 719]), [641, 360]);
        assert_eq!(store_bytes([3, 4]), 4 * (TABLE_WORDS + 3 * 4));
    }
}
