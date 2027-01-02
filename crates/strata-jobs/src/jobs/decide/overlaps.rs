use crate::jobs::image::{over, unchanged};
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering};

type Overlap = unsafe extern "win64" fn(*const Shape, *const __m128, *const __m128) -> u8;

const SLACK: f32 = f32::from_bits(0x3b44_9ba6);
const EDGE: f32 = f32::from_bits(0x3c23_d70a);
const THIN: f32 = f32::from_bits(0x3586_37bd);
const YXX: i32 = 0b00_00_00_01;
const ZZY: i32 = 0b00_01_10_10;
const YZX: i32 = 0xc9;
const ZXY: i32 = 0xd2;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

#[repr(C, align(16))]
struct Shape {
    rows: [__m128; 8],
    kind: u32,
}

const _: () = assert!(std::mem::offset_of!(Shape, kind) == 0x80);

macro_rules! lanes {
    ($from:expr, $order:expr) => {{
        let from = $from;
        _mm_shuffle_ps::<{ $order }>(from, from)
    }};
}

macro_rules! lane {
    ($from:expr, $lane:literal) => {
        lanes!($from, $lane * 0x55)
    };
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn size(value: __m128) -> __m128 {
    _mm_andnot_ps(_mm_set1_ps(-0.0), value)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn none(apart: __m128) -> bool {
    _mm_movemask_ps(apart) & 7 == 0
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn all(within: __m128) -> bool {
    _mm_movemask_ps(within) & 7 == 7
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn across([a, b, c]: [__m128; 3], [x, y, z]: [__m128; 3]) -> __m128 {
    _mm_add_ps(
        _mm_add_ps(_mm_mul_ps(a, x), _mm_mul_ps(b, y)),
        _mm_mul_ps(c, z),
    )
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn turned_over([x, y, z]: [__m128; 3]) -> [__m128; 3] {
    let low = _mm_unpacklo_ps(x, y);
    let high = _mm_unpackhi_ps(x, y);
    [
        _mm_shuffle_ps::<0b00_00_01_00>(low, z),
        _mm_shuffle_ps::<0b01_01_11_10>(low, z),
        _mm_shuffle_ps::<0b10_10_01_00>(high, z),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn ring(half: __m128, of: __m128) -> __m128 {
    _mm_fmadd_ps(
        lanes!(half, YXX),
        lanes!(of, ZZY),
        _mm_mul_ps(lanes!(half, ZZY), lanes!(of, YXX)),
    )
}

#[target_feature(enable = "avx2,fma")]
unsafe extern "win64" fn block(
    shape: *const Shape,
    middle: *const __m128,
    half: *const __m128,
) -> u8 {
    unsafe {
        let [a, b, c, place, reach, ..] = &(*shape).rows;
        let axes = [*a, *b, *c];
        let half = *half;
        let away = _mm_sub_ps(*place, *middle);
        let reach = _mm_add_ps(_mm_set1_ps(SLACK), *reach);
        let bare = axes.map(|axis| size(axis));
        let own = across(
            [lane!(away, 0), lane!(away, 1), lane!(away, 2)],
            turned_over(axes),
        );
        let wide = _mm_add_ps(
            across(
                [lane!(half, 0), lane!(half, 1), lane!(half, 2)],
                turned_over(bare),
            ),
            reach,
        );
        if !none(_mm_cmpgt_ps(size(own), wide)) {
            return 0;
        }

        let along = [lane!(own, 0), lane!(own, 1), lane!(own, 2)];
        let ends = [lane!(reach, 0), lane!(reach, 1), lane!(reach, 2)];
        let part = _mm_mul_ps(
            _mm_blend_ps::<1>(along[2], along[0]),
            _mm_blend_ps::<1>(axes[2], axes[0]),
        );
        let part = _mm_fmadd_ps(
            _mm_blend_ps::<1>(along[0], along[2]),
            _mm_blend_ps::<1>(axes[0], axes[2]),
            part,
        );
        let world = _mm_fmadd_ps(axes[1], along[1], part);
        let sum = _mm_fmadd_ps(bare[1], ends[1], half);
        let sum = _mm_fmadd_ps(bare[0], ends[0], sum);
        let wide = _mm_blend_ps::<4>(
            _mm_fmadd_ps(ends[2], bare[2], sum),
            _mm_add_ps(sum, _mm_mul_ps(bare[2], ends[2])),
        );
        if !none(_mm_cmpgt_ps(size(world), wide)) {
            return 0;
        }

        let edge = _mm_set1_ps(EDGE);
        let [first, second, third] = bare.map(|axis| _mm_add_ps(axis, edge));
        let apart = |one: usize, two: usize, wide: __m128| {
            let cross = _mm_blend_ps::<1>(
                _mm_fmsub_ps(along[one], axes[two], _mm_mul_ps(along[two], axes[one])),
                _mm_fnmadd_ps(along[two], axes[one], _mm_mul_ps(along[one], axes[two])),
            );
            _mm_cmpge_ps(size(cross), wide)
        };
        let wide = _mm_fmadd_ps(ends[2], second, ring(half, first));
        let one = apart(1, 2, _mm_fmadd_ps(ends[1], third, wide));
        let wide = _mm_fmadd_ps(ends[2], first, ring(half, second));
        let two = apart(2, 0, _mm_fmadd_ps(ends[0], third, wide));
        let wide = _mm_fmadd_ps(ends[1], first, ring(half, third));
        let three = apart(0, 1, _mm_fmadd_ps(ends[0], second, wide));
        none(_mm_or_ps(_mm_or_ps(one, two), three)).into()
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn segment(start: __m128, end: __m128, half: __m128) -> bool {
    let halved = _mm_set1_ps(0.5);
    let middle = _mm_mul_ps(_mm_add_ps(start, end), halved);
    let along = _mm_mul_ps(_mm_sub_ps(end, start), halved);
    let cross = _mm_fnmadd_ps(
        lanes!(along, ZXY),
        lanes!(middle, YZX),
        _mm_mul_ps(lanes!(along, YZX), lanes!(middle, ZXY)),
    );
    let half = _mm_add_ps(_mm_set1_ps(THIN), half);
    let along = size(along);
    let own = _mm_cmplt_ps(_mm_add_ps(along, half), size(middle));
    let turned = _mm_cmplt_ps(ring(half, along), size(cross));
    none(_mm_or_ps(own, turned))
}

#[target_feature(enable = "avx2,fma")]
unsafe extern "win64" fn other(
    shape: *const Shape,
    middle: *const __m128,
    half: *const __m128,
) -> u8 {
    unsafe {
        let rows = &(*shape).rows;
        let (middle, half) = (*middle, *half);
        let meets = match (*shape).kind {
            0 | 2 => {
                let (low, high) = (_mm_sub_ps(middle, half), _mm_add_ps(middle, half));
                let near = _mm_min_ps(_mm_max_ps(rows[0], low), high);
                let away = _mm_sub_ps(near, rows[0]);
                let away = _mm_mul_ps(away, away);
                let mut far = _mm_add_ss(away, lane!(away, 1));
                if (*shape).kind == 0 {
                    far = _mm_add_ss(far, lane!(away, 2));
                }
                let reach = _mm_mul_ps(rows[1], rows[1]);
                _mm_movemask_ps(_mm_cmpnle_ps(lane!(far, 0), reach)) == 0
            }
            1 => segment(
                _mm_sub_ps(rows[0], middle),
                _mm_sub_ps(rows[1], middle),
                half,
            ),
            7 => segment(
                _mm_sub_ps(rows[0], middle),
                _mm_sub_ps(rows[1], middle),
                _mm_add_ps(rows[2], half),
            ),
            3 => {
                let halved = _mm_set1_ps(0.5);
                let end = _mm_fmadd_ps(rows[1], rows[2], rows[0]);
                let (low, high) = (_mm_sub_ps(middle, half), _mm_add_ps(middle, half));
                let reach = _mm_add_ps(_mm_set1_ps(SLACK), rows[3]);
                let middle = _mm_mul_ps(_mm_add_ps(high, low), halved);
                segment(
                    _mm_sub_ps(rows[0], middle),
                    _mm_sub_ps(end, middle),
                    _mm_fmadd_ps(halved, _mm_sub_ps(high, low), reach),
                )
            }
            5 => all(_mm_and_ps(
                _mm_cmple_ps(_mm_sub_ps(middle, half), rows[0]),
                _mm_cmple_ps(rows[0], _mm_add_ps(middle, half)),
            )),
            _ => {
                let reach = _mm_add_ps(_mm_add_ps(_mm_set1_ps(SLACK), half), rows[1]);
                all(_mm_cmple_ps(size(_mm_sub_ps(rows[0], middle)), reach))
            }
        };
        meets.into()
    }
}

unsafe extern "win64" fn hook(
    shape: *const Shape,
    middle: *const __m128,
    half: *const __m128,
) -> u8 {
    unsafe {
        let kind = (*shape).kind;
        if kind < 8 {
            return if kind == 4 {
                block(shape, middle, half)
            } else {
                other(shape, middle, half)
            };
        }
        std::mem::transmute::<usize, Overlap>(ORIGINAL.load(Ordering::Relaxed))(shape, middle, half)
    }
}

pub(super) fn install() {
    if !is_x86_feature_detected!("avx2")
        || !unchanged(
            0x4e3_9140,
            0x4e3_9b3c,
            "4c0b5105059f28cbfe48e76225eed239726a2806925204c5d1c7b1d362aa0e0a",
        )
        || !unchanged(
            0x4e3_9b40,
            0x4e3_9bc1,
            "382670e7fc75a499006729b40e3284ec1b086f8e904ab2d86deb253c348a1194",
        )
        || !unchanged(
            0x4e3_9bd0,
            0x4e3_9cf9,
            "6f22f749028f9c4b451968c76e9c92ffeae5d1d788761c7f6ffe0e39108bdfa5",
        )
        || !unchanged(
            0x4e3_9d00,
            0x4e3_9d52,
            "15c9fbcf0450dde601fed395f5e34fe4c6b8534e0cb5692fbf80f43b8248e106",
        )
        || !unchanged(
            0x676_7d5c,
            0x676_7d80,
            "79499f41067012c4778750abba567b0fa877ca22a77d2ccbb36a19f8e0a9f279",
        )
    {
        crate::log::warn!("shape overlaps: keeping the title's own");
        return;
    }
    over(
        "shape_overlaps",
        0x4e3_9140,
        &[0x56, 0x48, 0x81, 0xec, 0x10, 0x03, 0x00, 0x00],
        &[],
        hook as *const () as usize,
        &ORIGINAL,
    );
}
