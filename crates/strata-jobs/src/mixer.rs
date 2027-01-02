pub mod chains;

use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_SOA_CHUNKS: usize = 32;

static CLEAR: AtomicUsize = AtomicUsize::new(0);
static PLACE: AtomicUsize = AtomicUsize::new(0);
static SPREAD: AtomicUsize = AtomicUsize::new(0);

const SAMPLES: usize = 256;
const LEAST: f32 = -f32::MAX;

type Place = unsafe extern "win64" fn(u32, *const __m128, usize, *mut __m128) -> u32;

type Spread = unsafe extern "win64" fn(
    u32,
    *const __m128,
    *const f32,
    u32,
    usize,
    *mut f32,
    *const u32,
    *const __m128,
);

struct Hook {
    name: &'static str,
    at: usize,
    head: &'static [u8],
    displaced: usize,
    with: usize,
    original: &'static AtomicUsize,
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn clear(to: usize) {
    unsafe {
        let zero = _mm256_setzero_ps();
        for i in 0..SAMPLES / 8 {
            _mm256_store_ps((to + 32 * i) as *mut f32, zero);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn eight(row: usize) -> [__m256; 3] {
    unsafe {
        let two = |i: usize| {
            _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(_mm_loadu_ps((row + 48 * i) as *const f32)),
                _mm_loadu_ps((row + 48 * (i + 4)) as *const f32),
            )
        };
        let (a, b, c, d) = (two(0), two(1), two(2), two(3));
        let (ab, cd) = (_mm256_unpacklo_ps(a, b), _mm256_unpacklo_ps(c, d));
        [
            _mm256_shuffle_ps::<0x44>(ab, cd),
            _mm256_shuffle_ps::<0xee>(ab, cd),
            _mm256_shuffle_ps::<0x44>(_mm256_unpackhi_ps(a, b), _mm256_unpackhi_ps(c, d)),
        ]
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn one(at: usize, to: __m128) -> __m128 {
    unsafe {
        let row = |i: usize| _mm_load_ps((at + 16 * i) as *const f32);
        let none = _mm_setzero_ps();
        let (r0, r1, r2) = (row(0), row(1), row(2));
        let (near, middle) = (_mm_unpacklo_ps(r0, r2), _mm_unpacklo_ps(r1, none));
        let far = _mm_unpacklo_ps(_mm_unpackhi_ps(r0, r2), _mm_unpackhi_ps(r1, none));
        let x = _mm_mul_ps(
            _mm_shuffle_ps::<0x00>(to, to),
            _mm_unpacklo_ps(near, middle),
        );
        let y = _mm_fmadd_ps(
            _mm_shuffle_ps::<0x55>(to, to),
            _mm_unpackhi_ps(near, middle),
            x,
        );
        _mm_fmadd_ps(_mm_shuffle_ps::<0xaa>(to, to), far, y)
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe extern "win64" fn place(
    mode: u32,
    to: *const __m128,
    layout: usize,
    gains: *mut __m128,
) -> u32 {
    unsafe { nearest(mode, to, layout, gains) }
}

#[target_feature(enable = "avx2,fma")]
unsafe extern "win64" fn spread(
    mode: u32,
    to: *const __m128,
    weights: *const f32,
    count: u32,
    speakers: usize,
    out: *mut f32,
    known: *const u32,
    known_gains: *const __m128,
) {
    unsafe {
        if count == 0 {
            let original: Spread = std::mem::transmute(SPREAD.load(Ordering::Relaxed));
            return original(mode, to, weights, count, speakers, out, known, known_gains);
        }
        let (none, one, half) = (_mm_setzero_ps(), _mm_set1_ps(1.0), _mm_set1_ps(-0.5));
        let least = _mm_set1_ps(f32::MIN_POSITIVE);
        let among = _mm_set1_ps(count as f32);
        let rough = _mm_rcp_ps(among);
        let share = _mm_fmadd_ps(rough, _mm_or_ps(among, _mm_set1_ps(-0.0)), one);
        let share = _mm_fmadd_ps(share, rough, rough);
        let some = _mm_cmpneq_ps(among, none);
        let names = ((speakers + 8) as *const *const u16).read();
        let use_known = !known.is_null() && !known_gains.is_null();
        let layout = speakers + 0x20;
        let (layout_count, sets, pre_chunks, soa) = if !use_known && mode & !2 == 0 && count > 1 {
            let n = ((layout + 4) as *const i32).read();
            if n > 0 {
                let n = n as usize;
                let sets = ((layout + 8) as *const usize).read();
                let pre = (n / 8).min(MAX_SOA_CHUNKS);
                let mut soa = [MaybeUninit::<[[__m256; 3]; 3]>::uninit(); MAX_SOA_CHUNKS];
                for c in 0..pre {
                    let row = sets + 384 * c;
                    soa[c].write([eight(row), eight(row + 16), eight(row + 32)]);
                }
                (n, sets, pre, soa)
            } else {
                (
                    0,
                    0,
                    0,
                    [MaybeUninit::<[[__m256; 3]; 3]>::uninit(); MAX_SOA_CHUNKS],
                )
            }
        } else {
            (
                0,
                0,
                0,
                [MaybeUninit::<[[__m256; 3]; 3]>::uninit(); MAX_SOA_CHUNKS],
            )
        };
        let pre_soa =
            std::slice::from_raw_parts(soa.as_ptr().cast::<[[__m256; 3]; 3]>(), pre_chunks);
        let mut gains = none;
        let total = count as usize;
        for i in 0..total {
            if i + 4 < total {
                if !use_known {
                    _mm_prefetch::<_MM_HINT_T0>(to.add(i + 4).cast());
                } else {
                    _mm_prefetch::<_MM_HINT_T0>(known_gains.add(i + 4).cast());
                    _mm_prefetch::<_MM_HINT_T0>(known.add(i + 4).cast());
                }
                if !weights.is_null() {
                    _mm_prefetch::<_MM_HINT_T0>(weights.add(i + 4).cast());
                }
            }
            let set = if use_known {
                gains = known_gains.add(i).read();
                known.add(i).read()
            } else if pre_chunks != 0 {
                nearest_soa(
                    mode,
                    to.add(i),
                    layout,
                    sets,
                    layout_count,
                    pre_soa,
                    &raw mut gains,
                )
            } else {
                nearest(mode, to.add(i), layout, &raw mut gains)
            };
            if set == u32::MAX {
                continue;
            }
            let weight = if weights.is_null() {
                1.0
            } else {
                weights.add(i).read()
            };
            let name = |k: u32| usize::from(names.add(set.wrapping_add(k) as usize).read());
            let to = [name(0), name(1), name(2)];
            let squares = _mm_blend_ps::<8>(_mm_mul_ps(gains, gains), none);
            let pairs = _mm_add_ps(squares, _mm_movehdup_ps(squares));
            let sum = _mm_add_ps(pairs, _mm_movehl_ps(pairs, pairs));
            let sum = _mm_shuffle_ps::<0x00>(sum, sum);
            let rough = _mm_rsqrt_ps(sum);
            let fix = _mm_fmsub_ps(half, _mm_mul_ps(_mm_mul_ps(rough, rough), sum), half);
            let root = _mm_mul_ps(_mm_fmadd_ps(fix, rough, rough), sum);
            let root = _mm_and_ps(_mm_cmple_ps(least, sum), root);
            let rough = _mm_rcp_ps(root);
            let inverse = _mm_fnmadd_ps(_mm_fmsub_ps(root, rough, one), rough, rough);
            let level = _mm_and_ps(_mm_cmpneq_ps(root, none), _mm_mul_ps(inverse, gains));
            let level = _mm_and_ps(some, _mm_mul_ps(share, level));
            let level = _mm_mul_ps(level, _mm_set1_ps(weight));
            let mut parts = [0f32; 4];
            _mm_storeu_ps(parts.as_mut_ptr(), level);
            for (at, part) in to.into_iter().zip(parts) {
                *out.add(at) += part;
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn nearest_soa(
    mode: u32,
    to: *const __m128,
    layout: usize,
    sets: usize,
    count: usize,
    pre: &[[[__m256; 3]; 3]],
    gains: *mut __m128,
) -> u32 {
    unsafe {
        let direction = to.read();
        let still = _mm_mul_ps(direction, _mm_setzero_ps());
        if _mm_movemask_ps(_mm_cmpunord_ps(still, still)) != 0 {
            let original: Place = std::mem::transmute(PLACE.load(Ordering::Relaxed));
            return original(mode, to, layout, gains);
        }
        gains.write(_mm_setzero_ps());
        let (x, y, z) = (
            _mm256_broadcastss_ps(direction),
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(direction, direction)),
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(direction, direction)),
        );
        let none = _mm256_setzero_ps();
        let (mut best, mut least, mut below) = (usize::MAX, LEAST, 3u32);
        let mut i = 0usize;
        for chunk in pre {
            let g = [
                _mm256_fmadd_ps(
                    z,
                    chunk[0][2],
                    _mm256_fmadd_ps(y, chunk[0][1], _mm256_mul_ps(x, chunk[0][0])),
                ),
                _mm256_fmadd_ps(
                    z,
                    chunk[1][2],
                    _mm256_fmadd_ps(y, chunk[1][1], _mm256_mul_ps(x, chunk[1][0])),
                ),
                _mm256_fmadd_ps(
                    z,
                    chunk[2][2],
                    _mm256_fmadd_ps(y, chunk[2][1], _mm256_mul_ps(x, chunk[2][0])),
                ),
            ];
            let lowest = _mm256_min_ps(_mm256_min_ps(g[0], g[1]), g[2]);
            let mut better =
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OS>(_mm256_set1_ps(least), lowest))
                    as u32;
            if better != 0 {
                let mut low = [0f32; 8];
                _mm256_storeu_ps(low.as_mut_ptr(), lowest);
                let under = g.map(|g| {
                    _mm256_movemask_ps(_mm256_and_ps(g, _mm256_cmp_ps::<_CMP_NEQ_UQ>(g, none)))
                        as u32
                });
                while better != 0 {
                    let k = better.trailing_zeros();
                    better &= better - 1;
                    let cnt = under.iter().map(|mask| mask >> k & 1).sum::<u32>();
                    if least < low[k as usize] && cnt <= below {
                        (best, least, below) = (i + k as usize, low[k as usize], cnt);
                    }
                }
            }
            i += 8;
        }
        while i + 8 <= count {
            let gain = |k: usize| {
                let [a, b, c] = eight(sets + 48 * i + 16 * k);
                _mm256_fmadd_ps(z, c, _mm256_fmadd_ps(y, b, _mm256_mul_ps(x, a)))
            };
            let g = [gain(0), gain(1), gain(2)];
            let lowest = _mm256_min_ps(_mm256_min_ps(g[0], g[1]), g[2]);
            let mut better =
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OS>(_mm256_set1_ps(least), lowest))
                    as u32;
            if better != 0 {
                let mut low = [0f32; 8];
                _mm256_storeu_ps(low.as_mut_ptr(), lowest);
                let under = g.map(|g| {
                    _mm256_movemask_ps(_mm256_and_ps(g, _mm256_cmp_ps::<_CMP_NEQ_UQ>(g, none)))
                        as u32
                });
                while better != 0 {
                    let k = better.trailing_zeros();
                    better &= better - 1;
                    let cnt = under.iter().map(|mask| mask >> k & 1).sum::<u32>();
                    if least < low[k as usize] && cnt <= below {
                        (best, least, below) = (i + k as usize, low[k as usize], cnt);
                    }
                }
            }
            i += 8;
        }
        for i in i..count {
            let g = one(sets + 48 * i, direction);
            let lowest = _mm_cvtss_f32(_mm_min_ss(
                _mm_min_ss(g, _mm_shuffle_ps::<0x55>(g, g)),
                _mm_shuffle_ps::<0xaa>(g, g),
            ));
            if least < lowest {
                let under =
                    _mm_movemask_ps(_mm_and_ps(g, _mm_cmpneq_ps(g, _mm_setzero_ps()))).count_ones();
                if under <= below {
                    (best, least, below) = (i, lowest, under);
                }
            }
        }
        if best == usize::MAX {
            return u32::MAX;
        }
        gains.write(one(sets + 48 * best, direction));
        best as u32 * 3
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn nearest(mode: u32, to: *const __m128, layout: usize, gains: *mut __m128) -> u32 {
    unsafe {
        if mode & !2 != 0 {
            let original: Place = std::mem::transmute(PLACE.load(Ordering::Relaxed));
            return original(mode, to, layout, gains);
        }
        let direction = to.read();
        let still = _mm_mul_ps(direction, _mm_setzero_ps());
        if _mm_movemask_ps(_mm_cmpunord_ps(still, still)) != 0 {
            let original: Place = std::mem::transmute(PLACE.load(Ordering::Relaxed));
            return original(mode, to, layout, gains);
        }
        gains.write(_mm_setzero_ps());
        let count = ((layout + 4) as *const i32).read();
        if count <= 0 {
            return u32::MAX;
        }
        let count = count as usize;
        let sets = ((layout + 8) as *const usize).read();
        let (x, y, z) = (
            _mm256_broadcastss_ps(direction),
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(direction, direction)),
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(direction, direction)),
        );
        let none = _mm256_setzero_ps();
        let (mut best, mut least, mut below) = (usize::MAX, LEAST, 3);
        let mut i = 0;
        while i + 8 <= count {
            let gain = |k: usize| {
                let [a, b, c] = eight(sets + 48 * i + 16 * k);
                _mm256_fmadd_ps(z, c, _mm256_fmadd_ps(y, b, _mm256_mul_ps(x, a)))
            };
            let g = [gain(0), gain(1), gain(2)];
            let lowest = _mm256_min_ps(_mm256_min_ps(g[0], g[1]), g[2]);
            let mut better =
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OS>(_mm256_set1_ps(least), lowest))
                    as u32;
            if better != 0 {
                let mut low = [0f32; 8];
                _mm256_storeu_ps(low.as_mut_ptr(), lowest);
                let under = g.map(|g| {
                    _mm256_movemask_ps(_mm256_and_ps(g, _mm256_cmp_ps::<_CMP_NEQ_UQ>(g, none)))
                        as u32
                });
                while better != 0 {
                    let k = better.trailing_zeros();
                    better &= better - 1;
                    let count = under.iter().map(|mask| mask >> k & 1).sum::<u32>();
                    if least < low[k as usize] && count <= below {
                        (best, least, below) = (i + k as usize, low[k as usize], count);
                    }
                }
            }
            i += 8;
        }
        for i in i..count {
            let g = one(sets + 48 * i, direction);
            let lowest = _mm_cvtss_f32(_mm_min_ss(
                _mm_min_ss(g, _mm_shuffle_ps::<0x55>(g, g)),
                _mm_shuffle_ps::<0xaa>(g, g),
            ));
            if least < lowest {
                let under =
                    _mm_movemask_ps(_mm_and_ps(g, _mm_cmpneq_ps(g, _mm_setzero_ps()))).count_ones();
                if under <= below {
                    (best, least, below) = (i, lowest, under);
                }
            }
        }
        if best == usize::MAX {
            return u32::MAX;
        }
        gains.write(one(sets + 48 * best, direction));
        best as u32 * 3
    }
}

pub unsafe fn install(base: usize) {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        crate::log::info!(
            "mixer: this processor has no AVX2 with FMA, the title mixes its sound itself"
        );
        return;
    }
    let hooks = [
        Hook {
            name: "audio clears",
            at: 0x4d9_f6c0,
            head: &[
                0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xfc, 0x2b, 0x01, 0xc5, 0xfc, 0x2b, 0x41, 0x20, 0xc5,
                0xfc, 0x2b, 0x41, 0x40, 0xc5, 0xfc, 0x2b, 0x41, 0x60,
            ],
            displaced: 8,
            with: clear as *const () as usize,
            original: &CLEAR,
        },
        Hook {
            name: "speaker gains",
            at: 0x4da_09d0,
            head: &[0x56, 0x57, 0x48, 0x83, 0xec, 0x68],
            displaced: 6,
            with: place as *const () as usize,
            original: &PLACE,
        },
        Hook {
            name: "speaker levels",
            at: 0x4da_0750,
            head: &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
                0xec, 0xc8,
            ],
            displaced: 6,
            with: spread as *const () as usize,
            original: &SPREAD,
        },
    ];
    let mut native = 0;
    for hook in &hooks {
        let target = base + hook.at;
        let found = unsafe { std::slice::from_raw_parts(target as *const u8, hook.head.len()) };
        if found != hook.head {
            crate::log::warn!(name = hook.name, "keeping the title's mixer");
            continue;
        }
        if let Err(error) = unsafe {
            crate::patching::detour::detour(
                target,
                &hook.head[..hook.displaced],
                &[],
                hook.with,
                hook.original,
            )
        } {
            crate::log::warn!(%error, name = hook.name, "keeping the title's mixer");
            continue;
        }
        native += 1;
    }
    crate::log::info!(
        native,
        of = hooks.len(),
        "mixer: the title's sound mixing runs natively"
    );
}

/// As [`crate::jobs::alone_with_their_arguments`].
pub fn alone_with_their_arguments() -> [(usize, usize); 2] {
    [
        (0x4d9_f6c0, clear as *const () as usize),
        (0x4da_09d0, place as *const () as usize),
    ]
}
