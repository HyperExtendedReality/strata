use crate::jobs::image::{over, unchanged};
use std::arch::asm;
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering};

type Along = unsafe extern "win64" fn(*const Curve, *mut __m128, *const __m128, *const __m128);
type Reach =
    unsafe extern "win64" fn(*const Curve, *const __m128, *mut __m128, *mut __m128) -> bool;
type Nearest =
    unsafe extern "win64" fn(*mut __m128, *const Curve, u32, i32, *const __m128, *mut __m128);

static ALONG: AtomicUsize = AtomicUsize::new(0);
static REACH: AtomicUsize = AtomicUsize::new(0);
static NEAREST: AtomicUsize = AtomicUsize::new(0);

const TINY: f32 = f32::MIN_POSITIVE;
const APART: f32 = f32::from_bits(0x2b8c_bccc);
const SHORT: f32 = f32::from_bits(0x3727_c5ac);

#[repr(C, align(16))]
struct Curve {
    points: [__m128; 4],
    length: f32,
    step: f32,
    order: u8,
    pieces: u8,
}

#[derive(Clone, Copy)]
struct Held {
    points: [__m256; 4],
    order: u8,
    one: __m256,
    three: __m256,
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hold(curve: *const Curve, order: u8) -> Held {
    unsafe {
        let points = (&raw const (*curve).points).cast::<__m128>();
        let at = |i: usize| _mm256_broadcast_ps(&*points.add(i));
        Held {
            points: [
                at(0),
                at(1),
                at(2),
                if order == 4 {
                    at(3)
                } else {
                    _mm256_setzero_ps()
                },
            ],
            order,
            one: _mm256_set1_ps(1.0),
            three: _mm256_set1_ps(3.0),
        }
    }
}

impl Held {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn at(&self, t: __m256) -> __m256 {
        let [p0, p1, p2, p3] = self.points;
        let place;
        unsafe {
            if self.order == 4 {
                asm!(
                    "vsubps {a}, {one}, {t}",
                    "vmulps {d}, {a}, {p0}",
                    "vmulps {b}, {a}, {a}",
                    "vmulps {c}, {t}, {t}",
                    "vmulps {f}, {t}, {three}",
                    "vmulps {a}, {a}, {three}",
                    "vmulps {e}, {a}, {p2}",
                    "vfmadd132ps {f}, {d}, {p1}",
                    "vfmadd231ps {e}, {t}, {p3}",
                    "vmulps {a}, {b}, {f}",
                    "vfmadd231ps {a}, {c}, {e}",
                    t = in(ymm_reg) t,
                    one = in(ymm_reg) self.one,
                    three = in(ymm_reg) self.three,
                    p0 = in(ymm_reg) p0,
                    p1 = in(ymm_reg) p1,
                    p2 = in(ymm_reg) p2,
                    p3 = in(ymm_reg) p3,
                    a = out(ymm_reg) place,
                    b = out(ymm_reg) _,
                    c = out(ymm_reg) _,
                    d = out(ymm_reg) _,
                    e = out(ymm_reg) _,
                    f = out(ymm_reg) _,
                    options(pure, nomem, nostack, preserves_flags),
                );
            } else {
                asm!(
                    "vsubps {a}, {one}, {t}",
                    "vmulps {b}, {a}, {a}",
                    "vaddps {c}, {a}, {a}",
                    "vmulps {a}, {t}, {p2}",
                    "vmulps {b}, {b}, {p0}",
                    "vfmadd231ps {a}, {c}, {p1}",
                    "vfmadd213ps {a}, {t}, {b}",
                    t = in(ymm_reg) t,
                    one = in(ymm_reg) self.one,
                    p0 = in(ymm_reg) p0,
                    p1 = in(ymm_reg) p1,
                    p2 = in(ymm_reg) p2,
                    a = out(ymm_reg) place,
                    b = out(ymm_reg) _,
                    c = out(ymm_reg) _,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
        }
        place
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn between(before: __m256, after: __m256) -> __m256 {
    let apart;
    unsafe {
        asm!(
            "vsubps {d}, {before}, {after}",
            "vmulps {d}, {d}, {d}",
            "vblendps {d}, {d}, {zero}, 0x88",
            "vhaddps {d}, {d}, {d}",
            "vhaddps {d}, {d}, {d}",
            "vrsqrtps {r}, {d}",
            "vmulps {m}, {r}, {r}",
            "vmulps {m}, {m}, {d}",
            "vfmsub213ps {m}, {half}, {half}",
            "vfmadd132ps {m}, {r}, {r}",
            "vmulps {m}, {m}, {d}",
            "vcmpleps {d}, {tiny}, {d}",
            "vandps {d}, {d}, {m}",
            before = in(ymm_reg) before,
            after = in(ymm_reg) after,
            zero = in(ymm_reg) _mm256_setzero_ps(),
            half = in(ymm_reg) _mm256_set1_ps(-0.5),
            tiny = in(ymm_reg) _mm256_set1_ps(TINY),
            d = out(ymm_reg) apart,
            r = out(ymm_reg) _,
            m = out(ymm_reg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    apart
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn low(pair: __m256) -> __m128 {
    _mm256_castps256_ps128(pair)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn high(pair: __m256) -> __m128 {
    _mm256_extractf128_ps::<1>(pair)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn pair(first: __m128, second: __m128) -> __m256 {
    _mm256_set_m128(second, first)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn plus(a: __m128, b: __m128) -> __m128 {
    let sum;
    unsafe {
        asm!(
            "vaddps {sum}, {a}, {b}",
            a = in(xmm_reg) a,
            b = in(xmm_reg) b,
            sum = out(xmm_reg) sum,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    sum
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn share(pieces: i32) -> __m128 {
    _mm_set1_ps(1.0 / pieces as f32)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn along(
    curve: *const Curve,
    order: u8,
    out: *mut __m128,
    from: *const __m128,
    to: *const __m128,
) {
    unsafe {
        let held = hold(curve, order);
        let mut left = i32::from((*curve).pieces);
        let mut t = *from;
        let mut length = _mm_setzero_ps();
        if left != 0 {
            let step: __m128;
            asm!(
                "vsubps {d}, {t}, xmmword ptr [{to}]",
                "vrcpps {r}, {n}",
                "vfmsub231ps {one}, {r}, {n}",
                "vfmsub132ps {one}, {r}, {r}",
                "vmulps {d}, {one}, {d}",
                t = in(xmm_reg) t,
                to = in(reg) to,
                n = in(xmm_reg) _mm_set1_ps(left as f32),
                one = inout(xmm_reg) _mm_set1_ps(1.0) => _,
                r = out(xmm_reg) _,
                d = out(xmm_reg) step,
                options(readonly, nostack, preserves_flags),
            );
            let second = plus(t, step);
            let mut places = held.at(pair(t, second));
            t = second;
            length = plus(
                length,
                high(between(
                    _mm256_permute2f128_ps::<0x00>(places, places),
                    places,
                )),
            );
            left -= 1;
            while left > 0 {
                let first = plus(t, step);
                t = plus(first, step);
                let next = held.at(pair(first, t));
                let apart = between(_mm256_permute2f128_ps::<0x21>(places, next), next);
                length = plus(length, low(apart));
                if left > 1 {
                    length = plus(length, high(apart));
                }
                places = next;
                left -= 2;
            }
        }
        *out = length;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn reach(
    curve: *const Curve,
    order: u8,
    wanted: *const __m128,
    place: *mut __m128,
    t: *mut __m128,
) -> bool {
    unsafe {
        let pieces = i32::from((*curve).pieces);
        if pieces != 0 {
            let held = hold(curve, order);
            let wanted = *wanted;
            let step = share(pieces);
            let mut before = _mm256_broadcast_ps(&(*curve).points[0]);
            let mut start = _mm_setzero_ps();
            let mut length = _mm_setzero_ps();
            let mut left = pieces;
            while left > 0 {
                let first = plus(start, step);
                let second = plus(first, step);
                let places = held.at(pair(first, second));
                before = _mm256_permute2f128_ps::<0x21>(before, places);
                let apart = between(before, places);
                let total = plus(length, low(apart));
                if _mm_testz_ps(_mm_cmp_ps::<_CMP_NLE_US>(wanted, total), _mm_set1_ps(-0.0)) != 0 {
                    stop(
                        low(before),
                        low(places),
                        wanted,
                        length,
                        low(apart),
                        start,
                        step,
                        place,
                        t,
                    );
                    return true;
                }
                if left == 1 {
                    break;
                }
                let next = plus(total, high(apart));
                if _mm_testz_ps(_mm_cmp_ps::<_CMP_NLE_US>(wanted, next), _mm_set1_ps(-0.0)) != 0 {
                    stop(
                        high(before),
                        high(places),
                        wanted,
                        total,
                        high(apart),
                        first,
                        step,
                        place,
                        t,
                    );
                    return true;
                }
                before = places;
                start = second;
                length = next;
                left -= 2;
            }
        }
        *place = (&raw const (*curve).points)
            .cast::<__m128>()
            .add(usize::from(order) - 1)
            .read();
        if !t.is_null() {
            *t = _mm_set1_ps(1.0);
        }
        false
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn stop(
    before: __m128,
    after: __m128,
    wanted: __m128,
    length: __m128,
    apart: __m128,
    start: __m128,
    step: __m128,
    place: *mut __m128,
    t: *mut __m128,
) {
    unsafe {
        let past: __m128;
        let spot: __m128;
        asm!(
            "vsubps {d}, {after}, {before}",
            "vsubps {past}, {wanted}, {length}",
            "vmulps {s}, {d}, {d}",
            "vblendps {s}, {s}, {zero}, 8",
            "vhaddps {s}, {s}, {s}",
            "vhaddps {s}, {s}, {s}",
            "vrsqrtps {r}, {s}",
            "vmulps {m}, {r}, {r}",
            "vmulps {m}, {m}, {s}",
            "vfmsub213ps {half}, {m}, {half}",
            "vfmadd132ps {half}, {r}, {r}",
            "vmulps {d}, {half}, {d}",
            "vcmpltps {s}, {short}, {s}",
            "vandps {d}, {s}, {d}",
            "vfmadd213ps {d}, {past}, {before}",
            before = in(xmm_reg) before,
            after = in(xmm_reg) after,
            wanted = in(xmm_reg) wanted,
            length = in(xmm_reg) length,
            zero = in(xmm_reg) _mm_setzero_ps(),
            short = in(xmm_reg) _mm_set1_ps(SHORT),
            half = inout(xmm_reg) _mm_set1_ps(-0.5) => _,
            d = out(xmm_reg) spot,
            past = out(xmm_reg) past,
            s = out(xmm_reg) _,
            r = out(xmm_reg) _,
            m = out(xmm_reg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
        *place = spot;
        if t.is_null() {
            return;
        }
        let mut end = start;
        if _mm_testz_ps(
            _mm_cmp_ps::<_CMP_NEQ_UQ>(apart, _mm_setzero_ps()),
            _mm_set1_ps(-0.0),
        ) == 0
        {
            asm!(
                "vrcpps {r}, {apart}",
                "vfmsub213ps {apart}, {r}, {one}",
                "vfnmadd132ps {apart}, {r}, {r}",
                "vmulps {r}, {past}, {step}",
                "vfmadd213ps {r}, {apart}, {start}",
                "vmaxps {r}, {r}, {zero}",
                "vminps {r}, {r}, {one}",
                apart = inout(xmm_reg) apart => _,
                past = in(xmm_reg) past,
                step = in(xmm_reg) step,
                start = in(xmm_reg) start,
                zero = in(xmm_reg) _mm_setzero_ps(),
                one = in(xmm_reg) _mm_set1_ps(1.0),
                r = out(xmm_reg) end,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        *t = end;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn nearest(
    out: *mut __m128,
    curve: *const Curve,
    order: u8,
    pieces: i32,
    from: *const __m128,
    place: *mut __m128,
) {
    unsafe {
        let held = hold(curve, order);
        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let mut found = zero;
        if pieces > 0 {
            let wanted = _mm256_broadcast_ps(&*from);
            let step = share(pieces);
            let back = _mm_xor_ps(step, _mm_set1_ps(-0.0));
            let mut before = held.at(_mm256_setzero_ps());
            let mut t = zero;
            let mut least = _mm_set1_ps(f32::MAX);
            let mut left = pieces;
            while left > 0 {
                let first = plus(t, step);
                t = plus(first, step);
                let places = held.at(pair(first, t));
                before = _mm256_permute2f128_ps::<0x21>(before, places);
                let (along, spot, apart): (__m256, __m256, __m256);
                asm!(
                    "vsubps {d}, {after}, {before}",
                    "vsubps {g}, {wanted}, {before}",
                    "vmulps {s}, {d}, {d}",
                    "vmulps {g}, {g}, {d}",
                    "vblendps {s}, {s}, {zero}, 0x88",
                    "vblendps {g}, {g}, {zero}, 0x88",
                    "vhaddps {s}, {s}, {s}",
                    "vhaddps {g}, {g}, {g}",
                    "vhaddps {s}, {s}, {s}",
                    "vhaddps {g}, {g}, {g}",
                    "vrcpps {r}, {s}",
                    "vmovaps {q}, {r}",
                    "vfmsub213ps {q}, {s}, {one}",
                    "vcmpltps {s}, {far}, {s}",
                    "vfnmadd132ps {q}, {r}, {r}",
                    "vmulps {g}, {q}, {g}",
                    "vmaxps {g}, {g}, {zero}",
                    "vminps {g}, {g}, {one}",
                    "vandps {g}, {s}, {g}",
                    "vfmadd213ps {d}, {g}, {before}",
                    "vsubps {s}, {d}, {wanted}",
                    "vmulps {s}, {s}, {s}",
                    "vblendps {s}, {s}, {zero}, 0x88",
                    "vhaddps {s}, {s}, {s}",
                    "vhaddps {s}, {s}, {s}",
                    after = in(ymm_reg) places,
                    before = in(ymm_reg) before,
                    wanted = in(ymm_reg) wanted,
                    zero = in(ymm_reg) _mm256_setzero_ps(),
                    one = in(ymm_reg) held.one,
                    far = in(ymm_reg) _mm256_set1_ps(APART),
                    d = out(ymm_reg) spot,
                    g = out(ymm_reg) along,
                    s = out(ymm_reg) apart,
                    r = out(ymm_reg) _,
                    q = out(ymm_reg) _,
                    options(pure, nomem, nostack, preserves_flags),
                );
                let mut check = |end: __m128, along: __m128, spot: __m128, apart: __m128| {
                    if _mm_movemask_ps(_mm_cmp_ps::<_CMP_NLE_US>(apart, least)) != 0 {
                        return;
                    }
                    least = apart;
                    asm!(
                        "vsubps {f}, {one}, {along}",
                        "vfmadd213ps {f}, {back}, {end}",
                        one = in(xmm_reg) one,
                        along = in(xmm_reg) along,
                        back = in(xmm_reg) back,
                        end = in(xmm_reg) end,
                        f = out(xmm_reg) found,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                    if !place.is_null() {
                        *place = spot;
                    }
                };
                check(first, low(along), low(spot), low(apart));
                if left > 1 {
                    check(t, high(along), high(spot), high(apart));
                }
                before = places;
                left -= 2;
            }
        }
        let end;
        asm!(
            "vmaxps {f}, {f}, {zero}",
            "vminps {f}, {f}, {one}",
            zero = in(xmm_reg) zero,
            one = in(xmm_reg) one,
            f = inout(xmm_reg) found => end,
            options(pure, nomem, nostack, preserves_flags),
        );
        *out = end;
    }
}

fn known(order: u32) -> bool {
    matches!(order, 3 | 4)
}

unsafe extern "win64" fn along_hook(
    curve: *const Curve,
    out: *mut __m128,
    from: *const __m128,
    to: *const __m128,
) {
    unsafe {
        let order = (*curve).order;
        if known(u32::from(order)) {
            return along(curve, order, out, from, to);
        }
        std::mem::transmute::<usize, Along>(ALONG.load(Ordering::Relaxed))(curve, out, from, to);
    }
}

unsafe extern "win64" fn reach_hook(
    curve: *const Curve,
    wanted: *const __m128,
    place: *mut __m128,
    t: *mut __m128,
) -> bool {
    unsafe {
        let order = (*curve).order;
        if known(u32::from(order)) {
            return reach(curve, order, wanted, place, t);
        }
        std::mem::transmute::<usize, Reach>(REACH.load(Ordering::Relaxed))(curve, wanted, place, t)
    }
}

unsafe extern "win64" fn nearest_hook(
    out: *mut __m128,
    curve: *const Curve,
    order: u32,
    pieces: i32,
    from: *const __m128,
    place: *mut __m128,
) {
    unsafe {
        let apart = place.is_null()
            || place.addr().wrapping_sub(from.addr()).wrapping_add(15) > 30
                && place.addr().wrapping_sub(curve.addr()).wrapping_add(15) >= 0x50 + 15;
        if apart && known(order) {
            return nearest(out, curve, order as u8, pieces, from, place);
        }
        std::mem::transmute::<usize, Nearest>(NEAREST.load(Ordering::Relaxed))(
            out, curve, order, pieces, from, place,
        );
    }
}

pub(super) fn install() {
    if !unchanged(
        0x4e2_ce30,
        0x4e2_d070,
        "5ef3e646113027b8ca7f34c26cbff1e9b5e1ad3cdb58d33d50b35dae75e844d6",
    ) || !unchanged(
        0x51c_19d0,
        0x51c_1c61,
        "2e9f12373931cdaf3d37c5bbf94e1a480ce7a00bcb47df8fad6ed82e8c0338de",
    ) || !unchanged(
        0x51b_cd80,
        0x51b_cff4,
        "c84128af8b092b8c2f9aca249d14a399a149e22bf6f817e1f65d873c1c36bbd1",
    ) {
        crate::log::warn!("route curves: keeping the title's own");
        return;
    }
    over(
        "route_curve_length",
        0x4e2_ce30,
        &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
        &[],
        along_hook as *const () as usize,
        &ALONG,
    );
    over(
        "route_curve_reach",
        0x51c_19d0,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        &[],
        reach_hook as *const () as usize,
        &REACH,
    );
    over(
        "route_curve_nearest",
        0x51b_cd80,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        &[],
        nearest_hook as *const () as usize,
        &NEAREST,
    );
}
