use crate::jobs::image::{base, over, unchanged};
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering};

type Offer = unsafe extern "win64" fn(*const Branch, *mut Search);
type Grow = unsafe extern "win64" fn(*mut u8, u32);

const FAR: f32 = f32::MAX;
const OFF: usize = 1;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static OFFER: AtomicUsize = AtomicUsize::new(0);
static GROW: AtomicUsize = AtomicUsize::new(0);
static LEAF: AtomicUsize = AtomicUsize::new(0);
static EMPTY: AtomicUsize = AtomicUsize::new(0);

#[repr(C, align(16))]
struct Branch {
    low: [f32; 4],
    high: [f32; 4],
    _20: [u32; 4],
    first: *const Branch,
    second: *const Branch,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Held {
    branch: *const Branch,
    distance: f32,
    _c: u32,
}

#[repr(C, align(16))]
struct Search {
    shape: [__m128; 8],
    kind: u32,
    _84: [u8; 0x3c],
    room: u32,
    count: u32,
    held: *mut Held,
    _d0: [u8; 0x2000],
    nearest: __m128,
}

const _: () = {
    assert!(std::mem::offset_of!(Branch, first) == 0x30);
    assert!(std::mem::offset_of!(Search, kind) == 0x80);
    assert!(std::mem::offset_of!(Search, room) == 0xc0);
    assert!(std::mem::offset_of!(Search, held) == 0xc8);
    assert!(std::mem::offset_of!(Search, nearest) == 0x20d0);
};

struct Ray {
    start: __m256,
    wider: __m256,
    wide: bool,
    upward: __m256,
    still: __m256,
    inverse: __m256,
    nearest: __m256,
}

impl Ray {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn new(search: *const Search) -> Option<Self> {
        unsafe {
            let [a, b, c, d, ..] = (*search).shape;
            let zero = _mm_setzero_ps();
            let (wide, along) = match (*search).kind {
                1 => (false, _mm_sub_ps(b, a)),
                3 => (true, _mm_mul_ps(b, c)),
                _ => return None,
            };
            let guess = _mm_rcp_ps(along);
            let error = _mm_fmsub_ps(along, guess, _mm_set1_ps(1.0));
            let twice = |part| _mm256_set_m128(part, part);
            Some(Self {
                start: twice(a),
                wider: twice(d),
                wide,
                upward: twice(_mm_cmplt_ps(zero, along)),
                still: twice(_mm_cmpeq_ps(along, zero)),
                inverse: twice(_mm_fnmadd_ps(error, guess, guess)),
                nearest: twice((*search).nearest),
            })
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn enter(&self, first: *const Branch, second: *const Branch) -> __m256 {
        unsafe {
            let both = |a: *const [f32; 4], b: *const [f32; 4]| {
                _mm256_insertf128_ps::<1>(
                    _mm256_castps128_ps256(_mm_load_ps(a.cast())),
                    _mm_load_ps(b.cast()),
                )
            };
            let low = both(&raw const (*first).low, &raw const (*second).low);
            let high = both(&raw const (*first).high, &raw const (*second).high);
            let half = _mm256_set1_ps(0.5);
            let mut reach = _mm256_mul_ps(_mm256_sub_ps(high, low), half);
            let middle = _mm256_mul_ps(_mm256_add_ps(high, low), half);
            if self.wide {
                reach = _mm256_add_ps(reach, self.wider);
            }
            let top = _mm256_add_ps(middle, reach);
            let bottom = _mm256_sub_ps(middle, reach);
            let zero = _mm256_setzero_ps();
            let (least, most) = (_mm256_set1_ps(-FAR), _mm256_set1_ps(FAR));
            let near = _mm256_sub_ps(_mm256_blendv_ps(top, bottom, self.upward), self.start);
            let far = _mm256_sub_ps(_mm256_blendv_ps(bottom, top, self.upward), self.start);
            let outside = _mm256_cmp_ps::<_CMP_LE_OS>(zero, _mm256_mul_ps(near, far));
            let near = _mm256_blendv_ps(_mm256_mul_ps(self.inverse, near), least, self.still);
            let far = _mm256_blendv_ps(
                _mm256_mul_ps(self.inverse, far),
                _mm256_blendv_ps(most, least, outside),
                self.still,
            );
            let x = _mm256_shuffle_ps::<0x00>(near, near);
            let y = _mm256_shuffle_ps::<0x55>(near, near);
            let z = _mm256_shuffle_ps::<0xaa>(near, near);
            let enter = _mm256_max_ps(_mm256_max_ps(x, y), z);
            let x = _mm256_shuffle_ps::<0x00>(far, far);
            let y = _mm256_shuffle_ps::<0x55>(far, far);
            let z = _mm256_shuffle_ps::<0xaa>(far, far);
            let leave = _mm256_min_ps(_mm256_min_ps(x, y), z);
            let hit = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LE_OS>(zero, leave),
                    _mm256_cmp_ps::<_CMP_LE_OS>(enter, self.nearest),
                ),
                _mm256_cmp_ps::<_CMP_LT_OS>(enter, leave),
            );
            _mm256_blendv_ps(least, _mm256_max_ps(enter, zero), hit)
        }
    }
}

#[inline(always)]
unsafe fn offer(search: *mut Search, branch: *const Branch, distance: f32) {
    unsafe {
        _mm_prefetch::<_MM_HINT_NTA>((*branch).first.cast());
        _mm_prefetch::<_MM_HINT_NTA>((*branch).second.cast());
        let count = (*search).count;
        if count == (*search).room {
            let more = if count >= 2 { count >> 1 } else { 1 };
            let grow: Grow = std::mem::transmute(GROW.load(Ordering::Relaxed));
            grow((&raw mut (*search).room).cast(), more + count);
        }
        let held = (*search).held;
        let mut place = count as usize;
        while place > 0 && (*held.add(place - 1)).distance > distance {
            held.add(place).write(held.add(place - 1).read());
            place -= 1;
        }
        (*search).count = count + 1;
        (*held.add(place)).branch = branch;
        (*held.add(place)).distance = distance;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn descend(search: *mut Search) -> *const Branch {
    unsafe {
        let ray = Ray::new(search);
        let nearest = _mm_cvtss_f32((*search).nearest);
        let old: Offer = std::mem::transmute(OFFER.load(Ordering::Relaxed));
        loop {
            let Some(left) = (*search).count.checked_sub(1) else {
                return std::ptr::null();
            };
            let held = (*search).held.add(left as usize);
            let (branch, distance) = ((*held).branch, (*held).distance);
            (*search).count = left;
            if !(nearest > distance) {
                continue;
            }
            let (first, second) = ((*branch).first, (*branch).second);
            if second.is_null() {
                return branch;
            }
            match &ray {
                Some(ray) if !first.is_null() => {
                    let enter = ray.enter(first, second);
                    let hit =
                        _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OS>(_mm256_setzero_ps(), enter));
                    if hit & 0xf != 0 {
                        offer(search, first, _mm256_cvtss_f32(enter));
                    }
                    if hit & 0xf0 != 0 {
                        offer(
                            search,
                            second,
                            _mm_cvtss_f32(_mm256_extractf128_ps::<1>(enter)),
                        );
                    }
                }
                _ => {
                    old(first, search);
                    old(second, search);
                }
            }
        }
    }
}

unsafe extern "win64" fn next(search: *mut Search) -> *const Branch {
    unsafe { descend(search) }
}

#[unsafe(naked)]
unsafe extern "C" fn hook() {
    std::arch::naked_asm!(
        "mov rcx, rsi",
        "call {next}",
        "test rax, rax",
        "je 2f",
        "cmp rax, {off}",
        "je 3f",
        "mov rdi, rax",
        "jmp qword ptr [rip + {leaf}]",
        "2:",
        "jmp qword ptr [rip + {empty}]",
        "3:",
        "mov eax, dword ptr [rsi + 0xc4]",
        "jmp qword ptr [rip + {original}]",
        next = sym next,
        off = const OFF,
        leaf = sym LEAF,
        empty = sym EMPTY,
        original = sym ORIGINAL,
    )
}

pub(super) fn install() {
    if !is_x86_feature_detected!("avx2")
        || !unchanged(
            0x2_dab0,
            0x2_db6a,
            "76b62104658201882c0b5cb0ceb4742ad277af85e062e7285cebf3fc886fb3f6",
        )
        || !unchanged(
            0x2_de1b,
            0x2_de9a,
            "f99b5e082e8411a6b77e56efb60fbb4e740096acf93ef704396c641569d4c504",
        )
        || !unchanged(
            0x4e2_96b0,
            0x4e2_9753,
            "ba45b488e474bd056bbe38322c692ab35d35353b4c1cab703384929324bfa593",
        )
        || !unchanged(
            0x4e2_975d,
            0x4e2_989a,
            "41c256928176ebf3938249bcee1ac72bd601f069ad973a767a9e7aff4acb417f",
        )
        || !unchanged(
            0x4e2_98a0,
            0x4e2_9af9,
            "607795014d9a3e367d76d7861297c2b5a4065ee320f78fbef79fe5d67e67dda2",
        )
        || !unchanged(
            0x443_2f70,
            0x443_2fe1,
            "5fc84f524c322510276384c96be735e70ea92eb559458651470f952b3b0162ab",
        )
        || !unchanged(
            0x676_7d80,
            0x676_7da0,
            "e51eef515bf5ce17bbcff09e809f20028322cf599a1ae1ced89da3d5c54aac62",
        )
    {
        crate::log::warn!("ray casts: keeping the title's own");
        return;
    }
    let base = base();
    OFFER.store(base + 0x4e2_96b0, Ordering::Relaxed);
    GROW.store(base + 0x443_2f70, Ordering::Relaxed);
    LEAF.store(base + 0x2_db4b, Ordering::Relaxed);
    EMPTY.store(base + 0x2_de84, Ordering::Relaxed);
    over(
        "ray_casts",
        0x2_daf9,
        &[0x48, 0x8b, 0x8e, 0xc8, 0x00, 0x00, 0x00],
        &[],
        hook as *const () as usize,
        &ORIGINAL,
    );
}
