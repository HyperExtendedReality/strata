//! Two loops of the engine's jobs, each with the same result in fewer cycles. `STRATA_FAST_HIDING_TRIANGLES=0` leaves both as the game has them.
//!
//! **Triangles that hide things** (`+0x4DE9760`). Every view has a small picture (128 by 72) of what stands in front, and a job a view sorts the
//! triangles of boxes and hulls into its twelve fields. For each triangle the game calls `+0x4DE98B0`, which puts ten registers on the stack and
//! only then asks whether the triangle shows its front; of a closed body about half do not. Here that question is asked before the call, with the
//! same operations. Who shows its front goes to the game's own function as before, so what is written is written by the game's own code. Where
//! something may reach behind the eye the game's loop does all of it: it asks there already.
//!
//! **A filter of the mixer's** (`+0x4DCD7D0`), 256 samples a call, four at a time. Its loop waits for itself: four samples need the four before them.
//! The game keeps both halves of a sum in one register of eight and moves values between the halves twice in each turn, at three cycles a move. Here
//! the halves are two registers. The table it begins with is turned from rows to columns with eight shuffles in place of 32 calls. The operations on
//! the samples and their order are the game's. The mixer has a worker of its own (pool 3), which the update tick never waits for: this one saves that
//! thread's time, not the tick's.
//!
//! Three more that a profile of the tick named have nothing to win with the same result. `+0x4DCCDD0`, two filters one behind the other, takes 10
//! cycles a sample, which is what its chain of five operations over two samples needs. `+0x4E296B0` waits for the box of a tree's node, and the game
//! asks for that as early as it knows the address. `+0x4E40A00` is a body's speed at a point: many small steps, and the locks of the physics.

use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::title_code::{self, Site};

const SWITCH: &str = "STRATA_FAST_HIDING_TRIANGLES";

static BASE: AtomicUsize = AtomicUsize::new(0);

/// The view's fields, corners, three numbers a triangle, how many numbers, how many corners, whether something may reach behind the eye.
type Sort = unsafe extern "system" fn(*mut u8, *const __m128, *const u8, i32, i32, u8);
/// The view's matrix, corners, where to, how many.
type Turn = unsafe extern "system" fn(*const u8, *const __m128, *mut __m128, i32);
/// The view's fields, three corners on its picture, where its triangles go, how many this call has put there, how many were there before.
type One = unsafe extern "system" fn(
    *mut u8,
    *const __m128,
    *const __m128,
    *const __m128,
    *mut u8,
    i32,
    i32,
) -> u8;

const SORT: Site = Site {
    at: 0x4de_9760,
    bytes: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0xb8, 0x78, 0x10,
        0x00, 0x00, 0xe8, 0xca, 0xd9, 0x85, 0x00, 0x48, 0x29, 0xc4, 0x4c, 0x63, 0xa1, 0xf8, 0x00,
        0x00, 0x00,
    ],
};
const TURN: Site = Site {
    at: 0x4de_a0f0,
    bytes: &[
        0x45, 0x85, 0xc9, 0x0f, 0x8e, 0x8f, 0x00, 0x00, 0x00, 0xc4, 0xe2, 0x79, 0x18, 0x41, 0x6c,
        0xc4, 0xe2, 0x79, 0x18, 0x0d, 0xd0, 0xcd, 0x1d, 0x01,
    ],
};
const ONE: Site = Site {
    at: 0x4de_98b0,
    bytes: &[
        0x56, 0x57, 0x48, 0x81, 0xec, 0x38, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc, 0x24, 0x20,
        0x01, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xb4, 0x24, 0x10, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29,
        0xac, 0x24,
    ],
};
/// The only two calls of [`SORT`], in the job of a view (`+0x4834530`): for hulls and for boxes.
const HULLS: Site = Site {
    at: 0x483_46e3,
    bytes: &HULLS_CALL,
};
const HULLS_CALL: [u8; 5] = [0xe8, 0x78, 0x50, 0x5b, 0x00];
const BOXES: Site = Site {
    at: 0x483_478d,
    bytes: &BOXES_CALL,
};
const BOXES_CALL: [u8; 5] = [0xe8, 0xce, 0x4f, 0x5b, 0x00];

/// In a view's fields: how many triangles it has, its matrix, its triangles of 64 bytes.
const COUNT: usize = 0xf8;
const MATRIX: usize = 0x60;
const TRIANGLES: usize = 0xa900;
/// Room for so many, and the game begins no hull or box with more than the second number there.
const ROOM: i32 = 0x700;
const LAST_START: i32 = 0x6fd;
/// A triangle names its corners with one byte each.
const CORNERS: usize = 256;

#[derive(Clone, Copy)]
struct Title {
    sort: Sort,
    turn: Turn,
    one: One,
}

/// In place of [`SORT`] at its two calls.
unsafe extern "system" fn sort(
    fields: *mut u8,
    corners: *const __m128,
    numbers: *const u8,
    count: i32,
    corner_count: i32,
    behind: u8,
) {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the title's own functions, whose code was compared before `BASE` was set, with its own arguments.
    unsafe {
        let title = Title {
            sort: std::mem::transmute::<usize, Sort>(base + SORT.at),
            turn: std::mem::transmute::<usize, Turn>(base + TURN.at),
            one: std::mem::transmute::<usize, One>(base + ONE.at),
        };
        sort_with(title, fields, corners, numbers, count, corner_count, behind);
    }
}

/// # Safety
/// As the title's call: `fields` is a view's, `corners` and `numbers` have what the counts say, each number names one of the corners, and nobody else
/// writes to these fields now. The processor has AVX2 and FMA, as the title asks of it everywhere.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn sort_with(
    title: Title,
    fields: *mut u8,
    corners: *const __m128,
    numbers: *const u8,
    count: i32,
    corner_count: i32,
    behind: u8,
) {
    // SAFETY: by contract.
    unsafe {
        let held = fields.add(COUNT).cast::<i32>();
        let before = held.read();
        if behind != 0 || before > LAST_START || corner_count > CORNERS as i32 {
            return (title.sort)(fields, corners, numbers, count, corner_count, behind);
        }
        let mut turned = [const { MaybeUninit::<__m128>::uninit() }; CORNERS];
        let turned = turned.as_mut_ptr().cast::<__m128>();
        (title.turn)(fields.add(MATRIX), corners, turned, corner_count);
        let triangles = fields.offset(TRIANGLES as isize + before as isize * 64);
        let (mut at, mut put) = (0, 0);
        while at < count {
            let corner = |n: usize| turned.add(numbers.add(at as usize + n).read() as usize);
            let (a, b, c) = (corner(0), corner(1), corner(2));
            if shows_front(a.read(), b.read(), c.read()) {
                put += i32::from((title.one)(fields, a, b, c, triangles, put, before));
                if put + before >= ROOM {
                    break;
                }
            }
            at += 3;
        }
        held.write(held.read() + put);
    }
}

/// What [`ONE`] asks first: whether the triangle's area is not at or below nought. (An area that is no number goes on, as there.)
#[inline]
#[target_feature(enable = "avx2,fma")]
fn shows_front(a: __m128, b: __m128, c: __m128) -> bool {
    let (ab, ca) = (_mm_sub_ps(a, b), _mm_sub_ps(c, a));
    let y = |v| _mm_movehdup_ps(v);
    let area = _mm_fmsub_ss(ab, y(ca), _mm_mul_ss(y(ab), ca));
    _mm_movemask_ps(_mm_cmp_ss::<_CMP_NLE_UQ>(area, _mm_setzero_ps())) & 1 != 0
}

/// 256 samples, what the filter takes of the last three samples that came in, what it takes back of the last two that went out, and those: two out, two in.
type Filter = unsafe extern "system" fn(*mut f32, f32, f32, f32, f32, f32, *mut f32);

const FILTER: Site = Site {
    at: 0x4dc_d7d0,
    bytes: &[
        0x55, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xb8, 0x05, 0x00, 0x00, 0x48, 0x8d, 0xac, 0x24,
        0x80, 0x00, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xa5, 0x20,
    ],
};
/// Its first five instructions.
const FILTER_ENTRY: usize = 11;
/// (Never called: ours does the whole of it.)
static FILTER_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
const SAMPLES: usize = 256;

/// In place of [`FILTER`].
///
/// Four samples that go out are a sum of eight products: the four that came in, the two in and the two out before them, each times a column of a table.
///
/// # Safety
/// `samples` are 256 and `last` four, on 16 bytes each, and nobody else has them now. The processor has AVX2 and FMA, as the title asks of it everywhere.
#[target_feature(enable = "avx2,fma")]
unsafe extern "system" fn filter(
    samples: *mut f32,
    in0: f32,
    in1: f32,
    in2: f32,
    out1: f32,
    out2: f32,
    last: *mut f32,
) {
    // (The sign is turned, not the number taken from nought: that is what the title does, and it differs for nought.)
    let (out1, out2) = (-out1, -out2);
    let (by1, by2) = (_mm256_set1_ps(out1), _mm256_set1_ps(out2));
    // A row a sample. Each begins with what a sample takes itself, and puts the rows of the two before it in place of those samples.
    let row0 = _mm256_setr_ps(0.0, 0.0, 0.0, in0, in1, in2, out1, out2);
    let row1 = _mm256_fmadd_ps(
        row0,
        by1,
        _mm256_setr_ps(0.0, 0.0, in0, in1, in2, 0.0, out2, 0.0),
    );
    let row2 = _mm256_fmadd_ps(
        row1,
        by1,
        _mm256_setr_ps(0.0, in0, in1, in2, 0.0, 0.0, 0.0, 0.0),
    );
    let row2 = _mm256_fmadd_ps(row0, by2, row2);
    let row3 = _mm256_fmadd_ps(
        row2,
        by1,
        _mm256_setr_ps(in0, in1, in2, 0.0, 0.0, 0.0, 0.0, 0.0),
    );
    let row3 = _mm256_fmadd_ps(row1, by2, row3);
    // Rows to columns: 0 to 3 in the lower halves, 4 to 7 in the upper ones.
    let pd = |v| _mm256_castps_pd(v);
    let (low01, high01) = (
        pd(_mm256_unpacklo_ps(row0, row1)),
        pd(_mm256_unpackhi_ps(row0, row1)),
    );
    let (low23, high23) = (
        pd(_mm256_unpacklo_ps(row2, row3)),
        pd(_mm256_unpackhi_ps(row2, row3)),
    );
    let halves = |v| {
        (
            _mm256_castps256_ps128(_mm256_castpd_ps(v)),
            _mm256_extractf128_ps::<1>(_mm256_castpd_ps(v)),
        )
    };
    let (new3, old_in1) = halves(_mm256_unpacklo_pd(low01, low23));
    let (new2, old_in2) = halves(_mm256_unpackhi_pd(low01, low23));
    let (new1, old_out1) = halves(_mm256_unpacklo_pd(high01, high23));
    let (new0, old_out2) = halves(_mm256_unpackhi_pd(high01, high23));

    // SAFETY: by contract.
    unsafe {
        let v = _mm_load_ps(last);
        let (mut y1, mut y2) = (_mm_shuffle_ps::<0x00>(v, v), _mm_shuffle_ps::<0x55>(v, v));
        let (mut x1, mut x2) = (_mm_shuffle_ps::<0xaa>(v, v), _mm_shuffle_ps::<0xff>(v, v));
        for four in 0..SAMPLES / 4 {
            let at = samples.add(four * 4);
            // (The order of these sums is the title's: another one rounds differently.)
            let one = _mm_fmadd_ps(old_out1, y1, _mm_mul_ps(x1, old_in1));
            let two = _mm_fmadd_ps(old_out2, y2, _mm_mul_ps(x2, old_in2));
            let x = _mm_load_ps(at);
            (x1, x2) = (_mm_shuffle_ps::<0xff>(x, x), _mm_shuffle_ps::<0xaa>(x, x));
            let one = _mm_fmadd_ps(
                new1,
                _mm_shuffle_ps::<0x55>(x, x),
                _mm_fmadd_ps(x1, new3, one),
            );
            let two = _mm_fmadd_ps(
                new0,
                _mm_shuffle_ps::<0x00>(x, x),
                _mm_fmadd_ps(x2, new2, two),
            );
            let y = _mm_add_ps(two, one);
            _mm_store_ps(at, y);
            (y1, y2) = (_mm_shuffle_ps::<0xff>(y, y), _mm_shuffle_ps::<0xaa>(y, y));
        }
        _mm_store_ps(
            last,
            _mm_movelh_ps(_mm_unpacklo_ps(y1, y2), _mm_unpacklo_ps(x1, x2)),
        );
    }
}

/// Call before the game runs.
pub(super) fn install(base: usize) {
    // SAFETY: the mapped program of the build, before any thread of the game runs.
    title_code::guard(
        SWITCH,
        "triangles that hide things",
        "they take longer",
        || unsafe { place_sort(base) },
    );
    // SAFETY: as above.
    title_code::guard(
        SWITCH,
        "a filter of the mixer's",
        "it takes longer",
        || unsafe { place_filter(base) },
    );
}

/// # Safety
/// `base` is the mapped program of the build, of which nothing runs yet; the bytes at the sites are compared.
unsafe fn place_sort(base: usize) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title_code::compare(base, &[&SORT, &TURN, &ONE, &HULLS, &BOXES]) }?;
    BASE.store(base, Ordering::Release);
    // (Each of the two stands alone: with only one of them the other goes to the title's.)
    for (site, call) in [(HULLS, &HULLS_CALL), (BOXES, &BOXES_CALL)] {
        // SAFETY: a direct call whose bytes were just compared; ours has the signature of the function called there and is never freed.
        unsafe { crate::detour::call_site(base + site.at, call, sort as *const () as usize) }
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// # Safety
/// As [`place_sort`].
unsafe fn place_filter(base: usize) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title_code::compare(base, &[&FILTER]) }?;
    // SAFETY: the start of a function, whole instructions without an address in them; ours has its signature and is never freed.
    unsafe {
        crate::detour::detour(
            base + FILTER.at,
            &FILTER.bytes[..FILTER_ENTRY],
            &[],
            filter as *const () as usize,
            &FILTER_ORIGINAL,
        )
    }
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::super::program_tests;
    use super::title_code::image::Image;
    use super::*;
    use std::cell::RefCell;

    struct Random(u64);
    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() >> 20) as usize % n
        }
        /// -1 to 1.
        fn part(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }
        /// 0 to 1.
        fn share(&mut self) -> f32 {
            self.part().abs()
        }
        fn odd(&mut self) -> f32 {
            const ODD: [f32; 11] = [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                0.0,
                -0.0,
                1e-42,
                -3e-44,
                1e38,
                -1e-38,
                3e19,
                -5.0,
            ];
            ODD[self.below(ODD.len())]
        }
    }

    /// With the processor's arithmetic as it is by itself, and as the engine's threads have it: numbers next to nothing are nothing.
    fn in_both_ways(mut run: impl FnMut()) {
        for way in [0x1f80u32, 0x9fc0] {
            let mut own = 0u32;
            // SAFETY: the way is put back before anything else runs.
            unsafe {
                std::arch::asm!("stmxcsr [{}]", in(reg) &mut own, options(nostack));
                std::arch::asm!("ldmxcsr [{}]", in(reg) &way, options(nostack));
            }
            run();
            // SAFETY: as it was.
            unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &own, options(nostack)) };
        }
    }

    /// The same bits, or neither is a number.
    fn same(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()
    }

    #[repr(C, align(32))]
    #[derive(Clone, PartialEq)]
    struct Block {
        samples: [f32; SAMPLES],
        last: [f32; 4],
    }
    impl Block {
        fn new(r: &mut Random) -> Self {
            Self {
                samples: std::array::from_fn(|_| r.part()),
                last: std::array::from_fn(|_| r.part()),
            }
        }
        fn run(&mut self, filter: Filter, by: [f32; 5]) {
            // SAFETY: as many as the filter takes, on 32 bytes.
            unsafe {
                filter(
                    self.samples.as_mut_ptr(),
                    by[0],
                    by[1],
                    by[2],
                    by[3],
                    by[4],
                    self.last.as_mut_ptr(),
                )
            }
        }
        fn is(&self, other: &Self) -> bool {
            self.samples
                .iter()
                .chain(&self.last)
                .zip(other.samples.iter().chain(&other.last))
                .all(|(a, b)| same(*a, *b))
        }
    }

    /// A low-pass, a high-pass, or anything that does not grow without end (a sum that does hides what went into it).
    fn numbers(r: &mut Random) -> [f32; 5] {
        let (sin, cos) = (std::f32::consts::PI * 10f32.powf(-3.0 + 2.9 * r.share())).sin_cos();
        let a = sin / (0.6 + 8.0 * r.share());
        let side = match r.below(5) {
            0 | 1 => 1.0 - cos,
            2 | 3 => -1.0 - cos,
            _ => return [3.0, 3.0, 3.0, 0.5, 0.5].map(|most| r.part() * most),
        };
        [
            side.abs() / 2.0,
            side,
            side.abs() / 2.0,
            -2.0 * cos,
            1.0 - a,
        ]
        .map(|x| x / (1.0 + a))
    }

    /// The filter written down plainly: the same operations one number at a time.
    fn plainly(block: &mut Block, [in0, in1, in2, out1, out2]: [f32; 5]) {
        let (o1, o2) = (-out1, -out2);
        let rows = |row: &[f32; 8], by: f32, to: [f32; 8]| -> [f32; 8] {
            std::array::from_fn(|n| row[n].mul_add(by, to[n]))
        };
        let row0 = [0.0, 0.0, 0.0, in0, in1, in2, o1, o2];
        let row1 = rows(&row0, o1, [0.0, 0.0, in0, in1, in2, 0.0, o2, 0.0]);
        let row2 = rows(
            &row0,
            o2,
            rows(&row1, o1, [0.0, in0, in1, in2, 0.0, 0.0, 0.0, 0.0]),
        );
        let row3 = rows(
            &row1,
            o2,
            rows(&row2, o1, [in0, in1, in2, 0.0, 0.0, 0.0, 0.0, 0.0]),
        );
        let [mut y1, mut y2, mut x1, mut x2] = block.last;
        for four in block.samples.chunks_exact_mut(4) {
            let x = [four[0], four[1], four[2], four[3]];
            for (out, row) in four.iter_mut().zip([&row0, &row1, &row2, &row3]) {
                let one = x[1].mul_add(
                    row[2],
                    x[3].mul_add(row[0], row[6].mul_add(y1, x1 * row[4])),
                );
                let two = x[0].mul_add(
                    row[3],
                    x[2].mul_add(row[1], row[7].mul_add(y2, x2 * row[5])),
                );
                *out = two + one;
            }
            (y1, y2, x1, x2) = (four[3], four[2], x[3], x[2]);
        }
        block.last = [y1, y2, x1, x2];
    }

    #[test]
    fn the_filter_is_the_one_written_down_plainly() {
        let mut r = Random(0x9e37_79b9_7f4a_7c15);
        for _ in 0..400 {
            let (mut ours, by) = (Block::new(&mut r), numbers(&mut r));
            let mut plain = ours.clone();
            ours.run(filter, by);
            plainly(&mut plain, by);
            assert!(ours.is(&plain), "{by:?}");
            assert_ne!(ours.samples[SAMPLES - 1], 0.0);
        }
    }

    thread_local! {
        static ASKED: RefCell<Vec<([f32; 3], i32, i32)>> = const { RefCell::new(Vec::new()) };
        static WHOLE: RefCell<u32> = const { RefCell::new(0) };
    }
    unsafe extern "system" fn whole(
        _: *mut u8,
        _: *const __m128,
        _: *const u8,
        _: i32,
        _: i32,
        _: u8,
    ) {
        WHOLE.with_borrow_mut(|n| *n += 1);
    }
    unsafe extern "system" fn as_they_are(
        _: *const u8,
        from: *const __m128,
        to: *mut __m128,
        count: i32,
    ) {
        // SAFETY: the test's own arrays.
        unsafe { std::ptr::copy_nonoverlapping(from, to, count.max(0) as usize) };
    }
    /// Takes every triangle whose first corner has a third number of 0.
    unsafe extern "system" fn asked(
        _: *mut u8,
        a: *const __m128,
        b: *const __m128,
        c: *const __m128,
        _: *mut u8,
        put: i32,
        before: i32,
    ) -> u8 {
        // SAFETY: the test's own arrays.
        let at = |p: *const __m128| unsafe { p.cast::<[f32; 4]>().read() };
        ASKED.with_borrow_mut(|all| all.push(([at(a)[0], at(b)[0], at(c)[0]], put, before)));
        u8::from(at(a)[2] == 0.0)
    }

    #[repr(C, align(64))]
    struct Fields([u8; 0x26a00]);
    impl Fields {
        /// As the game begins them (`+0x55373F0`), with a picture of 128 by 72.
        fn new(flags: u32, before: i32) -> Box<Self> {
            // SAFETY: bytes may be nought.
            let mut fields: Box<Self> = unsafe { Box::new_zeroed().assume_init() };
            for n in 12..24 {
                fields.put(n * 4, 0x6ffu32);
            }
            fields.put(
                MATRIX,
                [
                    [74f32, 0.0, 0.0, 0.0],
                    [0.0, 74.0, 0.0, 0.0],
                    [64.0, 36.0, 1.0, 1.0],
                    [0.0, 0.0, -0.1, 0.0],
                ],
            );
            fields.put(0xcc, 1f32);
            fields.put(0xf0, 150f32);
            fields.put(0xf4, flags);
            fields.put(COUNT, before);
            fields
        }
        fn put<T>(&mut self, at: usize, value: T) {
            assert!(at + size_of::<T>() <= self.0.len());
            // SAFETY: inside.
            unsafe {
                self.0
                    .as_mut_ptr()
                    .add(at)
                    .cast::<T>()
                    .write_unaligned(value)
            };
        }
        fn count(&self) -> i32 {
            i32::from_le_bytes(self.0[COUNT..COUNT + 4].try_into().unwrap())
        }
    }

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Corner([f32; 4]);

    #[test]
    fn who_shows_the_back_is_not_asked_and_the_rest_is_as_before() {
        let title = Title {
            sort: whole,
            turn: as_they_are,
            one: asked,
        };
        // Front, back, a line, no number, and a front that is not taken.
        let c = |x: f32, y: f32, z: f32| Corner([x, y, z, 1.0]);
        let corners = [
            c(1.0, 1.0, 0.0),
            c(2.0, 9.0, 0.0),
            c(9.0, 1.0, 0.0),
            c(f32::NAN, 1.0, 0.0),
            c(1.5, 1.0, 1.0),
        ];
        let front = if shows(&corners, [0, 1, 2]) {
            [0u8, 1, 2]
        } else {
            [0, 2, 1]
        };
        let back = [front[0], front[2], front[1]];
        let run = |numbers: &[u8], fields: &mut Fields, corner_count: i32, behind: u8| {
            ASKED.take();
            WHOLE.take();
            // SAFETY: the test's own; every number names a corner.
            unsafe {
                sort_with(
                    title,
                    fields.0.as_mut_ptr(),
                    corners.as_ptr().cast(),
                    numbers.as_ptr(),
                    numbers.len() as i32,
                    corner_count,
                    behind,
                )
            };
            (ASKED.take(), WHOLE.take())
        };
        let all = [
            &front[..],
            &back,
            &[0, 0, 1],
            &[4, front[1], front[2]],
            &[3, 1, 2],
            &front,
        ]
        .concat();
        let mut fields = Fields::new(0, 7);
        let (asked, whole) = run(&all, &mut fields, 5, 0);
        assert_eq!(whole, 0);
        // How many were put is what each is told, whoever was left out between.
        assert_eq!(
            asked.iter().map(|a| (a.1, a.2)).collect::<Vec<_>>(),
            [(0, 7), (1, 7), (1, 7), (2, 7)]
        );
        assert_eq!(
            (asked[1].0[0], asked[2].0[0].is_nan(), fields.count()),
            (1.5, true, 10)
        );
        // Full: the last that has room is put, the next is not asked.
        let mut fields = Fields::new(0, LAST_START);
        let (asked, whole) = run(&front.repeat(6), &mut fields, 5, 0);
        assert_eq!((asked.len(), whole, fields.count()), (3, 0, ROOM));
        // None at all.
        let mut fields = Fields::new(0, 3);
        let (asked, whole) = run(&[], &mut fields, 5, 0);
        assert_eq!((asked.len(), whole, fields.count()), (0, 0, 3));
        // What is the title's as a whole.
        for (before, corner_count, behind) in [
            (0, 5, 1),
            (LAST_START + 1, 5, 0),
            (0, CORNERS as i32 + 1, 0),
        ] {
            let mut fields = Fields::new(0, before);
            let (asked, whole) = run(&all, &mut fields, corner_count, behind);
            assert_eq!((asked.len(), whole, fields.count()), (0, 1, before));
        }
    }

    fn shows(corners: &[Corner], [a, b, c]: [u8; 3]) -> bool {
        let at = |n: u8| unsafe { _mm_loadu_ps(corners[n as usize].0.as_ptr()) };
        // SAFETY: a processor without AVX2 does not run the title.
        unsafe { shows_front(at(a), at(b), at(c)) }
    }

    #[test]
    fn they_go_in_only_over_the_code_they_were_written_for() {
        let sites = [&SORT, &TURN, &ONE, &HULLS, &BOXES];
        let image = Image::new(&sites);
        image.refuses_other_code(&sites, place_sort);
        // SAFETY: the test's own image, of which nothing runs.
        unsafe { place_sort(image.base) }.unwrap();
        for (site, call) in [(HULLS, HULLS_CALL), (BOXES, BOXES_CALL)] {
            let now = image.read(site.at, 5);
            assert!(now[0] == 0xe8 && now != call, "+{:#x}", site.at);
        }
        for site in [&SORT, &TURN, &ONE] {
            assert_eq!(
                image.read(site.at, site.bytes.len()),
                site.bytes,
                "+{:#x}",
                site.at
            );
        }
        // Both calls named the function that ours stands in for.
        for (site, call) in [(HULLS, HULLS_CALL), (BOXES, BOXES_CALL)] {
            assert_eq!(
                site.at + 5 + i32::from_le_bytes(call[1..].try_into().unwrap()) as usize,
                SORT.at
            );
        }

        let image = Image::new(&[&FILTER]);
        image.refuses_other_code(&[&FILTER], place_filter);
        // SAFETY: as above.
        unsafe { place_filter(image.base) }.unwrap();
        assert_ne!(
            image.read(FILTER.at, FILTER_ENTRY),
            FILTER.bytes[..FILTER_ENTRY]
        );
        assert_eq!(
            image.read(FILTER.at + FILTER_ENTRY, 8),
            FILTER.bytes[FILTER_ENTRY..][..8]
        );
    }

    /// The faces of a box as the title lists them (`+0x6D80660`), for corners in its order (`+0x55D32E0`).
    const BOX: [u8; 36] = [
        2, 3, 1, 0, 2, 1, 4, 5, 3, 2, 4, 3, 6, 7, 5, 4, 6, 5, 0, 1, 7, 6, 0, 7, 3, 5, 7, 1, 3, 7,
        4, 2, 0, 6, 4, 0,
    ];

    fn boxed(r: &mut Random, near: f32, far: f32) -> [Corner; 8] {
        let (deep, (sin, cos)) = (
            near + (far - near) * r.share().powi(2),
            (r.part() * std::f32::consts::PI).sin_cos(),
        );
        let half = [12.0, 25.0, 12.0].map(|most| (2.0 + most * r.share()).min(deep * 0.4));
        let middle = [r.part() * deep * 0.9, r.part() * deep * 0.4, deep];
        [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
            .map(|(x, y)| [-1.0, 1.0].map(|z| (x * half[0], y * half[1], z * half[2])))
            .concat()[..]
            .iter()
            .map(|(x, y, z)| {
                Corner([
                    middle[0] + cos * x - sin * z,
                    middle[1] + y,
                    middle[2] + sin * x + cos * z,
                    0.0,
                ])
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_else(|_| unreachable!())
    }

    /// The title's own functions in a program laid out for the tests; only these run, and they call nothing outside it.
    fn title(base: usize) -> (Title, Filter) {
        // SAFETY: the code is this build's (`lay_out` compares all of it), and the types are its functions'.
        unsafe {
            let title = Title {
                sort: std::mem::transmute::<usize, Sort>(base + SORT.at),
                turn: std::mem::transmute::<usize, Turn>(base + TURN.at),
                one: std::mem::transmute::<usize, One>(base + ONE.at),
            };
            (
                title,
                std::mem::transmute::<usize, Filter>(base + FILTER.at),
            )
        }
    }

    #[test]
    #[ignore = "needs the game's program (STRATA_TITLE_OPT_TEST_IMAGE)"]
    fn both_give_what_the_title_gives() {
        let (title, theirs) = title(program_tests::lay_out().base);
        let mut r = Random(0x1234_5678_9abc);
        let (mut noticed, mut put) = (0, 0);
        in_both_ways(|| {
            for n in 0..60_000 {
                let (mut a, mut by) = (Block::new(&mut r), numbers(&mut r));
                let spoiled = n % 3 == 2;
                for _ in 0..if spoiled { 1 + r.below(6) } else { 0 } {
                    let odd = r.odd();
                    match r.below(3) {
                        0 => by[r.below(5)] = odd,
                        1 => a.last[r.below(4)] = odd,
                        _ => a.samples[r.below(SAMPLES)] = odd,
                    }
                }
                let (mut b, mut other) = (a.clone(), a.clone());
                a.run(theirs, by);
                b.run(filter, by);
                assert!(a.is(&b), "block {n}: {by:?}");
                // The comparison has to see one bit. (Behind something that is no number nothing can be seen.)
                if !spoiled {
                    let at = r.below(SAMPLES);
                    other.samples[at] = f32::from_bits(other.samples[at].to_bits() ^ 1 << 22);
                    other.run(filter, by);
                    noticed += u32::from(!a.is(&other));
                }
            }
            for round in 0..4_000 {
                let before = if round % 7 == 0 {
                    LAST_START - 12 + r.below(16) as i32
                } else {
                    0
                };
                let flags = r.below(8) as u32;
                let (mut a, mut b) = (Fields::new(flags, before), Fields::new(flags, before));
                for _ in 0..1 + r.below(300) {
                    let (mut corners, mut numbers) = (boxed(&mut r, 5.0, 600.0), BOX);
                    if round % 3 == 2 {
                        corners[r.below(8)].0[r.below(3)] = r.odd();
                    }
                    if r.below(4) == 0 {
                        numbers.chunks_mut(3).for_each(|three| three.swap(0, 1));
                    }
                    let count = if r.below(8) == 0 {
                        r.below(37) as i32
                    } else {
                        36
                    };
                    // SAFETY: a box's corners and faces, and the fields are the test's.
                    unsafe {
                        (title.sort)(
                            a.0.as_mut_ptr(),
                            corners.as_ptr().cast(),
                            numbers.as_ptr(),
                            count,
                            8,
                            0,
                        );
                        sort_with(
                            title,
                            b.0.as_mut_ptr(),
                            corners.as_ptr().cast(),
                            numbers.as_ptr(),
                            count,
                            8,
                            0,
                        );
                    }
                }
                assert!(a.0 == b.0, "round {round}, flags {flags}");
                put += i64::from(a.count() - before);
            }
        });
        println!("one other bit noticed in {noticed} of 80000 blocks; {put} triangles put");
        assert!(noticed > 77_000 && put > 500_000);
    }

    /// Ticks of the processor's clock, the best of many runs: on a PC that does other things as well, the only figure that means something.
    fn best(runs: usize, mut run: impl FnMut(usize)) -> f64 {
        // SAFETY: every processor the title runs on has them.
        let now = || unsafe {
            _mm_lfence();
            let now = _rdtsc();
            _mm_lfence();
            now
        };
        (0..runs).fold(f64::MAX, |best, n| {
            let from = now();
            run(n);
            best.min((now() - from) as f64)
        })
    }

    #[test]
    #[ignore = "a measurement; needs the game's program (STRATA_TITLE_OPT_TEST_IMAGE), --release and --nocapture"]
    fn how_long_they_take() {
        let base = program_tests::lay_out().base;
        let (title, theirs) = title(base);
        // Through the statics, as in the game.
        BASE.store(base, Ordering::Release);
        let mut r = Random(77);
        in_both_ways(|| {
            let (from, by) = (Block::new(&mut r), [0.02, 0.04, 0.02, -1.56, 0.64]);
            let mut block = from.clone();
            for _ in 0..2 {
                let [a, b] = [theirs, filter as Filter].map(|f| {
                    best(6_000, |_| {
                        block.samples = from.samples;
                        block.run(f, by);
                    })
                });
                println!(
                    "filter, a block of 256:            title {a:6.0}, ours {b:6.0} ({:+.1} %)",
                    (b / a - 1.0) * 100.0
                );
            }
            for (what, near, far) in [
                ("near", 15.0, 80.0),
                ("mixed", 20.0, 400.0),
                ("far", 200.0, 900.0),
            ] {
                // Other boxes each time, or the processor learns by heart which triangle shows its front.
                let views: Vec<Vec<[Corner; 8]>> = (0..64)
                    .map(|_| (0..100).map(|_| boxed(&mut r, near, far)).collect())
                    .collect();
                let mut fields = Fields::new(6, 0);
                let [a, b] = [title.sort, sort as Sort].map(|f| {
                    best(6_000, |n| {
                        for k in 0..12 {
                            fields.put(k * 4, 0u32);
                            fields.put((k + 12) * 4, 0x6ffu32);
                        }
                        fields.put(COUNT, 0i32);
                        for corners in &views[n % 64] {
                            // SAFETY: a box's corners and faces, and the fields are the test's.
                            unsafe {
                                f(
                                    fields.0.as_mut_ptr(),
                                    corners.as_ptr().cast(),
                                    BOX.as_ptr(),
                                    36,
                                    8,
                                    0,
                                )
                            };
                        }
                    }) / 1200.0
                });
                println!(
                    "triangles of {what:5} boxes, each:     title {a:6.1}, ours {b:6.1} ({:+.1} %)",
                    (b / a - 1.0) * 100.0
                );
            }
        });
    }
}
