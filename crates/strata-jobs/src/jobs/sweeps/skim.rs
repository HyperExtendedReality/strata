use super::NOBODY;
use super::decals::{FARTHER, Found, NEARER, Scene};
use crate::jobs::image::{base, fetch, global, read};
use std::arch::x86_64::*;
use std::cell::OnceCell;

const BLOCK: u32 = 64;
const LANES: usize = 8;

pub(super) struct Lens {
    scale: f32,
    more: f32,
    eyes: [[f32; 3]; 2],
}

fn view_flags() -> Option<u32> {
    let block = crate::host::title_block().addr();
    unsafe { (read::<u8>(block + 8) != 0).then(|| read(block + 0x12d8)) }
}

impl Lens {
    pub(super) unsafe fn now() -> Option<Self> {
        let flags = view_flags()?;
        let every = flags & 6 != 0;
        let side = (flags >> 5 & 1) as usize * 0x80;
        let scales = [
            if every { 0x11c } else { side + 0x9c },
            if every { 0x100 } else { side + 0x80 },
            if every || side != 0 { 0x124 } else { 0xa4 },
        ];
        unsafe {
            let [a, b, c] = scales.map(|at| read::<f32>(base() + 0xa15_e080 + at));
            Some(Self {
                scale: a * b * c,
                more: global::<f32>(0x6c6_9808) + global::<f32>(0x615_9ce0),
                eyes: [global(0x98d_79e0), global(0x98d_79d0)],
            })
        }
    }
}

#[repr(C, align(32))]
struct Spots {
    place: [[f32; BLOCK as usize]; 3],
    size: [f32; BLOCK as usize],
    slot: [u8; BLOCK as usize],
}

impl Scene {
    #[target_feature(enable = "avx2")]
    unsafe fn alive(&self, first: u32, end: u32) -> u64 {
        let count = end.saturating_sub(first).min(BLOCK);
        let live = _mm256_set1_epi32(self.pool.live as i32);
        let marks = self.pool.marks + first as usize * 4;
        let mut bits = 0;
        let mut i = 0;
        unsafe {
            while i + LANES as u32 <= count {
                let marks = _mm256_loadu_si256((marks + i as usize * 4) as *const __m256i);
                let held = _mm256_cmpeq_epi32(_mm256_and_si256(marks, live), live);
                bits |= (_mm256_movemask_ps(_mm256_castsi256_ps(held)) as u64) << i;
                i += LANES as u32;
            }
            for i in i..count {
                bits |= u64::from(self.pool.holds(first + i)) << i;
            }
        }
        bits
    }

    fn bring(&self, first: u32, mut live: u64) {
        while live != 0 {
            let item = self.pool.item(first + live.trailing_zeros());
            live &= live - 1;
            fetch(item);
            if item & 63 > 0x10 {
                fetch(item + 0x2f);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn reached(
        &self,
        first: u32,
        spots: &Spots,
        count: usize,
        tied: u64,
        lens: &Lens,
    ) -> u64 {
        let mut hits = 0;
        let one = _mm256_set1_ps(1.0);
        let scale = _mm256_set1_ps(lens.scale);
        let more = _mm256_set1_ps(lens.more);
        let margin = _mm256_set1_ps(self.margin);
        let zoomed = !(lens.scale <= 1.0);
        for start in (0..count).step_by(LANES) {
            let (inside, unsure) = unsafe {
                let [x, y, z] =
                    std::array::from_fn(|i| _mm256_load_ps(spots.place[i][start..].as_ptr()));
                let size = _mm256_load_ps(spots.size[start..].as_ptr());
                let [other, own] = lens.eyes.map(|eye| {
                    let dx = _mm256_sub_ps(x, _mm256_set1_ps(eye[0]));
                    let dy = _mm256_sub_ps(y, _mm256_set1_ps(eye[1]));
                    let dz = _mm256_sub_ps(z, _mm256_set1_ps(eye[2]));
                    let flat = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
                    _mm256_add_ps(flat, _mm256_mul_ps(dz, dz))
                });
                let distance = _mm256_min_ps(own, other);
                let mut far = 0u32;
                for (i, &slot) in spots.slot[start..start + LANES].iter().enumerate() {
                    far |= ((tied >> slot & 1) as u32) << i;
                }
                let test = |scale: __m256| {
                    let reach = _mm256_fmadd_ps(size, scale, more);
                    let reach = _mm256_mul_ps(reach, reach);
                    let near = _mm256_cmp_ps::<_CMP_GE_OQ>(reach, distance);
                    let away = _mm256_cmp_ps::<_CMP_GT_OQ>(distance, _mm256_add_ps(margin, reach));
                    let near = _mm256_movemask_ps(near) as u32;
                    let away = _mm256_movemask_ps(away) as u32;
                    near & !far | away & far
                };
                let wide = test(scale);
                (wide, if zoomed { wide ^ test(one) } else { 0 })
            };
            let used = u32::MAX >> (32 - (count - start).min(LANES)) as u32;
            let mut unsure = unsure & used;
            let mut inside = inside & used & !unsure;
            while unsure != 0 {
                let lane = unsure.trailing_zeros();
                unsure &= unsure - 1;
                let slot = spots.slot[start + lane as usize];
                let (distance, reach) =
                    unsafe { Self::range(self.pool.item(first + u32::from(slot))) };
                let hit = if tied >> slot & 1 != 0 {
                    distance > self.margin + reach
                } else {
                    reach >= distance
                };
                inside |= u32::from(hit) << lane;
            }
            while inside != 0 {
                hits |= 1 << spots.slot[start + inside.trailing_zeros() as usize];
                inside &= inside - 1;
            }
        }
        hits
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn skim(&self, first: u32, end: u32, found: &mut Found, lens: &Lens) {
        let paused = OnceCell::new();
        let mut spots = Spots {
            place: [[0.0; BLOCK as usize]; 3],
            size: [0.0; BLOCK as usize],
            slot: [0; BLOCK as usize],
        };
        unsafe {
            let mut first = first;
            let mut live = self.alive(first, end);
            self.bring(first, live);
            while first < end {
                let next = first.saturating_add(BLOCK).min(end);
                let coming = self.alive(next, end);
                self.bring(next, coming);
                found.live += live.count_ones();
                let (mut slow, mut tied, mut count) = (0u64, 0u64, 0);
                let mut left = live;
                while left != 0 {
                    let i = left.trailing_zeros();
                    left &= left - 1;
                    let item = self.pool.item(first + i);
                    let state = read::<u8>(item);
                    let faded = read::<u32>(item + 0x14);
                    let turned = if faded as i8 >= 0 {
                        self.hides
                    } else {
                        self.clears
                    };
                    if read::<u32>(item + 0xc) != NOBODY
                        || state & 0x20 != 0
                        || state & 2 == 0 && (state & 0x10 != 0 || read::<u32>(item + 0x18) != 0)
                        || turned
                    {
                        slow |= 1 << i;
                        continue;
                    }
                    if self.linked(item) {
                        tied |= 1 << i;
                    } else if Self::unbound(item) {
                        slow |= u64::from(faded == 0 && self.waits) << i;
                        continue;
                    }
                    for (axis, place) in spots.place.iter_mut().enumerate() {
                        place[count] = read(item + 0x20 + axis * 4);
                    }
                    spots.size[count] = read(item + 0x10);
                    spots.slot[count] = i as u8;
                    count += 1;
                }
                let hits = self.reached(first, &spots, count, tied, lens);
                let mut left = slow | hits;
                while left != 0 {
                    let i = left.trailing_zeros();
                    left &= left - 1;
                    let slot = first + i;
                    if hits >> i & 1 != 0 {
                        let list = if tied >> i & 1 != 0 { FARTHER } else { NEARER };
                        found.handle(list, self.pool.mark(slot) & !NOBODY | slot & NOBODY);
                    } else if !self.judge(slot, found, &paused, false) {
                        found.postpone(slot);
                    }
                }
                first = next;
                live = coming;
            }
        }
    }
}
