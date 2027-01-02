mod near;

use super::super::fan::{hands, offer};
use super::{List, Shares, part};
use crate::jobs::image::{Code, base, call, fetch, place, read, same, title};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::*;
use std::cell::RefCell;

const JOB: usize = 0x109_9dd0;
const TAKE: usize = 0x23d_4fe0;
const WORLD: usize = 0xa02_4230;
const PIECE: u32 = 1024;
const PIECES: u32 = 8;
const LOCAL: u32 = 0x3f_ffff;
const STEP: usize = 512;
const AHEAD: usize = 12;

const PACKED: [[u8; 16]; 16] = {
    let mut packed = [[0; 16]; 16];
    let mut found = 0;
    while found < 16 {
        let (mut from, mut to) = (0, 0);
        while from < 16 {
            if found >> (from / 4) & 1 != 0 {
                packed[found][to] = from as u8;
                to += 1;
            }
            from += 1;
        }
        found += 1;
    }
    packed
};

struct Step {
    blocks: [u32; STEP],
    inside: [u8; STEP],
    count: usize,
}

type Query = unsafe extern "win64" fn(usize, *const Area, u32, *const Visit, u8);
type Bounds = unsafe extern "win64" fn(usize, *mut Area, u32);

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Area {
    low: [f32; 4],
    high: [f32; 4],
}

impl Area {
    #[inline(always)]
    fn meets(&self, other: &Self) -> bool {
        (0..3).all(|i| self.low[i] <= other.high[i] && other.low[i] <= self.high[i])
    }
}

#[repr(C)]
struct Taken {
    index: usize,
    list: usize,
    query: usize,
}

#[repr(C)]
struct Visit {
    taken: *const Taken,
    visit: usize,
}

struct Search {
    index: usize,
    packed: bool,
    area: Area,
    center: [f32; 3],
    count: i32,
    x: *const f32,
    y: *const f32,
    z: *const f32,
    reach: *const f32,
    kinds: *const u16,
    layers: u16,
    owned: u16,
    space: u32,
    bounds: Option<Bounds>,
    items: Option<(usize, u32)>,
}

unsafe impl Sync for Search {}

impl Search {
    unsafe fn new(
        index: usize,
        area: *const Area,
        layers: u16,
        taken: *const Taken,
        exact: bool,
    ) -> Self {
        unsafe {
            let area = *area;
            let center = std::array::from_fn(|i| (area.high[i] + area.low[i]) * 0.5);
            let packed = read::<u8>(index + 0x24) == 1;
            let bounds = if !exact {
                Some(title(0x525_57a0))
            } else if packed {
                Some(title(0x525_58b0))
            } else {
                None
            };
            let world = base() + WORLD;
            let checked =
                read::<u32>((*taken).query + 0x54) == 1 && read::<usize>(index + 8) == world;
            Self {
                index,
                packed,
                area,
                center,
                count: read(index + 0x4c),
                x: read(index + 0x50),
                y: read(index + 0x60),
                z: read(index + 0x70),
                reach: read(index + 0x80),
                kinds: read(index + 0x18),
                layers,
                owned: read(index + 0x110),
                space: (read::<u32>(read::<usize>(index + 8) + 0xc) & 0x3f) << 22,
                bounds,
                items: (checked && read::<u8>(base() + 0x9df_79a8) == 1)
                    .then(|| (read(world + 0x38), read(world + 0x40))),
            }
        }
    }

    #[inline(always)]
    fn wanted(&self, kind: u16) -> bool {
        let layer = (1u32 << (kind >> 9 & 31)) as u16;
        let open = if kind & 0x80 != 0 {
            kind & 0x100 != 0
        } else {
            kind & 0x7c != 4
        };
        kind & 0x180 != 0x80
            && kind & 0x180 != 0x180
            && layer & self.layers != 0
            && layer & self.owned != 0
            && open
    }

    #[inline(always)]
    unsafe fn meets(&self, local: u32) -> bool {
        self.bounds.is_none_or(|bounds| {
            let mut area = Area::default();
            unsafe { bounds(self.index, &mut area, local | self.space) };
            area.meets(&self.area)
        })
    }

    #[inline(always)]
    unsafe fn take(&self, local: u32) -> u32 {
        if let Some((items, stride)) = self.items {
            fetch(items + local.wrapping_mul(stride) as usize + 0x25);
        }
        local | self.space
    }

    unsafe fn shown(&self, found: &mut Vec<u32>) {
        if self.items.is_some() {
            type Hidden = unsafe extern "win64" fn(u32) -> u8;
            found.retain(|&id| unsafe { title::<Hidden>(0x55a_b020)(id) } == 0);
        }
    }

    #[target_feature(enable = "avx2,fma,popcnt")]
    unsafe fn near(&self, blocks: std::ops::Range<u32>, step: &mut Step) {
        let center = _mm256_set1_ps(self.center[0]);
        let inside = |block: u32| unsafe {
            let at = block as usize * 8;
            let away = _mm256_sub_ps(center, _mm256_loadu_ps(self.x.add(at)));
            let reach = _mm256_loadu_ps(self.reach.add(at));
            let near = _mm256_cmp_ps::<_CMP_LE_OS>(_mm256_mul_ps(away, away), reach);
            _mm256_castps_si256(near)
        };
        let mut kept = 0;
        let mut from = blocks.start;
        let mut four = _mm_add_epi32(_mm_set1_epi32(from as i32), _mm_setr_epi32(0, 1, 2, 3));
        unsafe {
            while blocks.end - from >= 4 {
                let low = _mm256_packs_epi32(inside(from), inside(from + 1));
                let high = _mm256_packs_epi32(inside(from + 2), inside(from + 3));
                let all = _mm256_packs_epi16(low, high);
                let all = _mm_or_si128(
                    _mm256_castsi256_si128(all),
                    _mm256_extracti128_si256::<1>(all),
                );
                let none = _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_setzero_si128(), all));
                let found = 15 ^ _mm_movemask_ps(none) as usize;
                let order = _mm_loadu_si128(PACKED[found].as_ptr().cast());
                let to = step.blocks.as_mut_ptr().add(kept).cast();
                _mm_storeu_si128(to, _mm_shuffle_epi8(four, order));
                kept += found.count_ones() as usize;
                four = _mm_add_epi32(four, _mm_set1_epi32(4));
                from += 4;
            }
            for block in from..blocks.end {
                *step.blocks.get_unchecked_mut(kept) = block;
                kept += usize::from(_mm256_testz_si256(inside(block), inside(block)) == 0);
            }
        }
        step.count = kept;
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn sift(&self, step: &mut Step, axis: usize) -> usize {
        let [x, y, z] = self.center.map(|value| _mm256_set1_ps(value));
        let mut kept = 0;
        for at in 0..step.count {
            unsafe {
                let ahead = *step.blocks.get_unchecked((at + AHEAD).min(step.count - 1));
                let lane = |values: *const f32, block: u32| values.wrapping_add(block as usize * 8);
                let block = *step.blocks.get_unchecked(at);
                let load = |values| _mm256_loadu_ps(lane(values, block));
                let dx = _mm256_sub_ps(load(self.x), x);
                let mut distance = _mm256_mul_ps(dx, dx);
                fetch(lane([self.y, self.z][axis - 1], ahead) as usize);
                let dy = _mm256_sub_ps(load(self.y), y);
                distance = _mm256_fmadd_ps(dy, dy, distance);
                if axis > 1 {
                    let dz = _mm256_sub_ps(load(self.z), z);
                    distance = _mm256_fmadd_ps(dz, dz, distance);
                }
                let near = _mm256_cmp_ps::<_CMP_LE_OS>(distance, load(self.reach));
                let inside = _mm256_movemask_ps(near) as u8;
                *step.blocks.get_unchecked_mut(kept) = block;
                *step.inside.get_unchecked_mut(kept) = inside;
                kept += usize::from(inside != 0);
            }
        }
        kept
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn walk(&self, first: u32, end: u32, found: &mut Vec<u32>) {
        found.clear();
        let mut step = Step {
            blocks: [0; STEP],
            inside: [0; STEP],
            count: 0,
        };
        for from in (first..end).step_by(STEP) {
            unsafe { self.near(from..end.min(from + STEP as u32), &mut step) };
            for axis in 1..3 {
                step.count = unsafe { self.sift(&mut step, axis) };
            }
            for at in 0..step.count {
                let block = step.blocks[at];
                let mut inside = u32::from(step.inside[at]);
                while inside != 0 {
                    let local = block << 3 | inside.trailing_zeros();
                    inside &= inside - 1;
                    if local < self.count as u32
                        && self.wanted(unsafe { self.kinds.add(local as usize).read() })
                        && unsafe { self.meets(local) }
                    {
                        found.push(unsafe { self.take(local) });
                    }
                }
            }
        }
        unsafe { self.shown(found) };
    }
}

thread_local! {
    static SPACE: RefCell<Shares<Vec<u32>>> = RefCell::default();
}

unsafe extern "win64" fn query(
    index: usize,
    area: *const Area,
    layers: u32,
    visit: *const Visit,
    exact: u8,
) {
    unsafe {
        let count = read::<i32>(index + 0x4c);
        let on = (*visit).visit == base() + TAKE
            && (*(*visit).taken).index == index
            && (1..LOCAL as i32).contains(&count);
        if !on {
            title::<Query>(JOB)(index, area, layers, visit, exact);
            return;
        }
        let layers = layers as u16 & read::<u16>(index + 0x108);
        if layers == 0 {
            return;
        }
        let taken = &*(*visit).taken;
        let search = Search::new(index, area, layers, taken, exact != 0);
        let list = List {
            at: taken.list,
            own: 0,
            room: 0,
        };
        if let Some(place) = near::place(&search) {
            SPACE.with_borrow_mut(|shares| {
                shares.fit(1);
                let found = shares.own(0);
                place.walk(&search, found);
                search.shown(found);
                list.append(found);
            });
            return;
        }
        let blocks = (count as u32).div_ceil(8);
        let pieces = (blocks / PIECE).clamp(1, PIECES.min(2 * hands() - 1));
        SPACE.with_borrow_mut(|shares| {
            shares.fit(pieces);
            let shares = &*shares;
            offer(pieces, &|piece| {
                let (first, end) = part(blocks, piece, pieces);
                search.walk(first, end, shares.own(piece));
            });
            for piece in 0..pieces {
                list.append(shares.own(piece));
            }
        });
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        return Ok(());
    }
    let known = [
        Code(
            0x1099dd0,
            0x109a1b5,
            "eee17b14cdd9a067a3fd5a14d0f6500e9efe1f076d2a8deb60d55375124a82dd",
        ),
        Code(
            0x23d4e60,
            0x23d4fd1,
            "3bb45881b24ab609d16856646a171f99d605abbd218ce9ec46e307b6e30ad4c8",
        ),
        Code(
            0x23d4fe0,
            0x23d5137,
            "f57fd12bf6cb1c2d76627ee0112729711e5a2231c7703d26b7c9bf6454df59e2",
        ),
        Code(
            0x52557a0,
            0x5255a30,
            "9d717e49ad1820005b581b73948926275342ca429d990d5e4e8d84d1601af2ae",
        ),
    ];
    let with = query as *const () as usize;
    if same("sphere queries", &known) {
        place(
            "sweeps_spheres",
            &[],
            &[call("sweeps_spheres", 0x23d_4eeb, JOB, with)],
        )?;
    }
    Ok(())
}
