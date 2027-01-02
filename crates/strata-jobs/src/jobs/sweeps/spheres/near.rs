use super::{Area, Bounds, LOCAL, Search};
use crate::host::mem::dirty::Own;
use crate::jobs::fan::{hands, offer};
use crate::jobs::image::{fetch, read, title};
use std::arch::x86_64::*;
use std::ops::Range;
use std::sync::{Arc, Mutex, TryLockError};

const ROWS: usize = 1024;
const LEAST: u32 = 16 * ROWS as u32;
const PAGE: usize = 4096;
const WALK: f32 = 32.0;
const SLACK: f32 = 0.5;
const NOISE: f32 = 1e-5;
const PLACES: usize = 4;
const ASKED: usize = 8;
const PAUSE: u32 = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Tables {
    index: usize,
    count: u32,
    columns: [(usize, usize); 5],
}

impl Tables {
    unsafe fn of(index: usize) -> Self {
        unsafe {
            let column = |offset: usize, stride: usize| (read::<usize>(index + offset), stride);
            Self {
                index,
                count: read(index + 0x4c),
                columns: [
                    column(0x50, 4),
                    column(0x60, 4),
                    column(0x70, 4),
                    column(0x80, 4),
                    column(0x40, 12),
                ],
            }
        }
    }

    fn chunks(&self) -> usize {
        (self.count as usize).div_ceil(ROWS)
    }

    fn rows(&self, chunk: usize) -> Range<usize> {
        chunk * ROWS..((chunk + 1) * ROWS).min(self.count as usize)
    }
}

struct Edge {
    at: [f32; 3],
    reach: f32,
}

#[repr(align(32))]
struct Block {
    low: [[f32; 8]; 3],
    high: [[f32; 8]; 3],
    rows: [u32; 8],
    edges: u32,
    used: u8,
    sure: u8,
}

impl Block {
    const EMPTY: Self = Self {
        low: [[f32::INFINITY; 8]; 3],
        high: [[f32::NEG_INFINITY; 8]; 3],
        rows: [LOCAL; 8],
        edges: 0,
        used: 0,
        sure: 0,
    };

    #[target_feature(enable = "avx2")]
    fn meets(&self, area: &Area) -> u8 {
        let mut near = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        for axis in 0..3 {
            let load = |lanes: &[f32; 8]| unsafe { _mm256_loadu_ps(lanes.as_ptr()) };
            let below =
                _mm256_cmp_ps::<_CMP_LE_OS>(load(&self.low[axis]), _mm256_set1_ps(area.high[axis]));
            let above =
                _mm256_cmp_ps::<_CMP_LE_OS>(_mm256_set1_ps(area.low[axis]), load(&self.high[axis]));
            near = _mm256_and_ps(near, _mm256_and_ps(below, above));
        }
        _mm256_movemask_ps(near) as u8 & self.used
    }

    fn edge(&self, lane: u32) -> usize {
        let before = self.used & !self.sure & ((1 << lane) - 1) as u8;
        self.edges as usize + before.count_ones() as usize
    }
}

#[derive(Default)]
struct Chunk {
    blocks: Vec<Block>,
    edges: Vec<Edge>,
}

impl Chunk {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sort(tables: &Tables, rows: Range<usize>, center: [f32; 3]) -> Option<Arc<Self>> {
        unsafe {
            let [x, y, z, reach] = [0, 1, 2, 3].map(|i| tables.columns[i].0 as *const f32);
            let bounds = title::<Bounds>(0x525_57a0);
            let [cx, cy, cz] = center.map(|value| _mm256_set1_ps(value));
            let margin = _mm256_set1_ps(WALK + SLACK);
            let (less, more) = (_mm256_set1_ps(1.0 - NOISE), _mm256_set1_ps(1.0 + NOISE));
            let mut out = Self::default();
            let mut from = rows.start;
            while from < rows.end {
                let lanes = (rows.end - from).min(8);
                let mut held = [[-1.0f32; 8]; 4];
                for (held, column) in held.iter_mut().zip([x, y, z, reach]) {
                    std::ptr::copy_nonoverlapping(column.add(from), held.as_mut_ptr(), lanes);
                }
                let load = |lanes: &[f32; 8]| _mm256_loadu_ps(lanes.as_ptr());
                let reach = load(&held[3]);
                let dx = _mm256_sub_ps(load(&held[0]), cx);
                let dy = _mm256_sub_ps(load(&held[1]), cy);
                let dz = _mm256_sub_ps(load(&held[2]), cz);
                let far = _mm256_mul_ps(dx, dx);
                let far = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, far));
                let (far, radius) = (_mm256_sqrt_ps(far), _mm256_sqrt_ps(reach));
                let inner = _mm256_fmadd_ps(far, more, margin);
                let outer = _mm256_fmsub_ps(far, less, margin);
                let sure = _mm256_cmp_ps::<_CMP_LE_OQ>(inner, radius);
                let gone = _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_GT_OQ>(outer, radius),
                    _mm256_cmp_ps::<_CMP_LT_OQ>(reach, _mm256_setzero_ps()),
                );
                let sure = _mm256_movemask_ps(sure) as u8;
                let mut kept = !(_mm256_movemask_ps(gone) as u8) & (0xff >> (8 - lanes)) as u8;
                while kept != 0 {
                    let lane = kept.trailing_zeros() as usize;
                    kept &= kept - 1;
                    if out.blocks.last().is_none_or(|block| block.used == u8::MAX) {
                        out.blocks.push(Block {
                            edges: out.edges.len() as u32,
                            ..Block::EMPTY
                        });
                    }
                    let block = out.blocks.last_mut().unwrap_unchecked();
                    let place = block.used.count_ones() as usize;
                    let mut area = Area::default();
                    bounds(tables.index, &mut area, (from + lane) as u32);
                    for axis in 0..3 {
                        block.low[axis][place] = area.low[axis];
                        block.high[axis][place] = area.high[axis];
                    }
                    block.rows[place] = (from + lane) as u32;
                    block.used |= 1 << place;
                    if sure >> lane & 1 != 0 {
                        block.sure |= 1 << place;
                    } else {
                        out.edges.push(Edge {
                            at: [held[0][lane], held[1][lane], held[2][lane]],
                            reach: held[3][lane],
                        });
                    }
                }
                from += lanes;
            }
            (!out.blocks.is_empty()).then(|| Arc::new(out))
        }
    }
}

type Chunks = Vec<Option<Arc<Chunk>>>;

#[derive(Clone)]
pub(super) struct Place {
    center: [f32; 3],
    chunks: Chunks,
}

fn apart(a: [f32; 3], b: [f32; 3]) -> f32 {
    let [x, y, z] = std::array::from_fn(|i| a[i] - b[i]);
    (x * x + y * y + z * z).sqrt()
}

impl Place {
    unsafe fn new(tables: &Tables, center: [f32; 3]) -> Self {
        let count = tables.chunks();
        let slots: Vec<Mutex<Option<Arc<Chunk>>>> = (0..count).map(|_| Mutex::default()).collect();
        let pieces = (2 * hands() - 1).min(8);
        offer(pieces, &|piece| {
            let part = |at: u32| count * at as usize / pieces as usize;
            let chunks = part(piece)..part(piece + 1);
            for (slot, chunk) in slots[chunks.clone()].iter().zip(chunks) {
                let sorted = unsafe { Chunk::sort(tables, tables.rows(chunk), center) };
                *slot.lock().unwrap() = sorted;
            }
        });
        let chunks = slots
            .into_iter()
            .map(|slot| slot.into_inner().unwrap())
            .collect();
        Self { center, chunks }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn walk(&self, search: &Search, found: &mut Vec<u32>) {
        found.clear();
        unsafe {
            let area = search.bounds.map(|_| &search.area);
            for chunk in self.chunks.iter().flatten() {
                for block in &chunk.blocks {
                    let mut near = area.map_or(block.used, |area| block.meets(area));
                    while near != 0 {
                        let lane = near.trailing_zeros();
                        near &= near - 1;
                        if block.sure >> lane & 1 == 0 {
                            let edge = chunk.edges.get_unchecked(block.edge(lane));
                            let [x, y, z] = std::array::from_fn(|i| edge.at[i] - search.center[i]);
                            let inside = z.mul_add(z, y.mul_add(y, x * x)) <= edge.reach;
                            if !inside {
                                continue;
                            }
                        }
                        let local = block.rows[lane as usize];
                        fetch(search.kinds.add(local as usize) as usize);
                        found.push(local);
                    }
                }
            }
            let mut kept = 0;
            for at in 0..found.len() {
                let local = *found.get_unchecked(at);
                if search.wanted(search.kinds.add(local as usize).read()) {
                    *found.get_unchecked_mut(kept) = search.take(local);
                    kept += 1;
                }
            }
            found.truncate(kept);
        }
    }
}

struct Kept {
    tables: Tables,
    watches: Vec<Own>,
    places: Vec<Arc<Place>>,
    asked: Vec<[f32; 3]>,
    pages: Vec<usize>,
}

struct State {
    kept: Option<Kept>,
    pause: u32,
}

static STATE: Mutex<State> = Mutex::new(State {
    kept: None,
    pause: 0,
});

impl Kept {
    fn new(tables: Tables) -> Option<Self> {
        let rows = tables.count as usize;
        let mut spans = tables.columns.map(|(at, stride)| (at, at + rows * stride));
        spans.sort_unstable();
        if spans[0].0 == 0 {
            return None;
        }
        let mut watched: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
        for (at, end) in spans {
            match watched.last_mut() {
                Some(last) if at <= last.1 + PAGE => last.1 = last.1.max(end),
                _ => watched.push((at, end)),
            }
        }
        let watches = watched
            .iter()
            .map(|&(at, end)| Own::new(at, end - at))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            tables,
            watches,
            places: Vec::new(),
            asked: Vec::new(),
            pages: Vec::new(),
        })
    }

    fn written(&mut self) -> bool {
        self.pages.clear();
        self.watches
            .iter()
            .all(|watch| watch.drain(&mut self.pages))
    }

    unsafe fn refresh(&mut self) -> bool {
        if !self.written() {
            return false;
        }
        if self.pages.is_empty() {
            return true;
        }
        let mut stale = vec![false; self.tables.chunks()];
        for &page in &self.pages {
            for &(at, stride) in &self.tables.columns {
                let end = at + self.tables.count as usize * stride;
                if page + PAGE <= at || end <= page {
                    continue;
                }
                let first = page.saturating_sub(at) / stride;
                let last = ((page + PAGE).min(end) - 1 - at) / stride;
                stale[first / ROWS..=last / ROWS].fill(true);
            }
        }
        let tables = self.tables;
        for place in &mut self.places {
            let place = Arc::make_mut(place);
            for (at, _) in stale.iter().enumerate().filter(|(_, stale)| **stale) {
                place.chunks[at] = unsafe { Chunk::sort(&tables, tables.rows(at), place.center) };
            }
        }
        true
    }

    unsafe fn place(&mut self, center: [f32; 3]) -> Option<Arc<Place>> {
        let near = |place: &Arc<Place>| apart(place.center, center) <= WALK;
        if let Some(at) = self.places.iter().position(near) {
            self.places[..=at].rotate_right(1);
            return self.places.first().cloned();
        }
        if !self
            .asked
            .iter()
            .any(|&asked| apart(asked, center) <= WALK / 2.0)
        {
            self.asked.truncate(ASKED - 1);
            self.asked.insert(0, center);
            return None;
        }
        self.places.truncate(PLACES - 1);
        let made = Arc::new(unsafe { Place::new(&self.tables, center) });
        self.places.insert(0, made.clone());
        Some(made)
    }
}

pub(super) unsafe fn place(search: &Search) -> Option<Arc<Place>> {
    if search.packed
        || search.count < LEAST as i32
        || !search.center.iter().all(|value| value.is_finite())
    {
        return None;
    }
    let mut state = match STATE.try_lock() {
        Ok(state) => state,
        Err(TryLockError::Poisoned(state)) => state.into_inner(),
        Err(TryLockError::WouldBlock) => return None,
    };
    if state.pause != 0 {
        state.pause -= 1;
        return None;
    }
    let tables = unsafe { Tables::of(search.index) };
    let stands = match &mut state.kept {
        Some(kept) if kept.tables.index != tables.index => return None,
        Some(kept) => kept.tables == tables && unsafe { kept.refresh() },
        None => false,
    };
    if !stands {
        state.kept = Kept::new(tables);
        if state.kept.is_none() {
            state.pause = PAUSE;
        }
    }
    unsafe { state.kept.as_mut()?.place(search.center) }
}
