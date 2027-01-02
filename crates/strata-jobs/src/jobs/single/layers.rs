use super::{base, call, fetch, global, place, read, title};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::{
    __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
};
use std::cell::UnsafeCell;

type Root = unsafe extern "win64" fn(u32) -> *const u32;
type Refresh = unsafe extern "win64" fn(usize);
type Resolve = unsafe extern "win64" fn(usize, u64) -> usize;
type Loaded = unsafe extern "win64" fn(usize) -> bool;
type Row = unsafe extern "win64" fn(usize) -> usize;

const SLOTS: usize = 0x210;
const NODE: usize = 48;
const LAYERED: usize = 64;
const NAMES: usize = 14;
const KEYS: usize = 240;
const DEPTH: usize = 64;
const KNOWN: usize = 256;

struct Known {
    group: usize,
    names: [u64; KNOWN],
    places: [usize; KNOWN],
}

thread_local! {
    static FOUND: UnsafeCell<Known> = const {
        UnsafeCell::new(Known {
            group: 0,
            names: [0; KNOWN],
            places: [0; KNOWN],
        })
    };
}

#[inline(always)]
fn known(name: u64) -> usize {
    (name.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize
}

#[inline(always)]
fn fetch_all(at: usize, size: usize) {
    fetch(at);
    if (at ^ (at + size - 1)) & !63 != 0 {
        fetch(at + size - 1);
    }
}

struct Line {
    items: [usize; KEYS],
    count: usize,
}

impl Line {
    fn new() -> Self {
        Self {
            items: [0; KEYS],
            count: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, item: usize) {
        if self.count < KEYS {
            self.items[self.count] = item;
            self.count += 1;
        }
    }

    #[inline(always)]
    fn advance(&mut self, mut next: impl FnMut(usize) -> usize) {
        let mut kept = 0;
        for i in 0..self.count {
            let item = next(self.items[i]);
            self.items[kept] = item;
            kept += usize::from(item != 0);
        }
        self.count = kept;
    }
}

#[inline(always)]
fn mix(key: u64) -> u32 {
    let mixed = (key ^ (key >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    let mixed = (mixed ^ (mixed >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    (mixed ^ (mixed >> 33)) as u32
}

unsafe fn keys(group: usize, mut each: impl FnMut(u64)) {
    unsafe {
        if read::<u32>(group + 0xa38) != 0 {
            for i in 0..LAYERED {
                each(read(group + 0xa48 + i * 8));
            }
        }
        for i in 0..NAMES {
            each(u64::from(global::<u32>(0x63d_d6d0 + i * 4)));
        }
        let tiles = read::<usize>(group + 0xcf0);
        for i in 0..(read::<u32>(group + 0xcdc) as usize * 3).min(KEYS) {
            each(read(tiles + i / 3 * 40 + 0x10 + i % 3 * 8));
        }
    }
}

unsafe fn names(group: usize, found: &mut Known) -> Line {
    unsafe {
        let mask = read::<u32>(group + 0x8c0) - 1;
        let slots = read::<usize>(group + 0x8c8);
        let slot = |hash: u32| slots + (hash >> 7 & mask) as usize * SLOTS;
        let mut wanted = [0u64; KEYS];
        let mut count = 0;
        keys(group, |key| {
            if count < KEYS {
                fetch(slot(mix(key)));
                wanted[count] = key;
                count += 1;
            }
        });
        let mut entries = Line::new();
        for &key in &wanted[..count] {
            let hash = mix(key);
            let at = slot(hash);
            let marks = _mm_loadu_si128(at as *const __m128i);
            let same = _mm_movemask_epi8(_mm_cmpeq_epi8(marks, _mm_set1_epi8((hash & 0x7f) as i8)));
            if same != 0 {
                let entry = at + 0x10 + same.trailing_zeros() as usize * 32;
                fetch_all(entry, 32);
                entries.push(entry);
            }
        }
        let mut fresh = Line::new();
        for &entry in &entries.items[..entries.count] {
            let name = read::<u64>(entry + 8);
            let at = known(name);
            if name != 0 && found.names[at] == 0 {
                found.names[at] = name;
                fresh.push(at);
            }
        }
        fresh
    }
}

unsafe fn search(root: u32, fresh: &Line, found: &mut Known) {
    unsafe {
        let nodes = global::<usize>(0x98c_c2d8) - NODE;
        let mut line = [(nodes + root as usize * NODE, 0usize); KEYS];
        for (walk, &at) in line.iter_mut().zip(&fresh.items[..fresh.count]) {
            walk.1 = at;
        }
        let mut live = match root {
            0 => 0,
            _ => fresh.count,
        };
        for _ in 0..DEPTH {
            let mut kept = 0;
            for i in 0..live {
                let (at, known) = line[i];
                let name = found.names[known];
                let last = usize::from(read::<u8>(at + 0x25)) & 3;
                let links = read::<u32>(at + 0x24) as usize;
                let left = usize::from(read::<u16>(at + 0x20)) | (links & 3) << 16;
                let right = usize::from(read::<u16>(at + 0x22)) | (links & 0xc) << 14;
                let below = usize::from(name < read(at)).wrapping_neg();
                let above = usize::from(read::<u64>(at + last * 8) < name).wrapping_neg();
                let next = (left & below) | (right & above & !below);
                if next != 0 {
                    let to = nodes + next * NODE;
                    fetch_all(to, NODE);
                    line[kept] = (to, known);
                    kept += 1;
                } else if below | above == 0
                    && let Some(i) = (0..=last).find(|&i| read::<u64>(at + i * 8) == name)
                {
                    found.places[known] = at + 0x26 + i * 2;
                }
            }
            live = kept;
            if live == 0 {
                return;
            }
        }
        for &(_, known) in &line[..live] {
            found.names[known] = 0;
        }
    }
}

unsafe fn ahead(group: usize, found: &mut Known) {
    unsafe {
        let mut line = names(group, found);
        let root = |at: usize| title::<Root>(0x3_7af0)(read(group + at)).read() & 0x3_ffff;
        search(root(0xd40), &line, found);
        search(root(0xd3c), &line, found);
        let places = global::<usize>(0x98c_c2d0);
        let assets = global::<usize>(0x9c3_e108);
        line.advance(|known| match found.places[known] {
            0 => 0,
            at => match read::<u16>(at) {
                0 => 0,
                place => {
                    let at = places + usize::from(place) * 16 - 16;
                    fetch(at);
                    at
                }
            },
        });
        line.advance(|at| {
            let id = read::<u32>(at + 4);
            if id < 0x2000_0000 || id & 0x7f_ffff == 0 || id & 0x1c00_0000 == 0x1000_0000 {
                return 0;
            }
            let rows = global::<usize>(0x98d_4b40 + (id >> 15 & 0xff) as usize * 8);
            let row = rows + (id & 0x7fff) as usize * 8;
            fetch(row);
            row
        });
        line.advance(|row| {
            let asset = assets + usize::from(read::<u16>(row + 6)) * 16;
            fetch(asset);
            fetch(base() + 0x9c3_e1d0 + (read::<u32>(row) & 0xfff) as usize * 0x38);
            asset
        });
        let texture = |asset: usize| match read::<u8>(asset + 0xc).min(read(asset + 0xe)) {
            0 => 0,
            _ => read::<usize>(asset),
        };
        line.advance(|asset| match texture(asset) {
            0 => 0,
            texture => {
                fetch(texture + 0x28);
                asset
            }
        });
        line.advance(|asset| {
            if let texture @ 1.. = texture(asset) {
                fetch(read::<usize>(texture + 0x28) + 0x18);
            }
            0
        });
    }
}

unsafe extern "win64" fn refresh(group: usize) {
    FOUND.with(|found| unsafe {
        let found = &mut *found.get();
        found.group = 0;
        if read::<u32>(group + 0x8c0) != 0 {
            found.names.fill(0);
            found.places.fill(0);
            ahead(group, found);
            found.group = group;
        }
        title::<Refresh>(0x328_8090)(group);
    });
}

unsafe extern "win64" fn resolve(group: usize, name: u64) -> usize {
    FOUND.with(|found| unsafe {
        let found = found.get();
        let at = known(name);
        if (*found).group != group || (*found).names[at] != name {
            return title::<Resolve>(0x4ff_7610)(group, name);
        }
        match (*found).places[at] {
            0 => 0,
            place if title::<Loaded>(0x4da_b980)(place) => title::<Row>(0x4de_e900)(place),
            _ => 0,
        }
    })
}

pub(super) fn install() -> Result<(), ReplaceError> {
    place(
        "layers",
        &[],
        &[
            call(
                "layers_refresh",
                0x13b_d9c7,
                0x328_8090,
                refresh as *const () as usize,
            ),
            call(
                "layers_resolve",
                0x4ff_750a,
                0x4ff_7610,
                resolve as *const () as usize,
            ),
        ],
    )?;
    Ok(())
}
