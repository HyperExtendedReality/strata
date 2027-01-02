use super::{Pool, fan, part};
use crate::jobs::image::{Code, base, call, fetch, global, place, read, same, title, write};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};

const JOB: usize = 0x2e7_e1e0;
const LOCK: usize = 0x7ed_05a8;
const PIECE: u32 = 320;
const PIECES: u32 = 8;
const EMPTY: u32 = 0x3f_ffff;
const GROUP: usize = 0x110;
const FREE: u8 = 0x80;

type Lock = unsafe extern "win64" fn(usize);
type Every = unsafe extern "win64" fn(u32, usize);
type Look = unsafe extern "win64" fn(*mut Spots);
type Table = unsafe extern "win64" fn(usize, *const View);
type Settle = unsafe extern "win64" fn(usize, usize, u32);
type Wanted = unsafe extern "win64" fn(usize, *const View) -> u8;

#[repr(C, align(16))]
struct Spots {
    room: u32,
    count: u32,
    _reserved: [u32; 2],
    at: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct View {
    spots: usize,
    count: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Place {
    Object(u32),
    World,
    Listed(u32, u32),
}

#[derive(Clone, Copy)]
struct Held {
    item: usize,
    table: u32,
    slot: u32,
}

#[derive(Default)]
struct Space {
    tables: Vec<(Place, usize)>,
    held: Vec<Held>,
}

unsafe fn objects(first: u32, visit: &mut impl FnMut(Place, usize)) {
    unsafe {
        let pool = Pool::at(global(0x99a_b030));
        for slot in first..pool.size {
            if pool.holds(slot) {
                visit(Place::Object(slot), pool.item(slot) + 0x10);
            }
        }
    }
}

unsafe fn listed(from: (u32, u32), visit: &mut impl FnMut(Place, usize)) {
    unsafe {
        let map = global::<usize>(0xab7_ee48);
        let (room, items) = (read::<u32>(map), read::<usize>(map + 8));
        for slot in from.0..room {
            let entry = items + slot as usize * 0x18;
            if !read::<u32>(entry) & EMPTY == 0 {
                continue;
            }
            let mut i = if slot == from.0 { from.1 } else { 0 };
            while i < read::<u32>(entry + 0xc) {
                let list = read::<usize>(entry + 0x10);
                if i + 6 < read::<u32>(entry + 0xc) {
                    fetch(read::<usize>(list + (i as usize + 6) * 8).wrapping_add(0x110));
                }
                let object = read::<usize>(list + i as usize * 8);
                if object != 0 {
                    let table = read::<usize>(object + 0x110);
                    if table != 0 {
                        visit(Place::Listed(slot, i), table);
                    }
                }
                i += 1;
            }
        }
    }
}

unsafe fn every(after: Option<Place>, visit: &mut impl FnMut(Place, usize)) {
    unsafe {
        let first = match after {
            None => Some(0),
            Some(Place::Object(slot)) => Some(slot + 1),
            _ => None,
        };
        if let Some(first) = first {
            objects(first, visit);
            visit(Place::World, read(global::<usize>(0xab6_c900)));
        }
        let from = match after {
            Some(Place::Listed(slot, i)) => (slot, i + 1),
            _ => (0, 0),
        };
        listed(from, visit);
    }
}

impl Space {
    unsafe fn gather(&mut self) {
        self.tables.clear();
        self.held.clear();
        unsafe {
            every(None, &mut |place, table| {
                fetch(table);
                self.tables.push((place, table));
            });
            for i in 0..self.tables.len() {
                if let Some(&(_, ahead)) = self.tables.get(i + 8) {
                    let groups = read::<usize>(ahead + 8);
                    fetch(groups);
                    fetch(groups.wrapping_add(0x40));
                }
                let table = self.tables[i].1;
                let groups = read::<u32>(table) << 4 >> 4;
                let items = read::<usize>(table + 8);
                for group in 0..groups {
                    let at = items + group as usize * GROUP;
                    fetch(at + 2 * GROUP);
                    let marks = _mm_loadu_si128(at as *const __m128i);
                    let free = _mm_cmpeq_epi8(marks, _mm_set1_epi8(FREE as i8));
                    let mut full = !_mm_movemask_epi8(free) as u32 & 0xffff;
                    while full != 0 {
                        let slot = full.trailing_zeros();
                        full &= full - 1;
                        let item = read::<usize>(at + slot as usize * 16 + 0x18);
                        if item != 0 {
                            self.held.push(Held {
                                item,
                                table: i as u32,
                                slot: group << 4 | slot,
                            });
                        }
                    }
                }
            }
        }
    }
}

unsafe fn idle(model: usize) -> bool {
    unsafe {
        if read::<usize>(read::<usize>(model + 0xb0) + 0x48) == 0 {
            return true;
        }
        let count = read::<u32>(model + 0x44) as usize;
        let parts = read::<usize>(model + 0x48);
        (0..count).any(|i| read::<u8>(parts + i * 0x120 + 0xdd) & 4 != 0)
    }
}

unsafe fn changes(item: usize, view: &View) -> bool {
    unsafe {
        if read::<u32>(item + 0x28) != u32::MAX {
            return false;
        }
        let model = read::<usize>(item + 8);
        let wanted = title::<Wanted>(0x4f3_7580)(item, view) & 1 != 0;
        match (wanted, model) {
            (true, 0) => true,
            (false, 0) | (true, _) => false,
            (false, model) => !idle(model),
        }
    }
}

unsafe fn first_change(held: &[Held], view: &View) -> usize {
    let count = held.len() as u32;
    let first = AtomicU32::new(count);
    let pieces = (count / PIECE).clamp(1, PIECES);
    fan(pieces, &|piece| {
        let (start, end) = part(count, piece, pieces);
        for i in start..end {
            if i >= first.load(Ordering::Relaxed) {
                break;
            }
            unsafe {
                if let Some(ahead) = held.get(i as usize + 16).filter(|_| i + 16 < end) {
                    fetch(ahead.item);
                    fetch(ahead.item + 0x28);
                }
                if let Some(ahead) = held.get(i as usize + 8).filter(|_| i + 8 < end)
                    && read::<u32>(ahead.item + 0x28) == u32::MAX
                {
                    let rule = read::<usize>(ahead.item + 0x20);
                    fetch(rule);
                    fetch(rule.wrapping_add(0x40));
                }
                if changes(held[i as usize].item, view) {
                    first.fetch_min(i, Ordering::Relaxed);
                    break;
                }
            }
        }
    });
    first.into_inner() as usize
}

unsafe fn finish(table: usize, items: usize, slots: u32, from: u32, view: &View) {
    unsafe {
        for slot in from..slots {
            let group = items + (slot >> 4) as usize * GROUP;
            let slot = (slot & 15) as usize;
            if read::<u8>(group + slot) == FREE {
                continue;
            }
            let item = read::<usize>(group + slot * 16 + 0x18);
            if item != 0 {
                title::<Settle>(0x4f3_7510)(item, view.spots, view.count);
            }
        }
        write(table + 0x20, 1u8);
    }
}

unsafe fn split(space: &mut Space) -> (u64, u64) {
    unsafe {
        let lock = base() + LOCK;
        title::<Lock>(0x4b40)(lock);
        let updates = global::<usize>(0x92d_7da8);
        title::<Every>(0x552_0130)(read(updates + 0x1c), read(updates + 0x20));
        let mut spots = Spots {
            room: 2,
            count: 0,
            _reserved: [0; 2],
            at: [[0.0; 4]; 4],
        };
        title::<Look>(0x1fe_3fd0)(&mut spots);
        let view = View {
            spots: spots.at.as_ptr() as usize,
            count: spots.count,
        };
        space.gather();
        let first = first_change(&space.held, &view);
        let whole = space
            .held
            .get(first)
            .map_or(space.tables.len(), |held| held.table as usize);
        for &(_, table) in &space.tables[..whole] {
            write(table + 0x20, 1u8);
        }
        if let Some(held) = space.held.get(first) {
            let (place, table) = space.tables[whole];
            let items = read::<usize>(table + 8);
            let slots = read::<u32>(table) << 4;
            finish(table, items, slots, held.slot, &view);
            every(Some(place), &mut |_, table| {
                title::<Table>(0x4f3_73c0)(table, &view);
            });
        }
        let ends = global::<usize>(0x9e4_4ec8);
        title::<Every>(0x54a_6ee0)(read(ends + 4), read(ends + 8));
        title::<Lock>(0x4d9_dab0)(lock);
        (space.held.len() as u64, (space.held.len() - first) as u64)
    }
}

thread_local! {
    static SPACE: RefCell<Space> = RefCell::default();
}

unsafe extern "win64" fn sweep() {
    let mut space = SPACE.take();
    unsafe { split(&mut space) };
    SPACE.set(space);
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let known = [
        Code(
            0x2e7e1e0,
            0x2e7e541,
            "2c5c849634f6ad0873a68f93cfb1f9e655cfdeb00c93ff96720beb53e61d58f4",
        ),
        Code(
            0x4f373c0,
            0x4f374a1,
            "4b545f12f03ecd9141c9a38f8fefcf1fbb83bf82b3555ff1523e577715eed753",
        ),
        Code(
            0x4f374a6,
            0x4f37502,
            "5a5f407a12d9530eab8e36a41a87d747531651d950fdeec0b4c231564a4e9ad1",
        ),
        Code(
            0x4f37510,
            0x4f3757c,
            "649d2b72baa5b8ff292fbe647881f072bd26dd399732f0d4b12b9bf31d049565",
        ),
        Code(
            0x4f37580,
            0x4f37b68,
            "86e391dfb666af432e75f14ab741461ed54d4a7577fbeb845fc2c77e2f221dfa",
        ),
        Code(
            0x1600c0,
            0x16014e,
            "a05b7b6bfdc707051eed2feb4cd1760477eb3e54282c54cf1a922c67e36f2d8e",
        ),
    ];
    let with = sweep as *const () as usize;
    if same("prop tables", &known) {
        place(
            "sweeps_tables",
            &[],
            &[call("sweeps_tables", 0x29e_d4b4, JOB, with)],
        )?;
    }
    Ok(())
}
