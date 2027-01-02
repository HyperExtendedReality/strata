mod shapes;

use super::order::{Draw, List};
use super::twin::{Array, Own, Shape, TABLES, Twin};
use crate::jobs::fan::{hands, offer};
use crate::jobs::image::{Code, base, call, place, read, same};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::_rdtsc;
use std::cell::UnsafeCell;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const SEEN_END: usize = 0x957_f170;
const LATE: usize = 0x765_b1f0;
const EARLY: usize = 0x765_b1b0;
const PARTS: usize = 0x856_3b88;
const BODIES: usize = 0x856_3f08;
const PHASES: usize = 0x97d_fe58;
const FRAME: usize = 0x548;

const SHARE_TICKS: u32 = 100_000;

#[repr(C)]
struct Seen {
    entity: usize,
    distance: u32,
    state: u32,
    phases: u64,
    _views: u64,
}

const _: () = assert!(size_of::<Seen>() == 0x20);

#[repr(C)]
struct Phase {
    _head: u32,
    lists: u32,
    first: *mut List,
    view: usize,
}

type Scan = unsafe extern "win64" fn(*const Phase, u64);
type Take = unsafe extern "win64" fn(u32, usize) -> *mut u8;
type Give = unsafe extern "win64" fn(*mut u8);

pub(super) unsafe fn grow(
    room: &mut u32,
    count: u32,
    items: &mut *mut u8,
    extra: u32,
    size: usize,
) {
    let needed = count + extra;
    if needed <= *room {
        return;
    }
    let wanted = needed.max(*room + *room / 2);
    unsafe {
        let take = std::mem::transmute::<usize, Take>(base() + 0x4d9_c140);
        let give = std::mem::transmute::<usize, Give>(base() + 0x4d9_c130);
        let fresh = take(8, wanted as usize * size);
        ptr::copy_nonoverlapping(*items, fresh, count as usize * size);
        if !items.is_null() {
            give(*items);
        }
        *items = fresh;
    }
    *room = wanted;
}

unsafe fn append(to: *mut Array, from: &[*mut Array], size: usize) {
    unsafe {
        let extra = from.iter().map(|&array| (*array).count).sum::<u32>();
        if extra == 0 {
            return;
        }
        let to = &mut *to;
        grow(&mut to.room, to.count, &mut to.items, extra, size);
        for &array in from {
            let count = std::mem::take(&mut (*array).count);
            ptr::copy_nonoverlapping(
                (*array).items,
                to.items.add(to.count as usize * size),
                count as usize * size,
            );
            to.count += count;
        }
    }
}

struct Piece {
    twin: Twin,
    lists: Vec<List>,
    shared: Vec<(usize, u32)>,
    ticks: u32,
}

struct Crew {
    busy: AtomicBool,
    pieces: Vec<UnsafeCell<Piece>>,
}

unsafe impl Send for Crew {}
unsafe impl Sync for Crew {}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Main,
    Shade,
}

struct Marks {
    kind: Kind,
    original: usize,
    late: usize,
    crews: Vec<Crew>,
    costs: [AtomicU32; 64],
}

static MARKS: [OnceLock<Marks>; 2] = [const { OnceLock::new() }; 2];

struct Table {
    index: usize,
}

impl Table {
    unsafe fn of(view: usize) -> Option<Option<Self>> {
        match unsafe { read::<usize>(view + 0x770) } {
            0 => Some(None),
            group => {
                let index = usize::try_from(unsafe { read::<i32>(group + 0x184) }).ok()?;
                (index < TABLES).then_some(Some(Self { index }))
            }
        }
    }
}

impl Marks {
    unsafe fn cost(&self, phase: *const Phase) -> &AtomicU32 {
        let at = (phase as usize).wrapping_sub(base() + PHASES) % FRAME;
        &self.costs[at / size_of::<Phase>() % 64]
    }

    unsafe fn whole(&self, phase: *const Phase, mask: u64) {
        unsafe {
            let began = _rdtsc();
            std::mem::transmute::<usize, Scan>(self.original)(phase, mask);
            let ticks = _rdtsc().wrapping_sub(began).min(u64::from(u32::MAX));
            self.cost(phase).store(ticks as u32, Ordering::Relaxed);
        }
    }

    unsafe fn share(&self, phase: *const Phase, mask: u64) -> bool {
        unsafe {
            let first = crate::host::scene_pool::queue(base());
            let end = read::<usize>(base() + SEEN_END);
            let seen = end.saturating_sub(first) / size_of::<Seen>();
            let cost = self.cost(phase);
            let wanted = (cost.load(Ordering::Relaxed) / SHARE_TICKS).min(hands()) as usize;
            let Some(table) = Table::of((*phase).view) else {
                return false;
            };
            let Some(crew) = self.crews.iter().find(|crew| {
                wanted.min(crew.pieces.len()) > 1
                    && seen >= crew.pieces.len()
                    && !crew.busy.swap(true, Ordering::Acquire)
            }) else {
                return false;
            };
            let count = wanted.min(crew.pieces.len());
            let all = std::slice::from_raw_parts(first as *const Seen, seen);
            let cut = |at: usize| seen * at / count;
            let place = phase as usize;
            let late = (base() + self.late) as *mut Array;
            if self.kind == Kind::Main {
                (*late).count = 0;
            }
            offer(count as u32, &|index| {
                let index = index as usize;
                let piece = &mut *crew.pieces[index].get();
                let began = _rdtsc();
                let phase = &*(place as *const Phase);
                piece.scan(self, phase, mask, all, cut(index)..cut(index + 1));
                piece.ticks = _rdtsc().wrapping_sub(began).min(u64::from(u32::MAX)) as u32;
            });
            let pieces: Vec<&mut Piece> = crew.pieces[..count]
                .iter()
                .map(|piece| &mut *piece.get())
                .collect();
            self.gather(&*phase, table, late, &pieces);
            let ticks = pieces
                .iter()
                .map(|piece| u64::from(piece.ticks))
                .sum::<u64>();
            cost.store(ticks.min(u64::from(u32::MAX)) as u32, Ordering::Relaxed);
            if self.kind == Kind::Main {
                self.settle(&*phase, mask, all, pieces, cut);
            }
            crew.busy.store(false, Ordering::Release);
            true
        }
    }

    unsafe fn gather(
        &self,
        phase: &Phase,
        table: Option<Table>,
        late: *mut Array,
        pieces: &[&mut Piece],
    ) {
        unsafe {
            for index in 0..phase.lists as usize {
                let extra = pieces
                    .iter()
                    .map(|piece| piece.lists[index].count)
                    .sum::<u32>();
                if extra == 0 {
                    continue;
                }
                let to = &mut *phase.first.add(index);
                let items = (&raw mut to.draws).cast::<*mut u8>();
                grow(
                    &mut to.room,
                    to.count,
                    &mut *items,
                    extra,
                    size_of::<Draw>(),
                );
                for piece in pieces {
                    let from = &piece.lists[index];
                    if from.count != 0 {
                        ptr::copy_nonoverlapping(
                            from.draws,
                            to.draws.add(to.count as usize),
                            from.count as usize,
                        );
                        to.count += from.count;
                    }
                }
            }
            let own = |field: fn(*mut Own) -> *mut Array| {
                pieces
                    .iter()
                    .map(|piece| field(piece.twin.own))
                    .collect::<Vec<_>>()
            };
            append(
                late,
                &own(|own| &raw mut (*own).late),
                if self.kind == Kind::Main { 16 } else { 8 },
            );
            if let Some(Table { index }) = table {
                let of = |tables: usize| (base() + tables + index * size_of::<Array>()) as *mut _;
                let mine = |field: fn(*mut Own) -> *mut Array| {
                    own(field)
                        .into_iter()
                        .map(|first| first.add(index))
                        .collect::<Vec<_>>()
                };
                append(of(PARTS), &mine(|own| (&raw mut (*own).parts).cast()), 16);
                append(of(BODIES), &mine(|own| (&raw mut (*own).bodies).cast()), 24);
            }
        }
    }

    unsafe fn settle(
        &self,
        phase: &Phase,
        mask: u64,
        all: &[Seen],
        mut pieces: Vec<&mut Piece>,
        cut: impl Fn(usize) -> usize,
    ) {
        let mut shared: Vec<(usize, u32)> = Vec::new();
        for piece in &pieces {
            shared.extend_from_slice(&piece.shared);
        }
        shared.sort_unstable();
        let count = pieces.len();
        let home = |at: u32| (0..count).find(|&index| (at as usize) < cut(index + 1));
        for same in shared.chunk_by(|a, b| a.0 == b.0) {
            let (first, last) = (same[0].1, same[same.len() - 1].1);
            if home(first) != home(last) {
                let last = last as usize;
                unsafe { pieces[0].run(phase, mask, &all[last..last + 1]) };
            }
        }
    }
}

impl Twin {
    unsafe fn run(&self, phase: *const Phase, mask: u64, seen: &[Seen]) {
        unsafe {
            let ends = seen.as_ptr_range();
            (*self.own).begin = ends.start as usize;
            (*self.own).end = ends.end as usize;
            std::mem::transmute::<usize, Scan>(self.code)(phase, mask);
        }
    }
}

impl Piece {
    unsafe fn run(&mut self, phase: &Phase, mask: u64, seen: &[Seen]) {
        unsafe {
            let mine = Phase {
                first: self.lists.as_mut_ptr(),
                ..ptr::read(phase)
            };
            self.twin.run(&mine, mask, seen);
        }
    }

    unsafe fn scan(
        &mut self,
        marks: &Marks,
        phase: &Phase,
        mask: u64,
        all: &[Seen],
        range: std::ops::Range<usize>,
    ) {
        unsafe {
            while self.lists.len() < phase.lists as usize {
                self.lists.push(std::mem::zeroed());
            }
            for list in &mut self.lists {
                list.count = 0;
            }
            let own = &mut *self.twin.own;
            own.late.count = 0;
            for array in own.parts.iter_mut().chain(&mut own.bodies) {
                array.count = 0;
            }
            if marks.kind == Kind::Main {
                grow(
                    &mut own.late.room,
                    0,
                    &mut own.late.items,
                    range.len() as u32,
                    16,
                );
            }
            self.run(phase, mask, &all[range.clone()]);
            self.shared.clear();
            if marks.kind == Kind::Main {
                for (at, seen) in all[range.clone()].iter().enumerate() {
                    if seen.phases >> 8 & mask != 0 && seen.state & 1 != 0 {
                        let handler = read::<usize>(seen.entity + 0x28);
                        if read::<i16>(handler + 0x14) < 0 {
                            self.shared.push((handler, (range.start + at) as u32));
                        }
                    }
                }
            }
        }
    }
}

unsafe extern "win64" fn main(phase: *const Phase, mask: u64) {
    unsafe { scan(&MARKS[0], phase, mask) }
}

unsafe extern "win64" fn shade(phase: *const Phase, mask: u64) {
    unsafe { scan(&MARKS[1], phase, mask) }
}

unsafe fn scan(marks: &OnceLock<Marks>, phase: *const Phase, mask: u64) {
    let marks = marks.get().unwrap();
    unsafe {
        if !marks.share(phase, mask) {
            marks.whole(phase, mask);
        }
    }
}

struct Job {
    kind: Kind,
    shape: &'static Shape,
    late: usize,
    crews: usize,
    pieces: usize,
    name: &'static str,
    at: usize,
    with: unsafe extern "win64" fn(*const Phase, u64),
}

impl Job {
    fn marks(&self) -> Option<Marks> {
        let mut twins = self.shape.twins(self.crews * self.pieces)?.into_iter();
        let mut piece = || {
            Some(UnsafeCell::new(Piece {
                twin: twins.next()?,
                lists: Vec::new(),
                shared: Vec::new(),
                ticks: 0,
            }))
        };
        Some(Marks {
            kind: self.kind,
            original: base() + self.shape.start,
            late: self.late,
            crews: (0..self.crews)
                .map(|_| Crew {
                    busy: AtomicBool::new(false),
                    pieces: (0..self.pieces).map_while(|_| piece()).collect(),
                })
                .collect(),
            costs: [const { AtomicU32::new(0) }; 64],
        })
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    if !same(
        "draw scans",
        &[
            Code(
                0x3d_d460,
                0x3d_d581,
                "b7146cd1a941d48d81ab386428a37888ecf5e86e97eced7d70b633567c259c1d",
            ),
            Code(
                0x545_a750,
                0x545_af6d,
                "48a288afb247a3eceef78f615e3bb1404097463bf35e666503d324e57806eb15",
            ),
        ],
    ) {
        return Ok(());
    }
    let jobs = [
        Job {
            kind: Kind::Main,
            shape: &shapes::MAIN,
            late: LATE,
            crews: 1,
            pieces: 14,
            name: "draw scan",
            at: 0x3d_d519,
            with: main,
        },
        Job {
            kind: Kind::Shade,
            shape: &shapes::SHADE,
            late: EARLY,
            crews: 2,
            pieces: 8,
            name: "shadow draw scan",
            at: 0x3d_d525,
            with: shade,
        },
    ];
    for (job, slot) in jobs.iter().zip(&MARKS) {
        let Some(marks) = job.marks() else {
            crate::log::warn!(name = job.name, "draws: keeping the title's scan");
            continue;
        };
        let with = job.with as *const () as usize;
        if slot.set(marks).is_ok() {
            let call = call(job.name, job.at, job.shape.start, with);
            place(job.name, &[], &[call])?;
        }
    }
    Ok(())
}
