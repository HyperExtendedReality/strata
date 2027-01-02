use super::{Trust, assets};
use crate::jobs::image::{Code, base, entry, place, read, same};
use crate::patching::replace::ReplaceError;
use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};

static TRUST: Trust = Trust::new("mesh tables");

const PLANS: usize = 8192;
const ROOM: usize = 44;
const LEVELS: usize = 4;
const COUNT: u32 = 0x7fff;
const WIDTH: u64 = 0x7f_ffff;
const OPAQUE: u32 = 0x600_0000;
const WINDOW: usize = 0xa94_3aa0;
const LIMITS: usize = 0x646_d510;
const START: usize = 0x35a_41f1;
const SHARED: usize = 0x35a_4a0b;
const DRAWS: usize = 0x20;

const WHOLE: u64 = 1 << 48;
const SOLID: u64 = 1 << 47;

#[repr(C, align(64))]
struct Plan {
    seal: AtomicU64,
    turn: AtomicU32,
    levels: AtomicU32,
    parts: AtomicU32,
    more: AtomicU32,
    rows: [AtomicU64; ROOM],
}

#[derive(Clone, Copy, PartialEq)]
struct Meshes {
    parts: [u8; LEVELS],
    present: u8,
    small: u8,
    rows: [u64; ROOM],
}

static PLAN: [Plan; PLANS] = [const {
    Plan {
        seal: AtomicU64::new(0),
        turn: AtomicU32::new(0),
        levels: AtomicU32::new(0),
        parts: AtomicU32::new(0),
        more: AtomicU32::new(0),
        rows: [const { AtomicU64::new(0) }; ROOM],
    }
}; PLANS];
static RESUME: AtomicUsize = AtomicUsize::new(0);
static DONE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static VIEW: Cell<usize> = const { Cell::new(0) };
    static SUMS: Cell<[u32; 4]> = const { Cell::new([0; 4]) };
}

impl Meshes {
    const EMPTY: Self = Self {
        parts: [0; LEVELS],
        present: 0,
        small: 0,
        rows: [0; ROOM],
    };

    fn len(&self) -> usize {
        self.parts.iter().map(|&n| usize::from(n)).sum()
    }

    unsafe fn walk(base: usize, shape: usize, sorted: bool) -> Option<Self> {
        unsafe {
            let mut found = Self::EMPTY;
            let mut len = 0;
            let window = read::<usize>(base + WINDOW);
            for level in 0..LEVELS {
                let models = read::<usize>(shape + 0x50 + level * 8);
                if models == 0 {
                    continue;
                }
                found.present |= 1 << level;
                let first = len;
                for i in 0..usize::from(read::<u16>(models + 8)) {
                    let model = read::<usize>(read::<usize>(models) + i * 8);
                    if model == 0 {
                        continue;
                    }
                    let plain = !sorted
                        || read::<i16>(model + 0x14) < 0
                        || read::<u8>(model + 0x35) & 1 != 0;
                    for part in 0..usize::from(read::<u16>(model + 0x36)) {
                        let row = found.rows.get_mut(len)?;
                        len += 1;
                        let mesh = read::<usize>(read::<usize>(model + 8) + part * 8);
                        let buffer = read::<usize>(mesh + 0x40);
                        if buffer == 0 {
                            continue;
                        }
                        let layout = read::<u64>(buffer + 8);
                        found.small += u8::from(is_small(layout));
                        *row = u64::from(layout as u32 & COUNT) << 32;
                        if plain {
                            continue;
                        }
                        let names = read::<usize>(model + 0x20);
                        let materials = read::<usize>(read::<usize>(shape + 0x10) + 0x10);
                        let name = usize::from(read::<u16>(names + part * 2));
                        let material = read::<usize>(materials + name * 8);
                        let view = read::<usize>(read::<usize>(buffer) + 0x28);
                        let at = read::<usize>(view + 0x18).wrapping_sub(window) >> 5;
                        let solid = read::<u8>(material + 0x39) & 0x7f == 3;
                        *row |= WHOLE | u64::from(solid) * SOLID | u64::from(at as u32);
                    }
                }
                found.parts[level] = (len - first) as u8;
            }
            Some(found)
        }
    }

    unsafe fn write(
        &self,
        table: *mut u32,
        sorted: bool,
        kind: u32,
        copies: u32,
        limit: u32,
    ) -> (u32, u32) {
        let (mut most, mut most_groups) = (0u32, 0u32);
        let (mut last, mut last_groups) = (0u32, 0u32);
        let mut at = 0;
        for level in 0..LEVELS {
            if self.present >> level & 1 == 0 {
                continue;
            }
            let (mut count, mut groups) = (0u32, 0u32);
            for _ in 0..self.parts[level] {
                let row = self.rows[at];
                let size = (row >> 32) as u32 & COUNT;
                let out = unsafe { table.add(at * 3) };
                at += 1;
                if sorted && row & WHOLE != 0 {
                    let sets = (size + 63) >> 6;
                    let kind = if row & SOLID != 0 {
                        kind & OPAQUE
                    } else {
                        kind
                    };
                    unsafe {
                        out.write(row as u32);
                        out.add(1).write(kind | sets);
                        out.add(2).write(size);
                    }
                    count = count.wrapping_add(size.wrapping_mul(copies));
                    groups = groups.wrapping_add(sets.wrapping_mul(copies));
                } else {
                    unsafe {
                        out.write(0);
                        out.add(1).write(size);
                    }
                }
            }
            most = most.max(last.wrapping_add(count));
            most_groups = most_groups.max(last_groups.wrapping_add(groups));
            (last, last_groups) = (count, groups);
        }
        if most_groups > limit {
            for (i, row) in self.rows[..at].iter().enumerate() {
                unsafe {
                    table.add(i * 3).write(0);
                    table.add(i * 3 + 1).write((row >> 32) as u32 & COUNT);
                }
            }
            most_groups = 0;
        }
        (most_groups, most)
    }
}

impl Plan {
    #[inline(always)]
    fn known(&self, seal: u64, levels: u32) -> Option<Meshes> {
        let turn = self.turn.load(Ordering::Acquire);
        if turn & 1 != 0
            || self.seal.load(Ordering::Relaxed) != seal
            || self.levels.load(Ordering::Relaxed) != levels
        {
            return None;
        }
        let [present, small, ..] = self.more.load(Ordering::Relaxed).to_le_bytes();
        let mut found = Meshes {
            parts: self.parts.load(Ordering::Relaxed).to_le_bytes(),
            present,
            small,
            ..Meshes::EMPTY
        };
        let len = found.len().min(ROOM);
        for (to, row) in found.rows[..len].iter_mut().zip(&self.rows) {
            *to = row.load(Ordering::Relaxed);
        }
        fence(Ordering::Acquire);
        (self.turn.load(Ordering::Relaxed) == turn).then_some(found)
    }

    fn fits(&self, seal: u64) -> bool {
        let held = self.seal.load(Ordering::Relaxed);
        held == 0 || held != seal && held >> 28 == seal >> 28
    }

    fn keep(&self, seal: u64, levels: u32, found: &Meshes) {
        let turn = self.turn.load(Ordering::Relaxed);
        if turn & 1 != 0
            || self
                .turn
                .compare_exchange(turn, turn + 1, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        fence(Ordering::Release);
        self.seal.store(seal, Ordering::Relaxed);
        self.levels.store(levels, Ordering::Relaxed);
        self.parts
            .store(u32::from_le_bytes(found.parts), Ordering::Relaxed);
        self.more.store(
            u32::from_le_bytes([found.present, found.small, 0, 0]),
            Ordering::Relaxed,
        );
        for (to, row) in self.rows.iter().zip(&found.rows[..found.len()]) {
            to.store(*row, Ordering::Relaxed);
        }
        self.turn.store(turn.wrapping_add(2), Ordering::Release);
    }
}

fn is_small(layout: u64) -> bool {
    layout as u32 & COUNT == 1 && (layout >> 40 & WIDTH).max(layout >> 16 & WIDTH) < 0x41
}

#[inline(always)]
unsafe fn levels(shape: usize) -> u32 {
    let levels = unsafe { read::<[u64; LEVELS]>(shape + 0x50) };
    let mixed = levels.iter().fold(0u64, |mixed, level| {
        (mixed ^ level).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    });
    (mixed >> 32) as u32
}

#[inline(always)]
unsafe fn add(at: usize, n: u32) {
    let view = VIEW.get();
    let place = at.wrapping_sub(view.wrapping_add(DRAWS)) / 4;
    if view != 0 && place < 4 {
        let mut sums = SUMS.get();
        sums[place] = sums[place].wrapping_add(n);
        SUMS.set(sums);
    } else {
        unsafe { AtomicU32::from_ptr(at as *mut u32) }.fetch_add(n, Ordering::SeqCst);
    }
}

pub(in crate::jobs) unsafe fn together(view: usize, build: impl FnOnce()) {
    if view == 0 || VIEW.get() != 0 {
        return build();
    }
    VIEW.set(view);
    build();
    VIEW.set(0);
    for (i, n) in SUMS.replace([0; 4]).into_iter().enumerate() {
        if n != 0 {
            let at = (view + DRAWS + i * 4) as *mut u32;
            unsafe { AtomicU32::from_ptr(at) }.fetch_add(n, Ordering::SeqCst);
        }
    }
}

unsafe extern "win64" fn fill(table: *mut u32, actor: usize, node: usize, stack: usize) -> i64 {
    unsafe {
        let base = base();
        let shape = read::<usize>(actor + 8);
        let Some(seal) = assets::seal(shape).filter(|_| TRUST.holds()) else {
            return -1;
        };
        let sorted = read::<u32>(stack + 0x6c) & 1 != 0;
        let levels = levels(shape) ^ u32::from(sorted);
        let mixed = assets::spread(seal ^ u64::from(sorted) << 63);
        let first = (mixed >> 51) as usize & !1;
        let ways = [&PLAN[first], &PLAN[first + 1]];
        let found = match ways.iter().find_map(|plan| plan.known(seal, levels)) {
            Some(found) => {
                if TRUST.sampled() && Meshes::walk(base, shape, sorted) != Some(found) {
                    TRUST.differs(shape);
                    return -1;
                }
                found
            }
            None => {
                let Some(found) = Meshes::walk(base, shape, sorted) else {
                    return -1;
                };
                let to = ways
                    .iter()
                    .position(|plan| plan.fits(seal))
                    .unwrap_or((mixed >> 40) as usize & 1);
                ways[to].keep(seal, levels, &found);
                found
            }
        };
        let view = read::<usize>(node + 0x80);
        let limit = read::<u32>(base + LIMITS + read::<u32>(view + 4) as usize * 4);
        let (groups, most) =
            found.write(table, sorted, read(stack + 0x50), read(stack + 0x58), limit);
        ((node + 0x94) as *mut u32).write_unaligned(groups);
        add(view + DRAWS, 1);
        add(view + DRAWS + 4, most);
        i64::from(found.small)
    }
}

#[unsafe(naked)]
unsafe extern "win64" fn table() {
    core::arch::naked_asm!(
        "mov dword ptr [rsp + 0x50], edi",
        "mov rcx, rax",
        "mov rdx, r15",
        "mov r8, r14",
        "mov r9, rsp",
        "sub rsp, 0x20",
        "call {fill}",
        "add rsp, 0x20",
        "test rax, rax",
        "js 3f",
        "mov r12d, eax",
        "mov qword ptr [rsp + 0x88], rsi",
        "jmp qword ptr [rip + {done}]",
        "3:",
        "mov rax, qword ptr [r14 + 0x88]",
        "mov r13, rax",
        "jmp qword ptr [rip + {resume}]",
        fill = sym fill,
        done = sym DONE,
        resume = sym RESUME,
    );
}

unsafe extern "win64" fn small(at: usize, n: u32) {
    unsafe { add(at, n) };
}

#[unsafe(naked)]
unsafe extern "win64" fn shared() {
    core::arch::naked_asm!(
        "mov rcx, qword ptr [rsp + 0x60]",
        "lea rcx, [rcx + rax + 0x28]",
        "mov edx, r12d",
        "sub rsp, 0x20",
        "call {small}",
        "add rsp, 0x20",
        "jmp qword ptr [rip + {after}]",
        small = sym small,
        after = sym AFTER,
    );
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let code = [
        Code(
            0x35a_3b80,
            0x35a_4ba3,
            "a5de75dc2e338da77b75831550a652fa5ebdbbc849c5d12dc7a376c12436ca04",
        ),
        Code(
            0x35a_4bb0,
            0x35a_4be1,
            "1255f23b4a87fc084d8954273d02dc22c9cdd47341ab48dad18370943d5ab067",
        ),
    ];
    if !same("mesh tables", &code) {
        return Ok(());
    }
    RESUME.store(base() + 0x35a_41f8, Ordering::Release);
    DONE.store(base() + 0x35a_46c3, Ordering::Release);
    AFTER.store(base() + 0x35a_4a16, Ordering::Release);
    place(
        "mesh tables",
        &[
            entry(
                "mesh_tables",
                START,
                &[0x49, 0x89, 0xc5, 0x89, 0x7c, 0x24, 0x50],
                table as *const () as usize,
            ),
            entry(
                "mesh_tables_shared",
                SHARED,
                &[
                    0x48, 0x8b, 0x4c, 0x24, 0x60, 0xf0, 0x44, 0x01, 0x64, 0x01, 0x28,
                ],
                shared as *const () as usize,
            ),
        ],
        &[],
    )?;
    Ok(())
}
