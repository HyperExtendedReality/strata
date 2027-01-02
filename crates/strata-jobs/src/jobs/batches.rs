use crate::patching::replace::{Entry, ReplaceError, replace_all};
use std::arch::x86_64::_rdtsc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const GROUPS: usize = 7;
const PIECE_TICKS: u64 = 85_000;
const MOST: u32 = 0x7fff;
const SCALE: u64 = 64;

static COSTS: [AtomicU32; GROUPS] = [const { AtomicU32::new(0) }; GROUPS];

#[repr(C)]
struct Span {
    first: usize,
    end: usize,
}

const ITEM: usize = 32;

impl Span {
    fn items(&self) -> u32 {
        ((self.end - self.first) / ITEM) as u32
    }
}

#[repr(C)]
struct Sweep {
    group: u32,
    most: u32,
    least: u32,
    _reserved: u32,
    jobs: *mut u8,
}

const _: () = assert!(std::mem::offset_of!(Sweep, jobs) == 0x10);

type Pieces = unsafe extern "win64" fn(u32, u32, u32) -> u32;
type Find = unsafe extern "win64" fn(*mut Span, u32) -> *mut Span;
type Walk = unsafe extern "win64" fn(*const Span, i32, u32);
type Issue = unsafe extern "win64" fn(*mut u8, u32, u32);
type Close = unsafe extern "win64" fn(*mut u8, u32) -> bool;

struct Title {
    pieces: Pieces,
    find: Find,
    walk: Walk,
    issue: Issue,
    close: Close,
}

static TITLE: OnceLock<Title> = OnceLock::new();

fn span(title: &Title, group: u32) -> Span {
    let mut span = Span { first: 0, end: 0 };
    unsafe { (title.find)(&raw mut span, group) };
    span
}

fn pieces(title: &Title, sweep: &Sweep, items: u32) -> u32 {
    let own = unsafe { (title.pieces)(items, sweep.most, sweep.least) };
    let cost = COSTS
        .get(sweep.group as usize)
        .map_or(0, |cost| cost.load(Ordering::Relaxed));
    if cost == 0 {
        return own;
    }
    let ticks = u64::from(items) * u64::from(cost) / SCALE;
    let wanted = ticks.div_ceil(PIECE_TICKS) as u32;
    wanted.clamp(own, sweep.most.max(own)).min(MOST)
}

unsafe extern "win64" fn divide(sweep: *const Sweep) -> bool {
    let title = TITLE.get().unwrap();
    unsafe {
        let sweep = &*sweep;
        let count = pieces(title, sweep, span(title, sweep.group).items());
        for piece in 0..count {
            (title.issue)(sweep.jobs, count << 16 | piece, 7);
        }
        (title.close)(sweep.jobs, u32::MAX)
    }
}

unsafe extern "win64" fn sweep(group: *const u32, job: *const u8) {
    let title = TITLE.get().unwrap();
    unsafe {
        let group = group.read();
        let packed = job.add(0x20).cast::<u32>().read();
        let (count, piece) = (packed as i32 >> 16, packed & 0xffff);
        let span = span(title, group);
        let started = _rdtsc();
        (title.walk)(&raw const span, count, piece);
        let ticks = _rdtsc().wrapping_sub(started).min(1 << 26);
        let items = u64::from(span.items()) / count.max(1) as u64;
        if let Some(cost) = COSTS.get(group as usize)
            && items >= 16
        {
            let old = u64::from(cost.load(Ordering::Relaxed));
            let new = ticks * SCALE / items;
            let next = if old == 0 { new } else { (old * 63 + new) / 64 };
            cost.store(next.clamp(1, 1 << 24) as u32, Ordering::Relaxed);
        }
    }
}

const DIVIDE: usize = 0x3d7_4d40;
const PIECE: usize = 0x3d7_4de0;
const PIECES_CALL: usize = 0x3d7_4d6c;
const WALK_CALL: usize = 0x3d7_4e09;

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let code = |at: usize, len: usize| unsafe {
        std::slice::from_raw_parts((base + at) as *const u8, len)
    };
    let same = |at: usize, len: usize, call: usize, digest: &str| {
        let mut code = code(at, len).to_vec();
        code[call - at + 1..][..4].fill(0);
        code[call - at] == 0xe8 && blake3::hash(&code).to_hex().as_str() == digest
    };
    if !same(
        DIVIDE,
        0x6d,
        PIECES_CALL,
        "e37cfc79c76aa5fa94ace660ddbdbfb06e41d3b16a63345bfea111ff66b96872",
    ) || !same(
        PIECE,
        0x37,
        WALK_CALL,
        "bdbb7bdbc78c3eb36cf0f6b34cece57f1f4d4b1d4c5b630ec4605e3a7de12c40",
    ) {
        crate::log::warn!("component sweeps: keeping the title's batches, instructions differ");
        return Ok(());
    }
    let called = |at: usize| {
        let offset = i32::from_le_bytes(code(at + 1, 4).try_into().unwrap());
        (base + at + 5).wrapping_add_signed(offset as isize)
    };
    let title = unsafe {
        Title {
            pieces: std::mem::transmute::<usize, Pieces>(called(PIECES_CALL)),
            find: std::mem::transmute::<usize, Find>(base + 0x546_c720),
            walk: std::mem::transmute::<usize, Walk>(called(WALK_CALL)),
            issue: std::mem::transmute::<usize, Issue>(base + 0x52e_6d40),
            close: std::mem::transmute::<usize, Close>(base + 0x4e6_a4b0),
        }
    };
    if TITLE.set(title).is_err() {
        return Ok(());
    }
    let entries = [
        Entry {
            name: "component_sweep_divide",
            at: base + DIVIDE,
            expected: code(DIVIDE, 8),
            with: divide as *const () as usize,
        },
        Entry {
            name: "component_sweep_piece",
            at: base + PIECE,
            expected: code(PIECE, 7),
            with: sweep as *const () as usize,
        },
    ];
    match unsafe { replace_all(&entries, &[]) } {
        Ok(_) => Ok(()),
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            crate::log::warn!(%error, "component sweeps: keeping the title's batches");
            Ok(())
        }
    }
}
