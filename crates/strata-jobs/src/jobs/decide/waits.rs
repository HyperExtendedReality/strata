use crate::jobs::image::{base, over, unchanged};
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};

const INDEX: u32 = 0x1_ffff;
const LAST: u32 = 0x1_fffe;
const NONE: u32 = 0xffff;
const SKIPPED: u16 = 0xffff;
const ORDERED: u8 = 5;
const EVERY: u8 = 4;
const MOST: usize = 0x800;
const HELD: usize = 32;

type Register = unsafe extern "win64" fn(*const Graph, u32, u32, *mut u8);
type Entities = unsafe extern "win64" fn(*mut u32, *const u16, u32);
type Slots = unsafe extern "win64" fn(*mut u16, *const u32, u32);
type Release = unsafe extern "win64" fn(*const Graph, *mut Slot, *mut u8, *mut u8);
type Finish = unsafe extern "win64" fn(*const Graph, u32, *mut u8);
type Launch = unsafe extern "win64" fn(*mut u8, u32, u32, u32);
type Filled = unsafe extern "win64" fn(*const Pool, *mut Node);
type Free = unsafe extern "win64" fn(*mut u8);

#[repr(C)]
struct Pool {
    nodes: *mut u8,
    stride: u32,
    capacity: u32,
    live: AtomicU32,
    _14: u32,
    pages: *const u8,
    head: AtomicU64,
    states: *mut u32,
    mask: u32,
}

#[repr(C)]
struct Node {
    stage: u16,
    chunk: u16,
    next: u32,
}

#[repr(C)]
struct Slot {
    last: u32,
    holds: AtomicU8,
    waiting: AtomicU8,
    _6: u16,
}

#[repr(C)]
struct Chunk {
    ids: *const u16,
    count: u16,
    _a: [u8; 0xe],
    pending: AtomicU16,
    _1a: u8,
    parked: u8,
    _1c: u32,
}

#[repr(C)]
struct Job {
    _0: [u8; 0x18],
    early: *mut Chunk,
    split: u16,
    _22: [u8; 0xe],
    late: *mut Chunk,
    _38: [u8; 0xb8],
    owner: *const u8,
}

#[repr(C)]
struct Stage {
    job: *const Job,
    _8: u32,
    size: i32,
    slots: *mut Slot,
    entities: Entities,
    convert: Slots,
    _28: [u8; 0x12],
    before: i16,
    _3c: u16,
    active: AtomicU16,
    _40: u64,
}

#[repr(C)]
struct Graph {
    _0: [u8; 0x24],
    width: u32,
    stages: *const Stage,
    _30: u64,
    order: *const u16,
    _40: [u8; 0x10],
    links: *const u8,
}

const _: () = {
    assert!(std::mem::offset_of!(Pool, live) == 0x10);
    assert!(std::mem::offset_of!(Pool, head) == 0x20);
    assert!(std::mem::offset_of!(Pool, mask) == 0x30);
    assert!(size_of::<Node>() == 8);
    assert!(size_of::<Slot>() == 8);
    assert!(std::mem::offset_of!(Chunk, pending) == 0x18);
    assert!(std::mem::offset_of!(Chunk, parked) == 0x1b);
    assert!(size_of::<Chunk>() == 0x20);
    assert!(std::mem::offset_of!(Job, split) == 0x20);
    assert!(std::mem::offset_of!(Job, late) == 0x30);
    assert!(std::mem::offset_of!(Job, owner) == 0xf0);
    assert!(std::mem::offset_of!(Stage, size) == 0xc);
    assert!(std::mem::offset_of!(Stage, slots) == 0x10);
    assert!(std::mem::offset_of!(Stage, before) == 0x3a);
    assert!(std::mem::offset_of!(Stage, active) == 0x3e);
    assert!(size_of::<Stage>() == 0x48);
    assert!(std::mem::offset_of!(Graph, stages) == 0x28);
    assert!(std::mem::offset_of!(Graph, order) == 0x38);
    assert!(std::mem::offset_of!(Graph, links) == 0x50);
};

struct Calls {
    pool: *const *const Pool,
    release: Release,
    finish: Finish,
    launch: Launch,
    filled: Filled,
    free: Free,
}

unsafe impl Send for Calls {}
unsafe impl Sync for Calls {}

static CALLS: OnceLock<Calls> = OnceLock::new();
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

const LISTS: [(usize, u64, usize); 5] = [
    (0x000, 0x78, 0x010),
    (0x3d0, 0x78, 0x3e0),
    (0x458, 0x40, 0x468),
    (0x668, 0x40, 0x678),
    (0x878, 0x40, 0x888),
];

#[repr(C, align(16))]
struct Batch(MaybeUninit<[u8; 0xaa0]>);

impl Batch {
    unsafe fn open(&mut self, owner: *const u8) -> *mut u8 {
        unsafe {
            let to: *mut u8 = self.0.as_mut_ptr().cast();
            for (list, capacity, inline) in LISTS {
                to.add(list).cast::<u64>().write(capacity);
                to.add(list + 8).cast::<*mut u8>().write(to.add(inline));
            }
            let shared = owner.add(0x80).cast::<*const u8>().read();
            to.add(0xa88).cast::<u64>().write(0);
            to.add(0xa90)
                .cast::<u64>()
                .write(shared.add(0xb8).cast::<u64>().read());
            to.add(0xa98).write(0);
            to
        }
    }

    unsafe fn close(&mut self, free: Free) {
        unsafe {
            let from: *mut u8 = self.0.as_mut_ptr().cast();
            for (list, _, inline) in LISTS.into_iter().rev() {
                let held = from.add(list + 8).cast::<*mut u8>().read();
                if held != from.add(inline) && !held.is_null() {
                    free(held);
                }
            }
        }
    }
}

impl Pool {
    unsafe fn at(&self, index: u32) -> *mut Node {
        unsafe {
            self.nodes
                .add(index.wrapping_mul(self.stride) as usize)
                .cast()
        }
    }

    unsafe fn take(&self, taken: &mut [u32; HELD], wanted: usize) -> usize {
        let mut head = self.head.load(Ordering::Acquire);
        'fresh: loop {
            let mut next = head as u32;
            let mut count = 0;
            while count < wanted && next != LAST {
                if next >= self.capacity {
                    head = self.head.load(Ordering::Acquire);
                    continue 'fresh;
                }
                taken[count] = next;
                count += 1;
                next = unsafe { self.states.add(next as usize).read_volatile() } & INDEX;
            }
            if count == 0 {
                unsafe { std::arch::asm!("int3") };
                std::process::abort();
            }
            match self.head.compare_exchange(
                head,
                head >> 32 << 32 | u64::from(next),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.live.fetch_add(count as u32, Ordering::AcqRel);
                    for &index in &taken[..count] {
                        unsafe {
                            let state = self.states.add(index as usize);
                            state.write(state.read() | self.mask);
                        }
                    }
                    return count;
                }
                Err(now) => head = now,
            }
        }
    }
}

struct Waiter<'a> {
    calls: &'a Calls,
    pool: &'a Pool,
    graph: *const Graph,
    chunk: *mut Chunk,
    stage: u16,
    index: u16,
    out: *mut u8,
    launched: u8,
    held: [MaybeUninit<*mut Slot>; HELD],
    count: usize,
}

impl Waiter<'_> {
    #[inline(always)]
    unsafe fn look(&mut self, slot: *mut Slot) {
        unsafe {
            if (*slot).waiting.load(Ordering::Acquire) != 1
                || (*slot).holds.load(Ordering::Acquire) == 0
            {
                return;
            }
            if (*slot).holds.fetch_add(1, Ordering::AcqRel) == 0 {
                (*slot).holds.store(0, Ordering::Release);
                return;
            }
            self.held[self.count].write(slot);
            self.count += 1;
            if self.count == HELD {
                self.wait();
            }
        }
    }

    #[inline(never)]
    unsafe fn wait(&mut self) {
        unsafe {
            let count = std::mem::take(&mut self.count);
            if count == 0 {
                return;
            }
            let pool = self.pool;
            (*self.chunk)
                .pending
                .fetch_add(count as u16, Ordering::AcqRel);
            let mut taken = [0; HELD];
            let mut done = 0;
            while done < count {
                let got = pool.take(&mut taken, count - done);
                for (place, &index) in taken[..got].iter().enumerate() {
                    let slot = self.held[done + place].assume_init();
                    self.join(index, slot);
                }
                done += got;
            }
        }
    }

    unsafe fn join(&mut self, index: u32, slot: *mut Slot) {
        unsafe {
            let pool = self.pool;
            let node = pool.at(index);
            if !pool.pages.is_null() {
                (self.calls.filled)(pool, node);
            }
            let last = (*slot).last;
            (*slot).last = index;
            let next = if last == NONE {
                index
            } else {
                let last = pool.at(last & INDEX);
                ptr::replace(&raw mut (*last).next, index)
            };
            node.write(Node {
                stage: self.stage,
                chunk: self.index,
                next,
            });
            if (*slot).holds.fetch_sub(1, Ordering::AcqRel) == 1 {
                (*slot).waiting.store(0, Ordering::Release);
                (self.calls.release)(self.graph, slot, self.out, &mut self.launched);
            }
        }
    }
}

unsafe fn register(calls: &Calls, graph: *const Graph, stage: u32, index: u32, out: *mut u8) {
    unsafe {
        let own = (*graph).stages.add(stage as usize);
        let job = (*own).job;
        let split = u32::from((*job).split);
        let chunk = if split > index {
            (*job).early.add(index as usize)
        } else {
            (*job).late.add((index - split) as usize)
        };
        (*chunk).parked = 0;
        let count = usize::from((*chunk).count);
        if count == 0 {
            return;
        }
        let ids = (*chunk).ids;
        let slots = (*own).slots;
        for i in 0..count {
            let slot = slots.add(usize::from(ids.add(i).read()));
            (*slot).waiting.store(1, Ordering::Release);
            (*slot).holds.store(1, Ordering::Release);
        }
        if (*own).before == 0 {
            return;
        }
        (*chunk).pending.fetch_add(1, Ordering::SeqCst);

        let count = count.min(MOST);
        let mut batch = MaybeUninit::<Batch>::uninit();
        let kept = out.is_null();
        let out = if kept {
            (*batch.as_mut_ptr()).open((*job).owner)
        } else {
            out
        };
        let mut entities = MaybeUninit::<[u32; MOST]>::uninit();
        let mut found = MaybeUninit::<[u16; MOST]>::uninit();
        let entities: *mut u32 = entities.as_mut_ptr().cast();
        let found: *mut u16 = found.as_mut_ptr().cast();
        let mut read = false;
        let mut waiter = Waiter {
            calls,
            pool: &**calls.pool,
            graph,
            chunk,
            stage: stage as u16,
            index: index as u16,
            out,
            launched: 0,
            held: [MaybeUninit::uninit(); HELD],
            count: 0,
        };
        let links = (*graph)
            .links
            .add((*graph).width.wrapping_mul(stage) as usize);
        let (stages, order) = ((*graph).stages, (*graph).order);
        for place in (0..(*own).before.max(0) as usize).rev() {
            let other = order.add(place).read();
            let link = links.add(usize::from(other)).read();
            if link & ORDERED == 0 {
                continue;
            }
            let theirs = stages.add(usize::from(other));
            let active = &(*theirs).active;
            if active.load(Ordering::SeqCst) == 0 {
                continue;
            }
            if active.fetch_add(1, Ordering::AcqRel) == 0 {
                active.store(0, Ordering::Release);
                continue;
            }
            let slots = (*theirs).slots;
            if link & EVERY != 0 {
                for i in 0..(*theirs).size.clamp(0, MOST as i32) as usize {
                    waiter.look(slots.add(i));
                }
            } else {
                let found = if (*theirs).convert as usize == (*own).convert as usize {
                    ids
                } else {
                    if !read {
                        ((*own).entities)(entities, ids, count as u32);
                        read = true;
                    }
                    ((*theirs).convert)(found, entities, count as u32);
                    found.cast_const()
                };
                for i in 0..count {
                    let slot = found.add(i).read();
                    if slot != SKIPPED {
                        waiter.look(slots.add(usize::from(slot)));
                    }
                }
            }
            waiter.wait();
            if active.fetch_sub(1, Ordering::AcqRel) == 1 {
                (calls.finish)(graph, u32::from(other), out);
            }
        }
        if waiter.launched & 1 != 0 {
            (calls.launch)(out, 0, 7, 4);
        }
        if (*chunk).pending.fetch_sub(1, Ordering::AcqRel) != 1 {
            (*chunk).parked = 1;
        }
        if kept {
            (*batch.as_mut_ptr()).close(calls.free);
        }
    }
}

unsafe extern "win64" fn hook(graph: *const Graph, stage: u32, index: u32, out: *mut u8) {
    unsafe {
        if let Some(calls) = CALLS.get() {
            return register(calls, graph, stage, index, out);
        }
        std::mem::transmute::<usize, Register>(ORIGINAL.load(Ordering::Relaxed))(
            graph, stage, index, out,
        )
    }
}

pub(super) fn install() {
    if !unchanged(
        0x503_6370,
        0x503_6f0c,
        "81c2c999636a0480c2db1f1b6d237f4aee9ef33abd39185be538dc3c8ae396de",
    ) {
        crate::log::warn!("waiting jobs: keeping the title's own");
        return;
    }
    let calls = unsafe {
        Calls {
            pool: (base() + 0x764_9c50) as *const *const Pool,
            release: std::mem::transmute::<usize, Release>(base() + 0x4e7_f170),
            finish: std::mem::transmute::<usize, Finish>(base() + 0x4ff_ff90),
            launch: std::mem::transmute::<usize, Launch>(base() + 0x5_60b0),
            filled: std::mem::transmute::<usize, Filled>(base() + 0x4_c030),
            free: std::mem::transmute::<usize, Free>(base() + 0x4d9_c130),
        }
    };
    if CALLS.set(calls).is_err() {
        return;
    }
    over(
        "waiting_jobs",
        0x503_6370,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        &[],
        hook as *const () as usize,
        &ORIGINAL,
    );
}
