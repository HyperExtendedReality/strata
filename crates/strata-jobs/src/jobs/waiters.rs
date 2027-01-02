use super::image::{Code, entry, place, same, title};
use crate::patching::replace::ReplaceError;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};

const INDEX: u32 = 0x1_ffff;
const ROUND: u32 = !INDEX;
const NONE: u32 = 0xffff;
const TAG: u64 = 1 << 32;
const STAGE: usize = 0x48;

#[repr(C)]
struct Pool {
    nodes: *mut u8,
    stride: u32,
    _capacity: u32,
    live: AtomicU32,
    _reserved: u32,
    pages: *const u8,
    head: AtomicU64,
    states: *mut u32,
    _mask: u32,
}

#[repr(C)]
struct Node {
    stage: i16,
    chunk: i16,
    next: u32,
}

const _: () = {
    assert!(std::mem::offset_of!(Pool, live) == 0x10);
    assert!(std::mem::offset_of!(Pool, pages) == 0x18);
    assert!(std::mem::offset_of!(Pool, head) == 0x20);
    assert!(std::mem::offset_of!(Pool, states) == 0x28);
    assert!(std::mem::offset_of!(Node, next) == 4);
};

const LISTS: [(usize, u64, usize); 5] = [
    (0x000, 0x78, 0x010),
    (0x3d0, 0x78, 0x3e0),
    (0x458, 0x40, 0x468),
    (0x668, 0x40, 0x678),
    (0x878, 0x40, 0x888),
];
const FRAME: usize = 0xaa0;

#[repr(C, align(16))]
struct Frame {
    _lead: u64,
    bytes: MaybeUninit<[u8; FRAME]>,
}

type Ready = unsafe extern "win64" fn(*const u8, i32, *mut u8) -> u8;
type Launch = unsafe extern "win64" fn(*mut u8, u32, u32, u32);
type Emptied = unsafe extern "win64" fn(*const Pool, *mut u8);
type Free = unsafe extern "win64" fn(*mut u8);

struct Title {
    pool: *const *const Pool,
    ready: Ready,
    launch: Launch,
    emptied: Emptied,
    free: Free,
}

unsafe impl Send for Title {}
unsafe impl Sync for Title {}

static TITLE: OnceLock<Title> = OnceLock::new();
unsafe fn read<T: Copy>(at: *const u8, offset: usize) -> T {
    unsafe { at.add(offset).cast::<T>().read_unaligned() }
}

struct Freed<'a> {
    pool: &'a Pool,
    top: u32,
    bottom: u32,
    round: u32,
    nodes: u32,
}

impl<'a> Freed<'a> {
    fn new(pool: &'a Pool) -> Self {
        Self {
            pool,
            top: 0,
            bottom: 0,
            round: 0,
            nodes: 0,
        }
    }

    unsafe fn add(&mut self, index: u32) {
        unsafe {
            let state = self.pool.states.add(index as usize);
            let old = state.read() & ROUND;
            let round = if old == ROUND {
                0x2_0000
            } else {
                old + 0x2_0000
            };
            if self.nodes == 0 {
                self.bottom = index;
                self.round = round;
            } else {
                state.write(self.top | round);
            }
            self.top = index;
            self.nodes += 1;
        }
    }

    unsafe fn give_back(&mut self) {
        if self.nodes == 0 {
            return;
        }
        let pool = self.pool;
        pool.live.fetch_sub(self.nodes, Ordering::AcqRel);
        let mut head = pool.head.load(Ordering::Acquire);
        loop {
            let below = head as u32 & INDEX;
            unsafe {
                pool.states
                    .add(self.bottom as usize)
                    .write(below | self.round);
            }
            let next = (head & !(TAG - 1)).wrapping_add(TAG) | u64::from(self.top);
            match pool
                .head
                .compare_exchange_weak(head, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(now) => head = now,
            }
        }
        self.nodes = 0;
    }
}

unsafe fn walk(
    title: &Title,
    graph: *const u8,
    slot: *mut u32,
    out: *mut u8,
    launched: *mut u8,
    freed: &mut Freed,
) {
    unsafe {
        let pool = freed.pool;
        let node = |index: u32| {
            pool.nodes
                .add(((index & INDEX).wrapping_mul(pool.stride)) as usize)
                .cast::<Node>()
        };
        let first = (*node(slot.read())).next;
        slot.write(NONE);
        let stages: *const u8 = read(graph, 0x28);
        let mut index = first;
        loop {
            let at = node(index);
            let chunk = i32::from((*at).chunk);
            let stage: *const u8 = read(stages, i32::from((*at).stage) as u32 as usize * STAGE);
            let split = i32::from(read::<u16>(stage, 0x20));
            let (chunks, before) = if split > chunk {
                (read::<*const u8>(stage, 0x18), 0)
            } else {
                (read::<*const u8>(stage, 0x30), split)
            };
            let pending = chunks.add(((chunk - before) as u32 as usize) * 0x20 + 0x18);
            if (*pending.cast::<AtomicU16>()).fetch_sub(1, Ordering::AcqRel) == 1
                && (title.ready)(stage, chunk, out) != 0
            {
                launched.write(1);
            }
            let next = (*at).next;
            freed.add(index & INDEX);
            if !pool.pages.is_null() {
                freed.give_back();
                (title.emptied)(pool, at.cast());
            }
            if next == first {
                return;
            }
            index = next;
        }
    }
}

unsafe extern "win64" fn release(
    graph: *const u8,
    slot: *mut u32,
    out: *mut u8,
    launched: *mut u8,
) {
    let title = TITLE.get().unwrap();
    unsafe {
        let mut freed = Freed::new(&**title.pool);
        walk(title, graph, slot, out, launched, &mut freed);
        freed.give_back();
    }
}

unsafe extern "win64" fn notify(graph: *const u8, stage: u32, ids: *const u16, count: i32) {
    let title = TITLE.get().unwrap();
    unsafe {
        let mut frame = Frame {
            _lead: 0,
            bytes: MaybeUninit::uninit(),
        };
        let out: *mut u8 = frame.bytes.as_mut_ptr().cast();
        let own = LISTS.map(|(list, capacity, inline)| {
            out.add(list).cast::<u64>().write(capacity);
            out.add(list + 8).cast::<*mut u8>().write(out.add(inline));
            (list, out.add(inline))
        });
        let stage = read::<*const u8>(graph, 0x28).add(stage as usize * STAGE);
        let owner: *const u8 = read(read(read(stage, 0), 0xf0), 0x80);
        out.add(0xa88).cast::<u64>().write(0);
        out.add(0xa90).cast::<u64>().write(read(owner, 0xb8));
        out.add(0xa98).write(0);
        let mut launched = 0u8;
        if count > 0 {
            let slots: *mut u8 = read(stage, 0x10);
            let mut freed = Freed::new(&**title.pool);
            for i in 0..count as usize {
                let slot = slots.add(usize::from(ids.add(i).read()) * 8);
                if (*slot.add(4).cast::<AtomicU8>()).fetch_sub(1, Ordering::AcqRel) != 1 {
                    continue;
                }
                slot.add(5).write_volatile(0);
                let slot = slot.cast::<u32>();
                if slot.read_volatile() != NONE {
                    walk(title, graph, slot, out, &mut launched, &mut freed);
                }
            }
            freed.give_back();
        }
        if launched & 1 != 0 {
            (title.launch)(out, 0, 7, 4);
        }
        for (list, inline) in own.into_iter().rev() {
            let held: *mut u8 = read(out, list + 8);
            if held != inline && !held.is_null() {
                (title.free)(held);
            }
        }
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let code = [
        Code(
            0x4e7_eea0,
            0x4e7_f150,
            "db5dacbe5262e95c4806be704227bfcabd66c672efc858a45a674cf8c8e2327e",
        ),
        Code(
            0x4e7_f170,
            0x4e7_f340,
            "fc071cc0cd19f28c6c29e5baf128b8c5bf8ad10d19b46c3dea27a9d124d0f70c",
        ),
        Code(
            0x4e7_f150,
            0x4e7_f165,
            "a2143ad6e40c77b45673b8bcf2babbcc547395d9063fc0f11375260ca10cf268",
        ),
    ];
    if !same("waiters", &code) {
        return Ok(());
    }
    let functions = unsafe {
        Title {
            pool: (base + 0x764_9c50) as *const *const Pool,
            ready: title(0x4e6_a510),
            launch: title(0x5_60b0),
            emptied: title(0x18_9080),
            free: title(0x4d9_c130),
        }
    };
    if TITLE.set(functions).is_err() {
        return Ok(());
    }
    const HEAD: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
    let entries = [
        entry(
            "waiters_notify",
            0x4e7_eea0,
            HEAD,
            notify as *const () as usize,
        ),
        entry(
            "waiters_release",
            0x4e7_f170,
            HEAD,
            release as *const () as usize,
        ),
    ];
    place("waiters", &entries, &[])?;
    Ok(())
}
