use crate::jobs::image::{base, over, unchanged};
use std::arch::x86_64::*;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;

type Tell = unsafe extern "win64" fn(*mut u8, *const Notice);
type Ask = unsafe extern "win64" fn(*mut Node, *mut Walker) -> u8;
type Drop = unsafe extern "win64" fn(*mut Node, u32);
type Finish = unsafe extern "win64" fn(*mut Node, *mut Walker);
type Fresh = unsafe extern "win64" fn() -> *mut Frame;
type Step = unsafe extern "win64" fn(*mut Walker, *mut Node);
type Mix = unsafe extern "win64" fn(*mut u8, *mut Frame, f32, u32);
type Pass = unsafe extern "win64" fn(*mut Frame, *mut Node);
type Release = unsafe extern "win64" fn(*mut u8);

const HELD: usize = 0x1310;
const LAYERS: u8 = 0x11;
const PICKED: u64 = 0x6840_0880_0000;
const LEADING: u64 = 0x5000_0000;
const PAIR: u8 = 0x1b;
const TIMED: u8 = 0x26;
const PRESENT: u32 = 0x7fff;
const NEAR_POOL: usize = 0x9fe_5f78;
const FAR_POOL: usize = 0x9fe_64f0;

struct Functions {
    fresh: Fresh,
    before: Step,
    after: Step,
    mix: Mix,
    pass: Pass,
    release: Release,
    compose: Step,
    plain_compose: usize,
}

static TITLE: OnceLock<Functions> = OnceLock::new();
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

#[repr(C)]
struct Walker {
    calls: *const usize,
    busy: u32,
    time: f32,
    stack: *mut Held,
    top: *mut Held,
    times: *const u64,
    timed: u16,
    skip: u8,
}

#[repr(C)]
struct Saved {
    time: f32,
    code: u32,
    stack: *mut Held,
    depth: u32,
    times: *const u64,
    timed: u16,
    mark: u8,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Held {
    node: *mut Node,
    layer: u8,
}

#[repr(C)]
struct Node {
    calls: *const usize,
    flags: u16,
    holds: u16,
    _c: [u8; 4],
    seen: u8,
    done: u8,
    slots: u8,
    parts: u8,
    kind: u8,
    child: u8,
    wants: u16,
    first: u32,
    next: u32,
    _20: usize,
    state: *mut State,
    listeners: *mut u8,
    _38: [usize; 2],
    under: *mut Node,
    _50: u32,
    timer: u32,
}

#[repr(C)]
struct State {
    _0: usize,
    node: *mut Node,
    frame: *mut Frame,
    stage: u8,
    _19: [u8; 3],
    time: [u32; 2],
}

#[repr(C)]
struct Frame {
    block: *mut u8,
    text: usize,
    size: u32,
    counts: u32,
    _18: [u8; 0x1c],
    more: u16,
    _36: [u8; 10],
    children: [*mut Frame; 8],
    count: i8,
}

const _: () = {
    assert!(std::mem::offset_of!(Node, under) == 0x48);
    assert!(std::mem::offset_of!(Node, timer) == 0x54);
    assert!(std::mem::offset_of!(State, time) == 0x1c);
    assert!(std::mem::offset_of!(Frame, more) == 0x34);
    assert!(std::mem::offset_of!(Frame, children) == 0x40);
    assert!(std::mem::offset_of!(Frame, count) == 0x80);
    assert!(std::mem::offset_of!(Walker, skip) == 0x2a);
    assert!(std::mem::offset_of!(Saved, mark) == 0x22);
};

#[repr(C)]
struct Notice {
    from: *const *mut Walker,
    code: u32,
}

#[derive(Clone, Copy)]
struct Pools {
    near: *mut u8,
    far: *mut u8,
}

impl Pools {
    #[inline(always)]
    fn at(self, link: u32) -> *mut Node {
        let index = link & 0x7fff_ffff;
        if index == 0 {
            return ptr::null_mut();
        }
        let pool = if link >> 31 == 0 { self.near } else { self.far };
        pool.wrapping_add(index as usize).cast()
    }

    #[inline(always)]
    unsafe fn unseen(self, mut link: u32, mark: u8) -> *mut Node {
        unsafe {
            loop {
                let node = self.at(link);
                if node.is_null() || (*node).seen != mark {
                    return node;
                }
                link = (*node).next;
            }
        }
    }
}

#[inline(always)]
unsafe fn call<F: Copy>(node: *mut Node, slot: usize) -> F {
    unsafe { std::mem::transmute_copy(&(*node).calls.byte_add(slot).read()) }
}

#[inline(always)]
unsafe fn tell(node: *mut Node, walker: &*mut Walker, code: u32) {
    unsafe {
        let notice = Notice { from: walker, code };
        let mut listener = (*node).listeners;
        while !listener.is_null() {
            let calls = listener.cast::<*const usize>().read();
            let next = listener.add(0x10).cast::<*mut u8>().read();
            let tell: Tell = std::mem::transmute(calls.add(2).read());
            tell(listener, &notice);
            listener = next;
        }
    }
}

#[inline(always)]
unsafe fn thread_frame_list() -> *mut u8 {
    unsafe {
        crate::host::title_block()
            .add(0x1240)
            .cast::<*mut u8>()
            .read()
    }
}

#[inline(always)]
unsafe fn fresh(title: &Functions, list: &mut *mut u8) -> *mut Frame {
    unsafe {
        if (*list).is_null() {
            *list = thread_frame_list();
            if (*list).is_null() {
                return (title.fresh)();
            }
        }
        let l = *list;
        let used = l.add(8).cast::<u32>();
        let start = l.cast::<*mut u8>().read();
        if used.read() == used.add(1).read() || start.is_null() {
            return (title.fresh)();
        }
        let frame = start.add(used.read() as usize * 0x88);
        used.write(used.read() + 1);
        let zero = _mm_setzero_si128();
        frame.add(0x80).write(0);
        _mm_storeu_si128(frame.cast(), zero);
        _mm_storeu_si128(frame.add(9).cast(), zero);
        _mm_storeu_si128(frame.add(0x20).cast(), zero);
        _mm_storeu_si128(frame.add(0x29).cast(), zero);
        frame.cast()
    }
}

impl Walker {
    #[inline(always)]
    unsafe fn time(&self) -> [u32; 2] {
        unsafe {
            self.times
                .add(usize::from(self.timed) - 1)
                .cast::<[u32; 2]>()
                .read_unaligned()
        }
    }
}

#[inline(always)]
unsafe fn enter(
    title: &Functions,
    pools: Pools,
    walker: *mut Walker,
    node: *mut Node,
    frame_list: &mut *mut u8,
) {
    unsafe {
        let state = (*node).state;
        _mm_prefetch::<_MM_HINT_T0>(state.cast());
        for link in [(*node).first, (*node).next] {
            let target = pools.at(link).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(target);
            _mm_prefetch::<_MM_HINT_T0>(target.wrapping_add(0x28));
        }
        (*state).frame = fresh(title, frame_list);
        (*state).stage = 2;
        if (*node).kind == TIMED && (*node).timer != 0 {
            (title.before)(walker, node);
        }
        if (*walker).timed != 0 {
            (*state).time = (*walker).time();
        }
    }
}

#[inline(always)]
unsafe fn gather(pools: Pools, list: &mut Children, first: *mut Node, end: *mut Node) {
    unsafe {
        let mut node = first;
        while !node.is_null() && node != end {
            let next_node = pools.at((*node).next);
            if !next_node.is_null() {
                _mm_prefetch::<_MM_HINT_T0>(next_node.cast());
            }
            let child = (*(*node).state).frame;
            list.put(if (*child).counts & PRESENT == 0 {
                ptr::null_mut()
            } else {
                child
            });
            node = next_node;
        }
    }
}

struct Children {
    frame: *mut Frame,
    count: i8,
}

impl Children {
    #[inline(always)]
    unsafe fn put(&mut self, child: *mut Frame) {
        unsafe {
            let place = isize::from(self.count);
            self.count = self.count.wrapping_add(1);
            (*self.frame).count = self.count;
            (&raw mut (*self.frame).children)
                .cast::<*mut Frame>()
                .wrapping_offset(place)
                .write_unaligned(child);
        }
    }
}

#[inline(always)]
unsafe fn after(pools: Pools, first: *mut Node, count: u8) -> *mut Node {
    unsafe {
        let mut node = first;
        for _ in 0..count {
            node = pools.at((*node).next);
            if node.is_null() {
                break;
            }
        }
        node
    }
}

#[inline(always)]
unsafe fn collect(pools: Pools, node: *mut Node, kind: u8) {
    unsafe {
        let state = (*node).state;
        let own = (*state).node;
        let frame = (*state).frame;
        let first = pools.at((*own).first);
        let list = &mut Children {
            frame,
            count: (*frame).count,
        };
        if kind <= 0x2e && PICKED >> kind & 1 != 0 {
            (*state).stage = 6;
            if first.is_null() {
                return;
            }
            let picked = after(pools, first, (*own).child);
            let mut node = first;
            while !node.is_null() && node != picked {
                list.put(ptr::null_mut());
                node = pools.at((*node).next);
            }
            gather(pools, list, node, ptr::null_mut());
        } else if kind <= 0x2e && LEADING >> kind & 1 != 0 {
            (*state).stage = 2;
            let count = (*own).child;
            if !first.is_null() && count != 0 {
                gather(pools, list, first, after(pools, first, count));
            }
        } else {
            (*state).stage = 6;
            gather(pools, list, first, ptr::null_mut());
        }
    }
}

#[inline(always)]
unsafe fn compose(title: &Functions, walker: *mut Walker, node: *mut Node, kind: u8) {
    unsafe {
        if (*walker).skip == 1 {
            (*walker).skip = 0;
            return;
        }
        let state = (*node).state;
        match kind {
            LAYERS => {
                (*state).stage = 0xa;
                let frame = (*state).frame;
                let under = (*(*state).node).under;
                if under.is_null() {
                    return;
                }
                let from = (*(*under).state).frame;
                if (*under).parts != 1
                    || (*from).counts & PRESENT != 0 && (*frame).counts & PRESENT != 0
                {
                    return (title.pass)(frame, under);
                }
                if (*from).counts & PRESENT == 0 {
                    return;
                }
                take(title, frame, from);
            }
            0x14 | 0x1c | 0x1e => (title.compose)(walker, node),
            _ => {
                let slots = usize::from((*node).slots);
                let plain = (*node).calls.add(7).read() == title.plain_compose
                    && (slots == 1 || kind == PAIR && (1..=8).contains(&slots));
                if !plain || !alone(title, state, slots) {
                    (title.compose)(walker, node);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn alone(title: &Functions, state: *mut State, slots: usize) -> bool {
    unsafe {
        let frame = (*state).frame;
        let mut only: *mut Frame = ptr::null_mut();
        for slot in 0..slots {
            let child = (*frame).children[slot];
            if !child.is_null() && (*child).counts & PRESENT != 0 {
                if !only.is_null() || (*frame).counts & PRESENT != 0 {
                    return false;
                }
                only = child;
            }
        }
        (*state).stage = 0xa;
        if !only.is_null() {
            take(title, frame, only);
        }
        (*frame).count = 0;
        true
    }
}

#[inline(always)]
unsafe fn take(title: &Functions, frame: *mut Frame, from: *mut Frame) {
    unsafe {
        let block = (*from).block;
        let old = (*frame).block;
        if old != block {
            (*from).block = ptr::null_mut();
            (*frame).block = block;
            if !old.is_null() {
                (title.release)(old);
            }
        }
        (*frame).text = (*from).text;
        (*frame).size = (*from).size;
        (*frame).counts = (*frame).counts & 0xc000_0000 | (*from).counts & 0x3fff_ffff;
        (*from).text = 0;
        (*from).size = 0;
        (*from).counts &= 0xc000_0000;
    }
}

#[inline(always)]
unsafe fn leave(title: &Functions, walker: *mut Walker, node: *mut Node, kind: u8) {
    unsafe {
        let state = (*node).state;
        let own = (*state).node;
        let frame = (*state).frame;
        if (*own).parts >= 2 {
            (title.mix)(frame.cast::<u8>().add(0x20), frame, 1.0, 0);
        } else if (*own).wants & 0x8000 != 0 && !(*own).listeners.is_null() {
            let mut wanted = 0u8;
            let asked: *mut u8 = &mut wanted;
            tell_with(own, asked);
            if asked.read_volatile() & 1 != 0 {
                (title.mix)(frame.cast::<u8>().add(0x20), frame, 1.0, 0);
            }
        }
        (*state).stage = 1;
        if kind == TIMED && (*node).timer != 0 {
            (title.after)(walker, node);
        }
        (*state).time = if (*walker).timed != 0 {
            (*walker).time()
        } else {
            [0; 2]
        };
    }
}

#[cold]
unsafe fn tell_with(node: *mut Node, asked: *mut u8) {
    unsafe {
        let notice = Notice {
            from: asked.cast(),
            code: 0x1_000f,
        };
        let mut listener = (*node).listeners;
        while !listener.is_null() {
            let calls = listener.cast::<*const usize>().read();
            let next = listener.add(0x10).cast::<*mut u8>().read();
            let tell: Tell = std::mem::transmute(calls.add(2).read());
            tell(listener, &notice);
            listener = next;
        }
    }
}

#[inline(always)]
unsafe fn let_go(node: *mut Node) {
    unsafe {
        (*node).holds = (*node).holds.wrapping_sub(1);
        if (*node).holds == 0 {
            call::<Drop>(node, 0)(node, 1);
        }
    }
}

#[inline(always)]
fn fetch(node: *const Node) {
    unsafe {
        let base = node.cast::<i8>();
        _mm_prefetch::<_MM_HINT_T0>(base);
        _mm_prefetch::<_MM_HINT_T0>(base.wrapping_add(0x28));
    }
}

enum Next {
    Enter(*mut Node),
    Asked,
    Close,
    Compose(*mut Node),
}

#[target_feature(enable = "avx2")]
unsafe fn walk(title: &Functions, walker: *mut Walker, saved: *mut Saved, whole: *mut u8) -> u32 {
    unsafe {
        let pools = Pools {
            near: ((base() + NEAR_POOL) as *const *mut u8).read(),
            far: ((base() + FAR_POOL) as *const *mut u8).read(),
        };
        let mut frame_list = thread_frame_list();
        (*walker).busy = 1;
        (*walker).time = (*saved).time;
        (*walker).stack = (*saved).stack;
        let start = (*saved).stack.add((*saved).depth as usize);
        (*walker).top = start;
        (*walker).times = (*saved).times;
        (*walker).timed = (*saved).timed;
        whole.write(1);
        let mark = (*saved).mark;
        let mut node = (*start).node;
        let mut layer = (*start).layer;
        let mut flags = 0;
        let mut wants = 0;
        let mut kind = 0;
        let mut next = if (*saved).code == 0 {
            Next::Enter(node)
        } else {
            (*node).holds = (*node).holds.wrapping_add(1);
            flags = (*node).flags;
            wants = (*node).wants;
            if (*saved).code == 1 {
                kind = (*node).kind;
                Next::Asked
            } else if layer != 0 {
                Next::Compose(ptr::null_mut())
            } else {
                let sibling = pools.unseen((*node).next, mark);
                fetch(sibling);
                Next::Compose(sibling)
            }
        };
        let code = loop {
            if let Next::Enter(entered) = next {
                node = entered;
                (*node).holds = (*node).holds.wrapping_add(1);
                flags = (*node).flags;
                wants = (*node).wants;
                kind = (*node).kind;
                enter(title, pools, walker, node, &mut frame_list);
                if wants & 8 != 0 {
                    tell(node, &walker, 0x1_0003);
                }
                next = Next::Asked;
            }
            if let Next::Asked = next {
                if flags & 1 != 0 && call::<Ask>(node, 0x18)(node, walker) == 0 {
                    let_go(node);
                    break 1;
                }
                (*node).seen = mark;
                let mut below = pools.unseen((*node).first, mark);
                let mut deeper = 0;
                if !below.is_null() && !room(walker) {
                    whole.write(0);
                    below = ptr::null_mut();
                }
                if below.is_null() && kind == LAYERS {
                    let under = (*node).under;
                    if !under.is_null() && (*under).done != mark {
                        if room(walker) {
                            below = under;
                            deeper = 1;
                        } else {
                            whole.write(0);
                        }
                    }
                }
                if !below.is_null() {
                    let top = (*walker).top;
                    (*top).node = node;
                    (*top).layer = layer;
                    (*walker).top = top.add(1);
                    layer = deeper;
                    next = Next::Enter(below);
                    continue;
                }
                next = Next::Close;
            }
            let sibling = if let Next::Compose(sibling) = next {
                sibling
            } else {
                let mut sibling = ptr::null_mut();
                if layer & 1 == 0 {
                    sibling = pools.unseen((*node).next, mark);
                    fetch(sibling);
                }
                collect(pools, node, (*node).kind);
                if wants & 0x10 != 0 {
                    tell(node, &walker, 0x1_0004);
                }
                sibling
            };
            (&raw mut (*node).flags)
                .cast::<u8>()
                .write((&raw const (*node).flags).cast::<u8>().read() & 0xc7);
            if flags & 2 != 0 && call::<Ask>(node, 0x10)(node, walker) == 0 {
                let_go(node);
                break 2;
            }
            if wants & 0x20 != 0 {
                tell(node, &walker, 0x1_0005);
            }
            compose(title, walker, node, (*node).kind);
            (*node).done = mark;
            if flags & 4 != 0 {
                call::<Finish>(node, 0x20)(node, walker);
            }
            leave(title, walker, node, (*node).kind);
            let_go(node);
            if !sibling.is_null() {
                next = Next::Enter(sibling);
                continue;
            }
            let top = (*walker).top;
            if top <= (*walker).stack {
                (*walker).busy = 0;
                return 0;
            }
            (*walker).top = top.sub(1);
            node = (*top.sub(1)).node;
            layer = (*top.sub(1)).layer;
            flags = (*node).flags;
            wants = (*node).wants;
            next = Next::Close;
        };
        let top = (*walker).top;
        (*top).node = node;
        (*top).layer = layer;
        (*saved).depth = (top.addr() - (*walker).stack.addr() >> 4) as u32;
        (*saved).timed = (*walker).timed;
        (*walker).busy = 0;
        code
    }
}

#[inline(always)]
unsafe fn room(walker: *mut Walker) -> bool {
    unsafe { (*walker).top.addr() < (*walker).stack.addr() + HELD }
}

unsafe extern "win64" fn hook(walker: *mut Walker, saved: *mut Saved, whole: *mut u8) -> u32 {
    unsafe { walk(TITLE.get().unwrap_unchecked(), walker, saved, whole) }
}

pub(super) fn install() {
    let base = base();
    if !unchanged(
        0x11_0ed0,
        0x11_103d,
        "77a32620490ff0d4a3810f4c4d94254e90827019d1b596863d49210d937682ad",
    ) || !unchanged(
        0x11_1042,
        0x11_1391,
        "ec2107a2565e127d81909fb967d64956e0b136ef68a520db5c5ce3bacc10eab0",
    ) || !unchanged(
        0x4da_26c0,
        0x4da_2715,
        "0bbf0e0402dad952fd9cca8508e286b33b0257e3d843cbace0b2e86124b862e1",
    ) || !unchanged(
        0x4da_2720,
        0x4da_282c,
        "e8553ca6a9dbc05c3e33c8d5ce297c1e57d421743b37d2d5ebd2f5d1b7543ac7",
    ) || !unchanged(
        0x4da_2990,
        0x4da_2ccb,
        "e0b853f567bc4eb457dbccd53fd062c77ff84937ea9da299f7cc670e256c25e4",
    ) || !unchanged(
        0x4da_6f10,
        0x4da_7065,
        "f112927498c8c194a0c7276106032c6e4107cf869dad3181a892459b4a5ab0c0",
    ) || !unchanged(
        0x4e4_8ed0,
        0x4e4_9078,
        "bfef8fd0bf6770f6abc4141fd9b7a43a05d629785542d12be8b9a0b807e2b8ad",
    ) || !unchanged(
        0x4e4_9280,
        0x4e4_937d,
        "b8815b9b743a9b97c5edef8364176a12e66ad5504a94e932dd454997581cbb60",
    ) || !unchanged(
        0x676_d454,
        0x676_d48c,
        "b88336ecdcf94d0ae8a1ee0af917474b4d8a67bbbd2e5fc9a531204825d69d97",
    ) {
        crate::log::warn!("animation tree: keeping the title's own");
        return;
    }
    let functions = unsafe {
        Functions {
            fresh: std::mem::transmute::<usize, Fresh>(base + 0x4da_2740),
            before: std::mem::transmute::<usize, Step>(base + 0x5030),
            after: std::mem::transmute::<usize, Step>(base + 0x60a0),
            mix: std::mem::transmute::<usize, Mix>(base + 0x4e4_99c0),
            pass: std::mem::transmute::<usize, Pass>(base + 0x4e4_9280),
            release: std::mem::transmute::<usize, Release>(base + 0x4dd_5ae0),
            compose: std::mem::transmute::<usize, Step>(base + 0x4e4_8ed0),
            plain_compose: base + 0x4f5_d990,
        }
    };
    if TITLE.set(functions).is_err() {
        return;
    }
    over(
        "animation_tree",
        0x11_0ed0,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        &[],
        hook as *const () as usize,
        &ORIGINAL,
    );
}
