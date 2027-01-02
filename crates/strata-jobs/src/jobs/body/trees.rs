mod wave;

use crate::jobs::fan::lend;
use crate::jobs::image::{base, call, fetch, place, read, unchanged};
use crate::patching::replace::ReplaceError;
use std::alloc::{Layout, alloc_zeroed};
use std::arch::x86_64::_rdtsc;
use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, Ordering, fence};

const WORLD: usize = 0xabb_f348;
const BODIES: usize = 0x28;
const TREES: usize = 0x1_41a8;
const LEAVES: usize = 0x68;
const LEAF: usize = 0x50;
const ID: usize = 0x10;
const CHILD: usize = 0x20;
const SHELL: usize = 0x38;

const PARTS: usize = 1024;
const WAKE: u32 = 5;

const ARENAS: usize = 2;
const CREW: usize = 16;
const HELPERS: u32 = 8;
const MOST: usize = 128;
const ALONE: u64 = 40_000;
const GLANCE: u32 = 8;
const PATIENCE: u64 = 30_000;
const END: u32 = u32::MAX;

const INSIDE: [usize; 3] = [0x13a4, 0x1370, 0x12e8];
const MARKED: usize = 0x1389;

#[repr(C)]
struct Node {
    low: [f32; 4],
    high: [f32; 4],
    _parent: usize,
    live: u8,
    missed: u8,
    _flags: [u8; 6],
    first: *mut Node,
    second: *mut Node,
}

type Branch = [*mut Node; 2];

#[repr(C)]
struct Ring {
    room: u32,
    head: AtomicU32,
    tail: AtomicU32,
    _rest: u32,
    turns: *mut AtomicU32,
    items: *mut u32,
}

#[repr(C)]
struct Marks {
    _room: u64,
    tags: *mut u32,
    _bodies: u64,
}

#[repr(C)]
struct Parts {
    fresh: *mut Ring,
    marks: *mut Marks,
    list: [Branch; PARTS],
    count: i32,
    _rest: u32,
    crew: usize,
    found: *mut u32,
}

#[repr(C)]
struct Search {
    met: *mut Ring,
    fresh: *mut Ring,
    crew: usize,
    found: *mut u32,
    parts: Parts,
}

const _: () = {
    assert!(std::mem::offset_of!(Node, live) == 0x28);
    assert!(std::mem::offset_of!(Node, missed) == 0x29);
    assert!(std::mem::offset_of!(Node, first) == 0x30);
    assert!(std::mem::offset_of!(Node, second) == 0x38);
    assert!(std::mem::offset_of!(Ring, turns) == 0x10);
    assert!(std::mem::offset_of!(Ring, items) == 0x18);
    assert!(std::mem::offset_of!(Marks, tags) == 8);
    assert!(std::mem::offset_of!(Search, parts) == 0x20);
    assert!(std::mem::offset_of!(Parts, list) == 0x10);
    assert!(std::mem::offset_of!(Parts, count) == 0x4010);
    assert!(std::mem::offset_of!(Parts, crew) == 0x4018);
    assert!(std::mem::offset_of!(Parts, found) == 0x4020);
};

type Walk = unsafe extern "win64" fn(*mut Search, *mut Node, *mut Node);
type Touch =
    unsafe extern "win64" fn(*mut Node, *mut Node, *mut Marks, *mut Ring, *mut Parts) -> u8;
type Mark = unsafe extern "win64" fn(*mut Marks, u32);
type Rouse = unsafe extern "win64" fn(usize);

struct Functions {
    ground: Ground,
    walk: Walk,
    touch: Touch,
    mark: Mark,
    rouse: Rouse,
}

static TITLE: OnceLock<Functions> = OnceLock::new();

fn block() -> *mut u8 {
    crate::host::title_block()
}

struct Inside(u8);

impl Inside {
    unsafe fn enter() -> Self {
        let block = block();
        unsafe {
            for at in INSIDE {
                let depth = block.add(at).cast::<u16>();
                depth.write(depth.read().wrapping_add(1));
            }
            Self(block.add(MARKED).replace(1))
        }
    }

    unsafe fn leave(self) {
        let block = block();
        unsafe {
            for at in INSIDE {
                let depth = block.add(at).cast::<u16>();
                depth.write(depth.read().wrapping_sub(1));
            }
            block.add(MARKED).write(self.0);
        }
    }
}

impl Ring {
    unsafe fn push(ring: *const Self, item: u32) -> bool {
        unsafe {
            let ring = &*ring;
            let mask = ring.room - 1;
            let mut at = ring.tail.load(Ordering::Acquire);
            loop {
                if at.wrapping_sub(ring.head.load(Ordering::Acquire)) >= ring.room {
                    return false;
                }
                let turn = &*ring.turns.add((at & mask) as usize);
                if turn.load(Ordering::Acquire) != at {
                    at = ring.tail.load(Ordering::Acquire);
                    continue;
                }
                match ring.tail.compare_exchange_weak(
                    at,
                    at.wrapping_add(1),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        ring.items.add((at & mask) as usize).write(item);
                        turn.store(at.wrapping_add(1), Ordering::Release);
                        return true;
                    }
                    Err(now) => at = now,
                }
            }
        }
    }
}

#[repr(C)]
struct Desk {
    parts: Parts,
    fresh: Ring,
    marks: Marks,
    turns: [AtomicU32; 2],
    items: [u32; 2],
}

impl Desk {
    unsafe fn prepare(desk: *mut Self, tags: *mut u32) {
        unsafe {
            (*desk).turns[1].store(1, Ordering::Relaxed);
            (&raw mut (*desk).fresh).write(Ring {
                room: 2,
                head: AtomicU32::new(0),
                tail: AtomicU32::new(0),
                _rest: 0,
                turns: (&raw mut (*desk).turns).cast(),
                items: (&raw mut (*desk).items).cast(),
            });
            (*desk).marks.tags = tags;
            (*desk).parts.fresh = &raw mut (*desk).fresh;
            (*desk).parts.marks = &raw mut (*desk).marks;
        }
    }

    #[inline(always)]
    unsafe fn touch(
        desk: *mut Self,
        title: &Functions,
        [a, b]: Branch,
        fresh: &mut Vec<u32>,
        parts: &mut Vec<Branch>,
    ) {
        unsafe {
            let ring = &raw mut (*desk).fresh;
            (title.touch)(a, b, &raw mut (*desk).marks, ring, &raw mut (*desk).parts);
            if (*ring).tail.load(Ordering::Relaxed) != 0 {
                fresh.push((&raw const (*desk).items[0]).read_volatile());
                (*ring).tail.store(0, Ordering::Relaxed);
                (*desk).turns[0].store(0, Ordering::Relaxed);
            }
            let count = (&raw const (*desk).parts.count).read_volatile();
            if count > 0 {
                for at in 0..count as usize {
                    parts.push((&raw const (*desk).parts.list[at]).read_volatile());
                }
                (*desk).parts.count = 0;
            }
        }
    }
}

struct Piece {
    ready: AtomicBool,
    done: AtomicBool,
    next: u32,
    stack: Vec<Branch>,
    met: Vec<u32>,
    fresh: Vec<u32>,
    parts: Vec<u32>,
    inner: Vec<u32>,
}

impl Piece {
    fn new() -> Self {
        Self {
            ready: AtomicBool::new(false),
            done: AtomicBool::new(false),
            next: END,
            stack: Vec::with_capacity(256),
            met: Vec::with_capacity(128),
            fresh: Vec::with_capacity(64),
            parts: Vec::with_capacity(128),
            inner: Vec::with_capacity(64),
        }
    }

    fn clear(&mut self) {
        *self.ready.get_mut() = false;
        *self.done.get_mut() = false;
        self.next = END;
        self.stack.clear();
        self.met.clear();
        self.fresh.clear();
        self.parts.clear();
        self.inner.clear();
    }
}

const LINE: usize = 8;

struct Line {
    pairs: [Branch; LINE],
    first: usize,
    count: usize,
}

impl Line {
    const fn new() -> Self {
        Self {
            pairs: [[std::ptr::null_mut(); 2]; LINE],
            first: 0,
            count: 0,
        }
    }

    #[inline(always)]
    fn ahead(&self, back: usize) -> Option<Branch> {
        (self.count > back).then(|| self.pairs[(self.first + self.count - 1 - back) % LINE])
    }

    #[inline(always)]
    unsafe fn push(&mut self, title: &Functions, pair: Branch) -> Option<Branch> {
        unsafe {
            title.ground.near(pair);
            if let Some(pair) = self.ahead(1) {
                title.ground.bodies(pair);
            }
            if let Some(pair) = self.ahead(3) {
                title.ground.shells(pair);
            }
        }
        let ripe = if self.count == LINE { self.pop() } else { None };
        self.pairs[(self.first + self.count) % LINE] = pair;
        self.count += 1;
        ripe
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<Branch> {
        if self.count == 0 {
            return None;
        }
        let pair = self.pairs[self.first];
        self.first = (self.first + 1) % LINE;
        self.count -= 1;
        Some(pair)
    }
}

#[derive(Clone, Copy)]
struct Ground {
    world: usize,
}

impl Ground {
    #[inline(always)]
    unsafe fn at(&self) -> [usize; 2] {
        unsafe {
            let world: usize = read(self.world);
            let trees: usize = read(world + TREES);
            [read(world + BODIES), read(trees + LEAVES)]
        }
    }

    #[inline(always)]
    unsafe fn near(&self, pair: Branch) {
        let [bodies, leaves] = unsafe { self.at() };
        for node in pair {
            let body = unsafe { (*node).first.addr() } & 0xffff;
            fetch(bodies + body * 16);
            fetch(leaves + body * LEAF);
            fetch(leaves + body * LEAF + 0x40);
        }
    }

    #[inline(always)]
    unsafe fn bodies(&self, pair: Branch) {
        let [bodies, _] = unsafe { self.at() };
        for node in pair {
            let body = unsafe { (*node).first.addr() } & 0xffff;
            let body: usize = unsafe { read(bodies + body * 16) };
            fetch(body);
            fetch(body + SHELL);
        }
    }

    #[inline(always)]
    unsafe fn shells(&self, pair: Branch) {
        let [bodies, _] = unsafe { self.at() };
        for node in pair {
            unsafe {
                let body = (*node).first.addr() & 0xffff;
                let body: usize = read(bodies + body * 16);
                if body == 0 {
                    continue;
                }
                let shell: usize = read(body + SHELL);
                if shell != 0 {
                    fetch(shell + 0x88);
                    fetch(shell + 0xa8);
                }
                let child: usize = read(body + CHILD);
                if child != 0 {
                    fetch(child + 0x26e);
                }
            }
        }
    }
}

struct Hands {
    parts: Vec<Branch>,
    todo: Vec<Branch>,
    stack: Vec<Branch>,
    nested: Vec<Branch>,
}

impl Hands {
    fn new() -> Self {
        Self {
            parts: Vec::with_capacity(64),
            todo: Vec::with_capacity(64),
            stack: Vec::with_capacity(256),
            nested: Vec::with_capacity(64),
        }
    }
}

struct Arena {
    busy: AtomicBool,
    seats: AtomicU32,
    guests: AtomicU32,
    work: AtomicPtr<Work<'static>>,
    desks: *mut Desk,
    hands: Box<[UnsafeCell<Hands>]>,
    pieces: Box<[UnsafeCell<Piece>]>,
}

unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

static SPACE: OnceLock<[Arena; ARENAS]> = OnceLock::new();

impl Arena {
    fn new() -> Self {
        let desks = unsafe {
            let tags = alloc_zeroed(Layout::new::<[u32; 1 << 16]>()).cast();
            let desks = alloc_zeroed(Layout::new::<[Desk; CREW]>()).cast::<Desk>();
            for at in 0..CREW {
                Desk::prepare(desks.add(at), tags);
            }
            desks
        };
        Self {
            busy: AtomicBool::new(false),
            seats: AtomicU32::new((1 << CREW) - 1),
            guests: AtomicU32::new(0),
            work: AtomicPtr::new(std::ptr::null_mut()),
            desks,
            hands: (0..CREW).map(|_| UnsafeCell::new(Hands::new())).collect(),
            pieces: (0..MOST).map(|_| UnsafeCell::new(Piece::new())).collect(),
        }
    }

    fn take() -> Option<Held> {
        SPACE.get()?.iter().find_map(|arena| {
            let free =
                !arena.busy.load(Ordering::Relaxed) && !arena.busy.swap(true, Ordering::Acquire);
            free.then_some(Held(arena))
        })
    }

    fn sit(&self) -> Option<Seat<'_>> {
        let mut free = self.seats.load(Ordering::Relaxed);
        while free != 0 {
            match self.seats.compare_exchange_weak(
                free,
                free & (free - 1),
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Seat(self, free.trailing_zeros() as usize)),
                Err(now) => free = now,
            }
        }
        None
    }

    unsafe fn visit(&self) -> bool {
        if self.work.load(Ordering::Relaxed).is_null() {
            return false;
        }
        self.guests.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let work = self.work.load(Ordering::SeqCst);
        let helped = !work.is_null() && unsafe { (*work).help() };
        self.guests.fetch_sub(1, Ordering::Release);
        helped
    }
}

struct Seat<'a>(&'a Arena, usize);

impl Seat<'_> {
    fn desk(&self) -> *mut Desk {
        self.0.desks.wrapping_add(self.1)
    }

    #[expect(clippy::mut_from_ref)]
    unsafe fn hands(&self) -> &mut Hands {
        unsafe { &mut *self.0.hands[self.1].get() }
    }
}

impl Drop for Seat<'_> {
    fn drop(&mut self) {
        self.0.seats.fetch_or(1 << self.1, Ordering::Release);
    }
}

unsafe fn lend_hand() -> bool {
    let mut helped = false;
    for arena in SPACE.get().into_iter().flatten() {
        helped |= unsafe { arena.visit() };
    }
    helped
}

struct Held(&'static Arena);

impl Held {
    fn piece(&self, at: u32) -> *mut Piece {
        self.0.pieces[at as usize].get()
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Release);
    }
}

#[inline(always)]
unsafe fn meet(a: *const Node, b: *const Node) -> bool {
    unsafe {
        let (a, b) = (&*a, &*b);
        (0..3).all(|i| a.low[i] <= b.high[i] && b.low[i] <= a.high[i])
    }
}

#[inline(always)]
fn near(node: *mut Node) {
    fetch(node.addr());
    fetch(node.addr() + 0x38);
}

#[inline(always)]
unsafe fn pile<const N: usize>(stack: &mut Vec<Branch>, more: [Branch; N]) {
    let count = stack.len();
    if stack.capacity() - count < N {
        stack.reserve(64);
    }
    unsafe {
        stack
            .as_mut_ptr()
            .add(count)
            .cast::<[Branch; N]>()
            .write(more);
        stack.set_len(count + N);
    }
}

#[inline(always)]
unsafe fn visit([a, b]: Branch, stack: &mut Vec<Branch>) -> bool {
    unsafe {
        if (*a).live == 0 && (*b).live != 1 {
            return false;
        }
        let (a0, a1) = ((*a).first, (*a).second);
        if a == b {
            if a1.is_null() {
                return true;
            }
            near(a0);
            near(a1);
            pile(stack, [[a0, a0], [a1, a1], [a0, a1]]);
            return false;
        }
        if !meet(a, b) {
            return false;
        }
        let (b0, b1) = ((*b).first, (*b).second);
        match (a1.is_null(), b1.is_null()) {
            (true, true) => return true,
            (true, false) => {
                near(b0);
                near(b1);
                pile(stack, [[a, b0], [a, b1]]);
            }
            (false, true) => {
                near(a0);
                near(a1);
                pile(stack, [[a0, b], [a1, b]]);
            }
            (false, false) => {
                near(a0);
                near(a1);
                near(b0);
                near(b1);
                pile(stack, [[a0, b0], [a1, b0], [a0, b1], [a1, b1]]);
            }
        }
        false
    }
}

struct Work<'a> {
    title: &'static Functions,
    space: &'a Held,
    search: *mut Search,
    owner: *mut u8,
    bodies: usize,
    leaves: usize,
    made: AtomicU32,
    taken: AtomicU32,
    left: AtomicU32,
    idle: AtomicI32,
    cursor: UnsafeCell<u32>,
}

unsafe impl Sync for Work<'_> {}

impl Work<'_> {
    fn wanted(&self) -> bool {
        let waiting =
            self.made.load(Ordering::Relaxed) as i32 - self.taken.load(Ordering::Relaxed) as i32;
        self.idle.load(Ordering::Relaxed) > waiting.max(0)
    }

    unsafe fn give(&self, piece: &mut Piece) {
        let at = self.made.load(Ordering::Relaxed);
        if at as usize >= MOST {
            return;
        }
        if self
            .made
            .compare_exchange(at, at + 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        self.left.fetch_add(1, Ordering::Relaxed);
        let half = piece.stack.len() / 2;
        unsafe {
            let other = &mut *self.space.piece(at);
            other.stack.extend_from_slice(&piece.stack[..half]);
            other.next = piece.next;
            other.ready.store(true, Ordering::Release);
        }
        piece.stack.drain(..half);
        piece.next = at;
    }

    unsafe fn part(&self, seat: &Seat, whole: Branch, inner: &mut Vec<u32>) {
        let desk = seat.desk();
        let hands = unsafe { seat.hands() };
        let (todo, stack, nested) = (&mut hands.todo, &mut hands.stack, &mut hands.nested);
        let mut line = Line::new();
        todo.push(whole);
        while let Some(whole) = todo.pop() {
            stack.push(whole);
            loop {
                let ripe = match stack.pop() {
                    Some(branch) => unsafe {
                        if !visit(branch, stack) {
                            continue;
                        }
                        line.push(self.title, branch)
                    },
                    None => match line.pop() {
                        None => break,
                        ripe => ripe,
                    },
                };
                if let Some(pair) = ripe {
                    unsafe { Desk::touch(desk, self.title, pair, inner, nested) };
                }
            }
            todo.append(nested);
        }
    }

    #[inline(always)]
    unsafe fn pair_up(&self, seat: &Seat, pair: Branch, piece: &mut Piece) {
        unsafe {
            let [a, b] = pair;
            let ids = ((*b).first.addr() as u32) << 16 | (*a).first.addr() as u32 & 0xffff;
            let mut parts = std::mem::take(&mut seat.hands().parts);
            Desk::touch(seat.desk(), self.title, pair, &mut piece.fresh, &mut parts);
            piece.met.push(ids);
            for part in parts.drain(..) {
                self.part(seat, part, &mut piece.inner);
                piece.parts.push(piece.inner.len() as u32);
            }
            seat.hands().parts = parts;
        }
    }

    unsafe fn roam(&self, seat: &Seat, piece: &mut Piece, until: u64) -> bool {
        let mut line = Line::new();
        let mut seen = 0;
        while let Some(branch) = piece.stack.pop() {
            unsafe {
                if visit(branch, &mut piece.stack)
                    && let Some(pair) = line.push(self.title, branch)
                {
                    self.pair_up(seat, pair, piece);
                }
                seen += 1;
                if seen % GLANCE != 0 {
                    continue;
                }
                if piece.stack.len() > 1 && self.wanted() {
                    self.give(piece);
                }
                if until != u64::MAX && _rdtsc() > until {
                    break;
                }
            }
        }
        while let Some(pair) = line.pop() {
            unsafe { self.pair_up(seat, pair, piece) };
        }
        piece.stack.is_empty()
    }

    fn claim(&self) -> Option<u32> {
        let at = self.taken.load(Ordering::Relaxed);
        if at >= self.made.load(Ordering::Acquire)
            || !unsafe { &*self.space.piece(at) }
                .ready
                .load(Ordering::Acquire)
        {
            return None;
        }
        self.taken
            .compare_exchange(at, at + 1, Ordering::AcqRel, Ordering::Relaxed)
            .ok()
    }

    unsafe fn finish(&self, at: u32) {
        unsafe { &*self.space.piece(at) }
            .done
            .store(true, Ordering::Release);
        self.left.fetch_sub(1, Ordering::AcqRel);
    }

    unsafe fn help(&self) -> bool {
        self.space
            .0
            .sit()
            .is_some_and(|seat| unsafe { self.labour(&seat, false) })
    }

    unsafe fn labour(&self, seat: &Seat, owner: bool) -> bool {
        let mut helped = false;
        unsafe {
            let inside = Inside::enter();
            loop {
                if let Some(at) = self.claim() {
                    self.roam(seat, &mut *self.space.piece(at), u64::MAX);
                    self.finish(at);
                    helped = true;
                    if owner {
                        self.settle();
                    }
                    continue;
                }
                if self.left.load(Ordering::Acquire) == 0 {
                    break;
                }
                self.idle.fetch_add(1, Ordering::Relaxed);
                let since = _rdtsc();
                let more = loop {
                    if self.left.load(Ordering::Acquire) == 0 {
                        break false;
                    }
                    if self.taken.load(Ordering::Relaxed) < self.made.load(Ordering::Acquire) {
                        break true;
                    }
                    if owner {
                        self.settle();
                    } else if _rdtsc().wrapping_sub(since) > PATIENCE {
                        break false;
                    }
                    std::hint::spin_loop();
                };
                self.idle.fetch_sub(1, Ordering::Relaxed);
                if !more {
                    break;
                }
            }
            inside.leave();
        }
        helped
    }

    unsafe fn id(&self, body: u32) -> u32 {
        unsafe {
            let slot = self.bodies + (body as usize & 0xffff) * 16;
            read(read::<usize>(slot) + ID)
        }
    }

    unsafe fn missed(&self, body: u32) {
        unsafe {
            let leaf: *mut Node = read(self.leaves + (body as usize & 0xffff) * LEAF);
            (*leaf).missed = (*leaf).live;
        }
    }

    unsafe fn announce(&self, pairs: &[u32]) {
        unsafe {
            let search = self.search;
            let marks = (*search).parts.marks;
            for &pair in pairs {
                if !Ring::push((*search).fresh, pair) {
                    continue;
                }
                let [one, other] = [self.id(pair), self.id(pair >> 16)];
                (self.title.mark)(marks, one);
                if one != other {
                    (self.title.mark)(marks, other);
                }
                let found = (*search).found;
                *found += 1;
                if *found >= WAKE && (*search).crew != 0 {
                    (self.title.rouse)((*search).crew);
                    *found = 0;
                }
            }
        }
    }

    unsafe fn settle(&self) {
        let cursor = self.cursor.get();
        unsafe {
            while *cursor != END {
                let piece = self.space.piece(*cursor);
                if !(*piece).done.load(Ordering::Acquire) {
                    return;
                }
                let piece = &*piece;
                self.announce(&piece.fresh);
                for &pair in &piece.met {
                    if !Ring::push((*self.search).met, pair) {
                        self.missed(pair);
                        self.missed(pair >> 16);
                    }
                }
                *cursor = piece.next;
            }
        }
    }

    unsafe fn close(&self) {
        unsafe {
            self.settle();
            let mut spans = Vec::new();
            let mut at = 0;
            while at != END && spans.len() < PARTS {
                let piece = &*self.space.piece(at);
                let mut from = 0;
                for &to in &piece.parts {
                    spans.push(&piece.inner[from as usize..to as usize]);
                    from = to;
                }
                at = piece.next;
            }
            spans.truncate(PARTS);
            for span in spans.into_iter().rev() {
                self.announce(span);
            }
        }
    }
}

unsafe extern "win64" fn walk(search: *mut Search, a: *mut Node, b: *mut Node) {
    let title = TITLE.get().unwrap();
    let space = (!a.is_null() && !b.is_null()).then(Arena::take).flatten();
    let Some(space) = space else {
        return unsafe { (title.walk)(search, a, b) };
    };
    unsafe {
        let world: usize = read(base() + WORLD);
        let work = Work {
            title,
            space: &space,
            search,
            owner: block(),
            bodies: read(world + BODIES),
            leaves: read(read::<usize>(world + TREES) + LEAVES),
            made: AtomicU32::new(1),
            taken: AtomicU32::new(1),
            left: AtomicU32::new(1),
            idle: AtomicI32::new(0),
            cursor: UnsafeCell::new(0),
        };
        (*space.piece(0)).stack.push([a, b]);
        work.run();
        work.close();
        for at in 0..(work.made.load(Ordering::Relaxed) as usize).min(MOST) {
            (*space.piece(at as u32)).clear();
        }
    }
}

impl Work<'_> {
    unsafe fn run(&self) {
        let arena = self.space.0;
        let seat = arena.sit().unwrap();
        let first = self.space.piece(0);
        unsafe {
            arena
                .work
                .store(std::ptr::from_ref(self).cast_mut().cast(), Ordering::SeqCst);
            if self.roam(&seat, &mut *first, _rdtsc() + ALONE) {
                self.finish(0);
                self.labour(&seat, true);
            } else {
                let resumed = AtomicBool::new(false);
                lend(HELPERS, &|_| {
                    if block() != self.owner {
                        self.help();
                    } else if !resumed.swap(true, Ordering::Relaxed) {
                        self.roam(&seat, &mut *self.space.piece(0), u64::MAX);
                        self.finish(0);
                        self.labour(&seat, true);
                    }
                });
            }
        }
        arena.work.store(std::ptr::null_mut(), Ordering::SeqCst);
        fence(Ordering::SeqCst);
        while arena.guests.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let same = unchanged(
        0x51f_7060,
        0x51f_7153,
        "1735f715cd8d52ae36b291c57d4e16c0623bbc9e54ecf9c7d7c57463a72e70d4",
    ) && unchanged(
        0x34_0b00,
        0x34_0b59,
        "6c06892c756768d03df3de267ba7117207f4ca9e925e681a92225dc7036e1620",
    ) && unchanged(
        0x559_a040,
        0x559_a3fb,
        "0183c61514b4fa8873f947e766a0503314aa662535ee8c3813db503a068b0af8",
    ) && unchanged(
        0x4e9_9720,
        0x4e9_993f,
        "a862de697962f10d8ea0e5dd678ecaa9903098252b91ae4fbfe0682018c932f5",
    ) && unchanged(
        0x4e9_9940,
        0x4e9_9be4,
        "5565e12eb5476b25dcf92845d34229bdd03f18ff0a0e03cc4dd042fcaed71379",
    ) && unchanged(
        0x5_b720,
        0x5_b8b2,
        "75a41a1b8c6dd770c5959e6d0af98dc0f5f668ad81ff8a8aeef66a03568b8075",
    ) && unchanged(
        0x506_8250,
        0x506_827a,
        "5a93e9c3dcd7f7e9c4fb9265425bcfe1c9eaf446242c7286db36b7594296eb45",
    ) && unchanged(
        0x1a_1980,
        0x1a_19cb,
        "052a3ef64b2a76b3c56e37a0486ee1c715491a7e728950fd616c50e9ddf8113f",
    ) && unchanged(
        0x50f_6b70,
        0x50f_6bab,
        "5d088e4e9f6898c136e3a49d79921e110f5ba0a975b7e0f8fa8ea5a201118b22",
    ) && unchanged(
        0x51f_6e60,
        0x51f_6ee8,
        "34cd2e4bebaccd4175e55f16198e9b96ac01d8a23c061a671f76631267241a45",
    );
    if !same {
        crate::log::warn!("body: keeping the title's collision trees whole, instructions differ");
        return Ok(());
    }
    let base = base();
    let functions = unsafe {
        Functions {
            ground: Ground {
                world: base + WORLD,
            },
            walk: std::mem::transmute::<usize, Walk>(base + 0x34_0b00),
            touch: std::mem::transmute::<usize, Touch>(base + 0x4e9_9940),
            mark: std::mem::transmute::<usize, Mark>(base + 0x506_8250),
            rouse: std::mem::transmute::<usize, Rouse>(base + 0x50f_6b70),
        }
    };
    if TITLE.set(functions).is_err() {
        return Ok(());
    }
    if place(
        "collision trees",
        &[],
        &[call(
            "collision_tree",
            0x51f_7114,
            0x34_0b00,
            walk as *const () as usize,
        )],
    )? {
        SPACE.get_or_init(|| std::array::from_fn(|_| Arena::new()));
        wave::install()?;
    }
    Ok(())
}
