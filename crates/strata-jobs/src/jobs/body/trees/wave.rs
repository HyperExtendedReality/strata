use super::{
    Branch, Inside, Marks, Node, PARTS, Parts, Ring, Touch, WAKE, WORLD, block, lend_hand,
};
use crate::jobs::image::{base, call, fetch, place, read, unchanged};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::_rdtsc;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};

const BODIES: usize = 0x28;
const TREES: usize = 0x1_41a8;
const LEAVES: usize = 0x68;
const LEAF: usize = 0x50;

const STEP: usize = 0xa95_dee0;
const CONTEXT: usize = 0x2_0ec8;

const COUNT: usize = 0x6c;
const PAIRS: usize = 0x70;
const TURNS: usize = 0x78;
const CURSOR: usize = 0x7c;
const FRESH: usize = 0x88;
const DUE: usize = 0xc0e8;
const EVENT: usize = 0xc0f0;
const TAGS: usize = 0xc0f8;
const BLOCK: u32 = 100;
const LAST: u32 = 0x8000_0001;
const SETTLED: u32 = 0x8000_0000;
const PATIENCE: u64 = 300_000;

const QUEUE: usize = 0x76c;
const OPENED: usize = 0x12e0;
const LAUNCHED: [usize; 2] = [0x10, 0x18];
const FREE_HANDS: u32 = 6;

const FAR: usize = 24;
const NEAR: usize = 12;

type Launch = unsafe extern "win64" fn(*mut u8, *mut u8);
type Linger = unsafe extern "win64" fn(*mut u32, u32, u32) -> u8;
type Recheck = unsafe extern "win64" fn(*mut u8);
type Arrange = unsafe extern "win64" fn(*mut u8);
type Quiet = unsafe extern "win64" fn(*mut Node);
type Crew = unsafe extern "win64" fn(*mut u8) -> usize;
type Nested = unsafe extern "win64" fn(*mut Node, *mut Node, *mut Parts);
type Rouse = unsafe extern "win64" fn(usize);
type Signal = unsafe extern "win64" fn(usize) -> i32;
type Wait = unsafe extern "win64" fn(usize) -> u32;
type Join = unsafe extern "win64" fn(*mut u8);

struct Wave {
    base: usize,
    launch: Launch,
    linger: Linger,
    arrange: Arrange,
    quiet: Quiet,
    crew: Crew,
    touch: Touch,
    nested: Nested,
    rouse: Rouse,
    signal: Signal,
    search: Recheck,
    shift: Recheck,
    wait: Wait,
    join: Join,
}

static WAVE: OnceLock<Wave> = OnceLock::new();
static ROOMY: AtomicBool = AtomicBool::new(false);
static CREWMAN: AtomicU64 = AtomicU64::new(0);

const KIND: usize = 0x534;
const FLAGS: usize = 0x12d8;
const HEAP: usize = 0x13a8;
const SCOPE: usize = 0x1400;
const OWN_HEAP: usize = 0xaad_45b0;
const OWN_SCOPE: usize = 0x909_0628;
const KINDS_OF_CREW: u32 = 2;
const CONTROL: u32 = 0xffc0;

fn float_mode() -> u32 {
    let mut mode = 0u32;
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut mode, options(nostack, preserves_flags));
    }
    mode & CONTROL
}

unsafe fn set_float_mode(mode: u32) {
    unsafe {
        std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const mode, options(nostack, preserves_flags));
    }
}

unsafe fn context(wave: &Wave) -> *mut u8 {
    unsafe { read(read::<usize>(wave.base + STEP) + CONTEXT) }
}

fn remember_crewman() {
    let mark = |mark: usize| unsafe { read::<u32>(block().addr() + mark) };
    if CREWMAN.load(Ordering::Relaxed) == 0 && mark(KIND) < KINDS_OF_CREW {
        let flags = mark(FLAGS);
        let crewman = u64::from(flags) << 32 | u64::from(float_mode());
        CREWMAN.store(crewman, Ordering::Relaxed);
    }
}

unsafe fn join_in(wave: &Wave, work: impl FnOnce()) {
    let crewman = CREWMAN.load(Ordering::Relaxed);
    let block = block();
    unsafe {
        let at = |mark: usize| block.addr() + mark;
        let heap: usize = read(at(HEAP));
        if crewman == 0
            || read::<u32>(at(KIND)) < KINDS_OF_CREW
            || read::<usize>(at(SCOPE)) != wave.base + OWN_SCOPE
            || heap != 0 && heap != read::<usize>(wave.base + OWN_HEAP)
        {
            return;
        }
        let flags = block.add(FLAGS).cast::<u32>();
        let own = (flags.read(), float_mode());
        flags.write((crewman >> 32) as u32);
        set_float_mode(crewman as u32);
        work();
        set_float_mode(own.1);
        flags.write(own.0);
    }
}

unsafe extern "win64" fn settle(event: usize) -> u32 {
    unsafe {
        let wave = WAVE.get().unwrap();
        join_in(wave, || {
            let context = context(wave);
            let inside = Inside::enter();
            (wave.search)(context);
            let turns = &*context.add(TURNS).cast::<AtomicI32>();
            while turns.load(Ordering::Relaxed) > 0 {
                recheck(context);
            }
            inside.leave();
            let due = &*context.add(DUE).cast::<AtomicU32>();
            let mut since = _rdtsc();
            while due.load(Ordering::Acquire) != SETTLED {
                if lend_hand() {
                    since = _rdtsc();
                } else if _rdtsc().wrapping_sub(since) > PATIENCE {
                    break;
                }
                std::hint::spin_loop();
            }
        });
        (wave.wait)(event)
    }
}

unsafe extern "win64" fn finish(jobs: *mut u8) {
    unsafe {
        let wave = WAVE.get().unwrap();
        join_in(wave, || (wave.shift)(context(wave)));
        (wave.join)(jobs);
    }
}

unsafe extern "win64" fn linger(spent: *mut u32, step: u32, most: u32) -> u8 {
    unsafe {
        if lend_hand() {
            return 1;
        }
        (WAVE.get().unwrap().linger)(spent, step, most)
    }
}

struct Field {
    bodies: usize,
    leaves: usize,
}

impl Field {
    unsafe fn of(base: usize) -> Self {
        unsafe {
            let world: usize = read(base + WORLD);
            Self {
                bodies: read(world + BODIES),
                leaves: read(read::<usize>(world + TREES) + LEAVES),
            }
        }
    }

    #[inline(always)]
    fn leaf(&self, body: u16) -> usize {
        self.leaves + usize::from(body) * LEAF
    }

    #[inline(always)]
    unsafe fn node(&self, body: u16) -> *mut Node {
        unsafe { read(self.leaf(body)) }
    }
}

#[inline(always)]
unsafe fn ids(pairs: *const u32, at: usize) -> [u16; 2] {
    let pair = unsafe { pairs.add(at).read() };
    [pair as u16, (pair >> 16) as u16]
}

unsafe extern "win64" fn arrange(world: *mut u8) {
    unsafe {
        let wave = WAVE.get().unwrap();
        (wave.arrange)(world);
        let context: usize = read(read::<usize>(wave.base + STEP) + CONTEXT);
        let count = read::<i32>(context + COUNT).max(0) as usize;
        let pairs: *const u32 = read(context + PAIRS);
        let field = Field::of(wave.base);
        for at in 0..count + NEAR {
            if at < count {
                for body in ids(pairs, at) {
                    fetch(field.leaf(body));
                }
            }
            if at >= NEAR {
                for body in ids(pairs, at - NEAR) {
                    fetch(field.node(body).addr() + std::mem::offset_of!(Node, live));
                }
            }
        }
    }
}

unsafe extern "win64" fn recheck(context: *mut u8) {
    unsafe {
        let wave = WAVE.get().unwrap();
        remember_crewman();
        let turns = &*context.add(TURNS).cast::<AtomicI32>();
        if turns.fetch_sub(1, Ordering::SeqCst) <= 0 {
            return;
        }
        let at = context.addr();
        let crew = (wave.crew)(context);
        let fresh: *mut Ring = read(at + FRESH);
        let marks: *mut Marks = read(at + TAGS);
        let mut found = 0u32;
        let mut parts = MaybeUninit::<Parts>::uninit();
        let parts = parts.as_mut_ptr();
        (&raw mut (*parts).fresh).write(fresh);
        (&raw mut (*parts).marks).write(marks);
        (&raw mut (*parts).count).write(0);
        (&raw mut (*parts).crew).write(crew);
        (&raw mut (*parts).found).write(&raw mut found);
        let cursor = &*context.add(CURSOR).cast::<AtomicU32>();
        let count: u32 = read(at + COUNT);
        let pairs: *const u32 = read(at + PAIRS);
        let field = Field::of(wave.base);
        loop {
            let first = cursor.fetch_add(BLOCK, Ordering::SeqCst);
            if first >= count {
                break;
            }
            let last = first.saturating_add(BLOCK).min(count) as usize;
            for at in first as usize..last {
                if at + FAR < last {
                    for body in ids(pairs, at + FAR) {
                        fetch(field.leaf(body));
                        fetch(field.leaf(body) + 0x40);
                        fetch(field.bodies + usize::from(body) * 16);
                    }
                }
                if at + NEAR < last {
                    for body in ids(pairs, at + NEAR) {
                        fetch(field.node(body).addr());
                        let body: usize = read(field.bodies + usize::from(body) * 16);
                        fetch(body);
                        fetch(body + 0x38);
                    }
                }
                let [a, b]: Branch = ids(pairs, at).map(|body| field.node(body));
                if (wave.touch)(a, b, marks, fresh, parts) != 0 {
                    let more = (&raw const found).read_volatile() + 1;
                    (&raw mut found).write_volatile(more);
                    if more >= WAKE && crew != 0 {
                        (wave.rouse)(crew);
                        (&raw mut found).write_volatile(0);
                    }
                }
                loop {
                    let left = (&raw const (*parts).count).read_volatile();
                    if left <= 0 {
                        break;
                    }
                    let left = left as usize - 1;
                    debug_assert!(left < PARTS);
                    (&raw mut (*parts).count).write_volatile(left as i32);
                    let [a, b] = (&raw const (*parts).list[left]).read_volatile();
                    (wave.nested)(a, b, parts);
                }
            }
        }
        let due = &*context.add(DUE).cast::<AtomicU32>();
        if due.fetch_sub(1, Ordering::SeqCst) == LAST {
            (wave.signal)(read(at + EVENT));
        }
    }
}

struct Stop {
    node: *mut Node,
    above: u32,
    live: bool,
}

thread_local! {
    static ROUND: UnsafeCell<Vec<Stop>> = const { UnsafeCell::new(Vec::new()) };
}

unsafe extern "win64" fn quiet(root: *mut Node) {
    if root.is_null() {
        return unsafe { (WAVE.get().unwrap().quiet)(root) };
    }
    ROUND.with(|round| unsafe {
        let round = &mut *round.get();
        round.clear();
        round.push(Stop {
            node: root,
            above: 0,
            live: false,
        });
        let mut at = 0;
        while at < round.len() {
            let node = round[at].node;
            if (*node).live == 1 {
                if (*node).missed == 1 {
                    (*node).missed = 0;
                    round[at].live = true;
                } else {
                    (*node).live = 0;
                    if !(*node).second.is_null() {
                        for node in [(*node).first, (*node).second] {
                            fetch(node.addr());
                            fetch(node.addr() + std::mem::offset_of!(Node, second));
                            round.push(Stop {
                                node,
                                above: at as u32,
                                live: false,
                            });
                        }
                    }
                }
            }
            at += 1;
        }
        for at in (1..round.len()).rev() {
            if round[at].live {
                let above = round[at].above as usize;
                round[above].live = true;
                (*round[above].node).live = 1;
            }
        }
    });
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let same = [
        (
            0x444_e0e0,
            0x444_ea1a,
            "06cba6e26b3bd9dadbe8ec80ddb16a550b464521f25ca3bc3411f777ec4347af",
        ),
        (
            0x34_0b60,
            0x34_0ed1,
            "8f737592fea69c0afb2d6a607d06febb6625396ed50e446b612b743e6e3959fa",
        ),
        (
            0x34_08b0,
            0x34_0af3,
            "70fe2b5eff45722b34556bd33cb5115f18dd0f1a38443aeb3986c90f05bce129",
        ),
        (
            0x4de_5b80,
            0x4de_5bce,
            "233c7b4a3a5a4c9a31cf346e39d5d357b57860ebae5dbe7f7da94110962aa164",
        ),
        (
            0x20f_2750,
            0x20f_275a,
            "f455d3c1c456436a59c2965b59b12bb6a07e98df71fcb8d68379d8fc0902716c",
        ),
        (
            0x4da_a230,
            0x4da_a2ab,
            "6f90a255d8f3e427d5291c185d342d0b6b383342c7256287cb3264a00677ec14",
        ),
        (
            0x4da_4020,
            0x4da_40c9,
            "f31c1df14cfb63e1a75910a0a54caee21f2c4bf2d4740b8da7a23cdac966cdc9",
        ),
        (
            0x51f_7160,
            0x51f_71b0,
            "4944d4d60cd1cf3e2c40d1d4ec310650d8e695c9d018f3f8f9746f9bb288cf36",
        ),
        (
            0x51f_6e60,
            0x51f_6ee8,
            "34cd2e4bebaccd4175e55f16198e9b96ac01d8a23c061a671f76631267241a45",
        ),
        (
            0x51f_6f30,
            0x51f_7054,
            "4a36ff6f3683fb990a1d8e26fd5a0694e793c2c50c103f3f4d440cfb015c1965",
        ),
        (
            0x503_0d30,
            0x503_0d64,
            "d8ed31a88d9be7be95a3dff121070ffc3d397743141d1a4d7eb9de3ae52b2803",
        ),
        (
            0x17_84d0,
            0x17_84dc,
            "f2d8c121916e97a50b3edf98220341a048773fd027cfa420615938b0017faaf7",
        ),
        (
            0x489_6390,
            0x489_6532,
            "ec2e409d8179e63b98b8d58dba2ce01fca2256715622052036d565d6613d3f18",
        ),
        (
            0x48_fef0,
            0x48_ff66,
            "aa8eed09b75857db33e00c2dc173e7aec9c07ad5899c3a6e80d54ba004fc5520",
        ),
    ]
    .iter()
    .all(|&(start, end, expected)| unchanged(start, end, expected));
    if !same {
        crate::log::warn!("body: keeping the title's collision wave, instructions differ");
        return Ok(());
    }
    let base = base();
    let wave = unsafe {
        Wave {
            base,
            launch: std::mem::transmute::<usize, Launch>(base + 0x4da_4020),
            linger: std::mem::transmute::<usize, Linger>(base + 0x4da_a230),
            arrange: std::mem::transmute::<usize, Arrange>(base + 0x50b_8240),
            quiet: std::mem::transmute::<usize, Quiet>(base + 0x20f_2750),
            crew: std::mem::transmute::<usize, Crew>(base + 0x51f_7160),
            touch: std::mem::transmute::<usize, Touch>(base + 0x4e9_9940),
            nested: std::mem::transmute::<usize, Nested>(base + 0x4e9_9720),
            rouse: std::mem::transmute::<usize, Rouse>(base + 0x50f_6b70),
            signal: std::mem::transmute::<usize, Signal>(base + 0x5930),
            search: std::mem::transmute::<usize, Recheck>(base + 0x51f_7060),
            shift: std::mem::transmute::<usize, Recheck>(base + 0x51f_6e60),
            wait: std::mem::transmute::<usize, Wait>(base + 0x17_84d0),
            join: std::mem::transmute::<usize, Join>(base + 0x503_0d30),
        }
    };
    if WAVE.set(wave).is_err() {
        return Ok(());
    }
    let call = |at, target, with| call("collision_wave", at, target, with);
    place(
        "collision wave",
        &[],
        &[
            call(0x444_e402, 0x50b_8240, arrange as *const () as usize),
            call(0x444_e67e, 0x17_84d0, settle as *const () as usize),
            call(0x444_e7a0, 0x503_0d30, finish as *const () as usize),
            call(0x444_e76f, 0x20f_2750, quiet as *const () as usize),
            call(0x444_e778, 0x20f_2750, quiet as *const () as usize),
            call(0x34_0e8b, 0x4da_a230, linger as *const () as usize),
            call(0x51f_7073, 0x34_08b0, recheck as *const () as usize),
        ],
    )?;
    Ok(())
}
