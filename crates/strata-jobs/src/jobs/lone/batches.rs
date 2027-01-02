use super::body::{ahead, lot};
use super::fan::{hands, offer};
use crate::jobs::image::{base, call, place, unchanged};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::_rdtsc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

type Run = unsafe extern "win64" fn(*mut u8, u32);
type Item = unsafe extern "win64" fn(*mut u8) -> u8;
type Retire = unsafe extern "win64" fn(*mut u8, u32, u8);
type Tell = unsafe extern "win64" fn(*mut u8, i32, *const u16, u32);

struct Kind {
    pool: usize,
    item: usize,
    once: bool,
    ahead: Option<usize>,
    whole: usize,
    each: AtomicU32,
}

static MINDS: Kind = Kind {
    pool: 0x99a_b138,
    item: 0x4dd_4a00,
    once: true,
    ahead: None,
    whole: MINDS_LOT,
    each: AtomicU32::new(0),
};
static PROBES: Kind = Kind {
    pool: 0x99a_ae88,
    item: 0x37f_17f0,
    once: false,
    ahead: Some(lot(PROBES_LOT as u32)),
    whole: PROBES_LOT,
    each: AtomicU32::new(0),
};

const PIECE: u64 = 27_000;
const SKIPPED: u8 = 0;
const KEPT: u8 = 1;
const DONE: u8 = 2;

impl Kind {
    fn pieces(&self, count: u32) -> u32 {
        let hands = hands();
        if hands < 2 {
            return 1;
        }
        let whole = u64::from(self.each.load(Ordering::Relaxed)) * u64::from(count);
        (whole / PIECE).min(u64::from((2 * hands).min(count))) as u32
    }

    fn learn(&self, ticks: u64, count: u32) {
        let new = (ticks / u64::from(count)).min(1 << 24) as u32;
        let old = self.each.load(Ordering::Relaxed);
        self.each.store((old * 7 + new) / 8, Ordering::Relaxed);
    }
}

static BASE: OnceLock<usize> = OnceLock::new();

#[derive(Clone, Copy)]
struct Calls {
    items: *const Pool,
    item: Item,
    retire: Retire,
    tell: Tell,
}

unsafe impl Send for Calls {}
unsafe impl Sync for Calls {}

#[repr(C)]
struct Pool {
    items: *mut u8,
    stride: u32,
    _count: u32,
    _rest: [u8; 0x18],
    flags: *const u32,
    mask: u32,
}

#[repr(C)]
struct List {
    ids: *mut u16,
    count: u16,
    _rest: [u8; 0x16],
}

const _: () = {
    assert!(std::mem::offset_of!(Pool, flags) == 0x28);
    assert!(std::mem::offset_of!(Pool, mask) == 0x30);
    assert!(size_of::<List>() == 0x20);
};

#[derive(Clone, Copy)]
struct Manager(*mut u8);

unsafe impl Send for Manager {}
unsafe impl Sync for Manager {}

#[inline(always)]
unsafe fn read<T: Copy>(at: *const u8) -> T {
    unsafe { at.cast::<T>().read() }
}

impl Manager {
    fn raw(self) -> *mut u8 {
        self.0
    }

    unsafe fn listed(self) -> u32 {
        u32::from(unsafe { read::<u16>(self.0.add(0x20)) })
    }

    unsafe fn list(self, batch: u32, listed: u32) -> *mut List {
        unsafe {
            if batch < listed {
                read::<*mut List>(self.0.add(0x18)).add(batch as usize)
            } else {
                read::<*mut List>(self.0.add(0x30)).add((batch - listed) as usize)
            }
        }
    }

    unsafe fn whole(self) -> bool {
        unsafe { read::<i32>(self.0.add(0x110)) < 5 }
    }

    unsafe fn port(self) -> Option<(*mut u8, i32)> {
        unsafe {
            let pipe = read::<*mut u8>(self.0.add(0x150));
            (!pipe.is_null()).then(|| (pipe, i32::from(read::<i16>(self.0.add(0x192)))))
        }
    }

    unsafe fn forget(self, batch: u32, listed: u32) {
        unsafe {
            if batch >= listed {
                let list = self.list(batch, self.listed());
                (*list).count = 0;
            }
        }
    }
}

impl Calls {
    unsafe fn of(kind: &Kind) -> Self {
        let base = *BASE.get().unwrap();
        unsafe {
            Self {
                items: ((base + kind.pool) as *const *const Pool).read(),
                item: std::mem::transmute::<usize, Item>(base + kind.item),
                retire: std::mem::transmute::<usize, Retire>(base + 0x5_4d50),
                tell: std::mem::transmute::<usize, Tell>(base + 0x4e7_eea0),
            }
        }
    }

    #[inline(always)]
    unsafe fn run(&self, id: u16) -> Option<bool> {
        unsafe {
            let pool = &*self.items;
            let flags = pool.flags.add(usize::from(id)).read();
            if !flags & pool.mask != 0 || pool.items.is_null() {
                return None;
            }
            let at = pool.stride.wrapping_mul(u32::from(id)) as usize;
            Some((self.item)(pool.items.add(at)) != 0)
        }
    }

    unsafe fn tell(&self, port: Option<(*mut u8, i32)>, ids: *const u16, count: u32) {
        if let Some((pipe, port)) = port {
            unsafe { (self.tell)(pipe, port, ids, count) };
        }
    }
}

unsafe fn lots(manager: Manager, batch: u32, kind: &Kind) {
    unsafe {
        let listed = manager.listed();
        let list = manager.list(batch, listed);
        let count = u32::from((*list).count);
        let pieces = kind.pieces(count);
        if pieces < 2 {
            let began = _rdtsc();
            original(kind.whole)(manager.raw(), batch);
            if count != 0 {
                kind.learn(_rdtsc().wrapping_sub(began), count);
            }
            return;
        }
        let calls = Calls::of(kind);
        if let Some(lot) = kind.ahead {
            ahead(lot, manager.raw() as usize, batch);
        }
        let whole = manager.whole();
        let ids = List::shared(list);
        let ends: Vec<AtomicU8> = std::iter::repeat_with(|| AtomicU8::new(SKIPPED))
            .take(count as usize)
            .collect();
        offer(pieces, &|piece| {
            for i in count * piece / pieces..count * (piece + 1) / pieces {
                let ids = &ids;
                let end = match calls.run(ids.at(i)) {
                    None => SKIPPED,
                    Some(true) => KEPT,
                    Some(false) => DONE,
                };
                ends[i as usize].store(end, Ordering::Relaxed);
            }
        });
        for (i, end) in ends.iter().enumerate() {
            let id = ids.at(i as u32);
            let end = end.load(Ordering::Relaxed);
            if batch < listed && (end == DONE || end == KEPT && kind.once) {
                (calls.retire)(manager.raw(), u32::from(id), 4);
            }
            if !whole {
                calls.tell(manager.port(), &id, 1);
            }
        }
        if whole {
            calls.tell(manager.port(), (*list).ids, count);
        }
        manager.forget(batch, listed);
    }
}

struct Ids(*const u16);

unsafe impl Sync for Ids {}

impl Ids {
    #[inline(always)]
    unsafe fn at(&self, i: u32) -> u16 {
        unsafe { self.0.add(i as usize).read() }
    }
}

impl List {
    unsafe fn shared(list: *mut List) -> Ids {
        Ids(unsafe { (*list).ids })
    }
}

const MINDS_LOT: usize = 0x37f_9a30;
const PROBES_LOT: usize = 0x392_4040;

fn original(at: usize) -> Run {
    unsafe { std::mem::transmute::<usize, Run>(BASE.get().unwrap() + at) }
}

unsafe extern "win64" fn minds(manager: *mut u8, batch: u32) {
    unsafe { lots(Manager(manager), batch, &MINDS) }
}

unsafe extern "win64" fn probes(manager: *mut u8, batch: u32) {
    unsafe { lots(Manager(manager), batch, &PROBES) }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let same = [
        (
            MINDS_LOT,
            0x37f_9c69,
            "6989207bcd2babbf42296dbd007058c572ce03b7f45d0c11d848de3b0853c2b3",
        ),
        (
            PROBES_LOT,
            0x392_4283,
            "30abca2c0266706afb76b68891d1f338c2ac3b55d1baa59159477264e6efeda8",
        ),
        (
            0x5_4d50,
            0x5_4de1,
            "6009093587993e8f1db494fc8fbe0f069e64c2d29e2a7f7cacc9023792b94c7c",
        ),
    ]
    .into_iter()
    .all(|(start, end, digest)| unchanged(start, end, digest));
    if !same {
        crate::log::warn!("lone jobs: keeping the title's component batches, instructions differ");
        return Ok(());
    }
    if BASE.set(base()).is_err() {
        return Ok(());
    }
    let call = |name, at, target, with| call(name, at, target, with);
    let minds = minds as *const () as usize;
    let probes = probes as *const () as usize;
    place(
        "component batches",
        &[],
        &[
            call("minds", 0x37f_9700, MINDS_LOT, minds),
            call("minds", 0x37f_97a1, MINDS_LOT, minds),
            call("probes", 0x392_3d10, PROBES_LOT, probes),
            call("probes", 0x392_3db1, PROBES_LOT, probes),
        ],
    )?;
    Ok(())
}
