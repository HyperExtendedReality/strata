use super::{base, call, fetch, fetch_owned, global, place, read, title};
use crate::patching::replace::ReplaceError;
use std::sync::atomic::{AtomicU64, Ordering};

const TITLE: usize = 0x524_4d50;
const SIDE: usize = 0x8fc_0170;
const POOLS: usize = 0x8f2_3608;
const LONE: usize = 56;
const MIXED: List = List {
    counts: 0x8f7_1f48,
    items: 0x8f2_3d38,
};
const SAME: List = List {
    counts: 0x8fc_0168,
    items: 0x8f7_1f58,
};
const SPAN: usize = 0x2_7108;
const ROOM: usize = SPAN / 4;
const AHEAD: usize = 12;

const INDEX: u64 = 0x1_ffff;
const TURN: u64 = 0x3_fffe_0000;
const STEP: u64 = 1 << 17;
const FREE: u64 = 1 << 34;

struct List {
    counts: usize,
    items: usize,
}

#[derive(Clone, Copy)]
struct Chain {
    first: usize,
    last: u32,
    count: u32,
}

const EMPTY: Chain = Chain {
    first: 0,
    last: 0,
    count: 0,
};

struct Pool {
    marks: usize,
    items: usize,
    size: u32,
}

impl Pool {
    #[inline(always)]
    unsafe fn at(kind: usize) -> Self {
        unsafe {
            let pool = global::<usize>(POOLS + kind * 8);
            Self {
                marks: read(pool),
                items: read(pool + 0x10),
                size: read(pool + 0x20),
            }
        }
    }

    #[inline(always)]
    fn item(&self, index: u32) -> usize {
        self.items + index.wrapping_mul(self.size) as usize
    }
}

unsafe fn add(chain: &mut Chain, pool: &Pool, index: u32) {
    unsafe {
        let mark = (pool.marks + index as usize) as *mut u8;
        let item = pool.item(index);
        if mark.read() & 1 == 0 || item == 0 {
            return;
        }
        mark.write(mark.read() & 0xfe);
        if chain.count == 0 {
            chain.first = item;
        } else {
            (item as *mut u32).write_unaligned(chain.last & INDEX as u32);
        }
        chain.last = index;
        chain.count += 1;
    }
}

unsafe fn close(kind: usize, chain: Chain) {
    unsafe {
        let head = AtomicU64::from_ptr((global::<usize>(POOLS + kind * 8) + 0x18) as *mut u64);
        let count = u64::from(chain.count);
        let mut old = head.load(Ordering::Acquire);
        loop {
            (chain.first as *mut u32).write_unaligned((old & INDEX) as u32);
            let free = (old & !(TURN | INDEX)).wrapping_add(FREE.wrapping_mul(count));
            let turn = (old & TURN).wrapping_sub(STEP.wrapping_mul(count)) & TURN;
            let new = free | turn | u64::from(chain.last) & INDEX;
            match head.compare_exchange(old, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(now) => old = now,
            }
        }
    }
}

unsafe fn drain() {
    unsafe {
        let side = (!global::<u32>(SIDE) & 1) as usize;
        let count = |list: &List| global::<u32>(list.counts + side * 4) as usize;
        let (mixed, same) = (count(&MIXED), count(&SAME));
        if mixed > ROOM || same > ROOM {
            return;
        }
        let entry = |list: &List, i: usize| global::<u32>(list.items + side * SPAN + i * 4);
        let mut chains = [EMPTY; 256];
        for i in 0..mixed {
            if i + AHEAD < mixed {
                let later = entry(&MIXED, i + AHEAD);
                let pool = Pool::at(later as u8 as usize);
                fetch(pool.marks + (later >> 8) as usize);
                fetch_owned(pool.item(later >> 8));
            }
            let item = entry(&MIXED, i);
            let kind = item as u8 as usize;
            add(&mut chains[kind], &Pool::at(kind), item >> 8);
        }
        if same != 0 {
            let pool = Pool::at(LONE);
            for i in 0..same {
                if i + AHEAD < same {
                    let later = entry(&SAME, i + AHEAD);
                    fetch(pool.marks + later as usize);
                    fetch_owned(pool.item(later));
                }
                add(&mut chains[LONE], &pool, entry(&SAME, i));
            }
        }
        for (kind, chain) in chains
            .iter()
            .enumerate()
            .filter(|(_, chain)| chain.count != 0)
        {
            close(kind, *chain);
        }
        for list in [&MIXED, &SAME] {
            ((base() + list.counts + side * 4) as *mut u32).write(0);
        }
    }
}

unsafe extern "win64" fn give_back() {
    unsafe {
        drain();
        title::<unsafe extern "win64" fn()>(TITLE)();
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let calls = [call(
        "pool_returns",
        0x3d0_d54,
        TITLE,
        give_back as *const () as usize,
    )];
    place("pool returns", &[], &calls)?;
    Ok(())
}
