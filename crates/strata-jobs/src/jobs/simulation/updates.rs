use super::{Ranges, TITLE};
use crate::jobs::prepare;
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch, _rdtsc};
use std::cell::Cell;
use std::sync::atomic::Ordering;

#[repr(C)]
struct Entry {
    object: *mut u8,
    _reserved: u32,
    flags: u32,
    data: u64,
    _tail: u64,
}

#[derive(Default)]
struct Batch {
    target: usize,
    calls: u32,
    changes: u32,
}

const _: () = assert!(size_of::<Entry>() == 32);
const WIDTH: u32 = 8;
type Update = unsafe extern "win64" fn(*mut u8, *mut u8, u32, u64);

thread_local! {
    static KIND: [Cell<usize>; 32] = const { [const { Cell::new(0) }; 32] };
    static COST: [Cell<u64>; 64] = const { [const { Cell::new(2500) }; 64] };
}

#[inline(always)]
fn claim(group: &Ranges, width: u32) -> (u32, u32) {
    let mut first = group.next.load(Ordering::Relaxed);
    loop {
        let left = group.pieces.saturating_sub(first);
        let n = width.min(left / 16);
        if n <= 1 {
            let first = group.next.fetch_add(1, Ordering::SeqCst);
            return (first, u32::from(first < group.pieces));
        }
        match group.next.compare_exchange_weak(
            first,
            first + n,
            Ordering::SeqCst,
            Ordering::Relaxed,
        ) {
            Ok(_) => return (first, n),
            Err(actual) => first = actual,
        }
    }
}

impl Batch {
    #[inline(always)]
    unsafe fn run(&mut self, src: *const Entry, n: u32, frame: u32) {
        unsafe {
            for i in 1..n as usize {
                let entry = src.add(i);
                if (*entry).flags & 1 != 0 {
                    _mm_prefetch::<_MM_HINT_T0>((*entry).object.wrapping_add(0x28).cast());
                }
            }
            for i in 0..n as usize {
                let entry = src.add(i);
                if (*entry).flags & 1 == 0 {
                    continue;
                }
                let object = (*entry).object;
                if object.is_null() {
                    continue;
                }
                let actor = object.add(0x28).cast::<*mut u8>().read();
                let target = actor.cast::<*const usize>().read().add(2).read();
                self.calls += 1;
                self.changes += u32::from(self.target != target);
                self.target = target;
                let callback = std::mem::transmute::<usize, Update>(target);
                callback(actor, object, frame, (*entry).data >> 8);
            }
        }
    }
}

pub(super) unsafe extern "win64" fn drain(group: *const Ranges) {
    let base = TITLE.get().unwrap().base;
    unsafe {
        let group = &*group;
        let items = ((base + 0x77a_e168) as *const *const Entry).read();
        let frame = ((base + 0x77a_e494) as *const u32).read();
        let kind = (std::ptr::from_ref(group).addr() / size_of::<Ranges>()) & 31;
        let estimate = KIND.with(|classes| classes[kind].get());
        let old = COST.with(|cost| cost[estimate].get());
        let width = (24_000 / old.max(1)).clamp(1, WIDTH as u64) as u32;
        let (mut first, mut n) = claim(group, width);
        if n == 0 {
            return;
        }
        let began = _rdtsc();
        let mut total = 0;
        let mut batch = Batch::default();
        prepare::lights::gather(|| {
            loop {
                batch.run(items.add(first as usize), n, frame);
                total += n;
                (first, n) = claim(group, width);
                if n == 0 {
                    break;
                }
            }
        });
        let ticks = _rdtsc().wrapping_sub(began) / u64::from(total);
        let class = if batch.changes == 1 {
            32 + (((batch.target >> 4) ^ (batch.target >> 10)) & 31)
        } else {
            kind
        };
        KIND.with(|classes| classes[kind].set(class));
        COST.with(|cost| cost[class].set((cost[class].get() * 3 + ticks.min(100_000)) / 4));
        crate::host::total!("simulation object callbacks", batch.calls);
        crate::host::total!("simulation callback runs", batch.changes);
        crate::host::total!("simulation reserved objects", total);
    }
}
