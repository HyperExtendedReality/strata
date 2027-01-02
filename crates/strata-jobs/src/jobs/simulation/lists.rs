//! Two streaming lists of the title: one it walks a wait on memory at a time, where asking for its records
//! together first makes the waits overlap, and one it sorts by a rank of four.

use super::TITLE;
use crate::patching::replace::{Call, Entry};
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

const REQUESTS: usize = 0x258_b150;
const LOADED: usize = 0x229_48f0;
const SLOTS: usize = 0xa02_4230;
const NO_ID: u32 = 0xfff_ffff;

#[repr(C)]
struct List {
    capacity: u32,
    count: u32,
    first: *const Request,
}

#[repr(C)]
struct Request {
    id: u32,
    _rest: [u8; 22],
    kind: u16,
}

#[repr(C)]
struct Slots {
    _handles: u64,
    first: u32,
    _kind: u32,
    count: u32,
    _reserved: [u32; 9],
    start: *const u8,
    stride: u32,
    _unused: [u32; 7],
    used: *const u8,
}

const _: () = {
    assert!(size_of::<List>() == 16);
    assert!(size_of::<Request>() == 28);
    assert!(std::mem::offset_of!(Request, kind) == 0x1a);
    assert!(std::mem::offset_of!(Slots, start) == 0x38);
    assert!(std::mem::offset_of!(Slots, used) == 0x60);
};

type Requests = unsafe extern "win64" fn(*const u8, usize, i32);

unsafe extern "win64" fn requests(queue: *const u8, context: usize, bucket: i32) {
    let base = TITLE.get().unwrap().base;
    unsafe {
        let group = queue.offset(bucket as isize * 160 + 0x20);
        // Copies: other threads write the title's memory, so no reference is made to it.
        let list = group
            .cast::<List>()
            .add(queue.add(0x14).cast::<u32>().read() as usize)
            .read();
        let count = list.count.min(256);
        if count > 1 {
            let loading = group.add(0x38).cast::<*const u32>().read();
            let slots = ((base + SLOTS) as *const Slots).read();
            let checked = queue.add(0x168e0).cast::<usize>().read() == base + LOADED;
            let slot = |request: *const Request| {
                let index = ((*request).id & NO_ID).wrapping_sub(slots.first);
                (checked && (*request).kind & 0x1e0 == 0xa0 && index < slots.count).then(|| {
                    (
                        index,
                        slots
                            .start
                            .wrapping_add(index as usize * slots.stride as usize),
                    )
                })
            };
            for i in 0..count as usize {
                let request = list.first.add(i);
                let id = (*request).id & NO_ID;
                if id != NO_ID {
                    _mm_prefetch::<_MM_HINT_T0>(
                        loading.wrapping_add(id as usize / 503 / 32).cast(),
                    );
                }
                if let Some((_, at)) = slot(request) {
                    _mm_prefetch::<_MM_HINT_T0>(at.cast());
                    _mm_prefetch::<_MM_HINT_T0>(at.wrapping_add(0x28).cast());
                }
            }
            for i in 0..count as usize {
                if let Some((index, at)) = slot(list.first.add(i))
                    && slots.used.add(index as usize / 8).read() >> (index % 8) & 1 != 0
                {
                    let object = at.cast::<*const u8>().read();
                    _mm_prefetch::<_MM_HINT_T0>(object.wrapping_add(0xc4).cast());
                }
            }
            crate::host::total!("simulation requests fetched ahead", count);
        }
        std::mem::transmute::<usize, Requests>(base + REQUESTS)(queue, context, bucket);
    }
}

// The title's comparator for this list is `(b[1] & 3) - (a[1] & 3)`, and its `qsort` keeps equals in place.
unsafe extern "win64" fn by_rank(list: *mut *const u32, count: usize) {
    if count < 2 {
        return;
    }
    let list = unsafe { std::slice::from_raw_parts_mut(list, count) };
    let ranks: Vec<u8> = list
        .iter()
        .map(|&at| unsafe { at.add(1).read() } as u8 & 3)
        .collect();
    crate::host::total!("simulation records ranked", count);
    if ranks.is_sorted_by(|a, b| a >= b) {
        return;
    }
    let mut next = [0; 4];
    for &rank in &ranks {
        for later in &mut next[..usize::from(rank)] {
            *later += 1;
        }
    }
    let before = list.to_vec();
    for (at, rank) in before.into_iter().zip(ranks) {
        let place = &mut next[usize::from(rank)];
        list[*place] = at;
        *place += 1;
    }
}

pub(super) fn paths(
    base: usize,
    same: impl Fn(usize, usize, &str) -> bool,
    calls: &mut Vec<Call<'static>>,
    entries: &mut Vec<Entry<'static>>,
) {
    if same(
        0x9d93f0,
        0x9d949b,
        "9a704bf33f9fa7224faef039b5af72aaaeb26672db820d0f5d7fea499dde7ac8",
    ) && same(
        REQUESTS,
        0x258b942,
        "ba9f421abd9ef25da7514e74a7b2cfd6e0b215e05986b3194a2c7586e15a3c4d",
    ) && same(
        LOADED,
        0x2294969,
        "334ebb646f1911aba29d688afa7ce55a766ed9906de64ef421f5f21dfef39c9d",
    ) {
        calls.push(Call {
            name: "simulation_requests",
            at: base + 0x9d943f,
            expected: [0xe8, 0x0c, 0x1d, 0xbb, 0x01],
            with: requests as *const () as usize,
        });
    }
    if same(
        0x55ab1d0,
        0x55ab1e5,
        "2fa0591b720f5b5e0b11f10b550630ccde027187fff971721095ce7413d62959",
    ) && same(
        0x55ab1f0,
        0x55ab354,
        "8d3656e7c29c1a4bdfd96877aa8492063d06f75eb3572d5082abe8270b90dfe4",
    ) {
        entries.push(Entry {
            name: "simulation_ranks",
            at: base + 0x55ab34d,
            expected: &[0x48, 0xff, 0x25, 0x64, 0x95, 0x1e, 0x01],
            with: by_rank as *const () as usize,
        });
    }
}
