use super::{GLOBAL, LOCAL, global, key};
use crate::jobs::fan::fan;
use crate::jobs::image::{Code, base, fetch, over, read, same};
use crate::jobs::sweeps::{Shares, part};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

static MISSING: AtomicUsize = AtomicUsize::new(0);

type Submit = unsafe extern "win64" fn(usize, *const Missing, u16, u16);
type Find = unsafe extern "win64" fn(usize, u32) -> usize;

#[repr(C)]
struct Missing {
    ids: *const u32,
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Range {
    module: usize,
    end: u32,
    _reserved: u32,
}

const _: () = assert!(size_of::<Range>() == 16);

#[derive(Clone, Copy)]
struct Module {
    at: usize,
    keys: (u32, u32),
    first: u32,
    kind: u32,
    find: usize,
    direct: bool,
    items: usize,
    stride: u32,
    used: usize,
}

thread_local! {
    static SPACE: RefCell<Vec<u32>> = RefCell::default();
    static SHARES: RefCell<Shares<Vec<u32>>> = RefCell::default();
}

const BATCH: usize = 32;
const PIECE: u32 = 1024;
const PIECES: u32 = 8;

unsafe fn module(base: usize, key: u32) -> Option<Module> {
    unsafe {
        let count = usize::from(read::<u16>(base + 0xabc_d208));
        let ranges = std::slice::from_raw_parts(read::<*const Range>(base + 0xabc_d200), count);
        let i = ranges.partition_point(|range| range.end <= key);
        let range = ranges.get(i)?;
        let at = range.module;
        let find = read::<usize>(read::<usize>(at) + 0x68);
        Some(Module {
            at,
            keys: (if i == 0 { 0 } else { ranges[i - 1].end }, range.end),
            first: read(at + 8),
            kind: read(at + 12),
            find,
            direct: find == base + 0x4da_2450,
            items: read(at + 0x38),
            stride: read(at + 0x40),
            used: read(at + 0x60),
        })
    }
}

struct Search {
    base: usize,
    first: u32,
    shift: usize,
    resident: usize,
}

impl Search {
    unsafe fn scan(&self, ids: &[u32], missing: &mut Vec<u32>, alone: bool) -> bool {
        let &Self {
            base,
            first,
            shift,
            resident,
        } = self;
        let mut found: Option<Module> = None;
        unsafe {
            for ids in ids.chunks(BATCH) {
                let mut wanted = [0u32; BATCH];
                let mut item = [0usize; BATCH];
                let mut used = [(0usize, 0u32); BATCH];
                for (i, &id) in ids.iter().enumerate() {
                    let at = (key(global(first, id)) as usize * 4).wrapping_add(shift) >> 2;
                    wanted[i] = at as u32 & GLOBAL;
                    fetch(resident + (key(wanted[i]) >> 5) as usize * 4);
                }
                for i in 0..ids.len() {
                    let id = wanted[i];
                    if id == GLOBAL
                        || read::<u32>(resident + (id >> 5) as usize * 4) >> (id & 31) & 1 == 0
                    {
                        continue;
                    }
                    if !found.is_some_and(|m| (m.keys.0..m.keys.1).contains(&id)) {
                        found = module(base, id);
                    }
                    let Some(module) = found else { continue };
                    let local = id.wrapping_sub(module.first) & LOCAL;
                    if !module.direct {
                        if !alone {
                            return false;
                        }
                        let find = std::mem::transmute::<usize, Find>(module.find);
                        let id = local | (module.kind & 0x3f) << 22;
                        item[i] = usize::from(find(module.at, id) != 0);
                        continue;
                    }
                    item[i] = module.items + local.wrapping_mul(module.stride) as usize;
                    used[i] = (module.used + (local >> 3) as usize, local & 7);
                    fetch(item[i]);
                    fetch(used[i].0);
                }
                for (i, &id) in ids.iter().enumerate() {
                    let present = match item[i] {
                        0 => false,
                        1 => true,
                        at => {
                            let (map, bit) = used[i];
                            read::<u8>(map) >> bit & 1 != 0 && read::<usize>(at) != 0
                        }
                    };
                    if !present {
                        missing.push(global(first, id));
                    }
                }
            }
        }
        true
    }

    unsafe fn split(&self, ids: &[u32], missing: &mut Vec<u32>) -> bool {
        let count = ids.len() as u32;
        let pieces = (count / PIECE).min(PIECES);
        if pieces < 2 {
            return false;
        }
        let whole = AtomicBool::new(true);
        SHARES.with_borrow_mut(|shares| {
            shares.fit(pieces);
            let shares = &*shares;
            fan(pieces, &|piece| unsafe {
                let share = shares.own(piece);
                share.clear();
                let (start, end) = part(count, piece, pieces);
                if !self.scan(&ids[start as usize..end as usize], share, false) {
                    whole.store(false, Ordering::Relaxed);
                }
            });
            let whole = whole.into_inner();
            if whole {
                for piece in 0..pieces {
                    missing.extend_from_slice(unsafe { shares.own(piece) });
                }
            }
            whole
        })
    }
}

unsafe fn collect(request: *const u8, missing: &mut Vec<u32>) {
    unsafe {
        let base = base();
        let request = request.addr();
        let count = read::<u32>(request + 0x8c) as usize;
        if count == 0 {
            return;
        }
        let ids = std::slice::from_raw_parts(read::<*const u32>(request + 0x90), count);
        let manager = read::<usize>(base + 0x764_b240);
        let search = Search {
            base,
            first: read(read::<usize>(request + 8) + 8),
            shift: read::<usize>(base + 0xabc_c598).wrapping_sub(read(base + 0x764_a918)),
            resident: read(manager + 0x1_6850),
        };
        if !search.split(ids, missing) {
            search.scan(ids, missing, true);
        }
    }
}

unsafe extern "win64" fn request(request: *const u8) {
    unsafe {
        let mut space = SPACE.take();
        space.clear();
        collect(request, &mut space);
        if !space.is_empty() {
            let base = base();
            let submit = std::mem::transmute::<usize, Submit>(base + 0x4ce0);
            let list = Missing {
                ids: space.as_ptr(),
                count: space.len() as u32,
            };
            let priority = read::<u16>(request.addr() + 0x15c);
            submit(read(base + 0x764_b240), &list, priority, 0);
        }
        SPACE.set(space);
    }
}

pub(super) fn install() {
    let collect = [
        Code(
            0x4da21d0,
            0x4da2278,
            "57387cd2a1278d455ac6d77a442ead42fe6e0ee835412f54ccb739496ab2fd85",
        ),
        Code(
            0x4da2360,
            0x4da242e,
            "b2e976863734aeebdad70936c0c1eb4d6858be455c8bc5f75276c82b98a1caca",
        ),
        Code(
            0x4da24a0,
            0x4da24de,
            "fd4ab6234b7b1d95a4f7e80f6ebab9776b6c4f30c3d919cb5a33df74e99bc7b2",
        ),
        Code(
            0x4da24e0,
            0x4da2566,
            "590ef72e70e3ed1b58fe30bf87400f67f2ddb477039d52b04a52f8539935d75e",
        ),
    ];
    if same("missing resources", &collect) {
        over(
            "missing resources",
            0x4da_21d0,
            &[0x55, 0x41, 0x57, 0x41, 0x56],
            &[],
            request as *const () as usize,
            &MISSING,
        );
    }
}
