use super::{GLOBAL, global};
use crate::jobs::image::{Code, base, fetch, over, place, read, same};
use crate::patching::replace::{Entry, ReplaceError};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static RESUME: AtomicUsize = AtomicUsize::new(0);

type Wanted = unsafe extern "win64" fn(usize) -> u8;

const LIMIT: usize = 128;
const AHEAD: usize = 16;
const AGE: usize = 0xc8;
const YOUNG: f32 = 6.0;
const WANTED: [u8; 16] = [
    0x8b, 0x81, 0xb4, 0, 0, 0, 0x83, 0xe0, 0x3e, 0x83, 0xf8, 0x1e, 0x0f, 0x94, 0xc0, 0xc3,
];

#[repr(C)]
#[derive(Clone, Copy)]
struct Change {
    handle: u32,
    id: u32,
    age: f32,
}

const _: () = assert!(size_of::<Change>() == 12);

struct Changes {
    items: [MaybeUninit<Change>; LIMIT],
    count: usize,
}

impl Changes {
    const fn new() -> Self {
        Self {
            items: [const { MaybeUninit::uninit() }; LIMIT],
            count: 0,
        }
    }

    unsafe fn publish(&self, list: usize) {
        if self.count == 0 {
            return;
        }
        unsafe {
            let limit = read::<u32>(list);
            let used = AtomicU32::from_ptr((list + 4) as *mut u32);
            let n = self.count as u32;
            let first = used.try_update(Ordering::SeqCst, Ordering::Relaxed, |used| {
                let end = used.wrapping_add(n);
                (end <= limit).then_some(end)
            });
            if let Ok(first) = first {
                let to = read::<*mut Change>(list + 8).add(first as usize);
                std::ptr::copy_nonoverlapping(self.items.as_ptr().cast(), to, self.count);
            }
        }
    }
}

struct Pool {
    class: usize,
    at: usize,
    items: usize,
    bytes: usize,
    each: u64,
    held: usize,
}

impl Pool {
    const NONE: Self = Self {
        class: 0,
        at: 0,
        items: 0,
        bytes: 0,
        each: 0,
        held: 0,
    };

    #[inline(always)]
    fn has(&self, object: usize) -> bool {
        object.wrapping_sub(self.items) < self.bytes
    }

    #[cold]
    #[inline(never)]
    unsafe fn of(base: usize, object: usize) -> Self {
        unsafe {
            let class = usize::from(read::<u8>(object + 0x30));
            let at = read::<usize>(base + 0xabb_e7c0 + class * 8);
            let stride = read::<u32>(at + 8);
            Self {
                class,
                at,
                items: read(at),
                bytes: (stride as usize * read::<u32>(at + 12) as usize).min(u32::MAX as usize),
                each: u64::MAX / u64::from(stride) + 1,
                held: read(base + 0xab7_5fb0 + class * 16),
            }
        }
    }

    #[inline(always)]
    fn index(&self, object: usize) -> u32 {
        let from = u128::from(object.wrapping_sub(self.items) as u64);
        ((from * u128::from(self.each)) >> 64) as u32
    }

    #[inline(always)]
    unsafe fn holds(&self, index: u32) -> bool {
        let bit = index.wrapping_mul(4);
        unsafe { read::<u32>(self.held + (bit >> 5) as usize * 4) >> (bit & 31) & 8 != 0 }
    }
}

unsafe fn listed(object: usize) -> bool {
    unsafe {
        if read::<i8>(object + 0x31) < 0 || read::<u8>(object + 0x35) & 0x40 != 0 {
            return false;
        }
        if read::<u32>(object + 0xb4) & 0x3e == 0x18 {
            return true;
        }
        let wanted = read::<usize>(read::<usize>(object) + 0x50);
        std::mem::transmute::<usize, Wanted>(wanted)(object) != 0
    }
}

unsafe extern "win64" fn walk(owner: *mut u8, first: u32, end: u32) {
    unsafe {
        let owner = owner.addr();
        let mut expired = Changes::new();
        let mut idle = Changes::new();
        let mut early = Changes::new();
        if end > first {
            let base = base();
            let objects = read::<*const usize>(owner + 0x4d0);
            let objects =
                std::slice::from_raw_parts(objects.add(first as usize), (end - first) as usize);
            let types = read::<usize>(base + 0xabc_d210);
            let kind = read::<u32>(base + 0xab5_d128) as usize;
            let eager = read::<u8>(owner + 0x4a4) == 1;
            let kept = if eager { YOUNG } else { f32::MIN_POSITIVE };
            let mut pool = Pool::NONE;
            for (i, &object) in objects.iter().enumerate() {
                if let Some(&ahead) = objects.get(i + AHEAD) {
                    fetch(ahead + AGE);
                    if eager {
                        fetch(ahead + 0x31);
                        fetch(ahead + 0xb4);
                    }
                }
                if !pool.has(object) {
                    pool = Pool::of(base, object);
                }
                let index = pool.index(object);
                let held = pool.holds(index);
                let mut age = read::<f32>(object + AGE);
                if held && age >= kept || !listed(object) {
                    continue;
                }
                if !held {
                    let older = age - 1.0;
                    let next = if 0.0 > older { 0.0 } else { older };
                    if next.to_bits() != age.to_bits() {
                        ((object + AGE) as *mut f32).write_unaligned(next);
                    }
                    age = next;
                }
                if age >= YOUNG {
                    continue;
                }
                let (list, masked) = if 0.0 > age {
                    (&mut expired, false)
                } else if age == 0.0 {
                    (&mut idle, false)
                } else if eager {
                    (&mut early, true)
                } else {
                    continue;
                };
                if list.count == LIMIT {
                    break;
                }
                if masked && read::<u32>(owner + 0xe00) >> (read::<u8>(object + 0x96) & 15) & 1 == 0
                {
                    continue;
                }
                let slot = index & 0x1_ffff;
                let live = read::<u32>(read::<usize>(pool.at + 0x28) + slot as usize * 4);
                let first = read::<u32>(read::<usize>(types + kind * 8) + 8);
                let id = read::<u32>(read::<usize>(object + 0x20) + 0x5c);
                list.items[list.count].write(Change {
                    handle: slot | (pool.class as u32 & 31) << 17 | live << 5 & 0xffc0_0000,
                    id: global(first, id) & GLOBAL,
                    age,
                });
                list.count += 1;
            }
        }
        expired.publish(owner + 0x4d8);
        idle.publish(owner + 0x4e8);
        early.publish(owner + 0x4f8);
    }
}

#[unsafe(naked)]
unsafe extern "win64" fn decal() {
    core::arch::naked_asm!(
        "lea edx, [rdi + 16]",
        "cmp edx, dword ptr [r13 + 0xc]",
        "jae 2f",
        "mov rcx, qword ptr [r13 + 0x28]",
        "mov ecx, dword ptr [rcx + rdx*4]",
        "not ecx",
        "test ecx, dword ptr [r13 + 0x30]",
        "jne 2f",
        "mov ecx, dword ptr [r13 + 8]",
        "imul rcx, rdx",
        "add rcx, qword ptr [r13]",
        "prefetcht0 byte ptr [rcx]",
        "prefetcht0 byte ptr [rcx + 0x2c]",
        "2:",
        "mov ecx, dword ptr [r13 + 8]",
        "mov rax, qword ptr [r13]",
        "jmp qword ptr [rip + {resume}]",
        resume = sym RESUME,
    );
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let walked = [Code(
        0x227a320,
        0x227a6a3,
        "148f59fce7276875bee41f62a3ad463bb2d472e33e968ed4c87758a602901743",
    )];
    let decals = [Code(
        0x3e58780,
        0x3e58f90,
        "d150d2f2200f96febc8e74d4df9d6a375ea2e1cdfb541e5af7b74bece40fc7ab",
    )];
    let limits = unsafe {
        read::<f32>(base() + 0x5fc_6f48) == -1.0
            && read::<f32>(base() + 0x615_a2d0) == YOUNG
            && read::<[u8; 16]>(base() + 0x24d_e590) == WANTED
    };
    if limits && same("object ages", &walked) {
        over(
            "object ages",
            0x227_a320,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            &[],
            walk as *const () as usize,
            &ORIGINAL,
        );
    }
    if same("object ages", &decals) {
        RESUME.store(base() + 0x3e5_88c2, Ordering::Release);
        place(
            "object ages",
            &[Entry {
                name: "scene_decals",
                at: base() + 0x3e5_88ba,
                expected: &[0x41, 0x8b, 0x4d, 0x08, 0x49, 0x8b, 0x45, 0x00],
                with: decal as *const () as usize,
            }],
            &[],
        )?;
    }
    Ok(())
}
