use crate::jobs::image::{base, call, called, place, unchanged};
use crate::patching::replace::{ReplaceError, check_all};
use std::arch::asm;
use std::arch::x86_64::*;
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

type Tracks = [u16; 6];
type Rest = unsafe extern "win64" fn(*const u8, *mut Bone, i32);
type Read = unsafe extern "win64" fn(*mut u8, *mut u8, usize, usize);
type Settle = unsafe extern "win64" fn(*mut u8);

struct Functions {
    rest: Rest,
    skipped: Rest,
    read: Read,
    settle: Settle,
}

thread_local! {
    static WANTED: Cell<*mut u8> = const { Cell::new(std::ptr::null_mut()) };
    static SETTLED: Cell<*mut u8> = const { Cell::new(std::ptr::null_mut()) };
}

static TITLE: OnceLock<Functions> = OnceLock::new();

/// Watches the first 8 bytes at a title function's entry point so rewritten call sites
/// detect entry detours (`E9`, `FF 25`, or chained detours) and delegate to the hooked entry.
/// Mid-function patches at offset 8 or later are not detected.
#[repr(C)]
struct Guard {
    entry: AtomicUsize,
    head: AtomicU64,
    rva: usize,
}

const _: () = {
    assert!(std::mem::offset_of!(Guard, entry) == 0);
    assert!(std::mem::offset_of!(Guard, head) == 8);
};

impl Guard {
    const fn new(rva: usize) -> Self {
        Self {
            entry: AtomicUsize::new(0),
            head: AtomicU64::new(0),
            rva,
        }
    }

    unsafe fn arm(&self, entry: usize) {
        assert!(entry != 0 && entry.is_multiple_of(8));
        // SAFETY: `entry` is an 8-byte-aligned readable address in mapped code; a Relaxed
        // 8-byte atomic load is sound on read-only x86_64 code pages.
        let head = unsafe { (*(entry as *const AtomicU64)).load(Ordering::Relaxed) };
        self.head.store(head, Ordering::Relaxed);
        self.entry.store(entry, Ordering::Release);
    }

    #[inline(always)]
    unsafe fn hooked(&self) -> bool {
        let entry = self.entry.load(Ordering::Acquire);
        if entry == 0 {
            return false;
        }
        // SAFETY: `entry` was armed with an 8-byte-aligned readable code address.
        let live = unsafe { (*(entry as *const AtomicU64)).load(Ordering::Relaxed) };
        live != self.head.load(Ordering::Relaxed)
    }
}

static POSE_GUARD: Guard = Guard::new(0x4da_5740);
static SETTLE_GUARD: Guard = Guard::new(0x4da_4db0);
static READ_GUARD: Guard = Guard::new(0x4da_5670);

/// Checks whether the first 8 bytes at `$guard.entry` still match `$guard.head`.
/// If modified (e.g. a mod detoured or patched the title entry), tail-jumps straight to
/// `$guard.entry` without touching the stack, return address, argument registers, or
/// callee-saved registers. Otherwise tail-jumps to `$native`.
/// `install()` arms `$guard` before `place()` rewrites any call site, so `$guard.entry`
/// is always non-null before the thunk can be reached.
macro_rules! bypass_thunk {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? => $guard:ident, $native:ident) => {
        #[unsafe(naked)]
        unsafe extern "win64" fn $name($($arg: $ty),*) $(-> $ret)? {
            core::arch::naked_asm!(
                "mov rax, qword ptr [rip + {guard}]",
                "mov r10, qword ptr [rax]",
                "cmp r10, qword ptr [rip + {guard} + 8]",
                "jne 2f",
                "jmp {native}",
                "2:",
                "jmp rax",
                guard = sym $guard,
                native = sym $native,
            );
        }
    };
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Bone {
    rotation: __m128,
    position: __m128,
    scale: __m128,
}

const AHEAD: usize = 12;
const REST: usize = 0x50;
const REST_CALL: usize = 0x4da_582a;

#[inline(always)]
unsafe fn get<T: Copy>(at: *const u8, offset: usize) -> T {
    unsafe { at.add(offset).cast::<T>().read() }
}

#[inline(always)]
fn fetch(at: *const u8) {
    unsafe { _mm_prefetch::<_MM_HINT_T0>(at.cast()) }
}

#[inline(always)]
unsafe fn track(data: *const u8, offset: u16) -> *const u8 {
    unsafe { data.add(usize::from(offset & 0x7fff) * 4) }
}

#[inline(always)]
unsafe fn fetch_bone(data: *const u8, tracks: *const Tracks, rest: *const u8) {
    unsafe {
        let offsets = &*tracks;
        fetch(track(data, offsets[0]));
        fetch(track(data, offsets[1]));
        fetch(track(data, offsets[2]));
        fetch(rest);
        fetch(rest.add(0x2f));
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn local(data: *const u8, tracks: *const Tracks, rest: *const u8) -> Bone {
    unsafe {
        let pick = |offset: u16, at: usize| {
            let value = _mm_load_si128(track(data, offset).cast());
            let missing = _mm_cmpeq_epi32(value, _mm_set1_epi32(-1));
            _mm_blendv_ps(
                _mm_castsi128_ps(value),
                _mm_loadu_ps(rest.add(at).cast()),
                _mm_castsi128_ps(missing),
            )
        };
        let offsets = &*tracks;
        Bone {
            rotation: pick(offsets[1], 0),
            position: pick(offsets[0], 0x10),
            scale: pick(offsets[2], 0x20),
        }
    }
}

#[inline(always)]
unsafe fn compose(above: *const Bone, own: &Bone) -> Bone {
    unsafe {
        let (rotation, position, scale);
        asm!(
            "vshufps xmm7, xmm4, xmm4, 0xc9",
            "vmulps xmm3, xmm5, xmm2",
            "vmulps xmm5, xmm1, xmm5",
            "vshufps xmm4, xmm4, xmm4, 0xd2",
            "vshufps xmm8, xmm5, xmm5, 0xd2",
            "vshufps xmm9, xmm5, xmm5, 0xc9",
            "vaddps xmm5, xmm5, xmmword ptr [{above} + 0x10]",
            "vmulps xmm8, xmm8, xmm7",
            "vfnmadd231ps xmm8, xmm4, xmm9",
            "vaddps xmm8, xmm8, xmm8",
            "vshufps xmm9, xmm8, xmm8, 0xd2",
            "vshufps xmm10, xmm8, xmm8, 0xc9",
            "vmulps xmm7, xmm9, xmm7",
            "vbroadcastss xmm9, dword ptr [{above} + 4]",
            "vfnmadd231ps xmm7, xmm4, xmm10",
            "vbroadcastss xmm4, dword ptr [{above} + 12]",
            "vbroadcastss xmm10, dword ptr [{above} + 8]",
            "vfmadd231ps xmm5, xmm4, xmm8",
            "vbroadcastss xmm8, dword ptr [{above}]",
            "vmulps xmm4, xmm0, xmm4",
            "vaddps xmm5, xmm5, xmm7",
            "vxorps xmm7, xmm0, xmm6",
            "vblendps xmm11, xmm7, xmm0, 0xa",
            "vshufps xmm11, xmm11, xmm11, 0x1b",
            "vfmadd213ps xmm11, xmm8, xmm4",
            "vshufpd xmm4, xmm0, xmm7, 0x1",
            "vblendps xmm7, xmm7, xmm0, 0x9",
            "vshufps xmm7, xmm7, xmm7, 0xb1",
            "vfmadd213ps xmm4, xmm9, xmm11",
            "vfmadd213ps xmm7, xmm10, xmm4",
            above = in(reg) above,
            in("xmm0") own.rotation,
            in("xmm1") own.position,
            in("xmm2") own.scale,
            out("xmm3") scale,
            inout("xmm4") (*above).rotation => _,
            inout("xmm5") (*above).scale => position,
            in("xmm6") _mm_set1_ps(-0.0),
            out("xmm7") rotation,
            out("xmm8") _,
            out("xmm9") _,
            out("xmm10") _,
            out("xmm11") _,
            options(nostack, readonly, preserves_flags),
        );
        Bone {
            rotation,
            position,
            scale,
        }
    }
}

#[inline(always)]
unsafe fn compose_past(above: *const Bone, skipped: &Bone, own: &Bone) -> Bone {
    unsafe {
        let (rotation, position, scale);
        asm!(
            "vshufps xmm13, xmm6, xmm6, 0xff",
            "vbroadcastss xmm12, xmm6",
            "vshufps xmm11, xmm6, xmm6, 0x55",
            "vmulps xmm5, xmm5, xmm3",
            "vshufps xmm9, xmm6, xmm6, 0xaa",
            "vmulps xmm2, xmm3, xmm2",
            "vaddps xmm4, xmm4, xmm5",
            "vmovaps xmm3, xmmword ptr [{above}]",
            "vxorps xmm7, xmm0, xmm1",
            "vblendps xmm8, xmm7, xmm0, 0x9",
            "vshufpd xmm10, xmm0, xmm7, 0x1",
            "vblendps xmm7, xmm7, xmm0, 0xa",
            "vmulps xmm0, xmm13, xmm0",
            "vshufps xmm7, xmm7, xmm7, 0x1b",
            "vshufps xmm8, xmm8, xmm8, 0xb1",
            "vfmadd231ps xmm0, xmm7, xmm12",
            "vshufps xmm7, xmm6, xmm6, 0xd2",
            "vshufps xmm6, xmm6, xmm6, 0xc9",
            "vfmadd231ps xmm0, xmm10, xmm11",
            "vfmadd231ps xmm0, xmm8, xmm9",
            "vshufps xmm9, xmm5, xmm5, 0xd2",
            "vshufps xmm8, xmm5, xmm5, 0xc9",
            "vmovaps xmm5, xmmword ptr [{above} + 0x20]",
            "vmulps xmm9, xmm9, xmm6",
            "vfnmadd231ps xmm9, xmm7, xmm8",
            "vxorps xmm1, xmm0, xmm1",
            "vmulps xmm2, xmm2, xmm5",
            "vaddps xmm8, xmm9, xmm9",
            "vshufps xmm10, xmm8, xmm8, 0xd2",
            "vshufps xmm9, xmm8, xmm8, 0xc9",
            "vfmadd231ps xmm4, xmm8, xmm13",
            "vmulps xmm6, xmm10, xmm6",
            "vfnmadd231ps xmm6, xmm7, xmm9",
            "vbroadcastss xmm9, dword ptr [{above}]",
            "vaddps xmm4, xmm4, xmm6",
            "vmulps xmm4, xmm5, xmm4",
            "vshufps xmm5, xmm3, xmm3, 0xc9",
            "vshufps xmm3, xmm3, xmm3, 0xd2",
            "vshufps xmm6, xmm4, xmm4, 0xd2",
            "vshufps xmm7, xmm4, xmm4, 0xc9",
            "vaddps xmm4, xmm4, xmmword ptr [{above} + 0x10]",
            "vmulps xmm6, xmm5, xmm6",
            "vfnmadd231ps xmm6, xmm3, xmm7",
            "vaddps xmm6, xmm6, xmm6",
            "vshufps xmm7, xmm6, xmm6, 0xd2",
            "vshufps xmm8, xmm6, xmm6, 0xc9",
            "vmulps xmm5, xmm7, xmm5",
            "vbroadcastss xmm7, dword ptr [{above} + 8]",
            "vfnmadd231ps xmm5, xmm3, xmm8",
            "vbroadcastss xmm3, dword ptr [{above} + 12]",
            "vblendps xmm8, xmm1, xmm0, 0xa",
            "vshufps xmm8, xmm8, xmm8, 0x1b",
            "vfmadd231ps xmm4, xmm3, xmm6",
            "vmulps xmm3, xmm3, xmm0",
            "vbroadcastss xmm6, dword ptr [{above} + 4]",
            "vfmadd213ps xmm8, xmm9, xmm3",
            "vshufpd xmm3, xmm0, xmm1, 0x1",
            "vblendps xmm0, xmm1, xmm0, 0x9",
            "vshufps xmm0, xmm0, xmm0, 0xb1",
            "vaddps xmm4, xmm4, xmm5",
            "vfmadd213ps xmm3, xmm6, xmm8",
            "vfmadd213ps xmm0, xmm7, xmm3",
            above = in(reg) above,
            inout("xmm0") own.rotation => rotation,
            inout("xmm1") _mm_set1_ps(-0.0) => _,
            inout("xmm2") own.scale => scale,
            inout("xmm3") skipped.scale => _,
            inout("xmm4") skipped.position => position,
            inout("xmm5") own.position => _,
            inout("xmm6") skipped.rotation => _,
            out("xmm7") _,
            out("xmm8") _,
            out("xmm9") _,
            out("xmm10") _,
            out("xmm11") _,
            out("xmm12") _,
            out("xmm13") _,
            options(nostack, readonly, preserves_flags),
        );
        Bone {
            rotation,
            position,
            scale,
        }
    }
}

#[derive(Clone, Copy)]
struct Skeleton {
    at: *mut u8,
    locals: *mut Bone,
    root: *mut Bone,
    world: *mut Bone,
    links: *const i16,
    above: *const i16,
    shared: isize,
    first: *const i16,
    rest: *const i16,
}

impl Skeleton {
    #[inline(always)]
    unsafe fn at(at: *mut u8) -> Self {
        unsafe {
            let slots = get::<i32>(at, 0x1d8) as isize;
            let locals = get::<*mut Bone>(at, 0);
            let root = locals.offset(slots);
            let world = root.add(1);
            let links = world.offset(slots).cast::<i16>();
            Self {
                at,
                locals,
                root,
                world,
                links,
                above: links.add(get::<u32>(at, 0x1d4) as usize),
                shared: get::<i32>(at, 0x1d0) as isize,
                first: get(get::<*const u8>(at, 0x18), 0x40),
                rest: get(at, 0x198),
            }
        }
    }

    #[inline(always)]
    unsafe fn link(&self, bone: isize) -> isize {
        unsafe { self.links.offset(bone).read() as isize }
    }

    #[inline(always)]
    unsafe fn above(&self, bone: isize) -> isize {
        unsafe { self.above.offset(bone).read() as isize }
    }

    #[inline(always)]
    unsafe fn parent(&self, bone: isize) -> isize {
        unsafe {
            if bone < self.shared {
                self.first.offset(bone).read() as isize
            } else {
                self.rest.offset(bone - self.shared).read() as isize
            }
        }
    }
}

impl Skeleton {
    unsafe fn regular(&self) -> bool {
        unsafe {
            let bones = get::<i32>(self.at, 0x1d4) as isize;
            let parts = get::<u32>(self.at, 0x14) as usize;
            let held: isize = (0..parts)
                .map(|part| get::<u16>(get(self.at, 0x18 + part * 8), 0x6c) as isize)
                .sum();
            let mut written = 0;
            let mut odd = held != bones;
            for bone in 0..bones {
                let link = self.link(bone);
                if link == -1 {
                    continue;
                }
                odd |= link != written;
                written += 1;
                let next = self.above(bone);
                odd |= next >= bone || next < -1 || (next != -1 && self.link(next) == -1);
            }
            !odd
        }
    }
}

struct Settling {
    skipped: Bone,
    from: (isize, isize),
}

struct Posing {
    rest: Bone,
    of: isize,
}

const NONE: isize = isize::MIN;

impl Settling {
    #[inline(always)]
    unsafe fn world(&mut self, skeleton: &Skeleton, bone: isize, own: &Bone) -> Bone {
        unsafe {
            let next = skeleton.above(bone);
            let mut above = skeleton.root;
            if next != -1 {
                above = skeleton.world.offset(skeleton.link(next));
                let parent = skeleton.parent(bone);
                if parent != next {
                    if self.from != (parent, next) {
                        let skipped = TITLE.get().unwrap().skipped;
                        skipped(skeleton.at, &mut self.skipped, bone as i32);
                        self.from = (parent, next);
                    }
                    return compose_past(above, &self.skipped, own);
                }
            }
            compose(above, own)
        }
    }
}

impl Posing {
    #[inline(always)]
    unsafe fn world(
        &mut self,
        skeleton: &Skeleton,
        bone: isize,
        written: isize,
        own: &Bone,
    ) -> Bone {
        unsafe {
            let parent = skeleton.parent(bone);
            if parent == -1 {
                return compose(skeleton.root, own);
            }
            let slot = skeleton.link(parent);
            if slot != -1 {
                return compose(skeleton.world.offset(slot), own);
            }
            if self.of != parent {
                (TITLE.get().unwrap().rest)(skeleton.at, &mut self.rest, parent as i32);
                let next = skeleton.above(parent);
                let settled = next == -1 || skeleton.link(next) < written;
                self.of = if settled { parent } else { NONE };
            }
            compose(&self.rest, own)
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn walk(
    skeleton: &Skeleton,
    data: *const u8,
    tracks: *const Tracks,
    mut world: impl FnMut(isize, isize, &Bone) -> Bone,
) {
    unsafe {
        let parts = get::<u32>(skeleton.at, 0x14) as usize;
        let mut bone = 0isize;
        let mut written = 0isize;
        for part in 0..parts {
            let part = get::<*const u8>(skeleton.at, 0x18 + part * 8);
            let count = usize::from(get::<u16>(part, 0x6c));
            if count == 0 {
                continue;
            }
            let rest = get::<*const u8>(part, 0x28);
            let tracks = tracks.offset(bone);
            for early in 0..count.min(AHEAD) {
                if skeleton.link(bone + early as isize) != -1 {
                    fetch_bone(data, tracks.add(early), rest.add(early * REST));
                }
            }
            for index in 0..count {
                let later = index + AHEAD;
                if later < count && skeleton.link(bone + AHEAD as isize) != -1 {
                    fetch_bone(data, tracks.add(later), rest.add(later * REST));
                }
                if skeleton.link(bone) != -1 {
                    let own = local(data, tracks.add(index), rest.add(index * REST));
                    let place = world(bone, written, &own);
                    skeleton.world.offset(written).write(place);
                    skeleton.locals.offset(written).write(own);
                    written += 1;
                }
                bone += 1;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn posed(at: *mut u8, data: *const u8, tracks: *const Tracks) {
    unsafe {
        let skeleton = Skeleton::at(at);
        let mut posing = Posing {
            rest: std::mem::zeroed(),
            of: NONE,
        };
        walk(&skeleton, data, tracks, |bone, written, own| {
            posing.world(&skeleton, bone, written, own)
        });
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn settled(at: *mut u8, data: *const u8, tracks: *const Tracks) -> bool {
    unsafe {
        let skeleton = Skeleton::at(at);
        if !skeleton.regular() {
            return false;
        }
        let mut settling = Settling {
            skipped: std::mem::zeroed(),
            from: (NONE, NONE),
        };
        walk(&skeleton, data, tracks, |bone, _, own| {
            settling.world(&skeleton, bone, own)
        });
        true
    }
}

#[inline(always)]
unsafe fn run_pose(
    settle_guard: &Guard,
    skeleton: *mut u8,
    try_settle: impl FnOnce() -> bool,
    run_posed: impl FnOnce(),
) {
    let wanted = WANTED.replace(std::ptr::null_mut());
    if wanted == skeleton && unsafe { !settle_guard.hooked() } && try_settle() {
        SETTLED.set(skeleton);
        return;
    }
    run_posed();
}

#[inline(always)]
unsafe fn run_read(read_guard: &Guard, skeleton: *mut u8, call_read: impl FnOnce()) {
    SETTLED.set(std::ptr::null_mut());
    if unsafe { read_guard.hooked() } {
        call_read();
        return;
    }
    WANTED.set(skeleton);
    call_read();
    WANTED.set(std::ptr::null_mut());
}

#[inline(always)]
fn run_settle(skeleton: *mut u8, call_settle: impl FnOnce()) {
    if SETTLED.replace(std::ptr::null_mut()) != skeleton {
        call_settle();
    }
}

unsafe extern "win64" fn pose_native(skeleton: *mut u8, data: *const u8, tracks: *const Tracks) {
    unsafe {
        run_pose(
            &SETTLE_GUARD,
            skeleton,
            || settled(skeleton, data, tracks),
            || posed(skeleton, data, tracks),
        );
    }
}

bypass_thunk!(pose(skeleton: *mut u8, data: *const u8, tracks: *const Tracks) => POSE_GUARD, pose_native);

unsafe extern "win64" fn read(tree: *mut u8, skeleton: *mut u8, given: usize, more: usize) {
    unsafe {
        let title_read = TITLE.get().unwrap().read;
        run_read(&READ_GUARD, skeleton, || {
            title_read(tree, skeleton, given, more)
        });
    }
}

unsafe extern "win64" fn settle_native(skeleton: *mut u8) {
    unsafe {
        let title_settle = TITLE.get().unwrap().settle;
        run_settle(skeleton, || title_settle(skeleton));
    }
}

bypass_thunk!(settle(skeleton: *mut u8) => SETTLE_GUARD, settle_native);

pub(super) fn install() -> Result<(), ReplaceError> {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        return Ok(());
    }
    let same = [
        (
            0x4da4d50,
            0x4da50af,
            "6592a22eb3f80753f49a9a5135dc5819c170ae1d871b5c09058b4160a54794b6",
        ),
        (
            0x4da50b0,
            0x4da54e1,
            "51685a51719b1fbf6b01857f3eb621a3c2fb5787336941bab3cd9250dcb47cd0",
        ),
        (
            READ_GUARD.rva,
            0x4da5735,
            "6d4603294515c9fd4156ec87748b82dff7c9a5b70d1080e434997acff1df4adc",
        ),
        (
            POSE_GUARD.rva,
            REST_CALL,
            "0177a91144021c500ca3a20b1b092d6b1c56ae3531f61fc1eadda6aad52879d6",
        ),
        (
            REST_CALL + 5,
            0x4da5a4e,
            "9ca7f8650db41d1196d5259b319893c505af94f2b5e5294470038bd45f1c4391",
        ),
        (
            0x4da5a50,
            0x4da5adf,
            "d00ef722b4e39a1f3d624555dc8f21243ba6e8123a1cb045dc6d1ac36d786b91",
        ),
    ];
    let differs = same
        .iter()
        .find(|&&(start, end, expected)| !unchanged(start, end, expected));
    let rest = called(REST_CALL);
    let (None, Some(rest)) = (differs, rest) else {
        let at = differs.map_or(REST_CALL, |&(start, ..)| start);
        crate::log::warn!(
            at = format_args!("{at:#x}"),
            "body: keeping the title's poses, instructions differ"
        );
        return Ok(());
    };
    let functions = unsafe {
        Functions {
            rest: std::mem::transmute::<usize, Rest>(rest),
            skipped: std::mem::transmute::<usize, Rest>(base() + 0x4da_50b0),
            read: std::mem::transmute::<usize, Read>(base() + READ_GUARD.rva),
            settle: std::mem::transmute::<usize, Settle>(base() + SETTLE_GUARD.rva),
        }
    };
    if TITLE.set(functions).is_err() {
        return Ok(());
    }
    for guard in [&POSE_GUARD, &SETTLE_GUARD, &READ_GUARD] {
        unsafe { guard.arm(base() + guard.rva) };
    }
    let mut groups = Vec::from(
        [0x32_9761usize, 0x2bb_4564, 0x48a_b436, 0x4da_56c3]
            .map(|at| vec![call("pose", at, POSE_GUARD.rva, pose as *const () as usize)]),
    );
    for at in [
        0x14d_2c57usize,
        0x14d_2cb1,
        0x18e_c59e,
        0x35b_6a19,
        0x482_a8fe,
        0x483_07f9,
        0x4da_4d92,
        0x53d_d630,
    ] {
        groups.push(vec![
            call("pose_read", at, READ_GUARD.rva, read as *const () as usize),
            call(
                "pose_settle",
                at + 8,
                SETTLE_GUARD.rva,
                settle as *const () as usize,
            ),
        ]);
    }
    groups.retain(|calls| match unsafe { check_all(&[], calls) } {
        Ok(()) => true,
        Err(error) => {
            crate::log::warn!(%error, "body: keeping the title's pose here");
            false
        }
    });
    place("pose", &[], &groups.concat())?;
    Ok(())
}

#[cfg(test)]
mod tests;
