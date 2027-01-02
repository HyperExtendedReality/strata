use super::image::{Code, base, call, fetch_owned, global, place, same, title};
use crate::patching::replace::ReplaceError;
use std::arch::x86_64::*;
use std::cell::{Cell, UnsafeCell};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU32, Ordering};

const ADD: usize = 0x50e_9100;
const OPEN: usize = 0x4e3_ad10;
const CLOSE: usize = 0x4e3_af50;
const ROOM: usize = 0x9f3_61f0;
const COUNT: usize = 0x9f3_61f4;
const ITEMS: usize = 0x9f3_6200;
const STRIDE: usize = 0x50;
const BATCH: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct Corona {
    place: [f32; 3],
    tint: u32,
    facing: [f32; 4],
    glow: f32,
    color: u32,
    size: f32,
    haze: f32,
    pull: f32,
    group: u32,
    marks: u32,
    owner: [u32; 2],
}

const _: () = assert!(size_of::<Corona>() == 0x44);

type Add = unsafe extern "win64" fn(
    *const f32,
    f32,
    u32,
    f32,
    f32,
    *const f32,
    f32,
    f32,
    f32,
    u16,
    f32,
    u32,
    u32,
    u64,
);
type Act = unsafe extern "win64" fn(usize);

thread_local! {
    static HELD: UnsafeCell<[MaybeUninit<Corona>; BATCH]> =
        const { UnsafeCell::new([MaybeUninit::uninit(); BATCH]) };
    static COUNTED: Cell<usize> = const { Cell::new(0) };
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

unsafe fn hold(corona: Corona) {
    let count = COUNTED.get();
    HELD.with(|held| unsafe { (*held.get())[count % BATCH].write(corona) });
    COUNTED.set(count + 1);
    if count + 1 == BATCH {
        unsafe { publish() };
    }
}

#[target_feature(enable = "avx,fma")]
unsafe fn corona(
    place: *const f32,
    glow: f32,
    color: u32,
    size: f32,
    haze: f32,
    facing: *const f32,
    spread: f32,
    inner: f32,
    outer: f32,
    kind: u16,
    pull: f32,
    group: u32,
    marks: u32,
    owner: u64,
) -> Corona {
    unsafe {
        let (most, least) = (global::<f32>(0x615_9ca8), global::<f32>(0x615_9ef4));
        let outside = inner < 0.0 || outer < 0.0 || most < inner || most < outer;
        let (mut glow, mut inner, mut outer) = (glow, inner, outer);
        if outside || !(glow > least) {
            glow = if glow > least { glow } else { least };
            let within = |angle: f32| match angle {
                angle if angle < 0.0 => 0.0,
                angle if most < angle => most,
                angle => angle,
            };
            (inner, outer) = (within(inner), within(outer));
        }
        let aim = _mm_loadu_ps(facing);
        let squares = _mm_blend_ps::<8>(_mm_mul_ps(aim, aim), _mm_setzero_ps());
        let length = _mm_hadd_ps(squares, squares);
        let length = _mm_hadd_ps(length, length);
        let rough = _mm_rsqrt_ps(length);
        let half = _mm_set1_ps(global(0x5fc_6f08));
        let error = _mm_mul_ps(_mm_mul_ps(rough, rough), length);
        let error = _mm_fmsub_ps(half, error, half);
        let scale = _mm_fmadd_ps(error, rough, rough);
        let mut unit = [0.0; 4];
        _mm_storeu_ps(unit.as_mut_ptr(), _mm_mul_ps(scale, aim));
        unit[3] = spread;
        let whole = |angle: f32| _mm_cvttss_si32(_mm_set_ss(angle)) as u32;
        Corona {
            place: place.cast::<[f32; 3]>().read_unaligned(),
            tint: whole(inner) << 24 | (whole(outer) & 0xff) << 16 | u32::from(kind),
            facing: unit,
            glow,
            color,
            size,
            haze,
            pull,
            group,
            marks,
            owner: [owner as u32, (owner >> 32) as u32],
        }
    }
}

unsafe extern "win64" fn add(
    place: *const f32,
    glow: f32,
    color: u32,
    size: f32,
    haze: f32,
    facing: *const f32,
    spread: f32,
    inner: f32,
    outer: f32,
    kind: u16,
    pull: f32,
    group: u32,
    marks: u32,
    owner: u64,
) {
    unsafe {
        if !ACTIVE.get() {
            return title::<Add>(ADD)(
                place, glow, color, size, haze, facing, spread, inner, outer, kind, pull, group,
                marks, owner,
            );
        }
        if glow == 0.0 || size <= 0.0 {
            return;
        }
        let corona = corona(
            place, glow, color, size, haze, facing, spread, inner, outer, kind, pull, group, marks,
            owner,
        );
        hold(corona);
    }
}

unsafe fn publish() {
    let held = COUNTED.replace(0);
    HELD.with(|list| unsafe {
        let held = (&*list.get())[..held].assume_init_ref();
        let count = &*((base() + COUNT) as *const AtomicU32);
        let room = (*((base() + ROOM) as *const AtomicU32)).load(Ordering::Relaxed);
        let mut first = count.load(Ordering::Relaxed);
        let taken = loop {
            let taken = room.wrapping_sub(first).min(held.len() as u32);
            if taken == 0 {
                return;
            }
            match count.compare_exchange_weak(
                first,
                first + taken,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break taken,
                Err(now) => first = now,
            }
        };
        let to = (base() + ITEMS) as *mut u8;
        let next = to.addr() + (first + taken) as usize * STRIDE;
        for line in (0..BATCH.min((room - first - taken) as usize) * STRIDE).step_by(64) {
            fetch_owned(next + line);
        }
        for (at, corona) in held[..taken as usize].iter().enumerate() {
            to.add((first as usize + at) * STRIDE)
                .cast::<Corona>()
                .write_unaligned(*corona);
        }
    })
}

unsafe extern "win64" fn open(slot: usize) {
    unsafe {
        COUNTED.set(0);
        ACTIVE.set(true);
        title::<Act>(OPEN)(slot);
    }
}

unsafe extern "win64" fn close(slot: usize) {
    unsafe {
        if ACTIVE.replace(false) {
            publish();
        }
        title::<Act>(CLOSE)(slot);
    }
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let code = [
        Code(
            0x50e_9100,
            0x50e_932a,
            "763ef15ac6f1672bfdf874caf85ccfa2388d5829f2ab8e3bb5f092f7e790d530",
        ),
        Code(
            0x25f_60c0,
            0x25f_6236,
            "fd4059d29ab98503c7a1fbe4301113bc2b62b68cb5c7abf3ea2b4658e9120a30",
        ),
    ];
    if !same("coronas", &code) || !is_x86_feature_detected!("fma") {
        return Ok(());
    }
    let calls = [
        call("coronas open", 0x25f_6168, OPEN, open as *const () as usize),
        call(
            "coronas close",
            0x25f_621d,
            CLOSE,
            close as *const () as usize,
        ),
        call("corona strip", 0x50e_8726, ADD, add as *const () as usize),
        call("corona", 0x35c_bd10, ADD, add as *const () as usize),
    ];
    place("coronas", &[], &calls)?;
    Ok(())
}
