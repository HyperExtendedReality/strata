use super::TITLE;
use crate::patching::replace::Call;
use std::arch::x86_64::*;
use std::cell::Cell;

#[target_feature(enable = "avx,fma")]
unsafe fn position(first: &[u32; 15], second: &[u32; 16], basis: &[u32; 12]) -> [u32; 4] {
    unsafe {
        let read = |data: &[u32], i: usize| _mm_loadu_ps(data.as_ptr().add(i).cast());
        let x = read(first, 0);
        let y = read(first, 4);
        let z = read(first, 8);
        let xz = _mm_unpacklo_ps(x, z);
        let y0 = _mm_unpacklo_ps(y, _mm_setzero_ps());
        let row0 = _mm_unpacklo_ps(xz, y0);
        let row1 = _mm_unpackhi_ps(xz, y0);
        let row2 = _mm_unpacklo_ps(_mm_unpackhi_ps(x, z), _mm_unpackhi_ps(y, _mm_setzero_ps()));
        let t = _mm_mul_ps(row0, _mm_set1_ps(f32::from_bits(first[12])));
        let t = _mm_fmadd_ps(_mm_set1_ps(f32::from_bits(first[13])), row1, t);
        let t = _mm_fnmsub_ps(_mm_set1_ps(f32::from_bits(first[14])), row2, t);
        let point = _mm_fmadd_ps(_mm_permute_ps::<0>(t), read(second, 0), read(second, 12));
        let point = _mm_fmadd_ps(read(second, 4), _mm_permute_ps::<0x55>(t), point);
        let point = _mm_fmadd_ps(read(second, 8), _mm_permute_ps::<0xaa>(t), point);
        let point = _mm_mul_ps(read(basis, 8), point);
        let rotation = read(basis, 0);
        let rot_yzx = _mm_permute_ps::<0xc9>(rotation);
        let rot_zxy = _mm_permute_ps::<0xd2>(rotation);
        let cross = |v| {
            _mm_fnmadd_ps(
                rot_zxy,
                _mm_permute_ps::<0xc9>(v),
                _mm_mul_ps(rot_yzx, _mm_permute_ps::<0xd2>(v)),
            )
        };
        let axis = cross(point);
        let axis = _mm_add_ps(axis, axis);
        let origin = _mm_add_ps(point, read(basis, 4));
        let sum = _mm_fmadd_ps(_mm_permute_ps::<0xff>(rotation), axis, origin);
        std::mem::transmute::<__m128, [u32; 4]>(_mm_add_ps(sum, cross(axis)))
    }
}

const TRANSFORM: usize = 0x4da_5ae0;
const SLOTS: usize = 128;
const RETRY: u8 = 4;
const BYPASS: u8 = 16;
type Output = [u32; 12];
type Transform = unsafe extern "win64" fn(*const u8, *mut Output, i32);

#[derive(Clone, Copy)]
struct Cached {
    mode: u32,
    first: [u32; 15],
    second: [u32; 16],
    basis: Output,
    result: Output,
}

thread_local! {
    static CACHE: [Cell<Cached>; SLOTS] = const { [const { Cell::new(Cached {
        mode: u32::MAX, first: [0; 15], second: [0; 16], basis: [0; 12], result: [0; 12],
    }) }; SLOTS] };
    static MISSES: [Cell<u8>; SLOTS] = const { [const { Cell::new(0) }; SLOTS] };
    static DISABLED: Cell<bool> = const { Cell::new(false) };
}

#[inline(always)]
fn mode() -> u32 {
    let mut value = 0u32;
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut value, options(nostack, preserves_flags))
    };
    value
}

unsafe extern "win64" fn transform(context: *const u8, out: *mut Output, index: i32) {
    unsafe {
        let original =
            std::mem::transmute::<usize, Transform>(TITLE.get().unwrap().base + TRANSFORM);
        let slot = ((context.addr() >> 6) ^ index as usize) & (SLOTS - 1);
        let misses = MISSES.with(|state| state[slot].get());
        if misses > RETRY {
            MISSES.with(|state| state[slot].set(misses - 1));
            crate::host::total!("simulation bypassed transforms", 1);
            return original(context, out, index);
        }
        let base = context.cast::<*const u8>().read();
        let count = context.add(0x1d8).cast::<i32>().read();
        let offset = context.add(0x1d4).cast::<u32>().read();
        let links = base.offset(96 * count as isize + 48).cast::<i16>();
        let next = links.add(offset as usize).offset(index as isize).read() as i32;
        if next == -1 || DISABLED.get() {
            crate::host::total!("simulation bypassed transforms", 1);
            return original(context, out, index);
        }
        let split = context.add(0x1d0).cast::<i32>().read();
        let matrix = |id: i32| {
            if id < split {
                let pool = context.add(0x18).cast::<*const u8>().read();
                pool.add(0x30)
                    .cast::<*const u8>()
                    .read()
                    .offset(id as isize * 64)
            } else {
                context
                    .add(0x1a0)
                    .cast::<*const u8>()
                    .read()
                    .offset((id - split) as isize * 64)
            }
        };
        let first = matrix(index).cast::<[u32; 15]>();
        let second = matrix(next).cast::<[u32; 16]>();
        let parent = links.offset(next as isize).read() as isize;
        let basis = base
            .offset(48 * (count as isize + parent + 1))
            .cast::<Output>();
        CACHE.with(|cache| {
            let entry = &cache[slot];
            let old = &*entry.as_ptr();
            if old.first[..12] == (&*first)[..12]
                && old.second[..12] == (&*second)[..12]
                && old.basis[..4] == (&*basis)[..4]
                && old.basis[8..] == (&*basis)[8..]
                && old.mode & 0x1f80 == 0x1f80
                && old.mode == mode()
            {
                MISSES.with(|state| state[slot].set(0));
                let mut result = old.result;
                let moved = old.first[12..] != (&*first)[12..]
                    || old.second[12..] != (&*second)[12..]
                    || old.basis[4..8] != (&*basis)[4..8];
                if moved {
                    let xyz = position(&*first, &*second, &*basis);
                    if xyz.iter().any(|&n| !f32::from_bits(n).is_finite()) {
                        crate::host::total!("simulation bypassed transforms", 1);
                        return original(context, out, index);
                    }
                    result[4..8].copy_from_slice(&xyz);
                    crate::host::total!("simulation translated transforms", 1);
                } else {
                    crate::host::total!("simulation reused transforms", 1);
                }
                out.write(result);
                return;
            }
            MISSES.with(|state| {
                state[slot].set(if misses + 1 >= RETRY {
                    RETRY + BYPASS
                } else {
                    misses + 1
                })
            });
            let inputs = (*first, *second, *basis);
            original(context, out, index);
            entry.set(Cached {
                mode: mode(),
                first: inputs.0,
                second: inputs.1,
                basis: inputs.2,
                result: out.read(),
            });
            crate::host::total!("simulation computed transforms", 1);
        });
    }
}

pub(super) fn calls(base: usize, out: &mut Vec<Call<'static>>) {
    for at in [
        0x34773, 0x4da582a, 0x4e336e5, 0x4e33a84, 0x4e33ab3, 0x4e33ceb, 0x4e34c41, 0x4ec0bc4,
        0x5026492, 0x50e8983, 0x50e899b, 0x50e8ede,
    ] {
        let [a, b, c, d] = (TRANSFORM as i32 - at as i32 - 5).to_le_bytes();
        out.push(Call {
            name: "simulation_transforms",
            at: base + at,
            expected: [0xe8, a, b, c, d],
            with: transform as *const () as usize,
        });
    }
}
