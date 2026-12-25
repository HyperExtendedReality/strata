//! Runs MUBUF accesses on the real GPU: the V#-format forms
//! (`buffer_*_format_*`) and the range checks of the forms beside the plain
//! dword ones. Skipped (with a note) when no Vulkan device exists.

use strata_gpu::runner::ComputeRunner;
use strata_shader::compile_rdna2_to_spirv;
use strata_shader::rdna2::encode::*;

/// `DST_SEL` x, y, z, w.
const XYZW: u32 = 4 | 5 << 3 | 6 << 6 | 7 << 9;

/// MUBUF `op` indexed by v0 with `v[vdata..]`, V# in `s[4:7]`.
fn mubuf(op: u32, vdata: u32) -> [u32; 2] {
    [
        0xE000_0000 | (op << 18) | (1 << 13),
        (vdata << 8) | (1 << 16) | (128 << 24),
    ]
}

/// Runs `body` for 64 threads (v0 the thread, v2 `16 * v0`, `s[0:1]` the
/// output, `s[4:7]` the V# of `data`) and returns `(output, data)`.
fn run(
    runner: &ComputeRunner,
    body: &[u32],
    stride: u32,
    records: u32,
    word3: u32,
    fill: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let mut prog = vec![v_lshlrev_b32_imm(2, 4, 0)];
    prog.extend_from_slice(body);
    prog.push(s_endpgm());
    let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("compile");
    let mut out = runner.alloc_bda_buffer(64 * 16).unwrap();
    let mut data = runner.alloc_bda_buffer(64 * 16).unwrap();
    unsafe {
        out.as_mut_slice::<u32>(256).fill(0xDEAD_BEEF);
        data.as_mut_slice::<u32>(256).copy_from_slice(fill);
    }
    let mut push = [0u8; 128];
    push[0..8].copy_from_slice(&out.bda.to_le_bytes());
    let vsharp = [
        data.bda as u32,
        (data.bda >> 32) as u32 | stride << 16,
        records,
        word3,
    ];
    for (i, w) in vsharp.iter().enumerate() {
        push[16 + 4 * i..20 + 4 * i].copy_from_slice(&w.to_le_bytes());
    }
    runner
        .dispatch_spirv(&compiled.spirv, &push, [1, 1, 1])
        .expect("dispatch");
    let got = unsafe {
        (
            out.as_slice::<u32>(256).to_vec(),
            data.as_slice::<u32>(256).to_vec(),
        )
    };
    runner.free_bda_buffer(out);
    runner.free_bda_buffer(data);
    got
}

/// Stores `v[4..8]` to the thread's 16 bytes of the output.
fn keep() -> Vec<u32> {
    (0..4u8)
        .flat_map(|k| global_store_dword(2, 4 + k, 0, 4 * u16::from(k)))
        .collect()
}

/// The data buffer as bytes.
fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn format_loads_decode_the_vsharps_format() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let fill: Vec<u32> = (0..256u32)
        .map(|i| i.wrapping_mul(0x9E37_79B9) ^ 0x1234_5678)
        .collect();
    let b = bytes(&fill);
    let load = |count: u32, stride: u32, records: u32, fmt: u32, sel: u32| {
        let mut body = mubuf(count - 1, 4).to_vec();
        body.extend(keep());
        run(&runner, &body, stride, records, sel | fmt << 12, &fill).0
    };
    let u16_at = |at: usize| u32::from(u16::from_le_bytes([b[at], b[at + 1]]));

    // R16_UINT, x only: not the raw dword, and y / z / w untouched.
    let got = load(1, 2, 64, 11, XYZW);
    for t in 0..64 {
        assert_eq!(got[4 * t], u16_at(2 * t), "r16 uint, thread {t}");
    }
    // R16_SINT.
    let got = load(1, 2, 64, 12, XYZW);
    for t in 0..64 {
        assert_eq!(got[4 * t], u16_at(2 * t) as u16 as i16 as u32);
    }
    // R8G8B8A8_UNORM with DST_SEL z y x w.
    let got = load(4, 4, 64, 56, 6 | 5 << 3 | 4 << 6 | 7 << 9);
    for t in 0..64 {
        for (k, c) in [2usize, 1, 0, 3].into_iter().enumerate() {
            let want = f32::from(b[4 * t + c]) / 255.0;
            let got = f32::from_bits(got[4 * t + k]);
            assert!((got - want).abs() < 1e-6, "rgba8 {t} {k}: {got} {want}");
        }
    }
    // R8_SNORM: missing channels are 0, 0, 1.0.
    let got = load(4, 1, 64, 2, XYZW);
    for t in 0..64 {
        let want = (f32::from(b[t] as i8) / 127.0).max(-1.0);
        assert!((f32::from_bits(got[4 * t]) - want).abs() < 1e-6);
        assert_eq!(&got[4 * t + 1..4 * t + 4], &[0, 0, 1.0f32.to_bits()]);
    }
    // R16G16B16A16_UINT.
    let got = load(4, 8, 64, 69, XYZW);
    for t in 0..64 {
        for k in 0..4 {
            assert_eq!(got[4 * t + k], u16_at(8 * t + 2 * k), "rgba16u {t} {k}");
        }
    }
    // R32G32B32A32_UINT.
    let got = load(4, 16, 64, 75, XYZW);
    assert_eq!(got, fill);
    // Past the records every channel is 0.
    let got = load(4, 2, 8, 11, XYZW);
    assert_eq!(&got[4 * 8..4 * 9], &[0; 4]);
}

#[test]
fn format_stores_write_the_vsharps_element_only() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let fill = vec![0xAAAA_AAAAu32; 256];
    // v4 = v0 + 0x100 (and past 16 bits, which the element drops), v5 =
    // v4 + 1, v6 = v4 + 2, v7 = v4 + 3.
    let store = |count: u32, stride: u32, records: u32, fmt: u32, sel: u32| {
        let mut body = vec![v_mov_b32_sgpr(3, 255), 0x0007_0100];
        body.push(v_add_nc_u32(4, 3, 0));
        for k in 1..4u8 {
            body.push(v_mov_b32_sgpr(3, 128 + k));
            body.push(v_add_nc_u32(4 + k, 3, 4));
        }
        body.extend(mubuf(3 + count, 4));
        run(&runner, &body, stride, records, sel | fmt << 12, &fill).1
    };
    // R16_UINT: 2 bytes each, the neighbours kept.
    let got = bytes(&store(1, 2, 40, 11, XYZW));
    for t in 0..64 {
        let want = if t < 40 { 0x100 + t as u16 } else { 0xAAAA };
        let at = u16::from_le_bytes([got[2 * t], got[2 * t + 1]]);
        assert_eq!(at, want, "r16 store, thread {t}");
    }
    assert!(got[128..].iter().all(|&x| x == 0xAA));
    // R8_UINT.
    let got = bytes(&store(1, 1, 64, 5, XYZW));
    for t in 0..64 {
        assert_eq!(got[t], t as u8, "r8 store, thread {t}");
    }
    assert!(got[64..].iter().all(|&x| x == 0xAA));
    // R32_UINT.
    let got = store(1, 4, 64, 20, XYZW);
    for t in 0..64u32 {
        assert_eq!(got[t as usize], 0x0007_0100 + t);
    }
    assert!(got[64..].iter().all(|&x| x == 0xAAAA_AAAA));
    // R16G16B16A16_UINT with DST_SEL z y x w.
    let got = bytes(&store(4, 8, 64, 69, 6 | 5 << 3 | 4 << 6 | 7 << 9));
    for t in 0..64 {
        for (k, want) in [2u16, 1, 0, 3].into_iter().enumerate() {
            let at = 8 * t + 2 * k;
            assert_eq!(
                u16::from_le_bytes([got[at], got[at + 1]]),
                0x100 + t as u16 + want
            );
        }
    }
}

#[test]
fn sub_dword_and_two_dword_stores_stay_in_range() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let fill = vec![0xAAAA_AAAAu32; 256];
    let value = [v_mov_b32_sgpr(3, 129), v_add_nc_u32(4, 3, 0)];
    // buffer_store_byte with 10 records.
    let mut body = value.to_vec();
    body.extend(mubuf(0x18, 4));
    let got = bytes(&run(&runner, &body, 1, 10, XYZW, &fill).1);
    for t in 0..64 {
        let want = if t < 10 { t as u8 + 1 } else { 0xAA };
        assert_eq!(got[t], want, "store_byte, thread {t}");
    }
    // buffer_store_dwordx2 with 10 records of 8 bytes.
    let mut body = value.to_vec();
    body.push(v_add_nc_u32(5, 3, 4));
    body.extend(mubuf(0x1d, 4));
    let got = run(&runner, &body, 8, 10, XYZW, &fill).1;
    for t in 0..64u32 {
        let want = if t < 10 {
            [t + 1, t + 2]
        } else {
            [0xAAAA_AAAA; 2]
        };
        assert_eq!(got[2 * t as usize..][..2], want, "store_dwordx2, {t}");
    }
    // buffer_load_dwordx2 past the records reads 0.
    let mut body = mubuf(0x0d, 4).to_vec();
    body.extend(keep());
    let got = run(&runner, &body, 8, 10, XYZW, &fill).0;
    assert_eq!(&got[4 * 9..][..2], &[0xAAAA_AAAA; 2]);
    assert_eq!(&got[4 * 10..][..2], &[0; 2]);
}

#[test]
fn d16_format_forms_and_the_other_checked_accesses() {
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let fill = vec![0xAAAA_AAAAu32; 256];
    let value = [v_mov_b32_sgpr(3, 129), v_add_nc_u32(4, 3, 0)];
    // buffer_store_format_d16_x and _d16_hi_x on R16_UINT.
    for (op, shifted) in [(0x84, 0), (0x27, 16)] {
        let mut body = value.to_vec();
        if shifted != 0 {
            body.push(v_lshlrev_b32_imm(4, shifted, 4));
        }
        body.extend(mubuf(op, 4));
        let got = bytes(&run(&runner, &body, 2, 10, XYZW | 11 << 12, &fill).1);
        for t in 0..64 {
            let want = if t < 10 { t as u16 + 1 } else { 0xAAAA };
            let at = u16::from_le_bytes([got[2 * t], got[2 * t + 1]]);
            assert_eq!(at, want, "op {op:#x}, thread {t}");
        }
    }
    // Their loads: one half of the register, the other kept.
    for (op, high) in [(0x80, false), (0x26, true)] {
        let mut body = vec![v_mov_b32_sgpr(4, 135)];
        body.extend(mubuf(op, 4));
        body.extend(global_store_dword(2, 4, 0, 0));
        let got = run(&runner, &body, 2, 10, XYZW | 11 << 12, &fill).0;
        let want = if high { 0xAAAA_0007 } else { 0x0000_AAAA };
        assert_eq!(got[0], want, "op {op:#x}");
    }
    // buffer_load_ubyte and buffer_atomic_inc past the records.
    let mut body = mubuf(0x08, 4).to_vec();
    body.extend(global_store_dword(2, 4, 0, 0));
    let got = run(&runner, &body, 1, 10, XYZW, &fill).0;
    assert_eq!((got[4 * 9], got[4 * 10]), (0xAA, 0));
    let mut body = value.to_vec();
    body.extend(mubuf(0x3c, 4));
    let got = run(&runner, &body, 4, 10, XYZW, &fill).1;
    for t in 0..64 {
        let want = if t < 10 { 0 } else { 0xAAAA_AAAA };
        assert_eq!(got[t], want, "atomic_inc, thread {t}");
    }
}

/// Descriptors as `CreateUnorderedAccessView` writes them reach every element:
/// a typed view's stride is its format's size, and a strided view is checked
/// by index (run G245: the light clusters and tile lists kept one entry).
#[test]
fn view_descriptors_reach_every_element() {
    use strata_hle::d3d12_types::buffer_descriptor;
    let Ok(runner) = ComputeRunner::new() else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let fill = vec![0xAAAA_AAAAu32; 256];
    let value = [v_mov_b32_sgpr(3, 129), v_add_nc_u32(4, 3, 0)];
    let word3 = |stride, format| buffer_descriptor(0x1000, stride, 64, format)[3];
    // Typed R32_UINT, `buffer_store_format_x`.
    let mut body = value.to_vec();
    body.extend(mubuf(4, 4));
    let got = run(&runner, &body, 4, 64, word3(4, 20), &fill).1;
    for t in 0..64 {
        assert_eq!(got[t], t as u32 + 1, "typed store, thread {t}");
    }
    // Structured, 16 bytes, `buffer_store_dword`.
    let mut body = value.to_vec();
    body.extend(mubuf(0x1C, 4));
    let got = run(&runner, &body, 16, 64, word3(16, 0), &fill).1;
    for t in 0..64 {
        assert_eq!(got[4 * t], t as u32 + 1, "structured store, thread {t}");
    }
}
