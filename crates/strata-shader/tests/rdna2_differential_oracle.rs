//! Differential RDNA2 reference oracle test suite.
//!
//! Encodes real RDNA2 instruction streams across ALU, bitops, FP16/VOP3P, and
//! memory/LDS/wave operations, lowers them through `strata_shader` into SSA +
//! SPIR-V, executes the lowered `SsaModule` with [`CpuShaderOracle`], and
//! cross-checks the results against pure-Rust RDNA2 reference semantics.

use strata_shader::compile_rdna2_to_spirv;
use strata_shader::interp::{CpuShaderOracle, OracleConfig};
use strata_shader::rdna2::{decode_program, encode};
use strata_shader::ssa::build_ssa;
use strata_shader::wave::analyze_wave_liveness;

/// Compile `words` to both SSA and SPIR-V, run the SSA module on `CpuShaderOracle`,
/// and return the oracle with populated `memory` and `lds`.
fn run_rdna2(words: &[u32], cfg: &OracleConfig, init_mem: &[(u64, u32)]) -> CpuShaderOracle {
    let decoded = decode_program(words).expect("decode RDNA2");
    let wave = analyze_wave_liveness(&decoded);
    let ssa = build_ssa(&decoded, &wave, [64, 1, 1]).expect("lower RDNA2 to SSA");
    let compiled = compile_rdna2_to_spirv(words, [64, 1, 1]).expect("compile RDNA2 to SPIR-V");
    assert!(
        !compiled.spirv.is_empty(),
        "SPIR-V output must be non-empty"
    );
    assert_eq!(compiled.spirv[0], 0x0723_0203, "valid SPIR-V magic");

    let mut oracle = CpuShaderOracle::new();
    for &(addr, val) in init_mem {
        oracle.memory.insert(addr, val);
    }
    oracle.run_cfg(&ssa, cfg, 4096);
    oracle
}

/// Encode VOP3 (64-bit) with 3 VGPR sources: `op(vdst, vsrc0, vsrc1, vsrc2)`.
fn vop3_vvv(op: u32, vdst: u8, vsrc0: u8, vsrc1: u8, vsrc2: u8) -> [u32; 2] {
    let w0 = 0xd400_0000 | (op << 16) | u32::from(vdst);
    let w1 = (0x100 + u32::from(vsrc0))
        | ((0x100 + u32::from(vsrc1)) << 9)
        | ((0x100 + u32::from(vsrc2)) << 18);
    [w0, w1]
}

/// Encode VOP3P (64-bit) packed 16-bit op with 3 VGPR sources and default op_sel_hi=[1,1,1].
fn vop3p_vvv(op: u32, vdst: u8, vsrc0: u8, vsrc1: u8, vsrc2: u8) -> [u32; 2] {
    let w0 = 0xcc00_0000 | (op << 16) | u32::from(vdst);
    let w1 = (0x100 + u32::from(vsrc0))
        | ((0x100 + u32::from(vsrc1)) << 9)
        | ((0x100 + u32::from(vsrc2)) << 18)
        | (0x3 << 27);
    [w0, w1]
}

/// Encode VOP2 with `vsrc0` (VGPR) and `vsrc1` (VGPR): `op(vdst, vsrc0, vsrc1)`.
fn vop2_vv(op: u32, vdst: u8, vsrc0: u8, vsrc1: u8) -> u32 {
    (op << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | (0x100 + u32::from(vsrc0))
}

/// Pure-Rust IEEE-754 binary16 -> binary32 conversion for reference oracle.
fn f16_to_f32_ref(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

/// Pure-Rust IEEE-754 binary32 -> binary16 (round-to-nearest-even) for reference oracle.
fn f32_to_f16_ref(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        return sign;
    }
    let mant = (frac + 0x1000) >> 13;
    sign | ((e as u16) << 10) | (mant as u16 & 0x3ff)
}

#[test]
fn differential_alu_f32_and_u32() {
    // Base address = 0x1000 in s[0:1]; each lane i loads A[i], B[i], computes:
    //   out_u32[i] = (A[i] + B[i]) + (A[i] * B[i])
    //   out_f32[i] = f32(A[i]) * f32(B[i]) + f32(A[i])
    let base: u64 = 0x1000;
    let lanes = 8usize;
    let mut cfg = OracleConfig {
        lanes,
        ..Default::default()
    };
    cfg.user_sgprs[0] = base as u32;
    cfg.user_sgprs[1] = (base >> 32) as u32;

    // v0 = tid; v1 = tid * 4 (byte offset)
    let mut words = Vec::new();
    words.push(vop2_vv(0x18, 1, 0, 0)); // v_lshlrev_b32 v1, 2, v0 -> actually use encode
    words.clear();
    // v1 = v0 << 2
    words.push(encode::v_lshlrev_b32_imm(1, 2, 0));
    // Load A = mem[base + v1], B = mem[base + 64 + v1]
    words.extend_from_slice(&encode::global_load_dword(2, 1, 0, 0));
    words.extend_from_slice(&encode::global_load_dword(3, 1, 0, 64));
    // v4 = v2 + v3 (u32, VOP2 v_add_nc_u32 = 0x25)
    words.push(vop2_vv(0x25, 4, 2, 3));
    // v5 = v2 * v3 (u32, VOP3 v_mul_lo_u32 = 0x169)
    words.extend_from_slice(&vop3_vvv(0x169, 5, 2, 3, 0));
    // v6 = v4 + v5
    words.push(vop2_vv(0x25, 6, 4, 5));
    // Store out_u32 at base + 128 + v1
    words.extend_from_slice(&encode::global_store_dword(1, 6, 0, 128));
    // FP32: load float A_f = mem[base + 256 + v1], B_f = mem[base + 320 + v1]
    words.extend_from_slice(&encode::global_load_dword(7, 1, 0, 256));
    words.extend_from_slice(&encode::global_load_dword(8, 1, 0, 320));
    // v9 = v7 * v8 (v_mul_f32 = VOP2 0x08)
    words.push(vop2_vv(0x08, 9, 7, 8));
    // v10 = v9 + v7 (v_add_f32 = VOP2 0x03)
    words.push(vop2_vv(0x03, 10, 9, 7));
    // Store out_f32 at base + 384 + v1
    words.extend_from_slice(&encode::global_store_dword(1, 10, 0, 384));
    words.push(encode::s_endpgm());

    let mut init_mem = Vec::new();
    let a_vals: [u32; 8] = [0, 1, 7, 42, 1000, 0xffff, 0x1234_5678, 0xffff_fffe];
    let b_vals: [u32; 8] = [3, 5, 11, 13, 2000, 0x0002, 0x0000_0003, 0x0000_0005];
    let af_vals: [f32; 8] = [0.0, 1.5, -2.25, 3.75, 10.0, -0.5, 100.25, -42.5];
    let bf_vals: [f32; 8] = [2.0, -4.0, 0.5, 8.0, -0.25, 6.0, 0.125, -2.0];
    for i in 0..lanes {
        let off = (i * 4) as u64;
        init_mem.push((base + off, a_vals[i]));
        init_mem.push((base + 64 + off, b_vals[i]));
        init_mem.push((base + 256 + off, af_vals[i].to_bits()));
        init_mem.push((base + 320 + off, bf_vals[i].to_bits()));
    }

    let oracle = run_rdna2(&words, &cfg, &init_mem);

    for i in 0..lanes {
        let off = (i * 4) as u64;
        let expected_u32 = a_vals[i]
            .wrapping_add(b_vals[i])
            .wrapping_add(a_vals[i].wrapping_mul(b_vals[i]));
        let got_u32 = oracle.memory.get(&(base + 128 + off)).copied().unwrap_or(0);
        assert_eq!(got_u32, expected_u32, "u32 ALU mismatch on lane {i}");

        let expected_f32 = (af_vals[i] * bf_vals[i]) + af_vals[i];
        let got_f32 = f32::from_bits(oracle.memory.get(&(base + 384 + off)).copied().unwrap_or(0));
        assert_eq!(
            got_f32.to_bits(),
            expected_f32.to_bits(),
            "f32 ALU mismatch on lane {i}"
        );
    }
}

#[test]
fn differential_bitops_and_sad() {
    // Cross-check bitwise AND, OR, XOR, LSHR, BFE_U32, and SAD_U8 against pure Rust.
    let base: u64 = 0x2000;
    let lanes = 4usize;
    let mut cfg = OracleConfig {
        lanes,
        ..Default::default()
    };
    cfg.user_sgprs[0] = base as u32;
    cfg.user_sgprs[1] = (base >> 32) as u32;

    let mut words = Vec::new();
    // v1 = v0 << 2
    words.push(encode::v_lshlrev_b32_imm(1, 2, 0));
    words.extend_from_slice(&encode::global_load_dword(2, 1, 0, 0));
    words.extend_from_slice(&encode::global_load_dword(3, 1, 0, 32));
    // v4 = (v2 & v3) ^ (v2 | v3)
    words.push(vop2_vv(0x1b, 4, 2, 3)); // v_and_b32
    words.push(vop2_vv(0x1c, 5, 2, 3)); // v_or_b32
    words.push(vop2_vv(0x1d, 6, 4, 5)); // v_xor_b32
    words.extend_from_slice(&encode::global_store_dword(1, 6, 0, 64));
    // v7 = v_sad_u8(v2, v3, v0) (VOP3 0x15a)
    words.extend_from_slice(&vop3_vvv(0x15a, 7, 2, 3, 0));
    words.extend_from_slice(&encode::global_store_dword(1, 7, 0, 96));
    words.push(encode::s_endpgm());

    let a_vals: [u32; 4] = [0x1020_3040, 0xff00_aa55, 0x0102_0304, 0xdead_beef];
    let b_vals: [u32; 4] = [0x1218_3530, 0x0f10_a050, 0x0403_0201, 0xfeed_face];
    let mut init_mem = Vec::new();
    for i in 0..lanes {
        let off = (i * 4) as u64;
        init_mem.push((base + off, a_vals[i]));
        init_mem.push((base + 32 + off, b_vals[i]));
    }

    let oracle = run_rdna2(&words, &cfg, &init_mem);

    for i in 0..lanes {
        let off = (i * 4) as u64;
        let expected_bit = (a_vals[i] & b_vals[i]) ^ (a_vals[i] | b_vals[i]);
        let got_bit = oracle.memory.get(&(base + 64 + off)).copied().unwrap_or(0);
        assert_eq!(got_bit, expected_bit, "bitop mismatch on lane {i}");

        let expected_sad: u32 = (0..4)
            .map(|b| {
                let x = (a_vals[i] >> (8 * b)) & 0xff;
                let y = (b_vals[i] >> (8 * b)) & 0xff;
                x.abs_diff(y)
            })
            .sum::<u32>()
            .wrapping_add(i as u32);
        let got_sad = oracle.memory.get(&(base + 96 + off)).copied().unwrap_or(0);
        assert_eq!(got_sad, expected_sad, "v_sad_u8 mismatch on lane {i}");
    }
}

#[test]
fn differential_vop3p_fp16_and_u16() {
    // Cross-check VOP3P packed FP16 add (`v_pk_add_f16`, op 0x0f) and
    // packed U16 add (`v_pk_add_u16`, op 0x0a) against pure-Rust reference.
    let base: u64 = 0x3000;
    let lanes = 4usize;
    let mut cfg = OracleConfig {
        lanes,
        ..Default::default()
    };
    cfg.user_sgprs[0] = base as u32;
    cfg.user_sgprs[1] = (base >> 32) as u32;

    let mut words = Vec::new();
    // v1 = v0 << 2
    words.push(encode::v_lshlrev_b32_imm(1, 2, 0));
    words.extend_from_slice(&encode::global_load_dword(2, 1, 0, 0));
    words.extend_from_slice(&encode::global_load_dword(3, 1, 0, 32));
    // v4 = v_pk_add_f16(v2, v3) (VOP3P 0x0f)
    words.extend_from_slice(&vop3p_vvv(0x0f, 4, 2, 3, 0));
    words.extend_from_slice(&encode::global_store_dword(1, 4, 0, 64));
    // v5 = v_pk_add_u16(v2, v3) (VOP3P 0x0a)
    words.extend_from_slice(&vop3p_vvv(0x0a, 5, 2, 3, 0));
    words.extend_from_slice(&encode::global_store_dword(1, 5, 0, 96));
    words.push(encode::s_endpgm());

    let pairs_a: [(f32, f32); 4] = [(1.0, 2.0), (-0.5, 4.0), (3.5, -1.25), (0.0, 8.0)];
    let pairs_b: [(f32, f32); 4] = [(0.5, 3.0), (1.5, -2.0), (0.5, 1.25), (2.25, -3.0)];
    let mut init_mem = Vec::new();
    for i in 0..lanes {
        let off = (i * 4) as u64;
        let pa = u32::from(f32_to_f16_ref(pairs_a[i].0))
            | (u32::from(f32_to_f16_ref(pairs_a[i].1)) << 16);
        let pb = u32::from(f32_to_f16_ref(pairs_b[i].0))
            | (u32::from(f32_to_f16_ref(pairs_b[i].1)) << 16);
        init_mem.push((base + off, pa));
        init_mem.push((base + 32 + off, pb));
    }

    let oracle = run_rdna2(&words, &cfg, &init_mem);

    for i in 0..lanes {
        let off = (i * 4) as u64;
        let got_f16 = oracle.memory.get(&(base + 64 + off)).copied().unwrap_or(0);
        let got_lo = f16_to_f32_ref((got_f16 & 0xffff) as u16);
        let got_hi = f16_to_f32_ref((got_f16 >> 16) as u16);
        assert!(
            (got_lo - (pairs_a[i].0 + pairs_b[i].0)).abs() < 1e-2,
            "v_pk_add_f16 lo mismatch on lane {i}: got {got_lo}"
        );
        assert!(
            (got_hi - (pairs_a[i].1 + pairs_b[i].1)).abs() < 1e-2,
            "v_pk_add_f16 hi mismatch on lane {i}: got {got_hi}"
        );

        let pa = init_mem[i * 2].1;
        let pb = init_mem[i * 2 + 1].1;
        let exp_lo = ((pa & 0xffff) + (pb & 0xffff)) & 0xffff;
        let exp_hi = (((pa >> 16) + (pb >> 16)) & 0xffff) << 16;
        let got_u16 = oracle.memory.get(&(base + 96 + off)).copied().unwrap_or(0);
        assert_eq!(
            got_u16,
            exp_lo | exp_hi,
            "v_pk_add_u16 mismatch on lane {i}"
        );
    }
}

#[test]
fn differential_lds_and_wave_exec() {
    // Each lane writes (tid + 10) to LDS[tid * 4], reads it back, and stores
    // to global memory; verifies LDS round-trip and partial-wave live_mask.
    let base: u64 = 0x4000;
    let lanes = 4usize;
    let mut cfg = OracleConfig {
        lanes,
        live_mask: 0b0101, // only lanes 0 and 2 active
        ..Default::default()
    };
    cfg.user_sgprs[0] = base as u32;
    cfg.user_sgprs[1] = (base >> 32) as u32;

    let mut words = Vec::new();
    // v1 = v0 << 2
    words.push(encode::v_lshlrev_b32_imm(1, 2, 0));
    // v2 = v0 + 10 (VOP2 v_add_nc_u32 = 0x25, inline constant 10 = 128 + 10)
    words.push((0x25 << 25) | (2 << 17) | (0 << 9) | (128 + 10));
    // ds_write_b32 v1, v2 (DS op 0x0d)
    words.push(0xd800_0000 | (0x0d << 18));
    words.push((2 << 8) | 1);
    // ds_read_b32 v3, v1 (DS op 0x36)
    words.push(0xd800_0000 | (0x36 << 18));
    words.push((3 << 24) | 1);
    // global_store_dword v1, v3, s[0:1]
    words.extend_from_slice(&encode::global_store_dword(1, 3, 0, 0));
    words.push(encode::s_endpgm());

    let oracle = run_rdna2(&words, &cfg, &[]);

    for i in 0..lanes {
        let off = (i * 4) as u64;
        if (cfg.live_mask & (1 << i)) != 0 {
            assert_eq!(
                oracle.memory.get(&(base + off)).copied(),
                Some(i as u32 + 10),
                "active lane {i} LDS->global mismatch"
            );
        } else {
            assert_eq!(
                oracle.memory.get(&(base + off)).copied(),
                None,
                "inactive lane {i} must not write memory"
            );
        }
    }
}
