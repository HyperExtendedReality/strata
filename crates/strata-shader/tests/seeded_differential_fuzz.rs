//! Seeded differential shader execution tests.
//!
//! Deterministically generates synthetic RDNA2 compute programs from explicit
//! seeds, translates them to SSA + SPIR-V, executes the SSA on `CpuShaderOracle`,
//! and verifies bit-exact agreement with an independent pure-Rust reference
//! interpreter.

use strata_shader::compile_rdna2_to_spirv;
use strata_shader::interp::{CpuShaderOracle, OracleConfig};
use strata_shader::rdna2::{decode_program, encode};
use strata_shader::ssa::build_ssa;
use strata_shader::wave::analyze_wave_liveness;

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 16) as u32
    }
    fn range(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
}

/// Encode VOP2 with `vsrc0` (VGPR) and `vsrc1` (VGPR): `op(vdst, vsrc0, vsrc1)`.
fn vop2_vv(op: u32, vdst: u8, vsrc0: u8, vsrc1: u8) -> u32 {
    (op << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | (0x100 + u32::from(vsrc0))
}

#[test]
fn seeded_rdna2_alu_and_store_differential_suite() {
    const NUM_SEEDS: u64 = 48;
    const BASE_ADDR: u64 = 0x2000_0000;

    for seed in 1..=NUM_SEEDS {
        let mut rng = XorShift64::new(seed.wrapping_mul(0x517c_c1b7_2722_0a95));

        // 4 working VGPRs: v4..v7, initialized to random 32-bit literals.
        let mut ref_v = [0u32; 4];
        let mut words: Vec<u32> = Vec::new();
        for (i, slot) in ref_v.iter_mut().enumerate() {
            let imm = rng.next_u32();
            *slot = imm;
            words.extend_from_slice(&encode::v_mov_b32_literal(4 + i as u8, imm));
        }

        // Emit 8..20 random ALU ops (add_nc_u32, sub_nc_u32, and_b32, or_b32, xor_b32).
        let num_ops = 8 + rng.range(13);
        for _ in 0..num_ops {
            let dst = rng.range(4) as usize;
            let a = rng.range(4) as usize;
            let b = rng.range(4) as usize;
            let va = ref_v[a];
            let vb = ref_v[b];
            match rng.range(5) {
                0 => {
                    // v_add_nc_u32 (VOP2 op 0x25)
                    words.push(vop2_vv(0x25, 4 + dst as u8, 4 + a as u8, 4 + b as u8));
                    ref_v[dst] = va.wrapping_add(vb);
                }
                1 => {
                    // v_sub_nc_u32 (VOP2 op 0x26)
                    words.push(vop2_vv(0x26, 4 + dst as u8, 4 + a as u8, 4 + b as u8));
                    ref_v[dst] = va.wrapping_sub(vb);
                }
                2 => {
                    // v_and_b32 (VOP2 op 0x1b)
                    words.push(vop2_vv(0x1b, 4 + dst as u8, 4 + a as u8, 4 + b as u8));
                    ref_v[dst] = va & vb;
                }
                3 => {
                    // v_or_b32 (VOP2 op 0x1c)
                    words.push(vop2_vv(0x1c, 4 + dst as u8, 4 + a as u8, 4 + b as u8));
                    ref_v[dst] = va | vb;
                }
                _ => {
                    // v_xor_b32 (VOP2 op 0x1d)
                    words.push(vop2_vv(0x1d, 4 + dst as u8, 4 + a as u8, 4 + b as u8));
                    ref_v[dst] = va ^ vb;
                }
            }
        }

        // Store v4..v7 to [s[0:1] + 0..16] via global_store_dword.
        words.extend_from_slice(&encode::v_mov_b32_literal(10, 0));
        for i in 0..4u8 {
            words.extend_from_slice(&encode::global_store_dword(10, 4 + i, 0, u16::from(i) * 4));
        }
        words.push(encode::s_endpgm());

        let decoded = decode_program(&words)
            .unwrap_or_else(|e| panic!("seed {seed}: decode failed: {e}"));
        let wave = analyze_wave_liveness(&decoded);
        let ssa = build_ssa(&decoded, &wave, [64, 1, 1])
            .unwrap_or_else(|e| panic!("seed {seed}: SSA lowering failed: {e}"));
        let compiled = compile_rdna2_to_spirv(&words, [64, 1, 1])
            .unwrap_or_else(|e| panic!("seed {seed}: SPIR-V compile failed: {e}"));
        assert_eq!(compiled.spirv[0], 0x0723_0203, "seed {seed}: invalid SPIR-V magic");
        strata_shader::spirv_check::check(&compiled.spirv)
            .unwrap_or_else(|e| panic!("seed {seed}: structural SPIR-V validation failed:
{e}"));

        let mut cfg = OracleConfig::default();
        cfg.user_sgprs[0] = BASE_ADDR as u32;
        cfg.user_sgprs[1] = (BASE_ADDR >> 32) as u32;
        let mut oracle = CpuShaderOracle::new();
        oracle.run_cfg(&ssa, &cfg, 4096);

        for (i, &expected) in ref_v.iter().enumerate() {
            let addr = BASE_ADDR + (i as u64) * 4;
            let actual = oracle.memory.get(&addr).copied().unwrap_or(0);
            assert_eq!(
                actual, expected,
                "seed {seed}: register v{} mismatch at {addr:#x}: got {actual:#x}, expected {expected:#x}",
                4 + i
            );
        }
    }
}
