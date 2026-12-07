//! Floating-point `MODE` changes: constant entry-prefix changes become SPIR-V
//! entry-point float controls; dynamic, mid-shader, branch-reachable and
//! SPIR-V-unrepresentable changes fail closed with an explicit error.

use strata_shader::rdna2::encode;
use strata_shader::ssa::LowerError;
use strata_shader::{CompileError, compile_rdna2_to_spirv};

const HW_REG_MODE: u32 = 1;
const OP_EXECUTION_MODE: u32 = 16;
const EXEC_MODE_ROUNDING_RTE: u32 = 4462;
const EXEC_MODE_ROUNDING_RTZ: u32 = 4463;
const EXEC_MODE_DENORM_PRESERVE: u32 = 4459;

fn hwreg(offset: u32, size: u32) -> u32 {
    HW_REG_MODE | (offset << 6) | ((size - 1) << 11)
}

/// `s_setreg_imm32_b32 hwreg(HW_REG_MODE, offset, size), value`.
fn s_setreg_imm32(offset: u32, size: u32, value: u32) -> [u32; 2] {
    [(0b1011 << 28) | (0x15 << 23) | hwreg(offset, size), value]
}

/// `s_setreg_b32 hwreg(HW_REG_MODE, offset, size), s[sgpr]`.
fn s_setreg_sgpr(offset: u32, size: u32, sgpr: u8) -> u32 {
    (0b1011 << 28) | (0x13 << 23) | (u32::from(sgpr) << 16) | hwreg(offset, size)
}

/// `s_round_mode imm` / `s_denorm_mode imm`.
fn s_round_mode(imm: u32) -> u32 {
    (0b1011_1111_1 << 23) | (0x24 << 16) | (imm & 0xf)
}
fn s_denorm_mode(imm: u32) -> u32 {
    (0b1011_1111_1 << 23) | (0x25 << 16) | (imm & 0xf)
}

/// A float add whose result is stored, so the shader has FP work to affect.
fn fp_body() -> Vec<u32> {
    let mut w = Vec::new();
    w.extend_from_slice(&encode::v_mov_b32_literal(1, 1.0f32.to_bits()));
    w.extend_from_slice(&encode::v_mov_b32_literal(2, 3.0e-8f32.to_bits()));
    w.push(encode::v_add_f32(3, 1, 2));
    w.extend_from_slice(&encode::v_mov_b32_literal(10, 0));
    w.extend_from_slice(&encode::global_store_dword(10, 3, 0, 0));
    w
}

fn execution_modes(spirv: &[u32]) -> Vec<(u32, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < spirv.len() {
        let len = (spirv[i] >> 16) as usize;
        if len == 0 {
            break;
        }
        if spirv[i] & 0xffff == OP_EXECUTION_MODE {
            out.push((spirv[i + 2], spirv[i + 3..i + len].to_vec()));
        }
        i += len;
    }
    out
}

/// Runs `spirv-val` when installed (required when `STRATA_REQUIRE_SPIRV_VAL` is set).
fn validate(spirv: &[u32], name: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if std::env::var_os("STRATA_REQUIRE_SPIRV_VAL").is_none() => {
            eprintln!("SKIPPED spirv-val for {name}: {e}");
            return;
        }
        Err(e) => panic!("cannot start spirv-val for {name}: {e}"),
    };
    let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val rejected {name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn assert_rejected(words: &[u32], what: &str) {
    match compile_rdna2_to_spirv(words, [64, 1, 1]) {
        Err(CompileError::Lower(LowerError::Unsupported { desc, .. })) => {
            assert!(
                desc.contains("mode") || desc.contains("MODE"),
                "{what}: {desc}"
            );
        }
        Err(e) => panic!("{what}: unexpected error {e}"),
        Ok(_) => panic!("{what}: a changing MODE write must not compile silently"),
    }
}

#[test]
fn entry_prefix_round_toward_zero_becomes_an_execution_mode() {
    let mut words = Vec::new();
    words.extend_from_slice(&s_setreg_imm32(0, 2, 3)); // f32 round toward zero
    words.extend(fp_body());
    words.push(encode::s_endpgm());
    let shader = compile_rdna2_to_spirv(&words, [64, 1, 1]).expect("prefix RTZ compiles");
    validate(&shader.spirv, "prefix_rtz");
    let modes = execution_modes(&shader.spirv);
    assert!(
        modes
            .iter()
            .any(|(m, args)| *m == EXEC_MODE_ROUNDING_RTZ && args == &[32]),
        "missing RoundingModeRTZ 32: {modes:?}"
    );
}

#[test]
fn entry_prefix_mode_instructions_and_scalar_moves_are_accepted() {
    // s_round_mode / s_denorm_mode after a scalar move, all before FP work:
    // f32 RTE (unchanged) with f32 denormals preserved.
    let mut words = vec![encode::s_movk_i32(4, 0)];
    words.push(s_round_mode(0));
    words.push(s_denorm_mode(0xf));
    words.extend(fp_body());
    words.push(encode::s_endpgm());
    let shader = compile_rdna2_to_spirv(&words, [64, 1, 1]).expect("prefix denorm compiles");
    validate(&shader.spirv, "prefix_denorm");
    let modes = execution_modes(&shader.spirv);
    assert!(
        modes
            .iter()
            .any(|(m, args)| *m == EXEC_MODE_DENORM_PRESERVE && args == &[32]),
        "missing DenormPreserve 32: {modes:?}"
    );
    assert!(
        modes
            .iter()
            .any(|(m, args)| *m == EXEC_MODE_ROUNDING_RTE && args == &[32]),
        "missing RoundingModeRTE 32: {modes:?}"
    );
}

#[test]
fn writes_that_leave_the_mode_unchanged_are_accepted_anywhere() {
    let mut words = fp_body();
    words.extend_from_slice(&s_setreg_imm32(0, 2, 0)); // RTE: already the mode
    words.push(encode::s_endpgm());
    compile_rdna2_to_spirv(&words, [64, 1, 1]).expect("no-op MODE write compiles");
}

#[test]
fn mid_shader_mode_change_is_rejected() {
    let mut words = fp_body();
    words.extend_from_slice(&s_setreg_imm32(0, 2, 3));
    words.extend(fp_body());
    words.push(encode::s_endpgm());
    assert_rejected(&words, "change after FP work");
}

#[test]
fn dynamic_mode_write_is_rejected() {
    // s[0] is a user SGPR: its value is unknown at compile time.
    let mut words = vec![s_setreg_sgpr(0, 2, 0)];
    words.extend(fp_body());
    words.push(encode::s_endpgm());
    assert_rejected(&words, "dynamic MODE write");
}

#[test]
fn unrepresentable_modes_are_rejected() {
    for (offset, size, value, what) in [
        (0, 2, 1, "f32 round toward +inf"),
        (0, 2, 2, "f32 round toward -inf"),
        (4, 2, 1, "f32 flush inputs only"),
        (8, 1, 0, "DX10 clamp off"),
        (9, 1, 0, "IEEE mode off"),
    ] {
        let mut words = Vec::new();
        words.extend_from_slice(&s_setreg_imm32(offset, size, value));
        words.extend(fp_body());
        words.push(encode::s_endpgm());
        assert_rejected(&words, what);
    }
}

#[test]
fn mode_change_at_a_branch_target_is_rejected() {
    // A loop back to pc 0 would re-execute the write after FP work, so the
    // entry prefix ends before any branch target.
    let mut words = Vec::new();
    words.extend_from_slice(&s_setreg_imm32(0, 2, 3)); // pc 0..1
    words.push(encode::s_movk_i32(4, 1)); // pc 2
    words.push(encode::s_cmp_eq_u32(4, 4)); // pc 3
    words.push(encode::s_cbranch_scc0(-5)); // pc 4 -> pc 0
    words.extend(fp_body());
    words.push(encode::s_endpgm());
    assert_rejected(&words, "change at a loop header");
}
