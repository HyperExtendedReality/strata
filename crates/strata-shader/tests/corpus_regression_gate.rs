//! Fixed-corpus shader translation regression gate.
//!
//! Covers legally shareable synthetic RDNA2 and DXIL cases across straight-line
//! compute, divergent branches, structured loops, mid-loop breaks, nested loops,
//! irreducible CFGs, LDS/barriers, and explicit error rejection for invalid inputs.

use std::io::Write;
use std::process::{Command, Stdio};
use strata_shader::compile_rdna2_to_spirv;
use strata_shader::dxil;
use strata_shader::rdna2::encode;

const SPIRV_MAGIC: u32 = 0x0723_0203;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedOutcome {
    CompileOk,
    CompileErr,
}

struct CorpusCase {
    name: &'static str,
    words: Vec<u32>,
    workgroup: [u32; 3],
    expected: ExpectedOutcome,
}

// Length-prefix every field so names, order, workgroups, inputs and expected
// outcomes all contribute to the pinned corpus identity.
fn corpus_digest(corpus: &[CorpusCase]) -> u64 {
    fn add(h: &mut u64, bytes: &[u8]) {
        for b in (bytes.len() as u64)
            .to_le_bytes()
            .into_iter()
            .chain(bytes.iter().copied())
        {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    let mut h = 0xcbf2_9ce4_8422_2325;
    for case in corpus {
        add(&mut h, case.name.as_bytes());
        add(
            &mut h,
            &[match case.expected {
                ExpectedOutcome::CompileOk => 0,
                ExpectedOutcome::CompileErr => 1,
            }],
        );
        for value in case.workgroup {
            add(&mut h, &value.to_le_bytes());
        }
        for word in &case.words {
            add(&mut h, &word.to_le_bytes());
        }
    }
    h
}

fn validate_spirv(words: &[u32], name: &str) {
    let mut child = match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e)
            if e.kind() == std::io::ErrorKind::NotFound
                && std::env::var_os("STRATA_REQUIRE_SPIRV_VAL").is_none() =>
        {
            eprintln!("SKIPPED spirv-val for {name}: {e}");
            return;
        }
        Err(e) => panic!("cannot start spirv-val for {name}: {e}"),
    };
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&bytes)
        .expect("write SPIR-V to validator");
    let output = child.wait_with_output().expect("wait for SPIR-V validator");
    assert!(
        output.status.success(),
        "spirv-val rejected {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// `s_add_u32 sdst, ssrc0, ssrc1` (SOP2 op 0x00).
fn s_add_u32(dst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10 << 30) | ((dst as u32) << 16) | ((ssrc1 as u32) << 8) | (ssrc0 as u32)
}

/// `s_sub_u32 sdst, ssrc0, ssrc1` (SOP2 op 0x01).
fn s_sub_u32(dst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10 << 30) | (1 << 23) | ((dst as u32) << 16) | ((ssrc1 as u32) << 8) | (ssrc0 as u32)
}

fn build_corpus() -> Vec<CorpusCase> {
    let mut straight_line = Vec::new();
    straight_line.extend_from_slice(&encode::v_mov_b32_literal(0, 7));
    straight_line.push(encode::v_add_nc_u32_imm(1, 5, 0));
    straight_line.push(encode::s_endpgm());

    let mut divergent_if_else = Vec::new();
    divergent_if_else.extend_from_slice(&encode::v_mov_b32_literal(0, 1));
    divergent_if_else.push(encode::v_cmp_eq_u32_imm(0, 1));
    divergent_if_else.push(encode::s_cbranch_vccnz(3)); // skip 2-dword v_mov + 1-dword s_branch
    divergent_if_else.extend_from_slice(&encode::v_mov_b32_literal(1, 10));
    divergent_if_else.push(encode::s_branch(2)); // skip 2-dword v_mov
    divergent_if_else.extend_from_slice(&encode::v_mov_b32_literal(1, 20));
    divergent_if_else.push(encode::s_endpgm());

    let mut do_while = Vec::new();
    do_while.push(encode::s_movk_i32(4, 4));
    do_while.push(encode::s_movk_i32(6, 1));
    do_while.push(encode::s_movk_i32(7, 0));
    do_while.extend_from_slice(&encode::v_mov_b32_literal(0, 0));
    // header (pc=5):
    do_while.push(encode::v_add_nc_u32_imm(0, 1, 0));
    do_while.push(s_sub_u32(4, 4, 6));
    do_while.push(encode::s_cmp_eq_u32(4, 7));
    do_while.push(encode::s_cbranch_scc0(-4)); // back to pc=5
    do_while.push(encode::s_endpgm());

    let mut mid_loop_break = Vec::new();
    mid_loop_break.push(encode::s_movk_i32(4, 5));
    mid_loop_break.push(encode::s_movk_i32(5, 3));
    mid_loop_break.push(encode::s_movk_i32(6, 1));
    mid_loop_break.push(encode::s_movk_i32(7, 0));
    mid_loop_break.extend_from_slice(&encode::v_mov_b32_literal(0, 0));
    // header (pc=6):
    mid_loop_break.push(encode::v_add_nc_u32_imm(0, 1, 0));
    mid_loop_break.push(encode::s_cmp_eq_u32(4, 5));
    mid_loop_break.push(encode::s_cbranch_scc1(3)); // mid-loop break -> pc=12 (s_endpgm)
    mid_loop_break.push(s_sub_u32(4, 4, 6));
    mid_loop_break.push(encode::s_cmp_eq_u32(4, 7));
    mid_loop_break.push(encode::s_cbranch_scc0(-6)); // back to pc=6
    mid_loop_break.push(encode::s_endpgm());

    let mut nested_do_while = Vec::new();
    nested_do_while.push(encode::s_movk_i32(4, 2));
    nested_do_while.push(encode::s_movk_i32(6, 1));
    nested_do_while.push(encode::s_movk_i32(7, 0));
    nested_do_while.extend_from_slice(&encode::v_mov_b32_literal(0, 0));
    // outer header (pc=5):
    nested_do_while.push(encode::s_movk_i32(5, 3));
    // inner header (pc=6):
    nested_do_while.push(encode::v_add_nc_u32_imm(0, 1, 0));
    nested_do_while.push(s_sub_u32(5, 5, 6));
    nested_do_while.push(encode::s_cmp_eq_u32(5, 7));
    nested_do_while.push(encode::s_cbranch_scc0(-4)); // inner back -> pc=6
    nested_do_while.push(s_sub_u32(4, 4, 6));
    nested_do_while.push(encode::s_cmp_eq_u32(4, 7));
    nested_do_while.push(encode::s_cbranch_scc0(-8)); // outer back -> pc=5
    nested_do_while.push(encode::s_endpgm());

    let mut irreducible_cfg = Vec::new();
    irreducible_cfg.push(encode::s_movk_i32(4, 1));
    irreducible_cfg.push(encode::s_movk_i32(5, 3));
    irreducible_cfg.push(encode::s_movk_i32(6, 1));
    irreducible_cfg.push(encode::s_movk_i32(7, 0));
    irreducible_cfg.push(encode::s_cmp_eq_u32(4, 7));
    irreducible_cfg.push(encode::s_cbranch_scc1(3)); // jump into middle of loop (pc=9)
    // loop header A (pc=6):
    irreducible_cfg.extend_from_slice(&encode::v_mov_b32_literal(0, 1));
    irreducible_cfg.push(s_add_u32(4, 4, 6));
    // loop entry B (pc=9):
    irreducible_cfg.push(encode::v_add_nc_u32_imm(0, 2, 0));
    irreducible_cfg.push(encode::s_cmp_eq_u32(4, 5));
    irreducible_cfg.push(encode::s_cbranch_scc0(-6)); // back to pc=6
    irreducible_cfg.push(encode::s_endpgm());

    let mut lds_barrier = Vec::new();
    lds_barrier.extend_from_slice(&encode::v_mov_b32_literal(0, 42));
    lds_barrier.push(encode::s_barrier());
    lds_barrier.push(encode::v_add_nc_u32_imm(1, 1, 0));
    lds_barrier.push(encode::s_endpgm());

    vec![
        CorpusCase {
            name: "compute_straight_line_alu",
            words: straight_line,
            workgroup: [64, 1, 1],
            expected: ExpectedOutcome::CompileOk,
        },
        CorpusCase {
            name: "compute_divergent_if_else",
            words: divergent_if_else,
            workgroup: [64, 1, 1],
            expected: ExpectedOutcome::CompileOk,
        },
        CorpusCase {
            name: "compute_uniform_do_while",
            words: do_while,
            workgroup: [64, 1, 1],
            expected: ExpectedOutcome::CompileOk,
        },
        CorpusCase {
            name: "compute_mid_loop_break",
            words: mid_loop_break,
            workgroup: [64, 1, 1],
            expected: ExpectedOutcome::CompileOk,
        },
        CorpusCase {
            name: "compute_nested_do_while",
            words: nested_do_while,
            workgroup: [64, 1, 1],
            expected: ExpectedOutcome::CompileOk,
        },
        CorpusCase {
            name: "compute_irreducible_cfg",
            words: irreducible_cfg,
            workgroup: [64, 1, 1],
            expected: ExpectedOutcome::CompileOk,
        },
        CorpusCase {
            name: "compute_lds_barrier",
            words: lds_barrier,
            workgroup: [64, 1, 1],
            expected: ExpectedOutcome::CompileOk,
        },
        CorpusCase {
            name: "invalid_truncated_64bit_instruction",
            // First word of a 64-bit VOP3 instruction without its second word.
            words: vec![0xd400_0000],
            workgroup: [64, 1, 1],
            expected: ExpectedOutcome::CompileErr,
        },
    ]
}

#[test]
fn fixed_corpus_shader_translation_regression_gate() {
    let corpus = build_corpus();
    assert!(!corpus.is_empty());

    assert_eq!(
        corpus_digest(&corpus),
        1_996_382_244_549_676_342,
        "corpus identity changed; review the cases and update the pinned digest"
    );
    let mut compiled_ok = 0usize;
    let mut compiled_err = 0usize;

    for case in &corpus {
        let result = compile_rdna2_to_spirv(&case.words, case.workgroup);
        match (case.expected, result) {
            (ExpectedOutcome::CompileOk, Ok(shader)) => {
                assert!(
                    !shader.spirv.is_empty() && shader.spirv[0] == SPIRV_MAGIC,
                    "corpus case '{}' produced invalid SPIR-V header",
                    case.name
                );
                validate_spirv(&shader.spirv, case.name);
                compiled_ok += 1;
            }
            (ExpectedOutcome::CompileOk, Err(err)) => {
                panic!(
                    "corpus regression: '{}' failed to compile: {err}",
                    case.name
                );
            }
            (ExpectedOutcome::CompileErr, Err(_)) => {
                compiled_err += 1;
            }
            (ExpectedOutcome::CompileErr, Ok(_)) => {
                panic!(
                    "corpus regression: '{}' unexpectedly compiled instead of failing",
                    case.name
                );
            }
        }
    }

    assert_eq!(compiled_ok, 7);
    assert_eq!(compiled_err, 1);
}

#[test]
fn dxil_unsupported_and_malformed_containers_fail_closed() {
    // Truncated / non-DXBC bytes must return explicit Err (no panic).
    assert!(
        dxil::parse_dxil(b"NOT_DXBC").is_err(),
        "malformed DXIL container must return explicit error"
    );
    assert!(
        dxil::parse_dxil(&[]).is_err(),
        "empty DXIL container must return explicit error"
    );
    assert!(
        dxil::compile_dx_compute(b"NOT_DXBC", &[]).is_err(),
        "malformed DXIL compute container must return explicit error"
    );
}
