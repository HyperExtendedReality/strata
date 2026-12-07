//! Fixed-corpus shader translation regression gate.
//!
//! Covers legally shareable synthetic RDNA2 and DXIL cases across straight-line
//! compute, divergent branches, structured loops, mid-loop breaks, nested loops,
//! irreducible CFGs, LDS/barriers, and explicit error rejection for invalid inputs.

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use strata_shader::compile_rdna2_to_spirv;
use strata_shader::dxil;
use strata_shader::rdna2::encode;

const SPIRV_MAGIC: u32 = 0x0723_0203;

struct TemporaryOutput(std::path::PathBuf);

impl Drop for TemporaryOutput {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Reap the child on timeout as well as on normal completion. This helper is
/// shared by both compiler and validator processes so the deadline is tested.
fn wait_with_timeout(
    child: &mut std::process::Child,
    timeout: Duration,
) -> std::io::Result<Option<std::process::ExitStatus>> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        if Instant::now() >= deadline {
            // The process can exit between try_wait and kill. Always reap it.
            if let Err(error) = child.kill() {
                if let Some(status) = child.try_wait()? {
                    return Ok(Some(status));
                }
                return Err(error);
            }
            child.wait()?;
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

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

fn validate_spirv(path: &std::path::Path, name: &str) {
    // The parent owns the validator, so its deadline can kill and reap it even
    // when validation hangs. File-backed input avoids blocking on a full pipe.
    let input = std::fs::File::open(path).expect("open translated SPIR-V");
    let mut child = match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::from(input))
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
    let status = wait_with_timeout(&mut child, Duration::from_secs(30))
        .expect("wait for SPIR-V validator")
        .unwrap_or_else(|| panic!("spirv-val timed out for {name}"));
    assert!(status.success(), "spirv-val rejected {name}: {status}");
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
    // Run each case in its own process: a compiler or validator hang must not
    // stall the whole regression suite. A panic, crash, or timeout fails closed.
    let exe = std::env::current_exe().expect("locate corpus test executable");
    for case in &corpus {
        let output_path = std::env::temp_dir().join(format!(
            "strata-corpus-{}-{}.spv",
            std::process::id(),
            case.name
        ));
        let output = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&output_path)
            .expect("create corpus output");
        drop(output);
        // Remove the file during panic unwinding too, including validation
        // failures and timeouts. Never remove a file that we failed to create.
        let _cleanup = TemporaryOutput(output_path.clone());
        let mut child = Command::new(&exe)
            .args(["--exact", "corpus_case_subprocess", "--nocapture"])
            .env("STRATA_CORPUS_CASE", case.name)
            .env("STRATA_CORPUS_OUTPUT", &output_path)
            .spawn()
            .expect("start corpus case subprocess");
        let status = wait_with_timeout(&mut child, Duration::from_secs(30))
            .expect("wait for corpus case")
            .unwrap_or_else(|| panic!("corpus case '{}' timed out after 30 seconds", case.name));
        assert!(
            status.success(),
            "corpus case '{}' failed: {status}",
            case.name
        );
        if case.expected == ExpectedOutcome::CompileOk {
            let mut header = [0; 4];
            std::fs::File::open(&output_path)
                .expect("open corpus output")
                .read_exact(&mut header)
                .expect("read SPIR-V header");
            assert_eq!(u32::from_le_bytes(header), SPIRV_MAGIC);
            validate_spirv(&output_path, case.name);
        }
    }
}

// This test is a no-op in the ordinary test run and executes exactly one case
// when invoked by the parent gate. Keep the test filter exact to avoid recursion.
#[test]
fn corpus_case_subprocess() {
    let Some(name) = std::env::var_os("STRATA_CORPUS_CASE") else {
        return;
    };
    if name == "__timeout_fixture" {
        std::thread::sleep(Duration::from_secs(10));
        return;
    }
    let corpus = build_corpus();
    let case = corpus
        .iter()
        .find(|case| name == case.name)
        .expect("unknown corpus case");
    let result = compile_rdna2_to_spirv(&case.words, case.workgroup);
    match (case.expected, result) {
        (ExpectedOutcome::CompileOk, Ok(shader)) => {
            assert!(
                shader.spirv.first() == Some(&SPIRV_MAGIC),
                "corpus case '{}' produced invalid SPIR-V header",
                case.name
            );
            strata_shader::spirv_check::check(&shader.spirv).unwrap_or_else(|e| {
                panic!(
                    "corpus case '{}' fails structural SPIR-V validation:
{e}",
                    case.name
                )
            });
            let path = std::env::var_os("STRATA_CORPUS_OUTPUT").expect("missing corpus output");
            let mut file = std::fs::File::create(path).expect("open corpus output");
            for word in shader.spirv {
                file.write_all(&word.to_le_bytes())
                    .expect("write corpus output");
            }
        }
        (ExpectedOutcome::CompileErr, Err(_)) => {}
        (ExpectedOutcome::CompileOk, Err(err)) => panic!(
            "corpus regression: '{}' failed to compile: {err}",
            case.name
        ),
        (ExpectedOutcome::CompileErr, Ok(_)) => panic!(
            "corpus regression: '{}' unexpectedly compiled instead of failing",
            case.name
        ),
    }
}

#[test]
fn timed_out_corpus_child_is_terminated_and_reaped() {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "corpus_case_subprocess"])
        .env("STRATA_CORPUS_CASE", "__timeout_fixture")
        .spawn()
        .expect("start timeout fixture");
    assert!(
        wait_with_timeout(&mut child, Duration::from_millis(200))
            .unwrap()
            .is_none()
    );
    assert!(
        child.try_wait().unwrap().is_some(),
        "timed-out child was not reaped"
    );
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
