//! Decoder / translator coverage gate over a fixed synthetic corpus.
//!
//! Modelled on xcl's `coverage_gate.py` (per-stage translated / validator_failed /
//! panicked / timeout counts against a committed baseline) but self-contained:
//! the corpus is generated here from encoding-class templates, so it carries no
//! shader pack and no game data. Every opcode slot of every RDNA2 encoding class
//! is turned into a one-instruction program (`inst; s_endpgm`) and translated.
//!
//! Outcomes per case:
//! * `translated`   - SPIR-V produced and accepted by the in-repo structural validator;
//! * `rejected`     - explicit `Err` (decode or lower): fail-closed and allowed;
//! * `invalid`      - SPIR-V produced but rejected by the validator: never allowed;
//! * `panicked`     - translator panicked: never allowed;
//! * `timeout`      - translator exceeded the per-case deadline: never allowed.
//!
//! `translated` may never drop below the pinned baseline. If it rises the gate
//! asks for the baseline to be raised so progress is ratcheted, not silent.
//! Set `STRATA_PRINT_CORPUS=1` to print the table in baseline form.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc;
use std::time::Duration;
use strata_shader::spirv_check;
use strata_shader::{CompileError, compile_rdna2_to_spirv};

const CASE_DEADLINE: Duration = Duration::from_secs(20);
const S_ENDPGM: u32 = 0xbf81_0000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Outcome {
    Translated,
    RejectedDecode,
    RejectedLower,
    Skipped,
    Invalid,
    Panicked,
    Timeout,
}

struct Class {
    name: &'static str,
    cases: Vec<Vec<u32>>,
}

fn with_end(mut words: Vec<u32>) -> Vec<u32> {
    words.push(S_ENDPGM);
    words
}

/// Fixed operand templates keep the corpus deterministic and small while still
/// covering the SGPR, VGPR, inline-constant and literal source paths.
fn corpus() -> Vec<Class> {
    let mut classes = Vec::new();
    let mut push = |name, cases: Vec<Vec<u32>>| classes.push(Class { name, cases });

    push(
        "sopp",
        (0..0x80u32)
            .map(|op| with_end(vec![0xbf80_0000 | (op << 16)]))
            .collect(),
    );
    push(
        "sopc",
        (0..0x80u32)
            .map(|op| with_end(vec![0xbf00_0000 | (op << 16) | (1 << 8) | 0]))
            .collect(),
    );
    push(
        "sopk",
        (0..0x20u32)
            .map(|op| with_end(vec![0xb000_0000 | (op << 23) | (4 << 16) | 1]))
            .collect(),
    );
    push(
        "sop1",
        (0..0x100u32)
            .map(|op| with_end(vec![0xbe80_0000 | (4 << 16) | (op << 8) | 8]))
            .collect(),
    );
    push(
        "sop2",
        (0..0x80u32)
            .map(|op| with_end(vec![0x8000_0000 | (op << 23) | (4 << 16) | (9 << 8) | 8]))
            .collect(),
    );
    push(
        "vop2",
        (0..0x40u32)
            .map(|op| with_end(vec![(op << 25) | (1 << 17) | (3 << 9) | (256 + 2)]))
            .collect(),
    );
    push(
        "vop2_literal",
        (0..0x40u32)
            .map(|op| with_end(vec![(op << 25) | (1 << 17) | (3 << 9) | 255, 0x3f80_0000]))
            .collect(),
    );
    push(
        "vop1",
        (0..0x100u32)
            .map(|op| with_end(vec![0x7e00_0000 | (1 << 17) | (op << 9) | (256 + 2)]))
            .collect(),
    );
    push(
        "vopc",
        (0..0x100u32)
            .map(|op| with_end(vec![0x7c00_0000 | (op << 17) | (3 << 9) | (256 + 2)]))
            .collect(),
    );
    push(
        "vop3",
        (0..0x400u32)
            .map(|op| {
                with_end(vec![
                    0xd400_0000 | (op << 16) | 1,
                    (256 + 2) | ((256 + 3) << 9) | ((256 + 4) << 18),
                ])
            })
            .collect(),
    );
    push(
        "smem",
        (0..0x40u32)
            .map(|op| with_end(vec![0xf400_0000 | (op << 18) | (4 << 6) | 2, 0]))
            .collect(),
    );
    push(
        "ds",
        (0..0x100u32)
            .map(|op| {
                with_end(vec![
                    0xd800_0000 | (op << 18),
                    2 | (3 << 8) | (4 << 16) | (5 << 24),
                ])
            })
            .collect(),
    );
    push(
        "mubuf",
        (0..0x80u32)
            .map(|op| with_end(vec![0xe000_0000 | (op << 18), 2 | (3 << 8) | (4 << 16)]))
            .collect(),
    );
    push(
        "mtbuf",
        (0..0x10u32)
            .map(|op| with_end(vec![0xe800_0000 | (op << 15), 2 | (3 << 8) | (4 << 16)]))
            .collect(),
    );
    push(
        "mimg",
        (0..0x80u32)
            .map(|op| {
                with_end(vec![
                    0xf000_0000 | (op << 18) | (0xf << 8),
                    2 | (3 << 8) | (4 << 16),
                ])
            })
            .collect(),
    );
    push(
        "flat",
        (0..0x80u32)
            .map(|op| with_end(vec![0xdc00_0000 | (op << 18), 2 | (3 << 8) | (4 << 16)]))
            .collect(),
    );
    push(
        "exp",
        (0..0x40u32)
            .map(|tgt| {
                with_end(vec![
                    0xf800_0000 | (tgt << 4) | 0xf,
                    1 | (2 << 8) | (3 << 16) | (4 << 24),
                ])
            })
            .collect(),
    );
    classes
}

/// Cross-check a deterministic 1-in-7 sample against `spirv-val` when it is on
/// `PATH` (all of them with `STRATA_REQUIRE_SPIRV_VAL`, which also makes a
/// missing validator an error). The sample depends only on the program words,
/// so it is the same on every machine.
fn reference_validator_accepts(words: &[u32], spirv: &[u32]) -> bool {
    let require = std::env::var_os("STRATA_REQUIRE_SPIRV_VAL").is_some();
    let digest = words
        .iter()
        .fold(0u32, |h, w| h.rotate_left(5) ^ w.wrapping_mul(0x9e37_79b1));
    if !require && digest % 7 != 0 {
        return true;
    }
    let path = std::env::temp_dir().join(format!(
        "strata-dcg-{}-{digest:08x}.spv",
        std::process::id()
    ));
    let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    if std::fs::write(&path, bytes).is_err() {
        return !require;
    }
    let result = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    match result {
        Ok(out) if out.status.success() => true,
        Ok(out) => {
            eprintln!(
                "spirv-val rejected {words:08x?}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            false
        }
        Err(e) => {
            eprintln!("spirv-val unavailable ({e}); structural validator only");
            !require
        }
    }
}

fn run_case(words: Vec<u32>) -> Outcome {
    let (tx, rx) = mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("corpus-case".into())
        .stack_size(32 << 20)
        .spawn(move || {
            let r = catch_unwind(AssertUnwindSafe(|| {
                compile_rdna2_to_spirv(&words, [64, 1, 1])
            }));
            let outcome = match r {
                Err(_) => Outcome::Panicked,
                Ok(Err(CompileError::Decode(_))) => Outcome::RejectedDecode,
                Ok(Err(CompileError::Skipped(_))) => Outcome::Skipped,
                Ok(Err(_)) => Outcome::RejectedLower,
                Ok(Ok(shader)) => match spirv_check::validate(&shader.spirv) {
                    Ok(_) if !reference_validator_accepts(&words, &shader.spirv) => {
                        Outcome::Invalid
                    }
                    Ok(_) => Outcome::Translated,
                    Err(errors) => {
                        eprintln!("invalid SPIR-V for {words:08x?}: {}", errors.join("; "));
                        Outcome::Invalid
                    }
                },
            };
            let _ = tx.send(outcome);
        });
    if spawned.is_err() {
        return Outcome::Panicked;
    }
    // A hung worker is leaked on purpose; the gate fails closed on the timeout.
    rx.recv_timeout(CASE_DEADLINE).unwrap_or(Outcome::Timeout)
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
struct Counts {
    total: usize,
    translated: usize,
    rejected_decode: usize,
    rejected_lower: usize,
    skipped: usize,
    invalid: usize,
    panicked: usize,
    timeout: usize,
}

impl Counts {
    fn add(&mut self, o: Outcome) {
        self.total += 1;
        match o {
            Outcome::Translated => self.translated += 1,
            Outcome::RejectedDecode => self.rejected_decode += 1,
            Outcome::RejectedLower => self.rejected_lower += 1,
            Outcome::Skipped => self.skipped += 1,
            Outcome::Invalid => self.invalid += 1,
            Outcome::Panicked => self.panicked += 1,
            Outcome::Timeout => self.timeout += 1,
        }
    }
}

/// `(class, total, translated)`. Counts only: no program bytes from any title.
const BASELINE: &[(&str, usize, usize)] = &[
    ("sopp", 128, 36),
    ("sopc", 128, 18),
    ("sopk", 32, 28),
    ("sop1", 256, 65),
    ("sop2", 128, 81),
    ("vop2", 64, 52),
    ("vop2_literal", 64, 52),
    ("vop1", 256, 81),
    ("vopc", 256, 190),
    ("vop3", 1024, 427),
    ("smem", 64, 14),
    ("ds", 256, 123),
    ("mubuf", 128, 67),
    ("mtbuf", 16, 0),
    ("mimg", 128, 111),
    ("flat", 128, 57),
    ("exp", 64, 0),
];

#[test]
fn synthetic_decoder_corpus_coverage_gate() {
    let mut table = Vec::new();
    for class in corpus() {
        let mut c = Counts::default();
        for case in &class.cases {
            c.add(run_case(case.clone()));
        }
        table.push((class.name, c));
    }
    if std::env::var_os("STRATA_PRINT_CORPUS").is_some() {
        for (name, c) in &table {
            println!("{name:<14} {c:?}");
        }
        println!("BASELINE: &[");
        for (name, c) in &table {
            println!("    ({name:?}, {}, {}),", c.total, c.translated);
        }
        println!("];");
    }
    let mut problems = Vec::new();
    for (name, c) in &table {
        // Never-allowed outcomes: absolute, independent of the baseline.
        for (what, n) in [
            ("invalid", c.invalid),
            ("panicked", c.panicked),
            ("timeout", c.timeout),
        ] {
            if n != 0 {
                problems.push(format!("{name}: {n} case(s) {what}"));
            }
        }
        let accounted = c.translated
            + c.rejected_decode
            + c.rejected_lower
            + c.skipped
            + c.invalid
            + c.panicked
            + c.timeout;
        if accounted != c.total {
            problems.push(format!(
                "{name}: outcome accounting {accounted} != {}",
                c.total
            ));
        }
        match BASELINE.iter().find(|(n, _, _)| n == name) {
            None => problems.push(format!("{name}: class missing from BASELINE")),
            Some(&(_, total, translated)) => {
                if c.total != total {
                    problems.push(format!(
                        "{name}: corpus total {} != pinned {total}",
                        c.total
                    ));
                }
                if c.translated < translated {
                    problems.push(format!(
                        "{name}: translated {} < baseline {translated}",
                        c.translated
                    ));
                }
                if c.translated > translated {
                    problems.push(format!(
                        "{name}: translated {} > baseline {translated}; raise the baseline to ratchet",
                        c.translated
                    ));
                }
            }
        }
    }
    for (name, _, _) in BASELINE {
        if !table.iter().any(|(n, _)| n == name) {
            problems.push(format!("{name}: pinned class absent from the corpus"));
        }
    }
    assert!(
        problems.is_empty(),
        "decoder corpus gate failed:\n{}",
        problems.join("\n")
    );
}

/// Malformed input is classified, never propagated as a panic.
#[test]
fn run_case_classifies_malformed_programs() {
    // First word of a 64-bit VOP3 instruction without its second word.
    assert_eq!(run_case(vec![0xd400_0000]), Outcome::RejectedDecode);
}
