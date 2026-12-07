//! Per-opcode translation coverage across AMD's whole RDNA2 ISA.
//!
//! For every instruction in [`crate::opcodes::OPCODE_TABLE`] this builds one
//! canonical encoding (VGPR / SGPR operands, no literal), followed by
//! `s_endpgm`, and records whether Strata decodes it, translates it to
//! SPIR-V, and (optionally) whether `spirv-val` accepts the module.

use crate::opcodes::{Encoding, OPCODE_TABLE, OpcodeInfo};
use crate::rdna2::{Inst, decode_program, encode};
use crate::ssa::{BuildOptions, Stage};

/// What happened to one opcode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpStatus {
    /// Decodes and translates.
    Translated,
    /// Decodes; translation refuses it (the reason is the `&str`).
    Refused(&'static str),
    /// Decodes as [`Inst::Unlowered`] (known, not translated).
    Unlowered,
    /// The decoder rejects the canonical encoding.
    DecodeError,
}

#[derive(Debug, Clone)]
pub struct OpCoverage {
    pub info: OpcodeInfo,
    pub status: OpStatus,
    /// SPIR-V for translated opcodes (for validation).
    pub spirv: Option<Vec<u32>>,
}

/// One canonical instruction for `info` (operands v0..v3 / s0..s8).
pub fn canonical_words(info: &OpcodeInfo) -> Vec<u32> {
    let op = u32::from(info.opcode);
    match info.encoding {
        Encoding::Sopp => vec![0xbf80_0000 | (op << 16)],
        Encoding::Sopc => vec![0xbf00_0000 | (op << 16) | (4 << 8) | 2],
        Encoding::Sop1 => vec![0xbe80_0000 | (8 << 16) | (op << 8) | 2],
        Encoding::Sopk => vec![0xb000_0000 | (op << 23) | (8 << 16) | 0x10],
        Encoding::Sop2 => vec![0x8000_0000 | (op << 23) | (8 << 16) | (4 << 8) | 2],
        Encoding::Smem => vec![0xf400_0000 | (op << 18) | (8 << 6) | 1, 0x7d << 25],
        Encoding::Vop1 => vec![0x7e00_0000 | (4 << 17) | (op << 9) | 0x100],
        Encoding::Vopc => vec![0x7c00_0000 | (op << 17) | (1 << 9) | 0x100],
        Encoding::Vop2 => {
            let w = (op << 25) | (4 << 17) | (1 << 9) | 0x100;
            if matches!(op, 0x20 | 0x21 | 0x2c | 0x2d | 0x37 | 0x38) {
                vec![w, 0x3f80_0000]
            } else {
                vec![w]
            }
        }
        Encoding::Vop3 => {
            // Shifts of 64-bit values read a VGPR pair (v2:v3) as src1.
            let sdst = if crate::alu::vop3_is_sdst(op) {
                106 << 8
            } else {
                0
            };
            vec![
                0xd400_0000 | (op << 16) | sdst | 4,
                0x100 | (0x102 << 9) | (0x103 << 18),
            ]
        }
        Encoding::Vop3p => vec![
            0xcc00_0000 | (op << 16) | 4,
            0x100 | (0x101 << 9) | (0x102 << 18) | (3 << 27),
        ],
        Encoding::Vintrp => vec![0xc800_0000 | (4 << 18) | (op << 16)],
        Encoding::Ds => vec![0xd800_0000 | (op << 18), (4 << 24) | (2 << 16) | (1 << 8)],
        Encoding::Mubuf => vec![
            0xe000_0000 | ((op & 0x7f) << 18) | ((op >> 7) << 25) | (1 << 12),
            (0x80 << 24) | (1 << 16) | (4 << 8),
        ],
        Encoding::Mtbuf => vec![
            0xe800_0000 | ((op & 7) << 16) | (22 << 19) | (1 << 12),
            (0x80 << 24) | (((op >> 3) & 1) << 21) | (1 << 16) | (4 << 8),
        ],
        Encoding::Flat | Encoding::FlatGlobal | Encoding::FlatScratch => {
            let seg = match info.encoding {
                Encoding::Flat => 0,
                Encoding::FlatScratch => 1,
                _ => 2,
            };
            vec![
                0xdc00_0000 | (op << 18) | (seg << 14),
                (4 << 24) | (0x7f << 16) | (2 << 8),
            ]
        }
        Encoding::Mimg => vec![
            0xf000_0000 | ((op & 0x7f) << 18) | (op >> 7) | (0xf << 8) | (1 << 3),
            (4 << 21) | (2 << 16) | (4 << 8),
        ],
        Encoding::Exp => vec![0xf800_0000 | (0xf) | (12 << 4) | (1 << 11), 0x0302_0100],
    }
}

/// The stage an opcode needs (interpolation and exports are pixel / vertex only).
fn stage_for(info: &OpcodeInfo) -> Stage {
    match info.encoding {
        Encoding::Vintrp => Stage::Pixel,
        Encoding::Exp => Stage::Vertex,
        Encoding::Vop3 if matches!(info.opcode, 0x200..=0x202 | 0x342 | 0x343 | 0x35a) => {
            Stage::Pixel
        }
        _ => Stage::Compute,
    }
}

/// Coverage of one opcode.
pub fn opcode_coverage(info: &OpcodeInfo) -> OpCoverage {
    let mut words = canonical_words(info);
    words.push(encode::s_endpgm());
    let decoded = match decode_program(&words) {
        Ok(d) => d,
        Err(_) => {
            return OpCoverage {
                info: *info,
                status: OpStatus::DecodeError,
                spirv: None,
            };
        }
    };
    if matches!(
        decoded.first().map(|d| &d.inst),
        Some(Inst::Unlowered { .. })
    ) {
        return OpCoverage {
            info: *info,
            status: OpStatus::Unlowered,
            spirv: None,
        };
    }
    let opts = BuildOptions {
        stage: stage_for(info),
        ..Default::default()
    };
    match crate::compile_rdna2_with(&words, [64, 1, 1], &opts) {
        Ok(c) => OpCoverage {
            info: *info,
            status: OpStatus::Translated,
            spirv: Some(c.spirv),
        },
        Err(crate::CompileError::Lower(crate::ssa::LowerError::Unsupported { desc, .. })) => {
            OpCoverage {
                info: *info,
                status: OpStatus::Refused(desc),
                spirv: None,
            }
        }
        Err(_) => OpCoverage {
            info: *info,
            status: OpStatus::Refused("control flow"),
            spirv: None,
        },
    }
}

/// Coverage of every opcode AMD's RDNA2 ISA defines.
pub fn isa_coverage() -> Vec<OpCoverage> {
    OPCODE_TABLE.iter().map(opcode_coverage).collect()
}

/// `(encoding, total, translated, unlowered, refused, decode errors)` rows.
pub fn summarize(cov: &[OpCoverage]) -> Vec<(Encoding, usize, usize, usize, usize, usize)> {
    Encoding::ALL
        .iter()
        .map(|&enc| {
            let rows: Vec<_> = cov.iter().filter(|c| c.info.encoding == enc).collect();
            let n = |f: fn(&OpStatus) -> bool| rows.iter().filter(|c| f(&c.status)).count();
            (
                enc,
                rows.len(),
                n(|s| *s == OpStatus::Translated),
                n(|s| *s == OpStatus::Unlowered),
                n(|s| matches!(s, OpStatus::Refused(_))),
                n(|s| *s == OpStatus::DecodeError),
            )
        })
        .collect()
}

/// A plain-text report (one line per encoding, then every non-translated op).
pub fn report(cov: &[OpCoverage], verbose: bool) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let total = cov.len();
    let done = cov
        .iter()
        .filter(|c| c.status == OpStatus::Translated)
        .count();
    let _ = writeln!(out, "RDNA2 ISA coverage: {done}/{total} opcodes translate");
    let _ = writeln!(
        out,
        "{:<12} {:>6} {:>11} {:>10} {:>8} {:>7}",
        "encoding", "total", "translated", "unlowered", "refused", "decode"
    );
    for (enc, t, tr, un, re, de) in summarize(cov) {
        let _ = writeln!(
            out,
            "{:<12} {t:>6} {tr:>11} {un:>10} {re:>8} {de:>7}",
            format!("{enc:?}")
        );
    }
    if verbose {
        for c in cov.iter().filter(|c| c.status != OpStatus::Translated) {
            let _ = writeln!(
                out,
                "  {:<12} {:#06x} {:<34} {:?}",
                format!("{:?}", c.info.encoding),
                c.info.opcode,
                c.info.mnemonic,
                c.status
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_counts_and_no_decode_regressions() {
        let cov = isa_coverage();
        let verbose = crate::envx::var_os("STRATA_ISA_VERBOSE").is_some();
        let report = report(&cov, verbose);
        eprintln!("{report}");
        // Preserve a precise baseline for known unsupported behavior without
        // treating a refused instruction as translated.
        assert_eq!(
            cov.len(),
            1465,
            "expected 1465 RDNA2 opcodes in OPCODE_TABLE, got {}",
            cov.len()
        );
        let failures: Vec<_> = cov
            .iter()
            .filter(|c| c.status != OpStatus::Translated)
            .collect();
        // Entry-prefix `s_denorm_mode` lowers to entry-point float controls;
        // mid-shader changes are refused (see the test below).
        assert!(failures.is_empty(), "unexpected coverage changes\n{report}");
    }

    #[test]
    fn setpc_and_swappc_translate_and_validate() {
        use crate::rdna2::encode;
        // s_setpc_b64 s[2:3] (SOP1 op 0x20)
        let setpc_words = [0xbe80_0000 | (0x20 << 8) | 2, encode::s_endpgm()];
        let setpc_mod = crate::compile_rdna2_to_spirv(&setpc_words, [64, 1, 1])
            .expect("s_setpc_b64 should compile to SPIR-V");
        assert!(!setpc_mod.spirv.is_empty());

        // s_swappc_b64 s[8:9], s[2:3] (SOP1 op 0x21)
        let swappc_words = [
            0xbe80_0000 | (8 << 16) | (0x21 << 8) | 2,
            encode::s_endpgm(),
        ];
        let swappc_mod = crate::compile_rdna2_to_spirv(&swappc_words, [64, 1, 1])
            .expect("s_swappc_b64 should compile to SPIR-V");
        assert!(!swappc_mod.spirv.is_empty());

        for (name, spirv) in [
            ("strata_setpc.spv", &setpc_mod.spirv),
            ("strata_swappc.spv", &swappc_mod.spirv),
        ] {
            let path = std::env::temp_dir().join(name);
            let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&path, bytes).unwrap();
            if let Ok(r) = std::process::Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3"])
                .arg(&path)
                .output()
            {
                assert!(
                    r.status.success(),
                    "{name}: {}",
                    String::from_utf8_lossy(&r.stderr)
                );
            }
        }
    }

    #[test]
    fn mode_changes_are_rejected_instead_of_changing_entry_point_semantics() {
        use crate::rdna2::encode;
        // The default MODE has rounding 0 and denormal field 0xc. Unchanged
        // writes are representable anywhere; a representable change in the
        // entry prefix becomes an entry-point float control, and a change
        // after other work would need per-instruction modes.
        let unchanged = [0xbfa4_0000, 0xbfa5_000c, encode::s_endpgm()];
        crate::compile_rdna2_to_spirv(&unchanged, [64, 1, 1]).unwrap();
        for mode in [0xbfa4_0003, 0xbfa5_000f] {
            crate::compile_rdna2_to_spirv(&[mode, encode::s_endpgm()], [64, 1, 1]).unwrap();
            let words = [encode::v_add_nc_u32_imm(1, 5, 0), mode, encode::s_endpgm()];
            assert!(matches!(
                crate::compile_rdna2_to_spirv(&words, [64, 1, 1]),
                Err(crate::CompileError::Lower(
                    crate::ssa::LowerError::Unsupported {
                        desc: "mid-shader or SPIR-V-unrepresentable floating-point mode change",
                        ..
                    }
                ))
            ));
        }
    }

    /// Every translated opcode's module passes `spirv-val` (when installed).
    #[test]
    fn translated_opcodes_validate() {
        let Ok(out) = std::process::Command::new("spirv-val")
            .arg("--version")
            .output()
        else {
            assert!(
                crate::envx::var_os("STRATA_REQUIRE_SPIRV_VAL").is_none(),
                "spirv-val is required (STRATA_REQUIRE_SPIRV_VAL) but not installed"
            );
            eprintln!("SKIPPED: spirv-val not installed");
            return;
        };
        let _ = out;
        let dir = std::env::temp_dir().join("strata_isa_cov");
        let _ = std::fs::create_dir_all(&dir);
        let mut failures = Vec::new();
        for c in isa_coverage() {
            let Some(spirv) = c.spirv else { continue };
            let path = dir.join(format!("{}.spv", c.info.mnemonic));
            let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&path, bytes).unwrap();
            let r = std::process::Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3"])
                .arg(&path)
                .output()
                .unwrap();
            if !r.status.success() {
                failures.push(format!(
                    "{}: {}",
                    c.info.mnemonic,
                    String::from_utf8_lossy(&r.stderr)
                        .lines()
                        .next()
                        .unwrap_or("")
                ));
            }
            let _ = std::fs::remove_file(&path);
        }
        assert!(
            failures.is_empty(),
            "{} invalid modules:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
}
