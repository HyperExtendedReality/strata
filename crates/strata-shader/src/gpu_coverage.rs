//! SPIR-V 1.6 basic-block GPU code coverage & subgroup-aggregated hotness
//! instrumentation (`EKS-P41mt-k`: "Which shader lines actually ran?").
//!
//! Works on BOTH Slang-compiled runtime shaders (`strata-runtime-shaders`) and
//! RDNA2-translated SPIR-V modules (`strata-shader`):
//! - Injects `SPEC_ID_COV_BUF_LO` / `SPEC_ID_COV_BUF_HI` BDA specialization constants.
//! - Uses `OpGroupNonUniformBallot` + `OpGroupNonUniformElect` so only ONE leader
//!   lane per wave executes a single `OpAtomicOr` (HitOrMiss) or `OpAtomicIAdd`
//!   with `OpBitCount(ballot)` (ExecutionCounts), avoiding global atomic contention.
//! - Exports standard LCOV (`.info`) reports and identifies dead/never-taken blocks.

use std::collections::HashMap;

/// Specialization constant ID for low 32 bits of the coverage counter BDA buffer.
pub const SPEC_ID_COV_BUF_LO: u32 = 0x534B;
/// Specialization constant ID for high 32 bits of the coverage counter BDA buffer.
pub const SPEC_ID_COV_BUF_HI: u32 = 0x534C;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageMode {
    /// 1 bit per basic block (`OpAtomicOr` on leader lane).
    HitOrMiss,
    /// 32-bit exact wave-aggregated lane execution count (`OpAtomicIAdd` of `OpBitCount(ballot)`).
    ExecutionCounts,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockMeta {
    pub block_id: u32,
    pub label_id: u32,
    pub file: String,
    pub line: u32,
}

#[derive(Debug, Clone)]
pub struct InstrumentedSpirv {
    pub words: Vec<u32>,
    pub blocks: Vec<BlockMeta>,
    pub buffer_bytes: u64,
    pub mode: CoverageMode,
}

/// Instruments every basic block of a valid SPIR-V 1.6 module with subgroup-aggregated
/// coverage counters and returns the patched SPIR-V binary + block metadata.
pub fn instrument_spirv(words: &[u32], mode: CoverageMode) -> Result<InstrumentedSpirv, String> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err("invalid SPIR-V header".into());
    }
    const OP_STRING: u16 = 7;
    const OP_LINE: u16 = 8;
    const OP_CAPABILITY: u16 = 17;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_VECTOR: u16 = 23;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_TYPE_BOOL: u16 = 20;
    const OP_SPEC_CONSTANT: u16 = 50;
    const OP_CONSTANT: u16 = 43;
    const OP_FUNCTION: u16 = 54;
    const OP_VARIABLE: u16 = 59;
    const OP_DECORATE: u16 = 71;
    const OP_U_CONVERT: u16 = 113;
    const OP_CONVERT_U_TO_PTR: u16 = 120;
    const OP_I_ADD: u16 = 128;
    const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
    const OP_BITWISE_OR: u16 = 197;
    const OP_BIT_COUNT: u16 = 205;
    const OP_ATOMIC_I_ADD: u16 = 234;
    const OP_ATOMIC_OR: u16 = 240;
    const OP_PHI: u16 = 245;
    const OP_LABEL: u16 = 248;
    const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
    const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
    const OP_SELECT: u16 = 169;

    // First pass: collect strings, OpLine metadata, existing capabilities, and max ID.
    let mut strings: HashMap<u32, String> = HashMap::new();
    let mut has_cap_ballot = false;
    let mut has_cap_group = false;
    let mut has_cap_int64 = false;
    let mut blocks: Vec<BlockMeta> = Vec::new();
    let mut cur_file = String::from("<spirv>");
    let mut cur_line = 0u32;
    let mut in_func = false;
    let mut next_id = words[3];

    let mut i = 5usize;
    while i < words.len() {
        let w = words[i];
        let wc = (w >> 16) as usize;
        let op = (w & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err("truncated SPIR-V instruction".into());
        }
        let inst = &words[i..i + wc];
        match op {
            OP_CAPABILITY if wc >= 2 => {
                if inst[1] == 11 {
                    has_cap_int64 = true;
                } else if inst[1] == 61 {
                    has_cap_group = true;
                } else if inst[1] == 64 {
                    has_cap_ballot = true;
                }
            }
            OP_STRING if wc >= 3 => {
                let bytes: Vec<u8> = inst[2..]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .take_while(|&b| b != 0)
                    .collect();
                strings.insert(inst[1], String::from_utf8_lossy(&bytes).into_owned());
            }
            OP_LINE if wc >= 4 => {
                if let Some(f) = strings.get(&inst[1]) {
                    cur_file = f.clone();
                }
                cur_line = inst[2];
            }
            OP_FUNCTION => in_func = true,
            OP_LABEL if in_func && wc >= 2 => {
                let bid = blocks.len() as u32;
                blocks.push(BlockMeta {
                    block_id: bid,
                    label_id: inst[1],
                    file: cur_file.clone(),
                    line: if cur_line > 0 { cur_line } else { bid + 1 },
                });
            }
            _ => {}
        }
        i += wc;
    }

    let mut alloc_id = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // Reserve IDs for injected types, constants, and specialization constants.
    let t_bool = alloc_id();
    let t_u32 = alloc_id();
    let t_u64 = alloc_id();
    let t_uvec4 = alloc_id();
    let t_ptr_u32 = alloc_id();
    let c_true = alloc_id();
    let c_scope_sub = alloc_id();
    let c_scope_dev = alloc_id();
    let c_sem_none = alloc_id();
    let c_u32_0 = alloc_id();
    let c_u64_32 = alloc_id();
    let c_spec_lo = alloc_id();
    let c_spec_hi = alloc_id();
    let block_consts: Vec<(u32, u32)> = (0..blocks.len())
        .map(|_| (alloc_id(), alloc_id())) // (byte_offset_u64, bit_mask_u32)
        .collect();

    let emit = |out: &mut Vec<u32>, op: u16, args: &[u32]| {
        out.push((((args.len() + 1) as u32) << 16) | u32::from(op));
        out.extend_from_slice(args);
    };

    // Rebuild module injecting capabilities, decorations, types/consts, and per-block counters.
    let mut out = Vec::with_capacity(words.len() + blocks.len() * 24 + 128);
    out.extend_from_slice(&words[..5]);

    let mut caps_done = false;
    let mut decs_done = false;
    let mut types_done = false;
    let mut block_idx = 0usize;
    let mut pending_block: Option<usize> = None;

    let mut i = 5usize;
    while i < words.len() {
        let w = words[i];
        let wc = (w >> 16) as usize;
        let op = (w & 0xFFFF) as u16;
        let inst = &words[i..i + wc];

        // Inject missing capabilities right after existing OpCapability instructions.
        if !caps_done && op != OP_CAPABILITY {
            if !has_cap_int64 {
                emit(&mut out, OP_CAPABILITY, &[11]); // Int64
            }
            if !has_cap_group {
                emit(&mut out, OP_CAPABILITY, &[61]); // GroupNonUniform
            }
            if !has_cap_ballot {
                emit(&mut out, OP_CAPABILITY, &[64]); // GroupNonUniformBallot
            }
            caps_done = true;
        }

        // Inject SpecId decorations before types/constants.
        if !decs_done && matches!(op, 19..=39 | OP_FUNCTION) {
            emit(&mut out, OP_DECORATE, &[c_spec_lo, 1, SPEC_ID_COV_BUF_LO]);
            emit(&mut out, OP_DECORATE, &[c_spec_hi, 1, SPEC_ID_COV_BUF_HI]);
            decs_done = true;
        }

        // Inject types & constants right before the first OpFunction.
        if !types_done && op == OP_FUNCTION {
            emit(&mut out, OP_TYPE_BOOL, &[t_bool]);
            emit(&mut out, OP_TYPE_INT, &[t_u32, 32, 0]);
            emit(&mut out, OP_TYPE_INT, &[t_u64, 64, 0]);
            emit(&mut out, OP_TYPE_VECTOR, &[t_uvec4, t_u32, 4]);
            emit(&mut out, OP_TYPE_POINTER, &[t_ptr_u32, 5349, t_u32]); // PhysicalStorageBuffer
            emit(&mut out, 41, &[t_bool, c_true]); // OpConstantTrue
            emit(&mut out, OP_CONSTANT, &[t_u32, c_scope_sub, 3]); // Subgroup
            emit(&mut out, OP_CONSTANT, &[t_u32, c_scope_dev, 1]); // Device
            emit(&mut out, OP_CONSTANT, &[t_u32, c_sem_none, 0]); // Relaxed
            emit(&mut out, OP_CONSTANT, &[t_u32, c_u32_0, 0]);
            emit(&mut out, OP_CONSTANT, &[t_u64, c_u64_32, 32, 0]);
            emit(&mut out, OP_SPEC_CONSTANT, &[t_u32, c_spec_lo, 0]);
            emit(&mut out, OP_SPEC_CONSTANT, &[t_u32, c_spec_hi, 0]);
            for (b, &(c_off, c_mask)) in block_consts.iter().enumerate() {
                let byte_off = match mode {
                    CoverageMode::HitOrMiss => ((b / 32) * 4) as u64,
                    CoverageMode::ExecutionCounts => (b * 4) as u64,
                };
                let mask = match mode {
                    CoverageMode::HitOrMiss => 1u32 << (b % 32),
                    CoverageMode::ExecutionCounts => 1u32,
                };
                emit(
                    &mut out,
                    OP_CONSTANT,
                    &[t_u64, c_off, byte_off as u32, (byte_off >> 32) as u32],
                );
                emit(&mut out, OP_CONSTANT, &[t_u32, c_mask, mask]);
            }
            types_done = true;
        }

        // Flush pending block instrumentation right after OpVariable / OpPhi / OpLine.
        if let Some(b) = pending_block
            && !matches!(op, OP_VARIABLE | OP_PHI | OP_LINE)
        {
            pending_block = None;
            let (c_off, c_mask) = block_consts[b];
            let lo64 = alloc_id();
            let hi64 = alloc_id();
            let hi_sh = alloc_id();
            let base = alloc_id();
            let addr = alloc_id();
            let ptr = alloc_id();
            let elected = alloc_id();
            let ballot = alloc_id();
            let count = alloc_id();
            let val = alloc_id();
            let _old = alloc_id();
            emit(&mut out, OP_U_CONVERT, &[t_u64, lo64, c_spec_lo]);
            emit(&mut out, OP_U_CONVERT, &[t_u64, hi64, c_spec_hi]);
            emit(
                &mut out,
                OP_SHIFT_LEFT_LOGICAL,
                &[t_u64, hi_sh, hi64, c_u64_32],
            );
            emit(&mut out, OP_BITWISE_OR, &[t_u64, base, lo64, hi_sh]);
            emit(&mut out, OP_I_ADD, &[t_u64, addr, base, c_off]);
            emit(&mut out, OP_CONVERT_U_TO_PTR, &[t_ptr_u32, ptr, addr]);
            emit(
                &mut out,
                OP_GROUP_NON_UNIFORM_ELECT,
                &[t_bool, elected, c_scope_sub],
            );
            match mode {
                CoverageMode::HitOrMiss => {
                    // Only leader lane writes the bitmask; non-leader lanes OR 0 (no-op).
                    emit(&mut out, OP_SELECT, &[t_u32, val, elected, c_mask, c_u32_0]);
                    emit(
                        &mut out,
                        OP_ATOMIC_OR,
                        &[t_u32, _old, ptr, c_scope_dev, c_sem_none, val],
                    );
                    let _ = (ballot, count);
                }
                CoverageMode::ExecutionCounts => {
                    emit(
                        &mut out,
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[t_uvec4, ballot, c_scope_sub, c_true],
                    );
                    emit(
                        &mut out,
                        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                        &[t_u32, count, c_scope_sub, 0, ballot],
                    );
                    emit(&mut out, OP_SELECT, &[t_u32, val, elected, count, c_u32_0]);
                    emit(
                        &mut out,
                        OP_ATOMIC_I_ADD,
                        &[t_u32, _old, ptr, c_scope_dev, c_sem_none, val],
                    );
                    let _ = OP_BIT_COUNT;
                }
            }
        }

        out.extend_from_slice(inst);

        if op == OP_LABEL && types_done && block_idx < blocks.len() {
            pending_block = Some(block_idx);
            block_idx += 1;
        }
        i += wc;
    }

    out[3] = next_id;
    let buffer_bytes = match mode {
        CoverageMode::HitOrMiss => (blocks.len().div_ceil(32).max(1) * 4) as u64,
        CoverageMode::ExecutionCounts => (blocks.len().max(1) * 4) as u64,
    };
    Ok(InstrumentedSpirv {
        words: out,
        blocks,
        buffer_bytes,
        mode,
    })
}

/// Decodes raw counter buffer dwords into per-block hit counts.
pub fn decode_hits(blocks: usize, mode: CoverageMode, words: &[u32]) -> Vec<u64> {
    (0..blocks)
        .map(|b| match mode {
            CoverageMode::HitOrMiss => {
                let w = words.get(b / 32).copied().unwrap_or(0);
                u64::from((w >> (b % 32)) & 1)
            }
            CoverageMode::ExecutionCounts => u64::from(words.get(b).copied().unwrap_or(0)),
        })
        .collect()
}

/// Returns the block IDs that had zero executions.
pub fn dead_blocks(meta: &[BlockMeta], hits: &[u64]) -> Vec<u32> {
    meta.iter()
        .zip(hits)
        .filter(|(_, h)| **h == 0)
        .map(|(m, _)| m.block_id)
        .collect()
}

/// Exports block coverage to standard LCOV `.info` format.
pub fn export_lcov(test_name: &str, meta: &[BlockMeta], hits: &[u64]) -> String {
    let mut by_file: std::collections::BTreeMap<&str, Vec<(u32, u64)>> =
        std::collections::BTreeMap::new();
    for (m, &h) in meta.iter().zip(hits) {
        by_file.entry(&m.file).or_default().push((m.line, h));
    }
    let mut out = format!("TN:{test_name}\n");
    for (file, lines) in by_file {
        out.push_str(&format!("SF:{file}\n"));
        let mut hit_count = 0usize;
        for &(line, count) in &lines {
            out.push_str(&format!("DA:{line},{count}\n"));
            if count > 0 {
                hit_count += 1;
            }
        }
        out.push_str(&format!(
            "LF:{}\nLH:{hit_count}\nend_of_record\n",
            lines.len()
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instruments_spirv_and_exports_lcov() {
        let spv = crate::coop_matrix::emit_fp16_conv_gemm_spv();
        let inst = instrument_spirv(&spv, CoverageMode::ExecutionCounts).unwrap();
        assert_eq!(inst.blocks.len(), 1);
        assert!(inst.words.len() > spv.len());
        let hits = decode_hits(inst.blocks.len(), inst.mode, &[32]);
        assert_eq!(hits, vec![32]);
        assert!(dead_blocks(&inst.blocks, &hits).is_empty());
        let lcov = export_lcov("coop_test", &inst.blocks, &hits);
        assert!(lcov.contains("TN:coop_test\n"));
        assert!(lcov.contains("DA:1,32\n"));
        assert!(lcov.contains("LH:1\nend_of_record\n"));
    }
}
