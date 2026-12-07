//! Shader model 5.0 tokenized compute programs with raw root buffers.

use std::collections::BTreeSet;

use super::{DxilError, Lowering, RawBuffer, RootBuffer};
use crate::rdna2::AtomicOp;
use crate::ssa::{SsaOp, Ty, ValueId};

const TEMP: u8 = 0;
const IMMEDIATE32: u8 = 4;
const SRV: u8 = 7;
const UAV: u8 = 30;
const THREAD_ID: u8 = 32;
const GROUP_ID: u8 = 33;
const LOCAL_THREAD_ID: u8 = 34;
const LOCAL_THREAD_INDEX: u8 = 36;

#[derive(Clone, Copy)]
struct Operand {
    kind: u8,
    index: Option<u32>,
    mask: u8,
    swizzle: [u8; 4],
    literals: [u32; 4],
}

fn take(words: &mut &[u32]) -> Result<u32, DxilError> {
    let (&word, rest) = words
        .split_first()
        .ok_or(DxilError::InvalidProgram("truncated DXBC token"))?;
    *words = rest;
    Ok(word)
}

fn operand(words: &mut &[u32]) -> Result<Operand, DxilError> {
    let word = take(words)?;
    let dimension = (word >> 20) & 3;
    let components = word & 3;
    if dimension > 1 || word >> 22 != 0 || components == 3 {
        return Err(DxilError::InvalidProgram(
            "unsupported DXBC operand index or modifier",
        ));
    }
    let kind = (word >> 12) as u8;
    let index = if dimension == 1 {
        Some(take(words)?)
    } else {
        None
    };
    let mut literals = [0; 4];
    if kind == IMMEDIATE32 {
        match components {
            1 => literals.fill(take(words)?),
            2 => {
                for value in &mut literals {
                    *value = take(words)?;
                }
            }
            _ => return Err(DxilError::InvalidProgram("missing DXBC immediate value")),
        }
    }
    let mut swizzle = [0, 1, 2, 3];
    let mut mask = 0;
    if components == 2 {
        match (word >> 2) & 3 {
            0 => mask = ((word >> 4) & 0xf) as u8,
            1 => swizzle = [4, 6, 8, 10].map(|shift| ((word >> shift) & 3) as u8),
            2 => swizzle.fill(((word >> 4) & 3) as u8),
            _ => {
                return Err(DxilError::InvalidProgram(
                    "invalid DXBC component selection",
                ));
            }
        }
    } else if components == 1 {
        swizzle.fill(0);
    }
    Ok(Operand {
        kind,
        index,
        mask,
        swizzle,
        literals,
    })
}

impl Operand {
    fn buffer(self) -> Result<RawBuffer, DxilError> {
        let index = self
            .index
            .ok_or(DxilError::InvalidProgram("DXBC buffer has no register"))?;
        match self.kind {
            SRV => Ok(RawBuffer::Srv {
                register: index,
                space: 0,
            }),
            UAV => Ok(RawBuffer::Uav {
                register: index,
                space: 0,
            }),
            _ => Err(DxilError::InvalidProgram(
                "DXBC operand is not a raw buffer",
            )),
        }
    }

    fn value(
        self,
        lower: &mut Lowering,
        temps: &[[Option<ValueId>; 4]],
        component: u8,
    ) -> Result<ValueId, DxilError> {
        let channel = usize::from(self.swizzle[usize::from(component)]);
        match (self.kind, self.index) {
            (TEMP, Some(reg)) => {
                temps
                    .get(reg as usize)
                    .and_then(|v| v[channel])
                    .ok_or(DxilError::InvalidProgram(
                        "read of undefined DXBC temporary",
                    ))
            }
            (IMMEDIATE32, None) => Ok(lower.constant(self.literals[channel])),
            (THREAD_ID, None) => lower.thread_id(channel as u8),
            (GROUP_ID | LOCAL_THREAD_ID, None) if channel < 3 => {
                let id = if self.kind == GROUP_ID {
                    SsaOp::GroupId(channel as u8)
                } else {
                    SsaOp::LocalThreadId(channel as u8)
                };
                Ok(lower.emit(Ty::U32, id))
            }
            (LOCAL_THREAD_INDEX, None) if channel == 0 => {
                Ok(lower.emit(Ty::U32, SsaOp::LocalThreadIndex))
            }
            _ => Err(DxilError::InvalidProgram("unsupported DXBC value operand")),
        }
    }
}

pub(crate) fn compile_tokens(bytes: &[u8], bindings: &[RootBuffer]) -> Result<Vec<u32>, DxilError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(DxilError::InvalidProgram("misaligned DXBC program"));
    }
    let program: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let [0x0005_0050, size, rest @ ..] = program.as_slice() else {
        return Err(DxilError::InvalidProgram(
            "only DXBC shader model 5.0 compute is supported",
        ));
    };
    if *size as usize != program.len() {
        return Err(DxilError::InvalidProgram("DXBC program length mismatch"));
    }
    let mut words = rest;
    let mut lower = None;
    let mut declared = BTreeSet::new();
    let mut temps = Vec::new();
    let mut returned = false;
    while let Some(&header) = words.first() {
        let length = ((header >> 24) & 127) as usize;
        let opcode = (header & 2047) as u16;
        if length == 0 || returned {
            return Err(DxilError::InvalidProgram(
                "invalid DXBC instruction placement or length",
            ));
        }
        let (tokens, tail) = words
            .split_at_checked(length)
            .ok_or(DxilError::InvalidProgram("truncated DXBC instruction"))?;
        let mut args = &tokens[1..];
        words = tail;
        if header >> 31 != 0 {
            // FXC decorates LD_RAW with a raw resource dimension and mixed component types.
            if opcode != 165 || take(&mut args)? != 0x8000_02c2 || take(&mut args)? != 0x0019_9983 {
                return Err(DxilError::UnsupportedInstruction(format!(
                    "extended DXBC opcode {opcode}"
                )));
            }
        }
        match opcode {
            106 if header & 0x00ff_f800 == 0x800 => {} // refactoringAllowed
            95 => {
                let input = operand(&mut args)?;
                let valid_mask = match input.kind {
                    THREAD_ID | GROUP_ID | LOCAL_THREAD_ID => (1..=7).contains(&input.mask),
                    LOCAL_THREAD_INDEX => input.mask == 0,
                    _ => false,
                };
                if !valid_mask || input.index.is_some() {
                    return Err(DxilError::InvalidProgram("unsupported DXBC input"));
                }
            }
            104 => {
                let count = take(&mut args)?;
                if count > 4096 {
                    return Err(DxilError::InvalidProgram("too many DXBC temporaries"));
                }
                temps.resize(count as usize, [None; 4]);
            }
            155 if lower.is_none() => {
                let group = [take(&mut args)?, take(&mut args)?, take(&mut args)?];
                lower = Some(Lowering::new(group, bindings)?);
            }
            157 | 161 if header & 0x00ff_f800 == 0 => {
                let buffer = operand(&mut args)?.buffer()?;
                if buffer.writable() != (opcode == 157) || !declared.insert(buffer) {
                    return Err(DxilError::InvalidProgram(
                        "invalid or duplicate DXBC resource declaration",
                    ));
                }
            }
            62 => returned = true,
            119 => {
                // The current SSA barrier synchronizes execution and
                // workgroup memory only. UAV barriers require different
                // memory semantics, and a memory-only barrier must not
                // accidentally become a group-wide execution rendezvous.
                let controls = header & 0x00ff_f800;
                if !matches!(controls, 0x0800 | 0x1800) {
                    return Err(DxilError::UnsupportedInstruction(format!(
                        "DXBC sync flags {controls:#x}"
                    )));
                }
                let lower = lower.as_mut().ok_or(DxilError::InvalidProgram(
                    "DXBC compute workgroup was not declared",
                ))?;
                lower.emit(Ty::U32, SsaOp::WorkgroupBarrier);
            }
            opcode => {
                let lower = lower.as_mut().ok_or(DxilError::InvalidProgram(
                    "DXBC compute workgroup was not declared",
                ))?;
                lower_instruction(lower, &mut temps, &declared, opcode, &mut args)?;
            }
        }
        if !args.is_empty() {
            return Err(DxilError::InvalidProgram("unexpected DXBC operand data"));
        }
    }
    if !returned {
        return Err(DxilError::InvalidProgram("DXBC program has no return"));
    }
    Ok(lower
        .ok_or(DxilError::InvalidProgram(
            "DXBC compute workgroup was not declared",
        ))?
        .finish())
}

#[cfg(test)]
mod sync_tests {
    use super::*;

    fn program(sync_flags: u32) -> Vec<u8> {
        let words = [
            0x0005_0050u32,
            8,
            (4 << 24) | 155,
            1,
            1,
            1,
            (1 << 24) | sync_flags | 119,
            (1 << 24) | 62,
        ];
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn sync_rejects_unimplemented_scope_and_memory_semantics() {
        for flags in [0x0800, 0x1800] {
            assert!(compile_tokens(&program(flags), &[]).is_ok(), "{flags:#x}");
        }
        for flags in [0, 0x1000, 0x2000, 0x2800, 0x4000, 0x5800, 0x8000] {
            assert!(
                matches!(
                    compile_tokens(&program(flags), &[]),
                    Err(DxilError::UnsupportedInstruction(_))
                ),
                "{flags:#x}"
            );
        }
    }
}

fn lower_instruction(
    lower: &mut Lowering,
    temps: &mut [[Option<ValueId>; 4]],
    declared: &BTreeSet<RawBuffer>,
    opcode: u16,
    args: &mut &[u32],
) -> Result<(), DxilError> {
    let atomic = match opcode {
        173 | 180 => Some(AtomicOp::Add),
        169 | 181 => Some(AtomicOp::And),
        170 | 182 => Some(AtomicOp::Or),
        171 | 183 => Some(AtomicOp::Xor),
        184 => Some(AtomicOp::Swap),
        172 | 185 => Some(AtomicOp::CmpSwap),
        174 | 186 => Some(AtomicOp::SMax),
        175 | 187 => Some(AtomicOp::SMin),
        176 | 188 => Some(AtomicOp::UMax),
        177 | 189 => Some(AtomicOp::UMin),
        _ => None,
    };
    if let Some(op) = atomic {
        let dst = (opcode >= 180).then(|| operand(args)).transpose()?;
        let buffer = operand(args)?.buffer()?;
        if !buffer.writable() || !declared.contains(&buffer) {
            return Err(DxilError::InvalidProgram(
                "DXBC atomic requires a declared raw UAV",
            ));
        }
        let offset = operand(args)?.value(lower, temps, 0)?;
        let addr = lower.address(buffer, offset)?;
        let cmp = (op == AtomicOp::CmpSwap)
            .then(|| operand(args)?.value(lower, temps, 0))
            .transpose()?;
        let val = operand(args)?.value(lower, temps, 0)?;
        let previous = lower.emit(Ty::U32, SsaOp::BdaAtomic { op, addr, val, cmp });
        if let Some(dst) = dst {
            let reg = dst
                .index
                .filter(|&reg| dst.kind == TEMP && (reg as usize) < temps.len())
                .ok_or(DxilError::InvalidProgram(
                    "invalid DXBC atomic result register",
                ))?;
            if dst.mask.count_ones() != 1 {
                return Err(DxilError::InvalidProgram(
                    "DXBC atomic result must be scalar",
                ));
            }
            temps[reg as usize][dst.mask.trailing_zeros() as usize] = Some(previous);
        }
        return Ok(());
    }
    if !matches!(
        opcode,
        1 | 30 | 35 | 41 | 42 | 54 | 60 | 82 | 85 | 87 | 165 | 166
    ) {
        return Err(DxilError::UnsupportedInstruction(format!(
            "DXBC opcode {opcode}"
        )));
    }
    let dst = operand(args)?;
    let a = operand(args)?;
    if dst.mask == 0 {
        return Err(DxilError::InvalidProgram(
            "DXBC destination must have a write mask",
        ));
    }
    if opcode == 166 {
        let buffer = dst.buffer()?;
        if !buffer.writable() || !declared.contains(&buffer) || !matches!(dst.mask, 1 | 3 | 7 | 15)
        {
            return Err(DxilError::InvalidProgram(
                "invalid DXBC store target or component mask",
            ));
        }
        let offset = a.value(lower, temps, 0)?;
        let address = lower.address(buffer, offset)?;
        let value = operand(args)?;
        for channel in 0..dst.mask.count_ones() as u8 {
            let value = value.value(lower, temps, channel)?;
            lower.store_word(address, channel, value);
        }
        return Ok(());
    }
    let reg = dst
        .index
        .filter(|&reg| (reg as usize) < temps.len() && dst.kind == TEMP)
        .ok_or(DxilError::InvalidProgram(
            "unsupported DXBC destination register",
        ))?;
    let mut result = [None; 4];
    if opcode == 165 {
        let buffer = operand(args)?;
        let resource = buffer.buffer()?;
        if !declared.contains(&resource) {
            return Err(DxilError::InvalidProgram(
                "DXBC load from undeclared buffer",
            ));
        }
        let offset = a.value(lower, temps, 0)?;
        let address = lower.address(resource, offset)?;
        for k in 0..4 {
            if dst.mask & (1 << k) != 0 {
                result[k] = Some(lower.load_word(address, buffer.swizzle[k]));
            }
        }
    } else {
        let b = if opcode == 54 {
            None
        } else {
            Some(operand(args)?)
        };
        let c = if matches!(opcode, 35 | 82) {
            Some(operand(args)?)
        } else {
            None
        };
        for k in 0..4u8 {
            if dst.mask & (1 << k) == 0 {
                continue;
            }
            let x = a.value(lower, temps, k)?;
            let Some(b) = b else {
                result[usize::from(k)] = Some(x);
                continue;
            };
            let mut y = b.value(lower, temps, k)?;
            if matches!(opcode, 41 | 42 | 85) {
                let mask = lower.constant(31);
                y = lower.emit(Ty::U32, SsaOp::AndU32(y, mask));
            }
            let op = match opcode {
                1 => SsaOp::AndU32(x, y),
                30 => SsaOp::AddU32(x, y),
                35 | 82 => {
                    let product = lower.emit(Ty::U32, SsaOp::MulU32(x, y));
                    SsaOp::AddU32(product, c.unwrap().value(lower, temps, k)?)
                }
                41 => SsaOp::ShlU32(x, y),
                42 => SsaOp::AshrI32(x, y),
                60 => SsaOp::OrU32(x, y),
                85 => SsaOp::LshrU32(x, y),
                87 => SsaOp::XorU32(x, y),
                _ => unreachable!(),
            };
            result[usize::from(k)] = Some(lower.emit(Ty::U32, op));
        }
    }
    for (component, value) in temps[reg as usize].iter_mut().zip(result) {
        if value.is_some() {
            *component = value;
        }
    }
    Ok(())
}
