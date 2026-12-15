//! Lowers a bounded subset of DXC's disassembled compute and graphics IR.
//! DXC handles bitcode decoding. Effects and types outside this frontend's
//! contract return an error before a pipeline is created.

use std::collections::BTreeMap;

use super::{DxilError, Lowering, RawBuffer, RootBuffer};
use crate::dxil::{DxSignatureElement, DxStageSignature, DxilStage, VaryingLocations};
use crate::rdna2::{AtomicOp, CmpOp, CmpType};
use crate::ssa::{
    ExportTarget, ImageDim, SampleExt, SsaOp, Stage, StageInput, Terminator, Ty, ValueId,
};

const BAD_IR: DxilError = DxilError::InvalidProgram("malformed DXIL IR");

// SPIR-V memory scopes and semantics for DXIL `dx.op.barrier(80, mode)`.
const SPV_SCOPE_DEVICE: u32 = 1;
const SPV_SCOPE_WORKGROUP: u32 = 2;
const SPV_SEM_WORKGROUP: u32 = 0x108; // AcquireRelease | WorkgroupMemory
const SPV_SEM_UAV: u32 = 0x848; // AcquireRelease | UniformMemory (StorageBuffer) | ImageMemory
const SPV_SEM_UAV_AND_WORKGROUP: u32 = 0x948; // AcquireRelease | UniformMemory | WorkgroupMemory | ImageMemory

// DXIL `BarrierMode` bit flags:
//   bit 0 (1): SyncThreadGroup (execution barrier)
//   bit 1 (2): UAVFenceGlobal (Device-scope StorageBuffer + Image memory barrier)
//   bit 2 (4): UAVFenceThreadGroup (Workgroup-scope StorageBuffer + Image memory barrier)
//   bit 3 (8): TGSMFence (Workgroup-scope WorkgroupMemory barrier)
fn emit_dxil_barrier(lower: &mut Lowering, arg: &str) -> Result<(), DxilError> {
    let mode = arg
        .strip_prefix("i32 ")
        .and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&m| (1..=15).contains(&m))
        .ok_or_else(|| DxilError::UnsupportedInstruction(format!("DXIL barrier mode {arg}")))?;

    let sync = (mode & 1) != 0;
    let uav_global = (mode & 2) != 0;
    let uav_group = (mode & 4) != 0;
    let tgsm = (mode & 8) != 0;

    if sync {
        lower.emit(Ty::U32, SsaOp::WorkgroupBarrier);
        if uav_global {
            lower.emit(
                Ty::U32,
                SsaOp::MemoryBarrier {
                    scope: SPV_SCOPE_DEVICE,
                    semantics: SPV_SEM_UAV,
                },
            );
        } else if uav_group {
            lower.emit(
                Ty::U32,
                SsaOp::MemoryBarrier {
                    scope: SPV_SCOPE_WORKGROUP,
                    semantics: SPV_SEM_UAV,
                },
            );
        }
    } else if uav_global {
        lower.emit(
            Ty::U32,
            SsaOp::MemoryBarrier {
                scope: SPV_SCOPE_DEVICE,
                semantics: SPV_SEM_UAV,
            },
        );
        if tgsm {
            lower.emit(
                Ty::U32,
                SsaOp::MemoryBarrier {
                    scope: SPV_SCOPE_WORKGROUP,
                    semantics: SPV_SEM_WORKGROUP,
                },
            );
        }
    } else if uav_group {
        let semantics = if tgsm {
            SPV_SEM_UAV_AND_WORKGROUP
        } else {
            SPV_SEM_UAV
        };
        lower.emit(
            Ty::U32,
            SsaOp::MemoryBarrier {
                scope: SPV_SCOPE_WORKGROUP,
                semantics,
            },
        );
    } else if tgsm {
        lower.emit(
            Ty::U32,
            SsaOp::MemoryBarrier {
                scope: SPV_SCOPE_WORKGROUP,
                semantics: SPV_SEM_WORKGROUP,
            },
        );
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Value {
    Word(ValueId),
    Float(ValueId),
    Bool(ValueId),
    Handle(RawBuffer),
    Texture { slot: u32, dim: ImageDim },
    Sampler,
    LdsPtr(ValueId),
    Load([Option<ValueId>; 4]),
    LoadF32([Option<ValueId>; 4]),
}

#[derive(Clone, Copy)]
enum ResourceDesc {
    Buffer(RawBuffer),
    Texture { slot: u32, dim: ImageDim },
    Sampler,
}

pub(crate) fn compile_ir(text: &str, bindings: &[RootBuffer]) -> Result<Vec<u32>, DxilError> {
    let group = text
        .lines()
        .find_map(|line| {
            let dims = line
                .trim()
                .strip_prefix("; NumThreads=(")?
                .strip_suffix(')')?;
            let vals: Vec<_> = dims
                .split(',')
                .map(|dim| dim.trim().parse::<u32>())
                .collect::<Result<_, _>>()
                .ok()?;
            vals.try_into().ok()
        })
        .or_else(|| text.contains("lib_").then_some([1, 1, 1]))
        .ok_or(BAD_IR)?;
    let blocks = entry_blocks(text)?;
    let resources = resources(text)?;
    let mut uses = BTreeMap::<&str, u8>::new();
    // Load only the components that LLVM actually extracts. Lower them at the
    // load instruction, so a store before an extract cannot change a read.
    for (_, lines) in &blocks {
        for line in lines {
            if let Some((_, operation)) = line.split_once(" = ")
                && operation.starts_with("extractvalue ")
            {
                let (name, index) = extract(operation)?;
                *uses.entry(name).or_default() |= 1 << index;
            }
        }
    }
    let mut lower = Lowering::new(group, bindings)?;
    let mut block_ids = BTreeMap::<&str, usize>::new();
    for (idx, (label, _)) in blocks.iter().enumerate() {
        let id = if idx == 0 { 0 } else { lower.new_block() };
        block_ids.insert(*label, id);
    }
    let mut values = BTreeMap::new();
    let mut pending_phis: Vec<(usize, usize, &str, Vec<(&str, &str)>)> = Vec::new();
    for (idx, (_, lines)) in blocks.iter().enumerate() {
        let cur_block = idx;
        lower.set_block(cur_block);
        let default_merge = if idx + 1 < blocks.len() {
            idx + 1
        } else {
            cur_block
        };
        for &line in lines {
            if line == "ret void" {
                lower.set_terminator(Terminator::Return);
                continue;
            }
            if let Some(rest) = line.strip_prefix("br ") {
                lower_branch(&mut lower, &values, &block_ids, default_merge, rest)?;
                continue;
            }
            let (dst, operation) = line
                .split_once(" = ")
                .map_or((None, line), |(dst, op)| (Some(dst), op));
            let val = if let Some(rest) = operation.strip_prefix("phi ") {
                let (ty_str, incoming) = parse_phi(rest)?;
                let (ssa_ty, val_ctor): (Ty, fn(ValueId) -> Value) = match ty_str {
                    "i32" => (Ty::U32, Value::Word),
                    "float" => (Ty::F32, Value::Float),
                    "i1" => (Ty::Bool, Value::Bool),
                    _ => return Err(BAD_IR),
                };
                let inst_idx = lower.module.blocks[cur_block].insts.len();
                let vid = lower.emit(
                    ssa_ty,
                    SsaOp::Phi {
                        incoming: Vec::new(),
                    },
                );
                pending_phis.push((cur_block, inst_idx, ty_str, incoming));
                Some(val_ctor(vid))
            } else if operation.starts_with("call ") {
                call(&mut lower, &values, &resources, &uses, dst, operation)?
            } else if operation.starts_with("extractvalue ") {
                Some(lower_extract(&values, operation)?)
            } else if let Some(val) = try_lds_op(&mut lower, &values, operation)? {
                val
            } else if let Some(val) = try_scalar_op(&mut lower, &values, operation)? {
                Some(val)
            } else {
                Some(Value::Word(arithmetic(&mut lower, &values, operation)?))
            };
            match (dst, val) {
                (Some(dst), Some(val)) if dst.starts_with('%') && !values.contains_key(dst) => {
                    values.insert(dst, val);
                }
                (None, None) => {}
                _ => return Err(BAD_IR),
            }
        }
    }
    patch_phis(&mut lower, &values, &block_ids, pending_phis)?;
    Ok(lower.finish())
}

fn entry_blocks(text: &str) -> Result<Vec<(&str, Vec<&str>)>, DxilError> {
    let entry = text
        .lines()
        .find_map(|line| line.trim().strip_prefix("; EntryFunctionName: "))
        .filter(|name| !name.is_empty())
        .ok_or(BAD_IR)?;
    let entry = format!("define void @{entry}() {{");
    let lines: Vec<_> = text
        .lines()
        .skip_while(|line| line.trim() != entry)
        .skip(1)
        .take_while(|line| line.trim() != "}")
        .map(|line| line.split(';').next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .collect();
    if lines.is_empty() {
        return Err(BAD_IR);
    }
    let mut blocks: Vec<(&str, Vec<&str>)> = Vec::new();
    let mut cur_label = "entry";
    let mut cur_insts: Vec<&str> = Vec::new();
    for line in lines {
        if let Some(label) = line.strip_suffix(':') {
            if !cur_insts.is_empty() || !blocks.is_empty() {
                blocks.push((cur_label, std::mem::take(&mut cur_insts)));
            }
            cur_label = label;
        } else {
            cur_insts.push(line);
        }
    }
    blocks.push((cur_label, cur_insts));
    if blocks.iter().all(|(_, b)| b.last() != Some(&"ret void")) {
        return Err(DxilError::UnsupportedInstruction(
            "DXIL entry without ret void".into(),
        ));
    }
    Ok(blocks)
}

fn lower_branch(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    block_ids: &BTreeMap<&str, usize>,
    default_merge: usize,
    rest: &str,
) -> Result<(), DxilError> {
    if let Some(target) = rest.strip_prefix("label %") {
        let &blk = block_ids.get(target.trim()).ok_or(BAD_IR)?;
        lower.set_terminator(Terminator::Branch(blk));
        return Ok(());
    }
    let rest = rest.strip_prefix("i1 ").ok_or(BAD_IR)?;
    let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
    let [cond_str, t_str, f_str] = parts.as_slice() else {
        return Err(BAD_IR);
    };
    let cond = match values.get(*cond_str) {
        Some(Value::Bool(v)) => *v,
        _ => return Err(BAD_IR),
    };
    let t_lbl = t_str.strip_prefix("label %").ok_or(BAD_IR)?;
    let f_lbl = f_str.strip_prefix("label %").ok_or(BAD_IR)?;
    let &true_block = block_ids.get(t_lbl).ok_or(BAD_IR)?;
    let &false_block = block_ids.get(f_lbl).ok_or(BAD_IR)?;
    let merge_block = default_merge.max(true_block).max(false_block);
    lower.set_terminator(Terminator::BranchCond {
        cond,
        true_block,
        false_block,
        merge_block,
    });
    Ok(())
}

fn parse_phi(rest: &str) -> Result<(&str, Vec<(&str, &str)>), DxilError> {
    let (ty, pairs_str) = rest.split_once(' ').ok_or(BAD_IR)?;
    let mut incoming = Vec::new();
    for chunk in pairs_str.split("],") {
        let chunk = chunk
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .trim();
        let (val, lbl) = chunk.split_once(',').ok_or(BAD_IR)?;
        let lbl = lbl.trim().strip_prefix('%').ok_or(BAD_IR)?;
        incoming.push((val.trim(), lbl));
    }
    if incoming.is_empty() {
        return Err(BAD_IR);
    }
    Ok((ty, incoming))
}

fn patch_phis(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    block_ids: &BTreeMap<&str, usize>,
    pending: Vec<(usize, usize, &str, Vec<(&str, &str)>)>,
) -> Result<(), DxilError> {
    for (blk, inst_idx, ty_str, incoming) in pending {
        let mut resolved = Vec::with_capacity(incoming.len());
        for (val_str, pred_lbl) in incoming {
            let &pred_blk = block_ids.get(pred_lbl).ok_or(BAD_IR)?;
            lower.set_block(pred_blk);
            let vid = match ty_str {
                "i32" => word(lower, values, val_str)?,
                "float" => float(lower, values, val_str)?,
                "i1" => match val_str {
                    "true" => lower.emit(Ty::Bool, SsaOp::ConstBool(true)),
                    "false" => lower.emit(Ty::Bool, SsaOp::ConstBool(false)),
                    _ => match values.get(val_str) {
                        Some(Value::Bool(v)) => *v,
                        _ => return Err(BAD_IR),
                    },
                },
                _ => return Err(BAD_IR),
            };
            resolved.push((pred_blk, vid));
        }
        lower.module.blocks[blk].insts[inst_idx].op = SsaOp::Phi { incoming: resolved };
    }
    Ok(())
}

fn try_scalar_op(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    op: &str,
) -> Result<Option<Value>, DxilError> {
    let Some((operator, operands)) = op.split_once(' ') else {
        return Ok(None);
    };
    let operands = operands.strip_prefix("fast ").unwrap_or(operands);
    let val = match operator {
        "trunc" => {
            let src = operands
                .strip_prefix("i32 ")
                .and_then(|v| v.strip_suffix(" to i1"))
                .ok_or(BAD_IR)?;
            let src = word(lower, values, src)?;
            let one = lower.constant(1);
            let bit = lower.emit(Ty::U32, SsaOp::AndU32(src, one));
            Value::Bool(lower.emit(
                Ty::Bool,
                SsaOp::Cmp {
                    op: CmpOp::Eq,
                    ty: CmpType::U32,
                    a: bit,
                    b: one,
                },
            ))
        }
        "icmp" => integer_comparison(lower, values, operands)?,
        "select" => scalar_select(lower, values, operands)?,
        "zext" | "sext" => {
            let condition = operands
                .strip_prefix("i1 ")
                .and_then(|v| v.strip_suffix(" to i32"))
                .ok_or(BAD_IR)?;
            let on = lower.constant(if operator == "sext" { u32::MAX } else { 1 });
            let off = lower.constant(0);
            Value::Word(select_bits(lower, values, condition, on, off)?)
        }
        "fadd" | "fsub" | "fmul" | "fdiv" => {
            let (lhs, rhs) = operands
                .strip_prefix("float ")
                .and_then(|o| o.split_once(','))
                .ok_or(BAD_IR)?;
            let lhs = float(lower, values, lhs)?;
            let rhs = float(lower, values, rhs)?;
            let ssa_op = match operator {
                "fadd" => SsaOp::AddF32(lhs, rhs),
                "fsub" => SsaOp::SubF32(lhs, rhs),
                "fmul" => SsaOp::MulF32(lhs, rhs),
                _ => SsaOp::Alu {
                    op: crate::alu::AluOp::FDiv,
                    args: vec![lhs, rhs],
                },
            };
            Value::Float(lower.emit(Ty::F32, ssa_op))
        }
        _ => return Ok(None),
    };
    Ok(Some(val))
}

pub(crate) fn compile_graphics(
    text: &str,
    signature: &DxStageSignature,
    varying_locations: &VaryingLocations,
    bindings: &[RootBuffer],
) -> Result<Vec<u32>, DxilError> {
    let mut lower = Lowering::new([1, 1, 1], bindings)?;
    let resources = resources(text)?;
    lower.module.stage = match signature.stage {
        DxilStage::Vertex => Stage::Vertex,
        DxilStage::Pixel => Stage::Pixel,
        DxilStage::Hull => Stage::TessControl,
        DxilStage::Domain => Stage::TessEval,
        DxilStage::Geometry => Stage::Geometry,
        DxilStage::Mesh => Stage::Mesh,
        DxilStage::Amplification => Stage::Task,
        stage => return Err(DxilError::UnsupportedStage(stage)),
    };
    let unsupported_signature =
        || DxilError::UnsupportedInstruction("DXIL graphics signature".into());
    let mut inputs = BTreeMap::new();
    for (id, (element, interpolation)) in signature_elements(text, &signature.inputs, 0)? {
        let input = match (
            signature.stage,
            element.semantic_name.to_ascii_uppercase().as_str(),
        ) {
            (DxilStage::Vertex, "SV_VERTEXID") => StageInput::VertexIndex,
            (DxilStage::Vertex, "SV_INSTANCEID") => StageInput::InstanceIndex,
            (DxilStage::Pixel, "SV_POSITION") => StageInput::FragCoord(0),
            (DxilStage::Pixel, "SV_ISFRONTFACE") => StageInput::FrontFacing,
            (DxilStage::Pixel, "SV_SAMPLEINDEX") => StageInput::RawSampleId,
            (_, "SV_PRIMITIVEID") => StageInput::PrimitiveId,
            (DxilStage::Domain, "SV_DOMAINLOCATION") => StageInput::TessCoord(0),
            (
                DxilStage::Hull | DxilStage::Geometry,
                "SV_OUTPUTCONTROLPOINTID" | "SV_GSINSTANCEID",
            ) => StageInput::InvocationId,
            (DxilStage::Pixel, _)
                if element.system_value == 0
                    && matches!(element.component_type, 1..=3 | 7..=9)
                    && element.register < 32
                    && matches!(interpolation, 1..=7) =>
            {
                StageInput::Attr {
                    loc: *varying_locations
                        .get(&(element.register, element.mask))
                        .ok_or(BAD_IR)?,
                    chan: 0,
                    flat: interpolation == 1 || !matches!(element.component_type, 3 | 8),
                }
            }
            _ => return Err(unsupported_signature()),
        };
        inputs.insert(id, (input, relative_mask(element.mask)));
    }
    let allow_patch_or_prim = matches!(
        signature.stage,
        DxilStage::Hull | DxilStage::Domain | DxilStage::Mesh | DxilStage::Amplification
    );
    if (signature.outputs.is_empty() && !allow_patch_or_prim)
        || (!signature.patch_constants_or_primitives.is_empty() && !allow_patch_or_prim)
    {
        return Err(unsupported_signature());
    }
    let mut targets = BTreeMap::new();
    let mut exports = BTreeMap::new();
    for (id, (output, _)) in signature_elements(text, &signature.outputs, 1)? {
        let target = match (
            signature.stage,
            output.semantic_name.to_ascii_uppercase().as_str(),
        ) {
            (
                DxilStage::Vertex | DxilStage::Domain | DxilStage::Geometry | DxilStage::Mesh,
                "SV_POSITION",
            ) if output.mask == 0xf => ExportTarget::Position,
            (DxilStage::Hull, "SV_TESSFACTOR") => {
                ExportTarget::TessFactor(output.semantic_index as u8)
            }
            (DxilStage::Hull, "SV_INSIDETESSFACTOR") => {
                ExportTarget::TessFactor(4 + output.semantic_index as u8)
            }
            (DxilStage::Vertex, _)
                if output.system_value == 0
                    && matches!(output.component_type, 1..=3 | 7..=9)
                    && output.register < 32 =>
            {
                ExportTarget::Param(
                    *varying_locations
                        .get(&(output.register, output.mask))
                        .ok_or(BAD_IR)?,
                )
            }
            (DxilStage::Pixel, "SV_TARGET") if output.semantic_index < 8 && output.mask == 0xf => {
                ExportTarget::Mrt(output.semantic_index as u8)
            }
            (DxilStage::Pixel, "SV_DEPTH") if output.mask == 1 => ExportTarget::Depth,
            _ => return Err(unsupported_signature()),
        };
        let mask = relative_mask(output.mask);
        if exports.insert(target, (mask, [None; 4])).is_some() {
            return Err(unsupported_signature());
        }
        targets.insert(id, (target, mask));
    }

    let blocks = entry_blocks(text)?;
    let mut uses = BTreeMap::<&str, u8>::new();
    for (_, lines) in &blocks {
        for line in lines {
            if let Some((_, operation)) = line.split_once(" = ")
                && operation.starts_with("extractvalue ")
            {
                let (name, index) = extract(operation)?;
                *uses.entry(name).or_default() |= 1 << index;
            }
        }
    }
    let mut block_ids = BTreeMap::<&str, usize>::new();
    for (idx, (label, _)) in blocks.iter().enumerate() {
        let id = if idx == 0 { 0 } else { lower.new_block() };
        block_ids.insert(*label, id);
    }
    let mut values = BTreeMap::new();
    let mut pending_phis: Vec<(usize, usize, &str, Vec<(&str, &str)>)> = Vec::new();
    for (idx, (_, lines)) in blocks.iter().enumerate() {
        let cur_block = idx;
        lower.set_block(cur_block);
        let default_merge = if idx + 1 < blocks.len() {
            idx + 1
        } else {
            cur_block
        };
        for &line in lines {
            if line == "ret void" {
                lower.set_terminator(Terminator::Return);
                continue;
            }
            if let Some(rest) = line.strip_prefix("br ") {
                lower_branch(&mut lower, &values, &block_ids, default_merge, rest)?;
                continue;
            }
            let (dst, operation) = line
                .split_once(" = ")
                .map_or((None, line), |(dst, operation)| (Some(dst), operation));
            let value = match operation {
                op if op.starts_with("phi ") => {
                    let rest = op.strip_prefix("phi ").unwrap();
                    let (ty_str, incoming) = parse_phi(rest)?;
                    let (ssa_ty, val_ctor): (Ty, fn(ValueId) -> Value) = match ty_str {
                        "i32" => (Ty::U32, Value::Word),
                        "float" => (Ty::F32, Value::Float),
                        "i1" => (Ty::Bool, Value::Bool),
                        _ => return Err(BAD_IR),
                    };
                    let inst_idx = lower.module.blocks[cur_block].insts.len();
                    let vid = lower.emit(
                        ssa_ty,
                        SsaOp::Phi {
                            incoming: Vec::new(),
                        },
                    );
                    pending_phis.push((cur_block, inst_idx, ty_str, incoming));
                    Some(val_ctor(vid))
                }
                op if op.starts_with("call ") => {
                    let (name, args) = call_args(op)?;
                    match (name, args.as_slice()) {
                        ("dx.op.sampleIndex.i32", ["i32 90"])
                            if signature.stage == DxilStage::Pixel =>
                        {
                            Some(Value::Word(
                                lower.emit(Ty::U32, SsaOp::StageInput(StageInput::RawSampleId)),
                            ))
                        }
                        ("dx.op.primitiveID.i32", ["i32 108"]) => Some(Value::Word(
                            lower.emit(Ty::U32, SsaOp::StageInput(StageInput::PrimitiveId)),
                        )),
                        ("dx.op.domainLocation.f32", ["i32 105", comp]) => {
                            let c = signature_channel(comp)?;
                            let bits = lower
                                .emit(Ty::U32, SsaOp::StageInput(StageInput::TessCoord(c as u8)));
                            Some(Value::Float(
                                lower.emit(Ty::F32, SsaOp::BitcastU32ToF32(bits)),
                            ))
                        }
                        ("dx.op.outputControlPointID.i32", ["i32 107"])
                        | ("dx.op.gsInstanceID.i32", ["i32 109"]) => Some(Value::Word(
                            lower.emit(Ty::U32, SsaOp::StageInput(StageInput::InvocationId)),
                        )),
                        ("dx.op.emitStream", ["i32 97", _]) => {
                            lower.emit(Ty::U32, SsaOp::EmitVertex);
                            None
                        }
                        ("dx.op.cutStream", ["i32 98", _]) => {
                            lower.emit(Ty::U32, SsaOp::EndPrimitive);
                            None
                        }
                        ("dx.op.emitThenCutStream", ["i32 99", _]) => {
                            lower.emit(Ty::U32, SsaOp::EmitVertex);
                            lower.emit(Ty::U32, SsaOp::EndPrimitive);
                            None
                        }
                        ("dx.op.barrier", ["i32 80", mode]) => {
                            emit_dxil_barrier(&mut lower, mode)?;
                            None
                        }
                        ("dx.op.setMeshOutputCounts", ["i32 168", verts, prims]) => {
                            let v = word(
                                &mut lower,
                                &values,
                                verts.strip_prefix("i32 ").ok_or(BAD_IR)?,
                            )?;
                            let p = word(
                                &mut lower,
                                &values,
                                prims.strip_prefix("i32 ").ok_or(BAD_IR)?,
                            )?;
                            lower.emit(
                                Ty::U32,
                                SsaOp::SetMeshOutputs {
                                    vertices: v,
                                    primitives: p,
                                },
                            );
                            None
                        }
                        ("dx.op.dispatchMesh", ["i32 173", x, y, z, _]) => {
                            let xv =
                                word(&mut lower, &values, x.strip_prefix("i32 ").ok_or(BAD_IR)?)?;
                            let yv =
                                word(&mut lower, &values, y.strip_prefix("i32 ").ok_or(BAD_IR)?)?;
                            let zv =
                                word(&mut lower, &values, z.strip_prefix("i32 ").ok_or(BAD_IR)?)?;
                            lower.emit(
                                Ty::U32,
                                SsaOp::TaskCounts {
                                    x: xv,
                                    y: yv,
                                    z: zv,
                                },
                            );
                            None
                        }
                        ("dx.op.loadInput.i32", ["i32 4", id, row, channel, "i32 undef"]) => {
                            let row_off = signature_number(row)? as u8;
                            let channel = signature_channel(channel)?;
                            let Some((input, mask)) = inputs.get(&signature_number(id)?).copied()
                            else {
                                return Err(unsupported_signature());
                            };
                            if mask & (1 << channel) == 0 {
                                return Err(unsupported_signature());
                            }
                            let input = match input {
                                kind @ (StageInput::VertexIndex
                                | StageInput::InstanceIndex
                                | StageInput::FrontFacing
                                | StageInput::RawSampleId
                                | StageInput::PrimitiveId
                                | StageInput::InvocationId)
                                    if channel == 0 && row_off == 0 =>
                                {
                                    kind
                                }
                                StageInput::Attr { loc, flat, .. } => {
                                    let rloc = loc.saturating_add(row_off);
                                    lower.module.inputs.insert(rloc, flat);
                                    StageInput::Attr {
                                        loc: rloc,
                                        flat,
                                        chan: channel as u8,
                                    }
                                }
                                _ => return Err(unsupported_signature()),
                            };
                            Some(Value::Word(lower.emit(Ty::U32, SsaOp::StageInput(input))))
                        }
                        ("dx.op.loadInput.f32", ["i32 4", id, row, channel, "i32 undef"]) => {
                            let row_off = signature_number(row)? as u8;
                            let channel = signature_channel(channel)?;
                            let Some((input, mask)) = inputs.get(&signature_number(id)?).copied()
                            else {
                                return Err(unsupported_signature());
                            };
                            if mask & (1 << channel) == 0 {
                                return Err(unsupported_signature());
                            }
                            let input = match input {
                                StageInput::FragCoord(_) => StageInput::FragCoord(channel as u8),
                                StageInput::TessCoord(_) => StageInput::TessCoord(channel as u8),
                                StageInput::Attr { loc, flat, .. } => {
                                    let rloc = loc.saturating_add(row_off);
                                    lower.module.inputs.insert(rloc, flat);
                                    StageInput::Attr {
                                        loc: rloc,
                                        flat,
                                        chan: channel as u8,
                                    }
                                }
                                _ => return Err(unsupported_signature()),
                            };
                            let bits = lower.emit(Ty::U32, SsaOp::StageInput(input));
                            Some(Value::Float(
                                lower.emit(Ty::F32, SsaOp::BitcastU32ToF32(bits)),
                            ))
                        }
                        ("dx.op.storeOutput.i32", ["i32 5", id, row, channel, source]) => {
                            let row_off = signature_number(row)? as u8;
                            let channel = signature_channel(channel)?;
                            let &(base_target, mask) =
                                targets.get(&signature_number(id)?).ok_or(BAD_IR)?;
                            let target = offset_export_target(base_target, row_off);
                            let (_, channels) = exports.entry(target).or_insert((mask, [None; 4]));
                            if mask & (1 << channel) == 0 || channels[channel].is_some() {
                                return Err(unsupported_signature());
                            }
                            let source = source.strip_prefix("i32 ").ok_or(BAD_IR)?;
                            let value = word(&mut lower, &values, source)?;
                            channels[channel] = Some(value);
                            None
                        }
                        ("dx.op.storeOutput.f32", ["i32 5", id, row, channel, source]) => {
                            let row_off = signature_number(row)? as u8;
                            let channel = signature_channel(channel)?;
                            let &(base_target, mask) =
                                targets.get(&signature_number(id)?).ok_or(BAD_IR)?;
                            let target = offset_export_target(base_target, row_off);
                            let (_, channels) = exports.entry(target).or_insert((mask, [None; 4]));
                            if mask & (1 << channel) == 0 || channels[channel].is_some() {
                                return Err(unsupported_signature());
                            }
                            let source = source.strip_prefix("float ").ok_or(BAD_IR)?;
                            let value = float(&mut lower, &values, source)?;
                            channels[channel] =
                                Some(lower.emit(Ty::U32, SsaOp::BitcastF32ToU32(value)));
                            None
                        }
                        _ => call(&mut lower, &values, &resources, &uses, dst, op)?,
                    }
                }
                op if op.starts_with("extractvalue ") => Some(lower_extract(&values, op)?),
                op => {
                    if let Some(lds_val) = try_lds_op(&mut lower, &values, op)? {
                        lds_val
                    } else {
                        let (operator, operands) = op.split_once(' ').ok_or(BAD_IR)?;
                        let operands = operands.strip_prefix("fast ").unwrap_or(operands);
                        let value = match operator {
                            "trunc" => {
                                let src = operands
                                    .strip_prefix("i32 ")
                                    .and_then(|value| value.strip_suffix(" to i1"))
                                    .ok_or(BAD_IR)?;
                                let src = word(&mut lower, &values, src)?;
                                let one = lower.constant(1);
                                let bit = lower.emit(Ty::U32, SsaOp::AndU32(src, one));
                                Value::Bool(lower.emit(
                                    Ty::Bool,
                                    SsaOp::Cmp {
                                        op: CmpOp::Eq,
                                        ty: CmpType::U32,
                                        a: bit,
                                        b: one,
                                    },
                                ))
                            }
                            "icmp" => integer_comparison(&mut lower, &values, operands)?,
                            "select" => scalar_select(&mut lower, &values, operands)?,
                            "zext" | "sext" => {
                                let condition = operands
                                    .strip_prefix("i1 ")
                                    .and_then(|v| v.strip_suffix(" to i32"))
                                    .ok_or(BAD_IR)?;
                                let on =
                                    lower.constant(if operator == "sext" { u32::MAX } else { 1 });
                                let off = lower.constant(0);
                                Value::Word(select_bits(&mut lower, &values, condition, on, off)?)
                            }
                            "fadd" | "fsub" | "fmul" | "fdiv" => {
                                let (lhs, rhs) = operands
                                    .strip_prefix("float ")
                                    .and_then(|operands| operands.split_once(','))
                                    .ok_or(BAD_IR)?;
                                let lhs = float(&mut lower, &values, lhs)?;
                                let rhs = float(&mut lower, &values, rhs)?;
                                let op = match operator {
                                    "fadd" => SsaOp::AddF32(lhs, rhs),
                                    "fsub" => SsaOp::SubF32(lhs, rhs),
                                    "fmul" => SsaOp::MulF32(lhs, rhs),
                                    _ => SsaOp::Alu {
                                        op: crate::alu::AluOp::FDiv,
                                        args: vec![lhs, rhs],
                                    },
                                };
                                Value::Float(lower.emit(Ty::F32, op))
                            }
                            "uitofp" | "sitofp" => {
                                let operand = operands.strip_suffix(" to float").ok_or(BAD_IR)?;
                                let value = if let Some(condition) = operand.strip_prefix("i1 ") {
                                    let on = lower.constant(if operator == "sitofp" {
                                        u32::MAX
                                    } else {
                                        1
                                    });
                                    let off = lower.constant(0);
                                    select_bits(&mut lower, &values, condition, on, off)?
                                } else {
                                    word(
                                        &mut lower,
                                        &values,
                                        operand.strip_prefix("i32 ").ok_or(BAD_IR)?,
                                    )?
                                };
                                let op = if operator == "uitofp" {
                                    SsaOp::CvtF32U32(value)
                                } else {
                                    SsaOp::CvtF32I32(value)
                                };
                                Value::Float(lower.emit(Ty::F32, op))
                            }
                            _ => Value::Word(arithmetic(&mut lower, &values, op)?),
                        };
                        Some(value)
                    }
                }
            };
            match (dst, value) {
                (Some(dst), Some(value)) if dst.starts_with('%') && !values.contains_key(dst) => {
                    values.insert(dst, value);
                }
                (None, None) => {}
                _ => return Err(BAD_IR),
            }
        }
    }
    patch_phis(&mut lower, &values, &block_ids, pending_phis)?;
    lower.set_block(blocks.len().saturating_sub(1));
    for (target, (mask, channels)) in exports {
        let first = channels[0].ok_or_else(&unsupported_signature)?;
        let values = if target == ExportTarget::Depth {
            [first; 4]
        } else {
            let mut values = [first; 4];
            for (channel, value) in values.iter_mut().enumerate().skip(1) {
                *value = if mask & (1 << channel) != 0 {
                    channels[channel].ok_or_else(&unsupported_signature)?
                } else {
                    // SPIR-V parameter interfaces use vec4. The linker prohibits
                    // consumers from reading lanes outside the DXIL producer mask.
                    lower.emit(Ty::U32, SsaOp::ConstU32(0))
                };
            }
            values
        };
        lower.emit(Ty::U32, SsaOp::Export { target, values });
    }
    Ok(lower.finish())
}

fn offset_export_target(target: ExportTarget, row_off: u8) -> ExportTarget {
    if row_off == 0 {
        return target;
    }
    match target {
        ExportTarget::Param(loc) => ExportTarget::Param(loc.saturating_add(row_off)),
        ExportTarget::Mrt(idx) => ExportTarget::Mrt(idx.saturating_add(row_off)),
        ExportTarget::TessFactor(idx) => ExportTarget::TessFactor(idx.saturating_add(row_off)),
        other => other,
    }
}

fn integer_comparison(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    operands: &str,
) -> Result<Value, DxilError> {
    let (predicate, operands) = operands.split_once(" i32 ").ok_or(BAD_IR)?;
    let (a, b) = operands.split_once(',').ok_or(BAD_IR)?;
    let a = word(lower, values, a.trim())?;
    let b = word(lower, values, b.trim())?;
    let ty = if predicate.starts_with('s') {
        CmpType::I32
    } else {
        CmpType::U32
    };
    let op = match predicate {
        "eq" => CmpOp::Eq,
        "ne" => CmpOp::Ne,
        "slt" | "ult" => CmpOp::Lt,
        "sle" | "ule" => CmpOp::Le,
        "sgt" | "ugt" => CmpOp::Gt,
        "sge" | "uge" => CmpOp::Ge,
        _ => return Err(BAD_IR),
    };
    Ok(Value::Bool(
        lower.emit(Ty::Bool, SsaOp::Cmp { op, ty, a, b }),
    ))
}

fn scalar_select(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    operands: &str,
) -> Result<Value, DxilError> {
    let mut fields = operands.split(',').map(str::trim);
    let cond = fields
        .next()
        .and_then(|v| v.strip_prefix("i1 "))
        .ok_or(BAD_IR)?;
    let t = fields.next().ok_or(BAD_IR)?;
    let f = fields.next().ok_or(BAD_IR)?;
    if fields.next().is_some() {
        return Err(BAD_IR);
    }
    if let (Some(t), Some(f)) = (t.strip_prefix("float "), f.strip_prefix("float ")) {
        let t = float(lower, values, t)?;
        let f = float(lower, values, f)?;
        let bits_t = lower.emit(Ty::U32, SsaOp::BitcastF32ToU32(t));
        let bits_f = lower.emit(Ty::U32, SsaOp::BitcastF32ToU32(f));
        let bits = select_bits(lower, values, cond, bits_t, bits_f)?;
        Ok(Value::Float(
            lower.emit(Ty::F32, SsaOp::BitcastU32ToF32(bits)),
        ))
    } else {
        let t = word(lower, values, t.strip_prefix("i32 ").ok_or(BAD_IR)?)?;
        let f = word(lower, values, f.strip_prefix("i32 ").ok_or(BAD_IR)?)?;
        Ok(Value::Word(select_bits(lower, values, cond, t, f)?))
    }
}

fn select_bits(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    condition: &str,
    t: ValueId,
    f: ValueId,
) -> Result<ValueId, DxilError> {
    match condition {
        "true" => Ok(t),
        "false" => Ok(f),
        _ => match values.get(condition) {
            Some(&Value::Bool(cond)) => Ok(lower.emit(Ty::U32, SsaOp::SelectU32 { cond, t, f })),
            _ => Err(BAD_IR),
        },
    }
}

fn signature_number(operand: &str) -> Result<u32, DxilError> {
    operand
        .strip_prefix("i32 ")
        .and_then(|value| value.parse().ok())
        .ok_or(BAD_IR)
}

fn relative_mask(mask: u8) -> u8 {
    // DXIL instruction columns are relative to their signature element.
    ((1u16 << mask.count_ones()) - 1) as u8
}

/// DXIL instructions refer to LLVM signature IDs, which may be ordered
/// differently from the container rows sorted by register.
fn signature_elements<'a>(
    text: &str,
    elements: &'a [DxSignatureElement],
    list: usize,
) -> Result<BTreeMap<u32, (&'a DxSignatureElement, u8)>, DxilError> {
    let metadata: BTreeMap<_, _> = text
        .lines()
        .filter_map(|line| {
            let (key, value) = line.trim().split_once(" = !{")?;
            Some((key, value.strip_suffix('}')?))
        })
        .collect();
    let fields = |key| -> Result<Vec<&str>, DxilError> {
        let value = metadata.get(key).copied().ok_or(BAD_IR)?;
        Ok(value.split(',').map(str::trim).collect())
    };
    let entries = fields("!dx.entryPoints")?;
    let [entry] = entries.as_slice() else {
        return Err(BAD_IR);
    };
    let entry = fields(entry)?;
    let signature = fields(entry.get(2).ok_or(BAD_IR)?)?;
    let list = signature.get(list).ok_or(BAD_IR)?;
    if *list == "null" && elements.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut mapped = BTreeMap::<u32, (&DxSignatureElement, u8)>::new();
    let mut matched_elements = 0usize;
    for node in fields(list)? {
        let fields_for_element = fields(node)?;
        if fields_for_element.len() < 10 {
            return Err(DxilError::UnsupportedInstruction(
                "DXIL multirow signature or metadata layout".into(),
            ));
        }
        let id = fields_for_element[0];
        let name = fields_for_element[1];
        let index = fields_for_element[4];
        let interpolation = fields_for_element[5];
        let rows = fields_for_element[6];
        let cols = fields_for_element[7];
        let row = fields_for_element[8];
        let column = fields_for_element[9];
        let row_count = signature_number(rows)?;
        if row_count < 1 {
            return Err(BAD_IR);
        }
        let id = signature_number(id)?;
        let interpolation = interpolation
            .strip_prefix("i8 ")
            .and_then(|value| value.parse().ok())
            .ok_or(BAD_IR)?;
        let name = name
            .strip_prefix("!\"")
            .and_then(|s| s.strip_suffix('"'))
            .ok_or(BAD_IR)?;
        let index_fields = fields(index)?;
        if index_fields.is_empty() {
            return Err(BAD_IR);
        }
        let mut indices = Vec::with_capacity(index_fields.len());
        for idx_str in index_fields {
            indices.push(signature_number(idx_str)?);
        }
        let cols: u32 = cols
            .strip_prefix("i8 ")
            .and_then(|s| s.parse().ok())
            .filter(|n| (1..=4).contains(n))
            .ok_or(BAD_IR)?;
        let (register, column) = if row == "i32 -1" && column == "i8 -1" {
            (u32::MAX, 0)
        } else {
            let column: u32 = column
                .strip_prefix("i8 ")
                .and_then(|value| value.parse().ok())
                .filter(|&col| col < 4)
                .ok_or(BAD_IR)?;
            (signature_number(row)?, column)
        };
        if column + cols > 4 {
            return Err(BAD_IR);
        }
        let mask = ((1 << cols) - 1) << column;
        let primary_index = indices[0];
        let mut candidates = elements.iter().filter(|element| {
            element.stream == 0
                && element.semantic_name.eq_ignore_ascii_case(name)
                && element.semantic_index == primary_index
                && element.register == register
                && u32::from(element.mask) == mask
        });
        let element = candidates.next().ok_or(BAD_IR)?;
        if candidates.next().is_some()
            || mapped
                .values()
                .any(|(previous, _)| std::ptr::eq(*previous, element))
            || mapped.insert(id, (element, interpolation)).is_some()
        {
            return Err(BAD_IR);
        }
        matched_elements += 1;
        // For multi-row signatures, also account for additional rows in the container.
        for r in 1..row_count {
            let row_idx = indices
                .get(r as usize)
                .copied()
                .unwrap_or(primary_index + r);
            let row_reg = if register == u32::MAX {
                u32::MAX
            } else {
                register.saturating_add(r)
            };
            if elements.iter().any(|e| {
                e.stream == 0
                    && e.semantic_name.eq_ignore_ascii_case(name)
                    && e.semantic_index == row_idx
                    && e.register == row_reg
                    && u32::from(e.mask) == mask
            }) {
                matched_elements += 1;
            }
        }
    }
    if matched_elements != elements.len() {
        return Err(BAD_IR);
    }
    Ok(mapped)
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod signature_tests {
    use super::*;

    #[test]
    fn dxil_signature_ids_are_checked_against_container_rows() {
        let ir = r#"
!dx.entryPoints = !{!0}
!0 = !{void ()* @main, !"main", !1, null, null}
!1 = !{null, !2, null}
!2 = !{!3}
!3 = !{i32 7, !"SV_Target", i8 9, i8 16, !4, i8 0, i32 1, i8 4, i32 2, i8 0, null}
!4 = !{i32 2}
"#;
        let mut output = DxSignatureElement {
            semantic_name: "SV_Target".into(),
            semantic_index: 2,
            stream: 0,
            system_value: 0,
            component_type: 3,
            register: 2,
            mask: 15,
            usage_mask: 0,
            minimum_precision: 0,
        };
        let mapping = signature_elements(ir, std::slice::from_ref(&output), 1).unwrap();
        assert_eq!(mapping[&7].0.semantic_index, 2);
        output.register = 0;
        assert!(matches!(
            signature_elements(ir, &[output], 1),
            Err(DxilError::InvalidProgram("malformed DXIL IR"))
        ));
    }

    #[test]
    fn multirow_signature_and_compact_metadata_layout() {
        let ir = r#"
!dx.entryPoints = !{!0}
!0 = !{void ()* @main, !"main", !1, null, null}
!1 = !{!2, null, null}
!2 = !{!3}
!3 = !{i32 0, !"TEXCOORD", i8 9, i8 0, !4, i8 2, i32 2, i8 4, i32 0, i8 0}
!4 = !{i32 0, i32 1}
"#;
        let row0 = DxSignatureElement {
            semantic_name: "TEXCOORD".into(),
            semantic_index: 0,
            stream: 0,
            system_value: 0,
            component_type: 3,
            register: 0,
            mask: 15,
            usage_mask: 15,
            minimum_precision: 0,
        };
        let row1 = DxSignatureElement {
            semantic_index: 1,
            register: 1,
            ..row0.clone()
        };
        let rows = [row0, row1];
        let mapping = signature_elements(ir, &rows, 0).unwrap();
        assert_eq!(mapping.len(), 1);
        assert_eq!(mapping[&0].0.semantic_name, "TEXCOORD");
        assert_eq!(mapping[&0].0.register, 0);
    }

    #[test]
    fn graphics_pixel_with_cbv_texture_sampler_uav_atomic_and_branch_phi() {
        let ir = r#"
; EntryFunctionName: main
; Resource Bindings:
; Name                                 Type  Format         Dim      ID      HLSL Bind  Count
; ------------------------------ ---------- ------- ----------- ------- -------------- ------
; Constants                         cbuffer      NA          NA     CB0            cb0      1
; Albedo                            texture     f32          2d      T0             t0      1
; LinearSampler                     sampler      NA          NA      S0             s0      1
; Counter                               UAV     i32         r/w      U0             u0      1

define void @main() {
entry:
  %cb = call %dx.types.Handle @dx.op.createHandle(i32 57, i8 2, i32 0, i32 0, i1 false)
  %tex = call %dx.types.Handle @dx.op.createHandle(i32 57, i8 0, i32 0, i32 0, i1 false)
  %smp = call %dx.types.Handle @dx.op.createHandle(i32 57, i8 3, i32 0, i32 0, i1 false)
  %uav = call %dx.types.Handle @dx.op.createHandle(i32 57, i8 1, i32 0, i32 0, i1 false)
  %cbv = call %dx.types.CBufRet.f32 @dx.op.cbufferLoadLegacy.f32(i32 59, %dx.types.Handle %cb, i32 0)
  %u = extractvalue %dx.types.CBufRet.f32 %cbv, 0
  %v = extractvalue %dx.types.CBufRet.f32 %cbv, 1
  %samp = call %dx.types.ResRet.f32 @dx.op.sample.f32(i32 60, %dx.types.Handle %tex, %dx.types.Handle %smp, float %u, float %v, float undef, float undef, i32 undef, i32 undef, i32 undef, float undef)
  %r = extractvalue %dx.types.ResRet.f32 %samp, 0
  %old = call i32 @dx.op.atomicBinOp.i32(i32 78, %dx.types.Handle %uav, i32 0, i32 0, i32 undef, i32 undef, i32 1)
  %cond = icmp eq i32 %old, 0
  br i1 %cond, label %then, label %merge
then:
  %r2 = fadd float %r, 1.0
  br label %merge
merge:
  %out_r = phi float [ %r2, %then ], [ %r, %entry ]
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 0, float %out_r)
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 1, float %u)
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 2, float %v)
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 3, float 1.0)
  ret void
}

!dx.entryPoints = !{!0}
!0 = !{void ()* @main, !"main", !1, null, null}
!1 = !{null, !2, null}
!2 = !{!3}
!3 = !{i32 0, !"SV_Target", i8 9, i8 16, !4, i8 0, i32 1, i8 4, i32 0, i8 0, null}
!4 = !{i32 0}
"#;
        let signature = DxStageSignature {
            stage: DxilStage::Pixel,
            inputs: vec![],
            outputs: vec![DxSignatureElement {
                semantic_name: "SV_Target".into(),
                semantic_index: 0,
                stream: 0,
                system_value: 0,
                component_type: 3,
                register: 0,
                mask: 15,
                usage_mask: 0,
                minimum_precision: 0,
            }],
            patch_constants_or_primitives: vec![],
            has_psv0: false,
        };
        let bindings = [
            RootBuffer {
                resource: RawBuffer::Cbv {
                    register: 0,
                    space: 0,
                },
                sgpr: 0,
            },
            RootBuffer {
                resource: RawBuffer::Uav {
                    register: 0,
                    space: 0,
                },
                sgpr: 2,
            },
        ];
        let spv = compile_graphics(ir, &signature, &VaryingLocations::new(), &bindings).unwrap();
        assert_eq!(spv[0], 0x0723_0203);
    }

    #[test]
    fn graphics_mesh_stage_with_lds_and_barrier() {
        let ir = r#"
; EntryFunctionName: main
define void @main() {
entry:
  %ptr = getelementptr inbounds [64 x i32], [64 x i32] addrspace(3)* @lds, i32 0, i32 0
  store i32 42, i32 addrspace(3)* %ptr, align 4
  call void @dx.op.barrier(i32 80, i32 1)
  %prev = atomicrmw add i32 addrspace(3)* %ptr, i32 1 seq_cst
  %val = load i32, i32 addrspace(3)* %ptr, align 4
  call void @dx.op.setMeshOutputCounts(i32 168, i32 %val, i32 %prev)
  ret void
}

!dx.entryPoints = !{!0}
!0 = !{void ()* @main, !"main", !1, null, null}
!1 = !{null, null, null}
"#;
        let signature = DxStageSignature {
            stage: DxilStage::Mesh,
            inputs: vec![],
            outputs: vec![],
            patch_constants_or_primitives: vec![],
            has_psv0: false,
        };
        let spv = compile_graphics(ir, &signature, &VaryingLocations::new(), &[]).unwrap();
        assert_eq!(spv[0], 0x0723_0203);
    }

    #[test]
    fn library_stage_ir_compiles_without_num_threads() {
        let ir = r#"
; Target: lib_6_6
; EntryFunctionName: lib_main
define void @lib_main() {
entry:
  ret void
}
"#;
        let spv = compile_ir(ir, &[]).unwrap();
        assert_eq!(spv[0], 0x0723_0203);
    }

    #[test]
    fn dxil_barrier_modes_do_not_silently_lose_scope() {
        fn has_opcode(spirv: &[u32], opcode: u16) -> bool {
            let mut i = 5;
            while i < spirv.len() {
                let word = spirv[i];
                let wc = (word >> 16) as usize;
                let op = (word & 0xffff) as u16;
                if wc == 0 || i + wc > spirv.len() {
                    break;
                }
                if op == opcode {
                    return true;
                }
                i += wc;
            }
            false
        }

        // All valid DXIL BarrierMode combinations (1..=15) compile and validate.
        for mode in 1..=15u32 {
            let ir = format!(
                "; NumThreads=(1,1,1)\n; EntryFunctionName: main\ndefine void @main() {{\nentry:\n  call void @dx.op.barrier(i32 80, i32 {mode})\n  ret void\n}}\n"
            );
            let spirv = compile_ir(&ir, &[]).unwrap_or_else(|e| panic!("mode {mode}: {e}"));
            crate::spirv_check::check(&spirv)
                .unwrap_or_else(|e| panic!("mode {mode} SPIR-V invalid: {e}"));
            let expect_control = (mode & 1) != 0;
            let expect_memory = (mode & 1) == 0 || (mode & 6) != 0;
            assert_eq!(
                has_opcode(&spirv, 224),
                expect_control,
                "mode {mode}: OpControlBarrier presence mismatch"
            );
            assert_eq!(
                has_opcode(&spirv, 225),
                expect_memory,
                "mode {mode}: OpMemoryBarrier presence mismatch"
            );
        }
        // Invalid modes (0 and out-of-range bits) are still rejected.
        for mode in [0, 16, 32] {
            let ir = format!(
                "; NumThreads=(1,1,1)\n; EntryFunctionName: main\ndefine void @main() {{\nentry:\n  call void @dx.op.barrier(i32 80, i32 {mode})\n  ret void\n}}\n"
            );
            assert!(
                matches!(
                    compile_ir(&ir, &[]),
                    Err(DxilError::UnsupportedInstruction(_))
                ),
                "mode {mode}"
            );
        }
    }
}

fn signature_channel(source: &str) -> Result<usize, DxilError> {
    source
        .strip_prefix("i8 ")
        .and_then(|source| source.parse().ok())
        .filter(|&channel| channel < 4)
        .ok_or(BAD_IR)
}

fn float(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    source: &str,
) -> Result<ValueId, DxilError> {
    let source = source.trim();
    if let Some(Value::Float(value)) = values.get(source) {
        return Ok(*value);
    }
    let value = if let Some(hex) = source.strip_prefix("0x") {
        // LLVM spells hexadecimal float literals as the equivalent f64 bits.
        let bits = u64::from_str_radix(hex, 16).map_err(|_| BAD_IR)?;
        let wide = f64::from_bits(bits);
        let narrow = wide as f32;
        if f64::from(narrow).to_bits() != bits {
            return Err(BAD_IR);
        }
        narrow
    } else {
        source.parse::<f32>().map_err(|_| BAD_IR)?
    };
    Ok(lower.emit(Ty::F32, SsaOp::ConstF32(value.to_bits())))
}

fn extract(operation: &str) -> Result<(&str, u8), DxilError> {
    let rest = operation.strip_prefix("extractvalue ").ok_or(BAD_IR)?;
    let arg = rest
        .strip_prefix("%dx.types.ResRet.i32 ")
        .or_else(|| rest.strip_prefix("%dx.types.ResRet.f32 "))
        .or_else(|| rest.strip_prefix("%dx.types.CBufRet.i32 "))
        .or_else(|| rest.strip_prefix("%dx.types.CBufRet.f32 "))
        .ok_or(BAD_IR)?;
    let (name, index) = arg.split_once(',').ok_or(BAD_IR)?;
    let index = index
        .trim()
        .parse::<u8>()
        .ok()
        .filter(|&n| n < 4)
        .ok_or(BAD_IR)?;
    Ok((name.trim(), index))
}

fn lower_extract(values: &BTreeMap<&str, Value>, operation: &str) -> Result<Value, DxilError> {
    let (name, index) = extract(operation)?;
    match values.get(name) {
        Some(Value::Load(components)) => {
            Ok(Value::Word(components[usize::from(index)].ok_or(BAD_IR)?))
        }
        Some(Value::LoadF32(components)) => {
            Ok(Value::Float(components[usize::from(index)].ok_or(BAD_IR)?))
        }
        _ => Err(BAD_IR),
    }
}

/// Lowers LLVM `addrspace(3)` (groupshared / LDS) pointer arithmetic, loads,
/// stores, and `atomicrmw` instructions.
fn try_lds_op(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    op: &str,
) -> Result<Option<Option<Value>>, DxilError> {
    if !op.contains("addrspace(3)") {
        return Ok(None);
    }
    if op.starts_with("getelementptr ") {
        // e.g. `getelementptr inbounds [64 x i32], [64 x i32] addrspace(3)* @lds, i32 0, i32 %idx`
        let last_arg = op.rsplit(',').next().map(str::trim).ok_or(BAD_IR)?;
        let idx_str = last_arg.strip_prefix("i32 ").ok_or(BAD_IR)?;
        let idx = word(lower, values, idx_str)?;
        let shift = lower.constant(2);
        let byte_addr = lower.emit(Ty::U32, SsaOp::ShlU32(idx, shift));
        return Ok(Some(Some(Value::LdsPtr(byte_addr))));
    }
    if let Some(rest) = op.strip_prefix("load ") {
        // e.g. `load i32, i32 addrspace(3)* %ptr, align 4`
        let rest = rest.strip_prefix("volatile ").unwrap_or(rest);
        let (ty, after_ty) = rest.split_once(',').ok_or(BAD_IR)?;
        let ty = ty.trim();
        let ptr_part = after_ty.split(',').next().map(str::trim).ok_or(BAD_IR)?;
        let ptr_name = ptr_part
            .rsplit_once(' ')
            .map(|(_, p)| p.trim())
            .ok_or(BAD_IR)?;
        let byte_addr = match values.get(ptr_name) {
            Some(Value::LdsPtr(a)) => *a,
            _ => lower.constant(0),
        };
        let loaded = lower.emit(Ty::U32, SsaOp::LdsLoadU32 { byte_addr });
        return match ty {
            "i32" => Ok(Some(Some(Value::Word(loaded)))),
            "float" => Ok(Some(Some(Value::Float(
                lower.emit(Ty::F32, SsaOp::BitcastU32ToF32(loaded)),
            )))),
            _ => Err(BAD_IR),
        };
    }
    if let Some(rest) = op.strip_prefix("store ") {
        // e.g. `store i32 %v, i32 addrspace(3)* %ptr, align 4`
        let rest = rest.strip_prefix("volatile ").unwrap_or(rest);
        let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
        if parts.len() < 2 {
            return Err(BAD_IR);
        }
        let val = if let Some(v) = parts[0].strip_prefix("i32 ") {
            word(lower, values, v)?
        } else if let Some(v) = parts[0].strip_prefix("float ") {
            let f = float(lower, values, v)?;
            lower.emit(Ty::U32, SsaOp::BitcastF32ToU32(f))
        } else {
            return Err(BAD_IR);
        };
        let ptr_name = parts[1]
            .rsplit_once(' ')
            .map(|(_, p)| p.trim())
            .ok_or(BAD_IR)?;
        let byte_addr = match values.get(ptr_name) {
            Some(Value::LdsPtr(a)) => *a,
            _ => lower.constant(0),
        };
        lower.emit(Ty::U32, SsaOp::LdsStoreU32 { byte_addr, val });
        return Ok(Some(None));
    }
    if let Some(rest) = op.strip_prefix("atomicrmw ") {
        // e.g. `atomicrmw add i32 addrspace(3)* %ptr, i32 %val seq_cst`
        let (op_name, after_op) = rest.split_once(' ').ok_or(BAD_IR)?;
        let atomic_op = match op_name {
            "add" => AtomicOp::Add,
            "and" => AtomicOp::And,
            "or" => AtomicOp::Or,
            "xor" => AtomicOp::Xor,
            "xchg" => AtomicOp::Swap,
            "min" => AtomicOp::SMin,
            "max" => AtomicOp::SMax,
            "umin" => AtomicOp::UMin,
            "umax" => AtomicOp::UMax,
            _ => return Err(BAD_IR),
        };
        let (ptr_part, val_part) = after_op.split_once(',').ok_or(BAD_IR)?;
        let ptr_name = ptr_part
            .trim()
            .rsplit_once(' ')
            .map(|(_, p)| p.trim())
            .ok_or(BAD_IR)?;
        let byte_addr = match values.get(ptr_name) {
            Some(Value::LdsPtr(a)) => *a,
            _ => lower.constant(0),
        };
        let val_tokens: Vec<&str> = val_part.split_whitespace().collect();
        if val_tokens.len() < 2 || val_tokens[0] != "i32" {
            return Err(BAD_IR);
        }
        let val = word(lower, values, val_tokens[1])?;
        let old = lower.emit(
            Ty::U32,
            SsaOp::LdsAtomic {
                op: atomic_op,
                byte_addr,
                val,
                cmp: None,
            },
        );
        return Ok(Some(Some(Value::Word(old))));
    }
    Ok(None)
}

fn parse_image_dim(dim: &str) -> ImageDim {
    match dim {
        "3d" => ImageDim::D3,
        "cube" | "cubearray" => ImageDim::Cube,
        "2darray" | "1darray" => ImageDim::D2Array,
        _ => ImageDim::D2,
    }
}

fn resources(text: &str) -> Result<BTreeMap<(u8, u32), ResourceDesc>, DxilError> {
    let mut out = BTreeMap::new();
    let mut table = false;
    for line in text.lines().map(str::trim) {
        if line == "; Resource Bindings:" {
            table = true;
            continue;
        }
        if !table {
            continue;
        }
        let Some(row) = line.strip_prefix(';') else {
            break;
        };
        let fields: Vec<_> = row.split_whitespace().collect();
        let [.., _name, kind_or_fmt, dimension, id, hlsl, "1"] = fields.as_slice() else {
            continue;
        };
        let ty_col = fields
            .get(fields.len().saturating_sub(6))
            .copied()
            .unwrap_or("");
        let (class, id_prefix, hlsl_prefix, desc_kind) =
            if *kind_or_fmt == "cbuffer" || ty_col == "cbuffer" {
                (2u8, "CB", "cb", 2u8)
            } else if *kind_or_fmt == "sampler" || ty_col == "sampler" {
                (3u8, "S", "s", 3u8)
            } else if (*kind_or_fmt == "texture" || ty_col == "texture")
                && !matches!(*dimension, "r/o" | "r/w")
            {
                let is_uav = id.starts_with('U');
                let (c, ip, hp) = if is_uav {
                    (1u8, "U", "u")
                } else {
                    (0u8, "T", "t")
                };
                (c, ip, hp, 4u8)
            } else if matches!(
                *kind_or_fmt,
                "byte" | "struct" | "typed" | "texture" | "sampler"
            ) || matches!(ty_col, "UAV" | "SRV" | "byte" | "struct" | "typed")
            {
                match *dimension {
                    "r/o" => (0u8, "T", "t", 0u8),
                    "r/w" => (1u8, "U", "u", 1u8),
                    _ => continue,
                }
            } else {
                continue;
            };
        let id_num = id
            .strip_prefix(id_prefix)
            .and_then(|id| id.parse::<u32>().ok())
            .ok_or(BAD_IR)?;
        let hlsl = hlsl.strip_prefix(hlsl_prefix).ok_or(BAD_IR)?;
        let (register, space) = hlsl.split_once(",space").unwrap_or((hlsl, "0"));
        let register = register.parse().map_err(|_| BAD_IR)?;
        let space = space.parse().map_err(|_| BAD_IR)?;
        let desc = match desc_kind {
            0 => ResourceDesc::Buffer(RawBuffer::Srv { register, space }),
            1 => ResourceDesc::Buffer(RawBuffer::Uav { register, space }),
            2 => ResourceDesc::Buffer(RawBuffer::Cbv { register, space }),
            3 => ResourceDesc::Sampler,
            _ => ResourceDesc::Texture {
                slot: register,
                dim: parse_image_dim(dimension),
            },
        };
        if out.insert((class, id_num), desc).is_some() {
            return Err(BAD_IR);
        }
    }
    Ok(out)
}

fn word(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    arg: &str,
) -> Result<ValueId, DxilError> {
    if let Some(Value::Word(value)) = values.get(arg) {
        return Ok(*value);
    }
    let number = arg
        .parse::<u32>()
        .or_else(|_| arg.parse::<i32>().map(|n| n as u32))
        .map_err(|_| BAD_IR)?;
    Ok(lower.constant(number))
}

fn call_args(operation: &str) -> Result<(&str, Vec<&str>), DxilError> {
    let (_, function) = operation.split_once('@').ok_or(BAD_IR)?;
    let (name, args) = function.split_once('(').ok_or(BAD_IR)?;
    let args = args.strip_suffix(')').ok_or(BAD_IR)?;
    Ok((name, args.split(',').map(str::trim).collect()))
}

fn call(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    resources: &BTreeMap<(u8, u32), ResourceDesc>,
    loads: &BTreeMap<&str, u8>,
    dst: Option<&str>,
    operation: &str,
) -> Result<Option<Value>, DxilError> {
    let (name, args) = call_args(operation)?;
    let typed = |i: usize, ty: &str| -> Result<&str, DxilError> {
        let (actual, value) = args
            .get(i)
            .and_then(|arg| arg.split_once(' '))
            .ok_or(BAD_IR)?;
        if actual != ty {
            return Err(BAD_IR);
        }
        Ok(value.trim())
    };
    let handle = |i| -> Result<RawBuffer, DxilError> {
        let Some(Value::Handle(buffer)) = values.get(typed(i, "%dx.types.Handle")?) else {
            return Err(BAD_IR);
        };
        Ok(*buffer)
    };
    let tex_handle = |i| -> Result<(u32, ImageDim), DxilError> {
        let Some(Value::Texture { slot, dim }) = values.get(typed(i, "%dx.types.Handle")?) else {
            return Err(BAD_IR);
        };
        Ok((*slot, *dim))
    };
    let opt_float = |lower: &mut Lowering, i: usize| -> Result<ValueId, DxilError> {
        let s = typed(i, "float")?;
        if s == "undef" {
            Ok(lower.emit(Ty::F32, SsaOp::ConstF32(0)))
        } else {
            float(lower, values, s)
        }
    };
    let opcode = typed(0, "i32")?;
    match (name, opcode, args.len()) {
        ("dx.op.threadId.i32", "93", 2) => {
            let axis = typed(1, "i32")?.parse().map_err(|_| BAD_IR)?;
            Ok(Some(Value::Word(lower.thread_id(axis)?)))
        }
        ("dx.op.groupId.i32", "94", 2) | ("dx.op.threadIdInGroup.i32", "95", 2) => {
            let axis: u8 = typed(1, "i32")?.parse().map_err(|_| BAD_IR)?;
            if axis > 2 {
                return Err(BAD_IR);
            }
            let op = if opcode == "94" {
                SsaOp::GroupId(axis)
            } else {
                SsaOp::LocalThreadId(axis)
            };
            Ok(Some(Value::Word(lower.emit(Ty::U32, op))))
        }
        ("dx.op.flattenedThreadIdInGroup.i32", "96", 1) => Ok(Some(Value::Word(
            lower.emit(Ty::U32, SsaOp::LocalThreadIndex),
        ))),
        ("dx.op.barrier", "80", 2) => {
            emit_dxil_barrier(lower, args[1])?;
            Ok(None)
        }
        ("dx.op.createHandle", "57", 5)
            if typed(3, "i32")? == "0" && typed(4, "i1")? == "false" =>
        {
            let class = typed(1, "i8")?.parse().map_err(|_| BAD_IR)?;
            let id = typed(2, "i32")?.parse().map_err(|_| BAD_IR)?;
            let desc = resources.get(&(class, id)).copied().ok_or_else(|| {
                DxilError::UnsupportedInstruction(
                    "DXIL resource other than a static CBV, SRV, UAV, texture, or sampler".into(),
                )
            })?;
            Ok(Some(match desc {
                ResourceDesc::Buffer(buf) => Value::Handle(buf),
                ResourceDesc::Texture { slot, dim } => Value::Texture { slot, dim },
                ResourceDesc::Sampler => Value::Sampler,
            }))
        }
        ("dx.op.cbufferLoadLegacy.f32" | "dx.op.cbufferLoadLegacy.i32", "59", 3) => {
            let mask = loads.get(dst.ok_or(BAD_IR)?).copied().unwrap_or(0xf);
            let buffer = handle(1)?;
            let reg_idx = word(lower, values, typed(2, "i32")?)?;
            let shift = lower.constant(4); // 16 bytes per cbuffer register
            let byte_off = lower.emit(Ty::U32, SsaOp::ShlU32(reg_idx, shift));
            let address = lower.address(buffer, byte_off)?;
            if name.ends_with(".f32") {
                Ok(Some(Value::LoadF32(std::array::from_fn(|k| {
                    (mask & (1 << k) != 0).then(|| {
                        let bits = lower.load_word(address, k as u8);
                        lower.emit(Ty::F32, SsaOp::BitcastU32ToF32(bits))
                    })
                }))))
            } else {
                Ok(Some(Value::Load(std::array::from_fn(|k| {
                    (mask & (1 << k) != 0).then(|| lower.load_word(address, k as u8))
                }))))
            }
        }
        ("dx.op.sample.f32", "60", 11)
        | ("dx.op.sampleBias.f32", "61", 12)
        | ("dx.op.sampleLevel.f32", "62", 11) => {
            let (slot, dim) = tex_handle(1)?;
            let _ = values.get(typed(2, "%dx.types.Handle")?).ok_or(BAD_IR)?;
            let u = opt_float(lower, 3)?;
            let v = opt_float(lower, 4)?;
            let w = opt_float(lower, 5)?;
            let (lod, bias, implicit) = match opcode {
                "60" => (None, None, true),
                "61" => (None, Some(opt_float(lower, 10)?), true),
                _ => (Some(opt_float(lower, 10)?), None, false),
            };
            let texel = lower.emit(
                Ty::U32x4,
                SsaOp::ImageSample {
                    slot_index: None,
                    slot,
                    dim,
                    u,
                    v,
                    w,
                    lod,
                    bias,
                    implicit,
                    ext: SampleExt::default(),
                },
            );
            let mask = loads.get(dst.ok_or(BAD_IR)?).copied().unwrap_or(0xf);
            Ok(Some(Value::LoadF32(std::array::from_fn(|k| {
                (mask & (1 << k) != 0).then(|| {
                    let bits = lower.emit(Ty::U32, SsaOp::ExtractLane(texel, k as u8));
                    lower.emit(Ty::F32, SsaOp::BitcastU32ToF32(bits))
                })
            }))))
        }
        ("dx.op.sampleCmp.f32", "64", 12) | ("dx.op.sampleCmpLevelZero.f32", "65", 11) => {
            let (slot, dim) = tex_handle(1)?;
            let _ = values.get(typed(2, "%dx.types.Handle")?).ok_or(BAD_IR)?;
            let u = opt_float(lower, 3)?;
            let v = opt_float(lower, 4)?;
            let w = opt_float(lower, 5)?;
            let dref = opt_float(lower, 10)?;
            let implicit = opcode == "64";
            let lod = (!implicit).then(|| lower.emit(Ty::F32, SsaOp::ConstF32(0)));
            let cmp_val = lower.emit(
                Ty::F32,
                SsaOp::ImageSampleDref {
                    slot_index: None,
                    slot,
                    dim,
                    u,
                    v,
                    w,
                    dref,
                    lod,
                    implicit,
                    ext: SampleExt::default(),
                },
            );
            Ok(Some(Value::LoadF32([Some(cmp_val), None, None, None])))
        }
        ("dx.op.textureLoad.f32" | "dx.op.textureLoad.i32", "66", 10) => {
            let (slot, dim) = tex_handle(1)?;
            let mip_str = typed(2, "i32")?;
            let mip = if mip_str == "undef" {
                lower.constant(0)
            } else {
                word(lower, values, mip_str)?
            };
            let lod = lower.emit(Ty::F32, SsaOp::CvtF32U32(mip));
            let coord_f32 = |lower: &mut Lowering, i: usize| -> Result<ValueId, DxilError> {
                let s = typed(i, "i32")?;
                let iv = if s == "undef" {
                    lower.constant(0)
                } else {
                    word(lower, values, s)?
                };
                Ok(lower.emit(Ty::F32, SsaOp::CvtF32U32(iv)))
            };
            let u = coord_f32(lower, 3)?;
            let v = coord_f32(lower, 4)?;
            let w = coord_f32(lower, 5)?;
            let texel = lower.emit(
                Ty::U32x4,
                SsaOp::ImageSample {
                    slot_index: None,
                    slot,
                    dim,
                    u,
                    v,
                    w,
                    lod: Some(lod),
                    bias: None,
                    implicit: false,
                    ext: SampleExt::default(),
                },
            );
            let mask = loads.get(dst.ok_or(BAD_IR)?).copied().unwrap_or(0xf);
            if name.ends_with(".f32") {
                Ok(Some(Value::LoadF32(std::array::from_fn(|k| {
                    (mask & (1 << k) != 0).then(|| {
                        let bits = lower.emit(Ty::U32, SsaOp::ExtractLane(texel, k as u8));
                        lower.emit(Ty::F32, SsaOp::BitcastU32ToF32(bits))
                    })
                }))))
            } else {
                Ok(Some(Value::Load(std::array::from_fn(|k| {
                    (mask & (1 << k) != 0)
                        .then(|| lower.emit(Ty::U32, SsaOp::ExtractLane(texel, k as u8)))
                }))))
            }
        }
        ("dx.op.atomicBinOp.i32", "78", 7) | ("dx.op.atomicCompareExchange.i32", "79", 7) => {
            let (op, offset_index, cmp) = if opcode == "78" {
                let op = match typed(2, "i32")? {
                    "0" => AtomicOp::Add,
                    "1" => AtomicOp::And,
                    "2" => AtomicOp::Or,
                    "3" => AtomicOp::Xor,
                    "4" => AtomicOp::SMin,
                    "5" => AtomicOp::SMax,
                    "6" => AtomicOp::UMin,
                    "7" => AtomicOp::UMax,
                    "8" => AtomicOp::Swap,
                    other => {
                        return Err(DxilError::UnsupportedInstruction(format!(
                            "DXIL raw buffer atomic operation {other}"
                        )));
                    }
                };
                (op, 3, None)
            } else {
                (
                    AtomicOp::CmpSwap,
                    2,
                    Some(word(lower, values, typed(5, "i32")?)?),
                )
            };
            let buffer = handle(1)?;
            if !buffer.writable()
                || typed(offset_index + 1, "i32")? != "undef"
                || typed(offset_index + 2, "i32")? != "undef"
            {
                return Err(BAD_IR);
            }
            let offset = word(lower, values, typed(offset_index, "i32")?)?;
            let addr = lower.address(buffer, offset)?;
            let val = word(lower, values, typed(6, "i32")?)?;
            Ok(Some(Value::Word(
                lower.emit(Ty::U32, SsaOp::BdaAtomic { op, addr, val, cmp }),
            )))
        }
        ("dx.op.bufferLoad.i32" | "dx.op.bufferLoad.f32", "68", 4)
        | ("dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32", "139", 6)
            if matches!(typed(3, "i32")?, "undef" | "0") =>
        {
            let mask = loads.get(dst.ok_or(BAD_IR)?).copied().unwrap_or(0);
            if args.len() == 6 {
                let source_mask: u8 = typed(4, "i8")?.parse().map_err(|_| BAD_IR)?;
                if source_mask > 15 || mask & !source_mask != 0 {
                    return Err(BAD_IR);
                }
                check_alignment(typed(5, "i32")?)?;
            }
            let buffer = handle(1)?;
            let offset = word(lower, values, typed(2, "i32")?)?;
            let address = lower.address(buffer, offset)?;
            if name.ends_with(".f32") {
                Ok(Some(Value::LoadF32(std::array::from_fn(|k| {
                    (mask & (1 << k) != 0).then(|| {
                        let bits = lower.load_word(address, k as u8);
                        lower.emit(Ty::F32, SsaOp::BitcastU32ToF32(bits))
                    })
                }))))
            } else {
                Ok(Some(Value::Load(std::array::from_fn(|k| {
                    (mask & (1 << k) != 0).then(|| lower.load_word(address, k as u8))
                }))))
            }
        }
        ("dx.op.bufferStore.i32" | "dx.op.bufferStore.f32", "69", 9)
        | ("dx.op.rawBufferStore.i32" | "dx.op.rawBufferStore.f32", "140", 10)
            if matches!(typed(3, "i32")?, "undef" | "0") =>
        {
            let mask: u8 = typed(8, "i8")?.parse().map_err(|_| BAD_IR)?;
            if mask == 0 || mask > 15 {
                return Err(BAD_IR);
            }
            if args.len() == 10 {
                check_alignment(typed(9, "i32")?)?;
            }
            let buffer = handle(1)?;
            if !buffer.writable() {
                return Err(BAD_IR);
            }
            let offset = word(lower, values, typed(2, "i32")?)?;
            let address = lower.address(buffer, offset)?;
            let is_f32 = name.ends_with(".f32");
            for component in 0..4u8 {
                if mask & (1 << component) != 0 {
                    let val = if is_f32 {
                        let f = float(lower, values, typed(usize::from(component) + 4, "float")?)?;
                        lower.emit(Ty::U32, SsaOp::BitcastF32ToU32(f))
                    } else {
                        word(lower, values, typed(usize::from(component) + 4, "i32")?)?
                    };
                    lower.store_word(address, component, val);
                }
            }
            Ok(None)
        }
        _ => Err(DxilError::UnsupportedInstruction(format!(
            "DXIL call {name}"
        ))),
    }
}

fn check_alignment(value: &str) -> Result<(), DxilError> {
    let alignment = value.parse::<u32>().map_err(|_| BAD_IR)?;
    if alignment >= 4 && alignment.is_power_of_two() {
        return Ok(());
    }
    Err(DxilError::InvalidProgram(
        "DXIL buffer operation requires dword alignment",
    ))
}

fn arithmetic(
    lower: &mut Lowering,
    values: &BTreeMap<&str, Value>,
    operation: &str,
) -> Result<ValueId, DxilError> {
    let (opcode, args) = operation.split_once(' ').ok_or(BAD_IR)?;
    let args = args
        .trim_start_matches("nuw ")
        .trim_start_matches("nsw ")
        .trim_start_matches("exact ");
    let (x, y) = args
        .strip_prefix("i32 ")
        .and_then(|args| args.split_once(','))
        .ok_or_else(|| DxilError::UnsupportedInstruction(format!("DXIL operation {opcode}")))?;
    let a = word(lower, values, x.trim())?;
    let b = word(lower, values, y.trim())?;
    let op = match opcode {
        "add" => SsaOp::AddU32(a, b),
        "sub" => SsaOp::SubU32(a, b),
        "mul" => SsaOp::MulU32(a, b),
        "and" => SsaOp::AndU32(a, b),
        "or" => SsaOp::OrU32(a, b),
        "xor" => SsaOp::XorU32(a, b),
        "shl" => SsaOp::ShlU32(a, b),
        "lshr" => SsaOp::LshrU32(a, b),
        "ashr" => SsaOp::AshrI32(a, b),
        _ => {
            return Err(DxilError::UnsupportedInstruction(format!(
                "DXIL operation {opcode}"
            )));
        }
    };
    Ok(lower.emit(Ty::U32, op))
}
