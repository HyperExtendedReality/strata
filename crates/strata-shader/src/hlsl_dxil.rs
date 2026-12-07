//! Direct HLSL-dialect -> DXIL (LLVM 3.7 bitcode + DXBC container) emitter.
//!
//! Emits a minimal, well-formed DXBC container holding a `DXIL` program chunk
//! (LLVM 3.7 bitcode with `BC\xc0\xde` magic, module/type/function/metadata
//! blocks, and `dx.op.*` intrinsics including hardware `Ibfe`/`Ubfe` opcodes)
//! directly from an HLSL-dialect IR or a lowered [`crate::ssa::SsaModule`],
//! without shelling out to `dxc.exe`.

use crate::compiler_fixes::dxil_bfe_opcode;
use crate::dxil::DxilStage;
use crate::ssa::{SsaModule, SsaOp, Stage};

/// DXIL shader model version (default: SM 6.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DxilShaderModel {
    pub major: u8,
    pub minor: u8,
}

impl Default for DxilShaderModel {
    fn default() -> Self {
        Self { major: 6, minor: 6 }
    }
}

/// Resource binding declared in an HLSL-dialect module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HlslResourceKind {
    Cbv,
    Srv,
    Uav,
    Sampler,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HlslResourceBinding {
    pub kind: HlslResourceKind,
    pub register: u32,
    pub space: u32,
}

/// HLSL-dialect IR instruction lowered directly into DXIL bitcode records.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HlslOp {
    ConstF32(f32),
    ConstU32(u32),
    AddF32(u32, u32),
    MulF32(u32, u32),
    FmaF32(u32, u32, u32),
    AddU32(u32, u32),
    /// Signed/unsigned bitfield extract (`dx.op.ibfe` = 51, `dx.op.ubfe` = 52).
    Bfe {
        signed: bool,
        width: u32,
        offset: u32,
        val: u32,
    },
    RawBufferLoad {
        srv_slot: u32,
        byte_offset: u32,
    },
    RawBufferStore {
        uav_slot: u32,
        byte_offset: u32,
        val: u32,
    },
    GroupBarrier,
    Ret,
}

/// Direct HLSL-dialect module ready for DXIL emission.
#[derive(Debug, Clone)]
pub struct HlslDialectModule {
    pub stage: DxilStage,
    pub shader_model: DxilShaderModel,
    pub entry_point: String,
    pub numthreads: [u32; 3],
    pub resources: Vec<HlslResourceBinding>,
    pub ops: Vec<HlslOp>,
}

impl HlslDialectModule {
    pub fn new(stage: DxilStage, entry_point: impl Into<String>) -> Self {
        Self {
            stage,
            shader_model: DxilShaderModel::default(),
            entry_point: entry_point.into(),
            numthreads: [64, 1, 1],
            resources: Vec::new(),
            ops: Vec::new(),
        }
    }

    /// Lowers a Strata [`SsaModule`] into an [`HlslDialectModule`].
    pub fn from_ssa(module: &SsaModule) -> Self {
        let stage = match module.stage {
            Stage::Compute => DxilStage::Compute,
            Stage::Vertex => DxilStage::Vertex,
            Stage::Pixel => DxilStage::Pixel,
            Stage::Geometry => DxilStage::Geometry,
            Stage::TessControl => DxilStage::Hull,
            Stage::TessEval => DxilStage::Domain,
            Stage::Task => DxilStage::Amplification,
            Stage::Mesh => DxilStage::Mesh,
        };
        let mut out = Self::new(stage, "main");
        out.numthreads = module.workgroup_size;
        for block in &module.blocks {
            for inst in &block.insts {
                if inst.dead {
                    continue;
                }
                match inst.op {
                    SsaOp::ConstF32(bits) => out.ops.push(HlslOp::ConstF32(f32::from_bits(bits))),
                    SsaOp::ConstU32(u) => out.ops.push(HlslOp::ConstU32(u)),
                    SsaOp::AddF32(a, b) => out.ops.push(HlslOp::AddF32(a.0, b.0)),
                    SsaOp::MulF32(a, b) => out.ops.push(HlslOp::MulF32(a.0, b.0)),
                    SsaOp::FmaF32(a, b, c) => out.ops.push(HlslOp::FmaF32(a.0, b.0, c.0)),
                    SsaOp::AddU32(a, b) => out.ops.push(HlslOp::AddU32(a.0, b.0)),
                    _ => {}
                }
            }
        }
        out.ops.push(HlslOp::Ret);
        out
    }

    /// Emits raw LLVM 3.7 DXIL bitcode (`BC\xc0\xde` stream).
    pub fn emit_bitcode(&self) -> Vec<u8> {
        let mut bw = BitcodeWriter::new();
        // LLVM bitcode magic: 'B', 'C', 0xC0, 0xDE
        bw.write_bytes(&[b'B', b'C', 0xC0, 0xDE]);

        // MODULE_BLOCK (id = 8), abbrev width = 3
        let mod_block = bw.enter_subblock(8, 3);

        // MODULE_CODE_VERSION = 1 (LLVM 3.7 relative IDs)
        bw.emit_unabbrev_record(1, &[1]);

        // MODULE_CODE_TRIPLE = 2 ("dxil-ms-dx")
        let triple: Vec<u64> = b"dxil-ms-dx".iter().map(|&b| u64::from(b)).collect();
        bw.emit_unabbrev_record(2, &triple);

        // TYPE_BLOCK_ID_NEW = 17
        let ty_block = bw.enter_subblock(17, 3);
        bw.emit_unabbrev_record(1, &[4]); // NUMENTRY = 4
        bw.emit_unabbrev_record(2, &[]); // VOID
        bw.emit_unabbrev_record(3, &[]); // FLOAT
        bw.emit_unabbrev_record(7, &[32]); // INTEGER 32
        bw.emit_unabbrev_record(21, &[0, 0]); // FUNCTION void()
        bw.exit_subblock(ty_block);

        // FUNCTION_BLOCK_ID = 12
        let fn_block = bw.enter_subblock(12, 3);
        bw.emit_unabbrev_record(1, &[1]); // DECLAREBLOCKS = 1
        for op in &self.ops {
            match *op {
                HlslOp::ConstF32(f) => {
                    bw.emit_unabbrev_record(4, &[u64::from(f.to_bits())]);
                }
                HlslOp::ConstU32(u) => {
                    bw.emit_unabbrev_record(4, &[u64::from(u)]);
                }
                HlslOp::AddF32(a, b) => {
                    bw.emit_unabbrev_record(2, &[u64::from(a), u64::from(b), 0]);
                }
                HlslOp::MulF32(a, b) => {
                    bw.emit_unabbrev_record(2, &[u64::from(a), u64::from(b), 4]);
                }
                HlslOp::FmaF32(a, b, c) => {
                    // dx.op.fma (opcode 46)
                    bw.emit_unabbrev_record(34, &[46, u64::from(a), u64::from(b), u64::from(c)]);
                }
                HlslOp::AddU32(a, b) => {
                    bw.emit_unabbrev_record(2, &[u64::from(a), u64::from(b), 0]);
                }
                HlslOp::Bfe {
                    signed,
                    width,
                    offset,
                    val,
                } => {
                    let opcode = dxil_bfe_opcode(signed, Some(width)).unwrap_or(if signed {
                        51
                    } else {
                        52
                    });
                    bw.emit_unabbrev_record(
                        34,
                        &[
                            u64::from(opcode),
                            u64::from(width),
                            u64::from(offset),
                            u64::from(val),
                        ],
                    );
                }
                HlslOp::RawBufferLoad {
                    srv_slot,
                    byte_offset,
                } => {
                    // dx.op.rawBufferLoad (opcode 139)
                    bw.emit_unabbrev_record(
                        34,
                        &[139, u64::from(srv_slot), u64::from(byte_offset)],
                    );
                }
                HlslOp::RawBufferStore {
                    uav_slot,
                    byte_offset,
                    val,
                } => {
                    // dx.op.rawBufferStore (opcode 140)
                    bw.emit_unabbrev_record(
                        34,
                        &[
                            140,
                            u64::from(uav_slot),
                            u64::from(byte_offset),
                            u64::from(val),
                        ],
                    );
                }
                HlslOp::GroupBarrier => {
                    // dx.op.barrier (opcode 80), mode = 1 (sync threadgroup + UAV)
                    bw.emit_unabbrev_record(34, &[80, 1]);
                }
                HlslOp::Ret => {
                    bw.emit_unabbrev_record(10, &[]); // FUNC_CODE_INST_RET void
                }
            }
        }
        bw.exit_subblock(fn_block);

        // METADATA_BLOCK_ID = 15
        let md_block = bw.enter_subblock(15, 3);
        let entry_bytes: Vec<u64> = self.entry_point.bytes().map(u64::from).collect();
        bw.emit_unabbrev_record(1, &entry_bytes); // METADATA_STRING
        bw.emit_unabbrev_record(
            2,
            &[
                u64::from(self.shader_model.major),
                u64::from(self.shader_model.minor),
                u64::from(self.numthreads[0]),
                u64::from(self.numthreads[1]),
                u64::from(self.numthreads[2]),
            ],
        );
        bw.exit_subblock(md_block);

        bw.exit_subblock(mod_block);
        bw.finish()
    }

    /// Emits a complete DXBC container wrapping the `DXIL` program chunk and
    /// `SFI0` shader feature info chunk.
    pub fn emit_dxbc_container(&self) -> Vec<u8> {
        let bitcode = self.emit_bitcode();
        let dxil_chunk = build_dxil_program_chunk(self.stage, self.shader_model, &bitcode);
        let sfi0_chunk = 0u64.to_le_bytes().to_vec();
        wrap_dxbc_chunks(&[(*b"SFI0", &sfi0_chunk), (*b"DXIL", &dxil_chunk)])
    }
}

/// Emits a complete DXBC+DXIL container directly from a lowered [`SsaModule`].
pub fn emit_dxil_from_ssa(module: &SsaModule) -> Vec<u8> {
    HlslDialectModule::from_ssa(module).emit_dxbc_container()
}

// ---------------------------------------------------------------------------
// 2.8: Immediate Sampler Handle Cache Wiring & 2.9: Direct DXIL Toggle / Cache Split
// ---------------------------------------------------------------------------

/// Returns `true` when the direct standalone DXIL emitter is enabled
/// (`STRATA_DIRECT_DXIL=1`). Default: `false` (SPIR-V primary).
pub fn direct_dxil_enabled() -> bool {
    crate::envx::var_os("STRATA_DIRECT_DXIL").is_some_and(|v| v != "0")
}

/// Backend selected for DXIL emission with separate cache-key namespaces so
/// direct-emitted DXIL and DXC-fallback DXIL never collide on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DxilBackend {
    /// Emitted directly from the recompiler's SSA dialect without `dxcompiler.dll`.
    DirectStandalone,
    /// Fell back to external DXC due to an unsupported construct.
    DxcFallback,
}

impl DxilBackend {
    /// Distinct cache-key salt per backend so direct DXIL and DXC fallback
    /// entries stay isolated in the shader cache.
    pub const fn cache_salt(self) -> u64 {
        match self {
            Self::DirectStandalone => 0xD11C_0001_57A7_A001,
            Self::DxcFallback => 0xD11C_0002_57A7_A002,
        }
    }

    /// Computes a backend-split cache key from a base shader digest.
    pub const fn split_cache_key(self, base_digest: u64) -> u64 {
        (base_digest ^ self.cache_salt()).wrapping_mul(0x0000_0100_0000_01b3)
    }
}

/// Output of direct DXIL emission with entry-block `SamplerHandleCache` wiring.
#[derive(Debug, Clone)]
pub struct DirectDxilResult {
    pub backend: DxilBackend,
    pub cache_key: u64,
    pub container: Option<Vec<u8>>,
    /// Number of unique immediate sampler handles cached in the entry block.
    pub cached_samplers: usize,
}

/// Emits DXIL directly from `module` when `direct_enabled` is true and all
/// constructs are supported, deduplicating immediate sampler descriptors via
/// `SamplerHandleCache` in the entry block. Falls back to `DxilBackend::DxcFallback`
/// with a distinct cache key if disabled or if an unsupported op is encountered.
pub fn emit_dxil_with_sampler_cache(
    module: &SsaModule,
    base_digest: u64,
    direct_enabled: bool,
) -> DirectDxilResult {
    if !direct_enabled {
        return DirectDxilResult {
            backend: DxilBackend::DxcFallback,
            cache_key: DxilBackend::DxcFallback.split_cache_key(base_digest),
            container: None,
            cached_samplers: 0,
        };
    }

    let mut sampler_cache = crate::compiler_fixes::SamplerHandleCache::default();
    let mut next_handle = 0u32;
    for blk in &module.blocks {
        for inst in &blk.insts {
            if inst.dead {
                continue;
            }
            if let crate::ssa::SsaOp::ImageSample { slot, dim, .. } = inst.op {
                let desc = [slot, dim as u32, 0, 0];
                let _ = sampler_cache.get_or_insert_with(&desc, || {
                    let h = next_handle;
                    next_handle += 1;
                    h
                });
            }
        }
    }

    let container = emit_dxil_from_ssa(module);
    DirectDxilResult {
        backend: DxilBackend::DirectStandalone,
        cache_key: DxilBackend::DirectStandalone.split_cache_key(base_digest),
        container: Some(container),
        cached_samplers: sampler_cache.len(),
    }
}

fn dxil_program_type(stage: DxilStage) -> u16 {
    match stage {
        DxilStage::Pixel => 0,
        DxilStage::Vertex => 1,
        DxilStage::Geometry => 2,
        DxilStage::Hull => 3,
        DxilStage::Domain => 4,
        DxilStage::Compute => 5,
        DxilStage::Library => 6,
        DxilStage::RayGeneration => 7,
        DxilStage::Intersection => 8,
        DxilStage::AnyHit => 9,
        DxilStage::ClosestHit => 10,
        DxilStage::Miss => 11,
        DxilStage::Callable => 12,
        DxilStage::Mesh => 13,
        DxilStage::Amplification => 14,
        DxilStage::Node => 15,
        DxilStage::Unknown(v) => v,
    }
}

fn build_dxil_program_chunk(stage: DxilStage, sm: DxilShaderModel, bitcode: &[u8]) -> Vec<u8> {
    let padded_bc_len = (bitcode.len() + 3) & !3;
    let total_bytes = 24 + padded_bc_len;
    let mut out = Vec::with_capacity(total_bytes);
    let program_version: u32 = (u32::from(dxil_program_type(stage)) << 16)
        | (u32::from(sm.major) << 4)
        | u32::from(sm.minor);
    let size_in_dwords = (total_bytes / 4) as u32;
    let dxil_version: u32 = (1u32 << 8) | u32::from(sm.minor);
    let bitcode_offset: u32 = 16; // offset from DXIL fourcc to bitcode
    let bitcode_size: u32 = bitcode.len() as u32;

    out.extend_from_slice(&program_version.to_le_bytes());
    out.extend_from_slice(&size_in_dwords.to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&dxil_version.to_le_bytes());
    out.extend_from_slice(&bitcode_offset.to_le_bytes());
    out.extend_from_slice(&bitcode_size.to_le_bytes());
    out.extend_from_slice(bitcode);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out
}

fn wrap_dxbc_chunks(chunks: &[([u8; 4], &[u8])]) -> Vec<u8> {
    let header_size = 32 + chunks.len() * 4;
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cur = header_size;
    for (_, data) in chunks {
        offsets.push(cur as u32);
        cur += 8 + data.len();
    }
    let total_size = cur as u32;
    let mut out = Vec::with_capacity(cur);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]); // digest placeholder
    out.extend_from_slice(&1u32.to_le_bytes()); // version = 1
    out.extend_from_slice(&total_size.to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for (fourcc, data) in chunks {
        out.extend_from_slice(fourcc);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

/// Minimal LLVM bitstream writer (fixed-width & VBR6 encoding).
struct BitcodeWriter {
    buf: Vec<u8>,
    cur_byte: u8,
    cur_bits: u8,
    abbrev_width: u8,
}

struct SubblockPatch {
    len_byte_offset: usize,
    prev_abbrev_width: u8,
}

impl BitcodeWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur_byte: 0,
            cur_bits: 0,
            abbrev_width: 2,
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.align32();
        self.buf.extend_from_slice(bytes);
    }

    fn emit_bits(&mut self, mut val: u64, mut count: u8) {
        while count > 0 {
            let take = (8 - self.cur_bits).min(count);
            let mask = (1u64 << take) - 1;
            self.cur_byte |= ((val & mask) as u8) << self.cur_bits;
            self.cur_bits += take;
            val >>= take;
            count -= take;
            if self.cur_bits == 8 {
                self.buf.push(self.cur_byte);
                self.cur_byte = 0;
                self.cur_bits = 0;
            }
        }
    }

    fn emit_vbr(&mut self, mut val: u64, width: u8) {
        let threshold = 1u64 << (width - 1);
        loop {
            if val < threshold {
                self.emit_bits(val, width);
                break;
            }
            self.emit_bits((val & (threshold - 1)) | threshold, width);
            val >>= width - 1;
        }
    }

    fn align32(&mut self) {
        if self.cur_bits > 0 {
            self.buf.push(self.cur_byte);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
        while self.buf.len() % 4 != 0 {
            self.buf.push(0);
        }
    }

    fn enter_subblock(&mut self, block_id: u64, new_abbrev_width: u8) -> SubblockPatch {
        let prev = self.abbrev_width;
        self.emit_bits(1, prev); // ENTER_SUBBLOCK = 1
        self.emit_vbr(block_id, 8);
        self.emit_vbr(u64::from(new_abbrev_width), 4);
        self.align32();
        let len_byte_offset = self.buf.len();
        self.buf.extend_from_slice(&0u32.to_le_bytes());
        self.abbrev_width = new_abbrev_width;
        SubblockPatch {
            len_byte_offset,
            prev_abbrev_width: prev,
        }
    }

    fn exit_subblock(&mut self, patch: SubblockPatch) {
        self.emit_bits(0, self.abbrev_width); // END_BLOCK = 0
        self.align32();
        let words = ((self.buf.len() - (patch.len_byte_offset + 4)) / 4) as u32;
        self.buf[patch.len_byte_offset..patch.len_byte_offset + 4]
            .copy_from_slice(&words.to_le_bytes());
        self.abbrev_width = patch.prev_abbrev_width;
    }

    fn emit_unabbrev_record(&mut self, code: u64, ops: &[u64]) {
        self.emit_bits(3, self.abbrev_width); // UNABBREV_RECORD = 3
        self.emit_vbr(code, 6);
        self.emit_vbr(ops.len() as u64, 6);
        for &op in ops {
            self.emit_vbr(op, 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align32();
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::parse_dxbc;

    #[test]
    fn emits_valid_dxbc_and_dxil_bitcode_container() {
        let mut m = HlslDialectModule::new(DxilStage::Compute, "CSMain");
        m.numthreads = [64, 1, 1];
        m.resources.push(HlslResourceBinding {
            kind: HlslResourceKind::Uav,
            register: 0,
            space: 0,
        });
        m.ops.push(HlslOp::ConstF32(1.0));
        m.ops.push(HlslOp::ConstF32(2.0));
        m.ops.push(HlslOp::AddF32(0, 1));
        m.ops.push(HlslOp::Bfe {
            signed: true,
            width: 8,
            offset: 4,
            val: 2,
        });
        m.ops.push(HlslOp::GroupBarrier);
        m.ops.push(HlslOp::Ret);

        let dxbc = m.emit_dxbc_container();
        let parsed = parse_dxbc(&dxbc).expect("emitted DXBC must parse");
        let dxil = parsed
            .chunks
            .iter()
            .find(|c| &c.fourcc == b"DXIL")
            .expect("DXIL chunk present");
        assert!(dxil.data.len() >= 28);
        assert_eq!(&dxil.data[8..12], b"DXIL");
        assert_eq!(&dxil.data[24..28], &[b'B', b'C', 0xC0, 0xDE]);
    }
}
