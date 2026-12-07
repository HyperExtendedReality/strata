//! Loose-pieces pipeline compiler (`0x218` compute / `0x1c8` graphics).
//!
//! Console titles frequently pass shader pipelines as raw "loose pieces"
//! descriptors (`0x218` bytes for compute, `0x1c8` bytes for graphics) rather
//! than full `DXBC`/`FSSM`/`XDAT` containers. This module parses those binary
//! descriptors, extracts per-stage shader slices and hardware register state
//! (including `DB_SHADER_CONTROL` bit 12 `DEPTH_BEFORE_SHADER`), computes
//! deterministic cache keys, and compiles the stages to SPIR-V 1.6.

use crate::cache::{COMPILER_VERSION, early_depth_affected, early_depth_enabled};
use crate::ssa::{BuildOptions, Stage};
use crate::{CompileError, CompiledShader, compile_rdna2_with};

/// Byte size of a loose-pieces compute pipeline descriptor.
pub const COMPUTE_PIECE_BYTES: usize = 0x218;

/// Byte size of a loose-pieces graphics pipeline descriptor.
pub const GRAPHICS_PIECE_BYTES: usize = 0x1c8;

/// `DB_SHADER_CONTROL` bit 12 (`DEPTH_BEFORE_SHADER` / `ForceEarlyDepthStencil`).
pub const DB_SHADER_CONTROL_DEPTH_BEFORE_SHADER: u32 = 1 << 12;

/// Stage bitmask flags inside a loose-pieces graphics descriptor.
pub mod stage_bits {
    pub const VS: u32 = 1 << 0;
    pub const HS: u32 = 1 << 1;
    pub const DS: u32 = 1 << 2;
    pub const GS: u32 = 1 << 3;
    pub const PS: u32 = 1 << 4;
    pub const MS: u32 = 1 << 5;
    pub const AS: u32 = 1 << 6;
}

/// Errors returned while parsing or compiling loose-pieces pipeline descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PieceError {
    /// Descriptor byte length did not match `0x218` (compute) or `0x1c8` (graphics).
    InvalidSize { expected: usize, actual: usize },
    /// Descriptor had an invalid or unsupported stage mask (e.g., 0).
    EmptyStageMask,
    /// A referenced shader slice had zero length or non-4-byte alignment.
    InvalidShaderSlice {
        stage: &'static str,
        byte_len: usize,
    },
    /// Workgroup dimensions in a compute piece were zero.
    ZeroWorkgroupDim([u32; 3]),
}

impl std::fmt::Display for PieceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSize { expected, actual } => {
                write!(
                    f,
                    "invalid loose-piece descriptor size: expected 0x{expected:x}, got 0x{actual:x}"
                )
            }
            Self::EmptyStageMask => {
                write!(f, "loose-piece graphics descriptor has empty stage mask")
            }
            Self::InvalidShaderSlice { stage, byte_len } => {
                write!(
                    f,
                    "invalid loose-piece shader slice for {stage}: {byte_len} bytes"
                )
            }
            Self::ZeroWorkgroupDim(dims) => {
                write!(
                    f,
                    "compute loose-piece has zero workgroup dimension: {dims:?}"
                )
            }
        }
    }
}

impl std::error::Error for PieceError {}

/// Parsed `0x218`-byte loose-pieces compute pipeline descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputePieceDesc {
    /// Guest virtual address of the compute shader code.
    pub code_va: u64,
    /// Byte length of the compute shader code (4-byte aligned).
    pub code_bytes: u32,
    /// Compute workgroup dimensions `[x, y, z]`.
    pub workgroup_size: [u32; 3],
    /// Declared LDS (group shared memory) size in bytes.
    pub lds_bytes: u32,
    /// Wavefront size (`32` or `64`).
    pub wave_size: u32,
    /// Root signature hash associated with this pipeline.
    pub root_sig_hash: u64,
    /// Number of user-data SGPRs declared by the compute shader.
    pub user_sgprs: u32,
}

/// Parsed `0x1c8`-byte loose-pieces graphics pipeline descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphicsPieceDesc {
    /// Bitmask of active graphics stages (`stage_bits::*`).
    pub stage_mask: u32,
    /// Guest virtual addresses for `[VS, HS, DS, GS, PS, MS, AS]`.
    pub stage_va: [u64; 7],
    /// Byte lengths for `[VS, HS, DS, GS, PS, MS, AS]`.
    pub stage_bytes: [u32; 7],
    /// Hardware `DB_SHADER_CONTROL` register value (bit 12 = `DEPTH_BEFORE_SHADER`).
    pub db_shader_control: u32,
    /// Hardware `SPI_PS_INPUT_ENA` register value.
    pub spi_ps_input_ena: u32,
    /// Root signature hash associated with this pipeline.
    pub root_sig_hash: u64,
    /// Render target format mask (up to 8 MRTs).
    pub rt_mask: u32,
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

impl ComputePieceDesc {
    /// Parses a `0x218`-byte loose-pieces compute descriptor.
    pub fn parse(raw: &[u8]) -> Result<Self, PieceError> {
        if raw.len() != COMPUTE_PIECE_BYTES {
            return Err(PieceError::InvalidSize {
                expected: COMPUTE_PIECE_BYTES,
                actual: raw.len(),
            });
        }
        let code_va = read_u64_le(raw, 0x00);
        let code_bytes = read_u32_le(raw, 0x08);
        let wg_x = read_u32_le(raw, 0x10).max(1);
        let wg_y = read_u32_le(raw, 0x14).max(1);
        let wg_z = read_u32_le(raw, 0x18).max(1);
        let lds_bytes = read_u32_le(raw, 0x1c);
        let wave_raw = read_u32_le(raw, 0x20);
        let wave_size = if wave_raw == 32 { 32 } else { 64 };
        let user_sgprs = read_u32_le(raw, 0x24).min(16);
        let root_sig_hash = read_u64_le(raw, 0x28);

        if code_bytes == 0 || !code_bytes.is_multiple_of(4) {
            return Err(PieceError::InvalidShaderSlice {
                stage: "CS",
                byte_len: code_bytes as usize,
            });
        }

        Ok(Self {
            code_va,
            code_bytes,
            workgroup_size: [wg_x, wg_y, wg_z],
            lds_bytes,
            wave_size,
            root_sig_hash,
            user_sgprs,
        })
    }

    /// Computes a deterministic 64-bit cache key for this loose compute piece.
    pub fn cache_key(&self, code_words: &[u32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64
            ^ u64::from(COMPILER_VERSION)
            ^ (0x218u64 << 48)
            ^ self.root_sig_hash;
        for v in [
            self.workgroup_size[0],
            self.workgroup_size[1],
            self.workgroup_size[2],
            self.lds_bytes,
            self.wave_size,
            self.user_sgprs,
        ] {
            h ^= u64::from(v);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for &w in code_words {
            h ^= u64::from(w);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
}

impl GraphicsPieceDesc {
    /// Parses a `0x1c8`-byte loose-pieces graphics descriptor.
    pub fn parse(raw: &[u8]) -> Result<Self, PieceError> {
        if raw.len() != GRAPHICS_PIECE_BYTES {
            return Err(PieceError::InvalidSize {
                expected: GRAPHICS_PIECE_BYTES,
                actual: raw.len(),
            });
        }
        let stage_mask = read_u32_le(raw, 0x00);
        if stage_mask == 0 {
            return Err(PieceError::EmptyStageMask);
        }
        let mut stage_va = [0u64; 7];
        let mut stage_bytes = [0u32; 7];
        for i in 0..7 {
            stage_va[i] = read_u64_le(raw, 0x08 + i * 16);
            stage_bytes[i] = read_u32_le(raw, 0x10 + i * 16);
        }
        let db_shader_control = read_u32_le(raw, 0x80);
        let spi_ps_input_ena = read_u32_le(raw, 0x84);
        let root_sig_hash = read_u64_le(raw, 0x88);
        let rt_mask = read_u32_le(raw, 0x90);

        Ok(Self {
            stage_mask,
            stage_va,
            stage_bytes,
            db_shader_control,
            spi_ps_input_ena,
            root_sig_hash,
            rt_mask,
        })
    }

    /// Returns `true` if `DB_SHADER_CONTROL` bit 12 (`DEPTH_BEFORE_SHADER`) is set.
    #[inline]
    pub const fn wants_early_depth(&self) -> bool {
        early_depth_affected(self.db_shader_control)
    }

    /// Computes a deterministic 64-bit cache key for this loose graphics piece,
    /// selectively mixing in `STRATA_EARLY_DEPTH` only when `DB_SHADER_CONTROL`
    /// bit 12 is set.
    pub fn cache_key(&self, stage_code: &[(&str, &[u32])]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64
            ^ u64::from(COMPILER_VERSION)
            ^ (0x1c8u64 << 48)
            ^ self.root_sig_hash;
        for v in [
            self.stage_mask,
            self.db_shader_control,
            self.spi_ps_input_ena,
            self.rt_mask,
        ] {
            h ^= u64::from(v);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        if self.wants_early_depth() && early_depth_enabled() {
            h ^= 0xE401_D3F7u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for (name, words) in stage_code {
            for b in name.as_bytes() {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            for &w in *words {
                h ^= u64::from(w);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }
}

/// Compiled output of a loose-pieces compute pipeline.
#[derive(Debug, Clone)]
pub struct CompiledComputePiece {
    pub desc: ComputePieceDesc,
    pub cache_key: u64,
    pub shader: CompiledShader,
}

/// Compiled output of a loose-pieces graphics pipeline (all 7 stages).
#[derive(Debug, Clone)]
pub struct CompiledGraphicsPiece {
    pub desc: GraphicsPieceDesc,
    pub cache_key: u64,
    pub vertex: Option<CompiledShader>,
    pub hull: Option<CompiledShader>,
    pub domain: Option<CompiledShader>,
    pub geometry: Option<CompiledShader>,
    pub pixel: Option<CompiledShader>,
    pub mesh: Option<CompiledShader>,
    pub amplification: Option<CompiledShader>,
}

/// All optional RDNA2 stage code slices for a `0x1c8` loose-pieces graphics pipeline.
#[derive(Debug, Clone, Copy, Default)]
pub struct GraphicsPieceStages<'a> {
    pub vs: Option<&'a [u32]>,
    pub hs: Option<&'a [u32]>,
    pub ds: Option<&'a [u32]>,
    pub gs: Option<&'a [u32]>,
    pub ps: Option<&'a [u32]>,
    pub ms: Option<&'a [u32]>,
    pub as_: Option<&'a [u32]>,
}

/// Compiles a loose-pieces compute pipeline from its `0x218` descriptor and
/// raw RDNA2 shader words.
pub fn compile_compute_piece(
    raw_desc: &[u8],
    code_words: &[u32],
    base_opts: &BuildOptions,
) -> Result<CompiledComputePiece, CompileError> {
    let desc = ComputePieceDesc::parse(raw_desc).map_err(|_| {
        CompileError::Lower(crate::ssa::LowerError::Unsupported {
            pc: 0,
            desc: "invalid loose-piece compute descriptor",
        })
    })?;
    let mut opts = base_opts.clone();
    opts.stage = Stage::Compute;
    let shader = compile_rdna2_with(code_words, desc.workgroup_size, &opts)?;
    let cache_key = desc.cache_key(code_words);
    Ok(CompiledComputePiece {
        desc,
        cache_key,
        shader,
    })
}

/// Compiles all present stages (VS/HS/DS/GS/PS/MS/AS) of a `0x1c8` loose-pieces
/// graphics pipeline.
pub fn compile_graphics_piece_all_stages(
    raw_desc: &[u8],
    stages: GraphicsPieceStages<'_>,
    base_opts: &BuildOptions,
) -> Result<CompiledGraphicsPiece, CompileError> {
    let desc = GraphicsPieceDesc::parse(raw_desc).map_err(|_| {
        CompileError::Lower(crate::ssa::LowerError::Unsupported {
            pc: 0,
            desc: "invalid loose-piece graphics descriptor",
        })
    })?;

    let compile_stage = |words: Option<&[u32]>,
                         stage: Stage,
                         early_depth: bool|
     -> Result<Option<CompiledShader>, CompileError> {
        let Some(w) = words else {
            return Ok(None);
        };
        let mut opts = base_opts.clone();
        opts.stage = stage;
        if early_depth {
            opts.early_fragment_tests = true;
        }
        Ok(Some(compile_rdna2_with(w, [1, 1, 1], &opts)?))
    };

    let vertex = compile_stage(stages.vs, Stage::Vertex, false)?;
    let hull = compile_stage(stages.hs, Stage::TessControl, false)?;
    let domain = compile_stage(stages.ds, Stage::TessEval, false)?;
    let geometry = compile_stage(stages.gs, Stage::Geometry, false)?;
    let pixel = compile_stage(
        stages.ps,
        Stage::Pixel,
        desc.wants_early_depth() && early_depth_enabled(),
    )?;
    let mesh = compile_stage(stages.ms, Stage::Mesh, false)?;
    let amplification = compile_stage(stages.as_, Stage::Task, false)?;

    let mut key_stages: Vec<(&str, &[u32])> = Vec::new();
    for (name, slice) in [
        ("VS", stages.vs),
        ("HS", stages.hs),
        ("DS", stages.ds),
        ("GS", stages.gs),
        ("PS", stages.ps),
        ("MS", stages.ms),
        ("AS", stages.as_),
    ] {
        if let Some(w) = slice {
            key_stages.push((name, w));
        }
    }
    let cache_key = desc.cache_key(&key_stages);

    Ok(CompiledGraphicsPiece {
        desc,
        cache_key,
        vertex,
        hull,
        domain,
        geometry,
        pixel,
        mesh,
        amplification,
    })
}

/// Compiles a loose-pieces graphics pipeline (VS + optional PS) from its
/// `0x1c8` descriptor and stage RDNA2 code slices.
pub fn compile_graphics_piece(
    raw_desc: &[u8],
    vs_words: Option<&[u32]>,
    ps_words: Option<&[u32]>,
    base_opts: &BuildOptions,
) -> Result<CompiledGraphicsPiece, CompileError> {
    compile_graphics_piece_all_stages(
        raw_desc,
        GraphicsPieceStages {
            vs: vs_words,
            ps: ps_words,
            ..Default::default()
        },
        base_opts,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_compute_raw(code_bytes: u32, wg: [u32; 3], lds: u32, wave: u32) -> Vec<u8> {
        let mut buf = vec![0u8; COMPUTE_PIECE_BYTES];
        buf[0x00..0x08].copy_from_slice(&0x0000_1000_0000_0000u64.to_le_bytes());
        buf[0x08..0x0c].copy_from_slice(&code_bytes.to_le_bytes());
        buf[0x10..0x14].copy_from_slice(&wg[0].to_le_bytes());
        buf[0x14..0x18].copy_from_slice(&wg[1].to_le_bytes());
        buf[0x18..0x1c].copy_from_slice(&wg[2].to_le_bytes());
        buf[0x1c..0x20].copy_from_slice(&lds.to_le_bytes());
        buf[0x20..0x24].copy_from_slice(&wave.to_le_bytes());
        buf[0x24..0x28].copy_from_slice(&8u32.to_le_bytes());
        buf[0x28..0x30].copy_from_slice(&0xdead_beef_cafe_babdu64.to_le_bytes());
        buf
    }

    fn make_graphics_raw(stage_mask: u32, db_shader_control: u32) -> Vec<u8> {
        let mut buf = vec![0u8; GRAPHICS_PIECE_BYTES];
        buf[0x00..0x04].copy_from_slice(&stage_mask.to_le_bytes());
        buf[0x08..0x10].copy_from_slice(&0x0000_2000_0000_0000u64.to_le_bytes());
        buf[0x10..0x14].copy_from_slice(&16u32.to_le_bytes());
        buf[0x80..0x84].copy_from_slice(&db_shader_control.to_le_bytes());
        buf[0x84..0x88].copy_from_slice(&0x0000_0003u32.to_le_bytes());
        buf[0x88..0x90].copy_from_slice(&0x1234_5678_9abc_def0u64.to_le_bytes());
        buf[0x90..0x94].copy_from_slice(&0x01u32.to_le_bytes());
        buf
    }

    #[test]
    fn parses_0x218_compute_and_rejects_wrong_size() {
        let raw = make_compute_raw(64, [8, 8, 1], 4096, 64);
        let desc = ComputePieceDesc::parse(&raw).expect("valid 0x218 compute piece");
        assert_eq!(desc.workgroup_size, [8, 8, 1]);
        assert_eq!(desc.lds_bytes, 4096);
        assert_eq!(desc.wave_size, 64);
        assert_eq!(desc.user_sgprs, 8);

        let err = ComputePieceDesc::parse(&raw[..0x100]).unwrap_err();
        assert_eq!(
            err,
            PieceError::InvalidSize {
                expected: COMPUTE_PIECE_BYTES,
                actual: 0x100
            }
        );
    }

    #[test]
    fn parses_0x1c8_graphics_and_detects_early_depth_bit12() {
        let raw_early = make_graphics_raw(
            stage_bits::VS | stage_bits::PS,
            DB_SHADER_CONTROL_DEPTH_BEFORE_SHADER,
        );
        let desc_early = GraphicsPieceDesc::parse(&raw_early).expect("valid 0x1c8 graphics piece");
        assert!(desc_early.wants_early_depth());

        let raw_late = make_graphics_raw(stage_bits::VS | stage_bits::PS, 0);
        let desc_late = GraphicsPieceDesc::parse(&raw_late).expect("valid 0x1c8 graphics piece");
        assert!(!desc_late.wants_early_depth());

        let empty = make_graphics_raw(0, 0);
        assert_eq!(
            GraphicsPieceDesc::parse(&empty).unwrap_err(),
            PieceError::EmptyStageMask
        );
    }

    #[test]
    fn compiles_loose_compute_piece_to_spirv() {
        // Minimal RDNA2 compute shader: s_endpgm (0xbf810000).
        let words = [0xbf81_0000u32];
        let raw = make_compute_raw(4, [64, 1, 1], 0, 64);
        let compiled =
            compile_compute_piece(&raw, &words, &BuildOptions::default()).expect("compile");
        assert!(!compiled.shader.spirv.is_empty());
        assert_eq!(compiled.shader.spirv[0], 0x0723_0203);
        assert_ne!(compiled.cache_key, 0);
    }
}
