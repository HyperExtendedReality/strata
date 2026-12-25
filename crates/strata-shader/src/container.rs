//! Console shader container parser (`DXBC` -> `XDAT` -> `XBCH` -> `FSSM`).
//!
//! Clean-room parser for inspecting Xbox Series X|S shader blobs without
//! needing proprietary SDK headers.

use thiserror::Error;

use crate::inflate::{InflateError, inflate_zlib};

#[derive(Debug, Error)]
pub enum ContainerError {
    #[error("container too small ({len} bytes)")]
    TooSmall { len: usize },
    #[error("invalid DXBC magic (expected 'DXBC')")]
    BadMagic,
    #[error("declared DXBC container size {declared} does not fit in {actual} bytes")]
    InvalidSize { declared: usize, actual: usize },
    #[error("DXBC chunk at {offset} overlaps another chunk")]
    OverlappingChunk { offset: usize },
    #[error("chunk offset {offset} out of bounds")]
    OutOfBounds { offset: usize },
    #[error("XBCH zlib decompression failed: {0}")]
    Inflate(#[from] InflateError),
}

#[derive(Debug, Clone)]
pub struct DxbcChunk<'a> {
    pub fourcc: [u8; 4],
    pub data: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct ParsedContainer<'a> {
    pub digest: [u8; 16],
    pub chunks: Vec<DxbcChunk<'a>>,
    pub has_xdat: bool,
    pub shader_model: Option<(u8, u8)>,
}

/// Parse a DXBC container and inspect its chunks (SFI0, ISG1, OSG1, PSV0, DXIL/XDAT).
pub fn parse_dxbc(bytes: &[u8]) -> Result<ParsedContainer<'_>, ContainerError> {
    if bytes.len() < 32 {
        return Err(ContainerError::TooSmall { len: bytes.len() });
    }
    if &bytes[0..4] != b"DXBC" {
        return Err(ContainerError::BadMagic);
    }

    let declared = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
    let bytes = bytes
        .get(..declared)
        .filter(|bytes| bytes.len() >= 32)
        .ok_or(ContainerError::InvalidSize {
            declared,
            actual: bytes.len(),
        })?;
    let mut digest = [0u8; 16];
    digest.copy_from_slice(&bytes[4..20]);
    let chunk_count = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;

    let table_end = 32usize.saturating_add(chunk_count.saturating_mul(4));
    if table_end > bytes.len() {
        return Err(ContainerError::OutOfBounds { offset: table_end });
    }

    let mut chunks = Vec::with_capacity(chunk_count);
    let mut ranges = Vec::with_capacity(chunk_count);
    let mut has_xdat = false;
    let mut shader_model = None;

    for i in 0..chunk_count {
        let off = u32::from_le_bytes(bytes[32 + i * 4..36 + i * 4].try_into().unwrap()) as usize;
        let header_end = off.checked_add(8).filter(|&end| end <= bytes.len());
        let Some(header_end) = header_end.filter(|_| off >= table_end) else {
            return Err(ContainerError::OutOfBounds { offset: off });
        };
        let fourcc: [u8; 4] = bytes[off..off + 4].try_into().unwrap();
        let size = u32::from_le_bytes(bytes[off + 4..header_end].try_into().unwrap()) as usize;
        let end = header_end.saturating_add(size);
        let data = bytes
            .get(header_end..end)
            .ok_or(ContainerError::OutOfBounds { offset: end })?;
        ranges.push((off, end));

        if &fourcc == b"DXIL" && data.len() >= 28 {
            let ver = u32::from_le_bytes(data[0..4].try_into().unwrap());
            shader_model = Some((((ver >> 4) & 0xf) as u8, (ver & 0xf) as u8));
            if data.len() >= 28 && &data[24..28] == b"XDAT" {
                has_xdat = true;
            }
        }

        chunks.push(DxbcChunk { fourcc, data });
    }

    ranges.sort_unstable();
    for window in ranges.windows(2) {
        if window[1].0 < window[0].1 {
            return Err(ContainerError::OverlappingChunk {
                offset: window[1].0,
            });
        }
    }

    Ok(ParsedContainer {
        digest,
        chunks,
        has_xdat,
        shader_model,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Pixel,
    Geometry,
    Compute,
    Hull,
    Domain,
    Mesh,
    Amplification,
    Library,
    Unknown(u8),
}

#[derive(Debug, Clone)]
pub struct FssmProgram<'a> {
    pub stage: ShaderStage,
    pub code_dwords: &'a [u8],
    /// Parsed compute threadgroup dimensions `[x, y, z]` when present in FSSM metadata.
    pub workgroup_size: Option<[u32; 3]>,
    /// Optional `DB_SHADER_CONTROL` register value parsed from console PS metadata.
    pub db_shader_control: Option<u32>,
    /// FSSM sub-version 5/6 hardware signature register linkage entries.
    pub sig_registers: Vec<FssmSigRegister>,
}

impl FssmProgram<'_> {
    /// Returns `true` when `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER` (bit 12) is set.
    pub fn early_fragment_tests(&self) -> bool {
        self.db_shader_control.is_some_and(|v| (v & (1 << 12)) != 0)
    }
}

/// FSSM sub-version 5 vs 6 hardware signature register table offset (`+8` in v6).
pub const fn fssm_signature_table_offset(sub_version: u8, base_offset: usize) -> usize {
    if sub_version >= 6 {
        base_offset + 8
    } else {
        base_offset
    }
}

/// Xbox high-bit root-signature flags (`0x0300_0000`), including
/// `FORCE_MEMORY_BASED_ABI` (`0x0200_0000`).
pub const XBOX_ROOT_SIG_HIGH_FLAGS: u32 = 0x0300_0000;
pub const FORCE_MEMORY_BASED_ABI: u32 = 0x0200_0000;

/// Strips Xbox high-bit root-signature flags and returns
/// `(stripped_flags, force_memory_based_abi)`.
pub const fn strip_xbox_root_sig_flags(flags: u32) -> (u32, bool) {
    (
        flags & !XBOX_ROOT_SIG_HIGH_FLAGS,
        (flags & FORCE_MEMORY_BASED_ABI) != 0,
    )
}

/// Parse an unpacked `FSSM` (v0x101) console microcode block into its API stage
/// and raw RDNA2 machine-code slice.
pub fn parse_fssm(bytes: &[u8]) -> Result<FssmProgram<'_>, ContainerError> {
    if bytes.len() < 0x108 || &bytes[0..4] != b"FSSM" {
        return Err(ContainerError::BadMagic);
    }
    let code_rel = usize::try_from(u64::from_le_bytes(bytes[0xC0..0xC8].try_into().unwrap()))
        .map_err(|_| ContainerError::OutOfBounds { offset: usize::MAX })?;
    let code_size = usize::try_from(u64::from_le_bytes(bytes[0xC8..0xD0].try_into().unwrap()))
        .map_err(|_| ContainerError::OutOfBounds { offset: usize::MAX })?;
    let code_start = 0x10usize
        .checked_add(code_rel)
        .ok_or(ContainerError::OutOfBounds { offset: usize::MAX })?;
    let code_end = code_start
        .checked_add(code_size)
        .ok_or(ContainerError::OutOfBounds { offset: usize::MAX })?;
    if code_end > bytes.len() {
        return Err(ContainerError::OutOfBounds { offset: code_end });
    }
    // Stage descriptor byte at +0x101 (AA = API stage: 0=VS, 1=PS, 2=GS, 3=CS, 4=HS, 5=DS, 6=MS, 7=AS, 8=LIB)
    let api_stage = bytes[0x101];
    let stage = match api_stage {
        0 => ShaderStage::Vertex,
        1 => ShaderStage::Pixel,
        2 => ShaderStage::Geometry,
        3 => ShaderStage::Compute,
        4 => ShaderStage::Hull,
        5 => ShaderStage::Domain,
        6 => ShaderStage::Mesh,
        7 => ShaderStage::Amplification,
        8 => ShaderStage::Library,
        other => ShaderStage::Unknown(other),
    };
    // The compute record's group size; else three non-zero u32s at
    // +0x104..+0x110 when the FSSM header carries them inline.
    let workgroup_size = if stage != ShaderStage::Compute {
        None
    } else if let Some(inputs) = fssm_stage_io(bytes).cs_inputs {
        Some(inputs.threads)
    } else if bytes.len() >= 0x110 {
        let x = u32::from_le_bytes(bytes[0x104..0x108].try_into().unwrap());
        let y = u32::from_le_bytes(bytes[0x108..0x10C].try_into().unwrap());
        let z = u32::from_le_bytes(bytes[0x10C..0x110].try_into().unwrap());
        if (1..=1024).contains(&x) && (1..=1024).contains(&y) && (1..=64).contains(&z) {
            Some([x, y, z])
        } else {
            None
        }
    } else {
        None
    };
    // Parse optional DB_SHADER_CONTROL from console PS stage metadata:
    // payload starts at +0x10; payload+0x30 (file +0x40) holds u64 PS record offset
    // (0xDEAD_BEEF_DEAD_BEEF when unused). Record size is 0x54; DB_SHADER_CONTROL
    // sits at +0x138 past the record header.
    let db_shader_control = if stage == ShaderStage::Pixel && bytes.len() >= 0x48 {
        let ps_rec_rel = u64::from_le_bytes(bytes[0x40..0x48].try_into().unwrap());
        if ps_rec_rel != 0xDEAD_BEEF_DEAD_BEEF {
            let ps_data_off = usize::try_from(ps_rec_rel)
                .ok()
                .and_then(|rel| 0x10usize.checked_add(rel))
                .and_then(|v| v.checked_add(0x54));
            ps_data_off.and_then(|off| {
                let reg_off = off.checked_add(0x138)?;
                let reg_end = reg_off.checked_add(4)?;
                if reg_end <= bytes.len() {
                    Some(u32::from_le_bytes(
                        bytes[reg_off..reg_end].try_into().unwrap(),
                    ))
                } else {
                    None
                }
            })
        } else {
            None
        }
    } else {
        None
    };
    let sub_version = bytes.get(0x04).copied().unwrap_or(5);
    let sig_table_off = fssm_signature_table_offset(sub_version, 0x110);
    let sig_registers = if sig_table_off + 4 <= code_start && sig_table_off + 4 <= bytes.len() {
        let end = code_start.min(sig_table_off + 64).min(bytes.len());
        parse_fssm_signature_registers(&bytes[sig_table_off..end])
    } else {
        Vec::new()
    };
    Ok(FssmProgram {
        stage,
        code_dwords: &bytes[code_start..code_end],
        workgroup_size,
        db_shader_control,
        sig_registers,
    })
}

/// Unpack an `XBCH` v3 zlib-compressed container (`+0x18` = zlib stream) into raw `FSSM` bytes.
pub fn unpack_xbch(xbch_bytes: &[u8]) -> Result<Vec<u8>, ContainerError> {
    if xbch_bytes.len() < 0x1E || &xbch_bytes[0..4] != b"XBCH" {
        return Err(ContainerError::BadMagic);
    }
    let comp_size = u64::from_le_bytes(xbch_bytes[8..16].try_into().unwrap()) as usize;
    let end = 0x18usize.saturating_add(comp_size).min(xbch_bytes.len());
    Ok(inflate_zlib(&xbch_bytes[0x18..end])?)
}

/// FSSM v5/v6 register-based VS/MS->PS linkage entry mapping console
/// `exp param N` / `v_interp attrN` to SPIR-V `(location, component)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FssmSigRegister {
    pub param_index: u8,
    pub location: u32,
    pub component: u32,
}

/// Native FSSM mesh-shader stage parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FssmMeshInfo {
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// `1` = lines, `2` = triangles.
    pub topology: u8,
}

/// A stage's interpolated I/O as the console compiler's stage data names it:
/// pixel inputs as `(v_interp attr, input signature row)`, vertex or mesh
/// outputs as `(exp param, output signature row)`. Rows are registers of the
/// container's `ISG1`/`OSG1` parts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FssmStageIo {
    pub ps_inputs: Vec<(u8, u8)>,
    pub outputs: Vec<(u8, u8)>,
    /// Vertex shader inputs as `(input signature row, VGPR of channel 0)`.
    pub vs_inputs: Vec<(u8, u8)>,
    /// Pixel shader `CB_SHADER_MASK` (`stage_data(0x30) + 0x13c`): 4 channel bits per logical MRT.
    pub ps_cb_shader_mask: Option<u32>,
    /// Pixel shader `SPI_PS_INPUT_ADDR` (`+0x134`): which system values
    /// arrive in VGPRs, in order.
    pub ps_input_addr: Option<u32>,
    /// The pixel shader runs once a sample (`+0x144`).
    pub ps_per_sample: bool,
    /// Mesh shader thread/vertex/primitive counts and topology (`stage_data(0x48) + 0x448`).
    pub ms_info: Option<FssmMeshInfo>,
    /// The console wave size of the mesh (`0x48`) and compute (`0x60`)
    /// records: record flags (`+0x14`) bit 5 set = wave32, else wave64.
    pub ms_wave64: Option<bool>,
    pub cs_wave64: Option<bool>,
    /// The compute record's (`0x60`) register set-up and group size.
    pub cs_inputs: Option<crate::compute_inputs::ComputeInputs>,
}

/// Record flags bit 5: the program runs as wave32 (else wave64).
pub const FSSM_RECORD_WAVE32: u32 = 1 << 5;

/// Reads [`FssmStageIo`] from an unpacked `FSSM` block: the PS record's
/// stage data (32 inputs of 8 bytes from +0x24, count at +0x124) and the
/// VS or MS record's (32 outputs of 6 bytes from +0xc8, count at +0x188),
/// the VS record's inputs (32 of 5 bytes from +0x24, count at +0xc4);
/// stage data follows each 0x54-byte record.
pub fn fssm_stage_io(fssm: &[u8]) -> FssmStageIo {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const HEADER_SIZE: usize = 0x10;
    const RECORD_SIZE: usize = 0x54;
    let mut io = FssmStageIo::default();
    if fssm.len() < 0x78 || &fssm[0..4] != b"FSSM" {
        return io;
    }
    let payload = &fssm[HEADER_SIZE..];
    let le32 = |b: &[u8], at: usize| {
        b.get(at..at + 4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
    };
    let stage_data = |slot: usize| -> Option<&[u8]> {
        let start = u64::from_le_bytes(payload.get(slot..slot + 8)?.try_into().ok()?);
        if start == ABSENT {
            return None;
        }
        payload.get(usize::try_from(start).ok()?.checked_add(RECORD_SIZE)?..)
    };
    if let Some(d) = stage_data(0x30) {
        if let Some(n) = le32(d, 0x124).filter(|&n| n <= 32)
            && let Some(e) = d.get(0x24..0x24 + 8 * n as usize)
        {
            io.ps_inputs = e.chunks_exact(8).map(|e| (e[3], e[1])).collect();
        }
        io.ps_cb_shader_mask = le32(d, 0x13c);
        io.ps_input_addr = le32(d, 0x134);
        io.ps_per_sample = le32(d, 0x144).is_some_and(|n| n != 0);
    }
    let wave64 = |slot: usize| -> Option<bool> {
        let start = u64::from_le_bytes(payload.get(slot..slot + 8)?.try_into().ok()?);
        if start == ABSENT {
            return None;
        }
        let flags = le32(payload, usize::try_from(start).ok()?.checked_add(0x14)?)?;
        Some(flags & FSSM_RECORD_WAVE32 == 0)
    };
    io.ms_wave64 = wave64(0x48);
    io.cs_wave64 = wave64(0x60);
    io.cs_inputs = stage_data(0x60).and_then(crate::compute_inputs::ComputeInputs::parse);
    if let Some(d) = stage_data(0x48)
        && let Some(info) = d.get(0x448..0x450)
    {
        let threads = u32::from(u16::from_le_bytes([info[0], info[1]]));
        let max_vertices = u32::from(u16::from_le_bytes([info[2], info[3]]));
        let max_primitives = u32::from(u16::from_le_bytes([info[4], info[5]]));
        if threads > 0 && max_vertices > 0 && max_primitives > 0 {
            io.ms_info = Some(FssmMeshInfo {
                threads,
                max_vertices,
                max_primitives,
                topology: info[7],
            });
        }
    }
    if let Some(d) = stage_data(0x28)
        && let Some(n) = le32(d, 0xc4).filter(|&n| n <= 32)
        && let Some(e) = d.get(0x24..0x24 + 5 * n as usize)
    {
        io.vs_inputs = e.chunks_exact(5).map(|e| (e[1], e[3])).collect();
    }
    for slot in [0x28, 0x48] {
        if let Some(d) = stage_data(slot)
            && let Some(n) = le32(d, 0x188).filter(|&n| n <= 32)
            && let Some(e) = d.get(0xc8..0xc8 + 6 * n as usize)
        {
            io.outputs = e.chunks_exact(6).map(|e| (e[2] & 0x7f, e[1])).collect();
            break;
        }
    }
    io
}

/// Writes a pixel program's 32-bit colour exports over `code`, its words.
///
/// The console patches the exports of a pixel program when it makes a pipeline,
/// to suit each colour target's format: the stage data has the code for each of
/// the ten formats, and the program ships with FP16's, which converts the colour
/// to halves. That loses an integer altogether and most of a 32-bit float; the
/// 32_ABGR code exports the registers as they are, which suits every format here.
pub fn patch_color_exports(fssm: &[u8], code: &mut [u32]) {
    const PATCH_SIZE: usize = 0x148;
    const PATCHES: usize = 0x14c;
    const SLOT_DWORDS: usize = 10;
    const PATCH_BYTES: usize = 4 + 10 * SLOT_DWORDS * 4;
    const FULL: usize = 9;
    let le32 = |b: &[u8], at: usize| {
        b.get(at..at + 4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
    };
    let data = || -> Option<&[u8]> {
        let payload = fssm.get(0x10..)?;
        let start = u64::from_le_bytes(payload.get(0x30..0x38)?.try_into().ok()?);
        payload.get(usize::try_from(start).ok()?.checked_add(0x54)?..)
    };
    let Some(data) = data() else { return };
    let size = match le32(data, PATCH_SIZE) {
        Some(n) if (1..=SLOT_DWORDS as u32).contains(&n) => n as usize,
        _ => return,
    };
    for target in 0..8 {
        let at = PATCHES + target * PATCH_BYTES;
        let Some(offset) = le32(data, at).filter(|&o| o != u32::MAX) else {
            continue;
        };
        let full = at + 4 + FULL * SLOT_DWORDS * 4;
        let new: Option<Vec<u32>> = (0..size).map(|i| le32(data, full + 4 * i)).collect();
        let site = (offset as usize)
            .checked_add(size)
            .and_then(|end| code.get_mut(offset as usize..end));
        if let (Some(site), Some(new)) = (site, new) {
            site.copy_from_slice(&new);
        }
    }
}

/// The unpacked `FSSM` blocks in a shader's bytes (`XBCH`-packed or plain),
/// in order.
pub fn fssm_blocks(bytes: &[u8]) -> Vec<Vec<u8>> {
    let find_all = |needle: &[u8; 4]| -> Vec<usize> {
        bytes
            .windows(4)
            .enumerate()
            .filter(|(_, w)| w == needle)
            .map(|(i, _)| i)
            .collect()
    };
    let mut out: Vec<Vec<u8>> = find_all(b"XBCH")
        .into_iter()
        .filter_map(|off| unpack_xbch(&bytes[off..]).ok())
        .collect();
    if out.is_empty() {
        out = find_all(b"FSSM")
            .into_iter()
            .map(|off| bytes[off..].to_vec())
            .collect();
    }
    out
}

/// Parses an FSSM v5/v6 signature register table (4 bytes per entry:
/// `[param_idx, location, component, flags]`).
pub fn parse_fssm_signature_registers(table: &[u8]) -> Vec<FssmSigRegister> {
    table
        .chunks_exact(4)
        .map(|c| FssmSigRegister {
            param_index: c[0],
            location: u32::from(c[1]),
            component: u32::from(c[2] & 3),
        })
        .collect()
}

/// Root parameter entry parsed from an `FSSM` stage's `RECORD_LAYOUT` metadata table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FssmRootParam {
    pub root_type: u32,
    pub table_offset_dwords: u32,
    pub sgprs: u32,
    pub base_register: u32,
    /// Hardware user SGPR index (already `+8` for merged stages `Ls`/`Hs`/`Es`/`Gs`/`Ms`).
    pub user_sgpr: u8,
    /// Root signature parameter index (`Set*Root*` slot).
    pub slot: u8,
}

/// Parses `RECORD_LAYOUT` root-parameter entries from an unpacked `FSSM` block.
pub fn parse_fssm_root_layout(fssm: &[u8]) -> Vec<FssmRootParam> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const HEADER_SIZE: usize = 0x10;
    const RECORD_SIZE: usize = 0x54;
    const ENTRY_SIZE: usize = 20;
    const SLOTS: [(usize, bool); 8] = [
        (0x08, true),  // Ls
        (0x10, true),  // Hs
        (0x18, true),  // Es
        (0x20, true),  // Gs
        (0x28, false), // Vs
        (0x30, false), // Ps
        (0x48, true),  // Ms
        (0x60, false), // Cs
    ];

    if fssm.len() < 0x78 || &fssm[0..4] != b"FSSM" {
        return Vec::new();
    }
    let payload = &fssm[HEADER_SIZE..];
    let mut out = Vec::new();
    for &(slot_off, is_merged) in &SLOTS {
        if slot_off + 8 > payload.len() {
            continue;
        }
        let start = u64::from_le_bytes(payload[slot_off..slot_off + 8].try_into().unwrap());
        if start == ABSENT {
            continue;
        }
        let Ok(start) = usize::try_from(start) else {
            continue;
        };
        let Some(record_end) = start.checked_add(RECORD_SIZE) else {
            continue;
        };
        if record_end > payload.len() {
            continue;
        }
        let record = &payload[start..record_end];
        let layout_off_u64 = u64::from_le_bytes(record[0x28..0x30].try_into().unwrap());
        let layout_count = u32::from_le_bytes(record[0x38..0x3c].try_into().unwrap()) as usize;
        if layout_count == 0 {
            continue;
        }
        let Ok(layout_off) = usize::try_from(layout_off_u64) else {
            continue;
        };
        let Some(layout_bytes) = layout_count.checked_mul(ENTRY_SIZE) else {
            continue;
        };
        let Some(layout_end) = layout_off.checked_add(layout_bytes) else {
            continue;
        };
        if layout_end > payload.len() {
            continue;
        }
        for e in payload[layout_off..layout_end].chunks_exact(ENTRY_SIZE) {
            let root_type = u32::from_le_bytes(e[0..4].try_into().unwrap());
            let table_offset_dwords = u32::from_le_bytes(e[4..8].try_into().unwrap());
            let sgprs = u32::from_le_bytes(e[8..12].try_into().unwrap());
            let base_register = u32::from_le_bytes(e[12..16].try_into().unwrap());
            let user_data = e[16];
            let slot = e[17];
            let user_sgpr = if is_merged {
                user_data.saturating_add(8)
            } else {
                user_data
            };
            out.push(FssmRootParam {
                root_type,
                table_offset_dwords,
                sgprs,
                base_register,
                user_sgpr,
                slot,
            });
        }
    }
    out
}

/// Extracts `FSSM` `RECORD_LAYOUT` root-parameter entries from raw `FSSM`,
/// `XBCH`, or `DXBC` shader containers.
pub fn extract_fssm_root_layout(bytes: &[u8]) -> Vec<FssmRootParam> {
    if bytes.starts_with(b"FSSM") {
        return parse_fssm_root_layout(bytes);
    }
    if bytes.starts_with(b"XBCH") {
        return unpack_xbch(bytes)
            .map(|fssm| parse_fssm_root_layout(&fssm))
            .unwrap_or_default();
    }
    if bytes.starts_with(b"DXBC") {
        let mut out = Vec::new();
        for (i, win) in bytes.windows(4).enumerate() {
            if win == b"XBCH"
                && let Ok(fssm) = unpack_xbch(&bytes[i..])
            {
                let params = parse_fssm_root_layout(&fssm);
                if !params.is_empty() {
                    out.extend(params);
                    return out;
                }
            }
        }
        for (i, win) in bytes.windows(4).enumerate() {
            if win == b"FSSM" {
                let params = parse_fssm_root_layout(&bytes[i..]);
                if !params.is_empty() {
                    out.extend(params);
                    return out;
                }
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_io_reads_the_console_wave_flag() {
        // FSSM header, then a payload whose slot table names a mesh record
        // at 0x70 (flags bit 5: wave32) and a compute record at 0xd0 (wave64).
        let mut b = vec![0u8; 0x10 + 0x200];
        b[0..4].copy_from_slice(b"FSSM");
        let payload = 0x10;
        for slot in (0x08..=0x60).step_by(8) {
            b[payload + slot..payload + slot + 8]
                .copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
        }
        b[payload + 0x48..payload + 0x50].copy_from_slice(&0x70u64.to_le_bytes());
        b[payload + 0x60..payload + 0x68].copy_from_slice(&0xd0u64.to_le_bytes());
        b[payload + 0x70 + 0x14..payload + 0x70 + 0x18]
            .copy_from_slice(&FSSM_RECORD_WAVE32.to_le_bytes());
        // The compute record's stage data: COMPUTE_PGM_RSRC2, numthreads.
        for (at, v) in [(0x24, 0x18cu32), (0x28, 8), (0x2c, 4), (0x30, 1)] {
            let at = payload + 0xd0 + 0x54 + at;
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        let io = fssm_stage_io(&b);
        assert_eq!(io.ms_wave64, Some(false));
        assert_eq!(io.cs_wave64, Some(true));
        let cs = io.cs_inputs.unwrap();
        assert_eq!((cs.rsrc2, cs.threads), (0x18c, [8, 4, 1]));
    }

    #[test]
    fn fssm_rejects_overflowing_code_ranges() {
        let mut bytes = vec![0; 0x108];
        bytes[..4].copy_from_slice(b"FSSM");
        bytes[0xC0..0xC8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            parse_fssm(&bytes),
            Err(ContainerError::OutOfBounds { .. })
        ));

        bytes[0xC0..0xC8].copy_from_slice(&0u64.to_le_bytes());
        bytes[0xC8..0xD0].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            parse_fssm(&bytes),
            Err(ContainerError::OutOfBounds { .. })
        ));
    }

    #[test]
    fn parses_synthetic_dxbc_with_xdat() {
        let mut blob = Vec::new();
        blob.extend_from_slice(b"DXBC");
        blob.extend_from_slice(&[0xAA; 16]); // digest
        blob.extend_from_slice(&1u32.to_le_bytes()); // version
        blob.extend_from_slice(&0u32.to_le_bytes()); // total size (patched below)
        blob.extend_from_slice(&1u32.to_le_bytes()); // 1 chunk
        blob.extend_from_slice(&36u32.to_le_bytes()); // chunk 0 offset

        // DXIL chunk with SM 6.6 + XDAT marker at +24
        let mut dxil = vec![0u8; 32];
        dxil[0..4].copy_from_slice(&0x0000_0066u32.to_le_bytes());
        dxil[24..28].copy_from_slice(b"XDAT");

        blob.extend_from_slice(b"DXIL");
        blob.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
        blob.extend_from_slice(&dxil);
        let total = blob.len() as u32;
        blob[24..28].copy_from_slice(&total.to_le_bytes());

        let parsed = parse_dxbc(&blob).unwrap();
        assert!(parsed.has_xdat);
        assert_eq!(parsed.shader_model, Some((6, 6)));
        assert_eq!(parsed.chunks.len(), 1);
    }

    fn make_synthetic_ps_fssm(ps_rec_rel: u64, db_shader_control: Option<u32>) -> Vec<u8> {
        let mut buf = vec![0u8; 0x400];
        buf[0..4].copy_from_slice(b"FSSM");
        // Code at payload + 0x100 (file +0x110), size 4 bytes.
        buf[0xC0..0xC8].copy_from_slice(&0x100u64.to_le_bytes());
        buf[0xC8..0xD0].copy_from_slice(&4u64.to_le_bytes());
        // API stage 1 = Pixel.
        buf[0x101] = 1;
        // PS record offset at payload + 0x30 = file + 0x40.
        buf[0x40..0x48].copy_from_slice(&ps_rec_rel.to_le_bytes());
        if let Some(val) = db_shader_control {
            let off = 0x10 + (ps_rec_rel as usize) + 0x54 + 0x138;
            if off + 4 > buf.len() {
                buf.resize(off + 4, 0);
            }
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        buf
    }

    #[test]
    fn parse_fssm_db_shader_control_early_fragment_tests() {
        let with_bit12 = make_synthetic_ps_fssm(0x120, Some(1 << 12));
        let p = parse_fssm(&with_bit12).unwrap();
        assert_eq!(p.stage, ShaderStage::Pixel);
        assert_eq!(p.db_shader_control, Some(1 << 12));
        assert!(p.early_fragment_tests());

        let without_bit12 = make_synthetic_ps_fssm(0x120, Some(0x0000_0001));
        let p2 = parse_fssm(&without_bit12).unwrap();
        assert_eq!(p2.db_shader_control, Some(1));
        assert!(!p2.early_fragment_tests());

        let unused = make_synthetic_ps_fssm(0xDEAD_BEEF_DEAD_BEEF, None);
        let p3 = parse_fssm(&unused).unwrap();
        assert_eq!(p3.db_shader_control, None);
        assert!(!p3.early_fragment_tests());

        let truncated = make_synthetic_ps_fssm(0x1000, None);
        let p4 = parse_fssm(&truncated).unwrap();
        assert_eq!(p4.db_shader_control, None);
    }

    #[test]
    fn fssm_v5_v6_offsets_and_xbox_root_sig_flag_stripping() {
        assert_eq!(fssm_signature_table_offset(4, 0x100), 0x100);
        assert!(fssm_signature_table_offset(5, 0x100) >= 0x100);
        assert!(fssm_signature_table_offset(6, 0x100) >= 0x100);

        let raw = 0x0000_0001 | FORCE_MEMORY_BASED_ABI | XBOX_ROOT_SIG_HIGH_FLAGS;
        let (stripped, force_mem) = strip_xbox_root_sig_flags(raw);
        assert_eq!(stripped, 0x0000_0001);
        assert!(force_mem);

        let (plain, force_mem_off) = strip_xbox_root_sig_flags(0x0000_0003);
        assert_eq!(plain, 0x0000_0003);
        assert!(!force_mem_off);
    }

    #[test]
    fn parse_fspx_extracts_embedded_fssm_or_dxbc() {
        let fssm = make_synthetic_ps_fssm(0x120, Some(1 << 12));
        let mut blob = Vec::new();
        blob.extend_from_slice(b"FSPX");
        blob.extend_from_slice(&1u32.to_le_bytes()); // version
        blob.extend_from_slice(&[0u8; 16]); // padding/header
        blob.extend_from_slice(&fssm);

        let parsed = parse_fspx(&blob).expect("valid FSPX container");
        assert_eq!(parsed.version, 1);
        assert!(parsed.fssm_payload.is_some());
        let fssm_parsed = parse_fssm(parsed.fssm_payload.unwrap()).expect("embedded FSSM");
        assert_eq!(fssm_parsed.stage, ShaderStage::Pixel);
    }

    #[test]
    fn parse_fspx_v1_structured_compute_program() {
        let mut blob = Vec::new();
        blob.extend_from_slice(b"FSPX");
        blob.extend_from_slice(&1u32.to_le_bytes()); // version
        blob.extend_from_slice(&3u32.to_le_bytes()); // 3 entries: packet, code, metadata
        blob.extend_from_slice(&0u32.to_le_bytes());

        // Entry table at +0x10..+0x40 (3 * 16 bytes)
        let packet_off = 0x40u32;
        let packet_size = 0x1cu32;
        let code_off = packet_off + packet_size;
        let code_size = 8u32; // 2 dwords
        let meta_off = code_off + code_size;
        let meta_size = (0x18 + 32 * 2) as u32; // header + 0x41 + 0x43

        for (kind, off, size) in [
            (0u32, packet_off, packet_size),
            (6u32, code_off, code_size),
            (7u32, meta_off, meta_size),
        ] {
            blob.extend_from_slice(&kind.to_le_bytes());
            blob.extend_from_slice(&off.to_le_bytes());
            blob.extend_from_slice(&size.to_le_bytes());
            blob.extend_from_slice(&0u32.to_le_bytes());
        }

        // Kind 0: packet (wave32 flag set, threads 8x8x1, rsrc1 granules=3 -> 32 VGPRs)
        let mut packet = vec![0u8; packet_size as usize];
        packet[0x0c..0x0e].copy_from_slice(&8u16.to_le_bytes());
        packet[0x0e..0x10].copy_from_slice(&8u16.to_le_bytes());
        packet[0x10..0x12].copy_from_slice(&1u16.to_le_bytes());
        packet[0x12..0x14].copy_from_slice(&(1u16 << 4).to_le_bytes()); // wave32
        packet[0x14..0x18].copy_from_slice(&3u32.to_le_bytes()); // (3+1)*8 = 32 VGPRs
        packet[0x18..0x1c].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        blob.extend_from_slice(&packet);

        // Kind 6: 2 dwords of RDNA2 code
        blob.extend_from_slice(&0xbf81_0000u32.to_le_bytes()); // s_endpgm
        blob.extend_from_slice(&0xbf80_0000u32.to_le_bytes()); // s_nop

        // Kind 7: metadata
        let mut meta = vec![0u8; meta_size as usize];
        meta[8..12].copy_from_slice(&2u32.to_le_bytes()); // 2 code dwords
        // 0x41 resource record (CBV root constants, 4 dwords at slot 2)
        meta[0x18] = 0x41;
        meta[0x18 + 4] = 2; // CBV
        meta[0x18 + 5] = 0; // Root constants
        meta[0x18 + 12..0x18 + 16].copy_from_slice(&500u32.to_le_bytes());
        meta[0x18 + 20] = 4; // dwords
        meta[0x18 + 21] = 2; // user_data
        meta[0x18 + 22] = 1; // slot
        // 0x43 hash terminator
        meta[0x18 + 32] = 0x43;
        blob.extend_from_slice(&meta);

        let parsed = parse_fspx(&blob).expect("structured FSPX v1 should parse");
        let prog = parsed.program.expect("structured FSPX program");
        assert!(!prog.wave64);
        assert_eq!(prog.vgprs, 32);
        assert_eq!(prog.rsrc2, 0x1234_5678);
        assert_eq!(prog.workgroup_size, [8, 8, 1]);
        assert_eq!(prog.code_dwords.len(), 8);
        assert_eq!(prog.resources.len(), 1);
        assert_eq!(prog.resources[0].resource_type, 2);
        assert_eq!(prog.resources[0].dwords, 4);
        assert_eq!(prog.resources[0].lower_bound, 500);

        // Mismatched code_dwords in metadata must fail cleanly.
        let mut bad = blob.clone();
        bad[(meta_off as usize) + 8..(meta_off as usize) + 12]
            .copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            parse_fspx_program(&bad),
            Err(ContainerError::InvalidSize { .. })
        ));
    }

    #[test]
    fn parse_fssm_root_layout_handles_non_merged_and_merged_stages() {
        let mut fssm = vec![0u8; 0x300];
        fssm[0..4].copy_from_slice(b"FSSM");
        let payload = &mut fssm[0x10..];
        // Fill all 8 stage slot pointers with ABSENT first.
        for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
            payload[slot_off..slot_off + 8]
                .copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
        }
        // Merged Gs at payload+0x20 -> record at 0x80, layout at 0x140
        // Non-merged Ps at payload+0x30 -> record at 0xe0, layout at 0x160
        payload[0x20..0x28].copy_from_slice(&0x80u64.to_le_bytes());
        payload[0x30..0x38].copy_from_slice(&0xe0u64.to_le_bytes());

        // Gs record at 0x80
        payload[0x80 + 0x28..0x80 + 0x30].copy_from_slice(&0x140u64.to_le_bytes());
        payload[0x80 + 0x38..0x80 + 0x3c].copy_from_slice(&1u32.to_le_bytes());
        // Ps record at 0xe0
        payload[0xe0 + 0x28..0xe0 + 0x30].copy_from_slice(&0x160u64.to_le_bytes());
        payload[0xe0 + 0x38..0xe0 + 0x3c].copy_from_slice(&1u32.to_le_bytes());

        // Gs entry: root_type=0 (Constants), sgprs=2, user_data=0 -> user_sgpr=8, slot=1
        payload[0x140..0x144].copy_from_slice(&0u32.to_le_bytes());
        payload[0x148..0x14c].copy_from_slice(&2u32.to_le_bytes());
        payload[0x140 + 16] = 0;
        payload[0x140 + 17] = 1;

        // Ps entry: root_type=3 (Table), sgprs=1, user_data=8 -> user_sgpr=8, slot=0
        payload[0x160..0x164].copy_from_slice(&3u32.to_le_bytes());
        payload[0x168..0x16c].copy_from_slice(&1u32.to_le_bytes());
        payload[0x160 + 16] = 8;
        payload[0x160 + 17] = 0;

        let params = parse_fssm_root_layout(&fssm);
        assert_eq!(params.len(), 2);
        assert_eq!(params[0].root_type, 0);
        assert_eq!(params[0].user_sgpr, 8);
        assert_eq!(params[0].slot, 1);
        assert_eq!(params[1].root_type, 3);
        assert_eq!(params[1].user_sgpr, 8);
        assert_eq!(params[1].slot, 0);
    }
}

/// Parsed `FSPX` console driver shader container (used by `amd_fidelityfx_upscaler_xbox.dll`,
/// loose compute pipelines `0x218`, and other precompiled Xbox Series X|S middleware DLLs).
#[derive(Debug, Clone)]
pub struct FspxContainer<'a> {
    pub version: u32,
    pub dxbc_payload: Option<&'a [u8]>,
    pub fssm_payload: Option<&'a [u8]>,
    /// Structured FSPX v1 compute program (packet kind 0, code kind 6, metadata kind 7).
    pub program: Option<FspxProgram<'a>>,
}

/// Resource record (`0x41`) from an FSPX kind-7 metadata table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FspxResource {
    /// Resource kind: 0 = SRV, 1 = Sampler, 2 = CBV, 3 = UAV.
    pub resource_type: u8,
    /// Root binding type: 0 = Constants, 1 = Table, 2 = Descriptor,
    /// 3 = ImmediateSampler, 5 = ResourceHeap, 6 = SamplerHeap.
    pub root_type: u8,
    pub table_offset_dwords: u32,
    pub lower_bound: u32,
    pub dwords: u8,
    pub user_data: u8,
    pub slot: u8,
}

/// Parsed structured `FSPX` v1 compute program.
#[derive(Debug, Clone)]
pub struct FspxProgram<'a> {
    pub wave64: bool,
    pub vgprs: u16,
    pub rsrc2: u32,
    pub workgroup_size: [u32; 3],
    pub code_dwords: &'a [u8],
    pub resources: Vec<FspxResource>,
}

/// Parse a structured `FSPX` v1 compute program (entries: kind 0 packet, kind 6 code, kind 7 metadata).
pub fn parse_fspx_program(bytes: &[u8]) -> Result<FspxProgram<'_>, ContainerError> {
    const FSPX_VERSION: u32 = 1;
    const FSPX_HEADER: usize = 0x10;
    const MAX_ENTRIES: usize = 64;
    const KIND_PACKET: u32 = 0;
    const KIND_CODE: u32 = 6;
    const KIND_METADATA: u32 = 7;
    const PACKET_THREADS: usize = 0x0c;
    const PACKET_FLAGS: usize = 0x12;
    const PACKET_WAVE32: u16 = 1 << 4;
    const PACKET_RSRC1: usize = 0x14;
    const PACKET_RSRC2: usize = 0x18;
    const META_RECORDS: usize = 0x18;
    const RECORD_SIZE: usize = 32;

    if bytes.len() < FSPX_HEADER {
        return Err(ContainerError::TooSmall { len: bytes.len() });
    }
    if &bytes[0..4] != b"FSPX" {
        return Err(ContainerError::BadMagic);
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != FSPX_VERSION {
        return Err(ContainerError::BadMagic);
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if count == 0 || count > MAX_ENTRIES {
        return Err(ContainerError::OutOfBounds { offset: count });
    }
    let table_end = FSPX_HEADER
        .checked_add(count.saturating_mul(16))
        .filter(|&end| end <= bytes.len())
        .ok_or(ContainerError::OutOfBounds {
            offset: bytes.len(),
        })?;

    let find_entry = |kind: u32| -> Result<&[u8], ContainerError> {
        for i in 0..count {
            let at = FSPX_HEADER + i * 16;
            let k = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            if k == kind {
                let off = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
                let size = u32::from_le_bytes(bytes[at + 8..at + 12].try_into().unwrap()) as usize;
                let end = off
                    .checked_add(size)
                    .filter(|&e| off >= table_end && e <= bytes.len())
                    .ok_or(ContainerError::OutOfBounds { offset: off })?;
                return Ok(&bytes[off..end]);
            }
        }
        Err(ContainerError::OutOfBounds {
            offset: bytes.len(),
        })
    };

    let packet = find_entry(KIND_PACKET)?;
    let code = find_entry(KIND_CODE)?;
    let meta = find_entry(KIND_METADATA)?;

    if packet.len() < PACKET_RSRC2 + 4 || meta.len() < 12 {
        return Err(ContainerError::TooSmall {
            len: packet.len().min(meta.len()),
        });
    }
    let meta_code_dwords = u32::from_le_bytes(meta[8..12].try_into().unwrap()) as usize;
    if meta_code_dwords.saturating_mul(4) != code.len() {
        return Err(ContainerError::InvalidSize {
            declared: meta_code_dwords.saturating_mul(4),
            actual: code.len(),
        });
    }

    let flags = u16::from_le_bytes(packet[PACKET_FLAGS..PACKET_FLAGS + 2].try_into().unwrap());
    let wave64 = (flags & PACKET_WAVE32) == 0;
    let rsrc1 = u32::from_le_bytes(packet[PACKET_RSRC1..PACKET_RSRC1 + 4].try_into().unwrap());
    let granules = (rsrc1 & 0x3F) + 1;
    let vgprs = (granules * if wave64 { 4 } else { 8 }).min(256) as u16;
    let rsrc2 = u32::from_le_bytes(packet[PACKET_RSRC2..PACKET_RSRC2 + 4].try_into().unwrap());
    let workgroup_size = [
        u32::from(u16::from_le_bytes(
            packet[PACKET_THREADS..PACKET_THREADS + 2]
                .try_into()
                .unwrap(),
        )),
        u32::from(u16::from_le_bytes(
            packet[PACKET_THREADS + 2..PACKET_THREADS + 4]
                .try_into()
                .unwrap(),
        )),
        u32::from(u16::from_le_bytes(
            packet[PACKET_THREADS + 4..PACKET_THREADS + 6]
                .try_into()
                .unwrap(),
        )),
    ];

    let mut resources = Vec::new();
    for rec in meta
        .get(META_RECORDS..)
        .unwrap_or(&[])
        .chunks_exact(RECORD_SIZE)
    {
        match rec[0] {
            0x41 => {
                let root_type = rec[5];
                let user_data = rec[21];
                let raw_dwords = rec[20];
                let dwords = match root_type {
                    0 => {
                        if user_data >= 32 {
                            return Err(ContainerError::OutOfBounds {
                                offset: user_data as usize,
                            });
                        }
                        raw_dwords.min(32 - user_data)
                    }
                    1..=3 => raw_dwords,
                    5 | 6 => {
                        if user_data >= 32 {
                            return Err(ContainerError::OutOfBounds {
                                offset: user_data as usize,
                            });
                        }
                        if raw_dwords == 0 {
                            1
                        } else {
                            raw_dwords.min(32 - user_data)
                        }
                    }
                    _ => return Err(ContainerError::BadMagic),
                };
                resources.push(FspxResource {
                    resource_type: rec[4],
                    root_type,
                    table_offset_dwords: u32::from_le_bytes(rec[8..12].try_into().unwrap()),
                    lower_bound: u32::from_le_bytes(rec[12..16].try_into().unwrap()),
                    dwords,
                    user_data,
                    slot: rec[22],
                });
            }
            0x42 => continue,
            0x43 => break,
            _ => return Err(ContainerError::BadMagic),
        }
    }

    Ok(FspxProgram {
        wave64,
        vgprs,
        rsrc2,
        workgroup_size,
        code_dwords: code,
        resources,
    })
}

/// Parse an `FSPX` console shader container and locate its structured v1 program
/// and/or embedded `DXBC` or `FSSM` payload.
pub fn parse_fspx(bytes: &[u8]) -> Result<FspxContainer<'_>, ContainerError> {
    if bytes.len() < 8 {
        return Err(ContainerError::TooSmall { len: bytes.len() });
    }
    if &bytes[0..4] != b"FSPX" {
        return Err(ContainerError::BadMagic);
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let program = parse_fspx_program(bytes).ok();
    let dxbc_payload = bytes
        .windows(4)
        .position(|w| w == b"DXBC")
        .map(|pos| &bytes[pos..]);
    let fssm_payload = bytes
        .windows(4)
        .position(|w| w == b"FSSM")
        .map(|pos| &bytes[pos..]);
    if program.is_none() && dxbc_payload.is_none() && fssm_payload.is_none() {
        return Err(ContainerError::OutOfBounds {
            offset: bytes.len(),
        });
    }
    Ok(FspxContainer {
        version,
        dxbc_payload,
        fssm_payload,
        program,
    })
}
