//! DXIL container metadata and executable compute lowering for DXIL and
//! shader model 5.0 tokenized DXBC. Raw resources map to No-API root addresses.

use thiserror::Error;

use crate::container::{ParsedContainer, parse_dxbc};
#[derive(Debug, Error)]
pub enum DxilError {
    #[error("container error: {0}")]
    Container(#[from] crate::container::ContainerError),
    #[error("no DXIL chunk found in DXBC container")]
    NoDxilChunk,
    #[error("DXIL chunk too small ({0} bytes)")]
    TooSmall(usize),
    #[error("invalid DXIL magic (expected 'DXIL')")]
    BadDxilMagic,
    #[error("bitcode range out of bounds")]
    BitcodeOutOfBounds,
    #[error("invalid LLVM bitcode magic")]
    BadBitcodeMagic,
    #[error("DXIL executable lowering is unavailable for {0:?}")]
    UnsupportedStage(DxilStage),
    #[error("unsupported shader instruction: {0}")]
    UnsupportedInstruction(String),
    #[error("{0}")]
    InvalidProgram(&'static str),
    #[error("shader raw buffer {0:?} has no matching root descriptor")]
    UnboundBuffer(RawBuffer),
    #[error("DXC: {0}")]
    Compiler(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DxilStage {
    Pixel,
    Vertex,
    Geometry,
    Hull,
    Domain,
    Compute,
    Library,
    RayGeneration,
    Intersection,
    AnyHit,
    ClosestHit,
    Miss,
    Callable,
    Mesh,
    Amplification,
    Node,
    Unknown(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RawBuffer {
    Cbv { register: u32, space: u32 },
    Srv { register: u32, space: u32 },
    Uav { register: u32, space: u32 },
}

impl RawBuffer {
    pub fn writable(self) -> bool {
        matches!(self, Self::Uav { .. })
    }
}

/// A raw SRV/UAV device address supplied in two consecutive push dwords.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootBuffer {
    pub resource: RawBuffer,
    pub sgpr: u8,
}

#[derive(Debug, Clone)]
pub struct DxilProgram<'a> {
    pub stage: DxilStage,
    pub major: u8,
    pub minor: u8,
    pub bitcode: &'a [u8],
    pub num_inputs: u32,
    pub num_outputs: u32,
}

/// One serialized shader signature element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxSignatureElement {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub stream: u32,
    pub system_value: u32,
    pub component_type: u32,
    pub register: u32,
    pub mask: u8,
    /// Input components always read, or output components never written.
    pub usage_mask: u8,
    pub minimum_precision: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxStageSignature {
    pub stage: DxilStage,
    pub inputs: Vec<DxSignatureElement>,
    pub outputs: Vec<DxSignatureElement>,
    pub patch_constants_or_primitives: Vec<DxSignatureElement>,
    pub has_psv0: bool,
}

impl DxilStage {
    fn from_kind(kind: u16) -> Self {
        match kind {
            0 => Self::Pixel,
            1 => Self::Vertex,
            2 => Self::Geometry,
            3 => Self::Hull,
            4 => Self::Domain,
            5 => Self::Compute,
            6 => Self::Library,
            7 => Self::RayGeneration,
            8 => Self::Intersection,
            9 => Self::AnyHit,
            10 => Self::ClosestHit,
            11 => Self::Miss,
            12 => Self::Callable,
            13 => Self::Mesh,
            14 => Self::Amplification,
            15 => Self::Node,
            other => Self::Unknown(other),
        }
    }
}

impl DxilProgram<'_> {
    /// Reflect this stage's signature, including tessellation patch constants
    /// and mesh primitive outputs.
    pub fn stage_signature(&self, dxbc: &[u8]) -> Option<DxStageSignature> {
        reflect_dx_shader(dxbc)
            .ok()
            .filter(|signature| signature.stage == self.stage)
    }
}

/// Reflects stage and signature metadata from DXIL or tokenized DXBC.
pub fn reflect_dx_shader(bytes: &[u8]) -> Result<DxStageSignature, DxilError> {
    let container = parse_dxbc(bytes)?;
    if container
        .chunks
        .iter()
        .any(|chunk| &chunk.fourcc == b"DXIL")
    {
        let program = parse_dxil_program(&container)?;
        return reflect_signatures(&container, program.stage);
    }
    let version = container
        .chunks
        .iter()
        .find(|chunk| matches!(&chunk.fourcc, b"SHDR" | b"SHEX"))
        .and_then(|chunk| chunk.data.get(..4))
        .ok_or(DxilError::InvalidProgram(
            "missing tokenized DXBC program header",
        ))?;
    let kind = u16::from_le_bytes([version[2], version[3]]);
    // Legacy tokenized DXBC shader kinds end at compute.
    let stage = if kind <= 5 {
        DxilStage::from_kind(kind)
    } else {
        DxilStage::Unknown(kind)
    };
    reflect_signatures(&container, stage)
}

fn reflect_signatures(
    container: &ParsedContainer<'_>,
    stage: DxilStage,
) -> Result<DxStageSignature, DxilError> {
    let find = |kinds: &[[u8; 4]]| {
        kinds
            .iter()
            .find_map(|kind| container.chunks.iter().find(|chunk| chunk.fourcc == *kind))
    };
    let parse = |kinds: &[[u8; 4]]| {
        find(kinds).map_or_else(
            || Ok(Vec::new()),
            |chunk| parse_signature(chunk.data, chunk.fourcc),
        )
    };
    Ok(DxStageSignature {
        stage,
        inputs: parse(&[*b"ISG1", *b"ISGN"])?,
        outputs: parse(&[*b"OSG1", *b"OSG5", *b"OSGN"])?,
        patch_constants_or_primitives: parse(&[*b"PSG1", *b"PCSG"])?,
        has_psv0: find(&[*b"PSV0"]).is_some(),
    })
}

/// The colour targets a pixel shader writes integers to, as
/// `BuildOptions::ps_output_kinds` has them: two bits a target, 1 unsigned,
/// 2 signed.
pub fn integer_targets(ps: &[u8]) -> u16 {
    signature_part(ps, *b"OSG1")
        .iter()
        .filter(|e| e.register < 8 && e.semantic_name.eq_ignore_ascii_case("SV_Target"))
        .fold(0, |kinds, e| {
            let kind = match e.component_type {
                1 | 4 => 1,
                2 | 5 => 2,
                _ => 0,
            };
            kinds | kind << (2 * e.register)
        })
}

/// The elements of a container's signature part `fourcc` (`ISG1`, `OSG1`),
/// read directly (console containers carry stripped bitcode).
pub fn signature_part(bytes: &[u8], fourcc: [u8; 4]) -> Vec<DxSignatureElement> {
    let Ok(container) = parse_dxbc(bytes) else {
        return Vec::new();
    };
    container
        .chunks
        .iter()
        .find(|c| c.fourcc == fourcc)
        .and_then(|c| parse_signature(c.data, c.fourcc).ok())
        .unwrap_or_default()
}

fn parse_signature(bytes: &[u8], fourcc: [u8; 4]) -> Result<Vec<DxSignatureElement>, DxilError> {
    const BAD_SIGNATURE: DxilError = DxilError::InvalidProgram("malformed shader signature");
    let word = |offset| {
        let data: [u8; 4] = bytes.get(offset..offset + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(data))
    };
    let count = word(0).ok_or(BAD_SIGNATURE)? as usize;
    let offset = word(4).ok_or(BAD_SIGNATURE)? as usize;
    let has_stream = matches!(&fourcc, b"ISG1" | b"OSG1" | b"OSG5" | b"PSG1");
    let has_precision = matches!(&fourcc, b"ISG1" | b"OSG1" | b"PSG1");
    let entry_size = 24 + 4 * usize::from(has_stream) + 4 * usize::from(has_precision);
    let end = count
        .checked_mul(entry_size)
        .and_then(|size| offset.checked_add(size))
        .filter(|&end| end <= bytes.len() && offset >= 8 && offset % 4 == 0)
        .ok_or(BAD_SIGNATURE)?;
    let mut elements = Vec::with_capacity(count);
    for base in (offset..end).step_by(entry_size) {
        let field = base + 4 * usize::from(has_stream);
        let name_offset = word(field).ok_or(BAD_SIGNATURE)? as usize;
        let name = bytes
            .get(name_offset..)
            .filter(|_| name_offset >= end)
            .ok_or(BAD_SIGNATURE)?;
        let nul = name
            .iter()
            .position(|&byte| byte == 0)
            .ok_or(BAD_SIGNATURE)?;
        let semantic_name = std::str::from_utf8(&name[..nul])
            .ok()
            .filter(|name| !name.is_empty())
            .ok_or(BAD_SIGNATURE)?
            .to_owned();
        let mask = bytes[field + 20];
        let usage_mask = bytes[field + 21];
        if mask & !0xf != 0 || usage_mask & !0xf != 0 {
            return Err(BAD_SIGNATURE);
        }
        elements.push(DxSignatureElement {
            semantic_name,
            semantic_index: word(field + 4).ok_or(BAD_SIGNATURE)?,
            stream: if has_stream {
                word(base).ok_or(BAD_SIGNATURE)?
            } else {
                0
            },
            system_value: word(field + 8).ok_or(BAD_SIGNATURE)?,
            component_type: word(field + 12).ok_or(BAD_SIGNATURE)?,
            register: word(field + 16).ok_or(BAD_SIGNATURE)?,
            mask,
            usage_mask,
            minimum_precision: if has_precision {
                word(field + 24).ok_or(BAD_SIGNATURE)?
            } else {
                0
            },
        });
    }
    Ok(elements)
}

/// Parse a DXBC container's `DXIL` chunk and validate its LLVM 3.7 bitcode header.
pub fn parse_dxil(dxbc: &[u8]) -> Result<DxilProgram<'_>, DxilError> {
    let parsed = parse_dxbc(dxbc)?;
    let mut program = parse_dxil_program(&parsed)?;
    let signature = reflect_signatures(&parsed, program.stage)?;
    program.num_inputs = signature.inputs.len() as u32;
    program.num_outputs = signature.outputs.len() as u32;
    Ok(program)
}

fn parse_dxil_program<'a>(parsed: &ParsedContainer<'a>) -> Result<DxilProgram<'a>, DxilError> {
    let chunk = parsed
        .chunks
        .iter()
        .find(|c| &c.fourcc == b"DXIL")
        .ok_or(DxilError::NoDxilChunk)?;
    let data = chunk.data;
    if data.len() < 24 {
        return Err(DxilError::TooSmall(data.len()));
    }
    let program_words = u32::from_le_bytes(data[4..8].try_into().unwrap());
    let data = usize::try_from(program_words)
        .ok()
        .and_then(|words| words.checked_mul(4))
        .and_then(|bytes| data.get(..bytes))
        .filter(|data| data.len() >= 24)
        .ok_or(DxilError::InvalidProgram("invalid DXIL program length"))?;
    let ver = u32::from_le_bytes(data[0..4].try_into().unwrap());
    let kind = ((ver >> 16) & 0xffff) as u16;
    let major = ((ver >> 4) & 0xf) as u8;
    let minor = (ver & 0xf) as u8;
    let stage = DxilStage::from_kind(kind);
    if &data[8..12] != b"DXIL" {
        return Err(DxilError::BadDxilMagic);
    }
    let bc_off = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
    let bc_size = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
    let start = 8usize.saturating_add(bc_off);
    let end = start.saturating_add(bc_size);
    if start < 24 || end > data.len() || bc_size < 4 {
        return Err(DxilError::BitcodeOutOfBounds);
    }
    let bitcode = &data[start..end];
    const RAW_BITCODE_MAGIC: [u8; 4] = [b'B', b'C', 0xc0, 0xde];
    if bitcode.starts_with(&0x0b17_c0deu32.to_le_bytes()) {
        let header = bitcode.get(..20).ok_or(DxilError::BitcodeOutOfBounds)?;
        let offset = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
        let wrapped = offset
            .checked_add(len)
            .and_then(|end| bitcode.get(offset..end))
            .filter(|wrapped| offset >= header.len() && wrapped.len() >= 4)
            .ok_or(DxilError::BitcodeOutOfBounds)?;
        if !wrapped.starts_with(&RAW_BITCODE_MAGIC) {
            return Err(DxilError::BadBitcodeMagic);
        }
    } else if !bitcode.starts_with(&RAW_BITCODE_MAGIC) {
        return Err(DxilError::BadBitcodeMagic);
    }

    Ok(DxilProgram {
        stage,
        major,
        minor,
        bitcode,
        num_inputs: 0,
        num_outputs: 0,
    })
}

/// Compiles supported DXIL stages (Compute, Vertex, Pixel, Geometry, Hull,
/// Domain, Mesh, Amplification, Library) or tokenized DXBC compute.
pub fn compile_dxil_to_spirv(
    dxbc: &[u8],
    workgroup_size: [u32; 3],
) -> Result<(DxilStage, Vec<u32>), DxilError> {
    compile_dxil_to_spirv_with_bindings(dxbc, workgroup_size, &[])
}

/// Compiles supported DXIL stages with explicit BDA root bindings for
/// CBV/SRV/UAV resources.
pub fn compile_dxil_to_spirv_with_bindings(
    dxbc: &[u8],
    _workgroup_size: [u32; 3],
    bindings: &[RootBuffer],
) -> Result<(DxilStage, Vec<u32>), DxilError> {
    if dxbc.len() > 16 * 1024 * 1024 {
        return Err(DxilError::InvalidProgram("shader container exceeds 16 MiB"));
    }
    let signature = reflect_dx_shader(dxbc)?;
    let spirv = match signature.stage {
        DxilStage::Compute => compile_dx_compute(dxbc, bindings)?,
        DxilStage::Library => {
            parse_dxil(dxbc)?;
            let ir = disassemble_dxc(dxbc)?;
            crate::dx_compute::compile_ir(&ir, bindings)?
        }
        DxilStage::Vertex
        | DxilStage::Pixel
        | DxilStage::Geometry
        | DxilStage::Hull
        | DxilStage::Domain
        | DxilStage::Mesh
        | DxilStage::Amplification => {
            parse_dxil(dxbc)?;
            let ir = disassemble_dxc(dxbc)?;
            let varyings = match signature.stage {
                DxilStage::Vertex | DxilStage::Mesh => &signature.outputs,
                _ => &signature.inputs,
            };
            crate::dx_compute::compile_graphics(
                &ir,
                &signature,
                &varying_locations(varyings)?,
                bindings,
            )?
        }
        stage => return Err(DxilError::UnsupportedStage(stage)),
    };
    Ok((signature.stage, spirv))
}

pub(crate) type VaryingLocations = std::collections::BTreeMap<(u32, u8), u8>;

fn varying_locations(elements: &[DxSignatureElement]) -> Result<VaryingLocations, DxilError> {
    let mut locations = VaryingLocations::new();
    let varyings = elements
        .iter()
        .filter(|element| element.system_value == 0 && element.register < 32);
    let mut occupied = varyings
        .clone()
        .fold(0u32, |bits, element| bits | 1 << element.register);
    let mut register_masks = [0u8; 32];
    for element in varyings {
        let mask = &mut register_masks[element.register as usize];
        if element.mask == 0 || *mask & element.mask != 0 {
            return Err(DxilError::InvalidProgram("DXIL varying locations overlap"));
        }
        let location = if *mask == 0 {
            element.register
        } else {
            // Preserve existing register locations and give packed neighbors
            // their own slots so they can carry independent interpolation.
            let free = occupied.trailing_ones();
            if free >= 32 {
                return Err(DxilError::InvalidProgram(
                    "DXIL varying locations exceed 32",
                ));
            }
            occupied |= 1 << free;
            free
        };
        *mask |= element.mask;
        locations.insert((element.register, element.mask), location as u8);
    }
    Ok(locations)
}

/// Translates a DXIL vertex/pixel pair, linking user varyings by semantic.
pub fn compile_dxil_graphics_pair(
    vertex: &[u8],
    pixel: &[u8],
) -> Result<(Vec<u32>, Vec<u32>), DxilError> {
    compile_dxil_graphics_pair_with_bindings(vertex, pixel, &[], &[])
}

/// Translates a DXIL vertex/pixel pair with explicit BDA root bindings for
/// CBV/SRV/UAV resources, linking user varyings by semantic.
pub fn compile_dxil_graphics_pair_with_bindings(
    vertex: &[u8],
    pixel: &[u8],
    vertex_bindings: &[RootBuffer],
    pixel_bindings: &[RootBuffer],
) -> Result<(Vec<u32>, Vec<u32>), DxilError> {
    const LIMIT: usize = 16 * 1024 * 1024;
    if vertex.len() > LIMIT || pixel.len() > LIMIT {
        return Err(DxilError::InvalidProgram("shader container exceeds 16 MiB"));
    }
    if parse_dxil(vertex)?.stage != DxilStage::Vertex
        || parse_dxil(pixel)?.stage != DxilStage::Pixel
    {
        return Err(DxilError::InvalidProgram(
            "DXIL graphics PSO requires a vertex and pixel shader",
        ));
    }
    let vs = reflect_dx_shader(vertex)?;
    let ps = reflect_dx_shader(pixel)?;
    let vertex_locations = varying_locations(&vs.outputs)?;
    let mut locations = VaryingLocations::new();
    for input in ps
        .inputs
        .iter()
        .filter(|input| input.system_value == 0 && input.register < 32)
    {
        let matches = |output: &&DxSignatureElement| {
            output.system_value == 0
                && output.semantic_index == input.semantic_index
                && output
                    .semantic_name
                    .eq_ignore_ascii_case(&input.semantic_name)
        };
        let mut producer = vs.outputs.iter().filter(matches);
        let Some(output) = producer.next() else {
            return Err(DxilError::InvalidProgram(
                "DXIL pixel varying has no vertex output",
            ));
        };
        let location = vertex_locations
            .get(&(output.register, output.mask))
            .copied()
            .ok_or(DxilError::InvalidProgram(
                "DXIL varying signatures do not match",
            ))?;
        if producer.next().is_some()
            || input.mask.count_ones() > output.mask.count_ones()
            || input.component_type != output.component_type
            || locations
                .insert((input.register, input.mask), location)
                .is_some()
        {
            return Err(DxilError::InvalidProgram(
                "DXIL varying signatures do not match",
            ));
        }
    }
    let vertex = crate::dx_compute::compile_graphics(
        &disassemble_dxc(vertex)?,
        &vs,
        &vertex_locations,
        vertex_bindings,
    )?;
    let pixel = crate::dx_compute::compile_graphics(
        &disassemble_dxc(pixel)?,
        &ps,
        &locations,
        pixel_bindings,
    )?;
    Ok((vertex, pixel))
}

/// Compile DXIL or tokenized DXBC compute bytecode with explicit BDA root bindings.
pub fn compile_dx_compute(dxbc: &[u8], bindings: &[RootBuffer]) -> Result<Vec<u32>, DxilError> {
    if dxbc.len() > 16 * 1024 * 1024 {
        return Err(DxilError::InvalidProgram("shader container exceeds 16 MiB"));
    }
    let container = parse_dxbc(dxbc)?;
    if container.chunks.iter().any(|c| &c.fourcc == b"DXIL") {
        let prog = parse_dxil(dxbc)?;
        if prog.stage != DxilStage::Compute {
            return Err(DxilError::UnsupportedStage(prog.stage));
        }
        let ir = disassemble_dxc(dxbc)?;
        crate::dx_compute::compile_ir(&ir, bindings)
    } else if let Some(code) = container
        .chunks
        .iter()
        .find(|c| matches!(&c.fourcc, b"SHDR" | b"SHEX"))
    {
        crate::dx_compute::compile_tokens(code.data, bindings)
    } else {
        Err(DxilError::InvalidProgram(
            "container has no DXIL or tokenized DXBC program",
        ))
    }
}

/// Disassembles DXIL bitcode into textual LLVM IR, using the pure-Rust LLVM
/// 3.7 bitcode reader first and falling back to external `dxc` if needed.
fn disassemble_dxc(dxbc: &[u8]) -> Result<String, DxilError> {
    if let Ok(prog) = parse_dxil(dxbc)
        && let Ok(ir) = crate::dx_compute::disassemble_bitcode(prog.bitcode, prog.stage)
    {
        return Ok(ir);
    }
    disassemble_dxc_external(dxbc)
}

fn disassemble_dxc_external(dxbc: &[u8]) -> Result<String, DxilError> {
    use std::fs::{self, File};
    use std::io::{self, Read};
    use std::path::PathBuf;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            for file in ["shader.dxil", "stdout", "stderr"] {
                let _ = fs::remove_file(self.0.join(file));
            }
            let _ = fs::remove_dir(&self.0);
        }
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let io_error = |e: io::Error| DxilError::Compiler(e.to_string());
    let process = std::process::id();
    let temp = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("strata-dxil-{process}-{id}"));
        match fs::create_dir(&path) {
            Ok(()) => break Temp(path),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_error(e)),
        }
    };
    let input = temp.0.join("shader.dxil");
    let stdout = temp.0.join("stdout");
    let stderr = temp.0.join("stderr");
    fs::write(&input, dxbc).map_err(io_error)?;
    let executable = crate::envx::var_os("STRATA_DXC").unwrap_or_else(|| "dxc".into());
    let mut cmd = Command::new(executable);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = cmd
        .arg("-dumpbin")
        .arg(&input)
        .stdin(Stdio::null())
        .stdout(File::create(&stdout).map_err(io_error)?)
        .stderr(File::create(&stderr).map_err(io_error)?)
        .spawn()
        .map_err(|e| {
            DxilError::Compiler(format!(
                "could not launch dxc (set STRATA_DXC to its executable): {e}"
            ))
        })?;
    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            result => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(match result {
                    Err(e) => io_error(e),
                    _ => DxilError::Compiler("disassembly exceeded 30 seconds".into()),
                });
            }
        }
    };
    if !status.success() {
        let mut error = Vec::new();
        File::open(&stderr)
            .map_err(io_error)?
            .take(2048)
            .read_to_end(&mut error)
            .map_err(io_error)?;
        return Err(DxilError::Compiler(format!(
            "{status}: {}",
            String::from_utf8_lossy(&error).trim()
        )));
    }
    const LIMIT: u64 = 32 * 1024 * 1024;
    let mut output = String::new();
    File::open(&stdout)
        .map_err(io_error)?
        .take(LIMIT + 1)
        .read_to_string(&mut output)
        .map_err(io_error)?;
    if output.len() as u64 > LIMIT {
        return Err(DxilError::Compiler("disassembly exceeds 32 MiB".into()));
    }
    Ok(output)
}

pub use crate::passes::{PackedVertexInputSlot, map_packed_isg1_vertex_inputs};

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_dxil_dxbc(kind: u16) -> Vec<u8> {
        let mut dxil = Vec::new();
        let ver = (u32::from(kind) << 16) | 0x0066; // SM 6.6
        dxil.extend_from_slice(&ver.to_le_bytes());
        dxil.extend_from_slice(&8u32.to_le_bytes());
        dxil.extend_from_slice(b"DXIL");
        dxil.extend_from_slice(&0x0001_0006u32.to_le_bytes());
        dxil.extend_from_slice(&16u32.to_le_bytes()); // bitcode offset from +8
        dxil.extend_from_slice(&8u32.to_le_bytes()); // bitcode size
        dxil.extend_from_slice(&[b'B', b'C', 0xC0, 0xDE, 0, 0, 0, 0]);

        let mut blob = Vec::new();
        blob.extend_from_slice(b"DXBC");
        blob.extend_from_slice(&[0u8; 16]);
        blob.extend_from_slice(&1u32.to_le_bytes());
        let total = (36 + 8 + dxil.len()) as u32;
        blob.extend_from_slice(&total.to_le_bytes());
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&36u32.to_le_bytes());
        blob.extend_from_slice(b"DXIL");
        blob.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
        blob.extend_from_slice(&dxil);
        blob
    }

    fn container_with_chunks(chunks: &[([u8; 4], &[u8])]) -> Vec<u8> {
        let mut bytes = vec![0; 32 + 4 * chunks.len()];
        bytes[..4].copy_from_slice(b"DXBC");
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[28..32].copy_from_slice(&(chunks.len() as u32).to_le_bytes());
        for (index, (kind, payload)) in chunks.iter().enumerate() {
            let offset = (bytes.len() as u32).to_le_bytes();
            bytes[32 + index * 4..36 + index * 4].copy_from_slice(&offset);
            bytes.extend_from_slice(kind);
            bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            bytes.extend_from_slice(payload);
        }
        let len = (bytes.len() as u32).to_le_bytes();
        bytes[24..28].copy_from_slice(&len);
        bytes
    }

    fn signature_payload(name: &[u8], kind: [u8; 4]) -> Vec<u8> {
        let has_stream = matches!(&kind, b"ISG1" | b"OSG5" | b"PSG1");
        let has_precision = matches!(&kind, b"ISG1" | b"PSG1");
        let mut words = vec![1u32, 12, 0xeeee_eeee];
        let name_offset = 36 + 4 * u32::from(has_stream) + 4 * u32::from(has_precision);
        if has_stream {
            words.push(2);
        }
        words.extend([name_offset, 4, 6, 3, 7, 0x0000_010f]);
        if has_precision {
            words.push(1);
        }
        let mut bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(bytes.len(), name_offset as usize);
        bytes.extend_from_slice(name);
        bytes.push(0);
        bytes
    }

    #[test]
    fn reflects_current_and_legacy_signatures_using_declared_element_offset() {
        let vertex = synthetic_dxil_dxbc(1);
        let dxil = parse_dxbc(&vertex).unwrap().chunks[0].data;
        let input = signature_payload(b"INPUT", *b"ISG1");
        let old_input = signature_payload(b"OLD_INPUT", *b"ISGN");
        let output = signature_payload(b"OUTPUT", *b"OSG5");
        let patch = signature_payload(b"PATCH", *b"PSG1");
        let bytes = container_with_chunks(&[
            (*b"ISGN", &old_input),
            (*b"OSG5", &output),
            (*b"DXIL", dxil),
            (*b"ISG1", &input),
            (*b"PSG1", &patch),
            (*b"PSV0", &[]),
        ]);
        let signature = reflect_dx_shader(&bytes).unwrap();
        assert_eq!(signature.stage, DxilStage::Vertex);
        assert_eq!(
            signature.inputs,
            [DxSignatureElement {
                semantic_name: "INPUT".to_owned(),
                semantic_index: 4,
                stream: 2,
                system_value: 6,
                component_type: 3,
                register: 7,
                mask: 0xf,
                usage_mask: 1,
                minimum_precision: 1,
            }]
        );
        assert_eq!(signature.outputs[0].semantic_name, "OUTPUT");
        assert_eq!(signature.outputs[0].stream, 2);
        assert_eq!(signature.outputs[0].minimum_precision, 0);
        assert_eq!(
            signature.patch_constants_or_primitives[0].semantic_name,
            "PATCH"
        );
        assert!(signature.has_psv0);
        assert_eq!(parse_dxil(&bytes).unwrap().num_inputs, 1);

        // Tokenized shader model 5 geometry uses the same reflection contract.
        let code = 0x0002_0050u32.to_le_bytes();
        let legacy = container_with_chunks(&[(*b"SHEX", &code), (*b"ISGN", &old_input)]);
        let legacy = reflect_dx_shader(&legacy).unwrap();
        assert_eq!(legacy.stage, DxilStage::Geometry);
        assert_eq!(legacy.inputs[0].semantic_name, "OLD_INPUT");
        assert_eq!(legacy.inputs[0].stream, 0);
    }

    #[test]
    fn malformed_signature_and_chunk_ranges_get_deterministic_errors() {
        let valid = signature_payload(b"COLOR", *b"ISG1");
        let token = 0x0001_0050u32.to_le_bytes();
        for (offset, replacement) in [(0, u32::MAX), (4, 0), (16, 12), (16, u32::MAX)] {
            let mut bad = valid.clone();
            bad[offset..offset + 4].copy_from_slice(&replacement.to_le_bytes());
            let bytes = container_with_chunks(&[(*b"SHEX", &token), (*b"ISG1", &bad)]);
            assert!(matches!(
                reflect_dx_shader(&bytes),
                Err(DxilError::InvalidProgram("malformed shader signature"))
            ));
        }
        let mut bytes = container_with_chunks(&[(*b"SHEX", &token), (*b"ISG1", &valid)]);
        let first_offset: [u8; 4] = bytes[32..36].try_into().unwrap();
        bytes[36..40].copy_from_slice(&first_offset);
        assert!(matches!(
            reflect_dx_shader(&bytes),
            Err(DxilError::Container(
                crate::container::ContainerError::OverlappingChunk { .. }
            ))
        ));
        bytes[36..40].copy_from_slice(&16u32.to_le_bytes());
        assert!(matches!(
            reflect_dx_shader(&bytes),
            Err(DxilError::Container(
                crate::container::ContainerError::OutOfBounds { offset: 16 }
            ))
        ));
    }

    #[test]
    fn parses_dxil_stages_without_claiming_to_translate_them() {
        for (kind, expected) in [
            (0, DxilStage::Pixel),
            (1, DxilStage::Vertex),
            (2, DxilStage::Geometry),
            (3, DxilStage::Hull),
            (4, DxilStage::Domain),
            (5, DxilStage::Compute),
            (6, DxilStage::Library),
            (7, DxilStage::RayGeneration),
            (8, DxilStage::Intersection),
            (13, DxilStage::Mesh),
            (14, DxilStage::Amplification),
            (15, DxilStage::Node),
        ] {
            let blob = synthetic_dxil_dxbc(kind);
            assert_eq!(parse_dxil(&blob).unwrap().stage, expected);
            if !matches!(
                expected,
                DxilStage::Compute
                    | DxilStage::Pixel
                    | DxilStage::Vertex
                    | DxilStage::Geometry
                    | DxilStage::Hull
                    | DxilStage::Domain
                    | DxilStage::Mesh
                    | DxilStage::Amplification
                    | DxilStage::Library
            ) {
                assert!(matches!(
                    compile_dxil_to_spirv(&blob, [64, 1, 1]),
                    Err(DxilError::UnsupportedStage(stage)) if stage == expected
                ));
            } else {
                // Supported stages must not fail with UnsupportedStage.
                assert!(!matches!(
                    compile_dxil_to_spirv(&blob, [64, 1, 1]),
                    Err(DxilError::UnsupportedStage(_))
                ));
            }
        }
    }

    #[test]
    fn malformed_dxil_bitcode_and_wrapper_get_deterministic_errors() {
        let mut bad_magic = synthetic_dxil_dxbc(5);
        // Corrupt the LLVM bitcode magic 'BC\xc0\xde' inside the DXIL chunk.
        let pos = bad_magic
            .windows(4)
            .position(|w| w == b"BC\xc0\xde")
            .expect("synthetic DXIL must contain BC magic");
        bad_magic[pos] = b'X';
        assert!(matches!(
            parse_dxil(&bad_magic),
            Err(DxilError::BadBitcodeMagic)
        ));

        // Truncated container must fail cleanly without panicking.
        assert!(parse_dxil(&bad_magic[..16]).is_err());

        // Oversized container (>16 MiB) must be rejected before parsing.
        let huge = vec![0u8; 16 * 1024 * 1024 + 1];
        assert!(matches!(
            compile_dxil_to_spirv(&huge, [1, 1, 1]),
            Err(DxilError::InvalidProgram(_))
        ));
    }

    #[test]
    fn packed_isg1_vertex_inputs_share_register_with_mask_offsets() {
        let elements = vec![
            DxSignatureElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 0,
                stream: 0,
                system_value: 0,
                component_type: 3,
                register: 0,
                mask: 0b0011,
                usage_mask: 0b0011,
                minimum_precision: 0,
            },
            DxSignatureElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 1,
                stream: 0,
                system_value: 0,
                component_type: 3,
                register: 0,
                mask: 0b1100,
                usage_mask: 0b1100,
                minimum_precision: 0,
            },
            DxSignatureElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 0,
                stream: 0,
                system_value: 0,
                component_type: 3,
                register: 1,
                mask: 0b0111,
                usage_mask: 0b0111,
                minimum_precision: 0,
            },
        ];
        let slots = map_packed_isg1_vertex_inputs(&elements);
        assert_eq!(slots.len(), 3);
        assert_eq!(slots[0].element_index, 0);
        assert_eq!(slots[0].vgpr_offset, 0);
        assert_eq!(slots[0].component_count, 2);
        assert_eq!(slots[1].element_index, 1);
        assert_eq!(slots[1].register, 0);
        assert_eq!(slots[1].vgpr_offset, 2);
        assert_eq!(slots[1].component_count, 2);
        assert_eq!(slots[2].element_index, 2);
        assert_eq!(slots[2].register, 1);
        assert_eq!(slots[2].vgpr_offset, 0);
        assert_eq!(slots[2].component_count, 3);
    }
}
