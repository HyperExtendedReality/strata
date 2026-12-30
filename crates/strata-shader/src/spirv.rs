//! Direct SPIR-V 1.6 binary writer targeting No-API Vulkan (`PhysicalStorageBuffer64`).
//!
//! Emits `spirv-val`-clean compute shader modules directly from Strata's SSA IR:
//! - 128-byte Push Constant block (`uint sgpr[32]`) for console User SGPRs
//! - 64-bit `PhysicalStorageBuffer` pointer loads/stores (scalar & 128-bit coalesced)
//! - Structured multi-block CFG (`OpSelectionMerge` / `OpLoopMerge` + `OpPhi`),
//!   blocks written in dominance order, loop phis patched once their back-edge
//!   values exist
//! - Subgroup-size-agnostic Wave64 ballots (`OpGroupNonUniformBallot` + Workgroup `OpAtomicOr`)
//! - Workgroup shared memory (LDS) + `OpControlBarrier`
//! - The console's ray test of one structure node, as a function (`spirv_bvh`)

#[path = "spirv_bvh.rs"]
mod bvh_emit;
#[path = "spirv_ext.rs"]
mod ext_emit;
use crate::fast_hash::HashMap;

use crate::alu::AluOp;
use crate::rdna2::{AtomicOp, CmpOp, CmpType};
use crate::resource::{SHARED_IMAGES, SHARED_SLOT};
use crate::ssa::{
    ExportTarget, ImageDim, MeshLayout, SsaModule, SsaOp, Stage, StageInput, Terminator,
    TessControlLayout, Ty, ValueId,
};

// SPIR-V header constants
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

// SPIR-V opcodes
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;

const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;

const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_SPEC_CONSTANT_TRUE: u16 = 48;
const OP_SPEC_CONSTANT: u16 = 50;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE: u16 = 100;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
const SC_IMAGE: u32 = 11;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_U_CONVERT: u16 = 113;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_BITCAST: u16 = 124;

const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_U_DIV: u16 = 134;
const OP_U_MOD: u16 = 137;
const OP_F_MUL: u16 = 133;
const OP_F_DIV: u16 = 136;

const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;

const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN: u16 = 172;
const OP_S_GREATER_THAN: u16 = 173;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_S_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_S_LESS_THAN_EQUAL: u16 = 179;
const OP_IS_NAN: u16 = 156;
const OP_IS_INF: u16 = 157;
const OP_S_CONVERT: u16 = 114;
const OP_QUANTIZE_TO_F16: u16 = 116;
const OP_F_NEGATE: u16 = 127;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_READ_CLOCK_KHR: u16 = 5056;
const CAP_SHADER_CLOCK_KHR: u32 = 5055;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_CEIL: u32 = 9;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_SMIN: u32 = 39;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_LDEXP: u32 = 53;
const GLSL_PACK_SNORM_2X16: u32 = 56;
const GLSL_PACK_UNORM_2X16: u32 = 57;
const GLSL_FIND_ILSB: u32 = 73;
const GLSL_FIND_SMSB: u32 = 74;
const GLSL_FIND_UMSB: u32 = 75;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_UNORD_EQUAL: u16 = 181;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
const OP_F_UNORD_LESS_THAN: u16 = 185;
const OP_F_UNORD_GREATER_THAN: u16 = 187;
const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
const OP_F_ORD_NOT_EQUAL: u16 = 182;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;

const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;

const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_I_SUB: u16 = 235;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_UNREACHABLE: u16 = 255;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_RETURN_VALUE: u16 = 254;
const OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR: u16 = 4447;

const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 28;
const CAP_INT64_ATOMICS: u32 = 12;
/// `SPV_EXT_shader_image_int64`: `R64ui` storage images.
pub const CAP_INT64_IMAGE_EXT: u32 = 5016;

/// The ids of the `R64ui` view of one storage image class.
#[derive(Clone, Copy)]
struct WideImage {
    var: u32,
    image: u32,
    array: u32,
    ptr_array: u32,
    ptr_image: u32,
}
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
const CAP_QUAD_CONTROL_KHR: u32 = 5087;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;

// Storage classes
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_UNIFORM: u32 = 2;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
static HOST_SHARED_MEMORY_BYTES: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(32 * 1024);

/// The host device's `maxComputeSharedMemorySize`: translated modules
/// declare no more workgroup memory than this. 32 KiB until set.
pub fn set_host_shared_memory_bytes(bytes: u32) {
    HOST_SHARED_MEMORY_BYTES.store(bytes.max(1024), std::sync::atomic::Ordering::Relaxed);
}

/// Whether `module` is a pixel shader that would test depth early but for Strata's own requests for
/// descriptors: a shader that writes memory is shaded for every fragment, hidden or not, and a head
/// of hair took 150 ms a draw (runs G270 to G273). Early tests are given back for Strata's own
/// writes, but not to a shader that discards: early tests write the depth of what is discarded, and
/// on the RX 580 so do those of `VK_AMD_shader_early_and_late_fragment_tests`. Such a shader's
/// requests are left out by [`SPEC_ID_REQUESTS`] instead, on most of its draws.
pub(crate) fn only_requests_write(module: &SsaModule) -> bool {
    let mut requests = false;
    for i in module.blocks.iter().flat_map(|b| &b.insts) {
        if i.dead || !crate::opt::has_side_effect(&i.op) {
            continue;
        }
        match i.op {
            _ if module.is_request(i) => requests = true,
            SsaOp::Export {
                target: ExportTarget::Depth | ExportTarget::SampleMask,
                ..
            } => return false,
            SsaOp::Export { .. } | SsaOp::DemoteIfNot(_) => {}
            _ => return false,
        }
    }
    requests && module.stage == Stage::Pixel
}

/// `SpecId` of a bool, true unless set: whether a pixel shader that discards
/// asks for the descriptors it misses. Without its requests it writes no
/// memory, and the driver tests its depth early again. Only where that would
/// help (see [`only_requests_write`]).
pub const SPEC_ID_REQUESTS: u32 = 0x5349;

fn host_shared_memory_bytes() -> u32 {
    HOST_SHARED_MEMORY_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Loop iterations one invocation may take, over all its loops (state machine steps included),
/// before the watchdog ends them (see `loop_guard`), by stage. A million iterations a pixel hung
/// the GPU for seconds a draw; 128 a pixel loop, 256 a vertex or mesh loop and 4,096 a compute
/// loop, per entry, hold. This counts every loop together, so it allows a little more. Limits of
/// 1,024 / 4,096 / 65,536 lost the card in the opening cutscene; Strata's 1,024 / 8,192 / 2,048
/// lost the RX 580 after the legal screen each run (runs G3, G4: a different shader every time).
fn loop_watchdog(stage: Stage) -> u32 {
    match stage {
        Stage::Pixel => 1 << 8,
        Stage::Compute | Stage::Task => 1 << 12,
        _ => 1 << 9,
    }
}
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

// Decorations
const DEC_SPEC_ID: u32 = 1;
/// Specialization ids of a module whose groups the host may run two to a
/// wave, by the axis they pair along (x, y). The constant is 1 (one group,
/// as written) or 2: see [`pair_groups_axis`].
pub const SPEC_ID_PAIR_GROUPS: [u32; 2] = [0x5345, 0x5346];
const OP_SPEC_CONSTANT_COMPOSITE: u16 = 51;
const OP_SPEC_CONSTANT_OP: u16 = 52;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_LOCATION: u32 = 30;
const DEC_FLAT: u32 = 14;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_NON_UNIFORM: u32 = 5300;
const DEC_PER_VERTEX_KHR: u32 = 5285;
const DEC_INDEX: u32 = 32;
const ONE_F32: u32 = 1.0f32.to_bits();
const BUILTIN_BARY_COORD_KHR: u32 = 5286;
const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const DEC_NO_CONTRACTION: u32 = 42;

// BuiltIns
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_FRONT_FACING: u32 = 17;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;
const BUILTIN_WORKGROUP_SIZE: u32 = 25;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

// Memory operands
const MEM_ALIGNED: u32 = 0x2;

// Image operands
const IMG_OP_BIAS: u32 = 0x1;
const IMG_OP_LOD: u32 = 0x2;
const IMG_OP_GRAD: u32 = 0x4;
const IMG_OP_CONST_OFFSET: u32 = 0x8;

/// Descriptor set 0 bindings images use (the runner's global layout).
/// Each image class is its own binding (a SPIR-V image type fixes its
/// dimensionality); a slot index means the same image in every class, and a
/// slot is only ever read through the class its instruction names.
pub const BINDING_TEXTURES: u32 = 0;
pub const BINDING_SAMPLERS: u32 = 1;
pub const BINDING_STORAGE_IMAGES: u32 = 2;
pub const BINDING_TEXTURES_3D: u32 = 3;
pub const BINDING_TEXTURES_CUBE: u32 = 4;
pub const BINDING_TEXTURES_ARRAY: u32 = 5;
pub const BINDING_STORAGE_3D: u32 = 6;
pub const BINDING_STORAGE_ARRAY: u32 = 7;
/// A uniform block holding the looked-up descriptor table's addresses
/// (`crate::resource::dynamic`): its groups', then its requests', each low
/// word first.
pub const BINDING_DYN_TABLE: u32 = 8;

/// The descriptor set holding the shared image table
/// (`crate::resource::SHARED_IMAGES`): binding `i` is the class
/// `IMAGE_DIMS[i]`.
pub const SHARED_SET: u32 = 1;

/// Whether a module reads the shared image table (it then needs a pipeline
/// layout with [`SHARED_SET`]).
pub fn uses_shared_images(words: &[u32]) -> bool {
    let mut rest = words.get(5..).unwrap_or_default();
    while let Some(&word) = rest.first() {
        let (op, len) = (word as u16, (word >> 16) as usize);
        if len == 0 || len > rest.len() || op == OP_FUNCTION {
            return false;
        }
        if op == OP_DECORATE && len == 4 && rest[2] == DEC_DESCRIPTOR_SET && rest[3] == SHARED_SET {
            return true;
        }
        rest = &rest[len..];
    }
    false
}

/// The sampled-image binding of an image class.
pub fn texture_binding(dim: ImageDim) -> u32 {
    match dim {
        ImageDim::D2 => BINDING_TEXTURES,
        ImageDim::D3 => BINDING_TEXTURES_3D,
        ImageDim::Cube => BINDING_TEXTURES_CUBE,
        ImageDim::D2Array => BINDING_TEXTURES_ARRAY,
    }
}

/// The storage-image binding of an image class (cubes are written as arrays).
pub fn storage_binding(dim: ImageDim) -> u32 {
    match dim.for_storage() {
        ImageDim::D3 => BINDING_STORAGE_3D,
        ImageDim::D2Array | ImageDim::Cube => BINDING_STORAGE_ARRAY,
        ImageDim::D2 => BINDING_STORAGE_IMAGES,
    }
}

/// All image classes, in the order the emitter indexes them.
pub const IMAGE_DIMS: [ImageDim; 4] = [
    ImageDim::D2,
    ImageDim::D3,
    ImageDim::Cube,
    ImageDim::D2Array,
];

fn dim_index(d: ImageDim) -> usize {
    match d {
        ImageDim::D2 => 0,
        ImageDim::D3 => 1,
        ImageDim::Cube => 2,
        ImageDim::D2Array => 3,
    }
}

/// `OpTypeImage` `Dim` and `Arrayed` operands of a class.
fn spirv_dim(d: ImageDim) -> (u32, u32) {
    match d {
        ImageDim::D2 => (1, 0),
        ImageDim::D3 => (2, 0),
        // A cube address names its slice: every sampled cube is an array.
        ImageDim::Cube => (3, 1),
        ImageDim::D2Array => (1, 1),
    }
}
/// Array length of each binding.
pub const IMAGE_ARRAY_LEN: u32 = crate::resource::DYN_BASE + crate::resource::DYN_SLOTS;

const OP_MODULE_PROCESSED: u16 = 330;
const IMAGE_SLOTS_TAG: &str = "strata-image-slots=";

/// Descriptor-array capacity required by a Strata-translated module.
pub fn required_image_slots(words: &[u32]) -> Option<u32> {
    let mut rest = words.get(5..)?;
    while let Some(&word) = rest.first() {
        let len = (word >> 16) as usize;
        if len == 0 {
            return None;
        }
        let (inst, tail) = rest.split_at_checked(len)?;
        if word as u16 == OP_FUNCTION {
            break;
        }
        if word as u16 == OP_MODULE_PROCESSED {
            let bytes: Vec<_> = inst[1..]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .take_while(|&b| b != 0)
                .collect();
            if let Some(slots) = std::str::from_utf8(&bytes)
                .ok()
                .and_then(|s| s.strip_prefix(IMAGE_SLOTS_TAG))
            {
                return slots.parse().ok();
            }
        }
        rest = tail;
    }
    None
}

// GLSL.std.450 opcodes
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_FLOOR: u32 = 8;
const GLSL_FRACT: u32 = 10;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INV_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;
const GLSL_FMA: u32 = 50;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;

/// `(capability, execution mode, bit_width)` triples for `MODE` that differ
/// from the console default (round to nearest even, f32 denormals flushed).
/// Covers both f32 (`MODE[1:0]`, `MODE[5:4]`) and f16 (`MODE[3:2]`, `MODE[7:6]`).
pub fn float_control_modes(mode: u32) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    if mode == crate::alu::hwreg::MODE_DEFAULT {
        return out;
    }
    match mode & 3 {
        0 => out.push((4467, 4462, 32)), // RoundingModeRTE (f32)
        3 => out.push((4468, 4463, 32)), // RoundingModeRTZ (f32)
        _ => {}
    }
    match (mode >> 4) & 3 {
        3 => out.push((4464, 4459, 32)), // DenormPreserve (f32)
        0 => out.push((4465, 4460, 32)), // DenormFlushToZero (f32)
        _ => {}
    }
    match (mode >> 2) & 3 {
        0 if (mode >> 2) & 3 != (crate::alu::hwreg::MODE_DEFAULT >> 2) & 3 => {
            out.push((4467, 4462, 16));
        }
        3 => out.push((4468, 4463, 16)), // RoundingModeRTZ (f16)
        _ => {}
    }
    match (mode >> 6) & 3 {
        3 if (mode >> 6) & 3 != (crate::alu::hwreg::MODE_DEFAULT >> 6) & 3 => {
            out.push((4464, 4459, 16));
        }
        0 => out.push((4465, 4460, 16)), // DenormFlushToZero (f16)
        _ => {}
    }
    out
}

/// All of memory as uniform buffers ([`crate::scalar_reads`]): the ids a
/// module that reads through them declares.
struct Windows {
    var: u32,
    dwords: u32,
    block: u32,
    blocks: u32,
    ptr_blocks: u32,
    ptr_u32: u32,
    length: u32,
    count: u32,
    /// The shift that gives a window from an address, masks for the window
    /// and for the byte in it, and the numbers from 0 to 3.
    shift: u32,
    window_mask: u32,
    byte_mask: u32,
    small: [u32; 4],
}

impl Windows {
    fn new(w: &mut Writer) -> Self {
        w.inst(OP_CAPABILITY, &[CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING]);
        Self {
            var: w.id(),
            dwords: w.id(),
            block: w.id(),
            blocks: w.id(),
            ptr_blocks: w.id(),
            ptr_u32: w.id(),
            length: w.id(),
            count: w.id(),
            shift: w.id(),
            window_mask: w.id(),
            byte_mask: w.id(),
            small: std::array::from_fn(|_| w.id()),
        }
    }

    fn decorate(&self, w: &mut Writer) {
        w.inst(OP_DECORATE, &[self.dwords, DEC_ARRAY_STRIDE, 4]);
        w.inst(OP_DECORATE, &[self.block, DEC_BLOCK]);
        w.inst(OP_MEMBER_DECORATE, &[self.block, 0, DEC_OFFSET, 0]);
        w.inst(
            OP_DECORATE,
            &[
                self.var,
                DEC_DESCRIPTOR_SET,
                crate::scalar_reads::WINDOW_SET,
            ],
        );
        w.inst(OP_DECORATE, &[self.var, DEC_BINDING, 0]);
    }

    fn declare(&self, w: &mut Writer, t_u32: u32, t_u64: u32) {
        use crate::scalar_reads::{WINDOW_BITS, WINDOWS};
        // Two windows' worth, less the last 16 bytes: a buffer's length has 32 bits.
        w.inst(OP_CONSTANT, &[t_u32, self.length, 0x3fff_fffc]);
        w.inst(OP_CONSTANT, &[t_u32, self.count, WINDOWS]);
        w.inst(OP_CONSTANT, &[t_u64, self.shift, WINDOW_BITS, 0]);
        w.inst(OP_CONSTANT, &[t_u32, self.window_mask, WINDOWS - 1]);
        w.inst(
            OP_CONSTANT,
            &[t_u32, self.byte_mask, (1 << WINDOW_BITS) - 1],
        );
        for (n, &id) in (0..).zip(&self.small) {
            w.inst(OP_CONSTANT, &[t_u32, id, n]);
        }
        w.inst(OP_TYPE_ARRAY, &[self.dwords, t_u32, self.length]);
        w.inst(OP_TYPE_STRUCT, &[self.block, self.dwords]);
        w.inst(OP_TYPE_ARRAY, &[self.blocks, self.block, self.count]);
        w.inst(OP_TYPE_POINTER, &[self.ptr_blocks, SC_UNIFORM, self.blocks]);
        w.inst(OP_TYPE_POINTER, &[self.ptr_u32, SC_UNIFORM, t_u32]);
        w.inst(OP_VARIABLE, &[self.ptr_blocks, self.var, SC_UNIFORM]);
    }

    /// The dword at address `ea`, or the four there.
    fn read(
        &self,
        w: &mut Writer,
        t_u32: u32,
        t_u64: u32,
        t_uvec4: u32,
        ea: u32,
        four: bool,
    ) -> u32 {
        let mut op = |code: u16, ty: u32, args: &[u32]| {
            let id = w.id();
            let mut all = vec![ty, id];
            all.extend(args);
            w.inst(code, &all);
            id
        };
        let low = op(OP_U_CONVERT, t_u32, &[ea]);
        let byte = op(OP_BITWISE_AND, t_u32, &[low, self.byte_mask]);
        let at = op(OP_SHIFT_RIGHT_LOGICAL, t_u32, &[byte, self.small[2]]);
        let high = op(OP_SHIFT_RIGHT_LOGICAL, t_u64, &[ea, self.shift]);
        let high = op(OP_U_CONVERT, t_u32, &[high]);
        let window = op(OP_BITWISE_AND, t_u32, &[high, self.window_mask]);
        let mut dword = |k: usize| {
            let at = if k == 0 {
                at
            } else {
                op(OP_I_ADD, t_u32, &[at, self.small[k]])
            };
            let p = op(
                OP_ACCESS_CHAIN,
                self.ptr_u32,
                &[self.var, window, self.small[0], at],
            );
            op(OP_LOAD, t_u32, &[p])
        };
        if !four {
            return dword(0);
        }
        let parts = [0, 1, 2, 3].map(&mut dword);
        op(OP_COMPOSITE_CONSTRUCT, t_uvec4, &parts)
    }
}

/// Whether the results of scalar loads are passed through the first lane.
/// AMD's Windows driver reads every buffer device address per lane and keeps
/// the result in a vector register, so what a console shader holds in SGPRs
/// filled the vector registers: 143 of 256 in a mesh expansion pass that
/// takes 84 this way, which is three waves in flight and not one (RX 580,
/// `VK_AMD_shader_info`). Only where the lanes of a host wave are lanes of
/// one console wave; packed groups are not.
fn tell_scalar_loads(module: &SsaModule) -> bool {
    module.stage == Stage::Compute
        && module.stage_config.console_wave == 64
        && !matches!(module.stage_config.group_pack_factor, 2 | 4 | 8)
        && !module.scalar_loads.is_empty()
        && crate::envx::var_os("STRATA_PER_LANE_LOADS").is_none_or(|v| v == "0")
}

pub fn emit_spirv(module: &SsaModule) -> Vec<u32> {
    emit_spirv_with(module, crate::scalar_reads::enabled())
}

/// `scalar_reads`: reads the whole wave does go through the windows on
/// memory ([`crate::scalar_reads`]).
pub fn emit_spirv_with(module: &SsaModule, scalar_reads: bool) -> Vec<u32> {
    let mut w = Writer::new();

    // Capabilities & Memory Model (post-opt capability pruning)
    w.inst(OP_CAPABILITY, &[CAP_SHADER]);
    let uses_int64 = module
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| !i.dead)
        .any(|i| {
            matches!(i.ty, Ty::U64)
                || matches!(
                    &i.op,
                    SsaOp::BdaLoad { .. }
                        | SsaOp::BdaStore { .. }
                        | SsaOp::BdaAtomic { .. }
                        | SsaOp::PackU64 { .. }
                        | SsaOp::UnpackLoU64(_)
                        | SsaOp::UnpackHiU64(_)
                        | SsaOp::WaveBallot64(_)
                        | SsaOp::WaveBallot64Paired(_, _)
                )
        });
    // PhysicalStorageBuffer64 requires Int64 whenever 64-bit address/BDA ops or
    // 64-bit types are declared; always emit CAP_INT64 if any 64-bit op survives.
    if uses_int64 || true {
        w.inst(OP_CAPABILITY, &[CAP_INT64]);
    }
    let mut uses_quad = false;
    let mut uses_subgroup = false;
    for inst in module
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| !i.dead)
    {
        match &inst.op {
            SsaOp::QuadBroadcast { .. } | SsaOp::QuadSwap { .. } => {
                uses_quad = true;
                uses_subgroup = true;
            }
            SsaOp::WaveBallot64(_)
            | SsaOp::WaveBallot64Paired(_, _)
            | SsaOp::WaveReadFirstLane(_)
            | SsaOp::WaveShuffle { .. }
            | SsaOp::WavePermute { .. }
            | SsaOp::WaveAny(_)
            | SsaOp::ImageQuerySize { .. }
            | SsaOp::Alu {
                op: AluOp::ClockSubgroup | AluOp::WaveReduce(_),
                ..
            } => {
                uses_subgroup = true;
            }
            _ => {}
        }
    }
    // Reads one address for the wave: through the windows on memory
    // ([`crate::scalar_reads`]).
    let windowed = if scalar_reads {
        crate::scalar_reads::find(module)
    } else {
        Default::default()
    };
    let windows = (!windowed.is_empty()).then(|| Windows::new(&mut w));
    let scalar_loads = tell_scalar_loads(module);
    if uses_subgroup || module.uses_wave64_ballot || scalar_loads {
        w.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
        w.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_VOTE]);
        w.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
        w.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_SHUFFLE]);
    }
    let reduces = module.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        !i.dead
            && matches!(
                i.op,
                SsaOp::Alu {
                    op: AluOp::WaveReduce(_),
                    ..
                }
            )
    });
    if reduces {
        // GroupNonUniformArithmetic.
        w.inst(OP_CAPABILITY, &[63]);
    }
    if uses_quad {
        w.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_QUAD]);
    }
    let uses_image_query = module.texture_slots > 0
        || module.storage_slots > 0
        || module.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            !i.dead
                && matches!(
                    &i.op,
                    SsaOp::ImageQuerySize { .. }
                        | SsaOp::ImageSample { .. }
                        | SsaOp::ImageSampleDref { .. }
                        | SsaOp::ImageGather { .. }
                )
        });
    if uses_image_query {
        w.inst(OP_CAPABILITY, &[CAP_IMAGE_QUERY]);
    }
    w.inst(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
    // A program that sets MODE (`s_setreg` / `s_round_mode` / `s_denorm_mode`)
    // gets the f32 float controls it asked for (SPIR-V 1.4+ core; the device
    // must report them in VkPhysicalDeviceFloatControlsProperties).
    let float_modes = float_control_modes(module.float_mode);
    let mut emitted_caps = std::collections::BTreeSet::new();
    for &(cap, _, _) in &float_modes {
        if emitted_caps.insert(cap) {
            w.inst(OP_CAPABILITY, &[cap]);
        }
    }
    if module.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        !i.dead
            && matches!(
                &i.op,
                SsaOp::Alu {
                    op: AluOp::ClockDevice | AluOp::ClockSubgroup,
                    ..
                }
            )
    }) {
        w.inst(OP_CAPABILITY, &[CAP_SHADER_CLOCK_KHR]);
    }
    for cap in ext_emit::capabilities(module) {
        w.inst(OP_CAPABILITY, &[cap]);
    }
    // Which image classes the live code reads (sampled) and writes (storage).
    let mut tex_dims = [false; 4];
    let mut stor_dims = [false; 4];
    for i in module
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| !i.dead)
    {
        match &i.op {
            SsaOp::ImageSample { dim, .. }
            | SsaOp::ImageSampleDref { dim, .. }
            | SsaOp::ImageGather { dim, .. }
            | SsaOp::ImageQuerySize { dim, .. }
            | SsaOp::ImageQueryLod { dim, .. }
            | SsaOp::ImageFetch { dim, .. } => tex_dims[dim_index(*dim)] = true,
            SsaOp::ImageStore { dim, .. } | SsaOp::ImageAtomic { dim, .. } => {
                stor_dims[dim_index(dim.for_storage())] = true
            }
            _ => {}
        }
    }
    // Classes read through the shared table.
    let mut shared_dims = [false; 4];
    for i in module.blocks.iter().flat_map(|b| &b.insts) {
        if let (false, Some((slot, dim))) = (i.dead, i.op.sampled_slot())
            && slot & SHARED_SLOT != 0
        {
            shared_dims[dim_index(dim)] = true;
        }
    }
    let uses_textures = module.texture_slots > 0 || tex_dims.iter().any(|&b| b);
    let uses_storage = module.storage_slots > 0 || stor_dims.iter().any(|&b| b);
    if uses_textures && !tex_dims.iter().any(|&b| b) {
        tex_dims[0] = true;
    }
    if uses_storage && !stor_dims.iter().any(|&b| b) {
        stor_dims[0] = true;
    }
    if uses_storage {
        w.inst(OP_CAPABILITY, &[CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT]);
    }
    if tex_dims[dim_index(ImageDim::Cube)] {
        w.inst(OP_CAPABILITY, &[CAP_SAMPLED_CUBE_ARRAY]);
    }
    // A sampler picked at run time is indexed per invocation.
    let picks_samplers = module.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        !i.dead
            && matches!(
                &i.op,
                SsaOp::ImageSample { ext, .. } | SsaOp::ImageGather { ext, .. }
                    if ext.sampler.is_some()
            )
    });
    if !module.non_uniform_values.is_empty() || picks_samplers {
        w.inst(OP_CAPABILITY, &[CAP_SHADER_NON_UNIFORM]);
        if uses_textures {
            w.inst(
                OP_CAPABILITY,
                &[CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING],
            );
        }
        if uses_storage {
            w.inst(
                OP_CAPABILITY,
                &[CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING],
            );
        }
    }
    // Images picked from a descriptor table at run time index their arrays.
    if module
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| !i.dead && i.op.slot_index().is_some())
    {
        w.inst(OP_CAPABILITY, &[29]); // SampledImageArrayDynamicIndexing
        w.inst(OP_CAPABILITY, &[31]); // StorageImageArrayDynamicIndexing
    }
    match module.stage {
        Stage::Geometry => w.inst(OP_CAPABILITY, &[CAP_GEOMETRY]),
        Stage::TessControl | Stage::TessEval => w.inst(OP_CAPABILITY, &[CAP_TESSELLATION]),
        Stage::Task | Stage::Mesh => w.inst(OP_CAPABILITY, &[CAP_MESH_SHADING_EXT]),
        _ => {}
    }

    // What the stage's interface needs.
    let stage = module.stage;
    let live = || {
        module
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| !i.dead)
    };
    let mut exports: Vec<ExportTarget> = live()
        .filter_map(|i| match i.op {
            SsaOp::Export { target, .. } => Some(target),
            _ => None,
        })
        .collect();
    exports.sort();
    exports.dedup();
    let uses_vid = live().any(|i| i.op == SsaOp::StageInput(StageInput::VertexIndex));
    let uses_iid = live().any(|i| i.op == SsaOp::StageInput(StageInput::InstanceIndex));
    let uses_frag_coord =
        live().any(|i| matches!(i.op, SsaOp::StageInput(StageInput::FragCoord(_))));
    // (Dead reads count: their variables are declared all the same.)
    let per_vertex = module.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i.op,
            SsaOp::StageInput(StageInput::AttrVertex { .. } | StageInput::Barycentric(_))
        )
    });
    let uses_barycentric =
        live().any(|i| matches!(i.op, SsaOp::StageInput(StageInput::Barycentric(_))));
    if per_vertex {
        w.inst(OP_CAPABILITY, &[CAP_FRAGMENT_BARYCENTRIC_KHR]);
    }
    let uses_front_facing = live().any(|i| i.op == SsaOp::StageInput(StageInput::FrontFacing));
    let uses_sample_id = stage == Stage::Pixel
        && ((module.stage_config.requests_sample_id
            && live().any(|i| i.op == SsaOp::StageInput(StageInput::SampleId)))
            || live().any(|i| i.op == SsaOp::StageInput(StageInput::RawSampleId)));
    if uses_sample_id {
        w.inst(OP_CAPABILITY, &[CAP_SAMPLE_RATE_SHADING]);
    }
    let use_thread_dims = stage == Stage::Compute && module.stage_config.use_thread_dimensions;
    let has_barrier = live().any(|i| matches!(i.op, SsaOp::WorkgroupBarrier));
    let full_quads = stage == Stage::Pixel
        && module.require_full_quads
        && live().any(|i| matches!(i.op, SsaOp::QuadSwap { .. } | SsaOp::QuadBroadcast { .. }));
    let uses_demote =
        stage == Stage::Pixel && live().any(|i| matches!(i.op, SsaOp::DemoteIfNot(_)));
    let uses_image_atomic =
        stage == Stage::Pixel && live().any(|i| matches!(i.op, SsaOp::ImageAtomic { .. }));
    if uses_demote {
        w.inst(OP_CAPABILITY, &[CAP_DEMOTE_TO_HELPER_INVOCATION]);
    }
    let requests_only = only_requests_write(module);
    let asks = (requests_only && uses_demote).then(|| w.id());
    let uses_ray_query = live().any(|i| matches!(i.op, SsaOp::RayQueryClosestHit { .. }));
    if uses_ray_query {
        w.inst(OP_CAPABILITY, &[crate::rayquery::CAP_RAY_QUERY_KHR]);
    }
    if full_quads {
        w.inst(OP_CAPABILITY, &[CAP_QUAD_CONTROL_KHR]);
    }
    let uses_wide_image_atomic =
        live().any(|i| i.ty == Ty::U64 && matches!(i.op, SsaOp::ImageAtomic { .. }));
    if uses_wide_image_atomic {
        w.inst(OP_CAPABILITY, &[CAP_INT64_ATOMICS]);
        w.inst(OP_CAPABILITY, &[CAP_INT64_IMAGE_EXT]);
    }
    if per_vertex {
        w.inst_str_plain(OP_EXTENSION, "SPV_KHR_fragment_shader_barycentric");
    }
    if uses_ray_query {
        w.inst_str_plain(OP_EXTENSION, crate::rayquery::EXT_RAY_QUERY_KHR);
    }
    if full_quads {
        w.inst_str_plain(OP_EXTENSION, "SPV_KHR_quad_control");
    }
    if uses_wide_image_atomic {
        w.inst_str_plain(OP_EXTENSION, "SPV_EXT_shader_image_int64");
    }

    let uses_clock = live().any(|i| {
        matches!(
            &i.op,
            SsaOp::Alu {
                op: AluOp::ClockDevice | AluOp::ClockSubgroup,
                ..
            }
        )
    });
    if uses_clock {
        w.inst_str_plain(OP_EXTENSION, "SPV_KHR_shader_clock");
    }
    if matches!(stage, Stage::Task | Stage::Mesh) {
        w.inst_str_plain(OP_EXTENSION, "SPV_EXT_mesh_shader");
    }

    let glsl_ext = w.id();
    w.inst_str(OP_EXT_INST_IMPORT, glsl_ext, "GLSL.std.450");

    let has_bvh_box = live().any(|i| matches!(i.op, SsaOp::BvhIntersectRay { .. }));
    let use_radv_bvh64 = has_bvh_box && module.stage_config.use_radv_bvh64;
    let use_bvh_residency_guard =
        has_bvh_box && !use_radv_bvh64 && module.stage_config.bvh_residency_guard;
    let radv_bvh64_ext = use_radv_bvh64.then(|| {
        let id = w.id();
        w.inst_str(OP_EXT_INST_IMPORT, id, crate::bvh::RADV_BVH64_EXT_NAME);
        id
    });

    // AddressingModel = PhysicalStorageBuffer64 (5348), MemoryModel = GLSL450 (1)
    w.inst(OP_MEMORY_MODEL, &[5348, 1]);

    let main_fn = w.id();
    let global_id_var = w.id(); // declared for compute only
    // GROUP_PACK: pack K (2/4/8) barrier-free, LDS-free 32-thread compute groups
    // into one host group (32*K, 1, 1) to improve warp occupancy.
    let group_pack = if stage == Stage::Compute
        && matches!(module.stage_config.group_pack_factor, 2 | 4 | 8)
        && module.workgroup_size == [32, 1, 1]
        && !has_barrier
        && !module.uses_lds
        && !module.uses_wave64_ballot
    {
        module.stage_config.group_pack_factor
    } else {
        1
    };
    // A console wave32 group of 32 threads fills half a 64-lane host wave.
    // Two of them fill one, each its own 32-lane half, which the wave32
    // lowering already keeps apart; only what is per host group is left.
    let may_pair = stage == Stage::Compute
        && module.stage_config.console_wave == 32
        && module.workgroup_size[0].saturating_mul(module.workgroup_size[1]) == 32
        && module.workgroup_size[2] == 1
        && group_pack == 1
        && !has_barrier
        && crate::envx::var_os("STRATA_PAIR_GROUPS").is_none_or(|v| v != "0");
    let uses_group_id = live().any(|i| matches!(i.op, SsaOp::GroupId(_)));
    let compute_id_vars = [
        (uses_group_id.then(|| w.id()), BUILTIN_WORKGROUP_ID),
        (
            (live().any(|i| matches!(i.op, SsaOp::LocalThreadId(_)))
                || ((group_pack > 1 || may_pair) && uses_group_id))
                .then(|| w.id()),
            BUILTIN_LOCAL_INVOCATION_ID,
        ),
    ];
    let push_var = w.id();
    // The looked-up descriptor table's address (`crate::resource::dynamic`),
    // read at run time from a uniform block at set 0 binding
    // `BINDING_DYN_TABLE`: a constant baked into the code changed with each
    // run's allocation, so the driver's pipeline cache never matched it
    // again (runs 215/216 compiled the same compute pipelines anew).
    // (variable, block type, block pointer type, member pointer type)
    let dyn_ubo = live()
        .any(|i| matches!(i.op, SsaOp::DynTableWord(_)))
        .then(|| (w.id(), w.id(), w.id(), w.id()));
    // A console wave32 program in a workgroup stage: each 64-lane host wave
    // runs two console waves, so lane ids, ballots and lane reads stay in
    // the lane's own 32-lane half (`StageConfig::console_wave`).
    let wave32_halves = module.stage_config.console_wave == 32 && stage.has_workgroup();
    let uses_permute = live().any(|i| matches!(i.op, SsaOp::WavePermute { .. }));
    let uses_sg_local_id = uses_permute
        || (wave32_halves
            && live().any(|i| {
                matches!(
                    i.op,
                    SsaOp::WaveShuffle { .. }
                        | SsaOp::WaveAny(_)
                        | SsaOp::WaveReadFirstLane(_)
                        | SsaOp::WaveBallot64(_)
                )
            }));
    let alu_uses = |pred: fn(AluOp) -> bool| {
        live().any(|i| matches!(&i.op, SsaOp::Alu { op, .. } if pred(*op)))
    };
    let uses_lane64 = alu_uses(|o| matches!(o, AluOp::LaneId64 | AluOp::LaneBit));
    let uses_sg_lane =
        alu_uses(|o| matches!(o, AluOp::SubgroupLane)) || (uses_lane64 && !stage.has_workgroup());

    // Lane permutes through group-shared memory only where one console wave64
    // is the whole group, runs as two host waves of 32, and every lane reaches
    // every permute: the exchange has barriers and 64 slots.
    let uses_wave_lds = stage == Stage::Compute
        && uses_permute
        && crate::cache::rdna_wave32_enabled()
        && module.workgroup_size.iter().product::<u32>() <= 64
        && module
            .blocks
            .iter()
            .all(|block| matches!(block.term, Terminator::Return | Terminator::Branch(_)));
    let uses_bda_scratch = module.spill_dwords > 0
        && matches!(
            module.spill_backing,
            crate::spill::SpillBacking::BdaScratch { .. }
        );
    // Only `WaveBallot64Paired` keeps both 32-lane halves in host registers.
    // A plain `WaveBallot64` still needs the workgroup exchange even when the
    // strategy is PairedLane2x: lowering does not fold every ballot, and a
    // subgroup ballot on a Wave32 host sees only lanes 0..31.
    let has_unpaired_ballot = live().any(|i| matches!(i.op, SsaOp::WaveBallot64(_)));
    // These exchanges include workgroup barriers, so only insert them where
    // every invocation reaches every ballot.
    let shared_ballots = has_unpaired_ballot
        && stage == Stage::Compute
        && !use_thread_dims
        && module
            .blocks
            .iter()
            .all(|block| matches!(block.term, Terminator::Return | Terminator::Branch(_)));
    let local_idx_var = if shared_ballots
        || uses_wave_lds
        || uses_bda_scratch
        || live().any(|i| matches!(i.op, SsaOp::LocalThreadIndex))
        || (may_pair && module.uses_lds)
        || stage == Stage::Mesh
        || (uses_lane64 && stage.has_workgroup())
        || (wave32_halves && (has_unpaired_ballot || uses_permute))
    {
        Some(w.id())
    } else {
        None
    };
    let sg_local_id_var = (uses_sg_local_id || uses_sg_lane).then(|| w.id());
    let pair = (may_pair
        && !use_thread_dims
        && !uses_wave_lds
        && !shared_ballots
        && !uses_bda_scratch
        && (!module.uses_lds || lds_can_pair(module)))
    .then(|| Pair {
        axis: usize::from(module.workgroup_size[1] != 1),
        groups: w.id(),
        size: w.id(),
        n: w.id(),
    });
    let ballot_shared_var = shared_ballots.then(|| w.id());
    let wave_lds_var = uses_wave_lds.then(|| w.id());
    let lds_var = if module.uses_lds { Some(w.id()) } else { None };
    let tex_vars: [Option<u32>; 4] = tex_dims.map(|u| u.then(|| w.id()));
    let samp_var = uses_textures.then(|| w.id());
    // (variable, array type, pointer type) of each class of the shared table.
    let shared_vars: [Option<(u32, u32, u32)>; 4] =
        shared_dims.map(|u| u.then(|| (w.id(), w.id(), w.id())));
    let simg_vars: [Option<u32>; 4] = stor_dims.map(|u| u.then(|| w.id()));
    // Image atomics need an integer image with an `R32ui` format: a second
    // view of the same storage binding.
    let mut atom_dims = [false; 4];
    let mut wide_atom_dims = [false; 4];
    for i in module
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| !i.dead)
    {
        if let SsaOp::ImageAtomic { dim, .. } = &i.op {
            if i.ty == Ty::U64 {
                wide_atom_dims[dim_index(dim.for_storage())] = true;
            } else {
                atom_dims[dim_index(dim.for_storage())] = true;
            }
        }
    }
    let aimg_vars: [Option<u32>; 4] = atom_dims.map(|u| u.then(|| w.id()));
    // 64-bit ones (`Ty::U64`) go through a third view, `R64ui`. Its ids are
    // taken only where used: every other module stays as it was.
    let wide_images: [Option<WideImage>; 4] = wide_atom_dims.map(|u| {
        u.then(|| WideImage {
            var: w.id(),
            image: w.id(),
            array: w.id(),
            ptr_array: w.id(),
            ptr_image: w.id(),
        })
    });
    let t_ptr_img_u64 = wide_images.iter().any(Option::is_some).then(|| w.id());

    let attr_vars: Vec<(u8, bool, u32)> = module
        .inputs
        .iter()
        .map(|(&loc, &flat)| (loc, flat, w.id()))
        .collect();
    // Locations read per vertex.
    let vertex_locs: std::collections::BTreeSet<u8> = module
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| match i.op {
            SsaOp::StageInput(StageInput::AttrVertex { loc, .. }) => Some(loc),
            _ => None,
        })
        .collect();
    let bary_var = uses_barycentric.then(|| w.id());
    // The array of three `vec4`s and the pointer to it.
    let vertex_types = (!vertex_locs.is_empty()).then(|| (w.id(), w.id()));
    let vid_var = uses_vid.then(|| w.id());
    let iid_var = uses_iid.then(|| w.id());
    let frag_coord_var = uses_frag_coord.then(|| w.id());
    let front_facing_var = uses_front_facing.then(|| w.id());
    let sample_id_var = uses_sample_id.then(|| w.id());
    let t_ptr_push_uvec3 = use_thread_dims.then(|| w.id());
    let uses_locals_u32 = module.local_vars.contains(&Ty::U32);
    let uses_locals_bool = module.local_vars.contains(&Ty::Bool);
    let t_ptr_func_bool = ((use_thread_dims && has_barrier) || uses_locals_bool).then(|| w.id());
    let partial_active_var = (use_thread_dims && has_barrier).then(|| w.id());
    // Tess factors and mesh primitives have their own variables.
    let out_vars: Vec<(ExportTarget, u32)> = exports
        .iter()
        .filter(|t| !matches!(t, ExportTarget::Primitive | ExportTarget::TessFactor(_)))
        .map(|&t| (t, w.id()))
        .collect();
    let mut prim = PrimIds::new(&mut w, module);

    // EntryPoint: GLCompute (5), Vertex (0) or Fragment (4).
    let model = match stage {
        Stage::Compute => 5,
        Stage::Vertex => 0,
        Stage::Pixel => 4,
        Stage::Geometry => 3,
        Stage::TessControl => 1,
        Stage::TessEval => 2,
        Stage::Task => 5364,
        Stage::Mesh => 5365,
    };
    let mut ep = vec![model, main_fn];
    encode_str(&mut ep, "main");
    if stage.has_workgroup() {
        ep.push(global_id_var);
    }
    ep.extend(compute_id_vars.iter().filter_map(|&(var, _)| var));
    ep.extend(prim.interface());
    ep.extend(attr_vars.iter().map(|a| a.2));
    ep.extend(bary_var);
    ep.extend(vid_var.iter().chain(iid_var.iter()).copied());
    ep.extend(
        frag_coord_var
            .iter()
            .chain(front_facing_var.iter())
            .chain(sample_id_var.iter())
            .copied(),
    );
    ep.extend(out_vars.iter().map(|o| o.1));
    ep.push(push_var);
    if let Some((v, ..)) = dyn_ubo {
        ep.push(v);
    }
    if let Some(v) = &windows {
        ep.push(v.var);
    }
    if let Some(v) = local_idx_var {
        ep.push(v);
    }
    if let Some(v) = sg_local_id_var {
        ep.push(v);
    }
    if let Some(v) = ballot_shared_var {
        ep.push(v);
    }
    if let Some(v) = wave_lds_var {
        ep.push(v);
    }
    if let Some(v) = lds_var {
        ep.push(v);
    }
    ep.extend(
        tex_vars
            .iter()
            .flatten()
            .chain(samp_var.iter())
            .chain(shared_vars.iter().flatten().map(|(v, ..)| v))
            .chain(simg_vars.iter().flatten())
            .chain(aimg_vars.iter().flatten())
            .chain(wide_images.iter().flatten().map(|i| &i.var))
            .copied(),
    );
    w.inst(OP_ENTRY_POINT, &ep);

    match stage {
        // ExecutionMode LocalSize (17)
        Stage::Compute | Stage::Task | Stage::Mesh => w.inst(
            OP_EXECUTION_MODE,
            &[
                main_fn,
                17,
                module.workgroup_size[0].saturating_mul(group_pack),
                module.workgroup_size[1],
                module.workgroup_size[2],
            ],
        ),
        Stage::Pixel => {
            w.inst(OP_EXECUTION_MODE, &[main_fn, 7]); // OriginUpperLeft
            if exports.contains(&ExportTarget::Depth) {
                w.inst(OP_EXECUTION_MODE, &[main_fn, 12]); // DepthReplacing
            } else if module.stage_config.early_fragment_tests
                && !uses_demote
                && !uses_image_atomic
                && !exports.contains(&ExportTarget::SampleMask)
            {
                w.inst(OP_EXECUTION_MODE, &[main_fn, 9]); // EarlyFragmentTests
            } else if requests_only && !uses_demote {
                w.inst(OP_EXECUTION_MODE, &[main_fn, 9]);
            }
            if full_quads {
                w.inst(OP_EXECUTION_MODE, &[main_fn, 5089]); // RequireFullQuadsKHR
            }
        }
        Stage::Vertex | Stage::Geometry | Stage::TessControl | Stage::TessEval => {}
    }
    for &(_, mode, width) in &float_modes {
        w.inst(OP_EXECUTION_MODE, &[main_fn, mode, width]);
    }
    for mode in &module.stage_config.modes {
        let mut ops = vec![main_fn];
        ops.extend_from_slice(mode);
        w.inst(OP_EXECUTION_MODE, &ops);
    }

    let image_array_len = module.texture_slots.max(module.storage_slots).max(1);
    if uses_textures || uses_storage {
        let mut tag = Vec::new();
        encode_str(&mut tag, &format!("{IMAGE_SLOTS_TAG}{image_array_len}"));
        w.inst(OP_MODULE_PROCESSED, &tag);
    }

    // Types
    let t_i32 = w.id();
    let t_ptr_in_i32 = w.id();
    let t_ptr_in_bool = w.id();
    let t_ptr_in_v4f = w.id();
    let t_ptr_out_v4f = w.id();
    let t_ptr_out_f32 = w.id();
    let has_sample_mask = exports.contains(&ExportTarget::SampleMask);
    let sample_mask_types = has_sample_mask.then(|| (w.id(), w.id(), w.id(), w.id()));
    let t_void = w.id();
    let t_bool = w.id();
    let t_u32 = w.id();
    let t_u64 = w.id();
    let t_f32 = w.id();
    let t_uvec3 = w.id();
    let t_uvec4 = w.id();
    let t_fn = w.id();

    let c_32 = w.id();
    let t_sgpr_arr = w.id();
    let t_push_struct = w.id();
    let t_ptr_push_struct = w.id();
    let t_ptr_push_u32 = w.id();
    let t_ptr_in_uvec3 = w.id();
    let t_ptr_in_u32 = w.id();

    let c_2 = w.id();
    let t_ballot_arr = w.id();
    let t_ptr_wg_ballot_arr = w.id();
    let t_ptr_wg_u32 = w.id();

    let c_lds_len = w.id();
    let t_lds_arr = w.id();
    let t_ptr_wg_lds_arr = w.id();

    let uses_spill = module.spill_dwords > 0 && !uses_bda_scratch;
    let c_spill_len = uses_spill.then(|| w.id());
    let t_spill_arr = uses_spill.then(|| w.id());
    let t_ptr_func_spill_arr = uses_spill.then(|| w.id());
    let scratch_spec_ids = uses_bda_scratch.then(|| (w.id(), w.id()));
    let c_64 = uses_wave_lds.then(|| w.id());
    let t_wave_lds_arr = uses_wave_lds.then(|| w.id());
    let t_ptr_wg_wave_lds_arr = uses_wave_lds.then(|| w.id());
    let t_accel_struct = uses_ray_query.then(|| w.id());
    let t_ray_query = uses_ray_query.then(|| w.id());
    let t_ptr_func_ray_query = uses_ray_query.then(|| w.id());
    let ray_query_fn = uses_ray_query.then(|| (w.id(), w.id()));
    let t_ptr_img_u32 = uses_storage.then(|| w.id());
    // BMA traversal shortcuts (see `crate::bma`): compute shaders that test
    // box nodes get the sampling / shortcut instrumentation.
    let uses_bma = stage == Stage::Compute
        && (module.bma || crate::bma::shader_instrumentation_enabled())
        && has_bvh_box;
    let bvh_page_dir_spec = use_bvh_residency_guard.then(|| (w.id(), w.id()));
    let c_lds_max_idx = (module.uses_lds && !module.stage_config.exempt_lds_bounds).then(|| w.id());
    // Loop watchdog: every conditional loop test counts one iteration on a
    // per-invocation counter and leaves the loop once it passes
    // `loop_watchdog`. A translated loop that never ends (a mistranslated
    // exit, a state machine stuck in one state) otherwise hangs the GPU and
    // loses the device; capped, the shader ends with a wrong result instead.
    // Not the loops whose count the program itself fixes ([`crate::trips`]).
    let counted_back_edges = crate::trips::counted_back_edges(module);
    let loop_guard = module.blocks.iter().enumerate().any(|(bi, b)| {
        matches!(
            b.term,
            Terminator::Loop { cond: Some(_), .. } | Terminator::BackEdge { cond: Some(_), .. }
        ) && !counted_back_edges.contains(&bi)
    });
    // The program's own constant tables ([`SsaOp::CodeDword`]): table, the
    // variable that holds it, and its pointer type and value (made with the
    // constants).
    let mut code_tables: Vec<(std::sync::Arc<[u32]>, u32, u32, u32)> = Vec::new();
    for inst in live() {
        if let SsaOp::CodeDword { table, .. } = &inst.op
            && !code_tables.iter().any(|t| t.0 == *table)
        {
            code_tables.push((table.clone(), w.id(), w.id(), w.id()));
        }
    }
    let t_ptr_func_u32 =
        (uses_spill || uses_bma || loop_guard || uses_locals_u32 || !code_tables.is_empty())
            .then(|| w.id());
    let local_var_ids: Vec<(Ty, u32)> = module.local_vars.iter().map(|&ty| (ty, w.id())).collect();
    let loop_guard_var = loop_guard.then(|| w.id());
    let spill_var = uses_spill.then(|| w.id());
    // (table address low, high spec constants, per-invocation ray counter)
    let bma_ids = uses_bma.then(|| (w.id(), w.id(), w.id()));

    // PhysicalStorageBuffer pointer types (scalar u32 & 128-bit uvec4)
    let t_bda_u32_struct = w.id();
    let t_bda_u32_ptr = w.id();
    let t_bda_u32_field_ptr = w.id();
    let t_bda_uvec4_struct = w.id();
    let t_bda_uvec4_ptr = w.id();
    let t_bda_uvec4_field_ptr = w.id();

    let t_v2f = w.id();
    let t_v3f = w.id();
    let t_v4f = w.id();
    let t_uv2 = w.id();
    // Per image class: image, sampled image, array, pointer to array, pointer.
    let t_img: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_sampled: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_img_arr: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_ptr_img_arr: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_ptr_img: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_simg: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_simg_arr: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_aimg: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_aimg_arr: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_ptr_aimg_arr: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_ptr_aimg: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_ptr_simg_arr: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_ptr_simg: [u32; 4] = std::array::from_fn(|_| w.id());
    let t_sampler = w.id();
    let c_img_len = w.id();
    let t_sampler_arr = w.id();
    let t_ptr_sampler_arr = w.id();
    let t_ptr_sampler = w.id();

    // Decorations
    if stage.has_workgroup() {
        w.inst(
            OP_DECORATE,
            &[global_id_var, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
        );
    }
    prim.decorate(&mut w);
    if let Some(v) = bary_var {
        w.inst(OP_DECORATE, &[v, DEC_BUILTIN, BUILTIN_BARY_COORD_KHR]);
    }
    for &(loc, flat, var) in &attr_vars {
        w.inst(OP_DECORATE, &[var, DEC_LOCATION, u32::from(loc)]);
        if vertex_locs.contains(&loc) {
            w.inst(OP_DECORATE, &[var, DEC_PER_VERTEX_KHR]);
        } else if flat {
            w.inst(OP_DECORATE, &[var, DEC_FLAT]);
        }
    }
    if let Some(v) = vid_var {
        w.inst(OP_DECORATE, &[v, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    }
    if let Some(v) = iid_var {
        w.inst(OP_DECORATE, &[v, DEC_BUILTIN, BUILTIN_INSTANCE_INDEX]);
    }
    if let Some(v) = frag_coord_var {
        w.inst(OP_DECORATE, &[v, DEC_BUILTIN, BUILTIN_FRAG_COORD]);
    }
    if let Some(v) = front_facing_var {
        w.inst(OP_DECORATE, &[v, DEC_BUILTIN, BUILTIN_FRONT_FACING]);
    }
    if let Some(v) = sample_id_var {
        w.inst(OP_DECORATE, &[v, DEC_BUILTIN, BUILTIN_SAMPLE_ID]);
    }
    let mut mrt_locations =
        mrt_location_map(stage, module.stage_config.ps_cb_shader_mask, &exports);
    let dual_source = stage == Stage::Pixel && module.stage_config.ps_dual_source;
    if dual_source {
        (mrt_locations[0], mrt_locations[1]) = (0, 0);
    }
    for &(t, var) in &out_vars {
        match t {
            ExportTarget::Mrt(n) => {
                let loc = mrt_locations[usize::from(n.min(7))];
                w.inst(OP_DECORATE, &[var, DEC_LOCATION, u32::from(loc)]);
                if dual_source && n <= 1 {
                    w.inst(OP_DECORATE, &[var, DEC_INDEX, u32::from(n)]);
                }
            }
            ExportTarget::Param(n) => {
                w.inst(OP_DECORATE, &[var, DEC_LOCATION, u32::from(n)]);
            }
            // Mesh vertices' Position is a member of the per-vertex block.
            ExportTarget::Position if stage == Stage::Mesh => {}
            ExportTarget::Position => w.inst(OP_DECORATE, &[var, DEC_BUILTIN, BUILTIN_POSITION]),
            ExportTarget::Depth => w.inst(OP_DECORATE, &[var, DEC_BUILTIN, BUILTIN_FRAG_DEPTH]),
            ExportTarget::SampleMask => {
                w.inst(OP_DECORATE, &[var, DEC_BUILTIN, BUILTIN_SAMPLE_MASK])
            }
            ExportTarget::Primitive | ExportTarget::TessFactor(_) => {}
        }
    }
    if let Some(p) = &pair {
        w.inst(
            OP_DECORATE,
            &[p.groups, DEC_SPEC_ID, SPEC_ID_PAIR_GROUPS[p.axis]],
        );
        w.inst(OP_DECORATE, &[p.size, DEC_BUILTIN, BUILTIN_WORKGROUP_SIZE]);
    }
    if let Some(v) = local_idx_var {
        w.inst(
            OP_DECORATE,
            &[v, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_INDEX],
        );
    }
    for (var, builtin) in compute_id_vars {
        if let Some(var) = var {
            w.inst(OP_DECORATE, &[var, DEC_BUILTIN, builtin]);
        }
    }
    if let Some(v) = sg_local_id_var {
        w.inst(
            OP_DECORATE,
            &[v, DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID],
        );
    }
    // A pixel shader's integer inputs are not interpolated.
    if stage == Stage::Pixel {
        for v in [sample_id_var, sg_local_id_var].into_iter().flatten() {
            w.inst(OP_DECORATE, &[v, DEC_FLAT]);
        }
    }
    if let Some(v) = &windows {
        v.decorate(&mut w);
    }
    if let Some((var, block, _, _)) = dyn_ubo {
        w.inst(OP_DECORATE, &[block, DEC_BLOCK]);
        w.inst(OP_MEMBER_DECORATE, &[block, 0, DEC_OFFSET, 0]);
        for k in 1..4 {
            w.inst(OP_MEMBER_DECORATE, &[block, k, DEC_OFFSET, 4 * k]);
        }
        w.inst(OP_DECORATE, &[var, DEC_DESCRIPTOR_SET, 0]);
        w.inst(OP_DECORATE, &[var, DEC_BINDING, BINDING_DYN_TABLE]);
    }
    if let Some(asks) = asks {
        w.inst(OP_DECORATE, &[asks, DEC_SPEC_ID, SPEC_ID_REQUESTS]);
    }
    if let Some((lo, hi, _)) = bma_ids {
        w.inst(
            OP_DECORATE,
            &[lo, DEC_SPEC_ID, crate::bma::SPEC_ID_TABLE_LO],
        );
        w.inst(
            OP_DECORATE,
            &[hi, DEC_SPEC_ID, crate::bma::SPEC_ID_TABLE_HI],
        );
    }
    if let Some((slo, shi)) = scratch_spec_ids {
        w.inst(
            OP_DECORATE,
            &[slo, DEC_SPEC_ID, crate::spill::SPEC_ID_SCRATCH_LO],
        );
        w.inst(
            OP_DECORATE,
            &[shi, DEC_SPEC_ID, crate::spill::SPEC_ID_SCRATCH_HI],
        );
    }
    if let Some((plo, phi)) = bvh_page_dir_spec {
        w.inst(
            OP_DECORATE,
            &[plo, DEC_SPEC_ID, crate::bvh::SPEC_ID_PAGE_DIR_LO],
        );
        w.inst(
            OP_DECORATE,
            &[phi, DEC_SPEC_ID, crate::bvh::SPEC_ID_PAGE_DIR_HI],
        );
    }
    w.inst(OP_DECORATE, &[t_sgpr_arr, DEC_ARRAY_STRIDE, 4]);
    w.inst(OP_DECORATE, &[t_push_struct, DEC_BLOCK]);
    w.inst(OP_MEMBER_DECORATE, &[t_push_struct, 0, DEC_OFFSET, 0]);
    if use_thread_dims {
        w.inst(
            OP_MEMBER_DECORATE,
            &[
                t_push_struct,
                1,
                DEC_OFFSET,
                crate::geometry::PUSH_WORDS_WIDE * 4,
            ],
        );
    }
    w.inst(OP_DECORATE, &[t_bda_u32_struct, DEC_BLOCK]);
    w.inst(OP_MEMBER_DECORATE, &[t_bda_u32_struct, 0, DEC_OFFSET, 0]);
    w.inst(OP_DECORATE, &[t_bda_uvec4_struct, DEC_BLOCK]);
    w.inst(OP_MEMBER_DECORATE, &[t_bda_uvec4_struct, 0, DEC_OFFSET, 0]);
    let image_vars = IMAGE_DIMS
        .iter()
        .enumerate()
        .map(|(i, &d)| (tex_vars[i], texture_binding(d)))
        .chain(std::iter::once((samp_var, BINDING_SAMPLERS)))
        .chain(
            IMAGE_DIMS
                .iter()
                .enumerate()
                .map(|(i, &d)| (simg_vars[i], storage_binding(d))),
        )
        .chain(
            IMAGE_DIMS
                .iter()
                .enumerate()
                .map(|(i, &d)| (aimg_vars[i], storage_binding(d))),
        )
        .chain(
            IMAGE_DIMS
                .iter()
                .enumerate()
                .map(|(i, &d)| (wide_images[i].map(|v| v.var), storage_binding(d))),
        )
        .collect::<Vec<_>>();
    for (var, binding) in image_vars {
        if let Some(v) = var {
            w.inst(OP_DECORATE, &[v, DEC_DESCRIPTOR_SET, 0]);
            w.inst(OP_DECORATE, &[v, DEC_BINDING, binding]);
        }
    }
    for (i, v) in shared_vars.iter().enumerate() {
        if let &Some((v, ..)) = v {
            w.inst(OP_DECORATE, &[v, DEC_DESCRIPTOR_SET, SHARED_SET]);
            w.inst(OP_DECORATE, &[v, DEC_BINDING, i as u32]);
        }
    }
    let annotations_insert_pos = w.body.len();

    // Type definitions
    w.inst(OP_TYPE_VOID, &[t_void]);
    w.inst(OP_TYPE_BOOL, &[t_bool]);
    w.inst(OP_TYPE_INT, &[t_u32, 32, 0]);
    w.inst(OP_TYPE_INT, &[t_u64, 64, 0]);
    w.inst(OP_TYPE_FLOAT, &[t_f32, 32]);
    w.inst(OP_TYPE_VECTOR, &[t_uvec3, t_u32, 3]);
    w.inst(OP_TYPE_VECTOR, &[t_uvec4, t_u32, 4]);
    w.inst(OP_TYPE_FUNCTION, &[t_fn, t_void]);

    w.inst(OP_CONSTANT, &[t_u32, c_32, 32]);
    // Modules reading the mesh emulation's words (past the title's 32
    // SGPRs) declare the wide block; every other one keeps 32 words.
    let wide_push = module.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| !i.dead && matches!(i.op, SsaOp::PushConstSgpr(n) if n >= 32))
    });
    if wide_push {
        let c_wide = w.id();
        w.inst(
            OP_CONSTANT,
            &[t_u32, c_wide, crate::geometry::PUSH_WORDS_WIDE],
        );
        w.inst(OP_TYPE_ARRAY, &[t_sgpr_arr, t_u32, c_wide]);
    } else {
        w.inst(OP_TYPE_ARRAY, &[t_sgpr_arr, t_u32, c_32]);
    }
    if use_thread_dims {
        w.inst(OP_TYPE_STRUCT, &[t_push_struct, t_sgpr_arr, t_uvec3]);
    } else {
        w.inst(OP_TYPE_STRUCT, &[t_push_struct, t_sgpr_arr]);
    }
    if let Some(t_p) = t_ptr_push_uvec3 {
        w.inst(OP_TYPE_POINTER, &[t_p, SC_PUSH_CONSTANT, t_uvec3]);
    }
    if let Some(t_p) = t_ptr_func_bool {
        w.inst(OP_TYPE_POINTER, &[t_p, SC_FUNCTION, t_bool]);
    }
    w.inst(
        OP_TYPE_POINTER,
        &[t_ptr_push_struct, SC_PUSH_CONSTANT, t_push_struct],
    );
    w.inst(OP_TYPE_POINTER, &[t_ptr_push_u32, SC_PUSH_CONSTANT, t_u32]);

    w.inst(OP_TYPE_POINTER, &[t_ptr_in_uvec3, SC_INPUT, t_uvec3]);
    w.inst(OP_TYPE_POINTER, &[t_ptr_in_u32, SC_INPUT, t_u32]);

    w.inst(OP_CONSTANT, &[t_u32, c_2, 2]);
    let ballot_dwords = if shared_ballots {
        let lanes = module.workgroup_size.iter().product::<u32>();
        lanes.div_ceil(64).max(1) * 2
    } else {
        2
    };
    let c_ballot_dwords = w.id();
    w.inst(OP_CONSTANT, &[t_u32, c_ballot_dwords, ballot_dwords]);
    w.inst(OP_TYPE_ARRAY, &[t_ballot_arr, t_u32, c_ballot_dwords]);
    w.inst(
        OP_TYPE_POINTER,
        &[t_ptr_wg_ballot_arr, SC_WORKGROUP, t_ballot_arr],
    );
    w.inst(OP_TYPE_POINTER, &[t_ptr_wg_u32, SC_WORKGROUP, t_u32]);

    // The console's 64 KiB LDS, cut to what the host lets one workgroup
    // declare beside this module's other workgroup arrays: amdvlk on an RX
    // 580 allows 32 KiB and crashed compiling a module that declared more.
    // Indexes stay clamped to the array (`c_lds_max_idx`).
    let other_wg_dwords =
        if shared_ballots { ballot_dwords } else { 0 } + if uses_wave_lds { 64 } else { 0 };
    let max_lds_dwords: u32 = (host_shared_memory_bytes() / 4)
        .saturating_sub(other_wg_dwords)
        .clamp(1, 16384);
    #[allow(non_snake_case)]
    let MAX_LDS_DWORDS = max_lds_dwords;
    let lds_dwords = if module.uses_lds {
        let constants: HashMap<_, _> = live()
            .filter_map(|inst| match inst.op {
                SsaOp::ConstU32(bits) => Some((inst.id, bits)),
                _ => None,
            })
            .collect();
        // With an address made at run time, what the program's registers
        // declare and one dword more, where indexes past the end are clamped
        // to (the console drops those); with none declared, all there is. The
        // card runs only as many groups at once as this fits into the 64 KiB
        // of a compute unit: at 32 KiB each, two on a unit that holds forty
        // waves (RX 580: the title's temporal resolve took 11.9 ms, and 4.4
        // with its own 512 bytes). All there is too where an index is used
        // unclamped: past the end it would reach another group's.
        // Constant-only kernels only need the highest referenced word.
        let unclamped = module.stage_config.exempt_lds_bounds || lds_rmw(module);
        live()
            .filter_map(|inst| match inst.op {
                SsaOp::LdsLoadU32 { byte_addr }
                | SsaOp::LdsStoreU32 { byte_addr, .. }
                | SsaOp::LdsAtomicAddU32 { byte_addr, .. }
                | SsaOp::LdsAtomic { byte_addr, .. } => Some(byte_addr),
                SsaOp::Alu {
                    op: AluOp::Rmw { lds: true, .. },
                    ref args,
                } => Some(args[0]),
                _ => None,
            })
            .try_fold(1, |size, address| {
                constants
                    .get(&address)
                    .map(|&bytes| size.max((bytes / 4 + 1).min(MAX_LDS_DWORDS)))
            })
            .unwrap_or(match module.stage_config.declared_lds_dwords {
                _ if unclamped => MAX_LDS_DWORDS,
                0 => MAX_LDS_DWORDS,
                declared => (declared + 1).min(MAX_LDS_DWORDS),
            })
    } else {
        1
    };
    // One group's share of the LDS when two groups sit side by side.
    let lds_half = lds_dwords.min(module.stage_config.declared_lds_dwords);
    let mut c_pair_lds_half = None;
    if let Some(p) = &pair {
        let constant = |w: &mut Writer, v: u32| {
            let id = w.id();
            w.inst(OP_CONSTANT, &[t_u32, id, v]);
            id
        };
        w.inst(OP_SPEC_CONSTANT, &[t_u32, p.groups, 1]);
        w.inst(OP_CONSTANT, &[t_u32, p.n, module.workgroup_size[p.axis]]);
        let mut sides = [p.n; 3];
        for a in [0, 1, 2] {
            if a != p.axis {
                sides[a] = constant(&mut w, module.workgroup_size[a]);
            }
        }
        let mut size = sides;
        size[p.axis] = w.id();
        w.inst(
            OP_SPEC_CONSTANT_OP,
            &[
                t_u32,
                size[p.axis],
                u32::from(OP_I_MUL),
                sides[p.axis],
                p.groups,
            ],
        );
        w.inst(
            OP_SPEC_CONSTANT_COMPOSITE,
            &[t_uvec3, p.size, size[0], size[1], size[2]],
        );
        if module.uses_lds {
            let alone = w.id();
            let one = constant(&mut w, 1);
            w.inst(
                OP_SPEC_CONSTANT_OP,
                &[t_bool, alone, u32::from(OP_I_EQUAL), p.groups, one],
            );
            let pick = |w: &mut Writer, id: u32, whole: u32, both: u32| {
                let ids = [constant(w, whole), constant(w, both)];
                w.inst(
                    OP_SPEC_CONSTANT_OP,
                    &[t_u32, id, u32::from(OP_SELECT), alone, ids[0], ids[1]],
                );
            };
            pick(&mut w, c_lds_len, lds_dwords, lds_half * 2);
            if let Some(c_max) = c_lds_max_idx {
                pick(&mut w, c_max, lds_dwords - 1, lds_half - 1);
            }
            c_pair_lds_half = Some((constant(&mut w, lds_half), constant(&mut w, 5)));
        } else {
            w.inst(OP_CONSTANT, &[t_u32, c_lds_len, lds_dwords]);
        }
    } else {
        w.inst(OP_CONSTANT, &[t_u32, c_lds_len, lds_dwords]);
        if let Some(c_max) = c_lds_max_idx {
            w.inst(OP_CONSTANT, &[t_u32, c_max, lds_dwords.saturating_sub(1)]);
        }
    }
    w.inst(OP_TYPE_ARRAY, &[t_lds_arr, t_u32, c_lds_len]);
    w.inst(
        OP_TYPE_POINTER,
        &[t_ptr_wg_lds_arr, SC_WORKGROUP, t_lds_arr],
    );

    if uses_spill {
        let c_len = c_spill_len.unwrap();
        let t_arr = t_spill_arr.unwrap();
        let t_ptr_arr = t_ptr_func_spill_arr.unwrap();
        let t_ptr_el = t_ptr_func_u32.unwrap();
        w.inst(OP_CONSTANT, &[t_u32, c_len, module.spill_dwords.max(1)]);
        w.inst(OP_TYPE_ARRAY, &[t_arr, t_u32, c_len]);
        w.inst(OP_TYPE_POINTER, &[t_ptr_arr, SC_FUNCTION, t_arr]);
        w.inst(OP_TYPE_POINTER, &[t_ptr_el, SC_FUNCTION, t_u32]);
    } else if let Some(t_ptr_el) = t_ptr_func_u32 {
        w.inst(OP_TYPE_POINTER, &[t_ptr_el, SC_FUNCTION, t_u32]);
    }
    if let (Some(c64), Some(t_arr), Some(t_ptr_arr)) = (c_64, t_wave_lds_arr, t_ptr_wg_wave_lds_arr)
    {
        w.inst(OP_CONSTANT, &[t_u32, c64, 64]);
        w.inst(OP_TYPE_ARRAY, &[t_arr, t_u32, c64]);
        w.inst(OP_TYPE_POINTER, &[t_ptr_arr, SC_WORKGROUP, t_arr]);
    }
    if let Some(t_ptr) = t_ptr_img_u32 {
        w.inst(OP_TYPE_POINTER, &[t_ptr, SC_IMAGE, t_u32]);
    }
    if let Some(t_ptr) = t_ptr_img_u64 {
        w.inst(OP_TYPE_POINTER, &[t_ptr, SC_IMAGE, t_u64]);
    }
    if let (Some(t_as), Some(t_rq), Some(t_ptr_rq)) =
        (t_accel_struct, t_ray_query, t_ptr_func_ray_query)
    {
        w.inst(OP_TYPE_ACCELERATION_STRUCTURE_KHR, &[t_as]);
        w.inst(crate::rayquery::OP_TYPE_RAY_QUERY_KHR, &[t_rq]);
        w.inst(OP_TYPE_POINTER, &[t_ptr_rq, SC_FUNCTION, t_rq]);
    }

    w.inst(OP_TYPE_STRUCT, &[t_bda_u32_struct, t_u32]);
    w.inst(
        OP_TYPE_POINTER,
        &[t_bda_u32_ptr, SC_PHYSICAL_STORAGE_BUFFER, t_bda_u32_struct],
    );
    w.inst(
        OP_TYPE_POINTER,
        &[t_bda_u32_field_ptr, SC_PHYSICAL_STORAGE_BUFFER, t_u32],
    );

    w.inst(OP_TYPE_STRUCT, &[t_bda_uvec4_struct, t_uvec4]);
    w.inst(
        OP_TYPE_POINTER,
        &[
            t_bda_uvec4_ptr,
            SC_PHYSICAL_STORAGE_BUFFER,
            t_bda_uvec4_struct,
        ],
    );
    w.inst(
        OP_TYPE_POINTER,
        &[t_bda_uvec4_field_ptr, SC_PHYSICAL_STORAGE_BUFFER, t_uvec4],
    );

    w.inst(OP_TYPE_VECTOR, &[t_v2f, t_f32, 2]);
    w.inst(OP_TYPE_VECTOR, &[t_v4f, t_f32, 4]);
    w.inst(OP_TYPE_INT, &[t_i32, 32, 1]);
    w.inst(OP_TYPE_POINTER, &[t_ptr_in_i32, SC_INPUT, t_i32]);
    w.inst(OP_TYPE_POINTER, &[t_ptr_in_bool, SC_INPUT, t_bool]);
    w.inst(OP_TYPE_POINTER, &[t_ptr_in_v4f, SC_INPUT, t_v4f]);
    w.inst(OP_TYPE_POINTER, &[t_ptr_out_v4f, SC_OUTPUT, t_v4f]);
    w.inst(OP_TYPE_POINTER, &[t_ptr_out_f32, SC_OUTPUT, t_f32]);
    if let Some((c_sm_len, t_sm_arr, t_ptr_out_sm_arr, t_ptr_out_u32)) = sample_mask_types {
        w.inst(OP_CONSTANT, &[t_u32, c_sm_len, 1]);
        w.inst(OP_TYPE_ARRAY, &[t_sm_arr, t_u32, c_sm_len]);
        w.inst(OP_TYPE_POINTER, &[t_ptr_out_sm_arr, SC_OUTPUT, t_sm_arr]);
        w.inst(OP_TYPE_POINTER, &[t_ptr_out_u32, SC_OUTPUT, t_u32]);
    }
    w.inst(OP_TYPE_VECTOR, &[t_uv2, t_u32, 2]);
    w.inst(OP_TYPE_VECTOR, &[t_v3f, t_f32, 3]);
    if let Some((fn_type, _)) = ray_query_fn {
        w.inst(
            OP_TYPE_FUNCTION,
            &[
                fn_type, t_f32, t_u64, t_u32, t_u32, t_v3f, t_f32, t_v3f, t_f32,
            ],
        );
    }
    if uses_textures || uses_storage {
        // Float images of each class in use; format Unknown (the view says
        // what it is).
        w.inst(OP_CONSTANT, &[t_u32, c_img_len, image_array_len]);
        for (i, &d) in IMAGE_DIMS.iter().enumerate() {
            let (sdim, arrayed) = spirv_dim(d);
            if tex_dims[i] {
                w.inst(OP_TYPE_IMAGE, &[t_img[i], t_f32, sdim, 0, arrayed, 0, 1, 0]);
                w.inst(OP_TYPE_SAMPLED_IMAGE, &[t_sampled[i], t_img[i]]);
                w.inst(OP_TYPE_ARRAY, &[t_img_arr[i], t_img[i], c_img_len]);
                w.inst(
                    OP_TYPE_POINTER,
                    &[t_ptr_img_arr[i], SC_UNIFORM_CONSTANT, t_img_arr[i]],
                );
                w.inst(
                    OP_TYPE_POINTER,
                    &[t_ptr_img[i], SC_UNIFORM_CONSTANT, t_img[i]],
                );
            }
            if stor_dims[i] {
                w.inst(
                    OP_TYPE_IMAGE,
                    &[t_simg[i], t_f32, sdim, 0, arrayed, 0, 2, 0],
                );
                w.inst(OP_TYPE_ARRAY, &[t_simg_arr[i], t_simg[i], c_img_len]);
                if atom_dims[i] {
                    // Sampled type u32, storage (2), format R32ui (33).
                    w.inst(
                        OP_TYPE_IMAGE,
                        &[t_aimg[i], t_u32, sdim, 0, arrayed, 0, 2, 33],
                    );
                    w.inst(OP_TYPE_ARRAY, &[t_aimg_arr[i], t_aimg[i], c_img_len]);
                    w.inst(
                        OP_TYPE_POINTER,
                        &[t_ptr_aimg_arr[i], SC_UNIFORM_CONSTANT, t_aimg_arr[i]],
                    );
                    w.inst(
                        OP_TYPE_POINTER,
                        &[t_ptr_aimg[i], SC_UNIFORM_CONSTANT, t_aimg[i]],
                    );
                }
                if let Some(v) = &wide_images[i] {
                    // Sampled type u64, storage (2), format R64ui (40).
                    w.inst(OP_TYPE_IMAGE, &[v.image, t_u64, sdim, 0, arrayed, 0, 2, 40]);
                    w.inst(OP_TYPE_ARRAY, &[v.array, v.image, c_img_len]);
                    w.inst(
                        OP_TYPE_POINTER,
                        &[v.ptr_array, SC_UNIFORM_CONSTANT, v.array],
                    );
                    w.inst(
                        OP_TYPE_POINTER,
                        &[v.ptr_image, SC_UNIFORM_CONSTANT, v.image],
                    );
                }
                w.inst(
                    OP_TYPE_POINTER,
                    &[t_ptr_simg_arr[i], SC_UNIFORM_CONSTANT, t_simg_arr[i]],
                );
                w.inst(
                    OP_TYPE_POINTER,
                    &[t_ptr_simg[i], SC_UNIFORM_CONSTANT, t_simg[i]],
                );
            }
        }
        if shared_vars.iter().any(Option::is_some) {
            let len = w.id();
            w.inst(OP_CONSTANT, &[t_u32, len, SHARED_IMAGES]);
            for (i, v) in shared_vars.iter().enumerate() {
                if let &Some((_, arr, ptr)) = v {
                    w.inst(OP_TYPE_ARRAY, &[arr, t_img[i], len]);
                    w.inst(OP_TYPE_POINTER, &[ptr, SC_UNIFORM_CONSTANT, arr]);
                }
            }
        }
        w.inst(OP_TYPE_SAMPLER, &[t_sampler]);
        w.inst(OP_TYPE_ARRAY, &[t_sampler_arr, t_sampler, c_img_len]);
        w.inst(
            OP_TYPE_POINTER,
            &[t_ptr_sampler_arr, SC_UNIFORM_CONSTANT, t_sampler_arr],
        );
        w.inst(
            OP_TYPE_POINTER,
            &[t_ptr_sampler, SC_UNIFORM_CONSTANT, t_sampler],
        );
    }

    // Constant pool
    let mut const_u32: HashMap<u32, u32> = HashMap::default();
    let mut const_u64: HashMap<u64, u32> = HashMap::default();
    let mut const_f32: HashMap<u32, u32> = HashMap::default();
    const_u32.insert(2, c_2);
    const_u32.insert(32, c_32);

    let c_true = w.id();
    let c_false = w.id();
    w.inst(OP_CONSTANT_TRUE, &[t_bool, c_true]);
    w.inst(OP_CONSTANT_FALSE, &[t_bool, c_false]);
    if let Some(asks) = asks {
        w.inst(OP_SPEC_CONSTANT_TRUE, &[t_bool, asks]);
    }

    for val in [
        0u32,
        1,
        3,
        4,
        5,
        8,
        31,
        32,
        63,
        64,
        0x108,
        0x200,
        0x7f80_0000,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        loop_watchdog(stage),
    ] {
        const_u32.entry(val).or_insert_with(|| {
            let id = w.id();
            w.inst(OP_CONSTANT, &[t_u32, id, val]);
            id
        });
    }
    let c_zero = const_u32[&0];
    let c_one = const_u32[&1];
    let c_two = const_u32[&2];
    let c_scope_wg = c_two; // Scope::Workgroup = 2
    let c_scope_subgroup = const_u32[&3]; // Scope::Subgroup = 3
    let c_sem_wg = const_u32[&0x108]; // AcquireRelease | WorkgroupMemory
    let c_invalid_node = const_u32[&0xffff_ffff];
    let c_i32_max = const_u32[&0x7fff_ffff];
    let c_i32_min = const_u32[&0x8000_0000];

    let c_fzero = w.id();
    w.inst(OP_CONSTANT, &[t_f32, c_fzero, 0.0f32.to_bits()]);
    const_f32.insert(0.0f32.to_bits(), c_fzero);
    let c_finf = w.id();
    w.inst(OP_CONSTANT, &[t_f32, c_finf, f32::INFINITY.to_bits()]);
    const_f32.insert(f32::INFINITY.to_bits(), c_finf);

    let c_fone = w.id();
    w.inst(OP_CONSTANT, &[t_f32, c_fone, 1.0f32.to_bits()]);
    const_f32.insert(1.0f32.to_bits(), c_fone);

    // Saturation bounds for RDNA2 v_cvt_{u32,i32}_f32 (prevents SPIR-V OpConvertFTo{U,S} UB).
    let c_fu32_max = w.id();
    w.inst(OP_CONSTANT, &[t_f32, c_fu32_max, 0x4f7f_ffffu32]); // 4294967040.0
    let c_fu32_hi = w.id();
    w.inst(OP_CONSTANT, &[t_f32, c_fu32_hi, 0x4f80_0000u32]); // 4294967296.0
    let c_fi32_min = w.id();
    w.inst(OP_CONSTANT, &[t_f32, c_fi32_min, 0xcf00_0000u32]); // -2147483648.0
    let c_fi32_max = w.id();
    w.inst(OP_CONSTANT, &[t_f32, c_fi32_max, 0x4eff_ffffu32]); // 2147483520.0
    let c_fi32_hi = w.id();
    w.inst(OP_CONSTANT, &[t_f32, c_fi32_hi, 0x4f00_0000u32]); // 2147483648.0
    let nan_scrub_enabled = crate::envx::var_os("STRATA_NAN_SCRUB").is_none_or(|v| v != "0");
    let c_nan_magnitude = w.id();
    w.inst(OP_CONSTANT, &[t_u32, c_nan_magnitude, 0x7fff_ffff]);
    let c_default_nan = w.id();
    w.inst(OP_CONSTANT, &[t_u32, c_default_nan, f32::NAN.to_bits()]);
    let c_nan_zero = w.id();
    w.inst(OP_CONSTANT, &[t_u32, c_nan_zero, 0]);

    let c_32_u64 = w.id();
    w.inst(OP_CONSTANT, &[t_u64, c_32_u64, 32, 0]);
    const_u64.insert(32, c_32_u64);

    // Pre-emit constants referenced by live SSA instructions
    let mut needs_bvh_offsets = false;
    for block in &module.blocks {
        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            match &inst.op {
                SsaOp::ConstU32(v) => {
                    const_u32.entry(*v).or_insert_with(|| {
                        let id = w.id();
                        w.inst(OP_CONSTANT, &[t_u32, id, *v]);
                        id
                    });
                }
                SsaOp::MemoryBarrier { scope, semantics } => {
                    for &v in &[*scope, *semantics] {
                        const_u32.entry(v).or_insert_with(|| {
                            let id = w.id();
                            w.inst(OP_CONSTANT, &[t_u32, id, v]);
                            id
                        });
                    }
                }
                SsaOp::ConstF32(bits) => {
                    const_f32.entry(*bits).or_insert_with(|| {
                        let id = w.id();
                        w.inst(OP_CONSTANT, &[t_f32, id, *bits]);
                        id
                    });
                }
                SsaOp::PushConstSgpr(idx) => {
                    const_u32.entry(*idx as u32).or_insert_with(|| {
                        let id = w.id();
                        w.inst(OP_CONSTANT, &[t_u32, id, *idx as u32]);
                        id
                    });
                }
                SsaOp::SpillLoad { slot } | SsaOp::SpillStore { slot, .. } => {
                    const_u32.entry(*slot).or_insert_with(|| {
                        let id = w.id();
                        w.inst(OP_CONSTANT, &[t_u32, id, *slot]);
                        id
                    });
                }
                SsaOp::BdaLoad { byte_offset, .. } | SsaOp::BdaStore { byte_offset, .. } => {
                    if *byte_offset != 0 {
                        let off = *byte_offset as u64;
                        const_u64.entry(off).or_insert_with(|| {
                            let id = w.id();
                            w.inst(OP_CONSTANT, &[t_u64, id, off as u32, (off >> 32) as u32]);
                            id
                        });
                    }
                    if let SsaOp::BdaStore { values, .. } = &inst.op
                        && values.len() != 4
                    {
                        for lane in 1..values.len() {
                            let off = lane as u64 * 4;
                            const_u64.entry(off).or_insert_with(|| {
                                let id = w.id();
                                w.inst(OP_CONSTANT, &[t_u64, id, off as u32, (off >> 32) as u32]);
                                id
                            });
                        }
                    }
                }
                SsaOp::BvhIntersectRay { .. } => {
                    if !use_radv_bvh64 {
                        needs_bvh_offsets = true;
                    }
                }
                SsaOp::ImageSample { slot, .. }
                | SsaOp::ImageSampleDref { slot, .. }
                | SsaOp::ImageQuerySize { slot, .. }
                | SsaOp::ImageQueryLod { slot, .. }
                | SsaOp::ImageFetch { slot, .. }
                | SsaOp::ImageStore { slot, .. }
                | SsaOp::ImageAtomic { slot, .. } => {
                    let slot = *slot & !SHARED_SLOT;
                    const_u32.entry(slot).or_insert_with(|| {
                        let id = w.id();
                        w.inst(OP_CONSTANT, &[t_u32, id, slot]);
                        id
                    });
                }
                SsaOp::WavePermute { op, .. } => {
                    use crate::wave_ops::LanePermuteOp;
                    let mut needed: Vec<u32> = Vec::new();
                    match *op {
                        LanePermuteOp::ReadLane { lane } | LanePermuteOp::WriteLane { lane } => {
                            needed.extend_from_slice(&[lane, lane & 31]);
                        }
                        LanePermuteOp::DsSwizzle { offset16 } => {
                            if (offset16 & 0x8000) != 0 {
                                needed.extend_from_slice(&[u32::from(offset16), 1, 3, !3u32]);
                            } else {
                                let and_m = u32::from(offset16 & 0x1F);
                                let or_m = u32::from((offset16 >> 5) & 0x1F);
                                let xor_m = u32::from((offset16 >> 10) & 0x1F);
                                needed.extend_from_slice(&[and_m, or_m, xor_m, 31, !31u32]);
                            }
                        }
                        LanePermuteOp::DsBpermute => {
                            needed.push(2);
                        }
                        LanePermuteOp::DsPermute if !uses_wave_lds => {
                            needed.extend(0..=32);
                        }
                        LanePermuteOp::PermLane16 { .. } | LanePermuteOp::PermLaneX16 { .. } => {
                            needed.extend_from_slice(&[2, 7, 15, 16, !15u32]);
                        }
                        _ => {}
                    }
                    for k in needed {
                        const_u32.entry(k).or_insert_with(|| {
                            let id = w.id();
                            w.inst(OP_CONSTANT, &[t_u32, id, k]);
                            id
                        });
                    }
                }
                SsaOp::ImageGather { slot, comp, .. } => {
                    for k in [*slot & !SHARED_SLOT, *comp] {
                        const_u32.entry(k).or_insert_with(|| {
                            let id = w.id();
                            w.inst(OP_CONSTANT, &[t_u32, id, k]);
                            id
                        });
                    }
                }
                _ => {}
            }
        }
    }
    // `ConstOffset` vectors (signed int2 / int3) for constant texel offsets.
    let mut const_offsets: HashMap<(usize, [i8; 3]), u32> = HashMap::default();
    {
        let mut t_ivec: [Option<u32>; 2] = [None, None];
        let mut const_i32: HashMap<i8, u32> = HashMap::default();
        for inst in module.blocks.iter().flat_map(|b| &b.insts) {
            if inst.dead {
                continue;
            }
            let (dim, ext) = match &inst.op {
                SsaOp::ImageSample { dim, ext, .. }
                | SsaOp::ImageSampleDref { dim, ext, .. }
                | SsaOp::ImageGather { dim, ext, .. } => (*dim, ext),
                _ => continue,
            };
            let Some(o) = ext.const_offset else {
                continue;
            };
            let n = const_offset_components(dim);
            if const_offsets.contains_key(&(n, o)) {
                continue;
            }
            let t_vec = *t_ivec[n - 2].get_or_insert_with(|| {
                let id = w.id();
                w.inst(OP_TYPE_VECTOR, &[id, t_i32, n as u32]);
                id
            });
            let comps: Vec<u32> = o[..n]
                .iter()
                .map(|&c| {
                    *const_i32.entry(c).or_insert_with(|| {
                        let id = w.id();
                        w.inst(OP_CONSTANT, &[t_i32, id, i32::from(c) as u32]);
                        id
                    })
                })
                .collect();
            let id = w.id();
            let mut ops = vec![t_vec, id];
            ops.extend(comps);
            w.inst(OP_CONSTANT_COMPOSITE, &ops);
            const_offsets.insert((n, o), id);
        }
    }
    for (table, _, t_ptr, value) in &code_tables {
        let mut word = |w: &mut Writer, v: u32| {
            *const_u32.entry(v).or_insert_with(|| {
                let id = w.id();
                w.inst(OP_CONSTANT, &[t_u32, id, v]);
                id
            })
        };
        let len = word(&mut w, table.len() as u32);
        let words: Vec<u32> = table.iter().map(|&v| word(&mut w, v)).collect();
        let t_arr = w.id();
        w.inst(OP_TYPE_ARRAY, &[t_arr, t_u32, len]);
        w.inst(OP_TYPE_POINTER, &[*t_ptr, SC_FUNCTION, t_arr]);
        let mut ops = vec![t_arr, *value];
        ops.extend(words);
        w.inst(OP_CONSTANT_COMPOSITE, &ops);
    }
    // Constants the image coordinate builders use (cube face decoding).
    for val in [4u32, 6, 7, 8, 16] {
        const_u32.entry(val).or_insert_with(|| {
            let id = w.id();
            w.inst(OP_CONSTANT, &[t_u32, id, val]);
            id
        });
    }
    for val in [1.5f32, 2.0, -1.0] {
        const_f32.entry(val.to_bits()).or_insert_with(|| {
            let id = w.id();
            w.inst(OP_CONSTANT, &[t_f32, id, val.to_bits()]);
            id
        });
    }
    if let Some((_, block, ptr_block, ptr_u32)) = dyn_ubo {
        w.inst(OP_TYPE_STRUCT, &[block, t_u32, t_u32, t_u32, t_u32]);
        w.inst(OP_TYPE_POINTER, &[ptr_block, SC_UNIFORM, block]);
        w.inst(OP_TYPE_POINTER, &[ptr_u32, SC_UNIFORM, t_u32]);
    }
    if let Some((lo, hi, _)) = bma_ids {
        w.inst(OP_SPEC_CONSTANT, &[t_u32, lo, 0]);
        w.inst(OP_SPEC_CONSTANT, &[t_u32, hi, 0]);
        use crate::bma::{TABLE_HEADER_BYTES, hdr};
        for off in [
            hdr::MAP_BUILD,
            hdr::TILES_X,
            hdr::TILES_Y,
            hdr::TILE_SHIFT,
            hdr::RAYS,
            hdr::DEPTH,
            hdr::FLAGS,
            hdr::ROOT_LO,
            hdr::ROOT_HI,
            hdr::SAMPLE_BUILD,
            hdr::PATHS_OFFSET,
            hdr::SINK,
            TABLE_HEADER_BYTES,
            crate::bma::BUILD_ID_BEFORE_ROOT,
            crate::bma::SIZE_BEFORE_ROOT,
            crate::bvh::Box32Meta::DEPTH_OFFSET as u64,
        ] {
            const_u64.entry(off).or_insert_with(|| {
                let id = w.id();
                w.inst(OP_CONSTANT, &[t_u64, id, off as u32, (off >> 32) as u32]);
                id
            });
        }
        for val in [
            1u32,
            2,
            4,
            0xffff,
            crate::bma::FLAG_ENABLED,
            crate::bma::FLAG_PRIMARY,
        ] {
            const_u32.entry(val).or_insert_with(|| {
                let id = w.id();
                w.inst(OP_CONSTANT, &[t_u32, id, val]);
                id
            });
        }
    }
    if let Some((slo, shi)) = scratch_spec_ids {
        w.inst(OP_SPEC_CONSTANT, &[t_u32, slo, 0]);
        w.inst(OP_SPEC_CONSTANT, &[t_u32, shi, 0]);
        if let crate::spill::SpillBacking::BdaScratch { bytes_per_lane } = module.spill_backing {
            let bpl = u64::from(bytes_per_lane);
            const_u64.entry(bpl).or_insert_with(|| {
                let id = w.id();
                w.inst(OP_CONSTANT, &[t_u64, id, bpl as u32, (bpl >> 32) as u32]);
                id
            });
        }
        for inst in live() {
            if let SsaOp::SpillLoad { slot } | SsaOp::SpillStore { slot, .. } = inst.op {
                let off = u64::from(slot) * 4;
                const_u64.entry(off).or_insert_with(|| {
                    let id = w.id();
                    w.inst(OP_CONSTANT, &[t_u64, id, off as u32, (off >> 32) as u32]);
                    id
                });
            }
        }
    }
    if needs_bvh_offsets {
        for off in (16u64..112).step_by(4) {
            const_u64.entry(off).or_insert_with(|| {
                let id = w.id();
                w.inst(OP_CONSTANT, &[t_u64, id, off as u32, 0]);
                id
            });
        }
    }
    if let Some((plo, phi)) = bvh_page_dir_spec {
        w.inst(OP_SPEC_CONSTANT, &[t_u32, plo, 0]);
        w.inst(OP_SPEC_CONSTANT, &[t_u32, phi, 0]);
        for off in [
            0u64,
            2u64,
            crate::bvh::BVH_PAGE_SHIFT,
            crate::bvh::BVH_BOX32_TAIL_OFFSET,
        ] {
            const_u64.entry(off).or_insert_with(|| {
                let id = w.id();
                w.inst(OP_CONSTANT, &[t_u64, id, off as u32, (off >> 32) as u32]);
                id
            });
        }
    }

    // Interface variables
    if stage.has_workgroup() {
        w.inst(OP_VARIABLE, &[t_ptr_in_uvec3, global_id_var, SC_INPUT]);
    }
    for (var, _) in compute_id_vars {
        if let Some(var) = var {
            w.inst(OP_VARIABLE, &[t_ptr_in_uvec3, var, SC_INPUT]);
        }
    }
    let prim_types = PrimTypes {
        t_u32,
        t_i32,
        t_f32,
        t_v3f,
        t_v4f,
        t_uv2,
        t_uvec3,
        t_ptr_in_i32,
        t_ptr_in_v4f,
        t_ptr_out_v4f,
    };
    let mesh_param_arr = prim.declare(&mut w, &prim_types, &mut const_u32);
    if uses_frag_coord {
        const_u32.entry(ONE_F32).or_insert_with(|| {
            let id = w.id();
            w.inst(OP_CONSTANT, &[t_u32, id, ONE_F32]);
            id
        });
    }
    if let Some((arr, ptr)) = vertex_types {
        let three = *const_u32.entry(3).or_insert_with(|| {
            let id = w.id();
            w.inst(OP_CONSTANT, &[t_u32, id, 3]);
            id
        });
        for k in 0..3 {
            const_u32.entry(k).or_insert_with(|| {
                let id = w.id();
                w.inst(OP_CONSTANT, &[t_u32, id, k]);
                id
            });
        }
        w.inst(OP_TYPE_ARRAY, &[arr, t_v4f, three]);
        w.inst(OP_TYPE_POINTER, &[ptr, SC_INPUT, arr]);
    }
    for &(loc, _, var) in &attr_vars {
        let ty = match vertex_types {
            Some((_, ptr)) if vertex_locs.contains(&loc) => ptr,
            _ => t_ptr_in_v4f,
        };
        w.inst(OP_VARIABLE, &[ty, var, SC_INPUT]);
    }
    if let Some(v) = bary_var {
        let ptr = w.id();
        w.inst(OP_TYPE_POINTER, &[ptr, SC_INPUT, t_v3f]);
        w.inst(OP_VARIABLE, &[ptr, v, SC_INPUT]);
    }
    for v in vid_var.iter().chain(iid_var.iter()) {
        w.inst(OP_VARIABLE, &[t_ptr_in_i32, *v, SC_INPUT]);
    }
    if let Some(v) = frag_coord_var {
        w.inst(OP_VARIABLE, &[t_ptr_in_v4f, v, SC_INPUT]);
    }
    if let Some(v) = front_facing_var {
        w.inst(OP_VARIABLE, &[t_ptr_in_bool, v, SC_INPUT]);
    }
    if let Some(v) = sample_id_var {
        w.inst(OP_VARIABLE, &[t_ptr_in_i32, v, SC_INPUT]);
    }
    // Integer colour outputs: their vector type and the pointer to it.
    let output_kind = |t: ExportTarget| match t {
        ExportTarget::Mrt(n) if stage == Stage::Pixel => {
            let loc = mrt_locations[usize::from(n.min(7))];
            module.stage_config.ps_output_kinds >> (2 * loc) & 3
        }
        _ => 0,
    };
    let int_outputs = [1u16, 2].map(|kind| {
        out_vars.iter().any(|o| output_kind(o.0) == kind).then(|| {
            let v4 = if kind == 1 { t_uvec4 } else { w.id() };
            if kind == 2 {
                w.inst(OP_TYPE_VECTOR, &[v4, t_i32, 4]);
            }
            let ptr = w.id();
            w.inst(OP_TYPE_POINTER, &[ptr, SC_OUTPUT, v4]);
            (v4, ptr)
        })
    });
    let int_output = |t: ExportTarget| match output_kind(t) {
        k @ (1 | 2) => int_outputs[usize::from(k) - 1],
        _ => None,
    };
    for &(t, var) in &out_vars {
        let ty = match (t, &prim.mesh) {
            (ExportTarget::Position, Some(m)) => m.t_ptr_vtx_arr,
            (_, Some(_)) => mesh_param_arr.expect("mesh shaders declare a parameter array"),
            (ExportTarget::Depth, None) => t_ptr_out_f32,
            (ExportTarget::SampleMask, None) => sample_mask_types.unwrap().2,
            (_, None) => int_output(t).map_or(t_ptr_out_v4f, |o| o.1),
        };
        w.inst(OP_VARIABLE, &[ty, var, SC_OUTPUT]);
    }
    w.inst(
        OP_VARIABLE,
        &[t_ptr_push_struct, push_var, SC_PUSH_CONSTANT],
    );
    if let Some(v) = &windows {
        v.declare(&mut w, t_u32, t_u64);
    }
    if let Some((var, _, ptr_block, _)) = dyn_ubo {
        w.inst(OP_VARIABLE, &[ptr_block, var, SC_UNIFORM]);
    }
    if let Some(v) = local_idx_var {
        w.inst(OP_VARIABLE, &[t_ptr_in_u32, v, SC_INPUT]);
    }
    if let Some(v) = sg_local_id_var {
        w.inst(OP_VARIABLE, &[t_ptr_in_u32, v, SC_INPUT]);
    }
    if let Some(v) = ballot_shared_var {
        w.inst(OP_VARIABLE, &[t_ptr_wg_ballot_arr, v, SC_WORKGROUP]);
    }
    if let (Some(v), Some(t_ptr)) = (wave_lds_var, t_ptr_wg_wave_lds_arr) {
        w.inst(OP_VARIABLE, &[t_ptr, v, SC_WORKGROUP]);
    }
    if let Some(v) = lds_var {
        w.inst(OP_VARIABLE, &[t_ptr_wg_lds_arr, v, SC_WORKGROUP]);
    }
    for i in 0..4 {
        if let Some(v) = tex_vars[i] {
            w.inst(OP_VARIABLE, &[t_ptr_img_arr[i], v, SC_UNIFORM_CONSTANT]);
        }
    }
    for &(v, _, ptr) in shared_vars.iter().flatten() {
        w.inst(OP_VARIABLE, &[ptr, v, SC_UNIFORM_CONSTANT]);
    }
    if let Some(v) = samp_var {
        w.inst(OP_VARIABLE, &[t_ptr_sampler_arr, v, SC_UNIFORM_CONSTANT]);
    }
    for i in 0..4 {
        if let Some(v) = simg_vars[i] {
            w.inst(OP_VARIABLE, &[t_ptr_simg_arr[i], v, SC_UNIFORM_CONSTANT]);
        }
        if let Some(v) = aimg_vars[i] {
            w.inst(OP_VARIABLE, &[t_ptr_aimg_arr[i], v, SC_UNIFORM_CONSTANT]);
        }
        if let Some(v) = &wide_images[i] {
            w.inst(OP_VARIABLE, &[v.ptr_array, v.var, SC_UNIFORM_CONSTANT]);
        }
    }

    let img_ids = ImgIds {
        t_img,
        t_ptr_img,
        t_sampled,
        tex_vars,
        shared_vars: shared_vars.map(|v| v.map(|(v, ..)| v)),
        t_sampler,
        t_ptr_sampler,
        samp_var,
    };
    let ext_ids = ExtIds {
        t_uv2,
        t_uvec3,
        glsl_ext,
        c_bits: [const_u32[&0], const_u32[&8], const_u32[&16]],
        c_six: const_u32[&6],
    };
    let cube_ids = CoordIds {
        t_f32,
        t_u32,
        t_bool,
        t_v2f,
        t_v3f,
        t_v4f,
        glsl_ext,
        c_fzero,
        c_half3: const_f32[&1.5f32.to_bits()],
        c_ftwo: const_f32[&2.0f32.to_bits()],
        c_fone,
        c_fmone: const_f32[&(-1.0f32).to_bits()],
        c_u: [0u32, 1, 2, 3, 4, 5, 7].map(|k| const_u32[&k]),
    };

    let ext = ext_emit::ExtEmit::declare(
        &mut w,
        module,
        ext_emit::SharedTypes {
            bool_: t_bool,
            u32_: t_u32,
            u64_: t_u64,
            f32_: t_f32,
            ptr_wg_u32: t_ptr_wg_u32,
            ptr_bda_u32_block: t_bda_u32_ptr,
            ptr_bda_u32_field: t_bda_u32_field_ptr,
            lds_var,
        },
    );

    let bvh = has_bvh_box.then(|| {
        bvh_emit::BvhEmit::declare(
            &mut w,
            bvh_emit::BvhTypes {
                bool_: t_bool,
                u32_: t_u32,
                u64_: t_u64,
                f32_: t_f32,
                v2f: t_v2f,
                v3f: t_v3f,
                uvec4: t_uvec4,
                ptr_block: t_bda_uvec4_ptr,
                ptr_field: t_bda_uvec4_field_ptr,
                glsl: glsl_ext,
            },
        )
    });

    let mut lds_base = None;
    // Function body with multi-block labels
    w.inst(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
    let block_labels: Vec<u32> = (0..module.blocks.len()).map(|_| w.id()).collect();
    let mut exit_labels: Vec<u32> = block_labels.clone();
    let mut val_map: HashMap<ValueId, u32> = HashMap::default();
    let float_facts = FloatFacts::of(module);
    // Factors of legacy multiplies tested for zero in the current block.
    let mut zero_tests: HashMap<ValueId, u32> = HashMap::default();
    // Phi operands defined later (loop back edges): `(word index, value)`.
    let mut phi_patches: Vec<(usize, ValueId)> = Vec::new();
    // Phi predecessor labels patched after inline splits (`DemoteIfNot`, etc.).
    let mut phi_label_patches: Vec<(usize, usize)> = Vec::new();
    // NonUniform SPIR-V result IDs propagated through descriptor array indexing chains.
    let mut non_uniform_spv_ids: std::collections::BTreeSet<u32> =
        std::collections::BTreeSet::new();

    let c_loop_limit = const_u32[&loop_watchdog(stage)];
    // `cond && ++iterations < loop_watchdog(stage)` (only when guarded).
    let guard_loop_cond = |w: &mut Writer, cond: u32, count_when: Option<u32>| -> u32 {
        let (Some(var), true) = (loop_guard_var, loop_guard) else {
            return cond;
        };
        let n = w.id();
        w.inst(OP_LOAD, &[t_u32, n, var]);
        let n1 = w.id();
        let step = match count_when {
            Some(flag) => {
                let s = w.id();
                w.inst(OP_SELECT, &[t_u32, s, flag, c_one, c_zero]);
                s
            }
            None => c_one,
        };
        w.inst(OP_I_ADD, &[t_u32, n1, n, step]);
        w.inst(OP_STORE, &[var, n1]);
        let ok = w.id();
        w.inst(OP_U_LESS_THAN, &[t_bool, ok, n1, c_loop_limit]);
        let out = w.id();
        w.inst(OP_LOGICAL_AND, &[t_bool, out, cond, ok]);
        out
    };
    for bi in block_order(module) {
        let block = &module.blocks[bi];
        w.inst(OP_LABEL, &[block_labels[bi]]);
        zero_tests.clear();
        let mut block_sampler_cache = crate::compiler_fixes::SamplerHandleCache::default();

        // SPIR-V requires Function-storage-class OpVariable declarations at the very
        // start of the entry block (before any other instructions).
        if bi == 0 {
            if let (Some(sv), Some(t_ptr_arr)) = (spill_var, t_ptr_func_spill_arr) {
                w.inst(OP_VARIABLE, &[t_ptr_arr, sv, SC_FUNCTION]);
            }
            if let (Some((_, _, counter)), Some(t_ptr)) = (bma_ids, t_ptr_func_u32) {
                w.inst(OP_VARIABLE, &[t_ptr, counter, SC_FUNCTION, c_zero]);
            }
            if let (Some(pa), Some(t_ptr)) = (partial_active_var, t_ptr_func_bool) {
                w.inst(OP_VARIABLE, &[t_ptr, pa, SC_FUNCTION]);
            }
            if let (Some(var), Some(t_ptr)) = (loop_guard_var, t_ptr_func_u32) {
                w.inst(OP_VARIABLE, &[t_ptr, var, SC_FUNCTION, c_zero]);
            }
            for &(_, var, t_ptr, value) in &code_tables {
                w.inst(OP_VARIABLE, &[t_ptr, var, SC_FUNCTION, value]);
            }
            for &(ty, var) in &local_var_ids {
                let ptr_ty = match ty {
                    Ty::Bool => t_ptr_func_bool.expect("t_ptr_func_bool"),
                    Ty::U32 => t_ptr_func_u32.expect("t_ptr_func_u32"),
                    other => panic!("unsupported local_vars type: {other:?}"),
                };
                w.inst(OP_VARIABLE, &[ptr_ty, var, SC_FUNCTION]);
            }
            prim.prologue(&mut w, &prim_types, c_zero);
            if let (Some((half, five)), Some(lvar)) = (c_pair_lds_half, local_idx_var) {
                let li = w.id();
                w.inst(OP_LOAD, &[t_u32, li, lvar]);
                let group = w.id();
                w.inst(OP_SHIFT_RIGHT_LOGICAL, &[t_u32, group, li, five]);
                let base = w.id();
                w.inst(OP_I_MUL, &[t_u32, base, group, half]);
                lds_base = Some(base);
            }
            if let Some(t_ptr_dt) = t_ptr_push_uvec3 {
                let gid = w.id();
                w.inst(OP_LOAD, &[t_uvec3, gid, global_id_var]);
                let dt_ptr = w.id();
                w.inst(OP_ACCESS_CHAIN, &[t_ptr_dt, dt_ptr, push_var, c_one]);
                let dt = w.id();
                w.inst(OP_LOAD, &[t_uvec3, dt, dt_ptr]);
                let gx = w.id();
                let gy = w.id();
                let gz = w.id();
                w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, gx, gid, 0]);
                w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, gy, gid, 1]);
                w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, gz, gid, 2]);
                let dx = w.id();
                let dy = w.id();
                let dz = w.id();
                w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, dx, dt, 0]);
                w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, dy, dt, 1]);
                w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, dz, dt, 2]);
                let lx = w.id();
                let ly = w.id();
                let lz = w.id();
                w.inst(OP_U_LESS_THAN, &[t_bool, lx, gx, dx]);
                w.inst(OP_U_LESS_THAN, &[t_bool, ly, gy, dy]);
                w.inst(OP_U_LESS_THAN, &[t_bool, lz, gz, dz]);
                let lxy = w.id();
                let in_bounds = w.id();
                w.inst(OP_LOGICAL_AND, &[t_bool, lxy, lx, ly]);
                w.inst(OP_LOGICAL_AND, &[t_bool, in_bounds, lxy, lz]);
                if let Some(pa) = partial_active_var {
                    w.inst(OP_STORE, &[pa, in_bounds]);
                } else {
                    let ret_lbl = w.id();
                    let cont_lbl = w.id();
                    w.inst(OP_SELECTION_MERGE, &[cont_lbl, 0]);
                    w.inst(OP_BRANCH_CONDITIONAL, &[in_bounds, cont_lbl, ret_lbl]);
                    w.inst(OP_LABEL, &[ret_lbl]);
                    w.inst(OP_RETURN, &[]);
                    w.inst(OP_LABEL, &[cont_lbl]);
                }
            }
        }

        // SPIR-V requires all OpPhi instructions at the very start of the block.
        for inst in &block.insts {
            if inst.dead {
                continue;
            }
            if let SsaOp::Phi { incoming } = &inst.op {
                let res_ty = match inst.ty {
                    Ty::Bool => t_bool,
                    Ty::U32 => t_u32,
                    Ty::F32 => t_f32,
                    Ty::U64 => t_u64,
                    Ty::U32x4 => t_uvec4,
                };
                let res = w.id();
                let mut ops = vec![res_ty, res];
                let first_word = w.body.len() + 1;
                for &(pred_blk, val_id) in incoming {
                    match val_map.get(&val_id) {
                        Some(&id) => ops.push(id),
                        None => {
                            phi_patches.push((first_word + ops.len(), val_id));
                            ops.push(0);
                        }
                    }
                    phi_label_patches.push((first_word + ops.len(), pred_blk));
                    ops.push(exit_labels[pred_blk]);
                }
                w.inst(OP_PHI, &ops);
                val_map.insert(inst.id, res);
            }
        }

        for inst in &block.insts {
            if inst.dead || matches!(inst.op, SsaOp::Phi { .. }) {
                continue;
            }
            match &inst.op {
                SsaOp::Phi { .. } => unreachable!(),
                SsaOp::ConstU32(v) => {
                    val_map.insert(inst.id, const_u32[v]);
                }
                SsaOp::ConstF32(bits) => {
                    val_map.insert(inst.id, const_f32[bits]);
                }
                SsaOp::ConstBool(b) => {
                    val_map.insert(inst.id, if *b { c_true } else { c_false });
                }
                SsaOp::DynTableWord(k) => {
                    let (var, _, _, ptr_u32) = dyn_ubo.expect("declared where used");
                    let ptr = w.id();
                    w.inst(
                        OP_ACCESS_CHAIN,
                        &[ptr_u32, ptr, var, const_u32[&u32::from(*k)]],
                    );
                    let res = w.id();
                    w.inst(OP_LOAD, &[t_u32, res, ptr]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::PushConstSgpr(idx) => {
                    let ptr = w.id();
                    w.inst(
                        OP_ACCESS_CHAIN,
                        &[
                            t_ptr_push_u32,
                            ptr,
                            push_var,
                            c_zero,
                            const_u32[&(*idx as u32)],
                        ],
                    );
                    let res = w.id();
                    w.inst(OP_LOAD, &[t_u32, res, ptr]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::ThreadId(axis) | SsaOp::GroupId(axis) | SsaOp::LocalThreadId(axis) => {
                    let input = match inst.op {
                        SsaOp::GroupId(_) => compute_id_vars[0].0.unwrap(),
                        SsaOp::LocalThreadId(_) => compute_id_vars[1].0.unwrap(),
                        _ => global_id_var,
                    };
                    let ptr = w.id();
                    w.inst(
                        OP_ACCESS_CHAIN,
                        &[t_ptr_in_u32, ptr, input, const_u32[&u32::from(*axis)]],
                    );
                    let raw = w.id();
                    w.inst(OP_LOAD, &[t_u32, raw, ptr]);
                    let paired = pair.as_ref().filter(|p| p.axis == usize::from(*axis));
                    let res = if let Some(p) = paired
                        && !matches!(inst.op, SsaOp::ThreadId(_))
                    {
                        // The host group is `groups` of the program's side by
                        // side; global ids come out right as they are.
                        let n = p.n;
                        let out = w.id();
                        if matches!(inst.op, SsaOp::LocalThreadId(_)) {
                            w.inst(OP_U_MOD, &[t_u32, out, raw, n]);
                        } else {
                            let lid_ptr = w.id();
                            w.inst(
                                OP_ACCESS_CHAIN,
                                &[
                                    t_ptr_in_u32,
                                    lid_ptr,
                                    compute_id_vars[1].0.unwrap(),
                                    const_u32[&u32::from(*axis)],
                                ],
                            );
                            let lid = w.id();
                            w.inst(OP_LOAD, &[t_u32, lid, lid_ptr]);
                            let second = w.id();
                            w.inst(OP_U_DIV, &[t_u32, second, lid, n]);
                            let first = w.id();
                            w.inst(OP_I_MUL, &[t_u32, first, raw, p.groups]);
                            w.inst(OP_I_ADD, &[t_u32, out, first, second]);
                        }
                        out
                    } else if group_pack > 1 && *axis == 0 {
                        match inst.op {
                            SsaOp::LocalThreadId(0) => {
                                let masked = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, masked, raw, const_u32[&31]]);
                                masked
                            }
                            SsaOp::GroupId(0) => {
                                let lid_ptr = w.id();
                                w.inst(
                                    OP_ACCESS_CHAIN,
                                    &[t_ptr_in_u32, lid_ptr, compute_id_vars[1].0.unwrap(), c_zero],
                                );
                                let lid_x = w.id();
                                w.inst(OP_LOAD, &[t_u32, lid_x, lid_ptr]);
                                let sub_group = w.id();
                                w.inst(
                                    OP_SHIFT_RIGHT_LOGICAL,
                                    &[t_u32, sub_group, lid_x, const_u32[&5]],
                                );
                                let base = w.id();
                                w.inst(OP_I_MUL, &[t_u32, base, raw, const_u32[&group_pack]]);
                                let packed_gid = w.id();
                                w.inst(OP_I_ADD, &[t_u32, packed_gid, base, sub_group]);
                                packed_gid
                            }
                            _ => raw,
                        }
                    } else {
                        raw
                    };
                    val_map.insert(inst.id, res);
                }
                SsaOp::LocalThreadIndex => {
                    let raw = w.id();
                    w.inst(OP_LOAD, &[t_u32, raw, local_idx_var.unwrap()]);
                    let res = if group_pack > 1 || pair.is_some() {
                        let masked = w.id();
                        w.inst(OP_BITWISE_AND, &[t_u32, masked, raw, const_u32[&31]]);
                        masked
                    } else {
                        raw
                    };
                    val_map.insert(inst.id, res);
                }
                SsaOp::BitcastU32ToF32(a) => {
                    let res = w.id();
                    w.inst(OP_BITCAST, &[t_f32, res, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::BitcastF32ToU32(a) => {
                    let res = w.id();
                    w.inst(OP_BITCAST, &[t_u32, res, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::PackU64 { lo, hi } => {
                    let lo64 = w.id();
                    w.inst(OP_U_CONVERT, &[t_u64, lo64, val_map[lo]]);
                    // An offset: nothing above the low word.
                    if val_map[hi] == c_zero {
                        val_map.insert(inst.id, lo64);
                        continue;
                    }
                    let hi64 = w.id();
                    w.inst(OP_U_CONVERT, &[t_u64, hi64, val_map[hi]]);
                    let hi_sh = w.id();
                    w.inst(OP_SHIFT_LEFT_LOGICAL, &[t_u64, hi_sh, hi64, c_32_u64]);
                    let res = w.id();
                    w.inst(OP_BITWISE_OR, &[t_u64, res, lo64, hi_sh]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::UnpackLoU64(a) => {
                    let res = w.id();
                    w.inst(OP_U_CONVERT, &[t_u32, res, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::UnpackHiU64(a) => {
                    let shifted = w.id();
                    w.inst(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[t_u64, shifted, val_map[a], c_32_u64],
                    );
                    let res = w.id();
                    w.inst(OP_U_CONVERT, &[t_u32, res, shifted]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::AddU32(a, b) => {
                    let res = w.id();
                    w.inst(OP_I_ADD, &[t_u32, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::SubU32(a, b) => {
                    let res = w.id();
                    w.inst(OP_I_SUB, &[t_u32, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::MulU32(a, b) => {
                    let res = w.id();
                    w.inst(OP_I_MUL, &[t_u32, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::AddU64(a, b) => {
                    let res = w.id();
                    w.inst(OP_I_ADD, &[t_u64, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::AndU32(a, b) => {
                    let res = w.id();
                    w.inst(OP_BITWISE_AND, &[t_u32, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::OrU32(a, b) => {
                    let res = w.id();
                    w.inst(OP_BITWISE_OR, &[t_u32, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::XorU32(a, b) => {
                    let res = w.id();
                    w.inst(OP_BITWISE_XOR, &[t_u32, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::ShlU32(a, b) => {
                    let res = w.id();
                    w.inst(OP_SHIFT_LEFT_LOGICAL, &[t_u32, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::LshrU32(a, b) => {
                    let res = w.id();
                    w.inst(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[t_u32, res, val_map[a], val_map[b]],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::AshrI32(a, b) => {
                    let res = w.id();
                    w.inst(
                        OP_SHIFT_RIGHT_ARITHMETIC,
                        &[t_u32, res, val_map[a], val_map[b]],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::BfeU32 { src, offset, width } => {
                    let res = w.id();
                    w.inst(
                        OP_BIT_FIELD_U_EXTRACT,
                        &[t_u32, res, val_map[src], val_map[offset], val_map[width]],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::AddF32(a, b) => {
                    let res = w.id();
                    w.inst(OP_F_ADD, &[t_f32, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::SubF32(a, b) => {
                    let res = w.id();
                    w.inst(OP_F_SUB, &[t_f32, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::MulF32(a, b) => {
                    let res = w.id();
                    w.inst(OP_F_MUL, &[t_f32, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::MulLegacyF32(a, b) => {
                    let tests = legacy_mul_tests(&float_facts, *a, *b);
                    let prod = w.id();
                    w.inst(OP_F_MUL, &[t_f32, prod, val_map[a], val_map[b]]);
                    let mut any_z = None;
                    for f in [(tests.0, a), (tests.1, b)]
                        .into_iter()
                        .filter_map(|(asked, f)| asked.then_some(*f))
                    {
                        let z = *zero_tests.entry(f).or_insert_with(|| {
                            let z = w.id();
                            // As a float, by the module's own rule for subnormals:
                            // flushed, one is zero here as it is in the product; kept,
                            // neither.
                            w.inst(OP_F_ORD_EQUAL, &[t_bool, z, val_map[&f], c_fzero]);
                            z
                        });
                        any_z = Some(any_z.map_or(z, |other| {
                            let both = w.id();
                            w.inst(OP_LOGICAL_OR, &[t_bool, both, other, z]);
                            both
                        }));
                    }
                    let res = any_z.map_or(prod, |z| {
                        let res = w.id();
                        w.inst(OP_SELECT, &[t_f32, res, z, c_fzero, prod]);
                        res
                    });
                    val_map.insert(inst.id, res);
                }
                SsaOp::MinF32(a, b) => {
                    let op_id = if module.stage_config.nvidia_exact_float.is_some() {
                        GLSL_NMIN
                    } else {
                        GLSL_FMIN
                    };
                    let res = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[t_f32, res, glsl_ext, op_id, val_map[a], val_map[b]],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::MaxF32(a, b) => {
                    let op_id = if module.stage_config.nvidia_exact_float.is_some() {
                        GLSL_NMAX
                    } else {
                        GLSL_FMAX
                    };
                    let res = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[t_f32, res, glsl_ext, op_id, val_map[a], val_map[b]],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::FmaF32(a, b, c) => {
                    let res = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[
                            t_f32, res, glsl_ext, GLSL_FMA, val_map[a], val_map[b], val_map[c],
                        ],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::Log2F32(a) => {
                    let res = w.id();
                    w.inst(OP_EXT_INST, &[t_f32, res, glsl_ext, GLSL_LOG2, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::Exp2F32(a) => {
                    let res = w.id();
                    w.inst(OP_EXT_INST, &[t_f32, res, glsl_ext, GLSL_EXP2, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::RcpF32(a) => {
                    let res = w.id();
                    w.inst(OP_F_DIV, &[t_f32, res, c_fone, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::RsqF32(a) => {
                    let res = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[t_f32, res, glsl_ext, GLSL_INV_SQRT, val_map[a]],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::SqrtF32(a) => {
                    let res = w.id();
                    w.inst(OP_EXT_INST, &[t_f32, res, glsl_ext, GLSL_SQRT, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::FloorF32(a) => {
                    let res = w.id();
                    w.inst(OP_EXT_INST, &[t_f32, res, glsl_ext, GLSL_FLOOR, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::FractF32(a) => {
                    let res = w.id();
                    w.inst(OP_EXT_INST, &[t_f32, res, glsl_ext, GLSL_FRACT, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::CvtF32U32(a) => {
                    let res = w.id();
                    w.inst(OP_CONVERT_U_TO_F, &[t_f32, res, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::CvtU32F32(a) => {
                    // Saturate to [0, u32::MAX] and map NaN -> 0 before OpConvertFToU.
                    let x = val_map[a];
                    let hi_clamped = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[t_f32, hi_clamped, glsl_ext, GLSL_FMIN, x, c_fu32_max],
                    );
                    let clamped = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[t_f32, clamped, glsl_ext, GLSL_FMAX, hi_clamped, c_fzero],
                    );
                    let conv = w.id();
                    w.inst(OP_CONVERT_F_TO_U, &[t_u32, conv, clamped]);
                    let is_nan = w.id();
                    w.inst(OP_IS_NAN, &[t_bool, is_nan, x]);
                    let is_neg = w.id();
                    w.inst(OP_F_ORD_LESS_THAN, &[t_bool, is_neg, x, c_fzero]);
                    let is_hi = w.id();
                    w.inst(OP_F_ORD_GREATER_THAN_EQUAL, &[t_bool, is_hi, x, c_fu32_hi]);
                    let r0 = w.id();
                    w.inst(OP_SELECT, &[t_u32, r0, is_hi, c_invalid_node, conv]);
                    let zero_out = w.id();
                    w.inst(OP_LOGICAL_OR, &[t_bool, zero_out, is_nan, is_neg]);
                    let res = w.id();
                    w.inst(OP_SELECT, &[t_u32, res, zero_out, c_zero, r0]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::CvtF32I32(a) => {
                    let res = w.id();
                    w.inst(OP_CONVERT_S_TO_F, &[t_f32, res, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::CvtI32F32(a) => {
                    // Saturate to [i32::MIN, i32::MAX] and map NaN -> 0 before OpConvertFToS.
                    let x = val_map[a];
                    let hi_clamped = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[t_f32, hi_clamped, glsl_ext, GLSL_FMIN, x, c_fi32_max],
                    );
                    let clamped = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[t_f32, clamped, glsl_ext, GLSL_FMAX, hi_clamped, c_fi32_min],
                    );
                    let conv = w.id();
                    w.inst(OP_CONVERT_F_TO_S, &[t_u32, conv, clamped]);
                    let is_nan = w.id();
                    w.inst(OP_IS_NAN, &[t_bool, is_nan, x]);
                    let is_hi = w.id();
                    w.inst(OP_F_ORD_GREATER_THAN_EQUAL, &[t_bool, is_hi, x, c_fi32_hi]);
                    let is_lo = w.id();
                    w.inst(OP_F_ORD_LESS_THAN_EQUAL, &[t_bool, is_lo, x, c_fi32_min]);
                    let r0 = w.id();
                    w.inst(OP_SELECT, &[t_u32, r0, is_hi, c_i32_max, conv]);
                    let r1 = w.id();
                    w.inst(OP_SELECT, &[t_u32, r1, is_lo, c_i32_min, r0]);
                    let res = w.id();
                    w.inst(OP_SELECT, &[t_u32, res, is_nan, c_zero, r1]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::Cmp { op, ty, a, b } => {
                    let spv_op = match (ty, op) {
                        (CmpType::F32, CmpOp::Eq) => OP_F_ORD_EQUAL,
                        (CmpType::F32, CmpOp::Ne) => OP_F_ORD_NOT_EQUAL,
                        (CmpType::F32, CmpOp::Lt) => OP_F_ORD_LESS_THAN,
                        (CmpType::F32, CmpOp::Le) => OP_F_ORD_LESS_THAN_EQUAL,
                        (CmpType::F32, CmpOp::Gt) => OP_F_ORD_GREATER_THAN,
                        (CmpType::F32, CmpOp::Ge) => OP_F_ORD_GREATER_THAN_EQUAL,
                        (CmpType::U32, CmpOp::Eq) | (CmpType::I32, CmpOp::Eq) => OP_I_EQUAL,
                        (CmpType::U32, CmpOp::Ne) | (CmpType::I32, CmpOp::Ne) => OP_I_NOT_EQUAL,
                        (CmpType::U32, CmpOp::Lt) => OP_U_LESS_THAN,
                        (CmpType::U32, CmpOp::Le) => OP_U_LESS_THAN_EQUAL,
                        (CmpType::U32, CmpOp::Gt) => OP_U_GREATER_THAN,
                        (CmpType::U32, CmpOp::Ge) => OP_U_GREATER_THAN_EQUAL,
                        (CmpType::I32, CmpOp::Lt) => OP_S_LESS_THAN,
                        (CmpType::I32, CmpOp::Le) => OP_S_LESS_THAN_EQUAL,
                        (CmpType::I32, CmpOp::Gt) => OP_S_GREATER_THAN,
                        (CmpType::I32, CmpOp::Ge) => OP_S_GREATER_THAN_EQUAL,
                        (CmpType::F32, CmpOp::Nge) => OP_F_UNORD_LESS_THAN,
                        (CmpType::F32, CmpOp::Nlg) => OP_F_UNORD_EQUAL,
                        (CmpType::F32, CmpOp::Ngt) => OP_F_UNORD_LESS_THAN_EQUAL,
                        (CmpType::F32, CmpOp::Nle) => OP_F_UNORD_GREATER_THAN,
                        (CmpType::F32, CmpOp::Neq) => OP_F_UNORD_NOT_EQUAL,
                        (CmpType::F32, CmpOp::Nlt) => OP_F_UNORD_GREATER_THAN_EQUAL,
                        // `ssa.rs` lowers F/T/O/U/Class and the 16/64-bit
                        // types into the predicates above.
                        (ty, op) => unreachable!("Cmp {op:?} on {ty:?} reaches SPIR-V"),
                    };
                    let res = w.id();
                    w.inst(spv_op, &[t_bool, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::LogicalAnd(a, b) => {
                    let res = w.id();
                    w.inst(OP_LOGICAL_AND, &[t_bool, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::LogicalOr(a, b) => {
                    let res = w.id();
                    w.inst(OP_LOGICAL_OR, &[t_bool, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::LogicalXor(a, b) => {
                    let res = w.id();
                    w.inst(OP_LOGICAL_NOT_EQUAL, &[t_bool, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::LogicalNot(a) => {
                    let res = w.id();
                    w.inst(OP_LOGICAL_NOT, &[t_bool, res, val_map[a]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::SelectU32 { cond, t, f } => {
                    let res = w.id();
                    w.inst(
                        OP_SELECT,
                        &[t_u32, res, val_map[cond], val_map[t], val_map[f]],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::WaveReadFirstLane(a) => {
                    let res = w.id();
                    if wave32_halves {
                        let lid = w.id();
                        w.inst(
                            OP_LOAD,
                            &[t_u32, lid, sg_local_id_var.expect("sg_local_id_var")],
                        );
                        let half = w.id();
                        w.inst(OP_BITWISE_AND, &[t_u32, half, lid, const_u32[&32]]);
                        let odd = w.id();
                        w.inst(OP_I_NOT_EQUAL, &[t_bool, odd, half, c_zero]);
                        let ballot = w.id();
                        w.inst(
                            OP_GROUP_NON_UNIFORM_BALLOT,
                            &[t_uvec4, ballot, c_scope_subgroup, c_true],
                        );
                        let (lo, hi) = (w.id(), w.id());
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, lo, ballot, 0]);
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, hi, ballot, 1]);
                        let own = w.id();
                        w.inst(OP_SELECT, &[t_u32, own, odd, hi, lo]);
                        let first = w.id();
                        w.inst(OP_EXT_INST, &[t_u32, first, glsl_ext, GLSL_FIND_ILSB, own]);
                        let src = w.id();
                        w.inst(OP_BITWISE_OR, &[t_u32, src, half, first]);
                        w.inst(
                            OP_GROUP_NON_UNIFORM_SHUFFLE,
                            &[t_u32, res, c_scope_subgroup, val_map[a], src],
                        );
                    } else {
                        w.inst(
                            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                            &[t_u32, res, c_scope_subgroup, val_map[a]],
                        );
                    }
                    val_map.insert(inst.id, res);
                }
                SsaOp::WaveBallot64Paired(lo_pred, hi_pred) => {
                    // PairedLane2x register-only 64-lane ballot: bank 0 (lanes 0..31)
                    // and bank 1 (lanes 32..63) each execute a host 32-lane ballot
                    // with zero LDS and zero workgroup barriers.
                    let ballot_lo = w.id();
                    w.inst(
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[t_uvec4, ballot_lo, c_scope_subgroup, val_map[lo_pred]],
                    );
                    let ballot_hi = w.id();
                    w.inst(
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[t_uvec4, ballot_hi, c_scope_subgroup, val_map[hi_pred]],
                    );
                    let lo = w.id();
                    let hi = w.id();
                    w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, lo, ballot_lo, 0]);
                    w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, hi, ballot_hi, 0]);
                    let lo64 = w.id();
                    let hi64 = w.id();
                    w.inst(OP_U_CONVERT, &[t_u64, lo64, lo]);
                    w.inst(OP_U_CONVERT, &[t_u64, hi64, hi]);
                    let hi_shifted = w.id();
                    w.inst(OP_SHIFT_LEFT_LOGICAL, &[t_u64, hi_shifted, hi64, c_32_u64]);
                    let full_mask = w.id();
                    w.inst(OP_BITWISE_OR, &[t_u64, full_mask, lo64, hi_shifted]);
                    val_map.insert(inst.id, full_mask);
                }
                SsaOp::WaveBallot64(pred) => {
                    let (lo, hi) = if let Some(shared) = ballot_shared_var {
                        // LocalInvocationIndex follows the guest's flattened
                        // workgroup order even if the host's subgroup ordering
                        // differs. Allocate a complete pair for every 64 lanes,
                        // including the final partial wave.
                        let tid = w.id();
                        w.inst(OP_LOAD, &[t_u32, tid, local_idx_var.unwrap()]);
                        let lane_bit = w.id();
                        w.inst(OP_BITWISE_AND, &[t_u32, lane_bit, tid, const_u32[&31]]);
                        let word = w.id();
                        w.inst(OP_SHIFT_RIGHT_LOGICAL, &[t_u32, word, tid, const_u32[&5]]);
                        let low_word = w.id();
                        let high_word = w.id();
                        let high_bit = w.id();
                        w.inst(OP_BITWISE_AND, &[t_u32, high_bit, word, c_one]);
                        w.inst(OP_I_SUB, &[t_u32, low_word, word, high_bit]);
                        w.inst(OP_I_ADD, &[t_u32, high_word, low_word, c_one]);

                        let p_lo = w.id();
                        let p_hi = w.id();
                        let p_word = w.id();
                        for (ptr, index) in [(p_lo, low_word), (p_hi, high_word), (p_word, word)] {
                            w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, ptr, shared, index]);
                        }
                        // Every lane clears both halves before any lane
                        // contributes, so an absent upper half is defined.
                        for ptr in [p_lo, p_hi] {
                            let discarded = w.id();
                            w.inst(
                                OP_ATOMIC_EXCHANGE,
                                &[t_u32, discarded, ptr, c_scope_wg, c_zero, c_zero],
                            );
                        }
                        w.inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
                        let bit = w.id();
                        w.inst(OP_SHIFT_LEFT_LOGICAL, &[t_u32, bit, c_one, lane_bit]);
                        let contribution = w.id();
                        w.inst(
                            OP_SELECT,
                            &[t_u32, contribution, val_map[pred], bit, c_zero],
                        );
                        let discarded = w.id();
                        w.inst(
                            OP_ATOMIC_OR,
                            &[t_u32, discarded, p_word, c_scope_wg, c_zero, contribution],
                        );
                        w.inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
                        let lo = w.id();
                        let hi = w.id();
                        w.inst(OP_LOAD, &[t_u32, lo, p_lo]);
                        w.inst(OP_LOAD, &[t_u32, hi, p_hi]);
                        w.inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
                        if wave32_halves {
                            // A console wave32 ballot is the lane's own word.
                            let odd = w.id();
                            w.inst(OP_I_NOT_EQUAL, &[t_bool, odd, high_bit, c_zero]);
                            let own = w.id();
                            w.inst(OP_SELECT, &[t_u32, own, odd, hi, lo]);
                            (own, c_zero)
                        } else {
                            (lo, hi)
                        }
                    } else {
                        // Hardware subgroup semantics are required for an
                        // unproven workgroup path. This emits no unsafe barrier
                        // in divergent control flow or a graphics shader.
                        let ballot = w.id();
                        w.inst(
                            OP_GROUP_NON_UNIFORM_BALLOT,
                            &[t_uvec4, ballot, c_scope_subgroup, val_map[pred]],
                        );
                        let lo = w.id();
                        let hi = w.id();
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, lo, ballot, 0]);
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, hi, ballot, 1]);
                        if let (true, Some(lid_var)) = (wave32_halves, sg_local_id_var) {
                            let lid = w.id();
                            w.inst(OP_LOAD, &[t_u32, lid, lid_var]);
                            let half = w.id();
                            w.inst(OP_BITWISE_AND, &[t_u32, half, lid, const_u32[&32]]);
                            let odd = w.id();
                            w.inst(OP_I_NOT_EQUAL, &[t_bool, odd, half, c_zero]);
                            let own = w.id();
                            w.inst(OP_SELECT, &[t_u32, own, odd, hi, lo]);
                            (own, c_zero)
                        } else {
                            (lo, hi)
                        }
                    };
                    let lo64 = w.id();
                    let hi64 = w.id();
                    w.inst(OP_U_CONVERT, &[t_u64, lo64, lo]);
                    w.inst(OP_U_CONVERT, &[t_u64, hi64, hi]);
                    let hi_shifted = w.id();
                    w.inst(OP_SHIFT_LEFT_LOGICAL, &[t_u64, hi_shifted, hi64, c_32_u64]);
                    let full_mask = w.id();
                    w.inst(OP_BITWISE_OR, &[t_u64, full_mask, lo64, hi_shifted]);
                    val_map.insert(inst.id, full_mask);
                }
                SsaOp::StageInput(input) => {
                    let res = w.id();
                    match *input {
                        StageInput::VertexIndex | StageInput::InstanceIndex => {
                            // Console RDNA2 v0 matches Vulkan BuiltIn VertexIndex (includes
                            // firstVertex/baseVertex, as confirmed by P0_TONEMAP/DRAW_HDR1080
                            // non-indexed draws with fv=3 indexing vbs[3..6]); keep BuiltIn
                            // InstanceIndex directly as well.
                            let var = if *input == StageInput::VertexIndex {
                                vid_var
                            } else {
                                iid_var
                            };
                            let i = w.id();
                            w.inst(OP_LOAD, &[t_i32, i, var.unwrap()]);
                            w.inst(OP_BITCAST, &[t_u32, res, i]);
                        }
                        StageInput::FragCoord(chan) => {
                            let v4 = w.id();
                            w.inst(OP_LOAD, &[t_v4f, v4, frag_coord_var.unwrap()]);
                            let f = w.id();
                            w.inst(OP_COMPOSITE_EXTRACT, &[t_f32, f, v4, u32::from(chan)]);
                            // The console's POS_W is w; `FragCoord` has 1 / w.
                            let f = if chan == 3 {
                                let one = w.id();
                                w.inst(OP_BITCAST, &[t_f32, one, const_u32[&ONE_F32]]);
                                let r = w.id();
                                w.inst(OP_F_DIV, &[t_f32, r, one, f]);
                                r
                            } else {
                                f
                            };
                            w.inst(OP_BITCAST, &[t_u32, res, f]);
                        }
                        StageInput::FrontFacing => {
                            let b = w.id();
                            w.inst(OP_LOAD, &[t_bool, b, front_facing_var.unwrap()]);
                            w.inst(OP_SELECT, &[t_u32, res, b, c_one, c_zero]);
                        }
                        StageInput::SampleId => {
                            if let Some(sv) = sample_id_var {
                                let i = w.id();
                                w.inst(OP_LOAD, &[t_i32, i, sv]);
                                let u = w.id();
                                w.inst(OP_BITCAST, &[t_u32, u, i]);
                                let c4 = w.id();
                                w.inst(OP_I_ADD, &[t_u32, c4, c_two, c_two]);
                                let c8 = w.id();
                                w.inst(OP_I_ADD, &[t_u32, c8, c4, c4]);
                                let c16 = w.id();
                                w.inst(OP_I_ADD, &[t_u32, c16, c8, c8]);
                                let mask15 = w.id();
                                w.inst(OP_I_SUB, &[t_u32, mask15, c16, c_one]);
                                let low4 = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, low4, u, mask15]);
                                w.inst(OP_SHIFT_LEFT_LOGICAL, &[t_u32, res, low4, c8]);
                            } else {
                                // ANCILLARY[11:8] sample index (defaults to 0 when SampleId builtin is not bound).
                                w.inst(OP_BITWISE_OR, &[t_u32, res, c_zero, c_zero]);
                            }
                        }
                        StageInput::RawSampleId => {
                            if let Some(sv) = sample_id_var {
                                let i = w.id();
                                w.inst(OP_LOAD, &[t_i32, i, sv]);
                                w.inst(OP_BITCAST, &[t_u32, res, i]);
                            } else {
                                w.inst(OP_BITWISE_OR, &[t_u32, res, c_zero, c_zero]);
                            }
                        }
                        StageInput::PosFixedPt => {
                            if let Some(fc) = frag_coord_var {
                                let v4 = w.id();
                                w.inst(OP_LOAD, &[t_v4f, v4, fc]);
                                let fx = w.id();
                                w.inst(OP_COMPOSITE_EXTRACT, &[t_f32, fx, v4, 0]);
                                let fy = w.id();
                                w.inst(OP_COMPOSITE_EXTRACT, &[t_f32, fy, v4, 1]);
                                let ux = w.id();
                                w.inst(OP_CONVERT_F_TO_U, &[t_u32, ux, fx]);
                                let uy = w.id();
                                w.inst(OP_CONVERT_F_TO_U, &[t_u32, uy, fy]);
                                let c4 = w.id();
                                w.inst(OP_I_ADD, &[t_u32, c4, c_two, c_two]);
                                let c8 = w.id();
                                w.inst(OP_I_ADD, &[t_u32, c8, c4, c4]);
                                let c16 = w.id();
                                w.inst(OP_I_ADD, &[t_u32, c16, c8, c8]);
                                let hy = w.id();
                                w.inst(OP_SHIFT_LEFT_LOGICAL, &[t_u32, hy, uy, c16]);
                                w.inst(OP_BITWISE_OR, &[t_u32, res, ux, hy]);
                            } else {
                                w.inst(OP_BITWISE_OR, &[t_u32, res, c_zero, c_zero]);
                            }
                        }
                        StageInput::TessCoord(chan) => {
                            let v3 = w.id();
                            w.inst(OP_LOAD, &[t_v3f, v3, prim.tess_coord.unwrap()]);
                            let f = w.id();
                            w.inst(OP_COMPOSITE_EXTRACT, &[t_f32, f, v3, u32::from(chan)]);
                            w.inst(OP_BITCAST, &[t_u32, res, f]);
                        }
                        StageInput::PrimitiveId | StageInput::InvocationId => {
                            let var = if *input == StageInput::PrimitiveId {
                                prim.primitive_id
                            } else {
                                prim.invocation_id
                            };
                            let i = w.id();
                            w.inst(OP_LOAD, &[t_i32, i, var.unwrap()]);
                            w.inst(OP_BITCAST, &[t_u32, res, i]);
                        }
                        StageInput::AttrVertex { loc, chan, vertex } => {
                            let var = attr_vars.iter().find(|a| a.0 == loc).unwrap().2;
                            let vertex = const_u32[&u32::from(vertex)];
                            let ptr = w.id();
                            w.inst(OP_ACCESS_CHAIN, &[t_ptr_in_v4f, ptr, var, vertex]);
                            let v4 = w.id();
                            w.inst(OP_LOAD, &[t_v4f, v4, ptr]);
                            let f = w.id();
                            w.inst(OP_COMPOSITE_EXTRACT, &[t_f32, f, v4, u32::from(chan)]);
                            w.inst(OP_BITCAST, &[t_u32, res, f]);
                        }
                        StageInput::Barycentric(n) => {
                            let v3 = w.id();
                            w.inst(OP_LOAD, &[t_v3f, v3, bary_var.unwrap()]);
                            let f = w.id();
                            w.inst(OP_COMPOSITE_EXTRACT, &[t_f32, f, v3, u32::from(n)]);
                            w.inst(OP_BITCAST, &[t_u32, res, f]);
                        }
                        StageInput::Attr { loc, chan, .. } => {
                            let var = attr_vars.iter().find(|a| a.0 == loc).unwrap().2;
                            let v4 = w.id();
                            w.inst(OP_LOAD, &[t_v4f, v4, var]);
                            let f = w.id();
                            w.inst(OP_COMPOSITE_EXTRACT, &[t_f32, f, v4, u32::from(chan)]);
                            w.inst(OP_BITCAST, &[t_u32, res, f]);
                        }
                    }
                    val_map.insert(inst.id, res);
                }
                SsaOp::EmitVertex => {
                    w.inst(OP_EMIT_VERTEX, &[]);
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::EndPrimitive => {
                    w.inst(OP_END_PRIMITIVE, &[]);
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::SetMeshOutputs {
                    vertices,
                    primitives,
                } => {
                    if let Some(m) = prim.mesh.as_ref() {
                        let v = w.id();
                        w.inst(
                            OP_EXT_INST,
                            &[
                                t_u32,
                                v,
                                glsl_ext,
                                GLSL_UMIN,
                                val_map[vertices],
                                m.c_max_vertices,
                            ],
                        );
                        let p = w.id();
                        w.inst(
                            OP_EXT_INST,
                            &[
                                t_u32,
                                p,
                                glsl_ext,
                                GLSL_UMIN,
                                val_map[primitives],
                                m.c_max_primitives,
                            ],
                        );
                        w.inst(OP_SET_MESH_OUTPUTS_EXT, &[v, p]);
                    }
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::TaskCounts { x, y, z } => {
                    if let Some(vars) = prim.task_counts {
                        for (var, v) in vars.into_iter().zip([x, y, z]) {
                            w.inst(OP_STORE, &[var, val_map[v]]);
                        }
                    }
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::Export {
                    target: ExportTarget::TessFactor(n),
                    values,
                } => {
                    if let Some((var, index)) = prim.tess_factor(*n) {
                        let f = w.id();
                        w.inst(OP_BITCAST, &[t_f32, f, val_map[&values[0]]]);
                        let ptr = w.id();
                        w.inst(
                            OP_ACCESS_CHAIN,
                            &[t_ptr_out_f32, ptr, var, const_u32[&index]],
                        );
                        w.inst(OP_STORE, &[ptr, f]);
                    }
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::Export {
                    target: ExportTarget::Primitive,
                    values,
                } => {
                    if let (Some(m), Some(idx_var)) = (prim.mesh.as_ref(), local_idx_var) {
                        let lane = w.id();
                        w.inst(OP_LOAD, &[t_u32, lane, idx_var]);
                        // NGG connectivity: 9-bit indices at bits 0, 10 and 20;
                        // bit 31 marks a null primitive (made degenerate here).
                        let packed = val_map[&values[0]];
                        let null_bit = w.id();
                        w.inst(
                            OP_SHIFT_RIGHT_LOGICAL,
                            &[t_u32, null_bit, packed, const_u32[&31]],
                        );
                        let is_null = w.id();
                        w.inst(OP_I_EQUAL, &[t_bool, is_null, null_bit, c_one]);
                        let mut idx = Vec::new();
                        for k in 0..m.indices_per_primitive {
                            let shifted = w.id();
                            w.inst(
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[t_u32, shifted, packed, const_u32[&(10 * k)]],
                            );
                            let masked = w.id();
                            w.inst(OP_BITWISE_AND, &[t_u32, masked, shifted, const_u32[&0x1ff]]);
                            let v = w.id();
                            w.inst(OP_SELECT, &[t_u32, v, is_null, c_zero, masked]);
                            idx.push(v);
                        }
                        let value = if idx.len() == 1 {
                            idx[0]
                        } else {
                            let v = w.id();
                            let mut ops = vec![m.t_index, v];
                            ops.extend(&idx);
                            w.inst(OP_COMPOSITE_CONSTRUCT, &ops);
                            v
                        };
                        let ptr = w.id();
                        w.inst(OP_ACCESS_CHAIN, &[m.t_ptr_index, ptr, m.prim_var, lane]);
                        w.inst(OP_STORE, &[ptr, value]);
                    }
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::Export { target, values } => {
                    if let Some(var) = out_vars.iter().find(|o| o.0 == *target).map(|o| o.1) {
                        let fs: Vec<u32> = values
                            .iter()
                            .map(|v| {
                                let f = w.id();
                                w.inst(OP_BITCAST, &[t_f32, f, val_map[v]]);
                                f
                            })
                            .collect();
                        if *target == ExportTarget::Depth {
                            w.inst(OP_STORE, &[var, fs[0]]);
                        } else if *target == ExportTarget::SampleMask {
                            let ptr = w.id();
                            w.inst(
                                OP_ACCESS_CHAIN,
                                &[sample_mask_types.unwrap().3, ptr, var, c_zero],
                            );
                            w.inst(OP_STORE, &[ptr, val_map[&values[0]]]);
                        } else if stage == Stage::Mesh {
                            if let Some(idx_var) = local_idx_var {
                                // Lane i writes vertex i.
                                let v4 = w.id();
                                w.inst(
                                    OP_COMPOSITE_CONSTRUCT,
                                    &[t_v4f, v4, fs[0], fs[1], fs[2], fs[3]],
                                );
                                let lane = w.id();
                                w.inst(OP_LOAD, &[t_u32, lane, idx_var]);
                                let ptr = w.id();
                                if *target == ExportTarget::Position {
                                    w.inst(
                                        OP_ACCESS_CHAIN,
                                        &[t_ptr_out_v4f, ptr, var, lane, c_zero],
                                    );
                                } else {
                                    w.inst(OP_ACCESS_CHAIN, &[t_ptr_out_v4f, ptr, var, lane]);
                                }
                                w.inst(OP_STORE, &[ptr, v4]);
                            }
                        } else if let Some((t_v4, _)) = int_output(*target) {
                            let vs = values.map(|v| {
                                let v = val_map[&v];
                                if t_v4 == t_uvec4 {
                                    return v;
                                }
                                let i = w.id();
                                w.inst(OP_BITCAST, &[t_i32, i, v]);
                                i
                            });
                            let v4 = w.id();
                            w.inst(
                                OP_COMPOSITE_CONSTRUCT,
                                &[t_v4, v4, vs[0], vs[1], vs[2], vs[3]],
                            );
                            w.inst(OP_STORE, &[var, v4]);
                        } else {
                            let v4 = w.id();
                            w.inst(
                                OP_COMPOSITE_CONSTRUCT,
                                &[t_v4f, v4, fs[0], fs[1], fs[2], fs[3]],
                            );
                            w.inst(OP_STORE, &[var, v4]);
                        }
                    }
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::DemoteIfNot(cond) => {
                    if stage == Stage::Pixel {
                        let not_alive = w.id();
                        w.inst(OP_LOGICAL_NOT, &[t_bool, not_alive, val_map[cond]]);
                        let l_then = w.id();
                        let l_merge = w.id();
                        w.inst(OP_SELECTION_MERGE, &[l_merge, 0]);
                        w.inst(OP_BRANCH_CONDITIONAL, &[not_alive, l_then, l_merge]);
                        w.inst(OP_LABEL, &[l_then]);
                        w.inst(OP_DEMOTE_TO_HELPER_INVOCATION, &[]);
                        w.inst(OP_BRANCH, &[l_merge]);
                        w.inst(OP_LABEL, &[l_merge]);
                        exit_labels[bi] = l_merge;
                    }
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::AndU64(a, b) => {
                    let res = w.id();
                    w.inst(OP_BITWISE_AND, &[t_u64, res, val_map[a], val_map[b]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::BfeI32 { src, offset, width } => {
                    let res = w.id();
                    w.inst(
                        OP_BIT_FIELD_S_EXTRACT,
                        &[t_u32, res, val_map[src], val_map[offset], val_map[width]],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::HalfToF32(a) => {
                    let pair = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[t_v2f, pair, glsl_ext, GLSL_UNPACK_HALF_2X16, val_map[a]],
                    );
                    let res = w.id();
                    w.inst(OP_COMPOSITE_EXTRACT, &[t_f32, res, pair, 0]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::PackHalf2x16(a, b) => {
                    let pair = w.id();
                    w.inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[t_v2f, pair, val_map[a], val_map[b]],
                    );
                    let res = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[t_u32, res, glsl_ext, GLSL_PACK_HALF_2X16, pair],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::RoundEvenF32(a) => {
                    let res = w.id();
                    w.inst(
                        OP_EXT_INST,
                        &[t_f32, res, glsl_ext, GLSL_ROUND_EVEN, val_map[a]],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::ImageSample {
                    slot_index,
                    slot,
                    dim,
                    u,
                    v,
                    w: wc,
                    lod,
                    bias,
                    implicit,
                    ext,
                } => {
                    let di = dim_index(*dim);
                    let is_nu =
                        slot_index.is_some_and(|ix| module.non_uniform_values.contains(&ix));
                    let dyn_slot = slot_index.map(|ix| {
                        if slot & SHARED_SLOT != 0 {
                            return val_map[&ix];
                        }
                        let r = w.id();
                        w.inst(OP_I_ADD, &[t_u32, r, const_u32[slot], val_map[&ix]]);
                        if is_nu {
                            non_uniform_spv_ids.insert(r);
                        }
                        r
                    });
                    let si = sampled_image(
                        &mut w,
                        &img_ids,
                        di,
                        *slot,
                        dyn_slot,
                        &const_u32,
                        &mut block_sampler_cache,
                        (is_nu || ext.sampler.is_some()).then_some(&mut non_uniform_spv_ids),
                        ext.sampler.map(|v| val_map[&v]),
                    );
                    let const_off = ext
                        .const_offset
                        .map(|o| const_offsets[&(const_offset_components(*dim), o)]);
                    let (cu, cv, cw) = sample_ext_coords(
                        &mut w,
                        &cube_ids,
                        &ext_ids,
                        &img_ids,
                        di,
                        *dim,
                        si,
                        ext,
                        lod.map(|l| val_map[&l]),
                        *implicit,
                        bias.map(|b| val_map[&b]),
                        c_fzero,
                        [val_map[u], val_map[v], val_map[wc]],
                        &val_map,
                    );
                    let coord = sample_coord(&mut w, &cube_ids, *dim, cu, cv, cw);
                    let texel = w.id();
                    let grad = ext.grad.filter(|_| *dim != ImageDim::Cube);
                    if let Some((dx, dy)) = grad {
                        let gx = grad_vec(&mut w, &cube_ids, *dim, dx.map(|x| val_map[&x]));
                        let gy = grad_vec(&mut w, &cube_ids, *dim, dy.map(|x| val_map[&x]));
                        image_inst(
                            &mut w,
                            OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                            &[t_v4f, texel, si, coord, IMG_OP_GRAD, gx, gy],
                            4,
                            const_off,
                        );
                    } else if let Some(min) = ext.min_lod {
                        let base = if *implicit {
                            query_lod(&mut w, &cube_ids, *dim, si, coord, [cu, cv, cw])
                        } else {
                            lod.map_or(c_fzero, |l| val_map[&l])
                        };
                        let lod_id = match bias {
                            Some(b) => {
                                let sum = w.id();
                                w.inst(OP_F_ADD, &[t_f32, sum, base, val_map[b]]);
                                sum
                            }
                            None => base,
                        };
                        let clamped = w.id();
                        w.inst(
                            OP_EXT_INST,
                            &[t_f32, clamped, glsl_ext, GLSL_FMAX, lod_id, val_map[&min]],
                        );
                        image_inst(
                            &mut w,
                            OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                            &[t_v4f, texel, si, coord, IMG_OP_LOD, clamped],
                            4,
                            const_off,
                        );
                    } else if *implicit {
                        let mut ops = vec![t_v4f, texel, si, coord];
                        if let Some(b) = bias {
                            ops.extend([IMG_OP_BIAS, val_map[b]]);
                        }
                        image_inst(&mut w, OP_IMAGE_SAMPLE_IMPLICIT_LOD, &ops, 4, const_off);
                    } else {
                        // Compute has no derivatives: implicit-LOD samples use level 0.
                        let lod_id = lod.map_or(c_fzero, |l| val_map[&l]);
                        let lod_id = match bias {
                            Some(b) => {
                                let sum = w.id();
                                w.inst(OP_F_ADD, &[t_f32, sum, lod_id, val_map[b]]);
                                sum
                            }
                            None => lod_id,
                        };
                        image_inst(
                            &mut w,
                            OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                            &[t_v4f, texel, si, coord, IMG_OP_LOD, lod_id],
                            4,
                            const_off,
                        );
                    }
                    let res = w.id();
                    w.inst(OP_BITCAST, &[t_uvec4, res, texel]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::ImageSampleDref {
                    slot_index,
                    slot,
                    dim,
                    u,
                    v,
                    w: wc,
                    dref,
                    lod,
                    implicit,
                    ext,
                } => {
                    let di = dim_index(*dim);
                    let is_nu =
                        slot_index.is_some_and(|ix| module.non_uniform_values.contains(&ix));
                    let dyn_slot = slot_index.map(|ix| {
                        if slot & SHARED_SLOT != 0 {
                            return val_map[&ix];
                        }
                        let r = w.id();
                        w.inst(OP_I_ADD, &[t_u32, r, const_u32[slot], val_map[&ix]]);
                        if is_nu {
                            non_uniform_spv_ids.insert(r);
                        }
                        r
                    });
                    let si = sampled_image(
                        &mut w,
                        &img_ids,
                        di,
                        *slot,
                        dyn_slot,
                        &const_u32,
                        &mut block_sampler_cache,
                        is_nu.then_some(&mut non_uniform_spv_ids),
                        None,
                    );
                    let const_off = ext
                        .const_offset
                        .map(|o| const_offsets[&(const_offset_components(*dim), o)]);
                    let (cu, cv, cw) = sample_ext_coords(
                        &mut w,
                        &cube_ids,
                        &ext_ids,
                        &img_ids,
                        di,
                        *dim,
                        si,
                        ext,
                        lod.map(|l| val_map[&l]),
                        *implicit,
                        None,
                        c_fzero,
                        [val_map[u], val_map[v], val_map[wc]],
                        &val_map,
                    );
                    let coord = sample_coord(&mut w, &cube_ids, *dim, cu, cv, cw);
                    let res = w.id();
                    let grad = ext.grad.filter(|_| *dim != ImageDim::Cube);
                    if let Some((dx, dy)) = grad {
                        let gx = grad_vec(&mut w, &cube_ids, *dim, dx.map(|x| val_map[&x]));
                        let gy = grad_vec(&mut w, &cube_ids, *dim, dy.map(|x| val_map[&x]));
                        image_inst(
                            &mut w,
                            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                            &[t_f32, res, si, coord, val_map[dref], IMG_OP_GRAD, gx, gy],
                            5,
                            const_off,
                        );
                    } else if *implicit && ext.min_lod.is_none() {
                        let mut ops = vec![t_f32, res, si, coord, val_map[dref]];
                        if let Some(b) = ext.bias {
                            ops.extend([IMG_OP_BIAS, val_map[&b]]);
                        }
                        image_inst(
                            &mut w,
                            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                            &ops,
                            5,
                            const_off,
                        );
                    } else {
                        let base = if *implicit {
                            query_lod(&mut w, &cube_ids, *dim, si, coord, [cu, cv, cw])
                        } else {
                            lod.map_or(c_fzero, |l| val_map[&l])
                        };
                        let biased = match ext.bias {
                            Some(b) => {
                                let sum = w.id();
                                w.inst(OP_F_ADD, &[t_f32, sum, base, val_map[&b]]);
                                sum
                            }
                            None => base,
                        };
                        let lod_id = match ext.min_lod {
                            Some(m) => {
                                let c = w.id();
                                w.inst(
                                    OP_EXT_INST,
                                    &[t_f32, c, glsl_ext, GLSL_FMAX, biased, val_map[&m]],
                                );
                                c
                            }
                            None => biased,
                        };
                        image_inst(
                            &mut w,
                            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                            &[t_f32, res, si, coord, val_map[dref], IMG_OP_LOD, lod_id],
                            5,
                            const_off,
                        );
                    }
                    val_map.insert(inst.id, res);
                }
                SsaOp::ImageGather {
                    slot_index,
                    slot,
                    dim,
                    u,
                    v,
                    w: wc,
                    comp,
                    dref,
                    ext,
                } => {
                    let di = dim_index(*dim);
                    let is_nu =
                        slot_index.is_some_and(|ix| module.non_uniform_values.contains(&ix));
                    let dyn_slot = slot_index.map(|ix| {
                        if slot & SHARED_SLOT != 0 {
                            return val_map[&ix];
                        }
                        let r = w.id();
                        w.inst(OP_I_ADD, &[t_u32, r, const_u32[slot], val_map[&ix]]);
                        if is_nu {
                            non_uniform_spv_ids.insert(r);
                        }
                        r
                    });
                    let si = sampled_image(
                        &mut w,
                        &img_ids,
                        di,
                        *slot,
                        dyn_slot,
                        &const_u32,
                        &mut block_sampler_cache,
                        (is_nu || ext.sampler.is_some()).then_some(&mut non_uniform_spv_ids),
                        ext.sampler.map(|v| val_map[&v]),
                    );
                    let const_off = ext
                        .const_offset
                        .map(|o| const_offsets[&(const_offset_components(*dim), o)]);
                    let (cu, cv, cw) = sample_ext_coords(
                        &mut w,
                        &cube_ids,
                        &ext_ids,
                        &img_ids,
                        di,
                        *dim,
                        si,
                        ext,
                        None,
                        false,
                        None,
                        c_fzero,
                        [val_map[u], val_map[v], val_map[wc]],
                        &val_map,
                    );
                    let coord = sample_coord(&mut w, &cube_ids, *dim, cu, cv, cw);
                    let texel = w.id();
                    match dref {
                        Some(d) => image_inst(
                            &mut w,
                            OP_IMAGE_DREF_GATHER,
                            &[t_v4f, texel, si, coord, val_map[d]],
                            5,
                            const_off,
                        ),
                        None => image_inst(
                            &mut w,
                            OP_IMAGE_GATHER,
                            &[t_v4f, texel, si, coord, const_u32[comp]],
                            5,
                            const_off,
                        ),
                    }
                    let res = w.id();
                    w.inst(OP_BITCAST, &[t_uvec4, res, texel]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::ImageQuerySize {
                    slot_index,
                    slot,
                    dim,
                    lod,
                } => {
                    let di = dim_index(*dim);
                    let is_nu =
                        slot_index.is_some_and(|ix| module.non_uniform_values.contains(&ix));
                    let shared = slot & SHARED_SLOT != 0;
                    let slot_idx = if let (true, Some(ix)) = (shared, slot_index) {
                        val_map[ix]
                    } else if module.stage_config.amd_rdna4_get_dimensions_split {
                        let b = w.id();
                        w.inst(
                            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                            &[t_u32, b, c_scope_subgroup, const_u32[slot]],
                        );
                        b
                    } else if let Some(ix) = slot_index {
                        let r = w.id();
                        w.inst(OP_I_ADD, &[t_u32, r, const_u32[slot], val_map[ix]]);
                        if is_nu {
                            non_uniform_spv_ids.insert(r);
                        }
                        r
                    } else {
                        const_u32[slot]
                    };
                    let pi = w.id();
                    w.inst(
                        OP_ACCESS_CHAIN,
                        &[t_ptr_img[di], pi, img_ids.array(di, *slot), slot_idx],
                    );
                    let img = w.id();
                    w.inst(OP_LOAD, &[t_img[di], img, pi]);
                    if is_nu && !module.stage_config.amd_rdna4_get_dimensions_split {
                        non_uniform_spv_ids.extend([pi, img]);
                    }
                    let res = w.id();
                    if matches!(dim, ImageDim::D3 | ImageDim::D2Array) {
                        let sz = w.id();
                        w.inst(OP_IMAGE_QUERY_SIZE_LOD, &[t_uvec3, sz, img, val_map[lod]]);
                        let (sx, sy, sz3) = (w.id(), w.id(), w.id());
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, sx, sz, 0]);
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, sy, sz, 1]);
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, sz3, sz, 2]);
                        w.inst(OP_COMPOSITE_CONSTRUCT, &[t_uvec4, res, sx, sy, sz3, c_one]);
                    } else {
                        // A cube array's size ends in its cube count.
                        let t_size = if *dim == ImageDim::Cube {
                            t_uvec3
                        } else {
                            t_uv2
                        };
                        let sz2 = w.id();
                        w.inst(OP_IMAGE_QUERY_SIZE_LOD, &[t_size, sz2, img, val_map[lod]]);
                        let sx = w.id();
                        let sy = w.id();
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, sx, sz2, 0]);
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, sy, sz2, 1]);
                        w.inst(
                            OP_COMPOSITE_CONSTRUCT,
                            &[t_uvec4, res, sx, sy, c_one, c_one],
                        );
                    }
                    val_map.insert(inst.id, res);
                }
                SsaOp::ImageQueryLod {
                    slot_index,
                    slot,
                    dim,
                    u,
                    v,
                    w: wc,
                } => {
                    let di = dim_index(*dim);
                    let is_nu =
                        slot_index.is_some_and(|ix| module.non_uniform_values.contains(&ix));
                    let dyn_slot = slot_index.map(|ix| {
                        if slot & SHARED_SLOT != 0 {
                            return val_map[&ix];
                        }
                        let r = w.id();
                        w.inst(OP_I_ADD, &[t_u32, r, const_u32[slot], val_map[&ix]]);
                        if is_nu {
                            non_uniform_spv_ids.insert(r);
                        }
                        r
                    });
                    let si = sampled_image(
                        &mut w,
                        &img_ids,
                        di,
                        *slot,
                        dyn_slot,
                        &const_u32,
                        &mut block_sampler_cache,
                        is_nu.then_some(&mut non_uniform_spv_ids),
                        None,
                    );
                    let coord =
                        sample_coord(&mut w, &cube_ids, *dim, val_map[u], val_map[v], val_map[wc]);
                    let coord = if *dim == ImageDim::Cube {
                        cube_direction_of(&mut w, &cube_ids, coord)
                    } else {
                        coord
                    };
                    let lod2 = w.id();
                    w.inst(OP_IMAGE_QUERY_LOD, &[t_v2f, lod2, si, coord]);
                    let l0 = w.id();
                    w.inst(OP_COMPOSITE_EXTRACT, &[t_f32, l0, lod2, 0]);
                    let l1 = w.id();
                    w.inst(OP_COMPOSITE_EXTRACT, &[t_f32, l1, lod2, 1]);
                    let u0 = w.id();
                    w.inst(OP_BITCAST, &[t_u32, u0, l0]);
                    let u1 = w.id();
                    w.inst(OP_BITCAST, &[t_u32, u1, l1]);
                    let res = w.id();
                    w.inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[t_uvec4, res, u0, u1, c_zero, c_zero],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::ImageAtomic {
                    slot_index,
                    op,
                    slot,
                    dim,
                    x,
                    y,
                    z,
                    val,
                    cmp,
                } => {
                    let di = dim_index(dim.for_storage());
                    let (t_val, image_var, ptr_image, ptr_texel) = if inst.ty == Ty::U64 {
                        let v = wide_images[di].expect("declared with its atomics");
                        (t_u64, v.var, v.ptr_image, t_ptr_img_u64.unwrap())
                    } else {
                        (
                            t_u32,
                            aimg_vars[di].unwrap(),
                            t_ptr_aimg[di],
                            t_ptr_img_u32.unwrap(),
                        )
                    };
                    let is_nu =
                        slot_index.is_some_and(|ix| module.non_uniform_values.contains(&ix));
                    let slot_id = match slot_index {
                        Some(ix) => {
                            let r = w.id();
                            w.inst(OP_I_ADD, &[t_u32, r, const_u32[slot], val_map[ix]]);
                            if is_nu {
                                non_uniform_spv_ids.insert(r);
                            }
                            r
                        }
                        None => const_u32[slot],
                    };
                    let pi = w.id();
                    w.inst(OP_ACCESS_CHAIN, &[ptr_image, pi, image_var, slot_id]);
                    if is_nu {
                        non_uniform_spv_ids.insert(pi);
                    }
                    let coord = if matches!(dim.for_storage(), ImageDim::D3 | ImageDim::D2Array) {
                        let c = w.id();
                        w.inst(
                            OP_COMPOSITE_CONSTRUCT,
                            &[t_uvec3, c, val_map[x], val_map[y], val_map[z]],
                        );
                        c
                    } else {
                        let c = w.id();
                        w.inst(OP_COMPOSITE_CONSTRUCT, &[t_uv2, c, val_map[x], val_map[y]]);
                        c
                    };
                    let texel_ptr = w.id();
                    w.inst(
                        OP_IMAGE_TEXEL_POINTER,
                        &[ptr_texel, texel_ptr, pi, coord, c_zero],
                    );
                    if is_nu {
                        non_uniform_spv_ids.insert(texel_ptr);
                    }
                    let res = w.id();
                    let v_id = val_map[val];
                    match op {
                        AtomicOp::Swap => w.inst(
                            OP_ATOMIC_EXCHANGE,
                            &[t_val, res, texel_ptr, c_one, c_zero, v_id],
                        ),
                        AtomicOp::CmpSwap => {
                            let c_id = cmp.map_or(c_zero, |c| val_map[&c]);
                            w.inst(
                                OP_ATOMIC_COMPARE_EXCHANGE,
                                &[t_val, res, texel_ptr, c_one, c_zero, c_zero, v_id, c_id],
                            );
                        }
                        AtomicOp::Add => w.inst(
                            OP_ATOMIC_I_ADD,
                            &[t_val, res, texel_ptr, c_one, c_zero, v_id],
                        ),
                        AtomicOp::Sub => w.inst(
                            OP_ATOMIC_I_SUB,
                            &[t_val, res, texel_ptr, c_one, c_zero, v_id],
                        ),
                        AtomicOp::SMin => w.inst(
                            OP_ATOMIC_S_MIN,
                            &[t_val, res, texel_ptr, c_one, c_zero, v_id],
                        ),
                        AtomicOp::UMin => w.inst(
                            OP_ATOMIC_U_MIN,
                            &[t_val, res, texel_ptr, c_one, c_zero, v_id],
                        ),
                        AtomicOp::SMax => w.inst(
                            OP_ATOMIC_S_MAX,
                            &[t_val, res, texel_ptr, c_one, c_zero, v_id],
                        ),
                        AtomicOp::UMax => w.inst(
                            OP_ATOMIC_U_MAX,
                            &[t_val, res, texel_ptr, c_one, c_zero, v_id],
                        ),
                        AtomicOp::And => {
                            w.inst(OP_ATOMIC_AND, &[t_val, res, texel_ptr, c_one, c_zero, v_id])
                        }
                        AtomicOp::Or => {
                            w.inst(OP_ATOMIC_OR, &[t_val, res, texel_ptr, c_one, c_zero, v_id])
                        }
                        AtomicOp::Xor => {
                            w.inst(OP_ATOMIC_XOR, &[t_val, res, texel_ptr, c_one, c_zero, v_id])
                        }
                    }
                    val_map.insert(inst.id, res);
                }
                SsaOp::RayQueryClosestHit {
                    tlas,
                    flags,
                    cull_mask,
                    ox,
                    oy,
                    oz,
                    t_min,
                    dx,
                    dy,
                    dz,
                    t_max,
                } => {
                    let origin = w.id();
                    w.inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[t_v3f, origin, val_map[ox], val_map[oy], val_map[oz]],
                    );
                    let dir = w.id();
                    w.inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[t_v3f, dir, val_map[dx], val_map[dy], val_map[dz]],
                    );
                    let res = w.id();
                    w.inst(
                        OP_FUNCTION_CALL,
                        &[
                            t_f32,
                            res,
                            ray_query_fn.unwrap().1,
                            val_map[tlas],
                            val_map[flags],
                            val_map[cull_mask],
                            origin,
                            val_map[t_min],
                            dir,
                            val_map[t_max],
                        ],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::BdaAtomic { op, addr, val, cmp } => {
                    let res = w.id();
                    let cmp = cmp.map_or(c_zero, |value| val_map[&value]);
                    ext.call(
                        &mut w,
                        t_u32,
                        res,
                        (false, crate::ext::AtomicKind::Native(*op), false),
                        [val_map[addr], val_map[val], cmp],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::WaveShuffle { val, lane } => {
                    let res = w.id();
                    let src = if let (true, Some(lid_var)) = (wave32_halves, sg_local_id_var) {
                        // Console lane `lane & 31` of the reader's own half.
                        let lid = w.id();
                        w.inst(OP_LOAD, &[t_u32, lid, lid_var]);
                        let half = w.id();
                        w.inst(OP_BITWISE_AND, &[t_u32, half, lid, const_u32[&32]]);
                        let l = w.id();
                        w.inst(OP_BITWISE_AND, &[t_u32, l, val_map[lane], const_u32[&31]]);
                        let src = w.id();
                        w.inst(OP_BITWISE_OR, &[t_u32, src, half, l]);
                        src
                    } else {
                        val_map[lane]
                    };
                    w.inst(
                        OP_GROUP_NON_UNIFORM_SHUFFLE,
                        &[t_u32, res, c_scope_subgroup, val_map[val], src],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::ImageFetch {
                    slot_index,
                    slot,
                    dim,
                    x,
                    y,
                    z,
                    lod,
                } => {
                    let di = dim_index(*dim);
                    let is_nu =
                        slot_index.is_some_and(|ix| module.non_uniform_values.contains(&ix));
                    let slot_id = match slot_index {
                        Some(ix) if slot & SHARED_SLOT != 0 => val_map[ix],
                        Some(ix) => {
                            let r = w.id();
                            w.inst(OP_I_ADD, &[t_u32, r, const_u32[slot], val_map[ix]]);
                            if is_nu {
                                non_uniform_spv_ids.insert(r);
                            }
                            r
                        }
                        None => const_u32[slot],
                    };
                    let pi = w.id();
                    w.inst(
                        OP_ACCESS_CHAIN,
                        &[t_ptr_img[di], pi, img_ids.array(di, *slot), slot_id],
                    );
                    let img = w.id();
                    w.inst(OP_LOAD, &[t_img[di], img, pi]);
                    if is_nu {
                        non_uniform_spv_ids.extend([pi, img]);
                    }
                    let xy = w.id();
                    if *dim == ImageDim::D2 {
                        w.inst(OP_COMPOSITE_CONSTRUCT, &[t_uv2, xy, val_map[x], val_map[y]]);
                    } else {
                        w.inst(
                            OP_COMPOSITE_CONSTRUCT,
                            &[t_uvec3, xy, val_map[x], val_map[y], val_map[z]],
                        );
                    }
                    let texel = w.id();
                    let lod_id = lod.map_or(c_zero, |l| val_map[&l]);
                    w.inst(OP_IMAGE_FETCH, &[t_v4f, texel, img, xy, IMG_OP_LOD, lod_id]);
                    let res = w.id();
                    w.inst(OP_BITCAST, &[t_uvec4, res, texel]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::ImageStore {
                    slot_index,
                    slot,
                    dim,
                    x,
                    y,
                    z,
                    values,
                } => {
                    let di = dim_index(dim.for_storage());
                    let is_nu =
                        slot_index.is_some_and(|ix| module.non_uniform_values.contains(&ix));
                    let slot_id = match slot_index {
                        Some(ix) => {
                            let r = w.id();
                            w.inst(OP_I_ADD, &[t_u32, r, const_u32[slot], val_map[ix]]);
                            if is_nu {
                                non_uniform_spv_ids.insert(r);
                            }
                            r
                        }
                        None => const_u32[slot],
                    };
                    let pi = w.id();
                    w.inst(
                        OP_ACCESS_CHAIN,
                        &[t_ptr_simg[di], pi, simg_vars[di].unwrap(), slot_id],
                    );
                    let img = w.id();
                    w.inst(OP_LOAD, &[t_simg[di], img, pi]);
                    if is_nu {
                        non_uniform_spv_ids.extend([pi, img]);
                    }
                    let xy = w.id();
                    if dim.for_storage() == ImageDim::D2 {
                        w.inst(OP_COMPOSITE_CONSTRUCT, &[t_uv2, xy, val_map[x], val_map[y]]);
                    } else {
                        w.inst(
                            OP_COMPOSITE_CONSTRUCT,
                            &[t_uvec3, xy, val_map[x], val_map[y], val_map[z]],
                        );
                    }
                    // The NaN arithmetic makes is stored as 0, and only that
                    // one: a title keeps integer masks in float images, and
                    // any with bits 23..30 set reads as some other NaN.
                    let mut channels = [0u32; 4];
                    for (channel, &v) in channels.iter_mut().zip(values.iter()) {
                        *channel = if nan_scrub_enabled {
                            let magnitude = w.id();
                            w.inst(
                                OP_BITWISE_AND,
                                &[t_u32, magnitude, val_map[&v], c_nan_magnitude],
                            );
                            let is_nan = w.id();
                            w.inst(OP_I_EQUAL, &[t_bool, is_nan, magnitude, c_default_nan]);
                            let clean = w.id();
                            w.inst(OP_SELECT, &[t_u32, clean, is_nan, c_nan_zero, val_map[&v]]);
                            clean
                        } else {
                            val_map[&v]
                        };
                    }
                    let bits = w.id();
                    w.inst(
                        OP_COMPOSITE_CONSTRUCT,
                        &[
                            t_uvec4,
                            bits,
                            channels[0],
                            channels[1],
                            channels[2],
                            channels[3],
                        ],
                    );
                    let texel = w.id();
                    w.inst(OP_BITCAST, &[t_v4f, texel, bits]);
                    w.inst(OP_IMAGE_WRITE, &[img, xy, texel]);
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::WaveAny(pred) => {
                    let res = w.id();
                    if wave32_halves {
                        let lid = w.id();
                        w.inst(
                            OP_LOAD,
                            &[t_u32, lid, sg_local_id_var.expect("sg_local_id_var")],
                        );
                        let half = w.id();
                        w.inst(OP_BITWISE_AND, &[t_u32, half, lid, const_u32[&32]]);
                        let odd = w.id();
                        w.inst(OP_I_NOT_EQUAL, &[t_bool, odd, half, c_zero]);
                        let ballot = w.id();
                        w.inst(
                            OP_GROUP_NON_UNIFORM_BALLOT,
                            &[t_uvec4, ballot, c_scope_subgroup, val_map[pred]],
                        );
                        let (lo, hi) = (w.id(), w.id());
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, lo, ballot, 0]);
                        w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, hi, ballot, 1]);
                        let own = w.id();
                        w.inst(OP_SELECT, &[t_u32, own, odd, hi, lo]);
                        w.inst(OP_I_NOT_EQUAL, &[t_bool, res, own, c_zero]);
                    } else {
                        w.inst(
                            OP_GROUP_NON_UNIFORM_ANY,
                            &[t_bool, res, c_scope_subgroup, val_map[pred]],
                        );
                    }
                    val_map.insert(inst.id, res);
                }
                SsaOp::Alu { op, args } => {
                    let arg = |i: usize| val_map[&args[i]];
                    let rt = match inst.ty {
                        Ty::Bool => t_bool,
                        Ty::U32 => t_u32,
                        Ty::F32 => t_f32,
                        Ty::U64 => t_u64,
                        Ty::U32x4 => t_uvec4,
                    };
                    let res = w.id();
                    let lane64 = |w: &mut Writer| {
                        let li = w.id();
                        if let (true, Some(lvar)) = (stage.has_workgroup(), local_idx_var) {
                            let t = w.id();
                            w.inst(OP_LOAD, &[t_u32, t, lvar]);
                            let lanes = if wave32_halves { 31 } else { 63 };
                            w.inst(OP_BITWISE_AND, &[t_u32, li, t, const_u32[&lanes]]);
                        } else if module.stage_config.console_wave == 32 {
                            // Mask to 0..31 so console wave32 pixel/vertex shaders running
                            // on 64-lane host waves compute each half's own lane ID / mbcnt.
                            let t = w.id();
                            w.inst(OP_LOAD, &[t_u32, t, sg_local_id_var.unwrap()]);
                            w.inst(OP_BITWISE_AND, &[t_u32, li, t, const_u32[&31]]);
                        } else {
                            w.inst(OP_LOAD, &[t_u32, li, sg_local_id_var.unwrap()]);
                        }
                        li
                    };
                    match op {
                        AluOp::UMin | AluOp::UMax | AluOp::SMin | AluOp::SMax => {
                            let g = match op {
                                AluOp::UMin => GLSL_UMIN,
                                AluOp::UMax => GLSL_UMAX,
                                AluOp::SMin => GLSL_SMIN,
                                _ => GLSL_SMAX,
                            };
                            w.inst(OP_EXT_INST, &[rt, res, glsl_ext, g, arg(0), arg(1)]);
                        }
                        AluOp::UMulHi | AluOp::SMulHi => {
                            let conv = if *op == AluOp::UMulHi {
                                OP_U_CONVERT
                            } else {
                                OP_S_CONVERT
                            };
                            let a64 = w.id();
                            w.inst(conv, &[t_u64, a64, arg(0)]);
                            let b64 = w.id();
                            w.inst(conv, &[t_u64, b64, arg(1)]);
                            let p = w.id();
                            w.inst(OP_I_MUL, &[t_u64, p, a64, b64]);
                            let hi = w.id();
                            w.inst(OP_SHIFT_RIGHT_LOGICAL, &[t_u64, hi, p, c_32_u64]);
                            w.inst(OP_U_CONVERT, &[t_u32, res, hi]);
                        }
                        AluOp::BitCount => w.inst(OP_BIT_COUNT, &[rt, res, arg(0)]),
                        AluOp::BitReverse => w.inst(OP_BIT_REVERSE, &[rt, res, arg(0)]),
                        AluOp::FindLsb | AluOp::FindUMsb | AluOp::FindSMsb => {
                            let g = match op {
                                AluOp::FindLsb => GLSL_FIND_ILSB,
                                AluOp::FindUMsb => GLSL_FIND_UMSB,
                                _ => GLSL_FIND_SMSB,
                            };
                            w.inst(OP_EXT_INST, &[rt, res, glsl_ext, g, arg(0)]);
                        }
                        AluOp::BitFieldInsert => w.inst(
                            OP_BIT_FIELD_INSERT,
                            &[rt, res, arg(0), arg(1), arg(2), arg(3)],
                        ),
                        AluOp::Not | AluOp::Not64 => w.inst(OP_NOT, &[rt, res, arg(0)]),
                        AluOp::Shl64 => w.inst(OP_SHIFT_LEFT_LOGICAL, &[rt, res, arg(0), arg(1)]),
                        AluOp::Lshr64 => w.inst(OP_SHIFT_RIGHT_LOGICAL, &[rt, res, arg(0), arg(1)]),
                        AluOp::Ashr64 => {
                            w.inst(OP_SHIFT_RIGHT_ARITHMETIC, &[rt, res, arg(0), arg(1)])
                        }
                        AluOp::Or64 => w.inst(OP_BITWISE_OR, &[rt, res, arg(0), arg(1)]),
                        AluOp::Xor64 => w.inst(OP_BITWISE_XOR, &[rt, res, arg(0), arg(1)]),
                        AluOp::And64 => w.inst(OP_BITWISE_AND, &[rt, res, arg(0), arg(1)]),
                        AluOp::Sub64 => w.inst(OP_I_SUB, &[rt, res, arg(0), arg(1)]),
                        AluOp::Add64 => w.inst(OP_I_ADD, &[rt, res, arg(0), arg(1)]),
                        AluOp::Mul64 => w.inst(OP_I_MUL, &[rt, res, arg(0), arg(1)]),
                        AluOp::SExt64 => w.inst(OP_S_CONVERT, &[rt, res, arg(0)]),
                        AluOp::UConvert64 => w.inst(OP_U_CONVERT, &[rt, res, arg(0)]),
                        AluOp::ULt64 => w.inst(OP_U_LESS_THAN, &[rt, res, arg(0), arg(1)]),
                        AluOp::SLt64 => w.inst(OP_S_LESS_THAN, &[rt, res, arg(0), arg(1)]),
                        AluOp::Eq64 => w.inst(OP_I_EQUAL, &[rt, res, arg(0), arg(1)]),
                        AluOp::Sin | AluOp::Cos | AluOp::Trunc | AluOp::Ceil | AluOp::Abs => {
                            let g = match op {
                                AluOp::Sin => GLSL_SIN,
                                AluOp::Cos => GLSL_COS,
                                AluOp::Trunc => GLSL_TRUNC,
                                AluOp::Ceil => GLSL_CEIL,
                                _ => GLSL_FABS,
                            };
                            w.inst(OP_EXT_INST, &[rt, res, glsl_ext, g, arg(0)]);
                        }
                        AluOp::Neg => w.inst(OP_F_NEGATE, &[rt, res, arg(0)]),
                        AluOp::QuantizeF16 => {
                            w.inst(OP_QUANTIZE_TO_F16, &[rt, res, arg(0)]);
                        }
                        AluOp::PackSnorm2x16 | AluOp::PackUnorm2x16 => {
                            let pair = w.id();
                            w.inst(OP_COMPOSITE_CONSTRUCT, &[t_v2f, pair, arg(0), arg(1)]);
                            let pack = if *op == AluOp::PackSnorm2x16 {
                                GLSL_PACK_SNORM_2X16
                            } else {
                                GLSL_PACK_UNORM_2X16
                            };
                            w.inst(OP_EXT_INST, &[rt, res, glsl_ext, pack, pair]);
                        }
                        AluOp::Ldexp => w.inst(
                            OP_EXT_INST,
                            &[rt, res, glsl_ext, GLSL_LDEXP, arg(0), arg(1)],
                        ),
                        AluOp::FDiv => w.inst(OP_F_DIV, &[rt, res, arg(0), arg(1)]),
                        AluOp::IsNan => w.inst(OP_IS_NAN, &[rt, res, arg(0)]),
                        AluOp::IsInf => w.inst(OP_IS_INF, &[rt, res, arg(0)]),
                        AluOp::LaneId64 => {
                            let li = lane64(&mut w);
                            w.inst(OP_BITWISE_OR, &[rt, res, li, c_zero]);
                        }
                        AluOp::SubgroupLane => {
                            w.inst(OP_LOAD, &[t_u32, res, sg_local_id_var.unwrap()]);
                        }
                        AluOp::LaneBit => {
                            let li = lane64(&mut w);
                            let sh = w.id();
                            w.inst(OP_SHIFT_RIGHT_LOGICAL, &[t_u64, sh, arg(0), li]);
                            let lo = w.id();
                            w.inst(OP_U_CONVERT, &[t_u32, lo, sh]);
                            let bit = w.id();
                            w.inst(OP_BITWISE_AND, &[t_u32, bit, lo, c_one]);
                            w.inst(OP_I_NOT_EQUAL, &[t_bool, res, bit, c_zero]);
                        }
                        AluOp::F64(prim) => {
                            let ids: Vec<u32> = (0..args.len()).map(arg).collect();
                            ext.f64_op(&mut w, glsl_ext, *prim, rt, res, &ids);
                        }
                        AluOp::Rmw { lds, kind, wide } => ext.call(
                            &mut w,
                            rt,
                            res,
                            (*lds, *kind, *wide),
                            [arg(0), arg(1), arg(2)],
                        ),
                        AluOp::ClockDevice => w.inst(OP_READ_CLOCK_KHR, &[t_u64, res, c_one]),
                        AluOp::ClockSubgroup => {
                            w.inst(OP_READ_CLOCK_KHR, &[t_u64, res, c_scope_subgroup])
                        }
                        AluOp::WaveReduce(kind) => {
                            use crate::alu::WaveReduceOp as R;
                            // OpGroupNonUniform{BitwiseOr, BitwiseAnd, UMin, UMax}
                            let code = match kind {
                                R::Or => 360,
                                R::And => 359,
                                R::MinU => 354,
                                R::MaxU => 357,
                            };
                            // GroupOperation Reduce = 0.
                            w.inst(code, &[t_u32, res, c_scope_subgroup, 0, arg(0)]);
                        }
                    }
                    val_map.insert(inst.id, res);
                }
                SsaOp::LdsAtomic {
                    op,
                    byte_addr,
                    val,
                    cmp,
                } => {
                    let lds = lds_var.unwrap();
                    let raw_idx = w.id();
                    w.inst(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[t_u32, raw_idx, val_map[byte_addr], c_two],
                    );
                    let dw_idx = if let Some(c_max) = c_lds_max_idx {
                        let clamped = w.id();
                        w.inst(
                            OP_EXT_INST,
                            &[t_u32, clamped, glsl_ext, GLSL_UMIN, raw_idx, c_max],
                        );
                        clamped
                    } else {
                        raw_idx
                    };
                    let ptr = w.id();
                    let dw_idx = lds_at(&mut w, t_u32, dw_idx, lds_base);
                    w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, ptr, lds, dw_idx]);
                    let res = w.id();
                    if *op == AtomicOp::CmpSwap {
                        let cmp_id = cmp.map_or(c_zero, |c| val_map[&c]);
                        w.inst(
                            OP_ATOMIC_COMPARE_EXCHANGE,
                            &[
                                t_u32,
                                res,
                                ptr,
                                c_scope_wg,
                                c_zero,
                                c_zero,
                                val_map[val],
                                cmp_id,
                            ],
                        );
                    } else if *op == AtomicOp::Sub {
                        // Avoid Workgroup OpAtomicISub (triggers NVIDIA compiler assert):
                        // two's-complement OpAtomicIAdd(ptr, 0 - val) is bit-exact for u32.
                        let neg = w.id();
                        w.inst(OP_I_SUB, &[t_u32, neg, c_zero, val_map[val]]);
                        w.inst(OP_ATOMIC_I_ADD, &[t_u32, res, ptr, c_scope_wg, c_zero, neg]);
                    } else {
                        let spv_op = match op {
                            AtomicOp::Swap => OP_ATOMIC_EXCHANGE,
                            AtomicOp::Add => OP_ATOMIC_I_ADD,
                            AtomicOp::Sub => unreachable!(),
                            AtomicOp::SMin => OP_ATOMIC_S_MIN,
                            AtomicOp::UMin => OP_ATOMIC_U_MIN,
                            AtomicOp::SMax => OP_ATOMIC_S_MAX,
                            AtomicOp::UMax => OP_ATOMIC_U_MAX,
                            AtomicOp::And => OP_ATOMIC_AND,
                            AtomicOp::Or => OP_ATOMIC_OR,
                            AtomicOp::Xor => OP_ATOMIC_XOR,
                            AtomicOp::CmpSwap => unreachable!(),
                        };
                        w.inst(spv_op, &[t_u32, res, ptr, c_scope_wg, c_zero, val_map[val]]);
                    }
                    val_map.insert(inst.id, res);
                }
                SsaOp::LdsAtomicAddU32 { byte_addr, val } => {
                    let lds = lds_var.unwrap();
                    let raw_idx = w.id();
                    w.inst(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[t_u32, raw_idx, val_map[byte_addr], c_two],
                    );
                    let dw_idx = if let Some(c_max) = c_lds_max_idx {
                        let clamped = w.id();
                        w.inst(
                            OP_EXT_INST,
                            &[t_u32, clamped, glsl_ext, GLSL_UMIN, raw_idx, c_max],
                        );
                        clamped
                    } else {
                        raw_idx
                    };
                    let ptr = w.id();
                    let dw_idx = lds_at(&mut w, t_u32, dw_idx, lds_base);
                    w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, ptr, lds, dw_idx]);
                    let res = w.id();
                    // Scope Workgroup, relaxed: DS atomics carry no ordering.
                    w.inst(
                        OP_ATOMIC_I_ADD,
                        &[t_u32, res, ptr, c_scope_wg, c_zero, val_map[val]],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::QuadBroadcast { val, lane } => {
                    let lane_id = const_u32[&u32::from(*lane)];
                    let raw = w.id();
                    w.inst(
                        OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                        &[t_u32, raw, c_scope_subgroup, val_map[val], lane_id],
                    );
                    let active_v4 = w.id();
                    w.inst(
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[t_uvec4, active_v4, c_scope_subgroup, c_true],
                    );
                    let active_lo = w.id();
                    w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, active_lo, active_v4, 0]);
                    let has_active = w.id();
                    w.inst(OP_I_NOT_EQUAL, &[t_bool, has_active, active_lo, c_zero]);
                    let res = w.id();
                    w.inst(OP_SELECT, &[t_u32, res, has_active, raw, val_map[val]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::QuadSwap { val, direction } => {
                    let dir_id = const_u32[&((*direction).min(2) as u32)];
                    let raw = w.id();
                    w.inst(
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[t_u32, raw, c_scope_subgroup, val_map[val], dir_id],
                    );
                    let active_v4 = w.id();
                    w.inst(
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[t_uvec4, active_v4, c_scope_subgroup, c_true],
                    );
                    let active_lo = w.id();
                    w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, active_lo, active_v4, 0]);
                    let has_active = w.id();
                    w.inst(OP_I_NOT_EQUAL, &[t_bool, has_active, active_lo, c_zero]);
                    let res = w.id();
                    w.inst(OP_SELECT, &[t_u32, res, has_active, raw, val_map[val]]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::WorkgroupBarrier => {
                    w.inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::MemoryBarrier { scope, semantics } => {
                    let c_scope = const_u32[scope];
                    let c_sem = const_u32[semantics];
                    w.inst(OP_MEMORY_BARRIER, &[c_scope, c_sem]);
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::CodeDword { table, index } => {
                    let var = code_tables
                        .iter()
                        .find(|t| t.0 == *table)
                        .expect("declared above")
                        .1;
                    let ptr = w.id();
                    w.inst(
                        OP_ACCESS_CHAIN,
                        &[t_ptr_func_u32.unwrap(), ptr, var, val_map[index]],
                    );
                    let res = w.id();
                    w.inst(OP_LOAD, &[t_u32, res, ptr]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::LdsLoadU32 { byte_addr } => {
                    let lds = lds_var.unwrap();
                    let raw_idx = w.id();
                    w.inst(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[t_u32, raw_idx, val_map[byte_addr], c_two],
                    );
                    let dw_idx = if let Some(c_max) = c_lds_max_idx {
                        let clamped = w.id();
                        w.inst(
                            OP_EXT_INST,
                            &[t_u32, clamped, glsl_ext, GLSL_UMIN, raw_idx, c_max],
                        );
                        clamped
                    } else {
                        raw_idx
                    };
                    let ptr = w.id();
                    let dw_idx = lds_at(&mut w, t_u32, dw_idx, lds_base);
                    w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, ptr, lds, dw_idx]);
                    let res = w.id();
                    w.inst(OP_LOAD, &[t_u32, res, ptr]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::LdsStoreU32 { byte_addr, val } => {
                    let lds = lds_var.unwrap();
                    let raw_idx = w.id();
                    w.inst(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[t_u32, raw_idx, val_map[byte_addr], c_two],
                    );
                    let dw_idx = if let Some(c_max) = c_lds_max_idx {
                        let clamped = w.id();
                        w.inst(
                            OP_EXT_INST,
                            &[t_u32, clamped, glsl_ext, GLSL_UMIN, raw_idx, c_max],
                        );
                        clamped
                    } else {
                        raw_idx
                    };
                    let ptr = w.id();
                    let dw_idx = lds_at(&mut w, t_u32, dw_idx, lds_base);
                    w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, ptr, lds, dw_idx]);
                    w.inst(OP_STORE, &[ptr, val_map[val]]);
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::BdaLoad {
                    addr,
                    byte_offset,
                    count,
                } => {
                    let ea = if *byte_offset == 0 {
                        val_map[addr]
                    } else {
                        let sum = w.id();
                        w.inst(
                            OP_I_ADD,
                            &[t_u64, sum, val_map[addr], const_u64[&(*byte_offset as u64)]],
                        );
                        sum
                    };
                    if let Some(v) = windows.as_ref().filter(|_| windowed.contains(&inst.id)) {
                        let res = v.read(&mut w, t_u32, t_u64, t_uvec4, ea, *count == 4);
                        val_map.insert(inst.id, res);
                    } else if *count == 4 {
                        let ptr = w.id();
                        w.inst(OP_CONVERT_U_TO_PTR, &[t_bda_uvec4_ptr, ptr, ea]);
                        let field_ptr = w.id();
                        w.inst(
                            OP_ACCESS_CHAIN,
                            &[t_bda_uvec4_field_ptr, field_ptr, ptr, c_zero],
                        );
                        let mut res = w.id();
                        w.inst(OP_LOAD, &[t_uvec4, res, field_ptr, MEM_ALIGNED, 16]);
                        if scalar_loads && module.scalar_loads.contains(&inst.id) {
                            let lane = res;
                            res = w.id();
                            w.inst(
                                OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                                &[t_uvec4, res, c_scope_subgroup, lane],
                            );
                        }
                        val_map.insert(inst.id, res);
                    } else {
                        let ptr = w.id();
                        w.inst(OP_CONVERT_U_TO_PTR, &[t_bda_u32_ptr, ptr, ea]);
                        let field_ptr = w.id();
                        w.inst(
                            OP_ACCESS_CHAIN,
                            &[t_bda_u32_field_ptr, field_ptr, ptr, c_zero],
                        );
                        let mut res = w.id();
                        w.inst(OP_LOAD, &[t_u32, res, field_ptr, MEM_ALIGNED, 4]);
                        if scalar_loads && module.scalar_loads.contains(&inst.id) {
                            let lane = res;
                            res = w.id();
                            w.inst(
                                OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                                &[t_u32, res, c_scope_subgroup, lane],
                            );
                        }
                        val_map.insert(inst.id, res);
                    }
                }
                SsaOp::ExtractLane(v, lane) => {
                    let res = w.id();
                    w.inst(
                        OP_COMPOSITE_EXTRACT,
                        &[t_u32, res, val_map[v], *lane as u32],
                    );
                    val_map.insert(inst.id, res);
                }
                SsaOp::BdaStore {
                    addr,
                    byte_offset,
                    values,
                } => {
                    let ea = if *byte_offset == 0 {
                        val_map[addr]
                    } else {
                        let sum = w.id();
                        w.inst(
                            OP_I_ADD,
                            &[t_u64, sum, val_map[addr], const_u64[&(*byte_offset as u64)]],
                        );
                        sum
                    };
                    if values.len() == 4 {
                        let vec = w.id();
                        w.inst(
                            OP_COMPOSITE_CONSTRUCT,
                            &[
                                t_uvec4,
                                vec,
                                val_map[&values[0]],
                                val_map[&values[1]],
                                val_map[&values[2]],
                                val_map[&values[3]],
                            ],
                        );
                        let ptr = w.id();
                        w.inst(OP_CONVERT_U_TO_PTR, &[t_bda_uvec4_ptr, ptr, ea]);
                        let field_ptr = w.id();
                        w.inst(
                            OP_ACCESS_CHAIN,
                            &[t_bda_uvec4_field_ptr, field_ptr, ptr, c_zero],
                        );
                        w.inst(OP_STORE, &[field_ptr, vec, MEM_ALIGNED, 16]);
                    } else {
                        for (lane, value) in values.iter().enumerate() {
                            let address = if lane == 0 {
                                ea
                            } else {
                                let sum = w.id();
                                w.inst(OP_I_ADD, &[t_u64, sum, ea, const_u64[&(lane as u64 * 4)]]);
                                sum
                            };
                            let ptr = w.id();
                            w.inst(OP_CONVERT_U_TO_PTR, &[t_bda_u32_ptr, ptr, address]);
                            let field_ptr = w.id();
                            w.inst(
                                OP_ACCESS_CHAIN,
                                &[t_bda_u32_field_ptr, field_ptr, ptr, c_zero],
                            );
                            w.inst(OP_STORE, &[field_ptr, val_map[value], MEM_ALIGNED, 4]);
                        }
                    }
                }
                SsaOp::BvhIntersectRay {
                    pointer,
                    desc,
                    t_max,
                    origin,
                    dir,
                    inv_dir,
                } => {
                    let bvh = bvh.as_ref().expect("declared for a module with a ray test");
                    let (node, kind) = bvh.node(
                        &mut w,
                        pointer.map(|v| val_map[&v]),
                        desc.map(|v| val_map[&v]),
                    );
                    let base = match bma_ids {
                        Some((lo, hi, counter)) => emit_bma_shortcut(
                            &mut w,
                            &BmaTypes {
                                t_bool,
                                t_u32,
                                t_u64,
                                t_uvec3,
                                t_bda_u32_ptr,
                                t_bda_u32_field_ptr,
                                const_u32: &const_u32,
                                const_u64: &const_u64,
                            },
                            &BmaIds {
                                spec_lo: lo,
                                spec_hi: hi,
                                counter,
                                global_id: global_id_var,
                                c_32_u64,
                            },
                            node,
                        ),
                        None => node,
                    };
                    if let Some(radv_ext) = radv_bvh64_ext {
                        let res = w.id();
                        w.inst(
                            OP_EXT_INST,
                            &[
                                t_uvec4,
                                res,
                                radv_ext,
                                crate::bvh::RADV_BVH64_OPCODE,
                                base,
                                val_map[t_max],
                                val_map[&origin[0]],
                                val_map[&origin[1]],
                                val_map[&origin[2]],
                                val_map[&inv_dir[0]],
                                val_map[&inv_dir[1]],
                                val_map[&inv_dir[2]],
                            ],
                        );
                        val_map.insert(inst.id, res);
                        continue;
                    }
                    let residency_blocks = bvh_page_dir_spec.map(|(plo, phi)| {
                        let guard_entry = w.id();
                        w.inst(OP_BRANCH, &[guard_entry]);
                        w.inst(OP_LABEL, &[guard_entry]);

                        let lo64 = w.id();
                        w.inst(OP_U_CONVERT, &[t_u64, lo64, plo]);
                        let hi64 = w.id();
                        w.inst(OP_U_CONVERT, &[t_u64, hi64, phi]);
                        let hi_sh = w.id();
                        w.inst(OP_SHIFT_LEFT_LOGICAL, &[t_u64, hi_sh, hi64, c_32_u64]);
                        let page_dir_base = w.id();
                        w.inst(OP_BITWISE_OR, &[t_u64, page_dir_base, lo64, hi_sh]);
                        let has_dir = w.id();
                        w.inst(
                            OP_I_NOT_EQUAL,
                            &[t_bool, has_dir, page_dir_base, const_u64[&0]],
                        );

                        let check_lbl = w.id();
                        let res_merge_lbl = w.id();
                        w.inst(OP_SELECTION_MERGE, &[res_merge_lbl, 0]);
                        w.inst(OP_BRANCH_CONDITIONAL, &[has_dir, check_lbl, res_merge_lbl]);

                        w.inst(OP_LABEL, &[check_lbl]);
                        let load_copy = |w: &mut Writer, addr: u32| -> u32 {
                            let page = w.id();
                            w.inst(
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[t_u64, page, addr, const_u64[&crate::bvh::BVH_PAGE_SHIFT]],
                            );
                            let byte_off = w.id();
                            w.inst(
                                OP_SHIFT_LEFT_LOGICAL,
                                &[t_u64, byte_off, page, const_u64[&2]],
                            );
                            let entry_ea = w.id();
                            w.inst(OP_I_ADD, &[t_u64, entry_ea, page_dir_base, byte_off]);
                            let p = w.id();
                            w.inst(OP_CONVERT_U_TO_PTR, &[t_bda_u32_ptr, p, entry_ea]);
                            let fp = w.id();
                            w.inst(OP_ACCESS_CHAIN, &[t_bda_u32_field_ptr, fp, p, c_zero]);
                            let copy = w.id();
                            w.inst(OP_LOAD, &[t_u32, copy, fp, MEM_ALIGNED, 4]);
                            let ok = w.id();
                            w.inst(OP_I_NOT_EQUAL, &[t_bool, ok, copy, c_zero]);
                            ok
                        };
                        // Head (0..64) and tail (64..128) page-directory residency checks.
                        let head_ok = load_copy(&mut w, base);
                        let tail_addr = w.id();
                        w.inst(
                            OP_I_ADD,
                            &[
                                t_u64,
                                tail_addr,
                                base,
                                const_u64[&crate::bvh::BVH_BOX32_TAIL_OFFSET],
                            ],
                        );
                        let tail_ok = load_copy(&mut w, tail_addr);
                        let both_ok = w.id();
                        w.inst(OP_LOGICAL_AND, &[t_bool, both_ok, head_ok, tail_ok]);
                        w.inst(OP_BRANCH, &[res_merge_lbl]);

                        w.inst(OP_LABEL, &[res_merge_lbl]);
                        let resident = w.id();
                        w.inst(
                            OP_PHI,
                            &[t_bool, resident, c_true, guard_entry, both_ok, check_lbl],
                        );

                        let hit_lbl = w.id();
                        let miss_lbl = w.id();
                        let merge_lbl = w.id();
                        w.inst(OP_SELECTION_MERGE, &[merge_lbl, 0]);
                        w.inst(OP_BRANCH_CONDITIONAL, &[resident, hit_lbl, miss_lbl]);
                        w.inst(OP_LABEL, &[hit_lbl]);
                        (hit_lbl, miss_lbl, merge_lbl)
                    });
                    let [o, d, inv] = [origin, dir, inv_dir].map(|v| {
                        let id = w.id();
                        let [x, y, z] = v.map(|v| val_map[&v]);
                        w.inst(OP_COMPOSITE_CONSTRUCT, &[t_v3f, id, x, y, z]);
                        id
                    });
                    let hit_res = w.id();
                    w.inst(
                        OP_FUNCTION_CALL,
                        &[
                            t_uvec4,
                            hit_res,
                            bvh.function,
                            base,
                            kind,
                            val_map[&desc[1]],
                            val_map[t_max],
                            o,
                            d,
                            inv,
                        ],
                    );
                    let res = if let Some((hit_lbl, miss_lbl, merge_lbl)) = residency_blocks {
                        w.inst(OP_BRANCH, &[merge_lbl]);
                        w.inst(OP_LABEL, &[miss_lbl]);
                        let miss_res = w.id();
                        w.inst(
                            OP_COMPOSITE_CONSTRUCT,
                            &[
                                t_uvec4,
                                miss_res,
                                c_invalid_node,
                                c_invalid_node,
                                c_invalid_node,
                                c_invalid_node,
                            ],
                        );
                        w.inst(OP_BRANCH, &[merge_lbl]);
                        w.inst(OP_LABEL, &[merge_lbl]);
                        let merged = w.id();
                        w.inst(
                            OP_PHI,
                            &[t_uvec4, merged, hit_res, hit_lbl, miss_res, miss_lbl],
                        );
                        merged
                    } else {
                        hit_res
                    };
                    val_map.insert(inst.id, res);
                }
                SsaOp::WavePermute { op, value, aux } => {
                    use crate::wave_ops::LanePermuteOp;
                    let v = val_map[value];
                    let mut out_id: Option<u32> = None;
                    let res = w.id();
                    match op {
                        LanePermuteOp::ReadFirstLane if wave32_halves => {
                            // The first active lane of the reader's own half.
                            let lid = w.id();
                            w.inst(
                                OP_LOAD,
                                &[t_u32, lid, sg_local_id_var.expect("sg_local_id_var")],
                            );
                            let half = w.id();
                            w.inst(OP_BITWISE_AND, &[t_u32, half, lid, const_u32[&32]]);
                            let odd = w.id();
                            w.inst(OP_I_NOT_EQUAL, &[t_bool, odd, half, c_zero]);
                            let ballot = w.id();
                            w.inst(
                                OP_GROUP_NON_UNIFORM_BALLOT,
                                &[t_uvec4, ballot, c_scope_subgroup, c_true],
                            );
                            let (lo, hi) = (w.id(), w.id());
                            w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, lo, ballot, 0]);
                            w.inst(OP_COMPOSITE_EXTRACT, &[t_u32, hi, ballot, 1]);
                            let own = w.id();
                            w.inst(OP_SELECT, &[t_u32, own, odd, hi, lo]);
                            let first = w.id();
                            w.inst(OP_EXT_INST, &[t_u32, first, glsl_ext, GLSL_FIND_ILSB, own]);
                            let src = w.id();
                            w.inst(OP_BITWISE_OR, &[t_u32, src, half, first]);
                            w.inst(
                                OP_GROUP_NON_UNIFORM_SHUFFLE,
                                &[t_u32, res, c_scope_subgroup, v, src],
                            );
                        }
                        LanePermuteOp::ReadFirstLane => {
                            w.inst(
                                OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                                &[t_u32, res, c_scope_subgroup, v],
                            );
                        }
                        LanePermuteOp::ReadLane { lane } if wave32_halves => {
                            let lid = w.id();
                            w.inst(
                                OP_LOAD,
                                &[t_u32, lid, sg_local_id_var.expect("sg_local_id_var")],
                            );
                            let half = w.id();
                            w.inst(OP_BITWISE_AND, &[t_u32, half, lid, const_u32[&32]]);
                            let src = w.id();
                            w.inst(OP_BITWISE_OR, &[t_u32, src, half, const_u32[&(lane & 31)]]);
                            w.inst(
                                OP_GROUP_NON_UNIFORM_SHUFFLE,
                                &[t_u32, res, c_scope_subgroup, v, src],
                            );
                        }
                        LanePermuteOp::ReadLane { lane } => {
                            let l = const_u32[lane];
                            w.inst(
                                OP_GROUP_NON_UNIFORM_SHUFFLE,
                                &[t_u32, res, c_scope_subgroup, v, l],
                            );
                        }
                        LanePermuteOp::WriteLane { lane } => {
                            // Write scalar `aux` into `v` only in `lane`, preserving all other lanes.
                            let lid_var = sg_local_id_var.expect("sg_local_id_var");
                            let lid = w.id();
                            w.inst(OP_LOAD, &[t_u32, lid, lid_var]);
                            let is_target = w.id();
                            if wave32_halves {
                                let l = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, l, lid, const_u32[&31]]);
                                w.inst(
                                    OP_I_EQUAL,
                                    &[t_bool, is_target, l, const_u32[&(lane & 31)]],
                                );
                            } else {
                                w.inst(OP_I_EQUAL, &[t_bool, is_target, lid, const_u32[lane]]);
                            }
                            let scalar = aux.map_or(c_zero, |a| val_map[&a]);
                            w.inst(OP_SELECT, &[t_u32, res, is_target, scalar, v]);
                        }
                        LanePermuteOp::DsSwizzle { offset16 } => {
                            if (offset16 & 0x8000) != 0 {
                                // Quad-permute mode: src_lane = (lane & !3) | ((offset16 >> ((lane & 3) * 2)) & 3)
                                let lid_var = sg_local_id_var.expect("sg_local_id_var");
                                let lid = w.id();
                                w.inst(OP_LOAD, &[t_u32, lid, lid_var]);
                                let quad_base = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, quad_base, lid, const_u32[&!3u32]]);
                                let in_quad = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, in_quad, lid, const_u32[&3]]);
                                let shift = w.id();
                                w.inst(
                                    OP_SHIFT_LEFT_LOGICAL,
                                    &[t_u32, shift, in_quad, const_u32[&1]],
                                );
                                let shifted = w.id();
                                w.inst(
                                    OP_SHIFT_RIGHT_LOGICAL,
                                    &[t_u32, shifted, const_u32[&u32::from(*offset16)], shift],
                                );
                                let pick = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, pick, shifted, const_u32[&3]]);
                                let src_lane = w.id();
                                w.inst(OP_BITWISE_OR, &[t_u32, src_lane, quad_base, pick]);
                                w.inst(
                                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                                    &[t_u32, res, c_scope_subgroup, v, src_lane],
                                );
                            } else {
                                let and_mask = u32::from(offset16 & 0x1F);
                                let or_mask = u32::from((offset16 >> 5) & 0x1F);
                                let xor_mask = u32::from((offset16 >> 10) & 0x1F);
                                if and_mask == 0x1F && or_mask == 0 {
                                    w.inst(
                                        OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
                                        &[t_u32, res, c_scope_subgroup, v, const_u32[&xor_mask]],
                                    );
                                } else {
                                    // Full bit-mask mode: half | ((((lane & 31) & and_mask) | or_mask) ^ xor_mask)
                                    let lid_var = sg_local_id_var.expect("sg_local_id_var");
                                    let lid = w.id();
                                    w.inst(OP_LOAD, &[t_u32, lid, lid_var]);
                                    let half = w.id();
                                    w.inst(OP_BITWISE_AND, &[t_u32, half, lid, const_u32[&!31u32]]);
                                    let low = w.id();
                                    w.inst(
                                        OP_BITWISE_AND,
                                        &[t_u32, low, lid, const_u32[&and_mask]],
                                    );
                                    let ored = w.id();
                                    w.inst(OP_BITWISE_OR, &[t_u32, ored, low, const_u32[&or_mask]]);
                                    let xored = w.id();
                                    w.inst(
                                        OP_BITWISE_XOR,
                                        &[t_u32, xored, ored, const_u32[&xor_mask]],
                                    );
                                    let src_lane = w.id();
                                    w.inst(OP_BITWISE_OR, &[t_u32, src_lane, half, xored]);
                                    w.inst(
                                        OP_GROUP_NON_UNIFORM_SHUFFLE,
                                        &[t_u32, res, c_scope_subgroup, v, src_lane],
                                    );
                                }
                            }
                        }
                        LanePermuteOp::DsBpermute => {
                            // `aux` is a byte address (lane_id * 4); convert to lane index via >> 2.
                            let addr_bytes = aux.map_or(c_zero, |a| val_map[&a]);
                            let lane_idx = w.id();
                            w.inst(
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[t_u32, lane_idx, addr_bytes, const_u32[&2]],
                            );
                            // Console wave32: lane `& 31` of the reader's own half.
                            let lane_idx = match (wave32_halves, sg_local_id_var) {
                                (true, Some(lid_var)) => {
                                    let lid = w.id();
                                    w.inst(OP_LOAD, &[t_u32, lid, lid_var]);
                                    let half = w.id();
                                    w.inst(OP_BITWISE_AND, &[t_u32, half, lid, const_u32[&32]]);
                                    let l = w.id();
                                    w.inst(OP_BITWISE_AND, &[t_u32, l, lane_idx, const_u32[&31]]);
                                    let src = w.id();
                                    w.inst(OP_BITWISE_OR, &[t_u32, src, half, l]);
                                    src
                                }
                                _ => lane_idx,
                            };
                            if let (Some(wlds), Some(lvar)) = (wave_lds_var, local_idx_var) {
                                // Wave64-on-Wave32 LDS cross-half bridge
                                let li = w.id();
                                w.inst(OP_LOAD, &[t_u32, li, lvar]);
                                let my_slot = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, my_slot, li, const_u32[&63]]);
                                let wptr = w.id();
                                w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, wptr, wlds, my_slot]);
                                w.inst(OP_STORE, &[wptr, v]);
                                w.inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
                                let src_slot = w.id();
                                w.inst(
                                    OP_BITWISE_AND,
                                    &[t_u32, src_slot, lane_idx, const_u32[&63]],
                                );
                                let rptr = w.id();
                                w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, rptr, wlds, src_slot]);
                                w.inst(OP_LOAD, &[t_u32, res, rptr]);
                                w.inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
                            } else {
                                w.inst(
                                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                                    &[t_u32, res, c_scope_subgroup, v, lane_idx],
                                );
                            }
                        }
                        LanePermuteOp::PermLane16 { .. } | LanePermuteOp::PermLaneX16 { .. } => {
                            let cross = matches!(op, LanePermuteOp::PermLaneX16 { .. });
                            let lid_var = sg_local_id_var.expect("sg_local_id_var");
                            let lid = w.id();
                            w.inst(OP_LOAD, &[t_u32, lid, lid_var]);
                            let row = w.id();
                            w.inst(OP_BITWISE_AND, &[t_u32, row, lid, const_u32[&!15u32]]);
                            let src_row = if cross {
                                let sr = w.id();
                                w.inst(OP_BITWISE_XOR, &[t_u32, sr, row, const_u32[&16]]);
                                sr
                            } else {
                                row
                            };
                            let in_row = w.id();
                            w.inst(OP_BITWISE_AND, &[t_u32, in_row, lid, const_u32[&7]]);
                            let shift = w.id();
                            w.inst(
                                OP_SHIFT_LEFT_LOGICAL,
                                &[t_u32, shift, in_row, const_u32[&2]],
                            );
                            let sel = aux.map_or(c_zero, |a| val_map[&a]);
                            let shifted = w.id();
                            w.inst(OP_SHIFT_RIGHT_LOGICAL, &[t_u32, shifted, sel, shift]);
                            let pick = w.id();
                            w.inst(OP_BITWISE_AND, &[t_u32, pick, shifted, const_u32[&15]]);
                            let src_lane = w.id();
                            w.inst(OP_BITWISE_OR, &[t_u32, src_lane, src_row, pick]);
                            if cross && let (Some(wlds), Some(lvar)) = (wave_lds_var, local_idx_var)
                            {
                                let li = w.id();
                                w.inst(OP_LOAD, &[t_u32, li, lvar]);
                                let my_slot = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, my_slot, li, const_u32[&63]]);
                                let wptr = w.id();
                                w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, wptr, wlds, my_slot]);
                                w.inst(OP_STORE, &[wptr, v]);
                                w.inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
                                let src_slot = w.id();
                                w.inst(
                                    OP_BITWISE_AND,
                                    &[t_u32, src_slot, src_lane, const_u32[&63]],
                                );
                                let rptr = w.id();
                                w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, rptr, wlds, src_slot]);
                                w.inst(OP_LOAD, &[t_u32, res, rptr]);
                                w.inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
                            } else {
                                w.inst(
                                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                                    &[t_u32, res, c_scope_subgroup, v, src_lane],
                                );
                            }
                        }
                        LanePermuteOp::DsPermute => {
                            // Forward scatter: lane `self` writes `v` to `dst_lane`,
                            // then reads its own slot (`my_slot`).
                            let lane_idx = aux.map_or(c_zero, |a| val_map[&a]);
                            if let (Some(wlds), Some(lvar)) = (wave_lds_var, local_idx_var) {
                                let li = w.id();
                                w.inst(OP_LOAD, &[t_u32, li, lvar]);
                                let my_slot = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, my_slot, li, const_u32[&63]]);
                                let dst_slot = if wave32_halves {
                                    let half = w.id();
                                    w.inst(OP_BITWISE_AND, &[t_u32, half, my_slot, const_u32[&32]]);
                                    let l = w.id();
                                    w.inst(OP_BITWISE_AND, &[t_u32, l, lane_idx, const_u32[&31]]);
                                    let s = w.id();
                                    w.inst(OP_BITWISE_OR, &[t_u32, s, half, l]);
                                    s
                                } else {
                                    let s = w.id();
                                    w.inst(OP_BITWISE_AND, &[t_u32, s, lane_idx, const_u32[&63]]);
                                    s
                                };
                                let wptr = w.id();
                                w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, wptr, wlds, dst_slot]);
                                w.inst(OP_STORE, &[wptr, v]);
                                w.inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
                                let rptr = w.id();
                                w.inst(OP_ACCESS_CHAIN, &[t_ptr_wg_u32, rptr, wlds, my_slot]);
                                w.inst(OP_LOAD, &[t_u32, res, rptr]);
                                w.inst(OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_sem_wg]);
                            } else {
                                // Non-compute / LDS-free exact forward scatter via
                                // subgroup shuffles (zero barriers, cannot deadlock):
                                // each lane checks which sender targeted `my_lane`.
                                // Respects RDNA2 32-lane halves when wave32.
                                let lid = w.id();
                                w.inst(
                                    OP_LOAD,
                                    &[t_u32, lid, sg_local_id_var.expect("sg_local_id_var")],
                                );
                                // Each 32-lane half on its own, in a wave64
                                // too.
                                let half = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, half, lid, const_u32[&32]]);
                                let my_lane = lid;
                                let l_dst = w.id();
                                w.inst(OP_BITWISE_AND, &[t_u32, l_dst, lane_idx, const_u32[&31]]);
                                let dst_lane = w.id();
                                w.inst(OP_BITWISE_OR, &[t_u32, dst_lane, half, l_dst]);
                                let mut acc = c_zero;
                                for k in 0..32 {
                                    let src_lane = w.id();
                                    w.inst(OP_BITWISE_OR, &[t_u32, src_lane, half, const_u32[&k]]);
                                    let src_dst = w.id();
                                    w.inst(
                                        OP_GROUP_NON_UNIFORM_SHUFFLE,
                                        &[t_u32, src_dst, c_scope_subgroup, dst_lane, src_lane],
                                    );
                                    let src_val = w.id();
                                    w.inst(
                                        OP_GROUP_NON_UNIFORM_SHUFFLE,
                                        &[t_u32, src_val, c_scope_subgroup, v, src_lane],
                                    );
                                    let hit = w.id();
                                    w.inst(OP_I_EQUAL, &[t_bool, hit, src_dst, my_lane]);
                                    let next = w.id();
                                    w.inst(OP_SELECT, &[t_u32, next, hit, src_val, acc]);
                                    acc = next;
                                }
                                out_id = Some(acc);
                            }
                        }
                    }
                    val_map.insert(inst.id, out_id.unwrap_or(res));
                }
                SsaOp::SpillLoad { slot } => {
                    let res = w.id();
                    if let (
                        Some((slo, shi)),
                        crate::spill::SpillBacking::BdaScratch { bytes_per_lane },
                    ) = (scratch_spec_ids, module.spill_backing)
                    {
                        let lo64 = w.id();
                        w.inst(OP_U_CONVERT, &[t_u64, lo64, slo]);
                        let hi64 = w.id();
                        w.inst(OP_U_CONVERT, &[t_u64, hi64, shi]);
                        let hi_sh = w.id();
                        w.inst(OP_SHIFT_LEFT_LOGICAL, &[t_u64, hi_sh, hi64, c_32_u64]);
                        let base = w.id();
                        w.inst(OP_BITWISE_OR, &[t_u64, base, lo64, hi_sh]);
                        let li = w.id();
                        w.inst(OP_LOAD, &[t_u32, li, local_idx_var.unwrap()]);
                        let li64 = w.id();
                        w.inst(OP_U_CONVERT, &[t_u64, li64, li]);
                        let lane_off = w.id();
                        w.inst(
                            OP_I_MUL,
                            &[t_u64, lane_off, li64, const_u64[&u64::from(bytes_per_lane)]],
                        );
                        let lane_base = w.id();
                        w.inst(OP_I_ADD, &[t_u64, lane_base, base, lane_off]);
                        let ea = w.id();
                        w.inst(
                            OP_I_ADD,
                            &[t_u64, ea, lane_base, const_u64[&(u64::from(*slot) * 4)]],
                        );
                        let p = w.id();
                        w.inst(OP_CONVERT_U_TO_PTR, &[t_bda_u32_ptr, p, ea]);
                        let fp = w.id();
                        w.inst(OP_ACCESS_CHAIN, &[t_bda_u32_field_ptr, fp, p, c_zero]);
                        w.inst(OP_LOAD, &[t_u32, res, fp, MEM_ALIGNED, 4]);
                    } else {
                        let sv = spill_var.expect("spill_var must exist for SpillLoad");
                        let t_ptr_el = t_ptr_func_u32.expect("t_ptr_func_u32");
                        let ptr = w.id();
                        w.inst(OP_ACCESS_CHAIN, &[t_ptr_el, ptr, sv, const_u32[slot]]);
                        w.inst(OP_LOAD, &[t_u32, res, ptr]);
                    }
                    val_map.insert(inst.id, res);
                }
                SsaOp::SpillStore { slot, val } => {
                    if let (
                        Some((slo, shi)),
                        crate::spill::SpillBacking::BdaScratch { bytes_per_lane },
                    ) = (scratch_spec_ids, module.spill_backing)
                    {
                        let lo64 = w.id();
                        w.inst(OP_U_CONVERT, &[t_u64, lo64, slo]);
                        let hi64 = w.id();
                        w.inst(OP_U_CONVERT, &[t_u64, hi64, shi]);
                        let hi_sh = w.id();
                        w.inst(OP_SHIFT_LEFT_LOGICAL, &[t_u64, hi_sh, hi64, c_32_u64]);
                        let base = w.id();
                        w.inst(OP_BITWISE_OR, &[t_u64, base, lo64, hi_sh]);
                        let li = w.id();
                        w.inst(OP_LOAD, &[t_u32, li, local_idx_var.unwrap()]);
                        let li64 = w.id();
                        w.inst(OP_U_CONVERT, &[t_u64, li64, li]);
                        let lane_off = w.id();
                        w.inst(
                            OP_I_MUL,
                            &[t_u64, lane_off, li64, const_u64[&u64::from(bytes_per_lane)]],
                        );
                        let lane_base = w.id();
                        w.inst(OP_I_ADD, &[t_u64, lane_base, base, lane_off]);
                        let ea = w.id();
                        w.inst(
                            OP_I_ADD,
                            &[t_u64, ea, lane_base, const_u64[&(u64::from(*slot) * 4)]],
                        );
                        let p = w.id();
                        w.inst(OP_CONVERT_U_TO_PTR, &[t_bda_u32_ptr, p, ea]);
                        let fp = w.id();
                        w.inst(OP_ACCESS_CHAIN, &[t_bda_u32_field_ptr, fp, p, c_zero]);
                        w.inst(OP_STORE, &[fp, val_map[val], MEM_ALIGNED, 4]);
                    } else {
                        let sv = spill_var.expect("spill_var must exist for SpillStore");
                        let t_ptr_el = t_ptr_func_u32.expect("t_ptr_func_u32");
                        let ptr = w.id();
                        w.inst(OP_ACCESS_CHAIN, &[t_ptr_el, ptr, sv, const_u32[slot]]);
                        w.inst(OP_STORE, &[ptr, val_map[val]]);
                    }
                    val_map.insert(inst.id, c_zero);
                }
                SsaOp::LocalLoad { slot } => {
                    let (ty, var) = local_var_ids[*slot as usize];
                    let val_ty = match ty {
                        Ty::Bool => t_bool,
                        Ty::U32 => t_u32,
                        other => panic!("unsupported local_vars type: {other:?}"),
                    };
                    let res = w.id();
                    w.inst(OP_LOAD, &[val_ty, res, var]);
                    val_map.insert(inst.id, res);
                }
                SsaOp::LocalStore { slot, val } => {
                    let (_, var) = local_var_ids[*slot as usize];
                    w.inst(OP_STORE, &[var, val_map[val]]);
                    val_map.insert(inst.id, c_zero);
                }
            }
        }

        // Emit block terminator
        match &block.term {
            Terminator::Return => match prim.task_counts {
                // A task shader ends by launching its mesh groups.
                Some(vars) => {
                    let counts = vars.map(|var| {
                        let v = w.id();
                        w.inst(OP_LOAD, &[t_u32, v, var]);
                        v
                    });
                    w.inst(OP_EMIT_MESH_TASKS_EXT, &counts);
                }
                None => w.inst(OP_RETURN, &[]),
            },
            Terminator::Branch(target) => w.inst(OP_BRANCH, &[block_labels[*target]]),
            Terminator::BranchCond {
                cond,
                true_block,
                false_block,
                merge_block,
            } => {
                let mut cond = val_map[cond];
                if let Some(asks) = asks
                    && module.blocks[*true_block]
                        .insts
                        .iter()
                        .any(|i| !i.dead && module.is_request(i))
                {
                    let both = w.id();
                    w.inst(OP_LOGICAL_AND, &[t_bool, both, cond, asks]);
                    cond = both;
                }
                w.inst(OP_SELECTION_MERGE, &[block_labels[*merge_block], 0]);
                w.inst(
                    OP_BRANCH_CONDITIONAL,
                    &[cond, block_labels[*true_block], block_labels[*false_block]],
                );
            }
            Terminator::Loop {
                cond,
                body,
                merge,
                continue_block,
            } => {
                let guarded = cond.map(|c| guard_loop_cond(&mut w, val_map[&c], None));
                w.inst(
                    OP_LOOP_MERGE,
                    &[block_labels[*merge], block_labels[*continue_block], 0],
                );
                match guarded {
                    Some(c) => w.inst(
                        OP_BRANCH_CONDITIONAL,
                        &[c, block_labels[*body], block_labels[*merge]],
                    ),
                    None => w.inst(OP_BRANCH, &[block_labels[*body]]),
                }
            }
            Terminator::BackEdge { cond, header, exit } => match cond {
                Some(c) => {
                    let count_when = module
                        .state_machine_back_edge
                        .filter(|&(latch, _)| latch == bi)
                        .map(|(_, is_back)| val_map[&is_back]);
                    let c = if counted_back_edges.contains(&bi) {
                        val_map[c]
                    } else {
                        guard_loop_cond(&mut w, val_map[c], count_when)
                    };
                    w.inst(
                        OP_BRANCH_CONDITIONAL,
                        &[c, block_labels[*header], block_labels[*exit]],
                    )
                }
                None => w.inst(OP_BRANCH, &[block_labels[*header]]),
            },
            Terminator::Switch {
                selector,
                default,
                targets,
                merge_block,
            } => {
                w.inst(OP_SELECTION_MERGE, &[block_labels[*merge_block], 0]);
                let mut ops = Vec::with_capacity(2 + targets.len() * 2);
                ops.push(val_map[selector]);
                ops.push(block_labels[*default]);
                for &(lit, target_blk) in targets {
                    ops.push(lit);
                    ops.push(block_labels[target_blk]);
                }
                w.inst(OP_SWITCH, &ops);
            }
        }
    }

    for (word, val_id) in phi_patches {
        w.body[word] = val_map[&val_id];
    }
    for (word, pred_blk) in phi_label_patches {
        w.body[word] = exit_labels[pred_blk];
    }

    if !module.non_uniform_values.is_empty() || !non_uniform_spv_ids.is_empty() {
        let mut decorated_ids = non_uniform_spv_ids;
        for &val_id in &module.non_uniform_values {
            if module.const_u32.contains_key(&val_id) || module.const_f32.contains_key(&val_id) {
                continue;
            }
            if let Some(&spv_id) = val_map.get(&val_id) {
                decorated_ids.insert(spv_id);
            }
        }
        if !decorated_ids.is_empty() {
            let mut extra_decs = Vec::with_capacity(decorated_ids.len() * 3);
            let op_word = (3u32 << 16) | u32::from(OP_DECORATE);
            for spv_id in decorated_ids {
                extra_decs.push(op_word);
                extra_decs.push(spv_id);
                extra_decs.push(DEC_NON_UNIFORM);
            }
            w.body
                .splice(annotations_insert_pos..annotations_insert_pos, extra_decs);
        }
    }

    // Each operation rounds as the title's program has it. Without this the AMD
    // driver reassociates (`(a + b) - a` gave `b`), another way in each program:
    // positions of a surface drawn twice no longer match, which its depth test
    // asks for.
    if !w.exact.is_empty() {
        let op_word = (3u32 << 16) | u32::from(OP_DECORATE);
        let decs: Vec<u32> = std::mem::take(&mut w.exact)
            .into_iter()
            .flat_map(|id| [op_word, id, DEC_NO_CONTRACTION])
            .collect();
        w.body
            .splice(annotations_insert_pos..annotations_insert_pos, decs);
    }

    w.inst(OP_FUNCTION_END, &[]);

    if let (Some((fn_type, func)), Some(t_as), Some(t_ptr_rq)) =
        (ray_query_fn, t_accel_struct, t_ptr_func_ray_query)
    {
        let types = [t_u64, t_u32, t_u32, t_v3f, t_f32, t_v3f, t_f32];
        let params = types.map(|ty| {
            let id = w.id();
            (ty, id)
        });
        let [scene, flags, mask, origin, t_min, dir, t_max] = params.map(|(_, id)| id);
        w.inst(OP_FUNCTION, &[t_f32, func, 0, fn_type]);
        for (ty, id) in params {
            w.inst(OP_FUNCTION_PARAMETER, &[ty, id]);
        }
        let [entry, valid, header, step, next, exit, hit, result, done] = [0; 9].map(|_| w.id());
        w.inst(OP_LABEL, &[entry]);
        let query = w.id();
        w.inst(OP_VARIABLE, &[t_ptr_rq, query, SC_FUNCTION]);
        let zero_u64 = w.id();
        w.inst(OP_U_CONVERT, &[t_u64, zero_u64, c_zero]);
        let is_null = w.id();
        w.inst(OP_I_EQUAL, &[t_bool, is_null, scene, zero_u64]);
        // Clamp negative non-NaN `t_min` to 0.0 while preserving NaN so invalid
        // rays remain rejected.
        let t_min_neg = w.id();
        w.inst(OP_F_ORD_LESS_THAN, &[t_bool, t_min_neg, t_min, c_fzero]);
        let safe_t_min = w.id();
        w.inst(OP_SELECT, &[t_f32, safe_t_min, t_min_neg, c_fzero, t_min]);
        // Ordered range check rejects NaN and inverted `t_min > t_max` (-0 == +0).
        let range_ok = w.id();
        w.inst(
            OP_F_ORD_LESS_THAN_EQUAL,
            &[t_bool, range_ok, safe_t_min, t_max],
        );
        let range_bad = w.id();
        w.inst(OP_LOGICAL_NOT, &[t_bool, range_bad, range_ok]);
        let skip_ray = w.id();
        w.inst(OP_LOGICAL_OR, &[t_bool, skip_ray, is_null, range_bad]);
        w.inst(OP_SELECTION_MERGE, &[done, 0]);
        w.inst(OP_BRANCH_CONDITIONAL, &[skip_ray, done, valid]);
        w.inst(OP_LABEL, &[valid]);
        let tlas = w.id();
        w.inst(
            OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR,
            &[t_as, tlas, scene],
        );
        // This helper only accepts committed triangle hits (`status == 1`), so
        // skip procedural primitives (`0x200`).
        let tri_flags = w.id();
        w.inst(OP_BITWISE_OR, &[t_u32, tri_flags, flags, const_u32[&0x200]]);
        w.inst(
            crate::rayquery::OP_RAY_QUERY_INITIALIZE_KHR,
            &[query, tlas, tri_flags, mask, origin, safe_t_min, dir, t_max],
        );
        w.inst(OP_BRANCH, &[header]);
        w.inst(OP_LABEL, &[header]);
        w.inst(OP_LOOP_MERGE, &[exit, next, 0]);
        w.inst(OP_BRANCH, &[step]);
        w.inst(OP_LABEL, &[step]);
        let proceed = w.id();
        w.inst(
            crate::rayquery::OP_RAY_QUERY_PROCEED_KHR,
            &[t_bool, proceed, query],
        );
        w.inst(OP_BRANCH_CONDITIONAL, &[proceed, next, exit]);
        w.inst(OP_LABEL, &[next]);
        w.inst(OP_BRANCH, &[header]);
        w.inst(OP_LABEL, &[exit]);
        let status = w.id();
        w.inst(
            crate::rayquery::OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
            &[t_u32, status, query, c_one],
        );
        let found = w.id();
        w.inst(OP_I_EQUAL, &[t_bool, found, status, c_one]);
        w.inst(OP_SELECTION_MERGE, &[result, 0]);
        w.inst(OP_BRANCH_CONDITIONAL, &[found, hit, result]);
        w.inst(OP_LABEL, &[hit]);
        let distance = w.id();
        w.inst(
            crate::rayquery::OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
            &[t_f32, distance, query, c_one],
        );
        w.inst(OP_BRANCH, &[result]);
        w.inst(OP_LABEL, &[result]);
        let t = w.id();
        w.inst(OP_PHI, &[t_f32, t, t_max, exit, distance, hit]);
        w.inst(OP_BRANCH, &[done]);
        w.inst(OP_LABEL, &[done]);
        let out_t = w.id();
        w.inst(OP_PHI, &[t_f32, out_t, t_max, entry, t, result]);
        w.inst(OP_RETURN_VALUE, &[out_t]);
        w.inst(OP_FUNCTION_END, &[]);
    }
    ext.functions(&mut w, c_two);
    if let Some(bvh) = &bvh {
        let from = w.exact.len();
        bvh.function(&mut w);
        // Two triangles that share an edge must round it alike, or a ray
        // passes between them.
        let op_word = (3u32 << 16) | u32::from(OP_DECORATE);
        let decs: Vec<u32> = w
            .exact
            .split_off(from)
            .into_iter()
            .flat_map(|id| [op_word, id, DEC_NO_CONTRACTION])
            .collect();
        w.body
            .splice(annotations_insert_pos..annotations_insert_pos, decs);
    }
    w.finish()
}

/// Reverse post-order from the entry block: every block after the blocks
/// that dominate it, as SPIR-V requires (a loop's merge after its latch).
/// Unreachable blocks follow.
fn block_order(module: &SsaModule) -> Vec<usize> {
    let n = module.blocks.len();
    let mut seen = vec![false; n];
    let mut post = Vec::with_capacity(n);
    // Each block's successors once: a state machine's switch has thousands
    // of cases, and rebuilding its list per edge was quadratic.
    let succs: Vec<Vec<usize>> = module.blocks.iter().map(|b| b.term.successors()).collect();
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    seen[0] = true;
    while let Some((b, i)) = stack.pop() {
        if let Some(&next) = succs[b].get(i) {
            stack.push((b, i + 1));
            if !seen[next] {
                seen[next] = true;
                stack.push((next, 0));
            }
        } else {
            post.push(b);
        }
    }
    post.reverse();
    post.extend((0..n).filter(|&b| !seen[b]));
    post
}

/// Type and variable ids the sampled-image accesses need.
struct ImgIds {
    t_img: [u32; 4],
    t_ptr_img: [u32; 4],
    t_sampled: [u32; 4],
    tex_vars: [Option<u32>; 4],
    /// Each class's array of the shared table, where the module reads it.
    shared_vars: [Option<u32>; 4],
    t_sampler: u32,
    t_ptr_sampler: u32,
    samp_var: Option<u32>,
}

impl ImgIds {
    /// The array the image of `slot` and class `di` is in.
    fn array(&self, di: usize, slot: u32) -> u32 {
        let vars = if slot & SHARED_SLOT != 0 {
            &self.shared_vars
        } else {
            &self.tex_vars
        };
        vars[di].expect("declared for the class in use")
    }
}

/// `textures*[slot]` of class `di` combined with `samplers[slot]`.
/// Deduplicates `OpAccessChain` + `OpLoad` of `samplers[slot]` within the current block
/// via `SamplerHandleCache`.
fn sampled_image(
    w: &mut Writer,
    ids: &ImgIds,
    di: usize,
    slot: u32,
    dyn_slot: Option<u32>,
    const_u32: &HashMap<u32, u32>,
    sampler_cache: &mut crate::compiler_fixes::SamplerHandleCache,
    mut non_uniform_out: Option<&mut std::collections::BTreeSet<u32>>,
    picked_sampler: Option<u32>,
) -> u32 {
    let own = slot & !SHARED_SLOT;
    let index = dyn_slot.unwrap_or(const_u32[&own]);
    // An image of the shared table is sampled with the sampler at its use's
    // own slot.
    let shared = slot != own;
    let sampler_index = picked_sampler.unwrap_or(if shared { const_u32[&own] } else { index });
    let pi = w.id();
    w.inst(
        OP_ACCESS_CHAIN,
        &[ids.t_ptr_img[di], pi, ids.array(di, slot), index],
    );
    let img = w.id();
    w.inst(OP_LOAD, &[ids.t_img[di], img, pi]);
    let mut load_sampler = |w: &mut Writer| {
        let ps = w.id();
        w.inst(
            OP_ACCESS_CHAIN,
            &[ids.t_ptr_sampler, ps, ids.samp_var.unwrap(), sampler_index],
        );
        let loaded = w.id();
        w.inst(OP_LOAD, &[ids.t_sampler, loaded, ps]);
        if let Some(nu) = non_uniform_out.as_deref_mut()
            && (!shared || picked_sampler.is_some())
        {
            nu.extend([ps, loaded]);
        }
        loaded
    };
    // A run-time slot's sampler is loaded each time (the cache keys slots).
    let smp = match dyn_slot {
        _ if picked_sampler.is_some() => load_sampler(w),
        Some(_) if !shared => load_sampler(w),
        _ => sampler_cache.get_or_insert_with(&[own, 0, 0, 0], || load_sampler(w)),
    };
    let si = w.id();
    w.inst(OP_SAMPLED_IMAGE, &[ids.t_sampled[di], si, img, smp]);
    if let Some(nu) = non_uniform_out {
        nu.extend([pi, img, si]);
    }
    si
}

/// Offset components a `ConstOffset` carries for image class `dim` (array
/// layers and cube faces take none; cube offsets are rejected before here).
fn const_offset_components(dim: ImageDim) -> usize {
    if dim == ImageDim::D3 { 3 } else { 2 }
}

/// Emits image instruction `op` whose image-operand mask (if any) sits at
/// `ops[mask_at]`, adding `ConstOffset const_off` when present. `ConstOffset`
/// (0x8) is above Bias/Lod/Grad, so its operand goes last.
fn image_inst(w: &mut Writer, op: u16, ops: &[u32], mask_at: usize, const_off: Option<u32>) {
    let Some(off) = const_off else {
        w.inst(op, ops);
        return;
    };
    let mut ops = ops.to_vec();
    if ops.len() > mask_at {
        ops[mask_at] |= IMG_OP_CONST_OFFSET;
    } else {
        ops.push(IMG_OP_CONST_OFFSET);
    }
    ops.push(off);
    w.inst(op, &ops);
}

/// Ids the sample modifiers ([`SampleExt`]) need.
struct ExtIds {
    t_uv2: u32,
    t_uvec3: u32,
    glsl_ext: u32,
    /// Bit offsets 0, 8 and 16 of the packed offset components.
    c_bits: [u32; 3],
    c_six: u32,
}

/// `(u, v, w)` with a packed `_o` texel offset applied: each signed 6-bit
/// component divided by the image size at the sampled level (`lod`, else
/// level 0). Vulkan allows non-constant offsets only on gathers, so the
/// offset is folded into the coordinates instead. `resolve_sample_offsets`
/// only leaves a dynamic offset on accesses that read level 0 alone (where
/// the fold is exact) and rejects cube offsets; constant offsets use the
/// `ConstOffset` image operand instead.
#[allow(clippy::too_many_arguments)]
fn sample_ext_coords(
    w: &mut Writer,
    c: &CoordIds,
    e: &ExtIds,
    ids: &ImgIds,
    di: usize,
    dim: ImageDim,
    si: u32,
    ext: &crate::ssa::SampleExt,
    lod: Option<u32>,
    implicit: bool,
    bias: Option<u32>,
    c_fzero: u32,
    mut uvw: [u32; 3],
    val_map: &HashMap<ValueId, u32>,
) -> (u32, u32, u32) {
    let Some(off) = ext.offset.filter(|_| dim != ImageDim::Cube) else {
        return (uvw[0], uvw[1], uvw[2]);
    };
    let off = val_map[&off];
    let img = w.id();
    w.inst(OP_IMAGE, &[ids.t_img[di], img, si]);
    let mut eff_lod = if implicit {
        Some(query_lod(w, c, dim, si, uvw[0], uvw))
    } else {
        lod
    };
    if let Some(b) = bias.or_else(|| ext.bias.map(|b| val_map[&b])) {
        eff_lod = Some(match eff_lod {
            Some(l) => {
                let sum = w.id();
                w.inst(OP_F_ADD, &[c.t_f32, sum, l, b]);
                sum
            }
            None => b,
        });
    }
    if let Some(min_lod) = ext.min_lod {
        let m = val_map[&min_lod];
        eff_lod = Some(match eff_lod {
            Some(l) => {
                let clamped = w.id();
                w.inst(
                    OP_EXT_INST,
                    &[c.t_f32, clamped, e.glsl_ext, GLSL_FMAX, l, m],
                );
                clamped
            }
            None => m,
        });
    }
    let level = match eff_lod {
        Some(l) => {
            let non_neg = w.id();
            w.inst(
                OP_EXT_INST,
                &[c.t_f32, non_neg, e.glsl_ext, GLSL_FMAX, l, c_fzero],
            );
            let u = w.id();
            w.inst(OP_CONVERT_F_TO_U, &[c.t_u32, u, non_neg]);
            u
        }
        None => c.c_u[0],
    };
    let t_size = if dim == ImageDim::D2 {
        e.t_uv2
    } else {
        e.t_uvec3
    };
    let size = w.id();
    w.inst(OP_IMAGE_QUERY_SIZE_LOD, &[t_size, size, img, level]);
    let comps = if dim == ImageDim::D3 { 3 } else { 2 };
    for (k, coord) in uvw.iter_mut().enumerate().take(comps) {
        let extent = w.id();
        w.inst(OP_COMPOSITE_EXTRACT, &[c.t_u32, extent, size, k as u32]);
        let fext = w.id();
        w.inst(OP_CONVERT_U_TO_F, &[c.t_f32, fext, extent]);
        let o = w.id();
        w.inst(
            OP_BIT_FIELD_S_EXTRACT,
            &[c.t_u32, o, off, e.c_bits[k], e.c_six],
        );
        let fo = w.id();
        w.inst(OP_CONVERT_S_TO_F, &[c.t_f32, fo, o]);
        let d = w.id();
        w.inst(OP_F_DIV, &[c.t_f32, d, fo, fext]);
        let sum = w.id();
        w.inst(OP_F_ADD, &[c.t_f32, sum, *coord, d]);
        *coord = sum;
    }
    let _ = e.glsl_ext;
    (uvw[0], uvw[1], uvw[2])
}

/// The derivative vector of class `dim` (2D and arrays: vec2, 3D: vec3).
fn grad_vec(w: &mut Writer, c: &CoordIds, dim: ImageDim, d: [u32; 3]) -> u32 {
    let id = w.id();
    if dim == ImageDim::D3 {
        w.inst(OP_COMPOSITE_CONSTRUCT, &[c.t_v3f, id, d[0], d[1], d[2]]);
    } else {
        w.inst(OP_COMPOSITE_CONSTRUCT, &[c.t_v2f, id, d[0], d[1]]);
    }
    id
}

/// The implicit LOD a pixel-shader sample would use (`OpImageQueryLod`,
/// component 0: the level accessed), for clamping it explicitly.
fn query_lod(
    w: &mut Writer,
    c: &CoordIds,
    dim: ImageDim,
    si: u32,
    coord: u32,
    uvw: [u32; 3],
) -> u32 {
    let qc = match dim {
        ImageDim::D2 | ImageDim::D2Array => {
            let id = w.id();
            w.inst(OP_COMPOSITE_CONSTRUCT, &[c.t_v2f, id, uvw[0], uvw[1]]);
            id
        }
        ImageDim::D3 => {
            let id = w.id();
            w.inst(
                OP_COMPOSITE_CONSTRUCT,
                &[c.t_v3f, id, uvw[0], uvw[1], uvw[2]],
            );
            id
        }
        ImageDim::Cube => cube_direction_of(w, c, coord),
    };
    let q = w.id();
    w.inst(OP_IMAGE_QUERY_LOD, &[c.t_v2f, q, si, qc]);
    let lod = w.id();
    w.inst(OP_COMPOSITE_EXTRACT, &[c.t_f32, lod, q, 0]);
    lod
}

/// The direction of a cube sample coordinate: a LOD query takes no layer.
fn cube_direction_of(w: &mut Writer, c: &CoordIds, coord: u32) -> u32 {
    let id = w.id();
    w.inst(OP_VECTOR_SHUFFLE, &[c.t_v3f, id, coord, coord, 0, 1, 2]);
    id
}

/// Types and constants the coordinate builders use.
struct CoordIds {
    t_f32: u32,
    t_u32: u32,
    t_bool: u32,
    t_v2f: u32,
    t_v3f: u32,
    t_v4f: u32,
    glsl_ext: u32,
    c_fzero: u32,
    c_half3: u32,
    c_ftwo: u32,
    c_fone: u32,
    c_fmone: u32,
    /// u32 constants 0, 1, 2, 3, 4, 5 and 7.
    c_u: [u32; 7],
}

/// The coordinate vector a sample of class `dim` takes from `(u, v, w)`.
///
/// A cube address on RDNA2 is face-relative: `s, t` in `[1, 2]` (the
/// `v_cubesc / |v_cubema| + 1.5` convention: `v_cubema` returns twice the
/// major axis) and the face id plus 8 times the cube of an array. SPIR-V
/// samples cubes by direction and layer, so the
/// direction is rebuilt from the face's (sc, tc, ma) assignment:
/// +X (-z, -y), -X (+z, -y), +Y (+x, +z), -Y (+x, -z), +Z (+x, -y), -Z (-x, -y).
fn sample_coord(w: &mut Writer, c: &CoordIds, dim: ImageDim, u: u32, v: u32, wc: u32) -> u32 {
    match dim {
        ImageDim::D2 => {
            let uv = w.id();
            w.inst(OP_COMPOSITE_CONSTRUCT, &[c.t_v2f, uv, u, v]);
            uv
        }
        ImageDim::D3 | ImageDim::D2Array => {
            let uvw = w.id();
            w.inst(OP_COMPOSITE_CONSTRUCT, &[c.t_v3f, uvw, u, v, wc]);
            uvw
        }
        ImageDim::Cube => {
            let unbias = |w: &mut Writer, x: u32| {
                let d = w.id();
                w.inst(OP_F_SUB, &[c.t_f32, d, x, c.c_half3]);
                let m = w.id();
                w.inst(OP_F_MUL, &[c.t_f32, m, d, c.c_ftwo]);
                m
            };
            let a = unbias(w, u);
            let b = unbias(w, v);
            let neg = |w: &mut Writer, x: u32| {
                let n = w.id();
                w.inst(OP_F_MUL, &[c.t_f32, n, x, c.c_fmone]);
                n
            };
            let na = neg(w, a);
            let nb = neg(w, b);
            // The console rounds the component to the nearest whole number.
            let round = w.id();
            w.inst(
                OP_EXT_INST,
                &[c.t_f32, round, c.glsl_ext, GLSL_ROUND_EVEN, wc],
            );
            let non_neg = w.id();
            w.inst(
                OP_EXT_INST,
                &[c.t_f32, non_neg, c.glsl_ext, GLSL_FMAX, round, c.c_fzero],
            );
            let fi = w.id();
            w.inst(OP_CONVERT_F_TO_U, &[c.t_u32, fi, non_neg]);
            let slice = w.id();
            w.inst(OP_SHIFT_RIGHT_LOGICAL, &[c.t_u32, slice, fi, c.c_u[3]]);
            let layer = w.id();
            w.inst(OP_CONVERT_U_TO_F, &[c.t_f32, layer, slice]);
            let face = w.id();
            w.inst(OP_BITWISE_AND, &[c.t_u32, face, fi, c.c_u[6]]);
            let is = |w: &mut Writer, k: usize| {
                let e = w.id();
                w.inst(OP_I_EQUAL, &[c.t_bool, e, face, c.c_u[k]]);
                e
            };
            let f: [u32; 6] = std::array::from_fn(|k| is(w, k));
            let sel = |w: &mut Writer, cond: u32, t: u32, e: u32| {
                let r = w.id();
                w.inst(OP_SELECT, &[c.t_f32, r, cond, t, e]);
                r
            };
            // x: +X 1, -X -1, -Z -a, else a.
            let x = sel(w, f[5], na, a);
            let x = sel(w, f[1], c.c_fmone, x);
            let x = sel(w, f[0], c.c_fone, x);
            // y: +Y 1, -Y -1, else -b.
            let y = sel(w, f[3], c.c_fmone, nb);
            let y = sel(w, f[2], c.c_fone, y);
            // z: +X -a, -X a, +Y b, -Y -b, +Z 1, -Z -1.
            let z = sel(w, f[4], c.c_fone, c.c_fmone);
            let z = sel(w, f[3], nb, z);
            let z = sel(w, f[2], b, z);
            let z = sel(w, f[1], a, z);
            let z = sel(w, f[0], na, z);
            let dir = w.id();
            w.inst(OP_COMPOSITE_CONSTRUCT, &[c.t_v4f, dir, x, y, z, layer]);
            dir
        }
    }
}

/// Type and constant ids [`emit_bma_shortcut`] needs.
struct BmaTypes<'a> {
    t_bool: u32,
    t_u32: u32,
    t_u64: u32,
    t_uvec3: u32,
    t_bda_u32_ptr: u32,
    t_bda_u32_field_ptr: u32,
    const_u32: &'a HashMap<u32, u32>,
    const_u64: &'a HashMap<u64, u32>,
}

struct BmaIds {
    spec_lo: u32,
    spec_hi: u32,
    counter: u32,
    global_id: u32,
    c_32_u64: u32,
}

/// BMA sampling and traversal shortcut around one box test (see
/// [`crate::bma`] for the algorithm and the table layout). Returns the node
/// address the box test uses.
///
/// Branch free, so it never splits the SSA block (phis and structured merges
/// stay valid): every load reads the table, the registered root's header or
/// the tested node, and masked-off writes go to the table's sink dword. A
/// table whose flags are 0 leaves `node` unchanged.
///
/// - Each test of the registered root advances the invocation's ray counter
///   (ray slot 0 = primary, 1.. = bounces).
/// - The tile's centre invocation (the sampling pixel) records, per ray slot
///   and depth, the first node of the root's structure it tests.
/// - Every other invocation testing the root, with a shortcut mapped for its
///   tile and ray slot from the same build generation, tests the shortcut
///   node instead (slot 0 only with `FLAG_PRIMARY`).
fn emit_bma_shortcut(w: &mut Writer, t: &BmaTypes<'_>, ids: &BmaIds, node: u32) -> u32 {
    use crate::bma::{FLAG_ENABLED, FLAG_PRIMARY, TABLE_HEADER_BYTES, hdr};
    let cu = |v: u32| t.const_u32[&v];
    let cl = |v: u64| t.const_u64[&v];
    let op = |w: &mut Writer, opc: u16, ty: u32, args: &[u32]| -> u32 {
        let id = w.id();
        let mut v = vec![ty, id];
        v.extend_from_slice(args);
        w.inst(opc, &v);
        id
    };
    let field_ptr = |w: &mut Writer, addr: u32| -> u32 {
        let p = op(w, OP_CONVERT_U_TO_PTR, t.t_bda_u32_ptr, &[addr]);
        op(w, OP_ACCESS_CHAIN, t.t_bda_u32_field_ptr, &[p, cu(0)])
    };
    let ld = |w: &mut Writer, addr: u32| -> u32 {
        let fp = field_ptr(w, addr);
        let id = w.id();
        w.inst(OP_LOAD, &[t.t_u32, id, fp, MEM_ALIGNED, 4]);
        id
    };
    let add64 = |w: &mut Writer, a: u32, b: u32| op(w, OP_I_ADD, t.t_u64, &[a, b]);
    let to64 = |w: &mut Writer, a: u32| op(w, OP_U_CONVERT, t.t_u64, &[a]);
    let join64 = |w: &mut Writer, lo: u32, hi: u32| {
        let l = op(w, OP_U_CONVERT, t.t_u64, &[lo]);
        let h = op(w, OP_U_CONVERT, t.t_u64, &[hi]);
        let hs = op(w, OP_SHIFT_LEFT_LOGICAL, t.t_u64, &[h, ids.c_32_u64]);
        op(w, OP_BITWISE_OR, t.t_u64, &[l, hs])
    };
    let and = |w: &mut Writer, a: u32, b: u32| op(w, OP_LOGICAL_AND, t.t_bool, &[a, b]);
    let ld_hdr = |w: &mut Writer, tbl: u32, off: u64| {
        let a = add64(w, tbl, cl(off));
        ld(w, a)
    };

    let tbl = join64(w, ids.spec_lo, ids.spec_hi);
    let sink = add64(w, tbl, cl(hdr::SINK));
    let flags = ld_hdr(w, tbl, hdr::FLAGS);
    let root_lo = ld_hdr(w, tbl, hdr::ROOT_LO);
    let root_hi = ld_hdr(w, tbl, hdr::ROOT_HI);
    let root = join64(w, root_lo, root_hi);
    let f_en = op(w, OP_BITWISE_AND, t.t_u32, &[flags, cu(FLAG_ENABLED)]);
    let en = op(w, OP_I_NOT_EQUAL, t.t_bool, &[f_en, cu(0)]);
    let at_root = op(w, OP_I_EQUAL, t.t_bool, &[node, root]);
    let is_root = and(w, en, at_root);

    // Ray slot: the counter after counting this root test, minus one.
    let r_old = op(w, OP_LOAD, t.t_u32, &[ids.counter]);
    let inc = op(w, OP_SELECT, t.t_u32, &[is_root, cu(1), cu(0)]);
    let r_new = op(w, OP_I_ADD, t.t_u32, &[r_old, inc]);
    w.inst(OP_STORE, &[ids.counter, r_new]);
    let rr = op(w, OP_I_SUB, t.t_u32, &[r_new, cu(1)]);

    // Tile of this invocation.
    let gid = op(w, OP_LOAD, t.t_uvec3, &[ids.global_id]);
    let gx = op(w, OP_COMPOSITE_EXTRACT, t.t_u32, &[gid, 0]);
    let gy = op(w, OP_COMPOSITE_EXTRACT, t.t_u32, &[gid, 1]);
    let shift = ld_hdr(w, tbl, hdr::TILE_SHIFT);
    let tx = op(w, OP_SHIFT_RIGHT_LOGICAL, t.t_u32, &[gx, shift]);
    let ty = op(w, OP_SHIFT_RIGHT_LOGICAL, t.t_u32, &[gy, shift]);
    let tiles_x = ld_hdr(w, tbl, hdr::TILES_X);
    let tiles_y = ld_hdr(w, tbl, hdr::TILES_Y);
    let rays = ld_hdr(w, tbl, hdr::RAYS);
    let depth = ld_hdr(w, tbl, hdr::DEPTH);
    let in_x = op(w, OP_U_LESS_THAN, t.t_bool, &[tx, tiles_x]);
    let in_y = op(w, OP_U_LESS_THAN, t.t_bool, &[ty, tiles_y]);
    let in_r = op(w, OP_U_LESS_THAN, t.t_bool, &[rr, rays]);
    let in_xy = and(w, in_x, in_y);
    let in_range = and(w, in_xy, in_r);
    let row = op(w, OP_I_MUL, t.t_u32, &[ty, tiles_x]);
    let tile = op(w, OP_I_ADD, t.t_u32, &[row, tx]);
    let tile_r = op(w, OP_I_MUL, t.t_u32, &[tile, rays]);
    let slot = op(w, OP_I_ADD, t.t_u32, &[tile_r, rr]);
    let edge = op(w, OP_SHIFT_LEFT_LOGICAL, t.t_u32, &[cu(1), shift]);
    let half = op(w, OP_SHIFT_RIGHT_LOGICAL, t.t_u32, &[edge, cu(1)]);
    let mask = op(w, OP_I_SUB, t.t_u32, &[edge, cu(1)]);
    let px = op(w, OP_BITWISE_AND, t.t_u32, &[gx, mask]);
    let py = op(w, OP_BITWISE_AND, t.t_u32, &[gy, mask]);
    let sx = op(w, OP_I_EQUAL, t.t_bool, &[px, half]);
    let sy = op(w, OP_I_EQUAL, t.t_bool, &[py, half]);
    let is_sample = and(w, sx, sy);

    // The root's header (build generation, size); the table when disabled.
    let tbl_hdr_end = add64(w, tbl, cl(TABLE_HEADER_BYTES));
    let hdr_base = op(w, OP_SELECT, t.t_u64, &[en, root, tbl_hdr_end]);
    let a = op(
        w,
        OP_I_SUB,
        t.t_u64,
        &[hdr_base, cl(crate::bma::BUILD_ID_BEFORE_ROOT)],
    );
    let cur_build = ld(w, a);
    let a = op(
        w,
        OP_I_SUB,
        t.t_u64,
        &[hdr_base, cl(crate::bma::SIZE_BEFORE_ROOT)],
    );
    let size = ld(w, a);
    let map_build = ld_hdr(w, tbl, hdr::MAP_BUILD);

    // Shortcut.
    let f_pri = op(w, OP_BITWISE_AND, t.t_u32, &[flags, cu(FLAG_PRIMARY)]);
    let pri_ok = op(w, OP_I_NOT_EQUAL, t.t_bool, &[f_pri, cu(0)]);
    let secondary = op(w, OP_U_GREATER_THAN, t.t_bool, &[rr, cu(0)]);
    let ray_ok = op(w, OP_LOGICAL_OR, t.t_bool, &[secondary, pri_ok]);
    let not_sample = op(w, OP_LOGICAL_NOT, t.t_bool, &[is_sample]);
    let e0 = and(w, is_root, in_range);
    let e1 = and(w, e0, not_sample);
    let ok_entry = and(w, e1, ray_ok);
    let slot4 = op(w, OP_I_MUL, t.t_u32, &[slot, cu(4)]);
    let slot4 = to64(w, slot4);
    let entries = add64(w, tbl, cl(TABLE_HEADER_BYTES));
    let entry_at = add64(w, entries, slot4);
    let entry_addr = op(w, OP_SELECT, t.t_u64, &[ok_entry, entry_at, sink]);
    let entry = ld(w, entry_addr);
    let has = op(w, OP_I_NOT_EQUAL, t.t_bool, &[entry, cu(0)]);
    let same_build = op(w, OP_I_EQUAL, t.t_bool, &[map_build, cur_build]);
    let u0 = and(w, ok_entry, has);
    let use_short = and(w, u0, same_build);
    let off = op(w, OP_I_SUB, t.t_u32, &[entry, cu(1)]);
    let off = to64(w, off);
    let short = add64(w, root, off);
    let eff = op(w, OP_SELECT, t.t_u64, &[use_short, short, node]);

    // Sampling: the first node tested per (tile, ray slot, depth).
    let ge_root = op(w, OP_U_GREATER_THAN_EQUAL, t.t_bool, &[eff, root]);
    let base = op(w, OP_I_SUB, t.t_u64, &[root, cl(TABLE_HEADER_BYTES)]);
    let size = to64(w, size);
    let end = add64(w, base, size);
    let lt_end = op(w, OP_U_LESS_THAN, t.t_bool, &[eff, end]);
    let t0 = and(w, en, ge_root);
    let in_tree = and(w, t0, lt_end);
    let d_at = add64(w, eff, cl(crate::bvh::Box32Meta::DEPTH_OFFSET as u64));
    let d_addr = op(w, OP_SELECT, t.t_u64, &[in_tree, d_at, sink]);
    let d_word = ld(w, d_addr);
    let d = op(w, OP_BITWISE_AND, t.t_u32, &[d_word, cu(0xffff)]);
    let in_d = op(w, OP_U_LESS_THAN, t.t_bool, &[d, depth]);
    let r0 = and(w, in_tree, is_sample);
    let r1 = and(w, r0, in_range);
    let rec = and(w, r1, in_d);
    let rec_lbl = w.id();
    let rec_merge_lbl = w.id();
    w.inst(OP_SELECTION_MERGE, &[rec_merge_lbl, 0]);
    w.inst(OP_BRANCH_CONDITIONAL, &[rec, rec_lbl, rec_merge_lbl]);
    w.inst(OP_LABEL, &[rec_lbl]);
    let paths_off = ld_hdr(w, tbl, hdr::PATHS_OFFSET);
    let sd = op(w, OP_I_MUL, t.t_u32, &[slot, depth]);
    let sdd = op(w, OP_I_ADD, t.t_u32, &[sd, d]);
    let idx = op(w, OP_I_MUL, t.t_u32, &[sdd, cu(4)]);
    let rel = op(w, OP_I_ADD, t.t_u32, &[paths_off, idx]);
    let rel = to64(w, rel);
    let path_at = add64(w, tbl, rel);
    let node_rel = op(w, OP_I_SUB, t.t_u64, &[eff, root]);
    let node_rel = op(w, OP_U_CONVERT, t.t_u32, &[node_rel]);
    let node_rel1 = op(w, OP_I_ADD, t.t_u32, &[node_rel, cu(1)]);
    let pp = field_ptr(w, path_at);
    // Device scope, relaxed: the mapping pass runs after a queue barrier.
    // First visit wins (compare against 0).
    op(
        w,
        OP_ATOMIC_COMPARE_EXCHANGE,
        t.t_u32,
        &[pp, cu(1), cu(0), cu(0), node_rel1, cu(0)],
    );
    let sb_at = add64(w, tbl, cl(hdr::SAMPLE_BUILD));
    let sbp = field_ptr(w, sb_at);
    w.inst(OP_STORE, &[sbp, cur_build, MEM_ALIGNED, 4]);
    w.inst(OP_BRANCH, &[rec_merge_lbl]);
    w.inst(OP_LABEL, &[rec_merge_lbl]);
    eff
}

/// What the legacy multiply asks about its factors.
struct FloatFacts {
    constants: HashMap<ValueId, f32>,
    /// Neither infinite nor NaN.
    finite: crate::fast_hash::HashSet<ValueId>,
}

impl FloatFacts {
    fn of(module: &SsaModule) -> Self {
        let mut facts = Self {
            constants: HashMap::default(),
            finite: crate::fast_hash::HashSet::default(),
        };
        let mut const_u32: HashMap<ValueId, u32> = HashMap::default();
        for inst in module.blocks.iter().flat_map(|b| &b.insts) {
            if inst.dead {
                continue;
            }
            match &inst.op {
                SsaOp::ConstF32(bits) => {
                    let x = f32::from_bits(*bits);
                    facts.constants.insert(inst.id, x);
                    if x.is_finite() {
                        facts.finite.insert(inst.id);
                    }
                }
                SsaOp::ConstU32(v) => {
                    const_u32.insert(inst.id, *v);
                }
                SsaOp::CvtF32U32(_) | SsaOp::CvtF32I32(_) => {
                    facts.finite.insert(inst.id);
                }
                _ => {}
            }
        }
        // Propagate finiteness across safe operations (two-pass fixed point).
        for _ in 0..2 {
            let mut changed = false;
            for inst in module.blocks.iter().flat_map(|b| &b.insts) {
                if inst.dead || facts.finite.contains(&inst.id) {
                    continue;
                }
                let is_finite = match &inst.op {
                    SsaOp::FloorF32(x)
                    | SsaOp::FractF32(x)
                    | SsaOp::RoundEvenF32(x)
                    | SsaOp::BitcastF32ToU32(x)
                    | SsaOp::BitcastU32ToF32(x)
                    | SsaOp::WaveReadFirstLane(x) => facts.finite.contains(x),
                    SsaOp::MinF32(a, b) | SsaOp::MaxF32(a, b) => {
                        facts.finite.contains(a) && facts.finite.contains(b)
                    }
                    SsaOp::XorU32(a, b) => {
                        (const_u32.get(b) == Some(&0x8000_0000) && facts.finite.contains(a))
                            || (const_u32.get(a) == Some(&0x8000_0000) && facts.finite.contains(b))
                    }
                    SsaOp::AndU32(a, b) => {
                        (const_u32.get(b) == Some(&0x7fff_ffff) && facts.finite.contains(a))
                            || (const_u32.get(a) == Some(&0x7fff_ffff) && facts.finite.contains(b))
                    }
                    SsaOp::SelectU32 { t, f, .. } => {
                        facts.finite.contains(t) && facts.finite.contains(f)
                    }
                    SsaOp::Phi { incoming } => {
                        !incoming.is_empty()
                            && incoming.iter().all(|(_, v)| facts.finite.contains(v))
                    }
                    _ => false,
                };
                if is_finite {
                    facts.finite.insert(inst.id);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        facts
    }
}

/// Which factors of `v_mul_legacy_f32` need the test for zero that makes the
/// product 0: only `0 * infinity` and `0 * NaN` differ from the plain one. The
/// same value twice has no such pair, a finite factor can only be the zero of
/// one, and a constant is known.
fn legacy_mul_tests(facts: &FloatFacts, a: ValueId, b: ValueId) -> (bool, bool) {
    if a == b || crate::opt::legacy_mul_plain_enabled() {
        return (false, false);
    }
    let not_zero = |x: &ValueId| facts.constants.get(x).is_some_and(|k| k.is_normal());
    let finite = |x: &ValueId| facts.finite.contains(x);
    // A factor matters as the zero when the other may be infinite or NaN.
    (!not_zero(&a) && !finite(&b), !not_zero(&b) && !finite(&a))
}

#[cfg(test)]
mod float_facts_tests {
    use super::*;
    use crate::ssa::{SsaBlock, SsaInst, Terminator, Ty};

    #[test]
    fn float_facts_propagates_finite_values_and_elides_legacy_mul_tests() {
        let mut m = SsaModule::new([64, 1, 1]);
        m.blocks.push(SsaBlock {
            id: 0,
            insts: vec![
                SsaInst {
                    id: ValueId(0),
                    ty: Ty::U32,
                    op: SsaOp::ConstU32(3),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(1),
                    ty: Ty::F32,
                    op: SsaOp::CvtF32U32(ValueId(0)),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(2),
                    ty: Ty::F32,
                    op: SsaOp::FloorF32(ValueId(1)),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(3),
                    ty: Ty::U32,
                    op: SsaOp::ConstU32(0x8000_0000),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(4),
                    ty: Ty::U32,
                    op: SsaOp::BitcastF32ToU32(ValueId(2)),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(5),
                    ty: Ty::U32,
                    op: SsaOp::XorU32(ValueId(4), ValueId(3)),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(6),
                    ty: Ty::F32,
                    op: SsaOp::BitcastU32ToF32(ValueId(5)),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(7),
                    ty: Ty::F32,
                    op: SsaOp::MinF32(ValueId(1), ValueId(6)),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(8),
                    ty: Ty::Bool,
                    op: SsaOp::ConstBool(true),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(9),
                    ty: Ty::F32,
                    op: SsaOp::SelectU32 {
                        cond: ValueId(8),
                        t: ValueId(6),
                        f: ValueId(7),
                    },
                    dead: false,
                },
            ],
            term: Terminator::Return,
        });
        let facts = FloatFacts::of(&m);
        for v in [1u32, 2, 4, 5, 6, 7, 9] {
            assert!(
                facts.finite.contains(&ValueId(v)),
                "ValueId({v}) should be proven finite"
            );
        }
        assert_eq!(
            legacy_mul_tests(&facts, ValueId(6), ValueId(9)),
            (false, false)
        );
    }
}

/// The ids of a module that can run two of its groups side by side.
struct Pair {
    axis: usize,
    /// How many: 1 or 2.
    groups: u32,
    /// The host's `WorkgroupSize`.
    size: u32,
    /// The program's group size along `axis`.
    n: u32,
}

/// Whether each of two paired groups can keep its own LDS: it needs the size
/// the program declares, room for it twice, and indexes clamped to it (an
/// LDS read-modify-write makes its address elsewhere).
fn lds_can_pair(module: &SsaModule) -> bool {
    let declared = u64::from(module.stage_config.declared_lds_dwords);
    declared > 0
        && declared * 8 <= u64::from(host_shared_memory_bytes())
        && !module.stage_config.exempt_lds_bounds
        && !lds_rmw(module)
}

/// Whether the program has an LDS read-modify-write whose address is made in
/// its own function (`spirv_ext`), where nothing clamps it.
fn lds_rmw(module: &SsaModule) -> bool {
    module.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        !i.dead
            && matches!(
                i.op,
                SsaOp::Alu {
                    op: AluOp::Rmw { lds: true, .. },
                    ..
                }
            )
    })
}

/// The dword a lane's LDS index names in the host array: `base` further in the
/// second of two paired groups.
fn lds_at(w: &mut Writer, t_u32: u32, index: u32, base: Option<u32>) -> u32 {
    let Some(base) = base else {
        return index;
    };
    let at = w.id();
    w.inst(OP_I_ADD, &[t_u32, at, index, base]);
    at
}

struct Writer {
    next_id: u32,
    body: Vec<u32>,
    /// Results of the float operations the driver must not fuse or reorder.
    exact: Vec<u32>,
}

impl Writer {
    fn new() -> Self {
        Self {
            next_id: 1,
            body: Vec::new(),
            exact: Vec::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn inst(&mut self, op: u16, operands: &[u32]) {
        if matches!(op, OP_F_ADD | OP_F_SUB | OP_F_MUL) {
            self.exact.push(operands[1]);
        }
        let count = (1 + operands.len()) as u32;
        self.body.push((count << 16) | (op as u32));
        self.body.extend_from_slice(operands);
    }

    /// An instruction whose only operand is a literal string.
    fn inst_str_plain(&mut self, op: u16, s: &str) {
        let mut ops = Vec::new();
        encode_str(&mut ops, s);
        self.inst(op, &ops);
    }

    fn inst_str(&mut self, op: u16, res_id: u32, s: &str) {
        let mut ops = vec![res_id];
        encode_str(&mut ops, s);
        self.inst(op, &ops);
    }

    fn finish(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(5 + self.body.len());
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_6);
        out.push(0); // Generator magic
        out.push(self.next_id);
        out.push(0); // Schema
        out.extend_from_slice(&self.body);
        out
    }
}

fn encode_str(dst: &mut Vec<u32>, s: &str) {
    let bytes = s.as_bytes();
    let total = bytes.len() + 1;
    let words = total.div_ceil(4);
    for wi in 0..words {
        let mut w = 0u32;
        for bi in 0..4 {
            let idx = wi * 4 + bi;
            if idx < bytes.len() {
                w |= (bytes[idx] as u32) << (bi * 8);
            }
        }
        dst.push(w);
    }
}

// ---------------------------------------------------------------------------
// Geometry / tessellation / task / mesh stage interfaces
// ---------------------------------------------------------------------------

const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const SC_PRIVATE: u32 = 6;
const DEC_PATCH: u32 = 15;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_INVOCATION_ID: u32 = 8;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const GLSL_UMIN: u32 = 38;
/// `gl_MaxPatchVertices`: the length of a control shader's input array.
const MAX_PATCH_VERTICES: u32 = 32;

/// Types the stage interfaces are built from.
struct PrimTypes {
    t_u32: u32,
    t_i32: u32,
    t_f32: u32,
    t_v3f: u32,
    t_v4f: u32,
    t_uv2: u32,
    t_uvec3: u32,
    t_ptr_in_i32: u32,
    t_ptr_in_v4f: u32,
    t_ptr_out_v4f: u32,
}

struct TcsIds {
    in_struct: u32,
    out_struct: u32,
    gl_in: u32,
    gl_out: u32,
    outer: u32,
    inner: u32,
    layout: TessControlLayout,
}

struct MeshIds {
    vtx_struct: u32,
    prim_var: u32,
    index_builtin: u32,
    indices_per_primitive: u32,
    max_vertices: u32,
    max_primitives: u32,
    /// Set by [`PrimIds::declare`].
    t_ptr_vtx_arr: u32,
    t_index: u32,
    t_ptr_index: u32,
    c_max_vertices: u32,
    c_max_primitives: u32,
}

/// Variables the geometry, tessellation, task and mesh stages add to a
/// module's interface (none for compute, vertex and pixel shaders).
struct PrimIds {
    tess_coord: Option<u32>,
    primitive_id: Option<u32>,
    invocation_id: Option<u32>,
    tcs: Option<TcsIds>,
    mesh: Option<MeshIds>,
    task_counts: Option<[u32; 3]>,
    task_default: [u32; 3],
}

impl PrimIds {
    fn new(w: &mut Writer, module: &SsaModule) -> Self {
        let stage = module.stage;
        let uses = |f: &dyn Fn(&SsaOp) -> bool| {
            module
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| !i.dead && f(&i.op))
        };
        let tess_coord =
            uses(&|op| matches!(op, SsaOp::StageInput(StageInput::TessCoord(_)))).then(|| w.id());
        let primitive_id =
            uses(&|op| *op == SsaOp::StageInput(StageInput::PrimitiveId)).then(|| w.id());
        let invocation_id = (stage == Stage::TessControl
            || uses(&|op| *op == SsaOp::StageInput(StageInput::InvocationId)))
        .then(|| w.id());
        let tcs = (stage == Stage::TessControl).then(|| TcsIds {
            in_struct: w.id(),
            out_struct: w.id(),
            gl_in: w.id(),
            gl_out: w.id(),
            outer: w.id(),
            inner: w.id(),
            layout: module
                .stage_config
                .tess_control
                .unwrap_or(TessControlLayout {
                    output_control_points: 3,
                    outer_factors: 3,
                    inner_factors: 1,
                }),
        });
        let mesh = (stage == Stage::Mesh).then(|| {
            let wg = module.workgroup_size.iter().product::<u32>().max(1);
            let layout = module.stage_config.mesh.unwrap_or(MeshLayout {
                max_vertices: wg,
                max_primitives: wg,
                indices_per_primitive: 3,
            });
            let n = layout.indices_per_primitive.clamp(1, 3);
            MeshIds {
                vtx_struct: w.id(),
                prim_var: w.id(),
                // PrimitivePoint / Line / TriangleIndicesEXT
                index_builtin: [5294, 5295, 5296][n as usize - 1],
                indices_per_primitive: n,
                max_vertices: layout.max_vertices.max(1),
                max_primitives: layout.max_primitives.max(1),
                t_ptr_vtx_arr: 0,
                t_index: 0,
                t_ptr_index: 0,
                c_max_vertices: 0,
                c_max_primitives: 0,
            }
        });
        let task_counts = (stage == Stage::Task).then(|| [w.id(), w.id(), w.id()]);
        Self {
            tess_coord,
            primitive_id,
            invocation_id,
            tcs,
            mesh,
            task_counts,
            task_default: module.stage_config.task_default_groups.map(|g| g.max(1)),
        }
    }

    /// Entry-point interface variables.
    fn interface(&self) -> Vec<u32> {
        let mut v: Vec<u32> = [self.tess_coord, self.primitive_id, self.invocation_id]
            .into_iter()
            .flatten()
            .collect();
        if let Some(t) = &self.tcs {
            v.extend([t.gl_in, t.gl_out, t.outer, t.inner]);
        }
        if let Some(m) = &self.mesh {
            v.push(m.prim_var);
        }
        v.extend(self.task_counts.iter().flatten());
        v
    }

    fn decorate(&self, w: &mut Writer) {
        for (var, builtin) in [
            (self.tess_coord, BUILTIN_TESS_COORD),
            (self.primitive_id, BUILTIN_PRIMITIVE_ID),
            (self.invocation_id, BUILTIN_INVOCATION_ID),
        ] {
            if let Some(var) = var {
                w.inst(OP_DECORATE, &[var, DEC_BUILTIN, builtin]);
            }
        }
        if let Some(t) = &self.tcs {
            for s in [t.in_struct, t.out_struct] {
                w.inst(OP_DECORATE, &[s, DEC_BLOCK]);
                w.inst(OP_MEMBER_DECORATE, &[s, 0, DEC_BUILTIN, BUILTIN_POSITION]);
            }
            w.inst(
                OP_DECORATE,
                &[t.outer, DEC_BUILTIN, BUILTIN_TESS_LEVEL_OUTER],
            );
            w.inst(OP_DECORATE, &[t.outer, DEC_PATCH]);
            w.inst(
                OP_DECORATE,
                &[t.inner, DEC_BUILTIN, BUILTIN_TESS_LEVEL_INNER],
            );
            w.inst(OP_DECORATE, &[t.inner, DEC_PATCH]);
        }
        if let Some(m) = &self.mesh {
            w.inst(OP_DECORATE, &[m.vtx_struct, DEC_BLOCK]);
            w.inst(
                OP_MEMBER_DECORATE,
                &[m.vtx_struct, 0, DEC_BUILTIN, BUILTIN_POSITION],
            );
            w.inst(OP_DECORATE, &[m.prim_var, DEC_BUILTIN, m.index_builtin]);
        }
    }

    /// Declares the stage's types, constants and variables (after the
    /// module's constant pool). Returns a mesh shader's per-vertex
    /// parameter array pointer type.
    fn declare(
        &mut self,
        w: &mut Writer,
        t: &PrimTypes,
        const_u32: &mut HashMap<u32, u32>,
    ) -> Option<u32> {
        let mut cst = |w: &mut Writer, v: u32| {
            *const_u32.entry(v).or_insert_with(|| {
                let id = w.id();
                w.inst(OP_CONSTANT, &[t.t_u32, id, v]);
                id
            })
        };
        if let Some(var) = self.tess_coord {
            let ptr = w.id();
            w.inst(OP_TYPE_POINTER, &[ptr, SC_INPUT, t.t_v3f]);
            w.inst(OP_VARIABLE, &[ptr, var, SC_INPUT]);
        }
        for var in [self.primitive_id, self.invocation_id]
            .into_iter()
            .flatten()
        {
            w.inst(OP_VARIABLE, &[t.t_ptr_in_i32, var, SC_INPUT]);
        }
        if let Some(tcs) = &self.tcs {
            let c_in = cst(w, MAX_PATCH_VERTICES);
            let c_cp = cst(w, tcs.layout.output_control_points.clamp(1, 32));
            let c_4 = cst(w, 4);
            let c_2 = cst(w, 2);
            for (st, len, sc, var) in [
                (tcs.in_struct, c_in, SC_INPUT, tcs.gl_in),
                (tcs.out_struct, c_cp, SC_OUTPUT, tcs.gl_out),
            ] {
                let arr = w.id();
                let ptr = w.id();
                w.inst(OP_TYPE_STRUCT, &[st, t.t_v4f]);
                w.inst(OP_TYPE_ARRAY, &[arr, st, len]);
                w.inst(OP_TYPE_POINTER, &[ptr, sc, arr]);
                w.inst(OP_VARIABLE, &[ptr, var, sc]);
            }
            for (len, var) in [(c_4, tcs.outer), (c_2, tcs.inner)] {
                let arr = w.id();
                let ptr = w.id();
                w.inst(OP_TYPE_ARRAY, &[arr, t.t_f32, len]);
                w.inst(OP_TYPE_POINTER, &[ptr, SC_OUTPUT, arr]);
                w.inst(OP_VARIABLE, &[ptr, var, SC_OUTPUT]);
            }
            // Tess-factor array indices.
            for k in 0..4 {
                cst(w, k);
            }
        }
        let mut param_arr = None;
        if let Some(m) = &mut self.mesh {
            m.c_max_vertices = cst(w, m.max_vertices);
            m.c_max_primitives = cst(w, m.max_primitives);
            for v in [10, 20, 31, 0x1ff] {
                cst(w, v);
            }
            let vtx_arr = w.id();
            m.t_ptr_vtx_arr = w.id();
            w.inst(OP_TYPE_STRUCT, &[m.vtx_struct, t.t_v4f]);
            w.inst(OP_TYPE_ARRAY, &[vtx_arr, m.vtx_struct, m.c_max_vertices]);
            w.inst(OP_TYPE_POINTER, &[m.t_ptr_vtx_arr, SC_OUTPUT, vtx_arr]);
            m.t_index = [t.t_u32, t.t_uv2, t.t_uvec3][m.indices_per_primitive as usize - 1];
            let prim_arr = w.id();
            let prim_ptr = w.id();
            m.t_ptr_index = w.id();
            w.inst(OP_TYPE_ARRAY, &[prim_arr, m.t_index, m.c_max_primitives]);
            w.inst(OP_TYPE_POINTER, &[prim_ptr, SC_OUTPUT, prim_arr]);
            w.inst(OP_TYPE_POINTER, &[m.t_ptr_index, SC_OUTPUT, m.t_index]);
            w.inst(OP_VARIABLE, &[prim_ptr, m.prim_var, SC_OUTPUT]);
            let arr = w.id();
            let ptr = w.id();
            w.inst(OP_TYPE_ARRAY, &[arr, t.t_v4f, m.c_max_vertices]);
            w.inst(OP_TYPE_POINTER, &[ptr, SC_OUTPUT, arr]);
            param_arr = Some(ptr);
        }
        if let Some(vars) = self.task_counts {
            let ptr = w.id();
            w.inst(OP_TYPE_POINTER, &[ptr, SC_PRIVATE, t.t_u32]);
            for (var, g) in vars.into_iter().zip(self.task_default) {
                let init = cst(w, g);
                w.inst(OP_VARIABLE, &[ptr, var, SC_PRIVATE, init]);
            }
        }
        param_arr
    }

    /// Entry-block code: a control shader passes its control point's
    /// position through (`gl_out[id].Position = gl_in[id].Position`).
    fn prologue(&self, w: &mut Writer, t: &PrimTypes, c_zero: u32) {
        let (Some(tcs), Some(inv_var)) = (&self.tcs, self.invocation_id) else {
            return;
        };
        let inv = w.id();
        w.inst(OP_LOAD, &[t.t_i32, inv, inv_var]);
        let src = w.id();
        w.inst(
            OP_ACCESS_CHAIN,
            &[t.t_ptr_in_v4f, src, tcs.gl_in, inv, c_zero],
        );
        let pos = w.id();
        w.inst(OP_LOAD, &[t.t_v4f, pos, src]);
        let dst = w.id();
        w.inst(
            OP_ACCESS_CHAIN,
            &[t.t_ptr_out_v4f, dst, tcs.gl_out, inv, c_zero],
        );
        w.inst(OP_STORE, &[dst, pos]);
    }

    /// The level variable and index tess-factor dword `n` writes, if any.
    fn tess_factor(&self, n: u8) -> Option<(u32, u32)> {
        let tcs = self.tcs.as_ref()?;
        let n = u32::from(n);
        let (outer, inner) = (
            tcs.layout.outer_factors.min(4),
            tcs.layout.inner_factors.min(2),
        );
        if n < outer {
            Some((tcs.outer, n))
        } else if n - outer < inner {
            Some((tcs.inner, n - outer))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod stage_guard_tests {
    use super::*;
    use crate::ssa::{SsaBlock, SsaInst, SsaModule, SsaOp, Stage, Terminator, Ty, ValueId};

    #[test]
    fn emit_spirv_does_not_panic_on_mismatched_mesh_or_task_ops() {
        let mut module = SsaModule::new([64, 1, 1]);
        module.stage = Stage::Compute;
        module.blocks.push(SsaBlock {
            id: 0,
            insts: vec![
                SsaInst {
                    id: ValueId(0),
                    ty: Ty::U32,
                    op: SsaOp::ConstU32(3),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(1),
                    ty: Ty::U32,
                    op: SsaOp::SetMeshOutputs {
                        vertices: ValueId(0),
                        primitives: ValueId(0),
                    },
                    dead: false,
                },
                SsaInst {
                    id: ValueId(2),
                    ty: Ty::U32,
                    op: SsaOp::TaskCounts {
                        x: ValueId(0),
                        y: ValueId(0),
                        z: ValueId(0),
                    },
                    dead: false,
                },
                SsaInst {
                    id: ValueId(3),
                    ty: Ty::U32,
                    op: SsaOp::Export {
                        target: ExportTarget::Primitive,
                        values: [ValueId(0); 4],
                    },
                    dead: false,
                },
            ],
            term: Terminator::Return,
        });
        let words = emit_spirv(&module);
        assert!(words.len() >= 5);
        assert_eq!(words[0], 0x0723_0203);
    }

    #[test]
    fn vertex_shader_uses_vertex_and_instance_index_directly() {
        let mut module = SsaModule::new([1, 1, 1]);
        module.stage = Stage::Vertex;
        module.blocks.push(SsaBlock {
            id: 0,
            insts: vec![
                SsaInst {
                    id: ValueId(0),
                    ty: Ty::U32,
                    op: SsaOp::StageInput(StageInput::VertexIndex),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(1),
                    ty: Ty::U32,
                    op: SsaOp::StageInput(StageInput::InstanceIndex),
                    dead: false,
                },
                SsaInst {
                    id: ValueId(2),
                    ty: Ty::U32,
                    op: SsaOp::Export {
                        target: ExportTarget::Position,
                        values: [ValueId(0), ValueId(1), ValueId(0), ValueId(1)],
                    },
                    dead: false,
                },
            ],
            term: Terminator::Return,
        });
        let words = emit_spirv(&module);
        let mut opcodes = Vec::new();
        let mut has_cap = false;
        let has_builtin = |id: u32| -> bool {
            let mut idx = 5;
            while idx < words.len() {
                let len = (words[idx] >> 16) as usize;
                let op = (words[idx] & 0xFFFF) as u16;
                if len == 0 || idx + len > words.len() {
                    break;
                }
                if op == OP_DECORATE
                    && len >= 4
                    && words[idx + 2] == DEC_BUILTIN
                    && words[idx + 3] == id
                {
                    return true;
                }
                idx += len;
            }
            false
        };
        let mut idx = 5;
        while idx < words.len() {
            let len = (words[idx] >> 16) as usize;
            let op = (words[idx] & 0xFFFF) as u16;
            if len == 0 || idx + len > words.len() {
                break;
            }
            opcodes.push(op);
            if op == OP_CAPABILITY && len >= 2 && words[idx + 1] == 4427 {
                has_cap = true;
            }
            idx += len;
        }
        assert!(has_builtin(BUILTIN_VERTEX_INDEX));
        assert!(has_builtin(BUILTIN_INSTANCE_INDEX));
        assert!(!has_cap); // CAP_DRAW_PARAMETERS
        assert!(!has_builtin(4424)); // BUILTIN_BASE_VERTEX
        assert!(!has_builtin(4425)); // BUILTIN_BASE_INSTANCE
        assert!(!opcodes.contains(&OP_I_SUB));
    }

    #[test]
    fn buffer_and_atomic_offset_clamping_bounds_below_2gib() {
        assert_eq!(clamp_raw_buffer_offset(0xFFFF_FFFF), RAW_BUFFER_OFFSET_MASK);
        assert_eq!(clamp_raw_buffer_offset(0x1000), 0x1000);
        assert_eq!(
            clamp_atomic_dword_offset(0xFFFF_FFFF),
            ATOMIC_DWORD_OFFSET_MASK
        );
        assert_eq!(clamp_atomic_dword_offset(0x1234), 0x1234);
    }
}

/// Mask clamping raw/typed buffer byte offsets below 2 GiB (64-byte aligned) to
/// prevent GPU MMU faults and TDR hangs on out-of-bounds guest offsets.
pub const RAW_BUFFER_OFFSET_MASK: u32 = 0x7fff_ffc0;

/// Mask clamping dword-indexed atomic buffer offsets below 512 MiB.
pub const ATOMIC_DWORD_OFFSET_MASK: u32 = 0x07ff_ffff;

/// SPIR-V `OpCapability DemoteToHelperInvocation` (Vulkan 1.3 core).
pub const CAP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;

/// SPIR-V `OpDemoteToHelperInvocation` (preserves helper lanes for quad ops).
pub const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;

/// Clamps a raw/typed buffer byte offset below 2 GiB.
#[inline]
pub fn clamp_raw_buffer_offset(byte_offset: u32) -> u32 {
    byte_offset & RAW_BUFFER_OFFSET_MASK
}

/// Clamps a dword-indexed atomic buffer offset.
#[inline]
pub fn clamp_atomic_dword_offset(dword_offset: u32) -> u32 {
    dword_offset & ATOMIC_DWORD_OFFSET_MASK
}

#[cfg(test)]
mod lds_budget_tests {
    use crate::rdna2::encode::*;

    /// An LDS address read from a register: the console's 64 KiB cannot be
    /// narrowed, but the module still declares no more workgroup memory than
    /// the host allows (amdvlk on an RX 580 crashed on a 64 KiB array).
    #[test]
    fn dynamic_lds_fits_the_host_limit() {
        let mut prog = Vec::new();
        prog.extend_from_slice(&ds_write_b32(0, 1, 0));
        prog.extend_from_slice(&ds_read_b32(2, 0, 4));
        prog.push(s_endpgm());
        let spirv = crate::compile_rdna2_to_spirv(&prog, [64, 1, 1])
            .expect("translates")
            .spirv;
        // OpConstant (opcode 43) lengths of OpTypeArray (28) declarations.
        let mut consts = crate::fast_hash::HashMap::default();
        let mut arrays = Vec::new();
        let mut i = 5;
        while i < spirv.len() {
            let (len, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
            if op == 43 && len == 4 {
                consts.insert(spirv[i + 2], spirv[i + 3]);
            }
            if op == 28 {
                arrays.push(spirv[i + 3]);
            }
            i += len.max(1);
        }
        let largest = arrays
            .iter()
            .filter_map(|id| consts.get(id))
            .max()
            .copied()
            .unwrap_or(0);
        assert!(largest > 0, "an LDS array is declared");
        assert!(
            largest * 4 <= super::host_shared_memory_bytes(),
            "LDS of {largest} dwords"
        );
    }

    #[test]
    fn cb_shader_mask_routes_compact_mrt_exports_to_enabled_rows() {
        use crate::ssa::{ExportTarget, Stage};
        let exports = [ExportTarget::Mrt(0), ExportTarget::Mrt(1)];
        // RT1 and RT3 enabled (0x0000_f0f0) with compact mrt0..mrt1 -> Location 1 and 3.
        let map = super::mrt_location_map(Stage::Pixel, 0x0000_f0f0, &exports);
        assert_eq!(map[0], 1);
        assert_eq!(map[1], 3);
        // Non-compact (sparse mrt2 only) keeps direct mapping.
        let sparse = [ExportTarget::Mrt(2)];
        let direct = super::mrt_location_map(Stage::Pixel, 0x0000_f0f0, &sparse);
        assert_eq!(direct[2], 2);
    }

    #[test]
    fn non_uniform_image_sample_and_store_propagate_decorations_and_validate() {
        use crate::resource::ImageDim;
        use crate::ssa::{SampleExt, SsaBlock, SsaModule, SsaOp, Stage, Terminator, Ty};
        let mut m = SsaModule::new([64, 1, 1]);
        m.stage = Stage::Compute;
        m.texture_slots = 8;
        m.storage_slots = 8;
        m.blocks.push(SsaBlock {
            id: 0,
            insts: Vec::new(),
            term: Terminator::Return,
        });
        let ix = m.emit(0, Ty::U32, SsaOp::ThreadId(0));
        let u = m.emit(0, Ty::F32, SsaOp::ConstF32(0.5f32.to_bits()));
        let z = m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        m.non_uniform_values.insert(ix);
        let _s = m.emit(
            0,
            Ty::U32x4,
            SsaOp::ImageSample {
                slot_index: Some(ix),
                slot: 0,
                dim: ImageDim::D2,
                u,
                v: u,
                w: u,
                lod: None,
                bias: None,
                implicit: false,
                ext: SampleExt::default(),
            },
        );
        let _st = m.emit(
            0,
            Ty::U32,
            SsaOp::ImageStore {
                slot_index: Some(ix),
                slot: 0,
                dim: ImageDim::D2,
                x: z,
                y: z,
                z,
                values: [z, z, z, z],
            },
        );
        let words = super::emit_spirv(&m);
        let mut caps = Vec::new();
        let mut non_uniform_decs = 0usize;
        let mut idx = 5;
        while idx < words.len() {
            let len = (words[idx] >> 16) as usize;
            let op = (words[idx] & 0xFFFF) as u16;
            if len == 0 || idx + len > words.len() {
                break;
            }
            if op == super::OP_CAPABILITY && len >= 2 {
                caps.push(words[idx + 1]);
            } else if op == super::OP_DECORATE
                && len >= 3
                && words[idx + 2] == super::DEC_NON_UNIFORM
            {
                non_uniform_decs += 1;
            }
            idx += len;
        }
        assert!(caps.contains(&super::CAP_SHADER_NON_UNIFORM));
        assert!(caps.contains(&super::CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
        assert!(caps.contains(&super::CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
        // Must decorate ix plus propagated OpIAdd / OpAccessChain / OpLoad / OpSampledImage IDs.
        assert!(
            non_uniform_decs >= 8,
            "expected propagated NonUniform decorations, got {non_uniform_decs}"
        );
        if let Ok(mut child) = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            use std::io::Write;
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            child.stdin.take().unwrap().write_all(&bytes).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "spirv-val rejected NonUniform shader: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn early_fragment_tests_suppressed_on_demote_or_sample_mask() {
        use crate::ssa::{ExportTarget, SsaBlock, SsaModule, SsaOp, Stage, Terminator, Ty};
        let has_early_z = |words: &[u32]| {
            let mut idx = 5;
            while idx < words.len() {
                let len = (words[idx] >> 16) as usize;
                let op = (words[idx] & 0xFFFF) as u16;
                if len == 0 || idx + len > words.len() {
                    break;
                }
                if op == super::OP_EXECUTION_MODE && len >= 3 && words[idx + 2] == 9 {
                    return true;
                }
                idx += len;
            }
            false
        };

        let mut plain = SsaModule::new([1, 1, 1]);
        plain.stage = Stage::Pixel;
        plain.stage_config.early_fragment_tests = true;
        plain.blocks.push(SsaBlock {
            id: 0,
            insts: Vec::new(),
            term: Terminator::Return,
        });
        assert!(has_early_z(&super::emit_spirv(&plain)));

        let mut demote = plain.clone();
        let cond = demote.emit(0, Ty::Bool, SsaOp::ConstBool(true));
        demote.emit(0, Ty::U32, SsaOp::DemoteIfNot(cond));
        assert!(!has_early_z(&super::emit_spirv(&demote)));

        let mut smask = plain.clone();
        let zero = smask.emit(0, Ty::U32, SsaOp::ConstU32(0));
        smask.emit(
            0,
            Ty::U32,
            SsaOp::Export {
                target: ExportTarget::SampleMask,
                values: [zero; 4],
            },
        );
        assert!(!has_early_z(&super::emit_spirv(&smask)));

        let mut img_atomic = plain.clone();
        let zero = img_atomic.emit(0, Ty::U32, SsaOp::ConstU32(0));
        img_atomic.emit(
            0,
            Ty::U32,
            SsaOp::ImageAtomic {
                op: crate::rdna2::AtomicOp::Add,
                slot: 0,
                slot_index: None,
                dim: crate::ssa::ImageDim::D2,
                x: zero,
                y: zero,
                z: zero,
                val: zero,
                cmp: None,
            },
        );
        assert!(!has_early_z(&super::emit_spirv(&img_atomic)));
    }

    #[test]
    fn wave32_halves_scope_wave_any_and_read_first_lane() {
        use crate::ssa::{SsaBlock, SsaModule, SsaOp, Stage, Terminator, Ty};
        let has_op = |words: &[u32], target: u16| {
            let mut idx = 5;
            while idx < words.len() {
                let len = (words[idx] >> 16) as usize;
                let op = (words[idx] & 0xFFFF) as u16;
                if len == 0 || idx + len > words.len() {
                    break;
                }
                if op == target {
                    return true;
                }
                idx += len;
            }
            false
        };

        let mut m = SsaModule::new([64, 1, 1]);
        m.stage = Stage::Compute;
        m.stage_config.console_wave = 32;
        m.blocks = vec![SsaBlock {
            id: 0,
            insts: Vec::new(),
            term: Terminator::Return,
        }];
        let p = m.emit(0, Ty::Bool, SsaOp::ConstBool(true));
        let _any = m.emit(0, Ty::Bool, SsaOp::WaveAny(p));
        let v = m.emit(0, Ty::U32, SsaOp::ConstU32(7));
        let _first = m.emit(0, Ty::U32, SsaOp::WaveReadFirstLane(v));

        let spv = super::emit_spirv(&m);
        crate::spirv_check::validate(&spv).expect("wave32_halves SPIR-V must be valid");
        assert!(!has_op(&spv, super::OP_GROUP_NON_UNIFORM_ANY));
        assert!(!has_op(&spv, super::OP_GROUP_NON_UNIFORM_BROADCAST_FIRST));
        assert!(has_op(&spv, super::OP_GROUP_NON_UNIFORM_BALLOT));
        assert!(has_op(&spv, super::OP_GROUP_NON_UNIFORM_SHUFFLE));
    }

    #[test]
    fn state_machine_watchdog_counts_only_back_edges() {
        use crate::ssa::{SsaBlock, SsaModule, SsaOp, Stage, Terminator, Ty};
        let has_op = |words: &[u32], target: u16| {
            let mut idx = 5;
            while idx < words.len() {
                let len = (words[idx] >> 16) as usize;
                let op = (words[idx] & 0xFFFF) as u16;
                if len == 0 || idx + len > words.len() {
                    break;
                }
                if op == target {
                    return true;
                }
                idx += len;
            }
            false
        };

        // Construct a minimal state-machine module with `state_machine_back_edge`.
        let mut m = SsaModule::new([64, 1, 1]);
        m.stage = Stage::Pixel;
        m.blocks = vec![
            SsaBlock {
                id: 0,
                insts: Vec::new(),
                term: Terminator::Branch(1),
            },
            SsaBlock {
                id: 1,
                insts: Vec::new(),
                term: Terminator::Loop {
                    cond: None,
                    body: 2,
                    merge: 4,
                    continue_block: 3,
                },
            },
            SsaBlock {
                id: 2,
                insts: Vec::new(),
                term: Terminator::Branch(3),
            },
            SsaBlock {
                id: 3,
                insts: Vec::new(),
                term: Terminator::Return,
            },
            SsaBlock {
                id: 4,
                insts: Vec::new(),
                term: Terminator::Return,
            },
        ];
        let keep = m.emit(3, Ty::Bool, SsaOp::ConstBool(true));
        let is_back = m.emit(3, Ty::Bool, SsaOp::ConstBool(false));
        m.blocks[3].term = Terminator::BackEdge {
            cond: Some(keep),
            header: 1,
            exit: 4,
        };
        m.state_machine_back_edge = Some((3, is_back));
        // DCE must keep `is_back` alive.
        let _ = crate::opt::optimize(&mut m);
        assert!(m.blocks[3].insts.iter().any(|i| i.id == is_back && !i.dead));
        let spv = super::emit_spirv(&m);
        crate::spirv_check::validate(&spv).expect("state machine SPIR-V must be valid");
        assert!(has_op(&spv, super::OP_SELECT));
    }

    #[test]
    fn non_compute_ds_permute_emits_scatter_and_wave32_mask() {
        use crate::ssa::{SsaBlock, SsaModule, SsaOp, Stage, Terminator, Ty};
        let count_op = |words: &[u32], target: u16| {
            let mut n = 0usize;
            let mut idx = 5;
            while idx < words.len() {
                let len = (words[idx] >> 16) as usize;
                let op = (words[idx] & 0xFFFF) as u16;
                if len == 0 || idx + len > words.len() {
                    break;
                }
                if op == target {
                    n += 1;
                }
                idx += len;
            }
            n
        };

        for (console_wave, want_lanes) in [(32u32, 32usize), (64u32, 32usize)] {
            let mut m = SsaModule::new([1, 1, 1]);
            m.stage = Stage::Pixel;
            m.stage_config.console_wave = console_wave;
            m.blocks = vec![SsaBlock {
                id: 0,
                insts: Vec::new(),
                term: Terminator::Return,
            }];
            let v = m.emit(0, Ty::U32, SsaOp::ConstU32(42));
            let lane = m.emit(0, Ty::U32, SsaOp::ConstU32(3));
            let _p = m.emit(
                0,
                Ty::U32,
                SsaOp::WavePermute {
                    op: crate::wave_ops::LanePermuteOp::DsPermute,
                    value: v,
                    aux: Some(lane),
                },
            );
            let spv = super::emit_spirv(&m);
            crate::spirv_check::validate(&spv).expect("non-compute DsPermute SPIR-V must be valid");
            assert_eq!(
                count_op(&spv, super::OP_GROUP_NON_UNIFORM_SHUFFLE),
                want_lanes * 2
            );
            assert_eq!(count_op(&spv, super::OP_I_EQUAL), want_lanes);
            assert_eq!(count_op(&spv, super::OP_SELECT), want_lanes);
            assert_eq!(count_op(&spv, super::OP_CONTROL_BARRIER), 0);
        }
    }
}

/// Maps hardware pixel-shader `ExportTarget::Mrt(n)` slots to SPIR-V output
/// `Location`s using `CB_SHADER_MASK`.
fn mrt_location_map(stage: Stage, cb_shader_mask: u32, exports: &[ExportTarget]) -> [u8; 8] {
    let mut map = [0, 1, 2, 3, 4, 5, 6, 7];
    if stage != Stage::Pixel || cb_shader_mask == 0 {
        return map;
    }
    let mut enabled_rows = Vec::with_capacity(8);
    for row in 0u8..8 {
        if ((cb_shader_mask >> (4 * row)) & 0xf) != 0 {
            enabled_rows.push(row);
        }
    }
    if enabled_rows.is_empty() {
        return map;
    }
    let mut slots = 0u16;
    for &t in exports {
        if let ExportTarget::Mrt(n @ 0..=7) = t {
            slots |= 1u16 << n;
        }
    }
    if slots == ((1u16 << enabled_rows.len()) - 1) {
        for (i, &row) in enabled_rows.iter().enumerate() {
            map[i] = row;
        }
    }
    map
}
