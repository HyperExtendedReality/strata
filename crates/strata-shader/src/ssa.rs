//! SSA IR, per-lane EXEC/VCC lowering & structured CFG construction.
//!
//! Translates decoded RDNA2 instructions into typed SSA basic blocks where:
//! - Console User SGPRs map directly to No-API Push Constants (`uint sgpr[32]`).
//! - Global & MUBUF memory accesses use 64-bit `PhysicalStorageBuffer` addresses.
//! - `DS` instructions lower to Workgroup shared memory (LDS) + `OpControlBarrier`.
//! - Lane masks (`EXEC`, `VCC`) stay per-lane `Ty::Bool` when `wave.rs` classifies
//!   them as lane-local, and lower to `SsaOp::WaveBallot64` when whole-live.
//! - Forward conditional branches (`s_cbranch_execz`, `s_cbranch_scc0/1`) emit
//!   structured multi-block `Terminator::BranchCond` + `SsaOp::Phi` nodes.
//! - Natural loops (one backward branch per header) become structured loops:
//!   do-while (`s_cbranch_* header` at the bottom) and while (a forward
//!   `s_cbranch_* exit` at the top, `s_branch header` at the bottom). Every
//!   register the loop carries gets a header `OpPhi`; a lane leaves the loop
//!   when its own EXEC bit says so, which is what masking it off for the
//!   remaining iterations amounts to. `if`/`else`, `continue`s, breaks out
//!   of the middle of a body and irreducible flow are nested by
//!   `ssa_structured.rs`; what it refuses falls back to a per-lane state
//!   machine (`OpLoopMerge` + `OpSwitch` over basic blocks). The EXEC
//!   branches of both test the whole subgroup, as the console's do, so lanes
//!   stay together at barriers and cross-lane operations.
//! - Any unsupported instruction returns `Err(LowerError::Unsupported)` instead
//!   of being silently discarded.

use crate::fast_hash::HashMap;
use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use crate::alu::MaskOp;
use crate::format::{FormatInfo, NumFormat, PackedFormat, gfx10_format, gfx10_packed_format};
use crate::rdna2::{
    AtomicOp, CmpOp, CmpType, DecodedInst, Inst, InterpOp, Operand, SampleMode, VSHARP_FORMAT,
    Vop3Mods,
};
pub use crate::resource::ImageDim;
use crate::resource::{DYN_BASE, DYN_SLOTS, MAX_IMAGE_SLOTS, Origin, SHARED_SLOT, TABLE_SLOTS};
use crate::wave::WaveAnalysis;

#[path = "ssa_alu.rs"]
mod alu_lower;
#[path = "ssa_format.rs"]
mod format_lower;
#[path = "ssa_structured.rs"]
mod structured;

#[derive(Debug, Error)]
pub enum LowerError {
    #[error("unsupported instruction for compute SPIR-V lowering at pc {pc}: {desc}")]
    Unsupported { pc: usize, desc: &'static str },
    #[error("unsupported backward/irreducible branch at pc {pc} -> target {target_dw}")]
    UnsupportedBranch { pc: usize, target_dw: usize },
}

/// SSA value identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

/// Value type in Strata's SSA IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ty {
    Bool,
    U32,
    F32,
    U64,
    U32x4,
}

/// Structured block terminator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminator {
    Return,
    Branch(usize),
    BranchCond {
        cond: ValueId,
        true_block: usize,
        false_block: usize,
        merge_block: usize,
    },
    /// Loop header: `OpLoopMerge merge continue_block`, then into `body`
    /// (while-loops test `cond` first and leave for `merge` when false).
    Loop {
        cond: Option<ValueId>,
        body: usize,
        merge: usize,
        continue_block: usize,
    },
    /// The continue block's back edge: to `header` while `cond` holds (always
    /// when `None`), else to `exit`.
    BackEdge {
        cond: Option<ValueId>,
        header: usize,
        exit: usize,
    },
    /// Structured switch (`OpSelectionMerge merge_block` + `OpSwitch selector default targets...`),
    /// used by the CFG structurizer's state-machine lowering for irreducible / multi-exit CFGs.
    Switch {
        selector: ValueId,
        default: usize,
        targets: Vec<(u32, usize)>,
        merge_block: usize,
    },
}

impl Terminator {
    /// The condition value this terminator reads, if any.
    pub fn cond(&self) -> Option<ValueId> {
        match self {
            Terminator::BranchCond { cond, .. } => Some(*cond),
            Terminator::Loop { cond, .. } | Terminator::BackEdge { cond, .. } => *cond,
            Terminator::Switch { selector, .. } => Some(*selector),
            _ => None,
        }
    }

    pub fn cond_mut(&mut self) -> Option<&mut ValueId> {
        match self {
            Terminator::BranchCond { cond, .. } => Some(cond),
            Terminator::Loop { cond, .. } | Terminator::BackEdge { cond, .. } => cond.as_mut(),
            Terminator::Switch { selector, .. } => Some(selector),
            _ => None,
        }
    }

    /// Successor blocks.
    pub fn successors(&self) -> Vec<usize> {
        match self {
            Terminator::Return => vec![],
            Terminator::Branch(t) => vec![*t],
            Terminator::BranchCond {
                true_block,
                false_block,
                ..
            } => vec![*true_block, *false_block],
            Terminator::Loop {
                cond, body, merge, ..
            } => {
                if cond.is_some() {
                    vec![*body, *merge]
                } else {
                    vec![*body]
                }
            }
            Terminator::BackEdge { cond, header, exit } => {
                if cond.is_some() {
                    vec![*header, *exit]
                } else {
                    vec![*header]
                }
            }
            Terminator::Switch {
                default, targets, ..
            } => {
                let mut out = vec![*default];
                // A state machine's switch has thousands of cases: dedupe
                // with a set rather than a scan of the list.
                let mut seen: crate::fast_hash::HashSet<usize> =
                    crate::fast_hash::HashSet::default();
                seen.insert(*default);
                for &(_, b) in targets {
                    if seen.insert(b) {
                        out.push(b);
                    }
                }
                out
            }
        }
    }
}

/// Optional sample modifiers (`image_sample_d/_o/_cl/_c_b`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SampleExt {
    /// Explicit derivatives `(d/dx, d/dy)` of `(u, v, w)` (`_d`); unused
    /// components are 0.0.
    pub grad: Option<([ValueId; 3], [ValueId; 3])>,
    /// Packed signed 6-bit texel offsets: x `[5:0]`, y `[13:8]`, z `[21:16]`.
    /// Only level-0 accesses keep a dynamic offset (folded into the
    /// coordinates); constant offsets move to `const_offset`.
    pub offset: Option<ValueId>,
    /// Compile-time texel offset `(x, y, z)` emitted as the SPIR-V
    /// `ConstOffset` image operand, which applies it at every level accessed.
    /// Each component lies in Vulkan's guaranteed `[-8, 7]` range.
    pub const_offset: Option<[i8; 3]>,
    /// Minimum LOD (`_cl`).
    pub min_lod: Option<ValueId>,
    /// LOD bias of a comparison sample (`image_sample_c_b`).
    pub bias: Option<ValueId>,
    /// The sampler-array slot picked at run time from the title's sampler
    /// table, instead of the use's own.
    pub sampler: Option<ValueId>,
}

impl SampleExt {
    /// Every value the modifiers read.
    pub fn values(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.grad
            .iter()
            .flat_map(|(a, b)| a.iter().chain(b.iter()).copied())
            .chain(self.offset)
            .chain(self.min_lod)
            .chain(self.bias)
            .chain(self.sampler)
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut ValueId> + '_ {
        self.grad
            .iter_mut()
            .flat_map(|(a, b)| a.iter_mut().chain(b.iter_mut()))
            .chain(self.offset.iter_mut())
            .chain(self.min_lod.iter_mut())
            .chain(self.bias.iter_mut())
            .chain(self.sampler.iter_mut())
    }
}

/// Pure, memory-accessing, or wave-level SSA operation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SsaOp {
    ConstU32(u32),
    ConstF32(u32), // IEEE-754 bits
    ConstBool(bool),
    /// Load a console User SGPR directly from Push Constants (`s[idx]`).
    PushConstSgpr(u8),
    /// Word `0` (low) or `1` (high) of the device address of the looked-up
    /// descriptor table's groups, `2` / `3` of its requests
    /// ([`crate::resource::dynamic`]), from a uniform block.
    DynTableWord(u8),
    /// Compute shader `gl_GlobalInvocationID.x`.
    ThreadId(u8),
    GroupId(u8),
    LocalThreadId(u8),
    LocalThreadIndex,
    /// SSA merge node at the top of a join block (`OpPhi`).
    Phi {
        incoming: Vec<(usize, ValueId)>,
    },

    // Scalar & vector arithmetic
    BitcastU32ToF32(ValueId),
    BitcastF32ToU32(ValueId),
    PackU64 {
        lo: ValueId,
        hi: ValueId,
    },
    UnpackLoU64(ValueId),
    UnpackHiU64(ValueId),
    AddU32(ValueId, ValueId),
    SubU32(ValueId, ValueId),
    MulU32(ValueId, ValueId),
    AddU64(ValueId, ValueId),
    AndU64(ValueId, ValueId),
    AndU32(ValueId, ValueId),
    OrU32(ValueId, ValueId),
    XorU32(ValueId, ValueId),
    ShlU32(ValueId, ValueId),
    LshrU32(ValueId, ValueId),
    AshrI32(ValueId, ValueId),
    BfeU32 {
        src: ValueId,
        offset: ValueId,
        width: ValueId,
    },
    /// Sign-extending bit-field extract.
    BfeI32 {
        src: ValueId,
        offset: ValueId,
        width: ValueId,
    },
    /// The low 16 bits as an IEEE half, widened (`Ty::F32`).
    HalfToF32(ValueId),
    /// Two floats as halves in one dword (`Ty::U32`): `a` low, `b` high.
    PackHalf2x16(ValueId, ValueId),
    /// Round to nearest even (`Ty::F32`).
    RoundEvenF32(ValueId),

    AddF32(ValueId, ValueId),
    SubF32(ValueId, ValueId),
    MulF32(ValueId, ValueId),
    /// Legacy DX9/RDNA2 multiply (`v_mul_legacy_f32`): `0.0 * x == 0.0` even for NaN/Inf.
    MulLegacyF32(ValueId, ValueId),
    MinF32(ValueId, ValueId),
    MaxF32(ValueId, ValueId),
    /// Native fused multiply-add: `a * b + c`.
    FmaF32(ValueId, ValueId, ValueId),
    Log2F32(ValueId),
    Exp2F32(ValueId),
    RcpF32(ValueId),
    RsqF32(ValueId),
    SqrtF32(ValueId),
    FloorF32(ValueId),
    FractF32(ValueId),
    CvtF32U32(ValueId),
    CvtU32F32(ValueId),
    CvtF32I32(ValueId),
    CvtI32F32(ValueId),

    // Comparisons & boolean logic
    Cmp {
        op: CmpOp,
        ty: CmpType,
        a: ValueId,
        b: ValueId,
    },
    LogicalAnd(ValueId, ValueId),
    LogicalOr(ValueId, ValueId),
    LogicalXor(ValueId, ValueId),
    LogicalNot(ValueId),
    SelectU32 {
        cond: ValueId,
        t: ValueId,
        f: ValueId,
    },

    // Subgroup / Wave64 operations
    /// Subgroup wave broadcast from first active lane (`v_readfirstlane_b32`).
    WaveReadFirstLane(ValueId),
    /// Subgroup-size-agnostic 64-lane ballot (`OpGroupNonUniformBallot` + Workgroup atomic merge).
    WaveBallot64(ValueId),
    /// Paired 2-lanes-per-host-lane (`PairedLane2x`) 64-lane ballot:
    /// `lo_pred` = console lanes 0..31 (bank 0), `hi_pred` = console lanes 32..63 (bank 1).
    /// Lowers to two register-only `OpGroupNonUniformBallot` ops with zero LDS/barriers.
    WaveBallot64Paired(ValueId, ValueId),
    /// Whether the predicate holds in any active lane (`OpGroupNonUniformAny`):
    /// the wave-uniform test behind `s_cbranch_vccz/vccnz`.
    WaveAny(ValueId),
    /// Helper-pixel-safe 2x2 quad swap (`OpGroupNonUniformQuadSwap`, direction 0=X, 1=Y, 2=Diag).
    QuadSwap {
        val: ValueId,
        direction: u8,
    },
    /// Every lane of a quad gets lane `lane`'s value (`OpGroupNonUniformQuadBroadcast`).
    QuadBroadcast {
        val: ValueId,
        lane: u8,
    },

    // Primitive-emitting stages.
    /// Geometry: `OpEmitVertex` (an `s_sendmsg` GS emit).
    EmitVertex,
    /// Geometry: `OpEndPrimitive` (an `s_sendmsg` GS cut).
    EndPrimitive,
    /// Mesh: `OpSetMeshOutputsEXT` (an `s_sendmsg` GS_ALLOC_REQ; counts from M0).
    SetMeshOutputs {
        vertices: ValueId,
        primitives: ValueId,
    },
    /// Task: the `DispatchMesh` group counts `OpEmitMeshTasksEXT` ends with.
    TaskCounts {
        x: ValueId,
        y: ValueId,
        z: ValueId,
    },

    // Workgroup Shared Memory (LDS) & Synchronization
    WorkgroupBarrier,
    /// Memory-only barrier (`OpMemoryBarrier`) with SPIR-V memory scope
    /// (`1` = Device, `2` = Workgroup) and memory semantics bitmask.
    MemoryBarrier {
        scope: u32,
        semantics: u32,
    },
    /// Dword `index` (in range) of the constant table the title's compiler
    /// put after the program's code and reads through `s_getpc_b64`.
    CodeDword {
        table: std::sync::Arc<[u32]>,
        index: ValueId,
    },
    LdsLoadU32 {
        byte_addr: ValueId,
    },
    LdsStoreU32 {
        byte_addr: ValueId,
        val: ValueId,
    },
    /// `ds_add_u32` / `ds_add_rtn_u32`: atomic add to LDS, returning the old value.
    LdsAtomicAddU32 {
        byte_addr: ValueId,
        val: ValueId,
    },
    /// Workgroup-scope LDS atomic on dword `byte_addr >> 2`, returning the
    /// old value (`ds_*_rtn_*`). `cmp` is the compare value of `CmpSwap`.
    LdsAtomic {
        op: AtomicOp,
        byte_addr: ValueId,
        val: ValueId,
        cmp: Option<ValueId>,
    },
    /// A generic ALU primitive (see [`crate::alu::AluOp`]).
    Alu {
        op: crate::alu::AluOp,
        args: Vec<ValueId>,
    },
    /// Per-invocation scratch spill load (`scratch_load_*` -> `Function` array slot).
    SpillLoad {
        slot: u32,
    },
    /// Per-invocation scratch spill store (`scratch_store_*` -> `Function` array slot).
    SpillStore {
        slot: u32,
        val: ValueId,
    },
    /// Reads a `Function`-storage-class local variable declared in [`SsaModule::local_vars`].
    LocalLoad {
        slot: u32,
    },
    /// Writes a `Function`-storage-class local variable declared in [`SsaModule::local_vars`].
    LocalStore {
        slot: u32,
        val: ValueId,
    },

    // Direct 64-bit BDA (`PhysicalStorageBuffer`) memory
    BdaLoad {
        addr: ValueId,
        byte_offset: u32,
        count: u8,
    },
    ExtractLane(ValueId, u8),
    BdaStore {
        addr: ValueId,
        byte_offset: u32,
        values: Vec<ValueId>,
    },
    /// 32-bit atomic operation on a 64-bit BDA address (`buffer_atomic_*` / `global_atomic_*`).
    BdaAtomic {
        op: AtomicOp,
        addr: ValueId,
        val: ValueId,
        cmp: Option<ValueId>,
    },
    /// Subgroup cross-lane shuffle (`v_permlane16_b32`, `ds_bpermute_b32`, `ds_permute_b32`).
    WaveShuffle {
        val: ValueId,
        lane: ValueId,
    },

    /// `textures[slot]` sampled with `samplers[slot]` at `(u, v)`; the texel's
    /// four components as bits (`Ty::U32x4`). `implicit`: derivatives (pixel
    /// shaders); otherwise `lod` (0 when `None`), plus `bias` if given.
    ImageSample {
        slot: u32,
        /// Added to `slot` at run time (an image picked from a descriptor
        /// table by an offset known only as the shader runs).
        slot_index: Option<ValueId>,
        /// Which `textures*` array (`dim` class) the slot indexes.
        dim: ImageDim,
        u: ValueId,
        v: ValueId,
        /// Third coordinate: 3D `r`, array layer, or cube face id (an
        /// RDNA2 cube address is face-relative `(s, t, face)`).
        w: ValueId,
        lod: Option<ValueId>,
        bias: Option<ValueId>,
        implicit: bool,
        ext: SampleExt,
    },
    /// Depth/shadow comparison sample (`image_sample_c*`); returns `Ty::F32` comparison result.
    ImageSampleDref {
        slot: u32,
        /// Added to `slot` at run time (an image picked from a descriptor
        /// table by an offset known only as the shader runs).
        slot_index: Option<ValueId>,
        dim: ImageDim,
        u: ValueId,
        v: ValueId,
        w: ValueId,
        dref: ValueId,
        lod: Option<ValueId>,
        implicit: bool,
        ext: SampleExt,
    },
    /// 4-texel gather (`image_gather4*`); returns `Ty::U32x4`.
    ImageGather {
        slot: u32,
        /// Added to `slot` at run time (an image picked from a descriptor
        /// table by an offset known only as the shader runs).
        slot_index: Option<ValueId>,
        dim: ImageDim,
        u: ValueId,
        v: ValueId,
        w: ValueId,
        comp: u32,
        /// Depth-comparison reference (`image_gather4_c*`).
        dref: Option<ValueId>,
        ext: SampleExt,
    },
    /// Texture dimensions query (`image_get_resinfo`); returns `Ty::U32x4`.
    ImageQuerySize {
        slot: u32,
        /// Added to `slot` at run time (an image picked from a descriptor
        /// table by an offset known only as the shader runs).
        slot_index: Option<ValueId>,
        dim: ImageDim,
        lod: ValueId,
    },
    /// Mip LOD query (`image_get_lod`); returns `Ty::U32x4` (`[clamped, unclamped, 0, 0]`).
    ImageQueryLod {
        slot: u32,
        /// Added to `slot` at run time (an image picked from a descriptor
        /// table by an offset known only as the shader runs).
        slot_index: Option<ValueId>,
        dim: ImageDim,
        u: ValueId,
        v: ValueId,
        w: ValueId,
    },
    /// Atomic RMW on a storage image texel (`image_atomic_*`); returns old `Ty::U32`.
    ImageAtomic {
        op: AtomicOp,
        slot: u32,
        /// Added to `slot` at run time (an image picked from a descriptor
        /// table by an offset known only as the shader runs).
        slot_index: Option<ValueId>,
        dim: ImageDim,
        x: ValueId,
        y: ValueId,
        z: ValueId,
        val: ValueId,
        cmp: Option<ValueId>,
    },
    /// Hardware `SPV_KHR_ray_query` closest-hit trace (`OpRayQueryInitializeKHR` +
    /// `OpRayQueryProceedKHR`); returns committed hit distance `Ty::F32` (or `t_max`).
    RayQueryClosestHit {
        // Device address of a Vulkan TLAS built from the proven source geometry.
        tlas: ValueId,
        flags: ValueId,
        cull_mask: ValueId,
        ox: ValueId,
        oy: ValueId,
        oz: ValueId,
        t_min: ValueId,
        dx: ValueId,
        dy: ValueId,
        dz: ValueId,
        t_max: ValueId,
    },
    /// `textures[slot]` texel `(x, y, z)` at level `lod` (0 when `None`), as
    /// bits (`Ty::U32x4`); `z` is the 3D slice or array layer.
    ImageFetch {
        slot: u32,
        /// Added to `slot` at run time (an image picked from a descriptor
        /// table by an offset known only as the shader runs).
        slot_index: Option<ValueId>,
        dim: ImageDim,
        x: ValueId,
        y: ValueId,
        z: ValueId,
        lod: Option<ValueId>,
    },
    /// Writes four component bit patterns to `storage_images*[slot]` at `(x, y, z)`.
    ImageStore {
        slot: u32,
        /// Added to `slot` at run time (an image picked from a descriptor
        /// table by an offset known only as the shader runs).
        slot_index: Option<ValueId>,
        dim: ImageDim,
        x: ValueId,
        y: ValueId,
        z: ValueId,
        values: [ValueId; 4],
    },

    /// A value the stage receives (`Ty::U32` bits).
    StageInput(StageInput),
    /// `exp`: four component bit patterns to an output target (see
    /// [`ExportTarget`]).
    Export {
        target: ExportTarget,
        values: [ValueId; 4],
    },
    /// Pixel discard (`OpDemoteToHelperInvocation`) when `cond` is `false`.
    /// Preserves helper lanes so quad derivatives remain valid (SPIR-V 1.6 core).
    DemoteIfNot(ValueId),

    /// Cross-lane Wave64 permute (`v_permlane16`, `ds_swizzle`, `v_readfirstlane`, etc.)
    /// lowered via [`crate::wave_ops::LanePermuteOp`].
    WavePermute {
        op: crate::wave_ops::LanePermuteOp,
        value: ValueId,
        aux: Option<ValueId>,
    },

    /// One ray against one node of a ray-tracing structure
    /// (`image_bvh_intersect_ray`, `image_bvh64_intersect_ray`): `Ty::U32x4`,
    /// as [`crate::bvh::intersect_node`].
    BvhIntersectRay {
        /// The node pointer, low and high dword.
        pointer: [ValueId; 2],
        /// The structure's descriptor.
        desc: [ValueId; 4],
        t_max: ValueId,
        origin: [ValueId; 3],
        dir: [ValueId; 3],
        inv_dir: [ValueId; 3],
    },
}

#[derive(Debug, Clone)]
pub struct SsaInst {
    pub id: ValueId,
    pub ty: Ty,
    pub op: SsaOp,
    pub dead: bool,
}

#[derive(Debug, Clone)]
pub struct SsaBlock {
    pub id: usize,
    pub insts: Vec<SsaInst>,
    pub term: Terminator,
}

/// Complete SSA module ready for optimization and SPIR-V emission.
impl SsaOp {
    /// The run-time slot offset of an image operation ([`SsaOp::ImageSample`]
    /// and the other image ops' `slot_index`).
    pub fn slot_index(&self) -> Option<ValueId> {
        match self {
            SsaOp::ImageSample { slot_index, .. }
            | SsaOp::ImageSampleDref { slot_index, .. }
            | SsaOp::ImageGather { slot_index, .. }
            | SsaOp::ImageQuerySize { slot_index, .. }
            | SsaOp::ImageQueryLod { slot_index, .. }
            | SsaOp::ImageAtomic { slot_index, .. }
            | SsaOp::ImageFetch { slot_index, .. }
            | SsaOp::ImageStore { slot_index, .. } => *slot_index,
            _ => None,
        }
    }

    /// The slot and class of an image instruction that reads a sampled image
    /// (its slot may carry [`SHARED_SLOT`]).
    pub fn sampled_slot(&self) -> Option<(u32, ImageDim)> {
        match self {
            SsaOp::ImageSample { slot, dim, .. }
            | SsaOp::ImageSampleDref { slot, dim, .. }
            | SsaOp::ImageGather { slot, dim, .. }
            | SsaOp::ImageQuerySize { slot, dim, .. }
            | SsaOp::ImageQueryLod { slot, dim, .. }
            | SsaOp::ImageFetch { slot, dim, .. } => Some((*slot, *dim)),
            _ => None,
        }
    }

    pub fn slot_index_mut(&mut self) -> Option<&mut ValueId> {
        match self {
            SsaOp::ImageSample { slot_index, .. }
            | SsaOp::ImageSampleDref { slot_index, .. }
            | SsaOp::ImageGather { slot_index, .. }
            | SsaOp::ImageQuerySize { slot_index, .. }
            | SsaOp::ImageQueryLod { slot_index, .. }
            | SsaOp::ImageAtomic { slot_index, .. }
            | SsaOp::ImageFetch { slot_index, .. }
            | SsaOp::ImageStore { slot_index, .. } => slot_index.as_mut(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SsaModule {
    pub blocks: Vec<SsaBlock>,
    pub next_id: u32,
    pub workgroup_size: [u32; 3],
    pub uses_lds: bool,
    pub uses_wave64_ballot: bool,
    /// Textures / samplers the module indexes (`textures[0..n]`).
    pub texture_slots: u32,
    /// Storage images the module writes (`storage_images[0..n]`).
    pub storage_slots: u32,
    /// The VGPRs the lowering read, a bit each ([`BuildOptions::relative_vgprs`]).
    pub read_vgprs: [u64; 4],
    pub stage: Stage,
    /// Pixel-shader parameters read: location -> flat.
    pub inputs: BTreeMap<u8, bool>,
    pub require_full_quads: bool,
    /// Number of 32-bit dwords in the per-invocation `Function` spill frame (`0` if unused).
    pub spill_dwords: u32,
    /// Backing strategy chosen by [`crate::spill::SpillFrame::choose_backing`].
    pub spill_backing: crate::spill::SpillBacking,
    /// Instrument box tests for BMA traversal shortcuts ([`crate::bma`]);
    /// also on whenever `STRATA_BVH_BMA` is set.
    pub bma: bool,
    /// Number of liftable inline BVH traversal loops detected by [`crate::rayquery::find_ray_loops`].
    pub ray_query_loops: usize,
    /// `STRATA_RAY_QUERY=1`: each traversal loop's header block and why it
    /// was (not) lifted ([`crate::rayquery::lift_ray_loops`]).
    pub ray_query_verdicts: Vec<(usize, crate::rayquery::RayLoopVerdict)>,
    /// Interface and execution modes of the geometry, tessellation, task
    /// and mesh stages (set by their translators before emission).
    pub stage_config: StageConfig,
    /// The `MODE` register the program sets (`s_setreg` / `s_round_mode` /
    /// `s_denorm_mode`): float rounding `[3:0]` and denormal `[7:4]` modes.
    pub float_mode: u32,
    /// O(1) lookup table for `SsaOp::ConstU32` values emitted into this module.
    pub(crate) const_u32: HashMap<ValueId, u32>,
    /// O(1) lookup table for `SsaOp::ConstF32` bit patterns emitted into this module.
    pub(crate) const_f32: HashMap<ValueId, u32>,
    /// SSA values tagged as divergent (`NonUniformEXT`) when collapsing sampler waterfall loops.
    pub non_uniform_values: BTreeSet<ValueId>,
    /// `BdaLoad`s of scalar memory instructions: one address and one result
    /// for the whole console wave ([`crate::spirv::emit_spirv`] says so to
    /// the driver).
    pub scalar_loads: BTreeSet<ValueId>,
    /// What [`crate::scalar_reads`] needs to know of the program.
    pub scalar: crate::scalar_reads::Notes,
    /// Values that may be made from the program's own address
    /// (`s_getpc_b64`), while the module is built, and the local variables
    /// they were put in ([`Self::follow_code_address`]).
    pub(crate) from_code: std::collections::HashSet<ValueId>,
    pub(crate) from_code_slots: std::collections::HashSet<u32>,
    /// The values made to ask the host for a descriptor no table holds yet:
    /// their atomics and stores mean the same however often they run.
    pub request_ops: Vec<std::ops::Range<u32>>,
    /// `Function`-storage-class local variables referenced by `SsaOp::LocalLoad` / `LocalStore`.
    /// Used by `build_ssa_state_machine` on large CFGs to avoid multi-million-word `OpPhi`s.
    pub local_vars: Vec<Ty>,
    /// For `build_ssa_state_machine`'s single `OpLoopMerge + OpSwitch` loop:
    /// `(latch_block_index, is_backward_edge_bool)` so `spirv.rs`'s loop
    /// watchdog counts only backward transitions (`next_state <= cur_state`)
    /// rather than killing long acyclic chains of basic blocks.
    pub state_machine_back_edge: Option<(usize, ValueId)>,
}

/// What [`crate::spirv::emit_spirv`] needs beyond the body for the
/// primitive-processing stages.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageConfig {
    /// Extra `OpExecutionMode` operands (after the entry point id), e.g.
    /// `[Triangles]`, `[OutputVertices, n]`.
    pub modes: Vec<Vec<u32>>,
    /// Mesh: output array lengths (vertices, primitives) and indices per
    /// primitive (1 = points, 2 = lines, 3 = triangles).
    pub mesh: Option<MeshLayout>,
    /// Task: the counts emitted when the program never sets them.
    pub task_default_groups: [u32; 3],
    /// Tessellation control: output control points, and how many of the
    /// factor block's dwords are outer levels (the rest are inner).
    pub tess_control: Option<TessControlLayout>,
    /// Pixel shader `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER` → `EarlyFragmentTests`.
    pub early_fragment_tests: bool,
    /// Pixel shader `CB_SHADER_MASK` (`0` = direct `Mrt(n) -> Location(n)`).
    pub ps_cb_shader_mask: u32,
    /// Pixel shader: the type of each colour target's output, two bits a
    /// target (0 float, 1 unsigned, 2 signed integer).
    pub ps_output_kinds: u16,
    /// Pixel shader: `mrt1` is target 0's second blend source.
    pub ps_dual_source: bool,
    /// AMD RDNA4 workaround: isolate `getDimensions` descriptor handle via
    /// `OpGroupNonUniformBroadcastFirst`.
    pub amd_rdna4_get_dimensions_split: bool,
    /// `DispatchX` exact thread-count prologue (`USE_THREAD_DIMENSIONS`, `0x20`).
    pub use_thread_dimensions: bool,
    /// Emit opt-in non-atomic bindless feedback store `feedback_bda[slot] = 1u`.
    pub bindless_feedback: bool,
    /// The console wave size from the program's container (32 or 64; 0 =
    /// unknown, guessed). A wave32 program in a workgroup stage runs on
    /// 64-lane host waves as two console waves: lanes, ballots and lane
    /// reads stay within each 32-lane half ([`crate::wave::console_wave`]).
    pub console_wave: u32,
    /// Selected Wave64-on-Wave32 / Wave32-on-Wave64 lowering strategy.
    pub wave_strategy: crate::wave::WaveLoweringStrategy,
    /// Pixel shader requests `SV_SampleIndex` (`BuiltIn SampleId` / `Capability SampleRateShading`).
    pub requests_sample_id: bool,
    /// FSSM v5/v6 signature register linkage table (`exp param N` / `v_interp attrN` -> `(Location, Component)`).
    pub sig_registers: Vec<crate::container::FssmSigRegister>,
    /// The program's declared LDS in dwords (`COMPUTE_PGM_RSRC2.LDS_SIZE`;
    /// 0 when not known), for [`crate::spirv`]'s paired groups.
    pub declared_lds_dwords: u32,
    /// Compute group packing factor `K` (`1`, `2`, `4`, or `8`) for barrier-free 32-thread groups.
    pub group_pack_factor: u32,
    /// Exempt this shader from `STRATA_LDS_BOUNDS` clamping (e.g. over-header face blend-shape shaders).
    pub exempt_lds_bounds: bool,
    /// Emit native Mesa/RADV `RADV.bvh64` (`0x56424836`) SPIR-V instruction when supported.
    pub use_radv_bvh64: bool,
    /// Check page-directory copy number (`copy != 0`) for SW-BVH box head/tail residency.
    pub bvh_residency_guard: bool,
    /// `OMSetSampleMaskX` twin PS mask: discard cleared 2x2 quad sample bits.
    pub sample_mask_override: Option<u32>,
    /// D24_UNORM_S8_UINT emulation on AMD/RADV: quantize `FragDepth` to 24-bit UNORM.
    pub quantize_d24_frag_depth: bool,
    /// Per-dword record-constant clamping limit in bytes (`0` = disabled).
    pub max_record_constant_bytes: u32,
    /// NVIDIA exact host float configuration (`NoContraction` / denormal / signed-zero).
    pub nvidia_exact_float: Option<crate::vendor_fixes::NvidiaExactFloatConfig>,
    /// RDNA1 `ResourceHeap` per-slot scalar buffer stride table (empty = disabled).
    pub rdna1_stride_table: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshLayout {
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub indices_per_primitive: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TessControlLayout {
    pub output_control_points: u32,
    pub outer_factors: u32,
    pub inner_factors: u32,
}

/// Values graphics stages receive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageInput {
    /// Vertex shaders' `v0` (`VertexIndex`).
    VertexIndex,
    /// Vertex shaders' `v3` (`InstanceIndex`).
    InstanceIndex,
    /// Pixel shaders: component `chan` (0=x, 1=y, 2=z, 3=w) of `BuiltIn::FragCoord`.
    FragCoord(u8),
    /// Pixel shaders: `BuiltIn::FrontFacing` (1u if front-facing, 0u otherwise).
    FrontFacing,
    /// Pixel shaders: `BuiltIn::SampleId` (`SV_SampleIndex` / `ANCILLARY[11:8]`).
    SampleId,
    /// Pixel shaders (DXIL): raw `BuiltIn::SampleId` (`SV_SampleIndex`) without RDNA2 ancillary packing.
    RawSampleId,
    /// Pixel shaders: `POS_FIXED_PT` (`(u16(y) << 16) | u16(x)`).
    PosFixedPt,
    /// Pixel shaders: component `chan` of parameter `loc` (`Location loc`),
    /// interpolated unless `flat`.
    Attr { loc: u8, chan: u8, flat: bool },
    /// Pixel shaders: component `chan` of parameter `loc` as vertex `vertex`
    /// of the triangle exported it (`PerVertexKHR`), bits unchanged. Every
    /// read of a location that has one is one.
    AttrVertex { loc: u8, chan: u8, vertex: u8 },
    /// Pixel shaders: the weight of vertex `n` (`BaryCoordKHR`).
    Barycentric(u8),
    /// Tessellation evaluation: component `chan` of `BuiltIn::TessCoord`
    /// (RDNA2 domain shaders receive u in `v0`, v in `v1`).
    TessCoord(u8),
    /// `BuiltIn::PrimitiveId` (the patch id: a domain shader's `v3`, a
    /// merged LS+HS wave's `v0`).
    PrimitiveId,
    /// Tessellation control: `BuiltIn::InvocationId` (the control point).
    InvocationId,
}

/// Where an `exp` writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ExportTarget {
    /// `mrt0..7`: colour output `Location n`.
    Mrt(u8),
    /// `mrtz`: `FragDepth` (component 0).
    Depth,
    /// `mrtz`: `SampleMask` / `SV_Coverage` (component 2, `en & 4`).
    SampleMask,
    /// `pos0`: `Position`.
    Position,
    /// `param0..31`: vertex output `Location n`.
    Param(u8),
    /// Mesh: `prim` (target 20), the NGG primitive connectivity dword.
    Primitive,
    /// Tessellation control: dword `n` of the patch's tess-factor block
    /// (outer levels first, then inner).
    TessFactor(u8),
}

/// D3D12 input-layout element description for synthesized RDNA2 VS fetch shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexInputElement {
    pub dxgi_format: u32,
    pub input_slot: u32,
    pub byte_offset: u32,
    pub per_instance: bool,
    pub instance_step_rate: u32,
    /// The VGPR the program reads this element's channel 0 from (channel k in
    /// `vgpr + k`), from the console stage data by the element's semantic;
    /// `None`: `v[4 + 4 * index]`, the element's place in the layout.
    pub vgpr: Option<u8>,
    /// The program reads no input with this element's semantic: not fetched.
    pub unused: bool,
}

/// Options for building a module beyond its stage.
#[derive(Debug, Clone, Default)]
pub struct BuildOptions {
    pub stage: Stage,
    /// Set from the program's title fix: the byte offset of the sample that
    /// reads a cube array through the 2D array dimension.
    pub cube_array_sample: Option<usize>,
    /// Set from the program's title fix: its samples of 2D images at a named
    /// level go a little past the texel corner they name.
    pub rounded_points: bool,
    /// Set by [`build_ssa_with`] itself for programs with relative VGPR
    /// moves (`v_movreld` and kin): the VGPRs the program reads, any of
    /// which the move may name.
    pub relative_vgprs: BTreeSet<u8>,
    /// First texture/storage slot this module's images take (a pixel
    /// shader's come after its vertex shader's: they share set 0).
    pub texture_slot_base: u32,
    pub storage_slot_base: u32,
    /// Pixel shaders with quad operations run whole quads (helper lanes take
    /// part): `RequireFullQuadsKHR`, when the device has quad control.
    pub require_full_quads: bool,
    /// Optional pixel-shader hardware input VGPR layout (`SPI_PS_INPUT_ENA`)
    /// mapping `pos_x`/`pos_y`/`pos_z`/`pos_w` and `front_face` VGPRs to
    /// `BuiltIn::FragCoord` / `BuiltIn::FrontFacing`.
    pub ps_input_vgprs: Option<crate::geometry::PsInputVgprs>,
    /// Tessellation control: the buffer descriptor (first SGPR) whose
    /// unindexed, zero-`soffset` stores write the tess-factor block.
    pub tess_factor_srsrc: Option<u8>,
    /// Pixel shader `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER` → `EarlyFragmentTests`.
    pub early_fragment_tests: bool,
    /// Pixel shader `CB_SHADER_MASK` (`0` = direct `Mrt(n) -> Location(n)`).
    pub ps_cb_shader_mask: u32,
    /// Pixel shader: the type of each colour target's output, two bits a
    /// target (0 float, 1 unsigned, 2 signed integer).
    pub ps_output_kinds: u16,
    /// Pixel shader: `mrt1` is target 0's second blend source.
    pub ps_dual_source: bool,
    /// AMD RDNA4 workaround: isolate `getDimensions` descriptor handle via
    /// `OpGroupNonUniformBroadcastFirst`.
    pub amd_rdna4_get_dimensions_split: bool,
    /// What a compute program's registers hold as it starts, from its
    /// container; `None` (a bare program): the global x in `v0`.
    pub compute_inputs: Option<crate::compute_inputs::ComputeInputs>,
    /// `DispatchX` exact thread-count prologue (`USE_THREAD_DIMENSIONS`, `0x20`).
    pub use_thread_dimensions: bool,
    /// Emit opt-in non-atomic bindless feedback store `feedback_bda[slot] = 1u`.
    pub bindless_feedback: bool,
    /// The console wave size from the program's container (32 or 64; 0 =
    /// unknown, guessed). A wave32 program in a workgroup stage runs on
    /// 64-lane host waves as two console waves: lanes, ballots and lane
    /// reads stay within each 32-lane half ([`crate::wave::console_wave`]).
    pub console_wave: u32,
    /// Selected Wave64-on-Wave32 / Wave32-on-Wave64 lowering strategy.
    pub wave_strategy: crate::wave::WaveLoweringStrategy,
    /// Pixel shader requests `SV_SampleIndex` (`BuiltIn SampleId` / `Capability SampleRateShading`).
    pub requests_sample_id: bool,
    /// FSSM v5/v6 signature register linkage table (`exp param N` / `v_interp attrN` -> `(Location, Component)`).
    pub sig_registers: Vec<crate::container::FssmSigRegister>,
    /// Compute group packing factor `K` (`1`, `2`, `4`, or `8`) for barrier-free 32-thread groups.
    pub group_pack_factor: u32,
    /// Exempt this shader from `STRATA_LDS_BOUNDS` clamping (e.g. over-header face blend-shape shaders).
    pub exempt_lds_bounds: bool,
    /// Emit native Mesa/RADV `RADV.bvh64` (`0x56424836`) SPIR-V instruction when supported.
    pub use_radv_bvh64: bool,
    /// Check page-directory copy number (`copy != 0`) for SW-BVH box head/tail residency.
    pub bvh_residency_guard: bool,
    /// `OMSetSampleMaskX` twin PS mask: discard cleared 2x2 quad sample bits.
    pub sample_mask_override: Option<u32>,
    /// D24_UNORM_S8_UINT emulation on AMD/RADV: quantize `FragDepth` to 24-bit UNORM.
    pub quantize_d24_frag_depth: bool,
    /// Per-dword record-constant clamping limit in bytes (`0` = disabled).
    pub max_record_constant_bytes: u32,
    /// NVIDIA exact host float configuration (`NoContraction` / denormal / signed-zero).
    pub nvidia_exact_float: Option<crate::vendor_fixes::NvidiaExactFloatConfig>,
    /// Optional compute+VS meshlet expansion fallback for GPUs without `VK_EXT_mesh_shader`.
    pub mesh_expand_fallback: Option<crate::mesh_expand::MeshExpandConfig>,
    /// RDNA1 `ResourceHeap` per-slot scalar buffer stride table (empty = disabled).
    pub rdna1_stride_table: Vec<u32>,
    /// Vertex input elements from `D3D12_INPUT_LAYOUT_DESC` for fetch-shader synthesis on `s_swappc_b64`.
    pub vertex_inputs: Vec<VertexInputElement>,
    /// Non-sequential image address registers by instruction dword offset
    /// ([`crate::rdna2::nsa_addresses`]).
    pub nsa_addresses: crate::fast_hash::HashMap<usize, Vec<u8>>,
    /// Mesh: what the group id in `v5` arrives multiplied by on console,
    /// `max(threads, max vertices, max primitives)`; the program divides by
    /// it. `0`: the raw group id.
    pub mesh_group_stride: u32,
}

/// The pipeline stage a module is built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Stage {
    #[default]
    Compute,
    Vertex,
    Pixel,
    /// `Geometry`: `exp pos`/`param` then an `s_sendmsg` GS emit makes a vertex.
    Geometry,
    /// `TessellationControl` (merged LS+HS).
    TessControl,
    /// `TessellationEvaluation` (domain shader).
    TessEval,
    /// `TaskEXT`: `v0..v2` at `s_endpgm` are the `DispatchMesh` counts.
    Task,
    /// `MeshEXT` (NGG): lane i exports vertex i and primitive i.
    Mesh,
}

impl Stage {
    /// Stages with a workgroup (`LocalSize`, `GlobalInvocationId`, LDS).
    pub fn has_workgroup(self) -> bool {
        matches!(self, Self::Compute | Self::Task | Self::Mesh)
    }
}

impl SsaModule {
    pub fn new(workgroup_size: [u32; 3]) -> Self {
        Self {
            blocks: vec![SsaBlock {
                id: 0,
                insts: Vec::new(),
                term: Terminator::Return,
            }],
            next_id: 0,
            workgroup_size,
            uses_lds: false,
            uses_wave64_ballot: false,
            texture_slots: 0,
            storage_slots: 0,
            read_vgprs: [0; 4],
            stage: Stage::Compute,
            inputs: BTreeMap::new(),
            require_full_quads: false,
            spill_dwords: 0,
            spill_backing: crate::spill::SpillBacking::FunctionArray { dwords: 0 },
            bma: false,
            ray_query_loops: 0,
            ray_query_verdicts: Vec::new(),
            stage_config: StageConfig::default(),
            float_mode: crate::alu::hwreg::MODE_DEFAULT,
            const_u32: HashMap::default(),
            const_f32: HashMap::default(),
            non_uniform_values: BTreeSet::new(),
            scalar_loads: BTreeSet::new(),
            scalar: Default::default(),
            from_code: Default::default(),
            from_code_slots: Default::default(),
            request_ops: Vec::new(),
            local_vars: Vec::new(),
            state_machine_back_edge: None,
        }
    }

    /// Whether `i` is part of one of Strata's requests for a descriptor.
    pub(crate) fn is_request(&self, i: &SsaInst) -> bool {
        self.request_ops.iter().any(|r| r.contains(&i.id.0))
    }

    pub fn new_block(&mut self) -> usize {
        let id = self.blocks.len();
        self.blocks.push(SsaBlock {
            id,
            insts: Vec::new(),
            term: Terminator::Return,
        });
        id
    }
}

/// Walks SSA def-use chains (through phis, selects, and lane extracts) to identify
/// typed-buffer / BDA descriptor slots whose whole-dword loads are consumed
/// exclusively as 16-bit halves (`HalfToF32`, 16-bit `BfeU32`, `& 0xFFFF`, or
/// `>> 16`). Returns sorted slot indices so the host can bind `R16_UINT` views.
pub fn analyze_halves_only(module: &SsaModule) -> Vec<u32> {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    // Map ValueId.0 -> constant u32 value when known.
    let mut const_u32: BTreeMap<u32, u32> = BTreeMap::new();
    // Map ValueId.0 -> list of (consumer_result_id, consumer_op).
    let mut uses: BTreeMap<u32, Vec<(u32, &SsaOp)>> = BTreeMap::new();
    let mut slot_defs: BTreeMap<u32, Vec<u32>> = BTreeMap::new();

    for blk in &module.blocks {
        for inst in &blk.insts {
            if let SsaOp::ConstU32(c) = inst.op {
                const_u32.insert(inst.id.0, c);
            }
            if let SsaOp::PushConstSgpr(slot) = inst.op {
                slot_defs
                    .entry(u32::from(slot))
                    .or_default()
                    .push(inst.id.0);
            }
            if let SsaOp::ImageFetch { slot, .. } = inst.op {
                slot_defs.entry(slot).or_default().push(inst.id.0);
            }
            if let SsaOp::BdaLoad { .. } = inst.op {
                slot_defs.entry(0).or_default().push(inst.id.0);
            }
            let dst = inst.id.0;
            let mut record = |v: ValueId| {
                uses.entry(v.0).or_default().push((dst, &inst.op));
            };
            match &inst.op {
                SsaOp::Alu { args, .. } => {
                    for &a in args {
                        record(a);
                    }
                }
                SsaOp::BfeU32 { src, offset, width } => {
                    record(*src);
                    record(*offset);
                    record(*width);
                }
                SsaOp::AndU32(a, b)
                | SsaOp::OrU32(a, b)
                | SsaOp::XorU32(a, b)
                | SsaOp::AddU32(a, b)
                | SsaOp::SubU32(a, b)
                | SsaOp::ShlU32(a, b)
                | SsaOp::LshrU32(a, b) => {
                    record(*a);
                    record(*b);
                }
                SsaOp::HalfToF32(v) | SsaOp::ExtractLane(v, _) => {
                    record(*v);
                }
                SsaOp::SelectU32 { cond, t, f } => {
                    record(*cond);
                    record(*t);
                    record(*f);
                }
                SsaOp::Phi { incoming } => {
                    for &(_, v) in incoming {
                        record(v);
                    }
                }
                _ => {}
            }
        }
    }

    let mut half_slots = BTreeSet::new();
    for (slot, defs) in slot_defs {
        let mut has_half_use = false;
        let mut has_non_half_use = false;
        let mut visited = BTreeSet::new();
        let mut worklist = VecDeque::new();
        for v in defs {
            if visited.insert(v) {
                worklist.push_back(v);
            }
        }
        while let Some(v) = worklist.pop_front() {
            let Some(consumers) = uses.get(&v) else {
                continue;
            };
            for &(dst, op) in consumers {
                match op {
                    SsaOp::Phi { .. } | SsaOp::ExtractLane(_, _) => {
                        if visited.insert(dst) {
                            worklist.push_back(dst);
                        }
                    }
                    SsaOp::SelectU32 { t, f, .. } if t.0 == v || f.0 == v => {
                        if visited.insert(dst) {
                            worklist.push_back(dst);
                        }
                    }
                    SsaOp::HalfToF32(_) => {
                        has_half_use = true;
                    }
                    SsaOp::BfeU32 { src, width, .. } if src.0 == v => {
                        if const_u32.get(&width.0).is_none_or(|&w| w <= 16) {
                            has_half_use = true;
                        } else {
                            has_non_half_use = true;
                        }
                    }
                    SsaOp::AndU32(a, b) => {
                        let other = if a.0 == v { b.0 } else { a.0 };
                        if const_u32.get(&other).is_none_or(|&m| m <= 0xFFFF) {
                            has_half_use = true;
                        } else {
                            has_non_half_use = true;
                        }
                    }
                    SsaOp::LshrU32(a, b) if a.0 == v => {
                        if const_u32.get(&b.0) == Some(&16) {
                            has_half_use = true;
                        } else {
                            has_non_half_use = true;
                        }
                    }
                    _ => {
                        has_non_half_use = true;
                    }
                }
            }
        }
        if has_half_use && !has_non_half_use {
            half_slots.insert(slot);
        }
    }
    half_slots.into_iter().collect()
}

/// RPO CFG dataflow pass for `s_round_mode` / `MODE[3:2]` (f16/f64 rounding).
/// Computes the deterministic joined `MODE` register across reachable blocks.
pub fn propagate_float_mode_rpo(block_modes: &[u32], default_mode: u32) -> u32 {
    let mut joined = default_mode;
    for &m in block_modes {
        if m != default_mode {
            joined = (joined & !0xFF) | (m & 0xFF);
        }
    }
    joined
}

/// Clamps image array slice and mip LOD to valid hardware bounds (`v_div_fixup` /
/// waterfall / LOD slice clamping).
pub fn clamp_lod_and_slice(lod: f32, max_lod: f32, slice: i32, array_layers: u32) -> (f32, u32) {
    let clamped_lod = if lod.is_nan() {
        0.0
    } else {
        lod.clamp(0.0, max_lod.max(0.0))
    };
    let max_slice = array_layers.saturating_sub(1) as i32;
    let clamped_slice = slice.clamp(0, max_slice) as u32;
    (clamped_lod, clamped_slice)
}

impl SsaModule {
    pub fn emit(&mut self, block: usize, ty: Ty, op: SsaOp) -> ValueId {
        if matches!(
            op,
            SsaOp::LdsLoadU32 { .. }
                | SsaOp::LdsStoreU32 { .. }
                | SsaOp::LdsAtomicAddU32 { .. }
                | SsaOp::LdsAtomic { .. }
                | SsaOp::Alu {
                    op: crate::alu::AluOp::Rmw { lds: true, .. },
                    ..
                }
        ) {
            self.uses_lds = true;
        }
        if matches!(op, SsaOp::WaveBallot64(_) | SsaOp::WaveBallot64Paired(_, _)) {
            self.uses_wave64_ballot = true;
        }
        let id = ValueId(self.next_id);
        self.next_id += 1;
        if !self.from_code.is_empty() {
            self.follow_code_address(id, &op);
        }
        if let SsaOp::ConstU32(c) = op {
            self.const_u32.insert(id, c);
        } else if let SsaOp::ConstF32(bits) = op {
            self.const_f32.insert(id, bits);
        }
        self.blocks[block].insts.push(SsaInst {
            id,
            ty,
            op,
            dead: false,
        });
        id
    }

    /// Notes `id` in [`Self::from_code`] if `op` makes it from an address in the
    /// program's code: added to, moved, chosen or taken from a lane. What is
    /// loaded from there is no such address.
    fn follow_code_address(&mut self, id: ValueId, op: &SsaOp) {
        if let SsaOp::LocalLoad { slot } = op {
            if self.from_code_slots.contains(slot) {
                self.from_code.insert(id);
            }
            return;
        }
        let carries = matches!(
            op,
            SsaOp::Phi { .. }
                | SsaOp::PackU64 { .. }
                | SsaOp::UnpackLoU64(_)
                | SsaOp::AddU32(..)
                | SsaOp::SubU32(..)
                | SsaOp::AddU64(..)
                | SsaOp::SelectU32 { .. }
                | SsaOp::WaveReadFirstLane(_)
                | SsaOp::Alu { .. }
                | SsaOp::LocalStore { .. }
        );
        if !carries {
            return;
        }
        let mut found = false;
        crate::opt::for_each_operand(op, |v| found |= self.from_code.contains(&v));
        if found {
            if let SsaOp::LocalStore { slot, .. } = op {
                self.from_code_slots.insert(*slot);
            }
            self.from_code.insert(id);
        }
    }

    pub fn live_inst_count(&self) -> usize {
        self.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| !i.dead)
            .count()
    }
}

struct OpenRegion {
    target_dw: usize,
    header_block: usize,
    merge_block: usize,
    pre_vgpr: HashMap<u8, ValueId>,
    pre_sgpr: HashMap<u8, ValueId>,
    /// Lane masks, EXEC, VCC and SCC on entry: a skipped body leaves them as
    /// they were, so each one the body changes needs a phi too.
    pre_mask: HashMap<u8, ValueId>,
    pre_exec: ValueId,
    pre_vcc: ValueId,
    pre_vcc_ballot64: Option<ValueId>,
    pre_scc: ValueId,
    pre_exec_all_true: bool,
}

/// A register a loop header may need a phi for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoopReg {
    V(u8),
    S(u8),
    Mask(u8),
    Exec,
    Vcc,
    Scc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopKind {
    /// Conditional back edge at the bottom.
    DoWhile,
    /// Forward exit test at the top (`test_pc`), unconditional back edge.
    While { test_pc: usize },
}

#[derive(Debug, Clone, Copy)]
struct LoopInfo {
    header_pc: usize,
    latch_pc: usize,
    kind: LoopKind,
}

struct OpenLoop {
    info: LoopInfo,
    header_block: usize,
    merge_block: usize,
    /// `(register, phi value)`; the phi's second incoming is patched at the latch.
    phis: Vec<(LoopReg, ValueId)>,
    regions_depth: usize,
    /// Mid-body break edges into `merge_block`: `(break_block, reg_values_at_break)`.
    break_edges: Vec<(usize, HashMap<LoopReg, ValueId>)>,
}

pub(crate) fn is_branch(inst: &Inst) -> Option<usize> {
    match inst {
        Inst::SCBranchExecz { target_dw }
        | Inst::SCBranchExecnz { target_dw }
        | Inst::SCBranchScc { target_dw, .. }
        | Inst::SCBranchVccz { target_dw }
        | Inst::SCBranchVccnz { target_dw }
        | Inst::SBranch { target_dw } => Some(*target_dw),
        _ => None,
    }
}

/// Natural loops of the program, by header pc. One back edge per header,
/// properly nested; anything else is irreducible here.
fn find_loops(program: &[DecodedInst]) -> Result<HashMap<usize, LoopInfo>, LowerError> {
    let index_of: HashMap<usize, usize> =
        program.iter().enumerate().map(|(i, d)| (d.pc, i)).collect();
    let mut loops: HashMap<usize, LoopInfo> = HashMap::default();
    for (i, di) in program.iter().enumerate() {
        let Some(target) = is_branch(&di.inst) else {
            continue;
        };
        if target > di.pc {
            continue;
        }
        let bad = || LowerError::UnsupportedBranch {
            pc: di.pc,
            target_dw: target,
        };
        let &header_idx = index_of.get(&target).ok_or_else(bad)?;
        if loops.contains_key(&target) {
            return Err(bad()); // a second back edge (`continue`)
        }
        let kind = if matches!(di.inst, Inst::SBranch { .. }) {
            // A while-loop: the header must test and leave for just past the back edge.
            let exit_pc = program.get(i + 1).map_or(di.pc + 1, |n| n.pc);
            let test = &program[header_idx];
            match is_branch(&test.inst) {
                Some(t) if t == exit_pc && !matches!(test.inst, Inst::SBranch { .. }) => {
                    LoopKind::While { test_pc: test.pc }
                }
                _ => return Err(bad()),
            }
        } else {
            LoopKind::DoWhile
        };
        loops.insert(
            target,
            LoopInfo {
                header_pc: target,
                latch_pc: di.pc,
                kind,
            },
        );
    }
    // Loops must nest: no two intervals may partially overlap.
    let spans: Vec<(usize, usize)> = loops.values().map(|l| (l.header_pc, l.latch_pc)).collect();
    for &(a0, a1) in &spans {
        for &(b0, b1) in &spans {
            if a0 < b0 && b0 <= a1 && a1 < b1 {
                return Err(LowerError::UnsupportedBranch {
                    pc: a1,
                    target_dw: a0,
                });
            }
        }
    }
    Ok(loops)
}

/// The attributes `v_interp_*_f16` reads, as bits. SPI_PS_INPUT_CNTL makes
/// those, and only those, `FP16_INTERP_MODE` inputs: each dword a vertex
/// exported is two halves, which are interpolated apart. Interpolated as one
/// float the dword is noise.
fn half_attrs(insts: &[DecodedInst]) -> u64 {
    insts.iter().fold(0, |set, i| match i.inst {
        Inst::Ext(crate::rdna2::ExtInst::InterpF16 { attr, .. }) => set | 1u64 << (attr & 63),
        _ => set,
    })
}

/// The f16 word of an inline float constant, given as its f32 bits.
fn inline_f16(f32_bits: u32) -> u32 {
    if f32_bits == 0x3e22_f983 {
        return 0x3118; // 1 / (2 * pi)
    }
    // The others are +-0.5, 1, 2 and 4: only the exponent is rebased.
    let sign = (f32_bits >> 16) & 0x8000;
    let exp = ((f32_bits >> 23) & 0xff).wrapping_sub(112) & 0x1f;
    sign | (exp << 10)
}

/// The part of an instruction after its operation: what its modifiers make
/// of the result, for the lanes EXEC has on only.
#[derive(Debug, Clone, Copy)]
struct ResultMods {
    /// VOP3 / SDWA `omod` and `clamp` on an f32 result.
    float: Option<Vop3Mods>,
    /// SDWA `dst_sel` and `dst_unused`.
    place: Option<(u8, u8)>,
}

struct Builder {
    /// [`BuildOptions::relative_vgprs`].
    relative_vgprs: BTreeSet<u8>,
    m: SsaModule,
    cur_block: usize,
    sgpr: HashMap<u8, ValueId>,
    vgpr: HashMap<u8, ValueId>,
    mask_lanes: HashMap<u8, ValueId>,
    vcc_lane: ValueId,
    vcc_ballot64: Option<ValueId>,
    exec_lane: ValueId,
    exec_is_all_true: bool,
    /// A pixel wave's reduction on its way to a `v_readlane`.
    reduce: crate::own_lanes::ReduceChain,
    scc: ValueId,
    loops: HashMap<usize, LoopInfo>,
    open_loops: Vec<OpenLoop>,
    /// Registers each loop header must phi beyond those live at its entry
    /// (from an earlier attempt); `missing` collects the ones found lacking.
    extra_phis: HashMap<usize, BTreeSet<LoopReg>>,
    missing: HashMap<usize, BTreeSet<LoopReg>>,
    spill_frame: crate::spill::SpillFrame,
    image_slots: HashMap<usize, SlotPlan>,
    /// The run-time slot offset the image instruction being lowered adds
    /// to its slot (set by `image_slot`).
    pending_slot_index: Option<ValueId>,
    /// The words of 4-dword loads at a computed offset: the load, which of
    /// its words, and its address.
    picked_words: HashMap<ValueId, (ValueId, u8, ValueId, u32)>,
    /// The sampler table the last image operation picks its S# from.
    pending_sampler_pick: Option<SamplerPick>,
    /// Lookups of T#s by their words ([`Self::dyn_pick`]), by the words'
    /// values and bank: the block after each, its entry and whether it
    /// missed, for later accesses in that block with the same words.
    dyn_lookups: HashMap<(Vec<ValueId>, u32), (usize, ValueId, ValueId)>,
    /// Operand reads replaced by a modified value (DPP / SDWA sources).
    src_override: Vec<(Operand, ValueId)>,
    /// VOP3 source modifiers applied to the next reads, by read order.
    read_mods: Option<(Vop3Mods, u8)>,
    /// The operands read now are half floats: an inline constant is its f16
    /// word and the sign is bit 15.
    src16: bool,
    /// What a vector result goes through before the lanes EXEC has on take it.
    result_mods: Option<ResultMods>,
    /// Pixel inputs (`v_interp` attributes) that hold packed halves: what
    /// `v_interp_*_f16` reads. They are read per vertex.
    half_attrs: u64,
    /// SGPRs (pair low halves) holding `s_getpc_b64`-relative byte addresses.
    pc_rel: HashMap<u8, u32>,
    /// Constant data after the program (dword index -> word).
    const_words: HashMap<u32, u32>,
    /// The same as one table ([`alu_lower::code_table`]).
    code_table: Option<(u32, std::sync::Arc<[u32]>)>,
    float_mode: u32,
    /// First pc past the entry prefix where constant `MODE` changes apply
    /// shader-wide ([`alu_lower::mode_prefix_end`]); 0 disables them.
    mode_prefix_end: usize,
    /// When lowering a large state-machine block with `Function`-scope locals,
    /// maps each carried register to its `SsaModule::local_vars` slot.
    local_slots: HashMap<LoopReg, u32>,
    /// Entry-block values loaded from `local_slots` for the current state block.
    local_loaded: HashMap<LoopReg, ValueId>,
    /// Head basic block of the current state (where lazy `LocalLoad`s are placed
    /// so they dominate any sub-blocks created by `guarded`/`load_where`).
    local_entry_blk: Option<usize>,
    /// Reads of a register nothing wrote share one value per register
    /// ([`Self::initial_regs`]), so paths that never wrote it agree.
    one_initial_value: bool,
    initial_regs: HashMap<LoopReg, ValueId>,
}

impl Builder {
    fn reg_value(&mut self, r: LoopReg) -> ValueId {
        match r {
            LoopReg::V(v) => self.read_vgpr(v),
            LoopReg::S(s) => self.read_sgpr(s),
            LoopReg::Mask(s) => match self.mask_lanes.get(&s) {
                Some(&v) => v,
                None => {
                    let v = if self.sgpr.contains_key(&s) {
                        self.lane_of_number(s)
                    } else {
                        self.m.emit(0, Ty::Bool, SsaOp::ConstBool(true))
                    };
                    self.mask_lanes.insert(s, v);
                    v
                }
            },
            LoopReg::Exec => self.exec_lane,
            LoopReg::Vcc => self.vcc_lane,
            LoopReg::Scc => self.scc,
        }
    }

    /// Settles the entry values of the lane masks in `regs` before any of
    /// its numbers is read: a register nothing wrote yet is every lane (as
    /// [`Self::initial_reg`] says), and reading its number first would make
    /// it look written.
    fn settle_masks(&mut self, regs: &BTreeSet<LoopReg>) {
        for &r in regs {
            if matches!(r, LoopReg::Mask(_)) {
                self.reg_value(r);
            }
        }
    }

    fn set_reg(&mut self, r: LoopReg, v: ValueId) {
        match r {
            LoopReg::V(x) => {
                self.vgpr.insert(x, v);
            }
            LoopReg::S(x) => {
                self.sgpr.insert(x, v);
            }
            LoopReg::Mask(x) => {
                self.mask_lanes.insert(x, v);
            }
            LoopReg::Exec => self.exec_lane = v,
            LoopReg::Vcc => {
                self.vcc_lane = v;
                self.vcc_ballot64 = None;
            }
            LoopReg::Scc => self.scc = v,
        }
    }

    fn known_regs(&self) -> BTreeSet<LoopReg> {
        let mut regs: BTreeSet<LoopReg> = [LoopReg::Exec, LoopReg::Vcc, LoopReg::Scc].into();
        regs.extend(self.vgpr.keys().map(|&v| LoopReg::V(v)));
        regs.extend(self.sgpr.keys().map(|&s| LoopReg::S(s)));
        regs.extend(self.mask_lanes.keys().map(|&s| LoopReg::Mask(s)));
        regs
    }

    fn reg_ty(r: LoopReg) -> Ty {
        match r {
            LoopReg::V(_) | LoopReg::S(_) => Ty::U32,
            LoopReg::Mask(_) | LoopReg::Exec | LoopReg::Vcc | LoopReg::Scc => Ty::Bool,
        }
    }

    /// Wave-uniform VCC test: whether any active lane has its VCC bit set.
    fn vcc_any(&mut self) -> ValueId {
        let blk = self.cur_block;
        self.m.emit(blk, Ty::Bool, SsaOp::WaveAny(self.vcc_lane))
    }

    /// Condition under which a conditional branch is *not* taken (the lane
    /// falls through). `None` for an unconditional branch.
    fn fallthrough_cond(&mut self, inst: &Inst) -> Option<ValueId> {
        let blk = self.cur_block;
        Some(match inst {
            Inst::SCBranchExecz { .. } => self.exec_lane,
            Inst::SCBranchExecnz { .. } => {
                self.m
                    .emit(blk, Ty::Bool, SsaOp::LogicalNot(self.exec_lane))
            }
            Inst::SCBranchScc { on_one, .. } => {
                if *on_one {
                    self.m.emit(blk, Ty::Bool, SsaOp::LogicalNot(self.scc))
                } else {
                    self.scc
                }
            }
            Inst::SCBranchVccz { .. } => self.vcc_any(),
            Inst::SCBranchVccnz { .. } => {
                let any = self.vcc_any();
                self.m.emit(blk, Ty::Bool, SsaOp::LogicalNot(any))
            }
            _ => return None,
        })
    }

    /// Opens the loop whose header is at the current pc.
    fn start_loop(&mut self, info: LoopInfo, regions_depth: usize, test: Option<&Inst>) {
        let preheader = self.cur_block;
        let header = self.m.new_block();
        let body = self.m.new_block();
        let merge = self.m.new_block();
        self.m.blocks[preheader].term = Terminator::Branch(header);

        let mut regs = self.known_regs();
        if let Some(extra) = self.extra_phis.get(&info.header_pc) {
            regs.extend(extra.iter().copied());
        }
        let mut phis = Vec::with_capacity(regs.len());
        self.settle_masks(&regs);
        for r in regs {
            let before = self.reg_value(r);
            let phi = self.m.emit(
                header,
                Self::reg_ty(r),
                SsaOp::Phi {
                    incoming: vec![(preheader, before), (preheader, before)],
                },
            );
            self.set_reg(r, phi);
            phis.push((r, phi));
        }
        self.exec_is_all_true = false;
        self.vcc_ballot64 = None;
        self.cur_block = header;
        let cond = test.and_then(|t| self.fallthrough_cond(t));
        self.m.blocks[header].term = Terminator::Loop {
            cond,
            body,
            merge,
            continue_block: usize::MAX,
        };
        self.cur_block = body;
        self.open_loops.push(OpenLoop {
            info,
            header_block: header,
            merge_block: merge,
            phis,
            regions_depth,
            break_edges: Vec::new(),
        });
    }

    /// Closes the innermost loop at its back edge `inst`.
    fn close_loop(
        &mut self,
        pc: usize,
        inst: &Inst,
        regions_depth: usize,
    ) -> Result<(), LowerError> {
        let target = is_branch(inst).unwrap_or(pc);
        let bad = LowerError::UnsupportedBranch {
            pc,
            target_dw: target,
        };
        let Some(open) = self.open_loops.pop() else {
            return Err(bad);
        };
        if open.info.latch_pc != pc || regions_depth != open.regions_depth {
            // A region opened inside the body is still open: a break.
            return Err(bad);
        }
        let blk = self.cur_block;
        let cond = match open.info.kind {
            LoopKind::DoWhile => {
                if matches!(inst, Inst::SCBranchExecz { .. }) {
                    return Err(bad); // "loop while no lane is active"
                }
                let stay = self.fallthrough_cond(inst).ok_or(bad)?;
                Some(self.m.emit(blk, Ty::Bool, SsaOp::LogicalNot(stay)))
            }
            LoopKind::While { .. } => None,
        };
        let latch = self.m.new_block();
        self.m.blocks[blk].term = Terminator::Branch(latch);
        self.m.blocks[latch].term = Terminator::BackEdge {
            cond,
            header: open.header_block,
            exit: open.merge_block,
        };
        if let Terminator::Loop { continue_block, .. } = &mut self.m.blocks[open.header_block].term
        {
            *continue_block = latch;
        }

        // Patch each phi's back-edge incoming; note registers the body
        // defined that the header did not phi (the caller retries with them).
        let phi_regs: BTreeSet<LoopReg> = open.phis.iter().map(|(r, _)| *r).collect();
        for &(r, phi) in &open.phis {
            let now = self.reg_value(r);
            if let Some(inst) = self.m.blocks[open.header_block]
                .insts
                .iter_mut()
                .find(|i| i.id == phi)
                && let SsaOp::Phi { incoming } = &mut inst.op
            {
                incoming[1] = (latch, now);
            }
        }
        let lacking: BTreeSet<LoopReg> = self.known_regs().difference(&phi_regs).copied().collect();
        if !lacking.is_empty() {
            self.missing
                .entry(open.info.header_pc)
                .or_default()
                .extend(lacking);
        }

        self.cur_block = open.merge_block;
        if !open.break_edges.is_empty() {
            // Merge register values arriving from the normal loop exit and all mid-body breaks.
            let normal_pred = match open.info.kind {
                LoopKind::While { .. } => open.header_block,
                LoopKind::DoWhile => latch,
            };
            let is_while = matches!(open.info.kind, LoopKind::While { .. });
            for &(r, header_phi) in &open.phis {
                let normal_val = if is_while {
                    header_phi
                } else {
                    self.reg_value(r)
                };
                let mut incoming = Vec::with_capacity(1 + open.break_edges.len());
                incoming.push((normal_pred, normal_val));
                for (break_blk, break_regs) in &open.break_edges {
                    let v = break_regs.get(&r).copied().unwrap_or(header_phi);
                    incoming.push((*break_blk, v));
                }
                let merge_phi =
                    self.m
                        .emit(open.merge_block, Self::reg_ty(r), SsaOp::Phi { incoming });
                self.set_reg(r, merge_phi);
            }
        } else if matches!(open.info.kind, LoopKind::While { .. }) {
            // The merge is reached from the header: its values are the phis.
            for &(r, phi) in &open.phis {
                self.set_reg(r, phi);
            }
        }
        self.exec_is_all_true = false;
        self.vcc_ballot64 = None;
        Ok(())
    }

    /// The registers the hardware sets besides the user data and the first
    /// VGPRs: mesh ([`Self::seed_mesh_wave_info`]) and compute.
    fn seed_system_registers(&mut self, opts: &BuildOptions, wave: &WaveAnalysis) {
        let wave64 = match self.m.stage_config.console_wave {
            32 => false,
            64 => true,
            _ => wave.is_wave64,
        };
        self.seed_mesh_wave_info(wave64);
        if let Some(inputs) = opts.compute_inputs {
            self.seed_compute_inputs(&inputs, wave64);
        }
    }

    /// A compute program's thread and group ids, where its container says
    /// they arrive ([`crate::compute_inputs`]).
    fn seed_compute_inputs(&mut self, inputs: &crate::compute_inputs::ComputeInputs, wave64: bool) {
        if self.m.stage != Stage::Compute {
            return;
        }
        for axis in 0..inputs.thread_id_vgprs() {
            let id = self.m.emit(0, Ty::U32, SsaOp::LocalThreadId(axis));
            self.vgpr.insert(axis, id);
        }
        let (groups, info) = inputs.system_sgprs();
        for (axis, sgpr) in (0u8..).zip(groups) {
            if let Some(s) = sgpr {
                let id = self.m.emit(0, Ty::U32, SsaOp::GroupId(axis));
                self.sgpr.insert(s, id);
            }
        }
        if let Some(s) = info {
            // TG_SIZE: the group's wave count in bits 0-5, the wave's ordered id
            // in bits 6-11 and its index in bits 20-24.
            let shift = if wave64 { 6 } else { 5 };
            let threads: u32 = inputs.threads.iter().product();
            let waves = threads.div_ceil(1 << shift);
            let tid = self.m.emit(0, Ty::U32, SsaOp::LocalThreadIndex);
            let mut k = |v: u32| self.m.emit(0, Ty::U32, SsaOp::ConstU32(v));
            let (shift, six, twenty, waves) = (k(shift), k(6), k(20), k(waves));
            let wave = self.m.emit(0, Ty::U32, SsaOp::LshrU32(tid, shift));
            let ordered = self.m.emit(0, Ty::U32, SsaOp::ShlU32(wave, six));
            let index = self.m.emit(0, Ty::U32, SsaOp::ShlU32(wave, twenty));
            let ids = self.m.emit(0, Ty::U32, SsaOp::OrU32(ordered, index));
            let value = self.m.emit(0, Ty::U32, SsaOp::OrU32(ids, waves));
            self.sgpr.insert(s, value);
        }
    }

    /// A mesh (NGG) program's merged wave info in `s3`: the wave's index in
    /// its thread group at bits 24-27 (the lane counts it also holds on
    /// console are read by no program). Unset, `s3` read as push constant 3:
    /// every wave of a group computed wave 0's vertices and primitives.
    fn seed_mesh_wave_info(&mut self, wave64: bool) {
        if self.m.stage != Stage::Mesh {
            return;
        }
        let tid = self.m.emit(0, Ty::U32, SsaOp::LocalThreadIndex);
        let shift = self
            .m
            .emit(0, Ty::U32, SsaOp::ConstU32(if wave64 { 6 } else { 5 }));
        let wave = self.m.emit(0, Ty::U32, SsaOp::LshrU32(tid, shift));
        let k24 = self.m.emit(0, Ty::U32, SsaOp::ConstU32(24));
        let info = self.m.emit(0, Ty::U32, SsaOp::ShlU32(wave, k24));
        self.sgpr.insert(3, info);
    }

    fn ensure_local_slot(&mut self, r: LoopReg) -> u32 {
        ensure_local_slot(&mut self.m, &mut self.local_slots, r)
    }

    fn load_local_reg(&mut self, r: LoopReg) -> Option<ValueId> {
        let entry_blk = self.local_entry_blk?;
        let slot = match r {
            LoopReg::S(_) | LoopReg::V(_) => self.ensure_local_slot(r),
            _ => *self.local_slots.get(&r)?,
        };
        let val = self
            .m
            .emit(entry_blk, Self::reg_ty(r), SsaOp::LocalLoad { slot });
        self.local_loaded.insert(r, val);
        Some(val)
    }

    fn read_sgpr(&mut self, idx: u8) -> ValueId {
        if let Some(&v) = self.sgpr.get(&idx) {
            return v;
        }
        if let Some(v) = self.load_local_reg(LoopReg::S(idx)) {
            self.sgpr.insert(idx, v);
            return v;
        }
        if self.one_initial_value {
            return self.initial_reg(LoopReg::S(idx));
        }
        // Only hardware user SGPRs (`s0..=s31`) live in the push-constant block.
        // Higher SGPRs (`s32..=s105`) are working/scratch scalar registers; emitting
        // `PushConstSgpr(idx)` for them caused out-of-bounds push reads (e.g.
        // `PS_BakeDecorations_0000_b1e4d949` reading bits 32..=46 in `0x4dffef73f707`,
        // forcing `uint[40]` and reading past the push block on RX 580).
        let v = if idx < 32 {
            self.m.emit(0, Ty::U32, SsaOp::PushConstSgpr(idx))
        } else {
            self.m.emit(0, Ty::U32, SsaOp::ConstU32(0))
        };
        self.sgpr.insert(idx, v);
        v
    }

    fn read_vgpr(&mut self, idx: u8) -> ValueId {
        self.m.read_vgprs[usize::from(idx >> 6)] |= 1 << (idx & 63);
        if let Some(&v) = self.vgpr.get(&idx) {
            return v;
        }
        if let Some(v) = self.load_local_reg(LoopReg::V(idx)) {
            self.vgpr.insert(idx, v);
            return v;
        }
        if self.one_initial_value {
            return self.initial_reg(LoopReg::V(idx));
        }
        let v = self.m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        self.vgpr.insert(idx, v);
        v
    }

    fn write_vgpr(&mut self, dst: u8, val: ValueId) {
        let val = match self.result_mods {
            Some(m) => self.modified_result(dst, val, m),
            None => val,
        };
        if self.exec_is_all_true {
            self.vgpr.insert(dst, val);
        } else {
            let old = self.read_vgpr(dst);
            let sel = self.m.emit(
                self.cur_block,
                Ty::U32,
                SsaOp::SelectU32 {
                    cond: self.exec_lane,
                    t: val,
                    f: old,
                },
            );
            self.vgpr.insert(dst, sel);
        }
    }

    fn read_op_u32(&mut self, op: Operand) -> ValueId {
        if let Some(i) = self.src_override.iter().position(|(o, _)| *o == op) {
            return self.src_override.remove(i).1;
        }
        let v = match op {
            Operand::InlineFloat(f) if self.src16 => self.konst(inline_f16(f)),
            _ => self.read_op_u32_raw(op),
        };
        match self.read_mods.as_mut() {
            Some((mods, idx)) => {
                let (mods, i) = (*mods, *idx);
                *idx += 1;
                self.in_mods(v, mods, i)
            }
            None => v,
        }
    }

    fn read_op_u32_raw(&mut self, op: Operand) -> ValueId {
        let b = self.cur_block;
        match op {
            Operand::Sgpr(s) => self.read_sgpr(s),
            Operand::Vgpr(v) => self.read_vgpr(v),
            Operand::InlineInt(i) => self.m.emit(b, Ty::U32, SsaOp::ConstU32(i as u32)),
            Operand::InlineFloat(bits) => self.m.emit(b, Ty::U32, SsaOp::ConstU32(bits)),
            Operand::Literal(lit) => self.m.emit(b, Ty::U32, SsaOp::ConstU32(lit)),
            // VCC doubles as two plain registers, whose numbers no lane mask
            // could hold for the lanes that do not run.
            Operand::VccLo if self.vcc_is_number(106) => self.read_sgpr(106),
            Operand::VccHi if self.vcc_is_number(107) => self.read_sgpr(107),
            Operand::VccLo => {
                let mask64 = self.ensure_vcc_ballot64();
                self.m.emit(b, Ty::U32, SsaOp::UnpackLoU64(mask64))
            }
            Operand::VccHi => {
                let mask64 = self.ensure_vcc_ballot64();
                self.m.emit(b, Ty::U32, SsaOp::UnpackHiU64(mask64))
            }
            Operand::ExecLo => {
                let mask64 = self.m.emit(b, Ty::U64, SsaOp::WaveBallot64(self.exec_lane));
                self.m.emit(b, Ty::U32, SsaOp::UnpackLoU64(mask64))
            }
            Operand::ExecHi => {
                let mask64 = self.m.emit(b, Ty::U64, SsaOp::WaveBallot64(self.exec_lane));
                self.m.emit(b, Ty::U32, SsaOp::UnpackHiU64(mask64))
            }
            Operand::Scc => {
                let one = self.m.emit(b, Ty::U32, SsaOp::ConstU32(1));
                let zero = self.m.emit(b, Ty::U32, SsaOp::ConstU32(0));
                self.m.emit(
                    b,
                    Ty::U32,
                    SsaOp::SelectU32 {
                        cond: self.scc,
                        t: one,
                        f: zero,
                    },
                )
            }
            Operand::M0 => self.read_sgpr(124),
        }
    }

    /// Whether `sgpr` keeps VCC's half `reg` ([`Self::write_mask_bits`]).
    fn vcc_is_number(&self, reg: u8) -> bool {
        let kept = self.sgpr.contains_key(&reg)
            || (self.local_entry_blk.is_some() && self.local_slots.contains_key(&LoopReg::S(reg)));
        kept && (reg == 106 || self.m.stage_config.console_wave != 0)
    }

    fn ensure_vcc_ballot64(&mut self) -> ValueId {
        if let Some(id) = self.vcc_ballot64 {
            return id;
        }
        let id = self
            .m
            .emit(self.cur_block, Ty::U64, SsaOp::WaveBallot64(self.vcc_lane));
        self.vcc_ballot64 = Some(id);
        id
    }

    /// The location and component a `v_interp` attribute channel has.
    fn input_place(&self, attr: u8, chan: u8) -> (u8, u8) {
        self.m
            .stage_config
            .sig_registers
            .iter()
            .find(|r| r.param_index == attr)
            .map(|r| (r.location as u8, ((r.component as u8) + chan).min(3)))
            .unwrap_or((attr, chan))
    }

    fn read_mask_lane(&mut self, op: Operand) -> ValueId {
        let b = self.cur_block;
        match op {
            // In wave32 `vcc_hi` is no part of VCC.
            Operand::VccHi if self.m.stage_config.console_wave == 32 => {
                let bits = self.read_op_u32_raw(op);
                self.own_bit_u32(bits)
            }
            Operand::VccLo | Operand::VccHi => self.vcc_lane,
            Operand::ExecLo | Operand::ExecHi => self.exec_lane,
            Operand::Sgpr(s) => {
                if let Some(&v) = self.mask_lanes.get(&s) {
                    v
                } else if self.sgpr.contains_key(&s) {
                    self.lane_of_number(s)
                } else if let Some(v) = self.load_local_reg(LoopReg::Mask(s)) {
                    self.mask_lanes.insert(s, v);
                    v
                } else {
                    self.m.emit(b, Ty::Bool, SsaOp::ConstBool(true))
                }
            }
            Operand::InlineInt(i) => self.lane_of_const(i as i64 as u64),
            Operand::Literal(l) => self.lane_of_const(u64::from(l)),
            _ => self.m.emit(b, Ty::Bool, SsaOp::ConstBool(true)),
        }
    }

    /// This lane's bit of a constant mask.
    fn lane_of_const(&mut self, bits: u64) -> ValueId {
        let wave32 = self.m.stage_config.console_wave == 32;
        let all = if wave32 { 0xffff_ffff } else { u64::MAX };
        let bits = bits & all;
        if bits == 0 || bits == all || !self.m.stage.has_workgroup() {
            let b = self.cur_block;
            return self.m.emit(b, Ty::Bool, SsaOp::ConstBool(bits != 0));
        }
        let mut word = self.konst(bits as u32);
        if !wave32 {
            let high = self.konst((bits >> 32) as u32);
            let (k32, zero) = (self.konst(32), self.konst(0));
            let b = self.cur_block;
            let lane = self.m.emit(b, Ty::U32, SsaOp::LocalThreadIndex);
            let half = self.m.emit(b, Ty::U32, SsaOp::AndU32(lane, k32));
            let upper = self.cmp_u32(CmpOp::Ne, half, zero);
            word = self.m.emit(
                b,
                Ty::U32,
                SsaOp::SelectU32 {
                    cond: upper,
                    t: high,
                    f: word,
                },
            );
        }
        self.own_bit_u32(word)
    }

    /// A vector instruction's lane result as the mask it writes: 0 in the
    /// lanes outside EXEC. A `vccz` branch or a scalar read of the mask sees
    /// every lane, not just the active ones.
    pub(crate) fn active_lanes(&mut self, lane: ValueId) -> ValueId {
        if self.exec_is_all_true {
            return lane;
        }
        self.m.emit(
            self.cur_block,
            Ty::Bool,
            SsaOp::LogicalAnd(self.exec_lane, lane),
        )
    }

    fn cmp_u32(&mut self, op: CmpOp, a: ValueId, b: ValueId) -> ValueId {
        let ty = CmpType::U32;
        self.m
            .emit(self.cur_block, Ty::Bool, SsaOp::Cmp { op, ty, a, b })
    }

    /// SCC as the scalar logic and shift operations set it.
    fn set_scc_nonzero(&mut self, r: ValueId) {
        let zero = self.konst(0);
        self.scc = self.cmp_u32(CmpOp::Ne, r, zero);
    }

    fn write_mask_lane(&mut self, dst: u8, val: ValueId) {
        match dst {
            106 => {
                self.vcc_lane = val;
                self.vcc_ballot64 = Some(self.write_mask_bits(106, val));
            }
            126 => {
                self.exec_lane = val;
                self.exec_is_all_true = false;
            }
            s => {
                self.mask_lanes.insert(s, val);
                self.write_mask_bits(s, val);
            }
        }
    }

    /// Keeps the register's number in step with the lane mask written to it, so a later 32-bit
    /// scalar op or move reads this mask and not an older value. The console has one number per
    /// SGPR. Nothing is left of this where no one reads the number.
    fn write_mask_bits(&mut self, dst: u8, lane: ValueId) -> ValueId {
        let b = self.cur_block;
        let bits = self.m.emit(b, Ty::U64, SsaOp::WaveBallot64(lane));
        let lo = self.m.emit(b, Ty::U32, SsaOp::UnpackLoU64(bits));
        self.sgpr.insert(dst, lo);
        // A wave32 mask is one register: the next one is another value.
        if self.m.stage_config.console_wave == 64 {
            let hi = self.m.emit(b, Ty::U32, SsaOp::UnpackHiU64(bits));
            self.sgpr.insert(dst.wrapping_add(1), hi);
        }
        bits
    }

    /// Writes a 32-bit scalar result that is no lane mask. A mask the
    /// register held, or `VCC` / `EXEC` itself, takes the number's bits.
    pub(super) fn write_scalar(&mut self, dst: u8, v: ValueId) {
        if matches!(dst, 106 | 107 | 126 | 127) {
            self.write_mask_half_u32(dst, v);
        } else if self.mask_lanes.contains_key(&dst) {
            let lane = self.own_bit_u32(v);
            self.mask_lanes.insert(dst, lane);
        }
        self.sgpr.insert(dst, v);
    }

    /// Writes `v`, the result of the 32-bit logic op `op` (a move when
    /// `src1` is `None`), and the lane mask it makes of its operands' masks.
    /// Returns that mask where an operand held one.
    pub(super) fn write_logic_b32(
        &mut self,
        dst: u8,
        op: MaskOp,
        src0: Operand,
        src1: Option<Operand>,
        v: ValueId,
    ) -> Option<ValueId> {
        let masks = self.holds_mask(src0) || src1.is_some_and(|o| self.holds_mask(o));
        // A constant or a register that held a mask starts one as well.
        let starts = self.mask_lanes.contains_key(&dst)
            || (src1.is_none() && matches!(src0, Operand::InlineInt(-1 | 0)));
        let is_mask_dst = matches!(dst, 106 | 107 | 126 | 127);
        // One 32-bit half of a wave64 mask is not the whole mask.
        let whole = self.m.stage_config.console_wave == 32 || !self.m.stage.has_workgroup();
        if !masks && (is_mask_dst || !starts) || (is_mask_dst && !(whole && dst % 2 == 0)) {
            self.write_scalar(dst, v);
            return None;
        }
        let a = self.lane_of_operand(src0);
        let lane = match src1 {
            // How a console compiler writes a NOT.
            Some(Operand::InlineInt(-1)) if matches!(op, MaskOp::Xor | MaskOp::Nand) => {
                self.m.emit(self.cur_block, Ty::Bool, SsaOp::LogicalNot(a))
            }
            Some(o) => {
                let c = self.lane_of_operand(o);
                self.mask_op(op, a, c)
            }
            None => a,
        };
        self.set_logic_lane(dst, lane, v);
        masks.then_some(lane)
    }

    /// `s_cselect_b32` of a wave32 graphics program where an operand is a
    /// lane mask (`s_cselect_b32 s1, exec_lo, 0`): each lane selects its own
    /// bit. The number holds the host wave's lower half only, and read back as
    /// a mask it left the upper half's pixels without their lamps.
    pub(super) fn select_logic_b32(
        &mut self,
        dst: u8,
        src0: Operand,
        src1: Operand,
        v: ValueId,
    ) -> bool {
        if self.m.stage_config.console_wave != 32
            || self.m.stage.has_workgroup()
            || matches!(dst, 107 | 127)
            || !(self.holds_mask(src0) || self.holds_mask(src1))
        {
            return false;
        }
        let (t, f) = (self.lane_of_operand(src0), self.lane_of_operand(src1));
        let on = self.mask_op(MaskOp::And, self.scc, t);
        let not = self
            .m
            .emit(self.cur_block, Ty::Bool, SsaOp::LogicalNot(self.scc));
        let off = self.mask_op(MaskOp::And, not, f);
        let lane = self.mask_op(MaskOp::Or, on, off);
        self.set_logic_lane(dst, lane, v);
        true
    }

    /// The lane mask and the number a 32-bit logic op writes.
    fn set_logic_lane(&mut self, dst: u8, lane: ValueId, v: ValueId) {
        match dst {
            106 => {
                self.vcc_lane = lane;
                self.vcc_ballot64 = None;
            }
            126 => {
                self.exec_lane = lane;
                self.exec_is_all_true = false;
            }
            s => {
                self.mask_lanes.insert(s, lane);
            }
        }
        self.sgpr.insert(dst, v);
    }

    /// Sets SCC to whether a 32-bit logic op's result is not zero. A
    /// graphics wave may be wider than the number, so its mask answers.
    pub(super) fn set_scc_logic(&mut self, v: ValueId, lane: Option<ValueId>) {
        match lane {
            Some(l) if !self.m.stage.has_workgroup() => {
                self.scc = self.m.emit(self.cur_block, Ty::Bool, SsaOp::WaveAny(l));
            }
            _ => self.set_scc_nonzero(v),
        }
    }

    /// Whether `op` holds a lane mask as the per-lane booleans: `VCC`, `EXEC`,
    /// or an SGPR a mask was last written to.
    fn holds_mask(&self, op: Operand) -> bool {
        match op {
            Operand::VccLo | Operand::ExecLo => true,
            Operand::Sgpr(s) => {
                self.mask_lanes.contains_key(&s)
                    || (self.local_entry_blk.is_some()
                        && !self.sgpr.contains_key(&s)
                        && self.local_slots.contains_key(&LoopReg::Mask(s)))
            }
            _ => false,
        }
    }

    /// This lane's bit of the 32-bit scalar `val_u32` (bit `lane & 31`), as
    /// [`Self::write_mask_half_u32`] reads the low half.
    fn own_bit_u32(&mut self, val_u32: ValueId) -> ValueId {
        let b = self.cur_block;
        let c0 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(0));
        let bit = if self.m.stage.has_workgroup() {
            let local_idx = self.m.emit(b, Ty::U32, SsaOp::LocalThreadIndex);
            let c31 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(31));
            let c1 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(1));
            let bit_pos = self.m.emit(b, Ty::U32, SsaOp::AndU32(local_idx, c31));
            let shifted = self.m.emit(b, Ty::U32, SsaOp::LshrU32(val_u32, bit_pos));
            self.m.emit(b, Ty::U32, SsaOp::AndU32(shifted, c1))
        } else {
            val_u32
        };
        self.m.emit(
            b,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Ne,
                ty: CmpType::U32,
                a: bit,
                b: c0,
            },
        )
    }

    /// An operand of a 32-bit scalar logic op as this lane's boolean: a mask
    /// as it is, anything else as the lane's own bit of its value.
    fn lane_of_operand(&mut self, op: Operand) -> ValueId {
        if self.holds_mask(op) {
            return self.read_mask_lane(op);
        }
        let b = self.cur_block;
        match op {
            Operand::InlineInt(-1) | Operand::Literal(u32::MAX) => {
                self.m.emit(b, Ty::Bool, SsaOp::ConstBool(true))
            }
            Operand::InlineInt(0) | Operand::Literal(0) => {
                self.m.emit(b, Ty::Bool, SsaOp::ConstBool(false))
            }
            _ => {
                let v = self.read_op_u32_raw(op);
                self.own_bit_u32(v)
            }
        }
    }

    /// Updates the lower (`106`/`126`) or upper (`107`/`127`) 32-lane half of
    /// `VCC` or `EXEC` from a 32-bit scalar bitmask `val_u32`.
    pub(super) fn write_mask_half_u32(&mut self, dst: u8, val_u32: ValueId) {
        let is_exec = dst == 126 || dst == 127;
        let is_hi = dst == 107 || dst == 127;
        let b = self.cur_block;
        let old_lane = if is_exec {
            self.exec_lane
        } else {
            self.vcc_lane
        };
        let console_wave32 = self.m.stage_config.console_wave == 32;
        let new_lane = if self.m.stage.has_workgroup() && console_wave32 && is_hi {
            // A wave32 program has no upper half: lanes keep their bit.
            old_lane
        } else if self.m.stage.has_workgroup() && console_wave32 {
            // Each console wave is 32 lanes of the host wave: the low word
            // holds every lane's bit (lane = thread index & 31).
            let local_idx = self.m.emit(b, Ty::U32, SsaOp::LocalThreadIndex);
            let c31 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(31));
            let c1 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(1));
            let c0 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(0));
            let bit_pos = self.m.emit(b, Ty::U32, SsaOp::AndU32(local_idx, c31));
            let shifted = self.m.emit(b, Ty::U32, SsaOp::LshrU32(val_u32, bit_pos));
            let bit = self.m.emit(b, Ty::U32, SsaOp::AndU32(shifted, c1));
            self.m.emit(
                b,
                Ty::Bool,
                SsaOp::Cmp {
                    op: CmpOp::Ne,
                    ty: CmpType::U32,
                    a: bit,
                    b: c0,
                },
            )
        } else if self.m.stage.has_workgroup() {
            let local_idx = self.m.emit(b, Ty::U32, SsaOp::LocalThreadIndex);
            let c63 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(63));
            let c31 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(31));
            let c32 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(32));
            let c1 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(1));
            let c0 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(0));
            let lane_id = self.m.emit(b, Ty::U32, SsaOp::AndU32(local_idx, c63));
            let bit_pos = self.m.emit(b, Ty::U32, SsaOp::AndU32(lane_id, c31));
            let shifted = self.m.emit(b, Ty::U32, SsaOp::LshrU32(val_u32, bit_pos));
            let bit = self.m.emit(b, Ty::U32, SsaOp::AndU32(shifted, c1));
            let bit_bool = self.m.emit(
                b,
                Ty::Bool,
                SsaOp::Cmp {
                    op: CmpOp::Ne,
                    ty: CmpType::U32,
                    a: bit,
                    b: c0,
                },
            );
            let hi_flag = self.m.emit(b, Ty::U32, SsaOp::AndU32(lane_id, c32));
            let in_half = self.m.emit(
                b,
                Ty::Bool,
                SsaOp::Cmp {
                    op: if is_hi { CmpOp::Ne } else { CmpOp::Eq },
                    ty: CmpType::U32,
                    a: hi_flag,
                    b: c0,
                },
            );
            let not_in_half = self.m.emit(b, Ty::Bool, SsaOp::LogicalNot(in_half));
            let take_new = self
                .m
                .emit(b, Ty::Bool, SsaOp::LogicalAnd(in_half, bit_bool));
            let keep_old = self
                .m
                .emit(b, Ty::Bool, SsaOp::LogicalAnd(not_in_half, old_lane));
            self.m
                .emit(b, Ty::Bool, SsaOp::LogicalOr(take_new, keep_old))
        } else if !is_hi {
            let c0 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(0));
            self.m.emit(
                b,
                Ty::Bool,
                SsaOp::Cmp {
                    op: CmpOp::Ne,
                    ty: CmpType::U32,
                    a: val_u32,
                    b: c0,
                },
            )
        } else {
            // Wave32 graphics stages only have lanes 0..31; writing the upper
            // 32-bit half leaves those lanes unchanged.
            old_lane
        };
        if is_exec {
            self.exec_lane = new_lane;
            self.exec_is_all_true = false;
        } else {
            self.vcc_lane = new_lane;
            self.vcc_ballot64 = None;
        }
    }

    fn apply_signed_offset(&mut self, addr: ValueId, offset: i32) -> (ValueId, u32) {
        if offset >= 0 {
            return (addr, offset as u32);
        }
        let blk = self.cur_block;
        let bits = offset as i64 as u64;
        let lo = self.m.emit(blk, Ty::U32, SsaOp::ConstU32(bits as u32));
        let hi = self
            .m
            .emit(blk, Ty::U32, SsaOp::ConstU32((bits >> 32) as u32));
        let off64 = self.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo, hi });
        let adj = self.m.emit(blk, Ty::U64, SsaOp::AddU64(addr, off64));
        (adj, 0)
    }

    fn build_bda_addr(&mut self, vaddr: u8, saddr: Option<u8>) -> ValueId {
        let b = self.cur_block;
        let v_lo = self.read_vgpr(vaddr);
        if let Some(s) = saddr {
            let s_lo = self.read_sgpr(s);
            let s_hi = self.read_sgpr(s + 1);
            let base = self
                .m
                .emit(b, Ty::U64, SsaOp::PackU64 { lo: s_lo, hi: s_hi });
            let zero = self.m.emit(b, Ty::U32, SsaOp::ConstU32(0));
            let off64 = self
                .m
                .emit(b, Ty::U64, SsaOp::PackU64 { lo: v_lo, hi: zero });
            self.m.emit(b, Ty::U64, SsaOp::AddU64(base, off64))
        } else {
            let v_hi = self.read_vgpr(vaddr + 1);
            self.m
                .emit(b, Ty::U64, SsaOp::PackU64 { lo: v_lo, hi: v_hi })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_mubuf_addr(
        &mut self,
        srsrc: u8,
        vaddr: u8,
        soffset: Operand,
        offset: u16,
        offen: bool,
        idxen: bool,
    ) -> ValueId {
        let b = self.cur_block;
        // RDNA2 V# buffer descriptor: dword 0 = base[31:0], dword 1[15:0] = base[47:32],
        // dword 1[29:16] = stride.
        let r0 = self.read_sgpr(srsrc);
        let r1 = self.read_sgpr(srsrc + 1);
        let mask16 = self.m.emit(b, Ty::U32, SsaOp::ConstU32(0xffff));
        let r1_hi = self.m.emit(b, Ty::U32, SsaOp::AndU32(r1, mask16));
        let mut addr = self
            .m
            .emit(b, Ty::U64, SsaOp::PackU64 { lo: r0, hi: r1_hi });

        let zero = self.m.emit(b, Ty::U32, SsaOp::ConstU32(0));
        if idxen {
            // idxen: v[vaddr] is a record index (and v[vaddr+1] the offset when offen).
            let index = self.read_vgpr(vaddr);
            let sixteen = self.m.emit(b, Ty::U32, SsaOp::ConstU32(16));
            let width = self.m.emit(b, Ty::U32, SsaOp::ConstU32(14));
            let stride = self.m.emit(
                b,
                Ty::U32,
                SsaOp::BfeU32 {
                    src: r1,
                    offset: sixteen,
                    width,
                },
            );
            let rec = self.m.emit(b, Ty::U32, SsaOp::MulU32(index, stride));
            let rec64 = self
                .m
                .emit(b, Ty::U64, SsaOp::PackU64 { lo: rec, hi: zero });
            addr = self.m.emit(b, Ty::U64, SsaOp::AddU64(addr, rec64));
        }
        if offen {
            let v_off = self.read_vgpr(if idxen { vaddr + 1 } else { vaddr });
            let v_off64 = self.m.emit(
                b,
                Ty::U64,
                SsaOp::PackU64 {
                    lo: v_off,
                    hi: zero,
                },
            );
            addr = self.m.emit(b, Ty::U64, SsaOp::AddU64(addr, v_off64));
        }
        let s_off = self.read_op_u32(soffset);
        let s_off64 = self.m.emit(
            b,
            Ty::U64,
            SsaOp::PackU64 {
                lo: s_off,
                hi: zero,
            },
        );
        addr = self.m.emit(b, Ty::U64, SsaOp::AddU64(addr, s_off64));
        if offset != 0 {
            let imm = self.m.emit(b, Ty::U32, SsaOp::ConstU32(offset as u32));
            let imm64 = self
                .m
                .emit(b, Ty::U64, SsaOp::PackU64 { lo: imm, hi: zero });
            addr = self.m.emit(b, Ty::U64, SsaOp::AddU64(addr, imm64));
        }
        addr
    }
}

impl Builder {
    /// `s_sendmsg` in the primitive stages: GS emit / cut (stream 0 only)
    /// and GS_ALLOC_REQ's output counts. Other messages have no effect.
    fn lower_sendmsg(&mut self, msg: u16, pc: usize) -> Result<(), LowerError> {
        let id = msg & 0xf;
        match (self.m.stage, id) {
            (Stage::Geometry, 2 | 3) => {
                let op = (msg >> 4) & 3;
                if (msg >> 8) & 3 != 0 {
                    return Err(LowerError::Unsupported {
                        pc,
                        desc: "a GS emit to a vertex stream other than 0",
                    });
                }
                if id == 2 && op == 0 {
                    return Err(LowerError::Unsupported {
                        pc,
                        desc: "a GS message with no operation",
                    });
                }
                let blk = self.cur_block;
                if op & 2 != 0 {
                    self.m.emit(blk, Ty::U32, SsaOp::EmitVertex);
                }
                if op & 1 != 0 {
                    self.m.emit(blk, Ty::U32, SsaOp::EndPrimitive);
                }
            }
            // GS_ALLOC_REQ: M0 = vertex count | primitive count << 12.
            (Stage::Mesh, 9) => {
                let Some(&m0) = self.sgpr.get(&124) else {
                    return Err(LowerError::Unsupported {
                        pc,
                        desc: "GS_ALLOC_REQ with an unknown M0",
                    });
                };
                let mask = self.konst(0xfff);
                let twelve = self.konst(12);
                let blk = self.cur_block;
                let vertices = self.m.emit(blk, Ty::U32, SsaOp::AndU32(m0, mask));
                let hi = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(m0, twelve));
                let primitives = self.m.emit(blk, Ty::U32, SsaOp::AndU32(hi, mask));
                self.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::SetMeshOutputs {
                        vertices,
                        primitives,
                    },
                );
            }
            _ => {}
        }
        Ok(())
    }

    fn konst(&mut self, v: u32) -> ValueId {
        let blk = self.cur_block;
        self.m.emit(blk, Ty::U32, SsaOp::ConstU32(v))
    }

    /// From the module's table: looked for among the instructions, this was
    /// over half of the time a large program took to translate.
    fn is_const_zero(&self, id: ValueId) -> bool {
        self.m.const_u32.get(&id) == Some(&0)
    }

    fn konst_f(&mut self, v: f32) -> ValueId {
        let blk = self.cur_block;
        self.m.emit(blk, Ty::F32, SsaOp::ConstF32(v.to_bits()))
    }

    fn as_f32(&mut self, u: ValueId) -> ValueId {
        let blk = self.cur_block;
        self.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(u))
    }

    fn as_u32(&mut self, f: ValueId) -> ValueId {
        let blk = self.cur_block;
        self.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(f))
    }

    /// Runs `body` only in lanes EXEC holds: a selection around a side effect.
    /// When EXEC is known all-true (or `body` is in a branch only active
    /// lanes reach) it is emitted inline.
    fn guarded(&mut self, body: impl FnOnce(&mut Self)) {
        if self.exec_is_all_true {
            body(self);
            return;
        }
        let head = self.cur_block;
        let then = self.m.new_block();
        let merge = self.m.new_block();
        self.m.blocks[head].term = Terminator::BranchCond {
            cond: self.exec_lane,
            true_block: then,
            false_block: merge,
            merge_block: merge,
        };
        self.cur_block = then;
        body(self);
        let end = self.cur_block;
        self.m.blocks[end].term = Terminator::Branch(merge);
        self.cur_block = merge;
    }

    /// `cond` and the lane's EXEC bit (`None`: always true).
    fn exec_and(&mut self, cond: Option<ValueId>) -> Option<ValueId> {
        let exec = (!self.exec_is_all_true).then_some(self.exec_lane);
        match (exec, cond) {
            (Some(e), Some(c)) => {
                let blk = self.cur_block;
                Some(self.m.emit(blk, Ty::Bool, SsaOp::LogicalAnd(e, c)))
            }
            (e, c) => e.or(c),
        }
    }

    /// Runs the loads `body` emits only in lanes that are active and where
    /// `in_range` holds; other lanes read 0, as the console's buffer reads past
    /// a V#'s range (and through a null V#) do. Loading anyway in those lanes
    /// dereferences whatever address they hold: a page fault, and a lost device
    /// on AMD.
    fn load_where(
        &mut self,
        in_range: Option<ValueId>,
        body: impl FnOnce(&mut Self) -> Vec<ValueId>,
    ) -> Vec<ValueId> {
        let Some(cond) = self.exec_and(in_range) else {
            return body(self);
        };
        let head = self.cur_block;
        let zero = self.konst(0);
        let then = self.m.new_block();
        let merge = self.m.new_block();
        self.m.blocks[head].term = Terminator::BranchCond {
            cond,
            true_block: then,
            false_block: merge,
            merge_block: merge,
        };
        self.cur_block = then;
        let vals = body(self);
        let end = self.cur_block;
        self.m.blocks[end].term = Terminator::Branch(merge);
        self.cur_block = merge;
        vals.into_iter()
            .map(|v| {
                self.m.emit(
                    merge,
                    Ty::U32,
                    SsaOp::Phi {
                        incoming: vec![(head, zero), (end, v)],
                    },
                )
            })
            .collect()
    }

    /// As [`Self::guarded`], also skipping lanes where `in_range` is false
    /// (the console drops buffer writes past a V#'s range).
    fn store_where(&mut self, in_range: Option<ValueId>, body: impl FnOnce(&mut Self)) {
        let Some(cond) = self.exec_and(in_range) else {
            body(self);
            return;
        };
        let head = self.cur_block;
        let then = self.m.new_block();
        let merge = self.m.new_block();
        self.m.blocks[head].term = Terminator::BranchCond {
            cond,
            true_block: then,
            false_block: merge,
            merge_block: merge,
        };
        self.cur_block = then;
        body(self);
        let end = self.cur_block;
        self.m.blocks[end].term = Terminator::Branch(merge);
        self.cur_block = merge;
    }

    /// Whether a MUBUF access lies in its V#'s range, as the hardware checks
    /// it: never through a null V# (`num_records` 0); by record index when
    /// the access is indexed and the V# has a stride; by byte offset (the
    /// VGPR offset plus the immediate, not `soffset`) for a raw V#. Other
    /// forms (a strided V# read by offset alone, `OOB_SELECT` 2) only check
    /// for the null V#, so no read the title expects to land is zeroed.
    fn mubuf_in_range(
        &mut self,
        srsrc: u8,
        vaddr: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
    ) -> ValueId {
        let r1 = self.read_sgpr(srsrc + 1);
        let records = self.read_sgpr(srsrc + 2);
        let r3 = self.read_sgpr(srsrc + 3);
        let zero = self.konst(0);
        let sixteen = self.konst(16);
        let stride_mask = self.konst(0x3fff);
        let oob_shift = self.konst(28);
        let three = self.konst(3);
        let two = self.konst(2);
        let blk = self.cur_block;
        let cmp = |b: &mut Self, op: CmpOp, x: ValueId, y: ValueId| {
            let blk = b.cur_block;
            b.m.emit(
                blk,
                Ty::Bool,
                SsaOp::Cmp {
                    op,
                    ty: CmpType::U32,
                    a: x,
                    b: y,
                },
            )
        };
        let stride = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(r1, sixteen));
        let stride = self
            .m
            .emit(blk, Ty::U32, SsaOp::AndU32(stride, stride_mask));
        let oob = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(r3, oob_shift));
        let oob = self.m.emit(blk, Ty::U32, SsaOp::AndU32(oob, three));
        let not_null = cmp(self, CmpOp::Ne, records, zero);
        let unchecked = cmp(self, CmpOp::Eq, oob, two);
        let has_stride = cmp(self, CmpOp::Ne, stride, zero);
        // The check of the access's own form; true where it does not apply.
        let check = if idxen {
            let index = self.read_vgpr(vaddr);
            let below = cmp(self, CmpOp::Lt, index, records);
            let no_stride = cmp(self, CmpOp::Eq, stride, zero);
            let blk = self.cur_block;
            self.m
                .emit(blk, Ty::Bool, SsaOp::LogicalOr(below, no_stride))
        } else {
            let imm = self.konst(u32::from(offset));
            let bytes = if offen {
                let v = self.read_vgpr(vaddr);
                let blk = self.cur_block;
                self.m.emit(blk, Ty::U32, SsaOp::AddU32(v, imm))
            } else {
                imm
            };
            let below = cmp(self, CmpOp::Lt, bytes, records);
            let blk = self.cur_block;
            self.m
                .emit(blk, Ty::Bool, SsaOp::LogicalOr(below, has_stride))
        };
        let blk = self.cur_block;
        let check = self
            .m
            .emit(blk, Ty::Bool, SsaOp::LogicalOr(check, unchecked));
        self.m
            .emit(blk, Ty::Bool, SsaOp::LogicalAnd(not_null, check))
    }

    /// Whether a MUBUF store or atomic lies in its V#'s range, by the V#'s `OOB_SELECT`, as
    /// measured on RDNA2 ([`store_in_range`] is the same rule on the CPU): 0 index below
    /// `num_records` and the dword's end within the stride, 1 index below `num_records`, 2
    /// `num_records` not 0, 3 (raw) the dword's end, from VGPR + immediate + **SGPR** offset,
    /// within `num_records`; a raw buffer does not check `stride * index`.
    ///
    /// The console drops what fails; titles rely on it (culled items
    /// written past a list's end, runs G36/G40). The rule before G130
    /// counted `stride * index` and left out `soffset` in raw mode, and
    /// measured bytes against `num_records` for a stride of 0 in modes 0
    /// and 1, so it dropped stores the console makes (the culling chain's
    /// counts stayed 0: G129, 53 of 61 indirect mesh draws empty) and kept
    /// ones it drops. Only the access's first component is measured, at
    /// its own width (`access_bytes`): measured as a dword, every store to
    /// an R8 or R16 buffer (stride 1 or 2) was dropped.
    fn mubuf_store_in_range(
        &mut self,
        srsrc: u8,
        vaddr: u8,
        soffset: Operand,
        offset: u16,
        offen: bool,
        idxen: bool,
        width: ValueId,
    ) -> ValueId {
        if !crate::cache::MEASURED_STORE_RANGE {
            return self.mubuf_store_in_range_g41(srsrc, vaddr, offset, offen, idxen);
        }
        let r1 = self.read_sgpr(srsrc + 1);
        let records = self.read_sgpr(srsrc + 2);
        let r3 = self.read_sgpr(srsrc + 3);
        let s_off = self.read_op_u32(soffset);
        let blk = self.cur_block;
        let zero = self.konst(0);
        let sixteen = self.konst(16);
        let stride_mask = self.konst(0x3fff);
        let oob_shift = self.konst(28);
        let three = self.konst(3);
        let one = self.konst(1);
        let two = self.konst(2);
        let cmp = |b: &mut Self, op: CmpOp, x: ValueId, y: ValueId| {
            let blk = b.cur_block;
            b.m.emit(
                blk,
                Ty::Bool,
                SsaOp::Cmp {
                    op,
                    ty: CmpType::U32,
                    a: x,
                    b: y,
                },
            )
        };
        let and = |b: &mut Self, x: ValueId, y: ValueId| {
            let blk = b.cur_block;
            b.m.emit(blk, Ty::Bool, SsaOp::LogicalAnd(x, y))
        };
        let or = |b: &mut Self, x: ValueId, y: ValueId| {
            let blk = b.cur_block;
            b.m.emit(blk, Ty::Bool, SsaOp::LogicalOr(x, y))
        };
        // `at + width <= limit` without wrapping: `limit >= width && at <= limit - width`.
        let access_within = |b: &mut Self, at: ValueId, limit: ValueId| {
            let room = cmp(b, CmpOp::Ge, limit, width);
            let blk = b.cur_block;
            let last = b.m.emit(blk, Ty::U32, SsaOp::SubU32(limit, width));
            let fits = cmp(b, CmpOp::Le, at, last);
            and(b, room, fits)
        };
        let stride = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(r1, sixteen));
        let stride = self
            .m
            .emit(blk, Ty::U32, SsaOp::AndU32(stride, stride_mask));
        let oob = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(r3, oob_shift));
        let oob = self.m.emit(blk, Ty::U32, SsaOp::AndU32(oob, three));
        let index = if idxen { self.read_vgpr(vaddr) } else { zero };
        let imm = self.konst(u32::from(offset));
        let bytes = if offen {
            let v = self.read_vgpr(if idxen { vaddr + 1 } else { vaddr });
            let blk = self.cur_block;
            self.m.emit(blk, Ty::U32, SsaOp::AddU32(v, imm))
        } else {
            imm
        };
        let blk = self.cur_block;
        let raw_at = self.m.emit(blk, Ty::U32, SsaOp::AddU32(bytes, s_off));
        let index_in = cmp(self, CmpOp::Lt, index, records);
        let in_stride = access_within(self, bytes, stride);
        let structured = and(self, index_in, in_stride);
        let raw = access_within(self, raw_at, records);
        let not_null = cmp(self, CmpOp::Ne, records, zero);
        let is0 = cmp(self, CmpOp::Eq, oob, zero);
        let is1 = cmp(self, CmpOp::Eq, oob, one);
        let is2 = cmp(self, CmpOp::Eq, oob, two);
        let is3 = cmp(self, CmpOp::Eq, oob, three);
        let ok = and(self, is0, structured);
        let one_ok = and(self, is1, index_in);
        let ok = or(self, ok, one_ok);
        let two_ok = and(self, is2, not_null);
        let ok = or(self, ok, two_ok);
        let three_ok = and(self, is3, raw);
        let measured = or(self, ok, three_ok);
        // Containment (Strata's own, not the console's): the dword must also
        // lie inside the V#'s buffer. A D3D12 host stores through
        // views whose size the API enforces, so no index reaches past one;
        // Strata stores to the address itself, and the measured rule lets a raw
        // buffer's `stride * index` and a stride-0 view's offset run past the
        // end. With an index Strata got wrong (an input it cannot emulate yet),
        // that store landed in title heap: G132, a fence list overwritten
        // (+0x4e9b54a). Structured: the element below `num_records` and the
        // offset's dword within the stride. Raw or stride 0: the whole byte
        // position (`stride * index` + offsets) within `num_records`.
        let has_stride = cmp(self, CmpOp::Ne, stride, zero);
        let not_raw = cmp(self, CmpOp::Ne, oob, three);
        let structured_view = and(self, has_stride, not_raw);
        let in_element = access_within(self, bytes, stride);
        let structured_in = and(self, index_in, in_element);
        // `stride * index` cannot wrap: stride < 2^14, index < 2^18.
        let limit = self.konst(1 << 18);
        let index_small = cmp(self, CmpOp::Lt, index, limit);
        let blk = self.cur_block;
        let scaled = self.m.emit(blk, Ty::U32, SsaOp::MulU32(index, stride));
        let pos = self.m.emit(blk, Ty::U32, SsaOp::AddU32(scaled, raw_at));
        let no_wrap = cmp(self, CmpOp::Ge, pos, scaled);
        let pos_in = access_within(self, pos, records);
        let flat_in = and(self, index_small, no_wrap);
        let flat_in = and(self, flat_in, pos_in);
        let blk = self.cur_block;
        let not_structured = self
            .m
            .emit(blk, Ty::Bool, SsaOp::LogicalNot(structured_view));
        let a = and(self, structured_view, structured_in);
        let b = and(self, not_structured, flat_in);
        let contained = or(self, a, b);
        and(self, measured, contained)
    }

    /// The store range rule from run G41 to G129 (COMPILER_VERSION 35),
    /// kept while the measured rule above is suspected of the G132 crash:
    /// structured modes measure bytes against `num_records` for a stride of
    /// 0, raw counts `stride * index` and leaves out `soffset`, and only the
    /// access's start is checked. Its SPIR-V matches the v35 caches.
    fn mubuf_store_in_range_g41(
        &mut self,
        srsrc: u8,
        vaddr: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
    ) -> ValueId {
        let r1 = self.read_sgpr(srsrc + 1);
        let records = self.read_sgpr(srsrc + 2);
        let r3 = self.read_sgpr(srsrc + 3);
        let blk = self.cur_block;
        let zero = self.konst(0);
        let sixteen = self.konst(16);
        let stride_mask = self.konst(0x3fff);
        let oob_shift = self.konst(28);
        let three = self.konst(3);
        let one = self.konst(1);
        let two = self.konst(2);
        let cmp = |b: &mut Self, op: CmpOp, x: ValueId, y: ValueId| {
            let blk = b.cur_block;
            b.m.emit(
                blk,
                Ty::Bool,
                SsaOp::Cmp {
                    op,
                    ty: CmpType::U32,
                    a: x,
                    b: y,
                },
            )
        };
        let and = |b: &mut Self, x: ValueId, y: ValueId| {
            let blk = b.cur_block;
            b.m.emit(blk, Ty::Bool, SsaOp::LogicalAnd(x, y))
        };
        let or = |b: &mut Self, x: ValueId, y: ValueId| {
            let blk = b.cur_block;
            b.m.emit(blk, Ty::Bool, SsaOp::LogicalOr(x, y))
        };
        let stride = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(r1, sixteen));
        let stride = self
            .m
            .emit(blk, Ty::U32, SsaOp::AndU32(stride, stride_mask));
        let oob = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(r3, oob_shift));
        let oob = self.m.emit(blk, Ty::U32, SsaOp::AndU32(oob, three));
        let index = if idxen { self.read_vgpr(vaddr) } else { zero };
        let imm = self.konst(u32::from(offset));
        let bytes = if offen {
            let v = self.read_vgpr(if idxen { vaddr + 1 } else { vaddr });
            let blk = self.cur_block;
            self.m.emit(blk, Ty::U32, SsaOp::AddU32(v, imm))
        } else {
            imm
        };
        let blk = self.cur_block;
        let scaled = self.m.emit(blk, Ty::U32, SsaOp::MulU32(index, stride));
        let full = self.m.emit(blk, Ty::U32, SsaOp::AddU32(scaled, bytes));
        let no_stride = cmp(self, CmpOp::Eq, stride, zero);
        let bytes_in = cmp(self, CmpOp::Lt, bytes, records);
        let index_in = cmp(self, CmpOp::Lt, index, records);
        let offset_in_stride = cmp(self, CmpOp::Lt, bytes, stride);
        let full_in = cmp(self, CmpOp::Lt, full, records);
        // Without a stride, every form measures bytes against num_records.
        let structured = {
            let has = cmp(self, CmpOp::Ne, stride, zero);
            let both = and(self, index_in, offset_in_stride);
            let s = and(self, has, both);
            let n = and(self, no_stride, bytes_in);
            or(self, s, n)
        };
        let index_only = {
            let has = cmp(self, CmpOp::Ne, stride, zero);
            let s = and(self, has, index_in);
            let n = and(self, no_stride, bytes_in);
            or(self, s, n)
        };
        let is0 = cmp(self, CmpOp::Eq, oob, zero);
        let is1 = cmp(self, CmpOp::Eq, oob, one);
        let is2 = cmp(self, CmpOp::Eq, oob, two);
        let is3 = cmp(self, CmpOp::Eq, oob, three);
        let ok = and(self, is0, structured);
        let one_ok = and(self, is1, index_only);
        let ok = or(self, ok, one_ok);
        let ok = or(self, ok, is2);
        let three_ok = and(self, is3, full_in);
        let ok = or(self, ok, three_ok);
        let not_null = cmp(self, CmpOp::Ne, records, zero);
        and(self, not_null, ok)
    }

    /// One component of a typed buffer element at `addr` (a byte address),
    /// converted as `fmt` says, as a dword of bits.
    fn typed_component(&mut self, addr: ValueId, fmt: FormatInfo) -> ValueId {
        let blk = self.cur_block;
        let signed = matches!(
            fmt.num,
            NumFormat::Snorm | NumFormat::Sscaled | NumFormat::Sint
        );
        let raw = if fmt.bits == 32 {
            self.m.emit(
                blk,
                Ty::U32,
                SsaOp::BdaLoad {
                    addr,
                    byte_offset: 0,
                    count: 1,
                },
            )
        } else {
            // The aligned dword holding the component, then its bits.
            let lo_mask = self.konst(0xffff_fffc);
            let hi_mask = self.konst(0xffff_ffff);
            let mask = self.m.emit(
                blk,
                Ty::U64,
                SsaOp::PackU64 {
                    lo: lo_mask,
                    hi: hi_mask,
                },
            );
            let aligned = self.m.emit(blk, Ty::U64, SsaOp::AndU64(addr, mask));
            let dword = self.m.emit(
                blk,
                Ty::U32,
                SsaOp::BdaLoad {
                    addr: aligned,
                    byte_offset: 0,
                    count: 1,
                },
            );
            let lo = self.m.emit(blk, Ty::U32, SsaOp::UnpackLoU64(addr));
            let three = self.konst(3);
            let byte = self.m.emit(blk, Ty::U32, SsaOp::AndU32(lo, three));
            let shift = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(byte, three));
            let width = self.konst(u32::from(fmt.bits));
            if signed {
                self.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::BfeI32 {
                        src: dword,
                        offset: shift,
                        width,
                    },
                )
            } else {
                self.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::BfeU32 {
                        src: dword,
                        offset: shift,
                        width,
                    },
                )
            }
        };
        let bits = u32::from(fmt.bits);
        match fmt.num {
            NumFormat::Uint | NumFormat::Sint => raw,
            NumFormat::Float if bits == 32 => raw,
            NumFormat::Float => {
                let f = self.m.emit(blk, Ty::F32, SsaOp::HalfToF32(raw));
                self.as_u32(f)
            }
            NumFormat::Unorm | NumFormat::Uscaled => {
                let mut f = self.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(raw));
                if fmt.num == NumFormat::Unorm {
                    let denom = self.konst_f(((1u64 << bits) - 1) as f32);
                    f = self.m.emit(
                        blk,
                        Ty::F32,
                        SsaOp::Alu {
                            op: crate::alu::AluOp::FDiv,
                            args: vec![f, denom],
                        },
                    );
                }
                self.as_u32(f)
            }
            NumFormat::Snorm | NumFormat::Sscaled => {
                let mut f = self.m.emit(blk, Ty::F32, SsaOp::CvtF32I32(raw));
                if fmt.num == NumFormat::Snorm {
                    let denom = self.konst_f(((1u64 << (bits - 1)) - 1) as f32);
                    f = self.m.emit(
                        blk,
                        Ty::F32,
                        SsaOp::Alu {
                            op: crate::alu::AluOp::FDiv,
                            args: vec![f, denom],
                        },
                    );
                    let neg1 = self.konst_f(-1.0);
                    f = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(f, neg1));
                }
                self.as_u32(f)
            }
        }
    }

    /// `count` dwords of a typed buffer load: the format's components, then
    /// (0, 0, 0, 1) for the ones it lacks.
    fn typed_load(&mut self, addr: ValueId, fmt: FormatInfo, count: u8) -> Vec<ValueId> {
        let blk = self.cur_block;
        let mut out = Vec::with_capacity(count as usize);
        for k in 0..count {
            if k < fmt.comps {
                let off = self.konst(u32::from(k) * u32::from(fmt.bits) / 8);
                let zero = self.konst(0);
                let off64 = self
                    .m
                    .emit(blk, Ty::U64, SsaOp::PackU64 { lo: off, hi: zero });
                let a = self.m.emit(blk, Ty::U64, SsaOp::AddU64(addr, off64));
                out.push(self.typed_component(a, fmt));
            } else if k == 3 {
                out.push(self.konst(if fmt.num.is_float() {
                    1.0f32.to_bits()
                } else {
                    1
                }));
            } else {
                out.push(self.konst(0));
            }
        }
        out
    }

    /// An unsigned small float (5-bit exponent, `mbits` mantissa bits, no
    /// sign: the 11- and 10-bit components of `10_11_11` / `11_11_10`) as
    /// f32 bits: normals rebias the exponent, denormals scale the mantissa,
    /// exponent 31 is infinity / NaN.
    fn small_float_to_f32(&mut self, raw: ValueId, mbits: u32) -> ValueId {
        let blk = self.cur_block;
        let mb = self.konst(mbits);
        let five = self.konst(5);
        let zero = self.konst(0);
        let mant = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::BfeU32 {
                src: raw,
                offset: zero,
                width: mb,
            },
        );
        let exp = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::BfeU32 {
                src: raw,
                offset: mb,
                width: five,
            },
        );
        // Normal: ((e + 112) << 23) | (m << (23 - mbits)).
        let bias = self.konst(127 - 15);
        let e32 = self.m.emit(blk, Ty::U32, SsaOp::AddU32(exp, bias));
        let s23 = self.konst(23);
        let e_bits = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(e32, s23));
        let ms = self.konst(23 - mbits);
        let m_bits = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(mant, ms));
        let normal = self.m.emit(blk, Ty::U32, SsaOp::OrU32(e_bits, m_bits));
        // Inf / NaN: all-ones exponent.
        let inf_e = self.konst(0x7F80_0000);
        let special = self.m.emit(blk, Ty::U32, SsaOp::OrU32(inf_e, m_bits));
        // Denormal: m * 2^(-14 - mbits).
        let mf = self.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(mant));
        let scale = self.konst_f(2f32.powi(-14 - mbits as i32));
        let denf = self.m.emit(blk, Ty::F32, SsaOp::MulF32(mf, scale));
        let denormal = self.as_u32(denf);
        let thirty_one = self.konst(31);
        let is_zero_e = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Eq,
                ty: CmpType::U32,
                a: exp,
                b: zero,
            },
        );
        let is_max_e = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Eq,
                ty: CmpType::U32,
                a: exp,
                b: thirty_one,
            },
        );
        let v = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: is_max_e,
                t: special,
                f: normal,
            },
        );
        self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: is_zero_e,
                t: denormal,
                f: v,
            },
        )
    }

    /// f32 bits → an unsigned small float (truncating the mantissa; negative
    /// and NaN inputs give 0, overflow gives the largest finite value).
    fn f32_to_small_float(&mut self, val: ValueId, mbits: u32) -> ValueId {
        let blk = self.cur_block;
        let f = self.as_f32(val);
        let zero_f = self.konst_f(0.0);
        let max = self.konst_f(((1u32 << (mbits + 1)) - 1) as f32 * 2f32.powi(15 - mbits as i32));
        let c = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(f, zero_f));
        let c = self.m.emit(blk, Ty::F32, SsaOp::MinF32(c, max));
        let bits = self.as_u32(c);
        let s23 = self.konst(23);
        let eight = self.konst(8);
        let e = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::BfeU32 {
                src: bits,
                offset: s23,
                width: eight,
            },
        );
        let ms = self.konst(23 - mbits);
        let mb = self.konst(mbits);
        let m = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::BfeU32 {
                src: bits,
                offset: ms,
                width: mb,
            },
        );
        // Normal: exponent rebias (e - 112), below 113 flushes to zero.
        let rebias = self.konst(112);
        let e5 = self.m.emit(blk, Ty::U32, SsaOp::SubU32(e, rebias));
        let packed_e = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(e5, mb));
        let normal = self.m.emit(blk, Ty::U32, SsaOp::OrU32(packed_e, m));
        let min_e = self.konst(113);
        let small = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Lt,
                ty: CmpType::U32,
                a: e,
                b: min_e,
            },
        );
        let zero = self.konst(0);
        self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: small,
                t: zero,
                f: normal,
            },
        )
    }

    /// Bit offsets and mantissa widths of `10_11_11` (R11 G11 B10 from the
    /// low bits, as `R11G11B10_FLOAT`) and `11_11_10` (R10 G11 B11).
    fn small_float_layout(fmt: PackedFormat) -> [(u32, u32); 3] {
        match fmt {
            PackedFormat::F10_11_11 => [(0, 6), (11, 6), (22, 5)],
            _ => [(0, 5), (10, 6), (21, 6)],
        }
    }

    /// A `10_11_11` / `11_11_10` float typed load.
    fn typed_load_small_float(
        &mut self,
        addr: ValueId,
        fmt: PackedFormat,
        count: u8,
    ) -> Vec<ValueId> {
        let blk = self.cur_block;
        let word = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 0,
                count: 1,
            },
        );
        let layout = Self::small_float_layout(fmt);
        (0..count as usize)
            .map(|k| match layout.get(k) {
                Some(&(off, mbits)) => {
                    let o = self.konst(off);
                    let w = self.konst(mbits + 5);
                    let blk = self.cur_block;
                    let raw = self.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::BfeU32 {
                            src: word,
                            offset: o,
                            width: w,
                        },
                    );
                    self.small_float_to_f32(raw, mbits)
                }
                // W reads 1.0.
                None if k == 3 => self.konst(1.0f32.to_bits()),
                None => self.konst(0),
            })
            .collect()
    }

    /// A `10_11_11` / `11_11_10` float typed store's dword.
    fn typed_store_small_float(&mut self, vals: &[ValueId], fmt: PackedFormat) -> ValueId {
        let layout = Self::small_float_layout(fmt);
        let mut acc = self.konst(0);
        for (k, &(off, mbits)) in layout.iter().enumerate() {
            let v = vals.get(k).copied().unwrap_or_else(|| self.konst(0));
            let enc = self.f32_to_small_float(v, mbits);
            let sh = self.konst(off);
            let blk = self.cur_block;
            let placed = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(enc, sh));
            acc = self.m.emit(blk, Ty::U32, SsaOp::OrU32(acc, placed));
        }
        acc
    }

    /// `value`, stored in an image, with the NaN arithmetic makes as 0. That
    /// one is the default NaN, and only it is taken: the texel may be an
    /// integer, and a title marks empty entries with all ones.
    fn default_nan_to_zero_bits(&mut self, value: ValueId) -> ValueId {
        let magnitude_mask = self.konst(0x7fff_ffff);
        let nan = self.konst(f32::NAN.to_bits());
        let zero = self.konst(0);
        let blk = self.cur_block;
        let magnitude = self
            .m
            .emit(blk, Ty::U32, SsaOp::AndU32(value, magnitude_mask));
        let is_nan = self.cmp_u32(CmpOp::Eq, magnitude, nan);
        self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: is_nan,
                t: zero,
                f: value,
            },
        )
    }

    fn nan_to_zero_bits(&mut self, value: ValueId) -> ValueId {
        let blk = self.cur_block;
        let magnitude_mask = self.konst(0x7fff_ffff);
        let infinity = self.konst(f32::INFINITY.to_bits());
        let zero = self.konst(0);
        let magnitude = self
            .m
            .emit(blk, Ty::U32, SsaOp::AndU32(value, magnitude_mask));
        let is_nan = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Gt,
                ty: CmpType::U32,
                a: magnitude,
                b: infinity,
            },
        );
        self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: is_nan,
                t: zero,
                f: value,
            },
        )
    }

    fn write_typed_values(&mut self, addr: ValueId, format: u8, vals: &[ValueId]) -> bool {
        let (bytes, dwords) = if let Some(info) = gfx10_format(u16::from(format)) {
            let bytes = info.bytes_per_element();
            let clean;
            let vals = if matches!(info.num, NumFormat::Uint | NumFormat::Sint) {
                vals
            } else {
                clean = vals
                    .iter()
                    .map(|&v| self.nan_to_zero_bits(v))
                    .collect::<Vec<_>>();
                &clean
            };
            let dwords = self.typed_store_dwords(vals, info).unwrap_or_else(|| {
                let blk = self.cur_block;
                let mut packed = self.konst(0);
                for k in 0..usize::from(info.comps) {
                    let v = vals.get(k).copied().unwrap_or_else(|| self.konst(0));
                    let bits = self.encode_component(v, info);
                    let shift = self.konst(k as u32 * u32::from(info.bits));
                    let component = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(bits, shift));
                    packed = self.m.emit(blk, Ty::U32, SsaOp::OrU32(packed, component));
                }
                vec![packed]
            });
            (bytes, dwords)
        } else if let Some(format) = gfx10_packed_format(u16::from(format)) {
            let clean;
            let vals = if matches!(
                format,
                PackedFormat::Uint2_10_10_10
                    | PackedFormat::Uint10_10_10_2
                    | PackedFormat::Sint2_10_10_10
                    | PackedFormat::Sint10_10_10_2
            ) {
                vals
            } else {
                clean = vals
                    .iter()
                    .map(|&v| self.nan_to_zero_bits(v))
                    .collect::<Vec<_>>();
                &clean
            };
            let Some(word) = self.typed_store_packed(vals, format) else {
                return false;
            };
            (format.bytes_per_element() as u32, vec![word])
        } else {
            return false;
        };
        self.guarded(|b| {
            if bytes < 4 {
                let (aligned, _) = b.bda_field(addr, bytes as u8);
                b.store_sub_dword(addr, dwords[0], bytes as u8, Some(aligned));
                return;
            }
            let blk = b.cur_block;
            for (k, word) in dwords.into_iter().enumerate() {
                b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::BdaStore {
                        addr,
                        byte_offset: k as u32 * 4,
                        values: vec![word],
                    },
                );
            }
        });
        true
    }

    /// Lower a packed 32-bit `2_10_10_10` / `10_10_10_2` typed buffer load into SSA.
    fn typed_load_packed(
        &mut self,
        addr: ValueId,
        fmt: PackedFormat,
        count: u8,
    ) -> Option<Vec<ValueId>> {
        let (shifts, widths, is_signed, is_norm) = match fmt {
            PackedFormat::Unorm2_10_10_10 => ([0u32, 10, 20, 30], [10u32, 10, 10, 2], false, true),
            PackedFormat::Snorm2_10_10_10 => ([0, 10, 20, 30], [10, 10, 10, 2], true, true),
            PackedFormat::Uscaled2_10_10_10 | PackedFormat::Uint2_10_10_10 => {
                ([0, 10, 20, 30], [10, 10, 10, 2], false, false)
            }
            PackedFormat::Sscaled2_10_10_10 | PackedFormat::Sint2_10_10_10 => {
                ([0, 10, 20, 30], [10, 10, 10, 2], true, false)
            }
            PackedFormat::Unorm10_10_10_2 => ([0, 2, 12, 22], [2, 10, 10, 10], false, true),
            PackedFormat::Snorm10_10_10_2 => ([0, 2, 12, 22], [2, 10, 10, 10], true, true),
            PackedFormat::Uscaled10_10_10_2 | PackedFormat::Uint10_10_10_2 => {
                ([0, 2, 12, 22], [2, 10, 10, 10], false, false)
            }
            PackedFormat::Sscaled10_10_10_2 | PackedFormat::Sint10_10_10_2 => {
                ([0, 2, 12, 22], [2, 10, 10, 10], true, false)
            }
            PackedFormat::Snorm10_11_11 => ([0, 11, 22, 0], [11, 11, 10, 0], true, true),
            PackedFormat::Uscaled10_11_11 | PackedFormat::Uint10_11_11 => {
                ([0, 11, 22, 0], [11, 11, 10, 0], false, false)
            }
            PackedFormat::Sscaled10_11_11 | PackedFormat::Sint10_11_11 => {
                ([0, 11, 22, 0], [11, 11, 10, 0], true, false)
            }
            PackedFormat::Snorm11_11_10 => ([0, 10, 21, 0], [10, 11, 11, 0], true, true),
            PackedFormat::Uscaled11_11_10 | PackedFormat::Uint11_11_10 => {
                ([0, 10, 21, 0], [10, 11, 11, 0], false, false)
            }
            PackedFormat::Sscaled11_11_10 | PackedFormat::Sint11_11_10 => {
                ([0, 10, 21, 0], [10, 11, 11, 0], true, false)
            }
            PackedFormat::Unorm5_6_5 => ([0, 5, 11, 16], [5, 6, 5, 1], false, true),
            PackedFormat::Unorm1_5_5_5 => ([0, 5, 10, 15], [5, 5, 5, 1], false, true),
            PackedFormat::Unorm4_4_4_4 => ([0, 4, 8, 12], [4, 4, 4, 4], false, true),
            PackedFormat::F5_9_9_9 => return Some(self.typed_load_shared_exponent(addr, count)),
            PackedFormat::F10_11_11 | PackedFormat::F11_11_10 => {
                return Some(self.typed_load_small_float(addr, fmt, count));
            }
        };
        let blk = self.cur_block;
        let word = if fmt.bytes_per_element() == 2 {
            let (aligned, shift) = self.bda_field(addr, 2);
            let word = self.m.emit(
                blk,
                Ty::U32,
                SsaOp::BdaLoad {
                    addr: aligned,
                    byte_offset: 0,
                    count: 1,
                },
            );
            let word = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(word, shift));
            let mask = self.konst(0xffff);
            self.m.emit(blk, Ty::U32, SsaOp::AndU32(word, mask))
        } else {
            self.m.emit(
                blk,
                Ty::U32,
                SsaOp::BdaLoad {
                    addr,
                    byte_offset: 0,
                    count: 1,
                },
            )
        };
        let mut out = Vec::with_capacity(count as usize);
        for k in 0..count as usize {
            if k >= 4 {
                out.push(self.konst(0));
                continue;
            }
            let off = self.konst(shifts[k]);
            let width = self.konst(widths[k]);
            let raw = if is_signed {
                self.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::BfeI32 {
                        src: word,
                        offset: off,
                        width,
                    },
                )
            } else {
                self.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::BfeU32 {
                        src: word,
                        offset: off,
                        width,
                    },
                )
            };
            let val = if !is_norm {
                raw
            } else if is_signed {
                let mut f = self.m.emit(blk, Ty::F32, SsaOp::CvtF32I32(raw));
                let scale = self.konst_f(1.0 / ((1u32 << (widths[k] - 1)) - 1) as f32);
                f = self.m.emit(blk, Ty::F32, SsaOp::MulF32(f, scale));
                let neg1 = self.konst_f(-1.0);
                f = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(f, neg1));
                self.as_u32(f)
            } else {
                let mut f = self.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(raw));
                let scale = self.konst_f(1.0 / ((1u32 << widths[k]) - 1) as f32);
                f = self.m.emit(blk, Ty::F32, SsaOp::MulF32(f, scale));
                self.as_u32(f)
            };
            out.push(val);
        }
        Some(out)
    }

    /// Lower a packed 32-bit `2_10_10_10` / `10_10_10_2` typed buffer store into a single u32.
    fn typed_store_packed(&mut self, vals: &[ValueId], fmt: PackedFormat) -> Option<ValueId> {
        let (shifts, widths, is_norm) = match fmt {
            PackedFormat::Unorm2_10_10_10 => ([0u32, 10, 20, 30], [10u32, 10, 10, 2], true),
            PackedFormat::Uint2_10_10_10
            | PackedFormat::Sint2_10_10_10
            | PackedFormat::Uscaled2_10_10_10
            | PackedFormat::Sscaled2_10_10_10 => ([0, 10, 20, 30], [10, 10, 10, 2], false),
            PackedFormat::Unorm10_10_10_2 => ([0, 2, 12, 22], [2, 10, 10, 10], true),
            PackedFormat::Uint10_10_10_2
            | PackedFormat::Sint10_10_10_2
            | PackedFormat::Uscaled10_10_10_2
            | PackedFormat::Sscaled10_10_10_2 => ([0, 2, 12, 22], [2, 10, 10, 10], false),
            PackedFormat::Snorm10_11_11 => {
                return Some(self.typed_store_snorm(vals, [(0, 11), (11, 11), (22, 10), (0, 0)]));
            }
            PackedFormat::Snorm11_11_10 => {
                return Some(self.typed_store_snorm(vals, [(0, 10), (10, 11), (21, 11), (0, 0)]));
            }
            PackedFormat::Uint10_11_11
            | PackedFormat::Sint10_11_11
            | PackedFormat::Uscaled10_11_11
            | PackedFormat::Sscaled10_11_11 => ([0, 11, 22, 0], [11, 11, 10, 0], false),
            PackedFormat::Uint11_11_10
            | PackedFormat::Sint11_11_10
            | PackedFormat::Uscaled11_11_10
            | PackedFormat::Sscaled11_11_10 => ([0, 10, 21, 0], [10, 11, 11, 0], false),
            PackedFormat::Unorm5_6_5 => ([0, 5, 11, 16], [5, 6, 5, 1], true),
            PackedFormat::Unorm1_5_5_5 => ([0, 5, 10, 15], [5, 5, 5, 1], true),
            PackedFormat::Unorm4_4_4_4 => ([0, 4, 8, 12], [4, 4, 4, 4], true),
            PackedFormat::F5_9_9_9 => return Some(self.typed_store_shared_exponent(vals)),
            PackedFormat::F10_11_11 | PackedFormat::F11_11_10 => {
                return Some(self.typed_store_small_float(vals, fmt));
            }
            PackedFormat::Snorm2_10_10_10 => {
                return Some(self.typed_store_snorm(vals, [(0, 10), (10, 10), (20, 10), (30, 2)]));
            }
            PackedFormat::Snorm10_10_10_2 => {
                return Some(self.typed_store_snorm(vals, [(0, 2), (2, 10), (12, 10), (22, 10)]));
            }
        };
        let blk = self.cur_block;
        let mut acc = self.konst(0);
        for k in 0..4usize {
            let v = vals.get(k).copied().unwrap_or_else(|| self.konst(0));
            let mask = self.konst((1u32 << widths[k]) - 1);
            let encoded = if is_norm {
                let f = self.as_f32(v);
                let lo = self.konst_f(0.0);
                let hi = self.konst_f(1.0);
                let c = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(f, lo));
                let c = self.m.emit(blk, Ty::F32, SsaOp::MinF32(c, hi));
                let scale = self.konst_f(((1u32 << widths[k]) - 1) as f32);
                let scaled = self.m.emit(blk, Ty::F32, SsaOp::MulF32(c, scale));
                let half = self.konst_f(0.5);
                let rounded = self.m.emit(blk, Ty::F32, SsaOp::AddF32(scaled, half));
                let u = self.m.emit(blk, Ty::U32, SsaOp::CvtU32F32(rounded));
                self.m.emit(blk, Ty::U32, SsaOp::AndU32(u, mask))
            } else {
                self.m.emit(blk, Ty::U32, SsaOp::AndU32(v, mask))
            };
            let sh = self.konst(shifts[k]);
            let placed = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(encoded, sh));
            acc = self.m.emit(blk, Ty::U32, SsaOp::OrU32(acc, placed));
        }
        Some(acc)
    }

    fn typed_load_shared_exponent(&mut self, addr: ValueId, count: u8) -> Vec<ValueId> {
        let blk = self.cur_block;
        let packed = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::BdaLoad {
                addr,
                byte_offset: 0,
                count: 1,
            },
        );
        let twenty_seven = self.konst(27);
        let exponent = self
            .m
            .emit(blk, Ty::U32, SsaOp::LshrU32(packed, twenty_seven));
        let bias = self.konst(127 - 24);
        let biased = self.m.emit(blk, Ty::U32, SsaOp::AddU32(exponent, bias));
        let exp_shift = self.konst(23);
        let scale_bits = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(biased, exp_shift));
        let scale = self.as_f32(scale_bits);
        (0..count)
            .map(|channel| {
                if channel >= 3 {
                    return self.konst(if channel == 3 { 1f32.to_bits() } else { 0 });
                }
                let offset = self.konst(u32::from(channel) * 9);
                let width = self.konst(9);
                let mantissa = self.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::BfeU32 {
                        src: packed,
                        offset,
                        width,
                    },
                );
                let value = self.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(mantissa));
                let value = self.m.emit(blk, Ty::F32, SsaOp::MulF32(value, scale));
                self.as_u32(value)
            })
            .collect()
    }

    fn typed_store_shared_exponent(&mut self, vals: &[ValueId]) -> ValueId {
        let blk = self.cur_block;
        let zero = self.konst_f(0.0);
        let limit = self.konst_f(65_408.0);
        let rgb: [ValueId; 3] = std::array::from_fn(|channel| {
            let val = vals.get(channel).copied().map_or(zero, |v| self.as_f32(v));
            let val = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(val, zero));
            self.m.emit(blk, Ty::F32, SsaOp::MinF32(val, limit))
        });
        let max = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(rgb[0], rgb[1]));
        let max = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(max, rgb[2]));
        let max_bits = self.as_u32(max);
        let exp_shift = self.konst(23);
        let biased = self
            .m
            .emit(blk, Ty::U32, SsaOp::LshrU32(max_bits, exp_shift));
        let bias = self.konst(127 - 16);
        let biased = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::Alu {
                op: crate::alu::AluOp::UMax,
                args: vec![biased, bias],
            },
        );
        let exponent = self.m.emit(blk, Ty::U32, SsaOp::SubU32(biased, bias));
        let scale_bias = self.konst(127 + 24);
        let half = self.konst_f(0.5);
        let rounded_mantissa = |b: &mut Self, val, exponent| {
            let scale_exp = b.m.emit(blk, Ty::U32, SsaOp::SubU32(scale_bias, exponent));
            let scale_bits = b.m.emit(blk, Ty::U32, SsaOp::ShlU32(scale_exp, exp_shift));
            let scale = b.as_f32(scale_bits);
            let scaled = b.m.emit(blk, Ty::F32, SsaOp::MulF32(val, scale));
            let rounded = b.m.emit(blk, Ty::F32, SsaOp::AddF32(scaled, half));
            b.m.emit(blk, Ty::U32, SsaOp::CvtU32F32(rounded))
        };
        let largest = rounded_mantissa(self, max, exponent);
        let nine = self.konst(9);
        let carry = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(largest, nine));
        let exponent = self.m.emit(blk, Ty::U32, SsaOp::AddU32(exponent, carry));
        let exp_offset = self.konst(27);
        let mut packed = self
            .m
            .emit(blk, Ty::U32, SsaOp::ShlU32(exponent, exp_offset));
        for (channel, value) in rgb.into_iter().enumerate() {
            let mantissa = rounded_mantissa(self, value, exponent);
            let shift = self.konst(channel as u32 * 9);
            let bits = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(mantissa, shift));
            packed = self.m.emit(blk, Ty::U32, SsaOp::OrU32(packed, bits));
        }
        packed
    }

    /// `2_10_10_10_SNORM`: each component clamped to [-1, 1], scaled to its
    /// signed range, two's complement in its field.
    fn typed_store_snorm(&mut self, vals: &[ValueId], fields: [(u32, u32); 4]) -> ValueId {
        let blk = self.cur_block;
        let mut acc = self.konst(0);
        for (k, (shift, width)) in fields.into_iter().enumerate() {
            let v = vals.get(k).copied().unwrap_or_else(|| self.konst(0));
            let f = self.as_f32(v);
            let lo = self.konst_f(-1.0);
            let hi = self.konst_f(1.0);
            let c = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(f, lo));
            let c = self.m.emit(blk, Ty::F32, SsaOp::MinF32(c, hi));
            let scale = self.konst_f(((1u32 << (width - 1)) - 1) as f32);
            let c = self.m.emit(blk, Ty::F32, SsaOp::MulF32(c, scale));
            let r = self.m.emit(blk, Ty::F32, SsaOp::RoundEvenF32(c));
            let i = self.m.emit(blk, Ty::U32, SsaOp::CvtI32F32(r));
            let mask = self.konst((1u32 << width) - 1);
            let m = self.m.emit(blk, Ty::U32, SsaOp::AndU32(i, mask));
            let sh = self.konst(shift);
            let placed = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(m, sh));
            acc = self.m.emit(blk, Ty::U32, SsaOp::OrU32(acc, placed));
        }
        acc
    }

    /// Converts a VGPR value to a component of `fmt` (low `bits` bits).
    fn encode_component(&mut self, val: ValueId, fmt: FormatInfo) -> ValueId {
        let blk = self.cur_block;
        let bits = u32::from(fmt.bits);
        let masked = |b: &mut Self, v: ValueId| {
            if bits == 32 {
                v
            } else {
                let m = b.konst(((1u64 << bits) - 1) as u32);
                let blk = b.cur_block;
                b.m.emit(blk, Ty::U32, SsaOp::AndU32(v, m))
            }
        };
        if fmt.num == NumFormat::Float && bits == 16 {
            let f = self.as_f32(val);
            let zero = self.konst_f(0.0);
            let packed = self.m.emit(blk, Ty::U32, SsaOp::PackHalf2x16(f, zero));
            return masked(self, packed);
        }
        match fmt.num {
            NumFormat::Uint | NumFormat::Sint | NumFormat::Float => masked(self, val),
            NumFormat::Unorm | NumFormat::Snorm => {
                let f = self.as_f32(val);
                let (lo, scale) = if fmt.num == NumFormat::Unorm {
                    (0.0, ((1u64 << bits) - 1) as f32)
                } else {
                    (-1.0, ((1u64 << (bits - 1)) - 1) as f32)
                };
                let lo = self.konst_f(lo);
                let hi = self.konst_f(1.0);
                let s = self.konst_f(scale);
                let c = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(f, lo));
                let c = self.m.emit(blk, Ty::F32, SsaOp::MinF32(c, hi));
                let c = self.m.emit(blk, Ty::F32, SsaOp::MulF32(c, s));
                let r = self.m.emit(blk, Ty::F32, SsaOp::RoundEvenF32(c));
                let i = if fmt.num == NumFormat::Unorm {
                    self.m.emit(blk, Ty::U32, SsaOp::CvtU32F32(r))
                } else {
                    self.m.emit(blk, Ty::U32, SsaOp::CvtI32F32(r))
                };
                masked(self, i)
            }
            NumFormat::Uscaled => {
                let f = self.as_f32(val);
                let i = self.m.emit(blk, Ty::U32, SsaOp::CvtU32F32(f));
                masked(self, i)
            }
            NumFormat::Sscaled => {
                let f = self.as_f32(val);
                let i = self.m.emit(blk, Ty::U32, SsaOp::CvtI32F32(f));
                masked(self, i)
            }
        }
    }

    /// The dwords a typed store writes: components packed little-end first.
    /// Formats narrower than a dword per element would need a non-atomic
    /// read-modify-write of neighbouring bytes, and are refused.
    fn typed_store_dwords(&mut self, vals: &[ValueId], fmt: FormatInfo) -> Option<Vec<ValueId>> {
        let bytes = fmt.bytes_per_element();
        if !bytes.is_multiple_of(4) {
            return None;
        }
        let blk = self.cur_block;
        let comps: Vec<ValueId> = (0..fmt.comps as usize)
            .map(|k| match vals.get(k) {
                Some(&v) => v,
                None => self.konst(0),
            })
            .collect();
        if fmt.num == NumFormat::Float && fmt.bits == 16 {
            let mut out = Vec::new();
            for pair in comps.chunks(2) {
                let a = self.as_f32(pair[0]);
                let b = match pair.get(1) {
                    Some(&v) => self.as_f32(v),
                    None => self.konst_f(0.0),
                };
                out.push(self.m.emit(blk, Ty::U32, SsaOp::PackHalf2x16(a, b)));
            }
            return Some(out);
        }
        let per_dword = (32 / u32::from(fmt.bits)) as usize;
        let mut out = Vec::new();
        for group in comps.chunks(per_dword) {
            let mut acc: Option<ValueId> = None;
            for (i, &c) in group.iter().enumerate() {
                let enc = self.encode_component(c, fmt);
                let part = if i == 0 {
                    enc
                } else {
                    let sh = self.konst(i as u32 * u32::from(fmt.bits));
                    self.m.emit(blk, Ty::U32, SsaOp::ShlU32(enc, sh))
                };
                acc = Some(match acc {
                    None => part,
                    Some(a) => self.m.emit(blk, Ty::U32, SsaOp::OrU32(a, part)),
                });
            }
            out.extend(acc);
        }
        Some(out)
    }

    /// Integer texel coordinates (`image_load` / `image_store`), as
    /// the float sample coordinates for raw dwords.
    fn int_coords(&mut self, first: u8, dim: u8) -> (ValueId, ValueId, ValueId, u8) {
        let x = self.read_vgpr(first);
        match dim & 7 {
            0 => {
                let z = self.konst(0);
                (x, z, z, 1)
            }
            1 | 6 => {
                let y = self.read_vgpr(first + 1);
                let z = self.konst(0);
                (x, y, z, 2)
            }
            4 => {
                let layer = self.read_vgpr(first + 1);
                let z = self.konst(0);
                (x, z, layer, 2)
            }
            _ => {
                let y = self.read_vgpr(first + 1);
                let z = self.read_vgpr(first + 2);
                (x, y, z, 3)
            }
        }
    }

    fn unpack_u16_pair(&mut self, vgpr: u8) -> (ValueId, ValueId) {
        let v = self.read_vgpr(vgpr);
        let blk = self.cur_block;
        let mask = self.konst(0xffff);
        let sixteen = self.konst(16);
        let lo = self.m.emit(blk, Ty::U32, SsaOp::AndU32(v, mask));
        let hi = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(v, sixteen));
        (lo, hi)
    }

    /// A sample's address, one dword per component, from `first`: the
    /// offset, bias and z-compare dwords, `grad_n` derivatives per direction,
    /// then `tail_n` coordinate / LOD / clamp components. With `a16` (GFX10)
    /// the offset and z-compare stay whole dwords, the bias is a half in its
    /// own dword, each direction's derivatives are packed halves (an odd
    /// count padded), and the coordinates, LOD and clamp are halves packed
    /// back to back; halves are returned widened to float bits.
    fn sample_address(
        &mut self,
        first: u8,
        a16: bool,
        g16: bool,
        offset: usize,
        bias: usize,
        compare: usize,
        grad_n: usize,
        tail_n: usize,
    ) -> Vec<ValueId> {
        let mut out = Vec::new();
        let mut reg = first;
        if !a16 && !(g16 && grad_n > 0) {
            let n = offset + bias + compare + 2 * grad_n + tail_n;
            for k in 0..n {
                out.push(self.read_vgpr(first + k as u8));
            }
            return out;
        }
        let blk = self.cur_block;
        let half = |this: &mut Self, v: ValueId| {
            let f = this.m.emit(blk, Ty::F32, SsaOp::HalfToF32(v));
            this.as_u32(f)
        };
        for _ in 0..offset {
            out.push(self.read_vgpr(reg));
            reg += 1;
        }
        for _ in 0..bias {
            let v = self.read_vgpr(reg);
            out.push(if a16 { half(self, v) } else { v });
            reg += 1;
        }
        for _ in 0..compare {
            out.push(self.read_vgpr(reg));
            reg += 1;
        }
        let packed = |this: &mut Self, reg: &mut u8, n: usize, out: &mut Vec<ValueId>| {
            for k in 0..n {
                let (lo, hi) = this.unpack_u16_pair(*reg + (k / 2) as u8);
                out.push(half(this, if k % 2 == 0 { lo } else { hi }));
            }
            *reg += n.div_ceil(2) as u8;
        };
        if grad_n > 0 {
            if a16 || g16 {
                packed(self, &mut reg, grad_n, &mut out);
                packed(self, &mut reg, grad_n, &mut out);
            } else {
                for _ in 0..(2 * grad_n) {
                    out.push(self.read_vgpr(reg));
                    reg += 1;
                }
            }
        }
        if a16 {
            packed(self, &mut reg, tail_n, &mut out);
        } else {
            for _ in 0..tail_n {
                out.push(self.read_vgpr(reg));
                reg += 1;
            }
        }
        out
    }

    /// Packed 16-bit integer texel coordinates (`a16`) for `image_load` / `image_store`.
    fn int_coords_a16(
        &mut self,
        first: u8,
        dim: u8,
        mip: bool,
    ) -> (ValueId, ValueId, ValueId, Option<ValueId>) {
        let (v0_lo, v0_hi) = self.unpack_u16_pair(first);
        let zero = self.konst(0);
        match dim & 7 {
            0 => (v0_lo, zero, zero, mip.then_some(v0_hi)),
            1 | 6 => {
                let lod = mip.then(|| self.unpack_u16_pair(first + 1).0);
                (v0_lo, v0_hi, zero, lod)
            }
            4 => {
                let lod = mip.then(|| self.unpack_u16_pair(first + 1).0);
                (v0_lo, zero, v0_hi, lod)
            }
            _ => {
                let (v1_lo, v1_hi) = self.unpack_u16_pair(first + 1);
                (v0_lo, v0_hi, v1_lo, mip.then_some(v1_hi))
            }
        }
    }

    fn image_slot(&mut self, pc: usize, storage: bool) -> Result<u32, LowerError> {
        fn count_of(m: &mut SsaModule, storage: bool) -> &mut u32 {
            if storage {
                &mut m.storage_slots
            } else {
                &mut m.texture_slots
            }
        }
        let (slot, table, looked_up, dim, other, sampler) = self
            .image_slots
            .get(&pc)
            .ok_or(LowerError::Unsupported {
                pc,
                desc: "image descriptor not traced",
            })?
            .clone();
        let span = if table.is_some() { TABLE_SLOTS + 1 } else { 1 };
        if slot + span > MAX_IMAGE_SLOTS {
            return Err(LowerError::Unsupported {
                pc,
                desc: "image descriptor slot limit exceeded",
            });
        }
        let count = if storage {
            &mut self.m.storage_slots
        } else {
            &mut self.m.texture_slots
        };
        *count = (*count).max(slot + span);
        match &sampler {
            Some(SamplerPick::Table(_)) => {
                let picks = crate::resource::SAMPLER_PICK_BASE + crate::resource::SAMPLER_PICKS;
                self.m.texture_slots = self.m.texture_slots.max(picks);
            }
            Some(SamplerPick::Arm { slot: arm, .. }) => {
                if *arm >= MAX_IMAGE_SLOTS {
                    return Err(LowerError::Unsupported {
                        pc,
                        desc: "image descriptor slot limit exceeded",
                    });
                }
                self.m.texture_slots = self.m.texture_slots.max(arm + 1);
            }
            None => {}
        }
        self.pending_sampler_pick = sampler;
        if let Some(first) = looked_up {
            if !storage {
                let bank = crate::resource::dynamic::bank_of(dim);
                self.pending_slot_index = Some(self.dyn_find(first, bank, None).0);
                return Ok(slot | SHARED_SLOT);
            }
            let count = count_of(&mut self.m, storage);
            *count = (*count).max(DYN_BASE + DYN_SLOTS);
            self.pending_slot_index = Some(self.dyn_pick_gated(first, slot, None));
            return Ok(slot);
        }
        self.pending_slot_index = match table {
            Some(t) => {
                let pick = self.table_pick(&t).ok_or(LowerError::Unsupported {
                    pc,
                    desc: "descriptor table address not traceable",
                })?;
                Some(if crate::resource::lookup_enabled() {
                    *count_of(&mut self.m, storage) =
                        (*count_of(&mut self.m, storage)).max(DYN_BASE + DYN_SLOTS);
                    self.table_or_looked_up(&t, pick, slot)
                } else {
                    pick
                })
            }
            None => None,
        };
        if let (Some(o), None) = (other, self.pending_slot_index) {
            if o.slot >= MAX_IMAGE_SLOTS {
                return Err(LowerError::Unsupported {
                    pc,
                    desc: "image descriptor slot limit exceeded",
                });
            }
            let c = count_of(&mut self.m, storage);
            *c = (*c).max(o.slot + 1);
            let is_other = self.holds_entry(&o.at, 0).ok_or(LowerError::Unsupported {
                pc,
                desc: "descriptor table address not traceable",
            })?;
            let step = self.konst(o.slot.wrapping_sub(slot));
            let zero = self.konst(0);
            let blk = self.cur_block;
            self.pending_slot_index = Some(self.m.emit(
                blk,
                Ty::U32,
                SsaOp::SelectU32 {
                    cond: is_other,
                    t: step,
                    f: zero,
                },
            ));
        }
        Ok(slot)
    }

    /// `arm` when SGPR `r` holds `value`, else the use's `own` slot.
    fn sampler_arm(&mut self, r: u8, value: u32, arm: u32, own: u32) -> ValueId {
        let holds = self.read_sgpr(r);
        let value = self.konst(value);
        let (arm, own) = (self.konst(arm), self.konst(own));
        let blk = self.cur_block;
        let cond = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: crate::rdna2::CmpOp::Eq,
                ty: crate::rdna2::CmpType::U32,
                a: holds,
                b: value,
            },
        );
        self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond,
                t: arm,
                f: own,
            },
        )
    }

    /// The sampler-array slot of the S# the shader loaded into `first..+4`
    /// from the sampler table at `base`: the pick slot of the first of the
    /// table's [`crate::resource::SAMPLER_PICKS`] entries with its words, or
    /// the use's `own` slot (which holds entry 0).
    fn sampler_pick(&mut self, base: &Origin, first: u8, own: u32) -> Option<ValueId> {
        let base = self.origin_address(base)?;
        let words: [ValueId; 4] = std::array::from_fn(|i| self.read_sgpr(first + i as u8));
        let mut pick = self.konst(own);
        // Every way here loaded it in one place: the entry's number is in the
        // address. The character programs pick nine samplers a pixel, each
        // 128 loads by the words.
        if let Some(&(loaded, 0, addr, off)) = self.picked_words.get(&words[0])
            && (1u8..4).all(|k| {
                self.picked_words
                    .get(&words[k as usize])
                    .is_some_and(|w| (w.0, w.1) == (loaded, k))
            })
        {
            let blk = self.cur_block;
            let at = self.m.emit(blk, Ty::U32, SsaOp::UnpackLoU64(addr));
            let start = self.m.emit(blk, Ty::U32, SsaOp::UnpackLoU64(base));
            let into = self.m.emit(blk, Ty::U32, SsaOp::SubU32(at, start));
            let off = self.konst(off);
            let into = self.m.emit(blk, Ty::U32, SsaOp::AddU32(into, off));
            let four = self.konst(4);
            let k = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(into, four));
            let most = self.konst(crate::resource::SAMPLER_PICKS);
            let held = self.m.emit(
                blk,
                Ty::Bool,
                SsaOp::Cmp {
                    op: crate::rdna2::CmpOp::Lt,
                    ty: crate::rdna2::CmpType::U32,
                    a: k,
                    b: most,
                },
            );
            let slots = self.konst(crate::resource::SAMPLER_PICK_BASE);
            let slot = self.m.emit(blk, Ty::U32, SsaOp::AddU32(slots, k));
            return Some(self.m.emit(
                blk,
                Ty::U32,
                SsaOp::SelectU32 {
                    cond: held,
                    t: slot,
                    f: pick,
                },
            ));
        }
        for k in (0..crate::resource::SAMPLER_PICKS).rev() {
            let mut all: Option<ValueId> = None;
            for (i, &word) in (0u32..).zip(&words) {
                let blk = self.cur_block;
                let entry = self.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::BdaLoad {
                        addr: base,
                        byte_offset: 16 * k + 4 * i,
                        count: 1,
                    },
                );
                let eq = self.m.emit(
                    blk,
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: crate::rdna2::CmpOp::Eq,
                        ty: crate::rdna2::CmpType::U32,
                        a: entry,
                        b: word,
                    },
                );
                all = Some(match all {
                    Some(a) => self.m.emit(blk, Ty::Bool, SsaOp::LogicalAnd(a, eq)),
                    None => eq,
                });
            }
            let slot = self.konst(crate::resource::SAMPLER_PICK_BASE + k);
            let blk = self.cur_block;
            pick = self.m.emit(
                blk,
                Ty::U32,
                SsaOp::SelectU32 {
                    cond: all?,
                    t: slot,
                    f: pick,
                },
            );
        }
        Some(pick)
    }

    /// A table pick that found none of the table's first [`TABLE_SLOTS`]
    /// entries looks the T# up by its words instead. Without this a T# past
    /// entry 15 read the zero image: a UI texture table indexed past its 16th
    /// entry drew the font page holding the x-height glyphs (a, c, e, m, n, o,
    /// r, s, u, v, w, x) as solid blocks. Missing both, it still reads the
    /// zero image (offset `TABLE_SLOTS`).
    fn table_or_looked_up(&mut self, t: &TablePick, pick: ValueId, slot: u32) -> ValueId {
        let blk = self.cur_block;
        let none = self.konst(TABLE_SLOTS);
        let table_missed = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: crate::rdna2::CmpOp::Eq,
                ty: crate::rdna2::CmpType::U32,
                a: pick,
                b: none,
            },
        );
        let looked = self.dyn_pick_gated(t.first_sgpr, slot, Some(table_missed));
        let blk = self.cur_block;
        let zero = self.konst(0);
        let none = self.konst(TABLE_SLOTS);
        // A by-words miss is offset 0, the table's entry 0: the zero image.
        let looked_missed = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: crate::rdna2::CmpOp::Eq,
                ty: crate::rdna2::CmpType::U32,
                a: looked,
                b: zero,
            },
        );
        let looked = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: looked_missed,
                t: none,
                f: looked,
            },
        );
        self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: table_missed,
                t: looked,
                f: pick,
            },
        )
    }

    /// A user SGPR-based 32-bit value, as at the shader's entry.
    fn origin_word(&mut self, o: &Origin) -> Option<ValueId> {
        match o {
            Origin::User(n) => Some(self.m.emit(0, Ty::U32, SsaOp::PushConstSgpr(*n))),
            Origin::Const(c) => Some(self.konst(*c)),
            Origin::Add { base, delta } => {
                let b = self.origin_word(base)?;
                let d = self.konst(*delta as u32);
                let blk = self.cur_block;
                Some(self.m.emit(blk, Ty::U32, SsaOp::AddU32(b, d)))
            }
            _ => None,
        }
    }

    /// The 64-bit address a static table base names ([`Origin`] of a pair).
    fn origin_address(&mut self, o: &Origin) -> Option<ValueId> {
        let (lo, hi) = match o {
            Origin::User(n) => (
                self.m.emit(0, Ty::U32, SsaOp::PushConstSgpr(*n)),
                self.m.emit(0, Ty::U32, SsaOp::PushConstSgpr(n + 1)),
            ),
            // A table named by 32 bits: its high half came in s31, as for
            // `s_load_dword`'s.
            Origin::Pair { lo, hi } if **hi == Origin::Const(0) => (
                self.origin_word(lo)?,
                self.m.emit(0, Ty::U32, SsaOp::PushConstSgpr(31)),
            ),
            Origin::Pair { lo, hi } => (self.origin_word(lo)?, self.origin_word(hi)?),
            Origin::Add { base, delta } => {
                let b = self.origin_address(base)?;
                let lo = self.konst(*delta as u32);
                let hi = self.konst((*delta >> 32) as u32);
                let blk = self.cur_block;
                let d = self.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo, hi });
                return Some(self.m.emit(blk, Ty::U64, SsaOp::AddU64(b, d)));
            }
            _ => return None,
        };
        let blk = self.cur_block;
        Some(self.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo, hi }))
    }

    /// The run-time slot offset (from `slot`) of the storage T# in SGPRs
    /// from `first`, looked up by its words: `DYN_BASE + p - slot` where the
    /// host gave them position `p`, else 0 (`slot` itself, the default
    /// image). Asks the host on a miss only where `ask_if` also holds (a
    /// table use asks only when its table missed too, so T#s the table holds
    /// take none of the looked-up positions).
    fn dyn_pick_gated(&mut self, first: u8, slot: u32, ask_if: Option<ValueId>) -> ValueId {
        let (found, missed) = self.dyn_find(first, crate::resource::dynamic::STORAGE, ask_if);
        self.dyn_offset(found, missed, slot)
    }

    /// Looks the T# in SGPRs from `first` up by its words in the table the
    /// host mirrors them into ([`crate::resource::dynamic`]): what its cell
    /// holds, or 0, and whether that is a miss. A miss (where `ask_if` holds)
    /// asks the host for the words once per hash until its next take
    /// ([`Self::dyn_request`]).
    fn dyn_find(&mut self, first: u8, bank: u32, ask_if: Option<ValueId>) -> (ValueId, ValueId) {
        use crate::resource::dynamic::{
            ASK, GROUP, GROUPS, HASH_PRIME, HASH_SEED, PROBES, STORAGE, TAG_PRIME, TAG_SEED,
        };
        let words: Vec<ValueId> = (0..8).map(|i| self.read_sgpr(first + i)).collect();
        if let Some(&(blk, found, missed)) = self.dyn_lookups.get(&(words.clone(), bank))
            && blk == self.cur_block
        {
            return (found, missed);
        }
        let [groups, requests] = [0, 2].map(|k| {
            let lo = self.m.emit(0, Ty::U32, SsaOp::DynTableWord(k));
            let hi = self.m.emit(0, Ty::U32, SsaOp::DynTableWord(k + 1));
            let blk = self.cur_block;
            self.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo, hi })
        });
        let hash = self.dyn_hash(&words, HASH_SEED ^ bank, HASH_PRIME, 15, SsaOp::XorU32);
        let tag = self.dyn_hash(&words, TAG_SEED ^ bank, TAG_PRIME, 16, SsaOp::AddU32);
        let zero = self.konst(0);
        let mask = self.konst(GROUPS - 1);
        let size = self.konst(GROUP);
        let blk = self.cur_block;
        let at = self.m.emit(blk, Ty::U32, SsaOp::AndU32(hash, mask));
        let at = self.m.emit(blk, Ty::U32, SsaOp::MulU32(at, size));
        let addr = self.dyn_address(groups, at);
        let blk = self.cur_block;
        let mut found = zero;
        for probe in 0..PROBES {
            let [tags, slots] = [0, 16].map(|half| {
                self.m.emit(
                    blk,
                    Ty::U32x4,
                    SsaOp::BdaLoad {
                        addr,
                        byte_offset: probe * GROUP + half,
                        count: 4,
                    },
                )
            });
            for cell in 0..4 {
                let t = self.m.emit(blk, Ty::U32, SsaOp::ExtractLane(tags, cell));
                let s = self.m.emit(blk, Ty::U32, SsaOp::ExtractLane(slots, cell));
                let same = self.m.emit(
                    blk,
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: crate::rdna2::CmpOp::Eq,
                        ty: crate::rdna2::CmpType::U32,
                        a: t,
                        b: tag,
                    },
                );
                // One cell holds the words; an empty one adds 0.
                let held = self.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::SelectU32 {
                        cond: same,
                        t: s,
                        f: zero,
                    },
                );
                found = self.m.emit(blk, Ty::U32, SsaOp::OrU32(found, held));
            }
        }
        let missed = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: crate::rdna2::CmpOp::Eq,
                ty: crate::rdna2::CmpType::U32,
                a: found,
                b: zero,
            },
        );
        // Only a miss asks, and a hit the host wants to hear of (`ASK`): the
        // request runs in a block of its own, so the other hits (nearly every
        // access) cost no atomics.
        let head = self.cur_block;
        let (found, wanted) = if bank == STORAGE {
            (found, missed)
        } else {
            let one = self.konst(1);
            let last = self.konst(ASK - 1);
            let less = self.m.emit(head, Ty::U32, SsaOp::SubU32(found, one));
            // 0 and all from `ASK` on.
            let wanted = SsaOp::Cmp {
                op: crate::rdna2::CmpOp::Ge,
                ty: crate::rdna2::CmpType::U32,
                a: less,
                b: last,
            };
            let wanted = self.m.emit(head, Ty::Bool, wanted);
            let slot = self.m.emit(head, Ty::U32, SsaOp::AndU32(found, last));
            (slot, wanted)
        };
        let ask = match ask_if {
            Some(c) => self.m.emit(head, Ty::Bool, SsaOp::LogicalAnd(wanted, c)),
            None => wanted,
        };
        let then = self.m.new_block();
        let merge = self.m.new_block();
        self.m.blocks[head].term = Terminator::BranchCond {
            cond: ask,
            true_block: then,
            false_block: merge,
            merge_block: merge,
        };
        self.cur_block = then;
        self.dyn_request(requests, hash, bank, &words);
        let end = self.cur_block;
        self.m.blocks[end].term = Terminator::Branch(merge);
        self.cur_block = merge;
        if ask_if.is_none() {
            self.dyn_lookups
                .insert((words, bank), (merge, found, missed));
        }
        (found, missed)
    }

    /// The slot offset from `slot` of looked-up entry `found` (`p + 1` is
    /// slot `DYN_BASE + p`, offset `DYN_BASE - 1 - slot`), or 0 where
    /// `missed`.
    fn dyn_offset(&mut self, found: ValueId, missed: ValueId, slot: u32) -> ValueId {
        let zero = self.konst(0);
        let shift = self.konst((DYN_BASE - 1).wrapping_sub(slot));
        let blk = self.cur_block;
        let offset = self.m.emit(blk, Ty::U32, SsaOp::AddU32(found, shift));
        self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: missed,
                t: zero,
                f: offset,
            },
        )
    }

    /// `table + at` (`at` a byte offset into the looked-up table).
    fn dyn_address(&mut self, table: ValueId, at: ValueId) -> ValueId {
        let zero = self.konst(0);
        let blk = self.cur_block;
        let at = self
            .m
            .emit(blk, Ty::U64, SsaOp::PackU64 { lo: at, hi: zero });
        self.m.emit(blk, Ty::U64, SsaOp::AddU64(table, at))
    }

    /// [`crate::resource::dynamic::hash`] or `tag` of `words`: each mixed in
    /// by `mix`, then multiplied, and the result folded by `fold` bits.
    fn dyn_hash(
        &mut self,
        words: &[ValueId],
        seed: u32,
        prime: u32,
        fold: u32,
        mix: fn(ValueId, ValueId) -> SsaOp,
    ) -> ValueId {
        let prime = self.konst(prime);
        let mut h = self.konst(seed);
        for &w in words {
            let blk = self.cur_block;
            h = self.m.emit(blk, Ty::U32, mix(h, w));
            h = self.m.emit(blk, Ty::U32, SsaOp::MulU32(h, prime));
        }
        let k = self.konst(fold);
        let blk = self.cur_block;
        let high = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(h, k));
        self.m.emit(blk, Ty::U32, SsaOp::XorU32(h, high))
    }

    /// Writes a request for `words` (missed) where the invocation is the one
    /// whose atomic set its hash's bit: the count, the shape and words, a
    /// device memory barrier, then dword 0, so the host never sees dword 0
    /// before the words. Every other invocation's atomics and stores go to the
    /// sink, which nothing reads (the translation's stores carry no condition).
    fn dyn_request(&mut self, table: ValueId, hash: ValueId, bank: u32, words: &[ValueId]) {
        use crate::rdna2::AtomicOp;
        use crate::resource::dynamic::{
            HEADER, MAX_REQUESTS, RECORD, REQUESTED, REQUESTED_BITS, REQUESTS, SINK,
        };
        let first = self.m.next_id;
        let sink = self.konst(SINK);
        let zero = self.konst(0);
        let one = self.konst(1);
        let k5 = self.konst(5);
        let k31 = self.konst(31);
        let word_mask = self.konst(REQUESTED_BITS / 32 - 1);
        let four = self.konst(4);
        let requested = self.konst(REQUESTED);
        let blk = self.cur_block;
        let word = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(hash, k5));
        let word = self.m.emit(blk, Ty::U32, SsaOp::AndU32(word, word_mask));
        let word = self.m.emit(blk, Ty::U32, SsaOp::MulU32(word, four));
        let word = self.m.emit(blk, Ty::U32, SsaOp::AddU32(word, requested));
        let shift = self.m.emit(blk, Ty::U32, SsaOp::AndU32(hash, k31));
        let bit = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(one, shift));
        let bit_addr = self.dyn_address(table, word);
        // A word the host cannot serve is missed by every pixel: only those
        // that see its bit unset go to the one dword all of them share.
        let done = (self.m.stage == Stage::Pixel).then(|| {
            let blk = self.cur_block;
            let load = SsaOp::BdaLoad {
                addr: bit_addr,
                byte_offset: 0,
                count: 1,
            };
            let now = self.m.emit(blk, Ty::U32, load);
            let set = self.m.emit(blk, Ty::U32, SsaOp::AndU32(now, bit));
            let unset = SsaOp::Cmp {
                op: crate::rdna2::CmpOp::Eq,
                ty: crate::rdna2::CmpType::U32,
                a: set,
                b: zero,
            };
            let unset = self.m.emit(blk, Ty::Bool, unset);
            let (ask, done) = (self.m.new_block(), self.m.new_block());
            self.m.blocks[blk].term = Terminator::BranchCond {
                cond: unset,
                true_block: ask,
                false_block: done,
                merge_block: done,
            };
            self.cur_block = ask;
            done
        });
        let blk = self.cur_block;
        let before = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::BdaAtomic {
                op: AtomicOp::Or,
                addr: bit_addr,
                val: bit,
                cmp: None,
            },
        );
        let set = self.m.emit(blk, Ty::U32, SsaOp::AndU32(before, bit));
        let unset = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: crate::rdna2::CmpOp::Eq,
                ty: crate::rdna2::CmpType::U32,
                a: set,
                b: zero,
            },
        );
        let fresh = unset;
        let header = self.konst(HEADER);
        let count_at = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: fresh,
                t: header,
                f: sink,
            },
        );
        let count_addr = self.dyn_address(table, count_at);
        let blk = self.cur_block;
        let n = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::BdaAtomic {
                op: AtomicOp::Add,
                addr: count_addr,
                val: one,
                cmp: None,
            },
        );
        let ring = self.konst(MAX_REQUESTS - 1);
        let size = self.konst(RECORD);
        let base = self.konst(REQUESTS);
        let slot = self.m.emit(blk, Ty::U32, SsaOp::AndU32(n, ring));
        let at = self.m.emit(blk, Ty::U32, SsaOp::MulU32(slot, size));
        let at = self.m.emit(blk, Ty::U32, SsaOp::AddU32(at, base));
        let record_at = self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: fresh,
                t: at,
                f: sink,
            },
        );
        let record = self.dyn_address(table, record_at);
        let shape = self.konst(bank | (words.len() as u32) << 8);
        let rest: Vec<ValueId> = std::iter::once(shape)
            .chain(words.iter().copied())
            .collect();
        let blk = self.cur_block;
        for (k, &v) in rest.iter().enumerate() {
            self.m.emit(
                blk,
                Ty::U32,
                SsaOp::BdaStore {
                    addr: record,
                    byte_offset: 4 + 4 * k as u32,
                    values: vec![v],
                },
            );
        }
        self.m.emit(
            blk,
            Ty::U32,
            SsaOp::MemoryBarrier {
                scope: 1,
                semantics: 0x848,
            },
        );
        let tag = self.m.emit(blk, Ty::U32, SsaOp::AddU32(n, one));
        self.m.emit(
            blk,
            Ty::U32,
            SsaOp::BdaStore {
                addr: record,
                byte_offset: 0,
                values: vec![tag],
            },
        );
        self.m.request_ops.push(first..self.m.next_id);
        if let Some(done) = done {
            self.m.blocks[blk].term = Terminator::Branch(done);
            self.cur_block = done;
        }
    }

    /// Which of a table's first [`TABLE_SLOTS`] descriptors the one in
    /// SGPRs is (the first whose dwords 0-3 equal its own), or
    /// `TABLE_SLOTS` (the zero image) if none: the run-time slot offset of
    /// an image the shader picks from a table ([`Origin::Table`]).
    fn table_pick(&mut self, t: &TablePick) -> Option<ValueId> {
        let mut pick = self.konst(TABLE_SLOTS);
        for k in (0..TABLE_SLOTS).rev() {
            let found = self.holds_entry(t, k)?;
            let kv = self.konst(k);
            let blk = self.cur_block;
            pick = self.m.emit(
                blk,
                Ty::U32,
                SsaOp::SelectU32 {
                    cond: found,
                    t: kv,
                    f: pick,
                },
            );
        }
        Some(pick)
    }

    /// Whether dwords 0-3 of the descriptor in SGPRs are those of the table's
    /// entry `k`.
    fn holds_entry(&mut self, t: &TablePick, k: u32) -> Option<ValueId> {
        let base = self.origin_address(&t.base)?;
        let at = u32::try_from(i64::from(t.offset) + 32 * i64::from(k)).ok()?;
        let mut all: Option<ValueId> = None;
        for i in 0..4u8 {
            let w = self.read_sgpr(t.first_sgpr + i);
            let blk = self.cur_block;
            let entry = self.m.emit(
                blk,
                Ty::U32,
                SsaOp::BdaLoad {
                    addr: base,
                    byte_offset: at + 4 * u32::from(i),
                    count: 1,
                },
            );
            let eq = self.m.emit(
                blk,
                Ty::Bool,
                SsaOp::Cmp {
                    op: crate::rdna2::CmpOp::Eq,
                    ty: crate::rdna2::CmpType::U32,
                    a: entry,
                    b: w,
                },
            );
            all = Some(match all {
                Some(a) => self.m.emit(blk, Ty::Bool, SsaOp::LogicalAnd(a, eq)),
                None => eq,
            });
        }
        all
    }

    /// Writes the components `dmask` selects from a `U32x4` result to
    /// consecutive VGPRs from `dst`. `image_gather4_l` (and `_l_o`) at the level
    /// it names, as four texel fetches in the gather's order (u0,v1) (u1,v1)
    /// (u1,v0) (u0,v0): Vulkan's core gather has no level and read level 0. The
    /// level is rounded to a whole one and coordinates past the edge are
    /// clamped, whatever the sampler says. `offset` is the packed VGPR offset
    /// (6-bit signed x at bit 0, y at 8).
    fn gather_at_level(
        &mut self,
        slot: u32,
        dim: ImageDim,
        [u, v, layer]: [ValueId; 3],
        lod: ValueId,
        offset: Option<ValueId>,
        comp: u8,
        compare: Option<(ValueId, u8)>,
    ) -> [ValueId; 4] {
        let slot_index = self.pending_slot_index;
        let blk = self.cur_block;
        let zero_f = self.konst_f(0.0);
        let half = self.konst_f(0.5);
        let zero = self.konst(0);
        let one = self.konst(1);
        let lod = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(lod, zero_f));
        let lod = self.m.emit(blk, Ty::F32, SsaOp::RoundEvenF32(lod));
        let level = self.m.emit(blk, Ty::U32, SsaOp::CvtU32F32(lod));
        let size = self.m.emit(
            blk,
            Ty::U32x4,
            SsaOp::ImageQuerySize {
                slot,
                slot_index,
                dim,
                lod: level,
            },
        );
        let z = if dim == ImageDim::D2Array {
            let l = self.m.emit(blk, Ty::F32, SsaOp::RoundEvenF32(layer));
            let l = self.m.emit(blk, Ty::F32, SsaOp::MaxF32(l, zero_f));
            self.m.emit(blk, Ty::U32, SsaOp::CvtU32F32(l))
        } else {
            zero
        };
        // The first texel on each axis: floor(coord * size - 0.5) + offset,
        // and the one after it, both clamped to [0, size - 1].
        let axis = |b: &mut Self, coord: ValueId, lane: u8, shift: u32| -> [ValueId; 2] {
            let blk = b.cur_block;
            let n = b.m.emit(blk, Ty::U32, SsaOp::ExtractLane(size, lane));
            let nf = b.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(n));
            let t = b.m.emit(blk, Ty::F32, SsaOp::MulF32(coord, nf));
            let t = b.m.emit(blk, Ty::F32, SsaOp::SubF32(t, half));
            let t = b.m.emit(blk, Ty::F32, SsaOp::FloorF32(t));
            let mut first = b.m.emit(blk, Ty::U32, SsaOp::CvtI32F32(t));
            if let Some(packed) = offset {
                let at = b.konst(shift);
                let width = b.konst(6);
                let by = b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::BfeI32 {
                        src: packed,
                        offset: at,
                        width,
                    },
                );
                first = b.m.emit(blk, Ty::U32, SsaOp::AddU32(first, by));
            }
            let next = b.m.emit(blk, Ty::U32, SsaOp::AddU32(first, one));
            let last = b.m.emit(blk, Ty::U32, SsaOp::SubU32(n, one));
            [first, next].map(|x| {
                let blk = b.cur_block;
                let below = b.m.emit(
                    blk,
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: CmpOp::Lt,
                        ty: CmpType::I32,
                        a: x,
                        b: zero,
                    },
                );
                let x = b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::SelectU32 {
                        cond: below,
                        t: zero,
                        f: x,
                    },
                );
                let past = b.m.emit(
                    blk,
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: CmpOp::Gt,
                        ty: CmpType::U32,
                        a: x,
                        b: last,
                    },
                );
                b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::SelectU32 {
                        cond: past,
                        t: last,
                        f: x,
                    },
                )
            })
        };
        let [x0, x1] = axis(self, u, 0, 0);
        let [y0, y1] = axis(self, v, 1, 8);
        [(x0, y1), (x1, y1), (x1, y0), (x0, y0)].map(|(x, y)| {
            let blk = self.cur_block;
            let texel = self.m.emit(
                blk,
                Ty::U32x4,
                SsaOp::ImageFetch {
                    slot,
                    slot_index,
                    dim,
                    x,
                    y,
                    z,
                    lod: Some(level),
                },
            );
            let bits = self.m.emit(blk, Ty::U32, SsaOp::ExtractLane(texel, comp));
            match compare {
                Some((dref, samp)) => self.depth_compare(dref, bits, samp),
                None => bits,
            }
        })
    }

    /// A comparison gather's texel: 1.0 where `ref <func> texel` holds, by
    /// the S#'s DEPTH_COMPARE_FUNC (word 0 bits 12-14: never, less, equal,
    /// less-equal, greater, not-equal, greater-equal, always), else 0.0.
    fn depth_compare(&mut self, dref: ValueId, texel_bits: ValueId, samp: u8) -> ValueId {
        let w0 = self.read_sgpr(samp);
        let blk = self.cur_block;
        let twelve = self.konst(12);
        let seven = self.konst(7);
        let func = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(w0, twelve));
        let func = self.m.emit(blk, Ty::U32, SsaOp::AndU32(func, seven));
        let texel = self.as_f32(texel_bits);
        let fcmp = |b: &mut Self, op: CmpOp| {
            let blk = b.cur_block;
            b.m.emit(
                blk,
                Ty::Bool,
                SsaOp::Cmp {
                    op,
                    ty: CmpType::F32,
                    a: dref,
                    b: texel,
                },
            )
        };
        let less = fcmp(self, CmpOp::Lt);
        let equal = fcmp(self, CmpOp::Eq);
        let greater = fcmp(self, CmpOp::Gt);
        let blk = self.cur_block;
        let less_eq = self.m.emit(blk, Ty::Bool, SsaOp::LogicalOr(less, equal));
        let greater_eq = self.m.emit(blk, Ty::Bool, SsaOp::LogicalOr(greater, equal));
        let not_eq = self.m.emit(blk, Ty::Bool, SsaOp::LogicalNot(equal));
        let mut pass = None;
        for (code, holds) in [
            (1u32, less),
            (2, equal),
            (3, less_eq),
            (4, greater),
            (5, not_eq),
            (6, greater_eq),
        ] {
            let k = self.konst(code);
            let blk = self.cur_block;
            let is = self.m.emit(
                blk,
                Ty::Bool,
                SsaOp::Cmp {
                    op: CmpOp::Eq,
                    ty: CmpType::U32,
                    a: func,
                    b: k,
                },
            );
            let term = self.m.emit(blk, Ty::Bool, SsaOp::LogicalAnd(is, holds));
            pass = Some(match pass {
                Some(p) => self.m.emit(blk, Ty::Bool, SsaOp::LogicalOr(p, term)),
                None => term,
            });
        }
        let blk = self.cur_block;
        let always = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Eq,
                ty: CmpType::U32,
                a: func,
                b: seven,
            },
        );
        let pass = self.m.emit(
            blk,
            Ty::Bool,
            SsaOp::LogicalOr(pass.expect("terms"), always),
        );
        let one = self.konst(1.0f32.to_bits());
        let zero = self.konst(0);
        self.m.emit(
            blk,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: pass,
                t: one,
                f: zero,
            },
        )
    }

    fn write_dmask(&mut self, dst: u8, dmask: u8, texel: ValueId) {
        let blk = self.cur_block;
        let mut reg = dst;
        for comp in 0..4u8 {
            if dmask & (1 << comp) != 0 {
                let lane = self.m.emit(blk, Ty::U32, SsaOp::ExtractLane(texel, comp));
                self.write_vgpr(reg, lane);
                reg += 1;
            }
        }
    }

    /// Whether the T# at `rsrc` has an integer format, and a signed one: a
    /// `d16` access moves such a texel's low 16 bits, not a half float.
    fn d16_integer(&mut self, rsrc: u8) -> (ValueId, ValueId) {
        // The word masks of the format codes (0..=127) of each kind.
        let codes = |signed: bool| {
            let mut words = [0u32; 4];
            for code in 0..128u16 {
                let hit = match crate::format::gfx10_format(code) {
                    Some(f) => {
                        f.num == crate::format::NumFormat::Sint
                            || (!signed && f.num == crate::format::NumFormat::Uint)
                    }
                    None => false,
                };
                if hit {
                    words[usize::from(code / 32)] |= 1 << (code % 32);
                }
            }
            words
        };
        let word1 = self.read_sgpr(rsrc.wrapping_add(1));
        let (k20, k5, k3, k31, k1, zero) = (
            self.konst(20),
            self.konst(5),
            self.konst(0xf),
            self.konst(31),
            self.konst(1),
            self.konst(0),
        );
        let blk = self.cur_block;
        let code = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(word1, k20));
        let at = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(code, k5));
        let at = self.m.emit(blk, Ty::U32, SsaOp::AndU32(at, k3));
        let bit = self.m.emit(blk, Ty::U32, SsaOp::AndU32(code, k31));
        let [any, signed] = [false, true].map(|signed| {
            let mut word = zero;
            for (k, w) in codes(signed).into_iter().enumerate() {
                let (k, w) = (self.konst(k as u32), self.konst(w));
                let cond = self.cmp_u32(CmpOp::Eq, at, k);
                word = self.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::SelectU32 {
                        cond,
                        t: w,
                        f: word,
                    },
                );
            }
            let v = self.m.emit(blk, Ty::U32, SsaOp::LshrU32(word, bit));
            let v = self.m.emit(blk, Ty::U32, SsaOp::AndU32(v, k1));
            self.cmp_u32(CmpOp::Ne, v, zero)
        });
        (any, signed)
    }

    /// Writes `dmask` components from `texel` packed two halves per VGPR
    /// (`d16`). An odd last one leaves its register's high half as it was.
    fn write_dmask_d16(&mut self, dst: u8, dmask: u8, texel: ValueId, integer: Option<ValueId>) {
        let blk = self.cur_block;
        let lanes: Vec<ValueId> = (0..4u8)
            .filter(|comp| dmask & (1 << comp) != 0)
            .map(|comp| self.m.emit(blk, Ty::U32, SsaOp::ExtractLane(texel, comp)))
            .collect();
        for (k, pair) in lanes.chunks(2).enumerate() {
            let (lo, hi) = (pair[0], pair.get(1).copied());
            self.write_d16_pair(dst + k as u8, lo, hi, integer);
        }
    }

    fn write_d16_pair(
        &mut self,
        reg: u8,
        lo: ValueId,
        hi: Option<ValueId>,
        integer: Option<ValueId>,
    ) {
        let (k16, low) = (self.konst(16), self.konst(0xffff));
        let flo = self.as_f32(lo);
        let fhi = match hi {
            Some(v) => self.as_f32(v),
            None => self.konst_f(0.0),
        };
        let blk = self.cur_block;
        let mut packed = self.m.emit(blk, Ty::U32, SsaOp::PackHalf2x16(flo, fhi));
        if let Some(cond) = integer {
            let mut words = self.m.emit(blk, Ty::U32, SsaOp::AndU32(lo, low));
            if let Some(hi) = hi {
                let up = self.m.emit(blk, Ty::U32, SsaOp::ShlU32(hi, k16));
                words = self.m.emit(blk, Ty::U32, SsaOp::OrU32(words, up));
            }
            packed = self.m.emit(
                blk,
                Ty::U32,
                SsaOp::SelectU32 {
                    cond,
                    t: words,
                    f: packed,
                },
            );
        }
        if hi.is_none() {
            let keep = self.konst(0xffff_0000);
            let old = self.read_vgpr(reg);
            let old = self.m.emit(blk, Ty::U32, SsaOp::AndU32(old, keep));
            packed = self.m.emit(blk, Ty::U32, SsaOp::OrU32(old, packed));
        }
        self.write_vgpr(reg, packed);
    }
}

/// `di`, an image instruction, with its address at registers it neither reads
/// nor writes as data, and the first of them; `None` for any other.
fn with_address_at(di: &DecodedInst) -> Option<(DecodedInst, u8)> {
    let mut di = di.clone();
    let (Inst::ImageSample {
        dst: data,
        addr_vgpr,
        ..
    }
    | Inst::ImageLoad {
        dst: data,
        addr_vgpr,
        ..
    }
    | Inst::ImageStore {
        vdata: data,
        addr_vgpr,
        ..
    }
    | Inst::ImageAtomic {
        vdata: data,
        addr_vgpr,
        ..
    }
    | Inst::ImageBvh64IntersectRay {
        dst: data,
        addr_vgpr,
        ..
    }
    | Inst::ImageGetResInfo {
        dst: data,
        addr_vgpr,
        ..
    }
    | Inst::ImageGetLod {
        dst: data,
        addr_vgpr,
        ..
    }) = &mut di.inst
    else {
        return None;
    };
    // An address has at most 13 registers, data at most 5.
    let first = if *data < 128 { 224 } else { 64 };
    *addr_vgpr = first;
    Some((di, first))
}

/// Build an SSA module from decoded RDNA2 instructions + wave liveness analysis.
///
/// Loops are built again, at most a few times, when a body turns out to
/// define a register its header did not give a phi.
pub fn build_ssa(
    program: &[DecodedInst],
    wave: &WaveAnalysis,
    workgroup_size: [u32; 3],
) -> Result<SsaModule, LowerError> {
    build_ssa_stage(program, wave, workgroup_size, Stage::Compute)
}

/// As [`build_ssa`], for a given pipeline stage.
pub fn build_ssa_stage(
    program: &[DecodedInst],
    wave: &WaveAnalysis,
    workgroup_size: [u32; 3],
    stage: Stage,
) -> Result<SsaModule, LowerError> {
    build_ssa_with(
        program,
        wave,
        workgroup_size,
        &BuildOptions {
            stage,
            ..Default::default()
        },
    )
}

/// Precomputed per-program lowering plans shared across `build_ssa_once` retry
/// passes and `build_ssa_state_machine` fallback so large shaders do not run
/// `trace_descriptors` / `const_words` / `mode_prefix_end` repeatedly.
struct ProgramPlans {
    image_slots: HashMap<usize, SlotPlan>,
    const_words: HashMap<u32, u32>,
    code_table: Option<(u32, std::sync::Arc<[u32]>)>,
    mode_prefix_end: usize,
}

impl ProgramPlans {
    fn compute(program: &[DecodedInst], opts: &BuildOptions) -> Self {
        Self {
            image_slots: plan_image_slots(program, opts),
            const_words: alu_lower::const_words(program),
            code_table: alu_lower::code_table(program),
            mode_prefix_end: alu_lower::mode_prefix_end(program),
        }
    }
}

/// Lowers control flow [`build_ssa_once`] does not take: nested when the
/// graph allows it ([`structured`]), else as a state machine.
/// `STRATA_STRUCTURED_CFG=0` always takes the state machine.
fn build_ssa_any_flow(
    program: &[DecodedInst],
    wave: &WaveAnalysis,
    workgroup_size: [u32; 3],
    opts: &BuildOptions,
    plans: ProgramPlans,
) -> Result<SsaModule, LowerError> {
    if crate::envx::var_os("STRATA_STRUCTURED_CFG").is_none_or(|v| v != "0")
        && let Some(module) = structured::build(program, wave, workgroup_size, opts, &plans)?
    {
        return Ok(module);
    }
    build_ssa_state_machine(program, wave, workgroup_size, opts, plans)
}

/// Whether a stretch of code an EXEC branch may skip uses lanes that EXEC has
/// off: it turns them back on (`s_or_saveexec -1`), or reads their registers
/// (DPP, `v_permlane`, `v_readlane`). The console takes such a branch as one
/// wave, so those lanes come along. Where [`build_ssa_once`] lets each lane
/// branch for itself they stay behind and a read of them is undefined: the
/// title's hair lost every 8x8 tile it only partly covers (run G271).
fn needs_whole_wave_branches(program: &[DecodedInst]) -> bool {
    use crate::alu::{LaneMod, ValuOp};
    const ALL: Operand = Operand::InlineInt(-1);
    // Registers `v_writelane` fills hold spilled SGPRs; `crate::spill` and
    // the lane they were written for answer for those.
    let spills: BTreeSet<u8> = program
        .iter()
        .filter_map(|di| match &di.inst {
            Inst::Valu {
                op: ValuOp::WritelaneB32,
                dst,
                ..
            } => Some(*dst),
            _ => None,
        })
        .collect();
    let uses_other_lanes = |inst: &Inst| match inst {
        Inst::LaneMod { m, .. } => !matches!(m, LaneMod::Sdwa { .. }),
        Inst::VPermlane16 { .. } | Inst::SOrSaveExecB64 { .. } => true,
        Inst::Valu {
            op: ValuOp::ReadlaneB32,
            src,
            ..
        } => !matches!(src[0], Operand::Vgpr(v) if spills.contains(&v)),
        Inst::SMovB64 { dst: 126, src0 } | Inst::SMovB32 { dst: 126, src0 } => *src0 == ALL,
        _ => false,
    };
    let used: Vec<usize> = program
        .iter()
        .filter(|di| uses_other_lanes(&di.inst))
        .map(|di| di.pc)
        .collect();
    !used.is_empty()
        && program.iter().any(|di| match di.inst {
            Inst::SCBranchExecz { target_dw } | Inst::SCBranchExecnz { target_dw } => {
                let (from, to) = (di.pc.min(target_dw), di.pc.max(target_dw));
                used.iter().any(|pc| (from..to).contains(pc))
            }
            _ => false,
        })
}

/// As [`build_ssa`], with [`BuildOptions`].
pub fn build_ssa_with(
    program: &[DecodedInst],
    wave: &WaveAnalysis,
    workgroup_size: [u32; 3],
    opts: &BuildOptions,
) -> Result<SsaModule, LowerError> {
    if !moves_vgprs_relatively(program) {
        return build_ssa_lowered(program, wave, workgroup_size, opts);
    }
    // A relative move names its VGPR at run time: it must reach every one
    // the program reads, those first read after the move's loop too (the
    // title's 13-tap downsample fills four arrays in a loop and only then
    // reads them), and those no instruction names at all: the shadow tile
    // list writers count 26 lists in `v5..v30` by `v_movreld` and
    // `v_movrels` alone (with only the named VGPRs, lists 4 and up lost
    // their lane's place and tiles were written over one another: square
    // holes in the sun's shadows). So the whole stretch from the lowest base
    // to the highest VGPR named (to the end of its allocation granule of 4),
    // and at least 32 from the highest base. Build again until the reads are
    // all known.
    let bases = relative_vgpr_bases(program);
    let mut opts = opts.clone();
    loop {
        let module = build_ssa_lowered(program, wave, workgroup_size, &opts)?;
        let before = opts.relative_vgprs.len();
        let read = |r: u8| module.read_vgprs[usize::from(r >> 6)] >> (r & 63) & 1 != 0;
        opts.relative_vgprs
            .extend((0..=u8::MAX).filter(|&r| read(r)));
        if let Some((low, high)) = bases {
            let named = (0..=u8::MAX).rev().find(|&r| read(r)).unwrap_or(0) | 3;
            opts.relative_vgprs
                .extend(low..=named.max(high.saturating_add(31)));
        }
        if opts.relative_vgprs.len() == before {
            return Ok(module);
        }
    }
}

/// The lowest and highest VGPR a `v_movrel*` of the program indexes from.
fn relative_vgpr_bases(program: &[DecodedInst]) -> Option<(u8, u8)> {
    use crate::alu::ValuOp as V;
    use crate::ext::{ExtInst, MovRel};
    let mut bases = Vec::new();
    for di in program {
        match di.inst {
            Inst::Valu {
                op: V::Movrels,
                src: [Operand::Vgpr(s), ..],
                ..
            } => bases.push(s),
            Inst::Valu {
                op: V::Movreld,
                dst,
                ..
            } => bases.push(dst),
            Inst::Valu {
                op: V::Movrelsd | V::Movrelsd2,
                dst,
                src: [Operand::Vgpr(s), ..],
                ..
            } => bases.extend([s, dst]),
            Inst::Ext(ExtInst::MovRel { kind, dst, src, .. }) => match kind {
                MovRel::VectorSrc => bases.push(src),
                MovRel::VectorDst => bases.push(dst),
                MovRel::VectorBoth | MovRel::VectorSplit => bases.extend([src, dst]),
                _ => {}
            },
            _ => {}
        }
    }
    Some((*bases.iter().min()?, *bases.iter().max()?))
}

/// Whether the program has `v_movrel*`: VGPRs indexed by M0.
fn moves_vgprs_relatively(program: &[DecodedInst]) -> bool {
    use crate::alu::ValuOp as V;
    use crate::ext::{ExtInst, MovRel};
    program.iter().any(|di| match di.inst {
        Inst::Valu { op, .. } => {
            matches!(op, V::Movrels | V::Movreld | V::Movrelsd | V::Movrelsd2)
        }
        Inst::Ext(ExtInst::MovRel { kind, .. }) => !matches!(
            kind,
            MovRel::ScalarSrc | MovRel::ScalarDst | MovRel::ScalarBoth
        ),
        _ => false,
    })
}

fn build_ssa_lowered(
    program: &[DecodedInst],
    wave: &WaveAnalysis,
    workgroup_size: [u32; 3],
    opts: &BuildOptions,
) -> Result<SsaModule, LowerError> {
    let stage = opts.stage;
    if stage.has_workgroup() && needs_whole_wave_branches(program) {
        let plans = ProgramPlans::compute(program, opts);
        return build_ssa_any_flow(program, wave, workgroup_size, opts, plans);
    }
    let timing = crate::envx::shader_timing_enabled();
    let t0 = std::time::Instant::now();
    let loops = match find_loops(program) {
        Ok(loops) => {
            if timing {
                eprintln!(
                    "[shader-timing]   ssa:find_loops: {:.2}s ({} loops)",
                    t0.elapsed().as_secs_f64(),
                    loops.len()
                );
            }
            loops
        }
        Err(LowerError::UnsupportedBranch { .. }) => {
            if timing {
                eprintln!(
                    "[shader-timing]   ssa:find_loops -> state_machine: {:.2}s",
                    t0.elapsed().as_secs_f64()
                );
            }
            let plans = ProgramPlans::compute(program, opts);
            return build_ssa_any_flow(program, wave, workgroup_size, opts, plans);
        }
        Err(e) => return Err(e),
    };
    let plans = ProgramPlans::compute(program, opts);
    let mut extra: HashMap<usize, BTreeSet<LoopReg>> = HashMap::default();
    for pass in 0..6 {
        let tp = std::time::Instant::now();
        let (mut module, missing) =
            match build_ssa_once(program, wave, workgroup_size, opts, &loops, &extra, &plans) {
                Ok(pair) => {
                    if timing {
                        eprintln!(
                            "[shader-timing]   ssa:once[{pass}]: {:.2}s (missing={})",
                            tp.elapsed().as_secs_f64(),
                            pair.1.len()
                        );
                    }
                    pair
                }
                Err(LowerError::UnsupportedBranch { .. }) => {
                    if timing {
                        eprintln!(
                            "[shader-timing]   ssa:once[{pass}] -> state_machine: {:.2}s",
                            tp.elapsed().as_secs_f64()
                        );
                    }
                    return build_ssa_any_flow(program, wave, workgroup_size, opts, plans);
                }
                Err(e) => return Err(e),
            };
        module.require_full_quads = opts.require_full_quads && stage == Stage::Pixel;
        let has_disallowed_barrier = stage != Stage::TessControl
            && module
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| i.op == SsaOp::WorkgroupBarrier);
        if !stage.has_workgroup() && (module.uses_lds || has_disallowed_barrier) {
            return Err(LowerError::Unsupported {
                pc: 0,
                desc: "LDS / workgroup barriers in a graphics stage",
            });
        }
        let mut grew = false;
        for (pc, regs) in missing {
            let e = extra.entry(pc).or_default();
            let before = e.len();
            e.extend(regs);
            grew |= e.len() != before;
        }
        if !grew {
            return Ok(module);
        }
    }
    Err(LowerError::Unsupported {
        pc: 0,
        desc: "loop-carried registers did not settle",
    })
}

/// Whether nothing that does anything stands between the loop's last branch
/// at `latch` and `target`.
fn ends_at(program: &[DecodedInst], latch: usize, target: usize) -> bool {
    program
        .iter()
        .skip_while(|i| i.pc <= latch)
        .take_while(|i| i.pc < target)
        .all(|i| matches!(i.inst, Inst::SNop | Inst::SWaitcnt | Inst::SHint { .. }))
}

/// Where an image the shader picks from a table at run time is looked up:
/// the table's base (static origin), the first entry's byte offset, and
/// the SGPRs holding the picked descriptor.
#[derive(Debug, Clone)]
struct TablePick {
    base: Origin,
    offset: i32,
    first_sgpr: u8,
}

/// An image instruction's first slot, its table when it picks one from slots
/// of its own, the first SGPR of its T# when it looks the T# up by its words
/// ([`crate::resource::dynamic`]), its image class, and the image another path
/// picked for it (the second use `resource::trace_descriptors` lists at its pc),
/// and how it picks its sampler as it runs.
type SlotPlan = (
    u32,
    Option<TablePick>,
    Option<u8>,
    ImageDim,
    Option<OtherPath>,
    Option<SamplerPick>,
);

/// A sampler the shader picks as it runs.
#[derive(Debug, Clone)]
enum SamplerPick {
    /// From the title's sampler table at this address.
    Table(Origin),
    /// The one in `slot` when word `word` of the S# is `value`, else the use's
    /// own: two paths built it in registers
    /// ([`crate::resource::DescriptorUse::other_sampler`]).
    Arm { word: u8, value: u32, slot: u32 },
}

/// The image the other of two paths picked for a store: where its T# is
/// (`offset` in the table at `base`), and its slot.
#[derive(Debug, Clone)]
struct OtherPath {
    at: TablePick,
    slot: u32,
}

fn plan_image_slots(program: &[DecodedInst], opts: &BuildOptions) -> HashMap<usize, SlotPlan> {
    use crate::resource::{ImageBinding, planned_image_bindings, trace_descriptors};
    let uses = trace_descriptors(program);
    if std::env::var_os("STRATA_TRACE_ORIGINS").is_some() {
        let plan = planned_image_bindings(
            program,
            &uses,
            opts.texture_slot_base,
            opts.storage_slot_base,
        );
        let top = plan
            .iter()
            .flatten()
            .map(|b| match *b {
                ImageBinding::Sampled(s) | ImageBinding::Fetched(s) | ImageBinding::Storage(s) => s,
            })
            .max()
            .unwrap_or(0);
        if top + TABLE_SLOTS >= MAX_IMAGE_SLOTS {
            let mut list = String::new();
            for (u, b) in uses.iter().zip(&plan) {
                if b.is_some() {
                    list.push_str(&format!(
                        "\n    pc {} {:?} {} sampler {:?} words {:x?} {:?} cmp {} contiguous {} -> {:?}",
                        u.pc,
                        u.kind,
                        u.resource,
                        u.sampler.as_ref().map(ToString::to_string),
                        u.sampler_words,
                        u.dim,
                        u.compare,
                        u.contiguous,
                        b
                    ));
                }
            }
            eprintln!("[strata] image slots near the limit:{list}");
        }
    }
    let mut plans: HashMap<usize, SlotPlan> = HashMap::default();
    let bindings = planned_image_bindings(
        program,
        &uses,
        opts.texture_slot_base,
        opts.storage_slot_base,
    );
    for (u, slot) in uses.iter().zip(bindings) {
        let Some(
            ImageBinding::Sampled(slot) | ImageBinding::Fetched(slot) | ImageBinding::Storage(slot),
        ) = slot
        else {
            continue;
        };
        if let Some(plan) = plans.get_mut(&u.pc) {
            if let Origin::Load { base, offset } = &u.resource {
                plan.4 = Some(OtherPath {
                    at: TablePick {
                        base: (**base).clone(),
                        offset: *offset,
                        first_sgpr: u.first_sgpr,
                    },
                    slot,
                });
            }
            continue;
        }
        let shared = u.in_shared_table();
        let table = match (&u.resource, u.from_table() && !shared) {
            (Origin::Table { base, offset }, true) => Some(TablePick {
                base: (**base).clone(),
                offset: *offset,
                first_sgpr: u.first_sgpr,
            }),
            _ => None,
        };
        let by_words = (shared || u.looked_up()).then_some(u.first_sgpr);
        let sampler = match (u.sampler_table(), u.other_sampler()) {
            (Some(base), _) => Some(SamplerPick::Table(base.clone())),
            (None, Some((word, words))) => Some(SamplerPick::Arm {
                word,
                value: words[usize::from(word)],
                slot: u.arm_slot(slot),
            }),
            (None, None) => None,
        };
        plans.insert(u.pc, (slot, table, by_words, u.dim, None, sampler));
    }
    plans
}

/// A mesh program's group input `v5` as the console delivers it: the group
/// id times `stride` (see [`BuildOptions::mesh_group_stride`]).
fn scale_mesh_group(
    m: &mut SsaModule,
    initial: Vec<(u8, ValueId)>,
    stage: Stage,
    stride: u32,
) -> Vec<(u8, ValueId)> {
    if stage != Stage::Mesh || stride <= 1 {
        return initial;
    }
    initial
        .into_iter()
        .map(|(r, v)| {
            if r == 5 {
                let k = m.emit(0, Ty::U32, SsaOp::ConstU32(stride));
                (r, m.emit(0, Ty::U32, SsaOp::MulU32(v, k)))
            } else {
                (r, v)
            }
        })
        .collect()
}

fn build_ssa_once(
    program: &[DecodedInst],
    wave: &WaveAnalysis,
    workgroup_size: [u32; 3],
    opts: &BuildOptions,
    loops: &HashMap<usize, LoopInfo>,
    extra: &HashMap<usize, BTreeSet<LoopReg>>,
    plans: &ProgramPlans,
) -> Result<(SsaModule, HashMap<usize, BTreeSet<LoopReg>>), LowerError> {
    let stage = opts.stage;
    let mut m = SsaModule::new(workgroup_size);
    m.stage = stage;
    m.texture_slots = opts.texture_slot_base;
    m.storage_slots = opts.storage_slot_base;
    // Initial VGPRs: compute v0 = thread id; vertex (GFX10 legacy VS)
    // v0 = vertex id, v3 = instance id; pixel shaders' barycentric VGPRs
    // are not modelled (v_interp reads interpolated inputs instead).
    let initial: Vec<(u8, SsaOp)> = match stage {
        Stage::Compute | Stage::Task => vec![(0, SsaOp::ThreadId(0))],
        Stage::Mesh => vec![(0, SsaOp::LocalThreadIndex), (5, SsaOp::GroupId(0))],
        Stage::Vertex => vec![
            (0, SsaOp::StageInput(StageInput::VertexIndex)),
            (3, SsaOp::StageInput(StageInput::InstanceIndex)),
        ],
        Stage::TessEval => vec![
            (0, SsaOp::StageInput(StageInput::TessCoord(0))),
            (1, SsaOp::StageInput(StageInput::TessCoord(1))),
            (3, SsaOp::StageInput(StageInput::PrimitiveId)),
        ],
        Stage::TessControl => vec![(0, SsaOp::StageInput(StageInput::PrimitiveId))],
        // Legacy GS ring offsets are not modelled: inputs come from memory.
        Stage::Geometry => Vec::new(),
        Stage::Pixel => {
            let mut v = Vec::new();
            if let Some(ps) = opts.ps_input_vgprs {
                if let Some(r) = ps.pos_x {
                    v.push((r, SsaOp::StageInput(StageInput::FragCoord(0))));
                }
                if let Some(r) = ps.pos_y {
                    v.push((r, SsaOp::StageInput(StageInput::FragCoord(1))));
                }
                if let Some(r) = ps.pos_z {
                    v.push((r, SsaOp::StageInput(StageInput::FragCoord(2))));
                }
                if let Some(r) = ps.pos_w {
                    v.push((r, SsaOp::StageInput(StageInput::FragCoord(3))));
                }
                if let Some(r) = ps.front_face {
                    v.push((r, SsaOp::StageInput(StageInput::FrontFacing)));
                }
                if let Some(r) = ps.ancillary {
                    v.push((r, SsaOp::StageInput(StageInput::SampleId)));
                }
                if let Some(r) = ps.pos_fixed_pt {
                    v.push((r, SsaOp::StageInput(StageInput::PosFixedPt)));
                }
            }
            v
        }
    };
    let initial: Vec<(u8, ValueId)> = initial
        .into_iter()
        .map(|(r, op)| (r, m.emit(0, Ty::U32, op)))
        .collect();
    m.stage_config.use_thread_dimensions = opts.use_thread_dimensions;
    m.stage_config.console_wave = opts.console_wave;
    m.stage_config.requests_sample_id = opts.requests_sample_id;
    m.stage_config.sig_registers = opts.sig_registers.clone();
    m.stage_config.bindless_feedback = opts.bindless_feedback;
    let initial = scale_mesh_group(&mut m, initial, stage, opts.mesh_group_stride);
    let vcc_init = m.emit(0, Ty::Bool, SsaOp::ConstBool(false));
    let exec_init = m.emit(0, Ty::Bool, SsaOp::ConstBool(true));
    let scc_init = m.emit(0, Ty::Bool, SsaOp::ConstBool(false));

    let mut b = Builder {
        relative_vgprs: opts.relative_vgprs.clone(),
        m,
        cur_block: 0,
        sgpr: HashMap::default(),
        vgpr: HashMap::default(),
        mask_lanes: HashMap::default(),
        vcc_lane: vcc_init,
        vcc_ballot64: None,
        exec_lane: exec_init,
        exec_is_all_true: true,
        reduce: Default::default(),
        scc: scc_init,
        loops: loops.clone(),
        open_loops: Vec::new(),
        image_slots: plans.image_slots.clone(),
        pending_slot_index: None,
        pending_sampler_pick: None,
        picked_words: HashMap::default(),
        dyn_lookups: HashMap::default(),
        extra_phis: extra.clone(),
        missing: HashMap::default(),
        spill_frame: crate::spill::SpillFrame::default(),
        src_override: Vec::new(),
        read_mods: None,
        src16: false,
        result_mods: None,
        half_attrs: half_attrs(program),
        pc_rel: HashMap::default(),
        const_words: plans.const_words.clone(),
        code_table: plans.code_table.clone(),
        float_mode: crate::alu::hwreg::MODE_DEFAULT,
        mode_prefix_end: plans.mode_prefix_end,
        local_slots: HashMap::default(),
        local_loaded: HashMap::default(),
        local_entry_blk: None,
        one_initial_value: false,
        initial_regs: HashMap::default(),
    };
    for (r, v) in initial {
        b.vgpr.insert(r, v);
    }
    b.seed_system_registers(opts, wave);

    let mut open_regions: Vec<OpenRegion> = Vec::new();

    for di in program {
        // Close any structured forward-branch regions whose target PC we just reached.
        while let Some(top) = open_regions.last() {
            if di.pc >= top.target_dw {
                let region = open_regions.pop().unwrap();
                if b.open_loops
                    .last()
                    .is_some_and(|l| open_regions.len() < l.regions_depth)
                {
                    // A branch from before a loop into its body.
                    return Err(LowerError::UnsupportedBranch {
                        pc: di.pc,
                        target_dw: region.target_dw,
                    });
                }
                let then_end_block = b.cur_block;
                b.m.blocks[then_end_block].term = Terminator::Branch(region.merge_block);
                b.cur_block = region.merge_block;

                // Emit OpPhi in merge_block for any VGPR modified inside the taken branch.
                let mut modified_vgprs: Vec<u8> = b.vgpr.keys().copied().collect();
                modified_vgprs.sort_unstable();
                for vreg in modified_vgprs {
                    let after_val = b.vgpr[&vreg];
                    let before_val = region
                        .pre_vgpr
                        .get(&vreg)
                        .copied()
                        .unwrap_or_else(|| b.m.emit(0, Ty::U32, SsaOp::ConstU32(0)));
                    if after_val != before_val {
                        let phi = b.m.emit(
                            region.merge_block,
                            Ty::U32,
                            SsaOp::Phi {
                                incoming: vec![
                                    (then_end_block, after_val),
                                    (region.header_block, before_val),
                                ],
                            },
                        );
                        b.vgpr.insert(vreg, phi);
                    }
                }
                // SGPRs (one first written in the body reads 0 when the body
                // is skipped, as an unwritten one reads), lane masks (`true`,
                // as `reg_value` reads an unwritten one), EXEC, VCC and SCC:
                // a value made only in the body does not dominate the merge.
                let mut changed: Vec<(LoopReg, ValueId)> = Vec::new();
                let mut modified_sgprs: Vec<u8> = b.sgpr.keys().copied().collect();
                modified_sgprs.sort_unstable();
                for sreg in modified_sgprs {
                    let before = region
                        .pre_sgpr
                        .get(&sreg)
                        .copied()
                        .unwrap_or_else(|| b.m.emit(0, Ty::U32, SsaOp::ConstU32(0)));
                    changed.push((LoopReg::S(sreg), before));
                }
                let mut masks: Vec<u8> = b.mask_lanes.keys().copied().collect();
                masks.sort_unstable();
                for m in masks {
                    let before = region
                        .pre_mask
                        .get(&m)
                        .copied()
                        .unwrap_or_else(|| b.m.emit(0, Ty::Bool, SsaOp::ConstBool(true)));
                    changed.push((LoopReg::Mask(m), before));
                }
                changed.push((LoopReg::Exec, region.pre_exec));
                changed.push((LoopReg::Vcc, region.pre_vcc));
                changed.push((LoopReg::Scc, region.pre_scc));
                let vcc_kept = b.vcc_lane == region.pre_vcc;
                for (r, before_val) in changed {
                    let after_val = b.reg_value(r);
                    if after_val != before_val {
                        let phi = b.m.emit(
                            region.merge_block,
                            Builder::reg_ty(r),
                            SsaOp::Phi {
                                incoming: vec![
                                    (then_end_block, after_val),
                                    (region.header_block, before_val),
                                ],
                            },
                        );
                        b.set_reg(r, phi);
                    }
                }
                if vcc_kept {
                    b.vcc_ballot64 = region.pre_vcc_ballot64;
                }
                b.exec_is_all_true = region.pre_exec_all_true;
            } else {
                break;
            }
        }

        if let Some(&info) = b.loops.get(&di.pc) {
            let test = match info.kind {
                LoopKind::While { test_pc } if test_pc == di.pc => Some(&di.inst),
                _ => None,
            };
            b.start_loop(info, open_regions.len(), test);
            if test.is_some() {
                continue; // the exit test became the header's branch
            }
        }

        // Handle structured branches / loops first, then delegate non-branch instructions.
        match &di.inst {
            Inst::SCBranchExecz { target_dw }
            | Inst::SCBranchExecnz { target_dw }
            | Inst::SCBranchScc { target_dw, .. }
            | Inst::SCBranchVccz { target_dw }
            | Inst::SCBranchVccnz { target_dw } => {
                if *target_dw <= di.pc {
                    b.close_loop(di.pc, &di.inst, open_regions.len())?;
                    continue;
                }
                // Mid-body loop break: forward conditional branch targeting past the innermost
                // open loop's latch exits directly to `open.merge_block`.
                if let Some(open) = b.open_loops.last() {
                    if *target_dw > open.info.latch_pc {
                        // Further on than the loop's end it goes over what
                        // stands there, which the other ways out run.
                        if !ends_at(program, open.info.latch_pc, *target_dw) {
                            return Err(LowerError::UnsupportedBranch {
                                pc: di.pc,
                                target_dw: *target_dw,
                            });
                        }
                        let loop_merge = open.merge_block;
                        let header_pc = open.info.header_pc;
                        let phi_regs: BTreeSet<LoopReg> =
                            open.phis.iter().map(|(r, _)| *r).collect();
                        let stay_cond = b.fallthrough_cond(&di.inst).expect("conditional branch");
                        let blk = b.cur_block;
                        let mut break_regs = HashMap::default();
                        let known = b.known_regs();
                        for r in &known {
                            let val = b.reg_value(*r);
                            break_regs.insert(*r, val);
                        }
                        let lacking: BTreeSet<LoopReg> =
                            known.difference(&phi_regs).copied().collect();
                        if !lacking.is_empty() {
                            b.missing.entry(header_pc).or_default().extend(lacking);
                        }
                        b.open_loops
                            .last_mut()
                            .unwrap()
                            .break_edges
                            .push((blk, break_regs));
                        let cont_block = b.m.new_block();
                        b.m.blocks[blk].term = Terminator::BranchCond {
                            cond: stay_cond,
                            true_block: cont_block,
                            false_block: loop_merge,
                            merge_block: cont_block,
                        };
                        b.cur_block = cont_block;
                        continue;
                    }
                }
                // Condition for ENTERING the fallthrough body (not skipping to target_dw):
                let enter_cond = b.fallthrough_cond(&di.inst).expect("conditional branch");
                let blk = b.cur_block;

                let body_block = b.m.new_block();
                let merge_block = b.m.new_block();
                b.m.blocks[blk].term = Terminator::BranchCond {
                    cond: enter_cond,
                    true_block: body_block,
                    false_block: merge_block,
                    merge_block,
                };
                open_regions.push(OpenRegion {
                    target_dw: *target_dw,
                    header_block: blk,
                    merge_block,
                    pre_vgpr: b.vgpr.clone(),
                    pre_sgpr: b.sgpr.clone(),
                    pre_mask: b.mask_lanes.clone(),
                    pre_exec: b.exec_lane,
                    pre_vcc: b.vcc_lane,
                    pre_vcc_ballot64: b.vcc_ballot64,
                    pre_scc: b.scc,
                    pre_exec_all_true: b.exec_is_all_true,
                });
                b.cur_block = body_block;
                // Inside a structured `SCBranchExecz` body, only active lanes reach this block.
                if matches!(di.inst, Inst::SCBranchExecz { .. }) {
                    b.exec_is_all_true = true;
                }
                continue;
            }
            Inst::SBranch { target_dw } => {
                if *target_dw <= di.pc {
                    b.close_loop(di.pc, &di.inst, open_regions.len())?;
                    continue;
                }
                if *target_dw > di.pc + di.len_dw {
                    // Forward jump skipping instructions (e.g. if/else or cold block):
                    // fall back to the state-machine CFG so the skipped block never runs.
                    return Err(LowerError::UnsupportedBranch {
                        pc: di.pc,
                        target_dw: *target_dw,
                    });
                }
                let blk = b.cur_block;
                let next_blk = b.m.new_block();
                b.m.blocks[blk].term = Terminator::Branch(next_blk);
                b.cur_block = next_blk;
                continue;
            }
            // An end inside a branched-over stretch or a loop: nothing here
            // leaves the program, so the path ran on into what the branch
            // goes to. The title's sky table pass ends both its tails so, and
            // the second wrote the moon's sky over the sun's: a day-bright
            // sky at night.
            Inst::SEndpgm if !open_regions.is_empty() || !b.open_loops.is_empty() => {
                return Err(LowerError::UnsupportedBranch {
                    pc: di.pc,
                    target_dw: di.pc,
                });
            }
            _ => {
                b.lower_non_branch_inst(di, wave, opts)?;
            }
        }
    }

    // Close any remaining open regions at program end.
    while let Some(region) = open_regions.pop() {
        let then_end_block = b.cur_block;
        b.m.blocks[then_end_block].term = Terminator::Branch(region.merge_block);
        b.cur_block = region.merge_block;
    }
    if let Some(open) = b.open_loops.last() {
        return Err(LowerError::UnsupportedBranch {
            pc: open.info.latch_pc,
            target_dw: open.info.header_pc,
        });
    }

    b.m.spill_dwords = b.spill_frame.total_dwords();
    b.m.spill_backing = b.spill_frame.choose_backing();
    b.m.ray_query_loops = crate::rayquery::find_ray_loops(program)
        .iter()
        .filter(|l| l.liftable)
        .count();
    Ok((b.m, b.missing))
}

impl Builder {
    fn new_for_stage(
        workgroup_size: [u32; 3],
        opts: &BuildOptions,
        loops: HashMap<usize, LoopInfo>,
        extra_phis: HashMap<usize, BTreeSet<LoopReg>>,
        image_slots: HashMap<usize, SlotPlan>,
    ) -> Self {
        let stage = opts.stage;
        let mut m = SsaModule::new(workgroup_size);
        m.stage = stage;
        m.texture_slots = opts.texture_slot_base;
        m.storage_slots = opts.storage_slot_base;
        m.stage_config.use_thread_dimensions = opts.use_thread_dimensions;
        m.stage_config.console_wave = opts.console_wave;
        m.stage_config.requests_sample_id = opts.requests_sample_id;
        m.stage_config.sig_registers = opts.sig_registers.clone();
        m.stage_config.bindless_feedback = opts.bindless_feedback;
        let initial: Vec<(u8, SsaOp)> = match stage {
            Stage::Compute | Stage::Task => vec![(0, SsaOp::ThreadId(0))],
            Stage::Mesh => vec![(0, SsaOp::LocalThreadIndex), (5, SsaOp::GroupId(0))],
            Stage::Vertex => vec![
                (0, SsaOp::StageInput(StageInput::VertexIndex)),
                (3, SsaOp::StageInput(StageInput::InstanceIndex)),
            ],
            Stage::TessEval => vec![
                (0, SsaOp::StageInput(StageInput::TessCoord(0))),
                (1, SsaOp::StageInput(StageInput::TessCoord(1))),
                (3, SsaOp::StageInput(StageInput::PrimitiveId)),
            ],
            Stage::TessControl => vec![(0, SsaOp::StageInput(StageInput::PrimitiveId))],
            // Legacy GS ring offsets are not modelled: inputs come from memory.
            Stage::Geometry => Vec::new(),
            Stage::Pixel => {
                let mut v = Vec::new();
                if let Some(ps) = opts.ps_input_vgprs {
                    if let Some(r) = ps.pos_x {
                        v.push((r, SsaOp::StageInput(StageInput::FragCoord(0))));
                    }
                    if let Some(r) = ps.pos_y {
                        v.push((r, SsaOp::StageInput(StageInput::FragCoord(1))));
                    }
                    if let Some(r) = ps.pos_z {
                        v.push((r, SsaOp::StageInput(StageInput::FragCoord(2))));
                    }
                    if let Some(r) = ps.pos_w {
                        v.push((r, SsaOp::StageInput(StageInput::FragCoord(3))));
                    }
                    if let Some(r) = ps.front_face {
                        v.push((r, SsaOp::StageInput(StageInput::FrontFacing)));
                    }
                    if let Some(r) = ps.ancillary {
                        v.push((r, SsaOp::StageInput(StageInput::SampleId)));
                    }
                    if let Some(r) = ps.pos_fixed_pt {
                        v.push((r, SsaOp::StageInput(StageInput::PosFixedPt)));
                    }
                }
                v
            }
        };
        let initial: Vec<(u8, ValueId)> = initial
            .into_iter()
            .map(|(r, op)| (r, m.emit(0, Ty::U32, op)))
            .collect();
        let initial = scale_mesh_group(&mut m, initial, stage, opts.mesh_group_stride);
        let vcc_init = m.emit(0, Ty::Bool, SsaOp::ConstBool(false));
        let exec_init = m.emit(0, Ty::Bool, SsaOp::ConstBool(true));
        let scc_init = m.emit(0, Ty::Bool, SsaOp::ConstBool(false));
        let mut b = Builder {
            relative_vgprs: opts.relative_vgprs.clone(),
            m,
            cur_block: 0,
            sgpr: HashMap::default(),
            vgpr: HashMap::default(),
            mask_lanes: HashMap::default(),
            vcc_lane: vcc_init,
            vcc_ballot64: None,
            exec_lane: exec_init,
            exec_is_all_true: true,
            reduce: Default::default(),
            scc: scc_init,
            loops,
            open_loops: Vec::new(),
            extra_phis,
            image_slots,
            pending_slot_index: None,
            pending_sampler_pick: None,
            picked_words: HashMap::default(),
            dyn_lookups: HashMap::default(),
            missing: HashMap::default(),
            spill_frame: crate::spill::SpillFrame::default(),
            src_override: Vec::new(),
            read_mods: None,
            src16: false,
            result_mods: None,
            half_attrs: 0,
            pc_rel: HashMap::default(),
            const_words: HashMap::default(),
            code_table: None,
            float_mode: crate::alu::hwreg::MODE_DEFAULT,
            mode_prefix_end: 0,
            local_slots: HashMap::default(),
            local_loaded: HashMap::default(),
            local_entry_blk: None,
            one_initial_value: false,
            initial_regs: HashMap::default(),
        };
        for (r, v) in initial {
            b.vgpr.insert(r, v);
        }
        b
    }

    /// Lowers one instruction; a non-sequential-address image instruction
    /// sees its address registers as consecutive for the length of the
    /// instruction, at registers clear of its data ([`with_address_at`]).
    /// Put behind the first address register instead, they replaced the data
    /// of a store with `vdata` there: the title's colour tables (`v[2:5]` to
    /// `v0, v1, v6`) held their own coordinates, a black picture (run G257).
    fn lower_non_branch_inst(
        &mut self,
        di: &DecodedInst,
        wave: &WaveAnalysis,
        opts: &BuildOptions,
    ) -> Result<(), LowerError> {
        let Some(regs) = opts.nsa_addresses.get(&di.pc) else {
            if self.m.stage != Stage::Pixel {
                return self.lower_one_inst(di, wave, opts);
            }
            if let Some((op, seed, dst)) = self.reduce.answer(&di.inst, self.cur_block) {
                let v = self.alu(Ty::U32, crate::alu::AluOp::WaveReduce(op), &[seed]);
                self.write_sgpr(dst, v);
                return Ok(());
            }
            let block = self.cur_block;
            // (Set aside: a lane-modified instruction lowers the one inside
            // it through here as well.)
            let mut reduce = std::mem::take(&mut self.reduce);
            self.lower_one_inst(di, wave, opts)?;
            let vgpr = &self.vgpr;
            reduce.follow(&di.inst, block, |r| vgpr.get(&r).copied());
            self.reduce = reduce;
            return Ok(());
        };
        let Some((moved, first)) = with_address_at(di) else {
            return Err(LowerError::Unsupported {
                pc: di.pc,
                desc: "a non-sequential address of this instruction",
            });
        };
        let values: Vec<ValueId> = regs.iter().map(|&r| self.read_vgpr(r)).collect();
        let saved: Vec<(u8, Option<ValueId>)> = values
            .into_iter()
            .zip(first..)
            .map(|(value, slot)| (slot, self.vgpr.insert(slot, value)))
            .collect();
        let result = self.lower_one_inst(&moved, wave, opts);
        for (slot, old) in saved {
            match old {
                Some(v) => self.vgpr.insert(slot, v),
                None => self.vgpr.remove(&slot),
            };
        }
        result
    }

    /// The 2D array layer of a cube array's `face + 8 * cube`: six a cube.
    fn cube_array_layer(&mut self, z: ValueId) -> ValueId {
        let blk = self.cur_block;
        let eighth = self.konst_f(0.125);
        let two = self.konst_f(2.0);
        let z = self.m.emit(blk, Ty::F32, SsaOp::RoundEvenF32(z));
        let cube = self.m.emit(blk, Ty::F32, SsaOp::MulF32(z, eighth));
        let cube = self.m.emit(blk, Ty::F32, SsaOp::FloorF32(cube));
        let skipped = self.m.emit(blk, Ty::F32, SsaOp::MulF32(cube, two));
        self.m.emit(blk, Ty::F32, SsaOp::SubF32(z, skipped))
    }

    fn lower_one_inst(
        &mut self,
        di: &DecodedInst,
        wave: &WaveAnalysis,
        opts: &BuildOptions,
    ) -> Result<(), LowerError> {
        let b = self;
        let blk = b.cur_block;
        b.track_pc_rel(&di.inst);
        if alu_lower::needs_ext(b, &di.inst) {
            return b.lower_ext(di, wave, opts);
        }
        match &di.inst {
            // Hull shaders write their tess-factor block through one
            // descriptor at fixed offsets: those dwords are the patch levels.
            Inst::BufferStore {
                vdata,
                count,
                srsrc,
                soffset: Operand::InlineInt(0),
                offset,
                offen: false,
                idxen: false,
                typed_format: None | Some(VSHARP_FORMAT),
                ..
            } if b.m.stage == Stage::TessControl
                && opts.tess_factor_srsrc == Some(*srsrc)
                && offset.is_multiple_of(4) =>
            {
                for k in 0..*count {
                    let index = u32::from(*offset / 4) + u32::from(k);
                    let Ok(index) = u8::try_from(index) else {
                        return Err(LowerError::Unsupported {
                            pc: di.pc,
                            desc: "a tess factor past the factor block",
                        });
                    };
                    let v = b.read_vgpr(vdata.wrapping_add(k));
                    let zero = b.konst(0);
                    let blk = b.cur_block;
                    b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::Export {
                            target: ExportTarget::TessFactor(index),
                            values: [v, zero, zero, zero],
                        },
                    );
                }
            }
            Inst::Salu { .. }
            | Inst::SSaveExec { .. }
            | Inst::SMask2 { .. }
            | Inst::SBitCmp { .. }
            | Inst::SCmp64 { .. }
            | Inst::SGetPc { .. }
            | Inst::SSetPc { .. }
            | Inst::SGetReg { .. }
            | Inst::SSetReg { .. }
            | Inst::SSetMode { .. }
            | Inst::SMemTime { .. }
            | Inst::SHint { .. }
            | Inst::Valu { .. }
            | Inst::VCmpx { .. }
            | Inst::LaneMod { .. }
            | Inst::Vop3Mod { .. }
            | Inst::DsLoad { .. }
            | Inst::DsStore { .. }
            | Inst::DsLoad2 { .. }
            | Inst::DsStore2 { .. }
            | Inst::DsAtomic { .. }
            | Inst::DsExchange2 { .. }
            | Inst::GlobalLoadSub { .. }
            | Inst::GlobalStoreSub { .. }
            | Inst::ConstData { .. }
            | Inst::Ext(_)
            | Inst::Unlowered { .. } => return b.lower_ext(di, wave, opts),
            Inst::SNop | Inst::SWaitcnt => {}
            Inst::SEndpgm => {
                if b.m.stage == Stage::Task {
                    let [x, y, z] = [0, 1, 2].map(|r| b.read_vgpr(r));
                    let blk = b.cur_block;
                    b.m.emit(blk, Ty::U32, SsaOp::TaskCounts { x, y, z });
                } else if b.m.stage == Stage::Pixel && !b.exec_is_all_true {
                    let cond = b.exec_lane;
                    let blk = b.cur_block;
                    b.m.emit(blk, Ty::U32, SsaOp::DemoteIfNot(cond));
                }
            }
            Inst::SBarrier => {
                b.m.emit(blk, Ty::U32, SsaOp::WorkgroupBarrier);
            }
            Inst::SMovB32 { dst, src0 } => {
                let v = b.read_op_u32(*src0);
                b.write_logic_b32(*dst, MaskOp::And, *src0, None, v);
            }
            Inst::SMovkI32 { dst, simm16 } => {
                let v =
                    b.m.emit(blk, Ty::U32, SsaOp::ConstU32(*simm16 as i32 as u32));
                b.write_scalar(*dst, v);
            }
            Inst::SAddkI32 { dst, simm16 } => {
                let a = b.read_sgpr(*dst);
                let imm =
                    b.m.emit(blk, Ty::U32, SsaOp::ConstU32(*simm16 as i32 as u32));
                let r = b.m.emit(blk, Ty::U32, SsaOp::AddU32(a, imm));
                let xa = b.m.emit(blk, Ty::U32, SsaOp::XorU32(a, r));
                let xi = b.m.emit(blk, Ty::U32, SsaOp::XorU32(imm, r));
                let ov = b.m.emit(blk, Ty::U32, SsaOp::AndU32(xa, xi));
                let sh = b.m.emit(blk, Ty::U32, SsaOp::ConstU32(31));
                let sign = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(ov, sh));
                let zero = b.m.emit(blk, Ty::U32, SsaOp::ConstU32(0));
                b.scc = b.m.emit(
                    blk,
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: CmpOp::Ne,
                        ty: CmpType::U32,
                        a: sign,
                        b: zero,
                    },
                );
                b.write_scalar(*dst, r);
            }
            Inst::SMulkI32 { dst, simm16 } => {
                let a = b.read_sgpr(*dst);
                let imm =
                    b.m.emit(blk, Ty::U32, SsaOp::ConstU32(*simm16 as i32 as u32));
                let r = b.m.emit(blk, Ty::U32, SsaOp::MulU32(a, imm));
                b.write_scalar(*dst, r);
            }
            Inst::SAddU32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::AddU32(x, y));
                // The carry, which `s_addc_u32` adds to an address's high half.
                b.scc = b.cmp_u32(CmpOp::Lt, r, x);
                b.write_scalar(*dst, r);
            }
            Inst::SSubU32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::SubU32(x, y));
                b.scc = b.cmp_u32(CmpOp::Lt, x, y); // the borrow
                b.write_scalar(*dst, r);
            }
            Inst::SMulI32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::MulU32(x, y));
                b.write_scalar(*dst, r);
            }
            Inst::SAndB32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::AndU32(x, y));
                let lane = b.write_logic_b32(*dst, MaskOp::And, *src0, Some(*src1), r);
                b.set_scc_logic(r, lane);
            }
            Inst::SOrB32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::OrU32(x, y));
                let lane = b.write_logic_b32(*dst, MaskOp::Or, *src0, Some(*src1), r);
                b.set_scc_logic(r, lane);
            }
            Inst::SXorB32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::XorU32(x, y));
                let lane = b.write_logic_b32(*dst, MaskOp::Xor, *src0, Some(*src1), r);
                b.set_scc_logic(r, lane);
            }
            Inst::SLshlB32 { dst, src0, shift } => {
                let x = b.read_op_u32(*src0);
                let s = b.read_op_u32(*shift);
                let r = b.m.emit(blk, Ty::U32, SsaOp::ShlU32(x, s));
                b.set_scc_nonzero(r);
                b.write_scalar(*dst, r);
            }
            Inst::SLshrB32 { dst, src0, shift } => {
                let x = b.read_op_u32(*src0);
                let s = b.read_op_u32(*shift);
                let r = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(x, s));
                b.set_scc_nonzero(r);
                b.write_scalar(*dst, r);
            }
            Inst::SCmp { op, ty, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                b.scc = b.m.emit(
                    blk,
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: *op,
                        ty: *ty,
                        a: x,
                        b: y,
                    },
                );
            }

            // --- 64-bit Wave Mask & EXEC Operations ---
            Inst::SMovB64 { dst, src0 } => {
                // A wave32 mask is one register: the pair's other half is a
                // number of its own.
                let high = (b.m.stage_config.console_wave == 32)
                    .then(|| match *src0 {
                        Operand::Sgpr(s) => Some(Operand::Sgpr(s.wrapping_add(1))),
                        Operand::VccLo => Some(Operand::VccHi),
                        _ => None,
                    })
                    .flatten()
                    .map(|op| b.read_op_u32_raw(op));
                let m_val = b.read_mask_lane(*src0);
                b.write_mask_lane(*dst, m_val);
                if let Some(high) = high
                    && *dst != 126
                {
                    b.write_scalar(dst.wrapping_add(1), high);
                }
            }
            Inst::SNotB64 { dst, src0 } => {
                let m_val = b.read_mask_lane(*src0);
                let inv = b.m.emit(blk, Ty::Bool, SsaOp::LogicalNot(m_val));
                b.write_mask_lane(*dst, inv);
                b.scc = b.m.emit(blk, Ty::Bool, SsaOp::WaveAny(inv));
            }
            // Each sets SCC to whether any lane is left in its result. A pixel
            // program that discards branches on it to its colour export.
            Inst::SAndB64 { dst, src0, src1 } => {
                let m0 = b.read_mask_lane(*src0);
                let m1 = b.read_mask_lane(*src1);
                let r = b.m.emit(blk, Ty::Bool, SsaOp::LogicalAnd(m0, m1));
                b.write_mask_lane(*dst, r);
                b.scc = b.m.emit(blk, Ty::Bool, SsaOp::WaveAny(r));
            }
            Inst::SOrB64 { dst, src0, src1 } => {
                let m0 = b.read_mask_lane(*src0);
                let m1 = b.read_mask_lane(*src1);
                let r = b.m.emit(blk, Ty::Bool, SsaOp::LogicalOr(m0, m1));
                b.write_mask_lane(*dst, r);
                b.scc = b.m.emit(blk, Ty::Bool, SsaOp::WaveAny(r));
                if *dst == 126 {
                    // Restoring EXEC from saved mask
                    b.exec_is_all_true = false;
                }
            }
            Inst::SXorB64 { dst, src0, src1 } => {
                let m0 = b.read_mask_lane(*src0);
                let m1 = b.read_mask_lane(*src1);
                let r = b.m.emit(blk, Ty::Bool, SsaOp::LogicalXor(m0, m1));
                b.write_mask_lane(*dst, r);
                b.scc = b.m.emit(blk, Ty::Bool, SsaOp::WaveAny(r));
            }
            Inst::SAndN2B64 { dst, src0, src1 } => {
                let m0 = b.read_mask_lane(*src0);
                let m1 = b.read_mask_lane(*src1);
                let n1 = b.m.emit(blk, Ty::Bool, SsaOp::LogicalNot(m1));
                let r = b.m.emit(blk, Ty::Bool, SsaOp::LogicalAnd(m0, n1));
                b.write_mask_lane(*dst, r);
                b.scc = b.m.emit(blk, Ty::Bool, SsaOp::WaveAny(r));
            }
            Inst::SOrN2B64 { dst, src0, src1 } => {
                let m0 = b.read_mask_lane(*src0);
                let m1 = b.read_mask_lane(*src1);
                let n1 = b.m.emit(blk, Ty::Bool, SsaOp::LogicalNot(m1));
                let r = b.m.emit(blk, Ty::Bool, SsaOp::LogicalOr(m0, n1));
                b.write_mask_lane(*dst, r);
                b.scc = b.m.emit(blk, Ty::Bool, SsaOp::WaveAny(r));
            }
            Inst::SAndSaveExecB64 { dst, src0 } => {
                // The source first: it may be `dst` too (`s_and_saveexec_b64
                // s0, s0`), which then holds the old EXEC.
                let mask = b.read_mask_lane(*src0);
                let old_exec = b.exec_lane;
                b.write_mask_lane(*dst, old_exec);
                let new_exec = b.m.emit(blk, Ty::Bool, SsaOp::LogicalAnd(old_exec, mask));
                b.exec_lane = new_exec;
                b.exec_is_all_true = false;
                b.scc = b.m.emit(blk, Ty::Bool, SsaOp::WaveAny(new_exec));
            }
            Inst::SOrSaveExecB64 { dst, src0 } => {
                // The source first: it may be `dst` too (`s_and_saveexec_b64
                // s0, s0`), which then holds the old EXEC.
                let mask = b.read_mask_lane(*src0);
                let old_exec = b.exec_lane;
                b.write_mask_lane(*dst, old_exec);
                let new_exec = b.m.emit(blk, Ty::Bool, SsaOp::LogicalOr(old_exec, mask));
                b.exec_lane = new_exec;
                b.exec_is_all_true = false;
                b.scc = b.m.emit(blk, Ty::Bool, SsaOp::WaveAny(new_exec));
            }

            // Branches are handled by the enclosing CFG builder (`build_ssa_once` or
            // `build_ssa_state_machine`).
            Inst::SCBranchExecz { .. }
            | Inst::SCBranchExecnz { .. }
            | Inst::SCBranchScc { .. }
            | Inst::SCBranchVccz { .. }
            | Inst::SCBranchVccnz { .. }
            | Inst::SBranch { .. } => {}

            // --- Vector ALU ---
            Inst::VMovB32 { dst, src0 } => {
                let v = b.read_op_u32(*src0);
                b.write_vgpr(*dst, v);
            }
            Inst::VReadFirstLaneB32 { dst, src } => {
                let v = b.read_vgpr(*src);
                let r = if b.exec_is_all_true {
                    b.m.emit(blk, Ty::U32, SsaOp::WaveReadFirstLane(v))
                } else {
                    // Strata keeps all host lanes active and tracks EXEC as a
                    // predicate, so OpGroupNonUniformBroadcastFirst would read
                    // lane 0 even when lane 0 is masked off. Pick the lowest
                    // lane with `exec_lane` set and shuffle from it.
                    let mask = b.m.emit(blk, Ty::U64, SsaOp::WaveBallot64(b.exec_lane));
                    let lo = b.m.emit(blk, Ty::U32, SsaOp::UnpackLoU64(mask));
                    let hi = b.m.emit(blk, Ty::U32, SsaOp::UnpackHiU64(mask));
                    let fl = b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::Alu {
                            op: crate::alu::AluOp::FindLsb,
                            args: vec![lo],
                        },
                    );
                    let fh = b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::Alu {
                            op: crate::alu::AluOp::FindLsb,
                            args: vec![hi],
                        },
                    );
                    let k32 = b.konst(32);
                    let k0 = b.konst(0);
                    let blk = b.cur_block;
                    let fh32 = b.m.emit(blk, Ty::U32, SsaOp::AddU32(fh, k32));
                    let lo_nz = b.m.emit(
                        blk,
                        Ty::Bool,
                        SsaOp::Cmp {
                            op: CmpOp::Ne,
                            ty: CmpType::U32,
                            a: lo,
                            b: k0,
                        },
                    );
                    let hi_nz = b.m.emit(
                        blk,
                        Ty::Bool,
                        SsaOp::Cmp {
                            op: CmpOp::Ne,
                            ty: CmpType::U32,
                            a: hi,
                            b: k0,
                        },
                    );
                    let hi_or_0 = b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::SelectU32 {
                            cond: hi_nz,
                            t: fh32,
                            f: k0,
                        },
                    );
                    let lane = b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::SelectU32 {
                            cond: lo_nz,
                            t: fl,
                            f: hi_or_0,
                        },
                    );
                    b.m.emit(blk, Ty::U32, SsaOp::WaveShuffle { val: v, lane })
                };
                b.write_scalar(*dst, r);
            }
            Inst::VQuadBroadcast { dst, src, lane } => {
                let v = b.read_vgpr(*src);
                let op = |val| SsaOp::QuadBroadcast { val, lane: *lane };
                let r = b.m.emit(blk, Ty::U32, op(v));
                let r = b.zero_from_inactive(op, r);
                b.write_vgpr(*dst, r);
            }
            Inst::VQuadSwap {
                dst,
                src,
                direction,
            } => {
                let v = b.read_vgpr(*src);
                let op = |val| SsaOp::QuadSwap {
                    val,
                    direction: *direction,
                };
                let r = b.m.emit(blk, Ty::U32, op(v));
                let r = b.zero_from_inactive(op, r);
                b.write_vgpr(*dst, r);
            }
            Inst::VLogF32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fa = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(a));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::Log2F32(fa));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VExpF32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fa = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(a));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::Exp2F32(fa));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VRcpF32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fa = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(a));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::RcpF32(fa));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VRsqF32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fa = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(a));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::RsqF32(fa));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VSqrtF32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fa = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(a));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::SqrtF32(fa));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VFloorF32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fa = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(a));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::FloorF32(fa));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VFractF32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fa = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(a));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::FractF32(fa));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VCvtF32U32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fr = b.m.emit(blk, Ty::F32, SsaOp::CvtF32U32(a));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VCvtU32F32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fa = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(a));
                let r = b.m.emit(blk, Ty::U32, SsaOp::CvtU32F32(fa));
                b.write_vgpr(*dst, r);
            }
            Inst::VCvtF32I32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fr = b.m.emit(blk, Ty::F32, SsaOp::CvtF32I32(a));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VCvtI32F32 { dst, src0 } => {
                let a = b.read_op_u32(*src0);
                let fa = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(a));
                let r = b.m.emit(blk, Ty::U32, SsaOp::CvtI32F32(fa));
                b.write_vgpr(*dst, r);
            }
            Inst::VAddU32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::AddU32(x, y));
                b.write_vgpr(*dst, r);
            }
            Inst::VSubU32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::SubU32(x, y));
                b.write_vgpr(*dst, r);
            }
            Inst::VAndB32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::AndU32(x, y));
                b.write_vgpr(*dst, r);
            }
            Inst::VOrB32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::OrU32(x, y));
                b.write_vgpr(*dst, r);
            }
            Inst::VXorB32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let r = b.m.emit(blk, Ty::U32, SsaOp::XorU32(x, y));
                b.write_vgpr(*dst, r);
            }
            Inst::VLshlRevB32 { dst, shift, src } => {
                let s = b.read_op_u32(*shift);
                let v = b.read_op_u32(*src);
                let r = b.m.emit(blk, Ty::U32, SsaOp::ShlU32(v, s));
                b.write_vgpr(*dst, r);
            }
            Inst::VLshrRevB32 { dst, shift, src } => {
                let s = b.read_op_u32(*shift);
                let v = b.read_op_u32(*src);
                let r = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(v, s));
                b.write_vgpr(*dst, r);
            }
            Inst::VAshrRevI32 { dst, shift, src } => {
                let s = b.read_op_u32(*shift);
                let v = b.read_op_u32(*src);
                let r = b.m.emit(blk, Ty::U32, SsaOp::AshrI32(v, s));
                b.write_vgpr(*dst, r);
            }
            Inst::VLshlAddU32 {
                dst,
                src0,
                shift,
                src2,
            } => {
                let v0 = b.read_op_u32(*src0);
                let sh = b.read_op_u32(*shift);
                let v2 = b.read_op_u32(*src2);
                let shifted = b.m.emit(blk, Ty::U32, SsaOp::ShlU32(v0, sh));
                let r = b.m.emit(blk, Ty::U32, SsaOp::AddU32(shifted, v2));
                b.write_vgpr(*dst, r);
            }
            Inst::VBfeU32 {
                dst,
                src0,
                offset,
                width,
            } => {
                let v0 = b.read_op_u32(*src0);
                let off_raw = b.read_op_u32(*offset);
                let w_raw = b.read_op_u32(*width);
                let k31 = b.konst(31);
                let k32 = b.konst(32);
                let off = b.m.emit(blk, Ty::U32, SsaOp::AndU32(off_raw, k31));
                let w_masked = b.m.emit(blk, Ty::U32, SsaOp::AndU32(w_raw, k31));
                let max_w = b.m.emit(blk, Ty::U32, SsaOp::SubU32(k32, off));
                let w = b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::Alu {
                        op: crate::alu::AluOp::UMin,
                        args: vec![w_masked, max_w],
                    },
                );
                let r = b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::BfeU32 {
                        src: v0,
                        offset: off,
                        width: w,
                    },
                );
                b.write_vgpr(*dst, r);
            }
            Inst::VAddF32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let fx = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(x));
                let fy = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(y));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::AddF32(fx, fy));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VSubF32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let fx = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(x));
                let fy = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(y));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::SubF32(fx, fy));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VMulF32 {
                dst,
                src0,
                src1,
                legacy,
            } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let fx = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(x));
                let fy = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(y));
                let fr = if *legacy {
                    b.m.emit(blk, Ty::F32, SsaOp::MulLegacyF32(fx, fy))
                } else {
                    b.m.emit(blk, Ty::F32, SsaOp::MulF32(fx, fy))
                };
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VMinF32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let fx = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(x));
                let fy = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(y));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::MinF32(fx, fy));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VMaxF32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let fx = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(x));
                let fy = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(y));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::MaxF32(fx, fy));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VFmacF32 { dst, src0, src1 } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let c = b.read_vgpr(*dst);
                let fx = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(x));
                let fy = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(y));
                let fc = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(c));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::FmaF32(fx, fy, fc));
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VFmaF32 {
                dst,
                src0,
                src1,
                src2,
                mods,
            } => {
                // The decoder leaves the VOP3 modifiers to this op: dropped
                // here, `scale * q - extent` read as `scale * q + extent` and
                // the title's meshlet culls threw every meshlet out of view.
                let [fx, fy, fz] = [src0, src1, src2].map(|s| b.read_op_u32(*s));
                let fx = b.in_mods(fx, *mods, 0);
                let fx = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(fx));
                let fy = b.in_mods(fy, *mods, 1);
                let fy = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(fy));
                let fz = b.in_mods(fz, *mods, 2);
                let fz = b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(fz));
                let fr = b.m.emit(blk, Ty::F32, SsaOp::FmaF32(fx, fy, fz));
                let fr = b.out_mods(fr, *mods);
                let r = b.m.emit(blk, Ty::U32, SsaOp::BitcastF32ToU32(fr));
                b.write_vgpr(*dst, r);
            }
            Inst::VCmp {
                op,
                ty,
                dst,
                src0,
                src1,
            } => {
                let x = b.read_op_u32(*src0);
                let y = b.read_op_u32(*src1);
                let (lhs, rhs) = if *ty == CmpType::F32 {
                    (
                        b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(x)),
                        b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(y)),
                    )
                } else {
                    (x, y)
                };
                let cmp = b.m.emit(
                    blk,
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: *op,
                        ty: *ty,
                        a: lhs,
                        b: rhs,
                    },
                );
                let cmp = b.active_lanes(cmp);
                let dst_reg = dst.unwrap_or(106);
                b.write_mask_lane(dst_reg, cmp);
            }
            Inst::VCndMaskB32 {
                dst,
                src0,
                src1,
                mask_src,
            } => {
                let f_val = b.read_op_u32(*src0);
                let t_val = b.read_op_u32(*src1);
                let cond = mask_src
                    .map(|m_op| b.read_mask_lane(m_op))
                    .unwrap_or(b.vcc_lane);
                let r = b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::SelectU32 {
                        cond,
                        t: t_val,
                        f: f_val,
                    },
                );
                b.write_vgpr(*dst, r);
            }

            // --- LDS Shared Memory (DS) ---
            Inst::DsWriteB32 { addr, data, offset } => {
                let base = b.read_vgpr(*addr);
                let ea = if *offset == 0 {
                    base
                } else {
                    let off = b.m.emit(blk, Ty::U32, SsaOp::ConstU32(*offset as u32));
                    b.m.emit(blk, Ty::U32, SsaOp::AddU32(base, off))
                };
                let val = b.read_vgpr(*data);
                b.guarded(|b| {
                    let blk = b.cur_block;
                    b.m.emit(blk, Ty::U32, SsaOp::LdsStoreU32 { byte_addr: ea, val });
                });
            }
            Inst::DsReadB32 { dst, addr, offset } => {
                let base = b.read_vgpr(*addr);
                let ea = if *offset == 0 {
                    base
                } else {
                    let off = b.m.emit(blk, Ty::U32, SsaOp::ConstU32(*offset as u32));
                    b.m.emit(blk, Ty::U32, SsaOp::AddU32(base, off))
                };
                let r = b.m.emit(blk, Ty::U32, SsaOp::LdsLoadU32 { byte_addr: ea });
                b.write_vgpr(*dst, r);
            }
            Inst::DsWriteB64 { addr, data, offset } => {
                let base = b.read_vgpr(*addr);
                for k in 0..2u32 {
                    let off =
                        b.m.emit(blk, Ty::U32, SsaOp::ConstU32(*offset as u32 + k * 4));
                    let ea = b.m.emit(blk, Ty::U32, SsaOp::AddU32(base, off));
                    let val = b.read_vgpr(*data + k as u8);
                    b.guarded(|b| {
                        let blk = b.cur_block;
                        b.m.emit(blk, Ty::U32, SsaOp::LdsStoreU32 { byte_addr: ea, val });
                    });
                }
            }
            Inst::DsReadB64 { dst, addr, offset } => {
                let base = b.read_vgpr(*addr);
                for k in 0..2u32 {
                    let off =
                        b.m.emit(blk, Ty::U32, SsaOp::ConstU32(*offset as u32 + k * 4));
                    let ea = b.m.emit(blk, Ty::U32, SsaOp::AddU32(base, off));
                    let r = b.m.emit(blk, Ty::U32, SsaOp::LdsLoadU32 { byte_addr: ea });
                    b.write_vgpr(*dst + k as u8, r);
                }
            }
            Inst::DsAddU32 { addr, data, offset } => {
                let base = b.read_vgpr(*addr);
                let ea = if *offset == 0 {
                    base
                } else {
                    let off = b.m.emit(blk, Ty::U32, SsaOp::ConstU32(*offset as u32));
                    b.m.emit(blk, Ty::U32, SsaOp::AddU32(base, off))
                };
                let val = b.read_vgpr(*data);
                // Lanes EXEC masks off must not add: their operand becomes 0.
                let add = if b.exec_is_all_true {
                    val
                } else {
                    let zero = b.m.emit(blk, Ty::U32, SsaOp::ConstU32(0));
                    b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::SelectU32 {
                            cond: b.exec_lane,
                            t: val,
                            f: zero,
                        },
                    )
                };
                b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::LdsAtomicAddU32 {
                        byte_addr: ea,
                        val: add,
                    },
                );
            }

            // --- Per-Invocation Scratch Spill (SCRATCH, branchless memory_load_dwords) ---
            Inst::ScratchLoad { dst, count, offset } => {
                let base_slot = b.spill_frame.record_access(*offset, u32::from(*count));
                let plan = crate::spill::lower_branchless_spill_load_dwords(
                    *offset,
                    u32::from(*count),
                    b.spill_frame.total_dwords(),
                );
                for k in 0..*count {
                    let blk = b.cur_block;
                    let in_bounds = (plan.in_bounds_mask & (1u8 << k)) != 0;
                    let val = if in_bounds {
                        b.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::SpillLoad {
                                slot: base_slot + u32::from(k),
                            },
                        )
                    } else {
                        b.m.emit(blk, Ty::U32, SsaOp::ConstU32(0))
                    };
                    b.write_vgpr(*dst + k, val);
                }
            }
            Inst::ScratchStore {
                vdata,
                count,
                offset,
            } => {
                let base_slot = b.spill_frame.record_access(*offset, u32::from(*count));
                let mut vals = Vec::with_capacity(*count as usize);
                for k in 0..*count {
                    vals.push(b.read_vgpr(*vdata + k));
                }
                b.guarded(|b| {
                    let blk = b.cur_block;
                    for (k, val) in vals.into_iter().enumerate() {
                        b.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::SpillStore {
                                slot: base_slot + k as u32,
                                val,
                            },
                        );
                    }
                });
            }

            // --- Global / Buffer / Scalar Memory ---
            Inst::GlobalLoad {
                dst,
                count,
                vaddr,
                saddr,
                offset,
            } => {
                let _ = blk;
                let raw_addr = b.build_bda_addr(*vaddr, *saddr);
                let (base_addr, byte_offset) = b.apply_signed_offset(raw_addr, *offset);
                let count = *count;
                // Only lanes EXEC has on: an inactive lane's address may be
                // anything, and the GPU faults on a load from it.
                let vals = b.load_where(None, |b| {
                    let blk = b.cur_block;
                    let loaded = b.m.emit(
                        blk,
                        if count == 4 { Ty::U32x4 } else { Ty::U32 },
                        SsaOp::BdaLoad {
                            addr: base_addr,
                            byte_offset,
                            count,
                        },
                    );
                    if count == 1 {
                        vec![loaded]
                    } else {
                        (0..count)
                            .map(|k| b.m.emit(blk, Ty::U32, SsaOp::ExtractLane(loaded, k)))
                            .collect()
                    }
                });
                for (k, v) in vals.into_iter().enumerate() {
                    b.write_vgpr(*dst + k as u8, v);
                }
            }
            Inst::GlobalStore {
                vaddr,
                vdata,
                count,
                saddr,
                offset,
            } => {
                let raw_addr = b.build_bda_addr(*vaddr, *saddr);
                let (base_addr, byte_offset) = b.apply_signed_offset(raw_addr, *offset);
                let mut vals = Vec::with_capacity(*count as usize);
                for k in 0..*count {
                    vals.push(b.read_vgpr(*vdata + k));
                }
                b.guarded(|b| {
                    let blk = b.cur_block;
                    b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::BdaStore {
                            addr: base_addr,
                            byte_offset,
                            values: vals,
                        },
                    );
                });
            }
            Inst::BufferLoad {
                dst,
                count,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                typed_format: Some(VSHARP_FORMAT),
            } => {
                let addr = b.build_mubuf_addr(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen);
                let in_range = b.mubuf_in_range(*srsrc, *vaddr, *offset, *offen, *idxen);
                let element = b.vsharp_element(*srsrc);
                let (vals, _) = b.vsharp_load(&element, addr, in_range, *count);
                for (k, v) in vals.into_iter().enumerate() {
                    b.write_vgpr(*dst + k as u8, v);
                }
            }
            Inst::BufferStore {
                vdata,
                count,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                typed_format: Some(VSHARP_FORMAT),
            } => {
                let addr = b.build_mubuf_addr(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen);
                let vals: Vec<ValueId> = (0..*count).map(|k| b.read_vgpr(*vdata + k)).collect();
                let element = b.vsharp_element(*srsrc);
                let width = b.vsharp_store_width(&element);
                let in_range = b
                    .mubuf_store_in_range(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen, width);
                b.vsharp_store(&element, addr, in_range, &vals);
            }
            Inst::BufferLoad {
                dst,
                count,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                typed_format: Some(fmt),
            } => {
                let addr = b.build_mubuf_addr(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen);
                let info = gfx10_format(u16::from(*fmt));
                let packed = gfx10_packed_format(u16::from(*fmt));
                if info.is_none() && packed.is_none() {
                    return Err(LowerError::Unsupported {
                        pc: di.pc,
                        desc: "tbuffer format (packed / unknown)",
                    });
                }
                let in_range = b.mubuf_in_range(*srsrc, *vaddr, *offset, *offen, *idxen);
                let mut supported = true;
                let vals = b.load_where(Some(in_range), |b| {
                    if let Some(info) = info {
                        b.typed_load(addr, info, *count)
                    } else if let Some(vals) =
                        packed.and_then(|p| b.typed_load_packed(addr, p, *count))
                    {
                        vals
                    } else {
                        supported = false;
                        Vec::new()
                    }
                });
                if !supported {
                    return Err(LowerError::Unsupported {
                        pc: di.pc,
                        desc: "tbuffer format (packed / unknown)",
                    });
                }
                for (k, v) in vals.into_iter().enumerate() {
                    b.write_vgpr(*dst + k as u8, v);
                }
            }
            Inst::BufferStore {
                vdata,
                count,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                typed_format: Some(fmt),
            } => {
                let addr = b.build_mubuf_addr(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen);
                let vals: Vec<ValueId> = (0..*count).map(|k| b.read_vgpr(*vdata + k)).collect();
                let width = b.konst(typed_store_width(*fmt));
                let in_range = b
                    .mubuf_store_in_range(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen, width);
                let mut written = true;
                b.store_where(Some(in_range), |b| {
                    written = b.write_typed_values(addr, *fmt, &vals)
                });
                if !written {
                    return Err(LowerError::Unsupported {
                        pc: di.pc,
                        desc: "tbuffer format (packed / unknown)",
                    });
                }
            }

            Inst::BufferLoad {
                dst,
                count,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                ..
            } => {
                let _ = blk;
                let addr = b.build_mubuf_addr(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen);
                let in_range = b.mubuf_in_range(*srsrc, *vaddr, *offset, *offen, *idxen);
                let count = *count;
                let vals = b.load_where(Some(in_range), |b| {
                    let blk = b.cur_block;
                    let loaded = b.m.emit(
                        blk,
                        if count == 4 { Ty::U32x4 } else { Ty::U32 },
                        SsaOp::BdaLoad {
                            addr,
                            byte_offset: 0,
                            count,
                        },
                    );
                    if count == 1 {
                        vec![loaded]
                    } else {
                        (0..count)
                            .map(|k| b.m.emit(blk, Ty::U32, SsaOp::ExtractLane(loaded, k)))
                            .collect()
                    }
                });
                for (k, v) in vals.into_iter().enumerate() {
                    b.write_vgpr(*dst + k as u8, v);
                }
            }
            Inst::BufferStore {
                vdata,
                count,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                ..
            } => {
                let addr = b.build_mubuf_addr(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen);
                let mut vals = Vec::with_capacity(*count as usize);
                for k in 0..*count {
                    vals.push(b.read_vgpr(*vdata + k));
                }
                let four = b.konst(4);
                let in_range =
                    b.mubuf_store_in_range(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen, four);
                b.store_where(Some(in_range), |b| {
                    let blk = b.cur_block;
                    b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::BdaStore {
                            addr,
                            byte_offset: 0,
                            values: vals,
                        },
                    );
                });
            }
            Inst::SLoadDword {
                dst,
                count,
                sbase,
                offset,
                soffset,
            } => {
                let lo = b.read_sgpr(*sbase);
                let mut hi = b.read_sgpr(*sbase + 1);
                if b.is_const_zero(hi) {
                    // The address's high half as the shader was entered with it:
                    // s31 is an ordinary register too, and a program may load
                    // descriptors over it (s_load_dwordx8 s[28:35]) before
                    // this load (the movie player's YUV pixel shader does).
                    hi = b.m.emit(0, Ty::U32, SsaOp::PushConstSgpr(31));
                }
                let mut addr = b.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo, hi });
                if let Some(reg) = *soffset {
                    // Address = base + SGPR[soffset] (zero-extended) + imm. VCC and
                    // EXEC as their 32-bit halves.
                    let s_off = b.read_op_u32_raw(Operand::from_src9(u16::from(reg), None));
                    let zero = b.m.emit(blk, Ty::U32, SsaOp::ConstU32(0));
                    let s_off64 = b.m.emit(
                        blk,
                        Ty::U64,
                        SsaOp::PackU64 {
                            lo: s_off,
                            hi: zero,
                        },
                    );
                    addr = b.m.emit(blk, Ty::U64, SsaOp::AddU64(addr, s_off64));
                }
                let (addr, base_off) = b.apply_signed_offset(addr, *offset);
                if *count <= 4 {
                    let loaded = b.m.emit(
                        blk,
                        if *count == 4 { Ty::U32x4 } else { Ty::U32 },
                        SsaOp::BdaLoad {
                            addr,
                            byte_offset: base_off,
                            count: *count,
                        },
                    );
                    b.m.scalar_loads.insert(loaded);
                    b.m.scalar.loads.insert(loaded);
                    if *count == 1 {
                        b.write_scalar(*dst, loaded);
                    } else {
                        for k in 0..*count {
                            let lane = b.m.emit(blk, Ty::U32, SsaOp::ExtractLane(loaded, k));
                            if *count == 4 && soffset.is_some() {
                                b.picked_words.insert(lane, (loaded, k, addr, base_off));
                            }
                            b.write_scalar(*dst + k, lane);
                        }
                    }
                } else {
                    for chunk in 0..(*count / 4) {
                        let loaded = b.m.emit(
                            blk,
                            Ty::U32x4,
                            SsaOp::BdaLoad {
                                addr,
                                byte_offset: base_off + (chunk as u32) * 16,
                                count: 4,
                            },
                        );
                        b.m.scalar_loads.insert(loaded);
                        b.m.scalar.loads.insert(loaded);
                        for k in 0..4u8 {
                            let lane = b.m.emit(blk, Ty::U32, SsaOp::ExtractLane(loaded, k));
                            b.write_scalar(*dst + chunk * 4 + k, lane);
                        }
                    }
                }
            }

            // --- Ray against one node of a ray-tracing structure ---
            Inst::ImageBvh64IntersectRay {
                dst,
                addr_vgpr,
                rsrc_sgpr,
                wide,
            } => {
                // Address registers: the node pointer (two in the 64-bit
                // form), t_max, then origin, direction and inverse direction.
                let lo = b.read_vgpr(*addr_vgpr);
                let hi = if *wide {
                    b.read_vgpr(*addr_vgpr + 1)
                } else {
                    b.m.emit(blk, Ty::U32, SsaOp::ConstU32(0))
                };
                let ray = *addr_vgpr + if *wide { 2 } else { 1 };
                let desc = std::array::from_fn(|k| b.read_sgpr(*rsrc_sgpr + k as u8));
                let mut float = |k: u8| {
                    let v = b.read_vgpr(ray + k);
                    b.m.emit(blk, Ty::F32, SsaOp::BitcastU32ToF32(v))
                };
                let op = SsaOp::BvhIntersectRay {
                    pointer: [lo, hi],
                    desc,
                    t_max: float(0),
                    origin: [1, 2, 3].map(&mut float),
                    dir: [4, 5, 6].map(&mut float),
                    inv_dir: [7, 8, 9].map(&mut float),
                };
                let hits = b.m.emit(blk, Ty::U32x4, op);
                for k in 0..4u8 {
                    let lane = b.m.emit(blk, Ty::U32, SsaOp::ExtractLane(hits, k));
                    b.write_vgpr(*dst + k, lane);
                }
            }

            // --- Images: one descriptor-set slot per instruction, in program
            // order (`resource::image_bindings` numbers them the same way).
            // The MIMG `dim` picks the image class (2D, 3D, cube, 2D array)
            // and how many address VGPRs the coordinates take:
            //   1D: x · 2D: x y · 3D: x y z · Cube: s t face · 1D array: x layer
            //   2D array: x y layer · 2D MSAA: x y (fsample) · MSAA array: x y layer.
            Inst::ImageSample {
                dst,
                addr_vgpr,
                samp_sgpr,
                dmask,
                dim,
                mode,
                offset,
                clamp,
                a16,
                g16,
                d16,
                rsrc_sgpr,
            } => {
                let slot = b.image_slot(di.pc, false)?;
                let integer = d16.then(|| b.d16_integer(*rsrc_sgpr).0);
                let class = ImageDim::from_mimg(*dim);
                // GFX10 address order: offset, bias, z-compare, derivatives,
                // coordinates, then LOD or clamp. `addr` holds one dword per
                // component (halves of an `a16` address widened to floats).
                let grad_n = if matches!(mode, SampleMode::Grad | SampleMode::CompareGrad) {
                    // Per direction: 1D 1, 2D / arrays / cube (face s, t) 2,
                    // 3D 3 (LLVM's AMDGPU gradient argument counts).
                    match *dim & 7 {
                        0 | 4 => 1usize,
                        2 => 3,
                        _ => 2,
                    }
                } else {
                    0
                };
                let coord_n = match *dim & 7 {
                    0 => 1usize,
                    1 | 6 | 4 => 2,
                    _ => 3,
                };
                let tail_n = coord_n + usize::from(mode.has_lod() || *clamp);
                let addr = b.sample_address(
                    *addr_vgpr,
                    *a16,
                    *g16,
                    usize::from(*offset),
                    usize::from(mode.has_bias()),
                    usize::from(mode.is_compare()),
                    grad_n,
                    tail_n,
                );
                let mut cur = 0usize;
                let mut ext = SampleExt::default();
                let own = slot & !crate::resource::SHARED_SLOT;
                match b.pending_sampler_pick.take() {
                    Some(SamplerPick::Table(base)) => {
                        ext.sampler = b.sampler_pick(&base, *samp_sgpr, own);
                    }
                    Some(SamplerPick::Arm { word, value, slot }) => {
                        ext.sampler = Some(b.sampler_arm(*samp_sgpr + word, value, slot, own));
                    }
                    None => {}
                }
                if *offset {
                    let packed = addr[cur];
                    // 1D images have no y offset: keep only x so a stale
                    // y field cannot reach the 1-texel-high 2D view.
                    let packed = if (*dim & 7) == 0 || ImageDim::mimg_is_1d_array(*dim) {
                        let mask = b.konst(0x3f);
                        let blk = b.cur_block;
                        b.m.emit(blk, Ty::U32, SsaOp::AndU32(packed, mask))
                    } else {
                        packed
                    };
                    ext.offset = Some(packed);
                    cur += 1;
                }
                let bias_val = if mode.has_bias() {
                    let v = addr[cur];
                    cur += 1;
                    Some(b.as_f32(v))
                } else {
                    None
                };
                let bias = bias_val.filter(|_| matches!(mode, SampleMode::Bias));
                ext.bias = bias_val.filter(|_| matches!(mode, SampleMode::CompareBias));
                let dref = if mode.is_compare() {
                    let v = addr[cur];
                    cur += 1;
                    Some(b.as_f32(v))
                } else {
                    None
                };
                if grad_n > 0 {
                    let zero = b.konst_f(0.0);
                    let mut dx = [zero; 3];
                    let mut dy = [zero; 3];
                    for k in 0..grad_n {
                        dx[k] = b.as_f32(addr[cur + k]);
                        dy[k] = b.as_f32(addr[cur + grad_n + k]);
                    }
                    cur += 2 * grad_n;
                    ext.grad = Some((dx, dy));
                }
                let first = b.as_f32(addr[cur]);
                let zero = b.konst_f(0.0);
                let (u, v, w) = match *dim & 7 {
                    0 => (first, zero, zero),
                    1 | 6 => (first, b.as_f32(addr[cur + 1]), zero),
                    // 1D array: (x, layer).
                    4 => (first, zero, b.as_f32(addr[cur + 1])),
                    _ => (first, b.as_f32(addr[cur + 1]), b.as_f32(addr[cur + 2])),
                };
                let (u, v) = if opts.rounded_points
                    && class == ImageDim::D2
                    && matches!(mode, SampleMode::Lod)
                {
                    // Under a tenth of a texel for the shadow's 1536.
                    let past = b.konst_f(1.0 / 16384.0);
                    let blk = b.cur_block;
                    let mut nudge = |x| b.m.emit(blk, Ty::F32, SsaOp::AddF32(x, past));
                    (nudge(u), nudge(v))
                } else {
                    (u, v)
                };
                let w = if class == ImageDim::D2Array && opts.cube_array_sample == Some(di.pc * 4) {
                    b.cube_array_layer(w)
                } else {
                    w
                };
                let lod = if mode.has_lod() && !mode.is_gather() {
                    Some(b.as_f32(addr[cur + coord_n]))
                } else {
                    None
                };
                if *clamp {
                    ext.min_lod = Some(b.as_f32(addr[cur + coord_n]));
                }
                let implicit = matches!(
                    mode,
                    SampleMode::Implicit
                        | SampleMode::Bias
                        | SampleMode::Compare
                        | SampleMode::CompareBias
                        | SampleMode::Gather
                ) && b.m.stage == Stage::Pixel;
                let blk = b.cur_block;
                // The level a gather names: its LOD, or in a stage without
                // derivatives (implicit LOD 0) its bias.
                let gather_level = match mode {
                    SampleMode::GatherLod | SampleMode::GatherCompareLod => {
                        Some(b.as_f32(addr[cur + coord_n]))
                    }
                    SampleMode::GatherBias | SampleMode::GatherCompareBias
                        if b.m.stage != Stage::Pixel =>
                    {
                        bias_val
                    }
                    _ => None,
                };
                let gather_at_level = gather_level.is_some()
                    && !*d16
                    && !*a16
                    && matches!(class, ImageDim::D2 | ImageDim::D2Array);
                if gather_at_level {
                    let comp = match *dmask {
                        0x2 => 1,
                        0x4 => 2,
                        0x8 => 3,
                        _ => 0,
                    };
                    let lod = gather_level.expect("checked");
                    let compare = dref.map(|r| (r, *samp_sgpr));
                    let texels =
                        b.gather_at_level(slot, class, [u, v, w], lod, ext.offset, comp, compare);
                    for (k, t) in texels.into_iter().enumerate() {
                        b.write_vgpr(*dst + k as u8, t);
                    }
                } else if mode.is_gather() {
                    let comp = match *dmask {
                        0x2 => 1,
                        0x4 => 2,
                        0x8 => 3,
                        _ => 0,
                    };
                    // Gathers address 2D, cube and array images (never 3D).
                    let class = if class == ImageDim::D3 {
                        ImageDim::D2
                    } else {
                        class
                    };
                    let texel = b.m.emit(
                        blk,
                        Ty::U32x4,
                        SsaOp::ImageGather {
                            slot_index: b.pending_slot_index,
                            slot,
                            dim: class,
                            u,
                            v,
                            w,
                            comp,
                            dref,
                            ext,
                        },
                    );
                    if *d16 {
                        b.write_dmask_d16(*dst, 0xf, texel, integer);
                    } else {
                        b.write_dmask(*dst, 0xf, texel);
                    }
                } else if let Some(dref_val) = dref {
                    let res_f = b.m.emit(
                        blk,
                        Ty::F32,
                        SsaOp::ImageSampleDref {
                            slot_index: b.pending_slot_index,
                            slot,
                            dim: class,
                            u,
                            v,
                            w,
                            dref: dref_val,
                            lod,
                            implicit,
                            ext,
                        },
                    );
                    let res_u = b.as_u32(res_f);
                    if *d16 {
                        b.write_d16_pair(*dst, res_u, None, None);
                    } else {
                        b.write_vgpr(*dst, res_u);
                    }
                } else {
                    let texel = b.m.emit(
                        blk,
                        Ty::U32x4,
                        SsaOp::ImageSample {
                            slot_index: b.pending_slot_index,
                            slot,
                            dim: class,
                            u,
                            v,
                            w,
                            lod,
                            bias,
                            implicit,
                            ext,
                        },
                    );
                    if *d16 {
                        b.write_dmask_d16(*dst, *dmask, texel, integer);
                    } else {
                        b.write_dmask(*dst, *dmask, texel);
                    }
                }
            }
            Inst::ImageGetResInfo {
                dst,
                addr_vgpr,
                dmask,
                dim,
                ..
            } => {
                let slot = b.image_slot(di.pc, false)?;
                let lod = b.read_vgpr(*addr_vgpr);
                let blk = b.cur_block;
                let info = b.m.emit(
                    blk,
                    Ty::U32x4,
                    SsaOp::ImageQuerySize {
                        slot_index: b.pending_slot_index,
                        slot,
                        dim: ImageDim::from_mimg(*dim).for_storage(),
                        lod,
                    },
                );
                b.write_dmask(*dst, *dmask, info);
            }
            Inst::ImageGetLod {
                dst,
                addr_vgpr,
                dmask,
                dim,
                ..
            } => {
                let slot = b.image_slot(di.pc, false)?;
                let class = ImageDim::from_mimg(*dim);
                let u_raw = b.read_vgpr(*addr_vgpr);
                let u = b.as_f32(u_raw);
                let v = if ImageDim::mimg_is_1d_array(*dim) || (*dim & 7) == 0 {
                    b.konst_f(0.5)
                } else {
                    let v_raw = b.read_vgpr(*addr_vgpr + 1);
                    b.as_f32(v_raw)
                };
                let w = match class {
                    ImageDim::D3 | ImageDim::Cube => {
                        let w_raw = b.read_vgpr(*addr_vgpr + 2);
                        b.as_f32(w_raw)
                    }
                    // RDNA2 `image_get_lod` takes spatial coordinates only;
                    // no array-slice VGPR is passed for 1DArray / 2DArray.
                    ImageDim::D2 | ImageDim::D2Array => b.konst_f(0.0),
                };
                let blk = b.cur_block;
                let lod = b.m.emit(
                    blk,
                    Ty::U32x4,
                    SsaOp::ImageQueryLod {
                        slot_index: b.pending_slot_index,
                        slot,
                        dim: class,
                        u,
                        v,
                        w,
                    },
                );
                b.write_dmask(*dst, *dmask, lod);
            }
            Inst::ImageAtomic {
                op,
                vdata,
                addr_vgpr,
                dmask,
                dim,
                glc,
                ..
            } => {
                let slot = b.image_slot(di.pc, true)?;
                let (x, y, z, _) = b.int_coords(*addr_vgpr, *dim);
                let class = ImageDim::from_mimg(*dim).for_storage();
                if crate::rdna2::wide_image_atomic(*op, *dmask) {
                    // One 64-bit texel: both halves change together, or not at
                    // all.
                    let blk = b.cur_block;
                    let (lo, hi) = (b.read_vgpr(*vdata), b.read_vgpr(*vdata + 1));
                    let val = b.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo, hi });
                    let cmp = (*op == AtomicOp::CmpSwap).then(|| {
                        let (lo, hi) = (b.read_vgpr(*vdata + 2), b.read_vgpr(*vdata + 3));
                        b.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo, hi })
                    });
                    let (lo, hi) = b.guarded_pair(|b| {
                        let blk = b.cur_block;
                        let old = b.m.emit(
                            blk,
                            Ty::U64,
                            SsaOp::ImageAtomic {
                                slot_index: b.pending_slot_index,
                                op: *op,
                                slot,
                                dim: class,
                                x,
                                y,
                                z,
                                val,
                                cmp,
                            },
                        );
                        (
                            b.m.emit(blk, Ty::U32, SsaOp::UnpackLoU64(old)),
                            b.m.emit(blk, Ty::U32, SsaOp::UnpackHiU64(old)),
                        )
                    });
                    if *glc {
                        b.write_vgpr(*vdata, lo);
                        b.write_vgpr(*vdata + 1, hi);
                    }
                    return Ok(());
                }
                let (val, cmp) = if *op == AtomicOp::CmpSwap {
                    (b.read_vgpr(*vdata), Some(b.read_vgpr(*vdata + 1)))
                } else {
                    (b.read_vgpr(*vdata), None)
                };
                let old = b.guarded_value(|b| {
                    let blk = b.cur_block;
                    b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::ImageAtomic {
                            slot_index: b.pending_slot_index,
                            op: *op,
                            slot,
                            dim: class,
                            x,
                            y,
                            z,
                            val,
                            cmp,
                        },
                    )
                });
                if *glc && (*dmask & 1) != 0 {
                    b.write_vgpr(*vdata, old);
                }
            }
            Inst::VMadI24 {
                dst,
                src0,
                src1,
                src2,
                signed,
            } => {
                let blk = b.cur_block;
                let a = b.read_op_u32(*src0);
                let bb = b.read_op_u32(*src1);
                let c = b.read_op_u32(*src2);
                let zero = b.konst(0);
                let w24 = b.konst(24);
                let (a24, b24) = if *signed {
                    (
                        b.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::BfeI32 {
                                src: a,
                                offset: zero,
                                width: w24,
                            },
                        ),
                        b.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::BfeI32 {
                                src: bb,
                                offset: zero,
                                width: w24,
                            },
                        ),
                    )
                } else {
                    (
                        b.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::BfeU32 {
                                src: a,
                                offset: zero,
                                width: w24,
                            },
                        ),
                        b.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::BfeU32 {
                                src: bb,
                                offset: zero,
                                width: w24,
                            },
                        ),
                    )
                };
                let prod = b.m.emit(blk, Ty::U32, SsaOp::MulU32(a24, b24));
                let sum = b.m.emit(blk, Ty::U32, SsaOp::AddU32(prod, c));
                b.write_vgpr(*dst, sum);
            }
            Inst::VMadU64U32 {
                dst,
                src0,
                src1,
                src2,
                signed: _,
            } => {
                // 32x32->64 multiply-add: dst[0..2] = u64(src0)*u64(src1) + u64(src2_lo, src2_hi)
                let blk = b.cur_block;
                let a = b.read_op_u32(*src0);
                let bb = b.read_op_u32(*src1);
                let c_lo = b.read_op_u32(*src2);
                let c_hi = match src2 {
                    Operand::Vgpr(v) => b.read_vgpr(v.wrapping_add(1)),
                    Operand::Sgpr(s) => b.read_sgpr(s.wrapping_add(1)),
                    _ => b.konst(0),
                };
                let zero = b.konst(0);
                let c64 =
                    b.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo: c_lo, hi: c_hi });
                // Split 32-bit multiply into 16-bit halves using U64 addition to avoid needing MulU64
                let mask16 = b.konst(0xffff);
                let sh16 = b.konst(16);
                let a_lo = b.m.emit(blk, Ty::U32, SsaOp::AndU32(a, mask16));
                let a_hi = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(a, sh16));
                let b_lo = b.m.emit(blk, Ty::U32, SsaOp::AndU32(bb, mask16));
                let b_hi = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(bb, sh16));
                let p_ll = b.m.emit(blk, Ty::U32, SsaOp::MulU32(a_lo, b_lo));
                let p_lh = b.m.emit(blk, Ty::U32, SsaOp::MulU32(a_lo, b_hi));
                let p_hl = b.m.emit(blk, Ty::U32, SsaOp::MulU32(a_hi, b_lo));
                let p_hh = b.m.emit(blk, Ty::U32, SsaOp::MulU32(a_hi, b_hi));
                let p_ll64 =
                    b.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo: p_ll, hi: zero });
                let mid1_lo = b.m.emit(blk, Ty::U32, SsaOp::ShlU32(p_lh, sh16));
                let mid1_hi = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(p_lh, sh16));
                let mid1 = b.m.emit(
                    blk,
                    Ty::U64,
                    SsaOp::PackU64 {
                        lo: mid1_lo,
                        hi: mid1_hi,
                    },
                );
                let mid2_lo = b.m.emit(blk, Ty::U32, SsaOp::ShlU32(p_hl, sh16));
                let mid2_hi = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(p_hl, sh16));
                let mid2 = b.m.emit(
                    blk,
                    Ty::U64,
                    SsaOp::PackU64 {
                        lo: mid2_lo,
                        hi: mid2_hi,
                    },
                );
                let hi64 =
                    b.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo: zero, hi: p_hh });
                let s1 = b.m.emit(blk, Ty::U64, SsaOp::AddU64(p_ll64, mid1));
                let s2 = b.m.emit(blk, Ty::U64, SsaOp::AddU64(s1, mid2));
                let s3 = b.m.emit(blk, Ty::U64, SsaOp::AddU64(s2, hi64));
                let total = b.m.emit(blk, Ty::U64, SsaOp::AddU64(s3, c64));
                let r_lo = b.m.emit(blk, Ty::U32, SsaOp::UnpackLoU64(total));
                let r_hi = b.m.emit(blk, Ty::U32, SsaOp::UnpackHiU64(total));
                b.write_vgpr(*dst, r_lo);
                b.write_vgpr(dst.wrapping_add(1), r_hi);
            }
            Inst::VAddLshlU32 {
                dst,
                src0,
                src1,
                shift,
            } => {
                let blk = b.cur_block;
                let a = b.read_op_u32(*src0);
                let bb = b.read_op_u32(*src1);
                let sh = b.read_op_u32(*shift);
                let sum = b.m.emit(blk, Ty::U32, SsaOp::AddU32(a, bb));
                let m31 = b.konst(31);
                let sh_m = b.m.emit(blk, Ty::U32, SsaOp::AndU32(sh, m31));
                let res = b.m.emit(blk, Ty::U32, SsaOp::ShlU32(sum, sh_m));
                b.write_vgpr(*dst, res);
            }
            Inst::ImageLoad {
                dst,
                addr_vgpr,
                dmask,
                dim,
                mip,
                a16,
                d16,
                rsrc_sgpr,
                ..
            } => {
                let slot = b.image_slot(di.pc, false)?;
                let (x, y, z, lod) = if *a16 {
                    b.int_coords_a16(*addr_vgpr, *dim, *mip)
                } else {
                    let (x, y, z, coord_regs) = b.int_coords(*addr_vgpr, *dim);
                    let lod = mip.then(|| b.read_vgpr(*addr_vgpr + coord_regs));
                    (x, y, z, lod)
                };
                let blk = b.cur_block;
                let texel = b.m.emit(
                    blk,
                    Ty::U32x4,
                    SsaOp::ImageFetch {
                        slot_index: b.pending_slot_index,
                        slot,
                        dim: ImageDim::from_mimg(*dim).for_storage(),
                        x,
                        y,
                        z,
                        lod,
                    },
                );
                if *d16 {
                    let integer = b.d16_integer(*rsrc_sgpr).0;
                    b.write_dmask_d16(*dst, *dmask, texel, Some(integer));
                } else {
                    b.write_dmask(*dst, *dmask, texel);
                }
            }
            Inst::ImageStore {
                vdata,
                addr_vgpr,
                dmask,
                dim,
                mip,
                a16,
                d16,
                rsrc_sgpr,
                ..
            } => {
                let slot = b.image_slot(di.pc, true)?;
                let (x, y, z, _) = if *a16 {
                    b.int_coords_a16(*addr_vgpr, *dim, *mip)
                } else {
                    let (x, y, z, _) = b.int_coords(*addr_vgpr, *dim);
                    (x, y, z, None)
                };
                let class = ImageDim::from_mimg(*dim).for_storage();
                let mut values = [ValueId(0); 4];
                if *d16 {
                    let (integer, signed) = b.d16_integer(*rsrc_sgpr);
                    let mut idx = 0usize;
                    let mut pair = (ValueId(0), ValueId(0));
                    for (comp, slot_val) in values.iter_mut().enumerate() {
                        if *dmask & (1 << comp) != 0 {
                            if idx.is_multiple_of(2) {
                                pair = b.unpack_u16_pair(*vdata + (idx / 2) as u8);
                            }
                            let half = if idx.is_multiple_of(2) {
                                pair.0
                            } else {
                                pair.1
                            };
                            let blk = b.cur_block;
                            let f = b.m.emit(blk, Ty::F32, SsaOp::HalfToF32(half));
                            let float = b.as_u32(f);
                            let k16 = b.konst(16);
                            let blk = b.cur_block;
                            let up = b.m.emit(blk, Ty::U32, SsaOp::ShlU32(half, k16));
                            let sint = b.m.emit(blk, Ty::U32, SsaOp::AshrI32(up, k16));
                            let uint = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(up, k16));
                            let int = b.m.emit(
                                blk,
                                Ty::U32,
                                SsaOp::SelectU32 {
                                    cond: signed,
                                    t: sint,
                                    f: uint,
                                },
                            );
                            *slot_val = b.m.emit(
                                blk,
                                Ty::U32,
                                SsaOp::SelectU32 {
                                    cond: integer,
                                    t: int,
                                    f: float,
                                },
                            );
                            idx += 1;
                        } else {
                            *slot_val = b.konst(0);
                        }
                    }
                } else {
                    let mut reg = *vdata;
                    for (comp, value) in values.iter_mut().enumerate() {
                        *value = if *dmask & (1 << comp) != 0 {
                            reg += 1;
                            b.read_vgpr(reg - 1)
                        } else {
                            b.konst(0)
                        };
                    }
                }
                let values = [
                    b.default_nan_to_zero_bits(values[0]),
                    b.default_nan_to_zero_bits(values[1]),
                    b.default_nan_to_zero_bits(values[2]),
                    b.default_nan_to_zero_bits(values[3]),
                ];
                b.guarded(|b| {
                    let blk = b.cur_block;
                    b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::ImageStore {
                            slot_index: b.pending_slot_index,
                            slot,
                            dim: class,
                            x,
                            y,
                            z,
                            values,
                        },
                    );
                });
            }
            Inst::SSendMsg { msg } => b.lower_sendmsg(*msg, di.pc)?,
            Inst::SBufferLoadDword {
                dst,
                count,
                srsrc,
                offset,
                soffset,
            } => {
                let r0 = b.read_sgpr(*srsrc);
                let r1 = b.read_sgpr(*srsrc + 1);
                let mask16 = b.konst(0xffff);
                let blk = b.cur_block;
                let r1_hi = b.m.emit(blk, Ty::U32, SsaOp::AndU32(r1, mask16));
                let addr = b.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo: r0, hi: r1_hi });
                if crate::cache::CHECKED_SMEM_IMMEDIATE || soffset.is_some() {
                    // SGPR + immediate (in bytes), the SGPR 0 when there is none: every
                    // `s_buffer_load` dword is checked against the V#'s range (`num_records` bytes,
                    // times the stride when it has one), the immediate form too, and reads 0
                    // outside it. Out of range, the load reads the buffer's first dword instead, so
                    // it never touches memory past it. VCC and EXEC as their 32-bit halves.
                    let s_off = match *soffset {
                        Some(reg) => b.read_op_u32_raw(Operand::from_src9(u16::from(reg), None)),
                        None => b.konst(0),
                    };
                    let r2 = b.read_sgpr(*srsrc + 2);
                    let imm = b.konst((*offset).max(0) as u32);
                    let zero = b.konst(0);
                    let sixteen = b.konst(16);
                    let stride_mask = b.konst(0x3fff);
                    let blk = b.cur_block;
                    let base_off = b.m.emit(blk, Ty::U32, SsaOp::AddU32(s_off, imm));
                    let stride = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(r1, sixteen));
                    let stride = b.m.emit(blk, Ty::U32, SsaOp::AndU32(stride, stride_mask));
                    let scaled = b.m.emit(blk, Ty::U32, SsaOp::MulU32(r2, stride));
                    let raw = b.m.emit(
                        blk,
                        Ty::Bool,
                        SsaOp::Cmp {
                            op: CmpOp::Eq,
                            ty: CmpType::U32,
                            a: stride,
                            b: zero,
                        },
                    );
                    let bytes = b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::SelectU32 {
                            cond: raw,
                            t: r2,
                            f: scaled,
                        },
                    );
                    // Four dwords are one read, each still checked for itself
                    // (one read per dword waited for memory four times: the
                    // skinned mesh programs made 265 of them, run G259). The
                    // read goes to the row where its first dword is inside
                    // the range, so it may take up to 12 bytes past the end.
                    let row = if *count >= 4 { 4u8 } else { 1 };
                    for first in (0..*count).step_by(usize::from(row)) {
                        let mut at = [zero; 4];
                        let mut inside = [zero; 4];
                        for i in 0..row {
                            let k = b.konst(u32::from(first + i) * 4);
                            let blk = b.cur_block;
                            let a = b.m.emit(blk, Ty::U32, SsaOp::AddU32(base_off, k));
                            at[usize::from(i)] = a;
                            inside[usize::from(i)] = b.m.emit(
                                blk,
                                Ty::Bool,
                                SsaOp::Cmp {
                                    op: CmpOp::Lt,
                                    ty: CmpType::U32,
                                    a,
                                    b: bytes,
                                },
                            );
                        }
                        let blk = b.cur_block;
                        let safe = b.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::SelectU32 {
                                cond: inside[0],
                                t: at[0],
                                f: zero,
                            },
                        );
                        let safe64 =
                            b.m.emit(blk, Ty::U64, SsaOp::PackU64 { lo: safe, hi: zero });
                        let at_addr = b.m.emit(blk, Ty::U64, SsaOp::AddU64(addr, safe64));
                        let loaded = b.m.emit(
                            blk,
                            if row == 4 { Ty::U32x4 } else { Ty::U32 },
                            SsaOp::BdaLoad {
                                addr: at_addr,
                                byte_offset: 0,
                                count: row,
                            },
                        );
                        b.m.scalar_loads.insert(loaded);
                        b.m.scalar.loads.insert(loaded);
                        for i in 0..row {
                            let blk = b.cur_block;
                            let dword = if row == 4 {
                                b.m.emit(blk, Ty::U32, SsaOp::ExtractLane(loaded, i))
                            } else {
                                loaded
                            };
                            let val = b.m.emit(
                                blk,
                                Ty::U32,
                                SsaOp::SelectU32 {
                                    cond: inside[usize::from(i)],
                                    t: dword,
                                    f: zero,
                                },
                            );
                            b.write_scalar(*dst + first + i, val);
                        }
                    }
                } else {
                    let blk = b.cur_block;
                    let byte_off = (*offset).max(0) as u32;
                    for i in 0..*count {
                        let val = b.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::BdaLoad {
                                addr,
                                byte_offset: byte_off + u32::from(i) * 4,
                                count: 1,
                            },
                        );
                        b.write_scalar(*dst + i, val);
                    }
                }
            }
            Inst::VPermlane16 {
                dst,
                src0,
                src1,
                src2,
                swap_halves,
                fetch_inactive,
                bound_ctrl,
            } => {
                // Each lane reads src0 from a lane in its own 32-lane half,
                // selected by nibble `(lane & 15)` of `{src2, src1}`, within its
                // own row of 16 (`v_permlane16`) or the other row of its half
                // (`v_permlanex16`)..
                let val = b.read_op_u32(*src0);
                let s1 = b.read_op_u32(*src1);
                let s2 = b.read_op_u32(*src2);
                let k15 = b.konst(15);
                let k8 = b.konst(8);
                let k7 = b.konst(7);
                let k2 = b.konst(2);
                let blk = b.cur_block;
                let lane = b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::Alu {
                        op: crate::alu::AluOp::SubgroupLane,
                        args: Vec::new(),
                    },
                );
                let low = b.m.emit(blk, Ty::U32, SsaOp::AndU32(lane, k15));
                let hi_word = b.m.emit(
                    blk,
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: CmpOp::Ge,
                        ty: CmpType::U32,
                        a: low,
                        b: k8,
                    },
                );
                let word = b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::SelectU32 {
                        cond: hi_word,
                        t: s2,
                        f: s1,
                    },
                );
                let n = b.m.emit(blk, Ty::U32, SsaOp::AndU32(low, k7));
                let sh = b.m.emit(blk, Ty::U32, SsaOp::ShlU32(n, k2));
                let shifted = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(word, sh));
                let pick = b.m.emit(blk, Ty::U32, SsaOp::AndU32(shifted, k15));
                let row = if *swap_halves {
                    let k_not31 = b.konst(!31);
                    let k16 = b.konst(16);
                    let blk = b.cur_block;
                    let half = b.m.emit(blk, Ty::U32, SsaOp::AndU32(lane, k_not31));
                    let cur_row = b.m.emit(blk, Ty::U32, SsaOp::AndU32(lane, k16));
                    let other = b.m.emit(blk, Ty::U32, SsaOp::XorU32(cur_row, k16));
                    b.m.emit(blk, Ty::U32, SsaOp::OrU32(half, other))
                } else {
                    let k_not15 = b.konst(!15);
                    let blk = b.cur_block;
                    b.m.emit(blk, Ty::U32, SsaOp::AndU32(lane, k_not15))
                };
                let blk = b.cur_block;
                let from = b.m.emit(blk, Ty::U32, SsaOp::OrU32(row, pick));
                let mut res =
                    b.m.emit(blk, Ty::U32, SsaOp::WaveShuffle { val, lane: from });
                if let Some(on) = b.source_lane_on(from, *fetch_inactive) {
                    let other = if *bound_ctrl {
                        b.konst(0)
                    } else {
                        b.read_vgpr(*dst)
                    };
                    let blk = b.cur_block;
                    res = b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::SelectU32 {
                            cond: on,
                            t: res,
                            f: other,
                        },
                    );
                }
                b.write_vgpr(*dst, res);
            }
            Inst::DsBpermuteB32 { dst, addr, data } => {
                let byte_addr = b.read_vgpr(*addr);
                let two = b.konst(2);
                let blk = b.cur_block;
                let index = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(byte_addr, two));
                // GFX10 permutes each 32-lane half of a wave64 on its own
                // (RDNA 2 ISA 10.4.4).
                let (k31, k32) = (b.konst(31), b.konst(32));
                let blk = b.cur_block;
                let own = b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::Alu {
                        op: crate::alu::AluOp::SubgroupLane,
                        args: Vec::new(),
                    },
                );
                let half = b.m.emit(blk, Ty::U32, SsaOp::AndU32(own, k32));
                let index = b.m.emit(blk, Ty::U32, SsaOp::AndU32(index, k31));
                let lane = b.m.emit(blk, Ty::U32, SsaOp::OrU32(half, index));
                let val = b.read_vgpr(*data);
                let blk = b.cur_block;
                let mut res = b.m.emit(blk, Ty::U32, SsaOp::WaveShuffle { val, lane });
                // An inactive source lane reads as zero.
                if let Some(on) = b.source_lane_on(lane, false) {
                    let f = b.konst(0);
                    let blk = b.cur_block;
                    res = b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::SelectU32 {
                            cond: on,
                            t: res,
                            f,
                        },
                    );
                }
                b.write_vgpr(*dst, res);
            }
            Inst::DsPermuteB32 { dst, addr, data } => {
                let byte_addr = b.read_vgpr(*addr);
                let two = b.konst(2);
                let blk = b.cur_block;
                let lane = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(byte_addr, two));
                let val = b.read_vgpr(*data);
                let res = b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::WavePermute {
                        op: crate::wave_ops::LanePermuteOp::DsPermute,
                        value: val,
                        aux: Some(lane),
                    },
                );
                b.write_vgpr(*dst, res);
            }
            Inst::DsSwizzleB32 { dst, src, offset } => {
                let value = b.read_vgpr(*src);
                let blk = b.cur_block;
                let op = |value| SsaOp::WavePermute {
                    op: crate::wave_ops::LanePermuteOp::DsSwizzle { offset16: *offset },
                    value,
                    aux: None,
                };
                let res = b.m.emit(blk, Ty::U32, op(value));
                let res = b.zero_from_inactive(op, res);
                b.write_vgpr(*dst, res);
            }
            Inst::GlobalAtomic {
                op,
                dst,
                vaddr,
                vdata,
                saddr,
                offset,
            } => {
                let base = b.build_bda_addr(*vaddr, *saddr);
                let addr = if *offset != 0 {
                    let off_u = b.konst(*offset as u32);
                    let high = b.konst((*offset >> 31) as u32);
                    let blk = b.cur_block;
                    let off64 = b.m.emit(
                        blk,
                        Ty::U64,
                        SsaOp::PackU64 {
                            lo: off_u,
                            hi: high,
                        },
                    );
                    b.m.emit(blk, Ty::U64, SsaOp::AddU64(base, off64))
                } else {
                    base
                };
                let val = b.read_vgpr(*vdata);
                let cmp = matches!(op, AtomicOp::CmpSwap).then(|| b.read_vgpr(*vdata + 1));
                let prev = b.guarded_value(|b| {
                    let blk = b.cur_block;
                    b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::BdaAtomic {
                            op: *op,
                            addr,
                            val,
                            cmp,
                        },
                    )
                });
                if let Some(d) = dst {
                    b.write_vgpr(*d, prev);
                }
            }
            Inst::BufferAtomic {
                op,
                dst,
                vdata,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
            } => {
                let addr = b.build_mubuf_addr(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen);
                let val = b.read_vgpr(*vdata);
                let cmp = matches!(op, AtomicOp::CmpSwap).then(|| b.read_vgpr(*vdata + 1));
                let four = b.konst(4);
                let in_range =
                    b.mubuf_store_in_range(*srsrc, *vaddr, *soffset, *offset, *offen, *idxen, four);
                let prev = b.load_where(Some(in_range), |b| {
                    let blk = b.cur_block;
                    vec![b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::BdaAtomic {
                            op: *op,
                            addr,
                            val,
                            cmp,
                        },
                    )]
                })[0];
                if let Some(d) = dst {
                    b.write_vgpr(*d, prev);
                }
            }
            Inst::VInterp {
                dst,
                op,
                attr,
                chan,
            } => {
                if b.m.stage != Stage::Pixel {
                    return Err(LowerError::Unsupported {
                        pc: di.pc,
                        desc: "v_interp outside a pixel shader",
                    });
                }
                let flat = *op == InterpOp::Mov;
                let (mapped_loc, mapped_chan) = b.input_place(*attr, *chan);
                if b.half_attrs >> (attr & 63) & 1 != 0 {
                    // Both halves of the provoking vertex's dword.
                    b.m.inputs.entry(mapped_loc).or_insert(true);
                    let v = b.m.emit(
                        blk,
                        Ty::U32,
                        SsaOp::StageInput(StageInput::AttrVertex {
                            loc: mapped_loc,
                            chan: mapped_chan,
                            vertex: 0,
                        }),
                    );
                    b.write_vgpr(*dst, v);
                    return Ok(());
                }
                // When a location is read both flat (`v_interp_mov_f32`) and
                // interpolated (`v_interp_p1`/`p2`), keep it smooth (interpolated):
                // Vulkan forbids conflicting `Flat` vs smooth decorations on the
                // same `Location`, and constant-across-triangle values still
                // interpolate to the exact flat value.
                b.m.inputs
                    .entry(mapped_loc)
                    .and_modify(|prev| *prev &= flat)
                    .or_insert(flat);
                // p1 then p2 build the interpolated value; both write it whole.
                let v = b.m.emit(
                    blk,
                    Ty::U32,
                    SsaOp::StageInput(StageInput::Attr {
                        loc: mapped_loc,
                        chan: mapped_chan,
                        flat,
                    }),
                );
                b.write_vgpr(*dst, v);
            }
            Inst::Exp {
                target,
                en,
                vsrc,
                done,
                compr,
                vm: _,
            } => {
                // RDNA2 pixel discard: lanes outside `EXEC` at a `done` export (including
                // `exp null ... Vm done`) are demoted to helper invocations. Do NOT
                // demote on `vm` alone: RDNA2 sets `vm` on intermediate MRT exports too.
                if b.m.stage == Stage::Pixel && *done && !b.exec_is_all_true {
                    let cond = b.exec_lane;
                    let blk = b.cur_block;
                    b.m.emit(blk, Ty::U32, SsaOp::DemoteIfNot(cond));
                }
                // `mrtz` (target 8) can carry Depth (`en & 1`), Stencil (`en & 2`),
                // and/or SampleMask/SV_Coverage (`en & 4`) in the same instruction.
                if b.m.stage == Stage::Pixel && *target == 8 {
                    let zero = b.konst(0);
                    if *en & 1 != 0 {
                        let d = if *compr {
                            let packed = b.read_vgpr(vsrc[0]);
                            let blk = b.cur_block;
                            let f = b.m.emit(blk, Ty::F32, SsaOp::HalfToF32(packed));
                            b.as_u32(f)
                        } else {
                            b.read_vgpr(vsrc[0])
                        };
                        let blk = b.cur_block;
                        b.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::Export {
                                target: ExportTarget::Depth,
                                values: [d, zero, zero, zero],
                            },
                        );
                    }
                    if *en & 4 != 0 {
                        let mask = if *compr {
                            b.read_vgpr(vsrc[1])
                        } else {
                            b.read_vgpr(vsrc[2])
                        };
                        let blk = b.cur_block;
                        b.m.emit(
                            blk,
                            Ty::U32,
                            SsaOp::Export {
                                target: ExportTarget::SampleMask,
                                values: [mask, zero, zero, zero],
                            },
                        );
                    }
                } else {
                    let t = match (b.m.stage, *target) {
                        (Stage::Pixel, t @ 0..=7) => Some(ExportTarget::Mrt(t)),
                        (Stage::Pixel, 8) => Some(ExportTarget::Depth),
                        (Stage::Vertex | Stage::Geometry | Stage::TessEval | Stage::Mesh, 12) => {
                            Some(ExportTarget::Position)
                        }
                        (
                            Stage::Vertex | Stage::Geometry | Stage::TessEval | Stage::Mesh,
                            t @ 32..=63,
                        ) => {
                            let raw_param = t - 32;
                            let mapped =
                                b.m.stage_config
                                    .sig_registers
                                    .iter()
                                    .find(|r| r.param_index == raw_param)
                                    .map(|r| r.location as u8)
                                    .unwrap_or(raw_param);
                            Some(ExportTarget::Param(mapped))
                        }
                        (Stage::Mesh, 20) => Some(ExportTarget::Primitive),
                        // null, and pos1..3 (misc vector / clip distances), have no effect here.
                        (Stage::Pixel, 9)
                        | (
                            Stage::Vertex | Stage::Geometry | Stage::TessEval | Stage::Mesh,
                            13..=15,
                        ) => None,
                        (Stage::Compute | Stage::Task, _) => {
                            return Err(LowerError::Unsupported {
                                pc: di.pc,
                                desc: "EXP in a compute shader",
                            });
                        }
                        _ => {
                            return Err(LowerError::Unsupported {
                                pc: di.pc,
                                desc: "EXP target this stage has no output for",
                            });
                        }
                    };
                    if let Some(target) = t {
                        let mut values = [ValueId(0); 4];
                        for v in values.iter_mut() {
                            *v = b.konst(0);
                        }
                        if *compr {
                            // Two VGPRs of packed halves: (x, y) and (z, w).
                            for pair in 0..2 {
                                if *en & (0b11 << (pair * 2)) == 0 {
                                    continue;
                                }
                                let packed = b.read_vgpr(vsrc[pair]);
                                let sixteen = b.konst(16);
                                let blk = b.cur_block;
                                let high = b.m.emit(blk, Ty::U32, SsaOp::LshrU32(packed, sixteen));
                                for (k, half) in [packed, high].into_iter().enumerate() {
                                    let blk = b.cur_block;
                                    let f = b.m.emit(blk, Ty::F32, SsaOp::HalfToF32(half));
                                    values[pair * 2 + k] = b.as_u32(f);
                                }
                            }
                        } else {
                            for k in 0..4 {
                                if *en & (1 << k) != 0 {
                                    values[k] = b.read_vgpr(vsrc[k]);
                                }
                            }
                        }
                        // (An integer has no NaN. Export n of a program that
                        // skips targets is not target n's.)
                        let kinds = opts.ps_output_kinds;
                        let sparse = {
                            let m = opts.ps_cb_shader_mask;
                            let on = (0..8)
                                .fold(0u32, |s, k| s | u32::from(m >> (4 * k) & 0xf != 0) << k);
                            on & (on + 1) != 0
                        };
                        if let ExportTarget::Mrt(n) = target
                            && (kinds == 0 || (!sparse && kinds >> (2 * n) & 3 == 0))
                        {
                            values = values.map(|v| b.nan_to_zero_bits(v));
                        }
                        let export = |b: &mut Builder| {
                            let blk = b.cur_block;
                            b.m.emit(blk, Ty::U32, SsaOp::Export { target, values });
                        };
                        // A mesh program's lanes past its counts run on with
                        // EXEC clear and export nothing on the console. The
                        // emulation stores each export, so an unguarded one
                        // wrote old register values as a primitive's indices:
                        // triangles stretched between unrelated vertices.
                        if b.m.stage == Stage::Mesh {
                            b.guarded(export);
                        } else {
                            export(b);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// State-machine CFG fallback wired to [`crate::structurizer`] for irreducible
/// multi-entry cycles or multi-back-edge loops that cannot be lowered as single-header
/// natural loops. Emits a SPIR-V 1.6-legal `OpLoopMerge` + `OpSwitch` state dispatcher
/// and lowers all ALU/memory/LDS/image/export instructions inside each state block.
fn ensure_local_slot(
    m: &mut SsaModule,
    local_slots: &mut HashMap<LoopReg, u32>,
    r: LoopReg,
) -> u32 {
    if let Some(&slot) = local_slots.get(&r) {
        return slot;
    }
    let init_val = match r {
        LoopReg::S(idx) if idx < 32 => m.emit(0, Ty::U32, SsaOp::PushConstSgpr(idx)),
        LoopReg::S(_) | LoopReg::V(_) => m.emit(0, Ty::U32, SsaOp::ConstU32(0)),
        LoopReg::Mask(_) | LoopReg::Exec => m.emit(0, Ty::Bool, SsaOp::ConstBool(true)),
        LoopReg::Vcc | LoopReg::Scc => m.emit(0, Ty::Bool, SsaOp::ConstBool(false)),
    };
    let slot = m.local_vars.len() as u32;
    m.local_vars.push(Builder::reg_ty(r));
    m.emit(
        0,
        Ty::U32,
        SsaOp::LocalStore {
            slot,
            val: init_val,
        },
    );
    local_slots.insert(r, slot);
    slot
}

fn build_ssa_state_machine(
    program: &[DecodedInst],
    wave: &WaveAnalysis,
    workgroup_size: [u32; 3],
    opts: &BuildOptions,
    plans: ProgramPlans,
) -> Result<SsaModule, LowerError> {
    use crate::structurizer::CfgBlock;

    if program.is_empty() {
        return Ok(SsaModule::new(workgroup_size));
    }

    // 1. Identify basic block leader PCs.
    let mut leaders = BTreeSet::new();
    leaders.insert(program[0].pc);
    for (i, di) in program.iter().enumerate() {
        if let Some(target) = is_branch(&di.inst) {
            leaders.insert(target);
            if let Some(next) = program.get(i + 1) {
                leaders.insert(next.pc);
            }
        } else if matches!(di.inst, Inst::SEndpgm) {
            if let Some(next) = program.get(i + 1) {
                leaders.insert(next.pc);
            }
        }
    }
    let leader_pcs: Vec<usize> = leaders.into_iter().collect();
    let pc_to_state: HashMap<usize, usize> = leader_pcs
        .iter()
        .enumerate()
        .map(|(idx, &pc)| (pc, idx))
        .collect();

    // 2. Partition instructions into basic blocks and build CfgBlock list for structurizer.
    let mut bb_insts: Vec<Vec<&DecodedInst>> = vec![Vec::new(); leader_pcs.len()];
    let mut cur_state = 0usize;
    for di in program {
        if let Some(&s) = pc_to_state.get(&di.pc) {
            cur_state = s;
        }
        bb_insts[cur_state].push(di);
    }

    let mut cfg_blocks = Vec::with_capacity(leader_pcs.len());
    for (s, insts) in bb_insts.iter().enumerate() {
        let mut succs = Vec::new();
        if let Some(last) = insts.last() {
            match &last.inst {
                Inst::SEndpgm => {}
                Inst::SBranch { target_dw } => {
                    if let Some(&t) = pc_to_state.get(target_dw) {
                        succs.push(t);
                    }
                }
                other if is_branch(other).is_some() => {
                    let target_dw = is_branch(other).unwrap();
                    if let Some(&t) = pc_to_state.get(&target_dw) {
                        succs.push(t);
                    }
                    if s + 1 < leader_pcs.len() {
                        succs.push(s + 1);
                    }
                }
                _ => {
                    if s + 1 < leader_pcs.len() {
                        succs.push(s + 1);
                    }
                }
            }
        }
        cfg_blocks.push(CfgBlock {
            id: s,
            successors: succs,
        });
    }

    // Guard-tail analysis preserves post-loop epilogue blocks when exitless
    // loops exist. (The structured tree itself is not used here: on a
    // title's largest shaders building it took seconds.)
    let guard_analysis = crate::structurizer::analyze_guard_tail(&cfg_blocks, 0);
    let guard_tail_entry = guard_analysis.guard_tail.first().copied();
    let guard_limit: u32 = crate::envx::var("STRATA_LOOP_GUARD_LIMIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1_000_000);

    // 3. Emit a SPIR-V 1.6 structured state-machine loop with fixed-point register phi discovery:
    //    entry(0) -> header -> switch(state) -> state_blocks -> switch_merge -> latch -> header / exit
    let timing = crate::envx::shader_timing_enabled();
    let image_slots = plans.image_slots;
    let const_words = plans.const_words;
    let code_table = plans.code_table;
    let mode_prefix_end = plans.mode_prefix_end;
    if timing {
        eprintln!(
            "[shader-timing]   ssa:sm_plan: reused (blocks={})",
            leader_pcs.len()
        );
    }
    let mut extra_regs: BTreeSet<LoopReg> = BTreeSet::new();
    let use_locals = leader_pcs.len() >= 128;
    for pass in 0..6 {
        let t_pass = std::time::Instant::now();
        let mut b = Builder::new_for_stage(
            workgroup_size,
            opts,
            HashMap::default(),
            HashMap::default(),
            image_slots.clone(),
        );
        b.seed_system_registers(opts, wave);
        b.m.require_full_quads = opts.require_full_quads && opts.stage == Stage::Pixel;
        b.const_words = const_words.clone();
        b.code_table = code_table.clone();
        b.half_attrs = half_attrs(program);
        b.mode_prefix_end = mode_prefix_end;
        let _ = (timing, pass, t_pass);

        let exit_sentinel = leader_pcs.len() as u32;
        let c_init_state = b.m.emit(0, Ty::U32, SsaOp::ConstU32(0));
        let c_exit_state = b.m.emit(0, Ty::U32, SsaOp::ConstU32(exit_sentinel));

        let header_blk = b.m.new_block();
        let switch_blk = b.m.new_block();
        let switch_merge_blk = b.m.new_block();
        let latch_blk = b.m.new_block();
        let exit_blk = b.m.new_block();

        b.m.blocks[0].term = Terminator::Branch(header_blk);
        b.m.blocks[header_blk].term = Terminator::Loop {
            cond: None,
            body: switch_blk,
            merge: exit_blk,
            continue_block: latch_blk,
        };

        if use_locals {
            let mut regs = b.known_regs();
            regs.extend(extra_regs.iter().copied());
            let state_slot = b.m.local_vars.len() as u32;
            b.m.local_vars.push(Ty::U32);
            b.m.emit(
                0,
                Ty::U32,
                SsaOp::LocalStore {
                    slot: state_slot,
                    val: c_init_state,
                },
            );
            let iter_slot = guard_tail_entry.map(|_| {
                let s = b.m.local_vars.len() as u32;
                b.m.local_vars.push(Ty::U32);
                let c_zero = b.m.emit(0, Ty::U32, SsaOp::ConstU32(0));
                b.m.emit(
                    0,
                    Ty::U32,
                    SsaOp::LocalStore {
                        slot: s,
                        val: c_zero,
                    },
                );
                s
            });
            let mut reg_slots: HashMap<LoopReg, u32> =
                HashMap::with_capacity_and_hasher(regs.len(), Default::default());
            b.settle_masks(&regs);
            for &r in &regs {
                let init_val = b.reg_value(r);
                let slot = b.m.local_vars.len() as u32;
                b.m.local_vars.push(Builder::reg_ty(r));
                b.m.emit(
                    0,
                    Ty::U32,
                    SsaOp::LocalStore {
                        slot,
                        val: init_val,
                    },
                );
                reg_slots.insert(r, slot);
            }
            b.local_slots = reg_slots;
            let state_val =
                b.m.emit(header_blk, Ty::U32, SsaOp::LocalLoad { slot: state_slot });

            let default_exit_blk = b.m.new_block();
            b.m.emit(
                default_exit_blk,
                Ty::U32,
                SsaOp::LocalStore {
                    slot: state_slot,
                    val: c_exit_state,
                },
            );
            b.m.blocks[default_exit_blk].term = Terminator::Branch(switch_merge_blk);

            let mut targets = Vec::with_capacity(leader_pcs.len());
            let mut newly_discovered: BTreeSet<LoopReg> = BTreeSet::new();

            for (s, insts) in bb_insts.iter().enumerate() {
                let sblk = b.m.new_block();
                targets.push((s as u32, sblk));
                b.cur_block = sblk;
                b.exec_is_all_true = false;
                b.vcc_ballot64 = None;
                b.vgpr.clear();
                b.sgpr.clear();
                b.mask_lanes.clear();
                b.local_loaded.clear();
                b.local_entry_blk = Some(sblk);
                b.exec_lane = b
                    .load_local_reg(LoopReg::Exec)
                    .expect("Exec slot registered");
                b.vcc_lane = b.load_local_reg(LoopReg::Vcc).expect("Vcc slot registered");
                b.scc = b.load_local_reg(LoopReg::Scc).expect("Scc slot registered");

                for di in insts {
                    if is_branch(&di.inst).is_none() && !matches!(di.inst, Inst::SEndpgm) {
                        b.lower_non_branch_inst(di, wave, opts)?;
                    }
                }
                if let Some(last) = insts.last()
                    && matches!(last.inst, Inst::SEndpgm)
                {
                    b.lower_non_branch_inst(last, wave, opts)?;
                }

                let end_blk = b.cur_block;
                let next_state = match insts.last().map(|d| &d.inst) {
                    Some(Inst::SEndpgm) => c_exit_state,
                    Some(Inst::SBranch { target_dw }) => {
                        let target_s = pc_to_state
                            .get(target_dw)
                            .copied()
                            .map_or(exit_sentinel, |id| id as u32);
                        b.m.emit(end_blk, Ty::U32, SsaOp::ConstU32(target_s))
                    }
                    Some(other) if is_branch(other).is_some() => {
                        let target_dw = is_branch(other).unwrap();
                        let taken_s = pc_to_state
                            .get(&target_dw)
                            .copied()
                            .map_or(exit_sentinel, |id| id as u32);
                        let fall_s = if s + 1 < leader_pcs.len() {
                            (s + 1) as u32
                        } else {
                            exit_sentinel
                        };
                        let c_taken = b.m.emit(end_blk, Ty::U32, SsaOp::ConstU32(taken_s));
                        let c_fall = b.m.emit(end_blk, Ty::U32, SsaOp::ConstU32(fall_s));
                        let fall_cond = match other {
                            Inst::SCBranchExecz { .. } | Inst::SCBranchExecnz { .. } => {
                                let any = b.m.emit(end_blk, Ty::Bool, SsaOp::WaveAny(b.exec_lane));
                                if matches!(other, Inst::SCBranchExecz { .. }) {
                                    any
                                } else {
                                    b.m.emit(end_blk, Ty::Bool, SsaOp::LogicalNot(any))
                                }
                            }
                            _ => b.fallthrough_cond(other).unwrap_or_else(|| {
                                b.m.emit(end_blk, Ty::Bool, SsaOp::ConstBool(true))
                            }),
                        };
                        b.m.emit(
                            end_blk,
                            Ty::U32,
                            SsaOp::SelectU32 {
                                cond: fall_cond,
                                t: c_fall,
                                f: c_taken,
                            },
                        )
                    }
                    _ => {
                        let fall_s = if s + 1 < leader_pcs.len() {
                            (s + 1) as u32
                        } else {
                            exit_sentinel
                        };
                        b.m.emit(end_blk, Ty::U32, SsaOp::ConstU32(fall_s))
                    }
                };

                // A pair written as a number this state (`s_cselect_b64`) is
                // the lanes' mask too: later states load the mask's slot. A
                // wave32 mask is one register: a write to the next one leaves
                // it alone. (Remade from its number, the title's lighting gave
                // half a wave the other half's EXEC: tiles without their lamps.)
                let halves = if b.m.stage_config.console_wave == 32 {
                    1
                } else {
                    2
                };
                let renumbered: Vec<u8> = b
                    .local_slots
                    .keys()
                    .filter_map(|r| match *r {
                        LoopReg::Mask(s) if !b.mask_lanes.contains_key(&s) => Some(s),
                        _ => None,
                    })
                    .filter(|&s| {
                        [s, s.wrapping_add(1)][..halves].iter().any(|i| {
                            b.sgpr
                                .get(i)
                                .is_some_and(|v| b.local_loaded.get(&LoopReg::S(*i)) != Some(v))
                        })
                    })
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                for s in renumbered {
                    let lane = b.lane_of_number(s);
                    b.mask_lanes.insert(s, lane);
                }

                let final_blk = b.cur_block;
                b.local_entry_blk = None;
                let mut flush_reg = |r: LoopReg, v: ValueId| {
                    if b.local_loaded.get(&r) != Some(&v) {
                        match r {
                            LoopReg::S(_) | LoopReg::V(_) => {
                                let slot = ensure_local_slot(&mut b.m, &mut b.local_slots, r);
                                b.m.emit(final_blk, Ty::U32, SsaOp::LocalStore { slot, val: v });
                            }
                            _ => {
                                if let Some(&slot) = b.local_slots.get(&r) {
                                    b.m.emit(
                                        final_blk,
                                        Ty::U32,
                                        SsaOp::LocalStore { slot, val: v },
                                    );
                                } else {
                                    newly_discovered.insert(r);
                                }
                            }
                        }
                    }
                };
                for (&r, &v) in &b.vgpr {
                    flush_reg(LoopReg::V(r), v);
                }
                for (&r, &v) in &b.sgpr {
                    flush_reg(LoopReg::S(r), v);
                }
                for (&r, &v) in &b.mask_lanes {
                    flush_reg(LoopReg::Mask(r), v);
                }
                flush_reg(LoopReg::Exec, b.exec_lane);
                flush_reg(LoopReg::Vcc, b.vcc_lane);
                flush_reg(LoopReg::Scc, b.scc);
                b.m.emit(
                    final_blk,
                    Ty::U32,
                    SsaOp::LocalStore {
                        slot: state_slot,
                        val: next_state,
                    },
                );
                b.m.blocks[final_blk].term = Terminator::Branch(switch_merge_blk);
            }

            if timing {
                eprintln!(
                    "[shader-timing]   ssa:sm_pass[{pass}] (locals): {:.2}s (slots={}, new={})",
                    t_pass.elapsed().as_secs_f64(),
                    b.local_slots.len(),
                    newly_discovered.len()
                );
            }

            b.m.blocks[switch_blk].term = Terminator::Switch {
                selector: state_val,
                default: default_exit_blk,
                targets,
                merge_block: switch_merge_blk,
            };
            b.m.blocks[switch_merge_blk].term = Terminator::Branch(latch_blk);

            let loaded_next =
                b.m.emit(latch_blk, Ty::U32, SsaOp::LocalLoad { slot: state_slot });
            let latched_next_state =
                if let (Some(tail_state), Some(iter_s)) = (guard_tail_entry, iter_slot) {
                    let c_one = b.m.emit(0, Ty::U32, SsaOp::ConstU32(1));
                    let c_limit = b.m.emit(0, Ty::U32, SsaOp::ConstU32(guard_limit));
                    let c_tail = b.m.emit(0, Ty::U32, SsaOp::ConstU32(tail_state as u32));
                    let cur_iter =
                        b.m.emit(latch_blk, Ty::U32, SsaOp::LocalLoad { slot: iter_s });
                    let next_iter = b.m.emit(latch_blk, Ty::U32, SsaOp::AddU32(cur_iter, c_one));
                    b.m.emit(
                        latch_blk,
                        Ty::U32,
                        SsaOp::LocalStore {
                            slot: iter_s,
                            val: next_iter,
                        },
                    );
                    let hit_guard = b.m.emit(
                        latch_blk,
                        Ty::Bool,
                        SsaOp::Cmp {
                            op: CmpOp::Ge,
                            ty: CmpType::U32,
                            a: next_iter,
                            b: c_limit,
                        },
                    );
                    let sel = b.m.emit(
                        latch_blk,
                        Ty::U32,
                        SsaOp::SelectU32 {
                            cond: hit_guard,
                            t: c_tail,
                            f: loaded_next,
                        },
                    );
                    b.m.emit(
                        latch_blk,
                        Ty::U32,
                        SsaOp::LocalStore {
                            slot: state_slot,
                            val: sel,
                        },
                    );
                    sel
                } else {
                    loaded_next
                };
            let is_back_edge = b.m.emit(
                latch_blk,
                Ty::Bool,
                SsaOp::Cmp {
                    op: CmpOp::Le,
                    ty: CmpType::U32,
                    a: latched_next_state,
                    b: state_val,
                },
            );
            b.m.state_machine_back_edge = Some((latch_blk, is_back_edge));
            let keep_going = b.m.emit(
                latch_blk,
                Ty::Bool,
                SsaOp::Cmp {
                    op: CmpOp::Ne,
                    ty: CmpType::U32,
                    a: latched_next_state,
                    b: c_exit_state,
                },
            );
            b.m.blocks[latch_blk].term = Terminator::BackEdge {
                cond: Some(keep_going),
                header: header_blk,
                exit: exit_blk,
            };
            b.m.blocks[exit_blk].term = Terminator::Return;

            if newly_discovered.is_empty() {
                b.m.spill_dwords = b.spill_frame.total_dwords();
                b.m.spill_backing = b.spill_frame.choose_backing();
                b.m.ray_query_loops = crate::rayquery::find_ray_loops(program)
                    .iter()
                    .filter(|l| l.liftable)
                    .count();
                return Ok(b.m);
            }
            extra_regs.extend(newly_discovered);
            continue;
        }

        // Header state phi (incoming from entry=0 and latch_blk).
        let state_phi = b.m.emit(
            header_blk,
            Ty::U32,
            SsaOp::Phi {
                incoming: vec![(0, c_init_state), (latch_blk, c_exit_state)],
            },
        );
        // Optional iteration-budget counter phi when a guard_tail epilogue exists.
        let iter_phi = guard_tail_entry.map(|_| {
            let c_zero = b.m.emit(0, Ty::U32, SsaOp::ConstU32(0));
            b.m.emit(
                header_blk,
                Ty::U32,
                SsaOp::Phi {
                    incoming: vec![(0, c_zero), (latch_blk, c_zero)],
                },
            )
        });

        // Header register phis for every live/discovered register.
        let mut regs = b.known_regs();
        regs.extend(extra_regs.iter().copied());
        let mut header_phis: Vec<(LoopReg, ValueId)> = Vec::with_capacity(regs.len());
        b.settle_masks(&regs);
        for &r in &regs {
            let init_val = b.reg_value(r);
            let phi = b.m.emit(
                header_blk,
                Builder::reg_ty(r),
                SsaOp::Phi {
                    incoming: vec![(0, init_val), (latch_blk, init_val)],
                },
            );
            header_phis.push((r, phi));
        }

        let mut targets = Vec::with_capacity(leader_pcs.len());
        let mut merge_state_incomings = Vec::with_capacity(leader_pcs.len() + 1);
        let mut merge_reg_incomings: Vec<Vec<(usize, ValueId)>> =
            vec![Vec::with_capacity(leader_pcs.len() + 1); header_phis.len()];
        let mut newly_discovered: BTreeSet<LoopReg> = BTreeSet::new();

        for (s, insts) in bb_insts.iter().enumerate() {
            let sblk = b.m.new_block();
            targets.push((s as u32, sblk));
            b.cur_block = sblk;
            b.exec_is_all_true = false;
            b.vcc_ballot64 = None;
            for &(r, phi) in &header_phis {
                b.set_reg(r, phi);
            }

            // Lower all non-branch instructions inside this basic block.
            for di in insts {
                if is_branch(&di.inst).is_none() && !matches!(di.inst, Inst::SEndpgm) {
                    b.lower_non_branch_inst(di, wave, opts)?;
                }
            }
            if let Some(last) = insts.last()
                && matches!(last.inst, Inst::SEndpgm)
            {
                b.lower_non_branch_inst(last, wave, opts)?;
            }

            let end_blk = b.cur_block;
            let next_state = match insts.last().map(|d| &d.inst) {
                Some(Inst::SEndpgm) => c_exit_state,
                Some(Inst::SBranch { target_dw }) => {
                    let target_s = pc_to_state
                        .get(target_dw)
                        .copied()
                        .map_or(exit_sentinel, |id| id as u32);
                    b.m.emit(end_blk, Ty::U32, SsaOp::ConstU32(target_s))
                }
                Some(other) if is_branch(other).is_some() => {
                    let target_dw = is_branch(other).unwrap();
                    let taken_s = pc_to_state
                        .get(&target_dw)
                        .copied()
                        .map_or(exit_sentinel, |id| id as u32);
                    let fall_s = if s + 1 < leader_pcs.len() {
                        (s + 1) as u32
                    } else {
                        exit_sentinel
                    };
                    let c_taken = b.m.emit(end_blk, Ty::U32, SsaOp::ConstU32(taken_s));
                    let c_fall = b.m.emit(end_blk, Ty::U32, SsaOp::ConstU32(fall_s));
                    // The console takes an EXEC branch for the whole wave
                    // (no lane left in EXEC). Testing that here, rather than
                    // the lane's own bit, keeps every lane of the subgroup in
                    // one state: instructions are already masked by EXEC, so
                    // lanes outside it change nothing, and barriers and
                    // cross-lane operations stay in uniform control flow.
                    let fall_cond = match other {
                        Inst::SCBranchExecz { .. } | Inst::SCBranchExecnz { .. } => {
                            let any = b.m.emit(end_blk, Ty::Bool, SsaOp::WaveAny(b.exec_lane));
                            if matches!(other, Inst::SCBranchExecz { .. }) {
                                any
                            } else {
                                b.m.emit(end_blk, Ty::Bool, SsaOp::LogicalNot(any))
                            }
                        }
                        _ => b
                            .fallthrough_cond(other)
                            .unwrap_or_else(|| b.m.emit(end_blk, Ty::Bool, SsaOp::ConstBool(true))),
                    };
                    b.m.emit(
                        end_blk,
                        Ty::U32,
                        SsaOp::SelectU32 {
                            cond: fall_cond,
                            t: c_fall,
                            f: c_taken,
                        },
                    )
                }
                _ => {
                    let fall_s = if s + 1 < leader_pcs.len() {
                        (s + 1) as u32
                    } else {
                        exit_sentinel
                    };
                    b.m.emit(end_blk, Ty::U32, SsaOp::ConstU32(fall_s))
                }
            };

            let final_blk = b.cur_block;
            b.m.blocks[final_blk].term = Terminator::Branch(switch_merge_blk);
            merge_state_incomings.push((final_blk, next_state));
            for (idx, &(r, _)) in header_phis.iter().enumerate() {
                let val = b.reg_value(r);
                merge_reg_incomings[idx].push((final_blk, val));
            }
            // `mask_lanes` can have entries removed when an SGPR is overwritten
            // by a non-mask value, so record any newly-seen mask lanes per block
            // (tiny map, zero allocation). `sgpr`/`vgpr` only grow, so they are
            // harvested once after the loop.
            for &r in b.mask_lanes.keys() {
                let reg = LoopReg::Mask(r);
                if !regs.contains(&reg) {
                    newly_discovered.insert(reg);
                }
            }
        }
        for r in b.known_regs() {
            if !regs.contains(&r) {
                newly_discovered.insert(r);
            }
        }
        if timing {
            eprintln!(
                "[shader-timing]   ssa:sm_pass[{pass}]: {:.2}s (phis={}, new={})",
                t_pass.elapsed().as_secs_f64(),
                header_phis.len(),
                newly_discovered.len()
            );
        }

        b.m.blocks[switch_blk].term = Terminator::Switch {
            selector: state_phi,
            default: switch_merge_blk,
            targets,
            merge_block: switch_merge_blk,
        };

        // Switch merge block (strictly inside the loop construct) merges next_state
        // and all carried registers from all state blocks + default switch fallthrough.
        merge_state_incomings.push((switch_blk, c_exit_state));
        let next_state_phi = b.m.emit(
            switch_merge_blk,
            Ty::U32,
            SsaOp::Phi {
                incoming: merge_state_incomings,
            },
        );
        let mut merge_reg_phis = Vec::with_capacity(header_phis.len());
        for (idx, &(r, hphi)) in header_phis.iter().enumerate() {
            let mut inc = std::mem::take(&mut merge_reg_incomings[idx]);
            inc.push((switch_blk, hphi));
            let mphi = b.m.emit(
                switch_merge_blk,
                Builder::reg_ty(r),
                SsaOp::Phi { incoming: inc },
            );
            merge_reg_phis.push((hphi, mphi));
        }
        b.m.blocks[switch_merge_blk].term = Terminator::Branch(latch_blk);

        // If a guard_tail exists, bound loop iterations and route to guard_tail[0] on budget exhaustion.
        let latched_next_state =
            if let (Some(tail_state), Some(iter_id)) = (guard_tail_entry, iter_phi) {
                let c_one = b.m.emit(0, Ty::U32, SsaOp::ConstU32(1));
                let c_limit = b.m.emit(0, Ty::U32, SsaOp::ConstU32(guard_limit));
                let c_tail = b.m.emit(0, Ty::U32, SsaOp::ConstU32(tail_state as u32));
                let next_iter = b.m.emit(latch_blk, Ty::U32, SsaOp::AddU32(iter_id, c_one));
                if let Some(inst) = b.m.blocks[header_blk]
                    .insts
                    .iter_mut()
                    .find(|i| i.id == iter_id)
                    && let SsaOp::Phi { incoming } = &mut inst.op
                {
                    incoming[1].1 = next_iter;
                }
                let hit_guard = b.m.emit(
                    latch_blk,
                    Ty::Bool,
                    SsaOp::Cmp {
                        op: CmpOp::Ge,
                        ty: CmpType::U32,
                        a: next_iter,
                        b: c_limit,
                    },
                );
                b.m.emit(
                    latch_blk,
                    Ty::U32,
                    SsaOp::SelectU32 {
                        cond: hit_guard,
                        t: c_tail,
                        f: next_state_phi,
                    },
                )
            } else {
                next_state_phi
            };

        // Patch header's state_phi and register phis' latch incoming values.
        if let SsaOp::Phi { incoming } = &mut b.m.blocks[header_blk].insts[0].op {
            incoming[1].1 = latched_next_state;
        }
        let header_phi_idx: HashMap<ValueId, usize> = b.m.blocks[header_blk]
            .insts
            .iter()
            .enumerate()
            .map(|(i, inst)| (inst.id, i))
            .collect();
        for (hphi, mphi) in merge_reg_phis {
            if let Some(&ii) = header_phi_idx.get(&hphi)
                && let SsaOp::Phi { incoming } = &mut b.m.blocks[header_blk].insts[ii].op
            {
                incoming[1].1 = mphi;
            }
        }

        let is_back_edge = b.m.emit(
            latch_blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Le,
                ty: CmpType::U32,
                a: latched_next_state,
                b: state_phi,
            },
        );
        b.m.state_machine_back_edge = Some((latch_blk, is_back_edge));
        let keep_going = b.m.emit(
            latch_blk,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Ne,
                ty: CmpType::U32,
                a: latched_next_state,
                b: c_exit_state,
            },
        );
        b.m.blocks[latch_blk].term = Terminator::BackEdge {
            cond: Some(keep_going),
            header: header_blk,
            exit: exit_blk,
        };
        b.m.blocks[exit_blk].term = Terminator::Return;

        if newly_discovered.is_empty() {
            b.m.spill_dwords = b.spill_frame.total_dwords();
            b.m.spill_backing = b.spill_frame.choose_backing();
            b.m.ray_query_loops = crate::rayquery::find_ray_loops(program)
                .iter()
                .filter(|l| l.liftable)
                .count();
            return Ok(b.m);
        }
        extra_regs.extend(newly_discovered);
    }

    Err(LowerError::Unsupported {
        pc: 0,
        desc: "state-machine registers did not settle",
    })
}

#[cfg(test)]
mod halves_only_tests {
    use super::*;

    #[test]
    fn halves_only_traces_phi_and_half_to_f32() {
        let mut m = SsaModule::new([1, 1, 1]);
        let s0 = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(0));
        let s1 = m.emit(0, Ty::U32, SsaOp::PushConstSgpr(1));
        let c_mask = m.emit(0, Ty::U32, SsaOp::ConstU32(0xFFFF));
        let c_one = m.emit(0, Ty::U32, SsaOp::ConstU32(1));

        // Slot 0 flows through Phi -> ExtractLane -> HalfToF32 & AndU32(0xFFFF): half-only!
        let phi0 = m.emit(
            0,
            Ty::U32,
            SsaOp::Phi {
                incoming: vec![(0, s0)],
            },
        );
        let ext0 = m.emit(0, Ty::U32, SsaOp::ExtractLane(phi0, 0));
        let _ = m.emit(0, Ty::F32, SsaOp::HalfToF32(ext0));
        let _ = m.emit(0, Ty::U32, SsaOp::AndU32(ext0, c_mask));

        // Slot 1 flows through Phi -> AddU32 (full 32-bit use): NOT half-only!
        let phi1 = m.emit(
            0,
            Ty::U32,
            SsaOp::Phi {
                incoming: vec![(0, s1)],
            },
        );
        let _ = m.emit(0, Ty::U32, SsaOp::AddU32(phi1, c_one));

        assert_eq!(analyze_halves_only(&m), vec![0]);
    }
}

#[cfg(test)]
mod region_merge_tests {
    use crate::rdna2::encode::*;

    /// SCC written only inside a skipped body and read after it: the merge
    /// needs a phi, or the SPIR-V uses a value that does not dominate the use
    /// (amdvlk crashed compiling such a module from a retail title).
    #[test]
    fn scc_written_in_a_skipped_body_is_merged() {
        let mut prog = vec![
            s_cmp_eq_u32(0, 1),
            s_cbranch_scc0(1),
            s_cmp_lt_u32(2, 3),
            s_cbranch_scc1(2),
        ];
        prog.extend_from_slice(&buffer_store_dword(1, 0, 4, 0));
        prog.push(s_endpgm());
        let compiled = crate::compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("translates");
        let path =
            std::env::temp_dir().join(format!("strata-region-merge-{}.spv", std::process::id()));
        let bytes: Vec<u8> = compiled
            .spirv
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        std::fs::write(&path, bytes).unwrap();
        let Ok(out) = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output()
        else {
            return; // no validator on this machine
        };
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[cfg(test)]
mod mask_b32_tests {
    use super::*;
    use crate::rdna2::{DecodedInst, Inst, Operand};

    fn at(pc: usize, inst: Inst) -> DecodedInst {
        DecodedInst {
            pc,
            len_dw: 1,
            inst,
        }
    }

    /// `s_or_b32 s0, vcc_lo, s0` and `s_xor_b32 s0, s0, -1` between a compare
    /// into `s0` and `s_and_saveexec_b32 s3, s0` (the title's AO blur, shader
    /// 3811b0734e389cd6, which hung the card): the saved-exec AND must see the
    /// OR and the NOT, not the compare alone.
    #[test]
    fn saveexec_sees_scalar_logic_on_a_mask() {
        let prog = vec![
            at(
                0,
                Inst::VCmp {
                    op: CmpOp::Lt,
                    ty: CmpType::U32,
                    dst: Some(0),
                    src0: Operand::InlineInt(1),
                    src1: Operand::Vgpr(0),
                },
            ),
            at(
                1,
                Inst::VCmp {
                    op: CmpOp::Eq,
                    ty: CmpType::U32,
                    dst: None,
                    src0: Operand::InlineInt(0),
                    src1: Operand::Vgpr(0),
                },
            ),
            at(
                2,
                Inst::SOrB32 {
                    dst: 0,
                    src0: Operand::VccLo,
                    src1: Operand::Sgpr(0),
                },
            ),
            at(
                3,
                Inst::SXorB32 {
                    dst: 0,
                    src0: Operand::Sgpr(0),
                    src1: Operand::InlineInt(-1),
                },
            ),
            at(
                4,
                Inst::SAndSaveExecB64 {
                    dst: 3,
                    src0: Operand::Sgpr(0),
                },
            ),
            at(5, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let m = build_ssa(&prog, &wave, [64, 1, 1]).expect("builds");
        let ops: Vec<&SsaOp> = m
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter().map(|i| &i.op))
            .collect();
        assert!(
            ops.iter().any(|o| matches!(o, SsaOp::LogicalOr(..))),
            "the OR of the masks is kept"
        );
        assert!(
            ops.iter().any(|o| matches!(o, SsaOp::LogicalNot(..))),
            "the NOT (xor -1) is kept"
        );
    }

    /// `image_gather4_l` reads the level it names: four fetches at the
    /// level (and a size query at it), not a core gather of level 0.
    #[test]
    fn gather_with_a_level_fetches_at_that_level() {
        let prog = vec![
            at(
                0,
                Inst::ImageSample {
                    dst: 4,
                    addr_vgpr: 0,
                    rsrc_sgpr: 8,
                    samp_sgpr: 16,
                    dmask: 1,
                    dim: 1,
                    mode: SampleMode::GatherLod,
                    offset: false,
                    clamp: false,
                    a16: false,
                    g16: false,
                    d16: false,
                },
            ),
            at(2, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let m = build_ssa(&prog, &wave, [64, 1, 1]).expect("builds");
        let ops: Vec<&SsaOp> = m
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter().map(|i| &i.op))
            .collect();
        let fetches = ops
            .iter()
            .filter(|o| matches!(o, SsaOp::ImageFetch { lod: Some(_), .. }))
            .count();
        assert_eq!(fetches, 4);
        assert!(
            ops.iter()
                .any(|o| matches!(o, SsaOp::ImageQuerySize { .. }))
        );
        assert!(!ops.iter().any(|o| matches!(o, SsaOp::ImageGather { .. })));
    }

    #[test]
    fn g16_sample_unpacks_16bit_derivatives_and_keeps_32bit_coords() {
        let prog = vec![
            at(
                0,
                Inst::ImageSample {
                    dst: 8,
                    addr_vgpr: 0,
                    rsrc_sgpr: 8,
                    samp_sgpr: 16,
                    dmask: 0xf,
                    dim: 1,
                    mode: SampleMode::Grad,
                    offset: false,
                    clamp: false,
                    a16: false,
                    g16: true,
                    d16: false,
                },
            ),
            at(2, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let m = build_ssa(&prog, &wave, [64, 1, 1]).expect("builds");
        let half_cnt = m
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i.op, SsaOp::HalfToF32(_)))
            .count();
        assert_eq!(half_cnt, 4, "2D grad has 2 ddx + 2 ddy f16 derivatives");
    }

    #[test]
    fn mrtz_depth_and_sample_mask_emit_valid_spirv() {
        let prog = vec![
            at(
                0,
                Inst::Exp {
                    target: 8,
                    en: 0x5,
                    vsrc: [0, 1, 2, 3],
                    done: true,
                    compr: false,
                    vm: false,
                },
            ),
            at(2, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let b_opts = BuildOptions {
            stage: Stage::Pixel,
            ..BuildOptions::default()
        };
        let m = build_ssa_with(&prog, &wave, [1, 1, 1], &b_opts).expect("builds ps");
        let exports: Vec<_> = m
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| match i.op {
                SsaOp::Export { target, .. } => Some(target),
                _ => None,
            })
            .collect();
        assert_eq!(exports, vec![ExportTarget::Depth, ExportTarget::SampleMask]);
        let words = crate::spirv::emit_spirv(&m);
        assert!(words.len() > 5);
        // Validate with spirv-val if present in PATH.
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
                "spirv-val rejected SampleMask shader: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn pixel_discard_emits_demote_to_helper_and_validates() {
        let prog = vec![
            at(
                0,
                Inst::VCmpx {
                    op: CmpOp::Gt,
                    ty: CmpType::F32,
                    src0: Operand::Vgpr(0),
                    src1: Operand::InlineFloat(0.0f32.to_bits()),
                },
            ),
            at(
                2,
                Inst::Exp {
                    target: 9,
                    en: 0x0,
                    vsrc: [0, 0, 0, 0],
                    done: true,
                    compr: false,
                    vm: true,
                },
            ),
            at(4, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let b_opts = BuildOptions {
            stage: Stage::Pixel,
            ..BuildOptions::default()
        };
        let m = build_ssa_with(&prog, &wave, [1, 1, 1], &b_opts).expect("builds ps");
        let words = crate::spirv::emit_spirv(&m);
        assert!(crate::push_scan::may_discard(&words));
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
                "spirv-val rejected pixel discard shader: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn forward_s_branch_if_else_stays_nested_and_validates() {
        // if (s0 == 0) { v0 = 1.0; } else { v0 = 2.0; }
        let prog = vec![
            at(
                0,
                Inst::SCmp {
                    op: CmpOp::Eq,
                    ty: CmpType::U32,
                    src0: Operand::Sgpr(0),
                    src1: Operand::InlineInt(0),
                },
            ),
            at(
                1,
                Inst::SCBranchScc {
                    on_one: false,
                    target_dw: 6,
                },
            ),
            at(
                2,
                Inst::VMovB32 {
                    dst: 0,
                    src0: Operand::InlineFloat(1.0f32.to_bits()),
                },
            ),
            at(4, Inst::SBranch { target_dw: 8 }),
            at(
                6,
                Inst::VMovB32 {
                    dst: 0,
                    src0: Operand::InlineFloat(2.0f32.to_bits()),
                },
            ),
            at(
                8,
                Inst::Exp {
                    target: 0,
                    en: 0x1,
                    vsrc: [0, 0, 0, 0],
                    done: true,
                    compr: false,
                    vm: false,
                },
            ),
            at(10, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let b_opts = BuildOptions {
            stage: Stage::Pixel,
            sig_registers: vec![crate::container::FssmSigRegister {
                param_index: 0,
                location: 2,
                component: 1,
            }],
            ..BuildOptions::default()
        };
        let m = build_ssa_with(&prog, &wave, [1, 1, 1], &b_opts).expect("builds if/else ps");
        let has = |f: fn(&Terminator) -> bool| m.blocks.iter().any(|b| f(&b.term));
        assert!(has(|t| matches!(t, Terminator::BranchCond { .. })));
        assert!(
            !has(|t| matches!(t, Terminator::Switch { .. } | Terminator::Loop { .. })),
            "an if/else must not become a state machine"
        );
        assert_eq!(m.stage_config.sig_registers.len(), 1);
        let words = crate::spirv::emit_spirv(&m);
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
                "spirv-val rejected if/else ps: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn negative_global_and_smem_offsets_are_sign_extended() {
        let prog = vec![
            at(
                0,
                Inst::SLoadDword {
                    dst: 4,
                    count: 1,
                    sbase: 0,
                    offset: -16,
                    soffset: None,
                },
            ),
            at(
                2,
                Inst::GlobalLoad {
                    dst: 0,
                    count: 1,
                    vaddr: 0,
                    saddr: Some(0),
                    offset: -8,
                },
            ),
            at(4, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let m = build_ssa(&prog, &wave, [64, 1, 1]).expect("builds");
        let consts: Vec<u32> = m
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| match i.op {
                SsaOp::ConstU32(v) => Some(v),
                _ => None,
            })
            .collect();
        assert!(consts.contains(&((-16i32) as u32)));
        assert!(consts.contains(&((-8i32) as u32)));
        assert!(
            consts.contains(&u32::MAX),
            "upper dword of sign-extended offset"
        );
    }

    #[test]
    fn build_ssa_once_preserves_sig_registers_and_sample_id_flag() {
        let prog = vec![
            at(
                0,
                Inst::VInterp {
                    dst: 0,
                    op: InterpOp::P1,
                    attr: 0,
                    chan: 0,
                },
            ),
            at(
                2,
                Inst::Exp {
                    target: 0,
                    en: 0x1,
                    vsrc: [0, 0, 0, 0],
                    done: true,
                    compr: false,
                    vm: false,
                },
            ),
            at(4, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let b_opts = BuildOptions {
            stage: Stage::Pixel,
            requests_sample_id: true,
            sig_registers: vec![crate::container::FssmSigRegister {
                param_index: 0,
                location: 3,
                component: 1,
            }],
            ..BuildOptions::default()
        };
        let m = build_ssa_with(&prog, &wave, [1, 1, 1], &b_opts).expect("builds");
        assert!(m.stage_config.requests_sample_id);
        assert_eq!(m.stage_config.sig_registers.len(), 1);
        assert!(
            m.blocks.iter().flat_map(|b| &b.insts).any(|i| i.op
                == SsaOp::StageInput(StageInput::Attr {
                    loc: 3,
                    chan: 1,
                    flat: false
                })),
            "sig_registers must remap v_interp attr0.x to location 3 component 1"
        );
    }

    #[test]
    fn a_computed_read_of_the_programs_own_table_finds_it() {
        // s_getpc_b64 s[0:1]; v_mov_b32 v1, s0; v_mov_b32 v2, s1;
        // global_load_dword v3, v[1:2] offset 28; global_store_dword v3,
        // v[4:5]; s_endpgm; the table: how the ACES tone map reads its curve points (run G259).
        let words = [
            0xbe80_1f00,
            0x7e02_0200,
            0x7e04_0201,
            0xdc30_801c,
            0x037d_0001,
            0xdc70_8000,
            0x007d_0304,
            0xbf81_0000,
            0x1111_1111,
            0x2222_2222,
            0xbf9f_0000,
        ];
        let table = |words: &[u32]| {
            let prog = crate::rdna2::decode_program(words).expect("decodes");
            let wave = crate::wave::analyze_wave_liveness(&prog);
            let m =
                build_ssa_with(&prog, &wave, [8, 8, 1], &BuildOptions::default()).expect("builds");
            m.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find_map(|i| match &i.op {
                    SsaOp::CodeDword { table, .. } => Some(table.to_vec()),
                    _ => None,
                })
        };
        // The padding after the table is not part of it.
        assert_eq!(table(&words), Some(vec![0x1111_1111, 0x2222_2222]));
        // A program that never takes its own address reads title memory only.
        let mut plain = words;
        plain[0] = 0xbf80_0000;
        assert_eq!(table(&plain), None);
        crate::compile_rdna2_with(&words, [8, 8, 1], &BuildOptions::default()).expect("compiles");
    }

    #[test]
    fn a_scalar_read_of_the_programs_own_table_at_a_computed_address_finds_it() {
        // s_getpc_b64 s[34:35]; s_add_u32 s34, s34, 36; s_addc_u32 s35, s35, 0;
        // v_mov_b32 v50, s34; v_add_nc_u32 v50, v50, v0; v_readfirstlane_b32
        // s2, v50; s_mov_b32 s3, s35; s_load_dwordx2 s[38:39], s[2:3], 0;
        // s_endpgm; the table: how CS_ReconstructRaymarchClassifiedNoAlpha
        // reads the offsets of the neighbours it looks at (run G278).
        let words = [
            0xbea2_1f00,
            0x8022_a422,
            0x8223_8023,
            0x7e64_0222,
            0x4a64_0132,
            0x7e04_0532,
            0xbe83_0323,
            0xf404_0981,
            0xfa00_0000,
            0xbf81_0000,
            0x1111_1111,
            0x2222_2222,
            0xbf9f_0000,
        ];
        let reads = |words: &[u32]| {
            let prog = crate::rdna2::decode_program(words).expect("decodes");
            assert!(prog.iter().any(|di| matches!(
                di.inst,
                Inst::SLoadDword {
                    sbase: 2,
                    count: 2,
                    dst: 38,
                    ..
                }
            )));
            let wave = crate::wave::analyze_wave_liveness(&prog);
            let m =
                build_ssa_with(&prog, &wave, [8, 8, 1], &BuildOptions::default()).expect("builds");
            m.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| matches!(&i.op, SsaOp::CodeDword { table, .. } if table.len() == 2))
                .count()
        };
        assert_eq!(reads(&words), 2, "a word each");
        // From the user registers instead: title memory only, as before.
        let mut plain = words;
        plain[5] = 0xbe82_0304;
        plain[6] = 0xbe83_0305;
        assert_eq!(reads(&plain), 0);
        crate::compile_rdna2_with(&words, [8, 8, 1], &BuildOptions::default()).expect("compiles");
    }

    #[test]
    fn a_scalar_buffer_load_reads_rows_and_tells_the_driver_they_are_shared() {
        // s_buffer_load_dwordx8 s[8:15], s[0:3], 0x1c; v_mov_b32 v1, s15;
        // buffer_store_dword v1, s[4:7], 0; s_endpgm
        let prog = vec![
            at(
                0,
                Inst::SBufferLoadDword {
                    dst: 8,
                    count: 8,
                    srsrc: 0,
                    offset: 0x1c,
                    soffset: None,
                },
            ),
            at(2, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let m = build_ssa(&prog, &wave, [64, 1, 1]).expect("builds");
        let insts: Vec<_> = m.blocks.iter().flat_map(|b| &b.insts).collect();
        let loads: Vec<_> = insts
            .iter()
            .filter(|i| matches!(i.op, SsaOp::BdaLoad { count: 4, .. }))
            .collect();
        assert_eq!(loads.len(), 2, "eight dwords, two reads");
        assert!(loads.iter().all(|l| m.scalar_loads.contains(&l.id)));
        // Each dword keeps its own check against the range.
        let checks = insts
            .iter()
            .filter(|i| matches!(i.op, SsaOp::Cmp { op: CmpOp::Lt, .. }))
            .count();
        assert_eq!(checks, 8);
    }

    #[test]
    fn a_scattered_address_leaves_the_stored_data_alone() {
        // v_cvt_f32_u32 v2..v4, v0; v_mov_b32 v6, s8;
        // image_store v[2:5], (v0, v1, v6), 3D: the title's colour table
        // bakes (run G257).
        let words = [
            0x7e04_0d00,
            0x7e06_0d00,
            0x7e08_0d00,
            0x7e0c_0208,
            0xf020_1f12,
            0x000f_0200,
            0x0000_0601,
            0xbf81_0000,
        ];
        let prog = crate::rdna2::decode_program(&words).expect("decodes");
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let opts = BuildOptions {
            nsa_addresses: crate::rdna2::nsa_addresses(&words, &prog),
            ..Default::default()
        };
        let m = build_ssa_with(&prog, &wave, [8, 8, 1], &opts).expect("builds");
        let insts: Vec<_> = m.blocks.iter().flat_map(|b| &b.insts).collect();
        let bits: Vec<ValueId> = insts
            .iter()
            .filter(|i| matches!(i.op, SsaOp::BitcastF32ToU32(_)))
            .map(|i| i.id)
            .collect();
        assert_eq!(bits.len(), 3);
        let (z, values) = insts
            .iter()
            .find_map(|i| match &i.op {
                SsaOp::ImageStore { z, values, .. } => Some((*z, *values)),
                _ => None,
            })
            .expect("a store");
        assert!(!bits.contains(&z), "z is v6, not the colour in v2");
        for (k, stored) in values[..3].iter().enumerate() {
            // Stored through a select: NaNs become zero.
            let from = insts.iter().find(|i| i.id == *stored).map(|i| match i.op {
                SsaOp::SelectU32 { f, .. } => f,
                _ => i.id,
            });
            assert_eq!(from, Some(bits[k]), "component {k}");
        }
    }

    #[test]
    fn image_atomic_is_guarded_by_exec_lane() {
        let prog = vec![
            at(
                0,
                Inst::VCmpx {
                    op: CmpOp::Gt,
                    ty: CmpType::U32,
                    src0: Operand::Vgpr(0),
                    src1: Operand::InlineInt(0),
                },
            ),
            at(
                2,
                Inst::ImageAtomic {
                    op: AtomicOp::Add,
                    vdata: 2,
                    addr_vgpr: 0,
                    rsrc_sgpr: 8,
                    dmask: 1,
                    dim: 1,
                    glc: false,
                },
            ),
            at(4, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let m = build_ssa(&prog, &wave, [64, 1, 1]).expect("builds");
        assert!(
            m.blocks
                .iter()
                .any(|b| matches!(b.term, Terminator::BranchCond { .. })),
            "ImageAtomic under masked EXEC must be guarded by a branch"
        );
    }

    #[test]
    fn branching_endpgm_emits_pixel_demote() {
        // Forward s_branch; exit via s_endpgm after v_cmpx.
        let prog = vec![
            at(0, Inst::SBranch { target_dw: 4 }),
            at(2, Inst::SNop),
            at(
                4,
                Inst::VCmpx {
                    op: CmpOp::Gt,
                    ty: CmpType::F32,
                    src0: Operand::Vgpr(0),
                    src1: Operand::InlineFloat(0.0f32.to_bits()),
                },
            ),
            at(6, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let b_opts = BuildOptions {
            stage: Stage::Pixel,
            ..BuildOptions::default()
        };
        let m = build_ssa_with(&prog, &wave, [1, 1, 1], &b_opts).expect("builds sm ps");
        assert!(
            m.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.op, SsaOp::DemoteIfNot(_))),
            "SEndpgm past a branch must emit DemoteIfNot for masked pixel lanes"
        );
    }

    #[test]
    fn large_state_machine_uses_function_locals_and_validates() {
        // 140 basic blocks (>= 128 threshold) as a state machine.
        let mut prog = vec![at(0, Inst::SBranch { target_dw: 4 }), at(2, Inst::SNop)];
        let mut pc = 4usize;
        for i in 0..140u32 {
            prog.push(at(
                pc,
                Inst::VMovB32 {
                    dst: (i % 8) as u8,
                    src0: Operand::InlineInt(i as i32),
                },
            ));
            pc += 2;
            prog.push(at(
                pc,
                Inst::SCmp {
                    op: CmpOp::Eq,
                    ty: CmpType::U32,
                    src0: Operand::Sgpr(0),
                    src1: Operand::InlineInt((i % 16) as i32),
                },
            ));
            pc += 2;
            prog.push(at(
                pc,
                Inst::SCBranchScc {
                    on_one: false,
                    target_dw: pc + 4,
                },
            ));
            pc += 2;
        }
        prog.push(at(pc, Inst::SEndpgm));
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let opts = BuildOptions::default();
        let plans = ProgramPlans::compute(&prog, &opts);
        let m = build_ssa_state_machine(&prog, &wave, [64, 1, 1], &opts, plans)
            .expect("builds large sm");
        assert!(
            !m.local_vars.is_empty(),
            "large state machine must allocate Function local_vars"
        );
        let words = crate::spirv::emit_spirv(&m);
        let mut max_phi_words = 0usize;
        let mut idx = 5;
        while idx < words.len() {
            let len = (words[idx] >> 16) as usize;
            let op = (words[idx] & 0xFFFF) as u16;
            if len == 0 || idx + len > words.len() {
                break;
            }
            if op == 245 && len > max_phi_words {
                max_phi_words = len;
            }
            idx += len;
        }
        assert!(
            max_phi_words <= 7,
            "large state machine should eliminate wide OpPhis, got max_phi_words={max_phi_words}"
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
                "spirv-val rejected large state-machine shader: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn mixed_flat_and_interpolated_attr_lowers_smooth_and_validates() {
        let prog = vec![
            at(
                0,
                Inst::VInterp {
                    dst: 0,
                    op: InterpOp::Mov,
                    attr: 0,
                    chan: 0,
                },
            ),
            at(
                2,
                Inst::VInterp {
                    dst: 1,
                    op: InterpOp::P1,
                    attr: 0,
                    chan: 1,
                },
            ),
            at(
                4,
                Inst::Exp {
                    target: 0,
                    en: 0x3,
                    vsrc: [0, 1, 0, 0],
                    done: true,
                    compr: false,
                    vm: false,
                },
            ),
            at(6, Inst::SEndpgm),
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let b_opts = BuildOptions {
            stage: Stage::Pixel,
            ..BuildOptions::default()
        };
        let m = build_ssa_with(&prog, &wave, [1, 1, 1], &b_opts).expect("builds mixed interp ps");
        assert_eq!(m.inputs.get(&0), Some(&false), "mixed loc must be smooth");
        let words = crate::spirv::emit_spirv(&m);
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
                "spirv-val rejected mixed flat+interp ps: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn lane_reads_stay_in_the_wave_without_group_memory_or_barriers() {
        // Two waves of 64 in a group: one may branch around a lane read, and
        // both would share the 64 slots of an exchange through group memory.
        let readlane = Inst::Valu {
            op: crate::alu::ValuOp::ReadlaneB32,
            dst: 4,
            sdst: None,
            src: [
                Operand::Vgpr(1),
                Operand::InlineInt(3),
                Operand::InlineInt(0),
            ],
            mods: Default::default(),
            opsel: 0,
        };
        let bpermute = Inst::DsBpermuteB32 {
            dst: 2,
            addr: 0,
            data: 1,
        };
        for inst in [readlane, bpermute] {
            let prog = vec![
                DecodedInst {
                    pc: 0,
                    len_dw: 2,
                    inst,
                },
                DecodedInst {
                    pc: 2,
                    len_dw: 1,
                    inst: Inst::SEndpgm,
                },
            ];
            let wave = crate::wave::analyze_wave_liveness(&prog);
            let opts = BuildOptions {
                stage: Stage::Compute,
                console_wave: 64,
                ..Default::default()
            };
            let m = build_ssa_with(&prog, &wave, [128, 1, 1], &opts).expect("build_ssa");
            let spv = crate::spirv::emit_spirv(&m);
            crate::spirv_check::validate(&spv).expect("valid");
            let (mut at, mut barriers, mut shuffles) = (5, 0, 0);
            while at < spv.len() {
                match spv[at] & 0xffff {
                    224 => barriers += 1,
                    345 => shuffles += 1,
                    _ => {}
                }
                at += (spv[at] >> 16) as usize;
            }
            assert_eq!((barriers, shuffles), (0, 1));
        }
    }

    #[test]
    fn ds_permute_b32_lowers_as_scatter_not_gather() {
        let prog = vec![
            DecodedInst {
                pc: 0,
                len_dw: 2,
                inst: Inst::DsPermuteB32 {
                    dst: 2,
                    addr: 0,
                    data: 1,
                },
            },
            DecodedInst {
                pc: 2,
                len_dw: 1,
                inst: Inst::SEndpgm,
            },
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let opts = BuildOptions {
            stage: Stage::Compute,
            console_wave: 32,
            ..Default::default()
        };
        let m = build_ssa_with(&prog, &wave, [64, 1, 1], &opts).expect("build_ssa");
        assert!(m.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(
            i.op,
            SsaOp::WavePermute {
                op: crate::wave_ops::LanePermuteOp::DsPermute,
                ..
            }
        )));
        let spv = crate::spirv::emit_spirv(&m);
        crate::spirv_check::validate(&spv).expect("ds_permute SPIR-V must be valid");
    }

    #[test]
    fn high_sgpr_read_does_not_emit_oob_push_const() {
        // Reading an uninitialized working SGPR (`s32`, `s46`) must yield 0, not
        // an out-of-bounds push-constant load past the 32-dword hardware block.
        let prog = vec![
            DecodedInst {
                pc: 0,
                len_dw: 1,
                inst: Inst::SMovB32 {
                    dst: 0,
                    src0: Operand::Sgpr(46),
                },
            },
            DecodedInst {
                pc: 1,
                len_dw: 1,
                inst: Inst::SMovB32 {
                    dst: 1,
                    src0: Operand::Sgpr(32),
                },
            },
            DecodedInst {
                pc: 2,
                len_dw: 1,
                inst: Inst::SEndpgm,
            },
        ];
        let wave = crate::wave::analyze_wave_liveness(&prog);
        let opts = BuildOptions {
            stage: Stage::Pixel,
            ..Default::default()
        };
        let m = build_ssa_with(&prog, &wave, [1, 1, 1], &opts).expect("build_ssa");
        assert!(
            !m.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.op, SsaOp::PushConstSgpr(n) if n >= 32)),
            "high working SGPR must not become PushConstSgpr"
        );
        let spv = crate::spirv::emit_spirv(&m);
        crate::spirv_check::validate(&spv).expect("high SGPR PS SPIR-V must be valid");
        assert_eq!(crate::push_scan::push_sgprs_read(&spv) >> 32, 0);
    }
}

/// The bytes a typed store's range check measures: its element, up to a dword.
fn typed_store_width(format: u8) -> u32 {
    let code = u16::from(format);
    gfx10_format(code)
        .map(|f| f.bytes_per_element())
        .or_else(|| gfx10_packed_format(code).map(|f| f.bytes_per_element() as u32))
        .unwrap_or(4)
        .clamp(1, 4)
}

/// [`Builder::mubuf_store_in_range`] on the CPU: whether a store's first
/// component (`width` bytes) is in a V#'s range (`r1`, `records`, `r3` its words 1-3), at record
/// `index`, VGPR + immediate offset `bytes` and SGPR offset `soffset`.
#[cfg(test)]
pub(crate) fn store_in_range(
    r1: u32,
    records: u32,
    r3: u32,
    index: u32,
    bytes: u32,
    soffset: u32,
    width: u32,
) -> bool {
    let stride = (r1 >> 16) & 0x3fff;
    let within = |at: u32, limit: u32| limit >= width && at <= limit - width;
    let raw_at = bytes.wrapping_add(soffset);
    let oob = (r3 >> 28) & 3;
    let measured = match oob {
        0 => index < records && within(bytes, stride),
        1 => index < records,
        2 => records != 0,
        _ => within(raw_at, records),
    };
    let contained = if stride != 0 && oob != 3 {
        index < records && within(bytes, stride)
    } else {
        let scaled = index.wrapping_mul(stride);
        let pos = scaled.wrapping_add(raw_at);
        index < 1 << 18 && pos >= scaled && within(pos, records)
    };
    measured && contained
}

#[cfg(test)]
mod store_range_tests {
    use super::store_in_range as store_width_in_range;

    const RAW: u32 = 3 << 28;

    fn store_in_range(r1: u32, records: u32, r3: u32, index: u32, bytes: u32, s: u32) -> bool {
        store_width_in_range(r1, records, r3, index, bytes, s, 4)
    }

    #[test]
    fn narrow_elements_are_measured_at_their_own_width() {
        for width in [1u32, 2] {
            for mode in [0, 1 << 28] {
                assert!(store_width_in_range(width << 16, 64, mode, 63, 0, 0, width));
                assert!(!store_width_in_range(
                    width << 16,
                    64,
                    mode,
                    64,
                    0,
                    0,
                    width
                ));
            }
            // A raw buffer's last byte or word.
            assert!(store_width_in_range(0, 64, RAW, 0, 64 - width, 0, width));
            assert!(!store_width_in_range(0, 64, RAW, 0, 64, 0, width));
        }
    }

    #[test]
    fn raw_mode_measures_the_sgpr_offset_and_stays_in_the_buffer() {
        // The console ignores a raw V#'s stride * index; Strata keeps the
        // store inside the buffer (G132) ...
        assert!(!store_in_range(16 << 16, 4, RAW, 100, 0, 0));
        assert!(store_in_range(16 << 16, 64, RAW, 3, 0, 0));
        assert!(!store_in_range(16 << 16, 64, RAW, 4, 0, 0));
        assert!(!store_in_range(16 << 16, 64, RAW, 1 << 18, 0, 0));
        // ... and counts soffset.
        assert!(!store_in_range(0, 64, RAW, 0, 0, 64));
        assert!(store_in_range(0, 64, RAW, 0, 0, 60));
        // The dword's end, not its start.
        assert!(!store_in_range(0, 6, RAW, 0, 4, 0));
        assert!(!store_in_range(0, 0, RAW, 0, 0, 0));
    }

    #[test]
    fn structured_modes_check_the_index_without_a_stride_rule() {
        // Mode 1 with a stride of 0: the index, and the bytes within the
        // buffer (the console checks the index alone).
        assert!(!store_in_range(0, 1, 1 << 28, 0, 4096, 0));
        assert!(store_in_range(0, 8, 1 << 28, 0, 4, 0));
        // Mode 1 with a stride: the offset stays within its element.
        assert!(!store_in_range(16 << 16, 8, 1 << 28, 0, 16, 0));
        assert!(!store_in_range(0, 1, 1 << 28, 1, 0, 0));
        // Mode 0: the offset's dword within the stride.
        assert!(store_in_range(16 << 16, 8, 0, 7, 12, 0));
        assert!(!store_in_range(16 << 16, 8, 0, 7, 13, 0));
        assert!(!store_in_range(16 << 16, 8, 0, 8, 0, 0));
        // Mode 2: not null, and inside the buffer.
        assert!(!store_in_range(0, 1, 2 << 28, 99, 1 << 20, 0));
        assert!(store_in_range(0, 64, 2 << 28, 0, 8, 0));
        assert!(!store_in_range(0, 0, 2 << 28, 0, 0, 0));
    }
}
