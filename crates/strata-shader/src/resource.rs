//! Descriptor tracing: where each resource instruction's descriptor comes from.
//!
//! RDNA2 resources are 4- or 8-dword descriptors (V#, T#, S#) held in SGPRs.
//! Before a resource can be bound on the host, Strata must know which root
//! parameter feeds it: a user SGPR pushed directly, a dword loaded from a
//! table whose address is a user SGPR pair (possibly through more tables), or
//! a per-lane value read with `v_readfirstlane_b32` (a waterfall loop over
//! non-uniform descriptors). This pass follows SGPR writes through the
//! program and names each descriptor's origin.
//!
//! The scan is linear (the last write before an instruction wins); branches
//! that define a descriptor differently on two paths are reported as
//! `Unknown` only if the definitions are computed, since tables are almost
//! always loaded once at the top of a shader.

use std::collections::HashMap;
use std::fmt;

use crate::rdna2::{DecodedInst, Inst, Operand};

/// Where an SGPR's value comes from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Origin {
    /// User SGPR `n`, pushed by the host (Strata's push constants).
    User(u8),
    /// A dword at `base + offset`, `base` being the 64-bit address the SGPR
    /// pair it was loaded through holds.
    Load { base: Box<Origin>, offset: i32 },
    /// A dword at `base + offset + soff`, `soff` being an SGPR value known
    /// only at run time (an SMEM load with an SOFFSET register).
    LoadDyn {
        base: Box<Origin>,
        offset: i32,
        soff: Box<Origin>,
    },
    /// A 64-bit address composed from two distinct 32-bit origins (`lo` and `hi`).
    Pair { lo: Box<Origin>, hi: Box<Origin> },
    /// An origin adjusted by a signed constant offset.
    Add { base: Box<Origin>, delta: i64 },
    /// An origin shifted left by a constant (`s_lshl_b32`): table indices.
    Shl { base: Box<Origin>, shift: u8 },
    /// A 32-bit immediate.
    Const(u32),
    /// A dword at `base + offset + soff`, `soff` an SGPR the shader computes
    /// (a table index): its value is known only as the shader runs, so the
    /// binder binds the table's first [`TABLE_SLOTS`] descriptors and the
    /// shader picks the one equal to what it loaded.
    Table { base: Box<Origin>, offset: i32 },
    /// Read from a VGPR's first active lane: a per-lane (non-uniform) descriptor.
    Waterfall,
    /// Computed or otherwise untraceable.
    Unknown,
}

impl fmt::Display for Origin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Origin::User(n) => write!(f, "s{n}"),
            Origin::Load { base, offset } => write!(f, "[{base}]+0x{offset:x}"),
            Origin::LoadDyn { base, offset, soff } => {
                write!(f, "[{base}]+{soff}+0x{offset:x}")
            }
            Origin::Pair { lo, hi } => write!(f, "({lo}:{hi})"),
            Origin::Add { base, delta } => {
                if *delta >= 0 {
                    write!(f, "{base}+0x{delta:x}")
                } else {
                    write!(f, "{base}-0x{:x}", delta.unsigned_abs())
                }
            }
            Origin::Shl { base, shift } => write!(f, "({base}<<{shift})"),
            Origin::Table { base, offset } => write!(f, "[{base}]+?+0x{offset:x}"),
            Origin::Const(v) => write!(f, "#0x{v:x}"),
            Origin::Waterfall => f.write_str("readfirstlane"),
            Origin::Unknown => f.write_str("?"),
        }
    }
}

/// What kind of resource an instruction uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    /// V# (4 dwords): buffer load/store.
    Buffer,
    /// T# (8 dwords) sampled with an S#.
    SampledImage,
    /// T# read without a sampler (`image_load`).
    LoadedImage,
    /// T# written (`image_store`).
    StorageImage,
    /// BVH node descriptor (4 dwords).
    Bvh,
}

/// The image dimensionality an instruction addresses, as the descriptor-set
/// array it binds to (each class is its own SPIR-V image type and set-0
/// binding).
///
/// MIMG `DIM` (public RDNA2 ISA): 0 1D, 1 2D, 2 3D, 3 Cube, 4 1D array,
/// 5 2D array, 6 2D MSAA, 7 2D MSAA array. 1D images are 2D images one texel
/// high; MSAA images are read as their sample 0 (a 2D / 2D-array view).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ImageDim {
    #[default]
    D2,
    D3,
    Cube,
    D2Array,
}

impl ImageDim {
    pub fn from_mimg(dim: u8) -> Self {
        match dim & 7 {
            2 => ImageDim::D3,
            3 => ImageDim::Cube,
            4 | 5 | 7 => ImageDim::D2Array,
            _ => ImageDim::D2,
        }
    }

    /// Whether the MIMG `dim` is one of the array forms whose layer is the
    /// second address (1D array: `x, layer`).
    pub fn mimg_is_1d_array(dim: u8) -> bool {
        dim & 7 == 4
    }

    /// Whether the MIMG `dim` is an MSAA target (6 = 2D MSAA, 7 = 2D MSAA array).
    pub fn mimg_is_msaa(dim: u8) -> bool {
        matches!(dim & 7, 6 | 7)
    }

    /// Two-computed-term buffer/resource address lowering helper.
    pub const fn resolve_two_term_address(base: u64, term_a: u64, term_b: u64) -> u64 {
        base.wrapping_add(term_a).wrapping_add(term_b)
    }

    /// Storage images cannot be cube views, and texel fetches cannot address
    /// cubes: a cube is fetched or written as the 2D array of its six faces.
    pub fn for_storage(self) -> Self {
        match self {
            ImageDim::Cube => ImageDim::D2Array,
            d => d,
        }
    }
}

/// One resource access and where its descriptors come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DescriptorUse {
    pub pc: usize,
    pub kind: ResourceKind,
    /// Origin of the descriptor's first dword (the rest follow it).
    pub resource: Origin,
    /// Whether all its dwords come from one place, consecutively.
    pub contiguous: bool,
    pub sampler: Option<Origin>,
    pub sampler_words: Option<[u32; 4]>,
    sampler_contiguous: bool,
    /// The image class the instruction addresses (`D2` for non-images).
    pub dim: ImageDim,
    /// A depth-comparison sample (`image_sample_c*`): Vulkan needs a
    /// comparison sampler for it.
    pub compare: bool,
    /// With `STRATA_TRACE_ORIGINS` set: for a descriptor whose dwords are
    /// not traceable, each dword's origin and the instruction that last
    /// wrote it (diagnostics only).
    pub why: Option<String>,
    /// The first SGPR of the descriptor at the instruction.
    pub first_sgpr: u8,
}

impl DescriptorUse {
    /// Whether the shader picks this descriptor from a table at run time
    /// ([`Origin::Table`]): its binding spans [`TABLE_SLOTS`] + 1 slots.
    pub fn from_table(&self) -> bool {
        self.contiguous
            && matches!(&self.resource, Origin::Table { base, .. } if !has_unknown(base))
    }

    /// Whether a T# the shader picks from a table falls back to the
    /// looked-up table when none of the table's first [`TABLE_SLOTS`]
    /// entries is it: the binder then fills the looked-up slots too.
    pub fn table_looks_up(&self) -> bool {
        lookup_enabled()
            && self.from_table()
            && matches!(
                self.kind,
                ResourceKind::SampledImage | ResourceKind::LoadedImage | ResourceKind::StorageImage
            )
    }

    /// Whether the shader looks this image's T# up by its words as it runs
    /// ([`dynamic`]): its dwords come from nowhere a host binding can read.
    /// Its own slot holds the default image, which a miss reads.
    pub fn looked_up(&self) -> bool {
        lookup_enabled()
            && matches!(
                self.kind,
                ResourceKind::SampledImage | ResourceKind::LoadedImage | ResourceKind::StorageImage
            )
            && !self.from_table()
            && (!self.contiguous || has_unknown(&self.resource))
    }
}

impl DescriptorUse {
    /// The table base and dword offset, when the descriptor is loaded from a
    /// table whose address is a user SGPR pair: what a host binding needs.
    pub fn table_slot(&self) -> Option<(u8, i32)> {
        match &self.resource {
            Origin::Load { base, offset } => match **base {
                Origin::User(n) => Some((n, *offset)),
                _ => None,
            },
            _ => None,
        }
    }
}

/// Which descriptor-set array an image use binds to, and at which index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageBinding {
    /// `textures[slot]` with `samplers[slot]` (set 0, bindings 0 and 1).
    Sampled(u32),
    /// `textures[slot]`, fetched without a sampler.
    Fetched(u32),
    /// `storage_images[slot]` (set 0, binding 2).
    Storage(u32),
}

/// Shaders bind at most this many images of each kind.
pub const MAX_IMAGE_SLOTS: u32 = 384;

/// Entries of a descriptor table bound for an image the shader picks from
/// it at run time ([`Origin::Table`]); one more slot after them holds the
/// zero image a T# matching none of them reads.
pub const TABLE_SLOTS: u32 = 16;

/// Slots past [`MAX_IMAGE_SLOTS`] in every image array kept for T#s looked
/// up by their words ([`dynamic`]): looked-up position `p` is slot
/// `DYN_BASE + p` in the array of the T#'s own class.
pub const DYN_SLOTS: u32 = 128;
pub const DYN_BASE: u32 = MAX_IMAGE_SLOTS;

/// The table shaders look up, by their words, the T#s whose dwords reach
/// them from nowhere a host binding can read (loaded from an address the
/// program works out, built by scalar ALU, chosen between definitions):
/// XSEmu `xsemu_shader::binding::dynamic` and `gpu/src/xs/heaps/dynamic.rs`.
/// The console reads whatever the SGPRs hold, so the shader hashes those
/// words, takes the slot the host mirrored them into, and on a miss reads
/// the image bound at its own slot (the default, zeros) and asks the host
/// for them through a ring. Byte offsets into one host-visible buffer whose
/// address reaches the shader as spec constants [`dynamic::SPEC_ID_LO`]/`HI`.
/// `STRATA_DYN_LOOKUP=0` turns [`DescriptorUse::looked_up`] off: such
/// images then keep the default image and the binder skips their work.
pub fn lookup_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_DYN_LOOKUP").map_or(true, |v| v.trim() != "0"))
}

pub mod dynamic {
    /// Dword 0 counts every request ever written ([`REQUESTS`]), wrapping.
    pub const HEADER: u32 = 0;
    /// One bit per hash value modulo `REQUESTED_BITS`: set by the first
    /// request of words with that hash, all cleared by the host at each take
    /// that found requests, so one invocation asks for words once.
    pub const REQUESTED: u32 = 16;
    pub const REQUESTED_BITS: u32 = 8192;
    /// The requests, a ring of [`MAX_REQUESTS`] records of [`RECORD`] bytes,
    /// request `n` at record `n % MAX_REQUESTS`: dword 0 is `n + 1`, written
    /// last behind a device memory barrier; dword 1 the bank ([`TEXTURES`]
    /// 0, a T# sampled or fetched; [`STORAGE`] 1, a T# written) and the
    /// number of words above bit 8; then the words.
    pub const REQUESTS: u32 = REQUESTED + REQUESTED_BITS / 8;
    pub const RECORD: u32 = 48;
    pub const MAX_REQUESTS: u32 = 128;
    /// The T# entries of each bank, [`RESOURCE_BUCKET`] bytes each: eight
    /// words, then one more than the looked-up position mirroring them (0:
    /// an empty bucket). Each bank has its own [`super::DYN_SLOTS`]
    /// positions, in its own arrays (textures, storage images).
    pub const RESOURCES: u32 = REQUESTS + MAX_REQUESTS * RECORD;
    pub const RESOURCE_BUCKETS: u32 = 4 * super::DYN_SLOTS;
    pub const RESOURCE_BUCKET: u32 = 48;
    pub const TEXTURES: u32 = 0;
    pub const STORAGE: u32 = 1;
    pub const BANKS: u32 = 2;
    /// The first bucket of `bank`.
    pub const fn buckets_of(bank: u32) -> u32 {
        RESOURCES + bank * RESOURCE_BUCKETS * RESOURCE_BUCKET
    }
    /// Where invocations that do not ask write instead (their atomics and
    /// record stores land here, which nothing reads): stores carry no
    /// condition in the translation, so they go to an address nothing reads.
    pub const SINK: u32 = RESOURCES + BANKS * RESOURCE_BUCKETS * RESOURCE_BUCKET;
    pub const SINK_BYTES: u32 = 64;
    pub const BYTES: u32 = SINK + SINK_BYTES;
    /// Buckets a lookup tries: the hash's, then the next ones, wrapping.
    pub const PROBES: u32 = 4;
    /// Spec constants holding the buffer's device address.
    pub const SPEC_ID_LO: u32 = 0x5349;
    pub const SPEC_ID_HI: u32 = 0x534A;

    /// The hash words are found by: FNV-1a over the words, folded.
    pub fn hash(words: &[u32]) -> u32 {
        let h = words
            .iter()
            .fold(0x811C_9DC5u32, |h, &w| (h ^ w).wrapping_mul(0x0100_0193));
        h ^ h >> 15
    }
}

/// Plan host bindings and shader slots together. Only reuse contiguous,
/// statically traced descriptors when a linear SGPR trace is sufficient.
pub fn planned_image_bindings(
    program: &[DecodedInst],
    uses: &[DescriptorUse],
    texture_base: u32,
    storage_base: u32,
) -> Vec<Option<ImageBinding>> {
    let linear = !program
        .iter()
        .any(|op| crate::ssa::is_branch(&op.inst).is_some());
    allocate_image_slots(uses, texture_base, storage_base, linear)
}

/// The original sequential binding order, for callers with a descriptor list only.
pub fn image_bindings(uses: &[DescriptorUse]) -> Vec<Option<ImageBinding>> {
    image_bindings_from(uses, 0, 0)
}

pub fn image_bindings_from(
    uses: &[DescriptorUse],
    texture_base: u32,
    storage_base: u32,
) -> Vec<Option<ImageBinding>> {
    allocate_image_slots(uses, texture_base, storage_base, false)
}

fn allocate_image_slots(
    uses: &[DescriptorUse],
    texture_base: u32,
    storage_base: u32,
    linear: bool,
) -> Vec<Option<ImageBinding>> {
    let stable = |origin: &Origin| match origin {
        Origin::User(_) | Origin::Const(_) => true,
        Origin::Load { base, .. } => is_static_base(base),
        _ => false,
    };
    let mut shared = HashMap::new();
    let (mut textures, mut storage) = (texture_base, storage_base);
    uses.iter()
        .map(|u| {
            let key = (
                u.kind,
                &u.resource,
                &u.sampler,
                u.sampler_words,
                u.dim,
                u.compare,
            );
            // A sampler built in registers binds as its words (part of the
            // key), however they were traced.
            let sampler_stable = u.sampler_words.is_some()
                || u.sampler
                    .as_ref()
                    .is_none_or(|s| u.sampler_contiguous && stable(s));
            // Uses of one table share its slots whatever the control flow:
            // each picks its entry at run time.
            // A static origin names the same memory on every path, so its
            // uses share a slot even in branching programs (each slot a
            // use took for itself counted against the 64 a shader has).
            let _ = linear;
            // Uses with one key get one binding from the binder (it reads
            // the same origins), so any traceable use can share.
            let _ = (&stable, sampler_stable);
            let reuse = u.from_table() || (u.contiguous && !has_unknown(&u.resource));
            if reuse && let Some(&binding) = shared.get(&key) {
                return Some(binding);
            }
            let span = if u.from_table() { TABLE_SLOTS + 1 } else { 1 };
            let binding = match u.kind {
                ResourceKind::SampledImage => {
                    textures += span;
                    ImageBinding::Sampled(textures - span)
                }
                ResourceKind::LoadedImage => {
                    textures += span;
                    ImageBinding::Fetched(textures - span)
                }
                ResourceKind::StorageImage => {
                    storage += span;
                    ImageBinding::Storage(storage - span)
                }
                ResourceKind::Buffer | ResourceKind::Bvh => return None,
            };
            if reuse {
                shared.insert(key, binding);
            }
            Some(binding)
        })
        .collect()
}

/// Traces every resource instruction of `program`.
pub fn trace_descriptors(program: &[DecodedInst]) -> Vec<DescriptorUse> {
    let mut sgpr: HashMap<u8, Origin> = (0..32u8).map(|n| (n, Origin::User(n))).collect();
    let mut uses = Vec::new();

    let origin_of = |sgpr: &HashMap<u8, Origin>, op: &Operand| -> Origin {
        match op {
            Operand::Sgpr(s) => sgpr.get(s).cloned().unwrap_or(Origin::Unknown),
            Operand::InlineInt(i) => Origin::Const(*i as u32),
            Operand::Literal(v) | Operand::InlineFloat(v) => Origin::Const(*v),
            _ => Origin::Unknown,
        }
    };
    let mut last_add_dst: Option<u8> = None;
    let explain = std::env::var_os("STRATA_TRACE_ORIGINS").is_some();
    let mut writer: HashMap<u8, usize> = HashMap::new();
    // SGPRs the program spilled to VGPR lanes (`v_writelane_b32`), by VGPR
    // and lane, for the `v_readlane_b32` that brings them back (XSEmu
    // `translate/descriptors.rs` follows descriptors through spill lanes).
    let mut lanes: HashMap<(u8, u32), Origin> = HashMap::new();
    // Uniform/SGPR-copied VGPRs (`v_mov_b32`) for `v_readfirstlane_b32`.
    let mut vgpr: HashMap<u8, Origin> = HashMap::new();
    let mut traced = 0usize;

    // The register states forward branches carry to their targets, and
    // whether the instruction before ends its path (`s_branch`,
    // `s_endpgm`): at a target the states merge ([`merge_origins`]), and a
    // target reached only by branches takes theirs instead of what the
    // straight-line walk carried over the jump. Without it the lighting
    // shaders of run G50 read their tables at (0x88000000:0x88000000), a
    // constant pair a skipped block set, in place of [[s5]+0x2f0]: 60-odd
    // textures a draw, 700,000 null views every 15 s, a black scene.
    let mut incoming: HashMap<usize, Vec<HashMap<u8, Origin>>> = HashMap::new();
    let mut dead = false;

    for (at, di) in program.iter().enumerate() {
        if let Some(states) = incoming.remove(&di.pc) {
            let mut states = states.into_iter();
            if dead && let Some(first) = states.next() {
                sgpr = first;
            }
            for other in states {
                merge_origins(&mut sgpr, &other);
            }
        }
        if let Some(t) = forward_target(&di.inst).filter(|&t| t > di.pc) {
            incoming.entry(t).or_default().push(sgpr.clone());
        }
        dead = matches!(di.inst, Inst::SBranch { .. } | Inst::SEndpgm);
        let mut next_add_dst = None;
        match &di.inst {
            // --- writes that keep or create a traceable origin ---
            Inst::SMovB32 {
                dst,
                src0: Operand::ExecLo | Operand::ExecHi | Operand::VccLo | Operand::VccHi,
            } => {
                put_mask(&mut sgpr, &mut writer, explain, at, *dst);
            }
            Inst::SMovB32 { dst, src0 } => {
                let o = origin_of(&sgpr, src0);
                put(&mut sgpr, &mut writer, explain, at, *dst, o);
            }
            Inst::SMovkI32 { dst, simm16 } => {
                put(
                    &mut sgpr,
                    &mut writer,
                    explain,
                    at,
                    *dst,
                    Origin::Const(*simm16 as i32 as u32),
                );
            }
            Inst::SMovB64 { dst, src0 } => {
                let (lo, hi) = match src0 {
                    Operand::Sgpr(s) => (
                        sgpr.get(s).cloned().unwrap_or(Origin::Unknown),
                        sgpr.get(&(s + 1)).cloned().unwrap_or(Origin::Unknown),
                    ),
                    Operand::InlineInt(i) => (
                        Origin::Const(*i as u32),
                        Origin::Const(if *i < 0 { u32::MAX } else { 0 }),
                    ),
                    _ => (Origin::Unknown, Origin::Unknown),
                };
                put(&mut sgpr, &mut writer, explain, at, *dst, lo);
                put(&mut sgpr, &mut writer, explain, at, dst + 1, hi);
            }
            Inst::SLoadDword {
                dst,
                count,
                sbase,
                offset,
                soffset,
            } => {
                let base = pair_origin(&sgpr, *sbase);
                // Read before the load writes: its destination may cover
                // the offset register (`s_load_dwordx8 s[8:15], s[6:7], s8`).
                let soff_origin = soffset.map(|r| sgpr.get(&r).cloned().unwrap_or(Origin::Unknown));
                for k in 0..*count {
                    let origin = match soff_origin.clone() {
                        // Offset known only at run time: keep the SGPR's
                        // origin so the binder can add its value.
                        Some(soff_origin) => match soff_origin {
                            // (A `v_readfirstlane` offset is uniform by
                            // the load, as any SGPR offset is.)
                            Origin::Unknown | Origin::Waterfall if is_static_base(&base) => {
                                Origin::Table {
                                    base: Box::new(base.clone()),
                                    offset: offset + 4 * k as i32,
                                }
                            }
                            Origin::Unknown | Origin::Waterfall => Origin::Unknown,
                            Origin::Const(c) => Origin::Load {
                                base: Box::new(base.clone()),
                                offset: offset.wrapping_add(c as i32) + 4 * k as i32,
                            },
                            soff => Origin::LoadDyn {
                                base: Box::new(base.clone()),
                                offset: offset + 4 * k as i32,
                                soff: Box::new(soff),
                            },
                        },
                        None => Origin::Load {
                            base: Box::new(base.clone()),
                            offset: offset + 4 * k as i32,
                        },
                    };
                    put(&mut sgpr, &mut writer, explain, at, dst + k, origin);
                }
            }
            Inst::VMovB32 { dst, src0 } => {
                let origin = match src0 {
                    Operand::Vgpr(v) => vgpr.get(v).cloned(),
                    Operand::Sgpr(_)
                    | Operand::InlineInt(_)
                    | Operand::Literal(_)
                    | Operand::InlineFloat(_) => {
                        let o = origin_of(&sgpr, src0);
                        (!matches!(o, Origin::Unknown)).then_some(o)
                    }
                    _ => None,
                };
                match origin {
                    Some(o) => {
                        vgpr.insert(*dst, o);
                    }
                    None => {
                        vgpr.remove(dst);
                    }
                }
            }
            Inst::VReadFirstLaneB32 { dst, src } => {
                let origin = vgpr.get(src).cloned().unwrap_or(Origin::Waterfall);
                put(&mut sgpr, &mut writer, explain, at, *dst, origin);
            }
            Inst::SAddU32 { dst, src0, src1 } => {
                let a = origin_of(&sgpr, src0);
                let b = origin_of(&sgpr, src1);
                let out = add_const_origins(a, b);
                if matches!(out, Origin::Add { .. }) {
                    next_add_dst = Some(*dst);
                }
                put(&mut sgpr, &mut writer, explain, at, *dst, out);
            }
            Inst::SAddkI32 { dst, simm16 } => {
                let cur = sgpr.get(dst).cloned().unwrap_or(Origin::Unknown);
                let out = add_delta_origin(cur, i64::from(*simm16));
                if matches!(out, Origin::Add { .. }) {
                    next_add_dst = Some(*dst);
                }
                put(&mut sgpr, &mut writer, explain, at, *dst, out);
            }
            Inst::Salu {
                op,
                dst,
                src0,
                src1,
            } => {
                use crate::alu::SaluOp;
                match op {
                    SaluOp::AddI32 => {
                        let a = origin_of(&sgpr, src0);
                        let b = origin_of(&sgpr, src1);
                        let out = add_const_origins(a, b);
                        if matches!(out, Origin::Add { .. }) {
                            next_add_dst = Some(*dst);
                        }
                        put(&mut sgpr, &mut writer, explain, at, *dst, out);
                    }
                    SaluOp::AddcU32 => {
                        let a = origin_of(&sgpr, src0);
                        let b = origin_of(&sgpr, src1);
                        let out = match (a, b) {
                            (o, Origin::Const(0)) | (Origin::Const(0), o)
                                if !matches!(o, Origin::Unknown | Origin::Waterfall) =>
                            {
                                let _ = last_add_dst;
                                o
                            }
                            _ => Origin::Unknown,
                        };
                        put(&mut sgpr, &mut writer, explain, at, *dst, out);
                    }
                    SaluOp::LshlAddU32(shift) => {
                        let a = origin_of(&sgpr, src0);
                        let b = origin_of(&sgpr, src1);
                        let out = match (a, b) {
                            (Origin::Const(v), o) => {
                                add_delta_origin(o, i64::from(v.wrapping_shl(u32::from(*shift))))
                            }
                            _ => Origin::Unknown,
                        };
                        put(&mut sgpr, &mut writer, explain, at, *dst, out);
                    }
                    _ => {
                        put(&mut sgpr, &mut writer, explain, at, *dst, Origin::Unknown);
                        if op.writes_64() {
                            put(
                                &mut sgpr,
                                &mut writer,
                                explain,
                                at,
                                dst + 1,
                                Origin::Unknown,
                            );
                        }
                    }
                }
            }

            Inst::SLshlB32 { dst, src0, shift } => {
                let a = origin_of(&sgpr, src0);
                let out = match (a, shift) {
                    (Origin::Const(v), Operand::InlineInt(k)) if (0..32).contains(k) => {
                        Origin::Const(v << *k)
                    }
                    (Origin::Unknown | Origin::Waterfall, _) => Origin::Unknown,
                    (o, Operand::InlineInt(k)) if (0..32).contains(k) => Origin::Shl {
                        base: Box::new(o),
                        shift: *k as u8,
                    },
                    _ => Origin::Unknown,
                };
                put(&mut sgpr, &mut writer, explain, at, *dst, out);
            }

            // --- other scalar writes: folded when every input is constant
            // (titles build S# words in registers this way), else computed ---
            Inst::SSubU32 { dst, src0, src1 }
            | Inst::SMulI32 { dst, src0, src1 }
            | Inst::SAndB32 { dst, src0, src1 }
            | Inst::SOrB32 { dst, src0, src1 }
            | Inst::SXorB32 { dst, src0, src1 }
            | Inst::SLshrB32 {
                dst,
                src0,
                shift: src1,
            } => {
                let out = match (origin_of(&sgpr, src0), origin_of(&sgpr, src1)) {
                    (Origin::Const(a), Origin::Const(b)) => Origin::Const(match &di.inst {
                        Inst::SSubU32 { .. } => a.wrapping_sub(b),
                        Inst::SMulI32 { .. } => a.wrapping_mul(b),
                        Inst::SAndB32 { .. } => a & b,
                        Inst::SOrB32 { .. } => a | b,
                        Inst::SXorB32 { .. } => a ^ b,
                        _ => a.wrapping_shr(b & 31),
                    }),
                    _ => Origin::Unknown,
                };
                put(&mut sgpr, &mut writer, explain, at, *dst, out);
            }
            Inst::SMulkI32 { dst, .. } => {
                put(&mut sgpr, &mut writer, explain, at, *dst, Origin::Unknown);
            }
            // `s_or_b64 s[d:d+1], mask, s[d:d+1]` over descriptor dwords: a
            // title nulls a descriptor it loaded by OR-ing a uniform compare
            // into its first two dwords (all ones: format 511, read as zeros)
            // when a flag in its constants is set. The dwords stay the
            // loaded ones as far as binding goes: a table's run-time pick
            // finds no match for the nulled words and reads the zero image,
            // as the console does.
            // The loaded words may sit in the shadow of a mask written on
            // another path (the trace is linear): restore them.
            Inst::SOrB64 { dst, src0, src1 }
                if (*src0 == Operand::Sgpr(*dst) || *src1 == Operand::Sgpr(*dst))
                    && [*dst, dst + 1]
                        .iter()
                        .all(|&r| loaded_or_shadowed(&sgpr, r).is_some()) =>
            {
                for r in [*dst, dst + 1] {
                    if let Some(o) = loaded_or_shadowed(&sgpr, r) {
                        put(&mut sgpr, &mut writer, explain, at, r, o);
                    }
                }
            }
            Inst::SAndB64 { dst, .. }
            | Inst::SOrB64 { dst, .. }
            | Inst::SXorB64 { dst, .. }
            | Inst::SAndN2B64 { dst, .. }
            | Inst::SOrN2B64 { dst, .. }
            | Inst::SNotB64 { dst, .. }
            | Inst::SAndSaveExecB64 { dst, .. }
            | Inst::SOrSaveExecB64 { dst, .. }
            | Inst::SSaveExec { dst, .. }
            | Inst::SMask2 { dst, .. } => {
                put_mask(&mut sgpr, &mut writer, explain, at, *dst);
                put_mask(&mut sgpr, &mut writer, explain, at, dst + 1);
            }
            Inst::VCmp { dst: Some(d), .. } => {
                put_mask(&mut sgpr, &mut writer, explain, at, *d);
                put_mask(&mut sgpr, &mut writer, explain, at, d + 1);
            }
            Inst::SGetPc { dst, .. } | Inst::SMemTime { dst, .. } => {
                put(&mut sgpr, &mut writer, explain, at, *dst, Origin::Unknown);
                put(
                    &mut sgpr,
                    &mut writer,
                    explain,
                    at,
                    dst + 1,
                    Origin::Unknown,
                );
            }
            Inst::Valu {
                op: crate::alu::ValuOp::WritelaneB32,
                dst,
                src,
                ..
            } => {
                if let Origin::Const(lane) = origin_of(&sgpr, &src[1]) {
                    lanes.insert((*dst, lane), origin_of(&sgpr, &src[0]));
                } else {
                    // Some lane of the VGPR changed: forget them all.
                    lanes.retain(|&(v, _), _| v != *dst);
                }
            }
            Inst::Valu {
                op: crate::alu::ValuOp::ReadlaneB32,
                dst,
                src,
                ..
            } => {
                let out = match (&src[0], origin_of(&sgpr, &src[1])) {
                    (Operand::Vgpr(v), Origin::Const(lane)) => {
                        lanes.get(&(*v, lane)).cloned().unwrap_or(Origin::Unknown)
                    }
                    _ => Origin::Unknown,
                };
                put(&mut sgpr, &mut writer, explain, at, *dst, out);
            }
            Inst::SGetReg { dst, .. } => {
                put(&mut sgpr, &mut writer, explain, at, *dst, Origin::Unknown);
            }

            // --- resource uses ---
            Inst::BufferLoad { srsrc, .. }
            | Inst::BufferStore { srsrc, .. }
            | Inst::BufferAtomic { srsrc, .. } => {
                uses.push(describe(
                    &sgpr,
                    di.pc,
                    ResourceKind::Buffer,
                    *srsrc,
                    4,
                    None,
                ));
            }
            Inst::SBufferLoadDword {
                dst, count, srsrc, ..
            } => {
                uses.push(describe(
                    &sgpr,
                    di.pc,
                    ResourceKind::Buffer,
                    *srsrc,
                    4,
                    None,
                ));
                for k in 0..*count {
                    put(
                        &mut sgpr,
                        &mut writer,
                        explain,
                        at,
                        dst + k,
                        Origin::Unknown,
                    );
                }
            }
            Inst::Valu { sdst: Some(d), .. } => {
                put_mask(&mut sgpr, &mut writer, explain, at, *d);
                put_mask(&mut sgpr, &mut writer, explain, at, d + 1);
            }
            Inst::SSetPc { link: Some(d), .. } => {
                put(&mut sgpr, &mut writer, explain, at, *d, Origin::Unknown);
                put(&mut sgpr, &mut writer, explain, at, d + 1, Origin::Unknown);
            }
            Inst::ImageSample {
                rsrc_sgpr,
                samp_sgpr,
                dim,
                mode,
                ..
            } => {
                let mut u = describe(
                    &sgpr,
                    di.pc,
                    ResourceKind::SampledImage,
                    *rsrc_sgpr,
                    8,
                    Some(*samp_sgpr),
                );
                u.dim = ImageDim::from_mimg(*dim);
                u.compare = mode.is_compare();
                uses.push(u);
            }
            Inst::ImageGetLod {
                rsrc_sgpr,
                samp_sgpr,
                dim,
                ..
            } => {
                let mut u = describe(
                    &sgpr,
                    di.pc,
                    ResourceKind::SampledImage,
                    *rsrc_sgpr,
                    8,
                    Some(*samp_sgpr),
                );
                u.dim = ImageDim::from_mimg(*dim);
                uses.push(u);
            }
            Inst::ImageLoad { rsrc_sgpr, dim, .. }
            | Inst::ImageGetResInfo { rsrc_sgpr, dim, .. } => {
                let mut u = describe(&sgpr, di.pc, ResourceKind::LoadedImage, *rsrc_sgpr, 8, None);
                // Cubes are fetched and queried as the array of their faces.
                u.dim = ImageDim::from_mimg(*dim).for_storage();
                uses.push(u);
            }
            Inst::ImageStore { rsrc_sgpr, dim, .. } | Inst::ImageAtomic { rsrc_sgpr, dim, .. } => {
                let mut u = describe(
                    &sgpr,
                    di.pc,
                    ResourceKind::StorageImage,
                    *rsrc_sgpr,
                    8,
                    None,
                );
                u.dim = ImageDim::from_mimg(*dim).for_storage();
                uses.push(u);
            }
            Inst::ImageBvh64IntersectRay { rsrc_sgpr, .. } => {
                uses.push(describe(
                    &sgpr,
                    di.pc,
                    ResourceKind::Bvh,
                    *rsrc_sgpr,
                    4,
                    None,
                ));
            }
            _ => {}
        }
        last_add_dst = next_add_dst;
        if explain {
            for u in &mut uses[traced..] {
                if (!u.contiguous || has_unknown(&u.resource)) && u.why.is_none() {
                    u.why = Some(explain_words(program, &sgpr, &writer, &di.inst));
                }
            }
        }
        traced = uses.len();
    }
    uses
}

/// A branch's target, in dwords.
fn forward_target(inst: &Inst) -> Option<usize> {
    match *inst {
        Inst::SBranch { target_dw }
        | Inst::SCBranchExecz { target_dw }
        | Inst::SCBranchExecnz { target_dw }
        | Inst::SCBranchVccz { target_dw }
        | Inst::SCBranchVccnz { target_dw }
        | Inst::SCBranchScc { target_dw, .. } => Some(target_dw),
        _ => None,
    }
}

/// Whether an origin is a traced address source (not a constant or
/// unknown).
fn traced(o: &Origin) -> bool {
    !matches!(o, Origin::Const(_) | Origin::Unknown)
}

/// Merges the register state of another path into `sgpr` where paths meet.
/// Equal origins stay. Where they differ, a traced one wins over a constant
/// or an unknown one: a constant pair is not a table address, and the
/// binder reads whatever the register is traced to. Two different traced
/// origins keep the straight-line one, as before.
fn merge_origins(sgpr: &mut HashMap<u8, Origin>, other: &HashMap<u8, Origin>) {
    for (r, o) in other {
        match sgpr.get(r) {
            Some(mine) if mine == o => {}
            Some(mine) if traced(mine) => {}
            _ if traced(o) => {
                sgpr.insert(*r, o.clone());
            }
            None => {
                sgpr.insert(*r, o.clone());
            }
            _ => {}
        }
    }
}

fn put(
    sgpr: &mut HashMap<u8, Origin>,
    writer: &mut HashMap<u8, usize>,
    explain: bool,
    at: usize,
    r: u8,
    o: Origin,
) {
    if explain {
        writer.insert(r, at);
    }
    sgpr.remove(&(r | SHADOW));
    sgpr.insert(r, o);
}

/// Where a lane mask's write keeps what its register held before
/// (`sgpr[r | SHADOW]`): see [`put_mask`].
const SHADOW: u8 = 0x80;

/// A lane-mask write (compares, EXEC saves and 64-bit mask logic) to `r`.
/// A mask is never a table address, so a descriptor load whose base
/// register a mask overwrote ran on a path the mask's write was not on
/// (the trace is linear): [`pair_origin`] reads the register's value from
/// before the mask instead.
fn put_mask(
    sgpr: &mut HashMap<u8, Origin>,
    writer: &mut HashMap<u8, usize>,
    explain: bool,
    at: usize,
    r: u8,
) {
    let shadow = match sgpr.get(&r) {
        Some(o) if !matches!(o, Origin::Unknown | Origin::Waterfall) => Some(o.clone()),
        _ => sgpr.get(&(r | SHADOW)).cloned(),
    };
    put(sgpr, writer, explain, at, r, Origin::Unknown);
    if let Some(o) = shadow
        && r < SHADOW
    {
        sgpr.insert(r | SHADOW, o);
    }
}

/// Whether `o` has an untraceable part.
fn has_unknown(o: &Origin) -> bool {
    match o {
        // A table's index is computed by the shader. Its base can be
        // traceable while the selected value still cannot be read by the host.
        Origin::Unknown | Origin::Waterfall | Origin::Table { .. } => true,
        Origin::Load { base, .. } => has_unknown(base),
        Origin::LoadDyn { base, soff, .. } => has_unknown(base) || has_unknown(soff),
        Origin::Pair { lo, hi } => has_unknown(lo) || has_unknown(hi),
        Origin::Add { base, .. } | Origin::Shl { base, .. } => has_unknown(base),
        Origin::User(_) | Origin::Const(_) => false,
    }
}

/// Each SGPR the resource instruction `inst` names (its first 8, from its
/// debug form) with its origin and last writer: why a descriptor is
/// untraceable.
fn explain_words(
    program: &[DecodedInst],
    sgpr: &HashMap<u8, Origin>,
    writer: &HashMap<u8, usize>,
    inst: &Inst,
) -> String {
    let first = match inst {
        Inst::ImageSample { rsrc_sgpr, .. }
        | Inst::ImageGetLod { rsrc_sgpr, .. }
        | Inst::ImageLoad { rsrc_sgpr, .. }
        | Inst::ImageGetResInfo { rsrc_sgpr, .. }
        | Inst::ImageStore { rsrc_sgpr, .. }
        | Inst::ImageAtomic { rsrc_sgpr, .. }
        | Inst::ImageBvh64IntersectRay { rsrc_sgpr, .. } => *rsrc_sgpr,
        Inst::BufferLoad { srsrc, .. }
        | Inst::BufferStore { srsrc, .. }
        | Inst::BufferAtomic { srsrc, .. }
        | Inst::SBufferLoadDword { srsrc, .. } => *srsrc,
        _ => return String::new(),
    };
    let mut out = String::new();
    let mut seen_writers = std::collections::HashSet::new();
    let mut queue: Vec<(u8, usize)> = (first..first.saturating_add(8)).map(|r| (r, 0)).collect();
    let mut seen = std::collections::HashSet::new();
    while let Some((r, depth)) = (!queue.is_empty()).then(|| queue.remove(0)) {
        if !seen.insert(r) || seen.len() > 40 {
            continue;
        }
        let o = sgpr.get(&r).cloned().unwrap_or(Origin::Unknown);
        let Some(&i) = writer.get(&r) else {
            out.push_str(&format!("\n    s{r} = {o} <- entry"));
            continue;
        };
        let text = format!("{:?}", program[i].inst);
        out.push_str(&format!("\n    s{r} = {o} <- pc {} {text}", program[i].pc));
        // Follow the SGPRs the writer reads (from its debug form).
        if depth < 4 && seen_writers.insert(i) {
            for key in ["Sgpr(", "sbase: ", "soffset: Some(", "srsrc: "] {
                let mut rest = text.as_str();
                while let Some(at) = rest.find(key) {
                    rest = &rest[at + key.len()..];
                    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                    if let Ok(n) = digits.parse::<u8>() {
                        queue.push((n, depth + 1));
                        if key == "sbase: " {
                            queue.push((n.saturating_add(1), depth + 1));
                        }
                    }
                }
            }
        }
    }
    out
}

fn is_static_base(origin: &Origin) -> bool {
    match origin {
        Origin::User(_) | Origin::Const(_) => true,
        Origin::Pair { lo, hi } => is_static_base(lo) && is_static_base(hi),
        Origin::Add { base, .. } => is_static_base(base),
        _ => false,
    }
}

fn add_delta_origin(o: Origin, delta: i64) -> Origin {
    match o {
        Origin::Const(v) => Origin::Const((v as i64).wrapping_add(delta) as u32),
        Origin::Add { base, delta: d } => {
            let sum = d.wrapping_add(delta);
            if sum == 0 {
                *base
            } else {
                Origin::Add { base, delta: sum }
            }
        }
        Origin::Unknown | Origin::Waterfall => Origin::Unknown,
        other => {
            if delta == 0 {
                other
            } else {
                Origin::Add {
                    base: Box::new(other),
                    delta,
                }
            }
        }
    }
}

fn add_const_origins(a: Origin, b: Origin) -> Origin {
    match (a, b) {
        (Origin::Const(x), Origin::Const(y)) => Origin::Const(x.wrapping_add(y)),
        (o, Origin::Const(c)) | (Origin::Const(c), o) => add_delta_origin(o, i64::from(c)),
        _ => Origin::Unknown,
    }
}

/// The 64-bit address an SGPR pair holds, as an origin: a user pair names
/// its low register; a pair loaded from one table entry names that entry.
/// The memory origin `r` holds, or held before a lane mask overwrote it.
fn loaded_or_shadowed(sgpr: &HashMap<u8, Origin>, r: u8) -> Option<Origin> {
    let loaded = |o: &Origin| {
        matches!(
            o,
            Origin::Load { .. } | Origin::LoadDyn { .. } | Origin::Table { .. }
        )
    };
    match sgpr.get(&r) {
        Some(o) if loaded(o) => Some(o.clone()),
        Some(Origin::Unknown) | None if r < SHADOW => {
            sgpr.get(&(r | SHADOW)).filter(|o| loaded(o)).cloned()
        }
        _ => None,
    }
}

fn pair_origin(sgpr: &HashMap<u8, Origin>, base: u8) -> Origin {
    let get = |r: u8| {
        match sgpr.get(&r) {
            Some(Origin::Unknown) | None if r < SHADOW => sgpr.get(&(r | SHADOW)).cloned(),
            o => o.cloned(),
        }
        .unwrap_or(Origin::Unknown)
    };
    let lo = get(base);
    let hi = get(base + 1);
    pair_from_origins(lo, hi)
}

fn pair_from_origins(lo: Origin, hi: Origin) -> Origin {
    match (&lo, &hi) {
        (Origin::User(a), Origin::User(b)) if *b == a + 1 => lo,
        (
            Origin::Load {
                base: b0,
                offset: o0,
            },
            Origin::Load {
                base: b1,
                offset: o1,
            },
        ) if b0 == b1 && *o1 == o0 + 4 => lo,
        (
            Origin::LoadDyn {
                base: b0,
                offset: o0,
                soff: s0,
            },
            Origin::LoadDyn {
                base: b1,
                offset: o1,
                soff: s1,
            },
        ) if b0 == b1 && s0 == s1 && *o1 == o0 + 4 => lo,
        (
            Origin::Add {
                base: lo_base,
                delta,
            },
            hi_o,
        ) if !matches!(hi_o, Origin::Unknown | Origin::Waterfall) => {
            let folded = pair_from_origins(lo_base.as_ref().clone(), hi_o.clone());
            if matches!(folded, Origin::Unknown) {
                Origin::Unknown
            } else {
                Origin::Add {
                    base: Box::new(folded),
                    delta: *delta,
                }
            }
        }
        (lo_o, hi_o)
            if !matches!(lo_o, Origin::Unknown | Origin::Waterfall)
                && !matches!(hi_o, Origin::Unknown | Origin::Waterfall) =>
        {
            Origin::Pair {
                lo: Box::new(lo),
                hi: Box::new(hi),
            }
        }
        _ => Origin::Unknown,
    }
}

fn describe(
    sgpr: &HashMap<u8, Origin>,
    pc: usize,
    kind: ResourceKind,
    first: u8,
    dwords: u8,
    sampler: Option<u8>,
) -> DescriptorUse {
    let get = |r: u8| sgpr.get(&r).cloned().unwrap_or(Origin::Unknown);
    let resource = get(first);
    let consecutive = |register: u8, words: u8| {
        let first = get(register);
        (1..words).all(|k| match (&first, get(register + k)) {
            (Origin::User(a), Origin::User(b)) => b == a + k,
            (
                Origin::Load { base, offset },
                Origin::Load {
                    base: next,
                    offset: next_offset,
                },
            ) => *base == next && next_offset == offset + 4 * i32::from(k),
            (
                Origin::LoadDyn { base, offset, soff },
                Origin::LoadDyn {
                    base: next,
                    offset: next_offset,
                    soff: next_soff,
                },
            ) => *base == next && *soff == next_soff && next_offset == offset + 4 * i32::from(k),
            (Origin::Waterfall, Origin::Waterfall) => true,
            (Origin::Const(_), Origin::Const(_)) => true,
            (
                Origin::Table { base, offset },
                Origin::Table {
                    base: next,
                    offset: next_offset,
                },
            ) => *base == next && next_offset == offset + 4 * i32::from(k),
            _ => false,
        })
    };
    let sampler_words = sampler.and_then(|r| {
        let words = [get(r), get(r + 1), get(r + 2), get(r + 3)];
        // A sampler built in registers: its first word is a constant and no
        // word comes from memory or user data. Words computed some other way
        // read as 0 (point filtering, no LOD bias, no border colour), which
        // samples close to right instead of dropping the whole dispatch.
        if !matches!(words[0], Origin::Const(_))
            || words
                .iter()
                .any(|w| !matches!(w, Origin::Const(_) | Origin::Unknown))
        {
            return None;
        }
        Some(words.map(|w| match w {
            Origin::Const(v) => v,
            _ => 0,
        }))
    });
    DescriptorUse {
        pc,
        kind,
        resource,
        contiguous: consecutive(first, dwords),
        sampler: sampler.map(get),
        sampler_words,
        sampler_contiguous: sampler.is_some_and(|r| consecutive(r, 4)),
        dim: ImageDim::D2,
        compare: false,
        why: None,
        first_sgpr: first,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_traced_table_wins_over_a_constant_where_paths_meet() {
        let load = Origin::Load {
            base: Box::new(Origin::Pair {
                lo: Box::new(Origin::User(5)),
                hi: Box::new(Origin::Const(0)),
            }),
            offset: 0x2f0,
        };
        let mut mine: HashMap<u8, Origin> = [
            (4, Origin::Const(0x8800_0000)),
            (6, Origin::User(6)),
            (7, Origin::Const(1)),
        ]
        .into();
        let other: HashMap<u8, Origin> = [
            (4, load.clone()),
            (6, Origin::User(9)),
            (7, Origin::Const(2)),
        ]
        .into();
        merge_origins(&mut mine, &other);
        assert_eq!(mine[&4], load);
        assert_eq!(mine[&6], Origin::User(6));
        assert_eq!(mine[&7], Origin::Const(1));
    }
    use crate::rdna2::decode_program;
    use crate::rdna2::encode::*;

    #[test]
    fn nested_runtime_table_requires_descriptor_lookup() {
        let table = Origin::Table {
            base: Box::new(Origin::User(10)),
            offset: 8,
        };
        let mut use_ = DescriptorUse {
            pc: 567,
            kind: ResourceKind::SampledImage,
            resource: Origin::LoadDyn {
                base: Box::new(Origin::User(10)),
                offset: 0,
                soff: Box::new(Origin::Shl {
                    base: Box::new(table.clone()),
                    shift: 5,
                }),
            },
            contiguous: true,
            sampler: None,
            sampler_words: None,
            sampler_contiguous: true,
            dim: ImageDim::D2,
            compare: false,
            why: None,
            first_sgpr: 0,
        };
        assert!(has_unknown(&use_.resource));
        assert!(!use_.from_table());
        if lookup_enabled() {
            assert!(use_.looked_up());
        }
        use_.resource = table.clone();
        assert!(use_.from_table());
        assert!(!use_.looked_up());
        use_.resource = Origin::Table {
            base: Box::new(table),
            offset: 0,
        };
        assert!(!use_.from_table());
        if lookup_enabled() {
            assert!(use_.looked_up());
        }
    }

    #[test]
    fn buffer_descriptor_loaded_from_a_user_table() {
        // s_load_dwordx4 s[8:11], s[2:3], 0x20 ; buffer_load_dword v1, v0, s[8:11]
        let prog = [
            s_load_dwordx4(8, 2, 0x20)[0],
            s_load_dwordx4(8, 2, 0x20)[1],
            buffer_load_dword(1, 0, 8, 0)[0],
            buffer_load_dword(1, 0, 8, 0)[1],
            s_endpgm(),
        ];
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        assert_eq!(uses.len(), 1);
        assert_eq!(uses[0].kind, ResourceKind::Buffer);
        assert_eq!(uses[0].table_slot(), Some((2, 0x20)));
        assert!(uses[0].contiguous);
        assert_eq!(uses[0].resource.to_string(), "[s2]+0x20");
    }

    #[test]
    fn descriptors_through_two_tables_and_direct_user_sgprs() {
        // s[4:5] = [s0:1]+0x10 (a table pointer), then a V# from [s4:5]+0x40;
        // a second buffer straight from user SGPRs s[12:15].
        let mut prog = Vec::new();
        prog.extend_from_slice(&s_load_dwordx2(4, 0, 0x10));
        prog.extend_from_slice(&s_load_dwordx4(8, 4, 0x40));
        prog.extend_from_slice(&buffer_load_dword(1, 0, 8, 0));
        prog.extend_from_slice(&buffer_store_dword(1, 0, 12, 0));
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        assert_eq!(uses[0].resource.to_string(), "[[s0]+0x10]+0x40");
        assert_eq!(
            uses[0].table_slot(),
            None,
            "nested: not a single root table"
        );
        assert_eq!(uses[1].resource, Origin::User(12));
        assert!(uses[1].contiguous);
    }

    #[test]
    fn a_descriptor_nulled_by_or_keeps_its_table_origin() {
        // s_load_dwordx4 s[8:11], s[4:5], 0x40 ; s_or_b64 s[8:9], s[22:23], s[8:9]
        // (the title's conditional null) ; buffer_load_dword v1, v0, s[8:11]
        let s_or_b64 = |dst: u8, a: u8, b: u8| -> u32 {
            (0b10 << 30)
                | (0x11 << 23)
                | (u32::from(dst) << 16)
                | (u32::from(b) << 8)
                | u32::from(a)
        };
        let mut prog = Vec::new();
        prog.extend_from_slice(&s_load_dwordx4(8, 4, 0x40));
        prog.push(s_or_b64(8, 22, 8));
        prog.extend_from_slice(&buffer_load_dword(1, 0, 8, 0));
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        assert_eq!(uses[0].resource.to_string(), "[s4]+0x40");
        assert!(uses[0].contiguous);

        // A compare that wrote s[8:9] on another path leaves the loaded
        // words in its shadow.
        let v_cmp_ne_u64_e64 = |sdst: u8, a: u8| -> [u32; 2] {
            // VOP3 v_cmp_ne_u64 (0xe5), src1 inline 0.
            [
                (0b110101 << 26) | (0xe5 << 16) | u32::from(sdst),
                u32::from(a) | (128 << 9),
            ]
        };
        let mut prog = Vec::new();
        prog.extend_from_slice(&s_load_dwordx4(8, 4, 0x40));
        prog.extend_from_slice(&v_cmp_ne_u64_e64(8, 20));
        prog.push(s_or_b64(8, 22, 8));
        prog.extend_from_slice(&buffer_load_dword(1, 0, 8, 0));
        prog.push(s_endpgm());
        let decoded = decode_program(&prog).unwrap();
        assert!(
            decoded
                .iter()
                .any(|d| matches!(d.inst, crate::rdna2::Inst::VCmp { dst: Some(8), .. })),
            "{decoded:?}"
        );
        let uses = trace_descriptors(&decoded);
        assert_eq!(uses[0].resource.to_string(), "[s4]+0x40");
        assert!(uses[0].contiguous);

        // An OR of two other registers is still computed.
        let mut prog = Vec::new();
        prog.extend_from_slice(&s_load_dwordx4(8, 4, 0x40));
        prog.push(s_or_b64(8, 22, 24));
        prog.extend_from_slice(&buffer_load_dword(1, 0, 8, 0));
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        assert!(!uses[0].contiguous);
    }

    #[test]
    fn a_descriptor_spilled_to_vgpr_lanes_keeps_its_origin() {
        use crate::alu::ValuOp;
        use crate::rdna2::{Inst, Vop3Mods};
        let lane_op = |op: ValuOp, dst: u8, a: Operand, lane: u32| DecodedInst {
            pc: 0,
            len_dw: 2,
            inst: Inst::Valu {
                op,
                dst,
                sdst: None,
                src: [a, Operand::InlineInt(lane as i32), Operand::InlineInt(0)],
                mods: Vop3Mods::default(),
                opsel: 0,
            },
        };
        let mut head = s_load_dwordx4(8, 4, 0x40).to_vec();
        head.push(s_endpgm());
        let mut prog = decode_program(&head).unwrap();
        prog.pop();
        for k in 0..4u8 {
            prog.push(lane_op(
                ValuOp::WritelaneB32,
                48,
                Operand::Sgpr(8 + k),
                u32::from(k) + 28,
            ));
        }
        // The registers are reused, then the descriptor comes back.
        let mut clobber = vec![s_add_u32(8, 0, 1), s_add_u32(9, 0, 1)];
        clobber.push(s_endpgm());
        let mut c = decode_program(&clobber).unwrap();
        c.pop();
        prog.extend(c);
        for k in 0..4u8 {
            prog.push(lane_op(
                ValuOp::ReadlaneB32,
                20 + k,
                Operand::Vgpr(48),
                u32::from(k) + 28,
            ));
        }
        let mut tail = buffer_load_dword(1, 0, 20, 0).to_vec();
        tail.push(s_endpgm());
        prog.extend(decode_program(&tail).unwrap());
        let uses = trace_descriptors(&prog);
        assert_eq!(uses[0].resource.to_string(), "[s4]+0x40");
        assert!(uses[0].contiguous);
    }

    #[test]
    fn a_computed_descriptor_is_unknown() {
        let mut prog = vec![s_add_u32(8, 0, 1)];
        prog.extend_from_slice(&buffer_load_dword(1, 0, 8, 0));
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        assert_eq!(uses[0].resource, Origin::Unknown);
        assert!(!uses[0].contiguous);
    }

    #[test]
    fn user_sgpr_with_const_high_word_pairs_for_table_load() {
        // s_mov_b32 s4, s2 ; s_mov_b32 s5, 0 ; s_load_dwordx8 s[8:15], s[4:5], 0x20
        // image_sample_l v[0:3], v[0:1], s[8:15], s[16:19]
        let mut prog = vec![
            s_mov_b32(4, 2),
            s_mov_b32(5, 128), // inline 0
        ];
        prog.extend_from_slice(&s_load_dwordx8(8, 4, 0x20));
        prog.extend_from_slice(&image_sample_l_2d(0, 0, 8, 16, 0xf));
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        assert_eq!(uses.len(), 1);
        assert_eq!(uses[0].resource.to_string(), "[(s2:#0x0)]+0x20");
        assert!(uses[0].contiguous);
    }

    #[test]
    fn sadd_and_saddc_offset_user_pair_for_table_load() {
        // s_add_u32 s4, s0, 0x40 (inline int 128+64 = 192)
        // s_addc_u32 s5, s1, 0
        // s_load_dwordx8 s[8:15], s[4:5], 0x20
        // image_sample_l v[0:3], v[0:1], s[8:15], s[16:19]
        let s_addc_u32 = (0b10u32 << 30) | (0x04 << 23) | (5 << 16) | (128 << 8) | 1;
        let mut prog = vec![s_add_u32(4, 0, 128 + 64), s_addc_u32];
        prog.extend_from_slice(&s_load_dwordx8(8, 4, 0x20));
        prog.extend_from_slice(&image_sample_l_2d(0, 0, 8, 16, 0xf));
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        assert_eq!(uses.len(), 1);
        assert_eq!(uses[0].resource.to_string(), "[s0+0x40]+0x20");
        assert!(uses[0].contiguous);
    }

    #[test]
    fn inline_constant_sampler_captures_all_four_words() {
        let s_movk_i32 = |dst: u8, simm16: i16| -> u32 {
            (0b1011u32 << 28) | ((dst as u32) << 16) | (simm16 as u16 as u32)
        };
        let mut prog = vec![
            s_movk_i32(16, 0x400),
            s_mov_b32(17, 128 + 1),
            s_movk_i32(18, 0x1234),
            s_mov_b32(19, 128),
        ];
        prog.extend_from_slice(&s_load_dwordx8(8, 0, 0x20));
        prog.extend_from_slice(&image_sample_l_2d(0, 0, 8, 16, 0xf));
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        assert_eq!(uses.len(), 1);
        assert_eq!(uses[0].sampler, Some(Origin::Const(0x400)));
        assert_eq!(uses[0].sampler_words, Some([0x400, 1, 0x1234, 0]));
        assert!(uses[0].contiguous);
    }

    #[test]
    fn sampler_words_fold_scalar_ops_and_unknown_words_read_as_zero() {
        let s_movk_i32 = |dst: u8, simm16: i16| -> u32 {
            (0b1011u32 << 28) | ((dst as u32) << 16) | (simm16 as u16 as u32)
        };
        // s_or_b32 dst, ssrc0, ssrc1 (SOP2 opcode 0x10).
        let s_or_b32 = |dst: u8, a: u8, b: u8| -> u32 {
            (0b10u32 << 30) | (0x10 << 23) | ((dst as u32) << 16) | ((b as u32) << 8) | a as u32
        };
        let mut prog = vec![
            s_movk_i32(16, 0x90),
            s_or_b32(16, 16, 128 + 2),
            // s17 comes from VCC (unknown): it reads as 0.
            s_mov_b32(17, 106),
            s_movk_i32(18, 0x1234),
            s_mov_b32(19, 128),
        ];
        prog.extend_from_slice(&s_load_dwordx8(8, 0, 0x20));
        prog.extend_from_slice(&image_sample_l_2d(0, 0, 8, 16, 0xf));
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        assert_eq!(uses[0].sampler, Some(Origin::Const(0x92)));
        assert_eq!(uses[0].sampler_words, Some([0x92, 0, 0x1234, 0]));
    }

    #[test]
    fn readfirstlane_propagates_traceable_vgpr_origin_and_keeps_waterfall_for_untraced() {
        // v_mov_b32 v0, s4 (VOP1 opcode 0x01, src0 = 4)
        let v_mov_b32_s = |vdst: u8, ssrc: u8| -> u32 {
            (0b0111_111u32 << 25) | ((vdst as u32) << 17) | (0x01 << 9) | ssrc as u32
        };
        // v_readfirstlane_b32 sdst, vsrc (VOP1 opcode 0x02, src0 = 256 + vsrc)
        let v_readfirstlane = |sdst: u8, vsrc: u8| -> u32 {
            (0b0111_111u32 << 25) | ((sdst as u32) << 17) | (0x02 << 9) | (256 + vsrc as u32)
        };
        let mut prog = vec![
            v_mov_b32_s(0, 4),
            v_readfirstlane(16, 0),
            v_readfirstlane(20, 1),
        ];
        prog.extend_from_slice(&s_load_dwordx8(8, 0, 0x20));
        prog.extend_from_slice(&image_sample_l_2d(0, 0, 8, 16, 0xf));
        prog.extend_from_slice(&image_sample_l_2d(0, 0, 8, 20, 0xf));
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        assert_eq!(uses.len(), 2);
        assert_eq!(uses[0].sampler, Some(Origin::User(4)));
        assert_eq!(uses[1].sampler, Some(Origin::Waterfall));
    }
}
