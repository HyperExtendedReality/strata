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

use crate::fast_hash::HashMap;
use std::fmt;
use std::sync::Arc;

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

/// A number a shader works out from scalar buffers: which descriptor of a
/// table a material uses. The host can work it out as the shader will.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Number {
    Is(Origin),
    /// A dword of the buffer whose V# is at `buffer`, at the byte `at` plus
    /// another number.
    Read {
        buffer: Origin,
        at: i32,
        plus: Option<Arc<Number>>,
    },
    Of(NumberOp, Arc<Number>, Arc<Number>),
}

/// How [`Number::Of`] joins two numbers, as the scalar unit does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumberOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Shl,
    Shr,
}

impl NumberOp {
    pub fn of(self, a: u32, b: u32) -> u32 {
        match self {
            NumberOp::Add => a.wrapping_add(b),
            NumberOp::Sub => a.wrapping_sub(b),
            NumberOp::Mul => a.wrapping_mul(b),
            NumberOp::And => a & b,
            NumberOp::Or => a | b,
            NumberOp::Shl => a.wrapping_shl(b & 31),
            NumberOp::Shr => a.wrapping_shr(b & 31),
        }
    }
}

impl Number {
    /// Reads and sums it takes.
    fn size(&self) -> usize {
        match self {
            Number::Is(_) => 1,
            Number::Read { plus, .. } => 1 + plus.as_ref().map_or(0, |p| p.size()),
            Number::Of(_, a, b) => 1 + a.size() + b.size(),
        }
    }
}

/// The largest [`Number`] followed.
const NUMBER_SIZE: usize = 24;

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
    /// The words another path built in the same registers ([`Self::other_sampler`]).
    sampler_arm: Option<[u32; 4]>,
    sampler_contiguous: bool,
    /// The image class the instruction addresses (`D2` for non-images).
    pub dim: ImageDim,
    /// A depth-comparison sample (`image_sample_c*`): Vulkan needs a
    /// comparison sampler for it.
    pub compare: bool,
    /// A 64-bit image atomic: it needs the image's `R64_UINT` view, so it
    /// never shares a slot with a plain store.
    pub wide_atomic: bool,
    /// With `STRATA_TRACE_ORIGINS` set: for a descriptor whose dwords are
    /// not traceable, each dword's origin and the instruction that last
    /// wrote it (diagnostics only).
    pub why: Option<String>,
    /// The first SGPR of the descriptor at the instruction.
    pub first_sgpr: u8,
    /// The branch taken picks the descriptor: two paths traced it to
    /// different places.
    pub split: bool,
    /// Of a table's descriptor ([`Origin::Table`]): what its place in the
    /// table was read from, where the trace knows. The table is entered by it,
    /// not bound: another path may have picked another.
    pub picked: Option<Arc<Number>>,
    /// What the origin trees say ([`Self::classified`]): read on every bind,
    /// where walking the boxed trees was 4% of the replay thread (run G296).
    classes: u8,
}

/// [`DescriptorUse::resource`] holds something the host cannot read.
const UNKNOWN_RESOURCE: u8 = 1;
/// The resource is a run-time table pick from a base the host can read.
const TABLE_RESOURCE: u8 = 2;
/// The sampler is a run-time pick from a table base the host can read.
const TABLE_SAMPLER: u8 = 4;

impl DescriptorUse {
    /// Records what the binder asks of [`Self::resource`] and
    /// [`Self::sampler`]; to be called again by whoever changes either.
    fn classified(mut self) -> Self {
        self.classes = self.classify();
        self
    }

    fn classify(&self) -> u8 {
        let mut c = 0;
        if has_unknown(&self.resource) {
            c |= UNKNOWN_RESOURCE;
        }
        if matches!(&self.resource, Origin::Table { base, .. } if !has_unknown(base)) {
            c |= TABLE_RESOURCE;
        }
        if matches!(&self.sampler, Some(Origin::Table { base, offset: 0 }) if !has_unknown(base)) {
            c |= TABLE_SAMPLER;
        }
        c
    }

    fn class(&self, which: u8) -> bool {
        debug_assert_eq!(
            self.classes,
            self.classify(),
            "resource or sampler changed after it was classified"
        );
        self.classes & which != 0
    }

    /// The base of the sampler table this use's S# is picked from at run time
    /// (`s_load_dwordx4` with a computed offset). The shader finds which entry
    /// it loaded, so a decal's border sampler is not replaced by the table's
    /// first (run G294: a repeating one tiled every tattoo over a whole body).
    pub fn sampler_table(&self) -> Option<&Origin> {
        match &self.sampler {
            Some(Origin::Table { base, offset: 0 })
                if self.kind == ResourceKind::SampledImage
                    && !self.compare
                    && self.sampler_words.is_none()
                    && self.sampler_contiguous
                    && self.class(TABLE_SAMPLER) =>
            {
                Some(base)
            }
            _ => None,
        }
    }

    /// The S# another path built in the registers of a sampler built there:
    /// the first word that tells the two apart, and that S#. The title's
    /// deferred programs clamp or repeat a texture so, by a constant; bound as
    /// one path had it, a logo that is there once covered the whole shirt. The
    /// use has one more slot for it, after its own ([`Self::arm_slot`]).
    pub fn other_sampler(&self) -> Option<(u8, [u32; 4])> {
        let (mine, other) = (self.sampler_words?, self.sampler_arm?);
        if self.kind != ResourceKind::SampledImage || self.compare {
            return None;
        }
        let word = (0..4).find(|&i| mine[i] != other[i])?;
        Some((word as u8, other))
    }

    /// The slot of [`Self::other_sampler`], for a use whose first is `slot`.
    pub fn arm_slot(&self, slot: u32) -> u32 {
        slot + self.span()
    }

    /// The slots its image takes.
    fn span(&self) -> u32 {
        if self.from_table() && !self.in_shared_table() {
            TABLE_SLOTS + 1
        } else {
            1
        }
    }

    /// Whether the shader picks this descriptor from a table at run time
    /// ([`Origin::Table`]): its binding spans [`TABLE_SLOTS`] + 1 slots.
    pub fn from_table(&self) -> bool {
        self.contiguous && self.class(TABLE_RESOURCE)
    }

    /// Whether this image is read through the shared table (set 1,
    /// [`SHARED_IMAGES`]), found by its T#'s words: sampled or fetched, and
    /// picked from a table at run time or not traceable. A table's use then
    /// takes one slot of its own, for its sampler.
    pub fn in_shared_table(&self) -> bool {
        matches!(
            self.kind,
            ResourceKind::SampledImage | ResourceKind::LoadedImage
        ) && lookup_enabled()
            && (self.from_table() || self.looked_up())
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
            && (!self.contiguous || self.class(UNKNOWN_RESOURCE))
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

/// Sampler slots holding the first entries of the sampler table a shader
/// picks its S# from at run time ([`DescriptorUse::sampler_table`]): one block
/// for the whole stage set, at the end of the sampler array, as the title has
/// one sampler heap.
pub const SAMPLER_PICKS: u32 = 32;
pub const SAMPLER_PICK_BASE: u32 = MAX_IMAGE_SLOTS - SAMPLER_PICKS;

/// Slots past [`MAX_IMAGE_SLOTS`] in every storage-image array of set 0 kept
/// for storage T#s looked up by their words ([`dynamic`]): looked-up position
/// `p` is slot `DYN_BASE + p` in the array of the T#'s own class.
pub const DYN_SLOTS: u32 = 128;
pub const DYN_BASE: u32 = MAX_IMAGE_SLOTS;

/// Images of each class in the shared table: one set for the device's life, updated in place, which
/// looked-up T#s that are sampled or fetched index. Slot 0 is the zero image. With 8192 the scenes
/// of run G275 filled the table, and entries still on the screen went for others every frame (8,000
/// a quarter minute): walls and skin read as black. Those of run G278 filled 32,768 as well.
pub const SHARED_IMAGES: u32 = 65_536;
/// Set in an image instruction's `slot` when its `slot_index` is a slot of
/// the shared table; the other bits are its own set-0 slot, which holds its
/// sampler.
pub const SHARED_SLOT: u32 = 1 << 31;

/// `STRATA_DYN_LOOKUP=0` turns [`DescriptorUse::looked_up`] off: such
/// images then keep the default image and the binder skips their work. So
/// does a device without descriptor indexing ([`disable_lookup`]).
pub fn lookup_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !NO_LOOKUP.load(std::sync::atomic::Ordering::Relaxed)
        && *ON.get_or_init(|| std::env::var("STRATA_DYN_LOOKUP").map_or(true, |v| v.trim() != "0"))
}

static NO_LOOKUP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The device cannot index the shared table (called before any translation).
pub fn disable_lookup() {
    NO_LOOKUP.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The table shaders look up, by their words, the T#s whose dwords reach them from nowhere a host
/// binding can read (loaded from an address the program works out, picked from a table at run time,
/// built by scalar ALU, chosen between definitions). The console reads whatever the SGPRs hold, so
/// the shader hashes those words, takes the slot the host put their image in, and on a miss reads
/// the zero image and asks the host for them through a ring.
///
/// Two buffers, whose addresses the shader reads from a uniform block: the
/// groups (GPU memory: every pixel reads them), and the requests (host
/// memory: the host polls them). A group holds four T#s as four tags, then
/// four slots; two vector loads look at a whole group, where comparing the
/// eight words of four buckets took 36 loads, over PCIe.
pub mod dynamic {
    /// Groups a lookup can start at (a power of two); one more follows them,
    /// so the group after the last is there too.
    pub const GROUPS: u32 = 65_536;
    /// Bytes of a group: four tags, then four slots (0: an empty cell).
    pub const GROUP: u32 = 32;
    pub const CELLS: u32 = 4;
    /// Groups a lookup reads: the hash's, then the next.
    pub const PROBES: u32 = 2;
    pub const GROUP_BYTES: u32 = (GROUPS + PROBES - 1) * GROUP;

    /// Set in a slot of an image the host means to let go: it is read as
    /// before, and asked for as if it were missing. What nobody asks for then
    /// is not in use.
    pub const ASK: u32 = 1 << 31;

    /// Dword 0 counts every request ever written ([`REQUESTS`]), wrapping.
    pub const HEADER: u32 = 0;
    /// One bit per hash value modulo `REQUESTED_BITS`: set by the first
    /// request of words with that hash, all cleared by the host at each take
    /// that found requests, so one invocation asks for words once.
    pub const REQUESTED: u32 = 16;
    pub const REQUESTED_BITS: u32 = 8192;
    /// The requests, a ring of [`MAX_REQUESTS`] records of [`RECORD`] bytes,
    /// request `n` at record `n % MAX_REQUESTS`: dword 0 is `n + 1`, written
    /// last behind a device memory barrier; dword 1 the bank and the number
    /// of words above bit 8; then the words.
    pub const REQUESTS: u32 = REQUESTED + REQUESTED_BITS / 8;
    pub const RECORD: u32 = 48;
    pub const MAX_REQUESTS: u32 = 1024;
    /// Where invocations that do not ask write instead (their atomics and
    /// record stores land here, which nothing reads): stores carry no
    /// condition in the translation, so they go to an address nothing reads.
    pub const SINK: u32 = REQUESTS + MAX_REQUESTS * RECORD;
    pub const SINK_BYTES: u32 = 64;
    pub const REQUEST_BYTES: u32 = SINK + SINK_BYTES;

    /// Banks: the image classes a T# is sampled or fetched as (in the order
    /// of `spirv::IMAGE_DIMS`), then T#s written.
    pub const STORAGE: u32 = 4;
    pub const BANKS: u32 = 5;
    /// The bank of T#s read as class `dim`.
    pub fn bank_of(dim: super::ImageDim) -> u32 {
        match dim {
            super::ImageDim::D2 => 0,
            super::ImageDim::D3 => 1,
            super::ImageDim::Cube => 2,
            super::ImageDim::D2Array => 3,
        }
    }

    pub const HASH_SEED: u32 = 0x811C_9DC5;
    pub const HASH_PRIME: u32 = 0x0100_0193;
    pub const TAG_SEED: u32 = 0x9E37_79B9;
    pub const TAG_PRIME: u32 = 0x85EB_CA6B;

    /// Which group `words` of `bank` are looked for from (its low bits):
    /// FNV-1a over the words, folded.
    pub fn hash(bank: u32, words: &[u32]) -> u32 {
        let h = words
            .iter()
            .fold(HASH_SEED ^ bank, |h, &w| (h ^ w).wrapping_mul(HASH_PRIME));
        h ^ h >> 15
    }

    /// What a cell holding `words` of `bank` is known by: a second hash,
    /// built another way, so two T#s sharing a group and a tag are not to be
    /// expected (the host says so if it ever holds such a pair).
    pub fn tag(bank: u32, words: &[u32]) -> u32 {
        let t = words.iter().fold(TAG_SEED ^ bank, |t, &w| {
            t.wrapping_add(w).wrapping_mul(TAG_PRIME)
        });
        t ^ t >> 16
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
    let mut shared = HashMap::default();
    let (mut textures, mut storage) = (texture_base, storage_base);
    uses.iter()
        .map(|u| {
            let key = (
                u.kind,
                &u.resource,
                &u.sampler,
                u.sampler_words,
                u.other_sampler(),
                u.dim,
                u.compare,
                u.wide_atomic,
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
            let span = u.span() + u32::from(u.other_sampler().is_some());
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
    trace_descriptors_as(program, wave32_masks(program))
}

/// [`trace_descriptors`] of a program whose lane masks are one SGPR wide, or
/// two.
pub fn trace_descriptors_as(program: &[DecodedInst], wave32: bool) -> Vec<DescriptorUse> {
    let mut sgpr: Regs = (0..32u8)
        .map(|n| (n, Origin::User(n)))
        .collect::<HashMap<_, _>>()
        .into();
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
    let mut writer: HashMap<u8, usize> = HashMap::default();
    // SGPRs the program spilled to VGPR lanes (`v_writelane_b32`), by VGPR and
    // lane, for the `v_readlane_b32` that brings them back.
    let mut lanes: HashMap<(u8, u32), Origin> = HashMap::default();
    // Uniform/SGPR-copied VGPRs (`v_mov_b32`) for `v_readfirstlane_b32`.
    let mut vgpr: HashMap<u8, Origin> = HashMap::default();
    let mut traced = 0usize;

    // The register states forward branches carry to their targets, and
    // whether the instruction before ends its path (`s_branch`,
    // `s_endpgm`): at a target the states merge ([`merge_origins`]), and a
    // target reached only by branches takes theirs instead of what the
    // straight-line walk carried over the jump. Without it the lighting
    // shaders of run G50 read their tables at (0x88000000:0x88000000), a
    // constant pair a skipped block set, in place of [[s5]+0x2f0]: 60-odd
    // textures a draw, 700,000 null views every 15 s, a black scene.
    let back_targets: crate::fast_hash::HashSet<usize> = program
        .iter()
        .filter_map(|di| forward_target(&di.inst).filter(|&t| t <= di.pc))
        .collect();
    let mut incoming: HashMap<usize, (Regs, HashMap<u8, Origin>)> = HashMap::default();
    let mut dead = false;
    let looped = loop_vgpr_writes(program);

    for (at, di) in program.iter().enumerate() {
        if let Some((merged, merged_v)) = incoming.remove(&di.pc) {
            if dead {
                sgpr = merged;
                vgpr = merged_v;
            } else {
                merge_origins(&mut sgpr, &merged);
                merge_vgprs(&mut vgpr, &merged_v);
            }
            dead = false;
        } else if dead && back_targets.contains(&di.pc) {
            // Reordered loop body entered only via a backward branch after
            // `s_branch`/`s_endpgm`: resume tracing so `ssa.rs` has a slot plan
            // for every `image_*` instruction it lowers (G171/G179: 51-52 PSOs
            // panicked at `ssa.rs:3512`).
            dead = false;
        }
        if !dead && let Some(t) = forward_target(&di.inst).filter(|&t| t > di.pc) {
            match incoming.get_mut(&t) {
                Some((s, v)) => {
                    merge_origins(s, &sgpr);
                    merge_vgprs(v, &vgpr);
                }
                None => {
                    incoming.insert(t, (sgpr.clone(), vgpr.clone()));
                }
            }
        }
        // Keep `dead` across unreachable padding (`s_nop`, etc.) until the
        // next reachable forward branch target; otherwise a dead branch's
        // descriptor overwrite merges into the live join block (G168:
        // eae6ea8a45fcc247 pc 632 -> pc 642 s_branch -> pc 643 s_nop -> pc 644
        // poisoned s[4:5] with [s5+0x290] across 64+ image loads).
        // A loop's head also runs with what its body left behind.
        if let Some(written) = looped.get(&di.pc) {
            vgpr.retain(|v, o| self::traced(o) || !written.contains(v));
        }
        let was_dead = dead;
        if matches!(di.inst, Inst::SBranch { .. } | Inst::SEndpgm) {
            dead = true;
        }
        if was_dead {
            continue;
        }
        let mut next_add_dst = None;
        let unsure = unsure_result(&sgpr, &di.inst);
        let number = number_result(&sgpr, &di.inst);
        let split = split_copies(&sgpr, &di.inst);
        // Any other write of a VGPR ends what a `v_mov_b32` left in it. Kept,
        // the console's bindless loops (`v_lshlrev_b32 v24, 5, v22`,
        // `v_readfirstlane_b32 s4, v24`, `s_load_dwordx4 s[4:7], s[10:11], s4`)
        // took a number an earlier `v_mov_b32 v24, 10000.0` wrote for their
        // table offset (run G252: descriptors 1 GiB past the table, and a
        // read of one of them that faulted).
        if !matches!(di.inst, Inst::VMovB32 { .. }) {
            vgpr_writes(&di.inst, |v| {
                vgpr.remove(&v);
            });
        }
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
                let picked = soffset.and_then(|r| sgpr.numbers.get(&r).cloned());
                let soff_origin = soffset.map(|r| match sgpr.get(&r) {
                    // Its value is known as the shader runs only.
                    Some(o) if !sgpr.unsure.contains(&r) => o.clone(),
                    _ => Origin::Unknown,
                });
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
                if let Some(p) = picked {
                    sgpr.picked.insert(*dst, p);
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
                // A wave32 program's `_b32` forms decode as these too.
                if !(wave32
                    && matches!(
                        di.inst,
                        Inst::SAndSaveExecB64 { .. } | Inst::SOrSaveExecB64 { .. }
                    ))
                {
                    put_mask(&mut sgpr, &mut writer, explain, at, dst + 1);
                }
            }
            Inst::VCmp { dst: Some(d), .. } => {
                put_mask(&mut sgpr, &mut writer, explain, at, *d);
                if !wave32 {
                    put_mask(&mut sgpr, &mut writer, explain, at, d + 1);
                }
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
            Inst::Ext(x) if let Some((crate::ext::Mem::Buffer { srsrc, .. }, _)) = x.memory() => {
                uses.push(describe(&sgpr, di.pc, ResourceKind::Buffer, srsrc, 4, None));
            }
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
                dst,
                count,
                srsrc,
                offset,
                soffset,
            } => {
                uses.push(describe(
                    &sgpr,
                    di.pc,
                    ResourceKind::Buffer,
                    *srsrc,
                    4,
                    None,
                ));
                let buffer = uses
                    .last()
                    .filter(|u| u.contiguous && self::traced(&u.resource))
                    .map(|u| u.resource.clone());
                let plus = soffset.map(|r| sgpr.number(&Operand::Sgpr(r)));
                let small = plus
                    .as_ref()
                    .is_none_or(|p| p.as_ref().is_some_and(|p| p.size() < NUMBER_SIZE));
                let number = buffer.filter(|_| small).zip(Some(plus.flatten()));
                for k in 0..*count {
                    put(
                        &mut sgpr,
                        &mut writer,
                        explain,
                        at,
                        dst + k,
                        Origin::Unknown,
                    );
                    if let Some((buffer, plus)) = number.clone() {
                        let read = Number::Read {
                            buffer,
                            at: offset + 4 * i32::from(k),
                            plus,
                        };
                        sgpr.numbers.insert(dst + k, Arc::new(read));
                    }
                }
            }
            Inst::Valu { sdst: Some(d), .. } => {
                put_mask(&mut sgpr, &mut writer, explain, at, *d);
                if !wave32 {
                    put_mask(&mut sgpr, &mut writer, explain, at, d + 1);
                }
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
                u.wide_atomic = matches!(&di.inst, Inst::ImageAtomic { op, dmask, .. }
                    if crate::rdna2::wide_image_atomic(*op, *dmask));
                // The branch taken picked the image: bind the other one too
                // ([`other_path`]).
                let other = other_path(&sgpr, &u, *rsrc_sgpr);
                uses.push(u);
                uses.extend(other);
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
        if let Some(dst) = unsure {
            sgpr.unsure.insert(dst);
        }
        if let Some((dst, n)) = number {
            sgpr.numbers.insert(dst, n);
        }
        for (dst, other) in split.into_iter().flatten() {
            sgpr.split.insert(dst, other);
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

/// Whether the program's lane masks are one SGPR wide (console wave32): it
/// writes one to an odd SGPR, which a wave64 program cannot (64-bit scalar
/// destinations are pairs from an even one), or makes whole quads of
/// `exec_lo` alone. Then `v_cmp s7, ..` leaves `s8`
/// alone: taken as a pair, it dropped the descriptor at `s[8:15]` of the
/// cloud reconstruction's history gathers, which then read zeros.
pub(crate) fn wave32_masks(program: &[DecodedInst]) -> bool {
    // `vcc_hi` and `exec_hi` are odd by name, not by width.
    let odd = |d: u8| d & 1 == 1 && d != 107 && d != 127;
    program.iter().any(|di| match di.inst {
        Inst::VCmp { dst: Some(d), .. } | Inst::Valu { sdst: Some(d), .. } => odd(d),
        Inst::SAndSaveExecB64 { dst, .. } | Inst::SOrSaveExecB64 { dst, .. } => odd(dst),
        // How a wave32 pixel shader turns its helper lanes on.
        Inst::Salu {
            op: crate::alu::SaluOp::WqmB32,
            dst: 126,
            ..
        } => true,
        _ => false,
    })
}

/// The SGPRs' origins at a point of the trace.
#[derive(Clone, Default)]
struct Regs {
    at: HashMap<u8, Origin>,
    /// Registers one of the paths that met left with a value the trace does
    /// not know (or with another one). As a table's base the traced value
    /// still stands, as the other path's is most often a mask or a number.
    /// As an offset it does not: a buffer-loaded texture index took the
    /// place of the second dword of an old T# (run G265,
    /// `PS_DeferredPedTexturedNC`: thousands of reads of zeros every 15 s).
    unsure: crate::fast_hash::HashSet<u8>,
    /// Registers traced to two different places on the paths that met: a
    /// descriptor in them is picked by the branch taken. The place `at` does
    /// not hold (`None`: there are several).
    split: HashMap<u8, Option<Origin>>,
    /// Registers the paths that met left with two numbers: the one `at` does
    /// not hold (`None`: there are several).
    arms: HashMap<u8, Option<u32>>,
    /// What buffer loads left in registers, and what the place in its table
    /// was read from of a descriptor that starts in one. (Only of the path
    /// walked: a hint of what to have ready.)
    numbers: HashMap<u8, Arc<Number>>,
    picked: HashMap<u8, Arc<Number>>,
}

impl From<HashMap<u8, Origin>> for Regs {
    fn from(at: HashMap<u8, Origin>) -> Self {
        Self {
            at,
            ..Self::default()
        }
    }
}

impl std::ops::Deref for Regs {
    type Target = HashMap<u8, Origin>;
    fn deref(&self) -> &Self::Target {
        &self.at
    }
}

impl std::ops::DerefMut for Regs {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.at
    }
}

impl Regs {
    /// The number in `op`, if the host can work it out.
    fn number(&self, op: &Operand) -> Option<Arc<Number>> {
        let is = |o: Origin| Some(Arc::new(Number::Is(o)));
        match op {
            Operand::Sgpr(r) => self.numbers.get(r).cloned().or_else(|| {
                let o = self.get(r).filter(|o| traced(o))?;
                is(o.clone())
            }),
            Operand::InlineInt(i) => is(Origin::Const(*i as u32)),
            Operand::Literal(v) => is(Origin::Const(*v)),
            _ => None,
        }
    }

    /// Whether a scalar operand is a register the paths left unsure.
    fn unsure(&self, op: &Operand) -> bool {
        matches!(op, Operand::Sgpr(r) if self.unsure.contains(r))
    }
}

/// The register a scalar instruction leaves a number in that comes from a
/// buffer ([`Regs::numbers`]), and that number.
fn number_result(sgpr: &Regs, inst: &Inst) -> Option<(u8, Arc<Number>)> {
    use crate::alu::SaluOp;
    use NumberOp::*;
    let of = |op, dst: &u8, a: &Operand, b: &Operand| {
        let read = |o: &Operand| matches!(o, Operand::Sgpr(r) if sgpr.numbers.contains_key(r));
        if !read(a) && !read(b) {
            return None;
        }
        let n = Number::Of(op, sgpr.number(a)?, sgpr.number(b)?);
        (n.size() <= NUMBER_SIZE).then(|| (*dst, Arc::new(n)))
    };
    match inst {
        Inst::SMovB32 {
            dst,
            src0: Operand::Sgpr(r),
        } => Some((*dst, sgpr.numbers.get(r)?.clone())),
        Inst::SLshlB32 { dst, src0, shift } => of(Shl, dst, src0, shift),
        Inst::SLshrB32 { dst, src0, shift } => of(Shr, dst, src0, shift),
        Inst::SAndB32 { dst, src0, src1 } => of(And, dst, src0, src1),
        Inst::SOrB32 { dst, src0, src1 } => of(Or, dst, src0, src1),
        Inst::SMulI32 { dst, src0, src1 } => of(Mul, dst, src0, src1),
        Inst::SAddU32 { dst, src0, src1 }
        | Inst::Salu {
            op: SaluOp::AddI32,
            dst,
            src0,
            src1,
        } => of(Add, dst, src0, src1),
        Inst::SSubU32 { dst, src0, src1 }
        | Inst::Salu {
            op: SaluOp::SubI32,
            dst,
            src0,
            src1,
        } => of(Sub, dst, src0, src1),
        Inst::SAddkI32 { dst, simm16 } => of(
            Add,
            dst,
            &Operand::Sgpr(*dst),
            &Operand::InlineInt(i32::from(*simm16)),
        ),
        Inst::SMulkI32 { dst, simm16 } => of(
            Mul,
            dst,
            &Operand::Sgpr(*dst),
            &Operand::InlineInt(i32::from(*simm16)),
        ),
        _ => None,
    }
}

/// The register a scalar instruction derives from others by a rule the
/// trace follows, when one of those is unsure: the result is too.
fn unsure_result(sgpr: &Regs, inst: &Inst) -> Option<u8> {
    use crate::alu::SaluOp;
    match inst {
        Inst::SMovB32 { dst, src0 } | Inst::SLshlB32 { dst, src0, .. } => {
            sgpr.unsure(src0).then_some(*dst)
        }
        Inst::SAddkI32 { dst, .. } => sgpr.unsure.contains(dst).then_some(*dst),
        Inst::SAddU32 { dst, src0, src1 }
        | Inst::Salu {
            op: SaluOp::AddI32 | SaluOp::LshlAddU32(_),
            dst,
            src0,
            src1,
        } => (sgpr.unsure(src0) || sgpr.unsure(src1)).then_some(*dst),
        _ => None,
    }
}

/// The registers a scalar move fills from ones two paths traced to
/// different places.
fn split_copies(sgpr: &Regs, inst: &Inst) -> [Option<(u8, Option<Origin>)>; 2] {
    let copy = |src: u8, dst: u8| sgpr.split.get(&src).map(|o| (dst, o.clone()));
    match *inst {
        Inst::SMovB32 {
            dst,
            src0: Operand::Sgpr(s),
        } => [copy(s, dst), None],
        Inst::SMovB64 {
            dst,
            src0: Operand::Sgpr(s),
        } => [copy(s, dst), copy(s + 1, dst + 1)],
        _ => [None, None],
    }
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
///
/// A register whose paths disagree is noted ([`Regs::unsure`],
/// [`Regs::split`]): its number is one path's, not the register's.
fn merge_origins(sgpr: &mut Regs, other: &Regs) {
    sgpr.unsure.extend(other.unsure.iter().copied());
    for (r, o) in &other.split {
        note_split(sgpr, *r, o.clone());
    }
    for (r, v) in &other.arms {
        note_arm(sgpr, *r, *v);
    }
    for (r, o) in other.iter() {
        if let (Some(Origin::Const(_)), Origin::Const(v)) = (sgpr.get(r), o) {
            note_arm(sgpr, *r, Some(*v));
        }
        match sgpr.get(r) {
            Some(mine) if mine == o => {}
            Some(mine) if traced(mine) && traced(o) => {
                sgpr.unsure.insert(*r);
                note_split(sgpr, *r, Some(o.clone()));
            }
            Some(mine) if traced(mine) || traced(o) => {
                sgpr.unsure.insert(*r);
            }
            _ => {}
        }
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

/// Register `r` may also hold the number `v` (`None`: one of several).
fn note_arm(sgpr: &mut Regs, r: u8, v: Option<u32>) {
    if let (Some(Origin::Const(mine)), Some(v)) = (sgpr.get(&r), v)
        && *mine == v
    {
        return;
    }
    let known = sgpr.arms.entry(r).or_insert(v);
    if *known != v {
        *known = None;
    }
}

/// Register `r` may also hold what `other` names.
fn note_split(sgpr: &mut Regs, r: u8, other: Option<Origin>) {
    let known = sgpr.split.entry(r).or_insert_with(|| other.clone());
    if *known != other {
        *known = None;
    }
}

/// Merges the `v_mov_b32` copies of another path where paths meet: a copy both paths hold stays,
/// and one traced to a load or user data stays over a number, since numbers there are for lanes
/// that never read the VGPR as a descriptor). A number only one path wrote is not the VGPR's value.
fn merge_vgprs(vgpr: &mut HashMap<u8, Origin>, other: &HashMap<u8, Origin>) {
    vgpr.retain(|v, o| traced(o) || other.get(v) == Some(o));
    for (v, o) in other {
        if traced(o) {
            vgpr.entry(*v).or_insert_with(|| o.clone());
        }
    }
}

/// For each target of a backward branch, the VGPRs written between it and
/// the last such branch.
fn loop_vgpr_writes(program: &[DecodedInst]) -> HashMap<usize, crate::fast_hash::HashSet<u8>> {
    let mut ends: HashMap<usize, usize> = HashMap::default();
    for di in program {
        if let Some(t) = forward_target(&di.inst).filter(|&t| t <= di.pc) {
            let end = ends.entry(t).or_insert(di.pc);
            *end = di.pc.max(*end);
        }
    }
    ends.into_iter()
        .map(|(head, end)| {
            let mut written = crate::fast_hash::HashSet::default();
            let from = program.partition_point(|di| di.pc < head);
            for di in program[from..].iter().take_while(|di| di.pc <= end) {
                vgpr_writes(&di.inst, |v| {
                    written.insert(v);
                });
            }
            (head, written)
        })
        .collect()
}

/// Calls `f` with every VGPR `inst` writes (or may write: forms of variable
/// width count their widest).
pub(crate) fn vgpr_writes(inst: &Inst, mut f: impl FnMut(u8)) {
    use crate::ext::{ExtInst, MovRel};
    let mut span = |dst: u8, n: u32| (0..n).for_each(|k| f(dst.wrapping_add(k as u8)));
    match inst {
        Inst::VMovB32 { dst, .. }
        | Inst::VLogF32 { dst, .. }
        | Inst::VExpF32 { dst, .. }
        | Inst::VRcpF32 { dst, .. }
        | Inst::VRsqF32 { dst, .. }
        | Inst::VSqrtF32 { dst, .. }
        | Inst::VFloorF32 { dst, .. }
        | Inst::VFractF32 { dst, .. }
        | Inst::VCvtF32U32 { dst, .. }
        | Inst::VCvtU32F32 { dst, .. }
        | Inst::VCvtF32I32 { dst, .. }
        | Inst::VCvtI32F32 { dst, .. }
        | Inst::VAddF32 { dst, .. }
        | Inst::VSubF32 { dst, .. }
        | Inst::VMulF32 { dst, .. }
        | Inst::VMinF32 { dst, .. }
        | Inst::VMaxF32 { dst, .. }
        | Inst::VFmacF32 { dst, .. }
        | Inst::VFmaF32 { dst, .. }
        | Inst::VAddU32 { dst, .. }
        | Inst::VSubU32 { dst, .. }
        | Inst::VAndB32 { dst, .. }
        | Inst::VOrB32 { dst, .. }
        | Inst::VXorB32 { dst, .. }
        | Inst::VLshlRevB32 { dst, .. }
        | Inst::VLshrRevB32 { dst, .. }
        | Inst::VAshrRevI32 { dst, .. }
        | Inst::VLshlAddU32 { dst, .. }
        | Inst::VBfeU32 { dst, .. }
        | Inst::VCndMaskB32 { dst, .. }
        | Inst::VQuadSwap { dst, .. }
        | Inst::VQuadBroadcast { dst, .. }
        | Inst::DsReadB32 { dst, .. }
        | Inst::VMadI24 { dst, .. }
        | Inst::VAddLshlU32 { dst, .. }
        | Inst::VPermlane16 { dst, .. }
        | Inst::DsBpermuteB32 { dst, .. }
        | Inst::DsPermuteB32 { dst, .. }
        | Inst::DsSwizzleB32 { dst, .. }
        | Inst::VInterp { dst, .. }
        | Inst::GlobalLoadSub { dst, .. } => span(*dst, 1),
        Inst::Valu { op, dst, .. } if !op.writes_sgpr() => span(
            *dst,
            if matches!(op, crate::alu::ValuOp::F64(_)) {
                2
            } else {
                1
            },
        ),
        Inst::DsReadB64 { dst, .. }
        | Inst::VMadU64U32 { dst, .. }
        | Inst::DsLoad { dst, .. }
        | Inst::ImageGetLod { dst, .. } => span(*dst, 2),
        Inst::DsLoad2 { dst, dwords, .. } => span(*dst, 2 * u32::from(*dwords)),
        Inst::DsExchange2 { dst, .. } => span(*dst, 2),
        Inst::GlobalLoad { dst, count, .. }
        | Inst::ScratchLoad { dst, count, .. }
        | Inst::BufferLoad { dst, count, .. } => span(*dst, u32::from(*count)),
        // A gather returns four whatever its mask says.
        Inst::ImageSample { dst, .. } | Inst::ImageBvh64IntersectRay { dst, .. } => span(*dst, 4),
        Inst::ImageLoad { dst, dmask, .. } | Inst::ImageGetResInfo { dst, dmask, .. } => {
            span(*dst, dmask.count_ones());
        }
        Inst::ImageAtomic {
            vdata, glc: true, ..
        } => span(*vdata, 2),
        Inst::GlobalAtomic { dst: Some(d), .. }
        | Inst::BufferAtomic { dst: Some(d), .. }
        | Inst::DsAtomic { dst: Some(d), .. } => span(*d, 2),
        Inst::LaneMod { inner, .. } | Inst::Vop3Mod { inner, .. } => vgpr_writes(inner, f),
        Inst::Ext(x) => match x {
            ExtInst::Packed { dst, .. }
            | ExtInst::SubLoad { dst, .. }
            | ExtInst::InterpF16 { dst, .. } => span(*dst, 1),
            ExtInst::Atomic { dst: Some(d), .. } => span(*d, 2),
            ExtInst::TypedD16 {
                store: false,
                vdata,
                count,
                ..
            } => span(*vdata, u32::from(*count)),
            ExtInst::GlobalAddTid {
                store: false, vreg, ..
            }
            | ExtInst::DsAddTid {
                store: false, vreg, ..
            } => span(*vreg, 1),
            ExtInst::MovRel { kind, dst, .. } => match kind {
                MovRel::VectorSrc => span(*dst, 1),
                // Which VGPR is known only at run time.
                MovRel::VectorDst | MovRel::VectorBoth | MovRel::VectorSplit => span(0, 256),
                MovRel::ScalarSrc | MovRel::ScalarDst | MovRel::ScalarBoth => {}
            },
            _ => {}
        },
        _ => {}
    }
}

fn put(
    sgpr: &mut Regs,
    writer: &mut HashMap<u8, usize>,
    explain: bool,
    at: usize,
    r: u8,
    o: Origin,
) {
    if explain {
        writer.insert(r, at);
    }
    sgpr.unsure.remove(&r);
    sgpr.split.remove(&r);
    sgpr.arms.remove(&r);
    sgpr.numbers.remove(&r);
    sgpr.picked.remove(&r);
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
fn put_mask(sgpr: &mut Regs, writer: &mut HashMap<u8, usize>, explain: bool, at: usize, r: u8) {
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
    let mut seen_writers = crate::fast_hash::HashSet::default();
    let mut queue: Vec<(u8, usize)> = (first..first.saturating_add(8)).map(|r| (r, 0)).collect();
    let mut seen = crate::fast_hash::HashSet::default();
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

/// The use of the image the other branch picked, when a written image's T# is
/// loaded on two paths that meet before the instruction: its own use, at the
/// same pc, so the host binds both and the shader takes the one whose words it
/// holds. The title's lighting passes end so: one path packs its colour as
/// 5_9_9_9 into one view, the other stores floats into another. Bound as the
/// last path in the program's order only, 31 programs (sky scattering, final
/// gather, screen probes, cloud and fog caches, probe copies) wrote to a null
/// view, and what read them saw what the memory held before (run G283: a sky
/// a hundred times too bright at night).
fn other_path(sgpr: &Regs, u: &DescriptorUse, first: u8) -> Option<DescriptorUse> {
    let words: Vec<&Origin> = (0..8)
        .map(|k| sgpr.split.get(&(first + k)).and_then(Option::as_ref))
        .collect::<Option<_>>()?;
    let Origin::Load { base, offset } = words[0] else {
        return None;
    };
    let consecutive = (1..8).zip(&words[1..]).all(|(k, w)| {
        matches!(w, Origin::Load { base: b, offset: o } if b == base && *o == offset + 4 * k)
    });
    (consecutive && is_static_base(base) && u.contiguous && u.resource != *words[0]).then(|| {
        DescriptorUse {
            resource: words[0].clone(),
            ..u.clone()
        }
        .classified()
    })
}

fn describe(
    sgpr: &Regs,
    pc: usize,
    kind: ResourceKind,
    first: u8,
    dwords: u8,
    sampler: Option<u8>,
) -> DescriptorUse {
    let get = |r: u8| sgpr.get(&r).cloned().unwrap_or(Origin::Unknown);
    // An image its branches picked from two places: read as the shader runs.
    let split = (first..first.saturating_add(dwords)).any(|r| sgpr.split.contains_key(&r));
    let read = matches!(kind, ResourceKind::SampledImage | ResourceKind::LoadedImage);
    let resource = if split && read {
        Origin::Unknown
    } else {
        get(first)
    };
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
    // What another path left in those registers.
    let sampler_arm = sampler_words.zip(sampler).and_then(|(words, r)| {
        let mut other = words;
        for (w, r) in other.iter_mut().zip(r..) {
            if let Some(&v) = sgpr.arms.get(&r) {
                *w = v?;
            }
        }
        (other != words).then_some(other)
    });
    let picked = (matches!(resource, Origin::Table { .. }))
        .then(|| sgpr.picked.get(&first).cloned())
        .flatten();
    DescriptorUse {
        pc,
        kind,
        resource,
        picked,
        contiguous: consecutive(first, dwords),
        sampler: sampler.map(get),
        sampler_words,
        sampler_arm,
        sampler_contiguous: sampler.is_some_and(|r| consecutive(r, 4)),
        dim: ImageDim::D2,
        compare: false,
        wide_atomic: false,
        why: None,
        first_sgpr: first,
        split,
        classes: 0,
    }
    .classified()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_material_number_from_a_buffer_is_noted_for_its_table() {
        let load = |dst, count, sbase, soffset: Option<u8>| Inst::SLoadDword {
            dst,
            count,
            sbase,
            offset: if soffset.is_some() { 0 } else { 0xac0 },
            soffset,
        };
        let shift = |dst, src| Inst::SLshlB32 {
            dst,
            src0: Operand::Sgpr(src),
            shift: Operand::InlineInt(5),
        };
        let number = |dst| Inst::SBufferLoadDword {
            dst,
            count: 2,
            srsrc: 28,
            offset: 0x10,
            soffset: Some(14),
        };
        let image = Inst::ImageLoad {
            dst: 0,
            addr_vgpr: 0,
            rsrc_sgpr: 44,
            dmask: 15,
            dim: 1,
            mip: false,
            a16: false,
            d16: false,
        };
        let uses = |insts: Vec<Inst>| {
            let program: Vec<_> = insts
                .into_iter()
                .enumerate()
                .map(|(pc, inst)| DecodedInst {
                    pc,
                    len_dw: 1,
                    inst,
                })
                .collect();
            trace_descriptors(&program)
        };
        let found = uses(vec![
            load(28, 4, 8, None),
            number(36),
            shift(40, 37),
            load(44, 8, 18, Some(40)),
            image.clone(),
        ]);
        let u = found.last().unwrap();
        assert!(u.from_table(), "{}", u.resource);
        let p = u.picked.as_ref().expect("a number the host can read");
        let Number::Of(NumberOp::Shl, read, five) = &**p else {
            panic!("{p:?}");
        };
        assert_eq!(**five, Number::Is(Origin::Const(5)));
        let Number::Read { buffer, at, plus } = &**read else {
            panic!("{p:?}");
        };
        assert_eq!((buffer.to_string().as_str(), *at), ("[s8]+0xac0", 0x14));
        assert_eq!(plus.as_deref(), Some(&Number::Is(Origin::User(14))));
        // Written over since: not that number.
        let found = uses(vec![
            load(28, 4, 8, None),
            number(36),
            Inst::SBufferLoadDword {
                dst: 37,
                count: 1,
                srsrc: 60,
                offset: 0,
                soffset: Some(3),
            },
            shift(40, 36),
            Inst::SGetReg {
                dst: 40,
                id: 1,
                offset: 0,
                size: 32,
            },
            load(44, 8, 18, Some(40)),
            image,
        ]);
        assert_eq!(found.last().unwrap().picked, None);
    }

    #[test]
    fn dead_branch_padding_nop_does_not_leak_overwritten_heap_base() {
        // Reproduces eae6ea8a45fcc247 (G166-G168):
        //   0: s_mov_b32 s84, s5
        //   1: s_mov_b32 s85, 0
        //   2: s_cbranch_execz -> 4
        //   3: s_branch -> 9
        //   4: s_load_dwordx8 s[0:7], s[84:85], 0x280   (clobbers s[4:5])
        //   6: s_branch -> 14
        //   8: s_nop                                    (must keep `dead = true`)
        //   9: s_load_dwordx8 s[12:19], s[4:5], 0x14e0  (must use (s4:s5), not [s5+0x290])
        //  11: image_load v[0:3], v0, s[12:19]
        //  14: s_endpgm
        let prog = vec![
            DecodedInst {
                pc: 0,
                len_dw: 1,
                inst: Inst::SMovB32 {
                    dst: 84,
                    src0: Operand::Sgpr(5),
                },
            },
            DecodedInst {
                pc: 1,
                len_dw: 1,
                inst: Inst::SMovB32 {
                    dst: 85,
                    src0: Operand::InlineInt(0),
                },
            },
            DecodedInst {
                pc: 2,
                len_dw: 1,
                inst: Inst::SCBranchExecz { target_dw: 4 },
            },
            DecodedInst {
                pc: 3,
                len_dw: 1,
                inst: Inst::SBranch { target_dw: 9 },
            },
            DecodedInst {
                pc: 4,
                len_dw: 2,
                inst: Inst::SLoadDword {
                    dst: 0,
                    count: 8,
                    sbase: 84,
                    offset: 0x280,
                    soffset: None,
                },
            },
            DecodedInst {
                pc: 6,
                len_dw: 1,
                inst: Inst::SBranch { target_dw: 14 },
            },
            DecodedInst {
                pc: 8,
                len_dw: 1,
                inst: Inst::SNop,
            },
            DecodedInst {
                pc: 9,
                len_dw: 2,
                inst: Inst::SLoadDword {
                    dst: 12,
                    count: 8,
                    sbase: 4,
                    offset: 0x14e0,
                    soffset: None,
                },
            },
            DecodedInst {
                pc: 11,
                len_dw: 3,
                inst: Inst::ImageLoad {
                    dst: 0,
                    addr_vgpr: 0,
                    rsrc_sgpr: 12,
                    dmask: 15,
                    dim: 1,
                    mip: false,
                    a16: false,
                    d16: false,
                },
            },
            DecodedInst {
                pc: 14,
                len_dw: 1,
                inst: Inst::SEndpgm,
            },
        ];
        let uses = trace_descriptors(&prog);
        assert_eq!(uses.len(), 1);
        assert_eq!(
            uses[0].resource,
            Origin::Load {
                base: Box::new(Origin::User(4)),
                offset: 0x14e0,
            }
        );
    }

    #[test]
    fn backward_branch_target_after_s_branch_keeps_image_slot() {
        // Reordered loop header placed after `s_branch` and entered only by a
        // backward branch must still be traced so `plan_image_slots` covers it.
        let prog = vec![
            DecodedInst {
                pc: 0,
                len_dw: 1,
                inst: Inst::SBranch { target_dw: 6 },
            },
            DecodedInst {
                pc: 2,
                len_dw: 3,
                inst: Inst::ImageLoad {
                    dst: 0,
                    addr_vgpr: 0,
                    rsrc_sgpr: 12,
                    dmask: 15,
                    dim: 1,
                    mip: false,
                    a16: false,
                    d16: false,
                },
            },
            DecodedInst {
                pc: 5,
                len_dw: 1,
                inst: Inst::SEndpgm,
            },
            DecodedInst {
                pc: 6,
                len_dw: 1,
                inst: Inst::SCBranchExecnz { target_dw: 2 },
            },
            DecodedInst {
                pc: 7,
                len_dw: 1,
                inst: Inst::SEndpgm,
            },
        ];
        let uses = trace_descriptors(&prog);
        assert_eq!(uses.len(), 1);
        assert_eq!(uses[0].pc, 2);
    }

    #[test]
    fn a_traced_table_wins_over_a_constant_where_paths_meet() {
        let load = Origin::Load {
            base: Box::new(Origin::Pair {
                lo: Box::new(Origin::User(5)),
                hi: Box::new(Origin::Const(0)),
            }),
            offset: 0x2f0,
        };
        let mine: HashMap<u8, Origin> = [
            (4, Origin::Const(0x8800_0000)),
            (6, Origin::User(6)),
            (7, Origin::Const(1)),
        ]
        .into_iter()
        .collect();
        let other: HashMap<u8, Origin> = [
            (4, load.clone()),
            (6, Origin::User(9)),
            (7, Origin::Const(2)),
        ]
        .into_iter()
        .collect();
        let mut mine = Regs::from(mine);
        merge_origins(&mut mine, &other.into());
        assert_eq!(mine[&4], load);
        assert_eq!(mine[&6], Origin::User(6));
        assert_eq!(mine[&7], Origin::Const(1));
        assert!(mine.unsure.contains(&4) && mine.unsure.contains(&6));
        assert!(mine.split.contains_key(&6) && !mine.split.contains_key(&4));
        assert!(!mine.unsure.contains(&7), "two numbers");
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
            sampler_arm: None,
            sampler_contiguous: true,
            dim: ImageDim::D2,
            compare: false,
            wide_atomic: false,
            why: None,
            picked: None,
            first_sgpr: 0,
            split: false,
            classes: 0,
        }
        .classified();
        assert!(has_unknown(&use_.resource));
        assert!(!use_.from_table());
        if lookup_enabled() {
            assert!(use_.looked_up());
        }
        use_.resource = table.clone();
        use_ = use_.classified();
        assert!(use_.from_table());
        assert!(!use_.looked_up());
        use_.resource = Origin::Table {
            base: Box::new(table),
            offset: 0,
        };
        use_ = use_.classified();
        assert!(!use_.from_table());
        if lookup_enabled() {
            assert!(use_.looked_up());
        }
    }

    /// `if (s6 == s7) { taken } else { other }`, then `after`.
    fn branched(taken: &[u32], other: &[u32], after: &[u32]) -> Vec<DescriptorUse> {
        let mut prog = vec![s_cmp_eq_u32(6, 7), s_cbranch_scc0(taken.len() as i16 + 1)];
        prog.extend_from_slice(taken);
        prog.push(s_branch(other.len() as i16));
        prog.extend_from_slice(other);
        prog.extend_from_slice(after);
        prog.push(s_endpgm());
        trace_descriptors(&decode_program(&prog).unwrap())
    }

    #[test]
    fn a_descriptor_each_branch_loads_from_another_place_is_looked_up() {
        let uses = branched(
            &s_load_dwordx8(8, 2, 0),
            &s_load_dwordx8(8, 2, 0x40),
            &image_load_2d(0, 1, 8, 1),
        );
        assert_eq!(uses.len(), 1);
        assert_eq!(uses[0].resource, Origin::Unknown);
        assert_eq!(uses[0].looked_up(), lookup_enabled());
        let same = branched(
            &s_load_dwordx8(8, 2, 0x40),
            &s_load_dwordx8(8, 2, 0x40),
            &image_load_2d(0, 1, 8, 1),
        );
        assert_eq!(same[0].resource.to_string(), "[s2]+0x40");
    }

    #[test]
    fn a_texture_index_loaded_on_one_path_is_not_the_old_word_of_the_other() {
        // s_buffer_load_dword s9, s[12:15], 0 / nothing (s9 is the second
        // dword of a T# loaded before) ; s_lshl_b32 s9, s9, 5 ;
        // s_load_dwordx8 s[24:31], s[2:3], s9
        let load_index = [
            (0b111101 << 26) | (8 << 18) | (9 << 6) | (12 >> 1),
            125 << 25,
        ];
        let mut after = vec![(0b10 << 30) | (0x1e << 23) | (9 << 16) | (133 << 8) | 9];
        after.extend_from_slice(&[s_load_dwordx8(24, 2, 0)[0], 9 << 25]);
        after.extend_from_slice(&image_load_2d(0, 1, 24, 1));
        let mut prog = s_load_dwordx8(8, 2, 0x40).to_vec();
        prog.extend_from_slice(&[s_cmp_eq_u32(6, 7), s_cbranch_scc0(2)]);
        prog.extend_from_slice(&load_index);
        prog.extend_from_slice(&after);
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
        let image = uses
            .iter()
            .find(|u| u.kind != ResourceKind::Buffer)
            .unwrap();
        assert!(image.from_table(), "{:?}", image.resource);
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

        // Wave32 (the odd destination says so): a compare's mask is one
        // SGPR, and the descriptor in the next register stands.
        let v_cmp_e64 = |sdst: u32| [(0b110101 << 26) | (0x01 << 16) | sdst, 128 | (256 << 9)];
        let mut prog = Vec::new();
        prog.extend_from_slice(&s_load_dwordx4(8, 4, 0x40));
        prog.extend_from_slice(&v_cmp_e64(7));
        prog.extend_from_slice(&buffer_load_dword(1, 0, 8, 0));
        prog.push(s_endpgm());
        let uses = trace_descriptors(&decode_program(&prog).unwrap());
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

    #[test]
    fn a_vgpr_written_over_is_no_longer_its_old_copy() {
        let v_mov_literal = |vdst: u8, v: u32| -> [u32; 2] {
            [
                (0b0111_111u32 << 25) | ((vdst as u32) << 17) | (0x01 << 9) | 255,
                v,
            ]
        };
        // v_lshlrev_b32 v24, 5, v22 (VOP2 opcode 0x1a)
        let v_lshlrev = (0x1au32 << 25) | (24 << 17) | (22 << 9) | (128 + 5);
        let v_readfirstlane = |sdst: u8, vsrc: u8| -> u32 {
            (0b0111_111u32 << 25) | ((sdst as u32) << 17) | (0x02 << 9) | (256 + vsrc as u32)
        };
        let sampler = |over: bool| {
            let mut prog = v_mov_literal(24, 10000.0f32.to_bits()).to_vec();
            if over {
                prog.push(v_lshlrev);
            }
            prog.push(v_readfirstlane(16, 24));
            prog.extend_from_slice(&s_load_dwordx8(8, 0, 0x20));
            prog.extend_from_slice(&image_sample_l_2d(0, 0, 8, 16, 0xf));
            prog.push(s_endpgm());
            trace_descriptors(&decode_program(&prog).unwrap())[0]
                .sampler
                .clone()
        };
        assert_eq!(sampler(false), Some(Origin::Const(10000.0f32.to_bits())));
        assert_eq!(sampler(true), Some(Origin::Waterfall));
    }

    #[test]
    fn a_number_one_path_moved_is_not_the_vgprs_value() {
        let one = Origin::Const(1.0f32.to_bits());
        let load = Origin::Load {
            base: Box::new(Origin::User(4)),
            offset: 0x20,
        };
        let map = |e: &[(u8, &Origin)]| -> HashMap<u8, Origin> {
            e.iter().map(|(v, o)| (*v, (*o).clone())).collect()
        };
        let mut mine = map(&[(1, &one), (2, &one), (3, &load)]);
        merge_vgprs(
            &mut mine,
            &map(&[(1, &one), (3, &one), (4, &load), (5, &one)]),
        );
        assert_eq!(mine, map(&[(1, &one), (3, &load), (4, &load)]));
    }
}
