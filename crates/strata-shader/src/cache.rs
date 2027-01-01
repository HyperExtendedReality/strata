//! Content-addressed on-disk SPIR-V shader cache.
//!
//! Keys translated SPIR-V binaries by `(compiler_version, FNV-1a-64(rdna2_bytes))`
//! using atomic `.tmp` rename writes so concurrent/crashed runs never corrupt cache entries.

use crate::fast_hash::HashSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Whether MUBUF stores and atomics use the range rule measured on hardware, with Strata's
/// containment in the V#'s buffer (`ssa.rs` `mubuf_store_in_range`, version 37), or the G41 rule
/// (version 35). Version 36 was the measured rule alone, which let stores leave their buffer (G132
/// crash). Each version keeps its own shader and driver caches. Version 38: `image_gather4_l` reads
/// the level it names (`ssa.rs` `gather_at_level`). Version 39: a T# picked from a table past its
/// first 16 entries is looked up by its words instead of reading the zero image (UI glyphs drawn as
/// solid blocks).
pub const MEASURED_STORE_RANGE: bool = true;

/// Whether `s_buffer_load` with an immediate offset alone is range checked like
/// one with an SGPR offset (past the V#'s records it reads 0). Part of version
/// 39.
pub const CHECKED_SMEM_IMMEDIATE: bool = true;

/// Version 40: the mesh emulation's scratch pointers moved from push
/// words 26..=30 (title user SGPRs the pixel shader reads) to 32..=36.
/// Version 41: emulated mesh threads past the declared vertices or
/// primitives store into a dump slot (push words 37..=38), not the last one.
/// Version 42: a group's slot counts z (`x + gx * (y + gy * z)`, the
/// groups in a column in word 39).
/// Version 43: byte and word stores are range checked at their own width
/// (as dwords, every store to an R8 or R16 buffer was dropped).
/// Also 43: `buffer_*_format_*` convert by the V#'s format (they moved raw
/// dwords), and sub-dword, `d16`, 2-3 dword and `_x2` / compare buffer
/// accesses are range and EXEC checked like the dword ones.
/// Version 44: pixel shaders get their screen position and facing
/// (`SPI_PS_INPUT_ADDR`), interpolate packed halves apart, run their 32-bit
/// colour exports and write integer and dual-source targets; `d16` image
/// accesses of integer textures; DPP, SDWA and 16-bit operand fixes; 16-bit
/// compares are false on a NaN, `med3` gives the least with one.
/// Version 46: 64-bit image atomics change both dwords of the texel (only
/// the low one was written: software-drawn hair lost its depth). Compute
/// shaders that turn lanes on, or read them, behind an EXEC branch take it
/// as a whole wave (hair lost the tiles it partly covers).
/// Version 47: pixel shader loops over the lanes serve helper lanes, and the
/// ones that only pick a texture run once (`own_lanes.rs`).
/// Version 48: pixel shaders whose only writes are requests for descriptors
/// are tested early, or can be built without the requests if they discard,
/// and ask once for a descriptor the host cannot serve.
/// Version 49: image stores keep integers whose bits read as a NaN.
/// Version 50: the table of looked-up images holds four times as many.
/// Version 51: a saved lane mask is counted with all its lanes, not only
/// those behind a later branch (`ballots.rs`): lists were a fraction full.
/// Version 53: an `s_endpgm` a branch may skip ends the program (the path ran
/// on into the branch's target: the moon's sky was stored over the sun's).
/// Version 54: console wave32 programs with 32-thread groups carry the
/// specialization that runs two groups in one 64-lane wave.
/// Version 55: a cube sample reads its own cube of an array, and a sampler two
/// paths build in registers is picked as the program runs.
/// Version 56: a wave32 pixel shader keeps its lane masks whole on 64-lane
/// waves; half of a wave could take the other half's.
/// Version 57: a group gets the LDS its program declares, not all 32 KiB.
pub const COMPILER_VERSION: u32 = if MEASURED_STORE_RANGE { 57 } else { 36 };

/// Deterministic FNV-1a 64-bit hash of all `crates/strata-shader/src/**/*.rs` files,
/// computed at build time by `build.rs` from `CARGO_MANIFEST_DIR` (Item 2.15).
pub const COMPILER_SOURCE_HASH: &str = env!("STRATA_SHADER_SOURCE_HASH");

/// Parses [`COMPILER_SOURCE_HASH`] into a `u64` seed for cache key auto-invalidation.
/// Memoized in a [`OnceLock`] so hot cache-key lookups do not re-parse hex on every call.
#[inline]
pub fn compiler_source_hash_u64() -> u64 {
    static HASH: OnceLock<u64> = OnceLock::new();
    *HASH.get_or_init(|| {
        u64::from_str_radix(COMPILER_SOURCE_HASH, 16).unwrap_or_else(|_| {
            COMPILER_SOURCE_HASH
                .bytes()
                .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
                })
        })
    })
}

/// Whether anything builds ray-tracing structures: `STRATA_RT_MODE` asks for
/// ray tracing, or `STRATA_FORCE_BVH_BUILD=1`. Without them a few passes that
/// trace still run for the misses they write, and must not walk whatever the
/// structures' memory holds.
fn structures_built(lookup: &impl Fn(&str) -> Option<String>) -> bool {
    lookup("STRATA_FORCE_BVH_BUILD").is_some_and(|v| v.trim() == "1")
        || lookup("STRATA_RT_MODE").is_some_and(|m| {
            matches!(
                m.trim().to_ascii_lowercase().as_str(),
                "hw" | "sw" | "native" | "dual" | "on" | "1"
            )
        })
}

/// Process-lifetime memoized snapshot of all immutable `cache.rs` environment flags,
/// skip-hash sets, and the 56-flag [`semantic_flags_seed`].
#[derive(Debug, Clone)]
struct CachedCacheEnv {
    cache_only_mode: bool,
    mesh_output_strict: bool,
    mesh_alloc_counts: bool,
    rdna_opt_level: u32,
    rdna_float_mode: RdnaFloatMode,
    rdna_wave32: bool,
    gather_level_const: bool,
    null_guard_proof: bool,
    pack16: bool,
    exact64: bool,
    quad_guard: bool,
    hdr_clamp: bool,
    early_depth: bool,
    fp16_round_modes: bool,
    semantic_flags_seed: u64,
    skip_pipelines: bool,
    skip_pipeline_hashes: HashSet<u64>,
    shader_opt_mask: u32,
    loops_wave: bool,
    lds_first_init: bool,
    bvh_miss: bool,
    rt_off_skip_hashes: HashSet<u64>,
    library_config: ShaderLibraryConfig,
}

impl CachedCacheEnv {
    fn from_lookup<F: Fn(&str) -> Option<String>>(lookup: F) -> Self {
        let truthy = |name: &str| lookup(name).is_some_and(|v| v != "0" && !v.is_empty());
        let cache_only_mode = lookup("STRATA_SHADER_CACHE_ONLY").is_some_and(|v| v != "0");
        let mesh_output_strict = truthy("STRATA_MESH_OUTPUT_STRICT");
        let mesh_alloc_counts = truthy("STRATA_MESH_ALLOC_COUNTS");
        let rdna_opt_level = lookup("STRATA_RDNA_OPT")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(1);
        let rdna_float_mode = match lookup("STRATA_RDNA_FLOAT")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "strict" | "exact" | "1" => RdnaFloatMode::Strict,
            "fast" | "2" => RdnaFloatMode::Fast,
            _ => RdnaFloatMode::Default,
        };
        let rdna_wave32 = truthy("STRATA_RDNA_WAVE32");
        let gather_level_const = truthy("STRATA_GATHER_LEVEL_CONST");
        let null_guard_proof = truthy("STRATA_NULL_GUARD_PROOF");
        let pack16 = truthy("STRATA_PACK16");
        let exact64 = truthy("STRATA_EXACT64");
        let quad_guard = truthy("STRATA_QUAD_GUARD");
        let hdr_clamp = truthy("STRATA_HDR_CLAMP");
        let early_depth = lookup("STRATA_EARLY_DEPTH").is_none_or(|v| v != "0");
        let fp16_round_modes = truthy("STRATA_FP16_ROUND_MODES");
        let mut semantic_flags_seed = semantic_flags_seed_with(&lookup);
        if lookup("STRATA_SUN_TILE_PACK").is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false"
            )
        }) {
            semantic_flags_seed = (semantic_flags_seed ^ 0x5A17_711E_FAC0_0001u64)
                .wrapping_mul(0x0000_0100_0000_01b3);
        }
        let skip_pipelines = truthy("STRATA_SKIP_PIPELINES");
        let skip_pipeline_hashes = lookup("STRATA_SKIP_PIPELINES")
            .map(|v| parse_shader_hash_list(&v))
            .unwrap_or_default();
        let shader_opt_mask = lookup("STRATA_SHADER_OPT")
            .or_else(|| lookup("SHADER_OPT"))
            .and_then(|v| {
                let t = v.trim();
                if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    t.parse::<u32>().ok()
                }
            })
            .unwrap_or(SHADER_OPT_DEFAULT);
        let loops_wave = truthy("STRATA_LOOPS_WAVE");
        let lds_first_init = truthy("STRATA_LDS_FIRST_INIT");
        let bvh_miss = lookup("STRATA_BVH_MISS")
            .or_else(|| lookup("BVH_MISS"))
            .map_or_else(|| !structures_built(&lookup), |v| v != "0" && !v.is_empty());
        if !bvh_miss {
            semantic_flags_seed ^= 0x7261_7973_7761_6c6b;
        }
        let rt_off_skip_hashes = lookup("STRATA_RT_OFF_SKIP_HASHES")
            .map(|v| parse_shader_hash_list(&v))
            .unwrap_or_default();
        let save_interval_s = lookup("STRATA_LIBRARY_SAVE_S")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(30);
        let store_later = lookup("STRATA_LIBRARY_STORE_LATER").is_none_or(|v| v != "0");
        let trim_max_entries = lookup("STRATA_LIBRARY_TRIM")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4096);
        let library_config = ShaderLibraryConfig {
            save_interval_s,
            store_later,
            trim_max_entries,
            skip_pipelines,
        };
        Self {
            cache_only_mode,
            mesh_output_strict,
            mesh_alloc_counts,
            rdna_opt_level,
            rdna_float_mode,
            rdna_wave32,
            gather_level_const,
            null_guard_proof,
            pack16,
            exact64,
            quad_guard,
            hdr_clamp,
            early_depth,
            fp16_round_modes,
            semantic_flags_seed,
            skip_pipelines,
            skip_pipeline_hashes,
            shader_opt_mask,
            loops_wave,
            lds_first_init,
            bvh_miss,
            rt_off_skip_hashes,
            library_config,
        }
    }

    fn from_process_env() -> Self {
        Self::from_lookup(|name| {
            let set = crate::envx::var(name).ok();
            if name == "STRATA_RT_MODE" && RAY_TRACING.load(std::sync::atomic::Ordering::Relaxed) {
                return Some("on".into());
            }
            set
        })
    }
}

/// The title traces rays ([`note_ray_tracing`]).
static RAY_TRACING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the title traces rays on the device just made, which the card may
/// have decided: rays then walk the structures, else each misses.
pub fn note_ray_tracing(on: bool) {
    if RAY_TRACING.swap(on, std::sync::atomic::Ordering::Relaxed) != on {
        let mut guard = CACHED_ENV.write().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }
}

/// What [`note_ray_tracing`] said last.
pub(crate) fn traces_rays() -> bool {
    RAY_TRACING.load(std::sync::atomic::Ordering::Relaxed)
}

static CACHED_ENV: std::sync::RwLock<Option<CachedCacheEnv>> = std::sync::RwLock::new(None);

#[cfg(test)]
thread_local! {
    static TEST_ENV_OVERRIDE: std::cell::RefCell<Option<CachedCacheEnv>> =
        const { std::cell::RefCell::new(None) };
}

#[inline]
fn with_cached_env<R>(f: impl FnOnce(&CachedCacheEnv) -> R) -> R {
    #[cfg(test)]
    let f = {
        let mut f = Some(f);
        let overridden = TEST_ENV_OVERRIDE
            .with(|cell| cell.borrow().as_ref().map(|env| (f.take().unwrap())(env)));
        if let Some(res) = overridden {
            return res;
        }
        f.unwrap()
    };
    {
        let guard = CACHED_ENV.read().unwrap_or_else(|e| e.into_inner());
        if let Some(ref env) = *guard {
            return f(env);
        }
    }
    let mut guard = CACHED_ENV.write().unwrap_or_else(|e| e.into_inner());
    let env = guard.get_or_insert_with(CachedCacheEnv::from_process_env);
    f(env)
}

/// Clears the memoized `cache.rs` environment snapshot so unit and downstream
/// integration tests that mutate process environment variables observe updated values.
#[doc(hidden)]
pub fn reset_env_cache_for_tests() {
    let mut guard = CACHED_ENV.write().unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

/// Runs `body` on the current thread with a custom environment lookup overriding
/// the memoized `cache.rs` snapshot (parallel-test-safe; does not touch process env).
#[cfg(test)]
pub fn with_env_override_for_tests<R>(
    lookup: impl Fn(&str) -> Option<String>,
    body: impl FnOnce() -> R,
) -> R {
    let snapshot = CachedCacheEnv::from_lookup(lookup);
    let prev = TEST_ENV_OVERRIDE.with(|cell| cell.borrow_mut().replace(snapshot));
    struct Restore(Option<CachedCacheEnv>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            TEST_ENV_OVERRIDE.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
    let _restore = Restore(prev);
    body()
}

/// Canonicalizes shader source/IR text by stripping `//` comments and outer
/// indentation so cosmetically reformatted shaders share cache keys.
pub fn canonicalize_shader_text(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let stripped = line.split("//").next().unwrap_or("").trim();
        if !stripped.is_empty() {
            out.push_str(stripped);
            out.push('\n');
        }
    }
    out
}

/// Fail-closed cache-only mode (`STRATA_SHADER_CACHE_ONLY=1`).
#[inline]
pub fn cache_only_mode_enabled() -> bool {
    with_cached_env(|env| env.cache_only_mode)
}

/// Per-component graphics/compute cache receipt v2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheReceiptV2 {
    pub compiler_version: u32,
    pub stage_tag: u8,
    pub key: u64,
    pub spirv_words: usize,
}

impl CacheReceiptV2 {
    /// Builds a v2 cache receipt from canonicalized shader text and stage tag.
    pub fn from_canonical_text(stage_tag: u8, shader_text: &str, spirv_words: usize) -> Self {
        let canon = canonicalize_shader_text(shader_text);
        let key = canon.bytes().fold(
            0xcbf2_9ce4_8422_2325u64 ^ u64::from(COMPILER_VERSION) ^ (u64::from(stage_tag) << 56),
            |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3),
        );
        Self {
            compiler_version: COMPILER_VERSION,
            stage_tag,
            key,
            spirv_words,
        }
    }
}

/// Byte offset into the non-atomic bindless feedback BDA buffer for `slot`.
pub const fn bindless_feedback_slot_offset(slot: u32) -> u64 {
    (slot as u64) * 4
}

/// All shader-affecting `STRATA_*` environment flags that must participate in
/// the disk/memory shader cache key so toggled compilation modes never collide.
pub const SHADER_AFFECTING_ENV_FLAGS: &[&str] = &[
    "STRATA_PER_LANE_LOADS",
    "STRATA_PAIR_GROUPS",
    "STRATA_MINMAX_NONZERO",
    "STRATA_MED3_CLAMP",
    "STRATA_LEGACY_MUL_PLAIN",
    "STRATA_BVH_BMA",
    "STRATA_RAY_QUERY",
    "STRATA_WAVE64_FOLD",
    "STRATA_LOOP_GUARD_LIMIT",
    "STRATA_GROUP_PACK",
    "STRATA_LDS_BOUNDS",
    "STRATA_HOST_FLOAT",
    "STRATA_RADV_BVH64",
    "STRATA_SAMPLE_MASK_TWIN",
    "STRATA_NAN_SCRUB",
    "STRATA_WATER_TILE_SLOTS",
    "STRATA_MAX_RECORD_BYTES",
    "STRATA_NVIDIA_EXACT_FLOAT",
    "STRATA_NONUNIFORM_SAMPLER",
    "STRATA_BINDLESS_FEEDBACK",
    "STRATA_FP16_ROUND_MODES",
    "STRATA_WAVE32_PARTICLE_WIDEN",
    "STRATA_LEGACY_MUL_FORMS",
    "STRATA_PAIR_FIRST",
    "STRATA_GUARD_LIVENESS",
    "STRATA_LDS_BATCH",
    "STRATA_NATIVE_COMPUTE",
    "STRATA_NATIVE_GRAPHICS",
    "STRATA_THREAD_TICKET",
    "STRATA_FAST_RCP",
    "STRATA_NARROW_BARRIER",
    "STRATA_CS_LOOP_CAP",
    "STRATA_DIRECT_DXIL",
    "STRATA_SHADER_OPT",
    "STRATA_LOOPS_WAVE",
    "STRATA_LDS_FIRST_INIT",
    "STRATA_BVH_MISS",
    "STRATA_HDR_CLAMP",
    "STRATA_LDS_INIT_HOIST",
    "STRATA_LDS_LOOP_ATOMICS",
    "STRATA_QUAD_DIVERGENT",
    "STRATA_GUARD_RETRY",
    "STRATA_PS_HALVES",
    "STRATA_MESH_LINK",
    "STRATA_MESH_EXPANSION",
    "STRATA_MESH_EXPANSION_MB",
    "STRATA_EXACT64",
    "STRATA_QUAD_GUARD",
    "STRATA_MESH_OUTPUT_STRICT",
    "STRATA_MESH_ALLOC_COUNTS",
    "STRATA_RDNA_OPT",
    "STRATA_RDNA_FLOAT",
    "STRATA_RDNA_WAVE32",
    "STRATA_GATHER_LEVEL_CONST",
    "STRATA_NULL_GUARD_PROOF",
    "STRATA_PACK16",
];

/// Returns `true` when strict mesh-shader output validation (`STRATA_MESH_OUTPUT_STRICT=1`) is enabled (Item 2.16).
#[inline]
pub fn mesh_output_strict_enabled() -> bool {
    with_cached_env(|env| env.mesh_output_strict)
}

/// Returns `true` when mesh-shader allocation-count tracking (`STRATA_MESH_ALLOC_COUNTS=1`) is enabled (Item 2.16).
#[inline]
pub fn mesh_alloc_counts_enabled() -> bool {
    with_cached_env(|env| env.mesh_alloc_counts)
}

/// RDNA float precision/contract mode controlled by `STRATA_RDNA_FLOAT` (Item 2.17).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RdnaFloatMode {
    Default,
    Strict,
    Fast,
}

/// Returns the RDNA optimization level from `STRATA_RDNA_OPT` (default `1`, `0` disables optional passes) (Item 2.17).
#[inline]
pub fn rdna_opt_level() -> u32 {
    with_cached_env(|env| env.rdna_opt_level)
}

/// Returns the RDNA float lowering mode from `STRATA_RDNA_FLOAT` (Item 2.17).
#[inline]
pub fn rdna_float_mode() -> RdnaFloatMode {
    with_cached_env(|env| env.rdna_float_mode)
}

/// Returns `true` when Wave32 preference (`STRATA_RDNA_WAVE32=1`) is enabled (Item 2.17).
#[inline]
pub fn rdna_wave32_enabled() -> bool {
    with_cached_env(|env| env.rdna_wave32)
}

/// Returns `true` when constant-LOD gather lowering (`STRATA_GATHER_LEVEL_CONST=1`) is enabled (Item 2.18).
#[inline]
pub fn gather_level_const_enabled() -> bool {
    with_cached_env(|env| env.gather_level_const)
}

/// Returns `true` when null-guard elision proof (`STRATA_NULL_GUARD_PROOF=1`) is enabled (Item 2.18).
#[inline]
pub fn null_guard_proof_enabled() -> bool {
    with_cached_env(|env| env.null_guard_proof)
}

/// Returns `true` when 16-bit packing optimization (`STRATA_PACK16=1`) is enabled (Item 2.18).
#[inline]
pub fn pack16_enabled() -> bool {
    with_cached_env(|env| env.pack16)
}

/// Returns `true` when LDS-ordered 64-lane wave folding (`STRATA_EXACT64=1`) is enabled (Item 2.9).
#[inline]
pub fn exact64_enabled() -> bool {
    with_cached_env(|env| env.exact64)
}

/// Returns `true` when pixel quad read inactive-lane guard (`STRATA_QUAD_GUARD=1`) is enabled (Item 2.11).
#[inline]
pub fn quad_guard_enabled() -> bool {
    with_cached_env(|env| env.quad_guard)
}

/// Returns `true` when pixel-shader float color output HDR clamping
/// (`STRATA_HDR_CLAMP`) is enabled (Item 2.8).
#[inline]
pub fn hdr_clamp_enabled() -> bool {
    with_cached_env(|env| env.hdr_clamp)
}

/// `DB_SHADER_CONTROL` bit 12 (`DEPTH_BEFORE_SHADER`).
pub const DB_SHADER_CONTROL_EARLY_DEPTH_BIT: u32 = 1 << 12;

/// Returns `true` when `STRATA_EARLY_DEPTH` (or `STRATA_EARLY_DEPTH`) is enabled.
/// Default: `true`.
#[inline]
pub fn early_depth_enabled() -> bool {
    with_cached_env(|env| env.early_depth)
}

/// Selective per-container cache-key predicate for `STRATA_EARLY_DEPTH`:
/// returns `true` only when `DB_SHADER_CONTROL` bit 12 (`DEPTH_BEFORE_SHADER`)
/// is set so shaders unaffected by `ForceEarlyDepthStencil` share cache entries.
#[inline]
pub const fn early_depth_affected(db_shader_control: u32) -> bool {
    (db_shader_control & DB_SHADER_CONTROL_EARLY_DEPTH_BIT) != 0
}

/// Hashes RDNA2 code words with selective `STRATA_EARLY_DEPTH` keying based on
/// `db_shader_control`.
pub fn hash_rdna2_with_early_depth(words: &[u32], db_shader_control: u32) -> u64 {
    let base = hash_rdna2(words);
    if early_depth_affected(db_shader_control) && early_depth_enabled() {
        (base ^ 0xE401_D3F7_9A2B_C105u64).wrapping_mul(0x0000_0100_0000_01b3)
    } else {
        base
    }
}

/// Opt-in FP16 rounding-mode preservation (`STRATA_FP16_ROUND_MODES=1` or
/// `STRATA_FP16_ROUND_MODES=1`). Included in the shader cache key.
#[inline]
pub fn fp16_round_modes_enabled() -> bool {
    with_cached_env(|env| env.fp16_round_modes)
}

fn semantic_flags_seed_with<F: Fn(&str) -> Option<String>>(lookup: F) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (idx, name) in SHADER_AFFECTING_ENV_FLAGS.iter().enumerate() {
        if let Some(val) = lookup(name) {
            if !val.is_empty() && val != "0" {
                h ^= (idx as u64).wrapping_add(1) << 40;
                for b in val.as_bytes() {
                    h ^= u64::from(*b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
    }
    h
}

#[inline]
fn semantic_flags_seed() -> u64 {
    // Modules that read through the windows are others than those that do not.
    let windows = if crate::scalar_reads::enabled() {
        0x5ca1_a43e_ad50_0001
    } else {
        0
    };
    with_cached_env(|env| env.semantic_flags_seed) ^ windows
}

pub fn hash_rdna2(words: &[u32]) -> u64 {
    hash_words(
        (0xcbf2_9ce4_8422_2325u64)
            ^ u64::from(COMPILER_VERSION)
            ^ compiler_source_hash_u64()
            ^ semantic_flags_seed(),
        words.iter().copied(),
    )
}

/// Per-stage content hash so identical RDNA2 machine code compiled for
/// different pipeline stages never collides in the disk cache.
fn salted(key: u64, salt: u64) -> u64 {
    if salt == 0 {
        key
    } else {
        (key ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left(17)
    }
}

pub fn hash_rdna2_for_stage(stage: crate::ssa::Stage, words: &[u32]) -> u64 {
    let stage_tag = match stage {
        crate::ssa::Stage::Compute => 1u64,
        crate::ssa::Stage::Vertex => 2,
        crate::ssa::Stage::Pixel => 3,
        crate::ssa::Stage::Geometry => 4,
        crate::ssa::Stage::TessControl => 5,
        crate::ssa::Stage::TessEval => 6,
        crate::ssa::Stage::Task => 7,
        crate::ssa::Stage::Mesh => 8,
    };
    hash_words(
        (0xcbf2_9ce4_8422_2325u64)
            ^ u64::from(COMPILER_VERSION)
            ^ compiler_source_hash_u64()
            ^ (stage_tag << 32)
            ^ semantic_flags_seed(),
        words.iter().copied(),
    )
}

fn hash_mesh_key(
    tag: u64,
    words: &[u32],
    desc: &crate::geometry::MeshShaderDesc,
    pixel_read_attrs: &[u8],
) -> u64 {
    let seed = 0xcbf2_9ce4_8422_2325u64
        ^ u64::from(COMPILER_VERSION)
        ^ compiler_source_hash_u64()
        ^ (tag << 32)
        ^ semantic_flags_seed();
    let h = hash_words(seed, words.iter().copied());
    hash_words(
        h,
        [
            words.len() as u32,
            desc.workgroup_size[0],
            desc.workgroup_size[1],
            desc.workgroup_size[2],
            desc.max_vertices,
            desc.max_primitives,
            desc.output_topology as u32,
            desc.console_wave,
            pixel_read_attrs.len() as u32,
        ]
        .into_iter()
        .chain(pixel_read_attrs.iter().copied().map(u32::from)),
    )
}

/// Content hash for an emulated mesh shader `(compute, vertex)` SPIR-V bundle.
pub fn hash_emulated_mesh(
    words: &[u32],
    desc: &crate::geometry::MeshShaderDesc,
    pixel_read_attrs: &[u8],
) -> u64 {
    hash_mesh_key(
        0x454d_5348 ^ (u64::from(desc.mesh_group_stride() == 0) << 40),
        words,
        desc,
        pixel_read_attrs,
    )
}

/// Content hash for a native `VK_EXT_mesh_shader` SPIR-V linked to `pixel_read_attrs`.
pub fn hash_mesh_for_pixel(
    words: &[u32],
    desc: &crate::geometry::MeshShaderDesc,
    pixel_read_attrs: &[u8],
) -> u64 {
    hash_mesh_key(
        0x4e4d_5348 ^ (u64::from(desc.mesh_group_stride() == 0) << 40),
        words,
        desc,
        pixel_read_attrs,
    )
}

/// Content hash for a task/amplification shader SPIR-V.
pub fn hash_task(words: &[u32], desc: &crate::geometry::TaskShaderDesc) -> u64 {
    let seed = 0xcbf2_9ce4_8422_2325u64
        ^ u64::from(COMPILER_VERSION)
        ^ compiler_source_hash_u64()
        ^ (0x5441_534bu64 << 32)
        ^ semantic_flags_seed();
    let h = hash_words(seed, words.iter().copied());
    hash_words(h, desc.workgroup_size)
}

pub(crate) fn hash_words(mut h: u64, words: impl IntoIterator<Item = u32>) -> u64 {
    for w in words {
        for b in w.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

pub struct ShaderDiskCache {
    dir: PathBuf,
}

impl ShaderDiskCache {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    fn entry_path(&self, key: u64) -> PathBuf {
        self.dir.join(format!("v{COMPILER_VERSION}_{key:016x}.spv"))
    }

    fn emulated_mesh_entry_path(&self, key: u64) -> PathBuf {
        self.dir
            .join(format!("v{COMPILER_VERSION}_emumesh_{key:016x}.bin"))
    }

    pub fn load_emulated_mesh(
        &self,
        words: &[u32],
        desc: &crate::geometry::MeshShaderDesc,
        pixel_read_attrs: &[u8],
    ) -> Option<crate::geometry::EmulatedMeshSpirv> {
        let key = hash_emulated_mesh(words, desc, pixel_read_attrs);
        let bytes = std::fs::read(self.emulated_mesh_entry_path(key)).ok()?;
        decode_emulated_mesh(&bytes, key)
    }

    pub fn store_emulated_mesh(
        &self,
        words: &[u32],
        desc: &crate::geometry::MeshShaderDesc,
        pixel_read_attrs: &[u8],
        emu: &crate::geometry::EmulatedMeshSpirv,
    ) -> std::io::Result<()> {
        use std::io::Write as _;

        static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
        std::fs::create_dir_all(&self.dir)?;
        let key = hash_emulated_mesh(words, desc, pixel_read_attrs);
        let path = self.emulated_mesh_entry_path(key);
        let (tmp, mut file) = loop {
            let tmp = path.with_extension(format!(
                "bin.{}.{}.tmp",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::File::create_new(&tmp) {
                Ok(file) => break (tmp, file),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        };
        let bytes = encode_emulated_mesh(key, emu);
        let result = file.write_all(&bytes);
        drop(file);
        match result.and_then(|()| std::fs::rename(&tmp, &path)) {
            Ok(()) => Ok(()),
            Err(error) => {
                let _ = std::fs::remove_file(&tmp);
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::PermissionDenied
                ) && std::fs::read(&path)
                    .ok()
                    .and_then(|b| decode_emulated_mesh(&b, key))
                    .is_some()
                {
                    return Ok(());
                }
                Err(error)
            }
        }
    }

    pub fn load_mesh_for_pixel(
        &self,
        words: &[u32],
        desc: &crate::geometry::MeshShaderDesc,
        pixel_read_attrs: &[u8],
    ) -> Option<Vec<u32>> {
        self.load_key(hash_mesh_for_pixel(words, desc, pixel_read_attrs))
    }

    pub fn store_mesh_for_pixel(
        &self,
        words: &[u32],
        desc: &crate::geometry::MeshShaderDesc,
        pixel_read_attrs: &[u8],
        spirv: &[u32],
    ) -> std::io::Result<()> {
        self.store_key(hash_mesh_for_pixel(words, desc, pixel_read_attrs), spirv)
    }

    pub fn load_task(
        &self,
        words: &[u32],
        desc: &crate::geometry::TaskShaderDesc,
    ) -> Option<Vec<u32>> {
        self.load_key(hash_task(words, desc))
    }

    pub fn store_task(
        &self,
        words: &[u32],
        desc: &crate::geometry::TaskShaderDesc,
        spirv: &[u32],
    ) -> std::io::Result<()> {
        self.store_key(hash_task(words, desc), spirv)
    }

    pub fn load(&self, rdna2_words: &[u32]) -> Option<Vec<u32>> {
        self.load_key(hash_rdna2(rdna2_words))
    }

    pub fn load_for_stage(
        &self,
        stage: crate::ssa::Stage,
        rdna2_words: &[u32],
    ) -> Option<Vec<u32>> {
        self.load_key(hash_rdna2_for_stage(stage, rdna2_words))
    }

    /// [`Self::load_for_stage`] for a translation that also depends on
    /// `salt` (image slot bases); salt 0 is the plain key.
    pub fn load_for_stage_salted(
        &self,
        stage: crate::ssa::Stage,
        rdna2_words: &[u32],
        salt: u64,
    ) -> Option<Vec<u32>> {
        self.load_key(salted(hash_rdna2_for_stage(stage, rdna2_words), salt))
    }

    /// [`Self::store_for_stage`] under [`Self::load_for_stage_salted`]'s key.
    pub fn store_for_stage_salted(
        &self,
        stage: crate::ssa::Stage,
        rdna2_words: &[u32],
        salt: u64,
        spirv: &[u32],
    ) -> std::io::Result<()> {
        self.store_key(
            salted(hash_rdna2_for_stage(stage, rdna2_words), salt),
            spirv,
        )
    }

    pub fn store_for_stage(
        &self,
        stage: crate::ssa::Stage,
        rdna2_words: &[u32],
        spirv: &[u32],
    ) -> std::io::Result<()> {
        self.store_key(hash_rdna2_for_stage(stage, rdna2_words), spirv)
    }

    pub(crate) fn load_key(&self, key: u64) -> Option<Vec<u32>> {
        read_spirv(&self.entry_path(key))
    }

    pub fn store(&self, rdna2_words: &[u32], spirv: &[u32]) -> std::io::Result<()> {
        self.store_key(hash_rdna2(rdna2_words), spirv)
    }

    pub(crate) fn store_key(&self, key: u64, spirv: &[u32]) -> std::io::Result<()> {
        use std::io::Write as _;

        static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
        std::fs::create_dir_all(&self.dir)?;
        let path = self.entry_path(key);
        let (tmp, mut file) = loop {
            let tmp = path.with_extension(format!(
                "spv.{}.{}.tmp",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::File::create_new(&tmp) {
                Ok(file) => break (tmp, file),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        };
        let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        let result = file.write_all(&bytes);
        drop(file);
        match result.and_then(|()| std::fs::rename(&tmp, &path)) {
            Ok(()) => Ok(()),
            Err(error) => {
                let _ = std::fs::remove_file(&tmp);
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::PermissionDenied
                ) && read_spirv(&path).as_deref() == Some(spirv)
                {
                    return Ok(());
                }
                Err(error)
            }
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Every SPIR-V entry this compiler version wrote, for warming pipelines.
    pub fn entries(&self) -> Vec<Vec<u32>> {
        let prefix = format!("v{COMPILER_VERSION}_");
        let Ok(dir) = std::fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut out: Vec<(PathBuf, Vec<u32>)> = dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension().is_some_and(|x| x == "spv")
                    && p.file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with(&prefix))
            })
            .filter_map(|p| read_spirv(&p).map(|words| (p, words)))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out.into_iter().map(|(_, w)| w).collect()
    }

    /// Trims on-disk `.spv` entries for this compiler version down to at most
    /// `max_entries`, removing the oldest entries first. Returns the number of
    /// removed files.
    pub fn trim_to(&self, max_entries: usize) -> std::io::Result<usize> {
        if max_entries == 0 {
            return Ok(0);
        }
        let prefix = format!("v{COMPILER_VERSION}_");
        let Ok(dir) = std::fs::read_dir(&self.dir) else {
            return Ok(0);
        };
        let mut files: Vec<(std::time::SystemTime, PathBuf)> = dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension().is_some_and(|x| x == "spv")
                    && p.file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with(&prefix))
            })
            .map(|p| {
                let mtime = p
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                (mtime, p)
            })
            .collect();
        if files.len() <= max_entries {
            return Ok(0);
        }
        // Oldest first; tie-break by path for determinism.
        files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let to_remove = files.len() - max_entries;
        let mut removed = 0usize;
        for (_, path) in files.into_iter().take(to_remove) {
            if std::fs::remove_file(&path).is_ok() {
                removed += 1;
            }
        }
        Ok(removed)
    }
}

/// Returns `true` when `STRATA_SKIP_PIPELINES` (or `STRATA_SKIP_PIPELINES`) is enabled.
#[inline]
pub fn skip_pipelines_enabled() -> bool {
    with_cached_env(|env| env.skip_pipelines)
}

/// Parses a comma-, semicolon-, or whitespace-separated list of 64-bit shader
/// hashes (hex with optional `0x` prefix, or decimal).
pub fn parse_shader_hash_list(raw: &str) -> crate::fast_hash::HashSet<u64> {
    let mut out = crate::fast_hash::HashSet::default();
    for tok in raw.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let parsed = if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16).ok()
        } else if t.len() >= 8 && t.chars().all(|c| c.is_ascii_hexdigit()) {
            u64::from_str_radix(t, 16).ok()
        } else {
            t.parse::<u64>().ok()
        };
        if let Some(h) = parsed {
            out.insert(h);
        }
    }
    out
}

/// Returns the per-shader hash skip list parsed from `STRATA_SKIP_PIPELINES` or
/// `STRATA_SKIP_PIPELINES` (Item 50).
pub fn skip_pipeline_hashes_from_env() -> crate::fast_hash::HashSet<u64> {
    with_cached_env(|env| env.skip_pipeline_hashes.clone())
}

/// Early pre-compilation check for `STRATA_SKIP_PIPELINES`:
/// returns `true` if `shader_digest` is present in the per-shader skip list.
#[inline]
pub fn should_skip_pipeline(shader_digest: u64) -> bool {
    with_cached_env(|env| {
        !env.skip_pipeline_hashes.is_empty() && env.skip_pipeline_hashes.contains(&shader_digest)
    })
}

/// Default `SHADER_OPT` bitmask (`63` = bits 0..5 enabled, cross-branch raw SRV reuse off).
pub const SHADER_OPT_DEFAULT: u32 = 63;
/// Bit 7 (`128`): experimental cross-branch raw SRV load reuse (`SHADER_OPT=191` = `63 | 128`).
pub const SHADER_OPT_CROSS_BRANCH_RAW_SRV_REUSE: u32 = 1 << 7;

/// Returns the active `STRATA_SHADER_OPT` / `SHADER_OPT` bitmask (Item 51).
#[inline]
pub fn shader_opt_mask() -> u32 {
    with_cached_env(|env| env.shader_opt_mask)
}

/// Returns `true` when experimental cross-branch raw SRV load reuse is enabled
/// (`STRATA_SHADER_OPT=191` or any mask with bit 7 set).
#[inline]
pub fn cross_branch_raw_srv_reuse_enabled() -> bool {
    (shader_opt_mask() & SHADER_OPT_CROSS_BRANCH_RAW_SRV_REUSE) != 0
}

/// Returns `true` when wave-loop lowering (`STRATA_LOOPS_WAVE`)
/// is enabled (Item 53).
#[inline]
pub fn loops_wave_enabled() -> bool {
    with_cached_env(|env| env.loops_wave)
}

/// Returns `true` when LDS first-use zero-initialization (`STRATA_LDS_FIRST_INIT` /
/// `STRATA_LDS_FIRST_INIT`) is enabled (Item 53).
#[inline]
pub fn lds_first_init_enabled() -> bool {
    with_cached_env(|env| env.lds_first_init)
}

/// Returns `true` when BVH miss-stub emission (`STRATA_BVH_MISS` /
/// `BVH_MISS`) is enabled (Item 44).
#[inline]
pub fn bvh_miss_enabled() -> bool {
    with_cached_env(|env| env.bvh_miss)
}

/// Returns the RT-off shader hash skip list parsed from `STRATA_RT_OFF_SKIP_HASHES`
/// or `STRATA_RT_OFF_SKIP_HASHES` (Item 44).
pub fn rt_off_skip_hashes_from_env() -> crate::fast_hash::HashSet<u64> {
    with_cached_env(|env| env.rt_off_skip_hashes.clone())
}

/// Returns `true` when `bvh_miss_enabled()` is active and `shader_digest` is in the
/// RT-off shader hash skip list (Item 44).
#[inline]
pub fn should_skip_rt_shader(shader_digest: u64) -> bool {
    with_cached_env(|env| env.bvh_miss && env.rt_off_skip_hashes.contains(&shader_digest))
}

/// Configuration for deferred / periodic shader library saving and trimming
/// (`STRATA_LIBRARY_SAVE_S`, `STRATA_LIBRARY_STORE_LATER`, `STRATA_LIBRARY_TRIM`,
/// `STRATA_SKIP_PIPELINES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderLibraryConfig {
    /// Periodic flush interval in seconds (`0` = flush immediately).
    pub save_interval_s: u64,
    /// Stage compiled shaders in memory and defer disk writes until periodic flush.
    pub store_later: bool,
    /// Maximum on-disk entries kept after trimming (`0` = unlimited).
    pub trim_max_entries: usize,
    /// Skip persisting/loading pipeline cache entries (`STRATA_SKIP_PIPELINES`).
    pub skip_pipelines: bool,
}

impl Default for ShaderLibraryConfig {
    fn default() -> Self {
        Self {
            save_interval_s: 30,
            store_later: true,
            trim_max_entries: 4096,
            skip_pipelines: false,
        }
    }
}

impl ShaderLibraryConfig {
    #[inline]
    pub fn from_env() -> Self {
        with_cached_env(|env| env.library_config)
    }
}

/// Deferred / periodic shader library backed by [`ShaderDiskCache`].
///
/// Stages newly compiled SPIR-V binaries in memory when `store_later` is enabled,
/// flushes them periodically every `save_interval_s` seconds, and trims excess
/// entries to `trim_max_entries`.
pub struct DeferredShaderLibrary {
    disk: ShaderDiskCache,
    cfg: ShaderLibraryConfig,
    pending: std::collections::BTreeMap<u64, Vec<u32>>,
    last_save: std::time::Instant,
}

impl DeferredShaderLibrary {
    pub fn new(dir: impl Into<PathBuf>, cfg: ShaderLibraryConfig) -> Self {
        Self {
            disk: ShaderDiskCache::new(dir),
            cfg,
            pending: std::collections::BTreeMap::new(),
            last_save: std::time::Instant::now(),
        }
    }

    pub fn from_env(dir: impl Into<PathBuf>) -> Self {
        Self::new(dir, ShaderLibraryConfig::from_env())
    }

    /// Loads a SPIR-V entry by key from pending memory first, then disk.
    pub fn get(&self, key: u64) -> Option<Vec<u32>> {
        if self.cfg.skip_pipelines {
            return None;
        }
        if let Some(words) = self.pending.get(&key) {
            return Some(words.clone());
        }
        self.disk.load_key(key)
    }

    /// Stores a SPIR-V entry by key, deferring disk write when `store_later` is set.
    pub fn put(&mut self, key: u64, spirv: Vec<u32>) -> std::io::Result<()> {
        if self.cfg.skip_pipelines {
            return Ok(());
        }
        if self.cfg.store_later && self.cfg.save_interval_s > 0 {
            self.pending.insert(key, spirv);
            Ok(())
        } else {
            self.disk.store_key(key, &spirv)?;
            if self.cfg.trim_max_entries > 0 {
                let _ = self.disk.trim_to(self.cfg.trim_max_entries);
            }
            Ok(())
        }
    }

    /// Flushes pending entries to disk if `save_interval_s` has elapsed.
    pub fn maybe_flush_periodic(&mut self) -> std::io::Result<usize> {
        if self.pending.is_empty() {
            return Ok(0);
        }
        if self.last_save.elapsed() < std::time::Duration::from_secs(self.cfg.save_interval_s) {
            return Ok(0);
        }
        self.flush_now()
    }

    /// Immediately flushes all pending entries to disk and trims the disk cache.
    pub fn flush_now(&mut self) -> std::io::Result<usize> {
        let mut flushed = 0usize;
        let drained: Vec<(u64, Vec<u32>)> = std::mem::take(&mut self.pending).into_iter().collect();
        for (key, words) in drained {
            self.disk.store_key(key, &words)?;
            flushed += 1;
        }
        if self.cfg.trim_max_entries > 0 {
            let _ = self.disk.trim_to(self.cfg.trim_max_entries);
        }
        self.last_save = std::time::Instant::now();
        Ok(flushed)
    }

    /// Number of entries currently staged in memory awaiting disk flush.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

/// Non-blocking asynchronous pipeline cache writer thread.
///
/// Enqueues `(key, spirv)` writes onto a background worker thread so shader
/// compilation and rendering threads never block on disk I/O.
pub struct AsyncPipelineCacheWriter {
    tx: Option<std::sync::mpsc::Sender<(u64, Vec<u32>)>>,
    handle: Option<std::thread::JoinHandle<usize>>,
    skip: bool,
}

impl AsyncPipelineCacheWriter {
    pub fn spawn(dir: impl Into<PathBuf>, trim_max_entries: usize) -> Self {
        let skip = skip_pipelines_enabled();
        let disk = ShaderDiskCache::new(dir);
        let (tx, rx) = std::sync::mpsc::channel::<(u64, Vec<u32>)>();
        let handle = std::thread::Builder::new()
            .name("strata-shader-cache-writer".into())
            .spawn(move || {
                let mut written = 0usize;
                while let Ok((key, spirv)) = rx.recv() {
                    if disk.store_key(key, &spirv).is_ok() {
                        written += 1;
                    }
                }
                if trim_max_entries > 0 {
                    let _ = disk.trim_to(trim_max_entries);
                }
                written
            })
            .ok();
        Self {
            tx: Some(tx),
            handle,
            skip,
        }
    }

    /// Enqueues a SPIR-V blob for asynchronous persistence. Never blocks on disk I/O.
    pub fn enqueue(&self, key: u64, spirv: Vec<u32>) -> bool {
        if self.skip {
            return false;
        }
        self.tx
            .as_ref()
            .is_some_and(|tx| tx.send((key, spirv)).is_ok())
    }

    /// Signals the background writer to finish all queued writes and joins it,
    /// returning the total number of entries written.
    pub fn flush_and_stop(mut self) -> usize {
        self.tx.take();
        self.handle.take().and_then(|h| h.join().ok()).unwrap_or(0)
    }
}

impl Drop for AsyncPipelineCacheWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn is_valid_spirv_words(words: &[u32]) -> bool {
    let [0x0723_0203, _, _, bound, 0, instructions @ ..] = words else {
        return false;
    };
    let mut instructions = instructions;
    if *bound == 0 || instructions.is_empty() {
        return false;
    }
    while let Some(&instruction) = instructions.first() {
        let count = (instruction >> 16) as usize;
        if count == 0 {
            return false;
        }
        let Some(rest) = instructions.get(count..) else {
            return false;
        };
        instructions = rest;
    }
    true
}

const EMU_MESH_MAGIC: u32 = 0x454d_5348; // "EMSH"
const EMU_MESH_VERSION: u32 = 4;

fn encode_emulated_mesh(key: u64, emu: &crate::geometry::EmulatedMeshSpirv) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        36 + (emu.compute.len() + emu.vertex.len()) * 4 + emu.param_locations.len(),
    );
    out.extend_from_slice(&EMU_MESH_MAGIC.to_le_bytes());
    out.extend_from_slice(&EMU_MESH_VERSION.to_le_bytes());
    out.extend_from_slice(&key.to_le_bytes());
    for v in [
        emu.max_vertices,
        emu.max_primitives,
        emu.compute.len() as u32,
        emu.vertex.len() as u32,
        emu.param_locations.len() as u32,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &w in emu.compute.iter().chain(&emu.vertex) {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&emu.param_locations);
    out
}

fn decode_emulated_mesh(
    bytes: &[u8],
    expected_key: u64,
) -> Option<crate::geometry::EmulatedMeshSpirv> {
    let u32_at = |i: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(i..i + 4)?.try_into().ok()?))
    };
    if u32_at(0)? != EMU_MESH_MAGIC || u32_at(4)? != EMU_MESH_VERSION {
        return None;
    }
    if u64::from_le_bytes(bytes.get(8..16)?.try_into().ok()?) != expected_key {
        return None;
    }
    let max_vertices = u32_at(16)?;
    let max_primitives = u32_at(20)?;
    let compute_len = u32_at(24)? as usize;
    let vertex_len = u32_at(28)? as usize;
    let param_len = u32_at(32)? as usize;
    let mut at = 36usize;
    let mut take_words = |n: usize| -> Option<Vec<u32>> {
        let byte_len = n.checked_mul(4)?;
        let slice = bytes.get(at..at.checked_add(byte_len)?)?;
        at += byte_len;
        Some(
            slice
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    };
    let compute = take_words(compute_len)?;
    let vertex = take_words(vertex_len)?;
    let param_locations = bytes.get(at..at.checked_add(param_len)?)?.to_vec();
    if at + param_len != bytes.len()
        || !is_valid_spirv_words(&compute)
        || !is_valid_spirv_words(&vertex)
    {
        return None;
    }
    Some(crate::geometry::EmulatedMeshSpirv {
        compute,
        vertex,
        param_locations,
        max_vertices,
        max_primitives,
    })
}

fn read_spirv(path: &Path) -> Option<Vec<u32>> {
    let bytes = std::fs::read(path).ok()?;
    let (words, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return None;
    }
    let words: Vec<_> = words.iter().copied().map(u32::from_le_bytes).collect();
    is_valid_spirv_words(&words).then_some(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_spirv_through_atomic_disk_cache() {
        let dir = std::env::temp_dir().join("strata_shader_cache_test");
        let cache = ShaderDiskCache::new(&dir);
        let key_prog = [0xbf81_0000u32, 0x1234_5678];
        let spv = vec![0x0723_0203u32, 0x0001_0600, 0, 10, 0, 0x0002_0011, 1];

        cache.store(&key_prog, &spv).unwrap();
        let path = cache.entry_path(hash_rdna2(&key_prog));
        assert_eq!(cache.load(&key_prog).as_ref(), Some(&spv));
        std::fs::write(&path, &std::fs::read(&path).unwrap()[..24]).unwrap();
        assert!(cache.load(&key_prog).is_none());
        assert!(cache.entries().is_empty());
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| cache.store(&key_prog, &spv).unwrap());
            }
        });
        assert_eq!(cache.load(&key_prog), Some(spv));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn per_stage_cache_keys_do_not_collide() {
        let dir = std::env::temp_dir().join(format!(
            "strata_shader_stage_cache_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = ShaderDiskCache::new(&dir);
        let words = [0xbf81_0000u32];
        let k_cs = hash_rdna2_for_stage(crate::ssa::Stage::Compute, &words);
        let k_vs = hash_rdna2_for_stage(crate::ssa::Stage::Vertex, &words);
        let k_ps = hash_rdna2_for_stage(crate::ssa::Stage::Pixel, &words);
        assert_ne!(k_cs, k_vs);
        assert_ne!(k_vs, k_ps);
        assert_ne!(k_cs, k_ps);

        let spv_cs = vec![0x0723_0203, 0x0001_0600, 0, 1, 0, 0x0001_0000];
        let spv_ps = vec![0x0723_0203, 0x0001_0600, 0, 2, 0, 0x0001_0000];
        cache
            .store_for_stage(crate::ssa::Stage::Compute, &words, &spv_cs)
            .unwrap();
        cache
            .store_for_stage(crate::ssa::Stage::Pixel, &words, &spv_ps)
            .unwrap();
        assert_eq!(
            cache.load_for_stage(crate::ssa::Stage::Compute, &words),
            Some(spv_cs)
        );
        assert_eq!(
            cache.load_for_stage(crate::ssa::Stage::Pixel, &words),
            Some(spv_ps)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_key_hashes_all_shader_env_flags() {
        let mut seen = std::collections::BTreeSet::new();
        for &flag in SHADER_AFFECTING_ENV_FLAGS {
            assert!(flag.starts_with("STRATA_"), "unexpected flag {flag}");
            assert!(seen.insert(flag), "duplicate flag {flag}");
        }
        assert!(seen.contains("STRATA_WAVE64_FOLD"));
        assert!(seen.contains("STRATA_GROUP_PACK"));
        assert!(seen.contains("STRATA_RAY_QUERY"));
        assert!(seen.contains("STRATA_RADV_BVH64"));
        assert!(seen.contains("STRATA_HOST_FLOAT"));
        assert!(seen.contains("STRATA_WATER_TILE_SLOTS"));
        assert!(seen.contains("STRATA_MAX_RECORD_BYTES"));
        assert!(seen.contains("STRATA_NVIDIA_EXACT_FLOAT"));
        assert!(seen.contains("STRATA_NONUNIFORM_SAMPLER"));
        assert!(seen.contains("STRATA_BINDLESS_FEEDBACK"));
        assert!(seen.contains("STRATA_NAN_SCRUB"));

        let base = semantic_flags_seed_with(|_| None);
        let mut seeds = std::collections::BTreeSet::new();
        seeds.insert(base);
        for &flag in SHADER_AFFECTING_ENV_FLAGS {
            let toggled = semantic_flags_seed_with(|n| (n == flag).then(|| "1".to_string()));
            assert_ne!(toggled, base, "flag {flag} did not affect cache seed");
            assert!(
                seeds.insert(toggled),
                "flag {flag} collided with another flag's cache seed"
            );
        }
    }

    #[test]
    fn deferred_shader_library_stages_flushes_and_trims() {
        let dir =
            std::env::temp_dir().join(format!("strata_deferred_lib_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = ShaderLibraryConfig {
            save_interval_s: 60,
            store_later: true,
            trim_max_entries: 2,
            skip_pipelines: false,
        };
        let mut lib = DeferredShaderLibrary::new(&dir, cfg);
        let spv1 = vec![0x0723_0203, 0x0001_0600, 0, 1, 0, 0x0001_0000];
        let spv2 = vec![0x0723_0203, 0x0001_0600, 0, 2, 0, 0x0001_0000];
        let spv3 = vec![0x0723_0203, 0x0001_0600, 0, 3, 0, 0x0001_0000];
        lib.put(1, spv1.clone()).unwrap();
        lib.put(2, spv2.clone()).unwrap();
        lib.put(3, spv3.clone()).unwrap();
        assert_eq!(lib.pending_len(), 3);
        assert_eq!(lib.get(2), Some(spv2));
        // Periodic flush before interval elapses does nothing.
        assert_eq!(lib.maybe_flush_periodic().unwrap(), 0);
        assert_eq!(lib.pending_len(), 3);
        // Immediate flush writes all 3 and trims down to 2 on disk.
        assert_eq!(lib.flush_now().unwrap(), 3);
        assert_eq!(lib.pending_len(), 0);
        let disk = ShaderDiskCache::new(&dir);
        assert_eq!(disk.entries().len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_pipeline_cache_writer_persists_in_background() {
        let dir = std::env::temp_dir().join(format!(
            "strata_async_cache_writer_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let writer = AsyncPipelineCacheWriter::spawn(&dir, 4);
        let spv = vec![0x0723_0203, 0x0001_0600, 0, 5, 0, 0x0001_0000];
        assert!(writer.enqueue(0xABCD, spv.clone()));
        assert_eq!(writer.flush_and_stop(), 1);
        let disk = ShaderDiskCache::new(&dir);
        assert_eq!(disk.load_key(0xABCD), Some(spv));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn memoized_env_flags_support_test_override_and_reset() {
        let words = [0xbf81_0000u32, 0xdead_beef];
        let base_hash = with_env_override_for_tests(
            |_| None,
            || {
                assert!(!cache_only_mode_enabled());
                assert!(early_depth_enabled());
                assert_eq!(rdna_opt_level(), 1);
                assert_eq!(rdna_float_mode(), RdnaFloatMode::Default);
                assert_eq!(shader_opt_mask(), SHADER_OPT_DEFAULT);
                assert!(!should_skip_pipeline(0x1234));
                hash_rdna2(&words)
            },
        );

        let toggled_hash = with_env_override_for_tests(
            |name| match name {
                "STRATA_SHADER_CACHE_ONLY" => Some("1".to_string()),
                "STRATA_EARLY_DEPTH" => Some("0".to_string()),
                "STRATA_RDNA_OPT" => Some("0".to_string()),
                "STRATA_RDNA_FLOAT" => Some("strict".to_string()),
                "STRATA_SHADER_OPT" => Some("191".to_string()),
                "STRATA_SKIP_PIPELINES" => Some("0x1234".to_string()),
                "STRATA_BVH_MISS" => Some("1".to_string()),
                "STRATA_RT_OFF_SKIP_HASHES" => Some("0x5678".to_string()),
                "STRATA_WAVE64_FOLD" => Some("1".to_string()),
                _ => None,
            },
            || {
                assert!(cache_only_mode_enabled());
                assert!(!early_depth_enabled());
                assert_eq!(rdna_opt_level(), 0);
                assert_eq!(rdna_float_mode(), RdnaFloatMode::Strict);
                assert_eq!(shader_opt_mask(), 191);
                assert!(cross_branch_raw_srv_reuse_enabled());
                assert!(should_skip_pipeline(0x1234));
                assert!(!should_skip_pipeline(0x9999));
                assert!(should_skip_rt_shader(0x5678));
                hash_rdna2(&words)
            },
        );
        assert_ne!(base_hash, toggled_hash);
        // Memoized source hash is stable across repeated calls.
        assert_eq!(compiler_source_hash_u64(), compiler_source_hash_u64());
        // Calling reset_env_cache_for_tests() succeeds cleanly.
        reset_env_cache_for_tests();
    }

    #[test]
    fn roundtrips_emulated_mesh_through_atomic_disk_cache() {
        let dir =
            std::env::temp_dir().join(format!("strata_emu_mesh_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = ShaderDiskCache::new(&dir);
        let words = [0xbf81_0000u32, 0x1122_3344];
        let desc = crate::geometry::MeshShaderDesc::default();
        let attrs = [0u8, 2, 5];
        let emu = crate::geometry::EmulatedMeshSpirv {
            compute: vec![0x0723_0203u32, 0x0001_0600, 0, 10, 0, 0x0002_0011, 1],
            vertex: vec![0x0723_0203u32, 0x0001_0600, 0, 11, 0, 0x0002_0011, 1],
            param_locations: vec![0, 2],
            max_vertices: 64,
            max_primitives: 64,
        };

        cache
            .store_emulated_mesh(&words, &desc, &attrs, &emu)
            .unwrap();
        let loaded = cache
            .load_emulated_mesh(&words, &desc, &attrs)
            .expect("loads emulated mesh");
        assert_eq!(loaded.compute, emu.compute);
        assert_eq!(loaded.vertex, emu.vertex);
        assert_eq!(loaded.param_locations, emu.param_locations);
        assert_eq!(loaded.max_vertices, emu.max_vertices);
        assert_eq!(loaded.max_primitives, emu.max_primitives);
        // `.bin` entries must not be mistaken for `.spv` in `entries()`.
        assert!(cache.entries().is_empty());

        // Truncated/corrupted entry is rejected cleanly.
        let key = hash_emulated_mesh(&words, &desc, &attrs);
        let path = cache.emulated_mesh_entry_path(key);
        let raw = std::fs::read(&path).unwrap();
        std::fs::write(&path, &raw[..raw.len() - 1]).unwrap();
        assert!(cache.load_emulated_mesh(&words, &desc, &attrs).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn emulated_mesh_cache_keys_differ_by_desc_and_pixel_attrs() {
        let words = [0xbf81_0000u32, 0xdead_beef];
        let desc_a = crate::geometry::MeshShaderDesc::default();
        let mut desc_b = desc_a;
        desc_b.max_vertices = 128;

        let k_a = hash_emulated_mesh(&words, &desc_a, &[0, 1]);
        let k_b = hash_emulated_mesh(&words, &desc_b, &[0, 1]);
        let k_c = hash_emulated_mesh(&words, &desc_a, &[0, 2]);
        let k_native = hash_mesh_for_pixel(&words, &desc_a, &[0, 1]);

        assert_ne!(k_a, k_b);
        assert_ne!(k_a, k_c);
        assert_ne!(k_a, k_native);
    }
}
