//! Translated shaders kept on disk: every boot translated the title's ~1,500 pipelines again,
//! seconds each, and the world's frames went black while they were made. An entry is keyed by the
//! program's words, the translator (`strata_shader::cache::hash_rdna2`, which folds in the compiler
//! version, the hash of the translator's sources and the shader-affecting switches) and the options
//! it was built with, so a changed translator never serves an old translation. It holds what the
//! pipelines use of a translation: the SPIR-V, the half views and the pixel inputs. Entries are
//! written atomically (`.tmp`, then rename); one that does not read back, or names other words, is
//! translated again. `STRATA_SHADER_DISK_CACHE=0` turns it off.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use strata_shader::rdna2::DecodedInst;
use strata_shader::ssa::BuildOptions;
use strata_shader::{CompileError, CompiledShader};

/// Bump when the entry's layout changes.
const ENCODE_VERSION: u32 = 1;
const MAGIC: u32 = 0x5354_5343; // "STSC"

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// What a pipeline uses of a translation.
pub struct Translation {
    pub spirv: Vec<u32>,
    pub half_views: Vec<u32>,
    pub pixel_inputs: Vec<u8>,
}

impl From<CompiledShader> for Translation {
    fn from(c: CompiledShader) -> Self {
        Self {
            spirv: c.spirv,
            half_views: c.half_views,
            pixel_inputs: c.pixel_inputs,
        }
    }
}

fn dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        if crate::envx::var("STRATA_SHADER_DISK_CACHE").is_ok_and(|v| v.trim() == "0") {
            return None;
        }
        let d = crate::config::runtime()
            .cache_dir
            .join("spirv")
            .join(format!(
                "{:016x}",
                strata_shader::cache::compiler_source_hash_u64()
            ));
        std::fs::create_dir_all(&d).ok()?;
        Some(d)
    })
    .as_ref()
}

fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn fnv_words(mut h: u64, words: &[u32]) -> u64 {
    for &w in words {
        h = fnv(h, &w.to_le_bytes());
    }
    h
}

/// Formats `opts` deterministically, sorting `BuildOptions::nsa_addresses`
/// (a `HashMap` with randomized iteration order) so identical options always
/// produce identical disk-cache keys across runs.
fn hash_build_options(mut h: u64, opts: &BuildOptions) -> u64 {
    if opts.nsa_addresses.is_empty() {
        let s = format!("{opts:?}");
        return fnv(h, s.as_bytes());
    }
    let mut normalized = opts.clone();
    normalized.nsa_addresses.clear();
    let s = format!("{normalized:?}");
    h = fnv(h, s.as_bytes());
    let mut entries: Vec<(&usize, &Vec<u8>)> = opts.nsa_addresses.iter().collect();
    entries.sort_unstable_by_key(|(k, _)| *k);
    for (&k, v) in entries {
        h = fnv(h, &(k as u64).to_le_bytes());
        h = fnv(h, &(v.len() as u64).to_le_bytes());
        h = fnv(h, v);
    }
    h
}

/// The entry's name, and a second hash of the same inputs stored inside
/// it, so two keys that share a name are told apart.
///
/// `strata_shader::cache::hash_rdna2` already folds in `COMPILER_VERSION`,
/// `compiler_source_hash_u64()` and `semantic_flags_seed()` (all
/// shader-affecting env switches).
fn key(words: &[u32], workgroup_size: [u32; 3], opts: &BuildOptions) -> (u64, u64) {
    let mut setup_h = fnv(0xcbf2_9ce4_8422_2325, &ENCODE_VERSION.to_le_bytes());
    setup_h = fnv_words(setup_h, &workgroup_size);
    setup_h = hash_build_options(setup_h, opts);
    let name = strata_shader::cache::hash_rdna2(words)
        ^ setup_h
        ^ strata_shader::title_fixes::cache_salt(words);
    let mut check_h = fnv(0x9e37_79b9_7f4a_7c15, &ENCODE_VERSION.to_le_bytes());
    check_h = fnv_words(check_h, &workgroup_size);
    check_h = hash_build_options(check_h, opts);
    let check = fnv_words(check_h, words);
    (name, check)
}

fn encode(check: u64, words: usize, t: &Translation) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + 4 * t.spirv.len());
    for v in [MAGIC, ENCODE_VERSION] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&check.to_le_bytes());
    for n in [
        words,
        t.spirv.len(),
        t.half_views.len(),
        t.pixel_inputs.len(),
    ] {
        out.extend_from_slice(&(n as u32).to_le_bytes());
    }
    for w in t.spirv.iter().chain(&t.half_views) {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&t.pixel_inputs);
    out
}

fn decode(bytes: &[u8], check: u64, words: usize) -> Option<Translation> {
    let u32_at = |i: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(i..i + 4)?.try_into().ok()?))
    };
    if u32_at(0)? != MAGIC || u32_at(4)? != ENCODE_VERSION {
        return None;
    }
    if u64::from_le_bytes(bytes.get(8..16)?.try_into().ok()?) != check
        || u32_at(16)? as usize != words
    {
        return None;
    }
    let (n_spirv, n_half, n_inputs) = (
        u32_at(20)? as usize,
        u32_at(24)? as usize,
        u32_at(28)? as usize,
    );
    let mut at = 32usize;
    let mut take = |n: usize| -> Option<Vec<u32>> {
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
    let spirv = take(n_spirv)?;
    let half_views = take(n_half)?;
    let pixel_inputs = bytes.get(at..at + n_inputs)?.to_vec();
    if at + n_inputs != bytes.len() || spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return None;
    }
    Some(Translation {
        spirv,
        half_views,
        pixel_inputs,
    })
}

fn record_hit() {
    let hits = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if hits.is_power_of_two() && hits >= 64 {
        crate::crash::log_line(&format!(
            "shader cache: {hits} translations read from disk, {} made",
            MISSES.load(Ordering::Relaxed)
        ));
    }
}

/// `strata_shader::compile_rdna2_with_decoded`, through the disk cache:
/// the translation and the decoded program it was made from.
pub fn compile(
    words: &[u32],
    workgroup_size: [u32; 3],
    opts: &BuildOptions,
) -> Result<(Translation, Vec<DecodedInst>), CompileError> {
    let Some(dir) = dir() else {
        let (c, d) = strata_shader::compile_rdna2_with_decoded(words, workgroup_size, opts)?;
        return Ok((c.into(), d));
    };
    let (name, check) = key(words, workgroup_size, opts);
    let path = dir.join(format!("{name:016x}.bin"));
    if let Ok(bytes) = std::fs::read(&path)
        && let Some(t) = decode(&bytes, check, words.len())
    {
        // The program the translation was made from: the translator
        // decodes the fixed words, or their water-tile rewrite.
        let fixed = strata_shader::title_fixes::fixed(words);
        let rewritten = strata_shader::water_tile::rewrite_water_tile_slots_words(&fixed);
        if let Ok(decoded) =
            strata_shader::rdna2::decode_program(rewritten.as_deref().unwrap_or(&fixed))
        {
            record_hit();
            return Ok((t, decoded));
        }
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let (c, decoded) = strata_shader::compile_rdna2_with_decoded(words, workgroup_size, opts)?;
    let t: Translation = c.into();
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp{}.{seq}", std::process::id()));
    if std::fs::write(&tmp, encode(check, words.len(), &t)).is_ok()
        && std::fs::rename(&tmp, &path).is_err()
    {
        let _ = std::fs::remove_file(&tmp);
    }
    Ok((t, decoded))
}

/// `strata_shader::geometry::translate_mesh_emulated_for_pixel`, persisted to
/// `strata_shader::cache::ShaderDiskCache` on disk.
pub fn compile_mesh_emulated(
    words: &[u32],
    desc: &strata_shader::geometry::MeshShaderDesc,
    pixel_read_attrs: &[u8],
) -> Result<strata_shader::geometry::EmulatedMeshSpirv, strata_shader::rdna2::DecodeError> {
    let Some(dir) = dir() else {
        return strata_shader::geometry::translate_mesh_emulated_for_pixel(
            words,
            desc,
            pixel_read_attrs,
        );
    };
    let cache = strata_shader::cache::ShaderDiskCache::new(dir);
    if let Some(hit) = cache.load_emulated_mesh(words, desc, pixel_read_attrs) {
        record_hit();
        return Ok(hit);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let emu =
        strata_shader::geometry::translate_mesh_emulated_for_pixel(words, desc, pixel_read_attrs)?;
    let _ = cache.store_emulated_mesh(words, desc, pixel_read_attrs, &emu);
    Ok(emu)
}

/// `strata_shader::geometry::translate_mesh_for_pixel`, persisted to disk.
pub fn compile_mesh_native(
    words: &[u32],
    desc: &strata_shader::geometry::MeshShaderDesc,
    pixel_read_attrs: &[u8],
) -> Result<Vec<u32>, strata_shader::rdna2::DecodeError> {
    let Some(dir) = dir() else {
        return strata_shader::geometry::translate_mesh_for_pixel(words, desc, pixel_read_attrs);
    };
    let cache = strata_shader::cache::ShaderDiskCache::new(dir);
    if let Some(hit) = cache.load_mesh_for_pixel(words, desc, pixel_read_attrs) {
        record_hit();
        return Ok(hit);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let spv = strata_shader::geometry::translate_mesh_for_pixel(words, desc, pixel_read_attrs)?;
    let _ = cache.store_mesh_for_pixel(words, desc, pixel_read_attrs, &spv);
    Ok(spv)
}

/// `strata_shader::geometry::translate_task_rdna2`, persisted to disk.
pub fn compile_task(
    words: &[u32],
    desc: &strata_shader::geometry::TaskShaderDesc,
) -> Result<Vec<u32>, strata_shader::rdna2::DecodeError> {
    let Some(dir) = dir() else {
        return strata_shader::geometry::translate_task_rdna2(words, desc);
    };
    let cache = strata_shader::cache::ShaderDiskCache::new(dir);
    if let Some(hit) = cache.load_task(words, desc) {
        record_hit();
        return Ok(hit);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let spv = strata_shader::geometry::translate_task_rdna2(words, desc)?;
    let _ = cache.store_task(words, desc, &spv);
    Ok(spv)
}

/// `strata_shader::tessellation::translate_hull_rdna2` with its images in slots from `slots`
/// (`(texture, storage)` bases), persisted to disk.
pub fn compile_hull(
    words: &[u32],
    desc: &strata_shader::tessellation::HullShaderDesc,
    slots: (u32, u32),
) -> Result<Vec<u32>, strata_shader::rdna2::DecodeError> {
    let Some(dir) = dir() else {
        return strata_shader::tessellation::translate_hull_rdna2_slots(words, desc, slots);
    };
    let salt = (u64::from(slots.0) << 32) | u64::from(slots.1);
    let cache = strata_shader::cache::ShaderDiskCache::new(dir);
    if let Some(hit) =
        cache.load_for_stage_salted(strata_shader::ssa::Stage::TessControl, words, salt)
    {
        record_hit();
        return Ok(hit);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let spv = strata_shader::tessellation::translate_hull_rdna2_slots(words, desc, slots)?;
    let _ = cache.store_for_stage_salted(strata_shader::ssa::Stage::TessControl, words, salt, &spv);
    Ok(spv)
}

/// `strata_shader::tessellation::translate_domain_rdna2` with its images in slots from `slots`
/// (`(texture, storage)` bases), persisted to disk.
pub fn compile_domain(
    words: &[u32],
    desc: &strata_shader::tessellation::DomainShaderDesc,
    slots: (u32, u32),
) -> Result<Vec<u32>, strata_shader::rdna2::DecodeError> {
    let Some(dir) = dir() else {
        return strata_shader::tessellation::translate_domain_rdna2_slots(words, desc, slots);
    };
    let salt = (u64::from(slots.0) << 32) | u64::from(slots.1);
    let cache = strata_shader::cache::ShaderDiskCache::new(dir);
    if let Some(hit) = cache.load_for_stage_salted(strata_shader::ssa::Stage::TessEval, words, salt)
    {
        record_hit();
        return Ok(hit);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let spv = strata_shader::tessellation::translate_domain_rdna2_slots(words, desc, slots)?;
    let _ = cache.store_for_stage_salted(strata_shader::ssa::Stage::TessEval, words, salt, &spv);
    Ok(spv)
}

/// `strata_shader::geometry::translate_geometry_rdna2` with its images in slots from `slots`
/// (`(texture, storage)` bases), persisted to disk.
pub fn compile_geometry(
    words: &[u32],
    desc: &strata_shader::geometry::GeometryShaderDesc,
    slots: (u32, u32),
) -> Result<Vec<u32>, strata_shader::rdna2::DecodeError> {
    let Some(dir) = dir() else {
        return strata_shader::geometry::translate_geometry_rdna2_slots(words, desc, slots);
    };
    let salt = (u64::from(slots.0) << 32) | u64::from(slots.1);
    let cache = strata_shader::cache::ShaderDiskCache::new(dir);
    if let Some(hit) = cache.load_for_stage_salted(strata_shader::ssa::Stage::Geometry, words, salt)
    {
        record_hit();
        return Ok(hit);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let spv = strata_shader::geometry::translate_geometry_rdna2_slots(words, desc, slots)?;
    let _ = cache.store_for_stage_salted(strata_shader::ssa::Stage::Geometry, words, salt, &spv);
    Ok(spv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_reads_back_only_for_its_own_program() {
        let t = Translation {
            spirv: vec![0x0723_0203, 0x0001_0600, 0, 9, 0, 1, 2],
            half_views: vec![3, 4],
            pixel_inputs: vec![5, 6, 7],
        };
        let bytes = encode(42, 10, &t);
        let back = decode(&bytes, 42, 10).expect("reads back");
        assert_eq!(back.spirv, t.spirv);
        assert_eq!(back.half_views, t.half_views);
        assert_eq!(back.pixel_inputs, t.pixel_inputs);
        assert!(decode(&bytes, 43, 10).is_none());
        assert!(decode(&bytes, 42, 11).is_none());
        assert!(decode(&bytes[..bytes.len() - 1], 42, 10).is_none());
    }

    #[test]
    fn keys_differ_by_options_and_words() {
        let a = key(&[1, 2, 3], [64, 1, 1], &BuildOptions::default());
        let b = key(&[1, 2, 4], [64, 1, 1], &BuildOptions::default());
        let c = key(&[1, 2, 3], [32, 1, 1], &BuildOptions::default());
        assert_ne!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn keys_are_deterministic_with_nsa_addresses() {
        let mut opts1 = BuildOptions::default();
        let mut opts2 = BuildOptions::default();
        for (k, v) in [(0usize, vec![1u8, 2]), (4, vec![3]), (9, vec![4, 5, 6])] {
            opts1.nsa_addresses.insert(k, v);
        }
        for (k, v) in [(9usize, vec![4u8, 5, 6]), (0, vec![1, 2]), (4, vec![3])] {
            opts2.nsa_addresses.insert(k, v);
        }
        assert_eq!(
            key(&[1, 2, 3], [64, 1, 1], &opts1),
            key(&[1, 2, 3], [64, 1, 1], &opts2)
        );
    }
}
