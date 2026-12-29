//! Precompiled SPIR-V shader replacement loader.
//!
//! Looks for `<16-hex-hash>.<stage>.spv` files (`stage` in `vertex`, `pixel`,
//! `compute`, `mesh`) in `STRATA_SHADER_REPLACE=<dir>`, or in
//! `<exe_dir>/shader-replace` if that directory exists. When a replacement is
//! present for a title shader hash, `hang_guard` bypasses its built-in RX 580
//! skip list for that hash and the layer can substitute the replacement SPIR-V.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const STAGES: [&str; 4] = ["vertex", "pixel", "compute", "mesh"];

/// Policy for native shader replacements (`STRATA_FAST_SHADERS`: `auto` | `1` | `0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FastShaderPolicy {
    #[default]
    Auto,
    All,
    Off,
}

impl FastShaderPolicy {
    pub fn from_env() -> Self {
        Self::parse(crate::envx::var("STRATA_FAST_SHADERS").ok().as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "false" | "off" | "no") => Self::Off,
            Some("1" | "true" | "on" | "yes" | "all") => Self::All,
            _ => Self::Auto,
        }
    }

    pub fn enabled(self) -> bool {
        self != Self::Off
    }
}

struct Store {
    by_stage: HashMap<(u64, &'static str), Vec<u32>>,
    hashes: std::collections::HashSet<u64>,
}

fn store() -> &'static Store {
    static STORE: OnceLock<Store> = OnceLock::new();
    STORE.get_or_init(|| {
        let mut s = Store {
            by_stage: HashMap::new(),
            hashes: std::collections::HashSet::new(),
        };
        if let Some(dir) = resolve_dir() {
            load_dir(&dir, &mut s);
        }
        s
    })
}

fn resolve_dir() -> Option<PathBuf> {
    if let Ok(p) = crate::envx::var("STRATA_SHADER_REPLACE") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            if path.is_dir() {
                return Some(path);
            }
        }
    }
    let exe = std::env::current_exe().ok()?;
    let candidate = exe.parent()?.join("shader-replace");
    candidate.is_dir().then_some(candidate)
}

fn parse_filename(name: &str) -> Option<(u64, &'static str)> {
    let stem = name.strip_suffix(".spv")?;
    let (hex, stage_str) = stem.split_once('.')?;
    if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let hash = u64::from_str_radix(hex, 16).ok()?;
    let stage = STAGES.iter().copied().find(|&s| s == stage_str)?;
    Some((hash, stage))
}

fn decode_spirv(bytes: &[u8]) -> Option<Vec<u32>> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (words[0] == SPIRV_MAGIC).then_some(words)
}

fn load_dir(dir: &Path, s: &mut Store) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some((hash, stage)) = parse_filename(name) else {
            continue;
        };
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        if let Some(words) = decode_spirv(&bytes) {
            s.hashes.insert(hash);
            s.by_stage.insert((hash, stage), words);
        }
    }
    if !s.by_stage.is_empty() {
        crate::crash::log_line(&format!(
            "shader replace: loaded {} SPIR-V replacement(s) from {}",
            s.by_stage.len(),
            dir.display()
        ));
    }
}

/// Returns `true` if any stage replacement is loaded for `hash`.
pub fn has_replacement(hash: u64) -> bool {
    store().hashes.contains(&hash)
}

/// Returns the replacement SPIR-V words for `(hash, stage)`, if loaded.
pub fn get(hash: u64, stage: &str) -> Option<&'static [u32]> {
    let stage_static = STAGES.iter().copied().find(|&s| s == stage)?;
    store()
        .by_stage
        .get(&(hash, stage_static))
        .map(Vec::as_slice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_replacement_filenames() {
        assert_eq!(
            parse_filename("e8c962358d862e3f.compute.spv"),
            Some((0xe8c9_6235_8d86_2e3f, "compute"))
        );
        assert_eq!(
            parse_filename("0123456789abcdef.pixel.spv"),
            Some((0x0123_4567_89ab_cdef, "pixel"))
        );
        assert_eq!(parse_filename("short.compute.spv"), None);
        assert_eq!(parse_filename("e8c962358d862e3f.hull.spv"), None);
        assert_eq!(parse_filename("e8c962358d862e3f.compute.hlsl"), None);
    }

    #[test]
    fn validates_spirv_magic_and_alignment() {
        let mut valid = Vec::new();
        for w in [SPIRV_MAGIC, 0x0001_0600, 0, 1, 0] {
            valid.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(decode_spirv(&valid).map(|v| v.len()), Some(5));
        assert_eq!(decode_spirv(&valid[..19]), None);
        let bad_magic = [0u8; 20];
        assert_eq!(decode_spirv(&bad_magic), None);
    }

    #[test]
    fn fast_shader_policy_parses_defaults_and_overrides() {
        assert_eq!(FastShaderPolicy::parse(None), FastShaderPolicy::Auto);
        assert_eq!(FastShaderPolicy::parse(Some("1")), FastShaderPolicy::All);
        assert_eq!(FastShaderPolicy::parse(Some("off")), FastShaderPolicy::Off);
        assert!(FastShaderPolicy::Auto.enabled());
        assert!(!FastShaderPolicy::Off.enabled());
    }
}
