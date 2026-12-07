//! Auto-indexing of precompiled console pipeline methods (`0x1c8` graphics,
//! `0x218` compute) on fresh shader caches.
//!
//! Precompiled pipeline creation methods hand over console machine code rather
//! than full shader containers. The first [`HEAD_LEN`] (24) bytes carry the
//! program's compiler-emitted identity hash. By indexing each container's
//! program heads into `<cache>/precompiled/index.txt` (or `index-warm.txt`)
//! alongside `<container_hash>.cdxil`, a fresh run can resolve precompiled
//! pipelines immediately without missing geometry (e.g. character heads on
//! first launch).

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

/// Number of leading machine-code bytes that identify a precompiled console program.
pub const HEAD_LEN: usize = 24;

/// Minimum byte length for an index file to be considered populated.
pub const MIN_INDEX_BYTES: u64 = 1000;

/// One indexed program head extracted from a shader container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramHead {
    pub stage: String,
    pub head: [u8; HEAD_LEN],
}

/// One parsed line from `index.txt` or `index-warm.txt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecompiledIndexEntry {
    pub head_hex: String,
    pub stage: String,
    pub container_hash: String,
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Deterministic 128-bit content hash (dual-lane FNV-1a with independent seeds)
/// used to name cached `.cdxil` containers without external hashing crates.
pub fn container_hash_hex(bytes: &[u8]) -> String {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4 ^ (bytes.len() as u64);
    for (i, &b) in bytes.iter().enumerate() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(PRIME);
        h2 ^= u64::from(b).wrapping_add((i as u64).wrapping_mul(31));
        h2 = h2.wrapping_mul(PRIME);
    }
    format!("{h1:016x}{h2:016x}")
}

/// Resolve the `precompiled` sibling directory for a shader-cache directory
/// (or return `dir` directly if it is already named `precompiled`).
fn resolve_precompiled_dir(dir: &Path) -> PathBuf {
    if dir.file_name().and_then(|n| n.to_str()) == Some("precompiled") {
        dir.to_path_buf()
    } else {
        dir.with_file_name("precompiled")
    }
}

/// Whether the precompiled pipeline method index (`index.txt` or `index-warm.txt`)
/// is already present and populated (> [`MIN_INDEX_BYTES`] bytes) beside `dir`.
pub fn precompiled_index_present(dir: &Path) -> bool {
    let precompiled = resolve_precompiled_dir(dir);
    ["index.txt", "index-warm.txt"]
        .iter()
        .any(|file| fs::metadata(precompiled.join(file)).is_ok_and(|m| m.len() > MIN_INDEX_BYTES))
}

/// Extract program heads from a DXBC/XBCH shader container's `DXIL` or `ACCC`
/// parts.
///
/// DXBC layout:
/// - `0..4`: `"DXBC"`
/// - `28..32`: `u32` part count
/// - `32..32 + 4*count`: `u32` part offsets
/// - At each part offset: 4-byte FourCC + 4-byte part byte length + payload.
///
/// Inside `DXIL`/`ACCC` payloads, each program entry begins with at least
/// [`HEAD_LEN`] bytes of console machine code carrying its 24-byte identity.
pub fn extract_program_heads(container: &[u8]) -> Vec<ProgramHead> {
    let mut out = Vec::new();
    if container.len() < 32 || &container[0..4] != b"DXBC" {
        return out;
    }
    let part_count =
        u32::from_le_bytes([container[28], container[29], container[30], container[31]]) as usize;
    let table_end = match 32usize.checked_add(part_count.saturating_mul(4)) {
        Some(end) if end <= container.len() => end,
        _ => return out,
    };
    for i in 0..part_count {
        let off_pos = 32 + i * 4;
        if off_pos + 4 > table_end {
            break;
        }
        let part_off = u32::from_le_bytes([
            container[off_pos],
            container[off_pos + 1],
            container[off_pos + 2],
            container[off_pos + 3],
        ]) as usize;
        if part_off + 8 > container.len() {
            continue;
        }
        let fourcc = &container[part_off..part_off + 4];
        let part_len = u32::from_le_bytes([
            container[part_off + 4],
            container[part_off + 5],
            container[part_off + 6],
            container[part_off + 7],
        ]) as usize;
        let payload_start = part_off + 8;
        let Some(payload_end) = payload_start.checked_add(part_len) else {
            continue;
        };
        if payload_end > container.len() {
            continue;
        }
        if fourcc == b"DXIL" || fourcc == b"ACCC" {
            let payload = &container[payload_start..payload_end];
            if payload.len() >= HEAD_LEN {
                let mut head = [0u8; HEAD_LEN];
                head.copy_from_slice(&payload[..HEAD_LEN]);
                let stage = match fourcc {
                    b"ACCC" => "Compute",
                    _ => "Graphics",
                };
                out.push(ProgramHead {
                    stage: stage.to_string(),
                    head,
                });
            }
        }
    }
    out
}

fn store_container(dir: &Path, hash: &str, bytes: &[u8]) -> io::Result<()> {
    let file = dir.join(format!("{hash}.cdxil"));
    match fs::read(&file) {
        Ok(old) if old == bytes => return Ok(()),
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let tmp = dir.join(format!("{hash}.cdxil.tmp"));
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, &file)?;
    Ok(())
}

/// Record `container`'s programs in `<precompiled_dir>/index-warm.txt` and cache
/// the container bytes as `<hash>.cdxil` without running shader translation.
///
/// Returns the number of newly added index lines.
pub fn index_container(precompiled_dir: &Path, container: &[u8]) -> io::Result<usize> {
    let programs = extract_program_heads(container);
    if programs.is_empty() {
        return Ok(0);
    }
    fs::create_dir_all(precompiled_dir)?;
    let hash = container_hash_hex(container);
    store_container(precompiled_dir, &hash, container)?;

    let warm_path = precompiled_dir.join("index-warm.txt");
    let mut existing = HashSet::new();
    if let Ok(file) = fs::File::open(&warm_path) {
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            if !line.trim().is_empty() {
                existing.insert(line);
            }
        }
    }

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&warm_path)?;
    let mut added = 0usize;
    for prog in programs {
        let line = format!("{} {} {}", hex_encode(&prog.head), prog.stage, hash);
        if existing.insert(line.clone()) {
            writeln!(file, "{line}")?;
            added += 1;
        }
    }
    file.flush()?;
    Ok(added)
}

/// Complete offline/fresh-cache index builder that publishes containers first
/// and atomically replaces `index.txt` on [`IndexBuilder::finish`].
pub struct IndexBuilder {
    dir: PathBuf,
    heads: BTreeMap<[u8; HEAD_LEN], Vec<(String, String)>>,
}

impl IndexBuilder {
    pub fn new(dir: PathBuf) -> io::Result<Self> {
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            heads: BTreeMap::new(),
        })
    }

    /// Extract program heads from `container` and persist the container blob.
    pub fn add(&mut self, container: &[u8]) -> io::Result<usize> {
        let programs = extract_program_heads(container);
        if programs.is_empty() {
            return Ok(0);
        }
        let hash = container_hash_hex(container);
        store_container(&self.dir, &hash, container)?;
        let mut added = 0usize;
        for p in programs {
            let entries = self.heads.entry(p.head).or_default();
            let entry = (p.stage, hash.clone());
            if !entries.contains(&entry) {
                entries.push(entry);
                added += 1;
            }
        }
        Ok(added)
    }

    /// Atomically write `index.txt` and return the number of unique program heads.
    pub fn finish(self) -> io::Result<usize> {
        if self.heads.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "no native shader programs found",
            ));
        }
        let tmp = self.dir.join("index.txt.tmp");
        {
            let file = fs::File::create(&tmp)?;
            let mut out = BufWriter::new(file);
            for (head, entries) in &self.heads {
                let head_hex = hex_encode(head);
                for (stage, hash) in entries {
                    writeln!(out, "{head_hex} {stage} {hash}")?;
                }
            }
            out.flush()?;
            out.get_ref().sync_all()?;
        }
        fs::rename(&tmp, self.dir.join("index.txt"))?;
        Ok(self.heads.len())
    }
}

/// Look up all indexed container entries matching a 24-byte program `head`
/// across `index.txt` and `index-warm.txt`.
pub fn lookup_program_head(
    precompiled_dir: &Path,
    head: &[u8; HEAD_LEN],
) -> io::Result<Vec<PrecompiledIndexEntry>> {
    let target = hex_encode(head);
    let mut results = Vec::new();
    for name in ["index.txt", "index-warm.txt"] {
        let path = precompiled_dir.join(name);
        let Ok(file) = fs::File::open(&path) else {
            continue;
        };
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            let mut parts = line.split_whitespace();
            let (Some(h), Some(stage), Some(hash)) = (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if h == target {
                let entry = PrecompiledIndexEntry {
                    head_hex: h.to_string(),
                    stage: stage.to_string(),
                    container_hash: hash.to_string(),
                };
                if !results.contains(&entry) {
                    results.push(entry);
                }
            }
        }
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dxbc_container(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"DXBC");
        buf.extend_from_slice(&[0u8; 16]); // digest
        buf.extend_from_slice(&1u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u32.to_le_bytes()); // total size placeholder
        buf.extend_from_slice(&1u32.to_le_bytes()); // part count = 1
        let part_offset = 36u32;
        buf.extend_from_slice(&part_offset.to_le_bytes());
        buf.extend_from_slice(fourcc);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
        let total = buf.len() as u32;
        buf[24..28].copy_from_slice(&total.to_le_bytes());
        buf
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("strata_precompiled_{label}_{nanos}"))
    }

    #[test]
    fn index_container_deduplicates_and_resolves_head() {
        let root = unique_temp_dir("warm");
        let precompiled = root.join("precompiled");
        let shader_cache = root.join("shaders");

        assert!(!precompiled_index_present(&shader_cache));

        let head: [u8; HEAD_LEN] =
            std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(1));
        let mut payload = head.to_vec();
        payload.extend_from_slice(&[0xAA; 16]);
        let container = make_dxbc_container(b"ACCC", &payload);

        let first = index_container(&precompiled, &container).unwrap();
        assert_eq!(first, 1);
        let second = index_container(&precompiled, &container).unwrap();
        assert_eq!(
            second, 0,
            "duplicate container must not append duplicate line"
        );

        let hits = lookup_program_head(&precompiled, &head).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].stage, "Compute");
        assert!(
            precompiled
                .join(format!("{}.cdxil", hits[0].container_hash))
                .exists()
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn index_builder_publishes_atomic_index_and_triggers_present_check() {
        let root = unique_temp_dir("builder");
        let precompiled = root.join("precompiled");
        let shader_cache = root.join("shaders");

        let mut builder = IndexBuilder::new(precompiled.clone()).unwrap();
        // Add enough distinct containers so index.txt exceeds MIN_INDEX_BYTES (1000).
        for idx in 0u8..16 {
            let mut head = [0u8; HEAD_LEN];
            head[0] = idx;
            head[23] = idx ^ 0x5A;
            let container = make_dxbc_container(b"DXIL", &head);
            assert_eq!(builder.add(&container).unwrap(), 1);
        }
        let count = builder.finish().unwrap();
        assert_eq!(count, 16);
        assert!(precompiled_index_present(&shader_cache));
        assert!(precompiled_index_present(&precompiled));

        let _ = fs::remove_dir_all(&root);
    }
}
