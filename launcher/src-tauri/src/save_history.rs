//! Save History Snapshots + Checksum-Verified ZIP Export/Import (Item 86).
//!
//! Supports pre-launch, post-exit, and manual named snapshots, plus stored-ZIP
//! export/import with CRC32 + manifest set verification, path/symlink hardening,
//! bounded archive sizes, staged atomic restore, and pre-import recovery backup.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MANIFEST_ENTRY_NAME: &str = "strata-save-manifest.json";
pub const DEFAULT_MAX_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;
pub const DEFAULT_MAX_EXPANDED_BYTES: u64 = 256 * 1024 * 1024;
pub const DEFAULT_MAX_ENTRIES: usize = 4096;

#[derive(Debug, Clone, Copy)]
pub struct ArchiveLimits {
    pub max_archive_bytes: u64,
    pub max_expanded_bytes: u64,
    pub max_entries: usize,
}

impl Default for ArchiveLimits {
    fn default() -> Self {
        Self {
            max_archive_bytes: DEFAULT_MAX_ARCHIVE_BYTES,
            max_expanded_bytes: DEFAULT_MAX_EXPANDED_BYTES,
            max_entries: DEFAULT_MAX_ENTRIES,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaveSnapshotMeta {
    pub id: String,
    pub label: String,
    pub kind: String, // "pre-launch" | "post-exit" | "manual" | "recovery"
    pub created_at: u64,
    pub file_count: usize,
    pub total_bytes: u64,
    pub checksum_hex: String,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ZipManifest {
    schema: u32,
    label: String,
    created_at: u64,
    files: Vec<ZipManifestEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ZipManifestEntry {
    rel_path: String,
    size: u64,
    crc32: u32,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Validates that an archive entry path is a clean, relative, normalized POSIX path
/// with no traversal, drive prefixes, roots, backslashes, NUL bytes, or empty segments.
pub fn validate_archive_rel_path(raw: &str) -> Result<PathBuf, String> {
    if raw.is_empty() {
        return Err("empty archive entry path".to_string());
    }
    if raw.contains('\0') {
        return Err(format!("NUL byte in archive entry path '{raw}'"));
    }
    if raw.contains('\\') {
        return Err(format!(
            "backslash not allowed in archive entry path '{raw}'"
        ));
    }
    if raw.starts_with('/') || raw.ends_with('/') || raw.contains("//") {
        return Err(format!("malformed slashes in archive entry path '{raw}'"));
    }
    if raw.contains(':') {
        return Err(format!(
            "drive or stream prefix not allowed in archive entry path '{raw}'"
        ));
    }
    if raw == MANIFEST_ENTRY_NAME {
        return Err(format!(
            "reserved manifest name '{raw}' cannot be listed as a save payload"
        ));
    }

    let mut clean = PathBuf::new();
    for segment in raw.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(format!("unsafe path segment '{segment}' in '{raw}'"));
        }
        if !is_portable_segment(segment) {
            return Err(format!(
                "non-portable path segment '{segment}' in '{raw}' (reserved device name, \
                 control character, wildcard, or trailing dot/space)"
            ));
        }
        let seg_path = Path::new(segment);
        let mut comps = seg_path.components();
        match (comps.next(), comps.next()) {
            (Some(Component::Normal(os)), None) => clean.push(os),
            _ => return Err(format!("non-normal path component in '{raw}'")),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(format!("empty normalized path for '{raw}'"));
    }
    Ok(clean)
}

/// Rejects segments Windows would reinterpret: reserved device names (with or
/// without an extension), trailing dots or spaces that Win32 silently strips,
/// control characters and characters invalid in Win32 file names. Applied on
/// every platform so a snapshot restores identically everywhere.
fn is_portable_segment(segment: &str) -> bool {
    const RESERVED: [&str; 22] = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7",
        "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    if segment.ends_with('.') || segment.ends_with(' ') {
        return false;
    }
    if segment
        .chars()
        .any(|c| c.is_control() || matches!(c, '<' | '>' | '"' | '|' | '?' | '*'))
    {
        return false;
    }
    let stem = segment.split('.').next().unwrap_or(segment).trim_end();
    !RESERVED.iter().any(|r| stem.eq_ignore_ascii_case(r))
}

/// True for symlinks, Windows junctions and any other directory reparse
/// point. Following one would let a snapshot read or a restore write escape
/// the saves directory.
fn is_link_like(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        if meta.is_dir() && meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return true;
        }
    }
    false
}

fn collect_files(
    root: &Path,
    base: &Path,
    limits: ArchiveLimits,
    total_bytes: &mut u64,
    out: &mut Vec<(String, Vec<u8>)>,
) -> Result<(), String> {
    let root_meta = match fs::symlink_metadata(root) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("metadata {}: {e}", root.display())),
    };
    if is_link_like(&root_meta) {
        return Err(format!(
            "refusing to follow symlink or reparse point {}",
            root.display()
        ));
    }
    if !root_meta.is_dir() {
        return Err(format!("expected directory at {}", root.display()));
    }

    let entries = fs::read_dir(root).map_err(|e| format!("read_dir {}: {e}", root.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("read_dir entry {}: {e}", root.display()))?;
        let p = entry.path();
        let meta =
            fs::symlink_metadata(&p).map_err(|e| format!("metadata {}: {e}", p.display()))?;
        if is_link_like(&meta) {
            return Err(format!(
                "refusing to archive symlink or reparse point {}",
                p.display()
            ));
        }
        if meta.is_dir() {
            collect_files(&p, base, limits, total_bytes, out)?;
        } else if meta.is_file() {
            if out.len() >= limits.max_entries {
                return Err(format!(
                    "save directory exceeds maximum entry count ({})",
                    limits.max_entries
                ));
            }
            let next_total = total_bytes
                .checked_add(meta.len())
                .ok_or_else(|| "save directory size overflow".to_string())?;
            if next_total > limits.max_expanded_bytes {
                return Err(format!(
                    "save directory exceeds maximum snapshot size ({} bytes)",
                    limits.max_expanded_bytes
                ));
            }
            let rel = p
                .strip_prefix(base)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            validate_archive_rel_path(&rel)?;
            // A save can grow after metadata was sampled. Limit the actual read,
            // and account for the bytes read rather than the stale file length.
            let remaining = limits.max_expanded_bytes - *total_bytes;
            let file = fs::File::open(&p).map_err(|e| format!("open {}: {e}", p.display()))?;
            let bytes =
                read_bounded(file, remaining).map_err(|e| format!("read {}: {e}", p.display()))?;
            *total_bytes += bytes.len() as u64;
            out.push((rel, bytes));
        }
    }
    Ok(())
}

fn read_bounded(reader: impl Read, limit: u64) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    reader
        .take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > limit {
        return Err("save directory exceeds maximum snapshot size".into());
    }
    Ok(bytes)
}

/// Writes an uncompressed (STORE) ZIP archive from `(name, data)` pairs.
fn write_stored_zip(path: &Path, entries: &[(String, Vec<u8>)]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut out = Vec::new();
    let mut central = Vec::new();

    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let crc = crc32(data);
        let size =
            u32::try_from(data.len()).map_err(|_| format!("entry '{name}' exceeds 4 GiB"))?;
        let local_offset = u32::try_from(out.len())
            .map_err(|_| "archive exceeds 4 GiB ZIP32 limit".to_string())?;
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| format!("entry name too long: '{name}'"))?;

        // Local file header
        out.write_all(&0x0403_4B50u32.to_le_bytes()).unwrap();
        out.write_all(&20u16.to_le_bytes()).unwrap(); // version
        out.write_all(&0u16.to_le_bytes()).unwrap(); // flags
        out.write_all(&0u16.to_le_bytes()).unwrap(); // method = STORE
        out.write_all(&0u16.to_le_bytes()).unwrap(); // time
        out.write_all(&0u16.to_le_bytes()).unwrap(); // date
        out.write_all(&crc.to_le_bytes()).unwrap();
        out.write_all(&size.to_le_bytes()).unwrap();
        out.write_all(&size.to_le_bytes()).unwrap();
        out.write_all(&name_len.to_le_bytes()).unwrap();
        out.write_all(&0u16.to_le_bytes()).unwrap(); // extra len
        out.write_all(name_bytes).unwrap();
        out.write_all(data).unwrap();

        // Central directory header
        central.write_all(&0x0201_4B50u32.to_le_bytes()).unwrap();
        central.write_all(&20u16.to_le_bytes()).unwrap();
        central.write_all(&20u16.to_le_bytes()).unwrap();
        central.write_all(&0u16.to_le_bytes()).unwrap();
        central.write_all(&0u16.to_le_bytes()).unwrap();
        central.write_all(&0u16.to_le_bytes()).unwrap();
        central.write_all(&0u16.to_le_bytes()).unwrap();
        central.write_all(&crc.to_le_bytes()).unwrap();
        central.write_all(&size.to_le_bytes()).unwrap();
        central.write_all(&size.to_le_bytes()).unwrap();
        central.write_all(&name_len.to_le_bytes()).unwrap();
        central.write_all(&0u16.to_le_bytes()).unwrap();
        central.write_all(&0u16.to_le_bytes()).unwrap();
        central.write_all(&0u16.to_le_bytes()).unwrap();
        central.write_all(&0u16.to_le_bytes()).unwrap();
        central.write_all(&0u32.to_le_bytes()).unwrap();
        central.write_all(&local_offset.to_le_bytes()).unwrap();
        central.write_all(name_bytes).unwrap();
    }

    let central_offset =
        u32::try_from(out.len()).map_err(|_| "archive exceeds 4 GiB ZIP32 limit".to_string())?;
    let central_size =
        u32::try_from(central.len()).map_err(|_| "central directory too large".to_string())?;
    let entry_count =
        u16::try_from(entries.len()).map_err(|_| "too many entries for ZIP32".to_string())?;
    out.extend_from_slice(&central);

    // End of central directory
    out.write_all(&0x0605_4B50u32.to_le_bytes()).unwrap();
    out.write_all(&0u16.to_le_bytes()).unwrap();
    out.write_all(&0u16.to_le_bytes()).unwrap();
    out.write_all(&entry_count.to_le_bytes()).unwrap();
    out.write_all(&entry_count.to_le_bytes()).unwrap();
    out.write_all(&central_size.to_le_bytes()).unwrap();
    out.write_all(&central_offset.to_le_bytes()).unwrap();
    out.write_all(&0u16.to_le_bytes()).unwrap();

    write_file_atomic(path, &out)
}

/// Writes `data` to a uniquely named temporary sibling, flushes it to disk and
/// renames it over `path`, so an interrupted write never leaves a truncated
/// file under the final name.
fn write_file_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("{} has no parent directory", path.display()))?;
    let name = path
        .file_name()
        .ok_or_else(|| format!("{} has no file name", path.display()))?
        .to_string_lossy();
    let tmp = parent.join(format!(".{name}.{}_{}.tmp", std::process::id(), now_nanos()));
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| format!("create {}: {e}", tmp.display()))?;
        file.write_all(data)
            .and_then(|()| file.sync_all())
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        drop(file);
        fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Picks a snapshot path that does not overwrite an existing snapshot (two
/// snapshots of the same kind can be taken within one second).
fn unique_snapshot_path(history_dir: &Path, id: &str) -> Result<(String, PathBuf), String> {
    for n in 0..1000u32 {
        let candidate = if n == 0 {
            id.to_string()
        } else {
            format!("{id}_{n}")
        };
        let path = history_dir.join(format!("{candidate}.zip"));
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((candidate, path)),
            Err(e) => return Err(format!("stat {}: {e}", path.display())),
            Ok(_) => continue,
        }
    }
    Err(format!("too many snapshots named {id} in {}", history_dir.display()))
}

fn read_stored_zip_bounded(
    path: &Path,
    limits: ArchiveLimits,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    let meta =
        fs::symlink_metadata(path).map_err(|e| format!("stat zip {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "refusing to read symlinked archive {}",
            path.display()
        ));
    }
    if meta.len() > limits.max_archive_bytes {
        return Err(format!(
            "archive size {} exceeds maximum allowed {} bytes",
            meta.len(),
            limits.max_archive_bytes
        ));
    }

    // The archive can grow after it was stat'ed: bound the bytes actually read.
    let file = fs::File::open(path).map_err(|e| format!("open zip {}: {e}", path.display()))?;
    let bytes = read_bounded(file, limits.max_archive_bytes).map_err(|_| {
        format!(
            "archive size exceeds maximum allowed {} bytes",
            limits.max_archive_bytes
        )
    })?;
    let mut pos = 0usize;
    let mut out = Vec::new();
    let mut seen_names = HashSet::new();
    let mut total_expanded: u64 = 0;

    while pos + 30 <= bytes.len() {
        let sig = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        if sig != 0x0403_4B50 {
            break;
        }
        if out.len() >= limits.max_entries.saturating_add(1) {
            return Err(format!(
                "archive exceeds maximum entry count ({})",
                limits.max_entries
            ));
        }
        let method = u16::from_le_bytes(bytes[pos + 8..pos + 10].try_into().unwrap());
        if method != 0 {
            return Err(format!(
                "unsupported zip compression method {method} (expected STORE)"
            ));
        }
        let expected_crc = u32::from_le_bytes(bytes[pos + 14..pos + 18].try_into().unwrap());
        let comp_size = u32::from_le_bytes(bytes[pos + 18..pos + 22].try_into().unwrap()) as usize;
        let uncomp_size =
            u32::from_le_bytes(bytes[pos + 22..pos + 26].try_into().unwrap()) as usize;
        if comp_size != uncomp_size {
            return Err("STORE zip entry has mismatched compressed/uncompressed sizes".to_string());
        }
        let name_len = u16::from_le_bytes(bytes[pos + 26..pos + 28].try_into().unwrap()) as usize;
        let extra_len = u16::from_le_bytes(bytes[pos + 28..pos + 30].try_into().unwrap()) as usize;

        let name_start = pos.checked_add(30).ok_or("zip offset overflow")?;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or("zip name overflow")?;
        let data_start = name_end
            .checked_add(extra_len)
            .ok_or("zip extra overflow")?;
        let data_end = data_start
            .checked_add(comp_size)
            .ok_or("zip data overflow")?;
        if data_end > bytes.len() {
            return Err("truncated zip entry".into());
        }

        total_expanded = total_expanded
            .checked_add(uncomp_size as u64)
            .ok_or("expanded size overflow")?;
        if total_expanded > limits.max_expanded_bytes {
            return Err(format!(
                "archive expanded size exceeds maximum allowed {} bytes",
                limits.max_expanded_bytes
            ));
        }

        let name = String::from_utf8(bytes[name_start..name_end].to_vec())
            .map_err(|e| format!("non-UTF-8 zip entry name: {e}"))?;
        if !seen_names.insert(name.clone()) {
            return Err(format!("duplicate zip entry '{name}'"));
        }

        let data = bytes[data_start..data_end].to_vec();
        if crc32(&data) != expected_crc {
            return Err(format!("CRC32 mismatch for zip entry '{name}'"));
        }
        out.push((name, data));
        pos = data_end;
    }
    Ok(out)
}

/// Creates a checksum-verified ZIP snapshot of `saves_dir` inside `history_dir`.
pub fn create_snapshot(
    saves_dir: &Path,
    history_dir: &Path,
    label: &str,
    kind: &str,
) -> Result<SaveSnapshotMeta, String> {
    create_snapshot_bounded(
        saves_dir,
        history_dir,
        label,
        kind,
        ArchiveLimits::default(),
    )
}

pub fn create_snapshot_bounded(
    saves_dir: &Path,
    history_dir: &Path,
    label: &str,
    kind: &str,
    limits: ArchiveLimits,
) -> Result<SaveSnapshotMeta, String> {
    let created_at = now_secs();
    let mut files = Vec::new();
    let mut total_bytes: u64 = 0;
    collect_files(saves_dir, saves_dir, limits, &mut total_bytes, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let manifest_entries: Vec<ZipManifestEntry> = files
        .iter()
        .map(|(rel, data)| ZipManifestEntry {
            rel_path: rel.clone(),
            size: data.len() as u64,
            crc32: crc32(data),
        })
        .collect();

    let manifest = ZipManifest {
        schema: 1,
        label: label.to_string(),
        created_at,
        files: manifest_entries,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    let checksum_hex = format!("{:08x}", crc32(&manifest_bytes));

    let mut zip_entries = files;
    zip_entries.push((MANIFEST_ENTRY_NAME.to_string(), manifest_bytes));

    fs::create_dir_all(history_dir)
        .map_err(|e| format!("create {}: {e}", history_dir.display()))?;
    let base_id = format!("snap_{}_{}", created_at, kind.replace(' ', "_"));
    let (id, zip_path) = unique_snapshot_path(history_dir, &base_id)?;
    write_stored_zip(&zip_path, &zip_entries)?;

    Ok(SaveSnapshotMeta {
        id,
        label: label.to_string(),
        kind: kind.to_string(),
        created_at,
        file_count: zip_entries.len().saturating_sub(1),
        total_bytes,
        checksum_hex,
        path: zip_path.to_string_lossy().to_string(),
    })
}

/// Imports a checksum-verified ZIP snapshot into `saves_dir`, creating a recovery backup first
/// and staging extraction into a temporary directory before swapping into place.
pub fn import_snapshot_with_recovery(
    zip_path: &Path,
    saves_dir: &Path,
    history_dir: &Path,
) -> Result<SaveSnapshotMeta, String> {
    import_snapshot_with_recovery_bounded(
        zip_path,
        saves_dir,
        history_dir,
        ArchiveLimits::default(),
    )
}

pub fn import_snapshot_with_recovery_bounded(
    zip_path: &Path,
    saves_dir: &Path,
    history_dir: &Path,
    limits: ArchiveLimits,
) -> Result<SaveSnapshotMeta, String> {
    if let Ok(meta) = fs::symlink_metadata(saves_dir) {
        if is_link_like(&meta) {
            return Err(format!(
                "refusing to restore into symlinked or reparse-point saves directory {}",
                saves_dir.display()
            ));
        }
    }
    // Finish or roll back a restore that a crash or power loss interrupted
    // before touching the saves again.
    let interrupted = recover_interrupted_restore(saves_dir)?;
    if let Some(previous) = interrupted.orphaned_previous.first() {
        return Err(format!(
            "an earlier restore left the previous saves at {}; review and remove it before importing again",
            previous.display()
        ));
    }

    let entries = read_stored_zip_bounded(zip_path, limits)?;
    let mut entry_map: HashMap<&str, &[u8]> = HashMap::with_capacity(entries.len());
    for (name, data) in &entries {
        entry_map.insert(name.as_str(), data.as_slice());
    }

    let manifest_raw = entry_map
        .get(MANIFEST_ENTRY_NAME)
        .ok_or("archive missing strata-save-manifest.json")?;
    let manifest: ZipManifest =
        serde_json::from_slice(manifest_raw).map_err(|e| format!("invalid manifest: {e}"))?;

    // Validate exact 1-to-1 correspondence between manifest entries and non-manifest archive entries.
    let mut manifest_seen = HashSet::with_capacity(manifest.files.len());
    // Case-insensitive file systems (NTFS, APFS defaults) would silently merge
    // entries that differ only by case.
    let mut folded_seen = HashSet::with_capacity(manifest.files.len());
    let mut validated_files: Vec<(PathBuf, &[u8])> = Vec::with_capacity(manifest.files.len());
    for expected in &manifest.files {
        let rel_path = validate_archive_rel_path(&expected.rel_path)?;
        if !manifest_seen.insert(expected.rel_path.as_str()) {
            return Err(format!(
                "duplicate entry '{}' in manifest",
                expected.rel_path
            ));
        }
        if !folded_seen.insert(expected.rel_path.to_lowercase()) {
            return Err(format!(
                "entry '{}' differs from another entry only by letter case",
                expected.rel_path
            ));
        }
        let Some(&data) = entry_map.get(expected.rel_path.as_str()) else {
            return Err(format!(
                "missing file '{}' listed in manifest",
                expected.rel_path
            ));
        };
        if data.len() as u64 != expected.size || crc32(data) != expected.crc32 {
            return Err(format!("checksum mismatch for '{}'", expected.rel_path));
        }
        validated_files.push((rel_path, data));
    }

    for (name, _) in &entries {
        if name != MANIFEST_ENTRY_NAME && !manifest_seen.contains(name.as_str()) {
            return Err(format!("unlisted extra entry '{name}' in archive"));
        }
    }

    // Create recovery backup before mutating saves_dir.
    let recovery = create_snapshot_bounded(
        saves_dir,
        history_dir,
        "Pre-import recovery",
        "recovery",
        limits,
    )?;

    // Stage all extracted files into a sibling directory so a write failure cannot leave partial saves.
    let parent_dir = saves_dir
        .parent()
        .ok_or_else(|| format!("saves_dir {} has no parent directory", saves_dir.display()))?;
    fs::create_dir_all(parent_dir).map_err(|e| e.to_string())?;

    let (staging_prefix, prev_prefix) = restore_prefixes(saves_dir)?;
    let nonce = format!("{}_{}", std::process::id(), now_nanos());
    let staging_dir = parent_dir.join(format!("{staging_prefix}{nonce}"));
    let prev_dir = parent_dir.join(format!("{prev_prefix}{nonce}"));
    fs::create_dir(&staging_dir)
        .map_err(|e| format!("create staging {}: {e}", staging_dir.display()))?;

    let write_res: Result<(), String> = (|| {
        for (rel_path, data) in &validated_files {
            let dest = staging_dir.join(rel_path);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            // create_new: never write through anything already at the path.
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&dest)
                .map_err(|e| format!("create {}: {e}", dest.display()))?;
            file.write_all(data)
                .and_then(|()| file.sync_all())
                .map_err(|e| format!("write {}: {e}", dest.display()))?;
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_dir_all(&staging_dir);
        return Err(err);
    }

    swap_into_place(&staging_dir, saves_dir, &prev_dir, |from, to| fs::rename(from, to))?;
    Ok(recovery)
}

/// Directory-name prefixes for restore staging and the displaced previous
/// saves. They include the saves directory name so recovery never touches
/// another saves directory sharing the same parent.
fn restore_prefixes(saves_dir: &Path) -> Result<(String, String), String> {
    let name = saves_dir
        .file_name()
        .ok_or_else(|| format!("saves_dir {} has no directory name", saves_dir.display()))?
        .to_string_lossy();
    Ok((
        format!(".strata-restore-staging-{name}-"),
        format!(".strata-restore-prev-{name}-"),
    ))
}

/// Moves `saves_dir` aside to `prev_dir`, activates `staging_dir`, then
/// removes `prev_dir`. On activation failure the previous saves are moved
/// back; if that also fails, the error names where they are.
fn swap_into_place(
    staging_dir: &Path,
    saves_dir: &Path,
    prev_dir: &Path,
    mut rename: impl FnMut(&Path, &Path) -> std::io::Result<()>,
) -> Result<(), String> {
    let had_existing = fs::symlink_metadata(saves_dir).is_ok();
    if had_existing {
        if let Err(e) = rename(saves_dir, prev_dir) {
            let _ = fs::remove_dir_all(staging_dir);
            return Err(format!("stage swap backup failed: {e}"));
        }
    }

    if let Err(e) = rename(staging_dir, saves_dir) {
        let _ = fs::remove_dir_all(staging_dir);
        if had_existing {
            if let Err(restore) = rename(prev_dir, saves_dir) {
                return Err(format!(
                    "stage swap activate failed: {e}; restoring the previous saves also failed ({restore}); \
                     they remain at {}",
                    prev_dir.display()
                ));
            }
        }
        return Err(format!(
            "stage swap activate failed: {e}; previous saves were left in place"
        ));
    }

    if had_existing {
        // The import succeeded; failing to delete the displaced copy is not an
        // import failure, and recovery reports the leftover next time.
        let _ = fs::remove_dir_all(prev_dir);
    }
    Ok(())
}

/// What [`recover_interrupted_restore`] found and did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RestoreRecovery {
    /// The previous saves were moved back because the saves directory was missing.
    pub restored_previous: Option<PathBuf>,
    /// Incomplete staging directories that were deleted.
    pub removed_staging: Vec<PathBuf>,
    /// Displaced previous saves left in place because the saves directory
    /// exists; they need review rather than silent deletion.
    pub orphaned_previous: Vec<PathBuf>,
}

/// Repairs the state left by a restore interrupted between staging and
/// cleanup. Staging directories only contain data from the archive and are
/// removed. If the saves directory is missing, the single displaced previous
/// copy is moved back (more than one is ambiguous and reported as an error).
/// Previous copies next to an existing saves directory are reported, not
/// deleted. Links and non-directories with matching names are never followed.
pub fn recover_interrupted_restore(saves_dir: &Path) -> Result<RestoreRecovery, String> {
    let mut report = RestoreRecovery::default();
    let Some(parent) = saves_dir.parent() else {
        return Ok(report);
    };
    let (staging_prefix, prev_prefix) = restore_prefixes(saves_dir)?;
    let entries = match fs::read_dir(parent) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(report),
        Err(e) => return Err(format!("read_dir {}: {e}", parent.display())),
    };
    let mut previous = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("read_dir entry {}: {e}", parent.display()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_staging = name.starts_with(&staging_prefix);
        let is_prev = name.starts_with(&prev_prefix);
        if !is_staging && !is_prev {
            continue;
        }
        let path = entry.path();
        let meta =
            fs::symlink_metadata(&path).map_err(|e| format!("metadata {}: {e}", path.display()))?;
        if is_link_like(&meta) || !meta.is_dir() {
            return Err(format!(
                "unexpected non-directory restore leftover {}; remove it manually",
                path.display()
            ));
        }
        if is_staging {
            fs::remove_dir_all(&path)
                .map_err(|e| format!("remove stale staging {}: {e}", path.display()))?;
            report.removed_staging.push(path);
        } else {
            previous.push(path);
        }
    }
    previous.sort();

    let saves_exists = match fs::symlink_metadata(saves_dir) {
        Ok(_) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => return Err(format!("metadata {}: {e}", saves_dir.display())),
    };
    if saves_exists {
        report.orphaned_previous = previous;
        return Ok(report);
    }
    match previous.len() {
        0 => {}
        1 => {
            let prev = previous.remove(0);
            fs::rename(&prev, saves_dir).map_err(|e| {
                format!(
                    "restore previous saves {} to {}: {e}",
                    prev.display(),
                    saves_dir.display()
                )
            })?;
            report.restored_previous = Some(prev);
        }
        _ => {
            return Err(format!(
                "saves directory {} is missing and {} interrupted restores left previous copies; \
                 choose one manually: {}",
                saves_dir.display(),
                previous.len(),
                previous
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_read_enforces_actual_bytes() {
        assert_eq!(read_bounded(&b"abc"[..], 3).unwrap(), b"abc");
        assert!(read_bounded(&b"abcd"[..], 3).is_err());
        assert!(read_bounded(&b"a"[..], 0).is_err());
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "strata_snap_test_{tag}_{}_{}",
            std::process::id(),
            now_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn build_manifest_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let manifest = ZipManifest {
            schema: 1,
            label: "test".into(),
            created_at: 1,
            files: entries
                .iter()
                .map(|(rel, data)| ZipManifestEntry {
                    rel_path: (*rel).to_string(),
                    size: data.len() as u64,
                    crc32: crc32(data),
                })
                .collect(),
        };
        serde_json::to_vec_pretty(&manifest).unwrap()
    }

    #[test]
    fn snapshot_export_and_import_roundtrip_verifies_checksums() {
        let base = temp_test_dir("roundtrip");
        let saves = base.join("saves");
        let history = base.join("history");
        fs::create_dir_all(saves.join("nested")).unwrap();
        fs::write(saves.join("slot0.sav"), b"hello strata save").unwrap();
        fs::write(saves.join("nested").join("meta.bin"), b"nested payload").unwrap();

        let meta = create_snapshot(&saves, &history, "Manual Backup", "manual").unwrap();
        assert_eq!(meta.file_count, 2);

        // Mutate save and add an extra file that should be replaced by atomic restore.
        fs::write(saves.join("slot0.sav"), b"corrupted").unwrap();
        fs::write(saves.join("stale.sav"), b"stale").unwrap();
        let recovery =
            import_snapshot_with_recovery(Path::new(&meta.path), &saves, &history).unwrap();
        assert_eq!(recovery.kind, "recovery");
        assert_eq!(
            fs::read(saves.join("slot0.sav")).unwrap(),
            b"hello strata save"
        );
        assert_eq!(
            fs::read(saves.join("nested").join("meta.bin")).unwrap(),
            b"nested payload"
        );
        assert!(!saves.join("stale.sav").exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn import_rejects_extra_unlisted_entry() {
        let base = temp_test_dir("extra");
        let saves = base.join("saves");
        let history = base.join("history");
        fs::create_dir_all(&saves).unwrap();
        fs::write(saves.join("slot0.sav"), b"original").unwrap();

        let zip_path = base.join("extra.zip");
        let manifest = build_manifest_bytes(&[("slot0.sav", b"new")]);
        write_stored_zip(
            &zip_path,
            &[
                ("slot0.sav".into(), b"new".to_vec()),
                ("sneaky.sav".into(), b"unlisted".to_vec()),
                (MANIFEST_ENTRY_NAME.into(), manifest),
            ],
        )
        .unwrap();

        let err = import_snapshot_with_recovery(&zip_path, &saves, &history).unwrap_err();
        assert!(
            err.contains("unlisted extra entry"),
            "unexpected err: {err}"
        );
        assert_eq!(fs::read(saves.join("slot0.sav")).unwrap(), b"original");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn import_rejects_duplicate_archive_and_manifest_entries() {
        let base = temp_test_dir("dup");
        let saves = base.join("saves");
        let history = base.join("history");
        fs::create_dir_all(&saves).unwrap();

        let dup_zip = base.join("dup_zip.zip");
        let manifest = build_manifest_bytes(&[("slot0.sav", b"a")]);
        write_stored_zip(
            &dup_zip,
            &[
                ("slot0.sav".into(), b"a".to_vec()),
                ("slot0.sav".into(), b"b".to_vec()),
                (MANIFEST_ENTRY_NAME.into(), manifest),
            ],
        )
        .unwrap();
        let err = import_snapshot_with_recovery(&dup_zip, &saves, &history).unwrap_err();
        assert!(err.contains("duplicate zip entry"), "unexpected err: {err}");

        let dup_manifest_zip = base.join("dup_manifest.zip");
        let dup_manifest = build_manifest_bytes(&[("slot0.sav", b"a"), ("slot0.sav", b"a")]);
        write_stored_zip(
            &dup_manifest_zip,
            &[
                ("slot0.sav".into(), b"a".to_vec()),
                (MANIFEST_ENTRY_NAME.into(), dup_manifest),
            ],
        )
        .unwrap();
        let err = import_snapshot_with_recovery(&dup_manifest_zip, &saves, &history).unwrap_err();
        assert!(err.contains("duplicate entry"), "unexpected err: {err}");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn import_rejects_unsafe_and_rooted_paths() {
        for bad in [
            "../escape.sav",
            "sub/../../escape.sav",
            "/etc/passwd",
            "C:/Windows/evil.sav",
            "dir\\file.sav",
            "./slot0.sav",
            "dir/",
            "",
        ] {
            assert!(
                validate_archive_rel_path(bad).is_err(),
                "expected path '{bad}' to be rejected"
            );
        }

        let base = temp_test_dir("unsafe_path");
        let saves = base.join("saves");
        let history = base.join("history");
        fs::create_dir_all(&saves).unwrap();
        fs::write(saves.join("keep.sav"), b"keep").unwrap();

        let zip_path = base.join("rooted.zip");
        let manifest = build_manifest_bytes(&[("/evil.sav", b"bad")]);
        write_stored_zip(
            &zip_path,
            &[
                ("/evil.sav".into(), b"bad".to_vec()),
                (MANIFEST_ENTRY_NAME.into(), manifest),
            ],
        )
        .unwrap();
        let err = import_snapshot_with_recovery(&zip_path, &saves, &history).unwrap_err();
        assert!(err.contains("malformed slashes"), "unexpected err: {err}");
        assert_eq!(fs::read(saves.join("keep.sav")).unwrap(), b"keep");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn import_rejects_oversized_archive_and_expanded_limits() {
        let base = temp_test_dir("oversized");
        let saves = base.join("saves");
        let history = base.join("history");
        fs::create_dir_all(&saves).unwrap();

        let zip_path = base.join("big.zip");
        let payload = vec![0x41u8; 512];
        let manifest = build_manifest_bytes(&[("slot0.sav", &payload)]);
        write_stored_zip(
            &zip_path,
            &[
                ("slot0.sav".into(), payload),
                (MANIFEST_ENTRY_NAME.into(), manifest),
            ],
        )
        .unwrap();

        let tiny_archive_limit = ArchiveLimits {
            max_archive_bytes: 128,
            max_expanded_bytes: 4096,
            max_entries: 16,
        };
        let err =
            import_snapshot_with_recovery_bounded(&zip_path, &saves, &history, tiny_archive_limit)
                .unwrap_err();
        assert!(err.contains("archive size"), "unexpected err: {err}");

        let tiny_expanded_limit = ArchiveLimits {
            max_archive_bytes: 4096,
            max_expanded_bytes: 128,
            max_entries: 16,
        };
        let err =
            import_snapshot_with_recovery_bounded(&zip_path, &saves, &history, tiny_expanded_limit)
                .unwrap_err();
        assert!(err.contains("expanded size"), "unexpected err: {err}");

        let _ = fs::remove_dir_all(&base);
    }

    fn snapshot_zip(base: &Path, name: &str, files: &[(&str, &[u8])]) -> PathBuf {
        let zip_path = base.join(name);
        let mut entries: Vec<(String, Vec<u8>)> = files
            .iter()
            .map(|(n, d)| ((*n).to_string(), d.to_vec()))
            .collect();
        entries.push((MANIFEST_ENTRY_NAME.into(), build_manifest_bytes(files)));
        write_stored_zip(&zip_path, &entries).unwrap();
        zip_path
    }

    #[test]
    fn archive_paths_reject_windows_reserved_and_lossy_names() {
        for bad in [
            "CON",
            "aux.sav",
            "dir/nul.txt",
            "Com1.bin",
            "lpt9",
            "slot.",
            "slot ",
            "a?b",
            "a*b",
            "a|b",
            "tab\there",
            "bell\u{7}",
        ] {
            assert!(
                validate_archive_rel_path(bad).is_err(),
                "expected path {bad:?} to be rejected"
            );
        }
        for good in ["console.sav", "nul_backup/slot0.sav", "COM10", "a.b.c"] {
            assert!(validate_archive_rel_path(good).is_ok(), "rejected {good}");
        }
    }

    #[test]
    fn import_rejects_entries_differing_only_by_case() {
        let base = temp_test_dir("casefold");
        let saves = base.join("saves");
        let history = base.join("history");
        fs::create_dir_all(&saves).unwrap();
        fs::write(saves.join("keep.sav"), b"keep").unwrap();
        let zip = snapshot_zip(&base, "case.zip", &[("Slot0.sav", b"a"), ("slot0.sav", b"b")]);
        let err = import_snapshot_with_recovery(&zip, &saves, &history).unwrap_err();
        assert!(err.contains("letter case"), "unexpected err: {err}");
        assert_eq!(fs::read(saves.join("keep.sav")).unwrap(), b"keep");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn snapshots_taken_together_do_not_overwrite_each_other() {
        let base = temp_test_dir("unique");
        let saves = base.join("saves");
        let history = base.join("history");
        fs::create_dir_all(&saves).unwrap();
        fs::write(saves.join("slot0.sav"), b"first").unwrap();
        let first = create_snapshot(&saves, &history, "a", "manual").unwrap();
        fs::write(saves.join("slot0.sav"), b"second").unwrap();
        let second = create_snapshot(&saves, &history, "b", "manual").unwrap();
        assert_ne!(first.path, second.path);
        let a = read_stored_zip_bounded(Path::new(&first.path), ArchiveLimits::default()).unwrap();
        let b = read_stored_zip_bounded(Path::new(&second.path), ArchiveLimits::default()).unwrap();
        assert_eq!(a[0].1, b"first");
        assert_eq!(b[0].1, b"second");
        // No temporary files are left beside completed snapshots.
        let leftovers: Vec<_> = fs::read_dir(&history)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn recovery_restores_previous_saves_after_interrupted_swap() {
        let base = temp_test_dir("interrupted");
        let saves = base.join("saves");
        let history = base.join("history");
        // Simulate a crash after the saves were moved aside and while staging
        // was only partially written.
        let prev = base.join(".strata-restore-prev-saves-1_2");
        let staging = base.join(".strata-restore-staging-saves-1_2");
        fs::create_dir_all(&prev).unwrap();
        fs::write(prev.join("slot0.sav"), b"original").unwrap();
        fs::create_dir_all(&staging).unwrap();
        fs::write(staging.join("slot0.sav"), b"parti").unwrap();
        // A restore for a different saves directory must be left alone.
        let other = base.join(".strata-restore-staging-other-1_2");
        fs::create_dir_all(&other).unwrap();

        let report = recover_interrupted_restore(&saves).unwrap();
        assert_eq!(report.restored_previous.as_deref(), Some(prev.as_path()));
        assert_eq!(report.removed_staging, vec![staging.clone()]);
        assert!(report.orphaned_previous.is_empty());
        assert_eq!(fs::read(saves.join("slot0.sav")).unwrap(), b"original");
        assert!(!staging.exists() && !prev.exists() && other.exists());

        // A later import works and its recovery snapshot holds the restored saves.
        let zip = snapshot_zip(&base, "new.zip", &[("slot0.sav", b"imported")]);
        let recovery = import_snapshot_with_recovery(&zip, &saves, &history).unwrap();
        assert_eq!(fs::read(saves.join("slot0.sav")).unwrap(), b"imported");
        let backup =
            read_stored_zip_bounded(Path::new(&recovery.path), ArchiveLimits::default()).unwrap();
        assert_eq!(backup[0].1, b"original");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn recovery_reports_ambiguous_and_orphaned_previous_saves() {
        let base = temp_test_dir("orphan");
        let saves = base.join("saves");
        let history = base.join("history");
        let prev_a = base.join(".strata-restore-prev-saves-1_1");
        let prev_b = base.join(".strata-restore-prev-saves-1_2");
        fs::create_dir_all(&prev_a).unwrap();
        fs::create_dir_all(&prev_b).unwrap();
        let err = recover_interrupted_restore(&saves).unwrap_err();
        assert!(err.contains("choose one manually"), "unexpected err: {err}");
        assert!(prev_a.exists() && prev_b.exists() && !saves.exists());

        fs::remove_dir_all(&prev_b).unwrap();
        fs::create_dir_all(&saves).unwrap();
        fs::write(saves.join("slot0.sav"), b"current").unwrap();
        let report = recover_interrupted_restore(&saves).unwrap();
        assert_eq!(report.orphaned_previous, vec![prev_a.clone()]);
        let zip = snapshot_zip(&base, "new.zip", &[("slot0.sav", b"imported")]);
        let err = import_snapshot_with_recovery(&zip, &saves, &history).unwrap_err();
        assert!(err.contains("earlier restore"), "unexpected err: {err}");
        assert_eq!(fs::read(saves.join("slot0.sav")).unwrap(), b"current");
        assert!(prev_a.exists());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn failed_activation_rolls_back_or_names_the_previous_copy() {
        let base = temp_test_dir("swap");
        let saves = base.join("saves");
        let staging = base.join("staging");
        let prev = base.join("prev");
        let setup = || {
            fs::create_dir_all(&saves).unwrap();
            fs::write(saves.join("slot0.sav"), b"original").unwrap();
            fs::create_dir_all(&staging).unwrap();
            fs::write(staging.join("slot0.sav"), b"new").unwrap();
        };

        setup();
        let mut calls = 0;
        let err = swap_into_place(&staging, &saves, &prev, |from, to| {
            calls += 1;
            if calls == 2 {
                Err(std::io::Error::other("injected activation failure"))
            } else {
                fs::rename(from, to)
            }
        })
        .unwrap_err();
        assert!(err.contains("previous saves were left in place"), "{err}");
        assert_eq!(fs::read(saves.join("slot0.sav")).unwrap(), b"original");
        assert!(!staging.exists() && !prev.exists());

        fs::remove_dir_all(&saves).unwrap();
        setup();
        let mut calls = 0;
        let err = swap_into_place(&staging, &saves, &prev, |from, to| {
            calls += 1;
            if calls >= 2 {
                Err(std::io::Error::other("injected failure"))
            } else {
                fs::rename(from, to)
            }
        })
        .unwrap_err();
        assert!(err.contains(&prev.display().to_string()), "{err}");
        assert_eq!(fs::read(prev.join("slot0.sav")).unwrap(), b"original");
        // This test used an unprefixed name, so recovery must not claim it.
        let report = recover_interrupted_restore(&saves).unwrap();
        assert!(report.restored_previous.is_none(), "prev is not a restore leftover name");
        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    fn make_dir_link(target: &Path, link: &Path) -> bool {
        std::os::unix::fs::symlink(target, link).is_ok()
    }

    #[cfg(windows)]
    fn make_dir_link(target: &Path, link: &Path) -> bool {
        // Junctions need no privilege, unlike directory symlinks.
        std::process::Command::new("cmd")
            .arg("/C")
            .arg("mklink")
            .arg("/J")
            .arg(link)
            .arg(target)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    #[test]
    fn snapshot_and_restore_refuse_linked_directories() {
        let base = temp_test_dir("links");
        let outside = base.join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), b"outside").unwrap();
        let saves = base.join("saves");
        let history = base.join("history");
        fs::create_dir_all(&saves).unwrap();
        fs::write(saves.join("slot0.sav"), b"save").unwrap();
        if !make_dir_link(&outside, &saves.join("linked")) {
            eprintln!("skipping: cannot create a directory link here");
            let _ = fs::remove_dir_all(&base);
            return;
        }
        let err = create_snapshot(&saves, &history, "x", "manual").unwrap_err();
        assert!(err.contains("symlink or reparse point"), "unexpected err: {err}");

        let linked_saves = base.join("linked_saves");
        assert!(make_dir_link(&outside, &linked_saves));
        let zip = snapshot_zip(&base, "new.zip", &[("secret.txt", b"overwritten")]);
        let err = import_snapshot_with_recovery(&zip, &linked_saves, &history).unwrap_err();
        assert!(err.contains("reparse-point saves directory"), "unexpected err: {err}");
        assert_eq!(fs::read(outside.join("secret.txt")).unwrap(), b"outside");
        // Remove links before the tree so cleanup never follows them.
        let _ = fs::remove_dir(saves.join("linked"));
        let _ = fs::remove_dir(&linked_saves);
        #[cfg(unix)]
        {
            let _ = fs::remove_file(saves.join("linked"));
            let _ = fs::remove_file(&linked_saves);
        }
        let _ = fs::remove_dir_all(&base);
    }
}
