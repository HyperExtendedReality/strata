//! `XGameSave` and `XPersistentLocalStorage` on files (`XGameSave.h`,
//! `XPersistentLocalStorage.h`).
//!
//! Saves live under `STRATA_SAVE_DIR` (default
//! `%LOCALAPPDATA%\Strata\Saves`) as `<configuration id>\<xuid>\<container>\<blob>`
//! (names percent-encoded). Legacy flat blobs remain readable. Each submit
//! builds an inactive snapshot and publishes it with one pointer rename. The
//! title's package folder is never written. Each configuration has a 256 MiB
//! quota.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use crate::gdk_services::{E_INVALIDARG, S_OK};

pub const E_GS_INVALID_CONTAINER_NAME: i32 = 0x8083_0001_u32 as i32;
pub const E_GS_QUOTA_EXCEEDED: i32 = 0x8083_0006_u32 as i32;
pub const E_GS_PROVIDED_BUFFER_TOO_SMALL: i32 = 0x8083_0007_u32 as i32;
pub const E_GS_BLOB_NOT_FOUND: i32 = 0x8083_0008_u32 as i32;
pub const E_GS_CONTAINER_NOT_FOUND: i32 = 0x8083_000F_u32 as i32;

pub const QUOTA_BYTES: i64 = 256 << 20;
const MAX_NAME: usize = 256;

/// Excludes local settings blobs (`SettingsProfileSettings~*`) from zip save
/// sharing so shared saves never overwrite another user's display/input prefs.
pub fn is_excluded_from_share(blob_name: &str) -> bool {
    blob_name.starts_with("SettingsProfileSettings~")
}

/// Validates that every blob listed in a save version's manifest exists as a
/// regular file inside `version_dir`. Returns `Ok(false)` if any blob is
/// missing or is not a file, allowing the loader to fall back to the last
/// complete save version instead of loading a partial/corrupt snapshot.
pub fn validate_save_version_blobs(
    version_dir: &Path,
    expected_blobs: &[&str],
) -> io::Result<bool> {
    for blob in expected_blobs {
        match fs::metadata(version_dir.join(blob)) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => return Ok(false),
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(err) => return Err(err),
        }
    }
    Ok(true)
}

/// Selects the newest complete save version directory from `versions_newest_first`
/// where every blob in `expected_blobs` exists on disk.
pub fn select_latest_complete_save_version(
    versions_newest_first: &[PathBuf],
    expected_blobs: &[&str],
) -> io::Result<Option<PathBuf>> {
    for dir in versions_newest_first {
        if validate_save_version_blobs(dir, expected_blobs)? {
            return Ok(Some(dir.clone()));
        }
    }
    Ok(None)
}

/// Summary returned by [`import_ps5_save_dir`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ps5SaveImportResult {
    pub imported_files: usize,
    pub imported_bytes: u64,
    pub skipped_files: usize,
}

/// Imports decrypted PS5 save blobs from `ps5_dir` into a Strata `XGameSave`
/// container directory `dst_container_dir`, skipping PS5 `sce_sys` metadata
/// and local settings blobs (`SettingsProfileSettings~*`).
pub fn import_ps5_save_dir(
    ps5_dir: &Path,
    dst_container_dir: &Path,
) -> io::Result<Ps5SaveImportResult> {
    plain_directory(ps5_dir)?;
    fs::create_dir_all(dst_container_dir)?;
    plain_directory(dst_container_dir)?;
    let mut imported_files = 0usize;
    let mut imported_bytes = 0u64;
    let mut skipped_files = 0usize;
    for entry in fs::read_dir(ps5_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if is_reparse_point(&meta)
            || meta.is_dir()
            || name_str.eq_ignore_ascii_case("sce_sys")
            || name_str.ends_with(".bin.bak")
            || is_excluded_from_share(&name_str)
        {
            skipped_files += 1;
            continue;
        }
        if meta.is_file() {
            let bytes = fs::read(&path)?;
            let tmp = dst_container_dir.join(format!("{name_str}.ps5import.tmp"));
            let dst = dst_container_dir.join(&name);
            fs::write(&tmp, &bytes)?;
            fs::rename(&tmp, &dst)?;
            imported_files += 1;
            imported_bytes += bytes.len() as u64;
        }
    }
    Ok(Ps5SaveImportResult {
        imported_files,
        imported_bytes,
        skipped_files,
    })
}

/// Manages alternating double-buffered save snapshots (`~save.0` / `~save.1`)
/// with an atomic pointer flip (`active.slot`) and rolling backup retention.
#[derive(Debug, Clone)]
pub struct DoubleBufferedSaveSlot {
    pub root: PathBuf,
}

impl DoubleBufferedSaveSlot {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn active_slot(&self) -> u8 {
        fs::read_to_string(self.root.join("active.slot"))
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .map_or(0, |v| v & 1)
    }

    pub fn inactive_dir(&self) -> PathBuf {
        let next = self.active_slot() ^ 1;
        self.root.join(format!("~save.{next}"))
    }

    pub fn flip_active(&self) -> io::Result<u8> {
        let next = self.active_slot() ^ 1;
        let tmp = self.root.join("active.slot.tmp");
        fs::write(&tmp, format!("{next}\n"))?;
        fs::rename(&tmp, self.root.join("active.slot"))?;
        Ok(next)
    }

    /// Writes `blob_name` into the inactive `~save.0`/`~save.1` slot and
    /// atomically flips `active.slot` so interrupted writes never corrupt the live save.
    pub fn commit_double_buffered(&self, blob_name: &str, data: &[u8]) -> io::Result<u8> {
        let dir = self.inactive_dir();
        fs::create_dir_all(&dir)?;
        let tmp = dir.join(format!("{blob_name}.tmp"));
        let dst = dir.join(blob_name);
        fs::write(&tmp, data)?;
        fs::rename(&tmp, &dst)?;
        self.flip_active()
    }

    /// Prunes oldest backup entries in `backup_dir`, keeping at most `max_keep` (default 10).
    pub fn rotate_backups(backup_dir: &Path, max_keep: usize) -> io::Result<usize> {
        let Ok(rd) = fs::read_dir(backup_dir) else {
            return Ok(0);
        };
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        entries.sort();
        let mut removed = 0usize;
        while entries.len() > max_keep {
            let oldest = entries.remove(0);
            if oldest.is_dir() {
                let _ = fs::remove_dir_all(&oldest);
            } else {
                let _ = fs::remove_file(&oldest);
            }
            removed += 1;
        }
        Ok(removed)
    }
}

/// One entry in an Xbox Windows Game Services (WGS) v14 `containers.index` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgsV14Entry {
    pub name: String,
    pub guid: [u8; 16],
    pub size: u64,
}

/// Parsed Xbox WGS v14 container index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgsV14Container {
    pub version: u32,
    pub entries: Vec<WgsV14Entry>,
}

/// Reads the local entries from a Connected Storage version 14 index.
pub fn parse_wgs_v14_index(bytes: &[u8]) -> io::Result<WgsV14Container> {
    let entries = crate::wgs::parse_index(bytes)?
        .into_iter()
        .map(|row| WgsV14Entry {
            name: row.name,
            guid: row.folder,
            size: row.declared_size,
        })
        .collect();
    Ok(WgsV14Container {
        version: 14,
        entries,
    })
}

fn is_backup_metadata(name: &std::ffi::OsStr) -> bool {
    name == "backups" || name == "import-pending" || name == "%00lock"
}

pub(crate) fn plain_directory(path: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.is_dir() && !is_reparse_point(&metadata) {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected an ordinary directory",
        ))
    }
}

pub(crate) fn is_reparse_point(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    metadata.is_symlink()
}

fn copy_dir_filtered(src: &Path, dst: &Path) -> io::Result<usize> {
    plain_directory(src)?;
    let mut copied = 0usize;
    fs::create_dir_all(dst)?;
    plain_directory(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        if is_backup_metadata(&name) {
            continue;
        }
        let from = entry.path();
        let to = dst.join(&name);
        let metadata = fs::symlink_metadata(&from)?;
        if is_reparse_point(&metadata) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "linked save entry",
            ));
        }
        if metadata.is_dir() {
            copied += copy_dir_filtered(&from, &to)?;
        } else if metadata.is_file() {
            static NEXT_STAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let (staging, mut output) = loop {
                let id = NEXT_STAGE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let path = to.with_file_name(format!("%00restore-{}-{id}", std::process::id()));
                match File::create_new(&path) {
                    Ok(file) => break (path, file),
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(error) => return Err(error),
                }
            };
            let result = File::open(&from)
                .and_then(|mut input| io::copy(&mut input, &mut output))
                .and_then(|bytes| {
                    if bytes != metadata.len() {
                        return Err(io::Error::other("save size changed during copy"));
                    }
                    output.sync_all()
                });
            drop(output);
            if let Err(error) = result.and_then(|()| fs::rename(&staging, &to)) {
                let _ = fs::remove_file(&staging);
                return Err(error);
            }
            copied += 1;
        }
    }
    Ok(copied)
}

/// Creates a pre-launch rolling backup of `provider_root` under `provider_root/backups/`
/// and rotates old backups keeping at most `max_keep` (default 10).
pub fn pre_launch_backup(provider_root: &Path, max_keep: usize) -> io::Result<Option<PathBuf>> {
    if !provider_root.exists() {
        return Ok(None);
    }
    plain_directory(provider_root)?;
    let _lock = lock_provider(provider_root, true)?;
    let backup_dir = provider_root.join("backups");
    fs::create_dir_all(&backup_dir)?;
    plain_directory(&backup_dir)?;
    let mut stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let (dest, pending) = loop {
        let dest = backup_dir.join(format!("backup-{stamp}"));
        let pending = backup_dir.join(format!(".pending-{stamp}"));
        if !dest.try_exists()? {
            match fs::create_dir(&pending) {
                Ok(()) => break (dest, pending),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
        stamp = stamp
            .checked_add(1)
            .ok_or_else(|| io::Error::other("backup timestamp overflow"))?;
    };
    let copied = match copy_dir_filtered(provider_root, &pending) {
        Ok(copied) => copied,
        Err(error) => {
            let _ = fs::remove_dir_all(&pending);
            return Err(error);
        }
    };
    if copied == 0 {
        let _ = fs::remove_dir_all(&pending);
        return Ok(None);
    }
    if let Err(error) = fs::rename(&pending, &dest) {
        let _ = fs::remove_dir_all(&pending);
        return Err(error);
    }
    let mut backups = provider_backups(&backup_dir)?;
    backups.sort_unstable();
    let excess = backups.len().saturating_sub(max_keep.max(1));
    for (_, backup) in backups.into_iter().take(excess) {
        fs::remove_dir_all(backup)?;
    }
    Ok(Some(dest))
}

/// Restores a named backup (or the latest backup when `backup_name` is `None`)
/// from `provider_root/backups/` back into `provider_root`.
fn backup_timestamp(name: &str) -> Option<u128> {
    let timestamp = name.strip_prefix("backup-")?;
    timestamp
        .bytes()
        .all(|b| b.is_ascii_digit())
        .then_some(())?;
    timestamp.parse().ok()
}

fn provider_backups(folder: &Path) -> io::Result<Vec<(u128, PathBuf)>> {
    Ok(fs::read_dir(folder)?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let stamp = backup_timestamp(entry.file_name().to_str()?)?;
            let path = entry.path();
            plain_directory(&path).ok()?;
            Some((stamp, path))
        })
        .collect())
}

fn select_backup(provider_root: &Path, backup_name: Option<&str>) -> io::Result<PathBuf> {
    let backup_dir = provider_root.join("backups");
    plain_directory(&backup_dir)?;
    let chosen = if let Some(name) = backup_name {
        if backup_timestamp(name).is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid backup name",
            ));
        }
        backup_dir.join(name)
    } else {
        provider_backups(&backup_dir)?
            .into_iter()
            .max()
            .map(|(_, path)| path)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "no save backups available to restore",
                )
            })?
    };
    plain_directory(&chosen)?;
    Ok(chosen)
}

/// Lists the regular files and byte sizes in the selected backup.
pub fn preview_restore(
    provider_root: &Path,
    backup_name: Option<&str>,
) -> io::Result<(PathBuf, Vec<(PathBuf, u64)>)> {
    fn collect(root: &Path, dir: &Path, files: &mut Vec<(PathBuf, u64)>) -> io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if is_backup_metadata(&entry.file_name()) {
                continue;
            }
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path)?;
            if is_reparse_point(&metadata) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "linked save entry",
                ));
            }
            if metadata.is_dir() {
                collect(root, &path, files)?;
            } else if metadata.is_file() {
                files.push((path.strip_prefix(root).unwrap().to_owned(), metadata.len()));
            }
        }
        Ok(())
    }
    let chosen = select_backup(provider_root, backup_name)?;
    let mut files = Vec::new();
    collect(&chosen, &chosen, &mut files)?;
    files.sort_unstable();
    Ok((chosen, files))
}

pub fn restore_backup(provider_root: &Path, backup_name: Option<&str>) -> io::Result<PathBuf> {
    plain_directory(provider_root)?;
    let _lock = lock_provider(provider_root, true)?;
    let (chosen, _) = preview_restore(provider_root, backup_name)?;
    copy_dir_filtered(&chosen, provider_root)?;
    Ok(chosen)
}

/// Exports shareable blobs from `container` into an uncompressed ZIP archive at `dest_zip`,
/// excluding local settings blobs matched by [`is_excluded_from_share`].
pub fn export_share_zip(
    provider_root: &Path,
    container: &str,
    dest_zip: &Path,
) -> io::Result<usize> {
    let _lock = lock_provider(provider_root, false)?;
    let container_path = container_path(provider_root, container)?;
    plain_directory(&container_path)?;
    let container_dir = active_snapshot(&container_path)?;
    plain_directory(&container_dir)?;
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    for entry in fs::read_dir(&container_dir)? {
        let entry = entry?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path)?;
        if !metadata.is_file() || is_reparse_point(&metadata) {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name == DISPLAY_FILE || is_excluded_from_share(&decode_name(&name)) {
            continue;
        }
        files.push((name, fs::read(&path)?));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in &files {
        let offset = out.len() as u32;
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let name_bytes = name.as_bytes();
        // Local file header (STORED, method 0)
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }
    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    let count = files.len() as u16;
    out.extend_from_slice(&central);
    // End of central directory
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    write_synced(dest_zip, &out)?;
    Ok(files.len())
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Stages a save archive into `provider_root/import-pending/` for deferred import on next launch.
pub fn stage_import_pending(provider_root: &Path, archive: &Path) -> io::Result<PathBuf> {
    let dir = provider_root.join("import-pending");
    fs::create_dir_all(&dir)?;
    let name = archive.file_name().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "archive path has no file name")
    })?;
    let dest = dir.join(name);
    fs::copy(archive, &dest)?;
    Ok(dest)
}

/// Applies and removes all staged archives from `provider_root/import-pending/`.
pub fn apply_import_pending(provider_root: &Path) -> io::Result<usize> {
    let dir = provider_root.join("import-pending");
    if !dir.is_dir() {
        return Ok(0);
    }
    let mut applied = 0usize;
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("default");
        let file = fs::File::open(&path)?;
        import_container(provider_root, stem, io::BufReader::new(file), true)?;
        let _ = fs::remove_file(&path);
        applied += 1;
    }
    Ok(applied)
}

static ACTIVE_SAVE_COMMITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Waits up to `timeout` (default 5s on title exit) for any in-flight save
/// commits to drain cleanly before terminating the process.
pub fn settle_for_exit(timeout: std::time::Duration) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    while ACTIVE_SAVE_COMMITS.load(std::sync::atomic::Ordering::Acquire) > 0 {
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    true
}

#[cfg(test)]
thread_local! {
    static TEST_SAVE_DIR: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

fn base_dir() -> PathBuf {
    #[cfg(test)]
    if let Some(d) = TEST_SAVE_DIR.with(|slot| slot.borrow().clone()) {
        return d;
    }
    if let Some(d) = crate::envx::var_os("STRATA_SAVE_DIR") {
        return PathBuf::from(d);
    }
    if let Some(root) = crate::title::data_path() {
        return root.join("saves");
    }
    let local = crate::envx::var_os("LOCALAPPDATA").map_or_else(std::env::temp_dir, PathBuf::from);
    local.join("Strata").join("Saves")
}

/// A file-name-safe encoding of a GDK name (`%XX` for anything not
/// alphanumeric, `-`, `_` or `.`; never `.` / `..`).
pub fn encode_name(name: &str) -> String {
    let mut s = String::new();
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_') || (b == b'.' && !s.is_empty()) {
            s.push(b as char);
        } else {
            s.push_str(&format!("%{b:02X}"));
        }
    }
    s
}

pub fn decode_name(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 3 <= b.len()
            && let Ok(hex) = std::str::from_utf8(&b[i + 1..i + 3])
            && let Ok(v) = u8::from_str_radix(hex, 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn valid_name(n: &str) -> bool {
    !n.is_empty() && n.len() <= MAX_NAME && !n.contains('\0')
}

unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p) }.to_str().ok()
}

/// `XGameSaveProviderHandle`.
pub struct Provider {
    pub root: PathBuf,
}

/// `XGameSaveContainerHandle`.
pub struct Container {
    root: PathBuf,
    name: String,
}

/// `XGameSaveUpdateHandle`.
pub struct Update {
    dir: PathBuf,
    root: PathBuf,
    display: Option<String>,
    writes: BTreeMap<String, Vec<u8>>,
    deletes: Vec<String>,
}

impl Provider {
    pub fn open(config: &str, xuid: u64) -> std::io::Result<Self> {
        let root = base_dir()
            .join(encode_name(config))
            .join(format!("{xuid:016x}"));
        std::fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    pub fn used_bytes(&self) -> u64 {
        let Ok(_lock) = lock_provider(&self.root, false) else {
            return QUOTA_BYTES as u64;
        };
        used_save_bytes(&self.root).unwrap_or(QUOTA_BYTES as u64)
    }

    pub fn containers(&self, prefix: &str) -> Vec<ContainerInfo> {
        let Ok(_lock) = lock_provider(&self.root, false) else {
            return Vec::new();
        };
        let Ok(rd) = fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let mut v: Vec<ContainerInfo> = rd
            .flatten()
            .filter(|e| {
                let name = e.file_name();
                name != BACKUPS
                    && name != "backups"
                    && name != "import-pending"
                    && e.path().is_dir()
            })
            .filter_map(|e| {
                let name = decode_name(&e.file_name().to_string_lossy());
                let dir = active_snapshot(&e.path()).ok()?;
                name.starts_with(prefix).then(|| container_info(&dir, name))
            })
            .collect();
        v.sort_by(|a, b| a.name.cmp(&b.name));
        v
    }
}

fn dir_size(p: &Path) -> u64 {
    std::fs::read_dir(p).map_or(0, |rd| {
        rd.flatten()
            .map(|e| match e.metadata() {
                Ok(m) if m.is_dir() => dir_size(&e.path()),
                Ok(m) => m.len(),
                Err(_) => 0,
            })
            .sum()
    })
}

pub struct ContainerInfo {
    pub name: String,
    pub display: String,
    pub blobs: Vec<(String, u64)>,
    pub total: u64,
    pub modified: i64,
}

const DISPLAY_FILE: &str = "%00display";

fn container_info(dir: &Path, name: String) -> ContainerInfo {
    let blobs = blob_list(dir, "");
    let total = blobs.iter().map(|b| b.1).sum();
    let modified = std::fs::metadata(dir)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs() as i64);
    let display = std::fs::read_to_string(dir.join(DISPLAY_FILE)).unwrap_or_else(|_| name.clone());
    ContainerInfo {
        name,
        display,
        blobs,
        total,
        modified,
    }
}

fn blob_list(dir: &Path, prefix: &str) -> Vec<(String, u64)> {
    scan_blobs(dir, prefix).unwrap_or_default()
}

fn scan_blobs(dir: &Path, prefix: &str) -> io::Result<Vec<(String, u64)>> {
    let snapshot = dir
        .file_name()
        .is_some_and(|name| SNAPSHOTS.iter().any(|slot| name == *slot));
    let mut v = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name == DISPLAY_FILE
            || name == MANIFEST_FILE
            || (!snapshot && name.ends_with(".tmp"))
            || !entry.file_type()?.is_file()
        {
            continue;
        }
        let name = decode_name(&name);
        if name.starts_with(prefix) {
            v.push((name, entry.metadata()?.len()));
        }
    }
    v.sort();
    Ok(v)
}

// These percent-encoded names cannot be produced by a valid GDK name.
const ACTIVE: &str = "%00active";
const BACKUPS: &str = "%00backups";
const BACKUP_LIMIT: usize = 10;
const MANIFEST_FILE: &str = "%00manifest";
const NEXT: &str = "%00next";
const SNAPSHOTS: [&str; 2] = ["%00save0", "%00save1"];

/// Checks whether a snapshot directory's `%00manifest` (if present) has every
/// referenced blob present on disk as a regular file.
fn snapshot_manifest_complete(snapshot_dir: &Path) -> io::Result<bool> {
    let manifest_path = snapshot_dir.join(MANIFEST_FILE);
    let raw = match fs::read_to_string(&manifest_path) {
        Ok(s) => s,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(true),
        Err(err) => return Err(err),
    };
    let expected: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    validate_save_version_blobs(snapshot_dir, &expected)
}

fn lock_provider(root: &Path, exclusive: bool) -> io::Result<File> {
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join("%00lock"))?;
    if exclusive {
        lock.lock()?;
    } else {
        lock.lock_shared()?;
    }
    Ok(lock)
}

fn snapshot_index(dir: &Path) -> io::Result<Option<usize>> {
    match fs::read(dir.join(ACTIVE)) {
        Ok(pointer) if pointer == b"0" => Ok(Some(0)),
        Ok(pointer) if pointer == b"1" => Ok(Some(1)),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid save pointer",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn active_snapshot(dir: &Path) -> io::Result<PathBuf> {
    Ok(match snapshot_index(dir)? {
        Some(index) => {
            let primary = dir.join(SNAPSHOTS[index]);
            if snapshot_manifest_complete(&primary)? {
                primary
            } else {
                let fallback = dir.join(SNAPSHOTS[1 - index]);
                if fallback.is_dir() && snapshot_manifest_complete(&fallback)? {
                    eprintln!(
                        "[WARN][strata-hle][xgamesave] active snapshot {} is missing a manifest blob; retaining previous complete version {}",
                        primary.display(),
                        fallback.display()
                    );
                    fallback
                } else {
                    primary
                }
            }
        }
        None => dir.to_path_buf(),
    })
}

fn used_save_bytes(root: &Path) -> io::Result<u64> {
    let mut total = 0u64;
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_name() == BACKUPS || !entry.file_type()?.is_dir() {
            continue;
        }
        let dir = active_snapshot(&entry.path())?;
        total = total.saturating_add(display_bytes(&dir)?);
        for (_, len) in scan_blobs(&dir, "")? {
            total = total.saturating_add(len);
        }
    }
    Ok(total)
}

fn display_bytes(dir: &Path) -> io::Result<u64> {
    match fs::metadata(dir.join(DISPLAY_FILE)) {
        Ok(file) => Ok(file.len()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(error),
    }
}

fn copy_synced(source: &Path, destination: &Path, committed: bool) -> io::Result<()> {
    if committed && fs::hard_link(source, destination).is_ok() {
        return Ok(());
    }
    let mut output = File::create_new(destination)?;
    io::copy(&mut File::open(source)?, &mut output)?;
    output.sync_all()
}

fn write_synced(path: &Path, data: &[u8]) -> io::Result<()> {
    let mut file = File::create_new(path)?;
    file.write_all(data)?;
    file.sync_all()
}

const E_SAVE_IO: i32 = 0x8007_0005_u32 as i32;

/// Returns `true` if `err` indicates the destination filesystem is out of disk
/// space (Windows `ERROR_DISK_FULL` = 112 / `ERROR_HANDLE_DISK_FULL` = 39,
/// Unix `ENOSPC` = 28, or `io::ErrorKind::StorageFull`).
pub fn is_disk_full_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::StorageFull {
        return true;
    }
    #[cfg(windows)]
    if matches!(err.raw_os_error(), Some(112 | 39)) {
        return true;
    }
    #[cfg(unix)]
    if matches!(err.raw_os_error(), Some(28)) {
        return true;
    }
    false
}

/// Formats a structured log line for an `XGameSave` submission.
pub fn format_save_submission_log(
    container: &str,
    write_count: usize,
    write_bytes: u64,
    delete_count: usize,
    status: &str,
) -> String {
    format!(
        "[strata-hle][xgamesave] submit container={container} writes={write_count} bytes={write_bytes} deletes={delete_count} status={status}"
    )
}

impl Update {
    pub fn commit(&self) -> i32 {
        struct ActiveCommitGuard;
        impl Drop for ActiveCommitGuard {
            fn drop(&mut self) {
                ACTIVE_SAVE_COMMITS.fetch_sub(1, std::sync::atomic::Ordering::Release);
            }
        }
        ACTIVE_SAVE_COMMITS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let _guard = ActiveCommitGuard;

        let container = self
            .dir
            .file_name()
            .map(|n| decode_name(&n.to_string_lossy()))
            .unwrap_or_else(|| self.dir.display().to_string());
        let write_count = self.writes.len();
        let write_bytes: u64 = self.writes.values().map(|v| v.len() as u64).sum();
        let delete_count = self.deletes.len();

        match self.commit_snapshot() {
            Ok(S_OK) => {
                eprintln!(
                    "{}",
                    format_save_submission_log(
                        &container,
                        write_count,
                        write_bytes,
                        delete_count,
                        "OK",
                    )
                );
                S_OK
            }
            Ok(E_GS_QUOTA_EXCEEDED) => {
                eprintln!(
                    "{}",
                    format_save_submission_log(
                        &container,
                        write_count,
                        write_bytes,
                        delete_count,
                        "QUOTA_EXCEEDED",
                    )
                );
                eprintln!(
                    "[WARN][strata-hle][xgamesave] save refused: provider quota exceeded for container={container} (write_bytes={write_bytes}, quota={QUOTA_BYTES})"
                );
                E_GS_QUOTA_EXCEEDED
            }
            Ok(status) => {
                eprintln!(
                    "{}",
                    format_save_submission_log(
                        &container,
                        write_count,
                        write_bytes,
                        delete_count,
                        &format!("{status:#010x}"),
                    )
                );
                status
            }
            Err(err) => {
                let reason = if is_disk_full_error(&err) {
                    eprintln!(
                        "[WARN][strata-hle][xgamesave] save refused: disk space exhausted for container={container} (write_bytes={write_bytes}): {err}"
                    );
                    "DISK_FULL"
                } else {
                    eprintln!(
                        "[WARN][strata-hle][xgamesave] save failed for container={container}: {err}"
                    );
                    "IO_ERROR"
                };
                eprintln!(
                    "{}",
                    format_save_submission_log(
                        &container,
                        write_count,
                        write_bytes,
                        delete_count,
                        reason,
                    )
                );
                E_SAVE_IO
            }
        }
    }

    fn commit_snapshot(&self) -> io::Result<i32> {
        let _lock = lock_provider(&self.root, true)?;
        self.commit_locked()
    }

    fn commit_locked(&self) -> io::Result<i32> {
        let index = snapshot_index(&self.dir)?;
        let active = index.map_or_else(|| self.dir.clone(), |i| self.dir.join(SNAPSHOTS[i]));
        let current = match scan_blobs(&active, "") {
            Err(error) if index.is_none() && error.kind() == io::ErrorKind::NotFound => Vec::new(),
            result => result?,
        };
        let mut removed = current
            .iter()
            .filter(|(name, _)| self.writes.contains_key(name) || self.deletes.contains(name))
            .fold(0u64, |total, (_, len)| total.saturating_add(*len));
        let mut added = self
            .writes
            .values()
            .map(|data| data.len() as u64)
            .sum::<u64>();
        if let Some(display) = &self.display {
            removed = removed.saturating_add(display_bytes(&active)?);
            added = added.saturating_add(display.len() as u64);
        }
        if used_save_bytes(&self.root)?
            .saturating_sub(removed)
            .saturating_add(added)
            > QUOTA_BYTES as u64
        {
            return Ok(E_GS_QUOTA_EXCEEDED);
        }

        let next = index.map_or(0, |i| 1 - i);
        let inactive = self.dir.join(SNAPSHOTS[next]);
        match fs::remove_dir_all(&inactive) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        fs::create_dir_all(&inactive)?;
        let mut manifest_entries = Vec::new();
        for (name, _) in current {
            if !self.writes.contains_key(&name) && !self.deletes.contains(&name) {
                let encoded = encode_name(&name);
                copy_synced(
                    &active.join(&encoded),
                    &inactive.join(&encoded),
                    index.is_some(),
                )?;
                manifest_entries.push(encoded);
            }
        }
        for (name, data) in &self.writes {
            let encoded = encode_name(name);
            write_synced(&inactive.join(&encoded), data)?;
            manifest_entries.push(encoded);
        }
        // Retain the last complete version if any blob referenced in this
        // version's manifest is missing or not a regular file before flipping ACTIVE.
        let manifest_refs: Vec<&str> = manifest_entries.iter().map(String::as_str).collect();
        if !validate_save_version_blobs(&inactive, &manifest_refs)? {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "staged save blob missing from manifest; retaining last complete version",
            ));
        }
        let manifest_body = manifest_entries.join("\n");
        write_synced(&inactive.join(MANIFEST_FILE), manifest_body.as_bytes())?;
        if let Some(display) = &self.display {
            write_synced(&inactive.join(DISPLAY_FILE), display.as_bytes())?;
        } else if active.join(DISPLAY_FILE).is_file() {
            copy_synced(
                &active.join(DISPLAY_FILE),
                &inactive.join(DISPLAY_FILE),
                index.is_some(),
            )?;
        }
        #[cfg(unix)]
        File::open(&inactive)?.sync_all()?;

        let pointer = self.dir.join(NEXT);
        match fs::remove_file(&pointer) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        write_synced(&pointer, if next == 0 { b"0" } else { b"1" })?;
        fs::rename(pointer, self.dir.join(ACTIVE))?;
        Ok(S_OK)
    }
}

// Strata Save v1: magic, length-prefixed UTF-8 display, u32 blob count,
// then length-prefixed UTF-8 name and raw data pairs. Integers are little endian.
const ARCHIVE_MAGIC: &[u8; 8] = b"STRASV01";
const ARCHIVE_LIMIT: u64 = QUOTA_BYTES as u64 + (1 << 20);
const ARCHIVE_BLOBS: usize = 65_536;

fn invalid_archive() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid or oversized Strata save archive",
    )
}

fn write_field(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    let len = u32::try_from(bytes.len()).map_err(|_| invalid_archive())?;
    out.write_all(&len.to_le_bytes())?;
    out.write_all(bytes)
}

fn read_field(input: &mut io::Take<impl Read>, max: usize) -> io::Result<Vec<u8>> {
    let mut len = [0; 4];
    input.read_exact(&mut len)?;
    let len = u32::from_le_bytes(len) as usize;
    if len > max || len as u64 > input.limit() {
        return Err(invalid_archive());
    }
    let mut bytes = vec![0; len];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn container_path(root: &Path, name: &str) -> io::Result<PathBuf> {
    if !valid_name(name) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid save container name",
        ));
    }
    Ok(root.join(encode_name(name)))
}

/// Exports the current container in Strata Save v1 format.
pub fn export_container(root: &Path, name: &str, out: impl Write) -> io::Result<()> {
    let dir = container_path(root, name)?;
    let _lock = lock_provider(root, false)?;
    export_locked(&dir, name, out)
}

fn export_locked(dir: &Path, name: &str, mut out: impl Write) -> io::Result<()> {
    let active = active_snapshot(dir)?;
    let entries = scan_blobs(&active, "")?;
    let display = match fs::read_to_string(active.join(DISPLAY_FILE)) {
        Ok(display) => display,
        Err(e) if e.kind() == io::ErrorKind::NotFound => name.to_owned(),
        Err(e) => return Err(e),
    };
    let size = entries
        .iter()
        .fold(16u64 + display.len() as u64, |size, (name, len)| {
            size.saturating_add(8 + name.len() as u64)
                .saturating_add(*len)
        });
    if size > ARCHIVE_LIMIT
        || entries.len() > ARCHIVE_BLOBS
        || entries.iter().any(|(name, _)| !valid_name(name))
    {
        return Err(invalid_archive());
    }
    out.write_all(ARCHIVE_MAGIC)?;
    write_field(&mut out, display.as_bytes())?;
    out.write_all(&(entries.len() as u32).to_le_bytes())?;
    for (name, len) in entries {
        write_field(&mut out, name.as_bytes())?;
        out.write_all(
            &u32::try_from(len)
                .map_err(|_| invalid_archive())?
                .to_le_bytes(),
        )?;
        let mut file = File::open(active.join(encode_name(&name)))?.take(len);
        if io::copy(&mut file, &mut out)? != len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "save blob changed during export",
            ));
        }
    }
    Ok(())
}

fn backup_locked(root: &Path, dir: &Path, name: &str) -> io::Result<PathBuf> {
    let folder = root.join(BACKUPS).join(encode_name(name));
    fs::create_dir_all(&folder)?;
    let mut stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_nanos();
    let (archive, pending, mut file) = loop {
        let archive = folder.join(format!("{stamp:039}.strasave"));
        let pending = archive.with_extension("pending");
        if !archive.try_exists()? {
            match File::create_new(&pending) {
                Ok(file) => break (archive, pending, file),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
        stamp = stamp.checked_add(1).ok_or_else(invalid_archive)?;
    };
    let result = export_locked(dir, name, &mut file).and_then(|()| file.sync_all());
    drop(file);
    if let Err(error) = result.and_then(|()| fs::rename(&pending, &archive)) {
        let _ = fs::remove_file(&pending);
        return Err(error);
    }
    Ok(archive)
}

fn rotate_backups(latest: &Path) -> io::Result<()> {
    let folder = latest.parent().ok_or_else(invalid_archive)?;
    let mut archives = Vec::new();
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let path = entry.path();
        if path != latest
            && entry.file_type()?.is_file()
            && path.extension().is_some_and(|ext| ext == "strasave")
            && path
                .file_stem()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.len() == 39 && name.bytes().all(|byte| byte.is_ascii_digit())
                })
        {
            archives.push(path);
        }
    }
    archives.sort_unstable();
    let excess = (archives.len() + 1).saturating_sub(BACKUP_LIMIT);
    for archive in archives.into_iter().take(excess) {
        fs::remove_file(archive)?;
    }
    Ok(())
}

/// Imports a Strata Save v1 archive. Replacement uses the ordinary atomic
/// snapshot publication and retains the prior snapshot until a later update.
pub fn import_container(
    root: &Path,
    name: &str,
    input: impl Read,
    replace: bool,
) -> io::Result<Option<PathBuf>> {
    let mut input = input.take(ARCHIVE_LIMIT + 1);
    let mut magic = [0; ARCHIVE_MAGIC.len()];
    input.read_exact(&mut magic)?;
    if &magic != ARCHIVE_MAGIC {
        return Err(invalid_archive());
    }
    let display = String::from_utf8(read_field(&mut input, QUOTA_BYTES as usize)?)
        .map_err(|_| invalid_archive())?;
    let mut count = [0; 4];
    input.read_exact(&mut count)?;
    let mut writes = BTreeMap::new();
    let count = u32::from_le_bytes(count) as usize;
    if count > ARCHIVE_BLOBS {
        return Err(invalid_archive());
    }
    for _ in 0..count {
        let name =
            String::from_utf8(read_field(&mut input, MAX_NAME)?).map_err(|_| invalid_archive())?;
        if !valid_name(&name) || writes.contains_key(&name) {
            return Err(invalid_archive());
        }
        let data = read_field(&mut input, QUOTA_BYTES as usize)?;
        writes.insert(name, data);
    }
    if input.limit() == 0 || input.read(&mut [0])? != 0 {
        return Err(invalid_archive());
    }
    import_blobs(root, name, display, writes, replace)
}

pub(crate) fn import_blobs(
    root: &Path,
    name: &str,
    display: String,
    writes: BTreeMap<String, Vec<u8>>,
    replace: bool,
) -> io::Result<Option<PathBuf>> {
    let dir = container_path(root, name)?;
    if writes.keys().any(|name| !valid_name(name)) {
        return Err(invalid_archive());
    }
    fs::create_dir_all(root)?;
    plain_directory(root)?;
    let _lock = lock_provider(root, true)?;
    let mut deletes = Vec::new();
    let backup = if dir.try_exists()? {
        if !replace {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "save container already exists",
            ));
        }
        plain_directory(&dir)?;
        let snapshot = active_snapshot(&dir)?;
        plain_directory(&snapshot)?;
        deletes = scan_blobs(&snapshot, "")?
            .into_iter()
            .map(|(name, _)| name)
            .filter(|name| !writes.contains_key(name))
            .collect();
        Some(backup_locked(root, &dir, name)?)
    } else {
        None
    };
    let committed = (Update {
        dir,
        root: root.to_owned(),
        display: Some(display),
        writes,
        deletes,
    })
    .commit_locked();
    if !matches!(committed, Ok(S_OK))
        && let Some(path) = &backup
    {
        let _ = fs::remove_file(path);
    }
    match committed? {
        S_OK => {
            if let Some(path) = &backup
                && let Err(error) = rotate_backups(path)
            {
                eprintln!("[WARN] Could not rotate save backups: {error}");
            }
            Ok(backup)
        }
        E_GS_QUOTA_EXCEEDED => Err(io::Error::other("save provider quota exceeded")),
        status => Err(io::Error::other(format!(
            "save update failed with {status:#010x}"
        ))),
    }
}

fn xuid_of(user: *mut c_void) -> u64 {
    let mut x = 0u64;
    if let Some(f) = crate::thunks::resolve_hle("xgameruntime.dll", "XUserGetId") {
        let f: unsafe extern "system" fn(*mut c_void, *mut u64) -> i32 =
            unsafe { std::mem::transmute(f) };
        unsafe { f(user, &mut x) };
    }
    if x == 0 { 0x0009_0000_0000_0001 } else { x }
}

fn provider<'a>(h: *mut c_void) -> Option<&'a Provider> {
    (!h.is_null()).then(|| unsafe { &*(h as *const Provider) })
}

// ---------------------------------------------------------------------------
// Exports
// ---------------------------------------------------------------------------

unsafe extern "system" fn init_provider(
    user: *mut c_void,
    config: *const c_char,
    _sync_on_demand: bool,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let config = unsafe { cstr(config) }.unwrap_or("default");
    match Provider::open(config, xuid_of(user)) {
        Ok(p) => {
            unsafe { *out = Box::into_raw(Box::new(p)).cast() };
            S_OK
        }
        Err(_) => 0x8007_0005_u32 as i32,
    }
}

unsafe extern "system" fn init_provider_async(
    user: *mut c_void,
    config: *const c_char,
    sync: bool,
    block: *mut c_void,
) -> i32 {
    let mut h = std::ptr::null_mut();
    let hr = unsafe { init_provider(user, config, sync, &mut h) };
    crate::gdk_services::begin(block);
    crate::thunks::complete_async(block, hr, (h as usize).to_le_bytes().to_vec());
    S_OK
}

/// `…Result(block, out handle)` of a handle-producing async call.
unsafe fn handle_result(block: *mut c_void, out: *mut *mut c_void) -> i32 {
    let Some((hr, bytes)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    if hr < 0 || hr == crate::gdk_services::E_PENDING {
        return hr;
    }
    if !out.is_null() && bytes.len() >= 8 {
        unsafe { *out = usize::from_le_bytes(bytes[..8].try_into().unwrap()) as *mut c_void };
    }
    crate::gdk_services::finish(block);
    hr
}

unsafe extern "system" fn init_provider_result(block: *mut c_void, out: *mut *mut c_void) -> i32 {
    unsafe { handle_result(block, out) }
}

unsafe extern "system" fn close_provider(h: *mut c_void) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h as *mut Provider) });
    }
}

unsafe extern "system" fn remaining_quota(h: *mut c_void, out: *mut i64) -> i32 {
    let (Some(p), false) = (provider(h), out.is_null()) else {
        return E_INVALIDARG;
    };
    unsafe { *out = (QUOTA_BYTES - p.used_bytes() as i64).max(0) };
    S_OK
}

unsafe extern "system" fn remaining_quota_async(h: *mut c_void, block: *mut c_void) -> i32 {
    let mut q = 0i64;
    let hr = unsafe { remaining_quota(h, &mut q) };
    crate::gdk_services::begin(block);
    crate::thunks::complete_async(block, hr, q.to_le_bytes().to_vec());
    S_OK
}

unsafe extern "system" fn remaining_quota_result(block: *mut c_void, out: *mut i64) -> i32 {
    let Some((hr, b)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    if hr >= 0 && !out.is_null() && b.len() >= 8 {
        unsafe { *out = i64::from_le_bytes(b[..8].try_into().unwrap()) };
    }
    crate::gdk_services::finish(block);
    hr
}

unsafe extern "system" fn delete_container(h: *mut c_void, name: *const c_char) -> i32 {
    let (Some(p), Some(n)) = (provider(h), unsafe { cstr(name) }) else {
        return E_INVALIDARG;
    };
    if !valid_name(n) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    let Ok(_lock) = lock_provider(&p.root, true) else {
        return E_SAVE_IO;
    };
    let dir = p.root.join(encode_name(n));
    if !dir.exists() {
        return E_GS_CONTAINER_NOT_FOUND;
    }
    match std::fs::remove_dir_all(dir) {
        Ok(()) => S_OK,
        Err(_) => 0x8007_0005_u32 as i32,
    }
}

unsafe extern "system" fn delete_container_async(
    h: *mut c_void,
    name: *const c_char,
    block: *mut c_void,
) -> i32 {
    let hr = unsafe { delete_container(h, name) };
    crate::gdk_services::begin(block);
    crate::thunks::complete_async(block, hr, Vec::new());
    S_OK
}

unsafe extern "system" fn status_result(block: *mut c_void) -> i32 {
    let Some((hr, _)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    crate::gdk_services::finish(block);
    hr
}

unsafe extern "system" fn create_container(
    h: *mut c_void,
    name: *const c_char,
    out: *mut *mut c_void,
) -> i32 {
    let (Some(p), Some(n), false) = (provider(h), unsafe { cstr(name) }, out.is_null()) else {
        return E_INVALIDARG;
    };
    if !valid_name(n) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    let c = Container {
        root: p.root.clone(),
        name: n.to_string(),
    };
    unsafe { *out = Box::into_raw(Box::new(c)).cast() };
    S_OK
}

unsafe extern "system" fn close_container(h: *mut c_void) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h as *mut Container) });
    }
}

fn container<'a>(h: *mut c_void) -> Option<&'a Container> {
    (!h.is_null()).then(|| unsafe { &*(h as *const Container) })
}

/// `XGameSaveContainerInfo`.
#[repr(C)]
struct CInfo {
    name: *const c_char,
    display_name: *const c_char,
    blob_count: u32,
    total_size: u64,
    last_modified: i64,
    needs_sync: bool,
}

/// `XGameSaveBlobInfo`.
#[repr(C)]
struct BInfo {
    name: *const c_char,
    size: u32,
}

type ContainerCb = unsafe extern "system" fn(*const CInfo, *mut c_void) -> bool;
type BlobCb = unsafe extern "system" fn(*const BInfo, *mut c_void) -> bool;

fn cstring(s: &str) -> std::ffi::CString {
    std::ffi::CString::new(s.replace('\0', "")).unwrap_or_default()
}

unsafe fn report_containers(
    list: Vec<ContainerInfo>,
    ctx: *mut c_void,
    cb: Option<ContainerCb>,
) -> i32 {
    let Some(cb) = cb else { return E_INVALIDARG };
    for c in list {
        let (n, d) = (cstring(&c.name), cstring(&c.display));
        let info = CInfo {
            name: n.as_ptr(),
            display_name: d.as_ptr(),
            blob_count: c.blobs.len() as u32,
            total_size: c.total,
            last_modified: c.modified,
            needs_sync: false,
        };
        if !unsafe { cb(&info, ctx) } {
            break;
        }
    }
    S_OK
}

unsafe extern "system" fn get_container_info(
    h: *mut c_void,
    name: *const c_char,
    ctx: *mut c_void,
    cb: Option<ContainerCb>,
) -> i32 {
    let (Some(p), Some(n)) = (provider(h), unsafe { cstr(name) }) else {
        return E_INVALIDARG;
    };
    if !valid_name(n) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    let dir = p.root.join(encode_name(n));
    let info = {
        let Ok(_lock) = lock_provider(&p.root, false) else {
            return E_SAVE_IO;
        };
        if !dir.is_dir() {
            return E_GS_CONTAINER_NOT_FOUND;
        }
        let Ok(dir) = active_snapshot(&dir) else {
            return E_SAVE_IO;
        };
        container_info(&dir, n.to_string())
    };
    unsafe { report_containers(vec![info], ctx, cb) }
}

unsafe extern "system" fn enumerate_containers(
    h: *mut c_void,
    ctx: *mut c_void,
    cb: Option<ContainerCb>,
) -> i32 {
    let Some(p) = provider(h) else {
        return E_INVALIDARG;
    };
    unsafe { report_containers(p.containers(""), ctx, cb) }
}

unsafe extern "system" fn enumerate_containers_by_name(
    h: *mut c_void,
    prefix: *const c_char,
    ctx: *mut c_void,
    cb: Option<ContainerCb>,
) -> i32 {
    let Some(p) = provider(h) else {
        return E_INVALIDARG;
    };
    let prefix = unsafe { cstr(prefix) }.unwrap_or("");
    unsafe { report_containers(p.containers(prefix), ctx, cb) }
}

unsafe fn report_blobs(c: &Container, prefix: &str, ctx: *mut c_void, cb: Option<BlobCb>) -> i32 {
    let Some(cb) = cb else { return E_INVALIDARG };
    let blobs = {
        let Ok(_lock) = lock_provider(&c.root, false) else {
            return E_SAVE_IO;
        };
        let Ok(dir) = active_snapshot(&c.root.join(encode_name(&c.name))) else {
            return E_SAVE_IO;
        };
        blob_list(&dir, prefix)
    };
    for (name, size) in blobs {
        let n = cstring(&name);
        let info = BInfo {
            name: n.as_ptr(),
            size: size as u32,
        };
        if !unsafe { cb(&info, ctx) } {
            break;
        }
    }
    S_OK
}

unsafe extern "system" fn enumerate_blobs(
    h: *mut c_void,
    ctx: *mut c_void,
    cb: Option<BlobCb>,
) -> i32 {
    let Some(c) = container(h) else {
        return E_INVALIDARG;
    };
    unsafe { report_blobs(c, "", ctx, cb) }
}

unsafe extern "system" fn enumerate_blobs_by_name(
    h: *mut c_void,
    prefix: *const c_char,
    ctx: *mut c_void,
    cb: Option<BlobCb>,
) -> i32 {
    let Some(c) = container(h) else {
        return E_INVALIDARG;
    };
    let prefix = unsafe { cstr(prefix) }.unwrap_or("");
    unsafe { report_blobs(c, prefix, ctx, cb) }
}

/// `XGameSaveBlob`: its info, then a pointer to its data.
#[repr(C)]
struct Blob {
    info: BInfo,
    data: *mut u8,
}

/// The blobs `names` names (all when null) of `c`, read from disk.
unsafe fn read_named(
    c: &Container,
    names: *const *const c_char,
    count: u32,
) -> Result<Vec<(String, Vec<u8>)>, i32> {
    let _lock = lock_provider(&c.root, false).map_err(|_| E_SAVE_IO)?;
    let dir = active_snapshot(&c.root.join(encode_name(&c.name))).map_err(|_| E_SAVE_IO)?;
    let wanted: Vec<String> = if names.is_null() || count == 0 {
        blob_list(&dir, "").into_iter().map(|b| b.0).collect()
    } else {
        (0..count as usize)
            .map(|i| unsafe { cstr(*names.add(i)) }.unwrap_or("").to_string())
            .collect()
    };
    wanted
        .into_iter()
        .map(|n| match std::fs::read(dir.join(encode_name(&n))) {
            Ok(d) => Ok((n, d)),
            Err(_) => Err(E_GS_BLOB_NOT_FOUND),
        })
        .collect()
}

/// `blobs` as the title's buffer at address `base` holds them: the
/// `XGameSaveBlob` array, then each name and its data, which it points at.
fn blob_layout(blobs: &[(String, Vec<u8>)], base: usize) -> Vec<u8> {
    let entry = std::mem::size_of::<Blob>();
    let mut out = vec![0u8; blobs.len() * entry];
    for (i, (name, data)) in blobs.iter().enumerate() {
        let name_at = base + out.len();
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        let data_at = base + out.len();
        out.extend_from_slice(data);
        let at = i * entry;
        out[at..at + 8].copy_from_slice(&name_at.to_le_bytes());
        out[at + 8..at + 12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        out[at + 16..at + 24].copy_from_slice(&data_at.to_le_bytes());
    }
    out
}

/// Lays `blobs` out in the title's buffer of `size` bytes.
unsafe fn write_blobs(
    blobs: &[(String, Vec<u8>)],
    size: usize,
    out: *mut Blob,
    count: *mut u32,
) -> i32 {
    let bytes = blob_layout(blobs, out as usize);
    if out.is_null() || size < bytes.len() {
        return E_GS_PROVIDED_BUFFER_TOO_SMALL;
    }
    // SAFETY: the title's buffer holds `size` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.cast::<u8>(), bytes.len()) };
    if !count.is_null() {
        // SAFETY: the title's count.
        unsafe { *count = blobs.len() as u32 };
    }
    S_OK
}

unsafe extern "system" fn read_blob_data(
    h: *mut c_void,
    names: *const *const c_char,
    count: *mut u32,
    size: usize,
    out: *mut Blob,
) -> i32 {
    let Some(c) = container(h) else {
        return E_INVALIDARG;
    };
    let n = if count.is_null() {
        0
    } else {
        unsafe { *count }
    };
    match unsafe { read_named(c, names, n) } {
        Ok(blobs) => unsafe { write_blobs(&blobs, size, out, count) },
        Err(e) => e,
    }
}

/// Async read: the blobs are read at once. The block's result is laid out as
/// the title's buffer will be, its pointers counted from the start: the title
/// makes that buffer as large as `XAsyncGetResultSize` says the result is, and
/// with a shorter form there every story save was refused as "couldn't load".
unsafe extern "system" fn read_blob_data_async(
    h: *mut c_void,
    names: *const *const c_char,
    count: u32,
    block: *mut c_void,
) -> i32 {
    let Some(c) = container(h) else {
        return E_INVALIDARG;
    };
    let (hr, bytes) = match unsafe { read_named(c, names, count) } {
        Ok(blobs) => (S_OK, blob_layout(&blobs, 0)),
        Err(e) => (e, Vec::new()),
    };
    if hr < 0 {
        eprintln!(
            "[WARN][strata-hle][xgamesave] read container={} status={hr:#010x}",
            c.name
        );
    }
    crate::gdk_services::begin(block);
    crate::thunks::complete_async(block, hr, bytes);
    S_OK
}

unsafe extern "system" fn read_blob_data_result(
    block: *mut c_void,
    size: usize,
    out: *mut Blob,
    count: *mut u32,
) -> i32 {
    let Some((hr, mut b)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    if hr < 0 {
        crate::gdk_services::finish(block);
        return hr;
    }
    // The result stays for another try with a larger buffer.
    if out.is_null() || size < b.len() {
        eprintln!(
            "[WARN][strata-hle][xgamesave] read refused: buffer of {size} bytes for {}",
            b.len()
        );
        return E_GS_PROVIDED_BUFFER_TOO_SMALL;
    }
    // The first name follows the array, so where it is tells the count.
    let word = |b: &[u8], at: usize| usize::from_le_bytes(b[at..at + 8].try_into().unwrap());
    let entry = std::mem::size_of::<Blob>();
    let blobs = if b.is_empty() { 0 } else { word(&b, 0) / entry };
    for at in (0..blobs).flat_map(|i| [i * entry, i * entry + 16]) {
        let there = word(&b, at) + out as usize;
        b[at..at + 8].copy_from_slice(&there.to_le_bytes());
    }
    // SAFETY: the title's buffer holds `size` bytes, checked above.
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), out.cast::<u8>(), b.len()) };
    if !count.is_null() {
        // SAFETY: the title's count.
        unsafe { *count = blobs as u32 };
    }
    crate::gdk_services::finish(block);
    S_OK
}

unsafe extern "system" fn create_update(
    h: *mut c_void,
    display: *const c_char,
    out: *mut *mut c_void,
) -> i32 {
    let (Some(c), false) = (container(h), out.is_null()) else {
        return E_INVALIDARG;
    };
    let u = Update {
        dir: c.root.join(encode_name(&c.name)),
        root: c.root.clone(),
        display: unsafe { cstr(display) }.map(str::to_string),
        writes: BTreeMap::new(),
        deletes: Vec::new(),
    };
    unsafe { *out = Box::into_raw(Box::new(u)).cast() };
    S_OK
}

unsafe extern "system" fn close_update(h: *mut c_void) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h as *mut Update) });
    }
}

fn update<'a>(h: *mut c_void) -> Option<&'a mut Update> {
    (!h.is_null()).then(|| unsafe { &mut *(h as *mut Update) })
}

unsafe extern "system" fn submit_blob_write(
    h: *mut c_void,
    name: *const c_char,
    data: *const u8,
    len: usize,
) -> i32 {
    let (Some(u), Some(n)) = (update(h), unsafe { cstr(name) }) else {
        return E_INVALIDARG;
    };
    if !valid_name(n) || (data.is_null() && len != 0) {
        return E_INVALIDARG;
    }
    let bytes = if len == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data, len) }.to_vec()
    };
    u.deletes.retain(|d| d != n);
    u.writes.insert(n.to_string(), bytes);
    S_OK
}

unsafe extern "system" fn submit_blob_delete(h: *mut c_void, name: *const c_char) -> i32 {
    let (Some(u), Some(n)) = (update(h), unsafe { cstr(name) }) else {
        return E_INVALIDARG;
    };
    u.writes.remove(n);
    u.deletes.push(n.to_string());
    S_OK
}

unsafe extern "system" fn submit_update(h: *mut c_void) -> i32 {
    match update(h) {
        Some(u) => u.commit(),
        None => E_INVALIDARG,
    }
}

unsafe extern "system" fn submit_update_async(h: *mut c_void, block: *mut c_void) -> i32 {
    let hr = unsafe { submit_update(h) };
    crate::gdk_services::begin(block);
    crate::thunks::complete_async(block, hr, Vec::new());
    S_OK
}

/// `XGameSaveFiles`: a plain folder per configuration and user.
fn files_folder(user: *mut c_void, config: *const c_char) -> PathBuf {
    let config = unsafe { cstr(config) }.unwrap_or("default");
    base_dir()
        .join("Files")
        .join(encode_name(config))
        .join(format!("{:016x}", xuid_of(user)))
}

unsafe extern "system" fn files_folder_async(
    user: *mut c_void,
    config: *const c_char,
    block: *mut c_void,
) -> i32 {
    let dir = files_folder(user, config);
    let hr = if std::fs::create_dir_all(&dir).is_ok() {
        S_OK
    } else {
        0x8007_0005_u32 as i32
    };
    let mut s = dir.to_string_lossy().into_owned().into_bytes();
    s.push(0);
    crate::gdk_services::begin(block);
    crate::thunks::complete_async(block, hr, s);
    S_OK
}

unsafe extern "system" fn files_folder_result(
    block: *mut c_void,
    size: usize,
    out: *mut c_char,
) -> i32 {
    let Some((hr, s)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    if hr < 0 {
        return hr;
    }
    if out.is_null() || size < s.len() {
        return 0x8007_007A_u32 as i32;
    }
    unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), out.cast::<u8>(), s.len()) };
    crate::gdk_services::finish(block);
    hr
}

unsafe extern "system" fn files_quota(
    user: *mut c_void,
    config: *const c_char,
    out: *mut i64,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = (QUOTA_BYTES - dir_size(&files_folder(user, config)) as i64).max(0) };
    S_OK
}

// ---------------------------------------------------------------------------
// XPersistentLocalStorage
// ---------------------------------------------------------------------------

fn pls_dir() -> PathBuf {
    let d = base_dir().join("PersistentLocalStorage");
    let _ = std::fs::create_dir_all(&d);
    d
}

unsafe extern "system" fn pls_path_size(out: *mut usize) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = pls_dir().to_string_lossy().len() + 1 };
    S_OK
}

unsafe extern "system" fn pls_path(size: usize, out: *mut c_char, used: *mut usize) -> i32 {
    let s = pls_dir().to_string_lossy().into_owned();
    if out.is_null() || size < s.len() + 1 {
        return 0x8007_007A_u32 as i32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), out.cast::<u8>(), s.len());
        *out.add(s.len()) = 0;
        if !used.is_null() {
            *used = s.len() + 1;
        }
    }
    S_OK
}

/// `XPersistentLocalStorageSpaceInfo` (`XPersistentLocalStorage.h`, public GDK
/// reference): `availableFreeBytes`, `totalFreeBytes`, `usedBytes`,
/// `totalBytes`, in that order.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SpaceInfo {
    available_free: u64,
    total_free: u64,
    used: u64,
    total: u64,
}

/// Default PLS allocation when neither the package manifest nor
/// `STRATA_PLS_QUOTA_MB` configures one.
const DEFAULT_PLS_BYTES: u64 = QUOTA_BYTES as u64 * 4;

/// Configured PLS sizes in bytes: `(SizeMB, GrowableToMB)` from the title's
/// `MicrosoftGame.config`; 0 means not configured.
static PLS_SIZE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PLS_GROWABLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Records the title's `<PersistentLocalStorage>` sizes (in MiB) from its
/// package manifest. Values that overflow a byte count are ignored.
pub fn configure_pls(size_mb: Option<u64>, growable_to_mb: Option<u64>) {
    use std::sync::atomic::Ordering;
    let bytes = |mb: Option<u64>| mb.and_then(|mb| mb.checked_mul(1 << 20)).unwrap_or(0);
    PLS_SIZE.store(bytes(size_mb), Ordering::Relaxed);
    PLS_GROWABLE.store(bytes(growable_to_mb), Ordering::Relaxed);
}

/// The PLS allocation the title may use: `STRATA_PLS_QUOTA_MB`, else the
/// manifest's growable limit, else its fixed size, else the default.
fn pls_quota_bytes() -> u64 {
    use std::sync::atomic::Ordering;
    if let Some(mb) = crate::envx::var("STRATA_PLS_QUOTA_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .and_then(|mb| mb.checked_mul(1 << 20))
        .filter(|&b| b > 0)
    {
        return mb;
    }
    let size = PLS_SIZE.load(Ordering::Relaxed);
    let growable = PLS_GROWABLE.load(Ordering::Relaxed);
    match size.max(growable) {
        0 => DEFAULT_PLS_BYTES,
        n => n,
    }
}

/// Free bytes on the host volume holding `dir`, if the host reports them.
fn host_free_bytes(dir: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        unsafe extern "system" {
            fn GetDiskFreeSpaceExW(
                dir: *const u16,
                avail: *mut u64,
                total: *mut u64,
                free: *mut u64,
            ) -> i32;
        }
        let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut avail = 0u64;
        // SAFETY: NUL-terminated path and valid out pointers; the others may be null.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut avail,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        (ok != 0).then_some(avail)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        None
    }
}

/// Space report for a PLS allocation of `quota` bytes with `used` bytes in
/// use. `host_free` (bytes the host volume can still take) caps what is
/// actually available; when the host cannot report it, only the quota limits
/// the report. Usage above the quota reports zero available bytes.
fn space_info(quota: u64, used: u64, host_free: Option<u64>) -> SpaceInfo {
    let quota_left = quota.saturating_sub(used);
    let available_free = host_free.map_or(quota_left, |free| quota_left.min(free));
    SpaceInfo {
        available_free,
        total_free: host_free.unwrap_or(quota_left),
        used,
        total: quota,
    }
}

unsafe extern "system" fn pls_space(out: *mut SpaceInfo) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let dir = pls_dir();
    let info = space_info(pls_quota_bytes(), dir_size(&dir), host_free_bytes(&dir));
    unsafe { *out = info };
    S_OK
}

unsafe extern "system" fn pls_prompt_async(_bytes: u64, block: *mut c_void) -> i32 {
    crate::gdk_services::begin(block);
    crate::thunks::complete_async(block, S_OK, Vec::new());
    S_OK
}

/// Exports by name.
pub fn resolve(func: &str) -> Option<usize> {
    let p = |f: *const ()| Some(f as usize);
    match func {
        "XGameSaveInitializeProvider" => p(init_provider as *const ()),
        "XGameSaveInitializeProviderAsync" => p(init_provider_async as *const ()),
        "XGameSaveInitializeProviderResult" => p(init_provider_result as *const ()),
        "XGameSaveCloseProvider" => p(close_provider as *const ()),
        "XGameSaveGetRemainingQuota" => p(remaining_quota as *const ()),
        "XGameSaveGetRemainingQuotaAsync" => p(remaining_quota_async as *const ()),
        "XGameSaveGetRemainingQuotaResult" => p(remaining_quota_result as *const ()),
        "XGameSaveDeleteContainer" => p(delete_container as *const ()),
        "XGameSaveDeleteContainerAsync" => p(delete_container_async as *const ()),
        "XGameSaveDeleteContainerResult"
        | "XGameSaveSubmitUpdateResult"
        | "XPersistentLocalStoragePromptUserForSpaceResult" => p(status_result as *const ()),
        "XGameSaveCreateContainer" => p(create_container as *const ()),
        "XGameSaveCloseContainer" => p(close_container as *const ()),
        "XGameSaveGetContainerInfo" => p(get_container_info as *const ()),
        "XGameSaveEnumerateContainerInfo" => p(enumerate_containers as *const ()),
        "XGameSaveEnumerateContainerInfoByName" => p(enumerate_containers_by_name as *const ()),
        "XGameSaveEnumerateBlobInfo" => p(enumerate_blobs as *const ()),
        "XGameSaveEnumerateBlobInfoByName" => p(enumerate_blobs_by_name as *const ()),
        "XGameSaveReadBlobData" => p(read_blob_data as *const ()),
        "XGameSaveReadBlobDataAsync" => p(read_blob_data_async as *const ()),
        "XGameSaveReadBlobDataResult" => p(read_blob_data_result as *const ()),
        "XGameSaveCreateUpdate" => p(create_update as *const ()),
        "XGameSaveCloseUpdate" => p(close_update as *const ()),
        "XGameSaveSubmitBlobWrite" => p(submit_blob_write as *const ()),
        "XGameSaveSubmitBlobDelete" => p(submit_blob_delete as *const ()),
        "XGameSaveSubmitUpdate" => p(submit_update as *const ()),
        "XGameSaveSubmitUpdateAsync" => p(submit_update_async as *const ()),
        "XGameSaveFilesGetFolderWithUiAsync" => p(files_folder_async as *const ()),
        "XGameSaveFilesGetFolderWithUiResult" => p(files_folder_result as *const ()),
        "XGameSaveFilesGetRemainingQuota" => p(files_quota as *const ()),
        "XPersistentLocalStorageGetPathSize" => p(pls_path_size as *const ()),
        "XPersistentLocalStorageGetPath" => p(pls_path as *const ()),
        "XPersistentLocalStorageGetSpaceInfo" => p(pls_space as *const ()),
        "XPersistentLocalStoragePromptUserForSpaceAsync" => p(pls_prompt_async as *const ()),
        _ => None,
    }
}

/// Converts a PS5 `ASAV` save blob into an Xbox Series `ASAV` container blob
/// (Item #55): validates the 16-byte `ASAV` header, rewrites the platform tag
/// from PS5 (`0x0000_0005`) to Xbox Series (`0x0000_0002`), preserves payload
/// bytes, and updates the trailing IEEE CRC32 checksum.
pub fn convert_ps5_asav_to_xbox(ps5_bytes: &[u8]) -> io::Result<Vec<u8>> {
    if ps5_bytes.len() < 20 || &ps5_bytes[0..4] != b"ASAV" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a valid ASAV save container",
        ));
    }
    let mut out = ps5_bytes.to_vec();
    // Header layout: [0..4] "ASAV", [4..8] version, [8..12] platform_id, [12..16] payload_len, [..len-4] payload, [len-4..] crc32
    out[8..12].copy_from_slice(&2u32.to_le_bytes());
    let body_end = out.len() - 4;
    let crc = asav_crc32(&out[..body_end]);
    out[body_end..].copy_from_slice(&crc.to_le_bytes());
    Ok(out)
}

fn asav_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_backup_is_previewed_and_restored_without_accepting_traversal() {
        let root =
            std::env::temp_dir().join(format!("strata-provider-backup-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let slot = root.join("slot");
        fs::create_dir_all(&slot).unwrap();
        fs::write(slot.join("blob"), b"original").unwrap();
        let backup = pre_launch_backup(&root, 2).unwrap().unwrap();
        let (selected, files) = preview_restore(&root, None).unwrap();
        assert_eq!(selected, backup);
        assert_eq!(files, [(PathBuf::from("slot").join("blob"), 8)]);
        assert!(preview_restore(&root, Some("../slot")).is_err());
        fs::write(slot.join("blob"), b"new").unwrap();
        restore_backup(&root, None).unwrap();
        assert_eq!(fs::read(slot.join("blob")).unwrap(), b"original");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn converts_ps5_asav_save_to_xbox_with_updated_crc32() {
        let mut ps5 = Vec::new();
        ps5.extend_from_slice(b"ASAV");
        ps5.extend_from_slice(&1u32.to_le_bytes());
        ps5.extend_from_slice(&5u32.to_le_bytes()); // PS5 platform id
        ps5.extend_from_slice(&4u32.to_le_bytes()); // payload len
        ps5.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        ps5.extend_from_slice(&0u32.to_le_bytes()); // placeholder crc

        let xbox = convert_ps5_asav_to_xbox(&ps5).unwrap();
        assert_eq!(&xbox[0..4], b"ASAV");
        assert_eq!(u32::from_le_bytes(xbox[8..12].try_into().unwrap()), 2);
        assert_eq!(&xbox[16..20], &[0xDE, 0xAD, 0xBE, 0xEF]);
        let expected_crc = asav_crc32(&xbox[..xbox.len() - 4]);
        assert_eq!(
            u32::from_le_bytes(xbox[xbox.len() - 4..].try_into().unwrap()),
            expected_crc
        );
        assert_eq!(asav_crc32(b"123456789"), 0xCBF4_3926);
        assert!(convert_ps5_asav_to_xbox(b"NOPE").is_err());
    }

    unsafe extern "system" fn collect(info: *const BInfo, ctx: *mut c_void) -> bool {
        let v = unsafe { &mut *(ctx as *mut Vec<(String, u32)>) };
        let i = unsafe { &*info };
        v.push((unsafe { cstr(i.name) }.unwrap().to_string(), i.size));
        true
    }

    #[test]
    fn names_round_trip_through_the_file_encoding() {
        for n in ["slot 1", "../x", "a/b\\c", ".hidden", "ok-name_1.dat"] {
            let e = encode_name(n);
            assert!(!e.contains('/') && !e.contains('\\') && !e.starts_with('.'));
            assert_eq!(decode_name(&e), n);
        }
        assert_eq!(decode_name("%é"), "%é");
    }

    #[test]
    fn snapshot_migration_survives_failed_publication_and_serializes_writers() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "strata-save-snapshot-{}-{stamp}",
            std::process::id()
        ));
        let dir = root.join("container");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("legacy"), b"old").unwrap();
        let update = |name: &str, data: &[u8]| Update {
            root: root.clone(),
            dir: dir.clone(),
            display: None,
            writes: BTreeMap::from([(name.to_string(), data.to_vec())]),
            deletes: Vec::new(),
        };
        assert_eq!(update("data.tmp", b"first").commit(), S_OK);
        assert_eq!(snapshot_index(&dir).unwrap(), Some(0));
        assert_eq!(blob_list(&active_snapshot(&dir).unwrap(), "").len(), 2);

        fs::create_dir(dir.join(NEXT)).unwrap();
        assert_eq!(update("legacy", b"replacement").commit(), E_SAVE_IO);
        assert_eq!(snapshot_index(&dir).unwrap(), Some(0));
        assert_eq!(
            fs::read(active_snapshot(&dir).unwrap().join("legacy")).unwrap(),
            b"old"
        );
        fs::remove_dir(dir.join(NEXT)).unwrap();

        std::thread::scope(|scope| {
            let left = scope.spawn(|| update("left", b"l").commit());
            let right = scope.spawn(|| update("right", b"r").commit());
            assert_eq!(left.join().unwrap(), S_OK);
            assert_eq!(right.join().unwrap(), S_OK);
        });
        assert_eq!(snapshot_index(&dir).unwrap(), Some(0));
        let active = active_snapshot(&dir).unwrap();
        assert_eq!(fs::read(active.join("left")).unwrap(), b"l");
        assert_eq!(fs::read(active.join("right")).unwrap(), b"r");
        assert_eq!(used_save_bytes(&root).unwrap(), 10);

        let mut archive = Vec::new();
        export_container(&root, "container", &mut archive).unwrap();
        import_container(&root, "copy", archive.as_slice(), false).unwrap();
        let copy = root.join("copy");
        let copied = active_snapshot(&copy).unwrap();
        assert_eq!(fs::read(copied.join("data.tmp")).unwrap(), b"first");
        assert_eq!(fs::read(copied.join("legacy")).unwrap(), b"old");
        assert_eq!(
            import_container(&root, "copy", archive.as_slice(), false)
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );
        assert!(import_container(&root, "copy", &archive[..archive.len() - 1], true).is_err());
        assert_eq!(active_snapshot(&copy).unwrap(), copied);
        fs::create_dir(copy.join(NEXT)).unwrap();
        assert!(import_container(&root, "copy", archive.as_slice(), true).is_err());
        assert_eq!(active_snapshot(&copy).unwrap(), copied);
        assert_eq!(
            fs::read_dir(root.join(BACKUPS).join("copy"))
                .unwrap()
                .count(),
            0
        );
        fs::remove_dir(copy.join(NEXT)).unwrap();
        assert_eq!(
            Update {
                dir: copy.clone(),
                ..update("legacy", b"before replacement")
            }
            .commit(),
            S_OK
        );
        let backup = import_container(&root, "copy", archive.as_slice(), true)
            .unwrap()
            .unwrap();
        assert_eq!(
            fs::read(active_snapshot(&copy).unwrap().join("legacy")).unwrap(),
            b"old"
        );
        import_container(&root, "backup-copy", File::open(&backup).unwrap(), false).unwrap();
        let restored = active_snapshot(&root.join("backup-copy")).unwrap();
        assert_eq!(
            fs::read(restored.join("legacy")).unwrap(),
            b"before replacement"
        );
        for _ in 0..BACKUP_LIMIT {
            import_container(&root, "copy", archive.as_slice(), true).unwrap();
        }
        assert!(!backup.exists());
        assert_eq!(
            fs::read_dir(backup.parent().unwrap()).unwrap().count(),
            BACKUP_LIMIT
        );
        assert_eq!((Provider { root: root.clone() }).containers("").len(), 3);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn updates_commit_atomically_and_read_back() {
        struct SaveDirGuard;
        impl Drop for SaveDirGuard {
            fn drop(&mut self) {
                TEST_SAVE_DIR.with(|slot| *slot.borrow_mut() = None);
            }
        }
        let dir = std::env::temp_dir().join(format!("strata_gamesave_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        TEST_SAVE_DIR.with(|slot| *slot.borrow_mut() = Some(dir.clone()));
        let _guard = SaveDirGuard;
        unsafe {
            let mut prov = std::ptr::null_mut();
            let cfg = c"cfg";
            assert_eq!(
                init_provider(std::ptr::null_mut(), cfg.as_ptr(), false, &mut prov),
                S_OK
            );
            let mut cont = std::ptr::null_mut();
            assert_eq!(create_container(prov, c"slot 1".as_ptr(), &mut cont), S_OK);
            let mut up = std::ptr::null_mut();
            assert_eq!(create_update(cont, c"Slot One".as_ptr(), &mut up), S_OK);
            assert_eq!(
                submit_blob_write(up, c"a".as_ptr(), b"hello".as_ptr(), 5),
                S_OK
            );
            assert_eq!(
                submit_blob_write(up, c"b".as_ptr(), b"xy".as_ptr(), 2),
                S_OK
            );
            // Nothing is visible before the submit.
            let mut seen: Vec<(String, u32)> = Vec::new();
            enumerate_blobs(
                cont,
                (&mut seen as *mut Vec<(String, u32)>).cast(),
                Some(collect),
            );
            assert!(seen.is_empty());
            assert_eq!(submit_update(up), S_OK);
            close_update(up);
            enumerate_blobs(
                cont,
                (&mut seen as *mut Vec<(String, u32)>).cast(),
                Some(collect),
            );
            assert_eq!(seen, [("a".to_string(), 5), ("b".to_string(), 2)]);

            let mut buf = vec![0u8; 256];
            let mut count = 0u32;
            assert_eq!(
                read_blob_data(
                    cont,
                    std::ptr::null(),
                    &mut count,
                    buf.len(),
                    buf.as_mut_ptr().cast()
                ),
                S_OK
            );
            assert_eq!(count, 2);
            let blobs = std::slice::from_raw_parts(buf.as_ptr() as *const Blob, 2);
            assert_eq!(std::slice::from_raw_parts(blobs[0].data, 5), b"hello");
            assert_eq!(cstr(blobs[1].info.name), Some("b"));

            // Read again the other way, into a buffer just as large as the
            // block says its result is, as the title makes it.
            let mut block = [0u64; 16];
            let b: *mut c_void = block.as_mut_ptr().cast();
            assert_eq!(read_blob_data_async(cont, std::ptr::null(), 0, b), S_OK);
            let size = crate::gdk_services::result(b).unwrap().1.len();
            let mut buf = vec![0u64; size.div_ceil(8)];
            let out: *mut Blob = buf.as_mut_ptr().cast();
            let mut count = 0u32;
            assert_eq!(
                read_blob_data_result(b, size - 1, out, &mut count),
                E_GS_PROVIDED_BUFFER_TOO_SMALL
            );
            assert_eq!(read_blob_data_result(b, size, out, &mut count), S_OK);
            assert_eq!(count, 2);
            let blobs = std::slice::from_raw_parts(out, 2);
            assert_eq!(cstr(blobs[0].info.name), Some("a"));
            assert_eq!(std::slice::from_raw_parts(blobs[0].data, 5), b"hello");
            assert_eq!(cstr(blobs[1].info.name), Some("b"));
            assert_eq!(std::slice::from_raw_parts(blobs[1].data, 2), b"xy");

            // A delete applies on submit; the container lists its display name.
            let mut up = std::ptr::null_mut();
            create_update(cont, std::ptr::null(), &mut up);
            submit_blob_delete(up, c"a".as_ptr());
            assert_eq!(submit_update(up), S_OK);
            close_update(up);
            let mut quota = 0;
            assert_eq!(remaining_quota(prov, &mut quota), S_OK);
            assert_eq!(quota, QUOTA_BYTES - 2 - "Slot One".len() as i64);
            close_container(cont);
            assert_eq!(
                delete_container(prov, c"".as_ptr()),
                E_GS_INVALID_CONTAINER_NAME
            );
            assert_eq!(delete_container(prov, c"slot 1".as_ptr()), S_OK);
            assert_eq!(
                delete_container(prov, c"slot 1".as_ptr()),
                E_GS_CONTAINER_NOT_FOUND
            );
            close_provider(prov);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn double_buffered_save_slot_alternates_and_excludes_logs() {
        let dir = std::env::temp_dir().join(format!(
            "strata_double_buf_save_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let slot = DoubleBufferedSaveSlot::new(&dir);
        assert_eq!(slot.active_slot(), 0);
        assert_eq!(
            slot.commit_double_buffered("slot0.sav", b"first-save")
                .unwrap(),
            1
        );
        assert_eq!(slot.active_slot(), 1);
        assert_eq!(
            slot.commit_double_buffered("slot0.sav", b"second-save")
                .unwrap(),
            0
        );
        assert_eq!(slot.active_slot(), 0);
        assert_eq!(
            fs::read(dir.join("~save.0").join("slot0.sav")).unwrap(),
            b"second-save"
        );

        assert!(is_excluded_from_share("SettingsProfileSettings~display"));
        assert!(!is_excluded_from_share("slot0.sav"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_version_blob_validation_falls_back_to_last_complete_version() {
        let root =
            std::env::temp_dir().join(format!("strata_save_blob_val_test_{}", std::process::id()));
        let v1 = root.join("v1");
        let v2 = root.join("v2");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&v1).unwrap();
        fs::create_dir_all(&v2).unwrap();

        // v1 is complete (both blobs present).
        fs::write(v1.join("0"), b"header").unwrap();
        fs::write(v1.join("1"), b"payload").unwrap();
        // v2 is partial (missing blob "1").
        fs::write(v2.join("0"), b"header-v2").unwrap();

        assert!(validate_save_version_blobs(&v1, &["0", "1"]).unwrap());
        assert!(!validate_save_version_blobs(&v2, &["0", "1"]).unwrap());

        let chosen =
            select_latest_complete_save_version(&[v2.clone(), v1.clone()], &["0", "1"]).unwrap();
        assert_eq!(chosen, Some(v1));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn active_snapshot_falls_back_when_new_version_blob_missing() {
        let root = std::env::temp_dir().join(format!(
            "strata_save_manifest_fallback_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let container = root.join("slot1");

        // Commit v1 into snapshot 0.
        let mut writes1 = BTreeMap::new();
        writes1.insert("meta".to_string(), b"v1-meta".to_vec());
        writes1.insert("data".to_string(), b"v1-data".to_vec());
        let u1 = Update {
            dir: container.clone(),
            root: root.clone(),
            display: Some("Slot 1".into()),
            writes: writes1,
            deletes: Vec::new(),
        };
        assert_eq!(u1.commit(), S_OK);

        // Commit v2 into snapshot 1.
        let mut writes2 = BTreeMap::new();
        writes2.insert("meta".to_string(), b"v2-meta".to_vec());
        writes2.insert("data".to_string(), b"v2-data".to_vec());
        let u2 = Update {
            dir: container.clone(),
            root: root.clone(),
            display: None,
            writes: writes2,
            deletes: Vec::new(),
        };
        assert_eq!(u2.commit(), S_OK);

        // Active is now %00save1. Delete one of its blobs to simulate a missing blob.
        let snap1 = container.join(SNAPSHOTS[1]);
        fs::remove_file(snap1.join(encode_name("data"))).unwrap();

        // active_snapshot must detect the missing manifest blob and fall back to %00save0.
        let resolved = active_snapshot(&container).unwrap();
        assert_eq!(resolved, container.join(SNAPSHOTS[0]));
        assert_eq!(
            fs::read(resolved.join(encode_name("data"))).unwrap(),
            b"v1-data"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn save_submission_log_and_disk_full_detection() {
        let line = format_save_submission_log("slot0", 2, 4096, 1, "OK");
        assert!(line.contains("container=slot0"));
        assert!(line.contains("writes=2"));
        assert!(line.contains("bytes=4096"));
        assert!(line.contains("deletes=1"));
        assert!(line.contains("status=OK"));

        let full = io::Error::new(io::ErrorKind::StorageFull, "disk full");
        assert!(is_disk_full_error(&full));
        let other = io::Error::new(io::ErrorKind::NotFound, "missing");
        assert!(!is_disk_full_error(&other));
    }

    #[test]
    fn pls_space_info_follows_quota_usage_and_host_capacity() {
        let gib = 1u64 << 30;
        // Ample host space: the quota bounds availability.
        assert_eq!(
            space_info(gib, gib / 4, Some(100 * gib)),
            SpaceInfo {
                available_free: gib * 3 / 4,
                total_free: 100 * gib,
                used: gib / 4,
                total: gib
            }
        );
        // Nearly full disk caps availability below the remaining quota.
        assert_eq!(space_info(gib, 0, Some(4096)).available_free, 4096);
        assert_eq!(space_info(gib, 0, Some(0)).available_free, 0);
        // Exhausted or exceeded quota reports zero without wrapping.
        assert_eq!(space_info(gib, gib, Some(gib)).available_free, 0);
        let over = space_info(gib, 2 * gib, Some(gib));
        assert_eq!(
            (over.available_free, over.used, over.total),
            (0, 2 * gib, gib)
        );
        // Unavailable host metrics fall back to the quota alone.
        assert_eq!(
            space_info(gib, 10, None),
            SpaceInfo {
                available_free: gib - 10,
                total_free: gib - 10,
                used: 10,
                total: gib
            }
        );
        assert_eq!(std::mem::size_of::<SpaceInfo>(), 32);
    }
}
