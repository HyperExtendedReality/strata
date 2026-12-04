//! PS5 save importer and save export/import helpers (Item #60).

use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TRANSFER_ID: AtomicU64 = AtomicU64::new(0);

// Stage each replacement on the destination filesystem. An interrupted copy
// must not truncate an existing save; a failed rename restores the old file.
// If a process terminates between renames, the old file remains in the staging
// directory so it can be recovered manually.
fn copy_payload(source: &Path, target: &Path) -> Result<u64, String> {
    reject_link(target)?;
    let parent = target.parent().ok_or("save target has no parent")?;
    let staging = loop {
        let id = TRANSFER_ID.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".strata-save-{}-{id}", std::process::id()));
        match fs::create_dir(&candidate) {
            Ok(()) => break candidate,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create save staging directory: {e}")),
        }
    };
    let staged = staging.join("new");
    let backup = staging.join("previous");
    let result = (|| {
        let bytes = fs::copy(source, &staged)
            .map_err(|e| format!("stage {}: {e}", source.display()))?;
        reject_link(target)?;
        let exists = match fs::symlink_metadata(target) {
            Ok(metadata) if metadata.is_file() => true,
            Ok(_) => return Err(format!("save target is not a file: {}", target.display())),
            Err(e) if e.kind() == io::ErrorKind::NotFound => false,
            Err(e) => return Err(format!("inspect {}: {e}", target.display())),
        };
        if exists {
            fs::rename(target, &backup)
                .map_err(|e| format!("backup {}: {e}", target.display()))?;
        }
        if let Err(e) = fs::rename(&staged, target) {
            if exists {
                if let Err(restore) = fs::rename(&backup, target) {
                    return Err(format!("install {}: {e}; restore failed: {restore}; previous save retained at {}", target.display(), backup.display()));
                }
            }
            return Err(format!("install {}: {e}", target.display()));
        }
        Ok(bytes)
    })();
    // Never delete the only remaining copy if restoration failed.
    if !backup.exists() || result.is_ok() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

// Resolve both roots before enumerating: copying into the source would otherwise
// recursively discover our own output (and copying onto itself truncates data).
fn prepare_roots(source: &Path, destination: &Path) -> Result<(), String> {
    let src = fs::canonicalize(source)
        .map_err(|e| format!("resolve source {}: {e}", source.display()))?;
    // Check the nearest existing ancestor before creating anything. Otherwise a
    // rejected export inside the source still leaves a directory in the save.
    let mut ancestor = destination;
    loop {
        match fs::canonicalize(ancestor) {
            Ok(existing) => {
                if existing.starts_with(&src) {
                    return Err("source and destination directories must not overlap".into());
                }
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                ancestor = ancestor.parent().filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
            }
            Err(e) => return Err(format!("resolve destination {}: {e}", ancestor.display())),
        }
    }
    fs::create_dir_all(destination)
        .map_err(|e| format!("create destination {}: {e}", destination.display()))?;
    let dst = fs::canonicalize(destination)
        .map_err(|e| format!("resolve destination {}: {e}", destination.display()))?;
    if dst.starts_with(&src) || src.starts_with(&dst) {
        return Err("source and destination directories must not overlap".into());
    }
    Ok(())
}

fn reject_link(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(format!("refusing symlink {}", path.display()))
        }
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("inspect {}: {e}", path.display())),
    }
}

/// Summary of an imported or exported save operation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SaveTransferReport {
    pub files_copied: usize,
    pub total_bytes: u64,
    pub destination: String,
    pub source_format: String,
}

/// Inspect a candidate PS5 decrypted save directory (typically containing `sce_sys/` or `.sav`/payload blobs)
/// and copy valid payload files into Strata's save container directory.
pub fn import_ps5_save(source_dir: &Path, dest_dir: &Path) -> Result<SaveTransferReport, String> {
    if !source_dir.is_dir() {
        return Err(format!(
            "PS5 save source directory does not exist: {}",
            source_dir.display()
        ));
    }
    prepare_roots(source_dir, dest_dir)?;

    let mut files_copied = 0usize;
    let mut total_bytes = 0u64;
    let entries = fs::read_dir(source_dir)
        .map_err(|e| format!("Failed to read {}: {e}", source_dir.display()))?;

    for entry in entries {
        let entry = entry.map_err(|e| format!("read {}: {e}", source_dir.display()))?;
        let path = entry.path();
        reject_link(&path)?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        // Skip PS5 system metadata directory when importing raw save payloads.
        if path.is_dir() && name_str.eq_ignore_ascii_case("sce_sys") {
            continue;
        }
        if path.is_file() {
            let target = dest_dir.join(&name);
            reject_link(&target)?;
            let bytes = copy_payload(&path, &target)?;
            files_copied += 1;
            total_bytes += bytes;
        }
    }

    if files_copied == 0 {
        return Err(
            "No decrypted PS5 save payload files were found in the selected folder.".into(),
        );
    }

    Ok(SaveTransferReport {
        files_copied,
        total_bytes,
        destination: dest_dir.to_string_lossy().into_owned(),
        source_format: "ps5-decrypted".into(),
    })
}

/// Export or import a Strata save folder cleanly between `source_dir` and `dest_dir`.
pub fn transfer_save_folder(
    source_dir: &Path,
    dest_dir: &Path,
    source_format: &str,
) -> Result<SaveTransferReport, String> {
    if !source_dir.is_dir() {
        return Err(format!(
            "Source directory not found: {}",
            source_dir.display()
        ));
    }
    prepare_roots(source_dir, dest_dir)?;

    let mut stack: Vec<(PathBuf, PathBuf)> =
        vec![(source_dir.to_path_buf(), dest_dir.to_path_buf())];
    let mut files_copied = 0usize;
    let mut total_bytes = 0u64;

    while let Some((src, dst)) = stack.pop() {
        reject_link(&src)?;
        reject_link(&dst)?;
        fs::create_dir_all(&dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
        for entry in fs::read_dir(&src).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| format!("read {}: {e}", src.display()))?;
            let p = entry.path();
            let target = dst.join(entry.file_name());
            reject_link(&p)?;
            reject_link(&target)?;
            if p.is_dir() {
                stack.push((p, target));
            } else if p.is_file() {
                total_bytes += copy_payload(&p, &target)?;
                files_copied += 1;
            }
        }
    }

    Ok(SaveTransferReport {
        files_copied,
        total_bytes,
        destination: dest_dir.to_string_lossy().into_owned(),
        source_format: source_format.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_copy_preserves_existing_save_on_failure_and_cleans_up() {
        let base = std::env::temp_dir().join(format!("strata_save_stage_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let target = base.join("slot.sav");
        fs::write(&target, b"old save").unwrap();
        assert!(copy_payload(&base.join("missing"), &target).is_err());
        assert_eq!(fs::read(&target).unwrap(), b"old save");
        let source = base.join("incoming");
        fs::write(&source, b"new save").unwrap();
        assert_eq!(copy_payload(&source, &target).unwrap(), 8);
        assert_eq!(fs::read(&target).unwrap(), b"new save");
        assert_eq!(fs::read_dir(&base).unwrap().count(), 2);
        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn rejects_overlapping_roots_without_touching_save() {
        let base = std::env::temp_dir().join(format!("strata_save_overlap_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        fs::write(base.join("slot.sav"), b"original").unwrap();
        assert!(transfer_save_folder(&base, &base, "strata").is_err());
        assert!(transfer_save_folder(&base, &base.join("export"), "strata").is_err());
        assert_eq!(fs::read(base.join("slot.sav")).unwrap(), b"original");
        assert!(!base.join("export").exists());
        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn nested_transfer_preserves_existing_unrelated_files() {
        let base = std::env::temp_dir().join(format!("strata_save_nested_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("source");
        let dst = base.join("destination");
        fs::create_dir_all(src.join("profile")).unwrap();
        fs::create_dir_all(dst.join("profile")).unwrap();
        fs::write(src.join("profile/slot.sav"), b"new").unwrap();
        fs::write(dst.join("profile/slot.sav"), b"old").unwrap();
        fs::write(dst.join("unrelated"), b"keep").unwrap();
        let report = transfer_save_folder(&src, &dst, "strata").unwrap();
        assert_eq!((report.files_copied, report.total_bytes), (1, 3));
        assert_eq!(fs::read(dst.join("profile/slot.sav")).unwrap(), b"new");
        assert_eq!(fs::read(dst.join("unrelated")).unwrap(), b"keep");
        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn incompatible_target_does_not_destroy_destination() {
        let base = std::env::temp_dir().join(format!("strata_save_conflict_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("source");
        let dst = base.join("destination");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(dst.join("slot.sav")).unwrap();
        fs::write(src.join("slot.sav"), b"new").unwrap();
        fs::write(dst.join("slot.sav/keep"), b"original").unwrap();
        assert!(transfer_save_folder(&src, &dst, "strata").is_err());
        assert_eq!(fs::read(dst.join("slot.sav/keep")).unwrap(), b"original");
        assert_eq!(fs::read_dir(&dst).unwrap().count(), 1);
        let _ = fs::remove_dir_all(base);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinked_payloads_and_targets() {
        use std::os::unix::fs::symlink;
        let base = std::env::temp_dir().join(format!("strata_save_links_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("src");
        let dst = base.join("dst");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&dst).unwrap();
        fs::write(base.join("outside"), b"keep").unwrap();
        symlink(base.join("outside"), src.join("slot")).unwrap();
        assert!(transfer_save_folder(&src, &dst, "strata").is_err());
        fs::remove_file(src.join("slot")).unwrap();
        fs::write(src.join("slot"), b"new").unwrap();
        symlink(base.join("outside"), dst.join("slot")).unwrap();
        assert!(transfer_save_folder(&src, &dst, "strata").is_err());
        assert_eq!(fs::read(base.join("outside")).unwrap(), b"keep");
        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn import_ps5_save_skips_sce_sys_and_copies_payloads() {
        let base = std::env::temp_dir().join(format!("strata_ps5save_{}", std::process::id()));
        let src = base.join("src");
        let dst = base.join("dst");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(src.join("sce_sys")).unwrap();
        fs::write(src.join("sce_sys/param.json"), b"{}").unwrap();
        fs::write(src.join("slot0.sav"), b"SAVE_PAYLOAD_BYTES").unwrap();

        let report = import_ps5_save(&src, &dst).unwrap();
        assert_eq!(report.files_copied, 1);
        assert_eq!(report.total_bytes, 18);
        assert!(dst.join("slot0.sav").exists());
        assert!(!dst.join("sce_sys").exists());

        let _ = fs::remove_dir_all(&base);
    }
}
