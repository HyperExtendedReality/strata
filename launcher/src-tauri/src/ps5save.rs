//! PS5 save importer and save export/import helpers (Item #60).

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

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
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed to create destination {}: {e}", dest_dir.display()))?;

    let mut files_copied = 0usize;
    let mut total_bytes = 0u64;
    let entries = fs::read_dir(source_dir)
        .map_err(|e| format!("Failed to read {}: {e}", source_dir.display()))?;

    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        // Skip PS5 system metadata directory when importing raw save payloads.
        if path.is_dir() && name_str.eq_ignore_ascii_case("sce_sys") {
            continue;
        }
        if path.is_file() {
            let target = dest_dir.join(&name);
            let bytes = fs::copy(&path, &target)
                .map_err(|e| format!("Failed to copy {}: {e}", path.display()))?;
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
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed to create destination {}: {e}", dest_dir.display()))?;

    let mut stack: Vec<(PathBuf, PathBuf)> =
        vec![(source_dir.to_path_buf(), dest_dir.to_path_buf())];
    let mut files_copied = 0usize;
    let mut total_bytes = 0u64;

    while let Some((src, dst)) = stack.pop() {
        fs::create_dir_all(&dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
        for entry in fs::read_dir(&src).map_err(|e| e.to_string())?.flatten() {
            let p = entry.path();
            let target = dst.join(entry.file_name());
            if p.is_dir() {
                stack.push((p, target));
            } else if p.is_file() {
                total_bytes += fs::copy(&p, &target).map_err(|e| e.to_string())?;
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
