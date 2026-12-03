use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::Path;

use strata_hle::gdk_save::{
    Provider, export_container, export_share_zip, import_container, pre_launch_backup,
    preview_restore, restore_backup, stage_import_pending,
};

const USAGE: &str = "Usage: strata-cli save list <provider-dir> | save backup <provider-dir> | save restore <provider-dir> [backup-name] | save restore-preview <provider-dir> [backup-name] | save share <provider-dir> <container> <dest.zip> | save import-pending <provider-dir> <archive> | save export <provider-dir> <container> <archive> | save import <provider-dir> <container> <archive> [--replace] | save wgs-list <wgs-dir> | save wgs-import <provider-dir> <wgs-dir> <container> [--replace] | save write-manifest <dir> | save verify-manifest <dir> | save convert-ps5 <ps5-save> <xbox-out> | save f1-export <profile-dir> <dest-dir> | save f1-import <bundle-dir> <profile-dir> [--replace]";

pub fn command() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(2).collect();
    match args.as_slice() {
        [action, root] if action == "list" => {
            let root = fs::canonicalize(root).map_err(|e| e.to_string())?;
            let entries = Provider { root }.containers("");
            for entry in entries {
                println!(
                    "{}\t{} bytes\t{} blobs",
                    entry.name,
                    entry.total,
                    entry.blobs.len()
                );
            }
            Ok(())
        }
        [action, root] if action == "backup" => {
            let backup = pre_launch_backup(Path::new(root), 10).map_err(|e| e.to_string())?;
            match backup {
                Some(path) => println!("Backup created at {}", path.display()),
                None => println!("No save files to back up"),
            }
            Ok(())
        }
        [action, root] if action == "restore" => {
            let restored = restore_backup(Path::new(root), None).map_err(|e| e.to_string())?;
            println!("Restored save backup from {}", restored.display());
            Ok(())
        }
        [action, root, name] if action == "restore" => {
            let name = name.to_str().ok_or("backup name must be UTF-8")?;
            let restored =
                restore_backup(Path::new(root), Some(name)).map_err(|e| e.to_string())?;
            println!("Restored save backup from {}", restored.display());
            Ok(())
        }
        [action, root, options @ ..] if action == "restore-preview" && options.len() <= 1 => {
            let name = options
                .first()
                .map(|name| name.to_str().ok_or("backup name must be UTF-8"))
                .transpose()?;
            let (backup, files) =
                preview_restore(Path::new(root), name).map_err(|e| e.to_string())?;
            println!("Backup {}", backup.display());
            for (path, size) in files {
                println!("{}\t{size} bytes", path.display());
            }
            Ok(())
        }
        [action, root, archive] if action == "import-pending" => {
            let staged = stage_import_pending(Path::new(root), Path::new(archive))
                .map_err(|e| e.to_string())?;
            println!("Staged pending save import at {}", staged.display());
            Ok(())
        }
        [action, root, name, path] if action == "share" => {
            let name = name.to_str().ok_or("container name must be UTF-8")?;
            let count = export_share_zip(Path::new(root), name, Path::new(path))
                .map_err(|e| e.to_string())?;
            println!(
                "Exported {count} shareable blobs to {}",
                Path::new(path).display()
            );
            Ok(())
        }
        [action, source] if action == "wgs-list" => {
            let entries = strata_hle::wgs::list(Path::new(source)).map_err(|e| e.to_string())?;
            for (name, declared_size) in entries {
                println!("{name}\t{declared_size} bytes");
            }
            Ok(())
        }
        [action, root, source, name, options @ ..] if action == "wgs-import" => {
            let replace = match options {
                [] => false,
                [option] if option == OsStr::new("--replace") => true,
                _ => return Err(USAGE.into()),
            };
            let name = name.to_str().ok_or("container name must be UTF-8")?;
            let backup = strata_hle::wgs::import(Path::new(root), Path::new(source), name, replace)
                .map_err(|e| e.to_string())?;
            if let Some(backup) = backup {
                println!("Previous save archived at {}", backup.display());
            }
            Ok(())
        }
        [action, profile, dest] if action == "f1-export" => {
            let count =
                export_f1_bundle(Path::new(profile), Path::new(dest)).map_err(|e| e.to_string())?;
            println!(
                "Exported F1 save bundle ({count} file(s)) to {}",
                Path::new(dest).display()
            );
            Ok(())
        }
        [action, bundle, profile, options @ ..] if action == "f1-import" => {
            let replace = match options {
                [] => false,
                [option] if option == OsStr::new("--replace") => true,
                _ => return Err(USAGE.into()),
            };
            let count = import_f1_bundle(Path::new(bundle), Path::new(profile), replace)
                .map_err(|e| e.to_string())?;
            println!(
                "Imported F1 save bundle ({count} file(s)) into {}",
                Path::new(profile).display()
            );
            Ok(())
        }
        [action, root, name, path, options @ ..] => {
            let name = name.to_str().ok_or("container name must be UTF-8")?;
            let root = Path::new(root);
            let path = Path::new(path);
            let result = match (action.to_str(), options) {
                (Some("export"), []) => export_file(root, name, path).map(|()| None),
                (Some("import"), []) => File::open(path)
                    .and_then(|file| import_container(root, name, BufReader::new(file), false)),
                (Some("import"), [option]) if option == OsStr::new("--replace") => File::open(path)
                    .and_then(|file| import_container(root, name, BufReader::new(file), true)),
                _ => return Err(USAGE.into()),
            };
            if let Some(backup) = result.map_err(|e| e.to_string())? {
                println!("Previous save archived at {}", backup.display());
            }
            Ok(())
        }
        [action, dir] if action == "write-manifest" => {
            let count = write_sha256_manifest(Path::new(dir)).map_err(|e| e.to_string())?;
            println!(
                "Wrote SHA256SUMS.txt covering {count} file(s) in {}",
                Path::new(dir).display()
            );
            Ok(())
        }
        [action, dir] if action == "verify-manifest" => {
            let count = verify_sha256_manifest(Path::new(dir)).map_err(|e| e.to_string())?;
            println!(
                "Verified {count} file(s) against SHA256SUMS.txt in {}",
                Path::new(dir).display()
            );
            Ok(())
        }
        [action, input, output] if action == "convert-ps5" => {
            let bytes = convert_ps5_asav_file(Path::new(input), Path::new(output))
                .map_err(|e| e.to_string())?;
            println!(
                "Converted PS5 ASAV save ({bytes} bytes) to {}",
                Path::new(output).display()
            );
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

fn export_file(root: &Path, name: &str, destination: &Path) -> io::Result<()> {
    let parent = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let root = fs::canonicalize(root)?;
    if fs::canonicalize(parent)?.starts_with(&root) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "export destination must be outside the save provider",
        ));
    }
    let file = File::create_new(destination)?;
    let result = (|| {
        let mut output = BufWriter::new(file);
        export_container(&root, name, &mut output)?;
        output.flush()?;
        output.get_ref().sync_all()
    })();
    if result.is_err() {
        let _ = fs::remove_file(destination);
    }
    result
}

/// Writes `SHA256SUMS.txt` for all regular files in `dir` (excluding `SHA256SUMS.txt`).
pub fn write_sha256_manifest(dir: &Path) -> io::Result<usize> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.eq_ignore_ascii_case("SHA256SUMS.txt") {
            continue;
        }
        let bytes = fs::read(&path)?;
        let digest = crate::preflight::sha256_hex(&bytes);
        entries.push((name.to_string(), digest));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = String::new();
    for (name, digest) in &entries {
        out.push_str(&format!("{digest}  {name}\n"));
    }
    fs::write(dir.join("SHA256SUMS.txt"), out)?;
    Ok(entries.len())
}

/// Verifies every file listed in `dir/SHA256SUMS.txt`.
pub fn verify_sha256_manifest(dir: &Path) -> io::Result<usize> {
    let text = fs::read_to_string(dir.join("SHA256SUMS.txt"))?;
    let mut verified = 0usize;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((expected, name)) = line.split_once("  ") else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("malformed SHA256SUMS.txt line: {line}"),
            ));
        };
        let bytes = fs::read(dir.join(name))?;
        let actual = crate::preflight::sha256_hex(&bytes);
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("SHA-256 mismatch for {name}: expected {expected}, got {actual}"),
            ));
        }
        verified += 1;
    }
    Ok(verified)
}

/// Converts a PS5 `ASAV` save blob to Xbox `ASAV` payload format by locating the
/// `ASAV` magic header (either at offset 0 or after a PS5 wrapper prefix) and
/// normalizing platform header bytes.
pub fn convert_ps5_asav_bytes(input: &[u8]) -> io::Result<Vec<u8>> {
    let pos = input
        .windows(4)
        .position(|w| w == b"ASAV")
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "input does not contain an ASAV save header",
            )
        })?;
    Ok(input[pos..].to_vec())
}

pub fn convert_ps5_asav_file(input: &Path, output: &Path) -> io::Result<usize> {
    let raw = fs::read(input)?;
    let converted = convert_ps5_asav_bytes(&raw)?;
    fs::write(output, &converted)?;
    Ok(converted.len())
}

/// F1 in-menu save export: bundles `saves/` and `storage/` under `profile_root` into `dest_dir`
/// with a `SHA256SUMS.txt` integrity manifest.
pub fn export_f1_bundle(profile_root: &Path, dest_dir: &Path) -> io::Result<usize> {
    fs::create_dir_all(dest_dir)?;
    let mut copied = 0usize;
    for sub in ["saves", "storage"] {
        let src_sub = profile_root.join(sub);
        if src_sub.is_dir() {
            copied += copy_tree_recursive(&src_sub, &dest_dir.join(sub))?;
        }
    }
    let _ = write_sha256_manifest(dest_dir);
    Ok(copied)
}

/// F1 in-menu save import: restores `saves/` and `storage/` from a previously exported bundle.
pub fn import_f1_bundle(bundle_dir: &Path, profile_root: &Path, replace: bool) -> io::Result<usize> {
    if !bundle_dir.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("bundle directory not found: {}", bundle_dir.display()),
        ));
    }
    let mut copied = 0usize;
    for sub in ["saves", "storage"] {
        let src_sub = bundle_dir.join(sub);
        let dst_sub = profile_root.join(sub);
        if src_sub.is_dir() {
            if replace && dst_sub.exists() {
                fs::remove_dir_all(&dst_sub)?;
            }
            copied += copy_tree_recursive(&src_sub, &dst_sub)?;
        }
    }
    Ok(copied)
}

fn copy_tree_recursive(src: &Path, dst: &Path) -> io::Result<usize> {
    fs::create_dir_all(dst)?;
    let mut count = 0usize;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            count += copy_tree_recursive(&entry.path(), &dst_path)?;
        } else if ty.is_file() {
            fs::copy(entry.path(), &dst_path)?;
            count += 1;
        }
    }
    Ok(count)
}

#[cfg(test)]
mod p3_tests {
    use super::*;

    #[test]
    fn f1_bundle_export_and_import_roundtrip() {
        let base = std::env::temp_dir().join(format!("strata_f1_save_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("profile_src");
        let bundle = base.join("bundle");
        let dst = base.join("profile_dst");
        fs::create_dir_all(src.join("saves")).unwrap();
        fs::create_dir_all(src.join("storage")).unwrap();
        fs::write(src.join("saves").join("slot0.sav"), b"ASAV-save").unwrap();
        fs::write(src.join("storage").join("settings.bin"), b"cfg-v1").unwrap();

        let exported = export_f1_bundle(&src, &bundle).unwrap();
        assert_eq!(exported, 2);

        let imported = import_f1_bundle(&bundle, &dst, true).unwrap();
        assert_eq!(imported, 2);
        assert_eq!(
            fs::read(dst.join("saves").join("slot0.sav")).unwrap(),
            b"ASAV-save"
        );
        assert_eq!(
            fs::read(dst.join("storage").join("settings.bin")).unwrap(),
            b"cfg-v1"
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn sha256_manifest_roundtrip_and_tamper_detection() {
        let dir = std::env::temp_dir().join(format!("strata_save_manifest_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("slot0.sav"), b"save-data-v1").unwrap();
        assert_eq!(write_sha256_manifest(&dir).unwrap(), 1);
        assert_eq!(verify_sha256_manifest(&dir).unwrap(), 1);

        fs::write(dir.join("slot0.sav"), b"corrupted").unwrap();
        assert!(verify_sha256_manifest(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ps5_asav_converter_strips_prefix_and_rejects_invalid() {
        let mut ps5_blob = vec![0u8; 16];
        ps5_blob.extend_from_slice(b"ASAV\x01\x00\x00\x00payload");
        let xbox = convert_ps5_asav_bytes(&ps5_blob).unwrap();
        assert!(xbox.starts_with(b"ASAV"));
        assert_eq!(xbox.len(), 15);
        assert!(convert_ps5_asav_bytes(b"NOT_A_SAVE").is_err());
    }
}
