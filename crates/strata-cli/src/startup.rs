//! Startup-stage validation for `run`: every check returns an actionable
//! message naming the stage and the offending value, so a bad command line
//! fails before the loader maps anything.

use std::path::{Path, PathBuf};

/// Stage 1: the title executable must exist and be a regular file.
pub fn validate_target(path: &Path) -> Result<(), String> {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() => Ok(()),
        Ok(_) => Err(format!(
            "[target] '{}' is not a file; pass the title executable, not a directory",
            path.display()
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(format!(
            "[target] '{}' does not exist; check the path to the title executable",
            path.display()
        )),
        Err(e) => Err(format!("[target] cannot access '{}': {e}", path.display())),
    }
}

/// Stage 2: parses `--mount D=C:/folder` into a drive letter and host root.
/// The drive must be a single ASCII letter and the root an existing directory.
pub fn parse_mount_spec(spec: &str) -> Result<(char, PathBuf), String> {
    let (drive, root) = spec
        .split_once('=')
        .ok_or_else(|| format!("[mount] '{spec}' must look like D=C:/folder"))?;
    let mut chars = drive.chars();
    let letter = match (chars.next(), chars.next()) {
        (Some(c), None) if c.is_ascii_alphabetic() => c.to_ascii_uppercase(),
        _ => {
            return Err(format!(
                "[mount] drive '{drive}' must be a single letter A-Z (in '{spec}')"
            ));
        }
    };
    if root.is_empty() {
        return Err(format!("[mount] drive {letter} has an empty host folder"));
    }
    let root = PathBuf::from(root);
    if !root.is_dir() {
        return Err(format!(
            "[mount] host folder '{}' for drive {letter} is not an existing directory",
            root.display()
        ));
    }
    Ok((letter, root))
}

/// Validates an option that must name an existing directory.
pub fn validate_dir(option: &str, path: &Path) -> Result<(), String> {
    if path.is_dir() {
        Ok(())
    } else {
        Err(format!(
            "[config] {option} '{}' is not an existing directory",
            path.display()
        ))
    }
}

/// Validates an option that must name an existing regular file.
pub fn validate_file(option: &str, path: &Path) -> Result<(), String> {
    if path.is_file() {
        Ok(())
    } else {
        Err(format!(
            "[config] {option} '{}' is not an existing file",
            path.display()
        ))
    }
}

/// Rejects two `--mount` entries claiming the same drive.
pub fn check_duplicate_mounts(mounts: &[(char, PathBuf)]) -> Result<(), String> {
    for (i, (drive, _)) in mounts.iter().enumerate() {
        if mounts[..i]
            .iter()
            .any(|(d, _)| d.eq_ignore_ascii_case(drive))
        {
            return Err(format!("[mount] drive {drive} is mounted more than once"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("strata-startup-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn target_missing_directory_and_file() {
        let dir = temp_dir("target");
        assert!(
            validate_target(&dir.join("nope.exe"))
                .unwrap_err()
                .contains("does not exist")
        );
        assert!(validate_target(&dir).unwrap_err().contains("not a file"));
        let exe = dir.join("t.exe");
        std::fs::write(&exe, b"MZ").unwrap();
        assert!(validate_target(&exe).is_ok());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn mount_spec_validation() {
        let dir = temp_dir("mount");
        let spec = format!("d={}", dir.display());
        let (drive, root) = parse_mount_spec(&spec).unwrap();
        assert_eq!(drive, 'D');
        assert_eq!(root, dir);
        assert!(parse_mount_spec("no-equals").is_err());
        assert!(parse_mount_spec(&format!("DD={}", dir.display())).is_err());
        assert!(parse_mount_spec(&format!("1={}", dir.display())).is_err());
        assert!(parse_mount_spec("D=").is_err());
        assert!(parse_mount_spec(&format!("D={}", dir.join("missing").display())).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn duplicate_mounts_are_rejected() {
        let a = vec![('D', PathBuf::from("x")), ('d', PathBuf::from("y"))];
        assert!(check_duplicate_mounts(&a).is_err());
        let b = vec![('D', PathBuf::from("x")), ('E', PathBuf::from("y"))];
        assert!(check_duplicate_mounts(&b).is_ok());
    }

    #[test]
    fn dir_and_file_options() {
        let dir = temp_dir("opts");
        assert!(validate_dir("--search-dir", &dir).is_ok());
        assert!(validate_dir("--search-dir", &dir.join("x")).is_err());
        assert!(validate_file("--keys-file", &dir).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
