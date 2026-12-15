use std::fs;
use std::path::{Path, PathBuf};

fn env_truthy(key: &str) -> bool {
    std::env::var(key)
        .map(|v| {
            matches!(
                v.trim(),
                "1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES"
            )
        })
        .unwrap_or(false)
}

fn read_git_short_head() -> String {
    let git_dir = Path::new("../../.git");
    let head_path = git_dir.join("HEAD");
    if !head_path.is_file() {
        return "nogit".to_string();
    }
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    let Ok(head) = fs::read_to_string(&head_path) else {
        return "nogit".to_string();
    };
    let trimmed = head.trim();
    let commit = if let Some(rel_ref) = trimmed.strip_prefix("ref:") {
        let rel_ref = rel_ref.trim();
        let ref_path = git_dir.join(rel_ref);
        if ref_path.is_file() {
            println!("cargo:rerun-if-changed=../../.git/{rel_ref}");
        }
        fs::read_to_string(&ref_path)
            .ok()
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| rel_ref.replace('/', "_"))
    } else {
        trimmed.to_string()
    };
    commit.chars().take(12).collect()
}

fn resolve_strata_appdata_root() -> Option<PathBuf> {
    if let Ok(home) = std::env::var("STRATA_HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    #[cfg(windows)]
    {
        std::env::var_os("LOCALAPPDATA").map(|base| PathBuf::from(base).join("Strata"))
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".local").join("share").join("Strata"))
    }
}

fn clean_stale_appdata(root: &Path, fingerprint: &str, force: bool) {
    if !root.is_dir() {
        return;
    }
    let stamp_path = root.join(".build-stamp");
    if !force
        && fs::read_to_string(&stamp_path)
            .ok()
            .is_some_and(|s| s.trim() == fingerprint)
    {
        return;
    }

    let mut failed = 0usize;
    let remove_dir = |path: &Path, failed: &mut usize| {
        if path.exists() && fs::remove_dir_all(path).is_err() {
            *failed += 1;
        }
    };
    let remove_file = |path: &Path, failed: &mut usize| {
        if path.is_file() && fs::remove_file(path).is_err() {
            *failed += 1;
        }
    };

    if force {
        for cache_name in ["Cache", "cache"] {
            let cache_root = root.join(cache_name);
            if !cache_root.is_dir() {
                continue;
            }
            for sub in [
                "shaders",
                "pipelines",
                "prepared",
                "images",
                "dxil",
                "warm",
                "dstorage",
            ] {
                remove_dir(&cache_root.join(sub), &mut failed);
            }
            for marker in [
                "last-build.txt",
                "translator-version.txt",
                "prebuild-inflight.txt",
            ] {
                remove_file(&cache_root.join(marker), &mut failed);
            }
        }
        remove_dir(&root.join("driver-cache"), &mut failed);
    } else {
        for cache_name in ["Cache", "cache"] {
            remove_file(
                &root.join(cache_name).join("prebuild-inflight.txt"),
                &mut failed,
            );
        }
    }

    remove_dir(&root.join("Overlay"), &mut failed);

    // Clean only per-title T: temp scratch; never touch Data/*/saves, saves/, Launcher/, or presets/.
    let data_root = root.join("Data");
    if let Ok(entries) = fs::read_dir(&data_root) {
        for entry in entries.flatten() {
            let temp_dir = entry.path().join("temp");
            if temp_dir.is_dir() {
                remove_dir(&temp_dir, &mut failed);
            }
        }
    }

    let _ = fs::write(&stamp_path, format!("{fingerprint}\n"));
    if failed > 0 {
        println!(
            "cargo:warning=strata build autoclean skipped {failed} locked/inaccessible AppData path(s) under {}",
            root.display()
        );
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=STRATA_NO_BUILD_CLEAN");
    println!("cargo:rerun-if-env-changed=STRATA_FORCE_BUILD_CLEAN");
    println!("cargo:rerun-if-env-changed=STRATA_HOME");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os == "windows" && target_env == "msvc" {
        // Keep host VA below 40-bit console address ceilings by disabling high-entropy ASLR.
        println!("cargo:rustc-link-arg=/HIGHENTROPYVA:NO");
    }

    let pkg_version = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".into());
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "debug".into());
    let head = read_git_short_head();
    let fingerprint = format!("{pkg_version}-{profile}-{head}");
    println!("cargo:rustc-env=STRATA_BUILD_FINGERPRINT={fingerprint}");

    if !env_truthy("STRATA_NO_BUILD_CLEAN") {
        let force = env_truthy("STRATA_FORCE_BUILD_CLEAN");
        if let Some(root) = resolve_strata_appdata_root() {
            clean_stale_appdata(&root, &fingerprint, force);
        }
    }
}
