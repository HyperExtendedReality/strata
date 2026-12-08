//! Relocatable `STRATA_HOME` directory resolution and
//! `STRATA_UI_PLANE` / `STRATA_UI_VIEWBOX` resolution overrides.

#![allow(dead_code)]

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Relocatable home directory override (`STRATA_HOME`).
pub const STRATA_HOME_ENV: &str = "STRATA_HOME";
/// UI plane resolution override (`STRATA_UI_PLANE=2560x1440`).
pub const UI_PLANE_ENV: &str = "STRATA_UI_PLANE";
/// UI viewbox override (`STRATA_UI_VIEWBOX=x,y,w,h` in pixels).
pub const UI_VIEWBOX_ENV: &str = "STRATA_UI_VIEWBOX";

/// Resolved relocatable directory layout rooted at `STRATA_HOME`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataHomeLayout {
    pub root: PathBuf,
    pub cache_dir: PathBuf,
    pub driver_cache_dir: PathBuf,
    pub saves_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub presets_dir: PathBuf,
    pub sdk_dir: PathBuf,
}

impl StrataHomeLayout {
    pub fn from_root(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        Self {
            cache_dir: root.join("cache"),
            driver_cache_dir: root.join("driver-cache"),
            saves_dir: root.join("saves"),
            logs_dir: root.join("logs"),
            presets_dir: root.join("presets"),
            sdk_dir: root.join("sdk"),
            root,
        }
    }

    pub fn vendor_sdk_dir(&self, vendor: &str) -> PathBuf {
        self.sdk_dir.join(vendor)
    }

    /// Resolves `STRATA_HOME` if set, otherwise falls back to OS user data directory.
    pub fn resolve() -> Self {
        if let Ok(home) = std::env::var(STRATA_HOME_ENV) {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Self::from_root(PathBuf::from(trimmed));
            }
        }
        let base = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share"))
            })
            .unwrap_or_else(std::env::temp_dir);
        Self::from_root(base.join("Strata"))
    }
}

/// Parsed `STRATA_UI_PLANE` + `STRATA_UI_VIEWBOX` configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiPlaneConfig {
    pub plane_width: u32,
    pub plane_height: u32,
    pub viewbox: Option<(i32, i32, u32, u32)>,
}

impl Default for UiPlaneConfig {
    fn default() -> Self {
        Self {
            plane_width: 2560,
            plane_height: 1440,
            viewbox: None,
        }
    }
}

impl UiPlaneConfig {
    pub fn parse_plane(raw: &str) -> Result<(u32, u32), String> {
        let lower = raw.trim().to_ascii_lowercase();
        let (w_s, h_s) = lower
            .split_once('x')
            .ok_or_else(|| format!("invalid STRATA_UI_PLANE '{raw}': expected WxH"))?;
        let w = w_s
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid width in STRATA_UI_PLANE '{raw}'"))?;
        let h = h_s
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid height in STRATA_UI_PLANE '{raw}'"))?;
        if w < 320 || h < 200 || w > 16384 || h > 16384 {
            return Err(format!("STRATA_UI_PLANE out of range: {w}x{h}"));
        }
        Ok((w, h))
    }

    pub fn parse_viewbox(raw: &str) -> Result<(i32, i32, u32, u32), String> {
        let parts: Vec<&str> = raw.split(',').map(|s| s.trim()).collect();
        if parts.len() != 4 {
            return Err(format!(
                "invalid STRATA_UI_VIEWBOX '{raw}': expected x,y,w,h"
            ));
        }
        let x = parts[0]
            .parse::<i32>()
            .map_err(|_| format!("invalid x in STRATA_UI_VIEWBOX '{raw}'"))?;
        let y = parts[1]
            .parse::<i32>()
            .map_err(|_| format!("invalid y in STRATA_UI_VIEWBOX '{raw}'"))?;
        let w = parts[2]
            .parse::<u32>()
            .map_err(|_| format!("invalid w in STRATA_UI_VIEWBOX '{raw}'"))?;
        let h = parts[3]
            .parse::<u32>()
            .map_err(|_| format!("invalid h in STRATA_UI_VIEWBOX '{raw}'"))?;
        if w == 0 || h == 0 {
            return Err("STRATA_UI_VIEWBOX width and height must be > 0".to_string());
        }
        Ok((x, y, w, h))
    }

    pub fn from_env() -> Result<Self, String> {
        let mut cfg = Self::default();
        if let Ok(plane) = std::env::var(UI_PLANE_ENV) {
            if !plane.trim().is_empty() {
                let (w, h) = Self::parse_plane(&plane)?;
                cfg.plane_width = w;
                cfg.plane_height = h;
            }
        }
        if let Ok(vb) = std::env::var(UI_VIEWBOX_ENV) {
            if !vb.trim().is_empty() {
                cfg.viewbox = Some(Self::parse_viewbox(&vb)?);
            }
        }
        Ok(cfg)
    }
}

/// Scans `crates/` for `"STRATA_[A-Z0-9_]+"` literals and verifies every one is documented in `docs/switches.md`.
pub fn find_undocumented_switches(repo_root: &Path) -> Result<Vec<String>, String> {
    let crates_dir = repo_root.join("crates");
    let doc_path = repo_root.join("docs").join("switches.md");
    let doc_text = std::fs::read_to_string(&doc_path)
        .map_err(|e| format!("failed to read {}: {e}", doc_path.display()))?;

    let mut documented = std::collections::BTreeSet::new();
    let bytes = doc_text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            if let Some(end) = doc_text[i + 1..].find('`') {
                let token = &doc_text[i + 1..i + 1 + end];
                if is_strata_switch_token(token) {
                    documented.insert(token.to_string());
                }
                i += end + 2;
                continue;
            }
        }
        i += 1;
    }

    let mut in_code = std::collections::BTreeSet::new();
    collect_rs_switches(&crates_dir, &mut in_code)?;

    let missing: Vec<String> = in_code.difference(&documented).cloned().collect();
    Ok(missing)
}

fn is_strata_switch_token(s: &str) -> bool {
    s.starts_with("STRATA_")
        && s.len() > 7
        && s.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

fn collect_rs_switches(
    dir: &Path,
    out: &mut std::collections::BTreeSet<String>,
) -> Result<(), String> {
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("failed to read dir {}: {e}", dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_switches(&path, out)?;
        } else if path.extension().is_some_and(|e| e == "rs") {
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let bytes = text.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i] == b'"' {
                    if let Some(end) = text[i + 1..].find('"') {
                        let token = &text[i + 1..i + 1 + end];
                        if is_strata_switch_token(token) {
                            out.insert(token.to_string());
                        }
                        i += end + 2;
                        continue;
                    }
                }
                i += 1;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strata_home_layout_derives_expected_subdirs() {
        let layout = StrataHomeLayout::from_root("C:/Portable/StrataHome");
        assert!(layout.cache_dir.ends_with("cache"));
        assert!(layout.driver_cache_dir.ends_with("driver-cache"));
        assert!(layout.saves_dir.ends_with("saves"));
        assert!(layout.logs_dir.ends_with("logs"));
        assert!(layout.presets_dir.ends_with("presets"));
    }

    #[test]
    fn ui_plane_and_viewbox_parse_and_validate() {
        assert_eq!(
            UiPlaneConfig::parse_plane("2560x1440").unwrap(),
            (2560, 1440)
        );
        assert!(UiPlaneConfig::parse_plane("100x100").is_err());
        assert_eq!(
            UiPlaneConfig::parse_viewbox("120,0,1680,1080").unwrap(),
            (120, 0, 1680, 1080)
        );
        assert!(UiPlaneConfig::parse_viewbox("0,0,0,1080").is_err());
    }

    #[test]
    fn all_code_strata_switches_are_documented_in_switches_md() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir
            .parent()
            .and_then(|p| p.parent())
            .expect("repo root");
        let missing = find_undocumented_switches(repo_root).expect("scan switches");
        assert!(
            missing.is_empty(),
            "Undocumented STRATA_* switches found in crates/: {missing:?}"
        );
    }
}
