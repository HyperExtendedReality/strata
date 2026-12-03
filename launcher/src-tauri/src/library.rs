use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameBuild {
    pub id: String,
    pub title: String,
    pub folder_path: String,
    pub exe_path: String,
    pub candidate_exes: Vec<String>,
    pub added_at: u64,
    pub last_played_at: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LauncherSettings {
    // Graphics
    pub gpu_adapter: String,
    pub output_resolution: String,
    pub vram_budget: String,
    pub fsr_4k: String,
    pub uncapped_present: bool,
    pub vsync: String,
    // Runtime
    pub console_profile: String,
    pub offline: bool,
    pub mods_enabled: bool,
    pub no_prewarm: bool,
    #[serde(default)]
    pub skip_intro: bool,
    #[serde(default)]
    pub f4_trainer: bool,
    #[serde(default = "default_low_latency")]
    pub low_latency_mode: String,
    #[serde(default = "default_true")]
    pub idle_ac_warm: bool,
    #[serde(default)]
    pub discord_rpc: bool,
    #[serde(default = "default_true")]
    pub auto_mute_loading: bool,
    #[serde(default)]
    pub first_run_completed: bool,
    // Debugging
    pub unimplemented_policy: String,
    pub hud_overlay: bool,
    pub ambient_clamp: bool,
    pub ray_query: bool,
    pub stack_dumps: bool,
    pub runner_override: String,
}

fn default_true() -> bool {
    true
}

fn default_low_latency() -> String {
    "off".to_string()
}

impl Default for LauncherSettings {
    fn default() -> Self {
        Self {
            gpu_adapter: String::new(),
            output_resolution: String::new(),
            vram_budget: "Automatic".to_string(),
            fsr_4k: "off".to_string(),
            uncapped_present: false,
            vsync: "default".to_string(),
            console_profile: "series-x".to_string(),
            offline: true,
            mods_enabled: false,
            no_prewarm: false,
            skip_intro: false,
            f4_trainer: false,
            low_latency_mode: default_low_latency(),
            idle_ac_warm: true,
            discord_rpc: false,
            auto_mute_loading: true,
            first_run_completed: false,
            unimplemented_policy: "trap".to_string(),
            hud_overlay: false,
            ambient_clamp: false,
            ray_query: false,
            stack_dumps: false,
            runner_override: String::new(),
        }
    }
}

#[derive(Debug, Default)]
pub struct ScannedBuild {
    pub title: String,
    pub exe_path: String,
    pub candidate_exes: Vec<String>,
}

pub fn launcher_data_root() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("Strata").join("Launcher")
}

pub fn builds_file_path() -> PathBuf {
    launcher_data_root().join("builds.json")
}

pub fn settings_file_path() -> PathBuf {
    launcher_data_root().join("settings.json")
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn atomic_write_json<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Failed creating dir: {e}"))?;
    }
    let tmp = path.with_extension("json.tmp");
    let payload =
        serde_json::to_string_pretty(value).map_err(|e| format!("Failed serializing JSON: {e}"))?;
    std::fs::write(&tmp, payload).map_err(|e| format!("Failed writing temp file: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("Failed committing file: {e}"))?;
    Ok(())
}

pub fn load_builds() -> Result<Vec<GameBuild>, String> {
    let path = builds_file_path();
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("Failed parsing {}: {e}", path.display()))
}

pub fn save_builds(builds: &[GameBuild]) -> Result<(), String> {
    atomic_write_json(&builds_file_path(), builds)
}

pub fn load_settings() -> Result<LauncherSettings, String> {
    let path = settings_file_path();
    if !path.exists() {
        return Ok(LauncherSettings::default());
    }
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("Failed parsing {}: {e}", path.display()))
}

pub fn save_settings(settings: &LauncherSettings) -> Result<(), String> {
    atomic_write_json(&settings_file_path(), settings)
}

pub fn is_valid_pe64(path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    if bytes.len() < 0x40 || &bytes[0..2] != b"MZ" {
        return false;
    }
    let pe_off = u32::from_le_bytes([bytes[0x3c], bytes[0x3d], bytes[0x3e], bytes[0x3f]]) as usize;
    if pe_off + 6 > bytes.len() || &bytes[pe_off..pe_off + 4] != b"PE\0\0" {
        return false;
    }
    let machine = u16::from_le_bytes([bytes[pe_off + 4], bytes[pe_off + 5]]);
    machine == 0x8664
}

fn extract_xml_attr(xml: &str, tag: &str, attr: &str) -> Option<String> {
    let tag_needle = format!("<{tag}");
    let mut search_start = 0;
    while let Some(pos) = xml[search_start..].find(&tag_needle) {
        let abs = search_start + pos;
        let rest = &xml[abs..];
        let Some(gt) = rest.find('>') else {
            break;
        };
        let header = &rest[..gt];
        let attr_needle = format!("{attr}=\"");
        if let Some(a_pos) = header.find(&attr_needle) {
            let val_start = a_pos + attr_needle.len();
            if let Some(end_q) = header[val_start..].find('"') {
                let val = header[val_start..val_start + end_q].trim();
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
        search_start = abs + gt + 1;
    }
    None
}

pub fn parse_microsoft_game_config(xml: &str) -> (Option<String>, Option<String>) {
    let clean = xml.trim_start_matches('\u{feff}');
    let display_name = extract_xml_attr(clean, "ShellVisuals", "DefaultDisplayName");
    let exe_name = extract_xml_attr(clean, "Executable", "Name");
    (display_name, exe_name)
}

fn collect_exes_and_config(
    dir: &Path,
    depth: usize,
    exes: &mut Vec<PathBuf>,
    config_path: &mut Option<PathBuf>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.eq_ignore_ascii_case("MicrosoftGame.config") && config_path.is_none() {
                    *config_path = Some(p.clone());
                } else if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")) {
                    exes.push(p);
                }
            }
        } else if p.is_dir() && depth < 2 {
            collect_exes_and_config(&p, depth + 1, exes, config_path);
        }
    }
}

pub fn scan_game_folder(folder: &Path) -> Result<ScannedBuild, String> {
    if !folder.is_dir() {
        return Err(format!(
            "Selected path is not a directory: {}",
            folder.display()
        ));
    }
    let mut exes = Vec::new();
    let mut config_path = None;
    collect_exes_and_config(folder, 0, &mut exes, &mut config_path);

    let mut scanned = ScannedBuild::default();
    let mut config_exe_name: Option<String> = None;

    if let Some(cfg_path) = config_path {
        if let Ok(xml) = std::fs::read_to_string(&cfg_path) {
            let (display_name, exe_name) = parse_microsoft_game_config(&xml);
            if let Some(name) = display_name {
                scanned.title = name;
            }
            config_exe_name = exe_name;
        }
    }

    exes.sort_by_key(|p| {
        let is_config_match = config_exe_name.as_ref().is_some_and(|cfg| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(cfg))
        });
        let valid64 = is_valid_pe64(p);
        (!is_config_match, !valid64, p.to_string_lossy().len())
    });

    scanned.candidate_exes = exes
        .iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect();
    if let Some(first) = scanned.candidate_exes.first() {
        scanned.exe_path = first.clone();
    }

    if scanned.title.is_empty() {
        scanned.title = folder
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("Untitled Game Build")
            .replace(['_', '.'], " ")
            .trim()
            .to_string();
    }

    Ok(scanned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_microsoft_game_config_with_bom() {
        let xml = "\u{feff}<?xml version=\"1.0\" encoding=\"utf-8\"?>
        <Game configVersion=\"1\">
          <ExecutableList>
            <Executable Name=\"GameTitle.exe\" Id=\"Game\"/>
          </ExecutableList>
          <ShellVisuals DefaultDisplayName=\"Halo Infinite\"/>
        </Game>";
        let (name, exe) = parse_microsoft_game_config(xml);
        assert_eq!(name.as_deref(), Some("Halo Infinite"));
        assert_eq!(exe.as_deref(), Some("GameTitle.exe"));
    }
}
