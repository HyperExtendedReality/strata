//! Configuration (`strata.toml` + `STRATA_*` env overrides), external-path
//! policy enforcement, and lightweight level-filtered structured logging.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::profile::ConsoleProfile;

/// Structured log verbosity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum LogLevel {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
    Trace = 4,
}

impl LogLevel {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "error" | "err" => Self::Error,
            "warn" | "warning" => Self::Warn,
            "debug" | "dbg" => Self::Debug,
            "trace" => Self::Trace,
            _ => Self::Info,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "ERROR",
            Self::Warn => "WARN",
            Self::Info => "INFO",
            Self::Debug => "DEBUG",
            Self::Trace => "TRACE",
        }
    }
}

static ACTIVE_LOG_LEVEL: AtomicU8 = AtomicU8::new(LogLevel::Info as u8);

/// Initialize log verbosity from `STRATA_LOG` (defaults to `info`).
pub fn init_logging() -> LogLevel {
    let level = crate::envx::var("STRATA_LOG")
        .map(|s| LogLevel::from_str_lossy(&s))
        .unwrap_or(LogLevel::Info);
    set_log_level(level);
    level
}

pub fn set_log_level(level: LogLevel) {
    ACTIVE_LOG_LEVEL.store(level as u8, Ordering::Relaxed);
}

pub fn log_level() -> LogLevel {
    match ACTIVE_LOG_LEVEL.load(Ordering::Relaxed) {
        0 => LogLevel::Error,
        1 => LogLevel::Warn,
        2 => LogLevel::Info,
        3 => LogLevel::Debug,
        _ => LogLevel::Trace,
    }
}

/// Emit a formatted log line to stderr if `level <= log_level()`.
pub fn log_msg(level: LogLevel, target: &str, msg: &str) {
    if level <= log_level() {
        eprintln!("[strata:{}:{target}] {msg}", level.as_str());
    }
}

/// Low-memory profile (`normal` | `light` | `very-light`) controlling smart BC
/// mip capping and pool trim aggressiveness on 4 GB VRAM / 16 GB RAM hosts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MemoryProfile {
    #[default]
    Normal,
    Light,
    VeryLight,
}

impl MemoryProfile {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "light" => Self::Light,
            "very-light" | "verylight" | "very_light" => Self::VeryLight,
            _ => Self::Normal,
        }
    }

    /// Smart BC texture dimension cap (skipping UI textures).
    pub const fn bc_mip_cap(self, is_ui: bool, is_world: bool) -> Option<u32> {
        if is_ui {
            return None;
        }
        match self {
            Self::Normal => None,
            Self::Light => Some(if is_world { 1024 } else { 512 }),
            Self::VeryLight => Some(if is_world { 512 } else { 256 }),
        }
    }
}

/// Atomically writes `strata.toml` via a `.tmp` sibling file and rename.
pub fn save_toml_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("toml.tmp");
    std::fs::write(&tmp, content)?;
    std::fs::rename(&tmp, path)
}

/// Quarantines a corrupt `strata.toml` by renaming it to `strata.toml.damaged`.
pub fn quarantine_damaged_toml(path: &Path) -> std::io::Result<PathBuf> {
    let damaged = path.with_extension("toml.damaged");
    std::fs::rename(path, &damaged)?;
    Ok(damaged)
}

/// Resolved Strata configuration (TOML file + `STRATA_*` env overrides).
#[derive(Debug, Clone, PartialEq)]
pub struct StrataConfig {
    pub game_dir: Option<PathBuf>,
    pub fidelityfx_dir: Option<PathBuf>,
    pub cache_dir: PathBuf,
    pub data_dir: PathBuf,
    pub title_data_root: Option<PathBuf>,
    pub gpu_adapter: Option<String>,
    pub output_override: Option<(u32, u32)>,
    pub fsr_4k_preset: Option<String>,
    pub console: ConsoleProfile,
    /// The console came from the config file or `STRATA_CONSOLE` (not the
    /// default), so the launcher does not pick one from the hardware.
    pub console_chosen: bool,
    pub frame_interval_ms: Option<f64>,
    pub uncapped_present: bool,
    pub offline_network: bool,
    pub vram_budget_gib: Option<u32>,
    pub unimplemented: String,
    pub safe_mode: bool,
    pub capture_frame: Option<u64>,
    pub memory_profile: MemoryProfile,
    /// Optional per-title `[input_profile]` overrides mapping virtual gamepad actions
    /// (e.g. `move_up`, `left_trigger`, `dpad_up`) to lists of key/mouse names.
    pub input_profile: HashMap<String, Vec<String>>,
}

impl Default for StrataConfig {
    fn default() -> Self {
        let base = default_app_data_root();
        Self {
            game_dir: None,
            fidelityfx_dir: None,
            cache_dir: base.join("cache"),
            data_dir: base.join("data"),
            title_data_root: None,
            gpu_adapter: None,
            output_override: None,
            fsr_4k_preset: None,
            console: ConsoleProfile::series_x(),
            console_chosen: false,
            frame_interval_ms: None,
            uncapped_present: false,
            offline_network: false,
            vram_budget_gib: None,
            unimplemented: "trap".to_string(),
            safe_mode: false,
            capture_frame: None,
            memory_profile: MemoryProfile::default(),
            input_profile: HashMap::new(),
        }
    }
}

static RUNTIME: OnceLock<StrataConfig> = OnceLock::new();

pub fn runtime() -> &'static StrataConfig {
    RUNTIME.get_or_init(StrataConfig::load)
}

pub fn configure_runtime(config: StrataConfig) -> Result<(), &'static str> {
    RUNTIME
        .set(config)
        .map_err(|_| "runtime configuration was already initialized")
}

pub fn parse_frame_interval(value: &str) -> Option<f64> {
    let ms = value.trim().parse::<f64>().ok()?;
    (ms.is_finite() && ms > 0.0 && ms <= 1_000.0).then_some(ms)
}

pub fn parse_vram_budget(value: &str) -> Option<u32> {
    value
        .trim()
        .parse()
        .ok()
        .filter(|gib| matches!(gib, 4 | 8 | 12))
}

fn default_app_data_root() -> PathBuf {
    if let Ok(local) = crate::envx::var("LOCALAPPDATA") {
        PathBuf::from(local).join("strata")
    } else {
        std::env::temp_dir().join("strata")
    }
}

/// Parse a `WIDTHxHEIGHT` string such as `"1920x1080"`.
pub fn parse_resolution(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let w = w.trim().parse::<u32>().ok()?;
    let h = h.trim().parse::<u32>().ok()?;
    if w == 0 || h == 0 {
        return None;
    }
    Some((w, h))
}

/// Zero-dependency parser for the flat `[section]` / `key = value` TOML subset
/// used by `strata.toml`.
pub fn parse_strata_toml(text: &str) -> StrataConfig {
    config_from_values(&config_values(text))
}

fn config_values(text: &str) -> HashMap<String, String> {
    let mut section = String::new();
    let mut kv: HashMap<String, String> = HashMap::new();

    for raw_line in text.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_ascii_lowercase();
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = if section.is_empty() {
                k.trim().to_ascii_lowercase()
            } else {
                format!("{section}.{}", k.trim().to_ascii_lowercase())
            };
            let val = unquote_toml(v.trim());
            kv.insert(key, val);
        }
    }

    kv
}

fn config_from_values(kv: &HashMap<String, String>) -> StrataConfig {
    let mut cfg = StrataConfig::default();
    if let Some(v) = kv.get("paths.game_dir") {
        cfg.game_dir = Some(PathBuf::from(v));
    }
    if let Some(v) = kv.get("paths.fidelityfx_dir") {
        cfg.fidelityfx_dir = Some(PathBuf::from(v));
    }
    if let Some(v) = kv.get("paths.cache_dir") {
        cfg.cache_dir = PathBuf::from(v);
    }
    if let Some(v) = kv.get("paths.data_dir") {
        cfg.data_dir = PathBuf::from(v);
    }
    if let Some(v) = kv.get("paths.title_data_root").filter(|v| !v.is_empty()) {
        cfg.title_data_root = Some(PathBuf::from(v));
    }
    if let Some(v) = kv.get("gpu.adapter") {
        cfg.gpu_adapter = Some(v.clone());
    }
    if let Some(v) = kv.get("gpu.output") {
        cfg.output_override = parse_resolution(v);
    }
    if let Some(v) = kv.get("gpu.fsr_4k") {
        cfg.fsr_4k_preset = Some(v.to_ascii_lowercase());
    }
    cfg.vram_budget_gib = kv
        .get("gpu.vram_budget_gib")
        .and_then(|v| parse_vram_budget(v));
    if let Some(v) = kv.get("runtime.console")
        && let Some(profile) = ConsoleProfile::from_name(v)
    {
        cfg.console = profile;
        cfg.console_chosen = true;
    }
    cfg.frame_interval_ms = kv
        .get("runtime.frame_interval_ms")
        .and_then(|v| parse_frame_interval(v));
    cfg.uncapped_present = kv
        .get("runtime.uncapped_present")
        .is_some_and(|v| v.eq_ignore_ascii_case("true"));
    cfg.offline_network = kv
        .get("runtime.network")
        .is_some_and(|v| v.eq_ignore_ascii_case("offline"));
    if let Some(v) = kv.get("runtime.unimplemented") {
        cfg.unimplemented = v.to_ascii_lowercase();
    }
    if let Some(v) = kv.get("runtime.memory_profile") {
        cfg.memory_profile = MemoryProfile::parse(v);
    }
    for (k, v) in kv {
        if let Some(action) = k.strip_prefix("input_profile.") {
            cfg.input_profile
                .insert(action.to_string(), parse_toml_string_list(v));
        }
    }
    cfg
}

/// Parses a TOML string array such as `["up", "w"]` or `[]`, or a single string `"up"`.
pub fn parse_toml_string_list(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        inner
            .split(',')
            .map(|item| unquote_toml(item.trim()))
            .filter(|s| !s.is_empty())
            .collect()
    } else if trimmed.is_empty() {
        Vec::new()
    } else {
        vec![unquote_toml(trimmed)]
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_double => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double => return &line[..i],
            _ => {}
        }
    }
    line
}

fn unquote_toml(v: &str) -> String {
    if v.len() >= 2 && v.starts_with('\'') && v.ends_with('\'') {
        v[1..v.len() - 1].to_string()
    } else if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
        v[1..v.len() - 1]
            .replace("\\\\", "\\")
            .replace("\\\"", "\"")
    } else {
        v.to_string()
    }
}

impl StrataConfig {
    /// Load from `STRATA_CONFIG` (or `./strata.toml` if present), then apply
    /// `STRATA_*` environment variable overrides.
    pub fn load() -> Self {
        Self::load_for_title(None, None)
    }

    /// Load [gpu] and [runtime] overrides from the title's own strata.toml
    /// before applying environment and CLI settings.
    pub fn load_for_title(title: Option<&Path>, title_data_override: Option<&Path>) -> Self {
        let path = crate::envx::var("STRATA_CONFIG")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("strata.toml"));
        let mut values = if path.exists() {
            match std::fs::read_to_string(&path) {
                Ok(text) => config_values(&text),
                Err(_) => {
                    let _ = quarantine_damaged_toml(&path);
                    HashMap::new()
                }
            }
        } else {
            HashMap::new()
        };
        let data_root = title_data_override
            .map(Path::to_owned)
            .or_else(|| {
                crate::envx::var_os("STRATA_DATA_ROOT")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
            .or_else(|| {
                values
                    .get("paths.title_data_root")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            });
        if let (Some(title), Some(root)) = (title, data_root)
            && let Ok(dir) = crate::vfs::title_data_dir(&root, title)
        {
            let title_toml = dir.join("strata.toml");
            if title_toml.exists() {
                match std::fs::read_to_string(&title_toml) {
                    Ok(text) => {
                        values.extend(config_values(&text).into_iter().filter(|(key, _)| {
                            key.starts_with("gpu.") || key.starts_with("runtime.")
                        }));
                    }
                    Err(_) => {
                        let _ = quarantine_damaged_toml(&title_toml);
                    }
                }
            }
        }
        let mut cfg = config_from_values(&values);
        cfg.apply_env_overrides();
        if let Some(override_root) = title_data_override {
            cfg.title_data_root = Some(override_root.to_owned());
        }
        cfg
    }

    /// Atomically persists `strata.toml` using [`save_toml_atomic`].
    pub fn save_to_path(&self, path: &Path) -> std::io::Result<()> {
        let mut out = String::new();
        out.push_str("[runtime]\n");
        out.push_str(&format!("uncapped_present = {}\n", self.uncapped_present));
        out.push_str(&format!(
            "memory_profile = \"{}\"\n",
            match self.memory_profile {
                MemoryProfile::Normal => "normal",
                MemoryProfile::Light => "light",
                MemoryProfile::VeryLight => "very_light",
            }
        ));
        if let Some(root) = &self.title_data_root {
            out.push_str("\n[paths]\n");
            out.push_str(&format!(
                "title_data_root = \"{}\"\n",
                root.display().to_string().replace('\\', "\\\\")
            ));
        }
        save_toml_atomic(path, &out)
    }

    pub fn apply_env_overrides(&mut self) {
        if let Ok(v) = crate::envx::var("STRATA_GAME_DIR")
            && !v.trim().is_empty()
        {
            self.game_dir = Some(PathBuf::from(v));
        }
        if let Ok(v) = crate::envx::var("STRATA_FIDELITYFX_DIR")
            && !v.trim().is_empty()
        {
            self.fidelityfx_dir = Some(PathBuf::from(v));
        }
        if let Ok(v) = crate::envx::var("STRATA_CACHE_DIR")
            && !v.trim().is_empty()
        {
            self.cache_dir = PathBuf::from(v);
        }
        if let Ok(v) = crate::envx::var("STRATA_DATA_DIR")
            && !v.trim().is_empty()
        {
            self.data_dir = PathBuf::from(v);
        }
        if let Some(v) = crate::envx::var_os("STRATA_DATA_ROOT").filter(|v| !v.is_empty()) {
            self.title_data_root = Some(PathBuf::from(v));
        }
        if let Ok(v) = crate::envx::var("STRATA_GPU_ADAPTER")
            && !v.trim().is_empty()
        {
            self.gpu_adapter = Some(v);
        }
        if let Ok(v) = crate::envx::var("STRATA_OUTPUT")
            && let Some(res) = parse_resolution(&v)
        {
            self.output_override = Some(res);
        }
        if let Ok(v) = crate::envx::var("STRATA_FSR_4K")
            && !v.trim().is_empty()
        {
            self.fsr_4k_preset = Some(v.to_ascii_lowercase());
        }
        if let Ok(v) = crate::envx::var("STRATA_CONSOLE")
            && let Some(profile) = ConsoleProfile::from_name(&v)
        {
            self.console = profile;
            self.console_chosen = true;
        }
        if let Ok(v) = crate::envx::var("STRATA_FRAME_INTERVAL_MS")
            && let Some(ms) = parse_frame_interval(&v)
        {
            self.frame_interval_ms = Some(ms);
        }
        if let Ok(v) = crate::envx::var("STRATA_UNCAPPED_PRESENT") {
            self.uncapped_present = matches!(v.trim(), "1" | "true" | "yes");
        }
        if let Ok(v) = crate::envx::var("STRATA_NETWORK") {
            self.offline_network = matches!(v.trim(), "0" | "off" | "offline");
        }
        if let Ok(v) = crate::envx::var("STRATA_VRAM_BUDGET_GIB")
            && let Some(gib) = parse_vram_budget(&v)
        {
            self.vram_budget_gib = Some(gib);
        }
        if let Ok(v) = crate::envx::var("STRATA_SAFE") {
            self.safe_mode = matches!(v.trim(), "1" | "true" | "TRUE" | "yes");
        }
        if let Ok(v) = crate::envx::var("STRATA_CAPTURE_FRAME")
            && let Ok(f) = v.parse::<u64>()
        {
            self.capture_frame = Some(f);
        }
        if let Ok(v) = crate::envx::var("STRATA_MEMORY_PROFILE") {
            self.memory_profile = MemoryProfile::parse(&v);
        }
    }

    /// Enforce that none of the configured data/game/cache paths live inside
    /// `repo_root` (matching `docs/asset-policy.md`).
    pub fn validate_paths_outside(&self, repo_root: &Path) -> Result<(), String> {
        let canonical_root =
            std::fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
        let checks: [(&str, Option<&Path>); 5] = [
            ("game_dir", self.game_dir.as_deref()),
            ("fidelityfx_dir", self.fidelityfx_dir.as_deref()),
            ("cache_dir", Some(self.cache_dir.as_path())),
            ("data_dir", Some(self.data_dir.as_path())),
            ("title_data_root", self.title_data_root.as_deref()),
        ];
        for (name, opt_path) in checks {
            let Some(p) = opt_path else { continue };
            if is_inside_dir(p, &canonical_root) {
                return Err(format!(
                    "policy violation: `{name}` ({}) must be outside the repository ({})",
                    p.display(),
                    canonical_root.display()
                ));
            }
        }
        Ok(())
    }
}

/// Returns `true` if `candidate` resolves inside (or equal to) `root`.
pub fn is_inside_dir(candidate: &Path, root: &Path) -> bool {
    let root = resolve_existing_prefix(root);
    let candidate = resolve_existing_prefix(candidate);
    #[cfg(windows)]
    {
        let normalize = |path: &Path| {
            let path = path.to_string_lossy().replace('/', "\\");
            PathBuf::from(path.trim_start_matches(r"\\?\").to_ascii_lowercase())
        };
        normalize(&candidate).starts_with(normalize(&root))
    }
    #[cfg(not(windows))]
    candidate.starts_with(root)
}

fn resolve_existing_prefix(path: &Path) -> PathBuf {
    use std::path::Component;
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    if let Ok(canonical) = std::fs::canonicalize(&path) {
        return canonical;
    }
    let mut resolved = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::CurDir => {}
            _ => {
                resolved.push(part);
                if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                    resolved = canonical;
                }
            }
        }
    }
    resolved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_strata_toml_and_resolution() {
        let toml = r#"
# comment
[paths]
game_dir = 'D:\strata-data\title' # trailing comment
cache_dir = "D:\\strata-data\\cache"

[gpu]
adapter = "Radeon"
output = "1920x1080"
fsr_4k = "quality"

[runtime]
console = "series-s"
frame_interval_ms = 16.667
unimplemented = "zero"
"#;
        let cfg = parse_strata_toml(toml);
        assert_eq!(cfg.game_dir, Some(PathBuf::from(r"D:\strata-data\title")));
        assert_eq!(cfg.cache_dir, PathBuf::from(r"D:\strata-data\cache"));
        assert_eq!(cfg.gpu_adapter.as_deref(), Some("Radeon"));
        assert_eq!(cfg.output_override, Some((1920, 1080)));
        assert_eq!(cfg.fsr_4k_preset.as_deref(), Some("quality"));
        assert_eq!(cfg.console, ConsoleProfile::series_s());
        assert_eq!(cfg.frame_interval_ms, Some(16.667));
        assert_eq!(cfg.unimplemented, "zero");
    }

    #[test]
    fn rejects_paths_inside_repo_root() {
        let repo = PathBuf::from(if cfg!(windows) {
            r"C:\dev\strata"
        } else {
            "/dev/strata"
        });
        let ext = PathBuf::from(if cfg!(windows) {
            r"D:\external"
        } else {
            "/external"
        });
        let mut cfg = StrataConfig {
            game_dir: Some(repo.join("game")),
            cache_dir: ext.join("cache"),
            data_dir: ext.join("data"),
            ..Default::default()
        };
        assert!(cfg.validate_paths_outside(&repo).is_err());

        cfg.game_dir = Some(ext.join("game"));
        assert!(cfg.validate_paths_outside(&repo).is_ok());
    }
}
