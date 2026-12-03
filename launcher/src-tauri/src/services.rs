//! Launcher background services:
//! - Live OS AC-power query & idle background pipeline warming
//! - Authenticode + SHA-256 verified SDK component registry & one-click rollback
//! - Discord Rich Presence IPC (`\\.\pipe\discord-ipc-0`)
//! - Separate Launcher & Core auto-updater check
//! - Live Data-Streaming Loading Screen status + isolated AMD `driver-cache` path

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IdleWarmStatus {
    pub enabled: bool,
    pub on_ac_power: bool,
    pub active: bool,
    pub warmed_pipelines: u32,
    pub total_pipelines: u32,
    pub paused_reason: Option<String>,
}

impl Default for IdleWarmStatus {
    fn default() -> Self {
        Self {
            enabled: true,
            on_ac_power: true,
            active: false,
            warmed_pipelines: 0,
            total_pipelines: 0,
            paused_reason: None,
        }
    }
}

/// Queries the host OS for AC power status (`GetSystemPowerStatus` on Windows).
#[cfg(windows)]
pub fn query_host_ac_power() -> bool {
    #[repr(C)]
    struct SystemPowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }
    extern "system" {
        fn GetSystemPowerStatus(lp_system_power_status: *mut SystemPowerStatus) -> i32;
    }
    let mut status = SystemPowerStatus {
        ac_line_status: 1,
        battery_flag: 0,
        battery_life_percent: 255,
        system_status_flag: 0,
        battery_life_time: u32::MAX,
        battery_full_life_time: u32::MAX,
    };
    // SAFETY: `status` is a valid, properly aligned repr(C) struct matching Win32 SYSTEM_POWER_STATUS.
    let ok = unsafe { GetSystemPowerStatus(&mut status) };
    if ok != 0 {
        status.ac_line_status != 0
    } else {
        true
    }
}

#[cfg(not(windows))]
pub fn query_host_ac_power() -> bool {
    std::fs::read_to_string("/sys/class/power_supply/AC/online")
        .map(|s| s.trim() == "1")
        .unwrap_or(true)
}

/// Returns an isolated AMD `driver-cache` directory under `cache_root` so shader caches don't collide.
pub fn isolated_amd_driver_cache_dir(cache_root: &Path) -> PathBuf {
    let dir = cache_root.join("driver-cache").join("amd");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Evaluates whether idle AC-power background warming should run.
pub fn evaluate_idle_warm(enabled: bool, on_ac_power: bool, game_running: bool) -> IdleWarmStatus {
    if !enabled {
        return IdleWarmStatus {
            enabled: false,
            on_ac_power,
            active: false,
            paused_reason: Some("Disabled in launcher settings".to_string()),
            ..Default::default()
        };
    }
    if game_running {
        return IdleWarmStatus {
            enabled: true,
            on_ac_power,
            active: false,
            paused_reason: Some("Paused while title is running".to_string()),
            ..Default::default()
        };
    }
    if !on_ac_power {
        return IdleWarmStatus {
            enabled: true,
            on_ac_power: false,
            active: false,
            paused_reason: Some("Paused on battery power".to_string()),
            ..Default::default()
        };
    }
    IdleWarmStatus {
        enabled: true,
        on_ac_power: true,
        active: true,
        paused_reason: None,
        ..Default::default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SdkComponentEntry {
    pub id: String,
    pub name: String,
    pub version: String,
    pub sha256: String,
    pub provenance: String,
    pub sha256_verified: bool,
    pub authenticode_required: bool,
    pub authenticode_verified: bool,
    pub installed: bool,
    pub rollback_versions: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct SdkManifestFile {
    #[serde(default)]
    components: std::collections::HashMap<String, SdkManifestComponent>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SdkManifestComponent {
    version: String,
    sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RollbackManifest {
    sha256: String,
    #[serde(default)]
    require_authenticode: bool,
}

/// Pure-Rust streaming FIPS 180-4 SHA-256 implementation (no external tools or FNV fallback).
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = data.len().min(need);
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Computes a real streaming SHA-256 hex digest for `path`.
pub fn compute_file_sha256_hex(path: &Path) -> Option<String> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let file = std::fs::File::open(path).ok()?;
    let mut reader = std::io::BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let n = std::io::Read::read(&mut reader, &mut chunk).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&chunk[..n]);
    }
    Some(hasher.finalize_hex())
}

#[cfg(windows)]
fn verify_authenticode(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!(
                "(Get-AuthenticodeSignature -LiteralPath '{}').Status -eq 'Valid'",
                path.display().to_string().replace('\'', "''")
            ),
        ])
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .eq_ignore_ascii_case("true")
        })
        .unwrap_or(false)
}

#[cfg(not(windows))]
fn verify_authenticode(_path: &Path) -> bool {
    false
}

fn validate_version_token(version: &str) -> Result<(), String> {
    if version.is_empty()
        || version.contains("..")
        || !version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-' || b == b'_')
    {
        return Err(format!("Invalid SDK version token '{version}'"));
    }
    Ok(())
}

fn discover_rollback_versions(sdk_root: &Path, component_id: &str, dll_name: &str) -> Vec<String> {
    let dir = sdk_root.join("rollback").join(component_id);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut versions = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() && p.join(dll_name).is_file() && p.join("manifest.json").is_file() {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if validate_version_token(name).is_ok() {
                    versions.push(name.to_string());
                }
            }
        }
    }
    versions.sort();
    versions.reverse();
    versions
}

/// Rolls back an SDK component DLL from `sdk_root/rollback/<id>/<version>/<dll>`
/// after verifying its streaming SHA-256 against `manifest.json` (and Authenticode if required).
pub fn rollback_sdk_component(
    sdk_root: &Path,
    component_id: &str,
    target_version: &str,
) -> Result<String, String> {
    validate_version_token(target_version)?;
    let dll_name = match component_id {
        "agility-sdk" => "D3D12Core.dll",
        "amd-fsr" => "amd_fidelityfx_dx12.dll",
        "nvidia-dlss" => "nvngx_dlss.dll",
        "intel-xess" => "libxess.dll",
        other => return Err(format!("Unknown SDK component '{other}'")),
    };
    let version_dir = sdk_root
        .join("rollback")
        .join(component_id)
        .join(target_version);
    let backup = version_dir.join(dll_name);
    let manifest_path = version_dir.join("manifest.json");

    let backup_meta = std::fs::symlink_metadata(&backup)
        .map_err(|_| format!("Rollback archive not found at {}", backup.display()))?;
    if backup_meta.file_type().is_symlink() || !backup_meta.is_file() {
        return Err(format!(
            "Refusing non-regular rollback file {}",
            backup.display()
        ));
    }

    let manifest_raw = std::fs::read_to_string(&manifest_path).map_err(|_| {
        format!(
            "Refusing unverified rollback: missing manifest at {}",
            manifest_path.display()
        )
    })?;
    let manifest: RollbackManifest = serde_json::from_str(&manifest_raw)
        .map_err(|e| format!("Invalid rollback manifest {}: {e}", manifest_path.display()))?;
    if !is_valid_sha256_hex(&manifest.sha256) {
        return Err("Rollback manifest contains invalid SHA-256 digest".to_string());
    }

    let actual_sha256 = compute_file_sha256_hex(&backup)
        .ok_or_else(|| format!("Failed to hash rollback file {}", backup.display()))?;
    if !actual_sha256.eq_ignore_ascii_case(&manifest.sha256) {
        return Err(format!(
            "Rollback SHA-256 mismatch for {component_id} {target_version}: expected {}, got {actual_sha256}",
            manifest.sha256.to_ascii_lowercase()
        ));
    }
    if manifest.require_authenticode && !verify_authenticode(&backup) {
        return Err(format!(
            "Rollback Authenticode verification failed for {}",
            backup.display()
        ));
    }

    let dest = sdk_root.join(dll_name);
    if let Ok(dest_meta) = std::fs::symlink_metadata(&dest) {
        if dest_meta.file_type().is_symlink() {
            return Err(format!("Refusing to overwrite symlink {}", dest.display()));
        }
    }

    // Stage copy to a temporary file and atomically replace dest so partial writes cannot corrupt it.
    let staged = sdk_root.join(format!(".{dll_name}.rollback-tmp"));
    std::fs::copy(&backup, &staged)
        .map_err(|e| format!("Failed to stage {}: {e}", staged.display()))?;
    let staged_sha = compute_file_sha256_hex(&staged);
    if staged_sha.as_deref() != Some(actual_sha256.as_str()) {
        let _ = std::fs::remove_file(&staged);
        return Err("Staged rollback file failed post-copy SHA-256 verification".to_string());
    }
    if dest.exists() {
        let prev = sdk_root.join(format!(".{dll_name}.rollback-prev"));
        let _ = std::fs::remove_file(&prev);
        if let Err(e) = std::fs::rename(&dest, &prev) {
            let _ = std::fs::remove_file(&staged);
            return Err(format!(
                "Failed to preserve current {}: {e}",
                dest.display()
            ));
        }
        if let Err(e) = std::fs::rename(&staged, &dest) {
            let _ = std::fs::rename(&prev, &dest);
            let _ = std::fs::remove_file(&staged);
            return Err(format!("Failed to activate {}: {e}", dest.display()));
        }
        let _ = std::fs::remove_file(&prev);
    } else if let Err(e) = std::fs::rename(&staged, &dest) {
        let _ = std::fs::remove_file(&staged);
        return Err(format!("Failed to activate {}: {e}", dest.display()));
    }

    Ok(format!(
        "Rolled back {component_id} to {target_version} (sha256:{actual_sha256})"
    ))
}

/// Returns the catalog of SDK components with truthful streaming SHA-256,
/// manifest-derived provenance, Authenticode state, and discovered rollback versions.
pub fn list_sdk_components(sdk_root: &Path) -> Vec<SdkComponentEntry> {
    let manifest: SdkManifestFile = std::fs::read_to_string(sdk_root.join("sdk-manifest.json"))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default();

    let specs = [
        ("agility-sdk", "DirectX 12 Agility SDK", "D3D12Core.dll"),
        (
            "amd-fsr",
            "AMD FidelityFX FSR 4 / 3.1",
            "amd_fidelityfx_dx12.dll",
        ),
        (
            "nvidia-dlss",
            "NVIDIA Streamline DLSS SR+FG",
            "nvngx_dlss.dll",
        ),
        ("intel-xess", "Intel XeSS", "libxess.dll"),
    ];
    specs
        .into_iter()
        .map(|(id, name, dll)| {
            let dll_path = sdk_root.join(dll);
            let installed = dll_path.is_file();
            let sha256 = compute_file_sha256_hex(&dll_path);
            let (version, provenance, sha256_verified) =
                match (&sha256, manifest.components.get(id)) {
                    (None, _) => (
                        "not-installed".to_string(),
                        "not-installed".to_string(),
                        false,
                    ),
                    (Some(actual), Some(expected))
                        if is_valid_sha256_hex(&expected.sha256)
                            && actual.eq_ignore_ascii_case(&expected.sha256) =>
                    {
                        (
                            expected.version.clone(),
                            "manifest-verified".to_string(),
                            true,
                        )
                    }
                    (Some(_), Some(_)) => (
                        "hash-mismatch".to_string(),
                        "hash-mismatch".to_string(),
                        false,
                    ),
                    (Some(_), None) => (
                        "unverified".to_string(),
                        "unverified-local".to_string(),
                        false,
                    ),
                };
            let authenticode_verified = installed && verify_authenticode(&dll_path);
            let rollback_versions = discover_rollback_versions(sdk_root, id, dll);
            SdkComponentEntry {
                id: id.to_string(),
                name: name.to_string(),
                version,
                sha256: sha256.unwrap_or_else(|| "not-installed".to_string()),
                provenance,
                sha256_verified,
                authenticode_required: true,
                authenticode_verified,
                installed,
                rollback_versions,
            }
        })
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscordPresencePayload {
    pub enabled: bool,
    pub state: String,
    pub details: String,
    pub large_image_key: String,
    pub ipc_connected: bool,
}

/// Attempts to send a Discord IPC handshake + `SET_ACTIVITY` frame to `\\.\pipe\discord-ipc-0`.
pub fn send_discord_ipc_presence(payload: &DiscordPresencePayload) -> bool {
    if !payload.enabled {
        return false;
    }
    #[cfg(windows)]
    {
        let pipe_path = r"\\.\pipe\discord-ipc-0";
        let Ok(mut pipe) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(pipe_path)
        else {
            return false;
        };
        let handshake =
            serde_json::json!({ "v": 1, "client_id": "1200000000000000000" }).to_string();
        let write_frame = |p: &mut std::fs::File, opcode: u32, body: &str| -> bool {
            let mut buf = Vec::with_capacity(8 + body.len());
            buf.extend_from_slice(&opcode.to_le_bytes());
            buf.extend_from_slice(&(body.len() as u32).to_le_bytes());
            buf.extend_from_slice(body.as_bytes());
            p.write_all(&buf).is_ok()
        };
        if !write_frame(&mut pipe, 0, &handshake) {
            return false;
        }
        let activity = serde_json::json!({
            "cmd": "SET_ACTIVITY",
            "args": {
                "pid": std::process::id(),
                "activity": {
                    "state": payload.state,
                    "details": payload.details,
                    "assets": { "large_image": payload.large_image_key }
                }
            },
            "nonce": "strata-1"
        })
        .to_string();
        write_frame(&mut pipe, 1, &activity)
    }
    #[cfg(not(windows))]
    {
        let _ = payload;
        false
    }
}

pub fn build_discord_presence(enabled: bool, active_title: Option<&str>) -> DiscordPresencePayload {
    let mut payload = match active_title {
        Some(title) if enabled => DiscordPresencePayload {
            enabled: true,
            state: "In-Game via Strata".to_string(),
            details: format!("Playing {title}"),
            large_image_key: "strata_logo".to_string(),
            ipc_connected: false,
        },
        _ => DiscordPresencePayload {
            enabled,
            state: "Idle in Launcher".to_string(),
            details: "Strata Compatibility Layer".to_string(),
            large_image_key: "strata_logo".to_string(),
            ipc_connected: false,
        },
    };
    payload.ipc_connected = send_discord_ipc_presence(&payload);
    payload
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateCheckResult {
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub core_latest_version: String,
    pub core_update_available: bool,
    pub release_url: String,
}

fn semver_gt(candidate: &str, current: &str) -> bool {
    let parse = |s: &str| -> (u32, u32, u32) {
        let trimmed = s.trim().trim_start_matches('v');
        let mut parts = trimmed.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
        (
            parts.next().unwrap_or(0),
            parts.next().unwrap_or(0),
            parts.next().unwrap_or(0),
        )
    };
    parse(candidate) > parse(current)
}

/// Checks for separate Launcher and Core updates against `STRATA_UPDATE_MANIFEST` (or local release channel).
pub fn check_for_updates(current_version: &str) -> UpdateCheckResult {
    let mut latest = current_version.to_string();
    let mut core_latest = current_version.to_string();
    let mut release_url = "https://github.com/strata-compat/strata/releases".to_string();

    if let Ok(manifest_path) = std::env::var("STRATA_UPDATE_MANIFEST") {
        if let Ok(raw) = std::fs::read_to_string(manifest_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(l) = v.get("launcher_version").and_then(|x| x.as_str()) {
                    latest = l.to_string();
                }
                if let Some(c) = v.get("core_version").and_then(|x| x.as_str()) {
                    core_latest = c.to_string();
                }
                if let Some(u) = v.get("release_url").and_then(|x| x.as_str()) {
                    release_url = u.to_string();
                }
            }
        }
    }

    UpdateCheckResult {
        current_version: current_version.to_string(),
        update_available: semver_gt(&latest, current_version),
        latest_version: latest,
        core_update_available: semver_gt(&core_latest, current_version),
        core_latest_version: core_latest,
        release_url,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadingStreamStatus {
    pub active_archive: String,
    pub directstorage_mb_s: f64,
    pub pipelines_hydrated: u32,
    pub pipelines_total: u32,
    pub audio_auto_muted: bool,
    pub f3_peek_available: bool,
}

impl Default for LoadingStreamStatus {
    fn default() -> Self {
        Self {
            active_archive: "none".to_string(),
            directstorage_mb_s: 0.0,
            pipelines_hydrated: 0,
            pipelines_total: 0,
            audio_auto_muted: true,
            f3_peek_available: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_sdk_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "strata_sdk_test_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn streaming_sha256_matches_nist_vectors() {
        let mut h_empty = Sha256::new();
        h_empty.update(b"");
        assert_eq!(
            h_empty.finalize_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut h_abc = Sha256::new();
        h_abc.update(b"a");
        h_abc.update(b"bc");
        assert_eq!(
            h_abc.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn list_sdk_components_reports_truthful_provenance() {
        let root = temp_sdk_dir("provenance");
        std::fs::write(root.join("D3D12Core.dll"), b"agility-binary").unwrap();
        std::fs::write(root.join("libxess.dll"), b"xess-binary").unwrap();
        let agility_sha = compute_file_sha256_hex(&root.join("D3D12Core.dll")).unwrap();
        assert_eq!(agility_sha.len(), 64);

        // Write manifest matching agility-sdk, mismatching intel-xess, omitting others.
        let manifest = serde_json::json!({
            "components": {
                "agility-sdk": { "version": "1.614.1", "sha256": agility_sha },
                "intel-xess": { "version": "2.0.1", "sha256": "0".repeat(64) }
            }
        });
        std::fs::write(root.join("sdk-manifest.json"), manifest.to_string()).unwrap();

        let entries = list_sdk_components(&root);
        let agility = entries.iter().find(|e| e.id == "agility-sdk").unwrap();
        assert_eq!(agility.version, "1.614.1");
        assert_eq!(agility.provenance, "manifest-verified");
        assert!(agility.sha256_verified);

        let xess = entries.iter().find(|e| e.id == "intel-xess").unwrap();
        assert_eq!(xess.version, "hash-mismatch");
        assert_eq!(xess.provenance, "hash-mismatch");
        assert!(!xess.sha256_verified);

        let fsr = entries.iter().find(|e| e.id == "amd-fsr").unwrap();
        assert_eq!(fsr.version, "not-installed");
        assert_eq!(fsr.provenance, "not-installed");
        assert!(!fsr.installed);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rollback_rejects_missing_manifest_tampered_binary_and_traversal() {
        let root = temp_sdk_dir("rollback");
        std::fs::write(root.join("D3D12Core.dll"), b"current-dll").unwrap();

        // Path traversal rejected
        let err = rollback_sdk_component(&root, "agility-sdk", "../evil").unwrap_err();
        assert!(err.contains("Invalid SDK version token"));

        // Missing manifest rejected
        let rb_dir = root.join("rollback").join("agility-sdk").join("1.613.0");
        std::fs::create_dir_all(&rb_dir).unwrap();
        std::fs::write(rb_dir.join("D3D12Core.dll"), b"old-dll").unwrap();
        let err = rollback_sdk_component(&root, "agility-sdk", "1.613.0").unwrap_err();
        assert!(err.contains("missing manifest"));
        assert_eq!(
            std::fs::read(root.join("D3D12Core.dll")).unwrap(),
            b"current-dll"
        );

        // Tampered binary (SHA-256 mismatch) rejected
        std::fs::write(
            rb_dir.join("manifest.json"),
            serde_json::json!({ "sha256": "f".repeat(64) }).to_string(),
        )
        .unwrap();
        let err = rollback_sdk_component(&root, "agility-sdk", "1.613.0").unwrap_err();
        assert!(err.contains("SHA-256 mismatch"));
        assert_eq!(
            std::fs::read(root.join("D3D12Core.dll")).unwrap(),
            b"current-dll"
        );

        // Valid manifest succeeds and atomically replaces DLL
        let good_sha = compute_file_sha256_hex(&rb_dir.join("D3D12Core.dll")).unwrap();
        std::fs::write(
            rb_dir.join("manifest.json"),
            serde_json::json!({ "sha256": good_sha, "requireAuthenticode": false }).to_string(),
        )
        .unwrap();
        let ok_msg = rollback_sdk_component(&root, "agility-sdk", "1.613.0").unwrap();
        assert!(ok_msg.contains(&good_sha));
        assert_eq!(
            std::fs::read(root.join("D3D12Core.dll")).unwrap(),
            b"old-dll"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
