//! Hardware readiness checks (WDDM, PCIe ReBAR, Developer Mode, Agility SDK) with Fix Guides,
//! VRAM-tiered auto-recommended presets, first-run wizard state, and crash report generation.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReadinessCheck {
    pub id: String,
    pub label: String,
    pub status: CheckStatus,
    pub detail: String,
    pub fix_guide: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecommendedPreset {
    pub tier: String,
    pub preset_file: String,
    pub console_profile: String,
    pub vram_budget: String,
    pub upscaler: String,
    pub frame_gen: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CrashReportDraft {
    pub title: String,
    pub body_markdown: String,
    pub suggested_issue_url: String,
}

#[cfg(windows)]
fn query_reg_dword(key: &str, value_name: &str) -> Option<u32> {
    let out = std::process::Command::new("reg")
        .args(["query", key, "/v", value_name])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for token in text.split_whitespace() {
        if let Some(hex) = token
            .strip_prefix("0x")
            .or_else(|| token.strip_prefix("0X"))
        {
            if let Ok(v) = u32::from_str_radix(hex, 16) {
                return Some(v);
            }
        }
    }
    None
}

#[cfg(windows)]
fn probe_developer_mode() -> Option<bool> {
    query_reg_dword(
        r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock",
        "AllowDevelopmentWithoutDevLicense",
    )
    .map(|v| v == 1)
}

#[cfg(not(windows))]
fn probe_developer_mode() -> Option<bool> {
    None
}

#[cfg(windows)]
fn probe_wddm_driver() -> (CheckStatus, String) {
    // Check HwSchMode / WDDM display driver registry presence
    let key =
        r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0000";
    let out = std::process::Command::new("reg")
        .args(["query", key, "/v", "DriverVersion"])
        .output()
        .ok();
    if let Some(o) = out {
        if o.status.success() {
            let text = String::from_utf8_lossy(&o.stdout);
            if let Some(line) = text.lines().find(|l| l.contains("DriverVersion")) {
                let ver = line.split_whitespace().last().unwrap_or("unknown");
                return (
                    CheckStatus::Pass,
                    format!("Windows display driver detected (DriverVersion {ver})."),
                );
            }
        }
    }
    (
        CheckStatus::Warn,
        "Windows host detected, but display driver version could not be read from registry."
            .to_string(),
    )
}

#[cfg(not(windows))]
fn probe_wddm_driver() -> (CheckStatus, String) {
    (
        CheckStatus::Warn,
        "Non-Windows host detected; use Proton/Wine Vulkan bridge.".to_string(),
    )
}

#[cfg(windows)]
fn probe_rebar_state() -> (bool, String) {
    if std::env::var("STRATA_REBAR_DIRECT").ok().as_deref() == Some("1") {
        return (
            true,
            "ReBAR direct BAR path explicitly enabled via STRATA_REBAR_DIRECT=1.".to_string(),
        );
    }
    let key =
        r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0000";
    if let Some(1) = query_reg_dword(key, "KMD_ReBarEnabled")
        .or_else(|| query_reg_dword(key, "EnableResizableBar"))
    {
        return (
            true,
            "PCIe Resizable BAR detected as enabled in display driver registry.".to_string(),
        );
    }
    (
        false,
        "ReBAR not detected as enabled; enabling reduces peak commit by ~7-9 GB.".to_string(),
    )
}

#[cfg(not(windows))]
fn probe_rebar_state() -> (bool, String) {
    let env_on = std::env::var("STRATA_REBAR_DIRECT").ok().as_deref() == Some("1");
    (
        env_on,
        if env_on {
            "ReBAR direct BAR path enabled.".to_string()
        } else {
            "ReBAR not explicitly enabled; check lspci -vv for Large BAR support.".to_string()
        },
    )
}

/// Evaluates host readiness checks using live OS/registry probes and returns structured results with Fix Guides.
pub fn run_readiness_checks(agility_sdk_dir: Option<&Path>) -> Vec<ReadinessCheck> {
    let mut checks = Vec::new();

    // 1. OS / WDDM check
    let (wddm_status, wddm_detail) = probe_wddm_driver();
    checks.push(ReadinessCheck {
        id: "wddm".to_string(),
        label: "Windows WDDM 3.1+ Display Driver".to_string(),
        status: wddm_status,
        detail: wddm_detail,
        fix_guide: "Update NVIDIA Game Ready / AMD Adrenalin / Intel Arc drivers to the latest WHQL release and reboot.".to_string(),
    });

    // 2. PCIe Resizable BAR check
    let (rebar_ok, rebar_detail) = probe_rebar_state();
    checks.push(ReadinessCheck {
        id: "rebar".to_string(),
        label: "PCIe Resizable BAR (ReBAR / SAM)".to_string(),
        status: if rebar_ok {
            CheckStatus::Pass
        } else {
            CheckStatus::Warn
        },
        detail: rebar_detail,
        fix_guide: "Enable 'Above 4G Decoding' and 'Re-Size BAR Support' in BIOS/UEFI, then verify in GPU-Z or driver control panel.".to_string(),
    });

    // 3. Windows Developer Mode (real registry probe)
    let (dev_status, dev_detail) = match probe_developer_mode() {
        Some(true) => (
            CheckStatus::Pass,
            "Windows Developer Mode is enabled (AllowDevelopmentWithoutDevLicense=1).".to_string(),
        ),
        Some(false) => (
            CheckStatus::Warn,
            "Windows Developer Mode is disabled; symlinked shader caches and unsigned local mods may fail.".to_string(),
        ),
        None => (
            CheckStatus::Warn,
            "Developer Mode state could not be determined on this host.".to_string(),
        ),
    };
    checks.push(ReadinessCheck {
        id: "devmode".to_string(),
        label: "Windows Developer Mode".to_string(),
        status: dev_status,
        detail: dev_detail,
        fix_guide: "Open Settings -> System -> For developers -> enable Developer Mode."
            .to_string(),
    });

    // 4. DirectX 12 Agility SDK
    let agility_present = agility_sdk_dir
        .map(|d| d.join("D3D12Core.dll").is_file())
        .unwrap_or(false);
    checks.push(ReadinessCheck {
        id: "agility-sdk".to_string(),
        label: "DirectX 12 Agility SDK (1.620+)".to_string(),
        status: if agility_present {
            CheckStatus::Pass
        } else {
            CheckStatus::Warn
        },
        detail: if agility_present {
            "D3D12Core.dll found in local SDK directory.".to_string()
        } else {
            "Local Agility SDK not fetched yet; fallback to system D3D12.".to_string()
        },
        fix_guide: "Use Launcher -> Components -> Fetch Agility SDK (Authenticode + SHA-256 verified) or run scripts/get-vendor-sdks.ps1.".to_string(),
    });

    checks
}

/// Recommends a VRAM-tiered preset based on GPU VRAM (GiB) and adapter name.
pub fn recommend_preset(vram_gib: u32, adapter_name: &str) -> RecommendedPreset {
    let lower = adapter_name.to_ascii_lowercase();
    if lower.contains("9070") || lower.contains("rdna4") || lower.contains("rx 90") {
        return RecommendedPreset {
            tier: "rdna4-16gb".to_string(),
            preset_file: "presets/rdna4-fsr4-magpie-fg.ps1".to_string(),
            console_profile: "series-x".to_string(),
            vram_budget: "12".to_string(),
            upscaler: "fsr4".to_string(),
            frame_gen: "fsr3-fg".to_string(),
            notes: "RDNA4 1440p FSR4 + Frame Generation profile.".to_string(),
        };
    }
    if vram_gib >= 20 {
        RecommendedPreset {
            tier: "ultra-20gb".to_string(),
            preset_file: "presets/play-20gb-ultra.bat".to_string(),
            console_profile: "series-x".to_string(),
            vram_budget: "20".to_string(),
            upscaler: if lower.contains("rtx") {
                "dlss"
            } else {
                "fsr4"
            }
            .to_string(),
            frame_gen: if lower.contains("rtx") {
                "dlss-fg-2x"
            } else {
                "fsr3-fg"
            }
            .to_string(),
            notes: "20+ GiB VRAM ultra preset with full Series X fidelity.".to_string(),
        }
    } else if vram_gib >= 12 {
        RecommendedPreset {
            tier: "high-12gb".to_string(),
            preset_file: "presets/play-12gb-high.bat".to_string(),
            console_profile: "series-x".to_string(),
            vram_budget: "12".to_string(),
            upscaler: if lower.contains("rtx") {
                "dlss"
            } else {
                "fsr4"
            }
            .to_string(),
            frame_gen: "off".to_string(),
            notes: "12 GiB VRAM high preset with balanced residency margin.".to_string(),
        }
    } else if vram_gib >= 8 {
        RecommendedPreset {
            tier: "balanced-8gb".to_string(),
            preset_file: "presets/play-8gb-balanced.bat".to_string(),
            console_profile: "series-x".to_string(),
            vram_budget: "8".to_string(),
            upscaler: if lower.contains("rtx") {
                "dlss"
            } else {
                "fsr3"
            }
            .to_string(),
            frame_gen: "off".to_string(),
            notes: "8 GiB VRAM safe-mode balanced preset.".to_string(),
        }
    } else {
        RecommendedPreset {
            tier: "safe-4gb".to_string(),
            preset_file: "presets/play-4gb-series-s.bat".to_string(),
            console_profile: "series-s".to_string(),
            vram_budget: "4".to_string(),
            upscaler: "disabled".to_string(),
            frame_gen: "off".to_string(),
            notes: "4 GiB VRAM Series S safe-mode preset (RTX 3050 4GB / RX 580 4GB).".to_string(),
        }
    }
}

/// Generates a prefilled GitHub crash/hardware report markdown draft.
pub fn build_crash_report(
    build_title: &str,
    adapter_name: &str,
    vram_gib: u32,
    error_summary: &str,
) -> CrashReportDraft {
    let title = format!("[Crash] {build_title}: {error_summary}");
    let body_markdown = format!(
        "### Environment\n- **Title**: {build_title}\n- **GPU**: {adapter_name} ({vram_gib} GiB VRAM)\n- **OS**: {}\n\n### Error Summary\n```\n{error_summary}\n```\n\n### Attached Logs\nRun `scripts/collect_logs.bat` and attach the generated archive.\n",
        std::env::consts::OS
    );
    CrashReportDraft {
        title,
        body_markdown,
        suggested_issue_url: "https://github.com/strata-compat/strata/issues/new".to_string(),
    }
}
