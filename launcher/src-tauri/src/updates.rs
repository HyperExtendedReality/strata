//! 24-Hour Rate-Limited GitHub Release Update Checker (Item 87).
//!
//! Supports opt-in startup and manual update checks with a 24h cooldown,
//! UTF-8-safe release notes excerpt extraction, SemVer comparison, explicit
//! check status (`fetched` | `cached` | `skipped` | `failed`), and an offline toggle.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const UPDATE_COOLDOWN_SECS: u64 = 24 * 60 * 60;
pub const MAX_EXCERPT_CHARS: usize = 280;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdateCheckStatus {
    Fetched,
    Cached,
    Skipped,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateCheckState {
    pub last_checked_at: u64,
    pub latest_tag: Option<String>,
    pub release_url: Option<String>,
    pub notes_excerpt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateCheckResult {
    pub status: UpdateCheckStatus,
    pub checked: bool,
    pub skipped_reason: Option<String>,
    pub error: Option<String>,
    pub current_version: String,
    pub latest_tag: Option<String>,
    pub update_available: bool,
    pub release_url: Option<String>,
    pub notes_excerpt: Option<String>,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn load_state(path: &Path) -> Option<UpdateCheckState> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn save_state(path: &Path, state: &UpdateCheckState) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let body = serde_json::to_string_pretty(state).map_err(|e| e.to_string())?;
    fs::write(path, body).map_err(|e| e.to_string())
}

/// Truncates `text` to at most `max_chars` Unicode scalar values, appending `"..."` if truncated.
/// Never slices inside a multi-byte UTF-8 character.
pub fn truncate_utf8_chars(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    if max_chars <= 3 {
        return ".".repeat(max_chars);
    }
    let prefix: String = trimmed.chars().take(max_chars - 3).collect();
    format!("{prefix}...")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedSemver {
    major: u64,
    minor: u64,
    patch: u64,
    prerelease: Option<String>,
}

fn parse_semver(raw: &str) -> Option<ParsedSemver> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    if trimmed.is_empty() {
        return None;
    }
    // Strip build metadata (+...) per SemVer 2.0.0
    let without_build = trimmed.split('+').next()?;
    let (core, prerelease) = match without_build.split_once('-') {
        Some((c, pre)) if !pre.is_empty() => (c, Some(pre.to_string())),
        Some(_) => return None,
        None => (without_build, None),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(ParsedSemver {
        major,
        minor,
        patch,
        prerelease,
    })
}

fn cmp_prerelease(a: &str, b: &str) -> Ordering {
    let mut ia = a.split('.');
    let mut ib = b.split('.');
    loop {
        match (ia.next(), ib.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(sa), Some(sb)) => {
                let ord = match (sa.parse::<u64>(), sb.parse::<u64>()) {
                    (Ok(na), Ok(nb)) => na.cmp(&nb),
                    (Ok(_), Err(_)) => Ordering::Less,
                    (Err(_), Ok(_)) => Ordering::Greater,
                    (Err(_), Err(_)) => sa.cmp(sb),
                };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
        }
    }
}

/// Returns `true` iff `candidate` is a valid SemVer strictly newer than `current`.
pub fn is_newer_version(candidate: &str, current: &str) -> bool {
    let (Some(cand), Some(curr)) = (parse_semver(candidate), parse_semver(current)) else {
        return false;
    };
    match (cand.major, cand.minor, cand.patch).cmp(&(curr.major, curr.minor, curr.patch)) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => match (cand.prerelease.as_deref(), curr.prerelease.as_deref()) {
            (None, Some(_)) => true,  // stable > prerelease
            (Some(_), None) => false, // prerelease < stable
            (None, None) => false,
            (Some(a), Some(b)) => cmp_prerelease(a, b) == Ordering::Greater,
        },
    }
}

/// Evaluates whether a startup check is allowed under the 24-hour rate limit and offline toggle.
pub fn should_check_now(
    state: Option<&UpdateCheckState>,
    now: u64,
    offline: bool,
    force_manual: bool,
) -> Result<(), &'static str> {
    if offline {
        return Err("offline mode enabled");
    }
    if !force_manual {
        if let Some(prev) = state {
            if now.saturating_sub(prev.last_checked_at) < UPDATE_COOLDOWN_SECS {
                return Err("checked within last 24 hours");
            }
        }
    }
    Ok(())
}

/// Extracts a concise UTF-8-safe release notes excerpt (up to 280 chars) from a GitHub release JSON body.
pub fn parse_github_release_json(
    current_version: &str,
    json_body: &str,
) -> Result<UpdateCheckResult, String> {
    let val: serde_json::Value =
        serde_json::from_str(json_body).map_err(|e| format!("invalid release json: {e}"))?;
    let tag = val
        .get("tag_name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let url = val
        .get("html_url")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let excerpt = val
        .get("body")
        .and_then(|v| v.as_str())
        .map(|s| truncate_utf8_chars(s, MAX_EXCERPT_CHARS));
    let update_available = tag
        .as_deref()
        .map(|t| is_newer_version(t, current_version))
        .unwrap_or(false);

    Ok(UpdateCheckResult {
        status: UpdateCheckStatus::Fetched,
        checked: true,
        skipped_reason: None,
        error: None,
        current_version: current_version.to_string(),
        latest_tag: tag,
        update_available,
        release_url: url,
        notes_excerpt: excerpt,
    })
}

/// Builds a truthful `Failed` result when a remote update check fails (e.g., network error or HTTP 5xx).
pub fn failed_check_result(
    prev: Option<&UpdateCheckState>,
    current_version: &str,
    error: impl Into<String>,
) -> UpdateCheckResult {
    let latest_tag = prev.and_then(|p| p.latest_tag.clone());
    let update_available = latest_tag
        .as_deref()
        .map(|t| is_newer_version(t, current_version))
        .unwrap_or(false);
    UpdateCheckResult {
        status: UpdateCheckStatus::Failed,
        checked: false,
        skipped_reason: None,
        error: Some(error.into()),
        current_version: current_version.to_string(),
        latest_tag,
        update_available,
        release_url: prev.and_then(|p| p.release_url.clone()),
        notes_excerpt: prev.and_then(|p| p.notes_excerpt.clone()),
    }
}

pub fn check_rate_limited_cached(
    state_path: &Path,
    current_version: &str,
    offline: bool,
    force_manual: bool,
) -> UpdateCheckResult {
    let prev = load_state(state_path);
    let now = now_secs();
    let latest_tag = prev.as_ref().and_then(|p| p.latest_tag.clone());
    let update_available = latest_tag
        .as_deref()
        .map(|t| is_newer_version(t, current_version))
        .unwrap_or(false);

    match should_check_now(prev.as_ref(), now, offline, force_manual) {
        Err(reason) => {
            let status = if offline || prev.is_none() {
                UpdateCheckStatus::Skipped
            } else {
                UpdateCheckStatus::Cached
            };
            UpdateCheckResult {
                status,
                checked: false,
                skipped_reason: Some(reason.to_string()),
                error: None,
                current_version: current_version.to_string(),
                latest_tag,
                update_available,
                release_url: prev.as_ref().and_then(|p| p.release_url.clone()),
                notes_excerpt: prev.and_then(|p| p.notes_excerpt),
            }
        }
        Ok(()) => {
            // No network fetch is performed in this local/cached path; report truthfully.
            let status = if prev.is_some() {
                UpdateCheckStatus::Cached
            } else {
                UpdateCheckStatus::Skipped
            };
            UpdateCheckResult {
                status,
                checked: false,
                skipped_reason: Some("remote fetch not configured".to_string()),
                error: None,
                current_version: current_version.to_string(),
                latest_tag,
                update_available,
                release_url: prev.as_ref().and_then(|p| p.release_url.clone()),
                notes_excerpt: prev.and_then(|p| p.notes_excerpt),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_limit_blocks_within_24h_unless_manual() {
        let st = UpdateCheckState {
            last_checked_at: 1_000_000,
            latest_tag: Some("v0.2.0".into()),
            release_url: None,
            notes_excerpt: None,
        };
        assert!(should_check_now(Some(&st), 1_000_100, false, false).is_err());
        assert!(should_check_now(Some(&st), 1_000_100, false, true).is_ok());
        assert!(
            should_check_now(Some(&st), 1_000_000 + UPDATE_COOLDOWN_SECS, false, false).is_ok()
        );
        assert!(should_check_now(Some(&st), 2_000_000, true, true).is_err());
    }

    #[test]
    fn parses_github_release_excerpt_and_semver_ordering() {
        let newer = parse_github_release_json(
            "0.1.0",
            r#"{"tag_name":"v0.2.0","html_url":"https://example.com/r","body":"Faster shaders and fixes."}"#,
        )
        .unwrap();
        assert_eq!(newer.status, UpdateCheckStatus::Fetched);
        assert!(newer.checked);
        assert!(newer.update_available);
        assert_eq!(newer.latest_tag.as_deref(), Some("v0.2.0"));
        assert_eq!(
            newer.notes_excerpt.as_deref(),
            Some("Faster shaders and fixes.")
        );

        let equal = parse_github_release_json("0.2.0", r#"{"tag_name":"v0.2.0"}"#).unwrap();
        assert!(!equal.update_available);

        let older = parse_github_release_json("0.3.0", r#"{"tag_name":"v0.2.9"}"#).unwrap();
        assert!(!older.update_available);

        assert!(is_newer_version("1.0.0", "1.0.0-rc.1"));
        assert!(!is_newer_version("1.0.0-rc.1", "1.0.0"));
        assert!(is_newer_version("1.0.0-rc.2", "1.0.0-rc.1"));
        assert!(!is_newer_version("not-a-version", "0.1.0"));
    }

    #[test]
    fn truncates_multilingual_utf8_notes_without_panicking() {
        let cjk_and_emoji = "🚀日本語のリリースノート🎉".repeat(40);
        let body_json = serde_json::json!({
            "tag_name": "v0.2.0",
            "html_url": "https://example.com/r",
            "body": cjk_and_emoji
        })
        .to_string();
        let res = parse_github_release_json("0.1.0", &body_json).unwrap();
        let excerpt = res.notes_excerpt.unwrap();
        assert!(excerpt.ends_with("..."));
        assert_eq!(excerpt.chars().count(), MAX_EXCERPT_CHARS);
    }

    #[test]
    fn distinguishes_skipped_cached_and_failed_states() {
        let dir = std::env::temp_dir().join(format!("strata_updates_test_{}", std::process::id()));
        let state_path = dir.join("update-check.json");
        let _ = fs::remove_dir_all(&dir);

        let offline_res = check_rate_limited_cached(&state_path, "0.1.0", true, false);
        assert_eq!(offline_res.status, UpdateCheckStatus::Skipped);
        assert!(!offline_res.checked);

        let st = UpdateCheckState {
            last_checked_at: now_secs(),
            latest_tag: Some("v0.2.0".into()),
            release_url: Some("https://example.com/r".into()),
            notes_excerpt: Some("Cached notes".into()),
        };
        save_state(&state_path, &st).unwrap();

        let cached_res = check_rate_limited_cached(&state_path, "0.1.0", false, false);
        assert_eq!(cached_res.status, UpdateCheckStatus::Cached);
        assert!(!cached_res.checked);
        assert!(cached_res.update_available);

        let failed_res = failed_check_result(Some(&st), "0.1.0", "network unreachable");
        assert_eq!(failed_res.status, UpdateCheckStatus::Failed);
        assert!(!failed_res.checked);
        assert_eq!(failed_res.error.as_deref(), Some("network unreachable"));

        let _ = fs::remove_dir_all(&dir);
    }
}
