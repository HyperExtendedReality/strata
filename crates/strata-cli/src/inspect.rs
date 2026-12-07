//! Game-directory PE inspection, `MicrosoftGame.config` parsing, DLL-grouped import census,
//! and dry-run memory map (`strata-cli inspect <game-dir-or-exe> [--map]`, Item 7.4).

use std::path::{Path, PathBuf};

/// Parsed metadata from `MicrosoftGame.config`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MicrosoftGameConfig {
    pub identity_name: Option<String>,
    pub title_id: Option<String>,
    pub executable: Option<String>,
    pub display_name: Option<String>,
}

/// Extracts an XML attribute value like `Name="..."` from a tag substring.
fn extract_xml_attr(xml: &str, tag: &str, attr: &str) -> Option<String> {
    let mut search = xml;
    let needle_tag = format!("<{tag}");
    while let Some(pos) = search.find(&needle_tag) {
        let rest = &search[pos + needle_tag.len()..];
        let next_ch = rest.chars().next();
        if matches!(next_ch, Some(' ' | '\t' | '\r' | '\n' | '>' | '/')) {
            let tag_end = rest.find('>')?;
            let header = &rest[..tag_end];
            let needle = format!("{attr}=\"");
            if let Some(attr_start) = header.find(&needle) {
                let tail = &header[attr_start + needle.len()..];
                let attr_end = tail.find('"')?;
                return Some(tail[..attr_end].to_string());
            }
        }
        search = rest;
    }
    None
}

/// Extracts inner text `<Tag>value</Tag>`.
fn extract_xml_text(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)?;
    let val = xml[start..start + end].trim();
    if val.is_empty() {
        None
    } else {
        Some(val.to_string())
    }
}

/// Parses `MicrosoftGame.config` XML text for title identity and primary executable.
pub fn parse_microsoft_game_config(xml: &str) -> MicrosoftGameConfig {
    MicrosoftGameConfig {
        identity_name: extract_xml_attr(xml, "Identity", "Name"),
        title_id: extract_xml_text(xml, "TitleId"),
        executable: extract_xml_attr(xml, "Executable", "Name"),
        display_name: extract_xml_attr(xml, "ShellVisuals", "DefaultDisplayName"),
    }
}

/// Resolves a `<game-dir>` or direct `.exe`/`.dll` path into `(pe_path, optional_config)`.
pub fn resolve_inspect_target(
    input: &Path,
) -> Result<(PathBuf, Option<MicrosoftGameConfig>), String> {
    if input.is_file() {
        let cfg = input
            .parent()
            .map(|p| p.join("MicrosoftGame.config"))
            .filter(|p| p.is_file())
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|xml| parse_microsoft_game_config(&xml));
        return Ok((input.to_path_buf(), cfg));
    }
    if !input.is_dir() {
        return Err(format!("path does not exist: {}", input.display()));
    }
    let cfg_path = input.join("MicrosoftGame.config");
    let cfg = if cfg_path.is_file() {
        let xml = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        Some(parse_microsoft_game_config(&xml))
    } else {
        None
    };
    if let Some(exe) = cfg.as_ref().and_then(|c| c.executable.as_deref()) {
        let candidate = input.join(exe);
        if candidate.is_file() {
            return Ok((candidate, cfg));
        }
    }
    // Fallback: first .exe in the directory
    if let Ok(entries) = std::fs::read_dir(input) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
            {
                return Ok((p, cfg));
            }
        }
    }
    Err(format!(
        "no executable found in game directory {}",
        input.display()
    ))
}

/// Dry-run virtual memory map row for a PE section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DryRunMapRow {
    pub name: String,
    pub va_start: u64,
    pub va_end: u64,
    pub size_bytes: u32,
    pub permissions: String,
}

/// Builds a dry-run memory map from PE image base and section headers.
#[cfg(windows)]
pub fn build_dry_run_map(info: &strata_hle::pe::Pe64Info) -> Vec<DryRunMapRow> {
    info.sections
        .iter()
        .map(|s| {
            let va_start = info.image_base.saturating_add(s.virtual_addr as u64);
            let size = s.virtual_size.max(s.raw_size);
            let va_end = va_start.saturating_add(size as u64);
            let r = if (s.characteristics & 0x4000_0000) != 0 {
                'R'
            } else {
                '-'
            };
            let w = if (s.characteristics & 0x8000_0000) != 0 {
                'W'
            } else {
                '-'
            };
            let x = if (s.characteristics & 0x2000_0000) != 0 {
                'X'
            } else {
                '-'
            };
            DryRunMapRow {
                name: s.name.clone(),
                va_start,
                va_end,
                size_bytes: size,
                permissions: format!("{r}{w}{x}"),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_microsoft_game_config_xml() {
        let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<Game configVersion="1">
  <Identity Name="Contoso.SampleTitle" Publisher="CN=Test" Version="1.0.0.0"/>
  <TitleId>1234ABCD</TitleId>
  <ExecutableList>
    <Executable Name="game_scarlett.exe" Id="Game"/>
  </ExecutableList>
  <ShellVisuals DefaultDisplayName="Sample Title"/>
</Game>"#;
        let cfg = parse_microsoft_game_config(xml);
        assert_eq!(cfg.identity_name.as_deref(), Some("Contoso.SampleTitle"));
        assert_eq!(cfg.title_id.as_deref(), Some("1234ABCD"));
        assert_eq!(cfg.executable.as_deref(), Some("game_scarlett.exe"));
        assert_eq!(cfg.display_name.as_deref(), Some("Sample Title"));
    }
}
