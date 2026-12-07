//! Lightweight Lua modding / script hook surface.
//!
//! Provides the host-side runtime contract for single-player Lua mods:
//! - Mod manifest discovery (`mod.json`: `name`, `enabled`, `script`)
//! - Event subscriptions (`frame`, `key`, `menu_open`, capped at 64/mod)
//! - Key-hold union (`hold_keys` / `release_keys`)
//! - Overlay draw command list (`Text`, `Rect`, capped at 1024 commands, `#RRGGBB[AA]` color parsing)
//! - Clamped runtime settings (`fps_cap`, `dlss_sharpness`, `panel`, `menu_scale`, `game_speed`)
//! - Trainer menu pages (`Toggle`, `Number`, `Action`)
//! - Safe byte-pattern scanner (`scan_pattern` with `??` wildcards)

use std::collections::{BTreeMap, BTreeSet};

pub const MAX_HANDLERS_PER_MOD: usize = 64;
pub const MAX_OVERLAY_COMMANDS: usize = 1024;
pub const MAX_OVERLAY_TEXT_LEN: usize = 300;
pub const MAX_MENU_PAGES: usize = 64;
pub const MAX_MENU_ITEMS_PER_PAGE: usize = 64;
pub const MAX_LABEL_LEN: usize = 48;

/// Mod manifest parsed from `mod.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModManifest {
    pub name: String,
    pub enabled: bool,
    pub script: String,
}

impl ModManifest {
    /// Minimal dependency-free parser for flat `mod.json` objects.
    pub fn parse_json(src: &str) -> Result<Self, String> {
        let name = extract_json_string(src, "name").ok_or("missing \"name\"")?;
        let script = extract_json_string(src, "script").unwrap_or_else(|| "main.lua".to_string());
        let enabled = extract_json_bool(src, "enabled").unwrap_or(false);
        Ok(Self {
            name,
            enabled,
            script,
        })
    }
}

fn extract_json_string(src: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = src.find(&needle)?;
    let rest = &src[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let after = after.strip_prefix('"')?;
    let end = after.find('"')?;
    Some(after[..end].to_string())
}

fn extract_json_bool(src: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\"");
    let pos = src.find(&needle)?;
    let rest = &src[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("true") {
        Some(true)
    } else if after.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

/// Supported mod event kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModEventKind {
    Frame,
    Key,
    MenuOpen,
}

impl ModEventKind {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "frame" => Some(Self::Frame),
            "key" => Some(Self::Key),
            "menu_open" => Some(Self::MenuOpen),
            _ => None,
        }
    }
}

/// RGBA color (0..=255 per channel).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba {
    pub const WHITE: Self = Self {
        r: 255,
        g: 255,
        b: 255,
        a: 255,
    };
    pub const TRANSLUCENT_BLACK: Self = Self {
        r: 0,
        g: 0,
        b: 0,
        a: 150,
    };

    /// Parse `#RRGGBB` or `#RRGGBBAA`.
    pub fn parse_hex(s: &str) -> Option<Self> {
        let hex = s.strip_prefix('#')?;
        match hex.len() {
            6 => Some(Self {
                r: u8::from_str_radix(&hex[0..2], 16).ok()?,
                g: u8::from_str_radix(&hex[2..4], 16).ok()?,
                b: u8::from_str_radix(&hex[4..6], 16).ok()?,
                a: 255,
            }),
            8 => Some(Self {
                r: u8::from_str_radix(&hex[0..2], 16).ok()?,
                g: u8::from_str_radix(&hex[2..4], 16).ok()?,
                b: u8::from_str_radix(&hex[4..6], 16).ok()?,
                a: u8::from_str_radix(&hex[6..8], 16).ok()?,
            }),
            _ => None,
        }
    }
}

/// Overlay draw command in 1080p virtual coordinates.
#[derive(Debug, Clone, PartialEq)]
pub enum OverlayCommand {
    Text {
        x: f32,
        y: f32,
        text: String,
        size: f32,
        color: Rgba,
    },
    Rect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        color: Rgba,
    },
}

/// Clamped runtime settings exposed to Lua mods.
#[derive(Debug, Clone, PartialEq)]
pub struct ModSettings {
    pub fps_cap: u32,
    pub dlss_sharpness: f32,
    pub panel: bool,
    pub menu_scale: f32,
    pub game_speed: f32,
}

impl Default for ModSettings {
    fn default() -> Self {
        Self {
            fps_cap: 0,
            dlss_sharpness: 0.5,
            panel: false,
            menu_scale: 1.0,
            game_speed: 1.0,
        }
    }
}

impl ModSettings {
    pub fn set_f32(&mut self, name: &str, value: f32) -> Result<(), String> {
        match name {
            "fps_cap" => self.fps_cap = (value.clamp(0.0, 1000.0)) as u32,
            "dlss_sharpness" => self.dlss_sharpness = value.clamp(0.0, 1.0),
            "menu_scale" => self.menu_scale = value.clamp(0.6, 1.6),
            "game_speed" => self.game_speed = value.clamp(0.1, 2.0),
            "panel" => self.panel = value != 0.0,
            other => return Err(format!("unknown setting: {other}")),
        }
        Ok(())
    }

    pub fn get_f32(&self, name: &str) -> Option<f32> {
        match name {
            "fps_cap" => Some(self.fps_cap as f32),
            "dlss_sharpness" => Some(self.dlss_sharpness),
            "menu_scale" => Some(self.menu_scale),
            "game_speed" => Some(self.game_speed),
            "panel" => Some(if self.panel { 1.0 } else { 0.0 }),
            _ => None,
        }
    }
}

/// Trainer menu item registered by a mod.
#[derive(Debug, Clone, PartialEq)]
pub enum MenuItem {
    Toggle {
        label: String,
        value: bool,
        help: String,
    },
    Number {
        label: String,
        value: f32,
        min: f32,
        max: f32,
        step: f32,
        suffix: String,
    },
    Action {
        label: String,
        help: String,
    },
}

/// A trainer menu page owned by a mod.
#[derive(Debug, Clone, Default)]
pub struct MenuPage {
    pub title: String,
    pub items: Vec<MenuItem>,
}

/// Host-side Lua mod runtime state.
#[derive(Default)]
pub struct LuaModHost {
    pub settings: ModSettings,
    overlay: Vec<OverlayCommand>,
    held_keys_by_mod: BTreeMap<String, BTreeSet<String>>,
    pages: Vec<MenuPage>,
}

impl LuaModHost {
    pub fn clear_overlay(&mut self) {
        self.overlay.clear();
    }

    pub fn push_text(&mut self, x: f32, y: f32, text: &str, size: f32, color: Rgba) -> bool {
        if self.overlay.len() >= MAX_OVERLAY_COMMANDS {
            return false;
        }
        let truncated: String = text.chars().take(MAX_OVERLAY_TEXT_LEN).collect();
        self.overlay.push(OverlayCommand::Text {
            x,
            y,
            text: truncated,
            size: size.clamp(6.0, 200.0),
            color,
        });
        true
    }

    pub fn push_rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: Rgba) -> bool {
        if self.overlay.len() >= MAX_OVERLAY_COMMANDS {
            return false;
        }
        self.overlay
            .push(OverlayCommand::Rect { x, y, w, h, color });
        true
    }

    pub fn overlay(&self) -> &[OverlayCommand] {
        &self.overlay
    }

    pub fn hold_keys(&mut self, mod_name: &str, keys: impl IntoIterator<Item = String>) {
        let set: BTreeSet<String> = keys.into_iter().collect();
        self.held_keys_by_mod.insert(mod_name.to_string(), set);
    }

    pub fn release_keys(&mut self, mod_name: &str) {
        self.held_keys_by_mod.remove(mod_name);
    }

    /// Union of keys held by all active mods.
    pub fn all_held_keys(&self) -> BTreeSet<String> {
        self.held_keys_by_mod
            .values()
            .flat_map(|s| s.iter().cloned())
            .collect()
    }

    pub fn add_page(&mut self, title: &str) -> Option<usize> {
        if self.pages.len() >= MAX_MENU_PAGES {
            return None;
        }
        let idx = self.pages.len();
        self.pages.push(MenuPage {
            title: title.chars().take(MAX_LABEL_LEN).collect(),
            items: Vec::new(),
        });
        Some(idx)
    }

    pub fn add_item(&mut self, page_idx: usize, item: MenuItem) -> bool {
        if let Some(page) = self.pages.get_mut(page_idx)
            && page.items.len() < MAX_MENU_ITEMS_PER_PAGE
        {
            page.items.push(item);
            return true;
        }
        false
    }

    pub fn pages(&self) -> &[MenuPage] {
        &self.pages
    }
}

/// Scan `haystack` for an IDA-style byte pattern (e.g. `"48 8B ?? 10"`).
/// Returns the first matching byte offset, if any.
pub fn scan_pattern(haystack: &[u8], pattern: &str) -> Option<usize> {
    let mut bytes: Vec<Option<u8>> = Vec::new();
    for tok in pattern.split_whitespace() {
        if tok == "?" || tok == "??" {
            bytes.push(None);
        } else {
            bytes.push(Some(u8::from_str_radix(tok, 16).ok()?));
        }
    }
    if bytes.is_empty() || bytes.len() > haystack.len() {
        return None;
    }
    'outer: for start in 0..=(haystack.len() - bytes.len()) {
        for (i, pat) in bytes.iter().enumerate() {
            if let Some(b) = pat
                && haystack[start + i] != *b
            {
                continue 'outer;
            }
        }
        return Some(start);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_manifest_and_hex_colors() {
        let m = ModManifest::parse_json(
            r#"{"name": "FPS Counter", "enabled": true, "script": "fps.lua"}"#,
        )
        .unwrap();
        assert_eq!(m.name, "FPS Counter");
        assert!(m.enabled);
        assert_eq!(m.script, "fps.lua");
        assert_eq!(
            Rgba::parse_hex("#FFE08A"),
            Some(Rgba {
                r: 0xFF,
                g: 0xE0,
                b: 0x8A,
                a: 0xFF
            })
        );
    }

    #[test]
    fn clamps_settings_and_scans_patterns() {
        let mut host = LuaModHost::default();
        host.settings.set_f32("game_speed", 5.0).unwrap();
        assert_eq!(host.settings.game_speed, 2.0);
        assert!(host.settings.set_f32("unknown", 1.0).is_err());

        host.hold_keys("a", ["W".into()]);
        host.hold_keys("b", ["Shift".into()]);
        assert_eq!(host.all_held_keys().len(), 2);
        host.release_keys("a");
        assert_eq!(host.all_held_keys().len(), 1);

        let mem = [0x90, 0x48, 0x8B, 0x05, 0x10, 0xCC];
        assert_eq!(scan_pattern(&mem, "48 8B ?? 10"), Some(1));
    }

    #[test]
    fn sandbox_policy_blocks_unsafe_globals_and_overlay_menu_toggles() {
        let policy = LuaSandboxPolicy::default();
        assert!(!policy.is_global_allowed("os"));
        assert!(!policy.is_global_allowed("io"));
        assert!(!policy.is_global_allowed("debug"));
        assert!(policy.is_global_allowed("math"));
        assert!(policy.is_global_allowed("strata"));

        let mut menu = InGameOverlayMenu::default();
        assert!(!menu.visible);
        menu.toggle_f1();
        assert!(menu.visible);
        menu.move_selection(1);
        assert_eq!(menu.selected_index, 1);
        menu.toggle_f1();
        assert!(!menu.visible);
    }
}

/// Sandbox policy for single-player Lua mods: denies host OS/filesystem/debug
/// globals and bounds memory and per-callback instruction budgets.
#[derive(Debug, Clone)]
pub struct LuaSandboxPolicy {
    pub denied_globals: Vec<&'static str>,
    pub max_memory_bytes: usize,
    pub max_instructions_per_hook: u64,
}

impl Default for LuaSandboxPolicy {
    fn default() -> Self {
        Self {
            denied_globals: vec![
                "os", "io", "debug", "package", "dofile", "loadfile", "require",
            ],
            max_memory_bytes: 16 * 1024 * 1024,
            max_instructions_per_hook: 250_000,
        }
    }
}

impl LuaSandboxPolicy {
    pub fn is_global_allowed(&self, name: &str) -> bool {
        !self.denied_globals.contains(&name)
    }
}

/// Interactive in-game F1 settings overlay menu state.
#[derive(Debug, Clone)]
pub struct InGameOverlayMenu {
    pub visible: bool,
    pub selected_index: usize,
    pub entries: Vec<String>,
}

impl Default for InGameOverlayMenu {
    fn default() -> Self {
        Self {
            visible: false,
            selected_index: 0,
            entries: vec![
                "FPS Cap".into(),
                "Upscaler Mode".into(),
                "Sharpness".into(),
                "Game Speed".into(),
                "Overlay Scale".into(),
            ],
        }
    }
}

impl InGameOverlayMenu {
    pub fn toggle_f1(&mut self) {
        self.visible = !self.visible;
    }

    pub fn move_selection(&mut self, delta: isize) {
        if self.entries.is_empty() {
            return;
        }
        let len = self.entries.len() as isize;
        self.selected_index = ((self.selected_index as isize + delta).rem_euclid(len)) as usize;
    }
}
