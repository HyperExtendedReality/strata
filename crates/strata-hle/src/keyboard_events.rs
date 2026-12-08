//! Full keyboard event injection/translation, dynamic keyboard key-cap prompts
//! from `bindings.ini`, and file-triggered autonomous gamepad A-button test pulse.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use crate::gameinput::{BTN_A, GamepadState};

/// Kind of keyboard event injected into the translator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyboardEventKind {
    KeyDown,
    KeyUp,
}

/// Translated keyboard event carrying Win32 VK, AT/PS2 scan code, and USB HID usage ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyboardEvent {
    pub kind: KeyboardEventKind,
    pub vk: u8,
    pub scan_code: u16,
    pub hid_usage: u8,
    pub is_repeat: bool,
}

/// Translates a Win32 Virtual-Key code (`VK_*`) to its USB HID Keyboard Usage ID.
pub fn vk_to_hid_usage(vk: u8) -> u8 {
    match vk {
        0x41..=0x5A => (vk - 0x41) + 0x04, // A..Z -> 0x04..0x1D
        0x31..=0x39 => (vk - 0x31) + 0x1E, // 1..9 -> 0x1E..0x26
        0x30 => 0x27,                      // 0
        0x0D => 0x28,                      // Enter
        0x1B => 0x29,                      // Escape
        0x08 => 0x2A,                      // Backspace
        0x09 => 0x2B,                      // Tab
        0x20 => 0x2C,                      // Space
        0xBD => 0x2D,                      // -
        0xBB => 0x2E,                      // =
        0xDB => 0x2F,                      // [
        0xDD => 0x30,                      // ]
        0xDC => 0x31,                      // \
        0xBA => 0x33,                      // ;
        0xDE => 0x34,                      // '
        0xC0 => 0x35,                      // `
        0xBC => 0x36,                      // ,
        0xBE => 0x37,                      // .
        0xBF => 0x38,                      // /
        0x14 => 0x39,                      // Caps Lock
        0x70..=0x7B => (vk - 0x70) + 0x3A, // F1..F12 -> 0x3A..0x45
        0x2D => 0x49,                      // Insert
        0x24 => 0x4A,                      // Home
        0x21 => 0x4B,                      // PageUp
        0x2E => 0x4C,                      // Delete
        0x23 => 0x4D,                      // End
        0x22 => 0x4E,                      // PageDown
        0x27 => 0x4F,                      // Right
        0x25 => 0x50,                      // Left
        0x28 => 0x51,                      // Down
        0x26 => 0x52,                      // Up
        0xA2 | 0x11 => 0xE0,               // Left Ctrl
        0xA0 | 0x10 => 0xE1,               // Left Shift
        0xA4 | 0x12 => 0xE2,               // Left Alt
        0xA3 => 0xE4,                      // Right Ctrl
        0xA1 => 0xE5,                      // Right Shift
        0xA5 => 0xE6,                      // Right Alt
        _ => 0,
    }
}

/// Translates a Win32 Virtual-Key code to a standard Set-1 scan code.
pub fn vk_to_scancode(vk: u8) -> u16 {
    match vk {
        0x1B => 0x01,
        0x31..=0x39 => (vk - 0x31) as u16 + 0x02,
        0x30 => 0x0B,
        0x08 => 0x0E,
        0x09 => 0x0F,
        0x51 => 0x10, // Q
        0x57 => 0x11, // W
        0x45 => 0x12, // E
        0x52 => 0x13, // R
        0x54 => 0x14, // T
        0x59 => 0x15, // Y
        0x55 => 0x16, // U
        0x49 => 0x17, // I
        0x4F => 0x18, // O
        0x50 => 0x19, // P
        0x0D => 0x1C, // Enter
        0xA2 | 0x11 => 0x1D,
        0x41 => 0x1E, // A
        0x53 => 0x1F, // S
        0x44 => 0x20, // D
        0x46 => 0x21, // F
        0x47 => 0x22, // G
        0x48 => 0x23, // H
        0x4A => 0x24, // J
        0x4B => 0x25, // K
        0x4C => 0x26, // L
        0xA0 | 0x10 => 0x2A,
        0x5A => 0x2C, // Z
        0x58 => 0x2D, // X
        0x43 => 0x2E, // C
        0x56 => 0x2F, // V
        0x42 => 0x30, // B
        0x4E => 0x31, // N
        0x4D => 0x32, // M
        0xA1 => 0x36,
        0xA4 | 0x12 => 0x38,
        0x20 => 0x39, // Space
        0x70..=0x79 => (vk - 0x70) as u16 + 0x3B,
        0x7A => 0x57,
        0x7B => 0x58,
        0x26 => 0xE048, // Up
        0x28 => 0xE050, // Down
        0x25 => 0xE04B, // Left
        0x27 => 0xE04D, // Right
        _ => 0,
    }
}

/// Stateful keyboard event injector and translator for GameInput.
#[derive(Debug, Default)]
pub struct KeyboardEventTranslator {
    pressed_vks: BTreeSet<u8>,
    queue: VecDeque<KeyboardEvent>,
}

impl KeyboardEventTranslator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn inject_key_down(&mut self, vk: u8) {
        let is_repeat = !self.pressed_vks.insert(vk);
        self.queue.push_back(KeyboardEvent {
            kind: KeyboardEventKind::KeyDown,
            vk,
            scan_code: vk_to_scancode(vk),
            hid_usage: vk_to_hid_usage(vk),
            is_repeat,
        });
    }

    pub fn inject_key_up(&mut self, vk: u8) {
        self.pressed_vks.remove(&vk);
        self.queue.push_back(KeyboardEvent {
            kind: KeyboardEventKind::KeyUp,
            vk,
            scan_code: vk_to_scancode(vk),
            hid_usage: vk_to_hid_usage(vk),
            is_repeat: false,
        });
    }

    pub fn drain_events(&mut self) -> Vec<KeyboardEvent> {
        self.queue.drain(..).collect()
    }

    pub fn pressed_vks(&self) -> Vec<u8> {
        self.pressed_vks.iter().copied().collect()
    }
}

/// Active HUD prompt glyph mode (auto-switched on keyboard vs gamepad input).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptMode {
    Gamepad,
    KeyboardMouse,
}

/// Dynamic keyboard key-cap prompt mapper parsed from `bindings.ini`.
#[derive(Debug, Clone)]
pub struct KeyPromptMapper {
    mode: PromptMode,
    /// Uppercase Xbox button name (e.g. `"A"`, `"LB"`, `"START"`) -> PC key-cap label.
    bindings: BTreeMap<String, String>,
}

impl Default for KeyPromptMapper {
    fn default() -> Self {
        let mut bindings = BTreeMap::new();
        for (btn, key) in [
            ("A", "SPACE"),
            ("B", "ESC"),
            ("X", "R"),
            ("Y", "F"),
            ("LB", "Q"),
            ("RB", "E"),
            ("LT", "RMB"),
            ("RT", "LMB"),
            ("START", "ESC"),
            ("BACK", "TAB"),
        ] {
            bindings.insert(btn.to_string(), key.to_string());
        }
        Self {
            mode: PromptMode::Gamepad,
            bindings,
        }
    }
}

impl KeyPromptMapper {
    /// Parses `bindings.ini` text (`BUTTON = KEY_LABEL` lines), overriding defaults.
    pub fn from_bindings_ini(ini: &str) -> Self {
        let mut mapper = Self::default();
        for raw_line in ini.lines() {
            let line = raw_line.trim();
            if line.is_empty()
                || line.starts_with('#')
                || line.starts_with(';')
                || line.starts_with('[')
            {
                continue;
            }
            if let Some((lhs, rhs)) = line.split_once('=') {
                let button = lhs.trim().to_ascii_uppercase();
                let key_cap = rhs.trim().to_ascii_uppercase();
                if !button.is_empty() && !key_cap.is_empty() {
                    mapper.bindings.insert(button, key_cap);
                }
            }
        }
        mapper
    }

    pub fn on_keyboard_input(&mut self) {
        self.mode = PromptMode::KeyboardMouse;
    }

    pub fn on_gamepad_input(&mut self) {
        self.mode = PromptMode::Gamepad;
    }

    pub fn mode(&self) -> PromptMode {
        self.mode
    }

    /// Returns the display label for `xbox_button` in the current prompt mode.
    pub fn prompt_label<'a>(&'a self, xbox_button: &'a str) -> &'a str {
        if self.mode == PromptMode::Gamepad {
            return xbox_button;
        }
        let upper = xbox_button.to_ascii_uppercase();
        self.bindings
            .get(&upper)
            .map(String::as_str)
            .unwrap_or(xbox_button)
    }
}

/// Parses `STRATA_IME_ENGLISH` (`0` / `false` disables automatic English keyboard
/// layout / IME lock; default `true`).
pub fn parse_ime_english(val: Option<&str>) -> bool {
    !matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Returns whether automatic English keyboard layout / IME lock is enabled
/// (`STRATA_IME_ENGLISH`, default `true`).
pub fn ime_english_enabled() -> bool {
    parse_ime_english(crate::envx::var("STRATA_IME_ENGLISH").ok().as_deref())
}

/// Returns `true` when Windows IME detachment (`ImmAssociateContextEx`) is
/// enabled (`STRATA_IME_DETACH`, default `true`).
pub fn ime_detach_enabled() -> bool {
    crate::envx::var("STRATA_IME_DETACH")
        .ok()
        .map(|v| {
            let t = v.trim();
            t != "0" && !t.eq_ignore_ascii_case("false")
        })
        .unwrap_or(true)
}

/// Detaches the Windows IME context from `hwnd` via `imm32.dll`'s
/// `ImmAssociateContextEx(hwnd, NULL, 0)` so CJK IMEs do not intercept
/// gameplay keys even when `en-US` (`00000409`) is not installed.
pub fn detach_ime(hwnd: *mut std::ffi::c_void) -> bool {
    if !ime_detach_enabled() || hwnd.is_null() {
        return false;
    }
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn LoadLibraryA(name: *const i8) -> *mut std::ffi::c_void;
            fn GetProcAddress(
                module: *mut std::ffi::c_void,
                proc_name: *const i8,
            ) -> *const std::ffi::c_void;
        }
        type ImmAssociateContextExFn =
            unsafe extern "system" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, u32) -> i32;
        // SAFETY: dynamically resolves `ImmAssociateContextEx` from system `imm32.dll`.
        unsafe {
            let module = LoadLibraryA(c"imm32.dll".as_ptr());
            if module.is_null() {
                return false;
            }
            let proc = GetProcAddress(module, c"ImmAssociateContextEx".as_ptr());
            if proc.is_null() {
                return false;
            }
            let func: ImmAssociateContextExFn = std::mem::transmute(proc);
            func(hwnd, std::ptr::null_mut(), 0) != 0
        }
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd;
        false
    }
}

/// Switches the process keyboard layout / IME to US English (`00000409`) when
/// `STRATA_IME_ENGLISH` is enabled so non-Latin IMEs do not hijack WASD or
/// hotkey gameplay input. Returns `true` if the English layout was activated.
pub fn apply_english_ime_lock() -> bool {
    if !ime_english_enabled() {
        return false;
    }
    #[cfg(windows)]
    {
        const KLF_ACTIVATE: u32 = 0x0000_0001;
        const KLF_SETFORPROCESS: u32 = 0x0000_0100;
        unsafe extern "system" {
            fn LoadKeyboardLayoutA(pwsz_klid: *const u8, flags: u32) -> isize;
        }
        let hkl = unsafe {
            LoadKeyboardLayoutA(b"00000409\0".as_ptr(), KLF_ACTIVATE | KLF_SETFORPROCESS)
        };
        hkl != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// File-triggered autonomous gamepad A-button test pulse (`STRATA_A_PULSE_FILE` /
/// `STRATA_A_PULSE_FILE`). When the trigger file appears on disk, it is deleted
/// and `BTN_A` is held for `pulse_frames` consecutive frames.
#[derive(Debug, Clone)]
pub struct FileTriggerAPulse {
    trigger_path: PathBuf,
    pulse_frames: u32,
    remaining_frames: u32,
}

impl FileTriggerAPulse {
    pub fn new(trigger_path: impl Into<PathBuf>, pulse_frames: u32) -> Self {
        Self {
            trigger_path: trigger_path.into(),
            pulse_frames: pulse_frames.max(1),
            remaining_frames: 0,
        }
    }

    pub fn from_env() -> Option<Self> {
        let path = crate::envx::var("STRATA_A_PULSE_FILE").ok()?;
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return None;
        }
        Some(Self::new(trimmed, 6))
    }

    pub fn trigger_path(&self) -> &Path {
        &self.trigger_path
    }

    /// Polls the trigger file and applies `BTN_A` to `pad` if a pulse is active.
    /// Returns `true` if `BTN_A` was injected on this frame.
    pub fn poll_and_apply(&mut self, pad: &mut GamepadState) -> bool {
        if self.remaining_frames == 0 && self.trigger_path.exists() {
            let _ = std::fs::remove_file(&self.trigger_path);
            self.remaining_frames = self.pulse_frames;
        }
        if self.remaining_frames > 0 {
            pad.buttons |= BTN_A;
            self.remaining_frames -= 1;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyboard_translator_maps_vk_to_scancode_and_hid() {
        let mut tr = KeyboardEventTranslator::new();
        tr.inject_key_down(0x57); // W
        tr.inject_key_down(0x57); // repeat
        tr.inject_key_up(0x57);

        let events = tr.drain_events();
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].scan_code, 0x11);
        assert_eq!(events[0].hid_usage, 0x1A);
        assert!(!events[0].is_repeat);
        assert!(events[1].is_repeat);
        assert_eq!(events[2].kind, KeyboardEventKind::KeyUp);
        assert!(tr.pressed_vks().is_empty());
    }

    #[test]
    fn dynamic_kb_prompts_parse_bindings_ini_and_auto_switch() {
        let ini = "\
# Custom bindings
[Controls]
A = ENTER
Y = E
";
        let mut mapper = KeyPromptMapper::from_bindings_ini(ini);
        assert_eq!(mapper.mode(), PromptMode::Gamepad);
        assert_eq!(mapper.prompt_label("A"), "A");

        mapper.on_keyboard_input();
        assert_eq!(mapper.prompt_label("A"), "ENTER");
        assert_eq!(mapper.prompt_label("Y"), "E");
        assert_eq!(mapper.prompt_label("RB"), "E"); // default preserved

        mapper.on_gamepad_input();
        assert_eq!(mapper.prompt_label("A"), "A");
    }

    #[test]
    fn file_trigger_a_pulse_consumes_file_and_pulses_a_button() {
        let path =
            std::env::temp_dir().join(format!("strata_a_pulse_test_{}.trig", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut pulse = FileTriggerAPulse::new(&path, 2);

        let mut pad = GamepadState::default();
        assert!(!pulse.poll_and_apply(&mut pad));
        assert_eq!(pad.buttons & BTN_A, 0);

        std::fs::write(&path, b"1").unwrap();
        assert!(pulse.poll_and_apply(&mut pad));
        assert_ne!(pad.buttons & BTN_A, 0);
        assert!(!path.exists());

        let mut pad2 = GamepadState::default();
        assert!(pulse.poll_and_apply(&mut pad2));
        assert_ne!(pad2.buttons & BTN_A, 0);

        let mut pad3 = GamepadState::default();
        assert!(!pulse.poll_and_apply(&mut pad3));
        assert_eq!(pad3.buttons & BTN_A, 0);
    }

    #[test]
    fn ime_english_env_parsing() {
        assert!(parse_ime_english(None));
        assert!(parse_ime_english(Some("1")));
        assert!(parse_ime_english(Some("true")));
        assert!(!parse_ime_english(Some("0")));
        assert!(!parse_ime_english(Some("false")));
        assert!(!parse_ime_english(Some("off")));
    }
}
