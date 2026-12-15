//! Real GameInput HLE (`IGameInput`, `IGameInputDevice`, `IGameInputReading`)
//! with physical controllers (XInput), keyboard and mouse polling, rumble,
//! reading history, and device enumeration.

use std::collections::{BTreeSet, VecDeque};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

/// Bitflags matching GameInputKind (public `GameInput.h` v0). `0x0002_0000`
/// is `GameInputKindFlightStick`; the gamepad bit is `0x0004_0000`.
pub const GAME_INPUT_KIND_GAMEPAD: u32 = 0x0004_0000;
pub const GAME_INPUT_KIND_KEYBOARD: u32 = 0x0000_0010;
pub const GAME_INPUT_KIND_MOUSE: u32 = 0x0000_0020;
pub const GAME_INPUT_KIND_UI_NAVIGATION: u32 = 0x0100_0000;

/// `GameInputDeviceStatus` bits reported for Strata's always-present devices.
pub const DEVICE_STATUS_CONNECTED: u32 = 0x0000_0001;
pub const DEVICE_STATUS_INPUT_ENABLED: u32 = 0x0000_0002;

/// Bitflags matching GameInputGamepadButtons.
pub const BTN_MENU: u32 = 0x0000_0001;
pub const BTN_VIEW: u32 = 0x0000_0002;
pub const BTN_A: u32 = 0x0000_0004;
pub const BTN_B: u32 = 0x0000_0008;
pub const BTN_X: u32 = 0x0000_0010;
pub const BTN_Y: u32 = 0x0000_0020;
pub const BTN_DPAD_UP: u32 = 0x0000_0040;
pub const BTN_DPAD_DOWN: u32 = 0x0000_0080;
pub const BTN_DPAD_LEFT: u32 = 0x0000_0100;
pub const BTN_DPAD_RIGHT: u32 = 0x0000_0200;
pub const BTN_LEFT_SHOULDER: u32 = 0x0000_0400;
pub const BTN_RIGHT_SHOULDER: u32 = 0x0000_0800;
pub const BTN_LEFT_THUMB: u32 = 0x0000_1000;
pub const BTN_RIGHT_THUMB: u32 = 0x0000_2000;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GamepadState {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_thumbstick_x: f32,
    pub left_thumbstick_y: f32,
    pub right_thumbstick_x: f32,
    pub right_thumbstick_y: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MouseState {
    pub buttons: u32,
    pub position_x: i64,
    pub position_y: i64,
    pub wheel_x: i64,
    pub wheel_y: i64,
}

#[derive(Debug, Clone)]
pub struct InputReading {
    pub id: u64,
    pub timestamp_us: u64,
    pub kind: u32,
    pub device_id: u32,
    pub gamepad: GamepadState,
    pub mouse: MouseState,
    pub keys_down: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct InputDeviceInfo {
    pub id: u32,
    pub name: String,
    pub supported_kinds: u32,
    pub connected: bool,
}

#[cfg(windows)]
unsafe extern "system" {
    fn GetAsyncKeyState(vkey: i32) -> i16;
    fn GetCursorPos(point: *mut i32) -> i32;
}

/// Periodic safety resync interval (ms) to reconcile any missed key-up events.
pub const RAW_INPUT_RESYNC_MS: u64 = 256;

/// Event-driven `RIDEV_INPUTSINK` keyboard state tracker with 256 ms safety
/// resync and automatic fallback to `GetAsyncKeyState` if raw input is unavailable.
#[derive(Debug)]
pub struct RawInputKeyboard {
    keys_down: [bool; 256],
    registered: bool,
    last_resync_ms: u64,
    /// Unix hosts read keyboards through evdev instead of Raw Input.
    #[cfg(not(windows))]
    evdev: crate::linux_input::EvdevKeyboards,
}

impl Default for RawInputKeyboard {
    fn default() -> Self {
        Self::new()
    }
}

impl RawInputKeyboard {
    pub fn new() -> Self {
        Self {
            keys_down: [false; 256],
            registered: false,
            last_resync_ms: 0,
            #[cfg(not(windows))]
            evdev: crate::linux_input::EvdevKeyboards::new(),
        }
    }

    /// Registers a `RIDEV_INPUTSINK` keyboard device for `hwnd` (returns `false`
    /// and triggers automatic fallback if registration fails or `hwnd` is null).
    pub fn register_sink(&mut self, hwnd: *mut std::ffi::c_void) -> bool {
        #[cfg(windows)]
        {
            if hwnd.is_null() {
                self.registered = false;
                return false;
            }
            let dev = RawInputDevice {
                usage_page: 0x01, // HID_USAGE_PAGE_GENERIC
                usage: 0x06,      // HID_USAGE_GENERIC_KEYBOARD
                flags: RIDEV_INPUTSINK,
                hwnd_target: hwnd as isize,
            };
            let ok = unsafe {
                RegisterRawInputDevices(&dev, 1, std::mem::size_of::<RawInputDevice>() as u32) != 0
            };
            self.registered = ok;
            if ok {
                let _ = crate::keyboard_events::apply_english_ime_lock();
            }
            ok
        }
        #[cfg(not(windows))]
        {
            // No window handle on a Unix host: read the keyboards directly.
            let _ = hwnd;
            self.registered = self.evdev.scan() > 0;
            self.registered
        }
    }

    /// Applies an event-driven raw keyboard make/break event.
    pub fn on_raw_key(&mut self, vk: u8, pressed: bool) {
        self.keys_down[vk as usize] = pressed;
    }

    pub fn is_registered(&self) -> bool {
        self.registered
    }

    /// Returns `true` when the 256 ms safety resync interval has elapsed.
    pub fn needs_resync(&self, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.last_resync_ms) >= RAW_INPUT_RESYNC_MS
    }

    /// Performs a safety resync (or full fallback poll when raw input is not
    /// registered) and returns the currently pressed VK codes.
    pub fn snapshot_keys(&mut self, now_ms: u64) -> Vec<u8> {
        #[cfg(windows)]
        if !self.registered || self.needs_resync(now_ms) {
            self.last_resync_ms = now_ms;
            for vk in 0x08..0xFF {
                self.keys_down[vk] = unsafe { (GetAsyncKeyState(vk as i32) as u16 & 0x8000) != 0 };
            }
        }
        #[cfg(not(windows))]
        {
            self.evdev.poll(&mut self.keys_down, now_ms);
            if self.needs_resync(now_ms) {
                self.last_resync_ms = now_ms;
            }
        }
        (0x08..0xFF)
            .filter(|&vk| self.keys_down[vk])
            .map(|vk| vk as u8)
            .collect()
    }
}

/// Returns `true` when `STRATA_MNK_PROMPTS=1` is set to display Mouse & Keyboard
/// button glyphs instead of Xbox controller icons.
pub fn use_mnk_prompts() -> bool {
    crate::envx::var("STRATA_MNK_PROMPTS").is_ok_and(|v| v.trim() == "1")
}

/// Maps an Xbox `GameInputGamepadButtons` bit to its PC Mouse & Keyboard glyph label.
pub const fn mnk_prompt_glyph(button: u32) -> &'static str {
    match button {
        BTN_A => "Space",
        BTN_B => "Esc",
        BTN_X => "E",
        BTN_Y => "F",
        BTN_MENU => "Tab",
        BTN_VIEW => "M",
        BTN_LEFT_SHOULDER => "Q",
        BTN_RIGHT_SHOULDER => "R",
        BTN_LEFT_THUMB => "LShift",
        BTN_RIGHT_THUMB => "C",
        BTN_DPAD_UP => "Up",
        BTN_DPAD_DOWN => "Down",
        BTN_DPAD_LEFT => "Left",
        BTN_DPAD_RIGHT => "Right",
        _ => "",
    }
}

/// Active controller family for live HUD prompt glyph selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControllerFamily {
    Xbox,
    PlayStation,
    KeyboardMouse,
}

/// Maps a `GameInputGamepadButtons` bit to its PlayStation glyph label.
pub const fn ps_prompt_glyph(button: u32) -> &'static str {
    match button {
        BTN_A => "Cross",
        BTN_B => "Circle",
        BTN_X => "Square",
        BTN_Y => "Triangle",
        BTN_MENU => "Options",
        BTN_VIEW => "Create",
        BTN_LEFT_SHOULDER => "L1",
        BTN_RIGHT_SHOULDER => "R1",
        BTN_LEFT_THUMB => "L3",
        BTN_RIGHT_THUMB => "R3",
        BTN_DPAD_UP => "D-Up",
        BTN_DPAD_DOWN => "D-Down",
        BTN_DPAD_LEFT => "D-Left",
        BTN_DPAD_RIGHT => "D-Right",
        _ => "",
    }
}

/// Maps a `GameInputGamepadButtons` bit to its Xbox glyph label.
pub const fn xbox_prompt_glyph(button: u32) -> &'static str {
    match button {
        BTN_A => "A",
        BTN_B => "B",
        BTN_X => "X",
        BTN_Y => "Y",
        BTN_MENU => "Menu",
        BTN_VIEW => "View",
        BTN_LEFT_SHOULDER => "LB",
        BTN_RIGHT_SHOULDER => "RB",
        BTN_LEFT_THUMB => "LS",
        BTN_RIGHT_THUMB => "RS",
        BTN_DPAD_UP => "D-Up",
        BTN_DPAD_DOWN => "D-Down",
        BTN_DPAD_LEFT => "D-Left",
        BTN_DPAD_RIGHT => "D-Right",
        _ => "",
    }
}

/// Returns the prompt glyph label for `button` in `family`.
pub const fn prompt_glyph_for_family(family: ControllerFamily, button: u32) -> &'static str {
    match family {
        ControllerFamily::Xbox => xbox_prompt_glyph(button),
        ControllerFamily::PlayStation => ps_prompt_glyph(button),
        ControllerFamily::KeyboardMouse => mnk_prompt_glyph(button),
    }
}

/// Resolves the active controller family and deduplicates mirrored Sony pads
/// (e.g. DS4Windows / Steam Input exposing a DualSense/DualShock 4 as both
/// XInput and raw Sony HID simultaneously).
///
/// Returns `(family, suppress_hid_duplicate)` where `suppress_hid_duplicate` is
/// `true` when XInput already mirrors the Sony pad so only one input source is
/// consumed while still displaying PlayStation glyphs.
pub fn deduplicate_mirrored_sony_pad(
    xinput_active: bool,
    hid_kind: Option<crate::hid_pad::PadKind>,
) -> (ControllerFamily, bool) {
    match (xinput_active, hid_kind) {
        (true, Some(crate::hid_pad::PadKind::DualSense | crate::hid_pad::PadKind::DualShock4)) => {
            (ControllerFamily::PlayStation, true)
        }
        (false, Some(crate::hid_pad::PadKind::DualSense | crate::hid_pad::PadKind::DualShock4)) => {
            (ControllerFamily::PlayStation, false)
        }
        (true, None) => (ControllerFamily::Xbox, false),
        (false, None) => (ControllerFamily::KeyboardMouse, false),
    }
}

/// Live mouse sensitivity (`STRATA_MOUSE_SENS`), invert-Y (`STRATA_MOUSE_INVERT_Y`),
/// and simulation time scale (`STRATA_TIME_SCALE`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveInputControls {
    pub mouse_sens: f32,
    pub mouse_invert_y: bool,
    pub time_scale: f32,
}

impl Default for LiveInputControls {
    fn default() -> Self {
        Self {
            mouse_sens: 1.0,
            mouse_invert_y: false,
            time_scale: 1.0,
        }
    }
}

impl LiveInputControls {
    pub fn parse(sens: Option<&str>, invert_y: Option<&str>, time_scale: Option<&str>) -> Self {
        let mouse_sens = sens
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(1.0, |v| v.clamp(0.05, 20.0));
        let mouse_invert_y = matches!(
            invert_y.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("1" | "true" | "on" | "yes")
        );
        let time_scale = time_scale
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(1.0, |v| v.clamp(0.05, 10.0));
        Self {
            mouse_sens,
            mouse_invert_y,
            time_scale,
        }
    }

    pub fn from_env() -> Self {
        Self::parse(
            crate::envx::var("STRATA_MOUSE_SENS").ok().as_deref(),
            crate::envx::var("STRATA_MOUSE_INVERT_Y").ok().as_deref(),
            crate::envx::var("STRATA_TIME_SCALE").ok().as_deref(),
        )
    }

    /// Converts raw mouse cursor deltas into right-thumbstick deltas applying
    /// sensitivity and optional Y-axis inversion.
    pub fn apply_mouse_delta(&self, dx: i64, dy: i64) -> (f32, f32) {
        const BASE_MOUSE_TO_STICK: f32 = 0.05;
        let scale = BASE_MOUSE_TO_STICK * self.mouse_sens;
        let y_sign = if self.mouse_invert_y { 1.0 } else { -1.0 };
        (dx as f32 * scale, dy as f32 * scale * y_sign)
    }

    /// Scales a raw microsecond timestamp by `time_scale`.
    pub fn scale_timestamp_us(&self, raw_us: u64) -> u64 {
        ((raw_us as f64) * (self.time_scale as f64))
            .round()
            .max(0.0) as u64
    }
}

/// Default scripted button/key press hold duration in seconds (`STRATA_PRESS_HOLD` / `PRESS_HOLD`).
pub const DEFAULT_PRESS_HOLD_SECS: f32 = 0.2;

/// Parses `STRATA_PRESS_HOLD` / `PRESS_HOLD` in seconds (default `0.2s`, clamped `0.01..=10.0`).
pub fn parse_press_hold_secs(val: Option<&str>) -> f32 {
    val.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(DEFAULT_PRESS_HOLD_SECS, |v| v.clamp(0.01, 10.0))
}

/// Reads the scripted press hold duration from `STRATA_PRESS_HOLD` (falling back to `PRESS_HOLD`).
pub fn press_hold_secs_from_env() -> f32 {
    let raw = crate::envx::var("STRATA_PRESS_HOLD")
        .ok()
        .or_else(|| crate::envx::var("PRESS_HOLD").ok());
    parse_press_hold_secs(raw.as_deref())
}

/// Gameplay-anchored gamepad + keyboard input frame for `STRATA_INPUT_RECORD`
/// and `STRATA_INPUT_PLAY`.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedInputFrame {
    pub gameplay_frame: u64,
    pub gamepad: GamepadState,
    pub keys_down: Vec<u8>,
}

/// Serializes and parses gameplay-anchored gamepad + keyboard input recordings.
#[derive(Debug, Default, Clone)]
pub struct InputRecorder {
    pub frames: Vec<RecordedInputFrame>,
}

impl InputRecorder {
    pub fn record(&mut self, gameplay_frame: u64, gamepad: GamepadState, keys_down: Vec<u8>) {
        self.frames.push(RecordedInputFrame {
            gameplay_frame,
            gamepad,
            keys_down,
        });
    }

    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for f in &self.frames {
            let keys: Vec<String> = f.keys_down.iter().map(|k| format!("{k:02x}")).collect();
            out.push_str(&format!(
                "frame:{} pad:{:08x},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3} keys:{}\n",
                f.gameplay_frame,
                f.gamepad.buttons,
                f.gamepad.left_trigger,
                f.gamepad.right_trigger,
                f.gamepad.left_thumbstick_x,
                f.gamepad.left_thumbstick_y,
                f.gamepad.right_thumbstick_x,
                f.gamepad.right_thumbstick_y,
                keys.join(","),
            ));
        }
        out
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut frames = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 3 {
                return Err(format!("invalid input record on line {}", idx + 1));
            }
            let gameplay_frame: u64 = parts[0]
                .strip_prefix("frame:")
                .ok_or_else(|| format!("missing frame: on line {}", idx + 1))?
                .parse()
                .map_err(|_| format!("invalid frame number on line {}", idx + 1))?;
            let pad_fields: Vec<&str> = parts[1]
                .strip_prefix("pad:")
                .ok_or_else(|| format!("missing pad: on line {}", idx + 1))?
                .split(',')
                .collect();
            if pad_fields.len() != 7 {
                return Err(format!("invalid pad fields on line {}", idx + 1));
            }
            let axis = |index: usize, min: f32, max: f32| -> Result<f32, String> {
                let value: f32 = pad_fields[index]
                    .parse()
                    .map_err(|_| format!("invalid pad value on line {}", idx + 1))?;
                if !value.is_finite() || !(min..=max).contains(&value) {
                    return Err(format!("out-of-range pad value on line {}", idx + 1));
                }
                Ok(value)
            };
            let gamepad = GamepadState {
                buttons: u32::from_str_radix(pad_fields[0], 16)
                    .map_err(|_| format!("invalid buttons on line {}", idx + 1))?,
                left_trigger: axis(1, 0.0, 1.0)?,
                right_trigger: axis(2, 0.0, 1.0)?,
                left_thumbstick_x: axis(3, -1.0, 1.0)?,
                left_thumbstick_y: axis(4, -1.0, 1.0)?,
                right_thumbstick_x: axis(5, -1.0, 1.0)?,
                right_thumbstick_y: axis(6, -1.0, 1.0)?,
            };
            let keys_str = parts[2]
                .strip_prefix("keys:")
                .ok_or_else(|| format!("missing keys: on line {}", idx + 1))?;
            let keys_down = if keys_str.is_empty() {
                Vec::new()
            } else {
                keys_str
                    .split(',')
                    .map(|hex| {
                        u8::from_str_radix(hex, 16)
                            .map_err(|_| format!("invalid key on line {}", idx + 1))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            frames.push(RecordedInputFrame {
                gameplay_frame,
                gamepad,
                keys_down,
            });
        }
        Ok(Self { frames })
    }

    /// Returns the recorded frame for `gameplay_frame` (used by `STRATA_INPUT_PLAY`).
    pub fn frame_at(&self, gameplay_frame: u64) -> Option<&RecordedInputFrame> {
        self.frames
            .iter()
            .rev()
            .find(|f| f.gameplay_frame <= gameplay_frame)
    }
}

/// XInput buttons → `GameInputGamepadButtons`.
pub fn gamepad_from_xinput(x: &crate::input::GamepadState) -> GamepadState {
    use crate::input as xi;
    let map = [
        (xi::BTN_MENU, BTN_MENU),
        (xi::BTN_VIEW, BTN_VIEW),
        (xi::BTN_A, BTN_A),
        (xi::BTN_B, BTN_B),
        (xi::BTN_X, BTN_X),
        (xi::BTN_Y, BTN_Y),
        (xi::BTN_DPAD_UP, BTN_DPAD_UP),
        (xi::BTN_DPAD_DOWN, BTN_DPAD_DOWN),
        (xi::BTN_DPAD_LEFT, BTN_DPAD_LEFT),
        (xi::BTN_DPAD_RIGHT, BTN_DPAD_RIGHT),
        (xi::BTN_LEFT_SHOULDER, BTN_LEFT_SHOULDER),
        (xi::BTN_RIGHT_SHOULDER, BTN_RIGHT_SHOULDER),
        (xi::BTN_LEFT_THUMB, BTN_LEFT_THUMB),
        (xi::BTN_RIGHT_THUMB, BTN_RIGHT_THUMB),
    ];
    GamepadState {
        buttons: map
            .iter()
            .filter(|(from, _)| x.buttons & from != 0)
            .fold(0, |acc, (_, to)| acc | to),
        left_trigger: x.left_trigger,
        right_trigger: x.right_trigger,
        left_thumbstick_x: x.left_stick_x,
        left_thumbstick_y: x.left_stick_y,
        right_thumbstick_x: x.right_stick_x,
        right_thumbstick_y: x.right_stick_y,
    }
}

/// Callback invoked when a matching [`InputReading`] is recorded.
pub type ReadingCallback = std::sync::Arc<dyn Fn(&InputReading) + Send + Sync>;

struct ReadingCallbackEntry {
    token: u64,
    device_id: Option<u32>,
    kind_mask: u32,
    callback: ReadingCallback,
}

/// Real GameInput subsystem managing virtual/host input devices and reading ring buffers.
pub struct GameInputManager {
    epoch: Instant,
    next_reading_id: u64,
    next_callback_token: u64,
    devices: Vec<InputDeviceInfo>,
    history: VecDeque<InputReading>,
    max_history: usize,
    reading_callbacks: Vec<ReadingCallbackEntry>,
    defer_callbacks: bool,
    pending_callbacks: Vec<(ReadingCallback, InputReading)>,
    current_gamepad: GamepadState,
    current_mouse: MouseState,
    #[cfg(windows)]
    mouse_baseline_valid: bool,
    current_keys: Vec<u8>,
    raw_keyboard: RawInputKeyboard,
    playback: Option<KeyPlayback>,
    spinner: strata_gpu::spin::CameraSpinner,
    a_pulse: Option<crate::keyboard_events::FileTriggerAPulse>,
    live_controls: LiveInputControls,
    press_hold_ms: u64,
    active_family: ControllerFamily,
    ime_locked: bool,
}

#[derive(Clone, Debug)]
struct KeyPlayback {
    events: VecDeque<(u64, u8, bool)>,
    pressed: BTreeSet<u8>,
    use_frames: bool,
}

static PLAYBACK: OnceLock<KeyPlayback> = OnceLock::new();

#[test]
fn playback_applies_events_in_frame_order() {
    let mut playback =
        KeyPlayback::parse("frame:3 W up\nframe:1 W down\nframe:3 0x20 down").unwrap();
    playback.advance(0, 10_000);
    assert!(playback.pressed.is_empty());
    playback.advance(1, 10_000);
    assert_eq!(playback.pressed, BTreeSet::from([b'W']));
    playback.advance(3, 10_000);
    assert_eq!(playback.pressed, BTreeSet::from([b' ']));
    assert!(KeyPlayback::parse("frame:0 W down\n100 W up").is_err());
}

#[test]
fn raw_input_keyboard_tracks_events_and_resync_interval() {
    let mut kb = RawInputKeyboard::new();
    assert!(!kb.is_registered());
    kb.on_raw_key(b'W', true);
    assert!(!kb.needs_resync(100));
    assert!(kb.needs_resync(RAW_INPUT_RESYNC_MS));
    assert_eq!(mnk_prompt_glyph(BTN_A), "Space");
    assert_eq!(mnk_prompt_glyph(BTN_X), "E");
}

#[test]
fn input_recorder_roundtrips_gameplay_anchored_frames() {
    let mut rec = InputRecorder::default();
    let gp = GamepadState {
        buttons: BTN_A | BTN_X,
        right_trigger: 0.75,
        left_thumbstick_y: 1.0,
        ..Default::default()
    };
    rec.record(10, gp, vec![b'W', b' ']);
    let text = rec.to_text();
    let parsed = InputRecorder::parse(&text).expect("valid recording");
    let frame = parsed.frame_at(12).expect("frame at 12");
    assert_eq!(frame.gameplay_frame, 10);
    assert_eq!(frame.gamepad.buttons, BTN_A | BTN_X);
    assert_eq!(frame.keys_down, vec![b'W', b' ']);
}

#[test]
fn input_recorder_rejects_invalid_controls() {
    for record in [
        "frame:1 pad:00000000,bad,0,0,0,0,0 keys:",
        "frame:1 pad:00000000,NaN,0,0,0,0,0 keys:",
        "frame:1 pad:00000000,1.1,0,0,0,0,0 keys:",
        "frame:1 pad:00000000,0,0,-1.1,0,0,0 keys:",
        "frame:1 pad:00000000,0,0,0,0,0,0 keys:57,nope",
    ] {
        assert!(InputRecorder::parse(record).is_err(), "accepted {record}");
    }
    assert!(InputRecorder::parse("frame:1 pad:00000000,1,0,-1,1,0,0 keys:57").is_ok());
}

#[test]
fn live_input_controls_mouse_sens_invert_y_and_time_scale() {
    let default_ctl = LiveInputControls::parse(None, None, None);
    assert_eq!(default_ctl.mouse_sens, 1.0);
    assert!(!default_ctl.mouse_invert_y);
    assert_eq!(default_ctl.time_scale, 1.0);
    let (sx, sy) = default_ctl.apply_mouse_delta(10, 10);
    assert!((sx - 0.5).abs() < 1e-6);
    assert!((sy + 0.5).abs() < 1e-6);
    assert_eq!(default_ctl.scale_timestamp_us(1_000), 1_000);

    let custom = LiveInputControls::parse(Some("2.0"), Some("1"), Some("0.5"));
    let (sx2, sy2) = custom.apply_mouse_delta(10, 10);
    assert!((sx2 - 1.0).abs() < 1e-6);
    assert!((sy2 - 1.0).abs() < 1e-6);
    assert_eq!(custom.scale_timestamp_us(1_000), 500);
}

#[test]
fn scripted_press_hold_duration_defaults_to_200ms_and_releases() {
    assert!((parse_press_hold_secs(None) - 0.2).abs() < 1e-6);
    assert!((parse_press_hold_secs(Some("0.5")) - 0.5).abs() < 1e-6);

    let mut playback = KeyPlayback::parse_with_hold_ms("100 A press", 200).unwrap();
    playback.advance(0, 99);
    assert!(playback.pressed.is_empty());
    playback.advance(0, 100);
    assert_eq!(playback.pressed, BTreeSet::from([b'A']));
    playback.advance(0, 299);
    assert_eq!(playback.pressed, BTreeSet::from([b'A']));
    playback.advance(0, 300);
    assert!(playback.pressed.is_empty());
}

#[test]
fn playstation_glyphs_and_mirrored_sony_pad_deduplication() {
    assert_eq!(
        prompt_glyph_for_family(ControllerFamily::PlayStation, BTN_A),
        "Cross"
    );
    assert_eq!(
        prompt_glyph_for_family(ControllerFamily::PlayStation, BTN_B),
        "Circle"
    );
    assert_eq!(prompt_glyph_for_family(ControllerFamily::Xbox, BTN_A), "A");
    assert_eq!(
        prompt_glyph_for_family(ControllerFamily::KeyboardMouse, BTN_A),
        "Space"
    );

    assert_eq!(
        deduplicate_mirrored_sony_pad(true, Some(crate::hid_pad::PadKind::DualSense)),
        (ControllerFamily::PlayStation, true)
    );
    assert_eq!(
        deduplicate_mirrored_sony_pad(false, Some(crate::hid_pad::PadKind::DualShock4)),
        (ControllerFamily::PlayStation, false)
    );
    assert_eq!(
        deduplicate_mirrored_sony_pad(true, None),
        (ControllerFamily::Xbox, false)
    );
    assert_eq!(
        deduplicate_mirrored_sony_pad(false, None),
        (ControllerFamily::KeyboardMouse, false)
    );
}

/// Set the keyboard input stream before launching a benchmark guest.
pub fn configure_key_playback(path: &Path) -> Result<(), String> {
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let playback = KeyPlayback::parse(&text)?;
    PLAYBACK
        .set(playback)
        .map_err(|_| "keyboard playback already configured".into())
}

impl KeyPlayback {
    fn parse(text: &str) -> Result<Self, String> {
        let hold_ms = (press_hold_secs_from_env() * 1000.0).round() as u64;
        Self::parse_with_hold_ms(text, hold_ms)
    }

    fn parse_with_hold_ms(text: &str, hold_ms: u64) -> Result<Self, String> {
        let mut use_frames = None;
        let mut events = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let fields: Vec<_> = line
                .split('#')
                .next()
                .unwrap_or_default()
                .split_whitespace()
                .collect();
            if fields.is_empty() {
                continue;
            }
            let invalid = || format!("invalid keyboard playback event on line {}", index + 1);
            let [time, key, action] = fields.as_slice() else {
                return Err(invalid());
            };
            let frames = time.starts_with("frame:");
            if use_frames.is_some_and(|previous| previous != frames) {
                return Err("keyboard playback cannot mix frame and millisecond timestamps".into());
            }
            use_frames = Some(frames);
            let timestamp: u64 = time
                .strip_prefix("frame:")
                .unwrap_or(time)
                .parse()
                .map_err(|_| invalid())?;
            let key = match key.as_bytes() {
                [key] if key.is_ascii_alphanumeric() => key.to_ascii_uppercase(),
                _ => key
                    .strip_prefix("0x")
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok())
                    .filter(|&key| (1..=0xfe).contains(&key))
                    .ok_or_else(invalid)?,
            };
            match action.to_ascii_lowercase().as_str() {
                "down" | "1" => events.push((timestamp, key, true)),
                "up" | "0" => events.push((timestamp, key, false)),
                "press" | "tap" => {
                    let hold_delta = if frames {
                        hold_ms.div_ceil(16).max(1)
                    } else {
                        hold_ms.max(1)
                    };
                    events.push((timestamp, key, true));
                    events.push((timestamp.saturating_add(hold_delta), key, false));
                }
                _ => return Err(invalid()),
            }
        }
        events.sort_by_key(|&(timestamp, _, _)| timestamp);
        Ok(Self {
            events: events.into(),
            pressed: BTreeSet::new(),
            use_frames: use_frames.unwrap_or(true),
        })
    }

    fn advance(&mut self, frame: u64, milliseconds: u64) {
        let until = if self.use_frames { frame } else { milliseconds };
        while self.events.front().is_some_and(|&(at, _, _)| at <= until) {
            let (_, key, down) = self.events.pop_front().unwrap();
            if down {
                self.pressed.insert(key);
            } else {
                self.pressed.remove(&key);
            }
        }
    }
}

impl Default for GameInputManager {
    fn default() -> Self {
        Self::new()
    }
}

impl GameInputManager {
    pub fn new() -> Self {
        let devices = vec![
            InputDeviceInfo {
                id: 1,
                name: "Strata Virtual Controller 0".into(),
                supported_kinds: GAME_INPUT_KIND_GAMEPAD | GAME_INPUT_KIND_UI_NAVIGATION,
                connected: true,
            },
            InputDeviceInfo {
                id: 2,
                name: "Strata Host Keyboard & Mouse".into(),
                supported_kinds: GAME_INPUT_KIND_KEYBOARD | GAME_INPUT_KIND_MOUSE,
                connected: true,
            },
        ];
        let ime_locked = crate::keyboard_events::apply_english_ime_lock();
        let press_hold_ms = (press_hold_secs_from_env() * 1000.0).round() as u64;
        Self {
            epoch: Instant::now(),
            next_reading_id: 1,
            next_callback_token: 1,
            devices,
            history: VecDeque::with_capacity(64),
            max_history: 64,
            reading_callbacks: Vec::new(),
            defer_callbacks: false,
            pending_callbacks: Vec::new(),
            current_gamepad: GamepadState::default(),
            current_mouse: MouseState::default(),
            #[cfg(windows)]
            mouse_baseline_valid: false,
            current_keys: Vec::new(),
            raw_keyboard: RawInputKeyboard::new(),
            playback: PLAYBACK.get().cloned(),
            spinner: strata_gpu::spin::CameraSpinner::from_env(),
            a_pulse: crate::keyboard_events::FileTriggerAPulse::from_env(),
            live_controls: LiveInputControls::from_env(),
            press_hold_ms,
            active_family: if use_mnk_prompts() {
                ControllerFamily::KeyboardMouse
            } else {
                ControllerFamily::Xbox
            },
            ime_locked,
        }
    }

    pub fn live_controls(&self) -> LiveInputControls {
        self.live_controls
    }

    pub fn set_live_controls(&mut self, controls: LiveInputControls) {
        self.live_controls = controls;
    }

    pub fn press_hold_ms(&self) -> u64 {
        self.press_hold_ms
    }

    pub fn set_press_hold_secs(&mut self, secs: f32) {
        self.press_hold_ms = (secs.clamp(0.01, 10.0) * 1000.0).round() as u64;
    }

    pub fn active_controller_family(&self) -> ControllerFamily {
        self.active_family
    }

    pub fn live_prompt_glyph(&self, button: u32) -> &'static str {
        prompt_glyph_for_family(self.active_family, button)
    }

    pub fn is_ime_locked(&self) -> bool {
        self.ime_locked
    }

    /// Configures a file-triggered autonomous A-button pulse (`STRATA_A_PULSE_FILE`).
    pub fn set_a_pulse(&mut self, pulse: Option<crate::keyboard_events::FileTriggerAPulse>) {
        self.a_pulse = pulse;
    }

    /// Polls the autonomous A-button trigger file and injects `BTN_A` into `gp` when active.
    pub fn apply_a_pulse(&mut self, gp: &mut GamepadState) -> bool {
        self.a_pulse.as_mut().is_some_and(|p| p.poll_and_apply(gp))
    }

    /// Replaces the automated camera-spin bench driver (`STRATA_SPIN`).
    pub fn set_spinner(&mut self, spinner: strata_gpu::spin::CameraSpinner) {
        self.spinner = spinner;
    }

    /// Applies one frame of automated `STRATA_SPIN` right-stick injection to `gp`.
    /// Returns `true` when the spinner actively overrode `right_thumbstick_x`.
    pub fn apply_camera_spin(&mut self, gp: &mut GamepadState) -> bool {
        if let Some(sx) = self.spinner.next_stick_x() {
            gp.right_thumbstick_x = sx.clamp(-1.0, 1.0);
            return true;
        }
        false
    }

    pub fn current_timestamp_us(&self) -> u64 {
        self.live_controls
            .scale_timestamp_us(self.epoch.elapsed().as_micros() as u64)
    }

    pub fn devices(&self) -> &[InputDeviceInfo] {
        &self.devices
    }

    /// Poll the host: the first connected XInput controller (a physical
    /// gamepad), else the keyboard mapped onto a virtual one; the whole
    /// keyboard; and the mouse.
    pub fn poll_host(&mut self) {
        let mut gp = GamepadState::default();
        let mut keys = Vec::new();
        let mouse_before = self.current_mouse;
        let scripted = self.playback.is_some();
        // Unfocused titles see neutral input (GameInput's default focus
        // policy) unless `STRATA_BACKGROUND=run`; scripted playback is exempt.
        let focused = scripted || crate::input::host_input_allowed();
        let pad = (!scripted).then(crate::input::first_controller).flatten();
        let hid = (!scripted).then(crate::hid_pad::first_pad).flatten();
        let (family, suppress_hid_dup) =
            deduplicate_mirrored_sony_pad(pad.is_some(), hid.map(|(k, _)| k));
        self.active_family = if use_mnk_prompts() {
            ControllerFamily::KeyboardMouse
        } else {
            family
        };
        if !focused {
            // Controllers stay detected (prompt family, device name) but
            // contribute no state while the title is in the background.
        } else if let Some((_, s)) = pad {
            gp = gamepad_from_xinput(&s.to_gamepad());
        } else if !suppress_hid_dup && let Some((_, s)) = hid {
            gp = gamepad_from_xinput(&s);
        }
        #[cfg(windows)]
        {
            let milliseconds = self.current_timestamp_us() / 1000;
            let mut cursor = [0i32; 2];
            let have_cursor =
                !scripted && focused && unsafe { GetCursorPos(cursor.as_mut_ptr()) } != 0;
            if let Some(playback) = &mut self.playback {
                playback.advance(crate::thunks::frame_counts().0, milliseconds);
                keys.extend(playback.pressed.iter().copied());
            } else {
                keys = self.raw_keyboard.snapshot_keys(milliseconds);
                if !focused {
                    keys.clear();
                }
            }
            let pressed = |vk: i32| -> bool {
                if let Some(playback) = &self.playback {
                    playback.pressed.contains(&(vk as u8))
                } else {
                    focused
                        && (keys.contains(&(vk as u8))
                            || unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 })
                }
            };
            // The keyboard presses the pad's buttons and moves its left stick
            // whether or not a controller is connected (as Darner and Larp
            // do): a virtual or idle controller (a streaming tool's virtual
            // pad, say) otherwise left the keyboard with no way to press A/X.
            // The arrows and the mouse drive the right stick only when no
            // controller is connected.
            {
                if pad.is_none() && hid.is_none() {
                    let k = |vk: u8| keys.contains(&vk);
                    if k(0x26) {
                        gp.right_thumbstick_y += 1.0;
                    }
                    if k(0x28) {
                        gp.right_thumbstick_y -= 1.0;
                    }
                    if k(0x25) {
                        gp.right_thumbstick_x -= 1.0;
                    }
                    if k(0x27) {
                        gp.right_thumbstick_x += 1.0;
                    }
                    if have_cursor && self.mouse_baseline_valid {
                        let (dx, dy) = (
                            cursor[0] as i64 - self.current_mouse.position_x,
                            cursor[1] as i64 - self.current_mouse.position_y,
                        );
                        let (sx, sy) = self.live_controls.apply_mouse_delta(dx, dy);
                        gp.right_thumbstick_x += sx;
                        gp.right_thumbstick_y += sy;
                    }
                    gp.right_thumbstick_x = gp.right_thumbstick_x.clamp(-1.0, 1.0);
                    gp.right_thumbstick_y = gp.right_thumbstick_y.clamp(-1.0, 1.0);
                    if pressed(0x01) {
                        gp.right_trigger = 1.0;
                    }
                    if pressed(0x02) {
                        gp.left_trigger = 1.0;
                    }
                }
                let k = |vk: u8| keys.contains(&vk);
                if k(0x57) {
                    gp.left_thumbstick_y += 1.0;
                }
                if k(0x53) {
                    gp.left_thumbstick_y -= 1.0;
                }
                if k(0x41) {
                    gp.left_thumbstick_x -= 1.0;
                }
                if k(0x44) {
                    gp.left_thumbstick_x += 1.0;
                }
                if k(0x20) || k(0x0D) {
                    gp.buttons |= BTN_A;
                }
                if k(0x1B) {
                    gp.buttons |= BTN_MENU;
                }
                if k(0x45) {
                    gp.buttons |= BTN_X;
                }
                if k(0x51) {
                    gp.buttons |= BTN_Y;
                }
                if k(0x10) {
                    gp.right_trigger = 1.0;
                }
                gp.left_thumbstick_x = gp.left_thumbstick_x.clamp(-1.0, 1.0);
                gp.left_thumbstick_y = gp.left_thumbstick_y.clamp(-1.0, 1.0);
            }
            if pad.is_some() || hid.is_some() {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    crate::crash::log_line(&format!(
                        "input: controller detected (XInput slot {:?}, HID {:?}); the keyboard presses its buttons too",
                        pad.as_ref().map(|(u, _)| *u),
                        hid.as_ref().map(|(k, _)| k)
                    ));
                });
            }
            if have_cursor || scripted {
                let mut buttons = 0;
                for (bit, vk) in [(1, 0x01), (2, 0x02), (4, 0x04), (8, 0x05), (16, 0x06)] {
                    if pressed(vk) {
                        buttons |= bit;
                    }
                }
                self.current_mouse = MouseState {
                    buttons,
                    position_x: if have_cursor {
                        i64::from(cursor[0])
                    } else {
                        self.current_mouse.position_x
                    },
                    position_y: if have_cursor {
                        i64::from(cursor[1])
                    } else {
                        self.current_mouse.position_y
                    },
                    ..self.current_mouse
                };
            } else if !focused {
                self.current_mouse.buttons = 0;
            }
            self.mouse_baseline_valid = have_cursor;
        }
        #[cfg(not(windows))]
        {
            let milliseconds = self.current_timestamp_us() / 1000;
            if let Some(playback) = &mut self.playback {
                playback.advance(crate::thunks::frame_counts().0, milliseconds);
                keys.extend(playback.pressed.iter().copied());
            } else {
                keys = self.raw_keyboard.snapshot_keys(milliseconds);
                if !focused {
                    keys.clear();
                }
            }
            if pad.is_none() && hid.is_none() {
                let k = |vk: u8| keys.contains(&vk);
                if k(0x57) {
                    gp.left_thumbstick_y += 1.0;
                }
                if k(0x53) {
                    gp.left_thumbstick_y -= 1.0;
                }
                if k(0x41) {
                    gp.left_thumbstick_x -= 1.0;
                }
                if k(0x44) {
                    gp.left_thumbstick_x += 1.0;
                }
                if k(0x20) || k(0x0D) {
                    gp.buttons |= BTN_A;
                }
                if k(0x1B) {
                    gp.buttons |= BTN_MENU;
                }
                if k(0x45) {
                    gp.buttons |= BTN_X;
                }
                if k(0x51) {
                    gp.buttons |= BTN_Y;
                }
                if k(0x10) {
                    gp.right_trigger = 1.0;
                }
            }
        }
        self.devices[0].connected = true;
        self.devices[0].name = match (pad, hid) {
            (Some(_), Some((crate::hid_pad::PadKind::DualSense, _))) => {
                "DualSense (deduplicated XInput mirror)".into()
            }
            (Some(_), Some((crate::hid_pad::PadKind::DualShock4, _))) => {
                "DualShock 4 (deduplicated XInput mirror)".into()
            }
            (Some((u, _)), None) => format!("XInput Controller {u}"),
            (None, Some((crate::hid_pad::PadKind::DualSense, _))) => "DualSense".into(),
            (None, Some((crate::hid_pad::PadKind::DualShock4, _))) => "DualShock 4".into(),
            (None, None) => "Strata Virtual Controller 0 (keyboard and mouse)".into(),
        };
        let kbm_changed = keys != self.current_keys || self.current_mouse != mouse_before;
        self.current_keys = keys;
        self.apply_camera_spin(&mut gp);
        self.apply_a_pulse(&mut gp);
        // A reading is recorded when a device's state changes, and whenever
        // the bounded history no longer holds one for that device, so a
        // current reading is always available for each kind.
        if gp != self.current_gamepad || !self.history_has_device(1) {
            self.push_gamepad(gp);
        }
        if kbm_changed || !self.history_has_device(2) {
            self.record(GAME_INPUT_KIND_KEYBOARD | GAME_INPUT_KIND_MOUSE, 2);
        }
    }

    fn history_has_device(&self, device_id: u32) -> bool {
        self.history.iter().any(|r| r.device_id == device_id)
    }

    /// `IGameInputDevice::SetRumbleState`: forwarded to the controller.
    pub fn set_rumble(&self, low: f32, high: f32, left_trigger: f32, right_trigger: f32) {
        // XInput has two motors; trigger impulse motors fold into them.
        let user = crate::input::first_controller().map_or(0, |(u, _)| u);
        crate::input::set_rumble(user, low.max(left_trigger), high.max(right_trigger));
    }

    pub fn get_previous_reading(&self, before_id: u64, kind_mask: u32) -> Option<&InputReading> {
        self.get_previous_reading_for_device(before_id, kind_mask, None)
    }

    pub fn get_previous_reading_for_device(
        &self,
        before_id: u64,
        kind_mask: u32,
        device_id: Option<u32>,
    ) -> Option<&InputReading> {
        self.history.iter().rev().find(|r| {
            r.id < before_id
                && (r.kind & kind_mask) != 0
                && device_id.is_none_or(|d| r.device_id == d)
        })
    }

    /// The reading nearest `timestamp_us` (at or before it).
    pub fn get_temporal_reading(&self, timestamp_us: u64) -> Option<&InputReading> {
        self.get_temporal_reading_for_device(timestamp_us, None)
    }

    /// As [`Self::get_temporal_reading`], restricted to one device's history.
    pub fn get_temporal_reading_for_device(
        &self,
        timestamp_us: u64,
        device_id: Option<u32>,
    ) -> Option<&InputReading> {
        self.history
            .iter()
            .rev()
            .find(|r| r.timestamp_us <= timestamp_us && device_id.is_none_or(|d| r.device_id == d))
    }

    /// Inject a gamepad state snapshot (used by host adapters or tests).
    pub fn push_gamepad(&mut self, state: GamepadState) -> u64 {
        self.push_gamepad_for_device(1, state)
    }

    /// Inject a gamepad state snapshot for a specific device ID.
    pub fn push_gamepad_for_device(&mut self, device_id: u32, state: GamepadState) -> u64 {
        self.current_gamepad = state;
        // A gamepad reading also answers UI navigation queries.
        self.record(
            GAME_INPUT_KIND_GAMEPAD | GAME_INPUT_KIND_UI_NAVIGATION,
            device_id,
        )
    }

    pub fn push_mouse(&mut self, state: MouseState) -> u64 {
        self.current_mouse = state;
        self.record(GAME_INPUT_KIND_MOUSE, 2)
    }

    /// Injects a host keyboard key-down/up event into the event-driven keyboard tracker.
    pub fn on_host_key(&mut self, vk: u8, pressed: bool) {
        self.raw_keyboard.on_raw_key(vk, pressed);
    }

    /// Registers a reading callback filtered by optional `device_id` and `kind_mask`.
    /// Returns a non-zero callback token for [`Self::unregister_reading_callback`].
    pub fn register_reading_callback(
        &mut self,
        device_id: Option<u32>,
        kind_mask: u32,
        callback: ReadingCallback,
    ) -> u64 {
        let token = self.next_callback_token;
        self.next_callback_token += 1;
        self.reading_callbacks.push(ReadingCallbackEntry {
            token,
            device_id,
            kind_mask,
            callback,
        });
        token
    }

    /// Polls host input while deferring any matching reading callbacks so the
    /// caller can invoke guest callbacks after releasing the `GDK` mutex.
    pub fn poll_host_deferred(&mut self) -> Vec<(ReadingCallback, InputReading)> {
        let prev = self.defer_callbacks;
        self.defer_callbacks = true;
        self.poll_host();
        self.defer_callbacks = prev;
        std::mem::take(&mut self.pending_callbacks)
    }

    /// Unregisters a previously registered reading callback by token.
    pub fn unregister_reading_callback(&mut self, token: u64) -> bool {
        let before = self.reading_callbacks.len();
        self.reading_callbacks.retain(|e| e.token != token);
        self.reading_callbacks.len() != before
    }

    fn record(&mut self, kind: u32, device_id: u32) -> u64 {
        let id = self.next_reading_id;
        self.next_reading_id += 1;
        if self.history.len() >= self.max_history {
            self.history.pop_front();
        }
        let reading = InputReading {
            id,
            timestamp_us: self.current_timestamp_us(),
            kind,
            device_id,
            gamepad: self.current_gamepad,
            mouse: self.current_mouse,
            keys_down: self.current_keys.clone(),
        };
        let matching: Vec<ReadingCallback> = self
            .reading_callbacks
            .iter()
            .filter(|e| (e.kind_mask & kind) != 0 && e.device_id.is_none_or(|d| d == device_id))
            .map(|e| std::sync::Arc::clone(&e.callback))
            .collect();
        self.history.push_back(reading.clone());
        if self.defer_callbacks {
            for cb in matching {
                self.pending_callbacks.push((cb, reading.clone()));
            }
        } else {
            for cb in matching {
                cb(&reading);
            }
        }
        id
    }

    pub fn get_current_reading(&self, kind_mask: u32) -> Option<&InputReading> {
        self.get_current_reading_for_device(kind_mask, None)
    }

    pub fn get_current_reading_for_device(
        &self,
        kind_mask: u32,
        device_id: Option<u32>,
    ) -> Option<&InputReading> {
        self.history
            .iter()
            .rev()
            .find(|r| (r.kind & kind_mask) != 0 && device_id.is_none_or(|d| r.device_id == d))
    }

    pub fn get_next_reading(&self, after_id: u64, kind_mask: u32) -> Option<&InputReading> {
        self.get_next_reading_for_device(after_id, kind_mask, None)
    }

    pub fn get_next_reading_for_device(
        &self,
        after_id: u64,
        kind_mask: u32,
        device_id: Option<u32>,
    ) -> Option<&InputReading> {
        self.history.iter().find(|r| {
            r.id > after_id
                && (r.kind & kind_mask) != 0
                && device_id.is_none_or(|d| r.device_id == d)
        })
    }
}

/// Raw Input registration flag: receive input even when not in the foreground.
pub const RIDEV_INPUTSINK: u32 = 0x0000_0100;
/// `GetRawInputData` command: retrieve the `RAWINPUT` data payload.
pub const RID_INPUT: u32 = 0x1000_0003;
/// `RAWINPUTHEADER::dwType` for mouse.
pub const RIM_TYPEMOUSE: u32 = 0;
/// `RAWINPUTHEADER::dwType` for keyboard.
pub const RIM_TYPEKEYBOARD: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RawInputDevice {
    pub usage_page: u16,
    pub usage: u16,
    pub flags: u32,
    pub hwnd_target: isize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RawInputHeader {
    pub dw_type: u32,
    pub dw_size: u32,
    pub h_device: isize,
    pub w_param: usize,
}

#[cfg(windows)]
unsafe extern "system" {
    fn RegisterRawInputDevices(
        raw_input_devices: *const RawInputDevice,
        num_devices: u32,
        cb_size: u32,
    ) -> i32;
    fn GetRawInputData(
        h_raw_input: isize,
        ui_command: u32,
        p_data: *mut std::ffi::c_void,
        pcb_size: *mut u32,
        cb_size_header: u32,
    ) -> u32;
}

/// Register keyboard (usage 6) and mouse (usage 2) Raw Input devices with `RIDEV_INPUTSINK`.
#[cfg(windows)]
pub fn register_raw_input_devices(hwnd: isize) -> bool {
    let devices = [
        RawInputDevice {
            usage_page: 0x01,
            usage: 0x02, // Generic Desktop: Mouse
            flags: RIDEV_INPUTSINK,
            hwnd_target: hwnd,
        },
        RawInputDevice {
            usage_page: 0x01,
            usage: 0x06, // Generic Desktop: Keyboard
            flags: RIDEV_INPUTSINK,
            hwnd_target: hwnd,
        },
    ];
    unsafe {
        RegisterRawInputDevices(
            devices.as_ptr(),
            devices.len() as u32,
            std::mem::size_of::<RawInputDevice>() as u32,
        ) != 0
    }
}

#[cfg(not(windows))]
pub fn register_raw_input_devices(_hwnd: isize) -> bool {
    false
}

/// Read raw bytes from a `WM_INPUT` `lparam` via `GetRawInputData`.
#[cfg(windows)]
pub fn read_raw_input_data(h_raw_input: isize) -> Option<Vec<u8>> {
    let mut size = 0u32;
    let hdr_size = std::mem::size_of::<RawInputHeader>() as u32;
    let r = unsafe {
        GetRawInputData(
            h_raw_input,
            RID_INPUT,
            std::ptr::null_mut(),
            &mut size,
            hdr_size,
        )
    };
    if r == u32::MAX || size == 0 {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    let written = unsafe {
        GetRawInputData(
            h_raw_input,
            RID_INPUT,
            buf.as_mut_ptr().cast(),
            &mut size,
            hdr_size,
        )
    };
    if written == u32::MAX {
        None
    } else {
        buf.truncate(written as usize);
        Some(buf)
    }
}

/// Event-driven Raw Input processor feeding velocity-smoothed KB+M-to-gamepad
/// and the 1:1 mouse camera hook.
#[derive(Debug, Default)]
pub struct RawInputProcessor {
    pub velocity: crate::input::MouseVelocity,
    pub wheel: crate::input::WheelNotchQueue,
    pub camera_hook: crate::input::MouseCameraHook,
    pub sensitivity: f32,
    keys_down: BTreeSet<u16>,
    mouse_buttons: u32,
    pending_dx: i32,
    pending_dy: i32,
}

impl RawInputProcessor {
    pub fn new(sensitivity: f32) -> Self {
        Self {
            sensitivity: sensitivity.max(0.01),
            ..Default::default()
        }
    }

    pub fn on_raw_mouse(&mut self, dx: i32, dy: i32, wheel_notches: i32, buttons: u32) {
        self.pending_dx += dx;
        self.pending_dy += dy;
        self.mouse_buttons = buttons;
        if wheel_notches != 0 {
            self.wheel.push_notches(wheel_notches);
        }
        self.camera_hook.push_raw_delta(dx, dy);
    }

    pub fn on_raw_key(&mut self, vkey: u16, down: bool) {
        if down {
            let is_new = self.keys_down.insert(vkey);
            if is_new {
                if vkey == 0x70 {
                    // VK_F1: toggle F1 in-menu save export/import share overlay.
                    let _ = crate::input::toggle_f1_save_share_menu();
                }
            }
        } else {
            self.keys_down.remove(&vkey);
        }
    }

    /// Produce a synthesized `GamepadState` for the current frame (`dt_s` seconds).
    pub fn sample_gamepad(&mut self, dt_s: f32) -> GamepadState {
        self.velocity.update(self.pending_dx, self.pending_dy, dt_s);
        self.pending_dx = 0;
        self.pending_dy = 0;

        let (lx, ly) = crate::input::stick_from_keys(
            self.keys_down.contains(&0x57), // W
            self.keys_down.contains(&0x41), // A
            self.keys_down.contains(&0x53), // S
            self.keys_down.contains(&0x44), // D
        );
        let (rx, ry) = self.velocity.to_stick(self.sensitivity);
        let bumper = self.wheel.step(dt_s);

        let mut buttons = 0u32;
        if bumper & crate::input::BTN_LEFT_SHOULDER != 0 {
            buttons |= BTN_LEFT_SHOULDER;
        }
        if bumper & crate::input::BTN_RIGHT_SHOULDER != 0 {
            buttons |= BTN_RIGHT_SHOULDER;
        }
        if self.keys_down.contains(&0x20) || self.keys_down.contains(&0x0D) {
            buttons |= BTN_A;
        }
        if self.keys_down.contains(&0x1B) || self.keys_down.contains(&0x08) {
            buttons |= BTN_B;
        }

        let car = crate::input::CarKbmBindings::from_env();
        let aim_pressed = (self.mouse_buttons & 2) != 0 || self.keys_down.contains(&car.aim_vk);
        let fire_pressed = (self.mouse_buttons & 1) != 0 || self.keys_down.contains(&car.fire_vk);

        GamepadState {
            buttons,
            left_trigger: if aim_pressed { 1.0 } else { 0.0 },
            right_trigger: if fire_pressed { 1.0 } else { 0.0 },
            left_thumbstick_x: lx,
            left_thumbstick_y: ly,
            right_thumbstick_x: rx,
            right_thumbstick_y: ry,
        }
    }
}

/// Pseudo-VKey codes for mouse scroll wheel notches (used by KBM remapping).
pub const PSEUDO_VK_WHEEL_UP: u8 = 0x0E;
pub const PSEUDO_VK_WHEEL_DOWN: u8 = 0x0F;

/// Queue of scroll-wheel pseudo-VKey pulses (`0x0E` up, `0x0F` down) so fast
/// wheel notches are delivered across frames without being dropped.
#[derive(Debug, Default, Clone)]
pub struct ScrollWheelPulseQueue {
    pulses: VecDeque<u8>,
}

impl ScrollWheelPulseQueue {
    pub fn push_notches(&mut self, delta: i32) {
        let vk = if delta > 0 {
            PSEUDO_VK_WHEEL_UP
        } else if delta < 0 {
            PSEUDO_VK_WHEEL_DOWN
        } else {
            return;
        };
        let count = delta.unsigned_abs().min(32);
        for _ in 0..count {
            self.pulses.push_back(vk);
        }
    }

    /// Pop the next queued pseudo-VKey pulse for the current frame.
    pub fn pop_pulse(&mut self) -> Option<u8> {
        self.pulses.pop_front()
    }

    pub fn pending(&self) -> usize {
        self.pulses.len()
    }
}

/// Hold duration (ms) required for the L3+R3 overlay toggle chord.
pub const OVERLAY_CHORD_HOLD_MS: u64 = 250;

/// Detects an L3+R3 (`BTN_LEFT_THUMB | BTN_RIGHT_THUMB`) hold of at least 250 ms
/// to toggle the in-game overlay menu without firing repeatedly while held.
#[derive(Debug, Default, Clone)]
pub struct OverlayChordDetector {
    held_since_ms: Option<u64>,
    fired: bool,
}

impl OverlayChordDetector {
    /// Update with the current gamepad button bitmask and monotonic timestamp in ms.
    /// Returns `true` on the rising edge when the 250 ms hold threshold is crossed.
    pub fn update(&mut self, buttons: u32, now_ms: u64) -> bool {
        let both =
            (buttons & (BTN_LEFT_THUMB | BTN_RIGHT_THUMB)) == (BTN_LEFT_THUMB | BTN_RIGHT_THUMB);
        if !both {
            self.held_since_ms = None;
            self.fired = false;
            return false;
        }
        let start = *self.held_since_ms.get_or_insert(now_ms);
        if !self.fired && now_ms.saturating_sub(start) >= OVERLAY_CHORD_HOLD_MS {
            self.fired = true;
            return true;
        }
        false
    }
}

/// Prevents display sleep / screensaver while gameplay is active (`KEEP_AWAKE`).
#[derive(Debug)]
pub struct KeepAwakeGuard {
    active: bool,
}

impl KeepAwakeGuard {
    pub fn acquire(enabled: bool) -> Self {
        if !enabled {
            return Self { active: false };
        }
        #[cfg(windows)]
        {
            const ES_CONTINUOUS: u32 = 0x8000_0000;
            const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
            const ES_DISPLAY_REQUIRED: u32 = 0x0000_0002;
            unsafe extern "system" {
                fn SetThreadExecutionState(flags: u32) -> u32;
            }
            let ok = unsafe {
                SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
                    != 0
            };
            Self { active: ok }
        }
        #[cfg(not(windows))]
        {
            Self { active: true }
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }
}

impl Drop for KeepAwakeGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.active {
            const ES_CONTINUOUS: u32 = 0x8000_0000;
            unsafe extern "system" {
                fn SetThreadExecutionState(flags: u32) -> u32;
            }
            unsafe {
                SetThreadExecutionState(ES_CONTINUOUS);
            }
        }
    }
}

/// Dynamic Scaleform `GFX` button-prompt rewriter driven by `bindings.ini`.
#[derive(Debug, Default, Clone)]
pub struct KbmPromptRewriter {
    replacements: Vec<(String, String)>,
}

impl KbmPromptRewriter {
    /// Parse `action=keycap` entries from a `bindings.ini`-formatted string.
    pub fn from_bindings_ini(ini: &str) -> Self {
        let mut replacements = Vec::new();
        for line in ini.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with('#')
                || trimmed.starts_with(';')
                || trimmed.starts_with('[')
            {
                continue;
            }
            if let Some((k, v)) = trimmed.split_once('=') {
                let token = format!("~{}~", k.trim());
                let label = format!("[{}]", v.trim());
                replacements.push((token, label));
            }
        }
        Self { replacements }
    }

    /// Rewrite Scaleform prompt tokens (e.g. `~INPUT_JUMP~`) into PC keycap labels.
    pub fn rewrite_prompt(&self, text: &str) -> String {
        let mut out = text.to_string();
        for (token, label) in &self.replacements {
            if out.contains(token.as_str()) {
                out = out.replace(token.as_str(), label.as_str());
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_input_processor_maps_kbm_and_camera_hook() {
        let mut proc = RawInputProcessor::new(1.0);
        proc.on_raw_key(0x57, true); // W
        proc.on_raw_mouse(80, 0, 1, 1); // move right, wheel up, LMB
        let pad = proc.sample_gamepad(0.016);
        assert_eq!(pad.left_thumbstick_y, 1.0);
        assert!(pad.right_thumbstick_x > 0.0);
        assert_eq!(pad.right_trigger, 1.0);
        assert_ne!(pad.buttons & BTN_RIGHT_SHOULDER, 0);
        let (yaw, _) = proc.camera_hook.take_delta();
        assert!(yaw > 0.0);
    }

    #[test]
    fn gameinput_tracks_readings_and_timestamps() {
        let mut gi = GameInputManager::new();
        let id1 = gi.push_gamepad(GamepadState {
            buttons: BTN_A,
            left_trigger: 0.75,
            ..Default::default()
        });
        let id2 = gi.push_gamepad(GamepadState {
            buttons: BTN_B,
            right_trigger: 1.0,
            ..Default::default()
        });

        let cur = gi.get_current_reading(GAME_INPUT_KIND_GAMEPAD).unwrap();
        assert_eq!(cur.id, id2);
        assert_eq!(cur.gamepad.buttons, BTN_B);

        let next = gi.get_next_reading(id1, GAME_INPUT_KIND_GAMEPAD).unwrap();
        assert_eq!(next.id, id2);
        let prev = gi
            .get_previous_reading(id2, GAME_INPUT_KIND_GAMEPAD)
            .unwrap();
        assert_eq!(prev.id, id1);
    }

    #[test]
    fn gameinput_reading_callbacks_and_device_filtering() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut gi = GameInputManager::new();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        let tok = gi.register_reading_callback(
            Some(9),
            GAME_INPUT_KIND_GAMEPAD,
            Arc::new(move |r| {
                assert_eq!(r.device_id, 9);
                hits_cb.fetch_add(1, Ordering::Relaxed);
            }),
        );

        let id_dev1 = gi.push_gamepad_for_device(
            1,
            GamepadState {
                buttons: BTN_A,
                ..Default::default()
            },
        );
        let id_dev9 = gi.push_gamepad_for_device(
            9,
            GamepadState {
                buttons: BTN_X,
                ..Default::default()
            },
        );
        assert_eq!(hits.load(Ordering::Relaxed), 1);

        let r1 = gi
            .get_current_reading_for_device(GAME_INPUT_KIND_GAMEPAD, Some(1))
            .unwrap();
        assert_eq!(r1.id, id_dev1);
        assert_eq!(r1.gamepad.buttons, BTN_A);

        let r9 = gi
            .get_current_reading_for_device(GAME_INPUT_KIND_GAMEPAD, Some(9))
            .unwrap();
        assert_eq!(r9.id, id_dev9);
        assert_eq!(r9.gamepad.buttons, BTN_X);

        assert!(gi.unregister_reading_callback(tok));
        assert!(!gi.unregister_reading_callback(tok));
        gi.push_gamepad_for_device(9, GamepadState::default());
        assert_eq!(hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn xinput_buttons_map_to_gameinput_bits() {
        use crate::input as xi;
        let g = gamepad_from_xinput(&xi::GamepadState {
            buttons: xi::BTN_A | xi::BTN_MENU | xi::BTN_DPAD_LEFT | xi::BTN_RIGHT_THUMB,
            left_trigger: 0.5,
            ..Default::default()
        });
        assert_eq!(
            g.buttons,
            BTN_A | BTN_MENU | BTN_DPAD_LEFT | BTN_RIGHT_THUMB
        );
        assert_eq!(g.left_trigger, 0.5);
    }

    #[test]
    fn scroll_wheel_pulse_queue_emits_pseudo_vkeys() {
        let mut q = ScrollWheelPulseQueue::default();
        q.push_notches(2);
        q.push_notches(-1);
        assert_eq!(q.pending(), 3);
        assert_eq!(q.pop_pulse(), Some(PSEUDO_VK_WHEEL_UP));
        assert_eq!(q.pop_pulse(), Some(PSEUDO_VK_WHEEL_UP));
        assert_eq!(q.pop_pulse(), Some(PSEUDO_VK_WHEEL_DOWN));
        assert_eq!(q.pop_pulse(), None);
    }

    #[test]
    fn l3_r3_chord_triggers_once_after_250ms() {
        let mut det = OverlayChordDetector::default();
        let chord = BTN_LEFT_THUMB | BTN_RIGHT_THUMB;
        assert!(!det.update(chord, 100));
        assert!(!det.update(chord, 349));
        assert!(det.update(chord, 350));
        assert!(!det.update(chord, 500));
        assert!(!det.update(0, 510));
        assert!(!det.update(chord, 600));
        assert!(det.update(chord, 850));
    }

    #[test]
    fn kbm_prompt_rewriter_rewrites_bindings_ini_tokens() {
        let ini = "[Controls]\nINPUT_JUMP = Space\nINPUT_INTERACT = E\n";
        let rewriter = KbmPromptRewriter::from_bindings_ini(ini);
        assert_eq!(
            rewriter.rewrite_prompt("Press ~INPUT_JUMP~ to jump or ~INPUT_INTERACT~ to enter"),
            "Press [Space] to jump or [E] to enter"
        );
    }

    #[test]
    fn camera_spin_injects_right_stick_x() {
        let mut gi = GameInputManager::new();
        gi.set_spinner(strata_gpu::spin::CameraSpinner::new(
            strata_gpu::spin::SpinConfig {
                enabled: true,
                warmup_frames: 1,
                spin_frames: 2,
                stick_x: 0.65,
            },
        ));
        let mut gp = GamepadState::default();
        assert!(!gi.apply_camera_spin(&mut gp));
        assert_eq!(gp.right_thumbstick_x, 0.0);

        assert!(gi.apply_camera_spin(&mut gp));
        assert!((gp.right_thumbstick_x - 0.65).abs() < 1e-6);

        gp.right_thumbstick_x = 0.0;
        assert!(gi.apply_camera_spin(&mut gp));
        assert!((gp.right_thumbstick_x - 0.65).abs() < 1e-6);

        gp.right_thumbstick_x = 0.0;
        assert!(!gi.apply_camera_spin(&mut gp));
        assert_eq!(gp.right_thumbstick_x, 0.0);
    }

    #[test]
    fn tap_latch_holds_rising_edge_until_acknowledged_or_expired() {
        let mut latch = TapLatch::new();
        // Press bit 0 at t = 1_000 us.
        assert_eq!(latch.sample(0b0001, 1_000), 0b0001);
        // Release at t = 17_000 us (within 100 ms): still latched.
        assert_eq!(latch.sample(0, 17_000), 0b0001);
        // Acknowledge served bit -> clears immediately.
        latch.acknowledge(0b0001);
        assert_eq!(latch.sample(0, 18_000), 0);
        // Press bit 2 at t = 20_000 us, release, and let it expire past 120_000 us.
        assert_eq!(latch.sample(0b0100, 20_000), 0b0100);
        assert_eq!(latch.sample(0, 25_000), 0b0100);
        assert_eq!(latch.sample(0, 120_000), 0);
        // Clear wipes pending state.
        assert_eq!(latch.sample(0b1000, 130_000), 0b1000);
        latch.clear();
        assert_eq!(latch.pending_bits(), 0);
    }
}

/// Default expiry window (100 ms) for latching brief digital button/trigger taps
/// between title `GetCurrentReading` polls.
pub const TAP_LATCH_EXPIRY_US: u64 = 100_000;

/// Per-device short digital tap latch (14 digital gamepad buttons + L/R digital
/// trigger bits) so brief taps occurring between 30 FPS title polls are not lost.
#[derive(Debug, Clone, Default)]
pub struct TapLatch {
    previous: u16,
    pending: u16,
    expires_us: [u64; 16],
}

impl TapLatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates latch state from a newly sampled 16-bit digital button/trigger mask
    /// at `now_us` and returns `current | pending` (with expired bits cleared).
    pub fn sample(&mut self, current: u16, now_us: u64) -> u16 {
        let rising = current & !self.previous;
        self.previous = current;
        for bit in 0..16u32 {
            let mask = 1u16 << bit;
            if (rising & mask) != 0 {
                self.pending |= mask;
                self.expires_us[bit as usize] = now_us.saturating_add(TAP_LATCH_EXPIRY_US);
            } else if (self.pending & mask) != 0 && now_us >= self.expires_us[bit as usize] {
                self.pending &= !mask;
            }
        }
        current | self.pending
    }

    /// Acknowledges latched bits that were observed by `GetCurrentReading`.
    pub fn acknowledge(&mut self, served_bits: u16) {
        self.pending &= !served_bits;
    }

    /// Clears all latched taps (e.g. on focus or capture loss).
    pub fn clear(&mut self) {
        self.previous = 0;
        self.pending = 0;
        self.expires_us = [0; 16];
    }

    pub const fn pending_bits(&self) -> u16 {
        self.pending
    }
}

/// Minimum analog stick deflection (>50%) required for a gamepad to take active
/// input focus away from keyboard/mouse, preventing stick drift from stealing
/// focus (ref: DropItLikeItsHot `48e671ee`).
pub const GAMEPAD_TAKEOVER_STICK_THRESHOLD: f32 = 0.50;

/// Currently active input device for last-device-wins arbitration.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ActiveInputDevice {
    #[default]
    KeyboardMouse,
    Gamepad,
}

/// Last-device-wins input arbiter requiring >50% stick deflection (or any button
/// press) for a gamepad to take over from keyboard/mouse.
#[derive(Debug, Default, Clone, Copy)]
pub struct InputDeviceArbiter {
    active: ActiveInputDevice,
}

impl InputDeviceArbiter {
    pub const fn new() -> Self {
        Self {
            active: ActiveInputDevice::KeyboardMouse,
        }
    }

    pub const fn active(&self) -> ActiveInputDevice {
        self.active
    }

    pub fn update(
        &mut self,
        kbm_active: bool,
        gamepad_buttons: u32,
        max_stick_abs: f32,
    ) -> ActiveInputDevice {
        let pad_takeover = gamepad_buttons != 0 || max_stick_abs > GAMEPAD_TAKEOVER_STICK_THRESHOLD;
        if pad_takeover {
            self.active = ActiveInputDevice::Gamepad;
        } else if kbm_active {
            self.active = ActiveInputDevice::KeyboardMouse;
        }
        self.active
    }
}

#[cfg(test)]
mod input_arbiter_tests {
    use super::*;

    #[test]
    fn gamepad_stick_drift_below_threshold_never_steals_kbm_focus() {
        let mut arbiter = InputDeviceArbiter::new();
        assert_eq!(arbiter.active(), ActiveInputDevice::KeyboardMouse);
        assert_eq!(
            arbiter.update(false, 0, 0.35),
            ActiveInputDevice::KeyboardMouse
        );
        assert_eq!(
            arbiter.update(false, 0, 0.50),
            ActiveInputDevice::KeyboardMouse
        );
        assert_eq!(arbiter.update(false, 0, 0.55), ActiveInputDevice::Gamepad);
        assert_eq!(
            arbiter.update(true, 0, 0.10),
            ActiveInputDevice::KeyboardMouse
        );
        assert_eq!(arbiter.update(false, 1, 0.0), ActiveInputDevice::Gamepad);
    }
}
