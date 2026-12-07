//! Host controllers for `GameInput` / XInput HLE: physical gamepads through
//! XInput (`xinput1_4.dll`, loaded at run time; `xinput9_1_0.dll` as a
//! fallback), rumble, and the keyboard-to-pad mapping used when no
//! controller is connected.

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct GamepadState {
    pub buttons: u16,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_stick_x: f32,
    pub left_stick_y: f32,
    pub right_stick_x: f32,
    pub right_stick_y: f32,
}

/// XInput `wButtons` bits.
pub const BTN_DPAD_UP: u16 = 0x0001;
pub const BTN_DPAD_DOWN: u16 = 0x0002;
pub const BTN_DPAD_LEFT: u16 = 0x0004;
pub const BTN_DPAD_RIGHT: u16 = 0x0008;
pub const BTN_MENU: u16 = 0x0010;
pub const BTN_VIEW: u16 = 0x0020;
pub const BTN_LEFT_THUMB: u16 = 0x0040;
pub const BTN_RIGHT_THUMB: u16 = 0x0080;
pub const BTN_LEFT_SHOULDER: u16 = 0x0100;
pub const BTN_RIGHT_SHOULDER: u16 = 0x0200;
pub const BTN_A: u16 = 0x1000;
pub const BTN_B: u16 = 0x2000;
pub const BTN_X: u16 = 0x4000;
pub const BTN_Y: u16 = 0x8000;

/// XInput's recommended dead zones.
const LEFT_DEADZONE: f32 = 7849.0;
const RIGHT_DEADZONE: f32 = 8689.0;
const TRIGGER_THRESHOLD: f32 = 30.0;

/// Win32 `VK_F8` hotkey for live vehicle camera auto-center bypass.
pub const VK_F8: u16 = 0x77;

static VEHICLE_AUTO_CENTER_BYPASS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static VEHICLE_AUTO_CENTER_INIT: std::sync::Once = std::sync::Once::new();

fn init_vehicle_auto_center() {
    VEHICLE_AUTO_CENTER_INIT.call_once(|| {
        let bypass = crate::envx::var("STRATA_VEHICLE_AUTO_CENTER")
            .or_else(|_| crate::envx::var("VEHICLE_AUTO_CENTER"))
            .ok()
            .map(|v| {
                let s = v.trim();
                s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")
            })
            .unwrap_or(false);
        VEHICLE_AUTO_CENTER_BYPASS.store(bypass, std::sync::atomic::Ordering::Relaxed);
    });
}

/// Returns `true` when vehicle camera auto-center bypass is active (`STRATA_VEHICLE_AUTO_CENTER=0`
/// or toggled live via F8).
pub fn vehicle_auto_center_bypassed() -> bool {
    init_vehicle_auto_center();
    VEHICLE_AUTO_CENTER_BYPASS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Toggles live vehicle camera auto-center bypass (bound to F8) and returns the new bypass state.
pub fn toggle_vehicle_auto_center_bypass() -> bool {
    init_vehicle_auto_center();
    !VEHICLE_AUTO_CENTER_BYPASS.fetch_xor(true, std::sync::atomic::Ordering::AcqRel)
}

/// Handles live input hotkeys (e.g., F8 for vehicle camera auto-center bypass).
pub fn handle_live_hotkey(vk: u16) -> bool {
    if vk == VK_F8 {
        let bypassed = toggle_vehicle_auto_center_bypass();
        eprintln!(
            "[strata] vehicle camera auto-center {}",
            if bypassed {
                "bypassed (F8)"
            } else {
                "enabled (F8)"
            }
        );
        return true;
    }
    false
}

/// Global keyboard event translator bridging raw Win32 VK events into `keyboard_events`.
fn global_keyboard_queue()
-> &'static std::sync::Mutex<crate::keyboard_events::KeyboardEventTranslator> {
    static Q: std::sync::OnceLock<
        std::sync::Mutex<crate::keyboard_events::KeyboardEventTranslator>,
    > = std::sync::OnceLock::new();
    Q.get_or_init(|| std::sync::Mutex::new(crate::keyboard_events::KeyboardEventTranslator::new()))
}

/// Enqueues a Win32 VK transition into the live keyboard event queue and processes hotkeys.
pub fn inject_keyboard_vk(vk: u8, pressed: bool) {
    if pressed {
        let _ = handle_live_hotkey(u16::from(vk));
    }
    if let Ok(mut q) = global_keyboard_queue().lock() {
        if pressed {
            q.inject_key_down(vk);
        } else {
            q.inject_key_up(vk);
        }
    }
}

/// Drains pending translated keyboard events for GameInput/title consumers.
pub fn drain_keyboard_events() -> Vec<crate::keyboard_events::KeyboardEvent> {
    global_keyboard_queue()
        .lock()
        .map(|mut q| q.drain_events())
        .unwrap_or_default()
}

/// Applies `STRATA_NATIVE_MOUSE` 1:1 raw mouse deltas to the right stick of `state`
/// when native mouse aiming is enabled.
pub fn apply_native_mouse_delta(state: &mut GamepadState, dx: i32, dy: i32) {
    let cfg = crate::native_mouse::NativeMouseConfig::from_env();
    if !cfg.enabled {
        return;
    }
    let sign_y = if cfg.invert_y { 1.0 } else { -1.0 };
    state.right_stick_x =
        (state.right_stick_x + (dx as f32) * cfg.sensitivity * 10.0).clamp(-1.0, 1.0);
    state.right_stick_y =
        (state.right_stick_y + (dy as f32) * cfg.sensitivity * 10.0 * sign_y).clamp(-1.0, 1.0);
}

/// Map WASD + Enter/Esc keyboard virtual-key codes into a standard Xbox pad state.
pub fn keyboard_to_gamepad(pressed_vks: &[u16]) -> GamepadState {
    let mut s = GamepadState::default();
    for &vk in pressed_vks {
        match vk {
            0x57 => s.left_stick_y = 1.0,  // W
            0x53 => s.left_stick_y = -1.0, // S
            0x41 => s.left_stick_x = -1.0, // A
            0x44 => s.left_stick_x = 1.0,  // D
            0x0D => s.buttons |= BTN_A,    // Enter
            0x08 => s.buttons |= BTN_B,    // Backspace
            0x1B => s.buttons |= BTN_MENU, // Esc
            _ => {}
        }
    }
    s
}

/// A thumbstick axis pair with XInput's radial dead zone, scaled to [-1, 1].
pub fn stick(x: i16, y: i16, deadzone: f32) -> (f32, f32) {
    let (fx, fy) = (f32::from(x), f32::from(y));
    let mag = (fx * fx + fy * fy).sqrt();
    if mag <= deadzone {
        return (0.0, 0.0);
    }
    let scaled = ((mag - deadzone) / (32767.0 - deadzone)).min(1.0);
    (
        (fx / mag * scaled).clamp(-1.0, 1.0),
        (fy / mag * scaled).clamp(-1.0, 1.0),
    )
}

/// A trigger with XInput's threshold, scaled to [0, 1].
pub fn trigger(v: u8) -> f32 {
    let v = f32::from(v);
    if v <= TRIGGER_THRESHOLD {
        0.0
    } else {
        ((v - TRIGGER_THRESHOLD) / (255.0 - TRIGGER_THRESHOLD)).min(1.0)
    }
}

/// `XINPUT_STATE`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct XInputState {
    pub packet: u32,
    pub buttons: u16,
    pub left_trigger: u8,
    pub right_trigger: u8,
    pub thumb_lx: i16,
    pub thumb_ly: i16,
    pub thumb_rx: i16,
    pub thumb_ry: i16,
}

impl XInputState {
    pub fn to_gamepad(self) -> GamepadState {
        let (lx, ly) = stick(self.thumb_lx, self.thumb_ly, LEFT_DEADZONE);
        let (rx, ry) = stick(self.thumb_rx, self.thumb_ry, RIGHT_DEADZONE);
        GamepadState {
            buttons: self.buttons,
            left_trigger: trigger(self.left_trigger),
            right_trigger: trigger(self.right_trigger),
            left_stick_x: lx,
            left_stick_y: ly,
            right_stick_x: rx,
            right_stick_y: ry,
        }
    }
}

type GetStateFn = unsafe extern "system" fn(u32, *mut XInputState) -> u32;
type SetStateFn = unsafe extern "system" fn(u32, *const [u16; 2]) -> u32;

struct XInput {
    get_state: GetStateFn,
    set_state: Option<SetStateFn>,
}

#[cfg(windows)]
unsafe extern "system" {
    fn LoadLibraryExA(
        name: *const i8,
        file: *mut core::ffi::c_void,
        flags: u32,
    ) -> *mut core::ffi::c_void;
    fn FreeLibrary(module: *mut core::ffi::c_void) -> i32;
    fn GetProcAddress(m: *mut core::ffi::c_void, name: *const i8) -> *const core::ffi::c_void;
}

static XI: std::sync::OnceLock<Option<XInput>> = std::sync::OnceLock::new();

/// XInput from the system directory.
fn xinput() -> Option<&'static XInput> {
    XI.get_or_init(|| {
        #[cfg(windows)]
        unsafe {
            for name in [c"xinput1_4.dll", c"xinput9_1_0.dll"] {
                const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;
                let m = LoadLibraryExA(
                    name.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                );
                if m.is_null() {
                    continue;
                }
                let g = GetProcAddress(m, c"XInputGetState".as_ptr().cast());
                if g.is_null() {
                    FreeLibrary(m);
                    continue;
                }
                let s = GetProcAddress(m, c"XInputSetState".as_ptr().cast());
                return Some(XInput {
                    get_state: std::mem::transmute::<*const core::ffi::c_void, GetStateFn>(g),
                    set_state: (!s.is_null())
                        .then(|| std::mem::transmute::<*const core::ffi::c_void, SetStateFn>(s)),
                });
            }
        }
        None
    })
    .as_ref()
}

/// The state of controller `user` (0..4), if one is connected.
pub fn read_controller(user: u32) -> Option<XInputState> {
    let xi = xinput()?;
    let mut s = XInputState::default();
    // SAFETY: XInputGetState writes one XINPUT_STATE.
    (unsafe { (xi.get_state)(user, &mut s) } == 0).then_some(s)
}

/// The first connected controller's index and state.
pub fn first_controller() -> Option<(u32, XInputState)> {
    (0..4).find_map(|u| read_controller(u).map(|s| (u, s)))
}

/// Sets controller `user`'s low- and high-frequency motor speeds (0..1).
pub fn set_rumble(user: u32, low: f32, high: f32) -> bool {
    let Some(set) = xinput().and_then(|x| x.set_state) else {
        return false;
    };
    let v = [
        (low.clamp(0.0, 1.0) * 65535.0) as u16,
        (high.clamp(0.0, 1.0) * 65535.0) as u16,
    ];
    // SAFETY: XInputSetState reads one XINPUT_VIBRATION.
    unsafe { set(user, &v) == 0 }
}

/// Zeroes all gamepad rumble motors (0..4) without loading DLLs or allocating.
/// Safe to call from crash handlers and process-exit paths.
pub fn stop_all_rumble() {
    let Some(Some(xi)) = XI.get() else {
        return;
    };
    let Some(set) = xi.set_state else {
        return;
    };
    let zero = [0u16; 2];
    for user in 0..4 {
        // SAFETY: XInputSetState reads one XINPUT_VIBRATION.
        unsafe {
            let _ = set(user, &zero);
        }
    }
}

/// Window-unfocused behavior (`STRATA_BACKGROUND=mute|pause|run`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundBehavior {
    Mute,
    Pause,
    Run,
}

pub fn background_behavior_from_env() -> BackgroundBehavior {
    match crate::envx::var("STRATA_BACKGROUND")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("pause") => BackgroundBehavior::Pause,
        Some("run") => BackgroundBehavior::Run,
        _ => BackgroundBehavior::Mute,
    }
}

/// Lightweight `bindings.ini` key-remapper table (`action = key`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyBindings {
    pub map: std::collections::BTreeMap<String, String>,
}

impl KeyBindings {
    pub fn parse_ini(text: &str) -> Self {
        let mut map = std::collections::BTreeMap::new();
        for line in text.lines() {
            let line = line.split(['#', ';']).next().unwrap_or("").trim();
            if line.is_empty() || line.starts_with('[') {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let k = k.trim().to_ascii_lowercase();
                let v = v.trim().to_string();
                if !k.is_empty() && !v.is_empty() {
                    map.insert(k, v);
                }
            }
        }
        Self { map }
    }

    /// Standard action KBM preset (`STRATA_KBM_ACTION=1`).
    pub fn action_preset() -> Self {
        Self::parse_ini(
            "move_up=W\nmove_down=S\nmove_left=A\nmove_right=D\nsprint=LShift\njump=Space\ninteract=E\nenter_vehicle=F\nreload=R\nweapon_wheel=Tab\n",
        )
    }

    /// Returns all comma-separated key tokens bound to `action` (case-insensitive).
    pub fn keys_for(&self, action: &str) -> Vec<&str> {
        let Some(raw) = self.map.get(&action.to_ascii_lowercase()) else {
            return Vec::new();
        };
        raw.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// Returns all action names bound to `WheelUp` (when `wheel_up == true`) or
    /// `WheelDown` (when `wheel_up == false`).
    pub fn actions_bound_to_wheel(&self, wheel_up: bool) -> Vec<&str> {
        let needle = if wheel_up { "wheelup" } else { "wheeldown" };
        self.map
            .iter()
            .filter(|(_, v)| {
                v.split(',')
                    .map(str::trim)
                    .any(|tok| tok.eq_ignore_ascii_case(needle))
            })
            .map(|(k, _)| k.as_str())
            .collect()
    }
}

/// Duration (ms) a queued mouse-wheel notch holds its bound gamepad button pressed.
pub const WHEEL_PULSE_MS: u64 = 70;
/// Minimum silent gap (ms) between consecutive queued mouse-wheel notch pulses.
pub const WHEEL_GAP_MS: u64 = 40;

#[derive(Debug, Default, Clone)]
struct WheelChannel {
    queued: usize,
    active_until_ms: Option<u64>,
    cooldown_until_ms: Option<u64>,
}

impl WheelChannel {
    fn enqueue(&mut self, notches: usize) {
        self.queued = self.queued.saturating_add(notches).min(32);
    }

    fn poll(&mut self, now_ms: u64) -> bool {
        if let Some(end) = self.active_until_ms {
            if now_ms < end {
                return true;
            }
            self.active_until_ms = None;
            self.cooldown_until_ms = Some(end.saturating_add(WHEEL_GAP_MS));
        }
        if let Some(cool) = self.cooldown_until_ms {
            if now_ms < cool {
                return false;
            }
            self.cooldown_until_ms = None;
        }
        if self.queued > 0 {
            self.queued -= 1;
            self.active_until_ms = Some(now_ms.saturating_add(WHEEL_PULSE_MS));
            return true;
        }
        false
    }
}

/// Queues discrete mouse-wheel notches (`WheelUp` / `WheelDown`) as 70 ms
/// button presses spaced 40 ms apart so titles reliably register each notch
/// when bound to a gamepad button in `bindings.ini` (e.g. `DpadUp = Up, WheelUp`).
#[derive(Debug, Default, Clone)]
pub struct WheelPulseQueue {
    up: WheelChannel,
    down: WheelChannel,
}

impl WheelPulseQueue {
    /// Enqueues `delta` wheel notches (`> 0` = `WheelUp`, `< 0` = `WheelDown`).
    pub fn enqueue_notches(&mut self, delta: i32) {
        if delta > 0 {
            self.up.enqueue(delta as usize);
        } else if delta < 0 {
            self.down.enqueue(delta.unsigned_abs() as usize);
        }
    }

    /// Evaluates the queue at `now_ms`, returning `(wheel_up_pressed, wheel_down_pressed)`.
    pub fn poll(&mut self, now_ms: u64) -> (bool, bool) {
        (self.up.poll(now_ms), self.down.poll(now_ms))
    }

    /// Returns `(pending_up, pending_down)` notch counts waiting to fire.
    pub fn pending_counts(&self) -> (usize, usize) {
        (self.up.queued, self.down.queued)
    }
}

/// One recorded gamepad frame for deterministic unattended regression replay
/// (`INPUT_RECORD` / `INPUT_REPLAY`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PadFrame {
    pub frame: u64,
    pub buttons: u32,
    pub lx: i16,
    pub ly: i16,
    pub rx: i16,
    pub ry: i16,
    pub lt: u8,
    pub rt: u8,
}

impl PadFrame {
    pub fn encode_line(&self) -> String {
        format!(
            "{} {:08x} {} {} {} {} {} {}",
            self.frame, self.buttons, self.lx, self.ly, self.rx, self.ry, self.lt, self.rt
        )
    }

    pub fn parse_line(line: &str) -> Option<Self> {
        let mut it = line.split_whitespace();
        Some(Self {
            frame: it.next()?.parse().ok()?,
            buttons: u32::from_str_radix(it.next()?, 16).ok()?,
            lx: it.next()?.parse().ok()?,
            ly: it.next()?.parse().ok()?,
            rx: it.next()?.parse().ok()?,
            ry: it.next()?.parse().ok()?,
            lt: it.next()?.parse().ok()?,
            rt: it.next()?.parse().ok()?,
        })
    }
}

/// Returns `true` when the `.go` synchronization gate file exists for unattended replay.
pub fn go_gate_ready(path: &std::path::Path) -> bool {
    path.exists()
}

/// Returns `true` when gamepad/keyboard polling should remain active while the
/// window is unfocused (`STRATA_BACKGROUND=run`).
pub fn should_poll_when_unfocused() -> bool {
    background_behavior_from_env() == BackgroundBehavior::Run
}

/// Whether host input may reach the title: only while one of this process's
/// windows has focus, unless background polling was requested.
pub const fn focus_allows_host_input(focused: bool, run_in_background: bool) -> bool {
    focused || run_in_background
}

/// Whether the foreground window belongs to this process. Hosts without a
/// window system integration (non-Windows) report `true`; they have no OS
/// input polling to gate.
pub fn process_has_foreground() -> bool {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetForegroundWindow() -> *mut std::ffi::c_void;
            fn GetWindowThreadProcessId(hwnd: *mut std::ffi::c_void, pid: *mut u32) -> u32;
        }
        // SAFETY: plain Win32 queries; a null window yields no process.
        let hwnd = unsafe { GetForegroundWindow() };
        if hwnd.is_null() {
            return false;
        }
        let mut pid = 0u32;
        unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
        pid == std::process::id()
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// Whether host keyboard, mouse and controller state should be sampled now
/// (`STRATA_BACKGROUND=run` keeps sampling while unfocused).
pub fn host_input_allowed() -> bool {
    static RUN_IN_BACKGROUND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let background = *RUN_IN_BACKGROUND.get_or_init(should_poll_when_unfocused);
    focus_allows_host_input(background || process_has_foreground(), background)
}

/// Loads active key bindings from `bindings.ini` (or `STRATA_BINDINGS_INI`),
/// falling back to `KeyBindings::action_preset()` when `STRATA_KBM_ACTION=1`.
pub fn load_active_key_bindings() -> KeyBindings {
    if let Ok(path) = crate::envx::var("STRATA_BINDINGS_INI")
        && let Ok(text) = std::fs::read_to_string(path)
    {
        return KeyBindings::parse_ini(&text);
    }
    if let Ok(text) = std::fs::read_to_string("bindings.ini") {
        return KeyBindings::parse_ini(&text);
    }
    if crate::envx::var("STRATA_KBM_ACTION").ok().as_deref() == Some("1") {
        return KeyBindings::action_preset();
    }
    KeyBindings::default()
}

/// Stateful pad frame recorder/replayer driven by `INPUT_RECORD` / `INPUT_REPLAY`.
#[derive(Debug, Default)]
pub struct PadSession {
    pub record_path: Option<std::path::PathBuf>,
    pub replay_frames: Vec<PadFrame>,
    pub replay_cursor: usize,
    pub go_gate: Option<std::path::PathBuf>,
}

impl PadSession {
    pub fn from_env() -> Self {
        let record_path = crate::envx::var_os("INPUT_RECORD").map(std::path::PathBuf::from);
        let replay_frames = crate::envx::var_os("INPUT_REPLAY")
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|text| text.lines().filter_map(PadFrame::parse_line).collect())
            .unwrap_or_default();
        let go_gate = crate::envx::var_os("INPUT_GO_GATE").map(std::path::PathBuf::from);
        Self {
            record_path,
            replay_frames,
            replay_cursor: 0,
            go_gate,
        }
    }

    pub fn record(&self, frame: PadFrame) {
        if let Some(path) = &self.record_path {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = writeln!(f, "{}", frame.encode_line());
            }
        }
    }

    pub fn next_replay(&mut self) -> Option<PadFrame> {
        if let Some(gate) = &self.go_gate
            && !go_gate_ready(gate)
        {
            return None;
        }
        let frame = self.replay_frames.get(self.replay_cursor).copied()?;
        self.replay_cursor += 1;
        Some(frame)
    }
}

/// `STRATA_KEEP_AWAKE=1` requests Windows `SetThreadExecutionState` keep-awake (Item 53).
pub fn keep_awake_enabled() -> bool {
    !crate::envx::var("STRATA_KEEP_AWAKE").is_ok_and(|v| v == "0")
}

/// `STRATA_GFX_KEYCAPS=1` enables optional Scaleform GFX gamepad-to-PC-keycap rewriting (Item 53).
pub fn gfx_keycaps_enabled() -> bool {
    crate::envx::var("STRATA_GFX_KEYCAPS").is_ok_and(|v| v == "1")
}

/// Button prompt icon style controlled by `STRATA_PROMPTS=keyboard|playstation|xbox`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptStyle {
    Xbox,
    PlayStation,
    Keyboard,
}

/// Parses `STRATA_PROMPTS` (`keyboard`, `playstation`, or `xbox`; defaults to `Xbox`).
pub fn prompt_style_from_str(s: &str) -> PromptStyle {
    match s.trim().to_ascii_lowercase().as_str() {
        "keyboard" | "kbm" | "mnk" => PromptStyle::Keyboard,
        "playstation" | "ps" | "ps5" | "ps4" => PromptStyle::PlayStation,
        _ => PromptStyle::Xbox,
    }
}

/// Active button prompt style from `STRATA_PROMPTS`.
pub fn prompt_style_from_env() -> PromptStyle {
    crate::envx::var("STRATA_PROMPTS")
        .map(|v| prompt_style_from_str(&v))
        .unwrap_or(PromptStyle::Xbox)
}

/// `STRATA_MOUSE_CLIP=1` confines the OS cursor to the game window while focused.
pub fn mouse_clip_enabled() -> bool {
    crate::envx::var("STRATA_MOUSE_CLIP")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Applies or releases Win32 `ClipCursor` confinement for `hwnd` when
/// `STRATA_MOUSE_CLIP=1` is enabled (passing `clip = false` always unclips).
pub fn apply_mouse_clip(hwnd: *mut std::ffi::c_void, clip: bool) -> bool {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Rect {
            left: i32,
            top: i32,
            right: i32,
            bottom: i32,
        }
        unsafe extern "system" {
            fn GetWindowRect(hwnd: *mut std::ffi::c_void, rect: *mut Rect) -> i32;
            fn ClipCursor(rect: *const Rect) -> i32;
        }
        if !clip || !mouse_clip_enabled() || hwnd.is_null() {
            return unsafe { ClipCursor(std::ptr::null()) } != 0;
        }
        let mut rect = Rect {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        if unsafe { GetWindowRect(hwnd, &mut rect) } == 0 {
            return false;
        }
        unsafe { ClipCursor(&rect) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd, clip);
        false
    }
}

/// Rewrites Xbox button prompt tokens (e.g. `[A]`, `[B]`, `[X]`, `[Y]`, `[LB]`, `[RB]`)
/// for Scaleform/GFx UI movies according to `STRATA_GFX_KEYCAPS` and `STRATA_PROMPTS`.
pub fn rewrite_gfx_prompt_label(label: &str) -> String {
    let style = if gfx_keycaps_enabled() {
        PromptStyle::Keyboard
    } else {
        prompt_style_from_env()
    };
    match style {
        PromptStyle::Xbox => label.to_string(),
        PromptStyle::Keyboard => label
            .replace("[A]", "[Enter]")
            .replace("[B]", "[Esc]")
            .replace("[X]", "[R]")
            .replace("[Y]", "[F]")
            .replace("[LB]", "[Q]")
            .replace("[RB]", "[E]")
            .replace("[LT]", "[RMB]")
            .replace("[RT]", "[LMB]"),
        PromptStyle::PlayStation => label
            .replace("[A]", "[Cross]")
            .replace("[B]", "[Circle]")
            .replace("[X]", "[Square]")
            .replace("[Y]", "[Triangle]")
            .replace("[LB]", "[L1]")
            .replace("[RB]", "[R1]")
            .replace("[LT]", "[L2]")
            .replace("[RT]", "[R2]"),
    }
}

static F1_SAVE_SHARE_OPEN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Toggles the F1 in-menu save export/import sharing overlay hook.
pub fn toggle_f1_save_share_menu() -> bool {
    let prev = F1_SAVE_SHARE_OPEN.fetch_xor(true, std::sync::atomic::Ordering::AcqRel);
    !prev
}

/// Returns whether the F1 in-menu save export/import overlay hook is open.
pub fn f1_save_share_menu_open() -> bool {
    F1_SAVE_SHARE_OPEN.load(std::sync::atomic::Ordering::Acquire)
}

/// KBM driving aim/fire virtual-key bindings (`STRATA_CAR_AIM`, `STRATA_CAR_FIRE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CarKbmBindings {
    /// Virtual-key code for vehicle aim (default: `VK_RBUTTON = 0x02`).
    pub aim_vk: u16,
    /// Virtual-key code for vehicle fire (default: `VK_LBUTTON = 0x01`).
    pub fire_vk: u16,
}

impl Default for CarKbmBindings {
    fn default() -> Self {
        Self {
            aim_vk: 0x02,
            fire_vk: 0x01,
        }
    }
}

impl CarKbmBindings {
    pub fn from_env() -> Self {
        let parse_vk = |name: &str, default: u16| -> u16 {
            let Ok(raw) = crate::envx::var(name) else {
                return default;
            };
            let s = raw.trim();
            if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                u16::from_str_radix(hex, 16).unwrap_or(default)
            } else {
                s.parse::<u16>().unwrap_or(default)
            }
        };
        Self {
            aim_vk: parse_vk("STRATA_CAR_AIM", 0x02),
            fire_vk: parse_vk("STRATA_CAR_FIRE", 0x01),
        }
    }
}

/// Detects the `L3 + R3` chord for overlay menu navigation (Item 53).
pub const fn is_l3_r3_chord(buttons: u16) -> bool {
    const L3: u16 = 0x0040;
    const R3: u16 = 0x0080;
    (buttons & (L3 | R3)) == (L3 | R3)
}

/// 1:1 mouse camera aiming state with ADS scaling, auto-cursor release & context mode (Item 53).
#[derive(Debug, Clone, Copy)]
pub struct MouseAimState {
    pub radians_per_count: f32,
    pub ads_scale: f32,
    pub ads_active: bool,
    pub driving_mode: bool,
    pub cursor_released: bool,
}

impl Default for MouseAimState {
    fn default() -> Self {
        Self {
            radians_per_count: 0.0022,
            ads_scale: 0.55,
            ads_active: false,
            driving_mode: false,
            cursor_released: false,
        }
    }
}

impl MouseAimState {
    pub fn delta_radians(&self, dx: f32, dy: f32) -> (f32, f32) {
        if self.cursor_released {
            return (0.0, 0.0);
        }
        let scale = self.radians_per_count * if self.ads_active { self.ads_scale } else { 1.0 };
        (dx * scale, dy * scale)
    }
}

/// Mouse counts per second that give full right-stick deflection at sensitivity 1.0.
pub const MOUSE_FULL_SPEED: f32 = 4000.0;
/// Slower than this (counts/s), the virtual right stick rests.
pub const MOUSE_REST_SPEED: f32 = 20.0;
/// Minimum deflection past a game's inner stick dead zone.
pub const MOUSE_STICK_START: f32 = 0.15;
/// Exponential velocity smoothing time constant (seconds).
pub const MOUSE_SMOOTHING_S: f32 = 0.03;

/// Left stick from WASD / directional keys, normalized to the unit circle on diagonals.
pub fn stick_from_keys(up: bool, left: bool, down: bool, right: bool) -> (f32, f32) {
    let x = (right as i32 - left as i32) as f32;
    let y = (up as i32 - down as i32) as f32;
    let len = (x * x + y * y).sqrt();
    if len == 0.0 {
        (0.0, 0.0)
    } else {
        (x / len, y / len)
    }
}

/// Convert smoothed mouse velocity (counts/s, screen Y downward) into right-stick deflection.
pub fn stick_from_mouse(vx: f32, vy: f32, sensitivity: f32) -> (f32, f32) {
    let speed = (vx * vx + vy * vy).sqrt();
    if speed < MOUSE_REST_SPEED || sensitivity <= 0.0 {
        return (0.0, 0.0);
    }
    let m = (speed * sensitivity / MOUSE_FULL_SPEED).min(1.0);
    let out = MOUSE_STICK_START + (1.0 - MOUSE_STICK_START) * m;
    (vx / speed * out, -vy / speed * out)
}

/// Exponentially smoothed mouse velocity (counts/s).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MouseVelocity {
    pub x: f32,
    pub y: f32,
}

impl MouseVelocity {
    pub fn update(&mut self, dx: i32, dy: i32, dt: f32) {
        let dt = dt.clamp(0.001, 0.1);
        let a = 1.0 - (-dt / MOUSE_SMOOTHING_S).exp();
        self.x += a * (dx as f32 / dt - self.x);
        self.y += a * (dy as f32 / dt - self.y);
    }

    pub fn to_stick(self, sensitivity: f32) -> (f32, f32) {
        stick_from_mouse(self.x, self.y, sensitivity)
    }
}

const NOTCH_HOLD_US: u64 = 50_000;
const NOTCH_GAP_US: u64 = 50_000;

/// Converts mouse-wheel notches into timed bumper presses.
#[derive(Debug, Default)]
pub struct WheelNotchQueue {
    pending: i32,
    current: Option<(u16, u64)>,
}

impl WheelNotchQueue {
    pub fn push_notches(&mut self, n: i32) {
        self.pending = (self.pending + n).clamp(-8, 8);
    }

    /// Returns the bumper bit (`BTN_RIGHT_SHOULDER` / `BTN_LEFT_SHOULDER`) currently held.
    pub fn step(&mut self, dt_s: f32) -> u16 {
        if let Some((btn, elapsed)) = self.current.as_mut() {
            *elapsed += (dt_s.max(0.0) * 1e6).round() as u64;
            if *elapsed < NOTCH_HOLD_US {
                return *btn;
            }
            if *elapsed < NOTCH_HOLD_US + NOTCH_GAP_US {
                return 0;
            }
            self.current = None;
        }
        if self.pending == 0 {
            return 0;
        }
        let btn = if self.pending > 0 {
            self.pending -= 1;
            BTN_RIGHT_SHOULDER
        } else {
            self.pending += 1;
            BTN_LEFT_SHOULDER
        };
        self.current = Some((btn, 0));
        btn
    }
}

/// Direct 1:1 raw mouse camera hook accumulator (radians per raw count).
#[derive(Debug, Clone, Copy)]
pub struct MouseCameraHook {
    pub enabled: bool,
    pub sensitivity: f32,
    pub invert_y: bool,
    pending_dx: f32,
    pending_dy: f32,
}

impl Default for MouseCameraHook {
    fn default() -> Self {
        Self {
            enabled: true,
            sensitivity: 0.0022,
            invert_y: false,
            pending_dx: 0.0,
            pending_dy: 0.0,
        }
    }
}

impl MouseCameraHook {
    pub fn push_raw_delta(&mut self, dx: i32, dy: i32) {
        if !self.enabled {
            return;
        }
        self.pending_dx += dx as f32 * self.sensitivity;
        let sy = if self.invert_y { -1.0 } else { 1.0 };
        self.pending_dy += dy as f32 * self.sensitivity * sy;
    }

    /// Consume accumulated `(yaw_delta, pitch_delta)` for this frame.
    pub fn take_delta(&mut self) -> (f32, f32) {
        let out = (self.pending_dx, self.pending_dy);
        self.pending_dx = 0.0;
        self.pending_dy = 0.0;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_input_is_gated_by_focus_unless_background_polling_is_requested() {
        assert!(focus_allows_host_input(true, false));
        assert!(!focus_allows_host_input(false, false));
        assert!(focus_allows_host_input(false, true));
        #[cfg(not(windows))]
        assert!(process_has_foreground());
    }

    #[test]
    fn velocity_smoothed_kbm_and_camera_hook() {
        let (x, y) = stick_from_keys(true, false, false, true);
        assert!(((x * x + y * y).sqrt() - 1.0).abs() < 1e-5);

        let mut vel = MouseVelocity::default();
        vel.update(100, 0, 0.016);
        let (rx, ry) = vel.to_stick(1.0);
        assert!(rx > MOUSE_STICK_START && ry.abs() < 1e-5);

        let mut wheel = WheelNotchQueue::default();
        wheel.push_notches(1);
        assert_eq!(wheel.step(0.0), BTN_RIGHT_SHOULDER);
        assert_eq!(wheel.step(0.06), 0);

        let mut cam = MouseCameraHook::default();
        cam.push_raw_delta(10, -5);
        let (yaw, pitch) = cam.take_delta();
        assert!(yaw > 0.0 && pitch < 0.0);
        assert_eq!(cam.take_delta(), (0.0, 0.0));
    }

    #[test]
    fn sticks_and_triggers_use_xinput_dead_zones() {
        assert_eq!(stick(5000, 0, LEFT_DEADZONE), (0.0, 0.0));
        let (x, y) = stick(32767, 0, LEFT_DEADZONE);
        assert!((x - 1.0).abs() < 1e-4 && y == 0.0);
        let (x, y) = stick(-32768, -32768, LEFT_DEADZONE);
        assert!(x < -0.7 && y < -0.7 && (x * x + y * y).sqrt() <= 1.0001);
        assert_eq!(trigger(20), 0.0);
        assert_eq!(trigger(255), 1.0);
        let pad = XInputState {
            buttons: BTN_A | BTN_LEFT_SHOULDER,
            right_trigger: 255,
            ..Default::default()
        }
        .to_gamepad();
        assert_eq!(pad.buttons, BTN_A | BTN_LEFT_SHOULDER);
        assert_eq!(pad.right_trigger, 1.0);
    }

    #[test]
    fn polling_without_a_controller_is_harmless() {
        // Machines without controllers (CI) report none; with one, a state.
        let _ = first_controller();
        let _ = set_rumble(3, 0.0, 0.0);
    }

    #[test]
    fn key_bindings_and_pad_frame_roundtrip() {
        let kb = KeyBindings::action_preset();
        assert_eq!(kb.map.get("move_up").map(String::as_str), Some("W"));
        assert_eq!(kb.map.get("enter_vehicle").map(String::as_str), Some("F"));

        let custom = KeyBindings::parse_ini("[controls]\n# comment\njump = Space\n");
        assert_eq!(custom.map.get("jump").map(String::as_str), Some("Space"));

        let frame = PadFrame {
            frame: 42,
            buttons: 0x1234_5678,
            lx: -12000,
            ly: 16000,
            rx: 500,
            ry: -500,
            lt: 128,
            rt: 255,
        };
        let encoded = frame.encode_line();
        assert_eq!(PadFrame::parse_line(&encoded), Some(frame));
    }

    #[test]
    fn wheel_notch_queue_pulses_70ms_with_40ms_gap() {
        let kb = KeyBindings::parse_ini("DpadUp = Up, WheelUp\nDpadDown = Down, WheelDown\n");
        assert_eq!(kb.keys_for("dpadup"), vec!["Up", "WheelUp"]);
        assert_eq!(kb.actions_bound_to_wheel(true), vec!["dpadup"]);
        assert_eq!(kb.actions_bound_to_wheel(false), vec!["dpaddown"]);

        let mut q = WheelPulseQueue::default();
        q.enqueue_notches(2);
        assert_eq!(q.pending_counts(), (2, 0));

        // First notch active for [100, 170)
        assert_eq!(q.poll(100), (true, false));
        assert_eq!(q.poll(169), (true, false));
        // 40 ms gap for [170, 210)
        assert_eq!(q.poll(170), (false, false));
        assert_eq!(q.poll(209), (false, false));
        // Second notch active for [210, 280)
        assert_eq!(q.poll(210), (true, false));
        assert_eq!(q.poll(279), (true, false));
        assert_eq!(q.poll(280), (false, false));
        assert_eq!(q.pending_counts(), (0, 0));
    }
}
