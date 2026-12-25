//! PlayStation controllers (DualShock 4, DualSense / Edge) over raw HID.
//!
//! These pads do not appear through XInput. Strata finds them through the
//! HID class (`setupapi` / `hid.dll`), reads their input reports on a
//! background thread (USB report `0x01`; Bluetooth `0x11` for DualShock 4,
//! `0x31` for DualSense), and maps them onto the Xbox pad layout:
//! cross = A, circle = B, square = X, triangle = Y, options = menu,
//! share / create = view, touchpad press = view as well.

use std::sync::{Mutex, OnceLock};

use crate::input::{self as xi, GamepadState};

const SONY: u16 = 0x054C;
const DS4: [u16; 2] = [0x05C4, 0x09CC];
const DUALSENSE: [u16; 2] = [0x0CE6, 0x0DF2];

/// Returns whether generic HID / DirectInput gamepads are enabled (`STRATA_GENERIC_PADS`,
/// default `true`; set to `0`/`false`/`off` to disable).
pub fn generic_pads_enabled() -> bool {
    crate::envx::var("STRATA_GENERIC_PADS")
        .or_else(|_| crate::envx::var("GENERIC_PADS"))
        .ok()
        .map(|v| {
            let s = v.trim();
            !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        })
        .unwrap_or(true)
}

/// Custom button remapping for generic HID / DirectInput pads (`STRATA_PAD_BUTTONS`).
///
/// Format: comma-separated `xbox_name=1_based_hid_button` pairs, e.g.
/// `a=2,b=3,x=1,y=4,lb=5,rb=6,view=9,menu=10,ls=11,rs=12`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PadButtonMap {
    /// `(1_based_hid_button_index, xinput_button_mask)` pairs.
    pub bindings: Vec<(u8, u16)>,
}

impl Default for PadButtonMap {
    fn default() -> Self {
        Self {
            bindings: vec![
                (1, xi::BTN_X),
                (2, xi::BTN_A),
                (3, xi::BTN_B),
                (4, xi::BTN_Y),
                (5, xi::BTN_LEFT_SHOULDER),
                (6, xi::BTN_RIGHT_SHOULDER),
                (9, xi::BTN_VIEW),
                (10, xi::BTN_MENU),
                (11, xi::BTN_LEFT_THUMB),
                (12, xi::BTN_RIGHT_THUMB),
            ],
        }
    }
}

impl PadButtonMap {
    /// Parses a `STRATA_PAD_BUTTONS` string, overriding default bindings for any named button.
    pub fn parse(raw: &str) -> Self {
        let mut map = Self::default();
        for part in raw.split(',') {
            let Some((name, idx_str)) = part.trim().split_once('=') else {
                continue;
            };
            let Ok(btn_idx) = idx_str.trim().parse::<u8>() else {
                continue;
            };
            if btn_idx == 0 || btn_idx > 32 {
                continue;
            }
            let mask = match name.trim().to_ascii_lowercase().as_str() {
                "a" => xi::BTN_A,
                "b" => xi::BTN_B,
                "x" => xi::BTN_X,
                "y" => xi::BTN_Y,
                "lb" | "l1" => xi::BTN_LEFT_SHOULDER,
                "rb" | "r1" => xi::BTN_RIGHT_SHOULDER,
                "view" | "back" | "select" | "share" => xi::BTN_VIEW,
                "menu" | "start" | "options" => xi::BTN_MENU,
                "ls" | "l3" => xi::BTN_LEFT_THUMB,
                "rs" | "r3" => xi::BTN_RIGHT_THUMB,
                _ => continue,
            };
            map.bindings.retain(|&(_, m)| m != mask);
            map.bindings.push((btn_idx, mask));
        }
        map
    }

    /// Loads `STRATA_PAD_BUTTONS` (or `PAD_BUTTONS`) from the environment.
    pub fn from_env() -> Self {
        crate::envx::var("STRATA_PAD_BUTTONS")
            .or_else(|_| crate::envx::var("PAD_BUTTONS"))
            .ok()
            .map(|s| Self::parse(&s))
            .unwrap_or_default()
    }

    /// Maps a 32-bit raw HID button bitmask (bit 0 = button 1) into XInput `wButtons`.
    pub fn apply_to_raw_buttons(&self, raw_mask: u32) -> u16 {
        let mut out = 0u16;
        for &(btn_idx, mask) in &self.bindings {
            if (1..=32).contains(&btn_idx) && ((raw_mask >> (btn_idx - 1)) & 1) != 0 {
                out |= mask;
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadKind {
    DualShock4,
    DualSense,
}

pub fn kind_of(vendor: u16, product: u16) -> Option<PadKind> {
    if vendor != SONY {
        return None;
    }
    if DS4.contains(&product) {
        Some(PadKind::DualShock4)
    } else if DUALSENSE.contains(&product) {
        Some(PadKind::DualSense)
    } else {
        None
    }
}

fn axis(v: u8) -> f32 {
    let f = (f32::from(v) - 127.5) / 127.5;
    if f.abs() < 0.08 {
        0.0
    } else {
        f.clamp(-1.0, 1.0)
    }
}

fn hat(h: u8) -> u16 {
    match h & 0xf {
        0 => xi::BTN_DPAD_UP,
        1 => xi::BTN_DPAD_UP | xi::BTN_DPAD_RIGHT,
        2 => xi::BTN_DPAD_RIGHT,
        3 => xi::BTN_DPAD_RIGHT | xi::BTN_DPAD_DOWN,
        4 => xi::BTN_DPAD_DOWN,
        5 => xi::BTN_DPAD_DOWN | xi::BTN_DPAD_LEFT,
        6 => xi::BTN_DPAD_LEFT,
        7 => xi::BTN_DPAD_LEFT | xi::BTN_DPAD_UP,
        _ => 0,
    }
}

/// Parses one input report into the Xbox layout.
pub fn parse_report(kind: PadKind, r: &[u8]) -> Option<GamepadState> {
    // Offset of the left-stick X byte, by report id.
    let base = match (kind, *r.first()?) {
        (_, 0x01) => 1,
        (PadKind::DualShock4, 0x11) => 3,
        (PadKind::DualSense, 0x31) => 2,
        _ => return None,
    };
    let b = |i: usize| r.get(base + i).copied();
    let (lx, ly, rx, ry) = (b(0)?, b(1)?, b(2)?, b(3)?);
    // DualShock 4: buttons at +4..+6, triggers at +7/+8.
    // DualSense: triggers at +4/+5, buttons at +7..+9.
    let (face, shoulders, sys, lt, rt) = match kind {
        PadKind::DualShock4 => (b(4)?, b(5)?, b(6)?, b(7)?, b(8)?),
        PadKind::DualSense => (b(7)?, b(8)?, b(9)?, b(4)?, b(5)?),
    };
    let mut buttons = hat(face);
    for (bit, x) in [
        (0x10, xi::BTN_X), // square
        (0x20, xi::BTN_A), // cross
        (0x40, xi::BTN_B), // circle
        (0x80, xi::BTN_Y), // triangle
    ] {
        if face & bit != 0 {
            buttons |= x;
        }
    }
    for (bit, x) in [
        (0x01, xi::BTN_LEFT_SHOULDER),
        (0x02, xi::BTN_RIGHT_SHOULDER),
        (0x10, xi::BTN_VIEW), // share / create
        (0x20, xi::BTN_MENU), // options
        (0x40, xi::BTN_LEFT_THUMB),
        (0x80, xi::BTN_RIGHT_THUMB),
    ] {
        if shoulders & bit != 0 {
            buttons |= x;
        }
    }
    // The touchpad click (bit 1 of the system byte).
    if sys & 0x02 != 0 {
        buttons |= xi::BTN_VIEW;
    }
    Some(GamepadState {
        buttons,
        left_trigger: f32::from(lt) / 255.0,
        right_trigger: f32::from(rt) / 255.0,
        left_stick_x: axis(lx),
        left_stick_y: -axis(ly),
        right_stick_x: axis(rx),
        right_stick_y: -axis(ry),
    })
}

/// The latest state of each connected pad, newest pad last.
fn pads() -> &'static Mutex<Vec<(PadKind, Option<GamepadState>)>> {
    static P: OnceLock<Mutex<Vec<(PadKind, Option<GamepadState>)>>> = OnceLock::new();
    P.get_or_init(|| {
        let m = Mutex::new(Vec::new());
        start_readers();
        m
    })
}

/// Builds a 48-byte DualSense USB rumble output report (`0x02`).
pub fn build_dualsense_rumble_report(left_motor: u8, right_motor: u8) -> [u8; 48] {
    let mut report = [0u8; 48];
    report[0] = 0x02; // USB output report ID
    report[1] = 0x03; // valid_flag0: compatible vibration + haptics
    report[2] = 0x00; // valid_flag1
    report[3] = right_motor;
    report[4] = left_motor;
    report
}

/// Exponential retry backoff for transient HID read/write failures.
#[derive(Debug, Clone, Copy)]
pub struct HidRetryBackoff {
    failures: u32,
}

impl HidRetryBackoff {
    pub const fn new() -> Self {
        Self { failures: 0 }
    }

    pub fn reset(&mut self) {
        self.failures = 0;
    }

    pub fn next_delay(&mut self) -> std::time::Duration {
        let ms = match self.failures {
            0 => 50,
            1 => 200,
            2 => 500,
            _ => 2000,
        };
        self.failures = self.failures.saturating_add(1);
        std::time::Duration::from_millis(ms)
    }
}

impl Default for HidRetryBackoff {
    fn default() -> Self {
        Self::new()
    }
}

/// The first PlayStation pad with a reading.
pub fn first_pad() -> Option<(PadKind, GamepadState)> {
    if crate::envx::var_os("STRATA_NO_HID_PADS").is_some() {
        return None;
    }
    pads()
        .lock()
        .ok()?
        .iter()
        .find_map(|(k, s)| s.map(|s| (*k, s)))
}

#[cfg(not(windows))]
fn start_readers() {}

#[cfg(windows)]
fn start_readers() {
    // Enumeration and reads run off the caller's thread; a pad plugged in
    // later is found by the periodic rescan (hot-plug).
    let _ = std::thread::Builder::new()
        .name("strata-hid-scan".into())
        .spawn(|| {
            let mut open =
                std::collections::HashMap::<String, (usize, std::thread::JoinHandle<()>)>::new();
            let mut available_slots = Vec::new();
            loop {
                open.retain(|_, (slot, reader)| {
                    if reader.is_finished() {
                        pads().lock().unwrap()[*slot].1 = None;
                        available_slots.push(*slot);
                        false
                    } else {
                        true
                    }
                });
                for (path, kind) in win::enumerate() {
                    if open.contains_key(&path) {
                        continue;
                    }
                    let slot = {
                        let mut g = pads().lock().unwrap();
                        if let Some(slot) = available_slots.pop() {
                            g[slot] = (kind, None);
                            slot
                        } else {
                            g.push((kind, None));
                            g.len() - 1
                        }
                    };
                    let reader_path = path.clone();
                    match std::thread::Builder::new()
                        .name("strata-hid-pad".into())
                        .spawn(move || {
                            win::read_loop(&reader_path, kind, |s| {
                                if let Ok(mut g) = pads().lock()
                                    && let Some(e) = g.get_mut(slot)
                                {
                                    e.1 = s;
                                }
                            })
                        }) {
                        Ok(reader) => {
                            open.insert(path, (slot, reader));
                        }
                        Err(_) => available_slots.push(slot),
                    }
                }
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        });
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    use super::{
        ExtendedPadKind, MenuPad, PadKind, extended_kind_of, kind_of, parse_extended_report,
        parse_report,
    };
    use crate::input::GamepadState;

    #[repr(C)]
    struct Guid([u8; 16]);

    #[repr(C)]
    struct InterfaceData {
        size: u32,
        class: [u8; 16],
        flags: u32,
        reserved: usize,
    }

    #[repr(C)]
    struct Attributes {
        size: u32,
        vendor: u16,
        product: u16,
        version: u16,
    }

    #[link(name = "hid")]
    unsafe extern "system" {
        fn HidD_GetHidGuid(guid: *mut Guid);
        fn HidD_GetAttributes(dev: *mut c_void, attrs: *mut Attributes) -> u8;
    }

    #[link(name = "setupapi")]
    unsafe extern "system" {
        fn SetupDiGetClassDevsW(
            class: *const Guid,
            enumerator: *const u16,
            parent: *mut c_void,
            flags: u32,
        ) -> *mut c_void;
        fn SetupDiEnumDeviceInterfaces(
            set: *mut c_void,
            info: *mut c_void,
            class: *const Guid,
            index: u32,
            data: *mut InterfaceData,
        ) -> i32;
        fn SetupDiGetDeviceInterfaceDetailW(
            set: *mut c_void,
            data: *mut InterfaceData,
            detail: *mut u8,
            size: u32,
            required: *mut u32,
            info: *mut c_void,
        ) -> i32;
        fn SetupDiDestroyDeviceInfoList(set: *mut c_void) -> i32;
    }

    unsafe extern "system" {
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            sa: *mut c_void,
            disposition: u32,
            flags: u32,
            template: *mut c_void,
        ) -> *mut c_void;
        fn ReadFile(h: *mut c_void, buf: *mut u8, len: u32, read: *mut u32, ov: *mut c_void)
        -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
    }

    const INVALID: *mut c_void = usize::MAX as *mut c_void;

    fn open(path: &[u16], access: u32) -> Option<*mut c_void> {
        // FILE_SHARE_READ | FILE_SHARE_WRITE, OPEN_EXISTING.
        let h = unsafe {
            CreateFileW(
                path.as_ptr(),
                access,
                3,
                std::ptr::null_mut(),
                3,
                0,
                std::ptr::null_mut(),
            )
        };
        (h != INVALID && !h.is_null()).then_some(h)
    }

    /// Device paths and kinds of the connected PlayStation pads.
    pub fn enumerate() -> Vec<(String, PadKind)> {
        let mut out = Vec::new();
        unsafe {
            let mut g = Guid([0; 16]);
            HidD_GetHidGuid(&mut g);
            // DIGCF_PRESENT | DIGCF_DEVICEINTERFACE
            let set = SetupDiGetClassDevsW(&g, std::ptr::null(), std::ptr::null_mut(), 0x12);
            if set == INVALID {
                return out;
            }
            for i in 0.. {
                let mut d = InterfaceData {
                    size: std::mem::size_of::<InterfaceData>() as u32,
                    class: [0; 16],
                    flags: 0,
                    reserved: 0,
                };
                if SetupDiEnumDeviceInterfaces(set, std::ptr::null_mut(), &g, i, &mut d) == 0 {
                    break;
                }
                let mut need = 0u32;
                SetupDiGetDeviceInterfaceDetailW(
                    set,
                    &mut d,
                    std::ptr::null_mut(),
                    0,
                    &mut need,
                    std::ptr::null_mut(),
                );
                if need < 8 {
                    continue;
                }
                let mut buf = vec![0u8; need as usize];
                // SP_DEVICE_INTERFACE_DETAIL_DATA_W.cbSize is 8 on x64.
                buf[..4].copy_from_slice(&8u32.to_le_bytes());
                if SetupDiGetDeviceInterfaceDetailW(
                    set,
                    &mut d,
                    buf.as_mut_ptr(),
                    need,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ) == 0
                {
                    continue;
                }
                let wide: Vec<u16> = buf[4..]
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .take_while(|&c| c != 0)
                    .chain(std::iter::once(0))
                    .collect();
                let Some(h) = open(&wide, 0) else { continue };
                let mut a = Attributes {
                    size: std::mem::size_of::<Attributes>() as u32,
                    vendor: 0,
                    product: 0,
                    version: 0,
                };
                let ok = HidD_GetAttributes(h, &mut a) != 0;
                CloseHandle(h);
                if ok && let Some(kind) = kind_of(a.vendor, a.product) {
                    out.push((String::from_utf16_lossy(&wide[..wide.len() - 1]), kind));
                }
            }
            SetupDiDestroyDeviceInfoList(set);
        }
        out
    }

    /// Enumerates all supported HID controllers (PlayStation, Stadia, Generic HID).
    pub fn enumerate_extended() -> Vec<(String, ExtendedPadKind)> {
        let mut out = Vec::new();
        unsafe {
            let mut g = Guid([0; 16]);
            HidD_GetHidGuid(&mut g);
            let set = SetupDiGetClassDevsW(&g, std::ptr::null(), std::ptr::null_mut(), 0x12);
            if set == INVALID {
                return out;
            }
            for i in 0.. {
                let mut d = InterfaceData {
                    size: std::mem::size_of::<InterfaceData>() as u32,
                    class: [0; 16],
                    flags: 0,
                    reserved: 0,
                };
                if SetupDiEnumDeviceInterfaces(set, std::ptr::null_mut(), &g, i, &mut d) == 0 {
                    break;
                }
                let mut need = 0u32;
                SetupDiGetDeviceInterfaceDetailW(
                    set,
                    &mut d,
                    std::ptr::null_mut(),
                    0,
                    &mut need,
                    std::ptr::null_mut(),
                );
                if need < 8 {
                    continue;
                }
                let mut buf = vec![0u8; need as usize];
                buf[..4].copy_from_slice(&8u32.to_le_bytes());
                if SetupDiGetDeviceInterfaceDetailW(
                    set,
                    &mut d,
                    buf.as_mut_ptr(),
                    need,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ) == 0
                {
                    continue;
                }
                let wide: Vec<u16> = buf[4..]
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .take_while(|&c| c != 0)
                    .chain(std::iter::once(0))
                    .collect();
                let Some(h) = open(&wide, 0) else { continue };
                let mut a = Attributes {
                    size: std::mem::size_of::<Attributes>() as u32,
                    vendor: 0,
                    product: 0,
                    version: 0,
                };
                let ok = HidD_GetAttributes(h, &mut a) != 0;
                CloseHandle(h);
                if ok && let Some(kind) = extended_kind_of(a.vendor, a.product) {
                    out.push((String::from_utf16_lossy(&wide[..wide.len() - 1]), kind));
                }
            }
            SetupDiDestroyDeviceInfoList(set);
        }
        out
    }

    /// Reads reports from any [`ExtendedPadKind`] (PlayStation, Stadia, Generic HID)
    /// and delivers edge-triggered menu navigation via [`MenuPad`].
    pub fn read_loop_extended(
        path: &str,
        kind: ExtendedPadKind,
        update: impl Fn(Option<GamepadState>, u16),
    ) {
        let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
        let Some(h) = open(&wide, 0x8000_0000) else {
            return;
        };
        let mut buf = [0u8; 128];
        let mut menu_pad = MenuPad::default();
        loop {
            let mut n = 0u32;
            if unsafe {
                ReadFile(
                    h,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut n,
                    std::ptr::null_mut(),
                )
            } == 0
            {
                break;
            }
            if let Some(s) = parse_extended_report(kind, &buf[..n as usize]) {
                let newly = menu_pad.newly_pressed(s.buttons);
                update(Some(s), newly);
            }
        }
        update(None, 0);
        unsafe { CloseHandle(h) };
    }

    /// Reads reports until the pad goes away (`update(None)` then).
    pub fn read_loop(path: &str, kind: PadKind, update: impl Fn(Option<GamepadState>)) {
        let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
        let Some(h) = open(&wide, 0x8000_0000) else {
            return;
        }; // GENERIC_READ
        let mut buf = [0u8; 128];
        loop {
            let mut n = 0u32;
            if unsafe {
                ReadFile(
                    h,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut n,
                    std::ptr::null_mut(),
                )
            } == 0
            {
                break;
            }
            if let Some(s) = parse_report(kind, &buf[..n as usize]) {
                update(Some(s));
            }
        }
        update(None);
        unsafe { CloseHandle(h) };
    }
}

/// Google Stadia Controller USB/BT HID identifiers.
pub const STADIA_VID: u16 = 0x18D1;
pub const STADIA_PID: u16 = 0x9400;

/// Extended HID gamepad kind covering Sony, Stadia, and Generic HID pads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtendedPadKind {
    DualShock4,
    DualSense,
    Stadia,
    GenericHid,
}

/// Identifies a USB/Bluetooth HID controller by VID/PID.
pub fn extended_kind_of(vid: u16, pid: u16) -> Option<ExtendedPadKind> {
    if let Some(sony) = kind_of(vid, pid) {
        return Some(match sony {
            PadKind::DualShock4 => ExtendedPadKind::DualShock4,
            PadKind::DualSense => ExtendedPadKind::DualSense,
        });
    }
    if vid == STADIA_VID && pid == STADIA_PID {
        return Some(ExtendedPadKind::Stadia);
    }
    // Generic HID gamepad fallback for non-Xbox third-party controllers.
    if vid != 0x045E && vid != 0 {
        return Some(ExtendedPadKind::GenericHid);
    }
    None
}

/// Parses a Google Stadia Controller HID input report (`report_id == 0x03`, >= 10 bytes).
pub fn parse_stadia_report(r: &[u8]) -> Option<GamepadState> {
    if r.len() < 10 || r[0] != 0x03 {
        return None;
    }
    let hat = r[1] & 0x0F;
    let b2 = r[2];
    let b3 = r[3];
    let mut buttons = match hat {
        0 => xi::BTN_DPAD_UP,
        1 => xi::BTN_DPAD_UP | xi::BTN_DPAD_RIGHT,
        2 => xi::BTN_DPAD_RIGHT,
        3 => xi::BTN_DPAD_DOWN | xi::BTN_DPAD_RIGHT,
        4 => xi::BTN_DPAD_DOWN,
        5 => xi::BTN_DPAD_DOWN | xi::BTN_DPAD_LEFT,
        6 => xi::BTN_DPAD_LEFT,
        7 => xi::BTN_DPAD_UP | xi::BTN_DPAD_LEFT,
        _ => 0,
    };
    if b3 & 0x40 != 0 {
        buttons |= xi::BTN_A;
    }
    if b3 & 0x20 != 0 {
        buttons |= xi::BTN_B;
    }
    if b3 & 0x10 != 0 {
        buttons |= xi::BTN_X;
    }
    if b3 & 0x08 != 0 {
        buttons |= xi::BTN_Y;
    }
    if b3 & 0x04 != 0 {
        buttons |= xi::BTN_LEFT_SHOULDER;
    }
    if b3 & 0x02 != 0 {
        buttons |= xi::BTN_RIGHT_SHOULDER;
    }
    if b2 & 0x40 != 0 {
        buttons |= xi::BTN_VIEW;
    }
    if b2 & 0x20 != 0 {
        buttons |= xi::BTN_MENU;
    }
    if b3 & 0x01 != 0 {
        buttons |= xi::BTN_LEFT_THUMB;
    }
    if b2 & 0x80 != 0 {
        buttons |= xi::BTN_RIGHT_THUMB;
    }

    let axis = |v: u8| -> f32 { ((v as f32 - 128.0) / 127.0).clamp(-1.0, 1.0) };
    Some(GamepadState {
        buttons,
        left_stick_x: axis(r[4]),
        left_stick_y: -axis(r[5]),
        right_stick_x: axis(r[6]),
        right_stick_y: -axis(r[7]),
        left_trigger: r[8] as f32 / 255.0,
        right_trigger: r[9] as f32 / 255.0,
    })
}

/// Parses a standard Generic HID gamepad report (LX, LY, RX, RY, hat+face, shoulders, LT, RT).
pub fn parse_generic_hid_report(r: &[u8]) -> Option<GamepadState> {
    if r.len() < 8 {
        return None;
    }
    let axis = |v: u8| -> f32 { ((v as f32 - 128.0) / 127.0).clamp(-1.0, 1.0) };
    let mut buttons = 0u16;
    let face = r[4];
    if face & 0x10 != 0 {
        buttons |= xi::BTN_A;
    }
    if face & 0x20 != 0 {
        buttons |= xi::BTN_B;
    }
    if face & 0x40 != 0 {
        buttons |= xi::BTN_X;
    }
    if face & 0x80 != 0 {
        buttons |= xi::BTN_Y;
    }
    let sh = r[5];
    if sh & 0x01 != 0 {
        buttons |= xi::BTN_LEFT_SHOULDER;
    }
    if sh & 0x02 != 0 {
        buttons |= xi::BTN_RIGHT_SHOULDER;
    }
    if sh & 0x10 != 0 {
        buttons |= xi::BTN_VIEW;
    }
    if sh & 0x20 != 0 {
        buttons |= xi::BTN_MENU;
    }

    Some(GamepadState {
        buttons,
        left_stick_x: axis(r[0]),
        left_stick_y: -axis(r[1]),
        right_stick_x: axis(r[2]),
        right_stick_y: -axis(r[3]),
        left_trigger: r[6] as f32 / 255.0,
        right_trigger: r[7] as f32 / 255.0,
    })
}

/// Enumerates all supported HID controllers (PlayStation, Stadia, Generic HID).
pub fn enumerate_extended() -> Vec<(String, ExtendedPadKind)> {
    #[cfg(windows)]
    {
        win::enumerate_extended()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Reads reports from any [`ExtendedPadKind`] (PlayStation, Stadia, Generic HID)
/// and delivers edge-triggered menu navigation via [`MenuPad`].
pub fn read_loop_extended(
    path: &str,
    kind: ExtendedPadKind,
    update: impl Fn(Option<GamepadState>, u16),
) {
    #[cfg(windows)]
    {
        win::read_loop_extended(path, kind, update);
    }
    #[cfg(not(windows))]
    {
        let _ = (path, kind, update);
    }
}

/// Dispatches an HID report to the appropriate parser for [`ExtendedPadKind`].
pub fn parse_extended_report(kind: ExtendedPadKind, report: &[u8]) -> Option<GamepadState> {
    match kind {
        ExtendedPadKind::DualShock4 => parse_report(PadKind::DualShock4, report),
        ExtendedPadKind::DualSense => parse_report(PadKind::DualSense, report),
        ExtendedPadKind::Stadia => parse_stadia_report(report),
        ExtendedPadKind::GenericHid => parse_generic_hid_report(report),
    }
}

/// Edge-triggered menu navigation helper (`menu_pad`) for overlay/trainer menus.
#[derive(Debug, Default, Clone, Copy)]
pub struct MenuPad {
    prev_buttons: u16,
}

impl MenuPad {
    /// Returns newly pressed buttons since the previous poll.
    pub fn newly_pressed(&mut self, current_buttons: u16) -> u16 {
        let pressed = current_buttons & !self.prev_buttons;
        self.prev_buttons = current_buttons;
        pressed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dualshock4_usb_report_maps_to_the_xbox_layout() {
        // id, LX LY RX RY, hat=2 (right) + cross, L1 + options, sys, L2, R2
        let r = [0x01, 0xff, 0x00, 0x80, 0x80, 0x22, 0x21, 0x00, 0xff, 0x00];
        let s = parse_report(PadKind::DualShock4, &r).unwrap();
        assert_eq!(
            s.buttons,
            xi::BTN_DPAD_RIGHT | xi::BTN_A | xi::BTN_LEFT_SHOULDER | xi::BTN_MENU
        );
        assert_eq!((s.left_stick_x, s.left_stick_y), (1.0, 1.0));
        assert_eq!(s.right_stick_x, 0.0);
        assert_eq!((s.left_trigger, s.right_trigger), (1.0, 0.0));
    }

    #[test]
    fn dualsense_bluetooth_report_maps_to_the_xbox_layout() {
        // 0x31, seq, LX LY RX RY, L2 R2, counter, face (hat 8 = none, triangle),
        // shoulders (R1), sys (touchpad)
        let r = [
            0x31, 0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x88, 0x02, 0x02,
        ];
        let s = parse_report(PadKind::DualSense, &r).unwrap();
        assert_eq!(s.buttons, xi::BTN_Y | xi::BTN_RIGHT_SHOULDER | xi::BTN_VIEW);
        assert_eq!(s.right_stick_x, -1.0);
        assert!((s.right_trigger - 128.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn only_sony_pads_are_recognised() {
        assert_eq!(kind_of(0x054C, 0x0CE6), Some(PadKind::DualSense));
        assert_eq!(kind_of(0x045E, 0x0B12), None);
    }

    #[test]
    fn stadia_generic_and_menu_pad_parse_correctly() {
        assert_eq!(
            extended_kind_of(STADIA_VID, STADIA_PID),
            Some(ExtendedPadKind::Stadia)
        );
        assert_eq!(
            extended_kind_of(0x2DC8, 0x3106),
            Some(ExtendedPadKind::GenericHid)
        );

        let stadia = [0x03, 0x00, 0x20, 0x44, 0xFF, 0x80, 0x80, 0x80, 0xFF, 0x00];
        let s = parse_stadia_report(&stadia).unwrap();
        assert_eq!(
            s.buttons,
            xi::BTN_DPAD_UP | xi::BTN_A | xi::BTN_LEFT_SHOULDER | xi::BTN_MENU
        );
        assert_eq!(s.left_trigger, 1.0);

        let generic = [0x80, 0x80, 0x80, 0x80, 0x10, 0x20, 0x00, 0xFF];
        let g = parse_generic_hid_report(&generic).unwrap();
        assert_eq!(g.buttons, xi::BTN_A | xi::BTN_MENU);
        assert_eq!(g.right_trigger, 1.0);

        let mut mp = MenuPad::default();
        assert_eq!(mp.newly_pressed(xi::BTN_A), xi::BTN_A);
        assert_eq!(mp.newly_pressed(xi::BTN_A), 0);
        assert_eq!(mp.newly_pressed(xi::BTN_A | xi::BTN_B), xi::BTN_B);
    }
}
