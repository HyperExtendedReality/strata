//! Host keyboard state on Linux through evdev (`/dev/input/event*`).
//!
//! Keyboards are found through the stable `/dev/input/by-path/*-event-kbd`
//! (and `by-id`) links, read non-blocking, and their `EV_KEY` events folded
//! into a Windows virtual-key state table. Devices that go away are dropped
//! and the directory is rescanned periodically, which covers hotplug. Reading
//! needs permission on those nodes (normally the `input` group); without it
//! no keyboard is reported and the caller keeps its fallback.
//!
//! Event parsing and the keycode table are plain data code and are tested on
//! every platform; only opening devices needs a Unix host.

use std::collections::HashMap;
use std::io::Read;
use std::path::PathBuf;

/// Bytes of one 64-bit Linux `struct input_event`: `timeval` (16), type, code, value.
pub const INPUT_EVENT_BYTES: usize = 24;
const EV_KEY: u16 = 1;
/// Rescan interval for newly attached keyboards.
pub const RESCAN_MS: u64 = 2000;

/// Windows virtual key for a Linux `KEY_*` code, if it maps to one.
pub fn vk_for_keycode(code: u16) -> Option<u8> {
    Some(match code {
        1 => 0x1B,
        2..=10 => 0x31 + (code - 2) as u8,
        11 => 0x30,
        12 => 0xBD,
        13 => 0xBB,
        14 => 0x08,
        15 => 0x09,
        16..=25 => b"QWERTYUIOP"[(code - 16) as usize],
        26 => 0xDB,
        27 => 0xDD,
        28 | 96 => 0x0D,
        29 => 0xA2,
        30..=38 => b"ASDFGHJKL"[(code - 30) as usize],
        39 => 0xBA,
        40 => 0xDE,
        41 => 0xC0,
        42 => 0xA0,
        43 => 0xDC,
        44..=50 => b"ZXCVBNM"[(code - 44) as usize],
        51 => 0xBC,
        52 => 0xBE,
        53 => 0xBF,
        54 => 0xA1,
        55 => 0x6A,
        56 => 0xA4,
        57 => 0x20,
        58 => 0x14,
        59..=68 => 0x70 + (code - 59) as u8,
        69 => 0x90,
        70 => 0x91,
        71..=73 => 0x67 + (code - 71) as u8,
        74 => 0x6D,
        75..=77 => 0x64 + (code - 75) as u8,
        78 => 0x6B,
        79..=81 => 0x61 + (code - 79) as u8,
        82 => 0x60,
        83 => 0x6E,
        87 => 0x7A,
        88 => 0x7B,
        97 => 0xA3,
        98 => 0x6F,
        99 => 0x2C,
        100 => 0xA5,
        102 => 0x24,
        103 => 0x26,
        104 => 0x21,
        105 => 0x25,
        106 => 0x27,
        107 => 0x23,
        108 => 0x28,
        109 => 0x22,
        110 => 0x2D,
        111 => 0x2E,
        119 => 0x13,
        125 => 0x5B,
        126 => 0x5C,
        127 => 0x5D,
        _ => return None,
    })
}

/// Applies whole `input_event` records in `bytes` to `keys` (indexed by VK).
/// Key repeat (value 2) and unmapped codes are ignored; a trailing partial
/// record is left for the caller (returned as its length). Generic
/// Shift/Ctrl/Alt are kept consistent with their left/right keys.
pub fn apply_events(keys: &mut [bool; 256], bytes: &[u8]) -> usize {
    let whole = bytes.len() / INPUT_EVENT_BYTES * INPUT_EVENT_BYTES;
    for ev in bytes[..whole].chunks_exact(INPUT_EVENT_BYTES) {
        let kind = u16::from_le_bytes([ev[16], ev[17]]);
        let code = u16::from_le_bytes([ev[18], ev[19]]);
        let value = i32::from_le_bytes([ev[20], ev[21], ev[22], ev[23]]);
        if kind != EV_KEY || value == 2 {
            continue;
        }
        let Some(vk) = vk_for_keycode(code) else {
            continue;
        };
        let down = value != 0;
        keys[vk as usize] = down;
        let (generic, pair) = match vk {
            0xA0 | 0xA1 => (0x10, (0xA0, 0xA1)),
            0xA2 | 0xA3 => (0x11, (0xA2, 0xA3)),
            0xA4 | 0xA5 => (0x12, (0xA4, 0xA5)),
            _ => continue,
        };
        keys[generic] = keys[pair.0 as usize] || keys[pair.1 as usize];
    }
    bytes.len() - whole
}

struct Device {
    file: std::fs::File,
    /// Bytes of a record split across reads.
    partial: Vec<u8>,
}

/// The set of open host keyboards.
#[derive(Default)]
pub struct EvdevKeyboards {
    devices: HashMap<PathBuf, Device>,
    last_scan_ms: Option<u64>,
}

impl EvdevKeyboards {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn device_count(&self) -> usize {
        self.devices.len()
    }

    fn candidate_paths() -> Vec<PathBuf> {
        let mut out = Vec::new();
        for dir in ["/dev/input/by-path", "/dev/input/by-id"] {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            for e in entries.flatten() {
                let name = e.file_name();
                if name.to_string_lossy().ends_with("-event-kbd") {
                    // Resolve links so one keyboard is not opened twice.
                    if let Ok(real) = std::fs::canonicalize(e.path()) {
                        out.push(real);
                    }
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }

    fn open(path: &PathBuf) -> Option<std::fs::File> {
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true);
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(0o4000); // O_NONBLOCK
        }
        opts.open(path).ok()
    }

    /// Opens any keyboard not yet open; returns how many devices are open.
    pub fn scan(&mut self) -> usize {
        for path in Self::candidate_paths() {
            if self.devices.contains_key(&path) {
                continue;
            }
            if let Some(file) = Self::open(&path) {
                self.devices.insert(
                    path,
                    Device {
                        file,
                        partial: Vec::new(),
                    },
                );
            }
        }
        self.devices.len()
    }

    /// Drains pending events from every device into `keys`, rescanning at
    /// most every [`RESCAN_MS`]. A device that errors (unplugged) is closed
    /// and its held keys released.
    pub fn poll(&mut self, keys: &mut [bool; 256], now_ms: u64) {
        if self
            .last_scan_ms
            .is_none_or(|t| now_ms.saturating_sub(t) >= RESCAN_MS)
        {
            self.last_scan_ms = Some(now_ms);
            self.scan();
        }
        let mut gone = Vec::new();
        for (path, dev) in &mut self.devices {
            let mut buf = [0u8; INPUT_EVENT_BYTES * 64];
            loop {
                match dev.file.read(&mut buf) {
                    Ok(0) => {
                        gone.push(path.clone());
                        break;
                    }
                    Ok(n) => {
                        dev.partial.extend_from_slice(&buf[..n]);
                        let rest = apply_events(keys, &dev.partial);
                        let keep = dev.partial.split_off(dev.partial.len() - rest);
                        dev.partial = keep;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        gone.push(path.clone());
                        break;
                    }
                }
            }
        }
        if !gone.is_empty() {
            for path in gone {
                self.devices.remove(&path);
            }
            if self.devices.is_empty() {
                keys.fill(false);
            }
        }
    }
}

impl std::fmt::Debug for EvdevKeyboards {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvdevKeyboards")
            .field("devices", &self.devices.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(kind: u16, code: u16, value: i32) -> Vec<u8> {
        let mut b = vec![0u8; 16];
        b.extend_from_slice(&kind.to_le_bytes());
        b.extend_from_slice(&code.to_le_bytes());
        b.extend_from_slice(&value.to_le_bytes());
        b
    }

    #[test]
    fn keycodes_map_to_windows_virtual_keys() {
        assert_eq!(vk_for_keycode(30), Some(b'A'));
        assert_eq!(vk_for_keycode(44), Some(b'Z'));
        assert_eq!(vk_for_keycode(2), Some(b'1'));
        assert_eq!(vk_for_keycode(11), Some(b'0'));
        assert_eq!(vk_for_keycode(57), Some(0x20));
        assert_eq!(vk_for_keycode(59), Some(0x70));
        assert_eq!(vk_for_keycode(88), Some(0x7B));
        assert_eq!(vk_for_keycode(103), Some(0x26));
        assert_eq!(vk_for_keycode(9999), None);
        // Every mapped VK is a distinct key except the documented enter pair.
        let mut seen = std::collections::HashMap::new();
        for code in 0..=255u16 {
            if let Some(vk) = vk_for_keycode(code) {
                assert!(vk < 0xFF);
                if let Some(prev) = seen.insert(vk, code) {
                    assert_eq!(vk, 0x0D, "keycodes {prev} and {code} share a VK");
                }
            }
        }
    }

    #[test]
    fn events_press_release_and_track_generic_modifiers() {
        let mut keys = [false; 256];
        let mut b = ev(EV_KEY, 30, 1); // A down
        b.extend(ev(EV_KEY, 42, 1)); // left shift down
        b.extend(ev(0, 0, 0)); // sync: ignored
        assert_eq!(apply_events(&mut keys, &b), 0);
        assert!(keys[b'A' as usize] && keys[0xA0] && keys[0x10]);
        let mut b = ev(EV_KEY, 30, 2); // repeat: ignored
        b.extend(ev(EV_KEY, 42, 0)); // shift up
        b.extend(ev(EV_KEY, 9999, 1)); // unmapped
        apply_events(&mut keys, &b);
        assert!(keys[b'A' as usize] && !keys[0xA0] && !keys[0x10]);
        // Two shifts: the generic key stays down until both are released.
        let mut b = ev(EV_KEY, 42, 1);
        b.extend(ev(EV_KEY, 54, 1));
        b.extend(ev(EV_KEY, 42, 0));
        apply_events(&mut keys, &b);
        assert!(keys[0x10]);
        apply_events(&mut keys, &ev(EV_KEY, 54, 0));
        assert!(!keys[0x10]);
    }

    #[test]
    fn partial_records_are_reported_not_applied() {
        let mut keys = [false; 256];
        let full = ev(EV_KEY, 30, 1);
        let mut b = full.clone();
        b.extend_from_slice(&full[..10]);
        assert_eq!(apply_events(&mut keys, &b), 10);
        assert!(keys[b'A' as usize]);
        let mut keys = [false; 256];
        assert_eq!(
            apply_events(&mut keys, &full[..INPUT_EVENT_BYTES - 1]),
            INPUT_EVENT_BYTES - 1
        );
        assert!(!keys.iter().any(|&k| k));
    }

    #[test]
    fn missing_device_directories_yield_no_keyboards() {
        let mut kb = EvdevKeyboards::new();
        let mut keys = [true; 256];
        kb.poll(&mut keys, 0);
        if kb.device_count() == 0 {
            // Nothing opened: state is untouched (the caller keeps its fallback).
            assert!(keys.iter().all(|&k| k));
        }
    }
}
