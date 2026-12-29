//! Linux gamepad HID output reports (DualSense USB/BT adaptive triggers & LEDs,
//! 8BitDo rumble) and SDL `gamecontrollerdb.txt` mapping parser.

use std::collections::HashMap;

/// DualSense adaptive trigger effect modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DualSenseTriggerEffect {
    Off = 0x05,
    Feedback = 0x21,
    Weapon = 0x25,
    Vibration = 0x26,
    Slope = 0x22,
}

/// Standard IEEE 802.3 CRC-32 used by DualSense Bluetooth output reports.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Encodes a 63-byte DualSense USB HID output report (report ID `0x02`).
pub fn encode_dualsense_usb(
    left_rumble: u8,
    right_rumble: u8,
    left_trigger: DualSenseTriggerEffect,
    right_trigger: DualSenseTriggerEffect,
    led_rgb: [u8; 3],
) -> [u8; 63] {
    let mut r = [0u8; 63];
    r[0] = 0x02;
    r[1] = 0xff; // valid_flag0: rumble + triggers
    r[2] = 0x04; // valid_flag1: lightbar
    r[3] = right_rumble;
    r[4] = left_rumble;
    r[11] = right_trigger as u8;
    r[22] = left_trigger as u8;
    r[45] = led_rgb[0];
    r[46] = led_rgb[1];
    r[47] = led_rgb[2];
    r
}

/// Encodes a 78-byte DualSense Bluetooth HID output report (report ID `0x31`)
/// with trailing IEEE CRC-32 over `[0xA2, report[0..74]]`.
pub fn encode_dualsense_bt(
    left_rumble: u8,
    right_rumble: u8,
    left_trigger: DualSenseTriggerEffect,
    right_trigger: DualSenseTriggerEffect,
    led_rgb: [u8; 3],
) -> [u8; 78] {
    let usb = encode_dualsense_usb(
        left_rumble,
        right_rumble,
        left_trigger,
        right_trigger,
        led_rgb,
    );
    let mut bt = [0u8; 78];
    bt[0] = 0x31;
    bt[1] = 0x02;
    bt[2..64].copy_from_slice(&usb[1..63]);
    let mut crc_input = [0u8; 75];
    crc_input[0] = 0xA2;
    crc_input[1..75].copy_from_slice(&bt[0..74]);
    let crc = crc32_ieee(&crc_input);
    bt[74..78].copy_from_slice(&crc.to_le_bytes());
    bt
}

/// Encodes an 8-byte 8BitDo Ultimate 2 HID output report (`0x05`) for rumble.
pub fn encode_8bitdo_rumble(left_motor: u8, right_motor: u8) -> [u8; 8] {
    [0x05, 0x00, left_motor, right_motor, 0x00, 0x00, 0x00, 0x00]
}

/// Parsed SDL `gamecontrollerdb.txt` controller mapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdlControllerMapping {
    pub guid: String,
    pub name: String,
    pub bindings: HashMap<String, String>,
}

/// Parses a single SDL `gamecontrollerdb.txt` line (`<32-hex-guid>,<name>,<k:v,...>`).
pub fn parse_sdl_mapping(line: &str) -> Option<SdlControllerMapping> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let mut parts = trimmed.split(',');
    let guid = parts.next()?.trim();
    if guid.len() != 32 || !guid.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let name = parts.next()?.trim().to_string();
    let mut bindings = HashMap::new();
    for pair in parts {
        if let Some((k, v)) = pair.split_once(':') {
            let k = k.trim();
            let v = v.trim();
            if !k.is_empty() && !v.is_empty() {
                bindings.insert(k.to_string(), v.to_string());
            }
        }
    }
    Some(SdlControllerMapping {
        guid: guid.to_ascii_lowercase(),
        name,
        bindings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hid_reports_and_sdl_mapping_parse_correctly() {
        let usb = encode_dualsense_usb(
            0x80,
            0x40,
            DualSenseTriggerEffect::Weapon,
            DualSenseTriggerEffect::Feedback,
            [10, 20, 30],
        );
        assert_eq!(usb[0], 0x02);
        assert_eq!(usb[3], 0x40);
        assert_eq!(usb[4], 0x80);
        assert_eq!(usb[45..48], [10, 20, 30]);

        let bt = encode_dualsense_bt(
            0x80,
            0x40,
            DualSenseTriggerEffect::Weapon,
            DualSenseTriggerEffect::Feedback,
            [10, 20, 30],
        );
        assert_eq!(bt[0], 0x31);
        assert_ne!(&bt[74..78], &[0, 0, 0, 0]);

        let eight = encode_8bitdo_rumble(0x55, 0xAA);
        assert_eq!(eight[0], 0x05);
        assert_eq!((eight[2], eight[3]), (0x55, 0xAA));

        let line = "030000004c050000e60c000011810000,PS5 Controller,a:b0,b:b1,leftx:a0,dpup:h0.1,platform:Linux,";
        let map = parse_sdl_mapping(line).expect("valid SDL line");
        assert_eq!(map.name, "PS5 Controller");
        assert_eq!(map.bindings.get("a").map(String::as_str), Some("b0"));
        assert_eq!(map.bindings.get("dpup").map(String::as_str), Some("h0.1"));
    }
}
