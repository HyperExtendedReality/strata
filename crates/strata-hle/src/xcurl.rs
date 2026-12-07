//! GDK/System polish: offline `XCurl.dll` shim, Speech/Accessibility vtable
//! gap fills, `HKLM\...\OEM\ConsoleMode = 0x64` registry redirection,
//! `TITLE_SLEEP_HOLD`, `CLZERO` loop-fusion helper, and optional
//! `FILE_FLAG_NO_BUFFERING` stripping for exFAT/secondary drives.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// `CURLE_OK` (0) and `CURLE_COULDNT_CONNECT` (7) for offline `XCurl.dll` HLE.
pub const CURLE_OK: i32 = 0;
pub const CURLE_COULDNT_CONNECT: i32 = 7;

/// Offline `XCurl` easy-handle state.
#[derive(Debug, Clone)]
pub struct XCurlEasyHandle {
    pub id: u64,
    pub url: String,
    pub response_code: i64,
    pub offline: bool,
}

/// Offline `XCurl.dll` manager (prevents hangs/crashes when titles probe
/// telemetry or online platform endpoints offline).
#[derive(Debug, Default)]
pub struct XCurlOfflineManager {
    next_id: AtomicU64,
    handles: HashMap<u64, XCurlEasyHandle>,
}

impl XCurlOfflineManager {
    pub fn easy_init(&mut self) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        self.handles.insert(
            id,
            XCurlEasyHandle {
                id,
                url: String::new(),
                response_code: 0,
                offline: true,
            },
        );
        id
    }

    pub fn easy_setopt_url(&mut self, handle: u64, url: impl Into<String>) -> i32 {
        if let Some(h) = self.handles.get_mut(&handle) {
            h.url = url.into();
            CURLE_OK
        } else {
            CURLE_COULDNT_CONNECT
        }
    }

    /// Perform an offline request: immediately returns `CURLE_COULDNT_CONNECT`
    /// without blocking on sockets.
    pub fn easy_perform(&mut self, handle: u64) -> i32 {
        if let Some(h) = self.handles.get_mut(&handle) {
            h.response_code = 0;
            CURLE_COULDNT_CONNECT
        } else {
            CURLE_COULDNT_CONNECT
        }
    }

    pub fn easy_cleanup(&mut self, handle: u64) -> bool {
        self.handles.remove(&handle).is_some()
    }
}

/// Speech/Accessibility HLE vtable state (`XSpeechSynthesizer` / `XClosedCaption`).
#[derive(Debug, Default, Clone)]
pub struct SpeechAccessibilityState {
    pub closed_captions_enabled: bool,
    pub high_contrast_enabled: bool,
    pub tts_volume: f32,
    pub spoken_utterances: Vec<String>,
}

impl SpeechAccessibilityState {
    pub fn speak(&mut self, text: impl Into<String>) -> i32 {
        self.spoken_utterances.push(text.into());
        0 // S_OK
    }
}

/// Console registry redirection for `HKLM\...\OEM\ConsoleMode = 0x64`.
pub const CONSOLE_MODE_REG_VALUE: u32 = 0x64;

/// Redirects known Xbox console registry queries to their expected values.
pub fn redirect_console_registry_dword(subkey: &str, value_name: &str) -> Option<u32> {
    if value_name.eq_ignore_ascii_case("ConsoleMode") && subkey.to_ascii_lowercase().contains("oem")
    {
        return Some(CONSOLE_MODE_REG_VALUE);
    }
    None
}

/// `TITLE_SLEEP_HOLD`: clamps sub-millisecond or zero-ms guest spin-sleeps to a
/// bounded hold duration when configured, reducing busy-wait CPU burn.
pub fn apply_title_sleep_hold(requested_ms: u32, hold_ms: u32) -> u32 {
    if hold_ms > 0 && requested_ms == 0 {
        hold_ms
    } else {
        requested_ms
    }
}

/// `CLZERO` loop-fusion helper: zeroes `count` contiguous 64-byte cache lines
/// starting at `dst` in one fused memset instead of trapping on every `CLZERO`
/// instruction in a tight loop.
pub fn clzero_fused_bytes(dst: &mut [u8], cache_line_count: usize) -> usize {
    let bytes = cache_line_count.saturating_mul(64).min(dst.len());
    dst[..bytes].fill(0);
    bytes
}

/// Win32 `FILE_FLAG_NO_BUFFERING` (`0x2000_0000`).
pub const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;

/// Optionally strips `FILE_FLAG_NO_BUFFERING` for exFAT / secondary drives where
/// unaligned sector I/O fails with `ERROR_INVALID_PARAMETER`.
pub fn filter_create_file_flags(flags: u32, strip_no_buffering: bool) -> u32 {
    if strip_no_buffering {
        flags & !FILE_FLAG_NO_BUFFERING
    } else {
        flags
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xcurl_offline_lifecycle_returns_immediately() {
        let mut mgr = XCurlOfflineManager::default();
        let h = mgr.easy_init();
        assert_eq!(
            mgr.easy_setopt_url(h, "https://example.invalid/telemetry"),
            CURLE_OK
        );
        assert_eq!(mgr.easy_perform(h), CURLE_COULDNT_CONNECT);
        assert!(mgr.easy_cleanup(h));
        assert!(!mgr.easy_cleanup(h));
    }

    #[test]
    fn registry_redirection_returns_console_mode_0x64() {
        assert_eq!(
            redirect_console_registry_dword(
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\OEM",
                "ConsoleMode"
            ),
            Some(0x64)
        );
        assert_eq!(
            redirect_console_registry_dword(r"SOFTWARE\Other", "Foo"),
            None
        );
    }

    #[test]
    fn clzero_fusion_and_no_buffering_strip() {
        let mut buf = [0xAAu8; 256];
        let zeroed = clzero_fused_bytes(&mut buf, 3);
        assert_eq!(zeroed, 192);
        assert!(buf[..192].iter().all(|&b| b == 0));
        assert!(buf[192..].iter().all(|&b| b == 0xAA));

        let flags = FILE_FLAG_NO_BUFFERING | 0x4000_0000;
        assert_eq!(filter_create_file_flags(flags, true), 0x4000_0000);
        assert_eq!(filter_create_file_flags(flags, false), flags);
        assert_eq!(apply_title_sleep_hold(0, 1), 1);
        assert_eq!(apply_title_sleep_hold(16, 1), 16);
    }

    #[test]
    fn speech_accessibility_records_utterances() {
        let mut s = SpeechAccessibilityState::default();
        assert_eq!(s.speak("Mission started"), 0);
        assert_eq!(s.spoken_utterances.len(), 1);
    }
}
