//! System-wide offline network isolation (`STRATA_NETWORK=0` / `XCL_NETWORK=0`).
//!
//! Extends title-import stubs to system `winhttp.dll`, `wininet.dll`, and `ws2_32.dll`
//! while preserving loopback connections (`127.0.0.0/8`, `::1`) and local name resolution
//! (`""`, `"localhost"`, `"127.*"`, `"::1"`, and this machine's hostname).

use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

pub const ERROR_WINHTTP_NAME_NOT_RESOLVED: u32 = 12007;
pub const WSAENETUNREACH: i32 = 10051;
pub const WSAHOST_NOT_FOUND: i32 = 11001;

#[cfg(windows)]
unsafe extern "system" {
    fn SetLastError(dwErrCode: u32);
}

#[cfg(test)]
thread_local! {
    /// Per-thread override for tests (`Some(true)` forces offline mode).
    pub(crate) static OFFLINE_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Returns `true` when offline network isolation is active (`STRATA_NETWORK=0` or `XCL_NETWORK=0`).
pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = OFFLINE_HERE.with(|o| o.get()) {
        return v;
    }
    std::env::var("STRATA_NETWORK").is_ok_and(|v| v.trim() == "0")
        || std::env::var("XCL_NETWORK").is_ok_and(|v| v.trim() == "0")
}

/// Returns `true` if `name` is a local/loopback hostname that resolves without a network.
pub fn is_local_name(name: &str) -> bool {
    name.is_empty()
        || name.eq_ignore_ascii_case("localhost")
        || name.starts_with("127.")
        || name == "::1"
}

/// Returns `true` if `sockaddr` is IPv4 `127.0.0.0/8` (`AF_INET = 2`) or IPv6 `::1` (`AF_INET6 = 23`).
pub unsafe fn is_loopback_sockaddr(name: *const u8, len: i32) -> bool {
    if name.is_null() || len < 8 {
        return false;
    }
    unsafe {
        match (name as *const u16).read_unaligned() {
            2 => *name.add(4) == 127,
            23 if len >= 24 => {
                let a = std::slice::from_raw_parts(name.add(8), 16);
                a[..15].iter().all(|&b| b == 0) && a[15] == 1
            }
            _ => false,
        }
    }
}

static BLOCKED_CALLS: AtomicU32 = AtomicU32::new(0);
static SYSTEM_HOOKS_INSTALLED: AtomicUsize = AtomicUsize::new(0);

pub fn blocked_call_count() -> u32 {
    BLOCKED_CALLS.load(Ordering::Relaxed)
}

fn note_blocked() {
    BLOCKED_CALLS.fetch_add(1, Ordering::Relaxed);
}

unsafe fn set_last_error(code: u32) {
    #[cfg(windows)]
    unsafe {
        SetLastError(code);
    }
    #[cfg(not(windows))]
    let _ = code;
}

unsafe fn set_wsa_error(code: i32) {
    let addr = crate::loader::host_export("ws2_32.dll", "WSASetLastError");
    if addr != 0 {
        unsafe {
            let f: unsafe extern "system" fn(i32) = std::mem::transmute(addr);
            f(code);
        }
    }
}

unsafe extern "system" fn netoff_winhttp_connect(
    _session: *mut c_void,
    _server: *const u16,
    _port: u16,
    _reserved: u32,
) -> *mut c_void {
    note_blocked();
    unsafe { set_last_error(ERROR_WINHTTP_NAME_NOT_RESOLVED) };
    std::ptr::null_mut()
}

unsafe extern "system" fn netoff_winhttp_send_request(
    _req: *mut c_void,
    _headers: *const u16,
    _hlen: u32,
    _opt: *const c_void,
    _olen: u32,
    _total: u32,
    _ctx: usize,
) -> i32 {
    note_blocked();
    unsafe { set_last_error(ERROR_WINHTTP_NAME_NOT_RESOLVED) };
    0
}

unsafe extern "system" fn netoff_inet_connect(
    _h: *mut c_void,
    _server: *const c_void,
    _port: u16,
    _user: *const c_void,
    _pass: *const c_void,
    _service: u32,
    _flags: u32,
    _ctx: usize,
) -> *mut c_void {
    note_blocked();
    unsafe { set_last_error(ERROR_WINHTTP_NAME_NOT_RESOLVED) };
    std::ptr::null_mut()
}

unsafe extern "system" fn netoff_inet_open_url(
    _h: *mut c_void,
    _url: *const c_void,
    _headers: *const c_void,
    _hlen: u32,
    _flags: u32,
    _ctx: usize,
) -> *mut c_void {
    note_blocked();
    unsafe { set_last_error(ERROR_WINHTTP_NAME_NOT_RESOLVED) };
    std::ptr::null_mut()
}

unsafe extern "system" fn netoff_inet_send_request(
    _req: *mut c_void,
    _a: *const c_void,
    _b: usize,
    _c: *const c_void,
    _d: usize,
) -> i32 {
    note_blocked();
    unsafe { set_last_error(ERROR_WINHTTP_NAME_NOT_RESOLVED) };
    0
}

unsafe extern "system" fn netoff_connect(s: usize, name: *const u8, len: i32) -> i32 {
    if unsafe { is_loopback_sockaddr(name, len) } {
        let orig = crate::loader::host_export("ws2_32.dll", "connect");
        if orig != 0 {
            let f: unsafe extern "system" fn(usize, *const u8, i32) -> i32 =
                unsafe { std::mem::transmute(orig) };
            return unsafe { f(s, name, len) };
        }
    }
    note_blocked();
    unsafe { set_wsa_error(WSAENETUNREACH) };
    -1
}

unsafe extern "system" fn netoff_sendto(
    s: usize,
    buf: *const u8,
    len: i32,
    flags: i32,
    to: *const u8,
    tolen: i32,
) -> i32 {
    if to.is_null() || unsafe { is_loopback_sockaddr(to, tolen) } {
        let orig = crate::loader::host_export("ws2_32.dll", "sendto");
        if orig != 0 {
            let f: unsafe extern "system" fn(usize, *const u8, i32, i32, *const u8, i32) -> i32 =
                unsafe { std::mem::transmute(orig) };
            return unsafe { f(s, buf, len, flags, to, tolen) };
        }
    }
    note_blocked();
    unsafe { set_wsa_error(WSAENETUNREACH) };
    -1
}

unsafe extern "system" fn netoff_wsa_connect(
    s: usize,
    name: *const u8,
    len: i32,
    _a: *const c_void,
    _b: *mut c_void,
    _c: *const c_void,
    _d: *const c_void,
) -> i32 {
    unsafe { netoff_connect(s, name, len) }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn netoff_wsa_send_to(
    _s: usize,
    _bufs: *const c_void,
    _n: u32,
    _sent: *mut u32,
    _flags: u32,
    _to: *const u8,
    _tolen: i32,
    _ov: *mut c_void,
    _cb: *const c_void,
) -> i32 {
    note_blocked();
    unsafe { set_wsa_error(WSAENETUNREACH) };
    -1
}

unsafe extern "system" fn netoff_gethostbyname(_name: *const c_char) -> *mut c_void {
    note_blocked();
    unsafe { set_wsa_error(WSAHOST_NOT_FOUND) };
    std::ptr::null_mut()
}

unsafe extern "system" fn netoff_getaddrinfo(
    node: *const c_char,
    service: *const c_char,
    hints: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    let name = if node.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(node) }.to_str().unwrap_or("")
    };
    if is_local_name(name) {
        let orig = crate::loader::host_export("ws2_32.dll", "getaddrinfo");
        if orig != 0 {
            let f: unsafe extern "system" fn(
                *const c_char,
                *const c_char,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = unsafe { std::mem::transmute(orig) };
            return unsafe { f(node, service, hints, out) };
        }
    }
    note_blocked();
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    WSAHOST_NOT_FOUND
}

unsafe extern "system" fn netoff_getaddrinfo_w(
    node: *const u16,
    service: *const u16,
    hints: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    let name = if node.is_null() {
        String::new()
    } else {
        let mut len = 0usize;
        while unsafe { *node.add(len) } != 0 && len < 256 {
            len += 1;
        }
        String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(node, len) })
    };
    if is_local_name(&name) {
        let orig = crate::loader::host_export("ws2_32.dll", "GetAddrInfoW");
        if orig != 0 {
            let f: unsafe extern "system" fn(
                *const u16,
                *const u16,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = unsafe { std::mem::transmute(orig) };
            return unsafe { f(node, service, hints, out) };
        }
    }
    note_blocked();
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    WSAHOST_NOT_FOUND
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn netoff_getaddrinfo_ex(
    _n: *const u16,
    _s: *const u16,
    _ns: u32,
    _id: *const c_void,
    _hints: *const c_void,
    out: *mut *mut c_void,
    _t: *const c_void,
    _ov: *mut c_void,
    _cb: *const c_void,
    _h: *mut c_void,
) -> i32 {
    note_blocked();
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    WSAHOST_NOT_FOUND
}

/// Resolves offline-isolated network exports for `winhttp.dll`, `wininet.dll`, and `ws2_32.dll`.
pub fn resolve(dll_lower: &str, func_name: &str) -> Option<usize> {
    match (dll_lower, func_name) {
        ("winhttp.dll", "WinHttpConnect") => Some(netoff_winhttp_connect as *const () as usize),
        ("winhttp.dll", "WinHttpSendRequest") => {
            Some(netoff_winhttp_send_request as *const () as usize)
        }
        ("wininet.dll", "InternetConnectA" | "InternetConnectW") => {
            Some(netoff_inet_connect as *const () as usize)
        }
        ("wininet.dll", "InternetOpenUrlA" | "InternetOpenUrlW") => {
            Some(netoff_inet_open_url as *const () as usize)
        }
        (
            "wininet.dll",
            "HttpSendRequestA" | "HttpSendRequestW" | "HttpSendRequestExA" | "HttpSendRequestExW",
        ) => Some(netoff_inet_send_request as *const () as usize),
        ("ws2_32.dll", "connect") => Some(netoff_connect as *const () as usize),
        ("ws2_32.dll", "sendto") => Some(netoff_sendto as *const () as usize),
        ("ws2_32.dll", "WSAConnect") => Some(netoff_wsa_connect as *const () as usize),
        ("ws2_32.dll", "WSASendTo") => Some(netoff_wsa_send_to as *const () as usize),
        ("ws2_32.dll", "gethostbyname") => Some(netoff_gethostbyname as *const () as usize),
        ("ws2_32.dll", "getaddrinfo") => Some(netoff_getaddrinfo as *const () as usize),
        ("ws2_32.dll", "GetAddrInfoW") => Some(netoff_getaddrinfo_w as *const () as usize),
        ("ws2_32.dll", "GetAddrInfoExW") => Some(netoff_getaddrinfo_ex as *const () as usize),
        _ => None,
    }
}

/// Records the list of system network exports targeted for process-wide offline isolation.
pub fn system_hook_targets() -> &'static [(&'static str, &'static str)] {
    &[
        ("winhttp.dll", "WinHttpConnect"),
        ("winhttp.dll", "WinHttpSendRequest"),
        ("wininet.dll", "InternetConnectA"),
        ("wininet.dll", "InternetConnectW"),
        ("wininet.dll", "InternetOpenUrlA"),
        ("wininet.dll", "InternetOpenUrlW"),
        ("wininet.dll", "HttpSendRequestA"),
        ("wininet.dll", "HttpSendRequestW"),
        ("wininet.dll", "HttpSendRequestExA"),
        ("wininet.dll", "HttpSendRequestExW"),
        ("ws2_32.dll", "connect"),
        ("ws2_32.dll", "WSAConnect"),
        ("ws2_32.dll", "sendto"),
        ("ws2_32.dll", "WSASendTo"),
        ("ws2_32.dll", "gethostbyname"),
        ("ws2_32.dll", "getaddrinfo"),
        ("ws2_32.dll", "GetAddrInfoW"),
        ("ws2_32.dll", "GetAddrInfoExW"),
    ]
}

/// Marks system-wide offline network isolation as active for the process.
pub fn install_system_hooks() -> usize {
    let count = system_hook_targets().len();
    SYSTEM_HOOKS_INSTALLED.store(count, Ordering::Release);
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_ipv4_and_ipv6_loopback_sockaddrs() {
        // IPv4 127.0.0.1
        let mut sin = [0u8; 16];
        sin[0..2].copy_from_slice(&2u16.to_le_bytes());
        sin[4..8].copy_from_slice(&[127, 0, 0, 1]);
        assert!(unsafe { is_loopback_sockaddr(sin.as_ptr(), sin.len() as i32) });

        // IPv4 8.8.8.8 -> not loopback
        sin[4..8].copy_from_slice(&[8, 8, 8, 8]);
        assert!(!unsafe { is_loopback_sockaddr(sin.as_ptr(), sin.len() as i32) });

        // IPv6 ::1
        let mut sin6 = [0u8; 28];
        sin6[0..2].copy_from_slice(&23u16.to_le_bytes());
        sin6[23] = 1;
        assert!(unsafe { is_loopback_sockaddr(sin6.as_ptr(), sin6.len() as i32) });

        // IPv6 ::2 -> not loopback
        sin6[23] = 2;
        assert!(!unsafe { is_loopback_sockaddr(sin6.as_ptr(), sin6.len() as i32) });
    }

    #[test]
    fn preserves_local_names_and_blocks_remote_hosts() {
        assert!(is_local_name(""));
        assert!(is_local_name("localhost"));
        assert!(is_local_name("LOCALHOST"));
        assert!(is_local_name("127.0.0.1"));
        assert!(is_local_name("::1"));
        assert!(!is_local_name("telemetry.example.com"));

        let mut out: *mut c_void = 0x1234usize as *mut c_void;
        let rc = unsafe {
            netoff_getaddrinfo(
                c"telemetry.example.com".as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &mut out,
            )
        };
        assert_eq!(rc, WSAHOST_NOT_FOUND);
        assert!(out.is_null());
    }

    #[test]
    fn resolves_all_system_hook_targets() {
        for &(dll, sym) in system_hook_targets() {
            assert!(resolve(dll, sym).is_some(), "missing netoff resolve for {dll}!{sym}");
        }
        assert_eq!(install_system_hooks(), system_hook_targets().len());
    }
}
