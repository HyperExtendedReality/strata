//! Offline network filtering for imports resolved through Strata.
//!
//! Filters selected imports from `winhttp.dll`, `wininet.dll`, and `ws2_32.dll`
//! while preserving loopback connections (`127.0.0.0/8`, `::1`) and local name resolution
//! (`""`, `"localhost"`, `"127.*"`, and `"::1"`). This does not hook
//! host system DLLs process-wide or filter network APIs outside this resolver.

use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicU32, Ordering};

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
    crate::config::runtime().offline_network
        || crate::envx::var("STRATA_NETWORK")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "offline"))
        || crate::envx::var("XCL_NETWORK").is_ok_and(|v| v.trim() == "0")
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

// Only permit binding loopback interfaces. A wildcard bind would expose the
// process to remote peers even if outgoing connections were filtered.
unsafe extern "system" fn netoff_bind(s: usize, name: *const u8, len: i32) -> i32 {
    if unsafe { is_loopback_sockaddr(name, len) } {
        let addr = crate::loader::host_export("ws2_32.dll", "bind");
        if addr != 0 {
            let f: unsafe extern "system" fn(usize, *const u8, i32) -> i32 =
                unsafe { std::mem::transmute(addr) };
            return unsafe { f(s, name, len) };
        }
    }
    note_blocked();
    unsafe { set_wsa_error(WSAENETUNREACH) };
    -1
}

unsafe fn peer_is_loopback(s: usize) -> bool {
    let addr = crate::loader::host_export("ws2_32.dll", "getpeername");
    if addr == 0 {
        return false;
    }
    let f: unsafe extern "system" fn(usize, *mut u8, *mut i32) -> i32 =
        unsafe { std::mem::transmute(addr) };
    let mut peer = [0u8; 128];
    let mut len = peer.len() as i32;
    unsafe { f(s, peer.as_mut_ptr(), &mut len) == 0 && is_loopback_sockaddr(peer.as_ptr(), len) }
}

unsafe extern "system" fn netoff_send(s: usize, buf: *const u8, len: i32, flags: i32) -> i32 {
    if unsafe { peer_is_loopback(s) } {
        let addr = crate::loader::host_export("ws2_32.dll", "send");
        if addr != 0 {
            let f: unsafe extern "system" fn(usize, *const u8, i32, i32) -> i32 =
                unsafe { std::mem::transmute(addr) };
            return unsafe { f(s, buf, len, flags) };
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
    if (to.is_null() && unsafe { peer_is_loopback(s) })
        || (!to.is_null() && unsafe { is_loopback_sockaddr(to, tolen) })
    {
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

/// Translate the standard Winsock 1 ordinal imports before offline dispatch.
/// Unknown ordinals remain unresolved rather than escaping the offline policy.
pub fn winsock_ordinal_name(symbol: &str) -> Option<&'static str> {
    Some(
        match symbol.strip_prefix("ordinal#")?.parse::<u16>().ok()? {
            1 => "accept",
            2 => "bind",
            3 => "closesocket",
            4 => "connect",
            6 => "getsockname",
            7 => "getsockopt",
            9 => "htons",
            10 => "inet_ntoa",
            11 => "inet_addr",
            13 => "ioctlsocket",
            16 => "recv",
            17 => "recvfrom",
            18 => "select",
            19 => "send",
            20 => "sendto",
            21 => "setsockopt",
            22 => "shutdown",
            23 => "socket",
            52 => "gethostbyname",
            57 => "gethostname",
            111 => "WSAGetLastError",
            115 => "WSAStartup",
            151 => "__WSAFDIsSet",
            _ => return None,
        },
    )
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
        ("ws2_32.dll", "bind") => Some(netoff_bind as *const () as usize),
        ("ws2_32.dll", "send") => Some(netoff_send as *const () as usize),
        ("ws2_32.dll", "connect") => Some(netoff_connect as *const () as usize),
        ("ws2_32.dll", "sendto") => Some(netoff_sendto as *const () as usize),
        ("ws2_32.dll", "WSAConnect") => Some(netoff_wsa_connect as *const () as usize),
        ("ws2_32.dll", "WSASendTo") => Some(netoff_wsa_send_to as *const () as usize),
        ("ws2_32.dll", "gethostbyname") => Some(netoff_gethostbyname as *const () as usize),
        ("ws2_32.dll", "getaddrinfo") => Some(netoff_getaddrinfo as *const () as usize),
        ("ws2_32.dll", "GetAddrInfoW") => Some(netoff_getaddrinfo_w as *const () as usize),
        ("ws2_32.dll", "GetAddrInfoExW") => Some(netoff_getaddrinfo_ex as *const () as usize),
        // These operations do not choose a remote destination. Real host
        // sockets and the host WSA error state must be used consistently with
        // the guarded connect/bind/send functions above.
        (
            "ws2_32.dll",
            "accept" | "closesocket" | "getsockname" | "getsockopt" | "htons" | "inet_ntoa"
            | "inet_addr" | "ioctlsocket" | "recv" | "recvfrom" | "select" | "setsockopt"
            | "shutdown" | "socket" | "gethostname" | "WSAStartup" | "WSACleanup"
            | "WSAGetLastError" | "WSASetLastError" | "__WSAFDIsSet" | "freeaddrinfo"
            | "FreeAddrInfoW" | "FreeAddrInfoEx" | "FreeAddrInfoExW" | "htonl"
            | "ntohl" | "ntohs",
        ) => {
            let addr = crate::loader::host_export("ws2_32.dll", func_name);
            (addr != 0).then_some(addr)
        }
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
        ("ws2_32.dll", "bind"),
        ("ws2_32.dll", "send"),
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

/// Process-wide hooks are not installed; import filtering is handled by `resolve`.
/// Returns the number of installed hooks (currently zero).
pub fn install_system_hooks() -> usize {
    0
}

#[cfg(test)]
mod tests {

    #[test]
    fn reported_winhttp_calls_have_offline_handlers() {
        for name in [
            "WinHttpAddRequestHeaders",
            "WinHttpCrackUrl",
            "WinHttpQueryDataAvailable",
            "WinHttpReadData",
            "WinHttpSetOption",
            "WinHttpSetStatusCallback",
            "WinHttpSetTimeouts",
            "WinHttpWriteData",
        ] {
            assert!(
                crate::os_thunks::resolve_os_hle("winhttp.dll", name).is_some(),
                "{name}"
            );
        }
    }

    #[test]
    fn winsock_ordinals_are_translated_without_guessing_unknowns() {
        assert_eq!(
            super::winsock_ordinal_name("ordinal#115"),
            Some("WSAStartup")
        );
        assert_eq!(super::winsock_ordinal_name("ordinal#4"), Some("connect"));
        assert_eq!(super::winsock_ordinal_name("ordinal#20"), Some("sendto"));
        assert_eq!(super::winsock_ordinal_name("ordinal#65535"), None);
        assert_eq!(super::winsock_ordinal_name("connect"), None);
    }
    use super::*;

    #[cfg(windows)]
    #[test]
    fn reported_ordinals_resolve_through_guarded_offline_dispatch() {
        OFFLINE_HERE.with(|v| v.set(Some(true)));
        for ordinal in [
            111, 115, 151, 1, 2, 3, 4, 52, 57, 6, 7, 9, 11, 10, 13, 16, 17, 18, 19, 20, 21, 22, 23,
        ] {
            let symbol = format!("ordinal#{ordinal}");
            let name = winsock_ordinal_name(&symbol).unwrap();
            let expected = resolve("ws2_32.dll", name).expect(&symbol);
            assert_eq!(
                crate::thunks::resolve_hle("WS2_32.dll", &symbol),
                Some(expected),
                "{symbol}"
            );
        }
        assert_eq!(
            crate::runtime::classify_dll("WS2_32.dll"),
            crate::runtime::DllClass::StrataHle
        );
        assert_eq!(
            crate::thunks::resolve_hle("ws2_32.dll", "ordinal#65535"),
            None
        );
        OFFLINE_HERE.with(|v| v.set(None));
    }

    #[cfg(windows)]
    #[test]
    fn offline_sockets_use_host_errors_and_block_remote_destinations() {
        OFFLINE_HERE.with(|v| v.set(Some(true)));
        unsafe {
            let startup: unsafe extern "system" fn(u16, *mut u8) -> i32 =
                std::mem::transmute(resolve("ws2_32.dll", "WSAStartup").unwrap());
            let socket: unsafe extern "system" fn(i32, i32, i32) -> usize =
                std::mem::transmute(resolve("ws2_32.dll", "socket").unwrap());
            let close: unsafe extern "system" fn(usize) -> i32 =
                std::mem::transmute(resolve("ws2_32.dll", "closesocket").unwrap());
            let get_error: unsafe extern "system" fn() -> i32 =
                std::mem::transmute(resolve("ws2_32.dll", "WSAGetLastError").unwrap());
            let cleanup: unsafe extern "system" fn() -> i32 =
                std::mem::transmute(resolve("ws2_32.dll", "WSACleanup").unwrap());
            let mut data = [0u64; 64];
            assert_eq!(startup(0x0202, data.as_mut_ptr().cast()), 0);
            let s = socket(2, 1, 6);
            assert_ne!(s, usize::MAX);
            let mut remote = [0u8; 16];
            remote[..2].copy_from_slice(&2u16.to_le_bytes());
            remote[4..8].copy_from_slice(&[8, 8, 8, 8]);
            assert_eq!(netoff_connect(s, remote.as_ptr(), 16), -1);
            assert_eq!(get_error(), WSAENETUNREACH);
            assert_eq!(netoff_bind(s, remote.as_ptr(), 16), -1);
            assert_eq!(get_error(), WSAENETUNREACH);
            assert_eq!(close(s), 0);
            assert_eq!(cleanup(), 0);
        }
        OFFLINE_HERE.with(|v| v.set(None));
    }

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
            assert!(
                resolve(dll, sym).is_some(),
                "missing netoff resolve for {dll}!{sym}"
            );
        }
        assert_eq!(install_system_hooks(), 0);
    }
}
