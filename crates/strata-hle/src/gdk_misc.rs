//! The rest of the offline GDK runtime: XUser beyond sign-in, XPackage
//! ("fully installed" answers), XGameStreaming ("not streaming"), and the
//! small XSystem / XThread / XError / closed caption / high contrast APIs.
//! Successful calls initialize their output parameters.

use std::collections::BTreeSet;
use std::ffi::{c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::gdk_services::{E_INVALIDARG, S_OK};

pub const E_GAMEUSER_DEFERRAL_NOT_AVAILABLE: i32 = 0x8924_5103_u32 as i32;
pub const E_GAMEUSER_USER_NOT_FOUND: i32 = 0x8924_5104_u32 as i32;
pub const E_GAMEUSER_FAILED_TO_GET_TOKEN: i32 = 0x8924_5111_u32 as i32;

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(0x7700_0001);

fn token(out: *mut u64) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed) };
    S_OK
}

/// Local users: `STRATA_USERS` of them (1..=4, default 1), handle `n`,
/// local id `n`, xuid `0x0009_0000_0000_000n`.
pub fn user_count() -> u64 {
    crate::envx::var("STRATA_USERS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(1)
        .clamp(1, 4)
}

fn user_index(h: *mut c_void) -> Option<u64> {
    let n = h as usize as u64;
    (1..=user_count()).contains(&n).then_some(n)
}

const XUID_BASE: u64 = 0x0009_0000_0000_0000;

unsafe extern "system" fn user_duplicate(h: *mut c_void, out: *mut *mut c_void) -> i32 {
    if user_index(h).is_none() || out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = h };
    S_OK
}

unsafe extern "system" fn user_compare(a: *mut c_void, b: *mut c_void) -> i32 {
    (a as usize).cmp(&(b as usize)) as i32
}

unsafe extern "system" fn user_max(out: *mut u32) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = user_count() as u32 };
    S_OK
}

unsafe extern "system" fn user_local_id(h: *mut c_void, out: *mut u64) -> i32 {
    let (Some(n), false) = (user_index(h), out.is_null()) else {
        return E_INVALIDARG;
    };
    unsafe { *out = n };
    S_OK
}

unsafe extern "system" fn user_find_by_local_id(id: u64, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if !(1..=user_count()).contains(&id) {
        return E_GAMEUSER_USER_NOT_FOUND;
    }
    unsafe { *out = id as usize as *mut c_void };
    S_OK
}

unsafe extern "system" fn user_find_by_id(xuid: u64, out: *mut *mut c_void) -> i32 {
    unsafe { user_find_by_local_id(xuid.wrapping_sub(XUID_BASE), out) }
}

unsafe extern "system" fn user_is_guest(h: *mut c_void, out: *mut bool) -> i32 {
    if user_index(h).is_none() || out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = false };
    S_OK
}

/// A 1×1 grey PNG: the gamer picture of every local user.
const GAMER_PICTURE: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3A, 0x7E, 0x9B,
    0x55, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x68, 0x00, 0x00, 0x00,
    0x82, 0x00, 0x81, 0x4C, 0x17, 0xD7, 0xDF, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE,
    0x42, 0x60, 0x82,
];

fn complete(block: *mut c_void, hr: i32, bytes: Vec<u8>) -> i32 {
    crate::gdk_services::begin(block);
    crate::thunks::complete_async(block, hr, bytes);
    S_OK
}

unsafe extern "system" fn user_picture_async(
    h: *mut c_void,
    _size: u32,
    block: *mut c_void,
) -> i32 {
    if user_index(h).is_none() {
        return E_INVALIDARG;
    }
    complete(block, S_OK, GAMER_PICTURE.to_vec())
}

unsafe extern "system" fn result_size(block: *mut c_void, out: *mut usize) -> i32 {
    let Some((hr, b)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    if hr < 0 {
        return hr;
    }
    if !out.is_null() {
        unsafe { *out = b.len() };
    }
    S_OK
}

unsafe extern "system" fn result_bytes(
    block: *mut c_void,
    size: usize,
    buf: *mut c_void,
    used: *mut usize,
) -> i32 {
    let Some((hr, b)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    if hr < 0 {
        return hr;
    }
    if buf.is_null() || size < b.len() {
        return 0x8007_007A_u32 as i32;
    }
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), buf.cast::<u8>(), b.len()) };
    if !used.is_null() {
        unsafe { *used = b.len() };
    }
    crate::gdk_services::finish(block);
    hr
}

unsafe extern "system" fn status_result(block: *mut c_void) -> i32 {
    let Some((hr, _)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    crate::gdk_services::finish(block);
    hr
}

/// `…Result(block, out handle)`.
unsafe extern "system" fn handle_result(block: *mut c_void, out: *mut *mut c_void) -> i32 {
    let Some((hr, b)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    if hr >= 0 && !out.is_null() {
        let v = b
            .get(..8)
            .map_or(0, |s| usize::from_le_bytes(s.try_into().unwrap()));
        unsafe { *out = v as *mut c_void };
    }
    crate::gdk_services::finish(block);
    hr
}

unsafe extern "system" fn user_age_group(h: *mut c_void, out: *mut u32) -> i32 {
    if user_index(h).is_none() || out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = 3 }; // XUserAgeGroup::Adult
    S_OK
}

unsafe extern "system" fn user_resolve_privilege_async(
    _h: *mut c_void,
    _options: u32,
    _privilege: u32,
    block: *mut c_void,
) -> i32 {
    complete(block, S_OK, Vec::new())
}

/// Tokens need Xbox services: offline they fail as the GDK reports it.
unsafe extern "system" fn user_token_async(
    _h: *mut c_void,
    _options: u32,
    _method: *const c_char,
    _url: *const c_char,
    _header_count: usize,
    _headers: *const c_void,
    _body_size: usize,
    _body: *const c_void,
    block: *mut c_void,
) -> i32 {
    complete(block, E_GAMEUSER_FAILED_TO_GET_TOKEN, Vec::new())
}

unsafe extern "system" fn user_resolve_issue_async(
    _h: *mut c_void,
    _url: *const c_char,
    block: *mut c_void,
) -> i32 {
    complete(block, S_OK, Vec::new())
}

unsafe extern "system" fn user_get_signout_deferral(out: *mut *mut c_void) -> i32 {
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    E_GAMEUSER_DEFERRAL_NOT_AVAILABLE
}

unsafe extern "system" fn nothing(_: *mut c_void) {}

unsafe extern "system" fn returns_false() -> bool {
    false
}

unsafe extern "system" fn returns_true() -> bool {
    true
}

unsafe extern "system" fn user_signout_async(h: *mut c_void, block: *mut c_void) -> i32 {
    if user_index(h).is_none() {
        return E_INVALIDARG;
    }
    complete(block, S_OK, Vec::new())
}

unsafe extern "system" fn user_add_by_id_async(xuid: u64, block: *mut c_void) -> i32 {
    let n = xuid.wrapping_sub(XUID_BASE);
    if (1..=user_count()).contains(&n) {
        complete(block, S_OK, (n as usize).to_le_bytes().to_vec())
    } else {
        complete(block, E_GAMEUSER_USER_NOT_FOUND, Vec::new())
    }
}

/// Every device belongs to the first user.
unsafe extern "system" fn user_find_for_device(
    _device: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = std::ptr::without_provenance_mut::<c_void>(1) };
    S_OK
}

fn offline_registrations() -> &'static std::sync::Mutex<std::collections::HashSet<u64>> {
    static REGISTRATIONS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<u64>>> =
        std::sync::OnceLock::new();
    REGISTRATIONS.get_or_init(Default::default)
}

unsafe extern "system" fn register_with_queue(
    _queue: *mut c_void,
    _ctx: *mut c_void,
    cb: *mut c_void,
    out: *mut u64,
) -> i32 {
    if cb.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let registration = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    offline_registrations().lock().unwrap().insert(registration);
    unsafe { out.write(registration) };
    S_OK
}

unsafe extern "system" fn unregister_token_wait(token: u64, _wait: bool) -> bool {
    // Offline sources never enqueue a notification callback.
    offline_registrations().lock().unwrap().remove(&token)
}

/// The default endpoint: an empty id (the system default device).
unsafe extern "system" fn user_audio_endpoint(
    h: *mut c_void,
    _kind: u32,
    count: usize,
    out: *mut u16,
    used: *mut usize,
) -> i32 {
    if user_index(h).is_none() {
        return E_INVALIDARG;
    }
    if !out.is_null() && count > 0 {
        unsafe { *out = 0 };
    }
    if !used.is_null() {
        unsafe { *used = 1 };
    }
    S_OK
}

unsafe extern "system" fn user_find_controller_async(_h: *mut c_void, block: *mut c_void) -> i32 {
    complete(block, S_OK, vec![0; 32])
}

unsafe extern "system" fn user_find_controller_result(
    block: *mut c_void,
    out: *mut [u8; 32],
) -> i32 {
    let Some((hr, _)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    if hr >= 0 && !out.is_null() {
        unsafe { *out = [0; 32] };
    }
    crate::gdk_services::finish(block);
    hr
}

// ---------------------------------------------------------------------------
// XPackage: the title is one fully installed package without DLC.
// ---------------------------------------------------------------------------

unsafe extern "system" fn pkg_user_locale(size: usize, out: *mut c_char) -> i32 {
    let locale = crate::envx::var("STRATA_LOCALE").unwrap_or_else(|_| "en-US".into());
    if out.is_null() || size < locale.len() + 1 {
        return 0x8007_007A_u32 as i32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(locale.as_ptr(), out.cast::<u8>(), locale.len());
        *out.add(locale.len()) = 0;
    }
    S_OK
}

/// `XPackageInstallationMonitorHandle`: nothing to track.
static MONITOR: u8 = 0;

fn monitor_handle() -> *mut c_void {
    std::ptr::addr_of!(MONITOR).cast_mut().cast()
}

unsafe extern "system" fn pkg_create_monitor(
    _id: *const c_char,
    _count: u32,
    _selectors: *const c_void,
    _interval: u32,
    _queue: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = monitor_handle() };
    S_OK
}

/// `XPackageInstallationProgress`.
#[repr(C)]
struct Progress {
    total: u64,
    installed: u64,
    launch: u64,
    launchable: bool,
    completed: bool,
}

unsafe extern "system" fn pkg_progress(_h: *mut c_void, out: *mut Progress) {
    if !out.is_null() {
        unsafe {
            *out = Progress {
                total: 1,
                installed: 1,
                launch: 1,
                launchable: true,
                completed: true,
            }
        };
    }
}

unsafe extern "system" fn pkg_update_monitor(_h: *mut c_void) -> bool {
    false
}

unsafe extern "system" fn pkg_register_progress(
    _h: *mut c_void,
    _ctx: *mut c_void,
    _cb: *mut c_void,
    out: *mut u64,
) -> i32 {
    token(out)
}

unsafe extern "system" fn pkg_unregister_progress(
    _h: *mut c_void,
    _token: u64,
    _wait: bool,
) -> bool {
    true
}

unsafe extern "system" fn pkg_find_chunk_availability(
    _id: *const c_char,
    _count: u32,
    _selectors: *const c_void,
    out: *mut u32,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = 0 }; // XPackageChunkAvailability::Ready
    S_OK
}

unsafe extern "system" fn pkg_enumerate_none(
    _a: *const c_char,
    _b: u32,
    _ctx: *mut c_void,
    _cb: *mut c_void,
) -> i32 {
    S_OK
}

unsafe extern "system" fn pkg_enumerate_features(
    _id: *const c_char,
    _ctx: *mut c_void,
    _cb: *mut c_void,
) -> i32 {
    S_OK
}

unsafe extern "system" fn pkg_ok3(
    _id: *const c_char,
    _count: u32,
    _selectors: *const c_void,
) -> i32 {
    S_OK
}

unsafe extern "system" fn pkg_install_chunks(
    _id: *const c_char,
    _count: u32,
    _selectors: *const c_void,
    _interval: u32,
    _suppress: bool,
    _queue: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        unsafe { *out = monitor_handle() };
    }
    S_OK
}

unsafe extern "system" fn pkg_install_chunks_async(
    _id: *const c_char,
    _count: u32,
    _selectors: *const c_void,
    _interval: u32,
    _suppress: bool,
    block: *mut c_void,
) -> i32 {
    complete(
        block,
        S_OK,
        (monitor_handle() as usize).to_le_bytes().to_vec(),
    )
}

unsafe extern "system" fn pkg_estimate_download(
    _id: *const c_char,
    _count: u32,
    _selectors: *const c_void,
    size: *mut u64,
    confirm: *mut bool,
) -> i32 {
    unsafe {
        if !size.is_null() {
            *size = 0;
        }
        if !confirm.is_null() {
            *confirm = false;
        }
    }
    S_OK
}

/// `XPackageWriteStats`.
#[repr(C)]
struct WriteStats {
    interval: u64,
    budget: u64,
    elapsed: u64,
    bytes_written: u64,
}

unsafe extern "system" fn pkg_write_stats(out: *mut WriteStats) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe {
        *out = WriteStats {
            interval: 0,
            budget: u64::MAX,
            elapsed: 0,
            bytes_written: 0,
        }
    };
    S_OK
}

unsafe extern "system" fn pkg_uninstall(_id: *const c_char) -> bool {
    false
}

unsafe extern "system" fn unregister_token(token: u64) -> bool {
    unsafe { unregister_token_wait(token, false) }
}

// ---------------------------------------------------------------------------
// XGameStreaming: never streaming.
// ---------------------------------------------------------------------------

unsafe extern "system" fn ok0() -> i32 {
    S_OK
}

const STREAM_NOT_INITIALIZED: i32 = 0x8924_5400u32 as i32;
const STREAM_CLIENT_NOT_CONNECTED: i32 = 0x8924_5401u32 as i32;

struct StreamState {
    initialized: bool,
    connections: BTreeSet<u64>,
}

static STREAM: Mutex<StreamState> = Mutex::new(StreamState {
    initialized: false,
    connections: BTreeSet::new(),
});

unsafe extern "system" fn stream_initialize() -> i32 {
    STREAM.lock().unwrap().initialized = true;
    S_OK
}

unsafe extern "system" fn stream_uninitialize() {
    let mut state = STREAM.lock().unwrap();
    state.initialized = false;
    state.connections.clear();
}

unsafe extern "system" fn stream_client_count() -> u32 {
    0
}

unsafe extern "system" fn stream_connection_state(_client: u64) -> u32 {
    0 // Disconnected
}

unsafe extern "system" fn stream_touch_enabled(_client: u64, enabled: *mut bool) -> i32 {
    stream_client_error(!enabled.is_null())
}

fn stream_client_error(valid: bool) -> i32 {
    if !STREAM.lock().unwrap().initialized {
        STREAM_NOT_INITIALIZED
    } else if !valid {
        E_INVALIDARG
    } else {
        STREAM_CLIENT_NOT_CONNECTED
    }
}

unsafe extern "system" fn stream_get_dimensions(
    _client: u64,
    width: *mut u32,
    height: *mut u32,
) -> i32 {
    stream_client_error(!width.is_null() && !height.is_null())
}

unsafe extern "system" fn stream_get_latency(
    _client: u64,
    input: *mut u32,
    output: *mut u32,
    stddev: *mut u32,
) -> i32 {
    stream_client_error(!input.is_null() && !output.is_null() && !stddev.is_null())
}

unsafe extern "system" fn stream_get_session(
    _client: u64,
    size: usize,
    id: *mut c_char,
    _used: *mut usize,
) -> i32 {
    stream_client_error(size != 0 && !id.is_null())
}

unsafe extern "system" fn stream_get_display(
    _client: u64,
    _pixels: u32,
    _widest: f32,
    _tallest: f32,
    out: *mut c_void,
) -> i32 {
    stream_client_error(!out.is_null())
}

unsafe extern "system" fn stream_get_clients(count: u32, out: *mut u64, used: *mut u32) -> i32 {
    if !STREAM.lock().unwrap().initialized {
        return STREAM_NOT_INITIALIZED;
    }
    if count != 0 && out.is_null() {
        return E_INVALIDARG;
    }
    if !used.is_null() {
        unsafe { *used = 0 };
    }
    S_OK
}

unsafe extern "system" fn stream_register_connection(
    _queue: *mut c_void,
    _ctx: *mut c_void,
    cb: *mut c_void,
    out: *mut u64,
) -> i32 {
    let mut state = STREAM.lock().unwrap();
    if !state.initialized {
        return STREAM_NOT_INITIALIZED;
    }
    if cb.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let handle = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    state.connections.insert(handle);
    unsafe { out.write(handle) };
    S_OK
}

unsafe extern "system" fn stream_register_properties(
    _client: u64,
    _queue: *mut c_void,
    _ctx: *mut c_void,
    cb: *mut c_void,
    out: *mut u64,
) -> i32 {
    stream_client_error(!cb.is_null() && !out.is_null())
}

unsafe extern "system" fn stream_unregister_connection(token: u64, _wait: bool) -> bool {
    STREAM.lock().unwrap().connections.remove(&token)
}

unsafe extern "system" fn stream_unregister_properties(_token: u64, _wait: bool) -> bool {
    false
}

// ---------------------------------------------------------------------------
// Small families
// ---------------------------------------------------------------------------

unsafe extern "system" fn system_handle_track(_cb: *mut c_void, _ctx: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "system" fn system_full_bandwidth(_enable: bool) -> i32 {
    S_OK
}

unsafe extern "system" fn error_report(hr: i32, message: *const c_char) {
    let msg = if message.is_null() {
        String::new()
    } else {
        unsafe { std::ffi::CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned()
    };
    crate::crash::log_line(&format!("XErrorReport {hr:#010x}: {msg}"));
}

unsafe extern "system" fn error_set_callback(_cb: *mut c_void, _ctx: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "system" fn error_set_options(_debugger: u32, _event: u32) {}

/// `XClosedCaptionProperties`.
#[repr(C)]
struct CaptionProperties {
    background: u32,
    font: u32,
    window: u32,
    edge: u32,
    style: u32,
    scale: f32,
    enabled: bool,
}

unsafe extern "system" fn caption_properties(out: *mut CaptionProperties) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let enabled = crate::envx::var_os("STRATA_CLOSED_CAPTIONS").is_some();
    unsafe {
        *out = CaptionProperties {
            background: 0xff00_0000, // opaque black (A, B, G, R from the top)
            font: 0xffff_ffff,
            window: 0,
            edge: 0,
            style: 0,
            scale: 1.0,
            enabled,
        }
    };
    S_OK
}

unsafe extern "system" fn caption_set_enabled(_on: bool) -> i32 {
    S_OK
}

unsafe extern "system" fn high_contrast_mode(out: *mut u32) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = 0 }; // Off
    S_OK
}

unsafe extern "system" fn event_write(
    _user: *mut c_void,
    _scid: *const c_char,
    _session: *const c_char,
    _name: *const c_char,
    _dimensions: *const c_char,
    _measurements: *const c_char,
) -> i32 {
    S_OK // offline: events are dropped
}

unsafe extern "system" fn set_hint(_hint: u32) -> i32 {
    S_OK
}

unsafe extern "system" fn feature_available(_feature: u32) -> bool {
    true
}

/// `XNetworkingConnectivityHint`.
#[repr(C)]
struct ConnectivityHint {
    level: u32,
    cost: u32,
    iana_interface_type: u32,
    network_initialized: bool,
    approaching_data_limit: bool,
    over_data_limit: bool,
    roaming: bool,
}

/// Offline by design: local network access only, unmetered.
unsafe extern "system" fn connectivity_hint(out: *mut ConnectivityHint) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let offline = crate::config::runtime().offline_network;
    unsafe {
        *out = ConnectivityHint {
            level: if offline { 0 } else { 2 }, // None / LocalAccess
            cost: if offline { 0 } else { 1 },  // Unknown / Unrestricted
            iana_interface_type: if offline { 0 } else { 6 }, // Unknown / Ethernet
            network_initialized: true,
            approaching_data_limit: false,
            over_data_limit: false,
            roaming: false,
        }
    };
    S_OK
}

const PREFERRED_UDP_PORT: u16 = 3074;

unsafe extern "system" fn preferred_udp_port(out: *mut u16) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { out.write(PREFERRED_UDP_PORT) };
    S_OK
}

unsafe extern "system" fn preferred_udp_port_async(block: *mut c_void) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    complete(block, S_OK, PREFERRED_UDP_PORT.to_le_bytes().to_vec())
}

unsafe extern "system" fn preferred_udp_port_result(block: *mut c_void, out: *mut u16) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let Some((status, bytes)) = crate::gdk_services::result(block) else {
        return E_INVALIDARG;
    };
    if status < 0 {
        return status;
    }
    let Ok(port) = bytes.as_slice().try_into() else {
        return E_INVALIDARG;
    };
    unsafe { out.write(u16::from_le_bytes(port)) };
    S_OK
}

unsafe extern "system" fn app_capture_take_screenshot(
    _user: *mut c_void,
    _out_result: *mut c_void,
) -> i32 {
    // Presented-image readback and guest capture storage are not yet wired up.
    // Do not claim success or write a guessed result structure.
    0x8000_4001_u32 as i32 // E_NOTIMPL
}

/// Exports by name.
pub fn resolve(func: &str) -> Option<usize> {
    let p = |f: *const ()| Some(f as usize);
    match func {
        "XAppCaptureTakeScreenshot" => p(app_capture_take_screenshot as *const ()),
        "XUserDuplicateHandle" => p(user_duplicate as *const ()),
        "XUserCompare" => p(user_compare as *const ()),
        "XUserGetMaxUsers" => p(user_max as *const ()),
        "XUserGetLocalId" => p(user_local_id as *const ()),
        "XUserFindUserByLocalId" => p(user_find_by_local_id as *const ()),
        "XUserFindUserById" => p(user_find_by_id as *const ()),
        "XUserGetIsGuest" => p(user_is_guest as *const ()),
        "XUserGetGamerPictureAsync" => p(user_picture_async as *const ()),
        "XUserGetGamerPictureResultSize"
        | "XUserGetTokenAndSignatureResultSize"
        | "XUserGetTokenAndSignatureUtf16ResultSize" => p(result_size as *const ()),
        "XUserGetGamerPictureResult"
        | "XUserGetTokenAndSignatureResult"
        | "XUserGetTokenAndSignatureUtf16Result" => p(result_bytes as *const ()),
        "XUserGetAgeGroup" => p(user_age_group as *const ()),
        "XUserResolvePrivilegeWithUiAsync" => p(user_resolve_privilege_async as *const ()),
        "XUserResolvePrivilegeWithUiResult"
        | "XUserResolveIssueWithUiResult"
        | "XUserResolveIssueWithUiUtf16Result"
        | "XUserSignOutResult"
        | "XPackageInstallChunksResultStatus" => p(status_result as *const ()),
        "XUserGetTokenAndSignatureAsync" | "XUserGetTokenAndSignatureUtf16Async" => {
            p(user_token_async as *const ())
        }
        "XAccessibilityIsClosedCaptionEnabled" => p(returns_false as *const ()),
        "XAccessibilitySetClosedCaptionProperties"
        | "XAccessibilityGetClosedCaptionProperties"
        | "XAccessibilitySpeechToTextSetPositionHint"
        | "XAccessibilitySpeechToTextSendString"
        | "XAccessibilitySpeechToTextBeginHypothesisString"
        | "XAccessibilitySpeechToTextUpdateHypothesisString"
        | "XAccessibilitySpeechToTextFinalizeHypothesisString"
        | "XAccessibilitySpeechToTextCancelHypothesisString" => p(nothing as *const ()),
        "XUserResolveIssueWithUiAsync" | "XUserResolveIssueWithUiUtf16Async" => {
            p(user_resolve_issue_async as *const ())
        }
        "XUserGetSignOutDeferral" => p(user_get_signout_deferral as *const ()),
        "XUserCloseSignOutDeferralHandle" => p(nothing as *const ()),
        "XUserIsSignOutPresent" => p(returns_false as *const ()),
        "XUserSignOutAsync" => p(user_signout_async as *const ()),
        "XUserAddByIdWithUiAsync" => p(user_add_by_id_async as *const ()),
        "XUserAddByIdWithUiResult" | "XPackageInstallChunksResult" => p(handle_result as *const ()),
        "XUserFindForDevice" => p(user_find_for_device as *const ()),
        "XUserRegisterForDeviceAssociationChanged"
        | "XUserRegisterForDefaultAudioEndpointUtf16Changed" => p(register_with_queue as *const ()),
        "XUserUnregisterForDeviceAssociationChanged"
        | "XUserUnregisterForDefaultAudioEndpointUtf16Changed" => {
            p(unregister_token_wait as *const ())
        }
        "XUserGetDefaultAudioEndpointUtf16" => p(user_audio_endpoint as *const ()),
        "XUserFindControllerForUserWithUiAsync" => p(user_find_controller_async as *const ()),
        "XUserFindControllerForUserWithUiResult" => p(user_find_controller_result as *const ()),
        "XPackageIsPackagedProcess" => p(returns_true as *const ()),
        "XPackageGetUserLocale" => p(pkg_user_locale as *const ()),
        "XPackageCreateInstallationMonitor" => p(pkg_create_monitor as *const ()),
        "XPackageCloseInstallationMonitorHandle" => p(nothing as *const ()),
        "XPackageGetInstallationProgress" => p(pkg_progress as *const ()),
        "XPackageUpdateInstallationMonitor" => p(pkg_update_monitor as *const ()),
        "XPackageRegisterInstallationProgressChanged" => p(pkg_register_progress as *const ()),
        "XPackageUnregisterInstallationProgressChanged" => p(pkg_unregister_progress as *const ()),
        "XPackageFindChunkAvailability" => p(pkg_find_chunk_availability as *const ()),
        "XPackageEnumerateChunkAvailability" | "XPackageEnumeratePackages" => {
            p(pkg_enumerate_none as *const ())
        }
        "XPackageEnumerateFeatures" => p(pkg_enumerate_features as *const ()),
        "XPackageChangeChunkInstallOrder" | "XPackageUninstallChunks" => p(pkg_ok3 as *const ()),
        "XPackageInstallChunks" => p(pkg_install_chunks as *const ()),
        "XPackageInstallChunksAsync" => p(pkg_install_chunks_async as *const ()),
        "XPackageEstimateDownloadSize" => p(pkg_estimate_download as *const ()),
        "XPackageGetWriteStats" => p(pkg_write_stats as *const ()),
        "XPackageUninstallPackage" => p(pkg_uninstall as *const ()),
        "XPackageRegisterPackageInstalled" => p(register_with_queue as *const ()),
        "XPackageUnregisterPackageInstalled" => p(unregister_token as *const ()),
        "XGameStreamingInitialize" => p(stream_initialize as *const ()),
        "XGameStreamingUninitialize" => p(stream_uninitialize as *const ()),
        "XGameStreamingIsStreaming" => p(returns_false as *const ()),
        "XGameStreamingGetClientCount" => p(stream_client_count as *const ()),
        "XGameStreamingGetConnectionState" => p(stream_connection_state as *const ()),
        "XGameStreamingIsTouchInputEnabled" => p(stream_touch_enabled as *const ()),
        "XGameStreamingGetClients" => p(stream_get_clients as *const ()),
        "XGameStreamingGetStreamPhysicalDimensions" => p(stream_get_dimensions as *const ()),
        "XGameStreamingGetStreamAddedLatency" => p(stream_get_latency as *const ()),
        "XGameStreamingGetSessionId" => p(stream_get_session as *const ()),
        "XGameStreamingGetDisplayDetails" => p(stream_get_display as *const ()),
        "XGameStreamingRegisterClientPropertiesChanged" => {
            p(stream_register_properties as *const ())
        }
        "XGameStreamingRegisterConnectionStateChanged" => {
            p(stream_register_connection as *const ())
        }
        "XGameStreamingUnregisterClientPropertiesChanged" => {
            p(stream_unregister_properties as *const ())
        }
        "XGameStreamingUnregisterConnectionStateChanged" => {
            p(stream_unregister_connection as *const ())
        }
        "XSystemHandleTrack" => p(system_handle_track as *const ()),
        "XSystemAllowFullDownloadBandwidth" => p(system_full_bandwidth as *const ()),
        "XThreadVerifyNotTimeSensitive" => p(ok0 as *const ()),
        "XErrorReport" => p(error_report as *const ()),
        "XErrorSetCallback" => p(error_set_callback as *const ()),
        "XErrorSetOptions" => p(error_set_options as *const ()),
        "XClosedCaptionGetProperties" => p(caption_properties as *const ()),
        "XClosedCaptionSetEnabled" => p(caption_set_enabled as *const ()),
        "XHighContrastGetMode" => p(high_contrast_mode as *const ()),
        "XGameInviteRegisterForPendingEvent"
        | "XGameInviteRegisterForEvent"
        | "XGameActivationRegisterForEvent"
        | "XGameProtocolRegisterForActivation"
        | "XNetworkingRegisterConnectivityHintChanged"
        | "XNetworkingRegisterPreferredLocalUdpMultiplayerPortChanged" => {
            p(register_with_queue as *const ())
        }
        "XGameInviteUnregisterForPendingEvent"
        | "XGameInviteUnregisterForEvent"
        | "XGameActivationUnregisterForEvent"
        | "XGameProtocolUnregisterForActivation"
        | "XNetworkingUnregisterConnectivityHintChanged"
        | "XNetworkingUnregisterPreferredLocalUdpMultiplayerPortChanged" => {
            p(unregister_token_wait as *const ())
        }
        "XGameEventWrite" => p(event_write as *const ()),
        "XGameUiSetNotificationPositionHint" => p(set_hint as *const ()),
        "XGameRuntimeIsFeatureAvailable" => p(feature_available as *const ()),
        "XNetworkingGetConnectivityHint" => p(connectivity_hint as *const ()),
        "XNetworkingQueryPreferredLocalUdpMultiplayerPort" => p(preferred_udp_port as *const ()),
        "XNetworkingQueryPreferredLocalUdpMultiplayerPortAsync" => {
            p(preferred_udp_port_async as *const ())
        }
        "XNetworkingQueryPreferredLocalUdpMultiplayerPortAsyncResult" => {
            p(preferred_udp_port_result as *const ())
        }
        // Speech synthesis (silent 44-byte WAV stub) & speech-to-text (item #52).
        "XSpeechSynthesizerCreate" => p(speech_synth_create as *const ()),
        "XSpeechSynthesizerCloseHandle" => p(speech_synth_close as *const ()),
        "XSpeechSynthesizerSetDefaultVoice" => p(speech_synth_set_default_voice as *const ()),
        "XSpeechSynthesizerSetCustomVoice" => p(speech_synth_set_custom_voice as *const ()),
        "XSpeechSynthesizerEnumerateInstalledVoices" => {
            p(speech_synth_enumerate_voices as *const ())
        }
        "XSpeechSynthesizerCreateStreamFromText" | "XSpeechSynthesizerCreateStreamFromSsml" => {
            p(speech_synth_create_stream as *const ())
        }
        "XSpeechSynthesizerCloseStreamHandle" => p(speech_synth_close_stream as *const ()),
        "XSpeechSynthesizerGetStreamDataSize" => p(speech_synth_get_stream_size as *const ()),
        "XSpeechSynthesizerGetStreamData" => p(speech_synth_get_stream_data as *const ()),
        "XSpeechToTextSetPositionHint" => p(speech_to_text_set_hint as *const ()),
        "XSpeechToTextSendString" => p(speech_to_text_send_string as *const ()),
        "XSpeechToTextBeginHypothesisString" => p(speech_to_text_begin_hypothesis as *const ()),
        "XSpeechToTextUpdateHypothesisString"
        | "XSpeechToTextFinalizeHypothesisString"
        | "XSpeechToTextCancelHypothesisString" => p(speech_to_text_noop_hypothesis as *const ()),
        // Display timeout deferral & HDR mode.
        "XDisplayAcquireTimeoutDeferral" => p(display_acquire_timeout_deferral as *const ()),
        "XDisplayCloseTimeoutDeferralHandle" => p(display_close_timeout_deferral as *const ()),
        "XDisplayTryEnableHdrMode" => p(display_try_enable_hdr as *const ()),
        // Additional XPackage & XLaunch exports.
        "XPackageGetIdentifier" => p(pkg_get_identifier as *const ()),
        "XPackageGetPackageKind" => p(pkg_get_package_kind as *const ()),
        "XPackageUninstallUWPInstance" => p(pkg_uninstall as *const ()),
        "XLaunchUri" => p(launch_uri_offline as *const ()),
        "XLaunchNewGame" | "XLaunchRestartOnCrash" => p(nothing as *const ()),
        // XGameActivation / XGameInvite pending invite acceptance.
        "XGameActivationAcceptPendingInvite" | "XGameInviteAcceptPendingInvite" => {
            p(accept_pending_invite as *const ())
        }
        // Remaining XGameStreaming offline handlers.
        "XGameStreamingGetAssociatedFrame"
        | "XGameStreamingGetClientIPAddress"
        | "XGameStreamingGetLastFrameDisplayed"
        | "XGameStreamingGetServerLocationName"
        | "XGameStreamingGetTouchBundleVersion"
        | "XGameStreamingSendDebugMessageToClient"
        | "XGameStreamingShowTouchControlsWithStateUpdateOnClient"
        | "XGameStreamingUpdateTouchControlsStateOnClient" => p(stream_no_client as *const ()),
        "XGameStreamingGetGamepadPhysicality" => p(stream_gamepad_physicality as *const ()),
        "XGameStreamingGetServerLocationNameSize"
        | "XGameStreamingGetTouchBundleVersionNameSize" => p(returns_zero_usize as *const ()),
        "XGameStreamingHideTouchControls"
        | "XGameStreamingHideTouchControlsOnClient"
        | "XGameStreamingShowTouchControlLayout"
        | "XGameStreamingShowTouchControlLayoutOnClient" => p(nothing as *const ()),
        "XGameStreamingSetResolution"
        | "XGameStreamingShowTouchControlsWithStateUpdate"
        | "XGameStreamingUpdateTouchControlsState" => p(stream_require_init_ok as *const ()),
        // Remaining XGameUi offline handlers.
        "XGameUiSetAchievementsUiResponse"
        | "XGameUiSetErrorDialogUiResponse"
        | "XGameUiSetMessageDialogUiResponse"
        | "XGameUiSetMultiplayerActivityGameInviteUiResponse"
        | "XGameUiSetPlayerPickerUiResponse"
        | "XGameUiSetPlayerProfileCardUiResponse"
        | "XGameUiSetSendGameInviteUiResponse"
        | "XGameUiSetTextEntryUiResponse"
        | "XGameUiSetUiCallbacks"
        | "XGameUiTextEntryUpdatePositionHint"
        | "XGameUiTextEntryUpdateVisibility" => p(ok0 as *const ()),
        "XGameUiShowManageSpaceAsync" | "XGameUiShowStateShareAsync" => {
            p(ui_complete_ok_async as *const ())
        }
        "XGameUiShowManageSpaceResult" | "XGameUiShowStateShareResult" => {
            p(status_result as *const ())
        }
        "XGameUiShowPlayerPickerResultCount" => p(ui_player_picker_count as *const ()),
        "XGameUiShowPlayerPickerResult" => p(ui_player_picker_result as *const ()),
        "XGameUiShowWebAuthenticationWithOptionsAsync" => p(ui_web_auth_async as *const ()),
        "XGameUiShowWebAuthenticationResultSize" => p(result_size as *const ()),
        "XGameUiShowWebAuthenticationResult" => p(result_bytes as *const ()),
        "XGameUiTextEntryOpen" => p(ui_text_entry_open as *const ()),
        "XGameUiTextEntryClose" => p(nothing as *const ()),
        "XGameUiTextEntryGetState" => p(ui_text_entry_get_state as *const ()),
        "XGameUiTextEntryGetExtents" => p(ui_text_entry_get_extents as *const ()),
        // Remaining XNetworking offline handlers.
        "XNetworkingQueryConfigurationSetting" => p(net_query_config as *const ()),
        "XNetworkingSetConfigurationSetting" | "XNetworkingVerifyServerCertificate" => {
            p(ok0 as *const ())
        }
        "XNetworkingQuerySecurityInformationForUrlAsync"
        | "XNetworkingQuerySecurityInformationForUrlUtf16Async" => {
            p(net_security_info_async as *const ())
        }
        "XNetworkingQuerySecurityInformationForUrlAsyncResultSize"
        | "XNetworkingQuerySecurityInformationForUrlUtf16AsyncResultSize" => {
            p(result_size as *const ())
        }
        "XNetworkingQuerySecurityInformationForUrlAsyncResult"
        | "XNetworkingQuerySecurityInformationForUrlUtf16AsyncResult" => {
            p(result_bytes as *const ())
        }
        "XNetworkingQueryStatistics" => p(net_query_statistics as *const ()),
        // Remaining XPersistentLocalStorage / XSystem / XUser handlers.
        "XPersistentLocalStorageMountForPackage" => p(pls_mount_for_package as *const ()),
        "XSystemIsHandleValid" => p(system_is_handle_valid as *const ()),
        "XUserIsStoreUser" => p(user_is_store_user as *const ()),
        "XUserPlatformRemoteConnectCancelPrompt"
        | "XUserPlatformRemoteConnectSetEventHandlers"
        | "XUserPlatformSpopPromptComplete"
        | "XUserPlatformSpopPromptSetEventHandlers" => p(ok0 as *const ()),
        _ => None,
    }
}

/// Minimal valid 44-byte silent RIFF/WAVE PCM header (mono, 16-bit, 22050 Hz, 0 data bytes).
pub const SILENT_WAV_44: [u8; 44] = [
    b'R', b'I', b'F', b'F', // ChunkID
    36, 0, 0, 0, // ChunkSize = 36 + Subchunk2Size (0)
    b'W', b'A', b'V', b'E', // Format
    b'f', b'm', b't', b' ', // Subchunk1ID
    16, 0, 0, 0, // Subchunk1Size (PCM)
    1, 0, // AudioFormat = 1 (PCM)
    1, 0, // NumChannels = 1
    0x22, 0x56, 0, 0, // SampleRate = 22050
    0x44, 0xAC, 0, 0, // ByteRate = 44100
    2, 0, // BlockAlign = 2
    16, 0, // BitsPerSample = 16
    b'd', b'a', b't', b'a', // Subchunk2ID
    0, 0, 0, 0, // Subchunk2Size = 0
];

const SPEECH_SYNTH_HANDLE: usize = 0x5350_4545;
const SPEECH_STREAM_HANDLE: usize = 0x5354_524D;
const DISPLAY_DEFERRAL_HANDLE: usize = 0x4449_5350;

unsafe extern "system" fn speech_synth_create(out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = std::ptr::without_provenance_mut(SPEECH_SYNTH_HANDLE) };
    S_OK
}

unsafe extern "system" fn speech_synth_close(_handle: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "system" fn speech_synth_set_default_voice(_handle: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "system" fn speech_synth_set_custom_voice(
    _handle: *mut c_void,
    _voice_id: *const c_char,
) -> i32 {
    S_OK
}

unsafe extern "system" fn speech_synth_enumerate_voices(
    _context: *mut c_void,
    _callback: *mut c_void,
) -> i32 {
    S_OK
}

unsafe extern "system" fn speech_synth_create_stream(
    _handle: *mut c_void,
    _text: *const c_char,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = std::ptr::without_provenance_mut(SPEECH_STREAM_HANDLE) };
    S_OK
}

unsafe extern "system" fn speech_synth_close_stream(_stream: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "system" fn speech_synth_get_stream_size(
    _stream: *mut c_void,
    out_size: *mut usize,
) -> i32 {
    if out_size.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out_size = SILENT_WAV_44.len() };
    S_OK
}

unsafe extern "system" fn speech_synth_get_stream_data(
    _stream: *mut c_void,
    buffer_size: usize,
    buffer: *mut u8,
    buffer_used: *mut usize,
) -> i32 {
    if !buffer_used.is_null() {
        unsafe { *buffer_used = SILENT_WAV_44.len() };
    }
    if buffer.is_null() || buffer_size < SILENT_WAV_44.len() {
        return E_INVALIDARG;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(SILENT_WAV_44.as_ptr(), buffer, SILENT_WAV_44.len());
    }
    S_OK
}

unsafe extern "system" fn speech_to_text_set_hint(_hint: u32) -> i32 {
    S_OK
}

unsafe extern "system" fn speech_to_text_send_string(
    _speaker: *const c_char,
    _content: *const c_char,
    _kind: u32,
) -> i32 {
    S_OK
}

unsafe extern "system" fn speech_to_text_begin_hypothesis(
    _speaker: *const c_char,
    _content: *const c_char,
    _kind: u32,
    out_id: *mut u32,
) -> i32 {
    if !out_id.is_null() {
        unsafe { *out_id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed) as u32 };
    }
    S_OK
}

unsafe extern "system" fn speech_to_text_noop_hypothesis(_id: u32) -> i32 {
    S_OK
}

/// Ref-counted hold preventing host display/system sleep while the title holds
/// `XDisplayAcquireTimeoutDeferral` (`TITLE_SLEEP_HOLD`).
pub static TITLE_SLEEP_HOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Returns true if the title currently holds a display/sleep timeout deferral.
pub fn title_sleep_held() -> bool {
    TITLE_SLEEP_HOLD.load(Ordering::Relaxed) > 0
}

/// Registry `ConsoleMode = 0x64` redirection value for GDK/Xbox OS queries.
pub const CONSOLE_MODE_REG_VALUE: u32 = 0x64;

/// Returns `Some(0x64)` when a title queries the `ConsoleMode` registry value.
pub fn query_console_mode_reg_value(value_name: &str) -> Option<u32> {
    if value_name.eq_ignore_ascii_case("ConsoleMode") {
        Some(CONSOLE_MODE_REG_VALUE)
    } else {
        None
    }
}

unsafe extern "system" fn display_acquire_timeout_deferral(out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    TITLE_SLEEP_HOLD.fetch_add(1, Ordering::Relaxed);
    unsafe { *out = std::ptr::without_provenance_mut(DISPLAY_DEFERRAL_HANDLE) };
    S_OK
}

unsafe extern "system" fn display_close_timeout_deferral(_handle: *mut c_void) {
    let _ = TITLE_SLEEP_HOLD.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
        Some(v.saturating_sub(1))
    });
}

unsafe extern "system" fn display_try_enable_hdr(_min_tone_map: u32, out_info: *mut c_void) -> u32 {
    // 0 = XDisplayHdrModeResult::Unknown / SDR fallback
    let _ = out_info;
    0
}

unsafe extern "system" fn pkg_get_identifier(
    _mount: *mut c_void,
    buf_size: usize,
    buf: *mut c_char,
) -> i32 {
    if buf.is_null() || buf_size == 0 {
        return E_INVALIDARG;
    }
    let id = b"Strata.Title_1.0.0.0_x64__8wekyb3d8bbwe\0";
    let n = id.len().min(buf_size);
    unsafe {
        std::ptr::copy_nonoverlapping(id.as_ptr(), buf.cast::<u8>(), n);
        *buf.add(n - 1) = 0;
    }
    S_OK
}

unsafe extern "system" fn pkg_get_package_kind(
    _package_id: *const c_char,
    out_kind: *mut u32,
) -> i32 {
    if out_kind.is_null() {
        return E_INVALIDARG;
    }
    // 0 = XPackageKind::Game
    unsafe { *out_kind = 0 };
    S_OK
}

unsafe extern "system" fn launch_uri_offline(_user: *mut c_void, _uri: *const c_char) -> i32 {
    // Offline posture: succeed silently without opening external URIs.
    S_OK
}

const E_NETWORK_UNREACHABLE: i32 = 0x8007_04cf_u32 as i32;

unsafe extern "system" fn accept_pending_invite(invite_uri: *const c_char) -> i32 {
    if invite_uri.is_null() {
        return E_INVALIDARG;
    }
    S_OK
}

unsafe extern "system" fn stream_no_client() -> i32 {
    stream_client_error(true)
}

unsafe extern "system" fn stream_require_init_ok() -> i32 {
    if !STREAM.lock().unwrap().initialized {
        STREAM_NOT_INITIALIZED
    } else {
        S_OK
    }
}

unsafe extern "system" fn stream_gamepad_physicality(
    _reading: *mut c_void,
    out_physicality: *mut u32,
) -> i32 {
    if out_physicality.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out_physicality = 0 }; // XGameStreamingGamepadPhysicality::None
    S_OK
}

unsafe extern "system" fn returns_zero_usize() -> usize {
    0
}

unsafe extern "system" fn ui_complete_ok_async(block: *mut c_void) -> i32 {
    complete(block, S_OK, Vec::new())
}

unsafe extern "system" fn ui_player_picker_count(block: *mut c_void, out_count: *mut u32) -> i32 {
    if out_count.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out_count = 0 };
    unsafe { status_result(block) }
}

unsafe extern "system" fn ui_player_picker_result(
    block: *mut c_void,
    _result_players_count: u32,
    _result_players: *mut u64,
    out_used: *mut u32,
) -> i32 {
    if !out_used.is_null() {
        unsafe { *out_used = 0 };
    }
    unsafe { status_result(block) }
}

unsafe extern "system" fn ui_web_auth_async(block: *mut c_void) -> i32 {
    complete(block, E_GAMEUSER_FAILED_TO_GET_TOKEN, Vec::new())
}

unsafe extern "system" fn ui_text_entry_open(
    _options: *const c_void,
    _max_len: u32,
    _initial_text: *const c_char,
    _cursor_idx: u32,
    out_handle: *mut *mut c_void,
) -> i32 {
    if out_handle.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out_handle = std::ptr::without_provenance_mut(0x7710_0001) };
    S_OK
}

unsafe extern "system" fn ui_text_entry_get_state(
    handle: *mut c_void,
    out_change_type: *mut u32,
    out_cursor_idx: *mut u32,
    out_ime_clause_start: *mut u32,
    out_ime_clause_len: *mut u32,
    buf_size: u32,
    buf: *mut c_char,
) -> i32 {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    if !out_change_type.is_null() {
        unsafe { *out_change_type = 0 }; // XGameUiTextEntryChangeTypeFlags::None
    }
    if !out_cursor_idx.is_null() {
        unsafe { *out_cursor_idx = 0 };
    }
    if !out_ime_clause_start.is_null() {
        unsafe { *out_ime_clause_start = 0 };
    }
    if !out_ime_clause_len.is_null() {
        unsafe { *out_ime_clause_len = 0 };
    }
    if !buf.is_null() && buf_size > 0 {
        unsafe { *buf = 0 };
    }
    S_OK
}

unsafe extern "system" fn ui_text_entry_get_extents(
    handle: *mut c_void,
    out_extents: *mut [f32; 4],
) -> i32 {
    if handle.is_null() || out_extents.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out_extents = [0.0; 4] };
    S_OK
}

unsafe extern "system" fn net_query_config(_setting: u32, out_value: *mut u64) -> i32 {
    if out_value.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out_value = 0 };
    S_OK
}

unsafe extern "system" fn net_security_info_async(_url: *const c_void, block: *mut c_void) -> i32 {
    complete(block, E_NETWORK_UNREACHABLE, Vec::new())
}

unsafe extern "system" fn net_query_statistics(_stat_type: u32, out_buf: *mut c_void) -> i32 {
    if out_buf.is_null() {
        return E_INVALIDARG;
    }
    S_OK
}

unsafe extern "system" fn pls_mount_for_package(
    _pkg_id: *const c_char,
    out_mount: *mut *mut c_void,
) -> i32 {
    if out_mount.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out_mount = std::ptr::without_provenance_mut(0x7720_0001) };
    S_OK
}

unsafe extern "system" fn system_is_handle_valid(handle: *mut c_void) -> bool {
    !handle.is_null() && (handle as isize) != -1
}

unsafe extern "system" fn user_is_store_user(user: *mut c_void) -> bool {
    user_index(user).is_some()
}

#[cfg(test)]
mod tests {
    #[test]
    fn screenshot_reports_unavailable_without_touching_result() {
        let mut result = [0xabu8; 132];
        let status = unsafe {
            super::app_capture_take_screenshot(std::ptr::null_mut(), result.as_mut_ptr().cast())
        };
        assert_eq!(status, 0x8000_4001_u32 as i32);
        assert_eq!(result, [0xabu8; 132]);
    }
    use super::*;

    #[test]
    fn offline_registration_has_a_single_unregister_winner() {
        let mut token = 0;
        let status = unsafe {
            register_with_queue(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::without_provenance_mut(1),
                &mut token,
            )
        };
        assert_eq!(status, S_OK);
        let result = std::thread::scope(|scope| {
            let first = scope.spawn(|| unsafe { unregister_token_wait(token, true) });
            let second = unsafe { unregister_token_wait(token, false) };
            (first.join().unwrap(), second)
        });
        assert_ne!(result.0, result.1);
        assert!(!unsafe { unregister_token_wait(token, true) });
    }

    #[test]
    fn offline_streaming_reports_lifecycle_and_client_errors() {
        unsafe extern "system" fn connected(_context: *mut c_void, _client: u64, _state: u32) {}
        let p = std::ptr::null_mut::<c_void>();
        unsafe {
            stream_uninitialize();
            let (mut width, mut height) = (100, 200);
            assert_eq!(
                stream_get_dimensions(1, &mut width, &mut height),
                STREAM_NOT_INITIALIZED
            );
            assert_eq!(stream_initialize(), S_OK);
            assert_eq!(
                stream_get_dimensions(1, &mut width, &mut height),
                STREAM_CLIENT_NOT_CONNECTED
            );
            assert_eq!((width, height), (100, 200));
            let mut count = 1;
            assert_eq!(stream_get_clients(0, p.cast(), &mut count), S_OK);
            assert_eq!(count, 0);
            let mut token = 0;
            let cb = connected as *const () as *mut c_void;
            assert_eq!(stream_register_connection(p, p, cb, &mut token), S_OK);
            assert!(stream_unregister_connection(token, true));
            assert!(!stream_unregister_connection(token, false));
            assert_eq!(
                stream_register_properties(1, p, p, cb, &mut token),
                STREAM_CLIENT_NOT_CONNECTED
            );
            stream_uninitialize();
        }
    }

    #[test]
    fn users_resolve_by_local_id_and_xuid() {
        unsafe {
            let mut h = std::ptr::null_mut();
            assert_eq!(user_find_by_local_id(1, &mut h), S_OK);
            assert_eq!(h as usize, 1);
            assert_eq!(user_find_by_id(XUID_BASE + 1, &mut h), S_OK);
            assert_eq!(user_find_by_local_id(9, &mut h), E_GAMEUSER_USER_NOT_FOUND);
            let mut id = 0;
            assert_eq!(
                user_local_id(std::ptr::without_provenance_mut::<c_void>(1), &mut id),
                S_OK
            );
            assert_eq!(id, 1);
            let mut guest = true;
            assert_eq!(
                user_is_guest(std::ptr::without_provenance_mut::<c_void>(1), &mut guest),
                S_OK
            );
            assert!(!guest);
        }
    }

    #[test]
    fn packages_report_fully_installed() {
        unsafe {
            let mut avail = 7;
            assert_eq!(
                pkg_find_chunk_availability(std::ptr::null(), 0, std::ptr::null(), &mut avail),
                S_OK
            );
            assert_eq!(avail, 0);
            let mut p = Progress {
                total: 0,
                installed: 0,
                launch: 0,
                launchable: false,
                completed: false,
            };
            pkg_progress(monitor_handle(), &mut p);
            assert!(p.completed && p.launchable && p.installed == p.total);
        }
    }

    #[test]
    fn speech_synthesizer_emits_valid_44_byte_silent_wav() {
        unsafe {
            let mut synth = std::ptr::null_mut();
            assert_eq!(speech_synth_create(&mut synth), S_OK);
            assert!(!synth.is_null());

            let mut stream = std::ptr::null_mut();
            assert_eq!(
                speech_synth_create_stream(synth, c"Hello".as_ptr(), &mut stream),
                S_OK
            );
            assert!(!stream.is_null());

            let mut size = 0usize;
            assert_eq!(speech_synth_get_stream_size(stream, &mut size), S_OK);
            assert_eq!(size, 44);

            let mut buf = [0u8; 64];
            let mut used = 0usize;
            assert_eq!(
                speech_synth_get_stream_data(stream, buf.len(), buf.as_mut_ptr(), &mut used),
                S_OK
            );
            assert_eq!(used, 44);
            assert_eq!(&buf[0..4], b"RIFF");
            assert_eq!(&buf[8..12], b"WAVE");
            assert_eq!(&buf[36..40], b"data");
            assert_eq!(&buf[40..44], &[0, 0, 0, 0]);
        }
    }

    #[test]
    fn display_deferral_and_package_kind_work() {
        unsafe {
            let mut deferral = std::ptr::null_mut();
            assert_eq!(display_acquire_timeout_deferral(&mut deferral), S_OK);
            assert!(!deferral.is_null());
            display_close_timeout_deferral(deferral);

            let mut kind = 99u32;
            assert_eq!(pkg_get_package_kind(c"pkg".as_ptr(), &mut kind), S_OK);
            assert_eq!(kind, 0);
        }
    }
}
