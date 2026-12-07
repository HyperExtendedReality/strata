//! Extended OS & GDK HLE thunks:
//! - Flat `XUser` / `XGameSave` / `XStore` / `XPackage` / `XAsync` / PLM
//!   exports (the `QueryApiImpl` objects are built from these in `gdk_api.rs`)
//! - Offline/sandboxed `ws2_32.dll`, `winhttp.dll`, `wininet.dll`
//! - `rpcrt4.dll` UUID generation & formatting

use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::ThreadId;

use crate::services::{AppState, LifecycleManager};

const S_OK: i32 = 0;
const ERROR_INVALID_PARAMETER: i32 = 87;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
pub(crate) const STORE_OFFLINE: i32 = 0x8007_04cf_u32 as i32; // ERROR_NETWORK_UNREACHABLE
const WSAEHOSTUNREACH: i32 = 10065;
const WSAENOTCONN: i32 = 10057;

static NEXT_HANDLE: AtomicU64 = AtomicU64::new(0x5700_0001);
thread_local! {
    static LAST_WSA_ERROR: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}
static UUID_COUNTER: AtomicU64 = AtomicU64::new(1);

fn alloc_handle() -> *mut c_void {
    NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
}

fn lifecycle() -> &'static Mutex<LifecycleManager> {
    static M: OnceLock<Mutex<LifecycleManager>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(LifecycleManager::new()))
}

// ============================================================================
// Extended GDK Flat Exports (XUser, XGameSave, XStore, XPackage, XAsync, PLM)
// ============================================================================

unsafe extern "system" fn xuser_get_gamertag(
    _user: *mut c_void,
    _component: u32,
    size: usize,
    buf: *mut u8,
    used: *mut usize,
) -> i32 {
    let tag = b"StrataPlayer\0";
    if !used.is_null() {
        unsafe { *used = tag.len() };
    }
    if buf.is_null() || size < tag.len() {
        return E_INVALIDARG;
    }
    unsafe { std::ptr::copy_nonoverlapping(tag.as_ptr(), buf, tag.len()) };
    S_OK
}

unsafe extern "system" fn xuser_get_state(_user: *mut c_void, state: *mut u32) -> i32 {
    if state.is_null() {
        return E_INVALIDARG;
    }
    // XUserState::SignedIn = 0
    unsafe { *state = 0 };
    S_OK
}

unsafe extern "system" fn xuser_check_privilege(
    _user: *mut c_void,
    _options: u32,
    _privilege: u32,
    has_privilege: *mut bool,
    reason: *mut u32,
) -> i32 {
    if !has_privilege.is_null() {
        unsafe { *has_privilege = true };
    }
    if !reason.is_null() {
        unsafe { *reason = 0 };
    }
    S_OK
}

unsafe extern "system" fn xuser_close_handle(_user: *mut c_void) {}

unsafe extern "system" fn xuser_register_change(
    _queue: *mut c_void,
    _ctx: *mut c_void,
    _cb: *mut c_void,
    token: *mut u64,
) -> i32 {
    if !token.is_null() {
        unsafe { *token = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) };
    }
    S_OK
}

unsafe extern "system" fn xuser_unregister_change(_token: u64, _wait: bool) -> bool {
    true
}

unsafe extern "system" fn xgame_save_close(_handle: *mut c_void) {}

unsafe extern "system" fn xgame_save_create_container(
    _provider: *mut c_void,
    _name: *const c_char,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = alloc_handle() };
    S_OK
}

unsafe extern "system" fn xgame_save_create_update(
    _container: *mut c_void,
    _display_name: *const c_char,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = alloc_handle() };
    S_OK
}

unsafe extern "system" fn xgame_save_submit_blob_write(
    _update: *mut c_void,
    _name: *const c_char,
    _data: *const u8,
    _size: usize,
) -> i32 {
    S_OK
}

unsafe extern "system" fn xgame_save_submit_blob_delete(
    _update: *mut c_void,
    _name: *const c_char,
) -> i32 {
    S_OK
}

unsafe extern "system" fn xgame_save_submit_update(_update: *mut c_void) -> i32 {
    S_OK
}

unsafe extern "system" fn xgame_save_enumerate(
    _provider_or_container: *mut c_void,
    _prefix: *const c_char,
    _ctx: *mut c_void,
    _cb: *mut c_void,
) -> i32 {
    S_OK
}

unsafe extern "system" fn xstore_close_context(_ctx: *mut c_void) {}

unsafe extern "system" fn xstore_query_license_async(
    _ctx: *mut c_void,
    _async_block: *mut c_void,
) -> i32 {
    STORE_OFFLINE
}

unsafe extern "system" fn xstore_query_license_result(
    _async_block: *mut c_void,
    _license_out: *mut u8,
) -> i32 {
    STORE_OFFLINE
}

unsafe extern "system" fn xpackage_mount_async(
    _pkg_id: *const c_char,
    async_block: *mut c_void,
) -> i32 {
    crate::gdk_services::begin(async_block);
    crate::thunks::complete_async(async_block, S_OK, Vec::new());
    S_OK
}

unsafe extern "system" fn xpackage_mount_result(
    _async_block: *mut c_void,
    mount_out: *mut *mut c_void,
) -> i32 {
    if !mount_out.is_null() {
        unsafe { *mount_out = alloc_handle() };
    }
    S_OK
}

unsafe extern "system" fn xpackage_get_mount_path_size(
    _mount: *mut c_void,
    size_out: *mut usize,
) -> i32 {
    if !size_out.is_null() {
        unsafe { *size_out = 4 }; // "D:\\\0"
    }
    S_OK
}

unsafe extern "system" fn xpackage_get_mount_path(
    _mount: *mut c_void,
    size: usize,
    buf: *mut u8,
) -> i32 {
    let path = b"D:\\\0";
    if buf.is_null() || size < path.len() {
        return E_INVALIDARG;
    }
    unsafe { std::ptr::copy_nonoverlapping(path.as_ptr(), buf, path.len()) };
    S_OK
}

unsafe extern "system" fn xpackage_close_mount(_mount: *mut c_void) {}

unsafe extern "system" fn xpackage_is_chunk_installed(_chunk_id: u32) -> bool {
    true
}

unsafe extern "system" fn xasync_get_result_size(
    _async_block: *mut c_void,
    size_out: *mut usize,
) -> i32 {
    if !size_out.is_null() {
        unsafe { *size_out = 0 };
    }
    S_OK
}

unsafe extern "system" fn xasync_cancel(_async_block: *mut c_void) {}

unsafe extern "system" fn xtask_queue_close_handle(_queue: *mut c_void) {}

unsafe extern "system" fn xtask_queue_submit_callback(
    queue: *mut c_void,
    port: u32,
    ctx: *mut c_void,
    cb: Option<unsafe extern "system" fn(*mut c_void, bool)>,
) -> i32 {
    let _ = (queue, port);
    if let Some(f) = cb {
        unsafe { f(ctx, false) };
    }
    S_OK
}

unsafe extern "system" fn xgame_get_title_id(title_id: *mut u32) -> i32 {
    if title_id.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *title_id = 0x5354_5241 }; // "STRA"
    S_OK
}

/// PSM app-state (`quiesced`) or constrained-change (`constrained`) callback.
pub type PsmRoutine = unsafe extern "system" fn(flag: u8, context: *mut c_void);

type PsmRegistration = (usize, PsmRoutine, usize);

struct PsmNotificationState {
    entries: Vec<PsmRegistration>,
    running: Vec<(usize, ThreadId)>,
}

/// Thread-safe PSM notification list whose `unregister` drains any in-flight
/// callback on another thread before returning, matching Windows PSM semantics.
struct PsmNotifications {
    state: Mutex<PsmNotificationState>,
    done: Condvar,
}

impl PsmNotifications {
    const fn new() -> Self {
        Self {
            state: Mutex::new(PsmNotificationState {
                entries: Vec::new(),
                running: Vec::new(),
            }),
            done: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, PsmNotificationState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn register(
        &self,
        routine: Option<PsmRoutine>,
        context: *mut c_void,
        handle_out: *mut *mut c_void,
    ) -> i32 {
        let Some(routine) = routine else {
            return ERROR_INVALID_PARAMETER;
        };
        if handle_out.is_null() {
            return ERROR_INVALID_PARAMETER;
        }
        static NEXT_PSM_ID: AtomicUsize = AtomicUsize::new(1);
        let id = NEXT_PSM_ID.fetch_add(1, Ordering::Relaxed);
        let mut state = self.lock();
        // Write handle before publishing so an immediate callback observes it.
        unsafe { *handle_out = id as *mut c_void };
        state.entries.push((id, routine, context as usize));
        S_OK
    }

    fn unregister(&self, handle: *mut c_void) {
        let registration = handle as usize;
        if registration == 0 {
            return;
        }
        let me = std::thread::current().id();
        let mut state = self.lock();
        state.entries.retain(|&(id, ..)| id != registration);
        while state
            .running
            .iter()
            .any(|&(id, thread)| id == registration && thread != me)
        {
            state = self.done.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn notify(&self, flag: u8) {
        let ids: Vec<usize> = self.lock().entries.iter().map(|&(id, ..)| id).collect();
        let me = std::thread::current().id();
        for id in ids {
            let target = {
                let mut state = self.lock();
                let found = state
                    .entries
                    .iter()
                    .find(|&&(entry_id, ..)| entry_id == id)
                    .map(|&(_, routine, context)| (routine, context));
                if found.is_some() {
                    state.running.push((id, me));
                }
                found
            };
            let Some((routine, context)) = target else {
                continue;
            };
            let _guard = PsmActiveGuard {
                notifications: self,
                id,
                thread: me,
            };
            unsafe { routine(flag, context as *mut c_void) };
        }
    }
}

struct PsmActiveGuard<'a> {
    notifications: &'a PsmNotifications,
    id: usize,
    thread: ThreadId,
}

impl Drop for PsmActiveGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.notifications.lock();
        if let Some(pos) = state
            .running
            .iter()
            .rposition(|&(id, thread)| id == self.id && thread == self.thread)
        {
            state.running.swap_remove(pos);
        }
        drop(state);
        self.notifications.done.notify_all();
    }
}

static APP_STATE_NOTIFICATIONS: PsmNotifications = PsmNotifications::new();
static APP_CONSTRAINED_NOTIFICATIONS: PsmNotifications = PsmNotifications::new();

/// Dispatches all registered `RegisterAppConstrainedChangeNotification` callbacks.
pub fn notify_app_constrained(constrained: bool) {
    if let Ok(mut mgr) = lifecycle().lock() {
        mgr.state = if constrained {
            AppState::Constrained
        } else {
            AppState::Running
        };
    }
    APP_CONSTRAINED_NOTIFICATIONS.notify(u8::from(constrained));
}

/// Dispatches all registered `RegisterAppStateChangeNotification` callbacks.
pub fn notify_app_state_change(quiesced: bool) {
    if let Ok(mut mgr) = lifecycle().lock() {
        mgr.state = if quiesced {
            AppState::Suspended
        } else {
            AppState::Running
        };
    }
    APP_STATE_NOTIFICATIONS.notify(u8::from(quiesced));
}

/// Fires console window-close lifecycle sequence: constrained -> suspended.
pub fn notify_app_shutdown() {
    notify_app_constrained(true);
    notify_app_state_change(true);
}

unsafe extern "system" fn plm_register_app_state(
    cb: Option<PsmRoutine>,
    ctx: *mut c_void,
    handle_out: *mut *mut c_void,
) -> i32 {
    APP_STATE_NOTIFICATIONS.register(cb, ctx, handle_out)
}

unsafe extern "system" fn plm_unregister_app_state(handle: *mut c_void) {
    APP_STATE_NOTIFICATIONS.unregister(handle);
}

unsafe extern "system" fn plm_register_app_constrained(
    cb: Option<PsmRoutine>,
    ctx: *mut c_void,
    handle_out: *mut *mut c_void,
) -> i32 {
    APP_CONSTRAINED_NOTIFICATIONS.register(cb, ctx, handle_out)
}

unsafe extern "system" fn plm_unregister_app_constrained(handle: *mut c_void) {
    APP_CONSTRAINED_NOTIFICATIONS.unregister(handle);
}

unsafe extern "system" fn xspeech_create(out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = alloc_handle() };
    S_OK
}

unsafe extern "system" fn xspeech_close(_handle: *mut c_void) -> i32 {
    S_OK
}

// ============================================================================
// Offline/Sandboxed Networking (ws2_32.dll, winhttp.dll, wininet.dll)
// ============================================================================

unsafe extern "system" fn wsa_startup(version: u16, data: *mut u8) -> i32 {
    if !data.is_null() {
        unsafe {
            std::ptr::write_bytes(data, 0, 408);
            (data as *mut u16).write(version);
            (data.add(2) as *mut u16).write(0x0202);
        }
    }
    LAST_WSA_ERROR.set(0);
    0
}

unsafe extern "system" fn wsa_cleanup() -> i32 {
    0
}

unsafe extern "system" fn wsa_get_last_error() -> i32 {
    LAST_WSA_ERROR.get()
}

unsafe extern "system" fn wsa_set_last_error(err: i32) {
    LAST_WSA_ERROR.set(err);
}

unsafe extern "system" fn wsa_socket(_af: i32, _ty: i32, _proto: i32) -> usize {
    LAST_WSA_ERROR.set(0);
    NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as usize
}

unsafe extern "system" fn wsa_closesocket(_s: usize) -> i32 {
    0
}

unsafe extern "system" fn wsa_connect(_s: usize, _addr: *const c_void, _len: i32) -> i32 {
    LAST_WSA_ERROR.set(WSAEHOSTUNREACH);
    -1
}

unsafe extern "system" fn wsa_send_recv(
    _s: usize,
    _buf: *mut c_void,
    _len: i32,
    _flags: i32,
) -> i32 {
    LAST_WSA_ERROR.set(WSAENOTCONN);
    -1
}

unsafe extern "system" fn wsa_ok_zero() -> i32 {
    0
}

unsafe extern "system" fn wsa_getaddrinfo(
    _node: *const c_char,
    _service: *const c_char,
    _hints: *const c_void,
    res: *mut *mut c_void,
) -> i32 {
    if !res.is_null() {
        unsafe { *res = std::ptr::null_mut() };
    }
    LAST_WSA_ERROR.set(WSAEHOSTUNREACH);
    WSAEHOSTUNREACH
}

unsafe extern "system" fn wsa_freeaddrinfo(_res: *mut c_void) {}

unsafe extern "system" fn wsa_gethostname(name: *mut c_char, len: i32) -> i32 {
    let host = b"strata-offline\0";
    if name.is_null() || len < host.len() as i32 {
        return -1;
    }
    unsafe { std::ptr::copy_nonoverlapping(host.as_ptr().cast(), name, host.len()) };
    0
}

unsafe extern "system" fn winhttp_open(
    _agent: *const u16,
    _access: u32,
    _proxy: *const u16,
    _bypass: *const u16,
    _flags: u32,
) -> *mut c_void {
    alloc_handle()
}

unsafe extern "system" fn winhttp_close(_h: *mut c_void) -> i32 {
    1
}

unsafe fn winhttp_offline_error() {
    #[cfg(windows)]
    unsafe {
        unsafe extern "system" {
            fn SetLastError(code: u32);
        }
        SetLastError(12029); // ERROR_WINHTTP_CANNOT_CONNECT
    }
}

unsafe extern "system" fn winhttp_receive_offline(
    _request: *mut c_void,
    _reserved: *mut c_void,
) -> i32 {
    unsafe { winhttp_offline_error() };
    0
}

unsafe extern "system" fn winhttp_query_data_offline(
    _request: *mut c_void,
    available: *mut u32,
) -> i32 {
    if !available.is_null() {
        unsafe { *available = 0 };
    }
    unsafe { winhttp_offline_error() };
    0
}

unsafe extern "system" fn winhttp_read_write_offline(
    _request: *mut c_void,
    _buffer: *mut c_void,
    _length: u32,
    transferred: *mut u32,
) -> i32 {
    if !transferred.is_null() {
        unsafe { *transferred = 0 };
    }
    unsafe { winhttp_offline_error() };
    0
}

/// Return only WinHTTP operations which do not initiate network traffic. These
/// operate on real host handles; fabricated handles cannot safely be mixed with
/// WinHTTP APIs. Network-establishing operations are always intercepted.
fn resolve_offline_winhttp(name: &str) -> Option<usize> {
    if matches!(name, "WinHttpConnect" | "WinHttpSendRequest") {
        return crate::netoff::resolve("winhttp.dll", name);
    }
    match name {
        "WinHttpReceiveResponse" => Some(winhttp_receive_offline as *const () as usize),
        "WinHttpQueryDataAvailable" => Some(winhttp_query_data_offline as *const () as usize),
        "WinHttpReadData" | "WinHttpWriteData" => {
            Some(winhttp_read_write_offline as *const () as usize)
        }
        "WinHttpOpen"
        | "WinHttpOpenRequest"
        | "WinHttpCloseHandle"
        | "WinHttpAddRequestHeaders"
        | "WinHttpCrackUrl"
        | "WinHttpSetOption"
        | "WinHttpSetStatusCallback"
        | "WinHttpSetTimeouts"
        | "WinHttpQueryHeaders" => {
            let address = crate::loader::host_export("winhttp.dll", name);
            (address != 0).then_some(address)
        }
        _ => None,
    }
}

// ============================================================================
// rpcrt4.dll (UUID creation, formatting, comparison)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Uuid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

unsafe extern "system" fn uuid_create(out: *mut Uuid) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let seq = UUID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mix = seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5354_5241_5441_0001;
    unsafe {
        *out = Uuid {
            data1: (mix & 0xFFFF_FFFF) as u32,
            data2: ((mix >> 32) & 0xFFFF) as u16,
            data3: 0x4000 | (((mix >> 48) & 0x0FFF) as u16),
            data4: [
                0x80 | ((seq & 0x3F) as u8),
                ((seq >> 6) & 0xFF) as u8,
                ((seq >> 14) & 0xFF) as u8,
                ((seq >> 22) & 0xFF) as u8,
                0x53,
                0x54,
                0x52,
                0x41,
            ],
        };
    }
    0 // RPC_S_OK
}

unsafe extern "system" fn uuid_to_string_a(uuid: *const Uuid, out: *mut *mut u8) -> i32 {
    if uuid.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let u = unsafe { *uuid };
    let s = format!(
        "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}\0",
        u.data1,
        u.data2,
        u.data3,
        u.data4[0],
        u.data4[1],
        u.data4[2],
        u.data4[3],
        u.data4[4],
        u.data4[5],
        u.data4[6],
        u.data4[7],
    );
    let boxed = s.into_bytes().into_boxed_slice();
    unsafe { *out = Box::into_raw(boxed).cast::<u8>() };
    0
}

unsafe extern "system" fn uuid_to_string_w(uuid: *const Uuid, out: *mut *mut u16) -> i32 {
    if uuid.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let u = unsafe { *uuid };
    let s = format!(
        "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}\0",
        u.data1,
        u.data2,
        u.data3,
        u.data4[0],
        u.data4[1],
        u.data4[2],
        u.data4[3],
        u.data4[4],
        u.data4[5],
        u.data4[6],
        u.data4[7],
    );
    let wide: Vec<u16> = s.encode_utf16().collect();
    let boxed = wide.into_boxed_slice();
    unsafe { *out = Box::into_raw(boxed).cast::<u16>() };
    0
}

unsafe extern "system" fn rpc_string_free_a(p: *mut *mut u8) -> i32 {
    if !p.is_null() && !unsafe { *p }.is_null() {
        unsafe { *p = std::ptr::null_mut() };
    }
    0
}

unsafe extern "system" fn rpc_string_free_w(p: *mut *mut u16) -> i32 {
    if !p.is_null() && !unsafe { *p }.is_null() {
        unsafe { *p = std::ptr::null_mut() };
    }
    0
}

unsafe extern "system" fn uuid_is_nil(uuid: *const Uuid, status: *mut i32) -> i32 {
    if !status.is_null() {
        unsafe { *status = 0 };
    }
    if uuid.is_null() {
        return 1;
    }
    let u = unsafe { *uuid };
    i32::from(u.data1 == 0 && u.data2 == 0 && u.data3 == 0 && u.data4 == [0; 8])
}

unsafe extern "system" fn uuid_equal(a: *const Uuid, b: *const Uuid, status: *mut i32) -> i32 {
    if !status.is_null() {
        unsafe { *status = 0 };
    }
    if a.is_null() || b.is_null() {
        return i32::from(a == b);
    }
    i32::from(unsafe { *a == *b })
}

unsafe extern "system" fn uuid_compare(a: *const Uuid, b: *const Uuid, status: *mut i32) -> i32 {
    if !status.is_null() {
        unsafe { *status = 0 };
    }
    if a.is_null() || b.is_null() {
        return 0;
    }
    let (ua, ub) = unsafe { (*a, *b) };
    match (ua.data1, ua.data2, ua.data3, ua.data4).cmp(&(ub.data1, ub.data2, ub.data3, ub.data4)) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

unsafe extern "system" fn uuid_from_string_a(s: *const c_char, out: *mut Uuid) -> i32 {
    if s.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let text = unsafe { CStr::from_ptr(s) }.to_string_lossy();
    let hex: String = text.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    if hex.len() != 32 {
        return E_INVALIDARG;
    }
    let mut b = [0u8; 16];
    for i in 0..16 {
        b[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap_or(0);
    }
    unsafe {
        *out = Uuid {
            data1: u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            data2: u16::from_be_bytes([b[4], b[5]]),
            data3: u16::from_be_bytes([b[6], b[7]]),
            data4: [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
        };
    }
    0
}

unsafe extern "system" fn uuid_from_string_w(s: *const u16, out: *mut Uuid) -> i32 {
    if s.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let mut len = 0usize;
    while len < 128 && unsafe { *s.add(len) } != 0 {
        len += 1;
    }
    let units = unsafe { std::slice::from_raw_parts(s, len) };
    let text = String::from_utf16_lossy(units);
    let hex: String = text.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    if hex.len() != 32 {
        return E_INVALIDARG;
    }
    let mut b = [0u8; 16];
    for i in 0..16 {
        b[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap_or(0);
    }
    unsafe {
        *out = Uuid {
            data1: u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            data2: u16::from_be_bytes([b[4], b[5]]),
            data3: u16::from_be_bytes([b[6], b[7]]),
            data4: [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
        };
    }
    0
}

// ============================================================================
// Dispatcher called from thunks::resolve_hle
// ============================================================================

pub fn resolve_os_hle(dll_lower: &str, func_name: &str) -> Option<usize> {
    match dll_lower {
        "xgameruntime.dll" => Some(match func_name {
            "QueryApiImpl" => crate::gdk_api::query_api_impl as *const () as usize,
            "XUserGetGamertag" => xuser_get_gamertag as *const () as usize,
            "XUserGetState" => xuser_get_state as *const () as usize,
            "XUserCheckPrivilege" => xuser_check_privilege as *const () as usize,
            "XUserCloseHandle" => xuser_close_handle as *const () as usize,
            "XUserRegisterForChangeEvent" => xuser_register_change as *const () as usize,
            "XUserUnregisterForChangeEvent" => xuser_unregister_change as *const () as usize,
            "XGameSaveCloseProvider" | "XGameSaveCloseContainer" | "XGameSaveCloseUpdate" => {
                xgame_save_close as *const () as usize
            }
            "XGameSaveCreateContainer" => xgame_save_create_container as *const () as usize,
            "XGameSaveCreateUpdate" => xgame_save_create_update as *const () as usize,
            "XGameSaveSubmitBlobWrite" => xgame_save_submit_blob_write as *const () as usize,
            "XGameSaveSubmitBlobDelete" => xgame_save_submit_blob_delete as *const () as usize,
            "XGameSaveSubmitUpdate" => xgame_save_submit_update as *const () as usize,
            "XGameSaveEnumerateContainerInfo"
            | "XGameSaveEnumerateContainerInfoByName"
            | "XGameSaveEnumerateBlobInfo"
            | "XGameSaveEnumerateBlobInfoByName" => xgame_save_enumerate as *const () as usize,
            "XStoreCloseContextHandle" => xstore_close_context as *const () as usize,
            "XStoreQueryGameLicenseAsync" | "XStoreQueryAddOnLicensesAsync" => {
                xstore_query_license_async as *const () as usize
            }
            "XStoreQueryGameLicenseResult" | "XStoreQueryAddOnLicensesResult" => {
                xstore_query_license_result as *const () as usize
            }
            "XPackageMountWithUiAsync" => xpackage_mount_async as *const () as usize,
            "XPackageMountWithUiResult" => xpackage_mount_result as *const () as usize,
            "XPackageGetMountPathSize" => xpackage_get_mount_path_size as *const () as usize,
            "XPackageGetMountPath" => xpackage_get_mount_path as *const () as usize,
            "XPackageCloseMountHandle" => xpackage_close_mount as *const () as usize,
            "XPackageIsChunkInstalled" => xpackage_is_chunk_installed as *const () as usize,
            "XAsyncGetResultSize" => xasync_get_result_size as *const () as usize,
            "XAsyncCancel" => xasync_cancel as *const () as usize,
            "XTaskQueueCloseHandle" => xtask_queue_close_handle as *const () as usize,
            "XTaskQueueSubmitCallback" => xtask_queue_submit_callback as *const () as usize,
            "XGameGetXboxTitleId" => xgame_get_title_id as *const () as usize,
            "RegisterAppStateChangeNotification" => plm_register_app_state as *const () as usize,
            "RegisterAppConstrainedChangeNotification" => {
                plm_register_app_constrained as *const () as usize
            }
            "UnregisterAppStateChangeNotification" => {
                plm_unregister_app_state as *const () as usize
            }
            "UnregisterAppConstrainedChangeNotification" => {
                plm_unregister_app_constrained as *const () as usize
            }
            "XSpeechSynthesizerCreate" => xspeech_create as *const () as usize,
            "XSpeechSynthesizerCloseHandle" => xspeech_close as *const () as usize,
            _ => return None,
        }),
        "ws2_32.dll" => Some(match func_name {
            "WSAStartup" => wsa_startup as *const () as usize,
            "WSACleanup" => wsa_cleanup as *const () as usize,
            "WSAGetLastError" => wsa_get_last_error as *const () as usize,
            "WSASetLastError" => wsa_set_last_error as *const () as usize,
            "socket" | "WSASocketW" | "WSASocketA" => wsa_socket as *const () as usize,
            "closesocket" => wsa_closesocket as *const () as usize,
            "connect" => wsa_connect as *const () as usize,
            "send" | "recv" | "sendto" | "recvfrom" => wsa_send_recv as *const () as usize,
            "bind" | "listen" | "setsockopt" | "getsockopt" | "ioctlsocket" | "shutdown" => {
                wsa_ok_zero as *const () as usize
            }
            "getaddrinfo" | "GetAddrInfoW" => wsa_getaddrinfo as *const () as usize,
            "freeaddrinfo" | "FreeAddrInfoW" => wsa_freeaddrinfo as *const () as usize,
            "gethostname" => wsa_gethostname as *const () as usize,
            _ => return None,
        }),
        "winhttp.dll" => resolve_offline_winhttp(func_name),
        "wininet.dll" => Some(match func_name {
            "InternetOpenW" | "InternetOpenA" => winhttp_open as *const () as usize,
            "InternetCloseHandle" => winhttp_close as *const () as usize,
            _ => return None,
        }),
        "xcurl.dll" => Some(match func_name {
            "curl_global_init"
            | "curl_easy_setopt"
            | "curl_easy_getinfo"
            | "curl_multi_cleanup"
            | "curl_multi_add_handle"
            | "curl_multi_remove_handle"
            | "curl_multi_setopt" => xcurl_ok as *const () as usize,
            "curl_global_cleanup" | "curl_easy_cleanup" | "curl_slist_free_all" => {
                xcurl_noop as *const () as usize
            }
            "curl_easy_init" | "curl_multi_init" | "curl_slist_append" => {
                xcurl_alloc_handle as *const () as usize
            }
            "curl_easy_perform" => xcurl_perform_offline as *const () as usize,
            "curl_easy_strerror" => xcurl_strerror as *const () as usize,
            "curl_multi_perform" => xcurl_multi_perform as *const () as usize,
            "curl_multi_poll" | "curl_multi_wait" => xcurl_multi_poll as *const () as usize,
            "curl_multi_info_read" => xcurl_multi_info_read as *const () as usize,
            _ => return None,
        }),
        "rpcrt4.dll" => Some(match func_name {
            "UuidCreate" | "UuidCreateSequential" => uuid_create as *const () as usize,
            "UuidToStringA" => uuid_to_string_a as *const () as usize,
            "UuidToStringW" => uuid_to_string_w as *const () as usize,
            "UuidFromStringA" => uuid_from_string_a as *const () as usize,
            "UuidFromStringW" => uuid_from_string_w as *const () as usize,
            "RpcStringFreeA" => rpc_string_free_a as *const () as usize,
            "RpcStringFreeW" => rpc_string_free_w as *const () as usize,
            "UuidIsNil" => uuid_is_nil as *const () as usize,
            "UuidEqual" => uuid_equal as *const () as usize,
            "UuidCompare" => uuid_compare as *const () as usize,
            _ => return None,
        }),
        "kernel32.dll" | "kernelbase.dll" if reported_core_count().is_some() => {
            Some(match func_name {
                "GetActiveProcessorCount" | "GetMaximumProcessorCount" => {
                    kernel32_get_reported_processor_count as *const () as usize
                }
                _ => return None,
            })
        }
        _ => None,
    }
}

/// Parses `STRATA_REPORT_CORES=<n>` (clamped to `1..=64`).
pub fn parse_report_cores(raw: &str) -> Option<u32> {
    let n = raw.trim().parse::<u32>().ok()?;
    if n == 0 { None } else { Some(n.min(64)) }
}

/// Returns the spoofed CPU core count when `STRATA_REPORT_CORES=<n>` is set.
pub fn reported_core_count() -> Option<u32> {
    crate::envx::var("STRATA_REPORT_CORES")
        .ok()
        .and_then(|v| parse_report_cores(&v))
}

unsafe extern "system" fn kernel32_get_reported_processor_count(_group: u16) -> u32 {
    reported_core_count().unwrap_or(crate::cpu_topology::CONSOLE_PROCESSORS)
}

// ============================================================================
// Offline XCurl.dll HLE (Item #51)
// ============================================================================

const CURLE_OK: i32 = 0;
const CURLE_COULDNT_RESOLVE_HOST: i32 = 6;
const XCURL_DUMMY_HANDLE: usize = 0x5843_5552;

unsafe extern "C" fn xcurl_ok() -> i32 {
    CURLE_OK
}

unsafe extern "C" fn xcurl_noop() {}

unsafe extern "C" fn xcurl_alloc_handle() -> *mut c_void {
    std::ptr::without_provenance_mut(XCURL_DUMMY_HANDLE)
}

unsafe extern "C" fn xcurl_perform_offline(_handle: *mut c_void) -> i32 {
    CURLE_COULDNT_RESOLVE_HOST
}

unsafe extern "C" fn xcurl_strerror(_code: i32) -> *const i8 {
    c"Offline (Strata)".as_ptr()
}

unsafe extern "C" fn xcurl_multi_perform(_multi: *mut c_void, running_handles: *mut i32) -> i32 {
    if !running_handles.is_null() {
        unsafe { *running_handles = 0 };
    }
    CURLE_OK
}

unsafe extern "C" fn xcurl_multi_poll(
    _multi: *mut c_void,
    _extra_fds: *mut c_void,
    _extra_nfds: u32,
    _timeout_ms: i32,
    numfds: *mut i32,
) -> i32 {
    if !numfds.is_null() {
        unsafe { *numfds = 0 };
    }
    CURLE_OK
}

unsafe extern "C" fn xcurl_multi_info_read(
    _multi: *mut c_void,
    msgs_in_queue: *mut i32,
) -> *mut c_void {
    if !msgs_in_queue.is_null() {
        unsafe { *msgs_in_queue = 0 };
    }
    std::ptr::null_mut()
}

/// Whether `STRATA_UNPIN_AFFINITY=1` is enabled to allow guest threads to run
/// across all host cores instead of pinning to 5 console cores (Item #56).
pub fn unpin_affinity_enabled() -> bool {
    crate::envx::var("STRATA_UNPIN_AFFINITY").is_ok_and(|v| v == "1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_winhttp_data_operations_fail_and_clear_output_counts() {
        let mut count = 99;
        assert_eq!(
            unsafe { winhttp_query_data_offline(std::ptr::null_mut(), &mut count) },
            0
        );
        assert_eq!(count, 0);
        count = 99;
        assert_eq!(
            unsafe {
                winhttp_read_write_offline(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    &mut count,
                )
            },
            0
        );
        assert_eq!(count, 0);
        assert_eq!(
            unsafe { winhttp_receive_offline(std::ptr::null_mut(), std::ptr::null_mut()) },
            0
        );
    }

    #[cfg(windows)]
    #[test]
    fn offline_winhttp_uses_real_session_handles_and_blocks_connect() {
        use std::ffi::c_void;
        type Open =
            unsafe extern "system" fn(*const u16, u32, *const u16, *const u16, u32) -> *mut c_void;
        type Timeouts = unsafe extern "system" fn(*mut c_void, i32, i32, i32, i32) -> i32;
        type Connect = unsafe extern "system" fn(*mut c_void, *const u16, u16, u32) -> *mut c_void;
        type Close = unsafe extern "system" fn(*mut c_void) -> i32;
        let open: Open =
            unsafe { std::mem::transmute(resolve_offline_winhttp("WinHttpOpen").unwrap()) };
        let timeouts: Timeouts =
            unsafe { std::mem::transmute(resolve_offline_winhttp("WinHttpSetTimeouts").unwrap()) };
        let connect: Connect =
            unsafe { std::mem::transmute(resolve_offline_winhttp("WinHttpConnect").unwrap()) };
        let close: Close =
            unsafe { std::mem::transmute(resolve_offline_winhttp("WinHttpCloseHandle").unwrap()) };
        let session = unsafe { open(std::ptr::null(), 1, std::ptr::null(), std::ptr::null(), 0) };
        assert!(!session.is_null());
        assert_ne!(unsafe { timeouts(session, 1000, 1000, 1000, 1000) }, 0);
        let host: Vec<u16> = "example.com\0".encode_utf16().collect();
        assert!(unsafe { connect(session, host.as_ptr(), 443, 0) }.is_null());
        assert_ne!(unsafe { close(session) }, 0);
        assert!(resolve_offline_winhttp("WinHttpWebSocketSend").is_none());
    }

    #[test]
    fn rpc_uuid_create_and_roundtrip() {
        let mut u = Uuid {
            data1: 0,
            data2: 0,
            data3: 0,
            data4: [0; 8],
        };
        let mut st = -1;
        assert_eq!(unsafe { uuid_is_nil(&u, &mut st) }, 1);
        assert_eq!(unsafe { uuid_create(&mut u) }, 0);
        assert_eq!(unsafe { uuid_is_nil(&u, &mut st) }, 0);
        let mut s: *mut u8 = std::ptr::null_mut();
        assert_eq!(unsafe { uuid_to_string_a(&u, &mut s) }, 0);
        let mut parsed = Uuid {
            data1: 0,
            data2: 0,
            data3: 0,
            data4: [0; 8],
        };
        assert_eq!(unsafe { uuid_from_string_a(s.cast(), &mut parsed) }, 0);
        assert_eq!(unsafe { uuid_equal(&u, &parsed, &mut st) }, 1);
    }

    #[test]
    fn offline_wsa_thunks_reject_connections() {
        let mut wsa = [0u8; 408];
        assert_eq!(unsafe { wsa_startup(0x0202, wsa.as_mut_ptr()) }, 0);
        let sock = unsafe { wsa_socket(2, 1, 6) };
        assert_eq!(unsafe { wsa_connect(sock, std::ptr::null(), 0) }, -1);
        assert_eq!(unsafe { wsa_get_last_error() }, WSAEHOSTUNREACH);
        assert_eq!(unsafe { wsa_closesocket(sock) }, 0);
    }

    #[test]
    fn parses_strata_report_cores_with_bounds() {
        assert_eq!(parse_report_cores("8"), Some(8));
        assert_eq!(parse_report_cores(" 14 "), Some(14));
        assert_eq!(parse_report_cores("128"), Some(64));
        assert_eq!(parse_report_cores("0"), None);
        assert_eq!(parse_report_cores("abc"), None);
    }

    #[test]
    fn xcurl_offline_thunks_resolve_and_fail_cleanly() {
        assert!(resolve_os_hle("xcurl.dll", "curl_easy_init").is_some());
        assert!(resolve_os_hle("xcurl.dll", "curl_easy_perform").is_some());
        assert!(resolve_os_hle("xcurl.dll", "curl_multi_perform").is_some());
        let h = unsafe { xcurl_alloc_handle() };
        assert!(!h.is_null());
        assert_eq!(
            unsafe { xcurl_perform_offline(h) },
            CURLE_COULDNT_RESOLVE_HOST
        );
        let mut running = 7;
        assert_eq!(unsafe { xcurl_multi_perform(h, &mut running) }, CURLE_OK);
        assert_eq!(running, 0);
        let mut msgs = 3;
        assert!(unsafe { xcurl_multi_info_read(h, &mut msgs) }.is_null());
        assert_eq!(msgs, 0);
    }

    #[test]
    fn psm_lifecycle_register_notify_and_unregister() {
        use std::sync::atomic::AtomicU32;

        unsafe extern "system" fn on_event(flag: u8, ctx: *mut c_void) {
            let counter = unsafe { &*(ctx as *const AtomicU32) };
            counter.fetch_add(1 + u32::from(flag), Ordering::SeqCst);
        }

        let hits = AtomicU32::new(0);
        let mut handle: *mut c_void = std::ptr::null_mut();

        // Invalid args rejected
        assert_eq!(
            unsafe { plm_register_app_state(None, std::ptr::null_mut(), &mut handle) },
            ERROR_INVALID_PARAMETER
        );
        assert_eq!(
            unsafe {
                plm_register_app_state(Some(on_event), std::ptr::null_mut(), std::ptr::null_mut())
            },
            ERROR_INVALID_PARAMETER
        );

        assert_eq!(
            unsafe {
                plm_register_app_constrained(
                    Some(on_event),
                    (&hits as *const AtomicU32).cast_mut().cast(),
                    &mut handle,
                )
            },
            S_OK
        );
        assert!(!handle.is_null());

        notify_app_constrained(true);
        assert_eq!(hits.load(Ordering::SeqCst), 2);

        unsafe { plm_unregister_app_constrained(handle) };
        notify_app_constrained(false);
        assert_eq!(hits.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn psm_unregister_waits_for_in_flight_callback_on_other_thread() {
        use std::sync::atomic::AtomicBool;
        use std::sync::{Arc, Barrier};
        use std::time::Duration;

        struct Ctx {
            entered: Barrier,
            finished: AtomicBool,
        }

        unsafe extern "system" fn slow_cb(_flag: u8, raw: *mut c_void) {
            let ctx = unsafe { &*(raw as *const Ctx) };
            ctx.entered.wait();
            std::thread::sleep(Duration::from_millis(40));
            ctx.finished.store(true, Ordering::SeqCst);
        }

        let list = Arc::new(PsmNotifications::new());
        let ctx = Arc::new(Ctx {
            entered: Barrier::new(2),
            finished: AtomicBool::new(false),
        });
        let mut handle: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            list.register(
                Some(slow_cb),
                Arc::as_ptr(&ctx).cast_mut().cast(),
                &mut handle
            ),
            S_OK
        );

        let list_t = Arc::clone(&list);
        let notifier = std::thread::spawn(move || {
            list_t.notify(1);
        });

        // Wait until the callback is actively running on `notifier`.
        ctx.entered.wait();
        // `unregister` must block until `slow_cb` completes.
        list.unregister(handle);
        assert!(
            ctx.finished.load(Ordering::SeqCst),
            "unregister returned while callback was still in flight"
        );
        notifier.join().unwrap();
    }

    #[test]
    fn uuid_from_string_w_parses_standard_guid_and_resolves() {
        assert!(resolve_os_hle("rpcrt4.dll", "UuidFromStringW").is_some());
        let wide: Vec<u16> = "12345678-9abc-def0-1122-334455667788\0"
            .encode_utf16()
            .collect();
        let mut out = Uuid {
            data1: 0,
            data2: 0,
            data3: 0,
            data4: [0; 8],
        };
        assert_eq!(unsafe { uuid_from_string_w(wide.as_ptr(), &mut out) }, 0);
        assert_eq!(out.data1, 0x1234_5678);
        assert_eq!(out.data2, 0x9abc);
        assert_eq!(out.data3, 0xdef0);
        assert_eq!(out.data4, [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
    }
}
