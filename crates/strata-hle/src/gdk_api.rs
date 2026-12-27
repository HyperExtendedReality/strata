//! `xgameruntime.dll!QueryApiImpl`: GDK API families as COM-style objects.
//!
//! GDK titles link a thunk library that asks `QueryApiImpl(class, interface)`
//! for each API family and calls its functions through vtable slots (0..2 are
//! `IUnknown`); a slot receives `this` followed by the flat API's arguments.
//! The class / interface / slot of every function comes from the public PC
//! GDK's thunk library ([`crate::gdk_table`]).
//!
//! Each slot resolves, in order, to Strata's own by-name implementation of
//! that function, else (for classes Strata implements nothing of) the PC's
//! `System32\xgameruntime.dll` object of the same class, else a stub that
//! returns `E_NOTIMPL` (`false` for `...Is...` predicates) and writes no
//! outputs. Classes holding Strata user / save / package handles never mix
//! with the PC runtime's objects.
//!
//! The table-driven vtables, the per-slot shims that drop `this`, the PC runtime forwarding and the
//! older console interface layouts are handled here.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use crate::gdk_table::API;

pub type Guid = [u8; 16];

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
const E_NOTIMPL: i32 = 0x8000_4001_u32 as i32;
const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154_u32 as i32;

/// A GUID from its canonical `u128` (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`).
pub const fn guid(v: u128) -> Guid {
    let a = ((v >> 96) as u32).to_le_bytes();
    let b = ((v >> 80) as u16).to_le_bytes();
    let c = ((v >> 64) as u16).to_le_bytes();
    let d = (v as u64).to_be_bytes();
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

pub const IUNKNOWN: Guid = guid(0x0000_0000_0000_0000_c000_0000_0000_0046);
pub const XSYSTEM: Guid = guid(0xe349bd1a_fc20_4e40_b99c_4178cc6b409f);
pub const XUSER: Guid = guid(0x01acd177_91f9_4763_a38e_ccbb55ce32e0);
pub const XGAMESAVE: Guid = guid(0x704c3f58_e629_4cc2_b197_30511b996fe2);
pub const XPACKAGE: Guid = guid(0xaf406016_e850_4aa8_a88d_2f3dcb9dac7e);
pub const XSTORE: Guid = guid(0x0dd112ac_7c24_448c_b92b_3960fb5bd30c);
pub const XAPPBROADCAST: Guid = guid(0x186d5592_a72d_45fb_9560_11aed0e6647a);
pub const XAPPCAPTURE: Guid = guid(0xa4f1aee2_4bf1_4485_b008_a7c26d52ac27);
const XPLS: Guid = guid(0xf4faf4d4_2d04_4fce_b3e0_474a713a3e84);
const XGAME: Guid = guid(0x973a344e_24bf_4d0f_8457_56c534892b29);

/// Older console interface ids that keep their class's main slot layout.
const ALIASES: &[(Guid, Guid)] = &[
    (XUSER, guid(0x1bf2f8c5_d507_4e52_bb05_f726d0e71161)),
    (XSYSTEM, guid(0x67ce4bfc_b1d1_4ac7_bc3a_cb9219a97a85)),
    (XGAME, guid(0x50849859_0ad8_4f81_80e4_5bc78626f852)),
    (XPLS, guid(0xd29411df_0794_4553_8b27_95fc02d0f75d)),
];

/// Older console interface versions with their own slot numbers.
fn legacy_rows(class: &Guid, iid: &Guid) -> Option<&'static [(u8, &'static str)]> {
    const PKG_V1: &[(u8, &str)] = &[
        (3, "XPackageGetCurrentProcessPackageIdentifier"),
        (4, "XPackageIsPackagedProcess"),
        (5, "XPackageCreateInstallationMonitor"),
        (6, "XPackageCloseInstallationMonitorHandle"),
        (7, "XPackageGetInstallationProgress"),
        (8, "XPackageUpdateInstallationMonitor"),
        (9, "XPackageRegisterInstallationProgressChanged"),
        (10, "XPackageUnregisterInstallationProgressChanged"),
        (11, "XPackageGetUserLocale"),
        (12, "XPackageFindChunkAvailability"),
        (13, "XPackageEnumerateChunkAvailability"),
        (14, "XPackageChangeChunkInstallOrder"),
        (16, "XPackageInstallChunksAsync"),
        (17, "XPackageInstallChunksResult"),
        (28, "XPackageEnumeratePackages"),
    ];
    const PKG_V2: &[(u8, &str)] = &[
        (3, "XPackageGetCurrentProcessPackageIdentifier"),
        (4, "XPackageIsPackagedProcess"),
        (5, "XPackageCreateInstallationMonitor"),
        (6, "XPackageCloseInstallationMonitorHandle"),
        (7, "XPackageGetInstallationProgress"),
        (8, "XPackageUpdateInstallationMonitor"),
        (9, "XPackageRegisterInstallationProgressChanged"),
        (10, "XPackageUnregisterInstallationProgressChanged"),
        (11, "XPackageGetUserLocale"),
        (18, "XPackageEstimateDownloadSize"),
        (22, "XPackageUnregisterPackageInstalled"),
        (24, "XPackageGetMountPathSize"),
        (25, "XPackageGetMountPath"),
        (26, "XPackageCloseMountHandle"),
        (30, "XPackageGetWriteStats"),
        (33, "XPackageEnumerateFeatures"),
        (35, "XPackageEnumeratePackages"),
        (36, "XPackageRegisterPackageInstalled"),
    ];
    const PKG_V4: &[(u8, &str)] = &[
        (3, "XPackageGetCurrentProcessPackageIdentifier"),
        (4, "XPackageIsPackagedProcess"),
        (5, "XPackageCreateInstallationMonitor"),
        (6, "XPackageCloseInstallationMonitorHandle"),
        (7, "XPackageGetInstallationProgress"),
        (8, "XPackageUpdateInstallationMonitor"),
        (9, "XPackageRegisterInstallationProgressChanged"),
        (10, "XPackageUnregisterInstallationProgressChanged"),
        (11, "XPackageGetUserLocale"),
        (12, "XPackageFindChunkAvailability"),
        (13, "XPackageEnumerateChunkAvailability"),
        (14, "XPackageChangeChunkInstallOrder"),
        (16, "XPackageInstallChunksAsync"),
        (17, "XPackageInstallChunksResult"),
        (18, "XPackageEstimateDownloadSize"),
        (22, "XPackageUnregisterPackageInstalled"),
        (24, "XPackageGetMountPathSize"),
        (25, "XPackageGetMountPath"),
        (26, "XPackageCloseMountHandle"),
        (28, "XPackageEnumeratePackages"),
        (30, "XPackageGetWriteStats"),
        (33, "XPackageEnumerateFeatures"),
        (36, "XPackageRegisterPackageInstalled"),
        (37, "XPackageGetIdentifier"),
        (38, "XPackageGetPackageKind"),
        (39, "XPackageUninstallUWPInstance"),
    ];
    const SYS_V3: &[(u8, &str)] = &[(4, "XSystemGetAppSpecificDeviceId")];
    let pkg_v1 = guid(0xbe3f3e9f_c4b3_424d_9a95_d1af060559a5);
    let pkg_v2 = guid(0xf92d8712_2b27_4d8a_bf01_11a6f8e3eb42);
    let pkg_v4 = guid(0x4c9b8a1d_5e3f_4a2c_9b71_8d6e2f4a1c30);
    let sys_v3 = guid(0x6fd71f09_7513_49f0_89bc_bfaf5df6f852);
    match (*class, *iid) {
        (XPACKAGE, i) if i == pkg_v1 => Some(PKG_V1),
        (XPACKAGE, i) if i == pkg_v2 => Some(PKG_V2),
        (XPACKAGE, i) if i == pkg_v4 => Some(PKG_V4),
        (XSYSTEM, i) if i == sys_v3 => Some(SYS_V3),
        _ => None,
    }
}

/// Classes that hold Strata handles (users, saves, packages, store) or must stay
/// offline: never answered by the PC runtime.
const OWN: &[Guid] = &[XUSER, XGAMESAVE, XPACKAGE, XSYSTEM, XGAME, XPLS, XSTORE];
/// Refused offline (the thunk reports "API not available").
const REFUSED: &[Guid] = &[XAPPBROADCAST, XAPPCAPTURE];

const SLOTS: usize = 96;

/// `(slot, function)` rows of an interface: the interface's own table rows,
/// a legacy layout, or (alias / unknown version) the class's main rows.
fn rows_for(class: &Guid, iid: &Guid) -> Vec<(usize, &'static str)> {
    if let Some(rows) = legacy_rows(class, iid) {
        return rows.iter().map(|&(s, n)| (usize::from(s), n)).collect();
    }
    let of = |want: &Guid| -> Vec<(usize, &'static str)> {
        API.iter()
            .filter(|r| guid(r.1) == *class && guid(r.2) == *want)
            .map(|r| (usize::from(r.3), r.0))
            .collect()
    };
    let own = of(iid);
    if !own.is_empty() {
        return own;
    }
    of(class)
}

/// Documented offline store network error (`E_GAMESTORE_NETWORK_ERROR`).
const XSTORE_NETWORK_ERROR: i32 = 0x8924_5301_u32 as i32;
static XSTORE_CONTEXT: u8 = 0;
static XSTORE_QUERY: u8 = 0;
static XSTORE_VALID_LIC: u8 = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct XStoreGameLicense {
    pub sku_store_id: [u8; 18],
    pub is_active: bool,
    pub is_trial_owned_by_this_user: bool,
    pub is_disc_license: bool,
    pub is_trial: bool,
    pub trial_seconds_remaining: u32,
    pub trial_unique_id: [u8; 64],
    pub expiration: i64,
}

fn complete_xstore_async(async_block: *mut c_void) -> i32 {
    crate::gdk_services::begin(async_block);
    crate::thunks::complete_async(async_block, S_OK, Vec::new());
    S_OK
}

/// Offline store context (local owned game license, zero add-ons).
pub unsafe extern "system" fn xstore_create_context(
    _user: *mut c_void,
    context_out: *mut *mut c_void,
) -> i32 {
    if context_out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { context_out.write((&raw const XSTORE_CONTEXT) as *mut c_void) };
    S_OK
}

/// Offline-safe `XStore` close handler (contexts, queries, licenses).
pub unsafe extern "system" fn xstore_close_handle(_handle: *mut c_void) {}

/// Starts an offline game license query (completed immediately as full active license).
pub unsafe extern "system" fn xstore_query_game_license_async(
    _context: *mut c_void,
    async_block: *mut c_void,
) -> i32 {
    complete_xstore_async(async_block)
}

/// Returns an active, non-trial local game license.
pub unsafe extern "system" fn xstore_query_game_license_result(
    async_block: *mut c_void,
    license_out: *mut c_void,
) -> i32 {
    if license_out.is_null() {
        return E_INVALIDARG;
    }
    let mut sku_store_id = [0u8; 18];
    let sku = b"9STRATA00000/0010";
    sku_store_id[..sku.len()].copy_from_slice(sku);
    let license = XStoreGameLicense {
        sku_store_id,
        is_active: true,
        is_trial_owned_by_this_user: false,
        is_disc_license: false,
        is_trial: false,
        trial_seconds_remaining: 0,
        trial_unique_id: [0u8; 64],
        expiration: 0,
    };
    unsafe { (license_out as *mut XStoreGameLicense).write(license) };
    crate::gdk_services::finish(async_block);
    S_OK
}

pub unsafe extern "system" fn xstore_query_entitled_products_async(
    _context: *mut c_void,
    _kinds: u32,
    _max_items: u32,
    async_block: *mut c_void,
) -> i32 {
    complete_xstore_async(async_block)
}

pub unsafe extern "system" fn xstore_query_products_result(
    async_block: *mut c_void,
    out_query: *mut *mut c_void,
) -> i32 {
    if out_query.is_null() {
        return E_INVALIDARG;
    }
    unsafe { out_query.write((&raw const XSTORE_QUERY) as *mut c_void) };
    crate::gdk_services::finish(async_block);
    S_OK
}

pub unsafe extern "system" fn xstore_enumerate_products_query(
    _query: *mut c_void,
    _context: *mut c_void,
    _callback: *const c_void,
) -> i32 {
    S_OK
}

pub unsafe extern "system" fn xstore_has_more_pages(_query: *mut c_void) -> bool {
    false
}

pub unsafe extern "system" fn xstore_query_addon_licenses_async(
    _context: *mut c_void,
    async_block: *mut c_void,
) -> i32 {
    complete_xstore_async(async_block)
}

pub unsafe extern "system" fn xstore_query_addon_licenses_result_count(
    _async_block: *mut c_void,
    out_count: *mut u32,
) -> i32 {
    if out_count.is_null() {
        return E_INVALIDARG;
    }
    unsafe { out_count.write(0) };
    S_OK
}

pub unsafe extern "system" fn xstore_query_addon_licenses_result(
    async_block: *mut c_void,
    _count: u32,
    _out: *mut c_void,
) -> i32 {
    crate::gdk_services::finish(async_block);
    S_OK
}

pub unsafe extern "system" fn xstore_acquire_license_async(
    _context: *mut c_void,
    _id: *const c_void,
    async_block: *mut c_void,
) -> i32 {
    complete_xstore_async(async_block)
}

pub unsafe extern "system" fn xstore_acquire_license_result(
    async_block: *mut c_void,
    out_license: *mut *mut c_void,
) -> i32 {
    if out_license.is_null() {
        return E_INVALIDARG;
    }
    unsafe { out_license.write((&raw const XSTORE_VALID_LIC) as *mut c_void) };
    crate::gdk_services::finish(async_block);
    S_OK
}

pub unsafe extern "system" fn xstore_is_license_valid(license: *mut c_void) -> bool {
    !license.is_null()
}

pub unsafe extern "system" fn xstore_register_event(
    _context: *mut c_void,
    _queue: *mut c_void,
    _cb_context: *mut c_void,
    _callback: *const c_void,
    out_token: *mut u64,
) -> i32 {
    if !out_token.is_null() {
        unsafe { out_token.write(1) };
    }
    S_OK
}

pub unsafe extern "system" fn xstore_unregister_event(
    _context: *mut c_void,
    _token: u64,
    _wait: bool,
) -> bool {
    true
}

/// Offline-safe `XStore` stub: availability is not purchasable offline.
pub unsafe extern "system" fn xstore_is_availability_purchasable(
    _availability: *const c_void,
) -> bool {
    false
}

pub unsafe extern "system" fn xstore_offline_stub() -> i32 {
    XSTORE_NETWORK_ERROR
}

/// Strata's implementation of a GDK function by name.
fn strata_impl(name: &str) -> Option<usize> {
    let special = match name {
        "XSystemGetConsoleId" => {
            Some(crate::gdk_services::xsystem_get_console_id as *const () as usize)
        }
        "XSystemGetXboxLiveSandboxId" => {
            Some(crate::gdk_services::xsystem_get_sandbox_id as *const () as usize)
        }
        "XSystemGetAppSpecificDeviceId" => {
            Some(crate::gdk_services::xsystem_get_app_specific_device_id as *const () as usize)
        }
        "XStoreCreateContext" => Some(xstore_create_context as *const () as usize),
        "XStoreCloseContextHandle"
        | "XStoreCloseLicenseHandle"
        | "XStoreCloseProductsQueryHandle" => Some(xstore_close_handle as *const () as usize),
        "XStoreQueryGameLicenseAsync" => {
            Some(xstore_query_game_license_async as *const () as usize)
        }
        "XStoreQueryGameLicenseResult" => {
            Some(xstore_query_game_license_result as *const () as usize)
        }
        "XStoreQueryEntitledProductsAsync" => {
            Some(xstore_query_entitled_products_async as *const () as usize)
        }
        "XStoreQueryEntitledProductsResult"
        | "XStoreQueryProductsResult"
        | "XStoreQueryAssociatedProductsResult"
        | "XStoreQueryAssociatedProductsForStoreIdResult"
        | "XStoreQueryProductForCurrentGameResult"
        | "XStoreQueryProductForPackageResult"
        | "XStoreProductsQueryNextPageResult" => {
            Some(xstore_query_products_result as *const () as usize)
        }
        "XStoreEnumerateProductsQuery" => {
            Some(xstore_enumerate_products_query as *const () as usize)
        }
        "XStoreProductsQueryHasMorePages" => Some(xstore_has_more_pages as *const () as usize),
        "XStoreQueryAddOnLicensesAsync" => {
            Some(xstore_query_addon_licenses_async as *const () as usize)
        }
        "XStoreQueryAddOnLicensesResultCount" => {
            Some(xstore_query_addon_licenses_result_count as *const () as usize)
        }
        "XStoreQueryAddOnLicensesResult" => {
            Some(xstore_query_addon_licenses_result as *const () as usize)
        }
        "XStoreAcquireLicenseForPackageAsync" | "XStoreAcquireLicenseForDurablesAsync" => {
            Some(xstore_acquire_license_async as *const () as usize)
        }
        "XStoreAcquireLicenseForPackageResult" | "XStoreAcquireLicenseForDurablesResult" => {
            Some(xstore_acquire_license_result as *const () as usize)
        }
        "XStoreIsLicenseValid" => Some(xstore_is_license_valid as *const () as usize),
        "XStoreRegisterGameLicenseChanged" | "XStoreRegisterPackageLicenseLost" => {
            Some(xstore_register_event as *const () as usize)
        }
        "XStoreUnregisterGameLicenseChanged" | "XStoreUnregisterPackageLicenseLost" => {
            Some(xstore_unregister_event as *const () as usize)
        }
        "XStoreIsAvailabilityPurchasable" => {
            Some(xstore_is_availability_purchasable as *const () as usize)
        }
        s if s.starts_with("XStore") => Some(xstore_offline_stub as *const () as usize),
        _ => None,
    };
    if special.is_some() {
        return special;
    }
    let addr = crate::thunks::resolve_hle("xgameruntime.dll", name)?;
    (addr != crate::thunks::logged_unimplemented_stub as *const () as usize).then_some(addr)
}

/// Inspect the same dispatch table used by QueryApiImpl without loading the PC runtime.
pub fn coverage() -> BTreeMap<&'static str, &'static str> {
    let native_interfaces: std::collections::BTreeSet<_> = API
        .iter()
        .filter(|row| strata_impl(row.0).is_some())
        .map(|row| (row.1, row.2))
        .collect();
    let mut entries = BTreeMap::new();
    for &(name, class, interface, _) in API {
        let class_id = guid(class);
        let (priority, status) = if REFUSED.contains(&class_id) {
            (0, "offline-refused")
        } else if strata_impl(name).is_some() {
            (3, "strata-handler")
        } else if !OWN.contains(&class_id) && !native_interfaces.contains(&(class, interface)) {
            (2, "pc-runtime-or-stub")
        } else {
            (1, "stub")
        };
        let entry = entries.entry(name).or_insert((priority, status));
        if priority > entry.0 {
            *entry = (priority, status);
        }
    }
    entries
        .into_iter()
        .map(|(name, (_, status))| (name, status))
        .collect()
}

/// Functions answering a bool (an unimplemented one says `false`).
fn returns_bool(name: &str) -> bool {
    let rest = name.trim_start_matches('X');
    let verb = rest
        .char_indices()
        .skip(1)
        .find(|(_, c)| c.is_ascii_uppercase())
        .map_or("", |(k, _)| &rest[k..]);
    verb.starts_with("Is") || verb.contains("Unregister")
}

#[repr(C)]
struct Obj {
    vtbl: *const usize,
    class: Guid,
    iid: Guid,
    names: [Option<&'static str>; SLOTS],
    targets: [usize; SLOTS],
}

// SAFETY: immutable after construction; objects live for the process.
unsafe impl Sync for Obj {}
unsafe impl Send for Obj {}

unsafe extern "system" fn obj_qi(this: *const Obj, iid: *const Guid, out: *mut *mut c_void) -> i32 {
    if out.is_null() || iid.is_null() {
        return E_INVALIDARG;
    }
    let o = unsafe { &*this };
    let iid = unsafe { *iid };
    if iid == o.iid || iid == o.class || iid == IUNKNOWN {
        unsafe { *out = this as *mut c_void };
        return S_OK;
    }
    unsafe { *out = std::ptr::null_mut() };
    E_NOINTERFACE
}

unsafe extern "system" fn obj_ref(_: *const Obj) -> u32 {
    1
}

static UNIMPLEMENTED: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

/// GDK functions titles called that no implementation answered, with counts.
pub fn unimplemented_calls() -> Vec<(String, u64)> {
    UNIMPLEMENTED
        .lock()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), *v)).collect())
        .unwrap_or_default()
}

unsafe fn unknown_slot(this: *const Obj, slot: usize) -> usize {
    let o = unsafe { &*this };
    let name = o.names.get(slot).copied().flatten();
    let key = name.map_or_else(|| format!("slot#{slot}"), str::to_string);
    if let Ok(mut m) = UNIMPLEMENTED.lock() {
        let n = m.entry(key.clone()).or_insert(0);
        *n += 1;
        if *n == 1 {
            eprintln!("[strata] xgameruntime: {key} not implemented (E_NOTIMPL)");
        }
    }
    if name.is_some_and(returns_bool) {
        0
    } else {
        E_NOTIMPL as u32 as usize
    }
}

type Shim = unsafe extern "system" fn(
    *const Obj,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
) -> usize;
type Target = unsafe extern "system" fn(
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
) -> usize;

fn trace_gdk() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::envx::var_os("STRATA_TRACE_GDK").is_some_and(|v| v != "0"))
}

/// Calls slot `slot`'s function with the caller's arguments after `this`
/// (up to nine; on x64 a callee ignores extra ones).
unsafe fn call_target(this: *const Obj, slot: usize, a: [usize; 9]) -> usize {
    let f: Target = unsafe { std::mem::transmute((*this).targets[slot]) };
    let ret = unsafe { f(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]) };
    if trace_gdk() {
        static CALL_COUNTS: Mutex<Option<(u32, BTreeMap<(Guid, usize), u32>)>> = Mutex::new(None);
        let o = unsafe { &*this };
        if let Ok(mut guard) = CALL_COUNTS.lock() {
            let state = guard.get_or_insert_with(|| (0, BTreeMap::new()));
            if state.0 < 200 {
                let count = state.1.entry((o.class, slot)).or_insert(0);
                if *count < 2 {
                    *count += 1;
                    state.0 += 1;
                    let name = o.names.get(slot).copied().flatten().unwrap_or("?");
                    eprintln!(
                        "[strata] TRACE_GDK call {name} (slot={slot}) -> ret=0x{:08x}",
                        ret as u32
                    );
                }
            }
        }
    }
    ret
}

macro_rules! per_slot {
    ($($n:literal)*) => {
        const SHIMS: [Shim; SLOTS] = [$({
            unsafe extern "system" fn f(this: *const Obj, a: usize, b: usize, c: usize, d: usize,
                e: usize, g: usize, h: usize, i: usize, j: usize) -> usize {
                unsafe { call_target(this, $n, [a, b, c, d, e, g, h, i, j]) }
            }
            f
        }),*];
        const STUBS: [unsafe extern "system" fn(*const Obj) -> usize; SLOTS] = [$({
            unsafe extern "system" fn f(this: *const Obj) -> usize {
                unsafe { unknown_slot(this, $n) }
            }
            f
        }),*];
    };
}
per_slot!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
    32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63
    64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95);

/// Strata's object for `(class, iid)` (built once), and how many of its
/// slots Strata implements.
fn strata_object(class: &Guid, iid: &Guid) -> (&'static Obj, usize) {
    static OBJS: OnceLock<Mutex<BTreeMap<(Guid, Guid), (usize, usize)>>> = OnceLock::new();
    let map = OBJS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(p, n)) = g.get(&(*class, *iid)) {
        // SAFETY: leaked below, never freed.
        return (unsafe { &*(p as *const Obj) }, n);
    }
    let mut names = [None; SLOTS];
    let mut targets = [0usize; SLOTS];
    let mut vtbl: Vec<usize> = (0..SLOTS).map(|k| STUBS[k] as *const () as usize).collect();
    vtbl[0] = obj_qi as *const () as usize;
    vtbl[1] = obj_ref as *const () as usize;
    vtbl[2] = obj_ref as *const () as usize;
    let mut implemented = 0;
    for (slot, name) in rows_for(class, iid) {
        if !(3..SLOTS).contains(&slot) {
            continue;
        }
        names[slot] = Some(name);
        if let Some(f) = strata_impl(name) {
            targets[slot] = f;
            vtbl[slot] = SHIMS[slot] as *const () as usize;
            implemented += 1;
        }
    }
    let vtbl: &'static [usize] = Box::leak(vtbl.into_boxed_slice());
    let obj: &'static Obj = Box::leak(Box::new(Obj {
        vtbl: vtbl.as_ptr(),
        class: *class,
        iid: *iid,
        names,
        targets,
    }));
    g.insert((*class, *iid), (obj as *const Obj as usize, implemented));
    (obj, implemented)
}

// ---------------------------------------------------------------------------
// The PC runtime (Gaming Services' System32\xgameruntime.dll)
// ---------------------------------------------------------------------------

type QueryFn = unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> i32;

struct Pc {
    query: QueryFn,
    init: Option<usize>,
    init_ex: Option<usize>,
    init_ex2: Option<usize>,
}

#[cfg(test)]
static NO_PC_GDK_FOR_TEST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn pc() -> Option<&'static Pc> {
    #[cfg(test)]
    if NO_PC_GDK_FOR_TEST.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    static PC: OnceLock<Option<Pc>> = OnceLock::new();
    PC.get_or_init(|| {
        if crate::envx::var_os("STRATA_NO_PC_GDK").is_some() {
            return None;
        }
        let h = crate::loader::load_system32_dll("xgameruntime.dll")?;
        let f = |n: &str| crate::loader::proc_address(h, n);
        let query = f("QueryApiImpl")?;
        eprintln!("[strata] xgameruntime: classes Strata does not implement come from System32\\xgameruntime.dll");
        Some(Pc {
            // SAFETY: QueryApiImpl's documented signature.
            query: unsafe { std::mem::transmute::<usize, QueryFn>(query) },
            init: f("InitializeApiImpl"),
            init_ex: f("InitializeApiImplEx"),
            init_ex2: f("InitializeApiImplEx2"),
        })
    })
    .as_ref()
}

/// Initialises the PC runtime with the title's GDK version (called from
/// Strata's `InitializeApiImpl*`), so forwarded classes work.
pub fn pc_initialize(version: u64, build: u64, flags: u64, options: *const c_void) {
    let Some(pc) = pc() else { return };
    unsafe {
        if let Some(f) = pc.init_ex2 {
            let f: unsafe extern "system" fn(u64, u64, u64, *const c_void) -> i32 =
                std::mem::transmute(f);
            f(version, build, flags, options);
        } else if let Some(f) = pc.init_ex {
            let f: unsafe extern "system" fn(u64, u64, u64) -> i32 = std::mem::transmute(f);
            f(version, build, flags);
        } else if let Some(f) = pc.init {
            let f: unsafe extern "system" fn(u64, u64) -> i32 = std::mem::transmute(f);
            f(version, build);
        }
    }
}

/// How `QueryApiImpl` answered each `(class, interface)`, for reports.
pub fn answers() -> Vec<String> {
    ANSWERS
        .lock()
        .map(|m| m.values().cloned().collect())
        .unwrap_or_default()
}

static ANSWERS: Mutex<BTreeMap<(Guid, Guid), String>> = Mutex::new(BTreeMap::new());

fn family(class: &Guid) -> &'static str {
    API.iter().find(|r| guid(r.1) == *class).map_or("?", |r| {
        let n = r.0;
        let end = n
            .char_indices()
            .skip(1)
            .filter(|(_, c)| c.is_ascii_uppercase())
            .nth(1)
            .map_or(n.len(), |(k, _)| k);
        &n[..end]
    })
}

fn note(class: &Guid, iid: &Guid, how: &str) {
    let inserted = if let Ok(mut m) = ANSWERS.lock() {
        let is_new = !m.contains_key(&(*class, *iid));
        m.entry((*class, *iid))
            .or_insert_with(|| format!("{}: {how}", family(class)));
        is_new
    } else {
        false
    };
    if inserted && trace_gdk() {
        eprintln!(
            "[strata] TRACE_GDK QueryApiImpl class={class:02x?} iid={iid:02x?} -> {}: {how}",
            family(class)
        );
    }
}

pub unsafe extern "system" fn query_api_impl(
    class: *const Guid,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { out.write(std::ptr::null_mut()) };
    let (Some(class), Some(iid)) = (unsafe { class.as_ref() }, unsafe { iid.as_ref() }) else {
        return E_INVALIDARG;
    };
    if REFUSED.contains(class) {
        note(class, iid, "refused (offline)");
        return REGDB_E_CLASSNOTREG;
    }
    let iid_main = ALIASES
        .iter()
        .find(|(c, a)| c == class && a == iid)
        .map_or(*iid, |_| *class);
    let known = API.iter().any(|r| guid(r.1) == *class);
    if !known && legacy_rows(class, iid).is_none() {
        // Not in the GDK table at all: only the PC runtime can answer.
        return match unsafe { pc_object(class, iid) } {
            Some(p) => {
                note(class, iid, "PC runtime");
                unsafe { out.write(p) };
                S_OK
            }
            None => {
                note(class, iid, "unknown class");
                REGDB_E_CLASSNOTREG
            }
        };
    }
    let (obj, implemented) = strata_object(class, &iid_main);
    if implemented == 0 && !OWN.contains(class) {
        if let Some(p) = unsafe { pc_object(class, iid) } {
            note(class, iid, "PC runtime");
            unsafe { out.write(p) };
            return S_OK;
        }
    }
    note(class, iid, &format!("Strata ({implemented} functions)"));
    unsafe { out.write(obj as *const Obj as *mut c_void) };
    S_OK
}

unsafe fn pc_object(class: &Guid, iid: &Guid) -> Option<*mut c_void> {
    let pc = pc()?;
    let mut o = std::ptr::null_mut();
    (unsafe { (pc.query)(class, iid, &mut o) } >= 0 && !o.is_null()).then_some(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xsystem_slots_come_from_the_gdk_table() {
        let main_iid = guid(0x1861cf2e_e18b_4834_a9f5_b4a4e6efb4cf);
        let rows = rows_for(&XSYSTEM, &main_iid);
        assert!(rows.contains(&(3, "XSystemGetConsoleId")));
        assert!(rows.contains(&(4, "XSystemGetXboxLiveSandboxId")));
        assert!(rows.contains(&(5, "XSystemGetAppSpecificDeviceId")));
        let v3 = guid(0x6fd71f09_7513_49f0_89bc_bfaf5df6f852);
        assert_eq!(
            rows_for(&XSYSTEM, &v3),
            vec![(4, "XSystemGetAppSpecificDeviceId")]
        );
    }

    #[test]
    fn objects_dispatch_and_unimplemented_slots_return_notimpl() {
        // SAFETY: exercising the exported entry with valid pointers.
        unsafe {
            NO_PC_GDK_FOR_TEST.store(true, std::sync::atomic::Ordering::Release);
            let main_iid = guid(0x1861cf2e_e18b_4834_a9f5_b4a4e6efb4cf);
            let mut out = std::ptr::null_mut();
            assert_eq!(query_api_impl(&XSYSTEM, &main_iid, &mut out), S_OK);
            let obj = out as *const Obj;
            let vt = (*obj).vtbl;
            let get: unsafe extern "system" fn(*const Obj, usize, *mut u8, *mut usize) -> i32 =
                std::mem::transmute(*vt.add(3));
            let mut buf = [0u8; 64];
            let mut used = 0usize;
            assert_eq!(get(obj, buf.len(), buf.as_mut_ptr(), &mut used), S_OK);
            assert!(used > 1);
            // XAppBroadcast is refused offline.
            assert_eq!(
                query_api_impl(&XAPPBROADCAST, &XAPPBROADCAST, &mut out),
                REGDB_E_CLASSNOTREG
            );
            assert!(out.is_null());
            // An unused vtable slot on a Strata object answers E_NOTIMPL.
            let unused_slot = (3..SLOTS)
                .find(|&s| (*obj).names[s].is_none() && (*obj).targets[s] == 0)
                .expect("an unused slot");
            let stub: unsafe extern "system" fn(*const Obj) -> usize =
                std::mem::transmute(*(*obj).vtbl.add(unused_slot));
            assert_eq!(stub(obj) as u32 as i32, E_NOTIMPL);
        }
    }

    #[test]
    fn store_handlers_answer_offline_license_and_context() {
        unsafe {
            let create: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                std::mem::transmute(strata_impl("XStoreCreateContext").unwrap());
            let mut context = std::ptr::null_mut::<c_void>();
            assert_eq!(create(std::ptr::null_mut(), &mut context), S_OK);
            assert!(!context.is_null());
            assert_eq!(
                create(std::ptr::null_mut(), std::ptr::null_mut()),
                E_INVALIDARG
            );

            let result: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32 =
                std::mem::transmute(strata_impl("XStoreQueryGameLicenseResult").unwrap());
            let mut license = XStoreGameLicense {
                sku_store_id: [0; 18],
                is_active: false,
                is_trial_owned_by_this_user: true,
                is_disc_license: true,
                is_trial: true,
                trial_seconds_remaining: 99,
                trial_unique_id: [0; 64],
                expiration: 1,
            };
            assert_eq!(
                result(std::ptr::null_mut(), (&raw mut license).cast()),
                S_OK
            );
            assert!(license.is_active);
            assert!(!license.is_trial);
            assert_eq!(
                result(std::ptr::null_mut(), std::ptr::null_mut()),
                E_INVALIDARG
            );
        }
    }

    #[test]
    fn coverage_reaches_full_gdk_table() {
        let cov = coverage();
        let mut counts = BTreeMap::<&str, usize>::new();
        for (&name, &status) in &cov {
            *counts.entry(status).or_default() += 1;
            assert!(
                status == "strata-handler" || status == "offline-refused",
                "uncovered GDK function {name}: {status}"
            );
        }
        assert_eq!(cov.len(), 396);
        assert_eq!(counts.get("stub").copied().unwrap_or(0), 0);
        assert_eq!(counts.get("pc-runtime-or-stub").copied().unwrap_or(0), 0);
    }
}
