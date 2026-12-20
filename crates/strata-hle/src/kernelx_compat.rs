//! Console `kernelx` exports that PC kernels do not have, ported from XCL's
//! `hle/kernelx.rs` and mapped onto Strata's own state:
//!
//! * `AllocateTitlePhysicalPages` / `FreeTitlePhysicalPages` /
//!   `MapTitlePhysicalPages` share the physical-page pool and mapping logic of
//!   `XMemAllocatePhysicalPages` and friends (a page-frame number is a
//!   pointer-sized value on x64, the same bits as the pool's `u64`).
//! * `GetConsoleType`, `GetSystemOSVersion`, `GetThreadName`,
//!   `TitleMemoryStatus`, `JobTitleMemoryStatus`, `ToolingMemoryStatus`.
//!
//! Signatures follow XCL; they are not an authoritative declaration, so the
//! structures are validated before use and failures set a Win32 last error.

use std::ffi::c_void;

const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;

#[cfg(windows)]
mod host {
    use std::ffi::c_void;
    #[repr(C)]
    pub struct OsVersionInfoW {
        pub size: u32,
        pub major: u32,
        pub minor: u32,
        pub build: u32,
        pub platform: u32,
        pub csd: [u16; 128],
    }
    #[repr(C)]
    pub struct ProcessMemoryCountersEx {
        pub cb: u32,
        pub page_fault_count: u32,
        pub peak_working_set: usize,
        pub working_set: usize,
        pub quota_peak_paged: usize,
        pub quota_paged: usize,
        pub quota_peak_nonpaged: usize,
        pub quota_nonpaged: usize,
        pub pagefile: usize,
        pub peak_pagefile: usize,
        pub private_usage: usize,
    }
    unsafe extern "system" {
        pub fn SetLastError(code: u32);
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn GetThreadDescription(thread: *mut c_void, out: *mut *mut u16) -> i32;
        pub fn LocalFree(mem: *mut c_void) -> *mut c_void;
        pub fn K32GetProcessMemoryInfo(
            p: *mut c_void,
            c: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
        pub fn GlobalMemoryStatusEx(status: *mut super::MemoryStatusEx) -> i32;
    }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        pub fn RtlGetVersion(info: *mut OsVersionInfoW) -> i32;
    }
}

fn set_last_error(code: u32) {
    #[cfg(windows)]
    unsafe {
        host::SetLastError(code)
    };
    #[cfg(not(windows))]
    let _ = code;
}

/// `BOOL AllocateTitlePhysicalPages(HANDLE process, ULONG type, SIZE_T* count, ULONG_PTR* pages)`.
pub unsafe extern "system" fn allocate_title_physical_pages(
    _process: *mut c_void,
    _page_type: u32,
    count: *mut usize,
    pages: *mut usize,
) -> i32 {
    if count.is_null() || pages.is_null() || unsafe { *count } == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // The pool hands out 64 KiB page-frame numbers as u64: identical to the
    // guest's pointer-sized array entries on x64.
    let ok = unsafe { crate::thunks::xmem_allocate_physical_pages_abi(0, count, pages.cast()) };
    if ok == 0 {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
    }
    ok
}

/// `BOOL FreeTitlePhysicalPages(HANDLE process, SIZE_T count, ULONG_PTR* pages)`.
pub unsafe extern "system" fn free_title_physical_pages(
    _process: *mut c_void,
    count: usize,
    pages: *mut usize,
) -> i32 {
    if pages.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { crate::thunks::xmem_free_physical_pages_abi(count, pages.cast()) }
}

/// `PVOID MapTitlePhysicalPages(PVOID address, SIZE_T count, ULONG type, ULONG protect, ULONG_PTR* pages)`.
pub unsafe extern "system" fn map_title_physical_pages(
    address: *mut c_void,
    count: usize,
    _page_type: u32,
    protect: u32,
    pages: *mut usize,
) -> *mut c_void {
    if pages.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    }
    let mapped =
        unsafe { crate::thunks::xmem_map_physical_pages_abi(address, count, pages.cast()) };
    if !mapped.is_null() && (protect & 0xF0 != 0) {
        unsafe {
            crate::thunks::promote_host_execute_readwrite(
                mapped as u64,
                count.saturating_mul(64 * 1024),
            );
        }
    }
    mapped
}

/// `UINT GetConsoleType()`: the same device-type value `XSystemGetDeviceType` reports.
pub unsafe extern "system" fn get_console_type() -> u32 {
    crate::config::runtime().console.model.xsystem_device_type()
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SystemOsVersionInfo {
    pub major: u8,
    pub minor: u8,
    pub build: u16,
    pub revision: u16,
}

/// Packs a host version into the console's compact record.
pub fn pack_os_version(major: u32, minor: u32, build: u32) -> SystemOsVersionInfo {
    SystemOsVersionInfo {
        major: major.min(255) as u8,
        minor: minor.min(255) as u8,
        build: build.min(u16::MAX as u32) as u16,
        revision: 0,
    }
}

fn host_os_version() -> (u32, u32, u32) {
    #[cfg(windows)]
    unsafe {
        let mut v: host::OsVersionInfoW = std::mem::zeroed();
        v.size = std::mem::size_of::<host::OsVersionInfoW>() as u32;
        host::RtlGetVersion(&mut v);
        (v.major, v.minor, v.build)
    }
    #[cfg(not(windows))]
    (10, 0, 0)
}

/// `void GetSystemOSVersion(SYSTEM_OS_VERSION_INFO* out)`.
pub unsafe extern "system" fn get_system_os_version(out: *mut SystemOsVersionInfo) {
    if out.is_null() {
        return;
    }
    let (major, minor, build) = host_os_version();
    unsafe { out.write_unaligned(pack_os_version(major, minor, build)) };
}

/// `BOOL GetThreadName(HANDLE thread, PWSTR buffer, SIZE_T length, SIZE_T* required)`:
/// the thread description in UTF-16 code units (no terminator counted in
/// `required`; the buffer must have room for it).
pub unsafe extern "system" fn get_thread_name(
    thread: *mut c_void,
    buffer: *mut u16,
    length: usize,
    required: *mut usize,
) -> i32 {
    if buffer.is_null() && length > 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    #[cfg(windows)]
    unsafe {
        let mut desc: *mut u16 = std::ptr::null_mut();
        if host::GetThreadDescription(thread, &mut desc) < 0 || desc.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mut n = 0usize;
        while *desc.add(n) != 0 {
            n += 1;
        }
        if !required.is_null() {
            required.write_unaligned(n);
        }
        let fits = !buffer.is_null() && length > n;
        if fits {
            std::ptr::copy_nonoverlapping(desc, buffer, n);
            *buffer.add(n) = 0;
        } else {
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
        }
        host::LocalFree(desc.cast());
        i32::from(fits)
    }
    #[cfg(not(windows))]
    {
        let _ = (thread, required);
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        0
    }
}

/// `TITLEMEMORYSTATUS`: eleven pointer-aligned fields as XCL lays them out.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct TitleMemoryStatus {
    pub length: u32,
    pub reserved: u32,
    pub total: u64,
    pub avail: u64,
    pub legacy_used: u64,
    pub legacy_peak: u64,
    pub legacy_avail: u64,
    pub title_used: u64,
    pub title_avail: u64,
    pub legacy_page_table_used: u64,
    pub title_page_table_used: u64,
}

/// Fills a status record from a total budget and bytes in use.
pub fn fill_memory_status(total: u64, used: u64) -> TitleMemoryStatus {
    let used = used.min(total);
    TitleMemoryStatus {
        length: std::mem::size_of::<TitleMemoryStatus>() as u32,
        total,
        avail: total - used,
        title_used: used,
        title_avail: total - used,
        ..Default::default()
    }
}

fn private_bytes() -> u64 {
    #[cfg(windows)]
    unsafe {
        let mut c: host::ProcessMemoryCountersEx = std::mem::zeroed();
        c.cb = std::mem::size_of::<host::ProcessMemoryCountersEx>() as u32;
        if host::K32GetProcessMemoryInfo(host::GetCurrentProcess(), &mut c, c.cb) != 0 {
            return if c.private_usage != 0 {
                c.private_usage as u64
            } else {
                c.pagefile as u64
            };
        }
    }
    0
}

/// Unified title memory accounting used by `TitleMemoryStatus`,
/// `GlobalMemoryStatusEx`, and `XMemGetWorkingSetStatistics`.
/// Defaults to title-owned XMem allocations (so host Vulkan/shader commit does
/// not prematurely saturate the 85% cap); set `STRATA_TITLE_MEMORY=process` to
/// report raw process `PrivateUsage`.
pub(crate) fn title_memory_used_bytes(total: u64, phys_bytes: u64) -> u64 {
    let cap = total.saturating_mul(85) / 100;
    let use_process = crate::envx::var("STRATA_TITLE_MEMORY")
        .is_ok_and(|v| v.trim().eq_ignore_ascii_case("process"));
    let raw = if use_process {
        private_bytes()
    } else {
        let tracked = crate::xmem_reserve::tracked_bytes().saturating_add(phys_bytes);
        if tracked != 0 {
            tracked
        } else {
            private_bytes()
        }
    };
    raw.min(cap)
}

/// `BOOL TitleMemoryStatus(TITLEMEMORYSTATUS*)` (and the job-object variant).
pub unsafe extern "system" fn title_memory_status(out: *mut TitleMemoryStatus) -> i32 {
    if out.is_null()
        || unsafe { (out as *const u32).read_unaligned() }
            < std::mem::size_of::<TitleMemoryStatus>() as u32
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let total = crate::title_fixes::title_memory_bytes();
    let phys_bytes = crate::thunks::active_physical_memory_bytes();
    let used = title_memory_used_bytes(total, phys_bytes);
    unsafe { out.write_unaligned(fill_memory_status(total, used)) };
    1
}

/// `MEMORYSTATUSEX` (64 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MemoryStatusEx {
    pub length: u32,
    pub memory_load: u32,
    pub total_phys: u64,
    pub avail_phys: u64,
    pub total_page_file: u64,
    pub avail_page_file: u64,
    pub total_virtual: u64,
    pub avail_virtual: u64,
    pub avail_extended_virtual: u64,
}

pub(crate) fn apply_title_memory_status(status: &mut MemoryStatusEx, limit: u64, used: u64) {
    let available = limit.saturating_sub(used);
    status.total_phys = limit;
    status.avail_phys = available;
    let load = (limit.min(used).saturating_mul(100))
        .checked_div(limit)
        .unwrap_or(100) as u32;
    status.memory_load = if used > 0 { load.max(1) } else { 0 };
    status.total_page_file = status.total_page_file.max(limit);
    // Keep `avail_page_file` as reported by the host: raising it to the title's
    // available memory would promise commit the PC may not have.
}

/// `BOOL GlobalMemoryStatusEx(LPMEMORYSTATUSEX)`: reports the console title
/// memory budget rather than raw host RAM so titles size their pools for the
/// target console profile.
pub unsafe extern "system" fn global_memory_status_ex(status: *mut MemoryStatusEx) -> i32 {
    if status.is_null()
        || unsafe { (*status).length } < std::mem::size_of::<MemoryStatusEx>() as u32
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    #[cfg(windows)]
    {
        if unsafe { host::GlobalMemoryStatusEx(status) } == 0 {
            return 0;
        }
    }
    let total = crate::title_fixes::title_memory_bytes();
    let phys_bytes = crate::thunks::active_physical_memory_bytes();
    let used = title_memory_used_bytes(total, phys_bytes);
    let st = unsafe { &mut *status };
    apply_title_memory_status(st, total, used);
    1
}

/// `BOOL DisableThreadLibraryCalls(HMODULE)`: succeeds for title-loaded DLLs
/// (which are not registered with the Windows loader) and forwards host modules.
pub unsafe extern "system" fn disable_thread_library_calls(module: *mut c_void) -> i32 {
    if module.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if crate::title::module_by_handle(module as usize).is_some() {
        return 1;
    }
    type F = unsafe extern "system" fn(*mut c_void) -> i32;
    match unsafe { host_kernel32::<F>("DisableThreadLibraryCalls") } {
        Some(real) => unsafe { real(module) },
        None => 1,
    }
}

/// `BOOL SetThreadGroupAffinity(HANDLE, const GROUP_AFFINITY*, PGROUP_AFFINITY)`:
/// remaps the guest processor mask onto the host physical-core / largest-L3 layout.
pub unsafe extern "system" fn set_thread_group_affinity(
    thread: *mut c_void,
    group_affinity: *const c_void,
    previous_group_affinity: *mut c_void,
) -> i32 {
    if group_affinity.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        crate::cpu_topology::set_thread_group_affinity_remapped(
            thread,
            group_affinity,
            previous_group_affinity,
        )
    }
}

/// `BOOL ToolingMemoryStatus(UINT32* status)`: no tooling memory in retail.
pub unsafe extern "system" fn tooling_memory_status(out: *mut u32) -> i32 {
    if out.is_null() || unsafe { out.read_unaligned() } < 40 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { std::ptr::write_bytes(out.cast::<u8>().add(8), 0, 32) };
    1
}

/// The host's export `name` of kernel32, as a function of type `F`.
///
/// # Safety
/// `F` is the export's real signature.
unsafe fn host_kernel32<F: Copy>(name: &str) -> Option<F> {
    let addr = crate::loader::host_export("kernel32.dll", name);
    // SAFETY: a nonzero export address, of the caller's stated type.
    (addr != 0).then(|| unsafe { std::mem::transmute_copy::<usize, F>(&addr) })
}

type ReadFileFn =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut u32, *mut c_void) -> i32;
type ReadFileExFn =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, *mut c_void) -> i32;
type WriteFileFn =
    unsafe extern "system" fn(*mut c_void, *const c_void, u32, *mut u32, *mut c_void) -> i32;

fn prepare_kernel_io_buffer(ptr: u64, len: u64, async_io: bool, write: bool) {
    if ptr == 0 || len == 0 {
        return;
    }
    if crate::xmem_reserve::range_tracked(ptr, len) {
        let _ = crate::thunks::ensure_xmem_reserved_committed(ptr, len);
    }
    if write && strata_gpu::guard_blocks::enabled() {
        strata_gpu::guard_blocks::open_for_kernel(ptr as usize, len as usize, async_io);
    }
    if write {
        crate::tex_watch::open(ptr, len, async_io);
    }
}

/// `ReadFile` wrapper: commits demand-commit reservations and opens guarded
/// mirrors before the OS kernel writes directly to the title buffer.
unsafe extern "system" fn read_file_guarded(
    file: *mut c_void,
    buf: *mut c_void,
    len: u32,
    read: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    prepare_kernel_io_buffer(buf as u64, u64::from(len), !overlapped.is_null(), true);
    strata_gpu::watch::note(
        if overlapped.is_null() {
            "io read"
        } else {
            "io read async"
        },
        buf as u64,
        u64::from(len),
    );
    if !read.is_null() {
        prepare_kernel_io_buffer(read as u64, 4, false, true);
    }
    // The kernel's write into a slot that is changing (briefly unmapped)
    // fails the read, or lands in part, with no fault a handler could wait
    // out: no slot under these bytes changes while it reads (MiniXS
    // `files.rs` `ReadFile`, `title_memory_reading`). A read that completes
    // later (overlapped) is not held, as there.
    let _held = if overlapped.is_null() {
        crate::phys_section::reading(buf as u64, u64::from(len))
    } else {
        None
    };
    // SAFETY: kernel32's `ReadFile`, with the title's arguments.
    match unsafe { host_kernel32::<ReadFileFn>("ReadFile") } {
        Some(real) => unsafe { real(file, buf, len, read, overlapped) },
        None => 0,
    }
}

/// `ReadFileEx` wrapper: always asynchronous.
unsafe extern "system" fn read_file_ex_guarded(
    file: *mut c_void,
    buf: *mut c_void,
    len: u32,
    overlapped: *mut c_void,
    completion: *mut c_void,
) -> i32 {
    prepare_kernel_io_buffer(buf as u64, u64::from(len), true, true);
    strata_gpu::watch::note("io read async", buf as u64, u64::from(len));
    // SAFETY: kernel32's `ReadFileEx`, with the title's arguments.
    match unsafe { host_kernel32::<ReadFileExFn>("ReadFileEx") } {
        Some(real) => unsafe { real(file, buf, len, overlapped, completion) },
        None => 0,
    }
}

/// `WriteFile` wrapper: commits demand-commit reservations before the OS kernel
/// reads `buf` or writes `*written`.
unsafe extern "system" fn write_file_guarded(
    file: *mut c_void,
    buf: *const c_void,
    len: u32,
    written: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    prepare_kernel_io_buffer(buf as u64, u64::from(len), !overlapped.is_null(), false);
    if !written.is_null() {
        prepare_kernel_io_buffer(written as u64, 4, false, true);
    }
    // SAFETY: kernel32's `WriteFile`, with the title's arguments.
    match unsafe { host_kernel32::<WriteFileFn>("WriteFile") } {
        Some(real) => unsafe { real(file, buf, len, written, overlapped) },
        None => 0,
    }
}

/// Console-only names, resolved for the DLLs a title links them from.
pub fn resolve(dll_lower: &str, func_name: &str) -> Option<usize> {
    let kernel_like = matches!(dll_lower, "kernelx.dll" | "kernel32.dll" | "kernelbase.dll")
        || dll_lower.starts_with("api-ms-win-core-");
    if !kernel_like {
        return None;
    }
    match func_name {
        "ReadFile" => return Some(read_file_guarded as *const () as usize),
        "ReadFileEx" => return Some(read_file_ex_guarded as *const () as usize),
        "WriteFile" => return Some(write_file_guarded as *const () as usize),
        _ => {}
    }
    Some(match func_name {
        "AllocateTitlePhysicalPages" => allocate_title_physical_pages as *const () as usize,
        "FreeTitlePhysicalPages" => free_title_physical_pages as *const () as usize,
        "MapTitlePhysicalPages" => map_title_physical_pages as *const () as usize,
        "VirtualAlloc" | "VirtualAllocFromApp" => {
            crate::thunks::kernel_virtual_alloc as *const () as usize
        }
        "VirtualAllocEx" => crate::thunks::kernel_virtual_alloc_ex as *const () as usize,
        "VirtualAlloc2" | "VirtualAlloc2FromApp" => {
            crate::thunks::kernel_virtual_alloc2 as *const () as usize
        }
        "VirtualFree" => crate::thunks::kernel_virtual_free as *const () as usize,
        "VirtualFreeEx" => crate::thunks::kernel_virtual_free_ex as *const () as usize,
        "VirtualProtect" | "VirtualProtectFromApp" => {
            crate::thunks::kernel_virtual_protect as *const () as usize
        }
        "GetConsoleType" => get_console_type as *const () as usize,
        "GetSystemOSVersion" => get_system_os_version as *const () as usize,
        "GetThreadName" => get_thread_name as *const () as usize,
        "TitleMemoryStatus" | "JobTitleMemoryStatus" => title_memory_status as *const () as usize,
        "ToolingMemoryStatus" => tooling_memory_status as *const () as usize,
        "GlobalMemoryStatusEx" => global_memory_status_ex as *const () as usize,
        "DisableThreadLibraryCalls" => disable_thread_library_calls as *const () as usize,
        "SetThreadGroupAffinity" => set_thread_group_affinity as *const () as usize,
        "SetThreadAffinityMask" => {
            crate::cpu_topology::set_thread_affinity_mask_remapped as *const () as usize
        }
        _ => return None,
    })
}

const HKEY_LOCAL_MACHINE: usize = 0x8000_0002;

/// Whether `hkey` is `HKEY_LOCAL_MACHINE`. The predefined key is a
/// sign-extended `LONG`: titles pass `0xffffffff80000002` (MiniXS
/// `xsystem.rs` `LOCAL_MACHINE`), which a plain compare with `0x80000002`
/// missed, so the title's device check read the PC's registry, found no
/// console mode and never ran as a Series S (run 221: Series X UI pool).
fn is_local_machine(hkey: *mut c_void) -> bool {
    let h = hkey as usize;
    h == HKEY_LOCAL_MACHINE || h == 0xffff_ffff_0000_0000 | HKEY_LOCAL_MACHINE
}
/// Sentinel HKEY returned when a title opens `HKLM\...\OEM` to query `ConsoleMode`.
const OEM_KEY_HANDLE: usize = 0x5354_4F45;
const ERROR_SUCCESS: i32 = 0;
const ERROR_FILE_NOT_FOUND: i32 = 2;
const ERROR_MORE_DATA: i32 = 234;
const REG_DWORD: u32 = 4;

fn wide_to_ascii_lower(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut out = String::new();
    for i in 0..512 {
        // SAFETY: NUL-terminated UTF-16 string from caller, bounded at 512 units.
        let ch = unsafe { *ptr.add(i) };
        if ch == 0 {
            return Some(out);
        }
        out.push(
            char::from_u32(u32::from(ch))
                .unwrap_or('?')
                .to_ascii_lowercase(),
        );
    }
    Some(out)
}

fn is_oem_subkey(subkey: *const u16) -> bool {
    wide_to_ascii_lower(subkey).is_some_and(|s| {
        s.trim_matches('\\') == r"software\microsoft\windows nt\currentversion\oem"
    })
}

fn console_mode_dword() -> u32 {
    match crate::config::runtime().console.model {
        crate::profile::ConsoleModel::SeriesS => 0x60,
        crate::profile::ConsoleModel::SeriesX => 0x64,
    }
}

unsafe extern "system" fn reg_open_key_w(
    hkey: *mut c_void,
    subkey: *const u16,
    out: *mut *mut c_void,
) -> i32 {
    if is_local_machine(hkey) && is_oem_subkey(subkey) {
        if out.is_null() {
            return ERROR_INVALID_PARAMETER as i32;
        }
        // SAFETY: caller's out-pointer, checked non-null.
        unsafe { out.write_unaligned(OEM_KEY_HANDLE as *mut c_void) };
        return ERROR_SUCCESS;
    }
    let real = crate::loader::host_export("advapi32.dll", "RegOpenKeyW");
    if real == 0 {
        return ERROR_FILE_NOT_FOUND;
    }
    // SAFETY: advapi32's `RegOpenKeyW`.
    unsafe {
        std::mem::transmute::<
            usize,
            unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32,
        >(real)(hkey, subkey, out)
    }
}

unsafe extern "system" fn reg_open_key_ex_w(
    hkey: *mut c_void,
    subkey: *const u16,
    options: u32,
    sam: u32,
    out: *mut *mut c_void,
) -> i32 {
    if is_local_machine(hkey) && is_oem_subkey(subkey) {
        if out.is_null() {
            return ERROR_INVALID_PARAMETER as i32;
        }
        // SAFETY: caller's out-pointer, checked non-null.
        unsafe { out.write_unaligned(OEM_KEY_HANDLE as *mut c_void) };
        return ERROR_SUCCESS;
    }
    let real = crate::loader::host_export("advapi32.dll", "RegOpenKeyExW");
    if real == 0 {
        return ERROR_FILE_NOT_FOUND;
    }
    // SAFETY: advapi32's `RegOpenKeyExW`.
    unsafe {
        std::mem::transmute::<
            usize,
            unsafe extern "system" fn(*mut c_void, *const u16, u32, u32, *mut *mut c_void) -> i32,
        >(real)(hkey, subkey, options, sam, out)
    }
}

unsafe extern "system" fn reg_query_value_ex_w(
    hkey: *mut c_void,
    value_name: *const u16,
    reserved: *mut u32,
    ty: *mut u32,
    data: *mut u8,
    cb_data: *mut u32,
) -> i32 {
    if hkey as usize == OEM_KEY_HANDLE {
        let is_console_mode = wide_to_ascii_lower(value_name).is_some_and(|n| n == "consolemode");
        if !is_console_mode {
            return ERROR_FILE_NOT_FOUND;
        }
        if !ty.is_null() {
            // SAFETY: caller's optional out-pointer.
            unsafe { ty.write_unaligned(REG_DWORD) };
        }
        if data.is_null() {
            if !cb_data.is_null() {
                // SAFETY: caller's size out-pointer.
                unsafe { cb_data.write_unaligned(4) };
            }
            return ERROR_SUCCESS;
        }
        if cb_data.is_null() {
            return ERROR_INVALID_PARAMETER as i32;
        }
        // SAFETY: caller's in/out size pointer, checked non-null.
        let cap = unsafe { cb_data.read_unaligned() };
        // SAFETY: caller's in/out size pointer.
        unsafe { cb_data.write_unaligned(4) };
        if cap < 4 {
            return ERROR_MORE_DATA;
        }
        // SAFETY: caller's buffer is at least 4 bytes.
        unsafe { data.cast::<u32>().write_unaligned(console_mode_dword()) };
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            crate::crash::log_line(&format!(
                "console mode: the title read OEM ConsoleMode {:#x}",
                console_mode_dword()
            ));
        });
        return ERROR_SUCCESS;
    }
    let real = crate::loader::host_export("advapi32.dll", "RegQueryValueExW");
    if real == 0 {
        return ERROR_FILE_NOT_FOUND;
    }
    // SAFETY: advapi32's `RegQueryValueExW`.
    unsafe {
        std::mem::transmute::<
            usize,
            unsafe extern "system" fn(
                *mut c_void,
                *const u16,
                *mut u32,
                *mut u32,
                *mut u8,
                *mut u32,
            ) -> i32,
        >(real)(hkey, value_name, reserved, ty, data, cb_data)
    }
}

unsafe extern "system" fn reg_close_key(hkey: *mut c_void) -> i32 {
    if hkey as usize == OEM_KEY_HANDLE {
        return ERROR_SUCCESS;
    }
    let real = crate::loader::host_export("advapi32.dll", "RegCloseKey");
    if real == 0 {
        return ERROR_SUCCESS;
    }
    // SAFETY: advapi32's `RegCloseKey`.
    unsafe {
        std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void) -> i32>(real)(hkey)
    }
}

/// Registry overrides for GDK console detection (`HKLM\...\OEM\ConsoleMode`).
pub fn resolve_registry(dll_lower: &str, func_name: &str) -> Option<usize> {
    let reg_like = matches!(
        dll_lower,
        "advapi32.dll" | "kernelbase.dll" | "kernel32.dll"
    ) || dll_lower.starts_with("api-ms-win-core-registry-");
    if !reg_like {
        return None;
    }
    Some(match func_name {
        "RegOpenKeyW" => reg_open_key_w as *const () as usize,
        "RegOpenKeyExW" => reg_open_key_ex_w as *const () as usize,
        "RegQueryValueExW" => reg_query_value_ex_w as *const () as usize,
        "RegCloseKey" => reg_close_key as *const () as usize,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn os_version_packs_and_saturates() {
        assert_eq!(
            pack_os_version(10, 0, 26100),
            SystemOsVersionInfo {
                major: 10,
                minor: 0,
                build: 26100,
                revision: 0
            }
        );
        assert_eq!(pack_os_version(999, 1, 70000).major, 255);
        assert_eq!(pack_os_version(10, 0, 70000).build, u16::MAX);
        let mut out = SystemOsVersionInfo::default();
        unsafe { get_system_os_version(&mut out) };
        assert!(out.major >= 10 || cfg!(not(windows)));
    }

    #[test]
    fn memory_status_accounts_total_used_and_available() {
        let s = fill_memory_status(1000, 400);
        assert_eq!(
            (s.total, s.avail, s.title_used, s.title_avail),
            (1000, 600, 400, 600)
        );
        assert_eq!(
            fill_memory_status(100, 500).avail,
            0,
            "usage is clamped to the budget"
        );
        let mut small = TitleMemoryStatus {
            length: 8,
            ..Default::default()
        };
        assert_eq!(
            unsafe { title_memory_status(&mut small) },
            0,
            "short length is rejected"
        );
        let mut ok = TitleMemoryStatus {
            length: std::mem::size_of::<TitleMemoryStatus>() as u32,
            ..Default::default()
        };
        assert_eq!(unsafe { title_memory_status(&mut ok) }, 1);
        assert!(ok.total > 0 && ok.avail <= ok.total);
        let mut tool = [40u32, 0, 9, 9, 9, 9, 9, 9, 9, 9];
        assert_eq!(unsafe { tooling_memory_status(tool.as_mut_ptr()) }, 1);
        assert!(tool[2..].iter().all(|&w| w == 0));
    }

    #[test]
    fn physical_pages_round_trip_through_the_shared_pool() {
        unsafe {
            let mut count = 3usize;
            let mut pages = [0usize; 3];
            assert_eq!(
                allocate_title_physical_pages(
                    std::ptr::null_mut(),
                    0,
                    &mut count,
                    pages.as_mut_ptr()
                ),
                1
            );
            assert_eq!(count, 3);
            assert!(pages.iter().all(|&p| p != 0));
            assert_eq!(
                free_title_physical_pages(std::ptr::null_mut(), 3, pages.as_mut_ptr()),
                1
            );
            let mut zero = 0usize;
            assert_eq!(
                allocate_title_physical_pages(
                    std::ptr::null_mut(),
                    0,
                    &mut zero,
                    pages.as_mut_ptr()
                ),
                0
            );
        }
    }

    #[test]
    fn console_names_resolve_only_for_kernel_dlls() {
        assert!(resolve("kernelx.dll", "GetConsoleType").is_some());
        assert!(resolve("api-ms-win-core-sysinfo-l1-1-0.dll", "GetSystemOSVersion").is_some());
        assert!(resolve("user32.dll", "GetConsoleType").is_none());
        assert!(resolve("kernel32.dll", "CreateFileW").is_none());
    }

    #[test]
    fn local_machine_matches_its_sign_extended_handle() {
        assert!(is_local_machine(
            0xffff_ffff_8000_0002u64 as usize as *mut c_void
        ));
        assert!(is_local_machine(0x8000_0002usize as *mut c_void));
        assert!(!is_local_machine(0x1_8000_0002u64 as usize as *mut c_void));
    }

    #[test]
    fn oem_console_mode_registry_hook_returns_console_dword() {
        assert!(resolve_registry("advapi32.dll", "RegOpenKeyExW").is_some());
        assert!(
            resolve_registry("api-ms-win-core-registry-l1-1-0.dll", "RegQueryValueExW").is_some()
        );
        assert_eq!(resolve_registry("user32.dll", "RegOpenKeyExW"), None);

        let subkey: Vec<u16> = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\OEM"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let value: Vec<u16> = "ConsoleMode"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let mut hkey = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                reg_open_key_ex_w(
                    HKEY_LOCAL_MACHINE as *mut c_void,
                    subkey.as_ptr(),
                    0,
                    0x20019,
                    &mut hkey,
                )
            },
            ERROR_SUCCESS
        );
        assert_eq!(hkey as usize, OEM_KEY_HANDLE);

        let mut ty = 0u32;
        let mut small = 2u32;
        let mut buf = [0u8; 4];
        assert_eq!(
            unsafe {
                reg_query_value_ex_w(
                    hkey,
                    value.as_ptr(),
                    std::ptr::null_mut(),
                    &mut ty,
                    buf.as_mut_ptr(),
                    &mut small,
                )
            },
            ERROR_MORE_DATA
        );
        assert_eq!(small, 4);

        let mut size = 4u32;
        assert_eq!(
            unsafe {
                reg_query_value_ex_w(
                    hkey,
                    value.as_ptr(),
                    std::ptr::null_mut(),
                    &mut ty,
                    buf.as_mut_ptr(),
                    &mut size,
                )
            },
            ERROR_SUCCESS
        );
        assert_eq!(ty, REG_DWORD);
        assert_eq!(u32::from_le_bytes(buf), 0x64);
        assert_eq!(unsafe { reg_close_key(hkey) }, ERROR_SUCCESS);
    }

    #[test]
    fn global_memory_status_ex_applies_title_budget_and_preserves_host_avail_pagefile() {
        let mut st = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            total_page_file: 4 << 30,
            avail_page_file: 3 << 30,
            ..Default::default()
        };
        apply_title_memory_status(&mut st, 10 << 30, 2 << 30);
        assert_eq!(st.total_phys, 10 << 30);
        assert_eq!(st.avail_phys, 8 << 30);
        assert_eq!(st.memory_load, 20);
        assert_eq!(st.total_page_file, 10 << 30);
        assert_eq!(st.avail_page_file, 3 << 30);

        apply_title_memory_status(&mut st, 13_824_000 * 1024, 115_200 * 1024);
        assert_eq!(st.memory_load, 1);

        apply_title_memory_status(&mut st, 13_824_000 * 1024, 0);
        assert_eq!(st.memory_load, 0);

        assert!(resolve("kernel32.dll", "GlobalMemoryStatusEx").is_some());
        assert!(resolve("api-ms-win-core-sysinfo-l1-1-0.dll", "GlobalMemoryStatusEx").is_some());
        assert!(resolve("kernel32.dll", "DisableThreadLibraryCalls").is_some());
        assert!(resolve("kernel32.dll", "SetThreadGroupAffinity").is_some());
    }
}
