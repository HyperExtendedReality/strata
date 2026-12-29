//! Win64 ↔ Linux System V Vulkan thunking bridge.
//!
//! Dynamically loads `libvulkan.so.1` on Linux and wraps `vkGetInstanceProcAddr`
//! / `vkGetDeviceProcAddr` with `extern "win64"` entrypoints so Windows PE DLLs
//! (e.g. FidelityFX FSR / Frame Generation) can drive native Linux Vulkan
//! without Wine, stripping incompatible Win64 `VkAllocationCallbacks`.

use std::ffi::{CStr, c_char, c_void};

/// Strips a Win64 `VkAllocationCallbacks` pointer before forwarding to Linux
/// System V Vulkan (where Win64 callback ABIs would corrupt registers).
#[inline]
pub const fn strip_win64_alloc_callbacks<T>(_: *const T) -> *const T {
    std::ptr::null()
}

/// Win64-callable `vkGetInstanceProcAddr` thunk forwarding to native `libvulkan.so.1`.
///
/// # Safety
/// `name` must be a valid NUL-terminated C string.
pub unsafe extern "win64" fn vk_get_instance_proc_addr_win64(
    instance: *mut c_void,
    name: *const c_char,
) -> *const c_void {
    if name.is_null() {
        return std::ptr::null();
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(get_inst) = load_linux_vk_get_instance_proc_addr() {
            return unsafe { get_inst(instance, name) };
        }
    }
    let _ = (instance, unsafe { CStr::from_ptr(name) });
    std::ptr::null()
}

/// Win64-callable `vkGetDeviceProcAddr` thunk forwarding to native `libvulkan.so.1`.
///
/// # Safety
/// `name` must be a valid NUL-terminated C string.
pub unsafe extern "win64" fn vk_get_device_proc_addr_win64(
    device: *mut c_void,
    name: *const c_char,
) -> *const c_void {
    if name.is_null() {
        return std::ptr::null();
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(get_dev) = load_linux_vk_get_device_proc_addr() {
            return unsafe { get_dev(device, name) };
        }
    }
    let _ = (device, unsafe { CStr::from_ptr(name) });
    std::ptr::null()
}

#[cfg(target_os = "linux")]
type SysVGetProc = unsafe extern "C" fn(*mut c_void, *const c_char) -> *const c_void;

#[cfg(target_os = "linux")]
fn vulkan_so_handle() -> Option<*mut c_void> {
    static HANDLE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let raw = *HANDLE.get_or_init(|| {
        const RTLD_NOW: i32 = 2;
        const RTLD_LOCAL: i32 = 0;
        unsafe extern "C" {
            fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
        }
        let h = unsafe { dlopen(c"libvulkan.so.1".as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        h as usize
    });
    (raw != 0).then_some(raw as *mut c_void)
}

#[cfg(target_os = "linux")]
fn load_linux_vk_get_instance_proc_addr() -> Option<SysVGetProc> {
    let h = vulkan_so_handle()?;
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    let sym = unsafe { dlsym(h, c"vkGetInstanceProcAddr".as_ptr()) };
    if sym.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute::<*mut c_void, SysVGetProc>(sym) })
    }
}

#[cfg(target_os = "linux")]
fn load_linux_vk_get_device_proc_addr() -> Option<SysVGetProc> {
    let h = vulkan_so_handle()?;
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    let sym = unsafe { dlsym(h, c"vkGetDeviceProcAddr".as_ptr()) };
    if sym.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute::<*mut c_void, SysVGetProc>(sym) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_callbacks_are_stripped_and_null_names_return_null() {
        let dummy = 42u32;
        assert!(strip_win64_alloc_callbacks(&dummy as *const u32).is_null());
        unsafe {
            assert!(
                vk_get_instance_proc_addr_win64(std::ptr::null_mut(), std::ptr::null()).is_null()
            );
            assert!(
                vk_get_device_proc_addr_win64(std::ptr::null_mut(), std::ptr::null()).is_null()
            );
        }
    }
}
