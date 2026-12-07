//! Console `kernelx` & `d3d12_xs` HLE registry and import classifier.
//!
//! Maps Xbox Series X|S system DLL imports to:
//! - `StrataHle`: implemented directly by Strata (`kernelx`, `d3d12_xs`, `xg_xs`, `xgameruntime`)
//! - `HostPassthrough`: safe Windows OS DLLs (`kernel32`, `ntdll`, `user32`, etc.)
//! - `TitleLocal`: any DLL found in the title's own folder ([`classify_dll_in`])
//! - `NeedsStub`: unimplemented console-only imports requiring HLE stubs

use strata_gpu::context::GpuError;
use strata_gpu::runner::ComputeRunner;
use strata_gpu::thin_list::ThinCommandList;
use strata_gpu::uma::UmaManager;

use crate::xmem_phys::PhysicalPagePool;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DllClass {
    StrataHle,
    HostPassthrough,
    TitleLocal,
    NeedsStub,
}

pub fn classify_dll(dll_name: &str) -> DllClass {
    let lower = dll_name.to_ascii_lowercase();
    match lower.as_str() {
        "ws2_32.dll" | "winhttp.dll" | "wininet.dll" | "iphlpapi.dll"
            if crate::netoff::enabled() =>
        {
            DllClass::StrataHle
        }
        "kernelx.dll"
        | "xmem.dll"
        | "d3d12_xs.dll"
        | "d3d12_x.dll"
        | "xg_xs.dll"
        | "xg.dll"
        | "xgameruntime.dll"
        | "dstorage_xs.dll"
        | "acphal.dll"
        | "xapu.dll"
        | "xcrdapi.dll"
        | "libhttpclient.gdk.dll"
        | "xnetworking.dll"
        | "xcurl.dll"
        | "chad.dll"
        | "xboxbvhbuilder.dll"
        | "pixevt.dll" => DllClass::StrataHle,

        "kernel32.dll" | "kernelbase.dll" | "ntdll.dll" | "user32.dll" | "advapi32.dll"
        | "bcrypt.dll" | "crypt32.dll" | "ole32.dll" | "rpcrt4.dll" | "shell32.dll"
        | "shlwapi.dll" | "winhttp.dll" | "ws2_32.dll" | "iphlpapi.dll" | "xaudio2_9.dll"
        | "mfplat.dll" | "mfreadwrite.dll" | "gameinput.dll" | "combase.dll" | "dbghelp.dll"
        | "ncrypt.dll" | "sspicli.dll" | "cabinet.dll" | "avrt.dll" | "msvcp_win.dll" => {
            DllClass::HostPassthrough
        }

        s if s.starts_with("api-ms-win-")
            || s.starts_with("ext-ms-win-")
            || s.starts_with("vcruntime")
            || s.starts_with("msvcp")
            || s.starts_with("ucrtbase") =>
        {
            DllClass::HostPassthrough
        }

        _ => DllClass::NeedsStub,
    }
}

/// As [`classify_dll`], with the title's folder: a DLL Strata and the host
/// do not serve is title-local when the title ships it, whatever its name.
pub fn classify_dll_in(dll_name: &str, title_dir: Option<&std::path::Path>) -> DllClass {
    match classify_dll(dll_name) {
        DllClass::NeedsStub if title_dir.is_some_and(|d| dir_has_file(d, dll_name)) => {
            DllClass::TitleLocal
        }
        c => c,
    }
}

fn dir_has_file(dir: &std::path::Path, name: &str) -> bool {
    std::fs::read_dir(dir).is_ok_and(|rd| {
        rd.flatten()
            .any(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case(name))
    })
}

/// Runtime HLE state bridging `kernelx` (`XMem*`) and `d3d12_xs` calls onto
/// Strata's 3-tier hybrid UMA + No-API Vulkan thin command lists.
pub struct HleRuntime {
    pub uma: UmaManager,
    pub phys_pool: PhysicalPagePool,
    pub active_list: ThinCommandList,
    pub spare_va: strata_gpu::uma::SpareVaWindow,
    pub late_cbv: strata_gpu::uma::LateCbvPromoter,
    /// Base address of the above-40-bit host arena kept alive for `HleRuntime`'s lifetime.
    pub host_arena_base: Option<usize>,
    /// Per-worker isolated COM `IMalloc` heap for DXC shader compilation.
    pub dxc_heap: Option<crate::dxc_heap::WorkerHeap>,
    /// Host-side Lua mod runtime state (overlay, settings, key holds, trainer menus).
    pub lua_mods: crate::lua_mods::LuaModHost,
    next_console_va: u64,
}

impl HleRuntime {
    pub fn new() -> Self {
        let spare_va = if crate::envx::var("STRATA_DISABLE_SPARE_VA").is_ok_and(|v| v == "1") {
            strata_gpu::uma::SpareVaWindow::reserve(0)
        } else if cfg!(test) {
            strata_gpu::uma::SpareVaWindow::reserve(64 * 1024 * 1024)
        } else {
            strata_gpu::uma::SpareVaWindow::reserve(strata_gpu::uma::SpareVaWindow::DEFAULT_BYTES)
        };
        let host_arena_base = if !cfg!(test) {
            strata_gpu::uma::reserve_above_40bit_host_arena(64 * 1024 * 1024).map(|p| p as usize)
        } else {
            None
        };
        Self {
            uma: UmaManager::new(),
            phys_pool: PhysicalPagePool::new(),
            active_list: ThinCommandList::new(),
            spare_va,
            late_cbv: strata_gpu::uma::LateCbvPromoter::default(),
            host_arena_base,
            dxc_heap: crate::dxc_heap::WorkerHeap::new(),
            lua_mods: crate::lua_mods::LuaModHost::default(),
            next_console_va: 0x0000_0400_0000_0000,
        }
    }

    /// Returns the raw `IMalloc*` pointer for `DxcCreateInstance2` heap isolation.
    pub fn dxc_imalloc(&self) -> *mut std::ffi::c_void {
        self.dxc_heap
            .as_ref()
            .map_or(std::ptr::null_mut(), |h| h.imalloc())
    }

    /// Returns the process-wide title hooks bundle (CBV ring, stream pump,
    /// submit merge, quality/cheats, and UI plane/viewbox overrides).
    pub fn title_hooks(&self) -> &'static crate::title_hooks::TitleHooksState {
        crate::title_hooks::global()
    }

    /// Returns the process-wide zero-cost-when-idle screenshot readback hook.
    pub fn screenshot_hook(&self) -> &'static crate::frame_capture::ScreenshotReadbackHook {
        crate::frame_capture::screenshot_hook()
    }

    /// Discovers enabled Lua mod manifests (`mod.json`) under `mods_dir`.
    pub fn discover_lua_mods(
        &self,
        mods_dir: &std::path::Path,
    ) -> Vec<crate::lua_mods::ModManifest> {
        let mut out = Vec::new();
        let Ok(rd) = std::fs::read_dir(mods_dir) else {
            return out;
        };
        for entry in rd.flatten() {
            let manifest_path = entry.path().join("mod.json");
            if let Ok(src) = std::fs::read_to_string(&manifest_path)
                && let Ok(manifest) = crate::lua_mods::ModManifest::parse_json(&src)
                && manifest.enabled
            {
                out.push(manifest);
            }
        }
        out
    }

    /// Captures a point-in-time working-set & Rust heap diagnostics snapshot.
    pub fn memory_diagnostics(&self) -> crate::memdiag::MemDiagSnapshot {
        crate::memdiag::snapshot()
    }

    /// Returns currently active thread stall attribution samples.
    pub fn active_stalls(&self) -> Vec<crate::live_stall::StallSample> {
        crate::live_stall::active_stalls()
    }

    /// Describes what thread `tid` is currently waiting on, if handle tracing is active.
    pub fn describe_thread_wait(&self, tid: u32) -> Option<String> {
        crate::wait_handles::describe_wait(tid)
    }

    /// Emulates `kernelx!XMemVirtualAlloc` using Tier 1 Zero-Copy Host UMA
    /// (`VirtualAlloc`/`mmap` + `VK_EXT_external_memory_host` -> 64-bit GPU BDA pointer).
    ///
    /// If the initial reservation fails, releases the 8 GiB spare VA window and retries once.
    pub fn xmem_virtual_alloc(
        &mut self,
        runner: &ComputeRunner,
        requested_va: u64,
        size: u64,
    ) -> Result<(u64, u64), GpuError> {
        let alloc_res = self.uma.xmem_alloc_identity(runner, requested_va, size);
        let alloc = match alloc_res {
            Ok(a) => a,
            Err(_) if self.spare_va.release() => {
                self.uma.xmem_alloc_identity(runner, requested_va, size)?
            }
            Err(e) => return Err(e),
        };
        self.next_console_va = self.next_console_va.max(alloc.console_va + alloc.size);
        Ok((alloc.console_va, alloc.host_bda))
    }

    /// Like [`Self::xmem_virtual_alloc`], constrained to `[lowest, highest]` with
    /// optional power-of-two base `alignment`. Releases `spare_va` and retries once
    /// if a reservation at or above 4 GiB fails.
    pub fn xmem_virtual_alloc_in_range(
        &mut self,
        runner: &ComputeRunner,
        lowest: u64,
        highest: u64,
        size: u64,
        alignment: usize,
    ) -> Result<(u64, u64), GpuError> {
        let alloc_res = self
            .uma
            .xmem_alloc_identity_in_range(runner, lowest, highest, size, alignment);
        let alloc = match alloc_res {
            Ok(a) => a,
            Err(_) if lowest >= (1u64 << 32) && self.spare_va.release() => self
                .uma
                .xmem_alloc_identity_in_range(runner, lowest, highest, size, alignment)?,
            Err(e) => return Err(e),
        };
        self.next_console_va = self.next_console_va.max(alloc.console_va + alloc.size);
        Ok((alloc.console_va, alloc.host_bda))
    }

    /// Promotes a private CPU constant-buffer 64 KiB page written after submission
    /// into host-mapped unified memory (capped at 64 pages / 4 MiB).
    pub fn promote_late_cbv(&mut self, runner: &ComputeRunner, addr: u64) -> Option<u64> {
        if !self.late_cbv.record_late_write(addr) {
            return None;
        }
        let page_va = addr & !(strata_gpu::uma::LateCbvPromoter::PAGE_BYTES - 1);
        self.uma
            .xmem_alloc_identity(
                runner,
                page_va,
                strata_gpu::uma::LateCbvPromoter::PAGE_BYTES,
            )
            .ok()
            .map(|a| a.host_bda)
    }

    /// Auto-triggers `promote_late_cbv()` on post-submit VEH or write-watch faults.
    pub fn on_post_submit_write_fault(&mut self, runner: &ComputeRunner, addr: u64) -> Option<u64> {
        self.promote_late_cbv(runner, addr)
    }

    /// Emulates `xmem!XMemFree` / `XMemFreeDefault`, releasing both the Vulkan BDA
    /// buffer and the underlying host allocation.
    pub fn xmem_free(&mut self, runner: &ComputeRunner, addr: u64) -> bool {
        self.uma.free_allocation(runner, addr)
    }

    pub fn shutdown(&mut self, runner: &ComputeRunner) {
        self.uma.destroy_all(runner);
    }
}

impl Default for HleRuntime {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_console_vs_host_dlls() {
        assert_eq!(classify_dll("d3d12_xs.dll"), DllClass::StrataHle);
        assert_eq!(classify_dll("KERNELX.DLL"), DllClass::StrataHle);
        assert_eq!(classify_dll("kernelbase.dll"), DllClass::HostPassthrough);
        assert_eq!(
            classify_dll("api-ms-win-core-synch-l1-2-0.dll"),
            DllClass::HostPassthrough
        );
        // No name-based guesses: only the title's folder makes a DLL local.
        assert_eq!(classify_dll("middleware64.dll"), DllClass::NeedsStub);
        let dir = std::env::temp_dir().join("strata_title_local_test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Middleware64.dll"), b"MZ").unwrap();
        assert_eq!(
            classify_dll_in("middleware64.dll", Some(&dir)),
            DllClass::TitleLocal
        );
        assert_eq!(
            classify_dll_in("other.dll", Some(&dir)),
            DllClass::NeedsStub
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
