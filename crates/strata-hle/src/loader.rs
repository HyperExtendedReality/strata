//! PE32+ title loader: Windows maps the image, Strata binds and starts it.
//!
//! The title's bytes are patched into a DLL that the Windows loader maps but
//! does not run ([`prepare_image`]), written once per build to a cache file,
//! and loaded with `LoadLibraryExW`. Mapping through the OS loader (rather
//! than copying sections into `VirtualAlloc` memory) is what makes the image
//! a real module:
//!
//! - its `.pdata` is registered, so C++ `throw`, SEH and stack unwinding
//!   work, and `RtlPcToFileHeader` (which `_CxxThrowException` relies on)
//!   finds its base;
//! - its static TLS block exists on every thread, including ones created
//!   later ([`crate::tls`] handles the index-0 assumption of exe code);
//! - relocations and section protections are applied by the OS.
//!
//! Strata then binds the original import table itself: console DLLs to HLE
//! thunks, host DLLs to the host, and anything unresolved to a logged stub.

#[cfg(not(windows))]
use crate::no_windows::{
    FreeLibrary, GetLastError, GetModuleHandleW, GetProcAddress, LoadLibraryA, LoadLibraryExW,
    OsStrExt as _, VirtualProtect,
};
use std::ffi::{CString, c_void};
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use thiserror::Error;

use crate::pe::{
    HeaderWriteTarget, Pe64Info, PeError, parse_pe64, rva_to_offset, u16_at, u32_at, u64_at,
};
use crate::runtime::{DllClass, classify_dll};
use crate::thunks::{logged_unimplemented_stub, resolve_hle};
use crate::tls::{TLS_DIR_CALLBACKS_OFFSET, TlsSetup};
use crate::veh::VehGuard;

/// Holds a reservation of the title's preferred PE virtual address range
/// (`[base, base + size)`) acquired at process/run start before host DLLs or
/// allocators can claim it, avoiding base relocations.
#[derive(Debug)]
pub struct PreferredImageReservation {
    base: usize,
    size: usize,
}

impl PreferredImageReservation {
    pub fn base(&self) -> usize {
        self.base
    }

    pub fn size(&self) -> usize {
        self.size
    }
}

impl Drop for PreferredImageReservation {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.base != 0 {
            unsafe extern "system" {
                fn VirtualFree(addr: *mut std::ffi::c_void, size: usize, free_type: u32) -> i32;
            }
            const MEM_RELEASE: u32 = 0x0000_8000;
            unsafe {
                let _ = VirtualFree(self.base as *mut std::ffi::c_void, 0, MEM_RELEASE);
            }
        }
    }
}

/// Reserves `[preferred_base, preferred_base + size_of_image)` immediately at
/// run start so host DLLs/allocators cannot occupy the title's preferred image
/// range. Drop the returned guard right before mapping the PE image.
pub fn reserve_preferred_pe_image_range(
    preferred_base: u64,
    size_of_image: u32,
) -> Option<PreferredImageReservation> {
    if preferred_base == 0 || size_of_image == 0 {
        return None;
    }
    let size = (size_of_image as usize).next_multiple_of(64 * 1024);
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn VirtualAlloc(
                addr: *mut std::ffi::c_void,
                size: usize,
                alloc_type: u32,
                protect: u32,
            ) -> *mut std::ffi::c_void;
        }
        const MEM_RESERVE: u32 = 0x0000_2000;
        const PAGE_NOACCESS: u32 = 0x01;
        let ptr = unsafe {
            VirtualAlloc(
                preferred_base as usize as *mut std::ffi::c_void,
                size,
                MEM_RESERVE,
                PAGE_NOACCESS,
            )
        };
        if ptr.is_null() {
            None
        } else {
            Some(PreferredImageReservation {
                base: ptr as usize,
                size,
            })
        }
    }
    #[cfg(not(windows))]
    {
        Some(PreferredImageReservation {
            base: preferred_base as usize,
            size,
        })
    }
}

/// Alias for [`reserve_preferred_pe_image_range`] matching the canonical run-start
/// reservation entry point name.
pub fn reserve_preferred_image_range(
    preferred_base: u64,
    size_of_image: u32,
) -> Option<PreferredImageReservation> {
    reserve_preferred_pe_image_range(preferred_base, size_of_image)
}

static STARTUP_PE_RESERVATION: std::sync::Mutex<Option<PreferredImageReservation>> =
    std::sync::Mutex::new(None);

/// Stores a run-start preferred PE VA reservation so [`MappedImage`] can drop
/// it immediately before `LoadLibraryExW` maps the title executable.
pub fn hold_startup_pe_reservation(reservation: PreferredImageReservation) {
    let mut guard = STARTUP_PE_RESERVATION
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = Some(reservation);
}

/// Releases any held run-start preferred PE VA reservation matching `preferred_base`
/// (or unconditionally when `preferred_base == 0`).
pub fn release_startup_pe_reservation(preferred_base: u64) {
    let mut guard = STARTUP_PE_RESERVATION
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if preferred_base == 0
        || guard
            .as_ref()
            .is_some_and(|r| r.base == preferred_base as usize)
    {
        *guard = None;
    }
}

/// Parses a PE32+ image header (full image or header-only prefix) and returns
/// `(image_base, size_of_image)`.
fn parse_pe64_base_and_size(pe_bytes: &[u8]) -> Option<(u64, u32)> {
    if let Ok(pe) = parse_pe64(pe_bytes) {
        return Some((pe.image_base, pe.size_of_image));
    }
    if pe_bytes.len() < 0x40 || &pe_bytes[0..2] != b"MZ" {
        return None;
    }
    let pe_off = u32_at(pe_bytes, 0x3c) as usize;
    let opt = pe_off.checked_add(24)?;
    let end = opt.checked_add(60)?;
    if end > pe_bytes.len() || &pe_bytes[pe_off..pe_off + 4] != b"PE\0\0" {
        return None;
    }
    // PE32+ optional header magic is 0x020b.
    if u16_at(pe_bytes, opt) != 0x020b {
        return None;
    }
    let image_base = u64_at(pe_bytes, opt + 24);
    let size_of_image = u32_at(pe_bytes, opt + 56);
    Some((image_base, size_of_image))
}

/// Parses a PE32+ image header and reserves its preferred virtual address range
/// at run start.
pub fn reserve_title_pe_range_at_start(pe_bytes: &[u8]) -> Option<PreferredImageReservation> {
    let (image_base, size_of_image) = parse_pe64_base_and_size(pe_bytes)?;
    reserve_preferred_image_range(image_base, size_of_image)
}

/// Reads only the PE header prefix of `path`, reserves its preferred virtual
/// address range, and holds the reservation until `LoadLibraryExW` maps it.
pub fn reserve_title_pe_range_from_file(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut header = [0u8; 4096];
    let Ok(n) = file.read(&mut header) else {
        return false;
    };
    if let Some(res) = reserve_title_pe_range_at_start(&header[..n]) {
        hold_startup_pe_reservation(res);
        true
    } else {
        false
    }
}

/// Applies DIR64 relocations to an in-memory PE image, skipping any target past
/// the RVA space rather than wrapping (`pe::apply_dir64_relocations_skip_oob`).
pub fn apply_image_relocations_safe(
    image: &mut [u8],
    reloc_bytes: &[u8],
    delta: i64,
) -> Result<crate::pe::RelocApplyReport, &'static str> {
    crate::pe::apply_dir64_relocations_skip_oob(image, reloc_bytes, delta)
}

/// Patches `LZCNT`/`TZCNT` instructions in `.pdata` ranges on pre-Haswell CPUs
/// so they trap into Strata's VEH instead of silently misexecuting as `BSR`/`BSF`.
pub fn patch_pre_haswell_cnt_sites(
    code: &mut [u8],
    base_va: u64,
    pdata_ranges: &[(usize, usize)],
) -> crate::bmi_emu::LzcntPatchReport {
    let missing = crate::cpu_features::missing_console_features();
    let lack_lzcnt = missing.iter().any(|(f, _)| *f == "lzcnt");
    let lack_tzcnt = missing.iter().any(|(f, _)| *f == "bmi1");
    crate::bmi_emu::patch_lzcnt_tzcnt_in_code(code, base_va, pdata_ranges, lack_lzcnt, lack_tzcnt)
}

/// Performs a cross-platform PE dry-run load via [`crate::linux_loader`].
pub fn dry_run_portable_load(
    raw: &[u8],
    load_base: u64,
) -> Result<(usize, crate::linux_loader::LinuxBindReport), crate::linux_loader::LinuxLoadError> {
    crate::linux_loader::dry_run_linux_load(raw, load_base)
}

/// Pre-allocation PE section bounds & RVA overflow validator.
pub fn validate_pe_section_bounds(
    rva: u32,
    virt_size: u32,
    raw_off: u32,
    raw_size: u32,
    image_size: u32,
    file_len: usize,
) -> Result<(), &'static str> {
    let mapped_size = if virt_size == 0 { raw_size } else { virt_size };
    let end_rva = rva
        .checked_add(mapped_size)
        .ok_or("PE section RVA + size overflow")?;
    if end_rva > image_size {
        return Err("PE section exceeds SizeOfImage");
    }
    let raw_end = (raw_off as usize)
        .checked_add(raw_size as usize)
        .ok_or("PE section raw offset + size overflow")?;
    if raw_end > file_len {
        return Err("PE section raw data exceeds file length");
    }
    Ok(())
}

/// Returns `true` for 32-bit x86 PE images (`IMAGE_FILE_MACHINE_I386 = 0x014C`)
/// so side-by-side 32-bit DLLs can be skipped cleanly with a warning.
pub const fn is_pe32_machine(machine: u16) -> bool {
    machine == 0x014C
}

/// Decodes Windows Smart App Control / AppLocker / signature-enforcement load
/// failures (`0xC0E90002`, Win32 `4551`, `577`, `1260`) into actionable text.
pub const fn decode_smart_app_control_error(code: u32) -> Option<&'static str> {
    match code {
        0xC0E9_0002 | 4551 | 0x8007_11C7 => {
            Some("Blocked by Windows Smart App Control (error 4551 / 0xC0E90002)")
        }
        577 => Some("Windows cannot verify the digital signature for this file (error 577)"),
        1260 => Some("Blocked by Group Policy / AppLocker (error 1260)"),
        _ => None,
    }
}

#[cfg(windows)]
unsafe extern "system" {
    fn LoadLibraryA(name: *const i8) -> *mut c_void;
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
    fn GetProcAddress(module: *mut c_void, name: *const i8) -> *const c_void;
    fn GetLastError() -> u32;
    fn SetLastError(code: u32);
    fn VirtualProtect(
        addr: *mut c_void,
        size: usize,
        new_protect: u32,
        old_protect: *mut u32,
    ) -> i32;
}

const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const DLL_PROCESS_DETACH: u32 = 0;
pub const DLL_PROCESS_ATTACH: u32 = 1;
pub const DLL_THREAD_ATTACH: u32 = 2;
pub const DLL_THREAD_DETACH: u32 = 3;

const FILE_CHARACTERISTICS: usize = 22;
const FILE_DLL: u16 = 0x2000;
const OPT_ENTRY_POINT: usize = 16;
const OPT_CHECKSUM: usize = 64;
const OPT_DLL_CHARACTERISTICS: usize = 70;
const OPT_NUM_DIRS: usize = 108;
const OPT_DIRS: usize = 112;
const DLLCHAR_FORCE_INTEGRITY: u16 = 0x0080;
const DIR_IMPORT: usize = 1;
const DIR_SECURITY: usize = 4;
const DIR_BOUND_IMPORT: usize = 11;
const REL_BASED_DIR64: u16 = 10;
const IMPORT_DESCRIPTOR_LEN: usize = 20;

#[derive(Debug, Error)]
pub enum MapError {
    #[error(transparent)]
    Pe(#[from] PeError),
    #[error("cannot prepare image: {0}")]
    Prepare(&'static str),
    #[error("cannot write prepared image {}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("cannot read title file {}: {source}", path.display())]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(
        "unsupported machine type 0x{machine:04X} (Strata loads x86-64 images only; expected 0x8664)"
    )]
    WrongMachine { machine: u16 },
    #[error("{} is already loaded in this process", path.display())]
    AlreadyLoaded { path: PathBuf },
    #[error("Windows loader rejected {} (error {code}){}", path.display(), decode_smart_app_control_error(*code).map(|m| format!(": {m}")).unwrap_or_default())]
    LoadFailed { path: PathBuf, code: u32 },
    #[error("PE section '{name}' failed bounds validation: {reason}")]
    InvalidSection { name: String, reason: &'static str },
    #[error("skipped 32-bit PE image")]
    Pe32Skipped,
    #[error("static TLS setup failed: {0}")]
    Tls(&'static str),
    #[error("entry point execution failed: {0}")]
    ExecFailed(String),
    #[error("cannot bind imports: {0}")]
    Bind(String),
    #[error("DLL_PROCESS_ATTACH of {module} failed: {reason}")]
    AttachFailed { module: String, reason: String },
}

#[derive(Debug, Default)]
pub struct BindReport {
    pub resolved_hle: usize,
    pub resolved_host: usize,
    /// Bound to an export of a DLL the title ships.
    pub resolved_title: usize,
    pub deferred_title_local: usize,
    /// `dll!function` of every import bound to a stub because it was left to a
    /// title DLL that was not available (see `deferred_title_local`).
    pub deferred: Vec<String>,
    pub unresolved: Vec<String>,
}

impl BindReport {
    /// Imports bound to a stub instead of an implementation: calling one does
    /// not perform the requested operation.
    pub fn stubbed(&self) -> usize {
        self.unresolved.len() + self.deferred.len()
    }

    /// Imports bound to an implementation (HLE, host or title DLL).
    pub fn bound(&self) -> usize {
        self.resolved_hle + self.resolved_host + self.resolved_title
    }
}

/// A PE32+ title mapped by the Windows loader, with its IAT bound to Strata
/// HLE and the host.
pub struct MappedImage {
    pub module: *mut c_void,
    pub base: *mut u8,
    pub size: usize,
    pub entry_point: usize,
    /// `SizeOfStackReserve` from the PE header.
    pub stack_reserve: usize,
    /// DIR64 relocations the OS applied (0 when mapped at its preferred base).
    pub relocations_applied: usize,
    pub bind_report: BindReport,
    pub tls: Option<TlsSetup>,
    /// The patched copy handed to the loader.
    pub path: PathBuf,
    /// `IMAGE_FILE_DLL`: `entry_point` is `DllMain`.
    pub is_dll: bool,
    pub exports: Vec<crate::pe::ExportFunc>,
    /// Imported DLL names from the PE import directory (for PC-exe detection and diagnostics).
    pub import_dlls: Vec<String>,
    /// The Windows loader tells this image of every thread (entry thunk in place).
    pub thread_notices: bool,
    /// [`AttachState`] as a `u8`, shared with the entry thunk's target.
    attached: std::sync::Arc<AtomicU8>,
    /// `(rva, insn)` sites patched to `UD2`, registered at `base` while mapped.
    patched_cnt_sites: Vec<(u32, crate::bmi_emu::BmiInsn)>,
    /// The OS mapping was released early by [`Self::release_mapping`].
    released: AtomicBool,
}

/// Where an image is in its process-attach lifecycle.
///
/// Thread notifications reach only an [`AttachState::Attached`] image: a
/// thread that starts while `DllMain(DLL_PROCESS_ATTACH)` is still running is
/// not told of itself before the image's process attach has completed, and
/// none is told once process detach has begun.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AttachState {
    Detached = 0,
    Attaching = 1,
    Attached = 2,
    Detaching = 3,
}

impl AttachState {
    fn load(cell: &AtomicU8) -> Self {
        match cell.load(Ordering::SeqCst) {
            1 => Self::Attaching,
            2 => Self::Attached,
            3 => Self::Detaching,
            _ => Self::Detached,
        }
    }
}

/// The stage of loading or running an image an error or diagnostic belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadStage {
    /// Reading and parsing headers, directories and section tables.
    Parse,
    /// Rewriting the copy handed to the OS loader.
    Prepare,
    /// Writing the prepared copy and mapping it with the OS loader.
    Map,
    /// Binding the import address table.
    Bind,
    /// Static TLS setup.
    Tls,
    /// `DLL_PROCESS_ATTACH` (TLS callbacks and `DllMain`).
    Attach,
    /// Running the entry point.
    Entry,
}

impl std::fmt::Display for LoadStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Parse => "parse",
            Self::Prepare => "prepare",
            Self::Map => "map",
            Self::Bind => "bind",
            Self::Tls => "tls",
            Self::Attach => "attach",
            Self::Entry => "entry",
        })
    }
}

impl MapError {
    /// The load stage that failed, for per-stage diagnostics.
    pub fn stage(&self) -> LoadStage {
        match self {
            Self::Pe(_)
            | Self::InvalidSection { .. }
            | Self::Pe32Skipped
            | Self::WrongMachine { .. }
            | Self::Read { .. } => LoadStage::Parse,
            Self::Prepare(_) => LoadStage::Prepare,
            Self::Io { .. } | Self::AlreadyLoaded { .. } | Self::LoadFailed { .. } => {
                LoadStage::Map
            }
            Self::Bind(_) => LoadStage::Bind,
            Self::Tls(_) => LoadStage::Tls,
            Self::AttachFailed { .. } => LoadStage::Attach,
            Self::ExecFailed(_) => LoadStage::Entry,
        }
    }
}

// SAFETY: the pointers name process-global memory (the mapped image); the
// value carries no thread affinity.
unsafe impl Send for MappedImage {}
unsafe impl Sync for MappedImage {}

impl MappedImage {
    /// Prepare `bytes`, map them with the Windows loader, bind the IAT and
    /// set up static TLS. Nothing in the title runs yet. Title-local DLLs
    /// are not looked for (see [`crate::title::load_title`]).
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, MapError> {
        Self::load_with(bytes, &mut HostResolver)
    }

    /// Address of an export (`name` or `ordinal#N`). Returns `None` for forwarded exports.
    pub fn export(&self, func: &str) -> Option<usize> {
        let entry = self.export_entry(func)?;
        if entry.forwarder.is_some() || entry.rva == 0 {
            return None;
        }
        Some(self.base as usize + entry.rva as usize)
    }

    /// Forwarder string of an export (`name` or `ordinal#N`), if it is forwarded.
    pub fn export_forwarder(&self, func: &str) -> Option<&str> {
        self.export_entry(func)?.forwarder.as_deref()
    }

    fn export_entry(&self, func: &str) -> Option<&crate::pe::ExportFunc> {
        if let Some(ord) = func.strip_prefix("ordinal#") {
            let ord: u16 = ord.parse().ok()?;
            self.exports.iter().find(|e| e.ordinal == u32::from(ord))
        } else {
            self.exports
                .iter()
                .find(|e| !e.name.is_empty() && e.name == func)
        }
    }

    /// As [`Self::load_from_bytes`], with `resolver` deciding every import.
    pub fn load_with(bytes: &[u8], resolver: &mut dyn ImportResolver) -> Result<Self, MapError> {
        Self::load_inner(bytes, None, resolver)
    }

    /// As [`Self::load_with`], taking ownership of the raw PE buffer so it can
    /// be dropped immediately after `LoadLibraryExW` before `patch_iat` and
    /// recursive title-DLL loading.
    pub fn load_with_owned(
        bytes: Vec<u8>,
        resolver: &mut dyn ImportResolver,
    ) -> Result<Self, MapError> {
        Self::load_inner(&[], Some(bytes), resolver)
    }

    fn load_inner(
        borrowed: &[u8],
        mut owned: Option<Vec<u8>>,
        resolver: &mut dyn ImportResolver,
    ) -> Result<Self, MapError> {
        let bytes: &[u8] = owned.as_deref().unwrap_or(borrowed);
        if bytes.len() >= 0x40 && &bytes[0..2] == b"MZ" {
            let e_lfanew = u32::from_le_bytes(bytes[0x3c..0x40].try_into().unwrap()) as usize;
            if let Some(m_end) = e_lfanew.checked_add(6)
                && m_end <= bytes.len()
                && &bytes[e_lfanew..e_lfanew + 4] == b"PE\0\0"
            {
                let machine = u16::from_le_bytes([bytes[e_lfanew + 4], bytes[e_lfanew + 5]]);
                if is_pe32_machine(machine) {
                    return Err(MapError::Pe32Skipped);
                }
                if machine != 0x8664 {
                    return Err(MapError::WrongMachine { machine });
                }
            }
        }
        let pe = parse_pe64(bytes)?;
        crate::pe::validate_entry_rva(&pe)?;
        for sec in &pe.sections {
            if let Err(reason) = validate_pe_section_bounds(
                sec.virtual_addr,
                sec.virtual_size,
                sec.raw_offset,
                sec.raw_size,
                pe.size_of_image,
                bytes.len(),
            ) {
                return Err(MapError::InvalidSection {
                    name: sec.name.clone(),
                    reason,
                });
            }
        }

        // Walk and sort DIR64 relocations once for the whole load (shared
        // across pre-Haswell patching, relocation count, and TlsSetup).
        let mut reloc_targets = Vec::new();
        for_each_dir64_reloc(bytes, &pe, |_, rva| reloc_targets.push(rva));
        reloc_targets.sort_unstable();

        // Key the cached prepared DLL by (blake3(original), PREP_VERSION, cpu_patch_flags, rt_preset)
        // under `config.cache_dir/images`. On a warm hit with no CPU instruction
        // patches, a metadata length check avoids both re-preparing (~115 MB copy)
        // and reading the cached DLL back from disk.
        let original_hash = blake3::hash(bytes);
        crate::title_fixes::note_image(&pe, &original_hash);
        let patch_flags = cpu_patch_flags();
        let rt_preset = crate::bvh_builder::RtQualityPreset::from_env();
        let path = prepared_image_cache_path(
            &original_hash,
            PREP_VERSION,
            patch_flags,
            rt_preset,
            bytes.len(),
        );
        let (original_callbacks, notify_slot_rva, patched_cnt_sites) = if patch_flags == 0
            && let Some((expected_slot, expected_len)) = expected_notify_slot_and_len(bytes, &pe)
            && std::fs::metadata(&path).is_ok_and(|m| m.len() == expected_len as u64)
        {
            let original_callbacks = read_original_tls_callbacks(bytes, &pe)?;
            (original_callbacks, expected_slot, Vec::new())
        } else {
            let prepared = prepare_image_with_relocs(bytes, &pe, Some(&reloc_targets))?;
            write_cached_image_if_absent(&path, &prepared.bytes)?;
            let Prepared {
                bytes: prepared_bytes,
                original_callbacks,
                notify_slot_rva,
                patched_cnt_sites,
            } = prepared;
            drop(prepared_bytes);
            (original_callbacks, notify_slot_rva, patched_cnt_sites)
        };

        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a NUL-terminated path.
        if !unsafe { GetModuleHandleW(wide.as_ptr()) }.is_null() {
            // Its TLS index and IAT were already rewritten by the first load.
            return Err(MapError::AlreadyLoaded { path });
        }
        // Release the run-start preferred-base reservation right before
        // `LoadLibraryExW` so the OS maps the title at its preferred VA.
        release_startup_pe_reservation(pe.image_base);
        // SAFETY: as above. The image has no imports and no entry point, so
        // the loader runs none of its code.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0) };
        // Free the raw PE buffer immediately after `LoadLibraryExW` before
        // `patch_iat` and recursive title-DLL loads to cut peak RAM (~230 MB).
        drop(owned.take());
        if module.is_null() {
            // SAFETY: no preconditions.
            let code = unsafe { GetLastError() };
            return Err(MapError::LoadFailed { path, code });
        }

        let base = module as *mut u8;
        crate::bmi_emu::register_patched_cnt_sites(base as u64, &patched_cnt_sites);
        let size = pe.size_of_image as usize;
        // From here on `image`'s `Drop` unmaps the module and unregisters the
        // patch sites, so every early return below cleans up after itself.
        let relocated = base as u64 != pe.image_base;
        let import_dlls = pe.imports.iter().map(|d| d.dll_name.clone()).collect();
        let mut image = Self {
            module,
            base,
            size,
            entry_point: if pe.entry_rva != 0 {
                base as usize + pe.entry_rva as usize
            } else {
                0
            },
            stack_reserve: usize::try_from(pe.stack_reserve).unwrap_or(0),
            relocations_applied: if relocated { reloc_targets.len() } else { 0 },
            bind_report: BindReport::default(),
            tls: None,
            path,
            is_dll: pe.is_dll,
            exports: pe.exports.clone(),
            import_dlls,
            thread_notices: false,
            attached: std::sync::Arc::new(AtomicU8::new(AttachState::Detached as u8)),
            patched_cnt_sites,
            released: AtomicBool::new(false),
        };
        resolver.mapped(&image, &pe);
        // SAFETY: the image is mapped at `base` and nothing runs it yet.
        image.bind_report = unsafe { patch_iat(&pe, base, size, resolver) }?;
        // SAFETY: as above.
        image.tls = unsafe {
            TlsSetup::init_for_loaded_image(base, &pe, original_callbacks, &reloc_targets)
        }
        .map_err(MapError::Tls)?;
        if let (false, Some(tls)) = (pe.is_dll, &image.tls) {
            crate::tls::note_title_index(tls.os_index);
        }
        if let Some(slot) = notify_slot_rva {
            notify_targets()
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    base as usize,
                    NotifyTarget {
                        module: module as usize,
                        callbacks: image
                            .tls
                            .as_ref()
                            .map(|t| t.callbacks.clone())
                            .unwrap_or_default(),
                        dll_main: (pe.is_dll && image.entry_point != 0)
                            .then_some(image.entry_point),
                        attached: image.attached.clone(),
                    },
                );
            // SAFETY: the slot is inside the image's `.strata` section, which
            // lies past the original `SizeOfImage`.
            image.thread_notices = unsafe {
                write_iat_slots(
                    base,
                    slot as usize + 8,
                    slot as usize,
                    &[entry_notify as *const () as usize],
                )
            };
            if !image.thread_notices {
                return Err(MapError::Tls("cannot install thread notification callback"));
            }
        }
        Ok(image)
    }

    /// Run the image's TLS callbacks with `DLL_PROCESS_ATTACH` on the calling
    /// thread, the first time only (as the Windows loader would before the
    /// entry point). [`Self::execute_entry_point`] calls this itself.
    ///
    /// For a DLL this is the whole Windows-loader attach: TLS callbacks, then
    /// `DllMain(DLL_PROCESS_ATTACH)`. Returns `false` if `DllMain` refused;
    /// the image is then detached again and receives no thread notices.
    ///
    /// The image counts as attached only once the notification has returned
    /// successfully. A nested call while the attach is still running (its
    /// `DllMain` loading itself) returns `true`, as a nested `LoadLibrary` of
    /// a module being initialized does. Callers serialize attaches of one
    /// image (Strata's title loader does so under its loader lock).
    ///
    /// # Safety
    /// The callbacks are title code: the IAT must be bound to what they need.
    pub unsafe fn attach(&self) -> bool {
        match self.attached.compare_exchange(
            AttachState::Detached as u8,
            AttachState::Attaching as u8,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(_) => {}
            Err(state) => return state != AttachState::Detaching as u8,
        }
        // SAFETY: forwarded from the caller.
        let ok = unsafe { self.notify(DLL_PROCESS_ATTACH) };
        let next = if ok {
            AttachState::Attached
        } else {
            AttachState::Detached
        };
        self.attached.store(next as u8, Ordering::SeqCst);
        ok
    }

    /// Detaches an attached image by running TLS callbacks and `DllMain` with
    /// `DLL_PROCESS_DETACH` (once). Thread notices stop before the detach
    /// notification runs. Does nothing for an image that is not attached.
    ///
    /// # Safety
    /// The image's imports must still be valid.
    pub unsafe fn detach(&self) {
        unsafe { self.detach_with_reserved(std::ptr::null_mut()) };
    }

    /// Sends process-termination notifications while the image remains mapped.
    ///
    /// # Safety
    /// The image's imports must still be valid.
    pub(crate) unsafe fn detach_at_exit(&self) {
        unsafe { self.detach_with_reserved(std::ptr::without_provenance_mut(1)) };
    }

    unsafe fn detach_with_reserved(&self, reserved: *mut c_void) {
        if self
            .attached
            .compare_exchange(
                AttachState::Attached as u8,
                AttachState::Detaching as u8,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_err()
        {
            return;
        }
        // SAFETY: forwarded from the caller.
        let _ = unsafe { self.notify_with_reserved(DLL_PROCESS_DETACH, reserved) };
        self.attached
            .store(AttachState::Detached as u8, Ordering::SeqCst);
    }

    /// Tells the image of a thread or process event as the Windows loader
    /// would: TLS callbacks, then (for a DLL with an entry point) `DllMain`.
    /// Returns `DllMain`'s answer (`true` when there is none).
    ///
    /// # Safety
    /// The image's imports must be bound.
    pub unsafe fn notify(&self, reason: u32) -> bool {
        unsafe { self.notify_with_reserved(reason, std::ptr::null_mut()) }
    }

    unsafe fn notify_with_reserved(&self, reason: u32, reserved: *mut c_void) -> bool {
        if let Some(tls) = &self.tls {
            // SAFETY: forwarded from the caller.
            unsafe { run_tls_callbacks(self.module as usize, &tls.callbacks, reason, reserved) };
        }
        if self.is_dll && self.entry_point != 0 {
            type DllMain = unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32;
            // SAFETY: a DLL's entry point is its DllMain.
            let main: DllMain = unsafe { std::mem::transmute(self.entry_point) };
            return unsafe { main(self.module, reason, reserved) } != 0;
        }
        true
    }

    /// Whether [`Self::attach`] has completed successfully (and no detach
    /// has started since).
    pub fn is_attached(&self) -> bool {
        self.attach_state() == AttachState::Attached
    }

    /// The image's current attach state.
    pub fn attach_state(&self) -> AttachState {
        AttachState::load(&self.attached)
    }

    /// Runs the TLS callbacks for `DLL_PROCESS_ATTACH` (once) on the calling
    /// thread, without `DllMain`. For an executable's main thread.
    ///
    /// # Safety
    /// The image's imports must be bound.
    pub unsafe fn attach_main_thread(&self) {
        if self
            .attached
            .compare_exchange(
                AttachState::Detached as u8,
                AttachState::Attaching as u8,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_err()
        {
            return;
        }
        if let Some(tls) = &self.tls {
            // SAFETY: forwarded from the caller.
            unsafe {
                run_tls_callbacks(
                    self.module as usize,
                    &tls.callbacks,
                    DLL_PROCESS_ATTACH,
                    std::ptr::null_mut(),
                )
            };
        }
        self.attached
            .store(AttachState::Attached as u8, Ordering::SeqCst);
    }

    /// Unmaps the image ahead of `Drop`, for an owner that cannot drop it (a
    /// title module that other threads may still name). Afterwards the image
    /// is no longer attached, receives no thread notices, and no address in
    /// it may be used. Idempotent.
    ///
    /// # Safety
    /// No code or data of the image may be in use or used again.
    pub unsafe fn release_mapping(&self) {
        if self.released.swap(true, Ordering::SeqCst) {
            return;
        }
        self.attached
            .store(AttachState::Detached as u8, Ordering::SeqCst);
        self.unregister_and_unmap();
    }

    /// Stack for the title's main thread: the header's `SizeOfStackReserve`,
    /// never below the 8 MiB the console gives it, at most 1 GiB.
    pub fn guest_stack_size(&self) -> usize {
        self.stack_reserve.clamp(8 * 1024 * 1024, 1 << 30)
    }

    /// Whether [`Self::release_mapping`] has unmapped the image.
    pub fn is_released(&self) -> bool {
        self.released.load(Ordering::SeqCst)
    }

    fn unregister_and_unmap(&self) {
        notify_targets()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(self.base as usize));
        crate::bmi_emu::unregister_patched_cnt_sites(self.base as u64, &self.patched_cnt_sites);
        if !self.module.is_null() {
            // SAFETY: loaded by `load_with`; `tls` (and its thunk page)
            // is dropped after this, once no code of the image remains.
            unsafe { FreeLibrary(self.module) };
        }
    }

    /// Execute the mapped image's entry point on a dedicated thread with
    /// Strata's console instruction exception handler (`VehGuard`) installed,
    /// after running its TLS callbacks there.
    ///
    /// # Safety
    /// The mapped image must contain valid x86-64 machine code at `entry_point`
    /// using the Windows x64 ABI (`extern "system" fn() -> i32`).
    pub unsafe fn execute_entry_point(&self) -> Result<i32, MapError> {
        if self.entry_point == 0 || self.base.is_null() {
            return Err(MapError::ExecFailed(
                "image has no valid entry point".into(),
            ));
        }
        let ep = self.entry_point;
        let module = self.module as usize;
        let base = self.base as usize;
        // The header's stack reservation, never below the 8 MiB floor Strata
        // always gave the guest main thread.
        let stack = self.guest_stack_size();
        // The guest thread runs the attach callbacks itself; the image counts
        // as attached from here, as `attach_main_thread` would mark it.
        let first = self
            .attached
            .compare_exchange(
                AttachState::Detached as u8,
                AttachState::Attached as u8,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok();
        let callbacks = if first {
            self.tls
                .as_ref()
                .map(|t| t.callbacks.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let handle = std::thread::Builder::new()
            .name("strata-guest-main".into())
            .stack_size(stack)
            .spawn(move || {
                let _veh = VehGuard::install();
                // Windows starts an executable with `PEB.ImageBaseAddress` at
                // its image (`GetModuleHandle(NULL)`, NULL-module resources).
                // SAFETY: the PEB of this process is always mapped.
                let previous_base = unsafe { set_peb_image_base(base) };
                // SAFETY: forwarded from the caller.
                unsafe {
                    run_tls_callbacks(module, &callbacks, DLL_PROCESS_ATTACH, std::ptr::null_mut())
                };
                // An executable's entry point receives the PEB in `rcx`.
                let entry_fn: unsafe extern "system" fn(*mut c_void) -> i32 =
                    unsafe { std::mem::transmute(ep) };
                let code = unsafe { entry_fn(current_peb()) };
                // Only reached when the entry point returns (a title normally
                // ends in `ExitProcess`): hand the host its own image back.
                unsafe { set_peb_image_base(previous_base) };
                code
            })
            .map_err(|e| MapError::ExecFailed(e.to_string()))?;

        handle
            .join()
            .map_err(|_| MapError::ExecFailed("guest entry thread panicked".into()))
    }
}

/// This thread's PEB (`gs:[0x60]`).
pub(crate) fn current_peb() -> *mut c_void {
    let p: *mut c_void;
    // SAFETY: reads the TEB's PEB pointer.
    unsafe {
        core::arch::asm!("mov {}, gs:[0x60]", out(reg) p, options(nostack, readonly, preserves_flags));
    }
    p
}

/// Sets `PEB.ImageBaseAddress` (offset 0x10); returns the previous value.
///
/// # Safety
/// `base` must be the base of the mapped title image.
pub(crate) unsafe fn set_peb_image_base(base: usize) -> usize {
    let peb = current_peb() as *mut usize;
    if peb.is_null() {
        return 0;
    }
    // SAFETY: the PEB is writable process memory; the field is a pointer.
    unsafe {
        let field = peb.byte_add(0x10);
        let previous = field.read();
        field.write(base);
        previous
    }
}

impl Drop for MappedImage {
    fn drop(&mut self) {
        if !self.released.swap(true, Ordering::SeqCst) {
            self.unregister_and_unmap();
        }
    }
}

/// # Safety
/// Each callback is title code taking `(module, reason, reserved)`.
unsafe fn run_tls_callbacks(
    module: usize,
    callbacks: &[usize],
    reason: u32,
    reserved: *mut c_void,
) {
    type TlsCallback = unsafe extern "system" fn(*mut c_void, u32, *mut c_void);
    for &cb in callbacks {
        // SAFETY: forwarded from the caller.
        let callback: TlsCallback = unsafe { std::mem::transmute(cb) };
        unsafe { callback(module as *mut c_void, reason, reserved) };
    }
}

/// A patched copy of a title image and what Strata needs from the original.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub bytes: Vec<u8>,
    /// `AddressOfCallBacks` as the original had it (a VA; 0 if none).
    pub original_callbacks: u64,
    /// RVA of the entry thunk's target slot (see [`add_notify_thunk`]); `None`
    /// when the headers had no room for one more section.
    pub notify_slot_rva: Option<u32>,
    /// Pre-Haswell `LZCNT`/`TZCNT` sites patched to `UD2`, stored as `(rva, BmiInsn)`
    /// so they can be registered against the actual mapped base after `LoadLibraryExW`.
    pub patched_cnt_sites: Vec<(u32, crate::bmi_emu::BmiInsn)>,
}

/// Patch a copy of `bytes` into a DLL the Windows loader maps but does not
/// run. Returns the copy and the original `AddressOfCallBacks` VA (0 if none).
///
/// - `IMAGE_FILE_DLL` set and entry point cleared: mapped like a DLL, nothing called;
/// - import directory pointed at an empty descriptor, bound imports cleared:
///   Strata binds the original slots;
/// - TLS callback pointer cleared (and its relocation made a no-op so the 0
///   survives a rebase): the OS still allocates static TLS, but callbacks run
///   only when Strata calls them, after binding;
/// - `FORCE_INTEGRITY`, checksum and certificate cleared: the copy is unsigned.
pub fn prepare_image(bytes: &[u8], pe: &Pe64Info) -> Result<Prepared, MapError> {
    prepare_image_with_relocs(bytes, pe, None)
}

fn prepare_image_with_relocs(
    bytes: &[u8],
    pe: &Pe64Info,
    precomputed_reloc_targets: Option<&[u32]>,
) -> Result<Prepared, MapError> {
    let mut out = bytes.to_vec();
    let pe_off = u32_at(bytes, 0x3c) as usize;
    let opt = pe_off + 24;

    let chars = u16_at(&out, pe_off + FILE_CHARACTERISTICS) | FILE_DLL;
    put(
        &mut out,
        pe_off + FILE_CHARACTERISTICS,
        &chars.to_le_bytes(),
    )?;
    put(&mut out, opt + OPT_ENTRY_POINT, &0u32.to_le_bytes())?;
    put(&mut out, opt + OPT_CHECKSUM, &0u32.to_le_bytes())?;
    let dll_chars = u16_at(&out, opt + OPT_DLL_CHARACTERISTICS) & !DLLCHAR_FORCE_INTEGRITY;
    put(
        &mut out,
        opt + OPT_DLL_CHARACTERISTICS,
        &dll_chars.to_le_bytes(),
    )?;

    let num_dirs = u32_at(&out, opt + OPT_NUM_DIRS) as usize;
    if num_dirs <= DIR_IMPORT {
        return Err(MapError::Prepare("no import directory slot"));
    }
    for dir in [DIR_SECURITY, DIR_BOUND_IMPORT] {
        if dir < num_dirs {
            put(&mut out, opt + OPT_DIRS + dir * 8, &[0; 8])?;
        }
    }
    // The import directory points at an empty descriptor rather than being
    // cleared: Windows skips an image's static TLS setup when it has no
    // import directory at all.
    let empty = find_empty_import_descriptor(bytes, pe).ok_or(MapError::Prepare(
        "no 20 zero bytes for an empty import descriptor",
    ))?;
    put(
        &mut out,
        opt + OPT_DIRS + DIR_IMPORT * 8,
        &empty.to_le_bytes(),
    )?;
    put(
        &mut out,
        opt + OPT_DIRS + DIR_IMPORT * 8 + 4,
        &(IMPORT_DESCRIPTOR_LEN as u32).to_le_bytes(),
    )?;

    let mut original_callbacks = 0;
    if pe.tls_dir_rva != 0 {
        let field_rva = pe
            .tls_dir_rva
            .checked_add(TLS_DIR_CALLBACKS_OFFSET as u32)
            .ok_or(MapError::Prepare("TLS directory RVA overflow"))?;
        pe.validate_write_target(HeaderWriteTarget::TlsIndex, u64::from(field_rva), 8)
            .map_err(|_| MapError::Prepare("TLS directory write targets PE headers"))?;
        let field = rva_to_offset(&pe.sections, field_rva)
            .filter(|&o| o + 8 <= out.len())
            .ok_or(MapError::Prepare("TLS directory is outside the file"))?;
        original_callbacks = u64_at(&out, field);
        put(&mut out, field, &0u64.to_le_bytes())?;
        neutralize_dir64_reloc(&mut out, pe, field_rva);
    }
    // Pre-Haswell `LZCNT`/`TZCNT` sites in executable sections, found with
    // bounds-checked ranges so malformed section tables cannot panic. Console-only
    // instructions (`clzero`, ...) are emulated exactly by the VEH, never
    // byte-rewritten here (see `patch.rs`).
    const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    let mut exec_sections = Vec::new();
    for sec in &pe.sections {
        if sec.characteristics & SCN_MEM_EXECUTE != 0 && sec.raw_size > 0 {
            let start = sec.raw_offset as usize;
            // Only `VirtualSize` bytes of a section are mapped: file bytes
            // past it never execute and their "RVAs" belong to what follows.
            let mapped = if sec.virtual_size == 0 {
                sec.raw_size
            } else {
                sec.raw_size.min(sec.virtual_size)
            };
            if let Some(end) = start.checked_add(mapped as usize)
                && end <= out.len()
            {
                exec_sections.push((start, end, sec.virtual_addr));
            }
        }
    }
    let missing = crate::cpu_features::missing_console_features();
    let lack_lzcnt = missing.iter().any(|(f, _)| *f == "lzcnt");
    let lack_tzcnt = missing.iter().any(|(f, _)| *f == "bmi1");
    let patched_cnt_sites = if (lack_lzcnt || lack_tzcnt) && !exec_sections.is_empty() {
        // Bytes the OS loader rebases are pointers, not instructions: a
        // pattern overlapping one must not be patched (the rebase would also
        // corrupt the `UD2`).
        let owned_targets;
        let reloc_targets: &[u32] = if let Some(targets) = precomputed_reloc_targets {
            targets
        } else {
            let mut v = Vec::new();
            for_each_dir64_reloc(bytes, pe, |_, rva| v.push(rva));
            v.sort_unstable();
            owned_targets = v;
            &owned_targets
        };
        // Exact: each `.pdata` function is walked on real instruction
        // boundaries; only bytes the walk cannot vouch for fall back to the
        // bytewise heuristic (reported below).
        let functions = crate::pe::runtime_function_ranges(bytes, pe);
        let (report, sites) = crate::bmi_emu::patch_lzcnt_tzcnt_exact(
            &mut out,
            &exec_sections,
            &functions,
            lack_lzcnt,
            lack_tzcnt,
            true,
            |rva, len| !overlaps_dir64_target(reloc_targets, rva, len),
        );
        if report.uncertain_functions > 0 || report.unpatchable_sites > 0 {
            crate::crash::log_line(&format!(
                "lzcnt/tzcnt patching: {} exact functions, {} uncertain (first RVAs {:x?}), {} heuristic sites, {} unpatchable sites",
                report.exact_functions,
                report.uncertain_functions,
                report.uncertain_rvas,
                report.heuristic_sites,
                report.unpatchable_sites,
            ));
        }
        sites
    } else {
        Vec::new()
    };
    let _ = crate::title_hooks::apply_title_image_patches(&mut out, None);
    let notify_slot_rva = add_notify_thunk(&mut out, pe)?;
    Ok(Prepared {
        bytes: out,
        original_callbacks,
        notify_slot_rva,
        patched_cnt_sites,
    })
}

/// Entry thunk: `DllMain`-shaped, jumps to the 64-bit target in the slot at
/// +0x20, or returns TRUE while the slot is still 0 (the loader's own
/// `DLL_PROCESS_ATTACH`, before Strata fills the slot in).
///
/// ```text
/// mov rax, [rip+0x19]  ; 48 8B 05 19 00 00 00
/// test rax, rax        ; 48 85 C0
/// jz +2                ; 74 02
/// jmp rax              ; FF E0
/// mov eax, 1           ; B8 01 00 00 00
/// ret                  ; C3
/// ```
const NOTIFY_THUNK: [u8; 20] = [
    0x48, 0x8B, 0x05, 0x19, 0x00, 0x00, 0x00, 0x48, 0x85, 0xC0, 0x74, 0x02, 0xFF, 0xE0, 0xB8, 0x01,
    0x00, 0x00, 0x00, 0xC3,
];
const NOTIFY_SLOT_OFFSET: u32 = 0x20;
const SCN_CODE_EXEC_READ: u32 = 0x6000_0020;

/// Appends a `.strata` section holding [`NOTIFY_THUNK`] and makes it the
/// image's entry point, so the Windows loader tells the image of every
/// thread that starts or ends in the process (host-created ones too), as it
/// would a DLL. Returns the slot's RVA, or `None` (no thunk) when the
/// headers have no free room for another section header.
fn add_notify_thunk(out: &mut Vec<u8>, pe: &Pe64Info) -> Result<Option<u32>, MapError> {
    let pe_off = u32_at(out, 0x3c) as usize;
    let opt = pe_off + 24;
    let nsec = u16_at(out, pe_off + 6) as usize;
    let table = opt + u16_at(out, pe_off + 20) as usize;
    let new_hdr = table + nsec * 40;
    let headers_end = (pe.size_of_headers as usize).min(out.len());
    let first_raw = pe
        .sections
        .iter()
        .map(|s| s.raw_offset as usize)
        .filter(|&o| o != 0)
        .min()
        .unwrap_or(headers_end);
    if new_hdr + 40 > headers_end.min(first_raw)
        || out[new_hdr..new_hdr + 40].iter().any(|&b| b != 0)
    {
        return Ok(None);
    }
    let section_align = u32_at(out, opt + 32).max(0x1000);
    let file_align = u32_at(out, opt + 36).max(0x200);
    let va = pe.size_of_image.next_multiple_of(section_align);
    let raw = (out.len() as u32).next_multiple_of(file_align);

    out.resize(raw as usize, 0);
    out.extend_from_slice(&NOTIFY_THUNK);
    out.resize((raw + file_align) as usize, 0);

    let mut hdr = [0u8; 40];
    hdr[0..7].copy_from_slice(b".strata");
    hdr[8..12].copy_from_slice(&0x40u32.to_le_bytes()); // VirtualSize
    hdr[12..16].copy_from_slice(&va.to_le_bytes());
    hdr[16..20].copy_from_slice(&file_align.to_le_bytes());
    hdr[20..24].copy_from_slice(&raw.to_le_bytes());
    hdr[36..40].copy_from_slice(&SCN_CODE_EXEC_READ.to_le_bytes());
    put(out, new_hdr, &hdr)?;
    put(out, pe_off + 6, &((nsec + 1) as u16).to_le_bytes())?;
    put(out, opt + 56, &(va + section_align).to_le_bytes())?; // SizeOfImage
    put(out, opt + OPT_ENTRY_POINT, &va.to_le_bytes())?;
    Ok(Some(va + NOTIFY_SLOT_OFFSET))
}

/// What the entry thunk forwards thread events to, per image base.
#[derive(Clone)]
struct NotifyTarget {
    module: usize,
    callbacks: Vec<usize>,
    /// The original `DllMain`, for DLLs.
    dll_main: Option<usize>,
    attached: std::sync::Arc<AtomicU8>,
}

fn notify_targets() -> &'static std::sync::RwLock<std::collections::HashMap<usize, NotifyTarget>> {
    static T: std::sync::OnceLock<
        std::sync::RwLock<std::collections::HashMap<usize, NotifyTarget>>,
    > = std::sync::OnceLock::new();
    T.get_or_init(Default::default)
}

/// The entry thunk's target: a thread starts or ends somewhere in the
/// process. Forwards `DLL_THREAD_ATTACH`/`DETACH` to an attached image's TLS
/// callbacks and `DllMain`. Process events are not forwarded: process attach
/// is [`MappedImage::attach`]'s, and title code is not run at host exit.
unsafe extern "system" fn entry_notify(
    module: *mut c_void,
    reason: u32,
    _reserved: *mut c_void,
) -> i32 {
    if reason != DLL_THREAD_ATTACH && reason != DLL_THREAD_DETACH {
        return 1;
    }
    if crate::title::process_detach_started() {
        return 1;
    }
    let target = notify_targets()
        .read()
        .ok()
        .and_then(|t| t.get(&(module as usize)).cloned());
    let Some(t) = target.filter(|t| AttachState::load(&t.attached) == AttachState::Attached) else {
        return 1;
    };
    // SAFETY: the image's imports are bound (it is attached).
    unsafe { run_tls_callbacks(t.module, &t.callbacks, reason, std::ptr::null_mut()) };
    if let Some(main) = t.dll_main {
        type DllMain = unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32;
        // SAFETY: the original entry point of a DLL is its DllMain.
        let f: DllMain = unsafe { std::mem::transmute(main) };
        unsafe { f(module, reason, std::ptr::null_mut()) };
    }
    1
}

/// Predicts `(notify_slot_rva, prepared_len)` from raw PE headers without
/// copying or mutating the image buffer, so warm cache hits can skip
/// `prepare_image` completely.
fn expected_notify_slot_and_len(bytes: &[u8], pe: &Pe64Info) -> Option<(Option<u32>, usize)> {
    if bytes.len() < 0x40 {
        return None;
    }
    let pe_off = u32_at(bytes, 0x3c) as usize;
    let opt = pe_off.checked_add(24)?;
    if opt + 40 > bytes.len() {
        return None;
    }
    let nsec = u16_at(bytes, pe_off + 6) as usize;
    let table = opt.checked_add(u16_at(bytes, pe_off + 20) as usize)?;
    let new_hdr = table.checked_add(nsec.checked_mul(40)?)?;
    let headers_end = (pe.size_of_headers as usize).min(bytes.len());
    let first_raw = pe
        .sections
        .iter()
        .map(|s| s.raw_offset as usize)
        .filter(|&o| o != 0)
        .min()
        .unwrap_or(headers_end);
    if new_hdr + 40 > headers_end.min(first_raw)
        || bytes[new_hdr..new_hdr + 40].iter().any(|&b| b != 0)
    {
        return Some((None, bytes.len()));
    }
    let section_align = u32_at(bytes, opt + 32).max(0x1000);
    let file_align = u32_at(bytes, opt + 36).max(0x200);
    let va = pe.size_of_image.next_multiple_of(section_align);
    let raw = u32::try_from(bytes.len())
        .ok()?
        .next_multiple_of(file_align);
    let expected_len = raw.checked_add(file_align)? as usize;
    Some((Some(va.checked_add(NOTIFY_SLOT_OFFSET)?), expected_len))
}

fn read_original_tls_callbacks(bytes: &[u8], pe: &Pe64Info) -> Result<u64, MapError> {
    if pe.tls_dir_rva == 0 {
        return Ok(0);
    }
    let field_rva = pe
        .tls_dir_rva
        .checked_add(TLS_DIR_CALLBACKS_OFFSET as u32)
        .ok_or(MapError::Prepare("TLS directory RVA overflow"))?;
    pe.validate_write_target(HeaderWriteTarget::TlsIndex, u64::from(field_rva), 8)
        .map_err(|_| MapError::Prepare("TLS directory write targets PE headers"))?;
    let field = rva_to_offset(&pe.sections, field_rva)
        .filter(|&o| o + 8 <= bytes.len())
        .ok_or(MapError::Prepare("TLS directory is outside the file"))?;
    Ok(u64_at(bytes, field))
}

/// RVA of 20 zero bytes in the file-backed part of a section. (Windows
/// ignores an import directory inside the headers, and with it the TLS setup.)
///
/// Fast path: jumps in O(1) directly to the import table's 20-byte zero
/// terminator (`import_dir_rva + imports.len() * 20`), falling back to a
/// linear section scan only when the image has no import directory or a
/// non-standard terminator.
fn find_empty_import_descriptor(bytes: &[u8], pe: &Pe64Info) -> Option<u32> {
    if bytes.len() >= 0x40 {
        let pe_off = u32_at(bytes, 0x3c) as usize;
        let opt = pe_off.saturating_add(24);
        if opt + OPT_DIRS + (DIR_IMPORT + 1) * 8 <= bytes.len() {
            let num_dirs = u32_at(bytes, opt + OPT_NUM_DIRS) as usize;
            if num_dirs > DIR_IMPORT {
                let imp_rva = u32_at(bytes, opt + OPT_DIRS + DIR_IMPORT * 8);
                if imp_rva != 0
                    && let Some(term_off) = u32::try_from(pe.imports.len())
                        .ok()
                        .and_then(|n| n.checked_mul(IMPORT_DESCRIPTOR_LEN as u32))
                    && let Some(term_rva) = imp_rva.checked_add(term_off)
                {
                    let in_mapped_section = pe.sections.iter().any(|s| {
                        let mapped = if s.virtual_size == 0 {
                            s.raw_size
                        } else {
                            s.raw_size.min(s.virtual_size)
                        };
                        let Some(rel) = term_rva.checked_sub(s.virtual_addr) else {
                            return false;
                        };
                        let Some(rel_end) = rel.checked_add(IMPORT_DESCRIPTOR_LEN as u32) else {
                            return false;
                        };
                        if rel_end > mapped {
                            return false;
                        }
                        let off = s.raw_offset as usize + rel as usize;
                        off + IMPORT_DESCRIPTOR_LEN <= bytes.len()
                            && bytes[off..off + IMPORT_DESCRIPTOR_LEN]
                                .iter()
                                .all(|&b| b == 0)
                    });
                    if in_mapped_section {
                        return Some(term_rva);
                    }
                }
            }
        }
    }
    pe.sections.iter().find_map(|s| {
        let start = s.raw_offset as usize;
        // Raw padding beyond VirtualSize is not part of the mapped section.
        // Referencing it can make the loader read the descriptor from a gap
        // or a different section after mapping the prepared image.
        let mapped = if s.virtual_size == 0 {
            s.raw_size
        } else {
            s.raw_size.min(s.virtual_size)
        };
        let len = mapped as usize;
        let end = start.saturating_add(len).min(bytes.len());
        (start.next_multiple_of(4)..end.saturating_sub(IMPORT_DESCRIPTOR_LEN - 1))
            .step_by(4)
            .find(|&off| {
                bytes[off..off + IMPORT_DESCRIPTOR_LEN]
                    .iter()
                    .all(|&b| b == 0)
            })
            .and_then(|off| u32::try_from(s.virtual_addr as usize + (off - start)).ok())
    })
}

fn put(out: &mut [u8], off: usize, value: &[u8]) -> Result<(), MapError> {
    out.get_mut(off..off + value.len())
        .ok_or(MapError::Prepare("header field is outside the file"))?
        .copy_from_slice(value);
    Ok(())
}

/// Returns `true` only for a simple bare DLL filename (no path separators,
/// drive prefixes, or `..` parent traversal).
pub fn is_simple_dll_filename(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains(':')
        && !name.contains("..")
}

/// Detects obvious PC-only `.exe` imports (imports PC graphics/windowing DLLs
/// without any Xbox/GDK console runtime DLLs).
pub fn looks_like_pc_exe(imports: &[&str]) -> bool {
    let has_pc = imports.iter().any(|d| {
        let lower = d.to_ascii_lowercase();
        matches!(lower.as_str(), "dxgi.dll" | "d3d11.dll" | "user32.dll")
    });
    let has_console = imports.iter().any(|d| {
        let lower = d.to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "xgameruntime.dll" | "xgameplatform.dll" | "d3d12_xs.dll" | "kernelx.dll"
        )
    });
    has_pc && !has_console
}

/// Validates a minimal SWF/GFx container header, rejecting truncated or
/// unrecognized headers. Returns the declared uncompressed length on success.
pub fn validate_swf_header(bytes: &[u8]) -> Result<u32, &'static str> {
    if bytes.len() < 8 {
        return Err("SWF/GFx header truncated (< 8 bytes)");
    }
    let magic = &bytes[0..3];
    if !matches!(magic, b"FWS" | b"CWS" | b"ZWS" | b"GFX" | b"CFX") {
        return Err("unrecognized SWF/GFx magic");
    }
    let declared_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if declared_len < 8 {
        return Err("SWF/GFx declared length < 8");
    }
    Ok(declared_len)
}

/// Walks the base relocation blocks in file `bytes`, calling `f` with the
/// file offset and target RVA of every DIR64 entry.
fn for_each_dir64_reloc(bytes: &[u8], pe: &Pe64Info, mut f: impl FnMut(usize, u32)) {
    if pe.reloc_dir_rva == 0 || pe.reloc_dir_size < 8 {
        return;
    }
    let Some(start) = rva_to_offset(&pe.sections, pe.reloc_dir_rva) else {
        return;
    };
    let end = start
        .saturating_add(pe.reloc_dir_size as usize)
        .min(bytes.len());
    let mut off = start;
    while off + 8 <= end {
        let page_rva = u32_at(bytes, off);
        let block_size = u32_at(bytes, off + 4) as usize;
        let Some(block_end) = off.checked_add(block_size) else {
            break;
        };
        if block_size < 8 || block_size % 2 != 0 || block_end > end {
            break;
        }
        let mut entry_off = off + 8;
        while entry_off + 2 <= block_end {
            let entry = u16_at(bytes, entry_off);
            if entry >> 12 == REL_BASED_DIR64
                && let Some(target_rva) = page_rva.checked_add(u32::from(entry & 0x0fff))
                && target_rva
                    .checked_add(8)
                    .is_some_and(|end_rva| end_rva <= pe.size_of_image)
            {
                f(entry_off, target_rva);
            }
            entry_off += 2;
        }
        off = block_end;
    }
}

/// Whether `[rva, rva + len)` overlaps any 8-byte DIR64 target in the sorted
/// `targets`.
pub(crate) fn overlaps_dir64_target(targets: &[u32], rva: u32, len: usize) -> bool {
    let start = u64::from(rva);
    let end = start + len as u64;
    // First target whose 8 bytes end after `start`.
    let first = targets.partition_point(|&t| u64::from(t) + 8 <= start);
    targets.get(first).is_some_and(|&t| u64::from(t) < end)
}

fn neutralize_dir64_reloc(out: &mut [u8], pe: &Pe64Info, target_rva: u32) {
    let mut hits = Vec::new();
    for_each_dir64_reloc(out, pe, |off, rva| {
        if rva == target_rva {
            hits.push(off);
        }
    });
    for off in hits {
        // Type 0 (`IMAGE_REL_BASED_ABSOLUTE`) is padding the loader skips.
        out[off..off + 2].copy_from_slice(&0u16.to_le_bytes());
    }
}

/// Locale-safe ASCII case-folding guard for Turkish (`tr-TR`) and Azerbaijani
/// (`az-AZ`) Windows locales, where locale-sensitive folding turns `'I'` into
/// dotless `'ı'` (`U+0131`) or `'i'` into dotted `'İ'` (`U+0130`), breaking
/// DLL/path/identifier lookups (e.g. `d3d12_xs.dll`, `XInput`, `GameInput`).
pub fn ascii_fold_locale_safe(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\u{0130}' | '\u{0131}' => out.push('i'),
            c => out.push(c.to_ascii_lowercase()),
        }
    }
    out
}

/// Locale-safe case-insensitive comparison immune to `tr-TR`/`az-AZ` `I`/`i` folding.
pub fn ascii_eq_ignore_case_locale_safe(a: &str, b: &str) -> bool {
    ascii_fold_locale_safe(a) == ascii_fold_locale_safe(b)
}

/// Bump whenever `prepare_image`'s binary output format changes so stale
/// prepared DLLs under `config.cache_dir/images` are never reused.
const PREP_VERSION: u32 = 1;

fn cpu_patch_flags() -> u32 {
    let missing = crate::cpu_features::missing_console_features();
    let mut flags = 0u32;
    if missing.iter().any(|(f, _)| *f == "lzcnt") {
        flags |= 1 << 0;
    }
    if missing.iter().any(|(f, _)| *f == "bmi1") {
        flags |= 1 << 1;
    }
    flags
}

fn image_cache_dir() -> PathBuf {
    crate::config::runtime().cache_dir.join("images")
}

/// Cache path of a prepared DLL keyed by
/// `(blake3(original), prep_version, cpu_patch_flags, rt_preset)`.
fn prepared_image_cache_path(
    original_hash: &blake3::Hash,
    prep_version: u32,
    patch_flags: u32,
    rt_preset: crate::bvh_builder::RtQualityPreset,
    original_len: usize,
) -> PathBuf {
    let hex = original_hash.to_hex();
    let preset = rt_preset.name();
    image_cache_dir().join(format!(
        "strata-prepared-v{prep_version}-f{patch_flags:x}-rt{preset}-{}-{original_len:x}.dll",
        &hex[..32]
    ))
}

/// Cache path of a staged or prepared image copy, content-addressed via SIMD BLAKE3
/// under `config.cache_dir/images` (covered by `strata-cli clear-cache`).
fn image_cache_path(kind: &str, original: &[u8]) -> PathBuf {
    let hash = blake3::hash(original);
    let hex = hash.to_hex();
    image_cache_dir().join(format!(
        "strata-{kind}-{}-{:x}.dll",
        &hex[..32],
        original.len()
    ))
}

/// Writes a content-addressed cached image only if missing or length-mismatched,
/// avoiding a ~115 MB full-file disk read-back on warm hits.
fn write_cached_image_if_absent(path: &Path, bytes: &[u8]) -> Result<(), MapError> {
    let io = |source| MapError::Io {
        path: path.to_owned(),
        source,
    };
    if std::fs::metadata(path).is_ok_and(|m| m.len() == bytes.len() as u64) {
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    let pid = std::process::id();
    static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let sequence = NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("strata.{pid}.{sequence}.tmp"));
    std::fs::write(&tmp, bytes).map_err(io)?;
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = std::fs::remove_file(&tmp);
            // Concurrent process/thread rename race: if the final file now
            // exists with the expected byte length, treat as success.
            if std::fs::metadata(path).is_ok_and(|m| m.len() == bytes.len() as u64) {
                Ok(())
            } else {
                Err(io(err))
            }
        }
    }
}

fn write_if_changed(path: &Path, bytes: &[u8]) -> Result<(), MapError> {
    let io = |source| MapError::Io {
        path: path.to_owned(),
        source,
    };
    if std::fs::read(path).is_ok_and(|old| old == bytes) {
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    let pid = std::process::id();
    static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let sequence = NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("strata.{pid}.{sequence}.tmp"));
    std::fs::write(&tmp, bytes).map_err(io)?;
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = std::fs::remove_file(&tmp);
            // Concurrent process/thread rename race: if the final file now
            // exists with identical contents, treat as success.
            if std::fs::read(path).is_ok_and(|old| old == bytes) {
                Ok(())
            } else {
                Err(io(err))
            }
        }
    }
}

/// Returns `true` for UNC / SMB network-share paths (`\\server\share\...`).
pub fn is_network_share_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    s.starts_with(r"\\") || s.starts_with("//")
}

/// Stages a network-share binary into `config.cache_dir/images` so `LoadLibraryExW`
/// works reliably even when SMB/UNC image mapping fails.
pub fn stage_network_share_copy(path: &Path) -> Result<PathBuf, MapError> {
    let bytes = std::fs::read(path).map_err(|source| MapError::Read {
        path: path.to_owned(),
        source,
    })?;
    let local = image_cache_path("staged", &bytes);
    write_cached_image_if_absent(&local, &bytes)?;
    Ok(local)
}

/// Returns `true` unless the user opts out via `STRATA_KEEP_TITLE_WATCHDOG=1`,
/// neutralizing title-internal hang watchdogs that trip during shader compile.
pub fn should_neutralize_title_hang_watchdog() -> bool {
    !crate::envx::var("STRATA_KEEP_TITLE_WATCHDOG").is_ok_and(|v| v == "1")
}

/// Atomic pipeline-cache write that tolerates concurrent rename races.
pub fn write_pipeline_cache_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_if_changed(path, bytes).map_err(|e| match e {
        MapError::Io { source, .. } => source,
        other => std::io::Error::other(other.to_string()),
    })
}

/// Looks up `func` (a name or `ordinal#N`) in a loaded host module.
fn host_proc(hmod: *mut c_void, func: &str) -> *const c_void {
    if hmod.is_null() {
        return std::ptr::null();
    }
    if let Some(ord_str) = func.strip_prefix("ordinal#") {
        let ord = ord_str.parse::<usize>().unwrap_or(0);
        // SAFETY: ordinal lookup (a value below 0x10000 in place of a name).
        unsafe { GetProcAddress(hmod, ord as *const i8) }
    } else if let Ok(c_fn) = CString::new(func) {
        // SAFETY: NUL-terminated name.
        unsafe { GetProcAddress(hmod, c_fn.as_ptr()) }
    } else {
        std::ptr::null()
    }
}

pub(crate) fn load_system_media_foundation(dll_name: &str) -> Option<*mut c_void> {
    if !(dll_name.eq_ignore_ascii_case("mfplat.dll")
        || dll_name.eq_ignore_ascii_case("mfreadwrite.dll"))
    {
        return None;
    }
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    let wide: Vec<u16> = dll_name.encode_utf16().chain([0]).collect();
    // Media Foundation objects must use the host's COM implementation.
    Some(unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    })
}

/// Loads `name` from `System32` only (never the title's folder).
pub(crate) fn load_system32_dll(name: &str) -> Option<usize> {
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
    #[cfg(windows)]
    // SAFETY: reading and restoring the calling thread's last-error code.
    let saved = unsafe { GetLastError() };
    // SAFETY: NUL-terminated wide name.
    let h = unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    #[cfg(windows)]
    // SAFETY: restores the caller's last-error code after internal host-DLL probing.
    unsafe {
        SetLastError(saved);
    }
    (!h.is_null()).then_some(h as usize)
}

/// `GetProcAddress` by name.
pub(crate) fn proc_address(module: usize, name: &str) -> Option<usize> {
    let c = CString::new(name).ok()?;
    // SAFETY: a module handle from `LoadLibrary*` and a NUL-terminated name.
    let p = unsafe { GetProcAddress(module as *mut c_void, c.as_ptr()) };
    (!p.is_null()).then_some(p as usize)
}

fn load_host_dll(dll_name: &str) -> *mut c_void {
    #[cfg(windows)]
    // SAFETY: reading and restoring the calling thread's last-error code.
    let saved = unsafe { GetLastError() };
    let module = if let Some(module) = load_system_media_foundation(dll_name) {
        module
    } else if is_simple_dll_filename(dll_name) {
        // Restrict simple host DLL names to System32 so a DLL planted in CWD or the
        // title directory cannot hijack host imports (A13 safe DLL search).
        load_system32_dll(dll_name).map_or(std::ptr::null_mut(), |m| m as *mut c_void)
    } else {
        match CString::new(dll_name) {
            // SAFETY: NUL-terminated name.
            Ok(s) => unsafe { LoadLibraryA(s.as_ptr()) },
            Err(_) => std::ptr::null_mut(),
        }
    };
    #[cfg(windows)]
    // SAFETY: restores the caller's last-error code after internal host-DLL probing.
    unsafe {
        SetLastError(saved);
    }
    module
}

/// Where an import was bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    /// A Strata implementation (HLE module or an override of a host export).
    Hle(usize),
    /// The host's own export.
    Host(usize),
    /// An export of a DLL the title ships.
    Title(usize),
    /// Left to the caller (title DLLs when no title folder is known).
    Deferred,
    Unresolved,
}

/// Decides what each import of an image is bound to.
pub trait ImportResolver {
    /// Called once the image is mapped, before any of its imports is bound
    /// (so a DLL that imports back from it can find its exports).
    fn mapped(&mut self, _image: &MappedImage, _pe: &Pe64Info) {}
    fn resolve(&mut self, dll: &str, func: &str) -> Resolution;
    /// Module handle a delay-load descriptor of `dll` should hold.
    fn module_handle(&mut self, _dll: &str) -> Option<usize> {
        None
    }
}

/// Resolution without title DLLs: overrides, HLE, host. Title-local DLLs are
/// deferred.
pub struct HostResolver;

impl ImportResolver for HostResolver {
    fn resolve(&mut self, dll: &str, func: &str) -> Resolution {
        resolve_without_title(dll, func)
    }
    fn module_handle(&mut self, dll: &str) -> Option<usize> {
        if classify_dll(dll) == DllClass::StrataHle {
            return crate::hooks::hook_load_library(dll);
        }
        let h = load_host_dll(dll);
        (!h.is_null()).then_some(h as usize)
    }
}

/// Host modules a `kernelx.dll` import falls back to, in order: the console's
/// kernel exports the same Win32 API the PC's does.
const KERNELX_HOSTS: [&str; 3] = ["kernelbase.dll", "kernel32.dll", "ntdll.dll"];

/// Every step of import resolution except the title's own DLLs.
pub fn resolve_without_title(dll: &str, func: &str) -> Resolution {
    if let Some(addr) = crate::title::import_override(dll, func) {
        return Resolution::Hle(addr);
    }
    match classify_dll(dll) {
        DllClass::StrataHle => {
            if let Some(addr) = resolve_hle(dll, func) {
                return Resolution::Hle(addr);
            }
            if dll.eq_ignore_ascii_case("kernelx.dll") {
                for host in KERNELX_HOSTS {
                    let addr = host_proc(load_host_dll(host), func);
                    if !addr.is_null() {
                        return Resolution::Host(addr as usize);
                    }
                }
            }
            Resolution::Unresolved
        }
        DllClass::HostPassthrough => {
            let addr = host_proc(load_host_dll(dll), func);
            if addr.is_null() {
                Resolution::Unresolved
            } else {
                Resolution::Host(addr as usize)
            }
        }
        DllClass::TitleLocal => Resolution::Deferred,
        DllClass::NeedsStub => Resolution::Unresolved,
    }
}

/// Address of a host export, or 0.
pub fn host_export(dll: &str, func: &str) -> usize {
    #[cfg(windows)]
    // SAFETY: reading and restoring the calling thread's last-error code.
    let saved = unsafe { GetLastError() };
    let addr = host_proc(load_host_dll(dll), func) as usize;
    #[cfg(windows)]
    // SAFETY: restores the caller's last-error code after internal host-DLL probing.
    unsafe {
        SetLastError(saved);
    }
    addr
}

/// The stub an unresolved `dll!func` is bound to: its own named stub, or the
/// shared logged one if no executable memory could be had.
pub fn unresolved_stub(dll: &str, func: &str) -> usize {
    crate::stubs::stub_for(dll, func).unwrap_or(logged_unimplemented_stub as *const () as usize)
}

/// Binds every import slot of `pe` in the image at `base`.
///
/// Fails when a descriptor's IAT (or delay-load handle slot) lies in the
/// headers or outside the image, or cannot be written: leaving such slots
/// unbound would make the title jump through import-name RVAs.
///
/// # Safety
/// `base` is a mapped image of `size` bytes that `pe` describes.
unsafe fn patch_iat(
    pe: &Pe64Info,
    base: *mut u8,
    size: usize,
    resolver: &mut dyn ImportResolver,
) -> Result<BindReport, MapError> {
    let mut report = BindReport::default();

    for dll in &pe.imports {
        let mut slots: Vec<usize> = Vec::with_capacity(dll.functions.len());
        for func in &dll.functions {
            let addr = match resolver.resolve(&dll.dll_name, func) {
                Resolution::Hle(a) => {
                    report.resolved_hle += 1;
                    a
                }
                Resolution::Host(a) => {
                    report.resolved_host += 1;
                    a
                }
                Resolution::Title(a) => {
                    report.resolved_title += 1;
                    a
                }
                Resolution::Deferred => {
                    report.deferred_title_local += 1;
                    report.deferred.push(format!("{}!{}", dll.dll_name, func));
                    // Left alone, the slot would hold the name's RVA and a
                    // call through it would jump to a low address.
                    unresolved_stub(&dll.dll_name, func)
                }
                Resolution::Unresolved => {
                    report.unresolved.push(format!("{}!{}", dll.dll_name, func));
                    unresolved_stub(&dll.dll_name, func)
                }
            };
            slots.push(addr);
        }
        if !slots.is_empty() {
            let iat_len = (slots.len() * 8) as u64;
            pe.validate_write_target(
                HeaderWriteTarget::IatSlot,
                u64::from(dll.first_thunk_rva),
                iat_len,
            )
            .map_err(|e| MapError::Bind(format!("import table of {}: {e}", dll.dll_name)))?;
            // SAFETY: forwarded from the caller and validated outside PE headers.
            if !unsafe { write_iat_slots(base, size, dll.first_thunk_rva as usize, &slots) } {
                return Err(MapError::Bind(format!(
                    "cannot write the import table of {} at RVA {:#x}",
                    dll.dll_name, dll.first_thunk_rva
                )));
            }
        }
        // Delay-load slots are bound eagerly above, so the title's delay
        // helper never runs; its handle slot still gets the module.
        if let Some(handle_rva) = dll.delay_module_handle_rva
            && handle_rva != 0
            && let Some(handle) = resolver.module_handle(&dll.dll_name)
        {
            pe.validate_write_target(
                HeaderWriteTarget::DelayLoadModuleHandle,
                u64::from(handle_rva),
                8,
            )
            .map_err(|e| MapError::Bind(format!("delay-load handle of {}: {e}", dll.dll_name)))?;
            // SAFETY: forwarded from the caller and validated outside PE headers.
            if !unsafe { write_iat_slots(base, size, handle_rva as usize, &[handle]) } {
                return Err(MapError::Bind(format!(
                    "cannot write the delay-load handle of {}",
                    dll.dll_name
                )));
            }
        }
    }

    Ok(report)
}

/// Writes consecutive 8-byte IAT slots, lifting the OS-applied protection
/// (the IAT usually sits in read-only `.rdata`) for the span and restoring it.
///
/// Returns `false` when the span is outside the image or its protection
/// cannot be changed or restored. A restore failure occurs after the write.
///
/// # Safety
/// `base` is a mapped image of `size` bytes.
unsafe fn write_iat_slots(base: *mut u8, size: usize, offset: usize, values: &[usize]) -> bool {
    let len = values.len() * 8;
    if values.is_empty() || offset.checked_add(len).is_none_or(|end| end > size) {
        return false;
    }
    // SAFETY: the span is inside the image (checked above).
    let at = unsafe { base.add(offset) };
    let mut old = 0u32;
    // Writable *and* executable while patching: the page may hold code another
    // thread runs meanwhile (the entry thunk on thread start, merged sections).
    if unsafe { VirtualProtect(at as *mut c_void, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return false;
    }
    for (i, &value) in values.iter().enumerate() {
        // SAFETY: inside the span made writable above.
        unsafe { (at.add(i * 8) as *mut u64).write_unaligned(value as u64) };
    }
    // SAFETY: restoring what VirtualProtect reported.
    unsafe { VirtualProtect(at as *mut c_void, len, old, &mut old) != 0 }
}

/// Dry-run import check without mapping the executable into memory.
pub fn check_import_binding(pe: &Pe64Info) -> BindReport {
    let mut report = BindReport::default();

    for dll in &pe.imports {
        match classify_dll(&dll.dll_name) {
            DllClass::StrataHle => {
                for func in &dll.functions {
                    if resolve_hle(&dll.dll_name, func).is_some() {
                        report.resolved_hle += 1;
                    } else {
                        report.unresolved.push(format!("{}!{}", dll.dll_name, func));
                    }
                }
            }
            DllClass::HostPassthrough => {
                let hmod = load_host_dll(&dll.dll_name);
                for func in &dll.functions {
                    if crate::title::import_override(&dll.dll_name, func).is_some() {
                        report.resolved_hle += 1;
                    } else if host_proc(hmod, func).is_null() {
                        report.unresolved.push(format!("{}!{}", dll.dll_name, func));
                    } else {
                        report.resolved_host += 1;
                    }
                }
            }
            DllClass::TitleLocal => {
                report.deferred_title_local += dll.functions.len();
                report.deferred.extend(
                    dll.functions
                        .iter()
                        .map(|f| format!("{}!{}", dll.dll_name, f)),
                );
            }
            DllClass::NeedsStub => {
                for func in &dll.functions {
                    report.unresolved.push(format!("{}!{}", dll.dll_name, func));
                }
            }
        }
    }

    report
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    #[test]
    fn image_cache_separates_raw_and_prepared_content() {
        let raw = b"title image";
        let prepared = b"prepared title image";
        assert_ne!(
            super::image_cache_path("staged", raw),
            super::image_cache_path("prepared", raw)
        );
        assert_ne!(
            super::image_cache_path("prepared", raw),
            super::image_cache_path("prepared", prepared)
        );
        assert_eq!(
            super::image_cache_path("prepared", prepared),
            super::image_cache_path("prepared", prepared)
        );
        // Cached images must live under `config.cache_dir/images` so `clear-cache` covers them.
        let p = super::image_cache_path("prepared", prepared);
        assert_eq!(
            p.parent()
                .and_then(|d| d.file_name())
                .and_then(|n| n.to_str()),
            Some("images")
        );
        let h = blake3::hash(raw);
        let stock = crate::bvh_builder::RtQualityPreset::Stock;
        let balanced = crate::bvh_builder::RtQualityPreset::Balanced;
        let perf = crate::bvh_builder::RtQualityPreset::Performance;
        let k1 = super::prepared_image_cache_path(&h, 1, 0, stock, raw.len());
        let k2 = super::prepared_image_cache_path(&h, 2, 0, stock, raw.len());
        let k3 = super::prepared_image_cache_path(&h, 1, 1, stock, raw.len());
        let k4 = super::prepared_image_cache_path(&h, 1, 0, balanced, raw.len());
        let k5 = super::prepared_image_cache_path(&h, 1, 0, perf, raw.len());
        assert_ne!(k1, k2, "prep_version must differentiate cache key");
        assert_ne!(k1, k3, "cpu_patch_flags must differentiate cache key");
        assert_ne!(
            k1, k4,
            "STRATA_RT_PRESET=balanced must differentiate cache key"
        );
        assert_ne!(
            k1, k5,
            "STRATA_RT_PRESET=performance must differentiate cache key"
        );
        assert_ne!(
            k4, k5,
            "balanced vs performance must differentiate cache key"
        );
    }

    #[test]
    fn reserve_title_pe_range_works_on_header_prefix() {
        let pe_bytes = TestPe::default().build();
        let prefix = &pe_bytes[..pe_bytes.len().min(512)];
        let (base, size) =
            super::parse_pe64_base_and_size(prefix).expect("header prefix should parse");
        assert_eq!(base, BASE);
        assert!(size >= 0x4000);
    }

    #[test]
    fn empty_import_descriptor_fast_path_hits_terminator() {
        let mut pe = TestPe {
            text: vec![0x90; 64],
            rdata: vec![0; 0x80],
            dirs: vec![(1, RDATA + 0x40, 20)],
            ..Default::default()
        };
        // Leave 20 zero bytes at RDATA+0x00 too, so the linear scan would pick
        // RDATA+0x00, whereas the O(1) import-terminator fast path jumps straight
        // to RDATA+0x40.
        pe.rdata[0x20..0x40].fill(0xAA);
        let bytes = pe.build();
        let info = parse_pe64(&bytes).unwrap();
        assert_eq!(
            find_empty_import_descriptor(&bytes, &info),
            Some(RDATA + 0x40)
        );
    }

    #[test]
    fn media_foundation_imports_return_real_com_objects() {
        use super::*;
        use core::ffi::c_void;

        let Resolution::Host(startup) = resolve_without_title("MFPlat.DLL", "MFStartup") else {
            eprintln!("Media Foundation is unavailable on this host");
            return;
        };
        let Resolution::Host(shutdown) = resolve_without_title("mfplat.dll", "MFShutdown") else {
            panic!("missing MFShutdown");
        };
        let Resolution::Host(create) = resolve_without_title("mfplat.dll", "MFCreateMemoryBuffer")
        else {
            panic!("missing MFCreateMemoryBuffer");
        };
        assert!(matches!(
            resolve_without_title("mfreadwrite.dll", "MFCreateSourceReaderFromURL"),
            Resolution::Host(_)
        ));
        assert_eq!(resolve_hle("mfplat.dll", "MFCreateMemoryBuffer"), None);

        unsafe {
            let startup: unsafe extern "system" fn(u32, u32) -> i32 = std::mem::transmute(startup);
            let shutdown: unsafe extern "system" fn() -> i32 = std::mem::transmute(shutdown);
            let create: unsafe extern "system" fn(u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(create);
            assert_eq!(startup(0x0002_0070, 0), 0);
            let mut buffer = std::ptr::null_mut();
            let created = create(4096, &mut buffer);
            let mut capacity = 0;
            let got_capacity = if created >= 0 && !buffer.is_null() {
                let vtable = *buffer.cast::<*const usize>();
                let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*vtable.add(2));
                let get_max_length: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                    std::mem::transmute(*vtable.add(7));
                let result = get_max_length(buffer, &mut capacity);
                release(buffer);
                result
            } else {
                created
            };
            assert_eq!(shutdown(), 0);
            assert_eq!(created, 0);
            assert_eq!(got_capacity, 0);
            assert!(capacity >= 4096);
        }
    }

    use super::*;

    use crate::testpe::*;

    #[test]
    fn empty_import_descriptor_must_fit_in_mapped_section() {
        let bytes = TestPe::default().build();
        let mut info = parse_pe64(&bytes).unwrap();
        let section = &mut info.sections[0];
        section.virtual_size = 16;
        section.raw_size = 64;
        let start = section.raw_offset as usize;
        let mut data = vec![0xff; bytes.len().max(start + 64)];
        data[start..start + 64].fill(0);
        info.sections.truncate(1);
        assert_eq!(find_empty_import_descriptor(&data, &info), None);

        info.sections[0].virtual_size = 20;
        assert_eq!(
            find_empty_import_descriptor(&data, &info),
            Some(info.sections[0].virtual_addr)
        );
        info.sections[0].virtual_size = 0;
        assert_eq!(
            find_empty_import_descriptor(&data, &info),
            Some(info.sections[0].virtual_addr)
        );
    }

    #[test]
    fn maps_and_executes_real_pe64_entry_point() {
        let pe = TestPe {
            text: vec![0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3],
            ..Default::default()
        };
        let mapped = MappedImage::load_from_bytes(&pe.build()).expect("failed to map test PE");
        let code = unsafe { mapped.execute_entry_point() }.expect("entry execution failed");
        assert_eq!(code, 42);
    }

    #[test]
    fn prepared_image_hides_imports_entry_and_tls_callbacks_from_the_os() {
        let mut pe = TestPe {
            text: vec![0xC3],
            ..Default::default()
        };
        at(&mut pe.rdata, 0x18, &(BASE + 0x3020).to_le_bytes());
        pe.dirs = vec![(1, RDATA + 0x100, 40), (9, RDATA, 40)];
        pe.relocs = vec![RDATA + 0x18, DATA];
        let bytes = pe.build();
        let info = parse_pe64(&bytes).unwrap();
        let prepared = prepare_image(&bytes, &info).unwrap();
        let (out, callbacks) = (prepared.bytes, prepared.original_callbacks);
        let patched = parse_pe64(&out).unwrap();

        assert_eq!(callbacks, BASE + 0x3020);
        let thunk = patched.sections.last().unwrap();
        assert_eq!(thunk.name, ".strata");
        assert_eq!(
            patched.entry_rva, thunk.virtual_addr,
            "entry is the notify thunk"
        );
        assert_eq!(prepared.notify_slot_rva, Some(thunk.virtual_addr + 0x20));
        assert_eq!(u16_at(&out, 0x40 + 22) & FILE_DLL, FILE_DLL);
        assert!(patched.imports.is_empty(), "the OS sees no imports");
        assert_eq!(u32_at(&out, 0x40 + 24 + OPT_DIRS + 12), 20);
        let field = rva_to_offset(&patched.sections, RDATA + 0x18).unwrap();
        assert_eq!(u64_at(&out, field), 0);
        let mut targets = Vec::new();
        for_each_dir64_reloc(&out, &patched, |_, rva| targets.push(rva));
        assert_eq!(
            targets,
            [DATA],
            "only the callback pointer's relocation is dropped"
        );
    }

    /// Two ways title code reaches its TLS block, plus a TLS callback.
    fn tls_test_pe() -> TestPe {
        let mut pe = TestPe::default();
        // 0x1000 (entry): exe-style, assumes index 0.
        //   mov rax, gs:[58h] ; mov rax, [rax] ; mov eax, [rax] ; ret
        at(
            &mut pe.text,
            0x00,
            &[
                0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0, 0x48, 0x8B, 0x00, 0x8B, 0x00, 0xC3,
            ],
        );
        // 0x1010: CRT-style, reads `_tls_index`.
        //   mov ecx, [rip+_tls_index] ; mov rax, gs:[58h] ; mov rax, [rax+rcx*8] ; mov eax, [rax] ; ret
        at(&mut pe.text, 0x10, &[0x8B, 0x0D]);
        at(&mut pe.text, 0x12, &rel(TEXT + 0x10, 6, DATA + 0x10));
        at(
            &mut pe.text,
            0x16,
            &[
                0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0, 0x48, 0x8B, 0x04, 0xC8, 0x8B, 0x00,
                0xC3,
            ],
        );
        // 0x1030: TLS callback: bts [rip+marker], edx ; ret  (one bit per reason seen)
        at(&mut pe.text, 0x30, &[0x0F, 0xAB, 0x15]);
        at(&mut pe.text, 0x33, &rel(TEXT + 0x30, 7, DATA + 0x18));
        at(&mut pe.text, 0x37, &[0xC3]);

        // .data: template, _tls_index, marker, callback array.
        at(&mut pe.data, 0x00, &0x5EED_1234u32.to_le_bytes());
        at(
            &mut pe.data,
            0x20,
            &(BASE + u64::from(TEXT) + 0x30).to_le_bytes(),
        );
        at(&mut pe.data, 0x28, &0u64.to_le_bytes());

        // .rdata: IMAGE_TLS_DIRECTORY64.
        for (i, va) in [DATA, DATA + 4, DATA + 0x10, DATA + 0x20]
            .into_iter()
            .enumerate()
        {
            at(&mut pe.rdata, i * 8, &(BASE + u64::from(va)).to_le_bytes());
        }
        at(&mut pe.rdata, 32, &4u32.to_le_bytes()); // zero fill
        pe.dirs = vec![(9, RDATA, 40)];
        pe.relocs = vec![RDATA, RDATA + 8, RDATA + 16, RDATA + 24, DATA + 0x20];
        pe
    }

    #[test]
    fn static_tls_reaches_the_titles_block_on_every_thread() {
        let mapped = MappedImage::load_from_bytes(&tls_test_pe().build()).expect("map");
        let tls = mapped.tls.as_ref().expect("TLS directory");
        if tls.os_index != 0 {
            assert_eq!(tls.patched_loads, 2);
        }
        assert_eq!(tls.callbacks, [mapped.base as usize + 0x1030]);
        let marker = unsafe { mapped.base.add(0x3018) as *const u32 };
        assert_eq!(
            unsafe { marker.read_volatile() },
            0,
            "the OS must not run TLS callbacks before binding"
        );

        // The guest thread is created after the load.
        assert_eq!(
            unsafe { mapped.execute_entry_point() }.unwrap() as u32,
            0x5EED_1234
        );
        // The callback ran with PROCESS_ATTACH on the guest thread, then the
        // loader told it the thread ended.
        let seen = unsafe { marker.read_volatile() };
        assert_ne!(
            seen & (1 << DLL_PROCESS_ATTACH),
            0,
            "process attach: {seen:#b}"
        );
        assert_ne!(
            seen & (1 << DLL_THREAD_DETACH),
            0,
            "thread detach: {seen:#b}"
        );

        // This thread existed before the load.
        let crt: extern "system" fn() -> u32 =
            unsafe { std::mem::transmute(mapped.base.add(0x1010)) };
        let exe: extern "system" fn() -> u32 = unsafe { std::mem::transmute(mapped.entry_point) };
        assert_eq!(crt(), 0x5EED_1234);
        assert_eq!(exe(), 0x5EED_1234);
        // And another thread, created later, gets a fresh block.
        assert_eq!(
            std::thread::spawn(move || (crt(), exe())).join().unwrap(),
            (0x5EED_1234, 0x5EED_1234)
        );
    }

    #[test]
    fn threads_the_host_creates_reach_an_attached_title_dll() {
        let dll = MappedImage::load_from_bytes(&crate::testpe::probe_helper_dll()).expect("map");
        assert!(dll.thread_notices);
        let counts = unsafe { std::slice::from_raw_parts(dll.base.add(0x3000) as *const u32, 4) };
        std::thread::spawn(|| ()).join().unwrap();
        assert_eq!(
            unsafe { std::ptr::read_volatile(&counts[2]) },
            0,
            "no notices before attach"
        );
        assert!(unsafe { dll.attach() });
        assert_eq!(unsafe { std::ptr::read_volatile(&counts[1]) }, 1);
        std::thread::spawn(|| ()).join().unwrap();
        assert!(
            unsafe { std::ptr::read_volatile(&counts[2]) } >= 1,
            "DLL_THREAD_ATTACH"
        );
        assert!(
            unsafe { std::ptr::read_volatile(&counts[3]) } >= 1,
            "DLL_THREAD_DETACH"
        );
    }

    #[repr(C)]
    struct RuntimeFunction {
        begin: u32,
        end: u32,
        unwind: u32,
    }

    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn RtlLookupFunctionEntry(
            pc: u64,
            image_base: *mut u64,
            history: *mut c_void,
        ) -> *mut c_void;
        fn RtlPcToFileHeader(pc: *const c_void, base: *mut *mut c_void) -> *mut c_void;
    }

    #[test]
    fn unwind_tables_are_registered_with_the_os() {
        let mut pe = TestPe {
            text: vec![0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3],
            ..Default::default()
        };
        // RUNTIME_FUNCTION for 0x1000..0x1006, UNWIND_INFO v1 with no codes.
        at(
            &mut pe.rdata,
            0,
            &[TEXT, TEXT + 6, RDATA + 0x10]
                .map(u32::to_le_bytes)
                .concat(),
        );
        at(&mut pe.rdata, 0x10, &[0x01, 0x00, 0x00, 0x00]);
        pe.dirs = vec![(3, RDATA, 12)];
        let mapped = MappedImage::load_from_bytes(&pe.build()).expect("map");

        let mut image_base = 0u64;
        let entry = unsafe {
            RtlLookupFunctionEntry(
                mapped.entry_point as u64 + 2,
                &mut image_base,
                std::ptr::null_mut(),
            )
        } as *const RuntimeFunction;
        assert!(
            !entry.is_null(),
            "no unwind entry: C++ exceptions and SEH cannot cross title frames"
        );
        assert_eq!(image_base, mapped.base as u64);
        assert_eq!(unsafe { ((*entry).begin, (*entry).end) }, (TEXT, TEXT + 6));

        let mut header = std::ptr::null_mut();
        let found = unsafe { RtlPcToFileHeader(mapped.entry_point as *const c_void, &mut header) };
        assert_eq!(found as usize, mapped.base as usize);
    }

    #[test]
    fn missing_host_export_is_bound_to_its_named_stub() {
        let _policy = crate::stubs::policy_lock(crate::stubs::UnimplementedPolicy::ReturnNotImpl);
        let mut pe = TestPe::default();
        // Descriptor (+ null terminator), ILT at 0x40, IAT at 0x60, names after.
        let desc = [RDATA + 0x40, 0, 0, RDATA + 0x80, RDATA + 0x60]
            .map(u32::to_le_bytes)
            .concat();
        at(&mut pe.rdata, 0x00, &desc);
        for table in [0x40, 0x60] {
            at(
                &mut pe.rdata,
                table,
                &[u64::from(RDATA + 0x90), u64::from(RDATA + 0xB0), 0]
                    .map(u64::to_le_bytes)
                    .concat(),
            );
        }
        at(&mut pe.rdata, 0x80, b"kernel32.dll\0");
        at(&mut pe.rdata, 0x92, b"GetCurrentProcessId\0");
        at(&mut pe.rdata, 0xB2, b"StrataNoSuchExport\0");
        pe.dirs = vec![(1, RDATA, 40), (12, RDATA + 0x60, 24)];
        // Entry: jmp [rip+slot1] — a tail call into the missing import.
        at(&mut pe.text, 0, &[0xFF, 0x25]);
        at(&mut pe.text, 2, &rel(TEXT, 6, RDATA + 0x68));

        let mapped = MappedImage::load_from_bytes(&pe.build()).expect("map");
        assert_eq!(mapped.bind_report.resolved_host, 1);
        assert_eq!(
            mapped.bind_report.unresolved,
            ["kernel32.dll!StrataNoSuchExport"]
        );

        let slots =
            unsafe { std::slice::from_raw_parts(mapped.base.add(0x2060) as *const usize, 2) };
        let kernel32 = load_host_dll("kernel32.dll");
        assert_eq!(
            slots[0],
            host_proc(kernel32, "GetCurrentProcessId") as usize
        );
        let site = crate::stubs::site_of(slots[1]).expect("a named stub");
        assert_eq!(
            (site.dll.as_str(), site.symbol.as_str()),
            ("kernel32.dll", "StrataNoSuchExport")
        );
        assert_eq!(
            unsafe { mapped.execute_entry_point() }.unwrap() as u32,
            0x8000_4001
        );
    }

    #[test]
    fn loader_hardening_guards() {
        assert!(is_simple_dll_filename("d3d12_x.dll"));
        assert!(!is_simple_dll_filename(""));
        assert!(!is_simple_dll_filename("../evil.dll"));
        assert!(!is_simple_dll_filename("sub\\evil.dll"));
        assert!(!is_simple_dll_filename("C:\\Windows\\evil.dll"));

        assert!(is_pe32_machine(0x014C));
        assert!(!is_pe32_machine(0x8664));

        assert!(decode_smart_app_control_error(4551).is_some());
        assert!(decode_smart_app_control_error(0x8007_11C7).is_some());
        assert!(decode_smart_app_control_error(0).is_none());

        assert!(validate_swf_header(b"FWS\x0a\x20\x00\x00\x00").is_ok());
        assert!(validate_swf_header(b"GFX\x0a\x10\x00\x00\x00").is_ok());
        assert!(validate_swf_header(b"FWS\x0a").is_err());
        assert!(validate_swf_header(b"BAD\x0a\x20\x00\x00\x00").is_err());
        assert!(validate_swf_header(b"FWS\x0a\x04\x00\x00\x00").is_err());

        assert!(looks_like_pc_exe(&[
            "kernel32.dll",
            "user32.dll",
            "dxgi.dll"
        ]));
        assert!(!looks_like_pc_exe(&[
            "kernelx.dll",
            "d3d12_xs.dll",
            "user32.dll"
        ]));
        assert!(!looks_like_pc_exe(&["kernel32.dll"]));

        // Turkish/Azerbaijani locale case-folding guard (`tr-TR` / `az-AZ`).
        assert_eq!(
            ascii_fold_locale_safe("Game\u{0130}nput.DLL"),
            "gameinput.dll"
        );
        assert_eq!(
            ascii_fold_locale_safe("X\u{0131}NPUT1_4.DLL"),
            "xinput1_4.dll"
        );
        assert!(ascii_eq_ignore_case_locale_safe(
            "D3D12_XS.DLL",
            "d3d12_xs.dll"
        ));
        assert!(ascii_eq_ignore_case_locale_safe(
            "Game\u{0130}nput",
            "gameinput"
        ));
    }

    #[test]
    fn dir64_reloc_walk_skips_out_of_bounds_entries_without_wrapping() {
        let mut pe = TestPe::default();
        pe.relocs = vec![RDATA, 0xFFFF_FFFC, 0x2000_0000];
        let bytes = pe.build();
        let parsed = crate::pe::parse_pe64(&bytes).unwrap();
        let mut seen = Vec::new();
        for_each_dir64_reloc(&bytes, &parsed, |_, rva| seen.push(rva));
        assert_eq!(seen, vec![RDATA]);
    }

    #[test]
    fn reserve_preferred_pe_image_range_rejects_zero_and_reserves_high_va() {
        assert!(reserve_preferred_pe_image_range(0, 0x10000).is_none());
        assert!(reserve_preferred_pe_image_range(0x1_4000_0000, 0).is_none());
        // Pick an unlikely-to-collide high user VA for a 64 KiB reservation test.
        if let Some(res) = reserve_preferred_pe_image_range(0x0000_2345_0000_0000, 0x10000) {
            assert_eq!(res.base(), 0x0000_2345_0000_0000);
            assert_eq!(res.size(), 0x10000);
        }
    }

    #[test]
    fn load_rejects_entry_outside_image() {
        let mut bytes = TestPe::default().build();
        let pe_off = u32_at(&bytes, 0x3c) as usize;
        let entry_offset = pe_off + 24 + 16;
        let size = parse_pe64(&bytes).unwrap().size_of_image;
        for entry in [size, u32::MAX] {
            bytes[entry_offset..entry_offset + 4].copy_from_slice(&entry.to_le_bytes());
            assert!(matches!(
                MappedImage::load_from_bytes(&bytes),
                Err(MapError::Pe(PeError::InvalidOptionalHeader))
            ));
        }
    }

    #[test]
    fn dll_attach_failure_clears_attached_flag_and_blocks_thread_notices() {
        // Synthetic DLL whose DllMain always returns FALSE (xor eax, eax; ret).
        let pe = TestPe {
            text: vec![0x31, 0xC0, 0xC3],
            ..Default::default()
        };
        let mut bytes = pe.build();
        // Set IMAGE_FILE_DLL (0x2000) in COFF Characteristics.
        let pe_off = u32_at(&bytes, 0x3c) as usize;
        let chars = u16_at(&bytes, pe_off + FILE_CHARACTERISTICS) | FILE_DLL;
        bytes[pe_off + FILE_CHARACTERISTICS..pe_off + FILE_CHARACTERISTICS + 2]
            .copy_from_slice(&chars.to_le_bytes());

        let mapped = MappedImage::load_from_bytes(&bytes).expect("map failing dll");
        assert!(mapped.is_dll);
        assert!(!mapped.is_attached());
        assert!(
            !unsafe { mapped.attach() },
            "DllMain returning 0 must report false"
        );
        assert!(
            !mapped.is_attached(),
            "attached flag must be cleared when DllMain returns FALSE"
        );
    }

    #[test]
    fn import_table_outside_the_image_fails_the_bind_stage() {
        let _policy = crate::stubs::policy_lock(crate::stubs::UnimplementedPolicy::ReturnNotImpl);
        let mut pe = TestPe::default();
        // FirstThunk 0x100 lies in the PE headers: binding must not write it.
        let desc = [RDATA + 0x40, 0, 0, RDATA + 0x80, 0x100]
            .map(u32::to_le_bytes)
            .concat();
        at(&mut pe.rdata, 0x00, &desc);
        at(
            &mut pe.rdata,
            0x40,
            &[u64::from(RDATA + 0x90), 0].map(u64::to_le_bytes).concat(),
        );
        at(&mut pe.rdata, 0x80, b"kernel32.dll\0");
        at(&mut pe.rdata, 0x92, b"GetTickCount\0");
        // Distinct bytes from other tests' images (the prepared copy is cached by hash).
        at(&mut pe.data, 0, b"strata-bind-stage-test");
        pe.dirs = vec![(1, RDATA, 40)];
        let bytes = pe.build();
        for _ in 0..2 {
            let err = MappedImage::load_from_bytes(&bytes)
                .err()
                .expect("an IAT inside the headers must fail");
            assert!(matches!(err, MapError::Bind(_)), "{err}");
            assert_eq!(err.stage(), LoadStage::Bind);
        }
    }

    #[test]
    fn thread_notification_slot_rejects_out_of_image_write() {
        let mut bytes = [0u8; 16];
        assert!(!unsafe { write_iat_slots(bytes.as_mut_ptr(), bytes.len(), 9, &[1]) });
        assert_eq!(bytes, [0; 16]);
    }

    #[test]
    fn dll_attach_state_tracks_success_and_detach() {
        // DllMain counts calls per reason in .data and returns TRUE.
        let mut pe = TestPe {
            dll: true,
            ..Default::default()
        };
        at(&mut pe.text, 0x00, &[0x89, 0xD2, 0x48, 0x8D, 0x05]);
        at(&mut pe.text, 0x05, &rel(TEXT + 2, 7, DATA));
        at(
            &mut pe.text,
            0x09,
            &[0xFF, 0x04, 0x90, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3],
        );
        at(&mut pe.data, 0x20, b"strata-attach-state-test");
        let mapped = MappedImage::load_from_bytes(&pe.build()).expect("map dll");
        let counts = |reason: usize| unsafe {
            (mapped.base.add(DATA as usize + reason * 4) as *const u32).read_volatile()
        };
        assert_eq!(mapped.attach_state(), AttachState::Detached);
        assert!(unsafe { mapped.attach() });
        assert_eq!(mapped.attach_state(), AttachState::Attached);
        // A second attach is not a second DLL_PROCESS_ATTACH.
        assert!(unsafe { mapped.attach() });
        assert_eq!(counts(DLL_PROCESS_ATTACH as usize), 1);
        unsafe { mapped.detach() };
        unsafe { mapped.detach() };
        assert_eq!(mapped.attach_state(), AttachState::Detached);
        assert_eq!(counts(DLL_PROCESS_DETACH as usize), 1);
    }

    #[test]
    fn relocation_targets_block_overlapping_patch_sites() {
        let targets = [0x1000, 0x1010];
        assert!(overlaps_dir64_target(&targets, 0x1004, 4));
        assert!(overlaps_dir64_target(&targets, 0x0FFE, 4));
        assert!(!overlaps_dir64_target(&targets, 0x1008, 4));
        assert!(overlaps_dir64_target(&targets, 0x100C, 5));
        assert!(!overlaps_dir64_target(&[], 0x1000, 4));
    }

    /// Console-only instructions are the VEH's to emulate exactly: preparing
    /// the image must neither NOP a `clzero` (which would skip its zeroing) nor
    /// touch `0xCC` bytes (title-specific int3 patching is gone).
    #[test]
    fn prepare_image_leaves_console_instructions_and_int3_alone() {
        use crate::testpe::{HEADERS, TEXT, TestPe};
        let text = vec![
            0x90, 0x0F, 0x01, 0xFC, 0xCC, 0xB8, 0xFC, 0x01, 0x0F, 0x00, 0xC3,
        ];
        let raw = TestPe {
            text: text.clone(),
            ..Default::default()
        }
        .build();
        let pe = parse_pe64(&raw).unwrap();
        let prepared = prepare_image(&raw, &pe).unwrap();
        assert_eq!(&prepared.bytes[HEADERS..HEADERS + text.len()], &text[..]);
        let _ = TEXT;
    }
}
